r"""Matrix-free kernel operator for exact GPs at large ``n`` (P4, pyrox#277).

`GPPrior` with ``matrix_free=True`` builds its system as

$$
\hat K = K_{\text{op}} + (\text{jitter} + \sigma^2)\,I ,
$$

a `lineax.AddLinearOperator` of the kernel operator below and a scaled
identity. ``K`` is never formed: a matvec evaluates ``K`` one row block at
a time,

$$
(K v)_{b} = K(X_b, X)\,v , \qquad b = 1, \dots, \lceil n / B \rceil ,
$$

so the memory is $O(B n)$ and the cost $O(n^2)$ per matvec. Each block is
rematerialised (``jax.checkpoint``) on the backward pass, so reverse-mode
gradients with respect to the kernel hyperparameters also stay at
$O(B n)$ instead of storing ``K``. Vectorising a matvec over several
vectors (probe vectors, sketch columns) turns each block into a
matrix-matrix product.

`gaussx_linalg.split_diagonal` recovers $K_{\text{op}}$ and the diagonal from that
sum, so `pyrox_gp.matfree_solver` and `pyrox_gp.bbmm_solver` can build
their preconditioner from $K$ with the exact noise as the shift.
`gaussx_linalg.submatrix` reads single entries and rows of the operator, which
`gaussx_linalg.StochasticDualDescentSolver` needs.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, cast

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Float, Int
from pyrox._core import call_contexts

from pyrox_gp._protocols import Kernel


_PSD_TAGS = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


def freeze_kernel(kernel: Kernel) -> Kernel:
    """Replace every NumPyro-aware sub-kernel by its plain kernellib kernel.

    A matrix-free matvec evaluates the kernel inside ``jax.lax.map``, where a
    NumPyro site must not be registered. Each `pyrox_gp` kernel with a
    ``frozen()`` method (``RBF``, ``Matern``, ...) is resolved once, here, in
    the caller's kernel context; composite kernels (``k1 + k2``) are frozen
    leaf by leaf. Plain kernellib kernels pass through unchanged.
    """

    def is_pyrox_kernel(node: object) -> bool:
        return hasattr(node, "_get_context") and hasattr(node, "frozen")

    def freeze(node: object) -> object:
        return cast(Any, node).frozen() if is_pyrox_kernel(node) else node

    return jax.tree.map(freeze, kernel, is_leaf=is_pyrox_kernel)


def try_freeze_kernel(kernel: Kernel) -> Kernel | None:
    """`freeze_kernel`, or ``None`` for a kernel without a kernellib counterpart."""
    try:
        return freeze_kernel(kernel)
    except NotImplementedError:
        return None


def composite_call_context(
    kernel: Kernel | tuple[Kernel, ...],
) -> AbstractContextManager[None]:
    """`pyrox._core.call_context` for a composite kernel, or for several kernels.

    ``k1 + k2`` is a kernellib kernel with no per-call cache of its own, so
    `call_context` is a no-op on it and each evaluation would draw the priors
    of ``k1`` and ``k2`` again. This holds one context open for every `pyrox_gp`
    kernel inside.
    """

    def has_context(node: object) -> bool:
        return hasattr(node, "_get_context")

    leaves = jax.tree.leaves(kernel, is_leaf=has_context)
    return call_contexts(leaf for leaf in leaves if has_context(leaf))


class KernelOperator(lx.AbstractLinearOperator):
    """``K(X, X)`` as a symmetric PSD operator, applied by row blocks.

    Attributes:
        kernel: A kernel without NumPyro state (see `freeze_kernel`); its
            array leaves are differentiable.
        X: Inputs, shape ``(N, D)``.
        block_size: Rows of ``K`` evaluated per step of the matvec.
    """

    kernel: Kernel
    X: Float[Array, "N D"]
    block_size: int = eqx.field(static=True, default=256)

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " N"]:
        X = self.X

        # a hyperparameter of a frozen kernel can be a float64 scalar that
        # loses its weak type inside a lineax solve, so the row is cast to the
        # operator's dtype (float32 data under x64; pyrox#551)
        dtype = X.dtype

        @jax.checkpoint
        def row(x: Float[Array, " D"]) -> Float[Array, ""]:
            k_row = self.kernel(x[None, :], X)[0].astype(dtype)
            return einx.dot("n, n ->", k_row, vector)

        return jax.lax.map(row, X, batch_size=min(self.block_size, X.shape[0]))

    def as_matrix(self) -> Float[Array, "N N"]:
        return self.kernel(self.X, self.X)

    def transpose(self) -> KernelOperator:
        return self

    def in_structure(self) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct((self.X.shape[0],), self.X.dtype)

    def out_structure(self) -> jax.ShapeDtypeStruct:
        return self.in_structure()


lx.is_symmetric.register(KernelOperator)(lambda _operator: True)
lx.is_positive_semidefinite.register(KernelOperator)(lambda _operator: True)
lx.is_negative_semidefinite.register(KernelOperator)(lambda _operator: False)
lx.is_diagonal.register(KernelOperator)(lambda _operator: False)
lx.is_tridiagonal.register(KernelOperator)(lambda _operator: False)
lx.has_unit_diagonal.register(KernelOperator)(lambda _operator: False)
lx.is_lower_triangular.register(KernelOperator)(lambda _operator: False)
lx.is_upper_triangular.register(KernelOperator)(lambda _operator: False)
lx.linearise.register(KernelOperator)(lambda operator: operator)
lx.materialise.register(KernelOperator)(lambda operator: operator)
# A kernel matrix is real, so its conjugate is itself; LSMR and some
# adjoints take it (pyrox#554).
lx.conj.register(KernelOperator)(lambda operator: operator)


@lx.diagonal.register(KernelOperator)
def _(operator: KernelOperator) -> Float[Array, " N"]:
    return operator.kernel.diag(operator.X).astype(operator.X.dtype)


@gaussx_linalg.submatrix.register(KernelOperator)
def _(
    operator: KernelOperator, row_idx: Int[Array, " R"], col_idx: Int[Array, " C"]
) -> Float[Array, "R C"]:
    # K[I, J] = k(X_I, X_J): R × C kernel evaluations, never K itself. A solver
    # that reads a few rows per step (stochastic dual descent) lives on it.
    X = operator.X
    if row_idx.shape[0] == 0 or col_idx.shape[0] == 0:
        # einx, inside the kernels, rejects zero-length axes
        return jnp.zeros((row_idx.shape[0], col_idx.shape[0]), X.dtype)
    return operator.kernel(X[row_idx], X[col_idx]).astype(X.dtype)


@lx.tridiagonal.register(KernelOperator)
def _(
    operator: KernelOperator,
) -> tuple[Float[Array, " N"], Float[Array, " N-1"], Float[Array, " N-1"]]:
    X = operator.X

    def pair(left: Float[Array, " D"], right: Float[Array, " D"]) -> Float[Array, ""]:
        return operator.kernel(left[None, :], right[None, :])[0, 0]

    # K_{n, n+1} = k(x_n, x_{n+1}), O(N) kernel evaluations, never K itself
    off_diagonal = jax.vmap(pair)(X[:-1], X[1:])
    # K is symmetric, so the lower and upper bands agree
    return operator.kernel.diag(X), off_diagonal, off_diagonal


def matrix_free_operator(
    kernel: Kernel,
    X: Float[Array, "N D"],
    diagonal: Float[Array, ""],
    *,
    block_size: int = 256,
) -> lx.AbstractLinearOperator:
    r"""$K_{\text{op}} + d\,I$ as a PSD-tagged `lineax.AddLinearOperator`.

    Args:
        kernel: A kernel without NumPyro state (see `freeze_kernel`).
        X: Inputs, shape ``(N, D)``.
        diagonal: The scalar $d$ on the diagonal, e.g. ``jitter + noise_var``.
        block_size: Rows of ``K`` per matvec step.

    Returns:
        ``TaggedLinearOperator(KernelOperator + d I, PSD)``;
        `gaussx_linalg.split_diagonal` inverts it.
    """
    K_op = KernelOperator(kernel, X, block_size)
    identity = lx.IdentityLinearOperator(K_op.in_structure())
    scaled = identity * jnp.asarray(diagonal, dtype=X.dtype)
    return lx.TaggedLinearOperator(K_op + scaled, _PSD_TAGS)
