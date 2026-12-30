r"""Matrix-free kernel operator for exact GPs at large ``n`` (P4, pyrox#277).

`GPPrior` with ``matrix_free=True`` builds its system as

$$
\hat K = K_{\text{op}} + (\text{jitter} + \sigma^2)\,I ,
$$

a `lineax.AddLinearOperator` of the kernel operator below and a scaled
identity (a diagonal, when the noise differs between readings). ``K`` is never
formed: a matvec evaluates ``K`` one row block at a time,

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

import dataclasses
from contextlib import AbstractContextManager
from typing import Any, cast

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
from jaxtyping import Array, Bool, Float, Int
from pyrox._core import call_contexts

from pyrox_gp._masks import keep_observed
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


def pyrox_kernels(kernel: object, method: str = "_get_context") -> list[Any]:
    """Every part of ``kernel`` with that method, also those a part holds itself.

    A part such as `ChangePoints` lists the kernels it holds as ``child_kernels``.
    """

    def is_part(node: object) -> bool:
        return hasattr(node, method)

    found = []
    for leaf in jax.tree.leaves(kernel, is_leaf=is_part):
        if is_part(leaf):
            found.append(leaf)
            for child in getattr(leaf, "child_kernels", ()):
                found.extend(pyrox_kernels(child, method))
    return found


def _has_frozen_twin(node: object) -> bool:
    """Whether ``frozen()`` gives the kernel that ``__call__`` and ``diag`` evaluate.

    Not for a class without ``_frozen_cls``, nor for a subclass that changes the
    kernel and inherits the ``_frozen_cls`` of its parent.
    """
    order = type(node).__mro__

    def owner(*names: str) -> int:
        found = (
            i for i, cls in enumerate(order) for name in names if name in vars(cls)
        )
        return next(found, len(order))

    return owner("_frozen_cls", "frozen") <= owner("__call__", "diag")


def try_freeze_kernel(kernel: Kernel) -> Kernel | None:
    """`freeze_kernel`, or ``None`` for a kernel without a kernellib counterpart.

    ``None`` comes before any parameter is read, so no prior is drawn for it.
    """
    if not all(_has_frozen_twin(node) for node in pyrox_kernels(kernel)):
        return None
    try:
        return freeze_kernel(kernel)
    except NotImplementedError:
        return None


def with_fitted_kernel[PriorT: eqx.Module](
    prior: PriorT, frozen: Kernel | None
) -> PriorT:
    """``prior`` with ``frozen``, its kernel from `try_freeze_kernel`, if any.

    A fitted model holds this copy. The parameters of a `pyrox_gp` kernel belong to
    one Python object, so a copy of it, out of a file or out of ``jit``, has none; a
    plain kernel is only its arrays. Freeze inside the fit's
    `composite_call_context`, so that a prior on a hyperparameter gives the draw of
    the fit.
    """
    if frozen is None:
        return prior
    return dataclasses.replace(cast(Any, prior), kernel=frozen)


def composite_call_context(
    kernel: Kernel | tuple[Kernel, ...],
) -> AbstractContextManager[None]:
    """`pyrox._core.call_context` for a composite kernel, or for several kernels.

    ``k1 + k2`` is a kernellib kernel with no per-call cache of its own, so
    `call_context` is a no-op on it and each evaluation would draw the priors
    of ``k1`` and ``k2`` again. This holds one context open for every `pyrox_gp`
    kernel inside.
    """
    return call_contexts(pyrox_kernels(kernel))


class KernelOperator(lx.AbstractLinearOperator):
    """``K(X, X)`` as a symmetric PSD operator, applied by row blocks.

    Attributes:
        kernel: A kernel without NumPyro state (see `freeze_kernel`); its
            array leaves are differentiable.
        X: Inputs, shape ``(N, D)``.
        block_size: Rows of ``K`` evaluated per step of the matvec.
        mask: ``True`` for the rows that exist, or ``None`` for all of them. The
            rows and columns of the others are zero, so the operator is ``M K M``.
    """

    kernel: Kernel
    X: Float[Array, "N D"]
    block_size: int = eqx.field(static=True, default=256)
    mask: Bool[Array, " N"] | None = None

    def mv(self, vector: Float[Array, " N"]) -> Float[Array, " N"]:
        X = self.X
        # M K M v
        vector = keep_observed(vector, self.mask)

        # a hyperparameter of a frozen kernel can be a float64 scalar that
        # loses its weak type inside a lineax solve, so the row is cast to the
        # operator's dtype (float32 data under x64; pyrox#551)
        dtype = X.dtype

        @jax.checkpoint
        def row(x: Float[Array, " D"]) -> Float[Array, ""]:
            k_row = self.kernel(x[None, :], X)[0].astype(dtype)
            return einx.dot("n, n ->", k_row, vector)

        product = jax.lax.map(row, X, batch_size=min(self.block_size, X.shape[0]))
        return keep_observed(product, self.mask)

    def as_matrix(self) -> Float[Array, "N N"]:
        K = keep_observed(self.kernel(self.X, self.X), self.mask)
        return K if self.mask is None else jnp.where(self.mask[:, None], K, 0.0)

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
    diagonal = operator.kernel.diag(operator.X).astype(operator.X.dtype)
    return keep_observed(diagonal, operator.mask)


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
    block = operator.kernel(X[row_idx], X[col_idx]).astype(X.dtype)
    if operator.mask is None:
        return block
    observed = operator.mask[row_idx][:, None] & operator.mask[col_idx][None, :]
    return jnp.where(observed, block, 0.0)


@lx.tridiagonal.register(KernelOperator)
def _(
    operator: KernelOperator,
) -> tuple[Float[Array, " N"], Float[Array, " N-1"], Float[Array, " N-1"]]:
    X = operator.X

    def pair(left: Float[Array, " D"], right: Float[Array, " D"]) -> Float[Array, ""]:
        return operator.kernel(left[None, :], right[None, :])[0, 0]

    # K_{n, n+1} = k(x_n, x_{n+1}), O(N) kernel evaluations, never K itself
    off_diagonal = jax.vmap(pair)(X[:-1], X[1:])
    if operator.mask is not None:
        off_diagonal = keep_observed(
            off_diagonal, operator.mask[:-1] & operator.mask[1:]
        )
    # K is symmetric, so the lower and upper bands agree
    diagonal = keep_observed(operator.kernel.diag(X), operator.mask)
    return diagonal, off_diagonal, off_diagonal


def matrix_free_operator(
    kernel: Kernel,
    X: Float[Array, "N D"],
    diagonal: Float[Array, ""] | Float[Array, " N"],
    *,
    block_size: int = 256,
    mask: Bool[Array, " N"] | None = None,
) -> lx.AbstractLinearOperator:
    r"""$K_{\text{op}} + \mathrm{diag}(d)$ as a PSD-tagged `lineax.AddLinearOperator`.

    Args:
        kernel: A kernel without NumPyro state (see `freeze_kernel`).
        X: Inputs, shape ``(N, D)``.
        diagonal: The numbers $d$ on the diagonal, e.g. ``jitter + noise_var``:
            one scalar, or one per input.
        block_size: Rows of ``K`` per matvec step.
        mask: ``True`` for the rows that exist (see `KernelOperator`); the
            ``diagonal`` of the others should be 1.

    Returns:
        ``TaggedLinearOperator(KernelOperator + diag(d), PSD)``;
        `gaussx_linalg.split_diagonal` inverts it.
    """
    K_op = KernelOperator(kernel, X, block_size, mask)
    shift = jnp.asarray(diagonal, dtype=X.dtype)
    if shift.ndim == 0:
        shift_op = lx.IdentityLinearOperator(K_op.in_structure()) * shift
    else:
        shift_op = lx.DiagonalLinearOperator(shift)
    return lx.TaggedLinearOperator(K_op + shift_op, _PSD_TAGS)


def weighted_cross(
    kernel: Kernel,
    weights: Float[Array, "J T"],
    X_star: Float[Array, "T D"],
    X: Float[Array, "N D"],
    *,
    block_size: int = 256,
) -> Float[Array, "J N"]:
    r"""$A\,K(X_*, X)$ for $J$ weighted sums over the rows of $X_*$.

    The columns are evaluated in blocks, so the memory is ``block_size`` times
    ``T`` and not ``T`` times ``N``. A kernel without a plain counterpart (see
    `freeze_kernel`) can't be read inside the loop and is evaluated whole.
    """
    frozen = try_freeze_kernel(kernel)
    if frozen is None:
        return einx.dot("j t, t n -> j n", weights, kernel(X_star, X))
    weights = weights.astype(X.dtype)

    @jax.checkpoint
    def column(x: Float[Array, " D"]) -> Float[Array, " J"]:
        # A k(X_*, x)
        cross = frozen(X_star, x[None, :])[:, 0].astype(X.dtype)
        return einx.dot("j t, t -> j", weights, cross)

    columns = jax.lax.map(column, X, batch_size=min(block_size, X.shape[0]))
    return einx.id("n j -> j n", columns)


def _untagged(operator: lx.AbstractLinearOperator) -> lx.AbstractLinearOperator:
    """The operator inside any number of `lineax.TaggedLinearOperator`."""
    while isinstance(operator, lx.TaggedLinearOperator):
        operator = operator.operator
    return operator
