"""Multi-output Gaussian-process kernels and inducing structures.

These classes keep output mixing explicit instead of hiding it inside a
specialized model. Independent latent kernels stay reusable, while the
multi-output surface exposes the coregionalization matrices and the
Kronecker-style factors that later solvers can exploit.

The ``*_operator`` methods return structure-preserving
`lineax.AbstractLinearOperator` objects built from ``gaussx``
primitives (`gaussx_linalg.Kronecker`, `gaussx_linalg.sum_operator`,
`gaussx_linalg.BlockDiag`) so downstream solvers and log-determinant
strategies can exploit the block / Kronecker structure. Each method also
exposes a dense counterpart (``cross_covariance``, ``K_uu``, ...) for
users who want the materialized matrix.
"""

from __future__ import annotations

import functools

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from gaussx_infer import oilmm_back_project, oilmm_project
from gaussx_linalg import BlockDiag, Kronecker, sum_operator
from jaxtyping import Array, Float

from pyrox_gp._kernel_operator import composite_call_context
from pyrox_gp._protocols import Kernel


def _validate_mixing(mixing: Float[Array, "P Q"]) -> None:
    if mixing.ndim != 2:
        raise ValueError("mixing must have shape (num_outputs, num_latents).")


def _validate_kernel_count(kernels: tuple[Kernel, ...], num_latents: int) -> None:
    if not kernels:
        raise ValueError("kernels must contain at least one latent kernel.")
    if len(kernels) != num_latents:
        raise ValueError(
            "kernels must contain exactly one kernel per latent process; "
            f"got {len(kernels)} kernels for {num_latents} latent processes."
        )


def _has_scope(node: object) -> bool:
    return hasattr(node, "_pyrox_scope_name")


def _validate_kernel_scopes_unique(kernels: tuple[Kernel, ...]) -> None:
    """Reject distinct `PyroxModule` kernels that share a pyrox scope.

    Multi-output kernel collections accept a tuple of latent kernels.
    Two distinct `pyrox.PyroxModule`-based kernels that share the
    same ``pyrox_name`` (e.g. two ``RBF()`` instances both defaulting to
    ``"RBF"``) collide on **two** kinds of NumPyro sites:

    * `pyrox_sample` (priors): identical ``RBF.variance`` site
      names raise the NumPyro duplicate-site error in a single trace.
    * `pyrox_param` (deterministic hyperparameters): identical
      ``RBF.lengthscale`` ``numpyro.param`` registrations are silently
      *tied* by the param store — the second registration receives the
      first kernel's value, corrupting any multi-latent fit (SVI, MAP)
      where the latents are meant to vary independently.

    The second failure mode is silent and the more dangerous one, so
    this validator does **not** require priors to be set. Any two
    distinct `PyroxModule` instances sharing a scope are
    flagged. Reusing the same instance across slots (intentional
    hyperparameter tying) is fine. Pure `equinox.Module` kernels
    (no ``_pyrox_scope_name``) are silently allowed since they cannot
    register NumPyro sites.

    The error message points the user at the two fixes: reuse one
    instance for tying, or set distinct ``pyrox_name`` values per
    latent, e.g. ``RBF(pyrox_name='RBF_q0')``.
    """
    scope_to_owner: dict[str, tuple[int, int]] = {}  # scope -> (id, position)
    collisions: list[tuple[int, int, str]] = []  # (q1, q2, scope)
    # a latent kernel can be a sum or product, which holds its parts
    parts = [
        (q, part)
        for q, kernel in enumerate(kernels)
        for part in jax.tree.leaves(kernel, is_leaf=_has_scope)
        if _has_scope(part)
    ]
    for q, part in parts:
        scope = part._pyrox_scope_name()
        prior_id, prior_q = scope_to_owner.setdefault(scope, (id(part), q))
        if prior_id != id(part):  # else the same instance: intentional tying
            collisions.append((prior_q, q, scope))
    if collisions:
        offenders = ", ".join(
            f"positions {q1} and {q2} share scope {scope!r}"
            for q1, q2, scope in collisions
        )
        raise ValueError(
            f"distinct latent kernel instances share pyrox scope name(s): "
            f"{offenders}. Each PyroxModule kernel registers `pyrox_param` "
            f"and `pyrox_sample` sites under its scope name, so two "
            f"distinct instances sharing one scope would silently tie "
            f"`numpyro.param` hyperparameters (deterministic case) or "
            f"raise the duplicate-site error (priored case) under a "
            f"NumPyro trace. Either reuse one kernel instance to tie "
            f"hyperparameters across latents, or set distinct "
            f"`pyrox_name` values per kernel (e.g. "
            f"`RBF(pyrox_name='RBF_q0')`, `RBF(pyrox_name='RBF_q1')`)."
        )


def _require_all_zero_concrete(arr: Float[Array, " ..."], *, name: str) -> None:
    """Require that ``arr`` is concretely all zero; raise otherwise.

    Used to reject `ICMKernel` with a non-zero ``kappa`` in
    constructors that drop the ``diag(kappa)`` term (e.g.
    `MultiOutputInducingVariables.from_kernel`). Under
    ``jax.jit`` / ``jax.vmap`` the array is a tracer and cannot be
    materialized — in that case we skip the check (consistent with
    `_check_nonnegative_concrete`).
    """
    try:
        concrete = np.asarray(arr)
    except jax.errors.TracerArrayConversionError:
        return
    if (concrete != 0).any():
        raise ValueError(
            f"{name} must be None or all zeros for this construction; "
            f"the extra `diag(kappa)` term would be silently dropped and "
            f"produce inconsistent K_ff / K_uu / K_uf. Either set "
            f"`kappa=None` (or all zeros) on the ICMKernel, or use the "
            f"dense multi-output workflow that keeps `kappa`."
        )


def _check_nonnegative_concrete(arr: Float[Array, " ..."], *, name: str) -> None:
    """Best-effort nonnegativity check for an array that may be traced.

    Materializes the value via `numpy.asarray` and asserts no
    entry is negative. Under ``jax.jit`` / ``jax.vmap`` the array is a
    tracer and cannot be materialized — in that case we silently skip
    the check; the caller is responsible for keeping the value valid
    inside a transformation.
    """
    try:
        concrete = np.asarray(arr)
    except jax.errors.TracerArrayConversionError:
        return
    if (concrete < 0).any():
        raise ValueError(
            f"{name} must be nonnegative for the resulting matrix to remain "
            f"positive semi-definite; got entries < 0."
        )


def _psd_matrix_op(M: Float[Array, "R R"]) -> lx.MatrixLinearOperator:
    """Wrap a square PSD matrix as a tagged lineax operator."""
    return lx.MatrixLinearOperator(M, tags=lx.positive_semidefinite_tag)


def _matrix_op(M: Float[Array, "R C"]) -> lx.MatrixLinearOperator:
    """Wrap a (possibly rectangular) matrix as an untagged lineax operator.

    Used for cross-covariance blocks where the ``positive_semidefinite``
    tag would be wrong and trigger a ``lineax`` shape check against
    symmetry.
    """
    return lx.MatrixLinearOperator(M)


def _kron_block_op(
    B: Float[Array, "P P"],
    K: Float[Array, "R C"],
    *,
    psd_K: bool,
) -> lx.MatrixLinearOperator:
    """Wrap the per-latent Kronecker factors with appropriate tags.

    ``B`` is always square PSD. The caller must declare whether ``K`` is
    PSD via ``psd_K`` — true only for the train-train Gram (``X1 is X2``).
    A square but non-symmetric cross-covariance (``N1 == N2`` with
    ``X1 != X2``) is *not* PSD, so shape alone is not a safe inference.
    """
    B_op = _psd_matrix_op(B)
    K_op = _psd_matrix_op(K) if psd_K else _matrix_op(K)
    return Kronecker(B_op, K_op)  # ty: ignore[invalid-return-type]


class LMCKernel(eqx.Module):
    """Linear model of coregionalization for vector-valued GPs.

    Each output is a linear combination of latent scalar GPs:
    ``f_p(x) = sum_q W[p, q] g_q(x)``. The cross-output covariance is
    ``Cov[f_p(x), f_{p'}(x')] = sum_q (w_q w_q^T)[p, p'] k_q(x, x')``.
    """

    kernels: tuple[Kernel, ...]
    mixing: Float[Array, "P Q"]

    def __check_init__(self) -> None:
        _validate_mixing(self.mixing)
        _validate_kernel_count(self.kernels, self.mixing.shape[1])
        _validate_kernel_scopes_unique(self.kernels)

    @property
    def num_outputs(self) -> int:
        """Number of observed output channels ``P``."""
        return self.mixing.shape[0]

    @property
    def num_latents(self) -> int:
        """Number of latent scalar GPs ``Q``."""
        return self.mixing.shape[1]

    def coregionalization_matrix(self, q: int) -> Float[Array, "P P"]:
        """Return the rank-1 coregionalization matrix ``w_q w_q^T``."""
        if not 0 <= q < self.num_latents:
            raise IndexError(f"latent index out of range: {q}")
        column = self.mixing[:, q]
        return einx.dot("i, j -> i j", column, column)

    def kronecker_factors(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> tuple[tuple[Float[Array, "P P"], Float[Array, "N1 N2"]], ...]:
        """Return ``(B_q, K_q(X1, X2))`` factors for each latent process.

        All latent kernel evaluations share one per-call context per
        unique kernel instance, so reusing the same kernel across latents
        (for hyperparameter tying) registers each sample site exactly once.
        """
        with composite_call_context(self.kernels):
            return tuple(
                (self.coregionalization_matrix(q), kernel(X1, X2))
                for q, kernel in enumerate(self.kernels)
            )

    def output_covariance(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "P P N1 N2"]:
        """Return output-pair covariance blocks with shape ``(P, P, N1, N2)``."""
        # Per-latent outer product B_q ⊗ K_q → (P, P, N1, N2).
        terms = [
            einx.multiply("p1 p2, n1 n2 -> p1 p2 n1 n2", B_q, K_q)
            for B_q, K_q in self.kronecker_factors(X1, X2)
        ]
        return functools.reduce(jnp.add, terms)

    def cross_covariance_operator(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> lx.AbstractLinearOperator:
        """Return ``Cov[vec(F(X1)), vec(F(X2))]`` as a sum-of-Kroneckers operator.

        The returned operator preserves the per-latent Kronecker structure
        so structure-aware solvers can avoid materializing the full
        ``(P*N1, P*N2)`` matrix.
        """
        psd_K = X1 is X2
        terms = [
            _kron_block_op(B_q, K_q, psd_K=psd_K)
            for B_q, K_q in self.kronecker_factors(X1, X2)
        ]
        if len(terms) == 1:
            return terms[0]
        return sum_operator(*terms)

    def cross_covariance(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "PN1 PN2"]:
        """Return the dense covariance of ``vec(F(X1))`` and ``vec(F(X2))``."""
        return self.cross_covariance_operator(X1, X2).as_matrix()

    def full_covariance_operator(
        self, X: Float[Array, "N D"]
    ) -> lx.AbstractLinearOperator:
        """Return the Gram operator for isotopic multi-output observations."""
        return self.cross_covariance_operator(X, X)

    def full_covariance(self, X: Float[Array, "N D"]) -> Float[Array, "PN PN"]:
        """Return the dense Gram matrix for isotopic multi-output observations."""
        return self.full_covariance_operator(X).as_matrix()

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, "N P"]:
        """Return per-input, per-output marginal variances with shape ``(N, P)``."""
        with composite_call_context(self.kernels):
            # Per-latent variance kₙ ⊗ wₚ² → (N, P), summed over latents.
            terms = [
                einx.multiply(
                    "n, p -> n p", kernel.diag(X), jnp.square(self.mixing[:, q])
                )
                for q, kernel in enumerate(self.kernels)
            ]
        return functools.reduce(jnp.add, terms)


class ICMKernel(eqx.Module):
    """Intrinsic coregionalization model with one shared latent kernel.

    The cross-output covariance is ``kron(B, k(X1, X2))`` with
    ``B = W W^T + diag(kappa)``. When ``kappa is None`` the extra diagonal
    term is omitted.
    """

    kernel: Kernel
    mixing: Float[Array, "P Q"]
    kappa: Float[Array, " P"] | None = None

    def __check_init__(self) -> None:
        _validate_mixing(self.mixing)
        if self.kappa is not None:
            if self.kappa.shape != (self.mixing.shape[0],):
                raise ValueError(
                    "kappa must have shape (num_outputs,) when provided; "
                    f"got {self.kappa.shape}."
                )
            # ``B = W W^T + diag(kappa)`` is downstream wrapped with the
            # PSD tag (``_psd_matrix_op``). ``W W^T`` is PSD by
            # construction, but a negative ``kappa`` entry can pull
            # ``B`` out of PSD and silently break Cholesky-based solver
            # paths. Reject at construction when the value is concrete;
            # under ``jax.jit`` the check is a no-op (see
            # `_check_nonnegative_concrete`).
            _check_nonnegative_concrete(self.kappa, name="ICMKernel.kappa")

    @property
    def num_outputs(self) -> int:
        """Number of observed output channels ``P``."""
        return self.mixing.shape[0]

    @property
    def num_latents(self) -> int:
        """Number of latent scalar GPs ``Q``."""
        return self.mixing.shape[1]

    def coregionalization_matrix(self) -> Float[Array, "P P"]:
        """Return ``B = W W^T + diag(kappa)``."""
        # B = W Wᵀ + diag(κ), the matrix that `Index` looks up reading by reading
        kappa = self.kappa
        if kappa is None:
            kappa = jnp.zeros(self.num_outputs, self.mixing.dtype)
        return kl.Index(self.mixing, kappa).covariance()

    def kronecker_factors(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> tuple[Float[Array, "P P"], Float[Array, "N1 N2"]]:
        """Return the shared ``(B, K(X1, X2))`` Kronecker factors."""
        with composite_call_context(self.kernel):
            return self.coregionalization_matrix(), self.kernel(X1, X2)

    def output_covariance(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "P P N1 N2"]:
        """Return output-pair covariance blocks with shape ``(P, P, N1, N2)``."""
        B, K = self.kronecker_factors(X1, X2)
        # Outer product B ⊗ K → (P, P, N1, N2).
        return einx.multiply("p1 p2, n1 n2 -> p1 p2 n1 n2", B, K)

    def cross_covariance_operator(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Kronecker:
        """Return ``Cov[vec(F(X1)), vec(F(X2))]`` as a ``Kronecker`` operator.

        The ``kron(B, K)`` structure lets downstream solvers apply
        `gaussx_infer.kronecker_mll` and related Kronecker-exact routines
        instead of materializing a ``(P*N1, P*N2)`` matrix.
        """
        B, K = self.kronecker_factors(X1, X2)
        return _kron_block_op(B, K, psd_K=X1 is X2)  # ty: ignore[invalid-return-type]

    def cross_covariance(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "PN1 PN2"]:
        """Return the dense covariance of ``vec(F(X1))`` and ``vec(F(X2))``."""
        return self.cross_covariance_operator(X1, X2).as_matrix()

    def full_covariance_operator(self, X: Float[Array, "N D"]) -> Kronecker:
        """Return the Gram operator for isotopic multi-output observations."""
        return self.cross_covariance_operator(X, X)

    def full_covariance(self, X: Float[Array, "N D"]) -> Float[Array, "PN PN"]:
        """Return the dense Gram matrix for isotopic multi-output observations."""
        return self.full_covariance_operator(X).as_matrix()

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, "N P"]:
        """Return per-input, per-output marginal variances with shape ``(N, P)``."""
        with composite_call_context(self.kernel):
            # kₙ ⊗ diag(B)ₚ → (N, P) marginal variances.
            return einx.multiply(
                "n, p -> n p",
                self.kernel.diag(X),
                jnp.diag(self.coregionalization_matrix()),
            )


class OILMMKernel(eqx.Module):
    """Orthogonal instantaneous linear mixing model.

    The latent GP kernels stay independent. Orthogonal mixing makes it
    possible to project observations into latent space and run ``Q`` scalar
    GP problems instead of one monolithic multi-output solve. Observation
    noise lives in a separate `pyrox_gp.Likelihood`; this class
    returns noise-free signal covariance, matching the LMC/ICM convention.

    Pass ``check_orthogonal=True`` to verify ``W^T W ≈ I`` at
    construction — useful as a defensive check when ``W`` comes from
    an external computation that may drift off the Stiefel manifold.
    """

    kernels: tuple[Kernel, ...]
    mixing: Float[Array, "P Q"]
    check_orthogonal: bool = eqx.field(static=True, default=False)

    def __check_init__(self) -> None:
        _validate_mixing(self.mixing)
        _validate_kernel_count(self.kernels, self.mixing.shape[1])
        if self.mixing.shape[1] > self.mixing.shape[0]:
            raise ValueError(
                "orthogonal mixing requires num_latents <= num_outputs to form "
                "a valid semi-orthogonal mixing matrix; "
                f"got {self.mixing.shape[1]} latents and "
                f"{self.mixing.shape[0]} outputs."
            )
        if self.check_orthogonal and not self.is_orthogonal():
            raise ValueError(
                "mixing must satisfy W^T W ≈ I when check_orthogonal=True. "
                "Project via `jnp.linalg.qr(W)[0]` before construction, or "
                "pass check_orthogonal=False to bypass."
            )
        _validate_kernel_scopes_unique(self.kernels)

    @property
    def num_outputs(self) -> int:
        """Number of observed output channels ``P``."""
        return self.mixing.shape[0]

    @property
    def num_latents(self) -> int:
        """Number of latent scalar GPs ``Q``."""
        return self.mixing.shape[1]

    def is_orthogonal(self, *, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
        """Whether the current mixing matrix satisfies ``W^T W ≈ I``.

        Returns a Python ``bool`` via a host sync; not usable inside
        ``jax.jit`` / ``jax.vmap``.
        """
        # Wᵀ W: contract the shared output axis p.
        gram = einx.dot("p q, p r -> q r", self.mixing, self.mixing)
        eye = jnp.eye(self.num_latents, dtype=self.mixing.dtype)
        return bool(jnp.allclose(gram, eye, atol=atol, rtol=rtol))

    def project(
        self,
        Y: Float[Array, "N P"],
        noise_var: Float[Array, " P"] | float,
    ) -> tuple[Float[Array, "N Q"], Float[Array, " Q"]]:
        """Project observations to latent space + per-latent noise variances.

        Delegates to `gaussx_infer.oilmm_project`. Returns
        ``(Y_latent, noise_latent)`` with shapes ``(N, Q)`` and ``(Q,)``;
        the per-latent noise is ``noise_latent = (W**2).T @ noise_var``.
        """
        if Y.ndim != 2 or Y.shape[1] != self.num_outputs:
            raise ValueError(
                f"Y must have shape (N, {self.num_outputs}); got {Y.shape}."
            )
        return oilmm_project(Y, self.mixing, noise_var)

    def back_project(
        self,
        f_means: Float[Array, "N Q"],
        f_vars: Float[Array, "N Q"],
    ) -> tuple[Float[Array, "N P"], Float[Array, "N P"]]:
        """Back-project latent GP predictive ``(means, vars)`` to output space.

        Delegates to `gaussx_infer.oilmm_back_project`.
        """
        return oilmm_back_project(f_means, f_vars, self.mixing)

    def independent_gps(self) -> tuple[Kernel, ...]:
        """Return the latent scalar GP kernels used after projection."""
        return self.kernels

    def signal_factors(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> tuple[tuple[Float[Array, "P P"], Float[Array, "N1 N2"]], ...]:
        """Return the latent signal factors before any observation noise.

        All latent kernel evaluations share one per-call context per
        unique kernel instance, mirroring `LMCKernel.kronecker_factors`.
        """
        with composite_call_context(self.kernels):
            return tuple(
                (
                    einx.dot("i, j -> i j", self.mixing[:, q], self.mixing[:, q]),
                    kernel(X1, X2),
                )
                for q, kernel in enumerate(self.kernels)
            )

    def signal_covariance_operator(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> lx.AbstractLinearOperator:
        """Return the noise-free signal covariance as a structured operator."""
        psd_K = X1 is X2
        terms = [
            _kron_block_op(B_q, K_q, psd_K=psd_K)
            for B_q, K_q in self.signal_factors(X1, X2)
        ]
        if len(terms) == 1:
            return terms[0]
        return sum_operator(*terms)

    def signal_covariance(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "PN1 PN2"]:
        """Return the dense noise-free signal covariance matrix."""
        return self.signal_covariance_operator(X1, X2).as_matrix()

    # LMC / ICM-parity aliases — OILMM's "signal covariance" is the
    # noise-free vec-cross covariance, same semantics as
    # ``LMCKernel.cross_covariance`` since noise is no longer kernel-side.
    cross_covariance_operator = signal_covariance_operator
    cross_covariance = signal_covariance

    def full_covariance_operator(
        self, X: Float[Array, "N D"]
    ) -> lx.AbstractLinearOperator:
        """Return the noise-free Gram operator for isotopic observations."""
        return self.signal_covariance_operator(X, X)

    def full_covariance(self, X: Float[Array, "N D"]) -> Float[Array, "PN PN"]:
        """Return the dense noise-free Gram matrix."""
        return self.full_covariance_operator(X).as_matrix()

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, "N P"]:
        """Return per-input, per-output marginal signal variances."""
        with composite_call_context(self.kernels):
            # Per-latent variance kₙ ⊗ wₚ² → (N, P), summed over latents.
            terms = [
                einx.multiply(
                    "n, p -> n p", kernel.diag(X), jnp.square(self.mixing[:, q])
                )
                for q, kernel in enumerate(self.kernels)
            ]
        return functools.reduce(jnp.add, terms)


class SharedInducingPoints(eqx.Module):
    """Shared inducing inputs for multi-output latent GP collections."""

    locations: Float[Array, "M D"]

    def __check_init__(self) -> None:
        if self.locations.ndim != 2:
            raise ValueError("locations must have shape (num_inducing, input_dim).")

    @property
    def num_inducing(self) -> int:
        """Number of inducing inputs ``M`` shared by all latent processes."""
        return self.locations.shape[0]

    def latent_covariances(
        self, kernels: tuple[Kernel, ...]
    ) -> tuple[Float[Array, "M M"], ...]:
        """Return one inducing covariance block per latent kernel.

        Shares a per-call context per unique kernel instance so a kernel
        reused across latents registers its sample sites once.
        """
        if not kernels:
            raise ValueError("kernels must be non-empty.")
        _validate_kernel_scopes_unique(kernels)
        with composite_call_context(kernels):
            return tuple(kernel(self.locations, self.locations) for kernel in kernels)

    def K_uu_operator(self, kernels: tuple[Kernel, ...]) -> BlockDiag:
        """Return the block-diagonal inducing covariance as a ``BlockDiag``.

        Downstream solvers decompose a ``(Q*M, Q*M)`` solve into ``Q``
        independent ``(M, M)`` solves via the ``block_diagonal_tag``.
        """
        if not kernels:
            raise ValueError("kernels must be non-empty.")
        _validate_kernel_scopes_unique(kernels)
        with composite_call_context(kernels):
            blocks = tuple(
                _psd_matrix_op(kernel(self.locations, self.locations))
                for kernel in kernels
            )
        return BlockDiag(*blocks)

    def K_uu(self, kernels: tuple[Kernel, ...]) -> Float[Array, "QM QM"]:
        """Materialize the block-diagonal inducing covariance over all latents."""
        return self.K_uu_operator(kernels).as_matrix()

    def cross_covariances(
        self,
        X: Float[Array, "N D"],
        kernels: tuple[Kernel, ...],
    ) -> tuple[Float[Array, "M N"], ...]:
        """Return one ``K(Z, X)`` block per latent kernel."""
        if not kernels:
            raise ValueError("kernels must be non-empty.")
        _validate_kernel_scopes_unique(kernels)
        with composite_call_context(kernels):
            return tuple(kernel(self.locations, X) for kernel in kernels)

    def inducing_blocks(
        self,
        X: Float[Array, "N D"],
        kernels: tuple[Kernel, ...],
    ) -> tuple[tuple[Float[Array, "M M"], ...], tuple[Float[Array, "M N"], ...]]:
        """Return ``(K_uu_blocks, K_uf_blocks)`` under one shared context.

        Pairs the per-latent ``K(Z, Z)`` and ``K(Z, X)`` evaluations so
        Pattern B/C kernels with priored hyperparameters register their
        `pyrox_sample` sites once across the K_uu/K_uf pair.
        Calling `latent_covariances` and `cross_covariances`
        sequentially would close and reopen each kernel's per-call
        context between the two calls, clearing the sample-site cache
        and tripping duplicate-site registration under a NumPyro trace
        (or resampling inconsistent hyperparameters under
        `numpyro.handlers.seed`).
        """
        if not kernels:
            raise ValueError("kernels must be non-empty.")
        _validate_kernel_scopes_unique(kernels)
        with composite_call_context(kernels):
            K_uu_blocks = tuple(
                kernel(self.locations, self.locations) for kernel in kernels
            )
            K_uf_blocks = tuple(kernel(self.locations, X) for kernel in kernels)
        return K_uu_blocks, K_uf_blocks


class MultiOutputInducingVariables(eqx.Module):
    """Shared inducing-point structure for LMC-style sparse workflows.

    ``mixing[p, q]`` is the weight with which latent process ``q`` enters
    output ``p``; the block layout of `K_uf` matches that convention.
    ``ICMKernel`` with non-zero ``kappa`` cannot be represented here —
    the extra diagonal does not fit the per-latent factorization.
    """

    inducing: SharedInducingPoints
    mixing: Float[Array, "P Q"]

    def __check_init__(self) -> None:
        _validate_mixing(self.mixing)

    @classmethod
    def from_kernel(
        cls,
        kernel: LMCKernel | ICMKernel,
        inducing: SharedInducingPoints,
    ) -> MultiOutputInducingVariables:
        """Construct from a kernel, sharing its mixing matrix.

        Avoids the footgun of maintaining two independent ``mixing``
        copies that can silently disagree between ``K_ff`` and ``K_uf``.
        Only `LMCKernel` and `ICMKernel` are accepted;
        `OILMMKernel` is rejected because the sparse inducing
        workflow does not currently exploit orthogonal projection.

        `ICMKernel` with non-zero ``kappa`` is rejected: the
        sparse blocks assembled downstream (`K_uu` / `K_uf`)
        do not carry the ``diag(kappa)`` contribution that is present
        in `ICMKernel.K_ff`, so accepting it here would silently
        produce inconsistent covariance terms and underestimate output
        variance. Users who need the ``kappa`` contribution should use
        the dense multi-output solve.
        """
        if isinstance(kernel, (LMCKernel, ICMKernel)):
            if isinstance(kernel, ICMKernel) and kernel.kappa is not None:
                _require_all_zero_concrete(kernel.kappa, name="ICMKernel.kappa")
            return cls(inducing=inducing, mixing=kernel.mixing)
        raise TypeError(
            "from_kernel only accepts LMCKernel or ICMKernel; "
            f"got {type(kernel).__name__}."
        )

    @property
    def num_outputs(self) -> int:
        """Number of observed output channels ``P``."""
        return self.mixing.shape[0]

    @property
    def num_latents(self) -> int:
        """Number of latent scalar GPs ``Q``."""
        return self.mixing.shape[1]

    def K_uu_operator(self, kernels: tuple[Kernel, ...]) -> BlockDiag:
        """Return the block-diagonal inducing covariance as a ``BlockDiag``."""
        _validate_kernel_count(kernels, self.num_latents)
        return self.inducing.K_uu_operator(kernels)

    def K_uu(self, kernels: tuple[Kernel, ...]) -> Float[Array, "QM QM"]:
        """Return the block-diagonal inducing covariance over latent processes."""
        _validate_kernel_count(kernels, self.num_latents)
        return self.inducing.K_uu(kernels)

    def K_uf(
        self,
        X: Float[Array, "N D"],
        kernels: tuple[Kernel, ...],
    ) -> Float[Array, "QM PN"]:
        """Return the inducing-to-output cross-covariance for isotopic outputs.

        The block layout is
        ``K_uf[q*M:(q+1)*M, p*N:(p+1)*N] = mixing[p, q] * k_q(Z, X)``.
        """
        _validate_kernel_count(kernels, self.num_latents)
        latent_blocks = self.inducing.cross_covariances(X, kernels)
        return self._assemble_K_uf(latent_blocks)

    def _assemble_K_uf(
        self, latent_blocks: tuple[Float[Array, "M N"], ...]
    ) -> Float[Array, "QM PN"]:
        """Stack per-latent ``K(Z, X)`` blocks into the ``(Q*M, P*N)`` ``K_uf``."""
        rows = []
        for q, K_zx in enumerate(latent_blocks):
            # Scale K(Z, X) by each output weight, then interleave the output
            # axis into the columns: (P,) ⊙ (M, N) → (M, P·N).
            scaled = einx.multiply("p, m n -> p m n", self.mixing[:, q], K_zx)
            row = einx.id("p m n -> m (p n)", scaled)
            rows.append(row)
        return jnp.concatenate(rows, axis=0)

    def inducing_blocks(
        self,
        X: Float[Array, "N D"],
        kernels: tuple[Kernel, ...],
    ) -> tuple[BlockDiag, Float[Array, "QM PN"]]:
        """Return ``(K_uu_op, K_uf)`` under one shared kernel context.

        Use this in place of separate `K_uu_operator` /
        `K_uf` calls when assembling an SVGP-style sparse
        predictive: it shares one per-call context per unique kernel
        instance across both blocks, so Pattern B/C kernels with priored
        hyperparameters register their `pyrox_sample` sites
        exactly once and the two blocks see the same hyperparameter
        draw. Sequential calls would close the per-call context between
        ``K_uu`` and ``K_uf``, which would re-register sites under a
        NumPyro trace (or resample inconsistent hyperparameters under
        `numpyro.handlers.seed`).
        """
        _validate_kernel_count(kernels, self.num_latents)
        K_uu_blocks, K_uf_blocks = self.inducing.inducing_blocks(X, kernels)
        K_uu_op = BlockDiag(*(_psd_matrix_op(B) for B in K_uu_blocks))
        K_uf = self._assemble_K_uf(K_uf_blocks)
        return K_uu_op, K_uf


__all__ = [
    "ICMKernel",
    "LMCKernel",
    "MultiOutputInducingVariables",
    "OILMMKernel",
    "SharedInducingPoints",
]
