"""Sparse SVGP variational guide families — concrete `Guide` types.

Six guides over the inducing values ``u`` of a `SparseGPPrior`:

* `FullRankGuide` — $q(u) = \\mathcal{N}(m, L_S L_S^\\top)$,
  expressive but ``O(M^3)`` per ELBO call.
* `MeanFieldGuide` — $q(u) = \\mathcal{N}(m, \\mathrm{diag}(s^2))$,
  cheap and easy to optimize but cannot capture cross-correlations between
  inducing values.
* `WhitenedGuide` — $q(v) = \\mathcal{N}(m_v, L_v L_v^\\top)$ in
  whitened coordinates ``v`` such that ``u = L_{ZZ} v``. The KL term is
  against the standard normal and the predictive uses
  `gaussx_infer.whitened_svgp_predict` directly. This is the standard
  parameterization for stable SVGP optimization (Hensman et al., 2015).
* `NaturalGuide` — $q(u) = \\mathcal{N}(m, S)$ parameterized
  in *natural form* $(\\eta_1, \\eta_2)$ with
  $\\eta_1 = S^{-1}m$ and $\\eta_2 = -\\tfrac{1}{2} S^{-1}$.
  Exposes a damped `NaturalGuide.natural_update` for natural-
  gradient and CVI-style workflows that update ``q`` in natural-
  parameter space.
* `DeltaGuide` — point-mass $q(u) = \\delta(u - \\text{loc})$
  for MAP-style workflows. ``log_prob`` is constant and
  `DeltaGuide.kl_divergence` returns the loc-dependent
  $-\\log p(\\text{loc})$ so ``ELL - kl_divergence`` reduces to
  the joint log-density.
* `DecoupledGuide` — any of the above on the first inducing values, and
  further ones that only move the mean (Salimbeni et al., 2018).

All six expose the same building-block interface:

* `sample(key)` — raw draw from ``q(u)`` (or ``q(v)`` for the
  whitened guide; deterministic for `DeltaGuide`). Does not
  touch the NumPyro trace.
* `log_prob(u)` — variational log density at ``u`` (or ``v``).
* `kl_divergence(prior_cov)` — closed-form KL against the inducing
  prior covariance ``K_zz + jitter I``. The whitened guide ignores its
  argument; the KL is against ``N(0, I)``. The delta guide returns the
  loc-dependent ``-log p(loc)``.
* `predict(K_xz, K_zz_op, K_xx_diag)` — predictive mean and
  variance at ``X``. ``K_xz`` and ``K_xx_diag`` come from
  `SparseGPPrior.cross_covariance` and
  `SparseGPPrior.kernel_diag`; ``K_zz_op`` from
  `SparseGPPrior.inducing_operator`.

All Gaussian linear-algebra is delegated to ``gaussx``: natural-parameter
conversions go through `gaussx_infer.natural_to_mean_cov` /
`gaussx_infer.mean_cov_to_natural`, the damped natural update through
`gaussx_infer.damped_natural_update`, log-densities through
`gaussx_infer.gaussian_log_prob`, KL through
`gaussx_infer.gaussian_kl`, and Cholesky through
`gaussx_linalg.cholesky` / `gaussx_linalg.safe_cholesky`. The
`NaturalGuide` ``sample`` / ``log_prob`` paths route through
`pyrox_gauss.MultivariateNormalPrecision` so the precision Cholesky
is used directly without ever materializing $\\Sigma$. The same
primitives back the future natural-gradient and CVI inference paths.

Each guide accepts an optional ``solver`` field
(`gaussx_linalg.AbstractSolverStrategy`). In `FullRankGuide`, `MeanFieldGuide`
and `DeltaGuide` it is the solver of every solve and log-determinant
against the inducing covariance $K_{ZZ}$ in ``predict`` and
``kl_divergence`` (pyrox#560), and of ``log_prob``; ``None`` keeps
today's routes (a Cholesky factor of $K_{ZZ}$, with gaussx's structural
dispatch, so a diagonal $K_{ZZ}$ stays $O(M)$). `WhitenedGuide` uses it
only in ``log_prob``: its ``u = L_{ZZ} v`` needs the Cholesky factor, and
its KL against $\\mathcal{N}(0, I)$ has no $K_{ZZ}$. `NaturalGuide` uses
it on its precision $\\Lambda$.

The sparse ELBO entry point that wires these into NumPyro lands in the
Wave 3 inference issue. Until then the user assembles the ELBO manually:
sample ``u`` (or ``v``) via ``numpyro.sample``, predict ``f`` at the
training inputs, integrate the per-point log-likelihood under
``q(f_n)``, and subtract `kl_divergence`.
"""

from __future__ import annotations

from typing import Any, cast

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from gaussx_infer import (
    damped_natural_update,
    gaussian_kl,
    gaussian_log_prob,
    natural_to_mean_cov,
    sparse_conditional,
    whitened_svgp_predict,
)
from gaussx_linalg import (
    AbstractSolverStrategy,
    DenseSolver,
    cholesky,
    safe_cholesky,
    solve,
    solve_columns,
    solve_matrix,
    symmetrize,
)
from jaxtyping import Array, Float
from pyrox_gauss import MultivariateNormalPrecision

from pyrox_gp._protocols import Guide


def _resolve_solver(
    solver: AbstractSolverStrategy | None,
) -> AbstractSolverStrategy:
    """Default solver pattern shared by all guides — see `SparseGPPrior`."""
    return DenseSolver() if solver is None else solver


def _negsemi_cov_operator(M: Float[Array, "M M"]) -> lx.AbstractLinearOperator:
    """Wrap a symmetric negative-(semi)definite array as a tagged operator."""
    return lx.MatrixLinearOperator(M, lx.negative_semidefinite_tag)


def _possemi_cov_operator(M: Float[Array, "M M"]) -> lx.AbstractLinearOperator:
    """Wrap a symmetric positive-(semi)definite array as a tagged operator."""
    return lx.MatrixLinearOperator(M, lx.positive_semidefinite_tag)


def _full_cov_operator(scale_tril: Float[Array, "M M"]) -> lx.AbstractLinearOperator:
    """Wrap ``L L^T`` as a PSD lineax operator from a Cholesky factor."""
    # S = L Lᵀ: contract the shared (lower-triangular column) axis.
    cov = einx.dot("i j, k j -> i k", scale_tril, scale_tril)
    return lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag)


def _diag_cov_operator(scale: Float[Array, " M"]) -> lx.AbstractLinearOperator:
    """Wrap ``diag(s^2)`` as a PSD lineax operator from a vector of scales."""
    cov = jnp.diag(scale**2)
    return lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag)


class WhitenedMoments(eqx.Module):
    r"""$q(v)$ of a fitted guide, with the factor that its values are whitened by.

    With $K_{ZZ} = L L^\top$, $u = L v$ and $q(v) = \mathcal{N}(m, R R^\top)$, a
    prediction needs $A = L^{-1} K_{ZX}$ and no other work on $K_{ZZ}$,

    $$
    \mu = A^\top m, \qquad
    \Sigma = K_{XX} - A^\top A + (R^\top A)^\top R^\top A .
    $$

    `pyrox_gp.SparseGPPrior.condition` keeps one, so the $O(M^3)$ part of a sparse
    prediction runs once per fit.

    Attributes:
        factor: The Cholesky factor $L$.
        mean: $m$, shape ``(M,)``.
        root: $R$, shape ``(M, M)``, or ``None`` for a point mass.
        shift: Weights on ``K_xz`` that add to the mean (`DecoupledGuide`), one per
            column, or ``None``. The factor then covers the first columns only.
    """

    factor: lx.AbstractLinearOperator
    mean: Float[Array, " M"]
    root: Float[Array, "M M"] | None
    shift: Float[Array, " T"] | None = None

    def _project(
        self, K_xz: Float[Array, "N T"]
    ) -> tuple[Float[Array, " N"], Float[Array, "M N"], Float[Array, "M N"] | None]:
        """The mean, ``A`` and ``Rᵀ A``."""
        K_xc = K_xz[:, : self.factor.in_size()]
        # A = L⁻¹ K_ZX
        A = solve_columns(self.factor, einx.id("n m -> m n", K_xc))
        mean = einx.dot("m n, m -> n", A, self.mean)
        if self.shift is not None:
            mean = mean + einx.dot("n t, t -> n", K_xz, self.shift)
        if self.root is None:
            return mean, A, None
        return mean, A, einx.dot("m r, m n -> r n", self.root, A)

    def predict(
        self, K_xz: Float[Array, "N T"], K_xx_diag: Float[Array, " N"]
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        """The mean and the variance at each point."""
        mean, A, projected = self._project(K_xz)
        # kₙₙ − ‖aₙ‖² + ‖Rᵀ aₙ‖²
        variance = K_xx_diag - einx.sum("[m] n", A**2)
        if projected is not None:
            variance = variance + einx.sum("[r] n", projected**2)
        return mean, jnp.maximum(variance, 0.0)

    def predict_joint(
        self, K_xz: Float[Array, "N T"], K_xx: Float[Array, "N N"]
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        """The mean and the covariance between the points."""
        mean, A, projected = self._project(K_xz)
        covariance = K_xx - einx.dot("m i, m j -> i j", A, A)
        if projected is not None:
            covariance = covariance + einx.dot("r i, r j -> i j", projected, projected)
        return mean, covariance


def guide_moments(
    guide: Guide, K_zz_op: lx.AbstractLinearOperator
) -> WhitenedMoments | None:
    """The guide's ``whitened_moments``, or ``None`` if it has to predict itself.

    So does a guide without that method, and a subclass that changes ``predict`` or
    ``predict_joint`` but inherits the moments of its parent.
    """
    order = type(guide).__mro__

    def owner(name: str) -> int:
        return next((i for i, c in enumerate(order) if name in vars(c)), len(order))

    if owner("whitened_moments") > min(owner("predict"), owner("predict_joint")):
        return None
    return cast(Any, guide).whitened_moments(K_zz_op)


def _whiten_moments(
    K_zz_op: lx.AbstractLinearOperator,
    u_mean: Float[Array, " M"],
    u_cov: Float[Array, "M M"],
) -> WhitenedMoments:
    r"""``q(v)`` for $u = L_{ZZ} v$ from the moments of ``q(u)``.

    ``m_v = L_{ZZ}^{-1} m`` and ``S_v = L_{ZZ}^{-1} S L_{ZZ}^{-T}``.
    """
    L_zz = cholesky(K_zz_op)
    # m_v = L_zz^{-1} m
    m_v = lx.linear_solve(L_zz, u_mean).value
    # L_zz^{-1} S L_zz^{-T} via two solves
    Sv_left = solve_columns(L_zz, u_cov)  # L_zz^{-1} S, shape (M, M)
    # L_zz^{-1} S L_zz^{-T}, shape (M, M)
    Sv = einx.id("i j -> j i", solve_columns(L_zz, einx.id("i j -> j i", Sv_left)))
    # Cholesky via gaussx_linalg.safe_cholesky — adaptive jitter handles the
    # near-singular S=0 case (DeltaGuide) and the float32 paths where a
    # hard-coded jitter rounds to zero. Symmetrize first for numerics.
    Lv = safe_cholesky(_possemi_cov_operator(symmetrize(Sv)))
    return WhitenedMoments(factor=L_zz, mean=m_v, root=Lv)


def _svgp_predict_unwhitened(
    K_xz: Float[Array, "N M"],
    K_zz_op: lx.AbstractLinearOperator,
    K_xx_diag: Float[Array, " N"],
    u_mean: Float[Array, " M"],
    u_cov: Float[Array, "M M"],
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    r"""Predictive moments for an *unwhitened* SVGP guide.

    Implements

    $$
    \begin{aligned}
    \mu_*(x) &= K_{xZ} K_{ZZ}^{-1} m, \\
    \sigma^2_*(x) &= k(x,x)
        - K_{xZ} K_{ZZ}^{-1} K_{Zx}
        + K_{xZ} K_{ZZ}^{-1} S K_{ZZ}^{-1} K_{Zx},
    \end{aligned}
    $$

    by reduction to the whitened SVGP predictive (`WhitenedMoments`): if
    ``u = L_{ZZ} v`` with ``v ~ q(v) = N(m_v, S_v)`` then ``m_v = L_{ZZ}^{-1} m`` and
    ``S_v = L_{ZZ}^{-1} S L_{ZZ}^{-T}``. The whitened predictive uses
    only ``L_{v} = chol(S_v)`` and is ``O(M^2 N)`` after the
    ``O(M^3)`` Cholesky. Doing the conversion once keeps the
    unwhitened predictive numerically equivalent to the whitened path.
    """
    return _whiten_moments(K_zz_op, u_mean, u_cov).predict(K_xz, K_xx_diag)


def _svgp_predict_with_solver(
    K_xz: Float[Array, "N M"],
    K_zz_op: lx.AbstractLinearOperator,
    K_xx_diag: Float[Array, " N"],
    u_mean: Float[Array, " M"],
    u_scale: Float[Array, "M R"] | None,
    solver: AbstractSolverStrategy,
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    r"""Predictive moments of an unwhitened guide, every solve through ``solver``.

    With $B = K_{ZZ}^{-1} K_{ZX}$ from one matrix right-hand side
    (`gaussx_linalg.solve_matrix`) and $S = R R^\top$,

    $$
    \mu_n = b_n^\top m, \qquad
    \sigma_n^2 = k_{nn} - k_n^\top b_n + \lVert R^\top b_n \rVert^2 ,
    $$

    so no root of $K_{ZZ}$ is needed and any solver serves (pyrox#560).
    The difference can go slightly negative in float32, so it is clipped
    at zero. An iterative solver's relative error $\delta$ in $B$ moves
    $\sigma_n^2$ by about $\delta k_{nn}$, so its tolerance should sit
    well below the variance resolution the ELBO needs.

    Args:
        K_xz: Cross-covariance $K_{XZ}$, shape ``(N, M)``.
        K_zz_op: Inducing covariance $K_{ZZ}$ as an operator.
        K_xx_diag: Prior variances $k_{nn}$, shape ``(N,)``.
        u_mean: Guide mean $m$, shape ``(M,)``.
        u_scale: A factor $R$ of the guide covariance $S = R R^\top$, or
            ``None`` for a point mass ($S = 0$).
        solver: The solver of every solve against $K_{ZZ}$.

    Returns:
        The predictive means and variances, shape ``(N,)`` each.
    """
    # B = K_ZZ⁻¹ K_ZX, (M, N)
    B = solve_matrix(K_zz_op, einx.id("n m -> m n", K_xz), solver=solver)
    # μₙ = bₙᵀ m
    mean = einx.dot("m n, m -> n", B, u_mean)
    # kₙᵀ bₙ = kₙᵀ K_ZZ⁻¹ kₙ
    explained = einx.dot("n m, m n -> n", K_xz, B)
    variance = K_xx_diag - explained
    if u_scale is not None:
        # Rᵀ bₙ, (R, N)
        projected = einx.dot("m r, m n -> r n", u_scale, B)
        # ‖Rᵀ bₙ‖² = bₙᵀ S bₙ
        variance = variance + einx.sum("[r] n", projected**2)
    return mean, jnp.maximum(variance, 0.0)


def _svgp_predict_joint(
    K_xz: Float[Array, "N M"],
    K_zz_op: lx.AbstractLinearOperator,
    K_xx: Float[Array, "N N"],
    u_mean: Float[Array, " M"],
    u_cov: Float[Array, "M M"] | None,
    solver: AbstractSolverStrategy | None,
) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
    r"""Joint predictive moments of an unwhitened guide.

    With $B = K_{ZZ}^{-1} K_{ZX}$, the mean is $B^\top m$ and the covariance
    $K_{XX} - K_{XZ} B + B^\top S B$, without the last term for a point mass
    (``u_cov=None``).
    """
    B = solve_matrix(
        K_zz_op, einx.id("n m -> m n", K_xz), solver=_resolve_solver(solver)
    )
    covariance = K_xx - einx.dot("i m, m j -> i j", K_xz, B)
    if u_cov is not None:
        covariance = covariance + einx.dot(
            "m i, m j -> i j", B, einx.dot("m k, k j -> m j", u_cov, B)
        )
    return einx.dot("m n, m -> n", B, u_mean), symmetrize(covariance)


class FullRankGuide(Guide):
    r"""Full-rank Gaussian variational posterior over inducing values ``u``.

    $$
    q(u) = \mathcal{N}(m,\, L_S L_S^\top),
    $$

    parameterized by the mean ``mean`` of shape ``(M,)`` and the
    *lower-triangular* Cholesky factor ``scale_tril`` of shape ``(M, M)``.

    Attributes:
        mean: Variational mean ``m`` of shape ``(M,)``.
        scale_tril: Lower-triangular Cholesky factor of the variational
            covariance, shape ``(M, M)``. The covariance is
            ``S = scale_tril @ scale_tril.T``.
        solver: Optional `gaussx_linalg.AbstractSolverStrategy`. ``log_prob``
            solves against $S$ with it, and ``predict`` and
            ``kl_divergence`` solve against $K_{ZZ}$ with it (pyrox#560);
            ``None`` keeps a Cholesky factor of $K_{ZZ}$ in those two and
            `gaussx_linalg.DenseSolver` in ``log_prob``. An iterative solver's
            tolerance enters the ELBO: a relative error $\delta$ in
            $K_{ZZ}^{-1} K_{ZX}$ moves each predictive variance by about
            $\delta k_{nn}$.
    """

    mean: Float[Array, " M"]
    scale_tril: Float[Array, "M M"]
    solver: AbstractSolverStrategy | None = None

    @classmethod
    def init(
        cls,
        num_inducing: int,
        *,
        scale: float = 1.0,
        solver: AbstractSolverStrategy | None = None,
    ) -> FullRankGuide:
        """Construct a guide initialized to ``N(0, scale^2 I)``.

        Uses JAX's default float dtype — set
        ``jax.config.update("jax_enable_x64", True)`` once at the top of
        your script if you want float64 inducing parameters.
        """
        m = jnp.zeros(num_inducing)
        L = scale * jnp.eye(num_inducing)
        return cls(mean=m, scale_tril=L, solver=solver)

    def sample(self, key: Array) -> Float[Array, " M"]:
        r"""Draw ``u = m + L_S \epsilon`` with ``\epsilon ~ N(0, I)``."""
        eps = jax.random.normal(key, self.mean.shape, dtype=self.mean.dtype)
        return self.mean + einx.dot("i j, j -> i", self.scale_tril, eps)

    def log_prob(self, u: Float[Array, " ..."]) -> Float[Array, ""]:  # ty: ignore[invalid-method-override]
        r"""Variational log density ``\log q(u)`` via `gaussx_infer.gaussian_log_prob`.

        Delegates the ``solve`` and ``logdet`` work to the configured
        solver so the user-supplied `solver` actually controls the
        numerical path.
        """
        return gaussian_log_prob(
            self.mean,
            _full_cov_operator(self.scale_tril),
            u,
            solver=_resolve_solver(self.solver),
        )

    def kl_divergence(self, prior_cov: lx.AbstractLinearOperator) -> Float[Array, ""]:
        r"""``KL(q(u) || p(u))`` against an inducing prior with zero mean.

        `gaussx_infer.gaussian_kl`, whose solves and log-determinant against
        ``prior_cov`` go through ``solver`` (structural dispatch when
        ``None``).
        """
        q_loc = self.mean
        q_cov = _full_cov_operator(self.scale_tril)
        p_loc = jnp.zeros_like(self.mean)
        return gaussian_kl(q_loc, q_cov, p_loc, prior_cov, solver=self.solver)

    def predict(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx_diag: Float[Array, " N"],
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        r"""Predictive ``(mean, variance)`` at points with cross-cov ``K_xz``.

        With ``solver=None`` it reduces to the whitened predictive with a
        Cholesky factor of ``K_zz_op`` (`gaussx_infer.whitened_svgp_predict`);
        with a solver, every solve against $K_{ZZ}$ goes through it and
        no root is formed (`_svgp_predict_with_solver`).
        """
        if self.solver is not None:
            return _svgp_predict_with_solver(
                K_xz, K_zz_op, K_xx_diag, self.mean, self.scale_tril, self.solver
            )
        u_cov = einx.dot("i j, k j -> i k", self.scale_tril, self.scale_tril)
        return _svgp_predict_unwhitened(K_xz, K_zz_op, K_xx_diag, self.mean, u_cov)

    def whitened_moments(
        self, K_zz_op: lx.AbstractLinearOperator
    ) -> WhitenedMoments | None:
        """``None`` with a ``solver``: no root is formed; see `WhitenedMoments`."""
        if self.solver is not None:
            return None
        u_cov = einx.dot("i j, k j -> i k", self.scale_tril, self.scale_tril)
        return _whiten_moments(K_zz_op, self.mean, u_cov)

    def predict_joint(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx: Float[Array, "N N"],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        """Predictive mean and covariance between the points; see ``predict``."""
        u_cov = einx.dot("i j, k j -> i k", self.scale_tril, self.scale_tril)
        return _svgp_predict_joint(K_xz, K_zz_op, K_xx, self.mean, u_cov, self.solver)


class MeanFieldGuide(Guide):
    r"""Diagonal Gaussian variational posterior over inducing values ``u``.

    $$
    q(u) = \mathcal{N}(m,\, \mathrm{diag}(s^2)),
    $$

    parameterized by the mean ``mean`` and the per-coordinate standard
    deviations ``scale``.

    Attributes:
        mean: Variational mean ``m`` of shape ``(M,)``.
        scale: Per-coordinate standard deviations ``s`` of shape ``(M,)``.
            Must be strictly positive.
        solver: Optional `gaussx_linalg.AbstractSolverStrategy`, as in
            `FullRankGuide`. ``None`` by default.
    """

    mean: Float[Array, " M"]
    scale: Float[Array, " M"]
    solver: AbstractSolverStrategy | None = None

    @classmethod
    def init(
        cls,
        num_inducing: int,
        *,
        scale: float = 1.0,
        solver: AbstractSolverStrategy | None = None,
    ) -> MeanFieldGuide:
        """Construct a guide initialized to ``N(0, scale^2 I)`` — see
        `FullRankGuide.init` for the dtype convention."""
        m = jnp.zeros(num_inducing)
        s = jnp.full(num_inducing, scale)
        return cls(mean=m, scale=s, solver=solver)

    def sample(self, key: Array) -> Float[Array, " M"]:
        r"""Draw ``u = m + s \odot \epsilon`` with ``\epsilon ~ N(0, I)``."""
        eps = jax.random.normal(key, self.mean.shape, dtype=self.mean.dtype)
        return self.mean + self.scale * eps

    def log_prob(self, u: Float[Array, " ..."]) -> Float[Array, ""]:  # ty: ignore[invalid-method-override]
        r"""Variational log density ``\log q(u)`` via `gaussx_infer.gaussian_log_prob`.

        The covariance operator is built from the per-coordinate scales
        as a `lineax.MatrixLinearOperator` tagged
        `positive_semidefinite_tag`; structural dispatch routes
        through the configured solver.
        """
        return gaussian_log_prob(
            self.mean,
            _diag_cov_operator(self.scale),
            u,
            solver=_resolve_solver(self.solver),
        )

    def kl_divergence(self, prior_cov: lx.AbstractLinearOperator) -> Float[Array, ""]:
        r"""``KL(q(u) || p(u))`` against an inducing prior with zero mean.

        Through ``solver`` against ``prior_cov``, as in
        `FullRankGuide.kl_divergence`.
        """
        q_loc = self.mean
        q_cov = _diag_cov_operator(self.scale)
        p_loc = jnp.zeros_like(self.mean)
        return gaussian_kl(q_loc, q_cov, p_loc, prior_cov, solver=self.solver)

    def predict(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx_diag: Float[Array, " N"],
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        """Predictive ``(mean, variance)`` at the points whose cross-cov is ``K_xz``.

        Through ``solver`` when one is set, as in `FullRankGuide.predict`.
        """
        if self.solver is not None:
            return _svgp_predict_with_solver(
                K_xz, K_zz_op, K_xx_diag, self.mean, jnp.diag(self.scale), self.solver
            )
        u_cov = jnp.diag(self.scale**2)
        return _svgp_predict_unwhitened(K_xz, K_zz_op, K_xx_diag, self.mean, u_cov)

    def whitened_moments(
        self, K_zz_op: lx.AbstractLinearOperator
    ) -> WhitenedMoments | None:
        """``None`` with a ``solver``: no root is formed; see `WhitenedMoments`."""
        if self.solver is not None:
            return None
        return _whiten_moments(K_zz_op, self.mean, jnp.diag(self.scale**2))

    def predict_joint(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx: Float[Array, "N N"],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        """Predictive mean and covariance between the points; see ``predict``."""
        u_cov = jnp.diag(self.scale**2)
        return _svgp_predict_joint(K_xz, K_zz_op, K_xx, self.mean, u_cov, self.solver)


class WhitenedGuide(Guide):
    r"""Whitened-coordinate Gaussian variational posterior over inducing values.

    Parameterizes ``q(v) = N(m_v, L_v L_v^T)`` in *whitened* coordinates,
    so the inducing values are ``u = L_{ZZ} v`` with
    ``L_{ZZ} = chol(K_{ZZ} + jitter I)``. In whitened coordinates the
    prior is ``p(v) = N(0, I)`` and the KL term has a simple closed form
    that is independent of the kernel — the standard reparameterization
    for numerically stable SVGP optimization (Hensman et al., 2015).

    Attributes:
        mean: Variational mean ``m_v`` in whitened coordinates,
            shape ``(M,)``.
        scale_tril: Lower-triangular Cholesky factor of the whitened
            variational covariance, shape ``(M, M)``. The covariance in
            whitened space is ``L_v @ L_v.T``. Only the lower triangle is read:
            an optimiser also moves the entries above it, and the KL takes
            its log-determinant from the diagonal.
        solver: Optional `gaussx_linalg.AbstractSolverStrategy` for ``log_prob``,
            which solves against $L_v L_v^\top$. It does not apply to
            ``predict`` or ``kl_divergence`` (pyrox#560): ``u = L_{ZZ} v``
            needs the Cholesky factor of $K_{ZZ}$, which no other solver
            gives, and the KL against $\mathcal{N}(0, I)$ has no $K_{ZZ}$.
            ``None`` by default.
    """

    mean: Float[Array, " M"]
    scale_tril: Float[Array, "M M"]
    solver: AbstractSolverStrategy | None = None

    @classmethod
    def init(
        cls,
        num_inducing: int,
        *,
        scale: float = 1.0,
        solver: AbstractSolverStrategy | None = None,
    ) -> WhitenedGuide:
        """Construct a guide initialized to ``N(0, scale^2 I)`` in whitened
        space — see `FullRankGuide.init` for the dtype convention."""
        m = jnp.zeros(num_inducing)
        L = scale * jnp.eye(num_inducing)
        return cls(mean=m, scale_tril=L, solver=solver)

    def _root(self) -> Float[Array, "M M"]:
        """``scale_tril`` without what an optimiser put above its diagonal."""
        return jnp.tril(self.scale_tril)

    def sample(self, key: Array) -> Float[Array, " M"]:
        """Draw a single whitened sample ``v = m_v + L_v \\epsilon``."""
        eps = jax.random.normal(key, self.mean.shape, dtype=self.mean.dtype)
        return self.mean + einx.dot("i j, j -> i", self._root(), eps)

    def log_prob(self, v: Float[Array, " ..."]) -> Float[Array, ""]:  # ty: ignore[invalid-method-override]
        r"""Whitened ``\log q(v)`` via `gaussx_infer.gaussian_log_prob`.

        Delegates ``solve`` and ``logdet`` to the configured solver so
        the user-supplied `solver` controls the numerical path
        (the ``KL(q(v) \| N(0, I))`` term remains the kernel-free
        closed form).
        """
        return gaussian_log_prob(
            self.mean,
            _full_cov_operator(self._root()),
            v,
            solver=_resolve_solver(self.solver),
        )

    def kl_divergence(
        self,
        prior_cov: lx.AbstractLinearOperator | None = None,
    ) -> Float[Array, ""]:
        r"""``KL(q(v) || N(0, I))`` — kernel-free closed form.

        Computes

        $$
        \mathrm{KL}(\mathcal{N}(m_v, L_v L_v^\top) \,\|\,
                   \mathcal{N}(0, I))
        = \tfrac{1}{2} \bigl(
            \|m_v\|^2 + \|L_v\|_F^2 - M
            - 2 \sum_i \log |[L_v]_{ii}|
        \bigr).
        $$

        The ``prior_cov`` argument is accepted for signature parity with
        `FullRankGuide.kl_divergence` and
        `MeanFieldGuide.kl_divergence`, but is ignored — the
        whitened prior is the standard normal regardless of ``K_{ZZ}``.
        """
        del prior_cov
        m = self.mean
        L = self._root()
        n = m.shape[0]
        quad = jnp.sum(m**2)
        trace = jnp.sum(L**2)  # ||L||_F^2
        log_det = 2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diag(L))))
        return 0.5 * (quad + trace - n - log_det)

    def predict(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx_diag: Float[Array, " N"],
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        """Predictive ``(mean, variance)`` via `gaussx_infer.whitened_svgp_predict`.

        Always on the Cholesky factor of ``K_zz_op``, which the whitened
        coordinates are defined by; ``solver`` does not apply here.
        """
        return whitened_svgp_predict(K_zz_op, K_xz, self.mean, self._root(), K_xx_diag)

    def whitened_moments(self, K_zz_op: lx.AbstractLinearOperator) -> WhitenedMoments:
        """``q(v)`` and the factor of ``K_zz_op``; see `WhitenedMoments`."""
        return WhitenedMoments(cholesky(K_zz_op), self.mean, self._root())

    def predict_joint(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx: Float[Array, "N N"],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        """Predictive mean and covariance between the points; see ``predict``."""
        return sparse_conditional(
            K_zz_op, K_xz, K_xx, self.mean, q_sqrt=self._root(), white=True
        )


class NaturalGuide(Guide):
    r"""Natural-parameter Gaussian variational posterior over inducing values.

    Parameterizes $q(u) = \mathcal{N}(m, S)$ in *natural form*
    with parameters

    $$
    \eta_1 = S^{-1} m, \qquad
    \eta_2 = -\tfrac{1}{2} S^{-1}.
    $$

    The moments are recovered on demand via `mean` and
    `covariance`, which delegate to `gaussx_infer.natural_to_mean_cov`.

    The natural form is the parameterization of choice for *natural-
    gradient* and *conjugate-computation variational inference* (CVI)
    workflows: when the true posterior is in the same exponential family
    as the prior, the natural-gradient direction equals the difference
    in natural parameters. `natural_update` exposes that step
    with a damping factor ``rho`` and delegates to
    `gaussx_infer.damped_natural_update` so the same primitive is shared
    with future natural-gradient EP / VI / Newton workflows.

    Attributes:
        nat1: First natural parameter ``eta_1`` of shape ``(M,)``.
        nat2: Second natural parameter ``eta_2`` of shape ``(M, M)``,
            symmetric negative-definite.
        solver: Optional `gaussx_linalg.AbstractSolverStrategy` used for
            ``solve`` and ``logdet`` against the precision operator
            ``Lambda = -2 nat2``. ``sample`` and ``log_prob`` route
            through `pyrox_gauss.MultivariateNormalPrecision` with
            this solver — efficient because the precision form avoids
            ever materializing $\Sigma$. ``None`` defaults to
            `gaussx_linalg.DenseSolver`.
    """

    nat1: Float[Array, " M"]
    nat2: Float[Array, "M M"]
    solver: AbstractSolverStrategy | None = None

    @classmethod
    def init(
        cls,
        num_inducing: int,
        *,
        scale: float = 1.0,
        solver: AbstractSolverStrategy | None = None,
    ) -> NaturalGuide:
        """Construct a guide initialized to ``N(0, scale^2 I)`` in moment space.

        Mapped to natural form this is ``eta_1 = 0`` and
        ``eta_2 = -1 / (2 scale^2) * I`` — see `FullRankGuide.init`
        for the dtype convention.
        """
        n = num_inducing
        nat1 = jnp.zeros(n)
        nat2 = (-0.5 / (scale**2)) * jnp.eye(n)
        return cls(nat1=nat1, nat2=nat2, solver=solver)

    def _precision_operator(self) -> lx.AbstractLinearOperator:
        """Build the precision operator ``Lambda = -2 nat2`` (PSD)."""
        return _possemi_cov_operator(-2.0 * self.nat2)

    def _moment_mean(self) -> Float[Array, " M"]:
        """Moment-form mean via one structured solve — no covariance build.

        `gaussx_infer.natural_to_mean_cov` returns the covariance as a
        *lazy* inverse operator, so discarding it here is free.
        """
        nat2_op = _negsemi_cov_operator(self.nat2)
        m, _ = natural_to_mean_cov(
            self.nat1, nat2_op, solver=_resolve_solver(self.solver)
        )
        return m

    def _moments(self) -> tuple[Float[Array, " M"], Float[Array, "M M"]]:
        """Return ``(mean, cov_array)`` via `gaussx_infer.natural_to_mean_cov`."""
        nat2_op = _negsemi_cov_operator(self.nat2)
        m, cov_op = natural_to_mean_cov(
            self.nat1, nat2_op, solver=_resolve_solver(self.solver)
        )
        return m, symmetrize(cov_op.as_matrix())

    def _mvn(self) -> MultivariateNormalPrecision:
        """Wrap the natural form as a `pyrox_gauss.MultivariateNormalPrecision`.

        Carries the precision operator directly, so ``sample`` /
        ``log_prob`` never materialize the covariance.
        """
        return MultivariateNormalPrecision(
            loc=self._moment_mean(),
            prec_operator=self._precision_operator(),
            solver=_resolve_solver(self.solver),
        )

    @property
    def covariance(self) -> Float[Array, "M M"]:
        """Recover the moment-form covariance ``S = (-2 nat2)^{-1}``."""
        return self._moments()[1]

    @property
    def mean(self) -> Float[Array, " M"]:
        """Recover the moment-form mean ``m = S nat1``."""
        return self._moment_mean()

    def sample(self, key: Array) -> Float[Array, " M"]:
        r"""Draw ``u \sim q`` via `pyrox_gauss.MultivariateNormalPrecision`.

        Uses the precision Cholesky directly: ``L = chol(\Lambda)``,
        ``y = L^{-T} \epsilon``, ``u = m + y``. No moment-space
        Cholesky and no ``\Sigma`` materialization.
        """
        return self._mvn().sample(key)

    def log_prob(self, u: Float[Array, " ..."]) -> Float[Array, ""]:  # ty: ignore[invalid-method-override]
        r"""Variational log density ``\log q(u)`` via the precision MVN.

        Avoids the moment-space ``\Sigma^{-1}`` solve: the quadratic
        form is one matvec ``\Lambda (u - m)``, and the log-determinant
        comes from the configured solver on ``\Lambda``.
        """
        return self._mvn().log_prob(u)

    def kl_divergence(self, prior_cov: lx.AbstractLinearOperator) -> Float[Array, ""]:
        r"""``KL(q(u) || p(u))`` against an inducing prior with zero mean.

        `gaussx_infer.gaussian_kl` in moment form, with structural dispatch
        against ``prior_cov``: this guide's ``solver`` is the solver of
        its precision $\Lambda$, not of $K_{ZZ}$.
        """
        m, cov = self._moments()
        p_loc = jnp.zeros_like(m)
        return gaussian_kl(m, _possemi_cov_operator(cov), p_loc, prior_cov)

    def predict(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx_diag: Float[Array, " N"],
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        """Predictive ``(mean, variance)`` at points with cross-cov ``K_xz``."""
        m, cov = self._moments()
        return _svgp_predict_unwhitened(K_xz, K_zz_op, K_xx_diag, m, cov)

    def whitened_moments(self, K_zz_op: lx.AbstractLinearOperator) -> WhitenedMoments:
        """``q(v)`` and the factor of ``K_zz_op``; see `WhitenedMoments`."""
        return _whiten_moments(K_zz_op, *self._moments())

    def predict_joint(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx: Float[Array, "N N"],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        """Predictive mean and covariance between the points; see ``predict``."""
        m, cov = self._moments()
        return _svgp_predict_joint(K_xz, K_zz_op, K_xx, m, cov, None)

    def natural_update(
        self,
        nat1_hat: Float[Array, " M"],
        nat2_hat: Float[Array, "M M"],
        rho: float | Float[Array, ""] = 1.0,
    ) -> NaturalGuide:
        r"""Damped natural-parameter update via `gaussx_infer.damped_natural_update`.

        Returns a new `NaturalGuide` whose natural parameters are
        the convex combination

        $$
        \eta_i \leftarrow (1 - \rho)\,\eta_i + \rho\,\hat{\eta}_i,
        \quad i \in \{1, 2\}.
        $$

        The damping factor ``rho`` interpolates between the current
        guide (``rho=0``) and the candidate update
        ``(nat1_hat, nat2_hat)`` (``rho=1``). Convex combinations in
        natural-parameter space preserve membership in the Gaussian
        exponential family — in particular ``rho * nat2_hat + (1 - rho)
        * self.nat2`` stays symmetric negative-definite when both
        endpoints are. CVI-style site updates rely on exactly this
        property.
        """
        new_nat1, new_nat2 = damped_natural_update(
            self.nat1,
            self.nat2,
            nat1_hat,
            nat2_hat,
            lr=rho,
        )
        # gaussx returns Array | AbstractLinearOperator; we always pass Arrays
        # in, so the runtime type is Array.
        assert not isinstance(new_nat2, lx.AbstractLinearOperator)
        return NaturalGuide(nat1=new_nat1, nat2=new_nat2)


class DeltaGuide(Guide):
    r"""Point-mass (MAP-style) variational posterior over inducing values.

    $$
    q(u) = \delta(u - \text{loc}),
    $$

    so all the variational mass concentrates on a single point. Pairs
    with the same SVGP ELBO infrastructure as the Gaussian guides but
    reduces it to MAP estimation: when ``ELL - kl_divergence`` is the
    objective, `kl_divergence` returns the loc-dependent
    $-\log p(\text{loc})$ so the objective becomes the joint
    log-density ``log p(y, loc) = ELL(loc) + log p(loc)``, recovering
    standard MAP estimation of the inducing values.

    Attributes:
        loc: The point at which the variational mass concentrates,
            shape ``(M,)``. This is also the MAP estimate of the
            inducing values when used inside a maximization loop.
        solver: Optional `gaussx_linalg.AbstractSolverStrategy` passed
            to `gaussx_infer.gaussian_log_prob` when computing
            ``-log p(loc)`` against the prior covariance in
            `kl_divergence` (``None`` is `gaussx_linalg.DenseSolver` there), and
            the solver of ``predict`` against $K_{ZZ}$ (pyrox#560; ``None``
            keeps its Cholesky factor).
    """

    loc: Float[Array, " M"]
    solver: AbstractSolverStrategy | None = None

    @classmethod
    def init(
        cls,
        num_inducing: int,
        *,
        solver: AbstractSolverStrategy | None = None,
    ) -> DeltaGuide:
        """Construct a guide initialized to ``loc = 0`` — see
        `FullRankGuide.init` for the dtype convention."""
        return cls(loc=jnp.zeros(num_inducing), solver=solver)

    def sample(self, key: Array) -> Float[Array, " M"]:
        """Return ``self.loc`` — the variational draw is deterministic."""
        del key
        return self.loc

    def log_prob(self, u: Float[Array, " ..."]) -> Float[Array, ""]:  # ty: ignore[invalid-method-override]
        r"""Variational log density — constant ``0`` by convention.

        The strict density of a Dirac delta is ``+inf`` at ``loc`` and
        ``-inf`` everywhere else, which carries no useful gradient
        information. Returning ``0`` matches the Pyro / NumPyro
        ``AutoDelta`` convention: the differentiable MAP signal lives
        entirely in `kl_divergence`.
        """
        del u
        return jnp.zeros((), dtype=self.loc.dtype)

    def kl_divergence(self, prior_cov: lx.AbstractLinearOperator) -> Float[Array, ""]:
        r"""Return the loc-dependent ``-log p(loc)`` for the MAP objective.

        The strict KL of a Dirac delta against a continuous prior is
        ``+inf``, but the only loc-dependent piece is the negative log
        prior density at ``loc``,

        $$
        -\log p(\text{loc}) =
            \tfrac{1}{2} \text{loc}^\top K^{-1} \text{loc}
            + \tfrac{1}{2} \log |K|
            + \tfrac{M}{2} \log(2\pi),
        $$

        so we return that. With this convention the standard ELBO
        ``ELL - kl_divergence`` reduces to the joint log-density
        ``log p(y, loc)``, which is exactly the MAP objective. Computed
        via `gaussx_infer.gaussian_log_prob` so the same solver / logdet
        primitives back this path as the rest of the GP surface.
        """
        loc = self.loc
        return -gaussian_log_prob(
            jnp.zeros_like(loc), prior_cov, loc, solver=_resolve_solver(self.solver)
        )

    def predict(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx_diag: Float[Array, " N"],
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        r"""Predictive ``(mean, variance)`` conditioning on ``u = loc``.

        With ``u = loc`` deterministically, the predictive is the prior
        conditional ``p(f_* | u = loc)``: the mean is
        ``K_{xZ} K_{ZZ}^{-1} loc`` and the variance is the prior
        reduction ``k(x, x) - K_{xZ} K_{ZZ}^{-1} K_{Zx}`` *exactly* —
        no posterior-uncertainty contribution and no Cholesky jitter.

        Implemented by calling `gaussx_infer.whitened_svgp_predict`
        directly with the whitened mean ``L_{ZZ}^{-1} loc`` and a zero
        whitened Cholesky factor. The shared
        `_svgp_predict_unwhitened` helper would route the zero
        variational covariance through `gaussx_linalg.safe_cholesky`,
        which injects jitter to make the input PD and would add a tiny
        spurious variance term. Bypassing that path keeps the
        `DeltaGuide` predictive numerically equal to the prior
        conditional. With a ``solver`` the same moments come from
        $K_{ZZ}^{-1} K_{ZX}$ through it, with no root
        (`_svgp_predict_with_solver`).
        """
        if self.solver is not None:
            return _svgp_predict_with_solver(
                K_xz, K_zz_op, K_xx_diag, self.loc, None, self.solver
            )
        m_size = self.loc.shape[0]
        L_zz = cholesky(K_zz_op)
        u_mean_white = lx.linear_solve(L_zz, self.loc).value
        zero_chol = jnp.zeros((m_size, m_size), dtype=self.loc.dtype)
        return whitened_svgp_predict(K_zz_op, K_xz, u_mean_white, zero_chol, K_xx_diag)

    def whitened_moments(
        self, K_zz_op: lx.AbstractLinearOperator
    ) -> WhitenedMoments | None:
        """``None`` with a ``solver``: no root is formed; see `WhitenedMoments`."""
        if self.solver is not None:
            return None
        L_zz = cholesky(K_zz_op)
        return WhitenedMoments(L_zz, lx.linear_solve(L_zz, self.loc).value, None)

    def predict_joint(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx: Float[Array, "N N"],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        """Predictive mean and covariance between the points; see ``predict``."""
        return _svgp_predict_joint(K_xz, K_zz_op, K_xx, self.loc, None, self.solver)


class DecoupledGuide(Guide):
    r"""Many inducing values for the mean, few of them for the covariance.

    Splits the ``M`` inducing values of the prior into the first ``M_c``,
    $u_c$, which ``base`` describes with a full distribution, and the other
    ``M_e``, $u_e$, which only shift the mean. This is the orthogonally decoupled
    guide of Salimbeni et al. (2018): given $u_c$, the prior leaves

    $$
    C = K_{ee} - K_{ec} K_{cc}^{-1} K_{ce}
    $$

    of the covariance of $u_e$, and the guide keeps it and moves the mean by $C a$,

    $$
    q(u_c, u_e) = q(u_c)\, \mathcal{N}\big(u_e;\,
        K_{ec} K_{cc}^{-1} u_c + C a,\, C\big).
    $$

    The mean of $f$ gains $(k_{xe} - k_{xc} K_{cc}^{-1} K_{ce})\, a$, its variance is
    that of ``base``, and

    $$
    \mathrm{KL}(q \,\|\, p) = \mathrm{KL}(q(u_c) \,\|\, p(u_c))
        + \tfrac{1}{2} a^\top C a .
    $$

    Only $K_{cc}$ is factored, so a step costs $O(M_c^3 + M_c^2 (N + M_e) +
    M_e (N + M_e))$ and not $O(M^3 + M^2 N)$. Use it with a `pyrox_gp.SparseGPPrior`
    whose ``Z`` (or inducing features) lists the ``M_c`` first. Its ``K_zz`` is
    built whole, ``(M, M)``.

    `sample` and `log_prob` are those of ``base``, over $u_c$ alone: $u_e$ given
    $u_c$ needs the prior, which a guide does not hold.

    Attributes:
        base: The guide over the first ``M_c`` inducing values, any guide with
            ``predict`` and ``kl_divergence``.
        weights: The weights $a$ of the other inducing values, shape ``(M_e,)``.
        solver: Optional `gaussx_linalg.AbstractSolverStrategy` of the two solves
            against $K_{cc}$ that the weights need, one in ``predict`` and one in
            ``kl_divergence``; ``None`` keeps gaussx's structural dispatch.
            ``base`` has its own.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, DecoupledGuide, SparseGPPrior, WhitenedGuide
        >>> few, more = jnp.linspace(0, 1, 3), jnp.linspace(0, 1, 9)[1::2]
        >>> prior = SparseGPPrior(RBF(), Z=jnp.concatenate([few, more])[:, None])
        >>> guide = DecoupledGuide.init(WhitenedGuide.init(3), num_mean=4)
        >>> mean, var = prior.condition(guide).predict(jnp.array([[0.3], [0.6]]))
    """

    base: Guide
    weights: Float[Array, " E"]
    solver: AbstractSolverStrategy | None = None

    @classmethod
    def init(
        cls,
        base: Guide,
        num_mean: int,
        *,
        solver: AbstractSolverStrategy | None = None,
    ) -> DecoupledGuide:
        """Start from ``base``, with ``num_mean`` further values of weight zero."""
        return cls(base=base, weights=jnp.zeros(num_mean), solver=solver)

    def _split(
        self, K_zz_op: lx.AbstractLinearOperator
    ) -> tuple[lx.AbstractLinearOperator, Float[Array, "C E"], Float[Array, "E E"]]:
        """``K_cc`` as an operator, ``K_ce`` and ``K_ee``."""
        num_cov = K_zz_op.in_size() - self.weights.shape[0]
        K = K_zz_op.as_matrix()
        K_cc = _possemi_cov_operator(K[:num_cov, :num_cov])
        return K_cc, K[:num_cov, num_cov:], K[num_cov:, num_cov:]

    def sample(self, key: Array) -> Float[Array, " C"]:
        """Draw the first ``M_c`` values from ``base``."""
        return self.base.sample(key)

    def log_prob(self, u: Float[Array, " ..."]) -> Float[Array, ""]:  # ty: ignore[invalid-method-override]
        """Log-density of the first ``M_c`` values under ``base``."""
        return self.base.log_prob(u)

    def kl_divergence(self, prior_cov: lx.AbstractLinearOperator) -> Float[Array, ""]:
        r"""$\mathrm{KL}(q(u_c) \| p(u_c)) + \tfrac{1}{2} a^\top C a$."""
        K_cc, K_ce, K_ee = self._split(prior_cov)
        a = self.weights
        # K_ce a, and aᵀ C a = aᵀ K_ee a − (K_ce a)ᵀ K_cc⁻¹ (K_ce a)
        shift = einx.dot("c e, e -> c", K_ce, a)
        explained = shift @ solve(K_cc, shift, solver=self.solver)
        # rounding can leave a C that is almost zero slightly negative
        quad = jnp.maximum(a @ einx.dot("e k, k -> e", K_ee, a) - explained, 0.0)
        return self.base.kl_divergence(K_cc) + 0.5 * quad  # ty: ignore[unresolved-attribute]

    def predict(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx_diag: Float[Array, " N"],
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        """Predictive ``(mean, variance)``: ``base``'s, with the mean moved."""
        K_cc, K_xc, shift = self._mean_shift(K_xz, K_zz_op)
        mean, variance = self.base.predict(K_xc, K_cc, K_xx_diag)  # ty: ignore[unresolved-attribute]
        return mean + shift, variance

    def _mean_shift(
        self, K_xz: Float[Array, "N M"], K_zz_op: lx.AbstractLinearOperator
    ) -> tuple[lx.AbstractLinearOperator, Float[Array, "N C"], Float[Array, " N"]]:
        """``K_cc``, ``K_xc`` and what the weights add to the mean."""
        K_cc, K_ce, _ = self._split(K_zz_op)
        num_cov = K_cc.in_size()
        K_xc, K_xe = K_xz[:, :num_cov], K_xz[:, num_cov:]
        # (K_xe − K_xc K_cc⁻¹ K_ce) a, with one solve
        shift = einx.dot("c e, e -> c", K_ce, self.weights)
        back = solve(K_cc, shift, solver=self.solver)
        moved = einx.dot("n e, e -> n", K_xe, self.weights)
        return K_cc, K_xc, moved - einx.dot("n c, c -> n", K_xc, back)

    def whitened_moments(
        self, K_zz_op: lx.AbstractLinearOperator
    ) -> WhitenedMoments | None:
        """``base``'s, if it has any, with what the weights add to the mean."""
        K_cc, K_ce, _ = self._split(K_zz_op)
        base = guide_moments(self.base, K_cc)
        if base is None:
            return None
        # K_xe a − K_xc K_cc⁻¹ K_ce a, as weights on the columns of K_xz
        shift = einx.dot("c e, e -> c", K_ce, self.weights)
        back = solve(K_cc, shift, solver=self.solver)
        return eqx.tree_at(
            lambda moments: moments.shift,
            base,
            jnp.concatenate(
                [-back if base.shift is None else base.shift - back, self.weights]
            ),
            is_leaf=lambda leaf: leaf is None,
        )

    def predict_joint(
        self,
        K_xz: Float[Array, "N M"],
        K_zz_op: lx.AbstractLinearOperator,
        K_xx: Float[Array, "N N"],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        """Predictive mean and covariance between the points; see ``predict``."""
        base = self.base
        if not hasattr(base, "predict_joint"):
            raise NotImplementedError(f"{type(base).__name__} has no predict_joint.")
        K_cc, K_xc, shift = self._mean_shift(K_xz, K_zz_op)
        mean, covariance = cast(Any, base).predict_joint(K_xc, K_cc, K_xx)
        return mean + shift, covariance
