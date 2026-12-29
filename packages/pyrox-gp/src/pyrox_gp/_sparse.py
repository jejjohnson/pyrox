"""Sparse GP prior — inducing-input variational foundation.

The `SparseGPPrior` wraps a kernel together with either a fixed
set of *inducing inputs* ``Z`` of shape ``(M, D)`` or an *inducing-feature*
object (e.g. `pyrox_gp.FourierInducingFeatures`) that derives
``K_zz`` and ``K_xz`` from a Laplacian eigenbasis. It exposes the
inducing covariance ``K_zz``, cross covariances ``K_xz``, and the prior
diagonal ``K_xx`` as building blocks. A sparse variational guide
(`pyrox_gp.FullRankGuide`, `MeanFieldGuide`, or
`WhitenedGuide`) consumes these matrices to produce a predictive
distribution at any test set.

When the prior is built from inducing features, ``K_zz`` is the operator
that the features return. For orthogonal ones that is a
`lineax.DiagonalLinearOperator`, with the jitter folded *into the diagonal
vector* — never added as ``jnp.eye``. This preserves the diagonal-dispatch
short-circuit in `gaussx_linalg.solve` / `gaussx_linalg.cholesky` end-to-end,
which is the entire point of the inducing-feature reduction.

This wave intentionally stops at building blocks: the sparse ELBO entry
point — analogous to `gp_factor` for the collapsed Gaussian path
— lands in Wave 3's variational inference issue. Until then the user
assembles the ELBO in their NumPyro model from
`Guide.kl_divergence` and the predictive moments returned by
`Guide.predict`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from gaussx_infer import (
    collapsed_elbo,
    collapsed_upper_bound,
    gaussian_log_prob,
)
from gaussx_linalg import (
    AbstractLogdetStrategy,
    AbstractPreconditioner,
    AbstractSolverStrategy,
    cholesky,
    solve_columns,
)
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array, Float
from pyrox_gauss import MultivariateNormal

from pyrox_gp._guides import WhitenedGuide, WhitenedMoments, guide_moments
from pyrox_gp._inducing import InducingFeatures
from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import (
    composite_call_context,
    try_freeze_kernel,
    weighted_cross,
    with_fitted_kernel,
)
from pyrox_gp._models import draw_joint, posterior_normal, sum_terms, term_positions
from pyrox_gp._protocols import Guide, Kernel
from pyrox_gp._solvers import compose_solver_fields


def _psd_operator(K: Float[Array, "M M"]) -> lx.AbstractLinearOperator:
    """Wrap a Gram matrix as a PSD ``lineax`` operator."""
    return lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)


def _scaled_cross(
    K_zz_op: lx.AbstractLinearOperator,
    K_xz: Float[Array, "N M"],
    weight: Float[Array, " N"],
) -> Float[Array, "M N"]:
    r"""$A = L^{-1} K_{ZX} \Sigma_\varepsilon^{-1/2}$, with $K_{ZZ} = L L^\top$."""
    return solve_columns(
        cholesky(K_zz_op), einx.multiply("n m, n -> m n", K_xz, weight)
    )


class SparseGPPrior(eqx.Module):
    r"""GP prior parameterized over inducing inputs ``Z``.

    Represents the *zero-mean* prior over inducing values ``u = f(Z)``
    used by sparse variational guides:

    $$
    p(u) = \mathcal{N}(0,\, K_{ZZ} + \mathrm{jitter}\,I).
    $$

    The standard SVGP convention is to subtract any global mean function
    before forming the prior over ``u`` and to add it back at predict
    time, so the inducing-prior mean is fixed to zero (this is what the
    guides' KL terms assume — see `FullRankGuide.kl_divergence`,
    `MeanFieldGuide.kl_divergence`, `WhitenedGuide.kl_divergence`).
    The `mean_fn` attribute on this class is exposed as a
    convenience for callers that want to add ``mu(X_*)`` back onto the
    predictive mean returned by `Guide.predict`; it is **not**
    incorporated in `inducing_operator` or in the guides' KL.

    Pair with a sparse variational guide that owns ``q(u) = N(m, S)`` to
    obtain the standard SVGP predictive

    $$
    \mu_*(x) = K_{xZ} K_{ZZ}^{-1} m, \qquad
    \sigma_*^2(x) = k(x, x) - K_{xZ} K_{ZZ}^{-1} K_{Zx}
                   + K_{xZ} K_{ZZ}^{-1} S K_{ZZ}^{-1} K_{Zx}.
    $$

    Attributes:
        kernel: Any `pyrox_gp.Kernel` — evaluated on ``Z``.
        Z: Inducing inputs of shape ``(M, D)``.
        mean_fn: Callable ``X -> (N,)`` or ``None`` for the zero mean.
            Convenience accessor; not folded into the inducing prior.
        solver: Any ``gaussx_linalg.AbstractSolverStrategy``. Defaults to
            ``gaussx_linalg.DenseSolver()``. Used by guides that need to solve
            against ``K_zz`` (e.g.\ for KL or unwhitening).
        preconditioner: Optional ``gaussx_linalg.AbstractPreconditioner``, composed
            with ``solver`` by `gaussx_linalg.compose_solver` (see
            `pyrox_gp.GPPrior`). Keyword only.
        logdet: Optional ``gaussx_linalg.AbstractLogdetStrategy`` in place of the
            solver's own log-determinant. Keyword only.
        jitter: Diagonal regularization added to ``K_zz`` for numerical
            stability. Not a noise model — sparse SVGP does not put
            observation noise on the inducing-value prior. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix. Inducing features whose ``K_uu``
            is diagonal keep an absolute $10^{-6}$: they have no factorisation
            to protect.
    """

    kernel: Kernel
    Z: Float[Array, "M D"] | None = None
    inducing: InducingFeatures | None = None
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None = None
    solver: AbstractSolverStrategy | None = None
    jitter: float | None = None
    # keyword only, so positional calls keep working
    preconditioner: AbstractPreconditioner | None = eqx.field(
        default=None, kw_only=True
    )
    logdet: AbstractLogdetStrategy | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self) -> None:
        self.solver_strategy()
        if (self.Z is None) == (self.inducing is None):
            raise ValueError(
                "SparseGPPrior must be constructed with exactly one of `Z` "
                "(point inducing) or `inducing` (inducing features)."
            )

    @property
    def num_inducing(self) -> int:
        """Number of inducing inputs / features ``M``."""
        if self.inducing is not None:
            return self.inducing.num_features
        assert self.Z is not None
        return self.Z.shape[0]

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros(X.shape[0], dtype=X.dtype)
        return self.mean_fn(X)

    def _feature_operator(self) -> lx.AbstractLinearOperator:
        """The features' own ``K_uu``, with their default jitter for ``None``."""
        assert self.inducing is not None
        if self.jitter is None:
            return self.inducing.K_uu(self.kernel)
        return self.inducing.K_uu(self.kernel, jitter=self.jitter)

    def _jittered(self, K_zz: Float[Array, "M M"]) -> lx.AbstractLinearOperator:
        """``K_zz + jitter I``."""
        jitter = resolve_jitter(self.jitter, jnp.diagonal(K_zz))
        return _psd_operator(K_zz.at[jnp.diag_indices_from(K_zz)].add(jitter))

    def inducing_operator(self) -> lx.AbstractLinearOperator:
        r"""Return ``K_{ZZ} + \text{jitter}\,I`` as a ``lineax`` operator.

        For point-inducing priors, returns a dense
        `lineax.MatrixLinearOperator` with ``positive_semidefinite_tag``.
        For inducing-feature priors, delegates to
        `InducingFeatures.K_uu` — typically a
        `lineax.DiagonalLinearOperator` so the downstream
        `gaussx_linalg.solve` dispatches in O(M) instead of O(M^3).

        Single kernel call; safe standalone for kernels with priors. For
        building several SVGP blocks together, prefer
        `predictive_blocks`, which scopes one shared kernel
        context across ``K_zz``, ``K_xz``, and ``K_xx_diag`` so
        Pattern B / C kernels register their NumPyro hyperparameter
        sites once instead of resampling per call.
        """
        if self.inducing is not None:
            with composite_call_context(self.kernel):
                return self._feature_operator()
        assert self.Z is not None
        with composite_call_context(self.kernel):
            K = self.kernel(self.Z, self.Z)
        return self._jittered(K)

    def cross_covariance(self, X: Array) -> Float[Array, "N M"]:
        r"""$K_{XZ}$ — covariance between ``X`` and the inducing inputs/features.

        The expected shape of ``X`` is inducing-family-dependent:

        - Point-inducing (``Z``) or `FourierInducingFeatures`:
          coordinates ``(N, D)``.
        - `SphericalHarmonicInducingFeatures`: unit vectors ``(N, 3)``.
        - `LaplacianInducingFeatures`: integer node indices ``(N,)``.

        See `predictive_blocks` for the shared-context batch
        helper to use when assembling several SVGP blocks together.
        """
        if self.inducing is not None:
            with composite_call_context(self.kernel):
                return self.inducing.k_ux(X, self.kernel)
        assert self.Z is not None
        with composite_call_context(self.kernel):
            return self.kernel(X, self.Z)

    def kernel_diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        r"""Prior diagonal ``\mathrm{diag}\,K(X, X)`` — variance at each ``x``.

        See `predictive_blocks` for the shared-context batch
        helper to use when assembling several SVGP blocks together.
        """
        with composite_call_context(self.kernel):
            return self.kernel.diag(X)

    def predictive_blocks(
        self, X: Array
    ) -> tuple[
        lx.AbstractLinearOperator,
        Float[Array, "N M"],
        Float[Array, " N"],
    ]:
        r"""Return ``(K_zz_op, K_xz, K_xx_diag)`` under one shared kernel context.

        For Pattern B / C kernels with prior'd hyperparameters, the three
        kernel evaluations needed for an SVGP predictive must share a
        single `pyrox.PyroxModule` context so the underlying
        ``pyrox_sample`` sites register once and yield consistent
        hyperparameter draws across ``K_{ZZ}``, ``K_{XZ}``, and the
        diagonal ``\mathrm{diag}\,K(X, X)``. Without this scoping, three
        separate calls would draw three independent hyperparameter
        samples (under seed) or raise NumPyro duplicate-site errors
        (under tracing) — either way invalidating the SVGP math.

        For pure `equinox.Module` kernels (no ``_get_context``),
        this is equivalent to calling `inducing_operator`,
        `cross_covariance`, and `kernel_diag` independently.

        For inducing-feature priors, ``K_zz_op`` is whatever the features
        return: a `lineax.DiagonalLinearOperator` for orthogonal ones
        (jitter folded into the diagonal vector — never ``+ jnp.eye``), so
        the downstream solve stays O(M), and a structured or dense
        operator for the others. A product of two sets puts the jitter
        on each factor.
        """
        with composite_call_context(self.kernel):
            if self.inducing is not None:
                K_zz_op = self._feature_operator()
                K_xz = self.inducing.k_ux(X, self.kernel)
            else:
                assert self.Z is not None
                K_zz = self.kernel(self.Z, self.Z)
                K_xz = self.kernel(X, self.Z)
                K_zz_op = self._jittered(K_zz)
            K_xx_diag = self.kernel.diag(X)
        return K_zz_op, K_xz, K_xx_diag

    def solver_strategy(self) -> AbstractSolverStrategy:
        """The ``solver``, ``preconditioner`` and ``logdet`` fields as one strategy.

        Returns:
            The `gaussx_linalg.compose_solver` composition; `gaussx_linalg.DenseSolver`
            when none of the three is set.

        Raises:
            ValueError: For a combination `gaussx_linalg.compose_solver` rejects,
                naming the three fields.
        """
        return compose_solver_fields(
            "SparseGPPrior", self.solver, self.preconditioner, self.logdet
        )

    def _resolved_solver(self) -> AbstractSolverStrategy:
        return self.solver_strategy()

    def log_prob(self, u: Float[Array, " M"]) -> Float[Array, ""]:
        r"""Log-density under $p(u) = \mathcal{N}(0, K_{ZZ} + \text{jitter}\,I)$.

        Delegates to `gaussx_infer.gaussian_log_prob` with the
        configured `solver` so the user-supplied solver controls
        the ``solve`` / ``logdet`` work on ``K_zz_op``. Useful for
        scoring inducing values against the SVGP prior in non-NumPyro
        contexts (e.g.\\ tests, diagnostics).
        """
        m = jnp.zeros(self.num_inducing, dtype=u.dtype)
        return gaussian_log_prob(
            m, self.inducing_operator(), u, solver=self._resolved_solver()
        )

    def sample(self, key: Array) -> Float[Array, " M"]:
        r"""Draw ``u \sim p(u)`` from the inducing prior.

        Wraps the inducing operator in a
        `pyrox_gauss.MultivariateNormal` with the configured
        `solver`. ``MultivariateNormal.sample`` factors the
        covariance via `gaussx_linalg.cholesky` and reparameterizes;
        the returned draw has shape ``(M,)``.

        Note: the SVGP variational workflow samples ``u`` from the
        *guide* $q(u)$, not the prior. This method exists so the
        prior surface is symmetric with the guide surface and so users
        can score / draw inducing values against the prior directly
        (e.g.\\ for tests or for prior-sample initialization).
        """
        n = self.num_inducing
        op = self.inducing_operator()
        loc = jnp.zeros(n, dtype=op.out_structure().dtype)
        mvn = MultivariateNormal(loc, op, solver=self._resolved_solver())
        return mvn.sample(key)

    def condition(self, guide: Guide) -> ConditionedSparseGP:
        r"""The sparse posterior for a fitted guide.

        The observations are already summarised in the fitted guide
        $q(u) = \mathcal{N}(m_q, S_q)$, so `condition` takes the guide
        rather than ``y``; the result is
        $q(f) = \int p(f \mid u)\, q(u)\, du$, whose ``predict(X_star)``
        gives the SVGP predictive marginals.

        The $O(M^3)$ work runs here, once: a guide with
        ``whitened_moments(K_zz_op)`` gives its moments and the factor of $K_{ZZ}$,
        and each ``predict`` only solves against that factor, for a map in many
        tiles. The kernel is resolved here too, so a prior on a hyperparameter is
        drawn once, and the posterior can be saved, returned from ``jit`` and cast
        to another dtype.

        Args:
            guide: The fitted guide over the inducing values, any
                `pyrox_gp.Guide` with ``predict(K_xz, K_zz_op, K_xx_diag)``
                (`FullRankGuide`, `WhitenedGuide`, `NaturalGuide`, …).

        Returns:
            The `ConditionedSparseGP` holding this prior and the guide.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, FullRankGuide, SparseGPPrior
            >>> prior = SparseGPPrior(RBF(), Z=jnp.linspace(0.0, 1.0, 5)[:, None])
            >>> guide = FullRankGuide.init(prior.num_inducing)
            >>> mean, var = prior.condition(guide).predict(jnp.array([[0.3], [2.0]]))
        """
        with composite_call_context(self.kernel):
            frozen = try_freeze_kernel(self.kernel)
            if frozen is None:
                # `predict` draws such a kernel again, and K_zz has to follow it
                return ConditionedSparseGP(prior=self, guide=guide)
            prior = with_fitted_kernel(self, frozen)
            moments = guide_moments(guide, prior.inducing_operator())
        return ConditionedSparseGP(prior=prior, guide=guide, moments=moments)

    def log_marginal_bound(
        self,
        X: Float[Array, "N D"],
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
    ) -> Float[Array, ""]:
        r"""The collapsed bound of Titsias (2009), for Gaussian noise.

        $$
        \log \mathcal{N}(y; \mu(X), Q_{XX} + \Sigma_\varepsilon)
          - \tfrac12 \operatorname{tr}(\Sigma_\varepsilon^{-1}(K_{XX} - Q_{XX}))
          \le \log p(y), \qquad Q_{XX} = K_{XZ} K_{ZZ}^{-1} K_{ZX} .
        $$

        It is `pyrox_gp.svgp_elbo` at the best guide, so there is no guide to train:
        maximise it over the kernel, the noise and ``Z``, then call `condition_exact`.
        It costs $O(N M^2)$ and takes all readings at once. For minibatches, or for
        another likelihood, train a guide with `pyrox_gp.svgp_elbo`.

        Args:
            X: Training inputs, shape ``(N, D)``.
            y: Readings, shape ``(N,)``.
            noise_var: Noise variance, one scalar or one per reading.

        Returns:
            The scalar bound.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, SparseGPPrior
            >>> X = jnp.linspace(0.0, 5.0, 50)[:, None]
            >>> prior = SparseGPPrior(RBF(), Z=X[::6])
            >>> bound = prior.log_marginal_bound(X, jnp.sin(X[:, 0]), jnp.asarray(0.1))
        """
        K_zz_op, K_xz, K_xx_diag = self.predictive_blocks(X)
        return collapsed_elbo(
            y - self.mean(X), K_xx_diag, K_xz, K_zz_op, noise_var, jitter=0.0
        )

    def condition_exact(
        self,
        X: Float[Array, "N D"],
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
    ) -> ConditionedSparseGP:
        r"""The best sparse posterior for Gaussian noise, in closed form.

        With $K_{ZZ} = L L^\top$ and
        $A = L^{-1} K_{ZX} \Sigma_\varepsilon^{-1/2}$, the whitened values have

        $$
        q(v) = \mathcal{N}\big(B^{-1} A \Sigma_\varepsilon^{-1/2} (y - \mu(X)),\,
          B^{-1}\big), \qquad B = I + A A^\top ,
        $$

        and `pyrox_gp.svgp_elbo` at this guide equals `log_marginal_bound`. The cost
        is $O(N M^2)$.

        A kernel that has priors and no kernellib counterpart is drawn again by each
        ``predict``: call both inside one `pyrox._core.call_context`.

        Args:
            X: Training inputs, shape ``(N, D)``.
            y: Readings, shape ``(N,)``.
            noise_var: Noise variance, one scalar or one per reading.

        Returns:
            The `ConditionedSparseGP`, whose ``guide`` is a `pyrox_gp.WhitenedGuide`.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, SparseGPPrior
            >>> X = jnp.linspace(0.0, 5.0, 50)[:, None]
            >>> prior = SparseGPPrior(RBF(), Z=X[::6])
            >>> fitted = prior.condition_exact(X, jnp.sin(X[:, 0]), jnp.asarray(0.1))
            >>> mean, var = fitted.predict(X[:3])
        """
        with composite_call_context(self.kernel):
            K_zz_op, K_xz, _ = self.predictive_blocks(X)
            weight = 1.0 / jnp.sqrt(jnp.broadcast_to(jnp.asarray(noise_var), y.shape))
            A = _scaled_cross(K_zz_op, K_xz, weight)
            identity = jnp.eye(A.shape[0], dtype=A.dtype)
            # [Aᵀ; I] = Q R gives B = Rᵀ R and never forms B, whose identity is lost
            # in float32 when the noise is small
            Q, R = jnp.linalg.qr(jnp.concatenate([A.T, identity]))
            inverse = solve_triangular(R, identity)
            scaled = (y - self.mean(X)) * weight
            mean = inverse @ (Q[: y.shape[0]].T @ scaled)
            # B⁻¹ = R⁻¹ R⁻ᵀ = Uᵀ U with R⁻ᵀ = Q' U, so Uᵀ is a lower root of it
            upper = jnp.linalg.qr(inverse.T, mode="r")
            root = einx.multiply("m k, k -> m k", upper.T, jnp.sign(jnp.diag(upper)))
            return self.condition(WhitenedGuide(mean=mean, scale_tril=root))

    def inducing_report(
        self,
        X: Float[Array, "N D"],
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
    ) -> InducingReport:
        r"""Bounds on $\log p(y)$ from both sides, to judge the inducing points.

        Read ``trace_gap`` first: it follows ``lower``'s distance to the exact value,
        and below about 1 more points change little. The upper bound
        (`gaussx_infer.collapsed_upper_bound`) proves it, but is loose until there are
        more points than needed. In a trial with 600 readings, 40 points were 16
        below the exact value, with a gap of 13 and an upper bound 291 above it; 80
        points were 0.02 below, with 0.01 and 8.

        The report is about these kernel settings alone. Settings that the inducing
        points can't resolve, such as a short lengthscale, can explain the readings
        better and still have a low ``lower``.

        Args:
            X: Training inputs, shape ``(N, D)``.
            y: Readings, shape ``(N,)``.
            noise_var: Noise variance, one scalar or one per reading.

        Returns:
            The `InducingReport`.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, SparseGPPrior
            >>> X = jnp.linspace(0.0, 5.0, 50)[:, None]
            >>> y, noise = jnp.sin(X[:, 0]), jnp.asarray(0.1)
            >>> report = SparseGPPrior(RBF(), Z=X[::5]).inducing_report(X, y, noise)
            >>> bool(report.lower <= report.upper), bool(report.trace_gap < 1.0)
            (True, True)
        """
        residual = y - self.mean(X)
        K_zz_op, K_xz, K_xx_diag = self.predictive_blocks(X)
        lower, upper = (
            bound(residual, K_xx_diag, K_xz, K_zz_op, noise_var, jitter=0.0)
            for bound in (collapsed_elbo, collapsed_upper_bound)
        )
        weight = 1.0 / jnp.sqrt(jnp.broadcast_to(jnp.asarray(noise_var), y.shape))
        A = _scaled_cross(K_zz_op, K_xz, weight)
        # tr(Σ_ε⁻¹ (K_XX − Q_XX)), which round-off can put below zero
        missed = jnp.maximum(jnp.sum(K_xx_diag * weight**2) - jnp.sum(A**2), 0.0)
        return InducingReport(lower=lower, upper=upper, trace_gap=0.5 * missed)


class InducingReport(eqx.Module):
    r"""Whether there are enough inducing points, from `SparseGPPrior.inducing_report`.

    Attributes:
        lower: The collapsed bound, never above $\log p(y)$.
        upper: A value never below $\log p(y)$.
        trace_gap: The prior variance that the inducing points miss, in units of the
            noise, $\tfrac12 \operatorname{tr}(
            \Sigma_\varepsilon^{-1}(K_{XX} - Q_{XX}))$.
    """

    lower: Float[Array, ""]
    upper: Float[Array, ""]
    trace_gap: Float[Array, ""]


class ConditionedSparseGP(eqx.Module):
    r"""A sparse GP conditioned through a fitted guide on its inducing values.

    Returned by `SparseGPPrior.condition`. ``predict(X_star)`` is the SVGP
    predictive

    $$
    \mu_* = K_{*Z} K_{ZZ}^{-1} m_q + \mu(X_*), \qquad
    \sigma_*^2 = k_{**} - K_{*Z} K_{ZZ}^{-1} K_{Z*}
      + K_{*Z} K_{ZZ}^{-1} S_q K_{ZZ}^{-1} K_{Z*},
    $$

    from the ``moments`` that `SparseGPPrior.condition` computed, or by the guide's
    own ``predict`` on `SparseGPPrior.predictive_blocks`.

    Attributes:
        prior: The originating `SparseGPPrior`, with its kernel at the values of
            the fit.
        guide: The fitted guide over the inducing values.
        moments: The guide's moments in whitened values and the factor of
            $K_{ZZ}$, or ``None`` for a guide that has none: one with a ``solver``,
            or of a class with its own ``predict`` and no ``whitened_moments``. Also
            ``None`` for a kernel without a kernellib counterpart. For another prior
            or guide, call `SparseGPPrior.condition` again: these belong to both.
    """

    prior: SparseGPPrior
    guide: Guide
    moments: WhitenedMoments | None = None

    def _blocks(
        self, X: Float[Array, "M D"]
    ) -> tuple[
        lx.AbstractLinearOperator | None, Float[Array, "M Z"], Float[Array, " M"]
    ]:
        """``K_zz``, or ``None`` if its factor is there, ``K_*z`` and ``diag K_**``."""
        if self.moments is None:
            return self.prior.predictive_blocks(X)
        with composite_call_context(self.prior.kernel):
            return None, self.prior.cross_covariance(X), self.prior.kernel_diag(X)

    def _marginals(
        self,
        K_xz: Float[Array, "N Z"],
        K_zz_op: lx.AbstractLinearOperator | None,
        K_xx_diag: Float[Array, " N"],
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        if self.moments is not None:
            return self.moments.predict(K_xz, K_xx_diag)
        return self.guide.predict(K_xz, K_zz_op, K_xx_diag)  # ty: ignore[unresolved-attribute]

    def predict(
        self, X_star: Float[Array, "M D"]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        """Predictive ``(mean, variance)`` of ``f`` at ``X_star``.

        Args:
            X_star: Test inputs, shape ``(M, D)``.

        Returns:
            ``(mean, var)``, each ``(M,)``, mean function included.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, WhitenedGuide, SparseGPPrior
            >>> prior = SparseGPPrior(RBF(), Z=jnp.linspace(0.0, 1.0, 4)[:, None])
            >>> cond = prior.condition(WhitenedGuide.init(prior.num_inducing))
            >>> mean, var = cond.predict(jnp.linspace(0.0, 1.0, 7)[:, None])
            >>> mean.shape
            (7,)
        """
        K_zz_op, K_xz, K_xx_diag = self._blocks(X_star)
        mean, var = self._marginals(K_xz, K_zz_op, K_xx_diag)
        return mean + self.prior.mean(X_star), var

    def _guide_joint(
        self,
        K_xz: Float[Array, "N Z"],
        K_zz_op: lx.AbstractLinearOperator | None,
        K_xx: Float[Array, "N N"],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"]]:
        if self.moments is not None:
            return self.moments.predict_joint(K_xz, K_xx)
        joint = getattr(self.guide, "predict_joint", None)
        if joint is None:
            raise NotImplementedError(
                f"{type(self.guide).__name__} has no predict_joint(K_xz, K_zz_op, "
                "K_xx), so only the variance at each point is known."
            )
        return joint(K_xz, K_zz_op, K_xx)

    def predict_joint(self, X_star: Float[Array, "M D"]) -> MultivariateNormal:
        r"""The joint posterior of ``f`` over the test points.

        $$
        \Sigma_* = K_{**} - K_{*Z} K_{ZZ}^{-1} K_{Z*}
          + K_{*Z} K_{ZZ}^{-1} S_q K_{ZZ}^{-1} K_{Z*}
        $$

        with the prior's ``jitter`` on the diagonal. It holds $M^2$ numbers; see
        `pyrox_gp.ConditionedGP.predict_joint`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.

        Returns:
            A `pyrox_gauss.MultivariateNormal` over ``M`` values.

        Raises:
            NotImplementedError: For a guide without ``predict_joint``.
        """
        with composite_call_context(self.prior.kernel):
            K_zz_op, K_xz, _ = self._blocks(X_star)
            K_star = self.prior.kernel(X_star, X_star)
        mean, covariance = self._guide_joint(K_xz, K_zz_op, K_star)
        jitter = resolve_jitter(self.prior.jitter, jnp.diagonal(K_star))
        covariance = covariance.at[jnp.diag_indices_from(covariance)].add(jitter)
        return posterior_normal(
            mean + self.prior.mean(X_star), covariance, jnp.diagonal(K_star)
        )

    def predict_linear(
        self, X_star: Float[Array, "M D"], weights: Float[Array, "J M"]
    ) -> MultivariateNormal:
        r"""The joint posterior of $J$ weighted sums over the test points.

        That of `predict_joint` under the weights, without the ``(M, M)`` matrix;
        see `pyrox_gp.ConditionedGP.predict_linear`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            weights: One row per sum, shape ``(J, M)``.

        Returns:
            A `pyrox_gauss.MultivariateNormal` over the ``J`` sums.

        Raises:
            NotImplementedError: For a guide without ``predict_joint``.
        """
        with composite_call_context(self.prior.kernel):
            K_zz_op, K_xz, K_diag = self._blocks(X_star)
            # A K_**, (J, M)
            half = weighted_cross(self.prior.kernel, weights, X_star, X_star)
        jitter = resolve_jitter(self.prior.jitter, K_diag)
        # A (K_** + jitter I) Aᵀ, (J, J)
        prior_covariance = einx.dot("i m, j m -> i j", half + jitter * weights, weights)
        mean, covariance = self._guide_joint(
            einx.dot("j m, m z -> j z", weights, K_xz), K_zz_op, prior_covariance
        )
        return posterior_normal(
            mean + weights @ self.prior.mean(X_star),
            covariance,
            jnp.diagonal(prior_covariance),
        )

    def sample(
        self,
        key: Array,
        X_star: Float[Array, "M D"],
        n_samples: int = 1,
        *,
        joint: bool = True,
    ) -> Float[Array, "S M"]:
        """Posterior draws of ``f`` at the test points, shape ``(S, M)``.

        Args:
            key: PRNG key.
            X_star: Test inputs, shape ``(M, D)``.
            n_samples: The number of draws ``S``.
            joint: ``True`` (the default) draws from `predict_joint`; ``False``
                draws every point on its own, which gives sums over the points
                an error that is too small. For a large map see
                `pyrox_gp.DecoupledPathwiseSampler`.
        """
        if joint:
            return draw_joint(key, self.predict_joint(X_star), n_samples)
        mean, var = self.predict(X_star)
        eps = jax.random.normal(key, (n_samples, mean.shape[0]), dtype=mean.dtype)
        return einx.multiply("m, s m -> s m", jnp.sqrt(var.clip(min=0.0)), eps) + mean

    def _term_blocks(
        self, X_star: Float[Array, "M D"], entry: str
    ) -> tuple[
        lx.AbstractLinearOperator | None,
        Float[Array, "C M Z"],
        Float[Array, "C M"],
    ]:
        """``K_zz`` of the whole kernel, ``K^(c)_*Z`` and ``diag K^(c)_**`` per term."""
        prior = self.prior
        if prior.Z is None:
            raise NotImplementedError(
                f"{entry} needs inducing points (Z=...): the features of an "
                "inducing= prior belong to the whole kernel, not to its terms."
            )
        with composite_call_context(prior.kernel):
            terms = sum_terms(prior.kernel, entry)
            K_zz_op = None if self.moments is not None else prior.inducing_operator()
            K_xz = jnp.stack([term(X_star, prior.Z) for term in terms])
            K_diag = jnp.stack([term.diag(X_star) for term in terms])
        return K_zz_op, K_xz, K_diag

    def predict_component(
        self, X_star: Float[Array, "M D"], component: int | Sequence[int]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        """Posterior of one part of a sum of kernels, or of a few parts together.

        See `pyrox_gp.ConditionedGP.predict_component`. The mean function belongs
        to no part.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            component: The position of the term in the sum, or several.

        Returns:
            The mean and the variance, each of shape ``(M,)``.

        Raises:
            ValueError: If the kernel is not a sum at its top level.
            NotImplementedError: For a prior on inducing features.
        """
        K_zz_op, K_xz, K_diag = self._term_blocks(X_star, "predict_component")
        chosen = jnp.asarray(term_positions(K_xz.shape[0], component))
        return self._marginals(
            K_xz[chosen].sum(axis=0), K_zz_op, K_diag[chosen].sum(axis=0)
        )

    def predict_components(
        self, X_star: Float[Array, "M D"], *, cov: bool = False
    ) -> tuple[Float[Array, "C M"], Float[Array, "C M"] | Float[Array, "C C M"]]:
        """Posterior of every part of a sum of kernels.

        See `pyrox_gp.ConditionedGP.predict_components`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            cov: ``True`` gives the covariance between the parts at each test
                point, which needs a guide with ``predict_joint``.

        Returns:
            The means, shape ``(C, M)``, and the variances, shape ``(C, M)``, or
            with ``cov=True`` the covariances, shape ``(C, C, M)``.

        Raises:
            ValueError: If the kernel is not a sum at its top level.
            NotImplementedError: For a prior on inducing features, or, with
                ``cov=True``, for a guide without ``predict_joint``.
        """
        K_zz_op, K_xz, K_diag = self._term_blocks(X_star, "predict_components")
        if cov:
            # one small joint per test point; K_zz is outside the vmap
            return jax.vmap(
                lambda cross, prior: self._guide_joint(cross, K_zz_op, jnp.diag(prior)),
                in_axes=(1, 1),
                out_axes=(1, 2),
            )(K_xz, K_diag)
        mean, var = self._marginals(
            einx.id("c m z -> (c m) z", K_xz), K_zz_op, K_diag.reshape(-1)
        )
        return mean.reshape(K_diag.shape), var.reshape(K_diag.shape)
