"""Sparse variational Markov-GP — inducing time points on top of an SDE prior.

`SparseMarkovGPPrior` is the sparse analogue of
`pyrox_ssm.MarkovGPPrior`: it wraps an `SDEKernel` and a
sorted inducing time grid ``Z`` of length ``M``, exposing the SVGP
building blocks ``(K_{ZZ}, K_{xZ}, \\mathrm{diag}\\,K_{xx})`` derived
from the SDE autocovariance

$$
k(\\tau) = H\\,\\exp(F\\,|\\tau|)\\,P_\\infty\\,H^\\top.
$$

The class duck-types `pyrox_gp.SparseGPPrior` so it composes
with the existing variational guides (`pyrox_gp.FullRankGuide`,
`pyrox_gp.MeanFieldGuide`, `pyrox_gp.WhitenedGuide`) and
the `pyrox_gp.svgp_elbo` / `pyrox_gp.svgp_factor`
infrastructure.

Cost: this surface is $O(M^3 + N M)$ per ELBO evaluation — the
inducing prior is built dense in $M$ and the guide owns a dense
$M\\times M$ covariance. A truly linear-in-$N$ Kalman-aware
ELBO that exploits the Markov factorisation of ``q(u)`` is a follow-up
(BayesNewton / MarkovFlow style); this surface is the SVGP-style
foundation it will build on.

Predictions at arbitrary test times use the same dense SVGP formula via
`ConditionedSparseMarkovGP.predict`. For mean-only predictions
on a long evaluation grid, the merged-grid Kalman trick from
`pyrox_ssm._markov` is asymptotically cheaper, but is not yet
wired in here.
"""

from __future__ import annotations

from collections.abc import Callable

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpyro
from gaussx_infer import (
    AbstractIntegrator,
    GaussianState,
    SDEKernel,
    expected_log_likelihood,
    gaussian_log_prob,
    sde_autocovariance,
)
from gaussx_linalg import (
    AbstractSolverStrategy,
    DenseSolver,
    symmetrize,
)
from jaxtyping import Array, Bool, Float, PRNGKeyArray
from pyrox.likelihoods import (
    GaussianLikelihood,
    Guide,
    Likelihood,
    _site_parameters,
)
from pyrox_gauss import MultivariateNormal

from pyrox_ssm._markov import _observation_mask, _require_stationary
from pyrox_ssm._markov_sites import as_gaussx_likelihood


def _psd_operator(K: Float[Array, "M M"]) -> lx.AbstractLinearOperator:
    """Wrap a Gram matrix as a PSD ``lineax`` operator."""
    return lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)


class SparseMarkovGPPrior(eqx.Module):
    r"""Sparse variational GP prior over an SDE kernel and inducing time grid.

    Equivalent role to `pyrox_gp.SparseGPPrior` but the
    covariance is derived from the state-space autocovariance
    $k(\tau) = H \exp(F\tau) P_\infty H^\top$ of an
    `SDEKernel`. Predictions and the SVGP ELBO go through the
    same `predictive_blocks` contract as the dense
    `SparseGPPrior`, so the existing variational guides
    (`pyrox_gp.FullRankGuide`, `pyrox_gp.MeanFieldGuide`,
    `pyrox_gp.WhitenedGuide`) and `pyrox_gp.svgp_elbo`
    work as-is.

    Attributes:
        sde_kernel: Any `SDEKernel` (Matern, Periodic, Cosine,
            Sum/Product compositions, ...).
        Z: Sorted, strictly increasing inducing times of shape ``(M,)``.
        mean_fn: Optional callable ``times -> (N,)`` global mean.
            Convenience accessor; not folded into the inducing prior.
        solver: Any ``gaussx_linalg.AbstractSolverStrategy``. Defaults to
            ``gaussx_linalg.DenseSolver()``.
        jitter: Diagonal regularisation added to ``K_{ZZ}`` for numerical
            stability.
    """

    sde_kernel: SDEKernel
    Z: Float[Array, " M"]
    mean_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None
    solver: AbstractSolverStrategy | None = None
    jitter: float = eqx.field(static=True, default=1e-6)

    def __init__(
        self,
        sde_kernel: SDEKernel,
        Z: Float[Array, " M"],
        mean_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
        solver: AbstractSolverStrategy | None = None,
        jitter: float = 1e-6,
    ) -> None:
        Z_arr = jnp.asarray(Z, dtype=jnp.result_type(Z, 0.0))
        if Z_arr.ndim != 1:
            raise ValueError(f"Z must be 1-D, got shape {tuple(Z_arr.shape)!r}")
        if Z_arr.shape[0] >= 2:
            try:
                if not bool(jnp.all(jnp.diff(Z_arr) > 0)):
                    raise ValueError("Z must be strictly increasing")
            except jax.errors.TracerBoolConversionError:
                pass
        self.sde_kernel = sde_kernel
        self.Z = Z_arr
        self.mean_fn = mean_fn
        self.solver = solver
        self.jitter = float(jitter)

    @property
    def num_inducing(self) -> int:
        """Number of inducing time points $M$."""
        return self.Z.shape[0]

    def mean(self, times: Float[Array, " N"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``times``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros_like(times)
        return self.mean_fn(times)

    def _stationary_variance(self) -> Float[Array, ""]:
        r"""Stationary marginal variance ``H P_inf H^T`` (= kernel variance)."""
        _F, _L, H, _Qc, P_inf = self.sde_kernel.sde_params()
        P_inf = _require_stationary(self.sde_kernel, P_inf)
        return (H @ P_inf @ H.T)[0, 0]

    def inducing_operator(self) -> lx.AbstractLinearOperator:
        r"""Return ``K_{ZZ} + \text{jitter}\,I`` as a PSD ``lineax`` operator."""
        # Pairwise |Zᵢ - Zⱼ| lags between inducing times → (M, M).
        diffs = jnp.abs(einx.subtract("i, j -> i j", self.Z, self.Z))
        K_zz = sde_autocovariance(self.sde_kernel, diffs)
        K_zz = symmetrize(K_zz)
        K_zz = K_zz.at[jnp.diag_indices_from(K_zz)].add(self.jitter)
        return _psd_operator(K_zz)

    def cross_covariance(self, times: Float[Array, " N"]) -> Float[Array, "N M"]:
        """``K_{XZ}`` — pairwise SDE autocov between training and inducing times."""
        t = jnp.asarray(times)
        # Pairwise |tₙ - Zₘ| lags between training and inducing times → (N, M).
        diffs = jnp.abs(einx.subtract("n, m -> n m", t, self.Z))
        return sde_autocovariance(self.sde_kernel, diffs)

    def kernel_diag(self, times: Float[Array, " N"]) -> Float[Array, " N"]:
        r"""Prior diagonal $\mathrm{diag}\,K(X, X)$.

        Constant for stationary SDE kernels — equal to ``H P_inf H^T``.
        """
        var0 = self._stationary_variance()
        return jnp.broadcast_to(var0, jnp.asarray(times).shape).astype(self.Z.dtype)

    def predictive_blocks(
        self, times: Float[Array, " N"]
    ) -> tuple[
        lx.AbstractLinearOperator,
        Float[Array, "N M"],
        Float[Array, " N"],
    ]:
        r"""Return ``(K_zz_op, K_xz, K_xx_diag)`` for the SVGP predictive math.

        Mirrors `SparseGPPrior.predictive_blocks`. Delegates to the
        three independent accessors:

        * `inducing_operator` — ``K_{ZZ} + \\text{jitter}\\,I``
          wrapped as a PSD `lineax` operator.
        * `cross_covariance` — pairwise SDE autocov ``K_{XZ}``.
        * `kernel_diag` — prior marginal variance, constant for
          stationary SDE kernels.

        Each accessor calls `SDEKernel.sde_params` independently;
        these calls are cheap (parameter unpacking, not a kernel build)
        so no shared-state caching is performed.
        """
        K_zz_op = self.inducing_operator()
        K_xz = self.cross_covariance(times)
        K_xx_diag = self.kernel_diag(times)
        return K_zz_op, K_xz, K_xx_diag

    def _resolved_solver(self) -> AbstractSolverStrategy:
        return DenseSolver() if self.solver is None else self.solver

    def log_prob(self, u: Float[Array, " M"]) -> Float[Array, ""]:
        r"""Log-density under the inducing prior.

        $p(u) = \mathcal{N}(0,\, K_{ZZ} + \text{jitter}\,I)$.
        """
        m = jnp.zeros(self.num_inducing, dtype=u.dtype)
        return gaussian_log_prob(
            m, self.inducing_operator(), u, solver=self._resolved_solver()
        )

    def sample(self, key: Array) -> Float[Array, " M"]:
        r"""Draw $u \sim p(u)$ from the inducing prior."""
        op = self.inducing_operator()
        loc = jnp.zeros(self.num_inducing, dtype=op.out_structure().dtype)
        mvn = MultivariateNormal(loc, op, solver=self._resolved_solver())
        return mvn.sample(key)

    def condition(self, guide: Guide) -> ConditionedSparseMarkovGP:
        r"""The sparse posterior for a fitted guide.

        For a sparse prior the observations are already summarised in the
        fitted guide $q(u) = \mathcal{N}(m_q, S_q)$, so `condition` takes the
        guide rather than ``y``; the result is

        $$
        q(f) = \int p(f \mid u)\, q(u)\, du,
        $$

        whose ``predict(t_star)`` gives the SVGP predictive marginals.

        Args:
            guide: The fitted guide over the inducing values, any
                `pyrox.likelihoods.Guide` with ``predict(K_xz, K_zz_op,
                K_xx_diag)`` (pyrox-gp's `FullRankGuide`, `WhitenedGuide`,
                …).

        Returns:
            The `ConditionedSparseMarkovGP` holding this prior and the guide.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import FullRankGuide
            >>> from pyrox_ssm import MaternSDE, SparseMarkovGPPrior
            >>> prior = SparseMarkovGPPrior(
            ...     MaternSDE(1.0, 0.6, order=1), jnp.linspace(0.0, 5.0, 6)
            ... )
            >>> guide = FullRankGuide.init(prior.num_inducing, scale=0.3)
            >>> mean, var = prior.condition(guide).predict(jnp.array([0.5, 6.0]))
        """
        return ConditionedSparseMarkovGP(prior=self, guide=guide)


# --- result type for predictions -----------------------------------------


class ConditionedSparseMarkovGP(eqx.Module):
    """Sparse Markov GP fitted to a guide.

    Returned by `SparseMarkovGPPrior.condition`. Bundles the
    `SparseMarkovGPPrior` and a fitted
    `pyrox_gp.Guide` so that ``predict(t_star)`` can be called
    against arbitrary test times. The math is the standard SVGP
    predictive

    $$
    \\mu_*(t) = K_{*Z} K_{ZZ}^{-1} m_q + \\mu(t),\\qquad
    \\sigma_*^2(t) = k(t, t) - K_{*Z} K_{ZZ}^{-1} K_{Z*}
                    + K_{*Z} K_{ZZ}^{-1} S_q K_{ZZ}^{-1} K_{Z*}.
    $$

    Cost is $O(M^3 + |t_*|\\,M)$ per call.
    """

    prior: SparseMarkovGPPrior
    guide: Guide

    def predict(
        self, t_star: Float[Array, " M_star"]
    ) -> tuple[Float[Array, " M_star"], Float[Array, " M_star"]]:
        """Predictive ``(mean, var)`` at arbitrary test times."""
        K_zz_op, K_xz, K_xx_diag = self.prior.predictive_blocks(t_star)
        mean, var = self.guide.predict(K_xz, K_zz_op, K_xx_diag)  # ty: ignore[unresolved-attribute]
        return mean + self.prior.mean(t_star), var

    def sample(
        self, key: PRNGKeyArray, t_star: Float[Array, " M_star"], n_paths: int = 1
    ) -> Float[Array, "S M_star"]:
        r"""Joint draws of the latent path $f(t_*)$ from the sparse posterior.

        The guide gives the variance of $f$ at a point from its row of
        $K_{*Z}$ and its prior variance, and the same formula holds for the
        sum of two points, so

        $$
        \mathrm{Cov}[f_i, f_j] = \tfrac{1}{2} \left( \mathbb{V}[f_i + f_j]
          - \mathbb{V}[f_i] - \mathbb{V}[f_j] \right)
        $$

        gives the joint covariance for any guide with ``predict``. Cost is
        $O(M_*^2 M + M_*^3)$, so this is for up to about a thousand test
        times; for a longer path use `pyrox_ssm.InducingStatesPrior`, whose
        draws cost $O(M_*)$.

        Args:
            key: PRNG key.
            t_star: Test times of shape ``(M_star,)``, in any order.
            n_paths: Number of joint draws $S$.

        Returns:
            The paths, shaped ``(S, M_star)``, mean function included.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> from pyrox_gp import FullRankGuide
            >>> from pyrox_ssm import MaternSDE, SparseMarkovGPPrior
            >>> prior = SparseMarkovGPPrior(
            ...     MaternSDE(1.0, 0.6, order=1), jnp.linspace(0.0, 5.0, 6)
            ... )
            >>> guide = FullRankGuide.init(prior.num_inducing, scale=0.3)
            >>> cond = prior.condition(guide)
            >>> cond.sample(jr.key(0), jnp.array([0.5, 0.6, 6.0]), n_paths=8).shape
            (8, 3)
        """
        prior = self.prior
        t_star = jnp.asarray(t_star)
        mean, var = self.predict(t_star)
        K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(t_star)
        i, j = jnp.triu_indices(t_star.shape[0], k=1)
        # k(t_i, t_j)
        K_ij = sde_autocovariance(prior.sde_kernel, jnp.abs(t_star[i] - t_star[j]))
        # 𝕍[f_i + f_j]
        _, var_sum = self.guide.predict(  # ty: ignore[unresolved-attribute]
            K_xz[i] + K_xz[j], K_zz_op, K_xx_diag[i] + K_xx_diag[j] + 2.0 * K_ij
        )
        off_diagonal = 0.5 * (var_sum - var[i] - var[j])
        cov = jnp.diag(var).at[i, j].set(off_diagonal).at[j, i].set(off_diagonal)
        return MultivariateNormal(mean, _psd_operator(cov)).sample(key, (n_paths,))


# --- ELBO + NumPyro hook --------------------------------------------------


def sparse_markov_elbo(
    prior: SparseMarkovGPPrior,
    guide: Guide,
    likelihood: Likelihood,
    times: Float[Array, " N"],
    y: Float[Array, " N"],
    *,
    integrator: AbstractIntegrator | None = None,
    mask: Bool[Array, " N"] | None = None,
) -> Float[Array, ""]:
    r"""Sparse variational ELBO for `SparseMarkovGPPrior`.

    Mirrors `pyrox_gp.svgp_elbo` for the SDE-derived sparse
    Markov prior. Builds the SVGP predictive blocks
    $(K_{ZZ}, K_{XZ}, \mathrm{diag}\,K_{XX})$ from the prior, asks
    the guide for the predictive marginals
    $(\mu_n, \sigma_n^2) = q(f_n)$, and combines them with a closed-form
    Gaussian or quadrature-based expected log-likelihood and the
    inducing KL term:

    $$
    \mathcal{L} = \sum_n \mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]
                - \mathrm{KL}[q(u) \\| p(u)].
    $$

    With an observation mask $o_n \in \{0, 1\}$ only the observed points
    score, $\sum_n o_n\, \mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]$; the
    KL term is unchanged.

    Unlike `pyrox_gp.svgp_elbo`, ``times`` stays as a 1-D vector
    of shape ``(N,)`` — the SDE-pair autocov works on raw 1-D times and
    has no need for a feature dimension.

    Args:
        prior: `SparseMarkovGPPrior` over an SDE kernel and
            inducing time grid.
        guide: Variational guide over inducing values.
        likelihood: Observation model.
        times: Training times of shape ``(N,)``.
        y: Observations of shape ``(N,)``.
        integrator: ``gaussx`` integrator for non-conjugate
            likelihoods. ``None`` is fine for
            `pyrox.likelihoods.GaussianLikelihood`.
        mask: Optional ``(N,)`` boolean mask, ``True`` where a point is
            observed. Masked entries of ``y`` may be ``NaN``; they are
            replaced before any arithmetic.

    Returns:
        Scalar ELBO value (higher is better).

    Raises:
        ValueError: If a non-conjugate likelihood is used without an
            integrator, or if ``mask`` is not shaped like ``y``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox.likelihoods import GaussianLikelihood
        >>> from pyrox_gp import FullRankGuide
        >>> from pyrox_ssm import MaternSDE, SparseMarkovGPPrior, sparse_markov_elbo
        >>> prior = SparseMarkovGPPrior(MaternSDE(1.0, 0.5, order=1), jnp.arange(3.0))
        >>> times = jnp.linspace(0.0, 2.0, 6)
        >>> y = jnp.array([0.1, jnp.nan, 0.3, 0.2, 0.0, 0.4])
        >>> mask = ~jnp.isnan(y)
        >>> guide, lik = FullRankGuide.init(3), GaussianLikelihood(0.1)
        >>> elbo = sparse_markov_elbo(prior, guide, lik, times, y, mask=mask)
    """
    from gaussx_infer import variational_elbo_gaussian

    times_arr = jnp.asarray(times)
    K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(times_arr)
    f_loc, f_var = guide.predict(K_xz, K_zz_op, K_xx_diag)  # ty: ignore[unresolved-attribute]
    f_loc = f_loc + prior.mean(times_arr)
    kl = guide.kl_divergence(K_zz_op)  # ty: ignore[unresolved-attribute]

    if isinstance(likelihood, GaussianLikelihood):
        site_noise = _site_parameters(likelihood, y)
        if mask is None and not site_noise:
            return variational_elbo_gaussian(
                y,
                f_loc,
                f_var,
                likelihood.noise_var,  # ty: ignore[invalid-argument-type]
                kl,
            )
        if mask is None:
            observed = jnp.ones(jnp.shape(y), dtype=bool)
        else:
            observed = _observation_mask(mask, jnp.asarray(y))
        noise_var = site_noise.get("noise_var", likelihood.noise_var) * jnp.ones_like(
            f_loc
        )
        # a masked reading may have no error estimate either
        noise_var = jnp.where(observed, noise_var, 1.0)
        y_obs = jnp.where(observed, y, jnp.zeros((), dtype=f_loc.dtype))
        no_kl = jnp.zeros((), dtype=f_loc.dtype)

        def point_ell(y_n, m_n, v_n, noise_n):
            # 𝔼_q[log 𝒩(yₙ; fₙ, σₙ²)] for one point: the ELBO of a single site
            return variational_elbo_gaussian(
                y_n[None], m_n[None], v_n[None], noise_n, no_kl
            )

        # ∑ₙ oₙ 𝔼_q[log 𝒩(yₙ; fₙ, σₙ²)]
        ell_points = jax.vmap(point_ell)(y_obs, f_loc, f_var, noise_var)
        return jnp.sum(jnp.where(observed, ell_points, 0.0)) - kl

    if integrator is None:
        raise ValueError(
            "Non-conjugate likelihoods require an integrator "
            "(e.g. gaussx_infer.GaussHermiteIntegrator). "
            "Pass integrator=GaussHermiteIntegrator(order=20)."
        )
    # q(fₙ) = 𝒩(mₙ, vₙ) at each time, independent across sites for the ELL
    state = GaussianState(f_loc, lx.DiagonalLinearOperator(f_var))
    # ∑ₙ oₙ 𝔼_q[log p(yₙ ∣ fₙ)]
    if mask is not None:
        _observation_mask(mask, jnp.asarray(y))  # shape check
    site_lik = as_gaussx_likelihood(likelihood, y, mask=mask)
    ell = expected_log_likelihood(site_lik, state, integrator)
    return ell - kl


def sparse_markov_factor(
    name: str,
    prior: SparseMarkovGPPrior,
    guide: Guide,
    likelihood: Likelihood,
    times: Float[Array, " N"],
    y: Float[Array, " N"],
    *,
    integrator: AbstractIntegrator | None = None,
    mask: Bool[Array, " N"] | None = None,
) -> None:
    r"""Register `sparse_markov_elbo` as a NumPyro factor site.

    With a mask, only the observed points score:

    $$
    \mathcal{L} = \sum_n o_n\, \mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]
                - \mathrm{KL}[q(u) \| p(u)].
    $$

    Args:
        name: The factor site name.
        prior: `SparseMarkovGPPrior` over an SDE kernel and inducing grid.
        guide: Variational guide over inducing values.
        likelihood: Observation model.
        times: Training times of shape ``(N,)``.
        y: Observations of shape ``(N,)``; masked entries may be ``NaN``.
        integrator: ``gaussx`` integrator for non-conjugate likelihoods.
        mask: Optional ``(N,)`` boolean mask, ``True`` where observed.

    Examples:
        >>> import jax.numpy as jnp
        >>> from numpyro import handlers
        >>> from pyrox.likelihoods import GaussianLikelihood
        >>> from pyrox_gp import FullRankGuide
        >>> from pyrox_ssm import MaternSDE, SparseMarkovGPPrior, sparse_markov_factor
        >>> prior = SparseMarkovGPPrior(MaternSDE(1.0, 0.5, order=1), jnp.arange(3.0))
        >>> times, y = jnp.linspace(0.0, 2.0, 6), jnp.ones(6)
        >>> mask = jnp.array([True, True, False, True, True, True])
        >>> with handlers.trace() as tr:
        ...     sparse_markov_factor(
        ...         "elbo", prior, FullRankGuide.init(3), GaussianLikelihood(0.1),
        ...         times, y, mask=mask,
        ...     )
    """
    numpyro.factor(
        name,
        sparse_markov_elbo(
            prior, guide, likelihood, times, y, integrator=integrator, mask=mask
        ),
    )
