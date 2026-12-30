"""Site-based non-Gaussian inference for `MarkovGPPrior`.

Couples the site-based view from `pyrox_gp._inference_nongauss`
(each likelihood factor contributes a diagonal Gaussian site with
naturals $(\\lambda, \\Lambda)$) to the linear-time Kalman /
RTS-smoother backbone in `pyrox_ssm._markov`.

Each iteration runs the filter + smoother once with per-step
pseudo-observation variance $R_n = 1/\\Lambda_n$ and pseudo-target
$\\tilde y_n = \\lambda_n / \\Lambda_n$ to obtain the marginal
posterior $q(f_n) = \\mathcal{N}(m_n, V_n)$ on the training grid;
strategies differ only in how new site naturals are obtained from the
local likelihood given ``(m_n, V_n)``. Cost is $O(I N d^3)$ for
``I`` iterations on ``N`` time points and SDE state dimension ``d`` —
linear in ``N``, where the dense path is $O(I N^3)$.

Predictions reuse the same Kalman trick: the merged grid
``sort(times \\cup t_star)`` with the test points masked produces
self-consistent smoothed marginals at arbitrary test times.

Every ``fit`` takes an optional observation ``mask``. A masked site has
zero gradient and zero curvature, so its naturals are
$(\\lambda_n, \\Lambda_n) = (0, 0)$ and the filter skips its update:
masking step $k$ fits the same sites at the kept steps as dropping it.

Each strategy's iteration is a pure map $s \\mapsto T_\\alpha(s)$ on the site
naturals $s = (\\lambda, \\Lambda)$, with the damping $\\alpha$ inside it,
$T_\\alpha(s) = (1 - \\alpha)\\, s + \\alpha\\, T(s)$, and the loop is
`argminax.solve.site_fixed_point`, in the code pyrox-gp's strategies share
(`pyrox_gauss._site_loop`). It stops at the first iteration whose change in
every site natural is within a tenth of ``tol`` of the new value, absolutely
and relatively. A fit therefore
traces under `jax.jit`, and its gradient with respect to the prior's
hyperparameters $\\theta$ comes from the implicit function theorem at the fixed
point $s^\\star$ (`markov_implicit_adjoint`, the default ``adjoint`` of every
strategy but `LaplaceMarkovInference`),

$$
\\frac{\\partial s^\\star}{\\partial \\theta}
  = \\Big(I - \\frac{\\partial T_\\alpha}{\\partial s}\\Big)^{-1}
    \\frac{\\partial T_\\alpha}{\\partial \\theta}\\Big|_{s^\\star},
$$

which costs one linear solve however many iterations ran; the default solves
it matrix-free with GMRES, from Jacobian-vector products of the step. Damping
does not move the fixed point, so the gradient does not depend on $\\alpha$
either. It is the gradient at a fixed point only when the loop converged: check
``converged``. `LaplaceMarkovInference` instead differentiates through the
iterations by default (`optimistix.RecursiveCheckpointAdjoint`), which is
cheaper when its capped Newton step converges in a few iterations; its
``adjoint`` attribute sets out the trade-off.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Literal

import argminax.adjoint
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpyro
import optimistix as optx
from gaussx_infer import (
    AbstractIntegrator,
    GaussHermiteIntegrator,
    site_evidence_correction,
)
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from pyrox.likelihoods import Likelihood
from pyrox_gauss._site_loop import (
    _CavityUpdate,
    _fit_cavity_sites,
    _fit_newton_sites,
    _LinearisationUpdate,
    _mask_sites as _mask_sites,
    _PropagationUpdate,
    _pseudo_readings,
    _require_gauss_hermite,
    _SitePrior,
    _Sites,
)

from pyrox_ssm._markov import (
    _is_stationary,
    _kalman_filter,
    _observation_mask,
    _require_stationary,
    _rts_smoother,
    _sample_latent_paths,
)
from pyrox_ssm._markov_sites import as_gaussx_likelihood


if TYPE_CHECKING:
    from pyrox_ssm._markov import MarkovGPPrior


# --- core smoother helpers ----------------------------------------------


def _prior_marginal_variance(prior: MarkovGPPrior) -> Float[Array, " N"]:
    r"""Prior marginal variance ``Var[f(t_n)]`` per training time.

    Stationary 1-D SDE kernels have a *constant* marginal variance equal
    to $H P_\infty H^\top$ (equivalent to the kernel ``variance``); we
    broadcast it to ``(N,)`` so it can seed the cavity-update loops in PL
    and EP without hard-coding ``1.0`` on rescaled kernels.

    A non-stationary kernel has no such constant — the marginal variance
    of an integrated Wiener process grows with $t$ — so the prior is
    propagated through the Kalman recursion with every observation masked
    out, which reports $H P_k H^\top$ per step and costs one
    $O(N d^3)$ pass. That route would give the same answer for a
    stationary kernel, but the closed form is exact and free, so it is
    kept for the case that has one.
    """
    H = prior.sde_kernel.measurement_row()
    if _is_stationary(prior.sde_kernel):
        P_inf = _require_stationary(
            prior.sde_kernel, prior.sde_kernel.sde_params().P_inf
        )
        var0 = (H @ P_inf @ H.T)[0, 0]
        return jnp.broadcast_to(var0, prior.times.shape)

    times = prior.times
    A_seq, Q_seq = prior.sde_kernel.discretise_times(times)
    zeros = jnp.zeros_like(times)
    # mask = 0 everywhere: no update ever fires, so the filter propagates
    # the prior alone and the residual / R values below are inert. R must
    # still be finite to keep NaN out of the (skipped) update.
    _m_pred, P_pred, _m_filt, _P_filt, _ll = _kalman_filter(
        H,
        prior.initial_covariance(),
        A_seq,
        Q_seq,
        zeros,
        zeros,
        jnp.ones_like(times),
        parallel=prior.parallel,
    )
    return jax.vmap(lambda P: (H @ P @ H.T)[0, 0])(P_pred)


def _markov_smoothed_posterior(
    prior: MarkovGPPrior,
    nat1: Float[Array, " N"],
    nat2: Float[Array, " N"],
    observed: Bool[Array, " N"] | None = None,
) -> tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, ""]]:
    r"""Smoothed marginals on the training grid given diagonal site naturals.

    Treats the sites as a synthetic Gaussian likelihood with per-step
    variance $1/\Lambda_n$ and target $\lambda_n / \Lambda_n$
    (centred on the prior mean), then runs filter + RTS smoother. Returns
    ``(f_mean, f_var, log_marg)`` over the training times where
    ``log_marg`` is the Kalman log-likelihood of the *pseudo-observations*
    (used as a Laplace-style approximation to the true marginal). A step
    with ``observed`` ``False`` runs the predict only; its zero site is
    replaced by a unit placeholder first, so no ``0 / 0`` is ever formed.
    """
    H = prior.sde_kernel.measurement_row()
    init_cov = prior.initial_covariance()
    times = prior.times
    A_seq, Q_seq = prior.sde_kernel.discretise_times(times)
    observed = _observation_mask(None, times) if observed is None else observed
    pseudo_targets, R_seq = _pseudo_readings((nat1, nat2), observed)
    residual = pseudo_targets - prior.mean(times)
    m_pred, P_pred, m_filt, P_filt, log_marg = _kalman_filter(
        H, init_cov, A_seq, Q_seq, residual, observed, R_seq, parallel=prior.parallel
    )
    m_smooth, P_smooth = _rts_smoother(m_pred, P_pred, m_filt, P_filt, A_seq)
    f_mean = (m_smooth @ H.T)[:, 0] + prior.mean(times)
    f_var = jax.vmap(lambda P: (H @ P @ H.T)[0, 0])(P_smooth)
    f_var = jnp.maximum(f_var, 1e-12)
    return f_mean, f_var, log_marg


class _MarkovSitePrior(_SitePrior):
    """`pyrox_gauss._site_loop._SitePrior` over the Kalman smoother."""

    prior: MarkovGPPrior

    def marginals(self) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        mean = jnp.asarray(self.prior.mean(self.prior.times))
        return mean, _prior_marginal_variance(self.prior).astype(mean.dtype)

    def posterior(
        self, sites: _Sites, observed: Bool[Array, " N"] | None, *, variance: bool
    ) -> tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, ""]]:
        return _markov_smoothed_posterior(self.prior, *sites, observed)

    def log_evidence(
        self,
        sites: _Sites,
        observed: Bool[Array, " N"] | None,
        mean: Float[Array, " N"],
        log_likelihood: Float[Array, ""],
        state: Float[Array, ""],
    ) -> Float[Array, ""]:
        # log Z = log Z_Kalman + log_lik − Σₙ oₙ log 𝒩(μ_site,n; mₙ, dₙ)
        return state + site_evidence_correction(
            log_likelihood, mean, *sites, mask=observed
        )


def markov_implicit_adjoint() -> optx.ImplicitAdjoint:
    r"""The implicit adjoint of the Markov strategies, safe to use inside NUTS.

    The implicit function theorem at the fixed point $s^\star$ (see the module
    notes), solved matrix-free: $I - \partial T_\alpha / \partial s$ is not
    symmetric, so ``lineax.GMRES`` (``rtol`` and ``atol`` ``1e-10``, restart
    20, at most 50 steps), which needs only products with the operator. No
    ``(2N, 2N)`` Jacobian is formed, and each product costs one Kalman smoother
    pass. A solve that fails returns a value instead of raising: where the fit
    is already non-finite the gradient is non-finite, and a solve that stops at
    ``max_steps`` keeps its last iterate. A bare ``optimistix.ImplicitAdjoint``
    raises in both cases, which ends a NUTS chain. The mechanism is
    ``argminax.adjoint.safe_implicit_adjoint``; only the GMRES setting is
    Markov-specific.

    The default ``adjoint`` of `GaussNewtonMarkovInference`,
    `PosteriorLinearizationMarkov` and `ExpectationPropagationMarkov`; pass it
    to `LaplaceMarkovInference` for the trade-off its ``adjoint`` attribute
    describes.

    Returns:
        An ``optimistix.ImplicitAdjoint`` for a strategy's ``adjoint``.

    Examples:
        >>> import pyrox_ssm as pss
        >>> strategy = pss.LaplaceMarkovInference(
        ...     adjoint=pss.markov_implicit_adjoint()
        ... )
    """
    return argminax.adjoint.safe_implicit_adjoint(
        lx.GMRES(rtol=1e-10, atol=1e-10, restart=20, max_steps=50)
    )


_IMPLICIT_ADJOINT = markov_implicit_adjoint()


# --- result type ---------------------------------------------------------


# The smallest tolerance handed to argminax, which floors it at 64 machine
# epsilons of the sites' dtype: the loop then stops only at that floor.
_ZERO_TOLERANCE_STANDIN = 1e-300


def _loop_tolerance(tol: float) -> float:
    """``tol`` for `argminax.solve.site_fixed_point`, which needs ``tol > 0``.

    ``tol=0.0`` once ran every iteration of ``max_iter``; it is deprecated and
    now runs until the change falls below argminax's floor of 64 machine
    epsilons, which is the same fit to rounding.

    Args:
        tol: The strategy's tolerance.

    Returns:
        ``tol``, or a positive stand-in for a deprecated ``tol=0.0``.
    """
    if tol != 0.0:
        return tol
    warnings.warn(
        "tol=0.0 is deprecated and will be refused in a later release; pass a "
        "positive tol (argminax floors it at 64 machine epsilons) and bound "
        "the loop with max_iter.",
        DeprecationWarning,
        stacklevel=4,
    )
    return _ZERO_TOLERANCE_STANDIN


class ConditionedNonGaussMarkovGP(eqx.Module):
    """Markov GP conditioned on a non-Gaussian likelihood via a site-based strategy.

    Equivalent role to `pyrox_ssm.ConditionedMarkovGP` but the
    posterior over training latents is a generic Gaussian
    approximation produced by one of the strategies in this module
    rather than the closed-form Gaussian-likelihood smoother. Predictions
    at arbitrary test times use the standard *site-as-pseudo-observation*
    trick on the merged grid ``sort(times | t_star)`` with the test
    points masked.

    Attributes:
        prior: The originating `MarkovGPPrior`.
        y: Training targets (kept for round-trip / diagnostics).
        site_nat1: Diagonal site naturals $\\lambda \\in \\mathbb{R}^N$.
        site_nat2: Diagonal site precisions $\\Lambda \\in \\mathbb{R}^N$
            (positive).
        q_mean: Posterior mean over training latents.
        q_var: Marginal posterior variance per training point.
        log_marginal_approx: Approximate log marginal likelihood
            $\\log p(y)$: the Kalman marginal of the fitted Gaussian sites with
            the pseudo-data fit swapped for the data fit at the posterior
            mean, the same Laplace-style correction for every strategy, or
            EP's own evidence for ``ExpectationPropagationMarkov(evidence="ep")``.
        n_iter: Iterations used by the strategy, a ``()`` integer array (a
            traced value under `jax.jit`).
        converged: Whether the strategy's ``tol`` was met within ``max_iter``
            iterations, a ``()`` boolean array (a traced value under
            `jax.jit`). Gradients of a fit that did not converge are not those
            of a fixed point.
        mask: Optional ``(N,)`` boolean observation mask the strategy was
            fitted with; masked sites hold zero naturals and `predict`
            leaves them out of the update. ``None`` means every site is
            observed.
    """

    prior: MarkovGPPrior
    y: Float[Array, " N"]
    site_nat1: Float[Array, " N"]
    site_nat2: Float[Array, " N"]
    q_mean: Float[Array, " N"]
    q_var: Float[Array, " N"]
    log_marginal_approx: Float[Array, ""]
    n_iter: Int[Array, ""]
    converged: Bool[Array, ""]
    mask: Bool[Array, " N"] | None = None

    def predict(
        self,
        t_star: Float[Array, " M"],
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        r"""Predictive marginals ``(mean, var)`` at arbitrary test times.

        Re-runs filter + smoother over the merged grid
        ``sort(times \cup t_star)`` with per-step pseudo-observation
        variances ``1/Λ_n`` on the training points and the test points
        masked out of the update step. Cost is $O((N + M)\,d^3)$.
        """
        H = self.prior.sde_kernel.measurement_row()
        times = self.prior.times
        t_star = jnp.asarray(t_star, dtype=times.dtype)

        N = times.shape[0]
        M = t_star.shape[0]
        merged = jnp.concatenate([times, t_star], axis=0)
        order = jnp.argsort(merged, stable=True)
        merged_sorted = merged[order]

        observed = _observation_mask(self.mask, times)
        is_obs = jnp.concatenate(
            [observed.astype(times.dtype), jnp.zeros(M, dtype=times.dtype)]
        )[order]
        pseudo_targets, R_train = _pseudo_readings(
            (self.site_nat1, self.site_nat2), observed
        )
        residual_full = jnp.concatenate(
            [
                pseudo_targets - self.prior.mean(times),
                jnp.zeros(M, dtype=self.y.dtype),
            ]
        )[order]
        # ``R_seq`` for masked steps is irrelevant (the update is
        # skipped) but must be finite to avoid NaN propagation through
        # the filter; use 1.0 as a safe placeholder.
        R_full = jnp.concatenate([R_train, jnp.ones(M, dtype=self.y.dtype)])[order]

        init_cov = self.prior.initial_covariance(merged_sorted[0])
        A_seq, Q_seq = self.prior.sde_kernel.discretise_times(merged_sorted)
        m_pred, P_pred, m_filt, P_filt, _ = _kalman_filter(
            H,
            init_cov,
            A_seq,
            Q_seq,
            residual_full,
            is_obs,
            R_full,
            parallel=self.prior.parallel,
        )
        m_smooth, P_smooth = _rts_smoother(m_pred, P_pred, m_filt, P_filt, A_seq)

        inv_order = jnp.argsort(order, stable=True)
        test_positions = inv_order[N:]
        m_test_state = m_smooth[test_positions]
        P_test_state = P_smooth[test_positions]
        means = (m_test_state @ H.T)[:, 0] + self.prior.mean(t_star)
        vars_ = jax.vmap(lambda P: (H @ P @ H.T)[0, 0])(P_test_state)
        return means, jnp.maximum(vars_, 0.0)

    def sample(
        self,
        key: PRNGKeyArray,
        n_paths: int = 1,
        t_star: Float[Array, " M"] | None = None,
    ) -> Float[Array, "S M"]:
        r"""Joint draws of the latent path $f(t_*)$ from the Gaussian fit.

        The fitted sites act as Gaussian observations, $\lambda_n / \Lambda_n$
        with variance $1 / \Lambda_n$, and the draws walk back through their
        filter as `pyrox_ssm.ConditionedMarkovGP.sample` does. Each draw is a
        whole path, so a total or a maximum over several times gets its joint
        uncertainty under the approximation, and the per-time moments converge
        to `predict`'s. For observations, push the draws through the
        likelihood.

        Args:
            key: PRNG key.
            n_paths: Number of joint draws $S$.
            t_star: Optional test times ``(M,)``, in any order; ``None``
                draws at the training times.

        Returns:
            The paths, shaped ``(S, M)`` (``(S, N)`` at the training times),
            mean function included.

        Examples:
            The expected number of events over six days, with its error bar:

            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> import numpyro.distributions as dist
            >>> import pyrox_ssm as pss
            >>> from pyrox.likelihoods import DistLikelihood
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=1)
            >>> prior = pss.MarkovGPPrior(kernel, jnp.arange(6.0))
            >>> counts = DistLikelihood(lambda f: dist.Poisson(jnp.exp(f)))
            >>> y = jnp.array([1.0, 3.0, 2.0, 0.0, 1.0, 0.0])
            >>> laplace = pss.LaplaceMarkovInference()
            >>> cond = prior.condition_nongauss(counts, y, strategy=laplace)
            >>> paths = cond.sample(jr.key(0), n_paths=64)
            >>> total = jnp.exp(paths).sum(axis=1)
            >>> total.shape
            (64,)
        """
        observed = _observation_mask(self.mask, self.prior.times)
        return _sample_latent_paths(
            self.prior,
            *_pseudo_readings((self.site_nat1, self.site_nat2), observed),
            observed,
            key,
            n_paths,
            t_star,
        )


# --- Laplace -------------------------------------------------------------


class LaplaceMarkovInference(eqx.Module):
    r"""Laplace approximation for `MarkovGPPrior`.

    Fixed-point Newton on the smoothed posterior: each iteration runs
    filter + smoother with the current sites to obtain the posterior mean
    $\hat f$, then sets the site naturals from the per-point gradient
    $g_n$ and curvature $h_n$ of $\log p(y \mid f)$ at $\hat f$,

    $$
    T(s) = (g - h \odot \hat f,\; -h), \qquad
    s \leftarrow (1 - \alpha)\, s + \alpha\, T(s),
    $$

    with the site precision $\Lambda = -h$ clipped to ``precision_floor``.

    The step size $\alpha$ is ``damping`` times a cap on how far one step may
    move the posterior mean. With $f^N$ the posterior mean
    under the full Newton sites $T(s)$ and $\sigma_n$ the prior's marginal
    standard deviation at $t_n$,

    $$
    \alpha = \alpha_d \min(1,\, \delta / \max_n |f^N_n - \hat f_n| / \sigma_n),
    $$

    with $\alpha_d$ = ``damping`` and $\delta$ = ``max_step``.
    A full Newton step on a Bernoulli likelihood at a large prior variance
    overshoots and cycles without converging, however many iterations it is
    given; the cap shortens those steps and keeps the full step wherever it
    is short, so convergence near the mode stays quadratic. Any
    $\alpha > 0$ leaves the fixed point, and so the fit and its implicit
    gradient, unchanged. The cap costs one more filter and smoother pass per
    iteration (and, for a non-stationary kernel, one pass per fit for
    $\sigma_n$); ``max_step=None`` turns it off and takes the full step.
    The loop is `argminax.solve.site_fixed_point`, so a fit traces under
    `jax.jit` and differentiates through ``adjoint`` (see the module notes).

    Attributes:
        max_iter: Newton iterations. Default ``50``; a capped fit usually
            converges in under 20.
        tol: Convergence tolerance: the loop stops at the first iteration
            where every site natural $\lambda_n$, $\Lambda_n$ changed by less
            than ``0.1 * tol * (1 + |new value|)``, which leaves the posterior
            marginals within about ``tol`` of the fixed point. Default
            ``1e-6``.
        damping: Factor $\alpha_d$ in (0, 1] on every Newton
            step, on top of ``max_step``. Default ``1.0``. With the cap on it
            is rarely needed, and it slows every iteration, not only the
            long steps.
        max_step: The largest change one step may make to the posterior
            mean, $\delta$, in prior standard deviations $\sigma_n$. Default
            ``1.0``. ``None`` takes the full Newton step.
        precision_floor: Lower bound on the diagonal precision. Default
            ``1e-6``.
        adjoint: How gradients pass through the loop. Default
            ``optimistix.RecursiveCheckpointAdjoint()``, reverse-mode through
            the iterations that ran. The alternative is
            `markov_implicit_adjoint`, the implicit function theorem at the
            fixed point. Both match central differences equally well on a
            converged fit (relative error 5e-9 to 1.4e-8 on a 365-day
            Bernoulli record). They differ as follows:

            - Cost. With the step cap a fit typically converges in about 7
              iterations, and then the checkpoint gradient is about 1.8 times
              cheaper (116 against 207 ms at N = 365, 422 against 783 ms at
              N = 1460, on CPU). Its cost grows with the iterations run, so a
              fit that needs many (a small ``damping``, ``max_step=None``, or
              a fit that runs to ``max_iter``) can make the implicit adjoint
              the cheaper one. The implicit gradient costs about four
              reverse Kalman passes however many iterations ran.
            - Memory. The checkpoints hold up to ``max_iter`` copies of the
              ``(N,)`` site naturals; the implicit adjoint holds a few.
            - What it is the gradient of. The checkpoint gradient is that of
              the last iterate, so it matches the fixed point's only as
              closely as the loop converged, and it depends on ``damping``
              and ``max_step``. The implicit gradient is the fixed point's
              whatever the path to it.
            - Forward mode. The checkpoint adjoint supports reverse mode only:
              ``jax.jacfwd`` (or NumPyro's
              ``forward_mode_differentiation=True``) raises, where the
              implicit adjoint supports both. ``jax.grad`` and
              ``jax.hessian`` work with either.
            - Failures. Neither raises inside NUTS: a non-finite fit gives a
              non-finite gradient.

            For small $N$, ``optimistix.ImplicitAdjoint()`` solves the dense
            ``(2N, 2N)`` Jacobian by LU.
    """

    max_iter: int = eqx.field(static=True, default=50)
    tol: float = eqx.field(static=True, default=1e-6)
    damping: float = eqx.field(static=True, default=1.0)
    precision_floor: float = eqx.field(static=True, default=1e-6)
    adjoint: optx.AbstractAdjoint = optx.RecursiveCheckpointAdjoint()
    # last, so the earlier fields keep their positions
    max_step: float | None = eqx.field(static=True, default=1.0)

    def fit(
        self,
        prior: MarkovGPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussMarkovGP:
        r"""Fit the sites by Newton steps on the smoothed posterior mean.

        Args:
            prior: The `pyrox_ssm.MarkovGPPrior` over the observation times.
            likelihood: Any scalar-latent `pyrox.likelihoods.Likelihood`.
            y: Observations of shape ``(N,)``; masked entries may be ``NaN``.
            mask: Optional ``(N,)`` boolean mask, ``True`` where observed. A
                masked site contributes $g_n = h_n = 0$, so its naturals are
                $(\lambda_n, \Lambda_n) = (0, 0)$ and the filter skips it.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussMarkovGP` with the fitted sites.

        Examples:
            >>> import jax
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import BernoulliLikelihood
            >>> from pyrox_ssm import MaternSDE, MarkovGPPrior
            >>> from pyrox_ssm import LaplaceMarkovInference
            >>> prior = MarkovGPPrior(MaternSDE(1.0, 0.5, order=1), jnp.arange(4.0))
            >>> y = jnp.array([1.0, 0.0, jnp.nan, 1.0])
            >>> mask = jnp.array([True, True, False, True])
            >>> strategy = LaplaceMarkovInference()
            >>> cond = strategy.fit(prior, BernoulliLikelihood(), y, mask=mask)

            The fit traces, so the Laplace evidence jits and differentiates:

            >>> def evidence(ell):
            ...     p = MarkovGPPrior(MaternSDE(1.0, ell, order=1), jnp.arange(4.0))
            ...     fit = strategy.fit(p, BernoulliLikelihood(), y, mask=mask)
            ...     return fit.log_marginal_approx
            >>> grad = jax.jit(jax.grad(evidence))(0.5)
        """
        return _fit(self, prior, likelihood, y, mask, data)


# --- Gauss-Newton --------------------------------------------------------


class GaussNewtonMarkovInference(eqx.Module):
    r"""Gauss-Newton (Markov) inference: Newton with a strict PSD floor.

    Identical to `LaplaceMarkovInference` for log-concave
    likelihoods (Bernoulli, Poisson). For non-log-concave likelihoods
    (StudentT) the larger ``precision_floor`` keeps the Newton step
    PSD-stable. Same fixed-point loop, damping and tolerance as
    `LaplaceMarkovInference`; its default adjoint is the implicit one.

    Attributes:
        max_iter: Newton iterations. Default ``20``.
        tol: Convergence tolerance on the site naturals, as in
            `LaplaceMarkovInference`. Default ``1e-6``.
        damping: Step-size in (0, 1]. Default ``1.0``.
        precision_floor: Strict positive floor. Default ``1e-3``.
        adjoint: How gradients pass through the loop. Default
            `markov_implicit_adjoint`; `LaplaceMarkovInference` sets out
            the trade-off against ``optimistix.RecursiveCheckpointAdjoint()``.
    """

    max_iter: int = eqx.field(static=True, default=20)
    tol: float = eqx.field(static=True, default=1e-6)
    damping: float = eqx.field(static=True, default=1.0)
    precision_floor: float = eqx.field(static=True, default=1e-3)
    adjoint: optx.AbstractAdjoint = _IMPLICIT_ADJOINT

    def fit(
        self,
        prior: MarkovGPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussMarkovGP:
        r"""Fit the sites by Gauss-Newton steps, as `LaplaceMarkovInference`.

        Args:
            prior: The `pyrox_ssm.MarkovGPPrior` over the observation times.
            likelihood: Any scalar-latent `pyrox.likelihoods.Likelihood`.
            y: Observations of shape ``(N,)``; masked entries may be ``NaN``.
            mask: Optional ``(N,)`` boolean mask, ``True`` where observed. A
                masked site contributes $g_n = h_n = 0$, so its naturals are
                $(\lambda_n, \Lambda_n) = (0, 0)$ and the filter skips it.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussMarkovGP` with the fitted sites.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import BernoulliLikelihood
            >>> from pyrox_ssm import MaternSDE, MarkovGPPrior
            >>> from pyrox_ssm import GaussNewtonMarkovInference
            >>> prior = MarkovGPPrior(MaternSDE(1.0, 0.5, order=1), jnp.arange(4.0))
            >>> y = jnp.array([1.0, 0.0, jnp.nan, 1.0])
            >>> mask = jnp.array([True, True, False, True])
            >>> strategy = GaussNewtonMarkovInference()
            >>> cond = strategy.fit(prior, BernoulliLikelihood(), y, mask=mask)
        """
        inner = LaplaceMarkovInference(
            max_iter=self.max_iter,
            tol=self.tol,
            damping=self.damping,
            precision_floor=self.precision_floor,
            adjoint=self.adjoint,
        )
        return inner.fit(prior, likelihood, y, mask=mask, data=data)


# --- Posterior Linearization --------------------------------------------


def _resolve_integrator(
    integrator: AbstractIntegrator | None, deg: int | None
) -> AbstractIntegrator:
    """The strategy's rule, from the ``integrator`` and deprecated ``deg`` fields.

    Args:
        integrator: The rule passed, or ``None``.
        deg: The deprecated Gauss-Hermite order passed, or ``None``.

    Returns:
        ``integrator``; else ``GaussHermiteIntegrator(order=deg)``; else the
        default ``GaussHermiteIntegrator(order=20)``.

    Raises:
        ValueError: If both are passed.
    """
    if deg is None:
        return GaussHermiteIntegrator(order=20) if integrator is None else integrator
    if integrator is not None:
        raise ValueError(
            "Pass integrator or the deprecated deg, not both; got "
            f"integrator={integrator!r} and deg={deg}."
        )
    warnings.warn(
        "deg is deprecated; use "
        f"integrator=gaussx_infer.GaussHermiteIntegrator(order={deg}).",
        DeprecationWarning,
        stacklevel=4,
    )
    return GaussHermiteIntegrator(order=deg)


def _fit(
    strategy: LaplaceMarkovInference
    | PosteriorLinearizationMarkov
    | ExpectationPropagationMarkov,
    prior: MarkovGPPrior,
    likelihood: Likelihood,
    y: Float[Array, " N"],
    mask: Bool[Array, " N"] | None,
    data: Mapping[str, Array] | None,
) -> ConditionedNonGaussMarkovGP:
    """The fit of every strategy: the loops of `pyrox_gauss._site_loop`.

    Args:
        strategy: The strategy, for its settings.
        prior: The `pyrox_ssm.MarkovGPPrior` over the observation times.
        likelihood: Any scalar-latent `pyrox.likelihoods.Likelihood`.
        y: Observations of shape ``(N,)``; masked entries may be ``NaN``.
        mask: Optional ``(N,)`` boolean mask, ``True`` where observed.
        data: Extra arrays with one row per reading, for the likelihood.

    Returns:
        The `ConditionedNonGaussMarkovGP` with the fitted sites.
    """
    # Always the masked likelihood, so that mask=None and an all-True mask
    # compile the same loop and agree bit for bit.
    observed = _observation_mask(mask, prior.times)
    site_lik = as_gaussx_likelihood(likelihood, y, mask=observed, data=data)
    settings = {
        "max_iter": strategy.max_iter,
        "tol": _loop_tolerance(strategy.tol),
        "adjoint": strategy.adjoint,
        "variance": True,
    }
    if isinstance(strategy, LaplaceMarkovInference):
        fit = _fit_newton_sites(
            _MarkovSitePrior(prior),
            site_lik,
            observed,
            damping=strategy.damping,
            max_step=strategy.max_step,
            precision_floor=strategy.precision_floor,
            **settings,
        )
    else:
        fit = _fit_cavity_sites(
            strategy._site_update(),
            _MarkovSitePrior(prior),
            site_lik,
            observed,
            **settings,
        )
    assert fit.variance is not None
    return ConditionedNonGaussMarkovGP(
        prior=prior,
        y=y,
        site_nat1=fit.sites[0],
        site_nat2=fit.sites[1],
        q_mean=fit.mean,
        q_var=fit.variance,
        log_marginal_approx=fit.log_evidence,
        n_iter=fit.n_iter,
        converged=fit.converged,
        mask=None if mask is None else observed,
    )


class PosteriorLinearizationMarkov(eqx.Module):
    r"""Posterior linearization for `MarkovGPPrior` (Markov IPLF).

    Iterates filter + smoother + cavity-averaged statistical
    linearization. At each iteration, with current sites producing
    smoothed marginals ``(m_n, V_n)``, form the cavity
    ``q_{\\setminus n}(f) = N(m_{c,n}, V_{c,n})``, evaluate the *expected*
    per-point gradient and Hessian under the cavity (via the integrator),
    and update the sites with damping. The loop is
    `argminax.solve.site_fixed_point`, so a fit traces under `jax.jit` and
    differentiates through ``adjoint``.

    Attributes:
        max_iter: Iterations. Default ``30``.
        tol: Convergence tolerance on the site naturals, as in
            `LaplaceMarkovInference`: every $\lambda_n$ and $\Lambda_n$ changed
            by less than ``0.1 * tol * (1 + |new value|)``. Default ``1e-6``.
        damping: Step-size in (0, 1]. Default ``0.5``.
        precision_floor: Floor on the diagonal precision. Default ``1e-6``.
        deg: Deprecated. ``deg=k`` warns and means
            ``integrator=gaussx_infer.GaussHermiteIntegrator(order=k)``; passing
            both raises ``ValueError``. Reads as ``None`` once resolved.
        integrator: Rule for the cavity expectations, any
            `gaussx_infer.AbstractIntegrator`. Default
            ``gaussx_infer.GaussHermiteIntegrator(order=20)``.
        adjoint: How gradients pass through the loop. Default
            `markov_implicit_adjoint`; `LaplaceMarkovInference` sets out
            the trade-off against ``optimistix.RecursiveCheckpointAdjoint()``.
    """

    max_iter: int = eqx.field(static=True, default=30)
    tol: float = eqx.field(static=True, default=1e-6)
    damping: float = eqx.field(static=True, default=0.5)
    precision_floor: float = eqx.field(static=True, default=1e-6)
    deg: int | None = eqx.field(static=True, default=None)
    # Last, so positional arguments keep their meaning. None until
    # __post_init__, which tells "not passed" from a passed rule so that deg and
    # integrator together can raise.
    integrator: AbstractIntegrator = eqx.field(default=None)
    adjoint: optx.AbstractAdjoint = _IMPLICIT_ADJOINT

    def __post_init__(self) -> None:
        self.integrator = _resolve_integrator(self.integrator, self.deg)
        self.deg = None

    def _site_update(self) -> _CavityUpdate:
        return _LinearisationUpdate(self.integrator, self.damping, self.precision_floor)

    def fit(
        self,
        prior: MarkovGPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussMarkovGP:
        r"""Fit the sites by posterior linearization.

        Args:
            prior: The `pyrox_ssm.MarkovGPPrior` over the observation times.
            likelihood: Any scalar-latent `pyrox.likelihoods.Likelihood`.
            y: Observations of shape ``(N,)``; masked entries may be ``NaN``.
            mask: Optional ``(N,)`` boolean mask, ``True`` where observed. A
                masked site contributes $g_n = h_n = 0$, so its naturals are
                $(\lambda_n, \Lambda_n) = (0, 0)$ and the filter skips it.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussMarkovGP` with the fitted sites.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import BernoulliLikelihood
            >>> from pyrox_ssm import MaternSDE, MarkovGPPrior
            >>> from pyrox_ssm import PosteriorLinearizationMarkov
            >>> prior = MarkovGPPrior(MaternSDE(1.0, 0.5, order=1), jnp.arange(4.0))
            >>> y = jnp.array([1.0, 0.0, jnp.nan, 1.0])
            >>> mask = jnp.array([True, True, False, True])
            >>> strategy = PosteriorLinearizationMarkov()
            >>> cond = strategy.fit(prior, BernoulliLikelihood(), y, mask=mask)
        """
        return _fit(self, prior, likelihood, y, mask, data)


# --- Expectation Propagation --------------------------------------------


class ExpectationPropagationMarkov(eqx.Module):
    r"""Parallel Expectation Propagation for `MarkovGPPrior`.

    Each iteration: run filter + smoother, form cavities at every site,
    match tilted-distribution moments via Gauss-Hermite (with log-space
    stabilisation), and update sites with damping. The loop is
    `argminax.solve.site_fixed_point`, so a fit traces under `jax.jit` and
    differentiates through ``adjoint``.

    ``log_marginal_approx`` is by default the Laplace-type evidence at the EP
    mean. With ``evidence="ep"`` it is EP's own evidence, from the cavity
    normalisers $\hat Z_n$, as in pyrox-gp's ``ExpectationPropagation``:

    $$
    \log p(y) \approx \log \int p(f) \prod_n \tilde c_n
        e^{b_n f_n - \frac12 \lambda_n f_n^2} df, \qquad
    \tilde c_n = \frac{\hat Z_n}{\int \mathcal N(f; m^c_n, v^c_n)
        e^{b_n f - \frac12 \lambda_n f^2} df}, \qquad
    \hat Z_n = \int \mathcal N(f; m^c_n, v^c_n) p(y_n \mid f) df ,
    $$

    with $b$ and $\lambda$ the site information and precision. For a Gaussian
    likelihood it is the exact evidence. Use it to choose the kernel's
    settings from yes-or-no readings, where the Laplace-type number can be
    many nats off.

    Attributes:
        max_iter: EP iterations. Default ``40``.
        tol: Convergence tolerance on the site naturals, as in
            `LaplaceMarkovInference`: every $\lambda_n$ and $\Lambda_n$ changed
            by less than ``0.1 * tol * (1 + |new value|)``. Default ``1e-5``.
        damping: Damping in (0, 1]. Default ``0.5``.
        precision_floor: Floor on the diagonal precision. Default ``1e-6``.
        deg: Deprecated. ``deg=k`` warns and means
            ``integrator=gaussx_infer.GaussHermiteIntegrator(order=k)``; passing
            both raises ``ValueError``. Reads as ``None`` once resolved.
        integrator: Rule for the tilted moments. Default
            ``gaussx_infer.GaussHermiteIntegrator(order=20)``. EP reads only its
            ``order``, for `gaussx_infer.ep_tilted_moments`, so any other rule
            raises ``TypeError``. The rule is placed twice, on the cavity and on
            the peak of the tilted density (``adaptive=True`` there), so a
            reading much more precise than its cavity is not missed.
        adjoint: How gradients pass through the loop. Default
            `markov_implicit_adjoint`; `LaplaceMarkovInference` sets out
            the trade-off against ``optimistix.RecursiveCheckpointAdjoint()``.
        evidence: What ``log_marginal_approx`` reports: ``"laplace"`` (the
            default), the Laplace-type evidence at the EP mean, or ``"ep"``,
            EP's own evidence.
    """

    max_iter: int = eqx.field(static=True, default=40)
    tol: float = eqx.field(static=True, default=1e-5)
    damping: float = eqx.field(static=True, default=0.5)
    precision_floor: float = eqx.field(static=True, default=1e-6)
    deg: int | None = eqx.field(static=True, default=None)
    # Last and None until __post_init__; see PosteriorLinearizationMarkov.
    integrator: AbstractIntegrator = eqx.field(default=None)
    adjoint: optx.AbstractAdjoint = _IMPLICIT_ADJOINT
    # after the older fields, which keep their positions
    evidence: Literal["laplace", "ep"] = eqx.field(static=True, default="laplace")

    def __post_init__(self) -> None:
        self.integrator = _resolve_integrator(self.integrator, self.deg)
        self.deg = None

    def __check_init__(self) -> None:
        _require_gauss_hermite(self.integrator)
        if self.evidence not in ("laplace", "ep"):
            raise ValueError(
                "ExpectationPropagationMarkov: evidence must be 'laplace' or 'ep', "
                f"got {self.evidence!r}."
            )

    def _site_update(self) -> _CavityUpdate:
        return _PropagationUpdate(
            self.integrator,
            self.damping,
            self.precision_floor,
            own_evidence=self.evidence == "ep",
        )

    def fit(
        self,
        prior: MarkovGPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussMarkovGP:
        r"""Fit the sites by parallel expectation propagation.

        Args:
            prior: The `pyrox_ssm.MarkovGPPrior` over the observation times.
            likelihood: Any scalar-latent `pyrox.likelihoods.Likelihood`.
            y: Observations of shape ``(N,)``; masked entries may be ``NaN``.
            mask: Optional ``(N,)`` boolean mask, ``True`` where observed. A
                masked site contributes $g_n = h_n = 0$, so its naturals are
                $(\lambda_n, \Lambda_n) = (0, 0)$ and the filter skips it.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussMarkovGP` with the fitted sites.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import BernoulliLikelihood
            >>> from pyrox_ssm import MaternSDE, MarkovGPPrior
            >>> from pyrox_ssm import ExpectationPropagationMarkov
            >>> prior = MarkovGPPrior(MaternSDE(1.0, 0.5, order=1), jnp.arange(4.0))
            >>> y = jnp.array([1.0, 0.0, jnp.nan, 1.0])
            >>> mask = jnp.array([True, True, False, True])
            >>> strategy = ExpectationPropagationMarkov()
            >>> cond = strategy.fit(prior, BernoulliLikelihood(), y, mask=mask)
        """
        return _fit(self, prior, likelihood, y, mask, data)


# --- NumPyro factor ------------------------------------------------------


def markov_laplace_factor(
    name: str,
    prior: MarkovGPPrior,
    likelihood: Likelihood,
    y: Float[Array, " N"],
    *,
    strategy: LaplaceMarkovInference
    | GaussNewtonMarkovInference
    | PosteriorLinearizationMarkov
    | ExpectationPropagationMarkov,
    mask: Bool[Array, " N"] | None = None,
    reject_unconverged: bool = False,
) -> None:
    r"""Register a non-Gaussian Markov GP's approximate evidence with NumPyro.

    Fits the sites with ``strategy`` and adds its
    ``log_marginal_approx`` as ``numpyro.factor(name, ...)``, the latent path
    marginalised out. With `LaplaceMarkovInference` (or
    `GaussNewtonMarkovInference`) that is the Laplace evidence

    $$
    \log p(y \mid \theta) \approx \log p(y \mid \hat f)
      + \log p(\hat f \mid \theta)
      - \tfrac{1}{2} \log \det (I + W K_\theta),
    $$

    at the mode $\hat f$ with $W = \operatorname{diag}(\Lambda)$, computed by
    the Kalman smoother in $O(N d^3)$. Inside NUTS over $\theta$ this is the
    INLA recipe on a Markov prior. The fit traces and its gradient is implicit
    at the fixed point (see `LaplaceMarkovInference`), so the factor works under
    NUTS and SVI. With `PosteriorLinearizationMarkov` or
    `ExpectationPropagationMarkov` the factor is that strategy's
    ``log_marginal_approx``; ``evidence="ep"`` makes it EP's own evidence.

    Args:
        name: The factor site name.
        prior: The `MarkovGPPrior` over the observation times.
        likelihood: Any scalar-latent `pyrox.likelihoods.Likelihood`.
        y: Observations of shape ``(N,)``; masked entries may be ``NaN``.
        strategy: The site-based strategy that fits the sites.
        mask: Optional ``(N,)`` boolean mask, ``True`` where observed.
        reject_unconverged: If ``True``, the factor is $-\infty$ when the fit
            did not meet the strategy's ``tol`` within ``max_iter`` iterations,
            so NUTS rejects that $\theta$ rather than move on an evidence (and
            an implicit gradient) taken away from the fixed point. Default
            ``False``: the factor is the evidence at the last iterate.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> from pyrox_gp import BernoulliLikelihood
        >>> import pyrox_ssm as pss
        >>> def model(times, y):
        ...     var = numpyro.sample("variance", dist.LogNormal(0.0, 1.0))
        ...     ell = numpyro.sample("lengthscale", dist.LogNormal(0.0, 1.0))
        ...     prior = pss.MarkovGPPrior(pss.MaternSDE(var, ell, order=1), times)
        ...     pss.markov_laplace_factor(
        ...         "y", prior, BernoulliLikelihood(), y,
        ...         strategy=pss.LaplaceMarkovInference(),
        ...         reject_unconverged=True,
        ...     )
    """
    cond = prior.condition_nongauss(likelihood, y, strategy=strategy, mask=mask)
    value = cond.log_marginal_approx
    if reject_unconverged:
        value = jnp.where(cond.converged, value, -jnp.inf)
    numpyro.factor(name, value)
