r"""One loop for non-Gaussian readings, over any Gaussian prior (private, shared).

Laplace, Gauss-Newton, posterior linearisation (PL) and expectation propagation
(EP) replace the factor of every reading by a Gaussian *site* with information
$b_n$ and precision $\lambda_n$, and repeat two steps:

1. condition the prior on the sites, for the mean (and, in PL and EP, the
   variance) of every latent value;
2. compute new sites from the likelihood at those marginals.

Only step 1 knows the prior. A `_SitePrior` does it: pyrox-gp has one over a
gaussx solver and one over any prior with ``condition`` and ``log_marginal``, and
pyrox-ssm has one over a Kalman smoother. Step 2 and the loops are here, once.

The likelihood comes as a `gaussx_infer.CallableLikelihood`, one log density per
site, so this module needs no import of ``pyrox``.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import Any

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
from argminax.solve import site_fixed_point
from gaussx_infer import (
    AbstractIntegrator,
    CallableLikelihood,
    GaussHermiteIntegrator,
    GaussianState,
    cavity_distribution,
    damped_natural_update,
    ep_tilted_moments,
    moment_match,
    newton_update,
)
from jaxtyping import Array, Bool, Float, Int, PyTree

from pyrox_gauss._expected_log_density import _fill_unobserved


# (information b, precision λ), one value of each per site
_Sites = tuple[Float[Array, " N"], Float[Array, " N"]]


class _SitePrior(eqx.Module):
    """A Gaussian prior that can be conditioned on diagonal Gaussian sites.

    Every array that a gradient should reach must be a leaf of the module.
    """

    @abstractmethod
    def marginals(self) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        """The prior mean and variance of every latent value."""

    @abstractmethod
    def posterior(
        self, sites: _Sites, observed: Bool[Array, " N"] | None, *, variance: bool
    ) -> tuple[Float[Array, " N"], Float[Array, " N"] | None, Any]:
        """The marginals given the sites, and a state that `log_evidence` reads.

        The variance may be ``None`` when ``variance`` is false.
        """

    @abstractmethod
    def log_evidence(
        self,
        sites: _Sites,
        observed: Bool[Array, " N"] | None,
        mean: Float[Array, " N"],
        log_likelihood: Float[Array, ""],
        state: Any,
    ) -> Float[Array, ""]:
        """The evidence of the sites, with ``log_likelihood`` for their data fit."""

    def solved(self, state: Any) -> Bool[Array, ""]:
        """Whether the solve behind a posterior met its tolerance; exact ones do."""
        return jnp.asarray(True)


class _SiteFit(eqx.Module):
    """What a loop returns."""

    sites: _Sites
    mean: Float[Array, " N"]
    variance: Float[Array, " N"] | None
    log_evidence: Float[Array, ""]
    n_iter: Int[Array, ""]
    converged: Bool[Array, ""]
    state: Any


# --- the sites -------------------------------------------------------------


def _mask_sites(
    nat1: Float[Array, " N"],
    nat2: Float[Array, " N"],
    observed: Bool[Array, " N"] | None,
    precision_floor: float,
) -> _Sites:
    r"""Floor the observed site precisions and zero the masked sites.

    An observed site keeps $(b_n, \max(\lambda_n, \epsilon))$; a masked site
    becomes $(0, 0)$, the site of a likelihood term that is not there.
    """
    nat2 = jnp.maximum(nat2, precision_floor)
    if observed is None:
        return nat1, nat2
    zero = jnp.zeros((), dtype=nat2.dtype)
    return jnp.where(observed, nat1, zero), jnp.where(observed, nat2, zero)


def _pseudo_readings(
    sites: _Sites, observed: Bool[Array, " N"] | None
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    r"""The sites as readings: targets $b_n / \lambda_n$, noise $1 / \lambda_n$.

    A masked site holds $\lambda_n = 0$. It gets a unit placeholder, so that no
    ``0 / 0`` is formed; the caller must leave that reading out.
    """
    nat1, nat2 = sites
    if observed is not None:
        nat2 = jnp.where(observed, nat2, jnp.ones((), dtype=nat2.dtype))
    return nat1 / nat2, jnp.reciprocal(nat2)


class _MaskedSiteLogDensity(eqx.Module):
    r"""A site log density that is zero at masked sites, $o_i\,\ell(f_i, d_i)$.

    Each site's data is ``(d_i, o_i)``; a masked site ($o_i$ ``False``)
    returns zero, so its gradient and curvature in $f_i$ are zero too.

    Attributes:
        site_log_density: The unmasked per-site log density.
    """

    site_log_density: Callable[[Float[Array, ""], PyTree], Float[Array, ""]]

    def __call__(self, f_i: Float[Array, ""], site: PyTree) -> Float[Array, ""]:
        data, observed = site
        # oᵢ ℓ(fᵢ, dᵢ)
        value = self.site_log_density(f_i, data)
        return jnp.where(observed, value, jnp.zeros((), dtype=value.dtype))


def _masked_likelihood(
    site_lik: CallableLikelihood, observed: Bool[Array, " N"]
) -> CallableLikelihood:
    """``site_lik`` without the masked sites, whose data may be ``NaN``.

    `_fill_unobserved` gives such a site the data of one that is observed.
    """
    return CallableLikelihood(
        _MaskedSiteLogDensity(site_lik.log_density),
        (_fill_unobserved(site_lik.data, observed), observed),
    )


def _cavity_site_derivatives(
    site_lik: CallableLikelihood,
    mean: Float[Array, " N"],
    var: Float[Array, " N"],
    integrator: AbstractIntegrator,
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    r"""Expected per-site gradient and curvature under independent Gaussians.

    With $\mathcal{E}(\mu) = \sum_i \mathbb{E}[\ell(f_i, d_i)]$ for
    $f_i \sim N(\mu_i, v_i)$, the Bonnet and Price identities give

    $$
    \bar g_i = \mathbb{E}[\partial_f \ell(f_i, d_i)]
             = \partial_{\mu_i} \mathcal{E}, \qquad
    \bar h_i = \mathbb{E}[\partial_f^2 \ell(f_i, d_i)]
             = \partial_{\mu_i}^2 \mathcal{E}.
    $$

    $\mathcal{E}$ is `gaussx_infer.expected_log_likelihood` on the diagonal state.
    A rule whose nodes are $\mu + \sqrt{v}\,\xi_k$ (Gauss-Hermite, unscented,
    a fixed-key Monte Carlo) makes the two identities exact for the rule, not
    only in the limit: differentiating the weighted sum in $\mu$
    differentiates $\ell$ at each node. $\mathcal{E}$ is a sum of one term per
    site, so its Hessian is diagonal and one forward pass of the gradient
    along $\mathbf{1}$ reads it off.

    Args:
        site_lik: The per-site likelihood.
        mean: The site means $\mu$.
        var: The site variances $v$.
        integrator: The rule for each one-dimensional site expectation.

    Returns:
        Tuple ``(g_bar, h_bar)``, one entry per site.
    """

    def expected(site_mean: Float[Array, " N"]) -> Float[Array, ""]:
        # q(f) = 𝒩(μ, diag(v))
        state = GaussianState(site_mean, lx.DiagonalLinearOperator(var))
        # 𝓔(μ) = ∑ᵢ 𝔼[ℓ(fᵢ, dᵢ)]
        return gaussx_infer.expected_log_likelihood(site_lik, state, integrator)

    # ḡ = ∇_μ 𝓔, h̄ = diag ∇²_μ 𝓔 (diagonal: 𝓔 is a sum over sites)
    return jax.jvp(jax.grad(expected), (mean,), (jnp.ones_like(mean),))


def _require_gauss_hermite(integrator: AbstractIntegrator) -> GaussHermiteIntegrator:
    """Reject a rule EP cannot use: tilted moments are Gauss-Hermite only.

    Args:
        integrator: The rule passed to an EP strategy.

    Returns:
        The same rule, narrowed.

    Raises:
        TypeError: If ``integrator`` is not a `gaussx_infer.GaussHermiteIntegrator`.
    """
    if not isinstance(integrator, GaussHermiteIntegrator):
        raise TypeError(
            "Expectation propagation takes its tilted moments from "
            "gaussx_infer.ep_tilted_moments, a Gauss-Hermite rule, so it needs a "
            f"gaussx_infer.GaussHermiteIntegrator; got {type(integrator).__name__}."
        )
    return integrator


# --- one update per strategy -----------------------------------------------


class _CavityUpdate(eqx.Module):
    """New sites from the posterior marginals, through the cavities.

    Attributes:
        integrator: The rule for the expectations under a cavity.
        damping: The step size in (0, 1].
        precision_floor: The smallest site precision.
    """

    integrator: AbstractIntegrator
    damping: float = eqx.field(static=True)
    precision_floor: float = eqx.field(static=True)

    @property
    def needs_variance(self) -> bool:
        """Whether `data_fit` reads the variances."""
        return False

    @abstractmethod
    def target(
        self,
        cavity_mean: Float[Array, " N"],
        cavity_variance: Float[Array, " N"],
        site_lik: CallableLikelihood,
    ) -> _Sites:
        """The undamped new sites."""

    def cavity(
        self, sites: _Sites, mean: Float[Array, " N"], variance: Float[Array, " N"]
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        # q₋ₙ(fₙ) = q(fₙ) / siteₙ(fₙ)
        cavity_mean, cavity_variance = cavity_distribution(
            mean, variance, *sites, precision_floor=self.precision_floor
        )
        assert isinstance(cavity_variance, jax.Array)  # diagonal in, diagonal out
        return cavity_mean, cavity_variance

    def __call__(
        self,
        sites: _Sites,
        mean: Float[Array, " N"],
        variance: Float[Array, " N"],
        site_lik: CallableLikelihood,
        observed: Bool[Array, " N"] | None,
    ) -> _Sites:
        """The damped new sites from the marginals ``(mean, variance)``."""
        new = self.target(*self.cavity(sites, mean, variance), site_lik)
        nat1, nat2 = damped_natural_update(*sites, *new, lr=self.damping)
        assert isinstance(nat2, jax.Array)  # the sites are diagonal arrays
        # a masked site would get (0, 0) up to rounding; this makes it exact
        return _mask_sites(nat1, nat2, observed, self.precision_floor)

    def data_fit(
        self,
        sites: _Sites,
        mean: Float[Array, " N"],
        variance: Float[Array, " N"] | None,
        site_lik: CallableLikelihood,
    ) -> Float[Array, ""]:
        """What the evidence takes for the fit to the readings."""
        # ∑ₙ log p(yₙ ∣ mₙ) at the posterior mean
        return site_lik.log_prob(mean)


class _LinearisationUpdate(_CavityUpdate):
    """Posterior linearisation: a Newton site from averages over the cavity."""

    def target(self, cavity_mean, cavity_variance, site_lik) -> _Sites:
        # ḡₙ = 𝔼_{cav}[∂f log p(yₙ | f)], h̄ₙ = 𝔼_{cav}[∂²f log p(yₙ | f)]
        gradient, curvature = _cavity_site_derivatives(
            site_lik, cavity_mean, cavity_variance, self.integrator
        )
        # λₙ ← max(−h̄ₙ, ε),  bₙ ← ḡₙ + λₙ μ_cav,n
        nat1, nat2 = newton_update(
            cavity_mean, gradient, curvature, precision_floor=self.precision_floor
        )
        assert isinstance(nat2, jax.Array)  # the sites are diagonal arrays
        return nat1, nat2


# The rounding of a tilted moment, in units of eps (sd + |mean|) of its cavity: at most
# 2.7 for logistic, Gaussian, Poisson and Student-t readings in float32.
_MOMENT_ROUNDING = 8.0


class _PropagationUpdate(_CavityUpdate):
    """Expectation propagation: the moments of cavity times likelihood.

    Attributes:
        own_evidence: Whether `data_fit` gives EP's own evidence, or the
            Laplace-type one at the posterior mean.
    """

    own_evidence: bool = eqx.field(static=True, default=False)

    @property
    def needs_variance(self) -> bool:
        return self.own_evidence

    def target(self, cavity_mean, cavity_variance, site_lik) -> _Sites:
        order = _require_gauss_hermite(self.integrator).order

        def tilted(
            m_n: Float[Array, ""], v_n: Float[Array, ""], d_n: PyTree
        ) -> tuple[Float[Array, ""], Float[Array, ""]]:
            def log_density(f: Float[Array, ""]) -> Float[Array, ""]:
                return site_lik.log_density(f, d_n)

            return ep_tilted_moments(log_density, m_n, v_n, order=order, adaptive=True)

        # the moments of q₋ₙ(fₙ) p(yₙ ∣ fₙ), one site at a time
        tilted_mean, tilted_variance = jax.vmap(tilted)(
            cavity_mean, cavity_variance, site_lik.data
        )
        cavity_precision = jnp.reciprocal(cavity_variance)
        # λₙ ← max(1 / σ̂ₙ² − 1 / σ²_cav,n, ε), and the matching information
        nat2 = jnp.reciprocal(tilted_variance) - cavity_precision
        nat2 = jnp.maximum(nat2, self.precision_floor)
        # From the floored precision, so that the site stays centred on the tilted
        # mean. With 1 / σ̂ₙ² here, a floored site keeps information that depends
        # on where the scale has its zero (°C or K).
        nat1 = tilted_mean * (nat2 + cavity_precision) - cavity_mean / cavity_variance
        # Where the reading hardly narrows the cavity, both lines subtract nearly equal
        # numbers of size 1 / σ²_cav, and in float32 only rounding is left of a cavity
        # as narrow as a clamped estimate gives (pyrox#929).
        narrowing = jnp.abs(1.0 - tilted_variance / cavity_variance)
        flat = narrowing < jnp.finfo(narrowing.dtype).eps ** 0.25
        # An outlier under a Student-t, or a large count, can keep the width and move
        # the mean out of reach of a rule on the cavity: those keep the adaptive one.
        flat = flat & ((tilted_mean - cavity_mean) ** 2 < cavity_variance)
        # The other sites get a harmless cavity on the likelihood's mass, so that no
        # NaN of a discarded branch reaches a gradient.
        tiny = jnp.finfo(narrowing.dtype).eps * cavity_variance
        flat_mean = jnp.where(flat, cavity_mean, tilted_mean)
        flat_variance = jnp.where(flat, cavity_variance, tiny)
        gradient, curvature = self._slope_derivatives(
            flat_mean, flat_variance, site_lik
        )
        # The moments of the slopes, μ̂ = m + v g and σ̂² = v + v² h. A likelihood with a
        # jump has no slope there, so they must give the moments above to rounding.
        slope_mean = flat_mean + flat_variance * gradient
        slope_variance = flat_variance * (1.0 + flat_variance * curvature)
        scale = jnp.sqrt(cavity_variance)
        rounding = (
            _MOMENT_ROUNDING
            * jnp.finfo(narrowing.dtype).eps
            * (scale + jnp.abs(cavity_mean))
        )
        flat = (
            flat
            & (jnp.abs(slope_mean - tilted_mean) <= rounding)
            & (jnp.abs(slope_variance - tilted_variance) <= rounding * scale)
        )
        # b = g + λ μ̂, λ = −h / (1 + v h): a Newton site, taken at the tilted mean
        flat_nat1, flat_nat2 = newton_update(
            slope_mean,
            gradient,
            curvature / (1.0 + flat_variance * curvature),
            precision_floor=self.precision_floor,
        )
        assert isinstance(flat_nat2, jax.Array)  # the sites are diagonal arrays
        nat1 = jnp.where(flat, flat_nat1, nat1)
        nat2 = jnp.where(flat, flat_nat2, nat2)
        return nat1, nat2

    def _slope_derivatives(
        self,
        cavity_mean: Float[Array, " N"],
        cavity_variance: Float[Array, " N"],
        site_lik: CallableLikelihood,
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        r"""The derivatives of $\log \hat Z_n$ in the cavity mean, from slopes.

        Stein's lemma gives both from the slope of the log-likelihood at the nodes
        $f = m_c + \sqrt{v_c}\, x$, averaged over the tilted density,

        $$
        g = \mathbb E[\ell'(f)], \qquad
        h = \operatorname{Cov}[\ell'(f), x] / \sqrt{v_c} ,
        $$

        so a narrow cavity costs few digits, and a likelihood with a kink (Laplace
        noise) keeps its curvature, which $\ell''$ at the nodes would miss.
        `gaussx_infer.moment_match` gives $h$ as a difference of precisions, which
        loses the digits. The rule sits on the cavity alone, so it is for a
        likelihood that is nearly flat across it.
        """
        unit = jnp.ones((1,), cavity_mean.dtype)
        # x, w of 𝒩(0, 1)
        points, weights, _ = _require_gauss_hermite(self.integrator).points_and_weights(
            GaussianState(jnp.zeros_like(unit), lx.DiagonalLinearOperator(unit))
        )
        nodes = points[:, 0]

        def derivatives(
            m_n: Float[Array, ""], v_n: Float[Array, ""], d_n: PyTree
        ) -> tuple[Float[Array, ""], Float[Array, ""]]:
            scale = jnp.sqrt(v_n)
            # ℓ(f), ℓ'(f) at f = m + √v x
            value, slope = jax.vmap(
                jax.value_and_grad(lambda f: site_lik.log_density(f, d_n))
            )(m_n + scale * nodes)
            # w exp(ℓ) / ∑ w exp(ℓ)
            tilted = jax.nn.softmax(value)
            tilted = weights * tilted / jnp.sum(weights * tilted)
            gradient = jnp.sum(tilted * slope)
            return gradient, jnp.sum(tilted * (slope - gradient) * nodes) / scale

        return jax.vmap(derivatives)(cavity_mean, cavity_variance, site_lik.data)

    def data_fit(
        self,
        sites: _Sites,
        mean: Float[Array, " N"],
        variance: Float[Array, " N"] | None,
        site_lik: CallableLikelihood,
    ) -> Float[Array, ""]:
        r"""The log of the scaled sites at the posterior mean, summed over sites.

        $$
        \sum_n \log \tilde c_n + b_n m_n - \tfrac12 \lambda_n m_n^2, \qquad
        \log \tilde c_n = \log \hat Z_n - \log \int \mathcal N(f; m^c_n, v^c_n)
            e^{b_n f - \frac12 \lambda_n f^2} df
        $$

        The evidence is exact for factors that are Gaussian in $f$, as the
        scaled sites are, so with this value in place of the log-likelihood it is
        EP's evidence. A masked site adds nothing: its naturals and its log
        density are zero.
        """
        if not self.own_evidence:
            return super().data_fit(sites, mean, variance, site_lik)
        assert variance is not None  # `needs_variance`
        information, precision = sites

        def tilted_log_normaliser(
            m_n: Float[Array, ""], v_n: Float[Array, ""], d_n: PyTree
        ) -> Float[Array, ""]:
            cavity = GaussianState(m_n[None], lx.DiagonalLinearOperator(v_n[None]))
            return moment_match(
                lambda f: site_lik.log_density(f[0], d_n),
                cavity,
                self.integrator,
                adaptive=True,
            ).log_Z

        cavity_mean, cavity_variance = self.cavity(sites, mean, variance)
        # log Ẑₙ = log ∫ 𝒩(f; μ_cav,n, σ²_cav,n) p(yₙ ∣ f) df
        log_tilted = jax.vmap(tilted_log_normaliser)(
            cavity_mean, cavity_variance, site_lik.data
        )
        # log ∫ 𝒩(f; μ_cav,n, σ²_cav,n) exp(bₙ f − ½ λₙ f²) df, r = b − λ μ_cav
        residual = information - precision * cavity_mean
        shrink = 1.0 + precision * cavity_variance
        log_site = (
            0.5 * cavity_variance * residual**2 / shrink
            - 0.5 * jnp.log(shrink)
            + information * cavity_mean
            - 0.5 * precision * cavity_mean**2
        )
        at_mean = information * mean - 0.5 * precision * mean**2
        return jnp.sum(log_tilted - log_site + at_mean)


# --- the loops -------------------------------------------------------------


def _iterate(
    step: Callable[[_Sites, PyTree], _Sites],
    sites: _Sites,
    args: PyTree,
    *,
    max_iter: int,
    tol: float,
    adjoint: optx.AbstractAdjoint | None,
) -> tuple[_Sites, Int[Array, ""], Bool[Array, ""]]:
    """`argminax.solve.site_fixed_point`, with only the real arrays as arguments.

    The rest of ``args`` (a grid's mask, an index table) can set a shape inside
    ``step``, so it must not become a tracer of the loop.
    """
    dynamic, static = eqx.partition(args, eqx.is_inexact_array)
    fit = site_fixed_point(
        lambda s, arrays: step(s, eqx.combine(arrays, static)),
        sites,
        dynamic,
        max_iter=max_iter,
        tol=tol,
        adjoint=adjoint,
    )
    return fit.sites, fit.n_iter, fit.converged


def _fit_cavity_sites(
    update: _CavityUpdate,
    prior: _SitePrior,
    site_lik: CallableLikelihood,
    observed: Bool[Array, " N"] | None,
    *,
    max_iter: int,
    tol: float,
    adjoint: optx.AbstractAdjoint | None,
    variance: bool,
) -> _SiteFit:
    """The fit PL and EP share; they differ only in ``update``.

    The first update forms its cavities from the prior marginals, with every
    site at ``(0, precision_floor)``; every later one, inside the loop, from the
    posterior of the current sites.
    """
    prior_mean, prior_variance = prior.marginals()
    zeros = jnp.zeros_like(prior_variance)
    sites = _mask_sites(zeros, zeros, observed, update.precision_floor)
    first = min(max_iter, 1)
    if first:
        sites = update(sites, prior_mean, prior_variance, site_lik, observed)

    def step(sites: _Sites, args: PyTree) -> _Sites:
        update, prior, site_lik = args
        mean, spread, _ = prior.posterior(sites, observed, variance=True)
        return update(sites, mean, spread, site_lik, observed)

    if max_iter > first:
        sites, n_steps, converged = _iterate(
            step,
            sites,
            (update, prior, site_lik),
            max_iter=max_iter - first,
            tol=tol,
            adjoint=adjoint,
        )
    else:
        # the first update was the whole budget, and no stopping test ran
        n_steps, converged = jnp.asarray(0), jnp.asarray(False)

    mean, spread, state = prior.posterior(
        sites, observed, variance=variance or update.needs_variance
    )
    data_fit = update.data_fit(sites, mean, spread, site_lik)
    return _SiteFit(
        sites=sites,
        mean=mean,
        variance=spread,
        log_evidence=prior.log_evidence(sites, observed, mean, data_fit, state),
        n_iter=n_steps + first,
        converged=converged,
        state=state,
    )


def _step_cap(
    max_step: float,
    prior_sd: Float[Array, " N"],
    mean: Float[Array, " N"],
    newton_mean: Float[Array, " N"],
) -> Float[Array, ""]:
    r"""The step cap $\min(1, \delta / \max_n |f^N_n - \hat f_n| / \sigma_n)$.

    A step size only, so it is ``stop_gradient``-ed: at the fixed point the
    step is zero whatever its size, and the gradient does not depend on it.
    """
    # A place with σ_n = 0 has a known latent, which no step moves (0 / 0
    # otherwise); it is left out of the cap.
    known = prior_sd <= 0.0
    safe_sd = jnp.where(known, jnp.ones((), dtype=prior_sd.dtype), prior_sd)
    jump = jnp.max(jnp.where(known, 0.0, jnp.abs(newton_mean - mean) / safe_sd))
    tiny = jnp.finfo(jump.dtype).tiny
    cap = jnp.minimum(1.0, max_step / jnp.maximum(jump, tiny))
    return jax.lax.stop_gradient(cap)


def _fit_newton_sites(
    prior: _SitePrior,
    site_lik: CallableLikelihood,
    observed: Bool[Array, " N"] | None,
    *,
    damping: float,
    max_step: float | None,
    precision_floor: float,
    max_iter: int,
    tol: float,
    adjoint: optx.AbstractAdjoint | None,
    variance: bool,
) -> _SiteFit:
    r"""Newton to the mode of the posterior: Laplace, and Gauss-Newton.

    With $f^N$ the posterior mean under the full Newton sites and $\sigma_n$ the
    prior's standard deviation, a step has size

    $$
    \alpha = \alpha_d \min(1,\, \delta / \max_n |f^N_n - \hat f_n| / \sigma_n),
    $$

    with $\alpha_d$ = ``damping`` and $\delta$ = ``max_step``; ``None`` takes no
    cap and saves one conditioning per iteration.
    """

    def newton_sites(mean: Float[Array, " N"], site_lik: CallableLikelihood) -> _Sites:
        gradient, curvature = site_lik.site_derivatives(mean)
        nat1, nat2 = newton_update(
            mean, gradient, curvature, precision_floor=precision_floor
        )
        assert isinstance(nat2, jax.Array)  # the sites are diagonal arrays
        return _mask_sites(nat1, nat2, observed, precision_floor)

    prior_mean, prior_variance = prior.marginals()
    prior_sd = None if max_step is None else jnp.sqrt(prior_variance)

    def step(sites: _Sites, args: PyTree) -> _Sites:
        prior, site_lik, prior_sd = args
        mean, _, _ = prior.posterior(sites, observed, variance=False)
        new = newton_sites(mean, site_lik)
        step_size: Any = damping
        if max_step is not None:
            newton_mean, _, _ = prior.posterior(new, observed, variance=False)
            step_size = damping * _step_cap(max_step, prior_sd, mean, newton_mean)
        nat1, nat2 = damped_natural_update(*sites, *new, lr=step_size)
        assert isinstance(nat2, jax.Array)  # the sites are diagonal arrays
        return _mask_sites(nat1, nat2, observed, precision_floor)

    sites = _mask_sites(
        prior_mean * precision_floor,
        jnp.zeros_like(prior_mean),
        observed,
        precision_floor,
    )
    sites, n_iter, converged = _iterate(
        step,
        sites,
        (prior, site_lik, prior_sd),
        max_iter=max_iter,
        tol=tol,
        adjoint=adjoint,
    )
    # the final sites: the undamped Newton sites at the last mean
    mean, _, _ = prior.posterior(sites, observed, variance=False)
    sites = newton_sites(mean, site_lik)
    mean, marginal_variance, state = prior.posterior(sites, observed, variance=variance)
    # ∑ₙ log p(yₙ ∣ mₙ) at the posterior mean
    data_fit = site_lik.log_prob(mean)
    return _SiteFit(
        sites=sites,
        mean=mean,
        variance=marginal_variance,
        log_evidence=prior.log_evidence(sites, observed, mean, data_fit, state),
        n_iter=n_iter,
        # a solve that stops early repeats the same wrong step, which the change of
        # the sites cannot see
        converged=converged & prior.solved(state),
        state=state,
    )
