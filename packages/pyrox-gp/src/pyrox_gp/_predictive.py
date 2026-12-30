r"""From the marginals of a latent field to the readings themselves.

Every fitted GP gives the mean and variance of $f$ at a new place. A gauge of rain
or a water sample doesn't show $f$ but a reading $y$ that depends on it, and the
average of $e^f$ is not $e^{\text{average of } f}$. `predict_readings` and
`predictive_log_density` average over $f$, and take only the two marginals, so they
serve every conditioned GP of the package.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpyro.distributions as nd
from gaussx_infer import (
    AbstractIntegrator,
    GaussHermiteIntegrator,
)
from jaxtyping import Array, Float, PyTree
from pyrox.likelihoods import (
    AbstractObservation,
    DistLikelihood,
    GaussianLikelihood,
    Likelihood,
    _at_site,
    _site_inputs,
    _site_parameters,
)
from pyrox_gauss._expected_log_density import _per_site_expectation

from pyrox_gp._inference import (
    _check_scalar_latent,
    _log_expected_density,
)
from pyrox_gp._likelihoods import BernoulliLikelihood, _observation_sites


def _noise_var(
    likelihood: GaussianLikelihood, sites: Float[Array, " T"]
) -> Float[Array, " T"]:
    """The noise variance at every place, one value each."""
    shared = {"noise_var": jnp.asarray(likelihood.noise_var, sites.dtype)}
    noise = (_site_parameters(likelihood, sites) or shared)["noise_var"]
    return jnp.broadcast_to(noise, sites.shape)


def _is_probit(likelihood: Likelihood) -> bool:
    return isinstance(likelihood, BernoulliLikelihood) and likelihood.link == "probit"


def _probit_argument(
    mean: Float[Array, " T"], var: Float[Array, " T"]
) -> Float[Array, " T"]:
    r"""$\mu / \sqrt{1 + \sigma^2}$, where $\mathbb{E}[\Phi(f)] = \Phi(\cdot)$."""
    return mean / jnp.sqrt(1.0 + var)


def _moments_at(
    likelihood: AbstractObservation,
) -> Callable[[Float[Array, ""], PyTree], tuple[Float[Array, ""], Float[Array, ""]]]:
    """``(f_t, site) -> (mean, variance)`` of the reading given the field."""

    def moments(f_t, site):
        parameters, _, data = site
        dtype = f_t.dtype
        observation = _at_site(likelihood, parameters)
        # make_dist takes one site's values, any other model a site axis
        if not isinstance(likelihood, DistLikelihood):
            f_t, data = f_t[None], jax.tree.map(lambda leaf: leaf[None], data)
        reading: nd.Distribution = observation.site_distribution(f_t, {}, data)
        return (
            jnp.asarray(reading.mean, dtype).reshape(()),
            jnp.asarray(reading.variance, dtype).reshape(()),
        )

    return moments


def predict_readings(
    likelihood: Likelihood,
    mean: Float[Array, " T"],
    var: Float[Array, " T"],
    *,
    X: Float[Array, "T D"] | None = None,
    data: Mapping[str, Array] | None = None,
    integrator: AbstractIntegrator | None = None,
) -> tuple[Float[Array, " T"], Float[Array, " T"]]:
    r"""Mean and variance of new readings, from the marginals of the field.

    With $q(f_*) = \mathcal{N}(\mu, \sigma^2)$ at a place, and $m(f)$, $s^2(f)$ the
    mean and variance of $p(y \mid f)$,

    $$
    \mathbb{E}[y_*] = \mathbb{E}_q[m(f_*)], \qquad
    \mathbb{V}[y_*] = \mathbb{E}_q[s^2(f_*)] + \mathbb{V}_q[m(f_*)]
    $$

    So the variance holds the scatter of the readings and what we don't know about
    the field. Gaussian noise and the probit are closed forms. Any other likelihood is
    a one-dimensional quadrature at each place.

    Args:
        likelihood: The observation model of the fit. It needs a
            ``site_distribution``: every scalar-latent likelihood of the package has
            one, except `WarpedGaussianLikelihood`, which has
            `warped_predictive_moments`.
        mean: Mean of the field at the ``T`` places, from ``predict``.
        var: Variance of the field there.
        X: The places, for a likelihood that reads ``data["X"]``.
        data: Extra arrays with one row per place, such as the exposure that a new
            count will have.
        integrator: A gaussx rule. ``None`` is Gauss-Hermite with 32 points.

    Returns:
        ``(mean, variance)`` of the readings, each of shape ``(T,)``.

    Raises:
        TypeError: If the likelihood has no ``site_distribution``.
        ValueError: If the likelihood reads several latent functions.

    Examples:
        The mean count under a Poisson with a log link is $e^{\mu + \sigma^2 / 2}$:

        >>> import jax.numpy as jnp
        >>> from pyrox_gp import PoissonLikelihood, predict_readings
        >>> mean, var = jnp.array([0.0, 1.0]), jnp.array([0.5, 0.1])
        >>> rate, _ = predict_readings(PoissonLikelihood(), mean, var)
        >>> bool(jnp.allclose(rate, jnp.exp(mean + var / 2), rtol=1e-5))
        True
    """
    _check_scalar_latent(likelihood)
    mean, var = jnp.asarray(mean), jnp.asarray(var)
    inputs = _site_inputs(likelihood, X, data, mean)
    if isinstance(likelihood, GaussianLikelihood):
        return mean, var + _noise_var(likelihood, mean)
    if _is_probit(likelihood):
        # Φ(z) and Φ(z) Φ(−z)
        z = _probit_argument(mean, var)
        return jsp.special.ndtr(z), jsp.special.ndtr(z) * jsp.special.ndtr(-z)
    if not (
        isinstance(likelihood, AbstractObservation)
        and type(likelihood).site_distribution
        is not AbstractObservation.site_distribution
    ):
        raise TypeError(
            f"{type(likelihood).__name__} has no site_distribution, so the mean of "
            "a reading given the field is unknown. Use a DistLikelihood."
        )
    rule = GaussHermiteIntegrator(order=32) if integrator is None else integrator
    sites = _observation_sites(likelihood, mean, inputs)
    moments = _moments_at(likelihood)

    def spread(f_t, site_and_centre):
        site, centre = site_and_centre
        reading_mean, reading_var = moments(f_t, site)
        return reading_var + (reading_mean - centre) ** 2

    # 𝔼[y] = 𝔼[m(f)],  𝕍[y] = 𝔼[s²(f) + (m(f) − 𝔼[y])²]
    centre = _per_site_expectation(
        rule, lambda f_t, site: moments(f_t, site)[0], mean, var, sites
    )
    return centre, _per_site_expectation(rule, spread, mean, var, (sites, centre))


def predictive_log_density(
    likelihood: Likelihood,
    y: Float[Array, " T"],
    mean: Float[Array, " T"],
    var: Float[Array, " T"],
    *,
    X: Float[Array, "T D"] | None = None,
    data: Mapping[str, Array] | None = None,
    integrator: AbstractIntegrator | None = None,
) -> Float[Array, " T"]:
    r"""Log density of held-out readings, from the marginals of the field.

    $$
    \log p(y_* \mid \mathbf{y}) = \log \mathbb{E}_{q(f_*)}[p(y_* \mid f_*)]
    $$

    The log is outside the average. Inside, it would be the term of the ELBO, which is
    lower. The average over a held-out pass or month compares two noise models, such as
    a Gamma and a log-normal for chlorophyll.

    Gaussian noise and the probit are closed forms. Any other likelihood is a
    quadrature in log space whose points sit where $p(y_* \mid f) \, q(f)$ is large
    (`gaussx_infer.moment_match` with ``adaptive=True``), so it also holds for a
    precise instrument far from the prediction, and in float32. This needs a log
    density with two derivatives in $f$.

    Args:
        likelihood: The observation model of the fit.
        y: The held-out readings, shape ``(T,)``.
        mean: Mean of the field at their places, from ``predict``.
        var: Variance of the field there.
        X: The places, for a likelihood that reads them.
        data: Extra arrays with one row per reading, as in `svgp_elbo`.
        integrator: A gaussx rule with points and positive weights. ``None`` is
            Gauss-Hermite with 32 points. Any other rule keeps its points where the
            field is, not where the reading is.

    Returns:
        The log density of each reading, shape ``(T,)``.

    Raises:
        ValueError: If the likelihood reads several latent functions.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import GaussianLikelihood, predictive_log_density
        >>> likelihood = GaussianLikelihood(noise_var=0.5)
        >>> y = jnp.zeros(1)
        >>> float(predictive_log_density(likelihood, y, y, jnp.array([0.5]))[0])
        -0.918...
    """
    _check_scalar_latent(likelihood)
    y, mean, var = jnp.asarray(y), jnp.asarray(mean), jnp.asarray(var)
    _site_inputs(likelihood, X, data, mean)  # shape check
    if isinstance(likelihood, GaussianLikelihood):
        scale = jnp.sqrt(var + _noise_var(likelihood, mean))
        return jnp.asarray(nd.Normal(mean, scale).log_prob(y))
    if _is_probit(likelihood):
        return jsp.special.log_ndtr((2.0 * y - 1.0) * _probit_argument(mean, var))
    rule = GaussHermiteIntegrator(order=32) if integrator is None else integrator
    return _log_expected_density(likelihood, y, mean, var, rule, X, data)
