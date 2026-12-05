"""Observation models of an LGM (P8).

Each wraps a gaussx likelihood and declares its own hyperparameters, which
join $\\theta$ under the names ``f"{name}.{k}"`` (``"lik.prec"`` for the
Gaussian noise precision). Exposures and offsets go in ``data["offset"]``
(the log exposure for a Poisson model), trial counts in
``data["n_trials"]``. Their base, `AbstractObservation`, lives in the pyrox
core (`pyrox.likelihoods`) and is re-exported here.
"""

from __future__ import annotations

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.scipy.special import betainc, gammaincc
from jaxtyping import Array, ArrayLike
from numpyro.distributions.transforms import Transform
from pyrox.likelihoods import AbstractObservation

from pyrox_lgm._components._base import default_transform
from pyrox_lgm._priors import PCPrecision


class Gaussian(AbstractObservation):
    """``y ~ N(eta, 1/prec)``; ``prec`` under ``PCPrecision(1, 0.01)``."""

    name: str = eqx.field(static=True, default="lik")
    prec_prior: dist.Distribution = eqx.field(
        default_factory=lambda: PCPrecision(1.0, 0.01)
    )

    def theta_spec(self) -> dict[str, tuple[dist.Distribution, Transform]]:
        return {"prec": (self.prec_prior, default_transform(self.prec_prior))}

    def build(self, y, theta, data):
        return gaussx_infer.GaussianLikelihood(y, 1.0 / theta["prec"])

    def site_distribution(self, eta, theta, data):
        return dist.Normal(eta, jax.lax.rsqrt(theta["prec"]))


class Poisson(AbstractObservation):
    """``y ~ Poisson(exp(eta))``; put the log exposure in ``data["offset"]``."""

    name: str = eqx.field(static=True, default="lik")

    def build(self, y, theta, data):
        return gaussx_infer.PoissonLikelihood(y)

    def site_distribution(self, eta, theta, data):
        return _Poisson(jnp.exp(eta))


class Bernoulli(AbstractObservation):
    """``y ~ Bernoulli(sigmoid(eta))``, ``y`` in ``{0, 1}``."""

    name: str = eqx.field(static=True, default="lik")

    def build(self, y, theta, data):
        return gaussx_infer.BernoulliLikelihood(y)

    def site_distribution(self, eta, theta, data):
        return _Binomial(jnp.ones_like(eta), eta)


class Binomial(AbstractObservation):
    """``y ~ Binomial(n, sigmoid(eta))`` with ``n = data["n_trials"]``."""

    name: str = eqx.field(static=True, default="lik")

    def build(self, y, theta, data):
        return gaussx_infer.BinomialLikelihood(y, jnp.asarray(data["n_trials"]))

    def site_distribution(self, eta, theta, data):
        return _Binomial(_per_site(data["n_trials"], eta), eta)


class NegativeBinomial(AbstractObservation):
    """``y ~ NegBin(mean exp(eta), size)``; ``size`` under ``Gamma(1, 0.1)``."""

    name: str = eqx.field(static=True, default="lik")
    size_prior: dist.Distribution = eqx.field(
        default_factory=lambda: dist.Gamma(1.0, 0.1)
    )

    def theta_spec(self) -> dict[str, tuple[dist.Distribution, Transform]]:
        return {"size": (self.size_prior, default_transform(self.size_prior))}

    def build(self, y, theta, data):
        return gaussx_infer.NegativeBinomialLikelihood(y, theta["size"])

    def site_distribution(self, eta, theta, data):
        return _NegativeBinomial(eta, theta["size"])


def _per_site(values: ArrayLike, eta: Array) -> Array:
    """Per-site ``values`` ``(n,)`` broadcastable against ``eta`` ``(n, ...)``."""
    v = jnp.asarray(values, dtype=eta.dtype)
    return v.reshape(v.shape + (1,) * (eta.ndim - v.ndim))


# Count distributions with a closed-form CDF (NumPyro's do not all define
# ``cdf``): P(Y <= k) through regularised incomplete gamma / beta functions.


class _Poisson(dist.Poisson):
    def cdf(self, value):
        return gammaincc(jnp.floor(value) + 1.0, self.rate)


class _Binomial(dist.BinomialLogits):
    def __init__(self, total_count, logits):
        super().__init__(logits, total_count=total_count)

    def cdf(self, value):
        k = jnp.floor(value)
        n = self.total_count
        p = jax.nn.sigmoid(self.logits)
        inside = betainc(jnp.maximum(n - k, 1e-12), k + 1.0, 1.0 - p)
        return jnp.where(k >= n, 1.0, jnp.where(k < 0, 0.0, inside))


class _NegativeBinomial(dist.NegativeBinomialLogits):
    """NB2 with mean ``exp(eta)`` and ``size``, parameterised by ``eta``.

    ``logits = eta - log(size)`` keeps ``log_prob`` finite where ``exp(eta)``
    underflows (NegativeBinomial2 returns NaN at a zero mean).
    """

    def __init__(self, eta, size):
        super().__init__(size, eta - jnp.log(size))

    def cdf(self, value):
        k = jnp.floor(value)
        r = self.total_count
        p = jax.nn.sigmoid(-self.logits)  # r / (r + mean)
        return jnp.where(k < 0, 0.0, betainc(r, k + 1.0, p))
