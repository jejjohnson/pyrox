"""Observation models of an LGM (P8).

Each wraps a gaussx likelihood, built in pyrox-gauss for this package and
pyrox-gp alike, and declares its own hyperparameters, which
join $\\theta$ under the names ``f"{name}.{k}"`` (``"lik.prec"`` for the
Gaussian noise precision). Exposures and offsets go in ``data["offset"]``
(the log exposure for a Poisson model), trial counts in
``data["n_trials"]``. Their base, `AbstractObservation`, lives in the pyrox
core (`pyrox.likelihoods`) and is re-exported here.
"""

from __future__ import annotations

import equinox as eqx
import jax
import numpyro.distributions as dist
from numpyro.distributions.transforms import Transform
from pyrox.likelihoods import AbstractObservation
from pyrox_gauss._observations import (
    _bernoulli_readings,
    _bernoulli_sites,
    _binomial_readings,
    _binomial_sites,
    _gaussian_sites,
    _negative_binomial_readings,
    _negative_binomial_sites,
    _poisson_readings,
    _poisson_sites,
)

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
        return _gaussian_sites(y, 1.0 / theta["prec"])

    def site_distribution(self, eta, theta, data):
        return dist.Normal(eta, jax.lax.rsqrt(theta["prec"]))


class Poisson(AbstractObservation):
    """``y ~ Poisson(exp(eta))``; put the log exposure in ``data["offset"]``."""

    name: str = eqx.field(static=True, default="lik")

    def build(self, y, theta, data):
        return _poisson_sites(y)

    def site_distribution(self, eta, theta, data):
        return _poisson_readings(eta)


class Bernoulli(AbstractObservation):
    """``y ~ Bernoulli(sigmoid(eta))``, ``y`` in ``{0, 1}``."""

    name: str = eqx.field(static=True, default="lik")

    def build(self, y, theta, data):
        return _bernoulli_sites(y)

    def site_distribution(self, eta, theta, data):
        return _bernoulli_readings(eta)


class Binomial(AbstractObservation):
    """``y ~ Binomial(n, sigmoid(eta))`` with ``n = data["n_trials"]``."""

    name: str = eqx.field(static=True, default="lik")

    def build(self, y, theta, data):
        return _binomial_sites(y, data["n_trials"])

    def site_distribution(self, eta, theta, data):
        return _binomial_readings(eta, data["n_trials"])


class NegativeBinomial(AbstractObservation):
    """``y ~ NegBin(mean exp(eta), size)``; ``size`` under ``Gamma(1, 0.1)``."""

    name: str = eqx.field(static=True, default="lik")
    size_prior: dist.Distribution = eqx.field(
        default_factory=lambda: dist.Gamma(1.0, 0.1)
    )

    def theta_spec(self) -> dict[str, tuple[dist.Distribution, Transform]]:
        return {"size": (self.size_prior, default_transform(self.size_prior))}

    def build(self, y, theta, data):
        return _negative_binomial_sites(y, theta["size"])

    def site_distribution(self, eta, theta, data):
        return _negative_binomial_readings(eta, theta["size"])
