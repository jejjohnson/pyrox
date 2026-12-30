r"""The numbers of the observation models $p(y \mid f)$ (private, shared).

pyrox-gp and pyrox-lgm each have a public class per observation model, with
their own way to hold hyperparameters. What the class computes is here, once: a
`_*_sites` function builds the gaussx likelihood of the readings, which gives
the log density and its derivatives, and a `_*_readings` function builds the
NumPyro distribution of a new reading given the latent value.

The functions take plain arrays, so this package needs no import of ``pyrox``.
Every count distribution has a ``cdf``, which only NumPyro's Poisson has itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import gaussx_infer
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpyro.distributions as dist
from jax.scipy.special import betainc
from jaxtyping import Array, Float


BernoulliLink = Literal["logit", "probit"]


# --- Gaussian --------------------------------------------------------------


def _gaussian_site_log_density(
    f_i: Float[Array, ""], site: Mapping[str, Float[Array, ""]]
) -> Float[Array, ""]:
    r"""$\log N(y_i; f_i, \sigma_i^2)$ at one site."""
    scale = jnp.sqrt(site["noise_var"])
    return jnp.asarray(dist.Normal(f_i, scale).log_prob(site["y"]))


def _gaussian_sites(
    y: Float[Array, " N"], noise_var: float | Float[Array, ""] | Float[Array, " N"]
) -> gaussx_infer.GaussianLikelihood | gaussx_infer.CallableLikelihood:
    r"""Readings $y_n \sim \mathcal{N}(f_n, \sigma_n^2)$.

    `gaussx_infer.GaussianLikelihood` takes one noise value, so one per reading
    gives a `gaussx_infer.CallableLikelihood` over the same density.
    """
    if jnp.ndim(noise_var) > 0:
        noise = jnp.broadcast_to(jnp.asarray(noise_var), jnp.shape(y))
        return gaussx_infer.CallableLikelihood(
            _gaussian_site_log_density, {"y": y, "noise_var": noise}
        )
    return gaussx_infer.GaussianLikelihood(y, noise_var)  # ty: ignore[invalid-argument-type]


# --- Bernoulli and binomial ------------------------------------------------


def _probit_site_log_density(
    f_i: Float[Array, ""], site: Mapping[str, Float[Array, ""]]
) -> Float[Array, ""]:
    r"""$\log \Phi(s_i f_i)$ with $s_i = 2 y_i - 1$ at one site."""
    return jsp.special.log_ndtr((2.0 * site["y"] - 1.0) * f_i)


def _bernoulli_sites(
    y: Float[Array, " N"], link: BernoulliLink = "logit"
) -> gaussx_infer.BernoulliLikelihood | gaussx_infer.CallableLikelihood:
    """Yes-or-no readings; gaussx has no class for the probit link."""
    if link == "probit":
        return gaussx_infer.CallableLikelihood(_probit_site_log_density, {"y": y})
    return gaussx_infer.BernoulliLikelihood(y)


def _bernoulli_readings(
    f: Float[Array, "N ..."], link: BernoulliLink = "logit"
) -> dist.Distribution:
    """A new yes-or-no reading."""
    if link == "probit":
        # logit Φ(f) = log Φ(f) − log Φ(−f), right in both tails
        f = jsp.special.log_ndtr(f) - jsp.special.log_ndtr(-f)
    return _Bernoulli(f)


def _binomial_sites(
    y: Float[Array, " N"], n_trials: float | Float[Array, ""] | Float[Array, " N"]
) -> gaussx_infer.BinomialLikelihood:
    """Successes out of ``n_trials``, with a logit link."""
    return gaussx_infer.BinomialLikelihood(y, jnp.asarray(n_trials))


def _binomial_readings(
    f: Float[Array, "N ..."], n_trials: float | Float[Array, ""] | Float[Array, " N"]
) -> dist.Distribution:
    """A new number of successes out of ``n_trials``."""
    return _Binomial(_per_site(n_trials, f), f)


# --- Poisson and negative binomial -----------------------------------------


def _poisson_sites(y: Float[Array, " N"]) -> gaussx_infer.PoissonLikelihood:
    """Counts with a log link."""
    return gaussx_infer.PoissonLikelihood(y)


def _poisson_readings(f: Float[Array, "N ..."]) -> dist.Distribution:
    """A new count with rate ``exp(f)``."""
    return dist.Poisson(jnp.exp(f))


def _negative_binomial_sites(
    y: Float[Array, " N"], size: float | Float[Array, ""] | Float[Array, " N"]
) -> gaussx_infer.NegativeBinomialLikelihood:
    r"""Counts with mean $e^f$ and variance $e^f + e^{2f} / r$, where ``size`` = $r$."""
    return gaussx_infer.NegativeBinomialLikelihood(y, size)


def _negative_binomial_readings(
    f: Float[Array, "N ..."], size: float | Float[Array, ""] | Float[Array, " N"]
) -> dist.Distribution:
    """A new count with mean ``exp(f)`` and the extra spread of ``size``."""
    return _NegativeBinomial(f, _per_site(size, f))


# --- Student-t -------------------------------------------------------------


def _student_t_sites(
    y: Float[Array, " N"],
    df: float | Float[Array, ""] | Float[Array, " N"],
    scale: float | Float[Array, ""] | Float[Array, " N"],
) -> gaussx_infer.StudentTLikelihood:
    """Readings with heavy-tailed noise."""
    return gaussx_infer.StudentTLikelihood(y, df, scale)  # ty: ignore[invalid-argument-type]


# --- Count distributions with a closed-form CDF ----------------------------
#
# P(Y <= k) through regularised incomplete gamma and beta functions.


def _per_site(
    values: float | Float[Array, ""] | Float[Array, " N"], f: Float[Array, "N ..."]
) -> Array:
    """``values``, a scalar or ``(N,)``, broadcastable against ``f`` ``(N, ...)``."""
    # the dtype of f, or the default float where f holds integers
    v = jnp.asarray(values, dtype=jnp.result_type(f, float))
    if v.ndim == 0:
        return v
    return v.reshape(v.shape + (1,) * (f.ndim - v.ndim))


class _Bernoulli(dist.BernoulliLogits):
    def cdf(self, value):
        no = jax.nn.sigmoid(-jnp.asarray(self.logits))  # P(Y = 0)
        return jnp.where(value < 0, 0.0, jnp.where(value < 1, no, 1.0))


class _Binomial(dist.BinomialLogits):
    def __init__(self, total_count, logits):
        super().__init__(logits, total_count=total_count)

    def sample(self, key, sample_shape=()):
        # NumPyro's sampler loops over the trials, so their number is an integer
        count = jnp.round(self.total_count).astype(int)
        return dist.BinomialLogits(self.logits, count).sample(key, sample_shape)

    def cdf(self, value):
        k = jnp.floor(value)
        n = self.total_count
        p = jax.nn.sigmoid(self.logits)
        inside = betainc(jnp.maximum(n - k, 1e-12), k + 1.0, 1.0 - p)
        return jnp.where(k >= n, 1.0, jnp.where(k < 0, 0.0, inside))


class _NegativeBinomial(dist.NegativeBinomialLogits):
    """NB2 with mean ``exp(f)`` and ``size``, parameterised by ``f``.

    ``logits = f - log(size)`` keeps ``log_prob`` finite where ``exp(f)``
    underflows (NegativeBinomial2 returns NaN at a zero mean).
    """

    def __init__(self, f, size):
        super().__init__(size, f - jnp.log(size))

    def cdf(self, value):
        k = jnp.floor(value)
        r = self.total_count
        p = jax.nn.sigmoid(-self.logits)  # r / (r + mean)
        return jnp.where(k < 0, 0.0, betainc(r, k + 1.0, p))
