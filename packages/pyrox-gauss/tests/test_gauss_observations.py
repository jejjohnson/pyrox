"""The shared numbers of the observation models, against scipy and NumPyro."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
import pytest
import scipy.stats as st
from pyrox_gauss import _observations as obs


F = jnp.array([-1.2, 0.0, 0.7])
Y = jnp.array([0.0, 2.0, 3.0])
MEAN = np.exp(np.asarray(F))
P = 1.0 / (1.0 + np.exp(-np.asarray(F)))
TRIALS = jnp.array([3.0, 4.0, 5.0])
SIZE = 1.5

CASES = {
    "poisson": (obs._poisson_sites(Y), obs._poisson_readings(F), st.poisson(MEAN)),
    "binomial": (
        obs._binomial_sites(Y, TRIALS),
        obs._binomial_readings(F, TRIALS),
        st.binom(np.asarray(TRIALS), P),
    ),
    "negative_binomial": (
        obs._negative_binomial_sites(Y, SIZE),
        obs._negative_binomial_readings(F, SIZE),
        st.nbinom(SIZE, SIZE / (SIZE + MEAN)),
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_counts_match_scipy(name):
    sites, readings, reference = CASES[name]
    expected = reference.logpmf(np.asarray(Y))
    # round-off of float64, except the CDFs, whose special functions keep less
    assert np.allclose(sites.log_prob(F), expected.sum(), rtol=1e-10)
    assert np.allclose(readings.log_prob(Y), expected, rtol=1e-10)
    assert np.allclose(readings.cdf(Y), reference.cdf(np.asarray(Y)), rtol=1e-8)


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_bernoulli_sites_and_readings_agree(link):
    y = jnp.array([0.0, 1.0, 1.0])
    total = obs._bernoulli_readings(F, link).log_prob(y).sum()
    assert jnp.allclose(obs._bernoulli_sites(y, link).log_prob(F), total, rtol=1e-10)


def test_bernoulli_readings_have_a_cdf_and_an_entropy():
    readings = obs._bernoulli_readings(F)
    reference = st.bernoulli(P)
    for value in (-1.0, 0.0, 1.0):
        assert np.allclose(readings.cdf(value), reference.cdf(value), rtol=1e-10)
    assert np.allclose(readings.entropy(), reference.entropy(), rtol=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_new_readings_can_be_drawn(dtype):
    f = F.astype(dtype)
    draws = {
        "bernoulli": (obs._bernoulli_readings(f), P),
        "probit": (obs._bernoulli_readings(f, "probit"), st.norm.cdf(np.asarray(F))),
        "binomial": (obs._binomial_readings(f, TRIALS), np.asarray(TRIALS) * P),
        "poisson": (obs._poisson_readings(f), MEAN),
        "negative_binomial": (obs._negative_binomial_readings(f, SIZE), MEAN),
    }
    for readings, mean in draws.values():
        sample = readings.sample(jr.key(0), (4000,))
        # five standard errors of the mean of 4000 draws
        error = 5.0 * np.sqrt(np.asarray(readings.variance) / 4000)
        assert np.all(np.abs(sample.mean(0) - mean) < error)


def test_an_integer_latent_does_not_truncate_the_size():
    zeros = jnp.zeros(3, int)
    got = obs._negative_binomial_readings(zeros, 0.5).log_prob(Y)
    assert np.allclose(got, st.nbinom(0.5, 0.5 / 1.5).logpmf(np.asarray(Y)))


def test_gaussian_noise_is_shared_or_per_reading():
    noise = jnp.array([0.1, 0.4, 0.9])
    for value in (0.4, jnp.array([0.4]), noise):
        expected = dist.Normal(F, jnp.sqrt(value)).log_prob(Y).sum()
        assert jnp.allclose(obs._gaussian_sites(Y, value).log_prob(F), expected)


def test_float32_stays_float32():
    f, y = F.astype(jnp.float32), Y.astype(jnp.float32)
    trials = TRIALS.astype(jnp.float32)
    for sites, readings in [
        (obs._poisson_sites(y), obs._poisson_readings(f)),
        (obs._binomial_sites(y, trials), obs._binomial_readings(f, trials)),
        (
            obs._negative_binomial_sites(y, SIZE),
            obs._negative_binomial_readings(f, SIZE),
        ),
    ]:
        assert sites.log_prob(f).dtype == jnp.float32
        assert readings.cdf(y).dtype == jnp.float32
