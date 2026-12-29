"""Maps over space and time against the dense Gaussian of the same model."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from pyrox_ssm import (
    IntegratedWienerSDE,
    MaternSDE,
    PlaceFeatures,
    SpaceTimeMarkovGPPrior,
    space_time_markov_gp_factor,
)
from ssm_reference import assert_moments, matern_kernel


TIMES = jnp.array([0.0, 0.7, 1.0, 2.4])
SITES = jr.uniform(jr.key(0), (4, 5, 2), maxval=2.0)  # 5 readings per time
MASK = jnp.array([[1, 1, 1, 1, 1], [1, 0, 1, 0, 0], [0] * 5, [1, 1, 1, 1, 0]], bool)
SEEN = np.flatnonzero(MASK)
Y = jnp.sin(SITES.sum(-1)) + 0.3 * jr.normal(jr.key(1), (4, 5))
NOISE = jnp.asarray(0.1)
T_STAR = jnp.array([1.5, -0.3, 1.0])
MAP = jnp.array([[0.2, 0.3], [1.1, 1.9]])


def _space(a, b, ell=1.0):
    d2 = jnp.sum((a[:, None] - b[None]) ** 2, axis=-1)
    return 1.7 * jnp.exp(-0.5 * d2 / ell**2)


def _time(a, b):
    return matern_kernel(a[:, None], b[:, None], 0.8, 1.5, nu=1.5)


def _sines(s):
    """Two sines per axis on the box [-1, 3]²: features that are no places."""
    angle = (s[..., None, :] + 1.0) * (jnp.pi / 4 * jnp.arange(1, 3)[:, None])
    return jnp.prod(jnp.sin(angle), axis=-1)


FEATURES = {
    # Fewer places than readings per time, more places, and sines
    "3 places": PlaceFeatures(_space, SITES[0, :3], jitter=1e-12),
    "7 places": PlaceFeatures(_space, SITES[0:2].reshape(-1, 2)[:7], jitter=1e-12),
    "sines": _sines,
}


def _prior(features, memory=1.5, **kwargs):
    kernel = MaternSDE(0.8, memory, order=1)
    return SpaceTimeMarkovGPPrior(
        kernel, TIMES, SITES, features, 1.7, mask=MASK, **kwargs
    )


def _dense(features, t_star, sites):
    """The bound, and the moments of φᵀw and the lost variance at test points."""
    t, s = jnp.repeat(TIMES, 5)[SEEN], SITES.reshape(-1, 2)[SEEN]
    phi, phi_star = features(s), features(sites)
    y = Y.ravel()[SEEN]
    cov = phi @ phi.T * _time(t, t) + NOISE * jnp.eye(len(SEEN))
    lost = (1.7 - jnp.sum(phi**2, -1)) * 0.8
    evidence = dist.MultivariateNormal(jnp.zeros(len(SEEN)), cov).log_prob(y)
    cross = phi_star @ phi.T * _time(t_star, t)
    gain = jnp.linalg.solve(cov, cross.T).T
    star = phi_star @ phi_star.T * _time(t_star, t_star) - gain @ cross.T
    lost_star = (1.7 - jnp.sum(phi_star**2, -1)) * 0.8
    return evidence - 0.5 * lost.sum() / NOISE, gain @ y, star, lost_star


def _test_points():
    """Every location of the map at every test time, as pairs."""
    return jnp.repeat(T_STAR, len(MAP)), jnp.tile(MAP, (len(T_STAR), 1))


@pytest.mark.parametrize("name", FEATURES)
def test_bound_and_map_are_those_of_the_dense_gaussian(name):
    features = FEATURES[name]
    prior = _prior(features)
    y = jnp.where(MASK, Y, jnp.nan)
    bound, mean, cov, lost = _dense(features, *_test_points())
    got = eqx.filter_jit(prior.log_marginal_bound)(y, NOISE)
    assert jnp.allclose(got, bound, atol=1e-8)
    predict = eqx.filter_jit(prior.condition(y, NOISE).predict)
    got_mean, got_var = predict(T_STAR, MAP)
    assert jnp.allclose(got_mean.ravel(), mean, atol=1e-8)
    assert jnp.allclose(got_var.ravel(), jnp.diag(cov) + lost, atol=1e-8)


def test_a_place_at_every_reading_is_the_exact_gp_and_fewer_are_a_bound():
    everywhere = PlaceFeatures(_space, SITES.reshape(-1, 2)[SEEN], jitter=1e-12)
    t, s = jnp.repeat(TIMES, 5)[SEEN], SITES.reshape(-1, 2)[SEEN]
    cov = _space(s, s) * _time(t, t) + NOISE * jnp.eye(len(SEEN))
    exact = dist.MultivariateNormal(jnp.zeros(len(SEEN)), cov).log_prob(Y.ravel()[SEEN])
    bounds = [
        _prior(f).log_marginal_bound(Y, NOISE)
        for f in (FEATURES["3 places"], FEATURES["7 places"], everywhere)
    ]
    assert bounds[0] < bounds[1] < exact
    assert jnp.allclose(bounds[2], exact, atol=1e-6)


def test_far_from_every_place_the_variance_is_that_of_the_prior():
    cond = _prior(FEATURES["3 places"]).condition(Y, NOISE)
    mean, var = cond.predict(jnp.array([1.0]), jnp.array([[50.0, 50.0]]))
    assert jnp.allclose(mean, 0.0)
    assert jnp.allclose(var, 1.7 * 0.8)
    _, noisy = cond.predict(
        jnp.array([1.0]), jnp.array([[50.0, 50.0]]), include_noise=True
    )
    assert jnp.allclose(noisy, 1.7 * 0.8 + NOISE)


def test_draws_have_the_joint_law_over_space_and_time():
    _, mean, cov, _ = _dense(FEATURES["3 places"], *_test_points())
    cond = _prior(FEATURES["3 places"]).condition(Y, NOISE)
    each = jnp.broadcast_to(MAP, (3, 2, 2))  # the same locations, one set per time
    draws = eqx.filter_jit(cond.sample)(jr.key(2), 20_000, T_STAR, each)
    assert_moments(draws.reshape(20_000, -1), mean, cov)


def test_the_gradient_matches_finite_differences_with_nan_placeholders():
    y = jnp.where(MASK, Y, jnp.nan)
    sites = jnp.where(MASK[..., None], SITES, jnp.nan)

    @jax.jit
    @jax.value_and_grad
    def bound(x):
        def space(a, b):
            return _space(a, b, jnp.exp(x[0]))

        features = PlaceFeatures(space, SITES[0, :3])
        prior = eqx.tree_at(
            lambda p: p.locations, _prior(features, jnp.exp(x[1])), sites
        )
        return prior.log_marginal_bound(y, jnp.exp(x[2]))

    x, h = jnp.array([0.1, 0.4, -2.0]), 1e-5
    steps = h * jnp.eye(3)
    slope = jnp.array([(bound(x + s)[0] - bound(x - s)[0]) / (2 * h) for s in steps])
    assert jnp.allclose(bound(x)[1], slope, rtol=1e-6, atol=1e-6)


def test_many_readings_with_little_noise_keep_their_digits_in_float32():
    """50 readings per time on part of a line, and places all along it."""
    x = jr.uniform(jr.key(3), (5, 50, 1), maxval=0.3)
    places = jnp.linspace(0.0, 1.0, 8)[:, None]

    @eqx.filter_jit
    def fit(x, places):
        features = PlaceFeatures(lambda a, b: _space(a, b, 0.1) / 1.7, places)
        kernel = MaternSDE(jnp.ones((), x.dtype), jnp.asarray(5.0, x.dtype), order=1)
        prior = SpaceTimeMarkovGPPrior(
            kernel, jnp.arange(5, dtype=x.dtype), x, features, jnp.ones((), x.dtype)
        )
        y, noise = jnp.sin(5 * x[..., 0]), jnp.asarray(1e-4, x.dtype)
        ends = jnp.asarray([[0.15], [1.0]], x.dtype)
        mean, var = prior.condition(y, noise).predict(jnp.asarray([2.0], x.dtype), ends)
        return prior.log_marginal_bound(y, noise), mean, var

    bound, mean, var = fit(*(a.astype(jnp.float32) for a in (x, places)))
    assert bound.dtype == var.dtype == jnp.float32
    want_bound, want_mean, want_var = fit(x, places)
    assert jnp.allclose(bound, want_bound, rtol=1e-2)
    assert jnp.allclose(mean, want_mean, atol=1e-2)
    assert jnp.allclose(var, want_var, atol=1e-3)
    assert var[0, 1] > 0.99  # nothing was measured near x = 1


def test_factor_adds_the_bound():
    prior = _prior(_sines)

    def model():
        space_time_markov_gp_factor("y", prior, Y, NOISE)

    density, _ = numpyro.infer.util.log_density(model, (), {}, {})
    assert jnp.allclose(density, prior.log_marginal_bound(Y, NOISE))


def test_what_has_no_answer_raises():
    kernel, prior = MaternSDE(1.0, 1.0, order=0), _prior(_sines)
    with pytest.raises(ValueError, match="not stationary"):
        SpaceTimeMarkovGPPrior(IntegratedWienerSDE(1.0), TIMES, SITES, _sines, 1.0)
    with pytest.raises(ValueError, match="locations must have shape"):
        SpaceTimeMarkovGPPrior(kernel, TIMES, SITES[0], _sines, 1.0)
    with pytest.raises(ValueError, match="mask must have shape"):
        SpaceTimeMarkovGPPrior(kernel, TIMES, SITES, _sines, 1.0, mask=MASK[0])
    with pytest.raises(ValueError, match="places must have shape"):
        PlaceFeatures(_space, TIMES)
    with pytest.raises(ValueError, match="y must have shape"):
        prior.condition(Y[0], NOISE)
    with pytest.raises(ValueError, match="noise_var must be a scalar"):
        prior.condition(Y, jnp.ones(5))
    cond = prior.condition(Y, NOISE)
    with pytest.raises(ValueError, match="locations must have shape"):
        cond.predict(T_STAR, MAP[:, :1])
    with pytest.raises(ValueError, match="don't match the 3 test times"):
        cond.predict(T_STAR, SITES)
