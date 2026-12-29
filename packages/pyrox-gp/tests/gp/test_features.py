"""`FeatureGPPrior` against the same model over functions (#783)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pyrox_gp as px
import pytest


X_STAR = jnp.linspace(-1.2, 1.2, 7)[:, None]
FREQUENCIES = jnp.arange(1.0, 11.0)
SPREAD = jnp.tile(1.0 / FREQUENCIES, 2)


def _waves(X):
    return jnp.hstack([jnp.cos(FREQUENCIES * X), jnp.sin(FREQUENCIES * X)])


def _weight_cov(kind):
    if kind == "diagonal":
        return lx.DiagonalLinearOperator(SPREAD)
    root = jnp.tril(0.2 * jr.normal(jr.key(7), (20, 20))) + jnp.eye(20)
    return lx.MatrixLinearOperator(root @ root.T, lx.positive_semidefinite_tag)


def _data(size):
    keys = jr.split(jr.key(0), 3)
    X = jr.uniform(keys[0], (size, 1), minval=-1.0)
    noise = jr.uniform(keys[1], (size,), minval=0.05, maxval=0.3)
    return X, jnp.sin(4 * X[:, 0]) + 0.2 * jr.normal(keys[2], (size,)), noise


def _prior(kind="diagonal"):
    return px.FeatureGPPrior(_waves, _weight_cov(kind), mean_fn=lambda X: 0.5 * X[:, 0])


@pytest.mark.parametrize("kind", ["diagonal", "dense"])
@pytest.mark.parametrize("size", [8, 60])
def test_equals_the_gp_over_functions(kind, size):
    X, y, noise = _data(size)
    prior = _prior(kind)
    statistics = prior.statistics(X, y, noise)
    posterior = prior.condition(statistics)

    def k(a, b):
        return _waves(a) @ prior.weight_cov.as_matrix() @ _waves(b).T

    K = k(X, X) + jnp.diag(noise)
    residual = y - 0.5 * X[:, 0]
    gain = jnp.linalg.solve(K, k(X, X_STAR)).T
    mean = 0.5 * X_STAR[:, 0] + gain @ residual
    covariance = k(X_STAR, X_STAR) - gain @ k(X, X_STAR)
    evidence = jax.scipy.stats.multivariate_normal.logpdf(residual, jnp.zeros(size), K)
    assert jnp.allclose(prior.log_marginal(statistics), evidence, rtol=1e-9)
    got_mean, got_var = posterior.predict(X_STAR)
    assert jnp.allclose(got_mean, mean, atol=1e-9)
    assert jnp.allclose(got_var, jnp.diagonal(covariance), atol=1e-9)
    joint = posterior.predict_linear(X_STAR, jnp.eye(7)[:3])
    assert jnp.allclose(joint.mean, mean[:3], atol=1e-9)
    assert jnp.allclose(joint.covariance_matrix, covariance[:3, :3], atol=1e-9)


def test_pieces_add_up():
    X, y, noise = _data(60)
    prior = _prior()
    whole = prior.condition(prior.statistics(X, y, noise))
    pieces = [
        prior.statistics(X[rows], y[rows], noise[rows])
        for rows in jnp.split(jr.permutation(jr.key(1), 60), jnp.array([10, 13, 40]))
    ]
    total = pieces[0] + pieces[1] + pieces[2] + pieces[3]
    grown = prior.condition(prior.statistics(X[:50], y[:50], noise[:50])).condition_on(
        X[50:], y[50:], noise[50:]
    )
    for other in (prior.condition(total), grown):
        assert jnp.allclose(other.weight_mean, whole.weight_mean, atol=1e-10)
        assert jnp.allclose(other.statistics.log_noise, whole.statistics.log_noise)
        assert other.statistics.count == 60


def test_draws_have_the_posterior_moments():
    X, y, noise = _data(8)
    posterior = _prior("dense").condition(_prior("dense").statistics(X, y, noise))
    draws = posterior.sample(jr.key(2), X_STAR, 40_000)
    joint = posterior.predict_linear(X_STAR, jnp.eye(7))
    spread = jnp.sqrt(jnp.max(joint.variance))
    # 5 standard errors of a mean and of a variance over 40,000 draws
    assert jnp.allclose(draws.mean(0), joint.mean, atol=5 * spread / 200)
    assert jnp.allclose(
        jnp.cov(draws.T), joint.covariance_matrix, atol=5 * 2**0.5 * spread**2 / 200
    )
    # the same key is the same function
    assert jnp.allclose(
        posterior.sample(jr.key(2), X_STAR[2:4], 3), draws_of(posterior)[:, 2:4]
    )


def draws_of(posterior):
    return posterior.sample(jr.key(2), X_STAR, 3)


def test_the_evidence_has_the_right_gradient():
    X, y, noise = _data(30)
    statistics = _prior().statistics(X, y, noise)

    @jax.jit
    def evidence(log_variances):
        weight_cov = lx.DiagonalLinearOperator(jnp.exp(log_variances))
        return px.FeatureGPPrior(_waves, weight_cov).log_marginal(statistics)

    at = jnp.log(SPREAD)
    direction, step = jr.normal(jr.key(3), (20,)), 1e-5
    slope = (evidence(at + step * direction) - evidence(at - step * direction)) / (
        2 * step
    )
    assert jnp.allclose(jax.grad(evidence)(at) @ direction, slope, rtol=1e-6)


def test_readings_in_float32_are_summed_in_float64():
    X, y, noise = (part.astype(jnp.float32) for part in _data(30))
    statistics = _prior().statistics(X, y, noise)
    assert {leaf.dtype for leaf in jax.tree.leaves(statistics)} == {jnp.dtype("f8")}


# recorded: the evidence is off by 5e-4 and by 134 (of 2,894), the mean by 0.003 and
# 0.004; the limit that the docstring states lies between the two
@pytest.mark.parametrize(("signal_to_noise", "tolerance"), [(30, 0.05), (1000, 1000)])
def test_error_of_the_evidence_in_float32(signal_to_noise, tolerance):
    X, _, _ = _data(500)
    y = jnp.sin(4 * X[:, 0])
    noise = 1.0 / signal_to_noise**2
    prior = _prior()
    exact = prior.condition(prior.statistics(X, y, noise))
    want = prior.log_marginal(exact.statistics)
    with jax.enable_x64(False):
        single = px.FeatureGPPrior(
            _waves, lx.DiagonalLinearOperator(jnp.asarray(SPREAD, jnp.float32)), None
        )
        rows = jnp.asarray(X, jnp.float32)
        values = jnp.asarray(y - 0.5 * X[:, 0], jnp.float32)
        statistics = single.statistics(rows, values, noise)
        got = single.log_marginal(statistics)
        mean, _ = single.condition(statistics).predict(jnp.asarray(X_STAR, jnp.float32))
    assert got.dtype == jnp.float32
    error = abs(float(got) - float(want))
    mean_error = jnp.abs(mean + 0.5 * X_STAR[:, 0] - exact.predict(X_STAR)[0]).max()
    assert error < tolerance
    assert mean_error < 0.03


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_an_identity_for_the_weights_takes_any_dtype(dtype):
    X, y, noise = _data(12)
    identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((20,), dtype))
    diagonal = lx.DiagonalLinearOperator(jnp.ones(20))
    predictions = [
        prior.condition(prior.statistics(X, y, noise)).predict(X_STAR.astype(dtype))
        for prior in (px.FeatureGPPrior(_waves, cov) for cov in (identity, diagonal))
    ]
    assert jnp.allclose(jnp.stack(predictions[0]), jnp.stack(predictions[1]))
