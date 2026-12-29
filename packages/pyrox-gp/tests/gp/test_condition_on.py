"""Adding readings to a posterior (#782) and leaving readings out (#779)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpy as np
import numpyro.distributions as dist
import pyrox_gp as px
import pytest
from numpyro import handlers


X = jr.uniform(jr.key(0), (60, 2), maxval=4.0)
Y = jnp.sin(X[:, 0]) + 0.1 * jr.normal(jr.key(1), (60,))
NOISE = jnp.geomspace(1e-3, 1e-1, 60)
X_STAR = jr.uniform(jr.key(2), (15, 2), maxval=4.0)


def _prior(rows, **kwargs):
    return px.GPPrior(px.RBF(), rows, mean_fn=lambda x: 0.3 * x[:, 1], **kwargs)


def _start(num_old, capacity=None):
    prior = _prior(X[:num_old])
    return prior.condition(Y[:num_old], NOISE[:num_old], capacity=capacity)


def _assert_same(posterior, reference, atol=1e-9):
    for a, b in zip(posterior.predict(X_STAR), reference.predict(X_STAR), strict=True):
        assert jnp.allclose(a, b, atol=atol)
    joint = posterior.predict_joint(X_STAR).covariance_matrix
    assert jnp.allclose(
        joint, reference.predict_joint(X_STAR).covariance_matrix, atol=atol
    )


@pytest.mark.parametrize("capacity", [None, 60, 70])
@pytest.mark.parametrize("num_new", [1, 20])
def test_adding_equals_conditioning_on_everything(capacity, num_new):
    old = 60 - num_new
    grown = _start(old, capacity).condition_on(X[old:], Y[old:], NOISE[old:])
    reference = _prior(X).condition(Y, NOISE)
    _assert_same(grown, reference)
    evidence = grown.prior.log_marginal(grown.y, grown.noise_var, mask=grown.mask)
    assert jnp.allclose(evidence, _prior(X).log_marginal(Y, NOISE), rtol=1e-10)
    # the operator follows, which the pathwise draws solve with
    size = 60 if capacity is None else capacity
    matrix = grown.operator.as_matrix()
    assert matrix.shape == (size, size)
    expected = reference.operator.as_matrix()
    assert jnp.allclose(matrix[:60, :60], expected, atol=1e-12)
    assert jnp.allclose(matrix[60:, 60:], jnp.eye(size - 60))


def test_scan_of_single_readings():
    start = _start(40, capacity=60)

    # the mean function is no array
    arrays, static = eqx.partition(start, eqx.is_array)

    def add(arrays, reading):
        x, y, noise = reading
        grown = eqx.combine(arrays, static).condition_on(x[None], y[None], noise)
        return eqx.filter(grown, eqx.is_array), None

    arrays, _ = jax.lax.scan(add, arrays, (X[40:], Y[40:], NOISE[40:]))
    end = eqx.combine(arrays, static)
    assert int(end.count) == 60
    _assert_same(end, _prior(X).condition(Y, NOISE))


def test_a_masked_posterior_grows():
    seen = jnp.arange(40) % 3 > 0
    y = jnp.where(seen, Y[:40], jnp.nan)
    keep = np.concatenate([np.flatnonzero(seen), np.arange(40, 60)])
    reference = _prior(X[keep]).condition(Y[keep], NOISE[keep])
    for capacity in (None, 64):
        start = _prior(X[:40]).condition(y, NOISE[:40], mask=seen, capacity=capacity)
        _assert_same(start.condition_on(X[40:], Y[40:], NOISE[40:]), reference)


def test_a_fixed_capacity_compiles_once():
    traces = 0

    @eqx.filter_jit
    def add(posterior, x, y, noise):
        nonlocal traces
        traces += 1
        return posterior.condition_on(x[None], y[None], noise)

    posterior = _start(50, capacity=60)
    for n in range(50, 53):
        posterior = add(posterior, X[n], Y[n], NOISE[n])
    assert traces == 1


def test_the_variance_does_not_read_the_value():
    start = _start(50, capacity=60)
    a, b = (
        start.condition_on(X[50:55], value, NOISE[50:55]).predict_var(X_STAR)
        for value in (jnp.zeros(5), 1e3 * jnp.ones(5))
    )
    assert jnp.array_equal(a, b)


def test_capacity_is_enforced():
    with pytest.raises(ValueError, match="at least the 50 readings"):
        _start(50, capacity=49)
    full = _start(50, capacity=52)
    with pytest.raises(RuntimeError, match="no room"):
        full.condition_on(X[50:53], Y[50:53], NOISE[50:53])
    with pytest.raises(RuntimeError, match="no room"):
        eqx.filter_jit(lambda p: p.condition_on(X[50:53], Y[50:53], NOISE[50:53]))(full)


def test_a_posterior_without_a_factor_is_refused():
    solver = px.matfree_solver(rank=10, key=jr.key(0))
    prior = _prior(X[:50], matrix_free=True, solver=solver)
    with pytest.raises(ValueError, match="matrix-free"):
        prior.condition(Y[:50], jnp.asarray(0.1), capacity=60)
    posterior = prior.condition(Y[:50], jnp.asarray(0.1))
    with pytest.raises(ValueError, match="has none"):
        posterior.condition_on(X[50:], Y[50:], jnp.asarray(0.1))


@pytest.mark.slow
def test_a_thousand_additions_in_float32():
    rows = jr.uniform(jr.key(3), (1010, 2), maxval=10.0)
    y = jnp.sin(rows[:, 0]) * jnp.cos(rows[:, 1])
    noise = jnp.asarray(0.01)
    reference = px.GPPrior(kl.RBF(1.0), rows, jitter=1e-4).condition(y, noise)
    rows32, y32 = rows.astype(jnp.float32), y.astype(jnp.float32)
    start = px.GPPrior(kl.RBF(jnp.float32(1.0)), rows32[:10], jitter=1e-4).condition(
        y32[:10], jnp.float32(0.01), capacity=1010
    )

    def add(posterior, reading):
        x, value = reading
        return posterior.condition_on(x[None], value[None], jnp.float32(0.01)), None

    end, _ = jax.lax.scan(add, start, (rows32[10:], y32[10:]))
    X_star = 2.0 * X_STAR
    got, expected = end.predict(X_star.astype(jnp.float32)), reference.predict(X_star)
    assert jnp.allclose(got[0], expected[0], atol=1e-3)
    assert jnp.allclose(got[1], expected[1], atol=1e-3)


# ---- leaving readings out -----------------------------------------------------

TRACK = jnp.asarray(
    np.random.default_rng(0).permutation(np.repeat(np.arange(4), [5, 25, 10, 20]))
)


def _refit(rows, y, noise, out):
    """Predict the readings ``out`` from the others with a second GP."""
    keep = ~out
    posterior = _prior(rows[keep], jitter=1e-6).condition(y[keep], noise[keep])
    joint = posterior.predict_joint(rows[out])
    covariance = joint.covariance_matrix + jnp.diag(noise[out])
    score = jax.scipy.stats.multivariate_normal.logpdf(y[out], joint.mean, covariance)
    return joint.mean, jnp.diagonal(covariance), score


@pytest.mark.slow
def test_loo_of_blocks_equals_refitting():
    result = _prior(X, jitter=1e-6).condition(Y, NOISE).loo(TRACK)
    for b in range(4):
        out = np.asarray(b == TRACK)
        mean, variance, score = _refit(X, Y, NOISE, out)
        assert jnp.allclose(result.means[out], mean, atol=1e-8)
        assert jnp.allclose(result.variances[out], variance, atol=1e-8)
        assert jnp.allclose(result.log_likelihoods[b], score, rtol=1e-7)


def test_loo_of_single_readings():
    posterior = _prior(X, jitter=1e-6).condition(Y, NOISE)
    result = posterior.loo()
    singles = posterior.loo(jnp.arange(60))
    assert jnp.allclose(result.means, singles.means)
    assert jnp.allclose(result.log_likelihoods, singles.log_likelihoods)
    mean, variance, score = _refit(X, Y, NOISE, np.arange(60) == 7)
    assert jnp.allclose(result.means[7], mean[0], atol=1e-8)
    assert jnp.allclose(result.variances[7], variance[0], atol=1e-8)
    assert jnp.allclose(result.log_likelihoods[7], score, rtol=1e-7)


def test_loo_with_a_mask_is_loo_of_the_observed():
    seen = np.asarray(jr.bernoulli(jr.key(5), 0.7, (60,)))
    y = jnp.where(seen, Y, jnp.nan)
    masked = _prior(X).condition(y, NOISE, mask=seen).loo(TRACK)
    fewer = _prior(X[seen]).condition(Y[seen], NOISE[seen]).loo(TRACK[seen])
    assert jnp.allclose(masked.means[seen], fewer.means, atol=1e-9)
    assert jnp.allclose(masked.variances[seen], fewer.variances, atol=1e-9)
    assert jnp.allclose(masked.log_likelihoods, fewer.log_likelihoods, rtol=1e-9)
    assert jnp.isnan(masked.means[~seen]).all()


def test_loo_does_not_depend_on_the_order():
    order = jr.permutation(jr.key(6), 60)
    a = _prior(X).condition(Y, NOISE).loo(TRACK)
    b = _prior(X[order]).condition(Y[order], NOISE[order]).loo(TRACK[order])
    assert jnp.allclose(a.means[order], b.means, atol=1e-9)
    assert jnp.allclose(a.log_likelihoods, b.log_likelihoods, rtol=1e-9)


def test_leaving_out_a_track_is_harder_than_a_pixel():
    # 6 tracks 1.5 apart, 20 pixels each, 0.2 apart
    track = jnp.repeat(jnp.arange(6), 20)
    rows = jnp.stack([1.5 * track, 0.2 * (jnp.arange(120) % 20)], axis=1)
    y = px.GPPrior(kl.RBF(1.0), rows).sample(jr.key(0))
    y = y + 0.1 * jr.normal(jr.key(1), (120,))
    posterior = px.GPPrior(kl.RBF(1.0), rows).condition(y, jnp.asarray(0.01))

    def error(result):
        return jnp.sqrt(jnp.mean((y - result.means) ** 2))

    assert error(posterior.loo(track)) > 2 * error(posterior.loo())


def test_loo_factor_and_its_gradient():
    def score(log_lengthscale, blocks=TRACK):
        prior = px.GPPrior(kl.RBF(jnp.exp(log_lengthscale)), X, jitter=1e-6)

        def model():
            px.gp_loo_factor("y", prior, Y, NOISE, blocks=blocks)

        return handlers.trace(model).get_trace()["y"]["fn"].log_factor

    expected = px.GPPrior(kl.RBF(1.0), X, jitter=1e-6).condition(Y, NOISE).loo(TRACK)
    assert jnp.allclose(score(0.0), expected.log_likelihoods.sum())
    step = 1e-5
    slope = (score(step) - score(-step)) / (2 * step)
    assert jnp.allclose(jax.grad(score)(0.0), slope, rtol=1e-6)


@pytest.mark.parametrize("capacity", [None, 12])
def test_new_readings_take_the_jitter_of_the_first(capacity):
    # the variance of a linear kernel, and its default jitter, grow with x²
    rows = jnp.linspace(500.0, 1000.0, 10)[:, None]
    new, noise = jnp.array([[0.5], [1.0]]), jnp.asarray(1e-3)
    prior = px.GPPrior(px.Linear(), rows)
    start = prior.condition(rows[:, 0], noise, capacity=capacity)
    grown = start.condition_on(new, jnp.zeros(2), noise)
    jitter = 1e-6 * jnp.mean(prior.kernel.diag(rows))
    reference = px.GPPrior(
        px.Linear(), jnp.concatenate([rows, new]), jitter=jitter
    ).condition(jnp.concatenate([rows[:, 0], jnp.zeros(2)]), noise)
    for a, b in zip(grown.predict(new), reference.predict(new), strict=True):
        assert jnp.allclose(a, b, rtol=1e-6)


@pytest.mark.parametrize("capacity", [None, 60])
@pytest.mark.parametrize("length", [1, 3])
def test_condition_on_refuses_a_wrong_number_of_readings(capacity, length):
    with pytest.raises(ValueError, match="one reading for each of the 2 rows"):
        _start(50, capacity).condition_on(X[50:52], Y[:length], NOISE[50:52])


@pytest.mark.parametrize("length", [58, 62])
def test_loo_refuses_blocks_of_another_length(length):
    with pytest.raises(ValueError, match="blocks must hold one number for each"):
        _start(60).loo(jnp.arange(length) // 10)


def test_loo_and_evidence_of_a_kernel_used_twice():
    def model(factor):
        kernel = px.RBF()
        kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
        factor("y", px.GPPrior(kernel + kernel * px.Periodic(), X[:, :1]), Y, NOISE)

    for factor in (px.gp_factor, px.gp_loo_factor):
        trace = handlers.trace(handlers.seed(model, 0)).get_trace(factor)
        assert "y" in trace
