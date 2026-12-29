"""A noise per reading without the matrix (#775) and missing readings (#776)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro
import pyrox_gp as px
import pytest
from gaussx_linalg import BBMMSolver, CGSolver, DenseLogdet
from numpyro import handlers


X = jnp.sort(jr.uniform(jr.key(0), (60, 1), maxval=10.0), axis=0)
Y = jnp.sin(X[:, 0]) + 0.1 * jr.normal(jr.key(1), (60,))
X_STAR = jnp.linspace(0.0, 10.0, 15)[:, None]
# four instruments with noise variances from 1e-4 to 1
LEVELS = jnp.array([1e-4, 1e-2, 1e-1, 1.0])
INSTRUMENT = jr.randint(jr.key(2), (60,), 0, 4)
SEEN = jr.bernoulli(jr.key(3), 0.6, (60,))


def _prior(rows=X, route="dense"):
    if route == "dense":
        return px.GPPrior(px.RBF(), rows, jitter=1e-6)
    # an exact determinant, so that only the solves are compared
    return px.GPPrior(
        px.RBF(),
        rows,
        jitter=1e-6,
        matrix_free=True,
        solver=CGSolver(rtol=1e-8, atol=1e-10, max_steps=5000),
        logdet=DenseLogdet(),
    )


def _close(a, b, atol):
    return jax.tree.all(jax.tree.map(lambda u, v: jnp.allclose(u, v, atol=atol), a, b))


def test_noise_per_reading_matches_the_dense_prior():
    noise = LEVELS[INSTRUMENT]
    dense, free = _prior(), _prior(route="matrix_free")
    expected = dense.condition(Y, noise).predict(X_STAR)
    assert _close(free.condition(Y, noise).predict(X_STAR), expected, 1e-6)

    def evidence(prior, levels):
        return prior.log_marginal(Y, levels[INSTRUMENT])

    a, slope_a = jax.value_and_grad(evidence, argnums=1)(dense, LEVELS)
    b, slope_b = jax.value_and_grad(evidence, argnums=1)(free, LEVELS)
    assert jnp.allclose(a, b, rtol=1e-8)
    assert jnp.allclose(slope_a, slope_b, rtol=1e-5)


@pytest.mark.parametrize("name", ["matfree", "bbmm"])
def test_preconditioners_read_a_noise_per_reading(name):
    noise = LEVELS[INSTRUMENT]
    solver = {
        "matfree": lambda: px.matfree_solver(rank=20, key=jr.key(0), rtol=1e-8),
        "bbmm": lambda: BBMMSolver(rtol=1e-8, atol=1e-10),
    }[name]()
    prior = px.GPPrior(px.RBF(), X, jitter=1e-6, matrix_free=True, solver=solver)
    got = prior.condition(Y, noise).predict_mean(X_STAR)
    expected = _prior().condition(Y, noise).predict_mean(X_STAR)
    assert jnp.allclose(got, expected, atol=1e-5)


def test_a_constant_vector_is_the_scalar():
    free = _prior(route="matrix_free")
    one, many = jnp.asarray(0.1), jnp.full(60, 0.1)
    assert jnp.allclose(free.log_marginal(Y, one), free.log_marginal(Y, many))
    a, b = (free.condition(Y, noise).predict(X_STAR) for noise in (one, many))
    assert _close(a, b, 1e-9)


@pytest.mark.parametrize("route", ["dense", "matrix_free"])
def test_a_masked_reading_is_a_removed_reading(route):
    noise = jnp.where(SEEN, LEVELS[INSTRUMENT], jnp.nan)
    y = jnp.where(SEEN, Y, jnp.nan)
    masked = _prior(route=route).condition(y, noise, mask=SEEN)
    fewer = _prior(X[SEEN]).condition(Y[SEEN], noise[SEEN])
    assert _close(masked.predict(X_STAR), fewer.predict(X_STAR), 1e-6)
    a, b = masked.predict_joint(X_STAR), fewer.predict_joint(X_STAR)
    assert jnp.allclose(a.covariance_matrix, b.covariance_matrix, atol=1e-6)
    a, b = masked.predict_gradient(X_STAR), fewer.predict_gradient(X_STAR)
    assert _close((a.mean, a.cov), (b.mean, b.cov), 1e-4)
    a, b = masked.predict_var_gradient(X_STAR), fewer.predict_var_gradient(X_STAR)
    assert jnp.allclose(a, b, atol=1e-5)
    weights = jnp.ones((1, 15))
    a, b = (post.predict_linear(X_STAR, weights) for post in (masked, fewer))
    assert _close((a.mean, a.variance), (b.mean, b.variance), 1e-4)
    evidence = _prior(route=route).log_marginal(y, noise, mask=SEEN)
    expected = _prior(X[SEEN]).log_marginal(Y[SEEN], noise[SEEN])
    assert jnp.allclose(evidence, expected, rtol=1e-8)


def test_masked_gradients_are_finite_and_right():
    y = jnp.where(SEEN, Y, jnp.nan)

    def evidence(lengthscale, noise, rows, targets, **kwargs):
        prior = px.GPPrior(kl.RBF(lengthscale), rows, jitter=1e-6)
        return prior.log_marginal(targets, noise, **kwargs)

    slope = jax.grad(evidence, argnums=(0, 1))
    got = slope(1.0, 0.1, X, y, mask=SEEN)
    assert _close(got, slope(1.0, 0.1, X[SEEN], Y[SEEN]), 1e-7)


def test_the_default_jitter_follows_the_observed_rows():
    # x² of the masked row would raise the mean diagonal by 1e7
    rows = jnp.array([[1.0], [2.0], [1e4]])
    y, seen = jnp.array([1.0, 2.0, jnp.nan]), jnp.array([True, True, False])
    noise = jnp.asarray(1e-3)
    masked = px.GPPrior(px.Linear(), rows).log_marginal(y, noise, mask=seen)
    fewer = px.GPPrior(px.Linear(), rows[:2]).log_marginal(y[:2], noise)
    assert jnp.allclose(masked, fewer, rtol=1e-9)


def test_all_and_none_observed():
    prior, noise = _prior(), jnp.asarray(0.1)
    everything = jnp.ones(60, bool)
    a = prior.condition(Y, noise, mask=everything).predict(X_STAR)
    assert _close(a, prior.condition(Y, noise).predict(X_STAR), 1e-10)
    nothing = prior.condition(Y * jnp.nan, noise, mask=~everything)
    mean, var = nothing.predict(X_STAR)
    assert jnp.array_equal(mean, jnp.zeros(15))
    assert jnp.allclose(var, 1.0)
    assert prior.log_marginal(Y * jnp.nan, noise, mask=~everything) == 0.0


def test_vmap_over_masks():
    prior, noise = _prior(), jnp.asarray(0.1)
    masks = jr.bernoulli(jr.key(4), jnp.array([[0.2], [0.5], [0.9]]), (3, 60))

    def run(mask):
        posterior = prior.condition(Y, noise, mask=mask)
        return posterior.predict(X_STAR), prior.log_marginal(Y, noise, mask=mask)

    together = jax.vmap(run)(masks)
    for i, mask in enumerate(masks):
        assert _close(
            jax.tree.map(lambda leaf, i=i: leaf[i], together), run(mask), 1e-9
        )


def test_pathwise_draws_with_a_mask():
    y = jnp.where(SEEN, Y, jnp.nan)
    posterior = _prior().condition(y, jnp.asarray(0.01), mask=SEEN)
    draws = px.PathwiseSampler(posterior, n_features=512)(jr.key(0), X_STAR, 512)
    mean, var = posterior.predict(X_STAR)
    # 5 standard errors over 512 paths, plus the bias of 512 features
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 5 * jnp.sqrt(var / 512) + 0.02)


def test_gp_factor_takes_a_mask():
    y, noise = jnp.where(SEEN, Y, jnp.nan), jnp.asarray(0.1)
    prior = _prior()

    def model():
        px.gp_factor("y", prior, y, noise, mask=SEEN)
        numpyro.deterministic("done", 1.0)

    site = handlers.trace(model).get_trace()["y"]
    value = site["fn"].log_factor
    assert jnp.allclose(value, prior.log_marginal(y, noise, mask=SEEN))


@pytest.mark.parametrize(
    ("mask", "match"),
    [(jnp.ones(60), "boolean"), (jnp.ones(5, bool), "shape")],
)
def test_masks_are_checked(mask, match):
    with pytest.raises(ValueError, match=match):
        _prior().condition(Y, jnp.asarray(0.1), mask=mask)


# ---- several outputs ----------------------------------------------------------


def _outputs():
    rows = X[::3]
    W = jnp.array([[1.0], [0.6]])
    kernel = px.ICMKernel(px.RBF(), W, kappa=jnp.array([0.1, 0.1]))
    Y2 = jnp.stack([Y[::3], -0.5 * Y[::3]], axis=1)
    seen = jr.bernoulli(jr.key(5), jnp.array([1.0, 0.5]), (20, 2))
    return kernel, rows, Y2, seen


def test_masked_outputs_match_the_dense_formula():
    kernel, rows, Y2, seen = _outputs()
    noise = jnp.array([0.01, 0.1])
    prior = px.MultiOutputGPPrior(kernel, rows, jitter=1e-6)
    holes = jnp.where(seen, Y2, jnp.nan)
    posterior = prior.condition(holes, noise, mask=seen)

    keep = seen.T.reshape(-1)
    A = kernel.full_covariance(rows) + jnp.diag(jnp.repeat(noise, 20) + 1e-6)
    A = A[keep][:, keep]
    y = Y2.T.reshape(-1)[keep]
    cross = kernel.cross_covariance(X_STAR, rows)[:, keep]
    mean = cross @ jnp.linalg.solve(A, y)
    var = jnp.diagonal(
        kernel.full_covariance(X_STAR) - cross @ jnp.linalg.solve(A, cross.T)
    )
    got = posterior.predict(X_STAR)
    assert _close(got, (mean.reshape(2, -1).T, var.reshape(2, -1).T), 1e-9)

    expected = jax.scipy.stats.multivariate_normal.logpdf(y, jnp.zeros(len(y)), A)
    assert jnp.allclose(prior.log_marginal(holes, noise, mask=seen), expected)

    def model():
        px.mo_gp_factor("y", prior, holes, noise, mask=seen)

    factor = handlers.trace(model).get_trace()["y"]["fn"].log_factor
    assert jnp.allclose(factor, expected)


def test_every_output_observed_is_no_mask():
    kernel, rows, Y2, seen = _outputs()
    prior, noise = px.MultiOutputGPPrior(kernel, rows), jnp.asarray(0.1)
    full = jnp.ones_like(seen)
    a = prior.condition(Y2, noise, mask=full).predict(X_STAR)
    assert _close(a, prior.condition(Y2, noise).predict(X_STAR), 1e-8)
    with pytest.raises(ValueError, match="shape"):
        prior.condition(Y2, noise, mask=full.T)
