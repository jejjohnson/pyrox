"""Sparse regression in closed form, and the check of the inducing points."""

from itertools import pairwise

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import pyrox_gp as pg
import pytest


N = 60
X = jnp.linspace(0.0, 8.0, N)[:, None]
Y = jnp.sin(X[:, 0]) + 0.3 * jr.normal(jr.key(0), (N,)) + 1.0
NOISES = {"one": jnp.asarray(0.09), "each": jnp.linspace(0.05, 0.3, N)}


def _prior(num, **kwargs):
    Z = jnp.linspace(0.0, 8.0, num)[:, None]
    return pg.SparseGPPrior(pg.Matern(nu=1.5), Z=Z, mean_fn=_mean, **kwargs)


def _mean(X):
    return jnp.ones(X.shape[0], X.dtype)


@pytest.mark.parametrize("noise", NOISES.values(), ids=NOISES)
def test_the_bound_is_the_elbo_at_the_exact_posterior(noise):
    prior = _prior(9)
    fitted = prior.condition_exact(X, Y, noise)
    elbo = pg.svgp_elbo(prior, fitted.guide, pg.GaussianLikelihood(noise), X, Y)
    bound = prior.log_marginal_bound(X, Y, noise)
    # relative round-off of sums of about 1e2, with cond(K_zz) about 1e2
    assert jnp.allclose(elbo, bound, rtol=1e-9)

    # one full step of the conjugate update from anywhere arrives at the same place
    step = pg.ConjugateVI(1.0).step(
        prior, pg.NaturalGuide.init(9), pg.GaussianLikelihood(noise), X, Y
    )
    for got, want in zip(
        fitted.predict(X), prior.condition(step).predict(X), strict=True
    ):
        assert jnp.allclose(got, want, atol=1e-7)


@pytest.mark.parametrize("noise", NOISES.values(), ids=NOISES)
def test_a_point_at_every_reading_gives_the_exact_gp(noise):
    sparse = pg.SparseGPPrior(pg.Matern(nu=1.5), Z=X, mean_fn=_mean, jitter=1e-10)
    exact = pg.GPPrior(pg.Matern(nu=1.5), X, mean_fn=_mean, jitter=0.0)
    evidence = exact.log_marginal(Y, noise)
    # the jitter of 1e-10 moves the values by about N * jitter / noise
    assert jnp.allclose(sparse.log_marginal_bound(X, Y, noise), evidence, atol=1e-5)
    report = sparse.inducing_report(X, Y, noise)
    assert jnp.allclose(report.upper, evidence, atol=1e-4)
    assert report.trace_gap < 1e-5
    at = X[::7] + 0.05
    for got, want in zip(
        sparse.condition_exact(X, Y, noise).predict(at),
        exact.condition(Y, noise).predict(at),
        strict=True,
    ):
        assert jnp.allclose(got, want, atol=1e-6)


def test_a_small_noise_in_float32_keeps_the_fit_finite():
    x = jnp.linspace(0.0, 8.0, 3000, dtype=jnp.float32)[:, None]
    prior = pg.SparseGPPrior(kl.RBF(), Z=x[::100])
    noise = jnp.asarray(3e-5, jnp.float32)
    mean, var = prior.condition_exact(x, jnp.sin(x[:, 0]), noise).predict(x)
    # float32, with K_zz jittered by 1e-4: an error of about 1e-3
    assert jnp.allclose(mean, jnp.sin(x[:, 0]), atol=1e-2)
    assert jnp.all(var >= 0)


def test_each_method_evaluates_the_mean_once():
    calls = []

    def mean(X):
        calls.append(1)
        return _mean(X)

    prior = pg.SparseGPPrior(pg.RBF(), Z=X[::6], mean_fn=mean)
    for method in ("log_marginal_bound", "condition_exact", "inducing_report"):
        calls.clear()
        getattr(prior, method)(X, Y, NOISES["one"])
        assert len(calls) == 1


def test_the_report_brackets_the_evidence():
    noise = NOISES["one"]
    exact = pg.GPPrior(pg.Matern(nu=1.5), X, mean_fn=_mean).log_marginal(Y, noise)
    gaps = []
    for num in (4, 9, 20, 40):
        report = _prior(num).inducing_report(X, Y, noise)
        assert report.lower <= exact <= report.upper
        assert report.lower == _prior(num).log_marginal_bound(X, Y, noise)
        gaps.append(report.trace_gap)
    assert all(a > b for a, b in pairwise(gaps))
    assert gaps[-1] < 1.0


def test_the_bound_has_the_gradient_of_finite_differences():
    def bound(log_lengthscale):
        kernel = kl.Matern(lengthscale=jnp.exp(log_lengthscale), nu=1.5)
        return pg.SparseGPPrior(kernel, Z=X[::6]).log_marginal_bound(
            X, Y, NOISES["each"]
        )

    step = 1e-5
    slope = (bound(0.1 + step) - bound(0.1 - step)) / (2 * step)
    assert jnp.allclose(jax.grad(bound)(0.1), slope, rtol=1e-6)


def test_it_works_on_inducing_features_and_under_jit():
    waves = pg.FourierInducingFeatures.init(in_features=1, num_basis_per_dim=30, L=10.0)
    prior = pg.SparseGPPrior(kl.RBF(), inducing=waves)
    centred, x = (Y - 1.0).astype(jnp.float32), (X - 4.0).astype(jnp.float32)
    noise = jnp.asarray(0.09, jnp.float32)
    report = eqx.filter_jit(prior.inducing_report)(x, centred, noise)
    exact = pg.GPPrior(kl.RBF(), x).log_marginal(centred, noise)
    # the waves carry the prior up to the edges of the domain, error about 1e-2
    assert jnp.allclose(report.lower, exact, atol=0.1)
    mean, var = eqx.filter_jit(prior.condition_exact)(x, centred, noise).predict(x)
    want = pg.GPPrior(kl.RBF(), x).condition(centred, noise).predict(x)
    assert jnp.allclose(mean, want[0], atol=1e-2)
    assert jnp.allclose(var, want[1], atol=1e-2)
