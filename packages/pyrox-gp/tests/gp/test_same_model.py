"""Every route to the same posterior agrees (gh-813).

With Gaussian noise and inducing inputs, or neighbours, at all the readings, each
method here is the exact GP: same evidence, mean and variance. A new method needs
one more entry in `ROUTES`.
"""

import gaussx_infer
import gaussx_linalg
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as nd
import pyrox_gp as pg
import pytest


N = 40
NOISE_VAR = 0.16
JITTER = 1e-10
_KEYS = jr.split(jr.key(0), 3)
X = 10.0 * jnp.sort(jr.uniform(_KEYS[0], (N, 1)), axis=0)
X_STAR = 10.0 * jnp.sort(jr.uniform(_KEYS[2], (10, 1)), axis=0)
Y = jnp.sin(X[:, 0]) + 0.9 * jnp.cos(1.6 * X[:, 0]) + 0.4 * jr.normal(_KEYS[1], (N,))
INTEGRATOR = gaussx_infer.GaussHermiteIntegrator(order=20)
GAUSSIAN = pg.GaussianLikelihood(NOISE_VAR)
# The same density, which no closed form recognises
BY_QUADRATURE = pg.DistLikelihood(lambda f: nd.Normal(f, NOISE_VAR**0.5))


def _kernel():
    return pg.Matern(nu=1.5, init_variance=1.3, init_lengthscale=1.1)


def _sparse_prior():
    return pg.SparseGPPrior(_kernel(), Z=X, jitter=JITTER)


def _exact():
    prior = pg.GPPrior(_kernel(), X, jitter=JITTER)
    condition = prior.condition(Y, jnp.asarray(NOISE_VAR))
    return prior.log_marginal(Y, jnp.asarray(NOISE_VAR)), *condition.predict(X_STAR)


def _natural_guide(likelihood, integrator=None):
    # One undamped natural-gradient step solves the conjugate problem
    step = pg.ConjugateVI(1.0, integrator=integrator).step
    return step(_sparse_prior(), pg.NaturalGuide.init(N), likelihood, X, Y)


def _svgp(guide, likelihood, integrator=None):
    prior = _sparse_prior()
    bound = pg.svgp_elbo(prior, guide, likelihood, X, Y, integrator=integrator)
    return bound, *prior.condition(guide).predict(X_STAR)


def _whitened():
    guide = _natural_guide(GAUSSIAN)
    mean, cov = guide._moments()
    K = _kernel()(X, X) + JITTER * jnp.eye(N)
    whitener = jnp.linalg.inv(jnp.linalg.cholesky(K))
    cov = whitener @ cov @ whitener.T
    tril = jnp.linalg.cholesky(0.5 * (cov + cov.T))
    return _svgp(pg.WhitenedGuide(mean=whitener @ mean, scale_tril=tril), GAUSSIAN)


def _strategy(strategy):
    prior = pg.GPPrior(_kernel(), X, jitter=JITTER)
    fit = prior.condition_nongauss(BY_QUADRATURE, Y, strategy=strategy)
    return fit.log_marginal_approx, *fit.predict(X_STAR)


def _ordered():
    order = gaussx_linalg.maximin_ordering(X)
    return X[order], Y[order]


def _vecchia():
    inputs, targets = _ordered()
    near = gaussx_linalg.vecchia_neighbors(_kernel(), inputs, num_neighbors=N - 1)
    prior = pg.VecchiaGPPrior(_kernel(), inputs, near, jitter=JITTER)
    fit = prior.condition(targets, NOISE_VAR)
    predicted = fit.predict(X_STAR, num_neighbors=N)
    return prior.log_marginal(targets, NOISE_VAR), *predicted


def _vif():
    inputs, targets = _ordered()
    Z = X[::5]
    near = gaussx_linalg.vif_neighbors(
        _kernel().frozen(), inputs, Z, num_neighbors=N - 1, nugget=NOISE_VAR
    )
    prior = pg.VIFGPPrior(_kernel(), inputs, Z, near, jitter=JITTER)
    fit = prior.condition(targets, NOISE_VAR)
    return prior.log_marginal(targets, NOISE_VAR), *fit.predict(X_STAR)


def _fitc():
    prior = pg.VIFGPPrior(_kernel(), X, X, jnp.zeros((N, 0), dtype=int), jitter=JITTER)
    return prior.log_marginal(Y, NOISE_VAR), *prior.condition(Y, NOISE_VAR).predict(
        X_STAR
    )


ROUTES = {
    "conjugate-vi": lambda: _svgp(_natural_guide(GAUSSIAN), GAUSSIAN),
    "conjugate-vi-quadrature": lambda: _svgp(
        _natural_guide(BY_QUADRATURE, INTEGRATOR), BY_QUADRATURE, INTEGRATOR
    ),
    "whitened-svgp": _whitened,
    "laplace": lambda: _strategy(pg.LaplaceInference()),
    "gauss-newton": lambda: _strategy(pg.GaussNewtonInference()),
    "quasi-newton": lambda: _strategy(pg.QuasiNewtonInference()),
    "linearisation": lambda: _strategy(pg.PosteriorLinearization()),
    "ep": lambda: _strategy(pg.ExpectationPropagation()),
    "vecchia": _vecchia,
    "vif": _vif,
    "fitc": _fitc,
}


@pytest.mark.slow
@pytest.mark.parametrize("route", ROUTES)
def test_route_equals_the_exact_gp(route):
    # Largest difference seen: 4e-7, from EP's and linearisation's stopping rule.
    for got, exact in zip(ROUTES[route](), _exact(), strict=True):
        assert jnp.allclose(got, exact, rtol=0, atol=2e-6)


def test_collapsed_bound_equals_the_evidence_at_the_readings():
    K = _kernel()(X, X)
    bound = gaussx_infer.collapsed_elbo(Y, jnp.diag(K), K, K, NOISE_VAR, jitter=JITTER)
    assert jnp.allclose(bound, _exact()[0], rtol=0, atol=2e-6)


def test_fewer_inducing_inputs_give_a_lower_bound():
    prior = pg.SparseGPPrior(_kernel(), Z=X[::4])
    guide = pg.ConjugateVI(1.0).step(prior, pg.NaturalGuide.init(10), GAUSSIAN, X, Y)
    exact = pg.GPPrior(_kernel(), X).log_marginal(Y, jnp.asarray(NOISE_VAR))
    assert pg.svgp_elbo(prior, guide, GAUSSIAN, X, Y) < exact
