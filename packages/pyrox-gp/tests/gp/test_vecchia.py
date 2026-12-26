"""`VecchiaGPPrior`: exact with all neighbours, close with a few."""

import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from pyrox_gp import GPPrior, Matern, VecchiaGPPrior, gp_factor


NOISE = 0.05


def data(n, seed=0):
    X = jr.uniform(jr.key(seed), (n, 2))
    X = X[gaussx_linalg.maximin_ordering(X)]
    return X, jnp.sin(6.0 * X[:, 0]) + X[:, 1]


def vecchia(kernel, X, m, **kwargs):
    near = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=m)
    return VecchiaGPPrior(kernel, X, near, **kwargs)


def test_all_neighbors_give_the_exact_gp():
    X, y = data(30)
    kernel = Matern(nu=1.5, init_lengthscale=0.4)
    mean_fn = lambda x: 2.0 * x[:, 1]
    few = vecchia(kernel, X, 29, mean_fn=mean_fn)
    exact = GPPrior(kernel, X, mean_fn=mean_fn)
    assert jnp.allclose(few.log_marginal(y, NOISE), exact.log_marginal(y, NOISE))
    X_star = jr.uniform(jr.key(1), (7, 2))
    found = few.condition(y, NOISE).predict(X_star, num_neighbors=30)
    expected = exact.condition(y, NOISE).predict(X_star)
    assert jnp.allclose(found[0], expected[0], atol=1e-8)
    assert jnp.allclose(found[1], expected[1], atol=1e-8)


def test_a_few_neighbors_are_close_and_never_too_sure():
    X, y = data(150)
    kernel = Matern(nu=1.5, init_lengthscale=0.4)
    X_star = jr.uniform(jr.key(1), (20, 2))
    mean, variance = vecchia(kernel, X, 15).condition(y, NOISE).predict(X_star)
    exact_mean, exact_variance = GPPrior(kernel, X).condition(y, NOISE).predict(X_star)
    # a tenth of an error bar on average; measured 0.05
    assert jnp.mean(jnp.abs(mean - exact_mean) / jnp.sqrt(exact_variance)) < 0.15
    assert bool(jnp.all(variance >= exact_variance - 1e-10))


def test_a_noise_variance_per_reading():
    X, y = data(20)
    kernel, noise = Matern(nu=1.5), 0.1 + 0.1 * jnp.arange(20)
    near = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=19)
    few, exact = VecchiaGPPrior(kernel, X, near), GPPrior(kernel, X)
    assert jnp.allclose(few.log_marginal(y, noise), exact.log_marginal(y, noise))


def test_joint_draws_have_the_exact_moments():
    X, y = data(12)
    kernel = Matern(nu=1.5, init_lengthscale=0.4)
    X_star = jr.uniform(jr.key(1), (4, 2))
    prior = vecchia(kernel, X, 11, mean_fn=lambda x: 5.0 + x[:, 0])
    # all 12 readings and the up to 3 places before each one, so exact
    draws = prior.condition(y, NOISE).sample(
        jr.key(2), X_star, 20_000, num_neighbors=15
    )
    assert draws.shape == (20_000, 4)
    K = kernel(X, X) + (NOISE + 1e-6) * jnp.eye(12)
    cross = kernel(X_star, X)
    gain = jnp.linalg.solve(K, cross.T).T
    mean = 5.0 + X_star[:, 0] + gain @ (y - 5.0 - X[:, 0])
    cov = kernel(X_star, X_star) - gain @ cross.T
    deviation = jnp.sqrt(jnp.diag(cov))
    # 7 standard errors of 20,000 draws
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 0.05 * deviation)
    correlation = jnp.cov(draws.T) / jnp.outer(deviation, deviation)
    assert jnp.allclose(correlation, cov / jnp.outer(deviation, deviation), atol=0.06)


def test_score_in_a_model_with_priors_draws_the_kernel_once():
    X, y = data(25)
    near = gaussx_linalg.vecchia_neighbors(Matern(nu=1.5), X, num_neighbors=5)

    def model():
        kernel = Matern(nu=1.5)
        kernel.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
        noise = numpyro.sample("noise", dist.LogNormal(-2.0, 0.5))
        gp_factor("y", VecchiaGPPrior(kernel, X, near), y, noise)

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    assert [name for name in trace if "lengthscale" in name] == ["Matern.lengthscale"]
    assert jnp.isfinite(trace["y"]["fn"].log_prob(trace["y"]["value"]))


def test_score_has_a_gradient_under_jit():
    import kernellib as kl

    X, y = data(40)
    near = gaussx_linalg.vecchia_neighbors(Matern(nu=1.5), X, num_neighbors=6)

    def score(log_scales):
        kernel = kl.Matern(lengthscale=jnp.exp(log_scales), variance=1.0, nu=1.5)
        return VecchiaGPPrior(kernel, X, near).log_marginal(y, NOISE)

    at = jnp.log(jnp.array([0.3, 0.6]))
    slopes = jax.jit(jax.grad(score))(at)
    for i in range(2):
        step = jnp.zeros(2).at[i].set(1e-5)
        difference = (score(at + step) - score(at - step)) / 2e-5
        assert jnp.allclose(slopes[i], difference, rtol=1e-5)


def test_neighbors_of_another_length_are_rejected():
    with pytest.raises(ValueError, match="neighbors"):
        VecchiaGPPrior(Matern(), jnp.zeros((4, 2)), jnp.zeros((3, 1), dtype=int))


def test_neighbors_that_come_later_are_rejected():
    X, _ = data(6)
    near = gaussx_linalg.vecchia_neighbors(Matern(), X, num_neighbors=2, new_inputs=X)
    with pytest.raises(ValueError, match="earlier rows"):
        VecchiaGPPrior(Matern(), X, near)


def test_no_neighbors_gives_the_prior_back():
    X, y = data(5)
    posterior = vecchia(Matern(nu=1.5), X, 0).condition(y, NOISE)
    mean, variance = posterior.predict(X)
    assert jnp.allclose(mean, 0.0)
    assert jnp.allclose(variance, 1.0)
    assert posterior.sample(jr.key(0), X, 3).shape == (3, 5)
