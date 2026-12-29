"""`svgp_predictive_objective`, and `beta` on `svgp_elbo` (#780)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro.distributions as dist
import optax
import pyrox_gp as px
import pytest
from gaussx_infer import GaussHermiteIntegrator
from pyrox_gp._inference import _log_predictive_numerical


X = jr.uniform(jr.key(0), (30, 1), maxval=3.0)
Y = jnp.sin(3 * X[:, 0]) + 0.3 * jr.normal(jr.key(1), (30,))
NOISE = px.GaussianLikelihood(0.09)
# the same noise, without the closed form
DENSITY = px.DistLikelihood(lambda f: dist.Normal(f, 0.3))
RULE = GaussHermiteIntegrator(20)


def _prior():
    return px.SparseGPPrior(kl.RBF(0.5), jnp.linspace(0, 3, 6)[:, None])


def _guide(seed, spread=0.5):
    root = jnp.tril(jr.normal(jr.key(seed), (6, 6))) * spread
    return px.WhitenedGuide(mean=jr.normal(jr.key(seed + 100), (6,)), scale_tril=root)


@pytest.mark.parametrize("guide", [_guide(0), _guide(1, 0.05)])
def test_quadrature_equals_the_closed_form(guide):
    def value(likelihood, rule=None):
        def objective(g):
            return px.svgp_predictive_objective(
                _prior(), g, likelihood, X, Y, beta=0.3, integrator=rule, num_data=90
            )

        return jax.jit(jax.value_and_grad(objective))(guide)

    closed, closed_grad = value(NOISE)
    numerical, numerical_grad = value(DENSITY, RULE)
    assert jnp.allclose(closed, numerical, rtol=1e-6)
    assert jnp.allclose(closed_grad.mean, numerical_grad.mean, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("beta", [0.2, 1.0])
def test_it_is_above_the_elbo_and_meets_it_without_variance(beta):
    prior = _prior()

    def gap(guide, prior=prior):
        above = px.svgp_predictive_objective(prior, guide, NOISE, X, Y, beta=beta)
        return above - px.svgp_elbo(prior, guide, NOISE, X, Y, beta=beta)

    assert all(gap(_guide(seed)) > 0 for seed in range(5))
    # at the inducing points a guide without spread has no variance left
    at_points = px.SparseGPPrior(kl.RBF(0.1), X[:6], jitter=1e-10)
    certain = px.WhitenedGuide(mean=jnp.ones(6), scale_tril=1e-6 * jnp.eye(6))
    above = px.svgp_predictive_objective(at_points, certain, NOISE, X[:6], Y[:6])
    below = px.svgp_elbo(at_points, certain, NOISE, X[:6], Y[:6])
    assert jnp.allclose(above, below, atol=1e-6)


def test_beta_weighs_the_penalty_alone():
    prior, guide = _prior(), _guide(0)
    at = {beta: px.svgp_elbo(prior, guide, NOISE, X, Y, beta=beta) for beta in (0, 1)}
    K_zz_op, *_ = prior.predictive_blocks(X)
    assert jnp.allclose(at[0] - at[1], guide.kl_divergence(K_zz_op))
    assert jnp.array_equal(at[1], px.svgp_elbo(prior, guide, NOISE, X, Y))


def test_another_likelihood_needs_an_integrator():
    with pytest.raises(ValueError, match="require an integrator"):
        px.svgp_predictive_objective(_prior(), _guide(0), DENSITY, X, Y)


def _compare(seed):
    """Held-out log score and RMSE of both objectives, a field that is too rough."""
    key_x, key_y = jr.split(jr.key(seed))
    x = jr.uniform(key_x, (400, 1), maxval=6.0)
    # calm on the left, noisy on the right, and more wiggles than inducing points
    clean = jnp.sin(6 * x[:, 0])
    y = clean + (0.05 + 0.15 * x[:, 0]) * jr.normal(key_y, (400,))
    start = (jnp.zeros(3), px.WhitenedGuide.init(8), jnp.linspace(0, 6, 8)[:, None])

    def parts(params):
        log, guide, Z = params
        variance, lengthscale, noise = jnp.exp(log - jnp.array([0.0, 0.7, 2.0]))
        prior = px.SparseGPPrior(kl.RBF(lengthscale, variance), Z)
        return prior, guide, px.GaussianLikelihood(noise + 1e-4)

    def scores(objective):
        optimiser = optax.adam(0.02)

        def step(carry, _):
            params, state = carry
            gradient = jax.grad(
                lambda p: -objective(*parts(p), x[:200], y[:200]) / 200
            )(params)
            updates, state = optimiser.update(gradient, state)
            return (optax.apply_updates(params, updates), state), None

        carry = start, optimiser.init(start)
        params = jax.lax.scan(step, carry, None, length=1000)[0][0]
        prior, guide, likelihood = parts(params)
        mean, var = prior.condition(guide).predict(x[200:])
        predictive = dist.Normal(mean, jnp.sqrt(var + likelihood.noise_var))
        rmse = jnp.sqrt(jnp.mean((mean - clean[200:]) ** 2))
        return predictive.log_prob(y[200:]).mean(), rmse

    return scores(px.svgp_elbo), scores(px.svgp_predictive_objective)


@pytest.mark.slow
def test_better_error_bars_with_too_few_inducing_points():
    (elbo, elbo_rmse), (direct, direct_rmse) = jax.jit(jax.vmap(_compare))(
        jnp.arange(10)
    )
    assert jnp.sum(direct > elbo) >= 8
    # recorded: log score -1.09 against -1.33, and an RMSE of 0.48 against 0.72;
    # on other data the paper finds the mean a bit worse and not better
    assert direct_rmse.mean() < 1.1 * elbo_rmse.mean()


def test_the_density_of_an_outlier_under_a_heavy_tail():
    # q(f) = N(0, 1) and a Student-t reading at 5, against a dense grid
    f = jnp.linspace(-12.0, 12.0, 200_001)
    logs = dist.StudentT(3.0, f, 0.1).log_prob(5.0) + dist.Normal().log_prob(f)
    want = jax.scipy.special.logsumexp(logs) + jnp.log(f[1] - f[0])
    got = _log_predictive_numerical(
        px.StudentTLikelihood(df=3.0, scale=0.1),
        jnp.array([5.0]),
        jnp.zeros(1),
        jnp.ones(1),
        GaussHermiteIntegrator(80),
    )
    # recorded: off by 0.01 with 80 points, by 0.2 with 20
    assert jnp.allclose(got, want, atol=0.05)


def test_every_reading_can_have_its_own_noise():
    X = jnp.linspace(0.0, 1.0, 4)[:, None]
    y, noise = jnp.sin(5 * X[:, 0]), jnp.array([0.01, 0.1, 0.4, 0.9])
    prior = px.SparseGPPrior(px.RBF(), X[:2])
    guide = px.WhitenedGuide.init(2)
    each = [
        px.svgp_predictive_objective(
            prior, guide, px.GaussianLikelihood(s), X[i, None], y[i, None], beta=0.0
        )
        for i, s in enumerate(noise)
    ]
    got = px.svgp_predictive_objective(
        prior, guide, px.GaussianLikelihood(noise), X, y, beta=0.0
    )
    assert jnp.allclose(got, sum(each))
