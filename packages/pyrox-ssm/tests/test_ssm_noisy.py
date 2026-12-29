"""A Markov GP with a second one for its log noise variance."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest
from pyrox_ssm import (
    MarkovGPPrior,
    MaternSDE,
    NoisyMarkovGPPrior,
    noisy_markov_gp_factor,
)
from ssm_reference import matern_kernel


TIMES = jnp.array([0.0, 0.3, 0.7, 1.6, 2.0, 2.9])
Y = jnp.array([0.3, 0.1, -0.4, 0.9, 1.4, -0.2])
MASK = jnp.array([True, True, False, True, True, True])
T_STAR = jnp.array([1.1, -0.4, 0.7, 3.5])


@eqx.filter_jit
def _condition(prior, y, **kwargs):
    return prior.condition(y, **kwargs)


def _prior(noise_variance=1.5, ell=0.8, mean=-1.0):
    return NoisyMarkovGPPrior(
        MarkovGPPrior(MaternSDE(1.3, ell, order=1), TIMES),
        MarkovGPPrior(
            MaternSDE(noise_variance, 1.0, order=0),
            TIMES,
            mean_fn=lambda t: jnp.full_like(t, mean),
        ),
    )


def test_a_log_noise_without_variance_is_an_ordinary_markov_gp():
    noise = jnp.asarray(0.2)
    cond = _condition(_prior(1e-10, mean=jnp.log(noise)), Y, mask=MASK)
    plain = cond.signal.prior.condition(Y, noise, mask=MASK)
    predict = eqx.filter_jit(lambda c: c.predict(T_STAR, include_noise=True))
    # First order in the 1e-10 variance of the log noise
    assert jnp.allclose(cond.elbo, plain.log_marginal, atol=1e-8)
    for got, want in zip(predict(cond), predict(plain), strict=True):
        assert jnp.allclose(got, want, atol=1e-8)


def test_the_bound_is_that_of_the_dense_posterior_and_under_the_evidence():
    seen = jnp.array([0, 1, 3, 4, 5])
    t, y = TIMES[seen][:, None], Y[seen]
    zero, prior_mean = jnp.zeros(5), jnp.full(5, -1.0)
    K_f = matern_kernel(t, t, 1.3, 0.8, nu=1.5)
    K_g = matern_kernel(t, t, 1.5, 1.0, nu=0.5)
    cond = _condition(_prior(), Y, mask=MASK, tol=1e-12, max_iter=300)
    assert cond.converged

    def posterior(gram, mean, part):
        """N(m, (K⁻¹ + Λ)⁻¹) from the sites, and its KL divergence to the prior."""
        cov = jnp.linalg.inv(jnp.linalg.inv(gram) + jnp.diag(part.site_nat2[seen]))
        m = cov @ (jnp.linalg.solve(gram, mean) + part.site_nat1[seen])
        q = dist.MultivariateNormal(m, cov)
        return q, dist.kl_divergence(q, dist.MultivariateNormal(mean, gram))

    q_f, kl_f = posterior(K_f, zero, cond.signal)
    q_g, kl_g = posterior(K_g, prior_mean, cond.log_noise)
    residual = (y - q_f.mean) ** 2 + q_f.variance
    precision = jnp.exp(-q_g.mean + 0.5 * q_g.variance)
    fit = -0.5 * jnp.sum(jnp.log(2 * jnp.pi) + q_g.mean + precision * residual)
    assert jnp.allclose(cond.elbo, fit - kl_f - kl_g, atol=1e-10)

    # log p(y) = log E_g[N(y; 0, K_f + diag e^g)], averaged over prior draws of g
    @jax.jit
    @jax.vmap
    def density(eps):
        g = prior_mean + jnp.linalg.cholesky(K_g) @ eps
        cov = K_f + jnp.diag(jnp.exp(g))
        return dist.MultivariateNormal(zero, cov).log_prob(y)

    weights = jnp.exp(density(jr.normal(jr.key(0), (20_000, 5))))
    assert cond.elbo < jnp.log(weights.mean() - 7 * weights.std() / jnp.sqrt(20_000))


def test_the_bound_rises_with_the_rounds():
    bounds = jnp.array([_condition(_prior(), Y, max_iter=k).elbo for k in (1, 4, 60)])
    assert jnp.all(jnp.diff(bounds) > 0)


def test_the_gradient_matches_finite_differences_with_nan_placeholders():
    y = jnp.where(MASK, Y, jnp.nan)

    @jax.jit
    @jax.value_and_grad
    def bound(x):
        prior = _prior(jnp.exp(x[0]), jnp.exp(x[1]), x[2])
        return prior.elbo(y, mask=MASK, max_iter=300, tol=1e-12)

    x, h = jnp.array([0.4, -0.2, -1.0]), 1e-5
    steps = h * jnp.eye(3)
    slope = jnp.array([(bound(x + s)[0] - bound(x - s)[0]) / (2 * h) for s in steps])
    assert jnp.allclose(bound(x)[1], slope, atol=1e-6)


def test_the_noise_follows_the_scatter():
    times = jnp.linspace(0.0, 20.0, 60)
    scale = jnp.where(times > 10.0, 1.0, 0.1)
    y = jnp.sin(times) + scale * jr.normal(jr.key(0), times.shape)
    # A calm half and a rough half, against a prior with one level in between
    prior = NoisyMarkovGPPrior(
        MarkovGPPrior(MaternSDE(1.0, 2.0, order=1), times),
        MarkovGPPrior(
            MaternSDE(4.0, 5.0, order=1), times, mean_fn=lambda t: 0.0 * t - 2.0
        ),
    )
    cond = _condition(prior, y)
    log_var, _ = cond.predict_noise(jnp.array([5.0, 15.0]))
    # Within a factor of e of the truth, log(0.01) = -4.6 and log(1) = 0
    assert jnp.allclose(log_var, 2 * jnp.log(jnp.array([0.1, 1.0])), atol=1.0)


def test_draws_match_the_predictions():
    cond = _condition(_prior(), Y, mask=MASK)
    n = 20_000
    paths = eqx.filter_jit(cond.sample)(jr.key(1), n, T_STAR)
    moments = eqx.filter_jit(lambda c: (c.predict(T_STAR), c.predict_noise(T_STAR)))(
        cond
    )
    for draws, (mean, var) in zip(paths, moments, strict=True):
        assert jnp.all(jnp.abs(draws.mean(0) - mean) < 7 * jnp.sqrt(var / n))
        assert jnp.all(jnp.abs(draws.var(0) - var) < 7 * var * jnp.sqrt(2 / n))
    f, g = (draws - draws.mean(0) for draws in paths)
    assert jnp.all(jnp.abs((f * g).mean(0)) < 7 * f.std(0) * g.std(0) / jnp.sqrt(n))


def test_factor_adds_the_bound():
    prior = _prior()

    def model():
        noisy_markov_gp_factor("y", prior, Y, mask=MASK)

    density, _ = numpyro.infer.util.log_density(model, (), {}, {})
    assert jnp.allclose(density, prior.elbo(Y, mask=MASK))


def test_what_has_no_answer_raises():
    prior = _prior()
    later = eqx.tree_at(lambda p: p.times, prior.signal, TIMES + 1.0)
    with pytest.raises(ValueError, match="on the same times"):
        NoisyMarkovGPPrior(prior.signal, later)
    with pytest.raises(ValueError, match="y must have the times' shape"):
        prior.condition(Y[:3])
    with pytest.raises(ValueError, match="damping must be"):
        prior.condition(Y, damping=0.0)
