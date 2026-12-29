"""Kernels that switch settings on a date, in the Markov priors."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist
import pyrox_ssm as pss
import pytest
from ssm_reference import PoissonLikelihood


TIMES = jnp.array([0.0, 0.7, 1.1, 2.0, 3.2, 3.9])
Y = jnp.array([0.3, -0.2, 0.4, 1.3, -1.1, 0.2])
# Before the record, on both sides of the date, on a reading, and after it
T_STAR = jnp.array([3.5, -0.5, 1.3, 1.7, 2.0, 5.0])
DATE = 1.5
CALM = pss.MaternSDE(variance=0.3, lengthscale=2.0, order=0)
ROUGH = pss.MaternSDE(variance=1.5, lengthscale=0.5, order=0)
KERNEL = pss.ChangePointSDE((CALM, ROUGH), change_points=jnp.array([DATE]))
NOISE = jnp.asarray(0.1)


def _gram(s, t):
    """Var(x(s)) exp(-integral of 1/l from s to t), s < t, for the switched OU."""

    def variance(u):
        relax = jnp.exp(-2.0 * (u - DATE) / ROUGH.lengthscale)
        after = ROUGH.variance + (CALM.variance - ROUGH.variance) * relax
        return jnp.where(u < DATE, CALM.variance, after)

    def decay(u):
        return jnp.where(
            u < DATE, (u - DATE) / CALM.lengthscale, (u - DATE) / ROUGH.lengthscale
        )

    s, t = s[:, None], t[None, :]
    return variance(jnp.minimum(s, t)) * jnp.exp(-jnp.abs(decay(t) - decay(s)))


def _dense(y, noise, t_star):
    K = _gram(TIMES, TIMES) + noise * jnp.eye(TIMES.shape[0])
    k = _gram(TIMES, t_star)
    log_marginal = dist.MultivariateNormal(0.0, K).log_prob(y)
    mean = k.T @ jnp.linalg.solve(K, y)
    cov = _gram(t_star, t_star) - k.T @ jnp.linalg.solve(K, k)
    return log_marginal, mean, cov


@pytest.mark.parametrize("parallel", [False, True])
def test_the_evidence_and_predictions_are_those_of_the_dense_gaussian(parallel):
    prior = pss.MarkovGPPrior(KERNEL, TIMES, obs_noise_floor=0.0, parallel=parallel)

    @eqx.filter_jit
    def fit(prior):
        cond = prior.condition(Y, NOISE)
        return prior.log_marginal(Y, NOISE), cond.predict(T_STAR)

    log_marginal, mean, cov = _dense(Y, NOISE, T_STAR)
    got_log_marginal, (got_mean, got_var) = fit(prior)
    assert jnp.allclose(got_log_marginal, log_marginal, atol=1e-8)
    assert jnp.allclose(got_mean, mean, atol=1e-8)
    assert jnp.allclose(got_var, jnp.diag(cov), atol=1e-8)


def test_a_record_that_starts_after_the_date_is_seeded_there():
    late = TIMES[TIMES > DATE]
    prior = pss.MarkovGPPrior(KERNEL, late, obs_noise_floor=0.0)
    K = _gram(late, late) + NOISE * jnp.eye(late.shape[0])
    want = dist.MultivariateNormal(0.0, K).log_prob(Y[-3:])
    assert jnp.allclose(prior.log_marginal(Y[-3:], NOISE), want, atol=1e-8)


def test_joint_draws_cross_the_date():
    prior = pss.MarkovGPPrior(KERNEL, TIMES, obs_noise_floor=0.0)
    draws = prior.condition(Y, NOISE).sample(jr.key(0), 20_000, T_STAR)
    _, mean, cov = _dense(Y, NOISE, T_STAR)
    # Largest Monte Carlo error 1.5 sqrt(2 / 20000) = 0.015 on a variance; 4 of them
    assert jnp.allclose(draws.mean(0), mean, atol=0.04)
    assert jnp.allclose(jnp.cov(draws.T), cov, atol=0.06)


def test_whitened_innovations_give_the_law_of_the_path():
    prior = pss.MarkovGPPrior(KERNEL, TIMES)
    # The path is linear in the innovations: its matrix A has A A^T = K
    n = TIMES.shape[0]
    basis = jnp.eye(n).reshape(n, n, 1)
    A = pss.markov_gp_from_innovations(prior, basis).T
    assert jnp.allclose(A @ A.T, _gram(TIMES, TIMES), atol=1e-5)


def test_one_setting_on_both_sides_is_the_plain_kernel():
    same = pss.ChangePointSDE((CALM, CALM), change_points=jnp.array([DATE]))
    y = jnp.array([1.0, 0.0, 2.0, 5.0, 3.0, 1.0])
    strategy = pss.LaplaceMarkovInference(max_iter=30)

    @eqx.filter_jit
    def predict(kernel):
        prior = pss.MarkovGPPrior(kernel, TIMES)
        return strategy.fit(prior, PoissonLikelihood(), y).predict(T_STAR)

    for got, want in zip(predict(same), predict(CALM), strict=True):
        assert jnp.allclose(got, want, atol=1e-6)


def test_the_weighted_and_the_shared_priors_take_it():
    weights = jnp.ones((1, 1))
    weighted = pss.WeightedMarkovGPPrior((KERNEL,), TIMES, weights)
    want, _, _ = _dense(Y, NOISE, T_STAR)
    assert jnp.allclose(weighted.log_marginal(Y[:, None], NOISE), want, atol=1e-6)

    model = pss.SharedPlusSiteMarkovGPPrior(
        KERNEL, CALM, TIMES, jnp.ones((TIMES.shape[0], 2), dtype=bool)
    )
    y = jnp.stack([Y, -Y], axis=1)
    shared, site = (
        _gram(TIMES, TIMES),
        CALM.variance * jnp.exp(-jnp.abs(TIMES[:, None] - TIMES) / CALM.lengthscale),
    )
    K = jnp.kron(shared, jnp.ones((2, 2))) + jnp.kron(site, jnp.eye(2))
    K = K + NOISE * jnp.eye(K.shape[0])
    want = dist.MultivariateNormal(0.0, K).log_prob(y.reshape(-1))
    assert jnp.allclose(model.log_marginal(y, NOISE), want, atol=1e-6)


def test_the_date_has_a_gradient():
    @eqx.filter_jit
    def log_marginal(date):
        kernel = pss.ChangePointSDE((CALM, ROUGH), change_points=date[None])
        return pss.MarkovGPPrior(kernel, TIMES).log_marginal(Y, NOISE)

    date, h = jnp.asarray(DATE), 1e-5
    slope = (log_marginal(date + h) - log_marginal(date - h)) / (2 * h)
    # Central differences: O(h^2) plus round-off 1e-16 / h
    assert jnp.allclose(jax.grad(log_marginal)(date), slope, atol=1e-6)


def test_paths_that_need_the_lag_alone_raise():
    prior = pss.MarkovGPPrior(KERNEL, TIMES)
    with pytest.raises(ValueError, match="not stationary"):
        prior.log_prob(Y)
    with pytest.raises(ValueError, match="stationary"):
        pss.SpaceTimeMarkovGPPrior(
            KERNEL, lambda s: s, 1.0, TIMES, jnp.zeros((6, 1, 1))
        )
    with pytest.raises((ValueError, NotImplementedError)):
        pss.SparseMarkovGPPrior(KERNEL, TIMES[::2]).inducing_operator()
    with pytest.raises((ValueError, NotImplementedError)):
        pss.InducingStatesPrior(KERNEL, TIMES[::2])
    with pytest.raises(NotImplementedError):
        pss.WindowedMarkovGPPrior(KERNEL, TIMES[:-1], TIMES[1:]).log_marginal(
            Y[1:], NOISE
        )


def test_a_float32_site_fit_predicts_at_float64_times():
    kernel = pss.MaternSDE(jnp.float32(1.0), jnp.float32(1.0), order=0)
    prior = pss.MarkovGPPrior(kernel, TIMES.astype(jnp.float32))
    y = jnp.asarray([1.0, 0.0, 2.0, 5.0, 3.0, 1.0], jnp.float32)
    strategy = pss.LaplaceMarkovInference(max_iter=20, tol=1e-4)

    @eqx.filter_jit
    def predict(t_star):
        return strategy.fit(prior, PoissonLikelihood(), y).predict(t_star)

    mean, _ = predict(jnp.asarray([0.5, 1.5], jnp.float64))
    assert mean.dtype == jnp.float32
