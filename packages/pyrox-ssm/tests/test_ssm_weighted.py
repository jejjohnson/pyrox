"""Known mixtures of Markov GPs against the dense Gaussian of the outputs."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from gaussx_infer import sde_autocovariance
from pyrox_ssm import (
    IntegratedWienerSDE,
    MarkovGPPrior,
    MaternSDE,
    WeightedMarkovGPPrior,
    weighted_markov_gp_factor,
)
from ssm_reference import assert_moments


TIMES = jnp.array([0.0, 0.3, 0.7, 1.6, 2.0, 2.9])
# State sizes 2, 1 and 3
KERNELS = (
    MaternSDE(1.3, 0.8, order=1),
    MaternSDE(0.4, 2.0, order=0),
    MaternSDE(0.9, 1.1, order=2),
)
NOISE = jnp.array([0.1, 0.3])
T_STAR = jnp.array([2.4, -0.5, 0.7, 3.5])  # unsorted, one before, one on a reading
MASK = jnp.array([[1, 1], [0, 1], [1, 0], [0, 0], [1, 1], [1, 1]], dtype=bool)


def _weights(t):
    """Two outputs that mix the three GPs, changing with time: (T, 2, 3)."""
    ones = jnp.ones_like(t)
    rows = [[jnp.cos(t), 0.5 * ones, jnp.sin(t)], [0.2 * t, -ones, 0.7 * ones]]
    return jnp.moveaxis(jnp.array(rows), -1, 0)


def _mean(t):
    return jnp.stack([0.5 + 0.2 * t, -0.3 * t], axis=-1)


Y = _mean(TIMES) + jr.normal(jr.key(0), (6, 2))


def _latent_gram(a, b):
    """Cov[g_i(a), g_j(b)] over all pairs: (A, 3, B, 3)."""
    lags = jnp.abs(a[:, None] - b[None])
    blocks = [sde_autocovariance(k, lags.ravel()).reshape(lags.shape) for k in KERNELS]
    return jnp.einsum("jab,jk->ajbk", jnp.stack(blocks), jnp.eye(3))


@eqx.filter_jit
def _dense(t_star):
    """Evidence of the observed entries, and moments of the GPs at ``t_star``."""
    seen = np.flatnonzero(MASK)
    C = _weights(TIMES)
    # Rows of the outputs over (time, GP): one block per time
    to_y = jnp.einsum("tmj,tu->tmuj", C, jnp.eye(6)).reshape(12, 18)[seen]
    noise = jnp.diag(jnp.tile(NOISE, 6)[seen])
    S = to_y @ _latent_gram(TIMES, TIMES).reshape(18, 18) @ to_y.T + noise
    residual = (Y - _mean(TIMES)).ravel()[seen]
    n = t_star.shape[0]
    cross = _latent_gram(t_star, TIMES).reshape(3 * n, 18) @ to_y.T
    gain = jnp.linalg.solve(S, cross.T).T
    cov = _latent_gram(t_star, t_star).reshape(3 * n, 3 * n) - gain @ cross.T
    evidence = dist.MultivariateNormal(jnp.zeros(S.shape[0]), S).log_prob(residual)
    return evidence, gain @ residual, cov


@pytest.fixture(scope="module")
def cond():
    prior = WeightedMarkovGPPrior(KERNELS, TIMES, _weights(TIMES), mean_fn=_mean)
    return prior.condition(jnp.where(MASK, Y, jnp.nan), NOISE, mask=MASK)


def test_evidence_is_that_of_the_dense_gaussian(cond):
    evidence, _, _ = _dense(TIMES)
    got = eqx.filter_jit(cond.prior.log_marginal)(cond.y, NOISE, mask=MASK)
    assert jnp.allclose(got, evidence, atol=1e-10)


def test_predictions_are_those_of_the_dense_gaussian(cond):
    _, mean, cov = _dense(T_STAR)
    g_mean, g_var = eqx.filter_jit(cond.predict_latents)(T_STAR)
    assert jnp.allclose(g_mean, mean.reshape(4, 3), atol=1e-10)
    assert jnp.allclose(g_var, jnp.diag(cov).reshape(4, 3), atol=1e-10)

    # The outputs, at the weights of the test times
    C = _weights(T_STAR)
    blocks = jnp.einsum("sisj->sij", cov.reshape(4, 3, 4, 3))
    f_mean, f_var = eqx.filter_jit(cond.predict)(T_STAR, C)
    assert jnp.allclose(f_mean, jnp.einsum("smj,sj->sm", C, mean.reshape(4, 3)))
    assert jnp.allclose(f_var, jnp.einsum("smi,sij,smj->sm", C, blocks, C))


def test_draws_have_the_joint_law_of_the_gps(cond):
    _, mean, cov = _dense(T_STAR)
    draws = eqx.filter_jit(cond.sample)(jr.key(1), 20_000, T_STAR)
    assert_moments(draws.reshape(20_000, -1), mean, cov)


def test_draws_on_the_grid_need_no_test_times(cond):
    _, mean, cov = _dense(TIMES)
    draws = eqx.filter_jit(cond.sample)(jr.key(2), 20_000)
    assert_moments(draws.reshape(20_000, -1), mean, cov)


def test_one_gp_with_weight_one_is_a_markov_gp():
    y, noise = Y[:, 0], jnp.asarray(0.1)
    one = WeightedMarkovGPPrior(
        KERNELS[:1], TIMES, jnp.ones((1, 1)), mean_fn=lambda t: _mean(t)[:, :1]
    )
    markov = MarkovGPPrior(KERNELS[0], TIMES, mean_fn=lambda t: _mean(t)[:, 0])
    got, want = one.condition(y[:, None], noise), markov.condition(y, noise)
    assert jnp.allclose(
        one.log_marginal(y[:, None], noise), markov.log_marginal(y, noise), atol=1e-10
    )
    for a, b in zip(got.predict(T_STAR), want.predict(T_STAR), strict=True):
        assert jnp.allclose(a[:, 0], b, atol=1e-10)
    _, var = got.predict(T_STAR)
    _, noisy = got.predict(T_STAR, include_noise=True)
    assert jnp.allclose(noisy, var + 0.1)


def test_gradient_with_nan_placeholders_is_finite():
    def loss(ell):
        kernels = (MaternSDE(1.3, ell, order=1), *KERNELS[1:])
        prior = WeightedMarkovGPPrior(kernels, TIMES, _weights(TIMES))
        return prior.log_marginal(jnp.where(MASK, Y, jnp.nan), NOISE, mask=MASK)

    slope = eqx.filter_jit(jax.value_and_grad(loss))
    h = 1e-5
    finite = (slope(0.8 + h)[0] - slope(0.8 - h)[0]) / (2 * h)
    assert jnp.allclose(slope(0.8)[1], finite, rtol=1e-6)


def test_factor_adds_the_log_marginal():
    prior = WeightedMarkovGPPrior(KERNELS, TIMES, _weights(TIMES))
    model = lambda: weighted_markov_gp_factor("y", prior, Y, NOISE, mask=MASK)
    density, _ = numpyro.infer.util.log_density(model, (), {}, {})
    assert jnp.allclose(density, prior.log_marginal(Y, NOISE, mask=MASK))


def test_what_has_no_answer_raises(cond):
    with pytest.raises(ValueError, match="at least one kernel"):
        WeightedMarkovGPPrior((), TIMES, jnp.ones((1, 0)))
    with pytest.raises(ValueError, match="weights must have shape"):
        WeightedMarkovGPPrior(KERNELS, TIMES, jnp.ones((5, 2, 3)))
    with pytest.raises(ValueError, match="strictly increasing"):
        WeightedMarkovGPPrior(KERNELS, TIMES[::-1], jnp.ones((2, 3)))
    with pytest.raises(ValueError, match="noise_var must be"):
        cond.prior.as_lgssm(jnp.ones(3))
    with pytest.raises(ValueError, match="y must have shape"):
        cond.prior.condition(Y[:3], NOISE)
    with pytest.raises(ValueError, match="mask must have shape"):
        cond.prior.condition(Y, NOISE, mask=jnp.ones(3, dtype=bool))
    with pytest.raises(ValueError, match="predict needs weights="):
        cond.predict(T_STAR)
    with pytest.raises(ValueError, match="one shared noise variance"):
        cond.predict(T_STAR, _weights(T_STAR), include_noise=True)
    prior = WeightedMarkovGPPrior((IntegratedWienerSDE(0.5),), TIMES, jnp.ones((2, 1)))
    with pytest.raises(RuntimeError, match="cannot backcast"):
        prior.condition(Y, NOISE).predict_latents(T_STAR)
