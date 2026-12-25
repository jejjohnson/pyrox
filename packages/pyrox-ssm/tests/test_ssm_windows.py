"""Tests for `WindowedMarkovGPPrior`, a Markov GP observed through averages.

The reference is the dense GP over the averages, whose Matérn-3/2 covariance
has a closed form.
"""

from __future__ import annotations

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from pyrox_ssm import (
    IntegratedWienerSDE,
    MarkovGPPrior,
    MaternSDE,
    WindowedMarkovGPPrior,
    windowed_markov_gp_factor,
)


THETA = jnp.array([1.3, 2.5])  # variance, lengthscale


def _sde(theta=THETA):
    return MaternSDE(theta[0], theta[1], order=1)


# Compiling a whole call is several times faster than running it op by op.
@eqx.filter_jit
def _log_marginal(prior, y, noise, mask=None):
    return prior.log_marginal(y, noise, mask=mask)


@eqx.filter_jit
def _as_lgssm(prior, noise, times=None):
    return prior.as_lgssm(noise, times)


@eqx.filter_jit
def _condition(prior, y, noise, mask=None):
    return prior.condition(y, noise, mask=mask)


@eqx.filter_jit
def _predict(cond, t):
    return cond.predict(t)


def _predict_windows(cond, starts, ends):
    return eqx.filter_jit(lambda cond: cond.predict_windows(starts, ends))(cond)


def _window_cov(theta, a, b, c, d):
    """Cov of the averages of a Matérn-3/2 over [a, b] and [c, d], in closed form."""
    lam = jnp.sqrt(3.0) / theta[1]

    def g(tau):
        r = jnp.abs(tau)
        return (
            2.0 * r / lam + (3.0 / lam**2 + r / lam) * jnp.exp(-lam * r) - 3.0 / lam**2
        )

    a, b = a[:, None], b[:, None]
    integral = g(b - c) + g(a - d) - g(b - d) - g(a - c)
    return theta[0] * integral / ((b - a) * (d - c))


@jax.jit
def _dense_log_marginal(theta, noise, a, b, y):
    cov = _window_cov(theta, a, b, a, b) + jnp.diag(noise)
    return dist.MultivariateNormal(jnp.zeros(y.shape), cov).log_prob(y)


@jax.jit
def _dense_posterior(noise, a, b, y, c, d):
    """Moments of the averages over [c, d]."""
    cov = _window_cov(THETA, a, b, a, b) + jnp.diag(noise)
    cross = _window_cov(THETA, c, d, a, b)
    prior = jnp.diagonal(_window_cov(THETA, c, d, c, d))
    gain = jnp.linalg.solve(cov, cross.T).T
    return gain @ y, prior - jnp.sum(gain * cross, axis=1)


@jax.jit
def _dense_at_times(noise, a, b, y, t):
    """Moments of the process at the times t."""
    lam = jnp.sqrt(3.0) / THETA[1]

    def g(x):  # ∫₀ˣ k(τ) dτ
        r = jnp.abs(x)
        area = 2.0 / lam - (2.0 / lam + r) * jnp.exp(-lam * r)
        return THETA[0] * jnp.sign(x) * area

    cross = (g(b - t[:, None]) - g(a - t[:, None])) / (b - a)
    cov = _window_cov(THETA, a, b, a, b) + jnp.diag(noise)
    gain = jnp.linalg.solve(cov, cross.T).T
    return gain @ y, THETA[0] - jnp.sum(gain * cross, axis=1)


def _contiguous():
    edges = np.arange(13.0)
    return edges[:-1], edges[1:], np.zeros(12, dtype=int)


def _daily_and_composite():
    """Twelve daily means and three 4-day composites that open with them."""
    a, b, s = _contiguous()
    c = np.arange(0.0, 12.0, 4.0)
    return np.r_[a, c], np.r_[b, c + 4.0], np.r_[s, np.ones(3, dtype=int)]


def _gaps():
    rng = np.random.default_rng(0)
    edges = np.sort(rng.uniform(0.0, 20.0, (2, 16)), axis=1)
    return edges[:, ::2].ravel(), edges[:, 1::2].ravel(), np.repeat([0, 1], 8)


CASES = {"contiguous": _contiguous, "two_sensors": _daily_and_composite, "gaps": _gaps}


@pytest.fixture(params=CASES)
def windows(request):
    a, b, s = CASES[request.param]()
    y = jr.normal(jr.key(1), a.shape)
    return a, b, s, y


def test_log_marginal_and_gradient_match_dense(windows):
    a, b, s, y = windows
    noise = jnp.array([0.1, 0.03])[: s.max() + 1]

    def chain(theta, noise):
        return WindowedMarkovGPPrior(_sde(theta), a, b, s).log_marginal(y, noise)

    def dense(theta, noise):
        return _dense_log_marginal(theta, noise[s], a, b, y)

    got, got_grad = jax.jit(jax.value_and_grad(chain, argnums=(0, 1)))(THETA, noise)
    want, want_grad = jax.jit(jax.value_and_grad(dense, argnums=(0, 1)))(THETA, noise)
    assert jnp.allclose(got, want, rtol=1e-8)
    for g, w in zip(got_grad, want_grad, strict=True):
        assert jnp.allclose(g, w, rtol=1e-8)


def test_predict_matches_dense(windows):
    a, b, s, y = windows
    noise = jnp.full(a.shape, 0.05)
    cond = _condition(WindowedMarkovGPPrior(_sde(), a, b, s), y, noise)
    # Unsorted, before, between, at an edge and after the windows.
    t = jnp.array([25.0, -1.0, 3.0, 4.0, 7.3])
    got, want = _predict(cond, t), _dense_at_times(noise, a, b, y, t)
    assert jnp.allclose(jnp.stack(got), jnp.stack(want), atol=1e-9)


def test_predict_windows_matches_dense(windows):
    a, b, s, y = windows
    noise = jnp.full(a.shape, 0.05)
    cond = _condition(WindowedMarkovGPPrior(_sde(), a, b, s), y, noise)
    # Overlapping, touching, one equal to an observed window, one far ahead.
    c = np.array([2.0, 0.0, 3.0, 1.5, 4.0, 22.0])
    d = np.array([3.0, 8.0, 5.0, 2.0, 9.5, 23.0])
    mean, var = _predict_windows(cond, c, d)
    want_mean, want_var = _dense_posterior(noise, a, b, y, c, d)
    assert jnp.allclose(mean, want_mean, atol=1e-9)
    assert jnp.allclose(var, want_var, atol=1e-9)


def _narrow_case():
    t = jnp.linspace(0.0, 10.0, 15)
    half = 0.5e-4 * THETA[1]
    windowed = WindowedMarkovGPPrior(_sde(), t - half, t + half)
    return windowed, MarkovGPPrior(_sde(), t), jnp.sin(t), jnp.asarray(0.1)


def test_narrow_windows_have_the_log_marginal_of_points():
    windowed, points, y, noise = _narrow_case()
    got, want = _log_marginal(windowed, y, noise), _log_marginal(points, y, noise)
    assert jnp.allclose(got, want, atol=1e-4)


def test_narrow_windows_predict_like_points():
    windowed, points, y, noise = _narrow_case()
    t_star = jnp.linspace(-1.0, 12.0, 9)
    got = _predict(_condition(windowed, y, noise), t_star)
    want = _predict(_condition(points, y, noise), t_star)
    assert jnp.allclose(jnp.stack(got), jnp.stack(want), atol=1e-4)


def test_order_of_the_windows_does_not_matter():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    order = np.random.default_rng(0).permutation(a.size)
    noise = jnp.array([0.1, 0.02])
    first = _log_marginal(WindowedMarkovGPPrior(_sde(), a, b, s), y, noise)
    second = _log_marginal(
        WindowedMarkovGPPrior(_sde(), a[order], b[order], s[order]), y[order], noise
    )
    assert jnp.allclose(first, second, rtol=1e-12)


def _masked_case():
    a, b, s = _daily_and_composite()
    keep = np.ones(a.size, dtype=bool)
    keep[[2, 3, 13]] = False
    return a, b, s, jr.normal(jr.key(1), a.shape), keep, jnp.array([0.1, 0.02])


def test_mask_equals_dropping_the_windows():
    a, b, s, y, keep, noise = _masked_case()
    y_nan = jnp.where(keep, y, jnp.nan)

    def masked(theta):
        prior = WindowedMarkovGPPrior(_sde(theta), a, b, s)
        return _log_marginal(prior, y_nan, noise, mask=keep)

    value, grad = jax.jit(jax.value_and_grad(masked))(THETA)
    want = _dense_log_marginal(THETA, noise[s][keep], a[keep], b[keep], y[keep])
    assert jnp.allclose(value, want, rtol=1e-10)
    assert jnp.isfinite(grad).all()


def test_predict_with_a_mask_equals_dropping_the_windows():
    a, b, s, y, keep, noise = _masked_case()
    y_nan = jnp.where(keep, y, jnp.nan)
    t = jnp.linspace(0.0, 12.0, 7)
    prior = WindowedMarkovGPPrior(_sde(), a, b, s)
    got = _predict(_condition(prior, y_nan, noise, mask=keep), t)
    want = _dense_at_times(noise[s][keep], a[keep], b[keep], y[keep], t)
    assert jnp.allclose(jnp.stack(got), jnp.stack(want), atol=1e-9)


def _linear_plus_cycle(t):
    return 0.3 * t + jnp.sin(t)


def _average_of_mean(a, b):
    return 0.15 * (a + b) - (jnp.cos(b) - jnp.cos(a)) / (b - a)


def _record_with_a_mean():
    """The windows, a zero-mean record, and the posterior of that record plus a mean."""
    a, b, s = _contiguous()
    y = jr.normal(jr.key(1), a.shape)
    prior = WindowedMarkovGPPrior(_sde(), a, b, s, mean_fn=_linear_plus_cycle)
    noise = jnp.full(a.shape, 0.1)
    return a, b, y, noise, _condition(prior, y + _average_of_mean(a, b), noise)


def test_mean_function_is_averaged():
    a, b, y, noise, cond = _record_with_a_mean()
    want = _dense_log_marginal(THETA, noise, a, b, y)
    assert jnp.allclose(cond.log_marginal, want, rtol=1e-10)
    t = jnp.array([0.5, 14.0])
    want = _dense_at_times(noise, a, b, y, t)[0] + _linear_plus_cycle(t)
    assert jnp.allclose(_predict(cond, t)[0], want, atol=1e-9)


def test_mean_function_in_predicted_windows():
    a, b, y, noise, cond = _record_with_a_mean()
    c, d = np.array([1.0, 2.0]), np.array([4.0, 6.0])
    want = _dense_posterior(noise, a, b, y, c, d)[0] + _average_of_mean(c, d)
    assert jnp.allclose(_predict_windows(cond, c, d)[0], want, atol=1e-9)


def test_noise_per_sensor_and_per_window():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    prior = WindowedMarkovGPPrior(_sde(), a, b, s)
    per_sensor = jnp.array([0.1, 0.02])
    assert _log_marginal(prior, y, per_sensor) == _log_marginal(prior, y, per_sensor[s])
    with pytest.raises(ValueError, match="noise_var"):
        _log_marginal(prior, y, jnp.ones(3))


def test_as_lgssm_with_the_observations_on_its_steps():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    prior = WindowedMarkovGPPrior(_sde(), a, b, s)
    want = _log_marginal(prior, y, 0.1)
    assert _as_lgssm(prior, 0.1).n_steps == 13  # one per unique edge
    times = jnp.array([0.5, 4.0])
    grid, mask = prior.observations_on_steps(y, times=times)
    assert int(mask.sum()) == a.size
    got = eqx.filter_jit(lambda p: p.log_marginal(grid, mask=mask))(
        _as_lgssm(prior, 0.1, times)
    )
    assert jnp.allclose(got, want, rtol=1e-10)


def test_edges_equal_up_to_rounding_are_one_time():
    step = 0.1
    a = np.arange(10) * step
    b = np.r_[np.cumsum(np.full(10, step))]  # 0.30000000000000004 against 0.3
    assert (b[:-1] != a[1:]).any()
    prior = WindowedMarkovGPPrior(_sde(), a, b)
    assert _as_lgssm(prior, 0.1).n_steps == 11


@pytest.mark.parametrize(
    ("starts", "ends", "sensor", "match"),
    [
        ([0.0, 0.5], [1.0, 2.0], [0, 0], "overlap"),
        ([0.0, 1.0], [1.0, 1.0], [0, 0], "end after it starts"),
        ([0.0, 1.0], [1.0, np.nan], [0, 0], "finite"),
        ([0.0, 1.0], [1.0, 2.0], [0, -1], "sensor"),
        ([0.0, 1.0], [1.0, 2.0], [0.0, 1.0], "sensor"),
        ([0.0, 1.0], [1.0, 2.0], [0], "sensor"),
        ([0.0, 1.0], [1.0], None, "same non-zero length"),
    ],
)
def test_bad_windows_raise(starts, ends, sensor, match):
    sensor = None if sensor is None else np.array(sensor)
    with pytest.raises(ValueError, match=match):
        WindowedMarkovGPPrior(_sde(), np.array(starts), np.array(ends), sensor)


def test_traced_windows_raise():
    a, b, s = _contiguous()
    with pytest.raises(ValueError, match="concrete"):
        jax.jit(lambda x: WindowedMarkovGPPrior(_sde(), x, b, s).starts)(a)


def test_parallel_matches_dense():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    noise = jnp.full(a.shape, 0.1)
    cond = _condition(WindowedMarkovGPPrior(_sde(), a, b, s, parallel=True), y, noise)
    want = _dense_log_marginal(THETA, noise, a, b, y)
    assert jnp.allclose(cond.log_marginal, want, rtol=1e-10)
    t = jnp.linspace(-1.0, 14.0, 6)
    got, want = _predict(cond, t), _dense_at_times(noise, a, b, y, t)
    assert jnp.allclose(jnp.stack(got), jnp.stack(want), atol=1e-9)


def test_jit_and_vmap():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    thetas = jnp.array([[1.0, 2.0], [0.5, 4.0]])

    def log_marginal(theta):
        return WindowedMarkovGPPrior(_sde(theta), a, b, s).log_marginal(y, 0.1)

    want = jnp.stack([jax.jit(log_marginal)(theta) for theta in thetas])
    assert jnp.allclose(jax.jit(jax.vmap(log_marginal))(thetas), want, rtol=1e-10)


def test_float32_stays_float32():
    a, b, s = _daily_and_composite()
    a, b = a.astype(np.float32), b.astype(np.float32)
    y = jr.normal(jr.key(1), a.shape, dtype=jnp.float32)
    sde = _sde(THETA.astype(jnp.float32))
    cond = _condition(WindowedMarkovGPPrior(sde, a, b, s), y, jnp.float32(0.1))
    mean, var = _predict(cond, jnp.array([1.0], dtype=jnp.float32))
    assert {cond.log_marginal.dtype, mean.dtype, var.dtype} == {jnp.dtype("float32")}


def test_windows_too_narrow_for_the_dtype_raise():
    """Epoch seconds in float32: the edges of a one-minute window are equal."""
    a = 1.7e9 + 60.0 * np.arange(4)
    with jax.enable_x64(False), pytest.raises(ValueError, match="nearer origin"):
        WindowedMarkovGPPrior(_sde(), a, a + 60.0)
    days = 20000 + np.arange(4, dtype=np.float32)
    cond = _condition(WindowedMarkovGPPrior(_sde(), days, days + 1), jnp.ones(4), 0.1)
    with pytest.raises(ValueError, match="nearer origin"):
        cond.predict_windows(np.array([20001.3]), np.array([20001.3005]))


def test_close_edges_of_many_sensors_stay_apart():
    """Eight sensors staggered by a few float32 spacings keep their own steps."""
    offsets = np.arange(8, dtype=np.float32) * np.float32(0.018)
    a = (np.float32(20000) + np.arange(3, dtype=np.float32)[:, None] + offsets).ravel()
    sensor = np.tile(np.arange(8), 3)
    prior = WindowedMarkovGPPrior(_sde(), a, a + np.float32(1), sensor)
    assert _as_lgssm(prior, 0.1).n_steps == np.unique(np.r_[a, a + np.float32(1)]).size


def test_non_stationary_kernel_does_not_go_back():
    a = np.arange(3.0)
    sde = IntegratedWienerSDE(diffusion=1.0, P_0=jnp.eye(2))
    cond = _condition(WindowedMarkovGPPrior(sde, a, a + 1), jnp.ones(3), 0.1)
    with pytest.raises(Exception, match="before the first"):
        _predict(cond, jnp.array([-1.0]))


def test_non_stationary_kernel():
    """A trend with a finite initial covariance recovers a line from its averages."""
    a = np.arange(10.0)
    sde = IntegratedWienerSDE(diffusion=1e-4, P_0=100.0 * jnp.eye(2))
    cond = _condition(WindowedMarkovGPPrior(sde, a, a + 1), 2.0 * (a + 0.5), 1e-4)
    mean, var = _predict(cond, jnp.array([0.0, 5.2, 11.0]))
    assert jnp.allclose(mean, jnp.array([0.0, 10.4, 22.0]), atol=1e-2)
    assert (var > 0).all()


def _model(a, b, s, y):
    ell = numpyro.sample("lengthscale", dist.LogNormal(1.0, 0.5))
    noise = numpyro.sample("noise", dist.HalfNormal(0.3).expand([2]))
    prior = WindowedMarkovGPPrior(MaternSDE(1.0, ell, order=1), a, b, s)
    windowed_markov_gp_factor("y", prior, y, noise)


def test_factor_registers_the_log_marginal():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)

    @jax.jit
    def run(y):
        trace = handlers.trace(handlers.seed(_model, 0)).get_trace(a, b, s, y)
        assert set(trace) == {"lengthscale", "noise", "y"}
        values = trace["lengthscale"]["value"], trace["noise"]["value"]
        return *values, trace["y"]["fn"].log_factor

    lengthscale, noise, got = run(y)
    prior = WindowedMarkovGPPrior(MaternSDE(1.0, lengthscale, order=1), a, b, s)
    assert jnp.allclose(got, _log_marginal(prior, y, noise))


@pytest.mark.integration
def test_factor_under_svi():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    guide = AutoNormal(_model)
    svi = SVI(_model, guide, numpyro.optim.Adam(0.01), Trace_ELBO())
    result = svi.run(jr.key(0), 20, a, b, s, y, progress_bar=False)
    assert jnp.isfinite(result.losses).all()


@pytest.mark.integration
def test_factor_under_mcmc():
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    mcmc = MCMC(NUTS(_model), num_warmup=20, num_samples=20, progress_bar=False)
    mcmc.run(jr.key(0), a, b, s, y)
    assert all(jnp.isfinite(x).all() for x in mcmc.get_samples().values())


def test_why_the_smoother_is_not_rts():
    """Windows that open together make the predicted covariance singular."""
    a, b, s = _daily_and_composite()
    y = jr.normal(jr.key(1), a.shape)
    prior = WindowedMarkovGPPrior(_sde(), a, b, s)
    lgssm = _as_lgssm(prior, 0.1)
    grid, mask = prior.observations_on_steps(y)
    state = lgssm.filter(grid, mask=mask)
    means, _ = gaussx_infer.rts_smoother(state, lgssm.transition)
    assert not jnp.isfinite(means).all()
