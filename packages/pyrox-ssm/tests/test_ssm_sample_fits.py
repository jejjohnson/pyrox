"""``sample`` on the fitted models: non-Gaussian, sparse, ragged, windowed,
shared-plus-site and nonlinear (#795).

Sample moments are checked within 7 standard errors, as in
``test_ssm_sample_paths``. The references are dense Gaussian conditionals from
the closed-form Matérn-3/2 Gram, so a draw of independent times fails them.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import pytest
from pyrox.likelihoods import GaussianLikelihood
from pyrox_ssm import (
    InducingStatesPrior,
    IntegratedWienerSDE,
    LaplaceMarkovInference,
    LinearGaussianSSMPrior,
    MarkovGPPrior,
    MarkovGPSitesPrior,
    MaternSDE,
    NonlinearGaussianSSMPrior,
    SharedPlusSiteMarkovGPPrior,
    SparseMarkovGPPrior,
    WindowedMarkovGPPrior,
)
from ssm_reference import (
    FullRankGuide,
    PoissonLikelihood,
    assert_moments,
    matern_kernel,
)


jax.config.update("jax_enable_x64", True)

S = 20_000
VARIANCE, LENGTHSCALE, NOISE = 1.3, 0.8, 0.05
KERNEL = MaternSDE(VARIANCE, LENGTHSCALE, order=1)
TIMES = jnp.array([0.0, 0.4, 1.1, 1.5, 2.6, 3.0])
Y = jnp.array([0.2, 0.5, -0.1, jnp.nan, 0.4, 0.1])
MASK = ~jnp.isnan(Y)
# Out of order, with a repeat, a training time, two times in one gap, and
# times before and after the record
T_STAR = jnp.array([2.2, -0.3, 0.4, 1.9, 1.9, 3.5])


# One compiled program per model instead of one per operation
_sample = eqx.filter_jit(lambda cond, *args: cond.sample(*args))
_predict = eqx.filter_jit(lambda cond, t_star: cond.predict(t_star))


@eqx.filter_jit
def _condition(prior, *args, **kwargs):
    return prior.condition(*args, **kwargs)


def _mean(t):
    return 0.3 * t - 0.2


def _k(a, b, variance=VARIANCE, lengthscale=LENGTHSCALE):
    return matern_kernel(a[:, None], b[:, None], variance, lengthscale, nu=1.5)


def _conditional(K_ss, K_so, K_oo, noise, residual):
    gain = jnp.linalg.solve(K_oo + jnp.diag(noise), K_so.T).T
    return gain @ residual, K_ss - gain @ K_so.T


def _exact(t_obs, y_obs, noise, t_star):
    mean, cov = _conditional(
        _k(t_star, t_star),
        _k(t_star, t_obs),
        _k(t_obs, t_obs),
        noise,
        y_obs - _mean(t_obs),
    )
    return _mean(t_star) + mean, cov


@pytest.mark.parametrize("t_star", [T_STAR, None])
def test_non_gaussian_draws_follow_the_fitted_sites(t_star):
    prior = MarkovGPPrior(KERNEL, TIMES, mean_fn=_mean)
    y = jnp.array([1.0, 3.0, 0.0, jnp.nan, 2.0, 1.0])
    cond = eqx.filter_jit(prior.condition_nongauss)(
        PoissonLikelihood(), y, strategy=LaplaceMarkovInference(), mask=MASK
    )
    at = TIMES if t_star is None else t_star
    precision = cond.site_nat2[MASK]
    mean, cov = _exact(TIMES[MASK], cond.site_nat1[MASK] / precision, 1 / precision, at)
    assert_moments(_sample(cond, jr.key(0), S, t_star), mean, cov)
    if t_star is not None:
        fitted_mean, fitted_var = _predict(cond, at)
        assert jnp.allclose(fitted_mean, mean, atol=1e-10)
        assert jnp.allclose(fitted_var, jnp.diag(cov), atol=1e-10)


def test_inducing_state_draws_have_the_exact_joint_law_with_a_state_per_reading():
    prior = InducingStatesPrior(KERNEL, TIMES, mean_fn=_mean)
    cond = _condition(prior, GaussianLikelihood(NOISE), TIMES, Y, mask=MASK)
    noise = jnp.full(int(MASK.sum()), NOISE)
    mean, cov = _exact(TIMES[MASK], Y[MASK], noise, T_STAR)
    assert_moments(_sample(cond, jr.key(1), T_STAR, S), mean, cov)


def test_inducing_state_draws_match_predict_with_few_states():
    prior = InducingStatesPrior(KERNEL, jnp.array([0.0, 1.4, 3.0]), mean_fn=_mean)
    cond = _condition(prior, GaussianLikelihood(NOISE), TIMES, Y, mask=MASK)
    draws = _sample(cond, jr.key(2), T_STAR, S)
    mean, var = _predict(cond, T_STAR)
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 7 * jnp.sqrt(var / S))
    assert jnp.all(jnp.abs(draws.var(0) - var) < 7 * var * jnp.sqrt(2 / S))
    # The repeated time has one value, not two
    assert jnp.allclose(draws[:, 3], draws[:, 4], atol=1e-6)


def test_sparse_draws_have_the_joint_covariance_of_the_guide():
    prior = SparseMarkovGPPrior(KERNEL, jnp.array([0.0, 1.0, 2.0, 3.0]), mean_fn=_mean)
    root = jnp.tril(0.2 * jr.normal(jr.key(3), (4, 4))) + 0.3 * jnp.eye(4)
    guide = FullRankGuide(jnp.array([0.2, -0.5, 1.0, 0.1]), root)
    draws = _sample(prior.condition(guide), jr.key(4), T_STAR, S)
    K_zz = prior.inducing_operator().as_matrix()
    K_sz = _k(T_STAR, prior.Z)
    A = jnp.linalg.solve(K_zz, K_sz.T).T
    cov = _k(T_STAR, T_STAR) - A @ K_sz.T + A @ root @ root.T @ A.T
    assert_moments(draws, _mean(T_STAR) + A @ guide.mean, cov)


def test_every_site_has_its_own_joint_law():
    times = jnp.stack([TIMES, TIMES + 0.2])
    y = jnp.stack([Y, -Y])
    prior = MarkovGPSitesPrior(
        KERNEL, times, mask=jnp.stack([MASK, MASK]), mean_fn=_mean
    )
    cond = _condition(prior, y, jnp.asarray(NOISE))
    draws = _sample(cond, jr.key(5), S, T_STAR)
    assert draws.shape == (S, 2, T_STAR.shape[0])
    noise = jnp.full(int(MASK.sum()), NOISE)
    for s in range(2):
        mean, cov = _exact(times[s][MASK], y[s][MASK], noise, T_STAR)
        assert_moments(draws[:, s], mean, cov)
    # Two sites are independent given the hyperparameters
    corr = jnp.corrcoef(draws[:, 0, 0], draws[:, 1, 0])[0, 1]
    assert abs(corr) < 7 / jnp.sqrt(S)
    assert _sample(cond, jr.key(5), 2).shape == (2, *times.shape)


def test_shared_and_site_draws_belong_together():
    site = MaternSDE(0.6, 2.0, order=1)
    mask = jnp.stack([MASK, jnp.ones(6, bool).at[1].set(False)], axis=1)
    y = jnp.stack([Y, jnp.cos(TIMES)], axis=1)
    model = SharedPlusSiteMarkovGPPrior(KERNEL, site, TIMES, mask)
    g, h = _sample(model.condition(y, jnp.asarray(NOISE)), jr.key(6), S, T_STAR)
    assert h.shape == (S, 6, 2)
    # Stacked (g, h_1, h_2) at three test times, against the dense Gaussian
    at = T_STAR[:3]
    rows, cols = jnp.nonzero(mask)
    t_obs = TIMES[rows]
    zero = jnp.zeros((3, 3))
    K_h = _k(at, at, 0.6, 2.0)
    K_ss = jnp.block([[_k(at, at), zero, zero], [zero, K_h, zero], [zero, zero, K_h]])
    K_so = jnp.concatenate(
        [_k(at, t_obs)] + [_k(at, t_obs, 0.6, 2.0) * (cols == s) for s in range(2)]
    )
    same = cols[:, None] == cols[None]
    K_oo = _k(t_obs, t_obs) + _k(t_obs, t_obs, 0.6, 2.0) * same
    noise = jnp.full(t_obs.shape, NOISE)
    mean, cov = _conditional(K_ss, K_so, K_oo, noise, y[rows, cols])
    draws = jnp.concatenate([g[:, :3], h[:, :3, 0], h[:, :3, 1]], axis=1)
    assert_moments(draws, mean, cov)


def test_shared_draws_on_the_grid_need_no_test_times():
    model = SharedPlusSiteMarkovGPPrior(KERNEL, KERNEL, TIMES, jnp.ones((6, 2), bool))
    cond = model.condition(jnp.zeros((6, 2)), jnp.asarray(NOISE))
    g, h = _sample(cond, jr.key(7), 3)
    assert g.shape == (3, 6) and h.shape == (3, 6, 2)
    with pytest.raises(ValueError, match="1-D"):
        cond.sample(jr.key(7), 3, jnp.zeros((2, 2)))


def test_windowed_draws_keep_the_readings():
    """With almost no noise, the average of every draw over a window is its reading."""
    # The second window opens with the first, the case RTS sampling fails on
    starts, ends = jnp.array([0.0, 0.0]), jnp.array([1.0, 2.0])
    y, sensor = jnp.array([0.3, -0.4]), jnp.array([0, 1])
    prior = WindowedMarkovGPPrior(KERNEL, starts, ends, sensor=sensor, mean_fn=_mean)
    cond = _condition(prior, y, jnp.full(2, 1e-10))
    # Midpoints of 100 cells per window, error O(1/50²)
    cells = (jnp.arange(100) + 0.5) / 100
    draws = _sample(cond, jr.key(12), jnp.concatenate([cells, 2 * cells]), 3)
    averages = draws.reshape(3, 2, 100).mean(axis=-1)
    assert jnp.allclose(averages, y, atol=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize("kernel", [KERNEL, IntegratedWienerSDE(0.4, P_0=jnp.eye(2))])
def test_the_average_of_a_windowed_draw_has_the_law_of_the_average(kernel):
    # Two sensors whose windows open together: the case RTS sampling fails on
    starts, ends = jnp.array([0.0, 0.0, 1.0, 2.0]), jnp.array([1.0, 2.0, 2.0, 3.0])
    y = jnp.array([0.3, jnp.nan, -0.4, 0.8])
    prior = WindowedMarkovGPPrior(
        kernel, starts, ends, sensor=jnp.array([0, 1, 0, 0]), mean_fn=_mean
    )
    cond = _condition(prior, y, jnp.asarray([0.02, 0.1]), mask=~jnp.isnan(y))
    # Midpoints of 40 cells of [1.5, 2.5], error O(1/40²) of a smooth path
    fine = 1.5 + (jnp.arange(40) + 0.5) / 40
    draws = _sample(cond, jr.key(8), fine, S)
    mean, var = _predict(cond, fine)
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 7 * jnp.sqrt(var / S))
    assert jnp.all(jnp.abs(draws.var(0) - var) < 7 * var * jnp.sqrt(2 / S))
    average = draws.mean(axis=1)
    mean, var = cond.predict_windows(jnp.array([1.5]), jnp.array([2.5]))
    assert abs(average.mean() - mean[0]) < 7 * jnp.sqrt(var[0] / S) + 1e-3
    assert abs(average.var() - var[0]) < (7 * jnp.sqrt(2 / S) + 1e-3) * var[0]


@pytest.mark.parametrize(
    ("A", "Q", "P0"),
    [
        ([[0.9, 0.2], [-0.1, 0.8]], [[0.2, 0.05], [0.05, 0.1]], [[1.0, 0.2], [0.2, 1]]),
        # An AR(2) from a known start: its filtered covariances are singular
        ([[0.6, 0.3], [1.0, 0.0]], [[0.2, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]]),
    ],
)
def test_nonlinear_draws_are_the_linear_ones_for_affine_maps(A, Q, P0):
    A, Q, P0 = jnp.array(A), jnp.array(Q), jnp.array(P0)
    H, R, m0 = jnp.array([[1.0, 0.5]]), jnp.array([[0.3]]), jnp.array([0.3, -0.2])
    y = Y[:, None]
    linear = LinearGaussianSSMPrior(
        jnp.broadcast_to(A, (6, 2, 2)), H, jnp.broadcast_to(Q, (6, 2, 2)), R, m0, P0
    ).condition(y, mask=MASK)
    nonlinear = NonlinearGaussianSSMPrior(
        lambda x: A @ x, lambda x: H @ x, Q, R, m0, P0
    ).condition(y, mask=MASK)
    got, want = (_sample(c, jr.key(9), 5) for c in (nonlinear, linear))
    # Where a state is known exactly, its covariance is round-off, 1e-16, and the
    # draw is off by the root of that
    assert jnp.allclose(got, want, atol=1e-6)


def test_a_draw_at_a_reading_time_has_a_gradient():
    # A step of zero length: its conditional covariance is zero
    @eqx.filter_jit
    def total(lengthscale):
        kernel = MaternSDE(1.0, lengthscale, order=0)
        cond = MarkovGPPrior(kernel, TIMES).condition(Y, jnp.asarray(0.1), mask=MASK)
        return cond.sample(jr.key(3), 2, TIMES[1:4]).sum()

    x, h = jnp.asarray(0.8), 1e-5
    slope = (total(x + h) - total(x - h)) / (2 * h)
    # Central differences: O(h^2) plus round-off, 1e-8 / h through a root at zero
    assert jnp.allclose(jax.grad(total)(x), slope, atol=1e-2)


def test_nonlinear_draws_match_the_smoother():
    prior = NonlinearGaussianSSMPrior(
        lambda x: jnp.sin(2 * x),
        jnp.exp,
        0.1 * jnp.eye(1),
        0.2 * jnp.eye(1),
        jnp.zeros(1),
        jnp.eye(1),
    )
    cond = _condition(prior, Y[:, None], mask=MASK)
    draws = _sample(cond, jr.key(10), S)[..., 0]
    mean, var = cond.smoothed_means[:, 0], cond.smoothed_covs[:, 0, 0]
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 7 * jnp.sqrt(var / S))
    assert jnp.all(jnp.abs(draws.var(0) - var) < 7 * var * jnp.sqrt(2 / S))
