"""`surrogate_fit`: what it fits, what it returns, and BayesOpt on top of it."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpy as np
import numpyro.distributions as dist
import pytest
from pyrox_gp import (
    RBF,
    GPPrior,
    Linear,
    Matern,
    SurrogateGP,
    _surrogate,
    dimension_scaled_lengthscale_prior,
    surrogate_fit,
)


def _runs(n: int = 12):
    X = jnp.linspace(0.0, 2.0, n)[:, None]
    return X, jnp.sin(3.0 * X[:, 0])


def test_the_fit_interpolates_a_smooth_function() -> None:
    X, y = _runs()
    surrogate = surrogate_fit(RBF())(X, y)
    assert isinstance(surrogate, SurrogateGP)
    X_test = jnp.array([[0.5], [1.5]])
    mean, variance = surrogate.predict(X_test)
    assert mean.shape == variance.shape == (2,)
    # the runs are 0.18 apart on a function with curvature 9: a smooth
    # interpolant is within a few hundredths
    np.testing.assert_allclose(mean, jnp.sin(3.0 * X_test[:, 0]), atol=0.05)
    assert bool(jnp.all(variance >= 0.0))
    assert set(surrogate.params) == {"RBF.variance", "RBF.lengthscale"}


def test_predict_is_in_the_costs_units() -> None:
    X, y = _runs()
    shifted = surrogate_fit(RBF())(10.0 * X + 3.0, 100.0 * y - 7.0)
    plain = surrogate_fit(RBF())(X, y)
    X_test = jnp.array([[0.5], [1.5]])
    mean_s, var_s = shifted.predict(10.0 * X_test + 3.0)
    mean_p, var_p = plain.predict(X_test)
    # the fit sees the same scaled problem, so the prediction is the affine map
    np.testing.assert_allclose(mean_s, 100.0 * mean_p - 7.0, rtol=1e-6)
    np.testing.assert_allclose(var_s, 1e4 * var_p, rtol=1e-6)


def test_a_given_noise_variance_is_kept() -> None:
    X, y = _runs()
    surrogate = surrogate_fit(RBF(), noise_var=0.1)(X, y)
    # σ² is for the standardised costs; in the costs' units it is σ² s_y²
    np.testing.assert_allclose(surrogate.noise_var, 0.1 * jnp.var(y), rtol=1e-12)
    assert "__noise_var" not in surrogate.params


def test_the_surrogate_passes_through_jit() -> None:
    X, y = _runs()
    surrogate = surrogate_fit(RBF())(X, y)
    X_test = jnp.array([[0.5], [1.5]])
    eager = surrogate.predict(X_test)
    jitted = jax.jit(lambda s, x: s.predict(x))(surrogate, X_test)
    np.testing.assert_allclose(jitted[0], eager[0], rtol=1e-12)
    # the variance near the runs is ~3e-7, the difference of two O(1) terms,
    # so jit's reordering moves it by round-off of the O(1) terms
    np.testing.assert_allclose(jitted[1], eager[1], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("bad", [jnp.nan, jnp.inf])
def test_a_failed_run_is_left_out(bad) -> None:
    X = jnp.linspace(0.0, 1.0, 12)[:, None]
    # the failed run is also the edge of the box
    y = jnp.sin(6.0 * X[:, 0]).at[jnp.array([3, 11])].set(bad)
    kept = jnp.isfinite(y)
    fit = surrogate_fit(Matern(nu=2.5))
    X_star = jnp.linspace(0.05, 0.95, 7)[:, None]
    want = fit(X[kept], y[kept]).predict(X_star)
    for run in (fit, jax.jit(fit)):
        got = run(X, y).predict(X_star)
        assert jnp.allclose(got[0], want[0], atol=1e-4)
        assert jnp.allclose(got[1], want[1], atol=1e-4)


def test_a_search_without_any_finite_cost_raises() -> None:
    with pytest.raises(RuntimeError, match="at least one run"):
        surrogate_fit(Matern(nu=2.5))(jnp.zeros((3, 1)), jnp.full(3, jnp.nan))


def test_ard_lengthscales_are_fitted_per_input() -> None:
    key_x, _ = jr.split(jr.key(0))
    X = jr.uniform(key_x, (20, 2))
    y = jnp.sin(6.0 * X[:, 0])
    surrogate = surrogate_fit(Matern(nu=2.5, input_dim=2))(X, y)
    lengthscale = surrogate.params["Matern.lengthscale"]
    assert lengthscale.shape == (2,)
    # y does not depend on the second input, so its lengthscale is longer
    assert bool(lengthscale[1] > lengthscale[0])


def test_a_parameter_starting_on_its_boundary_is_fitted() -> None:
    # Linear's bias starts at 0 under a nonnegative constraint, so its
    # unconstrained start would be -inf; y = 2x + 3 needs a positive bias
    X = jnp.linspace(0.0, 1.0, 10)[:, None]
    surrogate = surrogate_fit(Linear())(X, 2.0 * X[:, 0] + 3.0)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in surrogate.params.values())
    assert bool(surrogate.params["Linear.bias"] > 0.0)
    X_test = jnp.array([[0.25], [0.75]])
    mean, _ = surrogate.predict(X_test)
    np.testing.assert_allclose(mean, 2.0 * X_test[:, 0] + 3.0, atol=1e-2)


def _with_prior(prior, **kwargs):
    kernel = RBF(**kwargs)
    kernel.set_prior("lengthscale", prior)
    return kernel


def _standard(X, y):
    return (X - X.min(0)) / (X.max(0) - X.min(0)), (y - y.mean()) / y.std()


@pytest.mark.slow
def test_the_map_estimate_is_the_maximum_on_a_grid() -> None:
    X, y = _runs(8)
    prior = dist.LogNormal(-2.0, 0.3)
    kernel = _with_prior(prior)
    kernel.set_prior("variance", dist.LogNormal(0.0, 0.01))
    fitted = surrogate_fit(kernel, noise_var=0.05)(X, y).params

    Z, z = _standard(X, y)
    variance = float(fitted["RBF.variance"])

    def log_posterior(lengthscale):
        gp = GPPrior(kl.RBF(lengthscale, variance), Z, jitter=1e-6)
        return gp.log_marginal(z, 0.05) + prior.log_prob(lengthscale)

    grid = jnp.geomspace(0.03, 2.0, 2000)
    best = grid[jnp.argmax(jax.vmap(log_posterior)(grid))]
    np.testing.assert_allclose(fitted["RBF.lengthscale"], best, rtol=3e-3)


@pytest.mark.slow
def test_wide_and_narrow_priors() -> None:
    X, y = _runs()
    free = surrogate_fit(RBF(), noise_var=0.01)(X, y).params["RBF.lengthscale"]
    # flat over the lengthscales that matter; a log-normal density falls like 1/l
    wide = _with_prior(dist.Uniform(1e-3, 100.0))
    fitted = surrogate_fit(wide, noise_var=0.01)(X, y).params["RBF.lengthscale"]
    np.testing.assert_allclose(fitted, free, rtol=1e-3)
    narrow = _with_prior(dist.TruncatedNormal(0.7, 1e-5, low=0.0))
    fitted = surrogate_fit(narrow, noise_var=0.01)(X, y).params["RBF.lengthscale"]
    np.testing.assert_allclose(fitted, 0.7, atol=1e-3)


@pytest.mark.slow
def test_the_gradient_of_the_log_posterior_vanishes() -> None:
    X = jr.uniform(jr.key(0), (15, 2))
    y = jnp.sin(5 * X[:, 0]) + 0.2 * jr.normal(jr.key(1), (15,))
    scales, noise_prior = dist.LogNormal(0.0, 1.0), dist.LogNormal(-3.0, 0.5)
    kernel = _with_prior(scales.expand([2]).to_event(1), input_dim=2)
    surrogate = surrogate_fit(kernel, noise_var=noise_prior, max_steps=400)(X, y)
    Z, z = _standard(X, y)

    def log_posterior(params):
        variance, lengthscale, noise = params
        gp = GPPrior(kl.RBF(lengthscale, variance), Z, jitter=1e-6)
        prior = scales.log_prob(lengthscale).sum() + noise_prior.log_prob(noise)
        return gp.log_marginal(z, noise) + prior

    at = [surrogate.params[f"RBF.{name}"] for name in ("variance", "lengthscale")]
    at.append(surrogate.gp.noise_var)
    slopes = jax.grad(log_posterior)(at)
    # per unit of log ψ; BFGS stops at 1e-6 on the objective over n
    for value, slope in zip(at, slopes, strict=True):
        np.testing.assert_allclose(value * slope, 0.0, atol=1e-3)


@pytest.mark.slow
def test_longer_starts_help_with_many_inputs(monkeypatch) -> None:
    # 50 inputs of which 3 matter, 60 noisy runs, 10 seeds
    def f(X):
        return jnp.sin(6 * X[:, 0]) + 4 * (X[:, 1] - 0.5) ** 2 - X[:, 2]

    def error(kernel):
        @jax.jit
        def one(seed):
            place, test, noise = jr.split(jr.key(seed), 3)
            X, X_test = jr.uniform(place, (60, 50)), jr.uniform(test, (300, 50))
            y = f(X) + 0.1 * jr.normal(noise, (60,))
            mean, _ = surrogate_fit(kernel, max_steps=60)(X, y).predict(X_test)
            return jnp.sqrt(jnp.mean((mean - f(X_test)) ** 2))

        return np.mean([one(seed) for seed in range(10)])

    new = error(Matern(nu=2.5, input_dim=50))
    monkeypatch.setattr(_surrogate, "_FEW_INPUTS", 100)
    old = error(Matern(nu=2.5, input_dim=50))
    # recorded: 0.246 against 0.276; with 20 inputs 0.154 against 0.179, and no
    # difference (0.453 against 0.447) with four times the noise
    assert new < old


def test_a_kernel_with_priors_is_fitted() -> None:
    X, y = _runs(6)
    fit = surrogate_fit(
        _with_prior(dist.LogNormal(0.0, 1.0)),
        noise_var=dist.HalfNormal(0.1),
        num_restarts=1,
        max_steps=20,
    )
    surrogate = fit(X, y)
    assert set(surrogate.params) == {"RBF.variance", "RBF.lengthscale"}
    assert 0 < surrogate.gp.noise_var < 1


def test_the_prior_of_many_dimensions() -> None:
    for num_dims, mode in ((1, 0.20), (6, 0.50), (100, 2.05)):
        prior = dimension_scaled_lengthscale_prior(num_dims)
        assert prior.event_shape == (num_dims,)
        grid = jnp.geomspace(0.01, 20.0, 4000)
        density = jax.vmap(lambda v, p=prior, d=num_dims: p.log_prob(jnp.full(d, v)))
        np.testing.assert_allclose(grid[jnp.argmax(density(grid))], mode, atol=0.01)
    with pytest.raises(ValueError, match="num_dims"):
        dimension_scaled_lengthscale_prior(0)


def test_a_kernel_without_a_frozen_form_is_rejected() -> None:
    with pytest.raises(ValueError, match="kernellib counterpart"):
        surrogate_fit(kl.RBF())


@pytest.mark.parametrize(("option", "value"), [("num_restarts", 0), ("max_steps", 0)])
def test_options_are_checked(option: str, value: int) -> None:
    with pytest.raises(ValueError, match=option):
        surrogate_fit(RBF(), **{option: value})


# Forrester et al. (2008): f(x) = (6x - 2)² sin(12x - 4) on [0, 1], a global
# minimum at x ≈ 0.757 and a local one near x ≈ 0.14
_FORRESTER_MIN = -6.020740055767083


def _forrester(theta):
    x = theta[0]
    return (6.0 * x - 2.0) ** 2 * jnp.sin(12.0 * x - 4.0)


@pytest.mark.slow
def test_bayesopt_on_the_surrogate_finds_forresters_minimum() -> None:
    bayesopt = pytest.importorskip("argminax.bayesopt")
    loop = bayesopt.BayesOpt(
        fit=surrogate_fit(RBF()),
        acquisition=bayesopt.expected_improvement,
        bounds=(jnp.array([0.0]), jnp.array([1.0])),
    )
    regrets = np.array(
        [
            float(loop.run(_forrester, 15, key=jr.split(jr.key(seed))[0]).best_cost)
            - _FORRESTER_MIN
            for seed in range(10)
        ]
    )
    # measured with 15 runs over these 10 seeds: every seed reaches the global
    # basin, median regret 2e-5, max 9e-4 (10 runs left two seeds at the
    # local minimum, regret ≈ 5.4)
    assert regrets.max() < 1e-2
