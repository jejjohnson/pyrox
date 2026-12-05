"""`surrogate_fit`: what it fits, what it returns, and BayesOpt on top of it."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpy as np
import numpyro.distributions as dist
import pytest
from pyrox_gp import RBF, Linear, Matern, SurrogateGP, surrogate_fit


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


def test_a_kernel_with_priors_is_rejected() -> None:
    kernel = RBF()
    kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
    X, y = _runs()
    with pytest.raises(ValueError, match="no priors"):
        surrogate_fit(kernel)(X, y)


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
