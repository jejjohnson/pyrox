"""Tests for `pyrox_ssm.particle.particle_factor` (the ``ensemble`` extra).

Pinned here: the factor is the particle filter's log-evidence; on a scalar
linear-Gaussian model it lies within Monte Carlo error of the exact Kalman log
marginal of `pyrox_ssm.markov_gp_factor`, and maximising it over ρ at a fixed key
lands near the exact maximum-likelihood ρ; the same key and parameters give the
same value; a guided proposal runs; and its gradient through a NumPyro
log-density is finite. The import error without filterax is checked in
``test_ssm_import_guard.py``.
"""

from __future__ import annotations

import filterax as flx
import filterax.smc as smc
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss
import pytest
from jaxtyping import Array, Float
from numpyro import handlers
from numpyro.infer.util import log_density
from pyrox_ssm.particle import particle_factor


T = 50
RHO = 0.8
OBS_STD = 0.5


class Scale(flx.AbstractDynamics):
    rho: Float[Array, ""]

    def __call__(self, state, t0, t1):
        return self.rho * state


class UnitNoise(flx.AbstractNoise):
    def covariance(self):
        return lx.DiagonalLinearOperator(jnp.ones(1))

    def sample(self, key, shape):
        return jr.normal(key, (*shape, 1))


def _ssm(rho) -> smc.StateSpaceModel:
    """x₀ ~ 𝒩(0, 1), xₜ = ρ xₜ₋₁ + 𝒩(0, 1), yₜ = xₜ + 𝒩(0, 0.5²)."""
    return smc.StateSpaceModel(
        init=smc.GaussianInit(jnp.zeros(1), lx.DiagonalLinearOperator(jnp.ones(1))),
        transition=smc.AdditiveNoiseTransition(Scale(rho), UnitNoise()),
        obs=smc.GaussianObs(
            lambda x: x, lx.DiagonalLinearOperator(jnp.full(1, OBS_STD**2))
        ),
    )


def _observations() -> Float[Array, "T 1"]:
    key_x0, key_eta, key_eps = jr.split(jr.key(0), 3)
    x = jr.normal(key_x0)
    states = []
    for noise in jr.normal(key_eta, (T,)):
        x = RHO * x + noise
        states.append(x)
    return (jnp.stack(states) + OBS_STD * jr.normal(key_eps, (T,)))[:, None]


def _exact(rho, y) -> Float[Array, ""]:
    """The exact log marginal, as `pss.markov_gp_factor` registers it."""
    prior = pss.LinearGaussianSSMPrior(
        jnp.broadcast_to(rho * jnp.eye(1), (T, 1, 1)),
        jnp.eye(1),
        jnp.broadcast_to(jnp.eye(1), (T, 1, 1)),
        OBS_STD**2 * jnp.eye(1),
        jnp.zeros(1),
        jnp.eye(1),
    )
    trace = handlers.trace(lambda: pss.markov_gp_factor("y", prior, y)).get_trace()
    return trace["y"]["fn"].log_factor


def _factor(rho, y, key, num_particles, proposal=None) -> Float[Array, ""]:
    trace = handlers.trace(
        lambda: particle_factor(
            "y",
            _ssm(rho),
            y,
            num_particles=num_particles,
            key=key,
            proposal=proposal,
        )
    ).get_trace()
    return trace["y"]["fn"].log_factor


def test_registers_one_factor_equal_to_the_log_evidence():
    y = _observations()
    key = jr.key(1)
    trace = handlers.trace(
        lambda: particle_factor("y", _ssm(RHO), y, num_particles=64, key=key)
    ).get_trace()
    assert sorted(trace) == ["y"]
    assert trace["y"]["type"] == "sample"  # numpyro.factor is a sample site
    direct = smc.particle_filter(key, smc.bootstrap(_ssm(RHO)), y, 64)
    assert jnp.allclose(trace["y"]["fn"].log_factor, direct.log_evidence)


def test_is_within_monte_carlo_error_of_the_exact_log_marginal():
    y = _observations()
    exact = _exact(RHO, y)
    keys = jr.split(jr.key(2), 16)
    values = jax.jit(jax.vmap(lambda k: _factor(RHO, y, k, 2000)))(keys)
    spread = jnp.std(values, ddof=1)
    # every value within 3 sd of the exact log marginal; the mean is biased low
    # by about half the variance (Jensen), well inside that
    assert bool(jnp.all(jnp.abs(values - exact) < 3 * spread + 1e-3))
    assert abs(float(jnp.mean(values) - exact)) < 3 * float(spread)


def test_same_key_and_parameters_give_the_same_value():
    y = _observations()
    first = _factor(RHO, y, jr.key(3), 128)
    second = _factor(RHO, y, jr.key(3), 128)
    assert float(first) == float(second)
    assert float(_factor(RHO, y, jr.key(4), 128)) != float(first)


def test_a_guided_proposal_runs_and_has_a_smaller_spread():
    y = _observations()
    keys = jr.split(jr.key(5), 16)

    def spread(proposal):
        values = jax.jit(jax.vmap(lambda k: _factor(RHO, y, k, 100, proposal)))(keys)
        return float(jnp.std(values, ddof=1))

    assert spread(smc.KalmanProposal()) < spread(None)


def test_the_gradient_through_a_numpyro_log_density_is_finite():
    y = _observations()

    def model(y):
        rho = numpyro.sample("rho", dist.Uniform(-1.0, 1.0))
        particle_factor("y", _ssm(rho), y, num_particles=128, key=jr.key(6))

    def potential(rho):
        value, _ = log_density(model, (y,), {}, {"rho": rho})
        return value

    value, grad = jax.jit(jax.value_and_grad(potential))(jnp.asarray(RHO))
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(grad))


@pytest.mark.slow
def test_maximising_over_rho_lands_near_the_exact_maximum_likelihood():
    y = _observations()
    grid = jnp.linspace(0.5, 0.99, 99)
    exact = jax.jit(jax.vmap(lambda r: _exact(r, y)))(grid)
    # common random numbers: one key for every ρ, as inside an optimiser
    particle = jax.jit(jax.vmap(lambda r: _factor(r, y, jr.key(7), 2000)))(grid)
    exact_mle = float(grid[jnp.argmax(exact)])
    particle_mle = float(grid[jnp.argmax(particle)])
    assert abs(particle_mle - exact_mle) <= 0.02
