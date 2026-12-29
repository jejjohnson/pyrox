"""The mean that a measured input drives through the kernel's drift."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss
import pytest
from numpyro import handlers
from ssm_reference import PoissonLikelihood, matern_kernel


WIND_TIMES = jnp.array([0.0, 1.0, 2.5, 4.0])
WIND = jnp.array([1.0, -0.5, 2.0, 0.0])
TIMES = jnp.array([0.5, 1.0, 3.0, 5.0])
Y = jnp.array([0.1, 0.6, -0.4, 0.9])
VARIANCE, MEMORY, NOISE = 0.7, 2.0, jnp.asarray(0.1)


def _euler(F, B, times, steps=40_000, end=6.0):
    """The state at ``times`` from explicit steps through the held input."""
    dt = end / steps
    grid = jnp.arange(steps) * dt
    held = WIND[jnp.searchsorted(WIND_TIMES, grid + dt / 2, side="right") - 1]

    def step(x, u):
        x = x + dt * (F @ x + B * u)
        return x, x

    _, states = jax.lax.scan(step, jnp.zeros(F.shape[0]), held)
    return states[jnp.round(times / dt).astype(int) - 1]


def test_the_evidence_is_a_dense_gaussian_around_the_stepped_mean():
    kernel = pss.MaternSDE(VARIANCE, MEMORY, order=1)
    mean = pss.ForcedMean(kernel, WIND_TIMES, WIND)
    params = kernel.sde_params()
    want = _euler(params.F, params.L[:, 0], TIMES) @ params.H[0]
    # Explicit steps of 1.5e-4: error O(dt)
    assert jnp.allclose(mean(TIMES), want, atol=1e-3)

    prior = pss.MarkovGPPrior(kernel, TIMES, mean_fn=mean, obs_noise_floor=0.0)
    X = TIMES[:, None]
    K = matern_kernel(X, X, VARIANCE, MEMORY, nu=1.5) + NOISE * jnp.eye(4)
    dense = dist.MultivariateNormal(want, K).log_prob(Y)
    assert jnp.allclose(prior.log_marginal(Y, NOISE), dense, atol=5e-3)


def test_a_prediction_in_a_gap_follows_the_input():
    kernel = pss.MaternSDE(VARIANCE, 0.05, order=0)
    mean = pss.ForcedMean(kernel, WIND_TIMES, WIND, input_matrix=jnp.array([[3.0]]))
    prior = pss.MarkovGPPrior(kernel, TIMES, mean_fn=mean)
    gap = jnp.array([1.9, 2.1])
    predicted, _ = prior.condition(Y, NOISE).predict(gap)
    # 18 memories from the readings, only the forced part is left: B u l
    assert jnp.allclose(predicted, 3.0 * -0.5 * 0.05, atol=1e-6)


def test_two_inputs_add_up():
    kernel = pss.MaternSDE(VARIANCE, MEMORY, order=1)
    B = jnp.array([[1.0, 0.0], [0.5, 2.0]])
    both = pss.ForcedMean(kernel, WIND_TIMES, jnp.stack([WIND, WIND**2], 1), B)
    parts = [
        pss.ForcedMean(kernel, WIND_TIMES, u, B[:, [i]])(TIMES)
        for i, u in enumerate((WIND, WIND**2))
    ]
    assert jnp.allclose(both(TIMES), sum(parts), atol=1e-12)


def test_a_count_model_takes_it():
    kernel = pss.MaternSDE(VARIANCE, MEMORY, order=0)
    mean = pss.ForcedMean(kernel, WIND_TIMES, WIND)
    counts = jnp.array([1.0, 0.0, 2.0, 1.0])
    strategy = pss.LaplaceMarkovInference(max_iter=30)
    prior = pss.MarkovGPPrior(kernel, TIMES, mean_fn=mean)

    @eqx.filter_jit
    def predict(t_star):
        fit = strategy.fit(prior, PoissonLikelihood(), counts)
        return fit.predict(t_star)[0], fit.converged

    # 30 memories after the last reading, the input at zero since then: no trace left
    far, converged = predict(jnp.array([-60.0, 64.0]))
    assert jnp.allclose(far, 0.0, atol=1e-6)
    assert bool(converged)


def test_the_gain_is_sampled_and_has_a_gradient():
    def model(y):
        gain = numpyro.sample("gain", dist.Normal(0.0, 1.0))
        memory = numpyro.sample("memory", dist.LogNormal(0.5, 0.5))
        kernel = pss.MaternSDE(VARIANCE, memory, order=0)
        mean = pss.ForcedMean(kernel, WIND_TIMES, gain * WIND)
        prior = pss.MarkovGPPrior(kernel, TIMES, mean_fn=mean)
        pss.markov_gp_factor("y", prior, y, NOISE)

    trace = handlers.trace(handlers.seed(model, jr.key(0))).get_trace(Y)
    assert set(trace) == {"gain", "memory", "y"}

    @eqx.filter_jit
    def log_density(params):
        values = {"gain": params[0], "memory": params[1]}
        return numpyro.infer.util.log_density(model, (Y,), {}, values)[0]

    params, h = jnp.array([0.4, 1.5]), 1e-5
    steps = h * jnp.eye(2)
    slope = jnp.stack(
        [(log_density(params + e) - log_density(params - e)) / (2 * h) for e in steps]
    )
    # Central differences: O(h^2) plus round-off 1e-16 / h
    assert jnp.allclose(jax.grad(log_density)(params), slope, atol=1e-6)


def test_every_output_can_have_its_own_gain():
    kernel = pss.MaternSDE(VARIANCE, MEMORY, order=0)
    mean, gains = pss.ForcedMean(kernel, WIND_TIMES, WIND), jnp.array([1.0, -2.0])
    prior = pss.WeightedMarkovGPPrior(
        (kernel,), TIMES, jnp.ones((2, 1)), mean_fn=lambda t: mean(t)[:, None] * gains
    )
    flat = pss.WeightedMarkovGPPrior((kernel,), TIMES, jnp.ones((2, 1)))
    y = jnp.stack([Y, -Y], axis=1)
    want = flat.log_marginal(y - mean(TIMES)[:, None] * gains, NOISE)
    assert jnp.allclose(prior.log_marginal(y, NOISE), want, atol=1e-10)


def test_input_times_out_of_order_raise():
    kernel = pss.MaternSDE(VARIANCE, MEMORY, order=0)
    with pytest.raises(ValueError, match="strictly increasing"):
        pss.ForcedMean(kernel, WIND_TIMES[::-1], WIND)
