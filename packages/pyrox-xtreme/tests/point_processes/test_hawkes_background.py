"""Hawkes processes with a background that moves, λ*(t) = μ(t) + ∑ φ(t − tᵢ)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pyrox_xtreme.point_processes.distributions as ppd
import pytest
from numpyro.infer.util import log_density
from pyrox_xtreme.point_processes.operators import (
    ExponentialHawkes,
    ExponentialKernel,
    GeneralHawkesProcess,
    InhomogeneousPoissonProcess,
)
from pyrox_xtreme.point_processes.primitives import (
    exp_hawkes_sample,
    general_hawkes_log_prob,
    history_intensity_log_prob,
)


T = 10.0
ALPHA, BETA = 0.5, 1.3
TIMES = jnp.array([1.2, 1.9, 4.5, 4.6, 8.8, T, T])
MASK = jnp.array([True] * 5 + [False] * 2)


def _log_rate(t):
    return -0.4 + 0.8 * jnp.sin(t)


def _wave(**kwargs):
    kwargs = {"lambda_max": float(jnp.exp(0.4)), "n_integration_points": 2001} | kwargs
    return InhomogeneousPoissonProcess(_log_rate, T, **kwargs)


def _build(kind, mu, window=T):
    if kind == "exponential":
        return ExponentialHawkes(mu, ALPHA, BETA, window)
    return GeneralHawkesProcess(mu, ExponentialKernel(ALPHA, BETA), window)


def _by_hand():
    """Σ log λ*(tᵢ) − Λ(T) in NumPy, with the integral of μ on a fine grid."""
    times = np.asarray(TIMES)[np.asarray(MASK)].astype(float)
    rate = [
        np.exp(-0.4 + 0.8 * np.sin(t))
        + sum(ALPHA * np.exp(-BETA * (t - s)) for s in times if s < t)
        for t in times
    ]
    grid = np.linspace(0, T, 200_001)
    integral = np.trapezoid(np.exp(-0.4 + 0.8 * np.sin(grid)), grid)
    children = ALPHA / BETA * (1 - np.exp(-BETA * (T - times))).sum()
    return np.log(rate).sum() - integral - children


KINDS = pytest.mark.parametrize("kind", ["exponential", "general"])


@KINDS
def test_log_prob_is_the_sum_and_the_integral(kind):
    assert _build(kind, _wave()).log_prob(TIMES, MASK) == pytest.approx(
        _by_hand(), rel=1e-5
    )


def _flat():
    return InhomogeneousPoissonProcess(
        lambda t: jnp.full_like(t, jnp.log(0.7)), T, lambda_max=0.7
    )


@KINDS
def test_a_flat_background_is_the_constant_one(kind):
    moving, constant = _build(kind, _flat()), _build(kind, 0.7)
    t = jnp.linspace(0.1, T, 9)
    for name in ("intensity", "cumulative_intensity"):
        a, b = (getattr(op, name)(t, TIMES, MASK) for op in (moving, constant))
        np.testing.assert_allclose(a, b, rtol=1e-4)
    np.testing.assert_allclose(
        moving.log_prob(TIMES, MASK), constant.log_prob(TIMES, MASK), rtol=1e-4
    )


@pytest.mark.slow
@KINDS
def test_a_flat_background_draws_what_the_constant_one_draws(kind):
    moving, constant = _build(kind, _flat()), _build(kind, 0.7)
    key = jax.random.key(0)
    for a, b in zip(moving.sample(key, 40), constant.sample(key, 40), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-5)


@KINDS
def test_without_children_it_is_the_poisson_process(kind):
    background = _wave()
    if kind == "exponential":
        process = ExponentialHawkes(background, 0.0, BETA, T)
    else:
        process = GeneralHawkesProcess(background, ExponentialKernel(0.0, BETA), T)
    np.testing.assert_allclose(
        process.log_prob(TIMES, MASK), background.log_prob(TIMES, MASK), rtol=1e-5
    )


@KINDS
def test_only_the_hawkes_window_counts(kind):
    longer = InhomogeneousPoissonProcess(_log_rate, 50.0, n_integration_points=2001)
    np.testing.assert_allclose(
        _build(kind, longer).log_prob(TIMES, MASK),
        _build(kind, _wave()).log_prob(TIMES, MASK),
        rtol=1e-5,
    )


@KINDS
@pytest.mark.parametrize("dtype", [int, float])
def test_the_last_bin_goes_on_to_the_end_of_the_window(kind, dtype):
    """The intensity, the integral and the sampler agree past the last edge."""
    short = InhomogeneousPoissonProcess.from_piecewise_constant(
        jnp.arange(1, 6, dtype=dtype), jnp.full(4, 0.7)
    )
    np.testing.assert_allclose(
        _build(kind, short).log_prob(TIMES, MASK),
        _build(kind, 0.7).log_prob(TIMES, MASK),
        rtol=1e-5,
    )


@KINDS
@pytest.mark.parametrize("padding", [0.0, T, 1e4])
def test_padding_does_not_reach_the_gradient(kind, padding):
    times = jnp.where(MASK, TIMES, padding)

    def log_prob(slope):
        # at 1e4 the rate overflows; the pinned integral is of another window
        rate = InhomogeneousPoissonProcess(
            lambda t: slope * t - 1.0, 5.0, integrated_intensity=1.0
        )
        return _build(kind, rate).log_prob(times, MASK)

    h = 1e-2
    slope = (log_prob(0.1 + h) - log_prob(0.1 - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(log_prob)(0.1), slope, rtol=2e-2)


class _ScalarIntegral(eqx.Module):
    """Rate 1/2, with an integral that takes one interval at a time."""

    def __call__(self, t):
        return jnp.full_like(t, jnp.log(0.5))

    def integrate(self, a, b):
        return jnp.sum(0.5 * (b - a))


@KINDS
def test_an_integral_for_one_interval_at_a_time(kind):
    process = _build(kind, InhomogeneousPoissonProcess(_ScalarIntegral(), T))
    np.testing.assert_allclose(
        process.cumulative_intensity(jnp.array([1.0, 3.0]), TIMES, MASK),
        _build(kind, 0.5).cumulative_intensity(jnp.array([1.0, 3.0]), TIMES, MASK),
        rtol=1e-5,
    )


@pytest.mark.slow
@KINDS
@pytest.mark.parametrize("layer", ["operator", "distribution"])
def test_a_sample_follows_the_background(kind, layer):
    """All of the background is in one bin, late and high, and most proposals fail.

    About 40 events belong to that bin and 0.1 to the rest, so without children a
    count below 15 there, or above 3 elsewhere, has a chance below 1e-5.
    """
    peak = InhomogeneousPoissonProcess.from_piecewise_constant(
        jnp.array([0.0, 8.0, 9.0, T]), jnp.array([0.01, 40.0, 0.01])
    )
    kernel = ExponentialKernel(0.0, BETA)
    key = jax.random.key(3)
    if layer == "operator":
        process = (
            ExponentialHawkes(peak, 0.0, BETA, T)
            if kind == "exponential"
            else GeneralHawkesProcess(peak, kernel, T)
        )
        times, mask, _ = process.sample(key, 100, 1000)
    else:
        process = (
            ppd.ExponentialHawkes(peak, 0.0, BETA, T, 100, max_candidates=1000)
            if kind == "exponential"
            else ppd.GeneralHawkesProcess(peak, kernel, T, 100, max_candidates=1000)
        )
        times, mask = process.sample(key)
    high = (times > 8.0) & (times < 9.0)
    assert (mask & high).sum() >= 15
    assert (mask & ~high).sum() <= 3


@KINDS
def test_the_compensator_is_the_integral_of_the_intensity(kind):
    process = _build(kind, _wave())
    grid = jnp.linspace(0.0, 4.4, 4001)
    integral = jnp.trapezoid(process.intensity(grid, TIMES, MASK), grid)
    np.testing.assert_allclose(
        process.cumulative_intensity(4.4, TIMES, MASK), integral, rtol=2e-3
    )
    residuals, real = process.residuals(TIMES, MASK)
    np.testing.assert_allclose(
        residuals[real].sum(),
        process.cumulative_intensity(8.8, TIMES, MASK),
        rtol=1e-4,
    )


def test_a_state_that_knows_the_time_says_the_same():
    """`history_intensity_log_prob` with the state (time, what is left)."""
    log_prob = history_intensity_log_prob(
        TIMES,
        MASK,
        T,
        init_state=(0.0, 0.0),
        update=lambda s, gap, mark: (s[0] + gap, s[1] * jnp.exp(-BETA * gap) + ALPHA),
        intensity=lambda s, tau: (
            jnp.exp(_log_rate(s[0] + tau)) + s[1] * jnp.exp(-BETA * tau)
        ),
    )
    np.testing.assert_allclose(
        _build("exponential", _wave()).log_prob(TIMES, MASK), log_prob, rtol=1e-5
    )


@KINDS
def test_gradient_in_a_covariate_effect(kind):
    covariate = jnp.array([0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0])
    days = jnp.arange(11.0)

    @eqx.filter_jit
    def log_prob(effect):
        background = InhomogeneousPoissonProcess.from_piecewise_constant(
            days, jnp.exp(-1.0 + effect * covariate)
        )
        return _build(kind, background).log_prob(TIMES, MASK)

    h = 1e-2
    slope = (log_prob(0.5 + h) - log_prob(0.5 - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(log_prob)(0.5), slope, rtol=2e-2)


@KINDS
def test_a_sample_needs_a_bound(kind):
    process = _build(kind, _wave(lambda_max=None))
    assert jnp.isfinite(process.log_prob(TIMES, MASK))
    with pytest.raises(ValueError, match="lambda_max"):
        process.sample(jax.random.key(0), 10)


def test_the_primitive_sampler_needs_a_bound():
    with pytest.raises(ValueError, match="mu_max"):
        exp_hawkes_sample(jax.random.key(0), T, jnp.cos, 0.1, 1.0, 10)


def test_an_empty_buffer_leaves_the_integral():
    empty, none = jnp.zeros(0), jnp.zeros(0, bool)
    background = _wave()
    np.testing.assert_allclose(
        _build("exponential", background).log_prob(empty, none),
        -background.effective_integrated_intensity(),
        rtol=1e-5,
    )


def test_a_batch_of_constants_in_the_general_likelihood():
    """One μ for each process, not one for each event."""
    kernel = ExponentialKernel(ALPHA, BETA)
    mu = jnp.array([0.3, 0.9])

    def log_prob(times, mask, mu):
        return general_hawkes_log_prob(
            times, mask, T, mu, kernel.kernel, kernel.kernel_integral
        )

    both = log_prob(jnp.stack([TIMES, TIMES]), jnp.stack([MASK, MASK]), mu)
    np.testing.assert_allclose(both, [log_prob(TIMES, MASK, m) for m in mu], rtol=1e-5)


@pytest.mark.parametrize("layer", ["operator", "distribution"])
@KINDS
def test_in_a_numpyro_model(kind, layer):
    def model(value):
        level = numpyro.sample("level", numpyro.distributions.Normal(0.0, 1.0))
        cls = (
            InhomogeneousPoissonProcess
            if layer == "operator"
            else (ppd.InhomogeneousPoissonProcess)
        )
        mu = cls(lambda t: level + _log_rate(t), T, n_integration_points=2001)
        if kind == "exponential":
            process = ppd.ExponentialHawkes(mu, ALPHA, BETA, T, validate_args=True)
        else:
            process = ppd.GeneralHawkesProcess(
                mu, ExponentialKernel(ALPHA, BETA), T, validate_args=True
            )
        numpyro.sample("events", process, obs=value)

    def joint(level):
        return log_density(model, ((TIMES, MASK),), {}, {"level": level})[0]

    prior = numpyro.distributions.Normal(0.0, 1.0).log_prob(0.0)
    np.testing.assert_allclose(joint(0.0) - prior, _by_hand(), rtol=1e-5)
    assert jnp.isfinite(jax.grad(joint)(0.0))


def test_a_constant_background_is_still_checked():
    with pytest.raises(ValueError, match="mu"):
        ppd.ExponentialHawkes(-1.0, ALPHA, BETA, T, validate_args=True)


@pytest.mark.slow
@KINDS
def test_samples_are_a_unit_poisson_process_after_rescaling(kind):
    """Λ(T) − N is a martingale: its mean over 2000 records is 0, within 4 errors.

    A sampler that ignored the wave would miss by much more in the half of the
    window where μ is high, so that half is checked on its own.
    """
    process = _build(kind, _wave())
    keys = jax.random.split(jax.random.key(1), 2000)
    times, mask, _ = jax.vmap(lambda k: process.sample(k, 60, 400))(keys)
    assert not mask[:, -1].any()
    middle = float(jnp.pi)
    for until in (middle, T):
        count = (mask & (times <= until)).sum(1)
        expected = jax.vmap(process.cumulative_intensity, (None, 0, 0))(
            until, times, mask
        )
        gap = np.asarray(count - expected, float)
        assert abs(gap.mean()) < 4 * gap.std() / np.sqrt(len(gap))
