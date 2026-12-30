"""Tests for renewal-process primitives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pytest
from pyrox_xtreme.point_processes.primitives.hpp import hpp_log_prob
from pyrox_xtreme.point_processes.primitives.renewal import (
    renewal_cumulative_hazard,
    renewal_hazard,
    renewal_log_prob,
    renewal_sample,
    renewal_survival,
)


class TestWindowEndsOnLastEvent:
    """``T = t_n`` leaves a tail gap of exactly zero, where ``F(0) = 0``."""

    times = jnp.array([1.0, 3.0, 4.5, 4.5])
    mask = jnp.array([True, True, True, False])

    @pytest.mark.parametrize("shape", [0.5, 1.0, 2.0])
    @pytest.mark.parametrize(
        "law",
        [
            lambda k, s: dist.Gamma(k, 1.0 / s),
            lambda k, s: dist.Weibull(s, k),
            lambda k, s: dist.LogNormal(jnp.log(s), k),
        ],
        ids=["gamma", "weibull", "lognormal"],
    )
    def test_gradient_is_the_one_of_the_gaps(self, law, shape):
        """The likelihood and its gradient are those of the gaps alone."""
        gaps = jnp.array([1.0, 2.0, 1.5])
        value, grad = jax.value_and_grad(
            lambda k, s: renewal_log_prob(
                self.times, self.mask, self.times[2], law(k, s)
            ),
            (0, 1),
        )(shape, 1.5)
        want, want_grad = jax.value_and_grad(
            lambda k, s: law(k, s).log_prob(gaps).sum(), (0, 1)
        )(shape, 1.5)
        assert float(value) == pytest.approx(float(want), rel=1e-5)
        assert [float(g) for g in grad] == pytest.approx(
            [float(g) for g in want_grad], rel=1e-4, abs=1e-5
        )

    def test_narrow_law_on_a_short_scale(self):
        """``(1 / 0.01) ** 25`` overflows float32, so 1 is no safe stand-in for zero."""
        times = 0.01 * self.times
        grad = jax.grad(
            lambda s, k: renewal_log_prob(
                times[:1], self.mask[:1], times[0], dist.Weibull(s, k)
            ),
            (0, 1),
        )(jnp.float32(0.01), jnp.float32(25.0))
        assert all(jnp.isfinite(g) for g in grad)

    def test_batched_law(self):
        """One gradient per law of a batch, all finite."""
        times, mask = (jnp.broadcast_to(a, (2, 4)) for a in (self.times, self.mask))
        grad = jax.grad(
            lambda k: renewal_log_prob(times, mask, 4.5, dist.Gamma(k, 1.0)).sum()
        )(jnp.array([0.5, 2.0]))
        assert jnp.isfinite(grad).all()

    def test_cumulative_hazard_at_zero(self):
        """No parameter moves it, and it still rises with the elapsed time."""
        by_shape = jax.grad(
            lambda k: renewal_cumulative_hazard(0.0, dist.Gamma(k, 1.0))
        )(0.5)
        by_time = jax.grad(
            lambda t: renewal_cumulative_hazard(t, dist.Exponential(2.0))
        )(0.0)
        assert float(by_shape) == 0.0
        assert float(by_time) > 0.0

    def test_law_with_mass_below_zero_keeps_its_gradient(self):
        """``-log S(0)`` of a Normal does depend on its mean: slope ``-f(0) / S(0)``."""
        law = dist.Normal(2.0, 1.5)
        grad = jax.grad(lambda m: renewal_cumulative_hazard(0.0, dist.Normal(m, 1.5)))(
            2.0
        )
        want = -jnp.exp(law.log_prob(0.0)) / (1.0 - law.cdf(0.0))
        assert float(grad) == pytest.approx(float(want), rel=1e-5)


class TestRenewalLogProb:
    @pytest.mark.slow
    def test_exponential_matches_hpp_log_prob(self):
        """Renewal(Exponential(λ)) coincides with HPP(λ) on the same events.

        The renewal log-likelihood is Σ log f(Δt) + log S(T - t_n); for an
        Exponential inter-event law this simplifies to n log λ − λ T,
        which is exactly `hpp_log_prob`.
        """
        rate = 2.0
        T = 5.0
        event_times = jnp.array([0.5, 1.8, 2.7, 3.9, 4.5])
        mask = jnp.array([True, True, True, True, True])
        renewal_ll = renewal_log_prob(event_times, mask, T, dist.Exponential(rate))
        hpp_ll = hpp_log_prob(jnp.sum(mask), rate, T)
        assert float(renewal_ll) == pytest.approx(float(hpp_ll), rel=1e-5)

    def test_handles_empty_sequence(self):
        T = 5.0
        mask = jnp.zeros(4, dtype=jnp.bool_)
        event_times = jnp.full((4,), T)
        ll = renewal_log_prob(event_times, mask, T, dist.Exponential(2.0))
        # Empty sequence: log L = -λ T. Float32 loses precision when
        # cdf(T) is close to 1, so allow a mild absolute tolerance.
        assert float(ll) == pytest.approx(-2.0 * T, abs=1e-2)

    @pytest.mark.slow
    def test_grad_through_inter_event_params(self):
        """Gradient through the inter-event Exponential rate should flow cleanly."""
        event_times = jnp.array([0.3, 1.0, 1.9])
        mask = jnp.ones(3, dtype=jnp.bool_)
        T = 3.0

        def loss(rate):
            d = dist.Exponential(rate)
            return -renewal_log_prob(event_times, mask, T, d)

        g = jax.grad(loss)(jnp.asarray(2.0))
        # d/dλ of -(n log λ - λ T) = -n/λ + T; at λ=2, n=3, T=3 → -1.5 + 3 = 1.5
        assert float(g) == pytest.approx(1.5, rel=1e-4)


class TestRenewalSample:
    @pytest.mark.slow
    def test_sampled_count_is_Poisson_for_exponential(self):
        """Exponential inter-events → count is Poisson(λ T); check mean."""
        key = jax.random.PRNGKey(0)
        rate = 3.0
        T = 5.0
        keys = jax.random.split(key, 2000)
        counts = jax.vmap(
            lambda k: jnp.sum(renewal_sample(k, dist.Exponential(rate), T, 128)[1])
        )(keys)
        assert float(jnp.mean(counts)) == pytest.approx(rate * T, abs=0.3)

    @pytest.mark.slow
    def test_returned_times_are_sorted(self):
        key = jax.random.PRNGKey(0)
        t, m, _ = renewal_sample(key, dist.Exponential(2.0), 10.0, 64)
        real = t[m]
        diffs = jnp.diff(real)
        assert jnp.all(diffs >= 0)


class TestRenewalHazard:
    def test_exponential_hazard_is_constant(self):
        d = dist.Exponential(2.5)
        h1 = renewal_hazard(jnp.asarray(0.5), d)
        h2 = renewal_hazard(jnp.asarray(3.7), d)
        # Hazard of Exponential is exactly λ; float32 subtraction
        # of 1 − cdf near the tail loses a few ULPs, hence the mild tol.
        assert float(h1) == pytest.approx(2.5, rel=1e-3)
        assert float(h2) == pytest.approx(2.5, rel=1e-3)

    def test_weibull_cumulative_hazard_closed_form(self):
        """Λ(τ) = (τ/scale)^k for Weibull(scale, k)."""
        scale, k = 2.0, 1.5
        tau = jnp.asarray(3.0)
        d = dist.Weibull(scale=scale, concentration=k)
        cum = renewal_cumulative_hazard(tau, d)
        expected = (3.0 / scale) ** k
        assert float(cum) == pytest.approx(expected, rel=1e-4)

    def test_survival_in_unit_interval(self):
        d = dist.Gamma(concentration=2.0, rate=1.0)
        for tau in (0.0, 0.5, 1.0, 5.0, 10.0):
            s = float(renewal_survival(jnp.asarray(tau), d))
            assert 0.0 <= s <= 1.0


class TestBatchedInterEventLaw:
    """A batched inter-event law gives one sequence per process.

    Regression (jejjohnson/pyrox#463): the gaps were drawn as
    ``(max_events, *batch)`` and accumulated along the batch axis, mixing
    processes, and ``renewal_log_prob`` could not broadcast a batched law
    against ``(*batch, max_events)`` gaps.
    """

    def test_sample_layout_and_per_process_log_prob(self):
        law = dist.Exponential(jnp.array([1.0, 2.0]))
        res = renewal_sample(jax.random.PRNGKey(0), law, 5.0, 30)
        assert res.times.shape == res.mask.shape == (2, 30)
        assert res.n_events.shape == (2,)
        # Event times increase along the event axis within each process.
        assert bool(jnp.all(jnp.diff(res.times, axis=-1) >= 0.0))

        lp = renewal_log_prob(res.times, res.mask, 5.0, law)
        assert lp.shape == (2,)
        for b, rate in enumerate((1.0, 2.0)):
            single = renewal_log_prob(
                res.times[b], res.mask[b], 5.0, dist.Exponential(rate)
            )
            assert float(lp[b]) == pytest.approx(float(single), rel=1e-5)
            # Exponential gaps: the homogeneous Poisson likelihood n log λ - λT.
            n = float(res.n_events[b])
            assert float(lp[b]) == pytest.approx(
                n * jnp.log(rate) - rate * 5.0, rel=1e-5
            )

    def test_unbatched_draw_is_unchanged(self):
        key = jax.random.PRNGKey(3)
        res = renewal_sample(key, dist.Exponential(1.5), 4.0, 20)
        gaps = dist.Exponential(1.5).sample(key, sample_shape=(20,))
        expected = jnp.cumsum(gaps)
        assert res.times.shape == (20,)
        assert jnp.allclose(
            jnp.where(res.mask, res.times, 0.0), jnp.where(res.mask, expected, 0.0)
        )
