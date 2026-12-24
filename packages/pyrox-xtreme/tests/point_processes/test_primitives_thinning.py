"""Tests for the generic thinning primitive."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from pyrox_xtreme.point_processes import (
    EventHistory,
    constant_mark_distribution,
    distributions,
    operators,
)
from pyrox_xtreme.point_processes.primitives.thinning import (
    log_mean_retention,
    retention_compensator,
    thinning_retention_log_prob,
    thinning_sample,
)


class TestThinningSample:
    @pytest.mark.slow
    def test_reproduces_hpp_for_constant_intensity(self):
        """Constant λ: the generic thinning sampler must agree with HPP.

        Using λ*(t) = c and λ_max = c, the sampler reduces to an HPP
        with rate c. The mean count should therefore be c·T.
        """

        def intensity(t, history):
            return jnp.asarray(3.0)

        def lambda_max(history):
            return jnp.asarray(3.0)

        keys = jax.random.split(jax.random.PRNGKey(0), 500)
        counts = jax.vmap(
            lambda k: jnp.sum(thinning_sample(k, intensity, lambda_max, 5.0, 64)[1])
        )(keys)
        # HPP(rate=3, T=5) → expected count 15.
        assert float(jnp.mean(counts)) == pytest.approx(15.0, abs=0.5)

    @pytest.mark.slow
    def test_half_retention_halves_expected_count(self):
        """λ_max=c, λ=c/2 → acceptance 0.5 → HPP(c/2)."""

        def intensity(t, history):
            return jnp.asarray(1.5)

        def lambda_max(history):
            return jnp.asarray(3.0)

        keys = jax.random.split(jax.random.PRNGKey(1), 500)
        counts = jax.vmap(
            lambda k: jnp.sum(thinning_sample(k, intensity, lambda_max, 10.0, 128)[1])
        )(keys)
        assert float(jnp.mean(counts)) == pytest.approx(15.0, abs=0.8)

    @pytest.mark.slow
    def test_sampled_times_in_window(self):
        def intensity(t, history):
            return jnp.asarray(1.0)

        def lambda_max(history):
            return jnp.asarray(1.0)

        t, m, _ = thinning_sample(
            jax.random.PRNGKey(42), intensity, lambda_max, 10.0, 128
        )
        real = t[m]
        assert jnp.all(real >= 0.0)
        assert jnp.all(real <= 10.0)
        assert jnp.all(jnp.diff(real) >= 0)


class TestRetentionCompensator:
    def test_constant_retention_gives_expected_integral(self):
        """∫(1-p)λ dt = (1-p)·rate·T for constants."""

        def retention(t, history, mark=None):
            return jnp.asarray(0.3)

        def intensity(t, history):
            return jnp.asarray(2.0)

        history = EventHistory.empty(max_events=4)
        val = float(
            retention_compensator(retention, intensity, history, 5.0, n_points=100)
        )
        expected = (1 - 0.3) * 2.0 * 5.0
        assert val == pytest.approx(expected, rel=1e-3)


class TestThinningRetentionLogProb:
    def test_constant_p_gives_n_log_p(self):
        """Σ log p = n log p for constant retention."""

        def retention(t, history, mark=None):
            return jnp.asarray(0.4)

        event_times = jnp.array([0.1, 0.5, 1.0, 2.0])
        mask = jnp.array([True, True, True, False])
        history = EventHistory(times=event_times, mask=mask, marks=None)
        val = float(thinning_retention_log_prob(retention, event_times, mask, history))
        expected = 3 * float(jnp.log(0.4))
        assert val == pytest.approx(expected, rel=1e-4)


MARKS = dist.LogNormal(0.0, 1.0)
WINDOW, RATE = 30.0, 2.0


def _log_detection(mark):
    """log P_d(m) for P_d = m² / (1 + m²)."""
    return jax.nn.log_sigmoid(2.0 * jnp.log(mark))


def _detected(steepness=2.0):
    """A marked Poisson process seen through P_d = m^s / (1 + m^s)."""

    def retention(t, history, mark=None):
        return jax.nn.sigmoid(steepness * jnp.log(mark))

    ground = operators.InhomogeneousPoissonProcess(
        lambda t: jnp.full_like(t, jnp.log(RATE)), WINDOW
    )
    marked = operators.MarkedTemporalPointProcess(
        ground, constant_mark_distribution(MARKS)
    )
    return operators.ThinningProcess(marked, retention)


def _observed():
    rng = np.random.default_rng(0)
    times = jnp.asarray(np.sort(rng.uniform(0.0, WINDOW, 24)))
    return times, jnp.ones(24, dtype=bool), jnp.asarray(rng.lognormal(0.5, 0.8, 24))


def _mean_detection():
    """∫ P_d(m) f(m) dm by a dense trapezoid in log m."""
    log_mark = np.linspace(-12.0, 12.0, 200_001)
    density = np.exp(-0.5 * log_mark**2) / np.sqrt(2.0 * np.pi)
    return np.trapezoid(density / (1.0 + np.exp(-2.0 * log_mark)), log_mark)


class TestMeanRetention:
    def test_log_prob_is_the_exact_one(self):
        """Σ [log λ + log f + log p] − λ T p̄."""
        times, mask, marks = _observed()
        p_bar = _mean_detection()

        def mean_retention(t, history):
            return jnp.asarray(p_bar)

        process = _detected()
        got = process.log_prob(times, mask, marks, mean_retention_fn=mean_retention)
        per_event = (
            np.log(RATE)
            + np.asarray(MARKS.log_prob(marks))
            + np.asarray(_log_detection(marks))
        )
        expected = float(np.sum(per_event)) - RATE * WINDOW * p_bar
        x64 = jax.config.jax_enable_x64
        assert float(got) == pytest.approx(expected, rel=1e-9 if x64 else 1e-5)
        # the mark draws scatter around it
        drawn = process.log_prob(times, mask, marks, mark_sample_key=jax.random.key(0))
        assert float(drawn) != float(got)
        assert float(drawn) == pytest.approx(expected, abs=5.0)
        # and the NumPyro wrapper forwards it
        wrapped = distributions.ThinningProcess(
            process.base, process.retention_fn, mean_retention_fn=mean_retention
        )
        assert float(wrapped.log_prob((times, mask, marks))) == float(got)

    def test_full_retention_is_the_base_process(self):
        times, mask, marks = _observed()
        base = _detected().base
        process = operators.ThinningProcess(base, lambda t, history, mark=None: 1.0)
        got = process.log_prob(
            times, mask, marks, mean_retention_fn=lambda t, history: jnp.asarray(1.0)
        )
        assert float(got) == pytest.approx(float(base.log_prob(times, mask, marks)))

    def test_it_sees_the_prefix_of_the_history(self):
        """p̄ = 1 before the event at t = 2 and 0 after: C = λ (T − 2)."""
        history = EventHistory(
            times=jnp.array([2.0, 5.0]), mask=jnp.array([True, False]), marks=None
        )
        got = retention_compensator(
            lambda t, history, mark: jnp.asarray(0.5),
            lambda t, history: jnp.asarray(RATE),
            history,
            5.0,
            breakpoints=jnp.array([2.0]),
            mean_retention_fn=lambda t, prefix: 1.0 - prefix.mask.any(),
        )
        assert float(got) == pytest.approx(RATE * 3.0, rel=1e-5)

    def test_refuses_a_key_too(self):
        times, mask, marks = _observed()
        with pytest.raises(ValueError, match="not both"):
            _detected().log_prob(
                times,
                mask,
                marks,
                mark_sample_key=jax.random.key(0),
                mean_retention_fn=lambda t, history: jnp.asarray(0.5),
            )

    def test_gradient_in_the_detection_curve(self):
        if not jax.config.jax_enable_x64:
            pytest.skip("a central difference needs float64")
        times, mask, marks = _observed()

        def total(steepness):
            log_p_bar = log_mean_retention(
                lambda m: jax.nn.log_sigmoid(steepness * jnp.log(m)),
                MARKS.log_prob,
                lambda m: jax.scipy.stats.norm.logsf(jnp.log(m)),
                (1e-6, 1e6),
            )
            return _detected(steepness).log_prob(
                times,
                mask,
                marks,
                mean_retention_fn=lambda t, history: jnp.exp(log_p_bar),
            )

        step = 1e-5
        numeric = float(total(2.0 + step) - total(2.0 - step)) / (2.0 * step)
        assert float(jax.grad(total)(2.0)) == pytest.approx(numeric, rel=1e-7)


class TestLogMeanRetention:
    @pytest.mark.parametrize("support", [(1e-6, 1e6), (1e-6, 1e3)])
    def test_lognormal_marks(self, support):
        """The second grid stops where P(M > m_hi) is 2.5e-12."""
        got = log_mean_retention(
            _log_detection,
            MARKS.log_prob,
            lambda m: jax.scipy.stats.norm.logsf(jnp.log(m)),
            support,
        )
        x64 = jax.config.jax_enable_x64
        assert float(got) == pytest.approx(
            np.log(_mean_detection()), rel=1e-8 if x64 else 1e-4
        )

    def test_the_tail_above_the_grid_is_kept(self):
        """A power law f = m⁻² above 1 keeps 1/m_hi of its mass above m_hi."""
        got = log_mean_retention(
            jnp.zeros_like,
            lambda m: -2.0 * jnp.log(m),
            lambda m: -jnp.log(m),
            (1.0, 5.0),
        )
        assert float(got) == pytest.approx(0.0, abs=1e-5)

    def test_it_does_not_underflow(self):
        """p = e⁻¹⁰⁰⁰ everywhere."""
        got = log_mean_retention(
            lambda m: jnp.full_like(m, -1000.0),
            MARKS.log_prob,
            lambda m: jax.scipy.stats.norm.logsf(jnp.log(m)),
            (1e-6, 1e6),
        )
        assert float(got) == pytest.approx(-1000.0, rel=1e-6)
