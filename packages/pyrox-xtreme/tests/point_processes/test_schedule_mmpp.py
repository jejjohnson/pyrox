"""ScheduleRetention, the retention protocol and the Markov-modulated Poisson source.

The statistical oracles are the numbers of §5 of the GeoStack design page
``docs/design/missing_operators.md`` (jejjohnson/geostack#371): the detected
fraction of a thinned marked source against schedule × clear sky × 𝔼[P_d],
and the on–off source's chance of an event within a week (0.355 in closed
form against 0.354 in 20,000 simulations).
"""

from __future__ import annotations

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from pyrox_xtreme.point_processes import constant_mark_distribution
from pyrox_xtreme.point_processes.operators import (
    AbstractRetention,
    HomogeneousPoissonProcess,
    MarkedTemporalPointProcess,
    MarkovModulatedPoisson,
    ProductRetention,
    ScheduleRetention,
    ThinningProcess,
)
from pyrox_xtreme.point_processes.primitives import (
    hpp_log_prob,
    mmpp_forward_filter,
    mmpp_no_event_log_prob,
)
from scipy.linalg import expm


# The on–off source of §5: on 2 days in 20, 5 events per day while on.
ALPHA, BETA, RATE_ON = 1 / 18, 1 / 2, 5.0


def pod(q):
    """Logistic probability of detection, mid-point 400 kg/h, scale 80 kg/h."""
    return 1.0 / (1.0 + jnp.exp(-(q - 400.0) / 80.0))


def expected_pod() -> float:
    """𝔼_f[P_d(q)] under LogNormal(log 300, 1), by Gauss–Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(64)
    return float(np.sum(w / w.sum() * pod(np.exp(np.log(300.0) + x))))


def dense_mmpp_likelihood(generator, rates, pi0, events, T, retention, cuts):
    """π₀ ∏ [exp(Δ (G − p̄ Λ)) p̄ Λ] … 1 in float64, segment by segment."""
    generator = np.asarray(generator, dtype=np.float64)
    lam = np.diag(np.asarray(rates, dtype=np.float64))
    nodes = np.unique(np.concatenate([[0.0, T], np.clip(cuts, 0.0, T), events]))
    v = np.asarray(pi0, dtype=np.float64)
    for a, b in itertools.pairwise(nodes):
        p = float(retention(0.5 * (a + b)))
        v = v @ expm((b - a) * (generator - p * lam))
        if np.any(np.isclose(b, events)):
            v = v @ (float(retention(b)) * lam)
    return v


class TestScheduleRetention:
    def setup_method(self):
        # A 5-day revisit over a year with 40 % cloud and 6-hour events.
        self.times = 2.5 + 5.0 * jnp.arange(73.0)
        self.schedule = ScheduleRetention(self.times, jnp.full(73, 0.4), 0.25)

    def test_closed_form(self):
        t = jnp.array([2.2, 2.25, 2.4, 2.5, 2.6, 3.0, 7.4])
        expected = jnp.array([0.0, 0.6, 0.6, 0.6, 0.0, 0.0, 0.6])
        np.testing.assert_allclose(self.schedule(t), expected, atol=1e-6)

    def test_two_overpasses_in_one_event(self):
        # 1 − c₁ c₂ when both overpasses fall in [t, t + d].
        schedule = ScheduleRetention(jnp.array([1.0, 1.1]), jnp.array([0.5, 0.2]), 0.25)
        assert float(schedule(0.9)) == pytest.approx(1 - 0.5 * 0.2, abs=1e-6)
        assert float(schedule(1.05)) == pytest.approx(1 - 0.2, abs=1e-6)

    def test_window_mean_is_duty_times_clear_sky(self):
        # Exact: ∫ p_sched / T = K d (1 − c) / T, here d / revisit × 0.6 = 0.03.
        breakpoints = self.schedule.breakpoints()
        nodes = jnp.sort(jnp.concatenate([jnp.array([0.0, 365.0]), breakpoints]))
        mids = 0.5 * (nodes[1:] + nodes[:-1])
        mean = jnp.sum(self.schedule(mids) * jnp.diff(nodes)) / 365.0
        assert float(mean) == pytest.approx(0.25 / 5.0 * 0.6, rel=1e-5)

    def test_rejects_mismatched_cloud_fraction(self):
        with pytest.raises(ValueError, match="cloud_fraction"):
            ScheduleRetention(jnp.zeros(3), jnp.zeros(2), 0.25)

    def test_gradient_in_cloud_fraction(self):
        grad = jax.grad(lambda c: ScheduleRetention(self.times, c, 0.25)(2.4))(
            jnp.full(73, 0.4)
        )
        expected = jnp.zeros(73).at[0].set(-1.0)
        np.testing.assert_allclose(grad, expected, atol=1e-6)


class TestRetentionProduct:
    def setup_method(self):
        self.schedule = ScheduleRetention(jnp.array([1.0]), jnp.array([0.4]), 0.25)

    def test_product_with_constant_callable_and_retention(self):
        detect = lambda t, h=None, q=None: pod(q)
        product = 0.5 * self.schedule * detect
        assert isinstance(product, ProductRetention)
        assert len(product.factors) == 3
        p = product(0.9, None, jnp.asarray(400.0))
        assert float(p) == pytest.approx(0.5 * 0.6 * 0.5, abs=1e-6)

    def test_breakpoints_are_the_union(self):
        other = ScheduleRetention(jnp.array([3.0]), jnp.array([0.0]), 0.5)
        np.testing.assert_allclose(
            jnp.sort((self.schedule * other * 0.3).breakpoints()),
            jnp.array([0.75, 1.0, 2.5, 3.0]),
        )

    def test_is_the_thinning_protocol(self):
        assert isinstance(self.schedule, AbstractRetention)
        base = HomogeneousPoissonProcess(2.0, 5.0)
        thinned = ThinningProcess(base, retention_fn=self.schedule * 0.5)
        times = jnp.array([0.9, 5.0])
        mask = jnp.array([True, False])
        # p = 0.3 at 0.9; ∫ p λ = 0.3 · 2 · 0.25 over the overpass window.
        expected = np.log(0.3 * 2.0) - 0.3 * 2.0 * 0.25
        assert float(thinned.log_prob(times, mask)) == pytest.approx(expected, rel=1e-5)

    @pytest.mark.parametrize("revisit", [16.0, 7.3, 5.0])
    def test_thinning_compensator_is_exact_on_the_default_grid(self, revisit):
        # The 100-node grid is 3.7 days apart and the windows 0.25 days wide;
        # the schedule's breakpoints make the compensator exact. With no
        # events, log L = −∫ p λ = −λ · 0.5 · K d (1 − c).
        overpasses = jnp.arange(revisit / 2, 365.0, revisit)
        schedule = ScheduleRetention(overpasses, jnp.full(overpasses.shape, 0.4), 0.25)
        base = HomogeneousPoissonProcess(0.5, 365.0)
        thinned = ThinningProcess(base, retention_fn=schedule * 0.5)
        expected = -0.5 * 0.5 * overpasses.shape[0] * 0.25 * 0.6
        got = thinned.log_prob(jnp.array([365.0]), jnp.array([False]))
        # The base term −λT = −182.5 cancels most of the correction, so float32
        # rounding of numbers near 182 (about 2 × 10⁻⁵) sets the tolerance.
        assert float(got) == pytest.approx(expected, abs=1e-4)


class TestNoEventLogProb:
    def test_design_page_number(self):
        source = MarkovModulatedPoisson(ALPHA, BETA, RATE_ON, 365.0)
        pi = source.stationary_state_probs()
        p = 1.0 - jnp.exp(source.log_prob_no_event(pi, 7.0))
        assert round(float(p), 3) == 0.355
        assert float(source.emitting_fraction()) == pytest.approx(0.1, rel=1e-6)
        # A Poisson source with the same mean rate says 0.970.
        poisson = 1.0 - np.exp(-float(source.mean_rate()) * 7.0)
        assert round(poisson, 3) == 0.970

    @pytest.mark.parametrize("horizon", [0.5, 7.0, 30.0])
    def test_matches_dense_expm(self, horizon):
        generator = np.array([[-0.3, 0.2, 0.1], [0.5, -0.7, 0.2], [0.1, 0.4, -0.5]])
        rates = np.array([0.0, 1.5, 4.0])
        pi = np.array([0.2, 0.5, 0.3])
        expected = np.log(
            pi @ expm(horizon * (generator - np.diag(rates))) @ np.ones(3)
        )
        got = mmpp_no_event_log_prob(
            jnp.asarray(generator), jnp.asarray(rates), jnp.asarray(pi), horizon
        )
        assert float(got) == pytest.approx(expected, rel=1e-5, abs=1e-6)

    def test_finite_over_a_year_where_expm_underflows(self):
        # exp(365 (G − Λ)) is about e^(−330) here: 0 in float32 and float64 alike
        # is avoided only by renormalising; the oracle is the eigen form in log space.
        a, b, lam = 1.0, 0.5, 5.0
        generator = np.array([[-a, a], [b, -b]])
        sub = generator - np.diag([0.0, lam])
        mu, vec = np.linalg.eig(sub)
        top = np.argmax(mu.real)
        pi = np.array([b, a]) / (a + b)
        coeffs = (pi @ vec) * (np.linalg.inv(vec) @ np.ones(2))
        expected = 365.0 * mu[top].real + np.log(
            np.sum(coeffs.real * np.exp(365.0 * (mu.real - mu[top].real)))
        )
        got = mmpp_no_event_log_prob(
            jnp.asarray(generator), jnp.array([0.0, lam]), jnp.asarray(pi), 365.0
        )
        assert np.isfinite(float(got))
        assert float(got) == pytest.approx(expected, rel=1e-4)


class TestForwardFilter:
    def setup_method(self):
        self.source = MarkovModulatedPoisson(0.2, 0.5, 3.0, 10.0)
        self.times = jnp.array([1.3, 1.4, 4.05, 10.0, 10.0])
        self.mask = jnp.array([True, True, True, False, False])
        self.schedule = ScheduleRetention(
            jnp.array([1.5, 4.2, 7.0]), jnp.array([0.3, 0.0, 0.6]), 0.25
        )

    def _dense(self, retention, cuts=()):
        v = dense_mmpp_likelihood(
            self.source.generator(),
            self.source.rates(),
            self.source.stationary_state_probs(),
            np.asarray(self.times[:3]),
            10.0,
            retention,
            np.asarray(cuts),
        )
        return np.log(v.sum()), v / v.sum()

    def test_unthinned_matches_dense(self):
        log_prob, state = self._dense(lambda t: 1.0)
        got = self.source.log_prob(self.times, self.mask)
        assert float(got) == pytest.approx(log_prob, rel=1e-5)
        np.testing.assert_allclose(
            self.source.filter_state(self.times, self.mask), state, rtol=1e-5
        )

    def test_schedule_retention_is_exact_on_its_breakpoints(self):
        retention = self.schedule * 0.4
        log_prob, state = self._dense(
            lambda t: float(retention(t)), self.schedule.breakpoints()
        )
        got = self.source.log_prob(self.times, self.mask, retention)
        assert float(got) == pytest.approx(log_prob, rel=1e-5)
        np.testing.assert_allclose(
            self.source.filter_state(self.times, self.mask, retention),
            state,
            rtol=1e-5,
        )

    def test_always_on_is_poisson(self):
        # β = 0 with the chain started on: an HPP of rate λ_on.
        source = MarkovModulatedPoisson(
            0.2, 0.0, 3.0, 10.0, initial_state_probs=jnp.array([0.0, 1.0])
        )
        expected = hpp_log_prob(3, 3.0, 10.0)
        got = source.log_prob(self.times, self.mask)
        assert float(got) == pytest.approx(float(expected), rel=1e-5)

    def test_padding_is_inert(self):
        short = self.source.log_prob(self.times[:3], self.mask[:3])
        padded = self.source.log_prob(self.times, self.mask)
        assert float(short) == pytest.approx(float(padded), rel=1e-6)

    def test_gradient_and_jit(self):
        def loss(rate_on):
            source = eqx.tree_at(lambda s: s.rate_on, self.source, rate_on)
            return source.log_prob(self.times, self.mask, self.schedule * 0.4)

        grad = jax.jit(jax.grad(loss))(jnp.asarray(3.0))
        eps = 1e-3
        fd = (loss(3.0 + eps) - loss(3.0 - eps)) / (2 * eps)
        assert np.isfinite(float(grad))
        assert float(grad) == pytest.approx(float(fd), rel=2e-2)

    def test_primitive_matches_operator(self):
        log_prob, state = mmpp_forward_filter(
            self.source.generator(),
            self.source.rates(),
            self.source.stationary_state_probs(),
            self.times,
            self.mask,
            10.0,
        )
        assert float(log_prob) == pytest.approx(
            float(self.source.log_prob(self.times, self.mask))
        )
        assert float(jnp.sum(state)) == pytest.approx(1.0, abs=1e-6)


class TestSampler:
    def test_mask_is_a_contiguous_prefix(self):
        source = MarkovModulatedPoisson(ALPHA, BETA, RATE_ON, 60.0)
        times, mask, _ = source.sample(jax.random.PRNGKey(0), 64)
        n = int(jnp.sum(mask))
        assert bool(jnp.all(mask[:n])) and not bool(jnp.any(mask[n:]))
        assert bool(jnp.all(jnp.diff(times[:n]) >= 0))
        assert bool(jnp.all(times[n:] == 60.0))

    def test_default_buffer_covers_the_window(self):
        # R T = (λ_on + β) T = 330 epochs over 60 days; the default leaves
        # six Poisson standard deviations of room, and n_events counts them.
        source = MarkovModulatedPoisson(ALPHA, BETA, RATE_ON, 60.0)
        n_epochs = source.sample(jax.random.PRNGKey(0), 64)[2]
        assert 250 < int(n_epochs) < 330 + 6 * np.sqrt(330) + 10

    def test_truncated_window_raises(self):
        source = MarkovModulatedPoisson(ALPHA, BETA, RATE_ON, 60.0)
        with pytest.raises(eqx.EquinoxRuntimeError, match="max_candidates"):
            jax.block_until_ready(
                source.sample(jax.random.PRNGKey(0), 64, max_candidates=100)
            )

    def test_traced_parameters_need_max_candidates(self):
        source = MarkovModulatedPoisson(ALPHA, BETA, RATE_ON, 60.0)
        with pytest.raises(ValueError, match="max_candidates"):
            jax.jit(lambda s, k: s.sample(k, 64))(source, jax.random.PRNGKey(0))


@pytest.mark.slow
class TestStatisticalOracles:
    def test_detected_fraction_is_the_thinning_product(self):
        # §5: 0.5 events/day, 6-hour events, 5-day revisit, 40 % cloud,
        # logistic P_d (400 kg/h), lognormal sizes (median 300 kg/h).
        n_years, rate, window = 400, 0.5, 365.0
        schedule = ScheduleRetention(
            2.5 + 5.0 * jnp.arange(73.0), jnp.full(73, 0.4), 0.25
        )
        base = MarkedTemporalPointProcess(
            HomogeneousPoissonProcess(rate, window),
            constant_mark_distribution(dist.LogNormal(jnp.log(300.0), 1.0)),
        )
        detect = lambda t, h=None, q=None: pod(q)
        observed = ThinningProcess(base, retention_fn=schedule * detect)
        keys = jax.random.split(jax.random.PRNGKey(0), n_years)
        _, mask, _ = jax.jit(jax.vmap(lambda k: observed.sample(k, 260)))(keys)
        detected = int(jnp.sum(mask))

        fraction = 0.25 / 5.0 * 0.6 * expected_pod()
        assert round(fraction, 4) == 0.0125
        # Thinned Poisson counts are Poisson: the standard error is √mean.
        mean = n_years * rate * window * fraction
        assert abs(detected - mean) < 4 * np.sqrt(mean)

    def test_week_occurrence_matches_closed_form(self):
        trials, horizon = 20_000, 7.0
        source = MarkovModulatedPoisson(ALPHA, BETA, RATE_ON, horizon)
        keys = jax.random.split(jax.random.PRNGKey(1), trials)
        # Epochs arrive at 5.5 per day, 38.5 expected in a week: 128 is ample.
        mask = jax.jit(jax.vmap(lambda k: source.sample(k, 64, max_candidates=128)[1]))(
            keys
        )
        simulated = float(jnp.mean(jnp.any(mask, axis=-1)))
        pi = source.stationary_state_probs()
        closed = 1.0 - float(jnp.exp(source.log_prob_no_event(pi, horizon)))
        # Bernoulli trials: four standard errors of √(p (1 − p) / n).
        assert abs(simulated - closed) < 4 * np.sqrt(closed * (1 - closed) / trials)

    def test_default_sampler_mean_count_over_a_year(self):
        # 𝔼[N(0, T]] = λ_on π_on T = 182.5 from a stationary start. Counts of
        # an episodic source are overdispersed, so the bound is four standard
        # errors of the sample mean, from the sample's own spread.
        runs, window = 1000, 365.0
        source = MarkovModulatedPoisson(ALPHA, BETA, RATE_ON, window)
        keys = jax.random.split(jax.random.PRNGKey(3), runs)
        # A count sd of about 56 puts 640 eight standard deviations above 182.5.
        _, mask, _ = jax.jit(jax.vmap(lambda k: source.sample(k, 640)))(keys)
        counts = jnp.sum(mask, axis=-1)
        assert int(jnp.max(counts)) < 640
        expected = float(source.mean_rate()) * window
        se = float(jnp.std(counts)) / np.sqrt(runs)
        assert abs(float(jnp.mean(counts)) - expected) < 4 * se

    def test_filter_recovers_emitting_fraction_only_with_mark_average(self):
        # The source starts stationary, so 𝔼[Pr(Z(T) = on | detections)] = π_on
        # exactly when the filter's observation model is the sampler's.
        runs, window = 2000, 30.0
        source = MarkovModulatedPoisson(
            ALPHA, BETA, RATE_ON, window, n_integration_points=16
        )
        schedule = ScheduleRetention(1.0 + jnp.arange(30.0), jnp.full(30, 0.4), 0.25)
        base = MarkedTemporalPointProcess(
            source, constant_mark_distribution(dist.LogNormal(jnp.log(300.0), 1.0))
        )
        detect = lambda t, h=None, q=None: pod(q)
        observed = ThinningProcess(base, retention_fn=schedule * detect)
        mark_averaged = schedule * expected_pod()

        def run(key):
            times, mask, _ = observed.sample(key, 64, max_candidates=512)
            averaged = source.filter_state(times, mask, mark_averaged)[1]
            schedule_only = source.filter_state(times, mask, schedule)[1]
            return averaged, schedule_only

        keys = jax.random.split(jax.random.PRNGKey(2), runs)
        averaged, schedule_only = jax.jit(jax.vmap(run))(keys)
        pi_on = float(source.emitting_fraction())
        # Four standard errors of the mean over the runs.
        se_averaged = float(jnp.std(averaged)) / np.sqrt(runs)
        se_schedule = float(jnp.std(schedule_only)) / np.sqrt(runs)
        assert abs(float(jnp.mean(averaged)) - pi_on) < 4 * se_averaged
        assert float(jnp.mean(schedule_only)) < pi_on - 4 * se_schedule
