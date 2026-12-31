"""Tests for :mod:`pyrox_xtreme.point_processes.primitives.hawkes_spatiotemporal`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from jax import random
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.primitives import (
    stpp_hawkes_compensator,
    stpp_hawkes_intensity,
    stpp_hawkes_lambda_max,
    stpp_hawkes_log_prob,
    stpp_hawkes_sample,
)


class TestStppHawkesIntensity:
    @pytest.mark.slow
    def test_no_history_returns_baseline(self) -> None:
        # With an empty mask, intensity == mu everywhere.
        s = jnp.array([1.0, 2.0])
        t = jnp.asarray(1.5)
        locs = jnp.zeros((4, 2))
        times = jnp.zeros((4,))
        mask = jnp.zeros((4,), dtype=jnp.bool_)
        lam = stpp_hawkes_intensity(
            s, t, locs, times, mask, mu=0.3, alpha=0.5, beta=2.0, sigma=0.5
        )
        assert jnp.allclose(lam, 0.3)

    def test_excitation_decays_in_time(self) -> None:
        # Same spatial position; later query time → lower contribution.
        s = jnp.array([1.0, 1.0])
        locs = jnp.array([[1.0, 1.0], [0.0, 0.0]])
        times = jnp.array([0.5, 0.0])
        mask = jnp.array([True, False])
        lam_close = stpp_hawkes_intensity(
            s,
            jnp.asarray(0.6),
            locs,
            times,
            mask,
            mu=0.0,
            alpha=1.0,
            beta=2.0,
            sigma=0.5,
        )
        lam_far = stpp_hawkes_intensity(
            s,
            jnp.asarray(2.0),
            locs,
            times,
            mask,
            mu=0.0,
            alpha=1.0,
            beta=2.0,
            sigma=0.5,
        )
        assert lam_close > lam_far


class TestStppHawkesCompensator:
    def test_zero_alpha_recovers_homogeneous(self) -> None:
        spatial = RectangularDomain.from_size(jnp.array([3.0, 3.0]))
        temporal = TemporalDomain.from_duration(2.0)
        locs = jnp.zeros((4, 2))
        times = jnp.zeros((4,))
        mask = jnp.zeros((4,), dtype=jnp.bool_)
        Lambda = stpp_hawkes_compensator(
            locs,
            times,
            mask,
            mu=0.4,
            alpha=0.0,
            beta=1.0,
            sigma=0.5,
            spatial=spatial,
            temporal=temporal,
        )
        # μ |D| T = 0.4 * 9 * 2 = 7.2
        assert jnp.allclose(Lambda, 7.2)

    def test_excitation_adds_alpha_for_old_events(self) -> None:
        # An event at t=0 with β·(T-t)=β·T → temporal factor → 1 in the
        # limit; with boundary_correction=False the spatial factor is 1
        # too. Then excitation term = α·n.
        spatial = RectangularDomain.from_size(jnp.array([3.0, 3.0]))
        temporal = TemporalDomain.from_duration(100.0)
        locs = jnp.array([[1.0, 1.0]])
        times = jnp.array([0.0])
        mask = jnp.array([True])
        Lambda_zero = stpp_hawkes_compensator(
            locs,
            times,
            mask,
            mu=0.0,
            alpha=0.5,
            beta=1.0,
            sigma=0.5,
            spatial=spatial,
            temporal=temporal,
            boundary_correction=False,
        )
        assert jnp.allclose(Lambda_zero, 0.5, rtol=1e-5)


class TestStppHawkesLogProb:
    @pytest.mark.slow
    def test_zero_alpha_matches_hpp_log_prob(self) -> None:
        # alpha → 0 collapses to homogeneous: ∑ log μ - μ |D| T.
        from pyrox_xtreme.point_processes.primitives import hpp_spatiotemporal_log_prob

        spatial = RectangularDomain.from_size(jnp.array([3.0, 3.0]))
        temporal = TemporalDomain.from_duration(2.0)
        locs = jnp.array([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]])
        times = jnp.array([0.2, 1.0, 0.0])
        mask = jnp.array([True, True, False])

        hawkes_lp = stpp_hawkes_log_prob(
            locs,
            times,
            mask,
            mu=0.5,
            alpha=0.0,
            beta=1.0,
            sigma=0.5,
            spatial=spatial,
            temporal=temporal,
            boundary_correction=False,
        )
        hpp_lp = hpp_spatiotemporal_log_prob(
            jnp.sum(mask), 0.5, spatial.volume(), temporal.duration
        )
        assert jnp.allclose(hawkes_lp, hpp_lp, rtol=1e-5)

    @pytest.mark.slow
    def test_grad_through_mu(self) -> None:
        spatial = RectangularDomain.from_size(jnp.array([3.0, 3.0]))
        temporal = TemporalDomain.from_duration(2.0)
        locs = jnp.array([[1.0, 1.0], [2.0, 2.0], [1.5, 0.5]])
        times = jnp.array([0.2, 1.0, 1.5])
        mask = jnp.array([True, True, True])

        def loss(mu):
            return stpp_hawkes_log_prob(
                locs,
                times,
                mask,
                mu=mu,
                alpha=0.1,
                beta=1.0,
                sigma=0.5,
                spatial=spatial,
                temporal=temporal,
            )

        grad = jax.grad(loss)(0.3)
        assert jnp.isfinite(grad)


class TestStppHawkesSample:
    @pytest.mark.slow
    def test_alpha_zero_matches_hpp_count(self) -> None:
        spatial = RectangularDomain.from_size(jnp.array([4.0, 4.0]))
        temporal = TemporalDomain.from_duration(5.0)
        keys = random.split(random.PRNGKey(42), 200)

        def draw(k):
            return stpp_hawkes_sample(
                k,
                mu=0.5,
                alpha=1e-6,
                beta=1.0,
                sigma=0.5,
                spatial=spatial,
                temporal=temporal,
                max_events=256,
            )[3]

        counts = jax.vmap(draw)(keys)
        # E[N] = μ |D| T = 0.5 * 16 * 5 = 40
        assert jnp.abs(jnp.mean(counts.astype(jnp.float32)) - 40.0) < 1.5

    @pytest.mark.slow
    def test_subcritical_run_finite(self) -> None:
        spatial = RectangularDomain.from_size(jnp.array([4.0, 4.0]))
        temporal = TemporalDomain.from_duration(2.0)
        locs, times, mask, n = stpp_hawkes_sample(
            random.PRNGKey(0),
            mu=0.2,
            alpha=0.3,
            beta=1.0,
            sigma=0.5,
            spatial=spatial,
            temporal=temporal,
            max_events=128,
        )
        assert n >= 0
        assert jnp.all(times[mask] >= temporal.t0)
        assert jnp.all(times[mask] < temporal.t1 + 1e-6)
        assert jnp.all(jnp.isfinite(locs))

    @pytest.mark.slow
    def test_reaches_the_end_of_a_long_window(self) -> None:
        # The sampler had a budget of proposals under a bound that grew with
        # every event: here it stopped after 3 of the 50 days, with 31 events.
        temporal = TemporalDomain.from_duration(50.0)
        alpha, beta = 0.7, 2.0
        draws = jax.vmap(
            lambda k: stpp_hawkes_sample(
                k,
                mu=0.05,
                alpha=alpha,
                beta=beta,
                sigma=0.01,  # so narrow that no child leaves the box
                spatial=RectangularDomain.from_size(jnp.array([10.0, 10.0])),
                temporal=temporal,
                max_events=2048,
            )
        )(random.split(random.PRNGKey(0), 40))
        counts = draws[3].astype(jnp.float32)
        assert int(counts.max()) < 2048
        # E[N] of a temporal Hawkes process with own rate μ|D| = 5
        gap = beta * (1 - alpha)
        early = alpha / gap * (1 - jnp.exp(-gap * 50.0))
        expected = 5.0 * (50.0 - early) / (1 - alpha)
        assert jnp.abs(counts.mean() - expected) < 4 * counts.std() / 40**0.5
        last = jnp.where(draws[2], draws[1], 0.0).max(axis=1)
        assert last.min() > 45.0

    @pytest.mark.slow
    def test_draws_have_a_score_of_zero_mean(self) -> None:
        # At the true parameters the gradient of the log-likelihood has mean
        # zero. That holds the rate, the children, their wait, their distance
        # and the edge of the box against the closed-form likelihood.
        spatial = RectangularDomain.from_size(jnp.array([3.0, 2.0]))
        temporal = TemporalDomain(1.0, 9.0)
        truth = jnp.array([0.5, 0.6, 1.5, 0.4])
        n = 1000

        def score(k):
            locs, times, mask, count = stpp_hawkes_sample(
                k, *truth, spatial, temporal, max_events=200
            )
            grad = jax.grad(
                lambda q: stpp_hawkes_log_prob(locs, times, mask, *q, spatial, temporal)
            )(truth)
            return grad, count

        scores, counts = jax.vmap(score)(random.split(random.PRNGKey(3), n))
        assert int(counts.max()) < 200
        # 4 standard errors of the mean
        assert jnp.all(jnp.abs(scores.mean(axis=0)) < 4 * scores.std(axis=0) / n**0.5)

    @pytest.mark.slow
    def test_same_record_far_from_the_origin(self) -> None:
        # At t = 7e5 a float32 has a spacing of 1/16: a clock that adds short
        # waits there drifts, and the count came out 17 % too high.
        def draw(start):
            return stpp_hawkes_sample(
                random.PRNGKey(0),
                mu=1.0,
                alpha=0.5,
                beta=2.0,
                sigma=0.1,
                spatial=RectangularDomain.from_size(jnp.array([4.0, 4.0])),
                temporal=TemporalDomain(start, start + 10.0),
                max_events=1000,
            )

        near, far = draw(0.0), draw(7e5)
        assert int(near.n_events) == int(far.n_events) < 1000
        assert jnp.array_equal(near.locations, far.locations)
        assert float(far.times[far.mask].max()) < 7e5 + 10.0

    @pytest.mark.slow
    def test_float32_parameters_in_a_default_box(self) -> None:
        # With x64 on, the box is float64 and the parameters are not.
        out = stpp_hawkes_sample(
            random.PRNGKey(0),
            *jnp.array([0.5, 0.5, 1.0, 0.5], dtype=jnp.float32),
            spatial=RectangularDomain.from_size(jnp.array([2.0, 2.0])),
            temporal=TemporalDomain.from_duration(2.0),
            max_events=32,
        )
        assert out.locations.dtype == out.times.dtype == jnp.zeros(()).dtype

    @pytest.mark.slow
    def test_full_buffer_is_reported_and_sorted(self) -> None:
        _, times, mask, n = stpp_hawkes_sample(
            random.PRNGKey(0),
            mu=5.0,
            alpha=0.5,
            beta=1.0,
            sigma=0.5,
            spatial=RectangularDomain.from_size(jnp.array([4.0, 4.0])),
            temporal=TemporalDomain.from_duration(10.0),
            max_events=16,
        )
        assert int(n) == 16
        assert bool(mask.all())
        assert bool((jnp.diff(times) >= 0).all())
        assert float(times[-1]) < 10.0


class TestLambdaMax:
    def test_monotone_in_n(self) -> None:
        a = stpp_hawkes_lambda_max(0, mu=0.5, alpha=0.5, beta=1.0, sigma=0.5, n_dims=2)
        b = stpp_hawkes_lambda_max(10, mu=0.5, alpha=0.5, beta=1.0, sigma=0.5, n_dims=2)
        assert b > a
