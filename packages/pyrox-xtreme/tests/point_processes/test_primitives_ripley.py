"""Tests for the estimators of K and g in `primitives.diagnostics_spatial`."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import random
from pyrox_xtreme.point_processes import RectangularDomain
from pyrox_xtreme.point_processes.primitives import (
    csr_ripleys_k,
    hpp_spatial_sample,
    ipp_spatial_sample_thinning,
    pair_correlation,
    raster_set_covariance,
    rectangle_set_covariance,
    ripleys_k,
)


BOX = RectangularDomain(jnp.array([-1.0, 2.0]), jnp.array([9.0, 8.0]))
R = jnp.array([0.5, 1.0, 2.0, 3.0])


def pattern(n: int = 40, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).uniform([-1.0, 2.0], [9.0, 8.0], (n, 2))


def pairs_by_hand(s: np.ndarray):
    """Every ordered pair: its distance and what the box shares at its lag."""
    lag = s[:, None] - s[None]
    away = np.hypot(lag[..., 0], lag[..., 1])
    gamma = (10.0 - np.abs(lag[..., 0])) * (6.0 - np.abs(lag[..., 1]))
    other = ~np.eye(len(s), dtype=bool)
    return away, gamma, other


class TestSetCovariance:
    def test_a_raster_of_a_box_is_the_box(self) -> None:
        box = rectangle_set_covariance(BOX)
        raster = raster_set_covariance(np.ones((20, 12), bool), 0.5)
        lags = jnp.array(
            [[0.0, 0.0], [1.0, -2.0], [0.3, 0.7], [-9.9, 5.8], [11.0, 0.0]]
        )
        np.testing.assert_allclose(raster(lags), box(lags), rtol=1e-4, atol=1e-3)
        assert float(raster(lags)[-1]) == 0.0

    def test_a_region_in_two_parts(self) -> None:
        # Two cells of side 2 with a gap of one cell: they meet at a lag of 4.
        gamma = raster_set_covariance(np.array([[True], [False], [True]]), 2.0)
        lags = jnp.array([[0.0, 0.0], [2.0, 0.0], [4.0, 0.0], [-3.0, 1.0]])
        np.testing.assert_allclose(gamma(lags), [8.0, 0.0, 4.0, 1.0], atol=1e-5)

    def test_unequal_cells(self) -> None:
        gamma = raster_set_covariance(np.ones((4, 5), bool), jnp.array([1.0, 0.5]))
        np.testing.assert_allclose(gamma(jnp.array([1.0, 0.5])), 6.0, rtol=1e-5)


class TestRipleysK:
    def test_matches_a_sum_over_all_pairs(self) -> None:
        s = pattern()
        away, gamma, other = pairs_by_hand(s)
        n = len(s)
        expected = [(other & (away <= r)).astype(float) / gamma for r in np.asarray(R)]
        expected = np.array([e.sum() for e in expected]) * 60.0**2 / (n * (n - 1))
        got = ripleys_k(
            jnp.asarray(s), jnp.ones(n, bool), R, rectangle_set_covariance(BOX)
        )
        np.testing.assert_allclose(got, expected, rtol=1e-4)

    def test_matches_a_sum_over_all_pairs_with_an_intensity(self) -> None:
        s = pattern()
        away, gamma, other = pairs_by_hand(s)
        lam = 0.2 + 0.1 * (s[:, 0] + 1.0)
        weight = 1.0 / (lam[:, None] * lam * gamma)
        expected = [weight[other & (away <= r)].sum() for r in np.asarray(R)]
        got = ripleys_k(
            jnp.asarray(s),
            jnp.ones(len(s), bool),
            R,
            rectangle_set_covariance(BOX),
            intensity=jnp.asarray(lam),
        )
        np.testing.assert_allclose(got, expected, rtol=1e-4)

    def test_a_distance_of_exactly_r_counts(self) -> None:
        s = jnp.array([[1.0, 4.0], [2.0, 4.0]])
        k = ripleys_k(
            s, jnp.ones(2, bool), jnp.array([0.99, 1.0]), rectangle_set_covariance(BOX)
        )
        np.testing.assert_allclose(k, [0.0, 60.0**2 / 54.0], rtol=1e-5)

    def test_events_at_one_place_count_from_zero(self) -> None:
        s = jnp.array([[1.0, 4.0], [1.0, 4.0]])
        k = ripleys_k(
            s, jnp.ones(2, bool), jnp.array([0.0]), rectangle_set_covariance(BOX)
        )
        np.testing.assert_allclose(k, [60.0], rtol=1e-5)

    @pytest.mark.parametrize("known", [False, True])
    def test_padding_changes_nothing(self, known: bool) -> None:
        s = pattern()
        lam = np.full(len(s), 0.7)
        padded = np.concatenate([s, np.tile([-1.0, 2.0], (9, 1))])
        # a padded slot may hold any intensity, zero included
        lam_padded = np.concatenate([lam, np.zeros(9)])
        mask = np.arange(len(padded)) < len(s)
        window = rectangle_set_covariance(BOX)
        for f in (
            lambda *a, **k: ripleys_k(*a, R, window, **k),
            lambda *a, **k: pair_correlation(*a, R, window, 0.4, **k),
        ):
            plain = f(
                jnp.asarray(s),
                jnp.ones(len(s), bool),
                intensity=jnp.asarray(lam) if known else None,
            )
            with_padding = f(
                jnp.asarray(padded),
                jnp.asarray(mask),
                intensity=jnp.asarray(lam_padded) if known else None,
            )
            np.testing.assert_allclose(with_padding, plain, rtol=1e-5)

    def test_no_pairs_give_zero(self) -> None:
        window = rectangle_set_covariance(BOX)
        s = jnp.full((3, 2), 4.0)
        for n in (0, 1):
            k = ripleys_k(s, jnp.arange(3) < n, R, window)
            np.testing.assert_array_equal(k, 0.0)

    def test_a_buffer_of_length_zero(self) -> None:
        window, none = rectangle_set_covariance(BOX), jnp.zeros(0, bool)
        s = jnp.zeros((0, 2))
        np.testing.assert_array_equal(ripleys_k(s, none, R, window), jnp.zeros(4))
        g = pair_correlation(s, none, R, window, 0.4)
        np.testing.assert_array_equal(g, jnp.zeros(4))

    def test_the_square_of_a_large_count_does_not_overflow(self) -> None:
        # n (n - 1) is past int32 here, the type of a count with x64 off
        from pyrox_xtreme.point_processes.primitives.diagnostics_spatial import (
            _pair_weights,
        )

        n = 50_000
        window = rectangle_set_covariance(BOX)
        with jax.enable_x64(False):
            s = jnp.zeros((n, 2), jnp.float32)
            pairs = _pair_weights(s, jnp.ones(n, bool), window, None)
            _, weight = pairs(jnp.asarray(0))
        np.testing.assert_allclose(weight[1], 60.0 / n / (n - 1), rtol=1e-3)

    def test_the_gradient_in_the_intensity_is_finite(self) -> None:
        s = jnp.asarray(pattern())
        mask = jnp.arange(len(s)) < 30

        def total(lam):
            return ripleys_k(
                s, mask, R, rectangle_set_covariance(BOX), intensity=lam
            ).sum()

        slope = jax.jit(jax.grad(total))(jnp.where(mask, 0.5, 0.0))
        assert bool(jnp.all(jnp.isfinite(slope)))
        np.testing.assert_array_equal(slope[30:], 0.0)


class TestPairCorrelation:
    def test_matches_a_sum_over_all_pairs(self) -> None:
        s = pattern()
        n, b = len(s), 0.4
        away, gamma, other = pairs_by_hand(s)
        away, gamma = away[other], gamma[other]
        expected = []
        for r in np.asarray(R):
            kernel = 0.75 * np.maximum(1 - ((r - away) / b) ** 2, 0) / b
            expected.append((kernel / (2 * np.pi * away * gamma)).sum())
        expected = np.array(expected) * 60.0**2 / (n * (n - 1))
        got = pair_correlation(
            jnp.asarray(s), jnp.ones(n, bool), R, rectangle_set_covariance(BOX), b
        )
        np.testing.assert_allclose(got, expected, rtol=1e-4)

    def test_events_at_one_place_are_left_out(self) -> None:
        s = jnp.array([[1.0, 4.0], [1.0, 4.0]])
        g = pair_correlation(
            s, jnp.ones(2, bool), jnp.array([0.1]), rectangle_set_covariance(BOX), 0.4
        )
        np.testing.assert_array_equal(g, 0.0)

    def test_the_gradient_in_the_places_is_finite(self) -> None:
        s = jnp.asarray(pattern())

        def total(s):
            return pair_correlation(
                s, jnp.ones(len(s), bool), R, rectangle_set_covariance(BOX), 0.4
            ).sum()

        assert bool(jnp.all(jnp.isfinite(jax.grad(total)(s))))


@pytest.mark.slow
class TestAgainstPoisson:
    """Averages over made patterns, within 4 standard errors of that average."""

    N = 400

    def _check(self, values, truth) -> None:
        values = np.asarray(values)
        error = values.std(0, ddof=1) / np.sqrt(len(values))
        assert np.all(np.abs(values.mean(0) - np.asarray(truth)) < 4 * error)

    def test_constant_intensity(self) -> None:
        window = rectangle_set_covariance(BOX)

        def one(key):
            # `n_events` is random, but its square is estimated without bias
            s, mask, _ = hpp_spatial_sample(key, 1.5, BOX, 200)
            return ripleys_k(s, mask, R, window), pair_correlation(
                s, mask, R, window, 0.4
            )

        k, g = jax.lax.map(one, random.split(random.key(0), self.N))
        self._check(k, csr_ripleys_k(R, 2))
        self._check(g, jnp.ones_like(R))

    def test_a_known_intensity_on_a_region_with_a_corner_missing(self) -> None:
        inside = np.ones((10, 6), bool)
        inside[5:, 3:] = False
        window = raster_set_covariance(inside, 1.0)
        cells = jnp.asarray(inside)

        def log_intensity(s):
            i = jnp.clip(jnp.floor(s - BOX.lo).astype(int), 0, jnp.array([9, 5]))
            return jnp.where(cells[i[..., 0], i[..., 1]], 0.2 * s[..., 0], -jnp.inf)

        def one(key):
            s, mask, _ = ipp_spatial_sample_thinning(
                key, log_intensity, BOX, jnp.exp(1.8), 700
            )
            lam = jnp.exp(log_intensity(s))
            return ripleys_k(s, mask, R, window, intensity=lam), ripleys_k(
                s, mask, R, window
            )

        known, constant = jax.lax.map(one, random.split(random.key(1), self.N))
        self._check(known, csr_ripleys_k(R, 2))
        # compared with a constant rate the same patterns look clustered
        assert np.all(np.asarray(constant).mean(0) > 1.05 * csr_ripleys_k(R, 2))


def test_numpy_locations_work_as_jax_ones_do() -> None:
    s, mask, gamma = pattern(), np.ones(40, bool), rectangle_set_covariance(BOX)
    np.testing.assert_array_equal(
        ripleys_k(s, mask, np.asarray(R), gamma),
        ripleys_k(jnp.asarray(s), mask, R, gamma),
    )
    np.testing.assert_array_equal(
        pair_correlation(s, mask, np.asarray(R), gamma, 0.5),
        pair_correlation(jnp.asarray(s), mask, R, gamma, 0.5),
    )
