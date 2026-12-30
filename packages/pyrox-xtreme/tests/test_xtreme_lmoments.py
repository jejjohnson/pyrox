"""Sample L-moments, and the GEV and GPD fitted by them.

The oracle is NumPy: L-moments from their definition as an average over all
subsamples, and quantiles from ``scipy.stats``.
"""

from __future__ import annotations

from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from pyrox_xtreme import gev_fit_l_moments, gpd_fit_l_moments, sample_l_moments


RECORD = np.array([43.2, 41.7, 40.7, 42.3, 46.6, 40.5, 42.6, 44.3, 43.1, 38.4])


def by_definition(x):
    """ℓ₁, ℓ₂, τ₃, τ₄ as averages over all subsamples of 1 to 4 values."""
    weights = {1: [1], 2: [-1, 1], 3: [1, -2, 1], 4: [-1, 3, -3, 1]}
    ell = {
        r: np.mean([np.dot(w, s) for s in combinations(np.sort(x), r)]) / r
        for r, w in weights.items()
    }
    return np.array([ell[1], ell[2], ell[3] / ell[2], ell[4] / ell[2]])


def population_skewness(shape):
    """τ₃ of a GEV, from its probability-weighted moments."""
    if shape == 0:
        return 2 * np.log(3) / np.log(2) - 3
    return 2 * np.expm1(shape * np.log(3)) / np.expm1(shape * np.log(2)) - 3


def with_skewness(t3):
    """Three values with that L-skewness: 0, a and 1 have τ₃ = 1 - 2a."""
    return jnp.array([0.0, (1 - t3) / 2, 1.0])


class TestSampleLMoments:
    def test_matches_the_definition(self):
        got = np.array(sample_l_moments(jnp.asarray(RECORD)))
        np.testing.assert_allclose(got, by_definition(RECORD), rtol=1e-4)

    def test_does_not_depend_on_the_order(self):
        a = sample_l_moments(jnp.asarray(RECORD))
        b = sample_l_moments(jnp.asarray(RECORD[::-1].copy()))
        np.testing.assert_allclose(np.array(a), np.array(b), rtol=1e-5, atol=1e-6)

    def test_a_mask_leaves_values_out(self):
        gaps = jnp.asarray(np.r_[np.nan, RECORD, np.nan, 99.0])
        kept = jnp.asarray(np.r_[False, np.ones(10, bool), False, False])
        got = np.array(sample_l_moments(gaps, mask=kept))
        np.testing.assert_allclose(got, by_definition(RECORD), rtol=1e-4)

    def test_a_large_offset_costs_no_precision(self):
        """ℓ₂ and the ratios don't see the location, in float32 either."""
        x = jnp.asarray(RECORD - 40.0)
        moved = jnp.asarray(RECORD - 40.0 + 1024.0)
        a, b = sample_l_moments(x)[1:], sample_l_moments(moved)[1:]
        np.testing.assert_allclose(np.array(a), np.array(b), atol=1e-3)

    def test_a_nan_in_the_sample_propagates(self):
        got = sample_l_moments(jnp.asarray(np.r_[RECORD, np.nan]))
        assert np.isnan(np.array(got)).all()

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_too_few_values_give_nan(self, n):
        got = np.array(sample_l_moments(jnp.asarray(RECORD[:n])))
        assert np.isfinite(got[:n]).all()
        assert np.isnan(got[n:]).all()

    @pytest.mark.parametrize("value", [0.1, 3.6, 41.3])
    def test_equal_values_have_no_spread(self, value):
        l1, l2, t3, t4 = sample_l_moments(jnp.full(30, value))
        assert float(l1) == pytest.approx(value, rel=1e-6)
        assert float(l2) == 0.0
        assert np.isnan(t3) and np.isnan(t4)


class TestGevFit:
    @pytest.mark.parametrize(
        "record", [[1.0, 3.0], [0.1] * 30, [5.3, 0.0, 0.0, 0.0], [1.0, np.nan, 2, 3]]
    )
    def test_a_record_that_no_gev_shares_gives_nan(self, record):
        assert np.isnan(np.array(gev_fit_l_moments(jnp.array(record)))).all()

    def test_every_gradient_is_finite_beside_a_masked_nan(self):
        x = jnp.asarray(np.r_[RECORD, np.nan])
        kept = jnp.asarray(np.r_[np.ones(10, bool), False])
        got = jax.jacobian(lambda v: jnp.stack(gev_fit_l_moments(v, mask=kept)))(x)
        assert np.isfinite(np.array(got)).all()
        np.testing.assert_array_equal(np.array(got[:, -1]), 0.0)
        # moving every value by one moves only the location
        np.testing.assert_allclose(np.array(got.sum(1)), [1.0, 0.0, 0.0], atol=1e-4)

    @pytest.mark.parametrize(
        "shape", [-3.0, -1.0, -0.5, -0.1, -1e-4, 0.0, 1e-4, 0.1, 0.5, 0.9]
    )
    def test_solves_the_equation_of_the_shape(self, shape):
        x = with_skewness(population_skewness(shape))
        assert float(gev_fit_l_moments(x)[2]) == pytest.approx(shape, abs=1e-5)

    def test_known_skewness(self):
        """τ₃ = 0.2358 at ξ = 0.1, and 0.1699 for a Gumbel."""
        assert population_skewness(0.1) == pytest.approx(0.2358, abs=1e-4)
        assert float(gev_fit_l_moments(with_skewness(0.1699))[2]) == pytest.approx(
            0.0, abs=1e-4
        )

    @pytest.mark.parametrize("shape", [-0.5, -0.2, 0.0, 0.2, 0.5])
    def test_the_approximation_is_close(self, shape):
        x = with_skewness(population_skewness(shape))
        rough = float(gev_fit_l_moments(x, exact=False)[2])
        assert rough == pytest.approx(shape, abs=1.1e-3)

    @pytest.mark.parametrize("shape", [-0.3, 0.0, 0.1, 0.3])
    def test_recovers_the_law(self, shape):
        """On an even grid of quantiles, so there is no sampling noise."""
        q = (np.arange(200_000) + 0.5) / 200_000
        x = st.genextreme(c=-shape, loc=10.0, scale=2.0).ppf(q)
        got = np.array(gev_fit_l_moments(jnp.asarray(x)))
        np.testing.assert_allclose(got, [10.0, 2.0, shape], atol=0.01)

    def test_vmap_and_jit_agree_with_a_loop(self):
        x = np.random.default_rng(0).gumbel(41.0, 1.7, size=(4, 30))
        kept = np.random.default_rng(1).uniform(size=x.shape) > 0.2

        def fit(a, m):
            return jnp.stack(gev_fit_l_moments(a, mask=m))

        many = jax.jit(jax.vmap(fit))(jnp.asarray(x), jnp.asarray(kept))
        for row, a, m in zip(many, x, kept, strict=True):
            alone = np.array(gev_fit_l_moments(jnp.asarray(a[m])))
            np.testing.assert_allclose(np.array(row), alone, rtol=1e-3, atol=1e-4)

    def test_the_gradient_is_that_of_the_solution(self):
        """dξ/dτ₃ = 1 / (dτ₃/dξ), here by central differences of τ₃."""
        shape, step = -0.2, 1e-4
        t3 = population_skewness(shape)
        slope = (
            population_skewness(shape + step) - population_skewness(shape - step)
        ) / (2 * step)
        got = jax.grad(lambda t: gev_fit_l_moments(with_skewness(t))[2])(t3)
        assert float(got) == pytest.approx(1 / slope, rel=1e-3)


class TestGpdFit:
    @pytest.mark.parametrize("shape", [-0.3, 0.0, 0.3])
    def test_recovers_the_law(self, shape):
        q = (np.arange(200_000) + 0.5) / 200_000
        x = st.genpareto(c=shape, scale=2.0).ppf(q)
        got = np.array(gpd_fit_l_moments(jnp.asarray(x)))
        np.testing.assert_allclose(got, [2.0, shape], atol=0.01)

    def test_a_mask_leaves_values_out(self):
        x = jnp.array([0.4, jnp.nan, 1.3, 2.1, 7.0])
        kept = jnp.array([True, False, True, True, True])
        got = np.array(gpd_fit_l_moments(x, mask=kept))
        want = np.array(gpd_fit_l_moments(x[kept]))
        np.testing.assert_allclose(got, want, rtol=1e-5)
