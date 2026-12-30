"""Tail dependence from ranks, and the pairwise likelihood of max-stable processes.

The oracles are independent of the library: SciPy's normal law, copulas with a
known tail dependence, the product of two GEV densities at independence,
derivatives of the exponent by automatic differentiation, and a density that
has to integrate to one.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.stats as st
from pyrox_xtreme import (
    brown_resnick_exponent,
    extremal_coefficient,
    max_stable_pairwise_log_prob,
    schlather_exponent,
    tail_dependence,
)


EXPONENTS = {"schlather": schlather_exponent, "brown_resnick": brown_resnick_exponent}
PAIRS = [
    ("schlather", -0.5),
    ("schlather", 0.3),
    ("schlather", 0.9),
    ("brown_resnick", 0.1),
    ("brown_resnick", 1.0),
    ("brown_resnick", 9.0),
]
LEVELS = jnp.array([0.9, 0.95])


def both_ways(value):
    """A 2 × 2 matrix with the value off the diagonal."""
    return jnp.array([[0.0, value], [value, 0.0]])


def frechet_log_prob(z, param, model):
    """The library's log density of rows of unit Fréchet pairs, one per row."""
    # GEV(1, 1, 1) is the unit Fréchet law
    return jax.vmap(
        lambda row: max_stable_pairwise_log_prob(
            row[None], 1.0, 1.0, 1.0, both_ways(param), model=model
        )
    )(jnp.asarray(z))


class TestTailDependence:
    def test_counts_by_hand(self):
        # ranks 1 to 9, U = rank/10: above 0.65 are the ranks 7, 8 and 9
        x = np.arange(1.0, 10.0)
        y = np.array([1.0, 2.0, 3.0, 4.0, 8.0, 9.0, 5.0, 6.0, 7.0])
        chi, chi_bar = tail_dependence(jnp.stack([x, y], 1), jnp.array([0.65]))
        # one row above at both sites, four rows below at both
        np.testing.assert_allclose(
            chi[0, 0, 1], 2 - np.log(4 / 9) / np.log(6 / 9), atol=1e-6
        )
        np.testing.assert_allclose(
            chi_bar[0, 0, 1], 2 * np.log(3 / 9) / np.log(1 / 9) - 1, atol=1e-6
        )

    def test_monotone_and_opposite(self):
        t = jnp.linspace(0.0, 1.0, 501)
        chi, chi_bar = tail_dependence(jnp.stack([t, jnp.exp(t), -t], 1), LEVELS)
        np.testing.assert_allclose(chi[:, :2, :2], 1.0, atol=1e-5)
        np.testing.assert_allclose(chi_bar[:, :2, :2], 1.0, atol=1e-5)
        assert (chi[:, 0, 2] < 0).all()
        np.testing.assert_array_equal(chi_bar[:, 0, 2], -1.0)

    def test_symmetric_with_ones_on_the_diagonal(self):
        x = jax.random.normal(jax.random.PRNGKey(0), (400, 4)).round(1)  # with ties
        for m in tail_dependence(x, LEVELS):
            np.testing.assert_allclose(m, jnp.swapaxes(m, 1, 2), atol=1e-5)
            np.testing.assert_allclose(jnp.diagonal(m, axis1=1, axis2=2), 1.0, 1e-5)

    def test_missing_rows_are_left_out_pair_by_pair(self):
        x = np.array(jax.random.normal(jax.random.PRNGKey(1), (300, 3)))
        x[:, 1] += x[:, 0]
        gone = np.zeros(300, dtype=bool)
        gone[::7] = True
        holes = np.where(gone[:, None] & np.array([False, True, False]), np.nan, x)
        by_nan = tail_dependence(jnp.asarray(holes), LEVELS)
        by_mask = tail_dependence(jnp.asarray(x), LEVELS, mask=~np.isnan(holes))
        short = tail_dependence(jnp.asarray(x[~gone]), LEVELS)
        whole = tail_dependence(jnp.asarray(x), LEVELS)
        for a, b, c, d in zip(by_nan, by_mask, short, whole, strict=True):
            np.testing.assert_array_equal(a, b)
            np.testing.assert_allclose(a[:, 0, 1], c[:, 0, 1], rtol=1e-5)
            np.testing.assert_allclose(a[:, 0, 2], d[:, 0, 2], rtol=1e-5)

    def test_too_few_rows_are_nan_and_not_a_number(self):
        x = jnp.arange(5.0)[:, None] * jnp.ones(2)
        chi, chi_bar = tail_dependence(x, jnp.array([0.99]))
        assert jnp.isnan(chi).all() and jnp.isnan(chi_bar).all()

    def test_whole_numbers(self):
        x = jnp.arange(100)[:, None] * jnp.array([1, 1])
        for m in tail_dependence(x, LEVELS):
            np.testing.assert_allclose(m, 1.0, atol=1e-5)

    def test_jit_agrees(self):
        x = jax.random.normal(jax.random.PRNGKey(2), (200, 3))
        for a, b in zip(
            tail_dependence(x, LEVELS), jax.jit(tail_dependence)(x, LEVELS), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=1e-5)

    @pytest.mark.slow
    def test_copulas_with_a_known_tail(self):
        rng = np.random.default_rng(0)
        n = 10**6
        # a Gumbel copula with θ = 2, by a positive stable variable (Chambers)
        angle, e = rng.uniform(0, np.pi, n), rng.exponential(size=n)
        stable = np.sin(angle / 2) ** 2 / (np.sin(angle) ** 2 * e)
        gumbel = np.exp(-np.sqrt(rng.exponential(size=(2, n)) / stable))
        apart = rng.uniform(size=n)
        x = jnp.asarray(np.stack([*gumbel, apart], 1))
        chi, chi_bar = tail_dependence(x, jnp.array([0.95, 0.99]))
        # χ(q) = 2 - 2^{1/θ} at every q; at 0.99 the ~6,000 joint exceedances give
        # a standard error of 0.01, at 0.95 independence gives 0.004
        np.testing.assert_allclose(chi[1, 0, 1], 2 - np.sqrt(2), atol=0.03)
        np.testing.assert_allclose(chi[0, 0, 2], 0.0, atol=0.02)
        np.testing.assert_allclose(chi_bar[0, 0, 2], 0.0, atol=0.02)


class TestExponents:
    @pytest.mark.parametrize(("model", "param"), PAIRS)
    def test_margins_and_bounds(self, model, param):
        v = EXPONENTS[model]
        z1, z2 = jnp.array([0.3, 1.0, 4.0]), jnp.array([2.0, 1.0, 0.5])
        np.testing.assert_allclose(v(z1, jnp.inf, param), 1 / z1, rtol=1e-6)
        np.testing.assert_allclose(v(z1, z2, param), v(z2, z1, param), rtol=1e-6)
        assert (v(z1, z2, param) >= jnp.maximum(1 / z1, 1 / z2) * (1 - 1e-6)).all()
        assert (v(z1, z2, param) <= (1 / z1 + 1 / z2) * (1 + 1e-6)).all()

    @pytest.mark.parametrize(
        ("model", "same", "apart"),
        [("schlather", 1.0, -1.0), ("brown_resnick", 0.0, 1e4)],
    )
    def test_the_two_ends(self, model, same, apart):
        v = EXPONENTS[model]
        z1, z2 = jnp.array([0.3, 1.0, 4.0]), jnp.array([2.0, 1.0, 0.5])
        np.testing.assert_allclose(
            v(z1, z2, same), jnp.maximum(1 / z1, 1 / z2), rtol=1e-6
        )
        np.testing.assert_allclose(v(z1, z2, apart), 1 / z1 + 1 / z2, rtol=1e-6)
        assert extremal_coefficient(same, model=model) == 1.0
        np.testing.assert_allclose(extremal_coefficient(apart, model=model), 2.0)

    @pytest.mark.parametrize(("model", "param"), PAIRS)
    def test_the_coefficient_is_the_exponent_at_one(self, model, param):
        np.testing.assert_allclose(
            extremal_coefficient(param, model=model),
            EXPONENTS[model](1.0, 1.0, param),
            rtol=1e-6,
        )

    def test_the_coefficient_grows_with_distance(self):
        h = jnp.linspace(0.0, 5.0, 40)
        for model, param in (("schlather", jnp.exp(-h)), ("brown_resnick", h**1.3)):
            theta = extremal_coefficient(param, model=model)
            assert (jnp.diff(theta) > 0).all()
            assert (theta >= 1).all() and (theta <= 2).all()

    def test_gradient_at_distance_zero_is_finite(self):
        for model, param in (("schlather", 1.0), ("brown_resnick", 0.0)):
            slope = jax.grad(lambda p, m=model: extremal_coefficient(p, model=m))(param)
            assert jnp.isfinite(slope)

    def test_unknown_model(self):
        with pytest.raises(ValueError, match="smith"):
            extremal_coefficient(1.0, model="smith")
        with pytest.raises(ValueError, match="smith"):
            max_stable_pairwise_log_prob(
                jnp.ones((1, 2)), 0.0, 1.0, 0.0, both_ways(1.0), model="smith"
            )


class TestPairwiseLogProb:
    @pytest.mark.parametrize(("model", "param"), PAIRS)
    def test_is_the_derivative_of_the_law(self, model, param):
        def law(z1, z2):
            return jnp.exp(-EXPONENTS[model](z1, z2, param))

        z = jnp.array([[0.4, 0.9], [1.0, 1.3], [3.0, 0.6]])
        density = jax.vmap(jax.grad(jax.grad(law, 0), 1))(z[:, 0], z[:, 1])
        np.testing.assert_allclose(
            frechet_log_prob(z, param, model), jnp.log(density), rtol=2e-4, atol=2e-4
        )

    @pytest.mark.parametrize(("model", "param"), PAIRS)
    def test_integrates_to_one(self, model, param):
        # on the Gumbel scale w = log z, where dz₁ dz₂ = z₁z₂ dw₁ dw₂
        w = jnp.linspace(-4.0, 16.0, 401)
        w1, w2 = (g.ravel() for g in jnp.meshgrid(w, w))
        pair = jnp.stack([w1, w2], 1)
        each = jax.vmap(
            lambda row: max_stable_pairwise_log_prob(
                row[None], 0.0, 1.0, 0.0, both_ways(param), model=model
            )
        )(pair)
        total = jnp.exp(each).sum() * (w[1] - w[0]) ** 2
        np.testing.assert_allclose(total, 1.0, atol=1e-3)

    @pytest.mark.parametrize("shape", [-0.3, 0.0, 0.2])
    def test_far_apart_it_is_two_gevs(self, shape):
        y = np.array([[41.0, 30.5], [43.2, 33.0], [40.1, 31.7]])
        loc, scale = np.array([41.0, 31.0]), np.array([1.6, 1.1])
        ours = max_stable_pairwise_log_prob(
            jnp.asarray(y), loc, scale, shape, both_ways(1e4), model="brown_resnick"
        )
        theirs = st.genextreme.logpdf(y, -shape, loc=loc, scale=scale).sum()
        np.testing.assert_allclose(ours, theirs, rtol=1e-5)

    def sites(self, at, rows=slice(None), **more):
        """The log-likelihood of some of three sites, in some of six years."""
        y = jax.random.gumbel(jax.random.PRNGKey(3), (6, 3))
        gamma = jnp.array([[0.0, 1.0, 2.0], [1.0, 0.0, 0.5], [2.0, 0.5, 0.0]])
        at = jnp.array(at)
        return max_stable_pairwise_log_prob(
            y[rows][:, at],
            0.0,
            1.0,
            0.1,
            gamma[at][:, at],
            model="brown_resnick",
            **more,
        )

    def test_weights_choose_the_pairs(self):
        pairs = [self.sites([0, 1]), self.sites([0, 2]), self.sites([1, 2])]
        np.testing.assert_allclose(self.sites([0, 1, 2]), sum(pairs), rtol=1e-5)
        weights = jnp.array([[0.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
        np.testing.assert_allclose(
            self.sites([0, 1, 2], pair_weights=weights),
            2 * pairs[0] + pairs[2],
            rtol=1e-5,
        )

    def test_a_missing_year_leaves_out_its_pairs(self):
        y = jax.random.gumbel(jax.random.PRNGKey(3), (6, 2))
        y = y.at[0, 1].set(jnp.nan)

        def run(y, **more):
            return max_stable_pairwise_log_prob(
                y, 0.0, 1.0, 0.1, both_ways(1.0), model="brown_resnick", **more
            )

        np.testing.assert_allclose(run(y, mask=~jnp.isnan(y)), run(y[1:]), rtol=1e-5)
        np.testing.assert_allclose(run(y), run(y[1:]), rtol=1e-5)
        assert run(y.at[0, 1].set(jnp.inf)) == -jnp.inf

    def test_two_sites_at_the_same_place(self):
        h = jnp.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        y = jnp.array([[0.1, 0.1, 0.9], [1.0, 1.2, 0.0]])

        def loss(reach, weights):
            return max_stable_pairwise_log_prob(
                y,
                0.0,
                1.0,
                0.1,
                jnp.exp(-((h / reach) ** 2)),
                model="schlather",
                pair_weights=weights,
            )

        for weights in (jnp.ones((3, 3)), 1.0 * (h > 0)):
            value, slope = jax.value_and_grad(loss)(1.0, weights)
            assert jnp.isfinite(value) and jnp.isfinite(slope)

    def test_outside_the_support(self):
        y = jnp.array([[1.0, 4.0]])  # above the ceiling 0 + 1/0.5 = 2
        for model in EXPONENTS:
            ll = max_stable_pairwise_log_prob(
                y, 0.0, 1.0, -0.5, both_ways(0.5), model=model
            )
            assert ll == -jnp.inf

    @pytest.mark.parametrize("model", ["schlather", "brown_resnick"])
    @pytest.mark.parametrize("shape", [-0.2, 0.0, 0.2])
    def test_gradients_match_differences_and_jit(self, model, shape):
        coords = jnp.array([0.0, 0.7, 1.5])
        h = jnp.abs(coords[:, None] - coords)
        y = jnp.array([[0.2, 0.5, -0.3], [1.4, 1.1, 1.9], [-0.4, 0.3, 0.1]])

        def loss(v):
            reach, power, loc, scale, xi = v
            safe = jnp.where(h > 0, h, 1.0)
            rough = jnp.where(h > 0, (safe / reach) ** power, 0.0)
            pair = jnp.exp(-rough) if model == "schlather" else rough
            return max_stable_pairwise_log_prob(y, loc, scale, xi, pair, model=model)

        at = jnp.array([1.2, 1.1, 0.1, 1.0, shape])
        slope = jax.jit(jax.grad(loss))(at)
        step = 1e-2
        for k in range(5):
            d = step * jnp.eye(5)[k]
            by_hand = (loss(at + d) - loss(at - d)) / (2 * step)
            np.testing.assert_allclose(slope[k], by_hand, rtol=1e-2, atol=1e-2)
        np.testing.assert_allclose(jax.jit(loss)(at), loss(at), rtol=1e-5)

    @pytest.mark.parametrize("model", ["schlather", "brown_resnick"])
    def test_far_out_values_and_slopes_are_finite(self, model):
        y = jnp.array([[60.0, -3.0], [80.0, 80.0], [-4.0, -4.0], [50.0, 49.0]])

        def loss(param, xi):
            return max_stable_pairwise_log_prob(
                y, 0.0, 1.0, xi, both_ways(param), model=model
            )

        for param in (0.05, 0.99):
            value, slopes = jax.value_and_grad(loss, (0, 1))(param, 0.0)
            assert jnp.isfinite(value)
            assert all(jnp.isfinite(s) for s in slopes)
