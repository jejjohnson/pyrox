"""The exponential Hawkes primitives on integrix's `VolterraOperator` (pyrox#613).

The intensity, compensator and log-likelihood moved from a hand-written
recursion and pairwise closed forms to `integrix.operator.VolterraOperator`.
These tests hold the new path to the old closed forms: in float32 in this
process (the suite's CI mode), and to 10⁻¹² in float64 in a subprocess, so the
x64 flag of this session is never touched (#72).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pyrox_xtreme.point_processes.operators import ExponentialHawkes
from pyrox_xtreme.point_processes.primitives import (
    exp_hawkes_cumulative_intensity,
    exp_hawkes_intensity,
    exp_hawkes_log_prob,
)


MU, ALPHA, BETA, T = 0.7, 0.9, 1.6, 12.0


def _padded(times: np.ndarray, n_max: int, pad: float = T):
    """A sorted buffer of ``n_max`` with the events first and padding at ``pad``."""
    buffer = np.full(n_max, pad)
    buffer[: len(times)] = np.sort(times)
    mask = np.arange(n_max) < len(times)
    return buffer, mask


def _closed_intensity(t, times, mask, mu, alpha, beta):
    """μ + α ∑_{tᵢ < t} e^(−β(t − tᵢ)), pairwise in float64."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    past = mask & (times[None, :] < t[:, None])
    dt = np.clip(t[:, None] - times[None, :], 0.0, None)
    return mu + np.sum(np.where(past, alpha * np.exp(-beta * dt), 0.0), axis=-1)


def _closed_compensator(t, times, mask, mu, alpha, beta):
    """μ t + (α/β) ∑_{tᵢ ≤ t} (1 − e^(−β(t − tᵢ))), pairwise in float64."""
    t = np.atleast_1d(np.asarray(t, dtype=np.float64))
    past = mask & (times[None, :] <= t[:, None])
    dt = np.clip(t[:, None] - times[None, :], 0.0, None)
    per_event = (alpha / beta) * -np.expm1(-beta * dt)
    return mu * t + np.sum(np.where(past, per_event, 0.0), axis=-1)


def _closed_log_prob(times, mask, window, mu, alpha, beta):
    """∑ log λ*(tᵢ) − Λ(T), pairwise in float64 (no ties in these histories)."""
    lam = _closed_intensity(times, times, mask, mu, alpha, beta)
    lam_sum = np.sum(np.where(mask, np.log(lam), 0.0))
    return lam_sum - _closed_compensator(window, times, mask, mu, alpha, beta)[0]


@pytest.fixture
def history():
    rng = np.random.default_rng(0)
    return _padded(rng.uniform(0.0, T, size=17), 24)


class TestFloat32AgainstClosedForm:
    """The suite runs in float32 in CI; the new path holds to float32 there."""

    def test_log_prob(self, history):
        times, mask = history
        got = exp_hawkes_log_prob(times, mask, T, MU, ALPHA, BETA)
        want = _closed_log_prob(times, mask, T, MU, ALPHA, BETA)
        np.testing.assert_allclose(float(got), want, rtol=1e-5)

    def test_intensity_and_compensator(self, history):
        times, mask = history
        grid = np.linspace(0.0, T, 41)
        lam = exp_hawkes_intensity(grid, times, mask, MU, ALPHA, BETA)
        cum = exp_hawkes_cumulative_intensity(grid, times, mask, MU, ALPHA, BETA)
        np.testing.assert_allclose(
            lam, _closed_intensity(grid, times, mask, MU, ALPHA, BETA), rtol=1e-5
        )
        np.testing.assert_allclose(
            cum, _closed_compensator(grid, times, mask, MU, ALPHA, BETA), rtol=1e-5
        )

    def test_queries_at_the_events_exclude_and_include_them(self, history):
        """λ*(tᵢ) leaves out the event at tᵢ; Λ(tᵢ) counts it, with zero weight."""
        times, mask = history
        events = times[mask]
        lam = exp_hawkes_intensity(events, times, mask, MU, ALPHA, BETA)
        cum = exp_hawkes_cumulative_intensity(events, times, mask, MU, ALPHA, BETA)
        np.testing.assert_allclose(
            lam, _closed_intensity(events, times, mask, MU, ALPHA, BETA), rtol=1e-5
        )
        np.testing.assert_allclose(
            cum,
            _closed_compensator(events, times, mask, MU, ALPHA, BETA),
            rtol=1e-5,
        )

    def test_hole_masks_match_the_pairwise_form(self, history):
        """Masked events inside the buffer carry no mass wherever they sit."""
        times, mask = history
        holes = mask.copy()
        holes[[2, 5, 11]] = False
        got = exp_hawkes_log_prob(times, holes, T, MU, ALPHA, BETA)
        want = _closed_log_prob(times, holes, T, MU, ALPHA, BETA)
        np.testing.assert_allclose(float(got), want, rtol=1e-5)

    def test_padding_in_the_middle_of_the_buffer(self):
        """A masked slot at T between valid events adds no negative interval."""
        times = np.array([1.0, 2.0, 1000.0, 3.0, 4.0, 1000.0])
        mask = np.array([True, True, False, True, True, False])
        mu, alpha, beta, window = 0.5, 0.6, 1.2, 1000.0
        got = exp_hawkes_log_prob(times, mask, window, mu, alpha, beta)
        want = _closed_log_prob(times, mask, window, mu, alpha, beta)
        np.testing.assert_allclose(float(got), want, rtol=1e-5)
        grad = jax.grad(
            lambda b: exp_hawkes_log_prob(times, mask, window, mu, alpha, b)
        )(jnp.float32(beta))
        assert bool(jnp.isfinite(grad))

    def test_queries_ignore_buffer_order_and_zero_padding(self, history):
        """The thinning sampler's prefix histories zero their padding."""
        times, mask = history
        zeroed = np.where(mask, times, 0.0)
        order = np.random.default_rng(1).permutation(len(times))
        shuffled, shuffled_mask = zeroed[order], mask[order]
        grid = np.array([0.5, 3.0, 7.25, T])
        lam = exp_hawkes_intensity(grid, shuffled, shuffled_mask, MU, ALPHA, BETA)
        cum = exp_hawkes_cumulative_intensity(
            grid, shuffled, shuffled_mask, MU, ALPHA, BETA
        )
        np.testing.assert_allclose(
            lam, _closed_intensity(grid, times, mask, MU, ALPHA, BETA), rtol=1e-5
        )
        np.testing.assert_allclose(
            cum, _closed_compensator(grid, times, mask, MU, ALPHA, BETA), rtol=1e-5
        )

    def test_batched_parameters_and_histories(self, history):
        times, mask = history
        other_times, other_mask = _padded(np.array([1.0, 4.0, 4.5]), 24)
        stacked = np.stack([times, other_times])
        masks = np.stack([mask, other_mask])
        alphas = np.array([ALPHA, 0.3])
        got = exp_hawkes_log_prob(stacked, masks, T, MU, alphas, BETA)
        assert got.shape == (2,)
        for b in range(2):
            want = _closed_log_prob(stacked[b], masks[b], T, MU, alphas[b], BETA)
            np.testing.assert_allclose(float(got[b]), want, rtol=1e-5)

    def test_empty_buffer(self):
        empty = jnp.zeros((0,))
        none = jnp.zeros((0,), dtype=bool)
        got = exp_hawkes_log_prob(empty, none, T, MU, ALPHA, BETA)
        np.testing.assert_allclose(float(got), -MU * T, rtol=1e-6)

    def test_operator_routes_to_the_primitives(self, history):
        times, mask = history
        process = ExponentialHawkes(MU, ALPHA, BETA, T)
        np.testing.assert_allclose(
            float(process.log_prob(times, mask)),
            _closed_log_prob(times, mask, T, MU, ALPHA, BETA),
            rtol=1e-5,
        )

    def test_gradients_are_finite_and_match(self, history):
        times, mask = history

        def loss(params):
            mu, alpha, beta = params
            return exp_hawkes_log_prob(times, mask, T, mu, alpha, beta)

        grads = jax.grad(loss)(jnp.array([MU, ALPHA, BETA]))
        assert bool(jnp.all(jnp.isfinite(grads)))
        # central differences of the float64 closed form
        step = 1e-6
        base = np.array([MU, ALPHA, BETA])
        for k in range(3):
            up, down = base.copy(), base.copy()
            up[k] += step
            down[k] -= step
            fd = (
                _closed_log_prob(times, mask, T, *up)
                - _closed_log_prob(times, mask, T, *down)
            ) / (2 * step)
            np.testing.assert_allclose(float(grads[k]), fd, rtol=1e-4)


# The pre-#613 primitives, verbatim in their arithmetic: Ozaki's recursion for
# the intensities at the events and the pairwise closed forms.
_OLD_AND_NEW = textwrap.dedent(
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from pyrox_xtreme.point_processes.primitives import (
        exp_hawkes_cumulative_intensity,
        exp_hawkes_intensity,
        exp_hawkes_log_prob,
    )

    assert jnp.zeros(()).dtype == jnp.float64

    def old_intensity(t, times, mask, mu, alpha, beta):
        past = mask & (times < t[:, None])
        dt = jnp.clip(t[:, None] - times, 0.0, jnp.inf)
        return mu + jnp.sum(jnp.where(past, alpha * jnp.exp(-beta * dt), 0.0), -1)

    def old_compensator(t, times, mask, mu, alpha, beta):
        t = jnp.asarray(t)
        past = mask & (times <= t[..., None])
        dt = jnp.clip(t[..., None] - times, 0.0, jnp.inf)
        per_event = (alpha / beta) * (1.0 - jnp.exp(-beta * dt))
        return mu * t + jnp.sum(jnp.where(past, per_event, 0.0), -1)

    def old_log_prob(times, mask, window, mu, alpha, beta):
        prev = jnp.concatenate([jnp.zeros(1), times[:-1]])
        gaps = times - prev

        def step(a_prev, inp):
            gap, valid = inp
            a_new = jnp.where(valid, 1.0 + jnp.exp(-beta * gap) * a_prev, a_prev)
            return a_new, jnp.where(valid, a_new - 1.0, 0.0)

        _, r = jax.lax.scan(step, jnp.zeros(()), (gaps, mask))
        log_lam = jnp.log(jnp.clip(mu + alpha * r, 1e-30, jnp.inf))
        total = jnp.sum(jnp.where(mask, log_lam, 0.0))
        return total - old_compensator(window, times, mask, mu, alpha, beta)

    def check(got, want, what, rtol=1e-12):
        got, want = np.asarray(got), np.asarray(want)
        err = np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-300))
        assert err <= rtol, f"{what}: relative error {err:.3e}"

    window, mu, alpha, beta = 400.0, 0.5, 0.8, 1.3
    # a long synthetic sequence: 600 sorted events, padded to 640 at the window
    rng = np.random.default_rng(3)
    events = np.sort(rng.uniform(0.0, window, size=600))
    times = jnp.asarray(np.concatenate([events, np.full(40, window)]))
    mask = jnp.arange(640) < 600
    params = jnp.array([mu, alpha, beta])

    new_ll = lambda p: exp_hawkes_log_prob(times, mask, window, *p)
    old_ll = lambda p: old_log_prob(times, mask, window, *p)
    check(new_ll(params), old_ll(params), "log_prob")
    check(jax.grad(new_ll)(params), jax.grad(old_ll)(params), "log_prob grad", 1e-11)

    grid = jnp.linspace(0.0, window, 257)
    check(
        exp_hawkes_intensity(grid, times, mask, mu, alpha, beta),
        old_intensity(grid, times, mask, mu, alpha, beta),
        "intensity",
    )
    check(
        exp_hawkes_cumulative_intensity(grid, times, mask, mu, alpha, beta),
        old_compensator(grid, times, mask, mu, alpha, beta),
        "compensator",
    )

    # a short padded history with a masked tail, then the same with holes,
    # against the pairwise closed form
    short = jnp.array([0.4, 1.1, 1.15, 2.7, 3.0, 5.0, 5.0, 5.0])
    prefix = jnp.array([True] * 5 + [False] * 3)
    check(
        exp_hawkes_log_prob(short, prefix, 5.0, mu, alpha, beta),
        old_log_prob(short, prefix, 5.0, mu, alpha, beta),
        "padded log_prob",
    )
    holes = prefix.at[1].set(False).at[3].set(False)
    lam = old_intensity(short, short, holes, mu, alpha, beta)
    pairwise = jnp.sum(jnp.where(holes, jnp.log(lam), 0.0)) - old_compensator(
        5.0, short, holes, mu, alpha, beta
    )
    check(exp_hawkes_log_prob(short, holes, 5.0, mu, alpha, beta), pairwise, "holes")
    print("OK")
    """
)


@pytest.mark.slow
def test_float64_unchanged_to_1e_12():
    """Log-likelihood, intensity, compensator and gradients unchanged to 10⁻¹².

    A long synthetic sequence (600 events) against the pre-#613 recursion and
    closed forms, plus a padded history with masked events, in float64.
    """
    env = dict(os.environ, JAX_ENABLE_X64="1")
    result = subprocess.run(
        [sys.executable, "-c", _OLD_AND_NEW],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "OK" in result.stdout


def test_importing_pyrox_xtreme_does_not_load_integrix():
    """integrix loads only when an exponential Hawkes quantity is computed."""
    code = (
        "import sys\n"
        "import pyrox_xtreme, pyrox_xtreme.point_processes\n"
        "assert 'integrix' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
