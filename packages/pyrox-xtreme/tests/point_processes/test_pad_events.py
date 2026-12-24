"""Tests for :func:`pyrox_xtreme.point_processes.pad_events`."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from pyrox_xtreme.point_processes import (
    MarkedSampleResult,
    SampleResult,
    operators,
    pad_events,
)


def test_sorts_and_pads_at_the_window():
    result = pad_events([3.0, 1.0], 5.0, max_events=3)
    assert isinstance(result, SampleResult)
    assert result.times.tolist() == [1.0, 3.0, 5.0]
    assert result.mask.tolist() == [True, True, False]
    assert int(result.n_events) == 2


def test_shifts_to_the_origin():
    times, mask, _ = pad_events([12.0, 10.5], 5.0, origin=10.0, max_events=4)
    assert times.tolist() == [0.5, 2.0, 5.0, 5.0]
    assert mask.tolist() == [True, True, False, False]


def test_epoch_seconds_keep_their_resolution():
    """One second apart at 1.7e9 s, which float32 cannot tell apart."""
    times, _, _ = pad_events([1.7e9 + 3.0, 1.7e9 + 2.0], 60.0, origin=1.7e9)
    assert times.tolist() == [2.0, 3.0]


@pytest.mark.parametrize("trailing", [(), (2,)])
def test_marks_follow_their_events(trailing):
    marks = np.arange(3.0).reshape(3, *(1 for _ in trailing)) + np.ones(trailing)
    result = pad_events([2.0, 3.0, 1.0], 5.0, max_events=5, marks=marks)
    assert isinstance(result, MarkedSampleResult)
    np.testing.assert_array_equal(result.marks[:3], marks[[2, 0, 1]])
    np.testing.assert_array_equal(result.marks[3:], 0.0)
    assert result.marks.shape == (5, *trailing)


def test_no_events():
    times, mask, n_events = pad_events([], 5.0, max_events=2)
    assert times.tolist() == [5.0, 5.0]
    assert not bool(mask.any())
    assert int(n_events) == 0


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        (([6.0], 5.0), {}, "window"),
        (([9.0], 5.0), {"origin": 10.0}, "window"),
        (([jnp.nan], 5.0), {}, "window"),
        (([[1.0]], 5.0), {}, "1-D"),
        (([1.0, 2.0], 5.0), {"max_events": 1}, "max_events=1"),
        (([1.0, 2.0], 5.0), {"marks": [1.0]}, "marks"),
    ],
)
def test_refusals(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        pad_events(*args, **kwargs)


def test_a_process_reads_it():
    """The buffer gives what the hand-built one gives, whatever its padding."""
    process = operators.InhomogeneousPoissonProcess(
        operators.PiecewiseConstantLogIntensity([0.0, 2.0, 5.0], [1.0, 3.0]), 5.0
    )
    times, mask, _ = pad_events([3.0, 1.0, 4.5], 5.0, max_events=6)
    # Σ log λ(tᵢ) − Λ(T) = 2 log 3 − (2 + 9)
    assert float(process.log_prob(times, mask)) == pytest.approx(
        2.0 * np.log(3.0) - 11.0, rel=1e-6
    )
    # the rescaled gaps: Λ = 1, 5, 9.5 at the events
    residuals, residual_mask = process.residuals(times, mask)[:2]
    np.testing.assert_allclose(residuals[residual_mask], [1.0, 4.0, 4.5], rtol=1e-6)
