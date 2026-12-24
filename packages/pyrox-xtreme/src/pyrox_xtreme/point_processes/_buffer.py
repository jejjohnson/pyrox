"""Observed event times as the padded buffer every temporal ``log_prob`` reads."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from pyrox_xtreme.point_processes._results import MarkedSampleResult, SampleResult


def pad_events(
    times: ArrayLike,
    observation_window: float,
    *,
    origin: float = 0.0,
    max_events: int | None = None,
    marks: ArrayLike | None = None,
) -> SampleResult | MarkedSampleResult:
    """Observed times as a padded buffer: sorted, from the origin, padded at T.

    The buffer holds sᵢ = t₍ᵢ₎ − t₀ in increasing order for i ≤ n, then T, and
    the mask is true exactly for i ≤ n. That is the package's padded-buffer
    invariant, which the samplers keep and the sequential consumers
    (``time_rescaling_residuals``, Hawkes, renewal) assume.

    The length of the buffer is a static shape, so this runs on the host, once,
    outside ``jit``. The origin is subtracted in float64, so times in seconds
    since 1970 keep their resolution when JAX runs in float32.

    Args:
        times: The n observed times tᵢ, in any order, ``(n,)``.
        observation_window: The length T of the window.
        origin: The start t₀ of the window, on the clock of ``times``.
        max_events: The length of the buffer, at least n; n by default.
        marks: The mark of every event, ``(n, ...)``, sorted with the times.
            Padding rows are 0.

    Returns:
        ``SampleResult(times, mask, n_events)``, or
        ``MarkedSampleResult(times, mask, marks)`` when ``marks`` are given.

    Raises:
        ValueError: If a time is outside [t₀, t₀ + T] or NaN, ``times`` is not
            1-D, ``max_events`` is below n, or ``marks`` has another length.

    Examples:
        >>> from pyrox_xtreme.point_processes import pad_events
        >>> times, mask, n_events = pad_events([3.0, 1.0], 5.0, max_events=3)
        >>> times.tolist(), mask.tolist(), int(n_events)
        ([1.0, 3.0, 5.0], [True, True, False], 2)

        A window that starts at day 10, with a mark per event:

        >>> buffer = pad_events(
        ...     [12.0, 10.5], 5.0, origin=10.0, max_events=4, marks=[7.0, 8.0]
        ... )
        >>> buffer.times.tolist(), buffer.marks.tolist()
        ([0.5, 2.0, 5.0, 5.0], [8.0, 7.0, 0.0, 0.0])
    """
    given = np.asarray(times, dtype=np.float64)
    if given.ndim != 1:
        raise ValueError(f"pad_events: times must be 1-D, got shape {given.shape}.")
    n_events = given.size
    start, stop = float(origin), float(origin) + float(observation_window)
    # a NaN fails both comparisons, so it is refused too
    if not np.all((given >= start) & (given <= stop)):
        raise ValueError(
            f"pad_events: every time must lie in the window [{start}, {stop}]."
        )
    length = n_events if max_events is None else max_events
    if length < n_events:
        raise ValueError(f"pad_events: max_events={length} < {n_events} events.")
    # stable, so tied events keep the order they came in
    order = np.argsort(given, kind="stable")
    window_time = np.full(length, float(observation_window))
    # sᵢ = t₍ᵢ₎ − t₀
    window_time[:n_events] = given[order] - start
    mask = np.arange(length) < n_events
    if marks is None:
        return SampleResult(
            jnp.asarray(window_time), jnp.asarray(mask), jnp.asarray(n_events)
        )
    given_marks = np.asarray(marks, dtype=np.float64)
    if given_marks.shape[:1] != (n_events,):
        raise ValueError(
            f"pad_events: marks of shape {given_marks.shape} for {n_events} events."
        )
    padded_marks = np.zeros((length, *given_marks.shape[1:]))
    padded_marks[:n_events] = given_marks[order]
    return MarkedSampleResult(
        jnp.asarray(window_time), jnp.asarray(mask), jnp.asarray(padded_marks)
    )
