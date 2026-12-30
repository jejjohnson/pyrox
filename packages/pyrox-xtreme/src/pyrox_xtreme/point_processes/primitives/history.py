r"""Point processes whose intensity is read from the event history by an encoder.

A Hawkes process fixes how a past event counts: a kernel of its lag. Here the
history goes through a state instead. The state is updated at each event and the
intensity between two events is a function of that state and of the time since
the last event,

.. math::
    \lambda(t \mid \mathcal{H}_t) = \lambda(\mathbf{s}_i, t - t_i),
    \qquad t_i < t \le t_{i+1},

where :math:`\mathbf{s}_i` is the state just after event :math:`i`,
:math:`\mathbf{s}_0` the initial one and :math:`t_0 = 0`. The state is any
PyTree, so the encoder can be a recurrent cell, a few decaying sums or the
one-number state of an exponential Hawkes process. A recurrent marked point
process (Du et al. 2016) and a neural Hawkes process (Mei and Eisner 2017) are
special cases.

The log-likelihood is

.. math::
    \ell = \sum_{i=1}^{N} \log \lambda(\mathbf{s}_{i-1}, t_i - t_{i-1})
      - \sum_{i=0}^{N} \int_0^{t_{i+1} - t_i} \lambda(\mathbf{s}_i, \tau) \, d\tau,

with :math:`t_{N+1} = T`. The history is fixed between two events, so
Gauss–Legendre quadrature on each gap is exact for an intensity that is a
polynomial there and converges fast for a smooth one. One ``jax.lax.scan``
carries the state: the cost is :math:`O(N K)` for :math:`K` nodes a gap.

All functions take one sequence; use ``jax.vmap`` for a batch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, PRNGKeyArray, PyTree

from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes._results import SampleResult
from pyrox_xtreme.point_processes.primitives.thinning import thinning_sample


Update = Callable[[Any, Float[Array, ""], Any], Any]
StateIntensity = Callable[[Any, Float[Array, " K"]], Float[Array, " K"]]


def _gaps(
    event_times: Float[Array, " N"], mask: Bool[Array, " N"]
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    """The last event before each slot, and up to and including it (0 without one)."""
    # a padded slot repeats the event before it, so its gap has length zero
    here = jax.lax.cummax(jnp.where(mask, event_times, 0.0))
    return jnp.concatenate([jnp.zeros(1, here.dtype), here[:-1]]), here


def _states(
    gaps: Float[Array, " N"],
    mask: Bool[Array, " N"],
    init_state: PyTree,
    update: Update,
    marks: Array | None,
) -> PyTree:
    """The states s₀, …, s_N, stacked on a new first axis of length N + 1."""
    # a padded slot gets a gap of 1 and the marks of a real event, so that a log of
    # either can't make a gradient nan
    gaps = jnp.where(mask, gaps, 1.0)
    if marks is not None and mask.shape[0]:
        real = mask.reshape(mask.shape + (1,) * (marks.ndim - 1))
        filler = jnp.where(mask.any(), marks[jnp.argmax(mask)], 1)
        marks = jnp.where(real, marks, filler)
    # an integer initial state takes the dtype that the update gives it
    init_state = jax.tree.map(jnp.asarray, init_state)
    if mask.shape[0]:
        mark = None if marks is None else marks[0]
        out = jax.eval_shape(update, init_state, gaps[0], mark)
        init_state = jax.tree.map(
            lambda a, b: a.astype(jnp.result_type(a, b.dtype)), init_state, out
        )

    def step(state: PyTree, event: tuple) -> tuple[PyTree, PyTree]:
        gap, real, mark = event
        new = update(state, gap, mark)
        state = jax.tree.map(
            lambda a, b: jnp.where(real, a, b).astype(b.dtype), new, state
        )
        return state, state

    after = jax.lax.scan(step, init_state, (gaps, mask, marks))[1]
    return jax.tree.map(
        lambda first, rest: jnp.concatenate([first[None], rest]), init_state, after
    )


def _integral(
    state: PyTree,
    width: Float[Array, ""],
    intensity: StateIntensity,
    integral: StateIntensity | None,
    nodes_per_interval: int,
) -> Float[Array, ""]:
    """∫₀^width λ(state, τ) dτ, in closed form or by Gauss–Legendre quadrature."""
    # an empty gap is evaluated on a dummy one, so that it can't make a gradient nan
    empty = width <= 0
    safe = jnp.where(empty, 1.0, width)
    if integral is not None:
        return jnp.where(empty, 0.0, integral(state, safe[None])[0])
    x, w = np.polynomial.legendre.leggauss(nodes_per_interval)
    nodes = 0.5 * safe * jnp.asarray(x + 1, safe.dtype)
    total = 0.5 * safe * (jnp.asarray(w, safe.dtype) @ intensity(state, nodes))
    return jnp.where(empty, 0.0, total)


def history_intensity(
    t: Float[Array, ...],
    event_times: Float[Array, " N"],
    mask: Bool[Array, " N"],
    init_state: PyTree,
    update: Update,
    intensity: StateIntensity,
    *,
    marks: Array | None = None,
) -> Float[Array, ...]:
    r"""Conditional intensity λ(t | events strictly before t).

    Args:
        t: Query times, any shape.
        event_times: Padded event times, sorted over the real events.
        mask: ``True`` at real events.
        init_state: State before the first event.
        update: See :func:`history_intensity_log_prob`.
        intensity: See :func:`history_intensity_log_prob`.
        marks: Optional marks, with the events on the first axis.

    Returns:
        The intensity, shaped like ``t``.
    """
    before, here = _gaps(event_times, mask)
    states = _states(here - before, mask, init_state, update, marks)
    starts = jnp.concatenate([jnp.zeros(1, here.dtype), here])

    def one(t: Float[Array, ""]) -> Float[Array, ""]:
        i = _last_before(t, event_times, mask)
        state = jax.tree.map(lambda leaf: leaf[i], states)
        return intensity(state, (t - starts[i])[None])[0]

    t = jnp.asarray(t, here.dtype)
    return jax.vmap(one)(t.reshape(-1)).reshape(t.shape)


def _last_before(
    t: Float[Array, ""], event_times: Float[Array, " N"], mask: Bool[Array, " N"]
) -> Array:
    """The index in s₀, …, s_N of the state that holds at t."""
    slots = jnp.arange(1, event_times.shape[0] + 1)
    return jnp.max(jnp.where(mask & (event_times < t), slots, 0), initial=0)


def history_cumulative_intensity(
    t: Float[Array, ...],
    event_times: Float[Array, " N"],
    mask: Bool[Array, " N"],
    init_state: PyTree,
    update: Update,
    intensity: StateIntensity,
    *,
    marks: Array | None = None,
    integral: StateIntensity | None = None,
    nodes_per_interval: int = 16,
) -> Float[Array, ...]:
    r"""Compensator :math:`\Lambda(t) = \int_0^t \lambda(u \mid \mathcal{H}_u) du`.

    Args:
        t: Upper limits, any shape.
        event_times: Padded event times, sorted over the real events.
        mask: ``True`` at real events.
        init_state: State before the first event.
        update: See :func:`history_intensity_log_prob`.
        intensity: See :func:`history_intensity_log_prob`.
        marks: Optional marks, with the events on the first axis.
        integral: See :func:`history_intensity_log_prob`.
        nodes_per_interval: Quadrature nodes for each gap between two events.

    Returns:
        The compensator, shaped like ``t``.
    """
    before, here = _gaps(event_times, mask)
    states = _states(here - before, mask, init_state, update, marks)
    starts = jnp.concatenate([jnp.zeros(1, here.dtype), here])
    earlier = jax.tree.map(lambda leaf: leaf[:-1], states)
    full = jax.vmap(
        lambda s, w: _integral(s, w, intensity, integral, nodes_per_interval)
    )(earlier, here - before)
    done = jnp.concatenate([jnp.zeros(1, full.dtype), jnp.cumsum(full)])

    def one(t: Float[Array, ""]) -> Float[Array, ""]:
        i = _last_before(t, event_times, mask)
        state = jax.tree.map(lambda leaf: leaf[i], states)
        return done[i] + _integral(
            state, t - starts[i], intensity, integral, nodes_per_interval
        )

    t = jnp.asarray(t, here.dtype)
    return jax.vmap(one)(t.reshape(-1)).reshape(t.shape)


def history_intensity_log_prob(
    event_times: Float[Array, " N"],
    mask: Bool[Array, " N"],
    T: Float[Array, ""],
    init_state: PyTree,
    update: Update,
    intensity: StateIntensity,
    *,
    marks: Array | None = None,
    integral: StateIntensity | None = None,
    nodes_per_interval: int = 16,
) -> Float[Array, ""]:
    r"""Log-likelihood of events whose intensity is read from their history.

    Args:
        event_times: Padded event times, sorted over the real events, ``(N,)``.
        mask: ``True`` at real events. A padded slot leaves the state as it is
            and adds nothing, wherever it stands.
        T: Window length.
        init_state: State before the first event, a PyTree of arrays.
        update: ``(state, gap, mark) -> state``, the state just after an event
            from the one just after the event before it. ``gap`` is the time
            between the two (since 0 for the first event) and ``mark`` is the
            event's row of ``marks``, or ``None``.
        intensity: ``(state, elapsed) -> λ``, positive, at the ``(K,)`` times
            ``elapsed`` since the last event.
        marks: Optional marks, with the events on the first axis. They enter
            the state; their own density is not part of the likelihood.
        integral: ``(state, elapsed) -> ∫₀^elapsed λ(state, τ) dτ`` in closed
            form, if there is one. It replaces the quadrature.
        nodes_per_interval: Quadrature nodes for each gap between two events
            (static). An intensity that falls much faster than the gaps last
            slips between the nodes: for :math:`e^{-\beta \tau}` 16 nodes are off by
            less than 1 % of the integral while :math:`\beta` times the gap is below
            150. Give the ``integral`` or more nodes beyond that.

    Returns:
        The scalar log-likelihood.

    Examples:
        A Hawkes process with kernel :math:`\alpha e^{-\beta \tau}` needs one
        number, the sum of what is left of the past kernels:

        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.point_processes.primitives import (
        ...     exp_hawkes_log_prob,
        ...     history_intensity_log_prob,
        ... )
        >>> times, mask = jnp.array([1.0, 1.5, 4.0]), jnp.ones(3, bool)
        >>> mu, alpha, beta = 0.3, 0.8, 1.2
        >>> log_prob = history_intensity_log_prob(
        ...     times,
        ...     mask,
        ...     6.0,
        ...     init_state=0.0,
        ...     update=lambda s, gap, mark: s * jnp.exp(-beta * gap) + alpha,
        ...     intensity=lambda s, elapsed: mu + s * jnp.exp(-beta * elapsed),
        ... )
        >>> same = exp_hawkes_log_prob(times, mask, 6.0, mu, alpha, beta)
        >>> bool(jnp.allclose(log_prob, same, rtol=1e-5))
        True
    """
    before, here = _gaps(event_times, mask)
    gaps = here - before
    states = _states(gaps, mask, init_state, update, marks)
    earlier = jax.tree.map(lambda leaf: leaf[:-1], states)
    safe = jnp.where(mask, gaps, 1.0)
    rates = jax.vmap(lambda s, gap: intensity(s, gap[None])[0])(earlier, safe)
    # the slots without an event see the log of 1, and no gradient
    log_rates = jnp.log(jnp.where(mask, jnp.clip(rates, 1e-30), 1.0))
    last = here[-1] if here.shape[0] else jnp.zeros((), here.dtype)
    widths = jnp.append(gaps, jnp.asarray(T, here.dtype) - last)
    integrals = jax.vmap(
        lambda s, w: _integral(s, w, intensity, integral, nodes_per_interval)
    )(states, widths)
    return log_rates.sum() - integrals.sum()


def history_intensity_sample(
    key: PRNGKeyArray,
    T: Float[Array, ""],
    init_state: PyTree,
    update: Update,
    intensity: StateIntensity,
    lambda_max: Callable[[Any], Array],
    max_events: int,
    max_candidates: int | None = None,
) -> SampleResult:
    r"""Ogata thinning for an unmarked process read from its history.

    Args:
        key: PRNG key.
        T: Window length.
        init_state: State before the first event.
        update: See :func:`history_intensity_log_prob`; ``mark`` is ``None``.
        intensity: See :func:`history_intensity_log_prob`.
        lambda_max: ``state -> λ̄``, a bound of ``intensity(state, elapsed)``
            for every ``elapsed ≥ 0``. One that is too small biases the sample.
        max_events: Size of the padded buffer.
        max_candidates: Number of proposals; ``4 * max_events`` by default.

    Returns:
        ``(times, mask, n_proposals)``. The state is worked out again for each
        proposal, at a cost of ``max_candidates * max_events`` updates.
    """

    def state_of(history: EventHistory) -> PyTree:
        before, here = _gaps(history.times, history.mask)
        states = _states(here - before, history.mask, init_state, update, None)
        # a padded slot keeps the state, so the last one is the state now
        return jax.tree.map(lambda leaf: leaf[-1], states)

    def rate(t: Float[Array, ""], history: EventHistory) -> Float[Array, ""]:
        elapsed = t - history.last_time()
        return intensity(state_of(history), elapsed[None])[0]

    return thinning_sample(
        key=key,
        conditional_intensity_fn=rate,
        lambda_max_fn=lambda history: lambda_max(state_of(history)),
        T=jnp.asarray(T, float),
        max_events=max_events,
        max_candidates=max_candidates,
    )
