r"""Pure primitives for self-exciting (Hawkes) temporal point processes.

Given a baseline :math:`\mu > 0` and an excitation kernel
:math:`\phi(\tau) \geq 0` supported on :math:`\tau \geq 0`, the
conditional intensity given history :math:`\mathcal{H}_t` is

.. math::
    \lambda^*(t) = \mu + \sum_{t_i < t} \phi(t - t_i).

The compensator on ``[0, T]`` is

.. math::
    \Lambda(T) = \mu T + \sum_{i} \int_{t_i}^{T} \phi(s - t_i)\, ds
              = \mu T + \sum_{i} \Phi(T - t_i),

with :math:`\Phi` the integral of :math:`\phi`. The log-likelihood is
:math:`\sum_i \log \lambda^*(t_i) - \Lambda(T)`.

The background can also move, :math:`\mu(t)`, as in a rate that follows a
season or a covariate. The log-likelihoods then take its value at every event
as ``mu`` and :math:`\int_0^T \mu(s)\, ds` as ``mu_integral``, and the
samplers take the function itself.

This module specialises the common **exponential kernel**
:math:`\phi(\tau) = \alpha e^{-\beta \tau}` and provides the
general-kernel machinery that routes through
:mod:`~pyrox_xtreme.point_processes.primitives.thinning` for sampling.

For the exponential kernel the excitation is a causal (Volterra) operator
𝒱 with kernel α e^(−β(t − s)), run by integrix's
:class:`integrix.operator.VolterraOperator` as a one-state scan (Ozaki's
recursion, composed by an associative scan):

    λ*(t) = μ + (𝒱 dN)(t⁻),    Λ(t) = μ t + (𝒱 N)(t)

The intensity applies 𝒱 to the point masses of the counting measure dN;
the compensator applies it to the counting function N itself, since
∫₀ᵗ α e^(−β(t − s)) N(s) ds = ∑_{tᵢ ≤ t} (α/β)(1 − e^(−β(t − tᵢ))).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes.primitives.thinning import thinning_sample


def _per_event(param: Float[Array, ...]) -> Array:
    """``param`` with a trailing singleton event axis.

    Process parameters have the batch shape; per-event arrays have the batch
    shape plus the event axis. The singleton pairs each process's parameter
    with its own row instead of with the event columns.
    """
    return jnp.asarray(param)[..., None]


def _background(
    mu: Float[Array, ...],
    mu_integral: Float[Array, ...] | None,
    T: Float[Array, ...],
) -> tuple[Array, Array]:
    """μ along the event axis and its integral over ``[0, T]``."""
    if mu_integral is None:
        return _per_event(mu), mu * jnp.asarray(T)
    return jnp.asarray(mu), jnp.asarray(mu_integral)


def _volterra(alpha: Float[Array, ""], beta: Float[Array, ""]):
    """integrix's `VolterraOperator` with kernel α e^(−β(t − s)).

    integrix is imported here rather than at the top of the module, so that
    importing pyrox_xtreme (and its EVT and Poisson users) does not load
    integrix and the libraries it brings (gaussx, functax, diffrax).
    """
    from integrix.operator import VolterraOperator

    return VolterraOperator(alpha, beta)


def _per_process(
    row_fn: Callable[..., Any],
    scalars: tuple[Array, ...],
    rows: tuple[Array, ...],
) -> Any:
    """Apply ``row_fn`` to each process of a joint batch.

    The batch is the broadcast of the ``scalars`` (one value per process) and
    the leading axes of the ``rows`` (one vector per process, the last axis
    its own length). Each process gets one call ``row_fn(*scalars, *rows)`` on
    scalars and vectors, since `VolterraOperator` takes a single time axis
    and scalar coefficients.

    Args:
        row_fn: The per-process function; returns an array of any shape.
        scalars: Per-process values, each broadcastable to the batch.
        rows: Per-process vectors, each ``(*batch, length)`` after
            broadcasting its leading axes.

    Returns:
        ``row_fn``'s output (an array or a tuple of them) for every process,
        with the batch shape in front.
    """
    scalars = tuple(jnp.asarray(x) for x in scalars)
    rows = tuple(jnp.asarray(r) for r in rows)
    batch = jnp.broadcast_shapes(
        *(x.shape for x in scalars), *(r.shape[:-1] for r in rows)
    )
    size = math.prod(batch)
    flat_scalars = [jnp.broadcast_to(x, batch).reshape(size) for x in scalars]
    flat_rows = [
        jnp.broadcast_to(r, (*batch, r.shape[-1])).reshape(size, r.shape[-1])
        for r in rows
    ]
    out = jax.vmap(row_fn)(*flat_scalars, *flat_rows)
    return jax.tree.map(lambda x: x.reshape(*batch, *x.shape[1:]), out)


def _event_rows(
    event_times: Float[Array, ...], mask: Bool[Array, ...]
) -> tuple[Array, Array]:
    """The event buffer and its mask, broadcast to one shape."""
    event_times = jnp.asarray(event_times)
    mask = jnp.asarray(mask)
    shape = jnp.broadcast_shapes(event_times.shape, mask.shape)
    return jnp.broadcast_to(event_times, shape), jnp.broadcast_to(mask, shape)


def _monotone(times: Float[Array, " n"], mask: Bool[Array, " n"]) -> Array:
    """An ascending grid for a sorted buffer, whatever its padding holds.

    Under the padded-buffer rule (valid events sorted) each masked position
    takes the running maximum of the valid times before it (the first valid
    time if none comes before), so padding anywhere in the buffer, at ``T``
    or at zero, adds no negative interval to the scan. The masked positions
    carry no mass, so where they sit on the grid does not change the result.
    """
    running = jax.lax.cummax(jnp.where(mask, times, -jnp.inf))
    first = jnp.min(jnp.where(mask, times, jnp.inf))
    grid = jnp.where(jnp.isneginf(running), first, running)
    # an all-masked buffer: no mass anywhere, any finite grid will do
    return jnp.where(jnp.isfinite(grid), grid, jnp.zeros_like(grid))


def _step_samples(
    times: Float[Array, " node"], jumps: Float[Array, " node"]
) -> tuple[Float[Array, " node2"], Float[Array, " node2"]]:
    """The counting function N on an ascending grid, as linear samples.

    Each node is sampled twice, with the count before its jump and after it,
    over an interval of zero width, so `VolterraOperator`'s piecewise-linear
    rule integrates the step exactly.
    """
    after = jnp.cumsum(jumps)
    before = after - jumps
    doubled = jnp.stack([times, times], axis=-1).reshape(-1)
    counts = jnp.stack([before, after], axis=-1).reshape(-1)
    return doubled, counts


def _queries_row(
    alpha: Float[Array, ""],
    beta: Float[Array, ""],
    queries: Float[Array, " query"],
    times: Float[Array, " n"],
    mask: Bool[Array, " n"],
    *,
    integrate: bool,
) -> Float[Array, " query"]:
    """The excitation (𝒱 dN)(t⁻) or its integral (𝒱 N)(t) at every query time.

    One scan for all the queries: the query times are merged with the events
    by one stable sort of the nodes, so k queries on n events cost
    O((n + k) log(n + k)), and the buffer may be in any order. Queries sort
    before events at equal times, which leaves an event at t out of the left
    limit (𝒱 dN)(t⁻); for the integral the events sort first, which counts
    it in N(t) (with zero weight, since its kernel has not yet acted).
    """
    dtype = jnp.result_type(times.dtype, queries.dtype, float)
    masses = mask.astype(dtype)
    zeros = jnp.zeros(queries.shape, dtype=dtype)
    k = queries.shape[0]
    if integrate:
        # N(tᵢ⁻), N(tᵢ) at each event and N(t) at each query, events first
        nodes = jnp.concatenate([times, times, queries]).astype(dtype)
        jumps = jnp.concatenate([jnp.zeros_like(masses), masses, zeros])
        first_query = 2 * times.shape[0]
    else:
        nodes = jnp.concatenate([queries, times]).astype(dtype)
        jumps = jnp.concatenate([zeros, masses])
        first_query = 0
    order = jnp.argsort(nodes, stable=True)
    rank = jnp.zeros_like(order).at[order].set(jnp.arange(order.shape[0]))
    at_queries = rank[first_query : first_query + k]
    grid, weights = nodes[order], jumps[order]
    operator = _volterra(alpha, beta)
    if integrate:
        # the doubled event copies already sit before and after each jump
        values = operator(grid, jnp.cumsum(weights))
    else:
        values = operator.atoms(grid, weights)
    return values[at_queries]


def _query_shape(t: Array, batch: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    """The output shape and the number of queries each process answers.

    ``t`` broadcasts against the process batch from the right, as
    ``t[..., None]`` does against the event buffers; its leading axes beyond
    the batch are the queries of every process.
    """
    shape = jnp.broadcast_shapes(t.shape, batch)
    extra = shape[: len(shape) - len(batch)]
    return shape, math.prod(extra)


def _at_queries(
    t: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    *,
    integrate: bool,
) -> Float[Array, ...]:
    """`_queries_row` over every process, with the old broadcasting rules."""
    t = jnp.asarray(t)
    event_times, mask = _event_rows(event_times, mask)
    batch = jnp.broadcast_shapes(
        event_times.shape[:-1], jnp.shape(alpha), jnp.shape(beta)
    )
    shape, k = _query_shape(t, batch)
    # (queries, *batch) → (*batch, queries)
    queries = jnp.moveaxis(jnp.broadcast_to(t, shape).reshape(k, *batch), 0, -1)

    def row(a: Array, b: Array, q: Array, times: Array, m: Array) -> Array:
        return _queries_row(a, b, q, times, m, integrate=integrate)

    out = _per_process(row, (alpha, beta), (queries, event_times, mask))
    return jnp.moveaxis(out, -1, 0).reshape(shape)


def _events_row(
    alpha: Float[Array, ""],
    beta: Float[Array, ""],
    window: Float[Array, ""],
    times: Float[Array, " n"],
    mask: Bool[Array, " n"],
) -> tuple[Float[Array, " n"], Float[Array, ""]]:
    """(𝒱 dN)(tᵢ⁻) at each buffered event and (𝒱 N)(T), for one sorted buffer.

    Earlier buffer positions count as earlier events (ties included), as in
    Ozaki's recursion; masked positions carry no mass. No sort: the grid is
    made ascending by `_monotone`, which the padded-buffer rule allows.
    """
    dtype = jnp.result_type(times.dtype, window.dtype, float)
    grid = jnp.minimum(_monotone(times, mask), window).astype(dtype)
    operator = _volterra(alpha, beta)
    excitation = operator.atoms(grid, mask)
    counted = (mask & (times <= window)).astype(dtype)
    doubled, counts = _step_samples(grid, counted)
    nodes = jnp.concatenate([doubled, window[None].astype(dtype)])
    samples = jnp.concatenate([counts, jnp.sum(counted, keepdims=True)])
    return excitation, operator(nodes, samples)[-1]


def _pairwise_intensity(
    t: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
) -> Float[Array, ...]:
    """λ*(t) = μ + α ∑_{tᵢ < t} e^(−β(t − tᵢ)) by its pairwise closed form.

    The thinning sampler asks for the intensity at one proposal at a time,
    inside its loop; there a vectorised O(n) sum beats a scan, whose sort and
    log-depth composition cost far more for a single query.
    """
    t_arr = jnp.asarray(t)
    alpha_ev, beta_ev = _per_event(alpha), _per_event(beta)
    # dt clipped to [0, ∞) before the exp, so a padding or future event (dt
    # negative) cannot overflow the discarded branch into a NaN β-gradient
    dt_pos = jnp.clip(t_arr[..., None] - event_times, 0.0, jnp.inf)
    past = mask & (event_times < t_arr[..., None])
    contributions = jnp.where(past, alpha_ev * jnp.exp(-beta_ev * dt_pos), 0.0)
    return mu + jnp.sum(contributions, axis=-1)


def exp_hawkes_intensity(
    t: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Conditional intensity of the exponential-kernel Hawkes process.

    :math:`\lambda^*(t) = \mu + \alpha \sum_{t_i < t} e^{-\beta (t - t_i)}`,
    the baseline plus `VolterraOperator.atoms` on the events, with every
    query time merged into one scan.

    Args:
        t: Evaluation time(s).
        event_times: Padded past events, in any order.
        mask: Event mask (holes are fine).
        mu: Baseline rate (positive).
        alpha: Excitation amplitude (positive).
        beta: Excitation decay rate (non-negative).

    Returns:
        :math:`\lambda^*(t)` with shape equal to the broadcast of
        ``t`` and the leading event-time batch dims.
    """
    excitation = _at_queries(t, event_times, mask, alpha, beta, integrate=False)
    return mu + excitation


def exp_hawkes_cumulative_intensity(
    t: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Exponential-kernel Hawkes compensator.

    :math:`\Lambda(t) = \mu t + (\alpha / \beta) \sum_{t_i \leq t}
    (1 - e^{-\beta(t - t_i)})`, the baseline's integral plus
    `VolterraOperator` applied to the counting function N, with every query
    time merged into one scan.

    Args:
        t: Evaluation time(s).
        event_times: Padded past events, in any order.
        mask: Event mask (holes are fine).
        mu: Baseline rate (positive).
        alpha: Excitation amplitude (positive).
        beta: Excitation decay rate (non-negative).

    Returns:
        :math:`\Lambda(t)` with shape equal to the broadcast of ``t`` and the
        leading event-time batch dims.
    """
    t_arr = jnp.asarray(t)
    integrated = _at_queries(t_arr, event_times, mask, alpha, beta, integrate=True)
    return mu * t_arr + integrated


def exp_hawkes_log_prob(
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    T: Float[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    *,
    mu_integral: Float[Array, ...] | None = None,
) -> Float[Array, ...]:
    r"""Log-likelihood :math:`\sum_i \log \lambda^*(t_i) - \Lambda(T)` for exp Hawkes.

    One `VolterraOperator.atoms` scan over the buffer gives the intensities
    at the events (Ozaki's O(n) recursion, composed by an associative scan),
    and the operator applied to the counting function N on the same grid
    gives the compensator. Neither sorts: the valid events must be in time
    order (the padded-buffer rule), while masked positions, padding or holes,
    may sit anywhere in the buffer and carry no mass.

    Args:
        event_times: Padded, sorted event times.
        mask: Event mask.
        T: Observation window length.
        mu: Baseline, one per process. With ``mu_integral``, the value of a
            background that moves at every event, shaped like ``event_times``.
        alpha: Excitation amplitude.
        beta: Excitation decay.
        mu_integral: :math:`\int_0^T \mu(s)\, ds` of a background that moves,
            one per process. ``None`` for a constant one.

    Returns:
        Scalar log-likelihood (one per process for batched inputs).
    """
    event_times, mask = _event_rows(event_times, mask)
    T_arr = jnp.asarray(T)
    if event_times.shape[-1] == 0:
        integral = mu * T_arr if mu_integral is None else jnp.asarray(mu_integral)
        batch = jnp.broadcast_shapes(event_times.shape[:-1], integral.shape)
        return -jnp.broadcast_to(integral, batch).astype(event_times.dtype)
    mu_at_events, integral = _background(mu, mu_integral, T_arr)
    # (𝒱 dN)(tᵢ⁻) at each buffered event and (𝒱 N)(T)
    excitation, integrated = _per_process(
        _events_row, (alpha, beta, T_arr), (event_times, mask)
    )
    lam_at_events = mu_at_events + excitation
    # Guard the log at padding positions (masked out of the sum below).
    log_lam = jnp.log(jnp.clip(lam_at_events, 1e-30, jnp.inf))
    sum_log_lam = jnp.sum(jnp.where(mask, log_lam, 0.0), axis=-1)
    return sum_log_lam - (integral + integrated)


def exp_hawkes_lambda_max(
    history: EventHistory,
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Upper bound :math:`\mu + \alpha \cdot N(t)` valid from the last event onward."""
    n = jnp.sum(history.mask).astype(mu.dtype)
    return mu + alpha * n


def _as_function(
    mu: Float[Array, ...] | Callable[[Array], Array],
) -> Callable[[Array], Array]:
    """The background as a function of time."""
    if callable(mu):
        return cast("Callable[[Array], Array]", mu)
    constant = jnp.asarray(mu)
    return lambda t: constant


def exp_hawkes_sample(
    key: PRNGKeyArray,
    T: Float[Array, ...],
    mu: Float[Array, ...] | Callable[[Array], Array],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    max_events: int,
    max_candidates: int | None = None,
    *,
    mu_max: Float[Array, ...] | None = None,
) -> tuple[Float[Array, ...], Bool[Array, ...], Int[Array, ...]]:
    """Ogata thinning sample of an exponential-kernel Hawkes process.

    Uses the adaptive envelope :math:`\\bar\\lambda_k = \\mu + \\alpha k`
    valid for :math:`t \\geq t_k`. With a decaying excitation this
    bound is tight just after each event and loosens in between —
    efficient enough for :math:`\\alpha / \\beta < 1` (sub-critical).

    For a background that moves, ``mu`` is the function ``t -> μ(t)`` and
    ``mu_max`` a bound of it on ``[0, T]``, which replaces :math:`\\mu` in the
    envelope. A bound that is too small biases the sample.
    """
    if mu_max is None:
        if callable(mu):
            raise ValueError(
                "A background that is a function of time needs `mu_max`, an "
                "upper bound of it on [0, T]."
            )
        mu_max = mu
    background, bound = _as_function(mu), jnp.asarray(mu_max)
    alpha_arr = jnp.asarray(alpha)
    beta_arr = jnp.asarray(beta)

    def intensity(t: Array, history: EventHistory) -> Array:
        # one proposal per call inside the thinning loop: the O(n) pairwise
        # sum, not the merged scan (see `_pairwise_intensity`)
        return _pairwise_intensity(
            t, history.times, history.mask, background(t), alpha_arr, beta_arr
        )

    def lambda_max(history: EventHistory) -> Array:
        return exp_hawkes_lambda_max(history, bound, alpha_arr)

    return thinning_sample(
        key=key,
        conditional_intensity_fn=intensity,
        lambda_max_fn=lambda_max,
        T=T,
        max_events=max_events,
        max_candidates=max_candidates,
    )


def general_hawkes_intensity(
    t: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    kernel_fn: Callable[[Array], Array],
) -> Float[Array, ...]:
    r"""Conditional intensity for a general kernel.

    :math:`\lambda^*(t) = \mu + \sum_{t_i < t} \phi(t - t_i)`.
    """
    t_arr = jnp.asarray(t)
    # dt clamped to [0, ∞) before the user kernel: padding/future events
    # produce negative dt, where an arbitrary kernel may be non-finite or
    # have non-finite gradients — the discarded ``jnp.where`` branch then
    # poisons autodiff with 0·inf = NaN. Kernels are only ever evaluated
    # on their supported domain τ ≥ 0.
    if t_arr.ndim == 0:
        past = mask & (event_times < t_arr)
        dt_pos = jnp.clip(t_arr - event_times, 0.0, jnp.inf)
        kernel_vals = kernel_fn(dt_pos)
        return mu + jnp.sum(jnp.where(past, kernel_vals, 0.0), axis=-1)
    past = mask & (event_times < t_arr[..., None])
    dt_pos = jnp.clip(t_arr[..., None] - event_times, 0.0, jnp.inf)
    kernel_vals = kernel_fn(dt_pos)
    return mu + jnp.sum(jnp.where(past, kernel_vals, 0.0), axis=-1)


def general_hawkes_cumulative_intensity(
    T: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    kernel_integral_fn: Callable[[Array, Array], Array],
) -> Float[Array, ...]:
    r"""Compensator :math:`\mu T + \sum_i \int_{t_i}^{T} \phi(s - t_i) ds`.

    Supports scalar and array-valued ``T``. Array ``T`` takes a pairwise
    branch — ``upper[k, i] = clip(T[k] - t_i)`` — mirroring the
    exponential-kernel primitive; the previous elementwise subtraction
    made ``cumulative_intensity(t=event_times)`` return ``upper ≡ 0``,
    so every kernel integral vanished and GOF diagnostics silently
    degenerated to a homogeneous Poisson with rate ``μ``.
    """
    T_arr = jnp.asarray(T)
    if T_arr.ndim == 0:
        lower = jnp.zeros_like(event_times)
        upper = jnp.clip(T_arr - event_times, 0.0, jnp.inf)
        per_event = kernel_integral_fn(lower, upper)
        return mu * T_arr + jnp.sum(jnp.where(mask, per_event, 0.0), axis=-1)
    # ``T[..., None]`` adds one axis that broadcasts against the events
    # axis — pairwise for an unbatched vector T against (n,) events, and
    # elementwise (one T per history) for batched aligned inputs, exactly
    # like the exponential-kernel primitive. Masking through the same
    # broadcast (rather than an unconditional ``mask[..., None, :]``,
    # which mixed masks across batch rows) keeps both cases correct.
    upper = jnp.clip(T_arr[..., None] - event_times, 0.0, jnp.inf)
    lower = jnp.zeros_like(upper)
    per_event = kernel_integral_fn(lower, upper)
    past = mask & (event_times <= T_arr[..., None])
    return mu * T_arr + jnp.sum(jnp.where(past, per_event, 0.0), axis=-1)


def general_hawkes_log_prob(
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    T: Float[Array, ...],
    mu: Float[Array, ...],
    kernel_fn: Callable[[Array], Array],
    kernel_integral_fn: Callable[[Array, Array], Array],
    *,
    mu_integral: Float[Array, ...] | None = None,
) -> Float[Array, ...]:
    r"""Log-likelihood for a general-kernel Hawkes process.

    Args:
        event_times: Padded event times.
        mask: Event mask.
        T: Window length.
        mu: Baseline rate, one per process. With ``mu_integral``, the value of a
            background that moves at every event, shaped like ``event_times``.
        kernel_fn: ``φ(τ) -> Array`` broadcast-friendly.
        kernel_integral_fn: ``(a, b) -> ∫_a^b φ(s) ds`` broadcast-friendly.
            Used for the compensator term; closed-form forms give exact
            gradients, quadrature fallbacks (see the operator layer)
            trade some accuracy for generality.
        mu_integral: :math:`\int_0^T \mu(s)\, ds` of a background that moves,
            one per process. ``None`` for a constant one.

    Returns:
        Scalar log-likelihood.
    """
    # λ*(t_i) per event via O(n²) pairwise construction (padded-mask-safe).
    # Precedence is decided by TIMESTAMP, not buffer position — index-based
    # comparison made log_prob change under a row permutation of the same
    # event set (same fix as the spatiotemporal twin). dt is clamped to
    # [0, ∞) before the user kernel so discarded (non-causal) pairs cannot
    # feed a negative argument whose value/gradient may be non-finite.
    dt = event_times[..., :, None] - event_times[..., None, :]
    dt_pos = jnp.clip(dt, 0.0, jnp.inf)
    kernel_vals = kernel_fn(dt_pos)
    strictly_before = event_times[..., None, :] < event_times[..., :, None]
    pair_valid = strictly_before & mask[..., None, :] & mask[..., :, None]
    per_i = jnp.sum(jnp.where(pair_valid, kernel_vals, 0.0), axis=-1)
    mu_at_events, integral = _background(mu, mu_integral, T)
    lam_at_events = mu_at_events + per_i
    log_lam = jnp.log(jnp.clip(lam_at_events, 1e-30, jnp.inf))
    sum_log_lam = jnp.sum(jnp.where(mask, log_lam, 0.0), axis=-1)

    triggered = general_hawkes_cumulative_intensity(
        T, event_times, mask, jnp.zeros(()), kernel_integral_fn
    )
    return sum_log_lam - (integral + triggered)


def general_hawkes_sample(
    key: PRNGKeyArray,
    T: Float[Array, ...],
    mu: Float[Array, ...] | Callable[[Array], Array],
    kernel_fn: Callable[[Array], Array],
    kernel_max_fn: Callable[[EventHistory], Array],
    max_events: int,
    max_candidates: int | None = None,
) -> tuple[Float[Array, ...], Bool[Array, ...], Int[Array, ...]]:
    r"""Ogata thinning for a general-kernel Hawkes process.

    The caller supplies ``kernel_max_fn(history) -> λ_bar`` — the
    history-dependent upper bound. For monotone-decreasing kernels
    with maximum at :math:`\tau = 0`, a safe choice is
    :math:`\mu + \phi(0) \cdot N(t)`; tighter bounds give higher
    acceptance.

    For a background that moves, ``mu`` is the function ``t -> μ(t)``, and the
    bound has to hold for its largest value on ``[0, T]``.
    """
    background = _as_function(mu)

    def intensity(t: Array, history: EventHistory) -> Array:
        return general_hawkes_intensity(
            t, history.times, history.mask, background(t), kernel_fn
        )

    return thinning_sample(
        key=key,
        conditional_intensity_fn=intensity,
        lambda_max_fn=kernel_max_fn,
        T=T,
        max_events=max_events,
        max_candidates=max_candidates,
    )
