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

import jax
import jax.numpy as jnp
from integrix.operator import VolterraOperator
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


def _per_process(
    row_fn: Callable[..., Array],
    scalars: tuple[Array, ...],
    rows: tuple[Array, ...],
) -> Array:
    """Apply ``row_fn`` to each process of a joint batch.

    The batch is the broadcast of the ``scalars`` (one value per process) and
    the leading axes of the ``rows`` (one event buffer per process, the event
    axis last). Each process gets one call ``row_fn(*scalars, *rows)`` on
    scalars and vectors, since `VolterraOperator` takes a single time axis
    and scalar coefficients.

    Args:
        row_fn: The per-process function; returns an array of any shape.
        scalars: Per-process values, each broadcastable to the batch.
        rows: Per-process event buffers, each ``(*batch, n)`` after
            broadcasting.

    Returns:
        ``row_fn``'s output for every process, with the batch shape in front.
    """
    scalars = tuple(jnp.asarray(x) for x in scalars)
    rows = tuple(jnp.asarray(r) for r in rows)
    batch = jnp.broadcast_shapes(
        *(x.shape for x in scalars), *(r.shape[:-1] for r in rows)
    )
    n = jnp.broadcast_shapes(*(r.shape[-1:] for r in rows))
    size = math.prod(batch)
    flat_scalars = [jnp.broadcast_to(x, batch).reshape(size) for x in scalars]
    flat_rows = [jnp.broadcast_to(r, (*batch, *n)).reshape(size, *n) for r in rows]
    out = jax.vmap(row_fn)(*flat_scalars, *flat_rows)
    return out.reshape(*batch, *out.shape[1:])


def _ordered_before(
    t: Float[Array, ""],
    times: Float[Array, " n"],
    mask: Bool[Array, " n"],
    inclusive: bool,
) -> tuple[Float[Array, " n"], Bool[Array, " n"]]:
    """The events sorted by time and clipped to ``t``, and which of them count.

    Sorting makes the query independent of the buffer order and of where the
    padding sits; clipping at ``t`` keeps the sorted times ascending with the
    later events (which carry no mass) stacked at ``t``.
    """
    order = jnp.argsort(times, stable=True)
    sorted_times = times[order]
    sorted_mask = mask[order]
    before = sorted_times <= t if inclusive else sorted_times < t
    return jnp.minimum(sorted_times, t), sorted_mask & before


def _excitation_row(
    t: Float[Array, ""],
    alpha: Float[Array, ""],
    beta: Float[Array, ""],
    times: Float[Array, " n"],
    mask: Bool[Array, " n"],
) -> Float[Array, ""]:
    """(𝒱 dN)(t⁻) = ∑_{tᵢ < t} α e^(−β(t − tᵢ)) for one process."""
    grid, masses = _ordered_before(t, times, mask, inclusive=False)
    # the query time closes the grid with no mass of its own
    grid = jnp.concatenate([grid, t[None]])
    masses = jnp.concatenate([masses, jnp.zeros((1,), dtype=bool)])
    return VolterraOperator(alpha, beta).atoms(grid, masses)[-1]


def _integrated_excitation_row(
    t: Float[Array, ""],
    alpha: Float[Array, ""],
    beta: Float[Array, ""],
    times: Float[Array, " n"],
    mask: Bool[Array, " n"],
) -> Float[Array, ""]:
    """(𝒱 N)(t) = ∑_{tᵢ ≤ t} (α/β)(1 − e^(−β(t − tᵢ))) for one process.

    The counting function N is a step, which `VolterraOperator` integrates
    exactly as a piecewise-linear function sampled twice at each event: once
    with the count before the jump and once with the count after it, over an
    interval of zero width.
    """
    grid, counted = _ordered_before(t, times, mask, inclusive=True)
    dtype = jnp.result_type(grid.dtype, float)
    after = jnp.cumsum(counted.astype(dtype))
    before = after - counted.astype(dtype)
    # N(tᵢ⁻), N(tᵢ) at each event, then N(t) at the query time
    doubled = jnp.stack([grid, grid], axis=-1).reshape(-1)
    counts = jnp.stack([before, after], axis=-1).reshape(-1)
    total = jnp.sum(counted.astype(dtype), keepdims=True)
    grid = jnp.concatenate([doubled, t[None]])
    counts = jnp.concatenate([counts, total])
    return VolterraOperator(alpha, beta)(grid, counts)[-1]


def _events_excitation_row(
    alpha: Float[Array, ""],
    beta: Float[Array, ""],
    times: Float[Array, " n"],
    mask: Bool[Array, " n"],
) -> Float[Array, " n"]:
    """(𝒱 dN)(tᵢ⁻) at each buffered event, in buffer order, for one process.

    Earlier buffer positions count as earlier events (ties included), as in
    Ozaki's recursion; padded or masked positions carry no mass.
    """
    return VolterraOperator(alpha, beta).atoms(times, mask)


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
    the baseline plus `VolterraOperator.atoms` on the events before ``t``.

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
    excitation = _per_process(
        _excitation_row, (t, alpha, beta), (event_times, mask)
    )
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
    `VolterraOperator` applied to the counting function N.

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
    integrated = _per_process(
        _integrated_excitation_row, (t_arr, alpha, beta), (event_times, mask)
    )
    return mu * t_arr + integrated


def exp_hawkes_log_prob(
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    T: Float[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Log-likelihood :math:`\sum_i \log \lambda^*(t_i) - \Lambda(T)` for exp Hawkes.

    The intensities at the events come from one `VolterraOperator.atoms`
    scan over the buffer (Ozaki's O(n) recursion, composed by an associative
    scan), and the compensator from `exp_hawkes_cumulative_intensity`.
    The scan reads the buffer in order, so the events must be sorted; masked
    positions (padding or holes) carry no mass wherever they sit in it.

    Args:
        event_times: Padded, sorted event times.
        mask: Event mask.
        T: Observation window length.
        mu: Baseline.
        alpha: Excitation amplitude.
        beta: Excitation decay.

    Returns:
        Scalar log-likelihood (one per process for batched inputs).
    """
    event_times = jnp.asarray(event_times)
    mask = jnp.asarray(mask)
    n = jnp.broadcast_shapes(event_times.shape[-1:], mask.shape[-1:])[0]
    if n == 0:
        sum_log_lam = jnp.zeros(
            jnp.broadcast_shapes(
                event_times.shape[:-1], mask.shape[:-1], jnp.shape(mu)
            ),
            dtype=event_times.dtype,
        )
    else:
        # (𝒱 dN)(tᵢ⁻) at each buffered event
        excitation = _per_process(
            _events_excitation_row, (alpha, beta), (event_times, mask)
        )
        lam_at_events = _per_event(mu) + excitation
        # Guard the log at padding positions (masked out of the sum below).
        log_lam = jnp.log(jnp.clip(lam_at_events, 1e-30, jnp.inf))
        sum_log_lam = jnp.sum(jnp.where(mask, log_lam, 0.0), axis=-1)

    Lambda_T = exp_hawkes_cumulative_intensity(
        T, event_times, mask, mu, alpha, beta
    )
    return sum_log_lam - Lambda_T


def exp_hawkes_lambda_max(
    history: EventHistory,
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Upper bound :math:`\mu + \alpha \cdot N(t)` valid from the last event onward."""
    n = jnp.sum(history.mask).astype(mu.dtype)
    return mu + alpha * n


def exp_hawkes_sample(
    key: PRNGKeyArray,
    T: Float[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    max_events: int,
    max_candidates: int | None = None,
) -> tuple[Float[Array, ...], Bool[Array, ...], Int[Array, ...]]:
    """Ogata thinning sample of an exponential-kernel Hawkes process.

    Uses the adaptive envelope :math:`\\bar\\lambda_k = \\mu + \\alpha k`
    valid for :math:`t \\geq t_k`. With a decaying excitation this
    bound is tight just after each event and loosens in between —
    efficient enough for :math:`\\alpha / \\beta < 1` (sub-critical).
    """
    mu_arr = jnp.asarray(mu)
    alpha_arr = jnp.asarray(alpha)
    beta_arr = jnp.asarray(beta)

    def intensity(t: Array, history: EventHistory) -> Array:
        return exp_hawkes_intensity(
            t, history.times, history.mask, mu_arr, alpha_arr, beta_arr
        )

    def lambda_max(history: EventHistory) -> Array:
        return exp_hawkes_lambda_max(history, mu_arr, alpha_arr)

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
) -> Float[Array, ...]:
    r"""Log-likelihood for a general-kernel Hawkes process.

    Args:
        event_times: Padded event times.
        mask: Event mask.
        T: Window length.
        mu: Baseline rate.
        kernel_fn: ``φ(τ) -> Array`` broadcast-friendly.
        kernel_integral_fn: ``(a, b) -> ∫_a^b φ(s) ds`` broadcast-friendly.
            Used for the compensator term; closed-form forms give exact
            gradients, quadrature fallbacks (see the operator layer)
            trade some accuracy for generality.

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
    lam_at_events = mu + per_i
    log_lam = jnp.log(jnp.clip(lam_at_events, 1e-30, jnp.inf))
    sum_log_lam = jnp.sum(jnp.where(mask, log_lam, 0.0), axis=-1)

    Lambda_T = general_hawkes_cumulative_intensity(
        T, event_times, mask, mu, kernel_integral_fn
    )
    return sum_log_lam - Lambda_T


def general_hawkes_sample(
    key: PRNGKeyArray,
    T: Float[Array, ...],
    mu: Float[Array, ...],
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
    """
    mu_arr = jnp.asarray(mu)

    def intensity(t: Array, history: EventHistory) -> Array:
        return general_hawkes_intensity(
            t, history.times, history.mask, mu_arr, kernel_fn
        )

    return thinning_sample(
        key=key,
        conditional_intensity_fn=intensity,
        lambda_max_fn=kernel_max_fn,
        T=T,
        max_events=max_events,
        max_candidates=max_candidates,
    )
