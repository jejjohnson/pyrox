r"""Self-exciting spatiotemporal point process (ETAS-style Hawkes).

The conditional intensity given the history :math:`\mathcal{H}_t` is

.. math::
    \lambda^*(s, t) = \mu + \sum_{t_i < t} \alpha \,
                     k_t(t - t_i) \, k_s(s - s_i),

with separable exponential-Gaussian triggering kernel

.. math::
    k_t(\tau) = \beta e^{-\beta \tau}, \qquad
    k_s(\Delta s) = \frac{1}{(2\pi)^{d/2} \sigma^d}
                    \exp\!\left(-\frac{\|\Delta s\|^2}{2 \sigma^2}\right).

Both kernels integrate to one over their unbounded supports, so the
compensator on :math:`D \times [t_0, t_1)` admits the closed-form

.. math::
    \Lambda = \mu |D| (t_1 - t_0) + \alpha \sum_{i}
              \big(1 - e^{-\beta (t_1 - t_i)}\big)
              \, \kappa_i,

where :math:`\kappa_i = \int_D k_s(s - s_i)\, ds \in (0, 1]` measures
the fraction of the spatial kernel mass that falls inside ``D``. We
provide both the **infinite-domain approximation** :math:`\kappa_i = 1`
(fast, exact when :math:`\sigma` is small relative to the domain and
events are interior) and a **boundary-corrected** form using the
product of axis-wise normal-CDF differences (still O(n)).

Sub-criticality requires :math:`\alpha < 1` — the spatial and temporal
kernels each integrate to one over :math:`\mathbb{R}^d` and
:math:`(0, \infty)`, so the branching ratio collapses to :math:`\alpha`.

Following the temporal Hawkes module
(:mod:`pyrox_xtreme.point_processes.primitives.hawkes`), the user-facing
log-prob takes padded ``(locations, times, mask)`` inputs and the
sampler returns the same triple plus the number of events.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.special import erf
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_xtreme.point_processes._domain import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes._results import SpatiotemporalSampleResult


def _gaussian_kernel(
    delta: Float[Array, ...],
    sigma: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Isotropic Gaussian density :math:`k_s(\Delta s)` on :math:`\mathbb{R}^d`."""
    delta = jnp.asarray(delta)
    sigma = jnp.asarray(sigma)
    d = delta.shape[-1]
    sq = jnp.sum(delta * delta, axis=-1)
    log_norm = -0.5 * d * jnp.log(2.0 * jnp.pi) - d * jnp.log(sigma)
    return jnp.exp(log_norm - 0.5 * sq / (sigma * sigma))


def _gaussian_box_mass(
    centre: Float[Array, ...],
    spatial: RectangularDomain,
    sigma: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Mass of a centered isotropic Gaussian inside the rectangular domain.

    Uses the axis-wise factorisation
    :math:`\int_D k_s(s - c)\, ds = \prod_j \tfrac{1}{2}
    [\mathrm{erf}((b_j - c_j)/(\sigma\sqrt 2))
     - \mathrm{erf}((a_j - c_j)/(\sigma\sqrt 2))]`,
    which is exact for the isotropic Gaussian on an axis-aligned box.
    """
    sigma_sqrt2 = sigma * jnp.sqrt(2.0)
    upper = (spatial.hi - centre) / sigma_sqrt2
    lower = (spatial.lo - centre) / sigma_sqrt2
    per_axis = 0.5 * (erf(upper) - erf(lower))
    return jnp.prod(per_axis, axis=-1)


def stpp_hawkes_intensity(
    s: Float[Array, ...],
    t: Float[Array, ...],
    event_locations: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    sigma: Float[Array, ...],
) -> Float[Array, ...]:
    r"""Conditional intensity :math:`\lambda^*(s, t)` of the ETAS Hawkes process.

    Args:
        s: ``(d,)`` query location (scalar event) or ``(N, d)`` batch.
        t: Scalar or ``(N,)`` query time.
        event_locations: ``(max_events, d)`` past event locations.
        event_times: ``(max_events,)`` past event times.
        mask: ``(max_events,)`` boolean event mask.
        mu: Baseline rate (positive scalar).
        alpha: Excitation amplitude (must satisfy ``alpha < 1`` for
            sub-criticality).
        beta: Temporal decay rate (positive).
        sigma: Spatial bandwidth (positive).

    Returns:
        Intensity at the query, with shape matching the broadcast of
        ``t`` and ``s``'s leading axes.
    """
    s = jnp.asarray(s)
    t_arr = jnp.asarray(t)

    if t_arr.ndim == 0:
        past = mask & (event_times < t_arr)
        # Clip ``dt`` to non-negative before the exponential. With
        # negative ``dt`` (future / padding events) ``exp(-β·dt)`` can
        # overflow to ``+inf``, and ``inf · 0`` from the masked-out
        # branch then poisons the result with ``nan`` even though the
        # term should contribute zero. The mask is still applied below
        # to zero out the future events; ``dt_pos`` only keeps
        # intermediates finite.
        dt_pos = jnp.clip(t_arr - event_times, 0.0, jnp.inf)
        delta = s[..., None, :] - event_locations
        spatial = _gaussian_kernel(delta, sigma)
        temporal = beta * jnp.exp(-beta * dt_pos)
        contribs = jnp.where(past, alpha * temporal * spatial, 0.0)
        return mu + jnp.sum(contribs, axis=-1)

    past = mask & (event_times < t_arr[..., None])
    dt_pos = jnp.clip(t_arr[..., None] - event_times, 0.0, jnp.inf)
    delta = s[..., None, :] - event_locations
    spatial = _gaussian_kernel(delta, sigma)
    temporal = beta * jnp.exp(-beta * dt_pos)
    contribs = jnp.where(past, alpha * temporal * spatial, 0.0)
    return mu + jnp.sum(contribs, axis=-1)


def stpp_hawkes_compensator(
    event_locations: Float[Array, ...],
    event_times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    sigma: Float[Array, ...],
    spatial: RectangularDomain,
    temporal: TemporalDomain,
    boundary_correction: bool = True,
) -> Float[Array, ...]:
    r"""Closed-form compensator :math:`\Lambda` of the ETAS Hawkes process.

    .. math::
        \Lambda = \mu |D| (t_1 - t_0) + \alpha \sum_i
                  (1 - e^{-\beta (t_1 - t_i)}) \kappa_i,

    where :math:`\kappa_i = \int_D k_s(s - s_i)\, ds` is exactly
    :math:`1` if ``boundary_correction=False`` (infinite-domain
    approximation, valid when :math:`\sigma` is small relative to the
    box and events are interior) or computed via axis-wise erf when
    ``boundary_correction=True``.
    """
    dt = jnp.clip(temporal.t1 - event_times, 0.0, jnp.inf)
    temporal_factor = 1.0 - jnp.exp(-beta * dt)

    if boundary_correction:
        spatial_factor = jax.vmap(_gaussian_box_mass, in_axes=(0, None, None))(
            event_locations, spatial, sigma
        )
    else:
        spatial_factor = jnp.ones_like(temporal_factor)

    excitation = alpha * jnp.sum(
        jnp.where(mask, temporal_factor * spatial_factor, 0.0), axis=-1
    )
    baseline = mu * spatial.volume() * temporal.duration
    return baseline + excitation


def stpp_hawkes_log_prob(
    locations: Float[Array, ...],
    times: Float[Array, ...],
    mask: Bool[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    sigma: Float[Array, ...],
    spatial: RectangularDomain,
    temporal: TemporalDomain,
    boundary_correction: bool = True,
) -> Float[Array, ...]:
    r"""Log-likelihood :math:`\sum_i \log \lambda^*(s_i, t_i) - \Lambda`.

    Computed by O(n²) pairwise construction of the per-event
    intensities (matches the temporal :func:`general_hawkes_log_prob`
    pattern); for typical event counts under a few thousand this is
    competitive with the recursive Ozaki form and far simpler to
    extend to non-exponential temporal kernels in a follow-up.
    """
    locations = jnp.asarray(locations)
    times = jnp.asarray(times)

    dt = times[..., :, None] - times[..., None, :]
    delta = locations[..., :, None, :] - locations[..., None, :, :]
    spatial_vals = _gaussian_kernel(delta, sigma)
    temporal_vals = beta * jnp.exp(-beta * jnp.clip(dt, 0.0, jnp.inf))

    # Define causal precedence by *timestamp*, not buffer position.
    # Position-based masking (``idx_j < idx_i``) silently treats
    # whichever rows the caller wrote first as "earlier" — for an
    # unsorted buffer this turns future events into spurious parents,
    # and the ``clip(dt, 0, inf)`` then injects them at the maximum
    # temporal-kernel value. Timestamp comparison is correct
    # regardless of the row order chosen by the caller (Codex P2 in
    # PR #13 review).
    strictly_before = times[..., None, :] < times[..., :, None]
    pair_valid = strictly_before & mask[..., None, :]
    contribs = alpha * temporal_vals * spatial_vals
    per_event = jnp.sum(jnp.where(pair_valid, contribs, 0.0), axis=-1)
    lam_at_events = mu + per_event
    log_lam = jnp.log(jnp.clip(lam_at_events, 1e-30, jnp.inf))
    sum_log_lam = jnp.sum(jnp.where(mask, log_lam, 0.0), axis=-1)

    Lambda = stpp_hawkes_compensator(
        locations,
        times,
        mask,
        mu,
        alpha,
        beta,
        sigma,
        spatial,
        temporal,
        boundary_correction=boundary_correction,
    )
    return sum_log_lam - Lambda


def stpp_hawkes_lambda_max(
    n_events: Int[Array, ...],
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    sigma: Float[Array, ...],
    n_dims: int,
) -> Float[Array, ...]:
    r"""Adaptive upper bound :math:`\bar\lambda = \mu + N \alpha \beta k_s(0)`.

    The temporal kernel peaks at :math:`\beta` and the spatial kernel
    peaks at :math:`(2\pi)^{-d/2} / \sigma^d`. For a sub-critical
    process this bound is finite and tight just after the most recent
    event; it loosens between events but stays a true upper bound.
    """
    n = jnp.asarray(n_events).astype(jnp.asarray(mu).dtype)
    peak_spatial = (2.0 * jnp.pi) ** (-0.5 * n_dims) / (sigma**n_dims)
    return mu + n * alpha * beta * peak_spatial


def stpp_hawkes_sample(
    key: PRNGKeyArray,
    mu: Float[Array, ...],
    alpha: Float[Array, ...],
    beta: Float[Array, ...],
    sigma: Float[Array, ...],
    spatial: RectangularDomain,
    temporal: TemporalDomain,
    max_events: int,
) -> tuple[Float[Array, ...], Float[Array, ...], Bool[Array, ...], Int[Array, ...]]:
    r"""Exact sample, from one event to the next.

    The rate over all of space is that of a temporal Hawkes process,

    .. math::
        \mu |D| + E(t), \qquad
        E(t) = \alpha \beta \sum_{t_i < t} e^{-\beta (t - t_i)},

    so the next event is the earlier of two waits: an exponential one with
    rate :math:`\mu |D|`, and one for :math:`E`, whose integral has a closed
    inverse (Dassios & Zhao, 2013). No proposal is refused in time.

    1. Draw both waits and move to the earlier one.
    2. An event of the first kind falls uniformly in ``D``. One of the second
       kind picks a parent with probability :math:`\propto e^{-\beta (t - t_i)}`
       and falls round it with the Gaussian :math:`k_s`.
    3. A child outside ``D`` is dropped and has no children, since the
       intensity only knows the events in ``D``.

    The loop runs until the window ends or the buffer is full
    (:func:`jax.lax.while_loop`), so there is no budget of proposals to use
    up. It works under ``jit`` and ``vmap``, and has no reverse-mode gradient.

    Args:
        key: PRNG key.
        mu: Baseline rate.
        alpha: Excitation amplitude (sub-critical: ``alpha < 1``).
        beta: Temporal decay.
        sigma: Spatial bandwidth.
        spatial: Spatial domain.
        temporal: Temporal interval.
        max_events: Static buffer cap.

    Returns:
        ``(locations, times, mask, n_events)`` with ``times`` sorted
        ascending. The record covers the whole window unless
        ``n_events == max_events``: then the buffer was full, the record may
        end early, and ``max_events`` should be larger.
    """
    lo, hi, t0, t1 = spatial.lo, spatial.hi, temporal.t0, temporal.t1
    dtype = jnp.result_type(mu, alpha, beta, sigma, lo, hi, t0, t1, float)
    mu, alpha, beta, sigma = (
        jnp.asarray(p, dtype=dtype) for p in (mu, alpha, beta, sigma)
    )
    # the clock starts at 0: far from the origin, a float32 cannot add a short wait
    length = (jnp.asarray(t1) - jnp.asarray(t0)).astype(dtype)
    tiny = jnp.finfo(dtype).tiny
    own_rate = mu * spatial.volume()

    def running(carry):
        _, _, _, count, t, _ = carry
        return (t < length) & (count < max_events)

    def step(carry):
        key, locs, times, count, t, excitation = carry
        key, k_own, k_child, k_parent, k_loc, k_move = random.split(key, 6)

        # -log(u) > 0, so a rate of zero gives an infinite wait and no nan
        wait_own = -jnp.log(random.uniform(k_own, dtype=dtype, minval=tiny)) / own_rate
        # ∫₀ʷ E e^{-βs} ds = -log(u) has no solution when the children run out
        # first: `left` is then negative, and the wait infinite
        spent = -jnp.log(random.uniform(k_child, dtype=dtype, minval=tiny))
        left = 1.0 - beta * spent / excitation
        wait_child = jnp.where(
            left > 0, -jnp.log(jnp.where(left > 0, left, 1.0)) / beta, jnp.inf
        )
        wait = jnp.minimum(wait_own, wait_child)
        t = t + wait
        excitation = excitation * jnp.exp(-beta * wait)

        slots = jnp.arange(max_events)
        parent = random.categorical(
            k_parent, jnp.where(slots < count, beta * (times - t), -jnp.inf)
        )
        near = locs[parent] + sigma * random.normal(
            k_move, (spatial.n_dims,), dtype=dtype
        )
        anywhere = spatial.sample_uniform(k_loc, shape=()).astype(dtype)
        place = jnp.where(wait_child < wait_own, near, anywhere)

        keep = (t < length) & spatial.contains(place)
        locs = locs.at[count].set(jnp.where(keep, place, locs[count]))
        times = times.at[count].set(jnp.where(keep, t, times[count]))
        excitation = excitation + jnp.where(keep, alpha * beta, 0.0)
        return key, locs, times, count + keep.astype(jnp.int32), t, excitation

    start = (
        key,
        jnp.zeros((max_events, spatial.n_dims), dtype=dtype),
        jnp.full((max_events,), length),
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0.0, dtype=dtype),
        jnp.asarray(0.0, dtype=dtype),
    )
    _, locs, times, count, _, _ = jax.lax.while_loop(running, step, start)
    mask = jnp.arange(max_events) < count
    locations = jnp.where(mask[:, None], locs, lo)
    end = jnp.asarray(t1, dtype=dtype)
    before_end = jnp.nextafter(end, jnp.asarray(-jnp.inf, dtype=dtype))
    times = jnp.where(mask, jnp.minimum(t0 + times, before_end), end)
    return SpatiotemporalSampleResult(locations, times, mask, count)
