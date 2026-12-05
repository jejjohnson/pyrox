"""Pure primitives for Markov-modulated Poisson processes (MMPP).

An MMPP emits events at rate ``rates[z]`` while a hidden continuous-time
Markov chain with generator ``G`` (rows sum to zero) sits in state ``z``.
With the event-rate matrix ``Λ = diag(rates)`` and the state probabilities
``π`` as a row vector, every quantity below is a product of propagators
``exp(Δ (G − p̄ Λ))``, where ``p̄`` is an optional retention (thinning)
probability:

* no event in the next τ days: ``Pr(N(t, t + τ] = 0) = π exp(τ (G − Λ)) 1``;
* the likelihood of events ``t₁ < … < tₙ`` on ``[0, T]``:
  ``π₀ exp(t₁ M) p̄(t₁) Λ exp((t₂ − t₁) M) … exp((T − tₙ) M) 1`` with
  ``M = G − p̄ Λ`` [Fischer and Meier-Hellstern, 1993];
* the forward filter, the normalised row vector after the last factor,
  which is ``Pr(Z(T) = z | detections)``.

Products of small numbers over long windows underflow, so every chain of
propagators is renormalised after each factor and the log normalisers are
summed: a product of entrywise non-negative matrices has no cancellation,
so the relative error grows only with the number of factors.

All functions are pure JAX (``jit`` / ``vmap`` / ``grad`` safe) and take
static buffer sizes; the 2 × 2 on–off source of
:class:`~pyrox_xtreme.point_processes.operators.MarkovModulatedPoisson` is
the common case, but any number of states works.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import random
from jax.scipy.linalg import expm
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes._results import SampleResult


def _propagate_log(
    state_probs: Float[Array, " S"],
    propagators: Float[Array, "K S S"],
    jumps: Float[Array, "K S"],
) -> tuple[Float[Array, ""], Float[Array, " S"]]:
    """Run ``v ← (v P_k) ⊙ j_k`` over ``k``, renormalising after each factor.

    Returns ``(log Σ v_final_unnormalised, v_final / Σ v_final)``: the log of
    ``π P₁ diag(j₁) … P_K diag(j_K) 1`` and the normalised forward vector.
    """
    v0 = jnp.asarray(state_probs)
    log_norm0 = jnp.log(jnp.sum(v0))
    v0 = v0 / jnp.sum(v0)

    def step(
        carry: tuple[Float[Array, " S"], Float[Array, ""]],
        inp: tuple[Float[Array, "S S"], Float[Array, " S"]],
    ) -> tuple[tuple[Float[Array, " S"], Float[Array, ""]], None]:
        v, log_total = carry
        propagator, jump = inp
        v = (v @ propagator) * jump
        norm = jnp.sum(v)
        # A zero norm means the sequence is impossible (log-likelihood
        # −inf); keep ``v`` finite so later steps do not produce NaN.
        safe_norm = jnp.where(norm > 0, norm, 1.0)
        return (v / safe_norm, log_total + jnp.log(norm)), None

    (v, log_total), _ = jax.lax.scan(step, (v0, log_norm0), (propagators, jumps))
    return log_total, v


def mmpp_no_event_log_prob(
    generator: Float[Array, "S S"],
    rates: Float[Array, " S"],
    state_probs: Float[Array, " S"],
    horizon: Float[Array, ""],
    n_steps: int = 32,
) -> Float[Array, ""]:
    """Log-probability of no event in the next ``horizon``: ``log π exp(τ (G − Λ)) 1``.

    The horizon is split into ``n_steps`` equal pieces and the propagator
    ``exp(τ/n (G − Λ))`` is applied ``n_steps`` times with renormalisation,
    so the result stays finite where ``exp(τ (G − Λ))`` itself underflows
    (a year-long horizon at a high event rate).

    Args:
        generator: Generator ``G`` of the modulating chain, ``(S, S)``,
            non-negative off-diagonal entries and rows summing to zero.
        rates: Event rate in each state, ``(S,)``; ``Λ = diag(rates)``.
        state_probs: Row vector ``π(t)`` of state probabilities, ``(S,)``.
        horizon: ``τ ≥ 0``, in the time unit of the rates.
        n_steps: Static number of propagator factors.

    Returns:
        Scalar ``log Pr(N(t, t + τ] = 0)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> G = jnp.array([[-1 / 18, 1 / 18], [1 / 2, -1 / 2]])
        >>> pi = jnp.array([0.9, 0.1])
        >>> p = 1 - jnp.exp(
        ...     mmpp_no_event_log_prob(G, jnp.array([0.0, 5.0]), pi, 7.0)
        ... )  # ≈ 0.355
    """
    generator = jnp.asarray(generator)
    rates = jnp.asarray(rates, dtype=generator.dtype)
    sub_generator = generator - jnp.diag(rates)
    step = jnp.asarray(horizon, dtype=generator.dtype) / n_steps
    propagator = expm(step * sub_generator)
    propagators = jnp.broadcast_to(propagator, (n_steps, *propagator.shape))
    jumps = jnp.ones((n_steps, rates.shape[-1]), dtype=generator.dtype)
    log_prob, _ = _propagate_log(state_probs, propagators, jumps)
    return log_prob


def mmpp_forward_filter(
    generator: Float[Array, "S S"],
    rates: Float[Array, " S"],
    state_probs: Float[Array, " S"],
    event_times: Float[Array, " N"],
    mask: Bool[Array, " N"],
    T: Float[Array, ""],
    retention_fn: Callable[[Array], Array] | None = None,
    breakpoints: Float[Array, " B"] | None = None,
    n_points: int = 100,
) -> tuple[Float[Array, ""], Float[Array, " S"]]:
    """Log-likelihood of thinned MMPP events and the filtered state at ``T``.

    When each event is kept independently with probability ``p̄(t)``, the
    kept events form an MMPP with event rates ``p̄(t) Λ`` (thinning is
    linear in the intensity). The likelihood of events ``t₁ < … < tₙ`` on
    ``[0, T]`` is ``π₀ ∏ᵢ [exp(∫ M) p̄(tᵢ) Λ] exp(∫ M) 1`` with
    ``M(t) = G − p̄(t) Λ``; the normalised forward vector after the last
    factor is ``π(T) = Pr(Z(T) = · | events)``.

    The time-ordered exponential between events is evaluated on a merged
    grid of ``n_points`` uniform nodes, the ``breakpoints`` and the event
    times, with ``p̄`` taken at each segment's midpoint. A piecewise-
    constant ``p̄`` whose jumps are all in ``breakpoints`` (as
    :meth:`ScheduleRetention.breakpoints
    <pyrox_xtreme.point_processes.operators.ScheduleRetention.breakpoints>`
    returns) is therefore integrated exactly.

    Args:
        generator: Generator ``G`` of the modulating chain, ``(S, S)``.
        rates: Event rate in each state, ``(S,)``.
        state_probs: Initial state probabilities ``π₀``, ``(S,)``.
        event_times: Padded, sorted event times, ``(N,)``.
        mask: Contiguous-prefix mask of real events, ``(N,)``.
        T: Window length.
        retention_fn: ``t -> p̄(t)``, the retention averaged over the
            marks; ``None`` means every event is observed. It must not
            depend on the marks: under separable marks the detections are
            an MMPP only for the mark-averaged retention.
        breakpoints: Times where ``p̄`` jumps, ``(B,)``; clipped to
            ``[0, T]``.
        n_points: Static number of uniform grid nodes on ``[0, T]``.

    Returns:
        ``(log_prob, state_probs)``: the scalar log-likelihood and the
        filtered state probabilities ``π(T)``, ``(S,)``.
    """
    generator = jnp.asarray(generator)
    dtype = generator.dtype
    rates = jnp.asarray(rates, dtype=dtype)
    T_arr = jnp.asarray(T, dtype=dtype)
    event_times = jnp.asarray(event_times, dtype=dtype)
    mask = jnp.asarray(mask, dtype=jnp.bool_)

    grid = jnp.linspace(0.0, 1.0, n_points, dtype=dtype) * T_arr
    if breakpoints is None:
        breakpoints = jnp.zeros((0,), dtype=dtype)
    breakpoints = jnp.clip(jnp.asarray(breakpoints, dtype=dtype), 0.0, T_arr)
    # Padded slots sit at T and carry no jump, so they add zero-length
    # segments only.
    events = jnp.where(mask, jnp.clip(event_times, 0.0, T_arr), T_arr)

    nodes = jnp.concatenate([grid, breakpoints, events])
    is_event = jnp.concatenate(
        [
            jnp.zeros(grid.shape[0] + breakpoints.shape[0], dtype=jnp.bool_),
            mask,
        ]
    )
    order = jnp.argsort(nodes, stable=True)
    nodes = nodes[order]
    is_event = is_event[order]
    previous = jnp.concatenate([jnp.zeros((1,), dtype=dtype), nodes[:-1]])
    widths = nodes - previous
    midpoints = 0.5 * (nodes + previous)

    if retention_fn is None:
        p_mid = jnp.ones_like(midpoints)
        p_node = jnp.ones_like(nodes)
    else:
        p_mid = jax.vmap(retention_fn)(midpoints).astype(dtype)
        p_node = jax.vmap(retention_fn)(nodes).astype(dtype)

    sub_generators = generator[None] - p_mid[:, None, None] * jnp.diag(rates)[None]
    propagators = jax.vmap(expm)(widths[:, None, None] * sub_generators)
    jumps = jnp.where(
        is_event[:, None], p_node[:, None] * rates[None], jnp.ones_like(rates)[None]
    )
    return _propagate_log(state_probs, propagators, jumps)


def mmpp_sample(
    key: PRNGKeyArray,
    generator: Float[Array, "S S"],
    rates: Float[Array, " S"],
    state_probs: Float[Array, " S"],
    T: Float[Array, ""],
    max_events: int,
    max_candidates: int | None = None,
) -> SampleResult:
    """Sample an MMPP on ``[0, T]`` by uniformisation.

    Epochs arrive as a Poisson process of rate
    ``R = maxₛ (rates[s] − G[s, s])`` (``max(α, λ_on + β)`` for the on–off
    source); at each epoch in state ``s`` an event
    happens with probability ``rates[s] / R``, a switch to ``j ≠ s`` with
    probability ``G[s, j] / R``, and nothing otherwise. This is exact for the
    joint process of states and events.

    Args:
        key: JAX PRNG key.
        generator: Generator ``G``, ``(S, S)``.
        rates: Event rate in each state, ``(S,)``.
        state_probs: Distribution of the state at ``t = 0``, ``(S,)``.
        T: Window length.
        max_events: Static size of the event buffer.
        max_candidates: Static number of uniformisation epochs. About
            ``R T`` epochs fall in the window, far more than the expected
            number of events for an episodic source. The default is
            ``R T + 6 √(R T) + 10``, computed from concrete parameters; with
            traced parameters (the generator or ``T`` passed through ``jit``
            as arguments) it must be given.

    Returns:
        :class:`SampleResult` ``(times, mask, n_events)``: sorted event times
        padded with ``T``, the contiguous-prefix mask, and the number of
        epochs that fell inside the window. ``n_events == max_candidates``
        means the epochs ran out before ``T`` and the window was truncated;
        the operator raises on it. The number of events is ``mask.sum()``.

    Raises:
        ValueError: ``max_candidates`` is ``None`` and the parameters are
            traced.
    """
    generator = jnp.asarray(generator)
    dtype = generator.dtype
    rates = jnp.asarray(rates, dtype=dtype)
    T_arr = jnp.asarray(T, dtype=dtype)
    n_states = rates.shape[-1]

    exit_rates = -jnp.diagonal(generator)
    uniform_rate = jnp.maximum(jnp.max(rates + exit_rates), 1e-30)
    if max_candidates is None:
        max_candidates = _default_max_candidates(uniform_rate * T_arr)
    # Per state: [event, switch to 0, …, switch to S−1] probabilities; the
    # diagonal of G carries the "stay" mass, so it is zeroed here and the
    # remainder of each row is "nothing happens".
    switch = generator * (1.0 - jnp.eye(n_states, dtype=dtype))
    outcome_probs = jnp.concatenate([rates[:, None], switch], axis=1) / uniform_rate
    cumulative = jnp.cumsum(outcome_probs, axis=1)

    key_state, key_gap, key_u = random.split(key, 3)
    state0 = random.categorical(key_state, jnp.log(jnp.asarray(state_probs)))
    gaps = random.exponential(key_gap, (max_candidates,), dtype=dtype) / uniform_rate
    epochs = jnp.cumsum(gaps)
    draws = random.uniform(key_u, (max_candidates,), dtype=dtype)

    def step(
        carry: tuple[Array, EventHistory],
        inp: tuple[Float[Array, ""], Float[Array, ""]],
    ) -> tuple[tuple[Array, EventHistory], None]:
        state, history = carry
        t, u = inp
        in_window = t < T_arr
        outcome = jnp.sum(u >= cumulative[state])  # 0 event, 1 + j switch to j
        is_event = in_window & (outcome == 0)
        switches = in_window & (outcome >= 1) & (outcome <= n_states)
        new_state = jnp.where(switches, outcome - 1, state)
        return (new_state, history.append(t, accepted=is_event)), None

    history0 = EventHistory.empty(max_events=max_events, dtype=dtype)
    (_, history), _ = jax.lax.scan(step, (state0, history0), (epochs, draws))
    times = jnp.where(history.mask, history.times, T_arr)
    n_epochs = jnp.sum(epochs < T_arr).astype(jnp.int32)
    return SampleResult(times, history.mask, n_epochs)


def _default_max_candidates(expected_epochs: Float[Array, ""]) -> int:
    """``R T + 6 √(R T) + 10`` epochs: six Poisson standard deviations of room."""
    try:
        mean = float(expected_epochs)
    except jax.errors.ConcretizationTypeError as err:
        raise ValueError(
            "mmpp_sample: max_candidates cannot be derived from traced "
            "parameters; pass it explicitly (it must comfortably exceed R T, "
            "R = max(rates − diag(G)))."
        ) from err
    return math.ceil(mean + 6.0 * math.sqrt(mean) + 10.0)
