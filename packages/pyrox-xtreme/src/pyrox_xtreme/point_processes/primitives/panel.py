"""Forward filter of a continuous-time Markov chain observed as a panel.

A panel observes the hidden state Z(t) of a chain with generator ``G`` only at
times ``t₁ ≤ … ≤ tₙ``, through observation terms
``e_{k,i} = p(observation k | Z(t_k) = i)`` that the caller supplies (a
detection model, a misclassification matrix, a rate likelihood). With the
initial distribution ``φ₀`` taken at the first observed time, the forward
recursion is

    φ̃_k = φ_{k−1} exp(G Δt_k) diag(e_k),    c_k = φ̃_k 1,    φ_k = φ̃_k / c_k,

with ``Δt_k = t_k − t_{k−1}`` (``Δt₁ = 0``), and the log-likelihood is
``Σ_k log c_k`` [Kalbfleisch and Lawless, 1985; Jackson, 2011]. It differs
from the event scheme of
:func:`~pyrox_xtreme.point_processes.primitives.mmpp_forward_filter`, which
treats detections as point events in continuous time: here each observation is
a snapshot of the state, so two snapshots inside one sojourn see the same
state.

References:
    Kalbfleisch, J. D. and Lawless, J. F. (1985). The analysis of panel data
    under a Markov assumption. JASA 80(392), 863–871.
    doi:10.1080/01621459.1985.10478195.
    Jackson, C. H. (2011). Multi-state models for panel data: the msm package
    for R. J. Stat. Softw. 38(8). doi:10.18637/jss.v038.i08.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
from jaxtyping import Array, Bool, Float


def panel_forward_filter(
    generator: Float[Array, "M M"],
    initial: Float[Array, " M"],
    times: Float[Array, " N"],
    obs_probs: Float[Array, "N M"],
    mask: Bool[Array, " N"],
    *,
    transition_fn: Callable[[Float[Array, ""]], Float[Array, "M M"]] | None = None,
) -> tuple[Float[Array, ""], Float[Array, "N M"]]:
    """Log-likelihood and filtered states of a panel-observed Markov chain.

    Runs ``φ_k ∝ φ_{k−1} exp(G Δt_k) diag(e_k)`` over the observations and sums
    the log normalisers ``log c_k``. The state is renormalised at every step,
    so long records stay finite, and the scan is differentiable in ``G``,
    ``initial`` and ``obs_probs``.

    ``initial`` is the distribution of the state at the first unmasked time,
    before its observation (``Δt₁ = 0``). Masked steps (padding, at either end
    or in between) are skipped: they keep the state, contribute
    ``log c_k = 0``, and the next unmasked step propagates from the last
    unmasked time, so the time stored in a masked slot is never read. An
    invalid overpass that should still advance the clock is an unmasked step
    with ``e_k = 1``. Two observations at the same time have ``Δt = 0`` and
    ``exp(0) = I``.

    Args:
        generator: Generator ``G`` of the chain, ``(M, M)``: non-negative
            off-diagonal rates, rows summing to zero; per unit of ``times``.
        initial: ``φ₀``, the state distribution at the first unmasked time,
            ``(M,)``.
        times: Sorted observation times, ``(N,)``.
        obs_probs: ``e_{k,i} = p(observation k | Z(t_k) = i)``, ``(N, M)``.
        mask: ``True`` for real observations, ``(N,)``.
        transition_fn: ``Δt -> exp(G Δt)`` in closed form, for a chain that
            has one (as :meth:`OnOffRateSource.transition_matrix
            <pyrox_xtreme.point_processes.operators.OnOffRateSource.transition_matrix>`
            does); ``None`` uses ``jax.scipy.linalg.expm``. A closed form is
            both more accurate in float32 and far cheaper to differentiate,
            which matters inside NUTS.

    Returns:
        ``(log_prob, states)``: the scalar log-likelihood ``Σ_k log c_k`` and
        the filtered state probabilities ``φ_k = Pr(Z(t_k) = · | e_{1:k})``,
        ``(N, M)``; a masked row repeats the last filtered state (``φ₀``
        before the first unmasked step). An impossible record gives
        ``-inf`` and keeps the state finite.

    Examples:
        >>> import jax.numpy as jnp
        >>> G = jnp.array([[-1 / 18, 1 / 18], [1 / 2, -1 / 2]])
        >>> pi = jnp.array([0.9, 0.1])
        >>> times = jnp.array([0.0, 2.5, 5.0])
        >>> e = jnp.array([[1.0, 0.1], [0.0, 0.9], [1.0, 1.0]])  # miss, hit, cloudy
        >>> log_prob, states = panel_forward_filter(
        ...     G, pi, times, e, jnp.ones(3, dtype=bool)
        ... )
    """
    generator = jnp.asarray(generator)
    dtype = generator.dtype
    initial = jnp.asarray(initial, dtype=dtype)
    times = jnp.asarray(times, dtype=dtype)
    mask = jnp.asarray(mask, dtype=jnp.bool_)
    obs_probs = jnp.where(mask[:, None], jnp.asarray(obs_probs, dtype=dtype), 1.0)
    if times.shape[0] == 0:  # an empty record: nothing observed
        return jnp.zeros((), dtype=dtype), jnp.zeros((0, *initial.shape), dtype=dtype)

    # The time of the last unmasked step before each step; the first unmasked
    # step has none, so its gap is zero, and a masked step's gap is unused.
    index = jnp.arange(times.shape[0])
    last_real = jax.lax.cummax(jnp.where(mask, index, -1))
    previous = jnp.concatenate([jnp.array([-1]), last_real[:-1]])
    has_previous = previous >= 0
    previous_times = times[jnp.maximum(previous, 0)]
    gaps = jnp.where(mask & has_previous, times - previous_times, 0.0)
    if transition_fn is None:
        propagators = jax.vmap(expm)(gaps[:, None, None] * generator[None])
        # Scaling and squaring loses the unit row sums of exp(G Δt) in
        # float32 over long gaps (about 1e-5 at Δt = 1000 / b); restoring them
        # keeps an all-invalid record at log-likelihood 0 and long gaps at π.
        propagators = propagators / jnp.sum(propagators, axis=-1, keepdims=True)
    else:
        propagators = jax.vmap(transition_fn)(gaps).astype(dtype)

    def step(
        carry: tuple[Float[Array, " M"], Float[Array, ""]],
        inp: tuple[Float[Array, "M M"], Float[Array, " M"], Bool[Array, ""]],
    ) -> tuple[tuple[Float[Array, " M"], Float[Array, ""]], Float[Array, " M"]]:
        state, log_total = carry
        propagator, obs, real = inp
        unnormalised = (state @ propagator) * obs
        norm = jnp.sum(unnormalised)
        # A zero norm means the record is impossible (log-likelihood −inf);
        # keep the state finite so later steps do not produce NaN.
        safe_norm = jnp.where(norm > 0, norm, 1.0)
        state = jnp.where(real, unnormalised / safe_norm, state)
        log_total = log_total + jnp.where(real, jnp.log(norm), 0.0)
        return (state, log_total), state

    log_zero = jnp.zeros((), dtype=dtype)
    (_, log_prob), states = jax.lax.scan(
        step, (initial, log_zero), (propagators, obs_probs, mask)
    )
    return log_prob, states
