"""Equinox operator for an on–off source with held rate levels, seen at overpasses.

A single source switches on at rate a (per day) into rate level s with
probability w_s, holds that level for the whole episode, and switches off at
rate b. Its state Z(t) ∈ {0, 1, …, S} (0 off, s ≥ 1 on at Q_s kg/h) is a
continuous-time Markov chain with generator

    G_{0,s} = a w_s,    G_{s,0} = b,    G_{i,i} = −Σ_{j≠i} G_{i,j},

all other entries zero. The duty cycle is π_on = a / (a + b), the stationary
distribution π = (b, a w₁, …, a w_S) / (a + b). The on/off indicator is itself
a two-state chain with rate λ = a + b, and a level is kept only while its
episode lasts, so exp(G τ) has the closed form (with ε = e^{−λτ},
h = e^{−bτ})

    P_{0,0} = π_off + π_on ε,
    P_{0,s} = w_s π_on (1 − ε),
    P_{s,0} = π_off (1 − ε),
    P_{s,s'} = w_{s'} (1 − h − π_off (1 − ε)) + δ_{ss'} h,

which the filter uses in place of a matrix exponential: it is exact in
float32 and its gradient is cheap inside NUTS.

A satellite record is a panel: at each overpass the caller's sensor model
gives the observation vector e_k with e_{k,i} = p(observation k | Z(t_k) = i)
(an invalid overpass has e_k = 1), and
:func:`~pyrox_xtreme.point_processes.primitives.panel_forward_filter` runs the
exact forward filter. Because the level is in the hidden state, two overpasses
inside one episode see the same rate, which the event scheme of
:class:`~pyrox_xtreme.point_processes.operators.MarkovModulatedPoisson` cannot
express. With S = 1 the chain is that operator's on–off chain with α = a and
β = b.

When the gaps between overpasses are much longer than an episode (1/b), a
record identifies π_on and the level distribution but not a and b separately.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import random
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_xtreme.point_processes.primitives.panel import panel_forward_filter


class OnOffRateSource(eqx.Module):
    """A single on–off source with S held rate levels, as a CT-HMM.

    States are ordered ``(off, level 1, …, level S)``; times are in days.

    Attributes:
        switch_on_rate: a, the rate of switching on, per day.
        switch_off_rate: b, the rate of switching off from any level, per day.
        level_probs: w, the probability of each level at switch-on, ``(S,)``;
            sums to one.
        levels_kg_h: Q, the emission rate of each level in kg/h, ``(S,)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> source = OnOffRateSource(
        ...     switch_on_rate=1 / 18,
        ...     switch_off_rate=1 / 2,
        ...     level_probs=jnp.array([0.5, 0.3, 0.2]),
        ...     levels_kg_h=jnp.array([500.0, 1500.0, 4000.0]),
        ... )
        >>> source.emitting_fraction()  # 2 days on in 20
        Array(0.1, dtype=float32)
        >>> times = jnp.arange(6) * 2.5
        >>> e = jnp.ones((6, 4))  # every overpass cloudy
        >>> mask = jnp.ones(6, dtype=bool)
        >>> source.log_prob(times, e, mask)  # ≈ 0: nothing seen
        >>> states = source.filter(times, e, mask)
        >>> source.prob_on_after(states[-1], jnp.array([7.0]))  # ≈ [0.1]
    """

    switch_on_rate: Float[Array, ""]
    switch_off_rate: Float[Array, ""]
    level_probs: Float[Array, " S"]
    levels_kg_h: Float[Array, " S"]

    def __init__(
        self,
        switch_on_rate: ArrayLike,
        switch_off_rate: ArrayLike,
        level_probs: ArrayLike,
        levels_kg_h: ArrayLike,
    ) -> None:
        on, off, probs, levels = (
            jnp.asarray(x)
            for x in (switch_on_rate, switch_off_rate, level_probs, levels_kg_h)
        )
        # A floating working dtype even for integer inputs (a lag or a
        # probability truncated to an integer is wrong); float32 stays float32.
        dtype = jnp.result_type(on, off, probs, levels, 1.0)
        self.switch_on_rate = on.astype(dtype)
        self.switch_off_rate = off.astype(dtype)
        self.level_probs = probs.astype(dtype)
        self.levels_kg_h = levels.astype(dtype)

    def __check_init__(self) -> None:
        if self.level_probs.ndim != 1 or self.level_probs.shape != (
            self.levels_kg_h.shape
        ):
            raise ValueError(
                "OnOffRateSource: level_probs and levels_kg_h must be vectors "
                f"of one length S; got shapes {self.level_probs.shape} and "
                f"{self.levels_kg_h.shape}."
            )

    # ------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------

    def generator(self) -> Float[Array, "S+1 S+1"]:
        """G, with G_{0,s} = a w_s, G_{s,0} = b and rows summing to zero."""
        a, b = self.switch_on_rate, self.switch_off_rate
        w = self.level_probs
        dtype = jnp.result_type(a, b, w)
        n_levels = w.shape[0]
        off_row = jnp.concatenate([-a[None], a * w]).astype(dtype)
        on_rows = jnp.concatenate(
            [
                jnp.full((n_levels, 1), b, dtype=dtype),
                -b * jnp.eye(n_levels, dtype=dtype),
            ],
            axis=1,
        )
        return jnp.concatenate([off_row[None], on_rows], axis=0)

    def emitting_fraction(self) -> Float[Array, ""]:
        """π_on = a / (a + b), the long-run fraction of time on."""
        return self.switch_on_rate / (self.switch_on_rate + self.switch_off_rate)

    def stationary_state_probs(self) -> Float[Array, " S+1"]:
        """π = (b, a w₁, …, a w_S) / (a + b), the stationary distribution."""
        a, b = self.switch_on_rate, self.switch_off_rate
        weights = jnp.concatenate([b[None], a * self.level_probs])
        return weights / (a + b)

    def transition_matrix(
        self, lag_days: Float[Array, ""] | float
    ) -> Float[Array, "S+1 S+1"]:
        """exp(G τ) in closed form: the state distribution after τ days, by row.

        Args:
            lag_days: τ ≥ 0, in days.

        Returns:
            The row-stochastic matrix ``P[i, j] = Pr(Z(t + τ) = j | Z(t) = i)``.
        """
        a, b, w = self.switch_on_rate, self.switch_off_rate, self.level_probs
        dtype = jnp.result_type(a, b, w)
        lag = jnp.asarray(lag_days, dtype=dtype)
        total = a + b
        p_on, p_off = a / total, b / total
        reached = -jnp.expm1(-total * lag)  # 1 − ε
        kept = jnp.exp(-b * lag)  # h, the episode at τ = 0 still running
        # 1 − h − π_off (1 − ε) = Pr(on at τ in a later episode | on at 0) ≥ 0;
        # the clip removes rounding below zero at small τ.
        renewed = jnp.maximum(-jnp.expm1(-b * lag) - p_off * reached, 0.0)
        n_levels = w.shape[0]
        off_row = jnp.concatenate([(1.0 - p_on * reached)[None], w * p_on * reached])
        on_rows = jnp.concatenate(
            [
                jnp.broadcast_to(p_off * reached, (n_levels, 1)),
                w[None] * renewed + kept * jnp.eye(n_levels, dtype=dtype),
            ],
            axis=1,
        )
        return jnp.concatenate([off_row[None], on_rows], axis=0).astype(dtype)

    def mean_rate_kg_h(self) -> Float[Array, ""]:
        """Σ_s w_s Q_s, the mean emission rate while on, in kg/h.

        The long-run (time-averaged) rate is
        ``emitting_fraction() * mean_rate_kg_h()``.
        """
        return jnp.sum(self.level_probs * self.levels_kg_h)

    def _initial(self, initial: ArrayLike | None) -> Float[Array, " S+1"]:
        if initial is None:
            return self.stationary_state_probs()
        return jnp.asarray(initial)

    # ------------------------------------------------------------
    # Likelihood, filtering and forecasting
    # ------------------------------------------------------------

    def log_prob(
        self,
        times: Float[Array, " N"],
        obs_probs: Float[Array, "N S+1"],
        mask: Bool[Array, " N"],
        *,
        initial: Float[Array, " S+1"] | None = None,
    ) -> Float[Array, ""]:
        """Exact log-likelihood Σ_k log c_k of a panel record.

        Args:
            times: Sorted overpass times in days, ``(N,)``.
            obs_probs: e_{k,i} = p(observation k | Z(t_k) = i), ``(N, S+1)``;
                an invalid (cloudy) overpass has a row of ones.
            mask: ``True`` for real overpasses; ``False`` pads a ragged record
                to a fixed N (padded steps contribute zero).
            initial: The state distribution at the first overpass; ``None``
                uses the stationary distribution π.

        Returns:
            Scalar log-likelihood, differentiable in every parameter.
        """
        log_prob, _ = panel_forward_filter(
            self.generator(),
            self._initial(initial),
            times,
            obs_probs,
            mask,
            transition_fn=self.transition_matrix,
        )
        return log_prob

    def filter(
        self,
        times: Float[Array, " N"],
        obs_probs: Float[Array, "N S+1"],
        mask: Bool[Array, " N"],
        *,
        initial: Float[Array, " S+1"] | None = None,
    ) -> Float[Array, "N S+1"]:
        """Filtered state probabilities φ_k = Pr(Z(t_k) = · | e_{1:k}).

        Args:
            times: Sorted overpass times in days, ``(N,)``.
            obs_probs: Observation vectors, as in :meth:`log_prob`.
            mask: ``True`` for real overpasses, as in :meth:`log_prob`.
            initial: As in :meth:`log_prob`.

        Returns:
            ``(N, S+1)``; a padded row repeats the last filtered state, so the
            last row is the state at the last real overpass.
        """
        _, states = panel_forward_filter(
            self.generator(),
            self._initial(initial),
            times,
            obs_probs,
            mask,
            transition_fn=self.transition_matrix,
        )
        return states

    def prob_on_after(
        self,
        state: Float[Array, " S+1"],
        lag_days: Float[Array, " L"],
    ) -> Float[Array, " L"]:
        """P(Z(t + τ) ≠ 0 | data) = 1 − [φ exp(G τ)]₀ for each lag τ.

        It equals 1 − φ₀ at τ = 0 and tends to π_on on the time scale of an
        episode, 1/b.

        Args:
            state: φ, the filtered state at time t, for example
                ``filter(...)[-1]``.
            lag_days: Lags τ ≥ 0 in days, ``(L,)``.

        Returns:
            The probability that the source is on after each lag, ``(L,)``.
        """
        dtype = self.generator().dtype
        state = jnp.asarray(state, dtype=dtype)
        lags = jnp.asarray(lag_days, dtype=dtype)

        def off_after(lag: Float[Array, ""]) -> Float[Array, ""]:
            return state @ self.transition_matrix(lag)[:, 0]

        return 1.0 - jax.vmap(off_after)(lags)

    # ------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------

    def simulate(
        self,
        key: PRNGKeyArray,
        times: Float[Array, " N"],
        *,
        initial: Float[Array, " S+1"] | None = None,
    ) -> Int[Array, " N"]:
        """Draw the hidden states Z(t_k) at sorted times.

        Z(t₁) is drawn from ``initial`` (π by default), then each step from the
        row of :meth:`transition_matrix` at Δt_k of the previous state: exact
        for any spacing.

        Args:
            key: JAX PRNG key.
            times: Sorted times in days, ``(N,)``.
            initial: The state distribution at ``times[0]``; ``None`` uses π.

        Returns:
            States in ``{0, …, S}`` (0 off, s ≥ 1 on at ``levels_kg_h[s-1]``),
            ``(N,)``.
        """
        times = jnp.asarray(times, dtype=self.generator().dtype)
        gaps = jnp.diff(times, prepend=times[:1])
        propagators = jax.vmap(self.transition_matrix)(gaps)
        keys = random.split(key, times.shape[0])
        probs0 = self._initial(initial)
        state0 = random.categorical(keys[0], jnp.log(probs0))

        def step(
            state: Int[Array, ""],
            inp: tuple[PRNGKeyArray, Float[Array, "M M"]],
        ) -> tuple[Int[Array, ""], Int[Array, ""]]:
            step_key, propagator = inp
            row = jnp.clip(propagator[state], 0.0, None)
            new_state = random.categorical(step_key, jnp.log(row))
            return new_state, new_state

        _, rest = jax.lax.scan(step, state0, (keys[1:], propagators[1:]))
        return jnp.concatenate([state0[None], rest])
