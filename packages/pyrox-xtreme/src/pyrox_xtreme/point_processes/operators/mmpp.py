"""Equinox operator for an on–off Markov-modulated Poisson source.

A source whose emitting state Z(t) ∈ {off, on} is a two-state Markov chain,
switching on at rate α and off at rate β, and that emits events at rate λ_on
while on, is a Markov-modulated Poisson process (MMPP). With

    G = [[−α, α], [β, −β]],    Λ = diag(0, λ_on),

the emitting fraction is π_on = α / (α + β), the mean rate λ_on π_on, and the
probability of no event in the next τ days given the state probabilities
π(t) is π(t) exp(τ (G − Λ)) 1. An episodic source is far less persistent
than a Poisson source of the same mean rate, which is why persistency
built on a Poisson assumption overstates the chance of seeing it again.

Thinned detections of the source are themselves an MMPP when the retention
does not depend on the hidden state: with sizes independent of the state,
the detection times have event rates p̄(t) Λ, where
p̄(t) = p_sched(t) 𝔼_f[P_d(q)] is the retention averaged over the size
density. :meth:`MarkovModulatedPoisson.log_prob` and
:meth:`MarkovModulatedPoisson.filter_state` take that p̄ and are exact.
Wrapping the source in
:class:`~pyrox_xtreme.point_processes.operators.ThinningProcess` gives a
sampler of thinned (and, through a marked base, mark-dependent) detections;
fit and filter with the mark-averaged retention here.
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from pyrox_xtreme.point_processes._results import SampleResult
from pyrox_xtreme.point_processes.operators.retention import AbstractRetention
from pyrox_xtreme.point_processes.primitives.mmpp import (
    _default_max_candidates,
    mmpp_forward_filter,
    mmpp_no_event_log_prob,
    mmpp_sample,
)


class MarkovModulatedPoisson(eqx.Module):
    """Events at rate λ_on while a two-state Markov chain is on.

    States are ordered ``(off, on)``.

    Attributes:
        switch_on_rate: α, per day.
        switch_off_rate: β, per day.
        rate_on: λ_on, events per day while on.
        observation_window: T, in days.
        initial_state_probs: π(0) as ``(Pr(off), Pr(on))``; ``None`` starts
            the chain from its stationary distribution.
        n_integration_points: Uniform grid nodes of the forward filter.

    Examples:
        >>> source = MarkovModulatedPoisson(1 / 18, 1 / 2, 5.0, 365.0)
        >>> source.emitting_fraction()  # 2 days on in 20
        Array(0.1, dtype=float32)
        >>> pi = source.stationary_state_probs()
        >>> 1 - jnp.exp(source.log_prob_no_event(pi, 7.0))  # ≈ 0.355
    """

    switch_on_rate: Float[Array, ""]
    switch_off_rate: Float[Array, ""]
    rate_on: Float[Array, ""]
    observation_window: Float[Array, ""]
    initial_state_probs: Float[Array, " 2"] | None
    n_integration_points: int = eqx.field(static=True, default=100)

    def __init__(
        self,
        switch_on_rate: ArrayLike,
        switch_off_rate: ArrayLike,
        rate_on: ArrayLike,
        observation_window: ArrayLike,
        initial_state_probs: ArrayLike | None = None,
        n_integration_points: int = 100,
    ) -> None:
        self.switch_on_rate = jnp.asarray(switch_on_rate)
        self.switch_off_rate = jnp.asarray(switch_off_rate)
        self.rate_on = jnp.asarray(rate_on)
        self.observation_window = jnp.asarray(observation_window)
        self.initial_state_probs = (
            None if initial_state_probs is None else jnp.asarray(initial_state_probs)
        )
        self.n_integration_points = n_integration_points

    # ------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------

    def generator(self) -> Float[Array, "2 2"]:
        """G = [[−α, α], [β, −β]]."""
        a, b = self.switch_on_rate, self.switch_off_rate
        return jnp.stack([jnp.stack([-a, a]), jnp.stack([b, -b])])

    def rates(self) -> Float[Array, " 2"]:
        """The diagonal of Λ, ``(0, λ_on)``."""
        return jnp.stack([jnp.zeros_like(self.rate_on), self.rate_on])

    def emitting_fraction(self) -> Float[Array, ""]:
        """π_on = α / (α + β)."""
        return self.switch_on_rate / (self.switch_on_rate + self.switch_off_rate)

    def stationary_state_probs(self) -> Float[Array, " 2"]:
        """(β, α) / (α + β), the stationary distribution of the chain."""
        total = self.switch_on_rate + self.switch_off_rate
        return jnp.stack([self.switch_off_rate, self.switch_on_rate]) / total

    def mean_rate(self) -> Float[Array, ""]:
        """λ_on π_on, the long-run events per day."""
        return self.rate_on * self.emitting_fraction()

    def _expected_epochs(self) -> float | Array:
        """R T with R = max(α, λ_on + β), as a Python float when concrete.

        Inside ``jit`` the leaves of a closed-over operator are concrete
        while any ``jnp`` expression of them is traced, so the product is
        formed from the leaves in Python.
        """
        try:
            alpha = float(self.switch_on_rate)
            beta = float(self.switch_off_rate)
            rate_on = float(self.rate_on)
            window = float(self.observation_window)
        except jax.errors.ConcretizationTypeError:
            # Traced leaves: let the helper raise its ValueError.
            return self.switch_on_rate * self.observation_window
        return max(alpha, rate_on + beta) * window

    def _initial_state_probs(self) -> Float[Array, " 2"]:
        if self.initial_state_probs is None:
            return self.stationary_state_probs()
        return self.initial_state_probs

    # ------------------------------------------------------------
    # Persistency, likelihood and filtering
    # ------------------------------------------------------------

    def log_prob_no_event(
        self,
        state_probs: Float[Array, " 2"],
        horizon: Float[Array, ""] | float,
    ) -> Float[Array, ""]:
        """log Pr(N(t, t + τ] = 0) = log π exp(τ (G − Λ)) 1.

        Args:
            state_probs: π(t), for example from :meth:`filter_state`.
            horizon: τ, in days.

        Returns:
            The log-probability, finite over year-long horizons.
        """
        return mmpp_no_event_log_prob(
            self.generator(), self.rates(), state_probs, horizon
        )

    def _filter(
        self,
        event_times: Float[Array, " N"],
        mask: Bool[Array, " N"],
        retention: Callable[[Array], Array] | None,
    ) -> tuple[Float[Array, ""], Float[Array, " 2"]]:
        breakpoints = None
        if isinstance(retention, AbstractRetention):
            breakpoints = retention.breakpoints()
        return mmpp_forward_filter(
            self.generator(),
            self.rates(),
            self._initial_state_probs(),
            event_times,
            mask,
            self.observation_window,
            retention_fn=retention,
            breakpoints=breakpoints,
            n_points=self.n_integration_points,
        )

    def log_prob(
        self,
        event_times: Float[Array, " N"],
        mask: Bool[Array, " N"],
        retention: Callable[[Array], Array] | None = None,
    ) -> Float[Array, ""]:
        """Exact log-likelihood of (thinned) events on ``[0, T]``.

        Args:
            event_times: Padded, sorted event times.
            mask: Contiguous-prefix mask of real events.
            retention: ``t -> p̄(t)``, the retention averaged over the marks
                (``schedule * mean_detection``); ``None`` for every event
                observed. An :class:`AbstractRetention` has the jumps it reports
                through ``breakpoints()`` integrated exactly.

        Returns:
            Scalar log-likelihood.
        """
        log_prob, _ = self._filter(event_times, mask, retention)
        return log_prob

    def filter_state(
        self,
        event_times: Float[Array, " N"],
        mask: Bool[Array, " N"],
        retention: Callable[[Array], Array] | None = None,
    ) -> Float[Array, " 2"]:
        """π(T), the forward filter of the on–off chain given thinned detections.

        The detections are an MMPP with event rates p̄(t) Λ, so the filter
        uses the same observation model as the thinning. Filtering with the
        schedule alone, rather than p̄(t) = p_sched(t) 𝔼_f[P_d(q)], treats
        every clear overpass as perfectly sensitive and pulls π_on down.

        Args:
            event_times: Padded, sorted detection times.
            mask: Contiguous-prefix mask of real detections.
            retention: ``t -> p̄(t)``, as in :meth:`log_prob`.

        Returns:
            ``(Pr(off), Pr(on))`` at the end of the window.
        """
        _, state_probs = self._filter(event_times, mask, retention)
        return state_probs

    # ------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------

    def sample(
        self,
        key: PRNGKeyArray,
        max_events: int,
        max_candidates: int | None = None,
    ) -> SampleResult:
        """Draw events on ``[0, T]`` by uniformisation.

        Args:
            key: JAX PRNG key.
            max_events: Static size of the event buffer.
            max_candidates: Static number of uniformisation epochs, which
                arrive at rate ``R = max(α, λ_on + β)``. The default,
                ``R T + 6 √(R T) + 10``, needs concrete parameters (close over
                the operator under ``jit``); otherwise pass it.

        Returns:
            :class:`SampleResult` ``(times, mask, n_events)``, with
            ``n_events`` the number of uniformisation epochs inside the
            window; the number of events is ``mask.sum()``.

        Raises:
            ValueError: ``max_candidates`` is ``None`` and the parameters
                are traced.
            EquinoxRuntimeError: The epochs ran out before ``T``, so the
                window would be truncated; raise ``max_candidates``.
        """
        generator = self.generator()
        rates = self.rates()
        if max_candidates is None:
            max_candidates = _default_max_candidates(self._expected_epochs())
        result = mmpp_sample(
            key,
            generator,
            rates,
            self._initial_state_probs(),
            self.observation_window,
            max_events,
            max_candidates=max_candidates,
        )
        # Every epoch inside the window means the epochs ran out before T.
        times = eqx.error_if(
            result.times,
            result.n_events >= max_candidates,
            "MarkovModulatedPoisson.sample: the uniformisation epochs ran out "
            "before the end of the window; raise max_candidates.",
        )
        return SampleResult(times, result.mask, result.n_events)
