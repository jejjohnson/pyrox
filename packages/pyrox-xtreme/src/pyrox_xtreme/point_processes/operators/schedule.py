"""Retention of a satellite's overpass schedule and cloud cover.

An emission event of duration ``d`` that starts at ``t`` is seen if an
overpass at ``tₖ`` falls inside it, ``t ≤ tₖ ≤ t + d``, and the sky is clear
then, which happens with probability ``1 − cₖ`` for the cloud fraction
``cₖ``. Treating the overpasses as independent,

    p_sched(t) = 1 − ∏ₖ (1 − 𝟙[t ≤ tₖ ≤ t + d] (1 − cₖ)) = 1 − ∏_{k : t ≤ tₖ ≤ t + d} cₖ.

The schedule composes with a probability of detection ``P_d(q)`` by product
(:class:`~pyrox_xtreme.point_processes.operators.AbstractRetention`), giving
the observed intensity ``λ_obs(t, q) = p_sched(t) P_d(q) λ(t) f(q)``. The
independence of overpasses is an assumption: clouds persist in time, which
would enter as a Markov cloud state.
"""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Float

from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes.operators.retention import AbstractRetention


class ScheduleRetention(AbstractRetention):
    """p_sched(t) = 1 − ∏ₖ (1 − 𝟙[t ≤ tₖ ≤ t + d] (1 − cₖ)).

    Attributes:
        overpass_times: tₖ, in days, ``(K,)``.
        cloud_fraction: cₖ at each overpass, in [0, 1], ``(K,)``.
        event_duration: d, in days.

    Examples:
        >>> import jax.numpy as jnp
        >>> times = 2.5 + 5.0 * jnp.arange(73)  # a 5-day revisit over a year
        >>> schedule = ScheduleRetention(times, jnp.full(73, 0.4), 0.25)
        >>> schedule(2.4)  # the overpass at 2.5 falls in [2.4, 2.65]
        Array(0.6, dtype=float32)
        >>> schedule(3.0)  # no overpass in [3.0, 3.25]
        Array(0., dtype=float32)
    """

    overpass_times: Float[Array, " K"]
    cloud_fraction: Float[Array, " K"]
    event_duration: Float[Array, ""]

    def __init__(
        self,
        overpass_times: ArrayLike,
        cloud_fraction: ArrayLike,
        event_duration: ArrayLike,
    ) -> None:
        self.overpass_times = jnp.asarray(overpass_times)
        self.cloud_fraction = jnp.asarray(cloud_fraction)
        self.event_duration = jnp.asarray(event_duration)

    def __check_init__(self) -> None:
        if self.overpass_times.ndim != 1:
            raise ValueError("overpass_times must be one-dimensional, shape (K,).")
        if self.cloud_fraction.shape != self.overpass_times.shape:
            raise ValueError(
                "cloud_fraction must have the shape of overpass_times, "
                f"{self.overpass_times.shape}; got {self.cloud_fraction.shape}."
            )

    def __call__(
        self,
        t: Float[Array, ...],
        history: EventHistory | None = None,
        proposed_mark: Float[Array, ...] | None = None,
    ) -> Float[Array, ...]:
        """Probability that an event starting at ``t`` is overflown in clear sky.

        Args:
            t: Event start times, any shape.
            history: Ignored; the schedule does not depend on past events.
            proposed_mark: Ignored; the schedule does not depend on the mark.

        Returns:
            ``p_sched(t)``, the shape of ``t``.
        """
        del history, proposed_mark
        t = jnp.asarray(t)[..., None]
        inside = (self.overpass_times >= t) & (
            self.overpass_times <= t + self.event_duration
        )
        # 1 − 𝟙 (1 − cₖ) is cₖ inside the event and 1 outside it.
        missed = jnp.where(inside, self.cloud_fraction, 1.0)
        return 1.0 - jnp.prod(missed, axis=-1)

    def breakpoints(self) -> Float[Array, " B"]:
        """Where ``p_sched`` jumps: ``tₖ − d`` (an overpass enters) and ``tₖ``.

        Returns:
            The ``2K`` jump times, unsorted.
        """
        return jnp.concatenate(
            [self.overpass_times - self.event_duration, self.overpass_times]
        )
