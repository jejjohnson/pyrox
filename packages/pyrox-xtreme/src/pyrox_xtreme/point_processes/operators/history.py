"""Equinox operator for a point process whose intensity an encoder reads.

The maths is in
:mod:`~pyrox_xtreme.point_processes.primitives.history`: a state is updated at
each event, and the intensity between two events is a function of the state and
of the time since the last event.

``update`` and ``state_intensity`` usually share the weights of one encoder. To fit
them, differentiate with respect to the encoder and build the operator inside the
loss: two callables stored here hold a copy of the weights each, and a plain
closure hides them from ``eqx.filter_grad``.

The diagnostics of the mixin (``residuals``, ``goodness_of_fit``,
``compensator_curve``) and :meth:`HistoryIntensityProcess.sample` know the event
times only. With marks, take the residuals as the differences of
``cumulative_intensity(event_times, event_times, mask, marks)``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float, PRNGKeyArray, PyTree

from pyrox_xtreme.point_processes._results import SampleResult
from pyrox_xtreme.point_processes.operators._base import GoodnessOfFitMixin
from pyrox_xtreme.point_processes.primitives.history import (
    history_cumulative_intensity,
    history_intensity,
    history_intensity_log_prob,
    history_intensity_sample,
)


class HistoryIntensityProcess(GoodnessOfFitMixin, eqx.Module):
    """A point process on ``[0, T]`` with an intensity read from its history.

    Attributes:
        init_state: State before the first event, a PyTree of arrays.
        update: ``(state, gap, mark) -> state`` at each event. ``gap`` is the
            time since the event before it, or since 0; ``mark`` is ``None``
            for events without marks.
        state_intensity: ``(state, elapsed) -> λ``, positive, at the ``(K,)``
            times ``elapsed`` since the last event.
        observation_window: Window length ``T``.
        lambda_max: ``state -> λ̄``, a bound of the intensity until the next
            event. Only :meth:`sample` needs it.
        state_integral: Optional closed form ``(state, elapsed) -> ∫₀^elapsed λ``.
            Without it each gap is integrated on ``nodes_per_interval``
            Gauss–Legendre nodes, which miss an intensity that falls much faster
            than the gaps last.
        nodes_per_interval: Quadrature nodes for each gap between two events.

    Examples:
        A rate that a small recurrent cell reads from the gaps, and the gradient
        in its weights:

        >>> import equinox as eqx
        >>> import jax
        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.point_processes.operators import (
        ...     HistoryIntensityProcess,
        ... )
        >>> cell_key, out_key = jax.random.split(jax.random.key(0))
        >>> weights = (
        ...     eqx.nn.GRUCell(1, 4, key=cell_key),
        ...     eqx.nn.Linear(4, 1, key=out_key),
        ... )
        >>> def build(weights):
        ...     cell, out = weights
        ...     return HistoryIntensityProcess(
        ...         init_state=jnp.zeros(4),
        ...         update=lambda s, gap, mark: cell(jnp.log1p(gap)[None], s),
        ...         state_intensity=lambda s, tau: jnp.exp(out(s)) * jnp.ones_like(tau),
        ...         observation_window=10.0,
        ...     )
        >>> times, mask = jnp.array([1.0, 4.0, 5.0]), jnp.ones(3, bool)
        >>> grad = eqx.filter_grad(lambda w: build(w).log_prob(times, mask))(weights)
        >>> grad[1].weight.shape
        (1, 4)
        >>> process = build(weights)
        >>> process.intensity(jnp.linspace(0, 10, 5), times, mask).shape
        (5,)
    """

    init_state: PyTree = eqx.field(converter=lambda s: jax.tree.map(jnp.asarray, s))
    update: Callable[[Any, Array, Any], Any]
    state_intensity: Callable[[Any, Array], Array]
    observation_window: ArrayLike = eqx.field(converter=jnp.asarray)
    lambda_max: Callable[[Any], Array] | None = None
    state_integral: Callable[[Any, Array], Array] | None = None
    nodes_per_interval: int = eqx.field(static=True, default=16)

    def log_prob(
        self,
        event_times: Float[Array, " N"],
        mask: Bool[Array, " N"],
        marks: Array | None = None,
    ) -> Float[Array, ""]:
        """Log-likelihood of the event times, given their marks if there are any."""
        return history_intensity_log_prob(
            event_times,
            mask,
            self.observation_window,
            self.init_state,
            self.update,
            self.state_intensity,
            marks=marks,
            integral=self.state_integral,
            nodes_per_interval=self.nodes_per_interval,
        )

    def intensity(
        self,
        t: Float[Array, ...],
        event_times: Float[Array, " N"],
        mask: Bool[Array, " N"],
        marks: Array | None = None,
    ) -> Float[Array, ...]:
        """λ(t | events strictly before t), shaped like ``t``."""
        return history_intensity(
            t,
            event_times,
            mask,
            self.init_state,
            self.update,
            self.state_intensity,
            marks=marks,
        )

    def cumulative_intensity(
        self,
        t: Float[Array, ...],
        event_times: Float[Array, " N"],
        mask: Bool[Array, " N"],
        marks: Array | None = None,
    ) -> Float[Array, ...]:
        """Compensator Λ(t), shaped like ``t``."""
        return history_cumulative_intensity(
            t,
            event_times,
            mask,
            self.init_state,
            self.update,
            self.state_intensity,
            marks=marks,
            integral=self.state_integral,
            nodes_per_interval=self.nodes_per_interval,
        )

    def _compensator_fn(
        self, event_times: Float[Array, " N"], mask: Bool[Array, " N"]
    ) -> Callable[[Array], Array]:
        return lambda t: self.cumulative_intensity(t, event_times, mask)

    def sample(
        self,
        key: PRNGKeyArray,
        max_events: int,
        max_candidates: int | None = None,
    ) -> SampleResult:
        """Draw one sequence without marks by Ogata thinning.

        Raises:
            ValueError: If the operator has no ``lambda_max``.
        """
        if self.lambda_max is None:
            raise ValueError(
                "HistoryIntensityProcess.sample needs `lambda_max`, a function of the "
                "state that bounds the intensity until the next event."
            )
        return history_intensity_sample(
            key,
            self.observation_window,
            self.init_state,
            self.update,
            self.state_intensity,
            self.lambda_max,
            max_events,
            max_candidates,
        )
