"""NumPyro ``Distribution`` wrapper for a separable marked TPP."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
import numpyro.distributions as dist
from jaxtyping import Array

from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes.distributions._base import _PointProcess
from pyrox_xtreme.point_processes.operators.marked import (
    MarkedTemporalPointProcess as _MarkedOp,
)


class MarkedTemporalPointProcess(_PointProcess):
    """NumPyro wrapper for a separable marked temporal point process.

    Samples and log-probs consume / return the triple
    ``(times, mask, marks)``.

    Args:
        ground: Ground-process operator.
        mark_distribution_fn: ``(t, history) -> Distribution`` callable.
        mark_dim: Dimensionality of each mark (``None`` for scalar).
        history_at_each_event: Whether marks see per-event histories.
        max_events: Static buffer size.
    """

    _marks = (True,)

    def __init__(
        self,
        ground: eqx.Module,
        mark_distribution_fn: Callable[[Array, EventHistory], dist.Distribution],
        mark_dim: int | None = None,
        history_at_each_event: bool = True,
        max_events: int = 1024,
        *,
        validate_args: bool | None = None,
    ) -> None:
        op = _MarkedOp(
            ground,
            mark_distribution_fn,
            mark_dim=mark_dim,
            history_at_each_event=history_at_each_event,
        )
        self.observation_window = jnp.asarray(op.observation_window)
        super().__init__(
            op,
            max_events,
            batch_shape=self.observation_window.shape,
            validate_args=validate_args,
        )
