"""NumPyro ``Distribution`` wrapper for a renewal temporal point process."""

from __future__ import annotations

import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike
from numpyro.distributions import constraints

from pyrox_xtreme.point_processes.distributions._base import _PointProcess
from pyrox_xtreme.point_processes.operators.renewal import RenewalProcess as _RenewalOp


class RenewalProcess(_PointProcess):
    """NumPyro wrapper for a renewal temporal point process.

    Args:
        inter_event_dist: NumPyro Distribution for inter-event times.
        observation_window: Window length ``T > 0``.
        max_events: Static buffer size for ``sample``.
        validate_args: Forwarded to the ``Distribution`` base.
    """

    arg_constraints = {"observation_window": constraints.positive}

    def __init__(
        self,
        inter_event_dist: dist.Distribution,
        observation_window: ArrayLike,
        max_events: int = 1024,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.observation_window = jnp.asarray(observation_window)
        op = _RenewalOp(inter_event_dist, self.observation_window)
        # A batched inter-event distribution (e.g. vmapped-over rates)
        # adds batch dims to the per-sequence log-likelihood; the
        # window length can also be batched independently. Broadcast
        # both into the NumPyro batch_shape so plated models don't see
        # a phantom "scalar" shape that disagrees with the actual
        # output shape of ``log_prob``.
        batch_shape = jnp.broadcast_shapes(
            self.observation_window.shape, inter_event_dist.batch_shape
        )
        super().__init__(
            op, max_events, batch_shape=batch_shape, validate_args=validate_args
        )
