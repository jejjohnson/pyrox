"""NumPyro ``Distribution`` wrapper for the marked spatiotemporal PP."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import numpyro.distributions as dist
from jaxtyping import Array

from pyrox_xtreme.point_processes.distributions._base import _SpatioTemporalPointProcess
from pyrox_xtreme.point_processes.operators.marked_spatiotemporal import (
    MarkedSpatioTemporalPP as _MarkedStOp,
)


class MarkedSpatioTemporalPP(_SpatioTemporalPointProcess):
    """NumPyro wrapper for a separable marked spatiotemporal Poisson process.

    Args:
        ground: Spatiotemporal PP operator
            (``HomogeneousSpatioTemporalPP``,
            ``InhomogeneousSpatioTemporalPP``, or
            ``SpatioTemporalHawkes``).
        mark_distribution_fn: Callable ``(s, t) -> Distribution``.
        max_events: Static buffer size for ``sample``.
        mark_dim: Static mark dimensionality (``None`` for scalar).
        validate_args: Forwarded to ``numpyro``.
    """

    _marks = (True,)

    def __init__(
        self,
        ground: eqx.Module,
        mark_distribution_fn: Callable[[Array, Array], dist.Distribution],
        max_events: int = 1024,
        mark_dim: int | None = None,
        *,
        validate_args: bool | None = None,
    ) -> None:
        op = _MarkedStOp(
            ground=ground,
            mark_distribution_fn=mark_distribution_fn,
            mark_dim=mark_dim,
        )
        super().__init__(op, max_events, validate_args=validate_args)

    @property
    def mark_dim(self) -> int | None:
        return self._op.mark_dim
