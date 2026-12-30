"""NumPyro ``Distribution`` wrapper for the marked spatial PP."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import numpyro.distributions as dist
from jaxtyping import Array

from pyrox_xtreme.point_processes.distributions._base import _SpatialPointProcess
from pyrox_xtreme.point_processes.operators.marked_spatial import (
    MarkedSpatialPP as _MarkedSpatialOp,
)


class MarkedSpatialPP(_SpatialPointProcess):
    """NumPyro wrapper for a separable marked spatial Poisson process.

    Args:
        ground: Spatial PP operator (``HomogeneousSpatialPP`` or
            ``InhomogeneousSpatialPP``) — *the operator-layer object*,
            not its distribution wrapper. The buffer size lives on the
            wrapper, not the operator, so we accept it explicitly.
        mark_distribution_fn: Callable ``s -> Distribution`` for marks.
        max_events: Static buffer size for ``sample`` — forwarded to
            the ground operator's sampler. Choose comfortably above
            the expected count.
        mark_dim: Static mark dimensionality (``None`` for scalar).
        validate_args: Forwarded to ``numpyro.distributions.Distribution``.
    """

    _marks = (True,)

    def __init__(
        self,
        ground: eqx.Module,
        mark_distribution_fn: Callable[[Array], dist.Distribution],
        max_events: int = 1024,
        mark_dim: int | None = None,
        *,
        validate_args: bool | None = None,
    ) -> None:
        op = _MarkedSpatialOp(
            ground=ground,
            mark_distribution_fn=mark_distribution_fn,
            mark_dim=mark_dim,
        )
        super().__init__(op, max_events, validate_args=validate_args)

    @property
    def mark_dim(self) -> int | None:
        return self._op.mark_dim
