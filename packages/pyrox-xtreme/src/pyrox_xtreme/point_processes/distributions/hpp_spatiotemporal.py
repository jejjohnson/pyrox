"""NumPyro ``Distribution`` wrapper for the homogeneous spatiotemporal PP."""

from __future__ import annotations

from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float, Int
from numpyro.distributions import constraints

from pyrox_xtreme.point_processes._domain import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.distributions._base import (
    _event_count,
    _SpatioTemporalPointProcess,
)
from pyrox_xtreme.point_processes.operators.hpp_spatiotemporal import (
    HomogeneousSpatioTemporalPP as _HppStOp,
)
from pyrox_xtreme.point_processes.primitives.hpp_spatiotemporal import (
    hpp_spatiotemporal_log_prob,
)


class HomogeneousSpatioTemporalPP(_SpatioTemporalPointProcess):
    """NumPyro wrapper for a homogeneous spatiotemporal Poisson process.

    Args:
        rate: Intensity ``λ > 0`` (scalar — vmap at the operator layer
            for batched rates).
        spatial: Spatial domain.
        temporal: Temporal interval.
        max_events: Static buffer size for ``sample``.
        validate_args: Forwarded to ``numpyro``.

    `log_prob` takes ``(locations, times, mask)`` or ``(locations, times, n_events)``.
    """

    arg_constraints = {"rate": constraints.positive}
    _counts = True

    def __init__(
        self,
        rate: ArrayLike,
        spatial: RectangularDomain,
        temporal: TemporalDomain,
        max_events: int = 512,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.rate = self._scalar("rate", rate)
        self.spatial = spatial
        self.temporal = temporal
        op = _HppStOp(self.rate, self.spatial, self.temporal)
        super().__init__(op, max_events, validate_args=validate_args)

    def _log_prob(
        self,
        locations: Float[Array, ...],
        times: Float[Array, ...],
        counts_or_mask: Bool[Array, ...] | Int[Array, ...],
    ) -> Float[Array, ...]:
        return hpp_spatiotemporal_log_prob(
            _event_count(counts_or_mask),
            self.rate,
            self.spatial.volume(),
            self.temporal.duration,
        )
