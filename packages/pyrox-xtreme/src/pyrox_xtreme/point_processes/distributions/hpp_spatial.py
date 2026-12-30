"""NumPyro ``Distribution`` wrapper for the homogeneous spatial PP."""

from __future__ import annotations

from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float, Int
from numpyro.distributions import constraints

from pyrox_xtreme.point_processes._domain import RectangularDomain
from pyrox_xtreme.point_processes.distributions._base import (
    _event_count,
    _SpatialPointProcess,
)
from pyrox_xtreme.point_processes.operators.hpp_spatial import (
    HomogeneousSpatialPP as _HppSpatialOp,
)
from pyrox_xtreme.point_processes.primitives.hpp_spatial import hpp_spatial_log_prob


class HomogeneousSpatialPP(_SpatialPointProcess):
    """NumPyro wrapper for a homogeneous spatial Poisson process.

    Args:
        rate: Intensity ``λ > 0``.
        domain: Rectangular domain.
        max_events: Static buffer size for ``sample``.
        validate_args: Forwarded to ``numpyro.distributions.Distribution``.

    `log_prob` takes ``(locations, mask)`` or ``(locations, n_events)``.
    """

    arg_constraints = {"rate": constraints.positive}
    _counts = True

    def __init__(
        self,
        rate: ArrayLike,
        domain: RectangularDomain,
        max_events: int = 512,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.rate = self._scalar("rate", rate)
        self.domain = domain
        op = _HppSpatialOp(self.rate, self.domain)
        super().__init__(op, max_events, validate_args=validate_args)

    def _log_prob(
        self,
        locations: Float[Array, ...],
        counts_or_mask: Bool[Array, ...] | Int[Array, ...],
    ) -> Float[Array, ...]:
        return hpp_spatial_log_prob(
            _event_count(counts_or_mask), self.rate, self.domain.volume()
        )
