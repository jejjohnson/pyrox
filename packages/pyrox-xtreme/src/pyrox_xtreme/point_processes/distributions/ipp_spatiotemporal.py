"""NumPyro ``Distribution`` wrapper for the inhomogeneous spatiotemporal PP."""

from __future__ import annotations

from collections.abc import Callable

from jax.typing import ArrayLike
from jaxtyping import Array

from pyrox_xtreme.point_processes._domain import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes._integration_spatiotemporal import (
    SpatiotemporalMethod,
)
from pyrox_xtreme.point_processes.distributions._base import _SpatioTemporalPointProcess
from pyrox_xtreme.point_processes.operators.ipp_spatiotemporal import (
    InhomogeneousSpatioTemporalPP as _IppStOp,
)


class InhomogeneousSpatioTemporalPP(_SpatioTemporalPointProcess):
    """NumPyro wrapper for an inhomogeneous spatiotemporal Poisson process.

    Args:
        log_intensity_fn: Callable ``(s, t) → log λ(s, t)``.
        spatial: Spatial domain.
        temporal: Temporal interval.
        integrated_intensity: Optional pinned :math:`\\Lambda`.
        lambda_max: Optional thinning bound (must be a *true* upper
            bound; the operator raises if neither this nor a
            ``log_intensity_fn.max_intensity()`` is available).
        max_candidates: Static thinning buffer.
        n_integration_points: Quadrature node count.
        integration_method: ``"qmc"`` (default) or ``"trapezoid"``.
        validate_args: Forwarded to ``numpyro``.
    """

    def __init__(
        self,
        log_intensity_fn: Callable[[Array, Array], Array],
        spatial: RectangularDomain,
        temporal: TemporalDomain,
        integrated_intensity: ArrayLike | None = None,
        lambda_max: ArrayLike | None = None,
        max_candidates: int = 1024,
        n_integration_points: int = 4096,
        integration_method: SpatiotemporalMethod = "qmc",
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.spatial = spatial
        self.temporal = temporal
        op = _IppStOp(
            log_intensity_fn,
            spatial,
            temporal,
            integrated_intensity=integrated_intensity,
            lambda_max=lambda_max,
            n_integration_points=n_integration_points,
            integration_method=integration_method,
        )
        super().__init__(op, max_candidates, validate_args=validate_args)

    @property
    def max_candidates(self) -> int:
        return self.max_events
