"""NumPyro ``Distribution`` wrapper for the inhomogeneous spatial PP."""

from __future__ import annotations

from collections.abc import Callable

from jax.typing import ArrayLike
from jaxtyping import Array

from pyrox_xtreme.point_processes._domain import RectangularDomain
from pyrox_xtreme.point_processes._integration_spatial import SpatialMethod
from pyrox_xtreme.point_processes.distributions._base import _SpatialPointProcess
from pyrox_xtreme.point_processes.operators.ipp_spatial import (
    InhomogeneousSpatialPP as _IppSpatialOp,
)


class InhomogeneousSpatialPP(_SpatialPointProcess):
    """NumPyro wrapper for an inhomogeneous spatial Poisson process.

    Args:
        log_intensity_fn: Log-intensity callable ``(..., n, d) -> (..., n)``.
        domain: Rectangular domain.
        integrated_intensity: Optional pinned ``Λ(D)``; ``None``
            triggers quadrature.
        lambda_max: Optional thinning bound. ``None`` defers to the
            intensity module's ``.max_intensity()`` when available and
            otherwise raises at sample time — there is no automatic
            fallback, since no derived estimate can guarantee a true
            upper bound for an arbitrary intensity surface.
        max_candidates: Static buffer for thinning.
        n_integration_points: Quadrature node count.
        integration_method: ``"qmc"`` (default) or ``"trapezoid"``.
        validate_args: Forwarded to ``numpyro.distributions.Distribution``.
    """

    def __init__(
        self,
        log_intensity_fn: Callable[[Array], Array],
        domain: RectangularDomain,
        integrated_intensity: ArrayLike | None = None,
        lambda_max: ArrayLike | None = None,
        max_candidates: int = 1024,
        n_integration_points: int = 2048,
        integration_method: SpatialMethod = "qmc",
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.domain = domain
        op = _IppSpatialOp(
            log_intensity_fn,
            domain,
            integrated_intensity=integrated_intensity,
            lambda_max=lambda_max,
            n_integration_points=n_integration_points,
            integration_method=integration_method,
        )
        # No batched parameters here — the domain is a structural
        # element. Use an empty batch shape; vmap externally for
        # multiple intensities.
        super().__init__(op, max_candidates, validate_args=validate_args)

    @property
    def max_candidates(self) -> int:
        return self.max_events
