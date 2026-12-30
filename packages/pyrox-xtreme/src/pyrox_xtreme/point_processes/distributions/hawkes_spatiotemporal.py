"""NumPyro ``Distribution`` wrapper for the spatiotemporal Hawkes process."""

from __future__ import annotations

from jax.typing import ArrayLike
from numpyro.distributions import constraints

from pyrox_xtreme.point_processes._domain import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.distributions._base import _SpatioTemporalPointProcess
from pyrox_xtreme.point_processes.operators.hawkes_spatiotemporal import (
    SpatioTemporalHawkes as _StHawkesOp,
)


class SpatioTemporalHawkes(_SpatioTemporalPointProcess):
    """NumPyro wrapper for a separable exp-Gaussian spatiotemporal Hawkes process.

    Args:
        mu: Baseline rate (scalar > 0).
        alpha: Excitation amplitude (scalar; ``alpha < 1`` sub-critical).
        beta: Temporal decay (scalar > 0).
        sigma: Spatial bandwidth (scalar > 0).
        spatial: Spatial domain.
        temporal: Temporal interval.
        max_events: Static buffer for ``sample``.
        boundary_correction: Whether the compensator uses the
            axis-wise erf-CDF for in-domain spatial-kernel mass
            (default ``True``).
        validate_args: Forwarded to ``numpyro``.
    """

    arg_constraints = {
        "mu": constraints.positive,
        "alpha": constraints.positive,
        "beta": constraints.positive,
        "sigma": constraints.positive,
    }

    def __init__(
        self,
        mu: ArrayLike,
        alpha: ArrayLike,
        beta: ArrayLike,
        sigma: ArrayLike,
        spatial: RectangularDomain,
        temporal: TemporalDomain,
        max_events: int = 512,
        boundary_correction: bool = True,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.mu = self._scalar("mu", mu)
        self.alpha = self._scalar("alpha", alpha)
        self.beta = self._scalar("beta", beta)
        self.sigma = self._scalar("sigma", sigma)
        self.spatial = spatial
        self.temporal = temporal
        op = _StHawkesOp(
            mu=self.mu,
            alpha=self.alpha,
            beta=self.beta,
            sigma=self.sigma,
            spatial=spatial,
            temporal=temporal,
            boundary_correction=boundary_correction,
        )
        super().__init__(op, max_events, validate_args=validate_args)
