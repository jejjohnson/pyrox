"""Deterministic neural-network primitives re-exported from ``geonnax``.

These were originally defined in ``pyrox_nn._layers`` /
``pyrox_nn._conditioning`` / etc., but with the package split the
deterministic forwards now live in ``geonnax``. ``pyrox_nn`` keeps the
names available so existing user imports
(``from pyrox_nn import SIREN``) keep working.
"""

from __future__ import annotations

from typing import Literal

from functax.geometry import lonlat_to_unit
from gauss_flows_maps.conditioning import (
    AbstractConditioner,
    AffineModulation,
    ConcatConditioner,
    HyperLinear,
)
from geonnax.conditioning import ConditionedINR, HyperSIREN
from geonnax.encoders import (
    Cartesian3DEncoder,
    CyclicEncoder,
    Deg2Rad,
    HybridSphericalSlepianEncoder,
    LonLatScale,
    OrthogonalRandomFeatures,
    SlepianEncoder,
    SphericalHarmonicEncoder,
    cyclic_encode,
    lonlat_scale,
    spherical_harmonic_encode,
)
from geonnax.fields import (
    SIREN,
    FourierFilter,
    FourierNet,
    GaborFilter,
    GaborNet,
    SirenDense,
    mfn_forward,
)
from geonnax.layers import BasisTransform
from geonnax.operators import GeoFNO, LearnedDeformation, ManifoldNO
from geonnax.uncertainty import LaplaceRandomFeatureCovariance, NCPContinuousPerturb
from jaxtyping import Array, Float


def lonlat_to_cartesian3d(
    lonlat: Float[Array, "N 2"],
    *,
    input_unit: Literal["degrees", "radians"] = "radians",
) -> Float[Array, "N 3"]:
    """Lift lon/lat coordinates onto the unit sphere.

    `functax.geometry.lonlat_to_unit` with pyrox-nn's default unit: geonnax
    served this name until it moved to functax (jejjohnson/geonnax#158).

    Args:
        lonlat: Longitude and latitude, shape ``(N, 2)``.
        input_unit: Whether ``lonlat`` is in ``"degrees"`` or ``"radians"``.

    Returns:
        Unit vectors ``(x, y, z)``, shape ``(N, 3)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_nn import lonlat_to_cartesian3d
        >>> lonlat = jnp.array([[0.0, 90.0]])  # the north pole, in degrees
        >>> lonlat_to_cartesian3d(lonlat, input_unit="degrees").shape
        (1, 3)
    """
    return lonlat_to_unit(lonlat, unit=input_unit)


__all__ = [
    "SIREN",
    "AbstractConditioner",
    "AffineModulation",
    "BasisTransform",
    "Cartesian3DEncoder",
    "ConcatConditioner",
    "ConditionedINR",
    "CyclicEncoder",
    "Deg2Rad",
    "FourierFilter",
    "FourierNet",
    "GaborFilter",
    "GaborNet",
    "GeoFNO",
    "HybridSphericalSlepianEncoder",
    "HyperLinear",
    "HyperSIREN",
    "LaplaceRandomFeatureCovariance",
    "LearnedDeformation",
    "LonLatScale",
    "ManifoldNO",
    "NCPContinuousPerturb",
    "OrthogonalRandomFeatures",
    "SirenDense",
    "SlepianEncoder",
    "SphericalHarmonicEncoder",
    "cyclic_encode",
    "lonlat_scale",
    "lonlat_to_cartesian3d",
    "mfn_forward",
    "spherical_harmonic_encode",
]
