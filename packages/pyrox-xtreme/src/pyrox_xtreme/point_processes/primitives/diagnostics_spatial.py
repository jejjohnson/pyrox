"""Second-order summaries for spatial point processes: K, L and the pair correlation.

The closed forms under complete spatial randomness (`csr_ripleys_k`,
`csr_l_function`, `csr_pair_correlation`) and the estimators from an observed
pattern (`ripleys_k`, `pair_correlation`). The estimators compare every pair of
events, `O(n^2)` work done one event at a time, so the memory stays `O(n)`.

An event near the edge of the window has neighbours nobody saw. The estimators
use the translation correction: a pair at lag `h` counts with weight
`1 / gamma(h)`, where the *set covariance* `gamma(h) = |W ∩ (W + h)|` is the
part of the window in which such a pair can be seen at all. It is known for a
box (`rectangle_set_covariance`) and for any region given on a raster
(`raster_set_covariance`).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float

from pyrox_xtreme.point_processes._domain import RectangularDomain


SetCovariance = Callable[[Float[Array, "*batch d"]], Float[Array, "*batch"]]


def unit_ball_volume(n_dims: int) -> float:
    """Volume of the unit ``ℝᵈ`` ball: :math:`V_d = \\pi^{d/2}/\\Gamma(d/2+1)`."""
    return math.pi ** (n_dims / 2.0) / math.gamma(n_dims / 2.0 + 1.0)


def csr_ripleys_k(
    r: Float[Array, ...],
    n_dims: int,
) -> Float[Array, ...]:
    """Theoretical Ripley's K-function under CSR, :math:`K(r) = V_d r^d`.

    Special-cased for the common dimensions to keep the formulas
    legible: :math:`2r` (1D), :math:`\\pi r^2` (2D),
    :math:`\\frac{4}{3}\\pi r^3` (3D). Higher dimensions fall through
    to the generic ``V_d r^d`` form.
    """
    r = jnp.asarray(r)
    d = n_dims
    if d == 1:
        return 2.0 * r
    if d == 2:
        return jnp.pi * r**2
    if d == 3:
        return (4.0 / 3.0) * jnp.pi * r**3
    return unit_ball_volume(d) * r**d


def csr_l_function(
    r: Float[Array, ...],
    n_dims: int,
) -> Float[Array, ...]:
    """Besag's L-function, the variance-stabilised K.

    :math:`L(r) = (K(r) / V_d)^{1/d}`. Under CSR, ``L(r) = r``
    identically, so any departure of the empirical estimator from the
    diagonal is a sign of clustering or regularity.
    """
    K = csr_ripleys_k(r, n_dims)
    v_d = unit_ball_volume(n_dims)
    return (K / v_d) ** (1.0 / float(n_dims))


def csr_pair_correlation(
    r: Float[Array, ...],
    n_dims: int,
) -> Float[Array, ...]:
    """Pair correlation function under CSR: ``g(r) ≡ 1``."""
    del n_dims
    r = jnp.asarray(r)
    return jnp.ones_like(r)


def rectangle_set_covariance(domain: RectangularDomain) -> SetCovariance:
    r"""Set covariance of a box, $\gamma(h) = \prod_i (L_i - |h_i|)_+$.

    Args:
        domain: The box, with side lengths $L_i$.

    Returns:
        A function from lags `(..., d)` to volumes `(...)`.

    Examples:
        >>> import jax.numpy as jnp
        >>> gamma = rectangle_set_covariance(RectangularDomain.from_size([4.0, 2.0]))
        >>> float(gamma(jnp.array([1.0, 0.5])))
        4.5
    """
    sides = domain.side_lengths

    def gamma(lag: Float[Array, "*batch d"]) -> Float[Array, "*batch"]:
        return jnp.prod(jnp.maximum(sides - jnp.abs(lag), 0.0), axis=-1)

    return gamma


def raster_set_covariance(
    inside: Bool[ArrayLike, "*cells"], spacing: ArrayLike
) -> SetCovariance:
    r"""Set covariance of a region of any shape, given as the cells it covers.

    The autocorrelation of the raster at whole-cell lags, by FFT, and multilinear
    in between, which is exact for a union of cells.

    Args:
        inside: Whether each cell belongs to the region. Axis `i` runs along
            coordinate `i`.
        spacing: Side length of a cell, one number or one for each axis.

    Returns:
        A function from lags `(..., d)` to volumes `(...)`; zero beyond the raster.

    Examples:
        >>> import jax.numpy as jnp
        >>> gamma = raster_set_covariance(jnp.ones((4, 2), bool), 1.0)
        >>> round(float(gamma(jnp.array([1.0, 0.5]))), 4)
        4.5
    """
    cells = jnp.asarray(inside, dtype=jnp.result_type(float))
    step = jnp.broadcast_to(jnp.asarray(spacing, dtype=cells.dtype), (cells.ndim,))
    size = tuple(2 * n for n in cells.shape)  # room for every lag, without wrapping
    shared = jnp.fft.irfftn(jnp.abs(jnp.fft.rfftn(cells, size)) ** 2, size)
    # lag 0 in the middle; a count of cells, so the rounding of the FFT goes
    shared = jnp.round(jnp.fft.fftshift(shared)) * jnp.prod(step)
    centre = jnp.asarray(cells.shape, dtype=cells.dtype)

    def gamma(lag: Float[Array, "*batch d"]) -> Float[Array, "*batch"]:
        at = jnp.moveaxis(lag / step + centre, -1, 0)
        return jax.scipy.ndimage.map_coordinates(shared, list(at), order=1, cval=0.0)

    return gamma


def _pair_weights(
    locations: Float[Array, "n d"],
    mask: Bool[Array, " n"],
    set_covariance: SetCovariance,
    intensity: Float[Array, " n"] | None,
) -> Callable[[Array], tuple[Float[Array, " n"], Float[Array, " n"]]]:
    """For event `i`, its distances to all events and the weights of these pairs.

    A weight is `1 / (lambda_i lambda_j gamma)`, and zero for a padded slot, for an
    event with itself and for a lag at which the window shares nothing.
    """
    mask = jnp.asarray(mask, dtype=bool)
    if intensity is None:
        # an unbiased estimate of lambda^2 under a constant intensity
        # a float count, since n (n - 1) overflows int32 from 46,342 events on
        n = jnp.sum(mask, dtype=locations.dtype)
        volume = set_covariance(jnp.zeros(locations.shape[-1], locations.dtype))
        inverse = jnp.where(mask, volume, 0.0) / jnp.sqrt(jnp.maximum(n * (n - 1), 1))
    else:
        known = jnp.where(mask, intensity, 1.0)
        inverse = jnp.where(mask, 1.0 / known, 0.0)
    slots = jnp.arange(locations.shape[0])

    def pairs(i: Array) -> tuple[Float[Array, " n"], Float[Array, " n"]]:
        lag = locations - locations[i]
        square = jnp.sum(lag**2, axis=-1)
        # sqrt has no gradient at 0, where an event meets itself
        distance = jnp.sqrt(jnp.where(square > 0, square, 1.0)) * (square > 0)
        gamma = set_covariance(lag)
        seen = (slots != i) & (gamma > 0)
        weight = inverse[i] * inverse / jnp.where(seen, gamma, 1.0)
        return distance, jnp.where(seen, weight, 0.0)

    return pairs


def ripleys_k(
    locations: Float[Array, "n d"],
    mask: Bool[Array, " n"],
    r: Float[Array, " m"],
    set_covariance: SetCovariance,
    *,
    intensity: Float[Array, " n"] | None = None,
) -> Float[Array, " m"]:
    r"""Ripley's K of an observed pattern, with the translation edge correction.

    $$\hat K(r) = \sum_{i \neq j}
        \frac{\mathbb{1}(\lVert s_i - s_j \rVert \leq r)}
             {\lambda_i \lambda_j\, \gamma(s_i - s_j)}$$

    Without `intensity` the pattern is compared with a constant one, and
    $\lambda^2$ is estimated by $n(n-1) / |W|^2$. With it this is the
    inhomogeneous K of Baddeley, Møller & Waagepetersen (2000), which stays at
    `csr_ripleys_k` for a Poisson process of that intensity. An intensity that was
    estimated from the same events pulls the result towards that line.

    Args:
        locations: Events, padded to a static size.
        mask: Which slots hold an event.
        r: Distances, in ascending order.
        set_covariance: $\gamma(h)$ of the window, from `rectangle_set_covariance` or
            `raster_set_covariance`.
        intensity: $\lambda(s_i)$ at the events, if it isn't constant. Values in
            padded slots are ignored.

    Returns:
        $\hat K(r)$. Zero for fewer than two events.

    Examples:
        >>> import jax.numpy as jnp
        >>> s = jnp.array([[1.0, 1.0], [2.0, 1.0]])  # one pair, seen from both ends
        >>> window = rectangle_set_covariance(RectangularDomain.from_size([4.0, 2.0]))
        >>> k = ripleys_k(s, jnp.ones(2, bool), jnp.array([0.5, 1.5]), window)
        >>> [round(float(v), 3) for v in k]  # 0, then |W|^2 / gamma = 64 / 6
        [0.0, 10.667]
    """
    r, locations = jnp.asarray(r), jnp.asarray(locations)
    if locations.shape[0] == 0:  # `lax.map` traces its body even over nothing
        return jnp.zeros(r.shape, locations.dtype)
    pairs = _pair_weights(locations, mask, set_covariance, intensity)

    def one(i: Array) -> Float[Array, " m+1"]:
        distance, weight = pairs(i)
        ring = jnp.searchsorted(r, distance, side="left")
        return jax.ops.segment_sum(weight, ring, r.shape[0] + 1)

    rings = jnp.sum(jax.lax.map(one, jnp.arange(locations.shape[0])), axis=0)
    return jnp.cumsum(rings[:-1])


def pair_correlation(
    locations: Float[Array, "n d"],
    mask: Bool[Array, " n"],
    r: Float[Array, " m"],
    set_covariance: SetCovariance,
    bandwidth: ArrayLike,
    *,
    intensity: Float[Array, " n"] | None = None,
) -> Float[Array, " m"]:
    r"""The pair correlation $g(r)$ of an observed pattern.

    $$\hat g(r) = \sum_{i \neq j}
        \frac{k_b(r - \lVert s_i - s_j \rVert)}
             {d\, V_d \lVert s_i - s_j \rVert^{d-1}\,
              \lambda_i \lambda_j\, \gamma(s_i - s_j)}$$

    with the Epanechnikov kernel $k_b$ of half-width `bandwidth` and the volume
    $V_d$ of the unit ball. $K$ adds up all pairs up to a distance, $g$ looks at
    one distance at a time. It is 1 for a Poisson process, whatever its intensity,
    if that is given.

    Args:
        locations: Events, padded to a static size.
        mask: Which slots hold an event.
        r: Distances. Below `bandwidth` a part of the kernel lies at negative
            distances, so the estimate is too low there.
        set_covariance: $\gamma(h)$ of the window.
        bandwidth: Half-width of the kernel, in the units of `r`.
        intensity: $\lambda(s_i)$ at the events, if it isn't constant.

    Returns:
        $\hat g(r)$. Pairs at distance zero are left out: they have no density.
    """
    r, locations = jnp.asarray(r), jnp.asarray(locations)
    if locations.shape[0] == 0:  # `lax.map` traces its body even over nothing
        return jnp.zeros(r.shape, locations.dtype)
    d = locations.shape[-1]
    pairs = _pair_weights(locations, mask, set_covariance, intensity)
    sphere = d * unit_ball_volume(d)

    def one(i: Array) -> Float[Array, " m"]:
        distance, weight = pairs(i)
        apart = distance > 0
        weight = jnp.where(apart, weight, 0.0) / (
            sphere * jnp.where(apart, distance, 1.0) ** (d - 1)
        )
        u = (r[:, None] - distance) / bandwidth
        kernel = 0.75 * jnp.maximum(1.0 - u**2, 0.0) / bandwidth
        return kernel @ weight

    return jnp.sum(jax.lax.map(one, jnp.arange(locations.shape[0])), axis=0)
