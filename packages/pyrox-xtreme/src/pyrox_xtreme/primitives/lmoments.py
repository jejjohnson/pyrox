r"""Sample L-moments, and the GEV and GPD that share them.

L-moments are weighted sums of a sorted sample, so one extreme value enters
them linearly, where it enters a variance squared and a skewness cubed. Setting
the first two or three equal to those of a law gives its parameters in closed
form (up to one scalar equation for the GEV's shape), without a likelihood and
without a starting point.

The papers write the shape as :math:`k`; here it is :math:`\xi = -k`, as in the
rest of the package.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from pyrox_xtreme.primitives._common import expm1_over_x
from pyrox_xtreme.primitives.gev import gev_mean


# Hosking's approximation starts within 0.001 of the root for |ξ| < 0.5, and
# Newton's error squares from there. Twelve steps reach ξ = -10 in float64 too.
_NEWTON_STEPS = 12


def sample_l_moments(
    x: Float[Array, " N"], *, mask: Bool[Array, " N"] | None = None
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    r"""The first two L-moments of a sample, its L-skewness and its L-kurtosis.

    With the sorted sample :math:`x_{(1)} \le \dots \le x_{(n)}` and the unbiased
    probability-weighted moments

    .. math:: b_r = \frac{1}{n} \sum_{i=1}^{n}
        \binom{i-1}{r} \binom{n-1}{r}^{-1} x_{(i)}

    they are :math:`\ell_1 = b_0`, :math:`\ell_2 = 2 b_1 - b_0`,
    :math:`\tau_3 = (6 b_2 - 6 b_1 + b_0) / \ell_2` and
    :math:`\tau_4 = (20 b_3 - 30 b_2 + 12 b_1 - b_0) / \ell_2` (Hosking, 1990).

    Args:
        x: The sample, in any order. Batch over samples with ``jax.vmap``.
        mask: ``True`` where a value counts. The others are left out of ``n``, and
            may be NaN.

    Returns:
        ``(ℓ₁, ℓ₂, τ₃, τ₄)``: the mean, the L-scale (half the expected distance
        between two values), and two ratios in [-1, 1]. ``ℓ₂`` needs two values,
        ``τ₃`` three and ``τ₄`` four; with fewer they are NaN. The ratios are NaN
        too where all values are equal.

    Examples:
        >>> import jax.numpy as jnp
        >>> l1, l2, t3, t4 = sample_l_moments(jnp.array([1.0, 2.0, 3.0, 4.0, 10.0]))
        >>> round(float(l1), 3), round(float(l2), 3), round(float(t3), 3)
        (4.0, 2.0, 0.5)
    """
    x = jnp.asarray(x)
    kept = jnp.ones(x.shape, bool) if mask is None else jnp.asarray(mask, bool)
    n = kept.sum().astype(x.dtype)
    lowest = jnp.where(kept, x, jnp.inf).min()

    # The weights of ℓ₂, ℓ₃ and ℓ₄ add up to zero, so taking a constant out changes
    # nothing but the rounding. With a value of the sample, equal values are 0.
    moved = jnp.sort(jnp.where(kept, x - lowest, jnp.inf))
    below = jnp.arange(x.shape[0], dtype=x.dtype)  # i - 1
    ranked = jnp.where(below < n, moved, 0.0)

    weight = jnp.ones_like(ranked)
    moments = [ranked.sum() / n]
    for r in range(1, 4):
        # C(i-1, r) / C(n-1, r), from the one of r - 1. 0/0 where n is too small.
        weight = weight * (below - (r - 1)) / (n - r)
        moments.append((weight * ranked).sum() / n)
    b0, b1, b2, b3 = moments

    # `lowest` is NaN when a value that counts is.
    l1 = lowest + b0
    l2 = 2.0 * b1 - b0
    l3 = 6.0 * b2 - 6.0 * b1 + b0
    l4 = 20.0 * b3 - 30.0 * b2 + 12.0 * b1 - b0
    return l1, l2, l3 / l2, l4 / l2


def gev_fit_l_moments(
    x: Float[Array, " N"],
    *,
    mask: Bool[Array, " N"] | None = None,
    exact: bool = True,
) -> tuple[Float[Array, ""], Float[Array, ""], Float[Array, ""]]:
    r"""The GEV that shares a sample's mean, L-scale and L-skewness.

    The shape solves

    .. math:: \tau_3 = 2 \, \frac{3^{\xi} - 1}{2^{\xi} - 1} - 3

    and then :math:`\sigma = \ell_2 \, \xi / [(2^{\xi} - 1) \, \Gamma(1 - \xi)]`, and
    :math:`\mu` puts the mean at :math:`\ell_1` (Hosking, Wallis and Wood, 1985).
    The shape is below 1, since a GEV has no L-moments from there on.

    Nothing asks the fitted law to allow the whole sample: with a negative shape
    its upper end point can lie below the largest value.

    Args:
        x: Block maxima, in any order. Batch over records with ``jax.vmap``.
        mask: ``True`` where a value counts, for records with gaps.
        exact: Solve the equation of the shape with Newton's method. ``False``
            keeps Hosking's approximation, with :math:`c = 2 / (3 + \tau_3) -
            \log 2 / \log 3` and :math:`\xi = -7.8590 c - 2.9554 c^2`, which is
            within 0.001 for :math:`|\xi| < 0.5`.

    Returns:
        ``(loc, scale, shape)``, as the other ``gev_*`` functions take them. SciPy's
        ``genextreme`` has ``c = -shape``. All three are NaN with fewer than three
        values, with equal values, and at :math:`\tau_3 = 1`, which no GEV has (all
        values equal but one).

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.primitives import gev_icdf
        >>> q = (jnp.arange(2000) + 0.5) / 2000
        >>> fit = gev_fit_l_moments(gev_icdf(q, 40.0, 2.0, -0.2))
        >>> [round(float(v), 1) for v in fit]
        [40.0, 2.0, -0.2]
    """
    l1, l2, t3, _ = sample_l_moments(x, mask=mask)
    log2, log3 = jnp.log(2.0), jnp.log(3.0)

    c = 2.0 / (3.0 + t3) - log2 / log3
    shape = -7.8590 * c - 2.9554 * c**2

    if exact:

        def skewness(xi: Float[Array, ""]) -> Float[Array, ""]:
            # (3^ξ - 1) / (2^ξ - 1), smooth through ξ = 0
            ratio = expm1_over_x(xi * log3) / expm1_over_x(xi * log2)
            return 2.0 * (log3 / log2) * ratio - 3.0

        slope = jax.grad(skewness)
        for _ in range(_NEWTON_STEPS):
            # Only the last step carries the gradient, which is then 1 / slope.
            xi = jax.lax.stop_gradient(shape)
            shape = xi - (skewness(xi) - t3) / slope(xi)

    # τ₃ = 1 is ξ = 1, and rounding can put it a hair below
    shape = jnp.where(t3 < 1.0 - 8.0 * jnp.finfo(t3.dtype).eps, shape, jnp.nan)
    # σ Γ(1 - ξ) (2^ξ - 1) / ξ = ℓ₂
    scale = l2 / (
        log2 * expm1_over_x(shape * log2) * jnp.exp(jax.lax.lgamma(1.0 - shape))
    )
    # `gev_mean` is infinite for a NaN shape
    loc = l1 - gev_mean(jnp.zeros_like(scale), scale, shape)
    return jnp.where(jnp.isnan(shape), jnp.nan, loc), scale, shape


def gpd_fit_l_moments(
    excess: Float[Array, " N"], *, mask: Bool[Array, " N"] | None = None
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    r"""The GPD with the same :math:`\ell_1` and :math:`\ell_2` as a sample of excesses.

    .. math:: \xi = 2 - \ell_1 / \ell_2, \qquad \sigma = \ell_1 (1 - \xi)

    (Hosking and Wallis, 1987).

    Args:
        excess: How far each peak is over the threshold, in any order.
        mask: ``True`` where a value counts.

    Returns:
        ``(scale, shape)``, as the other ``gpd_*`` functions take them.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.primitives import gpd_icdf
        >>> q = (jnp.arange(5000) + 0.5) / 5000
        >>> scale, shape = gpd_fit_l_moments(gpd_icdf(q, 2.0, 0.1))
        >>> round(float(scale), 2), round(float(shape), 2)
        (2.0, 0.1)
    """
    l1, l2, _, _ = sample_l_moments(excess, mask=mask)
    shape = 2.0 - l1 / l2
    return l1 * (1.0 - shape), shape
