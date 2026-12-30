r"""What a warp $y = G(z)$ of Gaussian readings needs, for pyrox-gp and pyrox-ssm.

The warp is any object with flowjax's bijection interface: event shape ``()``
(one map for every value) or ``(P,)`` (one row of ``P`` outputs at a time).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import einx
import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


class _Warp(Protocol):
    """The part of ``flowjax.bijections.AbstractBijection`` used here."""

    shape: tuple[int, ...]

    def transform(self, x: Array) -> Array: ...

    def inverse(self, y: Array) -> Array: ...

    def inverse_and_log_det(self, y: Array) -> tuple[Array, Array]: ...


def _push(warp: _Warp, z: Float[Array, " *batch"]) -> Float[Array, " *batch"]:
    """``G`` on every value (event shape ``()``) or on every row (``(P,)``)."""
    return jax.vmap(warp.transform)(z.reshape(-1, *warp.shape)).reshape(z.shape)


def _require_elementwise(
    warp: _Warp, value: Float[Array, " *batch"]
) -> Float[Array, " *batch"]:
    """Return ``value`` (in the space of ``z``), or raise if the warp mixes outputs.

    A Jacobian ``J`` is diagonal if and only if ``J v = v * (J 1)`` for a
    vector ``v`` in general position. It is tested at every row of ``value`` and
    at one fixed point, so a warp that mixes only elsewhere passes.
    """
    if warp.shape == ():
        return value
    index = jnp.arange(1, warp.shape[0] + 1, dtype=value.dtype)
    tangent = jnp.cos(jnp.sqrt(2.0) * index)

    def mixes(point: Array) -> Array:
        _, push = jax.linearize(warp.transform, point)
        slopes = push(jnp.ones_like(point))
        gap = jnp.abs(push(tangent) - tangent * slopes)
        tol = jnp.sqrt(jnp.finfo(value.dtype).eps) * jnp.max(jnp.abs(slopes))
        return jnp.any(gap > tol)

    points = jnp.concatenate([value.reshape(-1, *warp.shape), jnp.sin(index)[None]])
    return eqx.error_if(
        value,
        jnp.any(jax.vmap(mixes)(points)),
        "This warp mixes the outputs, so its moments, intervals and masked "
        "likelihood are not per-output quantities. Put the mixing in the prior: "
        "OILMMKernel with mixing_from_rotation, or H and R of a state-space model.",
    )


def _log_slopes_at_zero(warp: _Warp, zero: Array) -> Array:
    """``log |∂G⁻¹/∂y|`` of every output at ``y = G(0)``.

    A direction of the warp found by bisection is right to first order only, so
    the gradient of its slopes is wrong. The direction to differentiate is the
    one whose slopes change with ``z`` as the declared log-determinant does.
    """

    def declared(z: Array) -> Array:
        return warp.inverse_and_log_det(warp.transform(z))[1]

    if warp.shape == ():
        return declared(zero)
    ones = jnp.ones_like(zero)

    def forward(z: Array) -> Array:
        return -jnp.log(jnp.abs(jax.jvp(warp.transform, (z,), (ones,))[1]))

    def backward(z: Array) -> Array:
        return jnp.log(jnp.abs(jax.jvp(warp.inverse, (warp.transform(z),), (ones,))[1]))

    point = jnp.sin(jnp.arange(1, zero.shape[0] + 1, dtype=zero.dtype))
    truth = jax.grad(declared)(point)

    def error(slopes: Callable[[Array], Array]) -> Array:
        return jnp.max(jnp.abs(jax.grad(lambda z: jnp.sum(slopes(z)))(point) - truth))

    return jnp.where(error(forward) <= error(backward), forward(zero), backward(zero))


def _masked_warp_to_base(
    warp: _Warp,
    y: Float[Array, " *shape"],
    mask: Bool[Array, " *shape"],
) -> tuple[Float[Array, " *shape"], Float[Array, ""]]:
    """``G⁻¹(y)`` and its log-determinant over the observed readings.

    The other readings may be NaN. The warp must act on each output alone.
    """
    zero = jnp.zeros(warp.shape, y.dtype)
    # a missing reading gets a value inside the warp's support: G(0)
    y = jnp.where(mask, y, warp.transform(zero))
    z, log_det = jax.vmap(warp.inverse_and_log_det)(y.reshape(-1, *warp.shape))
    z = _require_elementwise(warp, z.reshape(y.shape))
    # The declared log-determinant counts every reading. Take the missing ones out,
    # each log |∂G⁻¹/∂y| at G(0).
    missing = jnp.sum(~mask.reshape(-1, *warp.shape), axis=0)
    return z, jnp.sum(log_det) - jnp.sum(missing * _log_slopes_at_zero(warp, zero))


def _pushforward_moments(
    transform: Callable[[Float[Array, " *batch"]], Float[Array, " *batch"]],
    mean: Float[Array, " *batch"],
    var: Float[Array, " *batch"],
    *,
    order: int,
) -> tuple[Float[Array, " *batch"], Float[Array, " *batch"]]:
    r"""Mean and centred variance of $G(f)$, with $f \sim N(\mu, \sigma^2)$ elementwise.

    With probabilists' Gauss-Hermite nodes $\xi_k$ and normalised weights
    $\tilde w_k = w_k / \sqrt{2\pi}$,

    $$
    m_1 = \sum_k \tilde w_k\, G(\mu + \sigma \xi_k), \qquad
    v = \sum_k \tilde w_k\, (G(\mu + \sigma \xi_k) - m_1)^2 .
    $$

    Args:
        transform: The warp $G$, applied to one batch-shaped array per node.
        mean: The means $\mu$, in any batch shape.
        var: The variances $\sigma^2$, in the same shape.
        order: Number of nodes $Q$, in ``[2, 256]``.

    Returns:
        Tuple ``(m1, v)`` in the shape and dtype of ``mean``.

    Raises:
        ValueError: If ``order`` is outside ``[2, 256]``.
    """
    if not 2 <= order <= 256:
        # order == 1 places a single node at the mean, so the centred second
        # moment is zero and every bit of latent uncertainty would be silently
        # discarded. The rule overflows to NaN by order 512.
        raise ValueError(
            f"order must be in [2, 256]; got {order}. A single quadrature "
            "node cannot represent any spread."
        )
    points, raw_weights = gaussx_infer.gauss_hermite_points(order, 1, dtype=mean.dtype)
    # w̃ₖ = wₖ / √(2π), so ∑ₖ w̃ₖ = 1
    weights = raw_weights / jnp.sqrt(jnp.asarray(2.0 * jnp.pi, dtype=mean.dtype))
    # σ = √v_f
    std = jnp.sqrt(var)
    # σ ξₖ
    spread = einx.multiply("q, ... -> q ...", points[:, 0], std)
    # fₖ = μ + σ ξₖ
    latent = einx.add("q ..., ... -> q ...", spread, mean)
    # gₖ = G(fₖ)
    warped = jax.vmap(transform)(latent)
    # m₁ = ∑ₖ w̃ₖ gₖ
    first_moment = jnp.asarray(einx.dot("q, q ... -> ...", weights, warped))
    # gₖ − m₁. Centred, never E[G²] − m₁², which cancels catastrophically once
    # G's output carries a large offset relative to its spread: an Affine warp
    # centred near 1e4 loses the whole variance in float32, and can go negative.
    centred = einx.subtract("q ..., ... -> q ...", warped, first_moment)
    # v = ∑ₖ w̃ₖ (gₖ − m₁)²
    variance = jnp.asarray(einx.dot("q, q ... -> ...", weights, centred**2))
    return first_moment, variance
