r"""A GP on warped readings: any conjugate prior behind an output flow.

$$
y = G(z), \qquad z = f + \varepsilon, \qquad
\log p(y) = \log p_z(G^{-1}(y)) + \log |\det \partial G^{-1} / \partial y|
$$

The prior sees Gaussian readings $z$, so its marginal likelihood stays closed
form, and the log-determinant is all the warp adds. `pyrox_gp.WarpedGaussianLikelihood`
is the other direction, $y = G(f) + \varepsilon$: there the noise comes after
the warp and no closed form is left.
"""

from __future__ import annotations

from typing import Any, Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
from flowjax.bijections import AbstractBijection
from jax.scipy.special import ndtri
from jaxtyping import Array, Bool, Float

from pyrox_gp._latent_factor import warp_to_base
from pyrox_gp._warped import _apply_warp, _pushforward_moments


class _ConjugatePrior(Protocol):
    """What a warp needs from the prior behind it."""

    def log_marginal(self, y: Any, *args: Any, **kwargs: Any) -> Array: ...

    def condition(self, y: Any, *args: Any, **kwargs: Any) -> Any: ...


def _push(warp: AbstractBijection, z: Float[Array, " *batch"]) -> Array:
    """``G`` on every value (event shape ``()``) or on every row (``(P,)``)."""
    if warp.shape == ():
        return _apply_warp(warp, z)
    rows = z.reshape(-1, *warp.shape)
    return jax.vmap(warp.transform)(rows).reshape(z.shape)


def _require_elementwise(
    warp: AbstractBijection, value: Float[Array, " *batch"]
) -> Array:
    """Return ``value``, or raise at run time if the warp mixes the outputs.

    A Jacobian ``J`` is diagonal if and only if ``J v = v * (J 1)`` for a
    vector ``v`` in general position. It is tested at one point.
    """
    if warp.shape == ():
        return value
    index = jnp.arange(1, warp.shape[0] + 1, dtype=value.dtype)
    point, tangent = jnp.sin(index), jnp.cos(jnp.sqrt(2.0) * index)
    _, push = jax.linearize(warp.transform, point)
    slopes = push(jnp.ones_like(point))
    gap = jnp.max(jnp.abs(push(tangent) - tangent * slopes))
    tol = jnp.sqrt(jnp.finfo(value.dtype).eps) * jnp.max(jnp.abs(slopes))
    return eqx.error_if(
        value,
        ~(gap < tol),
        "This warp mixes the outputs, so its moments, intervals and masked "
        "likelihood are not per-output quantities. Use sample, or put the "
        "mixing in the prior (OILMMKernel with mixing_from_rotation).",
    )


def _masked_warp_to_base(
    warp: AbstractBijection,
    y: Float[Array, " *shape"],
    mask: Bool[Array, " *shape"],
) -> tuple[Float[Array, " *shape"], Float[Array, ""]]:
    """`warp_to_base` over the observed readings; the others may be NaN."""
    # a missing reading gets a value inside the warp's support
    y = jnp.where(mask, y, _push(warp, jnp.zeros_like(y)))
    y = _require_elementwise(warp, y)
    z, _ = warp_to_base(warp, y)
    # The slopes of G at z, not those of G⁻¹ at y: an inverse found by bisection
    # is right to first order only, and training differentiates the slopes.
    _, slopes = jax.jvp(lambda base: _push(warp, base), (z,), (jnp.ones_like(z),))
    # log |∂G⁻¹/∂y| = −log |∂G/∂z|, summed over the observed readings
    return z, -jnp.sum(jnp.where(mask, jnp.log(jnp.abs(slopes)), 0.0))


class WarpedGPPrior(eqx.Module):
    r"""Any prior with a closed-form marginal likelihood, on warped readings.

    $$
    y = G(f + \varepsilon), \qquad
    \log p(y) = \log p_z(G^{-1}(y)) + \sum \log |\partial G^{-1} / \partial y|
    $$

    The prior behind it can be a `GPPrior`, a `KroneckerGPPrior`, a
    `VecchiaGPPrior`, a `MultiOutputGPPrior`, an `OILMMGPPrior` or a prior of
    `pyrox_ssm`: it needs ``log_marginal(y, ...)`` and ``condition(y, ...)``.
    `gp_factor` and `oilmm_factor` take the result; with a ``mask``, pass
    ``log_marginal(..., mask=mask)`` to ``numpyro.factor``. The mean function and the
    noise of the prior belong to the warped readings $z$, not to $y$
    (``pyrox_ssm.flows.NormalizingKalmanPrior`` has its mean on $y$).

    This class registers no NumPyro sites; those of the prior's kernels keep
    their names.

    Attributes:
        prior: The prior of the warped readings $z = G^{-1}(y)$.
        warp: The map $G$ from $z$ to $y$, flowjax's direction. Event shape
            ``()`` warps every reading alike; ``(P,)`` warps each row of an
            ``(N, P)`` array, one map per output. ``G⁻¹`` runs in every
            training step, so prefer a warp with a closed-form inverse, such
            as ``gauss_flows.RQSplineMarginal``. A warp that depends on the
            inputs (``cond_shape``) is refused.

    Examples:
        >>> import jax.numpy as jnp
        >>> from flowjax.bijections import Exp
        >>> from pyrox_gp import GPPrior, RBF, WarpedGPPrior
        >>> X = jnp.linspace(0.0, 1.0, 8)[:, None]
        >>> chlorophyll = jnp.exp(jnp.sin(6.0 * X[:, 0]))
        >>> prior = WarpedGPPrior(GPPrior(RBF(), X), Exp())  # a log-normal field
        >>> log_marg = prior.log_marginal(chlorophyll, jnp.asarray(0.05))
        >>> posterior = prior.condition(chlorophyll, jnp.asarray(0.05))
        >>> lower, upper = posterior.interval(X)
        >>> bool(jnp.all(lower > 0.0))
        True
    """

    prior: _ConjugatePrior
    warp: AbstractBijection

    def __check_init__(self) -> None:
        if self.warp.cond_shape is not None:
            raise ValueError("WarpedGPPrior does not take a conditional warp.")
        if len(self.warp.shape) > 1:
            raise ValueError(
                f"The warp's event shape must be () or (P,); got {self.warp.shape}."
            )

    def _to_base(
        self, y: Array, mask: Bool[Array, ...] | None
    ) -> tuple[Array, Float[Array, ""]]:
        if mask is None:
            # a prior that holds its own mask over padded readings; the mask of a
            # KroneckerGPPrior is over the grid, and its y has no missing entries
            own = getattr(self.prior, "mask", None)
            if own is None or jnp.shape(own) != jnp.shape(y):
                return warp_to_base(self.warp, y)
            mask = jnp.asarray(own)
        # one flag per row stands for all its outputs
        flags = jnp.reshape(mask, mask.shape + (1,) * (y.ndim - mask.ndim))
        return _masked_warp_to_base(self.warp, y, jnp.broadcast_to(flags, y.shape))

    def log_marginal(
        self,
        y: Float[Array, " N"] | Float[Array, "N P"],
        *args: Any,
        mask: Bool[Array, ...] | None = None,
        **kwargs: Any,
    ) -> Float[Array, ""]:
        """The prior's log marginal likelihood of ``G⁻¹(y)`` plus the log-determinant.

        Args:
            y: The readings, inside the range of the warp.
            *args: Passed to the prior's ``log_marginal``, usually ``noise_var``,
                the noise variance of the warped readings.
            mask: ``True`` where a reading exists, for a prior that takes a
                mask. It needs a warp that keeps the outputs apart.
            **kwargs: Passed to the prior's ``log_marginal``.

        Returns:
            The scalar log density of ``y``, in the units of ``y``.
        """
        z, log_det = self._to_base(y, mask)
        if mask is not None:
            kwargs["mask"] = mask
        return self.prior.log_marginal(z, *args, **kwargs) + log_det

    def condition(
        self,
        y: Float[Array, " N"] | Float[Array, "N P"],
        *args: Any,
        mask: Bool[Array, ...] | None = None,
        **kwargs: Any,
    ) -> ConditionedWarpedGP:
        """Condition the prior on ``G⁻¹(y)``. The arguments are `log_marginal`'s."""
        z, _ = self._to_base(y, mask)
        if mask is not None:
            kwargs["mask"] = mask
        return ConditionedWarpedGP(self.prior.condition(z, *args, **kwargs), self.warp)


class ConditionedWarpedGP(eqx.Module):
    """The posterior of a `WarpedGPPrior`, in the units of the readings.

    Attributes:
        base: The conditioned prior, a Gaussian posterior of ``z``.
        warp: The map from ``z`` to the readings.
    """

    base: Any
    warp: AbstractBijection

    def predict(
        self, X_star: Array, *, quad_order: int = 32, **kwargs: Any
    ) -> tuple[Array, Array]:
        r"""Mean and variance of $G(z_*)$, by Gauss-Hermite quadrature.

        The mean is $\mathbb{E}[G(z_*)]$, not $G(\mathbb{E}[z_*])$, which is
        the median (`median`).

        Args:
            X_star: Test inputs, as the prior takes them.
            quad_order: Number of nodes, in ``[2, 256]``.
            **kwargs: Passed to the prior's ``predict``. ``include_noise=True``
                adds the noise before the warp, which gives a new reading.
        """
        mean, var = self.base.predict(X_star, **kwargs)
        mean = _require_elementwise(self.warp, mean)
        return _pushforward_moments(
            lambda z: _push(self.warp, z), mean, var, order=quad_order
        )

    def median(self, X_star: Array) -> Array:
        """The median of every ``G(z_*)``: the warp of the latent mean, exactly."""
        lower, _ = self.interval(X_star, level=0.0)
        return lower

    def interval(
        self, X_star: Array, *, level: float = 0.95, **kwargs: Any
    ) -> tuple[Array, Array]:
        """The central interval of every ``G(z_*)``, exact and within the warp's range.

        Args:
            X_star: Test inputs, as the prior takes them.
            level: The probability inside the interval, in ``[0, 1)``.
            **kwargs: Passed to the prior's ``predict``, such as ``include_noise``.
        """
        mean, var = self.base.predict(X_star, **kwargs)
        mean = _require_elementwise(self.warp, mean)
        half = ndtri(jnp.asarray(0.5 * (1.0 + level), mean.dtype)) * jnp.sqrt(
            jnp.clip(var, min=0.0)
        )
        ends = _push(self.warp, mean - half), _push(self.warp, mean + half)
        # a decreasing warp swaps the ends
        return jnp.minimum(*ends), jnp.maximum(*ends)

    def sample(self, key: Array, *args: Any, **kwargs: Any) -> Array:
        """Posterior draws of ``G(f)``: the prior's draws, warped. Any warp works.

        The arguments are those of the prior's ``sample``.
        """
        return _push(self.warp, self.base.sample(key, *args, **kwargs))


def mixing_from_rotation(
    rotation: AbstractBijection, num_latents: int
) -> Float[Array, "P Q"]:
    r"""The first ``Q`` columns of a flow's rotation, as an OILMM mixing matrix.

    $W = R\,[I_Q; 0]$, so $W^\top W = I$ for every value of the rotation's
    parameters, and `OILMMGPPrior` stays exact while $W$ is fitted. A
    ``gauss_flows.HouseholderRotation`` with ``n_reflections=Q`` reaches every
    such $W$ up to the signs of its columns, in $O(PQ^2)$ and without a
    ``(P, P)`` matrix.

    Args:
        rotation: An orthogonal bijection with event shape ``(P,)``.
        num_latents: The number of columns ``Q``, at most ``P``.

    Returns:
        The mixing matrix, shape ``(P, Q)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from flowjax.bijections import Householder
        >>> from pyrox_gp import mixing_from_rotation
        >>> W = mixing_from_rotation(Householder(jnp.array([1.0, 2.0, 3.0])), 2)
        >>> bool(jnp.allclose(W.T @ W, jnp.eye(2), atol=1e-5))
        True
    """
    num_outputs = rotation.shape[0]
    if num_latents > num_outputs:
        raise ValueError(f"num_latents={num_latents} exceeds P={num_outputs} outputs.")
    leaves = jax.tree.leaves(eqx.filter(rotation, eqx.is_inexact_array))
    dtype = jnp.result_type(*leaves) if leaves else float
    return jax.vmap(rotation.transform, in_axes=1, out_axes=1)(
        jnp.eye(num_outputs, num_latents, dtype=dtype)
    )
