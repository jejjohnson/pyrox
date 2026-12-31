"""NumPyro ``Distribution`` wrappers for Hawkes temporal point processes."""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, PRNGKeyArray
from numpyro.distributions import constraints

from pyrox_xtreme.point_processes.distributions._base import _PointProcess
from pyrox_xtreme.point_processes.distributions.temporal import (
    InhomogeneousPoissonProcess,
)
from pyrox_xtreme.point_processes.operators.hawkes import (
    ExponentialHawkes as _ExpOp,
    GeneralHawkesProcess as _GeneralOp,
)
from pyrox_xtreme.point_processes.operators.temporal import (
    InhomogeneousPoissonProcess as _IppOp,
)


def _background(
    mu: ArrayLike | _IppOp | InhomogeneousPoissonProcess,
) -> tuple[Array | _IppOp, tuple[int, ...]]:
    """The background as the operator takes it, and its batch shape."""
    if isinstance(mu, InhomogeneousPoissonProcess):
        mu = mu._op
    if isinstance(mu, _IppOp):
        return mu, ()
    mu = jnp.asarray(mu)
    return mu, mu.shape


class _Hawkes(_PointProcess):
    """A `_PointProcess` with a background, constant or moving."""

    mu: Array | _IppOp

    def __init__(
        self,
        op: eqx.Module,
        max_events: int,
        max_candidates: int | None,
        **kwargs: Any,
    ) -> None:
        self._max_candidates = max_candidates
        if isinstance(self.mu, _IppOp):
            # positive by construction, and not an array that NumPyro can compare
            self.arg_constraints = {
                k: v for k, v in type(self).arg_constraints.items() if k != "mu"
            }
        super().__init__(op, max_events, **kwargs)

    def _draw(self, key: PRNGKeyArray) -> tuple[Array, ...]:
        return self._op.sample(key, self._max_events, self._max_candidates)


class ExponentialHawkes(_Hawkes):
    """NumPyro wrapper for an exponential-kernel Hawkes process.

    Args:
        mu: Baseline rate, or an `InhomogeneousPoissonProcess` (this layer's or the
            operator) whose intensity is a background that moves.
        alpha: Excitation amplitude.
        beta: Excitation decay.
        observation_window: Window length.
        max_events: Static buffer for sampling.
        max_candidates: Proposals of the sampler, ``4 * max_events`` by default. For
            a background with a high, short peak it has to be well above
            ``lambda_max`` times the window, or a draw stops early.
    """

    arg_constraints = {
        "mu": constraints.positive,
        "alpha": constraints.nonnegative,
        "beta": constraints.positive,
        "observation_window": constraints.positive,
    }

    def __init__(
        self,
        mu: ArrayLike | _IppOp | InhomogeneousPoissonProcess,
        alpha: ArrayLike,
        beta: ArrayLike,
        observation_window: ArrayLike,
        max_events: int = 1024,
        *,
        max_candidates: int | None = None,
        validate_args: bool | None = None,
    ) -> None:
        self.mu, mu_shape = _background(mu)
        self.alpha = jnp.asarray(alpha)
        self.beta = jnp.asarray(beta)
        self.observation_window = jnp.asarray(observation_window)
        op = _ExpOp(self.mu, self.alpha, self.beta, self.observation_window)
        batch_shape = jnp.broadcast_shapes(
            mu_shape,
            self.alpha.shape,
            self.beta.shape,
            self.observation_window.shape,
        )
        super().__init__(
            op,
            max_events,
            max_candidates,
            batch_shape=batch_shape,
            validate_args=validate_args,
        )


class GeneralHawkesProcess(_Hawkes):
    """NumPyro wrapper for a general-kernel Hawkes process.

    See :class:`~pyrox_xtreme.point_processes.operators.GeneralHawkesProcess`
    for the kernel protocol, a background that moves, and sampling details.
    """

    arg_constraints = {
        "mu": constraints.positive,
        "observation_window": constraints.positive,
    }

    def __init__(
        self,
        mu: ArrayLike | _IppOp | InhomogeneousPoissonProcess,
        kernel: eqx.Module,
        observation_window: ArrayLike,
        max_events: int = 1024,
        n_integration_points: int = 100,
        max_kernel_value: ArrayLike | None = None,
        *,
        max_candidates: int | None = None,
        validate_args: bool | None = None,
    ) -> None:
        self.mu, mu_shape = _background(mu)
        self.observation_window = jnp.asarray(observation_window)
        op = _GeneralOp(
            self.mu,
            kernel,
            self.observation_window,
            n_integration_points=n_integration_points,
            max_kernel_value=max_kernel_value,
        )
        batch_shape = jnp.broadcast_shapes(mu_shape, self.observation_window.shape)
        super().__init__(
            op,
            max_events,
            max_candidates,
            batch_shape=batch_shape,
            validate_args=validate_args,
        )
