"""NumPyro ``Distribution`` wrappers for Hawkes temporal point processes."""

from __future__ import annotations

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from numpyro.distributions import constraints

from pyrox_xtreme.point_processes.distributions._base import _PointProcess
from pyrox_xtreme.point_processes.operators.hawkes import (
    ExponentialHawkes as _ExpOp,
    GeneralHawkesProcess as _GeneralOp,
)


class ExponentialHawkes(_PointProcess):
    """NumPyro wrapper for an exponential-kernel Hawkes process.

    Args:
        mu: Baseline rate.
        alpha: Excitation amplitude.
        beta: Excitation decay.
        observation_window: Window length.
        max_events: Static buffer for sampling.
    """

    arg_constraints = {
        "mu": constraints.positive,
        "alpha": constraints.nonnegative,
        "beta": constraints.positive,
        "observation_window": constraints.positive,
    }

    def __init__(
        self,
        mu: ArrayLike,
        alpha: ArrayLike,
        beta: ArrayLike,
        observation_window: ArrayLike,
        max_events: int = 1024,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.mu = jnp.asarray(mu)
        self.alpha = jnp.asarray(alpha)
        self.beta = jnp.asarray(beta)
        self.observation_window = jnp.asarray(observation_window)
        op = _ExpOp(self.mu, self.alpha, self.beta, self.observation_window)
        batch_shape = jnp.broadcast_shapes(
            self.mu.shape,
            self.alpha.shape,
            self.beta.shape,
            self.observation_window.shape,
        )
        super().__init__(
            op, max_events, batch_shape=batch_shape, validate_args=validate_args
        )


class GeneralHawkesProcess(_PointProcess):
    """NumPyro wrapper for a general-kernel Hawkes process.

    See :class:`~pyrox_xtreme.point_processes.operators.GeneralHawkesProcess`
    for the kernel protocol and sampling details.
    """

    arg_constraints = {
        "mu": constraints.positive,
        "observation_window": constraints.positive,
    }

    def __init__(
        self,
        mu: ArrayLike,
        kernel: eqx.Module,
        observation_window: ArrayLike,
        max_events: int = 1024,
        n_integration_points: int = 100,
        max_kernel_value: ArrayLike | None = None,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.mu = jnp.asarray(mu)
        self.observation_window = jnp.asarray(observation_window)
        op = _GeneralOp(
            self.mu,
            kernel,
            self.observation_window,
            n_integration_points=n_integration_points,
            max_kernel_value=max_kernel_value,
        )
        batch_shape = jnp.broadcast_shapes(self.mu.shape, self.observation_window.shape)
        super().__init__(
            op, max_events, batch_shape=batch_shape, validate_args=validate_args
        )
