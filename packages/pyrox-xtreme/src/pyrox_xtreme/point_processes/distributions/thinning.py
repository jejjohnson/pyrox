"""NumPyro ``Distribution`` wrapper for a thinned temporal point process."""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float

from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes.distributions._base import _PointProcess
from pyrox_xtreme.point_processes.operators.thinning import (
    ThinningProcess as _ThinningOp,
)


class ThinningProcess(_PointProcess):
    """NumPyro wrapper for a thinned TPP.

    .. warning::
        For history-dependent bases (Hawkes, renewal) ``log_prob`` is a
        *pseudo-likelihood* — the base intensity is conditioned on
        retained events only, while sampling thins a full latent
        realisation. Exact for Poisson-family bases; see the operator
        module docstring
        (:mod:`pyrox_xtreme.point_processes.operators.thinning`).

    Args:
        base: Base temporal operator.
        retention_fn: ``(t, history, proposed_mark=None) -> p`` callable.
        observation_window: Window length. Defaults to the base's.
        max_events: Static buffer size.
        n_integration_points: Trapezoid grid size for the retention
            compensator.
        mean_retention_fn: Optional ``(t, history) -> p̄``, the retention
            averaged over the marks at ``t``. Pass it for a mark-dependent
            retention, whose compensator otherwise sees ``proposed_mark=None``.

    A draw, and the value of `log_prob`, is ``(times, mask)`` for an unmarked base
    and ``(times, mask, marks)`` for a marked one.
    """

    _marks = (False, True)

    def __init__(
        self,
        base: eqx.Module,
        retention_fn: Callable[..., Array],
        observation_window: ArrayLike | None = None,
        max_events: int = 1024,
        n_integration_points: int = 100,
        *,
        mean_retention_fn: Callable[[Array, EventHistory], Array] | None = None,
        validate_args: bool | None = None,
    ) -> None:
        op = _ThinningOp(
            base,
            retention_fn,
            observation_window=observation_window,
            n_integration_points=n_integration_points,
        )
        self.observation_window = jnp.asarray(op.observation_window)
        self._mean_retention_fn = mean_retention_fn
        super().__init__(
            op,
            max_events,
            batch_shape=self.observation_window.shape,
            validate_args=validate_args,
        )

    def _value(self, draw: tuple[Array, ...]) -> tuple[Array, ...]:
        # The operator ends its draw with the marks of a marked base, and with the
        # scalar number of events otherwise
        last = jnp.asarray(draw[-1])
        if last.ndim == 0 and jnp.issubdtype(last.dtype, jnp.integer):
            return tuple(draw[:-1])
        return tuple(draw)

    def _log_prob(
        self,
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
        marks: Float[Array, ...] | None = None,
    ) -> Float[Array, ...]:
        return self._op.log_prob(
            event_times, mask, marks=marks, mean_retention_fn=self._mean_retention_fn
        )
