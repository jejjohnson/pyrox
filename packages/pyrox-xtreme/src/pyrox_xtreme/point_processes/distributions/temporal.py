"""NumPyro ``Distribution`` wrappers around the temporal PP operators.

These are thin shims: every meaningful computation lives in the
operator layer (``pyrox_xtreme.point_processes.operators.temporal``). The
wrappers exist so these processes can appear inside a NumPyro model as
first-class priors / likelihoods without the user having to touch
``factor`` sites by hand.

Shape conventions:
    * ``batch_shape`` matches the broadcast shape of the scalar
      parameters (``rate``, ``observation_window``).
    * ``event_shape`` is empty — samples are variable-length
      sequences, and we deliberately return them as a ``(times, mask)``
      PyTree. NumPyro's validate_sample machinery does not support
      variable-length events; `log_prob` checks the tuple instead.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from numpyro.distributions import constraints

from pyrox_xtreme._rng import check_prng_key
from pyrox_xtreme.point_processes.distributions._base import _event_count, _PointProcess
from pyrox_xtreme.point_processes.operators.temporal import (
    HomogeneousPoissonProcess as _HppOp,
    InhomogeneousPoissonProcess as _IppOp,
)


class HomogeneousPoissonProcess(_PointProcess):
    """NumPyro wrapper for a homogeneous temporal Poisson process.

    Args:
        rate: Intensity ``λ > 0``.
        observation_window: Window length ``T > 0``.
        max_events: Static buffer size for ``sample``.
        validate_args: Forwarded to ``numpyro.distributions.Distribution``.

    `log_prob` takes ``(times, mask)`` or ``(times, n_events)``.
    """

    arg_constraints = {
        "rate": constraints.positive,
        "observation_window": constraints.positive,
    }
    _counts = True

    def __init__(
        self,
        rate: ArrayLike,
        observation_window: ArrayLike,
        max_events: int = 512,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.rate = jnp.asarray(rate)
        self.observation_window = jnp.asarray(observation_window)
        op = _HppOp(self.rate, self.observation_window)
        batch_shape = jnp.broadcast_shapes(
            self.rate.shape, self.observation_window.shape
        )
        super().__init__(
            op, max_events, batch_shape=batch_shape, validate_args=validate_args
        )

    def sample(
        self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()
    ) -> tuple[Float[Array, ...], Bool[Array, ...]]:
        """Return ``(times, mask)``, with any ``sample_shape`` in front."""
        check_prng_key(key)
        times, mask, _ = self._op.sample(key, self.max_events, sample_shape)
        return times, mask

    def _log_prob(
        self,
        event_times: Float[Array, ...],
        counts_or_mask: Bool[Array, ...] | Int[Array, ...],
    ) -> Float[Array, ...]:
        # The times of an HPP drop out of the likelihood
        return self._op.log_prob(_event_count(counts_or_mask))


class InhomogeneousPoissonProcess(_PointProcess):
    """NumPyro wrapper for an inhomogeneous temporal Poisson process.

    Args:
        log_intensity_fn: Callable returning ``log λ(t)``.
        observation_window: Window length.
        integrated_intensity: :math:`\\Lambda(T)`. If ``None``, computed
            by quadrature at every ``log_prob`` call.
        lambda_max: Upper bound on :math:`\\lambda(t)`. Required for
            ``sample``.
        max_candidates: Static buffer for thinning.
        n_integration_points: Quadrature nodes.
        validate_args: Forwarded to ``numpyro.distributions.Distribution``.
    """

    arg_constraints = {
        "observation_window": constraints.positive,
    }

    def __init__(
        self,
        log_intensity_fn: Callable[[Array], Array],
        observation_window: ArrayLike,
        integrated_intensity: ArrayLike | None = None,
        lambda_max: ArrayLike | None = None,
        max_candidates: int = 1024,
        n_integration_points: int = 100,
        *,
        validate_args: bool | None = None,
    ) -> None:
        self.observation_window = jnp.asarray(observation_window)
        op = _IppOp(
            log_intensity_fn,
            self.observation_window,
            integrated_intensity=integrated_intensity,
            lambda_max=lambda_max,
            n_integration_points=n_integration_points,
        )
        batch_shape = self.observation_window.shape
        super().__init__(
            op, max_candidates, batch_shape=batch_shape, validate_args=validate_args
        )

    @property
    def max_candidates(self) -> int:
        return self.max_events
