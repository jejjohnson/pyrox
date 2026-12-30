"""What the NumPyro wrappers of the point processes share.

A wrapper holds the operator that computes, the size of the padded buffer of a draw,
and NumPyro's bookkeeping. A subclass adds its constructor, its ``arg_constraints``
and, where its events aren't ``(times, mask)``, their layout.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import numpyro.distributions as dist
from jax.typing import ArrayLike
from jaxtyping import Array, Float, Int, PRNGKeyArray
from numpyro.distributions import constraints

from pyrox_xtreme._rng import check_prng_key


def _event_count(counts_or_mask: ArrayLike) -> Int[Array, ...]:
    """The number of events, from a boolean mask or from the count itself.

    A count passes through, so one above the buffer size keeps its value.
    """
    counts_or_mask = jnp.asarray(counts_or_mask)
    if counts_or_mask.dtype == jnp.bool_:
        return jnp.sum(counts_or_mask, axis=-1)
    return counts_or_mask


class _PointProcess(dist.Distribution):
    """A NumPyro distribution over point patterns, computed by an operator.

    A draw is a tuple of padded arrays, ``(*coordinates, mask)`` or
    ``(*coordinates, mask, marks)``, and `log_prob` takes the same tuple.

    Args:
        op: The operator, with ``sample(key, size)`` and ``log_prob(*value)``.
        max_events: Number of slots in the padded buffer of a draw.
        batch_shape: Broadcast shape of the parameters.
        validate_args: Forwarded to ``numpyro.distributions.Distribution``. When true,
            `log_prob` also refuses arrays whose numbers of slots differ.
    """

    arg_constraints: dict[str, Any] = {}
    # A draw is a tuple of arrays, not a vector in ℝⁿ
    support = constraints.dependent
    reparametrized_params: list[str] = []

    # The axis over the events in each coordinate array: -1 for times (..., n)
    # and -2 for locations (..., n, d)
    _event_axes: tuple[int, ...] = (-1,)
    # Whether a value may, or must, end with marks
    _marks: tuple[bool, ...] = (False,)
    # Whether the likelihood needs only the number of events, so that a value may
    # hold a count in place of the mask
    _counts: bool = False

    def __init__(
        self,
        op: eqx.Module,
        max_events: int,
        *,
        batch_shape: tuple[int, ...] = (),
        validate_args: bool | None = None,
    ) -> None:
        self._op = op
        self._max_events = int(max_events)
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def _scalar(self, name: str, value: ArrayLike) -> Float[Array, ""]:
        """``value`` as an array, refused unless it is a scalar."""
        value = jnp.asarray(value)
        if value.shape != ():
            raise ValueError(
                f"{type(self).__name__} distribution requires a scalar `{name}`; "
                f"got shape {value.shape}. Its draws have a variable length and "
                f"are not batch-safe here: vmap over `{name}` at the operator layer "
                f"(`pyrox_xtreme.point_processes.operators.{type(self).__name__}`)."
            )
        return value

    @property
    def max_events(self) -> int:
        """Number of slots in the padded buffer of a draw."""
        return self._max_events

    def sample(
        self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()
    ) -> tuple[Array, ...]:
        """Draw one padded pattern, in the layout that `log_prob` takes.

        Args:
            key: PRNG key.
            sample_shape: Only ``()``.

        Returns:
            ``(*coordinates, mask)``, or ``(*coordinates, mask, marks)`` for a marked
            process. The number of events is ``mask.sum(axis=-1)``.
        """
        check_prng_key(key)
        if sample_shape != ():
            raise NotImplementedError(
                f"{type(self).__name__} distribution supports sample_shape=() only; "
                "vmap over PRNG keys at the operator layer for batched draws."
            )
        return self._value(self._draw(key))

    def _draw(self, key: PRNGKeyArray) -> tuple[Array, ...]:
        """The operator's draw, with the count that ends it."""
        return self._op.sample(key, self._max_events)

    def _value(self, draw: tuple[Array, ...]) -> tuple[Array, ...]:
        """An operator's draw without the count that ends it, if one does."""
        return draw if self._marks == (True,) else draw[:-1]

    def log_prob(self, value: tuple[Array, ...]) -> Float[Array, ...]:
        """Log-likelihood of one pattern.

        Args:
            value: The tuple that `sample` returns.

        Returns:
            The log-likelihood, over the batch dimensions.
        """
        self._check_length(value)
        if self._validate_args:
            self._check_slots(value)
        return self._log_prob(*value)

    def _log_prob(self, *value: Array) -> Float[Array, ...]:
        return self._op.log_prob(*value)

    def _check_length(self, value: tuple[Array, ...]) -> None:
        lengths = [len(self._event_axes) + 1 + marks for marks in self._marks]
        if len(value) not in lengths:
            raise ValueError(
                f"{type(self).__name__} takes a tuple of "
                f"{' or '.join(map(str, lengths))} arrays, as `sample` returns it; "
                f"got {len(value)}."
            )

    def _check_slots(self, value: tuple[Array, ...]) -> None:
        if self._counts:
            return  # the coordinates don't enter the likelihood
        n_coordinates = len(self._event_axes)
        mask = jnp.asarray(value[n_coordinates])
        slots = mask.shape[-1:]
        if slots in ((), (1,)):
            return  # one flag for every slot
        for coordinate, axis in zip(value, self._event_axes, strict=False):
            shape = jnp.shape(coordinate)
            if shape[len(shape) + axis : len(shape) + axis + 1] != slots:
                raise ValueError(
                    f"{type(self).__name__}: a mask of shape {mask.shape} needs one "
                    f"event per slot, on axis {axis}; got an array of shape {shape}."
                )
        marks = value[-1] if len(value) > n_coordinates + 1 else None
        # (..., n) or (..., n, k)
        if marks is not None and slots[0] not in jnp.shape(marks)[-2:]:
            raise ValueError(
                f"{type(self).__name__}: a mask of shape {mask.shape} needs one mark "
                f"per slot; got marks of shape {jnp.shape(marks)}."
            )

    def _validate_sample(self, value: tuple[Array, ...]) -> None:
        # NumPyro's check is for one array; `log_prob` has its own for the tuple
        return None


class _SpatialPointProcess(_PointProcess):
    """A `_PointProcess` whose events have a location, ``(locations, mask)``."""

    _event_axes = (-2,)

    @property
    def n_dims(self) -> int:
        """Number of spatial dimensions."""
        return self._op.n_dims


class _SpatioTemporalPointProcess(_SpatialPointProcess):
    """A `_PointProcess` with a place and a time, ``(locations, times, mask)``."""

    _event_axes = (-2, -1)
