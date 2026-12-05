"""The retention protocol of ``ThinningProcess``, and composition by product.

A retention is a callable ``(t, history=None, proposed_mark=None) -> p``
returning the probability ``p ∈ [0, 1]`` that an event at ``t`` (with mark
``proposed_mark``, given the observed ``history``) is kept.
:class:`~pyrox_xtreme.point_processes.operators.ThinningProcess` has always
accepted any such callable; :class:`AbstractRetention` makes the protocol
explicit so that independent observation stages compose by product,
``retention = schedule * detection``, since keeping an event requires
passing every stage.

Factors of a product may be other retentions, plain callables with the
retention signature (a probability of detection written as
``lambda t, h=None, q=None: pod(q)``), or constants. A retention that is
piecewise constant in time reports where it jumps through
:meth:`AbstractRetention.breakpoints`, and a product reports the union of
its factors' breakpoints, so quadratures over time (the MMPP forward
filter) can place nodes on them.
"""

from __future__ import annotations

import abc
from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Float

from pyrox_xtreme.point_processes._history import EventHistory


class AbstractRetention(eqx.Module):
    """A retention probability ``p(t | H, m) ∈ [0, 1]`` that composes by product.

    Subclasses implement ``__call__``; ``history`` and ``proposed_mark``
    default to ``None`` so a retention that depends on time only can be
    called as ``retention(t)``.

    Examples:
        >>> schedule = ScheduleRetention(times, cloud, event_duration=0.25)
        >>> observed = ThinningProcess(
        ...     source, retention_fn=schedule * (lambda t, h=None, q=None: pod(q))
        ... )
    """

    @abc.abstractmethod
    def __call__(
        self,
        t: Float[Array, ...],
        history: EventHistory | None = None,
        proposed_mark: Float[Array, ...] | None = None,
    ) -> Float[Array, ...]:
        """Retention probability at ``t``."""

    def breakpoints(self) -> Float[Array, " B"]:
        """Times at which the retention jumps (empty unless piecewise constant)."""
        return jnp.zeros((0,))

    def __mul__(self, other: object) -> ProductRetention:
        return ProductRetention((self, other))

    def __rmul__(self, other: object) -> ProductRetention:
        return ProductRetention((other, self))


class ProductRetention(AbstractRetention):
    """Retention of independent stages: ``p(t | H, m) = ∏ⱼ pⱼ(t | H, m)``.

    Attributes:
        factors: Retentions, retention-signature callables or constants.
    """

    factors: tuple[AbstractRetention | Callable[..., Array] | Array, ...]

    def __init__(
        self, factors: tuple[AbstractRetention | Callable[..., Array] | ArrayLike, ...]
    ) -> None:
        flat: list[AbstractRetention | Callable[..., Array] | Array] = []
        for factor in factors:
            if isinstance(factor, ProductRetention):
                flat.extend(factor.factors)
            elif callable(factor):
                flat.append(factor)
            else:
                flat.append(jnp.asarray(factor))
        self.factors = tuple(flat)

    def __call__(
        self,
        t: Float[Array, ...],
        history: EventHistory | None = None,
        proposed_mark: Float[Array, ...] | None = None,
    ) -> Float[Array, ...]:
        """Product of the factors, each called with ``(t, history, proposed_mark)``."""
        p: Float[Array, ...] | float = 1.0
        for factor in self.factors:
            if isinstance(factor, jax.Array):
                p = p * factor
            else:
                p = p * factor(t, history, proposed_mark)
        return jnp.broadcast_to(p, jnp.shape(t)) if jnp.ndim(p) == 0 else p

    def breakpoints(self) -> Float[Array, " B"]:
        """Union (concatenation) of the factors' breakpoints."""
        parts = [
            factor.breakpoints()
            for factor in self.factors
            if isinstance(factor, AbstractRetention)
        ]
        if not parts:
            return jnp.zeros((0,))
        return jnp.concatenate(parts)
