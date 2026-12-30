"""The mean method that the Markov GP priors share."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float


class _MeanFunction(eqx.Module):
    """A prior over time with a ``mean_fn`` field, zero when it is ``None``."""

    if TYPE_CHECKING:  # a field of each prior, in its own order

        @property
        def mean_fn(self) -> Callable[[Any], Array] | None: ...

    def mean(self, times: Float[Array, " N"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``times``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros_like(times)
        return self.mean_fn(times)
