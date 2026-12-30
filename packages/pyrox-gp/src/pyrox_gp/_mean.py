"""The mean method that the GP priors share."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array, Float


class _MeanFunction(eqx.Module):
    """A prior with a ``mean_fn`` field, zero when it is ``None``."""

    if TYPE_CHECKING:  # a field of each prior, in its own order

        @property
        def mean_fn(self) -> Callable[[Any], Array] | None: ...

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros(X.shape[0], dtype=X.dtype)
        return self.mean_fn(X)


class _MultiOutputMeanFunction(eqx.Module):
    """`_MeanFunction` for a prior over ``num_outputs`` outputs."""

    if TYPE_CHECKING:

        @property
        def mean_fn(self) -> Callable[[Any], Array] | None: ...
        @property
        def num_outputs(self) -> int: ...

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, "N P"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros((X.shape[0], self.num_outputs), dtype=X.dtype)
        return self.mean_fn(X)
