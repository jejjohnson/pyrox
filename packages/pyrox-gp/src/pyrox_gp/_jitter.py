"""The default jitter of the priors, one rule for all of them."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


def resolve_jitter(
    jitter: float | Float[Array, ""] | None, diagonal: Float[Array, " N"]
) -> Float[Array, ""]:
    r"""The number a prior adds to the diagonal of its kernel matrix.

    $$
    \text{jitter} = c \cdot \tfrac{1}{N} \sum_n K_{nn}, \qquad
      c = 10^{-4} \text{ in float32}, \; 10^{-6} \text{ in float64}
    $$

    Rounding errors in $K$ grow with the precision of the dtype and with the
    variance of the kernel, and so does the jitter that hides them. A diagonal of
    zeros, such as that of a `Linear` kernel at the origin, has no scale and takes
    $c$ itself. An explicit ``jitter`` is used as it is.

    Args:
        jitter: The prior's field; ``None`` for the default.
        diagonal: The diagonal of the kernel matrix, before any noise.

    Returns:
        The jitter, a scalar in the dtype of ``diagonal``.
    """
    diagonal = jnp.asarray(diagonal)
    if jitter is not None:
        return jnp.asarray(jitter, diagonal.dtype)
    unit = 1e-6 if jnp.finfo(diagonal.dtype).bits >= 64 else 1e-4
    scale = jnp.mean(diagonal)
    return unit * jnp.where(scale > 0, scale, 1.0)
