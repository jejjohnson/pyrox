r"""Missing readings in an exact GP, with arrays of a fixed shape.

With $m_n = 1$ for a reading that exists, $\mathbf{M} = \mathrm{diag}(\mathbf{m})$
and $N_\text{obs} = \sum_n m_n$, the system and the residual become

$$
\tilde{\boldsymbol{\Sigma}}_y = \mathbf{M} \boldsymbol{\Sigma}_y \mathbf{M}
  + (\mathbf{I} - \mathbf{M}), \qquad
\tilde{\mathbf{r}} = \mathbf{M} (\mathbf{y} - \boldsymbol{\mu}_X) .
$$

A missing reading is then a row of the identity with a zero residual. It adds
nothing to the quadratic term or to the log-determinant, so every result is that
of the model without the row, up to the $N_\text{obs}$ in the constant of the
log-density.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from pyrox_gp._jitter import resolve_jitter


# what a standard normal at zero takes off a log-density
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def check_mask(
    mask: Bool[Array, ...] | None, shape: tuple[int, ...]
) -> Bool[Array, ...] | None:
    """``mask`` as an array, refused unless it is boolean and of shape ``shape``."""
    if mask is None:
        return None
    mask = jnp.asarray(mask)
    if mask.dtype != jnp.bool_:
        raise ValueError(
            f"mask must be boolean, True where a reading exists; got {mask.dtype}."
        )
    if mask.shape != shape:
        raise ValueError(f"mask must have the shape {shape}, got {mask.shape}.")
    return mask


def keep_observed(
    values: Float[Array, "... N"], mask: Bool[Array, " N"] | None
) -> Float[Array, "... N"]:
    """Zeros in the missing entries of the last axis, also where they hold NaN."""
    if mask is None:
        return values
    return jnp.where(mask, values, 0.0)


def observed_jitter(
    jitter: float | Float[Array, ""] | None,
    diagonal: Float[Array, " N"],
    mask: Bool[Array, " N"] | None,
) -> Float[Array, ""]:
    """`pyrox_gp._jitter.resolve_jitter` with the mean over the observed rows."""
    if mask is None:
        return resolve_jitter(jitter, diagonal)
    # with no row observed there is nothing to regularise, and any scale does
    seen = mask | ~jnp.any(mask)
    mean = jnp.sum(keep_observed(diagonal, seen)) / jnp.sum(seen)
    return resolve_jitter(jitter, jnp.where(seen, diagonal, mean))


def noise_shift(
    jitter: float | Float[Array, ""] | None,
    diagonal: Float[Array, " N"],
    noise_var: Float[Array, ""] | Float[Array, " N"],
    mask: Bool[Array, " N"] | None,
) -> Float[Array, ""] | Float[Array, " N"]:
    """What goes on the diagonal of ``M K M``: jitter plus noise, or 1 if missing.

    Args:
        jitter: The prior's field, see `pyrox_gp._jitter.resolve_jitter`. Its
            default follows the mean of ``diagonal`` over the observed rows.
        diagonal: The diagonal of the kernel matrix.
        noise_var: One noise variance, or one per reading; not read where the
            reading is missing.
        mask: ``True`` where a reading exists, or ``None``.

    Returns:
        The shift, one per reading when there is a mask.
    """
    scale = observed_jitter(jitter, diagonal, mask)
    if mask is None:
        return scale + noise_var
    return jnp.where(mask, scale + jnp.where(mask, noise_var, 0.0), 1.0)


def missing_constant(
    mask: Bool[Array, ...] | None, dtype: jnp.dtype
) -> Float[Array, ""]:
    r"""$\tfrac{1}{2} (N - N_\text{obs}) \log 2 \pi$, to add to an N-row log-density."""
    if mask is None:
        return jnp.zeros((), dtype)
    missing = jnp.sum(~mask).astype(dtype)
    return HALF_LOG_2PI * missing
