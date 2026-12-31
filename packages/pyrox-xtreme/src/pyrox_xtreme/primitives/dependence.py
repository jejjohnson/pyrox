"""How much the extremes of two sites happen together, from the ranks alone.

The two measures of Coles, Heffernan and Tawn (1999) for a pair of sites:
:math:`\\chi(q)`, whether the largest values are shared, and
:math:`\\bar\\chi(q)`, how fast the sharing fades when they are not. Neither
depends on the law of a site, only on its ranks.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


def _ranks(x: Float[Array, " N"], seen: Bool[Array, " N"]) -> Float[Array, " N"]:
    """Average ranks from 1 of the observed values; the others get rank 0."""
    ordered = jnp.sort(jnp.where(seen, x, jnp.inf))
    below = jnp.searchsorted(ordered, x, side="left")
    up_to = jnp.minimum(jnp.searchsorted(ordered, x, side="right"), jnp.sum(seen))
    return jnp.where(seen, 0.5 * (below + up_to + 1), 0.0)


def _pair(
    x: Float[Array, " N"],
    y: Float[Array, " N"],
    seen: Bool[Array, " N"],
    q: Float[Array, " Q"],
) -> tuple[Float[Array, " Q"], Float[Array, " Q"]]:
    """χ(q) and χ̄(q) of one pair, from the rows where both are observed."""
    n = jnp.sum(seen)
    level = q[:, None] * (n + 1)
    over_x = seen & (_ranks(x, seen) > level)
    over_y = seen & (_ranks(y, seen) > level)

    def share(rows: Bool[Array, "Q N"]) -> Float[Array, " Q"]:
        return jnp.sum(rows, axis=1) / n

    px, py = share(over_x), share(over_y)
    # C(q, q), and C̄(q, q)
    neither = share(seen & ~over_x & ~over_y)
    both = share(over_x & over_y)

    # The shares px and py are 1 - q up to one row (and up to ties), and with
    # them a site has χ = χ̄ = 1 with itself at every level.
    chi = 2.0 - 2.0 * jnp.log(neither) / (jnp.log1p(-px) + jnp.log1p(-py))
    chi_bar = (jnp.log(px) + jnp.log(py)) / jnp.log(both) - 1.0
    # without a joint exceedance log C̄ = -∞, and χ̄ is at its lower end
    chi_bar = jnp.where(both > 0.0, chi_bar, -1.0)
    # every row above the level at both sites: log C̄ = 0, the limit q → 0
    usable = (px > 0.0) & (py > 0.0) & (px < 1.0) & (py < 1.0)
    return jnp.where(usable, chi, jnp.nan), jnp.where(usable, chi_bar, jnp.nan)


def tail_dependence(
    x: Float[Array, "N S"],
    q: Float[Array, " Q"],
    *,
    mask: Bool[Array, "N S"] | None = None,
) -> tuple[Float[Array, "Q S S"], Float[Array, "Q S S"]]:
    r"""The tail-dependence measures χ(q) and χ̄(q) of every pair of sites.

    With :math:`U` and :math:`V` the ranks of two sites on the uniform scale,
    :math:`C(q, q) = P(U \le q, V \le q)` and
    :math:`\bar C(q, q) = P(U > q, V > q)`,

    .. math::
        \chi(q) = 2 - \frac{\log C(q, q)}{\log q}, \qquad
        \bar\chi(q) = \frac{2 \log(1 - q)}{\log \bar C(q, q)} - 1.

    For q near 1, χ(q) is about :math:`P(V > q \mid U > q)`. The extremes are
    asymptotically dependent when χ(q) stays above 0 as q → 1 (then
    χ̄(q) → 1), and asymptotically independent when χ(q) → 0; then the limit
    of χ̄(q) says how much is left. A Gaussian copula with correlation ρ < 1
    has χ = 0 and χ̄ = ρ, a Gumbel copula with parameter θ has
    :math:`\chi = 2 - 2^{1/\theta}`.

    Args:
        x: ``N`` joint observations at ``S`` sites. A ``NaN`` is a value that
            was not observed.
        q: The levels, each in (0, 1), e.g. ``[0.9, 0.95, 0.99]``.
        mask: ``False`` where there is no observation.

    Returns:
        χ(q) and χ̄(q), each symmetric in the sites and 1 on the diagonal. A
        pair uses the rows where both of its sites are observed, with
        :math:`U = \mathrm{rank}/(n + 1)` and the average rank for ties.
        χ̄(q) is -1 when no row has both sites above the level, which at a
        high level usually means that there are too few rows. Both are ``NaN``
        when one of the sites has no row above the level, or no other row.
        χ(q) is ``-inf`` when no row has both sites below the level, which
        takes a low level and sites that go opposite ways.

    Note:
        For a range, draw whole blocks of rows again (years, say, so that a
        heatwave stays in one piece) and call the function on each draw:
        ``jax.lax.map(lambda rows: tail_dependence(x[rows], q), draws)``.

    References:
        Coles, S., Heffernan, J. and Tawn, J. (1999). Dependence measures for
        extreme value analyses. *Extremes* 2, 339-365.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.primitives import tail_dependence
        >>> day = jnp.arange(99.0)
        >>> chi, chi_bar = tail_dependence(
        ...     jnp.stack([day, day**2, -day], axis=1), jnp.array([0.9])
        ... )
        >>> [round(float(c), 2) for c in chi[0, 0]]  # itself, a copy, the opposite
        [1.0, 1.0, -0.11]
        >>> chi_bar[0, 0].tolist()
        [1.0, 1.0, -1.0]
    """
    x = jnp.asarray(x)
    x = x.astype(jnp.result_type(x, float))
    q = jnp.atleast_1d(jnp.asarray(q, dtype=x.dtype))
    seen = ~jnp.isnan(x) if mask is None else jnp.asarray(mask) & ~jnp.isnan(x)
    x = jnp.where(seen, x, 0.0)

    def with_all(site: tuple[Array, Array]) -> tuple[Array, Array]:
        value, there = site
        return jax.vmap(lambda y, too: _pair(value, y, there & too, q))(x.T, seen.T)

    # One site against all at a time, so that memory grows with S and not S².
    chi, chi_bar = jax.lax.map(with_all, (x.T, seen.T))
    return jnp.moveaxis(chi, -1, 0), jnp.moveaxis(chi_bar, -1, 0)
