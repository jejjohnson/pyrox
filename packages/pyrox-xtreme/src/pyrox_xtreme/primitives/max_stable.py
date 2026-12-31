"""Max-stable processes for maxima at many sites: Schlather and Brown–Resnick.

The yearly maxima of a field, each site brought to the unit Fréchet law
:math:`P(Z \\le z) = e^{-1/z}`, have for two sites the law

.. math:: P(Z_1 \\le z_1, Z_2 \\le z_2) = \\exp\\{-V(z_1, z_2)\\}.

The exponent :math:`V` depends on the two sites through one number: the
correlation :math:`\\rho(h)` of the Schlather model or the variogram
:math:`\\gamma(h)` of the Brown–Resnick model. The joint density of more than a
few sites is out of reach, so the likelihood here adds up the densities of the
pairs.
"""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
import numpy as np
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm
from jaxtyping import Array, Bool, Float

from pyrox_xtreme.primitives._common import (
    clamped_standardize,
    log1p_over_x,
    safe_exp_neg_density,
)


MaxStableModel = Literal["schlather", "brown_resnick"]


def _half_width(variogram: Float[Array, ...]) -> Array:
    """a = √γ, kept above 0 so that a pair at distance 0 has the limit a → 0."""
    variogram = jnp.asarray(variogram)
    tiny = jnp.finfo(jnp.result_type(variogram, float)).tiny
    return jnp.sqrt(jnp.where(variogram > tiny, variogram, tiny))


def schlather_exponent(
    z1: Float[Array, ...], z2: Float[Array, ...], correlation: Float[Array, ...]
) -> Float[Array, ...]:
    r"""The exponent V(z₁, z₂) of a pair in Schlather's model.

    .. math:: V = \frac12 \left(\frac{1}{z_1} + \frac{1}{z_2}\right)
        \left(1 + \sqrt{1 - \frac{2 (\rho + 1) z_1 z_2}{(z_1 + z_2)^2}}\right)

    The maxima are those of storms whose shape is a Gaussian random field with
    correlation :math:`\rho(h)`. With a correlation that falls to 0, two sites
    stay dependent however far apart they are, with an extremal coefficient of
    :math:`1 + \sqrt{1/2} \approx 1.71`.

    Args:
        z1: The first site's value on the unit Fréchet scale, > 0.
        z2: The second site's, broadcastable against ``z1``.
        correlation: ρ(h) in [-1, 1] at the distance of the two sites.

    Returns:
        ``V``, with ``P(Z₁ ≤ z₁, Z₂ ≤ z₂) = exp(-V)``.

    References:
        Schlather, M. (2002). Models for stationary max-stable random fields.
        *Extremes* 5, 33-44.

    Examples:
        >>> from pyrox_xtreme.primitives import schlather_exponent
        >>> round(float(schlather_exponent(1.0, 2.0, 1.0)), 5)  # one and the same
        1.0
        >>> float(schlather_exponent(1.0, 2.0, -1.0))  # independent: 1/z₁ + 1/z₂
        1.5
    """
    z1, z2 = jnp.asarray(z1), jnp.asarray(z2)
    # z₁z₂ / (z₁ + z₂)², at most 1/4, and 0 when one of them is infinite
    share = 1.0 / (2.0 + z1 / z2 + z2 / z1)
    inside = 1.0 - 2.0 * (correlation + 1.0) * share
    root = jnp.sqrt(jnp.where(inside > 0.0, inside, 1.0))
    return 0.5 * (1.0 / z1 + 1.0 / z2) * (1.0 + jnp.where(inside > 0.0, root, 0.0))


def brown_resnick_exponent(
    z1: Float[Array, ...], z2: Float[Array, ...], variogram: Float[Array, ...]
) -> Float[Array, ...]:
    r"""The exponent V(z₁, z₂) of a pair in the Brown–Resnick model.

    .. math:: V = \frac{1}{z_1} \Phi\left(\frac a2 + \frac1a \log\frac{z_2}{z_1}\right)
        + \frac{1}{z_2} \Phi\left(\frac a2 + \frac1a \log\frac{z_1}{z_2}\right),
        \qquad a = \sqrt{\gamma}

    The variogram is :math:`\gamma(h) = \operatorname{Var}[W(s + h) - W(s)]` of
    the Gaussian process :math:`W` behind the model. The usual choice is
    :math:`\gamma(h) = (h / \lambda)^\kappa` with :math:`0 < \kappa \le 2`; it
    grows without end, so sites far apart become independent.

    Args:
        z1: The first site's value on the unit Fréchet scale, > 0.
        z2: The second site's, broadcastable against ``z1``.
        variogram: γ(h) ≥ 0 at the distance of the two sites.

    Returns:
        ``V``, with ``P(Z₁ ≤ z₁, Z₂ ≤ z₂) = exp(-V)``.

    References:
        Kabluchko, Z., Schlather, M. and de Haan, L. (2009). Stationary
        max-stable fields associated to negative definite functions. *Annals of
        Probability* 37, 2042-2065.

    Examples:
        >>> from pyrox_xtreme.primitives import brown_resnick_exponent
        >>> float(brown_resnick_exponent(1.0, 2.0, 0.0))  # one and the same
        1.0
        >>> float(brown_resnick_exponent(1.0, 2.0, 1e6))  # independent: 1/z₁ + 1/z₂
        1.5
    """
    z1, z2 = jnp.asarray(z1), jnp.asarray(z2)
    a = _half_width(variogram)
    lead = (jnp.log(z2) - jnp.log(z1)) / a
    return norm.cdf(0.5 * a + lead) / z1 + norm.cdf(0.5 * a - lead) / z2


def extremal_coefficient(
    pair_param: Float[Array, ...], *, model: MaxStableModel
) -> Float[Array, ...]:
    r"""The extremal coefficient θ = V(1, 1) of a pair, between 1 and 2.

    .. math:: \theta_{\mathrm{Schlather}} = 1 + \sqrt{\frac{1 - \rho}{2}},
        \qquad \theta_{\mathrm{Brown-Resnick}} = 2 \Phi\left(\frac{\sqrt\gamma}{2}
        \right)

    Two sites are worth θ independent ones: the chance that neither passes the
    level that each stays below with probability p is :math:`p^\theta`. The tail
    dependence of the pair is :math:`\chi = 2 - \theta`.

    Args:
        pair_param: ρ(h) for ``"schlather"``, γ(h) for ``"brown_resnick"``.
        model: Which of the two models.

    Returns:
        θ, with the shape of ``pair_param``.

    Raises:
        ValueError: If ``model`` is neither of the two.

    Examples:
        >>> from pyrox_xtreme.primitives import extremal_coefficient
        >>> float(extremal_coefficient(-1.0, model="schlather"))
        2.0
        >>> float(extremal_coefficient(0.0, model="brown_resnick"))
        1.0
    """
    pair_param = jnp.asarray(pair_param)
    if model == "schlather":
        gap = 0.5 * (1.0 - pair_param)
        root = jnp.sqrt(jnp.where(gap > 0.0, gap, 1.0))
        return 1.0 + jnp.where(gap > 0.0, root, 0.0)
    if model == "brown_resnick":
        return 2.0 * norm.cdf(0.5 * _half_width(pair_param))
    raise ValueError(f"model must be 'schlather' or 'brown_resnick', got {model!r}")


def _schlather_pair(w1: Array, w2: Array, rho: Array) -> Array:
    """log f(w₁, w₂) of a pair on the Gumbel scale, w = log z."""
    # A correlation that rounds to 1 has no density: stay one step below it.
    rho = jnp.minimum(rho, 1.0 - jnp.finfo(jnp.result_type(rho, float)).eps)
    # In units of the larger of the two, so that no z = eʷ has to be formed.
    top = jnp.maximum(w1, w2)
    r1, r2 = jnp.exp(w1 - top), jnp.exp(w2 - top)
    # s² = z₁² + z₂² - 2ρ z₁z₂
    s = jnp.sqrt((r1 - r2) ** 2 + 2.0 * (1.0 - rho) * r1 * r2)
    exponent = 0.5 * (
        safe_exp_neg_density(w1)
        + safe_exp_neg_density(w2)
        + s * safe_exp_neg_density(w1 + w2 - top)
    )
    # z₁z₂ V₁V₂ = (1 + (z₂ - ρz₁)/s) (1 + (z₁ - ρz₂)/s) / (4 z₁z₂)
    small = jnp.finfo(s.dtype).tiny
    first = jnp.log(jnp.maximum(1.0 + (r2 - rho * r1) / s, small))
    second = jnp.log(jnp.maximum(1.0 + (r1 - rho * r2) / s, small))
    apart = first + second - jnp.log(4.0) - w1 - w2
    # -z₁z₂ V₁₂ = (1 - ρ²) z₁z₂ / (2 s³)
    together = (
        jnp.log(0.5 * (1.0 - rho) * (1.0 + rho))
        + (w1 + w2 - 2.0 * top)
        - 3.0 * jnp.log(s)
        - top
    )
    return jnp.logaddexp(apart, together) - exponent


def _brown_resnick_pair(w1: Array, w2: Array, variogram: Array) -> Array:
    """log f(w₁, w₂) of a pair on the Gumbel scale, w = log z."""
    a = _half_width(variogram)
    lead = (w2 - w1) / a
    cdf1, cdf2 = log_ndtr(0.5 * a + lead), log_ndtr(0.5 * a - lead)
    exponent = safe_exp_neg_density(w1 - cdf1) + safe_exp_neg_density(w2 - cdf2)
    # z₁z₂ V₁V₂ = Φ₁Φ₂ / (z₁z₂), and -z₁z₂ V₁₂ = φ₁ / (a z₁)
    apart = cdf1 + cdf2 - w1 - w2
    together = norm.logpdf(0.5 * a + lead) - jnp.log(a) - w1
    return jnp.logaddexp(apart, together) - exponent


def max_stable_pairwise_log_prob(
    y: Float[Array, "T S"],
    loc: Float[Array, "#T S"],
    scale: Float[Array, "#T S"],
    shape: Float[Array, "#T S"],
    pair_param: Float[Array, "S S"],
    *,
    model: MaxStableModel,
    pair_weights: Float[Array, "S S"] | None = None,
    mask: Bool[Array, "T S"] | None = None,
) -> Float[Array, ""]:
    r"""The pairwise log-likelihood of a max-stable process with GEV margins.

    Each value goes to the unit Fréchet scale,
    :math:`z = [1 + \xi (y - \mu)/\sigma]^{1/\xi}`, and the log densities of the
    pairs add up over the years and over the pairs :math:`i < j`:

    .. math:: \ell = \sum_{i < j} w_{ij} \sum_t \Big[
        \log(V_1 V_2 - V_{12}) - V + \log\frac{\mathrm d z_{ti}}{\mathrm d y_{ti}}
        + \log\frac{\mathrm d z_{tj}}{\mathrm d y_{tj}} \Big],

    where :math:`V_1`, :math:`V_2` and :math:`V_{12}` are derivatives of the
    exponent at :math:`(z_{ti}, z_{tj})`.

    Args:
        y: The maxima of ``T`` years at ``S`` sites.
        loc: μ, one per site or one per year and site.
        scale: σ > 0, likewise.
        shape: ξ, likewise.
        pair_param: ρ(h) in (-1, 1) for ``"schlather"``, γ(h) > 0 for
            ``"brown_resnick"``. Only the entries above the diagonal are read.
        model: Which of the two models.
        pair_weights: w, e.g. 1 for pairs closer than some distance and 0 for
            the others. 1 for all by default.
        mask: ``False`` where a year has no maximum; a ``NaN`` counts as
            missing too. A pair counts in the years that both sites have.

    Returns:
        ℓ, or ``-inf`` when a value lies outside the support of its GEV. Every
        site is in S - 1 pairs, so ℓ counts each year many times: its maximum is
        a consistent estimate, but its curvature is not the error. Draw whole
        years again for a range, or scale ℓ down before you use it as a
        likelihood in a posterior.

    Raises:
        ValueError: If ``model`` is neither of the two.

    References:
        Padoan, S. A., Ribatet, M. and Sisson, S. A. (2010). Likelihood-based
        inference for max-stable processes. *JASA* 105, 263-277.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.primitives import max_stable_pairwise_log_prob
        >>> y = jnp.array([[1.0, 1.2], [0.3, -0.2]])
        >>> variogram = jnp.array([[0.0, 1.0], [1.0, 0.0]])
        >>> ll = max_stable_pairwise_log_prob(
        ...     y, 0.0, 1.0, 0.1, variogram, model="brown_resnick"
        ... )
        >>> round(float(ll), 3)
        -4.209
    """
    if model == "schlather":
        pair = _schlather_pair
    elif model == "brown_resnick":
        pair = _brown_resnick_pair
    else:
        raise ValueError(f"model must be 'schlather' or 'brown_resnick', got {model!r}")
    y = jnp.asarray(y)
    seen = ~jnp.isnan(y) if mask is None else jnp.asarray(mask) & ~jnp.isnan(y)
    # Replace what is missing before any arithmetic.
    y = jnp.where(seen, y, loc)

    # w = log z = log(1 + ξs)/ξ, and log dw/dy = -log σ - log(1 + ξs)
    s = clamped_standardize(y, loc, scale)
    u = jnp.broadcast_to(jnp.asarray(shape), s.shape) * s
    valid = (u > -1.0) & jnp.isfinite(y)
    u = jnp.where(valid, u, 0.0)
    w = jnp.where(valid, s, 0.0) * log1p_over_x(u)
    to_gumbel = -jnp.log(scale) - jnp.log1p(u)

    i, j = np.triu_indices(y.shape[1], k=1)
    counts = seen[:, i] & seen[:, j]
    weight = 1.0
    if pair_weights is not None:
        weight = jnp.asarray(pair_weights)[i, j]
        counts = counts & (weight != 0.0)
    # A pair that doesn't count takes a harmless number (ρ = γ = 0.5), so that
    # one at ρ = 1 can't send a NaN back through the gradient.
    param = jnp.where(counts, jnp.asarray(pair_param)[i, j], 0.5)
    each = pair(w[:, i], w[:, j], param) + to_gumbel[:, i] + to_gumbel[:, j]
    each = weight * jnp.where(valid[:, i] & valid[:, j], each, -jnp.inf)
    return jnp.sum(jnp.where(counts, each, 0.0))
