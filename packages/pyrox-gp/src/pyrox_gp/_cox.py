r"""Rates of events from their exact places: a sparse log-Gaussian Cox process.

Lightning strikes, fires and plume detections are points, not values. Counting them in
boxes turns them into Poisson readings, but the size of the box then limits the map.
`cox_elbo` takes the points themselves. The empty space between them is information
too, and it enters as an integral over the region that somebody watched.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpyro
from jaxtyping import Array, Bool, Float

from pyrox_gp._kernel_operator import composite_call_context
from pyrox_gp._protocols import Guide
from pyrox_gp._sparse import SparseGPPrior


def cox_elbo(
    prior: SparseGPPrior,
    guide: Guide,
    events: Float[Array, "N D"],
    nodes: Float[Array, "J D"],
    weights: Float[Array, " J"],
    *,
    mask: Bool[Array, " N"] | None = None,
    beta: float = 1.0,
) -> Float[Array, ""]:
    r"""ELBO of a log-Gaussian Cox process with inducing values.

    The rate of events is $\lambda(x) = c(x) \, e^{f(x)}$, with $f$ the sparse GP and
    $c$ the known coverage: the share of the time, or of the cell, that was watched.
    With $\mu$, $\sigma^2$ the marginals of $f$ under the guide,

    $$
    \mathcal{L} = \sum_n \mu(x_n)
        - \sum_j w_j \, e^{\mu(z_j) + \sigma^2(z_j) / 2}
        - \beta\, \mathrm{KL}[q(u) \| p(u)], \qquad
    w_j = c(z_j) \, \lvert \text{cell}_j \rvert
    $$

    The second sum is the integral of the rate over the region (Møller et al., 1998;
    with inducing values, Lloyd et al., 2015). A cell that nobody watched has a weight
    of 0, so an empty place that no satellite saw says nothing. The constant
    $\sum_n \log c(x_n)$ is left out: it doesn't depend on $f$ or on any setting.

    There is no noise to choose and no integrator: the log link makes the average of
    the rate a closed form.

    Args:
        prior: Sparse GP prior of the log rate (kernel, inducing inputs, mean).
        guide: Variational guide over the inducing values.
        events: Where, or where and when, the events were.
        nodes: Points that cover the region, such as the centres of the cells of a
            grid. They must be closer together than the length scale.
        weights: Area of each node's cell times its coverage, in the unit that the
            rate is per.
        mask: ``False`` where a row of ``events`` is padding. ``None`` keeps all.
        beta: Weight of the KL term, as in `pyrox_gp.svgp_elbo`.

    Returns:
        The ELBO, a scalar (higher is better).

    Raises:
        ValueError: If ``weights`` has no value for each node.

    Examples:
        The rate after a fit is `predict_readings` of a Poisson, per unit of area:

        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, SparseGPPrior, WhitenedGuide, cox_elbo
        >>> strikes = jnp.array([[0.1], [0.2], [0.9]])
        >>> cells = (jnp.arange(20)[:, None] + 0.5) / 20
        >>> watched = jnp.full(20, 1 / 20).at[10:].set(0.0)
        >>> prior = SparseGPPrior(RBF(init_lengthscale=0.3), Z=cells[::4])
        >>> cox_elbo(prior, WhitenedGuide.init(5), strikes, cells, watched).shape
        ()
    """
    if weights.shape != nodes.shape[:1]:
        raise ValueError(
            f"weights needs one value per node, {nodes.shape[0]} of them, but has "
            f"shape {weights.shape}."
        )
    if mask is not None:
        # Any value may stand in a padded row, NaN too: keep it from the kernel
        events = jnp.where(mask[:, None], events, nodes[0])
    num_events = events.shape[0]
    places = jnp.concatenate([events, nodes])
    with composite_call_context(prior.kernel):
        K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(places)
    f_loc, f_var = guide.predict(K_xz, K_zz_op, K_xx_diag)  # ty: ignore[unresolved-attribute]
    f_loc = f_loc + prior.mean(places)

    # ∑ₙ μ(xₙ), over the rows that are events
    at_events = f_loc[:num_events]
    if mask is not None:
        at_events = jnp.where(mask, at_events, 0.0)
    # ∫ c(x) 𝔼[exp f(x)] dx, a cell without weight kept out of the gradient
    log_rate = f_loc[num_events:] + 0.5 * f_var[num_events:]
    watched = weights > 0
    expected = weights.astype(f_loc.dtype) * jnp.exp(jnp.where(watched, log_rate, 0.0))
    kl = guide.kl_divergence(K_zz_op)  # ty: ignore[unresolved-attribute]
    return at_events.sum() - expected.sum() - beta * kl


def cox_factor(
    name: str,
    prior: SparseGPPrior,
    guide: Guide,
    events: Float[Array, "N D"],
    nodes: Float[Array, "J D"],
    weights: Float[Array, " J"],
    *,
    mask: Bool[Array, " N"] | None = None,
    beta: float = 1.0,
) -> None:
    """Register `cox_elbo` as the NumPyro factor site ``name``.

    Use it with SVI and an empty NumPyro guide, as `svgp_factor`.
    """
    elbo = cox_elbo(prior, guide, events, nodes, weights, mask=mask, beta=beta)
    numpyro.factor(name, elbo)
