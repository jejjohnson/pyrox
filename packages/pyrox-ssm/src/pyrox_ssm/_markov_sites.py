r"""Per-site likelihood numerics for the Markov track, on gaussx.

The Markov modules (`pyrox_ssm._markov`, `_sparse_markov`,
`_inference_nongauss_markov`, `flows._markov_flow`) import their per-site
numerics from here, so pyrox-ssm depends only on the pyrox core and gaussx.

`as_gaussx_likelihood` views a likelihood as a `gaussx_infer.CallableLikelihood`
(one log density per site),

$$
\ell(f_i, d_i) = \log p(y_i \mid f_i, X_i), \qquad
\log p(y \mid f) = \sum_i \ell(f_i, d_i),
$$

so the per-site derivatives and expectations come from gaussx
(``site_derivatives``, `gaussx_infer.expected_log_likelihood`). An observation
model (`pyrox.likelihoods.AbstractObservation`, such as pyrox-gp's
`BernoulliLikelihood`) gives $\ell$ through the one-site gaussx likelihood it
builds; the core `pyrox.likelihoods.DistLikelihood` through the per-site log
density its `build` returns; any other `pyrox.likelihoods.Likelihood`
through its ``log_prob`` on one point.
`_check_scalar_latent` is a copy of the check in `pyrox_gp._inference`.
"""

from __future__ import annotations

from collections.abc import Mapping

import equinox as eqx
import jax.numpy as jnp
from gaussx_infer import CallableLikelihood
from jaxtyping import Array, Bool, Float, PyTree
from pyrox.likelihoods import (
    AbstractObservation,
    DistLikelihood,
    Likelihood,
    _at_site,
    _observation_site_log_prob,
    _site_inputs,
    _site_parameters,
    likelihood_accepts_inputs,
)
from pyrox_gauss._site_loop import _masked_likelihood


def _check_scalar_latent(lik: Likelihood) -> None:
    latent_dim = getattr(lik, "latent_dim", 1)
    if latent_dim != 1:
        msg = (
            f"{type(lik).__name__} reads {latent_dim} latent functions per "
            "reading (latent_dim), but this posterior is over one. No inference "
            "routine takes a multi-latent likelihood yet; see "
            "https://github.com/jejjohnson/pyrox/issues/48."
        )
        raise ValueError(msg)


class _SiteLogDensity(eqx.Module):
    r"""One site's $\ell(f_i, d_i)$ from a pyrox likelihood summed over points.

    An `equinox.Module` rather than a closure, so the likelihood's parameters
    stay leaves of the `gaussx_infer.CallableLikelihood` pytree.

    Attributes:
        likelihood: The pyrox likelihood.
        with_inputs: Whether each site's data carries its inputs $X_i$.
    """

    likelihood: Likelihood
    with_inputs: bool = eqx.field(static=True)

    def __call__(self, f_i: Float[Array, ""], site: PyTree) -> Float[Array, ""]:
        parameters_i, y_i, x_i = site
        likelihood = _at_site(self.likelihood, parameters_i)
        if self.with_inputs:
            # ℓ(fᵢ, (yᵢ, Xᵢ)) = log p(yᵢ ∣ fᵢ, Xᵢ)
            return likelihood.log_prob(f_i[None], y_i[None], x_i)
        # ℓ(fᵢ, yᵢ) = log p(yᵢ ∣ fᵢ)
        return likelihood.log_prob(f_i[None], y_i[None])


class _ObservationSiteLogDensity(eqx.Module):
    r"""One site's $\ell(f_i, d_i)$ from the gaussx likelihood an observation builds.

    Site $i$'s data is $(\theta_i, y_i, \mathrm{data}_i)$, where $\theta_i$
    holds the parameters that have one value per reading
    (`pyrox.likelihoods._site_parameters`) and $\mathrm{data}_i$ is its slice
    of the ``data`` mapping (``{"X": X}`` or empty), evaluated by
    `pyrox.likelihoods._observation_site_log_prob`, the adapter pyrox-gp's
    inference shares.

    Attributes:
        observation: The observation model.
    """

    observation: AbstractObservation

    def __call__(self, f_i: Float[Array, ""], site: PyTree) -> Float[Array, ""]:
        parameters_i, y_i, data_i = site
        observation = _at_site(self.observation, parameters_i)
        # ℓ(fᵢ, (yᵢ, dᵢ)) = build(yᵢ, ∅, dᵢ).log_prob(fᵢ)
        return _observation_site_log_prob(observation, f_i, y_i, data_i)


def as_gaussx_likelihood(
    lik: Likelihood,
    y: Float[Array, " N"],
    X: Float[Array, "N D"] | None = None,
    *,
    mask: Bool[Array, " N"] | None = None,
    data: Mapping[str, Array] | None = None,
) -> CallableLikelihood:
    r"""Per-site view of a pyrox likelihood, as a `gaussx_infer.CallableLikelihood`.

    An observation model (`pyrox.likelihoods.AbstractObservation`) gives
    site $i$'s term through the gaussx likelihood it builds on that site
    alone, with the inputs in ``data["X"]``,

    $$
    \ell(f_i, (y_i, X_i)) = \texttt{lik.build}(y_{i:i+1}, \varnothing,
    \{X: X_{i:i+1}\}).\texttt{log\_prob}(f_{i:i+1}).
    $$

    A `pyrox.likelihoods.DistLikelihood` gives it through the per-site log
    density and data its `build` returns (the arguments of
    `gaussx_infer.CallableLikelihood`; the core imports no gaussx), with the
    inputs in ``data["X"]``.

    Any other `pyrox.likelihoods.Likelihood` gives it through ``log_prob``,
    which is summed over points, on that point alone,

    $$
    \ell(f_i, (y_i, X_i)) = \texttt{lik.log\_prob}(f_{i:i+1}, y_{i:i+1}, X_i);
    $$

    ``X`` is passed only to a likelihood whose ``log_prob`` takes it
    (`pyrox.likelihoods.likelihood_accepts_inputs`); otherwise each site's
    data is $y_i$ alone. With a mask $o$, site $i$'s term is
    $o_i\,\ell(f_i, d_i)$, so a masked site has $g_i = h_i = 0$.

    Args:
        lik: A scalar-latent observation model or pyrox likelihood.
        y: The observations, one per site. Masked entries may be ``NaN``, and
            so may their noise or scale when it is given per reading: they are
            replaced by the first observed value before ``lik`` sees them (zero
            can lie outside a likelihood's support), so no ``NaN`` reaches a
            derivative.
        X: The inputs, one row per site, for an input-dependent likelihood.
        mask: Optional boolean mask, ``True`` where a site is observed.
        data: Extra arrays with one row per site, which an observation model
            reads as ``data[key]``: an exposure, an instrument.

    Returns:
        The likelihood as a sum of per-site log densities, with
        ``site_derivatives`` and `gaussx_infer.expected_log_likelihood`.

    Raises:
        ValueError: If ``lik`` is multi-latent (``latent_dim > 1``): its
            Hessian in $f$ is not diagonal across one site's latents.

    Examples:
        A Gaussian likelihood has $g_i = (y_i - f_i) / \sigma^2$ and
        $h_i = -1 / \sigma^2$ at every site:

        >>> import jax.numpy as jnp
        >>> from pyrox.likelihoods import GaussianLikelihood
        >>> y = jnp.array([1.0, -1.0])
        >>> site_lik = as_gaussx_likelihood(GaussianLikelihood(noise_var=0.5), y)
        >>> g, h = site_lik.site_derivatives(jnp.zeros(2))
        >>> jnp.round(g, 4).tolist(), jnp.round(h, 4).tolist()
        ([2.0, -2.0], [-2.0, -2.0])
    """
    _check_scalar_latent(lik)
    inputs = _site_inputs(lik, X, data, y)
    site_lik: CallableLikelihood
    if isinstance(lik, DistLikelihood):
        # its data is {"y": y, "data": inputs}, every leaf with a leading site axis
        site_lik = CallableLikelihood(*lik.build(y, {}, inputs))
    elif isinstance(lik, AbstractObservation):
        site_lik = CallableLikelihood(
            _ObservationSiteLogDensity(lik), (_site_parameters(lik, y), y, inputs)
        )
    else:
        with_inputs = X is not None and likelihood_accepts_inputs(lik)
        site_lik = CallableLikelihood(
            _SiteLogDensity(lik, with_inputs=with_inputs),
            (_site_parameters(lik, y), y, X if with_inputs else None),
        )
    if mask is None:
        return site_lik
    return _masked_likelihood(site_lik, jnp.asarray(mask).astype(bool))
