r"""The likelihood term of every sparse variational bound (private, shared).

With $q(f_n) = \mathcal{N}(\mu_n, \sigma_n^2)$ the marginals of the guide and $o_n$ the
mask, the bounds of pyrox-gp and pyrox-ssm are

$$
\mathcal{L} = \frac{N}{B} \sum_{n \in \text{batch}} o_n\,
  \mathbb{E}_{q(f_n)} [\log p(y_n \mid f_n)] - \beta\, \mathrm{KL}.
$$

The first term and its scale are here. The KL belongs to the guide. The likelihood
comes as a log density per site, so this module needs no import of ``pyrox``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import lineax as lx
from gaussx_infer import (
    AbstractIntegrator,
    GaussianState,
    mean_expectation,
    variational_elbo_gaussian,
)
from jaxtyping import Array, Bool, Float, PyTree


def _batch_scale(num_data: int | None, batch: int) -> float:
    r"""How many rows each one of the batch stands for, $N / B$.

    Both count rows, observed or not. Then the average over random batches is the
    full bound, however many gaps each batch has.
    """
    return 1.0 if num_data is None else num_data / batch


def _need_integrator(integrator: AbstractIntegrator | None) -> AbstractIntegrator:
    if integrator is None:
        raise ValueError(
            "Non-conjugate likelihoods require an integrator "
            "(e.g. gaussx_infer.GaussHermiteIntegrator). "
            "Pass integrator=GaussHermiteIntegrator(order=20)."
        )
    return integrator


def _fill_unobserved(sites: PyTree, observed: Bool[Array, " N"]) -> PyTree:
    """``sites`` with the data of the first observed site in place of the missing.

    Those are in the likelihood's support (zero may not be), so that no ``NaN``
    reaches a derivative. With no site observed the first site's own value stands in if
    it is finite; else 1/2, which is finite in the densities of real, positive and
    unit-interval data.
    """
    first = jnp.argmax(observed)

    def fill(leaf: Array) -> Array:
        leaf = jnp.asarray(leaf)  # a traced index can't read a NumPy array
        spare = leaf[first]
        if jnp.issubdtype(leaf.dtype, jnp.floating):
            spare = jnp.where(observed.any() | jnp.isfinite(spare), spare, 0.5)
        keep = jnp.reshape(observed, observed.shape + (1,) * (leaf.ndim - 1))
        return jnp.where(keep, leaf, spare)

    return jax.tree.map(fill, sites)


def _site_expectation(
    integrator: AbstractIntegrator,
    fn: Callable[[Float[Array, ""], PyTree], Float[Array, ""]],
    mean_n: Float[Array, ""],
    var_n: Float[Array, ""],
    y_n: PyTree,
) -> Float[Array, ""]:
    r"""Gaussian expectation at one site, $\mathbb{E}_{f_n}[\text{fn}(f_n, y_n)]$.

    With $f_n \sim \mathcal{N}(\text{mean}_n, \text{var}_n)$. Point rules take
    the weighted sum alone through `gaussx_infer.mean_expectation`, with no output
    covariance built; a rule with no points, such as Taylor, falls back to
    ``integrate``. Any `gaussx_infer.AbstractIntegrator` works.

    Args:
        integrator: The rule for the 1-D Gaussian.
        fn: The integrand, from the site's scalar $f_n$ and its $y_n$.
        mean_n: The site mean.
        var_n: The site variance.
        y_n: The site's data.

    Returns:
        The expectation, a scalar.
    """
    # q(fₙ) = N(mₙ, vₙ), a 1-D GaussianState
    cov = lx.MatrixLinearOperator(var_n[None, None], lx.positive_semidefinite_tag)
    state = GaussianState(mean=mean_n[None], cov=cov)
    # 𝔼[fn(fₙ, yₙ)] = ∑ₚ wₚ fn(χₚ, yₙ)
    expectation = mean_expectation(
        lambda f: jnp.atleast_1d(fn(f[0], y_n)), state, integrator
    )
    return expectation[0]


def _per_site_expectation(
    integrator: AbstractIntegrator,
    fn: Callable[[Float[Array, ""], PyTree], Float[Array, ""]],
    mean: Float[Array, " N"],
    var: Float[Array, " N"],
    y: PyTree[Float[Array, " N ..."]],
) -> Float[Array, " N"]:
    """`_site_expectation` at every site.

    Args:
        integrator: The rule for each 1-D Gaussian.
        fn: The integrand, from one site's scalar $f_n$ and its $y_n$.
        mean: The site means.
        var: The site variances.
        y: The per-site data, a pytree with a leading site axis on each leaf.

    Returns:
        The expectation at each site.
    """
    return jax.vmap(lambda m, v, d: _site_expectation(integrator, fn, m, v, d))(
        mean, var, y
    )


def _expected_log_density(
    log_density: Callable[[Float[Array, ""], PyTree], Float[Array, ""]],
    sites: PyTree,
    mean: Float[Array, " N"],
    var: Float[Array, " N"],
    integrator: AbstractIntegrator | None,
    mask: Bool[Array, " N"] | None = None,
) -> Float[Array, ""]:
    r"""$\sum_n o_n\, \mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]$ by quadrature.

    Args:
        log_density: $\log p(y_n \mid f_n)$ from the scalar $f_n$ and one slice of
            ``sites``.
        sites: What it reads, a leading site axis on every leaf. Unobserved entries
            may be ``NaN``.
        mean: The marginal means $\mu_n$.
        var: The marginal variances $\sigma_n^2$.
        integrator: The rule for each 1-D Gaussian.
        mask: ``True`` where a reading exists; ``None`` for all.

    Raises:
        ValueError: If ``integrator`` is ``None``.
    """
    rule = _need_integrator(integrator)
    if mask is None:
        return _per_site_expectation(rule, log_density, mean, var, sites).sum()
    sites = _fill_unobserved(sites, mask)
    terms = _per_site_expectation(rule, log_density, mean, var, sites)
    return jnp.where(mask, terms, 0.0).sum()


def _gaussian_expected_log_density(
    y: Float[Array, " N"],
    mean: Float[Array, " N"],
    var: Float[Array, " N"],
    noise_var: float | Float[Array, ""] | Float[Array, " N"],
    mask: Bool[Array, " N"] | None = None,
) -> Float[Array, ""]:
    r"""`_expected_log_density` for Gaussian noise, in closed form.

    Args:
        y: The readings; unobserved ones may be ``NaN``.
        mean: The marginal means $\mu_n$.
        var: The marginal variances $\sigma_n^2$.
        noise_var: One noise variance, or one per reading.
        mask: ``True`` where a reading exists; ``None`` for all.
    """
    no_kl = jnp.zeros((), dtype=mean.dtype)
    noise_var = jnp.asarray(noise_var)
    if mask is None and noise_var.ndim == 0:
        return variational_elbo_gaussian(y, mean, var, noise_var, no_kl)  # ty: ignore[invalid-argument-type]
    noise_var = jnp.broadcast_to(noise_var, y.shape)
    if mask is not None:
        y, noise_var = _fill_unobserved((y, noise_var), mask)

    def one_site(
        y_n: Array, mean_n: Array, var_n: Array, noise_n: Array
    ) -> Float[Array, ""]:
        return variational_elbo_gaussian(
            y_n[None],
            mean_n[None],
            var_n[None],
            noise_n,  # ty: ignore[invalid-argument-type]
            no_kl,
        )

    terms = jax.vmap(one_site)(y, mean, var, noise_var)
    return terms.sum() if mask is None else jnp.where(mask, terms, 0.0).sum()
