"""Sparse variational GP inference entry points.

Three paths, all sharing the same likelihood + guide + prior surface:

* `svgp_elbo` — pure-function ELBO returning a differentiable
  scalar. Use with ``optax`` / ``equinox`` for optimization outside
  NumPyro.
* `svgp_factor` — wraps `svgp_elbo` in
  ``numpyro.factor`` so it plugs into ``numpyro.infer.SVI`` +
  ``Trace_ELBO``. NumPyro sees one factor site; the *actual* ELBO uses
  the efficient structured computation.
* `ConjugateVI` — natural-gradient / CVI update loop. Operates
  in natural-parameter space via
  `NaturalGuide.natural_update`; not NumPyro-coupled.

All Gaussian linear algebra delegates to ``gaussx``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import TypeVar, cast

import einx
import jax
import jax.numpy as jnp
import lineax as lx
import numpyro
import numpyro.distributions as dist
from gaussx_infer import (
    AbstractIntegrator as GaussxIntegrator,
    GaussHermiteIntegrator,
    GaussianState,
    mean_chol_to_natural,
    mean_expectation,
    moment_match,
    variational_elbo_gaussian,
)
from gaussx_linalg import (
    AbstractSolverStrategy,
    cholesky,
    solve_matrix,
    symmetrize,
)
from jaxtyping import Array, Bool, Float, PyTree
from pyrox.likelihoods import (
    AbstractObservation,
    DistLikelihood,
    GaussianLikelihood,
    _at_site,
    _LatentOnly,
    _site_parameters,
)

from pyrox_gp._guides import NaturalGuide, WhitenedGuide
from pyrox_gp._kernel_operator import composite_call_context
from pyrox_gp._likelihoods import (
    _GPObservation,
    _observation_sites,
    _site_log_prob,
)
from pyrox_gp._masks import keep_observed
from pyrox_gp._protocols import Guide, Likelihood, likelihood_accepts_inputs
from pyrox_gp._sparse import SparseGPPrior


def _site_expectation(
    integrator: GaussxIntegrator,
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
    integrator: GaussxIntegrator,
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


def _check_scalar_latent(likelihood: Likelihood) -> None:
    """Refuse a likelihood that reads more than one latent per reading.

    The posterior here is over one function. Given one latent, gaussx's
    heteroscedastic likelihood reads an empty noise latent and returns 0, so
    without this check the readings would drop out silently (pyrox#770).
    """
    latent_dim = getattr(likelihood, "latent_dim", 1)
    if latent_dim != 1:
        raise ValueError(
            f"{type(likelihood).__name__} reads {latent_dim} latent functions per "
            "reading (latent_dim), but this posterior is over one. No inference "
            "routine of pyrox_gp takes a multi-latent likelihood yet; see "
            "https://github.com/jejjohnson/pyrox/issues/48."
        )


_StepGuide = TypeVar("_StepGuide", NaturalGuide, WhitenedGuide)


def _reads_data(likelihood: Likelihood) -> bool:
    """Whether the likelihood can read extra arrays; the built-in ones can't."""
    if isinstance(likelihood, DistLikelihood):
        return not isinstance(likelihood.make_dist, _LatentOnly)
    return isinstance(likelihood, AbstractObservation) and not isinstance(
        likelihood, _GPObservation
    )


def _site_inputs(
    likelihood: Likelihood,
    X: Float[Array, "N D"] | None,
    data: Mapping[str, Array] | None,
    y: Float[Array, " N"],
) -> dict[str, Array]:
    """The ``data`` an observation model's `build` reads, one row per reading.

    Args:
        likelihood: The observation model.
        X: The inputs, which it finds in ``data["X"]``.
        data: The caller's extra arrays, such as an exposure.
        y: The readings. Floating arrays of ``data`` are cast to their dtype, so
            float64 exposures from a file don't promote a float32 fit.

    Raises:
        ValueError: If an extra array has no row per reading, or is named "X".
        TypeError: If the likelihood would ignore them.
    """
    inputs = {} if X is None else {"X": X}
    if not data:
        return inputs
    if not _reads_data(likelihood):
        raise TypeError(
            f"{type(likelihood).__name__} would ignore data=. Read extra arrays in a "
            "DistLikelihood(lambda f, theta, data: ...) or in the build of your own "
            "observation model."
        )
    y = jnp.asarray(y)
    num_sites = y.shape[0]
    extra = {}
    for key, value in data.items():
        shape = jnp.shape(value)
        if key == "X":
            raise ValueError('data["X"] is taken by the inputs; use another name.')
        if not shape or shape[0] != num_sites:
            raise ValueError(
                f"data[{key!r}] needs one row per reading, {num_sites} of them, "
                f"but has shape {shape}."
            )
        value = jnp.asarray(value)
        floating = all(jnp.issubdtype(a.dtype, jnp.floating) for a in (value, y))
        extra[key] = value.astype(y.dtype) if floating else value
    return {**inputs, **extra}


def _ell_gaussian(
    likelihood: GaussianLikelihood,
    y: Float[Array, " N"],
    f_loc: Float[Array, " N"],
    f_var: Float[Array, " N"],
    mask: Bool[Array, " N"] | None = None,
) -> Float[Array, ""]:
    r"""$\sum_n \mathbb{E}_{q(f_n)}[\log N(y_n; f_n, \sigma_n^2)]$ in closed form.

    The noise is shared, or one value per reading. The sum is over the readings where
    ``mask`` is ``True``.
    """
    no_kl = jnp.zeros((), dtype=f_loc.dtype)
    parameters = _site_parameters(likelihood, y)
    if not parameters and mask is not None:
        parameters = {"noise_var": jnp.broadcast_to(likelihood.noise_var, y.shape)}
    if not parameters:
        noise_var = likelihood.noise_var
        return variational_elbo_gaussian(y, f_loc, f_var, noise_var, no_kl)  # ty: ignore[invalid-argument-type]

    def one_site(y_n, mean_n, var_n, noise_n):
        return variational_elbo_gaussian(
            y_n[None], mean_n[None], var_n[None], noise_n, no_kl
        )

    terms = jax.vmap(one_site)(y, f_loc, f_var, parameters["noise_var"])
    return keep_observed(terms, mask).sum()


def _site_log_density(
    lik: Likelihood,
    y: Float[Array, " N"],
    X: Float[Array, "N D"] | None = None,
    data: Mapping[str, Array] | None = None,
) -> tuple[Callable[[Float[Array, ""], PyTree], Float[Array, ""]], PyTree]:
    r"""$\log p(y_n \mid f_n)$ as a function of one site, and the sites it reads.

    An observation model (`pyrox.likelihoods.AbstractObservation`, such as
    `pyrox_gp.BernoulliLikelihood`) is evaluated through the one-site gaussx
    likelihood it builds, with ``X`` in ``data["X"]`` beside the caller's ``data``
    (`_site_log_prob`). Any other `Likelihood` goes through ``log_prob``: ``X`` is
    consumed only by likelihoods whose parameters depend on the input (see
    `pyrox_gp.WarpedGaussianLikelihood` with a conditional warp), and a
    `Likelihood` written against the pre-gh-204 ``log_prob(f, y)``
    signature is never handed the third argument -- it could not consume
    it, and passing it would raise ``TypeError`` at the first evaluation.

    Returns:
        ``(log_density, sites)``: ``log_density(f_n, site_n)`` is a scalar, and
        every leaf of ``sites`` has a leading site axis.
    """
    inputs = _site_inputs(lik, X, data, y)
    if isinstance(lik, AbstractObservation):
        observation = lik
        return (
            lambda f_n, site: _site_log_prob(observation, f_n, site),
            _observation_sites(observation, y, inputs),
        )
    parameters = _site_parameters(lik, y)
    if X is not None and likelihood_accepts_inputs(lik):
        return (
            lambda f_n, site: _at_site(lik, site[0]).log_prob(
                f_n[None], site[1][None], site[2]
            ),
            (parameters, y, X),
        )
    return (
        lambda f_n, site: _at_site(lik, site[0]).log_prob(f_n[None], site[1][None]),
        (parameters, y),
    )


def _ell_numerical(
    lik: Likelihood,
    y: Float[Array, " N"],
    f_loc: Float[Array, " N"],
    f_var: Float[Array, " N"],
    integrator: GaussxIntegrator,
    X: Float[Array, "N D"] | None = None,
    data: Mapping[str, Array] | None = None,
    mask: Bool[Array, " N"] | None = None,
) -> Float[Array, ""]:
    r"""Per-point numerical ELL for non-conjugate likelihoods.

    Integrates $\mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]$
    for each data point via the gaussx integrator, then sums those where ``mask`` is
    ``True``. The integrand is `_site_log_density`'s.
    """
    log_density, sites = _site_log_density(lik, y, X, data)
    terms = _per_site_expectation(integrator, log_density, f_loc, f_var, sites)
    return keep_observed(terms, mask).sum()


def _log_expected_density(
    likelihood: Likelihood,
    y: Float[Array, " N"],
    f_loc: Float[Array, " N"],
    f_var: Float[Array, " N"],
    integrator: GaussxIntegrator,
    X: Float[Array, "N D"] | None = None,
    data: Mapping[str, Array] | None = None,
) -> Float[Array, " N"]:
    r"""$\log \mathbb{E}_{q(f_n)}[p(y_n \mid f_n)]$ per reading, by quadrature."""
    # a likelihood narrower than q(fₙ) falls between points that don't adapt
    adaptive = isinstance(integrator, GaussHermiteIntegrator)
    log_density, sites = _site_log_density(likelihood, y, X, data)
    # the search for the peak of p(y ∣ f) q(f) divides by the variance of q
    f_var = jnp.maximum(f_var, jnp.finfo(f_var.dtype).eps ** 1.5)

    def one_place(mean_n, var_n, site):
        state = GaussianState(mean_n[None], lx.DiagonalLinearOperator(var_n[None]))
        # log ∫ p(y ∣ f) q(f) df
        return moment_match(
            lambda f: log_density(f[0], site), state, integrator, adaptive=adaptive
        ).log_Z

    return jax.vmap(one_place)(f_loc, f_var, sites)


def _need_integrator(integrator: GaussxIntegrator | None) -> GaussxIntegrator:
    if integrator is None:
        raise ValueError(
            "Non-conjugate likelihoods require an integrator "
            "(e.g. gaussx_infer.GaussHermiteIntegrator). "
            "Pass integrator=GaussHermiteIntegrator(order=20)."
        )
    return integrator


def _batch_scale(num_data: int | None, batch: int) -> float:
    """How many readings each one of the batch stands for, $N / B$."""
    return 1.0 if num_data is None else num_data / batch


def _svgp_marginals(
    prior: SparseGPPrior, guide: Guide, likelihood: Likelihood, X: Float[Array, "N D"]
) -> tuple[Float[Array, " N"], Float[Array, " N"], lx.AbstractLinearOperator]:
    r"""Mean and variance of $q(f)$ at ``X``, and the $K_{ZZ}$ they used."""
    _check_scalar_latent(likelihood)
    with composite_call_context(prior.kernel):
        K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(X)
    f_loc, f_var = guide.predict(K_xz, K_zz_op, K_xx_diag)  # ty: ignore[unresolved-attribute]
    return f_loc + prior.mean(X), f_var, K_zz_op


def _svgp_terms(
    prior: SparseGPPrior,
    guide: Guide,
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"],
    integrator: GaussxIntegrator | None,
    num_data: int | None,
    data: Mapping[str, Array] | None,
) -> tuple[Float[Array, ""], lx.AbstractLinearOperator]:
    r"""The scaled expected log-likelihood and the $K_{ZZ}$ it was computed with."""
    f_loc, f_var, K_zz_op = _svgp_marginals(prior, guide, likelihood, X)
    if isinstance(likelihood, GaussianLikelihood):
        _site_inputs(likelihood, X, data, y)  # shape check
        ell = _ell_gaussian(likelihood, y, f_loc, f_var)
    else:
        rule = _need_integrator(integrator)
        ell = _ell_numerical(likelihood, y, f_loc, f_var, rule, X, data)
    return _batch_scale(num_data, y.shape[0]) * ell, K_zz_op


def svgp_elbo(
    prior: SparseGPPrior,
    guide: Guide,
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"],
    *,
    integrator: GaussxIntegrator | None = None,
    num_data: int | None = None,
    beta: float = 1.0,
    data: Mapping[str, Array] | None = None,
) -> Float[Array, ""]:
    r"""Structured SVGP ELBO as a differentiable scalar.

    $$
    \mathcal{L} = \sum_n \mathbb{E}_{q(f_n)}
                  [\log p(y_n \mid f_n)]
                - \mathrm{KL}[q(u) \| p(u)]
    $$

    The sum runs over the data, so a random batch of $B$ out of $N$
    observations, scaled by $N / B$, gives an unbiased estimate of
    $\mathcal{L}$ and of its gradient (Hensman et al., 2013). Pass the batch as
    ``X``, ``y`` and $N$ as ``num_data``; the KL term is not scaled:

    ```python
    loss = -svgp_elbo(prior, guide, lik, X[batch], y[batch], num_data=len(y))
    ```

    For `GaussianLikelihood` the expected log-likelihood has a
    closed form and no integrator is needed:

    ```python
    loss = svgp_elbo(prior, guide, GaussianLikelihood(0.1), X, y)
    grad = eqx.filter_grad(lambda g: -svgp_elbo(prior, g, ...))(guide)
    ```

    For non-conjugate likelihoods supply a gaussx integrator:

    ```python
    from gaussx_infer import GaussHermiteIntegrator
    loss = svgp_elbo(
        prior, guide,
        DistLikelihood(lambda f: dist.Bernoulli(logits=f)),
        X, y, integrator=GaussHermiteIntegrator(order=20),
    )
    ```

    Args:
        prior: Sparse GP prior (kernel + inducing inputs).
        guide: Variational guide over inducing values.
        likelihood: Observation model.
        X: Training inputs, shape ``(N, D)``.
        y: Training targets, shape ``(N,)``.
        integrator: gaussx integrator for the per-point ELL. Required
            for non-conjugate likelihoods; ignored for
            `GaussianLikelihood`.
        num_data: Size $N$ of the whole data set when ``X``, ``y`` are a
            random batch of it. ``None`` when they are all of it.
        beta: Weight of the KL term. Below 1 the guide follows the data more
            closely, and the value is no bound any more.
        data: Extra arrays with one row per reading, which an observation model
            reads as ``data[key]``: an exposure, an error, an instrument. For a
            random batch, pass the batch's rows.

    Returns:
        Scalar ELBO value (higher is better).

    Raises:
        ValueError: If a non-conjugate likelihood is used without an
            integrator, the likelihood reads several latent functions
            (``latent_dim > 1``), or an array of ``data`` has another number
            of rows than ``y``.
    """
    ell, K_zz_op = _svgp_terms(
        prior, guide, likelihood, X, y, integrator, num_data, data
    )
    return ell - beta * guide.kl_divergence(K_zz_op)  # ty: ignore[unresolved-attribute]


def svgp_expected_log_likelihood(
    prior: SparseGPPrior,
    guide: Guide,
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"],
    *,
    integrator: GaussxIntegrator | None = None,
    num_data: int | None = None,
    data: Mapping[str, Array] | None = None,
) -> Float[Array, ""]:
    r"""The likelihood term of `svgp_elbo`, without the KL.

    $$
    \sum_n \mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]
    $$

    `svgp_elbo` is this value minus $\mathrm{KL}[q(u) \| p(u)]$. On its own it is
    what NUTS over the whitened inducing values needs (Hensman et al., 2015): the
    prior of those values is in the model already, and a `WhitenedGuide` with a
    zero ``scale_tril`` says where they are. It checks a fit whose posterior may
    not be Gaussian:

    ```python
    def model():
        v = numpyro.sample("v", dist.Normal(0, 1).expand([M]).to_event(1))
        guide = WhitenedGuide(mean=v, scale_tril=jnp.zeros((M, M)))
        ell = svgp_expected_log_likelihood(prior, guide, lik, X, y, integrator=rule)
        numpyro.factor("ell", ell)
    ```

    Args:
        prior: Sparse GP prior (kernel + inducing inputs).
        guide: Variational guide over inducing values.
        likelihood: Observation model.
        X: Training inputs, shape ``(N, D)``.
        y: Training targets, shape ``(N,)``.
        integrator: As in `svgp_elbo`.
        num_data: As in `svgp_elbo`.
        data: As in `svgp_elbo`.

    Returns:
        The expected log-likelihood, a scalar.

    Raises:
        ValueError: As `svgp_elbo`.
    """
    ell, _ = _svgp_terms(prior, guide, likelihood, X, y, integrator, num_data, data)
    return ell


def svgp_predictive_objective(
    prior: SparseGPPrior,
    guide: Guide,
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"],
    *,
    beta: float = 1.0,
    integrator: GaussxIntegrator | None = None,
    num_data: int | None = None,
    data: Mapping[str, Array] | None = None,
) -> Float[Array, ""]:
    r"""The log-density of a sparse GP's predictions, less the KL term.

    $$
    \mathrm{PLL}_\beta = \frac{N}{B} \sum_n \log
        \mathbb{E}_{q(f_n)} [p(y_n \mid f_n)]
        - \beta\, \mathrm{KL}[q(u) \| p(u)]
    $$

    The logarithm is outside of the average, so with Gaussian noise the terms
    are $\log \mathcal{N}(y_n; \mu_n, \sigma_n^2 + \sigma_\varepsilon^2)$ and
    the variance $\sigma_n^2$ of the GP takes part in the fit (Jankowiak,
    Pleiss & Gardner, 2020). In `svgp_elbo` it is a penalty alone.

    **When to use it.** When there are too few inducing points for the field,
    `svgp_elbo` calls the details it can't follow noise, and its error bars are
    nearly the same everywhere: too wide in calm water and too narrow at a
    front. This objective gives better error bars there, and pays for it with a
    slightly worse mean. If the error bars are part of your product, try it; if
    you want the mean, or want to read the noise as that of the instrument, use
    `svgp_elbo`.

    It is **not** a bound on the evidence, so it can't compare kernels. It can
    also send the noise to zero, so give the noise a prior or a floor.

    For other likelihoods the average is a quadrature centred on the peak of
    $p(y_n \mid f_n) q(f_n)$. It needs a single peak: if the density of a reading
    has two in $f$, as for a reading of $f^2$, the value can be off by a nat.
    A heavy tail needs a higher ``order``; with a Student-t and a reading far out,
    20 points are off by 0.2 nats in 11, and 80 points by 0.01.

    Args:
        prior: Sparse GP prior (kernel + inducing inputs).
        guide: Variational guide over inducing values.
        likelihood: Observation model.
        X: Training inputs, all of them or a random batch.
        y: Training targets, shape ``(N,)``.
        beta: Weight of the KL term. The paper chooses it among 0.01, 0.05, 0.2
            and 1 on held-out data.
        integrator: gaussx integrator with points, needed for likelihoods that
            are not Gaussian.
        num_data: Size $N$ of the whole data set when ``X``, ``y`` are a
            random batch of it.
        data: As in `svgp_elbo`.

    Returns:
        A scalar (higher is better), at least `svgp_elbo` with the same ``beta``.

    Raises:
        ValueError: As `svgp_elbo`.

    Examples:
        >>> import jax.numpy as jnp
        >>> import pyrox_gp as px
        >>> X = jnp.linspace(0.0, 1.0, 20)[:, None]
        >>> prior = px.SparseGPPrior(px.RBF(), X[::5])
        >>> guide, noise = px.WhitenedGuide.init(4), px.GaussianLikelihood(0.1)
        >>> y = jnp.sin(6.0 * X[:, 0])
        >>> value = px.svgp_predictive_objective(prior, guide, noise, X, y, beta=0.2)
        >>> bool(value >= px.svgp_elbo(prior, guide, noise, X, y, beta=0.2))
        True
    """
    f_loc, f_var, K_zz_op = _svgp_marginals(prior, guide, likelihood, X)
    if isinstance(likelihood, GaussianLikelihood):
        _site_inputs(likelihood, X, data, y)  # shape check
        noise = _site_parameters(likelihood, y).get("noise_var", likelihood.noise_var)
        spread = jnp.sqrt(f_var + noise)
        fit = dist.Normal(f_loc, spread).log_prob(y).sum()
    else:
        rule = _need_integrator(integrator)
        fit = _log_expected_density(likelihood, y, f_loc, f_var, rule, X, data).sum()
    kl = guide.kl_divergence(K_zz_op)  # ty: ignore[unresolved-attribute]
    return _batch_scale(num_data, y.shape[0]) * fit - beta * kl


def svgp_factor(
    name: str,
    prior: SparseGPPrior,
    guide: Guide,
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"],
    *,
    integrator: GaussxIntegrator | None = None,
    num_data: int | None = None,
    beta: float = 1.0,
    data: Mapping[str, Array] | None = None,
) -> None:
    """Register the structured SVGP ELBO as a NumPyro factor site.

    Wraps `svgp_elbo` in ``numpyro.factor`` so it plugs into
    ``numpyro.infer.SVI`` + ``Trace_ELBO``. NumPyro sees one
    deterministic factor site — the *actual* ELBO uses the efficient
    closed-form KL + structured ELL computation.

    ```python
    def model(X, y):
        svgp_factor("elbo", prior, guide, lik, X, y)

    svi = SVI(model, lambda X, y: None, Adam(1e-3), Trace_ELBO())
    ```

    For a random batch, pass the size of the whole data set as ``num_data``
    (see `svgp_elbo`), and don't put the factor inside a subsampling plate,
    which would scale it, KL term included, a second time.
    """
    numpyro.factor(
        name,
        svgp_elbo(
            prior,
            guide,
            likelihood,
            X,
            y,
            integrator=integrator,
            num_data=num_data,
            beta=beta,
            data=data,
        ),
    )


def _prior_solver(prior: SparseGPPrior) -> AbstractSolverStrategy | None:
    """The prior's composed solver, or ``None`` when it sets no ``solver``.

    ``None`` keeps gaussx's structural dispatch on $K_{ZZ}$ (an $O(M)$
    diagonal for inter-domain features) exactly as before pyrox#560, as
    the pathwise samplers do.
    """
    return None if prior.solver is None else prior.solver_strategy()


def _positive_definite_step(
    guide: NaturalGuide,
    nat1_hat: Float[Array, " M"],
    nat2_hat: Float[Array, "M M"],
    damping: float,
) -> tuple[Float[Array, " M"], Float[Array, "M M"]]:
    r"""The damped step with the second-order term that keeps it proper.

    With $\Lambda = -2 \eta_2 = L L^\top$, $\Sigma = \Lambda^{-1}$,
    $C = \Lambda - \hat\Lambda$ and damping $\rho$, the new precision is

    $$
    \Lambda - \rho C + \tfrac{\rho^2}{2} C \Sigma C
        = \tfrac12 \Lambda + \tfrac12 G G^\top, \qquad
    G = (I - \rho C \Sigma) L
    $$

    The right-hand side is a sum of two positive terms, so rounding can't
    cancel them; `gaussx_infer.riemannian_psd_correction` returns the left-hand
    one, which loses definiteness in float32. The extra precision is centred on
    the guide's mean $m$: it slows the step and does not pull the mean to zero.
    """
    mean, _ = guide._moments()
    precision, target = -2.0 * guide.nat2, -2.0 * nat2_hat
    tril_op = cholesky(lx.MatrixLinearOperator(precision, lx.positive_semidefinite_tag))
    tril = tril_op.as_matrix()
    # G = L - ρ C L⁻ᵀ, from Σ L = L⁻ᵀ
    curved = solve_matrix(tril_op, precision - target)
    factor = tril - damping * curved.T
    stepped = 0.5 * symmetrize(precision + einx.dot("m r, k r -> m k", factor, factor))
    # η₁ = Λ_new m + ρ (η̂₁ - Λ̂ m)
    pull = nat1_hat - einx.dot("m k, k -> m", target, mean)
    nat1 = einx.dot("m k, k -> m", stepped, mean) + damping * pull
    return nat1, -0.5 * stepped


def _natural_to_whitened(natural: NaturalGuide, guide: WhitenedGuide) -> WhitenedGuide:
    r"""``guide`` with the mean and the covariance factor of ``natural``.

    One factorisation, of $\Lambda$ with rows and columns reversed. It gives
    $\Lambda = U U^\top$ with $U$ upper triangular, and $L_v = U^{-\top}$ is
    the lower Cholesky factor of $\Lambda^{-1}$.
    """
    precision = symmetrize(-2.0 * natural.nat2)
    reversed_op = lx.MatrixLinearOperator(
        precision[::-1, ::-1], lx.positive_semidefinite_tag
    )
    upper = cholesky(reversed_op).as_matrix()[::-1, ::-1]
    lower_op = lx.MatrixLinearOperator(upper.T, lx.lower_triangular_tag)
    scale_tril = solve_matrix(lower_op, jnp.eye(upper.shape[0], dtype=upper.dtype))
    # m = Λ⁻¹ η₁ = L_v L_vᵀ η₁
    mean = einx.dot("m k, n k, n -> m", scale_tril, scale_tril, natural.nat1)
    return dataclasses.replace(guide, mean=mean, scale_tril=scale_tril)


class ConjugateVI:
    r"""Natural-gradient / CVI update for sparse variational GPs.

    Operates in natural-parameter space: each `step` computes the
    per-point expected gradients and Hessians of the log-likelihood
    under $q(f_n)$, projects them into the inducing-value natural
    parameters, and applies a damped update via
    `NaturalGuide.natural_update`.

    For `GaussianLikelihood` the gradients and Hessians are
    analytical. For non-conjugate likelihoods an integrator is required
    to evaluate the expectations numerically.

    ```python
    guide = NaturalGuide.init(num_inducing=M)
    cvi = ConjugateVI(damping=0.5)

    for epoch in range(100):
        guide = cvi.step(prior, guide, GaussianLikelihood(0.1), X, y)
    ```

    While the kernel's settings are trained between the steps, pass a
    `WhitenedGuide` instead. A `NaturalGuide` holds the posterior of the inducing
    values themselves, which no longer fits after the prior has moved. The whitened
    values $v = L^{-1} u$, with $K_{ZZ} = L L^\top$, move with it. For fixed
    settings both give the same steps.

    Attributes:
        damping: Learning rate / damping factor $\rho \in (0, 1]$.
            ``1.0`` replaces the natural parameters with the target;
            ``< 1`` interpolates for stability.
        integrator: gaussx integrator for non-conjugate expected
            gradients. ``None`` is fine for `GaussianLikelihood`.
    """

    damping: float
    integrator: GaussxIntegrator | None

    def __init__(
        self,
        damping: float = 1.0,
        integrator: GaussxIntegrator | None = None,
    ) -> None:
        if not 0.0 <= damping <= 1.0:
            raise ValueError(f"damping must be in [0, 1], got {damping}.")
        self.damping = damping
        self.integrator = integrator

    def step(
        self,
        prior: SparseGPPrior,
        guide: _StepGuide,
        likelihood: Likelihood,
        X: Float[Array, "N D"],
        y: Float[Array, " N"],
        *,
        num_data: int | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> _StepGuide:
        r"""One CVI step: compute sites, project, update.

        1. Predict ``(f_loc, f_var) = guide.predict(...)``
        2. Compute per-point natural-gradient targets
           $(\lambda_n^{(1)}, \Lambda_n^{(2)})$.
        3. Project into inducing space:

        $$
        \begin{aligned}
        \hat{\eta}_1 &= \eta_1^{\text{prior}}
            + K_{ZZ}^{-1} K_{ZX}\, \lambda^{(1)}, \\
        \hat{\eta}_2 &= \eta_2^{\text{prior}}
            + K_{ZZ}^{-1} K_{ZX}\,
              \mathrm{diag}(\Lambda^{(2)})\, K_{XZ} K_{ZZ}^{-1}.
        \end{aligned}
        $$

        4. Damped update via `NaturalGuide.natural_update`.

        A likelihood that is not log-concave, such as `StudentTLikelihood`,
        has $\Lambda_n^{(2)} > 0$ at readings far from the prediction, and the
        target can then be indefinite. For such a step the update adds the
        second-order term of Lin, Schmidt & Khan (2020), with
        $\Lambda = -2 \eta_2$, $C = \Lambda - \hat\Lambda$ and damping $\rho$:

        $$
        \Lambda \leftarrow \Lambda - \rho C
            + \tfrac{\rho^2}{2} C \Lambda^{-1} C,
        $$

        which is positive definite for every $\rho \le 1$ and has the same fixed
        points. The extra precision is centred on the current mean. Such a
        likelihood still needs a small damping to converge, about 0.1 when some
        readings are tens of noise scales off. In float32 a full step can also
        push the condition number of $\Lambda$ past the $10^7$ that the dtype
        resolves.

        Both projections are sums over the data. On a random batch of $B$ out
        of $N$ observations they are scaled by $N / B$, which makes the step
        a stochastic natural gradient (Hoffman et al., 2013); it then needs a
        ``damping`` well below one.

        Args:
            prior: Sparse GP prior.
            guide: Current guide, a `NaturalGuide`, or a `WhitenedGuide` with an
                invertible ``scale_tril``.
            likelihood: Observation model.
            X: Training inputs, shape ``(N, D)``.
            y: Training targets, shape ``(N,)``.
            num_data: Size $N$ of the whole data set when ``X``, ``y`` are a
                random batch of it. ``None`` when they are all of it.
            data: Extra arrays with one row per reading, as in `svgp_elbo`.

        Returns:
            The updated guide, of the same class.

        Raises:
            ValueError: If the likelihood reads several latent functions, or a
                non-conjugate one comes without an integrator.
            TypeError: If the guide is of another class.
        """
        _check_scalar_latent(likelihood)
        if not isinstance(guide, (NaturalGuide, WhitenedGuide)):
            raise TypeError(
                "ConjugateVI.step takes a NaturalGuide or a WhitenedGuide, not a "
                f"{type(guide).__name__}."
            )
        with composite_call_context(prior.kernel):
            K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(X)

        # The guide is over the zero-mean process g; the likelihood sees
        # f = g + μ(X).
        g_loc, f_var = guide.predict(K_xz, K_zz_op, K_xx_diag)
        f_loc = g_loc + prior.mean(X)

        grad1, grad2 = self._site_gradients(likelihood, y, f_loc, f_var, X, data)

        K_zx = einx.id("n m -> m n", K_xz)  # (N, M) → (M, N)
        if isinstance(guide, WhitenedGuide):
            # The step in v = L⁻¹ u: B = L⁻¹ K_zx and p(v) = N(0, I), so
            # η₁ᵖʳⁱᵒʳ = 0 and η₂ᵖʳⁱᵒʳ = -½ I. The Cholesky factor defines v, so the
            # prior's solver doesn't apply.
            natural = NaturalGuide(*mean_chol_to_natural(guide.mean, guide._root()))
            B = solve_matrix(cholesky(K_zz_op), K_zx)
            nat2_prior = -0.5 * jnp.eye(K_zz_op.in_size(), dtype=natural.nat2.dtype)
        else:
            # B = K_zz^{-1} K_zx via gaussx_linalg.solve_matrix: one Cholesky
            # factorization shared across the matrix RHS for dense PSD
            # K_zz, structured dispatch (O(M) diagonal) otherwise, unless the
            # prior sets a solver, which then does every solve (pyrox#560).
            natural = guide
            solver = _prior_solver(prior)
            B = solve_matrix(K_zz_op, K_zx, solver=solver)
            # Prior natural parameters: p(u) = N(0, K_zz)
            # => eta1_prior = 0, eta2_prior = -0.5 K_zz^{-1}
            # K_zz^{-1} must be dense here (it seeds the dense nat2), so
            # solve against I and re-symmetrize.
            eye = jnp.eye(K_zz_op.in_size(), dtype=natural.nat2.dtype)
            nat2_prior = -0.5 * symmetrize(solve_matrix(K_zz_op, eye, solver=solver))
        nat1_prior = jnp.zeros_like(natural.nat1)

        # Project per-point site natural parameters into inducing
        # space. The site λ₁ = grad1 - g_loc * grad2 (not just grad1);
        # omitting the g_loc correction makes the update depend on the
        # current guide mean instead of being a fixed-point update. The
        # site is on g, so the prior mean stays out of it (pyrox#219).
        # Each reading of a batch stands for N / B of them.
        scale = _batch_scale(num_data, y.shape[0])
        site_lambda1 = scale * (grad1 - g_loc * grad2)
        # η̂₁ = η₁ᵖʳⁱᵒʳ + B λ⁽¹⁾,  with B: (M, N), λ⁽¹⁾: (N,) → (M,).
        nat1_hat = nat1_prior + einx.dot("m n, n -> m", B, site_lambda1)
        # η̂₂ = η₂ᵖʳⁱᵒʳ + B diag(½ grad2) Bᵀ. Fold the per-point scale into
        # B then contract the shared n axis: (M, N)·(K, N) → (M, K).
        scaled_B = einx.multiply("n, m n -> m n", 0.5 * scale * grad2, B)
        nat2_hat = nat2_prior + einx.dot("m n, k n -> m k", scaled_B, B)

        plain = natural.natural_update(nat1_hat, nat2_hat, rho=self.damping)
        # Only a site with a positive second derivative can make −2 η̂₂ indefinite.
        nat1_safe, nat2_safe = _positive_definite_step(
            natural, nat1_hat, nat2_hat, self.damping
        )
        convex = jnp.any(grad2 > 0)
        updated = dataclasses.replace(
            plain,
            nat1=jnp.where(convex, nat1_safe, plain.nat1),
            nat2=jnp.where(convex, nat2_safe, plain.nat2),
        )
        if isinstance(guide, WhitenedGuide):
            return cast(_StepGuide, _natural_to_whitened(updated, guide))
        return cast(_StepGuide, updated)

    def _site_gradients(
        self,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        f_loc: Float[Array, " N"],
        f_var: Float[Array, " N"],
        X: Float[Array, "N D"] | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        r"""Per-point ELL gradients w.r.t. the marginal mean.

        Returns ``(grad1, grad2)`` where ``grad1[n]`` is
        $\partial / \partial \mu_n \,
        \mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]$ and ``grad2[n]``
        is the second derivative.

        For `GaussianLikelihood` these are analytical. For
        non-conjugate likelihoods they are computed via JAX autodiff
        through the per-point ELL: an observation model's from the one-site
        gaussx likelihood it builds (``X`` in ``data["X"]``), any other
        `Likelihood`'s from ``log_prob`` without ``X``.
        """
        inputs = _site_inputs(likelihood, X, data, y)
        if isinstance(likelihood, GaussianLikelihood):
            _site_parameters(likelihood, y)  # shape check
            noise_var = likelihood.noise_var
            grad1 = (y - f_loc) / noise_var
            grad2 = jnp.full_like(f_loc, -1.0 / noise_var)
            return grad1, grad2

        if self.integrator is None:
            raise ValueError(
                "Non-conjugate likelihoods require an integrator for "
                "CVI. Pass integrator=GaussHermiteIntegrator(order=20)."
            )

        lik = likelihood
        if isinstance(lik, AbstractObservation):
            observation = lik
            sites: PyTree = _observation_sites(observation, y, inputs)

            def site_log_prob(f_n: Float[Array, ""], site: PyTree) -> Float[Array, ""]:
                return _site_log_prob(observation, f_n, site)

        else:
            sites = (_site_parameters(lik, y), y)

            def site_log_prob(f_n: Float[Array, ""], site: PyTree) -> Float[Array, ""]:
                return _at_site(lik, site[0]).log_prob(f_n[None], site[1][None])

        def _per_point_ell(
            mu_n: Float[Array, ""],
            var_n: Float[Array, ""],
            y_n: PyTree,
        ) -> Float[Array, ""]:
            return _site_expectation(
                self.integrator,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
                site_log_prob,
                mu_n,
                var_n,
                y_n,
            )

        grad1 = jax.vmap(jax.grad(lambda mu, v, yn: _per_point_ell(mu, v, yn)))(
            f_loc, f_var, sites
        )
        grad2 = jax.vmap(
            jax.grad(jax.grad(lambda mu, v, yn: _per_point_ell(mu, v, yn)))
        )(f_loc, f_var, sites)
        return grad1, grad2
