"""Advanced GP inference strategies for non-conjugate likelihoods.

All strategies in this module produce a Gaussian approximation to the
posterior ``q(f) = N(m, V)`` over the latent function values at the
training inputs, given a non-conjugate likelihood ``p(y | f)``. They
share the same site-based view: each likelihood factor contributes a
diagonal Gaussian *site* with natural parameters
$(\\lambda^{(1)}, \\Lambda^{(2)}) = (J - H m, -H)$. Strategies
differ only in how the per-site curvature ``H`` and effective gradient
``J`` are obtained:

================================  =======================================
Strategy                          Curvature ``H`` from
================================  =======================================
`LaplaceInference`         exact ``-d^2 log p / df^2`` at the mode
`GaussNewtonInference`     generalized Gauss-Newton
                                  (positive-semidefinite by construction)
`PosteriorLinearization`   statistical linearization under cavity
                                  via cubature
`ExpectationPropagation`   moment matching against the tilted
                                  distribution per site
`QuasiNewtonInference`     L-BFGS optimization to MAP, exact
                                  Hessian at convergence
================================  =======================================

All five accept a `pyrox_gp.GPPrior` and a scalar-latent
`pyrox_gp.Likelihood`, and return an
`ConditionedNonGaussGP` that quacks like
`pyrox_gp.ConditionedGP` (``predict``, ``predict_mean``,
``predict_var``).

Everything here is pure JAX and ``equinox``-compatible (jit / grad /
vmap). The heavy lifting — cavity arithmetic, natural-parameter
updates, GGN curvature, Cholesky solves — comes from
`gaussx`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Literal

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpyro
import optimistix as optx
from argminax.solve import laplace_mode_covariance, site_fixed_point
from gaussx_infer import (
    AbstractIntegrator,
    GaussHermiteIntegrator,
    GaussianState,
    PredictionCache,
    SitePosterior,
    cavity_distribution,
    damped_natural_update,
    ep_tilted_moments,
    moment_match,
    newton_update,
    predict_variance,
    site_log_evidence,
    site_posterior,
)
from gaussx_linalg import (
    AbstractLogdetStrategy,
    AbstractPreconditioner,
    AbstractSolverStrategy,
    DenseSolver,
    safe_cholesky,
    symmetrize,
)
from jaxtyping import Array, Bool, Float, Int, PyTree
from pyrox.likelihoods import AbstractObservation, _at_site, _site_parameters

from pyrox_gp._inference import (
    _check_scalar_latent,
    _per_site_expectation,
    _site_inputs,
)
from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, try_freeze_kernel
from pyrox_gp._likelihoods import _observation_sites, _site_log_prob
from pyrox_gp._protocols import Kernel, Likelihood
from pyrox_gp._solvers import compose_solver_fields


if TYPE_CHECKING:
    from pyrox_gp._models import GPPrior


# --- marginal variances ----------------------------------------------------


_VarianceMethod = Literal["auto", "exact", "stochastic"]
_VARIANCE_METHODS = ("auto", "exact", "stochastic")
_VarianceEstimator = Literal["auto", "sbpv", "spv"]
_VARIANCE_ESTIMATORS = ("auto", "sbpv", "spv")
# The size above which gaussx's "auto" variance turns stochastic for an
# iterative solver (`gaussx_infer.SitePosterior.variance`, `gaussx_linalg.diag_inv`).
_EXACT_VARIANCE_MAX_SIZE = 2048
# The cavity clamps of a stochastic variance (pyrox#552): at most
# (1 − 10⁻³) / λ, so that the cavity precision 1 / σ² − λ stays positive,
# and at least 10⁻⁶ diag(K), so that a noisy estimate near zero cannot
# make the cavity precision infinite.
_CAVITY_CEILING = 1.0 - 1e-3
_CAVITY_FLOOR = 1e-6


class _MarginalVariance(eqx.Module):
    """How a fit computes its marginal variances, resolved for one prior.

    ``method`` is ``"exact"`` (a dense Cholesky, or $N$ solves in batches of
    ``batch_size``) or ``"stochastic"`` (the ``estimator`` of
    `gaussx_infer.SitePosterior.variance_and_error` over ``num_probes`` solves,
    with one ``key`` for the whole fit, so the estimate is a fixed function
    of the sites).
    """

    method: Literal["exact", "stochastic"] = eqx.field(static=True, default="exact")
    estimator: Literal["sbpv", "spv"] = eqx.field(static=True, default="sbpv")
    num_probes: int = eqx.field(static=True, default=100)
    batch_size: int = eqx.field(static=True, default=32)
    key: Array | None = None

    def _stochastic_key(self) -> Array:
        if self.key is None:
            raise ValueError(
                "The stochastic marginal variances need a PRNG key: pass "
                "fit(..., key=...), or variance='exact'."
            )
        return self.key

    def __call__(self, posterior: SitePosterior) -> Float[Array, " N"]:
        """diag(Σ_f|y), exact or stochastic and clamped at zero."""
        if self.method == "exact":
            return posterior.variance(method="exact", batch_size=self.batch_size)
        return posterior.variance(
            method="stochastic",
            num_probes=self.num_probes,
            estimator=self.estimator,
            key=self._stochastic_key(),
        )

    def cavity(
        self, posterior: SitePosterior, prior_variance: Float[Array, " N"]
    ) -> Float[Array, " N"]:
        """diag(Σ_f|y) for the cavities: exact, or stochastic with both clamps."""
        if self.method == "exact":
            return self(posterior)
        estimate, _ = posterior.variance_and_error(
            num_probes=self.num_probes,
            estimator=self.estimator,
            key=self._stochastic_key(),
        )
        return _clamp_cavity_variance(
            estimate, posterior.site_precision, prior_variance
        )


def _clamp_cavity_variance(
    estimate: Float[Array, " N"],
    site_precision: Float[Array, " N"],
    prior_variance: Float[Array, " N"],
) -> Float[Array, " N"]:
    r"""A stochastic marginal variance clamped for a cavity (pyrox#552).

    $$
    10^{-6} [K]_{nn} \le \sigma_n^2 \le (1 - 10^{-3}) / \lambda_n
    $$

    The exact variance satisfies $\sigma_n^2 < 1 / \lambda_n$, so the cavity
    precision $1 / \sigma_n^2 - \lambda_n$ is positive; an estimate does
    not, and its error is amplified exactly there. Where the two bounds
    cross (a site far stronger than the prior), the upper one wins.
    """
    lower = _CAVITY_FLOOR * prior_variance
    upper = _CAVITY_CEILING / site_precision
    return jnp.minimum(jnp.maximum(estimate, lower), upper)


def _check_variance_options(strategy: str, variance: str, estimator: str) -> None:
    """Reject a ``variance`` or ``estimator`` that is not one of its options."""
    if variance not in _VARIANCE_METHODS:
        raise ValueError(
            f"{strategy}: variance must be 'auto', 'exact' or 'stochastic', "
            f"got {variance!r}."
        )
    if estimator not in _VARIANCE_ESTIMATORS:
        raise ValueError(
            f"{strategy}: estimator must be 'auto', 'sbpv' or 'spv', got {estimator!r}."
        )


def _untagged(operator: lx.AbstractLinearOperator) -> lx.AbstractLinearOperator:
    while isinstance(operator, lx.TaggedLinearOperator):
        operator = operator.operator
    return operator


def _marginal_variance(
    strategy: LaplaceInference
    | GaussNewtonInference
    | PosteriorLinearization
    | ExpectationPropagation,
    solver: AbstractSolverStrategy,
    prior_cov: lx.AbstractLinearOperator,
    key: Array | None,
) -> _MarginalVariance:
    """The strategy's ``variance`` and ``estimator``, resolved for this prior.

    ``"auto"`` is exact for a dense solver, and for an iterative one up to
    N = 2048; stochastic above, as in `gaussx_infer.SitePosterior.variance`. The
    ``"auto"`` estimator is SBPV (the more accurate) for a prior that is one
    dense matrix, whose draws need no extra densifying, and SPV otherwise,
    which needs only products with K and so keeps a matrix-free prior
    matrix-free. The stochastic key is ``fold_in(key, 1)``, so it is
    independent of the probes the same ``key`` gives a stochastic
    log-determinant.
    """
    method = strategy.variance
    size = prior_cov.in_structure().shape[0]
    if method == "auto":
        exact = isinstance(solver, DenseSolver) or size <= _EXACT_VARIANCE_MAX_SIZE
        method = "exact" if exact else "stochastic"
    estimator = strategy.estimator
    if estimator == "auto":
        dense = isinstance(_untagged(prior_cov), lx.MatrixLinearOperator)
        estimator = "sbpv" if dense else "spv"
    return _MarginalVariance(
        method=method,
        estimator=estimator,
        num_probes=strategy.num_probes,
        batch_size=strategy.batch_size,
        key=None if key is None or method == "exact" else jr.fold_in(key, 1),
    )


# --- result type ---------------------------------------------------------


class ConditionedNonGaussGP(eqx.Module):
    r"""GP conditioned on a non-Gaussian likelihood via an advanced strategy.

    Equivalent role to `pyrox_gp.ConditionedGP` but the posterior over
    training latents is the Gaussian of diagonal sites, a
    `gaussx_infer.SitePosterior`: any site-based approximation of $p(f \mid y)$
    looks like a Gaussian-likelihood regression with per-point noise
    variance $d_n = 1 / \lambda_n$ and targets
    $\mu_{\text{site},n} = \lambda^{(1)}_n / \lambda_n$, so with
    $A = K + \mathrm{diag}(d)$ the fit keeps the weights
    $w = A^{-1} (\mu_\text{site} - \mu_f)$ and predicts with

    $$
    \mu_* = \mu(X_*) + K_{*X} w, \qquad
    \sigma_*^2 = k_{**} - k_*^\top A^{-1} k_* ,
    $$

    through the solver of the fit: triangular solves with the Cholesky
    factor of $A$ kept from the fit on the dense path, one solve per test
    point with an iterative solver, so a matrix-free prior stays matrix-free.

    The kernel's hyperparameters are those the fit used (pyrox#551): the fit
    resolves them once, and `predict` reuses them. Before pyrox#551 each
    ``predict`` evaluated the prior's kernel again, so a kernel with priors
    drew new hyperparameters there; refit to resample.

    Attributes:
        prior: The `GPPrior` the fit was given.
        y: Training targets (kept for round-trip / diagnostics).
        site_posterior: The `gaussx_infer.SitePosterior` of the fitted sites: the
            prior covariance, the sites, the weights $w$, the posterior mean
            and the solver (with the Cholesky factor of $A$ on the dense
            path).
        log_marginal_approx: Approximate log marginal likelihood
            (the scalar each strategy reports — interpretation is
            strategy-specific; see the per-class docstring).
        n_iter: Iterations used by the strategy, a scalar integer array,
            so a fit runs under ``jax.jit`` and ``jax.vmap``.
        converged: Whether the convergence tolerance was met, a scalar
            boolean array; with an iterative solver it is also false when an
            inner solve of a Newton fit missed its tolerance.
        kernel: The prior's kernel with the hyperparameters of the fit, a
            plain kernellib kernel (``frozen()``); a kernel that cannot be
            frozen is kept as it is and evaluated once per ``predict``.
        marginal_variance: How `q_var` is computed: exactly, or by the
            stochastic estimate of `gaussx_infer.SitePosterior.variance` with the
            fit's estimator, probes and key (gaussx#827).
    """

    prior: GPPrior
    y: Float[Array, " N"]
    site_posterior: SitePosterior
    log_marginal_approx: Float[Array, ""]
    n_iter: Int[Array, ""]
    converged: Bool[Array, ""]
    kernel: Kernel
    marginal_variance: _MarginalVariance = eqx.field(
        default_factory=lambda: _MarginalVariance()
    )

    @property
    def batch_size(self) -> int:
        """Solves vectorised together for the exact variances of an iterative fit."""
        return self.marginal_variance.batch_size

    @property
    def site_nat1(self) -> Float[Array, " N"]:
        r"""The site information $\lambda^{(1)} = \lambda \odot \mu_\text{site}$."""
        return self.site_posterior.site_information

    @property
    def site_nat2(self) -> Float[Array, " N"]:
        r"""The site precisions $\lambda$, all positive."""
        return self.site_posterior.site_precision

    @property
    def q_mean(self) -> Float[Array, " N"]:
        r"""The posterior mean $\mu_f + K w$ at the training inputs."""
        return self.site_posterior.mean

    @property
    def solver(self) -> AbstractSolverStrategy | None:
        """The iterative solver the fit used; ``None`` for a dense fit.

        A dense fit predicts by the Cholesky factor of $A$ kept from the fit,
        an iterative one by one solve per test point through this solver.
        """
        solver = self.site_posterior.solver
        return None if isinstance(solver, DenseSolver) else solver

    @property
    def q_var(self) -> Float[Array, " N"]:
        r"""The posterior marginal variances $\mathrm{diag}(K - K A^{-1} K)$.

        Computed when read, so a fit that needs only the mean or the
        evidence does no extra solves: triangular solves with the kept
        factor on the dense path, $N$ solves (``batch_size`` at a time) with
        an iterative solver, or, for a fit whose ``variance`` resolved to
        ``"stochastic"``, ``num_probes`` solves and the estimate of
        `gaussx_infer.SitePosterior.variance`, clamped at zero.

        Raises:
            ValueError: For stochastic variances of a fit given no ``key``.
        """
        return self.marginal_variance(self.site_posterior)

    def _predict(
        self, X_star: Float[Array, "M D"], *, variance: bool
    ) -> tuple[Float[Array, " M"], Float[Array, " M"] | None]:
        """The predictive mean and, if asked, the marginal variances."""
        kernel = self.kernel
        posterior = self.site_posterior
        # a no-op for a frozen kernel; one draw for one that could not be
        with composite_call_context(kernel):
            K_cross = kernel(X_star, self.prior.X)
            K_diag = kernel.diag(X_star) if variance else None
            prior_mean_test = self.prior.mean(X_star)
        # μ_* = μ(X_*) + K_{*X} w,  K_{*X}: (M, N), w: (N,) → (M,)
        mean = prior_mean_test + einx.dot("m n, n -> m", K_cross, posterior.weights)
        if K_diag is None:
            return mean, None
        cache = PredictionCache(
            alpha=posterior.weights,
            operator=posterior.system,
            factor=posterior.factor,
        )
        # σ²_* = k_** − k_*ᵀ A⁻¹ k_*
        var = predict_variance(cache, K_cross, K_diag, solver=posterior.solver)
        return mean, jnp.maximum(var, 0.0)

    def predict_mean(self, X_star: Float[Array, "M D"]) -> Float[Array, " M"]:
        r"""$\mu_* = \mu(X_*) + K_{*X} w$, from the weights of the fit."""
        return self._predict(X_star, variance=False)[0]

    def predict_var(self, X_star: Float[Array, "M D"]) -> Float[Array, " M"]:
        r"""$k_{**} - k_*^\top (K + \mathrm{diag}(1/\lambda))^{-1} k_*$."""
        var = self._predict(X_star, variance=True)[1]
        assert var is not None
        return var

    def predict(
        self, X_star: Float[Array, "M D"]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        """Joint mean / marginal-variance prediction at ``X_star``.

        Both use the hyperparameters of the fit, so the pair is
        self-consistent and a kernel with priors registers no new site.
        """
        mean, var = self._predict(X_star, variance=True)
        assert var is not None
        return mean, var


# --- helpers -------------------------------------------------------------


_MATRIX_FREE_EPIC = "https://github.com/jejjohnson/pyrox/issues/353"


def _reject_matrix_free(prior: GPPrior) -> None:
    """Refuse ``GPPrior(matrix_free=True)`` in `QuasiNewtonInference`.

    A matrix-free prior promises never to form the N × N kernel matrix, and
    the quasi-Newton search whitens with a Cholesky root of it (pyrox#549).
    Laplace, Gauss-Newton (pyrox#551), posterior linearisation and EP
    (pyrox#552) solve through the prior's solver and accept it. Raising
    keeps that promise instead of allocating ``K`` silently.
    """
    if not prior.matrix_free:
        return
    raise ValueError(
        "QuasiNewtonInference does not support GPPrior(matrix_free=True): it "
        "whitens its L-BFGS search with a Cholesky root of the kernel matrix, "
        "so it never accepts a matrix-free prior; LaplaceInference with an "
        "iterative solver is the matrix-free route (pyrox#551). Use "
        f"matrix_free=False for this fit. See {_MATRIX_FREE_EPIC}."
    )


def _prior_K(prior: GPPrior) -> Float[Array, "N N"]:
    with composite_call_context(prior.kernel):
        K = prior.kernel(prior.X, prior.X)
    return K.at[jnp.diag_indices_from(K)].add(
        resolve_jitter(prior.jitter, jnp.diagonal(K))
    )


def _one_site(site: PyTree) -> PyTree:
    """One site's data with a leading site axis of length one on every leaf."""
    return jax.tree.map(lambda leaf: leaf[None], site)


def _per_point_grad_hess(
    log_prob_per_point: Callable[[Float[Array, " N"], PyTree], Float[Array, " N"]],
    f: Float[Array, " N"],
    y: PyTree,
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    r"""Per-point ``g_n = d log p_n / df_n`` and ``h_n = d^2 log p_n / df_n^2``.

    ``log_prob_per_point`` must be vectorized over ``f`` and return one
    log-density per observation (no sum). For scalar likelihoods the
    Hessian is diagonal in ``f`` so per-point second derivatives suffice.
    ``y`` is the per-site data of `_site_data`, a leading site axis on
    every leaf.
    """

    def per_n(f_n: Float[Array, ""], y_n: PyTree) -> Float[Array, ""]:
        return log_prob_per_point(f_n[None], _one_site(y_n))[0]

    g = jax.vmap(jax.grad(per_n))(f, y)
    h = jax.vmap(jax.grad(jax.grad(per_n)))(f, y)
    return g, h


def _psd_operator(M: Float[Array, "N N"]) -> lx.AbstractLinearOperator:
    """Wrap a symmetric PSD array as a tagged ``lineax`` operator."""
    return lx.MatrixLinearOperator(M, lx.positive_semidefinite_tag)


def _psd_safe_cholesky(M: Float[Array, "N N"]) -> Float[Array, "N N"]:
    """Symmetrize ``M`` then call `gaussx_linalg.safe_cholesky`.

    ``gaussx_linalg.safe_cholesky`` runs an adaptive ``while_loop`` that
    multiplies a diagonal jitter from ``1e-8`` to ``1e-2`` until the
    Cholesky succeeds (or returns NaNs after 5 retries). It does not
    symmetrize its input, so we do that here before wrapping ``M`` as
    a PSD `lineax` operator. Float32 + densely-packed kernel
    inputs is the realistic failure case this guards against.
    """
    return safe_cholesky(_psd_operator(symmetrize(M)))


def _site_data(
    lik: Likelihood,
    y: Float[Array, " N"],
    X: Float[Array, "N D"],
    data: Mapping[str, Array] | None = None,
) -> PyTree:
    """The per-site data `_log_prob_per_point_factory`'s function reads.

    Those of `_observation_sites` for an observation model, whose `build`
    reads its inputs from ``data["X"]``, beside the caller's extra arrays; ``y``
    for any other `Likelihood`, whose ``log_prob`` these strategies never hand
    ``X``. Both come with the parameters that hold one value per reading
    (`_site_parameters`).
    """
    inputs = _site_inputs(lik, X, data, y)
    if isinstance(lik, AbstractObservation):
        return _observation_sites(lik, y, inputs)
    return _site_parameters(lik, y), y


def _log_prob_per_point_factory(
    lik: Likelihood,
) -> Callable[[Float[Array, " N"], PyTree], Float[Array, " N"]]:
    """Wrap the likelihood so it returns per-point log-densities.

    pyrox's ``Likelihood.log_prob`` is summed over points by convention.
    For per-site curvature we need the unsummed per-point quantity,
    which we compute via ``vmap`` over the scalar log-density. An
    observation model's comes from the one-site gaussx likelihood it
    builds (`_site_log_prob`), on the per-site data of `_site_data`.
    """
    if isinstance(lik, AbstractObservation):
        observation = lik

        def per_one(f_n: Float[Array, ""], site: PyTree) -> Float[Array, ""]:
            return _site_log_prob(observation, f_n, site)

    else:

        def per_one(f_n: Float[Array, ""], site: PyTree) -> Float[Array, ""]:
            parameters_n, y_n = site
            return _at_site(lik, parameters_n).log_prob(f_n[None], y_n[None])

    def per_point(f: Float[Array, " N"], sites: PyTree) -> Float[Array, " N"]:
        return jax.vmap(per_one)(f, sites)

    return per_point


def _strategy_solver(
    strategy: LaplaceInference
    | GaussNewtonInference
    | PosteriorLinearization
    | ExpectationPropagation,
    prior: GPPrior,
) -> AbstractSolverStrategy:
    """The strategy's solver, each unset field taken from the prior.

    ``solver``, ``preconditioner`` and ``logdet`` fall back one by one to
    the prior's fields, and the three are composed by
    `gaussx_linalg.compose_solver`; none set on either is `gaussx_linalg.DenseSolver`.
    """
    return compose_solver_fields(
        type(strategy).__name__,
        prior.solver if strategy.solver is None else strategy.solver,
        prior.preconditioner
        if strategy.preconditioner is None
        else strategy.preconditioner,
        prior.logdet if strategy.logdet is None else strategy.logdet,
    )


def _fitted_kernel(prior: GPPrior) -> Kernel:
    """The prior's kernel with its hyperparameters resolved, for `predict`.

    Called inside the fit's `composite_call_context`, so the draw is the fit's. A
    kernel with no plain kernellib counterpart comes back unchanged.
    """
    frozen = try_freeze_kernel(prior.kernel)
    return prior.kernel if frozen is None else frozen


def _newton_fit(
    strategy: LaplaceInference | GaussNewtonInference,
    prior: GPPrior,
    likelihood: Likelihood,
    y: Float[Array, " N"],
    key: Array | None,
    data: Mapping[str, Array] | None,
) -> ConditionedNonGaussGP:
    """Damped Newton to the Laplace mode, on `argminax.solve.laplace_mode_covariance`.

    The loop is a ``lax.while_loop`` and the mode is implicitly
    differentiable, so the fit runs under ``jax.jit`` and ``jax.vmap`` and a
    gradient does not unroll it. Every solve against
    $A = K + \\mathrm{diag}(1 / \\lambda)$ goes through the composed solver,
    on the prior's own operator, so a matrix-free prior with an iterative
    solver never forms $K$. The sites, the posterior and the evidence
    (`gaussx_infer.site_log_evidence`) at the mode come from argminax too; the
    marginal variances wait until `ConditionedNonGaussGP.q_var` is read,
    exact or stochastic as the strategy's ``variance`` resolves.
    """
    _check_scalar_latent(likelihood)
    solver = _strategy_solver(strategy, prior)
    # one hyperparameter draw for the operator, the mean and the predictions
    with composite_call_context(prior.kernel):
        prior_cov = prior._prior_operator()
        prior_mean = jnp.asarray(prior.mean(prior.X))
        kernel = _fitted_kernel(prior)
    marginal_variance = _marginal_variance(strategy, solver, prior_cov, key)
    log_prob_per_point = _log_prob_per_point_factory(likelihood)
    site_data = _site_data(likelihood, y, prior.X, data)
    fit = laplace_mode_covariance(
        prior_cov,
        prior_mean,
        lambda f: log_prob_per_point(f, site_data),
        max_iter=strategy.max_iter,
        tol=strategy.tol,
        damping=strategy.damping,
        precision_floor=strategy.precision_floor,
        adjoint=strategy.adjoint,
        solver=solver,
        with_variance=False,
        key=key,
    )
    assert fit.log_marginal is not None  # with_log_marginal defaults to True
    return ConditionedNonGaussGP(
        prior=prior,
        y=y,
        site_posterior=fit.site_posterior,
        log_marginal_approx=fit.log_marginal,
        n_iter=fit.n_iter,
        converged=fit.converged,
        kernel=kernel,
        marginal_variance=marginal_variance,
    )


# --- Laplace -------------------------------------------------------------


class LaplaceInference(eqx.Module):
    r"""Laplace approximation via Newton iteration on the log posterior.

    Iterates the standard GP-Laplace fixed-point loop (Rasmussen &
    Williams Algorithm 3.1): at each iteration evaluate per-point
    gradient $g$ and Hessian diagonal $h$ of $\log p(y \mid f)$, set the
    sites $\lambda_n = \max(-h_n, \epsilon)$ and
    $\lambda_n \mu_{\text{site},n} = g_n + \lambda_n f_n$ (floor $\epsilon$,
    ``precision_floor``), and move $f$ towards the posterior mean of those
    sites, $\mu_f + K A^{-1} (\mu_\text{site} - \mu_f)$ with
    $A = K + \mathrm{diag}(1 / \lambda)$.

    The loop is `argminax.solve.laplace_mode_covariance`, a
    ``lax.while_loop`` with an implicitly differentiable mode, so ``fit``
    runs under ``jax.jit`` and ``jax.vmap``; close over the prior, whose
    kernel registry does not survive being passed through a transform.
    Every solve against $A$, in the loop, at the mode and in `predict`, goes
    through the solver composed from ``solver``, ``preconditioner`` and
    ``logdet`` (each unset one taken from the prior), on the prior's own
    operator, so ``GPPrior(matrix_free=True)`` with an iterative solver
    never forms the $N \times N$ kernel matrix (pyrox#551).

    The reported ``log_marginal_approx`` is the Laplace evidence
    `gaussx_infer.site_log_evidence` at the mode,

    $$
    \log p(y) \approx \sum_n \log p(y_n \mid m_n)
      - \tfrac12 (m - \mu_f)^\top K^{-1} (m - \mu_f)
      - \tfrac12 \log \lvert I + \Lambda^{1/2} K \Lambda^{1/2} \rvert ,
    $$

    with $m$ the posterior mean of the sites at the mode, computed without
    $K^{-1}$. A dense solver (the default) gives it exactly; a stochastic
    log-determinant (CG's own SLQ, `gaussx_linalg.BBMMSolver`) gives the equal
    pseudo-observation form, an estimate whose probes come from the ``key``
    of `fit`. Pass ``logdet=gaussx_linalg.DenseLogdet()`` beside CG for an exact
    evidence at moderate $N$.

    With an iterative solver, give it a tolerance at least ten times tighter
    than ``tol`` (the loop cannot resolve a step below the solves'
    residual). An inner solve that misses its tolerance makes ``converged``
    false; the variances and the evidence solve through the solver itself,
    which raises at ``max_steps`` when built with ``throw=True``, so inside
    a sampler build it with ``throw=False``.

    Attributes:
        max_iter: Newton iterations. Default ``20``.
        tol: ``inf``-norm convergence tolerance on ``f``. Default ``1e-6``.
        damping: Step-size in (0, 1] applied to each Newton update:
            ``f_{k+1} = (1 - alpha) f_k + alpha f_k^{Newton}``. Default
            ``1.0`` (full Newton step). Drop below 1 for non-log-concave
            likelihoods where pure Newton oscillates.
        precision_floor: Lower bound on the diagonal precision to keep
            ``K + 1/Λ`` well-conditioned even for log-concave-but-flat
            likelihoods (e.g. Bernoulli at extreme logits). Default
            ``1e-6``.
        solver: The solve of $A$; ``None`` takes the prior's ``solver``.
        preconditioner: The preconditioner of an iterative ``solver``;
            ``None`` takes the prior's. A lazy one
            (``gaussx_linalg.NystromPreconditioner.lazy``) reads the site variances
            from the system at every Newton step.
        logdet: The log-determinant of the evidence; ``None`` takes the
            prior's (and, if that is unset too, the solver's own). The three
            are composed by `gaussx_linalg.compose_solver`; none set on either side
            is `gaussx_linalg.DenseSolver`.
        adjoint: How the mode is differentiated, an
            ``optimistix.ImplicitAdjoint``; ``None`` is argminax's
            matrix-free GMRES tangent solve.
        variance: How `ConditionedNonGaussGP.q_var` computes the marginal
            variances, ``"auto"``, ``"exact"`` or ``"stochastic"``.
            ``"auto"`` is exact for a dense solver, and for an iterative one
            up to $N = 2048$; above, it is the stochastic estimate of
            `gaussx_infer.SitePosterior.variance` (gaussx#827), which needs the
            ``key`` of `fit`. The Newton loop itself needs no variances.
        estimator: The stochastic estimator, ``"auto"``, ``"sbpv"`` or
            ``"spv"``. ``"auto"`` is SBPV (draws from the prior and the
            sites, the more accurate) on a dense prior and SPV (sign probes,
            products with $K$ only) on any other, so a matrix-free prior is
            never densified.
        num_probes: Draws or probes of the stochastic variance, one solve
            each. Default ``100``.
        batch_size: Solves vectorised together for the exact variances of
            an iterative solver. Default ``32``.
    """

    max_iter: int = eqx.field(static=True, default=20)
    tol: float = eqx.field(static=True, default=1e-6)
    damping: float = eqx.field(static=True, default=1.0)
    precision_floor: float = eqx.field(static=True, default=1e-6)
    solver: AbstractSolverStrategy | None = None
    preconditioner: AbstractPreconditioner | None = None
    logdet: AbstractLogdetStrategy | None = None
    adjoint: optx.ImplicitAdjoint | None = None
    variance: _VarianceMethod = eqx.field(static=True, default="auto")
    estimator: _VarianceEstimator = eqx.field(static=True, default="auto")
    num_probes: int = eqx.field(static=True, default=100)
    batch_size: int = eqx.field(static=True, default=32)

    def __check_init__(self) -> None:
        _check_variance_options("LaplaceInference", self.variance, self.estimator)

    def fit(
        self,
        prior: GPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        key: Array | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussGP:
        r"""Fit the Laplace approximation at the mode of $p(f \mid y)$.

        Args:
            prior: The `GPPrior`, dense or ``matrix_free=True``.
            likelihood: A scalar-latent `Likelihood`.
            y: Observations, shape ``(N,)``.
            key: PRNG key of a stochastic log-determinant in the evidence
                (CG's SLQ, `gaussx_linalg.BBMMSolver`); ``None`` uses the solver's
                own seed. Ignored by an exact log-determinant. Stochastic
                marginal variances use ``fold_in(key, 1)``, and without a
                key `ConditionedNonGaussGP.q_var` raises for them.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussGP` at the mode.

        Examples:
            >>> import gaussx_infer
            >>> import gaussx_linalg
            >>> import jax
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> from pyrox_gp import RBF, BernoulliLikelihood, GPPrior
            >>> from pyrox_gp import LaplaceInference
            >>> X = jnp.linspace(-2.0, 2.0, 10)[:, None]
            >>> y = (X[:, 0] > 0.0).astype(X.dtype)
            >>> # CG on a matrix-free prior: K is never formed, and the
            >>> # evidence is CG's stochastic Lanczos estimate from the key
            >>> prior = GPPrior(kernel=RBF(), X=X, matrix_free=True)
            >>> solver = gaussx_linalg.CGSolver(rtol=1e-10, atol=1e-10)
            >>> strategy = LaplaceInference(solver=solver)
            >>> fit = jax.jit(
            ...     lambda labels: strategy.fit(
            ...         prior, BernoulliLikelihood(), labels, key=jr.key(0)
            ...     )
            ... )(y)
        """
        return _newton_fit(self, prior, likelihood, y, key, data)


# --- Gauss-Newton --------------------------------------------------------


class GaussNewtonInference(eqx.Module):
    r"""Gauss-Newton inference: Newton loop with PSD-projected curvature.

    Identical to `LaplaceInference` for log-concave likelihoods,
    where ``-d^2 log p / df^2`` is already positive. For non-log-concave
    likelihoods (e.g. `StudentTLikelihood`, where the Hessian
    becomes positive in the tails) GN aggressively floors the curvature
    to a strictly-positive value via ``precision_floor``, guaranteeing a
    PSD site precision and stable Newton steps. Laplace uses the same
    floor but typically with a smaller default.

    For Bernoulli / Poisson the Fisher information equals the negative
    Hessian, so GGN ≡ Laplace; for StudentT the floor matters. The loop is
    the same `argminax.solve.laplace_mode_covariance` call, so ``fit`` runs
    under ``jax.jit`` and ``jax.vmap``, and it takes the same ``solver``,
    ``preconditioner`` and ``logdet`` as `LaplaceInference`, falling back to
    the prior's, so a matrix-free prior with an iterative solver never forms
    the kernel matrix (pyrox#551).

    Attributes:
        max_iter: Iterations. Default ``20``.
        tol: ``inf``-norm convergence tolerance on ``f``. Default ``1e-6``.
        damping: Step-size in (0, 1] applied to each Newton update.
            Default ``1.0`` (full Newton step). Drop below 1 for
            non-log-concave likelihoods where pure Newton oscillates.
        precision_floor: Lower bound on the diagonal precision. Default
            ``1e-3`` — larger than `LaplaceInference` to ensure
            stable updates on non-log-concave likelihoods.
        solver: As in `LaplaceInference`; ``None`` takes the prior's.
        preconditioner: As in `LaplaceInference`.
        logdet: As in `LaplaceInference`.
        adjoint: As in `LaplaceInference`.
        variance: As in `LaplaceInference`.
        estimator: As in `LaplaceInference`.
        num_probes: As in `LaplaceInference`.
        batch_size: As in `LaplaceInference`.
    """

    max_iter: int = eqx.field(static=True, default=20)
    tol: float = eqx.field(static=True, default=1e-6)
    damping: float = eqx.field(static=True, default=1.0)
    precision_floor: float = eqx.field(static=True, default=1e-3)
    solver: AbstractSolverStrategy | None = None
    preconditioner: AbstractPreconditioner | None = None
    logdet: AbstractLogdetStrategy | None = None
    adjoint: optx.ImplicitAdjoint | None = None
    variance: _VarianceMethod = eqx.field(static=True, default="auto")
    estimator: _VarianceEstimator = eqx.field(static=True, default="auto")
    num_probes: int = eqx.field(static=True, default=100)
    batch_size: int = eqx.field(static=True, default=32)

    def __check_init__(self) -> None:
        _check_variance_options("GaussNewtonInference", self.variance, self.estimator)

    def fit(
        self,
        prior: GPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        key: Array | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussGP:
        """Fit the Gauss-Newton approximation; as `LaplaceInference.fit`.

        Args:
            prior: The `GPPrior`, dense or ``matrix_free=True``.
            likelihood: A scalar-latent `Likelihood`.
            y: Observations, shape ``(N,)``.
            key: PRNG key of a stochastic log-determinant in the evidence,
                ignored by an exact one, and of stochastic marginal
                variances, as in `LaplaceInference.fit`.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussGP` at the mode.
        """
        return _newton_fit(self, prior, likelihood, y, key, data)


# --- Posterior linearization and EP: the site loop ------------------------


_SiteNaturals = tuple[Float[Array, " N"], Float[Array, " N"]]


def _site_marginals(
    sites: _SiteNaturals,
    prior_mean: Float[Array, " N"],
    prior_cov: lx.AbstractLinearOperator,
    prior_variance: Float[Array, " N"],
    solver: AbstractSolverStrategy,
    marginal_variance: _MarginalVariance,
) -> tuple[SitePosterior, Float[Array, " N"]]:
    """The site posterior of ``sites`` and its marginal variances for the cavities."""
    information, precision = sites
    posterior = site_posterior(
        prior_mean, prior_cov, information, precision, solver=solver
    )
    return posterior, marginal_variance.cavity(posterior, prior_variance)


def _fit_cavity_sites(
    strategy: PosteriorLinearization | ExpectationPropagation,
    prior: GPPrior,
    likelihood: Likelihood,
    y: Float[Array, " N"],
    key: Array | None,
    data: Mapping[str, Array] | None,
) -> ConditionedNonGaussGP:
    """The fit PL and EP share; they differ only in ``strategy._update``.

    The first update forms its cavities from the prior marginals, with every
    site at ``(0, precision_floor)``; every later one, inside
    `argminax.solve.site_fixed_point`, from the site posterior of the
    current sites (`gaussx_infer.site_posterior`). The evidence is
    `gaussx_infer.site_log_evidence` at the posterior mean, of the
    likelihood, or of the scaled EP sites for
    ``ExpectationPropagation(evidence="ep")``.

    Stochastic marginal variances use one key for the whole fit, so the
    update is a fixed function of the sites and the stopping test can pass;
    ``converged`` then refers to that surrogate.
    """
    _check_scalar_latent(likelihood)
    solver = _strategy_solver(strategy, prior)
    size = prior.X.shape[0]
    # one hyperparameter draw for the operator, the mean and the predictions
    with composite_call_context(prior.kernel):
        prior_cov = prior._prior_operator()
        prior_mean = jnp.asarray(prior.mean(prior.X))
        kernel = _fitted_kernel(prior)
    marginal_variance = _marginal_variance(strategy, solver, prior_cov, key)
    if marginal_variance.method == "stochastic" and key is None:
        raise ValueError(
            f"{type(strategy).__name__}: the marginal variances are stochastic "
            f"(variance={strategy.variance!r} with an iterative solver at "
            f"N = {size}), and their probes need a PRNG key: pass "
            "fit(..., key=...), or variance='exact', which costs N solves per "
            "iteration in batches of batch_size."
        )
    site_data = _site_data(likelihood, y, prior.X, data)
    dtype = prior_cov.in_structure().dtype
    # [K]ₙₙ: the first cavities, and the floor of a stochastic variance. In
    # the operator's dtype: lineax gives the jitter's I a default-float
    # diagonal, which under x64 would turn float32 sites into float64 ones.
    prior_variance = lx.diagonal(prior_cov).astype(dtype)

    # zero sites with precision ε: the first cavity is the prior
    sites = (
        jnp.zeros(size, dtype=dtype),
        jnp.full((size,), strategy.precision_floor, dtype=dtype),
    )
    first = min(strategy.max_iter, 1)
    if first:
        sites = strategy._update(
            sites, prior_mean, prior_variance, likelihood, site_data
        )
    if strategy.max_iter > first:
        fit = site_fixed_point(
            strategy._step,
            sites,
            (
                prior_mean,
                prior_cov,
                prior_variance,
                solver,
                marginal_variance,
                likelihood,
                site_data,
            ),
            max_iter=strategy.max_iter - first,
            tol=strategy.tol,
            adjoint=strategy.adjoint,
        )
        sites, n_steps, converged = fit.sites, fit.n_iter, fit.converged
    else:
        # the first update was the whole budget, and no stopping test ran
        n_steps, converged = jnp.asarray(0), jnp.asarray(False)

    information, precision = sites
    posterior = site_posterior(
        prior_mean, prior_cov, information, precision, solver=solver
    )
    if isinstance(strategy, ExpectationPropagation) and strategy.evidence == "ep":
        variance = marginal_variance.cavity(posterior, prior_variance)
        # ∑ₙ log c̃ₙ + bₙ mₙ − ½ λₙ mₙ², the scaled sites at the posterior mean
        log_lik = strategy._scaled_sites(posterior, variance, likelihood, site_data)
    else:
        # ∑ₙ log p(yₙ ∣ mₙ) at the posterior mean
        log_prob = _log_prob_per_point_factory(likelihood)
        log_lik = log_prob(posterior.mean, site_data).sum()
    return ConditionedNonGaussGP(
        prior=prior,
        y=y,
        site_posterior=posterior,
        log_marginal_approx=site_log_evidence(posterior, log_lik, key=key),
        n_iter=n_steps + first,
        converged=converged,
        kernel=kernel,
        marginal_variance=marginal_variance,
    )


def _cavity_step(
    strategy: PosteriorLinearization | ExpectationPropagation,
    sites: _SiteNaturals,
    args: PyTree,
) -> _SiteNaturals:
    r"""One damped sweep $T_\alpha(s)$ from the site posterior of ``sites``."""
    (
        prior_mean,
        prior_cov,
        prior_variance,
        solver,
        marginal_variance,
        likelihood,
        site_data,
    ) = args
    posterior, variance = _site_marginals(
        sites, prior_mean, prior_cov, prior_variance, solver, marginal_variance
    )
    return strategy._update(sites, posterior.mean, variance, likelihood, site_data)


class PosteriorLinearization(eqx.Module):
    r"""Iterated statistical-linearization site updates.

    At each iteration: form the cavity ``q_n^\\(¬n) = N(m^c_n, v^c_n)``
    by removing the current site, then under the cavity compute
    statistical-linearization moments
    $\bar g = E_{\rm cav}[\partial_f \log p]$ and
    $\bar h = E_{\rm cav}[\partial^2_f \log p]$ via the integrator,
    update the site naturals via `gaussx_infer.newton_update` with
    a damping factor, recompute the global posterior, repeat. This is
    PL/CVI in the sense of Adam/Garcia-Fernandez/Sarkka — equivalent
    in the Gaussian-cavity limit to taking one EP-style step but using
    derivative expectations instead of moment matching.

    The posterior of the sites is `gaussx_infer.site_posterior` through the
    strategy's solver, and the loop is `argminax.solve.site_fixed_point`, so
    ``fit`` runs under ``jax.jit`` and ``jax.vmap`` and its gradient in the
    kernel hyperparameters is implicit at the fixed point; close over the
    prior, whose kernel registry does not survive being passed through a
    transform. The cavities need the posterior *marginal variances* at every
    iteration, not only at the end: one Cholesky of
    $A = K + \mathrm{diag}(1 / \Lambda)$ with a dense solver, $N$ solves
    with an iterative one, or ``num_probes`` solves for the stochastic
    estimate (``variance``). The reported ``log_marginal_approx`` is the
    Laplace-type approximation `gaussx_infer.site_log_evidence` at the posterior
    mean, not the EP evidence.

    Attributes:
        integrator: Cavity integrator. Default
            ``gaussx_infer.GaussHermiteIntegrator(order=20)``.
        max_iter: Iterations. Default ``40`` (``20`` before pyrox#552,
            whose stopping test on the posterior mean let a fit stop a few
            iterations earlier: on a 16-point Bernoulli problem the site test
            needs 23 where the mean test stopped at 20).
        damping: Step size in (0, 1]. Default ``0.5``.
        tol: Convergence tolerance: the loop stops at the first iteration
            where every site natural changed by less than
            ``0.1 * tol * (1 + |new value|)``. Default ``1e-6``.
        precision_floor: Lower bound on the diagonal precision.
        solver: The solve of $A$; ``None`` takes the prior's ``solver``.
        preconditioner: The preconditioner of an iterative ``solver``;
            ``None`` takes the prior's.
        logdet: The log-determinant of the evidence; ``None`` takes the
            prior's (and, if that is unset too, the solver's own). The three
            are composed by `gaussx_linalg.compose_solver`; none set on either side
            is `gaussx_linalg.DenseSolver`.
        variance: How the marginal variances are computed, ``"auto"``,
            ``"exact"`` or ``"stochastic"``. ``"auto"`` is exact for a dense
            solver, and for an iterative one up to $N = 2048$; above, it is
            the stochastic estimate of `gaussx_infer.SitePosterior.variance_and_error`
            (gaussx#827), $N$-independent in its solve count, which needs the
            ``key`` of `fit`. A stochastic estimate is clamped for the
            cavities to $[10^{-6} K_{nn}, (1 - 10^{-3}) / \lambda_n]$, so
            every cavity precision stays positive.
        estimator: The stochastic estimator, ``"auto"``, ``"sbpv"`` or
            ``"spv"``. ``"auto"`` is SBPV (draws from the prior and the
            sites, the more accurate) on a dense prior and SPV (sign probes,
            products with $K$ only) on any other, so a matrix-free prior is
            never densified.
        num_probes: Draws or probes of the stochastic variance, one solve
            each. Default ``100``.
        adjoint: How gradients pass through the loop; ``None`` is the
            matrix-free implicit adjoint of `argminax.solve.site_fixed_point`.
        batch_size: Solves vectorised together for the exact variances of
            an iterative solver. Default ``32``.
    """

    integrator: AbstractIntegrator = eqx.field(
        default_factory=lambda: GaussHermiteIntegrator(order=20)
    )
    max_iter: int = eqx.field(static=True, default=40)
    damping: float = eqx.field(static=True, default=0.5)
    tol: float = eqx.field(static=True, default=1e-6)
    precision_floor: float = eqx.field(static=True, default=1e-6)
    solver: AbstractSolverStrategy | None = None
    preconditioner: AbstractPreconditioner | None = None
    logdet: AbstractLogdetStrategy | None = None
    variance: _VarianceMethod = eqx.field(static=True, default="auto")
    num_probes: int = eqx.field(static=True, default=100)
    adjoint: optx.AbstractAdjoint | None = None
    batch_size: int = eqx.field(static=True, default=32)
    estimator: _VarianceEstimator = eqx.field(static=True, default="auto")

    def __check_init__(self) -> None:
        _check_variance_options("PosteriorLinearization", self.variance, self.estimator)

    def _update(
        self,
        sites: _SiteNaturals,
        mean: Float[Array, " N"],
        variance: Float[Array, " N"],
        likelihood: Likelihood,
        site_data: PyTree,
    ) -> _SiteNaturals:
        """The damped PL sites from the marginals ``(mean, variance)``."""
        nat1, nat2 = sites
        log_prob_per_point = _log_prob_per_point_factory(likelihood)

        def grad_at(f_n: Float[Array, ""], y_n: PyTree) -> Float[Array, ""]:
            return jax.grad(lambda f: log_prob_per_point(f[None], _one_site(y_n))[0])(
                f_n
            )

        def hess_at(f_n: Float[Array, ""], y_n: PyTree) -> Float[Array, ""]:
            return jax.grad(
                jax.grad(lambda f: log_prob_per_point(f[None], _one_site(y_n))[0])
            )(f_n)

        # q₋ₙ(fₙ) = q(fₙ) / siteₙ(fₙ)
        cav_mean, cav_var = cavity_distribution(
            mean, variance, nat1, nat2, precision_floor=self.precision_floor
        )
        assert isinstance(cav_var, jax.Array)  # diagonal path in, diagonal out
        # ḡₙ = 𝔼_{cav}[∂f log p(yₙ | f)], h̄ₙ = 𝔼_{cav}[∂²f log p(yₙ | f)]
        E_grad = _per_site_expectation(
            self.integrator, grad_at, cav_mean, cav_var, site_data
        )
        E_hess = _per_site_expectation(
            self.integrator, hess_at, cav_mean, cav_var, site_data
        )
        # λₙ ← max(−h̄ₙ, ε),  λₙ μ_site,n ← ḡₙ + λₙ μ_cav,n; damped
        nat1_target, nat2_target = newton_update(
            cav_mean, E_grad, E_hess, precision_floor=self.precision_floor
        )
        nat1, nat2 = damped_natural_update(
            nat1, nat2, nat1_target, nat2_target, lr=self.damping
        )
        assert isinstance(nat2, jax.Array)  # pyrox sites are diagonal arrays
        return nat1, jnp.maximum(nat2, self.precision_floor)

    def _step(self, sites: _SiteNaturals, args: PyTree) -> _SiteNaturals:
        return _cavity_step(self, sites, args)

    def fit(
        self,
        prior: GPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        key: Array | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussGP:
        r"""Fit the sites by posterior linearisation.

        Args:
            prior: The `GPPrior`, dense or ``matrix_free=True``.
            likelihood: A scalar-latent `Likelihood`.
            y: Observations, shape ``(N,)``.
            key: PRNG key of a stochastic log-determinant in the evidence
                (for example `gaussx_linalg.BBMMSolver`) and, as
                ``fold_in(key, 1)``, of stochastic marginal variances, one
                key for every iteration; ignored otherwise.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussGP` of the fitted sites.

        Raises:
            ValueError: If the marginal variances are stochastic (see
                ``variance``) and ``key`` is ``None``.

        Examples:
            >>> import gaussx_infer
            >>> import gaussx_linalg
            >>> import jax
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, BernoulliLikelihood, GPPrior
            >>> from pyrox_gp import PosteriorLinearization
            >>> X = jnp.linspace(-2.0, 2.0, 10)[:, None]
            >>> y = (X[:, 0] > 0.0).astype(X.dtype)
            >>> prior = GPPrior(kernel=RBF(), X=X)
            >>> strategy = PosteriorLinearization(solver=gaussx_linalg.CGSolver())
            >>> # return arrays: a fit passed out of a transform rebuilds its
            >>> # kernel without the parameter registry, so predict outside it
            >>> q_mean = jax.jit(
            ...     lambda labels: strategy.fit(
            ...         prior, BernoulliLikelihood(), labels
            ...     ).q_mean
            ... )(y)
            >>> q_mean.shape
            (10,)
        """
        return _fit_cavity_sites(self, prior, likelihood, y, key, data)


# --- Expectation propagation --------------------------------------------


def _require_gauss_hermite(integrator: AbstractIntegrator) -> GaussHermiteIntegrator:
    """Reject a rule EP cannot use: tilted moments are Gauss-Hermite only.

    Args:
        integrator: The rule passed to an EP strategy.

    Returns:
        The same rule, narrowed.

    Raises:
        TypeError: If ``integrator`` is not a `gaussx_infer.GaussHermiteIntegrator`.
    """
    if not isinstance(integrator, GaussHermiteIntegrator):
        raise TypeError(
            "Expectation propagation takes its tilted moments from "
            "gaussx_infer.ep_tilted_moments, a Gauss-Hermite rule, so it needs a "
            f"gaussx_infer.GaussHermiteIntegrator; got {type(integrator).__name__}."
        )
    return integrator


class ExpectationPropagation(eqx.Module):
    r"""Parallel expectation propagation (Minka 2001) with damping.

    Per outer iteration: for every site simultaneously, form the
    cavity, compute the *tilted* moments
    ``E_{q^c(f) p(y|f)}[1, f, f^2]`` via the integrator, match them to
    a Gaussian, and update site naturals (damped). Parallel-EP is
    embarrassingly vectorizable and converges for well-behaved
    log-concave likelihoods; for problematic models reduce ``damping``.
    On a non-log-concave likelihood EP can cycle, and ``converged`` is the
    only signal of it.

    The posterior of the sites is `gaussx_infer.site_posterior` through the
    strategy's solver, and the loop is `argminax.solve.site_fixed_point`, so
    ``fit`` runs under ``jax.jit`` and ``jax.vmap`` and its gradient is
    implicit at the fixed point. As for `PosteriorLinearization`, the
    cavities need the marginal variances at every iteration (one Cholesky
    with a dense solver, $N$ solves with an iterative one, ``num_probes``
    for the stochastic estimate), and
    ``log_marginal_approx`` is by default the Laplace-type
    `gaussx_infer.site_log_evidence` at the EP mean. With ``evidence="ep"`` it
    is EP's own evidence, from the cavity normalisers $\hat Z_n$:

    $$
    \log p(y) \approx \log \int p(f) \prod_n \tilde c_n
        e^{b_n f_n - \frac12 \lambda_n f_n^2} df, \qquad
    \tilde c_n = \frac{\hat Z_n}{\int \mathcal N(f; m^c_n, v^c_n)
        e^{b_n f - \frac12 \lambda_n f^2} df}, \qquad
    \hat Z_n = \int \mathcal N(f; m^c_n, v^c_n) p(y_n \mid f) df ,
    $$

    with $b = \lambda^{(1)}$ the site information. For a Gaussian likelihood it
    is the exact evidence.

    Attributes:
        integrator: Cavity integrator. Default
            ``gaussx_infer.GaussHermiteIntegrator(order=20)``. EP reads only its
            ``order``, for `gaussx_infer.ep_tilted_moments`, so any other rule
            raises ``TypeError``. The rule is placed twice, on the
            cavity and on the peak of the tilted density (``adaptive=True``
            there), so a reading much more precise than its cavity is not
            missed.
        max_iter: Iterations. Default ``40``.
        damping: Damping in (0, 1]. Default ``0.5``.
        tol: Convergence tolerance on the site naturals, as in
            `PosteriorLinearization`. Default ``1e-6``.
        precision_floor: Lower bound on the diagonal precision.
        solver: As in `PosteriorLinearization`; ``None`` takes the prior's.
        preconditioner: As in `PosteriorLinearization`.
        logdet: As in `PosteriorLinearization`.
        variance: As in `PosteriorLinearization`.
        num_probes: As in `PosteriorLinearization`.
        adjoint: As in `PosteriorLinearization`.
        batch_size: As in `PosteriorLinearization`.
        estimator: As in `PosteriorLinearization`.
        evidence: What ``log_marginal_approx`` reports: ``"laplace"`` (the
            default), the Laplace-type evidence at the EP mean, or ``"ep"``,
            EP's own evidence.
    """

    integrator: AbstractIntegrator = eqx.field(
        default_factory=lambda: GaussHermiteIntegrator(order=20)
    )
    max_iter: int = eqx.field(static=True, default=40)
    damping: float = eqx.field(static=True, default=0.5)
    tol: float = eqx.field(static=True, default=1e-6)
    precision_floor: float = eqx.field(static=True, default=1e-6)
    solver: AbstractSolverStrategy | None = None
    preconditioner: AbstractPreconditioner | None = None
    logdet: AbstractLogdetStrategy | None = None
    variance: _VarianceMethod = eqx.field(static=True, default="auto")
    num_probes: int = eqx.field(static=True, default=100)
    adjoint: optx.AbstractAdjoint | None = None
    batch_size: int = eqx.field(static=True, default=32)
    estimator: _VarianceEstimator = eqx.field(static=True, default="auto")
    evidence: Literal["laplace", "ep"] = eqx.field(static=True, default="laplace")

    def __check_init__(self) -> None:
        _require_gauss_hermite(self.integrator)
        _check_variance_options("ExpectationPropagation", self.variance, self.estimator)
        if self.evidence not in ("laplace", "ep"):
            raise ValueError(
                "ExpectationPropagation: evidence must be 'laplace' or 'ep', got "
                f"{self.evidence!r}."
            )

    def _update(
        self,
        sites: _SiteNaturals,
        mean: Float[Array, " N"],
        variance: Float[Array, " N"],
        likelihood: Likelihood,
        site_data: PyTree,
    ) -> _SiteNaturals:
        """The damped EP sites from the marginals ``(mean, variance)``."""
        nat1, nat2 = sites
        log_prob_per_point = _log_prob_per_point_factory(likelihood)
        order = _require_gauss_hermite(self.integrator).order

        def _per_site_tilted(
            m_n: Float[Array, ""],
            v_n: Float[Array, ""],
            y_n: PyTree,
        ) -> tuple[Float[Array, ""], Float[Array, ""]]:
            def lp(f: Float[Array, ""]) -> Float[Array, ""]:
                return log_prob_per_point(f[None], _one_site(y_n))[0]

            return ep_tilted_moments(lp, m_n, v_n, order=order, adaptive=True)

        # q₋ₙ(fₙ) = q(fₙ) / siteₙ(fₙ)
        cav_mean, cav_var = cavity_distribution(
            mean, variance, nat1, nat2, precision_floor=self.precision_floor
        )
        assert isinstance(cav_var, jax.Array)  # diagonal path in, diagonal out
        # The tilted moments of q₋ₙ(fₙ) p(yₙ ∣ fₙ), one site at a time.
        tilted_mean, tilted_var = jax.vmap(_per_site_tilted)(
            cav_mean, cav_var, site_data
        )
        # λₙ ← max(1 / σ̂ₙ² − 1 / σ²_cav,n, ε), and the matching information
        new_prec = jnp.reciprocal(tilted_var) - jnp.reciprocal(cav_var)
        new_prec = jnp.maximum(new_prec, self.precision_floor)
        # From the floored precision, so that the site stays centred on the tilted
        # mean. With 1 / σ̂ₙ² here, a floored site keeps information that depends
        # on where the scale has its zero (°C or K).
        new_nat1 = (
            tilted_mean * (new_prec + jnp.reciprocal(cav_var)) - cav_mean / cav_var
        )
        nat1, nat2 = damped_natural_update(
            nat1, nat2, new_nat1, new_prec, lr=self.damping
        )
        assert isinstance(nat2, jax.Array)  # pyrox sites are diagonal arrays
        return nat1, jnp.maximum(nat2, self.precision_floor)

    def _step(self, sites: _SiteNaturals, args: PyTree) -> _SiteNaturals:
        return _cavity_step(self, sites, args)

    def _scaled_sites(
        self,
        posterior: SitePosterior,
        variance: Float[Array, " N"],
        likelihood: Likelihood,
        site_data: PyTree,
    ) -> Float[Array, ""]:
        r"""The log of the scaled sites at the posterior mean, summed over sites.

        $$
        \sum_n \log \tilde c_n + b_n m_n - \tfrac12 \lambda_n m_n^2, \qquad
        \log \tilde c_n = \log \hat Z_n - \log \int \mathcal N(f; m^c_n, v^c_n)
            e^{b_n f - \frac12 \lambda_n f^2} df
        $$

        The scaled sites are Gaussian in $f$, and `gaussx_infer.site_log_evidence`
        is exact for such factors, so with this value in place of the
        log-likelihood it returns the EP evidence, through any solver.

        Args:
            posterior: The `SitePosterior` of the fitted sites.
            variance: Its marginal variances, as the cavities take them.
            likelihood: The likelihood.
            site_data: The per-site data of `_site_data`.

        Returns:
            The scalar sum.
        """
        information, precision = posterior.site_information, posterior.site_precision
        log_prob_per_point = _log_prob_per_point_factory(likelihood)

        def tilted_log_normaliser(
            m_n: Float[Array, ""], v_n: Float[Array, ""], y_n: PyTree
        ) -> Float[Array, ""]:
            cavity = GaussianState(m_n[None], lx.DiagonalLinearOperator(v_n[None]))
            return moment_match(
                lambda f: log_prob_per_point(f, _one_site(y_n))[0],
                cavity,
                self.integrator,
                adaptive=True,
            ).log_Z

        cav_mean, cav_var = cavity_distribution(
            posterior.mean,
            variance,
            information,
            precision,
            precision_floor=self.precision_floor,
        )
        assert isinstance(cav_var, jax.Array)  # diagonal path in, diagonal out
        # log Ẑₙ = log ∫ 𝒩(f; μ_cav,n, σ²_cav,n) p(yₙ ∣ f) df
        log_tilted = jax.vmap(tilted_log_normaliser)(cav_mean, cav_var, site_data)
        # log ∫ 𝒩(f; μ_cav,n, σ²_cav,n) exp(bₙ f − ½ λₙ f²) df, with r = b − λ μ_cav
        residual = information - precision * cav_mean
        shrink = 1.0 + precision * cav_var
        log_site = (
            0.5 * cav_var * residual**2 / shrink
            - 0.5 * jnp.log(shrink)
            + information * cav_mean
            - 0.5 * precision * cav_mean**2
        )
        mean = posterior.mean
        at_mean = information * mean - 0.5 * precision * mean**2
        return jnp.sum(log_tilted - log_site + at_mean)

    def fit(
        self,
        prior: GPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        key: Array | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussGP:
        r"""Fit the sites by parallel expectation propagation.

        Args:
            prior: The `GPPrior`, dense or ``matrix_free=True``.
            likelihood: A scalar-latent `Likelihood`.
            y: Observations, shape ``(N,)``.
            key: PRNG key of a stochastic log-determinant in the evidence
                (for example `gaussx_linalg.BBMMSolver`) and, as
                ``fold_in(key, 1)``, of stochastic marginal variances, one
                key for every iteration; ignored otherwise.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussGP` of the fitted sites.

        Raises:
            ValueError: If the marginal variances are stochastic (see
                ``variance``) and ``key`` is ``None``.

        Examples:
            >>> import jax
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, ExpectationPropagation, GPPrior
            >>> from pyrox_gp import StudentTLikelihood
            >>> X = jnp.linspace(-2.0, 2.0, 10)[:, None]
            >>> y = jnp.sin(X[:, 0]).at[3].set(4.0)
            >>> prior = GPPrior(kernel=RBF(), X=X)
            >>> strategy = ExpectationPropagation(damping=0.3)
            >>> # return arrays: a fit passed out of a transform rebuilds its
            >>> # kernel without the parameter registry, so predict outside it
            >>> q_means = jax.jit(jax.vmap(
            ...     lambda labels: strategy.fit(
            ...         prior, StudentTLikelihood(df=4.0, scale=0.5), labels
            ...     ).q_mean
            ... ))(jnp.stack([y, -y]))
            >>> q_means.shape
            (2, 10)
        """
        return _fit_cavity_sites(self, prior, likelihood, y, key, data)


# --- Quasi-Newton --------------------------------------------------------


class QuasiNewtonInference(eqx.Module):
    r"""MAP optimization via L-BFGS, Laplace covariance at convergence.

    Optimizes the unnormalized log posterior
    $\log p(y | f) - \tfrac12 (f - \mu)^\top K^{-1} (f - \mu)$
    with `optimistix.LBFGS` in the whitened coordinates $v$ of
    $f = \mu + L v$, $L L^\top = K$, where the prior term is
    $\tfrac12 v^\top v$ and the problem is far better conditioned than in
    $f$; then it forms a Laplace-style Gaussian
    approximation centered at the optimum using the exact per-point
    Hessian. The optimization is the cheap path for very high N where
    you cannot afford dense Hessians per iteration; the final Laplace
    covariance is computed once.

    For full low-rank posterior covariance from L-BFGS history (without
    the final Hessian solve) see the follow-up issue — this class
    delivers the simpler "QN optimization, Laplace covariance"
    contract.

    The L-BFGS loop is `optimistix.minimise`, so ``fit`` runs under
    ``jax.jit`` and ``jax.vmap``.

    Dense only: the whitening needs a Cholesky root of the N × N kernel
    matrix, and the prior's ``solver`` is not used, so a
    ``GPPrior(matrix_free=True)`` raises ``ValueError``, permanently
    (pyrox#549); `LaplaceInference` with an iterative solver is the
    matrix-free route (pyrox#551).

    Attributes:
        max_iter: L-BFGS iterations. Default ``50``.
        tol: The ``rtol`` and ``atol`` of `optimistix.LBFGS`, which stops
            when both the step in ``v`` and the change in the objective are
            within ``atol + rtol * |.|``. Default ``1e-6``.
        precision_floor: Lower bound on the diagonal precision.
    """

    max_iter: int = eqx.field(static=True, default=50)
    tol: float = eqx.field(static=True, default=1e-6)
    precision_floor: float = eqx.field(static=True, default=1e-6)

    def fit(
        self,
        prior: GPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        key: Array | None = None,
        data: Mapping[str, Array] | None = None,
    ) -> ConditionedNonGaussGP:
        """Fit by L-BFGS to the mode, then the Laplace Gaussian there.

        Args:
            prior: A dense `GPPrior`.
            likelihood: A scalar-latent `Likelihood`.
            y: Observations, shape ``(N,)``.
            key: Accepted so that every strategy takes the keyword of
                `GPPrior.condition_nongauss`; the evidence here is exact,
                so it is ignored.
            data: Extra arrays with one row per reading, which an observation
                model reads as ``data[key]``: an exposure, an instrument.

        Returns:
            The `ConditionedNonGaussGP` at the mode.

        Raises:
            ValueError: For ``GPPrior(matrix_free=True)``.
        """
        del key  # the dense evidence needs no probes
        _reject_matrix_free(prior)
        _check_scalar_latent(likelihood)
        # one hyperparameter draw for K, the mean and the predictions
        with composite_call_context(prior.kernel):
            K = _prior_K(prior)
            prior_mean = jnp.asarray(prior.mean(prior.X))
            kernel = _fitted_kernel(prior)
        log_prob_per_point = _log_prob_per_point_factory(likelihood)
        sites = _site_data(likelihood, y, prior.X, data)
        L_K = _psd_safe_cholesky(K)

        def latent(v: Float[Array, " N"]) -> Float[Array, " N"]:
            # f = μ + L v, the whitened coordinates of the prior
            return prior_mean + einx.dot("i j, j -> i", L_K, v)

        def neg_log_post(v: Float[Array, " N"], args: None) -> Float[Array, ""]:
            del args
            # −log p(y | f) + ½ vᵀv, the negative log posterior in v
            return -log_prob_per_point(latent(v), sites).sum() + 0.5 * jnp.dot(v, v)

        # optimistix keeps the L-BFGS history in the default float dtype, so
        # float32 data under x64 runs the search in float64 and casts back.
        dtype = jnp.promote_types(prior_mean.dtype, jnp.result_type(float))
        solution = optx.minimise(
            neg_log_post,
            optx.LBFGS(rtol=self.tol, atol=self.tol),
            jnp.zeros(prior_mean.shape, dtype),
            max_steps=self.max_iter,
            throw=False,
        )
        mode = latent(solution.value).astype(prior_mean.dtype)
        # the Newton sites at the mode: λ = max(−h, ε), λ μ_site = g + λ f̂
        g, h = _per_point_grad_hess(log_prob_per_point, mode, sites)
        information, precision = newton_update(
            mode, g, h, precision_floor=self.precision_floor
        )
        posterior = site_posterior(
            prior_mean,
            _psd_operator(K),
            information,
            precision,
            solver=DenseSolver(),
        )
        # ∑ₙ log p(yₙ ∣ mₙ) at the posterior mean of the sites
        log_lik = log_prob_per_point(posterior.mean, sites).sum()
        return ConditionedNonGaussGP(
            prior=prior,
            y=y,
            site_posterior=posterior,
            log_marginal_approx=site_log_evidence(posterior, log_lik),
            n_iter=jnp.asarray(solution.stats["num_steps"]),
            converged=solution.result == optx.RESULTS.successful,
            kernel=kernel,
        )


# --- module-level conveniences ------------------------------------------


def gp_laplace_factor(
    name: str,
    prior: GPPrior,
    likelihood: Likelihood,
    y: Float[Array, " N"],
    *,
    strategy: LaplaceInference | GaussNewtonInference | None = None,
    key: Array | None = None,
    data: Mapping[str, Array] | None = None,
) -> None:
    r"""Register the Laplace approximate GP evidence with NumPyro.

    Adds ``numpyro.factor(name, strategy.fit(prior, likelihood, y)
    .log_marginal_approx)``, the non-Gaussian analogue of `gp_factor`: the
    latent function is marginalised by the Laplace approximation at the
    mode $\hat f$,

    $$
    \log p(y \mid \theta) \approx \sum_n \log p(y_n \mid \hat f_n)
      - \tfrac12 (\hat f - \mu)^\top K^{-1} (\hat f - \mu)
      - \tfrac12 \log \lvert I + \Lambda^{1/2} K \Lambda^{1/2} \rvert ,
    $$

    with $\Lambda$ the site precisions. The Newton loop is
    `argminax.solve.laplace_mode_covariance` with an implicitly
    differentiable mode, so the factor traces under NUTS and its gradient in
    the kernel hyperparameters $\theta$ flows through $\hat f$ without
    unrolling the loop. Registers the one factor site ``name``, plus the
    kernel's hyperparameter sites, drawn once.

    The value is that of a fit that may not have converged; check
    ``strategy.fit(...).converged`` at the hyperparameters you care about.
    The strategy's ``solver``, ``preconditioner`` and ``logdet`` (or the
    prior's) apply, so a matrix-free prior with an iterative solver never
    forms the kernel matrix (pyrox#551); with a stochastic log-determinant
    the factor is an estimate, and a fixed ``key`` makes NUTS target a fixed
    approximation of the posterior.

    Args:
        name: The factor site name.
        prior: The `GPPrior`.
        likelihood: A scalar-latent `Likelihood`.
        y: Observations, shape ``(N,)``.
        strategy: `LaplaceInference` (the default) or `GaussNewtonInference`.
        key: PRNG key of a stochastic log-determinant in the evidence,
            passed to ``strategy.fit``; ``None`` uses the solver's own seed.
        data: Extra arrays with one row per reading, passed to ``strategy.fit``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro.distributions as dist
        >>> from numpyro import handlers
        >>> from pyrox_gp import RBF, BernoulliLikelihood, GPPrior, gp_laplace_factor
        >>> X = jnp.linspace(-2.0, 2.0, 10)[:, None]
        >>> y = (X[:, 0] > 0.0).astype(X.dtype)
        >>> kernel = RBF()
        >>> kernel.set_prior("lengthscale", dist.LogNormal(0.0, 0.5))
        >>> prior = GPPrior(kernel=kernel, X=X)
        >>> def model():
        ...     gp_laplace_factor("y", prior, BernoulliLikelihood(), y)
        >>> trace = handlers.trace(handlers.seed(model, 0)).get_trace()
        >>> sorted(trace)
        ['RBF.lengthscale', 'RBF.variance', 'y']
    """
    strategy = LaplaceInference() if strategy is None else strategy
    fit = strategy.fit(prior, likelihood, y, key=key, data=data)
    numpyro.factor(name, fit.log_marginal_approx)
