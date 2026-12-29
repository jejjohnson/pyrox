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
from collections.abc import Callable

import einx
import jax
import jax.numpy as jnp
import lineax as lx
import numpyro
import numpyro.distributions as dist
from gaussx_infer import (
    AbstractIntegrator as GaussxIntegrator,
    GaussianState,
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
from jaxtyping import Array, Float, PyTree
from pyrox.likelihoods import (
    AbstractObservation,
    GaussianLikelihood,
    _at_site,
    _site_parameters,
)

from pyrox_gp._guides import NaturalGuide
from pyrox_gp._kernel_operator import composite_call_context
from pyrox_gp._likelihoods import _observation_sites, _site_log_prob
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


def _input_data(X: Float[Array, "N D"] | None) -> dict[str, Array]:
    """The ``data`` an observation model's `build` reads its inputs from."""
    return {} if X is None else {"X": X}


def _ell_gaussian(
    likelihood: GaussianLikelihood,
    y: Float[Array, " N"],
    f_loc: Float[Array, " N"],
    f_var: Float[Array, " N"],
) -> Float[Array, ""]:
    r"""$\sum_n \mathbb{E}_{q(f_n)}[\log N(y_n; f_n, \sigma_n^2)]$ in closed form.

    The noise is shared, or one value per reading.
    """
    no_kl = jnp.zeros((), dtype=f_loc.dtype)
    parameters = _site_parameters(likelihood, y)
    if not parameters:
        noise_var = likelihood.noise_var
        return variational_elbo_gaussian(y, f_loc, f_var, noise_var, no_kl)  # ty: ignore[invalid-argument-type]

    def one_site(y_n, mean_n, var_n, noise_n):
        return variational_elbo_gaussian(
            y_n[None], mean_n[None], var_n[None], noise_n, no_kl
        )

    return jax.vmap(one_site)(y, f_loc, f_var, parameters["noise_var"]).sum()


def _site_function(
    lik: Likelihood, y: Float[Array, " N"], X: Float[Array, "N D"] | None
) -> tuple[Callable[[Float[Array, ""], PyTree], Float[Array, ""]], PyTree]:
    r"""$\log p(y_n \mid f_n)$ as a function of one $f_n$ and the site's data.

    An observation model (`pyrox.likelihoods.AbstractObservation`, such as
    `pyrox_gp.BernoulliLikelihood`) is read through the one-site gaussx
    likelihood it builds, with ``X`` in ``data["X"]`` (`_site_log_prob`).
    Any other `Likelihood` goes through ``log_prob``: ``X`` is consumed only
    by likelihoods whose parameters depend on the input (see
    `pyrox_gp.WarpedGaussianLikelihood` with a conditional warp), and a
    `Likelihood` written against the pre-gh-204 ``log_prob(f, y)``
    signature is never handed the third argument -- it could not consume
    it, and passing it would raise ``TypeError`` at the first quadrature
    evaluation.
    """
    parameters = _site_parameters(lik, y)
    if isinstance(lik, AbstractObservation):
        observation = lik
        return (
            lambda f_n, site: _site_log_prob(observation, f_n, site),
            _observation_sites(observation, y, _input_data(X)),
        )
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


def _need_integrator(integrator: GaussxIntegrator | None) -> GaussxIntegrator:
    if integrator is None:
        raise ValueError(
            "Non-conjugate likelihoods require an integrator "
            "(e.g. gaussx_infer.GaussHermiteIntegrator). "
            "Pass integrator=GaussHermiteIntegrator(order=20)."
        )
    return integrator


def _ell_numerical(
    lik: Likelihood,
    y: Float[Array, " N"],
    f_loc: Float[Array, " N"],
    f_var: Float[Array, " N"],
    integrator: GaussxIntegrator,
    X: Float[Array, "N D"] | None = None,
) -> Float[Array, ""]:
    r"""Per-point numerical ELL for non-conjugate likelihoods.

    Integrates $\mathbb{E}_{q(f_n)}[\log p(y_n \mid f_n)]$
    for each data point via the gaussx integrator, then sums. How the
    likelihood is read, and when it sees ``X``, is in `_site_function`.
    """
    fn, sites = _site_function(lik, y, X)
    return _per_site_expectation(integrator, fn, f_loc, f_var, sites).sum()


def _log_predictive_numerical(
    lik: Likelihood,
    y: Float[Array, " N"],
    f_loc: Float[Array, " N"],
    f_var: Float[Array, " N"],
    integrator: GaussxIntegrator,
    X: Float[Array, "N D"] | None = None,
) -> Float[Array, ""]:
    r"""$\sum_n \log \mathbb{E}_{q(f_n)}[p(y_n \mid f_n)]$, by quadrature in logs."""
    fn, sites = _site_function(lik, y, X)

    def one(mean_n: Array, var_n: Array, site: PyTree) -> Float[Array, ""]:
        cov = lx.MatrixLinearOperator(var_n[None, None], lx.positive_semidefinite_tag)
        state = GaussianState(mean=mean_n[None], cov=cov)
        # adaptive: a likelihood narrower than q(fₙ) falls between fixed points
        return moment_match(
            lambda f: fn(f[0], site), state, integrator, adaptive=True
        ).log_Z

    return jax.vmap(one)(f_loc, f_var, sites).sum()


def _batch_scale(num_data: int | None, batch: int) -> float:
    """How many readings each one of the batch stands for, $N / B$."""
    return 1.0 if num_data is None else num_data / batch


def _marginals_and_kl(
    prior: SparseGPPrior, guide: Guide, likelihood: Likelihood, X: Float[Array, "N D"]
) -> tuple[Float[Array, " N"], Float[Array, " N"], Float[Array, ""]]:
    """Mean and variance of ``q(f)`` at ``X``, and the KL term, from one context."""
    _check_scalar_latent(likelihood)
    with composite_call_context(prior.kernel):
        K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(X)
    f_loc, f_var = guide.predict(K_xz, K_zz_op, K_xx_diag)  # ty: ignore[unresolved-attribute]
    kl = guide.kl_divergence(K_zz_op)  # ty: ignore[unresolved-attribute]
    return f_loc + prior.mean(X), f_var, kl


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

    Returns:
        Scalar ELBO value (higher is better).

    Raises:
        ValueError: If a non-conjugate likelihood is used without an
            integrator, or the likelihood reads several latent functions
            (``latent_dim > 1``).
    """
    f_loc, f_var, kl = _marginals_and_kl(prior, guide, likelihood, X)
    if isinstance(likelihood, GaussianLikelihood):
        ell = _ell_gaussian(likelihood, y, f_loc, f_var)
    else:
        ell = _ell_numerical(
            likelihood, y, f_loc, f_var, _need_integrator(integrator), X
        )
    return _batch_scale(num_data, y.shape[0]) * ell - beta * kl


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
    f_loc, f_var, kl = _marginals_and_kl(prior, guide, likelihood, X)
    if isinstance(likelihood, GaussianLikelihood):
        noise = _site_parameters(likelihood, y).get("noise_var", likelihood.noise_var)
        spread = jnp.sqrt(f_var + noise)
        fit = dist.Normal(f_loc, spread).log_prob(y).sum()
    else:
        fit = _log_predictive_numerical(
            likelihood, y, f_loc, f_var, _need_integrator(integrator), X
        )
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
        guide: NaturalGuide,
        likelihood: Likelihood,
        X: Float[Array, "N D"],
        y: Float[Array, " N"],
        *,
        num_data: int | None = None,
    ) -> NaturalGuide:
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
            guide: Current natural-parameter guide.
            likelihood: Observation model.
            X: Training inputs, shape ``(N, D)``.
            y: Training targets, shape ``(N,)``.
            num_data: Size $N$ of the whole data set when ``X``, ``y`` are a
                random batch of it. ``None`` when they are all of it.

        Returns:
            Updated `NaturalGuide`.

        Raises:
            ValueError: If the likelihood reads several latent functions, or a
                non-conjugate one comes without an integrator.
        """
        _check_scalar_latent(likelihood)
        with composite_call_context(prior.kernel):
            K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(X)

        # The guide is over the zero-mean process g; the likelihood sees
        # f = g + μ(X).
        g_loc, f_var = guide.predict(K_xz, K_zz_op, K_xx_diag)
        f_loc = g_loc + prior.mean(X)

        grad1, grad2 = self._site_gradients(likelihood, y, f_loc, f_var, X)

        # B = K_zz^{-1} K_zx via gaussx_linalg.solve_matrix: one Cholesky
        # factorization shared across the matrix RHS for dense PSD
        # K_zz, structured dispatch (O(M) diagonal) otherwise, unless the
        # prior sets a solver, which then does every solve (pyrox#560).
        solver = _prior_solver(prior)
        K_zx = einx.id("n m -> m n", K_xz)  # (N, M) → (M, N)
        B = solve_matrix(K_zz_op, K_zx, solver=solver)

        # Prior natural parameters: p(u) = N(0, K_zz)
        # => eta1_prior = 0, eta2_prior = -0.5 K_zz^{-1}
        # K_zz^{-1} must be dense here (it seeds the dense nat2), so
        # solve against I and re-symmetrize.
        M = K_zz_op.in_size()
        nat1_prior = jnp.zeros_like(guide.nat1)
        eye = jnp.eye(M, dtype=guide.nat2.dtype)
        nat2_prior = -0.5 * symmetrize(solve_matrix(K_zz_op, eye, solver=solver))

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

        plain = guide.natural_update(nat1_hat, nat2_hat, rho=self.damping)
        # Only a site with a positive second derivative can make −2 η̂₂ indefinite.
        nat1_safe, nat2_safe = _positive_definite_step(
            guide, nat1_hat, nat2_hat, self.damping
        )
        convex = jnp.any(grad2 > 0)
        return dataclasses.replace(
            plain,
            nat1=jnp.where(convex, nat1_safe, plain.nat1),
            nat2=jnp.where(convex, nat2_safe, plain.nat2),
        )

    def _site_gradients(
        self,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        f_loc: Float[Array, " N"],
        f_var: Float[Array, " N"],
        X: Float[Array, "N D"] | None = None,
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
            sites: PyTree = _observation_sites(observation, y, _input_data(X))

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
