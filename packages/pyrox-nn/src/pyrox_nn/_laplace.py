"""Post-hoc last-layer Laplace approximation with a GGN Hessian.

See [`last_layer_laplace`][pyrox_nn.last_layer_laplace]. The posterior is an
``argminax.curvature.Laplace``, whose evidence and prior-precision search come
from ``argminax.diagnose``; the rest of the linear algebra goes through
``gaussx`` on PSD-tagged ``lineax`` operators.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import argminax.curvature
import argminax.diagnose
import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpyro.distributions as dist
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float, PyTree


def _split(
    params: PyTree, param_filter: Callable[[tuple, Any], bool]
) -> tuple[Float[Array, " P"], Callable[[Array], PyTree], PyTree]:
    """Flatten the selected leaves of ``params``: ``(w, unravel, rest)``."""

    def keep(path: tuple, leaf: Any) -> bool:
        return eqx.is_inexact_array(leaf) and bool(param_filter(path, leaf))

    spec = jax.tree_util.tree_map_with_path(keep, params)
    selected, rest = eqx.partition(params, spec)
    w, unravel = ravel_pytree(selected)
    return w, unravel, rest


def _forward(
    predict_fn: Callable[[PyTree, Array], Array],
    unravel: Callable[[Array], PyTree],
    rest: PyTree,
    x: Array,
) -> Callable[[Array], Array]:
    """``w -> vec(f(x; w))`` with every other parameter frozen."""

    def f(w: Array) -> Array:
        return jnp.ravel(predict_fn(eqx.combine(unravel(w), rest), x))

    return f


class LastLayerLaplace(eqx.Module):
    r"""Gaussian posterior over a selected parameter group of a fitted model.

    Built by [`last_layer_laplace`][pyrox_nn.last_layer_laplace].
    With $w$ the selected weights (the rest frozen at the MAP), $J$ the
    Jacobian $\partial f / \partial w$ at the linearization point $w^*$ on
    the training inputs and Gaussian noise $\sigma^2$, the log-likelihood is
    replaced by its Gauss-Newton quadratic model around $w^*$,

    $$
    \log p(y \mid w) \approx \ell^* + b^\top \Delta
        - \tfrac{1}{2} \Delta^\top G \Delta, \qquad
    \Delta = w - w^*,\;
    G = \sigma^{-2} J^\top J + \epsilon I,\;
    b = \sigma^{-2} J^\top (y - f^*),
    $$

    with $\epsilon$ the ``jitter``, which is exact for a model linear in
    $w$. Under the prior $\mathcal{N}(0, \lambda^{-1} I)$ the posterior
    precision is $H_\lambda = G + \lambda I$ and its mode is
    $w_\lambda = H_\lambda^{-1} (G w^* + b)$. $G$ is kept whole
    (``structure="full"``) or as its diagonal (``structure="diag"``). The
    posterior registers no NumPyro sites.

    Attributes:
        predict_fn: ``(params, x) -> f``, the same predictive as
            `ensemble_predict` takes.
        params: The fitted parameters; their selected weights are $w^*$.
        param_filter: ``(path, leaf) -> bool`` selecting the weights $w$.
        w_map: The linearization point $w^*$, flattened, shape ``(P,)``.
        w_mean: The posterior mean, shape ``(P,)``: $w^*$ as fitted, or
            $w_\lambda$ after `optimize_prior_precision`.
        ggn: $\sigma^{-2} J^\top J$ (without jitter), shape ``(P, P)``
            (full) or ``(P,)`` (diag).
        loglik_grad: $b$, the log-likelihood gradient at $w^*$, ``(P,)``.
        log_likelihood: $\ell^* = \log p(y \mid w^*)$ on the training data.
        sigma: Observation noise standard deviation $\sigma$.
        prior_precision: Isotropic prior precision $\lambda$.
        structure: ``"full"`` or ``"diag"``.
        jitter: $\epsilon$, added to the diagonal of $G$, and so of $H$,
            everywhere it is used.
        solver: The gaussx solver strategy for $H_\lambda$ with
            ``structure="full"``: the mode solve, one solve per output point
            in `predict`, and the log-determinant of the evidence. ``None``
            (the default) keeps gaussx's structural dispatch and the
            Cholesky factor of `predict`. Ignored for ``structure="diag"``,
            whose precision is diagonal.
    """

    predict_fn: Callable[[PyTree, Array], Array] = eqx.field(static=True)
    params: PyTree
    param_filter: Callable[[tuple, Any], bool] = eqx.field(static=True)
    w_map: Float[Array, " P"]
    w_mean: Float[Array, " P"]
    ggn: Float[Array, "P P"] | Float[Array, " P"]
    loglik_grad: Float[Array, " P"]
    log_likelihood: Float[Array, ""]
    sigma: Float[Array, ""]
    prior_precision: Float[Array, ""]
    structure: Literal["full", "diag"] = eqx.field(static=True)
    jitter: float = eqx.field(static=True)
    solver: gaussx_linalg.AbstractSolverStrategy | None = None

    def _lam(self, prior_precision: Array | float | None) -> Array:
        if prior_precision is None:
            return self.prior_precision
        return jnp.asarray(prior_precision, dtype=self.w_map.dtype)

    def _strategy(self) -> gaussx_linalg.AbstractSolverStrategy | None:
        """The solver for H_λ, or ``None`` for structural dispatch."""
        return None if self.structure == "diag" else self.solver

    def _g_matvec(self, v: Array) -> Array:
        """$G v$, jitter included."""
        if self.structure == "diag":
            return (self.ggn + self.jitter) * v
        return einx.dot("p q, q -> p", self.ggn, v) + self.jitter * v

    def precision(self, prior_precision: Array | float | None = None) -> Any:
        r"""The posterior precision $H_\lambda = G + \lambda I$.

        Args:
            prior_precision: $\lambda$; defaults to the posterior's own.

        Returns:
            A PSD-tagged ``lineax`` operator of size ``(P, P)``: a
            ``MatrixLinearOperator`` (full) or a ``DiagonalLinearOperator``
            (diag).
        """
        shift = self._lam(prior_precision) + self.jitter
        if self.structure == "diag":
            return lx.DiagonalLinearOperator(self.ggn + shift)
        p = self.w_map.shape[0]
        h = gaussx_linalg.symmetrize(self.ggn) + shift * jnp.eye(
            p, dtype=self.ggn.dtype
        )
        return lx.MatrixLinearOperator(h, lx.positive_semidefinite_tag)

    def _posterior(
        self, prior_precision: Array | float | None = None
    ) -> argminax.curvature.Laplace:
        """N(w_λ, H_λ⁻¹), the quadratic model's posterior, as an argminax Laplace."""
        lam = self._lam(prior_precision)
        precision = self.precision(lam)
        if self.structure == "diag":
            # lineax does not infer PSD for a diagonal; G + λ I has a
            # non-negative one, and argminax requires the tag
            precision = lx.TaggedLinearOperator(precision, lx.positive_semidefinite_tag)
        strategy = self._strategy()
        if strategy is None:
            return argminax.curvature.Laplace(self.mode(lam), precision)
        return argminax.curvature.Laplace(self.mode(lam), precision, solver=strategy)

    def mode(self, prior_precision: Array | float | None = None) -> Array:
        r"""$w_\lambda = H_\lambda^{-1} (G w^* + b)$, shape ``(P,)``.

        For a model linear in $w$ this is the exact posterior mean under
        $\lambda$, wherever $w^*$ was fitted.

        Args:
            prior_precision: $\lambda$; defaults to the posterior's own.

        Returns:
            The mode of the quadratic-model posterior.
        """
        # G w⋆ + b
        rhs = self._g_matvec(self.w_map) + self.loglik_grad
        strategy = self._strategy()
        if strategy is None:
            # w_λ = H_λ⁻¹ (G w⋆ + b)
            return gaussx_linalg.solve(self.precision(prior_precision), rhs)
        # w_λ = H_λ⁻¹ (G w⋆ + b), by the posterior's solver
        return strategy.solve(self.precision(prior_precision), rhs)

    def predict(self, x: Array) -> tuple[Array, Array]:
        r"""Linearized predictive mean and variance of $f$ at ``x``.

        $$
        \mathbb{E}[f(x_*)] = f(x_*; w^*) + J_* (\bar w - w^*), \qquad
        \mathrm{Var}[f(x_*)] = J_* H_\lambda^{-1} J_*^\top,
        $$

        with $J_* = \partial f(x_*) / \partial w$ at $w^*$ and $\bar w$
        the posterior mean ``w_mean``. The variance is of the latent $f$;
        add ``sigma**2`` for the predictive of $y$.

        Args:
            x: Inputs, in whatever form ``predict_fn`` takes.

        Returns:
            ``(mean, var)``, each shaped like ``predict_fn(params, x)``.
        """
        _, unravel, rest = _split(self.params, self.param_filter)
        f = _forward(self.predict_fn, unravel, rest, x)
        f_map = self.predict_fn(self.params, x)
        jac = jax.jacfwd(f)(self.w_map)  # (M, P)
        shift = einx.dot("m p, p -> m", jac, self.w_mean - self.w_map)
        jac_t = einx.id("m p -> p m", jac)
        h = self.precision()
        strategy = self._strategy()
        if self.structure == "diag":
            # H⁻¹ is diagonal: Var = Σ_p J_*² / h_p.
            var = einx.sum("[p] m", jac_t * gaussx_linalg.solve_columns(h, jac_t))
        elif strategy is not None:
            # H⁻¹ J_*ᵀ, one solve per output point
            solved = gaussx_linalg.solve_columns(h, jac_t, solver=strategy)
            # Var = diag(J_* H⁻¹ J_*ᵀ)
            var = einx.sum("[p] m", jac_t * solved)
        else:
            # H = L Lᵀ, so J_* H⁻¹ J_*ᵀ has diagonal Σ_p (L⁻¹ J_*ᵀ)².
            v = gaussx_linalg.solve_columns(gaussx_linalg.cholesky(h), jac_t)
            var = einx.sum("[p] m", v**2)
        mean = f_map + jnp.reshape(shift, f_map.shape)
        return mean, jnp.reshape(var, f_map.shape)

    def log_marginal_likelihood(
        self, prior_precision: Array | float | None = None
    ) -> Float[Array, ""]:
        r"""Laplace evidence $\log p(y \mid \lambda)$ of the quadratic model.

        $$
        \log p(y \mid \lambda) \approx \ell^* + b^\top \Delta
            - \tfrac{1}{2} \Delta^\top G \Delta
            - \tfrac{\lambda}{2} \lVert w_\lambda \rVert^2
            + \tfrac{P}{2} \log \lambda
            - \tfrac{1}{2} \log\det H_\lambda,
        \qquad \Delta = w_\lambda - w^*.
        $$

        The mode $w_\lambda$ is re-solved for each $\lambda$, so for a
        model linear in $w$ this is the exact Bayesian linear-regression
        evidence at every $\lambda$ (the jitter counts as part of $G$), not
        only at the $\lambda$ that produced $w^*$. $w_\lambda$ is the
        minimum of the quadratic model's cost, so this is
        ``argminax.diagnose.evidence`` at that minimum, with the prior
        $\mathcal{N}(0, \lambda^{-1} I)$ and the Gaussian normaliser
        carried by $\ell^*$. With a ``solver`` (``structure="full"``),
        $\log\det H_\lambda$ is the solver's own (``solver.logdet``,
        stochastic for `gaussx_linalg.CGSolver`: fix its ``seed`` when comparing
        values of $\lambda$), since ``argminax.diagnose.evidence`` always
        takes the exact one.

        Args:
            prior_precision: $\lambda$ to evaluate at; defaults to the
                posterior's own.

        Returns:
            Scalar log evidence.
        """
        lam = self._lam(prior_precision)
        posterior = self._posterior(lam)
        w_lam = posterior.mode
        delta = w_lam - self.w_map
        p = self.w_map.shape[0]
        # the cost at the minimum w_λ,
        # J = −(ℓ⋆ + bᵀΔ − ½ ΔᵀGΔ) + (λ/2) ‖w_λ‖²
        cost = -(
            self.log_likelihood
            + jnp.dot(self.loglik_grad, delta)
            - 0.5 * jnp.dot(delta, self._g_matvec(delta))
        ) + 0.5 * lam * jnp.sum(w_lam**2)
        # ℓ⋆ already holds −½ log |2π σ² I|, and log |Sₐ| = −P log λ
        # log |Sₐ| = −P log λ
        prior_cov_logdet = -p * jnp.log(lam)
        if self._strategy() is not None:
            # argminax.diagnose.evidence takes gaussx_linalg.logdet, not the
            # posterior's solver; the same formula with the solver's logdet,
            # log p(y) ≈ −𝒥 − ½ (log det H_λ + log |Sₐ|)
            logdet = posterior.logdet_precision()
            return -cost - 0.5 * (logdet + prior_cov_logdet)
        zero = jnp.zeros((), dtype=self.w_map.dtype)
        return argminax.diagnose.evidence(
            posterior, cost, zero, prior_cov_logdet=prior_cov_logdet
        ).value

    def optimize_prior_precision(
        self, *, num_grid: int = 4097, num_refine: int = 100
    ) -> LastLayerLaplace:
        r"""Return a copy with $\lambda$ maximizing the Laplace evidence.

        In the eigenbasis $G = Q \operatorname{diag}(g) Q^\top$ (the
        identity for ``"diag"``), with $c = Q^\top (G w^* + b)$,
        $d = Q^\top w^*$, $\beta = Q^\top b$ and
        $\omega = c / (g + \lambda)$ the rotated mode, the evidence of
        `log_marginal_likelihood` is the $O(P)$ scalar function

        $$
        \ell^* + \beta^\top (\omega - d)
            - \tfrac{1}{2} \sum_i g_i (\omega_i - d_i)^2
            - \tfrac{\lambda}{2} \lVert \omega \rVert^2
            + \tfrac{P}{2} \log \lambda
            - \tfrac{1}{2} \sum_i \log (g_i + \lambda).
        $$

        ``argminax.diagnose.optimize_prior_precision`` maximizes it over
        $\log \lambda$ on a grid spanning half the dtype's exponent range
        each way (so $\lambda$ and every term stay finite, even when
        $w^* = 0$), then refines by golden-section search in the grid cell
        either side of the best point; pyrox-nn supplies the eigenvalues
        $g$ and the fit terms in $\omega$. For a model linear in $w$ this
        maximizes the exact evidence.

        The search does not use ``solver``: after one eigendecomposition of
        $G$ each $\lambda$ costs $O(P)$, while an iterative solver would
        re-solve and re-estimate the log-determinant at every grid point.
        The returned copy keeps ``solver``, and its mode at the tuned
        $\lambda$ is solved with it.

        Args:
            num_grid: Grid points on $\log \lambda$.
            num_refine: Golden-section steps (each shrinks the bracket by
                0.618).

        Returns:
            A new `LastLayerLaplace` with the tuned ``prior_precision`` and
            ``w_mean`` $= w_\lambda$ at it.

        Raises:
            ValueError: If ``num_grid`` is below 3 or ``num_refine`` is
                negative (argminax's ``ValidationError``).
        """
        dtype = self.w_map.dtype
        if self.structure == "diag":
            g = self.ggn
            d, beta = self.w_map, self.loglik_grad
        else:
            g, q = gaussx_linalg.eig(
                lx.MatrixLinearOperator(
                    gaussx_linalg.symmetrize(self.ggn), lx.positive_semidefinite_tag
                )
            )
            d = einx.dot("p k, p -> k", q, self.w_map)
            beta = einx.dot("p k, p -> k", q, self.loglik_grad)
        # Round-off can leave eigenvalues of the PSD G slightly negative.
        g = jnp.clip(g.astype(dtype), 0.0) + self.jitter
        c = g * d + beta

        def fit_term(lam: Float[Array, ""]) -> Float[Array, ""]:
            # βᵀ(ω − d) − ½ ∑ᵢ gᵢ (ωᵢ − dᵢ)² − (λ/2) ‖ω‖²; argminax adds
            # (P/2) log λ − ½ ∑ᵢ log(gᵢ + λ)
            omega = c / (g + lam)
            delta = omega - d
            return (
                jnp.dot(beta, delta)
                - 0.5 * jnp.sum(g * delta**2)
                - 0.5 * lam * jnp.sum(omega**2)
            )

        lam = argminax.diagnose.optimize_prior_precision(
            g, fit_term, num_grid=num_grid, num_refine=num_refine
        )
        return eqx.tree_at(
            lambda m: (m.prior_precision, m.w_mean), self, (lam, self.mode(lam))
        )


def last_layer_laplace(
    predict_fn: Callable[[PyTree, Array], Array],
    params: PyTree,
    x: Array,
    y: Array,
    *,
    sigma: Float[Array, ""] | float,
    param_filter: Callable[[tuple, Any], bool],
    prior_precision: Float[Array, ""] | float = 1.0,
    structure: Literal["full", "diag"] = "full",
    jitter: float = 1e-8,
    solver: gaussx_linalg.AbstractSolverStrategy | None = None,
) -> LastLayerLaplace:
    r"""Fit a post-hoc GGN Laplace posterior over a parameter group.

    The fitted model is represented as in `ensemble_map` /
    `ensemble_predict`: a parameter PyTree (one member, no ensemble axis;
    an `equinox.Module` works) and ``predict_fn(params, x) -> f``. The
    weights $w$ selected by ``param_filter`` get a Gaussian posterior; every
    other leaf stays at its MAP value. With $J = \partial f / \partial w$ on
    the training inputs, $R = \sigma^2 I$ and prior $\mathcal{N}(0,
    \lambda^{-1} I)$,

    $$
    \Sigma_w^{-1} = J^\top R^{-1} J + \lambda I, \qquad
    \mathrm{Var}[f(x_*)] = J_* \Sigma_w J_*^\top.
    $$

    For a last layer that is linear in $w$, $J$ is the frozen feature
    matrix and this is exact Bayesian linear regression on those features.
    $J$ is formed densely with forward-mode autodiff, one pass per weight,
    so keep the group small (a last layer, not the network).

    The curvature, the evidence and the prior-precision search come from
    argminax: `LastLayerLaplace.log_marginal_likelihood` is
    ``argminax.diagnose.evidence`` at an ``argminax.curvature.Laplace``
    over $w$, $\mathcal{N}(w_\lambda, H_\lambda^{-1})$, and
    `LastLayerLaplace.optimize_prior_precision` is
    ``argminax.diagnose.optimize_prior_precision``. pyrox-nn keeps the
    choice of weights, the dense GGN and the linearized predictive.

    Args:
        predict_fn: ``(params, x) -> f``; any output shape (flattened for
            the Jacobian).
        params: MAP parameters, e.g. one member of `ensemble_map`'s output.
        x: Training inputs.
        y: Training targets, shaped like ``predict_fn(params, x)``.
        sigma: Gaussian observation noise standard deviation.
        param_filter: ``(path, leaf) -> bool`` on ``jax.tree_util`` key
            paths, as `param_group_optimizer`'s ``label_fn``; only inexact
            array leaves are considered.
        prior_precision: Isotropic prior precision $\lambda$.
        structure: ``"full"`` keeps $J^\top J$; ``"diag"`` keeps its
            diagonal (``gaussx_linalg.ggn_diagonal``).
        jitter: Added to the diagonal of the GGN (so of the precision)
            before factorizing, consistently in every use.
        solver: Optional gaussx solver strategy for the precision
            $H_\lambda$ with ``structure="full"``, e.g.
            ``gaussx_linalg.CGSolver(rtol=1e-6)``: the mode, the predictive
            variance (one solve per output point) and the evidence's
            log-determinant go through it, and it is passed to the argminax
            posterior. ``None`` keeps gaussx's dense dispatch. ``"diag"``
            ignores it. $G$ is still formed densely ($O(N P^2)$ time,
            $P^2$ memory) before any solver runs.

    Returns:
        A `LastLayerLaplace` posterior.

    Raises:
        ValueError: If ``structure`` is unknown or ``param_filter`` selects
            no weights.

    Examples:
        >>> import equinox as eqx
        >>> import jax
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from pyrox_nn import last_layer_laplace
        >>> model = eqx.nn.MLP(1, 1, 16, 2, activation=jnp.sin, key=jr.key(0))
        >>> X = jnp.linspace(-1.0, 1.0, 50)[:, None]
        >>> y = jnp.sin(3.0 * X[:, 0])
        >>> def predict(m, x):
        ...     return jax.vmap(m)(x)[:, 0]
        >>> # Key paths spell list indices out (".layers[2]"), so build the
        >>> # selector from the index rather than writing "layers[-1]".
        >>> last = f".layers[{len(model.layers) - 1}]"
        >>> def is_last(path, _leaf):
        ...     return jax.tree_util.keystr(path).startswith(last)
        >>> post = last_layer_laplace(
        ...     predict, model, X, y, sigma=0.1, param_filter=is_last
        ... )
        >>> post.w_map.shape  # 16 weights + 1 bias
        (17,)
        >>> post = post.optimize_prior_precision()
        >>> mean, var = post.predict(jnp.linspace(-1.5, 1.5, 7)[:, None])
        >>> mean.shape, var.shape
        ((7,), (7,))
    """
    if structure not in ("full", "diag"):
        raise ValueError(f"structure must be 'full' or 'diag', got {structure!r}.")
    w, unravel, rest = _split(params, param_filter)
    if w.shape[0] == 0:
        raise ValueError("param_filter selected no inexact array leaves of params.")
    f = _forward(predict_fn, unravel, rest, x)
    sigma = jnp.asarray(sigma, dtype=w.dtype)
    jac = jax.jacfwd(f)(w)  # (N, P)
    f_map = f(w)
    if structure == "diag":
        ggn = gaussx_linalg.ggn_diagonal(jac) / sigma**2
    else:
        # The dense P x P GGN, not gaussx_linalg.gauss_newton_precision's Woodbury
        # form: optimize_prior_precision eigendecomposes G once to search
        # lambda in O(P) per step, and storing G (P^2) instead of J (N P)
        # is what lets N, the number of field samples, far exceed P.
        ggn = einx.dot("n p, n q -> p q", jac, jac) / sigma**2
    resid = jnp.ravel(y) - f_map
    loglik_grad = einx.dot("n p, n -> p", jac, resid) / sigma**2
    log_lik = dist.Normal(f_map, sigma).log_prob(jnp.ravel(y)).sum()
    return LastLayerLaplace(
        predict_fn=predict_fn,
        params=params,
        param_filter=param_filter,
        w_map=w,
        w_mean=w,
        ggn=ggn,
        loglik_grad=loglik_grad,
        log_likelihood=log_lik,
        sigma=sigma,
        prior_precision=jnp.asarray(prior_precision, dtype=w.dtype),
        structure=structure,
        jitter=jitter,
        solver=solver,
    )
