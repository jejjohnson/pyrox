"""Model-facing GP entry points — ``GPPrior``, ``ConditionedGP``, and NumPyro hooks.

This module is the NumPyro-aware shell on top of ``gaussx``. pyrox holds
the kernel math and the model surface; ``gaussx`` holds every piece of
linear algebra. In particular the solver strategy is pluggable: every
entry here accepts any ``gaussx_linalg.AbstractSolverStrategy`` (default
``gaussx_linalg.DenseSolver()``) or separate solve / logdet strategies composed
via ``gaussx_linalg.ComposedSolver``.

Wave 2 scope: dense, finite-dimensional workflows only. Sparse variational
guides, pathwise samplers, state-space, and multi-output extensions land
in later waves.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Protocol, cast

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpyro
from gaussx_infer import (
    BlockLOOResult,
    PredictionCache,
    build_prediction_cache,
    extend_prediction_cache,
    leave_block_out_cv,
    log_marginal_likelihood,
    predict_covariance,
    predict_mean,
    predict_variance,
    unwhiten,
)
from gaussx_linalg import (
    AbstractLogdetStrategy,
    AbstractPreconditioner,
    AbstractSolverStrategy,
    PaddedCholesky,
    cholesky,
    masked_obs_covariance,
    safe_cholesky,
    solve_columns,
    sqrt,
    symmetrize,
)
from jaxtyping import Array, Bool, Float, Int
from numpyro import distributions as dist
from pyrox.likelihoods import _log_marginal_factor
from pyrox_gauss import MultivariateNormal

from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import (
    composite_call_context,
    freeze_kernel,
    matrix_free_operator,
    try_freeze_kernel,
    weighted_cross,
    with_fitted_kernel,
)
from pyrox_gp._masks import (
    HALF_LOG_2PI,
    check_mask,
    keep_observed,
    missing_constant,
    noise_shift,
    observed_jitter,
)
from pyrox_gp._protocols import Kernel, Likelihood
from pyrox_gp._solvers import compose_solver_fields


if TYPE_CHECKING:
    from pyrox_gp._inference_nongauss import ConditionedNonGaussGP, ConditionedSitesGP


class _NonGaussStrategy(Protocol):
    """Structural protocol for non-Gaussian inference strategies.

    The five strategies of pyrox-gp also take the keywords ``key`` (pyrox#551) and
    ``data``, and all but `QuasiNewtonInference` take ``mask``.
    `GPPrior.condition_nongauss` passes the three only when they are given.
    """

    def fit(
        self,
        prior: GPPrior,
        likelihood: Likelihood,
        y: Float[Array, " N"],
    ) -> ConditionedNonGaussGP: ...


def _psd_operator(K: Float[Array, "N N"]) -> lx.AbstractLinearOperator:
    """Wrap a Gram matrix as a PSD ``lineax`` operator.

    The positive-semidefinite tag lets gaussx route the matrix to
    Cholesky-based solvers / logdets when using ``AutoSolver``.
    """
    return lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)


class GPPrior(eqx.Module):
    """Finite-dimensional GP prior over a fixed training input set.

    Holds a kernel, training inputs ``X``, an optional mean function, the
    three linear-algebra choices (a solver, a preconditioner and a
    log-determinant), and a small diagonal jitter for numerical stability on
    otherwise-singular prior covariances.

    The three choices are separate fields, composed once by
    `solver_strategy` with `gaussx_linalg.compose_solver`, and every quantity of
    the prior uses the result. With the system
    $A = K + (\\text{jitter} + \\sigma^2) I$:

    | Quantity | Solve | Log-determinant |
    | --- | --- | --- |
    | `log_marginal`, `gp_factor`, `log_prob` | yes | yes |
    | `condition`, `ConditionedGP.predict` | yes | no |
    | pathwise sampling | yes | no |

    ``solver`` with ``preconditioner`` sets the solves, and ``logdet`` (or
    the solver's own) the determinant. None of the three set is
    `gaussx_linalg.DenseSolver`, as before.

    Attributes:
        kernel: Any `pyrox_gp.Kernel` — evaluated on ``X``.
        X: Training inputs of shape ``(N, D)``.
        mean_fn: Callable ``X -> (N,)`` or ``None`` for the zero mean.
        solver: Any ``gaussx_linalg.AbstractSolverStrategy``. Defaults to
            ``gaussx_linalg.DenseSolver()`` — swap for ``CGSolver``,
            ``BBMMSolver``, ``ComposedSolver(solve=..., logdet=...)``, etc.
            Every gaussx solver runs on the matrix-free operator, but the
            system is symmetric positive definite, so CG
            (`pyrox_gp.matfree_solver`, `pyrox_gp.bbmm_solver`, ``CGSolver``,
            ``PreconditionedCGSolver``, ``BBMMSolver``) is the sensible
            choice; ``MINRESSolver`` and ``LSMRSolver`` also converge, and
            LSMR works on the squared condition number, so it is slower.
            Which solver, preconditioner and log-determinant to pick for a
            size and a kernel, with measured errors and times, is the guide
            [Choosing the solver](https://jejjohnson.github.io/pyrox/gp-solver-choices/).
        preconditioner: Optional ``gaussx_linalg.AbstractPreconditioner`` for the
            solve, and for the log-determinant of a ``BBMMSolver``, whose
            shared pass uses $P$ itself. Keyword only. A lazy one
            (``gaussx_linalg.NystromPreconditioner.lazy(rank, key=key)``) is
            rebuilt from the system at every solve, so it follows the
            kernel's hyperparameters; gaussx stops its gradient, so a
            stale one changes the iteration count and not the result. It
            needs an iterative ``solver``: with ``solver=None``
            (``DenseSolver``) the prior raises at construction. A lazy
            preconditioner reads the system as $K + \\mathrm{diag}(d)$
            (`gaussx_linalg.split_diagonal`), so it needs ``matrix_free=True``; a
            dense prior takes one built with ``from_operator``.
        logdet: Optional ``gaussx_linalg.AbstractLogdetStrategy`` for
            $\\log \\det A$ in place of the solver's own (for example
            ``gaussx_linalg.SLQLogdet`` or ``gaussx_linalg.DenseLogdet`` next to a CG
            solve). Keyword only. A stochastic estimator without a key
            reuses its probes at every call, so NUTS then samples a fixed
            approximation of the posterior and not the posterior; wrap it in
            ``gaussx_linalg.KeyedSolver`` with a key per step to vary them.
        jitter: Diagonal regularization added to the prior covariance
            for numerical stability. Not a noise model — use
            ``noise_var`` on `condition` for that. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.
        matrix_free: If ``True``, never form ``K``. The covariance is the
            `lineax.AddLinearOperator` of a matrix-free kernel operator
            (row blocks of ``K`` evaluated per matvec, ``O(block_size N)``
            memory, gradients included) and ``diag(jitter + noise_var)``, with
            one noise variance or one per reading. Pair
            it with an iterative solver, normally `pyrox_gp.matfree_solver`
            or `pyrox_gp.bbmm_solver`, which read the noise from the sum; a
            dense solver materialises ``K`` again. NumPyro-aware
            kernels are resolved once per call through ``frozen()``.
            Matrix-free entry points: `log_prob`, `log_marginal`,
            `condition` and its predictions, `gp_factor`,
            `pyrox_gp.PathwiseSampler` on the conditioned GP, and prior
            draws with ``method="krylov"`` (`sample`,
            ``gp_sample(whitened=True)``), and, with an iterative solver,
            the non-Gaussian strategies other than quasi-Newton
            (`condition_nongauss` with Laplace, Gauss-Newton, posterior
            linearisation or EP, and `gp_laplace_factor`; pyrox#551,
            pyrox#552). The default Cholesky draws and
            `pyrox_gp.QuasiNewtonInference` form ``K`` and raise
            ``ValueError`` on a matrix-free prior.
        block_size: Rows of ``K`` per matvec step when ``matrix_free``.

    Examples:
        BBMM with a preconditioner, or CG with a separate stochastic
        log-determinant, on $10^5$ stations:

        ```python
        import gaussx_infer
        import gaussx_linalg
        import jax.random as jr
        import pyrox_gp as px

        # X: (100_000, 2) station coordinates
        preconditioner = gaussx_linalg.NystromPreconditioner.lazy(rank=300,
        key=jr.key(0))
        prior = px.GPPrior(
            px.Matern(nu=1.5),
            X,
            solver=gaussx_linalg.BBMMSolver(num_probes=50),
            preconditioner=preconditioner,
            matrix_free=True,
        )
        prior = px.GPPrior(
            px.Matern(nu=1.5),
            X,
            solver=gaussx_linalg.CGSolver(rtol=1e-4),
            preconditioner=preconditioner,
            logdet=gaussx_linalg.SLQLogdet(num_probes=50),
            matrix_free=True,
        )
        log_marginal = prior.log_marginal(y, noise_var)
        mean, variance = prior.condition(y, noise_var).predict(X_star)
        ```

        Exact GP regression on $10^5$ stations, hyperparameters by SVI:

        ```python
        import jax.random as jr
        import numpyro
        import numpyro.distributions as dist
        import pyrox_gp as px

        # X: (100_000, 2) station coordinates, y: (100_000,) readings
        solver = px.matfree_solver(rank=500, key=jr.key(0))

        def model(X, y):
            kernel = px.Matern(nu=1.5, init_lengthscale=0.1)
            prior = px.GPPrior(kernel, X, solver=solver, matrix_free=True)
            noise_var = numpyro.param(
                "noise_var", 0.1, constraint=dist.constraints.positive
            )
            px.gp_factor("y", prior, y, noise_var)

        # numpyro.infer.SVI(model, lambda X, y: None, optax.adam(1e-2),
        #                   numpyro.infer.Trace_ELBO()).run(key, 500, X, y)
        ```
    """

    kernel: Kernel
    X: Float[Array, "N D"]
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None = None
    solver: AbstractSolverStrategy | None = None
    jitter: float | Float[Array, ""] | None = None
    matrix_free: bool = eqx.field(static=True, default=False)
    block_size: int = eqx.field(static=True, default=256)
    # keyword only, so positional calls up to block_size keep working
    preconditioner: AbstractPreconditioner | None = eqx.field(
        default=None, kw_only=True
    )
    logdet: AbstractLogdetStrategy | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self) -> None:
        # rejected combinations raise here, naming the fields (type checks only)
        self.solver_strategy()

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros(X.shape[0], dtype=X.dtype)
        return self.mean_fn(X)

    def _matrix_free_operator(
        self,
        noise_var: Float[Array, ""] | Float[Array, " N"],
        mask: Bool[Array, " N"] | None = None,
    ) -> lx.AbstractLinearOperator:
        # K + diag(jitter + σ²), and M K M + (I − M) around it with a mask
        kernel = freeze_kernel(self.kernel)
        shift = noise_shift(self.jitter, kernel.diag(self.X), noise_var, mask)
        return matrix_free_operator(
            kernel, self.X, shift, block_size=self.block_size, mask=mask
        )

    def _prior_operator(self) -> lx.AbstractLinearOperator:
        if self.matrix_free:
            return self._matrix_free_operator(jnp.zeros((), self.X.dtype))
        K = self.kernel(self.X, self.X)
        K = K.at[jnp.diag_indices_from(K)].add(
            resolve_jitter(self.jitter, jnp.diagonal(K))
        )
        return _psd_operator(K)

    def _noisy_operator(
        self,
        noise_var: Float[Array, ""] | Float[Array, " N"],
        mask: Bool[Array, " N"] | None = None,
    ) -> lx.AbstractLinearOperator:
        if self.matrix_free:
            return self._matrix_free_operator(noise_var, mask)
        K = self.kernel(self.X, self.X)
        K = K.at[jnp.diag_indices_from(K)].add(
            noise_shift(self.jitter, jnp.diagonal(K), noise_var, mask)
        )
        operator = _psd_operator(K)
        # M Σ_y M + (I − M)
        return operator if mask is None else masked_obs_covariance(operator, mask)

    def solver_strategy(self) -> AbstractSolverStrategy:
        """The ``solver``, ``preconditioner`` and ``logdet`` fields as one strategy.

        Composed by `gaussx_linalg.compose_solver`: none of the three set is
        `gaussx_linalg.DenseSolver`, and a ``solver`` alone is returned unchanged.

        Returns:
            The `gaussx_linalg.AbstractSolverStrategy` every quantity of the prior
            uses.

        Raises:
            ValueError: For a combination `gaussx_linalg.compose_solver` rejects,
                naming the three fields.
        """
        return compose_solver_fields(
            "GPPrior", self.solver, self.preconditioner, self.logdet
        )

    def _resolved_solver(self) -> AbstractSolverStrategy:
        return self.solver_strategy()

    def log_prob(self, f: Float[Array, " N"]) -> Float[Array, ""]:
        r"""Marginal log-density of ``f`` under the GP prior.

        Computes $\log \mathcal{N}(f \mid \mu(X), K(X, X) + \text{jitter}\,I)$
        using `gaussx_infer.log_marginal_likelihood`, so any solver strategy
        on this prior applies.
        """
        return log_marginal_likelihood(
            self.mean(self.X),
            self._prior_operator(),
            f,
            solver=self._resolved_solver(),
        )

    def sample(
        self,
        key: Array,
        *,
        method: Literal["cholesky", "krylov"] = "cholesky",
        lanczos_order: int = 100,
    ) -> Float[Array, " N"]:
        r"""Draw ``f \sim p(f) = \mathcal{N}(\mu(X), K + \text{jitter}\,I)``.

        This is the non-NumPyro analogue of `gp_sample` — useful for tests,
        diagnostics, and prior-sample initialization without registering a
        sample site.

        Args:
            key: PRNG key.
            method: ``"cholesky"`` (default) wraps the prior in a
                `pyrox_gauss.MultivariateNormal` with the configured
                `solver`, which factorises the dense ``K``, so it raises on
                a matrix-free prior. ``"krylov"`` draws
                $f = \mu + \hat K^{1/2} v$, $v \sim \mathcal{N}(0, I)$,
                with the symmetric root applied by Lanczos
                (`gaussx_linalg.sqrt` with ``lanczos_order``): matrix-free, and
                exact up to the Lanczos error.
            lanczos_order: Lanczos steps of ``method="krylov"``. The error
                falls with the condition number of $K + \text{jitter}\,I$,
                so the jitter sets the cost: at $N = 1000$, 100 steps gave
                a relative error of the draws below $10^{-5}$ for an RBF
                and a Matérn-1/2 kernel (condition numbers $2 \cdot 10^8$
                and $2 \cdot 10^4$), and 30 steps about $10^{-2}$.

        Returns:
            One draw of ``f`` at the training inputs, shape ``(N,)``.

        Raises:
            ValueError: For an unknown ``method``, or for
                ``method="cholesky"`` on a matrix-free prior.
        """
        _check_draw_method(method)
        op = self._prior_operator()
        loc = self.mean(self.X)
        if method == "krylov":
            # v ~ N(0, I)
            normals = jax.random.normal(key, loc.shape, dtype=self.X.dtype)
            # f = μ + K̂^½ v, the root applied by Lanczos
            return loc + sqrt(op, lanczos_order=lanczos_order).mv(normals)
        if self.matrix_free:
            raise ValueError(_dense_draw_message("GPPrior.sample"))
        mvn = MultivariateNormal(loc, op, solver=self._resolved_solver())
        return mvn.sample(key)

    def log_marginal(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
    ) -> Float[Array, ""]:
        r"""Collapsed log marginal likelihood $\log p(y \mid X, \theta)$.

        $$
        \log p(y \mid X, \theta)
          = \log \mathcal{N}\!\left(y \mid \mu(X),\,
            K + (\text{jitter} + \sigma^2) I\right),
        $$

        through `gaussx_infer.log_marginal_likelihood` with this prior's solver,
        the latent function integrated out. The prior's ``jitter`` is added
        with the noise, so the covariance is the one `condition` builds.
        `gp_factor` registers this value.

        Args:
            y: Observations at the training inputs, shape ``(N,)``.
            noise_var: Observation noise variance $\sigma^2$, one scalar or
                one per observation.
            mask: ``True`` where a reading exists. The value is then the
                log-density of the observed readings alone; ``y`` and
                ``noise_var`` are not read in the other rows and may be NaN
                there. The cost stays that of all ``N`` rows, so this is for a
                fixed shape under ``jit`` or ``vmap``; otherwise drop the rows.

        Returns:
            The scalar log marginal likelihood.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import GPPrior, RBF
            >>> X = jnp.linspace(0.0, 1.0, 8)[:, None]
            >>> prior = GPPrior(RBF(init_lengthscale=0.3), X)
            >>> log_marg = prior.log_marginal(jnp.sin(6.0 * X[:, 0]), jnp.asarray(0.05))
        """
        mask = check_mask(mask, (self.X.shape[0],))
        mean = self.mean(self.X)
        with composite_call_context(self.kernel):
            operator = self._noisy_operator(noise_var, mask)
        value = log_marginal_likelihood(
            mean,
            operator,
            y if mask is None else jnp.where(mask, y, mean),
            solver=self._resolved_solver(),
        )
        return value + missing_constant(mask, value.dtype)

    def condition(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        capacity: int | None = None,
    ) -> ConditionedGP:
        """Condition on Gaussian-likelihood observations ``y``.

        ``noise_var`` is one scalar, or one variance per observation.

        ``mask`` is ``True`` where a reading exists. The posterior is that of
        the observed rows alone, and ``y`` and ``noise_var`` may be NaN in the
        others; every row of ``X`` has to be finite. The shapes and the cost
        stay those of all ``N`` rows, for ``jit`` and ``vmap``.

        ``capacity`` is the largest number of readings that the posterior will
        ever hold, at least ``N``. The arrays then have that size from the start,
        with the free rows masked, so `ConditionedGP.condition_on` keeps every
        shape and works inside ``jit`` and ``lax.scan``. It costs
        ``capacity ** 2`` numbers. This posterior holds one noise variance per row, so
        ``predict(include_noise=True)`` refuses it, and the plain kernellib kernel at
        the current hyperparameters. A ``mean_fn`` is a function and no
        array, so for ``scan`` split it off with ``equinox.partition``.

        Precomputes
        ``alpha = (K + (jitter + noise_var) * I)^{-1} (y - mu(X))`` and
        caches it in the returned `ConditionedGP`. The same
        ``jitter`` regularization configured on this prior is included
        alongside ``noise_var`` in the conditioned operator and solve, so
        every downstream predict / sample call sees the regularized
        covariance.

        The operator construction and any subsequent hyperparameter
        capture share one kernel context, so for Pattern B/C
        kernels with priors the cached operator, the resolved
        hyperparameters and the frozen kernel on the returned
        `ConditionedGP` come from the same draw. The posterior's ``prior.kernel``
        is that frozen kernel, so ``predict`` draws nothing again, and the
        posterior can be saved, returned from ``jit`` and cast to another dtype.
        A kernel without a kernellib counterpart stays as it is.
        """
        mask = check_mask(mask, (self.X.shape[0],))
        if capacity is not None:
            return self._condition_padded(y, noise_var, mask, capacity)
        mean = self.mean(self.X)
        if mask is not None:
            # a missing reading has the residual zero, and no NaN gets further
            y = jnp.where(mask, y, mean)
            noise_var = jnp.asarray(noise_var)
            if noise_var.ndim > 0:
                noise_var = jnp.where(mask, noise_var, 0.0)
        with composite_call_context(self.kernel):
            operator = self._noisy_operator(noise_var, mask)
            resolved_hyperparams = _resolve_kernel_hyperparams(self.kernel)
            frozen_kernel = try_freeze_kernel(self.kernel)
            prior = with_fitted_kernel(self, frozen_kernel)
        cache = build_prediction_cache(
            operator, y - mean, solver=self._resolved_solver()
        )
        return ConditionedGP(
            prior=prior,
            y=y,
            noise_var=noise_var,
            cache=cache,
            operator=operator,
            resolved_hyperparams=resolved_hyperparams,
            frozen_kernel=frozen_kernel,
            mask=mask,
        )

    def _condition_padded(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
        mask: Bool[Array, " N"] | None,
        capacity: int,
    ) -> ConditionedGP:
        """`condition` with ``capacity - N`` free rows, all masked."""
        count = self.X.shape[0]
        free = capacity - count
        if free < 0:
            raise ValueError(
                f"capacity must be at least the {count} readings, got {capacity}."
            )
        if self.matrix_free:
            raise ValueError(
                "condition(capacity=...) keeps a Cholesky factor, which a "
                "matrix-free prior never forms; use a dense prior."
            )
        # a free row repeats X[0], so that the kernel and the mean are finite there
        X = jnp.concatenate([self.X, jnp.repeat(self.X[:1], free, axis=0)])
        observed = jnp.ones(count, bool) if mask is None else mask
        noise = jnp.broadcast_to(jnp.asarray(noise_var, X.dtype), (count,))
        # rebuilding a pytree empties a `Parameterized` kernel, and a loop does so at
        # every step, so this posterior keeps the plain kernel of this draw
        with composite_call_context(self.kernel):
            frozen = try_freeze_kernel(self.kernel)
            # one number for the rows of today and for those that `condition_on` adds
            jitter = observed_jitter(self.jitter, self.kernel.diag(self.X), mask)
        kernel = self.kernel if frozen is None else frozen
        prior = dataclasses.replace(self, X=X, kernel=kernel, jitter=jitter)
        posterior = prior.condition(
            jnp.pad(y, (0, free)),
            jnp.pad(noise, (0, free)),
            mask=jnp.pad(observed, (0, free)),
        )
        if posterior.cache.factor is None:
            raise ValueError(
                "condition(capacity=...) needs a solver that keeps a Cholesky factor "
                "(solver=None or DenseSolver)."
            )
        return dataclasses.replace(posterior, count=jnp.asarray(count))

    def condition_nongauss(
        self,
        likelihood: Likelihood,
        y: Float[Array, " N"],
        *,
        strategy: _NonGaussStrategy,
        key: Array | None = None,
        data: Mapping[str, Array] | None = None,
        mask: Bool[Array, " N"] | None = None,
    ) -> ConditionedNonGaussGP | ConditionedSitesGP:
        """Condition on a non-Gaussian likelihood via a site-based strategy.

        Convenience that forwards to ``strategy.fit(self, likelihood, y)``,
        with ``key=key`` when a key is given: the PRNG key of a stochastic
        log-determinant in the evidence (CG's SLQ, `gaussx_linalg.BBMMSolver`),
        which every pyrox-gp strategy accepts (pyrox#551). ``data`` is passed on
        the same way: extra arrays with one row per reading, which an observation
        model such as `pyrox_gp.DistLikelihood` reads as ``data[key]``.
        Pick any of the site-based strategies in
        `pyrox_gp._inference_nongauss`:
        `pyrox_gp.LaplaceInference`,
        `pyrox_gp.GaussNewtonInference`,
        `pyrox_gp.PosteriorLinearization`,
        `pyrox_gp.ExpectationPropagation`, or
        `pyrox_gp.QuasiNewtonInference`. Returns a
        `pyrox_gp.ConditionedNonGaussGP` with the same
        ``predict`` / ``predict_mean`` / ``predict_var`` API as the
        Gaussian-likelihood `ConditionedGP`. With a ``mask``, ``True`` for the
        readings that exist, it is a `pyrox_gp.ConditionedSitesGP` with the same
        methods; `QuasiNewtonInference` takes no mask.

        Examples:

            from pyrox_gp import (
                BernoulliLikelihood,
                ExpectationPropagation,
                GPPrior,
                RBF,
            )

            prior = GPPrior(kernel=RBF(), X=X)
            cond = prior.condition_nongauss(
                BernoulliLikelihood(), y,
                strategy=ExpectationPropagation(),
            )
            mean, var = cond.predict(X_star)
        """
        given = {"key": key, "data": data, "mask": mask}
        options = {name: value for name, value in given.items() if value is not None}
        return cast(Any, strategy).fit(self, likelihood, y, **options)


def _check_draw_method(method: str) -> None:
    if method not in ("cholesky", "krylov"):
        raise ValueError(f"method must be 'cholesky' or 'krylov', got {method!r}")


def _dense_draw_message(entry: str) -> str:
    """Why a Cholesky prior draw refuses a matrix-free prior (pyrox#559)."""
    return (
        f"{entry} on GPPrior(matrix_free=True) needs a Cholesky factor of the "
        "N x N kernel matrix, which a matrix-free prior never forms. Use "
        'method="krylov" (a matrix-free Lanczos square root), a dense prior '
        "(matrix_free=False), gp_sample(whitened=False) inside a model "
        "(inference needs only its log-density), or pathwise draws "
        "(pyrox_gp.PathwiseSampler) for posterior paths."
    )


def _resolve_kernel_hyperparams(
    kernel: Kernel,
) -> tuple[Float[Array, ""], Float[Array, ""]] | None:
    """Capture ``(variance, lengthscale)`` for kernels that expose them.

    Must be called inside the same `call_context` as the
    kernel evaluation that downstream code wants to stay consistent
    with — Pattern B/C kernels register their priors per call, and a
    fresh outer context would resample.

    Returns ``None`` for kernels without those names so callers fall
    back to whatever default the consumer expects (e.g.
    `pyrox_gp._basis.draw_rff_cosine_basis` will read them itself).
    """
    get_param = getattr(kernel, "get_param", None)
    if get_param is None:
        return None
    try:
        variance = jnp.asarray(get_param("variance"))
        lengthscale = jnp.asarray(get_param("lengthscale"))
    except (KeyError, AttributeError, ValueError):
        return None
    return variance, lengthscale


class GradientPosterior(NamedTuple):
    r"""Gaussian posterior over $\nabla f$ at $M$ test points (point-major).

    Returned by `ConditionedGP.predict_gradient`. A ``NamedTuple``, so it is
    a pytree and passes through ``jit`` / ``vmap``.

    Attributes:
        mean: $\mathbb{E}[\nabla f(x_{*,m}) \mid y]$, shape ``(M, D)``.
        cov: The posterior covariance of the gradient, or ``None``.
            With ``cov="marginal"`` the per-point blocks, shape
            ``(M, D, D)``: ``cov[m]`` is
            $\operatorname{Cov}[\nabla f(x_{*,m}) \mid y]$. With
            ``cov="full"`` the joint, shape ``(M, D, M, D)``:
            ``cov[a, i, b, j]`` is
            $\operatorname{Cov}[\partial_i f(x_{*,a}), \partial_j f(x_{*,b}) \mid y]$;
            flatten it with
            ``einx.id("a i b j -> (a i) (b j)", cov)``. ``None``
            with ``cov="none"``.

    Examples:
        ```python
        post = cond.predict_gradient(X_star)  # X_star: (M, D)
        post.mean.shape  # (M, D)
        post.cov.shape  # (M, D, D)
        ```
    """

    mean: Float[Array, "M D"]
    cov: Float[Array, "M D D"] | Float[Array, "M D M D"] | None


def _derivative_kernel(kernel: Kernel) -> kl.AbstractKernel:
    """Freeze ``kernel`` to a plain kernellib kernel for differentiation.

    Must run inside the caller's `call_context`, so the frozen
    hyperparameters are the draw every other kernel read in the call sees.
    A `pyrox_gp` kernel without a kernellib counterpart cannot be frozen;
    its ``NotImplementedError`` is re-raised with what to do about it.
    """
    try:
        frozen = freeze_kernel(kernel)
    except NotImplementedError as err:
        raise NotImplementedError(
            f"{err} The gradient posterior differentiates the kernel with "
            "kernellib's Derivative kernels, which need a plain kernellib "
            "kernel: give the class `_frozen_cls` / `_frozen_params` so "
            "`frozen()` works, or build the GPPrior on a kernellib kernel."
        ) from err
    return frozen


def _holds_derivative_rows(kernel: kl.AbstractKernel) -> bool:
    """Whether the kernel, or a part of a composite, reads rows ``[x, i]``."""

    def is_indexed(node: object) -> bool:
        return isinstance(node, kl.DerivativeIndexed)

    return any(map(is_indexed, jax.tree.leaves(kernel, is_leaf=is_indexed)))


def _reject_derivative_rows(kernel: kl.AbstractKernel, entry: str) -> None:
    """Refuse a posterior on rows ``[x, i]``, whose index is not an input."""
    if _holds_derivative_rows(kernel):
        raise NotImplementedError(
            f"{entry} is not available on a posterior conditioned on "
            "DerivativeIndexed rows; use predict_gradient for the gradient of f."
        )


def _cross_gradient(
    kernel: kl.AbstractKernel,
    X_star: Float[Array, "M D"],
    X: Float[Array, "N D"],
) -> Float[Array, "DM N"]:
    r"""$G = \partial_1 K(X_*, X)$ in kind-major rows ``(d m)``.

    Row ``d * M + m`` holds $\partial k(x_{*,m}, x_n) / \partial x_{*,d}$,
    the ordering of ``kernellib.derivative_inputs(X_star, values=False)``.
    Each block is one ``kernellib.Derivative(kernel, dx=d)`` Gram, which
    also rejects kernels whose GP is not mean-square differentiable.
    """
    blocks = [kl.Derivative(kernel, dx=d)(X_star, X) for d in range(X_star.shape[-1])]
    return einx.id("d m n -> (d m) n", jnp.stack(blocks))


def _whitened_cross(
    cache: PredictionCache,
    A: Float[Array, "K N"],
    B: Float[Array, "L N"],
    *,
    solver: AbstractSolverStrategy,
) -> tuple[Float[Array, "N K"], Float[Array, "N L"]]:
    r"""Split $A\,\hat K^{-1} B^\top = P^\top Q$ using the cached solve.

    The two branches of `gaussx_infer.predict_variance`, with no refactorisation
    of $\hat K$. With the cached Cholesky factor $\hat K = L L^\top$,
    $P = L^{-1} A^\top$ and $Q = L^{-1} B^\top$ (triangular solves only;
    $Q = P$ when ``B is A``, so the downdate $P^\top P$ is PSD). Without
    a factor (matrix-free / iterative solvers), $P = A^\top$ and
    $Q = \hat K^{-1} B^\top$, solved column by column with ``solver`` on
    the cached operator. Callers contract ``P`` and ``Q`` over ``n``.
    """
    if cache.factor is not None:
        P = solve_columns(cache.factor, einx.id("k n -> n k", A))
        if B is A:
            return P, P
        return P, solve_columns(cache.factor, einx.id("l n -> n l", B))
    if cache.operator is None:
        raise ValueError(
            "This PredictionCache holds only alpha; the gradient posterior "
            "needs the training operator (build it with GPPrior.condition)."
        )
    Q = solve_columns(cache.operator, einx.id("l n -> n l", B), solver=solver)
    return einx.id("k n -> n k", A), Q


def _mean_fn_gradient(
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None,
    X_star: Float[Array, "M D"],
) -> Float[Array, "M D"]:
    r"""$\nabla m(x_{*,m})$ per test point by autodiff; zero without a mean."""
    if mean_fn is None:
        return jnp.zeros_like(X_star)
    return jax.vmap(jax.grad(lambda x: mean_fn(x[None])[0]))(X_star)


def resolve_joint(joint: bool | None, entry: str) -> bool:
    """The ``joint`` argument of ``entry``, with a warning while its default moves."""
    if joint is None:
        warnings.warn(
            f"{entry} draws every test point independently by default, so sums and "
            "averages over the points get wrong error bars. The next minor release "
            "of pyrox-gp draws them jointly. Pass joint=True for that now, or "
            "joint=False to keep independent draws.",
            DeprecationWarning,
            # this function, `sample`, and the wrapper of a bound module method
            stacklevel=4,
        )
        return False
    return joint


def posterior_normal(
    mean: Float[Array, " T"],
    covariance: Float[Array, "T T"],
    prior_variance: Float[Array, " T"],
) -> MultivariateNormal:
    """A posterior as a distribution, with no variance below its rounding error.

    The covariance is the difference of two matrices of the size of
    ``prior_variance``, so a smaller variance than ``eps`` times that has no
    correct digit and can come out negative.
    """
    diagonal = jnp.diagonal(covariance)
    floor = 4 * jnp.finfo(covariance.dtype).eps * prior_variance
    raised = covariance.at[jnp.diag_indices_from(covariance)].set(
        jnp.maximum(diagonal, floor)
    )
    return MultivariateNormal(
        mean,
        lx.MatrixLinearOperator(symmetrize(raised), lx.positive_semidefinite_tag),
    )


def draw_joint(
    key: Array, distribution: MultivariateNormal, n_samples: int
) -> Float[Array, "S T"]:
    r"""``n_samples`` rows $\mu + L z$ with $L L^\top$ the covariance.

    The factor comes from `gaussx_linalg.safe_cholesky`, which adds jitter only
    where rounding needs it. ``distribution.sample`` takes a symmetric square root:
    more work, and with poor gradients, since most eigenvalues of a posterior
    covariance lie together at the jitter.
    """
    factor = safe_cholesky(distribution.cov_operator)
    normals = jax.random.normal(
        key, (n_samples, factor.shape[0]), dtype=distribution.loc.dtype
    )
    return distribution.loc + einx.dot("t u, s u -> s t", factor, normals)


def sum_terms(kernel: Kernel, entry: str) -> tuple[kl.AbstractKernel, ...]:
    """The terms of a kernel that is a sum at its top level."""
    if not isinstance(kernel, kl.Sum):
        raise ValueError(
            f"{entry} needs a kernel that is a sum at its top level, such as "
            f"trend + season; got {type(kernel).__name__}."
        )
    return kernel.kernels


def term_positions(num_terms: int, component: int | Sequence[int]) -> list[int]:
    """``component`` as different positions among ``num_terms`` terms."""
    chosen = (component,) if isinstance(component, int) else tuple(component)
    positions = [range(num_terms)[index] for index in chosen]
    if not positions or len(set(positions)) < len(positions):
        raise ValueError(
            f"component must name one or more different terms, got {component!r}."
        )
    return positions


def _leave_blocks_out(
    prior: GPPrior,
    operator: lx.AbstractLinearOperator,
    y: Float[Array, " N"],
    mask: Bool[Array, " N"] | None,
    blocks: Int[Array, " N"] | None,
    num_blocks: int | None,
    max_block_size: int | None,
) -> BlockLOOResult:
    """`gaussx_infer.leave_block_out_cv` with a mean function and a mask."""
    if blocks is None:
        blocks, num_blocks, max_block_size = jnp.arange(y.shape[0]), y.shape[0], 1
    elif jnp.shape(blocks) != y.shape:
        raise ValueError(
            f"blocks must hold one number for each of the {y.shape[0]} rows, missing "
            f"and free ones included; got the shape {jnp.shape(blocks)}."
        )
    mean = prior.mean(prior.X)
    result = leave_block_out_cv(
        operator,
        keep_observed(y - mean, mask),
        blocks,
        num_blocks=num_blocks,
        max_block_size=max_block_size,
        solver=prior._resolved_solver(),
    )
    means, variances = result.means + mean, result.variances
    scores = result.log_likelihoods
    if mask is not None:
        # a missing row of the block is a standard normal at zero, −½ log 2π
        scores = scores.at[blocks].add(jnp.where(mask, 0.0, HALF_LOG_2PI))
        means = jnp.where(mask, means, jnp.nan)
        variances = jnp.where(mask, variances, jnp.nan)
    return BlockLOOResult(log_likelihoods=scores, means=means, variances=variances)


class ConditionedGP(eqx.Module):
    """GP conditioned on Gaussian-likelihood training observations.

    Holds the precomputed training solve ``alpha`` (via
    `gaussx_infer.PredictionCache`) and the noisy covariance operator so
    predictions at multiple test sets reuse the training solve.
    ``frozen_kernel`` is the plain kernellib kernel at the hyperparameters
    that built that operator, or ``None`` if the kernel has no plain
    counterpart; `pyrox_gp.PathwiseSampler` draws its prior paths from it.
    ``mask`` is that of `GPPrior.condition`, and ``y`` holds the prior mean in
    the missing rows. ``count`` is the number of rows in use when the posterior
    was made with a ``capacity``, and ``None`` otherwise.

    Which of the joint predictions to use depends on the question and on the
    number of test points $T$:

    - An average or another sum over the test points, with its error:
      `predict_linear`, which holds $J (N + T)$ numbers for $J$ sums.
    - Joint draws, or the whole covariance: `sample` with ``joint=True`` and
      `predict_joint`, which hold $T^2$ numbers, 800 MB for 10,000 points in
      float64.
    - Joint draws over a large map: `pyrox_gp.PathwiseSampler`, whose prior part
      is approximate.
    """

    prior: GPPrior
    y: Float[Array, " N"]
    noise_var: Float[Array, ""] | Float[Array, " N"]
    cache: PredictionCache
    operator: lx.AbstractLinearOperator
    resolved_hyperparams: tuple[Float[Array, ""], Float[Array, ""]] | None = None
    frozen_kernel: Kernel | None = None
    mask: Bool[Array, " N"] | None = None
    count: Int[Array, ""] | None = None

    def _cross(
        self, kernel: Kernel, X_star: Float[Array, "M D"]
    ) -> Float[Array, "M N"]:
        # K_*X M: a missing reading is correlated with nothing
        return keep_observed(kernel(X_star, self.prior.X), self.mask)

    def predict_mean(self, X_star: Float[Array, "M D"]) -> Float[Array, " M"]:
        r"""$\mu_* = \mu(X_*) + K_{*f}\,\alpha$."""
        with composite_call_context(self.prior.kernel):
            K_cross = self._cross(self.prior.kernel, X_star)
        return self.prior.mean(X_star) + predict_mean(self.cache, K_cross)

    def predict_var(self, X_star: Float[Array, "M D"]) -> Float[Array, " M"]:
        r"""Diagonal predictive variance at ``X_*``.

        $$
        \sigma^2_{*,i} = k(x_{*,i}, x_{*,i})
            - K_{*f}[i,:] \cdot (K + \sigma^2 I)^{-1} K_{f*}[:,i]
        $$

        ``K_cross`` and ``K_diag`` are computed under one shared kernel
        context so Pattern B / C kernels with prior'd hyperparameters
        register their NumPyro sites once and reuse them across both
        kernel calls (and the cached training solve).
        """
        with composite_call_context(self.prior.kernel):
            K_cross = self._cross(self.prior.kernel, X_star)
            K_diag = self.prior.kernel.diag(X_star)
        return predict_variance(
            self.cache,
            K_cross,
            K_diag,
            solver=self.prior._resolved_solver(),
        )

    def predict(
        self, X_star: Float[Array, "M D"], *, include_noise: bool = False
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        r"""Return ``(mean, variance)`` at ``X_*`` as a tuple.

        Both kernel evaluations share a single kernel context; see
        `predict_var`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            include_noise: Add the noise variance $\sigma^2$ the posterior
                was conditioned on, giving the variance of a new
                observation rather than of the latent function. The jitter
                is not noise and is left out; the mean is unchanged. It
                needs one noise variance for every observation.

        Returns:
            The predictive mean and variance, each of shape ``(M,)``.

        Raises:
            ValueError: For ``include_noise=True`` when the posterior was
                conditioned on a noise variance per observation, which says
                nothing about the noise at ``X_star``.
        """
        if include_noise and jnp.size(self.noise_var) > 1:
            raise ValueError(
                "predict(include_noise=True) needs one scalar noise_var, but this "
                "GP was conditioned on one per observation; add the noise "
                "variance of the new observations to the returned variance."
            )
        with composite_call_context(self.prior.kernel):
            mean, var = self.predict_mean(X_star), self.predict_var(X_star)
        if include_noise:
            var = var + jnp.asarray(self.noise_var, dtype=var.dtype)
        return mean, var

    def sample(
        self,
        key: Array,
        X_star: Float[Array, "M D"],
        n_samples: int = 1,
        *,
        joint: bool | None = None,
    ) -> Float[Array, "S M"]:
        """Posterior draws of ``f`` at the test points.

        Args:
            key: PRNG key.
            X_star: Test inputs, shape ``(M, D)``.
            n_samples: The number of draws ``S``.
            joint: ``True`` draws from the joint posterior of `predict_joint`,
                so a sum or an average over the points of one draw is a draw of
                that sum. It holds an ``(M, M)`` matrix; for a large map see
                `pyrox_gp.PathwiseSampler`. ``False`` draws every point on its
                own from ``N(mean, diag(var))``, which is enough for the spread
                at single points and gives sums an error that is too small.
                Without it the draws are independent, with a
                ``DeprecationWarning``: the default becomes ``True`` in the
                next minor release.

        Returns:
            The draws, shape ``(S, M)``.
        """
        if resolve_joint(joint, "ConditionedGP.sample"):
            return draw_joint(key, self.predict_joint(X_star), n_samples)
        with composite_call_context(self.prior.kernel):
            mean = self.predict_mean(X_star)
            var = self.predict_var(X_star)
        std = jnp.sqrt(jnp.clip(var, min=0.0))
        eps = jax.random.normal(key, (n_samples, X_star.shape[0]), dtype=mean.dtype)
        # Scale per-point std across the S sample rows: (M,) ⊙ (S, M) → (S, M).
        return einx.multiply("m, s m -> s m", std, eps) + mean

    def predict_joint(self, X_star: Float[Array, "M D"]) -> MultivariateNormal:
        r"""The joint posterior of ``f`` over the test points.

        $$
        \Sigma_{* \mid y} = K_{**} - K_{*X}\, \Sigma_y^{-1} K_{X*}
        $$

        with the prior's ``jitter`` on the diagonal, so that it can be
        factorised. It holds $M^2$ numbers, 800 MB for 10,000 points in
        float64: use `predict_linear` for a few sums and
        `pyrox_gp.PathwiseSampler` for draws over a map.

        Args:
            X_star: Test inputs, shape ``(M, D)``.

        Returns:
            A `pyrox_gauss.MultivariateNormal` over ``M`` values, with the mean of
            `predict_mean` and, less the jitter, the variances of `predict_var`.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import GPPrior, RBF
            >>> X = jnp.linspace(0.0, 1.0, 8)[:, None]
            >>> posterior = GPPrior(RBF(), X).condition(X[:, 0], jnp.asarray(0.05))
            >>> posterior.predict_joint(jnp.array([[0.2], [0.9]])).event_shape
            (2,)
        """
        with composite_call_context(self.prior.kernel):
            K_cross = self._cross(self.prior.kernel, X_star)
            K_star = self.prior.kernel(X_star, X_star)
        covariance = predict_covariance(
            self.cache, K_cross, K_star, solver=self.prior._resolved_solver()
        )
        jitter = resolve_jitter(self.prior.jitter, jnp.diagonal(K_star))
        covariance = covariance.at[jnp.diag_indices_from(covariance)].add(jitter)
        mean = self.prior.mean(X_star) + predict_mean(self.cache, K_cross)
        return posterior_normal(mean, covariance, jnp.diagonal(K_star))

    def predict_linear(
        self, X_star: Float[Array, "M D"], weights: Float[Array, "J M"]
    ) -> MultivariateNormal:
        r"""The joint posterior of $J$ weighted sums over the test points.

        With $A$ the weights, $A f_*$ has the mean $A \mu_*$ and the covariance
        $A\, \Sigma_{* \mid y} A^\top$, that of `predict_joint` without forming
        it: one solve per sum, and kernel matrices evaluated in blocks. In float32
        a variance is right to about $10^{-7}$ of the prior variance of the sum; an
        average over many good readings can be better known than that, and then
        needs float64.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            weights: One row per sum, shape ``(J, M)``. For the average over a
                basin, a row of cell areas divided by their total.

        Returns:
            A `pyrox_gauss.MultivariateNormal` over the ``J`` sums.

        Examples:
            The average over a stretch without readings:

            >>> import jax.numpy as jnp
            >>> from pyrox_gp import GPPrior, RBF
            >>> X = jnp.array([[0.0], [1.0], [4.0], [5.0]])
            >>> posterior = GPPrior(RBF(), X).condition(X[:, 0], jnp.asarray(0.05))
            >>> gap = jnp.linspace(1.0, 4.0, 30)[:, None]
            >>> average = posterior.predict_linear(gap, jnp.full((1, 30), 1 / 30))
            >>> average.mean.shape, average.variance.shape
            ((1,), (1,))
        """
        size = self.prior.block_size
        with composite_call_context(self.prior.kernel):
            kernel = self.prior.kernel
            # A K_*X M, (J, N)
            cross = keep_observed(
                weighted_cross(kernel, weights, X_star, self.prior.X, block_size=size),
                self.mask,
            )
            # A K_**, (J, M)
            half = weighted_cross(kernel, weights, X_star, X_star, block_size=size)
            jitter = resolve_jitter(self.prior.jitter, kernel.diag(X_star))
        # A (K_** + jitter I) Aᵀ, (J, J)
        prior_covariance = einx.dot("i m, j m -> i j", half + jitter * weights, weights)
        covariance = predict_covariance(
            self.cache, cross, prior_covariance, solver=self.prior._resolved_solver()
        )
        mean = weights @ self.prior.mean(X_star) + predict_mean(self.cache, cross)
        return posterior_normal(mean, covariance, jnp.diagonal(prior_covariance))

    def predict_component(
        self, X_star: Float[Array, "M D"], component: int | Sequence[int]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        r"""Posterior of one part of a sum of kernels, or of a few parts together.

        For $f = \sum_c f_c$ with independent priors $f_c \sim \mathcal{GP}(0, k_c)$,

        $$
        \mathbb{E}[f_{c,*} \mid y] = K^{(c)}_{*X}\, \alpha, \qquad
        \mathbb{V}[f_{c,*} \mid y] = \mathrm{diag}\big(K^{(c)}_{**}
            - K^{(c)}_{*X} \Sigma_y^{-1} K^{(c)}_{X*}\big) .
        $$

        The means of all the parts and the prior's mean function, which belongs
        to no part, add up to `predict_mean`. The variances don't add up to
        `predict_var`: the parts are dependent once the data are seen, see
        `predict_components`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            component: The position of the term in the sum, 0 for ``trend`` in
                ``trend + season``. Several positions give the posterior of
                the sum of those terms.

        Returns:
            The mean and the variance, each of shape ``(M,)``.

        Raises:
            ValueError: If the prior's kernel is not a sum at its top level.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import GPPrior, Periodic, RBF
            >>> t = jnp.linspace(0.0, 4.0, 40)[:, None]
            >>> kernel = RBF(init_lengthscale=3.0) + Periodic(init_period=1.0)
            >>> y = t[:, 0] + jnp.sin(2 * jnp.pi * t[:, 0])
            >>> posterior = GPPrior(kernel, t).condition(y, jnp.asarray(0.01))
            >>> trend, trend_var = posterior.predict_component(t, 0)
        """
        with composite_call_context(self.prior.kernel):
            terms = sum_terms(self.prior.kernel, "predict_component")
            positions = term_positions(len(terms), component)
            part = kl.Sum(*(terms[c] for c in positions))
            K_cross = self._cross(part, X_star)
            K_diag = part.diag(X_star)
        solver = self.prior._resolved_solver()
        variance = predict_variance(self.cache, K_cross, K_diag, solver=solver)
        return predict_mean(self.cache, K_cross), variance

    def predict_components(
        self, X_star: Float[Array, "M D"], *, cov: bool = False
    ) -> tuple[Float[Array, "C M"], Float[Array, "C M"] | Float[Array, "C C M"]]:
        r"""Posterior of every part of a sum of kernels.

        $$
        \mathrm{Cov}[f_{c,*}, f_{c',*} \mid y] = \delta_{cc'} K^{(c)}_{**}
            - K^{(c)}_{*X} \Sigma_y^{-1} K^{(c')}_{X*}
        $$

        The covariance between two parts is usually negative: what the trend
        takes, the season doesn't get. Two parts with similar length scales
        can't be told apart, and then each has a large variance while their sum
        has a small one.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            cov: ``True`` gives the covariance between the parts at each test
                point, which sums to `predict_var` over both axes of parts.

        Returns:
            The means, shape ``(C, M)``, and the variances, shape ``(C, M)``, or
            with ``cov=True`` the covariances, shape ``(C, C, M)``.

        Raises:
            ValueError: If the prior's kernel is not a sum at its top level.
        """
        with composite_call_context(self.prior.kernel):
            terms = sum_terms(self.prior.kernel, "predict_components")
            K_cross = jnp.stack([self._cross(term, X_star) for term in terms])
            K_diag = jnp.stack([term.diag(X_star) for term in terms])
        rows = einx.id("c m n -> (c m) n", K_cross)
        num_terms = len(terms)
        solver = self.prior._resolved_solver()
        mean = einx.id("(c m) -> c m", predict_mean(self.cache, rows), c=num_terms)
        if not cov:
            variance = predict_variance(
                self.cache, rows, K_diag.reshape(-1), solver=solver
            )
            return mean, einx.id("(c m) -> c m", variance, c=num_terms)
        P, Q = _whitened_cross(self.cache, rows, rows, solver=solver)
        P = einx.id("n (c m) -> n c m", P, c=num_terms)
        Q = einx.id("n (c m) -> n c m", Q, c=num_terms)
        # K^(c)_*X Σ_y⁻¹ K^(c')_X* at each test point, (C, C, M)
        explained = einx.dot("n c m, n d m -> c d m", P, Q)
        prior_covariance = jax.vmap(jnp.diag, in_axes=1, out_axes=2)(K_diag)
        return mean, prior_covariance - 0.5 * (
            explained + einx.id("c d m -> d c m", explained)
        )

    def condition_on(
        self,
        X_new: Float[Array, "J D"],
        y_new: Float[Array, " J"],
        noise_var: Float[Array, ""] | Float[Array, " J"],
    ) -> ConditionedGP:
        r"""The posterior given these readings as well, without factorising again.

        With $L$ the Cholesky factor of $\Sigma_y$, the new factor is

        $$
        \begin{bmatrix} L & 0 \\ V^\top & L_J \end{bmatrix}, \qquad
        V = L^{-1} K_{XJ}, \qquad
        L_J L_J^\top = K_{JJ} + \Sigma_{\varepsilon,J} - V^\top V ,
        $$

        exact, at a cost of $O(N^2 J)$ and not $O((N + J)^3)$. The variances
        don't depend on ``y_new``, so a design can be chosen before anything is
        measured: add a candidate with any value and look at `predict_var`.

        Without a ``capacity`` in `GPPrior.condition` the arrays grow, and
        ``jit`` compiles again for every new size. With it they keep their size,
        which is what a loop in ``lax.scan`` needs.

        The hyperparameters stay those of the first fit, and so does the default
        ``jitter``, which follows the kernel's variance at its readings. So fit
        again once the new readings are many. For readings that arrive in the order of
        time see the Markov models of pyrox-ssm.

        Args:
            X_new: The new inputs, shape ``(J, D)``.
            y_new: The new readings, shape ``(J,)``.
            noise_var: Their noise variance, one scalar or one per reading.

        Returns:
            A `ConditionedGP` on all the readings, whose ``noise_var`` holds one
            value per reading. Its ``prior.X`` holds the new inputs too.

        Raises:
            ValueError: If the posterior has no Cholesky factor (a matrix-free
                prior or an iterative solver).
            RuntimeError: If the readings don't fit into the ``capacity``; also
                under ``jit``.

        Examples:
            Which of two places would leave the smaller variance at 0.5?

            >>> import jax
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import GPPrior, RBF
            >>> X = jnp.array([[0.0], [1.0]])
            >>> posterior = GPPrior(RBF(init_lengthscale=0.3), X).condition(
            ...     jnp.zeros(2), jnp.asarray(0.01), capacity=3
            ... )
            >>> def variance_with(place):
            ...     trial = posterior.condition_on(
            ...         place[None], jnp.zeros(1), jnp.asarray(0.01)
            ...     )
            ...     return trial.predict_var(jnp.array([[0.5]]))[0]
            >>> variances = jax.vmap(variance_with)(jnp.array([[0.45], [0.9]]))
            >>> int(jnp.argmin(variances))
            0
        """
        if self.cache.factor is None:
            raise ValueError(
                "condition_on extends a Cholesky factor, and this posterior has none "
                "(a matrix-free prior or an iterative solver); condition the prior "
                "on all the readings instead."
            )
        X, dtype = self.prior.X, self.prior.X.dtype
        num_new = X_new.shape[0]
        X_new = X_new.astype(dtype)
        with composite_call_context(self.prior.kernel):
            # the hyperparameters that built the factor
            fitted = self.frozen_kernel
            kernel = self.prior.kernel if fitted is None else fitted
            K_cross = self._cross(kernel, X_new).astype(dtype)
            K_new = kernel(X_new, X_new).astype(dtype)
            # the jitter of the rows that are there, also for the new ones
            jitter = observed_jitter(self.prior.jitter, kernel.diag(X), self.mask)
        noise_new = jnp.broadcast_to(jnp.asarray(noise_var, dtype), (num_new,))
        K_new = K_new.at[jnp.diag_indices_from(K_new)].add(jitter + noise_new)
        noise = jnp.broadcast_to(jnp.asarray(self.noise_var, dtype), (X.shape[0],))
        y_new = jnp.asarray(y_new, dtype)
        if y_new.shape != (num_new,):
            raise ValueError(
                f"y_new must hold one reading for each of the {num_new} rows of "
                f"X_new, got the shape {y_new.shape}."
            )
        if self.count is not None:
            return self._fill_rows(X_new, y_new, noise, noise_new, K_cross, K_new)
        cache = extend_prediction_cache(
            self.cache, K_cross, K_new, y_new - self.prior.mean(X_new)
        )
        mask = self.mask
        if mask is not None:
            mask = jnp.concatenate([mask, jnp.ones(num_new, bool)])
        return ConditionedGP(
            prior=dataclasses.replace(
                self.prior, X=jnp.concatenate([X, X_new]), jitter=jitter
            ),
            y=jnp.concatenate([self.y, y_new]),
            noise_var=jnp.concatenate([noise, noise_new]),
            cache=cache,
            operator=cast(lx.AbstractLinearOperator, cache.operator),
            resolved_hyperparams=self.resolved_hyperparams,
            frozen_kernel=self.frozen_kernel,
            mask=mask,
        )

    def _fill_rows(
        self,
        X_new: Float[Array, "J D"],
        y_new: Float[Array, " J"],
        noise: Float[Array, " N"],
        noise_new: Float[Array, " J"],
        K_cross: Float[Array, "J N"],
        K_new: Float[Array, "J J"],
    ) -> ConditionedGP:
        """Put the readings into the next free rows of a posterior with a capacity."""
        count = cast(Array, self.count)
        factor = cast(lx.MatrixLinearOperator, self.cache.factor)
        state = PaddedCholesky(factor.matrix, count, jnp.zeros((), bool))
        state = state.append(K_cross, K_new)
        capacity = factor.matrix.shape[0]
        grown = eqx.error_if(
            state.factor,
            state.overflowed,
            f"condition_on: no room for the new readings in the capacity {capacity}.",
        )

        def fill(old: Array, new: Array) -> Array:
            start = (count, *(jnp.zeros_like(count),) * (old.ndim - 1))
            return jax.lax.dynamic_update_slice(old, new.astype(old.dtype), start)

        X = fill(self.prior.X, X_new)
        y, noise = fill(self.y, y_new), fill(noise, noise_new)
        mask = fill(cast(Array, self.mask), jnp.ones(y_new.shape, bool))
        # Σ_y with the new rows, then their mirror image
        rows = jax.lax.dynamic_update_slice(
            K_cross, K_new, (jnp.zeros_like(count), count)
        )
        matrix = fill(cast(lx.MatrixLinearOperator, self.operator).matrix, rows)
        matrix = jax.lax.dynamic_update_slice(
            matrix, einx.id("j n -> n j", rows), (jnp.zeros_like(count), count)
        )
        operator = eqx.tree_at(lambda op: op.matrix, self.operator, matrix)
        prior = dataclasses.replace(self.prior, X=X)
        residual = keep_observed(y - prior.mean(X), mask)
        padded = PaddedCholesky(grown, state.count, state.overflowed)
        cache = PredictionCache(
            alpha=padded.solve(residual),
            operator=operator,
            factor=eqx.tree_at(lambda op: op.matrix, factor, grown),
        )
        return ConditionedGP(
            prior=prior,
            y=y,
            noise_var=noise,
            cache=cache,
            operator=operator,
            resolved_hyperparams=self.resolved_hyperparams,
            frozen_kernel=self.frozen_kernel,
            mask=mask,
            count=state.count,
        )

    def loo(
        self,
        blocks: Int[Array, " N"] | None = None,
        *,
        num_blocks: int | None = None,
        max_block_size: int | None = None,
    ) -> BlockLOOResult:
        r"""Predict every training reading, or block of readings, from the others.

        For a block $b$, with $\alpha = \Sigma_y^{-1} (y - \mu_X)$,

        $$
        \mu_{b \mid -b} = y_b - \big([\Sigma_y^{-1}]_{bb}\big)^{-1} \alpha_b,
        \qquad
        \Sigma_{b \mid -b} = \big([\Sigma_y^{-1}]_{bb}\big)^{-1} ,
        $$

        exactly what a second GP without the block would predict, at the
        hyperparameters of this one. Leave out what will be missing in use:
        pixels of one satellite pass are a few kilometres apart and give each
        other away, so for a map between the passes leave out whole passes.

        Args:
            blocks: The block of each reading, integers from 0. ``None`` leaves
                out one reading at a time.
            num_blocks: The number of blocks. Read from ``blocks`` when ``None``,
                which needs concrete values: give it under ``jit``.
            max_block_size: The size of the largest block, likewise.

        Returns:
            A `gaussx_infer.BlockLOOResult`: the means and variances of the
            readings, noise included, shape ``(N,)``, and the joint log-density
            of each block, shape ``(B,)``. A masked reading has the mean and
            variance NaN and no part in the scores.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import GPPrior, RBF
            >>> X = jnp.linspace(0.0, 1.0, 9)[:, None]
            >>> y = jnp.sin(6 * X[:, 0])
            >>> posterior = GPPrior(RBF(init_lengthscale=0.3), X).condition(
            ...     y, jnp.asarray(0.01)
            ... )
            >>> held_out = posterior.loo(jnp.array([0, 0, 0, 1, 1, 1, 2, 2, 2]))
            >>> errors = (y - held_out.means) / jnp.sqrt(held_out.variances)
            >>> held_out.log_likelihoods.shape
            (3,)
        """
        return _leave_blocks_out(
            self.prior,
            self.operator,
            self.y,
            self.mask,
            blocks,
            num_blocks,
            max_block_size,
        )

    def predict_gradient(
        self,
        X_star: Float[Array, "M D"],
        *,
        cov: Literal["marginal", "full", "none"] = "marginal",
    ) -> GradientPosterior:
        r"""Gaussian posterior over the gradient $\nabla f(x_*)$ at ``X_*``.

        Differentiation is linear, so $\nabla f$ is jointly Gaussian with
        $y$ and conditioning commutes with it (Solak et al. 2003; Rasmussen
        & Williams 2006, §9.4). With $\hat K = K(X, X) + (\text{jitter} +
        \sigma^2) I$, $\alpha = \hat K^{-1}(y - m(X))$ (the cached
        training solve) and the cross-covariance
        $G(x_*) = \partial_1 K(x_*, X) \in \mathbb{R}^{D \times N}$,
        $G_{dn} = \partial k(x_*, x_n) / \partial x_{*,d}$:

        $$
        \mathbb{E}[\nabla f(x_*) \mid y] = \nabla m(x_*) + G(x_*)\,\alpha ,
        $$

        which equals $\nabla_{x_*} \mu_*(x_*)$ exactly (Johnson et al.
        2020, §3, with a mean function), and

        $$
        \operatorname{Cov}[\partial_i f(x_a), \partial_j f(x_b) \mid y]
        = \partial_{1,i} \partial_{2,j} k(x_a, x_b)
          - \partial_{1,i} K(x_a, X)\,\hat K^{-1}\,
            \partial_{1,j} K(x_b, X)^\top .
        $$

        With the cached factor $\hat K = L L^\top$ the downdate is
        $V^\top V$, $V = L^{-1} G^\top$ (triangular solves only); without
        one (``matrix_free=True`` / iterative solvers) it is
        $G\,\hat K^{-1} G^\top$ through the prior's ``solver``. The
        covariance is symmetrised but not clipped, like `predict_var`.

        ```text
        k  = freeze(kernel)                          # same draw as the call
        G  = [Derivative(k, dx=d)(X*, X) for d]      # (D*M, N), rows (d m)
        mean = rearrange(G @ alpha, "(d m) -> m d") + grad m(X*)
        P, Q = whitened_cross(cache, G, G)           # G K^-1 G^T = P^T Q
        marginal: H_m = d1 d2 k(x_m, x_m)            # (M, D, D)
                  cov = H_m - P_m^T Q_m
        full:     H = DerivativeIndexed(k)(Xt, Xt)   # (D*M, D*M)
                  cov = rearrange(H - P^T Q, "(i a) (j b) -> a i b j")
        ```

        The hyperparameters are read once, under one kernel context, so a
        kernel with priors registers each site once per call (here
        ``RBF.variance`` / ``RBF.lengthscale`` for `pyrox_gp.RBF`); the
        cached $\alpha$ comes from the draw taken in `GPPrior.condition`.

        A posterior conditioned on values and partials
        (`pyrox_gp.DerivativeIndexed`) takes plain locations ``X_star`` here
        too, without the index column.

        References: Johnson, Laparra, Pérez-Suay, Mahecha & Camps-Valls
        (2020), PLOS ONE 15(10): e0235885, doi:10.1371/journal.pone.0235885;
        Solak et al. (2003), NeurIPS 15; Rasmussen & Williams (2006), §9.4.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            cov: ``"marginal"`` (default) for the per-point ``(M, D, D)``
                blocks, ``"full"`` for the joint ``(M, D, M, D)`` and
                ``"none"`` for the mean only (skips the ``N x DM`` solve).

        Returns:
            A `GradientPosterior` ``(mean, cov)`` in point-major layout.

        Raises:
            ValueError: For an unknown ``cov``, or a kernel whose GP is not
                mean-square differentiable (``Matern(nu=0.5)``, ``White``;
                kernellib's check).
            TypeError: For a Gram-only kernellib kernel.
            NotImplementedError: For a `pyrox_gp` kernel without a
                kernellib counterpart (no ``frozen()``).

        Examples:
            Sensitivity map with error bars (Johnson et al. 2020):

            ```python
            import jax.numpy as jnp
            import pyrox_gp as px

            # X: (N, 2), y: (N,)
            cond = px.GPPrior(px.RBF(init_lengthscale=0.5), X).condition(
                y, jnp.array(0.01)
            )
            post = cond.predict_gradient(X_star)  # X_star: (M, 2)
            post.mean  # (M, 2)   E[grad f]
            post.cov  # (M, 2, 2) Cov[grad f] per point
            sensitivity = jnp.sqrt(jnp.sum(post.mean**2, axis=-1))  # (M,)
            joint = cond.predict_gradient(X_star, cov="full").cov  # (M, 2, M, 2)
            ```
        """
        if cov not in ("marginal", "full", "none"):
            raise ValueError(f"cov must be 'marginal', 'full' or 'none', got {cov!r}.")
        D = X_star.shape[-1]
        with composite_call_context(self.prior.kernel):
            k = _derivative_kernel(self.prior.kernel)
            if isinstance(k, kl.DerivativeIndexed):
                # The training rows are values and partials [x, i], so the
                # partials at X_star are rows of the same kernel, and the
                # prior mean on those rows is already the gradient of m.
                rows = kl.derivative_inputs(X_star, values=False)
                G = self._cross(k, rows)
                prior_mean = einx.id("(d m) -> m d", self.prior.mean(rows), d=D)
                k = k.kernel
            elif _holds_derivative_rows(k):
                raise NotImplementedError(
                    "predict_gradient needs DerivativeIndexed to be the outermost "
                    "kernel: write DerivativeIndexed(0.5 * k1 + k2), not "
                    "0.5 * DerivativeIndexed(k1) + DerivativeIndexed(k2)."
                )
            else:
                G = keep_observed(_cross_gradient(k, X_star, self.prior.X), self.mask)
                prior_mean = _mean_fn_gradient(self.prior.mean_fn, X_star)
        mean = prior_mean + einx.id(
            "(d m) -> m d", einx.dot("k n, n -> k", G, self.cache.alpha), d=D
        )
        if cov == "none":
            return GradientPosterior(mean, None)
        P, Q = _whitened_cross(self.cache, G, G, solver=self.prior._resolved_solver())
        if cov == "marginal":
            H = jax.vmap(lambda x: jax.jacfwd(jax.grad(k.pairwise, 0), 1)(x, x))(X_star)
            Pm = einx.id("n (d m) -> m n d", P, d=D)
            Qm = einx.id("n (d m) -> m n d", Q, d=D)
            S = H - einx.dot("m n i, m n j -> m i j", Pm, Qm)
            return GradientPosterior(mean, 0.5 * (S + einx.id("m i j -> m j i", S)))
        Xt = kl.derivative_inputs(X_star, values=False)
        S = kl.DerivativeIndexed(k)(Xt, Xt) - einx.dot("n k, n l -> k l", P, Q)
        S = 0.5 * (S + einx.id("k l -> l k", S))
        return GradientPosterior(mean, einx.id("(i a) (j b) -> a i b j", S, i=D, j=D))

    def predict_var_gradient(self, X_star: Float[Array, "M D"]) -> Float[Array, "M D"]:
        r"""Gradient of the predictive variance, $\nabla_x \sigma^2_*(x)$.

        The acquisition gradient for variance-reduction / uncertainty-sampling
        active learning. From
        $\sigma^2_*(x) = k(x, x) - k(x, X)\,\hat K^{-1} k(X, x)$,

        $$
        \nabla_x \sigma^2_*(x) = \big[\partial_1 k + \partial_2 k\big](x, x)
            - 2\,G(x)\,\hat K^{-1} k(X, x),
        $$

        with $G(x) = \partial_1 K(x, X)$ as in `predict_gradient`. The first
        term vanishes for a stationary kernel. With the cached factor the
        second term is $-2\,(L^{-1} G^\top)^\top (L^{-1} k(X, x))$; it
        equals ``jax.grad`` of `predict_var` but reuses the training solve.
        The latent variance is differentiated (no observation noise), as in
        `predict_var`.

        ```text
        k = freeze(kernel)
        G = d1 K(X*, X)                     # (D*M, N)
        P, Q = whitened_cross(cache, G, K(X*, X))
        grad var[m] = grad_x k(x, x)|x_m - 2 P_m^T Q[:, m]
        ```

        Args:
            X_star: Test inputs, shape ``(M, D)``.

        Returns:
            $\nabla_x \sigma^2_*$ at each test point, shape ``(M, D)``.

        Raises:
            ValueError: For a kernel whose GP is not mean-square
                differentiable (see `predict_gradient`).
            NotImplementedError: For a `pyrox_gp` kernel without
                ``frozen()``, or a `pyrox_gp.DerivativeIndexed` one.

        Examples:
            ```python
            # One gradient-ascent step on the predictive variance
            # (uncertainty sampling), X_cand: (M, D)
            X_next = X_cand + 0.1 * cond.predict_var_gradient(X_cand)
            ```
        """
        D = X_star.shape[-1]
        with composite_call_context(self.prior.kernel):
            k = _derivative_kernel(self.prior.kernel)
            _reject_derivative_rows(k, "predict_var_gradient")
            G = keep_observed(_cross_gradient(k, X_star, self.prior.X), self.mask)
            K_cross = self._cross(k, X_star)
        prior_term = jax.vmap(jax.grad(lambda x: k.pairwise(x, x)))(X_star)
        P, Q = _whitened_cross(
            self.cache, G, K_cross, solver=self.prior._resolved_solver()
        )
        Pm = einx.id("n (d m) -> m n d", P, d=D)
        return prior_term - 2.0 * einx.dot("m n d, n m -> m d", Pm, Q)

    def predict_mean_hessian(
        self, X_star: Float[Array, "M D"]
    ) -> Float[Array, "M D D"]:
        r"""Hessian of the predictive mean, $\nabla \nabla^\top \mu_*(x)$.

        $$
        \nabla \nabla^\top \mu_*(x) = \nabla^2 m(x)
            + \sum_n \alpha_n\, \nabla_x^2 k(x, x_n),
        $$

        by forward-over-reverse autodiff (``jax.hessian``) of
        $x \mapsto m(x) + k(x, X)\,\alpha$ with the frozen kernel and the
        cached $\alpha$, $O(N D^2)$ per point. It needs $k \in C^2$ in its
        first argument: fine for `pyrox_gp.RBF`,
        `pyrox_gp.RationalQuadratic` and ``Matern(nu=2.5)``; with
        ``Matern(nu=1.5)`` it is only defined away from the training
        inputs (the Hessian jumps at $x = x_n$).

        Args:
            X_star: Test inputs, shape ``(M, D)``.

        Returns:
            The symmetric ``(M, D, D)`` Hessians.

        Raises:
            ValueError: For a kernel whose GP is not mean-square
                differentiable (see `predict_gradient`).
            NotImplementedError: For a `pyrox_gp` kernel without
                ``frozen()``, or a `pyrox_gp.DerivativeIndexed` one.

        Examples:
            ```python
            hess = cond.predict_mean_hessian(X_star)  # (M, D, D)
            curvature = jnp.trace(hess, axis1=-2, axis2=-1)  # Laplacian of mu
            ```
        """
        with composite_call_context(self.prior.kernel):
            k = _derivative_kernel(self.prior.kernel)
        _reject_derivative_rows(k, "predict_mean_hessian")
        kl.DerivativeIndexed(k)  # kernellib's mean-square differentiability check
        X, alpha, mean_fn = self.prior.X, self.cache.alpha, self.prior.mean_fn

        def mu(x: Float[Array, " D"]) -> Float[Array, ""]:
            value = einx.dot("n, n ->", k(x[None], X)[0], alpha)
            if mean_fn is not None:
                value = value + mean_fn(x[None])[0]
            return value

        return jax.vmap(jax.hessian(mu))(X_star)


def gp_factor(
    name: str,
    prior: Any,
    y: Any,
    *args: Any,
    mask: Bool[Array, ...] | None = None,
    **kwargs: Any,
) -> None:
    r"""Add the exact evidence of any GP prior to a NumPyro model.

    Registers ``numpyro.factor(name, prior.log_marginal(y, *args, mask=mask,
    **kwargs))``, with the latent function integrated out. For a `GPPrior` that is

    $$
    \log p(y \mid X, \theta) = \log \mathcal{N}\bigl(y;\, \mu(X),\,
        K_{XX} + (\text{jitter} + \sigma^2) I\bigr).
    $$

    Swap the prior and the rest of the model stays as it is: a dense `GPPrior`, a
    `KroneckerGPPrior` for a grid, a `VecchiaGPPrior` for readings with a few
    neighbours each, a `MultiOutputGPPrior`, `OILMMGPPrior` or
    `OrthogonalMixingGPPrior` for several fields, or a `WarpedGPPrior` over any of
    them. The arguments are those of the prior's ``log_marginal``.

    Args:
        name: The factor site name.
        prior: Any prior with a ``log_marginal``.
        y: The readings: shape ``(N,)``, or ``(N, P)`` for a prior of $P$ outputs.
        *args: What ``log_marginal`` takes after them, mostly the noise variance: one,
            or one per reading or output.
        mask: ``True`` where a reading exists, for a prior that takes a mask.
        **kwargs: Likewise.

    Raises:
        TypeError: If the prior has no ``log_marginal``, like the sparse priors, whose
            bound is `svgp_factor`.
        ValueError: If there is a ``mask`` and the prior takes none.

    Examples:
        One model for the sea level at a gauge, and for two gauges at once:

        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> import pyrox_gp as px
        >>> X = jnp.linspace(0.0, 1.0, 6)[:, None]
        >>> def model(prior, y):
        ...     noise = numpyro.sample("noise_var", dist.LogNormal(-3.0, 1.0))
        ...     px.gp_factor("y", prior, y, noise)
        >>> gauge = px.GPPrior(px.RBF(), X)
        >>> kernel = px.ICMKernel(px.RBF(), mixing=jnp.ones((2, 1)))
        >>> both = px.MultiOutputGPPrior(kernel, X)
        >>> run = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace
        >>> "y" in run(gauge, jnp.sin(X[:, 0])), "y" in run(both, jnp.zeros((6, 2)))
        (True, True)
    """
    _log_marginal_factor("gp_factor", name, prior, y, *args, mask=mask, **kwargs)


def gp_loo_factor(
    name: str,
    prior: GPPrior,
    y: Float[Array, " N"],
    noise_var: Float[Array, ""] | Float[Array, " N"],
    *,
    blocks: Int[Array, " N"] | None = None,
    num_blocks: int | None = None,
    max_block_size: int | None = None,
    mask: Bool[Array, " N"] | None = None,
) -> None:
    r"""Register the leave-one-out score of the readings with NumPyro.

    Adds $\sum_b \log p(y_b \mid y_{-b}, X, \theta)$, the sum of the scores of
    `ConditionedGP.loo`, as ``numpyro.factor(name, ...)``. As an objective for the
    hyperparameters it holds up better than `gp_factor` when the kernel is wrong,
    and is noisier when it is right (Rasmussen & Williams, section 5.4.2). It is
    no likelihood, so use it for a point estimate and not for NUTS.

    Args:
        name: The factor site name.
        prior: The `GPPrior`.
        y: Observations at the training inputs, shape ``(N,)``.
        noise_var: Observation noise variance, one scalar or one per reading.
        blocks: The block of each reading, or ``None`` for single readings; see
            `ConditionedGP.loo`, also for the two sizes.
        num_blocks: The number of blocks, needed for traced ``blocks``.
        max_block_size: The size of the largest block, likewise.
        mask: ``True`` where a reading exists.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> from pyrox_gp import RBF, GPPrior, gp_loo_factor
        >>> X = jnp.linspace(0.0, 1.0, 9)[:, None]
        >>> def model():
        ...     prior = GPPrior(RBF(init_lengthscale=0.3), X)
        ...     track = jnp.arange(9) // 3
        ...     gp_loo_factor("y", prior, X[:, 0], jnp.asarray(0.01), blocks=track)
        >>> "y" in numpyro.handlers.trace(model).get_trace()
        True
    """
    mask = check_mask(mask, (prior.X.shape[0],))
    with composite_call_context(prior.kernel):
        operator = prior._noisy_operator(noise_var, mask)
    result = _leave_blocks_out(
        prior,
        operator,
        y,
        mask,
        blocks,
        num_blocks,
        max_block_size,
    )
    numpyro.factor(name, jnp.sum(result.log_likelihoods))


def gp_sample(
    name: str,
    prior: GPPrior,
    *,
    whitened: bool = False,
    guide: object | None = None,
    method: Literal["cholesky", "krylov"] = "cholesky",
    lanczos_order: int = 100,
) -> Float[Array, " N"]:
    r"""Sample a latent function ``f`` at the prior's training inputs.

    Three mutually exclusive modes:

    * ``whitened=False``, ``guide=None`` (default) — register a single
      ``numpyro.sample(name, MVN(mu, K + jitter I))`` site. The latent
      function is sampled directly from the prior.
    * ``whitened=True``, ``guide=None`` — register a unit-normal latent
      site ``f"{name}_u"`` with shape ``(N,)`` and return the
      deterministic value ``f = mu(X) + L u`` where ``L`` is the
      Cholesky factor of ``K + jitter I``. This reparameterization is the
      standard fix for mean-field SVI on GP-correlated latents
      (Murray & Adams, 2010): a NumPyro auto-guide such as
      `numpyro.infer.autoguide.AutoNormal` then approximates the
      well-conditioned isotropic posterior over ``u`` instead of the
      ill-conditioned correlated posterior over ``f``.
    * ``guide`` provided — delegate to ``guide.register(name, prior)``.
      Concrete variational guides (Wave 3) own their own
      parameterization, so combining ``whitened=True`` with ``guide`` is
      rejected.

    Use this inside a NumPyro model for non-conjugate likelihoods, where
    the latent function cannot be marginalized analytically.

    The Cholesky factor of the whitened mode needs the dense kernel
    matrix, so ``whitened=True`` raises on a matrix-free prior unless
    ``method="krylov"``, which uses the symmetric root
    ``f = mu(X) + (K + jitter I)^{1/2} u`` applied by Lanczos
    (``lanczos_order`` steps, see `GPPrior.sample`). The prior over ``f``
    is the same, but the posterior over ``u`` is rotated relative to the
    Cholesky form, and a mean-field guide is not invariant under that
    rotation, so a fitted variational posterior differs between the two
    methods. ``method`` applies to ``whitened=True`` only.
    """
    _check_draw_method(method)
    if method != "cholesky" and not whitened:
        raise ValueError(
            'gp_sample: method="krylov" applies to whitened=True only; the '
            "unwhitened site is a MultivariateNormal on the prior's solver."
        )
    if guide is not None:
        if whitened:
            raise ValueError(
                "gp_sample: cannot combine `whitened=True` with `guide=...`. "
                "Provide one or the other; concrete guides own their own "
                "parameterization."
            )
        return guide.register(name, prior)  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]

    if whitened:
        if method == "cholesky" and prior.matrix_free:
            raise ValueError(_dense_draw_message("gp_sample(whitened=True)"))
        # the kernel's sites register before f_u, in the same order as ever
        operator = prior._prior_operator()
        if method == "krylov":
            root = sqrt(operator, lanczos_order=lanczos_order)
        else:
            root = cholesky(operator)
        n = prior.X.shape[0]
        dtype = prior.X.dtype
        u = numpyro.sample(
            f"{name}_u",
            dist.Normal(jnp.zeros(n, dtype=dtype), jnp.ones((), dtype=dtype)).to_event(
                1
            ),
        )
        if method == "krylov":
            # f = μ + K̂^½ u, the symmetric root applied by Lanczos
            f = prior.mean(prior.X) + root.mv(jnp.asarray(u))
        else:
            # f = μ + L u, L Lᵀ = K̂
            f = prior.mean(prior.X) + unwhiten(jnp.asarray(u), root)
        return numpyro.deterministic(name, f)  # ty: ignore[invalid-return-type]

    return numpyro.sample(  # ty: ignore[invalid-return-type]
        name,
        MultivariateNormal(
            prior.mean(prior.X),
            prior._prior_operator(),
            solver=prior._resolved_solver(),
        ),
    )
