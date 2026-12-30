"""Multi-output GP model entry points — exact and sparse variational.

The model surface on top of the multi-output kernels in
`pyrox_gp._multi_output`. Two workflows:

* **Exact** — `MultiOutputGPPrior` /
  `ConditionedMultiOutputGP` mirror the single-output
  `pyrox_gp.GPPrior` / `pyrox_gp.ConditionedGP` pair for
  vector-valued observations ``Y`` of shape ``(N, P)`` under a Gaussian
  likelihood with scalar or per-output noise. `mo_gp_factor` is
  the collapsed NumPyro hook. Single-Kronecker Grams (ICM, one-latent
  LMC) stay structured end-to-end — see `MultiOutputGPPrior`.
* **Sparse variational (inducing inputs)** —
  `MultiOutputSparseGPPrior` assembles the SVGP blocks
  (block-diagonal ``K_uu`` over the ``Q`` latent processes, the mixed
  cross-covariance ``K_fu``, and the marginal prior diagonal) in the
  exact shapes the existing single-output guides
  (`pyrox_gp.FullRankGuide`, `MeanFieldGuide`,
  `WhitenedGuide`, `NaturalGuide`, `DeltaGuide`)
  consume, so one guide over the stacked ``Q * M`` inducing values
  serves the whole multi-output model. `mo_svgp_elbo` /
  `mo_svgp_factor` are the ELBO entry points.
* **OILMM (projected exact)** — `OILMMGPPrior` /
  `ConditionedOILMMGP` exploit the orthogonal mixing of an
  `pyrox_gp.OILMMKernel` to condition ``Q`` independent scalar
  GPs instead of one dense multi-output solve, matching the exact
  posterior under orthonormal mixing and isotropic noise.

All flattened quantities use the ``vec`` ordering of the Kronecker
operators returned by the kernels — output-major ``(p n)``, i.e. entry
``p * N + n`` is output ``p`` at input ``n``. `MultiOutputGPPrior`
and `MultiOutputSparseGPPrior` keep that convention internal:
user-facing observations, means, and predictions all carry the natural
``(N, P)`` layout.

As with the single-output entry points, all linear algebra delegates to
``gaussx`` and every entry accepts any ``gaussx_linalg.AbstractSolverStrategy``
(default ``gaussx_linalg.DenseSolver()``).
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Iterator, Mapping
from typing import Any, cast

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpyro
from gaussx_infer import (
    AbstractIntegrator as GaussxIntegrator,
    PredictionCache,
    build_prediction_cache,
    log_marginal_likelihood,
    predict_covariance,
    predict_mean,
    predict_variance,
)
from gaussx_linalg import (
    AbstractLogdetStrategy,
    AbstractPreconditioner,
    AbstractSolverStrategy,
    BlockDiag,
    DenseSolver,
    Kronecker,
    diag,
    masked_obs_covariance,
    sum_operator,
)
from jaxtyping import Array, Bool, Float, Int
from pyrox.likelihoods import GaussianLikelihood, _at_site
from pyrox_gauss import MultivariateNormal
from pyrox_gauss._expected_log_density import _batch_scale

from pyrox_gp._inference import (
    _check_scalar_latent,
    _expected_log_likelihood,
)
from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import (
    composite_call_context,
    try_freeze_kernel,
    with_fitted_kernel,
)
from pyrox_gp._masks import check_mask, keep_observed, missing_constant, noise_shift
from pyrox_gp._models import (
    ConditionedGP,
    GPPrior,
    draw_joint,
    posterior_normal,
    resolve_joint,
)
from pyrox_gp._multi_output import (
    ICMKernel,
    LMCKernel,
    MultiOutputInducingVariables,
    OILMMKernel,
    SharedInducingPoints,
)
from pyrox_gp._orthogonal_mixing import (
    OrthogonalMixingGPPrior,
    _complement_log_prob,
)
from pyrox_gp._protocols import Guide, Kernel, Likelihood
from pyrox_gp._solvers import compose_solver_fields


MultiOutputKernel = LMCKernel | ICMKernel | OILMMKernel
"""Union of the multi-output kernels accepted by the exact model layer."""


def _latent_kernels(kernel: MultiOutputKernel) -> tuple[Kernel, ...]:
    """Return one latent kernel per latent process ``q``.

    `ICMKernel` shares a single kernel instance across its ``Q``
    latents, so the same instance is repeated — downstream
    `composite_call_context` deduplicates by identity, and the inducing
    builders accept repeated instances as intentional tying.
    """
    if isinstance(kernel, ICMKernel):
        return (kernel.kernel,) * kernel.num_latents
    return kernel.kernels


@contextlib.contextmanager
def _mo_kernel_context(kernel: MultiOutputKernel) -> Iterator[None]:
    """Scope every latent kernel of ``kernel`` under one shared context.

    The multi-output kernels open their own per-call contexts inside
    each evaluation, but a model entry point that makes *several*
    kernel calls (e.g. ``K_ff`` at condition time, then ``K_*f`` and the
    prior diagonal at predict time within one trace) must hold one outer
    context so Pattern B / C latent kernels with priors register their
    NumPyro sites once and share a single hyperparameter draw. The inner
    per-call contexts are reentrant and become no-ops.
    """
    with composite_call_context(_latent_kernels(kernel)):
        yield


def _flatten_outputs(Y: Float[Array, "N P"]) -> Float[Array, " PN"]:
    """Flatten ``(N, P)`` values to the output-major ``vec`` layout ``(p n)``."""
    return einx.id("n p -> (p n)", Y)


def _unflatten_outputs(v: Float[Array, " PN"], num_outputs: int) -> Float[Array, "N P"]:
    """Invert `_flatten_outputs` back to the ``(N, P)`` layout."""
    return einx.id("(p n) -> n p", v, p=num_outputs)


def _flatten_data(
    data: Mapping[str, Array] | None, shape: tuple[int, ...]
) -> dict[str, Array] | None:
    """Extra arrays, one value per reading, in the order of `_flatten_outputs`."""
    if data is None:
        return None
    for name, value in data.items():
        if jnp.shape(value) != shape:
            raise ValueError(
                f"data[{name!r}] needs one value per reading, the shape {shape} of Y; "
                f"got {jnp.shape(value)}."
            )
    return {name: _flatten_outputs(jnp.asarray(v)) for name, v in data.items()}


def _flatten_likelihood(likelihood: Likelihood, Y: Float[Array, "N P"]) -> Likelihood:
    """The likelihood with its per-reading parameters in `_flatten_outputs`' order.

    Raises:
        ValueError: If a parameter is neither a scalar nor shaped like ``Y``.
    """
    flat = {}
    for name in getattr(likelihood, "_site_fields", ()):
        value = jnp.asarray(getattr(likelihood, name))
        if value.ndim == 0:
            continue
        if value.shape != Y.shape:
            raise ValueError(
                f"{type(likelihood).__name__}.{name} must be a scalar or hold one "
                f"value per reading, the shape {Y.shape} of Y; got {value.shape}."
            )
        flat[name] = _flatten_outputs(value)
    return _at_site(likelihood, flat)


def _per_reading_likelihood(
    likelihood: Likelihood,
    Y: Float[Array, "N P"] | Float[Array, " N"],
    output: Int[Array, " N"] | None,
    num_outputs: int,
) -> Likelihood:
    """The likelihood with one parameter per reading, in the order of the readings.

    A Gaussian noise of shape ``(P,)`` is that of the outputs.
    """
    if isinstance(likelihood, GaussianLikelihood):
        noise = jnp.asarray(likelihood.noise_var)
        if noise.shape == (num_outputs,):
            each = jnp.broadcast_to(noise, Y.shape) if output is None else noise[output]
            likelihood = _at_site(likelihood, {"noise_var": each})
    return likelihood if output is not None else _flatten_likelihood(likelihood, Y)


def _validate_targets(Y: Float[Array, "N P"], num_outputs: int) -> None:
    if Y.ndim != 2 or Y.shape[1] != num_outputs:
        raise ValueError(
            f"Y must have shape (N, {num_outputs}) to match the kernel's "
            f"output channels; got {Y.shape}."
        )


def _flat_noise(
    noise_var: Float[Array, ""] | Float[Array, " P"],
    num_points: int,
    num_outputs: int,
) -> Float[Array, " PN"]:
    """Expand scalar or per-output noise to the flattened ``(p n)`` diagonal."""
    noise = jnp.asarray(noise_var)
    if noise.ndim == 0:
        return jnp.full(num_outputs * num_points, noise)
    if noise.shape == (num_outputs,):
        # Per-output noise repeats along the trailing input axis of the
        # output-major layout: entry p * N + n gets noise[p].
        return jnp.repeat(noise, num_points)
    raise ValueError(
        f"noise_var must be a scalar or have shape ({num_outputs},) for "
        f"per-output noise; got shape {noise.shape}."
    )


def _noise_shift_operator(
    noise_var: Float[Array, ""] | Float[Array, " P"],
    num_points: int,
    num_outputs: int,
    dtype: jnp.dtype,
) -> lx.AbstractLinearOperator:
    """Scalar or per-output noise as an operator on the ``(p n)`` layout.

    A scalar becomes ``noise * I``; a ``(P,)`` vector becomes
    ``diag(noise) ⊗ I_N``, the same diagonal `_flat_noise` builds — both
    are shapes gaussx's sum-of-Kroneckers reduction recognizes.
    """
    noise = jnp.asarray(noise_var)
    if noise.ndim == 0:
        identity = lx.IdentityLinearOperator(
            jax.ShapeDtypeStruct((num_outputs * num_points,), dtype)
        )
        return noise * identity
    if noise.shape == (num_outputs,):
        identity = lx.IdentityLinearOperator(jax.ShapeDtypeStruct((num_points,), dtype))
        return Kronecker(lx.DiagonalLinearOperator(noise), identity)
    raise ValueError(
        f"noise_var must be a scalar or have shape ({num_outputs},) for "
        f"per-output noise; got shape {noise.shape}."
    )


def _psd_operator(K: Float[Array, "N N"]) -> lx.AbstractLinearOperator:
    """Wrap a Gram matrix as a PSD ``lineax`` operator."""
    return lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)


class MultiOutputGPPrior(eqx.Module):
    """Finite-dimensional multi-output GP prior over fixed training inputs.

    The vector-valued analogue of `pyrox_gp.GPPrior`: holds a
    multi-output kernel (`pyrox_gp.LMCKernel`,
    `pyrox_gp.ICMKernel`, or `pyrox_gp.OILMMKernel`),
    training inputs ``X``, an optional mean function over the ``P``
    output channels, a solver strategy, and a diagonal jitter.

    The prior covariance is the kernel's full ``(P*N, P*N)`` Gram over
    the isotopic observation set — every output observed at every input.
    All three kernel families are accepted. When the Gram is a single
    Kronecker product ``B ⊗ K`` — any `pyrox_gp.ICMKernel`, or an
    `pyrox_gp.LMCKernel` with one latent — it is never materialized:
    the noisy covariance ``B ⊗ K + Σ`` (scalar or per-output ``Σ``)
    reaches gaussx as a two-term sum of Kronecker products, which
    ``gaussx_linalg.solve`` / ``gaussx_linalg.logdet`` diagonalize per factor.
    Conditioning
    and the marginal likelihood then cost ``O(P^3 + N^3)`` time and
    ``O(P^2 + N^2 + PN)`` memory rather than ``O(P^3 N^3)`` and
    ``O(P^2 N^2)`` — the Kronecker-exact GP of Saatçi (2011). Prediction
    adds one ``O(PN (P + N))`` solve per test output. LMC with ``Q >= 2``
    latents and `pyrox_gp.OILMMKernel` keep the dense ``(P*N, P*N)``
    path (use `OILMMGPPrior` for the projected fast path).

    **Errors that outputs share.** ``noise_var`` is independent between the
    outputs. Two numbers from one instrument share errors, though: methane and
    carbon dioxide from one spectrum have the same albedo error. A model without
    that calls the shared error signal, and finds a correlation between the
    fields that is not there. Give the error a latent of its own, a
    ``kernellib.White`` kernel in an `LMCKernel`, with one weight per output
    in the last column of ``mixing``:

    ``LMCKernel((k, kernellib.White()), mixing)``

    The covariance between the errors is then ``w w^T + diag(noise_var)``, and
    the weights ``w`` are learned like the others. Signal and error can be told
    apart only if some readings are closer to each other than a length scale.
    `ConditionedMultiOutputGP.predict` counts the shared error of a new reading
    as part of the field; subtract ``w ** 2`` from the variance for the field
    alone. If the readings of the two outputs have places of their own, there is
    no shared error, and `Index` is the kernel to take.

    Attributes:
        kernel: A multi-output kernel exposing ``full_covariance``,
            ``cross_covariance``, and ``diag``.
        X: Training inputs of shape ``(N, D)``.
        mean_fn: Callable ``X -> (N, P)`` or ``None`` for the zero mean.
        solver: Any ``gaussx_linalg.AbstractSolverStrategy``. Defaults to
            ``gaussx_linalg.DenseSolver()``.
        preconditioner: Optional ``gaussx_linalg.AbstractPreconditioner``, composed
            with ``solver`` by `gaussx_linalg.compose_solver` (see
            `pyrox_gp.GPPrior`). Keyword only.
        logdet: Optional ``gaussx_linalg.AbstractLogdetStrategy`` in place of the
            solver's own log-determinant. Keyword only.
        jitter: Diagonal regularization added to the prior covariance.
            Not a noise model — use ``noise_var`` on `condition`
            for that. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.
    """

    kernel: MultiOutputKernel
    X: Float[Array, "N D"]
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, "N P"]] | None = None
    solver: AbstractSolverStrategy | None = None
    jitter: float | None = None
    # keyword only, so positional calls keep working
    preconditioner: AbstractPreconditioner | None = eqx.field(
        default=None, kw_only=True
    )
    logdet: AbstractLogdetStrategy | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self) -> None:
        self.solver_strategy()

    @property
    def num_outputs(self) -> int:
        """Number of observed output channels ``P``."""
        return self.kernel.num_outputs

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, "N P"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros((X.shape[0], self.num_outputs), dtype=X.dtype)
        return self.mean_fn(X)

    def _flat_mean(self, X: Float[Array, "N D"]) -> Float[Array, " PN"]:
        return _flatten_outputs(self.mean(X))

    def _prior_operator(self) -> lx.AbstractLinearOperator:
        return self._train_operator(jnp.zeros(()))

    def _noisy_operator(
        self,
        noise_var: Float[Array, ""] | Float[Array, " P"],
        mask: Bool[Array, " PN"] | None = None,
    ) -> lx.AbstractLinearOperator:
        return self._train_operator(noise_var, mask)

    def _train_operator(
        self,
        noise_var: Float[Array, ""] | Float[Array, " P"],
        mask: Bool[Array, " PN"] | None = None,
    ) -> lx.AbstractLinearOperator:
        """``K_ff + (jitter + noise) I``, structured whenever gaussx can exploit it.

        A single-Kronecker Gram ``B ⊗ K`` (any `ICMKernel`, or an
        `LMCKernel` with one latent) stays lazy: with a scalar or
        ``diag(noise) ⊗ I_N`` shift it is a two-term sum of Kronecker
        products, which ``gaussx_linalg.solve`` / ``gaussx_linalg.logdet`` diagonalize
        per factor at ``O(P^3 + N^3)`` instead of ``O(P^3 N^3)``. Every
        other Gram — `LMCKernel` with ``Q >= 2`` latents (``Q + 1``
        Kronecker terms, no closed form) and `OILMMKernel` — is
        materialized, since gaussx would densify it anyway and the PSD tag
        keeps its fallback on Cholesky. So is a Gram with a ``mask``: a
        product with rows taken out is no product.
        """
        num_points = self.X.shape[0]
        K_op = self.kernel.full_covariance_operator(self.X)
        if mask is None and isinstance(K_op, Kronecker):
            shift = _noise_shift_operator(
                resolve_jitter(self.jitter, diag(K_op)) + jnp.asarray(noise_var),
                num_points,
                self.num_outputs,
                K_op.in_structure().dtype,
            )
            return sum_operator(K_op, shift, tags=lx.positive_semidefinite_tag)
        K = K_op.as_matrix()
        noise = _flat_noise(noise_var, num_points, self.num_outputs)
        K = K.at[jnp.diag_indices_from(K)].add(
            noise_shift(self.jitter, jnp.diagonal(K), noise, mask)
        )
        operator = _psd_operator(K)
        # M Σ_y M + (I − M)
        return operator if mask is None else masked_obs_covariance(operator, mask)

    def _flat_mask(self, mask: Bool[Array, "N P"] | None) -> Bool[Array, " PN"] | None:
        mask = check_mask(mask, (self.X.shape[0], self.num_outputs))
        return None if mask is None else _flatten_outputs(mask)

    def solver_strategy(self) -> AbstractSolverStrategy:
        """The ``solver``, ``preconditioner`` and ``logdet`` fields as one strategy.

        Returns:
            The `gaussx_linalg.compose_solver` composition; `gaussx_linalg.DenseSolver`
            when none of the three is set.

        Raises:
            ValueError: For a combination `gaussx_linalg.compose_solver` rejects,
                naming the three fields.
        """
        return compose_solver_fields(
            "MultiOutputGPPrior", self.solver, self.preconditioner, self.logdet
        )

    def _resolved_solver(self) -> AbstractSolverStrategy:
        return self.solver_strategy()

    def log_prob(self, F: Float[Array, "N P"]) -> Float[Array, ""]:
        r"""Marginal log-density of the latent functions ``F`` under the prior.

        Computes
        $\log \mathcal{N}(\mathrm{vec}(F) \mid \mathrm{vec}(\mu(X)),
        K_{ff} + \text{jitter}\,I)$ over the flattened isotopic
        observation set.
        """
        _validate_targets(F, self.num_outputs)
        with _mo_kernel_context(self.kernel):
            operator = self._prior_operator()
        return log_marginal_likelihood(
            self._flat_mean(self.X),
            operator,
            _flatten_outputs(F),
            solver=self._resolved_solver(),
        )

    def sample(self, key: Array) -> Float[Array, "N P"]:
        """Draw one prior function sample over all outputs, shape ``(N, P)``."""
        with _mo_kernel_context(self.kernel):
            operator = self._prior_operator()
        mvn = MultivariateNormal(
            self._flat_mean(self.X), operator, solver=self._resolved_solver()
        )
        return _unflatten_outputs(mvn.sample(key), self.num_outputs)

    def log_marginal(
        self,
        Y: Float[Array, "N P"],
        noise_var: Float[Array, ""] | Float[Array, " P"],
        *,
        mask: Bool[Array, "N P"] | None = None,
    ) -> Float[Array, ""]:
        r"""Collapsed log marginal likelihood of the ``(N, P)`` observations.

        $$
        \log p(Y \mid X, \theta)
          = \log \mathcal{N}\!\left(\mathrm{vec}(Y) \mid
            \mathrm{vec}(\mu(X)),\, K_{ff} + (\text{jitter} + \Sigma) I\right),
        $$

        with $\Sigma$ the scalar or per-output noise. A single-Kronecker
        Gram (`pyrox_gp.ICMKernel`, or `pyrox_gp.LMCKernel` with one latent)
        stays lazy, so this costs $O(P^3 + N^3)$ rather than $O(P^3 N^3)$.
        `mo_gp_factor` registers this value.

        Args:
            Y: Observations, shape ``(N, P)``.
            noise_var: Observation noise variance, a scalar or ``(P,)``.
            mask: ``True`` where a reading exists, shape ``(N, P)``. The value is
                then the log-density of the observed readings alone, and ``Y``
                may be NaN elsewhere. A masked covariance is dense, also for a
                Kronecker kernel, so this costs $O(P^3 N^3)$.

        Returns:
            The scalar log marginal likelihood.

        Raises:
            ValueError: If ``Y`` is not ``(N, P)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, ICMKernel, MultiOutputGPPrior
            >>> X = jnp.linspace(0.0, 1.0, 6)[:, None]
            >>> kernel = ICMKernel(RBF(init_lengthscale=0.3), jnp.array([[1.0], [0.5]]))
            >>> prior = MultiOutputGPPrior(kernel, X)
            >>> Y = jnp.stack([jnp.sin(4 * X[:, 0]), jnp.cos(4 * X[:, 0])], axis=-1)
            >>> log_marg = prior.log_marginal(Y, jnp.array([0.05, 0.1]))
        """
        _validate_targets(Y, self.num_outputs)
        flat_mask = self._flat_mask(mask)
        with _mo_kernel_context(self.kernel):
            operator = self._noisy_operator(noise_var, flat_mask)
        mean, targets = self._flat_mean(self.X), _flatten_outputs(Y)
        value = log_marginal_likelihood(
            mean,
            operator,
            targets if flat_mask is None else jnp.where(flat_mask, targets, mean),
            solver=self._resolved_solver(),
        )
        return value + missing_constant(flat_mask, value.dtype)

    def condition(
        self,
        Y: Float[Array, "N P"],
        noise_var: Float[Array, ""] | Float[Array, " P"],
        *,
        mask: Bool[Array, "N P"] | None = None,
    ) -> ConditionedMultiOutputGP:
        """Condition on Gaussian-likelihood observations ``Y`` of shape ``(N, P)``.

        ``noise_var`` is either a scalar (shared across outputs) or a
        ``(P,)`` vector of per-output noise variances. Precomputes the
        flattened training solve
        ``alpha = (K_ff + (jitter + noise) I)^{-1} vec(Y - mu(X))`` and
        caches it in the returned `ConditionedMultiOutputGP`, so
        predictions at multiple test sets reuse the factorization.

        ``mask``, shape ``(N, P)``, is ``True`` where a reading exists, for a
        mooring with temperature at every depth and salinity at half of them.
        The posterior is that of the observed readings alone, and ``Y`` may be
        NaN elsewhere. It makes the covariance dense, see `log_marginal`.
        """
        _validate_targets(Y, self.num_outputs)
        flat_mask = self._flat_mask(mask)
        mean = self.mean(self.X)
        if mask is not None:
            # a missing reading has the residual zero, and no NaN gets further
            Y = jnp.where(mask, Y, mean)
        with _mo_kernel_context(self.kernel):
            operator = self._noisy_operator(noise_var, flat_mask)
            prior = with_fitted_kernel(self, try_freeze_kernel(cast(Any, self.kernel)))
        residual = _flatten_outputs(Y - mean)
        cache = build_prediction_cache(
            operator, residual, solver=self._resolved_solver()
        )
        return ConditionedMultiOutputGP(
            prior=prior,
            Y=Y,
            noise_var=jnp.asarray(noise_var),
            cache=cache,
            operator=operator,
            mask=flat_mask,
        )


class ConditionedMultiOutputGP(eqx.Module):
    """Multi-output GP conditioned on Gaussian-likelihood observations.

    Holds the precomputed flattened training solve (via
    `gaussx_infer.PredictionCache`) and the noisy covariance operator;
    predictions return per-output moments in the ``(N, P)`` layout.
    """

    prior: MultiOutputGPPrior
    Y: Float[Array, "N P"]
    noise_var: Float[Array, ""] | Float[Array, " P"]
    cache: PredictionCache
    operator: lx.AbstractLinearOperator
    mask: Bool[Array, " PN"] | None = None

    def _cross(self, X_star: Float[Array, "M D"]) -> Float[Array, "PM PN"]:
        # K_*X M: a missing reading is correlated with nothing
        cross = self.prior.kernel.cross_covariance(X_star, self.prior.X)
        return keep_observed(cross, self.mask)

    def predict_mean(self, X_star: Float[Array, "M D"]) -> Float[Array, "M P"]:
        r"""Predictive mean $\mu(X_*) + K_{*f}\,\alpha$ per output channel."""
        with _mo_kernel_context(self.prior.kernel):
            K_cross = self._cross(X_star)
        flat = predict_mean(self.cache, K_cross)
        return self.prior.mean(X_star) + _unflatten_outputs(
            flat, self.prior.num_outputs
        )

    def predict_var(self, X_star: Float[Array, "M D"]) -> Float[Array, "M P"]:
        r"""Marginal predictive variance per input and output, shape ``(M, P)``.

        $$
        \sigma^2_{*}[i, p] = k_{pp}(x_i, x_i)
            - K_{*f}[(p,i),:]\, (K_{ff} + \Sigma)^{-1}\, K_{f*}[:,(p,i)]
        $$

        Both kernel evaluations share one context — see
        `pyrox_gp.ConditionedGP.predict_var` for the rationale.
        """
        with _mo_kernel_context(self.prior.kernel):
            K_cross = self._cross(X_star)
            K_diag = _flatten_outputs(self.prior.kernel.diag(X_star))
        flat = predict_variance(
            self.cache,
            K_cross,
            K_diag,
            solver=self.prior._resolved_solver(),
        )
        return _unflatten_outputs(flat, self.prior.num_outputs)

    def predict(
        self, X_star: Float[Array, "M D"], *, include_noise: bool = False
    ) -> tuple[Float[Array, "M P"], Float[Array, "M P"]]:
        r"""Return per-output ``(mean, variance)`` at ``X_*`` as ``(M, P)`` pairs.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            include_noise: Add the noise variance the posterior was
                conditioned on, $\sigma^2$ or $\sigma_p^2$ per output,
                giving the variance of a new observation. The jitter is not
                noise and is left out; the mean is unchanged.

        Returns:
            The predictive mean and variance, each of shape ``(M, P)``.
        """
        with _mo_kernel_context(self.prior.kernel):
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
    ) -> Float[Array, "S M P"]:
        """Posterior draws of the outputs at the test points, ``(S, M, P)``.

        Args:
            key: PRNG key.
            X_star: Test inputs, shape ``(M, D)``.
            n_samples: The number of draws ``S``.
            joint: ``True`` draws from `predict_joint`, over all points and
                outputs together. ``False`` draws every point and output on its
                own. The default is ``False``, with a warning that it becomes
                ``True``; see `pyrox_gp.ConditionedGP.sample`.
        """
        if resolve_joint(joint, "ConditionedMultiOutputGP.sample"):
            draws = draw_joint(key, self.predict_joint(X_star), n_samples)
            return einx.id("s (p m) -> s m p", draws, p=self.prior.num_outputs)
        with _mo_kernel_context(self.prior.kernel):
            mean = self.predict_mean(X_star)
            var = self.predict_var(X_star)
        std = jnp.sqrt(jnp.clip(var, min=0.0))
        eps = jax.random.normal(key, (n_samples, *mean.shape), dtype=mean.dtype)
        # Scale per-point, per-output std across the S sample rows.
        return einx.multiply("m p, s m p -> s m p", std, eps) + mean

    def predict_joint(self, X_star: Float[Array, "M D"]) -> MultivariateNormal:
        """The joint posterior over the test points and the outputs.

        The event has ``M P`` values in the output-major order of the kernels:
        the ``M`` points of output 0, then those of output 1. Its covariance
        holds the square of that and carries the prior's ``jitter`` on the
        diagonal; see `pyrox_gp.ConditionedGP.predict_joint`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.

        Returns:
            A `pyrox_gauss.MultivariateNormal` over ``M P`` values;
            ``draw.reshape(P, M).T`` puts a draw back into ``(M, P)``.
        """
        with _mo_kernel_context(self.prior.kernel):
            K_cross = self._cross(X_star)
            K_star = self.prior.kernel.full_covariance(X_star)
        covariance = predict_covariance(
            self.cache, K_cross, K_star, solver=self.prior._resolved_solver()
        )
        jitter = resolve_jitter(self.prior.jitter, jnp.diagonal(K_star))
        covariance = covariance.at[jnp.diag_indices_from(covariance)].add(jitter)
        mean = self.prior._flat_mean(X_star) + predict_mean(self.cache, K_cross)
        return posterior_normal(mean, covariance, jnp.diagonal(K_star))

    def predict_linear(
        self, X_star: Float[Array, "M D"], weights: Float[Array, "J M P"]
    ) -> MultivariateNormal:
        r"""The joint posterior of $J$ weighted sums over points and outputs.

        Row $j$ is $\sum_{m,p} w_{jmp} f_p(x_{*,m})$, so a sum can mix the
        outputs, as density does with temperature and salinity. One solve per
        sum; see `pyrox_gp.ConditionedGP.predict_linear`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            weights: The weights of each sum, shape ``(J, M, P)``.

        Returns:
            A `pyrox_gauss.MultivariateNormal` over the ``J`` sums.
        """
        flat = einx.id("j m p -> j (p m)", weights)
        with _mo_kernel_context(self.prior.kernel):
            # A K_*X M, (J, P N)
            cross = einx.dot("j t, t n -> j n", flat, self._cross(X_star))
            K_star = self.prior.kernel.full_covariance_operator(X_star)
            jitter = resolve_jitter(
                self.prior.jitter, _flatten_outputs(self.prior.kernel.diag(X_star))
            )
        # A (K_** + jitter I) Aᵀ, (J, J), with K_** applied and not formed
        half = jax.vmap(K_star.mv)(flat) + jitter * flat
        prior_covariance = einx.dot("i t, j t -> i j", half, flat)
        covariance = predict_covariance(
            self.cache, cross, prior_covariance, solver=self.prior._resolved_solver()
        )
        mean = flat @ self.prior._flat_mean(X_star) + predict_mean(self.cache, cross)
        return posterior_normal(mean, covariance, jnp.diagonal(prior_covariance))


def mo_gp_factor(
    name: str,
    prior: MultiOutputGPPrior,
    Y: Float[Array, "N P"],
    noise_var: Float[Array, ""] | Float[Array, " P"],
    *,
    mask: Bool[Array, "N P"] | None = None,
) -> None:
    """Register the collapsed multi-output GP marginal likelihood with NumPyro.

    Adds ``log N(vec(Y) | vec(mu), K_ff + (jitter + noise) I)`` to the
    NumPyro trace as ``numpyro.factor(name, ...)`` — the multi-output
    analogue of `pyrox_gp.gp_factor`. ``noise_var`` is a scalar or
    a ``(P,)`` per-output vector. The value is
    `MultiOutputGPPrior.log_marginal`, whose ``mask`` is ``True`` where a
    reading exists.
    """
    numpyro.factor(name, prior.log_marginal(Y, noise_var, mask=mask))


class MultiOutputSparseGPPrior(eqx.Module):
    r"""Sparse multi-output GP prior over shared inducing inputs.

    The multi-output analogue of `pyrox_gp.SparseGPPrior`: the
    ``Q`` latent processes of an `pyrox_gp.LMCKernel` (or the
    shared-kernel latents of an `pyrox_gp.ICMKernel`) each carry
    inducing values at the same inducing locations ``Z``, giving the
    stacked prior

    $$
    p(u) = \mathcal{N}\!\bigl(0,\,
        \mathrm{blockdiag}(K^{(1)}_{ZZ}, \dots, K^{(Q)}_{ZZ})
        + \text{jitter}\,I\bigr)
    $$

    over ``Q * M`` inducing values. `predictive_blocks` returns
    ``(K_uu_op, K_fu, K_ff_diag)`` in exactly the shapes the
    single-output guides consume — a guide initialized with
    ``num_inducing = prior.num_inducing`` works unchanged, and the
    block-diagonal ``K_uu`` keeps its structure through
    ``gaussx_linalg.cholesky`` / ``solve`` / ``logdet`` so the ``(Q M)^3``
    cost decomposes into ``Q`` independent ``M^3`` factorizations.

    `OILMMKernel` is rejected (its efficiency comes from
    orthogonal projection, not from this inducing decomposition), and so
    is `ICMKernel` with a non-zero ``kappa`` — see
    `pyrox_gp.MultiOutputInducingVariables.from_kernel`.

    Attributes:
        kernel: `pyrox_gp.LMCKernel` or `pyrox_gp.ICMKernel`.
        inducing: `pyrox_gp.SharedInducingPoints` holding ``Z``.
        mean_fn: Callable ``X -> (N, P)`` or ``None`` for the zero mean.
            Added onto the flattened predictive mean by
            `mo_svgp_elbo` and `predict`; not part of the
            inducing prior (standard SVGP convention).
        solver: Any ``gaussx_linalg.AbstractSolverStrategy``. Defaults to
            ``gaussx_linalg.DenseSolver()``.
        jitter: Diagonal regularization added to every per-latent
            ``K_zz`` block. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.
    """

    kernel: LMCKernel | ICMKernel
    inducing: SharedInducingPoints
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, "N P"]] | None = None
    solver: AbstractSolverStrategy | None = None
    jitter: float | None = None

    def __check_init__(self) -> None:
        # Delegates kernel-family and ICM-kappa validation; constructing
        # the inducing variables is free of kernel evaluations.
        MultiOutputInducingVariables.from_kernel(self.kernel, self.inducing)

    @property
    def num_outputs(self) -> int:
        """Number of observed output channels ``P``."""
        return self.kernel.num_outputs

    @property
    def num_latents(self) -> int:
        """Number of latent scalar GPs ``Q``."""
        return self.kernel.num_latents

    @property
    def num_inducing(self) -> int:
        """Total stacked inducing values ``Q * M`` — size a guide with this."""
        return self.num_latents * self.inducing.num_inducing

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, "N P"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros((X.shape[0], self.num_outputs), dtype=X.dtype)
        return self.mean_fn(X)

    def _resolved_solver(self) -> AbstractSolverStrategy:
        return DenseSolver() if self.solver is None else self.solver

    def predictive_blocks(
        self, X: Float[Array, "N D"]
    ) -> tuple[
        BlockDiag,
        Float[Array, "PN QM"],
        Float[Array, " PN"],
    ]:
        r"""Return ``(K_uu_op, K_fu, K_ff_diag)`` under one shared kernel context.

        ``K_uu_op`` is a ``gaussx_linalg.BlockDiag`` of the ``Q`` per-latent
        ``K_zz + \text{jitter}\,I`` blocks (jitter folded into each block
        so the block-diagonal dispatch survives); ``K_fu`` is the
        ``(P*N, Q*M)`` cross-covariance in the output-major ``(p n)``
        row layout; ``K_ff_diag`` is the flattened marginal prior
        variance. All kernel evaluations share one context per unique
        latent kernel instance, so Pattern B / C kernels with priors
        register their NumPyro sites once across all three blocks.
        """
        iv = MultiOutputInducingVariables.from_kernel(self.kernel, self.inducing)
        with _mo_kernel_context(self.kernel):
            K_uu_op, K_uf_blocks, _ = self._latent_blocks(X)
            K_ff_diag = _flatten_outputs(self.kernel.diag(X))
        K_uf = iv._assemble_K_uf(K_uf_blocks)
        K_fu = einx.id("u f -> f u", K_uf)
        return K_uu_op, K_fu, K_ff_diag

    def _latent_blocks(
        self, X: Float[Array, "N D"]
    ) -> tuple[BlockDiag, tuple[Float[Array, "M N"], ...], Float[Array, "Q N"]]:
        """``K_uu``, ``K(Z, X)`` and the prior variance at ``X`` of each latent."""
        kernels = _latent_kernels(self.kernel)
        with composite_call_context(kernels):
            K_uu_blocks, K_uf_blocks = self.inducing.inducing_blocks(X, kernels)
            variances = jnp.stack([kernel.diag(X) for kernel in kernels])
        jittered = tuple(
            B.at[jnp.diag_indices_from(B)].add(
                resolve_jitter(self.jitter, jnp.diagonal(B))
            )
            for B in K_uu_blocks
        )
        K_uu_op = BlockDiag(*(_psd_operator(B) for B in jittered))
        return K_uu_op, K_uf_blocks, variances

    def _marginals(
        self,
        guide: Guide | tuple[Guide, ...],
        X: Float[Array, "N D"],
        output: Int[Array, " N"] | None,
    ) -> tuple[Float[Array, " R"], Float[Array, " R"], BlockDiag]:
        """Posterior mean and variance of ``f`` per reading, and ``K_uu``.

        One reading per row of ``X`` with ``output``, else ``R = P N`` in the
        output-major layout. The mean function is included.
        """
        if output is not None:
            output = self._check_output(output, X.shape[0])
        if isinstance(guide, tuple):
            _check_num_guides(guide, self.num_latents)
        elif output is None:
            K_uu_op, K_fu, K_ff_diag = self.predictive_blocks(X)
            loc, var = guide.predict(K_fu, K_uu_op, K_ff_diag)  # ty: ignore[unresolved-attribute]
            return loc + _flatten_outputs(self.mean(X)), var, K_uu_op

        K_uu_op, K_uf_blocks, variances = self._latent_blocks(X)
        mean = self.mean(X)
        if output is None:
            mixing, mean = self.kernel.mixing, _flatten_outputs(mean)
        else:
            # the row of W that each reading sees, (N, Q)
            mixing = self.kernel.mixing[output]
            mean = jnp.take_along_axis(mean, output[:, None], axis=1)[:, 0]
        if not isinstance(guide, tuple):
            # Cov[f_iₙ(xₙ), u_q] = W_iₙq K^(q)_xZ
            rows = [
                einx.multiply("n, m n -> n m", mixing[:, q], block)
                for q, block in enumerate(K_uf_blocks)
            ]
            K_ff_diag = einx.dot("n q, q n -> n", jnp.square(mixing), variances)
            loc, var = guide.predict(  # ty: ignore[unresolved-attribute]
                jnp.concatenate(rows, axis=1), K_uu_op, K_ff_diag
            )
            return loc + mean, var, K_uu_op

        latent = [
            one.predict(einx.id("m n -> n m", block), K_zz, variance)  # ty: ignore[unresolved-attribute]
            for one, block, K_zz, variance in zip(
                guide, K_uf_blocks, K_uu_op.operators, variances, strict=True
            )
        ]
        # mean and variance of each latent function, (Q, N)
        locs, spreads = (jnp.stack(parts) for parts in zip(*latent, strict=True))
        # 𝔼[f_p] = ∑_q W_pq μ_q,  𝕍[f_p] = ∑_q W_pq² σ_q²
        if output is None:
            loc = _flatten_outputs(einx.dot("p q, q n -> n p", mixing, locs))
            var = _flatten_outputs(
                einx.dot("p q, q n -> n p", jnp.square(mixing), spreads)
            )
        else:
            loc = einx.dot("n q, q n -> n", mixing, locs)
            var = einx.dot("n q, q n -> n", jnp.square(mixing), spreads)
        return loc + mean, var, K_uu_op

    def _check_output(self, output: Int[Array, " N"], size: int) -> Int[Array, " N"]:
        """``output`` as valid output numbers, one per row."""
        output = jnp.asarray(output)
        if output.shape != (size,) or not jnp.issubdtype(output.dtype, jnp.integer):
            raise ValueError(
                f"output must hold one integer for each of the {size} rows of X; got "
                f"the shape {output.shape} and dtype {output.dtype}."
            )
        return eqx.error_if(
            output,
            (output < 0) | (output >= self.num_outputs),
            f"output must hold numbers from 0 to {self.num_outputs - 1}.",
        )

    def condition(
        self, guide: Guide | tuple[Guide, ...]
    ) -> ConditionedMultiOutputSparseGP:
        r"""The sparse multi-output posterior for a fitted guide.

        The observations are already summarised in the fitted guide over the
        stacked ``Q * M`` inducing values, so `condition` takes the guide
        rather than ``Y``; ``predict(X_star)`` gives each output's SVGP
        predictive marginals in the ``(M, P)`` layout.

        Args:
            guide: The fitted guide, sized ``num_inducing = prior.num_inducing``,
                or a tuple with one guide of ``M`` values per latent function.

        Returns:
            The `ConditionedMultiOutputSparseGP`.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import (
            ...     RBF, FullRankGuide, ICMKernel, MultiOutputSparseGPPrior,
            ...     SharedInducingPoints,
            ... )
            >>> prior = MultiOutputSparseGPPrior(
            ...     ICMKernel(RBF(), jnp.array([[1.0], [0.5]])),
            ...     SharedInducingPoints(locations=jnp.linspace(0.0, 1.0, 4)[:, None]),
            ... )
            >>> cond = prior.condition(FullRankGuide.init(prior.num_inducing))
            >>> mean, var = cond.predict(jnp.array([[0.2], [0.9]]))
            >>> mean.shape
            (2, 2)
        """
        with composite_call_context(_latent_kernels(self.kernel)):
            prior = with_fitted_kernel(self, try_freeze_kernel(cast(Any, self.kernel)))
        return ConditionedMultiOutputSparseGP(prior=prior, guide=guide)

    def predict(
        self,
        guide: Guide,
        X_star: Float[Array, "M D"],
    ) -> tuple[Float[Array, "M P"], Float[Array, "M P"]]:
        """Deprecated: use ``prior.condition(guide).predict(X_star)``.

        Returns exactly what ``self.condition(guide).predict(X_star)``
        returns, with a `DeprecationWarning`.
        """
        warnings.warn(
            "MultiOutputSparseGPPrior.predict(guide, X_star) is deprecated; use "
            "prior.condition(guide).predict(X_star).",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.condition(guide).predict(X_star)


class ConditionedMultiOutputSparseGP(eqx.Module):
    """A sparse multi-output GP conditioned through a fitted guide.

    Returned by `MultiOutputSparseGPPrior.condition`. ``predict`` assembles
    `MultiOutputSparseGPPrior.predictive_blocks` at the test inputs, routes
    them through the guide's ``predict``, adds the mean function and
    unflattens to ``(M, P)``, so callers never touch the flattened layout.

    Attributes:
        prior: The originating `MultiOutputSparseGPPrior`.
        guide: The fitted guide over the stacked inducing values, or one guide
            per latent function.
    """

    prior: MultiOutputSparseGPPrior
    guide: Guide | tuple[Guide, ...]

    def predict(
        self, X_star: Float[Array, "M D"], *, output: Int[Array, " M"] | None = None
    ) -> (
        tuple[Float[Array, "M P"], Float[Array, "M P"]]
        | tuple[Float[Array, " M"], Float[Array, " M"]]
    ):
        """Per-output predictive ``(mean, variance)`` at ``X_star``, ``(M, P)`` each.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            output: The one output wanted at each row, shape ``(M,)``. ``None``
                predicts every output at every row.

        Returns:
            ``(mean, var)``, each ``(M, P)``, or ``(M,)`` with ``output``. The
            mean function is included.
        """
        prior = self.prior
        f_loc, f_var, _ = prior._marginals(self.guide, X_star, output)
        if output is not None:
            return f_loc, f_var
        return (
            _unflatten_outputs(f_loc, prior.num_outputs),
            _unflatten_outputs(f_var, prior.num_outputs),
        )


def mo_svgp_elbo(
    prior: MultiOutputSparseGPPrior,
    guide: Guide | tuple[Guide, ...],
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    Y: Float[Array, "N P"] | Float[Array, " N"],
    *,
    output: Int[Array, " N"] | None = None,
    mask: Bool[Array, "N P"] | Bool[Array, " N"] | None = None,
    num_data: int | None = None,
    integrator: GaussxIntegrator | None = None,
    beta: float = 1.0,
    data: Mapping[str, Array] | None = None,
) -> Float[Array, ""]:
    r"""Structured multi-output SVGP ELBO as a differentiable scalar.

    The multi-output analogue of `pyrox_gp.svgp_elbo`:

    $$
    \mathcal{L} = \frac{N}{B} \sum_{n,p} o_{n,p}\, \mathbb{E}_{q(f_{p}(x_n))}
                  [\log p(y_{n,p} \mid f_{p}(x_n))]
                - \beta\, \mathrm{KL}[q(u) \| p(u)]
    $$

    ``guide`` is one guide over the stacked ``Q * M`` inducing values, or a tuple
    of ``Q`` guides over ``M`` values each. With a tuple the latent functions are
    independent in the posterior: a step costs $O(Q M^3)$ and not $O(Q^3 M^3)$
    for a full-rank guide, and the variance comes out too small where the data
    can't tell two latent functions apart.

    **Readings at different places.** Altimeters, drifters and gliders never
    measure at the same point. Then list the readings one by one: ``Y`` has the
    shape ``(N,)`` and ``output`` says which output each of them is.

    **Batches.** For a random batch, pass the size of the whole data set as
    ``num_data``, as in `pyrox_gp.svgp_elbo`. It counts the rows of ``X``.

    ```python
    bound = mo_svgp_elbo(
        prior, guides, GaussianLikelihood(noise_per_instrument),
        X[batch], y[batch], output=instrument[batch], num_data=len(y),
    )
    ```

    For `pyrox_gp.GaussianLikelihood` the expected log-likelihood is
    closed-form, with one noise variance or one per output, shape ``(P,)``. Every
    other point-wise likelihood works through a gaussx integrator, applied to
    each reading.

    Args:
        prior: Sparse multi-output GP prior.
        guide: Variational guide sized ``num_inducing = prior.num_inducing``, or
            one guide per latent function.
        likelihood: Observation model of a single reading. A parameter with one
            value per reading, such as ``noise_var``, has the shape of ``Y``; a
            ``noise_var`` of shape ``(P,)`` holds one value per output.
        X: Training inputs, shape ``(N, D)``.
        Y: Training targets, shape ``(N, P)``, or ``(N,)`` with ``output``.
        output: The output that each reading is of, integers from 0, shape
            ``(N,)``.
        mask: ``True`` where a reading exists, in the shape of ``Y``. The others don't
            count and may be NaN. Unlike a list with ``output``, the shapes stay the
            same from batch to batch.
        num_data: Rows of the whole data set when ``X`` and ``Y`` are a random
            batch of it. ``None`` when they are all of it.
        integrator: gaussx integrator for the per-point ELL. Required
            for non-conjugate likelihoods; ignored for
            `GaussianLikelihood`.
        beta: Weight of the KL term, as in `pyrox_gp.svgp_elbo`.
        data: Extra arrays in the shape of ``Y``, which an observation model reads
            as ``data[key]``: an exposure, an error, an instrument.

    Returns:
        Scalar ELBO value (higher is better).

    Raises:
        ValueError: If ``Y`` or ``output`` has the wrong shape, the number of
            guides is not that of the latent functions, a non-conjugate
            likelihood is used without an integrator, or the likelihood reads
            several latent functions.
        RuntimeError: If ``output`` holds a number that is no output; also under
            ``jit``.
    """
    _check_scalar_latent(likelihood)
    if output is None:
        _validate_targets(Y, prior.num_outputs)
        y = _flatten_outputs(Y)
    elif Y.shape != (X.shape[0],):
        raise ValueError(
            f"With output= every row of X has one reading, so Y must have the shape "
            f"({X.shape[0]},); got {Y.shape}."
        )
    else:
        y = Y
    seen = check_mask(mask, Y.shape)
    if seen is not None and output is None:
        seen = _flatten_outputs(seen)
    f_loc, f_var, K_uu_op = prior._marginals(guide, X, output)
    if isinstance(guide, tuple):
        blocks = K_uu_op.operators
        # q and p are products over the latent functions
        kl = sum(
            one.kl_divergence(K_zz)  # ty: ignore[unresolved-attribute]
            for one, K_zz in zip(guide, blocks, strict=True)
        )
    else:
        kl = guide.kl_divergence(K_uu_op)  # ty: ignore[unresolved-attribute]
    likelihood = _per_reading_likelihood(likelihood, Y, output, prior.num_outputs)
    ell = _expected_log_likelihood(
        likelihood,
        y,
        f_loc,
        f_var,
        integrator,
        data=_flatten_data(data, Y.shape) if output is None else data,
        mask=seen,
    )
    return _batch_scale(num_data, X.shape[0]) * ell - beta * kl


def mo_svgp_factor(
    name: str,
    prior: MultiOutputSparseGPPrior,
    guide: Guide | tuple[Guide, ...],
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    Y: Float[Array, "N P"] | Float[Array, " N"],
    *,
    output: Int[Array, " N"] | None = None,
    mask: Bool[Array, "N P"] | Bool[Array, " N"] | None = None,
    num_data: int | None = None,
    integrator: GaussxIntegrator | None = None,
    beta: float = 1.0,
    data: Mapping[str, Array] | None = None,
) -> None:
    """Register the multi-output SVGP ELBO as a NumPyro factor site.

    Wraps `mo_svgp_elbo` in ``numpyro.factor`` so it plugs into
    ``numpyro.infer.SVI`` + ``Trace_ELBO``, mirroring
    `pyrox_gp.svgp_factor`.
    """
    numpyro.factor(
        name,
        mo_svgp_elbo(
            prior,
            guide,
            likelihood,
            X,
            Y,
            output=output,
            mask=mask,
            num_data=num_data,
            integrator=integrator,
            beta=beta,
            data=data,
        ),
    )


def _check_num_guides(guide: tuple[object, ...], num_latents: int) -> None:
    if len(guide) != num_latents:
        raise ValueError(
            f"A tuple of guides needs one per latent function, {num_latents}; got "
            f"{len(guide)}."
        )


def _per_output_noise(
    noise_var: Float[Array, ""] | Float[Array, " P"],
    num_outputs: int,
) -> Float[Array, " P"]:
    """Expand scalar noise to a per-output ``(P,)`` vector; validate shape."""
    noise = jnp.asarray(noise_var)
    if noise.ndim == 0:
        return jnp.full(num_outputs, noise)
    if noise.shape == (num_outputs,):
        return noise
    raise ValueError(
        f"noise_var must be a scalar or have shape ({num_outputs},) for "
        f"per-output noise; got shape {noise.shape}."
    )


class OILMMGPPrior(eqx.Module):
    r"""Orthogonal-mixing multi-output GP prior with a projected exact posterior.

    The OILMM workflow (Bruinsma et al., 2020): with a semi-orthogonal
    mixing matrix (``W^T W = I``) the multi-output regression problem
    projects into ``Q`` *independent scalar GP problems* — conditioning
    costs ``Q`` factorizations of ``(N, N)`` latent Grams instead of one
    ``(P*N, P*N)`` dense solve, while giving the same posterior over the
    latent processes as the exact dense model.

    The latents here are dense GPs built from kernels. For latents of another
    kind (a grid, a few neighbours, a time series), see `OrthogonalMixingGPPrior`.

    Exactness holds when the mixing is orthonormal and the observation
    noise is isotropic (scalar ``noise_var``). Per-output noise vectors
    are supported through the standard OILMM projected-noise
    approximation ``s_latent = (W ** 2)^T s`` — see
    `pyrox_gp.OILMMKernel.project`. For exact inference under
    general noise, use the dense `MultiOutputGPPrior` instead.
    With isotropic noise, `log_marginal` and `oilmm_factor` give the
    exact collapsed log marginal likelihood at the projected cost, so the
    hyperparameters are fitted without the dense ``(P*N, P*N)`` model.

    Attributes:
        kernel: `pyrox_gp.OILMMKernel` holding the latent kernels
            and the semi-orthogonal mixing matrix. Orthogonality is
            assumed, not enforced here — construct the kernel with
            ``check_orthogonal=True`` to verify.
        X: Training inputs of shape ``(N, D)``.
        mean_fn: Callable ``X -> (N, P)`` or ``None`` for the zero mean.
            Subtracted in output space before projection and added back
            onto predictions.
        solver: Any ``gaussx_linalg.AbstractSolverStrategy``, forwarded to the
            per-latent `pyrox_gp.GPPrior` instances.
        preconditioner: Optional ``gaussx_linalg.AbstractPreconditioner``,
            forwarded to the per-latent priors. Keyword only.
        logdet: Optional ``gaussx_linalg.AbstractLogdetStrategy``, forwarded to the
            per-latent priors. Keyword only.
        jitter: Diagonal regularization forwarded to each latent prior. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.
    """

    kernel: OILMMKernel
    X: Float[Array, "N D"]
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, "N P"]] | None = None
    solver: AbstractSolverStrategy | None = None
    jitter: float | None = None
    # keyword only, so positional calls keep working
    preconditioner: AbstractPreconditioner | None = eqx.field(
        default=None, kw_only=True
    )
    logdet: AbstractLogdetStrategy | None = eqx.field(default=None, kw_only=True)

    @property
    def num_outputs(self) -> int:
        """Number of observed output channels ``P``."""
        return self.kernel.num_outputs

    @property
    def num_latents(self) -> int:
        """Number of latent scalar GPs ``Q``."""
        return self.kernel.num_latents

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, "N P"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros((X.shape[0], self.num_outputs), dtype=X.dtype)
        return self.mean_fn(X)

    def latent_priors(self) -> tuple[GPPrior, ...]:
        """Return one scalar `pyrox_gp.GPPrior` per latent process.

        They hold this prior's ``jitter`` field. The model's own computations
        give a default jitter one value for all latents, from the mean output
        variance, as the dense `MultiOutputGPPrior` does.
        """
        return self._latent_priors(self.jitter)

    def _shared_jitter(self) -> Float[Array, ""]:
        """One jitter for every latent, so the projection stays exact."""
        return resolve_jitter(self.jitter, _flatten_outputs(self.kernel.diag(self.X)))

    def _latent_priors(
        self, jitter: float | Float[Array, ""] | None
    ) -> tuple[GPPrior, ...]:
        return tuple(
            GPPrior(
                kernel=kernel,
                X=self.X,
                solver=self.solver,
                jitter=jitter,
                preconditioner=self.preconditioner,
                logdet=self.logdet,
            )
            for kernel in self.kernel.kernels
        )

    def sample(self, key: Array) -> Float[Array, "N P"]:
        """Draw one prior function sample over all outputs, shape ``(N, P)``.

        Draws each latent process from its scalar prior and mixes
        through ``W`` — equivalent to (and cheaper than) sampling the
        full ``(P*N, P*N)`` OILMM covariance.
        """
        keys = jax.random.split(key, self.num_latents)
        with composite_call_context(self.kernel.kernels):
            priors = self._latent_priors(self._shared_jitter())
            latents = jnp.stack(
                [prior.sample(k) for prior, k in zip(priors, keys, strict=True)],
                axis=-1,
            )
        # Mix latent draws into output space: f = g W^T.
        return self.mean(self.X) + einx.dot(
            "n q, p q -> n p", latents, self.kernel.mixing
        )

    def log_marginal(
        self, Y: Float[Array, "N P"], noise_var: Float[Array, ""]
    ) -> Float[Array, ""]:
        r"""Exact collapsed log marginal likelihood, by the orthogonal projection.

        With the semi-orthogonal mixing $W \in \mathbb{R}^{P \times Q}$,
        $W^\top W = I$, isotropic noise $\sigma^2$ (plus the prior's
        ``jitter``, written $\tilde\sigma^2 = \sigma^2 + \text{jitter}$) and
        the residuals $R = Y - \mu(X)$, the projection $T = R W$ splits the
        likelihood into the $Q$ latent problems and the orthogonal complement
        (Bruinsma et al., 2020):

        $$
        \log p(Y) = \sum_{q=1}^{Q}
          \log \mathcal{N}(t_q \mid 0, K_q + \tilde\sigma^2 I)
          - \frac{N (P - Q)}{2} \log 2 \pi \tilde\sigma^2
          - \frac{1}{2 \tilde\sigma^2} \lVert R - R W W^\top \rVert_F^2 .
        $$

        It equals the dense `MultiOutputGPPrior` log marginal of the same
        `OILMMKernel` at $Q$ factorisations of $N \times N$ instead of one of
        $PN \times PN$. `oilmm_factor` registers this value.

        Args:
            Y: Observations, shape ``(N, P)``.
            noise_var: The isotropic noise variance $\sigma^2$, a scalar.

        Returns:
            The scalar log marginal likelihood.

        Raises:
            ValueError: If ``Y`` is not ``(N, P)``, or ``noise_var`` is not a
                scalar: per-output noise breaks the factorisation, so use the
                dense `MultiOutputGPPrior` and `mo_gp_factor` for it.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_gp import RBF, OILMMGPPrior, OILMMKernel
            >>> X = jnp.linspace(0.0, 1.0, 6)[:, None]
            >>> W = jnp.array([[1.0], [0.0], [0.0]])  # P = 3, Q = 1
            >>> prior = OILMMGPPrior(OILMMKernel(kernels=(RBF(),), mixing=W), X)
            >>> Y = jnp.stack([jnp.sin(4 * X[:, 0]), 0.1 * X[:, 0], -X[:, 0]], -1)
            >>> log_marg = prior.log_marginal(Y, jnp.asarray(0.05))
        """
        _validate_targets(Y, self.num_outputs)
        noise = jnp.asarray(noise_var)
        if noise.ndim != 0:
            raise ValueError(
                "OILMMGPPrior.log_marginal takes a scalar noise_var: per-output "
                "noise breaks the orthogonal factorisation, so the projected log "
                "marginal would not be a likelihood. Use MultiOutputGPPrior and "
                f"mo_gp_factor for it; got noise_var of shape {noise.shape}."
            )
        W = self.kernel.mixing
        residual = Y - self.mean(self.X)
        # T = R W, the projection onto the latent processes
        projected = einx.dot("n p, p q -> n q", residual, W)
        with composite_call_context(self.kernel.kernels):
            jitter = self._shared_jitter()
            latent = sum(
                prior.log_marginal(projected[:, q], noise)
                for q, prior in enumerate(self._latent_priors(jitter))
            )
        return latent + _complement_log_prob(
            residual, projected, W, noise + jitter, residual.shape[0]
        )

    def condition(
        self,
        Y: Float[Array, "N P"],
        noise_var: Float[Array, ""] | Float[Array, " P"],
    ) -> ConditionedOILMMGP:
        """Condition on observations ``Y`` via the orthogonal projection.

        Projects the mean-subtracted observations and the noise into
        latent space (`pyrox_gp.OILMMKernel.project`) and
        conditions each scalar latent `pyrox_gp.GPPrior`
        independently. All latent kernel evaluations share one context
        per unique kernel instance, so a priored kernel reused across
        latents registers its NumPyro sites once.
        """
        _validate_targets(Y, self.num_outputs)
        noise = _per_output_noise(noise_var, self.num_outputs)
        residual = Y - self.mean(self.X)
        Y_latent, noise_latent = self.kernel.project(residual, noise)
        with composite_call_context(self.kernel.kernels):
            latents = tuple(
                prior.condition(Y_latent[:, q], noise_latent[q])
                for q, prior in enumerate(self._latent_priors(self._shared_jitter()))
            )
        return ConditionedOILMMGP(
            prior=self,
            Y=Y,
            noise_var=noise,
            latents=latents,
        )


class ConditionedOILMMGP(eqx.Module):
    """OILMM posterior — ``Q`` conditioned scalar GPs plus the mixing.

    Holds one `pyrox_gp.ConditionedGP` per latent process; every
    prediction runs the scalar predictives and mixes back to output
    space via `pyrox_gp.OILMMKernel.back_project` (means through
    ``W``, variances through ``W ** 2``).
    """

    prior: OILMMGPPrior
    Y: Float[Array, "N P"]
    noise_var: Float[Array, " P"]
    latents: tuple[ConditionedGP, ...]

    def _latent_means(self, X_star: Float[Array, "M D"]) -> Float[Array, "M Q"]:
        return jnp.stack([cond.predict_mean(X_star) for cond in self.latents], axis=-1)

    def _latent_vars(self, X_star: Float[Array, "M D"]) -> Float[Array, "M Q"]:
        return jnp.stack([cond.predict_var(X_star) for cond in self.latents], axis=-1)

    def predict_mean(self, X_star: Float[Array, "M D"]) -> Float[Array, "M P"]:
        """Per-output predictive mean, shape ``(M, P)``."""
        with composite_call_context(self.prior.kernel.kernels):
            latent_means = self._latent_means(X_star)
        # Mix latent means into output space: f = g W^T.
        f_mean = einx.dot("m q, p q -> m p", latent_means, self.prior.kernel.mixing)
        return self.prior.mean(X_star) + f_mean

    def predict_var(self, X_star: Float[Array, "M D"]) -> Float[Array, "M P"]:
        """Per-output marginal predictive variance, shape ``(M, P)``."""
        with composite_call_context(self.prior.kernel.kernels):
            latent_vars = self._latent_vars(X_star)
        # Independent latents: output variance mixes through W ** 2.
        return einx.dot(
            "m q, p q -> m p", latent_vars, jnp.square(self.prior.kernel.mixing)
        )

    def predict(
        self, X_star: Float[Array, "M D"], *, include_noise: bool = False
    ) -> tuple[Float[Array, "M P"], Float[Array, "M P"]]:
        r"""Return per-output ``(mean, variance)`` at ``X_*`` as ``(M, P)`` pairs.

        Both latent sweeps share one kernel context; the back-projection
        delegates to `pyrox_gp.OILMMKernel.back_project`.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            include_noise: Add the per-output noise variance $\sigma_p^2$
                the posterior was conditioned on, giving the variance of a
                new observation. The jitter is not noise and is left out;
                the mean is unchanged.

        Returns:
            The predictive mean and variance, each of shape ``(M, P)``.
        """
        with composite_call_context(self.prior.kernel.kernels):
            latent_means = self._latent_means(X_star)
            latent_vars = self._latent_vars(X_star)
        f_mean, f_var = self.prior.kernel.back_project(latent_means, latent_vars)
        if include_noise:
            f_var = f_var + self.noise_var
        return self.prior.mean(X_star) + f_mean, f_var

    def sample(
        self,
        key: Array,
        X_star: Float[Array, "M D"],
        n_samples: int = 1,
        *,
        joint: bool | None = None,
    ) -> Float[Array, "S M P"]:
        """Posterior draws of the outputs at the test points, ``(S, M, P)``.

        ``joint=True`` draws every latent process from its joint posterior and
        mixes the draws. ``False`` draws every point and output on its own. The
        default is that of `ConditionedMultiOutputGP.sample`.
        """
        if resolve_joint(joint, "ConditionedOILMMGP.sample"):
            keys = jax.random.split(key, len(self.latents))
            with composite_call_context(self.prior.kernel.kernels):
                draws = [
                    latent.sample(latent_key, X_star, n_samples, joint=True)
                    for latent, latent_key in zip(self.latents, keys, strict=True)
                ]
            # f = g Wᵀ
            mixed = einx.dot(
                "q s m, p q -> s m p", jnp.stack(draws), self.prior.kernel.mixing
            )
            return self.prior.mean(X_star) + mixed
        with composite_call_context(self.prior.kernel.kernels):
            mean, var = self.predict(X_star)
        std = jnp.sqrt(jnp.clip(var, min=0.0))
        eps = jax.random.normal(key, (n_samples, *mean.shape), dtype=mean.dtype)
        # Scale per-point, per-output std across the S sample rows.
        return einx.multiply("m p, s m p -> s m p", std, eps) + mean


def oilmm_factor(
    name: str,
    prior: OILMMGPPrior | OrthogonalMixingGPPrior,
    Y: Float[Array, "N P"],
    noise_var: Float[Array, ""],
) -> None:
    """Register the OILMM collapsed log marginal likelihood with NumPyro.

    Adds ``numpyro.factor(name, prior.log_marginal(Y, noise_var))``: the
    exact log marginal of the orthogonal-mixing model at the projected
    cost of `OILMMGPPrior.log_marginal`, the OILMM analogue of
    `mo_gp_factor`. Registers the one site ``name``.

    Args:
        name: The factor site name.
        prior: The `OILMMGPPrior`, or an `OrthogonalMixingGPPrior`.
        Y: Observations, shape ``(N, P)``.
        noise_var: The isotropic noise variance, a scalar.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> from pyrox_gp import RBF, OILMMGPPrior, OILMMKernel, oilmm_factor
        >>> X = jnp.linspace(0.0, 1.0, 6)[:, None]
        >>> W = jnp.array([[0.6], [0.8]])
        >>> Y = jnp.stack([jnp.sin(4 * X[:, 0]), jnp.cos(4 * X[:, 0])], -1)
        >>> def model():
        ...     noise = numpyro.sample("noise_var", dist.LogNormal(-3.0, 1.0))
        ...     prior = OILMMGPPrior(OILMMKernel(kernels=(RBF(),), mixing=W), X)
        ...     oilmm_factor("y", prior, Y, noise)
        >>> trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace()
        >>> sorted(trace)
        ['RBF.lengthscale', 'RBF.variance', 'noise_var', 'y']
    """
    numpyro.factor(name, prior.log_marginal(Y, noise_var))
