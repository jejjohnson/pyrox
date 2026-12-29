"""Pathwise GP posterior samplers via Matheron's rule.

Provides callable posterior function draws for exact and sparse GP
surfaces. Each sampled path can be evaluated repeatedly at arbitrary
inputs without refactorizing a test-set covariance.

The zero-mean prior path is drawn via the shared random-Fourier-feature
primitives in `pyrox_gp._basis._rff` (`draw_rff_cosine_basis` /
`evaluate_rff_cosine_paths`); this module then adds the posterior
correction and the optional prior mean.

Scope: every kernel whose frozen (kernellib) counterpart has a spectral
sampler, which is `pyrox_gp.RBF`, `pyrox_gp.Matern` and
`pyrox_gp.RationalQuadratic` (isotropic or ARD), the same kernellib kernels,
and scaled kernels and sums of them. Any other kernel needs ``features=``, a
kernellib feature map for the prior path, and raises `NotImplementedError`
without one. Point-inducing `SparseGPPrior` only.
Inducing-feature priors (`pyrox_gp.FourierInducingFeatures`,
`pyrox_gp.SphericalHarmonicInducingFeatures`,
`pyrox_gp.LaplacianInducingFeatures`) are not yet covered —
`DecoupledPathwiseSampler` raises on construction when
``prior.Z is None`` so the limitation surfaces before a long sample
loop.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from gaussx_infer import unwhiten
from gaussx_linalg import cholesky, solve_rows
from jaxtyping import Array, Float
from kernellib import AbstractFeatureMap

from pyrox_gp._basis._rff import (
    draw_rff_cosine_basis,
    evaluate_rff_cosine_paths,
)
from pyrox_gp._guides import WhitenedGuide
from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._masks import keep_observed, noise_shift
from pyrox_gp._models import ConditionedGP
from pyrox_gp._protocols import Guide, Kernel
from pyrox_gp._sparse import SparseGPPrior


def _cast_kernel(kernel: Kernel, dtype: jnp.dtype) -> Kernel:
    """The frozen kernel with its hyperparameters in the data's dtype.

    The correction term ``K(x_*, X_corr)`` then stays in the dtype of the RFF
    draw, whose variance and lengthscale kernellib casts the same way.
    """
    return jax.tree.map(
        lambda leaf: (
            jnp.asarray(leaf, dtype=dtype) if eqx.is_inexact_array(leaf) else leaf
        ),
        kernel,
    )


def _broadcast_mean(
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None,
    X: Float[Array, "N D"],
) -> Float[Array, " N"]:
    """Evaluate the deterministic mean function or return zeros."""
    if mean_fn is None:
        return jnp.zeros(X.shape[0], dtype=X.dtype)
    return mean_fn(X)


class _PriorDraw(NamedTuple):
    """The random part of a zero-mean prior path, as `PathwiseFunction` keeps it."""

    feature_weights: Float[Array, "S R"]
    omega: Float[Array, "S D F"] | None = None
    phase: Float[Array, "S F"] | None = None
    variance: Float[Array, ""] | None = None
    lengthscale: Float[Array, ""] | None = None
    feature_map: AbstractFeatureMap | None = None


def _draw_prior(
    kernel: Kernel,
    key: Array,
    X: Float[Array, "N D"],
    *,
    n_paths: int,
    n_features: int,
    features: AbstractFeatureMap | None,
) -> _PriorDraw:
    """Prior paths of ``kernel``: random cosines, or ``features`` fitted to it."""
    if features is not None:
        if features.is_fitted:
            raise ValueError(
                "features= takes a map that is not fitted: the sampler fits it to "
                "the model's kernel, and landmarks or draws of an earlier fit "
                "would be lost."
            )
        fitted = features.fit(kernel, X)
        width = jax.eval_shape(fitted, X).shape[1]
        weights = jax.random.normal(key, (n_paths, width), dtype=X.dtype)
        return _PriorDraw(feature_weights=weights, feature_map=fitted)
    try:
        variance, lengthscale, omega, phase, weights = draw_rff_cosine_basis(
            kernel,
            key,
            n_paths=n_paths,
            n_features=n_features,
            in_features=X.shape[1],
            dtype=X.dtype,
        )
    except NotImplementedError as error:
        raise NotImplementedError(
            f"{error} A pathwise draw takes any kernel with `features=`, a "
            "kernellib feature map that suits it, such as "
            "kernellib.PeriodicFeatures for a season."
        ) from error
    return _PriorDraw(weights, omega, phase, variance, lengthscale)


def _evaluate_prior(
    draw: _PriorDraw | PathwiseFunction, X: Float[Array, "N D"]
) -> Float[Array, "S N"]:
    if draw.feature_map is not None:
        # f̃(x) = φ(x)ᵀ w, one basis for all paths
        return einx.dot("n r, s r -> s n", draw.feature_map(X), draw.feature_weights)
    assert draw.variance is not None and draw.lengthscale is not None
    assert draw.omega is not None and draw.phase is not None
    return evaluate_rff_cosine_paths(
        X,
        variance=draw.variance,
        lengthscale=draw.lengthscale,
        omega=draw.omega,
        phase=draw.phase,
        weights=draw.feature_weights,
    )


class PathwiseFunction(eqx.Module):
    """Callable posterior function draw(s) produced by a pathwise sampler.

    Carries the random-feature prior basis (``omega``, ``phase``,
    ``feature_weights``) and the posterior correction weights evaluated
    against either the training inputs (exact) or the inducing inputs
    (sparse). Calling the instance on test points ``X_star`` evaluates

    $$
    f_{\\text{post}}(x_*) =
        \\tilde{f}(x_*)
        + K(x_*,\\, X_{\\mathrm{corr}})\\,\\alpha
        + \\mu(x_*),
    $$

    where $\\tilde f$ is the stored prior draw, from random cosines or, when
    the sampler was given ``features=``, from the fitted ``feature_map``, and
    $X_{\\mathrm{corr}}$ is either the training set (exact) or
    the inducing set (sparse).

    The kernel enters only as a frozen kernellib kernel, a
    ``(X1, X2) -> K`` callable with the sample-time hyperparameters baked in, so
    repeated evaluations stay consistent with the original RFF draw
    even for Pattern B/C kernels that register hyperparameter priors.

    Examples:
        >>> prior = GPPrior(kernel=RBF(), X=X)
        >>> posterior = prior.condition(y, noise_var=jnp.array(0.05))
        >>> sampler = PathwiseSampler(posterior, n_features=512)
        >>> paths = sampler.sample_paths(key, n_paths=8)
        >>> samples = paths(X_star)

    Examples:
        >>> sparse_prior = SparseGPPrior(kernel=RBF(), Z=Z)
        >>> guide = FullRankGuide.init(Z.shape[0])
        >>> paths = DecoupledPathwiseSampler(sparse_prior, guide).sample_paths(key)
        >>> thompson_values = paths(X_candidates)
    """

    kernel_fn: Callable[
        [Float[Array, "N1 D"], Float[Array, "N2 D"]], Float[Array, "N1 N2"]
    ]
    correction_points: Float[Array, "R D"]
    correction_weights: Float[Array, "S R"]
    omega: Float[Array, "S D F"] | None
    phase: Float[Array, "S F"] | None
    feature_weights: Float[Array, "S R_f"]
    variance: Float[Array, ""] | None
    lengthscale: Float[Array, ""] | None
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None = None
    feature_map: AbstractFeatureMap | None = None

    def __call__(self, X_star: Float[Array, "N D"]) -> Float[Array, "S N"]:
        """Evaluate the sampled function(s) at arbitrary inputs ``X_star``."""
        prior = _evaluate_prior(self, X_star)
        K_cross = self.kernel_fn(X_star, self.correction_points)
        # Matheron correction: contract the correction-point axis r,
        # broadcasting over sample paths s → (S, N).
        update = einx.dot("n r, s r -> s n", K_cross, self.correction_weights)
        mean = _broadcast_mean(self.mean_fn, X_star)
        return prior + update + mean[None, :]


class PathwiseSampler(eqx.Module):
    """Exact-GP pathwise posterior sampler using Matheron's rule.

    Given a `ConditionedGP`, draws a zero-mean RFF prior path
    ``f_tilde`` and an iid noise draw ``eps_tilde`` at the training
    inputs, forms the residual ``y - mu(X) - f_tilde(X) - eps_tilde``,
    solves it against the cached noisy operator ``K + (jitter + sigma^2)I``,
    and stores the result as posterior correction weights. The returned
    `PathwiseFunction` is callable at any ``X_*`` in
    $\\mathcal{O}(N_* \\cdot F \\cdot D + N_* \\cdot N)$ per path,
    where ``N`` is the number of training (correction) points: the RFF
    prior term recomputes features over ``X_*`` each call
    (``N_* · F · D``), and the correction term forms a fresh
    ``K(X_*, X)`` block (``N_* · N``).

    The correction solve uses the prior's ``solver``, the strategy that
    built the cached solve in `GPPrior.condition`, so a
    ``GPPrior(matrix_free=True)`` with an iterative solver never forms
    $K_{XX}$. Its tolerance is that solver's own ``rtol`` and ``atol``
    (``1e-6`` each for `pyrox_gp.preconditioned_cg_solver`); the residual
    of an iterative solve enters every path as an error that does not
    shrink with the number of paths. A prior without a ``solver`` keeps
    gaussx's structural dispatch, a dense Cholesky solve.

    ``features`` takes any kernellib feature map for the prior path: a season
    (`kernellib.PeriodicFeatures`), a globe
    (`kernellib.SphericalHarmonicFeatures`), a product
    (`kernellib.KroneckerFeatures`). The sampler fits it to the model's own
    kernel, so pass a map that is not fitted. ``n_features`` then has no effect.
    Three things to know:

    * All paths share the map and have their own weights, so the error of a
      random map does not average out over the paths.
    * A `kernellib.NystromFeatures` map has no variance away from its
      landmarks, and the paths are too narrow there.
    * The map is fitted on the training inputs. One that holds in a box, such as
      `kernellib.LaplaceEigenfunctionFeatures`, needs a box that also contains
      the places where the paths will be evaluated.

    Examples:
        >>> posterior = GPPrior(kernel=RBF(), X=X).condition(y, jnp.array(0.05))
        >>> sampler = PathwiseSampler(posterior, n_features=512)
        >>> paths = sampler.sample_paths(key, n_paths=32)
        >>> draws = paths(X_star)

    Examples:
        >>> sampler = PathwiseSampler(posterior, n_features=1024)
        >>> thompson = sampler.sample_paths(key, n_paths=1)
        >>> values = thompson(X_candidates)

    Examples:
        >>> season = kernellib.PeriodicFeatures(12)
        >>> draws = PathwiseSampler(posterior, features=season)(key, days, n_paths=50)
    """

    conditioned_gp: ConditionedGP
    n_features: int = eqx.field(static=True, default=512)
    features: AbstractFeatureMap | None = None

    def sample_paths(self, key: Array, n_paths: int = 1) -> PathwiseFunction:
        """Sample callable posterior paths.

        ``key`` is split into three subkeys: one for the prior path,
        one for the iid training-noise draw, and one reserved for
        future extensions.
        """
        rff_key, noise_key, _reserved = jax.random.split(key, 3)

        X = self.conditioned_gp.prior.X
        kernel = self.conditioned_gp.prior.kernel
        # Reuse the kernel GPPrior.condition froze under its kernel context.
        # For Pattern B/C kernels the cached operator was built with these
        # exact values; resampling here would put the RFF basis in a
        # different posterior than the cached training solve. A kernel
        # with no plain counterpart goes through as it is, and kernellib
        # reports it as unsupported.
        frozen = self.conditioned_gp.frozen_kernel
        if frozen is not None:
            kernel = _cast_kernel(frozen, X.dtype)
        elif self.features is not None:
            raise NotImplementedError(
                f"{type(kernel).__name__} has no plain kernellib counterpart that "
                "a feature map could be fitted to."
            )
        prior_draw = _draw_prior(
            kernel,
            rff_key,
            X,
            n_paths=n_paths,
            n_features=self.n_features,
            features=self.features,
        )

        if prior_draw.feature_map is not None:
            prior_train = _evaluate_prior(prior_draw, X)
        else:
            # One path at a time: all of them at once need S · N · F numbers,
            # 12 GB for 100 paths with 1,024 features at 15,000 inputs.
            def at_train(
                basis: tuple[
                    Float[Array, "D F"], Float[Array, " F"], Float[Array, " F"]
                ],
            ) -> Float[Array, " N"]:
                omega_s, phase_s, weights_s = basis
                one = prior_draw._replace(
                    omega=omega_s[None],
                    phase=phase_s[None],
                    feature_weights=weights_s[None],
                )
                return _evaluate_prior(one, X)[0]

            prior_train = jax.lax.map(
                jax.checkpoint(at_train),
                (prior_draw.omega, prior_draw.phase, prior_draw.feature_weights),
            )
        mean_train = _broadcast_mean(self.conditioned_gp.prior.mean_fn, X)
        # Matheron requires Cov(eps_tilde) to match the diagonal added to
        # the cached operator. _noisy_operator uses (noise_var + jitter) I,
        # so eps_tilde must have the same variance — otherwise the
        # correction solve is inconsistent and paths are under-dispersed
        # (pronounced when jitter is bumped up for stability).
        noise_var = jnp.asarray(self.conditioned_gp.noise_var, dtype=X.dtype)
        eps_var = noise_shift(
            self.conditioned_gp.prior.jitter,
            kernel.diag(X),
            noise_var,
            self.conditioned_gp.mask,
        )
        noise = jnp.sqrt(eps_var) * jax.random.normal(
            noise_key, shape=(n_paths, X.shape[0]), dtype=X.dtype
        )
        residual = (
            self.conditioned_gp.y[None, :] - (mean_train[None, :] + prior_train) - noise
        )
        # Per-path Matheron correction weights alpha = (K + eps I)^{-1} r,
        # with the solver that produced the cache, so a matrix-free prior
        # never forms K (pyrox#558); None keeps gaussx's structural dispatch.
        # The preconditioner depends on the operator only, so under the vmap
        # over paths it is built once for the batch.
        prior = self.conditioned_gp.prior
        # a missing reading corrects nothing
        residual = keep_observed(residual, self.conditioned_gp.mask)
        correction_weights = solve_rows(
            self.conditioned_gp.operator,
            residual,
            solver=None if prior.solver is None else prior.solver_strategy(),
        )
        return PathwiseFunction(
            kernel_fn=kernel,
            correction_points=X,
            correction_weights=correction_weights,
            mean_fn=self.conditioned_gp.prior.mean_fn,
            **prior_draw._asdict(),
        )

    def __call__(
        self,
        key: Array,
        X_star: Float[Array, "N D"],
        n_paths: int = 1,
    ) -> Float[Array, "S N"]:
        """Convenience wrapper for ``sample_paths(key, n_paths)(X_star)``."""
        return self.sample_paths(key, n_paths=n_paths)(X_star)


def _require_inducing_points(prior: SparseGPPrior, name: str) -> None:
    if prior.Z is None:
        raise ValueError(
            f"{name} currently requires a point-inducing "
            "SparseGPPrior constructed with `Z=...`. Inducing-feature "
            "priors (FourierInducingFeatures, SphericalHarmonicInducingFeatures, "
            "LaplacianInducingFeatures) are not yet supported."
        )


def _decoupled_paths(
    prior: SparseGPPrior,
    guide_samples: Float[Array, "S M"],
    *,
    whitened: bool,
    prior_key: Array,
    jitter_key: Array,
    n_features: int,
    features: AbstractFeatureMap | None,
) -> PathwiseFunction:
    """One path for each draw of the guide, prior path plus inducing update.

    The prior draw and the $K_{zz}$ assembly share a single
    kernel context so kernels with hyperparameter priors
    (Pattern B / C) sample every hyperparameter once.

    The Matheron correction needs ``Cov(u_tilde) = K_{zz} + \
    \\text{jitter}\\,I`` so it matches the operator that the
    correction is solved against. The bare prior draw at ``Z``
    produces only the ``K_{zz}`` part; we add an iid Gaussian
    with variance ``jitter`` per inducing index to close the gap —
    without this, paths are under-dispersed when jitter is bumped
    up for stability.
    """
    Z = prior.Z
    assert Z is not None  # _require_inducing_points
    with composite_call_context(prior.kernel):
        kernel = _cast_kernel(freeze_kernel(prior.kernel), Z.dtype)
        prior_draw = _draw_prior(
            kernel,
            prior_key,
            Z,
            n_paths=guide_samples.shape[0],
            n_features=n_features,
            features=features,
        )
        prior_inducing = _evaluate_prior(prior_draw, Z)
        inducing_op = prior.inducing_operator()

    # See docstring: u_tilde must have covariance K_zz + jitter I.
    jitter = resolve_jitter(prior.jitter, kernel.diag(Z))
    prior_inducing = prior_inducing + jnp.sqrt(jitter) * jax.random.normal(
        jitter_key, shape=prior_inducing.shape, dtype=Z.dtype
    )
    if whitened:
        inducing_chol = cholesky(inducing_op)
        inducing_samples = jax.vmap(lambda sample: unwhiten(sample, inducing_chol))(
            guide_samples
        )
    else:
        inducing_samples = guide_samples

    # Per-path Matheron correction weights, with the prior's solver and
    # preconditioner (None keeps gaussx's structural dispatch).
    correction_weights = solve_rows(
        inducing_op,
        inducing_samples - prior_inducing,
        solver=None if prior.solver is None else prior.solver_strategy(),
    )
    return PathwiseFunction(
        kernel_fn=kernel,
        correction_points=Z,
        correction_weights=correction_weights,
        mean_fn=prior.mean_fn,
        **prior_draw._asdict(),
    )


class DecoupledPathwiseSampler(eqx.Module):
    """Sparse/decoupled pathwise sampler with RFF prior + inducing update.

    The prior draw uses random features while the correction is represented in
    the inducing-point basis, so each sampled path stays callable at arbitrary
    inputs after a one-time inducing solve.

    Supported for point-inducing `SparseGPPrior` (``Z=...``);
    inducing-feature priors (``inducing=...``) are rejected at
    construction with a clear error.

    Handles `WhitenedGuide` automatically: whitened guide draws
    ``v ~ q(v)`` are unwhitened to inducing values ``u = L_ZZ v`` via
    `gaussx_infer.unwhiten` before forming the inducing-space residual.

    The inducing-space correction solve uses the prior's ``solver``
    (structural dispatch when it is ``None``); the Cholesky factor for
    unwhitening stays, since it is only inducing × inducing.

    ``features`` takes any kernellib feature map for the prior path: a season
    (`kernellib.PeriodicFeatures`), a globe
    (`kernellib.SphericalHarmonicFeatures`), a product
    (`kernellib.KroneckerFeatures`). The sampler fits it to the model's own
    kernel, so pass a map that is not fitted. ``n_features`` then has no effect.
    Three things to know:

    * All paths share the map and have their own weights, so the error of a
      random map does not average out over the paths.
    * A `kernellib.NystromFeatures` map has no variance away from its
      landmarks, and the paths are too narrow there.
    * The map is fitted on the inducing inputs. One that holds in a box, such as
      `kernellib.LaplaceEigenfunctionFeatures`, needs a box that also contains
      the places where the paths will be evaluated.

    Examples:
        >>> prior = SparseGPPrior(kernel=RBF(), Z=Z)
        >>> guide = FullRankGuide.init(Z.shape[0])
        >>> sampler = DecoupledPathwiseSampler(prior, guide, n_features=512)
        >>> paths = sampler.sample_paths(key, n_paths=16)
        >>> draws = paths(X_star)
    """

    prior: SparseGPPrior
    guide: Guide
    n_features: int = eqx.field(static=True, default=512)
    features: AbstractFeatureMap | None = None

    def __check_init__(self) -> None:
        _require_inducing_points(self.prior, type(self).__name__)

    def sample_paths(self, key: Array, n_paths: int = 1) -> PathwiseFunction:
        """Sample callable sparse posterior paths.

        ``key`` is split into three subkeys: one for the prior path, one
        for ``n_paths`` independent guide draws, and one for the
        jitter-augmentation of the prior inducing draw.
        """
        rff_key, guide_key, jitter_key = jax.random.split(key, 3)
        guide_keys = jax.random.split(guide_key, n_paths)
        return _decoupled_paths(
            self.prior,
            jax.vmap(self.guide.sample)(guide_keys),
            whitened=isinstance(self.guide, WhitenedGuide),
            prior_key=rff_key,
            jitter_key=jitter_key,
            n_features=self.n_features,
            features=self.features,
        )

    def __call__(
        self,
        key: Array,
        X_star: Float[Array, "N D"],
        n_paths: int = 1,
    ) -> Float[Array, "S N"]:
        """Convenience wrapper for ``sample_paths(key, n_paths)(X_star)``."""
        return self.sample_paths(key, n_paths=n_paths)(X_star)
