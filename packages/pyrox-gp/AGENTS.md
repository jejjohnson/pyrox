# pyrox-gp (`pyrox_gp`) — agent rules

Gaussian-process building blocks on the pyrox bridge: kernels with priors,
guides, likelihoods, exact / sparse / multi-output / warped GPs,
non-Gaussian inference and pathwise sampling. The root
[`AGENTS.md`](../../AGENTS.md) applies too.

## Public layout

One flat facade, `pyrox_gp` (`__init__.py` re-exports; implementation in
private `_*.py` modules, grouped by concept in `docs/capabilities.md`):

| Concept | Module | Exemplar |
|---|---|---|
| Protocols | `_protocols.py` (`Kernel` = `kernellib.AbstractKernel`; `Guide`, `Likelihood` re-exported from `pyrox.likelihoods`) | — |
| Kernels | `_kernels.py` (`_ParameterizedKernel(Parameterized, Kernel)`) | `RBF`; `Matern` for a static structural field |
| Exact GP | `_models.py` (`GPPrior`, `ConditionedGP`, `gp_factor`, `gp_sample`) | — |
| Grid with holes | `_grid.py` (one kernel per axis and a mask, over `gaussx_linalg.MaskedOperator` of a `Kronecker`) | `KroneckerGPPrior` |
| A few neighbours | `_vecchia.py` (over `gaussx_linalg.vecchia_factors`) | `VecchiaGPPrior` |
| One GP per window of a map | `_local.py` (padded seats, the exact solve per window through gaussx, no joint distribution) | `LocalGP`, `Windows` |
| Deep GPs | `_deep.py` (layers of whitened weights over `SparseGPPrior` or functax's random features; samples or sigma points between them; whole functions through `_pathwise.py`) | `DeepGP`, `InducingLayer` |
| Derivative observations | `_derivative.py` (over `kernellib.derivative_inputs` rows) | `DerivativeIndexed` |
| Guides | `_guides.py` | `FullRankGuide`, `WhitenedGuide`, `NaturalGuide` |
| Likelihoods | `_likelihoods.py`, `_warped.py` | `PoissonLikelihood`, `StudentTLikelihood`, `WarpedGaussianLikelihood` |
| SVGP inference | `_inference.py` (`svgp_elbo`, `svgp_factor`, `ConjugateVI`) | — |
| Non-Gaussian inference | `_inference_nongauss.py`, `_site_priors.py`; the loops are `pyrox_gauss._site_loop` | `LaplaceInference` |
| Sparse / inducing | `_sparse.py`, `_inducing.py`, `_inducing_waves.py`, `_inducing_init.py`, `_preconditioned.py` | `FourierInducingFeatures` |
| Multi-output | `_multi_output.py`, `_multi_output_models.py` | `ICMKernel`, `MultiOutputGPPrior` |
| Mixed outputs over any prior | `_orthogonal_mixing.py` (an orthonormal mixing in front of any priors with `log_marginal` and `condition`; `OILMMGPPrior` shares its complement term) | `OrthogonalMixingGPPrior` |
| Warped readings | `_warped_gp.py` (a flowjax bijection in front of any prior with `log_marginal` and `condition`; the pull-back is `warp_to_base`) | `WarpedGPPrior` |
| Latent factor | `_latent_factor.py`, `_latent_factor_models.py`, `_latent_init.py` | — |
| Pathwise | `_pathwise.py` | `PathwiseSampler` |
| Uncertain inputs | `_uncertain.py` (moved from gaussx; the Ψ statistics from `integrix.expect.kernel_expectations`) | `uncertain_gp_predict` |
| Hidden inputs | `_latent_inputs.py` (the GP-LVM with the inducing values integrated out, and `gplvm_elbo` for batches over `mo_svgp_elbo`; a new prior on the inputs is a module with `divergence(latents)`) | `BayesianGPLVM` |
| Shared helpers (private) | `_context.py` (deprecated aliases of `pyrox._core.call_context` and `call_contexts`), `_basis/` (RFF draws; the private `_isotropic_spectral_density`; deprecated re-exports of the `functax.basis` family modules), `_kernel_operator.py` (`KernelOperator`, `freeze_kernel`, `try_freeze_kernel`, and `composite_call_context` for a kernel that may be a sum or product) | — |

The Markov / state-space track (`MarkovGPPrior`, the SDE kernels, the Markov non-Gaussian and sparse strategies, `NormalizingKalmanPrior`) lives in pyrox-ssm. `__init__.py`'s `__getattr__` raises an `ImportError` naming the `pyrox_ssm` home of each old name (`_MOVED_TO_SSM`; `tests/gp/test_moved_names.py`); pyrox-gp cannot re-export it, since pyrox-ssm is a sibling.

## Contracts

- **Kernels** subclass `_ParameterizedKernel`: a `pyrox_name` field with a
  fixed default (two instances with the same name collide in one trace, so siblings need distinct names),
  `init_*` floats, `setup()` registering positive params, a `@pyrox_method
  __call__` that calls `kernellib.functional`, a `diag` override for
  non-stationary kernels, and `_frozen_cls` / `_frozen_params` /
  `_frozen_static` so `frozen()` returns the kernellib kernel (the
  matrix-free path, `init_inducing` and `_basis` need it). Kernel math
  belongs in kernellib.
- **The kernel context.** Evaluate a kernel more than once per model call
  (Gram + `diag`, several blocks, several latents) only inside
  `with call_context(kernel):` / `call_contexts(kernels)` (from `pyrox._core`), so its
  hyperparameters are drawn once (`tests/gp/test_models.py`).
- **Guides** subclass `Guide` (`sample(key)`, `log_prob(f)`); `svgp_elbo`
  also needs `predict(K_xz, K_zz_op, K_xx_diag)` and
  `kl_divergence(prior_cov_op)`. Build with `@classmethod init(num_inducing,
  *, …)`; take `solver: AbstractSolverStrategy | None` and resolve it with
  `_resolve_solver`; do the linear algebra with gaussx
  (`gaussian_kl`, `whitened_svgp_predict`, `safe_cholesky`).
- **Likelihoods** of a family gaussx has subclass `_likelihoods._GPObservation`
  (a `pyrox.likelihoods.AbstractObservation` and a `Likelihood`): `build(y,
  theta, data)` returns the gaussx likelihood, inputs arrive in
  `data["X"]`, and the base gives `log_prob(f, y, X=None)` summed over points.
  Multi-latent ones set `latent_dim` (a property or a defaulted static field)
  and map their `(N, latent_dim)` latents to gaussx's layout in
  `_gaussx_latents`. `DistLikelihood` is the core
  `pyrox.likelihoods.DistLikelihood`: its `build` returns the arguments of
  `gaussx_infer.CallableLikelihood`, which `_likelihoods._gaussx_likelihood` wraps.
  Any other likelihood subclasses `Likelihood`. The
  inference code calls `build` on one site (`_site_log_prob`) for an
  `AbstractObservation` and `log_prob` otherwise; trainable parts are child
  modules. Only `GaussianLikelihood` (dispatched on the core
  `pyrox.likelihoods.GaussianLikelihood`, which it subclasses) gets the
  closed-form ELBO paths.
- **Inducing features** satisfy the `InducingFeatures` protocol
  (`num_features`, `K_uu(kernel, *, jitter)`, `k_ux(x, kernel)`); `K_uu`
  is an `lx.DiagonalLinearOperator` when the features are orthogonal
  (Fourier, spherical-harmonic, Laplacian), with the jitter folded in by
  `_diagonal_with_jitter`, and otherwise a PSD-tagged operator (Slepian, `LowRankUpdate` for the waves on an interval, `Kronecker` for a product);
  never `+ jnp.eye` on a diagonal one.
- **Inference strategies** are `eqx.Module`s with static configuration that
  satisfy `_NonGaussStrategy.fit(prior, likelihood, y)` (plus a keyword
  `key` for a stochastic log-determinant) and return a
  `ConditionedNonGaussGP` built on a `gaussx_infer.SitePosterior`; reuse the
  helpers in `_inference_nongauss.py` (`_strategy_solver`, `_fitted_kernel`,
  `_per_point_grad_hess`, `_log_prob_per_point_factory`, …). The fit
  resolves the kernel once (`_fitted_kernel`, inside its `call_context`),
  and `predict` reuses it, so a kernel with priors is drawn once per fit.
- **Multi-output kernels** join the closed union `MultiOutputKernel` and
  `_latent_kernels` in `_multi_output_models.py`; distinct latent kernels
  need distinct `pyrox_name`s (`RBF(pyrox_name=f"RBF_q{q}")`).
- **Linear algebra** goes through gaussx with the model's `solver`
  (default `DenseSolver()`); Grams are `lx.MatrixLinearOperator(K,
  lx.positive_semidefinite_tag)` with jitter on the diagonal.
- **Newton loops** run on argminax (`laplace_mode_covariance` for
  `LaplaceInference` and `GaussNewtonInference`) and optimistix
  (`optx.LBFGS` for `QuasiNewtonInference`), so those fits trace; their
  `n_iter` and `converged` are arrays (`tests/gp/test_inference_nongauss_argminax.py`).
  Laplace and Gauss-Newton pass the composed solver and the prior's operator
  to `laplace_mode_covariance`, so they accept a matrix-free prior; only
  quasi-Newton rejects one (`tests/gp/test_inference_nongauss_solvers.py`).
- **Cavity loops** (`PosteriorLinearization`, `ExpectationPropagation`) run on
  `argminax.solve.site_fixed_point` over `gaussx_infer.site_posterior`, with the
  evidence from `gaussx_infer.site_log_evidence`. Their `solver`, `preconditioner`
  and `logdet` fall back field by field to the prior's (`_strategy_solver`).
  Their marginal variances, and `q_var` of every fit, are exact or the
  stochastic estimate of `gaussx_infer.SitePosterior.variance_and_error`
  (`_MarginalVariance`, one key per fit, clamped for the cavities;
  `tests/gp/test_inference_nongauss_sites.py`,
  `tests/gp/test_inference_nongauss_stochastic.py`).
- **Optional dependencies**: `flows` (`gauss_flows_maps` and `gauss_flows_models`; tests use
  `pytest.importorskip("gauss_flows_maps")`).

## Docs

Every public name gets a `::: pyrox_gp.Name` entry in `docs/api/gp.md`
(the multi-output model entry points are still missing there).

## Tests

- `uv run pytest --no-cov packages/pyrox-gp/tests -m "not slow"`.
- `tests/gp/` and `tests/basis/`; module-level data builders rather than
  fixtures; `handlers.seed(rng_seed=0)` around kernels with priors.
- Compare against dense references (`jnp.linalg` / numpyro
  `MultivariateNormal` on the materialised Gram, `kernellib.functional` for
  kernels); `atol` 1e-5 / 1e-6 typical, 1e-10–1e-12 for exact-equivalence
  checks under x64.
- Mark convergence / NUTS / SVI tests `slow`, and keep one unmarked smoke
  test per feature.
