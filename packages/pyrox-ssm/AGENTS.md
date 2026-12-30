# pyrox-ssm (`pyrox_ssm`) — agent rules

State-space models as NumPyro models: temporal GPs and Gaussian state-space models whose inference recurses in time. The root [`AGENTS.md`](../../AGENTS.md) applies too.

## Public layout

One facade, `pyrox_ssm` (`__init__.py` re-exports; implementation in private `_*.py` modules), plus `pyrox_ssm.flows` behind the `[flows]` extra and `pyrox_ssm.ensemble` behind the `[ensemble]` extra. The Markov-GP track moved here from pyrox-gp with every name and signature unchanged; the old `pyrox_gp` names raise an `ImportError` naming their `pyrox_ssm` home.

| Concept | Module | Names |
|---|---|---|
| Linear-Gaussian SSM (the one `gaussx_infer.kalman_filter` call site of the core package) | `_lgssm.py` | `LinearGaussianSSMPrior`, `ConditionedLinearGaussianSSM`, `lgssm_factor` |
| Nonlinear SSM (moment-matched `gaussx_infer.nonlinear_kalman_filter`: EKF, UKF, CKF, Gauss-Hermite, Monte Carlo) | `_nonlinear.py` | `NonlinearGaussianSSMPrior`, `ConditionedNonlinearGaussianSSM`, `nonlinear_ssm_factor` |
| Markov GP (Kalman filter, RTS smoother) | `_markov.py` | `MarkovGPPrior`, `ConditionedMarkovGP`, `markov_gp_factor`, `markov_gp_sample`, `markov_gp_from_innovations`, `markov_gp_innovations_sample` |
| Markov GP observed through window averages (one running integral per sensor, Bryson-Frazier smoother) | `_windows.py` | `WindowedMarkovGPPrior`, `ConditionedWindowedMarkovGP`, `windowed_markov_gp_factor` |
| Sparse Markov GP | `_sparse_markov.py` | `SparseMarkovGPPrior`, `ConditionedSparseMarkovGP`, `sparse_markov_elbo`, `sparse_markov_factor` |
| Sparse Markov GP on inducing states (block-tridiagonal posterior, any likelihood) | `_inducing_states.py` | `InducingStatesPrior`, `ConditionedInducingStates`, `inducing_states_factor` |
| Non-Gaussian likelihoods | `_inference_nongauss_markov.py`; the loops are `pyrox_gauss._site_loop` | `LaplaceMarkovInference`, `GaussNewtonMarkovInference`, `PosteriorLinearizationMarkov`, `ExpectationPropagationMarkov`, `ConditionedNonGaussMarkovGP`, `markov_laplace_factor`, `markov_implicit_adjoint` |
| Markov GP with a second one for its log noise variance (two alternating smoothers, mean-field bound) | `_noisy.py` | `NoisyMarkovGPPrior`, `ConditionedNoisyMarkovGP`, `noisy_markov_gp_factor` |
| Ragged sites (padding + observation mask, one prior over the padded sites) | `_sites.py` | `pad_sites`, `MarkovGPSitesPrior`, `ConditionedMarkovGPSites`, `markov_gp_sites_factor`, `noncentred_log_normal` |
| Shared GP plus one GP per site on a merged grid (block-diagonal LGSSM) | `_hierarchical.py` | `SharedPlusSiteMarkovGPPrior`, `ConditionedSharedPlusSiteMarkovGP`, `shared_plus_site_factor` |
| Outputs that are known mixes of independent Markov GPs (block-diagonal LGSSM, time-varying rows) | `_weighted.py` | `WeightedMarkovGPPrior`, `ConditionedWeightedMarkovGP`, `weighted_markov_gp_factor` |
| Mean function driven by a known input through the kernel's drift | `_forcing.py` | `ForcedMean` |
| Space × time maps: a product kernel filtered in time on spatial features (one block of state per feature, the lost variance added back) | `_space_time.py` | `SpaceTimeMarkovGPPrior`, `ConditionedSpaceTimeMarkovGP`, `PlaceFeatures`, `space_time_markov_gp_factor` |
| Per-site numerics (private) | `_markov_sites.py` | `as_gaussx_likelihood`, `_cavity_site_derivatives`, `_check_scalar_latent`, `_require_gauss_hermite` |
| Normalizing Kalman filter (`[flows]`) | `flows/_markov_flow.py` | `pyrox_ssm.flows.NormalizingKalmanPrior`, `ConditionedNormalizingKalman`, `normalizing_kalman_factor` |
| Ensemble Kalman log likelihood of a filterax run (`[ensemble]`) | `ensemble.py` | `pyrox_ssm.ensemble.ensemble_factor` |
| Particle filter log-evidence of a filterax state-space model (`[ensemble]`) | `particle.py` | `pyrox_ssm.particle.particle_factor` |
| SDE kernels (re-exported from gaussx) | `__init__.py` | `SDEKernel`, `SDEParams`, `MaternSDE`, `SumSDE`, `ProductSDE`, … |

## Contracts

- **Every `Conditioned…` result has `sample`**, joint draws whose moments match `predict` (`tests/test_ssm_sample_fits.py`); `ConditionedSpaceTimeMarkovGP`'s draws leave out the variance its features lose. Draws at the training grid and the merged test grid go through `_markov._sample_latent_paths`.

- **Never import pyrox-gp, pyrox-lgm or pyrox-nn** (`tests/test_ssm_import_guard.py`: an AST scan plus a subprocess import check). Shared code lives in `pyrox` or gaussx. Likelihoods are any `pyrox.likelihoods.Likelihood` or `pyrox.likelihoods.AbstractObservation` and the sparse guides any `pyrox.likelihoods.Guide` with `predict(K_xz, K_zz_op, K_xx_diag)` and `kl_divergence(prior_cov_op)`, so callers pass pyrox-gp's likelihoods and guides unchanged.
- **Linear algebra goes through gaussx** (`kalman_filter`, `rts_smoother`, Gaussian densities); never `jnp.linalg` on a covariance.
- **Per-site likelihood numerics** go through `_markov_sites.as_gaussx_likelihood` and gaussx (`site_derivatives`, `expected_log_likelihood`): it wraps the `(log_density, data)` pair that `pyrox.likelihoods.DistLikelihood.build` returns into a `gaussx_infer.CallableLikelihood`, calls `build` on one site for any other `AbstractObservation` and `log_prob` on one point for any other `Likelihood`; a check pyrox-gp also needs is copied into `_markov_sites.py`, never imported.
- **`pyrox_ssm.flows` needs the `[flows]` extra**: importing it needs `flowjax`. `gauss_flows_maps` only supplies warps; the warp numerics are in `pyrox_gauss._warp`, shared with pyrox-gp. `pyrox_ssm` itself never imports `flows`.
- **`pyrox_ssm.ensemble` needs the `[ensemble]` extra** (filterax). It and `pyrox_ssm.particle` are the only modules that import filterax, and `pyrox_ssm` itself never imports either, so `import pyrox_ssm` works without filterax (`tests/test_ssm_import_guard.py`). The root `dev` group installs `pyrox-ssm[ensemble]`, so its tests run in CI.

## Docs and tests

- Every public name gets a `::: pyrox_ssm.Name` entry in `docs/api/ssm.md`; the notebooks live in `docs/notebooks/06_state_space/`, and the ones on nonlinear and ensemble models in `docs/notebooks/ssm/`.
- `uv run pytest --no-cov packages/pyrox-ssm/tests`.
- `tests/test_ssm_public_api.py` checks every `__all__` name exists and none is duplicated; `tests/test_ssm_docstrings.py` rejects Sphinx markup in the source.
- The tests import nothing from pyrox-gp or kernellib: `tests/ssm_reference.py` holds the closed-form Matérn kernel, test-local Bernoulli / Poisson / Student-t likelihoods, a full-rank guide and a per-site Gaussian expectation. Dense references use the closed-form Gram or `gaussx_infer.sde_autocovariance` with `jnp.linalg` (fine in tests), at 1e-10 for exact equivalences under x64.
- Test file basenames must be unique across the workspace (`tests/` has no `__init__.py`); the flows tests that build a `gauss_flows_maps` warp skip without it.
