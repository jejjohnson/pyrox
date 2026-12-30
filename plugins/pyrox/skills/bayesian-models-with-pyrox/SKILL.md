---
name: bayesian-models-with-pyrox
description: Build Bayesian / probabilistic models in JAX with Equinox and NumPyro on pyrox — Equinox modules that own NumPyro sample and param sites, kernels with priors and per-parameter guides, exact / sparse / Markov / multi-output / non-Gaussian GPs, Bayesian neural-network layers, ensemble MAP / VI, and latent Gaussian models fitted with INLA. Use whenever a task puts priors on the parameters of an Equinox module, writes a GP or Bayesian NN in NumPyro, or fits a hierarchical / spatial / temporal latent Gaussian model, in a project that uses (or could use) pyrox.
---

# Bayesian models on pyrox

pyrox makes an Equinox module a first-class NumPyro citizen: the module owns
its sites, names them stably, and runs unchanged under `handlers.trace`,
NUTS, SVI and `Predictive`. On top sit GP building blocks (pyrox-gp),
Bayesian layers (pyrox-nn) and latent Gaussian models with INLA (pyrox-lgm).
Before hand-wiring `numpyro.sample` into a module, writing a GP likelihood or
a Bayesian layer, look it up:

1. **The capability index** lists every public name with a one-line summary,
   plus the gaussx, kernellib and geonnax APIs underneath:
   <https://jejjohnson.github.io/pyrox/capabilities/>. Or list the installed
   version:

   ```python
   import importlib, inspect

   for name in ("pyrox._core", "pyrox.inference", "pyrox_gp", "pyrox_nn", "pyrox_lgm"):
       try:
           module = importlib.import_module(name)
       except ImportError:
           continue  # that package is not installed
       for attr in getattr(module, "__all__", []):
           doc = (inspect.getdoc(getattr(module, attr)) or "").split("\n")[0]
           print(f"{name}.{attr}: {doc}")
   ```

2. Compose what exists. pyrox is not on PyPI (the name belongs to another
   project): install each package from its subdirectory,
   `uv add "pyrox-gp @ git+https://github.com/jejjohnson/pyrox.git#subdirectory=packages/pyrox-gp"`.

## Which package does what

| You need… | Package | Use |
|---|---|---|
| An Equinox module with random / learned parameters | `pyrox` | `pyrox._core.PyroxModule` + `pyrox_method` (pattern B); `Parameterized` for constrained params with priors and guides (pattern C) |
| Many MAP or VI fits in parallel (deep ensembles) | `pyrox` | `pyrox.inference.ensemble_map`, `ensemble_vi`, `EnsembleMAP`, `EnsembleVI` |
| GP kernels with hyperpriors | `pyrox-gp` | `pyrox_gp.RBF`, `Matern`, `Periodic`, … + `set_prior` / `autoguide` / `set_mode` |
| An exact GP marginal likelihood or posterior | `pyrox-gp` | `GPPrior` + `gp_factor` / `gp_sample`; `GPPrior.condition(y, noise).predict(X*)` |
| The error of a regional average, joint draws, the trend or season of a sum of kernels | `pyrox-gp` | on `GPPrior.condition(...)`: `predict_linear(X*, weights)`, `sample(key, X*, n, joint=True)`, `predict_component(X*, 0)`, `predict_components(X*, cov=True)` |
| Missing or arriving readings, and scores on held-out tracks | `pyrox-gp` | `mask=` on `condition` / `log_marginal` / `gp_factor`; `condition(..., capacity=)` + `condition_on(X_new, y_new, noise)`; `loo(blocks)`, `gp_loo_factor` |
| Gradient / sensitivity of a fitted GP, with uncertainty | `pyrox-gp` | `ConditionedGP.predict_gradient` (`GradientPosterior`), `predict_var_gradient`, `predict_mean_hessian` |
| GP regression on values and gradients together | `pyrox-gp` | `DerivativeIndexed` over `kernellib.derivative_inputs` rows, `derivative_noise`, `derivative_mean` |
| Sparse / variational GPs | `pyrox-gp` | `SparseGPPrior`, the guides (`WhitenedGuide`, `NaturalGuide`, …), `svgp_factor`, `svgp_elbo`; `svgp_predictive_objective` when the error bars matter more than the mean |
| Several fields measured at different places, too many readings for an exact GP | `pyrox-gp` | `MultiOutputSparseGPPrior` + `mo_svgp_elbo(..., output=, num_data=)`, one guide per latent function |
| Millions of readings and a few thousand known functions (tides, harmonics, Fourier features) | `pyrox-gp` | `FeatureGPPrior`: sum `statistics(X, y, noise)` over files, then `condition` / `log_marginal` |
| Many scattered readings in 2 or 3 dimensions, a rough field, little noise | `pyrox-gp` | `VecchiaGPPrior` (a few neighbours each) + `gp_factor`; order and neighbours from `gaussx_linalg.maximin_ordering` and `vecchia_neighbors` |
| A map with too many readings, or one that changes its character | `pyrox-gp` | `Windows.tile` + `LocalGP(kernel, X, windows, noise)`; `.fit(y)`, `.predict(y, X*)`; a mean and variance per place, no samples |
| Long time series (linear in N) | `pyrox-ssm` | `pyrox_ssm.MarkovGPPrior` + `markov_gp_factor`, SDE kernels (`MaternSDE`, …); `mask=` skips steps and `pad_sites` pads ragged per-site series |
| A time series of averages (daily means, 8-day composites) | `pyrox-ssm` | `pyrox_ssm.WindowedMarkovGPPrior` + `windowed_markov_gp_factor`, with the window starts, ends and sensor index |
| Non-Gaussian likelihoods | `pyrox-gp` | the likelihoods + `LaplaceInference`, `ExpectationPropagation`, `GaussNewtonInference` |
| Multi-output GPs, pathwise samples | `pyrox-gp` | `MultiOutputGPPrior`, `LMCKernel`, `OILMMGPPrior`, `OrthogonalMixingGPPrior` (many outputs over any priors); `PathwiseSampler` |
| Hidden inputs, or inputs known with an error; a few numbers behind many outputs | `pyrox-gp` | `BayesianGPLVM` with a `LatentGuide`; `GaussianLatentPrior`, `GPLatentPrior`; `gplvm_elbo` for batches, gaps and other likelihoods |
| Bayesian NN layers | `pyrox-nn` | `DenseReparameterization`, `DenseFlipout`, `BayesianSIREN`, random-feature layers, `RandomFeatureGaussianProcess` (SNGP), `DeepVSSGP` |
| A GP on the sphere S² in weight space (an optimal-interpolation baseline for a neural field, linear in N) | `pyrox-nn` | `pyrox_nn.SphericalHarmonicFeatures`: `(l_max+1)²` harmonics with Funk-Hecke prior variances, so cost grows as `N·l_max²`; lon/lat input needs an explicit `input_unit="degrees" \| "radians"`; ARD (per-dimension lengthscale) kernels raise `NotImplementedError` |
| A spatio-temporal regressor from a DataFrame | `pyrox-nn[bnf]` | `pyrox_nn.api.BNFEstimator` |
| Fit any Bayesian neural field (a `BayesianSIREN` behind a `geonnax` encoder, `SphericalHarmonicFeatures`, …) to coordinates with ensemble MAP / VI | `pyrox-nn[bnf]` (+ `[xarray]` for `fit_xarray`) | `pyrox_nn.api.NeuralFieldEstimator(model_fn=..., encoder=..., noise="fixed" \| "learned" \| "heteroscedastic")`: `.fit(X, y, sigma=, valid=, seed=)` on arrays (rows with `valid=False` are padding and change nothing), `.fit_xarray(ds, coords=, target=, sigma=)` on a gridded Dataset (NaN cells masked, datetimes as days since the first timestamp; `predict_xarray` back onto a grid); MAP rejects fields that call `numpyro.prng_key()`; `"heteroscedastic"` needs a field returning `(mu, log_sigma)`, e.g. a trunk + `GaussianRegressionHead` |
| Latent Gaussian models (GLMMs, disease mapping, SPDE) with INLA | `pyrox-lgm` | `pyrox_lgm.LGM`, components (`IID`, `RW1`, `AR1`, `BYM2`, `SPDE`, …), PC priors, `inla()`, `f()`; at fixed or sampled hyperparameters, `LGMPrior` with `lgm_factor` / `lgm_laplace_factor` and `condition` / `condition_nongauss` |

## The three modelling patterns

- **A. Plain sites + `eqx.tree_at`** — when one field of an existing module
  becomes random, sample it in the model and splice it in. No pyrox needed.
- **B. A `PyroxModule` owns its sites** — the module is itself probabilistic
  (a Bayesian layer, a hierarchical component).
- **C. `Parameterized`** — constrained hyperparameters with priors and
  per-parameter guides, declared once in `setup()` (the pyrox-gp kernels).

All three emit plain NumPyro sites, so every handler, MCMC, SVI and
`Predictive` work on them.

## The rules your code must keep

- **Sites through the bridge.** Inside a `PyroxModule`, call
  `self.pyrox_sample(name, prior)` / `self.pyrox_param(name, init)` in a
  method decorated with `@pyrox_method` — never `numpyro.sample` directly.
  The decorator caches sites per call, so reading a site twice is one site.
- **Unique scopes.** Sites are named `"<pyrox_name>.<name>"` (class name by
  default). Two instances of one class in one model need distinct
  `pyrox_name`s (`pgp.RBF(pyrox_name="RBF_q0")`); otherwise the trace
  rejects them (MCMC and SVI trace the model), and under a bare `seed` the
  collision goes unnoticed.
- **Don't rebuild a `Parameterized` module.** Its params, priors and guides
  live outside the pytree: `eqx.tree_at`, `eqx.apply_updates`, passing it
  through `jax.jit` as an argument or loading a checkpoint gives a copy with
  an empty registry (`KeyError`). Keep the original instance and close over
  it (`jax.jit(handlers.seed(model, 0))`).
- **Model / guide mode.** A `Parameterized` module with priors samples its
  prior after `set_mode("model")` and its own guide after
  `set_mode("guide")`; with an autoguide over the whole model
  (`AutoNormal(model)`), just leave it in model mode.
- **Linear algebra through gaussx.** Don't `cho_solve` a Gram yourself:
  `GPPrior` / `gp_factor` do it with a pluggable `solver=`.
- **JAX rules.** Explicit keys; static configuration as
  `eqx.field(static=True)`; `eqx.Module`, not dataclasses.

## Worked example

```python
import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
from numpyro import handlers
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from numpyro.optim import Adam

import pyrox_gp as pgp
from pyrox._core import PyroxModule, pyrox_method


# 1. A module that owns its sites (pattern B).
class BayesianLinear(PyroxModule):
    in_features: int = eqx.field(static=True)
    out_features: int = eqx.field(static=True)
    pyrox_name: str | None = eqx.field(static=True, default=None)

    @pyrox_method
    def __call__(self, x):  # (N, D) → (N, P)
        # W ~ 𝒩(0, I), b ~ 𝒩(0, I): sites "<pyrox_name>.weight", "<pyrox_name>.bias"
        W = self.pyrox_sample(
            "weight",
            dist.Normal(0.0, 1.0)
            .expand([self.in_features, self.out_features])
            .to_event(2),
        )
        b = self.pyrox_sample(
            "bias", dist.Normal(0.0, 1.0).expand([self.out_features]).to_event(1)
        )
        return x @ W + b


layer = BayesianLinear(in_features=1, out_features=1, pyrox_name="linear")


def model(x, y=None):
    f = layer(x)[:, 0]  # (N,)
    numpyro.sample("obs", dist.Normal(f, 0.1), obs=y)


x = jnp.linspace(-1.0, 1.0, 50)[:, None]  # (N, 1)
y = 2.0 * x[:, 0] + 0.1 * jr.normal(jr.key(0), (50,))  # (N,)
sites = list(
    handlers.trace(handlers.seed(model, 0)).get_trace(x, y)
)  # ['linear.weight', 'linear.bias', 'obs']
guide = AutoNormal(model)
svi_result = SVI(model, guide, Adam(1e-2), Trace_ELBO()).run(
    jr.key(1), 1000, x, y, progress_bar=False
)
draws = Predictive(model, guide=guide, params=svi_result.params, num_samples=100)(
    jr.key(2), x
)["obs"]  # (S, N)

# 2. A GP whose kernel carries its own priors (pattern C): an evidence model.
kernel = pgp.RBF()
kernel.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
X = jnp.linspace(0.0, 1.0, 40)[:, None]  # (N, 1)
Y = jnp.sin(6.0 * X[:, 0]) + 0.1 * jr.normal(jr.key(3), (40,))  # (N,)


def gp_model(X, Y):
    kernel.set_mode("model")  # θ ~ p(θ)
    noise = numpyro.sample("noise", dist.LogNormal(-2.0, 1.0))  # σ²
    # log p(Y | θ) = log 𝒩(Y; 0, K_θ + σ² I), through gaussx
    pgp.gp_factor("Y", pgp.GPPrior(kernel=kernel, X=X), Y, noise)


gp_guide = AutoNormal(gp_model)
gp_result = SVI(gp_model, gp_guide, Adam(1e-2), Trace_ELBO()).run(
    jr.key(4), 500, X, Y, progress_bar=False
)
```

The posterior mean of `linear.weight` comes out at about 1.97 against the
true slope of 2, and the GP's guide holds `RBF.lengthscale`,
`RBF.variance` and `noise`.

## Don't write it — use pyrox

| Don't write… | Use |
|---|---|
| `numpyro.sample` / `numpyro.param` inside an `eqx.Module` | `PyroxModule.pyrox_sample` / `pyrox_param` in a `@pyrox_method` |
| A per-parameter constraint + prior + guide registry | `Parameterized` (`register_param`, `set_prior`, `autoguide`, `set_mode`, `get_param`) |
| A kernel function and its hyperpriors | `pyrox_gp.RBF` / `Matern` / … (+ `set_prior`), built on `kernellib` |
| `-0.5 yᵀ (K + σ²I)⁻¹ y − ½ log|K + σ²I| − …` as a `numpyro.factor` | `pyrox_gp.gp_factor(name, GPPrior(kernel, X), y, noise_var)` |
| GP predictive mean / variance by hand | `GPPrior(kernel, X).condition(y, noise_var).predict(X_star)` |
| An SVGP ELBO, whitening, inducing-point KL | `SparseGPPrior` + a guide + `svgp_factor` / `svgp_elbo` |
| Inducing features by hand (waves instead of places) | `SparseGPPrior(kernel, inducing=…)`: `SphericalHarmonicInducingFeatures` on the globe, `MaternFourierInducingFeatures` for one input with a `Matern` kernel (ν = 1/2, 3/2, 5/2), whose interval must reach about three lengthscales past the data. For space × time with a product kernel, `KroneckerInducingFeatures(space, time, space_dims)` |
| A Kalman filter for a temporal GP | `pyrox_ssm.MarkovGPPrior` + `markov_gp_factor` |
| Laplace / EP for a classification GP | `LaplaceInference`, `ExpectationPropagation` with a `pyrox_gp` likelihood |
| A Bayesian dense layer, Flipout, SIREN, random-feature GP | `pyrox_nn.DenseReparameterization`, `DenseFlipout`, `BayesianSIREN`, `RandomFeatureGaussianProcess` |
| Spherical-harmonic features with kernel-derived weight variances on S² | `pyrox_nn.SphericalHarmonicFeatures` (isotropic `pyrox_gp` kernel; `input_unit` required for lon/lat) |
| A deep-ensemble training loop | `pyrox.inference.ensemble_map` / `ensemble_vi` |
| A GLMM / BYM2 / SPDE model and its INLA approximation | `pyrox_lgm.LGM` + components + `inla()` |
| A hand-written Laplace evidence of a GMRF model inside NumPyro | `pyrox_lgm.lgm_laplace_factor` on an `LGMPrior` (`lgm_factor` for Gaussian noise) |
| `cho_solve` / `slogdet` on a covariance | gaussx (`gaussx_linalg.solve`, `logdet` on a PSD-tagged operator) |

## Self-check before you finish

- `list(handlers.trace(handlers.seed(model, 0)).get_trace(...))` shows the
  site names you expect, with no duplicates and no unscoped names from
  inside a module.
- Two instances of one class have distinct `pyrox_name`s.
- No `Parameterized` module is rebuilt by `eqx.tree_at` / `jit` arguments.
- The model runs under SVI and `Predictive` (and NUTS if you use it), and
  recovers known parameters on simulated data.

If pyrox lacks what you need, keep your addition small and shaped like pyrox
(a `PyroxModule` whose sites go through the bridge) and consider proposing
it upstream at <https://github.com/jejjohnson/pyrox/issues>.

<!-- skill-tree:begin · generated by geostack scripts/skill_tree.py; do not edit by hand -->
## Builds on

Each card below says what a library under this skill guarantees.
A card is enough to call it.
Load a skill only when its card's last line applies.

### argminax · base dependency · no skill yet

- **Provides.** Optimisation with uncertainty at the minimum, for JAX: Gauss-Newton solves, the Laplace posterior and its covariance, averaging kernels and evidence, and adjoints for early-stopped minimisers.
- **Start from.** `argminax.solve.GaussNewtonCG`, `argminax.solve.laplace_mode`, `argminax.curvature.gauss_newton`, `argminax.curvature.Laplace`, `argminax.curvature.marginal_variance`, `argminax.diagnose.averaging_kernel`, `argminax.diagnose.degrees_of_freedom`, `argminax.adjoint.OneStep`.
- **Keep.** Pass `gauss_newton` residuals that stack the measurement and prior residuals, each whitened by its covariance; the library never calls `jax.jit` itself, so the caller jits once at the top, and every random routine takes a `key`.
- **Never.** Form or invert the posterior precision yourself to get a covariance; ask the `Laplace` for `marginal_variance` or `averaging_kernel`, which keep it matrix-free.
- **Open the repository when.** You need the BLR optax transforms, dual solves or site-wise Laplace results, or more than these names: it has no skill yet, so read its `AGENTS.md` and its section of GeoStack's capability index.

### functax · base dependency · 2 of 10 units

#### Geometry · ⓪ · skill `functax:function-approximation-with-functax`

- **Provides.** CRS-free geometry: one axis, three kinds of grid, scattered points, and the sphere's coordinates, frames and point sets.
- **Nouns.** `functax.geometry.Axis`, `functax.geometry.AffineGrid`, `functax.geometry.RectilinearGrid`, `functax.geometry.CurvilinearGrid`, `functax.geometry.Points`.
- **Verbs.** `functax.geometry.lonlat_to_unit`, `functax.geometry.geodesic_distance`, `functax.geometry.pairwise_distance`; `functax.geometry.fibonacci_sphere` and `functax.geometry.gauss_legendre_grid` return points with quadrature weights; `functax.geometry.to_pixel`, `functax.geometry.from_pixel` and `functax.geometry.window` for a raster.
- **Adverbs.** `period=`, `closed=` and `edges=` on an axis; `metric=` on points (`"euclidean"`, `"chord"`, `"geodesic"`); `unit=` (`"radians"` or `"degrees"`) wherever a longitude and latitude go in.
- **Keep.** A grid is flattened row-major, so a field on it has shape `(..., N)`; an axis is strictly monotone; coordinates carry no CRS, so reproject before you build one.
- **Never.** Import `functax.geometry` on a NumPy-only path: only `functax.geometry.affine` runs without the `functax[jax]` extra.
- **One rung down.** Open `functax:function-approximation-with-functax` to choose between the grids, to work in a local tangent frame or to build a sphere point set.

#### Bases · ① · skill `functax:bases-quadrature-and-transforms`

- **Provides.** Basis functions evaluated at points, as a design matrix Φ of shape `(N, D)`: f̂(x) = ∑ⱼ cⱼ φⱼ(x).
- **Nouns.** On a box: `functax.basis.fourier.fourier_basis`, `functax.basis.local.rbf_basis`, `functax.basis.local.wavelet_basis_1d`, `functax.basis.features.fourier_features`. On the sphere: `functax.basis.sphere.real_spherical_harmonics`, `functax.basis.sphere.needlet_basis`, `functax.basis.slepian.slepian_cap_basis`. From data: `functax.basis.eigen.eof_basis`.
- **Verbs.** Call the function with the points to get Φ; fit with `functax.project.least_squares(Φ, y)`; evaluate with `Φ @ c`.
- **Adverbs.** `boundary=` on the box eigenfunctions (`"dirichlet"` by default); `l_max=` sets the degree on the sphere, and `(l_max + 1)²` columns.
- **Keep.** Points on the sphere go in as unit vectors `(N, 3)`, from `functax.geometry.lonlat_to_unit`; several constructors return the eigenvalues or the degrees with Φ, so unpack the tuple.
- **Never.** Import a family from `functax.basis` itself: each lives in its submodule, `functax.basis.fourier`, `functax.basis.sphere` and so on.
- **One rung down.** Open `functax:bases-quadrature-and-transforms` to choose a family or to build a Slepian basis for a region.

### gaussx · base dependency · 7 of 7 units

#### Structures and primitives · ⓪ ① · skill `gaussx:structured-gaussian-linalg`

- **Provides.** Covariance and precision operators that keep their structure, and the verbs that use it.
- **Nouns.** `gaussx_linalg.Kronecker`, `gaussx_linalg.SumOfKroneckers`, `gaussx_linalg.BlockDiag`, `gaussx_linalg.BlockTriDiag`, `gaussx_linalg.Toeplitz`, `gaussx_linalg.SparseOperator`, `gaussx_linalg.low_rank_plus_diag`; any `lineax.AbstractLinearOperator`, tagged.
- **Verbs.** `gaussx_linalg.solve`, `gaussx_linalg.logdet`, `gaussx_linalg.cholesky`, `gaussx_linalg.sqrt`, `gaussx_linalg.inv`, `gaussx_linalg.diag`, `gaussx_linalg.trace`; `gaussx_linalg.solve_matrix`, `gaussx_linalg.woodbury_solve`, `gaussx_linalg.safe_cholesky`.
- **Adverbs.** `solver=` on `gaussx_linalg.solve`; left out, the verb dispatches on the structure.
- **Keep.** A dense matrix enters as `lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)`; factors are operators, not arrays.
- **Never.** Call `as_matrix()` and then a dense `jnp.linalg` solve, or build `jnp.kron(A, B)`.
- **One rung down.** Open `gaussx:structured-gaussian-linalg` to build a new structure or to see which verb has a fast path for which noun.

#### Strategies · ②, setup · skill `gaussx:solvers-and-preconditioners`

- **Provides.** The ways a solve or a log-determinant is computed, as objects a caller passes in.
- **Nouns.** `gaussx_linalg.AutoSolver`, `gaussx_linalg.DenseSolver`, `gaussx_linalg.CGSolver`, `gaussx_linalg.PreconditionedCGSolver`, `gaussx_linalg.BBMMSolver`, `gaussx_linalg.MINRESSolver`, `gaussx_linalg.LSMRSolver`, `gaussx_linalg.SparseCholeskySolver`; `gaussx_linalg.SLQLogdet`, `gaussx_linalg.DenseLogdet`; `gaussx_linalg.NystromPreconditioner`, `gaussx_linalg.PartialCholeskyPreconditioner`.
- **Verbs.** `strategy.solve(operator, vector)` and `strategy.logdet(operator, key=key)`; `gaussx_linalg.linear_solve(operator, vector, solver=...)` for an operator or a `(matvec, shape)` pair.
- **Adverbs.** `preconditioner=` on the CG family; `key=` for a stochastic log-determinant, or `gaussx_linalg.KeyedSolver`; `gaussx_linalg.ComposedSolver` to take the solve from one strategy and the log-determinant from another.
- **Keep.** A function above gaussx takes `solver: gaussx_linalg.AbstractSolverStrategy | None = None` and hands it down unchanged; `None` means structural dispatch.
- **Never.** Write a CG, Lanczos or Hutchinson loop, or fix a solver inside a function that could take one.
- **One rung down.** Open `gaussx:solvers-and-preconditioners` to choose between strategies, tune a preconditioner or build a randomized factorisation.

#### Gaussians · ③ · skill `gaussx:gaussians-and-recipes`

- **Provides.** A Gaussian as a mean and a covariance operator, with its density, divergences, conditioning and sampling.
- **Nouns.** `(mean, covariance operator)`; `gaussx_infer.GaussianExpFam` for natural and expectation parameters; `gaussx_infer.GaussianMRF` and the other GMRF fields for a structured precision; the NumPyro distribution objects live in `pyrox_gauss`.
- **Verbs.** `gaussx_infer.gaussian_log_prob(loc, cov, value)`, `gaussx_infer.gaussian_kl(p_loc, p_cov, q_loc, q_cov)`, `gaussx_infer.gaussian_entropy`, `gaussx_infer.conditional`, `gaussx_infer.sample_mvn(mean, cov, key=key)`; `gaussx_infer.mean_cov_to_natural`, `gaussx_infer.natural_to_mean_cov`.
- **Adverbs.** `solver=` on the density and the conditional; `key=` is explicit wherever a draw is made.
- **Keep.** The covariance stays an operator from end to end, so a Kronecker covariance gives a Kronecker-cost density.
- **Never.** Write `-0.5 * (r @ solve(K, r) + logdet + n log 2π)`, a KL or `mean + L @ noise` by hand.
- **One rung down.** Open `gaussx:gaussians-and-recipes` for the exponential-family conversions or the GMRF fields.

#### Gaussian processes · ④ · skill `gaussx:gaussians-and-recipes`

- **Provides.** The linear algebra of GP regression and sparse variational GPs, on kernel matrices the caller builds.
- **Nouns.** `gaussx_infer.PredictionCache`, `gaussx_infer.LOVECache`; kernel matrices as operators or arrays.
- **Verbs.** `gaussx_infer.build_prediction_cache(K_y, y)`, `gaussx_infer.predict_mean(cache, K_cross)`, `gaussx_infer.predict_variance(cache, K_cross, K_test_diag)`; `gaussx_infer.sparse_conditional`, `gaussx_infer.collapsed_elbo`, `gaussx_infer.variational_elbo_gaussian`, `gaussx_infer.gauss_kl`; `gaussx_infer.love_cache`, `gaussx_infer.leave_one_out_cv`, `gaussx_infer.kronecker_mll`.
- **Adverbs.** `solver=` on the cache and the predictive variance.
- **Keep.** gaussx never evaluates a kernel: the caller supplies `K`, `K_cross` and the test diagonal, and the kernel's structure arrives as the operator's.
- **Never.** Re-solve against `K_y` for every test batch, or write a Titsias bound by hand.
- **One rung down.** Open `gaussx:gaussians-and-recipes` and its `gp` or `variational-gp` entry to write a new predictive or bound.

#### State space · ③ ④ · skill `gaussx:gaussians-and-recipes`

- **Provides.** Linear-Gaussian state-space models: SDE kernels, their discretisation, filters, smoothers and site updates.
- **Nouns.** `gaussx_infer.MaternSDE`, `gaussx_infer.PeriodicSDE`, `gaussx_infer.SumSDE`, `gaussx_infer.ProductSDE`; `gaussx_infer.FilterState`; `gaussx_infer.GaussianSites`.
- **Verbs.** `gaussx_infer.discretize_mfd(F, Q_c, dt)`; `gaussx_infer.kalman_filter`, `gaussx_infer.rts_smoother`; `gaussx_infer.parallel_kalman_filter`, `gaussx_infer.parallel_rts_smoother`; `gaussx_infer.nonlinear_kalman_filter`; `gaussx_infer.cvi_update_sites`.
- **Adverbs.** `solver=` on the filter and the smoother; `mask=` for missing observations; an integrator for the nonlinear filter.
- **Keep.** The filter predicts before each update, so `observations[0]` observes the first predicted state; `rts_smoother` takes the `FilterState` the filter returned.
- **Never.** Write a predict and update loop or a backward pass by hand.
- **One rung down.** Open `gaussx:gaussians-and-recipes` and its `kalman`, `nonlinear-filtering` or `sde-kernels` entry to add a model or a filter variant.

#### Quadrature · ② to ④ · skill `gaussx:gaussians-and-recipes`

- **Provides.** Expectations of a function under a Gaussian, and the likelihoods they are taken of.
- **Nouns.** `gaussx_infer.GaussianState(mean, cov)`; `gaussx_infer.GaussianLikelihood`, `gaussx_infer.PoissonLikelihood`, `gaussx_infer.BernoulliLikelihood`, `gaussx_infer.StudentTLikelihood`.
- **Verbs.** `gaussx_infer.expected_log_likelihood(likelihood, state, integrator)`, `gaussx_infer.elbo`, `gaussx_infer.mean_expectation(fn, state, integrator)`, `gaussx_infer.moment_match`, `gaussx_infer.ep_tilted_moments`.
- **Adverbs.** The integrator: `gaussx_infer.GaussHermiteIntegrator`, `gaussx_infer.UnscentedIntegrator`, `gaussx_infer.CubatureIntegrator`, `gaussx_infer.TaylorIntegrator`, `gaussx_infer.MonteCarloIntegrator`.
- **Keep.** Only `gaussx_infer.GaussianLikelihood` has a closed form; every other likelihood needs an integrator, and a function above gaussx takes it as an argument.
- **Never.** Write Gauss–Hermite or sigma points and weights by hand; use Gauss–Hermite on a long vector, where it costs `order ** N` points.
- **One rung down.** Open `gaussx:gaussians-and-recipes` and its `likelihoods`, `integrators` or `expectations` entry to write a new likelihood.

#### Inference and ensembles · ④ · skill `gaussx:gaussians-and-recipes`

- **Provides.** Update steps for Gaussian approximations: ensemble Kalman analyses, and natural-gradient and Newton updates.
- **Nouns.** An ensemble is an array `(J, N)`; observation noise is an operator; a Gaussian approximation is its natural parameters.
- **Verbs.** `gaussx_infer.enkf_analysis`, `gaussx_infer.etkf_transform`, `gaussx_infer.eki_step`; `gaussx_infer.localized_kalman_gain`; `gaussx_infer.inflate_multiplicative`, `gaussx_infer.inflate_rtps`; `gaussx_infer.blr_full_update`, `gaussx_infer.blr_diag_update`, `gaussx_infer.damped_natural_update`, `gaussx_infer.newton_update`, `gaussx_linalg.gauss_newton_precision`.
- **Adverbs.** `solver=`; `key=` or `perturbed_obs=` on `gaussx_infer.enkf_analysis`, exactly one of them; `localization=`.
- **Keep.** These are single steps: the loop over time or over iterations belongs to the library above gaussx.
- **Never.** Form an ensemble covariance and invert it by hand, or write a natural-parameter update as mean and covariance algebra.
- **One rung down.** Open `gaussx:gaussians-and-recipes` and its `ensemble-kalman` or `natural-gradient` entry to add a variant.

### integrix · base dependency · 0 of 2 units

It uses fewer than 3 names of each unit, so no card. The front door is `integrix:quadrature-and-expectations-with-integrix`.

### filterax · extra · no skill yet

- **Provides.** Differentiable ensemble Kalman filters, smoothers and ensemble-Kalman inversion processes in JAX, with the ensemble algebra, localization and inflation they are built from.
- **Start from.** `filterax.ETKF`, `filterax.LETKF`, `filterax.EKI`, `filterax.AbstractDynamics`, `filterax.AbstractObsOperator`, `filterax.kalman_gain`, `filterax.localization_matrix`, `filterax.differentiable_assimilate`.
- **Keep.** An ensemble is an array of shape `(N_e, N_x)` with at least two members; dynamics and observation operators act on one state and the filter vmaps them; observation noise is a lineax operator, and `ETKF(...).assimilate(init_ensemble, [(y, t), ...], obs_noise)` takes a sequence of observation and time pairs.
- **Never.** Build a dense `N_x` by `N_x` covariance from the ensemble; use `filterax.ensemble_covariance` or `filterax.kalman_gain`, which keep it as a low-rank operator.
- **Open the repository when.** You need more than these names: it has no skill yet, so read its `AGENTS.md` and its section of GeoStack's capability index.

### gauss_flows · base dependency · no skill yet

- **Provides.** Invertible and conditioned maps in `gauss-flows-maps` (bijections, surjections, conditioners, constrained-parameter maps, monotone inverses), and the flows, base distributions, filters and information measures built on them in `gauss-flows-models`.
- **Start from.** `gauss_flows_maps.bijections.AffineCoupling`, `gauss_flows_maps.conditioning.AffineModulation`, `gauss_flows_maps.reparam.Reparametrised`, `gauss_flows_maps.monotone.monotone_inverse`, `gauss_flows_models.flows.gaussianization_flow`, `gauss_flows_models.flows.FFJORD`.
- **Keep.** Every name is reached through its public module (`gauss_flows_maps.bijections`, not `gauss_flows_maps`); a layer sees one event (`x.shape == self.shape`) and returns a scalar log-determinant, as FlowJax does.
- **Never.** Import `gauss_flows_models` from a Core library: only `gauss-flows-maps` sits in Core.
- **Open the repository when.** You need more than these names: it has no skill yet, so read its `AGENTS.md` and its section of GeoStack's GeoML capability index.

### geonnax · base dependency · skill `geonnax:build-models-with-geonnax`

- **Provides.** Deterministic neural-network building blocks for geoscience: neural operators on grids, spheres and point clouds, U-Nets, implicit representations, and lon/lat encoders.
- **Start from.** `geonnax.FNO`, `geonnax.SFNO`, `geonnax.UNet`, `geonnax.SIREN`, `geonnax.NeuralFieldMLP`, `geonnax.SphericalHarmonicEncoder`, `geonnax.GaussianFourierEncoder`, `geonnax.layers`.
- **Keep.** A module acts on one example, so batch with `jax.vmap`; build it with `Model.init(..., key=key)`; modules are immutable.
- **Never.** Put a prior or a sample site inside a geonnax module, which stays deterministic so the caller wraps it; and take bases, sphere grids and transforms from functax, not from the deprecated `geonnax` aliases.
- **Open the skill when.** You choose between operator families, compose your own model from `geonnax.layers`, or condition a network on context.

### kernellib · base dependency · skill `kernellib:kernel-methods-with-kernellib`

- **Provides.** Kernels as Equinox modules whose hyperparameters are array leaves, Gram matrices as gaussx operators, and random-feature and Nyström approximations.
- **Start from.** `kernellib.RBF`, `kernellib.Matern`, `kernellib.Periodic` (compose with `+` and `*`), `kernellib.to_operator(kernel, X, noise=...)`, `kernellib.RandomFourierFeatures`, `kernellib.NystromFeatures`, `kernellib.estimate_lengthscale`.
- **Keep.** Rebuild a kernel with new hyperparameters or use `eqx.tree_at`; a fit returns a new object; every random routine takes a `key`.
- **Never.** Call `jnp.linalg.solve` or `cho_solve` on a Gram matrix; build the operator with `to_operator` and solve through gaussx.
- **Open the skill when.** You write a new kernel, need matrix-free products or a preconditioned solve at large N, or use its estimators (`KRR`, `Falkon`) and dependence measures.

Used by (pointers, not skills to load): plumax.

<!-- skill-tree:end -->
