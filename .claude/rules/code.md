---
paths:
  - "packages/*/src/**"
  - "scripts/**"
---

# Code

## What pyrox is built on

Each foundation brings a rule. Breaking one runs fine on one example and
fails under a handler, a transform or a second instance.

| Library | pyrox uses it for | The rule it brings |
|---|---|---|
| **NumPyro** | Sample / param / factor sites, handlers, MCMC, SVI, autoguides, distributions | Sites inside a module go through `pyrox_sample` / `pyrox_param` so they are scoped, cached per call and guarded; models stay plain NumPyro functions that every handler composes with. |
| **Equinox** | Immutable `eqx.Module` pytrees, `filter_*` transforms, `eqx.tree_at` | Modules, guides and likelihoods are `eqx.Module`s; states and results are `eqx.Module`s or NamedTuples (both pytrees); never a dataclass for anything traced. Configuration (shapes, names, flags) is `eqx.field(static=True)`. Rebuilding a pytree skips `__init__`. |
| **gaussx** (not the `pyrox` core) | Every solve, logdet, Cholesky, Gaussian density, KL, GP conditioning, Kalman filter, quadrature, GMRF | Linear algebra on a covariance or precision goes through gaussx on a PSD-tagged operator, never `jnp.linalg` / `cho_solve`. Models carry `solver: AbstractSolverStrategy \| None` (default `DenseSolver()`). |
| **kernellib** | Kernel math (`kernellib.functional`), `AbstractKernel` (= `pyrox_gp.Kernel`), kernel operators, landmark selection, graphs | pyrox-gp kernels wrap kernellib; new kernel math goes to kernellib, not here. |
| **geonnax** | Deterministic network cores, encoders | pyrox-nn wraps a geonnax core and swaps its parameters for sites; new deterministic architecture goes to geonnax. |
| **functax** | Bases (`functax.basis.<family>`), grids and point sets, interpolation plans | Take a basis from its family module, never re-implement it; a grid-to-points projector is a local plan's stencil (`plan.to_gaussx()`) under `Policies(outside="raise")`. |
| **lineax** | Operators and tags | Dense Grams enter as `lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)`. |
| **argminax**, **optimistix** | Laplace modes and evidence (`inla`'s inner fit, `last_layer_laplace`, pyrox-gp's `LaplaceInference` and `GaussNewtonInference`), L-BFGS (`inla`'s mode search, `QuasiNewtonInference`) | A Newton loop to a Laplace mode goes through `argminax.solve.laplace_mode`, not a hand-written loop. |
| **matfree**, **optax** | Lanczos (PC priors), optimisers (ensemble MAP) | optax is optional in `pyrox` (`[optax]`): import it lazily (`_require_optax`). |
| **einx**, **jaxtyping** | Axis-naming array ops; shape annotations | Contractions are written with einx (`einx.dot("... i, i o -> ... o", …)`); public arrays are jaxtyping-annotated. |
| **jax** | `jit`, `grad`, `vmap`, PRNG, x64 | Pure functions, explicit keys, no Python control flow on traced values; the test suite runs with x64 on. |

## Reuse before you write

| You are about to write… | Use instead |
|---|---|
| `numpyro.sample` / `numpyro.param` inside a module | `self.pyrox_sample` / `self.pyrox_param` in a `@pyrox_method` (scoped, cached, guarded) |
| A raw `numpyro.factor` / `deterministic` inside a module | name it `self._pyrox_fullname("<site>")` |
| Constrained hyperparameters with priors and per-parameter guides | `Parameterized` (`register_param`, `set_prior`, `autoguide`, `set_mode`, `get_param`) |
| `jnp.linalg.solve` / `cho_solve` / `solve_triangular` / `slogdet` on a covariance | `gaussx_linalg.solve`, `cholesky`, `logdet`, `solve_columns`, `cholesky_logdet` on a PSD-tagged operator |
| A Gaussian log-density, KL, whitening, conditioning | `gaussx_infer.gaussian_log_prob`, `gaussian_kl`, `whitened_svgp_predict`, `whiten_covariance`, `conditional` |
| A Kalman filter / RTS smoother / SDE autocovariance | `gaussx_infer.kalman_filter`, `rts_smoother`, `sde_autocovariance`; the `MarkovGPPrior` family in `pyrox_ssm` |
| A kernel function | `kernellib.functional`; as a module with priors, the `pyrox_gp` kernels |
| Calling one module several times in one model (Gram + diag, several blocks) | `with pyrox._core.call_context(kernel):` (`call_contexts` for several) |
| Resolving a kernel's priors once, for code that takes a plain kernellib kernel | `pyrox._core.freeze(kernel)` |
| Fourier / spherical-harmonic / Slepian bases | the `functax.basis` family modules (`fourier`, `sphere`, `slepian`, …) |
| Spectral densities, Funk–Hecke coefficients | kernellib (`unit_spectral_density`, `spectral_density`, `kl.funk_hecke_coefficients`) on `freeze(kernel)` |
| RFF prior draws for a pyrox kernel | `pyrox_gp._basis` (`draw_rff_cosine_basis`, `evaluate_rff_cosine_paths`) |
| A network core | `geonnax`; wrap it with `eqx.tree_at` + sites (see `pyrox_nn._sngp`, `_vssgp`) |
| Flattening `(*batch, D)` around a single-example core | `pyrox_nn._batching.vmap_over_flat_batch` |
| An ensemble of MAP / VI fits, a per-group optimiser | `pyrox.inference` (`ensemble_map`, `ensemble_vi`, `EnsembleMAP`, `EnsembleVI`, `param_group_optimizer`) |
| A Gaussian posterior over a fitted network's last layer | `pyrox_nn.last_layer_laplace` |
| GMRF precisions (iid, RW1/2, AR1, Besag, BYM2, SPDE) | gaussx GMRF builders; as LGM components, `pyrox_lgm` |
| Interpolating a grid field to points (a sparse projector) | a `functax.interp` plan (`Linear().plan(grid, points)`, `plan.to_gaussx()`), as `pyrox_lgm.SPDE.project_points` does |
| A dense-reference check in a test | gaussx / `jnp.linalg` on the materialised matrix (fine in tests) |

## The contracts



### 1. Sites: `PyroxModule` owns its sites

- **Subclass `PyroxModule`** and register sites only through
  `self.pyrox_sample(name, prior)` and `self.pyrox_param(name, init, *,
  constraint=, event_dim=)`, inside a method decorated with
  **`@pyrox_method`**. The decorator opens a per-call cache: a site read twice
  in one call is one site; without it a sample site read twice is rejected
  under `trace` and resampled under `seed`.
- **Site names are `"<scope>.<name>"`**, where the scope is `pyrox_name` if
  set, else the class name. Two instances of one class in one model need
  distinct `pyrox_name`s, or the trace rejects the duplicate sample site and
  `pyrox_param` raises (under a bare `handlers.seed` the collision is silent).
  Declare it as a field (`pyrox_name: str | None = eqx.field(static=True,
  default=None)` in layers; a fixed default such as `"RBF"` in kernels).
- **Priors are built in the call**, at full shape (`dist.Normal(0, 1)
  .expand([d_in, d_out]).to_event(2)`); a callable prior `(self) -> Distribution`
  expresses a dependent prior. No sampling and no PRNG key at construction for
  pure-prior layers.
- **Raw NumPyro primitives** inside a module (`factor`, `deterministic`) are
  named with `self._pyrox_fullname(...)`; `numpyro.prng_key()` needs a `seed`
  handler.
- **Composable with every handler.** `trace`, `seed`, `substitute`,
  `condition`, `block`, `scope`, `mask`, `scale`, `reparam`, `do`, `lift`,
  `plate`, MCMC, SVI, `Predictive`, `jit` and `vmap` must keep working
  (`packages/pyrox/tests/test_core_numpyro_integration.py`). Under `jit`,
  close over the module (`jax.jit(handlers.seed(model, 0))`) rather than
  passing it as an argument.
- **The private helpers are API across packages.** The `PyroxModule`
  methods `_get_context` (used by `pyrox._core.call_context` and
  `pyrox_gp._kernel_operator`), `_pyrox_scope_name` (by
  `pyrox_gp._multi_output`) and `_pyrox_fullname` (by `pyrox_nn`) are called
  downstream: don't rename them.

### 2. `Parameterized`: priors and guides declared once

- **Declare in `setup()`** (called from `__post_init__`; never override
  `__post_init__`, validate in `__check_init__`): `register_param(name,
  value, constraint=)`, then `set_prior`, `autoguide(name, "delta" |
  "normal")`. `set_mode("model")` makes `get_param` sample the prior,
  `set_mode("guide")` the guide, so the module is its own guide.
- **The registry is not in the pytree.** It lives in a class-level registry
  keyed by `id(self)`, so anything that rebuilds the module (`eqx.tree_at`,
  `eqx.apply_updates`, passing it through `filter_jit`, flatten / unflatten,
  checkpoint load) yields a copy with an empty registry and a `KeyError`.
  Keep the original instance, or close over it.
- **Reserved names.** Guide sites use `<name>_loc` / `<name>_scale`; a user
  param with that name raises once the guide for `<name>` runs.
- Structural settings (`nu`, `degree`, `input_dim`) are fields, not
  registered params.

### 3. Numerics: JAX, gaussx and the kernel context

- **Pure and explicit.** Arrays and modules in, arrays and modules out; keys
  are explicit (`jr.key`, split before reuse); no Python control flow on
  traced values (the Laplace, Gauss–Newton and quasi-Newton strategies run
  on argminax and optimistix, and posterior linearisation, EP and the Markov
  strategies in `pyrox_ssm` on `argminax.solve.site_fixed_point`, so all of
  them trace).
- **Linear algebra through gaussx.** Wrap Grams as PSD-tagged lineax
  operators and call gaussx; respect the model's `solver=`. One module
  still hand-rolls `cho_solve` / `solve_triangular`
  (`pyrox_gp._latent_factor`); new code adds
  none, and a change that touches one is a chance to convert it.
- **One draw per model call.** Evaluate a kernel with priors more than once
  only inside `call_context(kernel)`, or the second call resamples
  (`seed`) or collides (`trace`).
- **Dtypes.** The suite runs with x64 on (root `conftest.py`); build
  constants with the input's dtype so float32 callers stay float32.

### The public API

- Export a public name from its package `__init__.py` (import + `__all__`),
  add a `::: package.Name` entry to its page in `docs/api/` (no test enforces
  this: check it), and run `uv run poe capabilities`.
- Google-style docstrings with jaxtyping shapes, the model in MathJax
  (`$…$`, `$$…$$`), **the site names the module registers**, and an
  `Examples:` block. No Sphinx / RST markup (`:math:`, `.. math::`,
  `:class:` roles, `.. note::` directives): `tests/**/test_docstrings.py` in
  pyrox, pyrox-gp and pyrox-nn scan the source. Doctests run only in
  pyrox-lgm (`test_doctests.py`); elsewhere examples are illustrative, but
  keep them correct.
- Breaking changes go through a deprecation (a `DeprecationWarning` naming
  the replacement) before removal.

## Python

Python 3.12+, `from __future__ import annotations` where the module
uses it, type hints on every public function, `eqx.Module` (not dataclasses)
for anything that flows through JAX.
