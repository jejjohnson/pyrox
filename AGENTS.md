# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here, and each package
adds its own rules in `packages/<package>/AGENTS.md`.

## What this repo is

pyrox is a uv workspace of seven packages for probabilistic modelling with
Equinox and NumPyro. Its core is a **bridge**: an Equinox module that owns
NumPyro sample and param sites, so the same module runs under `handlers.trace`,
NUTS, SVI and `Predictive` unchanged. People build models on top of it, so
**the packages are primitives**: new code composes what is here (and what
gaussx, kernellib and geonnax provide), and anything genuinely new lands where
the next person will find and reuse it.

| Package (dist) | Import | Use it for | Depends on (internal) |
|---|---|---|---|
| `pyrox` | `pyrox._core`, `pyrox.inference`, `pyrox.likelihoods` | The bridge (`PyroxModule`, `pyrox_method`, `Parameterized`), ensemble MAP / VI, and the `Likelihood` / `Guide` protocols | — |
| `pyrox-gp` | `pyrox_gp` | GP kernels (with priors), guides, likelihoods; exact, sparse, multi-output and warped GPs; non-Gaussian inference; pathwise sampling | pyrox |
| `pyrox-nn` | `pyrox_nn` (+ `pyrox_nn.api`, `pyrox_nn.preprocessing` behind `[bnf]`) | Bayesian / uncertainty-aware layers on geonnax cores, the Bayesian Neural Field estimator, last-layer Laplace | pyrox (**never** pyrox-gp) |
| `pyrox-lgm` | `pyrox_lgm` | Latent Gaussian models in precision form: GMRF components, PC priors, `inla()` | pyrox (**never** pyrox-gp) |
| `pyrox-ssm` | `pyrox_ssm` (+ `pyrox_ssm.flows` behind `[flows]`, `pyrox_ssm.ensemble` and `pyrox_ssm.particle` behind `[ensemble]`) | State-space models: Markov (Kalman) GPs over SDE kernels, sparse and non-Gaussian Markov GPs, the normalizing Kalman filter | pyrox (**never** pyrox-gp, pyrox-lgm or pyrox-nn) |
| `pyrox-xtreme` | `pyrox_xtreme` (+ quantile-regression thresholds behind `[threshold]`) | Extreme value distributions as NumPyro likelihoods, point processes, xarray extraction (formerly xtremax) | none: it **never** imports `pyrox` or a sibling (`test_xtreme_import_guard.py`) |

Dependencies point one way: nothing imports upward. `pyrox-gp`, `pyrox-nn` and
`pyrox-lgm` are siblings over `pyrox`, so `pyrox-nn` and `pyrox-lgm` never import
`pyrox-gp` (`test_import_guard.py` in pyrox-lgm, `test_nn_import_guard.py` in
pyrox-nn); a caller may still pass a
`pyrox_gp` kernel to a `pyrox_nn` layer, and tests may import both.
`pyrox` exports only `__version__`, `_core`, `inference` and `likelihoods`: the
bridge's public home is `pyrox._core` despite the underscore, and
`pyrox.likelihoods` holds the `Likelihood` and `Guide` protocols and
`DistLikelihood`, which pyrox-gp re-exports, and `GaussianLikelihood`, which
pyrox-gp's `GaussianLikelihood` subclasses. The core never imports
gaussx, lineax, kernellib or geonnax (`packages/pyrox/tests/test_core_import_guard.py`).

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

1. **Search the capability index.** [`docs/capabilities.md`](docs/capabilities.md)
   lists every public name in the packages, grouped by the module that
   defines it, with a one-line summary; then the public API of gaussx,
   kernellib, geonnax and functax. It is generated (`uv run poe capabilities`) and checked
   by `tests/test_capabilities.py`.
2. **Search the shared helpers** in the table below and the package's
   `AGENTS.md`.
3. **If it is missing, add it at the right level.** Kernel math → kernellib;
   deterministic network cores → geonnax; basis functions → functax; structured
   linear algebra and Gaussian algebra → gaussx; the probabilistic wrapper →
   here, in the lowest package every caller already depends on.
4. **One object, one home.** A name means one thing across the workspace; the
   deliberate exceptions (a pyrox kernel named like the kernellib kernel it
   wraps, …) are listed with their reason in `ALLOWED_SHARED_NAMES` in
   `scripts/capabilities.py`.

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

## What enforces them

| Test | Enforces |
|---|---|
| `packages/pyrox/tests/test_core_numpyro_integration.py` | The bridge under every NumPyro handler, MCMC, SVI, `Predictive`, `jit`, `vmap`, `grad` |
| `packages/pyrox/tests/test_core_pyrox_module.py`, `test_core_parameterized.py` | Site naming, the per-call cache, the duplicate-param guard, `Parameterized` priors / guides / rebuild errors |
| `packages/pyrox/tests/test_pyrox.py` | `pyrox._core`'s exports and types |
| `tests/test_capabilities.py` | `docs/capabilities.md` is current; no name bound to two objects |
| `tests/**/test_docstrings.py` (pyrox, pyrox-gp, pyrox-nn), `packages/pyrox-ssm/tests/test_ssm_docstrings.py` | No Sphinx / RST markup in source |
| `packages/pyrox-lgm/tests/test_import_guard.py`, `packages/pyrox-nn/tests/test_nn_import_guard.py` | pyrox-lgm and pyrox-nn never import pyrox-gp |
| `packages/pyrox-ssm/tests/test_ssm_import_guard.py` | pyrox-ssm never imports pyrox-gp, pyrox-lgm or pyrox-nn |
| `packages/pyrox/tests/test_core_import_guard.py` | The core imports no gaussx, lineax, kernellib or geonnax |
| `packages/pyrox-gp/tests/gp/test_nn_split_deprecations.py` | The names that moved out of pyrox-gp warn and still work |
| `packages/pyrox-gp/tests/gp/test_moved_names.py` | The Markov-GP names that moved to pyrox-ssm raise an `ImportError` naming `pyrox_ssm` |
| `packages/pyrox-lgm/tests/test_public_api.py`, `test_doctests.py` | lgm `__all__` names exist, no duplicates; lgm doctests run |
| `packages/pyrox-lgm/tests/test_rinla_fixtures.py` | `inla()` against R-INLA reference fixtures (slow) |

## Recipes

Step-by-step recipes for the common jobs live as plain Markdown in
`.claude/skills/<name>/SKILL.md` (Claude Code loads them automatically; any
agent can read and follow them):

| Job | Recipe |
|---|---|
| Add a Bayesian / uncertainty-aware layer (pyrox-nn) | `add-bayesian-layer` |
| Add a GP kernel (pyrox-gp) | `add-kernel` |
| Add a guide, likelihood, inducing features, inference strategy or multi-output kernel (pyrox-gp) | `add-gp-component` |
| Add an LGM component, PC prior or observation model (pyrox-lgm) | `add-lgm-component` |
| Change `PyroxModule`, `Parameterized` or `pyrox.inference` | `change-core-bridge` |
| Bump gaussx / kernellib / geonnax | `bump-geoml-deps` |
| Add or update an example notebook | `add-notebook` |
| Verify before a PR | `pre-pr-check` |
| Review a change | `pyrox-review` (+ the read-only `.claude/agents/reuse-reviewer.md` and `model-reviewer.md`) |
| Write a squash commit message | `squash-commit` |
| Open or link GitHub issues | `report` (write the body), `gh-issue` (file it), `link-gh-issues` (templates in `.github/ISSUE_TEMPLATE/`; `uv run poe gh-labels`, `gh-sub`, `gh-block`, `gh-show`) |

Downstream users get pyrox's guidance through the Claude Code plugin in
`plugins/pyrox/` (published by `.claude-plugin/marketplace.json`) and
`docs/llms.txt`; see `docs/agents.md`. When the public API or the modelling
patterns change, update `plugins/pyrox/skills/bayesian-models-with-pyrox/`
too: `tests/test_plugin_skill.py` runs its worked example
(slow tier) and checks that every pyrox name it and the plugin reviewer
mention still exists.

## Working in the repo

Always run Python tools through `uv run` (never the system Python).

```bash
uv run poe install              # uv sync --all-groups + pre-commit hooks
uv run poe test                 # the unit tier (no coverage)
uv run poe test-docs            # the tests that read a README, a page or a notebook
uv run poe test-extended        # the slow and integration tests (CI runs them after the merge)
uv run poe test-all             # every tier
uv run poe test-cov             # the unit tier with coverage (fail_under in pyproject.toml)
uv run poe lint                 # ruff check .   (entire repo)
uv run poe format               # ruff format . && ruff check --fix .
uv run poe typecheck            # ty check on all four package src dirs
uv run poe capabilities         # regenerate docs/capabilities.md
uv run poe docs                 # build the docs site into public/ and check its links
uv run poe docs-serve           # build, then serve it at http://127.0.0.1:8000
```

Run tests from the repo root (the root `conftest.py` and pytest config apply).
`addopts` turns coverage on, and a subset never reaches the 80 % gate, so pass
`--no-cov` (or `-o addopts=`) when running part of the suite:

```bash
uv run pytest --no-cov packages/pyrox-gp/tests/gp/test_kernel_classes.py -v
```

### Test tiers

The tiers, their names and the workflows are the same in every repository of the stack; the rules are in geostack's [testing strategy](https://github.com/jejjohnson/geostack/blob/main/docs/design/testing_strategy.md).

- **Unmarked (unit):** offline, deterministic, at most 5 s. The job summary lists every test over that, and CI fails one that takes over 10 s in a file the pull request changes. The margin is for slow runners and for compilation, which the first test to need a function pays for.
- **`@pytest.mark.docs`:** reads a README, a docs page, a notebook or a skill card. A docs-only pull request runs only these, so CI fails an unmarked test that opens such a file.
- **`@pytest.mark.slow`:** correct but over 5 s (convergence sweeps, long SVI / NUTS fits, R-INLA comparisons). Make it smaller first. For a parametrised test, mark only the expensive cases (`pytest.param(64, marks=pytest.mark.slow)`).
- **`@pytest.mark.integration`:** an end-to-end workflow (an MCMC fit through NumPyro, a subprocess run), or several stack libraries together.
- **`@pytest.mark.validation`:** compares with a reference outside the repository: published numbers, data, another implementation.

| Event | Tiers |
|---|---|
| Pull request | unit and docs, by what changed |
| Pull request with the `ci:full` label | slow and integration too |
| Push to main, or `gh workflow run ci.yml --ref <branch>` | unit, docs, slow, integration |
| Weekly (`full-tests.yml`) | all, on the lowest and the newest Python |

Each lane in `[tool.geostack.ci]` is a job of its own; pyrox-xtreme's runs in float32. A pull request runs the tests of the packages it changes and of every package that depends on them, and the root `tests/`, which holds the checks that read the whole workspace, on any source change. When a package's tests import a sibling that it does not depend on, add the sibling to its `test` dependency group, so that a change there runs them. Coverage of the unit tier, over all packages, is gated by `fail_under` in `pyproject.toml`. A failure on main files an issue labelled `ci-failure`, and the next run that passes the same tests closes it. `uv run --script .github/scripts/ci.py plan origin/main` shows what a branch would run. What differs from other repositories goes in `[tool.geostack.ci]` in `pyproject.toml`; `ci.yml`, `full-tests.yml`, `stack-top.yml` and the `ci*.py` scripts are synced from pypackage_template and are never edited here.

Also:

- Keep one unmarked, tiny smoke test per feature so the unit tier still
  exercises it.
- The root `conftest.py` enables x64 for the whole session (unless
  `PYROX_TEST_X64=0`, which CI sets for pyrox-xtreme, whose contracts are
  float32) and turns `GaussxDeprecationWarning` into an error.
- Seed NumPyro with `handlers.seed(rng_seed=0)` and assert site names under
  `handlers.trace()`; keys come from `jr.key(n)`; compare against a dense or
  closed-form reference, and say in a comment where a tolerance comes from.

### Before every commit

All of these must pass, from the repo root:

1. `uv run poe test` and `uv run poe test-docs`, plus the slow tests of what you touched.
2. `uv run --group lint ruff check .` — the **entire** repo, which includes
   every package's `tests/` and `scripts/`. Never lint a subdirectory.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (all four packages; CI checks the same four). In an
   environment with every extra installed (`uv run poe install` plus extras), ty
   reports two unused `ty: ignore` comments on the optional `gauss_flows`
   imports; CI's environment does not have it, so those two are expected
   locally.
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing a dependency: `uv lock`, and commit `uv.lock`.
7. After changing docs: `uv run poe docs` (it must build and be link-clean; CI checks it on the pull request and deploys from `main`).

## Coding principles

1. **Think before coding.** State assumptions; if a request has several
   readings, name them instead of picking one silently; ask when unsure.
2. **Simplicity first.** The minimum code that solves the problem: no
   speculative features, no single-use abstractions.
3. **Surgical changes.** Touch only what the task needs; match the existing
   style; don't refactor or add docstrings to code you didn't change; remove
   only what your change made unused.
4. **Goal-driven.** Turn the task into a check (a failing test, a reproduced
   bug, a dense reference to match) and loop until it passes.

Also: Python 3.12+, `from __future__ import annotations` where the module
uses it, type hints on every public function, `eqx.Module` (not dataclasses)
for anything that flows through JAX.

## Package rules

Each package's `AGENTS.md` holds its layout, extension points and the tests
that enforce them. Read it before changing that package:

- [`packages/pyrox/AGENTS.md`](packages/pyrox/AGENTS.md) — the bridge and ensemble inference
- [`packages/pyrox-gp/AGENTS.md`](packages/pyrox-gp/AGENTS.md) — kernels, guides, likelihoods, inference, the kernel context
- [`packages/pyrox-nn/AGENTS.md`](packages/pyrox-nn/AGENTS.md) — Bayesian layers on geonnax cores, the `[bnf]` estimator
- [`packages/pyrox-lgm/AGENTS.md`](packages/pyrox-lgm/AGENTS.md) — components, PC priors, `inla()`, R-INLA fixtures
- [`packages/pyrox-ssm/AGENTS.md`](packages/pyrox-ssm/AGENTS.md) — Markov GPs, the Kalman-based non-Gaussian and sparse strategies, the `[flows]` NKF
- [`packages/pyrox-xtreme/AGENTS.md`](packages/pyrox-xtreme/AGENTS.md) — EVT primitives and distributions, point processes in three layers, extraction; its suite runs in float32 in CI

## Git, commits and pull requests

- Never push to or merge into `main` unless explicitly told to ("push to
  main", "merge to main"). Work on a feature branch, commit locally, and push
  only when asked. "Merge the branch" means push the feature branch.
- Commit messages and PR titles follow
  [Conventional Commits](https://www.conventionalcommits.org/) with a
  lowercase subject (`feat(gp): add …`); CI validates PR titles. Types:
  `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`,
  `chore`, `revert`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- Releases are cut by release-please per package (`pyrox-gp-vX.Y.Z`, …, in
  one combined release PR); don't bump versions by hand.
- **Never replace or remove an existing PR title or description.** Read it
  first; only append checklist items or update their status.
- Code review follows [`CODE_REVIEW.md`](CODE_REVIEW.md).
- Issues follow the label taxonomy and epic model in
  [`docs/contributing.md`](docs/contributing.md).

### Pull Request Review Comments

After fixing a review comment, resolve its thread. Don't resolve threads you
didn't address.

```bash
# 1. List the review threads and their IDs
gh api graphql -f query='
  query($owner: String!, $repo: String!, $pr: Int!) {
    repository(owner: $owner, name: $repo) {
      pullRequest(number: $pr) {
        reviewThreads(first: 100) {
          nodes { id isResolved comments(first: 1) { nodes { body path line } } }
        }
      }
    }
  }' -f owner=OWNER -f repo=REPO -F pr=PR_NUMBER

# 2. Resolve an addressed thread
gh api graphql -f query='mutation($threadId: ID!) {
  resolveReviewThread(input: {threadId: $threadId}) { thread { isResolved } } }' \
  -f threadId=THREAD_ID
```

When the `gh` CLI is unavailable, use the GitHub MCP tools for the same
operations.

## Documentation

Two tools, one site for the workspace (`docs/README.md` explains the split): mystmd builds the prose, the explainers and the executed notebooks from `docs/myst.yml`, and Zensical + mkdocstrings builds the API reference from `mkdocs.yml` into `/reference/`. `scripts/build_docs.py` (`uv run poe docs`) builds both, assembles them into `public/` and fails on any broken link, including links between the halves; `docs.yml` runs it on every pull request and `pages.yml` deploys `public/` on every push to `main`. mystmd is a Node CLI (`npm install -g mystmd`).

- **The table of contents** is the `toc` in `docs/myst.yml`, grouped by package; a page missing from it is not built. Page URLs are flat (from the file name), so keep file names unique across the prose tree.
- **Prose is MyST Markdown**: `:::{note}` directives rather than `!!! note`, `(label)=` before a heading to link to it, and API links as ``[`GPPrior`](xref:api#pyrox_gp.GPPrior)``, which `myst build --strict` checks against the API inventory. Never link to a file under `docs/api/`: mystmd would publish it as a raw download, and `build_docs.py` fails on it.
- **API pages** (`docs/api/*.md`, `docs/api/nn/*.md`, `docs/api/xtreme/*.md`) list members by hand, one `::: package.Name` per symbol under prose headings, and join the `nav` in `mkdocs.yml`.
- **Notebooks** in `docs/notebooks/` are committed as **executed `.ipynb`
  only**; the jupytext `.py` you author from is a local artefact
  (`docs/notebooks/*.py` is gitignored). Figures render inline with
  `plt.show()`: no `savefig`, no separate image files (the
  `docs/images/readme/` PNGs are README figures). Full standards:
  `.github/instructions/docs-examples.instructions.md`.
- **The tutorials** live in `docs/notebooks/NN_<chapter>/`, one folder per chapter of the contents on `docs/notebooks/tutorials.md`, and build on the docs workspace package `pyrox-docs` (`docs/pyproject.toml`, import `pyrox_docs`): its `notebooks` extra holds what they import, and its helpers give every figure one look and store it as a palette PNG. The packages never import it. Each display equation is written once with an `eq-<topic>-<name>` label; `uv run poe equations` collects them into `docs/equations.md`, which an agent can read instead of every notebook. `tests/test_equations.py` and `test_tutorial_notebook_sizes.py` enforce both, and the "Tutorials" section of `.github/instructions/docs-examples.instructions.md` has the rest.
- **Icons and the logo** come from `docs/assets/render.py`
  (`uv run --no-project python docs/assets/render.py`); the schematics are
  drawn in geostack, under `docs/images/libraries/`.
- **Design references** live in `design_docs/pyrox/`; parts of it predate the
  workspace split (single-package layout, older pattern names), so the code
  and this file win where they disagree.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed);
track work in GitHub issues.
