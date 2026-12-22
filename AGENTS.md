# AGENTS.md

Standing instructions for **every** coding agent working in this repository
(Claude Code, Copilot, Codex, Gemini, …). This is the single source of truth:
`CLAUDE.md` and `.github/copilot-instructions.md` point here, and each package
adds its own rules in `packages/<package>/AGENTS.md`. Rules that matter only for some files are in `.claude/rules/`: see "Rules by path".

## What this repo is

pyrox is a uv workspace of eight packages for probabilistic modelling with
Equinox and NumPyro. Its core is a **bridge**: an Equinox module that owns
NumPyro sample and param sites, so the same module runs under `handlers.trace`,
NUTS, SVI and `Predictive` unchanged. People build models on top of it, so
**the packages are primitives**: new code composes what is here (and what
gaussx, kernellib and geonnax provide), and anything genuinely new lands where
the next person will find and reuse it.

| Package (dist) | Import | Use it for | Depends on (internal) |
|---|---|---|---|
| `pyrox` | `pyrox._core`, `pyrox.inference`, `pyrox.likelihoods` | The bridge (`PyroxModule`, `pyrox_method`, `Parameterized`), ensemble MAP / VI, and the `Likelihood` / `Guide` protocols | — |
| `pyrox-gauss` | `pyrox_gauss` | Gaussian NumPyro distributions on gaussx operators: multivariate normals, linear-Gaussian state-space models, Markov chains, the GMRF wrapper | none: it **never** imports `pyrox` or a sibling |
| `pyrox-flows` | `pyrox_flows` | NumPyro bridges for gauss_flows: a NumPyro distribution as a flowjax base, a flow as a NumPyro distribution, a flow-based SVI guide | none: it **never** imports `pyrox` or a sibling |
| `pyrox-gp` | `pyrox_gp` | GP kernels (with priors), guides, likelihoods; exact, sparse, multi-output and warped GPs; non-Gaussian inference; pathwise sampling | pyrox, pyrox-gauss |
| `pyrox-nn` | `pyrox_nn` (+ `pyrox_nn.api`, `pyrox_nn.preprocessing` behind `[bnf]`) | Bayesian / uncertainty-aware layers on geonnax cores, the Bayesian Neural Field estimator, last-layer Laplace | pyrox (**never** pyrox-gp) |
| `pyrox-lgm` | `pyrox_lgm` | Latent Gaussian models in precision form: GMRF components, PC priors, `inla()` | pyrox, pyrox-gauss (**never** pyrox-gp) |
| `pyrox-ssm` | `pyrox_ssm` (+ `pyrox_ssm.flows` behind `[flows]`, `pyrox_ssm.ensemble` and `pyrox_ssm.particle` behind `[ensemble]`) | State-space models: Markov (Kalman) GPs over SDE kernels, sparse and non-Gaussian Markov GPs, the normalizing Kalman filter | pyrox, pyrox-gauss (**never** pyrox-gp, pyrox-lgm or pyrox-nn) |
| `pyrox-xtreme` | `pyrox_xtreme` (+ quantile-regression thresholds behind `[threshold]`) | Extreme value distributions as NumPyro likelihoods, point processes, xarray extraction | none: it **never** imports `pyrox` or a sibling (`test_xtreme_import_guard.py`) |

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

## Rules by path

Claude Code loads a rule file when it opens a matching file. With any other agent, read the file before you change anything on its paths.

| Before you change… | Read | It holds |
|---|---|---|
| `packages/*/src/**`, `scripts/**` | [`.claude/rules/code.md`](.claude/rules/code.md) | What pyrox is built on, Reuse before you write, The contracts, Python |
| `tests/**`, `packages/*/tests/**`, `conftest.py` | [`.claude/rules/tests.md`](.claude/rules/tests.md) | What enforces them, Test tiers |
| `docs/**`, `README.md`, `mkdocs.yml` | [`.claude/rules/docs.md`](.claude/rules/docs.md) | Documentation |

## Reuse before you write

1. **Search the capability index.** [`docs/capabilities.md`](docs/capabilities.md)
   lists every public name in the packages, grouped by the module that
   defines it, with a one-line summary; then the public API of gaussx,
   kernellib, geonnax and functax. It is generated (`uv run poe capabilities`) and checked
   by `tests/test_capabilities.py`.
2. **Search the shared helpers** in the table of `.claude/rules/code.md` and the package's
   `AGENTS.md`.
3. **If it is missing, add it at the right level.** Kernel math → kernellib;
   deterministic network cores → geonnax; basis functions → functax; structured
   linear algebra and Gaussian algebra → gaussx; the probabilistic wrapper →
   here, in the lowest package every caller already depends on.
4. **One object, one home.** A name means one thing across the workspace; the
   deliberate exceptions (a pyrox kernel named like the kernellib kernel it
   wraps, …) are listed with their reason in `ALLOWED_SHARED_NAMES` in
   `scripts/capabilities.py`.

The table of what to use instead of the usual hand-written code is in [`.claude/rules/code.md`](.claude/rules/code.md), under the same heading.

## Recipes

The step-by-step recipes for the common jobs are the skills in `.claude/skills/<name>/SKILL.md`, plain Markdown that any agent can follow; the read-only reviewers are in `.claude/agents/`.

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
uv run poe typecheck            # ty check on every package's src dir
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

### Before every commit

While you work, run the tests of what you changed, once. Before the pull request, run the checks below once, from the repo root, and fix every failure. While you fix one, re-run only what failed; do not repeat a check that passed on the same files. For a bug that is hard to reproduce or a risky change, check as much as you need to.

1. `uv run poe test` and `uv run poe test-docs`, plus the slow tests of what you touched.
2. `uv run --group lint ruff check .` — the **entire** repo, which includes
   every package's `tests/` and `scripts/`. Never lint a subdirectory.
3. `uv run --group lint ruff format --check .`
4. `uv run poe typecheck` (all eight packages, as CI runs it). In an
   environment with every extra installed (`uv run poe install` plus extras), ty
   reports two unused `ty: ignore` comments on the optional `gauss_flows`
   imports; CI's environment does not have it, so those two are expected
   locally.
5. After changing a public API: `uv run poe capabilities`, and the `docs/api` page.
6. After changing a dependency: `uv lock`, and commit `uv.lock`.
7. After changing docs: `uv run poe docs` (it must build and be link-clean; CI checks it on the pull request and deploys from `main`).

If a check cannot run where you are, say which one and leave it to CI.

## How to work

- State your assumptions. If a request has several readings, name them; if something is unclear, stop and ask; say so when a simpler approach exists.
- Do what was asked, with the least code that solves it, in the style of the file you are in. If you notice other work worth doing, list it at the end and leave it alone.
- A bug fix or a feature comes with the test that would have caught it.

## Package rules

Each package's `AGENTS.md` holds its layout, extension points and the tests
that enforce them. Read it before changing that package:

- [`packages/pyrox/AGENTS.md`](packages/pyrox/AGENTS.md) — the bridge and ensemble inference
- [`packages/pyrox-gauss/AGENTS.md`](packages/pyrox-gauss/AGENTS.md) — the Gaussian distributions over gaussx
- [`packages/pyrox-flows/AGENTS.md`](packages/pyrox-flows/AGENTS.md) — the bridges to gauss_flows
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
- After you fix a review comment, resolve its thread. Don't resolve threads you didn't address. Where GraphQL is refused (Claude's cloud sessions), use the GitHub tools the session offers for review threads.

## Plans

Plans and scratch design notes go in `.plans/` (gitignored, never committed);
track work in GitHub issues.
