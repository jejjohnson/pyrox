---
paths:
  - "tests/**"
  - "packages/*/tests/**"
  - "conftest.py"
---

# Tests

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
