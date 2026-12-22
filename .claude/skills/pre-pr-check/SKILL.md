---
name: pre-pr-check
description: Run pyrox's full pre-PR verification — lint and format on the whole repo, ty on all eight packages, the fast test tier with the coverage gate, the slow tests of what changed (a pull request runs them only with the `ci:full` label), the capability index, the lockfile and the docs build. Use before committing, pushing or opening a pull request, and after any change to public API, dependencies, docstrings or docs.
---

# Pre-PR check

Run from the repo root once, before the pull request, and fix what fails. While you fix it, re-run only what failed; do not repeat a check that passed on the same files. Report results
honestly: what ran, what passed, what was skipped and why.

## Always

```bash
uv run --group lint ruff check .          # entire repo, incl. every package's tests/ and scripts/
uv run --group lint ruff format --check .
uv run poe typecheck                            # ty on all eight packages
uv run poe test-cov                             # the unit tier with the coverage gate
uv run poe test-docs                            # the tests that read a README, a page or a notebook
```

While iterating, run the touched package's tests with `--no-cov` (a subset
never reaches the coverage gate):
`uv run pytest --no-cov packages/<package>/tests -m "not slow"`.

`uv run poe typecheck` in an environment with every extra installed reports two
unused `ty: ignore` comments on the optional `gauss_flows` imports; those two
are expected locally (CI's environment lacks the extra). Any
other diagnostic is yours.

## The slow tests of what you touched

CI runs `@pytest.mark.slow` only after the merge or with the `ci:full` label, so run them yourself and say so in the
PR:

```bash
uv run pytest --no-cov -m slow packages/<package>/tests/<area>
```

Core changes (`packages/pyrox`) run the slow inference tests of pyrox-gp and
pyrox-nn too; pyrox-lgm changes run `test_inla.py` and
`test_rinla_fixtures.py`.

## When the public API changed

```bash
uv run poe capabilities
uv run pytest --no-cov tests/test_capabilities.py
```

…and add the `::: package.Name` entry to the `docs/api` page (no test
checks it). For pyrox-lgm, `test_public_api.py` and `test_doctests.py`.

## When dependencies changed

`uv lock`, commit `uv.lock`; for a GeoML upstream, the `bump-geoml-deps`
skill.

## When docs or docstrings changed

`uv run poe docs` must build (non-strict; it renders 29 executed notebooks, so it
takes several minutes). Docstrings: no Sphinx markup
(`tests/**/test_docstrings.py`).

## Before pushing

- `git status` shows no stray files (local notebook `.py` files are
  gitignored; `.plans/` too).
- Conventional Commits title with a lowercase subject; `!` and a
  `BREAKING CHANGE:` footer for a breaking change.
- Push only to your feature branch, only when asked.
