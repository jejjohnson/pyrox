---
paths:
  - "docs/**"
  - "README.md"
  - "mkdocs.yml"
---

# Docs

## Documentation

Two tools, one site for the workspace (`docs/README.md` explains the split): mystmd builds the prose, the explainers and the executed notebooks from `docs/myst.yml`, and Zensical + mkdocstrings builds the API reference from `mkdocs.yml` into `/reference/`. `scripts/build_docs.py` (`uv run poe docs`) builds both, assembles them into `public/` and fails on any broken link, including links between the halves; `docs.yml` runs it on every pull request and `pages.yml` deploys `public/` on every push to `main`. mystmd is a Node CLI (`npm install -g mystmd`).

- **The table of contents** is the `toc` in `docs/myst.yml`, grouped by the parts and chapters of the three contents pages, with a page's row number in its nav title; a page missing from it is not built. Page URLs are flat (from the file name), so keep file names unique across the prose tree.
- **Prose is MyST Markdown**: `:::{note}` directives rather than `!!! note`, `(label)=` before a heading to link to it, and API links as ``[`GPPrior`](xref:api#pyrox_gp.GPPrior)``, which `myst build --strict` checks against the API inventory. Never link to a file under `docs/api/`: mystmd would publish it as a raw download, and `build_docs.py` fails on it.
- **API pages** (`docs/api/*.md`, `docs/api/nn/*.md`, `docs/api/xtreme/*.md`) list members by hand, one `::: package.Name` per symbol under prose headings, and join the `nav` in `mkdocs.yml`.
- **Notebooks** in `docs/notebooks/` are committed as **executed `.ipynb`
  only**; the jupytext `.py` you author from is a local artefact
  (`docs/notebooks/*.py` is gitignored). Figures render inline with
  `plt.show()`: no `savefig`, no separate image files (the
  `docs/images/readme/` PNGs are README figures). Full standards:
  `.github/instructions/docs-examples.instructions.md`.
- **The tutorials** live in `docs/notebooks/NN_<chapter>/`, one folder per chapter of the contents on `docs/notebooks/tutorials.md`, and build on the docs workspace package `pyrox-docs` (`docs/pyproject.toml`, import `pyrox_docs`): its `notebooks` extra holds what they import, and its helpers give every figure one look and store it as a palette PNG. The packages never import it. Each display equation is written once with an `eq-<topic>-<name>` label; `uv run poe equations` collects them into `docs/equations.md`, which an agent can read instead of every notebook. `tests/test_equations.py` and `test_tutorial_notebook_sizes.py` enforce both, and the "Tutorials" section of `.github/instructions/docs-examples.instructions.md` has the rest.
- **The GP walkthroughs** (`docs/gp/gp_<form>*.md`) are tutorials split over a few short pages, one set per form of a GP. The template, its checker and the skill `myst-tutorial` that says how to write one are in [geoknowledge](https://github.com/jejjohnson/geoknowledge). Their figures are live (`{anywidget}`): `docs/gp/figures/<form>.mjs` holds the data and the drawing code of one form, packed by the template's `pack_figures.py`, so don't edit it by hand. `tests/test_gp_walkthroughs.py` checks that every figure a page asks for is there. The introduction (`docs/gp/gp_start*.md`) is written the same way, but its `figures/start.mjs` and `start.css` are copies of what geobench's `reports/gp-four-forms/` draws (DVC keeps the data and fits there): change them there and copy them here. The page that opens Part II (`docs/gp/gp_approx*.md`) works the same way, with `figures/approx.mjs` from geobench's `reports/gp-three-approximations/`, and so does the one that opens Part III (`docs/gp/gp_unknowns*.md`), with `figures/unknowns.mjs` from `reports/gp-every-unknown/`, and the one that opens Part IV (`docs/gp/gp_many*.md`), with `figures/many.mjs` from `reports/gp-many-functions/`. So do tutorial 3.2 (`docs/gp/gp_linear.md`), with `figures/linear.mjs` from `reports/gp-linear-observations/`, tutorial 3.3 (`docs/gp/gp_grid.md`), with `figures/grid.mjs` from `reports/gp-full-grid/`, tutorial 3.4 (`docs/gp/gp_sums.md`), with `figures/sums.mjs` from `reports/gp-trend-season-space/`, tutorial 4.1 (`docs/gp/gp_chain.md`), with `figures/chain.mjs` from `reports/gp-markov-chain/`, tutorial 4.2 (`docs/gp/gp_areas.md`), with `figures/areas.mjs` from `reports/gp-areas/`, tutorial 4.3 (`docs/gp/gp_spacetime.md`), with `figures/spacetime.mjs` from `reports/gp-space-time/`, tutorial 5.1 (`docs/gp/gp_fft.md`), with `figures/fft.mjs` from `reports/gp-periodic-grid/`, tutorial 5.3 (`docs/gp/gp_waves.md`), with `figures/waves.mjs` from `reports/gp-equatorial-waves/`, tutorial 6.1 (`docs/gp/gp_stream.md`), with `figures/stream.mjs` from `reports/gp-tide-stream/`, tutorial 6.3 (`docs/gp/gp_coast.md`), with `figures/coast.mjs` from `reports/gp-coast-state-space/`, tutorial 7.1 (`docs/gp/gp_graph.md`), with `figures/graph.mjs` from `reports/gp-two-coasts/`, tutorial 7.2 (`docs/gp/gp_matheron.md`), with `figures/matheron.mjs` from `reports/gp-matheron-rule/`, tutorial 8.1 (`docs/gp/gp_cg.md`), with `figures/cg.mjs` from `reports/gp-preconditioned-cg/`, tutorial 8.3 (`docs/gp/gp_caches.md`), with `figures/caches.mjs` from `reports/gp-prediction-caches/`, tutorial 8.4 (`docs/gp/gp_holes.md`), with `figures/holes.mjs` from `reports/gp-grid-holes/`, tutorial 8.5 (`docs/gp/gp_sdd.md`), with `figures/sdd.mjs` from `reports/gp-ship-lane/`, tutorial 8.6 (`docs/gp/gp_stopping.md`), with `figures/stopping.mjs` from `reports/gp-stopping-early/`, and tutorial 9.5 (`docs/gp/gp_harmonics.md`), with `figures/harmonics.mjs` from `reports/gp-buoy-day/`. Sources are in `docs/references.bib`.
- **Icons and the logo** come from `docs/assets/render.py`
  (`uv run --no-project python docs/assets/render.py`); the schematics are
  drawn in geostack, under `docs/images/libraries/`.
- **Design references** live in `design_docs/pyrox/`; parts of it predate the
  workspace split (single-package layout, older pattern names), so the code
  and this file win where they disagree.
