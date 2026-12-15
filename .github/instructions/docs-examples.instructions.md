---
applyTo: "docs/**/*.ipynb,docs/**/*.py,docs/**/*.md,notebooks/**/*.ipynb"
---

# Documentation Examples — Standards & Workflow

## Overview

Example notebooks live in `docs/notebooks/` as **executed `.ipynb` files**. The committed `.ipynb` carries both source cells and rendered cell outputs (including matplotlib figures as embedded PNGs). mystmd renders them as committed, without running them, so the committed outputs are what users see in the docs.

Every notebook is **Google Colab compatible** — the first cell detects Colab and `pip install`s the right dependencies so users can click "Open in Colab" and run end-to-end without touching the host environment.

## Directory Layout

```
docs/
├── notebooks/
│   ├── exact_gp_regression.ipynb
│   ├── latent_gp_classification.ipynb
│   └── ...
└── api/
    └── ...
```

No separate `images/` directory — figures live inside the `.ipynb` cell outputs.

## Authoring Workflow

**Develop in jupytext percent format**, then convert and execute for the final commit. Plain `.py` diffs are vastly easier to review than raw `.ipynb` JSON, so do the substantive editing on the `.py` side.

1. Create `docs/notebooks/foo.py` in jupytext percent format (header below).
2. Iterate — edit, smoke-run via `uv run --group docs python docs/notebooks/foo.py`, repeat.
3. When satisfied, convert to `.ipynb`:

   ```bash
   uv run --group docs jupytext --to notebook docs/notebooks/foo.py
   ```

4. Execute in place so cell outputs are embedded:

   ```bash
   uv run --group docs jupyter nbconvert --to notebook \
     --execute docs/notebooks/foo.ipynb \
     --inplace \
     --ExecutePreprocessor.timeout=180
   ```

5. Delete the `.py` — the `.ipynb` is the committed source of truth.
6. Add the `.ipynb` to the `toc` in `docs/myst.yml`, under its package, and commit it.

## Jupytext Header (dev only)

While developing in `.py`, start the file with:

```python
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.16.0
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---
```

## Cell Markers (dev only)

- **Code cells**: `# %%`
- **Markdown cells**: `# %% [markdown]` followed by `#`-prefixed lines

```python
# %% [markdown]
# # Title
#
# Some explanation with LaTeX: $\nabla^2 \psi = f$

# %%
import jax.numpy as jnp
```

## First Markdown Cell — Title + Colab Badge

Every notebook opens with a `#`-level title and a Colab badge pointing at its `main`-branch URL:

```markdown
# Exact GP Regression — the Three Patterns

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jejjohnson/pyrox/blob/main/docs/notebooks/exact_gp_regression.ipynb)

<one-paragraph summary>

**What you'll learn:**

1. ...
2. ...
3. ...
```

## First Code Cell — Colab Detection + Install

Detect Colab and install, only when needed, the packages the notebook imports, each from its subdirectory (`packages/<pkg>`), with the `[colab]` extra (which pulls in `matplotlib` and `watermark`) on one of them (pyrox-lgm has no `[colab]` extra: add `matplotlib` and `watermark` explicitly):

```python
import subprocess
import sys

try:
    import google.colab  # noqa: F401

    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "pyrox @ git+https://github.com/jejjohnson/pyrox@main#subdirectory=packages/pyrox",
            "pyrox-gp[colab] @ git+https://github.com/jejjohnson/pyrox@main#subdirectory=packages/pyrox-gp",
        ],
        check=True,
    )
```

Local / CI users with the environment set up skip the install and go straight to imports.

## Imports + float64 + Warnings

```python
import warnings

warnings.filterwarnings("ignore", message=r".*IProgress.*")

import jax
import jax.numpy as jnp
# ... other imports

jax.config.update("jax_enable_x64", True)
```

- Suppress the IProgress warning from ipywidgets so the output is clean.
- Enable float64 for numerical experiments — GP inference benefits from the extra precision.

## Reproducibility — `watermark`

After imports, print a version readout. The cell uses `get_ipython()` and an `importlib.util.find_spec` check so a plain `python foo.py` smoke run during dev — and a local `nbconvert --execute` on a machine without `watermark` installed — both no-op cleanly instead of raising `UsageError: Line magic function %load_ext not found`:

```python
import importlib.util

try:
    from IPython import get_ipython

    ipython = get_ipython()
except ImportError:
    ipython = None

if ipython is not None and importlib.util.find_spec("watermark") is not None:
    ipython.run_line_magic("load_ext", "watermark")
    ipython.run_line_magic(
        "watermark",
        "-v -m -p jax,equinox,numpyro,gaussx,pyrox,matplotlib",
    )
else:
    print("watermark extension not installed; skipping reproducibility readout.")
```

The `[docs]` and `[colab]` dependency groups both pull in `watermark`, so under the documented authoring workflow (`uv run --group docs jupyter nbconvert --execute ...`) and on Colab the readout actually prints. Users reproducing the notebook later see exactly which package versions generated the committed outputs.

## Notebook Structure

1. **Title + Colab badge** (markdown)
2. **Background** (markdown) — motivation, math, what the user will learn
3. **Setup** — Colab detection + install
4. **Imports + config + watermark**
5. **Problem setup** — data, grids, initial conditions
6. **Core demonstration(s)** — alternating markdown and code
7. **Visualizations** — figures are embedded directly as cell outputs
8. **Summary / takeaways**

## Matplotlib Style

**Defaults only** — no `plt.style.use` and no `rcParams` tweaks. This matches the gaussx repo's convention:

- `C0`, `C1`, `C2` (matplotlib defaults) for main series.
- `"k--"` for truth / reference lines.
- `figsize=(12, 5)` for single plots, `(18, 5)` for 1×3 comparison grids.
- `ax.scatter(..., c="C1", edgecolors="k", linewidths=0.5, zorder=5)` for data points.
- `ax.fill_between(..., color="C0", alpha=0.2, label=r"$\pm 2\sigma$")` for uncertainty bands.

## Markdown Paragraph Wrapping

**Each paragraph in a `# %% [markdown]` block must be a single long line.** Do not soft-wrap paragraph text across multiple `#` lines. jupytext preserves source newlines as soft breaks, which render as awkward visual breaks.

Right:

```python
# %% [markdown]
# pyrox supports three modeling patterns for attaching priors to kernel hyperparameters. This notebook walks through all three using the collapsed Gaussian-likelihood path so the only thing that differs is how the priors are plumbed into the kernel.
```

Wrong:

```python
# %% [markdown]
# pyrox supports three modeling patterns for attaching priors to kernel
# hyperparameters. This notebook walks through all three using the
# collapsed Gaussian-likelihood path so the only thing that differs is
# how the priors are plumbed into the kernel.
```

Lines that *must* stay on their own (do not join):

- Headings: `# # Title`, `# ## Section`
- Display math: `# $$...$$` block (one expression per line)
- Table rows: `# | col | col |`
- List item heads: `# - item` or `# 1. item`
- Code-fence delimiters: `# ```` and contents inside the fence
- Blockquotes: `# > quote`

## Math in Markdown Cells

Inline: `$\|x - x'\|^2$`.
Display:

```markdown
$$\log p(y \mid X, \theta)
= -\tfrac{1}{2} y^\top (K + \sigma^2 I)^{-1} y
  -\tfrac{1}{2}\log|K + \sigma^2 I|
  -\tfrac{N}{2}\log(2\pi).$$
```

mystmd renders inline and display math with KaTeX. KaTeX is stricter than MathJax: escape underscores inside `\text{…}` and `\texttt{…}` (`\texttt{tree\_at}`), or `myst build --strict` fails.

## Tutorials

The Gaussian-process tutorials live in `docs/notebooks/NN_<chapter>/`, one folder per chapter of the contents on [`docs/notebooks/tutorials.md`](../../docs/notebooks/tutorials.md), each with a landing page `<chapter>.md` and notebooks `00_<topic>.ipynb`, `01_<topic>.ipynb`, …. They follow the maintainer's `repo-tutorials` standard (in the geostack plugin), which holds the full rules and the two code-cell checkers; on top of the rules above:

- **Equations.** Every display equation is written once, where it is first derived, with a label of the form `eq-<topic>-<name>` after its closing `$$` (`$$ (eq-gp-posterior)`), and every other page references the label (`[](#eq-gp-posterior)`). `make equations` regenerates the equation bank `docs/equations.md` from them, with the notation table in `docs/notation.yml` (add a symbol there when a tutorial first uses it). `packages/pyrox/tests/test_equations.py` fails on an unlabelled or repeated display equation and on a stale bank.
- **Figures.** The setup cell calls `use_compact_figures()` from `pyrox_docs.plotting` (the docs workspace package, `docs/pyproject.toml`), which stores every figure as a palette PNG about a third of the size, and the figures use its colours (`OBS_KW`, `MEAN_COLOR`, `SAMPLE_COLOR`, `TRUTH_KW`). `packages/pyrox/tests/test_tutorial_notebook_sizes.py` holds every figure to 150 KB and every notebook to 500 KB.
- **Code cells** read as maths first, in the form of `style-code-sketch`: above each operation a marker on a call into the stack (`# today (pyrox)`, `# today (gaussx)`) or on a function the notebook defines (`# user`), then the equation in Unicode ending with the dimension names of what it makes (`# Kₓₓ = k(X, X), (sample, sample)`); one operation per line, at most 15 lines of code per cell, and shapes as jaxtyping annotations from one vocabulary (`sample`, `test`, `input`, `inducing`, `feature`, `output`, `member`, `param`, `step`, …), never as comments.
- **Reuse.** A tutorial calls pyrox, gaussx and kernellib as a user would and never re-implements what they provide (the "Reuse before you write" table in `AGENTS.md`); a by-hand version is allowed only as the check of a library call, with the difference printed.

The other notebooks in `docs/notebooks/` and `docs/notebooks/ssm/` are examples that predate the curriculum; each moves into its part when that part is written.

## Checklist for New Notebooks

- [ ] Authored in jupytext `.py` percent format during development
- [ ] First markdown cell: `#`-level title + Colab badge
- [ ] Second markdown cell: background + math + "What you'll learn"
- [ ] Setup cell: Colab detection + per-package `git+…#subdirectory=packages/<pkg>` install via `subprocess`
- [ ] `warnings.filterwarnings(..., IProgress, ...)`
- [ ] `jax.config.update("jax_enable_x64", True)`
- [ ] `%watermark` version readout
- [ ] Matplotlib defaults only (no `style.use`, no `rcParams`)
- [ ] Converted to `.ipynb` and executed in place
- [ ] `.py` deleted; `.ipynb` with embedded outputs committed
- [ ] Listed in the `toc` of `docs/myst.yml`
