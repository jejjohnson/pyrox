"""Size budget for the tutorial notebooks in ``docs/notebooks/NN_<part>/``.

The executed notebooks are committed with their outputs, so their figures are
most of the repository's weight. Each tutorial calls
``pyrox_docs.plotting.use_compact_figures()``, which stores every figure as
a palette PNG, about a third of the size of matplotlib's RGBA one. These tests
keep it that way: every figure is a palette PNG, and neither a figure nor a
notebook exceeds its budget. The other example notebooks (``docs/notebooks/*.ipynb``,
``docs/notebooks/ssm/``) are not checked until they move into the tutorial parts.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest


pytestmark = pytest.mark.docs


ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = sorted((ROOT / "docs" / "notebooks").glob("[0-9][0-9]_*/*.ipynb"))

#: largest stored size of one notebook, outputs included
NOTEBOOK_BUDGET_KB = 500
#: largest size of one figure, decoded
FIGURE_BUDGET_KB = 150
#: PNG colour type of an indexed (palette) image, byte 25 of the file
PNG_PALETTE = 3


def _figures(notebook: Path) -> list[bytes]:
    """Every PNG output of a notebook, decoded."""
    cells = json.loads(notebook.read_text())["cells"]
    pngs = []
    for cell in cells:
        for output in cell.get("outputs", []):
            encoded = output.get("data", {}).get("image/png")
            if encoded is None:
                continue
            if isinstance(encoded, list):
                encoded = "".join(encoded)
            pngs.append(base64.b64decode(encoded))
    return pngs


@pytest.mark.parametrize("notebook", TUTORIALS, ids=lambda p: p.stem)
def test_notebook_within_budget(notebook: Path):
    size_kb = notebook.stat().st_size / 1024
    assert size_kb <= NOTEBOOK_BUDGET_KB, (
        f"{notebook.name} is {size_kb:.0f} KB, over the {NOTEBOOK_BUDGET_KB} KB budget"
    )


@pytest.mark.parametrize("notebook", TUTORIALS, ids=lambda p: p.stem)
def test_figures_are_compact_pngs(notebook: Path):
    for index, png in enumerate(_figures(notebook)):
        assert png[25] == PNG_PALETTE, (
            f"{notebook.name} figure {index} is not a palette PNG; call "
            "pyrox_docs.plotting.use_compact_figures() in the setup cell"
        )
        size_kb = len(png) / 1024
        assert size_kb <= FIGURE_BUDGET_KB, (
            f"{notebook.name} figure {index} is {size_kb:.0f} KB, over the "
            f"{FIGURE_BUDGET_KB} KB budget"
        )
