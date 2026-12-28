"""The GP walkthroughs in ``docs/gp/`` ask only for figures that their modules hold.

A page names its figures in the JSON of an ``{anywidget}`` block, and the docs build
does not look inside it, so a wrong name would leave an empty box on the site.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from pathlib import Path

import pytest


pytestmark = pytest.mark.docs

GP = Path(__file__).resolve().parents[1] / "docs/gp"
# tutorials whose module is written by hand, in geobench
WRITTEN = (
    "start",
    "approx",
    "unknowns",
    "many",
    "linear",
    "grid",
    "sums",
    "chain",
    "areas",
    "spacetime",
    "fft",
    "waves",
    "stream",
    "coast",
    "graph",
    "matheron",
    "cg",
    "samples",
    "caches",
    "holes",
    "sdd",
    "stopping",
    "lowrank",
    "spde",
    "features",
    "harmonics",
    "local",
    "fullscale",
    "vecchia",
    "guides",
    "fitc_vfe",
    "harmonic_features",
    "whitened",
    "decoupled",
    "zoo",
    "sites",
    "laplace",
    "ep",
    "vi",
    "fast_sites",
    "mean",
    "deep_kernel",
    "three_ways",
    "fast_priors",
    "ridge",
    "tops",
    "groups",
    "raft",
    "lvm",
    "uneven",
    "gaps",
    "svgp",
    "inducing_states",
    "batch",
    "mixed",
    "winds",
    "layers",
    "evidence",
    "scores",
    "between",
    "bayes_opt",
    "sensors",
)
FORMS = sorted(
    path.stem for path in (GP / "figures").glob("*.mjs") if path.stem not in WRITTEN
)
WIDGET = re.compile(
    r"\{anywidget\} figures/([\w-]+)\.mjs\n.*?\n\n(\{.*?\n\})\n:::", re.DOTALL
)


def _maps(module: str) -> set[str]:
    """The names of the maps packed into a module's ``DATA``."""
    text = re.search(r'const DATA = "([^"]*)"', module)
    assert text is not None
    raw = gzip.decompress(base64.b64decode(text[1]))
    size = int.from_bytes(raw[:4], "little")
    return set(json.loads(raw[4 : 4 + size]))


def test_every_form_has_its_module() -> None:
    assert FORMS == ["moment", "precision", "spectral", "state-space"]


@pytest.mark.parametrize("form", FORMS)
def test_every_figure_on_the_pages_is_in_the_module(form: str) -> None:
    module = (GP / "figures" / f"{form}.mjs").read_text(encoding="utf-8")
    maps = _maps(module)
    shown = 0
    for page in GP.glob(f"gp_{form.replace('-', '_')}*.md"):
        text = page.read_text(encoding="utf-8")
        blocks = WIDGET.findall(text)
        assert len(blocks) == text.count("{anywidget}"), page.name
        for source, model in blocks:
            assert source == form, page.name
            asked = json.loads(model)
            for figure in asked.get("plots", [asked]):
                assert figure["alt"], page.name
                if "figure" in figure:
                    assert figure["figure"] in maps
                else:
                    assert f"'{figure['name']}'" in module
                shown += 1
    assert shown


@pytest.mark.parametrize("name", WRITTEN)
def test_a_tutorial_and_its_module_hold_the_same_figures(name: str) -> None:
    module = (GP / "figures" / f"{name}.mjs").read_text(encoding="utf-8")
    listed = re.search(r"^const FIGURES = \{(.*?)\};$", module, re.MULTILINE)
    assert listed is not None
    asked = set()
    for page in GP.glob(f"gp_{name}*.md"):
        text = page.read_text(encoding="utf-8")
        blocks = WIDGET.findall(text)
        assert len(blocks) == text.count("{anywidget}"), page.name
        for source, model in blocks:
            assert source == name, page.name
            figure = json.loads(model)
            assert figure["alt"], page.name
            asked.add(figure["figure"])
    assert asked == {one.strip() for one in listed[1].split(",")}
