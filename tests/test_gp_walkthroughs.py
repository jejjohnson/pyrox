"""The walkthroughs in ``docs/gp/`` and ``docs/xtreme/`` ask only for figures they have.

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
XTREME = GP.with_name("xtreme")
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
# the same for the extremes series, `docs/xtreme/xev_<name>*.md`
EXTREMES = (
    "block_maxima",
    "branching",
    "covariate_poisson",
    "declustering",
    "drivers",
    "extremal_index",
    "frechet",
    "gpd",
    "gumbel",
    "hawkes",
    "homogeneous_poisson",
    "hottest_day",
    "kernels",
    "likelihood",
    "minima",
    "normal_tail",
    "poisson_sampling",
    "quantile_regression",
    "renewal",
    "return_levels",
    "seasonal_poisson",
    "space_maxima",
    "three_types",
    "thresholds",
    "weibull",
    "return_levels",
    "gpd",
    "picking_threshold",
    "likelihood",
    "shape_prior",
    "rate_and_tail",
    "poisson_gev",
    "warming",
    "diagnostic_plots",
    "l_moments",
    "nao",
    "far",
    "linear_trend",
    "splines",
    "gp_trend",
    "harmonics",
    "which",
    "all_moving",
    "moving_levels",
    "probability_ratio",
    "cox",
    "intensity",
    "records",
    "random_walk",
    "markov_intensity",
    "regimes",
    "neural_ode",
    "markov_gp",
    "filtering",
    "latent_ode",
    "energy_balance",
    "history",
    "region",
    "one_by_one",
    "pooling",
    "shared_ode",
    "rescaling",
    "next_event",
    "waiting",
    "event_skill",
    "marks",
    "moving_marks",
    "flow_marks",
    "gp_location",
    "three_fields",
    "space_covariates",
    "level_maps",
    "space_time",
    "many_places",
    "hillsides",
    "local_sea",
    "tail_dependence",
    "gaussian_copula",
    "max_stable",
    "hot_and_dry",
    "joint_flow",
    "heavy_base",
    "detection",
    "on_off",
    "overpasses",
    "panel_filter",
    "is_it_on",
    "etas",
    "space_residuals",
    "space_time_rate",
    "space_time_marks",
    "space_time_ode",
    "space_time_gp",
    "randomness",
    "covariates",
    "lgcp",
    "burned",
    "cube_maxima",
    "every_cell",
    "reanalysis_maps",
    "station_or_cell",
    "july_2022",
    "valencia_rain",
    "marine_heatwaves",
    "winter_storms",
    "methane_source",
    "aftershock_forecast",
    "fire_season",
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


def test_every_reference_is_closed_and_listed_once() -> None:
    """One entry without its last brace, and no page of the site finds its citations."""
    text = GP.with_name("references.bib").read_text(encoding="utf-8")
    entries = re.split(r"(?=^@)", text, flags=re.MULTILINE)[1:]
    keys = [entry[entry.index("{") + 1 : entry.index(",")] for entry in entries]
    open_ones = [
        key
        for key, entry in zip(keys, entries, strict=True)
        if entry.count("{") != entry.count("}") or not entry.rstrip().endswith("}")
    ]
    assert not open_ones
    assert len(keys) == len(set(keys))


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


def _holds_the_same_figures(
    folder: Path, pages: str, name: str, names: tuple[str, ...] = ()
) -> None:
    # `space_time*` also finds the pages of `space_time_rate`, a tutorial of its own.
    longer = tuple(f"xev_{n}" for n in names if n.startswith(f"{name}_"))
    module = (folder / "figures" / f"{name}.mjs").read_text(encoding="utf-8")
    listed = re.search(r"^const FIGURES = \{(.*?)\};$", module, re.MULTILINE)
    assert listed is not None
    asked = set()
    for page in folder.glob(pages):
        if page.name.startswith(longer):
            continue
        text = page.read_text(encoding="utf-8")
        blocks = WIDGET.findall(text)
        assert len(blocks) == text.count("{anywidget}"), page.name
        for source, model in blocks:
            assert source == name, page.name
            figure = json.loads(model)
            assert figure["alt"], page.name
            asked.add(figure["figure"])
    assert asked == {one.strip() for one in listed[1].split(",")}


@pytest.mark.parametrize("name", WRITTEN)
def test_a_tutorial_and_its_module_hold_the_same_figures(name: str) -> None:
    _holds_the_same_figures(GP, f"gp_{name}*.md", name)


@pytest.mark.parametrize("name", EXTREMES)
def test_an_extremes_tutorial_and_its_module_hold_the_same_figures(name: str) -> None:
    _holds_the_same_figures(XTREME, f"xev_{name}*.md", name, EXTREMES)
