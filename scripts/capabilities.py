"""Generate, or check, the capability index: every public name in pyrox.

``docs/capabilities.md`` lists each public object of the six indexed packages once,
at its public home, grouped by the module that defines it, with the first
sentence of its docstring. It then lists the public API of the GeoML
libraries the packages build on (gaussx, kernellib, geonnax, functax). Agents and
people search it before writing a helper ("Reuse before you write" in
``AGENTS.md``).

Usage::

    make capabilities                                   # rewrite the index
    uv run python scripts/capabilities.py --check       # fail if stale

``packages/pyrox/tests/test_capabilities.py`` runs the check. Run it in the
full environment (``make install``: every package and group; pandas comes
from the dev group); the
``pyrox_nn.api`` / ``pyrox_nn.preprocessing`` namespaces need pandas. The
upstream sections depend on the installed versions, which the index records;
when they differ from the installed ones, only the pyrox part is compared.

``--check`` also fails when two pyrox packages export the same name for
different objects, or a pyrox package exports a name an upstream library
exports for something else, unless ``ALLOWED_SHARED_NAMES`` gives the reason.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import inspect
import re
import sys
import types
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "docs" / "capabilities.md"

# Public homes, in order: (distribution, [public modules]). ``pyrox._core``
# is the public home of the bridge despite its underscore.
PACKAGES: dict[str, list[str]] = {
    "pyrox": ["pyrox._core", "pyrox.inference", "pyrox.likelihoods"],
    "pyrox-gp": ["pyrox_gp"],
    "pyrox-nn": ["pyrox_nn", "pyrox_nn.api", "pyrox_nn.preprocessing"],
    "pyrox-lgm": ["pyrox_lgm"],
    "pyrox-ssm": ["pyrox_ssm", "pyrox_ssm.flows", "pyrox_ssm.ensemble"],
    # The subpackages are the canonical homes (one API page each); the
    # top-level namespace only re-exports from two of them, so it comes last.
    "pyrox-xtreme": [
        "pyrox_xtreme.distributions",
        "pyrox_xtreme.primitives",
        "pyrox_xtreme.extraction",
        "pyrox_xtreme.point_processes",
        "pyrox_xtreme.point_processes.primitives",
        "pyrox_xtreme.point_processes.operators",
        "pyrox_xtreme.point_processes.distributions",
        "pyrox_xtreme.simulations",
        "pyrox_xtreme",
    ],
}

UPSTREAM: dict[str, list[str]] = {
    "gaussx": ["gaussx"],
    "kernellib": ["kernellib", "kernellib.functional"],
    "geonnax": ["geonnax", "geonnax.geo"],
    "functax": [
        "functax.basis.features",
        "functax.basis.fourier",
        "functax.basis.sphere",
        "functax.basis.slepian",
        "functax.basis.local",
        "functax.basis.polynomial",
        "functax.basis.vector",
        "functax.basis.eigen",
        "functax.geometry",
        "functax.interp",
    ],
}
UPSTREAM_BLURB = {
    "gaussx": (
        "Structured linear algebra and Gaussians: solve / logdet / Cholesky on"
        " structured operators, Gaussian densities and KLs, GP conditioning,"
        " Kalman filters, quadrature. Use it instead of `jnp.linalg` or"
        " `cho_solve` on a covariance."
    ),
    "kernellib": (
        "Kernels (`AbstractKernel`, stationary and dot-product families),"
        " kernel operators and the pure kernel functions in"
        " `kernellib.functional`. pyrox-gp's kernels wrap these."
    ),
    "geonnax": (
        "Deterministic Equinox network cores and encoders. pyrox-nn wraps a"
        " geonnax core and swaps its parameters for sites."
    ),
    "functax": (
        "Bases (Fourier, spherical-harmonic, Slepian, local, …) in one family"
        " module each, grids and point sets, and interpolation plans with"
        " their sparse stencils. pyrox-gp and pyrox-nn take their bases from"
        " it; pyrox-lgm's grid `SPDE.project_points` is a `functax.interp`"
        " `Linear` plan."
    ),
}

# Names two homes may share, and why. Everything else that collides fails
# ``--check``.
_KERNEL = (
    "pyrox_gp's kernels are Parameterized wrappers of the kernellib kernel of"
    " the same name (priors and guides on its hyperparameters); "
    "`frozen()` returns the kernellib one"
)
_LIKELIHOOD = (
    "pyrox_gp's likelihoods are the NumPyro-facing observation models of the"
    " GP stack; gaussx's same-named classes are the quadrature likelihoods"
    " they are built on"
)
_GEONNAX = (
    "pyrox_nn's Bayesian layer wraps the deterministic geonnax core of the"
    " same name and swaps its parameters for sites"
)
ALLOWED_SHARED_NAMES: dict[str, str] = {
    "uncertain_bgplvm_predict": (
        "pyrox_gp's uncertain-input predictions moved from gaussx (pyrox#605);"
        " gaussx v0.8.4, which pyrox pins, still has its copy, and gaussx#910"
        " removes it"
    ),
    "uncertain_gp_predict": (
        "pyrox_gp's uncertain-input predictions moved from gaussx (pyrox#605);"
        " gaussx v0.8.4, which pyrox pins, still has its copy, and gaussx#910"
        " removes it"
    ),
    "uncertain_gp_predict_mc": (
        "pyrox_gp's uncertain-input predictions moved from gaussx (pyrox#605);"
        " gaussx v0.8.4, which pyrox pins, still has its copy, and gaussx#910"
        " removes it"
    ),
    "uncertain_svgp_predict": (
        "pyrox_gp's uncertain-input predictions moved from gaussx (pyrox#605);"
        " gaussx v0.8.4, which pyrox pins, still has its copy, and gaussx#910"
        " removes it"
    ),
    "uncertain_vgp_predict": (
        "pyrox_gp's uncertain-input predictions moved from gaussx (pyrox#605);"
        " gaussx v0.8.4, which pyrox pins, still has its copy, and gaussx#910"
        " removes it"
    ),
    "lonlat_to_cartesian3d": (
        "pyrox_nn.lonlat_to_cartesian3d wraps functax.geometry.lonlat_to_unit with"
        " pyrox-nn's default unit; geonnax.geo's copy is a forwarding path that"
        " geonnax removes (jejjohnson/geonnax#177)"
    ),
    "Kernel": (
        "pyrox_gp.Kernel is kernellib's AbstractKernel, the base of the GP"
        " kernels; functax.interp.Kernel is the cross-kernel protocol its"
        " kernel interpolation schemes take."
    ),
    "SphericalHarmonicFeatures": (
        "pyrox_nn's layer samples Bayesian weights on the harmonics; kernellib's"
        " is the deterministic feature map of the same name."
    ),
    "funk_hecke_coefficients": (
        "pyrox_gp's name is a deprecated alias: it resolves a kernel's priors and"
        " calls kernellib's."
    ),
    **dict.fromkeys(
        [
            "Constant",
            "Cosine",
            "Linear",
            "Matern",
            "Periodic",
            "Polynomial",
            "RBF",
            "RationalQuadratic",
            "White",
        ],
        _KERNEL,
    ),
    **dict.fromkeys(
        [
            "BernoulliLikelihood",
            "GaussianLikelihood",
            "HeteroscedasticGaussianLikelihood",
            "PoissonLikelihood",
            "SoftmaxLikelihood",
            "StudentTLikelihood",
        ],
        _LIKELIHOOD,
    ),
    **dict.fromkeys(
        [
            "DenseRank1",
            "GaussianRegressionHead",
            "LayerNormEnsemble",
            "MCSigmoidDenseFA",
            "MCSoftmaxDenseFA",
            "MultiHeadAttentionBE",
            "RandomFeatureGaussianProcess",
        ],
        _GEONNAX,
    ),
    "Kronecker": (
        "pyrox_lgm.Kronecker is the R-INLA `group` component combinator; it"
        " builds a gaussx.Kronecker precision"
    ),
    "OrthogonalRandomFeatures": (
        "pyrox_nn re-exports geonnax's feature layer; kernellib's is its"
        " kernel-approximation feature map"
    ),
}

_AUTOREF = re.compile(r"\[([^\]]+)\]\[[^\]]*\]")
# A full stop that ends a sentence (not "e.g." / "i.e." / "etc.").
_SENTENCE_END = re.compile(r"(?<!e\.g)(?<!i\.e)(?<!etc)\.\s+(?=[A-Z])")
UPSTREAM_MARKER = "<!-- upstream -->"


def _first_line(text: str) -> str:
    """The docstring's summary: its first sentence, on one line."""
    paragraph = text.strip().split("\n\n")[0]
    line = " ".join(part.strip() for part in paragraph.splitlines())
    # mkdocs-autorefs links resolve only in the docs that wrote them.
    line = _AUTOREF.sub(r"\1", line)
    sentence = _SENTENCE_END.split(line, maxsplit=1)[0]
    if sentence != line:
        line = sentence + "."
    if len(line) > 160:
        line = line[:157].rstrip() + "..."
    return line.replace("|", "\\|")


def _kind(obj: object) -> str:
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "function"
    return "constant"


def _origin(obj: object) -> str:
    module = getattr(obj, "__module__", None)
    if not isinstance(module, str) or not (callable(obj) or inspect.isclass(obj)):
        module = type(obj).__module__
    return module


def _summary(obj: object, *, home: str) -> str:
    origin = _origin(obj).split(".")[0]
    if origin != home:
        return f"Re-exported from `{origin}`."
    if not callable(obj):
        value = repr(obj)
        return f"`{value if len(value) <= 60 else value[:57] + '...'}`".replace(
            "|", "\\|"
        )
    return _first_line(inspect.getdoc(obj) or "")


def _public(module: types.ModuleType) -> list[str]:
    names = getattr(module, "__all__", None)
    if names is None:
        names = [n for n in dir(module) if not n.startswith("_")]
    return [
        n
        for n in names
        if not n.startswith("__")
        and not isinstance(getattr(module, n, None), types.ModuleType)
    ]


def _module_title(name: str) -> str:
    module = sys.modules.get(name) or importlib.import_module(name)
    return _first_line(module.__doc__ or "")


def _xtreme_wrapper_pair(homes: dict[str, object]) -> bool:
    """Each NumPyro wrapper in ``pyrox_xtreme.point_processes.distributions``
    is named after the equinox operator it wraps in
    ``pyrox_xtreme.point_processes.operators`` (``HomogeneousPoissonProcess``, ...).
    """
    layers = sorted(p.rsplit(".", 1)[0] for p in homes)
    return layers == [
        "pyrox_xtreme.point_processes.distributions",
        "pyrox_xtreme.point_processes.operators",
    ]


def collect() -> tuple[dict[str, dict[str, list[tuple]]], list[str]]:
    """``{dist: {home: [(name, kind, summary, defining module)]}}`` + clashes."""
    index: dict[str, dict[str, list[tuple]]] = defaultdict(lambda: defaultdict(list))
    owners: dict[str, dict[str, object]] = defaultdict(dict)
    seen: set[int] = set()
    for dist, modules in PACKAGES.items():
        home_pkg = modules[0].split(".")[0]
        for module_name in modules:
            module = importlib.import_module(module_name)
            for name in _public(module):
                obj = getattr(module, name)
                owners[name][f"{module_name}.{name}"] = obj
                if id(obj) in seen and not isinstance(obj, int | float | str):
                    continue
                seen.add(id(obj))
                index[dist][module_name].append(
                    (name, _kind(obj), _summary(obj, home=home_pkg), _origin(obj))
                )
    clashes = []
    for name, homes in sorted(owners.items()):
        if name in ALLOWED_SHARED_NAMES or _xtreme_wrapper_pair(homes):
            continue
        if len({id(o) for o in homes.values()}) > 1:
            clashes.append(f"{name}: {', '.join(sorted(homes))}")
    for modules in UPSTREAM.values():
        for module_name in modules:
            try:
                upstream = importlib.import_module(module_name)
            except ImportError:
                continue
            for name in _public(upstream):
                if name in ALLOWED_SHARED_NAMES:
                    continue
                for path, obj in owners.get(name, {}).items():
                    if obj is not getattr(upstream, name):
                        clashes.append(f"{name}: {path} shadows {module_name}.{name}")
    return index, clashes


def _table(rows: list[tuple]) -> list[str]:
    out = ["| Name | Kind | What it does |", "|---|---|---|"]
    out += [f"| `{r[0]}` | {r[1]} | {r[2]} |" for r in rows]
    return [*out, ""]


def _pyrox_part() -> tuple[list[str], int]:
    index, _ = collect()
    out: list[str] = []
    total = 0
    for dist, modules in PACKAGES.items():
        out += [f"## `{dist}`", ""]
        for module_name in modules:
            rows = index[dist][module_name]
            total += len(rows)
            out += [f"### `{module_name}`", ""]
            # Flat facades are grouped by the private module that defines
            # each name: one concept per group (kernels, guides, ...).
            groups: dict[str, list[tuple]] = defaultdict(list)
            for row in rows:
                origin = row[3]
                local = origin.startswith(module_name.split(".")[0])
                groups[origin if local else "re-exported"].append(row)
            if len(groups) == 1:
                out += _table(sorted(rows))
                continue
            for origin in sorted(groups, key=lambda o: (o == "re-exported", o)):
                title = (
                    "Re-exported from upstream"
                    if origin == "re-exported"
                    else f"{_module_title(origin)} (`{origin}`)"
                )
                out += [f"#### {title}", "", *_table(sorted(groups[origin]))]
    return out, total


def _upstream_part() -> list[str]:
    out: list[str] = []
    for package, modules in UPSTREAM.items():
        out += [f"## Upstream: `{package}`", "", UPSTREAM_BLURB[package], ""]
        for module_name in modules:
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                continue
            rows = []
            for name in sorted(_public(module)):
                obj = getattr(module, name)
                rows.append((name, _kind(obj), _summary(obj, home=package)))
            out += [f"### `{module_name}`", "", *_table(rows)]
    return out


def _versions() -> str:
    return ", ".join(f"{p} {importlib.metadata.version(p)}" for p in UPSTREAM)


def render() -> str:
    pyrox_part, total = _pyrox_part()
    out = [
        "# Capability index",
        "",
        "<!-- Generated by scripts/capabilities.py — do not edit by hand. -->",
        "",
        f"Every public name in the six indexed pyrox packages ({total} of them), each",
        "listed once at its public home and grouped by the module that defines",
        "it, with the first sentence of its docstring; then the public API of",
        "gaussx, kernellib, geonnax and functax, which the packages build on.",
        "Search this page before writing a helper: if what you need is here,",
        "compose it; if it is almost here, extend it where it lives. Regenerate with",
        "`make capabilities` after changing a public API",
        "(`packages/pyrox/tests/test_capabilities.py` checks it is current).",
        "",
        *pyrox_part,
        UPSTREAM_MARKER,
        "",
        f"Listed at {_versions()}.",
        "",
        *_upstream_part(),
    ]
    return "\n".join(out).rstrip() + "\n"


def stale(current: str, text: str) -> bool:
    """Whether ``current`` differs from ``text`` where it is comparable.

    The upstream sections are compared only when the recorded versions match
    the installed ones; the pyrox part always is.
    """
    if current == text:
        return False
    if f"Listed at {_versions()}." in current:
        return True
    return current.partition(UPSTREAM_MARKER)[0] != text.partition(UPSTREAM_MARKER)[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if stale")
    args = parser.parse_args()
    text = render()
    status = 0
    _, clashes = collect()
    if clashes:
        print("Names bound to different objects in two homes:")
        print("\n".join(f"  {c}" for c in clashes))
        print("Rename one, or add it to ALLOWED_SHARED_NAMES with a reason.")
        status = 1
    if args.check:
        current = INDEX.read_text(encoding="utf-8") if INDEX.exists() else ""
        if stale(current, text):
            print(f"{INDEX.relative_to(ROOT)} is stale; run `make capabilities`")
            status = 1
    else:
        INDEX.write_text(text, encoding="utf-8")
        print(f"wrote {INDEX.relative_to(ROOT)}")
    return status


if __name__ == "__main__":
    sys.exit(main())
