"""The equation bank (docs/equations.md) is current; the tutorials keep its rules.

Every display equation in ``docs/notebooks/NN_<part>/`` carries a label of the form
``eq-<topic>-<name>``, sits on one source line, and is written only once; a page
that needs it again references the label. ``scripts/equations.py`` collects them
into the bank; these tests run its checks.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.docs


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "equations.py"

_spec = importlib.util.spec_from_file_location("equations", SCRIPT)
assert _spec is not None
assert _spec.loader is not None
equations = importlib.util.module_from_spec(_spec)
# dataclasses look their module up in sys.modules while the class is built
sys.modules["equations"] = equations
_spec.loader.exec_module(equations)


def test_tutorials_keep_the_equation_rules() -> None:
    broken = equations.problems(equations.collect())
    assert not broken, "\n".join(broken)


def test_equation_bank_is_current() -> None:
    current = equations.BANK.read_text(encoding="utf-8")
    assert current == equations.render(equations.collect()), (
        "docs/equations.md is stale: run `uv run poe equations`"
    )


def test_repeated_equation_is_caught() -> None:
    first = equations.Equation("eq-a-one", "a = b", "p1", "P1", "s")
    again = equations.Equation("eq-a-two", "a  =  b", "p2", "P2", "s")
    unlabelled = equations.Equation(None, "c = d", "p2", "P2", "s")
    broken = equations.problems([first, again, unlabelled])
    assert any("repeats eq-a-one" in message for message in broken)
    assert any("without a label" in message for message in broken)
