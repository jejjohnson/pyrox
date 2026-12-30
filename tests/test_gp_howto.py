"""The how-to page's code runs, and its tables say what the code computes."""

import re
from pathlib import Path

import pytest


PAGE = Path(__file__).resolve().parents[1] / "docs" / "gp_howto.md"
if not PAGE.is_file():
    pytest.skip("the docs are not present", allow_module_level=True)


def _table(text: str, header: str) -> dict[str, list[float]]:
    """The rows below the header that starts with ``header``."""
    body = text.split(f"| {header} |")[1].split("\n\n")[0].splitlines()[2:]
    cells = [[cell.strip() for cell in row.strip("| ").split("|")] for row in body]
    return {name: [float(value) for value in values] for name, *values in cells}


@pytest.mark.slow
def test_the_code_gives_the_tables():
    text = PAGE.read_text()
    ns: dict = {}
    exec("\n".join(re.findall(r"```python\n(.*?)```", text, re.S)), ns)

    fits = _table(text, "Inducing points")
    assert set(fits) == {str(m) for m in ns["rows"]}
    for num_inducing, row in ns["rows"].items():
        # printed to one decimal; the rest is the rounding of another machine
        assert fits[str(num_inducing)] == pytest.approx(list(row.values()), abs=0.11)

    scores = _table(text, "Fit")
    assert set(scores) == set(ns["scores"])
    for name, row in ns["scores"].items():
        assert scores[name] == pytest.approx(list(row.values()), abs=0.02)
