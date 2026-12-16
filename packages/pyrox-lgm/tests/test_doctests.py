"""Run every ``Examples:`` block in pyrox_lgm, so the docs stay executable."""

from __future__ import annotations

import doctest
import importlib
import pkgutil

import pyrox_lgm
import pytest


MODULES = sorted(
    m.name for m in pkgutil.walk_packages(pyrox_lgm.__path__, prefix="pyrox_lgm.")
)


# These examples run whole fits (6 to 27 s, most of it compilation): slow tier.
_SLOW = {
    "pyrox_lgm._components._areal",
    "pyrox_lgm._components._temporal",
    "pyrox_lgm._condition",
    "pyrox_lgm._diagnostics",
    "pyrox_lgm._inla",
    "pyrox_lgm._model",
    "pyrox_lgm._numpyro",
}


@pytest.mark.parametrize(
    "name",
    [pytest.param(m, marks=pytest.mark.slow) if m in _SLOW else m for m in MODULES],
)
def test_doctests(name):
    result = doctest.testmod(
        importlib.import_module(name), optionflags=doctest.ELLIPSIS
    )
    assert result.failed == 0
