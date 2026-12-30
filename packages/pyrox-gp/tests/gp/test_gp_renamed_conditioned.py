"""Renamed or merged names keep their old names as aliases (pyrox#516, pyrox#856)."""

from __future__ import annotations

import subprocess
import sys

import jax.numpy as jnp
import kernellib as kl
import pyrox_gp
import pytest
from numpyro import handlers


# old → new
RENAMED = {
    "NonGaussConditionedGP": "ConditionedNonGaussGP",
    "MultiOutputConditionedGP": "ConditionedMultiOutputGP",
}


@pytest.mark.parametrize(("old", "new"), RENAMED.items())
def test_an_old_name_warns_and_is_the_new_object(old, new):
    with pytest.warns(DeprecationWarning, match=rf"use pyrox_gp\.{new}"):
        alias = getattr(pyrox_gp, old)
    assert alias is getattr(pyrox_gp, new)
    assert new in pyrox_gp.__all__
    assert old not in pyrox_gp.__all__


@pytest.mark.parametrize("old", ["mo_gp_factor", "oilmm_factor"])
def test_an_old_factor_takes_its_old_arguments(old):
    """Both called the readings ``Y``, and `gp_factor` calls them ``y``."""
    X = jnp.linspace(0.0, 1.0, 5)[:, None]
    W = jnp.eye(2)[:, :1]
    kernel = kl.RBF(lengthscale=0.4)
    prior = pyrox_gp.OrthogonalMixingGPPrior((pyrox_gp.GPPrior(kernel, X),), W)
    with pytest.warns(DeprecationWarning, match=r"use pyrox_gp\.gp_factor"):
        factor = getattr(pyrox_gp, old)
    model = lambda: factor("y", prior, Y=X @ jnp.ones((1, 2)), noise_var=0.1)
    got = handlers.trace(model).get_trace()["y"]["fn"].log_factor
    assert got == prior.log_marginal(X @ jnp.ones((1, 2)), 0.1)
    assert old not in pyrox_gp.__all__


def test_from_import_of_an_old_name_still_works():
    with pytest.warns(DeprecationWarning):
        from pyrox_gp import NonGaussConditionedGP
    assert NonGaussConditionedGP is pyrox_gp.ConditionedNonGaussGP


def test_importing_pyrox_gp_emits_no_deprecation_warning():
    code = (
        "import warnings; "
        "warnings.simplefilter('error', DeprecationWarning); "
        "import pyrox_gp"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
