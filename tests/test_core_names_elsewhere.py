"""Names of the pyrox core that pyrox-nn and pyrox-lgm define or re-export.

They sit here because a change to either package must run them, and a pull
request runs `packages/pyrox/tests` only when the core itself changes.
"""

import pyrox.inference
import pytest
from pyrox.likelihoods import AbstractObservation


@pytest.mark.parametrize("name", ["LastLayerLaplace", "last_layer_laplace"])
def test_old_laplace_import_warns_and_returns_the_pyrox_nn_object(name):
    pyrox_nn = pytest.importorskip("pyrox_nn")
    with pytest.warns(DeprecationWarning, match=f"from pyrox_nn import {name}"):
        got = getattr(pyrox.inference, name)
    assert got is getattr(pyrox_nn, name)


def test_pyrox_lgm_re_exports_the_core_class():
    lgm = pytest.importorskip("pyrox_lgm")
    assert lgm.AbstractObservation is AbstractObservation
    assert isinstance(lgm.Gaussian(), AbstractObservation)
    assert lgm.Gaussian().latent_dim == 1
