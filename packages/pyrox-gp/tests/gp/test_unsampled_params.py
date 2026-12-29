"""`pyrox.inference.unsampled_params` on kernels with and without priors (gh-811)."""

import jax.numpy as jnp
import numpyro.distributions as dist
import pyrox_gp as pg
from pyrox.inference import unsampled_params


X = jnp.linspace(0.0, 1.0, 5)[:, None]
Y = jnp.sin(X[:, 0])


def _model(kernel):
    def model(X, y=None):
        pg.gp_factor("y", pg.GPPrior(kernel, X), y, jnp.asarray(0.1))

    return model


def test_a_kernel_without_priors_is_listed():
    names = unsampled_params(_model(pg.RBF()), X, y=Y)
    assert sorted(names) == ["RBF.lengthscale", "RBF.variance"]


def test_a_kernel_with_priors_is_not():
    kernel = pg.RBF()
    kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
    assert unsampled_params(_model(kernel), X, y=Y) == ("RBF.lengthscale",)
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    assert unsampled_params(_model(kernel), X, y=Y) == ()
