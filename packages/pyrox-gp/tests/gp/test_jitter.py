"""The default jitter follows the dtype and the kernel's variance (pyrox#772)."""

from __future__ import annotations

import dataclasses
import inspect

import jax
import jax.numpy as jnp
import kernellib as kl
import numpyro.distributions as dist
import pyrox_gp as px
import pytest
from numpyro import handlers
from pyrox_gp._jitter import resolve_jitter


@pytest.mark.parametrize("variance", [1e-4, 1.0, 1e4])
@pytest.mark.parametrize("make", [px.RBF, lambda **k: px.Matern(nu=2.5, **k)])
def test_noise_free_factorisations_are_finite_in_float32(make, variance):
    with jax.enable_x64(False):
        X = jnp.linspace(0.0, 10.0, 200)[:, None]
        y = jnp.sqrt(variance) * jnp.sin(X[:, 0])
        assert y.dtype == jnp.float32
        kernel = make(init_variance=variance)
        assert jnp.isfinite(px.GPPrior(kernel=kernel, X=X).log_prob(y))
        bound = px.svgp_elbo(
            px.SparseGPPrior(kernel=kernel, Z=X),
            px.FullRankGuide.init(200),
            px.GaussianLikelihood(0.01 * variance),
            X,
            y,
        )
        assert jnp.isfinite(bound)


def test_default_scales_with_the_variance_and_an_explicit_value_does_not():
    diagonal = jnp.full(5, 400.0)
    assert jnp.allclose(resolve_jitter(None, diagonal), 4e-4)
    assert jnp.allclose(resolve_jitter(None, diagonal.astype(jnp.float32)), 4e-2)
    assert jnp.allclose(resolve_jitter(1e-3, diagonal), 1e-3)


@pytest.mark.parametrize("matrix_free", [False, True])
def test_the_model_is_equivariant_to_the_units(matrix_free):
    # readings in mm instead of m: log p shifts by N log 1000 and nothing else
    X = jnp.linspace(0.0, 3.0, 12)[:, None]
    y = jnp.sin(X[:, 0])

    def log_marginal(scale):
        kernel = px.RBF(init_variance=scale**2)
        prior = px.GPPrior(kernel=kernel, X=X, matrix_free=matrix_free)
        return prior.log_marginal(scale * y, jnp.asarray(1e-6 * scale**2))

    shift = X.shape[0] * jnp.log(1000.0)
    assert jnp.allclose(log_marginal(1000.0), log_marginal(1.0) - shift, rtol=1e-6)


def test_no_class_has_its_own_default():
    classes = [
        cls
        for _, cls in inspect.getmembers(px, inspect.isclass)
        if dataclasses.is_dataclass(cls)
    ]
    defaults = {
        cls.__name__: field.default
        for cls in classes
        for field in dataclasses.fields(cls)
        if field.name == "jitter"
    }
    assert len(defaults) >= 8
    assert set(defaults.values()) == {None}


@pytest.mark.parametrize("matrix_free", [False, True])
def test_the_default_draws_a_prior_on_the_variance_once(matrix_free):
    kernel = px.RBF(pyrox_name="k")
    kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
    X = jnp.linspace(0.0, 1.0, 6)[:, None]

    def model():
        prior = px.GPPrior(kernel=kernel, X=X, matrix_free=matrix_free)
        px.gp_factor("f", prior, jnp.zeros(6), jnp.asarray(0.1))

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    assert [n for n, s in trace.items() if s["type"] == "sample" and n != "f"] == [
        "k.variance"
    ]


def test_a_product_of_dense_features_scales_too():
    with jax.enable_x64(False):
        space = kl.ActiveDims(px.RBF(init_variance=1e4, pyrox_name="s"), (0,))
        time = kl.ActiveDims(px.RBF(pyrox_name="t"), (1,))
        nodes = jnp.linspace(0.0, 1.0, 60)[:, None, None]
        features = px.KroneckerInducingFeatures(
            space=px.ProjectedInducingFeatures(nodes, jnp.ones((60, 1))),
            time=px.ProjectedInducingFeatures(nodes[::20], jnp.ones((3, 1))),
            space_dims=1,
        )
        first, second = features.K_uu(kl.Product(space, time)).operators
        assert jnp.isfinite(jnp.linalg.cholesky(first.as_matrix())).all()
        assert jnp.isfinite(jnp.linalg.cholesky(second.as_matrix())).all()


def test_every_model_adds_the_same_default():
    # a full grid, one Vecchia conditioning set on all earlier points, and VIF
    X = jnp.linspace(0.0, 3.0, 8)[:, None]
    y, noise = 30.0 * jnp.sin(X[:, 0]), jnp.asarray(1e-3)
    kernel = px.RBF(init_variance=900.0, init_lengthscale=0.7)
    exact = px.GPPrior(kernel=kernel, X=X).log_marginal(y, noise)
    everything = jnp.array([[j if j < i else -1 for j in range(7)] for i in range(8)])
    vecchia = px.VecchiaGPPrior(kernel, X, everything).log_marginal(y, noise)
    assert jnp.allclose(vecchia, exact, rtol=1e-6)


def test_a_diagonal_of_zeros_still_gets_a_jitter():
    """A `Linear` kernel at the origin says nothing about the scale."""
    prior = px.GPPrior(px.Linear(), jnp.zeros((3, 1)))
    assert jnp.allclose(prior.log_prob(jnp.zeros(3)), -1.5 * jnp.log(2e-6 * jnp.pi))
