"""Tests for the deep GP layers and their two objectives."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpy as np
import numpyro.distributions as dist
import pytest
from gaussx_infer import GaussHermiteIntegrator
from numpyro import handlers
from pyrox_gp import (
    RBF,
    DeepGP,
    DeepPathwiseSampler,
    DistLikelihood,
    GaussianLikelihood,
    InducingLayer,
    Periodic,
    RandomFeatureLayer,
    SigmaPoints,
    SparseGPPrior,
    WhitenedGuide,
    deep_gp_elbo,
    deep_sigma_point_objective,
    svgp_elbo,
)


X = jnp.linspace(-1.0, 1.0, 7)[:, None]
Y = jnp.sin(3.0 * X[:, 0])
NOISE = GaussianLikelihood(0.1)


def _prior(num_inducing: int = 4) -> SparseGPPrior:
    Z = jnp.linspace(-1.0, 1.0, num_inducing)[:, None]
    return SparseGPPrior(kl.RBF(lengthscale=0.6, variance=0.7), Z=Z)


def _guides(key: jax.Array, outputs: int, weights: int) -> WhitenedGuide:
    mean, root = jr.split(key)
    return WhitenedGuide(
        jr.normal(mean, (outputs, weights)),
        jnp.tril(0.2 * jr.normal(root, (outputs, weights, weights)))
        + 0.5 * jnp.eye(weights),
    )


def _inducing(key: jax.Array, outputs: int = 1, *, linear=None) -> InducingLayer:
    prior = _prior()
    return InducingLayer(prior, _guides(key, outputs, prior.num_inducing), linear)


def _features(
    key: jax.Array, inputs: int, outputs: int, *, linear=None
) -> RandomFeatureLayer:
    draw, guide = jr.split(key)
    layer = RandomFeatureLayer.init(
        draw, RBF(), inputs, outputs, num_features=3, linear=linear
    )
    return eqx.tree_at(lambda one: one.guide, layer, _guides(guide, outputs, 6))


def _two_layers() -> DeepGP:
    first, second = jr.split(jr.key(0))
    return DeepGP([_inducing(first, linear=jnp.eye(1)), _features(second, 1, 1)])


def test_inducing_layer_is_a_sparse_gp_for_each_output():
    linear = jnp.array([[1.5, -0.5]])
    layer = _inducing(jr.key(1), 2, linear=linear)
    mean, var = layer(X)
    for p in range(2):
        guide = WhitenedGuide(layer.guide.mean[p], layer.guide.scale_tril[p])
        want_mean, want_var = layer.prior.condition(guide).predict(X)
        assert jnp.allclose(mean[:, p], want_mean + X @ linear[:, p], atol=1e-12)
        assert jnp.allclose(var[:, p], want_var, atol=1e-12)
    kls = [
        WhitenedGuide(m, L).kl_divergence(None)
        for m, L in zip(layer.guide.mean, layer.guide.scale_tril, strict=True)
    ]
    assert jnp.allclose(layer.kl_divergence(), sum(kls))


def test_feature_layer_is_a_bayesian_linear_regression_on_its_features():
    layer = _features(jr.key(2), 1, 2, linear=jnp.array([[0.3, 2.0]]))
    mean, var = layer(X)
    phi = layer.features(X)
    for p in range(2):
        root = layer.guide.scale_tril[p]
        want = phi @ layer.guide.mean[p] + X @ layer.linear[:, p]
        assert jnp.allclose(mean[:, p], want, atol=1e-12)
        cov = phi @ root @ root.T @ phi.T
        assert jnp.allclose(var[:, p], jnp.diag(cov), atol=1e-12)


def test_feature_products_approach_the_kernel():
    kernel = RBF(init_variance=1.7, init_lengthscale=0.4)
    total = jnp.zeros((7, 7))
    for key in jr.split(jr.key(0), 40):
        phi = RandomFeatureLayer.init(key, kernel, 1, 1, num_features=100).features(X)
        total += phi @ phi.T
        # a wave has the same variance everywhere, whatever its frequency
        assert jnp.allclose(jnp.diag(phi @ phi.T), 1.7, atol=1e-12)
    # Monte Carlo error of σ² ∑ cos / F: at most 1.7 / √4,000 = 0.027, times 4
    assert jnp.allclose(total / 40, kernel(X, X), atol=0.11)


def test_feature_layer_needs_a_spectral_sampler():
    with pytest.raises(NotImplementedError):
        RandomFeatureLayer.init(jr.key(0), Periodic(), 1, 1)


def test_layers_start_at_the_prior():
    for layer in (
        InducingLayer.init(_prior(), 2),
        RandomFeatureLayer.init(jr.key(0), RBF(), 1, 2, num_features=5),
    ):
        assert jnp.allclose(layer.kl_divergence(), 0.0, atol=1e-12)
        mean, var = layer(X)
        assert jnp.allclose(mean, 0.0)
        kernel_diag = 0.7 if isinstance(layer, InducingLayer) else 1.0
        assert jnp.allclose(var, kernel_diag, atol=1e-5)  # the jitter on K_ZZ


def test_entries_above_the_diagonal_do_nothing():
    deep = _two_layers()
    messy = eqx.tree_at(
        lambda d: d.layers[0].guide.scale_tril, deep, replace_fn=lambda L: L + 5.0
    )
    clean = eqx.tree_at(
        lambda d: d.layers[0].guide.scale_tril,
        deep,
        replace_fn=lambda L: jnp.tril(L + 5.0),
    )
    assert jnp.allclose(
        deep_gp_elbo(messy, NOISE, X, Y, jr.key(0)),
        deep_gp_elbo(clean, NOISE, X, Y, jr.key(0)),
    )


@pytest.mark.parametrize("num_data", [None, 70])
def test_one_layer_is_svgp(num_data):
    layer = _inducing(jr.key(3))
    guide = WhitenedGuide(layer.guide.mean[0], layer.guide.scale_tril[0])
    want = svgp_elbo(layer.prior, guide, NOISE, X, Y, num_data=num_data)
    got = deep_gp_elbo(
        DeepGP([layer]), NOISE, X, Y, jr.key(0), num_samples=3, num_data=num_data
    )
    assert jnp.allclose(got, want, atol=1e-10)


def test_one_layer_sigma_objective_is_the_predictive_likelihood():
    deep = DeepGP([_inducing(jr.key(3))])
    mean, var = deep.layers[0](X)
    fit = dist.Normal(mean[:, 0], jnp.sqrt(var[:, 0] + 0.1)).log_prob(Y).sum()
    sigma = SigmaPoints(jnp.zeros((3, 0)), jnp.array([0.0, 1.0, -1.0]))
    got = deep_sigma_point_objective(deep, sigma, NOISE, X, Y, beta=0.3, num_data=14)
    assert jnp.allclose(got, 2 * fit - 0.3 * deep.kl_divergence(), atol=1e-10)


def test_propagate_follows_the_layers_by_hand():
    deep = _two_layers()
    noise = jr.normal(jr.key(5), (3, 7, 1))
    mean, var = deep.propagate(X, noise)
    inner_mean, inner_var = deep.layers[0](X)
    for s in range(3):
        want = deep.layers[1](inner_mean + jnp.sqrt(inner_var) * noise[s])
        assert jnp.allclose(mean[s], want[0], atol=1e-12)
        assert jnp.allclose(var[s], want[1], atol=1e-12)
    # one row for all inputs is the same row for each of them
    shared = deep.propagate(X, noise[:, :1])
    repeated = deep.propagate(X, jnp.repeat(noise[:, :1], 7, axis=1))
    assert jnp.allclose(shared[0], repeated[0])


def test_elbo_averages_to_the_quadrature_over_the_hidden_layer():
    deep = _two_layers()
    points, weights = np.polynomial.hermite_e.hermegauss(40)
    weights = weights / weights.sum()
    mean, var = deep.propagate(X, jnp.asarray(points)[:, None, None])
    each = (
        dist.Normal(mean[..., 0], jnp.sqrt(0.1)).log_prob(Y) - 0.5 * var[..., 0] / 0.1
    )
    want = (jnp.asarray(weights) @ each).sum() - deep.kl_divergence()
    draws = eqx.filter_vmap(lambda key: deep_gp_elbo(deep, NOISE, X, Y, key))(
        jr.split(jr.key(0), 4000)
    )
    error = draws.std() / jnp.sqrt(4000)
    assert abs(draws.mean() - want) < 4 * error


def test_sigma_objective_is_above_the_elbo_on_the_same_points():
    """The logarithm outside wins, over the ways through and over the last layer."""
    deep = _two_layers()
    noise = jr.normal(jr.key(8), (20, X.shape[0], deep.hidden_width))
    above = deep.log_predictive(X, Y, noise, NOISE).sum() - deep.kl_divergence()
    assert above > deep_gp_elbo(deep, NOISE, X, Y, jr.key(8), num_samples=20)


def test_non_gaussian_likelihood_needs_an_integrator():
    likelihood = DistLikelihood(lambda f: dist.Bernoulli(logits=f))
    deep, y = _two_layers(), (Y > 0).astype(float)
    with pytest.raises(ValueError, match="integrator"):
        deep_gp_elbo(deep, likelihood, X, y, jr.key(0))
    value = deep_gp_elbo(
        deep, likelihood, X, y, jr.key(0), integrator=GaussHermiteIntegrator(order=10)
    )
    assert jnp.isfinite(value)


def test_sigma_points_have_the_moments_of_a_standard_normal():
    sigma = SigmaPoints.init(jr.key(0), num_points=6, width=3)
    weights = jnp.exp(sigma.log_weights)
    assert jnp.allclose(weights.sum(), 1.0)
    assert jnp.allclose(weights @ sigma.points, 0.0, atol=1e-12)
    assert jnp.allclose(weights @ sigma.points**2, 1.0, atol=1e-12)


def test_wrong_shapes_are_refused():
    deep = _two_layers()
    with pytest.raises(ValueError, match="hidden output"):
        deep.propagate(X, jnp.zeros((1, 7, 2)))
    with pytest.raises(ValueError, match="one output"):
        deep_gp_elbo(DeepGP([_inducing(jr.key(0), 2)]), NOISE, X, Y, jr.key(0))
    with pytest.raises(ValueError, match="at least one"):
        DeepGP([])
    with pytest.raises(ValueError, match="num_points"):
        SigmaPoints.init(jr.key(0), 1, 1)


def test_gradients_are_finite_where_a_hidden_variance_is_zero():
    deep = _two_layers()
    deep = eqx.tree_at(
        lambda d: (d.layers[0].prior.jitter, d.layers[0].guide.scale_tril),
        deep,
        (1e-12, 1e-9 * jnp.eye(4)[None]),
        is_leaf=lambda leaf: leaf is None,
    )
    at_inducing = deep.layers[0].prior.Z
    sigma = SigmaPoints.init(jr.key(0), 4, 1)

    @eqx.filter_jit
    @eqx.filter_grad
    def slope(both):
        stack, points = both
        return deep_sigma_point_objective(
            stack, points, NOISE, at_inducing, jnp.ones(4)
        ) + deep_gp_elbo(stack, NOISE, at_inducing, jnp.ones(4), jr.key(0))

    leaves = jax.tree.leaves(eqx.filter(slope((deep, sigma)), eqx.is_array))
    assert leaves and all(jnp.isfinite(leaf).all() for leaf in leaves)


def test_frequencies_are_not_trained():
    deep = _two_layers()
    slope = eqx.filter_grad(lambda d: deep_gp_elbo(d, NOISE, X, Y, jr.key(0)))(deep)
    assert jnp.all(slope.layers[1].frequencies == 0.0)
    assert jnp.abs(slope.layers[1].lengthscale) > 0.0


def test_layers_that_share_a_kernel_share_one_draw_of_its_settings():
    kernel = RBF(pyrox_name="shared")
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    prior = SparseGPPrior(kernel, Z=_prior().Z)
    deep = DeepGP([InducingLayer.init(prior, 1), InducingLayer.init(prior, 1)])
    with handlers.trace() as sites, handlers.seed(rng_seed=0):
        deep_gp_elbo(deep, NOISE, X, Y, jr.key(0))
    assert [name for name, s in sites.items() if s["type"] == "sample"] == [
        "shared.lengthscale"
    ]


def test_single_precision_stays_single():
    z, x = _prior().Z.astype("float32"), X.astype("float32")
    kernel = kl.RBF(lengthscale=jnp.float32(0.6), variance=jnp.float32(0.7))
    key = jr.key(0)
    deep = DeepGP(
        [
            InducingLayer.init(SparseGPPrior(kernel, Z=z), 1),
            RandomFeatureLayer.init(key, kernel, 1, 1, dtype="float32"),
        ]
    )
    noise = GaussianLikelihood(jnp.float32(0.1))
    assert deep_gp_elbo(deep, noise, x, Y.astype("float32"), key).dtype == "float32"
    assert SigmaPoints.init(key, 3, 1, dtype="float32").points.dtype == "float32"


def _joint_draws(layer: InducingLayer, h: jax.Array, eps: jax.Array) -> jax.Array:
    """Exact joint draws of a one-output layer at ``(N, 1)`` inputs, by hand."""
    kernel, Z = layer.prior.kernel, layer.prior.Z
    K_zz = kernel(Z, Z) + layer.prior.jitter * jnp.eye(len(Z))
    U = jnp.linalg.solve(jnp.linalg.cholesky(K_zz), kernel(Z, h)).T
    root = layer.guide.scale_tril[0]
    cov = kernel(h, h) - U @ U.T + U @ root @ root.T @ U.T
    mean = U @ layer.guide.mean[0]
    if layer.linear is not None:
        mean = mean + (h @ layer.linear)[:, 0]
    return mean + jnp.linalg.cholesky(cov + 1e-9 * jnp.eye(len(h))) @ eps


def test_a_drawn_function_is_one_function():
    maps = DeepPathwiseSampler(_two_layers(), n_features=32).sample_paths(
        jr.key(0), n_paths=3
    )
    all_at_once = maps(X)
    assert all_at_once.shape == (3, 7, 1)
    np.testing.assert_allclose(maps(X[::-1])[:, ::-1], all_at_once, atol=1e-12)
    halves = jnp.concatenate([maps(X[:3]), maps(X[3:])], axis=1)
    np.testing.assert_allclose(halves, all_at_once, atol=1e-12)


@pytest.mark.parametrize("kind", ["inducing", "features"])
def test_drawn_layer_has_the_moments_of_the_layer(kind):
    linear = jnp.array([[0.5, -1.0]])
    layer = (
        _inducing(jr.key(1), 2, linear=linear)
        if kind == "inducing"
        else _features(jr.key(1), 1, 2, linear=linear)
    )
    S = 4000
    draws = DeepPathwiseSampler(DeepGP([layer]), n_features=128)(jr.key(2), X, S)
    mean, var = layer(X)
    # five standard errors of a Gaussian's mean and variance; the frequencies are
    # redrawn for every path, so they add no error of their own
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 5 * jnp.sqrt(var / S))
    assert jnp.all(jnp.abs(draws.var(0) - var) < 5 * var * jnp.sqrt(3 / S))
    # the outputs are independent GPs
    a, b = (draws - draws.mean(0)).transpose(2, 0, 1)
    corr = (a * b).mean(0) / (a.std(0) * b.std(0))
    assert jnp.all(jnp.abs(corr) < 5 / jnp.sqrt(S))


def test_average_over_a_map_has_its_exact_error_bar():
    first, second = jr.split(jr.key(3))
    deep = DeepGP([_inducing(first, linear=jnp.eye(1)), _inducing(second)])
    S = 4000
    draws = DeepPathwiseSampler(deep, n_features=128)(jr.key(4), X, S)
    eps = jr.normal(jr.key(5), (S, 2, len(X)))
    exact = jax.lax.map(
        lambda e: _joint_draws(
            deep.layers[1], _joint_draws(deep.layers[0], X, e[0])[:, None], e[1]
        ),
        eps,
    )
    ours, truth = draws[..., 0].mean(1).std(), exact.mean(1).std()
    # a standard deviation from S draws is off by about 1/√(2S) = 1.1 %, two of them
    # by 1.6 %; five of those
    np.testing.assert_allclose(ours, truth, rtol=0.08)
    # numbers of their own for each point lose most of it
    mean, var = deep.propagate(X, eps[:, 0, :, None])
    points = mean + jnp.sqrt(var) * eps[:, 1, :, None]
    assert points[..., 0].mean(1).std() < 0.75 * truth


def test_draws_take_a_feature_map_per_layer():
    prior = SparseGPPrior(kl.Periodic(period=1.0), Z=jnp.linspace(0.0, 0.8, 4)[:, None])
    season = InducingLayer(prior, _guides(jr.key(6), 1, 4))
    deep = DeepGP([season, _features(jr.key(7), 1, 1)])
    with pytest.raises(NotImplementedError, match="features="):
        DeepPathwiseSampler(deep).sample_paths(jr.key(0))
    maps = DeepPathwiseSampler(deep, features=(kl.PeriodicFeatures(12), None))
    draws = maps(jr.key(0), jnp.concatenate([X, X + 1.0]), 5)
    np.testing.assert_allclose(draws[:, :7], draws[:, 7:], atol=1e-10)
    with pytest.raises(ValueError, match="one entry per layer"):
        DeepPathwiseSampler(deep, features=(None,))


def test_draws_share_the_settings_of_a_shared_kernel():
    kernel = RBF()
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    prior = SparseGPPrior(kernel, Z=X)
    layer = InducingLayer.init(prior, 1)
    deep = DeepGP([layer, layer])
    with handlers.seed(rng_seed=0), handlers.trace() as trace:
        maps = DeepPathwiseSampler(deep, n_features=8).sample_paths(jr.key(0))
    sites = [name for name, site in trace.items() if site["type"] == "sample"]
    assert sites == ["RBF.lengthscale"]
    # drawn once and kept: no site, and the same values, outside of the handler
    np.testing.assert_allclose(maps(X), maps(X))


def test_draws_stay_in_single_precision():
    deep = jax.tree.map(
        lambda leaf: leaf.astype(jnp.float32) if eqx.is_inexact_array(leaf) else leaf,
        DeepGP([_inducing(jr.key(8), linear=jnp.eye(1)), _features(jr.key(9), 1, 1)]),
    )
    draws = DeepPathwiseSampler(deep, n_features=16)(
        jr.key(0), X.astype(jnp.float32), 2
    )
    assert draws.dtype == jnp.float32
