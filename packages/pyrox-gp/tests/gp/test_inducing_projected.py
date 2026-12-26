"""`ProjectedInducingFeatures`: inducing variables that are weighted sums."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from pyrox_gp import RBF, Matern, ProjectedInducingFeatures, SparseGPPrior


def test_projected_matches_the_dense_covariance():
    """u = W f(nodes), so its covariances are W K Wᵀ and K Wᵀ."""
    rng = np.random.default_rng(0)
    M, Q = 4, 3
    nodes, weights = rng.normal(size=(M, Q, 2)), rng.normal(size=(M, Q))
    kernel = Matern(init_variance=1.7, init_lengthscale=0.8, nu=1.5)
    features = ProjectedInducingFeatures(jnp.asarray(nodes), jnp.asarray(weights))
    flat = jnp.asarray(nodes.reshape(-1, 2))
    W = np.zeros((M, M * Q))
    for m in range(M):
        W[m, m * Q : (m + 1) * Q] = weights[m]
    X = jnp.asarray(rng.normal(size=(6, 2)))
    np.testing.assert_allclose(
        features.K_uu(kernel, jitter=0.0).as_matrix(),
        W @ kernel(flat, flat) @ W.T,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        features.k_ux(X, kernel), kernel(X, flat) @ W.T, atol=1e-12
    )


def test_projected_with_one_node_is_a_point():
    Z = jnp.linspace(0.0, 2.0, 5)[:, None]
    X = jnp.linspace(-1.0, 3.0, 7)[:, None]
    kernel = RBF(init_lengthscale=0.5, init_variance=1.3)
    one = ProjectedInducingFeatures.box_average(Z, jnp.array([0.4]), nodes_per_dim=1)
    points, features = SparseGPPrior(kernel, Z=Z), SparseGPPrior(kernel, inducing=one)
    assert features.num_inducing == 5
    for a, b in zip(
        points.predictive_blocks(X)[1:], features.predictive_blocks(X)[1:], strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(
        points.inducing_operator().as_matrix(),
        features.inducing_operator().as_matrix(),
        atol=1e-12,
    )


def test_box_average_integrates_the_kernel():
    """The mean over a box: exact for a cubic along each input, with two nodes."""
    centres = jnp.array([[0.5, -1.0], [2.0, 0.3]])
    widths = jnp.array([0.6, 1.2])
    box = ProjectedInducingFeatures.box_average(centres, widths)
    assert box.nodes.shape == (2, 4, 2)
    np.testing.assert_allclose(box.weights.sum(1), 1.0)
    x, z = box.nodes[..., 0], box.nodes[..., 1]
    # E[x²] = c² + width² / 12 for a uniform x, and E[z³] = c³ + c width² / 4
    ours = (box.weights * (x**2 + z**3)).sum(1)
    c, d = centres.T
    exact = c**2 + widths[0] ** 2 / 12 + d**3 + d * widths[1] ** 2 / 4
    np.testing.assert_allclose(ours, exact, atol=1e-12)


def test_projected_mixes_dtypes():
    """float32 nodes with float64 inputs and settings promote, as a point does."""
    box = ProjectedInducingFeatures.box_average(
        jnp.zeros((2, 1), jnp.float32), jnp.array([1.0], jnp.float32)
    )
    points = SparseGPPrior(RBF(), Z=jnp.zeros((2, 1), jnp.float32))
    boxes = SparseGPPrior(RBF(), inducing=box)
    X = jnp.zeros((3, 1), jnp.float64)
    assert boxes.cross_covariance(X).dtype == points.cross_covariance(X).dtype
    ours, theirs = (p.inducing_operator().as_matrix().dtype for p in (boxes, points))
    assert ours == theirs


def test_projected_draws_the_kernel_settings_once():
    kernel = RBF()
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    box = ProjectedInducingFeatures.box_average(jnp.zeros((2, 1)), jnp.array([1.0]))
    prior = SparseGPPrior(kernel, inducing=box)
    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        prior.predictive_blocks(jnp.zeros((3, 1)))
    assert [name for name, site in trace.items() if site["type"] == "sample"] == [
        "RBF.lengthscale"
    ]


def test_projected_rejects_wrong_shapes():
    with pytest.raises(ValueError, match="nodes must be"):
        ProjectedInducingFeatures(jnp.zeros((3, 2)), jnp.ones((3, 2)))
    with pytest.raises(ValueError, match="nodes_per_dim"):
        ProjectedInducingFeatures.box_average(
            jnp.zeros((2, 1)), jnp.array([1.0]), nodes_per_dim=0
        )
