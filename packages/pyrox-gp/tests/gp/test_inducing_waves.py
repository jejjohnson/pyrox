"""Tests for `pyrox_gp._inducing_waves`: waves on an interval, and products."""

from __future__ import annotations

import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import lineax as lx
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from pyrox_gp import (
    RBF,
    FourierInducingFeatures,
    KroneckerInducingFeatures,
    Matern,
    MaternFourierInducingFeatures,
    SparseGPPrior,
    SphericalHarmonicInducingFeatures,
)


A, B = 0.0, 10.0


def _projected(prior: SparseGPPrior, x: jnp.ndarray) -> np.ndarray:
    """Q_XX, what goes through the features."""
    K_uu, K_xu, _ = prior.predictive_blocks(x)
    cross = np.asarray(K_xu)
    return cross @ np.linalg.solve(np.asarray(K_uu.as_matrix()), cross.T)


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_waves_never_explain_more_than_the_kernel(nu):
    """K_XX - Q_XX is positive semidefinite up to the ends of the interval."""
    x = jnp.linspace(A, B, 60)[:, None]
    kernel = Matern(nu=nu, init_variance=1.7, init_lengthscale=1.3)
    waves = MaternFourierInducingFeatures.init(A, B, num_frequencies=20)
    prior = SparseGPPrior(kernel, inducing=waves, jitter=0.0)
    left = np.asarray(kernel(x, x)) - _projected(prior, x)
    # eigvalsh rounds at about 1e-15 times the size of K, and the solve at 1e-10
    assert np.linalg.eigvalsh(left).min() > -1e-8


def test_box_with_walls_can_explain_too_much():
    """Why the exact inner product is worth it: with the walls at the data, the
    sines of a box claim variance that the kernel does not have."""
    x = jnp.linspace(-4.99, 4.99, 60)[:, None]
    kernel = Matern(nu=1.5, init_variance=1.7, init_lengthscale=1.3)
    box = FourierInducingFeatures.init(1, 200, L=5.0)
    prior = SparseGPPrior(kernel, inducing=box, jitter=0.0)
    left = np.asarray(kernel(x, x)) - _projected(prior, x)
    # about -0.3 of the variance; the limit only has to be far from rounding
    assert np.linalg.eigvalsh(left).min() < -1e-3


@pytest.mark.parametrize("nu", [0.5, 1.5, 2.5])
def test_waves_converge_to_the_kernel_with_room_at_the_ends(nu):
    x = jnp.linspace(8.0, 12.0, 15)[:, None]
    kernel = Matern(nu=nu, init_variance=1.7, init_lengthscale=1.3)
    K = np.asarray(kernel(x, x))
    gaps = []
    for F in (10, 40):
        waves = MaternFourierInducingFeatures.init(0.0, 20.0, num_frequencies=F)
        prior = SparseGPPrior(kernel, inducing=waves, jitter=0.0)
        gaps.append(np.abs(K - _projected(prior, x)).max() / 1.7)
    # the variance above the last wave falls like F^(-2 nu): 4, 64 and 1,024 times.
    # Measured: 3.8, 48 and 527 times, down to 0.038, 4.8e-4 and 1.5e-5
    assert gaps[1] < gaps[0] / {0.5: 3, 1.5: 30, 2.5: 300}[nu]
    assert gaps[1] < {0.5: 0.06, 1.5: 1e-3, 2.5: 3e-5}[nu]


def test_waves_covariance_is_a_diagonal_plus_a_low_rank():
    kernel = Matern(nu=2.5, init_variance=1.7, init_lengthscale=1.3)
    waves = MaternFourierInducingFeatures.init(A, B, num_frequencies=6)
    K_uu = waves.K_uu(kernel, jitter=0.0)
    assert isinstance(K_uu, gaussx_linalg.LowRankUpdate)
    assert K_uu.U.shape == (13, 3)
    dense = np.asarray(K_uu.as_matrix())
    # cov(u_i, u_j) = <phi_i, phi_j>_H, here by quadrature of the inner product
    # of the state-space form
    sde = gaussx_infer.MaternSDE(jnp.asarray(1.7), jnp.asarray(1.3), 2).sde_params()
    rate = np.sqrt(5.0) / 1.3
    t, step = np.linspace(A, B, 20_001, retstep=True)
    w = 2 * np.pi / (B - A) * np.arange(1, 7)
    turns = np.outer(t - A, w)
    derivatives = [
        np.concatenate(
            [
                np.full((len(t), 1), float(n == 0)),
                w**n * np.cos(turns + n * np.pi / 2),
                w**n * np.sin(turns + n * np.pi / 2),
            ],
            axis=1,
        )
        for n in range(4)
    ]
    binomial = (rate**3, 3 * rate**2, 3 * rate, 1.0)
    driven = sum(c * d for c, d in zip(binomial, derivatives, strict=True))
    weights = np.full(len(t), step)
    weights[[0, -1]] /= 2
    integral = driven.T @ (weights[:, None] * driven) / float(sde.Q_c[0, 0])
    at_end = np.stack([d[0] for d in derivatives[:3]], axis=1)
    expected = integral + at_end @ np.linalg.solve(np.asarray(sde.P_inf), at_end.T)
    # the trapezoid rule with 20,000 steps is good to about 1e-6
    np.testing.assert_allclose(dense, expected, rtol=1e-5, atol=1e-6)


def test_waves_reject_other_kernels_and_shapes():
    waves = MaternFourierInducingFeatures.init(A, B, num_frequencies=3)
    with pytest.raises(ValueError, match="Matern"):
        waves.K_uu(RBF())
    with pytest.raises(ValueError, match=r"\(N, 1\)"):
        waves.k_ux(jnp.zeros((4, 2)), Matern())
    with pytest.raises(ValueError, match="above lower"):
        MaternFourierInducingFeatures.init(1.0, 1.0, num_frequencies=3)
    with pytest.raises(ValueError, match="num_frequencies"):
        MaternFourierInducingFeatures.init(A, B, num_frequencies=0)


def _space_time(time) -> tuple[kl.Product, KroneckerInducingFeatures, jnp.ndarray]:
    kernel = kl.Product(
        kl.ActiveDims(
            Matern(nu=1.5, init_lengthscale=0.6, pyrox_name="space"), dims=(0, 1, 2)
        ),
        kl.ActiveDims(
            Matern(nu=0.5, init_lengthscale=3.0, pyrox_name="time"), dims=(3,)
        ),
    )
    space = SphericalHarmonicInducingFeatures.init(l_max=4)
    key_x, key_t = jr.split(jr.key(0))
    places = jr.normal(key_x, (12, 3))
    places = places / jnp.linalg.norm(places, axis=1, keepdims=True)
    when = jr.uniform(key_t, (12, 1), minval=1.0, maxval=9.0)
    features = KroneckerInducingFeatures(space, time, space_dims=3)
    return kernel, features, jnp.concatenate([places, when], axis=1)


def test_kronecker_features_are_the_product_of_the_factors():
    waves = MaternFourierInducingFeatures.init(A, B, num_frequencies=5)
    kernel, features, x = _space_time(waves)
    prior = SparseGPPrior(kernel, inducing=features, jitter=0.0)
    assert isinstance(prior.inducing_operator(), gaussx_linalg.Kronecker)
    space, time = (part.kernel for part in kernel.kernels)
    expected = _projected(
        SparseGPPrior(space, inducing=features.space, jitter=0.0), x[:, :3]
    ) * _projected(SparseGPPrior(time, inducing=waves, jitter=0.0), x[:, 3:])
    # three solves in float64
    np.testing.assert_allclose(_projected(prior, x), expected, atol=1e-10)


def test_kronecker_features_give_a_lower_bound():
    waves = MaternFourierInducingFeatures.init(A, B, num_frequencies=5)
    kernel, features, x = _space_time(waves)
    y = jnp.sin(3 * x[:, 0]) + 0.1 * x[:, 3]
    K_uu, K_xu, variance = SparseGPPrior(kernel, inducing=features).predictive_blocks(x)
    bound = gaussx_infer.collapsed_elbo(y, variance, K_xu, K_uu, 0.1)
    exact = dist.MultivariateNormal(
        jnp.zeros(12), kernel(x, x) + 0.1 * jnp.eye(12)
    ).log_prob(y)
    assert bound < exact


def test_two_diagonal_factors_stay_diagonal():
    kernel, features, _ = _space_time(FourierInducingFeatures.init(1, 6, L=12.0))
    assert isinstance(features.K_uu(kernel), lx.DiagonalLinearOperator)
    assert features.num_features == 25 * 6


def test_kronecker_features_reject_other_kernels():
    kernel, features, x = _space_time(FourierInducingFeatures.init(1, 6, L=12.0))
    for wrong in (Matern(), kl.Product(*kernel.kernels[::-1])):
        with pytest.raises(ValueError, match="ActiveDims"):
            features.K_uu(wrong)
    with pytest.raises(ValueError, match="D > 3"):
        features.k_ux(x[:, :3], kernel)


def test_priors_of_a_product_are_drawn_once():
    """The three blocks of a sparse GP share one draw of a composite kernel."""
    _, features, x = _space_time(
        MaternFourierInducingFeatures.init(A, B, num_frequencies=2)
    )
    space = Matern(nu=1.5, pyrox_name="space")
    space.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    kernel = kl.Product(
        kl.ActiveDims(space, dims=(0, 1, 2)),
        kl.ActiveDims(Matern(nu=0.5, pyrox_name="time"), dims=(3,)),
    )
    prior = SparseGPPrior(kernel, inducing=features)
    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        prior.predictive_blocks(x)
    assert [name for name, site in trace.items() if site["type"] == "sample"] == [
        "space.lengthscale"
    ]


def test_bound_has_gradients_in_the_settings():
    waves = MaternFourierInducingFeatures.init(A, B, num_frequencies=5)
    x = jnp.linspace(1.0, 9.0, 20)[:, None]
    y = jnp.sin(x[:, 0])

    def bound(log_lengthscale):
        kernel = kl.Matern(nu=1.5, variance=1.0, lengthscale=jnp.exp(log_lengthscale))
        prior = SparseGPPrior(kernel, inducing=waves)
        K_uu, K_xu, variance = prior.predictive_blocks(x)
        return gaussx_infer.collapsed_elbo(y, variance, K_xu, K_uu, 0.01)

    slope = jax.grad(bound)(0.3)
    numeric = (bound(0.3 + 1e-5) - bound(0.3 - 1e-5)) / 2e-5
    # a central difference with h = 1e-5 is good to about 1e-6
    np.testing.assert_allclose(slope, numeric, rtol=1e-5)
