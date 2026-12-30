"""`OrthogonalMixingGPPrior`: the OILMM rotation in front of any GP prior.

The reference is the dense `MultiOutputGPPrior` of the same model, or a sum of
exact pieces. The Markov latents are tested in pyrox-ssm.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import pytest
from flowjax.bijections import Exp
from pyrox_gp import (
    GPPrior,
    KroneckerGPPrior,
    MultiOutputGPPrior,
    OILMMGPPrior,
    OILMMKernel,
    OrthogonalMixingGPPrior,
    VecchiaGPPrior,
    WarpedGPPrior,
)


NOISE = jnp.asarray(0.2)
AXIS = jnp.linspace(0.0, 1.0, 3)[:, None]
# a 3 x 4 grid in the order of a Kronecker product, so every prior can use it
AXES = (AXIS, jnp.linspace(0.0, 2.0, 4)[:, None])
X = jnp.stack(
    [jnp.repeat(AXES[0][:, 0], 4), jnp.tile(AXES[1][:, 0], 3)],
    axis=-1,
)
N, P, Q = X.shape[0], 4, 2
W = jnp.linalg.qr(jr.normal(jr.key(1), (P, Q)))[0]
Y = jr.normal(jr.key(2), (N, P))
LENGTHSCALES = (0.5, 0.9)
X_STAR = jnp.array([[0.3, 0.4], [0.9, 1.7]])
# every earlier reading as a neighbour, padded with -1: Vecchia is exact
NEIGHBORS = jnp.where(jnp.arange(N - 1) < jnp.arange(N)[:, None], jnp.arange(N - 1), -1)


def _kernel(q: int) -> kl.RBF:
    return kl.RBF(variance=1.0 - 0.3 * q, lengthscale=LENGTHSCALES[q])


def _dense() -> MultiOutputGPPrior:
    kernel = OILMMKernel((_kernel(0), _kernel(1)), W)
    return MultiOutputGPPrior(kernel=kernel, X=X, jitter=0.0)


def _latent(kind: str, q: int):
    if kind == "dense":
        return GPPrior(_kernel(q), X, jitter=0.0)
    if kind == "vecchia":
        return VecchiaGPPrior(_kernel(q), X, NEIGHBORS, jitter=0.0)
    # one kernel per axis; the variance sits on the first
    axes = (_kernel(q), kl.RBF(variance=1.0, lengthscale=LENGTHSCALES[q]))
    return KroneckerGPPrior(axes, AXES, jnp.ones((3, 4), bool), jitter=0.0)


@pytest.mark.parametrize("kind", ["dense", "vecchia", "grid"])
def test_log_marginal_and_gradient_match_the_dense_model(kind):
    prior = OrthogonalMixingGPPrior(tuple(_latent(kind, q) for q in range(Q)), W)
    # exact in all three cases, so the gap is round-off and, for the grid, the
    # tolerance of its iterative solve
    atol = 1e-6 if kind == "grid" else 1e-9
    value, grad = jax.jit(jax.value_and_grad(prior.log_marginal, argnums=(0, 1)))(
        Y, NOISE
    )
    expected, expected_grad = jax.jit(
        jax.value_and_grad(_dense().log_marginal, argnums=(0, 1))
    )(Y, NOISE)
    assert jnp.allclose(value, expected, atol=atol)
    assert all(
        jnp.allclose(a, b, atol=10 * atol)
        for a, b in zip(grad, expected_grad, strict=True)
    )


@pytest.mark.parametrize("include_noise", [False, True])
def test_predictions_match_the_dense_posterior(
    include_noise,
):
    prior = OrthogonalMixingGPPrior((_latent("dense", 0), _latent("dense", 1)), W)
    oilmm = OILMMGPPrior(OILMMKernel((_kernel(0), _kernel(1)), W), X, jitter=0.0)
    got = prior.condition(Y, NOISE).predict(X_STAR, include_noise=include_noise)
    for reference in (_dense(), oilmm):
        expected = reference.condition(Y, NOISE).predict(
            X_STAR, include_noise=include_noise
        )
        assert jnp.allclose(got[0], expected[0], atol=1e-9)
        assert jnp.allclose(got[1], expected[1], atol=1e-9)
    mixed = OrthogonalMixingGPPrior((_latent("vecchia", 0), _latent("dense", 1)), W)
    assert jnp.allclose(mixed.log_marginal(Y, NOISE), prior.log_marginal(Y, NOISE))


def test_a_missing_row_is_left_out():
    keep = jnp.arange(N) != 5
    prior = OrthogonalMixingGPPrior((_latent("dense", 0), _latent("dense", 1)), W)
    short = OrthogonalMixingGPPrior(
        tuple(GPPrior(_kernel(q), X[keep], jitter=0.0) for q in range(Q)), W
    )
    gappy = Y.at[5].set(jnp.nan)
    assert jnp.allclose(
        prior.log_marginal(gappy, NOISE, mask=keep),
        short.log_marginal(Y[keep], NOISE),
        atol=1e-9,
    )
    got, _ = prior.condition(gappy, NOISE, mask=keep).predict(X_STAR)
    expected, _ = short.condition(Y[keep], NOISE).predict(X_STAR)
    assert jnp.allclose(got, expected, atol=1e-9)


def test_refuses_what_breaks_the_rotation():
    prior = OrthogonalMixingGPPrior((_latent("dense", 0), _latent("dense", 1)), W)
    with pytest.raises(ValueError, match="one flag per row"):
        prior.log_marginal(Y, NOISE, mask=jnp.ones((N, P), bool))
    with pytest.raises(ValueError, match="scalar noise_var"):
        prior.log_marginal(Y, jnp.ones(P))
    with pytest.raises(ValueError, match="as many priors"):
        OrthogonalMixingGPPrior((_latent("dense", 0),), W)


def test_a_square_mixing_allows_zero_noise():
    X = jnp.linspace(0.0, 1.0, 5)[:, None]
    latent = GPPrior(kl.RBF(lengthscale=0.3), X, jitter=1e-3)
    y = jnp.sin(4.0 * X[:, 0])
    prior = OrthogonalMixingGPPrior((latent,), jnp.eye(1))
    value = prior.log_marginal(y[:, None], jnp.asarray(0.0))
    assert jnp.allclose(value, latent.log_marginal(y, jnp.asarray(0.0)), rtol=1e-12)


def test_a_latent_without_draws_is_named():
    prior = OrthogonalMixingGPPrior(tuple(_latent("grid", q) for q in range(Q)), W)
    with pytest.raises(TypeError, match="ConditionedKroneckerGP has no sample"):
        prior.condition(Y, NOISE).sample(jr.key(0), X_STAR, 3)


def test_warps_and_joint_draws_work_over_it():
    prior = OrthogonalMixingGPPrior((_latent("dense", 0), _latent("dense", 1)), W)
    warped = WarpedGPPrior(prior, Exp())
    # log p(exp Y) = log p(Y) - sum Y
    assert jnp.allclose(
        warped.log_marginal(jnp.exp(Y), NOISE),
        prior.log_marginal(Y, NOISE) - jnp.sum(Y),
    )
    posterior = prior.condition(Y, NOISE)
    draws = posterior.sample(jr.key(0), X_STAR, 4000, joint=True)
    mean, var = posterior.predict(X_STAR)
    assert draws.shape == (4000, 2, P)
    # 4,000 draws: five standard errors of the mean
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 5 * jnp.sqrt(var / 4000) + 1e-4)


def _markov_pair():
    ps = pytest.importorskip("pyrox_ssm")
    times = jnp.linspace(0.0, 5.0, 9)
    sdes = tuple(ps.MaternSDE(1.0, ell, order=1) for ell in LENGTHSCALES)
    prior = OrthogonalMixingGPPrior(tuple(ps.MarkovGPPrior(s, times) for s in sdes), W)
    return prior, ps.WeightedMarkovGPPrior(sdes, times, W), jr.normal(jr.key(4), (9, P))


def test_markov_latents_match_the_joint_kalman_filter():
    prior, joint, readings = _markov_pair()
    rows = jnp.arange(9) != 3
    cells = jnp.tile(rows[:, None], (1, P))

    def value(model, mask):
        return jax.jit(lambda y: model.log_marginal(y, NOISE, mask=mask))(readings)

    assert jnp.allclose(value(prior, rows), value(joint, cells), atol=1e-9)


def test_markov_latents_predict_as_the_joint_kalman_filter():
    prior, joint, readings = _markov_pair()
    t_star = jnp.array([0.4, 6.0])

    def predict(model):
        return jax.jit(lambda y: model.condition(y, NOISE).predict(t_star))(readings)

    for got, expected in zip(predict(prior), predict(joint), strict=True):
        assert jnp.allclose(got, expected, atol=1e-9)
