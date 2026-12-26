"""`DecoupledGuide` against the full Gaussian over all inducing values."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from gaussx_linalg import CGSolver
from pyrox_gp import (
    DecoupledGuide,
    FullRankGuide,
    GaussianLikelihood,
    Matern,
    MeanFieldGuide,
    SparseGPPrior,
    WhitenedGuide,
    svgp_elbo,
)


FEW, MORE = 4, 5


def _prior() -> SparseGPPrior:
    # the few first, and the others between them
    Z = jnp.concatenate([jnp.linspace(0, 3, FEW), jnp.linspace(0.2, 2.8, MORE)])
    kernel = Matern(init_variance=1.3, init_lengthscale=0.9, nu=1.5)
    return SparseGPPrior(kernel, Z=Z[:, None], jitter=1e-6)


def _base(kind: type) -> FullRankGuide | MeanFieldGuide | WhitenedGuide:
    mean = jr.normal(jr.key(0), (FEW,))
    if kind is MeanFieldGuide:
        return MeanFieldGuide(mean, jnp.linspace(0.2, 0.8, FEW))
    root = 0.3 * jnp.eye(FEW) + 0.1 * jnp.tril(jr.normal(jr.key(1), (FEW, FEW)))
    return kind(mean, root)


def _joint(base, weights, K):
    """The mean and covariance of the same q(u_c, u_e), all of it at once."""
    K_cc, K_ce, K_ee = K[:FEW, :FEW], K[:FEW, FEW:], K[FEW:, FEW:]
    m = np.asarray(base.mean)
    if isinstance(base, MeanFieldGuide):
        S = np.diag(np.asarray(base.scale) ** 2)
    else:
        S = np.asarray(base.scale_tril) @ np.asarray(base.scale_tril).T
    if isinstance(base, WhitenedGuide):
        L = np.linalg.cholesky(K_cc)
        m, S = L @ m, L @ S @ L.T
    B = np.linalg.solve(K_cc, K_ce).T
    C = K_ee - B @ K_ce
    mean = np.concatenate([m, B @ m + C @ weights])
    return mean, np.block([[S, S @ B.T], [B @ S, B @ S @ B.T + C]])


@pytest.mark.parametrize("kind", [FullRankGuide, MeanFieldGuide, WhitenedGuide])
def test_matches_the_joint_gaussian(kind):
    prior, weights = _prior(), jr.normal(jr.key(2), (MORE,))
    K_zz, K_xz, k_xx = prior.predictive_blocks(jnp.linspace(-0.5, 3.5, 11)[:, None])
    guide = DecoupledGuide(_base(kind), weights)
    K, cross = np.asarray(K_zz.as_matrix()), np.asarray(K_xz)
    m, S = _joint(guide.base, np.asarray(weights), K)

    mean, var = guide.predict(K_xz, K_zz, k_xx)
    A = np.linalg.solve(K, cross.T).T
    np.testing.assert_allclose(mean, A @ m, atol=1e-9)
    # 1e-6: the unwhitened guides may add a jitter to their whitened covariance
    exact = np.asarray(k_xx) + np.einsum("nm,mk,nk->n", A, S - K, A)
    np.testing.assert_allclose(var, exact, atol=1e-6)

    ratio = np.linalg.slogdet(K)[1] - np.linalg.slogdet(S)[1]
    solved = np.linalg.solve(K, S + np.outer(m, m))
    kl = 0.5 * (np.trace(solved) - FEW - MORE + ratio)
    np.testing.assert_allclose(guide.kl_divergence(K_zz), kl, rtol=1e-6)


def test_without_weights_it_is_its_base():
    prior, base = _prior(), _base(FullRankGuide)
    few = SparseGPPrior(prior.kernel, Z=prior.Z[:FEW], jitter=prior.jitter)
    X, y = jnp.linspace(0, 3, 7)[:, None], jnp.sin(jnp.linspace(0, 3, 7))
    guide = DecoupledGuide.init(base, num_mean=MORE)
    likelihood = GaussianLikelihood(0.1)
    np.testing.assert_allclose(
        svgp_elbo(prior, guide, likelihood, X, y),
        svgp_elbo(few, base, likelihood, X, y),
        rtol=1e-10,
    )
    u = guide.sample(jr.key(3))
    assert u.shape == (FEW,)
    np.testing.assert_allclose(guide.log_prob(u), base.log_prob(u))


def test_the_correction_uses_the_solver():
    prior, weights = _prior(), jr.normal(jr.key(2), (MORE,))
    K_zz, K_xz, k_xx = prior.predictive_blocks(jnp.linspace(-0.5, 3.5, 11)[:, None])
    base = _base(FullRankGuide)
    direct = DecoupledGuide(base, weights)
    # one step can't solve four equations, so a solver that is ignored would show
    for steps, same in ((50, True), (1, False)):
        solver = CGSolver(rtol=1e-12, atol=1e-12, max_steps=steps, throw=False)
        guide = DecoupledGuide(base, weights, solver)
        close = np.allclose(
            guide.predict(K_xz, K_zz, k_xx)[0],
            direct.predict(K_xz, K_zz, k_xx)[0],
            atol=1e-8,
        )
        assert close == same
