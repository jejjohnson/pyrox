"""The pathwise samplers take every kernel kernellib can sample (pyrox#241)."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import kernellib as kl
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from pyrox_gp import (
    RBF,
    ConditionedGP,
    DecoupledPathwiseSampler,
    FullRankGuide,
    GPPrior,
    Matern,
    PathwiseSampler,
    Periodic,
    RationalQuadratic,
    SparseGPPrior,
)
from pyrox_gp._jitter import resolve_jitter


def _toy_dataset(n: int = 6) -> tuple[jnp.ndarray, jnp.ndarray]:
    X = jnp.linspace(-1.0, 1.0, n).reshape(-1, 1)
    y = jnp.sin(2.0 * X).squeeze(-1)
    return X, y


def _exact_posterior_moments(
    posterior: ConditionedGP,
    X_star: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Analytic GP posterior ``(mean, covariance)`` at ``X_star``."""
    prior = posterior.prior
    kernel = prior.kernel
    X = prior.X
    jitter = resolve_jitter(prior.jitter, kernel.diag(X))
    K_xx = kernel(X, X) + (jitter + posterior.noise_var) * jnp.eye(X.shape[0])
    K_star_x = kernel(X_star, X)
    K_star_star = kernel(X_star, X_star)
    mean = posterior.predict_mean(X_star)
    cov = K_star_star - K_star_x @ jnp.linalg.solve(K_xx, K_star_x.T)
    return mean, cov


def _moment_errors_in_standard_errors(draws, posterior, X_star):
    """Pathwise mean and covariance errors, in Monte Carlo standard errors."""
    n = draws.shape[0]
    mean, cov = _exact_posterior_moments(posterior, X_star)
    var = jnp.diag(cov)
    mean_z = (draws.mean(axis=0) - mean) / jnp.sqrt(var / n)
    # Var of a sample covariance entry of a Gaussian: (S_ii S_jj + S_ij^2) / n.
    cov_se = jnp.sqrt((jnp.outer(var, var) + cov**2) / n)
    cov_z = (jnp.cov(draws, rowvar=False) - cov) / cov_se
    return jnp.max(jnp.abs(mean_z)), jnp.max(jnp.abs(cov_z))


_ARD_X = jax.random.uniform(jax.random.key(3), (6, 2), minval=-1.0, maxval=1.0)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("kernel", "X"),
    [
        (RationalQuadratic(init_alpha=0.8, init_lengthscale=0.6), _ARD_X[:, :1]),
        (kl.RationalQuadratic(alpha=0.8, lengthscale=0.6), _ARD_X[:, :1]),
        (kl.RBF(lengthscale=jnp.array([0.4, 1.5])), _ARD_X),
        (
            0.5 * kl.RBF(lengthscale=0.8) + RationalQuadratic(init_lengthscale=0.5),
            _ARD_X[:, :1],
        ),
    ],
    ids=["pyrox_rq", "kernellib_rq", "ard_rbf", "scaled_sum"],
)
def test_dense_pathwise_moments_match_for_any_spectral_kernel(kernel, X):
    """Every kernel kernellib can sample gives the exact posterior (pyrox#241)."""
    posterior = GPPrior(kernel=kernel, X=X, jitter=1e-8).condition(
        jnp.sin(2.0 * X[:, 0]), jnp.array(0.05)
    )
    X_star = jnp.linspace(-0.9, 0.9, 3)[:, None] * jnp.ones((1, X.shape[1]))
    draws = PathwiseSampler(posterior, n_features=1024)(
        jax.random.key(1), X_star, n_paths=2000
    )
    mean_z, cov_z = _moment_errors_in_standard_errors(draws, posterior, X_star)
    # 3 means and 6 covariances: 4.5 standard errors is a 1e-4 event.
    assert mean_z < 4.5
    assert cov_z < 4.5


def _sample_sites(trace):
    return sorted(name for name in trace if trace[name]["type"] == "sample")


def test_pathwise_shares_every_hyperparameter_draw():
    """One site per parameter, and the RFF draw and the correction share alpha."""
    X, y = _toy_dataset(n=5)
    kernel = RationalQuadratic(pyrox_name="RQ_pathwise")
    for name in ("variance", "lengthscale", "alpha"):
        kernel.set_prior(name, dist.LogNormal(0.0, 0.5))

    def exact():
        posterior = GPPrior(kernel=kernel, X=X).condition(y, jnp.array(0.05))
        return PathwiseSampler(posterior, n_features=16).sample_paths(jax.random.key(0))

    def sparse():
        prior = SparseGPPrior(kernel=kernel, Z=X)
        guide = FullRankGuide.init(X.shape[0])
        return DecoupledPathwiseSampler(prior, guide, n_features=16).sample_paths(
            jax.random.key(0)
        )

    for model in (exact, sparse):
        with handlers.trace() as trace, handlers.seed(rng_seed=0):
            paths = model()
        assert _sample_sites(trace) == [
            "RQ_pathwise.alpha",
            "RQ_pathwise.lengthscale",
            "RQ_pathwise.variance",
        ]
        for name in ("variance", "lengthscale", "alpha"):
            drawn = trace[f"RQ_pathwise.{name}"]["value"]
            assert jnp.allclose(getattr(paths.kernel_fn, name), drawn)
        assert jnp.allclose(
            paths.lengthscale, trace["RQ_pathwise.lengthscale"]["value"]
        )


def test_pathwise_shares_the_draws_of_a_composite_kernel():
    """A sum has no cache of its own: its parts are still drawn once each."""
    X, y = _toy_dataset(n=5)
    parts = [
        RationalQuadratic(pyrox_name="RQ_sum"),
        Matern(nu=1.5, pyrox_name="Matern_sum"),
    ]
    for part in parts:
        part.set_prior("lengthscale", dist.LogNormal(0.0, 0.5))
    kernel = parts[0] + parts[1]
    noise_var = jnp.array(0.05)

    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        posterior = GPPrior(kernel=kernel, X=X).condition(y, noise_var)
        PathwiseSampler(posterior, n_features=16).sample_paths(jax.random.key(0))
    assert _sample_sites(trace) == ["Matern_sum.lengthscale", "RQ_sum.lengthscale"]
    # The frozen kernel is the one the cached operator was built with.
    want = posterior.frozen_kernel(X, X) + (1e-6 + noise_var) * jnp.eye(5)
    assert jnp.allclose(posterior.operator.as_matrix(), want, atol=1e-12)

    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        DecoupledPathwiseSampler(
            SparseGPPrior(kernel=kernel, Z=X), FullRankGuide.init(5), n_features=16
        ).sample_paths(jax.random.key(0))
    assert _sample_sites(trace) == ["Matern_sum.lengthscale", "RQ_sum.lengthscale"]


def test_predict_draws_a_composite_kernel_once():
    """The predictive mean and variance of a sum come from the same draw."""
    X, y = _toy_dataset(n=5)
    parts = [RBF(pyrox_name="RBF_a"), RBF(pyrox_name="RBF_b")]
    for part in parts:
        part.set_prior("lengthscale", dist.LogNormal(0.0, 0.5))
    prior = GPPrior(kernel=parts[0] + parts[1], X=X)
    with handlers.seed(rng_seed=0):
        posterior = prior.condition(y, jnp.array(0.05))
    # the kernel with its priors, as a kernel that can't be frozen keeps them
    posterior = dataclasses.replace(posterior, prior=prior)
    with handlers.trace() as trace, handlers.seed(rng_seed=1):
        posterior.predict(X)
    assert _sample_sites(trace) == ["RBF_a.lengthscale", "RBF_b.lengthscale"]


def test_pathwise_stays_in_the_dtype_of_the_data():
    X, y = _toy_dataset(n=5)
    X, y = X.astype(jnp.float32), y.astype(jnp.float32)
    posterior = GPPrior(kernel=RationalQuadratic(), X=X).condition(
        y, jnp.array(0.05, dtype=jnp.float32)
    )
    paths = PathwiseSampler(posterior, n_features=16).sample_paths(jax.random.key(0))
    assert paths.kernel_fn(X, X).dtype == jnp.float32


def test_pathwise_rejects_a_kernel_without_a_spectral_sampler():
    X, y = _toy_dataset(n=5)
    posterior = GPPrior(kernel=Periodic(), X=X).condition(y, jnp.array(0.05))
    with pytest.raises(NotImplementedError, match="spectral"):
        PathwiseSampler(posterior, n_features=16).sample_paths(jax.random.key(0))
