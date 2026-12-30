"""Joint posteriors, weighted sums and the parts of a sum of kernels (#774, #784)."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro.distributions as dist
import pyrox_gp as px
import pytest
from numpyro import handlers


NOISE = 0.01


def _gap():
    """Forty readings of a sine with a gap from 4 to 6, and points in the gap."""
    X = jnp.concatenate([jnp.linspace(0.0, 4.0, 20), jnp.linspace(6.0, 10.0, 20)])
    return X[:, None], jnp.sin(X), jnp.linspace(4.0, 6.0, 30)[:, None]


def _sum_kernel():
    return px.RBF(init_lengthscale=2.0) + px.Matern(nu=1.5, init_lengthscale=0.5)


def _dense(kernel, X, X_star, noise=NOISE, jitter=1e-6):
    """Reference: eq. 2.24 of Rasmussen & Williams with a dense inverse."""
    A = kernel(X, X) + (noise + jitter) * jnp.eye(len(X))
    cross = kernel(X_star, X)
    return kernel(X_star, X_star) - cross @ jnp.linalg.solve(A, cross.T)


def _solvers():
    return {
        "dense": {},
        "matrix_free": {
            "matrix_free": True,
            "solver": px.matfree_solver(rank=20, key=jr.key(0), rtol=1e-10),
        },
    }


@pytest.mark.parametrize("route", ["dense", "matrix_free"])
def test_joint_and_sums_match_the_dense_formula(route):
    X, y, X_star = _gap()
    prior = px.GPPrior(px.RBF(), X, jitter=1e-6, **_solvers()[route])
    posterior = prior.condition(y, jnp.asarray(NOISE))
    joint = posterior.predict_joint(X_star)
    expected = _dense(kl.RBF(1.0), X, X_star)
    jitter = 1e-6 * jnp.eye(len(X_star))
    assert jnp.allclose(joint.covariance_matrix, expected + jitter, atol=1e-7)
    mean, var = posterior.predict(X_star)
    assert jnp.allclose(joint.mean, mean, atol=1e-10)
    assert jnp.allclose(joint.variance, var + 1e-6, atol=1e-7)

    A = jr.normal(jr.key(1), (3, len(X_star)))
    sums = posterior.predict_linear(X_star, A)
    assert jnp.allclose(sums.mean, A @ mean, atol=1e-8)
    expected_sums = A @ (expected + jitter) @ A.T
    assert jnp.allclose(sums.covariance_matrix, expected_sums, atol=1e-6)


def test_joint_draws_give_the_error_of_an_average():
    X, y, X_star = _gap()
    posterior = px.GPPrior(px.RBF(), X).condition(y, jnp.asarray(NOISE))
    average = jnp.full((1, len(X_star)), 1 / len(X_star))
    exact = posterior.predict_linear(X_star, average).variance[0] ** 0.5
    draws = posterior.sample(jr.key(0), X_star, 20_000, joint=True)
    # the relative error of a standard deviation from S draws is 1 / √(2S) = 0.5 %
    assert jnp.allclose(draws.mean(axis=1).std(), exact, rtol=0.02)
    apart = posterior.sample(jr.key(0), X_star, 20_000, joint=False)
    assert apart.mean(axis=1).std() < 0.4 * exact


def test_the_default_of_joint_warns_and_stays_independent():
    X, y, X_star = _gap()
    posterior = px.GPPrior(px.RBF(), X).condition(y, jnp.asarray(NOISE))
    with pytest.warns(DeprecationWarning, match="joint=True"):
        draws = posterior.sample(jr.key(0), X_star, 3)
    assert jnp.array_equal(draws, posterior.sample(jr.key(0), X_star, 3, joint=False))


def test_float32_draws_are_finite():
    X, y, _ = _gap()
    X, y = X.astype(jnp.float32), y.astype(jnp.float32)
    posterior = px.GPPrior(px.RBF(), X).condition(y, jnp.float32(NOISE))
    X_star = jnp.linspace(0.0, 10.0, 500, dtype=jnp.float32)[:, None]
    draws = posterior.sample(jr.key(0), X_star, 2, joint=True)
    assert draws.dtype == jnp.float32
    assert jnp.isfinite(draws).all()


def test_mean_function_is_in_the_joint_and_the_sums():
    X, y, X_star = _gap()
    prior = px.GPPrior(px.RBF(), X, mean_fn=lambda x: 3.0 + x[:, 0])
    posterior = prior.condition(y, jnp.asarray(NOISE))
    mean = posterior.predict_mean(X_star)
    assert jnp.allclose(posterior.predict_joint(X_star).mean, mean)
    total = posterior.predict_linear(X_star, jnp.ones((1, len(X_star))))
    assert jnp.allclose(total.mean[0], mean.sum())


GUIDES = {
    "full": lambda m, L: px.FullRankGuide(m, L),
    "mean_field": lambda m, L: px.MeanFieldGuide(m, jnp.abs(jnp.diagonal(L))),
    "whitened": lambda m, L: px.WhitenedGuide(m, L),
    "natural": lambda m, L: px.NaturalGuide.init(len(m)),
    "delta": lambda m, L: px.DeltaGuide(m),
    "decoupled": lambda m, L: px.DecoupledGuide(
        px.WhitenedGuide(m[:-2], L[:-2, :-2]), m[-2:]
    ),
}


def _sparse(guide, kernel=None):
    Z = jnp.linspace(0.0, 10.0, 7)[:, None]
    m = jr.normal(jr.key(0), (7,))
    L = 0.3 * jnp.tril(jr.normal(jr.key(1), (7, 7))) + 0.5 * jnp.eye(7)
    prior = px.SparseGPPrior(
        kernel or px.RBF(), Z=Z, mean_fn=lambda x: x[:, 0], jitter=1e-6
    )
    return prior.condition(GUIDES[guide](m, L))


@pytest.mark.parametrize("guide", GUIDES)
def test_sparse_joint_agrees_with_the_marginals(guide):
    posterior = _sparse(guide)
    X_star = jnp.linspace(1.0, 4.0, 9)[:, None]
    mean, var = posterior.predict(X_star)
    joint = posterior.predict_joint(X_star)
    assert jnp.allclose(joint.mean, mean, atol=1e-9)
    # `predict` of an unwhitened guide adds jitter of its own, about 1e-6
    assert jnp.allclose(joint.variance, var, atol=2e-5)
    # the variance of f(x₁) + f(x₂) from the marginals of a sum
    A = jr.normal(jr.key(2), (2, 9))
    sums = posterior.predict_linear(X_star, A)
    expected = A @ joint.covariance_matrix @ A.T
    assert jnp.allclose(sums.covariance_matrix, expected, atol=1e-9)
    assert posterior.sample(jr.key(3), X_star, 4).shape == (4, 9)


def test_sparse_joint_matches_the_dense_formula():
    posterior = _sparse("full")
    guide, Z = posterior.guide, posterior.prior.Z
    X_star = jnp.linspace(1.0, 4.0, 9)[:, None]
    k = kl.RBF(1.0)
    B = jnp.linalg.solve(k(Z, Z) + 1e-6 * jnp.eye(7), k(Z, X_star))
    S = guide.scale_tril @ guide.scale_tril.T
    expected = k(X_star, X_star) - k(X_star, Z) @ B + B.T @ S @ B
    got = posterior.predict_joint(X_star).covariance_matrix
    assert jnp.allclose(got, expected + 1e-6 * jnp.eye(9), atol=1e-10)


def test_a_guide_without_a_joint_says_so():
    class Marginal(px.DeltaGuide):
        predict_joint = None

    posterior = px.SparseGPPrior(px.RBF(), Z=jnp.zeros((1, 1))).condition(
        Marginal(jnp.zeros(1))
    )
    with pytest.raises(NotImplementedError, match="Marginal has no predict_joint"):
        posterior.predict_joint(jnp.ones((2, 1)))


@pytest.mark.parametrize("family", ["icm", "lmc"])
def test_multi_output_joint_matches_the_dense_formula(family):
    X, y, X_star = _gap()
    X, y, X_star = X[::4], y[::4], X_star[::5]
    W = jnp.array([[1.0], [0.6]])
    if family == "icm":
        kernel = px.ICMKernel(px.RBF(), W, kappa=jnp.array([0.1, 0.2]))
    else:
        kernel = px.LMCKernel(
            (px.RBF(), px.Matern(nu=1.5)), jnp.concatenate([W, W[::-1]], axis=1)
        )
    prior = px.MultiOutputGPPrior(kernel, X, jitter=1e-6)
    posterior = prior.condition(jnp.stack([y, -y], axis=1), jnp.array([0.01, 0.1]))
    size = 2 * len(X)
    A = kernel.full_covariance(X) + jnp.diag(jnp.repeat(jnp.array([0.01, 0.1]), 10))
    cross = kernel.cross_covariance(X_star, X)
    expected = kernel.full_covariance(X_star) - cross @ jnp.linalg.solve(
        A + 1e-6 * jnp.eye(size), cross.T
    )
    expected = expected + 1e-6 * jnp.eye(len(expected))
    joint = posterior.predict_joint(X_star)
    assert jnp.allclose(joint.covariance_matrix, expected, atol=1e-9)
    mean, var = posterior.predict(X_star)
    assert jnp.allclose(joint.mean.reshape(2, -1).T, mean, atol=1e-10)

    weights = jr.normal(jr.key(1), (3, *mean.shape))
    flat = weights.transpose(0, 2, 1).reshape(3, -1)
    sums = posterior.predict_linear(X_star, weights)
    assert jnp.allclose(sums.mean, (weights * mean).sum(axis=(1, 2)), atol=1e-9)
    assert jnp.allclose(sums.covariance_matrix, flat @ expected @ flat.T, atol=1e-8)

    draws = posterior.sample(jr.key(2), X_star, 20_000, joint=True)
    assert draws.shape == (20_000, *mean.shape)
    # 4 standard errors of a mean, and of a variance, over 20,000 draws
    assert jnp.all(jnp.abs(draws.mean(0) - mean) < 4 * jnp.sqrt(var / 20_000))
    assert jnp.allclose(draws.var(0), var, rtol=0.05)


def test_oilmm_joint_draws_have_the_joint_covariance():
    X, y, X_star = _gap()
    W = jnp.array([[0.6], [0.8]])
    prior = px.OILMMGPPrior(px.OILMMKernel(kernels=(px.RBF(),), mixing=W), X)
    posterior = prior.condition(jnp.stack([y, y], axis=1), jnp.asarray(NOISE))
    draws = posterior.sample(jr.key(0), X_star, 20_000, joint=True)
    latent = posterior.latents[0]
    average = jnp.full((1, len(X_star)), 1 / len(X_star))
    exact = latent.predict_linear(X_star, average).variance[0] ** 0.5
    # outputs are 0.6 and 0.8 of one process; 0.5 % sampling error as above
    spread = draws.mean(axis=1).std(axis=0)
    assert jnp.allclose(spread, W[:, 0] * exact, rtol=0.02)


# ---- the parts of a sum -------------------------------------------------------


@pytest.mark.parametrize("route", ["dense", "matrix_free", "sparse"])
def test_components_add_up(route):
    X, y, X_star = _gap()
    if route == "sparse":
        posterior = _sparse("full", _sum_kernel())
    else:
        prior = px.GPPrior(
            _sum_kernel(), X, mean_fn=lambda x: x[:, 0], **_solvers()[route]
        )
        posterior = prior.condition(y, jnp.asarray(NOISE))
    mean, var = posterior.predict(X_star)
    means, cov = posterior.predict_components(X_star, cov=True)
    assert cov.shape == (2, 2, len(X_star))
    assert jnp.allclose(means.sum(axis=0) + X_star[:, 0], mean, atol=1e-9)
    # solves to 1e-10, and the jitter of the marginal sparse route
    assert jnp.allclose(cov.sum(axis=(0, 1)), var, atol=2e-5)

    _, variances = posterior.predict_components(X_star)
    for c in range(2):
        part_mean, part_var = posterior.predict_component(X_star, c)
        assert jnp.allclose(part_mean, means[c], atol=1e-9)
        assert jnp.allclose(part_var, cov[c, c], atol=2e-5)
        assert jnp.allclose(part_var, variances[c], atol=1e-9)
    both, both_var = posterior.predict_component(X_star, (0, 1))
    assert jnp.allclose(both, means.sum(axis=0), atol=1e-9)
    assert jnp.allclose(both_var, var, atol=1e-7)


def test_component_matches_the_formula():
    X, y, X_star = _gap()
    trend, weather = kl.RBF(2.0), kl.Matern(0.5, nu=1.5)
    posterior = px.GPPrior(trend + weather, X, jitter=1e-6).condition(
        y, jnp.asarray(NOISE)
    )
    A = trend(X, X) + weather(X, X) + (NOISE + 1e-6) * jnp.eye(len(X))
    cross = trend(X_star, X)
    mean, var = posterior.predict_component(X_star, 0)
    assert jnp.allclose(mean, cross @ jnp.linalg.solve(A, y), atol=1e-9)
    expected = 1.0 - jnp.diagonal(cross @ jnp.linalg.solve(A, cross.T))
    assert jnp.allclose(var, expected, atol=1e-9)


def test_a_sum_of_one_term_is_the_whole():
    X, y, X_star = _gap()
    posterior = px.GPPrior(kl.Sum(kl.RBF(1.0)), X).condition(y, jnp.asarray(NOISE))
    part, whole = posterior.predict_component(X_star, 0), posterior.predict(X_star)
    assert jax.tree.all(jax.tree.map(jnp.allclose, part, whole))


def test_components_reject_other_kernels_and_positions():
    X, y, X_star = _gap()
    noise = jnp.asarray(NOISE)
    alone = px.GPPrior(px.RBF(), X).condition(y, noise)
    with pytest.raises(ValueError, match="sum at its top level"):
        alone.predict_component(X_star, 0)
    posterior = px.GPPrior(_sum_kernel(), X).condition(y, noise)
    with pytest.raises(ValueError, match="different terms"):
        posterior.predict_component(X_star, (0, 0))
    with pytest.raises(IndexError):
        posterior.predict_component(X_star, 2)


def test_components_draw_every_prior_once():
    X, y, X_star = _gap()

    trend, season = px.RBF(pyrox_name="trend"), px.RBF(pyrox_name="season")
    trend.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    season.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    fitted = {"trend.lengthscale": 2.0, "season.lengthscale": 0.5}
    prior = px.GPPrior(trend + season, X)
    posterior = handlers.substitute(
        lambda: prior.condition(y, jnp.asarray(NOISE)), fitted
    )()
    # the kernel with its priors, as a kernel that can't be frozen keeps them
    posterior = dataclasses.replace(posterior, prior=prior)

    def predict():
        return posterior.predict_components(X_star, cov=True)

    trace = handlers.trace(handlers.substitute(predict, fitted)).get_trace()
    sampled = [name for name, site in trace.items() if site["type"] == "sample"]
    assert sorted(sampled) == ["season.lengthscale", "trend.lengthscale"]


def test_a_well_known_average_has_no_negative_variance_in_float32():
    rows = jnp.linspace(0.0, 1.0, 1000, dtype=jnp.float32)[:, None]
    prior = px.GPPrior(kl.RBF(0.3), rows)
    posterior = prior.condition(jnp.sin(6 * rows[:, 0]), jnp.asarray(1e-4, jnp.float32))
    average = posterior.predict_linear(rows, jnp.full((1, 1000), 1e-3, jnp.float32))
    assert average.variance.dtype == jnp.float32
    assert 0 < average.variance[0] < 1e-5
