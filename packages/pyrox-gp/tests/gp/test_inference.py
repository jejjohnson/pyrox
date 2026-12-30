"""Tests for ``pyrox_gp`` SVGP inference entry points.

Covers :func:`svgp_elbo`, :func:`svgp_factor`, and :class:`ConjugateVI`.
"""

from __future__ import annotations

import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpyro.distributions as nd
import pyrox_gp as px
import pytest
from gaussx_infer import GaussHermiteIntegrator, variational_elbo_gaussian
from numpyro import handlers
from pyrox_gauss._expected_log_density import _per_site_expectation
from pyrox_gp import (
    RBF,
    BernoulliLikelihood,
    ConjugateVI,
    DistLikelihood,
    FullRankGuide,
    GaussianLikelihood,
    GPPrior,
    HeteroscedasticGaussianLikelihood,
    NaturalGuide,
    PoissonLikelihood,
    SoftmaxLikelihood,
    SparseGPPrior,
    StudentTLikelihood,
    WhitenedGuide,
    svgp_elbo,
    svgp_factor,
)
from pyrox_gp._inference import _expected_log_likelihood
from pyrox_gp._protocols import Likelihood


def _toy(M: int = 5, N: int = 10, seed: int = 0):
    """Return a toy sparse GP setup."""
    Z = jnp.linspace(-2.0, 2.0, M).reshape(-1, 1)
    X = jnp.linspace(-3.0, 3.0, N).reshape(-1, 1)
    y = jnp.sin(X.squeeze(-1)) + 0.1 * jr.normal(jr.PRNGKey(seed), (N,))
    prior = SparseGPPrior(
        kernel=RBF(init_variance=1.0, init_lengthscale=0.5),
        Z=Z,
        jitter=1e-4,
    )
    return prior, X, y


# --- svgp_elbo: Gaussian path ----------------------------------------------


def test_svgp_elbo_gaussian_returns_finite_scalar():
    prior, X, y = _toy()
    guide = FullRankGuide.init(num_inducing=prior.num_inducing)
    lik = GaussianLikelihood(noise_var=0.1)
    elbo = svgp_elbo(prior, guide, lik, X, y)
    assert elbo.shape == ()
    assert jnp.isfinite(elbo)


def test_svgp_elbo_gaussian_matches_gaussx_direct():
    """The Gaussian fast path delegates to
    :func:`gaussx_infer.variational_elbo_gaussian` — verify the result matches
    a manual call with the same predictive moments and KL."""
    prior, X, y = _toy()
    guide = FullRankGuide.init(num_inducing=prior.num_inducing)
    lik = GaussianLikelihood(noise_var=0.1)
    elbo_pyrox = svgp_elbo(prior, guide, lik, X, y)

    K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(X)
    f_loc, f_var = guide.predict(K_xz, K_zz_op, K_xx_diag)
    f_loc = f_loc + prior.mean(X)
    kl = guide.kl_divergence(K_zz_op)
    elbo_ref = variational_elbo_gaussian(y, f_loc, f_var, 0.1, kl)
    assert jnp.allclose(elbo_pyrox, elbo_ref, atol=1e-5)


def test_svgp_elbo_gaussian_increases_with_better_guide():
    """A guide whose mean is closer to the data should produce a higher
    ELBO than the default zero-mean initialization."""
    prior, X, y = _toy()
    lik = GaussianLikelihood(noise_var=0.1)
    guide_bad = FullRankGuide.init(num_inducing=prior.num_inducing)
    elbo_bad = svgp_elbo(prior, guide_bad, lik, X, y)

    K_zz_op = prior.inducing_operator()
    alpha = jnp.linalg.solve(K_zz_op.as_matrix(), jnp.sin(prior.Z.squeeze(-1)))
    guide_good = FullRankGuide(mean=alpha, scale_tril=guide_bad.scale_tril)
    elbo_good = svgp_elbo(prior, guide_good, lik, X, y)
    assert elbo_good > elbo_bad


# --- svgp_elbo: non-conjugate path -----------------------------------------


def test_svgp_elbo_bernoulli_returns_finite_scalar():
    prior, X, _ = _toy()
    y = jnp.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0])
    guide = FullRankGuide.init(num_inducing=prior.num_inducing)
    lik = DistLikelihood(lambda f: nd.Bernoulli(logits=f))
    elbo = svgp_elbo(
        prior,
        guide,
        lik,
        X,
        y,
        integrator=GaussHermiteIntegrator(order=20),
    )
    assert elbo.shape == ()
    assert jnp.isfinite(elbo)


def test_svgp_elbo_nonconjugate_requires_integrator():
    prior, X, _ = _toy()
    y = jnp.ones(10)
    guide = FullRankGuide.init(num_inducing=prior.num_inducing)
    lik = DistLikelihood(lambda f: nd.Bernoulli(logits=f))
    with pytest.raises(ValueError, match="integrator"):
        svgp_elbo(prior, guide, lik, X, y)


# --- svgp_factor -----------------------------------------------------------


def test_svgp_factor_registers_in_numpyro_trace():
    prior, X, y = _toy()
    guide = FullRankGuide.init(num_inducing=prior.num_inducing)
    lik = GaussianLikelihood(noise_var=0.1)

    def model():
        svgp_factor("elbo", prior, guide, lik, X, y)

    with handlers.trace() as tr, handlers.seed(rng_seed=0):
        model()

    assert "elbo" in tr


# --- ConjugateVI -----------------------------------------------------------


def test_cvi_step_returns_natural_guide():
    prior, X, y = _toy()
    guide = NaturalGuide.init(num_inducing=prior.num_inducing)
    lik = GaussianLikelihood(noise_var=0.1)
    cvi = ConjugateVI(damping=0.5)
    new_guide = cvi.step(prior, guide, lik, X, y)
    assert isinstance(new_guide, NaturalGuide)
    assert new_guide.nat1.shape == guide.nat1.shape


def test_cvi_step_changes_natural_parameters():
    prior, X, y = _toy()
    guide = NaturalGuide.init(num_inducing=prior.num_inducing)
    lik = GaussianLikelihood(noise_var=0.1)
    cvi = ConjugateVI(damping=1.0)
    new_guide = cvi.step(prior, guide, lik, X, y)
    assert not jnp.allclose(new_guide.nat1, guide.nat1)


def test_cvi_step_damping_zero_is_identity():
    prior, X, y = _toy()
    guide = NaturalGuide.init(num_inducing=prior.num_inducing)
    lik = GaussianLikelihood(noise_var=0.1)
    cvi = ConjugateVI(damping=0.0)
    new_guide = cvi.step(prior, guide, lik, X, y)
    assert jnp.allclose(new_guide.nat1, guide.nat1, atol=1e-6)
    assert jnp.allclose(new_guide.nat2, guide.nat2, atol=1e-6)


def test_cvi_gaussian_elbo_converges():
    """Repeated CVI steps on a Gaussian regression toy should converge
    to an ELBO substantially better than the initial value. The
    trajectory may oscillate early (natural-gradient methods can
    overshoot), so we check convergence, not strict monotonicity."""
    prior, X, y = _toy()
    guide = NaturalGuide.init(num_inducing=prior.num_inducing)
    lik = GaussianLikelihood(noise_var=0.1)
    cvi = ConjugateVI(damping=0.5)

    elbo_init = float(svgp_elbo(prior, guide, lik, X, y))
    for _ in range(10):
        guide = cvi.step(prior, guide, lik, X, y)
    elbo_final = float(svgp_elbo(prior, guide, lik, X, y))

    assert elbo_final > elbo_init + 10.0


@pytest.mark.parametrize(
    "likelihood",
    [
        GaussianLikelihood(noise_var=0.1),
        DistLikelihood(lambda f: nd.Gumbel(loc=f, scale=0.5)),
    ],
    ids=["gaussian", "gumbel"],
)
def test_cvi_is_invariant_to_a_constant_shift(likelihood):
    """A prior mean c with data y + c gives the guide of mean 0 with data y.

    Both likelihoods depend on y - f only, and the guide is over the
    zero-mean process, so the shift must cancel (pyrox#219).
    """
    prior, X, y = _toy()
    shift = 40.0
    shifted = SparseGPPrior(
        kernel=prior.kernel,
        Z=prior.Z,
        mean_fn=lambda Xq: jnp.full(Xq.shape[0], shift),
        jitter=prior.jitter,
    )
    cvi = ConjugateVI(damping=0.5, integrator=GaussHermiteIntegrator(order=20))
    want = got = NaturalGuide.init(num_inducing=prior.num_inducing)
    for _ in range(5):
        want = cvi.step(prior, want, likelihood, X, y)
        got = cvi.step(shifted, got, likelihood, X, y + shift)
    # x64 round-off of y + 40 - 40, amplified by K_zz^{-1}.
    assert jnp.allclose(got.nat1, want.nat1, rtol=1e-8, atol=1e-8)
    assert jnp.allclose(got.nat2, want.nat2, rtol=1e-8, atol=1e-8)


def test_cvi_gaussian_full_step_matches_exact_gp_with_a_mean():
    """With Z = X and a Gaussian likelihood, one full step is the exact posterior."""
    _, X, y = _toy(N=6)
    mean_fn = lambda Xq: 15.0 + 2.0 * Xq[:, 0]
    y = y + mean_fn(X)
    kernel = RBF(init_variance=1.0, init_lengthscale=0.5)
    prior = SparseGPPrior(kernel=kernel, Z=X, mean_fn=mean_fn, jitter=1e-8)
    guide = ConjugateVI(damping=1.0).step(
        prior,
        NaturalGuide.init(num_inducing=6),
        GaussianLikelihood(noise_var=0.1),
        X,
        y,
    )
    K_zz_op, K_xz, K_xx_diag = prior.predictive_blocks(X)
    loc, var = guide.predict(K_xz, K_zz_op, K_xx_diag)
    exact = GPPrior(kernel=kernel, X=X, mean_fn=mean_fn, jitter=1e-8)
    want_loc, want_var = exact.condition(y, jnp.asarray(0.1)).predict(X)
    # Limited by the 1e-8 jitter, which the two models add in different places.
    assert jnp.allclose(loc + mean_fn(X), want_loc, atol=1e-6)
    assert jnp.allclose(var, want_var, atol=1e-6)


def test_cvi_nonconjugate_requires_integrator():
    prior, X, _ = _toy()
    y = jnp.ones(10)
    guide = NaturalGuide.init(num_inducing=prior.num_inducing)
    lik = DistLikelihood(lambda f: nd.Bernoulli(logits=f))
    cvi = ConjugateVI(damping=0.5)
    with pytest.raises(ValueError, match="integrator"):
        cvi.step(prior, guide, lik, X, y)


# --- one per-site expectation (#334) ---------------------------------------


def _integrate_per_site(integrator, fn, mean, var, y):
    """The old path: the full ``integrate`` on a lifted 1-D Gaussian per site."""

    def per_site(mean_n, var_n, y_n):
        cov = lx.MatrixLinearOperator(var_n[None, None], lx.positive_semidefinite_tag)
        state = gaussx_infer.GaussianState(mean=mean_n[None], cov=cov)
        lifted = lambda f: fn(f[0], y_n)[None]
        return integrator.integrate(lifted, state).state.mean[0]

    return jax.vmap(per_site)(mean, var, y)


@pytest.mark.parametrize(
    "integrator",
    [
        gaussx_infer.GaussHermiteIntegrator(order=20),
        gaussx_infer.UnscentedIntegrator(alpha=1.0),
        gaussx_infer.TaylorIntegrator(),
    ],
    ids=["gauss_hermite", "unscented", "taylor"],
)
def test_per_site_expectation_matches_integrate(integrator):
    mean = jnp.array([0.2, -0.4, 1.1])
    var = jnp.array([0.5, 0.1, 0.9])
    y = jnp.array([1.0, 0.0, 2.0])
    fn = lambda f, y_n: y_n * f - jnp.exp(f)
    got = _per_site_expectation(integrator, fn, mean, var, y)
    expected = _integrate_per_site(integrator, fn, mean, var, y)
    assert jnp.allclose(got, expected, rtol=1e-12, atol=0.0)


def test_expected_log_likelihood_matches_a_direct_sum_of_expectations():
    lik = PoissonLikelihood()
    integrator = gaussx_infer.GaussHermiteIntegrator(order=20)
    mean = jnp.array([0.2, -0.4])
    var = jnp.array([0.5, 0.1])
    y = jnp.array([1.0, 3.0])
    per_site = _integrate_per_site(
        integrator, lambda f, y_n: lik.log_prob(f[None], y_n[None]), mean, var, y
    )
    got = _expected_log_likelihood(lik, y, mean, var, integrator)
    assert jnp.allclose(got, per_site.sum(), rtol=1e-12, atol=0.0)


class _RecordsInputs(Likelihood):
    """A conditional likelihood whose log-density reads ``X``."""

    def log_prob(self, f, y, X=None):
        return -jnp.sum((y - f - X[0]) ** 2)


class _OldSignature(Likelihood):
    """A likelihood from before ``X``: a third argument would raise."""

    def log_prob(self, f, y):
        return -jnp.sum((y - f) ** 2)


def test_expected_log_likelihood_passes_each_site_its_input():
    integrator = gaussx_infer.GaussHermiteIntegrator(order=8)
    mean = jnp.zeros(3)
    var = jnp.zeros(3) + 1e-12
    y = jnp.array([1.0, 2.0, 3.0])
    X = jnp.array([[1.0], [2.0], [3.0]])
    # y - f - X = 0 at every site when each site sees its own input.
    got = _expected_log_likelihood(_RecordsInputs(), y, mean, var, integrator, X)
    assert jnp.allclose(got, 0.0, atol=1e-10)


def test_expected_log_likelihood_gives_an_old_signature_no_third_argument():
    integrator = gaussx_infer.GaussHermiteIntegrator(order=8)
    y = jnp.array([1.0, 2.0])
    X = jnp.array([[1.0], [2.0]])
    got = _expected_log_likelihood(
        _OldSignature(), y, jnp.zeros(2), jnp.ones(2), integrator, X
    )
    # E[-(y - f)²] = -(y² + 1) for f ~ N(0, 1)
    assert jnp.allclose(got, -(y**2 + 1.0).sum(), rtol=1e-12, atol=0.0)


# --- batches: num_data ------------------------------------------------------


def _batches_problem(num_data=12, batch=4):
    X = jnp.linspace(-1.0, 1.0, num_data)[:, None]
    y = jnp.sin(3.0 * X[:, 0])
    prior = SparseGPPrior(RBF(), Z=jnp.linspace(-1.0, 1.0, 5)[:, None])
    order = jr.permutation(jr.key(3), num_data).reshape(-1, batch)
    return prior, X, y, order


@pytest.mark.parametrize("likelihood", ["gaussian", "bernoulli"])
def test_svgp_elbo_batches_average_to_the_whole_bound(likelihood):
    prior, X, y, order = _batches_problem()
    guide = WhitenedGuide.init(5, scale=0.7)
    if likelihood == "gaussian":
        lik, integrator = GaussianLikelihood(0.1), None
    else:
        y = (y > 0).astype(float)
        lik = DistLikelihood(lambda f: nd.Bernoulli(logits=f))
        integrator = GaussHermiteIntegrator(order=20)
    whole = svgp_elbo(prior, guide, lik, X, y, integrator=integrator)
    parts = [
        svgp_elbo(prior, guide, lik, X[b], y[b], integrator=integrator, num_data=12)
        for b in order
    ]
    assert jnp.allclose(jnp.mean(jnp.stack(parts)), whole, rtol=1e-12)


def test_svgp_factor_passes_num_data_on():
    prior, X, y, order = _batches_problem()
    guide, lik, b = WhitenedGuide.init(5), GaussianLikelihood(0.1), order[0]
    tr = handlers.trace(svgp_factor).get_trace(
        "elbo", prior, guide, lik, X[b], y[b], num_data=12
    )
    expected = svgp_elbo(prior, guide, lik, X[b], y[b], num_data=12)
    assert jnp.allclose(tr["elbo"]["fn"].log_factor, expected)


def test_cvi_batches_average_to_the_whole_step():
    prior, X, y, order = _batches_problem()
    lik, cvi = GaussianLikelihood(0.1), ConjugateVI(damping=0.4)
    guide = NaturalGuide.init(num_inducing=5)
    whole = cvi.step(prior, guide, lik, X, y)
    parts = [cvi.step(prior, guide, lik, X[b], y[b], num_data=12) for b in order]
    nat1 = jnp.mean(jnp.stack([g.nat1 for g in parts]), axis=0)
    nat2 = jnp.mean(jnp.stack([g.nat2 for g in parts]), axis=0)
    assert jnp.allclose(nat1, whole.nat1, rtol=1e-8, atol=1e-8)
    assert jnp.allclose(nat2, whole.nat2, rtol=1e-8, atol=1e-8)


# --- likelihoods over several latent functions (pyrox#770) -----------------

_MULTI_LATENT = [
    HeteroscedasticGaussianLikelihood(),
    SoftmaxLikelihood(num_classes=3),
]


@pytest.mark.parametrize("likelihood", _MULTI_LATENT, ids=lambda v: type(v).__name__)
@pytest.mark.parametrize("entry", ["elbo", "factor", "cvi", "deep", "multi_output"])
def test_variational_paths_refuse_several_latents(entry, likelihood):
    # with one latent the readings dropped out of the bound without an error
    X = jnp.linspace(0.0, 1.0, 6)[:, None]
    y = jnp.zeros(6, dtype=int)
    prior = SparseGPPrior(kernel=RBF(), Z=X[::2])
    rule = GaussHermiteIntegrator(5)
    guide = FullRankGuide.init(3)

    def run():
        if entry == "elbo":
            svgp_elbo(prior, guide, likelihood, X, y, integrator=rule)
        elif entry == "factor":
            svgp_factor("f", prior, guide, likelihood, X, y, integrator=rule)
        elif entry == "cvi":
            step = ConjugateVI(integrator=rule).step
            step(prior, NaturalGuide.init(3), likelihood, X, y)
        elif entry == "deep":
            deep = px.DeepGP((px.InducingLayer(prior, (WhitenedGuide.init(3),)),))
            px.deep_gp_elbo(deep, likelihood, X, y, jr.key(0), integrator=rule)
        else:
            mixed = px.MultiOutputSparseGPPrior(
                px.LMCKernel(kernels=(RBF(),), mixing=jnp.ones((2, 1))),
                px.SharedInducingPoints(X[::2]),
            )
            Y = jnp.stack([y, y], axis=1)
            px.mo_svgp_elbo(mixed, (guide,), likelihood, X, Y, integrator=rule)

    with pytest.raises(ValueError, match="latent functions per reading"):
        run()


@pytest.mark.parametrize(
    "likelihood",
    [
        GaussianLikelihood(0.1),
        BernoulliLikelihood(),
        PoissonLikelihood(),
        StudentTLikelihood(df=4.0, scale=0.5),
    ],
    ids=lambda v: type(v).__name__,
)
def test_svgp_elbo_depends_on_the_readings(likelihood):
    X = jnp.linspace(0.0, 1.0, 6)[:, None]
    prior = SparseGPPrior(kernel=RBF(), Z=X[::2])
    guide = WhitenedGuide(mean=jnp.ones(3), scale_tril=jnp.eye(3))
    zeros, ones = (
        svgp_elbo(prior, guide, likelihood, X, y, integrator=GaussHermiteIntegrator(10))
        for y in (jnp.zeros(6), jnp.ones(6))
    )
    assert abs(zeros - ones) > 1e-3


# --- ConjugateVI with a likelihood that is not log-concave (pyrox#771) -----


def _readings_with_outliers(num_inducing=12):
    X = jnp.linspace(0.0, 10.0, 200)[:, None]
    y = jnp.sin(X[:, 0]).at[::10].add(5.0)
    prior = SparseGPPrior(
        kernel=RBF(), Z=jnp.linspace(0.0, 10.0, num_inducing)[:, None]
    )
    return prior, StudentTLikelihood(df=4.0, scale=0.1), X, y


@pytest.mark.parametrize(
    ("x64", "num_inducing", "damping"),
    [(True, 12, 1.0), (True, 12, 0.5), (True, 12, 0.1), (False, 25, 0.5)],
)
def test_cvi_keeps_the_precision_positive_definite(x64, num_inducing, damping):
    # 25 inducing points in float32: condition numbers of 1e7, where the
    # precision was lost to rounding before its terms were summed as squares
    with jax.enable_x64(x64):
        prior, likelihood, X, y = _readings_with_outliers(num_inducing)
        cvi = ConjugateVI(damping=damping, integrator=GaussHermiteIntegrator(20))
        step = jax.jit(lambda guide: cvi.step(prior, guide, likelihood, X, y))
        guide = NaturalGuide.init(num_inducing)
        for _ in range(30):
            guide = step(guide)
            assert jnp.isfinite(jnp.linalg.cholesky(-2.0 * guide.nat2)).all()


def test_cvi_with_outliers_reaches_the_maximum_of_the_bound():
    prior, likelihood, X, y = _readings_with_outliers()
    rule = GaussHermiteIntegrator(20)
    cvi = ConjugateVI(damping=0.1, integrator=rule)
    step = jax.jit(lambda guide: cvi.step(prior, guide, likelihood, X, y))
    guide = NaturalGuide.init(12)
    for _ in range(200):
        guide = step(guide)

    mean, cov = guide._moments()
    optimum = FullRankGuide(mean=mean, scale_tril=jnp.linalg.cholesky(cov))

    def bound(moments):
        candidate = FullRankGuide(mean=moments[0], scale_tril=moments[1])
        return svgp_elbo(prior, candidate, likelihood, X, y, integrator=rule)

    # stationary for a direct maximisation: scaled by the guide's own spread
    grad_mean, grad_tril = jax.grad(bound)((optimum.mean, optimum.scale_tril))
    spread = optimum.scale_tril
    assert jnp.abs(spread.T @ grad_mean).max() < 1e-4
    assert jnp.abs(jnp.tril(spread.T @ jnp.tril(grad_tril))).max() < 1e-4
