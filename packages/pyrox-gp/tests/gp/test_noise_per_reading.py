"""One noise value per reading in the sparse and non-Gaussian routines (gh-809)."""

import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib
import lineax as lx
import numpy as np
import numpyro
import numpyro.distributions as nd
import pyrox_gp as pg
import pytest


N = 24
X = jnp.linspace(0.0, 10.0, N)[:, None]
SCALE = jnp.where(jnp.arange(N) % 2 == 0, 0.1, 0.6)
Y = jnp.sin(X[:, 0]) + SCALE * jr.normal(jr.key(1), (N,))
INTEGRATOR = gaussx_infer.GaussHermiteIntegrator(order=20)


def _kernel():
    return pg.Matern(nu=1.5)


def _student_t():
    return pg.StudentTLikelihood(df=4.0, scale=SCALE)


def _student_t_reference():
    """The same density with the scale read from the inputs, column 1."""
    return pg.DistLikelihood(
        lambda f, theta, data: nd.StudentT(4.0, f, data["X"][..., 1])
    )


class _FirstColumn(pg.Matern):
    """A kernel of column 0, so that column 1 can carry the scale."""

    def __call__(self, X1, X2):
        return super().__call__(X1[:, :1], X2[:, :1])

    def diag(self, X):
        return super().diag(X[:, :1])

    def frozen(self):
        return kernellib.ActiveDims(super().frozen(), dims=(0,))


def test_gaussian_bound_is_the_evidence_at_the_readings():
    prior = pg.SparseGPPrior(_kernel(), Z=X)
    noise = pg.GaussianLikelihood(SCALE**2)
    guide = pg.ConjugateVI(1.0).step(prior, pg.NaturalGuide.init(N), noise, X, Y)
    bound = pg.svgp_elbo(prior, guide, noise, X, Y)
    exact = pg.GPPrior(_kernel(), X).log_marginal(Y, SCALE**2)
    assert bound.shape == ()
    assert jnp.allclose(bound, exact, atol=1e-2)

    with numpyro.handlers.seed(rng_seed=0), numpyro.handlers.trace() as trace:
        pg.svgp_factor("elbo", prior, guide, noise, X, Y)
    assert jnp.allclose(trace["elbo"]["fn"].log_factor, bound)


def test_gaussian_closed_form_equals_quadrature():
    prior = pg.SparseGPPrior(_kernel(), Z=X[::4])
    guide = pg.FullRankGuide.init(6)
    closed = pg.svgp_elbo(
        prior, guide, pg.GaussianLikelihood(SCALE**2), X, Y, num_data=100
    )
    reference = pg.DistLikelihood(
        lambda f, theta, data: nd.Normal(f, data["X"][..., 1])
    )
    prior2 = pg.SparseGPPrior(
        _FirstColumn(nu=1.5), Z=jnp.column_stack([X[::4], SCALE[::4]])
    )
    numerical = pg.svgp_elbo(
        prior2,
        guide,
        reference,
        jnp.column_stack([X, SCALE]),
        Y,
        integrator=INTEGRATOR,
        num_data=100,
    )
    assert jnp.allclose(closed, numerical, rtol=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize(
    "strategy",
    [
        pg.LaplaceInference(),
        pg.PosteriorLinearization(),
        pg.ExpectationPropagation(damping=0.5),
    ],
    ids=["laplace", "linearisation", "ep"],
)
def test_student_t_scale_per_reading_equals_the_same_density(strategy):
    got = pg.GPPrior(_kernel(), X).condition_nongauss(
        _student_t(), Y, strategy=strategy
    )
    both = jnp.column_stack([X, SCALE])
    want = pg.GPPrior(_FirstColumn(nu=1.5), both).condition_nongauss(
        _student_t_reference(), Y, strategy=strategy
    )
    assert jnp.allclose(got.log_marginal_approx, want.log_marginal_approx, rtol=1e-4)
    for a, b in zip(got.predict(X), want.predict(both), strict=True):
        assert jnp.allclose(a, b, atol=1e-3)


def test_student_t_natural_gradients_use_each_scale():
    prior = pg.SparseGPPrior(_kernel(), Z=X[::4])
    both = jnp.column_stack([X, SCALE])
    prior2 = pg.SparseGPPrior(_FirstColumn(nu=1.5), Z=both[::4])
    cvi = pg.ConjugateVI(0.3, integrator=INTEGRATOR)
    start = pg.NaturalGuide.init(6)
    got = cvi.step(prior, start, _student_t(), X, Y)
    want = cvi.step(prior2, start, _student_t_reference(), both, Y)
    assert jnp.allclose(got.nat1, want.nat1, rtol=1e-4, atol=1e-4)
    assert jnp.allclose(got.nat2, want.nat2, rtol=1e-4, atol=1e-4)


def test_gradients_reach_every_noise_value():
    prior = pg.SparseGPPrior(_kernel(), Z=X[::4])
    guide = pg.FullRankGuide.init(6)

    def bound(scale):
        lik = pg.StudentTLikelihood(4.0, scale)
        return pg.svgp_elbo(prior, guide, lik, X, Y, integrator=INTEGRATOR)

    grad = jax.grad(bound)(SCALE)
    assert grad.shape == (N,)
    assert jnp.all(jnp.isfinite(grad)) and jnp.all(grad != 0.0)


@pytest.mark.parametrize(
    "likelihood",
    [pg.GaussianLikelihood(jnp.ones(5)), pg.StudentTLikelihood(4.0, jnp.ones(5))],
    ids=["gaussian", "student-t"],
)
def test_a_vector_of_another_length_raises(likelihood):
    prior = pg.SparseGPPrior(_kernel(), Z=X[::4])
    with pytest.raises(ValueError, match="one value per reading"):
        pg.svgp_elbo(
            prior, pg.FullRankGuide.init(6), likelihood, X, Y, integrator=INTEGRATOR
        )
    with pytest.raises(ValueError, match="one value per reading"):
        pg.ConjugateVI(1.0, integrator=INTEGRATOR).step(
            prior, pg.NaturalGuide.init(6), likelihood, X, Y
        )


def test_log_prob_and_the_built_likelihood_use_each_noise_value():
    f = jnp.cos(X[:, 0])
    want = nd.Normal(f, SCALE).log_prob(Y)
    noise = pg.GaussianLikelihood(SCALE**2)
    assert jnp.allclose(noise.log_prob(f, Y), want.sum(), rtol=1e-6)
    gradient, curvature = noise.build(Y, {}, {}).site_derivatives(f)
    assert jnp.allclose(gradient, (Y - f) / SCALE**2, rtol=1e-6)
    assert jnp.allclose(curvature, -1.0 / SCALE**2, rtol=1e-6)


def test_float64_errors_do_not_promote_a_float32_fit():
    x, y = X.astype(jnp.float32), Y.astype(jnp.float32)
    prior = pg.SparseGPPrior(_kernel(), Z=x[::4])
    guide = jax.tree.map(lambda a: a.astype(jnp.float32), pg.FullRankGuide.init(6))
    errors = np.asarray(SCALE, dtype=np.float64)
    bound = pg.svgp_elbo(prior, guide, pg.GaussianLikelihood(errors**2), x, y)
    assert bound.dtype == jnp.float32


def test_several_outputs_take_noise_shaped_like_the_readings():
    Y2 = jnp.column_stack([Y, 1.0 - Y])
    noise = jnp.column_stack([SCALE**2, 0.3 * jnp.ones(N)])
    kernel = _kernel()
    prior = pg.MultiOutputSparseGPPrior(
        kernel=pg.LMCKernel(kernels=(kernel, kernel), mixing=jnp.eye(2)),
        inducing=pg.SharedInducingPoints(locations=X[::4]),
    )
    guide = pg.FullRankGuide.init(12)
    got = pg.mo_svgp_elbo(prior, guide, pg.GaussianLikelihood(noise), X, Y2)
    scale = {"scale": jnp.sqrt(noise.T.reshape(-1))}
    f_loc, f_var = _marginals(prior, guide)
    want = gaussx_infer.expected_log_likelihood(
        gaussx_infer.CallableLikelihood(
            lambda f, d: nd.Normal(f, d["scale"]).log_prob(d["y"]),
            {"y": Y2.T.reshape(-1), **scale},
        ),
        gaussx_infer.GaussianState(f_loc, lx.DiagonalLinearOperator(f_var)),
        INTEGRATOR,
    )
    kl = guide.kl_divergence(prior.predictive_blocks(X)[0])
    assert jnp.allclose(got, want - kl, rtol=1e-5)
    with pytest.raises(ValueError, match="one value per reading"):
        pg.mo_svgp_elbo(prior, guide, pg.GaussianLikelihood(noise.reshape(-1)), X, Y2)


def _marginals(prior, guide):
    K_uu, K_fu, K_ff_diag = prior.predictive_blocks(X)
    return guide.predict(K_fu, K_uu, K_ff_diag)
