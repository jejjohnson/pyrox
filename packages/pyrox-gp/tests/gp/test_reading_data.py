"""Extra data per reading, the probit link and the ELBO without its KL (gh-815, 816)."""

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy as jsp
import numpyro.distributions as nd
import pyrox_gp as pg
import pytest
from numpyro import handlers


N = 24
X = jnp.linspace(0.0, 6.0, N)[:, None]
Z = X[::4]
AREA = jnp.exp(0.8 * jr.normal(jr.key(0), (N,)))
COUNTS = jr.poisson(jr.key(1), AREA * jnp.exp(1.0 + jnp.sin(X[:, 0]))).astype(float)
RULE = gaussx_infer.GaussHermiteIntegrator(order=20)
PER_AREA = pg.DistLikelihood(lambda f, t, d: nd.Poisson(d["area"] * jnp.exp(f)))
DATA = {"area": AREA}


def _kernel():
    return pg.RBF(init_variance=1.0, init_lengthscale=1.0)


def _log_area(x):
    return jnp.interp(x[:, 0], X[:, 0], jnp.log(AREA))


def _sparse(mean_fn=None):
    return pg.SparseGPPrior(_kernel(), Z=Z, mean_fn=mean_fn)


def _guide():
    key = jr.key(2)
    tril = 0.3 * jnp.eye(Z.shape[0])
    return pg.FullRankGuide(mean=jr.normal(key, (Z.shape[0],)), scale_tril=tril)


def test_svgp_reads_the_exposure():
    args = (_guide(), PER_AREA, X, COUNTS)
    shifted = (_sparse(_log_area), _guide(), pg.PoissonLikelihood(), X, COUNTS)
    for objective in (pg.svgp_predictive_objective, pg.svgp_elbo):
        bound = objective(_sparse(), *args, integrator=RULE, data=DATA)
        assert jnp.allclose(bound, objective(*shifted, integrator=RULE))

    def model():
        pg.svgp_factor("elbo", _sparse(), *args, integrator=RULE, data=DATA)

    factor = handlers.trace(model).get_trace()["elbo"]["fn"].log_factor
    assert jnp.allclose(factor, bound)


def test_conjugate_vi_reads_the_exposure():
    step = pg.ConjugateVI(damping=0.5, integrator=RULE).step
    guide = offset = pg.NaturalGuide.init(Z.shape[0])
    for _ in range(3):
        guide = step(_sparse(), guide, PER_AREA, X, COUNTS, data=DATA)
        offset = step(_sparse(_log_area), offset, pg.PoissonLikelihood(), X, COUNTS)
    assert jnp.allclose(guide.nat1, offset.nat1)
    assert jnp.allclose(guide.nat2, offset.nat2)


@pytest.mark.parametrize(
    "strategy",
    [
        pg.LaplaceInference(),
        pg.GaussNewtonInference(),
        pg.PosteriorLinearization(),
        pg.ExpectationPropagation(),
        pg.QuasiNewtonInference(),
    ],
    ids=lambda s: type(s).__name__,
)
def test_every_strategy_reads_the_exposure(strategy):
    prior = pg.GPPrior(_kernel(), X)
    fit = prior.condition_nongauss(PER_AREA, COUNTS, strategy=strategy, data=DATA)
    offset = pg.GPPrior(_kernel(), X, mean_fn=_log_area).condition_nongauss(
        pg.PoissonLikelihood(), COUNTS, strategy=strategy
    )
    assert jnp.allclose(fit.q_mean + jnp.log(AREA), offset.q_mean, atol=1e-5)
    assert jnp.allclose(fit.log_marginal_approx, offset.log_marginal_approx, atol=1e-5)


def test_float64_data_keep_a_float32_fit():
    x, y = X.astype(jnp.float32), COUNTS.astype(jnp.float32)
    assert AREA.dtype == jnp.float64
    kernel = pg.RBF(init_variance=jnp.float32(1.0), init_lengthscale=jnp.float32(1.0))
    fit = pg.ExpectationPropagation().fit(pg.GPPrior(kernel, x), PER_AREA, y, data=DATA)
    assert fit.q_mean.dtype == jnp.float32
    assert fit.log_marginal_approx.dtype == jnp.float32


def test_laplace_factor_reads_the_exposure():
    prior = pg.GPPrior(_kernel(), X)

    def model():
        pg.gp_laplace_factor("y", prior, PER_AREA, COUNTS, data=DATA)

    factor = handlers.trace(model).get_trace()["y"]["fn"].log_factor
    fit = pg.LaplaceInference().fit(prior, PER_AREA, COUNTS, data=DATA)
    assert jnp.allclose(factor, fit.log_marginal_approx)


def test_data_of_the_wrong_shape_raises():
    short = {"area": AREA[:-1]}
    with pytest.raises(ValueError, match=r"data\['area'\] needs one row per reading"):
        pg.svgp_elbo(
            _sparse(), _guide(), PER_AREA, X, COUNTS, integrator=RULE, data=short
        )
    prior = pg.GPPrior(_kernel(), X)
    with pytest.raises(ValueError, match="one row per reading"):
        pg.LaplaceInference().fit(prior, PER_AREA, COUNTS, data={"area": 1.0})
    with pytest.raises(ValueError, match="taken by the inputs"):
        pg.LaplaceInference().fit(prior, PER_AREA, COUNTS, data={"X": AREA})


class _TwoInstruments(nd.Distribution):
    support = nd.constraints.real

    def __init__(self, f, yes_no):
        self.f, self.yes_no = f, yes_no
        super().__init__(jnp.broadcast_shapes(jnp.shape(f), jnp.shape(yes_no)))

    def log_prob(self, value):
        measured = nd.Normal(self.f, 0.1).log_prob(value)
        seen = jsp.special.log_ndtr((2.0 * value - 1.0) * self.f)
        return jnp.where(self.yes_no, seen, measured)


@pytest.mark.parametrize(
    "strategy", [pg.LaplaceInference(max_iter=50), pg.ExpectationPropagation()]
)
def test_two_instruments_fit_together(strategy):
    truth = jnp.sin(X[:, 0])
    yes_no = jnp.arange(N) % 2 == 1
    y = jnp.where(yes_no, (truth > 0).astype(float), truth)
    likelihood = pg.DistLikelihood(lambda f, t, d: _TwoInstruments(f, d["yes_no"]))
    prior = pg.GPPrior(_kernel(), X)
    fit = prior.condition_nongauss(
        likelihood, y, strategy=strategy, data={"yes_no": yes_no}
    )
    assert bool(fit.converged)
    # The measuring instrument pins the field to its noise, 0.1
    assert jnp.abs(fit.q_mean - truth)[~yes_no].max() < 0.1
    # and a yes or no still counts: without it the evidence would be larger
    measured = prior.condition_nongauss(
        pg.DistLikelihood(
            lambda f, t, d: nd.Normal(f, jnp.where(d["yes_no"], 1e4, 0.1))
        ),
        y,
        strategy=strategy,
        data={"yes_no": yes_no},
    )
    assert jnp.abs(fit.q_mean - measured.q_mean).max() > 1e-4


def test_probit_is_right_in_the_tails():
    likelihood = pg.BernoulliLikelihood(link="probit")
    f, y = jnp.array([40.0]), jnp.zeros(1)
    assert jnp.allclose(likelihood.log_prob(f, y), jsp.special.log_ndtr(-40.0))
    assert jnp.allclose(
        likelihood.site_log_prob(y, f, {}, {}), jsp.special.log_ndtr(-40.0)
    )
    slope = jax.grad(lambda f: likelihood.log_prob(f, y))
    bend = jax.grad(lambda f: slope(f).sum())
    # d/df log Phi(-f) goes to -f, and its slope to -1, for a large f
    assert jnp.allclose(slope(f), -40.0, atol=0.1)
    assert jnp.allclose(bend(f), -1.0, atol=0.01)


def test_an_unknown_link_raises():
    with pytest.raises(ValueError, match="'logit' or 'probit'"):
        pg.BernoulliLikelihood(link="cloglog")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "strategy", [pg.PosteriorLinearization(), pg.ExpectationPropagation()]
)
def test_probit_sites_stay_finite_under_a_wide_prior(strategy):
    x = jnp.linspace(0.0, 6.0, 30)[:, None]
    y = (jnp.sin(2.0 * x[:, 0]) > 0).astype(float)
    prior = pg.GPPrior(pg.RBF(init_variance=16.0, init_lengthscale=1.0), x)
    fit = prior.condition_nongauss(
        pg.BernoulliLikelihood(link="probit"), y, strategy=strategy
    )
    assert jnp.isfinite(fit.q_mean).all()
    assert jnp.isfinite(fit.log_marginal_approx)
    assert ((fit.q_mean > 0) == (y > 0)).mean() > 0.9


def test_the_bound_is_the_expected_log_likelihood_minus_the_kl():
    prior, guide = _sparse(), _guide()
    args = (prior, guide, PER_AREA, X, COUNTS)
    options = {"integrator": RULE, "data": DATA, "num_data": 3 * N}
    ell = pg.svgp_expected_log_likelihood(*args, **options)
    kl = guide.kl_divergence(prior.inducing_operator())
    assert jnp.allclose(ell - kl, pg.svgp_elbo(*args, **options))


def test_expected_log_likelihood_of_fixed_whitened_values():
    m = Z.shape[0]

    def ell(v, log_scale):
        kernel = pg.RBF(init_variance=1.0, init_lengthscale=jnp.exp(log_scale))
        prior = pg.SparseGPPrior(kernel, Z=Z)
        guide = pg.WhitenedGuide(mean=v, scale_tril=jnp.zeros((m, m)))
        return pg.svgp_expected_log_likelihood(
            prior, guide, pg.PoissonLikelihood(), X, COUNTS, integrator=RULE
        )

    value, grads = eqx.filter_value_and_grad(lambda p: ell(*p))(
        (jnp.full(m, 0.1), jnp.array(0.0))
    )
    assert jnp.isfinite(value)
    assert all(jnp.isfinite(g).all() for g in grads)
