"""One non-Gaussian loop over every prior: a grid, neighbours, time and a mask.

Each fit is compared with the dense one on the same counts. The priors have a
jitter of 1e-10, which a dense fit counts as covariance and the others as noise, so
the two agree to about that size.
"""

from __future__ import annotations

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro
import numpyro.distributions as dist
import pytest
from gaussx_linalg import CGSolver, DenseLogdet, vecchia_neighbors, vif_neighbors
from numpyro import handlers
from pyrox._core import PyroxModule, pyrox_method
from pyrox_gp import (
    RBF,
    ConditionedSitesGP,
    DistLikelihood,
    ExpectationPropagation,
    GaussNewtonInference,
    GPPrior,
    KroneckerGPPrior,
    LaplaceInference,
    PoissonLikelihood,
    PosteriorLinearization,
    QuasiNewtonInference,
    StudentTLikelihood,
    VecchiaGPPrior,
    VIFGPPrior,
)
from pyrox_ssm import (
    ExpectationPropagationMarkov,
    GaussNewtonMarkovInference,
    LaplaceMarkovInference,
    MarkovGPPrior,
    PosteriorLinearizationMarkov,
)


JITTER = 1e-10
TIMES = jnp.linspace(0.0, 3.0, 14)
RATE = 0.6 + 0.8 * jnp.sin(2.0 * TIMES)
COUNTS = jr.poisson(jr.key(0), jnp.exp(RATE)).astype(RATE.dtype)
MASK = jnp.ones(TIMES.shape, bool).at[jnp.array([3, 4, 9])].set(False)

STRATEGIES = {
    "laplace": (LaplaceInference, LaplaceMarkovInference),
    "gauss-newton": (GaussNewtonInference, GaussNewtonMarkovInference),
    "linearisation": (PosteriorLinearization, PosteriorLinearizationMarkov),
    "ep": (ExpectationPropagation, ExpectationPropagationMarkov),
}


def _matern(lengthscale=0.7) -> kl.Matern:
    return kl.Matern(variance=0.8, lengthscale=lengthscale, nu=1.5)


def _dense(lengthscale=0.7) -> GPPrior:
    return GPPrior(_matern(lengthscale), TIMES[:, None], jitter=JITTER)


def _markov(lengthscale=0.7) -> MarkovGPPrior:
    kernel = gaussx_infer.MaternSDE(variance=0.8, lengthscale=lengthscale, order=1)
    return MarkovGPPrior(kernel, TIMES)


def _vecchia(lengthscale=0.7) -> VecchiaGPPrior:
    X = TIMES[:, None]
    near = vecchia_neighbors(_matern(), X, num_neighbors=X.shape[0] - 1)
    return VecchiaGPPrior(_matern(lengthscale), X, near, jitter=JITTER)


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("name", STRATEGIES)
def test_dense_and_markov_fits_agree(name, masked):
    dense, markov = STRATEGIES[name]
    settings = {"max_iter": 200, "tol": 1e-9, "damping": 1.0}
    mask = MASK if masked else None
    counts = jnp.where(MASK, COUNTS, jnp.nan) if masked else COUNTS

    @jax.jit
    def fit_both(counts):
        a = dense(**settings).fit(_dense(), PoissonLikelihood(), counts, mask=mask)
        b = markov(**settings).fit(_markov(), PoissonLikelihood(), counts, mask=mask)
        return [(f.q_mean, f.q_var, f.log_marginal_approx, f.converged) for f in (a, b)]

    (mean_a, var_a, log_a, done_a), (mean_b, var_b, log_b, done_b) = fit_both(counts)
    assert done_a and done_b
    assert jnp.allclose(mean_a, mean_b, atol=1e-7)
    assert jnp.allclose(var_a, var_b, atol=1e-7)
    assert jnp.allclose(log_a, log_b, atol=1e-7)


@pytest.mark.parametrize("make", [_vecchia, _markov])
@pytest.mark.parametrize("strategy", [LaplaceInference, PosteriorLinearization])
def test_a_fast_prior_gives_the_dense_fit(make, strategy):
    strategy = strategy(max_iter=200, tol=1e-9, damping=1.0)
    new = jnp.array([0.33, 1.7, 3.4])

    @jax.jit
    def fit_both(counts):
        dense = strategy.fit(_dense(), PoissonLikelihood(), counts)
        fast = strategy.fit(make(), PoissonLikelihood(), counts)
        options = {"num_neighbors": TIMES.shape[0]} if make is _vecchia else {}
        at = new[:, None] if make is _vecchia else new
        return (
            (dense.log_marginal_approx, *dense.predict(new[:, None])),
            (fast.log_marginal_approx, *fast.predict(at, **options)),
            fast.converged,
        )

    dense, fast, converged = fit_both(COUNTS)
    assert converged
    for expected, got in zip(dense, fast, strict=True):
        assert jnp.allclose(got, expected, atol=1e-7)


GRID = (jnp.linspace(0.0, 1.0, 4)[:, None], jnp.linspace(0.0, 2.0, 5)[:, None])
SEEN = jnp.ones((4, 5), bool).at[1, 2].set(False).at[3, 0].set(False)


def _grid(lengthscale=0.7) -> KroneckerGPPrior:
    kernels = (_matern(lengthscale), kl.RBF(variance=1.0, lengthscale=0.9))
    return KroneckerGPPrior(kernels, GRID, SEEN, jitter=JITTER)


def _grid_counts():
    a, b = jnp.meshgrid(GRID[0][:, 0], GRID[1][:, 0], indexing="ij")
    rate = jnp.exp(0.5 + jnp.sin(2.0 * a) * jnp.cos(b))
    return a, b, jr.poisson(jr.key(1), rate).astype(rate.dtype)[SEEN]


@pytest.mark.slow
@pytest.mark.parametrize("max_step", [None, 1.0])
def test_laplace_on_a_grid_with_holes_matches_the_dense_fit(max_step):
    a, b, counts = _grid_counts()
    inputs = jnp.stack([a, b], -1)[SEEN]

    class OnColumns(eqx.Module):
        """The product of the two kernels, on points with two coordinates."""

        def __call__(self, X, Z):
            k_a, k_b = _grid().kernels
            return k_a(X[:, :1], Z[:, :1]) * k_b(X[:, 1:], Z[:, 1:])

        def diag(self, X):
            return jnp.full(X.shape[0], 0.8)

    strategy = LaplaceInference(max_iter=200, tol=1e-9, max_step=max_step)
    dense = strategy.fit(
        GPPrior(OnColumns(), inputs, jitter=JITTER), PoissonLikelihood(), counts
    )
    grid = strategy.fit(_grid(), PoissonLikelihood(), counts)
    assert grid.converged
    assert jnp.allclose(grid.q_mean, dense.q_mean, atol=1e-7)
    assert jnp.allclose(grid.posterior.mean_on_grid()[SEEN], dense.q_mean, atol=1e-7)
    assert jnp.allclose(grid.log_marginal_approx, dense.log_marginal_approx, atol=1e-7)


def _vif(lengthscale=0.7) -> VIFGPPrior:
    X = TIMES[:, None]
    near = vif_neighbors(_matern(), X, X[::4], num_neighbors=4, nugget=0.1)
    return VIFGPPrior(_matern(lengthscale), X, X[::4], near, jitter=JITTER)


@pytest.mark.parametrize(
    "make",
    [
        _dense,
        _vecchia,
        # these three take 5 s or more to compile
        pytest.param(_markov, marks=pytest.mark.slow),
        pytest.param(_vif, marks=pytest.mark.slow),
        pytest.param(_grid, marks=pytest.mark.slow),
    ],
)
def test_evidence_gradient_matches_finite_differences(make):
    counts = _grid_counts()[-1] if make is _grid else COUNTS
    strategy = LaplaceInference(max_iter=200, tol=1e-11)

    @jax.jit
    @jax.value_and_grad
    def evidence(lengthscale):
        fit = strategy.fit(make(lengthscale), PoissonLikelihood(), counts)
        return fit.log_marginal_approx

    step = 1e-4
    _, slope = evidence(0.7)
    numeric = (evidence(0.7 + step)[0] - evidence(0.7 - step)[0]) / (2 * step)
    # central differences: an error of order step² = 1e-8, with a margin
    assert jnp.allclose(slope, numeric, atol=1e-6)


def test_max_step_reaches_the_mode_of_the_dense_fit():
    y = jnp.sin(TIMES).at[5].set(6.0)
    likelihood = StudentTLikelihood(df=4.0, scale=0.3)
    capped = LaplaceInference(max_iter=300, tol=1e-10, max_step=0.5)
    damped = LaplaceInference(max_iter=300, tol=1e-10, damping=0.3)
    fit = jax.jit(lambda y: [s.fit(_dense(), likelihood, y) for s in (capped, damped)])
    a, b = fit(y)
    assert a.converged and b.converged
    assert jnp.allclose(a.q_mean, b.q_mean, atol=1e-7)
    assert jnp.allclose(a.log_marginal_approx, b.log_marginal_approx, atol=1e-7)


def test_a_mask_equals_leaving_the_readings_out():
    strategy = LaplaceInference(max_iter=100, tol=1e-10)
    likelihood = PoissonLikelihood()
    kept_prior = GPPrior(_matern(), TIMES[MASK][:, None], jitter=JITTER)
    new = jnp.array([[0.4], [2.2]])

    @jax.jit
    def fit_both(counts, kept_counts):
        masked = _dense().condition_nongauss(
            likelihood, counts, strategy=strategy, mask=MASK
        )
        kept = kept_prior.condition_nongauss(likelihood, kept_counts, strategy=strategy)
        assert isinstance(masked, ConditionedSitesGP)
        return (
            (*masked.predict(new), masked.log_marginal_approx),
            (*kept.predict(new), kept.log_marginal_approx),
            masked.site_nat2,
        )

    counts = jnp.where(MASK, COUNTS, jnp.nan)
    masked, kept, precision = fit_both(counts, COUNTS[MASK])
    for got, expected in zip(masked, kept, strict=True):
        assert jnp.allclose(got, expected, atol=1e-7)
    assert jnp.all(precision[~MASK] == 0.0)


@pytest.mark.slow
@pytest.mark.parametrize(
    "strategy", [LaplaceInference, PosteriorLinearization, ExpectationPropagation]
)
def test_fits_with_few_neighbours_settle(strategy):
    X = jnp.linspace(0.0, 10.0, 60)[:, None]
    counts = jr.poisson(jr.key(2), jnp.exp(1.5 * jnp.sin(1.7 * X[:, 0])))
    kernel = kl.Matern(variance=1.0, lengthscale=1.0, nu=1.5)
    near = vecchia_neighbors(kernel, X, num_neighbors=5)
    prior = VecchiaGPPrior(kernel, X, near, jitter=JITTER)
    strategy = strategy(max_iter=100)

    @jax.jit
    def fit_both(counts):
        few = strategy.fit(prior, PoissonLikelihood(), counts)
        dense = strategy.fit(GPPrior(kernel, X), PoissonLikelihood(), counts)
        return few.converged, few.q_mean, dense.q_mean, jnp.sqrt(dense.q_var)

    converged, few, dense, deviation = fit_both(counts.astype(X.dtype))
    assert converged
    # Counts are noisy, so five neighbours tell less than all sixty readings: the
    # largest gap is 0.44 to 0.58 posterior standard deviations here, 0.13 to 0.26
    # with ten neighbours.
    assert jnp.all(jnp.abs(few - dense) < 0.8 * deviation)


class _Offset(PyroxModule):
    """A mean function with a prior of its own."""

    pyrox_name: str = "mean"

    @pyrox_method
    def __call__(self, X):
        return jnp.full(X.shape[0], self.pyrox_sample("a", dist.Normal(0.3, 0.1)))


def test_a_mean_and_a_kernel_with_priors_register_once():
    kernel = RBF()
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 0.5))
    prior = GPPrior(kernel, TIMES[:, None], mean_fn=_Offset())

    def model():
        fit = LaplaceInference().fit(prior, PoissonLikelihood(), COUNTS, mask=MASK)
        numpyro.factor("evidence", fit.log_marginal_approx)

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    assert sorted(trace) == ["RBF.lengthscale", "RBF.variance", "evidence", "mean.a"]


def test_an_exposure_reaches_dense_and_markov_fits():
    exposure = jnp.linspace(1.0, 3.0, TIMES.shape[0])
    likelihood = DistLikelihood(
        lambda f, theta, data: dist.Poisson(data["litres"] * jnp.exp(f))
    )
    data = {"litres": exposure}
    settings = {"max_iter": 100, "tol": 1e-9}

    @jax.jit
    def fit_both(counts):
        a = LaplaceInference(**settings).fit(_dense(), likelihood, counts, data=data)
        b = _markov().condition_nongauss(
            likelihood, counts, strategy=LaplaceMarkovInference(**settings), data=data
        )
        return a.q_mean, b.q_mean

    dense, markov = fit_both(COUNTS)
    assert jnp.allclose(dense, markov, atol=1e-7)


def test_a_failed_solve_is_reported_with_a_step_limit():
    solver = CGSolver(rtol=1e-10, atol=1e-10, max_steps=3, throw=False)
    strategy = LaplaceInference(
        solver=solver, logdet=DenseLogdet(), max_iter=50, max_step=5.0
    )
    assert not strategy.fit(_dense(), PoissonLikelihood(), COUNTS).converged


def test_refuses_what_a_prior_cannot_do():
    likelihood = PoissonLikelihood()
    counts = _grid_counts()[-1]
    with pytest.raises(TypeError, match="marginal variances at every iteration"):
        ExpectationPropagation().fit(_grid(), likelihood, counts)
    with pytest.raises(ValueError, match="takes no mask"):
        LaplaceInference().fit(_vecchia(), likelihood, COUNTS, mask=MASK)
    with pytest.raises(ValueError, match="has no logdet to replace"):
        strategy = LaplaceInference(logdet=DenseLogdet())
        strategy.fit(_vecchia(), likelihood, COUNTS)
    with pytest.raises(TypeError, match="needs a GPPrior"):
        QuasiNewtonInference().fit(_vecchia(), likelihood, COUNTS)
    with pytest.raises(TypeError, match="condition and log_marginal"):
        LaplaceInference().fit(object(), likelihood, COUNTS)
    with pytest.raises(ValueError, match="max_step must be positive"):
        LaplaceInference(max_step=0.0)
