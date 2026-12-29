"""Inducing states: exact where they must be, a bound elsewhere.

The references are the exact `MarkovGPPrior` and dense matrices (`jnp.linalg`).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist
import pytest
from gaussx_infer import GaussHermiteIntegrator
from numpyro import handlers
from pyrox.likelihoods import GaussianLikelihood, Likelihood
from pyrox_ssm import (
    RBFSDE,
    CosineSDE,
    InducingStatesPrior,
    MarkovGPPrior,
    MaternSDE,
    PeriodicSDE,
    ProductSDE,
    SumSDE,
    inducing_states_factor,
)
from ssm_reference import PoissonLikelihood, matern_kernel


NOISE = 0.1
_RULE = GaussHermiteIntegrator(order=20)
KERNELS = {
    "matern12": MaternSDE(1.3, 0.8, order=0),
    "matern32": MaternSDE(1.3, 0.8, order=1),
    "matern52": MaternSDE(1.3, 0.8, order=2),
    "rbf": RBFSDE(jnp.asarray(1.3), jnp.asarray(0.8), order=4),
    "sum": SumSDE((MaternSDE(1.0, 2.0, order=1), MaternSDE(0.3, 0.4, order=0))),
    "quasi": ProductSDE(
        MaternSDE(1.0, 2.0, order=1), PeriodicSDE(1.0, 1.0, 1.0, n_harmonics=2)
    ),
}


_predict = eqx.filter_jit(lambda cond, t_star: cond.predict(t_star))

# one kernel in the unit tier; the others only cost compile time there
NAMES = [
    name if name == "matern32" else pytest.param(name, marks=pytest.mark.slow)
    for name in KERNELS
]


def _record(n: int = 40):
    times = jnp.sort(jr.uniform(jr.key(0), (n,), maxval=5.0))
    return times, jnp.sin(1.5 * times) + 0.3 * jr.normal(jr.key(1), (n,))


@eqx.filter_jit
def _condition(prior, lik, times, y, mask=None):
    return prior.condition(lik, times, y, mask=mask)


@pytest.mark.parametrize("name", NAMES)
def test_projection_is_the_conditional_on_two_states(name) -> None:
    """w cov(u) wᵀ + lost is the prior variance, and w cov(u, f) the covariance."""
    kernel = KERNELS[name]
    prior = InducingStatesPrior(kernel, jnp.array([0.0, 0.7, 1.9, 3.0]))
    # before, on, between and after the inducing times
    times = jnp.array([-0.4, 0.0, 0.3, 0.7, 1.2, 1.9, 2.99, 3.0, 4.1])
    index, w, lost = prior.project(times)
    params = kernel.sde_params()
    dt = jnp.diff(prior.Z)[index]
    A = jax.vmap(lambda t: kernel.discretise(t)[0])(dt)
    P = jnp.broadcast_to(params.P_inf, A.shape)
    ahead = A @ P
    pair = jnp.block([[P, ahead.mT], [ahead, P]])
    explained = jnp.einsum("ni,nij,nj->n", w, pair, w)
    variance = (params.H @ params.P_inf @ params.H.T)[0, 0]
    assert jnp.allclose(explained + lost, variance, atol=1e-9)
    # a time on an inducing time is known exactly
    assert jnp.allclose(lost[jnp.array([1, 3, 5, 7])], 0.0, atol=1e-10)
    # no time loses more than the prior holds, and those between lose something
    assert jnp.all(lost[jnp.array([0, 2, 4, 6, 8])] > 0.0)


@pytest.mark.parametrize("name", NAMES)
def test_a_state_at_every_reading_is_the_exact_markov_gp(name) -> None:
    # Regular steps of 0.16 lengthscales: a precision needs the inverse of each
    # step's noise, which for the smooth kernels falls like Δ⁵ and faster.
    times = jnp.linspace(0.0, 5.0, 40)
    y = jnp.sin(1.5 * times) + 0.3 * jr.normal(jr.key(1), (40,))
    kernel = KERNELS[name]
    cond = _condition(
        InducingStatesPrior(kernel, times), GaussianLikelihood(NOISE), times, y
    )
    t_star = jnp.linspace(-0.5, 5.5, 23)

    @jax.jit
    def exact(y):
        cond = MarkovGPPrior(kernel, times).condition(y, jnp.asarray(NOISE))
        return cond.log_marginal, *cond.predict(t_star)

    log_marginal, *moments = exact(y)
    assert jnp.allclose(cond.bound, log_marginal, atol=1e-5)
    for got, want in zip(_predict(cond, t_star), moments, strict=True):
        assert jnp.allclose(got, want, atol=1e-6)


@pytest.mark.slow
def test_the_bound_is_titsias_collapsed_bound_on_the_states() -> None:
    """Against log 𝒩(y; 0, Q + σ²I) − ½ Σ lost / σ² with a dense Q."""
    times, y = _record()
    kernel = KERNELS["matern32"]
    prior = InducingStatesPrior(kernel, jnp.linspace(0.0, 5.0, 6))
    index, w, lost = prior.project(times)
    A = jax.vmap(lambda t: kernel.discretise(t)[0])(jnp.diff(prior.Z))
    P, M, d = kernel.sde_params().P_inf, 6, 2
    K = jnp.zeros((M * d, M * d))
    for i in range(M):
        block = P
        for j in range(i, M):
            K = K.at[j * d : (j + 1) * d, i * d : (i + 1) * d].set(block)
            K = K.at[i * d : (i + 1) * d, j * d : (j + 1) * d].set(block.T)
            block = A[j] @ block if j < M - 1 else block
    W = jnp.zeros((times.size, M * d))
    for n, m in enumerate(index):
        W = W.at[n, m * d : (m + 2) * d].set(w[n])
    S = W @ K @ W.T + NOISE * jnp.eye(times.size)
    _, log_det = jnp.linalg.slogdet(2.0 * jnp.pi * S)
    want = -0.5 * (y @ jnp.linalg.solve(S, y) + log_det) - 0.5 * lost.sum() / NOISE
    got = _condition(prior, GaussianLikelihood(NOISE), times, y)
    assert jnp.allclose(got.bound, want, atol=1e-8)
    exact = MarkovGPPrior(kernel, times).log_marginal(y, jnp.asarray(NOISE))
    assert got.bound < exact


@pytest.mark.slow
def test_states_tighten_the_bound_as_they_are_added() -> None:
    times, y = _record()
    bounds = [
        _condition(
            InducingStatesPrior(KERNELS["matern32"], jnp.linspace(0.0, 5.0, m)),
            GaussianLikelihood(NOISE),
            times,
            y,
        ).bound
        for m in (3, 5, 9, 17)  # each grid contains the one before
    ]
    assert jnp.all(jnp.diff(jnp.asarray(bounds)) > 0.0)


@pytest.mark.slow
def test_mask_equals_dropping_the_readings() -> None:
    times, y = _record()
    keep = jr.bernoulli(jr.key(2), 0.6, times.shape)
    prior = InducingStatesPrior(KERNELS["matern32"], jnp.linspace(0.0, 5.0, 8))
    for lik, data in (
        (GaussianLikelihood(NOISE), y),
        (PoissonLikelihood(), jnp.round(jnp.exp(y))),
    ):
        masked = _condition(prior, lik, times, jnp.where(keep, data, jnp.nan), keep)
        dropped = _condition(prior, lik, times[keep], data[keep])
        assert jnp.allclose(masked.bound, dropped.bound, atol=1e-8)
        assert jnp.allclose(masked.state_means, dropped.state_means, atol=1e-8)


@pytest.mark.slow
def test_order_of_readings_does_not_matter_and_the_mean_is_added_back() -> None:
    times, y = _record()
    kernel, Z = KERNELS["matern32"], jnp.linspace(0.0, 5.0, 8)
    lik, shuffled = GaussianLikelihood(NOISE), jr.permutation(jr.key(3), times.size)
    plain = _condition(InducingStatesPrior(kernel, Z), lik, times, y)
    raised = InducingStatesPrior(kernel, Z, mean_fn=lambda t: 3.0 + 0.0 * t)
    moved = _condition(raised, lik, times[shuffled], y[shuffled] + 3.0)
    assert jnp.allclose(plain.bound, moved.bound, atol=1e-9)
    t_star = jnp.linspace(0.0, 6.0, 7)
    assert jnp.allclose(
        plain.predict(t_star)[0] + 3.0, moved.predict(t_star)[0], atol=1e-9
    )


def test_a_state_at_every_reading_is_the_full_variational_fit() -> None:
    """At the optimum q(f) = N(m, (K⁻¹ + diag Λ)⁻¹) with the sites of its marginals.

    For counts E_q[exp f] = exp(m + v/2) =: r, so Λ = r and the shift is
    y − r + r m. The dense Gaussian built from them must give the same marginals
    and the same bound, so nothing is lost to the states.
    """
    times = jnp.array([0.0, 0.3, 0.7, 1.6, 2.0, 2.9])
    y = jnp.array([1.0, 2.0, 0.0, 3.0, 1.0, 0.0])
    kernel = KERNELS["matern32"]
    cond = eqx.filter_jit(InducingStatesPrior(kernel, times).condition)(
        PoissonLikelihood(), times, y, max_iter=200, tol=1e-12
    )
    m, v = _predict(cond, times)
    rate = jnp.exp(m + 0.5 * v)
    K = matern_kernel(times[:, None], times[:, None], 1.3, 0.8, nu=1.5)
    cov = jnp.linalg.inv(jnp.linalg.inv(K) + jnp.diag(rate))
    mean = cov @ (y - rate + rate * m)
    assert jnp.allclose(mean, m, atol=1e-7)
    assert jnp.allclose(jnp.diag(cov), v, atol=1e-7)
    ell = jnp.sum(y * m - rate - jax.scipy.special.gammaln(y + 1.0))
    q, p = (dist.MultivariateNormal(a, b) for a, b in ((mean, cov), (0.0 * m, K)))
    assert jnp.allclose(cond.bound, ell - dist.kl_divergence(q, p), atol=1e-7)


@pytest.mark.slow
def test_poisson_fit_is_the_optimum_of_its_bound() -> None:
    """No other sites give a larger bound, and the marginals satisfy the CVI map."""
    times, y = _record()
    counts = jr.poisson(jr.key(4), jnp.exp(1.0 + y)).astype(float)
    prior = InducingStatesPrior(KERNELS["matern32"], jnp.linspace(0.0, 5.0, 8))
    lik = PoissonLikelihood()
    cond = _condition(prior, lik, times, counts)
    assert cond.converged
    # Poisson, log link: E_q[log p] has gradient y − e^{μ+v/2} and curvature
    # −e^{μ+v/2}, so the best sites are known from the marginals alone.
    mean, var = cond.predict(times)
    rate = jnp.exp(mean + 0.5 * var)
    sites = prior._pair_sites(prior.project(times), counts - rate + rate * mean, rate)
    again = prior._marginals(prior._precision()[0], sites)
    assert jnp.allclose(again.means, cond.state_means, atol=1e-6)
    for scale in (0.9, 1.1):
        other = prior._conditioned(
            jax.tree.map(lambda s, scale=scale: scale * s, sites),
            lik,
            times,
            counts,
            jnp.ones(times.shape, dtype=bool),
            _RULE,
            cond.n_iter,
            cond.converged,
        )
        assert other.bound < cond.bound


@pytest.mark.slow
@pytest.mark.parametrize("which", ["gaussian", "poisson"])
def test_gradient_of_the_bound_matches_finite_differences(which) -> None:
    times, y = _record()
    # readings on both end states, where clip would halve the gradient
    times = times.at[0].set(0.0).at[-1].set(5.0)
    lik = GaussianLikelihood(NOISE)
    if which == "poisson":
        y, lik = jnp.round(jnp.exp(1.0 + y)), PoissonLikelihood()

    @jax.jit
    def bound(theta):
        kernel = MaternSDE(jnp.exp(theta[0]), jnp.exp(theta[1]), order=1)
        ends = jnp.linspace(0.0, 1.0, 8)  # moves the last state only
        prior = InducingStatesPrior(kernel, jnp.linspace(0.0, 5.0, 8) + theta[2] * ends)
        return prior.condition(lik, times, y, tol=1e-10).bound

    theta = jnp.array([0.2, -0.1, 0.0])
    step = 1e-5
    want = jnp.array(
        [
            (bound(theta + step * e) - bound(theta - step * e)) / (2 * step)
            for e in jnp.eye(3)
        ]
    )
    # central differences of a bound known to about 1e-10 are good to 1e-5
    assert jnp.allclose(jax.grad(bound)(theta), want, atol=1e-4)


def test_factor_adds_the_bound_of_a_poisson_record() -> None:
    times, y = _record(12)
    counts, lik = jnp.round(jnp.exp(y)), PoissonLikelihood()
    prior = InducingStatesPrior(KERNELS["matern32"], jnp.linspace(0.0, 5.0, 4))

    @jax.jit
    def factor(counts):
        with handlers.trace() as tr:
            inducing_states_factor("y", prior, lik, times, counts)
        return tr["y"]["fn"].log_factor

    cond = _condition(prior, lik, times, counts)
    assert cond.converged
    assert jnp.allclose(factor(counts), cond.bound)


def test_no_reading_gives_the_prior_back() -> None:
    kernel = MaternSDE(1.3, 0.8, order=1)
    # float32 times with a float64 kernel, and nothing but NaN
    prior = InducingStatesPrior(kernel, jnp.arange(3.0, dtype=jnp.float32))
    times, y = jnp.arange(4.0), jnp.full(4, jnp.nan)
    cond = _condition(prior, PoissonLikelihood(), times, y, jnp.zeros(4, dtype=bool))
    assert jnp.allclose(cond.bound, 0.0, atol=1e-10)
    assert jnp.allclose(cond.predict(times)[1], 1.3)


def test_invalid_arguments_raise() -> None:
    kernel = KERNELS["matern32"]
    with pytest.raises(ValueError, match="strictly increasing"):
        InducingStatesPrior(kernel, jnp.array([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="at least two"):
        InducingStatesPrior(kernel, jnp.array([0.0]))
    prior = InducingStatesPrior(kernel, jnp.arange(3.0))
    lik = GaussianLikelihood(NOISE)
    with pytest.raises(ValueError, match="match"):
        prior.condition(lik, jnp.arange(3.0), jnp.zeros(4))
    with pytest.raises(ValueError, match="damping"):
        prior.condition(lik, jnp.arange(3.0), jnp.zeros(3), damping=0.0)
    with pytest.raises(ValueError, match="no noise"):
        InducingStatesPrior(CosineSDE(1.0, 2.0), jnp.arange(3.0))


@pytest.mark.slow
def test_a_mixture_likelihood_with_outliers_still_converges() -> None:
    """A likelihood that is not log-concave: the outliers bend the other way."""

    class Mixture(Likelihood):
        def log_prob(self, f, y, X=None):
            good = dist.Normal(f, 0.3).log_prob(y) + jnp.log(0.95)
            return jnp.sum(jnp.logaddexp(good, jnp.log(0.05 / 20.0)))

    times = jnp.linspace(0.0, 5.0, 200)
    y = 2.0 + jnp.sin(1.5 * times) + 0.3 * jr.normal(jr.key(1), times.shape)
    spoiled = y.at[50:54].set(9.0)
    prior = InducingStatesPrior(KERNELS["matern32"], jnp.linspace(0.0, 5.0, 12))
    clean = _condition(prior, Mixture(), times, y)
    cond = _condition(prior, Mixture(), times, spoiled)
    assert cond.converged
    # four of 200 readings are ignored, so the curve hardly moves
    assert jnp.allclose(cond.predict(times)[0], clean.predict(times)[0], atol=0.15)
