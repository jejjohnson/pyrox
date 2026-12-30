"""GP regression on values and partial derivatives (pyrox#306)."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro
import numpyro.distributions as dist
import optax
import pytest
from gaussx_linalg import CGSolver, DenseLogdet
from jax.scipy.stats import multivariate_normal
from numpyro import handlers
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta
from pyrox_gp import (
    RBF,
    DerivativeIndexed,
    GPPrior,
    Matern,
    White,
    derivative_mean,
    derivative_noise,
    gp_factor,
)


X1 = jnp.linspace(0.0, 1.0, 5)[:, None]
X2 = jr.uniform(jr.key(0), (4, 2))


def _f(x):
    return jnp.sin(5.0 * x)


def _df(x):
    return 5.0 * jnp.cos(5.0 * x)


def _values_and_slopes(X):
    return kl.derivative_inputs(X), jnp.concatenate([_f(X[:, 0]), _df(X[:, 0])])


# --- the kernel ---------------------------------------------------------


@pytest.mark.parametrize(
    "rows",
    [
        kl.derivative_inputs(X1),
        kl.derivative_inputs(X1, values=False),
        kl.derivative_inputs(X2),
        kl.derivative_inputs(X2, dims=[1]),
    ],
    ids=["1d", "1d_slopes", "2d", "2d_one_partial"],
)
def test_gram_and_diag_match_kernellib(rows):
    kernel = DerivativeIndexed(RBF(init_lengthscale=0.5, init_variance=1.3))
    want = kl.DerivativeIndexed(kl.RBF(variance=1.3, lengthscale=0.5))(rows, rows)
    assert jnp.allclose(kernel(rows, rows), want, atol=1e-12)
    assert jnp.allclose(kernel.diag(rows), jnp.diag(want), atol=1e-12)


@pytest.mark.parametrize(
    ("kernel", "slope_variance"),
    [
        (
            RBF(init_variance=1.3, init_lengthscale=0.5, input_dim=2),
            jnp.array([1.3 / 0.25, 1.3 / 0.25]),
        ),
        (
            Matern(nu=2.5, init_variance=1.3, init_lengthscale=0.5),
            jnp.full(2, 5.0 / 3.0 * 1.3 / 0.25),
        ),
        (
            Matern(nu=1.5, init_variance=1.3, init_lengthscale=0.5),
            jnp.full(2, 3.0 * 1.3 / 0.25),
        ),
    ],
    ids=["rbf_ard", "matern52", "matern32"],
)
def test_closed_form_scales(kernel, slope_variance):
    rows = kl.derivative_inputs(X2[:1])  # value, d/dx_0, d/dx_1 at one point
    K = DerivativeIndexed(kernel)(rows, rows)
    want = jnp.diag(jnp.concatenate([jnp.array([1.3]), slope_variance]))
    assert jnp.allclose(K, want, atol=1e-12)


@pytest.mark.parametrize(
    "kernel",
    [Matern(nu=0.5), White(), RBF() + White(), RBF() + kl.Matern(nu=0.5)],
    ids=["matern12", "white", "sum_with_white", "sum_with_kernellib"],
)
def test_rough_kernels_raise_at_construction(kernel):
    with pytest.raises(ValueError, match="differentiable"):
        DerivativeIndexed(kernel)


def test_construction_reads_no_parameter():
    base = RBF(pyrox_name="RBF_deriv_init")
    base.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        DerivativeIndexed(base + Matern(nu=2.5))
    assert not trace


# --- noise and mean -----------------------------------------------------


def test_derivative_noise_follows_the_row_kind():
    rows = kl.derivative_inputs(X2)
    scalar = derivative_noise(rows, 0.1, 0.2)
    assert jnp.array_equal(scalar, jnp.repeat(jnp.array([0.1, 0.2, 0.2]), 4))
    per_dim = derivative_noise(rows, 0.1, jnp.array([0.2, 0.3]))
    assert jnp.array_equal(per_dim, jnp.repeat(jnp.array([0.1, 0.2, 0.3]), 4))


def test_derivative_mean_is_the_gradient_on_slope_rows():
    mean_fn = derivative_mean(lambda X: 15.0 + 2.0 * X[:, 0] * X[:, 1])
    got = mean_fn(kl.derivative_inputs(X2))
    want = [15.0 + 2.0 * X2[:, 0] * X2[:, 1], 2.0 * X2[:, 1], 2.0 * X2[:, 0]]
    assert jnp.allclose(got, jnp.concatenate(want), atol=1e-12)


# --- regression ---------------------------------------------------------


def test_value_rows_alone_are_the_plain_gp():
    base = RBF(init_lengthscale=0.3)
    y, noise_var = _f(X1[:, 0]), jnp.asarray(0.05)
    rows, star = (kl.derivative_inputs(X, dims=()) for X in (X1, X1 + 0.1))
    augmented = GPPrior(DerivativeIndexed(base), rows)
    plain = GPPrior(base, X1)
    for got, want in zip(
        augmented.condition(y, noise_var).predict(star),
        plain.condition(y, noise_var).predict(X1 + 0.1),
        strict=True,
    ):
        assert jnp.allclose(got, want, atol=1e-10)
    assert jnp.allclose(
        augmented.log_marginal(y, noise_var),
        plain.log_marginal(y, noise_var),
        atol=1e-10,
    )


def test_factor_with_noise_per_row_matches_a_dense_density():
    rows, y = _values_and_slopes(X1)
    kernel = DerivativeIndexed(RBF(init_lengthscale=0.3))
    noise_var = derivative_noise(rows, 0.01, 0.2)
    mean_fn = derivative_mean(lambda X: 0.5 + X[:, 0])
    prior = GPPrior(kernel, rows, mean_fn=mean_fn, jitter=1e-6)
    with handlers.trace() as trace:
        gp_factor("y", prior, y, noise_var)
    K = kernel(rows, rows) + jnp.diag(noise_var + prior.jitter)
    want = multivariate_normal.logpdf(y, mean_fn(rows), K)
    assert jnp.allclose(trace["y"]["fn"].log_factor, want, atol=1e-9)


def test_noise_free_slopes_are_interpolated():
    rows, y = _values_and_slopes(X1)
    prior = GPPrior(DerivativeIndexed(RBF(init_lengthscale=0.4)), rows, jitter=1e-10)
    mean, _ = prior.condition(y, jnp.asarray(1e-10)).predict(rows)
    assert jnp.allclose(mean, y, atol=1e-5)


def test_slopes_reduce_the_variance_everywhere():
    base = RBF(init_lengthscale=0.2)
    rows, y = _values_and_slopes(X1)
    star = jnp.linspace(-0.3, 1.3, 40)[:, None]
    noise_var = derivative_noise(rows, 0.01, 0.1)
    both = GPPrior(DerivativeIndexed(base), rows).condition(y, noise_var)
    values = GPPrior(base, X1).condition(y[:5], jnp.asarray(0.01))
    with_slopes = both.predict_var(kl.derivative_inputs(star, dims=()))
    assert jnp.all(with_slopes <= values.predict_var(star) + 1e-12)
    assert jnp.min(with_slopes / values.predict_var(star)) < 0.9


def _gradient_posterior_data():
    rows = kl.derivative_inputs(X2)
    y = jr.normal(jr.key(1), (rows.shape[0],))
    mean_fn = derivative_mean(lambda X: X[:, 0] ** 2)
    prior = GPPrior(DerivativeIndexed(RBF(init_lengthscale=0.5)), rows, mean_fn=mean_fn)
    cond = prior.condition(y, derivative_noise(rows, 0.01, 0.1))
    return cond, jr.uniform(jr.key(2), (3, 2))


def test_predict_gradient_takes_locations_on_a_derivative_posterior():
    """`predict_gradient` equals `predict` on slope rows, in its own layout."""
    cond, star = _gradient_posterior_data()
    mean = cond.predict_mean(kl.derivative_inputs(star, values=False))
    got = cond.predict_gradient(star, cov="none")
    assert jnp.allclose(got.mean, mean.reshape(2, 3).T, atol=1e-10)


@pytest.mark.slow
def test_gradient_covariance_on_a_derivative_posterior():
    cond, star = _gradient_posterior_data()
    var = cond.predict_var(kl.derivative_inputs(star, values=False))
    marginal = cond.predict_gradient(star).cov
    marginal_var = jnp.diagonal(marginal, axis1=1, axis2=2)
    assert jnp.allclose(marginal_var, var.reshape(2, 3).T, atol=1e-10)
    full = cond.predict_gradient(star, cov="full").cov
    blocks = jnp.stack([full[m, :, m, :] for m in range(3)])
    assert jnp.allclose(blocks, marginal, atol=1e-10)


def test_other_gradient_entries_reject_a_derivative_posterior():
    cond, star = _gradient_posterior_data()
    for entry in (cond.predict_var_gradient, cond.predict_mean_hessian):
        with pytest.raises(NotImplementedError, match="predict_gradient"):
            entry(star)


def test_plain_locations_are_not_rows():
    """In 2-D the last coordinate would be read as the kind of the row."""
    cond, star = _gradient_posterior_data()
    with pytest.raises(ValueError, match="derivative_inputs"):
        cond.predict(star)


def test_gradient_entries_reject_algebra_outside_the_wrapper():
    """A scaled wrapper still holds rows, so locations would be misread."""
    rows = kl.derivative_inputs(X2)
    kernel = 0.5 * DerivativeIndexed(RBF())
    cond = GPPrior(kernel, rows).condition(jnp.zeros(rows.shape[0]), jnp.asarray(0.1))
    star = X2[:2]
    with pytest.raises(NotImplementedError, match="outermost"):
        cond.predict_gradient(star)
    with pytest.raises(NotImplementedError, match="DerivativeIndexed"):
        cond.predict_var_gradient(star)


def test_a_noise_variance_per_row_says_nothing_about_a_new_one():
    rows, y = _values_and_slopes(X1)
    posterior = GPPrior(DerivativeIndexed(RBF()), rows).condition(
        y, derivative_noise(rows, 0.01, 0.1)
    )
    with pytest.raises(ValueError, match="scalar noise_var"):
        posterior.predict(rows, include_noise=True)


@pytest.mark.parametrize("per_row", [False, True])
def test_matrix_free_matches_dense(per_row):
    rows, y = _values_and_slopes(X1)
    kernel = DerivativeIndexed(RBF(init_lengthscale=0.4))
    noise_var = derivative_noise(rows, 0.05, 0.1) if per_row else jnp.asarray(0.1)
    matrix_free = GPPrior(
        kernel,
        rows,
        solver=CGSolver(rtol=1e-10, atol=1e-10),
        logdet=DenseLogdet(),
        matrix_free=True,
    )
    assert jnp.allclose(
        matrix_free.log_marginal(y, noise_var),
        GPPrior(kernel, rows).log_marginal(y, noise_var),
        atol=1e-6,
    )


# --- priors on the inner kernel -----------------------------------------


def test_the_inner_prior_is_drawn_once():
    base = RBF(pyrox_name="RBF_deriv")
    base.set_prior("lengthscale", dist.LogNormal(-1.0, 0.5))
    rows, y = _values_and_slopes(X1)
    kernel = DerivativeIndexed(base)
    noise_var = derivative_noise(rows, 0.01, 0.1)
    prior = GPPrior(kernel, rows)

    # Gram + diag: one site under trace, one draw under seed.
    with handlers.seed(rng_seed=0):
        cond = prior.condition(y, noise_var)
    # condition keeps the drawn kernel; with the priors back, predict draws again
    cond = dataclasses.replace(cond, prior=prior)
    with handlers.trace() as trace, handlers.seed(rng_seed=1):
        _, var = cond.predict(rows)
    sites = [name for name in trace if trace[name]["type"] == "sample"]
    assert sites == ["RBF_deriv.lengthscale"]

    ell = trace["RBF_deriv.lengthscale"]["value"]
    k = kl.DerivativeIndexed(kl.RBF(lengthscale=ell))
    K_cross, K_hat = k(rows, rows), cond.operator.as_matrix()
    want = k.diag(rows) - jnp.sum(K_cross * jnp.linalg.solve(K_hat, K_cross.T).T, -1)
    assert jnp.allclose(var, want, atol=1e-10)


def test_gradients_reach_the_hyperparameters():
    rows, y = _values_and_slopes(X1)

    def loss(ell):
        kernel = DerivativeIndexed(kl.RBF(lengthscale=ell))
        noise_var = derivative_noise(rows, 0.01, 0.1)
        return GPPrior(kernel, rows).log_marginal(y, noise_var)

    # central difference, h² truncation error
    fd = (loss(0.4 + 1e-5) - loss(0.4 - 1e-5)) / 2e-5
    assert jnp.allclose(jax.grad(loss)(0.4), fd, rtol=1e-5)


@pytest.mark.slow
def test_svi_recovers_the_lengthscale():
    """15 values and slopes from an RBF GP with lengthscale 0.3."""
    X = jnp.linspace(0.0, 1.5, 15)[:, None]
    rows = kl.derivative_inputs(X)
    truth = kl.DerivativeIndexed(kl.RBF(lengthscale=0.3))
    K = truth(rows, rows) + 1e-6 * jnp.eye(30)
    y = jnp.linalg.cholesky(K) @ jr.normal(jr.key(4), (30,))

    def fitted_lengthscale(rows, y):
        def model():
            ell = numpyro.sample("ell", dist.LogNormal(-0.5, 1.0))
            kernel = DerivativeIndexed(kl.RBF(lengthscale=ell))
            gp_factor("y", GPPrior(kernel, rows), y, derivative_noise(rows, 1e-3, 1e-3))

        guide = AutoDelta(model)
        svi = SVI(model, guide, optax.adam(1e-2), Trace_ELBO())
        params = svi.run(jr.key(0), 300, progress_bar=False).params
        return guide.median(params)["ell"]

    error = abs(fitted_lengthscale(rows, y) - 0.3)
    values_only = abs(fitted_lengthscale(rows[:15], y[:15]) - 0.3)
    assert error < 0.25 * 0.3
    assert error <= values_only + 0.05
