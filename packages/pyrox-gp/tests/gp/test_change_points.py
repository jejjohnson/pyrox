"""The change-point kernel: its kernellib twin, its priors and a planted change."""

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpy as np
import numpyro.distributions as dist
import pyrox_gp as pg
import pytest
from jax.flatten_util import ravel_pytree
from numpyro import handlers
from pyrox._core import call_context
from scipy.optimize import minimize


X = jnp.linspace(0.0, 200.0, 40)[:, None]
Y = jnp.sin(X[:, 0] / 20.0)


def _layers():
    return (
        pg.Matern(pyrox_name="mixed", init_lengthscale=8.0),
        pg.RBF(pyrox_name="deep", init_lengthscale=60.0, init_variance=2.0),
    )


def _kernel(**kwargs):
    return pg.ChangePoints(_layers(), init_locations=(70.0,), init_width=5.0, **kwargs)


def test_it_is_the_kernellib_kernel():
    want = kl.ChangePoints(
        (kl.Matern(8.0, 1.0, nu=2.5), kl.RBF(60.0, 2.0)), jnp.array([70.0]), 5.0
    )
    kernel = _kernel()
    for got in (kernel, kernel.frozen()):
        assert jnp.allclose(got(X, X[:7]), want(X, X[:7]), atol=1e-12)
        assert jnp.allclose(got.diag(X), jnp.diag(want(X, X)), atol=1e-12)
    # the same without a place per gap
    with pytest.raises(ValueError, match="needs locations"):
        pg.ChangePoints(_layers(), init_locations=(1.0, 2.0))(X, X)


def _with_priors():
    kernel = _kernel()
    kernel.set_prior("locations", dist.Uniform(10.0, 190.0).expand([1]).to_event(1))
    for layer in kernel.kernels:
        layer.set_prior("lengthscale", dist.LogNormal(3.0, 0.5))
    return kernel


@pytest.mark.parametrize("matrix_free", [False, True])
def test_every_prior_is_drawn_once(matrix_free):
    def model():
        prior = pg.GPPrior(_with_priors(), X, matrix_free=matrix_free)
        fitted = prior.condition(Y, jnp.asarray(0.1))
        fitted.predict(X[:5])
        return fitted

    with handlers.seed(rng_seed=0), handlers.trace() as trace:
        fitted = model()
    sampled = [name for name, site in trace.items() if site["type"] == "sample"]
    assert sorted(sampled) == [
        "ChangePoints.locations",
        "deep.lengthscale",
        "mixed.lengthscale",
    ]
    kept = fitted.prior.kernel
    drawn = trace["ChangePoints.locations"]["value"]
    assert jnp.allclose(kept.locations, drawn)
    assert jnp.allclose(kept.kernels[1].lengthscale, trace["deep.lengthscale"]["value"])


def test_gram_and_diagonal_come_from_one_draw():
    # no trace here: a second draw would not raise, it would only be another number
    with handlers.seed(rng_seed=1):
        prior = pg.SparseGPPrior(_with_priors(), Z=X)
        K_zz, _, K_diag = prior.predictive_blocks(X)
    assert jnp.allclose(jnp.diag(K_zz.as_matrix()), K_diag, rtol=1e-5)


def test_the_kernel_context_holds_the_children():
    kernel = _with_priors()
    with handlers.seed(rng_seed=2), call_context(kernel):
        assert jnp.allclose(jnp.diag(kernel(X, X)), kernel.diag(X), rtol=1e-5)
        inside = kernel.frozen()(X, X)
        assert jnp.allclose(inside, kernel(X, X), rtol=1e-5)
    # the same kernel before and after an anomaly is drawn once
    normal, anomaly = kernel.kernels
    again = pg.ChangePoints((normal, anomaly, normal), init_locations=(60.0, 90.0))
    with handlers.seed(rng_seed=2), handlers.trace() as trace:
        again(X, X)
    assert "mixed.lengthscale" in trace


def test_guide_mode_reaches_the_children():
    kernel = _with_priors()

    def model():
        pg.GPPrior(kernel, X).condition(Y, jnp.asarray(0.1))

    with handlers.seed(rng_seed=0), handlers.trace() as trace:
        model()
    kernel.set_mode("guide")
    for guide in (kernel.load_pyro_samples, lambda: kernel(X, X)):
        with handlers.seed(rng_seed=0), handlers.trace() as guided:
            guide()
        assert "mixed.lengthscale_loc" in guided
        for name, site in trace.items():
            if site["type"] == "sample":
                assert isinstance(guided[name]["fn"], dist.Delta)


def test_latents_of_several_outputs_cannot_share_a_child_name():
    first, second = _kernel(pyrox_name="c1"), _kernel(pyrox_name="c2")
    with pytest.raises(ValueError, match="share pyrox scope"):
        pg.LMCKernel(kernels=(first, second), mixing=jnp.eye(2))


def test_float32_inputs_keep_their_dtype():
    x = X.astype(jnp.float32)
    kernel = _kernel()
    assert kernel(x, x).dtype == kernel.diag(x).dtype == jnp.float32


def test_a_grid_of_starts_finds_a_planted_change():
    width, true_place = 4.0, 120.0
    truth = kl.ChangePoints(
        (kl.RBF(6.0, 1.0), kl.RBF(60.0, 1.0)), jnp.array([true_place]), width
    )
    x = jnp.linspace(0.0, 200.0, 150)[:, None]
    noise = jnp.asarray(0.01)
    K = truth(x, x) + noise * jnp.eye(150)
    y = jnp.linalg.cholesky(K) @ jr.normal(jr.key(0), (150,))

    def loss(p):
        kernel = kl.ChangePoints(
            (kl.RBF(jnp.exp(p["short"])), kl.RBF(jnp.exp(p["long"]))),
            100.0 * p["place"],
            width,
        )
        return -pg.GPPrior(kernel, x).log_marginal(y, noise)

    best = None
    for start in (50.0, 100.0, 150.0):
        p, back = ravel_pytree(
            {"place": jnp.array([start / 100]), "short": 2.0, "long": 3.0}
        )
        slope = jax.jit(jax.value_and_grad(lambda v, back=back: loss(back(v))))
        fit = minimize(
            lambda v, slope=slope: [np.asarray(a) for a in slope(v)],
            p,
            jac=True,
            method="L-BFGS-B",
        )
        if best is None or fit.fun < best[0]:
            best = (fit.fun, 100.0 * back(jnp.asarray(fit.x))["place"][0])
    # the change itself is spread over about 4 widths on either side
    assert abs(best[1] - true_place) < 2 * width
