"""``KroneckerGPPrior``: the grid with holes against the dense GP on its readings."""

from __future__ import annotations

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from pyrox_gp import RBF, KroneckerGPPrior, Matern, gp_factor, matfree_solver


DAYS = jnp.arange(7.0)[:, None]
PLACES = jr.uniform(jr.key(3), (6, 2))
SEEN = np.asarray(jr.uniform(jr.key(4), (7, 6)) > 0.4)
NOISE = 0.05


def _kernels():
    return [
        Matern(nu=0.5, init_lengthscale=3.0),
        Matern(
            nu=1.5, init_lengthscale=0.6, init_variance=1.7, pyrox_name="Matern_space"
        ),
    ]


def _prior(jitter=1e-6, **fields):
    return KroneckerGPPrior(
        kernels=_kernels(), axes=[DAYS, PLACES], mask=SEEN, jitter=jitter, **fields
    )


def _dense_grid():
    in_time, in_space = _kernels()
    return jnp.kron(in_time(DAYS, DAYS), in_space(PLACES, PLACES))


def _dense_system(noise_var=NOISE, jitter=1e-6):
    seen = np.flatnonzero(SEEN)
    K = _dense_grid()
    A = K[jnp.ix_(seen, seen)] + jnp.diag(
        jnp.broadcast_to(noise_var + jitter, len(seen))
    )
    return A, K[:, seen]


def _readings():
    return jnp.sin(jnp.arange(SEEN.sum()) * 0.9)


ITERATIVE = {
    "cg": lambda: {"solver": gl.CGSolver(rtol=1e-10, atol=1e-10)},
    "partial_cholesky": lambda: {
        "solver": gl.CGSolver(rtol=1e-10, atol=1e-10),
        "preconditioner": gl.PartialCholeskyPreconditioner(rank=8, shift=None),
    },
    "matfree": lambda: {
        "solver": matfree_solver(rank=8, rtol=1e-10, atol=1e-10, key=jr.key(0))
    },
}


@pytest.mark.parametrize("noise", ["scalar", "per_reading"])
def test_log_marginal_and_mean_match_the_dense_gp(noise):
    count = int(SEEN.sum())
    noise_var = NOISE if noise == "scalar" else jnp.linspace(0.02, 0.2, count)
    y = _readings()
    A, cross = _dense_system(noise_var)
    prior = _prior()
    expected = dist.MultivariateNormal(jnp.zeros(count), A).log_prob(y)
    assert jnp.allclose(prior.log_marginal(y, noise_var), expected, rtol=1e-10)
    mean = prior.condition(y, noise_var).mean_on_grid()
    assert mean.shape == SEEN.shape
    assert jnp.allclose(mean.ravel(), cross @ jnp.linalg.solve(A, y), atol=1e-10)


@pytest.mark.parametrize("name", ITERATIVE)
def test_iterative_solvers_never_write_the_matrix(name, monkeypatch):
    def forbidden(self):
        raise AssertionError("as_matrix called on the masked product")

    y = _readings()
    expected = _prior().condition(y, NOISE)
    expected_mean = expected.mean_on_grid()
    expected_draws = expected.sample_on_grid(jr.key(1), 3)
    monkeypatch.setattr(gl.MaskedOperator, "as_matrix", forbidden)
    monkeypatch.setattr(gl.Kronecker, "as_matrix", forbidden)
    posterior = _prior(**ITERATIVE[name]()).condition(y, NOISE)
    # the tolerance of the solver, 1e-10, times the condition number, about 1e3
    assert jnp.allclose(posterior.mean_on_grid(), expected_mean, atol=1e-7)
    # the same key gives the same draws, whatever solves the system
    assert jnp.allclose(
        posterior.sample_on_grid(jr.key(1), 3), expected_draws, atol=1e-7
    )


@pytest.mark.parametrize("jitter", [1e-6, 0.1])
def test_draws_have_the_posterior_moments(jitter):
    y = _readings()
    A, cross = _dense_system(jitter=jitter)
    mean = cross @ jnp.linalg.solve(A, y)
    variance = jnp.diag(_dense_grid() - cross @ jnp.linalg.solve(A, cross.T))
    count = 4000
    posterior = _prior(jitter=jitter).condition(y, NOISE)
    draws = posterior.sample_on_grid(jr.key(2), count)
    assert draws.shape == (count, *SEEN.shape)
    flat = draws.reshape(count, -1)
    # five standard errors of each moment, for 42 cells
    assert jnp.all(jnp.abs(flat.mean(0) - mean) < 5 * jnp.sqrt(variance / count))
    assert jnp.all(jnp.abs(flat.var(0) / variance - 1) < 5 * jnp.sqrt(2 / count))


def test_gradient_of_the_score_matches_the_dense_one():
    y = _readings()
    solver = gl.CGSolver(rtol=1e-10, atol=1e-10)

    def score(lengthscale, **fields):
        kernels = [Matern(nu=0.5, init_lengthscale=lengthscale), _kernels()[1]]
        prior = KroneckerGPPrior(kernels, [DAYS, PLACES], SEEN, **fields)
        return prior.log_marginal(y, NOISE)

    expected = jax.grad(score)(3.0)
    # an exact determinant next to CG, so that no probes blur the comparison
    actual = jax.jit(
        jax.grad(lambda ell: score(ell, solver=solver, logdet=gl.DenseLogdet()))
    )(3.0)
    assert jnp.allclose(actual, expected, rtol=1e-6)


def test_kernels_with_priors_are_drawn_once_per_call():
    y = _readings()

    def model():
        in_time, in_space = _kernels()
        in_time.set_prior("lengthscale", dist.LogNormal(1.0, 0.3))
        in_space.set_prior("lengthscale", dist.LogNormal(-0.5, 0.3))
        prior = KroneckerGPPrior([in_time, in_space], [DAYS, PLACES], SEEN)
        gp_factor("y", prior, y, NOISE)

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    drawn = {
        name
        for name, site in trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    }
    assert drawn == {"Matern.lengthscale", "Matern_space.lengthscale"}
    A = trace["y"]["fn"].log_factor
    assert jnp.isfinite(A)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_smooth_kernel_still_draws(dtype):
    """The Gram of an RBF on a fine axis is singular to round-off."""
    fine = jnp.linspace(0.0, 1.0, 40, dtype=dtype)[:, None]
    mask = np.ones((40, 7), dtype=bool)
    mask[10:20] = False
    prior = KroneckerGPPrior(
        [RBF(init_lengthscale=0.5), Matern(nu=0.5)], [fine, DAYS.astype(dtype)], mask
    )
    y = jnp.zeros(mask.sum(), dtype=dtype)
    draws = prior.condition(y, NOISE).sample_on_grid(jr.key(0), 2)
    assert draws.dtype == dtype
    assert jnp.all(jnp.isfinite(draws))


@pytest.mark.parametrize("readings", [jnp.float32, jnp.float64])
def test_float32_axes_and_float64_hyperparameters(readings):
    """What NUTS and SVI hand over under x64, on three axes and through CG."""
    axes = [jnp.arange(n, dtype=jnp.float32)[:, None] for n in (3, 2, 4)]
    kernels = [
        Matern(nu=0.5, init_lengthscale=jnp.float64(1.0), pyrox_name=f"M{d}")
        for d in range(3)
    ]
    mask = np.arange(24).reshape(3, 2, 4) % 3 > 0
    prior = KroneckerGPPrior(kernels, axes, mask, solver=gl.CGSolver())
    y = jnp.ones(mask.sum(), dtype=readings)
    assert prior.log_marginal(y, jnp.float64(0.1)).dtype == jnp.float32
    draws = prior.condition(y, jnp.float64(0.1)).sample_on_grid(jr.key(0))
    assert draws.shape == (1, 3, 2, 4)
    assert draws.dtype == jnp.float32


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"axes": [DAYS]}, "one kernel per axis"),
        ({"axes": [DAYS[:, 0], PLACES]}, r"axes\[0\] must have shape"),
        ({"mask": SEEN.T}, "shape of the grid"),
        (
            {"preconditioner": gl.PartialCholeskyPreconditioner(rank=2)},
            "KroneckerGPPrior",
        ),
    ],
)
def test_wrong_fields_raise(fields, message):
    given = {"kernels": _kernels(), "axes": [DAYS, PLACES], "mask": SEEN} | fields
    with pytest.raises(ValueError, match=message):
        KroneckerGPPrior(**given)


def test_a_full_table_of_readings_is_refused():
    with pytest.raises(ValueError, match=r"table\[mask\]"):
        _prior().log_marginal(jnp.zeros(SEEN.shape), NOISE)


def test_the_operator_of_the_readings_splits_into_kernel_and_noise():
    """What a lazy preconditioner reads: the noise, exactly."""
    posterior = _prior().condition(_readings(), NOISE)
    assert lx.is_positive_semidefinite(posterior.operator)
    split = gl.split_diagonal(posterior.operator)
    assert jnp.allclose(split.diagonal, NOISE + 1e-6)
