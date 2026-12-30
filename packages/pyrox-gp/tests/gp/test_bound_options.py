"""Every sparse bound takes ``num_data``, ``beta``, ``data`` and ``mask`` alike.

The example is a satellite track: sea level along it, with gaps over land and one
error per reading.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
import pytest
from gaussx_infer import GaussHermiteIntegrator
from pyrox_gp import (
    DeepGP,
    DistLikelihood,
    GaussianLikelihood,
    ICMKernel,
    InducingLayer,
    Matern,
    MultiOutputSparseGPPrior,
    SharedInducingPoints,
    SparseGPPrior,
    WhitenedGuide,
    cox_elbo,
    deep_gp_elbo,
    mo_svgp_elbo,
    svgp_elbo,
)


RULE = GaussHermiteIntegrator(order=12)
X = jnp.linspace(0.0, 3.0, 12)[:, None]
MASK = jnp.arange(12) % 3 != 1
ERROR = jnp.where(MASK, 0.1 + 0.02 * jnp.arange(12), jnp.nan)
Y = jnp.where(MASK, jnp.sin(2 * X[:, 0]), jnp.nan)
PRIOR = SparseGPPrior(Matern(nu=1.5), X[::3])


def _guide(size: int = 4) -> WhitenedGuide:
    mean = jr.normal(jr.key(0), (size,))
    return WhitenedGuide(mean, 0.3 * jnp.eye(size))


def _student() -> DistLikelihood:
    """A heavy tail, with the error of each reading in ``data``."""
    return DistLikelihood(lambda f, theta, data: dist.StudentT(4.0, f, data["error"]))


@pytest.mark.parametrize("kind", ["gaussian", "student"])
def test_a_mask_equals_leaving_the_readings_out(kind):
    def bound(rows, mask):
        error = ERROR[rows]
        if kind == "gaussian":
            likelihood, options = GaussianLikelihood(error), {}
        else:
            likelihood = _student()
            options = {"data": {"error": error}, "integrator": RULE}
        return svgp_elbo(
            PRIOR, _guide(), likelihood, X[rows], Y[rows], mask=mask, **options
        )

    everything, seen = jnp.arange(12), jnp.flatnonzero(MASK)
    np.testing.assert_allclose(bound(everything, MASK), bound(seen, None), rtol=1e-12)


def test_batches_with_gaps_average_to_the_full_bound():
    def bound(rows, num_data):
        likelihood = GaussianLikelihood(ERROR[rows])
        return svgp_elbo(
            PRIOR,
            _guide(),
            likelihood,
            X[rows],
            Y[rows],
            mask=MASK[rows],
            num_data=num_data,
        )

    # the batches have 3, 3, 3 and 3 rows, but not the same number of readings
    batches = jr.permutation(jr.key(1), 12).reshape(4, 3)
    average = jnp.mean(jax.vmap(lambda rows: bound(rows, 12))(batches))
    np.testing.assert_allclose(average, bound(jnp.arange(12), None), rtol=1e-12)


def test_the_gradient_is_finite_when_nothing_is_observed():
    def bound(noise):
        nothing = jnp.zeros(12, dtype=bool)
        readings = jnp.full(12, jnp.nan)
        likelihood = GaussianLikelihood(noise * jnp.ones(12))
        return svgp_elbo(PRIOR, _guide(), likelihood, X, readings, mask=nothing)

    value, slope = jax.value_and_grad(bound)(0.1)
    assert value < 0  # the KL alone
    assert slope == 0


def test_the_multi_output_bound_takes_beta_and_data():
    """Two altimeters, each reading with its own error."""
    kernel = ICMKernel(Matern(nu=1.5), mixing=jnp.array([[1.0], [0.5]]), kappa=jnp.zeros(2))
    prior = MultiOutputSparseGPPrior(kernel, SharedInducingPoints(X[::3]))
    guide = _guide(prior.num_inducing)
    readings = jnp.stack([Y, 0.5 * Y], axis=1)
    error = jnp.stack([ERROR, 2.0 * ERROR], axis=1)
    mask = ~jnp.isnan(readings)
    student = _student()

    def bound(beta):
        return mo_svgp_elbo(
            prior,
            guide,
            student,
            X,
            readings,
            mask=mask,
            data={"error": error},
            integrator=RULE,
            beta=beta,
        )

    output = jnp.repeat(jnp.arange(2), 12)
    one_by_one = mo_svgp_elbo(
        prior,
        guide,
        student,
        jnp.concatenate([X, X]),
        readings.T.reshape(-1),
        output=output,
        mask=mask.T.reshape(-1),
        data={"error": error.T.reshape(-1)},
        integrator=RULE,
    )
    np.testing.assert_allclose(bound(1.0), one_by_one, rtol=1e-10)
    assert bound(0.5) > bound(1.0)
    with pytest.raises(ValueError, match="one value per reading"):
        mo_svgp_elbo(prior, guide, student, X, readings, data={"error": ERROR})


@pytest.mark.parametrize("kind", ["gaussian", "student"])
def test_a_deep_gp_of_one_layer_takes_the_same_options(kind):
    guide = _guide()
    layer = InducingLayer(
        PRIOR, WhitenedGuide(guide.mean[None], guide.scale_tril[None])
    )
    options = {"num_data": 50, "beta": 0.3, "mask": MASK, "integrator": RULE}
    if kind == "gaussian":
        likelihood = GaussianLikelihood(ERROR)
    else:
        likelihood = _student()
        options["data"] = {"error": ERROR}
    deep = deep_gp_elbo(DeepGP([layer]), likelihood, X, Y, jr.key(0), **options)
    shallow = svgp_elbo(PRIOR, guide, likelihood, X, Y, **options)
    np.testing.assert_allclose(deep, shallow, rtol=1e-10)


def test_beta_weighs_the_kl_of_the_cox_bound():
    nodes, weights = X, jnp.full(12, 0.25)

    def bound(beta):
        return cox_elbo(PRIOR, _guide(), X[:3], nodes, weights, beta=beta)

    kl = _guide().kl_divergence(PRIOR.inducing_operator())
    np.testing.assert_allclose(bound(0.0) - bound(1.0), kl, rtol=1e-10)
