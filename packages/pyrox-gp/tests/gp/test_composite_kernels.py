"""Every entry point draws the priors of a sum or product once (pyrox#658)."""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist
import pyrox_gp as px
import pytest
from numpyro import handlers


X = jnp.linspace(0.0, 1.0, 6)[:, None]
Z = X[::2]
LABELS = (X[:, 0] > 0.5) * 1.0
SITES = ["large.lengthscale", "meso.lengthscale"]


def _parts(suffix: str = "") -> tuple[px.RBF, px.Matern]:
    parts = (px.RBF(pyrox_name=f"meso{suffix}"), px.Matern(pyrox_name=f"large{suffix}"))
    for part in parts:
        part.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
    return parts


def _sum() -> px.Kernel:
    first, second = _parts()
    return first + second


def _product() -> px.Kernel:
    first, second = _parts()
    return first * second


def _fit(strategy):
    return lambda kernel: strategy.fit(
        px.GPPrior(kernel, X), px.BernoulliLikelihood(), LABELS
    )


def _svgp_elbo(kernel):
    guide = px.FullRankGuide.init(3)
    prior = px.SparseGPPrior(kernel, Z)
    return px.svgp_elbo(prior, guide, px.GaussianLikelihood(0.1), X, LABELS)


ENTRY_POINTS: dict[str, Callable] = {
    "gp_factor": lambda k: px.gp_factor("y", px.GPPrior(k, X), LABELS, jnp.array(0.1)),
    "gp_laplace_factor": lambda k: px.gp_laplace_factor(
        "y", px.GPPrior(k, X), px.BernoulliLikelihood(), LABELS
    ),
    "laplace": _fit(px.LaplaceInference(max_iter=2)),
    "gauss_newton": _fit(px.GaussNewtonInference(max_iter=2)),
    "posterior_linearization": _fit(px.PosteriorLinearization(max_iter=2)),
    "expectation_propagation": _fit(px.ExpectationPropagation(max_iter=2)),
    "predictive_blocks": lambda k: px.SparseGPPrior(k, Z).predictive_blocks(X),
    "svgp_elbo": _svgp_elbo,
    "conjugate_vi": lambda k: px.ConjugateVI(damping=0.5).step(
        px.SparseGPPrior(k, Z),
        px.NaturalGuide.init(3),
        px.GaussianLikelihood(0.1),
        X,
        LABELS,
    ),
    "init_inducing": lambda k: px.init_inducing(X, 3, kernel=k, key=jr.key(0)),
    "icm": lambda k: px.ICMKernel(
        kernel=k, mixing=jnp.ones((2, 1)), kappa=jnp.ones(2)
    ).full_covariance(X),
}


@pytest.mark.parametrize("make", [_sum, _product], ids=["sum", "product"])
@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_each_prior_is_drawn_once(name, make):
    kernel = make()
    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        ENTRY_POINTS[name](kernel)
    drawn = [
        key
        for key, site in trace.items()
        if site["type"] == "sample" and not site["is_observed"]
    ]
    assert sorted(drawn) == SITES


def test_latent_kernels_of_a_multi_output_kernel_may_be_sums():
    latents = tuple(a + b for a, b in (_parts("_0"), _parts("_1")))
    kernel = px.LMCKernel(kernels=latents, mixing=jr.normal(jr.key(0), (3, 2)))
    with handlers.trace() as trace, handlers.seed(rng_seed=0):
        gram = kernel.full_covariance(X)
    assert jnp.allclose(gram, gram.T)
    drawn = [name for name in trace if name.endswith("lengthscale")]
    assert len(drawn) == len(set(drawn)) == 4


def test_sums_that_share_a_name_across_latents_are_refused():
    # their parameters would be one parameter without a word
    first, second = px.RBF() + px.Matern(), px.RBF() + px.Matern()
    with pytest.raises(ValueError, match="pyrox_name"):
        px.LMCKernel(kernels=(first, second), mixing=jnp.ones((2, 2)))
