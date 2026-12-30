"""`Bayesian`: a prior on the weights of any network."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist
import pytest
from geonnax.fields import FourierNet
from numpyro import handlers
from pyrox_nn import Bayesian, BayesianFourierNet


X = jnp.linspace(-1.0, 1.0, 10).reshape(5, 2)


def _sites(net, *inputs):
    trace = handlers.trace(handlers.seed(net, 0)).get_trace(*inputs)
    return {name: site["value"] for name, site in trace.items()}


def test_each_weight_is_one_site_and_the_network_runs_on_the_draws():
    mlp = eqx.nn.MLP(2, 3, width_size=4, depth=1, key=jr.key(0))
    net = Bayesian(mlp, dist.Normal(0.0, 2.0), pyrox_name="net")
    sites = _sites(net, X)

    assert {k: v.shape for k, v in sites.items()} == {
        "net.layers.0.weight": (4, 2),
        "net.layers.0.bias": (4,),
        "net.layers.1.weight": (3, 4),
        "net.layers.1.bias": (3,),
    }
    same = eqx.tree_at(
        lambda m: [w for layer in m.layers for w in (layer.weight, layer.bias)],
        mlp,
        list(sites.values()),
    )
    y = handlers.substitute(net, data=sites)(X)
    assert jnp.allclose(y, jax.vmap(same)(X))


def test_a_named_layer_is_the_lift_with_its_own_priors():
    key = jr.key(0)
    named = BayesianFourierNet.init(2, 4, 1, depth=2, key=key)

    def prior(name, weight):
        if name.endswith("phi"):
            return dist.Uniform(-jnp.pi, jnp.pi)
        return dist.Normal(0.0, 1.0)

    lifted = Bayesian(FourierNet.init(2, 4, 1, depth=2, key=key), prior)
    # the same sites in the same order, so the same draws from one seed
    assert len(_sites(lifted, X)) == len(_sites(named, X))
    assert jnp.allclose(handlers.seed(lifted, 0)(X), handlers.seed(named, 0)(X))


def test_a_weight_without_a_prior_keeps_its_value():
    linear = eqx.nn.Linear(2, 1, key=jr.key(0))

    def prior(name, weight):
        # a law over the whole weight
        if name == "weight":
            return dist.MultivariateNormal(jnp.zeros(2), jnp.eye(2)).expand([1])
        return None

    net = Bayesian(linear, prior, pyrox_name="net")
    assert list(_sites(net, X)) == ["net.weight"]
    with handlers.seed(rng_seed=0):
        assert jnp.array_equal(net.sampled().bias, linear.bias)


def test_a_law_of_another_shape_is_refused():
    net = Bayesian(eqx.nn.Linear(2, 1, key=jr.key(0)), dist.Normal(jnp.zeros(3), 1.0))
    with pytest.raises(ValueError, match="'weight' has shape"):
        handlers.seed(net, 0)(X)


def test_a_complex_weight_is_refused():
    linear = eqx.nn.Linear(2, 1, dtype=jnp.complex64, key=jr.key(0))
    with pytest.raises(ValueError, match="complex"):
        handlers.seed(Bayesian(linear, dist.Normal(0.0, 1.0)), 0)(X)
