"""Tests for flow_to_numpyro, which replaces gauss_flows' FlowDist."""

import gauss_flows
import jax.numpy as jnp
import jax.random as jr
import numpyro
import pytest
from numpyro.infer import Predictive
from pyrox_flows import flow_to_numpyro


def test_flow_to_numpyro_creates(key):
    flow = gauss_flows.gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    flow_dist = flow_to_numpyro(flow)
    assert flow_dist is not None


def test_flow_to_numpyro_sample(key):
    flow = gauss_flows.gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    flow_dist = flow_to_numpyro(flow)
    samples = flow_dist.sample(key, (10,))
    assert samples.shape == (10, 2)
    assert jnp.all(jnp.isfinite(samples))


@pytest.mark.integration
def test_flow_to_numpyro_log_prob(key, data_2d):
    flow = gauss_flows.gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    flow_dist = flow_to_numpyro(flow)
    log_probs = flow_dist.log_prob(data_2d)
    assert log_probs.shape == (100,)
    assert jnp.all(jnp.isfinite(log_probs))


def test_flow_to_numpyro_event_shape(key):
    flow = gauss_flows.gaussianization_flow(key, n_dims=4, n_layers=2, n_components=4)
    flow_dist = flow_to_numpyro(flow)
    assert flow_dist.event_shape == (4,)
    assert flow_dist.batch_shape == ()


def test_flow_to_numpyro_log_prob_matches_the_flow(key, data_2d):
    flow = gauss_flows.gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    flow_dist = flow_to_numpyro(flow)
    assert jnp.allclose(flow_dist.log_prob(data_2d), flow.log_prob(data_2d), atol=1e-6)


def test_predictive_draws_have_the_flows_event_shape(key):
    flow = gauss_flows.gaussianization_flow(key, n_dims=3, n_layers=2, n_components=4)

    def model():
        numpyro.sample("x", flow_to_numpyro(flow))

    draws = Predictive(model, num_samples=7)(key)
    assert draws["x"].shape == (7, *flow.shape)
    assert jnp.all(jnp.isfinite(draws["x"]))


def test_sample_accepts_a_legacy_key(key):
    flow = gauss_flows.gaussianization_flow(key, n_dims=2, n_layers=2, n_components=4)
    legacy = jr.key_data(key)
    flow_dist = flow_to_numpyro(flow)
    assert jnp.allclose(flow_dist.sample(legacy, (4,)), flow_dist.sample(key, (4,)))
