"""A rate of events from their exact places (gh-820)."""

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as nd
import optax
import pyrox_gp as pg
import pytest
from numpyro import handlers


J = 40
NODES = (jnp.arange(J)[:, None] + 0.5) * 10.0 / J
WEIGHTS = jnp.full(J, 10.0 / J)
Z = jnp.linspace(0.0, 10.0, 11)[:, None]
COUNTS = jr.poisson(jr.key(0), 1.0 + jnp.sin(NODES[:, 0]) ** 2)
# Events at the centres of their boxes, so boxes and points are the same data
EVENTS = jnp.repeat(NODES, COUNTS, axis=0)


def _prior(variance=1.0, mean_fn=None):
    kernel = pg.RBF(init_variance=variance, init_lengthscale=1.2)
    return pg.SparseGPPrior(kernel, Z=Z, mean_fn=mean_fn)


def _guide():
    m = Z.shape[0]
    return pg.WhitenedGuide(
        mean=jr.normal(jr.key(1), (m,)), scale_tril=0.4 * jnp.eye(m)
    )


def test_equals_poisson_counts_in_the_boxes():
    prior, guide = _prior(mean_fn=lambda x: 0.3 * jnp.ones(x.shape[0])), _guide()
    points = pg.cox_elbo(prior, guide, EVENTS, NODES, WEIGHTS)
    poisson = pg.DistLikelihood(lambda f, t, d: nd.Poisson(d["area"] * jnp.exp(f)))
    boxes = pg.svgp_elbo(
        prior,
        guide,
        poisson,
        NODES,
        COUNTS.astype(float),
        integrator=gaussx_infer.GaussHermiteIntegrator(order=20),
        data={"area": WEIGHTS},
    )
    constant = (COUNTS * jnp.log(WEIGHTS) - jax.lax.lgamma(COUNTS + 1.0)).sum()
    assert jnp.allclose(points + constant, boxes)


def test_a_constant_rate_is_events_per_area():
    def bound(level):
        prior = _prior(1e-10, lambda x: level * jnp.ones(x.shape[0]))
        guide = pg.WhitenedGuide.init(Z.shape[0])
        return pg.cox_elbo(prior, guide, EVENTS, NODES, WEIGHTS)

    best = jnp.log(EVENTS.shape[0] / 10.0)
    assert jnp.allclose(jax.grad(bound)(best), 0.0, atol=1e-6)
    assert bound(best) > jnp.maximum(bound(best - 0.1), bound(best + 0.1))


def test_a_place_nobody_watched_goes_back_to_the_prior():
    seen = NODES[:, 0] < 5.0
    prior, events = _prior(), EVENTS[EVENTS[:, 0] < 5.0]

    @eqx.filter_jit
    def fit():
        optimiser = optax.adam(0.05)

        def step(state, _):
            guide, moments = state
            grads = eqx.filter_grad(
                lambda g: -pg.cox_elbo(prior, g, events, NODES, WEIGHTS * seen)
            )(guide)
            updates, moments = optimiser.update(grads, moments)
            return (eqx.apply_updates(guide, updates), moments), None

        guide = pg.WhitenedGuide.init(Z.shape[0])
        return jax.lax.scan(step, (guide, optimiser.init(guide)), None, 500)[0][0]

    mean, var = prior.condition(fit()).predict(NODES)
    # 2.4 length scales or more from the last place watched; 500 steps of Adam
    # leave about 0.01
    assert jnp.allclose(mean[-5:], 0.0, atol=0.02)
    assert jnp.allclose(var[-5:], 1.0, atol=0.05)
    assert var[:18].max() < 0.6


def test_masked_events_drop_out():
    padded = jnp.concatenate([EVENTS, jnp.full((3, 1), jnp.nan)])
    mask = jnp.arange(padded.shape[0]) < EVENTS.shape[0]
    args = _prior(), _guide()
    bound = pg.cox_elbo(*args, EVENTS, NODES, WEIGHTS)
    assert jnp.allclose(pg.cox_elbo(*args, padded, NODES, WEIGHTS, mask=mask), bound)

    def model():
        pg.cox_factor("elbo", *args, padded, NODES, WEIGHTS, mask=mask)

    factor = handlers.trace(model).get_trace()["elbo"]["fn"].log_factor
    assert jnp.allclose(factor, bound)


def test_a_weight_per_node_is_needed():
    with pytest.raises(ValueError, match="one value per node"):
        pg.cox_elbo(_prior(), _guide(), EVENTS, NODES, WEIGHTS[:-1])


def test_nan_padding_keeps_the_gradient_finite():
    padded = jnp.concatenate([EVENTS, jnp.full((3, 1), jnp.nan)])
    mask = jnp.arange(padded.shape[0]) < EVENTS.shape[0]
    grads, clean = (
        eqx.filter_grad(
            lambda g, e=events, m=keep: pg.cox_elbo(
                _prior(), g, e, NODES, WEIGHTS, mask=m
            )
        )(_guide())
        for events, keep in ((padded, mask), (EVENTS, None))
    )
    assert jnp.allclose(grads.mean, clean.mean)
    assert jnp.allclose(grads.scale_tril, clean.scale_tril)


def test_float64_weights_keep_a_float32_fit():
    args = (x.astype(jnp.float32) for x in (EVENTS, NODES))
    kernel = pg.RBF(init_variance=jnp.float32(1.0), init_lengthscale=jnp.float32(1.2))
    prior = pg.SparseGPPrior(kernel, Z=Z.astype(jnp.float32))
    guide = pg.WhitenedGuide(
        jnp.zeros(Z.shape[0], jnp.float32), jnp.eye(Z.shape[0], dtype=jnp.float32)
    )
    assert pg.cox_elbo(prior, guide, *args, WEIGHTS).dtype == jnp.float32
