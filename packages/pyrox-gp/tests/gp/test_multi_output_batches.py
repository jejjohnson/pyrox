"""`mo_svgp_elbo` on batches, on readings of one output each, one guide per latent."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.linalg as jsl
import kernellib as kl
import optax
import pyrox_gp as px
import pytest
from gaussx_infer import GaussHermiteIntegrator


NUM, OUTPUTS, INDUCING = 12, 3, 5
X = jr.uniform(jr.key(0), (NUM, 2), maxval=3.0)
Y = jr.normal(jr.key(1), (NUM, OUTPUTS))
NOISE = jnp.array([0.1, 0.4, 0.2])
# the readings of Y one by one, output by output
FLAT_X, FLAT_Y = jnp.tile(X, (OUTPUTS, 1)), Y.T.reshape(-1)
OUTPUT = jnp.repeat(jnp.arange(OUTPUTS), NUM)


def _prior(kind="lmc"):
    kernel = (
        px.LMCKernel((kl.RBF(1.0), kl.Matern(0.5)), jr.normal(jr.key(2), (OUTPUTS, 2)))
        if kind == "lmc"
        else px.ICMKernel(kl.RBF(1.0), jr.normal(jr.key(2), (OUTPUTS, 2)))
    )
    return px.MultiOutputSparseGPPrior(
        kernel,
        px.SharedInducingPoints(jr.uniform(jr.key(3), (INDUCING, 2), maxval=3.0)),
        mean_fn=lambda x: jnp.stack([x[:, 0], 0 * x[:, 0], -x[:, 1]], axis=1),
    )


def _guide(size, seed, cls=px.FullRankGuide):
    root = jnp.tril(0.1 * jr.normal(jr.key(seed), (size, size))) + 0.5 * jnp.eye(size)
    return cls(mean=jr.normal(jr.key(seed + 1), (size,)), scale_tril=root)


GUIDES = {
    "joint": _guide(2 * INDUCING, 10),
    "per latent": (_guide(INDUCING, 20), _guide(INDUCING, 30, px.WhitenedGuide)),
}


@pytest.mark.parametrize("kind", ["lmc", "icm"])
@pytest.mark.parametrize("guide", GUIDES.values(), ids=GUIDES)
@pytest.mark.parametrize(
    ("likelihood", "integrator"),
    [
        (px.GaussianLikelihood(NOISE), None),
        (px.StudentTLikelihood(df=5.0, scale=0.3), GaussHermiteIntegrator(12)),
    ],
    ids=["gaussian", "student"],
)
def test_one_reading_per_row_equals_the_full_table(kind, guide, likelihood, integrator):
    prior = _prior(kind)
    table = px.mo_svgp_elbo(prior, guide, likelihood, X, Y, integrator=integrator)
    order = jr.permutation(jr.key(4), FLAT_Y.size)
    listed = px.mo_svgp_elbo(
        prior,
        guide,
        likelihood,
        FLAT_X[order],
        FLAT_Y[order],
        output=OUTPUT[order],
        integrator=integrator,
    )
    assert jnp.allclose(table, listed, rtol=1e-10)


@pytest.mark.parametrize("guide", GUIDES.values(), ids=GUIDES)
def test_predicting_one_output_per_row(guide):
    posterior = _prior().condition(guide)
    table = posterior.predict(X)
    listed = posterior.predict(FLAT_X, output=OUTPUT)
    for a, b in zip(table, listed, strict=True):
        assert jnp.allclose(a.T.reshape(-1), b, atol=1e-12)


def test_the_batches_average_to_the_bound():
    prior, guide = _prior(), GUIDES["per latent"]
    likelihood = px.GaussianLikelihood(NOISE)
    full = px.mo_svgp_elbo(prior, guide, likelihood, FLAT_X, FLAT_Y, output=OUTPUT)
    batches = jr.permutation(jr.key(5), FLAT_Y.size).reshape(4, -1)
    bounds = [
        px.mo_svgp_elbo(
            prior,
            guide,
            likelihood,
            FLAT_X[batch],
            FLAT_Y[batch],
            output=OUTPUT[batch],
            num_data=FLAT_Y.size,
        )
        for batch in batches
    ]
    assert jnp.allclose(jnp.mean(jnp.stack(bounds)), full, rtol=1e-10)
    # a batch of whole rows counts rows
    half = px.mo_svgp_elbo(prior, guide, likelihood, X[:6], Y[:6], num_data=NUM)
    rest = px.mo_svgp_elbo(prior, guide, likelihood, X[6:], Y[6:], num_data=NUM)
    assert jnp.allclose((half + rest) / 2, full, rtol=1e-10)


def test_one_guide_per_latent_is_the_joint_guide_with_two_blocks():
    prior, likelihood = _prior(), px.GaussianLikelihood(NOISE)
    guides = _guide(INDUCING, 20), _guide(INDUCING, 40)
    joint = px.FullRankGuide(
        mean=jnp.concatenate([guide.mean for guide in guides]),
        scale_tril=jsl.block_diag(*(guide.scale_tril for guide in guides)),
    )
    assert jnp.allclose(
        px.mo_svgp_elbo(prior, guides, likelihood, X, Y),
        px.mo_svgp_elbo(prior, joint, likelihood, X, Y),
        rtol=1e-10,
    )
    for a, b in zip(
        prior.condition(guides).predict(X),
        prior.condition(joint).predict(X),
        strict=True,
    ):
        assert jnp.allclose(a, b, atol=1e-11)


def test_wrong_arguments_are_refused():
    prior, guide = _prior(), GUIDES["joint"]
    likelihood = px.GaussianLikelihood(0.1)

    def bound(output, y=FLAT_Y, guide=guide):
        return px.mo_svgp_elbo(prior, guide, likelihood, FLAT_X, y, output=output)

    with pytest.raises(RuntimeError, match="numbers from 0 to 2"):
        bound(OUTPUT.at[3].set(3))
    with pytest.raises(RuntimeError, match="numbers from 0 to 2"):
        eqx.filter_jit(bound)(OUTPUT.at[3].set(-1))
    with pytest.raises(ValueError, match="one integer for each"):
        bound(OUTPUT[:4])
    with pytest.raises(ValueError, match="one integer for each"):
        bound(OUTPUT.astype(float))
    with pytest.raises(ValueError, match="Y must have the shape"):
        bound(OUTPUT, y=FLAT_Y[:4])
    with pytest.raises(ValueError, match="one per latent function, 2; got 1"):
        bound(OUTPUT, guide=(_guide(INDUCING, 1),))


@pytest.mark.slow
def test_trained_on_batches_it_is_nearly_as_good_as_the_exact_gp():
    # two outputs at different places; the first has a gap that the second fills
    kernel = px.LMCKernel((kl.RBF(0.6),), jnp.array([[1.0], [0.9]]))
    key_x, key_f, key_e, key_b = jr.split(jr.key(0), 4)
    x = jr.uniform(key_x, (400, 1), maxval=6.0)
    output = jnp.arange(400) % 2
    x = jnp.where((output == 0)[:, None] & (x > 2) & (x < 4), x - 2, x)
    field = px.GPPrior(kl.RBF(0.6), x).sample(key_f)
    noise = jnp.array([0.01, 0.04])
    truth = kernel.mixing[output, 0] * field
    y = truth + jnp.sqrt(noise[output]) * jr.normal(key_e, (400,))
    test = jnp.arange(400) >= 300

    # with one latent function, the readings divided by their weight are of one field
    scale = kernel.mixing[output, 0]
    exact = px.GPPrior(kl.RBF(0.6), x[~test]).condition(
        (y / scale)[~test], (noise[output] / scale**2)[~test]
    )
    exact_error = jnp.sqrt(
        jnp.mean((scale[test] * exact.predict_mean(x[test]) - truth[test]) ** 2)
    )

    prior = px.MultiOutputSparseGPPrior(
        kernel, px.SharedInducingPoints(jnp.linspace(0, 6, 25)[:, None])
    )
    guides = (px.WhitenedGuide.init(25),)
    optimiser = optax.adam(optax.cosine_decay_schedule(0.03, 3000))

    @jax.jit
    def train(guides):
        def step(carry, key):
            guides, state = carry
            batch = jr.choice(key, 300, (64,), replace=False)
            gradient = jax.grad(
                lambda g: (
                    -px.mo_svgp_elbo(
                        prior,
                        g,
                        px.GaussianLikelihood(noise),
                        x[batch],
                        y[batch],
                        output=output[batch],
                        num_data=300,
                    )
                    / 300
                )
            )(guides)
            updates, state = optimiser.update(gradient, state)
            return (optax.apply_updates(guides, updates), state), None

        start = guides, optimiser.init(guides)
        return jax.lax.scan(step, start, jr.split(key_b, 3000))[0][0]

    mean, _ = prior.condition(train(guides)).predict(x[test], output=output[test])
    error = jnp.sqrt(jnp.mean((mean - truth[test]) ** 2))
    assert error < exact_error + 0.05 * jnp.std(truth[test])


def test_the_noise_of_every_reading_goes_with_the_reading():
    noise = jr.uniform(jr.key(5), Y.shape, minval=0.1)
    prior, guide = _prior(), GUIDES["joint"]
    table = px.mo_svgp_elbo(prior, guide, px.GaussianLikelihood(noise), X, Y)
    flat = px.GaussianLikelihood(noise.T.reshape(-1))
    listed = px.mo_svgp_elbo(prior, guide, flat, FLAT_X, FLAT_Y, output=OUTPUT)
    assert jnp.allclose(table, listed, rtol=1e-10)
