"""A warp in every place of one GP: inputs, amplitude, outputs and readings."""

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro
import numpyro.distributions as dist
import pyrox_gp as pg
from flowjax.bijections import Exp
from jaxtyping import Array
from numpyro import handlers


N, P, Q = 12, 4, 2
X = jnp.linspace(-1.0, 1.0, N)[:, None]
MIXING = jnp.linalg.qr(jr.normal(jr.key(0), (P, Q)))[0]
NOISE = jnp.asarray(0.05)


class Front(eqx.Module):
    """Stretches the inputs around one place, where the field changes fast."""

    height: Array
    steepness: Array
    place: Array

    def __call__(self, x):
        return x + self.height * jnp.tanh(self.steepness * (x - self.place))


def _warp_in(kernel, p):
    stretched = kl.Warped(kernel, Front(p["height"], p["steep"], p["place"]))
    return kl.Modulated(stretched, lambda x: jnp.exp(p["growth"] * x[0]))


def _kernels(p):
    return [_warp_in(kl.Matern(jnp.exp(p["ell"][q]), 1.0, nu=2.5), p) for q in (0, 1)]


def _model(p):
    latents = tuple(pg.GPPrior(k, X, jitter=1e-10) for k in _kernels(p))
    return pg.WarpedGPPrior(pg.OrthogonalMixingGPPrior(latents, MIXING), Exp())


PARAMS = {
    "ell": jnp.array([-1.0, 0.0]),
    "height": jnp.asarray(1.0),
    "steep": jnp.asarray(5.0),
    "place": jnp.asarray(0.2),
    "growth": jnp.asarray(0.7),
}


def test_all_warps_together_equal_the_dense_gaussian():
    cov = NOISE * jnp.eye(N * P)
    for q, kernel in enumerate(_kernels(PARAMS)):
        cov = cov + jnp.kron(kernel(X, X), jnp.outer(MIXING[:, q], MIXING[:, q]))
    joint = dist.MultivariateNormal(jnp.zeros(N * P), cov)
    z = joint.sample(jr.key(1)).reshape(N, P)
    Y = jnp.exp(z)
    want = joint.log_prob(z.ravel()) - z.sum()
    # the jitter of 1e-10 moves the value by about 1e-8
    assert jnp.allclose(_model(PARAMS).log_marginal(Y, NOISE), want, atol=1e-6)


def test_every_warp_gets_a_gradient_and_predictions_stay_positive():
    Y = jnp.exp(jr.normal(jr.key(1), (N, P)))
    slopes = jax.grad(lambda p: _model(p).log_marginal(Y, NOISE))(PARAMS)
    for slope in jax.tree.leaves(slopes):
        assert jnp.all(jnp.isfinite(slope)) and jnp.all(slope != 0)
    mean, var = _model(PARAMS).condition(Y, NOISE).predict(X[:3])
    assert mean.shape == (3, P) and jnp.all(mean > 0) and jnp.all(var > 0)


def test_a_prior_inside_the_warps_is_drawn_once():
    base = pg.RBF()
    base.set_prior("lengthscale", dist.LogNormal(0.0, 0.3))
    Y = jnp.ones((N, P))

    def model():
        latents = (pg.GPPrior(_warp_in(base, PARAMS), X),) * Q
        prior = pg.WarpedGPPrior(pg.OrthogonalMixingGPPrior(latents, MIXING), Exp())
        numpyro.factor("y", prior.log_marginal(Y, NOISE))

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    drawn = trace["RBF.lengthscale"]["value"]
    kernel = _warp_in(kl.RBF(drawn, 1.0), PARAMS)
    plain = pg.OrthogonalMixingGPPrior((pg.GPPrior(kernel, X),) * Q, MIXING)
    want = plain.log_marginal(jnp.zeros((N, P)), NOISE)  # log 1 = 0, no log-det
    assert jnp.allclose(trace["y"]["fn"].log_factor, want)
