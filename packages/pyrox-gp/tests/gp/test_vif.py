"""`VIFGPPrior`: inducing points plus neighbours, against gaussx and the exact GP."""

import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro import handlers
from pyrox_gp import RBF, GPPrior, Matern, VIFGPPrior, gp_factor, refresh_neighbors


# Limits that hold exactly are checked to 1e-5: the jitter on K_ZZ and the conditioning
# of A (about 1e3) times the rounding of the dense reference. Slopes are checked against
# central differences, good to 1e-4 at a step of 1e-5.
N, NOISE = 40, 0.05
X = jr.uniform(jr.key(0), (N, 2))
Z = jr.uniform(jr.key(1), (6, 2))
Y = jnp.sin(5.0 * X[:, 0]) + X[:, 1]
NEW = jr.uniform(jr.key(2), (5, 2), minval=-0.3, maxval=1.3)


def build(num_neighbors, Z=Z, kernel=None, **options):
    kernel = Matern(nu=1.5, init_lengthscale=0.4) if kernel is None else kernel
    empty = jnp.zeros((N, 0), dtype=int)
    prior = VIFGPPrior(kernel, X, Z, empty, **options)
    return refresh_neighbors(prior, num_neighbors=num_neighbors, noise_var=NOISE)


@pytest.mark.slow
def test_operators_are_the_ones_of_gaussx():
    prior = build(4, jitter=1e-6)
    args = (prior.kernel.frozen(), X, Z, prior.neighbors)
    nugget = NOISE + prior.jitter
    expected = gaussx_linalg.vif_covariance(*args, nugget=nugget).as_matrix()
    A = prior.covariance(NOISE).as_matrix()
    assert jnp.allclose(A, expected, atol=1e-10)
    identity = prior.precision(NOISE).as_matrix() @ A
    assert jnp.allclose(identity, jnp.eye(N), atol=1e-5)
    log_density = dist.MultivariateNormal(jnp.zeros(N), A).log_prob(Y)
    assert jnp.allclose(prior.log_marginal(Y, NOISE), log_density, rtol=1e-6)


@pytest.mark.slow
@pytest.mark.parametrize("places", [Z, Z[:0]], ids=["Z", "no Z"])
def test_all_neighbors_give_the_exact_gp(places):
    prior = build(N - 1, places, mean_fn=lambda x: x[:, 0])
    exact = GPPrior(prior.kernel, X, mean_fn=prior.mean_fn)
    noise = jnp.asarray(NOISE)
    assert jnp.allclose(
        prior.log_marginal(Y, noise), exact.log_marginal(Y, noise), rtol=1e-5
    )
    found = prior.condition(Y, noise).predict(NEW, num_neighbors=N)
    expected = exact.condition(Y, noise).predict(NEW)
    for one, other in zip(found, expected, strict=True):
        assert jnp.allclose(one, other, atol=1e-5)


@pytest.mark.slow
def test_a_kernel_with_priors_registers_each_site_once():
    kernel = RBF()
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 0.3))
    # any fixed sets will do
    near = jnp.where(jnp.arange(N)[:, None] > 0, jnp.arange(N)[:, None] - 1, -1)

    def model():
        noise = numpyro.sample("noise", dist.HalfNormal(1.0))
        gp_factor("y", VIFGPPrior(kernel, X, Z, near), Y, noise)

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    names = [name for name in trace if "lengthscale" in name]
    assert len(names) == 1
    assert jnp.isfinite(trace["y"]["fn"].log_prob(trace["y"]["value"]))


def test_a_kernel_used_twice_is_drawn_once():
    kernel = RBF()
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 0.3))
    prior = VIFGPPrior(kernel + kernel, X, Z, jnp.zeros((N, 0), dtype=int))
    seeded = handlers.seed(lambda: prior.condition(Y, NOISE), 0)
    assert "RBF.lengthscale" in handlers.trace(seeded).get_trace()


def test_refresh_takes_the_settings_of_the_handlers():
    prior = VIFGPPrior(RBF(), X, Z, jnp.zeros((N, 3), dtype=int))
    with handlers.substitute(data={"RBF.lengthscale": jnp.asarray(0.05)}):
        fitted = refresh_neighbors(prior, noise_var=NOISE)
    expected = build(3, kernel=RBF(init_lengthscale=0.05))
    assert jnp.array_equal(fitted.neighbors, expected.neighbors)


def test_neighbors_change_with_the_kernel():
    wide, tall = (
        build(3, kernel=RBF(init_lengthscale=1.0)).neighbors,
        build(3, kernel=Matern(nu=0.5, init_lengthscale=0.05)).neighbors,
    )
    assert not jnp.array_equal(wide, tall)


@pytest.mark.slow
def test_gradient_with_fixed_neighbors():
    near = build(4).neighbors

    def score(settings):
        kernel = Matern(nu=1.5, init_lengthscale=0.4).frozen()
        kernel = type(kernel)(settings[0], settings[1], nu=1.5)
        return VIFGPPrior(kernel, X, Z, near).log_marginal(Y, settings[2])

    at = jnp.array([0.4, 1.2, 0.05])
    slopes = jax.jit(jax.grad(score))(at)
    for i in range(3):
        step = jnp.zeros(3).at[i].set(1e-5)
        difference = (score(at + step) - score(at - step)) / 2e-5
        assert jnp.allclose(slopes[i], difference, rtol=1e-4)


def test_neighbors_must_match_the_inputs():
    with pytest.raises(ValueError, match="one row of neighbors"):
        VIFGPPrior(RBF(), X, Z, jnp.zeros((3, 2), dtype=int))
