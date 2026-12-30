"""The training bound of the Bayesian GP latent-variable model."""

import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro.distributions as dist
import pyrox_gp as pg
import pytest
from numpyro import handlers


N, M, P = 14, 5, 3
X_MEAN = jnp.linspace(-1.5, 1.5, N)[:, None]
Z = jnp.linspace(-2.0, 2.0, M)[:, None]
Y = jnp.concatenate([jnp.sin(X_MEAN), jnp.cos(X_MEAN), X_MEAN**2 - 1], axis=1)
KERNEL = kl.RBF(0.8, 1.3)


def _divergence(mean, var):
    return 0.5 * jnp.sum(var + mean**2 - 1 - jnp.log(var))


@pytest.mark.parametrize("noise", [jnp.asarray(0.05), jnp.array([0.05, 0.1, 0.2])])
def test_known_inputs_give_the_collapsed_bound(noise):
    var = jnp.full((N, 1), 1e-10)
    bound = pg.bgplvm_elbo(KERNEL, Z, X_MEAN, var, Y, noise, jitter=1e-6)
    per_output = jnp.broadcast_to(noise, (P,))
    want = sum(
        gaussx_infer.collapsed_elbo(
            Y[:, p], KERNEL.diag(X_MEAN), KERNEL(X_MEAN, Z), KERNEL(Z, Z), per_output[p]
        )
        for p in range(P)
    )
    assert jnp.allclose(bound, want - _divergence(X_MEAN, var), atol=1e-6)


def test_the_averages_are_those_of_the_closed_form():
    ell, size = KERNEL.lengthscale, KERNEL.variance
    var = jnp.linspace(0.05, 0.4, N)[:, None]
    # E[k(x, z)] and E[k(z, x) k(x, z')] for an RBF kernel, in one dimension
    psi1 = size * jnp.sqrt(ell**2 / (ell**2 + var))
    psi1 = psi1 * jnp.exp(-0.5 * (X_MEAN - Z.T) ** 2 / (ell**2 + var))
    middle = 0.5 * (Z + Z.T)
    apart = jnp.exp(-0.25 * (Z - Z.T) ** 2 / ell**2)
    psi2 = sum(
        size**2
        * jnp.sqrt(ell**2 / (ell**2 + 2 * v))
        * apart
        * jnp.exp(-((m - middle) ** 2) / (ell**2 + 2 * v))
        for m, v in zip(X_MEAN[:, 0], var[:, 0], strict=True)
    )
    want = gaussx_infer.collapsed_elbo_from_statistics(
        Y, N * size, psi1, psi2, KERNEL(Z, Z), 0.05, jitter=1e-6
    )
    got = pg.bgplvm_elbo(KERNEL, Z, X_MEAN, var, Y, jnp.asarray(0.05), jitter=1e-6)
    # 20 nodes integrate these smooth functions to about 1e-9
    assert jnp.allclose(got, want - _divergence(X_MEAN, var), atol=1e-6)


def test_it_is_below_the_evidence():
    # p(Y) = ∫ p(Y | x) p(x) dx for two rows, on a grid of 41 x 41 places
    y, noise = jnp.array([[0.7, -0.2], [-0.4, 0.9]]), 0.1
    grid = jnp.linspace(-5.0, 5.0, 41)

    def log_joint(a, b):
        x = jnp.array([[a], [b]])
        K = KERNEL(x, x) + noise * jnp.eye(2)
        rows = dist.MultivariateNormal(jnp.zeros(2), K).log_prob(y.T).sum()
        return rows + dist.Normal().log_prob(x).sum()

    table = jax.vmap(jax.vmap(log_joint, (None, 0)), (0, None))(grid, grid)
    evidence = jax.nn.logsumexp(table) + 2 * jnp.log(grid[1] - grid[0])
    for seed in range(4):
        mean = jr.normal(jr.key(seed), (2, 1))
        bound = pg.bgplvm_elbo(KERNEL, Z, mean, jnp.full((2, 1), 0.3), y, noise)
        assert bound < evidence


def test_gradients_are_finite_in_every_argument():
    def loss(p):
        kernel = kl.Matern(jnp.exp(p["length"]), jnp.exp(p["size"]), nu=2.5)
        return pg.bgplvm_elbo(
            kernel, p["Z"], p["mean"], jnp.exp(p["var"]), Y, jnp.exp(p["noise"])
        )

    p = {
        "length": jnp.zeros(2),
        "size": jnp.zeros(()),
        "Z": jr.normal(jr.key(0), (M, 2)),
        "mean": jr.normal(jr.key(1), (N, 2)),
        "var": jnp.full((N, 2), -2.0),
        "noise": jnp.full(P, -2.0),
    }
    for slope in jax.tree.leaves(jax.grad(loss)(p)):
        assert jnp.all(jnp.isfinite(slope)) and jnp.any(slope != 0)


def test_priors_are_drawn_once_and_many_coordinates_need_a_rule():
    kernel = pg.RBF()
    kernel.set_prior("lengthscale", dist.LogNormal(0.0, 0.3))
    var = jnp.full((N, 1), 0.1)
    with handlers.seed(rng_seed=0), handlers.trace() as trace:
        value = pg.bgplvm_elbo(kernel, Z, X_MEAN, var, Y, jnp.asarray(0.1))
    drawn = trace["RBF.lengthscale"]["value"]
    want = pg.bgplvm_elbo(kl.RBF(drawn), Z, X_MEAN, var, Y, jnp.asarray(0.1))
    assert jnp.allclose(value, want)

    wide = jnp.zeros((N, 4))
    with pytest.raises(ValueError, match="needs an integrator"):
        pg.bgplvm_elbo(kl.Matern(), wide[:3], wide, wide + 0.1, Y, jnp.asarray(0.1))


def test_mixed_dtypes_are_promoted():
    var = jnp.full((N, 1), 0.1)
    noise = jnp.asarray(0.1)
    want = pg.bgplvm_elbo(KERNEL, Z, X_MEAN, var, Y, noise, jitter=1e-6)
    mixed = pg.bgplvm_elbo(
        KERNEL, Z.astype(jnp.float32), X_MEAN, var, Y, noise, jitter=1e-6
    )
    assert jnp.allclose(mixed, want, rtol=1e-3)
