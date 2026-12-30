"""`WarpedGPPrior`, and OILMM built from the parts of a flow.

The references are dense: a multivariate normal on the pulled-back readings
plus the log-determinant written by hand.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro.distributions as dist
import pytest
from flowjax.bijections import (
    Affine,
    Chain,
    Exp,
    Householder,
    Permute,
    SoftPlus,
    TriangularAffine,
)
from numpyro import handlers
from pyrox_gp import (
    RBF,
    GPPrior,
    MultiOutputGPPrior,
    OILMMGPPrior,
    OILMMKernel,
    OrthogonalMixingGPPrior,
    SparseGPPrior,
    VecchiaGPPrior,
    WarpedGPPrior,
    gp_factor,
    mixing_from_rotation,
)


NOISE = jnp.asarray(0.1)
KEY = jr.PRNGKey(0)
X = jnp.sort(jr.uniform(KEY, (9, 1)), axis=0)
# every earlier reading as a neighbour, padded with -1
NEIGHBORS = jnp.where(jnp.arange(8) < jnp.arange(9)[:, None], jnp.arange(8), -1)
Z = jnp.sin(5.0 * X[:, 0]) + 0.1 * jr.normal(KEY, (9,))


def _kernels(num_latents: int) -> tuple[RBF, ...]:
    return tuple(
        RBF(pyrox_name=f"RBF_q{q}", init_lengthscale=0.2 + 0.3 * q)
        for q in range(num_latents)
    )


def _rotation(num_outputs: int) -> Chain:
    normals = jr.normal(jr.PRNGKey(7), (2, num_outputs))
    return Chain([Householder(normals[0]), Householder(normals[1])])


def _oilmm(num_outputs: int = 4, num_latents: int = 2) -> OILMMGPPrior:
    mixing = mixing_from_rotation(_rotation(num_outputs), num_latents)
    return OILMMGPPrior(OILMMKernel(_kernels(num_latents), mixing), X, jitter=1e-6)


def _outputs(num_outputs: int = 4) -> jax.Array:
    return jr.normal(jr.PRNGKey(3), (9, num_outputs))


def test_log_marginal_is_the_log_normal_density():
    prior = WarpedGPPrior(GPPrior(RBF(), X, jitter=1e-6), Exp())
    cov = RBF()(X, X) + (NOISE + 1e-6) * jnp.eye(9)
    expected = dist.MultivariateNormal(0.0, cov).log_prob(Z) - jnp.sum(Z)
    assert jnp.allclose(prior.log_marginal(jnp.exp(Z), NOISE), expected, rtol=1e-10)


def test_any_prior_goes_behind_the_warp():
    full = GPPrior(RBF(), X, jitter=1e-6)
    # with all the earlier readings as neighbours it is the exact GP
    vecchia = VecchiaGPPrior(RBF(), X, NEIGHBORS, jitter=1e-6)
    values = [
        WarpedGPPrior(prior, Exp()).log_marginal(jnp.exp(Z), NOISE)
        for prior in (full, vecchia)
    ]
    assert jnp.allclose(*values, rtol=1e-8)


def test_oilmm_from_a_flow_matches_the_dense_model():
    """Warp, rotation and slice: the density written as a flow, channel by channel."""
    oilmm, warp = _oilmm(), Affine(jnp.arange(4.0), jnp.array([0.5, 1.0, 2.0, 3.0]))
    warp = Chain([warp, SoftPlus((4,))])
    Y = jax.vmap(warp.transform)(_outputs())
    value = WarpedGPPrior(oilmm, warp).log_marginal(Y, NOISE)

    # data → base: undo the warp, undo the rotation, slice off the last P - Q
    base, log_det = jax.vmap(warp.inverse_and_log_det)(Y)
    channels = jax.vmap(_rotation(4).inverse)(base)
    gps = sum(
        GPPrior(kernel, X, jitter=1e-6).log_marginal(channels[:, q], NOISE)
        for q, kernel in enumerate(_kernels(2))
    )
    sliced = dist.Normal(0.0, jnp.sqrt(NOISE + 1e-6)).log_prob(channels[:, 2:])
    assert jnp.allclose(value, gps + sliced.sum() + log_det.sum(), rtol=1e-10)

    dense = MultiOutputGPPrior(oilmm.kernel, X, jitter=1e-6)
    expected = WarpedGPPrior(dense, warp).log_marginal(Y, NOISE)
    assert jnp.allclose(value, expected, rtol=1e-9)


def test_mask_equals_dropping_the_readings():
    mask = jnp.arange(9) % 3 != 1
    y = jnp.where(mask, jnp.exp(Z), jnp.nan)
    prior = WarpedGPPrior(GPPrior(RBF(), X, jitter=1e-6), Exp())
    short = WarpedGPPrior(GPPrior(RBF(), X[mask], jitter=1e-6), Exp())
    value, grad = jax.value_and_grad(
        lambda noise: prior.log_marginal(y, noise, mask=mask)
    )(NOISE)
    assert jnp.allclose(value, short.log_marginal(y[mask], NOISE), rtol=1e-10)
    assert jnp.isfinite(grad)
    got = prior.condition(y, NOISE, mask=mask).predict(X)
    want = short.condition(y[mask], NOISE).predict(X)
    assert jnp.allclose(jnp.stack(got), jnp.stack(want), rtol=1e-8)


def test_mask_with_one_warp_per_output():
    mask = jr.bernoulli(KEY, 0.7, (9, 4))
    scales = jnp.array([0.5, 1.0, 2.0, 3.0])
    warp = Affine(jnp.ones(4), scales)
    base = _outputs()
    Y = jnp.where(mask, jax.vmap(warp.transform)(base), jnp.nan)
    dense = MultiOutputGPPrior(_oilmm().kernel, X, jitter=1e-6)
    log_det = -jnp.sum(jnp.where(mask, jnp.log(scales), 0.0))
    assert jnp.allclose(
        WarpedGPPrior(dense, warp).log_marginal(Y, NOISE, mask=mask),
        dense.log_marginal(base, NOISE, mask=mask) + log_det,
        rtol=1e-10,
    )


def test_predictions_are_those_of_a_log_normal():
    base = GPPrior(RBF(), X, jitter=1e-6)
    posterior = WarpedGPPrior(base, Exp()).condition(jnp.exp(Z), NOISE)
    mean, var = base.condition(Z, NOISE).predict(X, include_noise=True)
    got_mean, got_var = posterior.predict(X, include_noise=True)
    # closed forms of the log-normal; 32 nodes are exact here to 1e-10
    assert jnp.allclose(got_mean, jnp.exp(mean + var / 2), rtol=1e-8)
    assert jnp.allclose(got_var, jnp.expm1(var) * jnp.exp(2 * mean + var), rtol=1e-8)
    lower, upper = posterior.interval(X, level=0.95, include_noise=True)
    assert jnp.allclose(lower, jnp.exp(mean - 1.959963985 * jnp.sqrt(var)), rtol=1e-7)
    assert jnp.allclose(upper, jnp.exp(mean + 1.959963985 * jnp.sqrt(var)), rtol=1e-7)
    assert jnp.allclose(posterior.median(X), jnp.exp(mean), rtol=1e-12)


def test_a_decreasing_warp_keeps_the_interval_in_order():
    # Affine keeps its scale positive unless the leaf is replaced
    warp = eqx.tree_at(lambda affine: affine.scale, Affine(), jnp.asarray(-2.0))
    posterior = WarpedGPPrior(GPPrior(RBF(), X), warp).condition(-Z, NOISE)
    lower, upper = posterior.interval(X)
    assert jnp.all(lower < upper)


def test_samples_are_the_base_samples_warped():
    base = GPPrior(RBF(), X)
    draws = WarpedGPPrior(base, Exp()).condition(jnp.exp(Z), NOISE)
    want = jnp.exp(base.condition(Z, NOISE).sample(KEY, X, 3, joint=True))
    assert jnp.allclose(draws.sample(KEY, X, 3, joint=True), want, rtol=1e-10)


@pytest.mark.slow
def test_a_mask_does_not_change_the_gradient_of_a_warp_inverted_by_bisection():
    gauss_flows_maps = pytest.importorskip("gauss_flows_maps")
    warp = gauss_flows_maps.bijections.MixtureGaussianCDF(4, (4,))
    Y, everything = 0.5 * _outputs(), jnp.ones((9, 4), dtype=bool)
    dense = MultiOutputGPPrior(_oilmm().kernel, X, jitter=1e-6)

    def value(warp, mask):
        return WarpedGPPrior(dense, warp).log_marginal(Y, NOISE, mask=mask)

    plain = eqx.filter_grad(value)(warp, None)
    masked = eqx.filter_grad(value)(warp, everything)
    for a, b in zip(jax.tree.leaves(plain), jax.tree.leaves(masked), strict=True):
        assert jnp.allclose(a, b, rtol=1e-6, atol=1e-8)


def test_a_prior_with_its_own_mask_ignores_the_padding():
    pyrox_ssm = pytest.importorskip("pyrox_ssm")
    times = jnp.stack([X[:, 0], X[:, 0]])
    mask = jnp.ones((2, 9), dtype=bool).at[1, 6:].set(False)
    kernel = pyrox_ssm.MaternSDE(1.0, 0.5, order=1)
    prior = pyrox_ssm.MarkovGPSitesPrior(kernel, times, mask=mask)
    readings = jnp.exp(jnp.stack([Z, Z]))
    values = [
        WarpedGPPrior(prior, Exp()).log_marginal(jnp.where(mask, readings, pad), NOISE)
        for pad in (1.0, 0.0, jnp.nan)
    ]
    assert jnp.isfinite(values[0])
    assert jnp.allclose(jnp.stack(values), values[0], rtol=1e-12)


def test_float32_stays_float32():
    x, z = X.astype(jnp.float32), Z.astype(jnp.float32)
    noise = jnp.asarray(0.1, jnp.float32)
    posterior = WarpedGPPrior(GPPrior(RBF(), x), Exp()).condition(jnp.exp(z), noise)
    assert posterior.interval(x)[0].dtype == jnp.float32
    normal = jnp.ones(3, dtype=jnp.float32)
    assert mixing_from_rotation(Householder(normal), 2).dtype == jnp.float32


@pytest.mark.parametrize(
    "warp",
    [
        # unit row sums and log-determinant zero, which a weaker check lets through
        Permute(jnp.array([2, 0, 1, 3])),
        TriangularAffine(
            jnp.zeros(4), jnp.eye(4).at[2, :2].set(jnp.array([1.0, -1.0]))
        ),
    ],
)
def test_volume_preserving_mixing_is_caught(warp):
    posterior = WarpedGPPrior(_oilmm(), warp).condition(_outputs(), NOISE)
    with pytest.raises(Exception, match="mixes the outputs"):
        posterior.predict(X)


def test_a_warp_that_mixes_outputs_gives_a_density_and_draws_only():
    warp = TriangularAffine(jnp.zeros(4), jnp.tril(jnp.ones((4, 4))))
    prior = WarpedGPPrior(_oilmm(), warp)
    Y = _outputs()
    assert jnp.isfinite(prior.log_marginal(Y, NOISE))
    posterior = prior.condition(Y, NOISE)
    assert posterior.sample(KEY, X, 2, joint=True).shape == (2, 9, 4)
    with pytest.raises(Exception, match="mixes the outputs"):
        posterior.predict(X)
    with pytest.raises(Exception, match="mixes the outputs"):
        jax.jit(lambda x: posterior.interval(x))(X)


def test_shapes_that_do_not_fit_are_refused():
    with pytest.raises(ValueError, match="event shape"):
        WarpedGPPrior(_oilmm(), Exp((2, 2)))
    with pytest.raises(ValueError, match="event shape"):
        WarpedGPPrior(_oilmm(), Exp((3,))).log_marginal(_outputs(), NOISE)
    with pytest.raises(ValueError, match="exceeds"):
        mixing_from_rotation(_rotation(3), 4)


def test_factors_take_a_warped_prior():
    def model():
        gp_factor("y", WarpedGPPrior(GPPrior(RBF(), X), Exp()), jnp.exp(Z), NOISE)
        warped = WarpedGPPrior(_oilmm(), Exp((4,)))
        gp_factor("Y", warped, jnp.exp(_outputs()), NOISE)

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    want = {"y", "Y"} | {
        f"{scope}.{name}"
        for scope in ("RBF", "RBF_q0", "RBF_q1")
        for name in ("lengthscale", "variance")
    }
    assert set(trace) == want


def test_a_mask_goes_through_the_warp_to_the_prior():
    """Radiances with gaps, on a log scale: the prior inside decides on the mask."""
    y, seen = jnp.exp(Z), jnp.arange(len(Z)) != 2
    kernel = kl.RBF(lengthscale=0.5)

    def factor(prior):
        model = lambda: gp_factor("y", WarpedGPPrior(prior, Exp()), y, NOISE, mask=seen)
        return handlers.trace(model).get_trace()["y"]["fn"].log_factor

    prior = GPPrior(kernel, X)
    want = WarpedGPPrior(prior, Exp()).log_marginal(y, NOISE, mask=seen)
    assert factor(prior) == want
    nearest = VecchiaGPPrior(kernel, X, NEIGHBORS)
    with pytest.raises(ValueError, match="log_marginal of a VecchiaGPPrior"):
        factor(nearest)
    mixed = OrthogonalMixingGPPrior((nearest,), jnp.eye(2)[:, :1])
    with pytest.raises(ValueError, match="log_marginal of a VecchiaGPPrior"):
        gp_factor("Y", mixed, y[:, None] * jnp.ones(2), NOISE, mask=seen)


def test_a_prior_with_no_evidence_is_refused():
    with pytest.raises(TypeError, match="SparseGPPrior has not"):
        gp_factor("y", SparseGPPrior(kl.RBF(), X[::2]), Z, NOISE)


def test_a_bijection_also_warps_the_inputs():
    """A flow layer as an input warp, through kernellib, with no new code here."""
    warp = Chain([Affine(jnp.array([0.5]), jnp.array([2.0])), Exp((1,))])
    plain = GPPrior(RBF(), jnp.exp(0.5 + 2.0 * X), jitter=1e-6)
    lifted = GPPrior(kl.Warped(RBF(), warp.transform), X, jitter=1e-6)
    assert jnp.allclose(
        lifted.log_marginal(Z, NOISE), plain.log_marginal(Z, NOISE), rtol=1e-10
    )
