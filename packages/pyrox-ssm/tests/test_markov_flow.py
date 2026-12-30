"""Tests for the Normalizing Kalman Filter model surface.

Load-bearing facts pinned here: ``warp=None`` reduces *exactly* to a
direct ``gaussx_infer.kalman_filter`` call (the test that catches a mis-wired
warp default); the warped marginal equals both ``gauss_flows_models``'
``normalizing_kalman_filter`` density and the dense ``(TM, TM)`` joint
change-of-variables; masking agrees with the exact marginal over
observed entries; the NumPyro/factor/EnsembleMAP integration works with
no flow dependencies; and ``predict`` returns the quadrature pushforward
``E[G(z)]`` rather than ``G(E[z])``.

The tests that build a gauss_flows warp skip when ``gauss_flows_maps`` is absent.

The 1e-13 agreements against dense references need float64 to be on
*before* ``gaussx`` is first imported, since its Gaussian log-density
constant is evaluated at import time; the root ``conftest.py`` is what
guarantees that, and setting the flag here would be too late whenever
another module is collected first.
"""

from __future__ import annotations

import sys

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoNormal
from pyrox_gauss import LGSSM, MaskedLGSSM
from pyrox_ssm import markov_gp_factor
from pyrox_ssm.flows import (
    ConditionedNormalizingKalman,
    NormalizingKalmanPrior,
)


T, M = 8, 2


def _base(T: int = T, M: int = M) -> LGSSM:
    """A small, well-conditioned LGSSM with non-diagonal H."""
    A = 0.85 * jnp.eye(M) + 0.05
    H = jnp.eye(M) + 0.1
    Q = 0.15 * jnp.eye(M)
    R = 0.2 * jnp.eye(M)
    return LGSSM(A, H, Q, R, jnp.zeros(M), jnp.eye(M), n_steps=T)


def _exp_warp(m: int = M):
    """A non-affine elementwise warp (requires the flows extra)."""
    pytest.importorskip("gauss_flows_maps")
    from flowjax.bijections import Exp

    return Exp(shape=(m,))


def _dense_joint_moments(base: LGSSM):
    """Dense ``(TM,)`` mean and ``(TM, TM)`` covariance of the base."""
    A, H, Q, R = base.A, base.H, base.Q, base.R
    n_steps, n_channels = base.event_shape
    means, covs = [], []
    m, P = base.m0, base.P0
    for _ in range(n_steps):
        m = A @ m
        P = A @ P @ A.T + Q
        means.append(H @ m)
        covs.append(P)
    mu = jnp.concatenate(means)  # (TM,)
    sigma = jnp.zeros((n_steps * n_channels, n_steps * n_channels))
    for s in range(n_steps):
        for t in range(s, n_steps):
            # Cov(x_s, x_t) = P_s (A^{t-s})^T for t >= s.
            cross = covs[s] @ jnp.linalg.matrix_power(A, t - s).T
            block = H @ cross @ H.T + (R if s == t else 0.0)
            rows = slice(s * n_channels, (s + 1) * n_channels)
            cols = slice(t * n_channels, (t + 1) * n_channels)
            sigma = sigma.at[rows, cols].set(block)
            if t != s:
                sigma = sigma.at[cols, rows].set(block.T)
    return mu, sigma


def _dense_log_marginal(base, y, warp=None, mask=None):
    """Dense joint change-of-variables reference for ``log_marginal``.

    Inverse-warps ``y`` per step, scores the flattened series under the
    dense ``(TM, TM)`` Gaussian joint (restricted to observed entries
    when ``mask`` is given), and adds the per-entry inverse log-dets of
    the observed entries.
    """
    if warp is None:
        z = y
        log_det = jnp.zeros(y.shape)
    else:
        z = jax.vmap(warp.inverse)(y)

        def per_entry_log_det(y_t):
            # Elementwise warp: J is diagonal, so J @ 1 = diag(J).
            _, diag = jax.jvp(warp.inverse, (y_t,), (jnp.ones_like(y_t),))
            return jnp.log(jnp.abs(diag))

        log_det = jax.vmap(per_entry_log_det)(y)  # (T, M)
    keep = (
        jnp.ones(y.size, dtype=bool) if mask is None else jnp.asarray(mask).reshape(-1)
    )
    idx = jnp.nonzero(keep)[0]
    mu, sigma = _dense_joint_moments(base)
    gauss = dist.MultivariateNormal(mu[idx], covariance_matrix=sigma[jnp.ix_(idx, idx)])
    return gauss.log_prob(z.reshape(-1)[idx]) + jnp.sum(log_det.reshape(-1)[idx])


# --- exact reduction ----------------------------------------------------


def test_warp_none_reduces_to_direct_kalman_filter():
    """``warp=None`` must equal a direct ``gaussx_infer.kalman_filter`` call
    exactly — this is the test that catches a mis-wired warp default."""
    base = _base()

    def mean_fn(times):
        return 0.3 * jnp.stack([times, -times], axis=-1)

    prior = NormalizingKalmanPrior(base, mean_fn=mean_fn)
    y = base.sample(jr.key(0)) + mean_fn(jnp.arange(T, dtype=jnp.float64))

    direct = gaussx_infer.kalman_filter(
        base.A,
        base.H,
        base.Q,
        base.R,
        y - mean_fn(jnp.arange(T, dtype=jnp.float64)),
        base.m0,
        base.P0,
    ).log_likelihood
    assert prior.log_marginal(y) == direct


def test_warp_none_log_marginal_matches_dense_joint():
    """Unwarped marginal equals the dense ``(TM, TM)`` joint density."""
    base = _base()
    y = base.sample(jr.key(1))
    got = NormalizingKalmanPrior(base).log_marginal(y)
    want = _dense_log_marginal(base, y)
    assert jnp.abs(got - want) < 1e-13


# --- warped marginal ----------------------------------------------------


def test_log_marginal_matches_gauss_flows_nkf():
    """Warped marginal equals ``gauss_flows_models``' normalizing Kalman filter."""
    filters = pytest.importorskip("gauss_flows_models.filters")
    pyrox_flows = pytest.importorskip("pyrox_flows")
    base = _base()
    warp = _exp_warp()
    nkf = filters.normalizing_kalman_filter(pyrox_flows.NumpyroBase(dist=base), warp)
    y = nkf.sample(jr.key(2))
    got = NormalizingKalmanPrior(base, warp=warp).log_marginal(y)
    assert jnp.abs(got - nkf.log_prob(y)) < 1e-13


def test_log_marginal_matches_dense_joint_change_of_variables():
    """Warped marginal equals the dense joint change-of-variables:
    ``KF(G^{-1}(y)) + sum log-det`` is exact, not an approximation."""
    pytest.importorskip("gauss_flows_maps")
    base = _base()
    warp = _exp_warp()
    z = base.sample(jr.key(3))
    y = jax.vmap(warp.transform)(z)
    got = NormalizingKalmanPrior(base, warp=warp).log_marginal(y)
    want = _dense_log_marginal(base, y, warp=warp)
    assert jnp.abs(got - want) < 1e-13


# --- masking ------------------------------------------------------------


def test_masked_log_marginal_matches_dense_marginal_unwarped():
    """Unwarped: a ``(T, M)`` mask gives the exact marginal over the
    observed entries, and masked entries are never read (NaN-safe)."""
    base = _base()
    y = base.sample(jr.key(4))
    mask = jr.bernoulli(jr.key(5), 0.7, (T, M)).at[0, 0].set(True)
    y_nan = jnp.where(mask, y, jnp.nan)
    got = NormalizingKalmanPrior(base).log_marginal(y_nan, mask)
    want = _dense_log_marginal(base, y, mask=mask)
    assert jnp.abs(got - want) < 1e-13


def test_masked_log_marginal_matches_dense_marginal_warped():
    """Warped: mask agrees with the dense marginal over observed entries
    — the log-det is summed over observed channels only."""
    pytest.importorskip("gauss_flows_maps")
    base = _base()
    warp = _exp_warp()
    y = jax.vmap(warp.transform)(base.sample(jr.key(6)))
    mask = jr.bernoulli(jr.key(7), 0.7, (T, M)).at[0, 0].set(True)
    prior = NormalizingKalmanPrior(base, warp=warp)
    y_nan = jnp.where(mask, y, jnp.nan)
    got = prior.log_marginal(y_nan, mask)
    want = _dense_log_marginal(base, y, warp=warp, mask=mask)
    assert jnp.abs(got - want) < 1e-13

    # A MaskedLGSSM base contributes its own mask when none is passed.
    masked_base = MaskedLGSSM(
        base.A, base.H, base.Q, base.R, base.m0, base.P0, T, obs_mask=mask
    )
    via_base = NormalizingKalmanPrior(masked_base, warp=warp).log_marginal(y_nan)
    assert jnp.abs(via_base - got) < 1e-13


# --- NumPyro integration ------------------------------------------------


def _model(y):
    n_steps, n_channels = y.shape
    log_q = numpyro.sample(
        "log_q", dist.Normal(0.0, 1.0).expand([n_channels]).to_event(1)
    )
    log_r = numpyro.sample(
        "log_r", dist.Normal(0.0, 1.0).expand([n_channels]).to_event(1)
    )
    base = LGSSM(
        0.85 * jnp.eye(n_channels),
        jnp.eye(n_channels),
        jnp.diag(jnp.exp(jnp.asarray(log_q))),
        jnp.diag(jnp.exp(jnp.asarray(log_r))),
        jnp.zeros(n_channels),
        jnp.eye(n_channels),
        n_steps=n_steps,
    )
    markov_gp_factor("nkf", NormalizingKalmanPrior(base), y)


def test_the_old_factor_name_warns_and_is_the_shared_one():
    with pytest.warns(DeprecationWarning, match="use pyrox_ssm.markov_gp_factor"):
        from pyrox_ssm.flows import normalizing_kalman_factor
    assert normalizing_kalman_factor is markov_gp_factor


def test_numpyro_trace_sites_and_svi_loss_decreases():
    """The example model exposes the expected sample sites plus one
    factor site, and 50 SVI steps decrease the loss."""
    y = _base().sample(jr.key(8))
    trace = numpyro.handlers.trace(numpyro.handlers.seed(_model, jr.key(0))).get_trace(
        y
    )
    assert trace["log_q"]["type"] == "sample"
    assert trace["log_r"]["type"] == "sample"
    # numpyro implements factor as a unit-Uniform sample site carrying
    # the factor value through ``log_density``.
    factor_sites = [
        name
        for name, site in trace.items()
        if site["type"] == "sample" and name not in ("log_q", "log_r")
    ]
    assert factor_sites == ["nkf"]

    svi = SVI(_model, AutoNormal(_model), numpyro.optim.Adam(0.05), Trace_ELBO())
    result = svi.run(jr.key(9), 50, y, progress_bar=False)
    assert jnp.all(jnp.isfinite(result.losses))
    assert result.losses[-10:].mean() < result.losses[:10].mean()


def test_ensemble_map_over_seeds_is_finite():
    """``EnsembleMAP`` with 4 members fits the collapsed marginal and
    returns finite parameters — the ensembling path the issue unlocks."""
    optax = pytest.importorskip("optax")
    from pyrox.inference import EnsembleMAP

    y = _base().sample(jr.key(10))

    def log_joint(params, x_batch, y_batch):
        del x_batch
        base = LGSSM(
            0.85 * jnp.eye(M),
            jnp.eye(M),
            jnp.diag(jnp.exp(params[:M])),
            jnp.diag(jnp.exp(params[M:])),
            jnp.zeros(M),
            jnp.eye(M),
            n_steps=T,
        )
        loglik = NormalizingKalmanPrior(base).log_marginal(y_batch)
        logprior = dist.Normal(0.0, 1.0).log_prob(params).sum()
        return loglik, logprior

    runner = EnsembleMAP(
        log_joint=log_joint,
        init_fn=lambda key: 0.1 * jr.normal(key, (2 * M,)),
        optimizer=optax.adam(5e-2),
        ensemble_size=4,
    )
    result = runner.run(jr.key(11), 50, y, y)
    assert result.params.shape == (4, 2 * M)
    assert jnp.all(jnp.isfinite(result.params))
    assert jnp.all(jnp.isfinite(result.losses))


# --- predict ------------------------------------------------------------


def _rts_reference(base, z):
    """Warped-space observation moments straight from gaussx."""
    state = gaussx_infer.kalman_filter(
        base.A, base.H, base.Q, base.R, z, base.m0, base.P0
    )
    m_smooth, P_smooth = gaussx_infer.rts_smoother(state, base.A)
    mz = m_smooth @ base.H.T
    vz = jax.vmap(lambda P: jnp.diag(base.H @ P @ base.H.T))(P_smooth) + jnp.diag(
        base.R
    )
    return mz, vz


def test_predict_identity_warp_equals_rts_moments():
    """An identity warp reproduces the RTS smoother moments exactly —
    the quadrature pushforward of the identity is the identity."""
    pytest.importorskip("gauss_flows_maps")
    from flowjax.bijections import Identity

    base = _base()
    y = base.sample(jr.key(12))
    mz, vz = _rts_reference(base, y)

    mean_none, var_none = NormalizingKalmanPrior(base).condition(y).predict()
    assert jnp.max(jnp.abs(mean_none - mz)) < 1e-13
    assert jnp.max(jnp.abs(var_none - vz)) < 1e-13

    prior = NormalizingKalmanPrior(base, warp=Identity(shape=(M,)))
    mean_id, var_id = prior.condition(y).predict()
    assert jnp.max(jnp.abs(mean_id - mz)) < 1e-12
    assert jnp.max(jnp.abs(var_id - vz)) < 1e-12


def test_predict_is_pushforward_mean_not_warp_of_mean():
    """``predict`` returns ``E[G(z)]``, not ``G(E[z])``: the two differ
    for a non-affine warp, and quadrature matches Monte Carlo."""
    pytest.importorskip("gauss_flows_maps")
    base = _base()
    warp = _exp_warp()
    y = jax.vmap(warp.transform)(base.sample(jr.key(13)))
    prior = NormalizingKalmanPrior(base, warp=warp)

    mean, var = prior.condition(y).predict()
    mz, vz = _rts_reference(base, jax.vmap(warp.inverse)(y))
    warp_of_mean = jax.vmap(warp.transform)(mz)

    # E[G(z)] > G(E[z]) strictly for the convex exp warp.
    assert jnp.all(mean > warp_of_mean)

    # Monte-Carlo pushforward of the same warped-space moments.
    n_samples = 400_000
    eps = jr.normal(jr.key(14), (n_samples, T, M))
    samples = jax.vmap(jax.vmap(warp.transform))(mz + jnp.sqrt(vz) * eps)
    mc_mean = samples.mean(axis=0)
    mc_se = samples.std(axis=0) / jnp.sqrt(n_samples)
    assert jnp.all(jnp.abs(mean - mc_mean) < 6.0 * mc_se)
    assert jnp.all(var > 0)


# --- optional dependency boundary --------------------------------------


def test_a_flowjax_warp_works_without_gauss_flows(monkeypatch):
    """Any flowjax bijection is a warp; ``gauss_flows`` is not imported."""
    from flowjax.bijections import Affine

    warp = Affine(loc=jnp.zeros(M), scale=jnp.ones(M))
    base = _base()
    y = base.sample(jr.key(15))

    for name in ("gauss_flows_maps", "gauss_flows_models"):
        for loaded in [n for n in sys.modules if n.split(".")[0] == name]:
            monkeypatch.delitem(sys.modules, loaded)
        monkeypatch.setitem(sys.modules, name, None)

    prior = NormalizingKalmanPrior(base, warp=warp)
    want = NormalizingKalmanPrior(base).log_marginal(y)
    assert jnp.abs(prior.log_marginal(y) - want) < 1e-12
    mask = jnp.ones((T, M), dtype=bool).at[2, 1].set(False)
    want = NormalizingKalmanPrior(base).log_marginal(y, mask)
    assert jnp.abs(prior.log_marginal(y, mask) - want) < 1e-12
    mean, var = prior.condition(y).predict(n_ahead=2)
    assert mean.shape == (T + 2, M)
    assert jnp.all(jnp.isfinite(mean)) and jnp.all(jnp.isfinite(var))


# --- input validation ---------------------------------------------------


def test_mismatched_shapes_raise_instead_of_broadcasting():
    """A ``(T, 1)`` series against an ``(T, M)`` base must raise.

    Left to broadcasting, ``y - mean_grid`` replicates the single
    observed channel across all ``M`` and returns a finite likelihood for
    data the caller never supplied.
    """
    base = _base()
    prior = NormalizingKalmanPrior(base)
    y = base.sample(jr.key(16))

    with pytest.raises(ValueError, match=r"y has shape \(8, 1\)"):
        prior.log_marginal(y[:, :1])
    with pytest.raises(ValueError, match=r"y has shape \(4, 2\)"):
        prior.log_marginal(y[:4])
    with pytest.raises(ValueError, match=r"y has shape \(8, 1\)"):
        prior.condition(y[:, :1])
    with pytest.raises(ValueError, match=r"mask has shape"):
        prior.log_marginal(y, jnp.ones((T, M + 1), dtype=bool))


def test_predict_rejects_channel_mixing_warps():
    """``predict`` refuses a warp whose Jacobian is not diagonal.

    The per-channel Gauss-Hermite rule integrates each output against
    its own channel's marginal, which is the wrong integral when an
    output depends on the whole vector. ``log_marginal`` is exact for
    the same warp on an unmasked base and must keep working.
    """
    pytest.importorskip("gauss_flows_maps")
    from flowjax.bijections import TriangularAffine

    base = _base()
    # Lower-triangular arr => a triangular, and hence non-diagonal,
    # Jacobian: output channel 1 depends on input channel 0.
    mixing = TriangularAffine(jnp.zeros(M), jnp.array([[1.0, 0.0], [0.7, 1.0]]))
    prior = NormalizingKalmanPrior(base, warp=mixing)
    y = jax.vmap(mixing.transform)(base.sample(jr.key(17)))

    # log_marginal stays exact for the same warp on an unmasked base —
    # only predict is restricted. A unit-diagonal triangular map has
    # log|det J| = sum(log|diag|) = 0, so the reference is just the
    # unwarped marginal of the inverse-warped series. (_dense_log_marginal
    # takes the log-det per entry, which assumes a diagonal Jacobian, so
    # it cannot score this warp itself.)
    log_det = jnp.linalg.slogdet(jax.jacfwd(mixing.inverse)(y[0]))[1]
    assert jnp.abs(log_det) < 1e-13
    got = prior.log_marginal(y)
    want = _dense_log_marginal(base, jax.vmap(mixing.inverse)(y))
    assert jnp.abs(got - want) < 1e-13

    with pytest.raises(RuntimeError, match="mixes the outputs"):
        prior.condition(y).predict()
    with pytest.raises(RuntimeError, match="mixes the outputs"):
        prior.log_marginal(y, jnp.ones((T, M), dtype=bool))

    # An elementwise warp of the same event shape is still accepted.
    warp = _exp_warp()
    mean, var = (
        NormalizingKalmanPrior(base, warp=warp)
        .condition(jax.vmap(warp.transform)(base.sample(jr.key(18))))
        .predict()
    )
    assert jnp.all(jnp.isfinite(mean)) and jnp.all(var >= 0.0)


def test_predict_variances_are_non_negative():
    """Centred quadrature variances are sums of squares, so ``sqrt`` is safe."""
    pytest.importorskip("gauss_flows_maps")
    base = _base()
    # Near-zero process and observation noise => concentrated marginals.
    tiny = LGSSM(
        base.A,
        base.H,
        1e-30 * jnp.eye(M),
        1e-30 * jnp.eye(M),
        jnp.zeros(M),
        1e-30 * jnp.eye(M),
        n_steps=T,
    )
    warp = _exp_warp()
    y = jax.vmap(warp.transform)(base.sample(jr.key(19)))
    _, var = NormalizingKalmanPrior(tiny, warp=warp).condition(y).predict()
    assert jnp.all(var >= 0.0)
    assert jnp.all(jnp.isfinite(jnp.sqrt(var)))


def _float32(tree):
    """``tree`` with every inexact array in float32."""
    return jax.tree.map(
        lambda a: a.astype(jnp.float32) if eqx.is_inexact_array(a) else a, tree
    )


def test_predict_keeps_the_variance_of_a_large_offset_warp_in_float32():
    """A raw ``E[G²] - E[G]²`` cannot resolve this: at a 1e4 offset float32
    spaces ``E[G²] ≈ 1e8`` about 8 apart, far coarser than the unit variance."""
    pytest.importorskip("gauss_flows_maps")
    from flowjax.bijections import Affine

    base = _float32(_base())
    offset = jnp.full(M, 1e4, dtype=jnp.float32)
    # flowjax builds its scale parameter in the default dtype, so cast the warp.
    warp = _float32(Affine(loc=offset, scale=jnp.ones(M)))
    z = jnp.asarray(base.sample(jr.key(23)), dtype=jnp.float32)
    # The warp shifts by the offset alone, so the variance is the unwarped one.
    _, expected = NormalizingKalmanPrior(base).condition(z).predict()
    _, var = NormalizingKalmanPrior(base, warp=warp).condition(z + offset).predict()
    assert var.dtype == jnp.float32
    assert jnp.allclose(var, expected, rtol=2e-2, atol=0.0)


def test_predict_returns_the_input_dtype():
    base = _float32(_base())
    warp = _exp_warp()
    z = jnp.asarray(base.sample(jr.key(29)), dtype=jnp.float32)
    y = jax.vmap(warp.transform)(z)
    assert y.dtype == jnp.float32
    mean, var = NormalizingKalmanPrior(base, warp=warp).condition(y).predict()
    assert mean.dtype == var.dtype == jnp.float32


@pytest.mark.parametrize("order", [0, 1, 512])
def test_predict_rejects_an_order_out_of_range(order):
    base = _base()
    warp = _exp_warp()
    y = jax.vmap(warp.transform)(base.sample(jr.key(31)))
    with pytest.raises(ValueError, match="order must be in"):
        NormalizingKalmanPrior(base, warp=warp).condition(y).predict(order=order)


# --- condition: one filter pass, several predictions ---------------------


def test_condition_holds_the_smoothed_moments_and_the_last_filtered_state():
    base = _base()
    y = base.sample(jr.key(40))
    cond = NormalizingKalmanPrior(base).condition(y)
    assert isinstance(cond, ConditionedNormalizingKalman)
    state = gaussx_infer.kalman_filter(
        base.A, base.H, base.Q, base.R, y, base.m0, base.P0, mask=None
    )
    m_smooth, P_smooth = gaussx_infer.rts_smoother(state, base.A)
    assert jnp.array_equal(cond.smoothed_means, m_smooth)
    assert jnp.array_equal(cond.smoothed_covs, P_smooth)
    assert jnp.array_equal(cond.last_filtered_mean, state.filtered_means[-1])
    assert jnp.array_equal(cond.last_filtered_cov, state.filtered_covs[-1])


def test_a_forecast_extends_the_in_sample_prediction_from_one_condition():
    """The first T rows of a forecast are the in-sample prediction."""
    base = _base()
    warp = _exp_warp()
    y = jax.vmap(warp.transform)(base.sample(jr.key(41)))
    cond = NormalizingKalmanPrior(base, warp=warp).condition(y)
    mean, var = cond.predict()
    mean_ahead, var_ahead = cond.predict(n_ahead=4)
    assert mean_ahead.shape == (T + 4, M)
    # The same smoothed moments; the longer grid only changes how the matrix
    # products are vectorised, which moves the last bit (~1e-15 here).
    assert jnp.allclose(mean_ahead[:T], mean, rtol=1e-12, atol=1e-14)
    assert jnp.allclose(var_ahead[:T], var, rtol=1e-12, atol=1e-14)


def test_masked_condition_zeroes_the_unobserved_entries():
    base = _base()
    y = base.sample(jr.key(42))
    mask = jnp.ones((T, M), dtype=bool).at[3, 1].set(False)
    cond = NormalizingKalmanPrior(base).condition(jnp.where(mask, y, jnp.nan), mask)
    assert cond.mask is not None and jnp.array_equal(cond.mask, mask)
    assert cond.y[3, 1] == 0.0 and jnp.all(jnp.isfinite(cond.y))


@pytest.mark.parametrize("n_ahead", [0, 3])
def test_the_deprecated_prior_predict_warns_and_equals_condition_predict(n_ahead):
    base = _base()
    y = base.sample(jr.key(43))
    prior = NormalizingKalmanPrior(base)
    with pytest.warns(DeprecationWarning, match=r"condition\(y, mask\)\.predict"):
        mean_old, var_old = prior.predict(y, n_ahead=n_ahead)
    mean, var = prior.condition(y).predict(n_ahead=n_ahead)
    assert jnp.array_equal(mean_old, mean) and jnp.array_equal(var_old, var)


@pytest.mark.slow
@pytest.mark.parametrize("numerical", ["inverse", "transform"])
def test_masked_gradients_of_a_warp_found_by_bisection(numerical):
    """The gradients match finite differences whichever direction is numerical."""
    gauss_flows_maps = pytest.importorskip("gauss_flows_maps")
    from flowjax.bijections import Invert

    warp = gauss_flows_maps.bijections.MixtureGaussianCDF(3, (M,))
    warp = warp if numerical == "inverse" else Invert(warp)
    base = _base()
    # 0.3 times a draw keeps G(z) away from the ends of a CDF's range
    y = jax.vmap(warp.transform)(0.3 * base.sample(jr.key(30)))
    mask = jnp.ones((T, M), dtype=bool).at[2, 1].set(False).at[5].set(False)
    params, static = eqx.partition(warp, eqx.is_inexact_array)
    flat, unravel = jax.flatten_util.ravel_pytree((params, y))

    def value(v):
        params, y = unravel(v)
        prior = NormalizingKalmanPrior(base, warp=eqx.combine(params, static))
        return prior.log_marginal(y, mask)

    direction = jr.normal(jr.key(31), flat.shape)
    step = 1e-5
    want = (value(flat + step * direction) - value(flat - step * direction)) / (
        2 * step
    )
    got = jnp.vdot(jax.grad(value)(flat), direction)
    # the central difference is off by O(step²), the bisection by about 1e-9/step
    assert jnp.allclose(got, want, rtol=1e-4, atol=1e-4)


def test_a_reading_outside_the_range_of_the_warp_has_zero_density():
    from flowjax.bijections import Exp, Vmap

    prior = NormalizingKalmanPrior(_base(), warp=Vmap(Exp(), axis_size=M))
    y = jnp.ones((T, M)).at[1, 0].set(-1.0)
    assert prior.log_marginal(y) == -jnp.inf
    assert prior.log_marginal(y, jnp.ones((T, M), dtype=bool)) == -jnp.inf
    # a missing reading may hold anything
    assert jnp.isfinite(prior.log_marginal(y, y > 0.0))
