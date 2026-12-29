"""`Index` (which field a reading is of) and `SpectralMixture` (rhythms)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro
import numpyro.distributions as dist
import optax
import pyrox_gp as px
import pytest
from numpyro import handlers
from numpyro.infer import MCMC, NUTS, SVI, Trace_ELBO
from numpyro.infer.autoguide import AutoDelta
from pyrox._core import call_context


def _labelled(index, place, columns=(1,)):
    return kl.ActiveDims(index, (0,)) * kl.ActiveDims(place, columns)


def _rows(*places):
    """Stack the places of each field under a column of labels."""
    return jnp.concatenate(
        [
            jnp.column_stack([jnp.full(X.shape[0], float(p)), X])
            for p, X in enumerate(places)
        ]
    )


# --- Index --------------------------------------------------------------------


def test_index_at_shared_places_equals_the_multi_output_prior():
    X, X_new = jnp.linspace(0.0, 4.0, 8)[:, None], jnp.linspace(0.3, 5.0, 5)[:, None]
    Y = jr.normal(jr.key(0), (8, 3))
    noise = jnp.array([0.1, 0.3, 0.2])
    index = px.Index(num_outputs=3, rank=2)
    icm = px.ICMKernel(
        kl.RBF(), index.get_param("weights"), index.get_param("diagonal")
    )
    assert jnp.allclose(icm.coregionalization_matrix(), index.covariance())
    prior = px.GPPrior(_labelled(index, kl.RBF()), _rows(X, X, X), jitter=1e-6)
    table = px.MultiOutputGPPrior(icm, X, jitter=1e-6)
    posterior = prior.condition(Y.T.reshape(-1), jnp.repeat(noise, 8))
    mean, variance = posterior.predict(_rows(X_new, X_new, X_new))
    want_mean, want_variance = table.condition(Y, noise).predict(X_new)
    assert jnp.allclose(mean.reshape(3, 5).T, want_mean, atol=1e-4)
    assert jnp.allclose(variance.reshape(3, 5).T, want_variance, atol=1e-4)


def test_index_refuses_what_is_not_a_label():
    index = px.Index(num_outputs=2)
    with pytest.raises(Exception, match="whole numbers from 0 to 1"):
        index(jnp.array([[2.0]]), jnp.array([[0.0]]))
    with pytest.raises(ValueError, match="num_outputs >= 1"):
        px.Index(num_outputs=0)


def _two_fields(key, corr, count=40):
    """Two fields with correlation ``corr``, read at places of their own."""
    keys = jr.split(key, 3)
    X = jr.uniform(keys[0], (3 * count, 1), maxval=20.0)
    # field 0 at the first 10 places and, unread, at the last 40; field 1 at 70
    rows = _rows(jnp.concatenate([X[:10], X[-count:]]), X[10:-count])
    root = jnp.linalg.cholesky(jnp.array([[1.0, corr], [corr, 1.0]]))
    truth = _labelled(kl.Index(root, jnp.zeros(2)), kl.RBF())
    f = px.GPPrior(truth, rows, jitter=1e-6).sample(keys[1])
    y = f + 0.1 * jr.normal(keys[2], f.shape)
    return truth, rows, f, y


def test_a_correlated_field_read_elsewhere_helps():
    @jax.jit
    def errors(key):
        kernel, rows, f, y = _two_fields(key, 0.9)
        unread = slice(10, 50)
        seen = jnp.concatenate([jnp.arange(10), jnp.arange(50, 120)])

        def error(index):
            prior = px.GPPrior(kernel, rows[index], jitter=1e-6)
            mean, _ = prior.condition(y[index], jnp.array(0.01)).predict(rows[unread])
            return jnp.sqrt(jnp.mean((mean - f[unread]) ** 2))

        return error(seen), error(jnp.arange(10))

    both, alone = jnp.stack([jnp.stack(errors(k)) for k in jr.split(jr.key(1), 20)]).T
    # recorded: 0.40 with both fields against 0.76 with the first alone
    assert jnp.mean(both) < 0.7 * jnp.mean(alone)
    assert jnp.sum(both < alone) >= 18


@pytest.mark.slow
def test_nuts_covers_the_matrix_between_the_fields():
    _, rows, _, y = _two_fields(jr.key(2), 0.9)
    index = px.Index(num_outputs=2, rank=1)
    index.set_prior("weights", dist.Normal(0.0, 1.0).expand((2, 1)).to_event(2))
    index.set_prior("diagonal", dist.HalfNormal(0.5).expand((2,)).to_event(1))

    def model():
        with call_context(index):
            numpyro.deterministic("B", index.covariance())
            prior = px.GPPrior(_labelled(index, kl.RBF()), rows, jitter=1e-5)
            px.gp_factor("y", prior, y, jnp.array(0.01))

    mcmc = MCMC(NUTS(model), num_warmup=200, num_samples=200, progress_bar=False)
    mcmc.run(jr.key(3))
    low, high = jnp.quantile(mcmc.get_samples()["B"], jnp.array([0.01, 0.99]), axis=0)
    truth = jnp.array([[1.0, 0.9], [0.9, 1.0]])
    assert jnp.all((low < truth) & (truth < high))


# --- SpectralMixture -----------------------------------------------------------


def test_spectral_mixture_in_two_dimensions():
    frequencies = jnp.array([[0.3, -0.2], [0.0, 0.5]])
    kernel = px.SpectralMixture(
        num_components=2, input_dim=2, init_frequencies=frequencies
    )
    X = jr.normal(jr.key(0), (6, 2))
    assert jnp.allclose(kernel.get_param("frequencies"), frequencies)
    want = kl.SpectralMixture(jnp.full(2, 0.5), frequencies, jnp.full((2, 2), 0.1))
    assert jnp.allclose(kernel(X, X), want(X, X), atol=1e-6)
    assert jnp.allclose(kernel.diag(X), 1.0)


def test_spectral_mixture_refuses_a_start_of_the_wrong_shape():
    with pytest.raises(ValueError, match=r"init_frequencies of shape \(2, 1\)"):
        px.SpectralMixture(num_components=2, init_frequencies=jnp.ones(2))


@pytest.mark.parametrize("kind", ["index", "mixture"])
def test_each_parameter_is_one_site_also_in_a_composite(kind):
    if kind == "index":
        kernel = px.Index(num_outputs=2)
        names, X = ("weights", "diagonal"), jnp.array([[0.0, 1.0], [1.0, 2.0]])
        composite = _labelled(kernel, kl.RBF())
    else:
        kernel = px.SpectralMixture(num_components=2)
        names = ("variances", "frequencies", "bandwidths")
        composite, X = kernel + kl.RBF(), jnp.array([[0.0], [0.4]])
    prefix = kernel.pyrox_name

    def model():
        prior = px.GPPrior(composite, X, jitter=1e-6)
        px.gp_factor("y", prior, jnp.zeros(2), jnp.array(0.1))

    trace = handlers.trace(handlers.seed(model, 0)).get_trace()
    params = [name for name, site in trace.items() if site["type"] == "param"]
    assert sorted(params) == sorted(f"{prefix}.{name}" for name in names)


def _tides(key):
    """Hourly currents over 20 days with 30 % missing: M2, K1 and a third rhythm."""
    keys = jr.split(key, 3)
    hours = jnp.sort(jr.permutation(keys[0], 480)[:336]).astype(float)[:, None]
    truth = kl.SpectralMixture(
        jnp.array([25.0, 9.0, 16.0]),
        jnp.array([[1 / 12.42], [1 / 23.93], [0.055]]),
        jnp.array([[1e-4], [1e-4], [1e-3]]),
    )
    current = px.GPPrior(truth, hours, jitter=1e-3).sample(keys[1])
    return hours, current + jr.normal(keys[2], current.shape)


@pytest.mark.slow
def test_a_map_fit_finds_the_rhythm_that_nobody_told_it():
    hours, current = _tides(jr.key(4))
    kernel = px.SpectralMixture.from_data(
        hours, current, num_components=3, max_frequency=0.2
    )
    order = jnp.argsort(-kernel.get_param("frequencies")[:, 0])  # M2, third, K1
    centre = jnp.zeros((3, 1)).at[order, 0].set(jnp.array([1 / 12.42, 0.06, 1 / 23.93]))
    spread = jnp.zeros((3, 1)).at[order, 0].set(jnp.array([1e-4, 0.02, 1e-4]))
    kernel.set_prior(
        "frequencies", dist.TruncatedNormal(centre, spread, low=0.0).to_event(2)
    )
    start = kernel.init_frequencies

    def model():
        prior = px.GPPrior(kernel, hours, jitter=1e-3)
        px.gp_factor("current", prior, current, jnp.array(1.0))

    guide = AutoDelta(
        model,
        init_loc_fn=numpyro.infer.init_to_value(
            values={"SpectralMixture.frequencies": start}
        ),
    )
    svi = SVI(model, guide, optax.adam(0.03), Trace_ELBO())
    params = svi.run(jr.key(5), 150, progress_bar=False).params
    third = params["SpectralMixture.frequencies_auto_loc"][order[1], 0]
    assert abs(third - 0.055) < 0.05 * 0.055


def test_spectral_mixture_has_random_fourier_features():
    kernel = px.SpectralMixture(
        num_components=2,
        init_frequencies=jnp.array([[0.5], [1.5]]),
        init_variances=jnp.array([1.0, 0.5]),
    )
    X = jnp.linspace(0.0, 2.0, 7)[:, None]
    features = kl.RandomFourierFeatures(4096, jr.key(0)).fit(kernel.frozen(), X)
    # 4,096 frequencies: a standard error of about 1.5 / √8192 = 0.02
    assert jnp.allclose(features(X) @ features(X).T, kernel(X, X), atol=0.1)


@pytest.mark.parametrize(
    "kernel", [px.Index(num_outputs=2), px.SpectralMixture(num_components=2)]
)
def test_the_kernels_keep_the_dtype_of_the_inputs(kernel):
    X = jnp.array([[0.0], [1.0]], dtype=jnp.float32)
    assert kernel(X, X).dtype == kernel.diag(X).dtype == jnp.float32


def test_an_icm_without_diagonal_keeps_the_dtype_of_its_weights():
    icm = px.ICMKernel(kl.RBF(), jnp.ones((2, 1), dtype=jnp.float32))
    assert icm.coregionalization_matrix().dtype == jnp.float32


@pytest.mark.slow
def test_a_surrogate_keeps_the_start_of_the_kernel_next_to_the_prior():
    # the mode of this prior is at 1.8 cycles, on another maximum than 8
    X = jnp.linspace(0.0, 1.0, 60)[:, None]
    y = jnp.sin(16 * jnp.pi * X[:, 0]) + 0.1 * jr.normal(jr.key(0), (60,))
    kernel = px.SpectralMixture.from_data(X, y, 1)
    prior = dist.LogNormal(jnp.log(5.0), 1.0).expand((1, 1)).to_event(2)
    kernel.set_prior("frequencies", prior)
    params = px.surrogate_fit(kernel)(X, y).params
    assert jnp.allclose(params["SpectralMixture.frequencies"], 8.0, atol=0.1)


@pytest.mark.slow
def test_a_surrogate_takes_free_parameters_without_a_constraint():
    X = jr.uniform(jr.key(0), (20, 2))
    kernel = px.SpectralMixture(num_components=1, input_dim=2)
    surrogate = px.surrogate_fit(kernel, max_steps=20)(X, jnp.sin(5 * X[:, 0]))
    assert surrogate.params["SpectralMixture.frequencies"].shape == (1, 2)


def test_a_surrogate_refuses_a_delta():
    kernel = px.RBF()
    kernel.set_prior("lengthscale", dist.Delta(0.5))
    with pytest.raises(ValueError, match="can't search a Delta"):
        px.surrogate_fit(kernel)(jnp.linspace(0, 1, 5)[:, None], jnp.arange(5.0))
