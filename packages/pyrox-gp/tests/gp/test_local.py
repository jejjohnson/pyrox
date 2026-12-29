"""Local GPs: windows, borrowed readings, cut and fade, own settings."""

import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpy as np
import numpyro.distributions as dist
import pyrox_gp as px
import pytest
from numpyro import handlers
from scipy import stats


NOISE = 0.05


def _kernel():
    return kl.Matern(nu=1.5, lengthscale=1.5, variance=1.3)


def _ice(num=180):
    """Readings on a 6 by 6 map: place, day and value."""
    X = jr.uniform(jr.key(0), (num, 3), maxval=6.0)
    y = jnp.sin(X[:, 0]) * jnp.cos(X[:, 1]) + 0.2 * jr.normal(jr.key(1), (num,))
    return X, y


def _places(num=40):
    return jr.uniform(jr.key(3), (num, 3), minval=0.1, maxval=5.9)


def _local(X, margin=0.5, noise=NOISE, **kwargs):
    windows = px.Windows.tile(
        X[:, :2], 3.0, margin=margin, key=jr.key(2), origin=jnp.zeros(2)
    )
    kwargs = {"jitter": 1e-6, **kwargs}  # as in `_exact`
    return px.LocalGP(_kernel(), X, windows, noise_var=noise, **kwargs)


def _gram(a, b, reach=1.5, variance=1.3):
    """`_kernel` in NumPy: the references have a new size per window to compile."""
    r = np.sqrt(3 * ((a[:, None] - b[None]) ** 2).sum(axis=-1)) / reach
    return variance * (1 + r) * np.exp(-r)


def _exact(X, y, X_star, loc=0.0):
    """Dense reference, with the same jitter as the library."""
    X, y, X_star = np.asarray(X), np.asarray(y), np.asarray(X_star)
    A = _gram(X, X) + (NOISE + 1e-6) * np.eye(len(X))
    cross = _gram(X, X_star)
    solved = np.linalg.solve(A, cross)
    return loc + solved.T @ (y - loc), 1.3 - np.sum(solved * cross, axis=0)


def _outside(X, centre):
    return np.abs(np.asarray(X[:, :2]) - np.asarray(centre)).max(axis=1)


def test_tile_gives_each_window_its_readings():
    X, _ = _ice()
    windows = px.Windows.tile(
        X[:, :2], 3.0, margin=0.5, key=jr.key(0), origin=jnp.zeros(2)
    )
    # 16 squares touch the map or its margin, four of them hold most readings
    assert windows.centres.shape[1] == 2
    for centre, rows, known in zip(
        windows.centres, windows.index, windows.known, strict=True
    ):
        expected = np.flatnonzero(_outside(X, centre) <= 2.0)
        assert set(np.asarray(rows)[np.asarray(known)]) == set(expected)


def test_tile_without_a_margin_uses_every_reading_once():
    X, _ = _ice()
    windows = px.Windows.tile(X[:, :2], 3.0, margin=0.0, key=jr.key(0))
    rows = np.asarray(windows.index)[np.asarray(windows.known)]
    np.testing.assert_array_equal(np.sort(rows), np.arange(len(X)))


@pytest.mark.parametrize("dtype", [jnp.int32, jnp.float32, jnp.float64])
def test_tile_gives_a_reading_on_a_border_one_window(dtype):
    """A regular grid of readings, a part of them exactly on the borders."""
    step, offset = (1, 0) if dtype == jnp.int32 else (0.1, 10.0)
    axis = jnp.arange(7) * step + offset
    X = jnp.stack(jnp.meshgrid(axis, axis), axis=-1).reshape(-1, 2).astype(dtype)
    windows = px.Windows.tile(X, 3 * step, margin=0.0, key=jr.key(0))
    rows = np.asarray(windows.index)[np.asarray(windows.known)]
    np.testing.assert_array_equal(np.sort(rows), np.arange(49))
    np.testing.assert_allclose(windows.centres[0], offset + 1.5 * step, rtol=1e-6)


def test_priors_are_drawn_once():
    X, y = _ice(60)
    kernel = px.RBF()
    kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
    local = px.LocalGP(kernel, X, _local(X).windows, NOISE)

    def model():
        return local.predict(y, _places(3), include_noise=True)

    sites = handlers.trace(handlers.seed(model, 0)).get_trace()
    assert [n for n, s in sites.items() if s["type"] == "sample"] == ["RBF.variance"]


def test_float32_stays_float32():
    X, y = (leaf.astype(jnp.float32) for leaf in _ice(60))
    local = _local(X).fit(y, max_steps=3).smooth_settings(3.0)
    mean, variance = local.predict(y, _places(3).astype(jnp.float32))
    assert mean.dtype == variance.dtype == jnp.float32
    assert jnp.all(jnp.isfinite(mean)) and jnp.all(variance > 0)


def test_tile_counts():
    X, _ = _ice()
    windows = px.Windows.tile(
        X[:, :2], 3.0, margin=0.5, key=jr.key(0), min_count=30, max_count=20
    )
    assert windows.index.shape[1] == 20
    assert bool(windows.known.all())
    for centre in windows.centres:
        assert (_outside(X, centre) <= 2.0).sum() >= 30


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"width": 0.0, "margin": 0.0}, "width"),
        ({"width": 1.0, "margin": -1.0}, "margin"),
        ({"width": 1.0, "margin": 0.0, "min_count": 0}, "min_count"),
        ({"width": 1.0, "margin": 0.0, "min_count": 999}, "no window"),
    ],
)
def test_tile_rejects(kwargs, match):
    X, _ = _ice()
    with pytest.raises(ValueError, match=match):
        px.Windows.tile(X[:, :2], key=jr.key(0), **kwargs)


@pytest.mark.parametrize("fade", [None, 0.0, 1.5])
def test_weights_add_up_to_one(fade):
    X, _ = _ice()
    windows = _local(X).windows
    weights = windows.weights(_places()[:, :2], fade=fade)
    np.testing.assert_allclose(weights.sum(axis=0), 1.0, rtol=1e-12)
    if fade == 0.0:
        assert set(np.unique(weights)) == {0.0, 1.0}
    centre = windows.weights(windows.centres, fade=fade)
    np.testing.assert_allclose(centre, np.eye(len(centre)), atol=1e-12)


def test_weights_are_half_on_a_border():
    X, _ = _ice()
    weights = _local(X).windows.weights(jnp.array([[3.0, 1.5]]))
    np.testing.assert_allclose(np.sort(weights[:, 0])[-2:], 0.5)


def test_weights_reject_a_fade_that_is_too_wide():
    X, _ = _ice()
    with pytest.raises(ValueError, match="fade"):
        _local(X).windows.weights(_places()[:, :2], fade=1.6)


def test_cut_is_the_exact_gp_of_the_window():
    X, y = _ice()
    local = _local(X)
    X_star = _places()
    mean, variance = local.predict(y, X_star, fade=0.0)
    home = local.windows.weights(X_star[:, :2], fade=0.0).argmax(axis=0)
    for place in range(0, 40, 7):
        near = _outside(X, local.windows.centres[home[place]]) <= 2.0
        expected = _exact(X[near], y[near], X_star[place : place + 1])
        # cond(A) ~ 1e3 in float64
        np.testing.assert_allclose(mean[place], expected[0][0], atol=1e-10)
        np.testing.assert_allclose(variance[place], expected[1][0], atol=1e-10)


def test_borrowing_everything_is_the_exact_gp():
    X, y = _ice()
    X_star = _places()
    mean, variance = _local(X, margin=6.0).predict(y, X_star)
    expected = _exact(X, y, X_star)
    np.testing.assert_allclose(mean, expected[0], atol=1e-10)
    np.testing.assert_allclose(variance, expected[1], atol=1e-10)


def test_borrowing_more_brings_the_map_closer():
    X, y = _ice()
    X_star = _places()
    exact = _exact(X, y, X_star)[0]
    off = [
        float(jnp.abs(_local(X, margin=h).predict(y, X_star)[0] - exact).max())
        for h in (0.0, 1.0, 2.0)
    ]
    assert off[0] > off[1] > off[2]


def test_fade_is_the_mixture_of_the_windows():
    X, y = _ice()
    local = _local(X)
    X_star = _places()
    means, variances = local.predict_windows(y, X_star)
    weights = local.windows.weights(X_star[:, :2])
    expected = (weights * means).sum(axis=0)
    spread = (weights * (variances + (means - expected) ** 2)).sum(axis=0)
    mean, variance = local.predict(y, X_star)
    np.testing.assert_allclose(mean, expected, atol=1e-10)
    np.testing.assert_allclose(variance, spread, atol=1e-10)
    noisy = local.predict(y, X_star, include_noise=True)[1]
    np.testing.assert_allclose(noisy, variance + NOISE, atol=1e-10)


def test_a_place_without_a_window_is_nan():
    X, y = _ice()
    X_star = jnp.array([[3.0, 3.0, 1.0], [50.0, 3.0, 1.0]])
    mean, variance = _local(X).predict(y, X_star)
    assert np.isfinite(mean[0]) and np.isnan(mean[1]) and np.isnan(variance[1])


def test_log_marginals_leave_out_the_empty_seats():
    X, y = _ice()
    local = _local(X, loc=0.3)
    values = local.log_marginals(y)
    for j in range(len(values)):
        near = _outside(X, local.windows.centres[j]) <= 2.0
        own = np.asarray(X)[near]
        A = _gram(own, own) + (NOISE + 1e-6) * np.eye(len(own))
        expected = stats.multivariate_normal.logpdf(
            np.asarray(y)[near], np.full(len(own), 0.3), A
        )
        np.testing.assert_allclose(values[j], expected, rtol=1e-9)


def test_an_empty_seat_does_not_set_the_jitter():
    # the seats left over hold row 0, which is far away and has a large variance
    X = jnp.array([[1e4, 0.0], [1.0, 0.5], [2.0, 0.5], [1e4, 1.0], [1e4, 2.0]])
    y = jnp.array([1.0, 0.1, 0.2, 1.0, 1.0])
    windows = px.Windows.tile(X, 100.0, margin=0.0, key=jr.key(0))
    local = px.LocalGP(px.Linear(), X, windows, noise_var=0.01)
    j = int(jnp.argmin(windows.known.sum(axis=1)))
    own = np.asarray(X)[1:3]
    A = own @ own.T + 0.01 * np.eye(2)
    expected = stats.multivariate_normal.logpdf(np.asarray(y)[1:3], np.zeros(2), A)
    np.testing.assert_allclose(local.log_marginals(y)[j], expected, rtol=1e-3)


def test_own_mean_per_window():
    X, y = _ice()
    windows = _local(X).windows
    means = windows.mean(y)
    near = _outside(X, windows.centres[0]) <= 2.0
    np.testing.assert_allclose(means[0], y[near].mean(), rtol=1e-12)
    shifted = _local(X, loc=means).predict(y, windows.centres[:1] @ jnp.eye(2, 3))
    expected = _exact(
        X[near], y[near], windows.centres[:1] @ jnp.eye(2, 3), loc=means[0]
    )
    np.testing.assert_allclose(shifted[0], expected[0], atol=1e-10)


def test_fit_finds_a_noise_of_its_own_for_each_half():
    """Two halves of one map with a noise of 0.1 and 0.5."""
    X = jr.uniform(jr.key(0), (240, 2), maxval=jnp.array([8.0, 4.0]))
    scale = jnp.where(X[:, 0] < 4.0, 0.1, 0.5)
    y = jnp.sin(X[:, 0] + X[:, 1]) + scale * jr.normal(jr.key(1), (240,))
    windows = px.Windows.tile(
        X, 4.0, margin=0.0, key=jr.key(2), origin=jnp.zeros(2), min_count=50
    )
    local = px.LocalGP(_kernel(), X, windows, noise_var=0.1)
    fitted = local.fit(y, spread=2.0)
    assert fitted.stacked and fitted.kernel.lengthscale.shape == (2,)
    assert jnp.all(fitted.log_marginals(y) > local.log_marginals(y))
    # 120 readings give a noise variance to about 15 %
    np.testing.assert_allclose(jnp.sqrt(fitted.noise_var), [0.1, 0.5], rtol=0.25)
    # smoothing pulls them together, and far apart windows stay as they are
    smooth = fitted.smooth_settings(4.0).noise_var
    assert fitted.noise_var[0] < smooth[0] < smooth[1] < fitted.noise_var[1]
    np.testing.assert_allclose(
        fitted.smooth_settings(0.5).noise_var, fitted.noise_var, rtol=1e-6
    )


def test_a_tight_prior_keeps_the_settings():
    X, y = _ice(60)
    fitted = _local(X).fit(y, spread=1e-4, max_steps=5)
    np.testing.assert_allclose(fitted.noise_var, NOISE, rtol=1e-2)


def test_kernel_with_its_own_parameters_and_jit():
    """A pyrox_gp kernel works like the kernellib one, also in a compiled score."""
    X, y = _ice(60)
    local = _local(X)
    own = px.LocalGP(
        px.Matern(nu=1.5, init_lengthscale=1.5, init_variance=1.3),
        X,
        local.windows,
        noise_var=NOISE,
    )
    np.testing.assert_allclose(own.log_marginals(y), local.log_marginals(y), rtol=1e-6)

    @jax.jit
    @jax.grad
    def slope(noise):
        return px.LocalGP(_kernel(), X, local.windows, noise).log_marginals(y).sum()

    step = 1e-5
    up, down = (
        px.LocalGP(_kernel(), X, local.windows, NOISE + s).log_marginals(y).sum()
        for s in (step, -step)
    )
    np.testing.assert_allclose(slope(NOISE), (up - down) / (2 * step), rtol=1e-5)


def test_numpy_readings_give_the_same_answers():
    """Readings from a file are NumPy arrays, also inside the compiled loops."""
    X, y = _ice(60)
    local, places = _local(X), _places(5)
    plain = _local(np.asarray(X))
    for got, wanted in (
        (plain.windows.mean(np.asarray(y)), local.windows.mean(y)),
        (plain.log_marginals(np.asarray(y)), local.log_marginals(y)),
        (plain.predict(np.asarray(y), np.asarray(places)), local.predict(y, places)),
        (
            plain.fit(np.asarray(y), max_steps=2).noise_var,
            local.fit(y, max_steps=2).noise_var,
        ),
    ):
        np.testing.assert_allclose(got, wanted)


def test_rejections():
    X, y = _ice(60)
    local = _local(X)
    with pytest.raises(ValueError, match="above 0"):
        _local(X, noise=0.0).fit(y)
    with pytest.raises(ValueError, match="spread"):
        local.fit(y, spread=0.0)
    with pytest.raises(ValueError, match="reach"):
        local.smooth_settings(0.0)
    with pytest.raises(NotImplementedError, match="no covariance between places"):
        local.sample(jr.key(0))
