"""The Bayesian GP-LVM: hidden inputs, with readings, in time and in batches."""

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro.distributions as dist
import optax
import pyrox_gp as pg
import pytest
from flowjax.bijections import Exp


N, M, P = 14, 6, 3
PLACE = jnp.linspace(-1.5, 1.5, N)[:, None]
Z = jnp.linspace(-2.0, 2.0, M)[:, None]
KERNEL = kl.RBF(0.8, 1.3)
Y = jnp.concatenate([jnp.sin(PLACE), jnp.cos(PLACE), PLACE**2 - 1], axis=1)
Y = Y + 0.1 * jr.normal(jr.key(0), Y.shape)
LATENTS = pg.LatentGuide(PLACE, jnp.linspace(0.2, 0.4, N)[:, None])
SURE = pg.LatentGuide(PLACE, jnp.full((N, 1), 1e-6))
NOISES = jnp.array([0.05, 0.1, 0.2])
# ten readings of every output
SEEN = jr.uniform(jr.key(1), Y.shape).argsort(0).argsort(0) < 10
W = jnp.linalg.qr(jr.normal(jr.key(2), (P, 2)))[0]


def _tight(**kwargs):
    """Inducing inputs at the data: nothing is lost by the approximation."""
    return pg.BayesianGPLVM(KERNEL, PLACE, jitter=1e-9, **kwargs)


def _divergence(latents):
    return dist.kl_divergence(
        dist.Normal(latents.mean, jnp.abs(latents.scale)), dist.Normal()
    ).sum()


# --- predictions ---------------------------------------------------------


@pytest.mark.parametrize("noise", [jnp.asarray(0.05), NOISES])
def test_known_inputs_give_the_predictions_of_exact_gps(noise):
    fit = _tight().condition(Y, SURE, noise)
    places = jnp.array([[-1.0], [0.3], [4.0]])
    mean, var = fit.predict(pg.LatentGuide(places, jnp.full((3, 1), 1e-6)))
    for p in range(P):
        exact = pg.GPPrior(KERNEL, PLACE, jitter=0.0).condition(
            Y[:, p], jnp.broadcast_to(noise, (P,))[p]
        )
        want_mean, want_var = exact.predict(places)
        # the jitter of 1e-9 on K_ZZ, over the noise, moves them by about 1e-6
        assert jnp.allclose(mean[:, p], want_mean, atol=1e-4)
        assert jnp.allclose(var[:, p], want_var, atol=1e-4)
    _, noisy = fit.predict(pg.LatentGuide(places, 1e-6 * places), include_noise=True)
    assert jnp.allclose(noisy - var, noise, atol=1e-4)


@pytest.mark.parametrize("mixing", [None, W])
def test_moments_at_an_uncertain_input_are_those_of_draws(mixing):
    model = pg.BayesianGPLVM(KERNEL, Z, mixing=mixing)
    fit = model.condition(Y, LATENTS, jnp.asarray(0.05))
    mean, var = fit.predict(pg.LatentGuide(jnp.array([[0.4]]), jnp.array([[0.5]])))
    # the law of total variance over a fine grid of the input, not over draws
    nodes, weights = gaussx_infer.gauss_hermite_points(60, 1)
    weights = weights / weights.sum()
    places = 0.4 + 0.5 * nodes
    at, spread = fit.predict(pg.LatentGuide(places, jnp.full_like(places, 1e-7)))
    want = weights @ at
    assert jnp.allclose(mean[0], want, atol=1e-6)
    assert jnp.allclose(var[0], weights @ (spread + (at - want) ** 2), atol=1e-6)


# --- the bound -----------------------------------------------------------


def test_gaps_give_the_sum_of_the_bounds_of_the_outputs():
    model = pg.BayesianGPLVM(KERNEL, Z, jitter=1e-6)
    holes = jnp.where(SEEN, Y, jnp.nan)
    got = model.log_marginal(holes, LATENTS, NOISES, mask=SEEN)
    want = -_divergence(LATENTS)
    for p in range(P):
        rows = SEEN[:, p]
        own = pg.LatentGuide(LATENTS.mean[rows], LATENTS.scale[rows])
        want += model.log_marginal(Y[rows, p : p + 1], own, NOISES[p])
        want += _divergence(own)
    assert jnp.allclose(got, want)


def test_missing_rows_count_like_missing_readings():
    model = pg.BayesianGPLVM(KERNEL, Z, jitter=1e-6)
    whole = SEEN.all(1)
    holes = jnp.where(whole[:, None], Y, jnp.nan)
    single = jnp.broadcast_to(whole[:, None], Y.shape)

    def bound(latents, mask):
        return model.log_marginal(holes, latents, jnp.asarray(0.05), mask=mask)

    assert jnp.allclose(bound(LATENTS, whole), bound(LATENTS, single))
    slopes = jax.tree.leaves(jax.grad(bound)(LATENTS, whole))
    assert all(jnp.all(jnp.isfinite(s)) for s in slopes)


def test_reduced_order_equals_the_dense_gaussian_at_known_inputs():
    noise = jnp.asarray(0.05)
    gram = KERNEL(PLACE, PLACE)
    cov = jnp.kron(gram, W @ W.T) + noise * jnp.eye(N * P)
    joint = dist.MultivariateNormal(jnp.zeros(N * P), cov)
    got = _tight(mixing=W).log_marginal(Y, SURE, noise) + _divergence(SURE)
    assert jnp.allclose(got, joint.log_prob(Y.ravel()), atol=1e-4)


def test_an_output_warp_adds_its_log_determinant():
    prior = pg.WarpedGPPrior(pg.BayesianGPLVM(KERNEL, Z), Exp())
    noise = jnp.asarray(0.05)
    holes = jnp.where(SEEN, jnp.exp(Y), jnp.nan)
    got = prior.log_marginal(holes, LATENTS, noise, mask=SEEN)
    plain = prior.prior.log_marginal(Y, LATENTS, noise, mask=SEEN)
    assert jnp.allclose(got, plain - jnp.where(SEEN, Y, 0.0).sum())
    fit = prior.condition(jnp.exp(Y), LATENTS, noise)
    assert jnp.all(fit.predict(LATENTS)[0] > 0)
    assert jnp.allclose(jnp.log(fit.median(LATENTS)), fit.base.predict(LATENTS)[0])


# --- what is known about the inputs --------------------------------------


def test_readings_of_the_inputs_give_a_bound_on_their_evidence():
    # p(Y) = ∫ p(Y | x) N(x | reading, 0.3²) dx for two rows, on a grid
    y, noise = jnp.array([[0.7, -0.2], [-0.4, 0.9]]), jnp.asarray(0.1)
    reading = jnp.array([[0.5], [-1.0]])
    grid = jnp.linspace(-3.0, 3.0, 121)

    def log_joint(a, b):
        x = jnp.array([[a], [b]])
        K = KERNEL(x, x) + noise * jnp.eye(2)
        rows = dist.MultivariateNormal(jnp.zeros(2), K).log_prob(y.T).sum()
        return rows + dist.Normal(reading, 0.3).log_prob(x).sum()

    table = jax.vmap(jax.vmap(log_joint, (None, 0)), (0, None))(grid, grid)
    evidence = jax.nn.logsumexp(table) + 2 * jnp.log(grid[1] - grid[0])
    prior = pg.GaussianLatentPrior(reading, jnp.asarray(0.09))
    model = pg.BayesianGPLVM(KERNEL, Z, latent_prior=prior)
    at_prior = pg.LatentGuide(reading, jnp.full((2, 1), 0.3))
    assert prior.divergence(at_prior) == pytest.approx(0.0, abs=1e-12)
    bound = model.log_marginal(y, at_prior, noise)
    assert evidence - 3.0 < bound < evidence


def test_time_gives_a_gaussian_process_prior_and_forecasts():
    times = jnp.linspace(0.0, 5.0, N)[:, None]
    kernels = (kl.RBF(1.0, 1.0), kl.Matern(2.0, 0.5, nu=1.5))
    prior = pg.GPLatentPrior(kernels, times, jitter=1e-6)
    slow = jnp.concatenate([jnp.sin(times), jnp.cos(times)], axis=1)
    latents = pg.LatentGuide(slow, jnp.full((N, 2), 0.3))
    want = 0.0
    for q, kernel in enumerate(kernels):
        want += dist.kl_divergence(
            dist.MultivariateNormal(latents.mean[:, q], 0.09 * jnp.eye(N)),
            dist.MultivariateNormal(jnp.zeros(N), prior._gram(kernel)),
        )
    assert jnp.allclose(prior.divergence(latents), want)
    # at the times of the fit the forecast is the fit; far ahead it is the prior
    same = prior.at(latents, times)
    assert jnp.allclose(same.mean, latents.mean, atol=1e-3)
    # the rough coordinate; a smooth one averages the errors of its neighbours
    assert jnp.allclose(same.var[:, 1], latents.var[:, 1], atol=1e-3)
    far = prior.at(latents, jnp.array([[500.0]]))
    assert jnp.allclose(far.mean, 0.0, atol=1e-6)
    assert jnp.allclose(far.var[0], jnp.array([1.0, 0.5]), atol=1e-6)


def test_known_columns_are_inputs_without_a_spread():
    time = jnp.linspace(0.0, 1.0, N)
    kernel = kl.RBF(jnp.array([0.5, 0.8]), 1.3)
    both = jnp.stack([jr.uniform(jr.key(4), (M,)), Z[:, 0]], -1)
    model = pg.BayesianGPLVM(kernel, both)
    got = model.log_marginal(Y, LATENTS, NOISES, known=time) + _divergence(LATENTS)
    joined = pg.LatentGuide(
        jnp.stack([time, PLACE[:, 0]], -1),
        jnp.concatenate([jnp.full((N, 1), 1e-7), LATENTS.scale], -1),
    )
    want = model.log_marginal(Y, joined, NOISES) + _divergence(joined)
    assert jnp.allclose(got, want, atol=1e-4)
    fit = model.condition(Y, LATENTS, NOISES, known=time)
    place = fit.infer(Y[:2], known=time[:2])
    assert fit.predict(place, known=time[:2])[0].shape == (2, P)


# --- new rows ------------------------------------------------------------


def test_infer_puts_rows_back_and_uses_a_part_of_them():
    curve = jnp.concatenate([jnp.sin(PLACE), PLACE, jnp.cos(PLACE)], axis=1)
    fit = _tight().condition(curve, SURE, jnp.asarray(1e-3))
    back = fit.infer(curve[2:5])
    assert jnp.allclose(back.mean, PLACE[2:5], atol=0.05)
    # the last output is even: alone it can't tell left from right
    top = jnp.array([[True, True, False]] * 3)
    holes = jnp.where(top, curve[2:5], jnp.nan)
    part = fit.infer(holes, mask=top)
    assert jnp.allclose(fit.predict(part)[0][:, 2], curve[2:5, 2], atol=0.05)
    assert jnp.all(part.var >= 0.9 * back.var)
    nothing = fit.infer(holes, mask=jnp.zeros_like(top))
    assert jnp.allclose(nothing.var, 1.0, atol=1e-3)


def test_infer_needs_a_prior_for_the_new_rows():
    prior = pg.GaussianLatentPrior(PLACE, jnp.asarray(0.01))
    fit = _tight(latent_prior=prior).condition(Y, SURE, jnp.asarray(0.05))
    with pytest.raises(ValueError, match="belongs to its training rows"):
        fit.infer(Y[:1])
    new = pg.GaussianLatentPrior(jnp.array([[0.2]]), jnp.asarray(1e-8))
    assert jnp.allclose(fit.infer(Y[:1], latent_prior=new).mean, 0.2, atol=1e-2)


# --- a fit ---------------------------------------------------------------


def test_a_small_fit_finds_the_order_of_a_curve():
    keys = jr.split(jr.key(5), 3)
    truth = jr.normal(keys[0], (60,))
    waves = jnp.stack([jnp.sin(1.5 * truth), jnp.cos(1.5 * truth), truth], -1)
    data = waves @ jr.normal(keys[1], (3, 5))
    data = data / data.std(0) + 0.1 * jr.normal(keys[2], data.shape)
    data = data - data.mean(0)
    start = pg.LatentGuide.init(data, 2)
    params = (start, start.mean[:10], jnp.full(2, 0.5), jnp.asarray(-2.0))

    def loss(params):
        latents, inducing, log_ell, log_noise = params
        model = pg.BayesianGPLVM(kl.RBF(jnp.exp(log_ell), 1.0), inducing)
        return -model.log_marginal(data, latents, jnp.exp(log_noise))

    optimiser = optax.adam(0.05)

    @jax.jit
    def step(carry, _):
        params, state = carry
        value, slopes = jax.value_and_grad(loss)(params)
        moves, state = optimiser.update(slopes, state)
        return (optax.apply_updates(params, moves), state), value

    (params, _), values = jax.lax.scan(
        step, (params, optimiser.init(params)), length=200
    )
    latents, _, log_ell, _ = params
    main = jnp.argmax(latents.mean.std(0) / jnp.exp(log_ell))
    ranks = [jnp.argsort(jnp.argsort(v)) for v in (latents.mean[:, main], truth)]
    assert values[-1] < values[0] - 100
    assert abs(jnp.corrcoef(*ranks)[0, 1]) > 0.95


# --- batches -------------------------------------------------------------


def _sparse(inducing=Z):
    kernel = pg.LMCKernel((KERNEL,) * P, jnp.eye(P))
    prior = pg.MultiOutputSparseGPPrior(
        kernel, pg.SharedInducingPoints(inducing), jitter=1e-6
    )
    keys = jr.split(jr.key(6), P)
    size = inducing.shape[0]
    guides = tuple(
        pg.WhitenedGuide(jr.normal(k, (size,)), 0.4 * jnp.eye(size)) for k in keys
    )
    return prior, guides


RULE = gaussx_infer.GaussHermiteIntegrator(order=10)


@pytest.mark.parametrize(
    "likelihood",
    [
        pg.GaussianLikelihood(jnp.asarray(0.1)),
        pg.GaussianLikelihood(NOISES),
        pg.StudentTLikelihood(4.0, 0.3),
    ],
)
def test_a_mask_equals_the_list_of_the_readings(likelihood):
    prior, guides = _sparse()
    holes = jnp.where(SEEN, Y, jnp.nan)
    got = pg.mo_svgp_elbo(
        prior, guides, likelihood, PLACE, holes, mask=SEEN, integrator=RULE
    )
    rows, columns = jnp.nonzero(SEEN)
    want = pg.mo_svgp_elbo(
        prior,
        guides,
        likelihood,
        PLACE[rows],
        Y[rows, columns],
        output=columns,
        integrator=RULE,
    )
    assert jnp.allclose(got, want)


def test_batches_average_to_the_bound_on_all_rows():
    prior, guides = _sparse()
    likelihood = pg.GaussianLikelihood(NOISES)
    sure = pg.LatentGuide(PLACE, jnp.full((N, 1), 1e-9))

    def value(rows, num_data):
        part = pg.LatentGuide(sure.mean[rows], sure.scale[rows])
        return pg.gplvm_elbo(
            prior,
            guides,
            likelihood,
            part,
            jnp.exp(Y[rows]),
            key=jr.key(0),
            num_samples=2,
            mask=SEEN[rows],
            warp=Exp(),
            num_data=num_data,
        )

    parts = [value(jnp.arange(i, i + 7), N) for i in (0, 7)]
    whole = value(jnp.arange(N), None)
    assert jnp.allclose(jnp.mean(jnp.stack(parts)), whole)
    want = pg.mo_svgp_elbo(prior, guides, likelihood, PLACE, Y, mask=SEEN)
    want = want - jnp.where(SEEN, Y, 0.0).sum() - _divergence(sure)
    assert jnp.allclose(whole, want, atol=1e-5)


def test_the_batch_bound_reaches_the_collapsed_one_with_the_best_guide():
    noise = jnp.asarray(0.1)
    prior, _ = _sparse()
    model = pg.BayesianGPLVM(KERNEL, Z, jitter=1e-6)
    fit = model.condition(Y, LATENTS, noise)
    root = jnp.linalg.cholesky(fit.covariances[0])
    best = tuple(pg.WhitenedGuide(fit.coefficients[:, p], root) for p in range(P))
    draws = jax.vmap(
        lambda key: pg.gplvm_elbo(
            prior, best, pg.GaussianLikelihood(noise), LATENTS, Y, key=key
        )
    )(jr.split(jr.key(7), 4000))
    want = model.log_marginal(Y, LATENTS, noise)
    error = draws.std() / jnp.sqrt(draws.size)
    assert abs(draws.mean() - want) < 4 * error  # 4 standard errors
    assert error < 0.02 * abs(want)


def test_an_encoder_gets_gradients_and_heavy_tails_work():
    prior, guides = _sparse()
    encoder = eqx.nn.Linear(P, 2, key=jr.key(8))

    def loss(encoder):
        out = jax.vmap(encoder)(Y[:5])
        latents = pg.LatentGuide(out[:, :1], jax.nn.softplus(out[:, 1:]))
        return -pg.gplvm_elbo(
            prior,
            guides,
            pg.StudentTLikelihood(4.0, 0.3),
            latents,
            Y[:5],
            key=jr.key(9),
            num_data=N,
            integrator=RULE,
        )

    slopes = jax.tree.leaves(eqx.filter_grad(loss)(encoder))
    assert all(jnp.all(jnp.isfinite(s)) and jnp.any(s != 0) for s in slopes)


# --- refusals ------------------------------------------------------------


def test_shapes_and_combinations_that_do_not_fit_are_refused():
    model = pg.BayesianGPLVM(KERNEL, Z, mixing=W)
    with pytest.raises(ValueError, match="one flag per row"):
        model.log_marginal(Y, LATENTS, jnp.asarray(0.1), mask=SEEN)
    with pytest.raises(ValueError, match="one flag per row"):
        model.log_marginal(Y, LATENTS, NOISES)
    with pytest.raises(ValueError, match="known columns"):
        pg.BayesianGPLVM(KERNEL, Z).log_marginal(Y, LATENTS, 0.1, known=PLACE)
    with pytest.raises(ValueError, match="num_latents"):
        pg.LatentGuide.init(Y, 4)
    prior, guides = _sparse()
    in_time = pg.GPLatentPrior((KERNEL,), PLACE)
    with pytest.raises(ValueError, match="ties all rows together"):
        pg.gplvm_elbo(
            prior,
            guides,
            pg.GaussianLikelihood(0.1),
            LATENTS,
            Y,
            key=jr.key(0),
            latent_prior=in_time,
            num_data=100,
        )


def test_the_start_fills_gaps_and_moves_with_a_key():
    holes = jnp.where(SEEN, Y, jnp.nan)
    start = pg.LatentGuide.init(holes, 2, mask=SEEN)
    assert start.mean.shape == (N, 2) and jnp.all(jnp.isfinite(start.mean))
    moved = pg.LatentGuide.init(holes, 2, mask=SEEN, key=jr.key(1))
    assert not jnp.allclose(start.mean, moved.mean)


def test_a_prior_with_one_number_per_row_must_be_a_column():
    row_priors = pg.GaussianLatentPrior(PLACE[:, 0], jnp.asarray(0.09))
    with pytest.raises(ValueError, match="broadcast"):
        row_priors.divergence(LATENTS)


def test_single_precision_data_work_with_a_double_precision_kernel():
    kernel = kl.RBF(jnp.float64(0.8), jnp.float64(1.3))
    single = pg.LatentGuide(PLACE.astype("float32"), LATENTS.scale.astype("float32"))
    data = Y.astype("float32")
    fit = pg.BayesianGPLVM(kernel, Z.astype("float32")).condition(data, single, 0.05)
    value = fit.model.log_marginal(data, single, 0.05)
    want = pg.BayesianGPLVM(kernel, Z).log_marginal(Y, LATENTS, 0.05)
    # 1e-3: the data are rounded to 6e-8 and the noise precision is 20
    assert jnp.allclose(value, want, atol=1e-3)
    mean, _ = fit.predict(fit.infer(data[:2]))
    assert jnp.isfinite(mean).all()


@pytest.mark.parametrize(
    "likelihood", [pg.GaussianLikelihood(0.1), pg.StudentTLikelihood(4.0, 0.3)]
)
def test_a_batch_without_any_reading_has_finite_gradients(likelihood):
    prior, guides = _sparse()

    def loss(guides):
        return pg.mo_svgp_elbo(
            prior,
            guides,
            likelihood,
            PLACE[:2],
            jnp.full((2, P), jnp.nan),
            mask=jnp.zeros((2, P), bool),
            integrator=RULE,
        )

    grad = eqx.filter_grad(loss)(guides)[0].mean
    # only the divergence is left, and its slope in a whitened mean is that mean
    assert jnp.allclose(grad, -guides[0].mean)


@pytest.mark.parametrize("known", [None, jnp.linspace(0.0, 1.0, N)])
def test_the_rbf_kernel_needs_no_rule(known):
    """Closed-form averages, also for five hidden coordinates."""
    kernel = pg.RBF(init_lengthscale=0.8)
    inducing = Z if known is None else jnp.concatenate([Z / 2 + 0.5, Z], axis=1)
    fine = gaussx_infer.GaussHermiteIntegrator(order=40)
    exact, summed = (
        pg.BayesianGPLVM(kernel, inducing, integrator=rule).log_marginal(
            Y, LATENTS, NOISES, known=known
        )
        for rule in (None, fine)
    )
    assert jnp.allclose(exact, summed, rtol=1e-8)
    wide = pg.LatentGuide.init(jnp.concatenate([Y, Y**2], axis=1), 5)
    model = pg.BayesianGPLVM(kernel, wide.mean[::2])
    assert jnp.isfinite(model.log_marginal(Y, wide, 0.05))
