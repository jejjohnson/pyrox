"""New readings from the marginals of a field (gh-814)."""

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpyro.distributions as nd
import pyrox_gp as pg
import pytest


MEAN = jnp.array([-1.0, 0.3, 2.0])
VAR = jnp.array([0.2, 1.0, 0.05])
Y = jnp.array([1.0, 0.0, 3.0])


def _gamma(f, theta, data):
    return nd.Gamma(theta["shape"], jnp.exp(-f))


def _on_a_grid(dist, y):
    """Moments and log density of a reading by a dense sum over the field."""
    f = MEAN[:, None] + jnp.sqrt(VAR)[:, None] * jnp.linspace(-12.0, 12.0, 20_001)
    weights = jnp.exp(nd.Normal(MEAN[:, None], jnp.sqrt(VAR)[:, None]).log_prob(f))
    weights = weights / weights.sum(axis=1, keepdims=True)
    given_f = dist(f)
    mean = (weights * given_f.mean).sum(axis=1)
    second = (weights * (given_f.variance + given_f.mean**2)).sum(axis=1)
    density = (weights * jnp.exp(given_f.log_prob(y[:, None]))).sum(axis=1)
    return mean, second - mean**2, jnp.log(density)


def _check(likelihood, dist, y, rtol=1e-6):
    mean, var, density = _on_a_grid(dist, y)
    got_mean, got_var = pg.predict_readings(likelihood, MEAN, VAR)
    assert jnp.allclose(got_mean, mean, rtol=rtol)
    assert jnp.allclose(got_var, var, rtol=rtol)
    got = pg.predictive_log_density(likelihood, y, MEAN, VAR)
    assert jnp.allclose(got, density, rtol=rtol)


@pytest.mark.parametrize(
    ("likelihood", "dist", "y"),
    [
        (pg.GaussianLikelihood(0.3), lambda f: nd.Normal(f, 0.3**0.5), Y),
        (pg.BernoulliLikelihood(), lambda f: nd.Bernoulli(logits=f), Y.clip(0, 1)),
        (
            pg.BernoulliLikelihood(link="probit"),
            lambda f: nd.Bernoulli(jsp.special.ndtr(f)),
            Y.clip(0, 1),
        ),
        (pg.PoissonLikelihood(), lambda f: nd.Poisson(jnp.exp(f)), Y),
        (
            pg.DistLikelihood(_gamma, {"shape": 1.7}),
            lambda f: nd.Gamma(1.7, jnp.exp(-f)),
            Y + 0.5,
        ),
    ],
    ids=["gaussian", "logit", "probit", "poisson", "gamma"],
)
def test_readings_match_a_dense_sum(likelihood, dist, y):
    _check(likelihood, dist, y)


def test_student_t_matches_a_dense_sum():
    likelihood = pg.StudentTLikelihood(df=4.0, scale=1.0)
    _check(likelihood, lambda f: nd.StudentT(4.0, f, 1.0), Y, rtol=1e-4)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_precise_instrument_far_from_the_prediction(dtype):
    # Points placed under the field alone give -71542 for the first place
    mean = jnp.array([-40.0, -1.0, 0.0], dtype)
    var = jnp.array([0.1, 0.2, 0.0], dtype)
    y = jnp.array([1.0, 1.0, 0.1], dtype)
    numeric = pg.predictive_log_density(
        pg.DistLikelihood(lambda f: nd.Normal(f, 0.1)), y, mean, var
    )
    exact = pg.predictive_log_density(pg.GaussianLikelihood(0.01), y, mean, var)
    assert numeric.dtype == dtype
    assert jnp.allclose(numeric, exact, rtol=1e-3)


def test_poisson_moments_are_log_normal():
    mean, var = pg.predict_readings(pg.PoissonLikelihood(), MEAN, VAR)
    rate = jnp.exp(MEAN + VAR / 2)
    assert jnp.allclose(mean, rate)
    assert jnp.allclose(var, rate + rate**2 * jnp.expm1(VAR))


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_bernoulli_probabilities_add_up_to_one(link):
    likelihood = pg.BernoulliLikelihood(link=link)
    no, yes = (
        pg.predictive_log_density(likelihood, jnp.full(3, value), MEAN, VAR)
        for value in (0.0, 1.0)
    )
    assert jnp.allclose(jnp.exp(no) + jnp.exp(yes), 1.0)
    chance, var = pg.predict_readings(likelihood, MEAN, VAR)
    assert jnp.allclose(chance, jnp.exp(yes))
    assert jnp.allclose(var, chance * (1 - chance))


@pytest.mark.parametrize(
    "likelihood",
    [
        pg.GaussianLikelihood(0.1),
        pg.StudentTLikelihood(df=4.0, scale=0.1),
        pg.BernoulliLikelihood(link="probit"),
        pg.DistLikelihood(lambda f: nd.Normal(f, 0.1)),
    ],
    ids=["gaussian", "student_t", "probit", "dist"],
)
def test_a_reading_far_in_the_tail_is_finite_in_float32(likelihood):
    mean, var = jnp.array([-40.0], jnp.float32), jnp.array([0.1], jnp.float32)
    y = jnp.ones(1, jnp.float32)
    density = pg.predictive_log_density(likelihood, y, mean, var)
    assert density.dtype == jnp.float32
    assert jnp.isfinite(density).all()
    slope = jax.grad(lambda m: pg.predictive_log_density(likelihood, y, m, var).sum())(
        mean
    )
    assert jnp.isfinite(slope).all()


def test_moments_keep_float32():
    mean, var = MEAN.astype(jnp.float32), VAR.astype(jnp.float32)
    for likelihood in (pg.PoissonLikelihood(), pg.GaussianLikelihood(0.1)):
        for moment in pg.predict_readings(likelihood, mean, var):
            assert moment.dtype == jnp.float32


def test_an_exposure_scales_the_count():
    litres = jnp.array([1.0, 2.0, 0.5])
    likelihood = pg.DistLikelihood(lambda f, t, d: nd.Poisson(d["litres"] * jnp.exp(f)))
    mean, var = pg.predict_readings(likelihood, MEAN, VAR, data={"litres": litres})
    shifted = pg.predict_readings(pg.PoissonLikelihood(), MEAN + jnp.log(litres), VAR)
    assert jnp.allclose(mean, shifted[0])
    assert jnp.allclose(var, shifted[1])
    density = pg.predictive_log_density(
        likelihood, Y, MEAN, VAR, data={"litres": litres}
    )
    expected = pg.predictive_log_density(
        pg.PoissonLikelihood(), Y, MEAN + jnp.log(litres), VAR
    )
    assert jnp.allclose(density, expected)


def test_noise_per_place():
    noise = jnp.array([0.1, 0.2, 0.3])
    _, var = pg.predict_readings(pg.GaussianLikelihood(noise), MEAN, VAR)
    assert jnp.allclose(var, VAR + noise)
    likelihood = pg.StudentTLikelihood(df=5.0, scale=noise)
    _, var = pg.predict_readings(likelihood, MEAN, VAR)
    assert jnp.allclose(var, VAR + noise**2 * 5 / 3)


class _OnlyADensity(pg.Likelihood):
    def log_prob(self, f, y):
        return nd.Laplace(f, 1.0).log_prob(y).sum()


def test_a_density_alone_gives_a_score_but_no_moments():
    likelihood = _OnlyADensity()
    same = pg.DistLikelihood(lambda f: nd.Laplace(f, 1.0))
    assert jnp.allclose(
        pg.predictive_log_density(likelihood, Y, MEAN, VAR),
        pg.predictive_log_density(same, Y, MEAN, VAR),
    )
    with pytest.raises(TypeError, match="no site_distribution"):
        pg.predict_readings(likelihood, MEAN, VAR)


def test_data_nobody_reads_raises():
    for likelihood in (
        pg.PoissonLikelihood(),
        pg.GaussianLikelihood(0.1),
        pg.DistLikelihood(lambda f: nd.Poisson(jnp.exp(f))),
    ):
        with pytest.raises(TypeError, match="would ignore data="):
            pg.predict_readings(likelihood, MEAN, VAR, data={"area": Y})
        with pytest.raises(TypeError, match="would ignore data="):
            pg.predictive_log_density(likelihood, Y, MEAN, VAR, data={"area": Y})
