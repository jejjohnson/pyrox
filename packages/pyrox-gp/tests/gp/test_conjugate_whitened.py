"""Natural-gradient steps on the whitened inducing values (gh-819)."""

import gaussx_infer
import jax.numpy as jnp
import jax.random as jr
import pyrox_gp as pg
import pytest


N, M = 40, 8
X = jnp.linspace(0.0, 6.0, N)[:, None]
Z = jnp.linspace(0.0, 6.0, M)[:, None]
FIELD = jnp.sin(2.0 * X[:, 0])
RULE = gaussx_infer.GaussHermiteIntegrator(order=20)


def _prior():
    return pg.SparseGPPrior(pg.RBF(init_variance=1.0, init_lengthscale=1.0), Z=Z)


def _marginals(guide):
    return jnp.stack(_prior().condition(guide).predict(X))


def test_gaussian_noise_is_solved_in_one_step():
    y = FIELD + 0.2 * jr.normal(jr.key(0), (N,))
    likelihood = pg.GaussianLikelihood(0.04)
    step = pg.ConjugateVI().step
    guide = step(_prior(), pg.WhitenedGuide.init(M), likelihood, X, y)
    exact = step(_prior(), pg.NaturalGuide.init(M), likelihood, X, y)
    assert isinstance(guide, pg.WhitenedGuide)
    assert jnp.allclose(guide.scale_tril, jnp.tril(guide.scale_tril))
    assert jnp.allclose(_marginals(guide), _marginals(exact), atol=1e-6)
    again = step(_prior(), guide, likelihood, X, y)
    assert jnp.allclose(again.mean, guide.mean, atol=1e-6)
    assert jnp.allclose(again.scale_tril, guide.scale_tril, atol=1e-6)


def _start_at_the_prior():
    # q(u) = p(u), the same posterior in both coordinates
    K = _prior().inducing_operator().as_matrix()
    natural = pg.NaturalGuide(nat1=jnp.zeros(M), nat2=-0.5 * jnp.linalg.inv(K))
    return natural, pg.WhitenedGuide.init(M)


@pytest.mark.parametrize("num_data", [None, 4 * N])
def test_same_path_as_the_natural_guide_for_fixed_settings(num_data):
    y = (FIELD > 0).astype(float)
    step = pg.ConjugateVI(damping=0.5, integrator=RULE).step
    natural, whitened = _start_at_the_prior()
    for _ in range(10):
        args = pg.BernoulliLikelihood(), X, y
        natural = step(_prior(), natural, *args, num_data=num_data)
        whitened = step(_prior(), whitened, *args, num_data=num_data)
        assert jnp.allclose(_marginals(whitened), _marginals(natural), atol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_outliers_keep_a_proper_covariance(dtype):
    y = FIELD.at[::5].add(8.0).astype(dtype)
    kernel = pg.RBF(init_variance=dtype(1.0), init_lengthscale=dtype(1.0))
    prior = pg.SparseGPPrior(kernel, Z=Z.astype(dtype))
    guide = pg.WhitenedGuide(jnp.zeros(M, dtype), jnp.eye(M, dtype=dtype))
    likelihood = pg.StudentTLikelihood(df=4.0, scale=0.1)
    step = pg.ConjugateVI(damping=0.3, integrator=RULE).step
    bounds = []
    for _ in range(20):
        guide = step(prior, guide, likelihood, X.astype(dtype), y)
        assert guide.scale_tril.dtype == dtype
        assert jnp.isfinite(guide.scale_tril).all()
        assert (jnp.diagonal(guide.scale_tril) > 0).all()
        bound = pg.svgp_elbo(
            prior, guide, likelihood, X.astype(dtype), y, integrator=RULE
        )
        bounds.append(float(bound))
    assert bounds[-1] > bounds[0]


def test_entries_above_the_diagonal_are_not_read():
    # An optimiser fills them; the step without damping must not change q, and
    # the bound must be that of the q that predicts
    root = jnp.eye(M) + 0.3 * jr.normal(jr.key(1), (M, M))
    trained = pg.WhitenedGuide(mean=jnp.ones(M), scale_tril=root)
    likelihood = pg.GaussianLikelihood(0.04)
    same = pg.ConjugateVI(0.0).step(_prior(), trained, likelihood, X, FIELD)
    assert jnp.allclose(_marginals(same), _marginals(trained))
    bounds = [
        pg.svgp_elbo(_prior(), guide, likelihood, X, FIELD) for guide in (same, trained)
    ]
    assert jnp.allclose(*bounds)


def test_another_guide_raises():
    with pytest.raises(TypeError, match="NaturalGuide or a WhitenedGuide"):
        pg.ConjugateVI().step(
            _prior(), pg.FullRankGuide.init(M), pg.GaussianLikelihood(0.1), X, FIELD
        )
