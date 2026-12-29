"""A fitted GP is only its arrays, and a sparse one is factored once."""

import io
import pickle

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro.distributions as dist
import pyrox_gp as pg
import pytest
from gaussx_linalg import CGSolver
from numpyro import handlers
from pyrox._core import pyrox_method


N, M = 24, 6
X = jnp.linspace(0.0, 6.0, N)[:, None]
X_STAR = jnp.linspace(0.2, 5.7, 5)[:, None]
Y = jnp.sin(X[:, 0])
Z = jnp.linspace(0.0, 6.0, M)[:, None]
ROOT = 0.3 * jnp.eye(M) + 0.02 * jnp.tril(jnp.ones((M, M)))
MEAN = jnp.sin(Z[:, 0])


def _kernel():
    return pg.RBF(init_lengthscale=0.9) + pg.Matern(init_lengthscale=2.0)


def _natural():
    precision = jnp.linalg.inv(ROOT @ ROOT.T)
    return pg.NaturalGuide(nat1=precision @ MEAN, nat2=-0.5 * precision)


GUIDES = {
    "full": pg.FullRankGuide(mean=MEAN, scale_tril=ROOT),
    "mean_field": pg.MeanFieldGuide(mean=MEAN, scale=jnp.full(M, 0.2)),
    "whitened": pg.WhitenedGuide(mean=MEAN, scale_tril=ROOT),
    "natural": _natural(),
    "delta": pg.DeltaGuide(loc=MEAN),
    "decoupled_twice": pg.DecoupledGuide(
        base=pg.DecoupledGuide(
            base=pg.WhitenedGuide(mean=MEAN[:3], scale_tril=ROOT[:3, :3]),
            weights=jnp.array([0.5, -0.4]),
        ),
        weights=jnp.array([0.3]),
    ),
    "decoupled": pg.DecoupledGuide(
        base=pg.WhitenedGuide(mean=MEAN[:4], scale_tril=ROOT[:4, :4]),
        weights=jnp.array([0.4, -0.2]),
    ),
}


def _lmc():
    return pg.LMCKernel(
        kernels=(pg.RBF(pyrox_name="a"), pg.Matern(pyrox_name="b")),
        mixing=jnp.array([[1.0, 0.2], [0.5, -0.7]]),
    )


def _outputs():
    return jnp.stack([Y, jnp.cos(X[:, 0])], axis=-1)


FITS = {
    "exact": lambda: pg.GPPrior(_kernel(), X).condition(Y, 0.1),
    "exact_masked": lambda: pg.GPPrior(_kernel(), X).condition(
        Y, 0.1, mask=jnp.arange(N) % 3 > 0
    ),
    "sparse": lambda: pg.SparseGPPrior(_kernel(), Z=Z).condition(GUIDES["full"]),
    "sparse_solver": lambda: pg.SparseGPPrior(_kernel(), Z=Z).condition(
        pg.FullRankGuide(mean=MEAN, scale_tril=ROOT, solver=CGSolver())
    ),
    "non_gaussian": lambda: pg.GPPrior(_kernel(), X).condition_nongauss(
        pg.PoissonLikelihood(),
        jnp.round(jnp.exp(Y)),
        strategy=pg.LaplaceInference(),
    ),
    "multi_output": lambda: pg.MultiOutputGPPrior(_lmc(), X).condition(_outputs(), 0.1),
    "multi_output_sparse": lambda: pg.MultiOutputSparseGPPrior(
        _lmc(), pg.SharedInducingPoints(locations=Z)
    ).condition(pg.FullRankGuide.init(2 * M)),
}


def _assert_same(copy, fitted, x=X_STAR, **tolerance):
    for new, old in zip(copy.predict(x), fitted.predict(X_STAR), strict=True):
        assert jnp.allclose(new, old, **tolerance)


@pytest.mark.parametrize("name", FITS)
def test_a_copy_of_a_fitted_gp_predicts_the_same(name):
    fitted = FITS[name]()
    _assert_same(pickle.loads(pickle.dumps(fitted)), fitted)
    _assert_same(eqx.filter_jit(lambda: FITS[name]())(), fitted, atol=1e-6)

    file = io.BytesIO()
    eqx.tree_serialise_leaves(file, fitted)
    file.seek(0)
    empty = jax.tree.map(lambda a: jnp.zeros_like(a) if eqx.is_array(a) else a, fitted)
    _assert_same(eqx.tree_deserialise_leaves(file, empty), fitted)

    single = jax.tree.map(
        lambda a: a.astype(jnp.float32) if eqx.is_inexact_array(a) else a, fitted
    )
    # an iterative solver in float32 stops earlier
    _assert_same(single, fitted, x=X_STAR.astype(jnp.float32), atol=2e-3)


def test_a_prior_on_a_hyperparameter_is_drawn_once_per_fit():
    def kernel():
        k = pg.RBF()
        k.set_prior("lengthscale", dist.LogNormal(0.0, 0.5))
        return k

    for fit in (
        lambda: pg.GPPrior(kernel(), X).condition(Y, 0.1),
        lambda: pg.SparseGPPrior(kernel(), Z=Z).condition(GUIDES["full"]),
    ):
        with handlers.seed(rng_seed=0), handlers.trace() as trace:
            fitted = fit()
            first, second = fitted.predict(X_STAR), fitted.predict(X_STAR)
        assert [s for s in trace if "lengthscale" in s] == ["RBF.lengthscale"]
        assert jnp.array_equal(first[0], second[0])
        # the kernel that the fit keeps is the one of the draw
        drawn = trace["RBF.lengthscale"]["value"]
        assert jnp.allclose(fitted.prior.kernel.lengthscale, drawn)


@pytest.mark.parametrize("name", GUIDES)
def test_the_kept_factor_gives_the_moments_of_the_guide(name):
    guide = GUIDES[name]
    prior = pg.SparseGPPrior(_kernel(), Z=Z, mean_fn=lambda x: x[:, 0])
    fitted = prior.condition(guide)
    assert fitted.moments is not None
    K_zz, K_xz, K_diag = prior.predictive_blocks(X_STAR)
    mean, var = guide.predict(K_xz, K_zz, K_diag)
    got_mean, got_var = fitted.predict(X_STAR)
    # two routes over the same matrices, condition number about 1e2
    assert jnp.allclose(got_mean, mean + X_STAR[:, 0], atol=1e-9)
    assert jnp.allclose(got_var, var, atol=1e-9)

    K_star = prior.kernel(X_STAR, X_STAR)
    joint_mean, joint = guide.predict_joint(K_xz, K_zz, K_star)
    got_mean, got = fitted.moments.predict_joint(K_xz, K_star)
    assert jnp.allclose(got_mean, joint_mean, atol=1e-9)
    assert jnp.allclose(got, joint, atol=1e-8)


@pytest.mark.parametrize("kernel", [pg.RBF, pg.Matern])
def test_inducing_features_take_the_kernel_of_the_fit(kernel):
    fourier = pg.FourierInducingFeatures.init(in_features=1, num_basis_per_dim=M, L=8.0)
    path = jnp.eye(9, k=1) + jnp.eye(9, k=-1)
    graph = pg.LaplacianInducingFeatures.fit(path, num_basis=M)
    for features, x in ((fourier, X_STAR), (graph, jnp.arange(5))):
        prior = pg.SparseGPPrior(kernel(), inducing=features)
        K_zz, K_xz = features.K_uu(prior.kernel), features.k_ux(x, prior.kernel)
        guide = GUIDES["whitened"]
        fitted = prior.condition(guide)
        K_diag = jnp.ones(5)
        want = guide.predict(K_xz, K_zz, K_diag)
        assert jnp.allclose(features.k_ux(x, fitted.prior.kernel), K_xz)
        for got, value in zip(fitted.moments.predict(K_xz, K_diag), want, strict=True):
            assert jnp.allclose(got, value, atol=1e-6)


@pytest.mark.parametrize("name", GUIDES)
def test_predict_runs_no_factorisation(name):
    fitted = pg.SparseGPPrior(_kernel(), Z=Z).condition(GUIDES[name])
    for call in (fitted.predict, fitted.predict_joint, fitted.predict_components):
        assert "cholesky" not in str(jax.make_jaxpr(call)(X_STAR))


def test_gradients_go_through_the_kept_factor():
    def loss(root, through_fit):
        prior = pg.SparseGPPrior(pg.RBF(), Z=Z)
        guide = pg.WhitenedGuide(mean=MEAN, scale_tril=root)
        if through_fit:
            mean, var = prior.condition(guide).predict(X_STAR)
        else:
            K_zz, K_xz, K_diag = prior.predictive_blocks(X_STAR)
            mean, var = guide.predict(K_xz, K_zz, K_diag)
        return jnp.sum(mean**2) + jnp.sum(jnp.log(var))

    root = ROOT + 0.01 * jr.normal(jr.key(0), (M, M))
    assert jnp.allclose(
        jax.grad(loss)(root, True), jax.grad(loss)(root, False), atol=1e-9
    )


def test_a_subclass_with_its_own_predict_keeps_it():
    class Doubled(pg.FullRankGuide):
        def predict(self, K_xz, K_zz_op, K_xx_diag):
            mean, var = super().predict(K_xz, K_zz_op, K_xx_diag)
            return 2 * mean, var

    prior = pg.SparseGPPrior(pg.RBF(), Z=Z)
    plain = prior.condition(GUIDES["full"]).predict(X_STAR)
    doubled = prior.condition(Doubled(MEAN, ROOT)).predict(X_STAR)
    assert jnp.allclose(doubled[0], 2 * plain[0], atol=1e-9)


def test_a_guide_of_another_class_still_works():
    class Plain(eqx.Module):
        inner: pg.FullRankGuide

        def predict(self, K_xz, K_zz_op, K_xx_diag):
            return self.inner.predict(K_xz, K_zz_op, K_xx_diag)

    prior = pg.SparseGPPrior(pg.RBF(), Z=Z)
    fitted = prior.condition(Plain(GUIDES["full"]))
    assert fitted.moments is None
    _assert_same(fitted, prior.condition(GUIDES["full"]), atol=1e-9)


class _Scaled(pg.RBF):
    """Another kernel than the ``_frozen_cls`` that it inherits."""

    @pyrox_method
    def __call__(self, X1, X2):
        return 4.0 * super().__call__(X1, X2)

    @pyrox_method
    def diag(self, X):
        return 4.0 * super().diag(X)


def test_a_kernel_without_a_plain_twin_is_kept_as_it_is():
    plain = 4.0 * kl.RBF()
    for fit in (
        lambda k: pg.GPPrior(k, X).condition(Y, 0.1),
        lambda k: pg.SparseGPPrior(k, Z=Z).condition(GUIDES["full"]),
    ):
        _assert_same(fit(_Scaled()), fit(plain), atol=1e-9)

    scaled, other = _Scaled(), pg.RBF(pyrox_name="other")
    for kernel in (scaled, other):
        kernel.set_prior("lengthscale", dist.LogNormal(0.0, 0.5))
    with handlers.seed(rng_seed=0), handlers.trace() as trace:
        fitted = pg.SparseGPPrior(scaled + other, Z=Z).condition(GUIDES["whitened"])
        assert not trace
        fitted.predict(X_STAR)
    assert len([s for s in trace if "lengthscale" in s]) == 2
