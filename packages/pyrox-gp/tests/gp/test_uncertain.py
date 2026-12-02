"""Uncertain-input GP predictions, moved from gaussx with their tests (#605).

The test classes are gaussx's, unchanged except for their imports;
`test_equal_to_gaussx` checks the move bit for bit while gaussx still has its
copies (gaussx#910 removes them).
"""

import gaussx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pytest
from gaussx import CubatureIntegrator, GaussianState, MonteCarloIntegrator

from pyrox_gp import (
    uncertain_bgplvm_predict,
    uncertain_gp_predict,
    uncertain_gp_predict_mc,
    uncertain_svgp_predict,
    uncertain_vgp_predict,
)


def _rbf_kernel(x, y, lengthscale=1.0):
    """Simple RBF kernel."""
    diff = x - y
    return jnp.exp(-0.5 * jnp.sum(diff**2) / lengthscale**2)


def _make_state_1d():
    """1D uncertain input."""
    mean = jnp.array([0.0])
    cov = lx.MatrixLinearOperator(
        jnp.array([[0.1]]),
        lx.positive_semidefinite_tag,
    )
    return GaussianState(mean=mean, cov=cov)


def _make_Q_operator(K, S):
    """Build Q = K^{-1} S K^{-1} - K^{-1} densely."""
    K_inv = jnp.linalg.inv(K)
    Q = K_inv @ S @ K_inv - K_inv
    return lx.MatrixLinearOperator(Q)


class TestUncertainGPPredict:
    @pytest.mark.slow
    def test_returns_scalar_moments(self):
        """Should return scalar mean and variance."""
        state = _make_state_1d()
        X_train = jnp.array([[0.0], [1.0]])
        N_train = X_train.shape[0]

        # Build kernel matrix
        K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X_train))(X_train)
        K = K + 0.1 * jnp.eye(N_train)
        K_inv = lx.MatrixLinearOperator(jnp.linalg.inv(K))

        y_train = jnp.array([0.5, -0.3])
        alpha = jnp.linalg.solve(K, y_train)

        integrator = MonteCarloIntegrator(n_samples=2000, key=jax.random.key(0))

        mean, var = uncertain_gp_predict(
            _rbf_kernel, X_train, alpha, K_inv, state, integrator
        )
        assert mean.shape == ()
        assert var.shape == ()
        assert jnp.isfinite(mean)
        assert var >= 0


class TestUncertainGPPredictMC:
    def test_basic(self):
        """MC prediction should return finite moments."""
        state = _make_state_1d()

        def predict_fn(x):
            # Simple mock GP predictor
            return jnp.sum(x), jnp.array(0.1)

        mean, var = uncertain_gp_predict_mc(
            predict_fn,
            state,
            n_particles=200,
            key=jax.random.key(0),
        )
        assert mean.shape == ()
        assert var.shape == ()
        assert jnp.isfinite(mean)
        assert var >= 0

    def test_law_of_total_variance(self):
        """Variance should be >= mean of predictive variances."""
        mean_state = jnp.array([0.0])
        cov = lx.MatrixLinearOperator(
            jnp.array([[1.0]]),
            lx.positive_semidefinite_tag,
        )
        state = GaussianState(mean=mean_state, cov=cov)

        pred_var = 0.5

        def predict_fn(x):
            return jnp.sum(x), jnp.array(pred_var)

        _, var = uncertain_gp_predict_mc(
            predict_fn,
            state,
            n_particles=5000,
            key=jax.random.key(42),
        )
        # var = var(means) + mean(vars) >= mean(vars) = pred_var
        assert var >= pred_var - 0.1


class TestUncertainSVGPPredict:
    @pytest.mark.slow
    def test_returns_scalar_moments(self):
        """Should return scalar mean and variance."""
        state = _make_state_1d()
        M = 3
        Z = jnp.array([[0.0], [1.0], [2.0]])

        K_zz = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(Z))(Z)
        K_zz = K_zz + 0.01 * jnp.eye(M)
        S_u = 0.5 * jnp.eye(M)
        alpha = jnp.array([0.3, -0.1, 0.2])
        Q = _make_Q_operator(K_zz, S_u)

        integrator = MonteCarloIntegrator(n_samples=2000, key=jax.random.key(0))
        mean, var = uncertain_svgp_predict(_rbf_kernel, Z, alpha, Q, state, integrator)
        assert mean.shape == ()
        assert var.shape == ()
        assert jnp.isfinite(mean)
        assert var >= 0

    @pytest.mark.slow
    def test_zero_alpha_zero_mean(self):
        """With alpha=0, predictive mean should be zero."""
        state = _make_state_1d()
        M = 2
        Z = jnp.array([[0.0], [1.0]])

        K_zz = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(Z))(Z)
        K_zz = K_zz + 0.01 * jnp.eye(M)
        S_u = 0.5 * jnp.eye(M)
        alpha = jnp.zeros(M)
        Q = _make_Q_operator(K_zz, S_u)

        integrator = MonteCarloIntegrator(n_samples=2000, key=jax.random.key(0))
        mean, _ = uncertain_svgp_predict(_rbf_kernel, Z, alpha, Q, state, integrator)
        assert jnp.allclose(mean, 0.0, atol=0.1)

    def test_reduces_to_exact_gp_when_q_is_negative_k_inv(self):
        """SVGP matches exact uncertain GP when Z=X and Q=-K^{-1}."""
        state = _make_state_1d()
        X_train = jnp.array([[0.0], [1.0], [2.0]])

        K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X_train))(X_train)
        K = K + 0.1 * jnp.eye(X_train.shape[0])
        K_inv_dense = jnp.linalg.inv(K)
        K_inv = lx.MatrixLinearOperator(K_inv_dense)

        y = jnp.array([0.5, -0.3, 0.1])
        alpha = jnp.linalg.solve(K, y)
        Q = lx.MatrixLinearOperator(-K_inv_dense)

        mean_gp, var_gp = uncertain_gp_predict(
            _rbf_kernel,
            X_train,
            alpha,
            K_inv,
            state,
            MonteCarloIntegrator(n_samples=5000, key=jax.random.key(42)),
        )
        mean_svgp, var_svgp = uncertain_svgp_predict(
            _rbf_kernel,
            X_train,
            alpha,
            Q,
            state,
            MonteCarloIntegrator(n_samples=5000, key=jax.random.key(42)),
        )

        assert jnp.allclose(mean_gp, mean_svgp, atol=0.15)
        assert jnp.allclose(var_gp, var_svgp, atol=0.15)


class TestUncertainVGPPredict:
    def test_returns_scalar_moments(self):
        """Should return scalar mean and variance."""
        state = _make_state_1d()
        N_train = 3
        X_train = jnp.array([[0.0], [1.0], [2.0]])

        K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X_train))(X_train)
        K = K + 0.1 * jnp.eye(N_train)
        S = 0.5 * jnp.eye(N_train)
        m = jnp.array([0.5, -0.3, 0.1])
        alpha = jnp.linalg.solve(K, m)
        Q = _make_Q_operator(K, S)

        integrator = MonteCarloIntegrator(n_samples=2000, key=jax.random.key(0))
        mean, var = uncertain_vgp_predict(
            _rbf_kernel, X_train, alpha, Q, state, integrator
        )
        assert mean.shape == ()
        assert var.shape == ()
        assert jnp.isfinite(mean)
        assert var >= 0

    def test_reduces_to_exact_gp_when_q_is_negative_k_inv(self):
        """VGP matches exact uncertain GP when Q=-K^{-1}."""
        state = _make_state_1d()
        X_train = jnp.array([[0.0], [1.0], [2.0]])

        K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X_train))(X_train)
        K = K + 0.1 * jnp.eye(X_train.shape[0])
        K_inv_dense = jnp.linalg.inv(K)
        K_inv = lx.MatrixLinearOperator(K_inv_dense)

        y = jnp.array([0.5, -0.3, 0.1])
        alpha = jnp.linalg.solve(K, y)
        Q = lx.MatrixLinearOperator(-K_inv_dense)

        mean_gp, var_gp = uncertain_gp_predict(
            _rbf_kernel,
            X_train,
            alpha,
            K_inv,
            state,
            MonteCarloIntegrator(n_samples=5000, key=jax.random.key(7)),
        )
        mean_vgp, var_vgp = uncertain_vgp_predict(
            _rbf_kernel,
            X_train,
            alpha,
            Q,
            state,
            MonteCarloIntegrator(n_samples=5000, key=jax.random.key(7)),
        )

        assert jnp.allclose(mean_gp, mean_vgp, atol=0.15)
        assert jnp.allclose(var_gp, var_vgp, atol=0.15)


class TestUncertainBGPLVMPredict:
    def test_multi_output_shapes(self):
        """Should return (D_out,) mean and variance."""
        state = _make_state_1d()
        N_train = 3
        D_out = 4
        X_train = jnp.array([[0.0], [1.0], [2.0]])

        K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X_train))(X_train)
        K = K + 0.1 * jnp.eye(N_train)
        K_inv = lx.MatrixLinearOperator(jnp.linalg.inv(K))

        Y = jax.random.normal(jax.random.key(1), (N_train, D_out))
        alpha = jnp.linalg.solve(K, Y)

        integrator = MonteCarloIntegrator(n_samples=2000, key=jax.random.key(0))
        mean, var = uncertain_bgplvm_predict(
            _rbf_kernel, X_train, alpha, K_inv, state, integrator
        )
        assert mean.shape == (D_out,)
        assert var.shape == (D_out,)
        assert jnp.all(jnp.isfinite(mean))
        assert jnp.all(var >= 0)

    def test_zero_alpha_zero_mean(self):
        """With alpha=0, all output means should be zero."""
        state = _make_state_1d()
        N_train = 2
        D_out = 3
        X_train = jnp.array([[0.0], [1.0]])

        K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X_train))(X_train)
        K = K + 0.1 * jnp.eye(N_train)
        K_inv = lx.MatrixLinearOperator(jnp.linalg.inv(K))
        alpha = jnp.zeros((N_train, D_out))

        integrator = MonteCarloIntegrator(n_samples=2000, key=jax.random.key(0))
        mean, _ = uncertain_bgplvm_predict(
            _rbf_kernel, X_train, alpha, K_inv, state, integrator
        )
        assert jnp.allclose(mean, 0.0, atol=0.1)

    def test_single_output_matches_gp(self):
        """With D_out=1, should be consistent with uncertain_gp_predict."""
        state = _make_state_1d()
        N_train = 3
        X_train = jnp.array([[0.0], [1.0], [2.0]])

        K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X_train))(X_train)
        K = K + 0.1 * jnp.eye(N_train)
        K_inv = lx.MatrixLinearOperator(jnp.linalg.inv(K))
        y = jnp.array([0.5, -0.3, 0.1])
        alpha_1d = jnp.linalg.solve(K, y)

        integrator = MonteCarloIntegrator(n_samples=5000, key=jax.random.key(42))

        # Exact GP prediction
        mean_gp, var_gp = uncertain_gp_predict(
            _rbf_kernel, X_train, alpha_1d, K_inv, state, integrator
        )

        # BGPLVM with D_out=1
        alpha_2d = alpha_1d[:, None]
        integrator2 = MonteCarloIntegrator(n_samples=5000, key=jax.random.key(42))
        mean_bg, var_bg = uncertain_bgplvm_predict(
            _rbf_kernel, X_train, alpha_2d, K_inv, state, integrator2
        )

        assert jnp.allclose(mean_gp, mean_bg[0], atol=0.15)
        assert jnp.allclose(var_gp, var_bg[0], atol=0.15)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_mc_preserves_dtype(dtype):
    """From gaussx's dtype-preservation suite: the MC moments keep the input dtype."""
    state = GaussianState(
        jnp.zeros(2, dtype),
        lx.MatrixLinearOperator(jnp.eye(2, dtype=dtype), lx.positive_semidefinite_tag),
    )
    moments = uncertain_gp_predict_mc(
        lambda x: (jnp.sum(x), jnp.sum(x**2)), state, n_particles=8, key=jr.key(5)
    )
    assert all(moment.dtype == dtype for moment in moments)



@pytest.mark.skipif(
    not hasattr(gaussx, "uncertain_gp_predict"),
    reason="gaussx no longer carries its copies (gaussx#910)",
)
def test_equal_to_gaussx():
    """The moved predictions equal gaussx's to the bit on the same inputs."""
    import pyrox_gp

    state = GaussianState(
        jnp.array([0.2, -0.1]),
        lx.MatrixLinearOperator(
            jnp.array([[0.3, 0.05], [0.05, 0.2]]), lx.positive_semidefinite_tag
        ),
    )
    X = jr.normal(jr.key(0), (4, 2))
    K = jax.vmap(lambda x: jax.vmap(lambda y: _rbf_kernel(x, y))(X))(X)
    K_inv = lx.MatrixLinearOperator(jnp.linalg.inv(K + 0.1 * jnp.eye(4)))
    alpha = jr.normal(jr.key(1), (4,))
    alphas = jr.normal(jr.key(2), (4, 3))
    rule = CubatureIntegrator()
    calls = {
        "uncertain_gp_predict": (_rbf_kernel, X, alpha, K_inv, state, rule),
        "uncertain_svgp_predict": (_rbf_kernel, X, alpha, K_inv, state, rule),
        "uncertain_vgp_predict": (_rbf_kernel, X, alpha, K_inv, state, rule),
        "uncertain_bgplvm_predict": (_rbf_kernel, X, alphas, K_inv, state, rule),
    }
    for name, args in calls.items():
        ours = getattr(pyrox_gp, name)(*args)
        theirs = getattr(gaussx, name)(*args)
        for got, ref in zip(ours, theirs, strict=True):
            assert jnp.array_equal(got, ref), name

    def predict_fn(x):
        return jnp.sum(x), jnp.sum(x**2)

    ours = uncertain_gp_predict_mc(predict_fn, state, n_particles=16, key=jr.key(3))
    theirs = gaussx.uncertain_gp_predict_mc(
        predict_fn, state, n_particles=16, key=jr.key(3)
    )
    for got, ref in zip(ours, theirs, strict=True):
        assert jnp.array_equal(got, ref)


def test_mc_rejects_zero_particles():
    """gaussx#753: zero particles raised nothing and returned NaN moments."""
    state = GaussianState(jnp.zeros(2), lx.DiagonalLinearOperator(jnp.ones(2)))
    with pytest.raises(ValueError, match="n_particles"):
        uncertain_gp_predict_mc(
            lambda x: (x[0], x[0] ** 2), state, n_particles=0, key=jr.key(0)
        )
