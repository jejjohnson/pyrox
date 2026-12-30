"""The warp numerics that pyrox-gp and pyrox-ssm share."""

import jax.numpy as jnp
import pytest
from pyrox_gauss._warp import _pushforward_moments, _require_elementwise


def test_pushforward_moments_match_the_lognormal() -> None:
    mean = jnp.array([[-0.5, 0.2], [1.0, 3.0]])
    var = jnp.array([[0.3, 1.0], [0.01, 2.0]])
    got = _pushforward_moments(jnp.exp, mean, var, order=30)
    # exp(f) for f ~ N(μ, σ²) is lognormal: mean e^{μ+σ²/2}, var (e^{σ²}−1) e^{2μ+σ²}
    expected_mean = jnp.exp(mean + var / 2)
    expected_var = jnp.expm1(var) * jnp.exp(2 * mean + var)
    assert jnp.allclose(got[0], expected_mean, rtol=1e-10)
    assert jnp.allclose(got[1], expected_var, rtol=1e-10)


class _Linear:
    """A warp ``y = A z`` with flowjax's interface."""

    shape = (2,)

    def __init__(self, matrix) -> None:
        self.matrix = jnp.asarray(matrix)

    def transform(self, x):
        return self.matrix @ x


def test_only_a_diagonal_warp_is_elementwise() -> None:
    value = jnp.ones((3, 2))
    diagonal = _Linear([[2.0, 0.0], [0.0, -1.0]])
    assert jnp.all(_require_elementwise(diagonal, value) == value)
    # a permutation has the log-determinant of the identity
    with pytest.raises(RuntimeError, match="mixes the outputs"):
        _require_elementwise(_Linear([[0.0, 1.0], [1.0, 0.0]]), value)


def test_a_warp_that_mixes_only_in_the_tail_raises_where_it_is_used() -> None:
    class Shear(_Linear):
        def transform(self, x):
            return x.at[1].add(3.0 * jnp.maximum(x[0] - 1.0, 0.0))

    with pytest.raises(RuntimeError, match="mixes the outputs"):
        _require_elementwise(Shear(jnp.eye(2)), jnp.array([[0.0, 0.0], [2.0, 0.0]]))
