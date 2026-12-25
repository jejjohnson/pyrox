"""Tests for the lineax structure functions of `KernelOperator` (pyrox#554)."""

from __future__ import annotations

import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import pytest
from pyrox_gp import Matern
from pyrox_gp._kernel_operator import KernelOperator, matrix_free_operator


jax.config.update("jax_enable_x64", True)

X = jr.uniform(jr.key(0), (60, 2))
KERNEL = Matern(nu=1.5).frozen()


def test_lineax_structure_functions():
    operator = KernelOperator(KERNEL, X)
    dense = KERNEL(X, X)
    # lx.conj raised NotImplementedError before pyrox#554
    assert lx.conj(operator) is operator
    noisy = matrix_free_operator(KERNEL, X, jnp.asarray(0.1))
    np.testing.assert_allclose(
        lx.conj(noisy).as_matrix(), noisy.as_matrix(), rtol=1e-12
    )
    assert lx.materialise(operator) is operator
    assert lx.linearise(operator) is operator
    np.testing.assert_allclose(lx.diagonal(operator), jnp.diag(dense), rtol=1e-12)
    diagonal, lower, upper = lx.tridiagonal(operator)
    np.testing.assert_allclose(diagonal, jnp.diag(dense), rtol=1e-12)
    np.testing.assert_allclose(lower, jnp.diag(dense, k=-1), rtol=1e-12)
    np.testing.assert_allclose(upper, jnp.diag(dense, k=1), rtol=1e-12)
    assert lx.is_symmetric(operator)
    assert lx.is_positive_semidefinite(operator)
    assert not lx.is_negative_semidefinite(operator)
    assert not lx.is_diagonal(operator)
    assert not lx.is_tridiagonal(operator)
    assert not lx.has_unit_diagonal(operator)
    assert not lx.is_lower_triangular(operator)
    assert not lx.is_upper_triangular(operator)


SOLVERS = {
    "cg": gaussx_linalg.CGSolver(rtol=1e-8, atol=1e-8),
    "minres": gaussx_linalg.MINRESSolver(rtol=1e-8, atol=1e-8),
    "lsmr": gaussx_linalg.LSMRSolver(atol=1e-10, btol=1e-10, max_steps=4000),
    "bbmm": gaussx_linalg.BBMMSolver(rtol=1e-8, atol=1e-8),
    "preconditioned_cg": gaussx_linalg.PreconditionedCGSolver(
        preconditioner_rank=20, shift=0.1, rtol=1e-8, atol=1e-8
    ),
    # reads rows, through gaussx_linalg.submatrix, instead of products
    "dual_descent": gaussx_linalg.StochasticDualDescentSolver(
        jr.key(0), passes=800, batch_size=10, rtol=1e-8
    ),
}


@pytest.mark.parametrize("name", list(SOLVERS))
def test_every_solver_runs_matrix_free(name):
    # K + 0.1 I, matrix-free: each solver reaches K̂⁻¹ y to its tolerance.
    # LSMR failed in lx.conj before pyrox#554.
    operator = matrix_free_operator(KERNEL, X, jnp.asarray(0.1))
    rhs = jnp.sin(6.0 * X[:, 0])
    expected = jnp.linalg.solve(operator.as_matrix(), rhs)
    solution = SOLVERS[name].solve(operator, rhs)
    np.testing.assert_allclose(solution, expected, rtol=1e-5, atol=1e-6)


def test_submatrix_reads_entries_without_forming_the_kernel(monkeypatch):
    operator = matrix_free_operator(KERNEL, X, jnp.asarray(0.1))
    rows, cols = jnp.array([4, 0, 3]), jnp.array([1, 4])
    expected = operator.as_matrix()[jnp.ix_(rows, cols)]

    def refuse(self):
        raise AssertionError("the kernel matrix was formed")

    monkeypatch.setattr(KernelOperator, "as_matrix", refuse)
    block = gaussx_linalg.submatrix(operator, rows, cols)
    np.testing.assert_allclose(block, expected, rtol=1e-12)
    empty = jnp.array([], dtype=int)
    bare = KernelOperator(KERNEL, X)
    assert gaussx_linalg.submatrix(bare, empty, cols).shape == (0, 2)
