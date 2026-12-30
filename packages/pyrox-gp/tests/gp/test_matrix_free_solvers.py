"""Every gaussx solver runs on a matrix-free kernel system (pyrox#554)."""

from __future__ import annotations

import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpy as np
import pytest
from pyrox_gp import Matern


jax.config.update("jax_enable_x64", True)

X = jr.uniform(jr.key(0), (60, 2))
KERNEL = Matern(nu=1.5).frozen()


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
    operator = kl.gram_plus_diagonal(KERNEL, X, jnp.asarray(0.1))
    rhs = jnp.sin(6.0 * X[:, 0])
    expected = jnp.linalg.solve(operator.as_matrix(), rhs)
    solution = SOLVERS[name].solve(operator, rhs)
    np.testing.assert_allclose(solution, expected, rtol=1e-5, atol=1e-6)
