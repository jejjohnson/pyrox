"""Layer 1 — abstract protocol classes for GP components.

Three orthogonal pyrox-local protocols that compose into a GP model.
`Kernel` has concrete implementations in `pyrox_gp._kernels`
(`pyrox_gp.RBF`, etc.). The state-space protocol ``SDEKernel`` and the
Kalman-based Markov GP moved to pyrox-ssm (``pyrox_ssm.SDEKernel``,
``pyrox_ssm.MarkovGPPrior``).

Solver strategies intentionally live in `gaussx`, not here. Use
``gaussx_linalg.AbstractSolverStrategy`` (combined solve + logdet),
``AbstractSolveStrategy``, or ``AbstractLogdetStrategy`` — with concretes
like ``gaussx_linalg.DenseSolver``, ``gaussx_linalg.CGSolver``, ``gaussx_linalg.BBMMSolver``,
and ``gaussx_linalg.ComposedSolver``. The pyrox model entry points
(``GPPrior``, ``gp_factor``, ``gp_sample``) accept any solver strategy.
A prior takes the linear-algebra choices as three separate fields,
``solver``, ``preconditioner`` (a ``gaussx_linalg.AbstractPreconditioner``) and
``logdet`` (a ``gaussx_linalg.AbstractLogdetStrategy``), which its
``solver_strategy()`` composes into one strategy with
``gaussx_linalg.compose_solver`` (pyrox#550).

Gaussian-expectation integrators live in `gaussx` too — use
``gaussx_infer.AbstractIntegrator`` (and its concretes
``GaussHermiteIntegrator``, ``MonteCarloIntegrator``,
``UnscentedIntegrator``, ``TaylorIntegrator``) wherever pyrox needs to
take expectations against a ``GaussianState``.

* `Kernel` — covariance structure, ``(X1, X2) -> Gram``; an alias of
  ``kernellib.AbstractKernel``.
* `Guide` — variational posterior structure; re-exported from
  `pyrox.likelihoods`.
* `Likelihood` — observation model; re-exported from `pyrox.likelihoods`,
  with ``likelihood_accepts_inputs``.
"""

from __future__ import annotations

from kernellib import AbstractKernel
from pyrox.likelihoods import (
    Guide as Guide,
    Likelihood as Likelihood,
    likelihood_accepts_inputs as likelihood_accepts_inputs,
)


# ``Kernel`` is kernellib's ``AbstractKernel``: same abstract ``__call__``,
# same ``gram`` / ``diag`` defaults, so every subclass here is unaffected.
# kernellib adds ``pairwise`` / ``is_pointwise`` (Gram-only by default) and
# ``+`` / ``*`` composition, which pyrox kernels inherit.
Kernel = AbstractKernel
