r"""How the shared non-Gaussian loop conditions a pyrox-gp prior on its sites.

The loop is `pyrox_gauss._site_loop`. It needs a prior that gives the marginals of
the latent values under Gaussian sites, and the evidence of those sites. There are
two here: `_SolverSitePrior`, through the solver of a `GPPrior`, and
`_ConjugateSitePrior`, over any prior with ``condition`` and ``log_marginal``. The
second reads the sites as readings of their own,

$$
\tilde y_n = b_n / \lambda_n, \qquad \tilde \sigma_n^2 = 1 / \lambda_n ,
$$

so a prior on a grid, with a few neighbours or along time brings its own fast
algebra.
"""

from __future__ import annotations

from typing import Any

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
import numpy as np
from gaussx_infer import (
    SitePosterior,
    site_evidence_correction,
    site_log_evidence,
    site_posterior,
)
from gaussx_linalg import (
    AbstractSolverStrategy,
    DenseSolver,
    diag,
    linear_solve_with_info,
)
from jaxtyping import Array, Bool, Float, Int
from pyrox_gauss._site_loop import _pseudo_readings, _SitePrior, _Sites

from pyrox_gp._grid import ConditionedKroneckerGP, KroneckerGPPrior


class _SolverSitePrior(_SitePrior):
    """A `GPPrior` as its mean and covariance operator, with one solver.

    Attributes:
        mean: The prior mean at the training inputs.
        covariance: The prior covariance, jitter included.
        prior_variance: The diagonal of ``covariance``.
        solver: The solver and log-determinant of the site system.
        marginal_variance: How the marginal variances of a
            `gaussx_infer.SitePosterior` are computed, exactly or by an estimate; its
            ``cavity`` gives them as the cavities take them.
        key: The key of a stochastic log-determinant.
    """

    mean: Float[Array, " N"]
    covariance: lx.AbstractLinearOperator
    prior_variance: Float[Array, " N"]
    solver: AbstractSolverStrategy
    marginal_variance: Any
    key: Array | None = None

    def marginals(self) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        return self.mean, self.prior_variance

    def posterior(
        self, sites: _Sites, observed: Bool[Array, " N"] | None, *, variance: bool
    ) -> tuple[Float[Array, " N"], Float[Array, " N"] | None, SitePosterior]:
        assert observed is None  # a masked fit goes through `_ConjugateSitePrior`
        posterior = site_posterior(
            self.mean, self.covariance, *sites, solver=self.solver
        )
        spread = (
            self.marginal_variance.cavity(posterior, self.prior_variance)
            if variance
            else None
        )
        return posterior.mean, spread, posterior

    def solved(self, state: SitePosterior) -> Bool[Array, ""]:
        if isinstance(self.solver, DenseSolver):
            return jnp.asarray(True)
        _, info = linear_solve_with_info(
            state.system,
            state.site_information / state.site_precision - self.mean,
            solver=self.solver,
        )
        return info.converged

    def log_evidence(
        self,
        sites: _Sites,
        observed: Bool[Array, " N"] | None,
        mean: Float[Array, " N"],
        log_likelihood: Float[Array, ""],
        state: SitePosterior,
    ) -> Float[Array, ""]:
        return site_log_evidence(state, log_likelihood, key=self.key)


class _ConjugateSitePrior(_SitePrior):
    """Any prior with ``condition(y, noise_var)`` and ``log_marginal``.

    Attributes:
        prior: The prior, its kernels already plain.
        near: The readings that every reading listens to, for a prior with
            neighbours; from `own_neighbors`.
    """

    prior: Any
    near: Int[Array, "N k"] | None = None

    def _mask(self, observed: Bool[Array, " N"] | None) -> dict[str, Any]:
        return {} if observed is None else {"mask": observed}

    def condition(self, sites: _Sites, observed: Bool[Array, " N"] | None) -> Any:
        """The prior's own posterior, given the sites as readings."""
        return self.prior.condition(
            *_pseudo_readings(sites, observed), **self._mask(observed)
        )

    def marginals(self) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
        if isinstance(self.prior, KroneckerGPPrior):
            variance = diag(self.prior._grid_operator())[_seen(self.prior)]
            return jnp.zeros_like(variance), variance
        inputs = training_inputs(self.prior)
        if hasattr(self.prior, "X"):
            mean = jnp.asarray(self.prior.mean(inputs))
            return mean, self.prior.kernel.diag(inputs).astype(mean.dtype)
        # a Markov GP: readings with no information leave the prior as it is
        dtype = jnp.asarray(inputs).dtype
        nothing = jnp.zeros(inputs.shape[0], dtype)
        no_information = jnp.full_like(nothing, 1.0 / jnp.finfo(dtype).eps ** 2)
        return self.prior.condition(nothing, no_information).predict(inputs)

    def posterior(
        self, sites: _Sites, observed: Bool[Array, " N"] | None, *, variance: bool
    ) -> tuple[Float[Array, " N"], Float[Array, " N"] | None, Any]:
        conditioned = self.condition(sites, observed)
        if isinstance(conditioned, ConditionedKroneckerGP):
            assert not variance  # refused by `_check_prior`
            mean = jnp.ravel(conditioned.mean_on_grid())[_seen(self.prior)]
            return mean, None, conditioned
        return *predict_training(self.prior, conditioned, self.near), conditioned

    def log_evidence(
        self,
        sites: _Sites,
        observed: Bool[Array, " N"] | None,
        mean: Float[Array, " N"],
        log_likelihood: Float[Array, ""],
        state: Any,
    ) -> Float[Array, ""]:
        pseudo = self.prior.log_marginal(
            *_pseudo_readings(sites, observed), **self._mask(observed)
        )
        return pseudo + site_evidence_correction(
            log_likelihood, mean, *sites, mask=observed
        )


def training_inputs(prior: Any) -> Array:
    """The inputs of the readings: ``X``, the seen cells, or the ``times``."""
    if isinstance(prior, KroneckerGPPrior):
        cells = np.unravel_index(_seen(prior), prior.grid_shape)
        # one row per reading, the coordinates of its cell on every axis
        rows = [axis[index] for axis, index in zip(prior.axes, cells, strict=True)]
        return jnp.concatenate(rows, axis=1)
    return prior.X if hasattr(prior, "X") else prior.times


def _seen(prior: KroneckerGPPrior) -> Int[np.ndarray, " N"]:
    return np.flatnonzero(np.asarray(prior.mask))


def own_neighbors(prior: Any) -> Int[Array, "N k"] | None:
    """The neighbours of the readings themselves, or ``None`` for a prior without."""
    return prior._own_neighbors() if hasattr(prior, "_own_neighbors") else None


class TrainingMean(eqx.Module):
    """A mean function that is only ever read at the training inputs.

    It stands in for the prior's own inside the loop, where no site may register.
    """

    values: Float[Array, " N"]

    def __call__(self, inputs: Array) -> Float[Array, " N"]:
        return self.values


def predict_training(
    prior: Any, conditioned: Any, near: Int[Array, "N k"] | None
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    """The posterior marginals at the readings."""
    inputs = training_inputs(prior)
    if near is None:
        return conditioned.predict(inputs)
    return conditioned._predict_from(inputs, near)
