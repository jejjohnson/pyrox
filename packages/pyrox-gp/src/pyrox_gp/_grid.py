r"""Exact GP on a grid with holes: a Kronecker product behind a mask.

The latent function lives on the full grid $\mathcal{G} = \mathcal{X}_1
\times \dots \times \mathcal{X}_D$ with $G = \prod_d N_d$ cells, and only
$N$ of them are observed:

$$
f \sim \mathcal{N}(0, K), \quad K = K_1 \otimes \dots \otimes K_D, \qquad
y = H f + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma^2 I),
$$

where $H \in \{0, 1\}^{N \times G}$ picks up the observed cells. The
covariance of the readings, $A = H K H^\top + \sigma^2 I$, is no Kronecker
product, but a product with it is: fill in zeros, multiply along each axis,
pick up. Iterative solvers need nothing else, which is the latent Kronecker
structure of Lin et al. (2025).

References:
    Lin, J. A., Ament, S., Balandat, M., Eriksson, D., Hernández-Lobato,
    J. M., and Bakshy, E. (2025). *Scalable Gaussian processes with latent
    Kronecker structure*. ICML. arXiv:2506.06895.
"""

from __future__ import annotations

from typing import cast

import equinox as eqx
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
from gaussx_infer import (
    PredictionCache,
    build_prediction_cache,
    log_marginal_likelihood,
    matheron_update,
    sample_mvn,
)
from gaussx_linalg import (
    AbstractLogdetStrategy,
    AbstractPreconditioner,
    AbstractSolverStrategy,
    Kronecker,
    MaskedOperator,
    diag,
    sum_operator,
)
from jaxtyping import Array, Bool, Float

from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context
from pyrox_gp._protocols import Kernel
from pyrox_gp._solvers import compose_solver_fields


_PSD = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})


class KroneckerGPPrior(eqx.Module):
    r"""Zero-mean GP prior on a grid, observed in some of its cells.

    One kernel per axis of the grid, and a mask that says which cells were
    observed: a satellite image with clouds (days by places), or sensors that
    fail now and then (days by depths). The posterior is exact up to the
    solver's tolerance, and covers every cell, the holes included.

    With $N_d$ points on axis $d$, a product with the $N \times N$ covariance
    of the readings costs $O(G \sum_d N_d)$ and stores $\sum_d N_d^2$ numbers,
    whatever the mask is. All pairs of readings would cost $O(N^2)$ for both.
    For two axes the pairs only need fewer multiplications when the share of
    holes is above $1 - \sqrt{1 / N_1 + 1 / N_2}$.

    The solver has to be iterative to profit from this. The default,
    `gaussx_linalg.DenseSolver`, writes out the $N \times N$ matrix, which is
    fine for a few thousand readings and a good check of the others.

    Attributes:
        kernels: One `pyrox_gp.Kernel` per axis, $k(x, x') = \prod_d k_d(x_d,
            x'_d)$. Give the variance to one of them and fix the others at 1,
            since the data only see the product. Two kernels of the same class
            need different ``pyrox_name`` values.
        axes: The points of each axis, shape ``(N_d, P_d)``. An axis of
            scalars is ``x[:, None]``, and places on a map are one axis with
            two columns.
        mask: ``True`` in the observed cells, shape ``(N_1, ..., N_D)``. It
            sets the number of readings, so it must be a concrete array: close
            over it under ``jit`` instead of passing it as an argument.
        solver: Any ``gaussx_linalg.AbstractSolverStrategy``. For a large grid
            use CG, with `pyrox_gp.matfree_solver` or
            ``gaussx_linalg.CGSolver``.
        jitter: Diagonal regularisation, added to the noise of the readings. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.
        preconditioner: Optional ``gaussx_linalg.AbstractPreconditioner``,
            composed with ``solver`` (see `pyrox_gp.GPPrior`). Keyword only.
        logdet: Optional ``gaussx_linalg.AbstractLogdetStrategy`` in place of
            the solver's own log-determinant. Keyword only.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from pyrox_gp import RBF, KroneckerGPPrior, Matern
        >>> days, depths = jnp.arange(6.0), jnp.arange(4.0)
        >>> table = jnp.sin(days)[:, None] * jnp.exp(-depths)
        >>> seen = jr.uniform(jr.key(0), (6, 4)) > 0.4
        >>> prior = KroneckerGPPrior(
        ...     kernels=[Matern(nu=0.5), RBF()],
        ...     axes=[days[:, None], depths[:, None]],
        ...     mask=seen,
        ... )
        >>> posterior = prior.condition(table[seen], 0.01)
        >>> posterior.mean_on_grid().shape
        (6, 4)
        >>> posterior.sample_on_grid(jr.key(1), 3).shape
        (3, 6, 4)

        On a large grid, conjugate gradients with a partial Cholesky
        preconditioner. ``shift=None`` reads the noise from the system; the
        default shift of 1 is wrong for most data and costs many steps:

        ```python
        import gaussx_linalg

        prior = KroneckerGPPrior(
            kernels=[in_time, in_space],
            axes=[days[:, None], places_km],
            mask=seen,  # (120, 1353)
            solver=gaussx_linalg.CGSolver(rtol=1e-4, atol=1e-4),
            preconditioner=gaussx_linalg.PartialCholeskyPreconditioner(
                rank=100, shift=None
            ),
        )
        ```
    """

    kernels: tuple[Kernel, ...] = eqx.field(converter=tuple)
    axes: tuple[Float[Array, "N_d P_d"], ...] = eqx.field(converter=tuple)
    mask: Bool[Array, "*grid"]
    solver: AbstractSolverStrategy | None = None
    jitter: float | None = None
    preconditioner: AbstractPreconditioner | None = eqx.field(
        default=None, kw_only=True
    )
    logdet: AbstractLogdetStrategy | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self) -> None:
        if len(self.kernels) != len(self.axes):
            raise ValueError(
                "KroneckerGPPrior needs one kernel per axis, got "
                f"{len(self.kernels)} kernels and {len(self.axes)} axes."
            )
        for index, axis in enumerate(self.axes):
            if jnp.ndim(axis) != 2:
                raise ValueError(
                    f"axes[{index}] must have shape (N_d, P_d), got "
                    f"{jnp.shape(axis)}; an axis of scalars is x[:, None]."
                )
        grid = tuple(axis.shape[0] for axis in self.axes)
        if jnp.shape(self.mask) != grid:
            raise ValueError(
                f"mask must have the shape of the grid {grid}, got "
                f"{jnp.shape(self.mask)}."
            )
        # rejected combinations raise here, naming the fields
        self.solver_strategy()

    @property
    def grid_shape(self) -> tuple[int, ...]:
        """Points on each axis, ``(N_1, ..., N_D)``."""
        return tuple(axis.shape[0] for axis in self.axes)

    def solver_strategy(self) -> AbstractSolverStrategy:
        """The ``solver``, ``preconditioner`` and ``logdet`` fields as one strategy.

        Returns:
            The `gaussx_linalg.compose_solver` composition;
            `gaussx_linalg.DenseSolver` when none of the three is set.

        Raises:
            ValueError: For a combination `gaussx_linalg.compose_solver`
                rejects, naming the three fields.
        """
        return compose_solver_fields(
            "KroneckerGPPrior", self.solver, self.preconditioner, self.logdet
        )

    def _grid_operator(self) -> Kronecker:
        """$K = K_1 \\otimes \\dots \\otimes K_D$ over all cells of the grid."""
        with composite_call_context(self.kernels):
            grams = [
                _in_dtype_of(axis, kernel(axis, axis))
                for kernel, axis in zip(self.kernels, self.axes, strict=True)
            ]
        return Kronecker(*(lx.MatrixLinearOperator(gram, _PSD) for gram in grams))

    def _noisy_operator(
        self, grid_operator: Kronecker, noise_var: Float[Array, ""] | Float[Array, " N"]
    ) -> lx.AbstractLinearOperator:
        """$A = H K H^\\top + (\\text{jitter} + \\sigma^2) I$, never written out."""
        # concrete, also under jit: the mask sets the size of the operator
        seen = cast(Array, np.ravel(np.asarray(self.mask)))
        observed = MaskedOperator(grid_operator, seen, seen, tags=_PSD)
        structure = observed.in_structure()
        shift = resolve_jitter(self.jitter, diag(grid_operator)) + jnp.asarray(
            noise_var, dtype=structure.dtype
        )
        noise = (
            shift * lx.IdentityLinearOperator(structure)
            if jnp.ndim(shift) == 0
            else lx.DiagonalLinearOperator(shift)
        )
        return sum_operator(observed, noise, tags=_PSD)

    def _check_readings(self, y: Float[Array, " N"]) -> None:
        count = int(np.sum(np.asarray(self.mask)))
        if jnp.shape(y) != (count,):
            raise ValueError(
                f"y must hold the {count} readings where mask is True, in row-major "
                f"order (y = table[mask]), got shape {jnp.shape(y)}."
            )

    def log_marginal(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
    ) -> Float[Array, ""]:
        r"""Log marginal likelihood of the readings, $\log p(y \mid \theta)$.

        $$
        \log p(y \mid \theta) = \log \mathcal{N}\!\left(y \mid 0,\,
          H (K_1 \otimes \dots \otimes K_D) H^\top
          + (\text{jitter} + \sigma^2) I\right).
        $$

        The eigenvalues of a part of a matrix are no part of its eigenvalues,
        so the grid gives no closed form for the determinant. An iterative
        solver estimates it from random probes. `pyrox_gp.gp_factor` registers
        this value.

        A gradient of this value also goes through a partial Cholesky
        preconditioner, which then stores $N R^2$ numbers for $R$ columns. For
        many readings, take few columns or no preconditioner.

        Args:
            y: The readings ``table[mask]``, shape ``(N,)``.
            noise_var: Noise variance $\sigma^2$, one scalar or one per reading.

        Returns:
            The scalar log marginal likelihood.
        """
        self._check_readings(y)
        operator = self._noisy_operator(self._grid_operator(), noise_var)
        # iterative solvers refuse readings of another dtype than the operator
        y = jnp.asarray(y, dtype=operator.in_structure().dtype)
        return log_marginal_likelihood(
            jnp.zeros_like(y), operator, y, solver=self.solver_strategy()
        )

    def condition(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
    ) -> ConditionedKroneckerGP:
        r"""Condition on the readings, with one solve $v = A^{-1} y$.

        Args:
            y: The readings ``table[mask]``, shape ``(N,)``.
            noise_var: Noise variance $\sigma^2$, one scalar or one per reading.

        Returns:
            The posterior over the full grid.
        """
        self._check_readings(y)
        grid_operator = self._grid_operator()
        operator = self._noisy_operator(grid_operator, noise_var)
        # iterative solvers refuse readings of another dtype than the operator
        y = jnp.asarray(y, dtype=operator.in_structure().dtype)
        return ConditionedKroneckerGP(
            prior=self,
            y=y,
            noise_var=noise_var,
            grid_operator=grid_operator,
            cache=build_prediction_cache(operator, y, solver=self.solver_strategy()),
            operator=operator,
        )


class ConditionedKroneckerGP(eqx.Module):
    r"""Posterior of a `KroneckerGPPrior` over every cell of its grid.

    The mask sets the shapes, so under ``jit`` close over the posterior
    instead of passing it as an argument.

    Attributes:
        prior: The prior that was conditioned.
        y: The readings, shape ``(N,)``.
        noise_var: The noise variance they were conditioned with.
        grid_operator: $K = K_1 \otimes \dots \otimes K_D$ at the
            hyperparameters of this posterior.
        cache: The weights $v = A^{-1} y$, as ``cache.alpha``.
        operator: The covariance $A$ of the readings.
    """

    prior: KroneckerGPPrior
    y: Float[Array, " N"]
    noise_var: Float[Array, ""] | Float[Array, " N"]
    grid_operator: Kronecker
    cache: PredictionCache
    operator: lx.AbstractLinearOperator

    def _cross_operator(self) -> MaskedOperator:
        """$K H^\\top$: from the readings to all cells of the grid."""
        # concrete, also under jit: the mask sets the size of the operator
        seen = np.ravel(np.asarray(self.prior.mask))
        return MaskedOperator(
            self.grid_operator, cast(Array, np.ones_like(seen)), cast(Array, seen)
        )

    def mean_on_grid(self) -> Float[Array, "*grid"]:
        r"""Posterior mean $K H^\top v$ in every cell, for one more product.

        Returns:
            The mean, in the shape of the grid.
        """
        mean = self._cross_operator().mv(self.cache.alpha)
        return mean.reshape(self.prior.grid_shape)

    def sample_on_grid(self, key: Array, n_samples: int = 1) -> Float[Array, "S ..."]:
        r"""Joint posterior draws of the whole grid, by Matheron's rule.

        $$
        f = f_0 + K H^\top A^{-1} (y - H f_0 - \varepsilon_0), \qquad
        f_0 \sim \mathcal{N}(0, K_1 \otimes \dots \otimes K_D) .
        $$

        The prior has no holes, so its draw $f_0$ takes one
        eigendecomposition per axis. Each posterior draw costs one solve.
        They run together, so ask for fewer at a time if the grid is large.
        The spread of the draws is the error bar of each cell, known to about
        $1 / \sqrt{2 S}$.

        Args:
            key: PRNG key.
            n_samples: Number of draws $S$.

        Returns:
            The draws, shape ``(S, N_1, ..., N_D)``.
        """
        key_prior, key_noise = jr.split(key)
        structure = self.grid_operator.in_structure()
        # f₀ ~ 𝒩(0, K_1 ⊗ … ⊗ K_D), one eigendecomposition per axis
        prior_draws = sample_mvn(
            jnp.zeros(structure.shape, structure.dtype),
            self.grid_operator,
            key=key_prior,
            num_samples=n_samples,
        )
        seen = np.flatnonzero(np.asarray(self.prior.mask))
        # with the jitter, which A holds as well: without it the draws are too narrow
        noise_std = jnp.sqrt(
            resolve_jitter(self.prior.jitter, diag(self.grid_operator))
            + jnp.asarray(self.noise_var, dtype=structure.dtype)
        )
        # ε₀ ~ 𝒩(0, (jitter + σ²) I)
        noise = noise_std * jr.normal(
            key_noise, (n_samples, len(seen)), structure.dtype
        )
        draws = matheron_update(
            prior_draws,
            prior_draws[:, seen] + noise,
            self.y,
            self._cross_operator(),
            self.operator,
            solver=self.prior.solver_strategy(),
        )
        return draws.reshape(n_samples, *self.prior.grid_shape)


def _in_dtype_of(axis: Float[Array, "N P"], gram: Float[Array, "N N"]) -> Array:
    """The Gram in the dtype of its axis, so 64-bit hyperparameters don't widen it."""
    if not jnp.issubdtype(axis.dtype, jnp.floating):
        return gram
    return gram.astype(axis.dtype)
