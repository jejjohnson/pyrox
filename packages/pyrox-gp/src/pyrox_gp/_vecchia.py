r"""GP on scattered inputs where each reading depends on a few earlier ones.

The Vecchia approximation keeps the chain rule and shortens its conditions:

$$
p(y) = \prod_{i=1}^{N} p(y_i \mid y_1, \dots, y_{i-1})
\approx \prod_{i=1}^{N} p(y_i \mid y_{c(i)}), \qquad
c(i) \subseteq \{1, \dots, i-1\}, \quad |c(i)| \le m .
$$

Each factor is a regression on $m$ readings, so a score costs $O(N m^3)$ and
stores $O(N m)$ numbers. gaussx holds the numerics
(`gaussx_linalg.vecchia_factors`); this module is the model surface.

References:
    Vecchia, A. V. (1988). *Estimation and model identification for continuous
    spatial processes*. JRSS B 50(2).
    Katzfuss, M. and Guinness, J. (2021). *A general framework for Vecchia
    approximations of Gaussian processes*. Statistical Science 36(1).
"""

from __future__ import annotations

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from gaussx_linalg import (
    correlation_distance,
    vecchia_factors,
    vecchia_neighbors,
    vecchia_unwhiten,
    vecchia_whiten,
)
from jax.core import Tracer
from jaxtyping import Array, Float, Int

from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._protocols import Kernel


def include_itself(near: Int[Array, "N k"]) -> Int[Array, "N k"]:
    """Rows of neighbours that each hold their own index, in place of the last one."""
    own = jnp.arange(near.shape[0], dtype=near.dtype)
    missing = ~jnp.any(near == own[:, None], axis=1)
    return near.at[:, -1].set(jnp.where(missing, own, near[:, -1]))


class VecchiaGPPrior(eqx.Module):
    r"""GP prior on scattered inputs, each reading with a few neighbours.

    A different, simpler Gaussian than `GPPrior`, but one whose score and
    predictions are exact and need no iterative solver. It suits many readings
    in two or three dimensions with a rough kernel and little noise.

    The order of the rows of ``X`` and the neighbours belong to the model, and
    you choose them once, outside ``jit`` and ``grad``. Order ``X`` (and the
    readings with it) by `gaussx_linalg.maximin_ordering`, then find the
    neighbours with `gaussx_linalg.vecchia_neighbors` at the current
    hyperparameters. When a fit has moved those a lot, find them again. Do not choose
    the number of neighbours by the score: a poorer approximation can score higher.

    Attributes:
        kernel: Any `pyrox_gp.Kernel` with a plain kernellib counterpart. It
            need not be stationary.
        X: Training inputs in the order of the approximation, shape ``(N, D)``.
        neighbors: The conditioning sets $c(i)$ as indices into ``X``, shape
            ``(N, m)``, with ``-1`` in the empty slots.
        mean_fn: Callable ``X -> (N,)`` or ``None`` for the zero mean.
        jitter: Added to the noise of the readings. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.
        chunk_size: Readings per step. It changes the memory, not the result.

    Examples:
        >>> import gaussx_linalg
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> from pyrox_gp import Matern, VecchiaGPPrior
        >>> X = jr.uniform(jr.key(0), (200, 2))
        >>> X = X[gaussx_linalg.maximin_ordering(X)]
        >>> y = jnp.sin(6.0 * X[:, 0])
        >>> kernel = Matern(nu=1.5, init_lengthscale=0.3)
        >>> near = gaussx_linalg.vecchia_neighbors(kernel, X, num_neighbors=10)
        >>> prior = VecchiaGPPrior(kernel, X, near)
        >>> score = prior.log_marginal(y, 0.01)
        >>> mean, variance = prior.condition(y, 0.01).predict(X[:5])
        >>> mean.shape, variance.shape
        ((5,), (5,))
    """

    kernel: Kernel
    X: Float[Array, "N D"]
    neighbors: Int[Array, "N m"]
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None = None
    jitter: float | None = None
    chunk_size: int = eqx.field(static=True, default=1024)

    def __check_init__(self) -> None:
        shape = jnp.shape(self.neighbors)
        if len(shape) != 2 or shape[0] != jnp.shape(self.X)[0]:
            raise ValueError(
                f"neighbors must have shape (N, m) with N = {jnp.shape(self.X)[0]} "
                f"rows of X, got {shape}."
            )
        if isinstance(self.neighbors, Tracer):
            return
        listed = np.asarray(self.neighbors)
        if np.any(listed < -1) or np.any(listed >= np.arange(shape[0])[:, None]):
            raise ValueError(
                "neighbors may hold earlier rows of X only, and -1 in the empty slots; "
                "find them with gaussx_linalg.vecchia_neighbors without new_inputs."
            )

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros(X.shape[0], dtype=X.dtype)
        return self.mean_fn(X)

    def _own_neighbors(self) -> Int[Array, "N k"]:
        """For every reading, itself and its closest others, earlier or later.

        They don't depend on the noise. A non-Gaussian fit changes the noise of the
        readings at every iteration, and sets that changed with it would keep the fit
        from settling.
        """
        num_neighbors = min(self.neighbors.shape[1] + 1, self.X.shape[0])
        kernel = self._frozen_kernel()
        nugget = resolve_jitter(self.jitter, kernel.diag(self.X))
        near = vecchia_neighbors(
            kernel,
            self.X,
            num_neighbors=num_neighbors,
            nugget=nugget,
            new_inputs=self.X,
        )
        return include_itself(near)

    def _frozen_kernel(self) -> Kernel:
        # gaussx evaluates the kernel inside a loop, where no site may register
        with composite_call_context(self.kernel):
            return freeze_kernel(self.kernel)

    def log_marginal(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
    ) -> Float[Array, ""]:
        r"""Log marginal likelihood of the simpler model.

        $$
        \log \tilde p(y) = -\tfrac{1}{2} \sum_{i=1}^{N} \left(
          \frac{(y_i - \mu_i - b_i^\top (y - \mu)_{c(i)})^2}{d_i}
          + \log d_i + \log 2 \pi \right)
        $$

        with $b_i$ the weights of the neighbours and $d_i$ the variance they leave.
        `pyrox_gp.gp_factor` registers this value.

        Args:
            y: Readings in the order of ``X``, shape ``(N,)``.
            noise_var: Noise variance, one scalar or one per reading.

        Returns:
            The scalar log marginal likelihood.
        """
        kernel = self._frozen_kernel()
        weights, variances = vecchia_factors(
            kernel,
            self.X,
            self.neighbors,
            nugget=noise_var + resolve_jitter(self.jitter, kernel.diag(self.X)),
            chunk_size=self.chunk_size,
        )
        # z = D^{-1/2} (I - B) (y - μ)
        whitened = vecchia_whiten(
            weights, variances, self.neighbors, y - self.mean(self.X)
        )
        return -0.5 * (whitened @ whitened + jnp.sum(jnp.log(2 * jnp.pi * variances)))

    def condition(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ""] | Float[Array, " N"],
    ) -> ConditionedVecchiaGP:
        """Condition on the readings.

        Nothing is solved here: every new place solves its own small system.

        Args:
            y: Readings in the order of ``X``, shape ``(N,)``.
            noise_var: Noise variance, one scalar or one per reading.

        Returns:
            The posterior, at one draw of the kernel's hyperparameters.
        """
        return ConditionedVecchiaGP(
            prior=self, y=y, noise_var=noise_var, kernel=self._frozen_kernel()
        )


class ConditionedVecchiaGP(eqx.Module):
    """Posterior of a `VecchiaGPPrior`, from the neighbours of each new place.

    Attributes:
        prior: The prior that was conditioned.
        y: The readings, shape ``(N,)``.
        noise_var: The noise variance they were conditioned with.
        kernel: The plain kernel at the hyperparameters of this posterior.
    """

    prior: VecchiaGPPrior
    y: Float[Array, " N"]
    noise_var: Float[Array, ""] | Float[Array, " N"]
    kernel: Kernel

    def _nugget(self) -> Float[Array, " N"]:
        jitter = resolve_jitter(self.prior.jitter, self.kernel.diag(self.prior.X))
        return jnp.broadcast_to(self.noise_var + jitter, self.y.shape)

    def _num_neighbors(self, num_neighbors: int | None) -> int:
        return self.prior.neighbors.shape[1] if num_neighbors is None else num_neighbors

    def predict(
        self, X_star: Float[Array, "M D"], *, num_neighbors: int | None = None
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        r"""Mean and variance of $f$ at each new place, given its closest readings.

        The variance is the exact one of somebody who has seen only these readings, so
        it is never smaller than the variance of the exact GP. The places are
        treated one by one; for a mean or a volume over a map use `sample`.

        Args:
            X_star: New places, shape ``(M, D)``.
            num_neighbors: Readings per place; by default as many as in the prior.

        Returns:
            Tuple ``(mean, variance)``, both of shape ``(M,)``, without the noise.
        """
        nugget = self._nugget()
        near = vecchia_neighbors(
            self.kernel,
            self.prior.X,
            num_neighbors=min(self._num_neighbors(num_neighbors), self.y.shape[0]),
            nugget=nugget,
            new_inputs=X_star,
        )
        return self._predict_from(X_star, near)

    def _predict_from(
        self, X_star: Float[Array, "M D"], near: Int[Array, "M k"]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        """`predict` from the readings ``near``, one row of them per new place."""
        weights, variances = vecchia_factors(
            self.kernel,
            self.prior.X,
            near,
            nugget=self._nugget(),
            new_inputs=X_star,
            chunk_size=self.prior.chunk_size,
        )
        residual = self.y - self.prior.mean(self.prior.X)
        # μ_* = μ(x_*) + b_*ᵀ (y − μ)_{c(*)}
        shift = jax.vmap(jnp.dot)(weights, residual[near])
        return self.prior.mean(X_star) + shift, variances

    def sample(
        self,
        key: Array,
        X_star: Float[Array, "M D"],
        n_samples: int = 1,
        *,
        num_neighbors: int | None = None,
    ) -> Float[Array, "S M"]:
        r"""Joint draws of $f$ at the new places, for averages and volumes.

        The new places come after the readings and are drawn one by one, each from
        its closest neighbours among the readings and the places before it. So
        their order matters: put ``X_star`` in the order of
        `gaussx_linalg.maximin_ordering` first. $M$ sequential steps of $O(m)$ per draw.

        Args:
            key: PRNG key.
            X_star: New places, shape ``(M, D)``.
            n_samples: Number of draws $S$.
            num_neighbors: Neighbours per place; by default as many as in the prior.

        Returns:
            The draws, shape ``(S, M)``, in the order of ``X_star``.
        """
        X, y = self.prior.X, self.y
        n, m = X.shape[0], self._num_neighbors(num_neighbors)
        nugget = self._nugget()
        near_readings = vecchia_neighbors(
            self.kernel, X, num_neighbors=min(m, n), nugget=nugget, new_inputs=X_star
        )
        near_places = vecchia_neighbors(
            self.kernel, X_star, num_neighbors=min(m, max(X_star.shape[0] - 1, 0))
        )
        # the readings first, then the places, which carry no noise
        everything = jnp.concatenate([X, X_star])
        extra = jnp.concatenate([nugget, jnp.zeros(X_star.shape[0], nugget.dtype)])
        candidates = jnp.concatenate(
            [near_readings, jnp.where(near_places >= 0, near_places + n, -1)], axis=1
        )
        near = _closest(self.kernel, X_star, everything, extra, candidates, m)
        weights, variances = vecchia_factors(
            self.kernel,
            everything,
            near,
            nugget=extra,
            new_inputs=X_star,
            chunk_size=self.prior.chunk_size,
        )
        residual = y - self.prior.mean(X)
        whitened = jr.normal(key, (n_samples, X_star.shape[0]), dtype=variances.dtype)

        def draw(noise: Float[Array, " M"]) -> Float[Array, " M"]:
            # the rows of the readings are not used, since their values are given
            blank = jnp.zeros((n, near.shape[1]), weights.dtype)
            values = vecchia_unwhiten(
                jnp.concatenate([blank, weights]),
                jnp.concatenate([jnp.ones(n, variances.dtype), variances]),
                jnp.concatenate([jnp.full((n, near.shape[1]), -1), near]),
                noise,
                given=residual,
            )
            return values[n:]

        return self.prior.mean(X_star) + jax.lax.map(draw, whitened)


def _closest(
    kernel: Kernel,
    places: Float[Array, "M D"],
    inputs: Float[Array, "K D"],
    nugget: Float[Array, " K"],
    candidates: Int[Array, "M C"],
    count: int,
) -> Int[Array, "M m"]:
    """The ``count`` most correlated of each place's candidates, ``-1`` for none."""
    count = min(count, candidates.shape[1])
    if count == 0:
        return candidates[:, :0]

    def one(job: tuple[Float[Array, " D"], Int[Array, " C"]]) -> Int[Array, " m"]:
        place, listed = job
        around = inputs[listed]
        distance = correlation_distance(
            kernel(place[None], around),
            kernel.diag(place[None]),
            kernel.diag(around) + nugget[listed],
        )[0]
        distance = jnp.where(listed >= 0, distance, jnp.inf)
        negated, position = jax.lax.top_k(-distance, count)
        return jnp.where(jnp.isfinite(negated), listed[position], -1)

    return jax.lax.map(one, (places, candidates), batch_size=1024)
