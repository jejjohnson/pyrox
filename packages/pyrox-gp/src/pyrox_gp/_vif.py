"""A GP prior with inducing points for the large scale and neighbours for the rest.

`VIFGPPrior` is the Vecchia-inducing-points full-scale approximation (Gyger, Furrer &
Sigrist, 2026). It holds a kernel, the inducing inputs and the conditioning sets, and
hands them to gaussx: `gaussx_linalg.vif_factors` for the score and
`gaussx_infer.vif_predict` for the map. The kernel is resolved once per call, so priors
on its settings register each site once.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable

import equinox as eqx
import jax.numpy as jnp
import lineax as lx
from gaussx_infer import vif_predict
from gaussx_linalg import (
    VIFFactors,
    vif_covariance,
    vif_factors,
    vif_neighbors,
    vif_precision,
)
from jaxtyping import Array, Float, Int

from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._protocols import Kernel
from pyrox_gp._vecchia import include_itself


def _plain(kernel: Kernel) -> Kernel:
    """The kernel at its settings of now, one site each even if a leaf is used twice."""
    with composite_call_context(kernel):
        return freeze_kernel(kernel)


class VIFGPPrior(eqx.Module):
    r"""GP prior made of a low rank and a few neighbours.

    With $U U^\top = K_{XZ} K_{ZZ}^{-1} K_{ZX}$ and $R$ what it leaves of the covariance
    of the readings, noise included,

    $$
    \tilde A = U U^\top + \tilde R, \qquad
    \tilde R^{-1} = (I - B)^\top D^{-1} (I - B),
    $$

    where row $i$ of $B$ regresses reading $i$ on its conditioning set in $R$. An
    ``(N, 0)`` array of neighbours gives FITC, and a ``(0, D)`` array of inducing
    inputs gives the Vecchia approximation.

    The neighbours are fixed: indices have no gradient, so choose them outside the
    function you differentiate, and again with `refresh_neighbors` when the kernel's
    settings have moved a lot.

    `pyrox_gp.gp_factor` takes this prior in place of a `pyrox_gp.GPPrior`.

    Attributes:
        kernel: Any `pyrox_gp.Kernel`.
        X: Training inputs of shape ``(N, D)``, in the order of the approximation: a
            reading only listens to earlier ones.
        Z: Inducing inputs of shape ``(M, D)``.
        neighbors: Conditioning sets of shape ``(N, m)`` from
            `gaussx_linalg.vif_neighbors`; −1 marks an empty slot.
        mean_fn: Callable ``X -> (N,)`` or ``None`` for the zero mean.
        jitter: Diagonal regularization added to the noise variance. gaussx adds
            100 machine epsilons of the largest prior variance on top, which counts
            in single precision only. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.
        chunk_size: Rows solved at a time. It changes the memory, not the result.

    Examples:
        >>> import jax.numpy as jnp
        >>> from gaussx_linalg import vif_neighbors
        >>> from pyrox_gp import RBF, VIFGPPrior
        >>> X = jnp.linspace(0.0, 5.0, 12)[:, None]
        >>> Z = jnp.array([[1.0], [2.5], [4.0]])
        >>> kernel = RBF(init_lengthscale=1.0)
        >>> near = vif_neighbors(kernel.frozen(), X, Z, num_neighbors=4, nugget=0.1)
        >>> posterior = VIFGPPrior(kernel, X, Z, near).condition(jnp.sin(X[:, 0]), 0.1)
        >>> mean, var = posterior.predict(jnp.array([[1.3], [3.2]]))
        >>> mean.shape, var.shape
        ((2,), (2,))
    """

    kernel: Kernel
    X: Float[Array, "N D"]
    Z: Float[Array, "M D"]
    neighbors: Int[Array, "N m"]
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None = None
    jitter: float | None = None
    chunk_size: int = eqx.field(static=True, default=1024)

    def __check_init__(self) -> None:
        if self.neighbors.shape[0] != self.X.shape[0]:
            raise ValueError(
                f"VIFGPPrior needs one row of neighbors per input, got "
                f"{self.neighbors.shape[0]} rows for {self.X.shape[0]} inputs."
            )

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros(X.shape[0], dtype=X.dtype)
        return self.mean_fn(X)

    def _own_neighbors(self) -> Int[Array, "N k"]:
        """As `VecchiaGPPrior._own_neighbors`, in what the low rank leaves."""
        num_neighbors = min(self.neighbors.shape[1] + 1, self.X.shape[0])
        with composite_call_context(self.kernel):
            kernel = freeze_kernel(self.kernel)
        near = vif_neighbors(
            kernel,
            self.X,
            self.Z,
            num_neighbors=num_neighbors,
            nugget=self._nugget(kernel, 0.0),
            new_inputs=self.X,
        )
        return include_itself(near)

    def _nugget(
        self, kernel: Kernel, noise_var: Float[Array, ""] | Float[Array, " N"] | float
    ) -> Float[Array, ""] | Float[Array, " N"]:
        """Jitter plus noise, with the jitter at the settings of ``kernel``."""
        return resolve_jitter(self.jitter, kernel.diag(self.X)) + noise_var

    def covariance(
        self, noise_var: Float[Array, ""] | Float[Array, " N"] | float = 0.0
    ) -> lx.AbstractLinearOperator:
        r"""$\tilde A$ as `gaussx_linalg.vif_covariance`, with the noise inside."""
        kernel = _plain(self.kernel)
        return vif_covariance(
            kernel,
            self.X,
            self.Z,
            self.neighbors,
            nugget=self._nugget(kernel, noise_var),
            chunk_size=self.chunk_size,
        )

    def precision(
        self, noise_var: Float[Array, ""] | Float[Array, " N"] | float = 0.0
    ) -> lx.AbstractLinearOperator:
        r"""$\tilde A^{-1}$ as `gaussx_linalg.vif_precision`."""
        kernel = _plain(self.kernel)
        return vif_precision(
            kernel,
            self.X,
            self.Z,
            self.neighbors,
            nugget=self._nugget(kernel, noise_var),
            chunk_size=self.chunk_size,
        )

    def _factors(
        self, kernel: Kernel, noise_var: Float[Array, ""] | Float[Array, " N"]
    ) -> VIFFactors:
        return vif_factors(
            kernel,
            self.X,
            self.Z,
            self.neighbors,
            nugget=self._nugget(kernel, noise_var),
            chunk_size=self.chunk_size,
        )

    def log_marginal(
        self, y: Float[Array, " N"], noise_var: Float[Array, ""] | Float[Array, " N"]
    ) -> Float[Array, ""]:
        r"""$\log \mathcal N(y; \mu(X), \tilde A)$, exact for the simpler prior.

        $O(N (M^2 + m^2 M + m^3))$ time and $O(N (M + m))$ memory, with gradients.

        Args:
            y: Observations, in the order of ``X``.
            noise_var: Noise variance, a scalar or one per observation.

        Returns:
            The scalar log marginal likelihood.
        """
        factors = self._factors(_plain(self.kernel), noise_var)
        residual = y - self.mean(self.X)
        # (y − μ)ᵀ Ã⁻¹ (y − μ)
        quadratic = residual @ factors.solve(residual)
        constant = y.shape[0] * jnp.log(2.0 * jnp.pi)
        return -0.5 * (quadratic + factors.logdet() + constant)

    def condition(
        self, y: Float[Array, " N"], noise_var: Float[Array, ""] | Float[Array, " N"]
    ) -> ConditionedVIFGP:
        """The posterior after Gaussian observations.

        Args:
            y: Observations, in the order of ``X``.
            noise_var: Noise variance, a scalar or one per observation.

        Returns:
            The `ConditionedVIFGP`, which holds the factors for every prediction.
        """
        kernel = _plain(self.kernel)
        return ConditionedVIFGP(
            prior=self,
            y=y,
            noise_var=jnp.asarray(noise_var),
            kernel=kernel,
            factors=self._factors(kernel, noise_var),
        )


class ConditionedVIFGP(eqx.Module):
    """A `VIFGPPrior` conditioned on Gaussian observations.

    Attributes:
        prior: The originating prior.
        y: The observations.
        noise_var: The noise variance they were conditioned with.
        kernel: The plain kernel at the settings that built ``factors``.
        factors: The `gaussx_linalg.VIFFactors` of the readings.
    """

    prior: VIFGPPrior
    y: Float[Array, " N"]
    noise_var: Float[Array, ""] | Float[Array, " N"]
    kernel: Kernel
    factors: VIFFactors

    def predict(
        self, X_star: Float[Array, "P D"], *, num_neighbors: int | None = None
    ) -> tuple[Float[Array, " P"], Float[Array, " P"]]:
        r"""Predictive ``(mean, variance)`` of the noise-free ``f`` at ``X_star``.

        The low rank predicts the large scale, and the neighbours of each new place
        among all readings correct it by what the low rank missed at them. Far from
        every reading only the low rank is left.

        Args:
            X_star: Test inputs, shape ``(P, D)``.
            num_neighbors: Neighbours per place; the prior's own number by default.

        Returns:
            ``(mean, var)``, each ``(P,)``, mean function included.
        """
        prior = self.prior
        if num_neighbors is None:
            num_neighbors = prior.neighbors.shape[1]
        nugget = prior._nugget(self.kernel, self.noise_var)
        near = vif_neighbors(
            self.kernel,
            prior.X,
            prior.Z,
            num_neighbors=num_neighbors,
            nugget=nugget,
            new_inputs=X_star,
        )
        return self._predict_from(X_star, near)

    def _predict_from(
        self, X_star: Float[Array, "P D"], near: Int[Array, "P k"]
    ) -> tuple[Float[Array, " P"], Float[Array, " P"]]:
        """`predict` from the readings ``near``, one row of them per new place."""
        prior = self.prior
        mean, var = vif_predict(
            self.kernel,
            prior.X,
            prior.Z,
            self.factors,
            self.y - prior.mean(prior.X),
            X_star,
            near,
            nugget=prior._nugget(self.kernel, self.noise_var),
            chunk_size=prior.chunk_size,
        )
        return mean + prior.mean(X_star), var


def refresh_neighbors(
    prior: VIFGPPrior,
    *,
    num_neighbors: int | None = None,
    noise_var: Float[Array, ""] | Float[Array, " N"] | float = 0.0,
) -> VIFGPPrior:
    """Choose the conditioning sets again, at the kernel's current settings.

    For the outer loop of a fit: optimise with fixed neighbours, refresh, go on. The
    score makes a small jump each time. SVI and MCMC keep the fitted settings outside
    the kernel, so put them back for the call, with the site names of the trace:
    ``with numpyro.handlers.substitute(data=fitted): refresh_neighbors(prior)``.

    Args:
        prior: The prior whose neighbours are out of date.
        num_neighbors: Neighbours per reading; the prior's own number by default.
        noise_var: Noise variance, which counts in the correlations.

    Returns:
        The same prior with new ``neighbors``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, VIFGPPrior, refresh_neighbors
        >>> X = jnp.linspace(0.0, 5.0, 12)[:, None]
        >>> none = jnp.zeros((12, 0), dtype=int)
        >>> prior = VIFGPPrior(RBF(), X, X[::4], none)
        >>> refresh_neighbors(prior, num_neighbors=3, noise_var=0.1).neighbors.shape
        (12, 3)
    """
    if num_neighbors is None:
        num_neighbors = prior.neighbors.shape[1]
    kernel = _plain(prior.kernel)
    neighbors = vif_neighbors(
        kernel,
        prior.X,
        prior.Z,
        num_neighbors=num_neighbors,
        nugget=prior._nugget(kernel, noise_var),
    )
    # `eqx.tree_at` would rebuild the kernel and empty its parameter registry.
    return dataclasses.replace(prior, neighbors=neighbors)
