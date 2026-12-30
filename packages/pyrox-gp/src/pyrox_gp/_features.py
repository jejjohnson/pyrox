r"""A GP whose kernel is an inner product of known functions.

Harmonics for the tides, random Fourier features or the sines of a Hilbert-space
basis: with $D_\phi$ functions the kernel is $\phi(x)^\top \Sigma_w\, \phi(x')$, and
the posterior over their weights costs $O(N D_\phi^2)$ and not $O(N^3)$. The readings
enter through sums, `FeatureStatistics`, so they can be read file by file.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from gaussx_linalg import (
    cholesky,
    cholesky_logdet,
    safe_cholesky,
    solve_columns,
    symmetrize,
)
from jaxtyping import Array, Float
from pyrox_gauss import MultivariateNormal


__all__ = ["ConditionedFeatureGP", "FeatureGPPrior", "FeatureStatistics"]


class FeatureStatistics(eqx.Module):
    r"""All that `FeatureGPPrior` needs to know about the readings.

    With $\Phi \in \mathbb{R}^{N \times D_\phi}$ the features at the readings and
    $r = y - \mu(X)$ the readings without the prior mean. Every field is a sum over
    readings, so ``a + b`` are the statistics of both sets of them.

    Attributes:
        precision: $\Phi^\top \Sigma_\varepsilon^{-1} \Phi$.
        projection: $\Phi^\top \Sigma_\varepsilon^{-1} r$.
        energy: $r^\top \Sigma_\varepsilon^{-1} r$.
        log_noise: $\log \vert \Sigma_\varepsilon \vert$.
        count: $N$.
    """

    precision: Float[Array, "F F"]
    projection: Float[Array, " F"]
    energy: Float[Array, ""]
    log_noise: Float[Array, ""]
    count: Float[Array, ""]

    def __add__(self, other: FeatureStatistics) -> FeatureStatistics:
        """The statistics of both sets of readings."""
        return jax.tree.map(jnp.add, self, other)


class FeatureGPPrior(eqx.Module):
    r"""$f(x) = \mu(x) + \phi(x)^\top w$ with $w \sim \mathcal{N}(0, \Sigma_w)$.

    Exact inference in the space of the weights (Rasmussen & Williams, section
    2.1). `statistics` reads the data, in as many pieces as you like; `condition`
    and `log_marginal` see only their sum:

    $$
    \Lambda_{w \mid y} = \Sigma_w^{-1} + \Phi^\top \Sigma_\varepsilon^{-1} \Phi ,
    \qquad
    \mu_{w \mid y} = \Lambda_{w \mid y}^{-1} \Phi^\top \Sigma_\varepsilon^{-1} r .
    $$

    The statistics depend on the features, the mean and the noise, and not on
    ``weight_cov``. With sines or harmonics the variances and lengthscales of the
    kernel are all in ``weight_cov``, so the data are read once and a step of the
    fit costs $O(D_\phi^3)$, whatever $N$ is. Random Fourier features move with
    the lengthscales, and then the sums have to be made again.

    **In float32** the squares of the features lose half of the digits, and the
    evidence is a small difference of large numbers. The sums are made in float64
    when it is on (``jax_enable_x64``), also for readings in float32. Without it,
    keep $N \sigma_f^2 / \sigma_\varepsilon^2$ below $10^6$: 1,000 readings with 30
    times less noise than signal are fine. With 500 readings and 1,000 times less
    noise, a test of ours was wrong by 130 in an evidence of 2,900, and still
    right to 0.4 % of the signal in the mean.

    For readings that fit into memory, `pyrox_gp.GPPrior` with a feature kernel does
    the same. For a kernel that is no such product, see `pyrox_gp.SparseGPPrior`.

    Attributes:
        features: ``X -> Phi``, ``(N, D) -> (N, F)``, such as a fitted
            ``kernellib.LaplaceEigenfunctionFeatures``.
        weight_cov: $\Sigma_w$, a positive definite ``lineax`` operator. Features
            that already carry the variance of the kernel, as kernellib's do, take
            the identity.
        mean_fn: Callable ``X -> (N,)``, or ``None`` for zero.

    Examples:
        Two files, one posterior:

        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> from pyrox_gp import FeatureGPPrior
        >>> prior = FeatureGPPrior(
        ...     features=lambda t: jnp.hstack([jnp.cos(t), jnp.sin(t)]),
        ...     weight_cov=lx.DiagonalLinearOperator(jnp.ones(2)),
        ... )
        >>> t = jnp.linspace(0.0, 6.0, 50)[:, None]
        >>> tide = 0.5 * jnp.cos(t[:, 0])
        >>> total = prior.statistics(t[:25], tide[:25], 0.01)
        >>> total = total + prior.statistics(t[25:], tide[25:], 0.01)
        >>> posterior = prior.condition(total)
        >>> [round(float(w), 1) + 0.0 for w in posterior.weight_mean]
        [0.5, 0.0]
    """

    features: Callable[[Float[Array, "N D"]], Float[Array, "N F"]]
    weight_cov: lx.AbstractLinearOperator
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]] | None = None

    def mean(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """The prior mean at ``X``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros(X.shape[0], X.dtype)
        return self.mean_fn(X)

    def statistics(
        self,
        X: Float[Array, "N D"],
        y: Float[Array, " N"],
        noise_var: float | Float[Array, ""] | Float[Array, " N"],
    ) -> FeatureStatistics:
        """The sums over these readings; add those of other pieces with ``+``.

        Args:
            X: Inputs, shape ``(N, D)``.
            y: Readings, shape ``(N,)``.
            noise_var: One noise variance, or one per reading.
        """
        # float64 when it is on
        dtype = jnp.zeros((), float).dtype
        noise = jnp.broadcast_to(jnp.asarray(noise_var, dtype), y.shape)
        scale = 1 / jnp.sqrt(noise)
        # Σ_ε^(-1/2) Φ and Σ_ε^(-1/2) r
        features = einx.multiply("n, n f -> n f", scale, self.features(X).astype(dtype))
        residual = scale * (y - self.mean(X)).astype(dtype)
        return FeatureStatistics(
            precision=einx.dot("n f, n g -> f g", features, features),
            projection=einx.dot("n f, n -> f", features, residual),
            energy=jnp.sum(residual**2),
            log_noise=jnp.sum(jnp.log(noise)),
            count=jnp.asarray(y.shape[0], dtype),
        )

    def condition(self, statistics: FeatureStatistics) -> ConditionedFeatureGP:
        """The posterior given the readings behind ``statistics``."""
        cov = self.weight_cov
        if isinstance(cov, lx.IdentityLinearOperator):
            # it takes vectors of one dtype only, and the sums may be in another
            ones = jnp.ones(cov.in_size(), statistics.precision.dtype)
            cov = lx.DiagonalLinearOperator(ones)
        root = cholesky(cov)
        # I + L_wᵀ A L_w, whose eigenvalues are all at least 1
        half = _apply(root.T, statistics.precision)
        whitened = _apply(root.T, einx.id("f g -> g f", half))
        shifted = symmetrize(whitened) + jnp.eye(
            whitened.shape[0], dtype=whitened.dtype
        )
        # rounding of A can hide the 1 in float32, and then this adds what it needs
        inner = lx.MatrixLinearOperator(
            safe_cholesky(
                lx.MatrixLinearOperator(shifted, lx.positive_semidefinite_tag)
            ),
            lx.lower_triangular_tag,
        )
        # C⁻¹ L_wᵀ b, so that w = L_w C⁻ᵀ of it
        # throw=False: a reading that is NaN gives NaN, also inside jax.vmap
        half_solved = lx.linear_solve(
            inner, root.T.mv(statistics.projection), throw=False
        )
        explained = half_solved.value
        weights = root.mv(lx.linear_solve(inner.T, explained, throw=False).value)
        return ConditionedFeatureGP(
            prior=self,
            statistics=statistics,
            weight_mean=weights,
            weight_root=root,
            inner_root=inner,
            explained=jnp.sum(explained**2),
        )

    def log_marginal(self, statistics: FeatureStatistics) -> Float[Array, ""]:
        r"""The evidence $\log p(y)$ of the readings behind ``statistics``.

        In a NumPyro model: ``numpyro.factor("y", prior.log_marginal(total))``.
        """
        posterior = self.condition(statistics)
        log_det = cholesky_logdet(posterior.inner_root.as_matrix())
        return -0.5 * (
            statistics.energy
            - posterior.explained
            + log_det
            + statistics.log_noise
            + statistics.count * math.log(2 * math.pi)
        )


class ConditionedFeatureGP(eqx.Module):
    r"""The posterior of a `FeatureGPPrior`.

    The posterior covariance of the weights is $L_w (C C^\top)^{-1} L_w^\top$.

    Attributes:
        prior: The prior it came from.
        statistics: The sums over all the readings so far.
        weight_mean: $\mu_{w \mid y}$, shape ``(F,)``.
        weight_root: $L_w$, the Cholesky factor of $\Sigma_w$.
        inner_root: $C$, that of
            $I + L_w^\top \Phi^\top \Sigma_\varepsilon^{-1} \Phi L_w$.
        explained: The part of ``statistics.energy`` that the weights explain.
    """

    prior: FeatureGPPrior
    statistics: FeatureStatistics
    weight_mean: Float[Array, " F"]
    weight_root: lx.AbstractLinearOperator
    inner_root: lx.AbstractLinearOperator
    explained: Float[Array, ""]

    def _spread(self, features: Float[Array, "M F"]) -> Float[Array, "F M"]:
        # V = C⁻¹ L_wᵀ Φ_*ᵀ, so that Φ_* Σ_w|y Φ_*ᵀ = Vᵀ V
        rows = _apply(self.weight_root.T, einx.id("m f -> f m", features))
        return solve_columns(self.inner_root, rows)

    def predict(
        self, X_star: Float[Array, "M D"]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        """Mean and variance of ``f`` at ``X_star``, each of shape ``(M,)``."""
        features = self.prior.features(X_star)
        mean = features @ self.weight_mean + self.prior.mean(X_star)
        return mean, einx.sum("[f] m", self._spread(features) ** 2)

    def predict_linear(
        self, X_star: Float[Array, "M D"], weights: Float[Array, "J M"]
    ) -> MultivariateNormal:
        """The joint posterior of ``J`` weighted sums over the test points.

        Args:
            X_star: Test inputs, shape ``(M, D)``.
            weights: One row per sum, shape ``(J, M)``; see
                `pyrox_gp.ConditionedGP.predict_linear`.
        """
        features = einx.dot("j m, m f -> j f", weights, self.prior.features(X_star))
        spread = self._spread(features)
        covariance = einx.dot("f i, f j -> i j", spread, spread)
        return MultivariateNormal(
            features @ self.weight_mean + weights @ self.prior.mean(X_star),
            lx.MatrixLinearOperator(covariance, lx.positive_semidefinite_tag),
        )

    def sample(
        self, key: Array, X_star: Float[Array, "M D"], n_samples: int = 1
    ) -> Float[Array, "S M"]:
        """Joint posterior draws of ``f``, shape ``(S, M)``.

        A draw is a draw of the weights, so it is exact, it costs no more on a
        large map, and the same ``key`` gives the same functions at any points.
        """
        size = self.weight_mean.shape[0]
        normals = jax.random.normal(key, (size, n_samples), self.weight_mean.dtype)
        # w = μ + L_w C⁻ᵀ ε, (F, S)
        draws = _apply(self.weight_root, solve_columns(self.inner_root.T, normals))
        weights = self.weight_mean[:, None] + draws
        values = einx.dot("m f, f s -> s m", self.prior.features(X_star), weights)
        return values + self.prior.mean(X_star)

    def condition_on(
        self,
        X_new: Float[Array, "J D"],
        y_new: Float[Array, " J"],
        noise_var: float | Float[Array, ""] | Float[Array, " J"],
    ) -> ConditionedFeatureGP:
        """The posterior given these readings as well, the same as all at once."""
        new = self.prior.statistics(X_new, y_new, noise_var)
        return self.prior.condition(self.statistics + new)


def _apply(
    operator: lx.AbstractLinearOperator, columns: Float[Array, "F M"]
) -> Float[Array, "G M"]:
    """The operator on every column; a diagonal one costs ``F M`` products."""
    return jax.vmap(operator.mv, in_axes=1, out_axes=1)(columns)
