r"""Waves on an interval as inducing features, and products of two feature sets.

`pyrox_gp.FourierInducingFeatures` takes the sines of a box with zero walls and
treats them as eigenfunctions of the kernel, which only holds when the data
keep away from the walls. `MaternFourierInducingFeatures` is the construction
of Hensman et al. (2017): projections in the kernel's own RKHS on the interval.
Nothing is approximated and there are no walls, and the price is a covariance
$K_{uu}$ that is diagonal plus a rank of one, two or three.

`KroneckerInducingFeatures` multiplies two sets for a separable kernel, for
example spherical harmonics in space and waves in time.

References:
    Hensman, J., Durrande, N., and Solin, A. (2017). *Variational Fourier
    features for Gaussian processes*. JMLR 18(151).
"""

from __future__ import annotations

import einx
import equinox as eqx
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
from functax.basis.features import seasonal_features
from gaussx_infer import MaternSDE
from gaussx_linalg import (
    Kronecker,
    LowRankUpdate,
    cholesky,
    low_rank_plus_diag,
    solve_columns,
)
from jaxtyping import Array, Float
from pyrox._core import freeze

from pyrox_gp._inducing import InducingFeatures, _diagonal_with_jitter
from pyrox_gp._kernel_operator import composite_call_context
from pyrox_gp._protocols import Kernel


class MaternFourierInducingFeatures(eqx.Module):
    r"""Variational Fourier features of a Matérn kernel on $[a, b]$.

    The features are a constant and $F$ pairs of a cosine and a sine that fit
    into the interval, $\omega_j = 2\pi j / (b - a)$,

    $$
    \phi(t) = \big(1, \cos\omega_1(t - a), \dots, \cos\omega_F(t - a),
    \sin\omega_1(t - a), \dots, \sin\omega_F(t - a)\big),
    \qquad u_j = \langle f, \phi_j \rangle_{\mathcal{H}},
    $$

    with the inner product of the kernel's RKHS on $[a, b]$. The reproducing
    property gives $\mathrm{cov}(u_j, f(t)) = \phi_j(t)$ exactly, so the bound
    of a sparse GP stays a bound. With the state-space form of the kernel, the
    inner product splits into an integral over the interval and the state at
    its left end $a$,

    $$
    K_{uu} = \mathrm{diag}(d) + V P_\infty^{-1} V^\top, \qquad
    d_0 = \frac{b - a}{S(0)}, \quad d_j = \frac{b - a}{2 S(\omega_j)},
    $$

    where $S$ is the spectral density, the rows of $V$ hold $\phi_j$ and its
    first $\nu - 1/2$ derivatives at $a$, and $P_\infty$ is the stationary
    covariance of $f$ and the same derivatives.

    Every input, for training and prediction, must lie inside $[a, b]$:
    outside, the covariance with $f$ is not $\phi_j$. Leave about three
    lengthscales of room at both ends. A wave that fits into the interval has
    the same value at $a$ and $b$, so even infinitely many of them cannot
    describe a field that differs there. If the lengthscale is learned, choose
    the interval for the longest one that is plausible: without the room, the
    bound prefers a short lengthscale.

    Attributes:
        lower: Left end $a$.
        upper: Right end $b$.
        num_frequencies: Number $F$ of pairs; there are $2F + 1$ features.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import Matern, MaternFourierInducingFeatures, SparseGPPrior
        >>> waves = MaternFourierInducingFeatures.init(0.0, 10.0, num_frequencies=8)
        >>> prior = SparseGPPrior(Matern(nu=1.5), inducing=waves)
        >>> prior.cross_covariance(jnp.linspace(1.0, 9.0, 5)[:, None]).shape
        (5, 17)
    """

    lower: float = eqx.field(static=True)
    upper: float = eqx.field(static=True)
    num_frequencies: int = eqx.field(static=True)

    @classmethod
    def init(
        cls, lower: float, upper: float, *, num_frequencies: int
    ) -> MaternFourierInducingFeatures:
        """Waves on ``[lower, upper]``.

        Args:
            lower: Left end of the interval.
            upper: Right end of the interval.
            num_frequencies: Number of cosine and sine pairs.

        Returns:
            The features.

        Raises:
            ValueError: If the interval is empty or there is no pair.
        """
        if not upper > lower:
            raise ValueError(f"upper must be above lower; got [{lower}, {upper}].")
        if num_frequencies < 1:
            raise ValueError(f"num_frequencies must be >= 1; got {num_frequencies}.")
        return cls(float(lower), float(upper), num_frequencies)

    @property
    def num_features(self) -> int:
        return 2 * self.num_frequencies + 1

    def _frequencies(self, dtype: jnp.dtype) -> Float[Array, " F"]:
        step = 2.0 * jnp.pi / (self.upper - self.lower)
        return step * jnp.arange(1, self.num_frequencies + 1, dtype=dtype)

    def _frozen(self, kernel: Kernel) -> kl.Matern:
        frozen = freeze(kernel)
        if not isinstance(frozen, kl.Matern) or frozen.nu not in (0.5, 1.5, 2.5):
            raise ValueError(
                "MaternFourierInducingFeatures needs a Matern kernel with nu 0.5, "
                f"1.5 or 2.5; got {type(frozen).__name__}."
            )
        return frozen

    def K_uu(self, kernel: Kernel, *, jitter: float = 1e-6) -> LowRankUpdate:
        """Covariance of the features: a diagonal plus a rank of ``nu + 1/2``."""
        matern = self._frozen(kernel)
        variance, lengthscale = matern.variance, jnp.reshape(matern.lengthscale, ())
        order = int(matern.nu - 0.5)
        P_inf = MaternSDE(variance, lengthscale, order).sde_params().P_inf
        assert P_inf is not None  # a Matern process is stationary
        w = self._frequencies(P_inf.dtype)
        # d₀ = T / S(0),  d_j = T / (2 S(ω_j)),  T = b − a
        S = matern.spectral_density(
            jnp.concatenate([jnp.zeros(1, w.dtype), w])[:, None]
        )
        half = (self.upper - self.lower) / (2.0 * S)
        diag = jnp.concatenate([2.0 * half[:1], half[1:], half[1:]])
        # the n-th derivatives at t = a: ωⁿ cos(nπ/2) and ωⁿ sin(nπ/2)
        at_end = jnp.stack(
            [
                jnp.concatenate(
                    [
                        jnp.full(1, float(n == 0), w.dtype),
                        (1.0, 0.0, -1.0)[n] * w**n,
                        (0.0, 1.0, 0.0)[n] * w**n,
                    ]
                )
                for n in range(order + 1)
            ],
            axis=1,
        )  # (M, nu + 1/2)
        P_op = lx.MatrixLinearOperator(P_inf, lx.positive_semidefinite_tag)
        # V P∞⁻¹ Vᵀ = U Uᵀ with U = V L⁻ᵀ, P∞ = L Lᵀ
        U = solve_columns(cholesky(P_op), at_end.T).T
        return low_rank_plus_diag(diag + jitter, U, psd=True)

    def k_ux(self, x: Float[Array, "N 1"], kernel: Kernel) -> Float[Array, "N M"]:
        r"""Cross-covariance: the waves $\phi_j(t)$, whatever the settings are."""
        if x.ndim != 2 or x.shape[-1] != 1:
            raise ValueError(f"x must be (N, 1); got shape {x.shape}.")
        self._frozen(kernel)
        waves = seasonal_features(
            x[:, 0] - self.lower, [self.upper - self.lower], [self.num_frequencies]
        )
        return jnp.concatenate([jnp.ones((x.shape[0], 1), waves.dtype), waves], axis=1)


class KroneckerInducingFeatures(eqx.Module):
    r"""Every feature of one set times every feature of another.

    For a separable kernel $k((x, t), (x', t')) = k_s(x, x')\,k_t(t, t')$ and
    projections $u^s_i$ and $u^t_j$, the products are inducing features with

    $$
    K_{uu} = K_{uu}^s \otimes K_{uu}^t, \qquad
    \mathrm{cov}\big(u_{ij}, f(x, t)\big) = k^s_{u_i}(x)\,k^t_{u_j}(t).
    $$

    Two diagonal factors give a diagonal $K_{uu}$. The kernel is written as in
    `kernellib.KroneckerFeatures`, one factor for the leading ``space_dims``
    columns of the inputs and one for the rest. Give the variance to one of the
    factors and fix the other at 1, since the data only see the product. Two
    kernels of the same class need different ``pyrox_name`` values.

    Attributes:
        space: Inducing features of the first factor.
        time: Inducing features of the second factor.
        space_dims: Number of leading input columns that belong to ``space``.

    Examples:
        >>> import kernellib as kl
        >>> from pyrox_gp import (
        ...     KroneckerInducingFeatures,
        ...     Matern,
        ...     MaternFourierInducingFeatures,
        ...     SparseGPPrior,
        ...     SphericalHarmonicInducingFeatures,
        ... )
        >>> features = KroneckerInducingFeatures(
        ...     space=SphericalHarmonicInducingFeatures.init(l_max=4),
        ...     time=MaternFourierInducingFeatures.init(0.0, 10.0, num_frequencies=6),
        ...     space_dims=3,
        ... )
        >>> kernel = kl.Product(
        ...     kl.ActiveDims(Matern(nu=1.5, pyrox_name="space"), dims=(0, 1, 2)),
        ...     kl.ActiveDims(Matern(nu=0.5, pyrox_name="time"), dims=(3,)),
        ... )
        >>> SparseGPPrior(kernel, inducing=features).num_inducing
        325
    """

    space: InducingFeatures
    time: InducingFeatures
    space_dims: int = eqx.field(static=True)

    def __check_init__(self) -> None:
        if self.space_dims < 1:
            raise ValueError(f"space_dims must be >= 1; got {self.space_dims}.")

    @property
    def num_features(self) -> int:
        return self.space.num_features * self.time.num_features

    def _factors(self, kernel: Kernel) -> tuple[Kernel, Kernel]:
        if isinstance(kernel, kl.Product) and len(kernel.kernels) == 2:
            space, time = kernel.kernels
            if (
                isinstance(space, kl.ActiveDims)
                and isinstance(time, kl.ActiveDims)
                and space.dims == tuple(range(self.space_dims))
                and time.dims
                == tuple(range(self.space_dims, self.space_dims + len(time.dims)))
            ):
                return space.kernel, time.kernel
        raise ValueError(
            "KroneckerInducingFeatures needs the kernel kl.Product(kl.ActiveDims("
            f"k_s, dims={tuple(range(self.space_dims))}), kl.ActiveDims(k_t, "
            f"dims=({self.space_dims}, ...)))."
        )

    def K_uu(
        self, kernel: Kernel, *, jitter: float | None = None
    ) -> lx.AbstractLinearOperator:
        """Kronecker product of the two covariances, each with its own jitter.

        With ``None`` each factor adds its own default.
        """
        added = {} if jitter is None else {"jitter": jitter}
        k_s, k_t = self._factors(kernel)
        with composite_call_context(kernel):
            K_s = self.space.K_uu(k_s, **added)
            K_t = self.time.K_uu(k_t, **added)
        if isinstance(K_s, lx.DiagonalLinearOperator) and isinstance(
            K_t, lx.DiagonalLinearOperator
        ):
            both = einx.multiply("s, t -> s t", K_s.diagonal, K_t.diagonal)
            return _diagonal_with_jitter(both.reshape(-1), 0.0)
        return Kronecker(K_s, K_t)

    def k_ux(self, x: Float[Array, "N D"], kernel: Kernel) -> Float[Array, "N M"]:
        """Cross-covariance: the row-wise products of the two factors."""
        if x.ndim != 2 or x.shape[-1] <= self.space_dims:
            raise ValueError(
                f"x must be (N, D) with D > {self.space_dims}; got {x.shape}."
            )
        k_s, k_t = self._factors(kernel)
        with composite_call_context(kernel):
            K_s = self.space.k_ux(x[:, : self.space_dims], k_s)
            K_t = self.time.k_ux(x[:, self.space_dims :], k_t)
        return einx.multiply("n s, n t -> n (s t)", K_s, K_t)


__all__ = ["KroneckerInducingFeatures", "MaternFourierInducingFeatures"]
