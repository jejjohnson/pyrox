r"""Inter-domain inducing-feature families for sparse GPs.

An inducing *feature* generalizes an inducing *point*: instead of
$u_m = f(z_m)$ for a finite collection of pseudo-inputs, we take

$$
u_m = \langle f, \phi_m \rangle_{\mathcal{H}_k}
$$

for a basis $\{\phi_m\}$ of the kernel's RKHS. The payoff: when
$\{\phi_m\}$ is an eigenbasis of the (negative) Laplacian on the
input domain *and* the kernel is stationary, $K_{uu}$ becomes
diagonal — the bottleneck $M \times M$ solve degenerates to an
elementwise divide.

This module ships:

- `FourierInducingFeatures`     — VFF on the bounded box (Hensman
  et al. 2017)
- `SphericalHarmonicInducingFeatures` — VISH on the 2-sphere
  (Dutordoir et al. 2020)
- `LaplacianInducingFeatures`   — Laplacian eigenfeatures on a graph
- `ProjectedInducingFeatures`   — weighted sums of the function, such as its
  mean over a box, for any kernel (Lázaro-Gredilla & Figueiras-Vidal 2009)
- `DecoupledInducingFeatures`   — distinct mean / covariance bases
  (Cheng & Boots 2017)

All concretions implement the `InducingFeatures` protocol so that
`pyrox_gp.SparseGPPrior` can accept them in place of a raw ``Z``.

**Diagonal-structure invariant.** ``K_uu`` for the diagonal cases is
constructed via `lineax.DiagonalLinearOperator` and jitter is
folded into the diagonal vector — *never* added as ``jnp.eye``. This
preserves the structural dispatch in `gaussx_linalg.solve` /
`gaussx_linalg.cholesky`, which short-circuits diagonal operators to O(M)
elementwise ops. Test ``test_inducing_features.test_vff_k_uu_is_diagonal``
guards this end-to-end.
"""

from __future__ import annotations

import warnings
from typing import Literal, Protocol, runtime_checkable

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from functax.basis.fourier import fourier_basis, fourier_eigenvalues
from functax.basis.slepian import SlepianCapBasis, slepian_cap_basis
from functax.basis.sphere import harmonic_degrees, real_spherical_harmonics
from jaxtyping import Array, Float, Int, PRNGKeyArray
from pyrox._core import freeze

from pyrox_gp._basis._spectral_density import _isotropic_spectral_density
from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._kernels import RBF, Matern
from pyrox_gp._protocols import Kernel


@runtime_checkable
class InducingFeatures(Protocol):
    """Protocol for inter-domain inducing features.

    Implementations expose the inducing-prior covariance ``K_uu`` and the
    cross-covariance ``k_ux(X)`` between data points and inducing
    features. Diagonal-friendly concretions return
    `lineax.DiagonalLinearOperator` so the downstream solve dispatches
    to elementwise division.

    **Input shape is family-dependent.** ``k_ux`` takes a batch of data
    points ``X`` in whatever representation the family consumes:

    - `FourierInducingFeatures`: coordinates ``(N, D)``.
    - `SphericalHarmonicInducingFeatures`: unit vectors ``(N, 3)``.
    - `LaplacianInducingFeatures`: integer node indices ``(N,)``.
    - `ProjectedInducingFeatures`: coordinates ``(N, D)``.

    Each implementation validates its own expected shape and dtype.
    """

    @property
    def num_features(self) -> int: ...

    def K_uu(
        self, kernel: Kernel, *, jitter: float = 1e-6
    ) -> lx.AbstractLinearOperator: ...

    def k_ux(self, x: Array, kernel: Kernel) -> Float[Array, "N M"]: ...


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# a fitted model holds the plain kernellib kernel
_STATIONARY_KERNELS: tuple[type, ...] = (RBF, Matern, kl.RBF, kl.Matern)


def _is_stationary(kernel: Kernel) -> bool:
    """Whether ``kernel`` has a registered closed-form spectral density.

    Used as the structural-stationarity check for inducing features that
    derive ``K_uu`` from the kernel's closed-form spectral density. Conservative
    by design — kernels that *are* stationary but lack a registered
    spectral density (e.g. ``RationalQuadratic``) currently return ``False``.
    """
    return isinstance(kernel, _STATIONARY_KERNELS)


def _diagonal_with_jitter(
    diag: Float[Array, " M"], jitter: float
) -> lx.DiagonalLinearOperator:
    """Build a ``DiagonalLinearOperator`` with jitter folded into the vector.

    Critical for scalability: adding jitter via ``+ jnp.eye(M)`` would
    densify the operator and silently revert `gaussx_linalg.solve` to its
    O(M^3) fallback. Folding into the diagonal vector keeps dispatch in
    the elementwise-divide short-circuit.
    """
    return lx.DiagonalLinearOperator(diag + jitter)


# ---------------------------------------------------------------------------
# Fourier inducing features (VFF / HSGP-equivalent)
# ---------------------------------------------------------------------------


def _to_tuple(value: int | float | tuple, D: int, name: str) -> tuple:
    if isinstance(value, tuple | list):
        out = tuple(value)
        if len(out) != D:
            raise ValueError(
                f"{name} must have length {D} (one per input dim); got {len(out)}."
            )
        return out
    return (value,) * D


class FourierInducingFeatures(eqx.Module):
    r"""VFF — Variational Fourier inducing features on $[-L, L]^D$.

    For a stationary kernel with spectral density $S(\cdot)$, the
    basis $\{\phi_j\}$ of Laplacian eigenfunctions on the box gives

    $$
    K_{uu} = \mathrm{diag}\!\big(S(\sqrt{\lambda_j})\big),
    \qquad
    K_{ux}(x)_j = S(\sqrt{\lambda_j})\,\phi_j(x).
    $$

    With this convention $K_{ux} K_{uu}^{-1} = \phi_j(x)$, so the
    SVGP predictive mean reduces to a basis evaluation. ``K_{uu}`` is
    returned as a `lineax.DiagonalLinearOperator` to preserve the
    O(M) solve dispatch end-to-end.

    The field is zero on the walls of the box, which the kernel does not know.
    Keep the data about three lengthscales away from them: closer, the
    features claim variance that the kernel does not have, and the bound of a
    sparse GP is no longer a bound. In one dimension
    `pyrox_gp.MaternFourierInducingFeatures` has no walls.

    Attributes:
        in_features: Input dimension $D$.
        num_basis_per_dim: Per-axis number of 1D eigenfunctions; total
            count is ``prod(num_basis_per_dim)``.
        L: Per-axis box half-width.
    """

    in_features: int = eqx.field(static=True)
    num_basis_per_dim: tuple[int, ...] = eqx.field(static=True)
    L: tuple[float, ...] = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        in_features: int,
        num_basis_per_dim: int | tuple[int, ...],
        L: float | tuple[float, ...],
    ) -> FourierInducingFeatures:
        M_per = _to_tuple(num_basis_per_dim, in_features, "num_basis_per_dim")
        L_per = _to_tuple(L, in_features, "L")
        if any(L_d <= 0 for L_d in L_per):
            raise ValueError(f"L must be all positive; got {L_per}.")
        if any(M_d < 1 for M_d in M_per):
            raise ValueError(f"num_basis_per_dim must be all >= 1; got {M_per}.")
        return cls(
            in_features=in_features,
            num_basis_per_dim=M_per,
            L=tuple(float(L_d) for L_d in L_per),
        )

    @property
    def num_features(self) -> int:
        n = 1
        for m in self.num_basis_per_dim:
            n *= m
        return n

    def _check_stationary(self, kernel: Kernel) -> None:
        if not _is_stationary(kernel):
            raise ValueError(
                f"FourierInducingFeatures requires a stationary kernel with a "
                f"registered spectral density (RBF or Matern); got "
                f"{type(kernel).__name__}."
            )

    def K_uu(
        self, kernel: Kernel, *, jitter: float = 1e-6
    ) -> lx.DiagonalLinearOperator:
        """Diagonal $K_{uu}$ — entries ``S(sqrt(lambda_j))`` plus jitter."""
        self._check_stationary(kernel)
        with composite_call_context(kernel):
            lam = fourier_eigenvalues(self.num_basis_per_dim, self.L, self.in_features)
            S = _isotropic_spectral_density(kernel, lam, D=self.in_features)
        return _diagonal_with_jitter(S, jitter)

    def k_ux(self, x: Float[Array, "N D"], kernel: Kernel) -> Float[Array, "N M"]:
        """Cross-covariance entries $S(\\sqrt{\\lambda_j})\\,\\phi_j(x)$."""
        self._check_stationary(kernel)
        if x.ndim != 2 or x.shape[-1] != self.in_features:
            raise ValueError(f"x must be (N, {self.in_features}); got shape {x.shape}.")
        with composite_call_context(kernel):
            Phi, lam = fourier_basis(x, self.num_basis_per_dim, self.L)
            S = _isotropic_spectral_density(kernel, lam, D=self.in_features)
        return Phi * S[None, :]


# ---------------------------------------------------------------------------
# Spherical harmonic inducing features (VISH)
# ---------------------------------------------------------------------------


def funk_hecke_coefficients(
    kernel: Kernel,
    l_max: int,
    *,
    num_quadrature: int = 256,
) -> Float[Array, " l_max_plus_1"]:
    r"""Deprecated: use `kernellib.funk_hecke_coefficients` on a frozen kernel.

    Replace it with
    ``kernellib.funk_hecke_coefficients(pyrox._core.freeze(kernel), l_max)``,
    whose default convention is this function's,
    $a_l = 2\pi \int_{-1}^{1} \kappa(t)\,P_l(t)\,dt$.
    """
    warnings.warn(
        "pyrox_gp.funk_hecke_coefficients is deprecated; use "
        "kernellib.funk_hecke_coefficients(pyrox._core.freeze(kernel), l_max).",
        DeprecationWarning,
        stacklevel=2,
    )
    return kl.funk_hecke_coefficients(
        freeze(kernel), l_max, num_quadrature=num_quadrature
    )


class SphericalHarmonicInducingFeatures(eqx.Module):
    r"""VISH — inducing harmonics on $S^2$ (Dutordoir et al. 2020).

    For any zonal kernel $k(x, x') = \kappa(x \cdot x')$ on the
    unit 2-sphere, the Funk-Hecke theorem gives a diagonal $K_{uu}$
    whose eigenvalues are the kernel's Funk-Hecke coefficients
    $a_l$. The cross-covariance is $a_l\,Y_{lm}(x)$.

    Funk-Hecke coefficients are computed by Gauss-Legendre quadrature
    (arbitrary kernels supported, no closed form required). For
    kernels that have a closed-form Funk-Hecke series (RBF on S² via
    Bessel functions etc.), the numerical and analytic answers should
    agree to the quadrature tolerance.

    Attributes:
        l_max: Maximum harmonic degree, inclusive.
        num_quadrature: Gauss-Legendre nodes for the Funk-Hecke integral.
    """

    l_max: int = eqx.field(static=True)
    num_quadrature: int = eqx.field(static=True, default=256)

    @classmethod
    def init(
        cls, l_max: int, *, num_quadrature: int = 256
    ) -> SphericalHarmonicInducingFeatures:
        if l_max < 0:
            raise ValueError(f"l_max must be >= 0; got {l_max}.")
        if num_quadrature < 1:
            raise ValueError(f"num_quadrature must be >= 1; got {num_quadrature}.")
        return cls(l_max=l_max, num_quadrature=num_quadrature)

    @property
    def num_features(self) -> int:
        return (self.l_max + 1) ** 2

    def _per_feature_coeffs(self, kernel: Kernel) -> Float[Array, " M"]:
        a = kl.funk_hecke_coefficients(
            freeze(kernel), self.l_max, num_quadrature=self.num_quadrature
        )
        # Each l contributes 2l+1 features with the same coefficient.
        return jnp.concatenate(
            [jnp.full((2 * ell + 1,), a[ell]) for ell in range(self.l_max + 1)]
        )

    def K_uu(
        self, kernel: Kernel, *, jitter: float = 1e-6
    ) -> lx.DiagonalLinearOperator:
        """Diagonal $K_{uu}$ — Funk-Hecke coefficients per harmonic."""
        diag = self._per_feature_coeffs(kernel)
        return _diagonal_with_jitter(diag, jitter)

    def k_ux(
        self,
        unit_xyz: Float[Array, "N 3"],
        kernel: Kernel,
    ) -> Float[Array, "N M"]:
        r"""Cross-covariance: $a_l\,Y_{lm}(x)$."""
        if unit_xyz.ndim != 2 or unit_xyz.shape[-1] != 3:
            raise ValueError(f"unit_xyz must be (N, 3); got {unit_xyz.shape}.")
        Y = real_spherical_harmonics(unit_xyz, self.l_max)
        a_per_feature = self._per_feature_coeffs(kernel)
        return Y * a_per_feature[None, :]


class SlepianInducingFeatures(eqx.Module):
    r"""Region-localized Slepian inducing features on $S^2$.

    The retained Slepian functions are linear combinations ``G = Y C`` of the
    real spherical-harmonic basis evaluated in the cap-centred frame. For a
    zonal kernel with Funk-Hecke coefficients ``a_l`` this gives dense
    inducing covariance ``K_uu = C.T diag(a_l) C`` and cross-covariance
    ``K_ux = Y(R x) diag(a_l) C``, where ``R`` is the rotation aligning the
    cap centre with the north pole. The basis (a `SlepianCapBasis`)
    is built once at `init` time and stored on the module so that
    ``K_uu``, ``k_ux`` and ``num_features`` are cheap matrix multiplies.
    """

    l_max: int = eqx.field(static=True)
    cap_radius_deg: float = eqx.field(static=True)
    cap_centre_lonlat_deg: tuple[float, float] = eqx.field(static=True)
    eig_threshold: float = eqx.field(static=True)
    n_modes: int | None = eqx.field(static=True)
    num_quadrature: int = eqx.field(static=True)
    basis_num_quadrature: int | None = eqx.field(static=True)
    basis: SlepianCapBasis

    @classmethod
    def init(
        cls,
        *,
        l_max: int,
        cap_radius_deg: float,
        cap_centre_lonlat_deg: tuple[float, float],
        eig_threshold: float = 0.05,
        n_modes: int | None = None,
        num_quadrature: int = 256,
        basis_num_quadrature: int | None = None,
    ) -> SlepianInducingFeatures:
        if l_max < 0:
            raise ValueError(f"l_max must be >= 0; got {l_max}.")
        if cap_radius_deg <= 0.0 or cap_radius_deg > 180.0:
            raise ValueError(
                f"cap_radius_deg must lie in (0, 180]; got {cap_radius_deg}."
            )
        if num_quadrature < 1:
            raise ValueError(f"num_quadrature must be >= 1; got {num_quadrature}.")
        if n_modes is not None and n_modes < 1:
            raise ValueError(f"n_modes must be >= 1; got {n_modes}.")
        if len(cap_centre_lonlat_deg) != 2:
            raise ValueError(
                "cap_centre_lonlat_deg must contain (lon, lat); "
                f"got {cap_centre_lonlat_deg}."
            )
        lon, lat = cap_centre_lonlat_deg
        # Build the basis once at construction so K_uu / k_ux are matrix
        # multiplies; cap geometry is static, so the eigensolve does not
        # rerun per call.
        basis = slepian_cap_basis(
            l_max,
            jnp.deg2rad(cap_radius_deg),
            n_modes=n_modes,
            eig_threshold=eig_threshold,
            lonlat_centre=jnp.deg2rad(jnp.asarray((float(lon), float(lat)))),
            num_quadrature=basis_num_quadrature,
        )
        return cls(
            l_max=l_max,
            cap_radius_deg=float(cap_radius_deg),
            cap_centre_lonlat_deg=(float(lon), float(lat)),
            eig_threshold=float(eig_threshold),
            n_modes=n_modes,
            num_quadrature=num_quadrature,
            basis_num_quadrature=basis_num_quadrature,
            basis=basis,
        )

    @property
    def num_features(self) -> int:
        return self.basis.num_modes

    def _per_feature_coeffs(self, kernel: Kernel) -> Float[Array, " M"]:
        a = kl.funk_hecke_coefficients(
            freeze(kernel), self.l_max, num_quadrature=self.num_quadrature
        )
        return a[jnp.asarray(harmonic_degrees(self.l_max))]

    def K_uu(
        self, kernel: Kernel, *, jitter: float | None = None
    ) -> lx.MatrixLinearOperator:
        """Dense Slepian inducing covariance with diagonal jitter."""
        a_per_feature = self._per_feature_coeffs(kernel)
        # Scale each feature row by its Funk-Hecke coefficient, then form the
        # Gram K = Φᵀ diag(a) Φ by contracting the feature axis f.
        weighted_coeffs = einx.multiply(
            "f m, f -> f m", self.basis.coeffs, a_per_feature
        )
        K = einx.dot("f i, f j -> i j", self.basis.coeffs, weighted_coeffs)
        K = K.at[jnp.diag_indices_from(K)].add(resolve_jitter(jitter, jnp.diagonal(K)))
        return lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)

    def k_ux(
        self,
        unit_xyz: Float[Array, "N 3"],
        kernel: Kernel,
    ) -> Float[Array, "N K"]:
        """Cross-covariance between unit-sphere inputs and Slepian features.

        Spherical harmonics are evaluated in the cap-centred frame to match
        `SlepianCapBasis.evaluate`; without this rotation, two
        ``SlepianInducingFeatures`` differing only in cap centre would
        produce the same cross-covariance.
        """
        if unit_xyz.ndim != 2 or unit_xyz.shape[-1] != 3:
            raise ValueError(f"unit_xyz must be (N, 3); got {unit_xyz.shape}.")
        centred = self.basis.centred_coordinates(unit_xyz)
        Y = real_spherical_harmonics(centred, self.l_max)
        a_per_feature = self._per_feature_coeffs(kernel)
        # Weight each harmonic by its Funk-Hecke coefficient, then project
        # onto the Slepian modes by contracting the feature axis f.
        Y_weighted = einx.multiply("n f, f -> n f", Y, a_per_feature)
        return einx.dot("n f, f m -> n m", Y_weighted, self.basis.coeffs)


# ---------------------------------------------------------------------------
# Graph Laplacian inducing features
# ---------------------------------------------------------------------------


def _graph_spectrum(
    kernel: Kernel, eigvals: Float[Array, " M"], n_nodes: int
) -> Float[Array, " M"]:
    """Graph spectrum of ``kernel`` at Laplacian eigenvalues ``eigvals``.

    `RBF` maps to the heat spectrum, `Matern` to the graph Matérn spectrum
    of Borovitskiy et al. (2021), both scaled so that the average marginal
    variance over ``n_nodes`` is the kernel's variance.
    """
    if not isinstance(kernel, _STATIONARY_KERNELS):
        raise NotImplementedError(
            "LaplacianInducingFeatures supports RBF (graph heat) and Matern "
            f"(graph Matérn) kernels; got {type(kernel).__name__}."
        )
    with composite_call_context(kernel):
        frozen = freeze(kernel)
    if isinstance(frozen, kl.Matern):
        return kl.functional.graph_matern_spectrum(
            eigvals,
            nu=frozen.nu,
            lengthscale=frozen.lengthscale,
            variance=frozen.variance,
            n_nodes=n_nodes,
        )
    return kl.functional.graph_heat_spectrum(
        eigvals,
        lengthscale=frozen.lengthscale,
        variance=frozen.variance,
        n_nodes=n_nodes,
    )


class LaplacianInducingFeatures(eqx.Module):
    r"""Inducing features from low-frequency graph Laplacian eigenvectors.

    For a graph Laplacian with smallest eigenpairs $(\lambda_k, \phi_k)$,
    the inducing variables $u_k = \phi_k^\top f$ of a graph GP
    $f \sim \mathcal{GP}(0, U \Phi(\Lambda) U^\top)$ satisfy

    $$
    \operatorname{Cov}(u_k, u_l) = \Phi(\lambda_k)\,\delta_{kl}, \qquad
    \operatorname{Cov}(u_k, f(v)) = \Phi(\lambda_k)\,\phi_k(v),
    $$

    so $K_{uu}$ is diagonal. $\Phi$ is the graph heat spectrum for
    `pyrox_gp.RBF` and the graph Matérn spectrum of Borovitskiy et al.
    (2021) for `pyrox_gp.Matern`, normalised so the average marginal
    variance over the nodes is the kernel's variance. Eigenpairs come from
    `kernellib.laplacian_eigpairs`, which scales past the dense
    eigendecomposition (Kronecker on grid graphs, Lanczos, ARPACK).

    Attributes:
        eigvals: ``(M,)`` Laplacian eigenvalues.
        eigvecs: ``(V, M)`` Laplacian eigenvectors.

    Note:
        ``X`` is a vector of *node indices* (integer-valued), not
        coordinates. The returned cross-covariance gathers the relevant
        rows of ``eigvecs``.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> from pyrox_gp import LaplacianInducingFeatures, Matern
        >>> features = LaplacianInducingFeatures.fit(kl.grid_graph((10, 10)), 20)
        >>> features.K_uu(Matern(nu=1.5)).diagonal.shape
        (20,)
    """

    eigvals: Float[Array, " M"]
    eigvecs: Float[Array, "V M"]

    @classmethod
    def fit(
        cls,
        graph: kl.AbstractGraph | Float[Array, "V V"],
        num_basis: int,
        *,
        normalization: Literal["unnormalized", "symmetric"] = "symmetric",
        method: Literal["dense", "kronecker", "lanczos", "arpack"] | None = None,
        key: PRNGKeyArray | None = None,
        normalized: bool | None = None,
    ) -> LaplacianInducingFeatures:
        """Take the ``num_basis`` smallest Laplacian eigenpairs of ``graph``.

        Args:
            graph: A kernellib graph or a dense symmetric adjacency matrix.
            num_basis: Number of eigenpairs ``M``.
            normalization: Laplacian normalisation.
            method: Eigensolver, passed to `kernellib.laplacian_eigpairs`
                (``None`` picks one from the graph).
            key: PRNG key for the randomised solvers.
            normalized: Deprecated alias: ``True`` is ``"symmetric"``,
                ``False`` is ``"unnormalized"``. Removed in 0.3.

        Returns:
            The fitted features.
        """
        if normalized is not None:
            warnings.warn(
                "normalized= is deprecated; use normalization="
                '"symmetric" or "unnormalized". It is removed in 0.3.',
                DeprecationWarning,
                stacklevel=2,
            )
            normalization = "symmetric" if normalized else "unnormalized"
        eigvals, eigvecs = kl.laplacian_eigpairs(
            graph, num_basis, normalization=normalization, method=method, key=key
        )
        return cls(eigvals=eigvals, eigvecs=eigvecs)

    @property
    def num_features(self) -> int:
        return int(self.eigvals.shape[0])

    @property
    def n_nodes(self) -> int:
        """Number of graph nodes ``V``, used for the variance normalisation."""
        return int(self.eigvecs.shape[0])

    def K_uu(
        self, kernel: Kernel, *, jitter: float = 1e-6
    ) -> lx.DiagonalLinearOperator:
        S = _graph_spectrum(kernel, self.eigvals, self.n_nodes)
        return _diagonal_with_jitter(S, jitter)

    def k_ux(
        self, node_indices: Int[Array, " N"], kernel: Kernel
    ) -> Float[Array, "N M"]:
        if node_indices.ndim != 1:
            raise ValueError(
                "node_indices must be a 1D integer array; got shape "
                f"{node_indices.shape}."
            )
        S = _graph_spectrum(kernel, self.eigvals, self.n_nodes)
        rows = self.eigvecs[node_indices]
        return rows * S[None, :]


# ---------------------------------------------------------------------------
# Projections of the function (Lázaro-Gredilla & Figueiras-Vidal 2009)
# ---------------------------------------------------------------------------


class ProjectedInducingFeatures(eqx.Module):
    r"""Inducing variables that are weighted sums of the function.

    Each inducing variable looks at the function at ``Q`` nodes,

    $$
    u_m = \sum_{q=1}^{Q} w_{mq}\, f(x_{mq})
        \approx \int g_m(x)\, f(x)\, \mathrm{d}x,
    $$

    so that, for any kernel,

    $$
    \mathrm{cov}(f(x), u_m) = \sum_q w_{mq}\, k(x, x_{mq}), \qquad
    \mathrm{cov}(u_m, u_n) = \sum_{q,r} w_{mq}\, w_{nr}\, k(x_{mq}, x_{nr}).
    $$

    One node with weight one is an inducing point. `box_average` gives the mean
    over a box, and two nodes with opposite weights give a difference. The sum is
    itself a linear functional of $f$, so the ELBO is a lower bound with any
    number of nodes: more nodes change what $u_m$ is, not whether it is valid.

    ``K_uu`` takes $(MQ)^2$ kernel evaluations and ``k_ux`` takes $NMQ$, held in
    memory as ``(M, M)`` and ``(N, M)`` arrays. ``K_uu`` is dense.

    Attributes:
        nodes: Where each variable looks, shape ``(M, Q, D)``.
        weights: How much each node counts, shape ``(M, Q)``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import Matern, ProjectedInducingFeatures, SparseGPPrior
        >>> centres = jnp.array([[0.5], [1.5], [2.5]])
        >>> means = ProjectedInducingFeatures.box_average(centres, jnp.array([1.0]))
        >>> prior = SparseGPPrior(Matern(nu=1.5), inducing=means)
        >>> prior.cross_covariance(jnp.zeros((4, 1))).shape
        (4, 3)
    """

    nodes: Float[Array, "M Q D"]
    weights: Float[Array, "M Q"]

    def __check_init__(self) -> None:
        if self.nodes.ndim != 3 or self.weights.shape != self.nodes.shape[:2]:
            raise ValueError(
                "nodes must be (M, Q, D) and weights (M, Q); got "
                f"{self.nodes.shape} and {self.weights.shape}."
            )

    @classmethod
    def box_average(
        cls,
        centres: Float[Array, "M D"],
        widths: Float[Array, " D"] | Float[Array, "M D"],
        *,
        nodes_per_dim: int = 2,
    ) -> ProjectedInducingFeatures:
        """The mean of the function over boxes, by Gauss–Legendre quadrature.

        Args:
            centres: The centres of the boxes, shape ``(M, D)``.
            widths: Their full widths along each input, ``(D,)`` for equal boxes
                or ``(M, D)``.
            nodes_per_dim: Nodes along each input, so ``Q = nodes_per_dim**D``.
        """
        if nodes_per_dim < 1:
            raise ValueError(f"nodes_per_dim must be >= 1; got {nodes_per_dim}.")
        num, dim = centres.shape
        # on [−1, 1], with ∑ w = 2
        t, w = np.polynomial.legendre.leggauss(nodes_per_dim)
        grid = np.stack(np.meshgrid(*[t] * dim, indexing="ij"), -1).reshape(-1, dim)
        product = np.stack(np.meshgrid(*[w / 2] * dim, indexing="ij"), -1)
        weights = jnp.asarray(product.reshape(-1, dim).prod(-1), centres.dtype)
        half = 0.5 * jnp.broadcast_to(jnp.asarray(widths, centres.dtype), (num, dim))
        # x_mq = c_m + ½ width_m ⊙ t_q
        steps = einx.multiply("m d, q d -> m q d", half, jnp.asarray(grid, half.dtype))
        return cls(
            nodes=centres[:, None, :] + steps,
            weights=jnp.broadcast_to(weights, (num, weights.shape[0])),
        )

    @property
    def num_features(self) -> int:
        return self.nodes.shape[0]

    def K_uu(
        self, kernel: Kernel, *, jitter: float | None = None
    ) -> lx.MatrixLinearOperator:
        """Covariance between the weighted sums, dense, with diagonal jitter."""
        with composite_call_context(kernel):
            plain = freeze_kernel(kernel)

        def add(total: Array, node: tuple[Array, Array]) -> tuple[Array, None]:
            x, w = node
            # ∑_r w_nr k(x_mq, x_nr), then the weight of node q
            return total + w[:, None] * self._cross(x, plain), None

        by_node = (jnp.swapaxes(self.nodes, 0, 1), self.weights.T)
        K, _ = jax.lax.scan(add, self._empty(self.nodes[:, 0], plain), by_node)
        # symmetric up to rounding
        K = 0.5 * (K + K.T)
        K = K.at[jnp.diag_indices_from(K)].add(resolve_jitter(jitter, jnp.diagonal(K)))
        return lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)

    def k_ux(self, x: Float[Array, "N D"], kernel: Kernel) -> Float[Array, "N M"]:
        r"""Cross-covariance $\sum_q w_{mq}\, k(x, x_{mq})$."""
        if x.ndim != 2 or x.shape[-1] != self.nodes.shape[-1]:
            raise ValueError(
                f"x must be (N, {self.nodes.shape[-1]}); got shape {x.shape}."
            )
        with composite_call_context(kernel):
            plain = freeze_kernel(kernel)
        return self._cross(x, plain)

    def _cross(self, x: Float[Array, "N D"], plain: Kernel) -> Float[Array, "N M"]:
        """``k_ux`` for a kernel without sites, one node at a time."""

        def add(total: Array, node: tuple[Array, Array]) -> tuple[Array, None]:
            z, w = node
            return total + plain(x, z) * w, None

        by_node = (jnp.swapaxes(self.nodes, 0, 1), self.weights.T)
        return jax.lax.scan(add, self._empty(x, plain), by_node)[0]

    def _empty(self, x: Float[Array, "N D"], plain: Kernel) -> Float[Array, "N M"]:
        """Zeros in the dtype that the kernel and the weights promote to."""
        block = jax.eval_shape(lambda: plain(x, self.nodes[:, 0]) * self.weights[:, 0])
        return jnp.zeros(block.shape, block.dtype)


# ---------------------------------------------------------------------------
# Decoupled inducing features (Cheng & Boots 2017)
# ---------------------------------------------------------------------------


class DecoupledInducingFeatures(eqx.Module):
    r"""Decoupled mean / covariance inducing-feature bases (Cheng & Boots 2017).

    Two independent inducing-feature sets:

    - ``mean_features``: a large ``alpha``-basis used by the SVGP
      posterior *mean* (cheap — predictive mean cost is linear in the
      mean-basis size).
    - ``cov_features``: a small ``beta``-basis used for the posterior
      *covariance* (the true bottleneck; keep this small).

    The two bases need not share the same family — a common pattern is a
    large Fourier basis for the mean and a small spherical-harmonic
    basis for the covariance, or vice versa. The downstream guide
    consumes both via the standard SVGP machinery.

    Attributes:
        mean_features: Inducing-feature object backing the predictive mean.
        cov_features: Inducing-feature object backing the predictive covariance.

    Note:
        ``DecoupledInducingFeatures`` itself does *not* implement
        `InducingFeatures` (no single ``K_uu`` makes sense for two
        bases). Consumers should access ``.mean_features`` and
        ``.cov_features`` directly. For one family of features, or points,
        `pyrox_gp.DecoupledGuide` is the guide with a large basis for the mean
        and a small one for the covariance.
    """

    mean_features: InducingFeatures
    cov_features: InducingFeatures

    @property
    def num_mean_features(self) -> int:
        return self.mean_features.num_features

    @property
    def num_cov_features(self) -> int:
        return self.cov_features.num_features


__all__ = [
    "DecoupledInducingFeatures",
    "FourierInducingFeatures",
    "InducingFeatures",
    "LaplacianInducingFeatures",
    "ProjectedInducingFeatures",
    "SlepianInducingFeatures",
    "SphericalHarmonicInducingFeatures",
    "funk_hecke_coefficients",
]
