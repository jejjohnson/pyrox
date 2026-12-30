r"""SPDE (Matérn) components on a finite-element mesh or a regular grid (P7).

The SPDE approach (Lindgren, Rue & Lindström, 2011) represents a Matérn
field with smoothness $\nu$ in dimension $d$ as the solution of
$(\kappa^2 - \Delta)^{\alpha/2}(\tau x) = \mathcal W$, $\alpha = \nu + d/2$,
whose finite-element discretisation is a sparse GMRF. The component is
parameterised by the interpretable practical range $\rho$ and marginal
standard deviation $\sigma$ (`gaussx_linalg.matern_spde_params`), with the joint PC
prior `PCMatern` (R-INLA's ``inla.spde2.pcmatern``).
"""

from __future__ import annotations

import math

import equinox as eqx
import functax.geometry as fgeo
import functax.interp as finterp
import gaussx_infer
import gaussx_linalg
import jax.numpy as jnp
import kernellib
import lineax as lx
import numpy as np
import numpyro.distributions as dist
from jaxtyping import Array, ArrayLike, Float, Int
from numpyro.distributions.transforms import Transform

from pyrox_lgm._components._base import (
    AbstractComponent,
    Constraint,
    default_transform,
)
from pyrox_lgm._priors import PCMatern


class SPDE(AbstractComponent):
    r"""Matérn field via the SPDE, on a triangle mesh or a regular grid.

    Exactly one of ``mesh`` and ``grid`` is given:

    - ``mesh=(vertices, triangles)``: P1 finite elements on a triangulated
      surface (``vertices`` of shape ``(V, 2)`` or ``(V, 3)`` on a manifold),
      with lumped mass ``C̃`` and stiffness ``G`` from
      `kernellib.mesh_fem_matrices`; the precision is `gaussx_linalg.spde_precision`
      (sparse). Nodes are the vertices; `project_points` builds the
      barycentric projector for arbitrary locations. The field is 2-D
      (``d = 2``).
    - ``grid=shape``: the finite-difference SPDE on a regular lattice with
      ``spacing`` (`gaussx_linalg.spde_precision_grid`, diagonalised exactly by its
      Kronecker structure). Nodes are the grid cells in C order, node
      ``(i_1, ..., i_d)`` at ``(i_1, ..., i_d) * spacing``; `project_points`
      builds the multilinear projector for locations inside the grid (a
      functax `Linear` plan). ``d`` is ``len(shape)``.

    The hyperparameter ``"range_sigma"`` is the pair ``[range, sigma]``
    under the joint `PCMatern` prior.

    Args:
        mesh: ``(vertices, triangles)``.
        grid: Lattice shape.
        spacing: Grid spacing (``grid`` only).
        alpha: SPDE order $\alpha = \nu + d/2$, an integer (2 is the
            default Matérn-1 field in 2-D).
        name: Site-name prefix.
        prior: Joint prior on ``[range, sigma]``; default
            ``PCMatern(range0, 0.5, 1, 0.01, d)`` with ``range0`` a fifth of
            the domain's diameter.

    Examples:
        >>> import jax.numpy as jnp
        >>> import pyrox_lgm as lgm
        >>> spde = lgm.SPDE(grid=(30, 30), alpha=2)
        >>> g = spde.prior({"range_sigma": jnp.array([8.0, 2.0])})
        >>> var = g.marginal_variances().reshape(30, 30)
        >>> # ~ sigma^2 = 4 away from the border, up to the lattice discretisation
        >>> bool(abs(float(var[15, 15]) - 4.0) < 0.4)
        True
    """

    alpha: int = eqx.field(static=True)
    d: int = eqx.field(static=True)
    shape: tuple[int, ...] | None = eqx.field(static=True)
    spacing: float = eqx.field(static=True)
    vertices: Float[Array, "V D"] | None
    triangles: Int[Array, "T 3"] | None
    mass: lx.DiagonalLinearOperator | None
    stiffness: gaussx_linalg.SparseOperator | None
    name: str = eqx.field(static=True)
    prior_range_sigma: dist.Distribution

    def __init__(
        self,
        *,
        mesh: tuple[ArrayLike, ArrayLike] | None = None,
        grid: tuple[int, ...] | None = None,
        spacing: float = 1.0,
        alpha: int = 2,
        name: str = "spde",
        prior: dist.Distribution | None = None,
    ) -> None:
        if (mesh is None) == (grid is None):
            raise ValueError(
                "give exactly one of mesh=(vertices, triangles) or grid=shape"
            )
        self.alpha = int(alpha)
        self.spacing = float(spacing)
        self.name = name
        if mesh is not None:
            V = jnp.asarray(mesh[0])
            T = jnp.asarray(mesh[1])
            self.vertices, self.triangles = V, T
            self.mass, self.stiffness = kernellib.mesh_fem_matrices(V, T)
            self.shape = None
            self.d = 2
            extent = np.asarray(V.max(axis=0) - V.min(axis=0))
        else:
            assert grid is not None
            self.shape = tuple(int(s) for s in grid)
            self.vertices = self.triangles = None
            self.mass = self.stiffness = None
            self.d = len(self.shape)
            extent = (np.asarray(self.shape) - 1) * self.spacing
        if self.alpha - self.d / 2 <= 0:
            raise ValueError(
                f"alpha={self.alpha} gives smoothness nu = alpha - d/2 <= 0 "
                f"in d={self.d}"
            )
        if prior is None:
            range0 = float(np.linalg.norm(extent)) / 5.0
            prior = PCMatern(range0, 0.5, 1.0, 0.01, d=self.d)
        self.prior_range_sigma = prior

    @property
    def nu(self) -> float:
        """Smoothness $\\nu = \\alpha - d/2$."""
        return self.alpha - self.d / 2

    @property
    def n_nodes(self) -> int:
        if self.shape is not None:
            return int(np.prod(self.shape))
        assert self.vertices is not None
        return int(self.vertices.shape[0])

    def theta_spec(self) -> dict[str, tuple[dist.Distribution, Transform]]:
        p = self.prior_range_sigma
        return {"range_sigma": (p, default_transform(p))}

    def prior(
        self,
        theta: dict[str, Array],
        *,
        constraint: Constraint = "hard",
        soft_constraint_scale: float = 1e-3,
    ) -> gaussx_infer.GaussianMRF:
        del constraint, soft_constraint_scale  # proper
        range_, sigma = theta["range_sigma"][0], theta["range_sigma"][1]
        kappa, tau, alpha = gaussx_linalg.matern_spde_params(
            range_, sigma, self.nu, self.d
        )
        if self.shape is not None:
            Q = gaussx_linalg.spde_precision_grid(
                self.shape, kappa, tau, alpha, spacing=self.spacing
            )
        else:
            assert self.mass is not None and self.stiffness is not None
            Q = gaussx_linalg.spde_precision(
                self.mass, self.stiffness, kappa, tau, alpha
            )
        return gaussx_infer.GaussianMRF(jnp.zeros(self.n_nodes), Q)

    def assembly_precision(self, theta, gmrf):
        """The grid precision as a `gaussx_linalg.SparseOperator` (mesh: unchanged).

        ``Q = tau^2 h^d (kappa^2 I + h^-2 L)^alpha``, ``L`` the Kronecker sum
        of the axes' path-graph Laplacians, exactly `gaussx_linalg.spde_precision_grid`
        written entry-wise: ``alpha`` sparse products on a theta-free pattern.
        """
        if self.shape is None:
            return gmrf.precision
        range_, sigma = theta["range_sigma"][0], theta["range_sigma"][1]
        kappa, tau, alpha = gaussx_linalg.matern_spde_params(
            range_, sigma, self.nu, self.d
        )
        h = self.spacing
        n = self.n_nodes
        laplacian = _path_laplacians(self.shape)
        identity = lx.IdentityLinearOperator(laplacian.in_structure())
        r, c, v = gaussx_linalg.sparse_entries(laplacian / h**2 + identity * kappa**2)
        lower = np.flatnonzero(r >= c)
        psd = lx.positive_semidefinite_tag
        # kappa^2 I + h^-2 L
        base = gaussx_linalg.SparseOperator.from_coo(
            r[lower], c[lower], v[lower], (n, n), symmetric=True, tags=psd
        )
        power = gaussx_linalg.sparse_power(base, alpha)
        return gaussx_linalg.SparseOperator(
            tau**2 * h**self.d * power.values, power.pattern, tags=psd
        )

    def project_points(
        self, points: Float[ArrayLike, "n D"]
    ) -> gaussx_linalg.SparseOperator:
        r"""The ``(n, N)`` projector $A$ from the field's nodes to ``points``.

        Row $k$ holds the weights $\psi_i(s_k)$ of the nodes around location
        $s_k$, so $(A w)_k = \sum_i \psi_i(s_k) w_i$ interpolates a nodal
        field $w$; each row sums to one and reproduces affine fields exactly.

        - On a mesh, $\psi_i$ are the P1 hat functions: the barycentric
          weights of the triangle holding $s_k$ (`kernellib.mesh_fem_projector`,
          ``N = V``).
        - On a grid, $\psi_i$ are the multilinear hat functions of the
          lattice, $2^d$ entries per row (a functax `Linear` plan onto the
          node coordinates ``index * spacing``, ``N = prod(shape)``).

        Args:
            points: Locations, one row each, in the node coordinates: ``(n, 2)``
                or ``(n, 3)`` on a mesh, ``(n, d)`` on a grid.

        Returns:
            $A$, a `gaussx_linalg.SparseOperator` of shape ``(n, N)``.

        Raises:
            ValueError: If a location lies outside the mesh or the grid, or if
                ``points`` does not have ``d`` columns on a grid.

        Examples:
            >>> import numpy as np
            >>> import pyrox_lgm as lgm
            >>> spde = lgm.SPDE(grid=(3, 4), spacing=0.5)
            >>> A = np.asarray(spde.project_points(np.array([[0.25, 0.5]])).as_matrix())
            >>> A.shape, float(A.sum())
            ((1, 12), 1.0)
            >>> np.nonzero(A[0])[0].tolist(), A[0, [1, 5]].tolist()
            ([1, 5], [0.5, 0.5])
        """
        if self.shape is not None:
            return _grid_projector(self.shape, self.spacing, points)
        assert self.vertices is not None and self.triangles is not None
        return kernellib.mesh_fem_projector(self.vertices, self.triangles, points)


def _grid_projector(
    shape: tuple[int, ...], spacing: float, points: Float[ArrayLike, "n d"]
) -> gaussx_linalg.SparseOperator:
    """Multilinear ``(n, prod(shape))`` projector from C-ordered grid nodes."""
    pts = jnp.asarray(points)
    if not jnp.issubdtype(pts.dtype, jnp.floating):
        pts = pts.astype(float)
    d = len(shape)
    if pts.ndim != 2 or pts.shape[1] != d:
        raise ValueError(
            f"points must be (n, {d}) on a {d}-D grid; got shape {pts.shape}"
        )
    axes = [fgeo.Axis(jnp.arange(n, dtype=pts.dtype) * spacing) for n in shape]
    plan = finterp.Linear().plan(
        fgeo.RectilinearGrid(axes),
        fgeo.Points(pts),
        policies=finterp.Policies(outside="raise"),
    )
    indices, weights = plan.to_gaussx()  # (n, 2^d) node indices and weights
    n_points, taps = indices.shape
    rows = np.repeat(np.arange(n_points), taps)
    return gaussx_linalg.SparseOperator.from_coo(
        rows, np.asarray(indices).ravel(), weights.ravel(), (n_points, math.prod(shape))
    )


def _path_laplacians(shape: tuple[int, ...]) -> lx.AbstractLinearOperator:
    """``L_1 ⊕ ... ⊕ L_d`` of path-graph Laplacians (natural boundary)."""

    def path(n: int) -> gaussx_linalg.SparseOperator:
        deg = np.full(n, 2.0)
        deg[0] -= 1.0  # one neighbour at each end; a single node has none
        deg[-1] -= 1.0
        i = np.arange(n - 1)
        return gaussx_linalg.SparseOperator.from_coo(
            np.concatenate([np.arange(n), i + 1, i]),
            np.concatenate([np.arange(n), i, i + 1]),
            jnp.asarray(np.concatenate([deg, -np.ones(2 * (n - 1))])),
            (n, n),
        )

    ops = [path(n) for n in shape]
    out = ops[-1]
    for op in reversed(ops[:-1]):
        out = gaussx_linalg.KroneckerSum(op, out)
    return out
