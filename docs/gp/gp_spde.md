---
title: "9.2 · SPDE on a mesh: triangles instead of a table"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.2 SPDE on a mesh"
description: "The salinity of the Baltic Sea from 67,852 ship casts. How a Matérn kernel turns into an equation, the equation into triangles, and the triangles into a sparse precision; how small the triangles have to be, what goes wrong at the edge, and whether the coast is worth it."
label: "gp-spde"
date: "2026-12-25"
keywords: ["Gaussian processes", "SPDE", "finite elements", "mesh", "Matérn", "precision matrix", "Baltic Sea", "salinity", "gaussx", "pyrox-lgm"]
abbreviations:
  SPDE: Stochastic partial differential equation
  FEM: Finite element method
---

+++ {"part": "abstract"}

A Matérn field is the answer to an equation. This sounds like a detail, but it is one of the most useful facts in this series. We know how to solve equations on a coast full of islands: cover the water with triangles, and solve for the corners. The result is a sparse precision whose size depends on the number of triangles and not on the number of readings. We use it for the salinity of the Baltic Sea, where 67,852 ship casts would need a table of 37 GB, and the factor of the mesh fits into 1 MB. The price is a slightly different prior. So a large part of this page is about how to see the difference: triangles that are too large, a mesh that ends too early, and a sea that is narrower than its own range. And at the end we ask whether the coast was worth the work. In this sea it was not.

+++

(gp-spde-problem)=
## The problem

In [chapter 4](#gp-ch4) the precision was sparse because we **chose** it to be sparse. We wrote down a chain, a list of neighbouring seas, or a lattice, and the field lived on these nodes and nowhere else. For the lattice we borrowed a formula from the SPDE without asking where it comes from ([Eq. %s](#gp-precision-eq-matern) of the precision form).

Now we go the other way. We start with a kernel that we want, the Matérn, and with readings that lie anywhere. We look for the sparse precision that comes closest to it, and then we ask how close that is.

### Running example: Where does the sea stop being salty?

The Baltic is one of the largest areas of brackish water on Earth [@leppaeranta2009]. Salt water comes in from the Kattegat through a few narrow straits between Denmark and Sweden, and the rivers bring fresh water at the other end. So the salinity at the surface falls from above 20 in the Kattegat to about 7 around Gotland and to 3 or less in the far north, and there are no tides to speak of that would mix it. Animals and plants care a lot about this. Many species from the ocean and from the lakes meet here at the edge of what they can bear, so a shift of one or two units moves the place where they can live [@vuorinen2015].

Research ships of all the countries around it have lowered bottles and probes into this water for more than a hundred years. We take all casts from 2004 to 2019 in the World Ocean Database of NOAA, and for each cast the median salinity of the top five metres.

::::{figure}
:label: fig-gp-spde-data

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Two maps of the Baltic Sea. On the left the readings, dark blue and salty in the Kattegat, pale almost everywhere else. On the right the same water covered with triangles, with buttons for three sizes"
}
:::

On the left the real readings, averaged in cells of 8 km. On the right three real meshes of the same water. The triangles don't know where the readings are.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Casts, 2004 to 2019 | $N$ | 67,852 | — |
| Different places (to 100 m) |  | 20,766 | — |
| Lowest and highest salinity |  | 0.02 to 35.4 | — |
| Mean and standard deviation of the casts |  | 10.0 and 6.4 | — |
| Nodes and triangles, edges up to 20 km | $N_x$, $N_\triangle$ | 3,409 and 5,558 | — |
| Table $\mat{A}$ in double precision | $8 N^2$ | 37 | GB |

Salinity has no unit. It is close to grams of salt per kilogram of water.

**What do we map?** One map, for the mean state of these 16 years. The seasons, the weather and the slow changes are then part of the noise. This is a strong simplification, and [we come back to it](#gp-spde-breaks).

**Why not one of the tools we have?** The dense table doesn't fit into a computer with 16 GB. A lattice works, but half of the box is land, and the straits are only a few km wide. If the lattice is fine enough for the straits, it is far too fine for the open sea. We would like small cells where the coast needs them, and large ones where nothing happens.

:::{dropdown} Code: the casts

```python
import netCDF4
import numpy as np
import pyproj

WOD = "https://noaa-wod-pds.s3.amazonaws.com/{y}/wod_{kind}_{y}.nc"
# flat map in km around 59.5° N, 19.5° E
to_km = pyproj.Proj(proj="laea", lat_0=59.5, lon_0=19.5, units="km")


# user
# the median salinity of the top 5 m of each cast, one yearly file
# file → (casts, 3): longitude, latitude, salinity
def surface(path):
    ds = netCDF4.Dataset(path)
    lon, lat = ds["lon"][:].filled(np.nan), ds["lat"][:].filled(np.nan)
    # each cast is a piece of one long column: where does it start?
    size = ds["Salinity_row_size"][:].filled(0).astype(int)
    first = np.concatenate([[0], np.cumsum(size)])
    deep = ds["z_row_size"][:].filled(0).astype(int)
    first_z = np.concatenate([[0], np.cumsum(deep)])
    box = (lon > 9.6) & (lon < 30.5) & (lat > 53.3) & (lat < 66.2)
    rows = []
    for n in np.flatnonzero(box & (size > 0) & (size == deep)):
        top = min(size[n], 40)
        z = ds["z"][first_z[n] : first_z[n] + top].filled(np.nan)
        s = ds["Salinity"][first[n] : first[n] + top].filled(np.nan)
        flag = ds["Salinity_WODflag"][first[n] : first[n] + top].filled(9)
        good = (z <= 5.5) & (s >= 0) & (s < 40) & (flag == 0)
        if good.any():
            rows.append((lon[n], lat[n], np.median(s[good])))
    return np.array(rows).reshape(-1, 3)
```

We read the `ctd` and the `osd` file of every year, take out casts that appear twice, and keep `places` (km, on the mesh) and `readings` (salinity minus the mean of all casts).
:::

(gp-spde-idea)=
## The idea

**ELI5: the trampoline park.** Imagine a trampoline in the shape of the Baltic, with the islands cut out. Little hailstones fall on it everywhere, at random. Each one makes a dent, but the cloth is stiff, so it spreads the dent and you don't see single stones. What you see are smooth hills and valleys. The stiffer the cloth, the wider they are.

You want to simulate this, so you replace the cloth by triangles, with a knot at every corner. A knot only feels the knots that it is tied to. For a good simulation the triangles have to be smaller than the hills, but they can be much larger than a hailstone.

The hailstones are white noise, the cloth is the equation, and the hills are the Gaussian process. How wide the hills are is the range $r$. And the edge of the cloth is loose, which will cause us some trouble.

:::{prf:algorithm} A GP on triangles
:label: gp-spde-alg

**Input:** readings $\vect{y}$ at places in the water, their noise, a coastline, a range $r$ and a size $\sigma_f$.

1. Turn the range and the size into the two numbers of the equation, $\kappa$ and $\tau$ ([Step 1](#gp-spde-step-1)).
2. Cover the water with triangles, much shorter than $r$, and add extra water where the map ends in open sea ([Step 4](#gp-spde-step-4), [Step 5](#gp-spde-step-5)).
3. Compute the area and the slopes of each triangle, and build the sparse precision $\gmat{\Lambda}_x$ ([Step 2](#gp-spde-step-2)).
4. Add what the readings know, three nodes at a time ([Step 3](#gp-spde-step-3)).
5. Factor once, and read the map, the error bars and the score ([Step 7](#gp-spde-step-7)).

**Output:** the exact posterior of a slightly different prior.
:::

### What is new compared to its neighbours

| | The nodes are | Where a row of the precision comes from |
|:--|:--|:--|
| [4.3, space × time](#gp-spacetime) | a lattice | the equation, with finite differences |
| [7.1, one graph two ways](#gp-graph) | a lattice without the land | a list of links |
| [9.1, low rank](#gp-lowrank) | a few chosen places | it has none, it stores a thin table |
| **9.2, this page** | corners of triangles of any size | **the equation, triangle by triangle** |
| [9.3, few neighbours](#gp-vecchia) | the readings themselves | a small regression for each reading |

(gp-spde-model)=
## The model

Let $y_n$ be the salinity of cast $n = 1, \dots, N$ minus the mean of all casts, taken at a place $\vect{s}_n \in \mathbb{R}^2$ on a flat map, in km.

:::{prf:assumption} The kernel we mean is a Matérn
:label: gp-spde-a1
:enumerator: A1

$f \sim \mathcal{GP}(0, k)$, where $k$ is the Matérn kernel with smoothness $\nu = 1$, range $r$ and size $\sigma_f$:

$$
k(d) = \sigma_f^2 \, \kappa d \, K_1(\kappa d)
$$ (gp-spde-eq-matern)

$$
\kappa = \frac{\sqrt{8 \nu}}{r}
$$

where $d$ is the distance between two places in km and $K_1$ is a Bessel function.
:::

:::{aside}
**A1 breaks** where the salinity makes a jump, as at the sills in the Danish straits. A single range is too stiff there and too loose in the open sea.
:::

If you are used to a lengthscale $\ell$: for this kernel, $r = 2 \ell$. At the distance $r$ the correlation has dropped to 0.14. As first guesses we take $r = 300$ km and $\sigma_f = 6$.

:::{prf:assumption} Between the corners, the field is flat
:label: gp-spde-a2
:enumerator: A2

We only keep the field at the $N_x$ nodes, $\vect{x} \in \mathbb{R}^{N_x}$. Inside a triangle it is the flat plane through its three corners:

$$
\tilde{f}(\vect{s}) = \sum_{i=1}^{N_x} \psi_i(\vect{s}) \, x_i
$$ (gp-spde-eq-hat)

where the {term}`hat function <Hat function>` $\psi_i$ is 1 at node $i$, falls to 0 at the nodes around it, and is 0 everywhere else.
:::

:::{aside}
**A2 breaks** if the triangles are not much smaller than the range. This is the number that controls the error of this page, and [Step 4](#gp-spde-step-4) measures it.
:::

:::{prf:assumption} A reading is the field plus noise
:label: gp-spde-a3
:enumerator: A3

$$
y_n = \tilde{f}(\vect{s}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_n^2)
$$

$$
\sigma_n = \sigma_\varepsilon \, \rho_n
$$ (gp-spde-eq-noise)

independent of all others. Here $\rho_n$ is how much the casts in the region of $\vect{s}_n$ differ from each other, and $\sigma_\varepsilon$ is one factor for the whole sea, with $\sigma_\varepsilon = 1$ as a first guess.
:::

:::{aside}
**A3 breaks** if casts share their weather. Ten casts in the same week are not ten opinions on the mean of 16 years. [We test this too](#gp-spde-test).
:::

We measure $\rho_n$ before the fit. In cells of 8 km we take the scatter of the casts around their own mean, and pool it over the nearest cells until 100 differences have come together. It is 0.2 around Gotland, and above 3 in the Kattegat, where the front moves back and forth. A single noise for the whole sea can't be right for both.

$$
\mat{R} = \mathrm{diag}(\sigma_1^2, \dots, \sigma_N^2)
$$ (gp-spde-eq-r)

[A2](#gp-spde-a2) is the only place where we leave the kernel that we meant. A tilde marks everything that belongs to the simpler prior.

(gp-spde-step-1)=
### Step 1: A kernel that is the answer to an equation

Uses [A1](#gp-spde-a1).

Consider white noise $\mathcal{W}$, which has no memory at all, and an equation that smooths it [@whittle1954]:

$$
(\kappa^2 - \Delta)^{\alpha / 2} \, \tau f = \mathcal{W}
$$ (gp-spde-eq-spde)

Here $\Delta = \partial_x^2 + \partial_y^2$ is the Laplacian, the same operator that spreads heat or a tracer. What is the kernel of $f$? In Fourier space it is quick to see. A derivative becomes a multiplication, so $-\Delta$ becomes $\Vert \gvect{\omega} \Vert^2$, and the spectrum of white noise is a constant. So

$$
S(\gvect{\omega}) \propto \frac{1}{\tau^2 \left( \kappa^2 + \Vert \gvect{\omega} \Vert^2 \right)^{\alpha}}
$$ (gp-spde-eq-spectrum)

and this is the spectrum of a Matérn, with smoothness $\nu = \alpha - d_s / 2$ in $d_s$ dimensions. **The two sides say the same thing.** You can write down the kernel, or you can write down the equation.

::::{figure}
:label: fig-gp-spde-equation

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "equation",
  "alt": "Two squares. On the left white noise, on the right the field that the equation makes from it. With a longer range the hills on the right become wider"
}
:::

Solved in your browser with $\alpha = 2$, on a square of 640 km. Keep the noise and change the range: the hills grow, but they stay in similar places. The colours are scaled to the size of the field.
::::

We are on a map, so $d_s = 2$, and we take $\alpha = 2$. Then the root in [Eq. %s](#gp-spde-eq-spde) is gone, and $\nu = 1$. To get from the settings that we understand to the ones of the equation:

$$
\kappa = \frac{\sqrt{8}}{r}
$$ (gp-spde-eq-kappa)

$$
\tau = \frac{1}{\sqrt{4 \pi} \, \kappa \, \sigma_f}
$$

**Numbers check.** For $r = 300$ km and $\sigma_f = 6$ we get $\kappa = 0.0094$ per km and $\tau = 5.0$ km.

:::{admonition} Tip: which kernels have such an equation?
:class: tip dropdown

For a sparse precision, $\alpha$ has to be an integer. On a map this gives $\nu = 1$ ($\alpha = 2$) and $\nu = 2$ ($\alpha = 3$). On a line, $\alpha = 2$ gives $\nu = 3/2$, which is the chain with a height and a speed of [chapter 1](#gp-start-forms). The Matérn-3/2 on a map would need $\alpha = 5/2$. This can be approximated by a sum of a few sparse fields [@lindgren2022spde], but gaussx does not have it: `matern_spde_params` raises an error for it.
:::

(gp-spde-step-2)=
### Step 2: From the equation to triangles

Uses [A2](#gp-spde-a2) and [Eq. %s](#gp-spde-eq-spde).

A field made of flat triangles can't solve the equation at every point, since it has no second derivative. So we ask for less. We multiply both sides with a hat function $\psi_i$, integrate, and ask that this holds for every node $i$. This is the {term}`finite element <Finite element>` method. With $\alpha = 2$:

$$
\tau \int \psi_i \left( \kappa^2 - \Delta \right) \tilde{f} \, d\vect{s} = \int \psi_i \, \mathcal{W} \, d\vect{s}
$$

Now we integrate the Laplacian by parts. One derivative moves over to $\psi_i$, and a term along the edge of the mesh appears. We set this term to zero, which means that the field arrives at the edge with **no slope**. Remember this, because it comes back in [Step 5](#gp-spde-step-5). What is left are two matrices, both $N_x \times N_x$:

$$
C_{ij} = \int \psi_i \, \psi_j \, d\vect{s}
$$ (gp-spde-eq-mass)

$$
G_{ij} = \int \nabla \psi_i \cdot \nabla \psi_j \, d\vect{s}
$$ (gp-spde-eq-stiff)

An entry is only nonzero if the two hats overlap, so if $i$ and $j$ share a triangle. Therefore both are sparse. On the left side we get $\tau (\kappa^2 \mat{C} + \mat{G}) \vect{x}$, and on the right side a Gaussian vector. Its covariance is $\mathbb{E} \left[ \int \psi_i \mathcal{W} \int \psi_j \mathcal{W} \right] = C_{ij}$, because white noise only agrees with itself. So we will have:

$$
\tau \left( \kappa^2 \mat{C} + \mat{G} \right) \vect{x} \sim \mathcal{N}(\vect{0}, \mat{C})
$$

and we can read off the precision of $\vect{x}$ [@lindgren2011spde]:

$$
\gmat{\Lambda}_x = \tau^2 \left( \kappa^2 \mat{C} + \mat{G} \right) \mat{C}^{-1} \left( \kappa^2 \mat{C} + \mat{G} \right)
$$ (gp-spde-eq-precision)

$$
\gmat{\Lambda}_x = \tau^2 \left( \kappa^4 \mat{C} + 2 \kappa^2 \mat{G} + \mat{G} \mat{C}^{-1} \mat{G} \right)
$$

One problem is left: the inverse of $\mat{C}$ is dense. The usual way out is to put each row of $\mat{C}$ on its diagonal. This {term}`lumped <Lumping>` $\mat{C}$ has a simple meaning. Each triangle gives a third of its area to each of its corners, so $C_{ii}$ is the **area that node $i$ looks after**.

**What is inside a triangle?** Let $a_\triangle$ be its area in km², and $\vect{e}_i \in \mathbb{R}^2$ the edge opposite of corner $i$, all three walked in the same direction. Then the triangle adds

$$
C_{ii} \leftarrow C_{ii} + \frac{a_\triangle}{3}
$$

$$
G_{ij} \leftarrow G_{ij} + \frac{\vect{e}_i^\top \vect{e}_j}{4 a_\triangle}
$$ (gp-spde-eq-element)

This is all the geometry that there is. No distances between readings, and no Bessel functions.

**Units check.** $\mat{C}$ is in km² and $\mat{G}$ has no unit, so $\kappa^2 \mat{C} + \mat{G}$ has no unit ✓. The noise on the right has a standard deviation in km (the root of an area), and $\tau \vect{x}$ is in km too ✓.

::::{figure}
:label: fig-gp-spde-neighbours

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "The mesh east of Gotland around one node, twice. On the left every node has a dot, larger if it is closer. On the right only the nodes within two edges have a dot: the first ring mostly counts for, the second ring mostly against"
}
:::

One node in the open sea, and who has a say in it. The dots on the left are correlations, and on the right the weights when all other nodes are known.
::::

$\mat{G}$ ties a node to the ring around it, and $\mat{G} \mat{C}^{-1} \mat{G}$ ties it to a second ring. So a row has about 16 entries, no matter how long the range is. On our 20 km mesh these are 56,061 entries, and the covariance of the same nodes has 11.6 million.

And on a lattice? If we cut every square of side $h$ into two triangles, then $\mat{C} = h^2 \mat{I}$ and $\mat{G}$ becomes the five-point Laplacian. This is the formula of the precision form that we took on trust.

:::{dropdown} Code: the mesh

Any mesh generator will do. We use the Python wrapper of Triangle [@shewchuk1996], which only needs the coast as a polygon.

```python
import shapely
import triangle

EDGE = 20.0  # km, the longest edge we want


# user
# `water`: the sea as one shapely polygon in km, with the islands as holes
# → (N_x, 2) km, (N_t, 3) node numbers
def make_mesh(water, edge=EDGE):
    corners, sides = [], []
    for ring in [water.exterior, *water.interiors]:
        # no side of the coast is longer than an edge
        points = np.array(shapely.segmentize(ring, edge).coords)[:-1]
        k = len(corners) + np.arange(len(points))
        sides.extend(np.stack([k, np.roll(k, -1)], axis=1))
        corners.extend(points)
    plan = {"vertices": np.array(corners), "segments": np.array(sides)}
    islands = [shapely.Polygon(r) for r in water.interiors]
    if islands:
        plan["holes"] = [p.representative_point().coords[0] for p in islands]
    # no angle below 28°, no triangle larger than an even one
    mesh = triangle.triangulate(plan, f"pq28a{np.sqrt(3) / 4 * edge**2:.1f}")
    return mesh["vertices"], mesh["triangles"]


nodes, triangles = make_mesh(water)
```
:::

:::{dropdown} Code: the precision

```python
import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

# today (kernellib): C, the lumped areas, and G, the slopes
areas, slopes = kl.mesh_fem_matrices(jnp.asarray(nodes), jnp.asarray(triangles))


# user
# Λ_x = τ² (κ² C + G) C⁻¹ (κ² C + G)
# → (N_x, N_x) sparse
def precision(reach, size):
    # today (gaussx-linalg): κ = √8 / r,  τ = 1 / (√(4π) κ σ_f),  α = 2
    kappa, tau, alpha = gl.matern_spde_params(reach, size, nu=1.0, d=2)
    return gl.spde_precision(areas, slopes, kappa, tau, alpha)


# one exact sparse factor. Without it, gaussx picks an iterative solver here
exact = gl.SparseCholeskySolver()


# today (gaussx-infer)
# x ~ 𝒩(0, Λ_x⁻¹)
def field(reach, size):
    zero = jnp.zeros(len(nodes))
    return gi.GaussianMRF(zero, precision(reach, size), solver=exact)
```

In a model with `inla()` you don't write this yourself. The component `SPDE(mesh=(nodes, triangles))` of pyrox-lgm builds the same matrix. If one of your parameters is outside of the Gaussian part, see [MCMC with INLA](../notebooks/11_sites/00_lgm_mcmc_inla.ipynb).
:::

(gp-spde-step-3)=
### Step 3: A reading asks three corners

Uses [A2](#gp-spde-a2) and [A3](#gp-spde-a3).

A reading lies in one triangle, so only three hat functions are nonzero there, and their values add up to 1. These are the row $\vect{h}_n \in \mathbb{R}^{N_x}$ of a sparse matrix $\mat{H} \in \mathbb{R}^{N \times N_x}$, and $\tilde{f}(\vect{s}_n) = \vect{h}_n^\top \vect{x}$.

::::{figure}
:label: fig-gp-spde-triangle

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "triangle",
  "alt": "One triangle with a salinity at each corner and a reading inside. Three bars show how much the reading listens to each corner, and move with the reading"
}
:::

The weights are shares of area: the closer the reading is to a corner, the more this corner counts.
::::

Now everything is as in [4.3](#gp-spacetime-step-3), where we add what the readings know to what the prior knows:

$$
\gmat{\Lambda}_{x \mid y} = \gmat{\Lambda}_x + \mat{H}^\top \mat{R}^{-1} \mat{H}
$$ (gp-spde-eq-add)

$$
\gmat{\Lambda}_{x \mid y} \, \gvect{\mu}_{x \mid y} = \mat{H}^\top \mat{R}^{-1} \vect{y}
$$

The three corners of a triangle were neighbours already. So the readings change the numbers in the matrix, but they don't add a single entry. Our 67,852 casts fall into 2,520 of the 5,558 triangles, and a second cast in the same triangle costs nothing in the solve. If the database doubles, the matrix stays the same.

**Which kernel is this?** From [Eq. %s](#gp-spde-eq-hat), the covariance of the simpler field between two places is

$$
\tilde{k}(\vect{s}, \vect{s}') = \gvect{\psi}(\vect{s})^\top \gmat{\Lambda}_x^{-1} \gvect{\psi}(\vect{s}')
$$ (gp-spde-eq-kernel)

where $\gvect{\psi}(\vect{s}) \in \mathbb{R}^{N_x}$ has the three weights of the place $\vect{s}$. This is a proper kernel, so everything after this step is exact Bayes. It is just not the kernel that we wrote down.

:::{dropdown} Code: from the readings to a map

`rho` holds $\rho_n$, one number per cast.

```python
# today (kernellib)
# H: the three weights of each reading in its triangle
# → (N, N_x) sparse
H = kl.mesh_fem_projector(jnp.asarray(nodes), jnp.asarray(triangles), places)
# today (gaussx-infer)
# Λ_x∣y = Λ_x + Hᵀ R⁻¹ H,  R = diag((σ_ε ρ_n)²)
weight = 1.0 / (noise * rho) ** 2
posterior = field(reach, size).condition_on_observations(H, weight, readings)
# μ_x∣y and diag(Λ_x∣y⁻¹)
# → (N_x,), (N_x,)
mean, var = posterior.mean, posterior.marginal_variances()
```
:::

(gp-spde-step-4)=
### Step 4: How small do the triangles have to be?

Tests [A2](#gp-spde-a2).

Nothing in the fit will tell us that the triangles are too large. There is no residual as in [8.1](#gp-cg-step-3) and no bound as in [chapter 10](#gp-ch10). So we compare $\tilde{k}$ with $k$ ourselves, on a patch that is small enough for the true kernel. We take 493 readings of the year 2014 in the south of the Baltic proper, ignore the land, and measure three things:

- the kernel itself, against the distance;
- the {term}`Kullback–Leibler divergence <Kullback–Leibler divergence>` between the two models of the readings;
- the two maps, and their error bars.

With $\mat{A} = \mat{K}_{XX} + \mat{R}$ for the true kernel and $\tilde{\mat{A}} = \mat{H} \gmat{\Lambda}_x^{-1} \mat{H}^\top + \mat{R}$ for the mesh, the divergence is

$$
\begin{aligned}
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \Big( & \mathrm{tr}(\tilde{\mat{A}}^{-1} \mat{A}) - N \\
& + \log \vert \tilde{\mat{A}} \vert - \log \vert \mat{A} \vert \Big)
\end{aligned}
$$ (gp-spde-eq-kl)

::::{figure}
:label: fig-gp-spde-size

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "size",
  "alt": "On the left the true Matérn and the kernel of the mesh against distance. With large triangles the mesh kernel is too low at short distances. On the right the loss in nats against the edge of a triangle, which falls from 300 nats at 130 km to below one nat at 13 km"
}
:::

Computed for a calm patch: range 300 km, size 2, and the same noise 0.4 for every reading. The edge is the median edge of the mesh, and each point is the mean of up to six meshes that are shifted a little.
::::

| Edge, km | Range / edge | KL, nats | Map off by | Error bar off by |
|--:|--:|--:|--:|--:|
| 128 | 2.3 | 298 | 0.18 | 0.32 |
| 62 | 5 | 80 | 0.14 | 0.16 |
| 33 | 9 | 15 | 0.07 | 0.07 |
| 25 | 12 | 7 | 0.05 | 0.04 |
| 17 | 18 | 1.5 | 0.03 | 0.02 |
| 13 | 24 | 0.5 | 0.02 | 0.02 |

The error bars of the exact map are 0.43 on average, so this is what the last two columns have to be small against.

- **Far away the kernel is right,** even for large triangles. What is wrong is the short range. Inside a triangle the field is a weighted mean of three corners, and a mean varies less than what goes into it.
- **A good rule is ten edges per range.** Then the map is off by less than a fifth of its error bar. For a score that you want to compare to a few nats, take twenty.
- **Halving the edge costs four times the nodes.** So don't take small triangles out of caution. Start with a coarse mesh, halve the edge once, and see if your answer moves.

In the open part of our 20 km mesh the edges are 16 km long, so we have 19 edges per range. The coast asks for more than the kernel does: in the straits the edges go down to 4 km, because there is no room for larger ones.

:::{admonition} Tip: the range moves during a fit
:class: tip dropdown

The mesh is built once, but the optimizer tries many ranges. If it wants a range of 50 km on a 16 km mesh, then you are at three edges per range, and the score is not to be trusted any more. After a fit, always compare the fitted range with the edge, and fit once more on a finer mesh. For us [this made a difference](#gp-spde-solved). A prior that keeps the range away from very small values also helps (`PCMatern` in pyrox-lgm).
:::

:::{dropdown} Code: how many nats do we lose?

```python
# user
# KL(p ‖ p̃) = ½ (tr(Ã⁻¹ A) − N + log|Ã| − log|A|), on a small patch
# `K` is the true Matérn table, `H_patch` the readings on the test mesh
# → ()
def nats_lost(K, precision, H_patch, noise):
    n = len(K)
    look = H_patch.as_matrix()
    # K̃ = H Λ_x⁻¹ Hᵀ
    simple = look @ np.linalg.solve(precision.as_matrix(), look.T)
    A = K + noise**2 * np.eye(n)
    A_simple = simple + noise**2 * np.eye(n)
    volume = np.linalg.slogdet(A_simple)[1] - np.linalg.slogdet(A)[1]
    return 0.5 * (np.trace(np.linalg.solve(A_simple, A)) - n + volume)
```
:::

(gp-spde-step-5)=
### Step 5: The mesh has to end somewhere

Comes from the edge term in [Step 2](#gp-spde-step-2).

We asked the field to arrive at the edge without a slope. This is a mirror. A field with no slope at a wall looks as if the same field continued behind the wall, reflected. So a node at the edge gets its own noise and the noise of its mirror image, and has **twice the variance** that we asked for. In a corner there are two mirrors, and it is four times.

::::{figure}
:label: fig-gp-spde-edge

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "edge",
  "alt": "The standard deviation of the prior against the distance from the end of the mesh. It starts at 1.4 at a side and at 2 in a corner and falls to 1 after about one range"
}
:::

Computed on a square of 900 km. Move your map away from the end of the mesh.
::::

The cure is simple: let the mesh continue for a while, and throw this part away at the end. After half a range the standard deviation is still 8 % too large, and after a whole range it is right. In the extra water the triangles may be large, so it costs very little.

Is this bad for our map? In the patch of [Step 4](#gp-spde-step-4) without any extra water, the KL hardly changes (8 instead of 7 nats), but the error bars are off by 0.13 instead of 0.04. Where there are readings, they overrule the prior. The edge shows up where there are none, so exactly where you need the prior.

In the Baltic there is only one open end, in the north of the Kattegat. There we let the mesh continue for 300 km, through the Skagerrak into the North Sea. This is one range, and it costs a few hundred nodes.

(gp-spde-step-6)=
### Step 6: A coast is an edge too

Uses [Step 5](#gp-spde-step-5).

All other edges of our mesh are coasts. Here the mirror is not an accident of the computation, because the salt really doesn't go through the wall. We get something for free that a kernel of the straight distance can't do.

::::{figure}
:label: fig-gp-spde-shore

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "shore",
  "alt": "Two maps of the correlation with one place in the Kattegat. With the straight distance it reaches over the south of Sweden into the Baltic proper. On the mesh it follows the water and is almost gone behind the straits"
}
:::

Pick a place and see who it listens to. Kattegat and Kalmar are 307 km apart over land, but the water has to go all the way around the south of Sweden, and through a strait.
::::

So here we leave [A1](#gp-spde-a1) on purpose. In the open sea we want to be close to the Matérn, and across land we don't.

But the mirror also comes with its variance, and now we can't move away from it. The Gulf of Finland is less than half as wide as our range, so it has a mirror on both sides, and the mirrors see each other. The prior becomes loose exactly in the narrow places.

::::{figure}
:label: fig-gp-spde-even

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "even",
  "alt": "Two maps of the standard deviation of the prior. Straight from the equation it is close to one in the open sea and grows to more than three at the end of the Gulf of Finland. Evened out it is the same everywhere"
}
:::

The standard deviation of the prior, in units of $\sigma_f$, for a range of 300 km.
::::

We can repair this and keep the zeros. Let $\tilde{\sigma}_i$ be the standard deviation of node $i$, the root of $[\gmat{\Lambda}_x^{-1}]_{ii}$. If we multiply each node with $\sigma_f / \tilde{\sigma}_i$, then every node has the size $\sigma_f$, and all correlations stay the same. For the precision this means

$$
\gmat{\Lambda}_x \leftarrow \mat{D} \, \gmat{\Lambda}_x \, \mat{D}
$$ (gp-spde-eq-even)

$$
\mat{D} = \mathrm{diag} \left( \tilde{\sigma}_1 / \sigma_f, \dots, \tilde{\sigma}_{N_x} / \sigma_f \right)
$$

A diagonal matrix doesn't move any entry, so $\gmat{\Lambda}_x$ is as sparse as before. We need the diagonal of an inverse, but this comes out of the sparse factor without the rest of the inverse. The idea to scale a sparse prior by its own variances is from @sorbye2014, who do it with one number for the whole field.

**Is this better?** We expected so, because on [the graph of 7.1](#gp-graph) the same effect was our explanation for why the graph lost against two maps cut by hand. But here it is not. The evened prior has a lower score, by 41 nats, and its fitted range runs away to 5,000 km, which is the longest that we allowed. At such a range the prior says that the whole sea has one unknown level, plus details, and then there is nothing left to even out. In [the test with hidden casts](#gp-spde-test) the two can't be told apart. So the rest of this page uses the prior straight from the equation. Another cure, which we did not try, is a mesh that also covers the land, with a very short range there [@bakka2019].

:::{dropdown} Code: the evened prior

```python
# user
# Λ_x ← D Λ_x D,  D = diag(sd_i / σ_f): every node varies by σ_f
# → (N_x, N_x) sparse
def even_precision(reach, size):
    raw = precision(reach, size)
    # today (gaussx-linalg): diag(Λ_x⁻¹), from the sparse factor
    variance = gl.diag_inv(raw, method="cholesky", solver=exact)
    scale = jnp.sqrt(variance) / size
    i, j = raw.pattern.rows, raw.pattern.cols
    return gl.SparseOperator(raw.values * scale[i] * scale[j], raw.pattern)
```
:::

(gp-spde-step-7)=
### Step 7: The score

Uses [Eq. %s](#gp-spde-eq-add).

To fit $r$, $\sigma_f$ and the factor $\sigma_\varepsilon$ we need the score, and we never want to see an $N \times N$ matrix. The two factors that we have are enough:

$$
\log p(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \vect{y}^\top \mat{R}^{-1} \left( \vect{y} - \mat{H} \gvect{\mu}_{x \mid y} \right) - \frac{1}{2} \log \frac{\vert \gmat{\Lambda}_{x \mid y} \vert}{\vert \gmat{\Lambda}_x \vert} - \frac{1}{2} \log \vert 2 \pi \mat{R} \vert
$$ (gp-spde-eq-score)

The first term is the misfit that is left. The second one is how much the readings have narrowed down the field, and it pulls against settings that can explain everything. This is the exact score of $\tilde{p}$. The same input always gives the same number, so an optimizer and a sampler can use it like any other score.

:::{dropdown} Code: the score and its slopes

```python
# user
# log p(y; θ), from two sparse factors
# → ()
def score(reach, size, noise):
    before = field(reach, size)
    # Λ_x∣y = Λ_x + Hᵀ R⁻¹ H
    weight = 1.0 / (noise * rho) ** 2
    after = before.condition_on_observations(H, weight, readings)
    # yᵀ R⁻¹ (y − H μ_x∣y)
    fit = (weight * readings) @ (readings - H.mv(after.mean))
    # log|Λ_x∣y| − log|Λ_x|
    volume = exact.logdet(after.precision) - exact.logdet(before.precision)
    # log|2π R|
    spread = jnp.sum(jnp.log(2 * jnp.pi / weight))
    return -0.5 * (fit + volume + spread)


value, steps = jax.value_and_grad(score, argnums=(0, 1, 2))(reach, size, noise)
```

We compared this code with an independent SciPy version on all 67,852 readings and the 20 km mesh, with the first guesses as settings. The map, the error bars and the score agree to ten digits, and the slope for $r$ agrees with a finite difference.
:::

:::{admonition} Tip: say which factor you want
:class: tip dropdown

Without `solver=exact`, gaussx solves a sparse system of this size with conjugate gradients, and here they stop with an error: the maximum number of steps is reached. $\gmat{\Lambda}_x$ has a Laplacian squared inside, and this makes it hard for an iterative solver. In two dimensions the sparse factor is so cheap that there is no reason to avoid it.
:::

(gp-spde-solved)=
### Running example: The salt of 16 years

::::{figure}
:label: fig-gp-spde-result

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "Two maps of the Baltic Sea. On the left the surface salinity, dark and salty in the Kattegat and pale towards the north and the east. On the right its error bar, small where many casts are and large in the Skagerrak"
}
:::

The surface salinity of the Baltic Sea and its error bar, mean state of 2004 to 2019, on the mesh with 12 km edges. Move the ring to read both.
::::

We fit the settings on all casts, and we do it on four meshes of the same water:

| Longest edge, km | Range $r$, km | Edges per range | Size $\sigma_f$ | Factor $\sigma_\varepsilon$ |
|--:|--:|--:|--:|--:|
| 40 | 157 | 6 | 3.3 | 1.01 |
| 20 | 230 | 14 | 3.2 | 1.01 |
| 12 | 284 | 29 | 3.3 | 1.01 |
| 6 | 297 | 60 | 3.2 | 1.00 |

**The fitted range follows the triangles.** On the 40 km mesh it is only half of what the finest mesh finds. We think that this comes from the straits, where a large triangle can only make one flat step, and a shorter range has to make up for it. On the 20 km mesh we had 14 edges per range, so the rule of [Step 4](#gp-spde-step-4) was kept, and still the range was a quarter too short. The rule comes from a calm patch without a coast. What tells us that we can stop is that the settings don't move much any more, and here this happens between 12 and 6 km. The score itself is no help. The 40 km mesh has the highest one of the four, and [the test below](#gp-spde-test) shows that it predicts worst of the three that we tried there.

**What do the other numbers say?** The factor of the noise is 1.00, so the scatter that we measured before the fit is the noise that the fit wants. If we use one noise for the whole sea instead, it becomes 1.8, the range drops to 116 km, and the score is lower by 60,000 nats. For the score, no other choice on this page comes close. The size of 3.2 looks small for a sea that goes from 0 to 35, but between two coasts the prior is looser than what we ask for ([Step 6](#gp-spde-step-6)).

In bays where nobody has been, the map can go far below zero, down to −10 on the coast of southeast Finland, with an error bar of 3.5. The Gaussian does not know that there is no negative salt. The figure leaves such places white.

For the map we also average the casts of each cell and month, for a reason that comes now.

(gp-spde-test)=
### Running example: Hide whole regions

If we hide single casts, then the cast of the week before at the same station gives the answer away. So we hide all casts inside circles of 50 km, at 47 places all over the sea, a fifth of the circles at a time. We fit everything again without them, the noise of the regions too, and predict the mean of the casts in each hidden cell of 8 km. The error is the root mean square over the cells.

| Model | Kattegat and straits | Gulfs of Finland and Riga | Open sea |
|:--|--:|--:|--:|
| Mean of the nearest 20 casts | 2.63 | 0.65 | 0.53 |
| Straight distance, on a mesh that ignores the land | 2.45 | 0.65 | 0.49 |
| Mesh of the water, straight from the equation | 2.90 | 0.91 | 0.55 |
| Mesh of the water, evened out | 2.76 | 0.91 | 0.56 |
| Mesh of the water, one noise for all | 3.76 | 1.02 | 0.53 |
| Mesh of the water, 40 km edges | 3.29 | 1.00 | 0.57 |
| Mesh of the water, 12 km edges | 2.83 | 0.83 | 0.51 |
| The same, one mean per cell and month | 2.55 | 0.73 | 0.48 |
| Straight distance, one mean per cell and month | 2.25 | 0.57 | 0.45 |

Because casts of one region share their fate, we draw whole circles again, 10,000 times, to see which differences are real:

- **The coast did not pay off.** In the straits the straight distance is better than the mesh of the water, by 0.15 to 0.74 (95 % of the draws). In the gulfs and in the open sea we can't tell them apart.
- **Evening out changes nothing** that we can measure.
- **One mean per month is better than single casts,** everywhere. Casts of the same week share their weather, so ten of them count too much ([A3](#gp-spde-a3)). In the straits this gains 0.04 to 0.65.
- **The mean of the nearest 20 casts is hard to beat.** Only the straight distance with monthly means is clearly better, and only in the straits.

::::{figure}
:label: fig-gp-spde-hidden

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "A map with 47 circles, coloured by which model is closer. In most of the open sea it is a tie, and in the straits the straight distance wins more often. Beside it the typical error of three models in the chosen circle"
}
:::

Every circle was hidden once. Single casts, 20 km triangles.
::::

**Why does the coast not help?** The score does like it: on all casts, the mesh of the water is 313 nats better than the straight distance. But we have just seen that differences of this size say little here, because the score takes casts of the same week as independent. When we hide a fifth of the single cells instead of whole circles, the two predict equally well, to within 0.05. Our reading, which we have not proven: a coast only matters if the water on its two sides is different, and here the salinity falls slowly along both sides of the Danish islands. If a whole piece of a strait is hidden, then the mesh can only listen to its two ends, while the straight distance also listens to the strait next door. The one place with really different water across land, the Kattegat and the Baltic behind the south of Sweden, is wider than a circle.

**And the error bars?** Two of them hold 96 to 99 % of the hidden cells in the gulfs and in the open sea, so there they are a bit too wide. In the straits they hold only 81 to 85 %, so there they are too narrow. The front moves over weeks, and a noise that is new for every cast does not know this.

(gp-spde-cost)=
## What it costs

| | Memory | Work |
|:--|:--|:--|
| Exact GP | $N^2$ | $N^3 / 3$ |
| Build $\gmat{\Lambda}_x$ | about $16 N_x$ | about $N_x$ |
| Read $N$ places | $3 N$ | $N$, once |
| Factor, in two dimensions | about $N_x \log N_x$ | about $N_x^{3/2}$ |
| The map | the factor | one solve |
| All error bars, or evening out | the factor | about one more factor |
| The score | the factor | two factors, three when evened out |

::::{figure}
:label: fig-gp-spde-cost

:::{anywidget} figures/spde.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Memory against the number of readings, both on logarithmic scales. The table of the exact GP grows with the square and passes 16 gigabytes at about 45,000 readings. The factors of three meshes are flat lines between one and 20 megabytes"
}
:::

Counted for the meshes with edges of 20, 12 and 6 km. The factor needs 12 bytes per entry.
::::

| Longest edge, km | Nodes | Entries in $\gmat{\Lambda}_x$ | Entries in the factor | One score | Evening out |
|--:|--:|--:|--:|--:|--:|
| 40 | 2,092 | 31,284 | 30,647 | 12 ms | 179 ms |
| 20 | 3,409 | 56,061 | 83,330 | 22 ms | 584 ms |
| 12 | 7,615 | 134,081 | 272,639 | 67 ms | 4.0 s |
| 6 | 26,855 | 498,025 | 1,573,737 | 360 ms | 111 s |

Measured with SciPy on one core. Adding up all casts takes 26 ms on the 20 km mesh, and is needed once. The last column solves for every node, which is slower than it has to be.

The readings only appear in one row of the first table, and there they appear once. Even the finest mesh needs 19 MB. Our sea also helps: it is long and narrow, so a good order of the nodes fills in very little.

This changes in **three dimensions**. If we add the depth, or [the time](#gp-spacetime-step-5), then the factor needs about $N_x^{4/3}$ entries and $N_x^2$ work, and we are soon back at the solvers of [chapter 8](#gp-ch8).

(gp-spde-gave-up)=
## What we gave up, and what we know about it

- **What stays:** exact arithmetic. One factor gives the mean, the error bars and the score of the same prior.
- **What we gave up:** the kernel at distances below the size of a triangle, and the free choice of the kernel. This works for Matérn fields with an integer $\alpha$ and what we can build from them. It doesn't work for a periodic or a squared exponential kernel.
- **What we gained:** a field that knows the coast. This can be better than the kernel we started with, but here it was not. The mesh is also useful without a coast, because it is fast and exact.
- **Who tells us that we are wrong:** nobody. The number to watch is the edge of a triangle against the range, and the tests are a patch with the true kernel, and a second fit on a finer mesh.

(gp-spde-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-spde-a1), one range everywhere | there is a front, as in the Danish straits | a map that swings below zero next to the front | let $\kappa$ and $\tau$ change from place to place, one value per node [@lindgren2011spde] |
| [A1](#gp-spde-a1), a Gaussian field | the salinity comes close to zero | negative salinity in bays without casts | map the logarithm |
| [A2](#gp-spde-a2), small triangles | the fitted range is only a few edges | the fitted range moves when you refine | refine until it stops, or keep the range away from small values |
| [A2](#gp-spde-a2), the mesh ends far away | open water ends at the mesh | error bars that grow towards the end | up to one range of extra water |
| [A3](#gp-spde-a3), the noise is measured well | a region has few casts, or none twice at the same place | error bars that follow one odd cast | pool over more cells, or give the noise its own field |
| [A3](#gp-spde-a3), independent noise | many casts in the same week | error bars that are too small | one average per station and month, or time as a third dimension ([4.3](#gp-spacetime)) |

(gp-spde-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings, and no coast | the dense solve, [chapter 3](#gp-ch3) |
| A full box of open water | a lattice, [4.3](#gp-spacetime). No mesh to build |
| Many readings on a map with a coast, islands, or uneven detail | **this page**, and test it against the straight distance |
| The same, with yes or no, or counts | this mesh with `inla()` in pyrox-lgm |
| A very smooth, wide field | [9.1](#gp-lowrank), a few hundred inducing places are enough |
| Another kernel, or more than two dimensions | [9.3](#gp-vecchia), which needs no mesh |
| Links that are no surface, like rivers | [7.1](#gp-graph) |

(gp-spde-reference)=
## Words and symbols

:::{glossary}
Finite element
: One triangle of a mesh, with a simple function on it. The field is stitched together from them.

Hat function
: The function that is 1 at one node, 0 at all others, and flat in between.

Lumping
: Putting each row of the matrix $\mat{C}$ on its diagonal, so that its inverse is easy.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $N_x$, $N_\triangle$ | readings, nodes, triangles | — | — |
| $\vect{y}$ | salinity minus its mean | $\mathbb{R}^{N}$ | — |
| $\vect{s}_n$ | place of a reading | $\mathbb{R}^{2}$ | km |
| $\vect{x}$ | field at the nodes | $\mathbb{R}^{N_x}$ | — |
| $\psi_i$, $\gvect{\psi}(\vect{s})$ | hat function of node $i$, all of them at one place | $\mathbb{R}$, $\mathbb{R}^{N_x}$ | — |
| $\mat{H}$ | weights of the readings, three per row | $\mathbb{R}^{N \times N_x}$ | — |
| $\mat{C}$, $\mat{G}$ | area of the nodes (diagonal), and slopes | $\mathbb{R}^{N_x \times N_x}$ | km², — |
| $\kappa$, $\tau$, $\alpha$ | settings of the equation | $\mathbb{R}$ | 1/km, km, — |
| $r$, $\sigma_f$, $\sigma_\varepsilon$ | range, size, factor of the noise: the settings $\gvect{\theta}$ | $\mathbb{R}$ | km, —, — |
| $\rho_n$, $\sigma_n$ | scatter of the region of a reading, and its noise | $\mathbb{R}$ | — |
| $\mat{R}$ | noise of all readings, a diagonal | $\mathbb{R}^{N \times N}$ | — |
| $\gmat{\Lambda}_x$, $\gmat{\Lambda}_{x \mid y}$ | precision before and after the readings | $\mathbb{R}^{N_x \times N_x}$ | — |
| $\mat{D}$, $\tilde{\sigma}_i$ | scales that even out the prior | $\mathbb{R}^{N_x \times N_x}$, $\mathbb{R}$ | — |
| $k$, $\tilde{k}$ | the kernel we meant, and the one of the mesh | $\mathbb{R}$ | — |
| $\mat{A}$, $\tilde{\mat{A}}$ | covariance of the readings under the two | $\mathbb{R}^{N \times N}$ | — |

$\kappa$ is an inverse length here. In [chapter 8](#gp-ch8) the same letter is a condition number.
:::

The link between the equation and the kernel is from @whittle1954, and the step to triangles from @lindgren2011spde. What has happened since then is in @lindgren2022spde.
