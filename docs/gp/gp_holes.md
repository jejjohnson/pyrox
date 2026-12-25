---
title: "8.4 · A grid with holes: keep the full grid, and look through the clouds"
subtitle: "Gaussian processes · products instead of factors"
short_title: "8.4 A grid with holes"
description: "A spring bloom in the Bay of Biscay, seen by a satellite with two thirds of the cells under clouds: why the holes break the Kronecker solve and not the Kronecker product, how to solve through a mask, and at how many holes it stops paying."
label: "gp-holes"
date: "2026-12-25"
keywords: ["Gaussian processes", "latent Kronecker", "missing data", "conjugate gradients", "chlorophyll", "MODIS", "Bay of Biscay", "clouds", "gaussx"]
---

+++ {"part": "abstract"}

On a full grid, a separable model makes the exact solve cheap, and one missing reading is enough to break it. A few holes can be repaired one by one. But a satellite that looks at the ocean loses two thirds of its cells to clouds, and then there are more holes than readings. The way out is to keep the full grid in the model and to put the holes only in the data. The large matrix is then a full Kronecker product, seen through a mask. We can't invert it, but we can still multiply with it quickly, and conjugate gradients need nothing else. At the end the clouds are filled in for free, and we count at which share of holes this stops being a good idea.

+++

(gp-holes-problem)=
## The problem

In [3.3](#gp-grid) we had ten thermometers and 600 days without a gap. The readings filled a complete table, the covariance was a product of two small matrices, and two small eigendecompositions gave us the exact answer. Then a thermometer went silent for 75 days, and [we patched that](#gp-grid-step-6) with one extra solve per hole.

This was nice because 75 is a small number. The patch needs one solve for each hole, and then a dense matrix with one row per hole. So the question of this page is: what do we do if most of the table is missing?

### Running example: A spring bloom under the clouds

Every spring the Bay of Biscay turns green. The days get longer, the winter storms stop, and the phytoplankton grows faster than it is eaten. A satellite can see this from space, because the {term}`chlorophyll <Chlorophyll>` in these small plants changes the colour of the water [@hu2012].

NASA's MODIS instrument on the Aqua satellite passes over the bay about once a day. But it can't look through clouds, and in spring the bay has a lot of them. We take the 120 days from February to May 2021 and average the pixels over cells of 1/6° (13 by 19 km). Chlorophyll varies by factors and not by sums, so we work with its base-10 logarithm, as is usual [@campbell1995].

::::{figure}
:label: fig-gp-holes-data

:::{anywidget} figures/holes.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the Bay of Biscay with the chlorophyll of one day in cells of 13 by 19 km. A part of the bay is coloured from dark blue to yellow, and the rest is pale because it was under clouds. A second view shows how often each place was seen, about one day in three everywhere"
}
:::

The real readings. Move through the spring and watch the clouds. The second button counts how often we see each place.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Days, 1 February to 31 May 2021 | $N_t$ | 120 | — |
| Places at sea | $N_s$ | 1,353 | — |
| Cells of the full table | $G = N_t N_s$ | 162,360 | — |
| Readings | $N$ | 54,406 | — |
| Holes | $M = G - N$ | 107,954 | — |
| Share of holes | $\rho = M / G$ | 66.5 | % |
| Days without a single reading | | 5 | — |
| Longest time that a place stays hidden, typical and worst | | 11, 29 | days |

There are twice as many holes as readings. We want the chlorophyll of every place on every day, with an error bar, and also the settings of the model from the data.

:::{dropdown} Code: download the bloom

```python
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr

jax.config.update("jax_enable_x64", True)

MODIS = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chla1day_R2022SQ.nc"
BOX = "?chlor_a[(2021-02-01):(2021-05-31)][(48.0):(43.5)][(-10.0):(-1.0)]"
# in a terminal: curl -g -o biscay.nc "<MODIS><BOX>", 11 MB, no login
sea = xr.open_dataset("biscay.nc")["chlor_a"].sortby("latitude")
# log10 of the chlorophyll, and means over 4 × 4 pixels (1/6°) with at least 4 seen
blocks = np.log10(sea).coarsen(latitude=4, longitude=4, boundary="trim")
enough = blocks.count() >= 4
maps = blocks.mean().where(enough)

# the places: seen on at least 12 of the 120 days. Land never is
places = maps.stack(place=("latitude", "longitude"))
places = places[:, (places.notnull().sum("time") >= 12).values]
# a table with one row per day and one column per place, NaN under a cloud
# (T, S)
table = places.values.astype(float)
seen = np.isfinite(table)
print(table.shape, int(seen.sum()), "seen,", int((~seen).sum()), "holes")
# (120, 1353) 54406 seen, 107954 holes

# minus the mean of each place over the days that we saw it
Y = jnp.asarray(np.where(seen, table - np.nanmean(table, axis=0), 0.0))
seen = jnp.asarray(seen)
```
:::

(gp-holes-ways)=
### Three ways that we already know, and why they stop

| Way | What it needs here | |
|:--|:--|:--|
| Forget the grid, and [solve for all readings](../notebooks/exact_gp_regression.ipynb) | a matrix of 54,406 × 54,406 numbers | 23.7 GB |
| Keep the grid, and [patch each hole](#gp-grid-step-6) | 107,954 solves and a matrix of 107,954 × 107,954 numbers | 93 GB |
| Keep only the complete part of the table | a day without a hole | there is none |

The first one ignores that we have a grid. The second one uses the grid, and then pays for each hole. A good method would do the opposite: use the grid, and get **cheaper** with more holes, or at least not more expensive.

(gp-holes-idea)=
## The idea

**ELI5: the school photo.** A photographer wants to take a picture of a school with 30 classes of 25 children. Everybody has a place: the row is the class and the column is the number on the list. On the day itself half of the children are ill. The photographer could now make a new plan for those who came, with every child asking every other one where to stand. Or everybody goes to the place from the old plan, and the empty places stay empty. The old plan was simple, and it still works.

Our full grid is the old plan. The bloom exists on every day and at every place, also where we don't see it. So the **model** has no holes, and only the **readings** have. This is why the paper that we follow speaks of a *latent* Kronecker structure [@lin2025]: the product is there, but hidden behind the clouds.

:::{prf:algorithm} Solve through the mask
:label: gp-holes-alg

**Input:** a table with holes, a kernel for the days and one for the places, the size of the noise, and a tolerance $\delta$.

1. Build the two small matrices $\mat{K}_t$ and $\mat{K}_s$, for **all** days and **all** places ([Step 1](#gp-holes-step-1)).
2. To multiply, put the numbers into the full table with zeros in the holes, multiply from both sides, and pick up the cells that we saw ([Step 2](#gp-holes-step-2)).
3. Give this product to conjugate gradients, and get the weights $\vect{v}$ ([Step 3](#gp-holes-step-3)).
4. Multiply once more without picking up. This is the map, clouds included ([Step 4](#gp-holes-step-4)).
5. For the error bars, do the same with a few random blooms ([Step 5](#gp-holes-step-5)).

**Output:** the exact posterior, up to the tolerance $\delta$. No covariance matrix is larger than one side of the table.
:::

(gp-holes-model)=
## The model

Let $f(t, \vect{s})$ be the log₁₀ of the chlorophyll on day $t$ at place $\vect{s}$, minus the mean of this place over the days that we saw it.

:::{prf:assumption} Separable: days and places don't interact
:label: gp-holes-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k((t, \vect{s}), (t', \vect{s}')) = k_t(t, t') k_s(\vect{s}, \vect{s}')
$$ (gp-holes-eq-separable)

Let's assume the same as in [3.3](#gp-grid-a1): a product of one kernel for the days and one for the places. Here $k_t(t, t') = \exp(-|t - t'| / \tau)$ with memory $\tau$, and $k_s(\vect{s}, \vect{s}') = \sigma_f^2 \exp(-\lVert \vect{s} - \vect{s}' \rVert / \ell)$ with size $\sigma_f$ and reach $\ell$.
:::

:::{aside}
**A1 breaks** when the bloom travels, for example along the shelf or from south to north. A product can't say "the same thing, but a week later and further north".
:::

:::{prf:assumption} The holes are only in the data, and they tell us nothing
:label: gp-holes-a2
:enumerator: A2

The bloom exists in all $G = N_t N_s$ cells of the table. We see $N$ of them, and which ones doesn't depend on the chlorophyll that we would have seen.
:::

:::{aside}
**A2 breaks** a bit in every ocean. Clouds often come with wind and with less light, and both slow the bloom down. So the days that we see are not quite like the days that we miss.
:::

:::{prf:assumption} The same noise on every reading
:label: gp-holes-a3
:enumerator: A3

$$
\vect{y} = \mat{H} \vect{f} + \gvect{\varepsilon}
$$

$$
\gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \sigma_\varepsilon^2 \mat{I})
$$ (gp-holes-eq-reading)

where $\vect{f} \in \mathbb{R}^{G}$ is the full table, read row by row (all places of day 1, then all places of day 2, and so on), and $\vect{y} \in \mathbb{R}^{N}$ are the readings. The {term}`mask <Mask>` $\mat{H} \in \{0, 1\}^{N \times G}$ has one row per reading, with a single 1 at the cell where it was taken.
:::

:::{aside}
**A3 breaks** at the edge of a cloud, where a bit of haze is still in the pixel. This one is easy to repair, see [the tip in Step 2](#gp-holes-tip-noise).
:::

The four settings come from the data, with the score of [Step 6](#gp-holes-step-6). The best values are $\tau = 1.68$ days, $\ell = 233$ km, $\sigma_f = 0.292$ and $\sigma_\varepsilon = 0.0100$ (in log₁₀ units, so this noise is 2.3 % of the chlorophyll). All figures and code on this page use them.

(gp-holes-step-1)=
### Step 1: Put the holes in the data, not in the model

Uses [A1](#gp-holes-a1) and [A2](#gp-holes-a2).

What is the covariance of the readings? The usual way is to take all pairs of readings and to compute the kernel for each. The grid is then gone, since 54,406 readings are not a number of days times a number of places.

But we can also start from the full table. For all $G$ cells the covariance is the product from [3.3](#gp-grid-step-1), $\mat{K} = \mat{K}_t \otimes \mat{K}_s$, with $\mat{K}_t \in \mathbb{R}^{N_t \times N_t}$ and $\mat{K}_s \in \mathbb{R}^{N_s \times N_s}$. The readings are a linear function of this table, $\mat{H} \vect{f}$, and we know [what a linear function does](#gp-linear) to a covariance:

$$
\mat{K}_{XX} = \mat{H} (\mat{K}_t \otimes \mat{K}_s) \mat{H}^\top
$$ (gp-holes-eq-latent)

$$
\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}
$$

where $\mat{A} \in \mathbb{R}^{N \times N}$ is the covariance of the noisy readings, as everywhere in this chapter. Multiplying with $\mat{H}$ from the left keeps some rows, and with $\mat{H}^\top$ from the right keeps the same columns. So this is the same matrix as before, entry by entry. We have not approximated anything. We have only written it in a way that remembers where it comes from.

Now look at the order. In [3.3](#gp-grid-step-3) we inverted, and there the mask is fatal, because the inverse of a part is not a part of the inverse. But a part of a product **is** a product and then a part.

(gp-holes-step-2)=
### Step 2: Multiply through the mask

Uses [Eq. %s](#gp-holes-eq-latent).

We take any $\vect{p} \in \mathbb{R}^{N}$, one number for each reading, and read [Eq. %s](#gp-holes-eq-latent) from right to left. First $\mat{H}^\top \vect{p}$ puts each number into its cell of the full table, and leaves a zero in each hole. Then we have a complete table $\mat{V} = \op{mat}(\mat{H}^\top \vect{p}) \in \mathbb{R}^{N_t \times N_s}$, and for complete tables there is [Roth's lemma](#gp-grid-step-2). In the end $\mat{H}$ picks up the cells that we saw:

:::{important} The product through the mask
$$
\mat{K}_{XX} \vect{p} = \mat{H} \op{vec}\left( \mat{K}_t \op{mat}(\mat{H}^\top \vect{p}) \mat{K}_s^\top \right)
$$ (gp-holes-eq-product)

Fill in zeros, multiply from two sides, pick up.
:::

::::{figure}
:label: fig-gp-holes-product

:::{anywidget} figures/holes.mjs
:css: figures/start.css

{
  "figure": "product",
  "alt": "A table of 12 days by 10 places in five steps. First only the cells that were seen are coloured. Then zeros fill the holes. After mixing the days most holes have a colour, after mixing the places all of them have, and in the last step the holes are empty again"
}
:::

One product on 12 days and 10 places of our bay. Go through the five steps. Between step 2 and step 4 there are no holes at all.
::::

Isn't it wrong to put zeros into the holes? It would be, if we did it with the **readings**: we would tell the model that the chlorophyll under each cloud was exactly the mean. But $\vect{p}$ is not a reading. It is a weight, and it says how much each cell contributes to the sum. A cell that contributes nothing has weight zero.

And what does it cost? The two sides need $G N_t$ and $G N_s$ multiplications. For our bay this is 239 million, compared with $N^2 = 2{,}960$ million for all pairs of readings, so 12 times less. More important is the memory. We store two small matrices with 1.8 million numbers together (15 MB), and not 23.7 GB.

(gp-holes-tip-noise)=
:::{admonition} Tip: every reading can have its own noise
:class: tip dropdown

In [3.3](#gp-grid-step-3) the noise had to be the same for all readings, or at least for each depth, because the eigendecomposition depends on it. Here we only multiply. So replace $\sigma_\varepsilon^2 \mat{I}$ by any diagonal matrix, and the product stays as cheap as before. This is useful for a cell at the edge of a cloud, where only 4 of 16 pixels were seen.
:::

:::{dropdown} Code: the two small matrices

```python
import kernellib as kl

# Shapes: T = 120 days; S = 1,353 places; G = T S = 162,360 cells; N = 54,406 readings

# the best values: memory in days, reach in km, size and noise in log10 units
theta = {"memory": 1.68, "reach": 233.0, "size": 0.292, "noise": 0.0100}
days = jnp.arange(120.0)[:, None]
lat = jnp.asarray(places["latitude"].values)
lon = jnp.asarray(places["longitude"].values)
# km north and east of the middle of the bay
# (S, 2)
km = jnp.stack(
    [111.2 * (lat - 45.75), 111.3 * jnp.cos(jnp.deg2rad(45.75)) * (lon + 5.5)], axis=1
)


# user
# k_t = exp(−|t − t'| / τ) and k_s = σ_f² exp(−‖s − s'‖ / ℓ)
def kernels(theta):
    # today (kernellib): ν = 1/2 is the exponential
    in_time = kl.Matern(nu=0.5, lengthscale=theta["memory"])
    in_space = kl.Matern(
        nu=0.5, lengthscale=theta["reach"], variance=theta["size"] ** 2
    )
    return in_time, in_space


in_time, in_space = kernels(theta)
# → (T, T)
K_t = in_time(days, days)
# → (S, S)
K_s = in_space(km, km)
```
:::

:::{dropdown} Code: the product, by hand and in the library

```python
import gaussx_linalg as gl
import lineax as lx

psd = frozenset({lx.symmetric_tag, lx.positive_semidefinite_tag})
# the readings as one long vector, day by day, without the holes
# (N,)
y = Y[seen]


# user
# K_XX p = H vec(K_t mat(Hᵀ p) K_sᵀ): fill in zeros, two sides, pick up
# (N,) → (N,)
def product(p):
    sheet = jnp.zeros(seen.shape).at[seen].set(p)
    return (K_t @ sheet @ K_s.T)[seen]


# the same in the library
# today (gaussx-linalg)
# K = K_t ⊗ K_s: stores 120² + 1,353² numbers
K = gl.Kronecker(lx.MatrixLinearOperator(K_t, psd), lx.MatrixLinearOperator(K_s, psd))
mask = seen.ravel()
# today (gaussx-linalg)
# K_XX = H K Hᵀ, never written out
# (N, N) PSD operator
K_XX = gl.MaskedOperator(K, mask, mask, tags=psd)
print(jnp.allclose(K_XX.mv(y), product(y)))
```
:::

(gp-holes-step-3)=
### Step 3: Solve with products only

Uses [Eq. %s](#gp-holes-eq-product).

Now we are where [8.1](#gp-cg) begins. We want the weights $\vect{v} = \mat{A}^{-1} \vect{y}$, and we have a fast product with $\mat{A}$. Conjugate gradients take a guess $\vect{v}_j$, look at what is left, and correct it ([8.1](#gp-cg-step-2)):

$$
\vect{r}_j = \vect{y} - \mat{K}_{XX} \vect{v}_j - \sigma_\varepsilon^2 \vect{v}_j
$$ (gp-holes-eq-residual)

We stop when $\lVert \vect{r}_j \rVert \leq \delta \lVert \vect{y} \rVert$. Nothing in the solver knows that there is a grid or a cloud.

It also helps to prepare. The preconditioner $\mat{P} = \mat{L}_R \mat{L}_R^\top + \sigma_\varepsilon^2 \mat{I}$ from [8.1](#gp-cg-step-4) needs $R$ columns of $\mat{K}_{XX}$, and a column of a product is a column of $\mat{K}_t$ times a column of $\mat{K}_s$. So we never build the large matrix for this either. We only store $\mat{L}_R \in \mathbb{R}^{N \times R}$, which for $R = 300$ is 131 MB.

::::{figure}
:label: fig-gp-holes-steps

:::{anywidget} figures/holes.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "The chlorophyll along one line through the bay over 120 days, after a chosen number of solver steps, and below it the residual against the number of steps for plain and for prepared steps. The prepared steps stand still for about 70 steps, then fall much faster than the plain ones and overtake them at about 100 steps"
}
:::

One line through the bay at 45.6° N, with all 120 days, solved in your browser (2,129 readings, 4,351 holes). Drag the steps, and then compare with the plain ones. The prepared steps look like the worse choice at first, and win only because we ask for more than two digits.
::::

:::{admonition} Tip: is the full grid a good preparation?
:class: tip dropdown

We have an exact and fast solve for the full grid, from [3.3](#gp-grid-step-3). So why not prepare with it: fill in zeros, solve on the full grid with $\mat{A}_G = \mat{K} + \sigma_\varepsilon^2 \mat{I}$, and pick up? From the patch we know how far this is from the truth, with $m$ for the holes and $o$ for the readings:

$$
\mat{H} \mat{A}_G^{-1} \mat{H}^\top - \mat{A}^{-1} = [\mat{A}_G^{-1}]_{om} [\mat{A}_G^{-1}]_{mm}^{-1} [\mat{A}_G^{-1}]_{mo}
$$

The right side has a rank of at most $M$. So all but $M$ eigenvalues of the prepared system are exactly 1, and conjugate gradients are done after at most $M + 1$ steps. With a few holes this is excellent, and in fact it is the patch in disguise.

With many holes it is not. On the line above it needs 57 steps to a residual of $10^{-4}$, the plain solver 237, and 100 columns 174. But each of the 57 steps has two more products in it, for the two rotations, so it is as much work as three plain steps. In the end this is about the same as the 100 columns.
:::

:::{dropdown} Code: the weights

`KroneckerGPPrior` takes the two kernels, the two axes and the mask, and does Step 1 and Step 2 by itself. `atol` is there because gaussx compares each entry of the residual with its own reading. Without it, the readings close to zero would ask for far too many steps.

```python
import pyrox_gp as px

# today (gaussx-linalg)
# conjugate gradients, prepared with P = L_R L_Rᵀ + σ_ε² I from R = 300 columns;
# shift=None reads σ_ε² from the system
solver = gl.BBMMSolver(
    rtol=1e-4,
    atol=1e-4,
    num_probes=10,
    preconditioner=gl.PartialCholeskyPreconditioner(rank=300, shift=None),
)


# user
def prior(theta):
    # today (pyrox-gp)
    # f ~ 𝒩(0, K_t ⊗ K_s), seen through the mask
    return px.KroneckerGPPrior(
        kernels=kernels(theta), axes=[days, km], mask=seen, solver=solver, jitter=0.0
    )


# today (pyrox-gp)
# v ≈ A⁻¹ y, once
posterior = prior(theta).condition(y, theta["noise"] ** 2)
# → (N,)
v = posterior.cache.alpha
A = posterior.operator
print("left:", jnp.linalg.norm(y - A.mv(v)) / jnp.linalg.norm(y))
```
:::

(gp-holes-step-4)=
### Step 4: The map under the clouds is free

Uses [Eq. %s](#gp-holes-eq-product).

What is the chlorophyll in a cell that we didn't see? The mean at new places is $\mat{K}_{*X} \vect{v}$, and here the new places are simply all cells of the table. Their covariance with the readings is $\mat{K} \mat{H}^\top$, so

$$
\op{mat}(\gvect{\mu}) = \mat{K}_t \op{mat}(\mat{H}^\top \vect{v}) \mat{K}_s^\top
$$ (gp-holes-eq-map)

This is the same product as in every step of the solver, only that we don't pick up at the end. All 162,360 cells cost one more product, and the holes come with it.

The same works for days and places that are not in the table. Replace $\mat{K}_t$ by the covariance $\mat{K}_{*t} \in \mathbb{R}^{N_{t*} \times N_t}$ between the new days and the old ones, and the same for the places.

:::{dropdown} Code: the best guess for every cell

```python
# today (pyrox-gp)
# mat(μ) = K_t mat(Hᵀ v) K_sᵀ, in log10 units
# → (T, S)
best = posterior.mean_on_grid()
# the same by hand
by_hand = K_t @ jnp.zeros(seen.shape).at[seen].set(v) @ K_s.T
print(jnp.allclose(best, by_hand))
```
:::

(gp-holes-step-5)=
### Step 5: The error bars, from possible springs

Uses [Eq. %s](#gp-holes-eq-map).

The variance is harder. On a full grid it [came almost for free](#gp-grid-step-4) from the eigenvectors, and we don't have these any more. One solve for each cell would give it, but this is 162,360 solves.

Instead, we draw whole springs that agree with the readings, and look at how much they differ. [Matheron's rule](#gp-matheron) needs a draw from the prior and one solve. And the prior has no holes! So its draw is cheap: with the small Cholesky factors $\mat{K}_t = \mat{L}_t \mat{L}_t^\top$ and $\mat{K}_s = \mat{L}_s \mat{L}_s^\top$, and a table $\mat{Z} \in \mathbb{R}^{N_t \times N_s}$ of independent standard normal numbers, it is

$$
\op{mat}(\vect{f}_0) = \mat{L}_t \mat{Z} \mat{L}_s^\top
$$ (gp-holes-eq-draw)

Then we look at it through the same clouds, with new noise $\gvect{\varepsilon}_0$, and correct for the miss:

$$
\vect{f} = \vect{f}_0 + \mat{K} \mat{H}^\top \mat{A}^{-1} (\vect{y} - \mat{H} \vect{f}_0 - \gvect{\varepsilon}_0)
$$ (gp-holes-eq-matheron)

::::{figure}
:label: fig-gp-holes-draws

:::{anywidget} figures/holes.mjs
:css: figures/start.css

{
  "figure": "draws",
  "alt": "Chlorophyll along one line through the bay over 120 days: what the satellite saw with many pale holes, the best guess without holes, and a possible spring that is rougher. Below, the series at one place with readings as dots, the best guess as a line and possible springs as thin lines that spread where no dots are"
}
:::

The same line through the bay. Start with what the satellite saw, then look at the best guess, and then draw a few possible springs. Move the pink line to another place.
::::

With $S$ draws, the error bar itself is uncertain by about $1 / \sqrt{2 S}$. So 64 draws give it to 9 %, which is enough for a map. The draws also answer questions that an error bar can't, for example on which day the bloom had its peak. The next step with this is in [8.2](#gp-pathwise), and variances without draws are in [8.3](#gp-caches).

:::{dropdown} Code: 64 possible springs

```python
import jax.random as jr

# today (pyrox-gp)
# f = f₀ + K Hᵀ A⁻¹ (y − H f₀ − ε₀), 16 at a time to save memory
# → (64, T, S)
blooms = jnp.concatenate(
    [posterior.sample_on_grid(key, 16) for key in jr.split(jr.key(0), 4)]
)
error_bar = blooms.std(axis=0)
```
:::

(gp-holes-step-6)=
### Step 6: The score and its slopes

Uses [Eq. %s](#gp-holes-eq-product).

To fit the four settings $\gvect{\theta} = (\tau, \ell, \sigma_f, \sigma_\varepsilon)$ we need the score:

$$
\log p(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \left( \vect{y}^\top \vect{v} + \log |\mat{A}| + N \log 2 \pi \right)
$$ (gp-holes-eq-score)

The first term is done. For the determinant, the full grid doesn't help: the eigenvalues of a part of a matrix are not a part of its eigenvalues. So we estimate it with random probes, as in [8.1](#gp-cg-step-5), and each probe again needs only products with $\mat{A}$.

The [slopes](#gp-cg-step-6) are products as well. If we change the memory $\tau$, then only one of the two small matrices moves:

$$
\partial_\tau \mat{A} = \mat{H} (\partial_\tau \mat{K}_t \otimes \mat{K}_s) \mat{H}^\top
$$ (gp-holes-eq-slope)

This is [Eq. %s](#gp-holes-eq-product) with another matrix on the left side. We can leave this to autodiff, but only for the products with $\mat{A}$. If it also goes through the preconditioner, then it stores the factor once per column, and for us this is 39 GB.

:::{admonition} Tip: draws from the prior are the best probes for the slopes
:class: tip

A slope needs $\op{tr}(\mat{A}^{-1} \partial \mat{A})$, and for this we may choose any random vector. If we take $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{A})$ and solve $\vect{u} = \mat{A}^{-1} \vect{z}$, then $\vect{u}$ has the covariance $\mat{A}^{-1}$, and so

$$
\op{tr}(\mat{A}^{-1} \partial \mat{A}) = \mathbb{E}\left[\vect{u}^\top (\partial \mat{A}) \vect{u}\right]
$$

For scattered readings nobody does this, because such a $\vect{z}$ needs a factor of $\mat{A}$. But on a grid it is only [a draw from the prior](#gp-holes-eq-draw), seen through the clouds, plus noise. On the line above, eight of these probes give the slopes for $\tau$ and $\ell$ with a six times smaller error than eight probes from the preconditioner. For the whole bay this was the difference between a search that wandered around and one that was done after a few Newton steps, with the average information of @gilmour1995 as the curvature.
:::

:::{dropdown} Code: the score and its four slopes

```python
noise_var = theta["noise"] ** 2
# today (pyrox-gp)
# log p(y; θ), by conjugate gradients and 10 random probes: known to about 200 nats
# → ()
value = prior(theta).log_marginal(y, noise_var)

# eight draws from the prior, seen through the clouds, plus noise: z ~ 𝒩(0, A)
key_table, key_noise = jr.split(jr.key(1))
white = jr.normal(key_table, (8, *seen.shape))
tables = jnp.linalg.cholesky(K_t) @ white @ jnp.linalg.cholesky(K_s).T
# → (8, N)
z = tables[:, seen] + theta["noise"] * jr.normal(key_noise, (8, len(y)))
# today (gaussx-linalg)
# u = A⁻¹ z
# → (8, N)
u = jax.vmap(lambda one: solver.solve(A, one))(z)
# zᵀ u is N on average, so scale each u to make it N: less noise in the slopes
u = u * jnp.sqrt(len(y) / jnp.sum(z * u, axis=1, keepdims=True))


# user
# wᵀ A(θ) w, for weights that stay fixed
# → ()
def energy(theta, weights):
    in_time, in_space = kernels(theta)
    sheet = jnp.zeros(seen.shape).at[seen].set(weights)
    through = in_time(days, days) @ sheet @ in_space(km, km).T
    return jnp.vdot(sheet, through) + theta["noise"] ** 2 * jnp.vdot(weights, weights)


# user
# ½ vᵀ A(θ) v − ½ mean(uᵀ A(θ) u) has the slopes of the score
# → ()
def tangent(theta):
    trace = jnp.mean(jnp.stack([energy(theta, one) for one in u]))
    return 0.5 * energy(theta, v) - 0.5 * trace


slopes = jax.grad(tangent)(theta)
```
:::

(gp-holes-step-7)=
### Step 7: When does it stop paying?

Uses [Step 2](#gp-holes-step-2).

Our detour goes through all $G$ cells, also the empty ones. If nearly everything is empty, then it is quicker to forget the grid and to take the readings two by two. Where is the border? One product costs

$$
G (N_t + N_s) \quad \text{through the full grid}
$$

$$
N^2 = (1 - \rho)^2 G^2 \quad \text{for all pairs of readings}
$$

Both solvers take the same steps, because it is the same matrix. So only the cost of a product matters. We set the two equal, divide by $G^2 = N_t^2 N_s^2$, and get the share of holes at which they are even [@lin2025]:

:::{important} The share of holes where the full grid stops paying
$$
\rho_\text{even} = 1 - \sqrt{\frac{1}{N_t} + \frac{1}{N_s}}
$$ (gp-holes-eq-even)
:::

It depends only on the shape of the table, and the **shorter** side decides. For our bay it is 90.5 %, and we are at 66.5 %. For memory the border is even further out, since we compare $N^2$ with $N_t^2 + N_s^2$. There it is 99.2 %.

::::{figure}
:label: fig-gp-holes-stops

:::{anywidget} figures/holes.mjs
:css: figures/start.css

{
  "figure": "stops",
  "alt": "Multiplications for one product against the share of holes. The curve for all pairs of readings falls with more holes, the line for the full grid is flat, and they cross at 90.5 % for 120 days and 1,353 places"
}
:::

Set up a table of your own. With 10 days the border is at 68 %, and with 1,000 days and 1,000 places it is above 95 %.
::::

There is also a border on the other side. With very few holes, [the patch](#gp-grid-step-6) is better: it solves with the full grid once per hole and is then exact, with an exact score and no probes. This is good up to a few hundred holes, or a few thousand if you want to use the same patch many times. And if there are less than about 5,000 readings in total, then none of this matters, and the dense solve is the simplest.

So the three regimes are: patch if there are few **holes**, take the pairs if there are few **readings**, and use this page for everything in between. For satellites, this is nearly always.

(gp-holes-result)=
## What we get

| Setting | Symbol | Best value | Unit |
|:--|:--|--:|:--|
| Memory | $\tau$ | 1.68 | days |
| Reach | $\ell$ | 233 | km |
| Size | $\sigma_f$ | 0.292 | log₁₀ |
| Noise | $\sigma_\varepsilon$ | 0.0100 | log₁₀ |
| Score | | 62,047 ± 70 | nats |

The memory is short. After 1.68 days, 37 % of what we knew about a place is left, and after a week nearly nothing. This is the weather of the bloom and not the season: wind mixes the water, and the next sunny days bring the plankton back. The reach is long, about a third of the width of the bay.

The noise is at the smallest value that we allow. An exponential kernel is very rough at short distances, so it can also explain the noise of single cells, and if we let it, then the noise goes to zero. We stop it at 0.01, which is 2 % of the chlorophyll. This makes the solver work harder: the smaller the noise, the more steps ([8.1](#gp-cg-step-2)).

(gp-holes-test)=
### Running example: Borrow the clouds of another day

How good is the map under a cloud? We can't look there. But we can take a day that we saw well, and put the clouds of **another** day over it. Then we hide what is under them, solve again, and compare. We do this with the 40 days that we saw best, ten at a time, and this hides 21,483 readings. The settings are fitted again without any of them.

It is important to borrow real clouds. If we hide single cells at random, then every hidden cell has a neighbour that we still see, and any method looks good. Real clouds are hundreds of kilometres wide and stay for days.

::::{figure}
:label: fig-gp-holes-cloud

:::{anywidget} figures/holes.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "The typical error under a borrowed cloud against the number of days since the place was last seen, for the mean of the place, the last thing we saw, a straight line in time, the same day only, DINEOF and this page. The error of this page stays between 0.12 and 0.14 however long the place has been hidden, and the straight line in time grows from 0.16 to 0.22"
}
:::

The error under borrowed clouds, against how long the place has been hidden.
::::

| Under borrowed clouds | Typical error, log₁₀ | Inside two error bars |
|:--|--:|--:|
| The mean of the place | 0.287 | — |
| The last thing that we saw there | 0.235 | — |
| A straight line in time, from before to after | 0.180 | — |
| DINEOF, patterns from the data [@beckers2003] | 0.191 | — |
| Our model, with only the readings of the same day | 0.178 | 95 % |
| This page | 0.129 | 95 % |

DINEOF is the one to beat. It is what is used in practice to fill the clouds in ocean colour, and it learns its patterns from the data instead of assuming a kernel. We use it as it is published: the number of patterns is chosen on held-out clouds, and so is a filter that ties the days together [@alvera2009]. The row above the last one asks if the other days help at all.

Our model is the best of the six in all four rounds, and better than DINEOF on 37 of the 40 days. An error of 0.129 is a factor of 1.35 in chlorophyll, and 0.191 is a factor of 1.55. The error bars are honest as well: 95 % of the hidden readings are inside two of them.

The other two rows tell us why. The other days do help, since without them the error is 0.178. But a straight line in time is already better than DINEOF, and this we would have missed without that row. DINEOF learns its patterns from the table itself, and four months with two thirds of holes are a short school (it kept between 3 and 12 patterns). The straight line gets worse the longer a place is hidden, because the bloom doesn't wait. Our error stays nearly flat, because after a few days the readings of the same day, further away, take over.

This test only covers days that the satellite saw well before we hid a part of them. On a day that is nearly all cloud there is less to lean on, and the error bars are wider there.

**Is the solver right?** This is a separate question, and we can answer it without any clouds. On the line at 45.6° N there are only 2,129 readings, so we can still factor the full matrix. There we compare the mean, the error bar and the score:

| On 2,129 readings | Dense | Through the mask |
|:--|--:|--:|
| Largest difference of the mean, log₁₀ | — | $1 \times 10^{-4}$ |
| Largest difference of the mean with a tolerance of $10^{-6}$ | — | $1 \times 10^{-6}$ |
| Error bars from 64 springs, as a part of the exact ones | 1 | 1.00 ± 0.09 |
| Score, nats | 2,197 | 2,191 ± 5 |

The mean is right to four digits, and the error bars are as good as 64 draws can make them. The score is the weak part. With 100 probes it is a few nats off, which is fine to compare two kernels that are far apart, and not to compare two that are close.

(gp-holes-cost)=
## What it costs

| For our bay | All pairs of readings | Patch each hole | Through the mask |
|:--|--:|--:|--:|
| Largest matrix | 23.7 GB | 93 GB | 15 MB |
| Multiplications for one product | 2,960 million | — | 239 million |
| Time for the weights | too large to run here | too large to run here | 8 s |
| Time for 64 springs | | | 3.8 minutes |
| Time for one score with its slopes, 8 probes | | | 2.2 minutes |

The memory is counted for the largest matrix, with 8 bytes per number. The times are for NumPy on four cores, with a preconditioner of 300 columns and a tolerance of $10^{-4}$, which takes 525 steps.

**All pixels.** What if we don't average, and take all pixels of 4 km? Then there are 21,480 places and 715,746 readings. All pairs would need 4.1 TB. Through the mask, the matrix of the places alone has 3.7 GB, and this is now the bottleneck.

But the pixels of a satellite image are a grid too. If we also take a product for the two directions in space, then we have $\mat{K}_t \otimes \mat{K}_\text{lat} \otimes \mat{K}_\text{lon}$ with $120 \times 109 \times 217$ cells, and all three matrices together need 0.6 MB. The land is in this box as well, and for us it is just one more hole, which never goes away. The price is in the model: a product of two exponentials has a preferred direction, while the kernel of [A1](#gp-holes-a1) looks the same in all directions. With a Gaussian kernel the two are the same.

::::{figure}
:label: fig-gp-holes-clock

:::{anywidget} figures/holes.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Seconds for the weights against the share of holes, for the patch, for the full grid with a mask, and for all pairs of readings. The patch is fastest below 14 % holes and rises to several seconds. The full grid stays below half a second and gets faster with more holes. All pairs start at 7 to 13 s and only meet the full grid at 92 to 95 %"
}
:::

The clock instead of the count: the time for the weights on a smaller table (60 days and 200 places), with more and more clouds. The patch is the fastest up to about 1,600 holes (14 %). From there on it is the full grid, up to about 92 % holes, where the dense solve takes over. The count said 85.3 % (the dashed line). By the clock it is later, because not every multiplication takes the same time: the full grid multiplies small matrices, which stay close to the processor, and all pairs have to read a large matrix again in every step.
::::

(gp-holes-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-holes-a1), separable | there is a slow bloom and fast weather on top of it | a [sum of two products](#gp-sums). For the solver this is only a sum of two of our products |
| [A1](#gp-holes-a1), separable | the bloom travels | a kernel that knows the speed, without the grid |
| [A1](#gp-holes-a1), distance as the crow flies | two places are close, but with land between them | [distances through the water](#gp-graph) for $\mat{K}_s$. It can be any matrix |
| [A2](#gp-holes-a2), the holes tell nothing | clouds go with wind and less light | say so, or model both together |
| [A2](#gp-holes-a2), a table | readings at scattered times and places, like floats | [8.1](#gp-cg) without the grid |
| [A3](#gp-holes-a3), one noise | edges of clouds, haze | [a noise for each reading](#gp-holes-tip-noise), at no cost |
| A long side | tens of thousands of days or places | a product with more sides, or a [Kalman filter](#gp-coast) along the days, which skips a hole by itself |

(gp-holes-which)=
## Which one to use

| Your data | Use |
|:--|:--|
| Less than about 5,000 readings, any shape | [the dense solve](../notebooks/exact_gp_regression.ipynb) |
| A complete table | [two eigendecompositions](#gp-grid) |
| A table with a few hundred holes | the same, with [the patch](#gp-grid-step-6) |
| A table with a lot of holes, below [the border](#gp-holes-eq-even) | this page |
| A table that is nearly empty, or no table at all | [conjugate gradients](#gp-cg) on the readings |
| A few places and a very long record | a [Kalman filter](#gp-coast) |

(gp-holes-end)=
## What to take away

A hole in the data is not a hole in the model. The ocean under the cloud is still there, and it follows the same rules. If we write the covariance as "the full grid, and then look through the mask", then we lose the fast inverse, but we keep the fast product.

This is the idea of the whole chapter in one example. A form breaks when you want to **solve** with it, and it nearly always survives if you only want to **multiply**. So before you give up the structure of your problem, ask which of the two you really need.

::::{dropdown} Words and symbols on this page

:::{glossary}
Chlorophyll
: The green pigment of plants. Its concentration in the water, in mg per m³, is the usual measure for the amount of phytoplankton.

Mask
: The table of yes and no that says which cells were seen. As a matrix, it is an identity matrix without the rows of the holes.

Latent Kronecker structure
: A covariance that is a part of a Kronecker product: the rows and columns of the cells that were seen [@lin2025].
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$, $\vect{s}$ | day, place | $\mathbb{R}$, $\mathbb{R}^{2}$ | days, km |
| $N_t$, $N_s$, $G$ | days, places, cells of the full table | — | — |
| $N$, $M$, $\rho$ | readings, holes, share of holes | — | — |
| $\vect{f}$, $\vect{y}$ | log₁₀ chlorophyll minus the mean of its place, in all cells and in the readings | $\mathbb{R}^{G}$, $\mathbb{R}^{N}$ | log₁₀ |
| $\mat{H}$ | the mask | $\{0, 1\}^{N \times G}$ | — |
| $\mat{K}_t$, $\mat{K}_s$ | covariance of the days, and of the places | $\mathbb{R}^{N_t \times N_t}$, $\mathbb{R}^{N_s \times N_s}$ | —, log₁₀² |
| $\mat{K}$, $\mat{A}_G$ | covariance of all cells, without and with the noise | $\mathbb{R}^{G \times G}$ | log₁₀² |
| $\mat{K}_{XX}$, $\mat{A}$ | covariance of the readings, without and with the noise | $\mathbb{R}^{N \times N}$ | log₁₀² |
| $\op{mat}$, $\op{vec}$ | long vector to table, and back | | |
| $\vect{v}$, $\vect{v}_j$, $\vect{r}_j$, $\delta$ | weights $\mat{A}^{-1} \vect{y}$, after $j$ steps, the residual, and the tolerance | $\mathbb{R}^{N}$, $\mathbb{R}$ | 1/log₁₀, log₁₀, — |
| $\mat{P}$, $\mat{L}_R$, $R$ | preconditioner, its factor and its rank | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N \times R}$ | log₁₀², log₁₀, — |
| $\gvect{\mu}$ | best guess for all cells | $\mathbb{R}^{G}$ | log₁₀ |
| $\mat{L}_t$, $\mat{L}_s$, $\mat{Z}$, $\vect{f}_0$, $\gvect{\varepsilon}_0$ | small Cholesky factors, random numbers, a draw from the prior and its noise | | |
| $\tau$, $\ell$, $\sigma_f$, $\sigma_\varepsilon$, $\gvect{\theta}$ | memory, reach, size, noise, and all four | $\mathbb{R}$, $\mathbb{R}^{4}$ | days, km, log₁₀, log₁₀ |
| $S$ | number of draws | — | — |
::::

The method is from @lin2025, who also use it for learning curves and for climate data with up to five million readings.
