---
title: "9.7 · Two at once: low rank for the plume, neighbours for the rest"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.7 Low rank plus neighbours"
description: "The Saharan dust cloud of June 2020, seen by satellites with an empty strip between two passes: a few inducing places carry the plume across the strip, ten neighbours add the streaks, and together they are still one exact Gaussian process."
label: "gp-fullscale"
date: "2026-12-26"
keywords: ["Gaussian processes", "full-scale approximation", "inducing points", "Vecchia", "FITC", "Woodbury", "Saharan dust", "aerosol optical depth", "AVHRR", "gaussx"]
---

+++ {"part": "abstract"}

A low rank keeps the broad patterns of a field and loses the small ones. A few neighbours keep the small ones, and lose the view of the whole. This page uses both: inducing places for the large scale first, and then neighbours for what is left over. The sum is still a proper Gaussian process, and we can compute with it exactly. We try it on a cloud of desert dust over the Atlantic, where the satellites leave an empty strip that is more than 1,000 km wide in the south. There the neighbours alone draw a seam down the middle of the ocean, and their score doesn't warn us. When we hide strips as wide as the real one, on four days, both together have the smallest error.

+++

(gp-fullscale-problem)=
## The problem

This chapter makes the prior simpler until it is cheap. In [9.1](#gp-lowrank) every place was described by a few patterns. In [9.3](#gp-vecchia) every reading listened only to a few others. The two fail in opposite ways, so it is natural to ask if we can have both.

### Running example: The dust cloud of June 2020

In June 2020 the wind carried so much dust out of the Sahara that the cloud was named Godzilla. It crossed the whole Atlantic and reached the Caribbean and the south of the United States [@yu2021dust]. Satellites measure such a cloud by how much sunlight it takes away, and the number for this is the {term}`optical depth <Aerosol optical depth>`. In clear air over the ocean it is about 0.1. At 1, only a third of the direct light arrives.

We take one day, 22 June, from NOAA's climate record of the AVHRR instruments, which has cells of 0.1° (about 11 km). There is a lot missing. The satellites pass from pole to pole and leave strips between their tracks. They can't measure where the sun glitters on the water, and they can't look through clouds.

::::{figure}
:label: fig-gp-fullscale-data

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the Atlantic between Africa and South America on 22 June 2020. A thick cloud of dust lies off Africa, and a thinner one in the west with long thin streaks from west to east. An empty strip, up to 1,500 km wide, runs between the two passes of the satellites"
}
:::

The real readings: blue is clear air and brown is thick dust. In the west you see both scales at once, a plume 1,500 km wide and in it streaks that are only some tens of kilometres wide.
::::

| Quantity | Symbol | Value |
|:--|:--|--:|
| Readings on this day | $N$ | 27,505 |
| Share of the box without a reading (land included) | | 78.8 % |
| Readings in the patch (every third row and column) | $N$ | 3,068 |
| Memory for all pairs, the whole day | $8 N^2$ bytes | 6.1 GB |

The patch is there for a reason. Nothing in this chapter tells us by itself how wrong it is, so we need a case where we can still afford the true kernel ([9.1](#gp-lowrank-step-6)). The patch has the same strip and the same cloud, and it is small enough.

:::{dropdown} Code: download the dust

```python
import urllib.request

import numpy as np
import xarray as xr

URL = (
    "https://noaa-cdr-aerosol-optical-thickness-pds.s3.amazonaws.com/data/daily/2020/"
    "AOT_AVHRR_v04r00_daily-avg_20200622_c20241126.nc"
)
path, _ = urllib.request.urlretrieve(URL, "dust.nc")
day = xr.open_dataset(path)["aot1"][0]
day = day.assign_coords(longitude=(day.longitude + 180) % 360 - 180)
box = day.sortby("longitude").sortby("latitude")
box = box.sel(longitude=slice(-62, -14), latitude=slice(5, 32))
# every third row and column is the small patch of this page; 1 keeps all 27,505
every = 3
cells = box[1::every, 1::every].stack(cell=("latitude", "longitude")).dropna("cell")
mean = float(np.log(0.3 + box).mean())
# y = log(0.3 + AOD) − mean
# (N,)
y = np.log(0.3 + cells.values.astype(float)) - mean
# km east and north of the middle of the box
# (N, 2)
east = 111.32 * np.cos(np.deg2rad(18.5)) * (cells.longitude.values + 38)
north = 111.2 * (cells.latitude.values - 18.5)
x = np.stack([east, north], axis=1)
# a random order, so that "the readings before" lie on all sides
order = np.random.default_rng(0).permutation(len(y))
x, y = x[order], y[order]
print(len(y), "readings")
```
:::

(gp-fullscale-alone)=
### What goes wrong with only one of them

Let's look at the dotted line of the map, at 17° N. In this figure everything is computed in your browser, for the true kernel and for the simpler prior.

::::{figure}
:label: fig-gp-fullscale-line

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "cut",
  "alt": "Optical depth along 17° N with readings as dots, the exact answer in black and the simpler prior in orange. With only neighbours the orange line jumps in the middle of the gap. With only inducing places it is smooth and misses the readings. With both it lies on the black line"
}
:::

Start with six neighbours, and look at 34° W. Then switch to six inducing places, and then to both.
::::

- **Only neighbours.** Near the readings it is excellent. But in the strip, the six most related readings all lie on one side. On the west side they say "a bit of dust" and on the east side "a lot of dust", and in the middle the best guess jumps from one to the other. No reading there has said anything about a jump.
- **Only inducing places.** There is no jump, but six patterns can't draw the streaks. So the line passes the readings at a distance, and because the model can't explain them, the inducing values are not well determined either.
- **Both.** The patterns bring the plume across the strip, and the neighbours take care of the details where there are readings.

(gp-fullscale-idea)=
## The idea

**ELI5: the weather forecast and the neighbours.** You want to know how much it rained in your street last night. The national forecast knows about the large front, but it doesn't know your street. Your neighbours know the street, but if you live far away from everybody, then their answer isn't worth much. So first read the forecast. Then ask the neighbours **only by how much the forecast was wrong at their house**, and correct yours by a bit of that. If nobody lives close by, you keep the forecast, which is much better than the word of somebody 600 km away.

The forecast is the low rank. "By how much it was wrong" is the remainder, and only this goes to the neighbours. In geostatistics this is called a {term}`full-scale approximation <Full-scale approximation>` [@sang2012], and the version with neighbours that we follow is from @gyger2026.

:::{prf:algorithm} Low rank plus neighbours
:label: gp-fullscale-alg

**Input:** readings $\vect{y}$, a kernel, the size of the noise, $M$ inducing places $\mat{Z}$, and a number of neighbours $m$.

1. Let the inducing places explain what they can, $\mat{Q}_{XX} = \mat{U} \mat{U}^\top$ ([Step 1](#gp-fullscale-step-1)).
2. For each reading, choose the $m$ earlier ones that are most related to it **in the remainder** ([Step 2](#gp-fullscale-step-2)).
3. Use them to turn the remainder into $N$ small systems with $m$ equations ([Step 3](#gp-fullscale-step-3)).
4. Put the two together with one system of $M$ equations ([Step 4](#gp-fullscale-step-4)).
5. For the map, add the plume and what the neighbours say about the rest ([Step 5](#gp-fullscale-step-5)).

**Output:** the exact posterior and score of a simpler prior, with a cost that grows like $N$ (after the neighbours are found).
:::

(gp-fullscale-model)=
## The model

Let $f(\vect{x})$ be $\log(0.3 + \text{optical depth})$ at a place $\vect{x}$, minus the mean of the day. We take the logarithm because dust varies by factors. The 0.3 is there because the retrieval is a bit noisy, and in clear air it can even be slightly negative.

:::{prf:assumption} Two scales: a plume, and streaks along the wind
:label: gp-fullscale-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = k_\text{plume}(\vect{x}, \vect{x}') + k_\text{streak}(\vect{x}, \vect{x}')
$$ (gp-fullscale-eq-kernel)

Let's assume a smooth plume (Matérn 3/2, size $\sigma_1$, reach $\ell_1$) plus rough streaks (Matérn 1/2, size $\sigma_2$), whose reach $\gvect{\ell}_2$ may differ between east to west and south to north.
:::

:::{aside}
**A1 breaks** when the front of the cloud is sharp. At 20° W the optical depth falls from more than 3 to 0.3 within 500 km on the north side, and a stationary kernel doesn't expect this in one place more than in another.
:::

:::{prf:assumption} The same noise on every reading, and holes that tell us nothing
:label: gp-fullscale-a2
:enumerator: A2

$$
\vect{y} = \vect{f} + \gvect{\varepsilon}
$$

$$
\gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \sigma_\varepsilon^2 \mat{I})
$$ (gp-fullscale-eq-reading)

So the covariance of the readings is $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$, as in the whole chapter.
:::

:::{aside}
**A2 breaks** in the thickest dust. The retrieval can take it for a cloud and then leaves a hole, so the readings that are missing are the largest ones.
:::

:::{prf:assumption} The simpler prior: patterns first, then neighbours
:label: gp-fullscale-a3
:enumerator: A3

Once we know $f$ at the $M$ inducing places, the rest of each reading depends only on the rest of its neighbours $c(i)$, which are $m$ readings that come before it in the order.
:::

:::{aside}
**A3 is not true**, and it is the only approximation of this page. We [measure it](#gp-fullscale-step-7) on the patch.
:::

The first guesses are $\sigma_1 = 0.65$, $\ell_1 = 800$ km, $\sigma_2 = 0.15$, $\gvect{\ell}_2 = (140, 60)$ km and $\sigma_\varepsilon = 0.09$, all sizes in log units. They are round numbers, set by hand after a quick try with 2,000 readings of the day before. All figures and tables up to [Step 7](#gp-fullscale-step-7) use them, and [after that](#gp-fullscale-result) we fit all readings.

(gp-fullscale-step-1)=
### Step 1: Take out what the inducing places can explain

Uses [A1](#gp-fullscale-a1).

We put $M$ inducing places $\mat{Z}$ on an even grid over the box. [Nyström](#gp-lowrank-step-3) says how much of the covariance passes through them:

$$
\mat{Q}_{XX} = \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX} = \mat{U} \mat{U}^\top
$$ (gp-fullscale-eq-nystrom)

where $\mat{U} = \mat{K}_{XZ} \mat{L}_Z^{-\top} \in \mathbb{R}^{N \times M}$ and $\mat{L}_Z$ is the Cholesky factor of $\mat{K}_{ZZ}$. Row $i$ of $\mat{U}$, which we write as $\vect{u}_i \in \mathbb{R}^{M}$, says how strongly place $i$ feels each of the $M$ patterns.

In [9.1](#gp-lowrank-step-4) we saw what this forgets. There we gave it up, or kept only its diagonal. Here we keep it and give it a name, the {term}`remainder <Remainder>`:

:::{important} The remainder
$$
r(\vect{x}, \vect{x}') = k(\vect{x}, \vect{x}') - q(\vect{x}, \vect{x}')
$$

$$
\mat{R} = \mat{A} - \mat{U} \mat{U}^\top
$$ (gp-fullscale-eq-remainder)

This is not an approximation yet: $\mat{A} = \mat{U} \mat{U}^\top + \mat{R}$, entry by entry. The noise is inside $\mat{R}$.
:::

Is $\mat{R}$ a covariance? Yes. It is the covariance of the readings when we already know $f$ at the inducing places, and a conditional covariance is always a proper one.

::::{figure}
:label: fig-gp-fullscale-remainder

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "remainder",
  "alt": "The covariance of one place with all others along 17° N. The kernel is a wide bump over thousands of kilometres. The part explained by the inducing places follows it, and the remainder is a small and narrow bump that ends at the next inducing places"
}
:::

Move the place, and change the number of inducing places. The orange remainder is what the neighbours will have to deal with.
::::

Two things happened. The remainder is small, and it is **short**. The kernel reaches over thousands of kilometres, while the remainder ends at about the next inducing place. This is what we need, because a few neighbours are a good summary only if nothing far away matters.

It is also not stationary any more. At an inducing place nothing is left, and in the middle between two of them there is the most.

:::{dropdown} Code: the kernel and the inducing places

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

# Shapes: N = 3,068 readings; M = 96 inducing places; m = 10 neighbours

x, y = jnp.asarray(x), jnp.asarray(y)


# user
# k(x, x′) = k_plume(x, x′) + k_streak(x, x′)
def covariance(size_1, reach_1, size_2, east_2, north_2):
    # today (kernellib)
    plume = kl.Matern(reach_1, size_1**2, nu=1.5)
    streak = kl.Matern(jnp.array([east_2, north_2]), size_2**2, nu=0.5)
    return plume + streak


# first guesses: log units, km | log units, km, km
kernel = covariance(0.65, 800.0, 0.15, 140.0, 60.0)
noise = 0.09
# 12 × 8 inducing places on an even grid over the box
across = 105.6 * (jnp.arange(12) + 0.5) * 4 - 105.6 * 24
up = 111.2 * (jnp.arange(8) + 0.5) * 27 / 8 - 111.2 * 13.5
# (M, 2)
Z = jnp.stack(jnp.meshgrid(across, up), axis=-1).reshape(-1, 2)
```
:::

(gp-fullscale-step-2)=
### Step 2: Choose the neighbours in the remainder

Uses [Eq. %s](#gp-fullscale-eq-remainder).

Which readings should reading $i$ listen to? In a stationary kernel the closest ones are also the most related, up to a stretch of the axes. In the remainder this isn't so, because a close reading on the other side of an inducing place can be nearly unrelated. So we ask the remainder itself, with its correlation [@gyger2026]:

$$
\rho_{ij} = \frac{\vert r_{ij} \vert}{\sqrt{r_{ii} r_{jj}}}
$$ (gp-fullscale-eq-choose)

where $r_{ij} = [\mat{R}]_{ij}$, and $c(i)$ are the $m$ readings $j < i$ with the largest $\rho_{ij}$. "Before" refers to a random order, so that the earlier readings lie on all sides. [9.3](#gp-vecchia) has a better order, which works here as well.

::::{figure}
:label: fig-gp-fullscale-whom

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "whom",
  "alt": "A map of the Atlantic with a ring at one place, a violet cloud that shows how related the other places are to it, and lines to the ten readings that it listens to. In the kernel the cloud covers most of the map. In the remainder it is a small spot around the ring"
}
:::

Tap anywhere to move the ring, and switch between the kernel and the remainder. In the strip, the ten best readings of the kernel have a correlation of nearly 0.6, and all ten lie on the west side. In the remainder the best ones have 0.02. So the place still has neighbours, but they have nothing to say, and this is right.
::::

Each comparison now needs the inner product $\vect{u}_i^\top \vect{u}_j$, so comparing all pairs costs about $N^2 M / 2$. This is the only part of the method that doesn't grow like $N$. The paper replaces it by a search tree that works with correlations.

(gp-fullscale-step-3)=
### Step 3: Neighbours for the remainder

Uses [A3](#gp-fullscale-a3).

From here on it is [9.3](#gp-vecchia), with $\mat{R}$ in the place of $\mat{A}$. For each reading we solve a small system for the weights $\vect{b}_i \in \mathbb{R}^{m}$ of its neighbours, and get the variance $d_i$ that they leave:

$$
\vect{b}_i = \mat{R}_{cc}^{-1} \vect{r}_{ci}
$$

$$
d_i = r_{ii} - \vect{b}_i^\top \vect{r}_{ci}
$$ (gp-fullscale-eq-weights)

where $c = c(i)$. We put the weights in the rows of a sparse matrix $\mat{B}$ and the variances in $\mat{D} = \op{diag}(d_1, \dots, d_N)$. Then the simpler remainder has a sparse inverse:

$$
\tilde{\mat{R}}^{-1} = (\mat{I} - \mat{B})^\top \mat{D}^{-1} (\mat{I} - \mat{B})
$$ (gp-fullscale-eq-sparse)

:::{dropdown} Code: choose the neighbours, and factor

```python
import gaussx_linalg as gl

# today (gaussx-linalg)
# c(i): the 10 earlier readings with the largest ρᵢⱼ in the remainder
# → (N, m), −1 where there are fewer
near = gl.vif_neighbors(kernel, x, Z, num_neighbors=10, nugget=noise**2)
# today (gaussx-linalg)
# U, B, D and the Cholesky factor of C = I + Uᵀ R̃⁻¹ U
factors = gl.vif_factors(kernel, x, Z, near, nugget=noise**2)
```
:::

(gp-fullscale-step-4)=
### Step 4: Put the two together

Uses [Eq. %s](#gp-fullscale-eq-nystrom) and [Eq. %s](#gp-fullscale-eq-sparse).

:::{important} The simpler prior
$$
\tilde{\mat{A}} = \mat{U} \mat{U}^\top + \tilde{\mat{R}}
$$ (gp-fullscale-eq-both)

The first part is dense and has a low rank. The second one is dense too, but its inverse is sparse.
:::

This is again a low rank plus something that is easy to invert, so [Woodbury](#gp-lowrank-step-2) does the rest. In 9.1 the easy part was a diagonal matrix, and here it is $\tilde{\mat{R}}$:

$$
\mat{C} = \mat{I} + \mat{U}^\top \tilde{\mat{R}}^{-1} \mat{U}
$$

$$
\tilde{\mat{A}}^{-1} = \tilde{\mat{R}}^{-1} - \tilde{\mat{R}}^{-1} \mat{U} \mat{C}^{-1} \mat{U}^\top \tilde{\mat{R}}^{-1}
$$ (gp-fullscale-eq-woodbury)

with $\mat{C} \in \mathbb{R}^{M \times M}$, the only dense matrix that we factor. Note that $\tilde{\mat{A}}^{-1}$ is **not** sparse, because the second term fills it. So we never write it down. We only keep $\mat{U}$, $\mat{B}$, $\mat{D}$ and the Cholesky factor of $\mat{C}$.

There is a nice way to read this. Write each reading as $\vect{y} = \mat{U} \vect{a} + \vect{e}$, with strengths $\vect{a} \sim \mathcal{N}(\vect{0}, \mat{I})$ for the $M$ patterns, and $\vect{e} \sim \mathcal{N}(\vect{0}, \tilde{\mat{R}})$ for the rest. This is a [linear model](#gp-linear), and after the readings the strengths are

$$
\vect{a} \mid \vect{y} \sim \mathcal{N}(\hat{\vect{a}}, \mat{C}^{-1})
$$

$$
\hat{\vect{a}} = \mat{C}^{-1} \mat{U}^\top \tilde{\mat{R}}^{-1} \vect{y}
$$ (gp-fullscale-eq-strengths)

So $\mat{U} \hat{\vect{a}}$ is our forecast of the plume, and $\hat{\vect{e}} = \vect{y} - \mat{U} \hat{\vect{a}}$ is by how much it was wrong at each reading.

:::{admonition} Tip: the two ends of the dial
:class: tip dropdown

- **No inducing places** ($M = 0$): $\mat{U}$ is empty, the remainder is $\mat{A}$ itself, and we have [9.3](#gp-vecchia).
- **No neighbours** ($m = 0$): $\tilde{\mat{R}}$ is only the diagonal of $\mat{R}$. This is FITC, the low rank that keeps the right variance at each reading ([9.1](#gp-lowrank-step-4)) [@snelson2006].
- **All neighbours** ($m = N - 1$): $\tilde{\mat{R}} = \mat{R}$, and we are back at $\mat{A}$, for **any** choice of inducing places.

These are also the best tests for an implementation, because we know the right answer in all three.
:::

:::{dropdown} Code: the strengths of the patterns

`factors` never forms $\tilde{\mat{R}}^{-1}$ either. It only applies $\mat{D}^{-1/2} (\mat{I} - \mat{B})$, which is one look at the neighbours for each reading. The strengths have a second form that needs only the solve.

```python
# today (gaussx-linalg)
# Ã⁻¹ y
# → (N,)
v = factors.solve(y)
# â = C⁻¹ Uᵀ R̃⁻¹ y = Uᵀ Ã⁻¹ y
# → (M,)
strengths = factors.features.T @ v
# log|Ã| = Σ log dᵢ + log|C|
# → ()
logdet = factors.logdet()
```
:::

(gp-fullscale-step-5)=
### Step 5: The map: the forecast, plus what the neighbours say about it

Uses [Eq. %s](#gp-fullscale-eq-strengths).

For a new place $\vect{x}_*$ with patterns $\vect{u}_*$, choose its $m$ neighbours $c$ in the remainder among **all** readings, and compute their weights $\vect{b}_*$ as in [Step 3](#gp-fullscale-step-3). The best guess is then what the ELI5 has promised:

$$
\tilde{\mu}_* = \underbrace{\vect{u}_*^\top \hat{\vect{a}}}_{\text{the forecast}} + \underbrace{\vect{b}_*^\top (\vect{y}_c - \mat{U}_c \hat{\vect{a}})}_{\text{how wrong it was next door}}
$$ (gp-fullscale-eq-mean)

In the strip, all entries of $\vect{b}_*$ are close to zero, and what remains is the forecast. The variance has two parts as well:

$$
\vect{h}_* = \vect{u}_* - \mat{U}_c^\top \vect{b}_*
$$

$$
\tilde{v}_* = \underbrace{r_{**} - \vect{b}_*^\top \vect{r}_{c*}}_{\text{what the neighbours leave}} + \underbrace{\vect{h}_*^\top \mat{C}^{-1} \vect{h}_*}_{\text{what we don't know about the plume}}
$$ (gp-fullscale-eq-var)

where $r_{**} = r(\vect{x}_*, \vect{x}_*)$ is without noise, since we want $f$ and not a new reading. The vector $\vect{h}_*$ is there because the plume enters twice: once at the new place, and once with the opposite sign through the neighbours. Next to a reading the two nearly cancel, and it doesn't matter if we got the plume wrong.

::::{figure}
:label: fig-gp-fullscale-maps

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "The map of the dust without holes for the true kernel, for 20 neighbours, for 96 inducing places, and for 96 inducing places with 10 neighbours. The one with only neighbours has a straight seam at 36° W, the one with only inducing places is blurred, and the last one looks like the exact map"
}
:::

The whole box from the 3,068 readings of the patch. Press **Minus the exact map**, and then go through the four.
::::

:::{dropdown} Code: the map and its error bar

```python
import pyrox_gp as px

# half a degree in both directions
lon, lat = jnp.meshgrid(jnp.arange(-61.75, -14, 0.5), jnp.arange(5.25, 32, 0.5))
# (P, 2)
there = jnp.stack([105.6 * (lon + 38), 111.2 * (lat - 18.5)], axis=-1).reshape(-1, 2)
# today (pyrox-gp)
prior = px.VIFGPPrior(kernel, x, Z, near, jitter=0.0)
posterior = prior.condition(y, noise**2)
# today (pyrox-gp)
# μ̃_* and ṽ_*; it chooses the neighbours of every new place itself
# → (P,), (P,)
best, var = posterior.predict(there)
dust = jnp.exp(best + mean) - 0.3
```
:::

(gp-fullscale-step-6)=
### Step 6: The score and its slopes

Uses [Eq. %s](#gp-fullscale-eq-woodbury).

The determinant is exact too, and we don't need random probes as in [8.1](#gp-cg-step-5). The matrix $\mat{I} - \mat{B}$ is triangular with ones on the diagonal, so its determinant is 1, and

$$
\log \vert \tilde{\mat{A}} \vert = \sum_{i=1}^{N} \log d_i + \log \vert \mat{C} \vert
$$ (gp-fullscale-eq-logdet)

$$
\log \tilde{p}(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \left( \vect{y}^\top \tilde{\mat{A}}^{-1} \vect{y} + \log \vert \tilde{\mat{A}} \vert + N \log 2 \pi \right)
$$ (gp-fullscale-eq-score)

Autodiff gives the slopes for all settings $\gvect{\theta}$. There is one thing to be careful about: the choice of the neighbours is a list of whole numbers, and it has no slope. So we keep the list fixed while the optimizer moves, choose again from time to time, and once more at the end. The score makes a small jump each time. The paper does this after 1, 2, 4, 8, … steps.

:::{dropdown} Code: the score and its slopes

```python
# user
# log p̃(y; θ) with θ = (σ₁, ℓ₁, σ₂, ℓ₂ east, ℓ₂ north, σ_ε)
# (6,) → ()
def score_of(settings, near):
    *shape, noise = settings
    # today (pyrox-gp)
    prior = px.VIFGPPrior(covariance(*shape), x, Z, near, jitter=0.0)
    return prior.log_marginal(y, noise**2)


settings = jnp.array([0.65, 800.0, 0.15, 140.0, 60.0, 0.09])
# the neighbours stay where they are while the settings move
# → (), (6,)
value, slopes = jax.value_and_grad(score_of)(settings, near)
# today (pyrox-gp)
# c(i) again, for the settings of now
prior = px.refresh_neighbors(prior, noise_var=noise**2)
```
:::

(gp-fullscale-step-7)=
### Step 7: How many of each? Ask in the gaps

Tests [A3](#gp-fullscale-a3).

Now there are two numbers to choose, $M$ and $m$. On the patch we still have the true kernel, so we can compare. The usual measure is the [KL divergence](#gp-approx-eq-kl), which here is

$$
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \left( \log \vert \tilde{\mat{A}} \vert - \log \vert \mat{A} \vert + \op{tr}(\tilde{\mat{A}}^{-1} \mat{A}) - N \right)
$$ (gp-fullscale-eq-kl)

With neighbours alone the trace is exactly $N$ and drops out. With inducing places it doesn't.

| Inducing places $M$ | Neighbours $m$ | Multiplications per reading | KL, nats | Map error next to readings | Map error in the gaps |
|--:|--:|--:|--:|--:|--:|
| 96 | 0 | 9,216 | 805 | 0.130 | 0.172 |
| 400 | 0 | 160,000 | 346 | 0.075 | 0.052 |
| 0 | 10 | 333 | 26 | 0.036 | 0.160 |
| 0 | 20 | 2,667 | 9.0 | 0.023 | 0.192 |
| 0 | 40 | 21,333 | 2.5 | 0.017 | 0.157 |
| 24 | 10 | 3,309 | 18 | 0.024 | 0.058 |
| 96 | 10 | 19,149 | 7.9 | 0.016 | 0.027 |

The map errors are in log units, against the exact map: next to readings means closer than 100 km, and in the gaps means farther than 250 km. The multiplications are $M^2 + m^2 M + m^3 / 3$, without the search for the neighbours.

::::{figure}
:label: fig-gp-fullscale-split

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "The error of the map against the work per reading, for 0, 24, 96 and 220 inducing places with 2 to 40 neighbours. In the gaps the line without inducing places stays flat near 0.2, and the others fall to 0.01"
}
:::

The same comparison for all combinations. Look at the gaps first, and then at the KL.
::::

If we only look at the KL, then we would not write this page. Twenty neighbours alone are about as good as 96 inducing places with ten neighbours, and they are 7 times cheaper. This agrees with the paper, where neighbours alone are hard to beat with only two inputs and a kernel that is not too smooth.

But the KL and the score only ask about the places **with** readings. A reading always has other readings around it, and so the neighbours look perfect. In the strip nobody checks, and there 40 neighbours are not better than 10. The inducing places bring the error down by a factor of 3 (24 of them) or 6 (96).

This doesn't hang on our first guesses. With the settings that [fit the whole day best](#gp-fullscale-result), 40 neighbours alone miss the exact map in the gaps by 0.092, and 96 inducing places with ten neighbours by 0.028.

So the question is not only "how good is the prior?" but also "where do I want to use it?". If you only fill small holes, take [9.3](#gp-vecchia). If the map has to cross a gap that is wide compared to the distance between the readings, a few inducing places are worth it, and a few is really enough.

:::{admonition} Tip: a KL that is easier to compute
:class: tip dropdown

If we also count the values at the inducing places, then only the remainder is approximated, and the trace drops out again. Leaving something out can only make a KL smaller, so this is an upper bound:

$$
\mathrm{KL}(p \Vert \tilde{p}) \leq \frac{1}{2} \left( \sum_{i=1}^{N} \log d_i - \log \vert \mat{R} \vert \right)
$$ (gp-fullscale-eq-bound)

For 96 inducing places and ten neighbours it gives 9.2 nats, and the true value is 7.9. It also shows that a better set of neighbours, which means smaller $d_i$, always brings the bound down.
:::

(gp-fullscale-result)=
## What we get

Now all 27,505 readings of the day, with 96 inducing places and 10 neighbours. The optimizer needed 54 scores with their slopes, in three rounds with new neighbours in between.

| Setting | Symbol | First guess | Best value, whole day | Unit |
|:--|:--|--:|--:|:--|
| Size of the plume | $\sigma_1$ | 0.65 | 0.60 | log |
| Reach of the plume | $\ell_1$ | 800 | 534 | km |
| Size of the streaks | $\sigma_2$ | 0.15 | 0.13 | log |
| Reach of the streaks, east and north | $\gvect{\ell}_2$ | 140, 60 | 21, 17 | km |
| Noise | $\sigma_\varepsilon$ | 0.09 | 0.075 | log |
| Score | | | 16,594 | nats |

The plume was a good guess, and the streaks were not. Their reach is only about 20 km, two cells of the satellite product, and nearly the same in both directions. So a stationary kernel spends its second part on small patches, and not on the long streaks that we see on the map. Our quick try had only 2,000 readings, which lie too far apart to see this.

And here is the warning from [Step 7](#gp-fullscale-step-7) again, now with real numbers. If we fit 40 neighbours alone, which is about the same number of multiplications, the score is **higher**: 16,729. By the score we would throw the inducing places away.

(gp-fullscale-test)=
### Running example: Hide a whole pass

So far we have compared with the true kernel, and not with the true dust. For the second one we have to hide readings. And we should hide them like the satellite does: not single cells, but a strip from north to south, as wide as the real gap, through a part of the cloud that was seen. Then we predict it from the rest, and move the strip.

We do this on four days, 19 to 22 June, with strips of 12 degrees (1,270 km) at six positions. We keep the 18 strips that were seen well enough inside and on both sides (on the three days after that there is none). The settings of each way are the ones that fit the day **before**, so the hidden readings had no part in them.

::::{figure}
:label: fig-gp-fullscale-hidden

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The typical error in the hidden strips against the distance to the nearest reading that is left. Both together start at 0.16 and reach 0.55, only neighbours reach 0.60, a straight line 0.68, and only inducing places 0.82, worse than the mean of the day"
}
:::

The error in the hidden strips. Press one of the other buttons to see each strip as a dot.
::::

| In the 18 hidden strips, 116,867 hidden readings | Typical error, log | Inside two error bars |
|:--|--:|--:|
| The mean of the day | 0.75 | — |
| A straight line between the two edges | 0.53 | — |
| Only 140 inducing places | 0.64 | 81 % |
| Only 40 neighbours | 0.45 | 98 % |
| 96 inducing places and 10 neighbours | **0.41** | 96 % |

Both together are the best, and their error bars are right: 95 to 96 % at every distance. But let's be honest about the size of this. They beat the neighbours alone in 13 of the 18 strips, by 0.05 ± 0.02 on average, and the strips of one day overlap, so they are not 18 independent tests. In one strip they are also clearly worse, 0.58 against 0.38. What we can say is that the inducing places help on average, where the score said that they don't.

The inducing places alone are worse than a straight line. They can't explain the small patches, so the fit calls them noise and makes the plume stiffer. Then the map is wrong and also too sure of itself.

An error of 0.4 log units is still a factor of 1.5. A hole of 1,270 km in one day of dust can't be filled from its edges alone. For this you need the day before and the wind.

(gp-fullscale-cost)=
## What it costs

| For the whole day, $N = 27{,}505$ | True kernel | $m = 40$ | $M = 140$ | $M = 96$, $m = 10$ |
|:--|--:|--:|--:|--:|
| Numbers to keep, per reading | 27,505 | 41 | 141 | 107 |
| Memory | 6.1 GB | 9 MB | 31 MB | 24 MB |
| Time to choose the neighbours | — | 5.8 s | — | 6.1 s |
| Time for one score with its slopes | about 25 minutes | 4.0 s | 0.4 s | 1.1 s |

The times are measured on four cores, and only the one of the true kernel is an estimate, from 35 s for 8,000 readings. The three cheap ways need about the same number of multiplications, but not the same time: one product with a large block is much faster than thousands of small factorizations.

The cost of a score is

$$
\mathcal{O}\left( N (M^2 + m^2 M + m^3) \right) \text{ time and } \mathcal{O}\left( N (M + m) \right) \text{ memory}
$$ (gp-fullscale-eq-cost)

and it grows like $N$. The search for the neighbours doesn't, if we compare all pairs.

::::{figure}
:label: fig-gp-fullscale-clock

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Seconds against the number of readings on logarithmic scales. One score of the true kernel takes 35 seconds for 8,000 readings. With 96 inducing places and 10 neighbours it takes 1.1 seconds for 27,505 and 4.9 for 100,000, but choosing the neighbours takes 83 seconds there"
}
:::

Beyond 27,505 readings we put several days on top of each other, which only a clock is allowed to do. The search passes the score at about 3,000 readings.
::::

A fit chooses the neighbours only a few times and computes the score about 50 times, so for our day the search is about a quarter of the work. For 100,000 readings it is more than half, and from there on the search tree of the paper is worth it. We don't have it.

(gp-fullscale-libraries)=
## In our libraries

All the code above calls two of them. gaussx has the algebra:

| Piece | Name |
|:--|:--|
| Choose the neighbours in the remainder ([Step 2](#gp-fullscale-step-2)) | `vif_neighbors` |
| $\mat{U}$, $\mat{B}$, $\mat{D}$ and the factor of $\mat{C}$, with a solve and the determinant ([Steps 3, 4 and 6](#gp-fullscale-step-3)) | `vif_factors` |
| $\tilde{\mat{A}}$ and $\tilde{\mat{A}}^{-1}$ as operators, if another method needs them | `vif_covariance`, `vif_precision` |
| The map and its error bar ([Step 5](#gp-fullscale-step-5)) | `vif_predict` |

pyrox-gp puts a model around it, [`VIFGPPrior`](xref:api#pyrox_gp.VIFGPPrior). It takes the place of a `GPPrior`, also inside a NumPyro model with `gp_factor`, so the settings can have priors. VIF is the name in the paper, for Vecchia with inducing points. With an empty `Z` it is [9.3](#gp-vecchia), and with an empty list of neighbours FITC.

If you fit with NumPyro, then the settings live in its handlers and not in the kernel. So give them back when you choose the neighbours again: `with handlers.substitute(data=fitted): prior = px.refresh_neighbors(prior)`.

(gp-fullscale-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-fullscale-a1), the same kernel everywhere | sharp fronts, or a calm and a stormy half | a kernel whose settings vary in space. Steps 2 to 6 don't change, since the remainder isn't stationary anyway |
| [A2](#gp-fullscale-a2), one noise | thin clouds, edges of a pass | a noise for each reading, on the diagonal of $\mat{R}$, at no cost |
| [A2](#gp-fullscale-a2), Gaussian noise | counts, or yes and no | the same prior with a [Laplace approximation](#gp-approx-posterior), which is the second half of the paper |
| [A2](#gp-fullscale-a2), the holes tell nothing | the thickest dust is taken for a cloud | say so on the map, or model the chance of a hole |
| [A3](#gp-fullscale-a3), few patterns | the reach of the plume is short compared to the box | more inducing places, until they cost more than they bring. Then [a mesh](#gp-spde) |
| [A3](#gp-fullscale-a3), few neighbours | many inputs, where no reading is close | more weight on the inducing places |

(gp-fullscale-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| A smooth field, much larger than the distance between readings | [low rank](#gp-lowrank) |
| Two or three inputs, readings everywhere | [neighbours](#gp-vecchia) |
| Readings along tracks or passes, and the map has to cross the gaps | this page |
| More than a few inputs, for example place, height and wind | this page |
| You need whole maps that agree with the readings, or a lot of new places | [a mesh](#gp-spde) |
| You can afford products with the true kernel | [conjugate gradients](#gp-cg), and nothing is approximated but the solver |

(gp-fullscale-end)=
## What to take away

A low rank and a few neighbours forget opposite things, so we can use one to repair the other. The order is important: first the patterns, and then the neighbours on what is left. Then the remainder is short, and a few neighbours are enough for it.

The second lesson is about checking. All priors of this chapter are wrong somewhere, and the score only looks where the readings are. So compare with the true kernel on a small patch, and do it at the places where you will use the map. If there is no such patch, hide readings in the shape of the holes that you want to fill. This is what told us that the inducing places are worth it, and the score said the opposite.

::::{dropdown} Words and symbols on this page

:::{glossary}
Aerosol optical depth
: How much the particles in the air weaken the direct sunlight on its way down, as the exponent of a decay. At a depth of 1, a fraction of 1/e (37 %) arrives. Often shortened to AOD.

Full-scale approximation
: A simpler covariance with one part for the large scale (a low rank) and one for the small scale (something sparse) [@sang2012].

Remainder
: What is left of a covariance after the inducing places have explained their part. In statistics it is called the residual process.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$, $f$, $\vect{y}$ | place, log of the dust minus its mean, readings of it | $\mathbb{R}^{2}$, $\mathbb{R}$, $\mathbb{R}^{N}$ | km, log, log |
| $N$, $M$, $m$ | readings, inducing places, neighbours | — | — |
| $k$, $q$, $r$ | the kernel that we meant, the part through the inducing places, the remainder | $\mathbb{R}$ | log² |
| $\mat{K}_{XX}$, $\mat{A}$ | covariance of $f$ at the readings, and of the readings with noise | $\mathbb{R}^{N \times N}$ | log² |
| $\mat{Z}$, $\mat{L}_Z$ | inducing places, and the Cholesky factor of their covariance | $\mathbb{R}^{M \times 2}$, $\mathbb{R}^{M \times M}$ | km, log |
| $\mat{Q}_{XX}$, $\mat{U}$, $\vect{u}_i$ | the low rank part, its factor, and one row of it | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M}$ | log², log, log |
| $\mat{R}$, $r_{ij}$, $\rho_{ij}$ | the remainder with noise, an entry, and its correlation | $\mathbb{R}^{N \times N}$, $\mathbb{R}$, $\mathbb{R}$ | log², log², — |
| $c(i)$, $\vect{b}_i$, $d_i$ | the neighbours of reading $i$, their weights, and the variance that they leave | $\{1, \dots, i - 1\}^{m}$, $\mathbb{R}^{m}$, $\mathbb{R}$ | —, —, log² |
| $\mat{B}$, $\mat{D}$ | all weights, and all variances | $\mathbb{R}^{N \times N}$ | —, log² |
| $\tilde{\mat{R}}$, $\tilde{\mat{A}}$, $\tilde{p}$ | the same as without a tilde, for the simpler prior | $\mathbb{R}^{N \times N}$ | log² |
| $\mat{C}$, $\vect{a}$, $\hat{\vect{a}}$ | precision of the strengths of the patterns, the strengths, and their best guess | $\mathbb{R}^{M \times M}$, $\mathbb{R}^{M}$ | — |
| $\vect{e}$, $\hat{\vect{e}}$ | what the patterns don't explain, and its best guess | $\mathbb{R}^{N}$ | log |
| $\tilde{\mu}_*$, $\tilde{v}_*$, $\vect{h}_*$ | best guess and variance at a new place, and how much it still feels the plume | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{M}$ | log, log², log |
| $\sigma_1$, $\ell_1$, $\sigma_2$, $\gvect{\ell}_2$, $\sigma_\varepsilon$, $\gvect{\theta}$ | size and reach of the plume and of the streaks, noise, and all of them | | log, km, log, km, log |
::::

The method is from @gyger2026, with code in the GPBoost library. The readings are from version 4 of the NOAA climate data record of AVHRR aerosol optical thickness [@zhao2022aerosol].
