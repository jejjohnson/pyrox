---
title: "9.7 · Two at once: low rank for the plume, neighbours for the rest"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.7 Low rank plus neighbours"
description: "The Saharan dust cloud of June 2020, seen by satellites with an empty strip between two passes: a few inducing places carry the plume across the strip, ten neighbours add the streaks, and together they are still one exact Gaussian process."
label: "gp-fullscale"
date: "2026-12-25"
keywords: ["Gaussian processes", "full-scale approximation", "inducing points", "Vecchia", "FITC", "Woodbury", "Saharan dust", "aerosol optical depth", "AVHRR", "gaussx"]
---

+++ {"part": "abstract"}

A low rank keeps the broad patterns of a field and loses the small ones. A few neighbours keep the small ones, and lose the view of the whole. This page uses both: inducing places for the large scale first, and then neighbours for what is left over. The sum is still a proper Gaussian process, and we can compute with it exactly. We try it on a cloud of desert dust over the Atlantic, where the satellites leave an empty strip that is more than 1,000 km wide in the south. There the neighbours alone draw a seam down the middle of the ocean, and their score doesn't warn us.

+++

:::{admonition} This is a draft, to judge the format
:class: warning

The readings, the equations and the code are real. The figures and the tables with numbers are computed exactly, on a small part of the readings and with first guesses for the settings. Figures in a dashed frame marked **FILLER** show invented numbers, and ▢▢ stands for a result that we don't have yet. The library doesn't have this method either, see [what has to be built](#gp-fullscale-build).
:::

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

The real readings: blue is clear air and brown is thick dust. In the west you see both scales at once, a plume 1,500 km wide and in it streaks along the wind that are only some tens of kilometres wide.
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
  "figure": "line",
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

Let's assume a smooth plume (Matérn 3/2, size $\sigma_1$, reach $\ell_1$) plus rough streaks (Matérn 1/2, size $\sigma_2$), whose reach $\gvect{\ell}_2$ is longer from east to west than from south to north.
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

The first guesses are $\sigma_1 = 0.65$, $\ell_1 = 800$ km, $\sigma_2 = 0.15$, $\gvect{\ell}_2 = (140, 60)$ km and $\sigma_\varepsilon = 0.09$, all sizes in log units. They come from a quick fit to 2,000 readings of the day before, rounded.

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

:::{dropdown} Code: the kernel and the patterns

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

# Shapes: N = 3,068 readings; M = 96 inducing places; m = 10 neighbours

x, y = jnp.asarray(x), jnp.asarray(y)
# first guesses: sizes and noise in log units, reaches in km (the thin part is longer
# from east to west)
theta = {
    "plume": 0.65,
    "plume_reach": 800.0,
    "streak": 0.15,
    "streak_reach": jnp.array([140.0, 60.0]),
    "noise": 0.09,
}


# user
# k(x, x′) = k_plume(x, x′) + k_streak(x, x′)
# (A, 2), (B, 2) → (A, B)
def kernel(theta, a, b):
    # today (kernellib)
    plume = kl.Matern(
        nu=1.5, lengthscale=theta["plume_reach"], variance=theta["plume"] ** 2
    )
    streak = kl.Matern(
        nu=0.5, lengthscale=theta["streak_reach"], variance=theta["streak"] ** 2
    )
    return plume(a, b) + streak(a, b)


# 12 × 8 inducing places on an even grid over the box
# (M, 2)
across = 105.6 * (jnp.arange(12) + 0.5) * 4 - 105.6 * 24
up = 111.2 * (jnp.arange(8) + 0.5) * 27 / 8 - 111.2 * 13.5
Z = jnp.stack(jnp.meshgrid(across, up), axis=-1).reshape(-1, 2)


# user
# U = K_XZ L_Z⁻ᵀ with K_ZZ = L_Z L_Zᵀ, so that Q_XX = U Uᵀ
# (A, 2) → (A, M)
def patterns(theta, a):
    K_ZZ = kernel(theta, Z, Z) + 1e-8 * jnp.eye(len(Z))
    L_Z = jnp.linalg.cholesky(K_ZZ)
    return jax.scipy.linalg.solve_triangular(L_Z, kernel(theta, Z, a), lower=True).T
```
:::

(gp-fullscale-step-2)=
### Step 2: Choose the neighbours in the remainder

Uses [Eq. %s](#gp-fullscale-eq-remainder).

Which readings should reading $i$ listen to? In a stationary kernel the closest ones are also the most related, up to a stretch of the axes. In the remainder this isn't so, because a close reading on the other side of an inducing place can be nearly unrelated. So we ask the remainder itself, with its correlation [@gyger2026]:

$$
\rho_{ij} = \frac{\vert r_{ij} \vert}{\sqrt{r_{ii} r_{jj}}}
$$ (gp-fullscale-eq-choose)

where $r_{ij} = [\mat{R}]_{ij}$, and $c(i)$ are the $m$ readings $j < i$ with the largest $\rho_{ij}$. "Before" refers to a random order, so that the earlier readings lie on all sides. [9.3](#gp-vecchia-step-4) has a better order, which works here as well.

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

From here on it is [9.3](#gp-vecchia-step-2), with $\mat{R}$ in the place of $\mat{A}$. For each reading we solve a small system for the weights $\vect{b}_i \in \mathbb{R}^{m}$ of its neighbours, and get the variance $d_i$ that they leave:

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

:::{dropdown} Code: choose the neighbours and get their weights

```python
m = 10


# user
# r(xᵢ, xᵢ) = σ_plume² + σ_streak² − ‖uᵢ‖²: the variance that the patterns leave
# (A, M) → (A,)
def left_over(theta, U):
    return theta["plume"] ** 2 + theta["streak"] ** 2 - jnp.sum(U**2, axis=-1)


# user
# c(i): the m earlier readings with the largest correlation in the remainder
# (N, 2) → (N, m), −1 where there are fewer than m
def choose(theta, x):
    U = patterns(theta, x)
    # (N,)
    own = left_over(theta, U) + theta["noise"] ** 2

    def one(i):
        # r(xᵢ, xⱼ) = k(xᵢ, xⱼ) − uᵢᵀ uⱼ
        # → (N,)
        r = kernel(theta, x[i][None], x)[0] - U @ U[i]
        likeness = jnp.where(jnp.arange(len(x)) < i, jnp.abs(r) / jnp.sqrt(own), -1.0)
        best, near = jax.lax.top_k(likeness, m)
        return jnp.where(best >= 0, near, -1)

    return jax.lax.map(one, jnp.arange(len(x)), batch_size=256)


# user
# bᵢ = R_cc⁻¹ r_ci and dᵢ = r_ii − bᵢᵀ r_ci, from the remainder
# → (N, m), (N,)
def listen(theta, x, U, near):
    def one(i):
        known = near[i] >= 0
        c = jnp.where(known, near[i], 0)
        both = known[:, None] * known[None, :]
        R_cc = (kernel(theta, x[c], x[c]) - U[c] @ U[c].T) * both
        R_cc = R_cc + jnp.diag(jnp.where(known, theta["noise"] ** 2, 1.0))
        r_ci = (kernel(theta, x[c], x[i][None])[:, 0] - U[c] @ U[i]) * known
        b = jnp.linalg.solve(R_cc, r_ci)
        own = left_over(theta, U[i]) + theta["noise"] ** 2
        return b, own - b @ r_ci

    return jax.lax.map(one, jnp.arange(len(x)), batch_size=256)


near = choose(theta, x)
U = patterns(theta, x)
b, d = listen(theta, x, U, near)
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

We never form $\tilde{\mat{R}}^{-1}$ either. It is enough to apply $\mat{D}^{-1/2} (\mat{I} - \mat{B})$, which is one look at the neighbours for each reading.

```python
# user
# D^(−1/2) (I − B) g: what the neighbours don't know, in units of its own error bar
# (N, P) → (N, P)
def surprise(b, d, near, g):
    heard = jnp.where((near >= 0)[:, :, None], g[near], 0.0)
    return (g - jnp.einsum("nm,nmp->np", b, heard)) / jnp.sqrt(d)[:, None]


# user
# C = I + Uᵀ R̃⁻¹ U and â = C⁻¹ Uᵀ R̃⁻¹ y
# → (M, M), (M,)
def strengths(b, d, near, U, y):
    V = surprise(b, d, near, U)
    z = surprise(b, d, near, y[:, None])[:, 0]
    C = jnp.eye(U.shape[1]) + V.T @ V
    L_C = jnp.linalg.cholesky(C)
    return L_C, jax.scipy.linalg.cho_solve((L_C, True), V.T @ z)


L_C, a_hat = strengths(b, d, near, U, y)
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
# user
# μ_* = u_*ᵀ â + b_*ᵀ (y_c − U_c â)
# v_* = r_** − b_*ᵀ r_c* + h_*ᵀ C⁻¹ h_*, with h_* = u_* − U_cᵀ b_*
# (P, 2) → (P,), (P,)
def predict(theta, there):
    left = y - U @ a_hat
    own = left_over(theta, U) + theta["noise"] ** 2

    def one(place):
        u = patterns(theta, place[None])[0]
        r = kernel(theta, place[None], x)[0] - U @ u
        _, c = jax.lax.top_k(jnp.abs(r) / jnp.sqrt(own), m)
        R_cc = kernel(theta, x[c], x[c]) - U[c] @ U[c].T
        b = jnp.linalg.solve(R_cc + theta["noise"] ** 2 * jnp.eye(m), r[c])
        h = jax.scipy.linalg.solve_triangular(L_C, u - U[c].T @ b, lower=True)
        return u @ a_hat + b @ left[c], left_over(theta, u) - b @ r[c] + h @ h

    return jax.lax.map(one, there, batch_size=256)


# half a degree in both directions
# (P, 2)
lon, lat = jnp.meshgrid(jnp.arange(-61.75, -14, 0.5), jnp.arange(5.25, 32, 0.5))
there = jnp.stack([105.6 * (lon + 38), 111.2 * (lat - 18.5)], axis=-1).reshape(-1, 2)
best, var = predict(theta, there)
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
# log p̃(y; θ) = −½ (‖z‖² − ‖L_C⁻¹ Vᵀ z‖² + Σ log dᵢ + log|C| + N log 2π)
# → ()
def score(theta, near):
    U = patterns(theta, x)
    b, d = listen(theta, x, U, near)
    V = surprise(b, d, near, U)
    z = surprise(b, d, near, y[:, None])[:, 0]
    L_C = jnp.linalg.cholesky(jnp.eye(U.shape[1]) + V.T @ V)
    seen = jax.scipy.linalg.solve_triangular(L_C, V.T @ z, lower=True)
    logdet = jnp.sum(jnp.log(d)) + 2 * jnp.sum(jnp.log(jnp.diag(L_C)))
    return -0.5 * (z @ z - seen @ seen + logdet + len(y) * jnp.log(2 * jnp.pi))


# the neighbours stay where they are while the settings move
value, slopes = jax.value_and_grad(score)(theta, near)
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
| 96 | 0 | 9,216 | 805 | 0.130 | 0.173 |
| 400 | 0 | 160,000 | 346 | 0.075 | 0.052 |
| 0 | 10 | 333 | 26 | 0.036 | 0.159 |
| 0 | 20 | 2,667 | 9.0 | 0.023 | 0.192 |
| 0 | 40 | 21,333 | 2.5 | 0.017 | 0.158 |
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

| Setting | Symbol | First guess | Best value, whole day | Unit |
|:--|:--|--:|--:|:--|
| Size of the plume | $\sigma_1$ | 0.65 | ▢▢ | log |
| Reach of the plume | $\ell_1$ | 800 | ▢▢ | km |
| Size of the streaks | $\sigma_2$ | 0.15 | ▢▢ | log |
| Reach of the streaks, east and north | $\gvect{\ell}_2$ | 140, 60 | ▢▢, ▢▢ | km |
| Noise | $\sigma_\varepsilon$ | 0.09 | ▢▢ | log |
| Score | | | ▢▢ | nats |

(gp-fullscale-test)=
### Running example: Hide a whole pass

So far we have compared with the true kernel, and not with the true dust. For the second one we have to hide readings. And we should hide them like the satellite does: not single cells, but a strip from north to south, as wide as the real gap, through a part of the cloud that was seen. Then we predict it from the rest, and move the strip.

::::{figure}
:label: fig-gp-fullscale-hidden

:::{anywidget} figures/fullscale.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Filler: the typical error in a hidden strip against the distance to the nearest reading that is left, for only neighbours, only inducing places and both"
}
:::

**FILLER.** The error in a hidden strip, against the distance to the nearest reading that is left.
::::

| In the hidden strips, all 27,505 readings | Typical error, log | Inside two error bars |
|:--|--:|--:|
| The mean of the day | ▢▢ | — |
| A straight line between the two edges | ▢▢ | — |
| Only inducing places | ▢▢ | ▢▢ % |
| Only neighbours, for the same work | ▢▢ | ▢▢ % |
| Both | ▢▢ | ▢▢ % |

(gp-fullscale-cost)=
## What it costs

| For the whole day, $N = 27{,}505$ | True kernel | $m = 20$ | $M = 96$ | $M = 96$, $m = 10$ |
|:--|--:|--:|--:|--:|
| Numbers to keep, per reading | 27,505 | 21 | 97 | 107 |
| Memory | 6.1 GB | 5 MB | 21 MB | 24 MB |
| Time to choose the neighbours | — | ▢▢ | — | ▢▢ |
| Time for one score with its slopes | too large to run here | ▢▢ | ▢▢ | ▢▢ |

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
  "alt": "Filler: seconds for one score against the number of readings, for the true kernel, for only neighbours, and for both with and without a search tree"
}
:::

**FILLER.** The time for one score. We want to see from which size on the search takes more time than everything else.
::::

(gp-fullscale-build)=
## What has to be built

None of our libraries can do this today. Apart from the kernel, all of the code on this page is written by hand. The pieces are planned already, and they build on each other:

| Piece | Where | Issue |
|:--|:--|:--|
| Choose neighbours by correlation, with or without inducing places ([Step 2](#gp-fullscale-step-2)) | gaussx | [gaussx#828](https://github.com/jejjohnson/gaussx/issues/828) |
| Weights and variances of the neighbours, as a sparse precision (this is [9.3](#gp-vecchia)) | gaussx | [gaussx#829](https://github.com/jejjohnson/gaussx/issues/829) |
| The same for the remainder, and the sum of the two parts with its solve and determinant ([Steps 3, 4 and 6](#gp-fullscale-step-3)) | gaussx | [gaussx#830](https://github.com/jejjohnson/gaussx/issues/830) |
| The map and its error bar ([Step 5](#gp-fullscale-step-5)) | gaussx | no issue yet, #830 leaves it out |
| A prior that takes a kernel, $\mat{Z}$ and the neighbours, and a function that chooses them again | pyrox-gp | [pyrox#354](https://github.com/jejjohnson/pyrox/issues/354) |

gaussx already has the other half: `LowRankUpdate` and `woodbury_solve` for [Step 4](#gp-fullscale-step-4), and `SparseOperator` for $\tilde{\mat{R}}^{-1}$.

:::{dropdown} Sketch: how it could look

The names are from the issues above, and `predict` is new. None of them exist yet.

```python
# Shapes: N = 3,068 readings; M = 96 inducing places; m = 10 neighbours

# proposed (gaussx#828)
# c(i): the m earlier readings with the largest ρᵢⱼ
# → (N, m)
near = gx.vecchia_neighbors(x, kernel, num_neighbors=10, Z=Z)
# proposed (pyrox#354)
# Ã = U Uᵀ + R̃
prior = px.VIFGPPrior(kernel=kernel, X=x, Z=Z, neighbors=near)
# proposed (gaussx#830)
# log|Ã| = Σ log dᵢ + log|C|
# → ()
logdet = gx.vif_logdet(kernel, x, Z, near, nugget=noise_var)
# proposed (no issue yet)
# μ̃_*, ṽ_*
# → (P,), (P,)
best, var = prior.predict(there, y, noise_var)
# proposed (pyrox#354)
# c(i) again, for the settings of now
prior = px.refresh_neighbors(prior, num_neighbors=10)
```
:::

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

The second lesson is about checking. All priors of this chapter are wrong somewhere, and the score only looks where the readings are. So compare with the true kernel on a small patch, and do it at the places where you will use the map.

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

The method is from @gyger2026, with code in the GPBoost library. The readings are from the [NOAA climate data record of AVHRR aerosol optical thickness](https://doi.org/10.7289/V5BZ642P).
