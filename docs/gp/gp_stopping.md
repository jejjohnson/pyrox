---
title: "8.6 · Stopping early: the solver's error as uncertainty"
subtitle: "Gaussian processes · products instead of factors"
short_title: "8.6 Stopping early"
description: "A storm in the North Atlantic, 9,826 wave heights from nine satellites, and a ship that cannot wait until the solver is done. How to stop after a few steps and still give an error bar that is honest, what the solver already knows about the work that it did not do, and how to choose the steps."
label: "gp-stopping"
date: "2026-12-25"
keywords: ["Gaussian processes", "conjugate gradients", "early stopping", "computational uncertainty", "computation-aware", "BayesCG", "probabilistic numerics", "significant wave height", "gaussx"]
---

+++ {"part": "abstract"}

An iterative solver can be stopped at any time, and then the map is not finished. The usual error bar doesn't know this. It tells us what the data left open, and it says nothing about the work that we did not do. But the solver knows quite well which part of the problem it has looked at. If we use only this part, we get an error bar that starts at the prior, shrinks with every step, and arrives at the usual one when we are done. It costs almost nothing extra. We use it for a map of the waves in an Atlantic storm, and then we test it on satellites that we hid. In the end, if we are in a hurry, the simplest member of the family wins: fewer readings, solved to the end.

+++

(gp-stopping-problem)=
## The problem

In [8.1](#gp-cg) we replaced the factor of a big matrix by a solver that only multiplies. It starts with a guess, looks at what is left, and corrects. We let it run until the residual was so small that nobody would notice the difference.

But what if we can't wait that long? This is quite common. A weather centre stops its solver after a fixed number of steps, because the forecast has to leave on time. The map we get is then somewhere between the prior and the right answer. How far it is from the right answer we don't know, and the error bar that we print next to it doesn't tell.

### Running example: The waves on the way to Brest

On the night to 2 November 2023, storm Ciarán crossed Brittany [@keates2024]. At noon a ship is on its way from North America to Brest, and it wants to know how high the waves are on the route **now**. There is a second area with very high waves, right in the middle of the way.

Nine satellites with a radar altimeter crossed this part of the ocean in the last 24 hours. Each of them measures the {term}`significant wave height <Significant wave height>` directly below, about every 7 km [@cmems_waves]. So we have a lot of readings on a few thin lines, and we want a map.

::::{figure}
:label: fig-gp-stopping-data

:::{anywidget} figures/stopping.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the North Atlantic from 40 to 0 degrees west and 40 to 62 degrees north. About forty satellite tracks cross it, coloured by wave height. Most are 4 to 7 m, with a dark spot of up to 14 m near 50 north, 27 west, just north of the dashed route of the ship, and a second one next to Brittany"
}
:::

The real readings. Two satellites crossed the high waves in the middle. Look at how few lines are left when we only take the last three hours.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings in 24 hours | $N$ | 9,826 | — |
| Places on the map, every half degree of sea | $G$ | 3,186 | — |
| Lowest and highest reading | | 0.6, 14.2 | m |
| Mean of the readings | $m$ | 6.2 | m |

To be fair: 9,826 readings are not too many. Their matrix has 772 MB, and we can still factor it. We take this size on purpose, because we need the finished answer to check the unfinished one. With a million readings the same matrix would have 8 TB, and nobody could tell us how far off we are.

:::{dropdown} Code: download the waves

```python
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np

jax.config.update("jax_enable_x64", True)

STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-05"
FOLDER = (
    "native/WAVE_GLO_PHY_SWH_L3_NRT_014_001/"
    "cmems_obs-wave_glo_phy-swh_nrt_{}-l3_PT1S_202211/2023/11/"
)
SATELLITES = ("al", "c2", "cfo", "h2b", "h2c", "j3", "s3a", "s3b", "s6a")
# the map is for noon UTC on 2 November 2023
NOON = (np.datetime64("2023-11-02T12") - np.datetime64("2000-01-01")).astype(float)


# user
# address → bytes
def read(address: str) -> bytes:
    with urllib.request.urlopen(address) as answer:
        return answer.read()


# user
# the three-hour files of one satellite, 1 November 12:00 to 2 November 12:00
def files(satellite: str) -> list[str]:
    listing = read(f"{STORE}?list-type=2&prefix={FOLDER.format(satellite)}").decode()
    span = r"_20231101T(?:12|15|18|21)0000_|_20231102T(?:00|03|06|09)0000_2023"
    return [k for k in re.findall(r"<Key>(.*?)</Key>", listing) if re.search(span, k)]


# user
# hours before noon, latitude, longitude, wave height (m)
# → (reading, 4)
def table(raw: bytes) -> np.ndarray:
    with netCDF4.Dataset("memory", memory=raw) as nc:
        names = ("time", "latitude", "longitude", "VAVH")
        columns = [np.ma.filled(nc[n][:].astype(float), np.nan) for n in names]
    columns[0] = columns[0] / 3600 - NOON
    columns[2] = (columns[2] + 180) % 360 - 180
    return np.stack(columns, axis=1)


with ThreadPoolExecutor(16) as pool:
    keys = [key for some in pool.map(files, SATELLITES) for key in some]
    raws = list(pool.map(lambda key: read(f"{STORE}/{key}"), keys))
readings = np.concatenate([table(raw) for raw in raws])
hour, lat, lon, height = readings.T
inside = (hour > -24) & (hour <= 0) & (lat > 40) & (lat < 62) & (lon > -40) & (lon < 0)
readings = readings[inside & np.isfinite(height)]
print(len(readings), readings[:, 3].max())  # 9826 readings, up to 14.2 m
```
:::

(gp-stopping-idea)=
## The idea

**ELI5: the half-read book.** Somebody asks you who the murderer is, and you have read half of the book. You can give your best guess. But if you say it with the same confidence as somebody who has finished the book, then you are not honest. The book has an answer, all the clues are printed, and you own them all. You just did not read them yet. So there are two reasons to be unsure: the author did not tell everything, and you did not read everything. The first one you can't change. The second one gets smaller with every page.

For a Gaussian process it is the same. The usual error bar is for the reader who has finished. It is large where no satellite came by. We want to add the second part, which is large where our solver did not look yet:

$$
\text{total variance} = \underbrace{\text{what the data left open}}_{\text{the usual one}} + \underbrace{\text{what our stopping left open}}_{\text{goes to zero}}
$$ (gp-stopping-eq-words)

The idea is from @wenger2022, who call the two parts mathematical and computational uncertainty. The surprise is that the sum is easier to compute than either part.

:::{prf:algorithm} Stop early and say so
:label: gp-stopping-alg

**Input:** products with the covariance of the readings, the readings $\vect{y}$, and a budget.

1. Take a direction: the residual, or a single reading ([Step 5](#gp-stopping-step-5)).
2. Clean it from the earlier directions, and scale it ([Step 1](#gp-stopping-step-1)).
3. Improve the guess, and **subtract** from the prior variance what this direction explains ([Step 4](#gp-stopping-step-4)).
4. Stop when the time is over, or when the answer is good enough for the question ([Step 7](#gp-stopping-step-7)).

**Output:** a map, and an error bar that counts the data and the missing steps.
:::

(gp-stopping-model)=
## The model

:::{prf:assumption} The waves are a smooth Gaussian field in space and time
:label: gp-stopping-a1
:enumerator: A1

Let's assume that the wave height at place and time $\vect{x}$ is a mean $m$ plus a random part $f$, both in m:

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{3} r \right) \exp\left( -\sqrt{3} r \right), \qquad r^2 = \frac{d^2}{\ell^2} + \frac{(t - t')^2}{\tau^2}
$$ (gp-stopping-eq-kernel)

where $d$ is the distance in km, $t - t'$ the difference in hours, $\sigma_f$ the typical size of the bumps, $\ell$ their reach and $\tau$ their memory.
:::

:::{aside}
**A1 breaks** in a storm, more than anywhere else. It moves, so the waves of six hours ago belong to another place. And waves are never below zero, which a Gaussian doesn't know.
:::

:::{prf:assumption} Each reading has its own noise
:label: gp-stopping-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-stopping-eq-reading)

where the readings $\vect{y} \in \mathbb{R}^{N}$ have the mean taken off.
:::

:::{aside}
**A2 breaks** if one satellite always reads a bit higher than the others. Give each one an offset of its own.
:::

As in [8.1](#gp-cg), the covariance of the readings is $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I} \in \mathbb{R}^{N \times N}$, and $\vect{k}_* \in \mathbb{R}^{N}$ is the covariance of a new place $\vect{x}_*$ with the readings. The finished answer is

$$
\mu_* = \vect{k}_*^\top \mat{A}^{-1} \vect{y}
$$

$$
\sigma_*^2 = \sigma_f^2 - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*
$$ (gp-stopping-eq-exact)

The four settings come from other days, so that the storm can't help us. We took noon on the 16th of each of the twelve months before, and looked for the settings with the highest score on all of them together, with every third reading. One set for the whole year doesn't fit if it is in metres, because in August the waves are small, and so are their differences. So $\sigma_f$ and $\sigma_\varepsilon$ are shares of the mean height $m$ of the day. This is worth 2,035 nats.

| Setting | Symbol | Best value | On the day of the storm |
|:--|:--|--:|--:|
| Size of the bumps | $\sigma_f$ | 28 % of the mean height | 1.75 m |
| Reach | $\ell$ | 199 km | 199 km |
| Memory | $\tau$ | 14.4 hours | 14.4 hours |
| Noise | $\sigma_\varepsilon$ | 2.4 % of the mean height | 0.15 m |

With them the condition number of $\mat{A}$ is 54,000, because the readings are so close to each other on each line. So this is not an easy one for the solver.

:::{dropdown} Code: the model

```python
import kernellib as kl

# Shapes: N = 9,826 readings, G = 44 × 80 = 3,520 places with land, J steps
# the mean height of the day, m
level = readings[:, 3].mean()
# size and noise in m, reach in km, memory in hours
theta = {
    "size": 0.281 * level,
    "reach": 198.6,
    "memory": 14.4,
    "noise": 0.0236 * level,
}


# user
# (hour, lat, lon) → (t/τ, x/ℓ) with x ∈ ℝ³ the place on the globe, km
# (n, 3) → (n, 4)
def scaled(hour, lat, lon):
    lat, lon = jnp.radians(lat), jnp.radians(lon)
    up = jnp.sin(lat)
    out, side = jnp.cos(lat) * jnp.cos(lon), jnp.cos(lat) * jnp.sin(lon)
    place = 6371.0 / theta["reach"] * jnp.stack([out, side, up], axis=-1)
    return jnp.concatenate([hour[:, None] / theta["memory"], place], axis=-1)


where = scaled(*jnp.asarray(readings[:, :3]).T)
# height minus the mean of the readings, m
# (N,)
y = jnp.asarray(readings[:, 3] - level)

# the map: every half degree, at noon
# (G,)
grid_lat, grid_lon = (
    axis.ravel()
    for axis in jnp.meshgrid(
        jnp.arange(40.25, 62, 0.5), jnp.arange(-39.75, 0, 0.5), indexing="ij"
    )
)
grid = scaled(jnp.zeros_like(grid_lat), grid_lat, grid_lon)

# today (kernellib)
# k(r) = σ_f² (1 + √3 r) exp(−√3 r)
kernel = kl.Matern(variance=theta["size"] ** 2, lengthscale=1.0, nu=1.5)
# A = K_XX + σ_ε² I
# (N, N)
A = kernel(where, where) + theta["noise"] ** 2 * jnp.eye(len(y))
# K_*X: every place with every reading
# (G, N)
K_cross = kernel(grid, where)
```
:::

(gp-stopping-step-1)=
### Step 1: What the solver has seen after a few steps

Uses [the solver of 8.1](#gp-cg-step-2).

We start with what we already have. After $j$ steps, conjugate gradients has used the directions $\vect{s}_1, \dots, \vect{s}_j$, which we stack as columns in $\mat{S}_j \in \mathbb{R}^{N \times j}$. Its weights $\vect{v}_j$ are the best ones that can be built from these directions, and this means

$$
\vect{v}_j = \mat{C}_j \vect{y}
$$

$$
\mat{C}_j = \mat{S}_j \left( \mat{S}_j^\top \mat{A} \mat{S}_j \right)^{-1} \mat{S}_j^\top
$$ (gp-stopping-eq-c)

So the solver replaced $\mat{A}^{-1}$ by $\mat{C}_j$, a matrix of rank $j$. When $j = N$ the two are the same.

Now we look at the right side, from the back. The readings only enter through $\mat{S}_j^\top \vect{y}$. These are $j$ numbers, and each one is a weighted sum of the readings:

$$
\vect{s}_i^\top \vect{y} = \sum_{n=1}^{N} s_{in} y_n
$$ (gp-stopping-eq-sum)

The solver never uses anything else. We own 9,826 readings, but after ten steps the solver has read **ten numbers**.

(gp-stopping-step-2)=
### Step 2: Condition on what it has seen

Uses [A1](#gp-stopping-a1), [A2](#gp-stopping-a2) and [Step 1](#gp-stopping-step-1).

If ten numbers are all we have used, then let's take them as our data. A weighted sum of Gaussian readings is again a Gaussian reading, as we saw in [3.2](#gp-linear) with the pixels of the microwave satellite. We need two covariances:

$$
\operatorname{Cov}[\mat{S}_j^\top \vect{y}] = \mat{S}_j^\top \mat{A} \mat{S}_j
$$

$$
\operatorname{Cov}[f(\vect{x}_*), \mat{S}_j^\top \vect{y}] = \vect{k}_*^\top \mat{S}_j
$$ (gp-stopping-eq-cov)

And then conditioning gives us a mean and a variance, exactly as always:

$$
\mu_j(\vect{x}_*) = \vect{k}_*^\top \mat{C}_j \vect{y}
$$

$$
\sigma_j^2(\vect{x}_*) = \sigma_f^2 - \vect{k}_*^\top \mat{C}_j \vect{k}_*
$$ (gp-stopping-eq-total)

The mean is the one that conjugate gradients gives us anyway. So the guess of a solver that was stopped is not an approximate answer to our problem, it is the **exact** answer to a smaller one: what do we know if we only have these $j$ sums? And with the exact answer comes the variance that belongs to it.

:::{prf:assumption} The directions are chosen without looking at the readings
:label: gp-stopping-a3
:enumerator: A3

In [Eq. %s](#gp-stopping-eq-cov) the matrix $\mat{S}_j$ is fixed before we see $\vect{y}$.
:::

:::{aside}
**A3 breaks** for conjugate gradients, because its first direction is $\vect{y}$ itself. The bar is still useful, but it is too careful. See [Step 5](#gp-stopping-step-5), and the box there for what remains true.
:::

(gp-stopping-step-3)=
### Step 3: Two reasons to be unsure

Uses [Eq. %s](#gp-stopping-eq-total).

We add and subtract the finished variance from [Eq. %s](#gp-stopping-eq-exact), so we will have:

:::{important} The total variance has two parts
$$
\sigma_j^2(\vect{x}_*) = \underbrace{\sigma_f^2 - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*}_{\text{from the data}} + \underbrace{\vect{k}_*^\top \left( \mat{A}^{-1} - \mat{C}_j \right) \vect{k}_*}_{\text{from stopping}}
$$ (gp-stopping-eq-split)

The second part is never negative, it never grows with a new step, and it is zero when all directions are used.
:::

Why is it never negative? Knowing only some sums of the readings can't be better than knowing all the readings. And one more sum can't make us less sure.

The second part also has a direct meaning. It is the variance of the error that we made by stopping:

$$
\operatorname{Var}[\mu_* - \mu_j(\vect{x}_*)] = \vect{k}_*^\top \left( \mat{A}^{-1} - \mat{C}_j \right) \vect{k}_*
$$ (gp-stopping-eq-gap)

This follows from $\mu_* - \mu_j = \vect{k}_*^\top (\mat{A}^{-1} - \mat{C}_j) \vect{y}$ and $\operatorname{Cov}[\vect{y}] = \mat{A}$, if you use that $\mat{C}_j \mat{A} \mat{C}_j = \mat{C}_j$.

Let's look at it on a single line. One satellite crossed the high waves on its way, and we take only 16 of its readings, so that we can see each one.

::::{figure}
:label: fig-gp-stopping-one

:::{anywidget} figures/stopping.mjs
:css: figures/start.css

{
  "figure": "one",
  "alt": "Wave height along 2,800 km of one satellite pass, with sixteen readings that rise from 4 to 12 m and fall again. A blue curve is the guess after some steps, with a narrow blue band for the data and a wide orange band for the missing steps. The dashed curve is the finished answer"
}
:::

The blue band is what we would print if we forget that we stopped, and the orange band is what we should print. The dashed line is the finished answer. Drag the steps from left to right, and then try it with one reading at a time.
::::

After one step the guess is off by up to 1.4 m, at 1,720 km. The blue band says ± 0.9 m there, and the orange one ± 3.2 m. After that the solver is quick, because 16 readings with this much space between them are easy for it.

One reading at a time looks different. With the first five readings the guess misses the high waves completely, and it is off by 5 m, where the orange band says ± 3 m. The blue band says ± 1.2 m. So the orange one is much better, but it is still too narrow. This is not the fault of the solver. The model expects differences of 1.75 m, and 12 m waves in the middle of 6 m waves are a surprise for it, even if all the work is done.

:::{admonition} We have seen this formula before
:class: tip dropdown

The [caches of 8.3](#gp-caches) use a few Lanczos steps to get $\mat{A}^{-1} \approx \mat{Q}_J \mat{T}_J^{-1} \mat{Q}_J^\top$. If Lanczos starts from $\vect{y}$, this is the same matrix as our $\mat{C}_J$, only with another basis. There the difference to $\mat{A}^{-1}$ is an error, and we take enough steps to get rid of it. Here we keep it, and read it as a part of the answer.
:::

(gp-stopping-step-4)=
### Step 4: It costs almost nothing

Uses [Eq. %s](#gp-stopping-eq-total).

It looks like we need the inverse of $\mat{S}_j^\top \mat{A} \mat{S}_j$. But the directions of conjugate gradients don't disturb each other: $\vect{s}_i^\top \mat{A} \vect{s}_{i'} = 0$ for two different steps. So this matrix is diagonal, and if we also scale each direction to $\vect{s}_i^\top \mat{A} \vect{s}_i = 1$ it is the identity. What remains is a sum:

$$
\mu_j(\vect{x}_*) = \sum_{i=1}^{j} \left( \vect{k}_*^\top \vect{s}_i \right) \left( \vect{s}_i^\top \vect{y} \right)
$$

$$
\sigma_j^2(\vect{x}_*) = \sigma_f^2 - \sum_{i=1}^{j} \left( \vect{k}_*^\top \vect{s}_i \right)^2
$$ (gp-stopping-eq-steps)

As seen above, both need the same number $\vect{k}_*^\top \vect{s}_i$ for each place and step. So once we have the mean, the variance is one more square and one more subtraction. We don't have to solve again for each place, which is what an error bar costs [with a finished solver](#gp-approx-solver).

There are two things to pay. We have to **keep** the directions, which conjugate gradients normally throws away: $N$ numbers for each step. And we have to clean each new direction from the old ones, because round-off slowly destroys that they don't disturb each other.

:::{dropdown} Code: conjugate gradients that keeps its directions

```python
# user
# CG that keeps its directions, each scaled so that sᵀ A s = 1
# (N,) → (N, J)
def directions(product, y, steps):
    def step(state, j):
        r, s, kept = state
        As = product(s)
        s_unit = s / jnp.sqrt(s @ As)
        kept = kept.at[:, j].set(s_unit)
        # r ← y − A v, cleaned from round-off: r ← r − A S (Sᵀ r)
        r_new = r - (r @ r) / (s @ As) * As
        r_new = r_new - product(kept @ (kept.T @ r_new))
        s_new = r_new + (r_new @ r_new) / (r @ r) * s
        return (r_new, s_new, kept), None

    start = (y, y, jnp.zeros((len(y), steps)))
    (_, _, kept), _ = jax.lax.scan(step, start, jnp.arange(steps))
    return kept


S = directions(lambda s: A @ s, y, 60)
```
:::

:::{dropdown} Code: the map and its two error bars, after every step

```python
# K_*X S, the only thing the map needs from the solver
# (G, J)
seen = K_cross @ S
# μ_j = K_*X S_j S_jᵀ y, after 1, 2, …, J steps
# (G, J)
means = jnp.cumsum(seen * (S.T @ y), axis=1)
# total variance: σ_f² − Σᵢ (k_*ᵀ sᵢ)²
# (G, J)
totals = theta["size"] ** 2 - jnp.cumsum(seen**2, axis=1)

# for checking only: the exact answer, which needs the factor
# (N, N)
L = jnp.linalg.cholesky(A)
# (N, G)
half = jax.scipy.linalg.solve_triangular(L, K_cross.T, lower=True)
exact = half.T @ jax.scipy.linalg.solve_triangular(L, y, lower=True)
# the share that comes from the data, and the share from stopping early
# (G,), (G, J)
from_data = theta["size"] ** 2 - jnp.sum(half**2, axis=0)
from_work = totals - from_data[:, None]
```
:::

::::{figure}
:label: fig-gp-stopping-maps

:::{anywidget} figures/stopping.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A map of wave height at noon after a chosen number of steps. After ten steps there are two dark areas, one with waves above 12 m in the middle of the Atlantic and one in front of Brittany and in the Channel. In the finished map the first one is lower, and most of the second one is gone. Other views show the error bar from stopping, which shrinks with the steps, and the total one"
}
:::

After ten steps there are high waves in places where the finished map is calm. Switch between the two, and look west of Scotland and in front of Brittany, where our ship wants to go.
::::

The sea west of Scotland is a good example of what can go wrong. At 58° N, 7° W the guess after ten steps is 6.6 m, and the finished map says 3.7 m. The usual error bar is 0.08 m, because a satellite came by just before noon. So we would be wrong by more than thirty error bars, at one of the places that we know best. The total error bar is 1.49 m, and then it is less than two.

(gp-stopping-step-5)=
### Step 5: Which directions?

Uses [Step 2](#gp-stopping-step-2) and [A3](#gp-stopping-a3).

Nothing in Step 2 asked where the directions come from. So we can choose them, and each choice is a method that we already know:

| Direction | What the solver reads | Also known as |
|:--|:--|:--|
| The residual | one sum over all readings | conjugate gradients, [8.1](#gp-cg-step-3) |
| A one at a single reading, zeros elsewhere | one reading | a Cholesky factor that was stopped, or simply **using fewer readings** |
| The kernel around a chosen place | the readings near this place | close to [inducing points](#gp-approx-simpler) |

The second row deserves a second look. If we take one reading at a time then $\mat{C}_j$ only knows these $j$ readings, and [Eq. %s](#gp-stopping-eq-total) is the exact answer for a smaller data set. Everybody who ever thinned a satellite track before the analysis did this. The error bar was then honest, and part of it came from stopping early, whether they called it like that or not.

So which one is best? We have the finished answer, so we can compare how far the guess is really off with what the bar says.

::::{figure}
:label: fig-gp-stopping-split

:::{anywidget} figures/stopping.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "Four curves against the number of steps, on a logarithmic axis. For conjugate gradients the error of the guess stays between 0.5 and 1 m for 50 steps and then falls to 1 cm after 200, while the bar from stopping falls slowly to half a metre. For one reading at a time both fall slowly and stay close together"
}
:::

Compare the black line (what is true) with the orange one (what we say). For one reading at a time they go together. For conjugate gradients the black one falls away.
::::

| Directions | Products with $\mat{A}$ | Guess is off by, m | Bar from stopping, m | Total bar, m |
|:--|--:|--:|--:|--:|
| 10 whole-map steps | 10 | 1.03 | 1.33 | 1.65 |
| 40 whole-map steps | 40 | 0.66 | 1.09 | 1.46 |
| 100 whole-map steps | 100 | 0.19 | 0.82 | 1.27 |
| 200 whole-map steps | 200 | 0.01 | 0.56 | 1.12 |
| 100 readings, one at a time | 0 | 0.60 | 0.87 | 1.31 |
| 300 readings, one at a time | 0 | 0.44 | 0.42 | 1.06 |
| 1,000 readings, one at a time | 0 | 0.13 | 0.13 | 0.98 |
| 300 readings, then 10 whole-map steps | 10 | 0.26 | 0.41 | 1.05 |
| 300 readings, then 40 whole-map steps | 40 | 0.06 | 0.38 | 1.05 |
| All | — | 0 | 0 | 0.97 |

There are three things to see here:

- **Conjugate gradients is fast at the end, and its bar is too careful.** After 200 steps the guess is right to 1 cm, and the bar still says 0.56 m. This is [A3](#gp-stopping-a3). The solver aims at these readings, but the bar has to hold for any readings that could have come from the same satellites. For most of them, these 200 directions would not have been good ones.
- **Single readings are slow, and their bar is about right.** They are chosen from the places alone, so A3 holds. The bar is a bit too wide after 100 readings and too narrow after 500 (0.27 m, where the guess is 0.41 m off), but it follows what is true. With 300 readings the finished map is inside two bars for 94 % of the sea. For a Gaussian we would expect 95 %.
- **Do both.** A reading costs one column of $\mat{A}$ and no product. So we start with some hundred of them, which makes the bar small everywhere, and then a few whole-map steps get the guess right. This is the preconditioner of [8.1](#gp-cg-step-4) in another role.

:::{admonition} A preconditioner alone does not help the bar
:class: warning

With the preconditioner of 8.1, the guess is good after a handful of steps. But the bar only counts the directions that are in $\mat{S}_j$, and after ten steps these are ten. So put the readings of the preconditioner into $\mat{S}_j$ too, as we do in the last rows of the table.
:::

:::{dropdown} What is still true when the directions depend on the readings

With conjugate gradients [Eq. %s](#gp-stopping-eq-total) is no longer the variance of a posterior in the strict sense. But there is a second way to read it, which doesn't need A3 [@wenger2022]. Take any function $g$ that the kernel $k + \sigma_\varepsilon^2 \delta$ can make (that is, the waves with their noise), and let $\Vert g \Vert$ be its size in the space of this kernel. If the readings are $y_n = g(\vect{x}_n)$, then for every new place

$$
\left\vert g(\vect{x}_*) - \mu_j(\vect{x}_*) \right\vert \le \Vert g \Vert \sqrt{\sigma_j^2(\vect{x}_*) + \sigma_\varepsilon^2}
$$ (gp-stopping-eq-worst)

This is a worst case. It holds for every $\mat{S}_j$, however we found it. So for conjugate gradients the bar tells how wrong we could be at most, up to the size of the function, and not how wrong we typically are.
:::

:::{dropdown} Code: some readings first, then the residual

```python
# user
# first some readings one at a time, then the residual
# (N,) → (N, R + J)
def readings_then_steps(A, y, readings, steps):
    def add(state, j):
        r, left, S, AS = state
        # the reading we know least about, or the residual
        s = jnp.where(j < readings, jax.nn.one_hot(jnp.argmax(left), len(y)), r)
        # s ← s − S (A S)ᵀ s, twice against round-off, then sᵀ A s = 1
        s = s - S @ (AS.T @ s)
        s = s - S @ (AS.T @ s)
        As = A @ s
        size = jnp.sqrt(s @ As)
        s, As = s / size, As / size
        S, AS = S.at[:, j].set(s), AS.at[:, j].set(As)
        return (r - As * (s @ y), left - As**2, S, AS), None

    empty = jnp.zeros((len(y), readings + steps))
    start = (y, jnp.diag(A), empty, empty)
    (_, _, S, _), _ = jax.lax.scan(add, start, jnp.arange(readings + steps))
    return S


S_both = readings_then_steps(A, y, readings=100, steps=10)
mean = K_cross @ S_both @ (S_both.T @ y)
bar = jnp.sqrt(theta["size"] ** 2 - jnp.sum((K_cross @ S_both) ** 2, axis=1))
```

`partial_inverse` needs one column of $\mat{A}$ for a reading, and one product for a step. If you can't store $\mat{A}$, give it two functions, `diagonal` and `column`, and the readings never multiply at all.
:::

(gp-stopping-step-6)=
### Step 6: Ask the solver itself

Uses [Step 1](#gp-stopping-step-1).

There is an older way to get an error bar from a solver, and gaussx has it already. {term}`BayesCG <BayesCG>` [@cockayne2019] treats the **weights** $\vect{v} = \mat{A}^{-1} \vect{y}$ as unknown. It starts with a prior for them, and each step is a measurement:

$$
\vect{v} \sim \mathcal{N}(\vect{0}, \gmat{\Sigma}_0)
$$

$$
\mat{S}_j^\top \mat{A} \vect{v} = \mat{S}_j^\top \vect{y}
$$ (gp-stopping-eq-bayescg)

Everything depends on the prior $\gmat{\Sigma}_0$. Our model already says what it is. If $\vect{y} \sim \mathcal{N}(\vect{0}, \mat{A})$, then

$$
\gmat{\Sigma}_0 = \mat{A}^{-1} \mat{A} \mat{A}^{-1} = \mat{A}^{-1}
$$ (gp-stopping-eq-prior)

With this prior, the covariance of the weights after $j$ steps is $\mat{A}^{-1} - \mat{C}_j$, and if we multiply it with $\vect{k}_*$ from both sides we get the second part of [Eq. %s](#gp-stopping-eq-split). So BayesCG and this page are the same thing, seen from the weights and from the map. The sum of the two parts has one big advantage: the $\mat{A}^{-1}$ cancels, and we never have to compute it.

But BayesCG alone has to compute something. So `BayesCGSolver` uses a trick by default, the Krylov prior of @reid2020. It runs a few **more** steps, 5 for example, and reports how much these would still have changed the weights.

:::{dropdown} Code: BayesCG, as it is in gaussx today

```python
import gaussx_infer as gi
import lineax as lx

operator = lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)
# today (gaussx-infer)
# v | 10 steps ~ 𝒩(v₁₀, V Vᵀ), with V the next 5 steps of the solver
# mean (N,), covariance (N, N) of rank 5
weights, info = gi.bayes_cg(operator, y, solver=gi.BayesCGSolver(max_steps=10, delay=5))
# the same map as above, and how far the next 5 steps would still move it
# (G,), (G,)
mean_10 = K_cross @ weights.mean
moved = jnp.sqrt(jnp.sum((K_cross @ weights.cov.U) ** 2, axis=1))
```
:::

This answers another question. It asks how far we still are from the end, for these readings, and it can only see as far as the extra steps. For our storm it does not work well: after 10 steps the next 5 would still move the map by 2.3 m, says BayesCG, and the guess is really off by 1.0 m. The next steps go back and forth, and BayesCG adds up their squares as if they all went their own way.

| | Total variance, this page | `BayesCGSolver` today |
|:--|:--|:--|
| Question | what could the waves be, from what we have read? | how far would the solver still go? |
| About | the map | the weights |
| Extra products with $\mat{A}$ | none | 5 |
| Counts all missing steps | yes | only the next 5 |
| Knows the usual error bar | yes, it is inside | no |

(gp-stopping-step-7)=
### Step 7: When to stop

Uses [Eq. %s](#gp-stopping-eq-split).

In 8.1 we stopped when the residual was small. Here this would not have been a good guide. Between step 3 and step 40 the residual only goes from 0.51 to 0.45, and nothing seems to happen, while high waves appear west of Scotland and go away again.

Now we have something better, because the total bar has the unit of our question. There are three rules, and they are for three different people.

**The clock decides.** We take the steps that fit into the time, and report the total bar. This is the ship. We never have to say sorry for the result, because the bar grows when we had less time.

**The question decides.** We stop when the bar is small enough for what we want to know. If the captain turns back at 9 m, we don't need to know if it is 5.1 or 5.3 m.

**The data decide.** At some point more work is a waste, because the data don't know more. If the part from stopping is a third of the part from the data, then the total bar is only 5 % too wide:

$$
\sqrt{\sigma_*^2 + \left( \frac{\sigma_*}{3} \right)^2} \approx 1.05 \, \sigma_*
$$ (gp-stopping-eq-third)

The last rule needs the two parts one by one, and we only know the sum. What we can do is watch the sum: if the last hundred readings hardly changed the bar, then the next hundred will not do much either.

::::{figure}
:label: fig-gp-stopping-route

:::{anywidget} figures/stopping.mjs
:css: figures/start.css

{
  "figure": "route",
  "alt": "Wave height along the 2,600 km of the ship's route after a chosen number of steps, with a blue band for the data and an orange band for stopping. The finished answer has a maximum of 10.7 m in the middle of the route. A dotted line marks 9 m"
}
:::

The way of the ship, from west to east. The dotted line is the 9 m of the captain. Change the steps, and see what we would tell them.
::::

After 40 steps, at 940 km from the start, we would tell the captain that waves above 9 m have a chance of 79 %. The finished answer is 41 %. If we count the missing work we say 62 %. This is still not right, and it can't be, because the guess itself is wrong. After 10 steps it is worse. Near Brest we say 60 % without and 57 % with the missing work, and the finished answer is 2 %. **An honest bar does not repair a bad guess.** It only moves us closer to "we don't know".

(gp-stopping-build)=
## In code

gaussx-infer does all of this with one function. `partial_inverse` gives us $\mat{C}_J$ in the form of its directions, and `predict_mean` and `predict_variance` take it in the place of a [cache of 8.3](#gp-caches). If there is still time after all, `extend_partial_inverse` goes on from where we stopped, and nothing is computed twice.

```python
# today (gaussx-infer)
# C_J = S Sᵀ from 300 readings and 10 steps
inverse = gi.partial_inverse(operator, y, readings=300, steps=10)
# μ_J, and the total variance σ_f² − diag(K_*X C_J K_X*)
# (G,), (G,)
mean = level + gi.predict_mean(inverse, K_cross)
prior = jnp.full(len(K_cross), theta["size"] ** 2)
bar = jnp.sqrt(gi.predict_variance(inverse, K_cross, prior))

# there is some time left: 30 more steps, on top of the first ones
inverse = gi.extend_partial_inverse(inverse, steps=30)
```

(gp-stopping-result)=
## What we get

Now we give all methods the same number of seconds. There are three ways to use them:

| | Guess | Error bar |
|:--|:--|:--|
| Stop and say nothing | after the steps that fit | the usual one, as if we were done |
| Stop and count it | the same, or readings first and then steps | the total one |
| Fewer readings | exact for the readings that fit | the usual one for these readings |

The last one is the one to beat. It is simple, everybody has it, and by [Step 5](#gp-stopping-step-5) it is honest too.

::::{figure}
:label: fig-gp-stopping-clock

:::{anywidget} figures/stopping.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Distance to the finished map against seconds of computing, on a logarithmic axis. The dots for fewer readings fall from 0.8 m at once to 4 cm after 1.4 seconds. The two curves with whole-map steps only start after about one second, and reach 1 cm after 2.6 and 4.6 seconds. The finished answer takes 5 seconds"
}
:::

The storm, on four cores. The curves with whole-map steps start late, because they need the whole matrix before the first step.
::::

So **fewer readings wins**. Every third reading, solved to the end, takes 0.7 seconds and is 7 cm away from the finished map, and its bar says 7 cm. After the same time the solver with all readings has not even started, because it is still computing the matrix. Only after two seconds or more do the readings with some steps get closer, and then we are not far from the 5 seconds of the finished answer.

In hindsight this is not a surprise. The readings are 7 km apart and the waves change over 200 km, so most of our readings tell us what their neighbour already said. And a bigger data set alone doesn't change it: if we scale our times to a million readings, then **one** product takes about two hours, and in this time we could factor more than 100,000 of them (a rough estimate from the storm, and only if they fit into the memory). The whole-map steps are worth it when a product is cheap, for example on [a grid](#gp-holes) or with [an FFT](#gp-fft), where a product with a million readings takes less than a second.

(gp-stopping-test)=
### Can we trust it?

There are two questions, and we should not mix them.

**Does the bar cover the missing work?** For this we compare with the finished answer, for the same model.

**Does the bar cover the real waves?** For this we hide one satellite completely, and predict what it saw. Then we do the same with the next one. We repeat it on twelve days, noon on the 2nd of each month from December 2022 to November 2023. This is a rule that doesn't look at the waves, so there are three calm days in it, with no wave above 5 m, and four days with waves above 10 m, and Ciarán is the last one. All together we have 104 cases and 113,046 hidden readings.

::::{figure}
:label: fig-gp-stopping-trust

:::{anywidget} figures/stopping.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "For each of nine satellites, how many of its hidden readings are inside the 95 % bar. After 40 steps the usual bar holds between 78 and 87 %, the total bar between 96 and 99 %, and every second reading, solved to the end, between 93 and 97 %"
}
:::

Each row is a satellite that we hid, on twelve days. The dark line is where we want to be. The purple dots are what we print if we forget that we stopped.
::::

| After about 2 seconds | Error, m | Inside the 95 % bar, usual | Inside the 95 % bar, total | Width of the bar, m |
|:--|--:|--:|--:|--:|
| 40 whole-map steps | 0.63 | 82 % | 97.5 % | 2.9 |
| 300 readings, then 10 steps | 0.51 | 93 % | 96 % | 2.0 |
| Every 2nd reading, solved to the end | 0.47 | — | 95.5 % | 1.8 |
| Every 20th reading (in 0.05 seconds) | 0.50 | — | 96 % | 2.0 |
| Finished, after 5 seconds | 0.47 | 95.4 % | — | 1.8 |
| Only the mean height | 1.38 | 95.5 % | — | 5.0 |

So here is what we learn from it:

- **If we stop and say nothing, we are too sure of ourselves.** After 40 steps the usual 95 % bar only holds 82 % of the readings of the satellite that it didn't see. In the worst case it was 56 %.
- **The total bar repairs this**, but for whole-map steps it is wider than it has to be, 2.9 m and not 1.8 m.
- **Fewer readings are as good as all of them.** With every second one the error is the same as with all, to the millimetre or two. Even every 20th reading, which takes 0.05 seconds, only costs 3 cm, and it beats 40 steps with everything.

The settings were fitted with every third reading on other days, and the finished bar holds 95.4 %. So the model is honest too, on average. On single days it isn't always: the worst case of the finished answer is 79 %.


(gp-stopping-cost)=
## What it costs

For $N$ readings, $G$ places and $J$ directions, of which $J_\text{p}$ need a product with the whole matrix (a single reading doesn't), and $M$ readings if we take fewer:

| | Factor | Stop early | Fewer readings |
|:--|--:|--:|--:|
| Solve | $N^3 / 3$ | $2 J_\text{p} N^2 + 4 N J^2$ | $M^3 / 3$ |
| Mean and bar on the map | $N^2 G$ | $2 N G J$ | $M^2 G$ |
| To keep | $N^2$ | $2 N J$ | $M^2$ |
| To keep, here, with $J = 310$ and $M = 3{,}276$ | 772 MB | 49 MB | 86 MB |
| Time, here | 5.0 s | 1.6 s | 0.7 s |
| Away from the finished map | — | 0.26 m | 0.07 m |

The memory is counted with 8 bytes per number, for $\mat{S}_J$ and $\mat{A} \mat{S}_J$, and the entries of $\mat{A}$ are computed when they are needed. In our test we did store $\mat{A}$, because it fits, and then a step takes less than 20 milliseconds and not almost a second.

The square of $N$ is still there. If this is too much, @wenger2024 use directions that are zero nearly everywhere, and get down to a cost that grows like $N$.

(gp-stopping-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-stopping-a1), one kernel for the whole ocean | a storm moves, and is rougher than the sea around it | a kernel that moves with the storm. The total bar covers the missing work, and never a wrong model |
| [A1](#gp-stopping-a1), Gaussian | small waves, where the bar goes below zero | the logarithm of the height |
| [A2](#gp-stopping-a2), independent noise | one satellite is always a bit too high | one offset for each, as a part of $\mat{A}$ |
| [A3](#gp-stopping-a3), directions without looking | conjugate gradients | read the bar as a worst case, or take single readings first |
| Known settings | the settings are fitted with a stopped solver | fit them on fewer readings and finish the solve there, as we did, or the score of @wenger2024 |

(gp-stopping-which)=
## Which one to use

| Your situation | Use |
|:--|:--|
| The factor fits in memory and in time | the factor, it is simpler and there is nothing to count |
| You can wait until the solver is done | [8.1](#gp-cg) for the mean, and [8.3](#gp-caches) for the bars |
| There is a deadline, and the data are dense | fewer readings, solved to the end. It is this page with less code |
| There is a deadline, and a product is cheap | `partial_inverse`, with some hundred readings first and then steps |
| You stopped a solver anyway | the total bar, it costs almost nothing |
| You only need a good mean, for a lot of readings | [8.5](#gp-sdd), which goes through random rows. It gives no bar for the missing work |
| You need whole maps and not bars | [8.2](#gp-pathwise), and remember that each sample has its own unfinished solve |

:::{dropdown} Against neighbours, and with learned directions

@wenger2024 learn the directions together with the settings of the kernel, instead of taking them from a solver. Is it worth it? We drew maps from a Matérn kernel and gave the methods 8,000 readings, either clustered along roads or along the tracks of a satellite. The score is the average log density of hidden readings, so higher is better:

| Method | Roads | Tracks | Time |
|:--|--:|--:|--:|
| the factor | 0.96 | 0.20 | 12 s |
| [neighbours](#gp-vecchia), 15 | 0.90 | 0.13 | 18 s |
| [low rank and neighbours](#gp-fullscale), 200 and 15 | 0.95 | 0.16 | 45 s |
| 256 steps, total bar | 0.23 | 0.14 | 12 s |
| 256 learned directions | 0.06 | 0.11 | 7 min |

The total bar is safe, but too wide: the 90 % bars hold 99.8 % of the hidden readings near the roads. The learned directions cost by far the most, and are the worst of all. So neighbours are the better choice for scattered readings, and pyrox has no estimator with learned directions.
:::

(gp-stopping-end)=
## What to take away

An iterative solver reads our data in small portions. When we stop it, we have not read everything, and this is a form of not knowing like any other. So we don't need a new theory for it. We condition on what we have read, and the variance that comes out counts both, what the data don't say and what we did not look at.

For conjugate gradients this bar is careful, much more than necessary at the end. With single readings it is close to what we see. And in all cases it starts at the prior and only shrinks, so a hurried answer looks like a hurried answer.

For our storm it was better to read fewer readings to the end than to read all of them halfway. But we only know this because both answers came with a bar that we could compare.

This closes chapter 8. We kept the model all the time, and we only changed how it is solved. In [chapter 9](#gp-lowrank) we go the other way, and make the model itself simpler.

::::{dropdown} Words and symbols on this page

:::{glossary}
Significant wave height
: The mean height of the highest third of the waves, from trough to crest. Single waves can be about twice as high.

BayesCG
: Conjugate gradients with a Gaussian for the weights that it has not found yet.

Computational uncertainty
: The part of the error bar that comes from stopping early. It would be zero with an unlimited computer.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $G$, $J$, $j$ | readings, places on the map, all directions, directions so far | — | — |
| $f$, $m$ | wave height minus the mean, and the mean | $\mathbb{R}$ | m |
| $\vect{y}$ | readings minus the mean | $\mathbb{R}^{N}$ | m |
| $\sigma_f$, $\ell$, $\tau$, $\sigma_\varepsilon$ | size, reach, memory and noise | $\mathbb{R}$ | m, km, h, m |
| $M$ | readings, if we take fewer | — | — |
| $\mat{A}$ | covariance of the readings | $\mathbb{R}^{N \times N}$ | m² |
| $\vect{k}_*$ | covariance of a new place with the readings | $\mathbb{R}^{N}$ | m² |
| $\vect{v}$, $\vect{v}_j$ | the weights, and the weights after $j$ steps | $\mathbb{R}^{N}$ | 1/m |
| $\vect{s}_i$, $\mat{S}_j$ | a direction, scaled to $\vect{s}_i^\top \mat{A} \vect{s}_i = 1$, and the first $j$ of them | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times j}$ | 1/m |
| $\mat{C}_j$ | the part of $\mat{A}^{-1}$ that the solver has seen | $\mathbb{R}^{N \times N}$ | 1/m² |
| $\mu_*$, $\sigma_*^2$ | finished mean and variance at a place | $\mathbb{R}$ | m, m² |
| $\mu_j$, $\sigma_j^2$ | guess and total variance after $j$ steps | $\mathbb{R}$ | m, m² |
| $\gmat{\Sigma}_0$ | prior covariance of the weights in BayesCG | $\mathbb{R}^{N \times N}$ | 1/m² |
| $\Vert g \Vert$ | size of a function in the space of the kernel | $\mathbb{R}$ | — |
::::
