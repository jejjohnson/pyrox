---
title: "9.3 · Precision: Vecchia, a few neighbours are enough"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.3 A few neighbours"
description: "Fifty years of water bottles from the tropical Pacific, and the water in it that has almost no oxygen. Each bottle listens to a few others only. This gives an exact score, a sparse precision without a mesh, and a map, if we choose the neighbours, their order and their number with care."
label: "gp-vecchia"
date: "2026-12-25"
keywords: ["Gaussian processes", "Vecchia approximation", "nearest neighbours", "sparse precision", "conditioning sets", "maximin ordering", "oxygen minimum zone", "GLODAP", "gaussx", "pyrox"]
abbreviations:
  KL: Kullback–Leibler
---

+++ {"part": "abstract"}

For fifty years, research ships have lowered bottles into the tropical Pacific and measured the oxygen in the water. This makes 104,642 readings in three dimensions, and the table of the exact GP needs 88 GB. On this page every reading only listens to a few others that came before it. What we get is a different Gaussian, which we can solve exactly: its score is a sum of $N$ small problems, and its precision matrix is sparse, although we never draw a mesh. There are three choices to make (who is close, in which order, and how many), and we look at what each of them costs.

+++

(gp-vecchia-problem)=
## The problem

In [chapter 4](#gp-ch4) the precision matrix was sparse because the model said so: a day only knows the day before, and an area only knows the areas next to it. [9.2](#gp-spde) gets a sparse precision for a Matérn field with the help of a mesh. But what do we do if there is no list of neighbours, and a mesh is not practical either?

### Running example: The water without oxygen

At a few hundred metres depth off Mexico and Peru, there is almost no oxygen in the water. The surface there is full of life. What dies sinks, and bacteria use up the oxygen while they eat it. At the same time the currents bring very little new water into this corner of the ocean. The layer is called the oxygen minimum zone, and most fish cannot live in it. In the tropical oceans these layers have grown over the last decades [@stramma2008]. So we would like to know where this layer begins, how thick it is, and how sure we are.

What we have are water bottles. A ship stops, lowers a frame with bottles, closes them one by one at different depths, and measures the water on deck. {abbr}`GLODAP (Global Ocean Data Analysis Project)` collects these readings and corrects the cruises against each other [@lauvset2024]. We take version 2.2023, from 150° E to 70° W, from 30° S to 30° N, and from the surface down to 1,500 m.

::::{figure}
:label: fig-gp-vecchia-data

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Above, a map of the tropical Pacific with the measured oxygen in squares of two degrees, in lines along the routes of the ships with large gaps in between. There is little oxygen off Mexico and Peru, and a lot in the west and south. Below, one cruise from 30 degrees south to 23 degrees north with bottles from the surface to 1,500 metres. Two tongues with almost no oxygen lie on both sides of the equator between 100 and 800 metres"
}
:::

The real readings. Go down with the buttons and watch the orange water off Mexico and Peru. Then look at the cruise from the side: there are two tongues without oxygen, and a little more oxygen at the equator between them.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Bottles, 1973 to 2021 | $N$ | 104,642 | — |
| Stations |  | 5,760 | — |
| Cruises |  | 148 | — |
| Bottles with less than 20 µmol/kg |  | 8,027 | — |
| Standard deviation around the mean profile |  | 57 | µmol/kg |
| Table $\mat{A}$ in double precision | $8 N^2$ | 88 | GB |

**Why not a mesh?** We could do it, but in three dimensions this is not nice. Along a station two bottles are 50 m apart, and two routes of ships are 2,000 km apart. The mesh has to respect both, and [the factor of a 3-D mesh fills up](#gp-spacetime). The bottles also don't lie on a grid (no [Kronecker](#gp-grid), no [FFT](#gp-fft)), and they are not one chain (no [Kalman filter](#gp-stream)). What we have is a list of points and a kernel. This page needs nothing else.

:::{dropdown} Code: download the bottles

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

GLODAP = "https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0283442/"
GLODAP += "GLODAPv2.2023_Pacific_Ocean.csv"
names = ["cruise", "station", "latitude", "longitude", "depth", "oxygen", "oxygenf"]
# 366 MB; every column name begins with G2
table = pd.read_csv(GLODAP, usecols=["G2" + name for name in names])
table.columns = table.columns.str.removeprefix("G2")
table["longitude"] %= 360
inside = table.longitude.between(150, 290) & table.latitude.between(-30, 30)
# flag 2 means that the measurement is good, and −9999 that there is none
good = (table.oxygenf == 2) & (table.oxygen > -1)
table = table[inside & good & (table.depth <= 1500)]
# one mean per cruise, station and depth
bottles = table.groupby(["cruise", "station", "depth"], as_index=False).mean()
print(len(bottles))  # 104642
```
:::

(gp-vecchia-idea)=
## The idea

**ELI5: the new neighbour.** People move into an empty town, one after the other. Everybody who arrives has to guess what the weather will be like in their garden. The first one has nobody to ask, so they take the average of the country. The second one asks the first one. The thousandth could ask 999 people, but why? They walk to the ten closest gardens, ask there, and know almost everything that the whole town could tell them.

If we write down how surprised each newcomer was in the end, and add it all up, then we know how well our idea of the weather fits the whole town. And nobody ever had to talk to more than ten people.

The newcomers are the readings, the order in which they arrive is ours to choose, and "close" is what the kernel says is close.

:::{prf:algorithm} A GP with a few neighbours
:label: gp-vecchia-alg

**Input:** places $\mat{X}$, readings $\vect{y}$, a kernel, the noise, the number of neighbours $m$.

1. Put the readings in an order that is spread out from the beginning ([Step 4](#gp-vecchia-step-4)).
2. For each reading $i$, find the $m$ earlier ones that are closest under the kernel, $c(i)$ ([Step 3](#gp-vecchia-step-3)).
3. For each reading $i$, solve one system of $m$ equations. This gives its weights $\vect{b}_i$ and what is left, $d_i$ ([Step 2](#gp-vecchia-step-2)).
4. Add up the surprises. This is the score ([Step 2](#gp-vecchia-step-2)).
5. For each place of the map, find its $m$ closest readings and predict from them ([Step 6](#gp-vecchia-step-6)).

**Output:** the exact score and the map of a **simpler** model. Steps 3 to 5 can run for all $i$ at the same time.
:::

(gp-vecchia-model)=
## The model

Let $y_i$ be the oxygen in bottle $i = 1, \dots, N$ in µmol/kg, after we take out the mean profile (one average value per depth, joined by straight lines). The bottle was closed at $\vect{x}_i = (e_i, n_i, z_i)$: km to the east, km to the north, and metres down.

:::{prf:assumption} A smooth ocean that doesn't change
:label: gp-vecchia-a1
:enumerator: A1

The oxygen around the mean profile is a Gaussian process $f \sim \mathcal{GP}(0, k)$ with a Matérn-3/2 kernel

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \, (1 + \sqrt{3} \, r) \, e^{-\sqrt{3} \, r}
$$ (gp-vecchia-eq-kernel)

$$
r^2 = \frac{(e - e')^2}{\ell_e^2} + \frac{(n - n')^2}{\ell_n^2} + \frac{(z - z')^2}{\ell_z^2}
$$ (gp-vecchia-eq-distance)
:::

:::{aside}
**A1 breaks** because the ocean does change in 50 years, and because the oxygen falls much faster around 100 m depth than at 1,000 m. A lengthscale that depends on the depth would help with the second one.
:::

Water moves easily to the east and west, less easily to the north and south, and hardly at all down. So we allow three different lengthscales. The size $\sigma_f = 57$ µmol/kg is the scatter of the bottles around the mean profile. The rest is fitted in [Step 8](#gp-vecchia-step-8), and because we need numbers for the examples, here they are already: $\ell_e = 1{,}180$ km, $\ell_n = 970$ km and $\ell_z = 190$ m.

:::{prf:assumption} Every bottle has its own error
:label: gp-vecchia-a2
:enumerator: A2

$$
y_i = f(\vect{x}_i) + \varepsilon_i
$$

$$
\varepsilon_i \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

independent of all others, with $\sigma_\varepsilon = 12$ µmol/kg (also fitted).
:::

:::{aside}
**A2 breaks** for bottles of the same cruise. They were closed in the same eddy, so they are off together.
:::

This is much more than the error of the instrument, which is about 1 %. The rest is the ocean itself: two ships at the same place, 20 years apart, don't find the same water, and here we call the difference noise.

The covariance of the readings is $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$ as in [chapter 8](#gp-ch8), with $\mat{K}_{XX} \in \mathbb{R}^{N \times N}$ for the kernel between all pairs. We are looking for a simpler $\tilde{\mat{A}}$, and a tilde always means "of the simpler model".

:::{dropdown} Code: the readings and the kernel

```python
# Shapes: N = 104,642 bottles; D = 3 inputs; Q = 17 depths
levels = np.array(
    [0, 25, 50, 75, 100, 125, 150, 200, 250]
    + [300, 400, 500, 600, 800, 1000, 1250, 1500]
)
depth = bottles.depth.to_numpy()
# straight lines between the depths of `levels`
# → (N, Q)
hats = np.stack([np.interp(depth, levels, row) for row in np.eye(len(levels))], 1)
# the mean profile, by least squares
# → (Q,)
profile = np.linalg.lstsq(hats, bottles.oxygen, rcond=None)[0]
# (N,)
y = jnp.asarray(bottles.oxygen - hats @ profile)


def places(lon, lat, depth):
    """Km east of 140° W, km north of the equator, and depth in metres."""
    return jnp.stack([(lon - 220) * 111.2, lat * 111.2, depth], axis=1)


# (N, D)
where = places(*jnp.asarray(bottles[["longitude", "latitude", "depth"]].to_numpy()).T)
```

```python
import kernellib as kl

# fitted in Step 8: µmol/kg; km east, km north, m down; µmol/kg
size, reach, noise = 57.0, jnp.array([1180.0, 970.0, 190.0]), 12.0
# kernellib
kernel = kl.Matern(lengthscale=reach, variance=size**2, nu=1.5)
```
:::

(gp-vecchia-step-1)=
### Step 1: One reading at a time

Uses nothing but probability.

Any joint probability is a product of conditional ones. The first reading comes alone, the second one given the first, and so on:

$$
p(\vect{y}) = \prod_{i=1}^{N} p(y_i \mid y_1, \dots, y_{i-1})
$$ (gp-vecchia-eq-chain)

This is always true, for every order of the readings. For a Gaussian each factor is one more prediction with a GP, from the readings before $i$ to the reading $i$. So **the score of a GP is the sum of $N$ predictions.** Nothing is cheaper yet, because the last reading still has $N - 1$ others before it.

(gp-vecchia-step-2)=
### Step 2: Listen to a few

Uses [A1](#gp-vecchia-a1) and [A2](#gp-vecchia-a2).

:::{prf:assumption} A few neighbours say it all
:label: gp-vecchia-a3
:enumerator: A3

Once a reading knows the $m$ readings in its {term}`conditioning set <Conditioning set>` $c(i)$, the others before it have nothing more to say:

$$
p(y_i \mid y_1, \dots, y_{i-1}) \approx p(y_i \mid \vect{y}_{c(i)})
$$ (gp-vecchia-eq-few)

with $c(i) \subseteq \{1, \dots, i - 1\}$ and at most $m$ members.
:::

:::{aside}
**A3 breaks** if many readings are needed to see through the noise ([Step 7](#gp-vecchia-step-7)), or if there are many inputs, because then nobody is close.
:::

This is the idea of @vecchia1988. Each factor is now a small prediction. With $\mat{A}_{cc} \in \mathbb{R}^{m \times m}$ for the covariance of the neighbours and $\vect{k}_{ci} \in \mathbb{R}^m$ for their covariances with reading $i$:

$$
\vect{b}_i = \mat{A}_{cc}^{-1} \vect{k}_{ci}
$$ (gp-vecchia-eq-weights)

$$
d_i = \sigma_f^2 + \sigma_\varepsilon^2 - \vect{b}_i^\top \vect{k}_{ci}
$$ (gp-vecchia-eq-left)

$\vect{b}_i \in \mathbb{R}^m$ are the weights of the neighbours, and $d_i$ is the variance that is left after we listened to them. The score is then the sum of the surprises:

$$
\log \tilde{p}(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \sum_{i=1}^{N} \left( \frac{(y_i - \vect{b}_i^\top \vect{y}_{c(i)})^2}{d_i} + \log d_i + \log 2 \pi \right)
$$ (gp-vecchia-eq-score)

where $\gvect{\theta}$ holds all settings. No term waits for another one, so this runs well on many cores or on a GPU.

**Numbers check.** Take a bottle with one neighbour. Without it, we know the value to within $\sqrt{57^2 + 12^2} = 58$ µmol/kg.

- If the neighbour hangs 100 m higher on the same wire, then $r = 100 / 190 = 0.53$ and $k = 0.768 \times 3{,}249 = 2{,}496$. So $b = 2{,}496 / 3{,}393 = 0.74$ and $d = 3{,}393 - 0.74 \times 2{,}496 = 1{,}557$. We know the value to within 39.
- If it was closed at the same depth but 100 km to the east, then $r = 100 / 1{,}180 = 0.085$ and $k = 0.990 \times 3{,}249 = 3{,}217$. So $b = 0.95$ and $d = 342$, and we know the value to within 18.

The bottle that is 1,000 times farther away tells us more. This brings us to the first choice.

(gp-vecchia-step-3)=
### Step 3: Who is close? Ask the kernel

Uses [Eq. %s](#gp-vecchia-eq-distance).

Close does not mean close in km. It means a large covariance, which is a small $r$. With our settings, one metre down counts as much as 5 km to the north or 6 km to the east.

::::{figure}
:label: fig-gp-vecchia-listen

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "listen",
  "alt": "Two views of 4,742 bottles between 5 degrees south and 20 degrees north, from above and from the side, with one bottle and its neighbours marked. The neighbours that are closest for the kernel lie at almost the same depth and belong to several stations. The neighbours that are closest in kilometres all hang on the same wire"
}
:::

Press the second button and see what happens. All neighbours are now on the same wire, and what is left of the uncertainty gets larger. Tap into the right view to let another bottle listen.
::::

This is not a detail. On our patch of 4,742 bottles (5° S to 20° N, 115 to 98° W) we can compare with the exact GP. With 20 neighbours that are close in km, we lose 1,199 nats. With 20 that are close for the kernel, we lose 35.

There is a small problem here. The kernel has settings that we want to fit, and if they change, then "close" changes as well. In practice one finds the neighbours with the current guess, fits, looks for the neighbours again, and repeats this a few times [@katzfuss2022]. Our bottles needed four rounds.

(gp-vecchia-step-4)=
### Step 4: In which order?

Uses [Eq. %s](#gp-vecchia-eq-chain).

For the exact score the order doesn't matter. For ours it does, since a reading may only listen to those before it. Assume we sort the bottles by depth. Then every bottle only has neighbours above it, and it has to extrapolate downwards. This is always harder than to fill a gap.

It is better to begin with a few readings that are far apart from each other, and then to fill the space between them more and more. We take a reading in the middle, and then always the one that is **farthest from all readings we already have**. This is the {term}`maximin order <Maximin order>` [@guinness2018].

::::{figure}
:label: fig-gp-vecchia-order

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "order",
  "alt": "Above, the readings that come before a chosen one, for three orders. In the spread out order they cover the whole patch thinly, from the top down they fill only the upper part. Below, the loss against the number of neighbours on logarithmic scales. The spread out order loses the least from five neighbours on, and the order from the top down loses more than twice as much with 20 neighbours"
}
:::

Drag the reading number to the right and compare the spread out order with the one from the top down. The curves are the distance from the true model, which we define in [Step 9](#gp-vecchia-step-9).
::::

A random order is almost as good as the spread out one, and it costs nothing (47 against 35 nats with 20 neighbours). From the top down we lose 87 nats. So what you should avoid is the order in which the data come out of the file, if this is sorted by a coordinate. In our case the file is sorted by cruise, and with 62 nats this is somewhere in the middle.

One thing helps in every order: the early readings have few others before them and are predicted badly, but there are only a few of them.

:::{dropdown} Code: the order and the neighbours

```python
import gaussx_linalg as gl

m = 30
# gaussx: start in the middle, then always the reading that is farthest from all others
# (N, D) → (N,)
order = gl.maximin_ordering(where / reach)
where, y = where[order], y[order]
# gaussx: c(i), the m readings j < i that are most correlated with reading i,
# and −1 where there are fewer
# (N, D) → (N, m)
near = gl.vecchia_neighbors(kernel, where, num_neighbors=m)
```

Both functions look at all pairs, but a few rows at a time, so they need little memory. They also need no gradient.
:::

(gp-vecchia-step-5)=
### Step 5: A precision matrix without a mesh

Uses [Eq. %s](#gp-vecchia-eq-weights) and [Eq. %s](#gp-vecchia-eq-left).

We can put all the small predictions into one matrix. Let $\mat{B} \in \mathbb{R}^{N \times N}$ hold the weights $\vect{b}_i$ in row $i$, in the columns of its neighbours, and zeros everywhere else. Then the surprises of all readings are $(\mat{I} - \mat{B}) \vect{y}$. In our model they are independent, with the variances $\mat{D} = \op{diag}(d_1, \dots, d_N)$. So

$$
(\mat{I} - \mat{B}) \vect{y} \sim \mathcal{N}(\vect{0}, \mat{D})
$$ (gp-vecchia-eq-surprise)

and this is the same as saying that $\vect{y}$ is Gaussian with the precision matrix

$$
\tilde{\mat{A}}^{-1} = (\mat{I} - \mat{B})^\top \mat{D}^{-1} (\mat{I} - \mat{B})
$$ (gp-vecchia-eq-precision)

This is why the method belongs to the [precision form](#gp-ch4). Two readings have a zero in this matrix, unless one listens to the other or both are listened to by the same later one.

::::{figure}
:label: fig-gp-vecchia-matrix

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "matrix",
  "alt": "Three square matrices for 48 readings. The matrix of the weights has a few entries per row, only below the diagonal. The simpler precision has more filled entries but still many zeros. The true precision has no zero, although most of its entries are small. With more neighbours the second matrix becomes equal to the third"
}
:::

48 of the bottles, computed in your browser. Go up with the neighbours until the simpler precision looks like the true one. The empty places are exact zeros.
::::

We also don't need to factor this matrix, because we built it from its factor. $\mat{I} - \mat{B}$ only has entries below the diagonal, and ones on it (a reading only listens to earlier ones). Its determinant is 1, and so

$$
\log \vert \tilde{\mat{A}} \vert = \sum_{i=1}^{N} \log d_i
$$ (gp-vecchia-eq-logdet)

This is the middle term in [Eq. %s](#gp-vecchia-eq-score). In [8.1](#gp-cg) the log-determinant was the hardest part and we needed random probes for it. Here it comes for free, and without noise.

:::{admonition} Why this is a real Gaussian process
:class: note dropdown

For any choice of $c(i)$, $\mat{D}$ is positive and $\mat{I} - \mat{B}$ is invertible, so $\tilde{\mat{A}}$ is always a valid covariance. If we take the readings first and let every new place listen to readings only, then we have a joint distribution for any number of new places too. This is known as the nearest-neighbour Gaussian process [@datta2016]. But it is a process that depends on our readings and their order. If you move the readings, you change the prior. @katzfuss2021 show that many older approximations are special cases of it, each one with its own rule for $c(i)$.
:::

:::{dropdown} Code: the weights and the score

`near` has one row per reading, with −1 where a reading has fewer than $m$ others before it.

```python
# gaussx
# b_i = A_cc⁻¹ k_ci,  d_i = σ_f² + σ_ε² − b_iᵀ k_ci
# (N, D), (N, m) → (N, m), (N,)
weights, left = gl.vecchia_factors(kernel, where, near, nugget=noise**2)
# z = D^(−1/2) (I − B) y
# → (N,)
surprise = gl.vecchia_whiten(weights, left, near, y)
# log p̃(y) = −½ ∑ᵢ (z_i² + log d_i + log 2π)
# → ()
score = -0.5 * jnp.sum(surprise**2 + jnp.log(2 * jnp.pi * left))
```

For the score and the map we never need the matrix. If you want to look at it, or to use it as a prior on the ocean like in [Step 7](#gp-vecchia-step-7), it comes as a sparse operator with a sparse Cholesky factor:

```python
# gaussx: Ã⁻¹ = (I − B)ᵀ D⁻¹ (I − B)
# (N, N) sparse operator
precision = gl.vecchia_precision(kernel, where, near, nugget=noise**2)
```
:::

(gp-vecchia-step-6)=
### Step 6: The map

Uses [A3](#gp-vecchia-a3).

A new place $\vect{x}_*$ comes after all the readings, so it can choose its $m$ neighbours $c(*)$ among all of them:

$$
\tilde{\mu}_* = \vect{k}_{c*}^\top \mat{A}_{cc}^{-1} \vect{y}_{c}
$$ (gp-vecchia-eq-map)

$$
\tilde{v}_* = \sigma_f^2 - \vect{k}_{c*}^\top \mat{A}_{cc}^{-1} \vect{k}_{c*}
$$

There is something nice about the second line. It is the exact variance of somebody who has seen only $m$ of the readings, and this can never be smaller than the variance of somebody who has seen all of them. So **the error bars at a single place are never too narrow** compared with the exact GP. With inducing places it can be the other way around, as we saw in [9.1](#gp-lowrank).

::::{figure}
:label: fig-gp-vecchia-section

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "section",
  "alt": "Two sections at 110 degrees west from 5 degrees south to 20 degrees north and down to 1,500 metres. On the left the oxygen from a chosen number of neighbours, with a layer of almost no oxygen between 100 and 800 metres in the north. On the right the difference to the exact answer, with many small patches with hard edges for few neighbours, which fade when there are more"
}
:::

A section at 110° W, from the 4,742 bottles of our patch. With 5 neighbours the map already has the right shape, but the difference has creases.
::::

The creases are the places where one neighbour leaves the list and another one comes in. They become small quickly, but they never vanish completely, and [9.6](#gp-local) looks at them more closely.

**Do 30 neighbours do for the map as well?** Only where we have a lot of readings. On our patch there is always a station close by. But in the middle between two routes, the 30 closest bottles all hang on one or two wires, and the bottles on the other side have nothing to say. At 200 random places in the whole box, a map from 30 neighbours is 5.4 µmol/kg away from one with 1,000, and a map from 200 neighbours is 3.3 away, where the error bar is 12. So **the map wants more neighbours than the score**. We can afford it, because we fit many times but make the map only once. We take 200.

**What if we need the whole map at once?** For the question "how large is the layer without oxygen?" we need draws of the entire map, not one place at a time. Then the new places also have to listen to each other. We put them in an order as well, after the readings, and draw them one by one from their neighbours, old and new. This is a loop that cannot run in parallel, but each step only costs $m$ numbers.

:::{dropdown} Code: the map

`grid` has the places of the map as rows of (km east, km north, metres down), from `places`.

```python
import pyrox_gp as px

# pyrox-gp: the prior of this page, its score, and the posterior
prior = px.VecchiaGPPrior(kernel, where, near)
score = prior.log_marginal(y, noise**2)
posterior = prior.condition(y, noise**2)
# μ̃_* and ṽ_* from the 200 readings that are closest to each place
# (M, D) → (M,), (M,)
mean, variance = posterior.predict(grid, num_neighbors=200)
# µmol/kg, with the mean profile back in
oxygen = mean + np.interp(grid[:, 2], levels, profile)
```

And the draws of the whole map at once:

```python
# the new places also need an order, spread out again
# (M, D) → (M,)
turn = gl.maximin_ordering(grid / reach)
# pyrox-gp: each place listens to the 200 closest among the readings and the places before it
# → (100, M)
draws = posterior.sample(
    jax.random.key(0), grid[turn], n_samples=100, num_neighbors=200
)
# back to the order of `grid`
draws = draws[:, jnp.argsort(turn)]
```
:::

(gp-vecchia-step-7)=
### Step 7: Listen to the readings, or to the ocean behind them?

Uses [A2](#gp-vecchia-a2).

Why does it work that one listens to a few? If you know the ocean 50 m above and 50 m below you, then the ocean 200 m above has little to add. The close ones stand in front of the far ones and hide them. This is called the {term}`screening effect <Screening effect>` [@stein2002].

But we don't know the ocean 50 m above, we only have a **reading** of it, with an error of 12 µmol/kg. Through the noise, one can still see a bit of what is behind. Now it helps to average over many readings, and the far ones are worth something again. So noise makes a short list worse.

There is a way out. We can put the assumption on the ocean $\vect{f}$ and not on the readings, and add the noise afterwards:

$$
p(\vect{f}) \approx \mathcal{N}(\vect{0}, \tilde{\gmat{\Lambda}}^{-1})
$$ (gp-vecchia-eq-field)

$$
\tilde{\gmat{\Lambda}} = (\mat{I} - \mat{B}_f)^\top \mat{D}_f^{-1} (\mat{I} - \mat{B}_f)
$$

where $\mat{B}_f$ and $\mat{D}_f$ are the same as before, but computed with $\mat{K}_{XX}$ and without the noise. Now we are exactly in [chapter 4](#gp-precision-step-4). The readings add to the diagonal, and the posterior precision $\tilde{\gmat{\Lambda}} + \mat{I} / \sigma_\varepsilon^2$ is still sparse:

| Neighbours | Listen to the readings | Listen to the ocean |
|--:|--:|--:|
| 5 | 219 nats | 82 nats |
| 10 | 84 nats | 29 nats |
| 20 | 35 nats | 5 nats |
| 30 | 21 nats | 2 nats |

These are the nats that we lose on our patch, computed with the spread out order. The difference is large. What does it cost? We lose the gift of [Eq. %s](#gp-vecchia-eq-logdet). The sum of the two matrices has no factor that we know, so we have to compute one, and in three dimensions it fills up. Or we solve with [conjugate gradients](#gp-cg) and are back to random probes for the score.

| | Listen to the readings | Listen to the ocean |
|:--|:--|:--|
| The score | $N$ small systems, done | a sparse factor, or CG and probes |
| Neighbours you need | more | fewer |
| Readings that are not Gaussian (counts, yes or no) | no | yes, with [Laplace](#gp-laplace) |
| Use it when | the noise is small, or $N$ is very large | the noise is large, or two dimensions |

On this page we stay with the readings, because it is the simpler one, and we pay with a larger $m$.

(gp-vecchia-step-8)=
### Step 8: The settings

Uses [Eq. %s](#gp-vecchia-eq-score).

The score is a plain sum of small solves, so automatic differentiation goes through it without any trick. There is no solver to stop and there are no probes. We only have to keep the lists of neighbours fixed while we take the gradient, because a list is not something that one can differentiate.

Because it is a sum over readings, we can also estimate it from a random part of them. A batch of 1,000 readings, times $N / 1{,}000$, has the right score and the right slopes on average. For most GP scores this is not possible.

**One setting we should not fit like this, and that is the size.** A bottle and its 30 neighbours are close together. They see how rough the ocean is, but they never see how far it can go away from its mean. For a Matérn-3/2 kernel the roughness only depends on $\sigma_f^2 / \ell^3$, so an ocean with a larger size and a longer reach looks the same to them. This is a known problem of the kernel and not only of our approximation [@zhang2004], but the approximation makes it worse. Here is our patch, when we make both larger and keep the roughness:

| Size | Reach | Exact score | With 30 neighbours |
|--:|--:|--:|--:|
| $\sigma_f$ | $\ell$ | −22,238 | −22,263 |
| $2 \, \sigma_f$ | $1.6 \, \ell$ | −22,236 | −22,211 |
| $4 \, \sigma_f$ | $2.5 \, \ell$ | −22,243 | −22,172 |
| $8 \, \sigma_f$ | $4 \, \ell$ | −22,249 | −22,143 |

The exact score hardly changes. The simple one gets better and better. When we fitted all five settings, the size went up to millions of µmol/kg and did not want to stop. So we take the size from the scatter around the mean profile, which all bottles together know very well, and fit the other four.

:::{dropdown} Code: the slopes

```python
from scipy.optimize import minimize


# log p̃(y; θ) with θ = log(ℓ_east, ℓ_north, ℓ_down, σ_ε), size and neighbours fixed
# (4,) → ()
def score_of(settings, where, y, near):
    *reach, noise = jnp.exp(settings)
    kernel = kl.Matern(lengthscale=jnp.stack(reach), variance=size**2, nu=1.5)
    # pyrox-gp
    return px.VecchiaGPPrior(kernel, where, near).log_marginal(y, noise**2)


slopes = jax.jit(jax.value_and_grad(lambda *a: -score_of(*a)))
# first guesses: km, km, m, µmol/kg
theta = np.log([4000.0, 1000.0, 250.0, 15.0])
for _ in range(4):
    # gaussx: a new order and new neighbours, for the settings that we have now
    reach = jnp.exp(theta[:3])
    order = gl.maximin_ordering(where / reach)
    where, y = where[order], y[order]
    kernel = kl.Matern(lengthscale=reach, variance=size**2, nu=1.5)
    near = gl.vecchia_neighbors(kernel, where, num_neighbors=m)
    # the settings with the highest score, for these neighbours
    theta = minimize(slopes, theta, (where, y, near), jac=True, method="L-BFGS-B").x
    print(np.exp(theta).round(1))
```

Four rounds are enough here: after the last one, no setting moves by more than 2 %.
:::

(gp-vecchia-step-9)=
### Step 9: Compare with the kernel that you meant

Tests [A3](#gp-vecchia-a3).

Everything so far was exact, for a model that we didn't ask for. As in the [first look at this method](#gp-approx-step-9), nothing in the output tells us how far it is from the right one. The score doesn't either. With 80 neighbours our patch gets −22,210, and the exact GP gets −22,238. So the simpler model even looks **better** here, by 28 nats. And 5 neighbours look better than 10. This says nothing about how close they are to the exact one.

What we can compute is the Kullback–Leibler divergence. For the same settings, it is

$$
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \left( \sum_{i=1}^{N} \log d_i - \log \vert \mat{A} \vert \right)
$$ (gp-vecchia-eq-kl)

There is no term for the misfit, because each $d_i$ is the true variance of $y_i$ given its neighbours, so on average both models have the same one. This also shows that one more neighbour can never hurt: a longer list makes $d_i$ smaller or leaves it as it is. And we don't need any reading for it, only the places. So one can choose $m$ before looking at the data.

::::{figure}
:label: fig-gp-vecchia-judge

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "On the left, the covariance of 1,500 random pairs of bottles against their distance. With 5 neighbours the dots lie above the curve of the kernel, with 80 they lie on it. On the right, the distance from the exact map falls from 11 to 1 micromoles per kilogram between 1 and 80 neighbours, and the mean error bar falls towards the exact one"
}
:::

Left: every dot is a pair of bottles. With few neighbours the dots lie above the line, so the simpler model believes that far bottles have more in common than they do. They also don't lie on a single curve, because it is not stationary any more. Right: the same section as above.
::::

| Neighbours | Its own score | Lost (KL) | Distance from the exact map | Mean error bar |
|--:|--:|--:|--:|--:|
| 1 | −23,952 | 1,572 nats | 11.5 | 12.9 |
| 5 | −22,406 | 219 nats | 4.8 | 6.8 |
| 10 | −22,451 | 84 nats | 2.9 | 5.5 |
| 20 | −22,305 | 35 nats | 1.8 | 5.0 |
| 30 | −22,263 | 21 nats | 1.5 | 4.9 |
| 80 | −22,210 | 4 nats | 0.9 | 4.7 |
| all | −22,238 | 0 | 0 | 4.7 |

The last two columns are in µmol/kg. So what is enough? For the map of this patch, 30 neighbours are good: they are off by 1.5 where the error bar is 5 (not so for the whole box, see [Step 6](#gp-vecchia-step-6)). For the score we have to be more careful, since **the loss grows with the number of readings**. 21 nats for 4,742 bottles is about 0.004 per bottle, and for all 104,642 this would be roughly 460 nats. This doesn't have to be a problem, as long as it is about the same for all settings that we compare. But a sampler that looks at differences of one nat will notice.

The recipe is the one from the opening: choose $m$ on a patch where the exact GP is still possible, and then go large.

(gp-vecchia-solved)=
### Running example: Where does the layer begin?

::::{figure}
:label: fig-gp-vecchia-result

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "A map of the tropical Pacific with the depth at which the layer without oxygen begins. It begins around 100 metres off Mexico and Peru, two tongues reach out to the west on both sides of the equator, and in the north the layer begins below 600 metres. Most of the south-west has no such layer. Buttons switch to the error bar and to the share of the draws that have a layer"
}
:::

The depth at which the oxygen falls below 20 µmol/kg: the median of 100 draws from all bottles, in squares of 2°. Press "How sure that is", and you will see the routes of the ships again.
::::

| Setting | Symbol | First guess | Fitted | Unit |
|:--|:--|--:|--:|:--|
| Size | $\sigma_f$ | 57 | not fitted | µmol/kg |
| Reach to the east | $\ell_e$ | 4,000 | 1,180 | km |
| Reach to the north | $\ell_n$ | 1,000 | 970 | km |
| Reach down | $\ell_z$ | 250 | 190 | m |
| Noise | $\sigma_\varepsilon$ | 15 | 12.0 | µmol/kg |

From 100 draws of the whole map, the water with less than 20 µmol/kg has a volume of **12.5 million km³**, with a 95 % range from 11.8 to 13.1.

**What do these numbers say?** At 110° W and 10° N the layer begins at 104 m (98 to 109 m). We know it to within a few metres, because two routes of ships cross close by. At the same longitude but 10° S it begins at 186 m, and there it could be anything from 163 to 297 m. At 150° W it is 250 m, with a range of more than 300 m. So the error bar mostly tells us where the ships have been.

The volume also shows why the number of neighbours matters. If we make the draws with 30 neighbours instead of 200, we get 14.0 million km³ (13.3 to 14.6), and with 80 we get 12.9. The first range does not even touch our answer. Between two routes, a place with 30 neighbours mostly hears from one side, so the edge of the layer ends up at the wrong place there. And because neighbouring places make the same mistake, it does not average out in the total. So a question about the whole map needs more neighbours than one about a single place, and one should always check that the answer has stopped moving. Ours still moves a little.

The volume of the mean map would be 11.7, and this is too small as well. A mean map is smoother than any real ocean, so the thin parts of the layer are gone. This is why we ask the draws and not the mean.

(gp-vecchia-test)=
### Running example: Hide whole cruises

We hide every tenth cruise, all its bottles at once, and predict them. If we hid single bottles, the ones above and below on the same wire would give the answer away.

| Model | Error on hidden cruises, µmol/kg | Inside two error bars |
|:--|--:|--:|
| Only the mean profile | 57.6 | — |
| The mean of all bottles in the same box (5° × 5° × 100 m) | 25.9 | — |
| 10 neighbours | 15.4 | 95 % |
| 30 neighbours | 14.4 | 95 % |
| 100 neighbours | 14.1 | 95 % |
| 30 neighbours, closest in km | 16.7 | 95 % |
| 30 neighbours of the ocean ([Step 7](#gp-vecchia-step-7)) | 14.4 | 95 % |

These are 12,346 bottles from 15 cruises, and the settings were fitted without them. The second row is the one to beat, because this is more or less how one makes a climatology without a GP. With 30 neighbours the error is almost half of it, and it is smaller on every one of the 15 cruises. Most of what remains is the noise of a single bottle, which was 12 µmol/kg.

What do we learn about our choices? From 10 to 30 neighbours we gain 1 µmol/kg, from 30 to 100 only 0.3. To choose them in km costs 2.3. And to listen to the ocean instead of the readings gains nothing here, although it lost ten times fewer nats in [Step 7](#gp-vecchia-step-7). A prior that is closer to the kernel does not have to predict better.

**Where is it wrong?** The error bars look perfect, with 95 % inside. But this is only true on average:

| Depth | Bottles | Error, µmol/kg | Inside two error bars |
|:--|--:|--:|--:|
| 0 to 50 m | 1,535 | 10.9 | 98 % |
| 50 to 150 m | 2,210 | 21.8 | 91 % |
| 150 to 300 m | 2,137 | 17.9 | 91 % |
| 300 to 1,500 m | 6,464 | 10.1 | 97 % |

Between 50 and 300 m the oxygen drops, and there the model is too sure. Below, it is not sure enough. This is [A1](#gp-vecchia-a1), one kernel for all depths, and no number of neighbours will repair it.

(gp-vecchia-cost)=
## What it costs

| | Memory | Work |
|:--|:--|:--|
| Factor the table | $N^2$ | $N^3 / 3$ |
| Find the neighbours, all pairs | $256 \, N$ | $N^2 / 2$ entries of the kernel |
| The weights and the score | $N m$ | $N (m^3 / 3 + m^2 / 2$ entries of the kernel$)$ |
| One place of the map | $m$ | $N$ entries of the kernel $+ \, m^3 / 3$ |
| One draw of a map with $M$ places | $M m$ | $M m$, one after the other |

::::{figure}
:label: fig-gp-vecchia-cost

:::{anywidget} figures/vecchia.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Memory and work against the number of readings, on logarithmic scales. The table and its factor grow much faster than the few neighbours. At 104,642 bottles and 30 neighbours it is 50 megabytes against 88 gigabytes"
}
:::

Counted, not timed, with about 50 operations for one entry of the kernel (a rough count) and without the search for the neighbours.
::::

For our bottles and $m = 30$, one score is about $3 \times 10^9$ operations. The search through all pairs is about $3 \times 10^{11}$, a hundred times more. We only do it once per round, and up to some 100,000 readings nobody will complain. For millions one uses a tree on the scaled coordinates ($e / \ell_e$, $n / \ell_n$, $z / \ell_z$), and then everything on this page grows like $N$.

| For all 104,642 bottles, $m = 30$ | Time | Memory |
|:--|--:|--:|
| The order | 88 s | 0.3 GB |
| The neighbours | 48 s | 1.1 GB |
| One score with its slopes | 6 s | 1.1 GB |
| The map, 75,540 places from 200 neighbours each | 5 min | |
| 100 draws of this map | 7 min | |

(gp-vecchia-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-vecchia-a1), one reach for all depths | the oxygen drops within 50 m near the surface | large misses around 100 m | lengthscales that depend on the depth |
| [A1](#gp-vecchia-a1), an ocean that doesn't change | the layer grows over the decades | old and new cruises disagree | time as a fourth input, or a trend |
| [A2](#gp-vecchia-a2), independent errors | a whole cruise lies in one eddy | a cruise that is wrong as a whole | a term "same cruise", or neighbours from several cruises |
| [A3](#gp-vecchia-a3), few neighbours | a smooth field under a lot of noise | the loss falls slowly with $m$ | listen to the ocean ([Step 7](#gp-vecchia-step-7)), or add inducing places ([9.7](#gp-fullscale)) |
| [A3](#gp-vecchia-a3), few neighbours | many inputs, say more than 5 | nobody is close to anybody | [9.7](#gp-fullscale), or inducing places ([10.1](#gp-fitc-vfe)) |

(gp-vecchia-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings | the exact GP, [chapter 3](#gp-ch3) |
| Scattered readings in 2 or 3 dimensions, a rough field, little noise | **this page** |
| Two dimensions, coasts that separate the water, a Matérn kernel | the mesh, [9.2](#gp-spde) |
| A smooth field, and only the large patterns matter | low rank, [9.1](#gp-lowrank) |
| Large patterns and small details, both important | [9.7](#gp-fullscale) |
| You must keep the kernel that you wrote down | [chapter 8](#gp-ch8) |
| One long chain in time | the Kalman filter, [chapter 6](#gp-ch6). It is this page with $m = 1$, on a longer state, and nothing is lost |

(gp-vecchia-reference)=
## Words and symbols

:::{glossary}
Conditioning set
: The few earlier readings $c(i)$ that reading $i$ is allowed to listen to.

Maximin order
: An order that begins with readings far apart and fills the gaps later. Every new reading is the one with the largest distance to all earlier ones.

Screening effect
: Close neighbours hide the far ones: once you know the close ones, the others have almost nothing to add.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $m$ | readings, neighbours per reading | — | — |
| $\vect{y}$ | oxygen around the mean profile | $\mathbb{R}^{N}$ | µmol/kg |
| $\vect{x}_i = (e_i, n_i, z_i)$ | place of a bottle | $\mathbb{R}^{3}$ | km, km, m |
| $r$ | distance in lengthscales | $\mathbb{R}$ | — |
| $\mat{K}_{XX}$, $\mat{A}$ | covariance of the field, and of the readings | $\mathbb{R}^{N \times N}$ | (µmol/kg)² |
| $\tilde{\mat{A}}$, $\tilde{p}$ | the same for the simpler model | $\mathbb{R}^{N \times N}$ | (µmol/kg)² |
| $c(i)$ | conditioning set of reading $i$ | at most $m$ | — |
| $\mat{A}_{cc}$, $\vect{k}_{ci}$ | covariance of the neighbours, and with reading $i$ | $\mathbb{R}^{m \times m}$, $\mathbb{R}^{m}$ | (µmol/kg)² |
| $\vect{b}_i$, $\mat{B}$ | weights of the neighbours, and all of them in one matrix | $\mathbb{R}^{m}$, $\mathbb{R}^{N \times N}$ | — |
| $d_i$, $\mat{D}$ | variance that is left, and all of them on a diagonal | $\mathbb{R}$, $\mathbb{R}^{N \times N}$ | (µmol/kg)² |
| $\tilde{\gmat{\Lambda}}$, $\mat{B}_f$, $\mat{D}_f$ | precision of the ocean itself, and its parts | $\mathbb{R}^{N \times N}$ | (µmol/kg)⁻², —, (µmol/kg)² |
| $\vect{x}_*$, $\tilde{\mu}_*$, $\tilde{v}_*$ | a new place, best guess and variance there | $\mathbb{R}^{3}$, $\mathbb{R}$, $\mathbb{R}$ | µmol/kg, (µmol/kg)² |
| $\sigma_f$, $\ell_e$, $\ell_n$, $\ell_z$, $\sigma_\varepsilon$ | settings $\gvect{\theta}$ | $\mathbb{R}^{5}$ | µmol/kg, km, km, m, µmol/kg |
:::

The idea is from @vecchia1988, and @stein2004 worked out how to choose the neighbours for the score. @katzfuss2021 put the many versions of it into one picture, and it is a good place to continue.
