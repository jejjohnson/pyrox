---
title: "8.5 · Beyond CG: stochastic dual descent"
subtitle: "Gaussian processes · products instead of factors"
short_title: "8.5 Stochastic dual descent"
description: "A satellite sees the exhaust of ships south of Sri Lanka, in 138,770 noisy pixels. One step of conjugate gradients looks at all pairs of them. This page takes steps that look at a few random rows instead, and shows why the map is good long before the equations are solved."
label: "gp-sdd"
date: "2026-12-25"
keywords: ["Gaussian processes", "stochastic dual descent", "stochastic gradient descent", "iterative solvers", "momentum", "nitrogen dioxide", "Sentinel-5P", "ship emissions", "gaussx"]
abbreviations:
  CG: Conjugate gradients
---

+++ {"part": "abstract"}

Conjugate gradients solve a Gaussian process with products only, but each product looks at every pair of readings before the first correction is made. With a lot of readings we may only have time for a few of these products, and a few are not enough. Stochastic dual descent doesn't wait. It looks at a few random rows of the big table, corrects the weights of these readings, and goes on. The steps are rough, but there are hundreds of them in the time of one product. They fix the broad patterns first, and those are the ones that we see on a map. We use it to find a shipping lane in one month of satellite pixels, each of which is about as noisy as the lane is strong.

+++

(gp-sdd-problem)=
## The problem

In [8.1](#gp-cg) we replaced the factor of the covariance by products with it. The weights $\vect{v}$ that make the map are the solution of $\mat{A} \vect{v} = \vect{y}$, and conjugate gradients find them by guessing, checking and correcting. The memory problem was gone. But one thing stayed: each check still looks at all pairs of readings.

For 4,000 readings this is nothing. For 138,770 it is 19 billion covariances **per step**, and we need many steps. So the question of this page is: do we have to look at everything before we are allowed to correct something?

### Running example: The road in the air

Ships burn heavy fuel, and their engines put nitrogen dioxide ({abbr}`NO₂ (nitrogen dioxide)`) into the air. Over the open ocean there is not much else that does. The gas is gone after some hours, so it stays close to where the ships are. Thus, a busy lane is visible from space as a line in the air [@beirle2004].

One of the busiest runs just south of Sri Lanka, between Suez and Singapore. We look at a box of open ocean to the east of the island, as seen by the satellite Sentinel-5P [@vangeffen2022] in February 2023, and we ask: **where is the middle of the lane, how wide is it, and how sure are we?**

::::{figure}
:label: fig-gp-sdd-data

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Three views of a box of ocean east of Sri Lanka, 660 by 440 km: where it is, the noisy NO2 pixels of one day with gaps under clouds, and the mean of 24 days, where a dark band crosses the box from west to east near 6 degrees north"
}
:::

The real pixels, averaged in squares of 0.1°. On one day we can guess that there is a lane, but not where its edges are. Then look at all 24.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Box, 84 to 90° E and 4 to 8° N | | 664 × 442 | km |
| Pixels in 28 days | | 242,126 | — |
| of these, without a cloud in the way | | 162,184 | — |
| Readings, on 24 days | $N$ | 138,770 | — |
| Hidden for checking: 7, 14, 21 and 28 February | | 23,414 | — |
| Mean of the readings | $m$ | 8.5 | µmol/m² |
| What the lane adds to the air around it, roughly | | 5 | µmol/m² |
| Scatter of single pixels in the same place | | 6.4 | µmol/m² |

The last two rows are the difficulty. One pixel is about as wrong as the lane is strong. So we need a lot of them, and they are not on a grid, because the satellite passes a bit differently every day. This rules out the FFT of [5.1](#gp-fft) and the tables of [3.3](#gp-grid).

:::{admonition} Can't we just take the mean in squares?
:class: tip dropdown

For this picture, yes, and it is what the figure shows. But the mean in a square needs a choice for its size, and it doesn't know its neighbours. A square with 30 pixels looks as trustworthy as one with 80. And there is no answer to "how sure are we of the middle of the lane?". We keep it as the simple method to beat.
:::

:::{dropdown} Code: download a month of pixels

The files are public, on a server of Amazon, and need no login. Each orbit is 600 MB, but we only read the pieces that we need. This takes about half a minute.

```python
import re
from concurrent.futures import ProcessPoolExecutor

import fsspec
import h5py
import numpy as np
import requests

STORE = "https://meeo-s5p.s3.eu-central-1.amazonaws.com/"
COLUMN = "nitrogendioxide_tropospheric_column"


# the orbits that pass over the box start between 5:00 and 8:30 UTC
def orbits(day):
    prefix = f"OFFL/L2__NO2___/2023/02/{day:02d}/"
    listing = requests.get(f"{STORE}?list-type=2&prefix={prefix}", timeout=60).text
    names = re.findall(r"<Key>([^<]*\.nc)<", listing)
    return [
        (day, n) for n in names if 500 <= int(re.search(r"T(\d{4})\d\d_", n)[1]) <= 830
    ]


# one orbit → its pixels in the box: day, longitude, latitude, NO₂ in µmol/m²
def pixels(orbit):
    day, name = orbit
    web = fsspec.filesystem("http").open(STORE + name, block_size=2**20)
    with web, h5py.File(web) as file:
        product = file["PRODUCT"]
        # the second half of an orbit's rows holds the tropics
        lat, lon = (product[n][0, 2086:] for n in ("latitude", "longitude"))
        inside = (lat >= 4) & (lat < 8) & (lon >= 84) & (lon < 90)
        # quality of 75 % or more: no cloud in the way
        inside &= product["qa_value"][0, 2086:] >= 75
        no2 = 1e6 * product[COLUMN][0, 2086:][inside]
    return np.c_[np.full(no2.size, day), lon[inside], lat[inside], no2]


with ProcessPoolExecutor(8) as pool:
    names = [n for some in pool.map(orbits, range(1, 29)) for n in some]
    table = np.concatenate(list(pool.map(pixels, names)))
```
:::

:::{dropdown} Code: readings, and four hidden days

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

day, lon, lat, no2 = table.T
# four days are for checking
hidden = np.isin(day, [7, 14, 21, 28])
# km east and north of the corner at 84° E, 4° N
# (N, 2)
where = np.c_[(lon - 84) * 110.7, (lat - 4) * 110.6]
X = jnp.asarray(where[~hidden])
level = no2[~hidden].mean()
# readings minus their mean, µmol/m²
# (N,)
y = jnp.asarray(no2[~hidden] - level)
print(len(y), hidden.sum(), round(level, 2))  # 138770 23414 8.46
```
:::

(gp-sdd-idea)=
## The idea

**ELI5: tuning a choir.** Imagine a choir with 138,770 singers, and each one has a volume knob. For every seat in the hall we know how loud it should be. If you turn one knob, it changes a bit for everybody nearby. How do you find the right setting for all of them?

Conjugate gradients is the careful conductor. They walk to **every** seat, listen to the whole choir from there, write it all down, and only then turn all the knobs at once. It is a very good correction, but the walk takes an hour. Stochastic dual descent is the impatient one. They pick 512 seats at random, listen, and turn the knobs of these 512 singers right away. Then they pick 512 others. Each correction is a rough one, but by the time the careful conductor is done with their first walk, the impatient one has made 271 corrections. And the song is already easy to recognise.

:::{prf:algorithm} Stochastic dual descent
:label: gp-sdd-alg

**Input:** the readings $\vect{y}$, a way to compute single rows of $\mat{A}$, the number of rows $B$ per step, a momentum $\rho$, a share $\beta$ for the average, and the number of passes [@lin2024done].

1. Try a few random batches, and take the step length $\eta$ from the steepest one ([Step 4](#gp-sdd-step-4)).
2. Start with weights $\vect{v} = \vect{0}$, a speed $\vect{u} = \vect{0}$ and an average $\bar{\vect{v}} = \vect{0}$.
3. For each pass, shuffle the readings and cut them into batches of $B$. For each batch $\mathcal{I}$ ([Step 3](#gp-sdd-step-3)):
   1. Look a bit ahead, $\vect{w} = \vect{v} + \rho \vect{u}$, and compute what these readings still miss: $\mat{A}_{\mathcal{I}, :} \vect{w} - \vect{y}_{\mathcal{I}}$.
   2. Slow down everything, $\vect{u} \leftarrow \rho \vect{u}$, and correct the readings that we looked at: $\vect{u}_{\mathcal{I}} \leftarrow \vect{u}_{\mathcal{I}} - \eta (\mat{A}_{\mathcal{I}, :} \vect{w} - \vect{y}_{\mathcal{I}})$.
   3. Move, $\vect{v} \leftarrow \vect{v} + \vect{u}$, and average, $\bar{\vect{v}} \leftarrow \beta \vect{v} + (1 - \beta) \bar{\vect{v}}$ ([Step 5](#gp-sdd-step-5)).

**Output:** the weights $\bar{\vect{v}} \approx \mat{A}^{-1} \vect{y}$. The map is $\mu_* = m + \vect{k}_*^\top \bar{\vect{v}}$, as always.
:::

(gp-sdd-model)=
## The model

:::{prf:assumption} The mean February is a stationary Gaussian process
:label: gp-sdd-a1
:enumerator: A1

Let's assume that the air at place $\vect{x}$ holds a mean amount of {abbr}`NO₂ (nitrogen dioxide)` plus a part $f$ that doesn't change over the month, both in µmol/m²:

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{3} \frac{r}{\ell} \right) \exp\left( -\sqrt{3} \frac{r}{\ell} \right)
$$ (gp-sdd-eq-kernel)

where $r = \lVert \vect{x} - \vect{x}' \rVert$ is the distance in km, $\sigma_f$ the size of the variations and $\ell$ their reach.
:::

:::{aside}
**A1 breaks** because a lane is not the same in all directions: it is long from west to east and narrow from south to north. Two reaches, one for each direction, would describe it better.
:::

:::{prf:assumption} Each pixel has its own noise
:label: gp-sdd-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-sdd-eq-reading)

where $y_n$ is the reading with the mean $m$ taken off, and the $\varepsilon_n$ are independent.
:::

:::{aside}
**A2 breaks** with the wind. On a given day the gas is blown to one side, and then all pixels there are wrong together. In this data it is easy to see, and [we repair it below](#gp-sdd-days).
:::

As in 8.1, all we need are the weights of the readings

$$
\vect{v} = \mat{A}^{-1} \vect{y}
$$

$$
\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I} \in \mathbb{R}^{N \times N}
$$ (gp-sdd-eq-weights)

The three settings are fitted on 10,000 random pixels, where the exact score takes seconds: $\sigma_f = 1.63$ µmol/m², $\ell = 88$ km and $\sigma_\varepsilon = 6.46$ µmol/m². So the noise of a single pixel is four times larger than the signal.

(gp-sdd-step-1)=
### Step 1: One careful step looks at everything

Uses [Eq. %s](#gp-sdd-eq-weights).

The matrix $\mat{A}$ would take 154 GB, so we can't store it. We can compute its entries when we need them and forget them again, and this is what we did in 8.1. But then **every** step of conjugate gradients computes all of them again, to get one product with $\mat{A}$. On a machine with 4 cores this takes about 9 seconds.

How many steps do we need? The {term}`condition number <Condition number>` of our $\mat{A}$ is about 1,148 (this is scaled up from 10,000 of the readings). With the rate [from 8.1](#gp-cg-step-2) each step then only promises to remove 6 % of the error. A preconditioner can help a lot, and we will compare with one. But still, nothing comes out before we have looked at everything.

We will count the work in **passes**. One pass is $N^2$ covariances, so it is one step of conjugate gradients. A step which only looks at $B$ rows is $B / N$ of a pass:

::::{figure}
:label: fig-gp-sdd-rows

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "rows",
  "alt": "A square stands for the table of all pairs of readings. A few thin horizontal lines are the random rows that one step looks at. A slider changes their number from 16 to all 138,770"
}
:::

What one step has to compute. Move the slider to the right end to get back to conjugate gradients. The times are scaled from one pass, which took 9.3 seconds.
::::

(gp-sdd-step-2)=
### Step 2: The answer is the bottom of a bowl

Uses [Eq. %s](#gp-sdd-eq-weights).

To make many small corrections, we need something that they can make smaller. So we look for a function of the weights that has its lowest point at $\mat{A}^{-1} \vect{y}$. There are two natural ones.

The first is what you would write down if you came from regression: fit the readings, and punish a rough curve. This is called the **{term}`primal <Primal and dual>`** problem, and its slope is

$$
\mathcal{J}_\text{primal}(\vect{v}) = \frac{1}{2} \Vert \vect{y} - \mat{K} \vect{v} \Vert^2 + \frac{\sigma_\varepsilon^2}{2} \vect{v}^\top \mat{K} \vect{v}
$$

$$
\nabla \mathcal{J}_\text{primal}(\vect{v}) = \mat{K} (\mat{A} \vect{v} - \vect{y})
$$ (gp-sdd-eq-primal)

where $\mat{K} = \mat{K}_{XX}$. The second one looks less natural, but it is simpler. It is called the **dual** problem:

:::{important} The dual problem
$$
\mathcal{J}(\vect{v}) = \frac{1}{2} \vect{v}^\top \mat{A} \vect{v} - \vect{v}^\top \vect{y}
$$

$$
\nabla \mathcal{J}(\vect{v}) = \mat{A} \vect{v} - \vect{y}
$$ (gp-sdd-eq-dual)

Its slope is the residual $\vect{r} = \vect{y} - \mat{A} \vect{v}$ with a minus sign. At the bottom the slope is zero, and this is exactly the equation that we want to solve.
:::

Both have the same lowest point. But look at the slopes: the primal one is the dual one, multiplied by $\mat{K}$ once more. This matters because $\mat{K}$ treats the patterns very differently. A broad pattern, on which thousands of pixels agree, has a huge eigenvalue, and a fine one has nearly none. The steepness of the dual bowl is given by the eigenvalues of $\mat{A}$, and the one of the primal bowl by those of $\mat{K} \mat{A}$, so we have the same imbalance twice. The bowl becomes a narrow valley. The step length has to be small enough for the steep walls, and then we hardly move along the valley.

::::{figure}
:label: fig-gp-sdd-valleys

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "valleys",
  "alt": "Lines of equal height around the lowest point of a bowl, for two readings and their two weights. In the primal view the lines are a long narrow valley and 15 steps get almost nowhere. In the dual view the valley is wider and the steps move towards the bottom. A third view changes one weight at a time"
}
:::

Two readings, so there are only two weights. Bring the two readings closer together and compare the bowls. The noise is 1 µmol/m², and each path has the best fixed step length for its bowl.
::::

With 15 km between the two readings, the primal bowl is 312 times steeper across the valley than along it, and the dual one 6 times. @lin2024done could take steps up to 500 times longer with the dual on one of their data sets. The first version of this method [@lin2023sampling] still used the primal, and this is the main thing that changed.

(gp-sdd-step-3)=
### Step 3: Look at a few rows only

Uses [Eq. %s](#gp-sdd-eq-dual).

Now we can save work. The slope has one entry for each reading, and entry $i$ only needs row $i$ of $\mat{A}$:

$$
(\mat{A} \vect{v} - \vect{y})_i = \sum_{n=1}^{N} k(\vect{x}_i, \vect{x}_n) v_n + \sigma_\varepsilon^2 v_i - y_i
$$ (gp-sdd-eq-row)

So we pick $B$ random readings $\mathcal{I}$, compute only their entries, and set the others to zero:

$$
\vect{g} = \sum_{i \in \mathcal{I}} (\mat{A} \vect{v} - \vect{y})_i \, \vect{e}_i
$$

$$
\mathbb{E}[\vect{g}] = \frac{B}{N} (\mat{A} \vect{v} - \vect{y})
$$ (gp-sdd-eq-random)

where $\vect{e}_i \in \mathbb{R}^{N}$ is one at reading $i$ and zero elsewhere. On average this points in the same direction as the whole slope. A step with $\vect{g}$ changes the weights of $B$ readings, and leaves all the others alone.

How do we pick? @lin2024done draw new rows for every step. We shuffle all readings once per pass and cut the list into batches, so that everybody has their turn before somebody has a second one. This gives us something for free: the misses of one pass together are about as large as the residual of all readings, so we always know how far we are.

In deep learning we also use random batches, and there we have to make the steps smaller and smaller, because the noise of the batches never stops. Here something nicer happens. At the bottom **every** entry of the slope is zero, and not only the mean over them. So whichever rows we pick, $\vect{g} = \vect{0}$, and there is no noise left. The closer we get, the quieter it is. This is called {term}`multiplicative noise <Multiplicative noise>`, and because of it we can keep the same step length until the end.

:::{admonition} Take the random rows of everything, or of nothing
:class: warning

We know $\vect{y}$ and $\sigma_\varepsilon^2 \vect{v}$ for free, so it is tempting to use them for all readings, and the random rows only for the expensive part $\mat{K} \vect{v}$. This looks like less noise, but it is worse. The parts then no longer cancel at the bottom, and the noise stays. @lin2024done tried it.
:::

(gp-sdd-step-4)=
### Step 4: How long can a step be?

Uses [Eq. %s](#gp-sdd-eq-random).

This is the one number that we have to choose with care. If the step is too short we waste our time, and if it is too long the weights blow up. Let's see what one step of length $\eta$ does to the height of the bowl, without momentum. We write $\vect{g}_{\mathcal{I}} \in \mathbb{R}^{B}$ for the slopes of the chosen rows. Because $\mathcal{J}$ is quadratic, we can compute the change exactly:

$$
\mathcal{J}(\vect{v}_{j+1}) - \mathcal{J}(\vect{v}_j) = -\eta \Vert \vect{g}_{\mathcal{I}} \Vert^2 + \frac{\eta^2}{2} \vect{g}_{\mathcal{I}}^\top \mat{A}_{\mathcal{I} \mathcal{I}} \vect{g}_{\mathcal{I}}
$$ (gp-sdd-eq-change)

where $\mat{A}_{\mathcal{I} \mathcal{I}} \in \mathbb{R}^{B \times B}$ is the small piece of $\mat{A}$ between the chosen readings. The last term is at most $\frac{\eta^2}{2} \lambda \Vert \vect{g}_{\mathcal{I}} \Vert^2$, with $\lambda$ the largest eigenvalue of this piece. So each step goes down for sure as long as $\eta < 2 / \lambda$.

With the momentum $\rho$ of the next step, a correction is not over after it was made. It comes back with a factor $\rho$, then $\rho^2$, and so on, and in total it is $1 / (1 - \rho)$ times as long. We have hundreds of batches in a pass, so all of this has happened before the same rows have their turn again. Thus, it is this total length that has to stay below the limit:

$$
\frac{\eta}{1 - \rho} < \frac{2}{\lambda}
$$ (gp-sdd-eq-stride)

This is good news, because $\mat{A}_{\mathcal{I} \mathcal{I}}$ is only 512 × 512. We take four random batches before we start, compute the largest eigenvalue of each in a fraction of a second, and use the largest of them. To be on the safe side we stay at three quarters of the limit, $\eta = 1.5 (1 - \rho) / \lambda$.

:::{admonition} Where does this rule come from?
:class: tip dropdown

The first limit is exact. The second is an argument, not a proof, and we checked it on small problems. @lin2024done choose $\eta N$ by trying values on each data set (their step has a factor $N / B$ that we put into $\eta$). A step of $1 / \lambda$ together with $\rho = 0.9$, which looks careful, is five times too long by our rule. With 8,000 of our pixels and small batches it did blow up.
:::

:::{prf:assumption} The step is short enough for every batch
:label: gp-sdd-a3
:enumerator: A3

[Eq. %s](#gp-sdd-eq-stride) holds for all batches that we will draw, and not only for the few that we tried.
:::

:::{aside}
**A3 breaks** if the readings come in clusters. One batch may then have many readings in the same place, and its largest eigenvalue is much bigger than usual. You will notice, because the weights don't become a bit wrong but infinitely wrong.
:::

(gp-sdd-step-5)=
### Step 5: Keep some speed, and average the end

Uses [A3](#gp-sdd-a3).

Random rows alone bring us down, but on a bumpy way. Two old tricks make it smooth.

**Momentum.** We keep a part $\rho$ of the last movement and add the new correction to it. Corrections that point in the same direction from step to step add up, and those that change their sign cancel:

$$
\vect{u}_{j+1} = \rho \vect{u}_j - \eta \, \vect{g}(\vect{v}_j + \rho \vect{u}_j)
$$

$$
\vect{v}_{j+1} = \vect{v}_j + \vect{u}_{j+1}
$$ (gp-sdd-eq-momentum)

We use $\rho = 0.9$. The slope is taken at the place where the old speed would bring us, and not where we are. This is the version of Nesterov, and it brakes earlier. In deep learning, momentum is there to be faster. Here, with so many batches in a pass, it is mostly another way to take the same long step, but in ten small portions, and other batches can object in between.

**Average.** Each batch pushes the weights a bit to a different side. If we take a running mean over the last steps, these pushes cancel:

$$
\bar{\vect{v}}_{j+1} = \beta \vect{v}_{j+1} + (1 - \beta) \bar{\vect{v}}_j
$$ (gp-sdd-eq-average)

with $\beta = 100 / T$ for $T$ steps in total, so the mean goes over about the last hundredth of the steps, but never over more than one pass.

Let's see what they do. To have something that your browser can solve exactly, we take only the strip within 15 km of 87° E, and replace its 6,150 pixels by the means of 150 groups from south to north. This leaves a noise of about 1 µmol/m², and a problem that is small, but not an easy one (its condition number is 159).

::::{figure}
:label: fig-gp-sdd-descend

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "descend",
  "alt": "NO2 along 87 degrees east from 4 to 8 degrees north. Grey dots are means of pixels, with a peak near 5.8 degrees north. The exact curve is blue. The orange curve after a chosen number of passes is close to it after about 5 passes for the random rows, and still far from it for conjugate gradients"
}
:::

A cut across the lane, with real pixels. Give both methods the same amount of work, and compare them after 3 and after 10 passes.
::::

After 3 passes, conjugate gradients are 3.4 µmol/m² off, which is worse than the flat line that we started with (2.2). The random rows are 0.2 off. After 5 passes it is 1.7 against 0.12. But look also at 10 passes: now conjugate gradients have won, with 0.02 against 0.06, and they stay ahead. **Random rows are for the time before conjugate gradients converge.** If you can afford to wait for them, wait.

::::{figure}
:label: fig-gp-sdd-tricks

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "tricks",
  "alt": "Error against the number of passes on a logarithmic scale for four methods: random rows only, with momentum, with momentum and average, and conjugate gradients. A slider changes the length of the step"
}
:::

The same strip, with the length of a step as in [Eq. %s](#gp-sdd-eq-stride), so the limit for random rows alone is 2. With momentum we can go further here, because this small strip has only 15 batches in a pass and not 271. Make the steps longer until a curve blows up, and then switch to the weights.
::::

(gp-sdd-step-6)=
### Step 6: The map is done before the weights are

Uses [Eq. %s](#gp-sdd-eq-dual).

In the last figure you may have noticed something odd. After 10 passes the curve is right to 0.06 µmol/m², but the weights are still wrong by 36 %. How can wrong weights give the right map?

We look at one pattern at a time. Let $\vect{q}_i$ be the eigenvectors of $\mat{A}$, with eigenvalues $\lambda_1 \geq \lambda_2 \geq \dots$, and forget the random rows and the momentum for a moment. A plain step multiplies the error of the weights in pattern $i$ by $1 - \eta \lambda_i$. So after $j$ steps we have

$$
\vect{q}_i^\top (\vect{v}_j - \vect{v}) = -(1 - \eta \lambda_i)^j \, \vect{q}_i^\top \vect{v}
$$ (gp-sdd-eq-patterns)

Broad patterns have a large $\lambda_i$ and are done after a few steps. The finest ones have $\lambda_i \approx \sigma_\varepsilon^2$, and take the longest. Now we go from the weights to the map at the readings, which is a product with $\mat{K} = \mat{A} - \sigma_\varepsilon^2 \mat{I}$:

$$
\text{error of the map in pattern } i = (\lambda_i - \sigma_\varepsilon^2) \times \text{error of the weights in pattern } i
$$ (gp-sdd-eq-map-error)

So where the weights are the most wrong, the factor is almost zero. The weights that take forever are the ones that the map doesn't use.

::::{figure}
:label: fig-gp-sdd-patterns

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "patterns",
  "alt": "Two bar charts over the first 100 patterns from broad to fine. The upper one shows the share of each pattern's weight that is still missing, small for broad patterns and nearly all for fine ones. The lower one shows the effect on the curve, which is close to zero for the fine patterns"
}
:::

The patterns of the strip, for plain descent. After 10 passes nearly all of the fine weights are missing (top), and the curve hardly cares (bottom).
::::

This is also why the method is honest about what it doesn't know. Where there are a lot of pixels, the map is done early. Where there are few, for example under clouds that stayed for the whole month, the map is still close to the mean $m$, as if we had not looked yet [@lin2023sampling]. This is a harmless way to be wrong, as long as we know about it. How to put it into the error bar is the subject of [8.6](#gp-stopping).

:::{admonition} Then when do we stop?
:class: tip dropdown

Not when the residual is small. [Eq. %s](#gp-sdd-eq-map-error) says that a large residual can belong to a good map, and to compute the full residual costs one whole pass. We have two cheaper signs. The misses of the last pass, which we have computed anyway, tell us the size of the residual. And a few hundred places on the map cost little to predict, so we can look every pass if they still move. We stop when they move by less than a tenth of their error bar.
:::

:::{dropdown} Code: the descent, written out

```python
import kernellib as kl

# the best values: size and noise in µmol/m², reach in km
theta = {"size": 1.63, "reach": 88.3, "noise": 6.46}
# kernellib
kernel = kl.Matern(variance=theta["size"] ** 2, lengthscale=theta["reach"], nu=1.5)


# user
# v → A⁻¹ y,  A = K + σ_ε² I, from B random rows of A per step
# (N, 2), (N,) → (N,)
def dual_descent(key, X, y, noise_var, *, passes, batch=512, momentum=0.9):
    N = len(y)
    batches = -(-N // batch)
    key, trial = jax.random.split(key)
    # λ: the largest eigenvalue of A[I, I], over four batches
    tried = jax.random.choice(trial, N, (4, batch), replace=False)
    steep = max(jnp.linalg.eigvalsh(kernel(X[I], X[I]))[-1] for I in tried) + noise_var
    # η = 1.5 (1 − ρ) / λ
    stride = 1.5 * (1 - momentum) / steep
    # β: how much of the newest weights goes into the average
    share = max(100 / (passes * batches), 1 / batches)

    def step(state, I):
        v, u, v_mean = state
        # look a bit ahead: w = v + ρ u
        w = v + momentum * u
        # what these rows still miss: A[I, :] w − y[I]
        miss = kernel(X[I], X) @ w + noise_var * w[I] - y[I]
        # u ← ρ u − η miss, only at the rows we looked at
        u = (momentum * u).at[I].add(-stride * miss)
        v = v + u
        return (v, u, v_mean + share * (v - v_mean)), None

    state = (jnp.zeros(N), jnp.zeros(N), jnp.zeros(N))
    for key in jax.random.split(key, passes):
        # shuffle the readings, and cut them into batches; the last one is filled up
        order = jnp.resize(jax.random.permutation(key, N), (batches, batch))
        state, _ = jax.lax.scan(step, state, order)
    return state[-1]
```

On 4,000 of our pixels and after 30 passes, its map agrees with the exact one to better than 0.00001 µmol/m².
:::

(gp-sdd-step-7)=
### Step 7: Samples for the price of one, and no score

Uses [Eq. %s](#gp-sdd-eq-weights).

So far we only have the map. For "how sure are we of the middle of the lane?" we need samples, because the middle is where the map has its maximum, and [an error bar can't answer this](#gp-matheron). By Matheron's rule, a sample of the posterior is a draw $f_0$ from the prior plus the correction for its miss:

$$
\vect{f} = \vect{f}_0 + \mat{K}_{*X} \mat{A}^{-1} (\vect{y} - \vect{y}_0)
$$ (gp-sdd-eq-sample)

where $\vect{y}_0$ are the pretend readings of this draw, with their own noise. This is one more solve with the **same** matrix. The expensive part of a step is to compute the rows of $\mat{A}$, and they don't depend on the right side. So we solve for the map and for 64 samples at once: we compute the rows once and multiply them with 65 columns instead of one. How to get $f_0$ at 138,770 places is shown in [8.2](#gp-pathwise).

And the score? Here we have to be careful. Its first part $\vect{y}^\top \mat{A}^{-1} \vect{y}$ comes with the weights, but the second part $\log \vert \mat{A} \vert$ doesn't. Conjugate gradients give it as a by-product, from the numbers that they compute on the way ([8.1](#gp-cg-step-5)). Random rows don't. What they can give are the **slopes** of the score, because these need only solves with random probes ([8.1](#gp-cg-step-6), and @lin2024improving compare the solvers for this). For our lane, we do something simpler: we fit the three settings on 10,000 random pixels, where the exact score takes seconds, and then keep them.

(gp-sdd-result)=
## What we get

(gp-sdd-days)=
### First a repair: a field for each day

Uses [A2](#gp-sdd-a2).

Before we solve anything big, we can check [A2](#gp-sdd-a2) with the pixels alone. If each pixel had its own noise, then the mean of one day over a square of 0.5° would differ from the mean of the month by about 0.6 µmol/m². In the real pixels it is 2.0. The pixels of one day move together, because the wind moves the gas, and because errors of the satellite stay the same along an orbit.

So we give each day $d$ a field of its own, on top of the one that stays for the whole month:

$$
y_n = f(\vect{x}_n) + g_{d_n}(\vect{x}_n) + \varepsilon_n
$$

$$
\operatorname{cov}(y_n, y_m) = k(\vect{x}_n, \vect{x}_m) + [d_n = d_m] \, k_g(\vect{x}_n, \vect{x}_m) + [n = m] \, \sigma_\varepsilon^2
$$ (gp-sdd-eq-days)

where $d_n$ is the day of reading $n$, $k_g$ is a Matérn like $k$ with its own size and reach, and $[\cdot]$ is 1 if the statement is true and 0 otherwise. This is [a sum of kernels](#gp-sums), and here we see what is nice about our solver: it only asks for rows. The new matrix has no structure that we could use, and nothing has to be derived again. A row costs a bit more, that's all.

| Fitted on 10,000 pixels | Symbol | One field | With a field for each day | Unit |
|:--|:--|--:|--:|:--|
| Size of the variations | $\sigma_f$ | 1.63 | 1.50 | µmol/m² |
| Reach | $\ell$ | 88 | 89 | km |
| Noise of a pixel | $\sigma_\varepsilon$ | 6.46 | 6.02 | µmol/m² |
| Size of a day's field | | — | 2.46 | µmol/m² |
| Reach of a day's field | | — | 136 | km |
| Score | | −32,919 | −32,494 | nats |

The second model is better by 426 nats, which is a lot. And look at the sizes: what changes from day to day is larger than the thing we are looking for. From here on we use the second model, and keep the first one to compare.

### The lane

::::{figure}
:label: fig-gp-sdd-lane

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "lane",
  "alt": "A map of the part of NO2 that stays for the whole month, after 1, 5 and 30 passes. A dark band crosses the box from west to east near 5.7 degrees north. Two more views show the middle of the lane with its range, and a cut at 87 degrees east with 64 samples"
}
:::

What stays when the days are taken out. Compare 1 pass with 30, and then look at the middle of the lane and at the cut.
::::

| At 87° E | Best guess | 95 % of the samples | Unit |
|:--|--:|--:|:--|
| Middle of the lane | 5.71 | 5.65 to 5.76 | ° N |
| Width at half its height | 96 | 77 to 115 | km |
| {abbr}`NO₂ (nitrogen dioxide)` above the air around it | 5.4 | 4.6 to 6.6 | µmol/m² |

So we know the middle to about 6 km, from pixels that are each more wrong than the lane is strong. It is not a straight line: from the western end of the box to the eastern one it moves from 5.64 to 5.89° N. (The samples are a bit stronger than the best guess, because the best guess is smooth, and the highest point of a bumpy curve is higher.)

And the two sides of the lane are not the same. To the north the gas falls to half its height within 36 km (29 to 45), and to the south it takes 62 km (45 to 82). In February the wind here usually blows from the north-east. So this is what we would expect: we see the ships, and what the wind makes of their smoke.

(gp-sdd-test)=
### Can we trust it?

There are three things to check, and only one of them is about the solver.

**Is the descent right?** On 10,000 random pixels we can compute the exact answer. The map from random rows has to agree with it, and the difference should be small against the error bar, which is 0.71 µmol/m² there.

| 10,000 pixels, against the factor | 1 pass | 5 passes | 30 passes |
|:--|--:|--:|--:|
| Error of the map, compared with the error bar | 68 % | 13 % | less than 0.01 % |
| Error of the spread of 64 samples | 18 % | 2 % | less than 0.01 % |

So it goes to the exact answer. One pass is only 20 steps here, which is not a lot. On all pixels it is 271.

**Is it faster on all pixels?** Now all three methods get the same 138,770 pixels. We compare their maps with the final one, where the descent and the prepared version agree to 0.001 µmol/m², and with the four hidden days. A single hidden pixel is mostly noise, so we take means over squares of 20 km. The prepared version uses 500 random pixels for its preconditioner.

::::{figure}
:label: fig-gp-sdd-race

:::{anywidget} figures/sdd.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "Distance from the final map against the number of passes, on a logarithmic scale. Stochastic dual descent is close after one pass and stays in front, conjugate gradients prepared with 500 pixels need about eight passes to get there, and plain conjugate gradients first move away from the answer. With one field for the month, the prepared ones are in front"
}
:::

The race on all pixels. Start with the field for each day, and then switch to one field for the month, where the order is another one.
::::

| Distance from the final map, µmol/m² | 1 pass | 3 passes | 5 passes | 10 passes |
|:--|--:|--:|--:|--:|
| Stochastic dual descent | 0.20 | 0.077 | 0.040 | 0.009 |
| Conjugate gradients, prepared with 500 pixels | 2.94 | 1.05 | 0.48 | 0.084 |
| Conjugate gradients, prepared with 2,000 pixels | 0.52 | 0.10 | 0.021 | less than 0.001 |
| Conjugate gradients, plain | 14 | 35 | 34 | 6.15 |

One pass takes 14 seconds, and after it the descent is 0.20 µmol/m² away from the final map. This is less than half of the error bar, which is about 0.5, so for a first look we could stop here. Conjugate gradients with 500 pixels need 8 passes to get this close. Until then their map is worse, and after the first pass it is even worse than no map at all: on the hidden days it is wrong by 4.7 µmol/m², and a flat map by 3.9.

But 500 pixels were our choice. With 2,000 of them the preparation is better, and conjugate gradients catch up after 4 passes and are ahead from then on. So the fair answer is: the descent wins the first few passes, and a good preconditioner wins the long run. For 2,000 pixels we have to store a table of 138,770 × 2,000 numbers, which is 2.2 GB. The descent stores nothing like that, and we didn't have to try two versions of it.

:::{admonition} But the simple mean?
:class: tip dropdown

Means in squares of 0.25° predict the hidden days with an error of 3.15 µmol/m², in a few milliseconds. Our map has 3.26. So if all you want is a picture of the month, take the mean. The error on the hidden days is mostly the weather of these days, which no map of the month can know. What we paid for is the rest of this section: how sure we are, and where the middle is.
:::

**When does it turn around?** With one field for the whole month, the prepared version wins: after 3 passes it is 0.005 µmol/m² from its final map, and the descent 0.066. There 500 pixels are enough to say nearly everything about one smooth field. But a field for each day means 25 fields, and then there are only 20 pixels for each of them.

So it is a question of how much there is to know. To test this, we go back to one field and make its reach shorter, on 10,000 pixels and with less noise, so that the equations are about as hard as for all of them:

| Distance from the exact map, µmol/m² | Method | 1 pass | 3 passes | 5 passes | 10 passes |
|:--|:--|--:|--:|--:|--:|
| Reach 88 km | descent | 1.45 | 0.80 | 0.34 | 0.066 |
| | prepared | 0.20 | 0.008 | less than 0.001 | less than 0.001 |
| Reach 30 km | descent | 2.76 | 0.72 | 0.17 | 0.009 |
| | prepared | 2.36 | 0.67 | 0.19 | 0.008 |
| Reach 10 km | descent | 2.49 | 0.50 | 0.10 | 0.002 |
| | prepared | 6.00 | 1.67 | 0.63 | 0.046 |

At 30 km they are about equal, and at 10 km the descent wins at every number of passes. When no small group of readings can stand in for the others, there is not much to prepare with.

**Is the model right?** We ask the hidden days, and count how many of the 1,150 squares are inside their 95 % range:

| Hidden days | One field | With a field for each day |
|:--|--:|--:|
| Error of the squares, µmol/m² | 3.15 | 3.26 |
| What the model expects, µmol/m² | 1.80 | 3.01 |
| Squares inside their 95 % range | 74 % | 95 % |

With one field the error bars are too narrow: only 74 % of the squares are inside, and every fourth one is not. It is not the solver's fault: a better solver only brings us to the same wrong error bar earlier. With a field for each day they are about right. On the 7th and the 14th the air was cleaner than usual, by about 2 µmol/m² over the whole box, and only the second model knows that a day can do this.

(gp-sdd-cost)=
## What it costs

For $N$ readings, $B$ rows per step and $S$ samples:

| | Factor | Conjugate gradients | Stochastic dual descent |
|:--|--:|--:|--:|
| One step | — | $N^2$ | $N B$ |
| Steps in one pass | — | 1 | $N / B = 271$ |
| Memory | $N^2$, 154 GB | $N$, plus the rows of one block | $N B$, 0.28 GB in single precision |
| Time of a step, 4 cores | — | about 9 s | 0.034 s |
| Time of 30 passes | — | 5 min | 5 min |
| With $S$ samples | $N^2 S$ more | the same rows for all | the same rows for all |
| Gives the score | yes | yes, with probes | only its slopes |
| We have to choose | nothing | a tolerance, a preconditioner | a step length, the passes |

The time of a pass is measured, on all pixels, with one field and for one right side, and the time of a step follows from it. With a field for each day a pass takes 14 seconds instead of 9. How many passes we need is the more important question, and it depends on the field, as we have seen.

(gp-sdd-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-sdd-a1), the same reach in all directions | a lane is long and narrow | two reaches. The descent doesn't change |
| [A1](#gp-sdd-a1), nothing changes in a month | ships change their route | time as a third coordinate, still without a grid |
| [A2](#gp-sdd-a2), independent noise | the wind moves a whole day | a field for each day, [as above](#gp-sdd-days). The rows cost a bit more |
| [A3](#gp-sdd-a3), the step is short enough | readings in clusters, or a batch with bad luck | a shorter step. Or no step length at all: solve each small block, as in the box below |
| Large noise, which we used in [Step 6](#gp-sdd-step-6) | $\sigma_\varepsilon \ll \sigma_f$, for example tide gauges | the fine patterns then matter for the map. Prepared conjugate gradients |

:::{admonition} A relative without a step length: ADASAP
:class: tip dropdown

In [Step 4](#gp-sdd-step-4) we moved along the slope of the chosen rows. We could also solve their small system $\mat{A}_{\mathcal{I} \mathcal{I}}$ and make these rows right at once, given all the others. This is a {term}`block solve <Block solve>`, and there is no step length to choose. For large blocks it is too expensive, so @rathore2025 replace the block by a cheap approximation (the Nyström one of [8.1](#gp-cg-step-4)), add momentum, and share the work between several GPUs. They call it ADASAP, and report a data set with more than 300 million readings. They can also show that the map converges fast along the broad patterns, whatever the condition number is, and this fits to what we saw in [Step 6](#gp-sdd-step-6).
:::

(gp-sdd-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Less than about 10,000 readings | a factor. It is exact, and gives the score |
| A grid, a chain or a sparse precision | one of [the four forms](#gp-start). No solver can beat them |
| A product that is fast by itself, for example with an FFT or [a grid with holes](#gp-holes) | [conjugate gradients](#gp-cg). A few rows would not be cheaper than all of them |
| Scattered readings of one smooth field | [prepared conjugate gradients](#gp-cg-step-4), with a few hundred readings to prepare |
| Scattered noisy readings with small features, or many fields in a sum, and time for a few passes only | random rows, this page |
| You don't know which of the two you have | random rows. There is nothing to prepare, and they come close in both cases after a few passes |
| You need the score to compare models | conjugate gradients with probes |

The third row is easy to forget. Random rows only save something if the cost is in the entries of the matrix. With an FFT the whole product costs as much as a handful of rows.

(gp-sdd-code)=
## In our libraries

You don't have to write the loop [above](#gp-sdd-step-6) yourself. `StochasticDualDescentSolver` in gaussx is this algorithm as a solver strategy: it finds its own step length and takes one or many right sides. And it asks an operator for **rows**, with `submatrix`, where all our other solvers ask for products. The kernels of pyrox-gp and kernellib know how to answer.

:::{dropdown} Code: the map

```python
import gaussx as gx
import pyrox_gp as px

# gaussx: the same descent, as a solver that a model can hold
solver = gx.StochasticDualDescentSolver(
    jax.random.key(0), passes=30, batch_size=512, throw=False
)
# pyrox-gp: the prior, conditioned on all readings: v ≈ A⁻¹ y
prior = px.GPPrior(kernel, X, solver=solver, matrix_free=True)
posterior = prior.condition(y, jnp.asarray(theta["noise"] ** 2))

# km east and north, every 0.1°
# (N_*, 2)
east, north = np.meshgrid(11.07 * (np.arange(60) + 0.5), 11.06 * (np.arange(40) + 0.5))
places = jnp.stack([east.ravel(), north.ravel()], axis=-1)
# pyrox-gp: μ_* = m + K_*X v
# (N_*, 2) → (N_*,)
lane = level + posterior.predict_mean(places)
```

After the last pass the solver compares its misses with a tolerance and raises an error if they are too large. We switch this off with `throw=False`, because we have just learned that a map can be good with a large residual. But then it is your job to check.
:::

The samples need nothing new:

:::{dropdown} Code: the samples

```python
# pyrox-gp
# f = f₀ + K_*X A⁻¹ (y − y₀), for 64 draws f₀
# (N_*, 2) → (64, N_*)
sampler = px.PathwiseSampler(posterior, n_features=2048)
samples = level + sampler.sample_paths(jax.random.key(1), n_paths=64)(places)
```
:::

(gp-sdd-end)=
## What to take away

An iterative solver doesn't need the whole table at each step. A few random rows are enough to know in which direction to go, and since every row agrees at the solution, the randomness disappears by itself. Three choices make it work: the dual bowl and not the primal one, a step that is as long as the batch allows, and momentum with an average at the end. It is not always the fastest method. For one smooth field, a good preconditioner is better. But when the model got a field for each day, it was the descent that had a good map after one pass, and the preconditioner had to be four times larger to catch up.

But the more important lesson is about the map. We don't want the weights, we want the map, and the map only uses the broad patterns. Descent finds them first. So you can stop long before the equations are solved, as long as you remember where the map has not been filled in yet. In [the next tutorial](#gp-stopping) we put this into the error bar.

::::{dropdown} Words and symbols on this page

:::{glossary}
Primal and dual
: Two functions of the weights with the same lowest point. The primal one measures the fit to the readings, and the dual one has the residual as its slope.

Multiplicative noise
: Randomness that is proportional to the distance from the solution, so it goes to zero when we arrive.

Pass
: The work of looking at all pairs of readings once. One step of conjugate gradients.

Block solve
: Making a group of weights exactly right while the others are held fixed.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $B$, $S$, $T$ | readings, rows per step, samples, steps in all passes | — | — |
| $\vect{y}$, $m$ | readings minus their mean, and the mean | $\mathbb{R}^{N}$, $\mathbb{R}$ | µmol/m² |
| $\sigma_f$, $\ell$, $\sigma_\varepsilon$ | size and reach of the variations, noise of a pixel | $\mathbb{R}$ | µmol/m², km, µmol/m² |
| $\mat{K} = \mat{K}_{XX}$, $\mat{A}$ | covariance of the field at the readings, and of the readings | $\mathbb{R}^{N \times N}$ | (µmol/m²)² |
| $\vect{v}$, $\vect{v}_j$, $\bar{\vect{v}}_j$ | exact weights, weights after $j$ steps, and their running mean | $\mathbb{R}^{N}$ | (µmol/m²)⁻¹ |
| $\vect{u}_j$ | speed: the last movement of the weights | $\mathbb{R}^{N}$ | (µmol/m²)⁻¹ |
| $\mathcal{I}$, $\vect{g}$ | the random readings of one step, and the slope that they give | $B$ indices, $\mathbb{R}^{N}$ | —, µmol/m² |
| $\eta$ | step length | $\mathbb{R}$ | (µmol/m²)⁻² |
| $\lambda$ | largest eigenvalue of the piece of $\mat{A}$ between the rows of a batch | $\mathbb{R}$ | (µmol/m²)² |
| $\rho$, $\beta$ | momentum, and share of the newest weights in the mean | $\mathbb{R}$ | — |
| $\mathcal{J}$ | the dual problem | $\mathbb{R}^{N} \to \mathbb{R}$ | — |
| $\lambda_i$, $\vect{q}_i$ | eigenvalues and eigenvectors of $\mat{A}$ | $\mathbb{R}$, $\mathbb{R}^{N}$ | (µmol/m²)², — |
| $\vect{f}_0$, $\vect{y}_0$ | a draw from the prior, and its pretend readings | $\mathbb{R}^{N_*}$, $\mathbb{R}^{N}$ | µmol/m² |
::::
