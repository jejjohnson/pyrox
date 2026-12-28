---
title: "15.1 · Side by side: many GPs at once"
subtitle: "Gaussian processes · vectors of GPs"
short_title: "15.1 Side by side"
description: "A satellite looks at irrigated fields in Kansas for a year, and clouds are often in the way. Every pixel gets a Gaussian process of its own, 16,384 of them. We write the loop in four ways, from 94 seconds down to 0.12, and then ask which settings a pixel should use: the same as all others, its own, or something in between."
label: "gp-batch"
date: "2026-12-28"
keywords: ["Gaussian processes", "batch", "vmap", "independent outputs", "hyperparameters", "Sentinel-2", "NDVI", "gap filling", "pyrox"]
abbreviations:
  GP: Gaussian process
  NDVI: normalised difference vegetation index
---

+++ {"part": "abstract"}

In remote sensing we almost never have one time series. We have one for each pixel, and that's a lot of Gaussian processes. In principle this is just a loop. In practice the loop can take a minute and a half, or a tenth of a second, for the same numbers. This page is about what you have to do for that: give all pixels the same shape, run them as one batch, and don't factorise the same matrix twice. Then we come to the question that is not about speed. Should all pixels have the same settings, or each one its own? We try both on a year of satellite images over fields in Kansas, and also a third way, where the pixels are a group. The settings turn out to be a nice map by themselves.

+++

(gp-batch-problem)=
## The problem

Let's say that you have many series that don't tell you anything about each other, or you don't want to model how they do. This is the first row of the [table of Part IV](#gp-part-4): functions which are not tied at all. There's no new theory in it. But there are two things to decide, and both matter:

- **How do I run them?** A loop is correct and slow.
- **What do they share?** Even if the functions are independent, their settings don't have to be.

### Running example: Green circles in Kansas

The southwest of Kansas is dry, and the farmers pump water from the ground. A long arm with sprinklers turns around the middle of each field, so the fields are circles of 800 m. Sentinel-2 [@drusch2012] comes by every five days. From its red and its infrared channel we get the vegetation index NDVI [@tucker1979], which is about 0.2 for bare ground and 0.9 for dense plants. **When was each field green, and how often was it harvested?** The problem is that we only see it when there's no cloud.

::::{figure}
:label: fig-gp-batch-data

:::{anywidget} figures/batch.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a satellite image of a box of 5 by 5 kilometres with green and pale circles, half of it grey from clouds. On the right the 40 clear looks at one pixel over the year, which rise from 0.25 in January to 0.9 in June, fall to 0.4 in July and rise again"
}
:::

Real data, 70 passes in 2023. The picture shows every second pixel. Go through the passes, and tap a field.
::::

The box has 128 × 128 pixels of 40 m, so 16,384 series. A pixel has between 36 and 47 clear looks out of 70, and the clouds are different for each of them. A single one of these GPs is a small problem. There are just very many.

:::{dropdown} Code: a year of one box

You also need `rasterio` for this one.

```python
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import rasterio  # reads a piece of a file over the network
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

WEST, NORTH, WIDE, SIDE = 322600, 4180960, 5120, 64  # m (UTM zone 14 N), m, pixels of 80 m
ask = {"collections": ["sentinel-2-c1-l2a"], "intersects": {"type": "Point", "coordinates": [-101.0, 37.77]}, "limit": 250}
ask["datetime"] = "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z"
call = urllib.request.Request("https://earth-search.aws.element84.com/v1/search", json.dumps(ask).encode(), {"content-type": "application/json"})
passes = json.loads(urllib.request.urlopen(call, timeout=120).read())["features"]
passes = sorted((s for s in passes if s["properties"]["grid:code"] == "MGRS-14SLG"), key=lambda s: s["properties"]["datetime"])


def look(scene):
    bands = []
    for name in ("red", "nir08", "scl"):
        with rasterio.open(scene["assets"][name]["href"]) as file:
            box = from_bounds(WEST, NORTH - WIDE, WEST + WIDE, NORTH, file.transform)
            how = Resampling.nearest if name == "scl" else Resampling.average
            bands.append(file.read(1, window=box, out_shape=(SIDE, SIDE), resampling=how).astype(float))
    red, infrared = 1e-4 * bands[0] - 0.1, 1e-4 * bands[1] - 0.1
    clear = np.isin(bands[2], (4, 5, 6)) & (bands[0] > 0)  # plants, bare ground, water
    return np.where(clear, (infrared - red) / (infrared + red), np.nan)


with ThreadPoolExecutor(12) as pool:
    green = np.array(list(pool.map(look, passes))).reshape(len(passes), -1).T  # (pixels, passes)
new_year = np.datetime64("2023-01-01")
day = np.array([(np.datetime64(s["properties"]["datetime"][:10]) - new_year).astype(int) for s in passes], float)
clear = np.isfinite(green)
print(f"{green.shape[0]} pixels, {len(day)} passes, {clear.sum(1).min()} to {clear.sum(1).max()} clear looks at a pixel")
```
:::

(gp-batch-idea)=
## The idea

**ELI5: baking cookies.** You can bake 48 cookies one after the other. Each time you heat up the oven, put in one cookie, take it out, and let the oven get cold again. Or you put all of them on the same tray. For this they have to fit on the tray, so you give them the same size. And if you have 48 people with different tastes, you still have to choose the recipe: one for all, one for each, or a basic dough with small changes.

:::{prf:algorithm} Many GPs at once
:label: gp-batch-alg

**Input:** $P$ series, each with its own days and values.

1. Push the readings of each series to the front, and fill up the rest with empty slots. Now all have the same shape ([Step 2](#gp-batch-step-2)).
2. Write the evidence of *one* series, and let `vmap` turn it into the function for all of them.
3. Decide what the settings share ([Step 4](#gp-batch-step-4)): everything, nothing, or a group.
4. If the settings are shared, look for series with the same days. They have the same matrix, and one factor is enough ([Step 3](#gp-batch-step-3)).

**Output:** a function with an error bar for each series.
:::

(gp-batch-model)=
## The model

:::{prf:assumption} One pixel
:label: gp-batch-a1
:enumerator: A1

$$
f_p(t) \sim \mathcal{GP}\left( \mu, \; \sigma_0^2 + \sigma_p^2 \exp\left( -\frac{|t - t'|}{\tau_p} \right) \right)
$$ (gp-batch-eq-prior)

$f_p$ is the index of pixel $p$ over the year. Its level is somewhere around $\mu = 0.45$, give or take $\sigma_0 = 0.3$, and around this level it moves by $\sigma_p$ and remembers for about $\tau_p$ days.
:::

This is a Matérn-1/2 kernel, the roughest one. A harvest takes a day, so the curve has jumps, and we shouldn't ask for a smooth one. We tried the smoother Matérn-3/2 too. It predicts hidden looks worse, by 0.05 nats for each of them.

:::{prf:assumption} A look
:label: gp-batch-a2
:enumerator: A2

$$
y_{pn} = f_p(t_{pn}) + \varepsilon_{pn}, \qquad \varepsilon_{pn} \sim \mathcal{N}(0, \sigma^2)
$$ (gp-batch-eq-noise)

with $\sigma = 0.02$, for all pixels.
:::

It's the same instrument for everybody, so we give all of them the same noise. We also don't have to learn it. In winter nothing grows, and two looks that are five days apart differ by about that much.

:::{prf:assumption} No ties
:label: gp-batch-a3
:enumerator: A3

Given the settings, the functions $f_1, \dots, f_P$ are independent.
:::

:::{aside}
**A3 is wrong here,** and we know it: two pixels of the same field do the same. We leave this information on the table. Using it is the topic of [15.2](#gp-mixed).
:::

(gp-batch-step-1)=
### Step 1: Independent means a sum

Uses [A3](#gp-batch-a3).

In [Part IV's opening](#gp-many-step-2) we made several functions into one, with the number of the function as an extra input. For independent functions the kernel is zero between different $p$, so the large covariance has only blocks on its diagonal:

$$
\mat{A} = \begin{pmatrix} \mat{A}_1 & & \\ & \ddots & \\ & & \mat{A}_P \end{pmatrix}, \qquad \mat{A}_p = \mat{K}_p + \sigma^2 \mat{I}
$$ (gp-batch-eq-blocks)

The inverse of such a matrix has the same blocks, and the log-determinant is a sum. So the evidence is one too:

$$
\log p(\mat{Y}) = \sum_{p=1}^{P} \log \mathcal{N}(\vect{y}_p \mid \mu \vect{1}, \; \mat{A}_p)
$$ (gp-batch-eq-sum)

As *one* GP we would have 680,000 readings, and the full matrix would take 3.7 TB. As blocks we need 16,384 matrices of at most 47 × 47. Of course nobody would do the first one. But it's good to know that it's the same thing, since everything from Parts I to III is valid for each block.

(gp-batch-step-2)=
### Step 2: Give them the same shape

Uses [Eq. %s](#gp-batch-eq-sum).

A computer is fast if it does the same thing many times on numbers that lie next to each other. Python doesn't work like this. For each pixel it has to find out again what to do, and this takes longer than the actual work. With JAX we compile the function of one pixel, and `jax.vmap` adds an axis for the pixels to it. But an array is a rectangle, and our pixels have a different number of looks. So we fill up the rows with **empty slots**.

What do we put into the matrix for an empty slot? It must not change anything. So we give it a variance of one, no covariance with the others, and a reading that is exactly the mean:

$$
\mat{A}_p = \begin{pmatrix} \mat{K}_p + \sigma^2 \mat{I} & \mat{0} \\ \mat{0} & \mat{I} \end{pmatrix}, \qquad \vect{y}_p - \mu \vect{1} = \begin{pmatrix} \vect{r}_p \\ \vect{0} \end{pmatrix}
$$ (gp-batch-eq-pad)

where $\vect{r}_p$ are the real readings minus the mean. The factor of an identity is the identity, so the real part never notices. In the evidence each empty slot leaves $-\frac{1}{2} \log 2 \pi$, which we take off again. It is exact, and not an approximation with a huge noise.

::::{figure}
:label: fig-gp-batch-pack

:::{anywidget} figures/batch.mjs
:css: figures/start.css

{
  "figure": "pack",
  "alt": "Fourteen rows for fourteen pixels. With a column for each pass, a green box is a clear look and an empty box a cloud, and about 40 percent are empty. With the looks pushed to the front, nearly all boxes are full and the rows are 45 long and not 70"
}
:::

Fourteen of our pixels. Push the looks to the front, and see what it does to the size of the matrix.
::::

The obvious rectangle has a column for each pass. It's better to push the looks to the front. Then the rows are only as long as the longest series, and since a factor costs $N^3 / 3$ steps, this is three to four times less work.

:::{dropdown} Code: the evidence of one pixel, and then of all of them

```python
import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
from kernellib.functional import matern_kernel

jax.config.update("jax_enable_x64", True)
LEVEL, SPREAD, NOISE = 0.45, 0.3, 0.02

# the clear looks to the front of each row, and a 1 for each of them
order = np.argsort(~clear, axis=1, kind="stable")[:, : clear.sum(1).max()]
there = np.take_along_axis(clear, order, 1)
days = jnp.asarray(day[order])
looks = jnp.asarray(np.where(there, np.take_along_axis(green, order, 1), LEVEL))
there = jnp.asarray(there, float)


def kernel(s, t, size, memory):
    return SPREAD**2 + matern_kernel(s[:, None], t[:, None], size**2, memory, 0.5)


def evidence(size, memory, days, looks, there):
    """log p(y) of ONE pixel. An empty slot has the variance one and no link to the rest."""
    A = kernel(days, days, size, memory) * there * there[:, None]
    A = A + jnp.diag(jnp.where(there > 0, NOISE**2, 1.0))
    A = lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)
    empty = 0.5 * jnp.log(2 * jnp.pi) * (1 - there).sum()
    return gi.gaussian_log_prob(jnp.zeros(len(looks)), A, looks - LEVEL) + empty


# all pixels, and then all settings
sizes, memories = (a.ravel() for a in np.meshgrid(np.geomspace(0.04, 0.6, 9), np.geomspace(3.0, 1000.0, 15), indexing="ij"))
pixels = jax.vmap(evidence, (None, None, 0, 0, 0))
table = np.asarray(jax.jit(lambda: jax.lax.map(lambda s: pixels(*s, days, looks, there), (sizes, memories)))()).T
print("evidence of every pixel for every pair of settings:", table.shape)
```

`evidence` doesn't know that there's more than one pixel. The first `vmap` is over the pixels, and `lax.map` goes through the settings one after the other, which keeps the memory small. We need this table in [Step 4](#gp-batch-step-4).
:::

**Watch the memory.** The batch holds all matrices at the same time. For our box this is 290 MB, but for a full Sentinel-2 tile with pixels of 10 m it's 2 TB. So we go through the pixels in pieces of 256. The compiled function stays the same.

(gp-batch-step-3)=
### Step 3: Don't factorise the same matrix twice

Uses [Eq. %s](#gp-batch-eq-pad).

Look at $\mat{A}_p$ again. The values of the index are not in it. It only depends on the days and on the settings. So if two pixels share their settings *and* their days, they have the same matrix, and we need only one factor for both. The readings are then two columns on the right side:

$$
\mat{M} = \mat{K}_* \mat{A}^{-1} \begin{pmatrix} \vect{r}_1 & \vect{r}_2 & \cdots \end{pmatrix}
$$ (gp-batch-eq-columns)

where $\mat{K}_*$ is the covariance between the days that we want and the days that we have, and the columns of $\mat{M}$ are the means. If there are no gaps at all, then *one* factor is enough for the full image. Here we have clouds. But clouds are large, and pixels next to each other are usually under the same one. Among our 16,384 pixels there are only 1,687 different patterns.

::::{figure}
:label: fig-gp-batch-speed

:::{anywidget} figures/batch.mjs
:css: figures/start.css

{
  "figure": "speed",
  "alt": "Four bars on a logarithmic axis. A loop in Python takes 94 seconds, a loop around a compiled function 7.3 seconds, one compiled batch 1.0 seconds, and one factor for each pattern of clouds 0.12 seconds"
}
:::

Measured on 4 cores: the mean of each pixel on the 70 days, with shared settings. The two loops were timed on 64 pixels and multiplied.
::::

- **Compiling** removes most of the time that Python needs to think, 13 times.
- **The batch** gives another factor of 7.
- **Not doing the work** gives another factor of 8, and for this one we didn't even use JAX.

The last one only works with shared settings. This is a reason to like them, but not yet a good one.

:::{dropdown} Code: one factor for each pattern

```python
shared = table.sum(0).argmax()  # one pair of settings for all pixels, see Step 4
patterns, which = np.unique(clear, axis=0, return_inverse=True)
K = np.asarray(kernel(jnp.asarray(day), jnp.asarray(day), sizes[shared], memories[shared]))
filled = np.empty_like(green)
for k, seen in enumerate(patterns):
    mine = which == k
    A = K[np.ix_(seen, seen)] + NOISE**2 * np.eye(seen.sum())
    filled[mine] = LEVEL + (green[np.ix_(mine, seen)] - LEVEL) @ np.linalg.solve(A, K[seen])


def middle(days, looks, there):
    A = kernel(days, days, sizes[shared], memories[shared]) * there * there[:, None] + jnp.diag(jnp.where(there > 0, NOISE**2, 1.0))
    return LEVEL + (kernel(jnp.asarray(day), days, sizes[shared], memories[shared]) * there) @ jnp.linalg.solve(A, looks - LEVEL)


batch = jax.jit(jax.vmap(middle))(days, looks, there)
print(f"{len(patterns)} patterns of clouds for {len(green)} pixels, largest difference to the batch {np.abs(filled - batch).max():.0e}")
```
:::

(gp-batch-step-4)=
### Step 4: Whose settings?

Uses [A1](#gp-batch-a1).

Each pixel has a size $\sigma_p$ and a memory $\tau_p$. There are only two of them, so we don't need an optimiser. We make a grid of 9 sizes and 15 memories, and compute the evidence of every pixel for each of the 135 pairs. This is a table $\mat{E}$ with one row for each pixel, and it answers the question in three ways.

**One pair for all.** Independent functions with the same settings: the evidence is a sum over the pixels, so we take the best *column*:

$$
\hat{g} = \arg\max_g \sum_{p} E_{pg}
$$ (gp-batch-eq-shared)

**A pair for each.** Take the best entry of each *row*, $\hat{g}_p = \arg\max_g E_{pg}$. A pixel then has 40 looks to learn two numbers. This can work, but nobody protects it from a strange year.

**A group.** This is the way in the middle, and we know it from the [wave buoys](#gp-groups). Let $w_g$ be the share of all pixels which have the pair $g$. We don't know $w_g$, but the pixels tell us. We start with equal shares and repeat two lines:

$$
\pi_{pg} = \frac{w_g e^{E_{pg}}}{\sum_{g'} w_{g'} e^{E_{pg'}}}, \qquad w_g \leftarrow \frac{1}{P} \sum_{p} \pi_{pg}
$$ (gp-batch-eq-group)

The first one asks each pixel which pairs it believes in, given what is common in the group. The second one counts again what is common. This is expectation maximisation, and it never makes the total evidence smaller [@laird1978]. In the end the prediction for a pixel is the average over its pairs, with the weights $\pi_{pg}$. Note that we didn't assume any shape for the group. It could have two bumps, and it does.

::::{figure}
:label: fig-gp-batch-settings

:::{anywidget} figures/batch.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "On the left a map of the memory of each pixel, where many of the round fields are orange with 30 to 50 days and the land around them is blue with more than 100 days. On the right the looks at one pixel with four quick falls, a blue curve through them and a band which gets wide between the looks"
}
:::

The map is from the fits, the curve is computed live. Tap a field, move the two settings, and compare its own best values with the shared ones.
::::

Look at the map for a moment. **No pixel knows its neighbours, and still we see the fields.** The only thing that each pixel said is how fast it forgets. The fields that are cut several times a year forget in about 40 days, and the grass around them needs more than 100. So here the settings are not a nuisance. They are a map of the land use, and we got it for free.

:::{dropdown} Code: the three ways, from one table

```python
shared = table.sum(0).argmax()  # one pair for all pixels
own = table.argmax(1)  # a pair for each pixel
weight = np.exp(table - table.max(1, keepdims=True))
share = np.full(len(sizes), 1 / len(sizes))
for _ in range(300):  # the group: how common is each pair?
    each = share * weight
    each /= each.sum(1, keepdims=True)
    share = each.mean(0)

print(f"shared: size {sizes[shared]:.2f}, memory {memories[shared]:.0f} days")
print(f"own settings gain {(table[np.arange(len(own)), own] - table[:, shared]).mean():.1f} nats a pixel")
memory = np.exp(each @ np.log(memories))
print(f"memory under 60 days in {np.mean(memory < 60):.0%} of the pixels, over 100 days in {np.mean(memory > 100):.0%}")
```

This is on pixels of 80 m, so the numbers are a bit different from the ones in the text. A size of 0.22 with 83 days, and 0.30 with 126 days, are almost the same prior: what the looks can tell is $\sigma_p^2 / \tau_p$, how quickly the curve wanders off. We met this [ridge](#gp-ridge) before.
:::

::::{prf:remark} Why not an optimiser for each pixel?
:label: gp-batch-r1

You can put `vmap` around an optimiser as well. But a batch is only done when its *last* member is done. In our first try most pixels needed about 20 steps, a few of them ran into the limit, and everybody waited. A table takes the same time for all pixels. With two settings this is great. With five it isn't possible any more, and then you should start all pixels from the shared values and give them a fixed number of steps.
::::

(gp-batch-test)=
## Does it hold?

We hide spells of two clear passes in a row, so gaps of ten days or more, and predict them. We go around five times until each pass was hidden once, for 1,024 pixels. That's 40,501 hidden looks. And we also pretend that the year was much cloudier, with only 12 or 6 passes left to learn from.

| Looks at a pixel | Settings | Typical error | Score, nats per look | 90 % ranges that hold |
|--:|:--|--:|--:|--:|
| 34 | shared | 0.077 | 1.13 | 93 % |
| | own | 0.078 | 1.20 | 92 % |
| | **group** | 0.077 | **1.21** | 92 % |
| 11 | shared | 0.132 | 0.68 | 90 % |
| | own | 0.132 | 0.67 | 89 % |
| | **group** | 0.132 | **0.71** | 91 % |
| 6 | shared | **0.166** | 0.46 | 91 % |
| | own | 0.175 | 0.18 | 85 % |
| | **group** | 0.168 | **0.46** | 90 % |

- **The curves are almost the same.** The error in the first column hardly depends on the settings. If you only want an image without holes, share them, and use the fast way of [Step 3](#gp-batch-step-3).
- **The error bars are not.** Shared settings are too sure about a field that is cut and not sure enough about the grass. This is what the score sees.
- **Own settings need enough looks.** With 34 of them they pay off. With 6 they are the worst of the three, and one in seven ranges is wrong.
- **The group never loses.** With many looks it lets each pixel go its own way, and with few it pulls them together. Nobody had to tell it which case we are in.

And now we can answer the question from the beginning:

::::{figure}
:label: fig-gp-batch-filled

:::{anywidget} figures/batch.mjs
:css: figures/start.css

{
  "figure": "filled",
  "alt": "On the left the fields on one day without clouds. On the right a map with the number of harvests: the grass is never harvested, most circles once or twice, and a few circles three or four times"
}
:::

Computed, with the group. Let the year run: the first circles are green in April, others only in July, and some go up and down all summer.
::::

We count a harvest when the curve falls by more than 0.25 within 16 days. One third of the pixels never does this, one third does it once, and 13 % three times or more. The ones with three or more have a memory of about 37 days. In this region this is probably alfalfa, which is cut several times each summer, but we have no crop map here to check it. A field that dries out very quickly would also be counted.

(gp-batch-cost)=
## What it costs

For $P$ series with $N$ readings, $G$ pairs of settings and $C$ different sets of days:

| What | Work | Here |
|:--|:--|--:|
| One GP over everything, without the blocks | $\mathcal{O}(P^3 N^3)$ | impossible |
| A batch, one pair of settings | $\mathcal{O}(P N^3)$ | 1.0 s |
| The table of Step 4 | $\mathcal{O}(G P N^3)$ | 34 s |
| One factor for each set of days, shared settings | $\mathcal{O}(C N^3 + P N^2)$ | 0.12 s |
| A filter for each series ([6.1](#gp-stream)) | $\mathcal{O}(P N)$ | not tried, for much longer series |

(gp-batch-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-batch-a1), one memory for the year | a field sleeps in winter and is cut in summer | ranges that are too wide in winter | a memory which depends on the season |
| [A2](#gp-batch-a2), the same small noise | thin clouds and shadows that the mask has missed | single looks far below the curve | a [likelihood with heavy tails](#gp-zoo) |
| [A3](#gp-batch-a3), no ties | the neighbours know something | hidden looks that you could have read off next door | a shared map ([15.2](#gp-mixed)), or a kernel in space |

(gp-batch-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| fill the gaps of an image, quickly | shared settings, one factor for each pattern |
| the series are of different kinds, and you need error bars | the group |
| the settings are what you want to know | the group, and make a map of them |
| very few readings in each series | shared, or the group. Never own ones |
| a series is noisy, but its neighbour isn't | don't go on with this page, but with [15.2](#gp-mixed) |

If you remember one thing: **write the function for one series, and let the batch do the rest. Then think about what the series should share.**

(gp-batch-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $P$, $N$ | number of pixels, and of slots for each | 16,384 and 47 | — |
| $\vect{y}_p$, $\vect{r}_p$, $\mat{Y}$ | the looks at a pixel, the same without the mean, and all of them | up to $\mathbb{R}^{47}$ | NDVI |
| $t_{pn}$ | day of a look | $\mathbb{R}$ | days |
| $f_p$, $\mu$, $\sigma_0$ | the curve of a pixel, its mean and the spread of its level | 0.45, 0.3 | NDVI |
| $\sigma_p$, $\tau_p$ | size and memory of a pixel | $\mathbb{R}_{>0}$ | NDVI, days |
| $\sigma$ | noise | 0.02 | NDVI |
| $\mat{A}_p$, $\mat{K}_p$ | covariance of the looks with and without the noise | $\mathbb{R}^{47 \times 47}$ | NDVI² |
| $\mat{K}_*$, $\mat{M}$ | covariance between new and old days, and the means | $\mathbb{R}^{70 \times N}$, $\mathbb{R}^{70 \times P}$ | NDVI², NDVI |
| $E_{pg}$ | evidence of pixel $p$ under the pair $g$ | $\mathbb{R}^{P \times 135}$ | nats |
| $w_g$, $\pi_{pg}$ | share of the pair in the group, and what a pixel believes | sum to 1 | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-green-circles/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-green-circles).
