---
title: "23.2 · A GEV at every cell with vmap"
subtitle: "Extremes and events · Extremes on cubes"
short_title: "23.2 A GEV at every cell"
description: "You write the fit for one cell, and vmap runs it on all 995. That part is easy. The hard parts come after: some cells never arrive and don't tell you, one shape for all cells looks five times more certain than it is because the cells share their storms, and hidden years can hardly say how much sharing is right."
label: "xev-every-cell"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "vmap", "JAX", "Newton's method", "shape parameter", "regional shape", "pooling", "composite likelihood", "effective sample size", "ERA5", "Iberia", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

A GEV at one station took us a chapter. Now we have 995 cells with 76 yearly maxima each, and we want one law per cell. You write the fit for a single cell, `jax.vmap` turns it into a fit for all, and it takes seconds. This page is about what you find when you look at the 995 answers. Without a brake in the optimiser 27 cells never arrive, and 16 of those hand you a finite number that's wrong. Each cell alone gives a shape between −0.18 and 0.27, and most of that map is noise. If all cells share one shape it's 0.04 ± 0.013, and not ± 0.003 as the sum of the cells claims, because neighbours get the same storms. Sharing narrows the range of the 100-year level from a factor of 1.43 to 1.24. How far to share, 50 km or all of Iberia, the hidden years can't tell.

+++

(xev-every-cell-problem)=
## The problem

In [23.1](#xev-cube-maxima) we got the wettest day of each year in every cell of ERA5 over Iberia. In [6.1](#xev-likelihood) we learned to fit a GEV to one such record: write down the likelihood, take the gradient and the Hessian, walk uphill. So let's just do it 995 times?

It's what you'd do with a neural network and a batch of images. Nobody writes a loop over the images. You write the loss for one, map it over the batch, and the hardware does the rest. And as in training, the code is the short part. When one image in the batch gives a `nan`, you see it. When one image is fitted badly, you only see it if you look.

There's a second problem, and it's the interesting one. The third number of the law, the shape $\xi$, says how heavy the tail is, and [76 years hardly know it](#xev-shape-prior). But next to every cell there are others with nearly the same weather. **Can the cells help each other, and how much do they really know together?**

### Running example: 995 cells, 76 years

The wettest day of each year, 1950 to 2025, with days from 7 to 7 UTC. All ranges are 90 % ranges.

(xev-every-cell-idea)=
## The idea

**ELI5: one exam, many markers.** To mark 995 exams you write one good instruction for marking *one* exam, and give a copy to 995 markers. They all work at the same time, and none needs to know about the others. That's vmap. But then one question is so hard that every marker is unsure about the right answer. So you put them in a room to agree on one. If 995 markers agree, you're very sure. Unless they all went to the same school and learned the same mistake. Then you have 995 voices, but only a few opinions.

:::{prf:algorithm} A GEV at every cell
:label: xev-every-cell-alg

**Input:** yearly maxima for each cell.

1. Write the fit for one cell, without any `if`, and map it ([Step 1](#xev-every-cell-step-1)).
2. Check that every cell arrived ([Step 2](#xev-every-cell-step-2)).
3. Do it once for each shape on a grid, and keep the table ([Step 3](#xev-every-cell-step-3)).
4. Add the columns of cells that share a shape, and shrink the sum to what it's worth ([Step 4](#xev-every-cell-step-4)).

**Output:** location, scale and shape for each cell, with ranges.
:::

(xev-every-cell-model)=
## The model, piece by piece

(xev-every-cell-step-1)=
### Step 1: Write it for one, map it over all

:::{prf:assumption} A GEV in each cell, the same in all years
:label: xev-every-cell-a1
:enumerator: A1

$$
y_{sn} \sim \text{GEV}(\mu_s, \sigma_s, \xi_s)
$$

for the wettest day of year $n$ in cell $s$, and the years are independent.
:::

As before we fit $\log \mu$, $\log(\sigma/\mu)$ and $\xi$, so that no step can make a scale negative. Here is the whole trick:

```python
def fit(y):                  # (year,) -> three numbers
    ...
fit_all = jax.jit(jax.vmap(fit))   # (cell, year) -> (cell, three numbers)
```

`fit` knows nothing about cells. vmap gives every array inside it one more axis and runs all cells in lockstep. That has a price: they all take the same number of steps, and there's no "if this one struggles, try something else". Every decision must be a number that's computed for all.

::::{figure}
:label: fig-xev-every-cell-cells

:::{anywidget} figures/every_cell.mjs
:css: figures/start.css

{
  "figure": "cells",
  "alt": "Map of the fitted location, scale over location, or shape in 995 cells of Iberia. The location is a smooth map that is high in the north-west and in the mountains. The shape is a patchwork from minus 0.2 to 0.3. Below the map, the 76 maxima of the picked cell in order, with its fitted curve"
}
:::

Tap a cell to see its fit. Then compare the map of the location with the map of the shape.
::::

(xev-every-cell-step-2)=
### Step 2: Did every cell arrive?

Uses [Step 1](#xev-every-cell-step-1).

A Newton step jumps to where a parabola has its top. If the hill isn't a parabola, the jump can land somewhere silly, outside of what the law allows. So a good step has a brake. Try the full step, a half, a quarter and so on, and take the best. In vmap you can't stop at the first good one, so you compute all of them and take the smallest loss with `argmin`.

What happens without the brake?

::::{figure}
:label: fig-xev-every-cell-lost

:::{anywidget} figures/every_cell.mjs
:css: figures/start.css

{
  "figure": "lost",
  "alt": "Map of the 27 of 995 cells in which Newton without a brake has not arrived after 12 steps. Most lie in the south-east. 11 of them end at nan, and 16 at numbers that are finite but wrong"
}
:::

Tap an orange cell.
::::

Of the 995 cells, 27 don't arrive. Eleven of them say so with a `nan`. **The other 16 give you a number**, and most of these look perfectly normal. Also, most of the 27 lie next to each other in the south-east, where the tail is heavier. On a map of the shape you'd take them for a region with a climate of its own. With a brake of six halvings or more, all 995 arrive.

So never trust a batch by its look. Ask each cell one question: how steep is it still where you stopped? I measure the slope against the width of the hill (the gradient times the posterior spread), so that the same limit, 0.001, works for all cells.

(xev-every-cell-step-3)=
### Step 3: One table, all choices

Uses [Step 1](#xev-every-cell-step-1).

Now to the shape. We could fit each cell alone, then all with one shape, then with their neighbours, and so on. But these fits differ only in $\xi$. So do this instead. Put 51 shapes on a grid, from −0.4 to 0.6. For each cell and *each* of these shapes find the best location and scale, and note how well it fits. That's one more vmap, 50,745 small fits in one call:

$$
\ell_s(\xi_k) = \log p(\mathbf{y}_s \mid \xi_k)
$$ (xev-every-cell-eq-table)

Location and scale are integrated out here, with a normal law around their best values (Laplace's method). All three numbers have a wide prior, for the shape of a single cell $\mathcal{N}(0, 0.2^2)$. After that, no fit ever runs again. A cell that decides alone uses its own row. Cells that share a shape add their rows. And cells that listen to their neighbourhood add the rows with weights:

:::{prf:assumption} The shape changes slowly on the map
:label: xev-every-cell-a2
:enumerator: A2

$$
\ell_s^{\text{near}}(\xi) = \sum_{r} w_{sr}\, \ell_r(\xi)
$$

$$
w_{sr} = \exp\!\left(-\tfrac{1}{2}\, d_{sr}^2 / L^2\right)
$$

for the shape only, with $d_{sr}$ the distance between two cells. $L = 0$ is each cell alone, and $L = \infty$ is one shape for all.
:::

::::{figure}
:label: fig-xev-every-cell-shapes

:::{anywidget} figures/every_cell.mjs
:css: figures/start.css

{
  "figure": "shapes",
  "alt": "Map of the shape of the GEV. Alone it is a patchwork from minus 0.18 to 0.27. With neighbours at 50, 100, 200 and 400 kilometres it gets smoother, with higher values along the Mediterranean, and in the end one value of 0.04 for all"
}
:::

Start with *Alone* and move to the right. Watch the ± of your cell.
::::

Alone, the shapes go from −0.18 to 0.27, and 31 % of the cells claim that rain has a ceiling. But each of these numbers comes with ± 0.08. If you ask how different the shapes really are once this noise is taken out, the best answer is a spread of about 0.02 (it takes the cells for strangers, so don't lean on the second digit). So most of what you see on the first map is luck. On top of that the patches look convincing, because neighbours share their luck.

(xev-every-cell-step-4)=
### Step 4: 995 cells aren't 995 opinions

Uses [Step 3](#xev-every-cell-step-3).

Add all 995 rows and you get one very narrow curve. The shape is 0.04 ± 0.003. That's too good to be true, and it isn't true. When a storm crosses Galicia, dozens of cells can have their maximum on the same day. Their rows then say the same thing dozens of times.

What are they worth together? Let the *years* answer. In every year, the cells together pull the shape up or down a bit. If the cells were strangers, their pulls would mostly cancel within a year. If they share storms, a year pulls hard in one direction. So take the sum over cells for each year, $g_n$, and compare how much it jumps with how sharp the curve pretends to be:

$$
\kappa = \frac{-\,\partial^2_\xi \sum_s \ell_s}{\sum_n (g_n - \bar g)^2}, \qquad g_n = \partial_\xi \sum_s \ell_{sn}
$$ (xev-every-cell-eq-honest)

For strangers $\kappa$ is about 1. Here it's 0.045. Then multiply the summed curve by $\kappa$. It keeps its top and gets the right width [@chandler2007].

::::{figure}
:label: fig-xev-every-cell-belief

:::{anywidget} figures/every_cell.mjs
:css: figures/start.css

{
  "figure": "belief",
  "alt": "Two bells over the shape of all cells, both centred at 0.04. The one that treats the 995 cells as strangers is a needle with a spread of 0.003. The honest one has a spread of 0.013"
}
:::

The needle counts each storm many times.
::::

The honest answer is 0.04 ± 0.013, nearly five times as wide. **995 cells are worth about 45.** I checked it in a way that needs no formula: draw 76 years with replacement, always the same ones in all cells, and look for the best shape again. Over 2,000 rounds it jumps by 0.013, too.

Cutting the same weather into smaller cells wouldn't help you either. It adds cells, and no storms.

:::{dropdown} Code: 144 cells at once, with one shape for all

```python
import icechunk
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# one piece a year from the open copy of ERA5: 144 cells between Soria and València
storage = icechunk.s3_storage(bucket="earthmover-icechunk-era5", prefix="era5_surface_aws", region="us-east-1", anonymous=True)
store = icechunk.Repository.open(storage).readonly_session("main").store
era5 = xr.open_zarr(store, group="temporal", consolidated=False)[["cp", "lsp"]]
hourly = era5.sel(latitude=slice(42.0, 39.25), longitude=slice(357.0, 359.75)).load()
hourly = 1000 * (hourly.cp + hourly.lsp)  # mm
daily = hourly.assign_coords(time=hourly.time - np.timedelta64(8, "h")).resample(time="1D").sum()
daily = daily.sel(time=slice("1975-01-01", "2024-12-30"))
y = temporal_block_maxima(daily, "YS").stack(cell=("latitude", "longitude")).transpose("cell", "time").values

SHAPES = jnp.linspace(-0.3, 0.4, 71)
CUTS = jnp.append(0.5 ** jnp.arange(14), 0.0)  # a Newton step may be cut in half 13 times, or not be taken


def years(v, shape, y):
    """Nats of each year. v is log μ and log(σ/μ)."""
    loc = jnp.exp(v[0])
    return gev_log_prob(y, loc, loc * jnp.exp(v[1]), shape)


def given(y, shape):
    """One cell, one shape: the best other two numbers, and the nats of each year."""
    loss = lambda v: -years(v, shape, y).sum()
    wide = jnp.maximum(0.8 * y.std(), 1.2 * jnp.abs(shape) * jnp.ptp(y))  # so wide that every year is allowed

    def step(_, v):
        size, turn = jnp.linalg.eigh(jax.hessian(loss)(v))
        go = turn @ (turn.T @ jax.grad(loss)(v) / jnp.maximum(jnp.abs(size), 1e-3))
        tried = v - CUTS[:, None] * go
        found = jax.vmap(loss)(tried)
        return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]

    first = y.mean() - 0.58 * 0.8 * y.std()
    v = jax.lax.fori_loop(0, 25, step, jnp.log(jnp.array([first, wide / first])))
    return v, years(v, shape, y)


# the function knows one cell and one shape; vmap makes it know all of them
every = jax.jit(jax.vmap(jax.vmap(given, (None, 0)), (0, None)))
v, nats = every(jnp.asarray(y), SHAPES)  # (cell, shape, 2) and (cell, shape, year)
assert bool(jnp.isfinite(nats).all())

own = SHAPES[nats.sum(-1).argmax(1)]  # each cell for itself
print(f"{len(y)} cells, shapes from {own.min():.2f} to {own.max():.2f}")

both = nats.sum(0)  # one shape for all: add the cells, (shape, year)
k, h = int(both.sum(-1).argmax()), float(SHAPES[1] - SHAPES[0])
bend = -(both[k + 1] - 2 * both[k] + both[k - 1]).sum() / h**2
slope = (both[k + 1] - both[k - 1]) / (2 * h)  # what each year pulls
print(f"one shape: {SHAPES[k]:.2f}, ± {bend**-0.5:.3f} if cells were strangers, ± {jnp.sqrt((slope**2).sum()) / bend:.3f} with whole years")

loc = jnp.exp(v[:, k, 0])
level = gev_return_level(100.0, loc, loc * jnp.exp(v[:, k, 1]), SHAPES[k])
print(f"100-year levels from {level.min():.0f} to {level.max():.0f} mm")
```

For 144 cells and 50 years the honest range is 2.7 times the other one. This is a short version: it takes the best location and scale and doesn't integrate them out.
:::

(xev-every-cell-test)=
## Does it hold?

I hide a tenth of the years, the same ones in all cells (or a neighbour would tell on the storm), fit the rest, and ask each cell about its hidden years. Ten times, until every year was hidden once.

::::{figure}
:label: fig-xev-every-cell-scores

:::{anywidget} figures/every_cell.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "Gain in score over fitting each cell alone, in nats per 100 years: 0.41 with 50 kilometres, 0.48 with 100, 200 and 400, and 0.46 with one shape for all, each with an error bar of 0.12 to 0.2"
}
:::

Point at a choice.
::::

| The shape comes from | Gain, nats in 100 years | years above their 1-in-10 height | above their 1-in-100 height | high over low end of the 100-year level |
|---|--:|--:|--:|--:|
| the cell alone | 0 | 9.9 % | 1.05 % | 1.43 |
| cells within about 50 km | +0.41 | 10.0 % | 1.04 % | 1.26 |
| about 100 km | +0.48 | 10.0 % | 1.03 % | 1.24 |
| about 400 km | +0.48 | 10.0 % | 1.01 % | 1.22 |
| one shape for all | +0.46 | 9.9 % | 0.99 % | 1.22 |

Sharing helps, in 8 of 10 cells. But look at the size: half a nat in 100 years. A forecast of an ordinary next year barely notices the shape. Hold the choices against each other in the same years, and 100 km beats 50 km by 0.07 nats (± 0.03). Everything further out ties: 400 km is behind by 0.00 (± 0.05) and one shape for all by 0.02 (± 0.06).

So I choose by what I believe about rain. The Mediterranean coast has another kind of storm than Galicia, so its tail may be another one, too. [The gauges](#xev-pooling) hint at it, with 0.14 near the Mediterranean and 0.10 elsewhere, but the two ranges overlap. I take 100 km. If you'd rather have one shape for all, no number on this page is against you.

What the table can't show is whether the narrow ranges are honest, because nobody has 1,000 years to check a 100-year level. That's why the factor $\kappa$ matters. Without it the last column would look better and be wrong.

And one more thing to remember for later. The shape of the cells is 0.04. The [110 gauges of AEMET](#xev-pooling) had 0.11, more than twice as much, on mostly the same land and with shorter records. The rain in the reanalysis has a lighter tail than the rain in the gauge.

(xev-every-cell-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| all cells arrive | short records, heavy tails, a poor start | single cells that stick out on the map | a brake, and a test of the slope in every cell |
| [A1](#xev-every-cell-a1), all years alike | heat, everywhere on this map | the late years pass too often | [a covariate](#xev-warming) in each cell; vmap doesn't mind |
| [A2](#xev-every-cell-a2), neighbours are alike | a mountain range between two seas | a step in the map that the smoothing washes out | a prior that knows the land, as in [13.3](#xev-space-covariates) |
| years are independent | droughts that last | $\kappa$ is still too large | blocks of years instead of years |

(xev-every-cell-which)=
## Which one to use

| You have | Take |
|---|---|
| 30 years or fewer per cell | one shape for a region, with the honest width |
| 76 years, as here | neighbours, and it hardly matters how far they reach |
| gauges at scattered places | a [hierarchical model](#xev-pooling) or a [spatial GP](#xev-three-fields) |
| a million cells | the same table, with one shape for each region. Weights between all pairs of cells wouldn't fit in memory |

For 995 cells the table takes about a minute on the four cores of my machine.

If you remember one thing: **vmap gives you 995 fits, not 995 pieces of evidence.**

Next we turn the three numbers into [a map of the 100-year rain](#xev-reanalysis-maps), and hold it against the gauges.

(xev-every-cell-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $r$ | cells | integers | — |
| $y_{sn}$, $\mathbf{y}_s$ | wettest day of year $n$ in cell $s$, and all 76 of them | $\mathbb{R}_{>0}$, $\mathbb{R}^{76}$ | mm |
| $\mu_s$, $\sigma_s$, $\xi_s$ | location, scale and shape of the GEV | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $\xi_k$ | a shape on the grid | $\mathbb{R}$ | — |
| $\ell_s(\xi)$, $\ell_{sn}(\xi)$ | what the record of a cell, or one of its years, says about a shape | $\mathbb{R}$ | nats |
| $w_{sr}$, $d_{sr}$ | how much cell $s$ listens to cell $r$, and their distance | $[0, 1]$, $\mathbb{R}_{\ge 0}$ | —, km |
| $L$ | how far a cell listens | $\mathbb{R}_{\ge 0}$ | km |
| $g_n$, $\bar g$ | how hard year $n$ pulls the shape, and the mean over the years | $\mathbb{R}$ | nats |
| $\kappa$ | what a nat of the sum is worth | $\mathbb{R}_{>0}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-cube/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-cube). Source: ERA5 [@hersbach2020], from the Copernicus Climate Change Service through the open copy of [Open-Meteo](https://open-meteo.com/).
