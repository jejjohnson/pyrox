---
title: "23.3 · Return-level maps from a reanalysis"
subtitle: "Extremes and events · Extremes on cubes"
short_title: "23.3 Maps from a reanalysis"
description: "ERA5 gives a map of the 100-year rain in an afternoon, with small ranges and no gaps. We make that map, give a region an honest range, and then lay it next to the map from the gauges. The pattern is there. But a gauge passes the 100-year height of its cell about once in 8 years, and no error bar on the map tells you."
label: "xev-reanalysis-maps"
date: "2026-12-30"
keywords: ["extreme values", "return level", "return-level map", "ERA5", "reanalysis", "Schaake shuffle", "bootstrap", "regional mean", "bias", "drift", "rain gauge", "Iberia", "AEMET", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

In [13.4](#xev-level-maps) we made a map of the wettest day in 100 years from 110 rain gauges, and had to guess everywhere between them. A reanalysis has 76 complete years in every cell, so its map needs no guessing between places. We make it here, and it's lovely: 43 to 163 mm, and the high end of a range is only 1.24 times the low one. For a region the cells must move together, or the range of the mean over Iberia comes out seven times too narrow. Then we test the map. On hidden years of ERA5 itself it's right, 10.0 % pass their 1-in-10 height. At 706 gauges it's far off. There 38 % of the years pass that line, and 12.6 % the 1-in-100 one. The map says how unsure it is about the climate of the model. It doesn't say that the model isn't the rain on your roof.

+++

(xev-reanalysis-maps-problem)=
## The problem

You know this from satellite products. An algorithm gives you chlorophyll with an error bar. The error bar comes from the noise in the radiances, carried through the retrieval, and it's small. Then a ship goes out, takes a bottle of water, and is off by a factor of two. The error bar was correct. It answered another question.

In [23.2](#xev-every-cell) we fitted a GEV to the wettest day of the year in every cell of ERA5. Now we want the map that people ask for, the height that a year passes with a chance of 1 %. The gauges gave us [such a map](#xev-level-maps) with wide ranges, 1.7 to 2.5 times from the low to the high end. The reanalysis will give us narrow ones. **What do the narrow ranges cover, and what's missing in them?**

### Running example: The wettest day in 100 years, again

995 cells of ERA5 [@hersbach2020] with 76 years each, 1950 to 2025, and days from 7 to 7 UTC like at the gauges. For the test we have the 706 gauges of AEMET from [13.4](#xev-level-maps): the 110 that taught the map there, and the 596 that tested it. All ranges are 90 % ranges.

(xev-reanalysis-maps-idea)=
## The idea

**ELI5: a thousand bathroom scales.** You weigh yourself on a scale a thousand times and take the mean. You now know very well what *this scale* says. If it shows 3 kg too little, you know very well a wrong number, and weighing yourself another thousand times doesn't help. For that you need a second scale.

A reanalysis is a scale without gaps. Its range tells you how well 76 years pin down the climate *of the model*. The gauges are the second scale.

:::{prf:algorithm} A return-level map from a reanalysis
:label: xev-reanalysis-maps-alg

**Input:** draws of the three numbers of the GEV in each cell, and some gauges.

1. Turn the draws of each cell into draws of the level ([Step 1](#xev-reanalysis-maps-step-1)).
2. For anything larger than a cell, put the draws in an order in which the cells move together ([Step 2](#xev-reanalysis-maps-step-2)).
3. Lay it next to the gauges ([Step 3](#xev-reanalysis-maps-step-3)).
4. Check that the distance to the gauges stays the same through the years ([Step 4](#xev-reanalysis-maps-step-4)).

**Output:** a map for the cells, and a verdict on whether you may use it for anything else.
:::

(xev-reanalysis-maps-steps)=
## Step by step

(xev-reanalysis-maps-step-1)=
### Step 1: A level for each cell

Each cell has 1,000 draws of $\mu$, $\sigma$ and $\xi$ from [23.2](#xev-every-cell), where it listens to its neighbours within about 100 km about the shape. `gev_return_level(T, loc, scale, shape)` turns them into 1,000 levels:

$$
z_T^{(r)}(s) = \mu + \frac{\sigma}{\xi}\left[\left(-\log\!\left(1 - \tfrac{1}{T}\right)\right)^{-\xi} - 1\right]
$$ (xev-reanalysis-maps-eq-level)

with the numbers of draw $r$ in cell $s$.

::::{figure}
:label: fig-xev-reanalysis-maps-levels

:::{anywidget} figures/reanalysis_maps.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "Map of the 100-year wettest day in 995 cells of ERA5: below 60 millimetres on the plateaus, up to 163 in the wettest cell, and 117 at València. The range is narrow everywhere, the high end is about 1.24 times the low one. Buttons change the return period and show the ends of the range. Below, the return levels of the picked cell"
}
:::

The colours are those of the map in 13.4, 50 to 250 mm. Tap a cell for its curve.
::::

It goes from 43 mm to 163 mm. Press *How unsure*, and nearly the whole map has one colour. No coast without data, no white spots. This is what makes people love reanalyses. The high end of a range is 1.24 times the low one in the middle, and at most 1.31 times in 95 % of the cells.

(xev-reanalysis-maps-step-2)=
### Step 2: Cells must move together

Uses [Step 1](#xev-reanalysis-maps-step-1).

An insurer doesn't want one cell. They want the mean over a region. So you take draw 1 in all cells and average, then draw 2, and so on. But draw 1 in Vigo and draw 1 in Madrid have nothing to do with each other, because every cell was fitted by itself. The errors cancel, and the mean looks far too sure.

In truth the errors are shared. If the 76 years happened to contain one big storm too many, they did so for half the map. For the gauges the [Gaussian process](#xev-level-maps-step-3) took care of it. Here we borrow a trick from weather forecasting, the *Schaake shuffle* [@clark2004]. Don't change the draws of any cell. Only change their order:

1. Draw 76 years with replacement, the same ones in all cells, and fit each cell again. Do it 1,000 times.
2. In each cell, sort the 1,000 draws of Step 1 the way these 1,000 fits are sorted.

:::{prf:assumption} Years drawn again know who moves with whom
:label: xev-reanalysis-maps-a1
:enumerator: A1

$$
\operatorname{rank}\, z^{(r)}(s) = \operatorname{rank}\, \tilde z^{(r)}(s) \quad \text{in every cell } s
$$

with $\tilde z^{(r)}$ the level fitted to the $r$-th set of years, and $z^{(r)}$ the draw that we use.
:::

Every cell keeps its own range, to the last digit. But now draw 1 is a whole map: if set 1 has the wet years, all cells that were wet in them get a high draw.

::::{figure}
:label: fig-xev-reanalysis-maps-regions

:::{anywidget} figures/reanalysis_maps.mjs
:css: figures/start.css

{
  "figure": "regions",
  "alt": "How far the high end of the range of a regional mean lies above the low end. For one cell it is 24 percent both ways. For 5 by 5 cells it is 14 percent if the cells move together and 4 if they don't, and for all of Iberia 5 percent and 0.7"
}
:::

Point at a region.
::::

The mean 100-year level over Iberia is 74.5 mm. If each cell draws for itself, its range is 74.3 to 74.8. If they move together, 72.7 to 76.5, seven times as wide. Already for 5 × 5 cells it's 14 % instead of 4 %. (You could also use the redrawn fits as they are. Then you get 70.7 to 76.2 mm, half as wide again, since each of them fits every cell alone, without the neighbours' help for the shape.) The same whole maps answer [the other questions of 13.4](#xev-level-maps-step-3), too. The highest cell of the middle map has 163 mm, and that of a possible map 170 (156 to 195).

:::{dropdown} Code: a region of 144 cells, with and without partners

```python
import icechunk
import jax
import jax.numpy as jnp
import numpy as np
import xarray as xr
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_fit_l_moments, gev_return_level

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

# 1,000 sets of 50 years drawn again, the same years in all cells
rng = np.random.default_rng(0)
again = rng.integers(0, y.shape[1], (1000, y.shape[1]))
level = lambda y: gev_return_level(100.0, *gev_fit_l_moments(y))
levels = np.asarray(jax.vmap(jax.vmap(level))(jnp.asarray(y[:, again].swapaxes(0, 1))))  # (set, cell)

ends = lambda v: "{1:.0f} mm ({0:.0f} to {2:.0f})".format(*np.quantile(v, [0.05, 0.5, 0.95]))
print("one cell in the middle:", ends(levels[:, 78]))
print("mean of the region, the same years everywhere:", ends(levels.mean(1)))
strangers = rng.permuted(levels, axis=0)  # each cell keeps its range, but not its partners
print("mean of the region, each cell for itself:", ends(strangers.mean(1)))
```

The fit is by [L-moments](#xev-l-moments), since it's quick and never gets stuck. Here the draws *are* the fits to the redrawn years, so they're in the right order already, and `rng.permuted` breaks it.
:::

(xev-reanalysis-maps-step-3)=
### Step 3: Next to the gauges

Uses [Step 1](#xev-reanalysis-maps-step-1).

First the pattern. Here is our map at the cells of the map from 13.4:

::::{figure}
:label: fig-xev-reanalysis-maps-beside

:::{anywidget} figures/reanalysis_maps.mjs
:css: figures/start.css

{
  "figure": "beside",
  "alt": "Three maps of Iberia. The 100-year level of ERA5, mostly below 120 millimetres. The one from the gauges, up to 270 at the Mediterranean. And their ratio, which is lowest in the hills inland of València and in the south-west corner of Portugal, and near 1 in parts of the west and of the Pyrenees"
}
:::

Switch between the first two buttons, then press the third.
::::

Dry and wet places are mostly where they should be, with a rank correlation of 0.68. But the map of the reanalysis is too low nearly everywhere. In the middle it has 62 % of the level of the gauges, and 44 to 88 % over 90 % of the map. The highest cell there has 270 mm, and here, read at the same places, 160. (In the south of Portugal the map of the gauges has no gauge to lean on, so there the ratio says little.)

The map from the gauges is a model as well, so let's ask the gauges themselves. If a level is right for a place, one year in ten passes the 1-in-10 height there:

::::{figure}
:label: fig-xev-reanalysis-maps-passed

:::{anywidget} figures/reanalysis_maps.mjs
:css: figures/start.css

{
  "figure": "passed",
  "alt": "Years above the 1-in-10 height and the 1-in-100 height of the map of ERA5. Hidden years of the cells: 10.0 and 1.0 percent. Years of 706 gauges: 38.4 and 12.6 percent"
}
:::

Blue is the reanalysis tested on itself, on years that the fit hadn't seen.
::::

**On its own terms the map is right.** 10.0 % and 1.03 % of the hidden years pass their lines. And for a gauge it's useless as it stands. Of 12,551 gauge-years, 4,819 pass the 1-in-10 height, and 1,578 the 1-in-100 height. That's 12.6 %. What the map calls the day of the century happens to a gauge about once in 8 years.

Look at what the ranges did in all this. They're the narrowest of the whole series, and the gauges lie far outside. More years would make them narrower still. **A range tells you about the noise that the model knows. It says nothing about the question whether you measured the right thing.**

Is ERA5 wrong, then? Partly. But partly it's just another quantity, the mean over 600 km² and not the rain in a funnel. How much is which is the subject of [23.4](#xev-station-or-cell).

(xev-reanalysis-maps-step-4)=
### Step 4: Does the distance stay the same?

Uses [Step 3](#xev-reanalysis-maps-step-3).

If the map were always too low by the same factor, we could live with it. A reanalysis uses one model for all years, that's its selling point. But the observations that pull the model change all the time: few in 1950, then more stations and balloons, and then satellites. So I took the 41 stations with 60 or more complete years of rain, and 33 with as many summers of heat, and compared each with its cell in every decade:

::::{figure}
:label: fig-xev-reanalysis-maps-drift

:::{anywidget} figures/reanalysis_maps.mjs
:css: figures/start.css

{
  "figure": "drift",
  "alt": "The wettest day of the cell over that of the station by decade: 0.62 in the 1950s, about 0.69 from the 1960s to the 2000s, 0.73 in the 2010s and 0.71 since 2020. A second view shows the hottest day of the cell minus that of the station: 2.5 degrees too cool in the 1960s and 1.6 since the 2010s"
}
:::

Switch to the heat.
::::

It doesn't stay the same. In the 1950s the wettest day of a cell has 62 % of the station's (60 to 65), and in the 2010s 73 % (70 to 76). The hottest day is 2.5 °C too cool in the 1960s and 1.6 °C today. So if you fit a trend to the heat in ERA5, about 0.9 °C of it since the 1960s isn't in the stations.

My guess is that it's the observations, but I haven't tested that. Whatever it is, it's the same story as with the [gridded gauges of E-OBS](#xev-intensity), which also catch up with the stations over time. **Before you fit a trend to a gridded extreme, look at cell minus station, decade by decade.**

(xev-reanalysis-maps-heat)=
## Does it hold for heat?

For the hottest day of the summer things look much better. It's a field that varies over hundreds of kilometres, and a cell shouldn't differ much from a town in it. At 74 stations the cell is 1.8 °C cooler in the middle, but at one station in 20 it's more than 6.7 °C cooler, and at the worst 10.3. Part of that is height: the cell has one, the mean over all peaks and valleys, and the station often sits in the valley. Two of the worst four are at the coast, where part of the square is sea. Per km that the cell lies above the station, it's cooler by 7.5 °C. If you correct for that, 1.3 °C are left (between 4.4 too cool and 1.5 too warm).

That's worth doing always. A height is in every reanalysis, and in every list of stations.

(xev-reanalysis-maps-breaks)=
## When the assumptions break

| You assume | Fails when | What you see | Then |
|---|---|---|---|
| a cell is a place | rain, wind, anything smaller than the grid | gauges that pass the line far too often | [23.4](#xev-station-or-cell) |
| [A1](#xev-reanalysis-maps-a1), the years carry all of the shared error | an error in the model that all years have | nothing at all in the ranges | a second product, or gauges |
| the product is the same in all decades | new satellites, new stations | a drift against long stations | trends from stations, patterns from the reanalysis |
| the height of the cell is that of the town | mountains | heat that's too cool in the valleys | 6 to 8 °C per km |
| all years alike | heat, since the 1970s | the late years pass too often | [a covariate](#xev-warming), after the drift is checked |

(xev-reanalysis-maps-which)=
## Which one to use

| Your question | Take |
|---|---|
| which parts of a country are wetter than others? | the map of the reanalysis |
| rain on a large basin | the mean of the cells first, [then the maximum](#xev-cube-maxima-step-5), and check the total against gauges |
| the range of a regional mean | shuffled draws, or whole years drawn again in all cells, which is simpler and a bit wider |
| a drain in a town | never this map as it is. The [gauges' map](#xev-level-maps), or the one that we build in [23.4](#xev-station-or-cell) |
| has the extreme rain changed? | stations |

If you remember one thing: **a narrow range around the wrong quantity is still a narrow range.**

So what is the cell, compared with the gauge in it? And can we get from one to the other? We go to [València](#xev-station-or-cell).

(xev-reanalysis-maps-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$ | a cell | integer | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $z_T^{(r)}(s)$ | $T$-year level of cell $s$ in draw $r$ | $\mathbb{R}_{>0}$ | mm |
| $\tilde z^{(r)}(s)$ | the level fitted to the $r$-th set of years drawn again | $\mathbb{R}_{>0}$ | mm |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-cube/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-cube). Sources: ERA5 from the Copernicus Climate Change Service through the open copy of [Open-Meteo](https://open-meteo.com/), and the gauges and the stations with heat from AEMET.
