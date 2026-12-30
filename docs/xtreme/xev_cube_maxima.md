---
title: "23.1 · Maxima and thresholds on an ERA5 cube"
subtitle: "Extremes and events · Extremes on cubes"
short_title: "23.1 Maxima on a cube"
description: "A reanalysis has the weather of every hour since 1940 on a grid, with no gaps. We take the wettest day of each year and a threshold for each of 995 cells over Iberia, and stop at the four places where a cube is different from a station: how its pieces lie on the disk, when a day starts, how high the line goes, and whether you average before or after the maximum."
label: "xev-cube-maxima"
date: "2026-12-30"
keywords: ["extreme values", "ERA5", "reanalysis", "xarray", "zarr", "chunks", "annual maxima", "threshold", "peaks over threshold", "declustering", "areal mean", "rainfall", "Iberia", "València", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  UTC: coordinated universal time
---

+++ {"part": "abstract"}

So far every record came from a station, with its gaps and its own story. A reanalysis has none of that: a value for every hour and every square of the map, back to 1940. Here we take the extremes out of 76 years of it, for the 995 squares of Iberia. In code it's the same few lines as for one station. The work is in four choices that the code won't ask you about. How the numbers lie on the disk decides whether you read 51 pieces or 438,312. A day that starts at midnight cuts storms in two, and the wettest day of a year has on average 13 % less rain than the wettest 24 hours. One threshold for the whole map gives one cell 18 days a year and another a single day in 8 years. And if you average the map before you take the maximum, you lose 10 % of it in a block of 140 km, and half of it over all of Iberia.

+++

(xev-cube-maxima-problem)=
## The problem

Think of how you'd make a map of marine heatwaves from satellite data. You have a cube: time, latitude, longitude. You loop over the pixels, pull out the series of each one, and take its maxima. The first pixel takes a minute. Then you look at the clock, multiply by a million pixels, and go home.

That's one problem with cubes, and the boring one. The others are quieter, because the code runs and gives you a map. It doesn't tell you that a day in your cube starts at another hour than a day at the rain gauge, or that somebody has averaged the pixels before the maximum.

**So how do we take maxima and thresholds out of a cube, and what do we have to decide on the way?**

### Running example: ERA5 over Iberia

ERA5 is a reanalysis [@hersbach2020]: a weather model that's pulled back to the observations every 12 hours, from 1940 until now. It has a map for every hour, in squares of a quarter of a degree, about 28 km from south to north and 21 km from west to east here. We take the rain and the temperature of 1950 to 2025, 27,759 days, in the 995 cells with their centre in Portugal or Spain and at least half of the square on land.

::::{figure}
:label: fig-xev-cube-maxima-record

:::{anywidget} figures/cube_maxima.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Every day from 1950 to 2025 in the ERA5 cell of València in grey, and the wettest day of each year as a dark dot, from 11 to 141 millimetres. Blue dots above a dashed line at 20.6 millimetres are the peaks over the threshold. Buttons change the cell to Vigo, Madrid or Sevilla and the rain to the highest temperature"
}
:::

Four cells of the cube. Pick one, switch to the heat, and point at a year.
::::

It looks like a station, but every year is complete. That's what makes a reanalysis so tempting.

:::{aside}
**Is it an observation?** No. Satellites, balloons, ships and weather stations pull the model towards the real weather, but the rain is what the model makes of it. Rain gauges go into ERA5 only over the United States [@beck2019]. So for Iberia, the rain in this cube has never seen a rain gauge. Keep that in mind until [23.4](#xev-station-or-cell).
:::

(xev-cube-maxima-idea)=
## The idea

**ELI5: the flipbook.** A cube is a stack of flipbook pages, one page for each hour. If you want to see one page, open the book and look. But if you want to know the highest wave that ever hit *one* rock, you must turn every page and look at the same spot. So somebody cuts all the pages into small tiles and staples together the tiles of the same spot. Now it's quick, and it's exactly the wrong book for looking at one page.

After that it's what we did for a station in [chapter 2](#xev-block-maxima) and [chapter 3](#xev-thresholds), once per tile.

:::{prf:algorithm} Extremes from a cube
:label: xev-cube-maxima-alg

**Input:** a cube of hours, and a question.

1. Open a copy whose pieces are long in time ([Step 1](#xev-cube-maxima-step-1)).
2. Make days, and choose the hour at which they start ([Step 2](#xev-cube-maxima-step-2)).
3. Take the maximum of each year in each cell, with its date ([Step 3](#xev-cube-maxima-step-3)).
4. Or put a threshold in each cell, and turn the days above it into events ([Step 4](#xev-cube-maxima-step-4)).
5. Average over a region *before* the maximum only if the question is about the region ([Step 5](#xev-cube-maxima-step-5)).

**Output:** a cube of years instead of hours, or a list of events for each cell.
:::

(xev-cube-maxima-steps)=
## Step by step

(xev-cube-maxima-step-1)=
### Step 1: The cube must lie the right way

A cube on a disk is cut into pieces (*chunks*), and you can only read whole pieces. The makers choose how to cut. One open copy of ERA5 has the same numbers twice: once with one map in each piece, and once with a year of 12 × 12 cells in each piece. Pick what you want, and see what you must read for it:

::::{figure}
:label: fig-xev-cube-maxima-pieces

:::{anywidget} figures/cube_maxima.mjs
:css: figures/start.css

{
  "figure": "pieces",
  "alt": "A cube with time to the right, cut in two ways. If a piece is a map, 50 years of one place touch all 438,312 pieces. If a piece is a year of 12 by 12 cells, they touch 51. For one map it's 1 against 7,320"
}
:::

Orange is what you must read, and blue what you wanted.
::::

For one place over 50 years it's 438,312 pieces against 51. Nothing in your code tells you which of the two books you have opened. You only notice that it's slow. So look at `cube.chunks` before you write a loop, or `cube.encoding["chunks"]`.

And when you read a piece, use all of it. In the copy with the years, the 143 neighbours of your cell come for free.

(xev-cube-maxima-step-2)=
### Step 2: When does a day start?

In October 1982 it rained on València for days, and the dam of Tous broke. Here is the rain of each hour in that cell. Move the start of the day:

::::{figure}
:label: fig-xev-cube-maxima-clock

:::{anywidget} figures/cube_maxima.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Rain of each hour in the cell of València from 18 to 22 October 1982, in two bursts of up to 12 millimetres an hour. With days from midnight the wettest one has 110 millimetres. With days from 7 in the morning it has 141, and the wettest 24 hours have 142"
}
:::

The numbers on top are the sums of the days.
::::

With days from midnight, the storm is cut in two, 110 mm and 84 mm. With days from 7 in the morning nearly all of it falls into one day, 141 mm. It's the same storm. Neither hour is right. But the gauges of AEMET are read at 7 UTC, so if you compare with them, that's when your day starts. All rain on this page has such days.

What if you don't want any clock? Then take the wettest 24 hours, wherever they start:

$$
\max_h \sum_{i=0}^{23} x_{h+i} \;\ge\; \max_d \sum_{i=0}^{23} x_{24 d + i}
$$ (xev-cube-maxima-eq-window)

with $x_h$ the rain of hour $h$ and $d$ a day. The left side is never smaller, because it may choose from more windows. In Iberia the wettest 24 hours of a year have 1.15 times the rain of its wettest day (1.12 to 1.18 over 90 % of the cells). Hydrologists know this factor. In 1964 Weiss got 1.14 with a pencil, for rain that falls evenly [@weiss1964]. Both numbers are fine to use. Mixing them isn't.

(xev-cube-maxima-step-3)=
### Step 3: A maximum for each cell and year

Uses [Step 2](#xev-cube-maxima-step-2).

`temporal_block_maxima(rain, "YS")` takes the whole cube and gives back 76 maps, one per year. With `keep_time=True` you also get the date of each maximum, and you want it. It costs nothing, and all checks below use it.

::::{figure}
:label: fig-xev-cube-maxima-tops

:::{anywidget} figures/cube_maxima.mjs
:css: figures/start.css

{
  "figure": "tops",
  "alt": "Map of the mean wettest day of a year in Iberia: 23 millimetres on the northern plateau, 90 in the mountains on the border of Portugal and Galicia, and about 45 at València. Buttons show the mean hottest day, from 25 degrees in the Pyrenees to 41 on the Guadalquivir, and the month in which the wettest day falls most often, mostly October and November. Below, the 76 maxima of one cell"
}
:::

Tap a cell for its years.
::::

The wettest day of a year has 23 mm on the northern plateau and 90 mm in the mountains between Galicia and Portugal. In 39 % of the cells it comes most often in October, and in 31 % in November.

That last one could be trouble. If a storm sits on the night of New Year, it's the maximum of the old year *and* of the new one, and you count one storm twice. That's why hydrologists like years that start in a dry month. So I looked for borders between two years where the two maxima are at most 3 days apart. I found 23 of 74,625. Here it doesn't matter, and I keep the calendar year. **It's a good question, and it takes one line to answer it if you kept the dates.**

(xev-cube-maxima-step-4)=
### Step 4: A threshold for each cell

Uses [Step 2](#xev-cube-maxima-step-2).

In [3.1](#xev-thresholds) a line at a fixed height found what is large, and a percentile what is unusual. On a map the difference gets loud:

::::{figure}
:label: fig-xev-cube-maxima-lines

:::{anywidget} figures/cube_maxima.mjs
:css: figures/start.css

{
  "figure": "lines",
  "alt": "Map of the days above a threshold in a year. With 30 millimetres everywhere it goes from 0.1 on the plateau to 17.8 in the north-west. With the 95th percentile of the wet days of each cell it goes from 2.1 to 9.9, and with the 99th percentile of all days it's between 3.5 and 3.7 everywhere. As events it goes from 2.7 to 3.4"
}
:::

Four ways to say "heavy rain". Tap a cell for its line.
::::

- **30 mm everywhere** is right if a drain overflows at 30 mm. But for a fit it's useless: the wettest cell has 17.8 such days a year, and the driest one in 8 years.
- **One wet day in 20** (a wet day has 1 mm or more) follows the climate, but a cell with more wet days also gets more days above the line, 2.1 to 9.9 a year.
- **One day in 100**, dry days included, gives every cell the same amount of data, 3.65 days a year. The line goes from 13 to 59 mm. That's the one I take for a fit, since no cell runs out of storms.

The days above the line still come in clumps. `decluster_separation` keeps the highest one of each clump, at least 4 days apart. Over the whole map 274,722 days become 235,097 events. Does that help? If events came at random, the variance of the number in a year would equal its mean. For the days it's 1.28 times the mean, and for the events 0.96 (0.72 to 1.23 over 90 % of the cells).

:::{dropdown} Code: maxima and thresholds of 12 cells, from the open copy

```python
import icechunk
import numpy as np
import xarray as xr
from pyrox_xtreme.extraction import decluster_separation, exceedance_counts, quantile_threshold, temporal_block_maxima

# an open copy of ERA5, 1975 to 2024, no account needed
storage = icechunk.s3_storage(bucket="earthmover-icechunk-era5", prefix="era5_surface_aws", region="us-east-1", anonymous=True)
store = icechunk.Repository.open(storage).readonly_session("main").store
era5 = xr.open_zarr(store, group="temporal", consolidated=False)  # group="spatial" has the same numbers, a piece a map

# 12 cells round València: showers plus steady rain, in metres of the hour that ends at the stamp
cells = era5[["cp", "lsp"]].sel(latitude=slice(39.75, 39.25), longitude=slice(359.0, 359.75)).load()
hourly = 1000 * (cells.cp + cells.lsp)  # (time, latitude, longitude), mm

# a day like that of AEMET's gauges, from 07 to 07 UTC
daily = hourly.assign_coords(time=hourly.time - np.timedelta64(8, "h")).resample(time="1D").sum()
daily = daily.sel(time=slice("1975-01-01", "2024-12-30"))

wettest = temporal_block_maxima(daily, "YS", keep_time=True)  # (year, latitude, longitude)
line = quantile_threshold(daily, 0.99, dim="time")  # (latitude, longitude): a threshold for each cell
days = exceedance_counts(daily, line, "YS")  # days above it in each year
peaks = decluster_separation(daily, line, 4)  # the peaks, at least 4 days apart

here = dict(latitude=39.5, longitude=359.5)  # the cell of València
top = wettest.sel(here)
print("mean of the yearly maxima, mm")
print(wettest.mean("time").round(0).values)
print(f"València: {float(top.max()):.0f} mm on {str(top.time_of_max.values[int(top.argmax())])[:10]}")
print(f"threshold {float(line.sel(here)):.1f} mm: {float(days.sel(here).mean()):.1f} days and {int(peaks.sel(here).notnull().sum()) / 50:.1f} events a year")

# the other order: first the mean of the 12 cells, then its maximum
print(f"mean first {float(temporal_block_maxima(daily.mean(['latitude', 'longitude']), 'YS').mean()):.0f} mm, maximum first {float(wettest.mean()):.0f} mm")
```

It opens the copy with the long pieces, so 50 years of hours arrive in well under a minute on a normal connection. If you see 140 mm on 1982-10-20, you've found the storm of Step 2. This copy ends in 2024. You need `icechunk`, `zarr` and `dask` next to pyrox-xtreme.
:::

(xev-cube-maxima-step-5)=
### Step 5: First the mean, or first the maximum?

Uses [Step 3](#xev-cube-maxima-step-3).

You want one number for a river basin, or you must bring ERA5 to a coarser grid. You can average the maps and then take the maximum of the year, or take the maxima and average those. For means the order never matters. Here it does:

$$
\max_t \frac{1}{|A|} \sum_{s \in A} x_t(s) \;\le\; \frac{1}{|A|} \sum_{s \in A} \max_t x_t(s)
$$ (xev-cube-maxima-eq-order)

with $x_t(s)$ the rain of day $t$ in cell $s$ and $A$ the block of cells. On the left all cells must take the same day. On the right each may bring its own best one.

::::{figure}
:label: fig-xev-cube-maxima-order

:::{anywidget} figures/cube_maxima.mjs
:css: figures/start.css

{
  "figure": "order",
  "alt": "The yearly maximum of a block's mean over the mean of its cells' maxima. It falls from 1 for one cell to 0.95 for 3 by 3 cells, 0.90 for 5 by 5, 0.82 for 9 by 9 and 0.73 for 15 by 15"
}
:::

The middle block of each size, and 90 % of the blocks.
::::

In a block of 5 × 5 cells, 140 km, 10 % is gone. Over all of Iberia the mean of the maxima is 36.8 mm, and the maximum of the mean 17.9 mm, less than half. Both are correct. **A river feels the left side, and a street the right one.** What you can't do is regrid a cube to half a degree because it's handy, and then call the result the wettest day at a place.

And now the uncomfortable thought. Somebody has already done this for you, before you opened the file. The cell of ERA5 is a mean over 28 km. We come back to that in [23.4](#xev-station-or-cell).

(xev-cube-maxima-test)=
## Does it hold?

ERA5 has a value everywhere, but does it know the days? I took 67 AEMET stations with daily records, and asked in each complete year whether the station and its cell have their highest day on the same date, give or take one day.

| | Complete years | Same day |
|---|--:|--:|
| hottest day | 4,257 | 58 % |
| wettest day | 2,508 | 27 % |

For the heat that's good. A hot summer has several days within half a degree of each other, and any of them may win. For the rain it's sobering. In 3 of 4 years the station had its wettest day on another date than the square around it.

That doesn't mean that ERA5 missed the storm. It may have put it 50 km further, or the gauge got a shower that's too small for the square. But it tells you what these maxima are good for. As a climate, "how much falls on the wettest day of a year around here?", yes. As a diary, "what fell in this town on that day?", rather not.

(xev-cube-maxima-breaks)=
## When the assumptions break

| You assume | Fails when | What you see | Then |
|---|---|---|---|
| the pieces are long in time | somebody wants maps, and most people do | your loop runs all night | look for a copy that's cut the other way, or [make one](https://rechunker.readthedocs.io/) |
| a day is a day | another product, another country | a storm that's 20 % larger in one of the two | sums over the same hours |
| the maximum falls into one block | a wet season across New Year | two maxima a day apart | start the year in a dry month |
| the same line means the same everywhere | mountains next to a plateau | cells without a single event | a percentile of all days |
| the climate stands still | heat, since 1950 | the late years get most of the events | [a line that moves](#xev-quantile-regression), or a trend in the law |

(xev-cube-maxima-which)=
## Which one to use

| Your question | Take |
|---|---|
| a GEV for each cell | the maximum of each calendar year, in the units and with the hours of your station data |
| a rate and a tail for each cell | the 99th percentile of all days, and peaks at least 4 days apart |
| when does something break? | the height at which it breaks, the same everywhere |
| a flood in a river | first the mean over the basin, then the maximum |
| rain on a street | the maxima of the cells, and then [23.4](#xev-station-or-cell) |

If you remember one thing: **the maximum comes last or first, but you have to know which.**

We now have 76 maxima in each of 995 cells. One GEV took us a whole chapter. The next page fits [995 of them at once](#xev-every-cell).

(xev-cube-maxima-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_h$ | rain of hour $h$ | $\mathbb{R}_{\ge 0}$ | mm |
| $d$ | a day | integer | — |
| $s$ | a cell | integer | — |
| $x_t(s)$ | rain of day $t$ in cell $s$ | $\mathbb{R}_{\ge 0}$ | mm |
| $A$, $\lvert A \rvert$ | a block of cells, and how many it has | set, integer | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-cube/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-cube). Sources: ERA5 is from the Copernicus Climate Change Service, and we read it from the open copy of [Open-Meteo](https://open-meteo.com/), rounded to 0.1 mm and 0.05 °C. We compared four hours of it with Google's copy, and they differ by at most 0.1 mm and 0.03 °C. The code on this page reads the copy of Earthmover. The stations are from NOAA's GHCN-Daily.
