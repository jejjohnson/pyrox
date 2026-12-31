---
title: "23.4 · Station or cell? Representativeness"
subtitle: "Extremes and events · Extremes on cubes"
short_title: "23.4 Station or cell?"
description: "At València the gauge and its ERA5 cell get the same rain in a year, but the wettest day of the cell has half as much as the gauge's. We take that gap apart into the part that any average over a square must lose and the part that belongs to the model, and then use the reanalysis for what it's good at: telling the map of the gauges where the rain is."
label: "xev-station-or-cell"
date: "2026-12-30"
keywords: ["extreme values", "representativeness", "areal reduction factor", "point and area", "ERA5", "rain gauge", "downscaling", "return level", "covariate", "Gaussian process", "Valencia", "València", "Turís", "AEMET", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  ARF: areal reduction factor
---

+++ {"part": "abstract"}

On 1956's wettest day the gauge of València caught 263 mm, and its cell in ERA5 had 27. Over a year the two get nearly the same rain, 463 and 442 mm. It's the extremes that differ: in the mean over 71 years, the wettest day of the cell has 54 % of the gauge's. Part of that isn't an error. A square of 28 by 21 km is a mean, and a mean has no cloudburst. From pairs of gauges we work out what a perfect square would keep: about 79 % near the Mediterranean and 90 % elsewhere. ERA5 keeps 65 and 75 %, so the rest, another sixth or so, belongs to the model. Then we turn it around. As a map the cells are wrong, but as a *covariate* they know something that the gauges' map from [13.4](#xev-level-maps) doesn't. With them it gains 3.8 nats in 100 years at 596 unseen gauges, and 73 of 7,081 years pass their 1-in-100 height, where 71 should.

+++

(xev-station-or-cell-problem)=
## The problem

Compare a satellite's sea surface temperature with a buoy. The pixel is the mean over a square kilometre, and the buoy sits at one point. Even with a perfect sensor they disagree, because they don't measure the same thing. People in remote sensing call it the *representativeness error*, and they know to keep it apart from the error of the instrument.

For extremes it's worse. A mean over many pixels is still a fair guess of the mean at the buoy. But the maximum of a mean can never be above the average of the maxima at its points, and for rain it's far below. In [23.3](#xev-reanalysis-maps) the gauges passed the 100-year height of ERA5 about once in 8 years. **How much of that must be so, because a cell is a mean? How much is ERA5's fault? And can we still get a gauge's 100-year rain out of a cell?**

### Running example: València and its cell

We met the gauge of València in [1.2](#xev-normal-tail). Its cell in ERA5 [@hersbach2020] is centred 12 km to the west. We take the 71 years since 1950 in which NOAA's copy of the record is nearly complete.

::::{figure}
:label: fig-xev-station-or-cell-city

:::{anywidget} figures/station_or_cell.mjs
:css: figures/start.css

{
  "figure": "city",
  "alt": "The wettest day of each year at the gauge of València and in its ERA5 cell, joined by a line for each year. The gauge goes from 19 to 263 millimetres, the cell from 12 to 141. In 1956 the gauge has 263 and the cell 27. A second view shows one against the other, a cloud without a slope, mostly below the diagonal"
}
:::

Point at a year. Then look at one against the other.
::::

| 71 years | Gauge | Cell |
|---|--:|--:|
| rain in a year | 463 mm | 442 mm |
| days with 1 mm or more | 44 | 66 |
| wettest day of a year, mean | 79 mm | 43 mm |
| wettest day in 100 years | 253 mm (198 to 365) | 113 mm (94 to 151) |

(In [23.3](#xev-reanalysis-maps) this cell had 117 mm, with all 76 years and some help from its neighbours.)

The first row is the nice surprise. ERA5 has never seen this gauge, and it gets the yearly total right within 5 %. But it spreads the rain over half as many days again, and the top is missing. In only 38 % of the years do the two have their wettest day on the same date, give or take a day. And a wet maximum at the gauge says nearly nothing about the one of the cell (rank correlation 0.16).

(xev-station-or-cell-idea)=
## The idea

**ELI5: the class average.** The best jump in your class is 4 m. The average jump is 2.50 m. If another class has an average of 2.50 m, too, you can't say that they jump worse than your champion. You'd compare an average with a champion. And if you want to know how far their best kid jumps, you need to know how different the kids are: in a class of twins the average tells you everything.

Rain near the Mediterranean is a class with a few champions. Rain in a winter front is a class of twins. So the first thing we need is how alike two points are, as a function of their distance.

:::{prf:algorithm} From a cell to a gauge
:label: xev-station-or-cell-alg

**Input:** a cell's record, and gauges, some of them close to each other.

1. Compare the two at every return period, not only in the mean ([Step 1](#xev-station-or-cell-step-1)).
2. From pairs of gauges, work out what a square of this size must lose ([Step 2](#xev-station-or-cell-step-2)).
3. What's missing beyond that belongs to the model ([Step 3](#xev-station-or-cell-step-3)).
4. To get a level at a gauge, let the cell be a covariate, not the answer ([Step 4](#xev-station-or-cell-step-4)).

**Output:** a level with a range for a gauge at any place in the map.
:::

(xev-station-or-cell-steps)=
## Step by step

(xev-station-or-cell-step-1)=
### Step 1: The gap grows with the return period

The quick fix would be one factor, "multiply ERA5 by 1.9". So here is the return level of both, each with a GEV of its own:

::::{figure}
:label: fig-xev-station-or-cell-curves

:::{anywidget} figures/station_or_cell.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Return levels at València from 2 to 200 years. The gauge goes from 68 to 298 millimetres and bends upwards, the cell from 39 to 128 and is nearly straight. The cell has 57 percent of the gauge at 2 years and 45 at 100"
}
:::

Move along the curves.
::::

At 2 years the cell has 57 % of the gauge, at 10 years 51 %, and at 100 years 45 %. The gauge has the heavier tail, a shape of 0.18 (0.02 to 0.34) against 0.06 (−0.06 to 0.22). The two ranges overlap a lot, so at one gauge this could be luck. But it goes the same way over the whole map, with 0.04 for all cells and 0.11 for [110 gauges](#xev-pooling). **A factor for an ordinary year is too small for a rare one.**

:::{dropdown} Code: the gauge, the cell, and the square

```python
import icechunk
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_fit_l_moments, gev_return_level

# the gauge of València: GHCN-Daily, tenths of a mm, days from 07 UTC
url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/SP000008416.csv.gz"
names = ["id", "date", "what", "value", "m", "quality", "s", "hour"]
rows = pd.read_csv(url, names=names, dtype={"value": float, "hour": str}, low_memory=False)
rows = rows[(rows.what == "PRCP") & rows.quality.isna()]
gauge = pd.Series(rows.value.values / 10, pd.to_datetime(rows.date.astype(str)), name="gauge")

# its cell in an open copy of ERA5, with the same days
storage = icechunk.s3_storage(bucket="earthmover-icechunk-era5", prefix="era5_surface_aws", region="us-east-1", anonymous=True)
store = icechunk.Repository.open(storage).readonly_session("main").store
era5 = xr.open_zarr(store, group="temporal", consolidated=False)[["cp", "lsp"]]
hourly = era5.sel(latitude=39.5, longitude=359.5).load()
hourly = 1000 * (hourly.cp + hourly.lsp)
cell = hourly.assign_coords(time=hourly.time - np.timedelta64(8, "h")).resample(time="1D").sum().to_series()

both = pd.DataFrame({"gauge": gauge, "cell": cell}).loc["1975":"2024"]
whole = both.gauge.notna().groupby(both.index.year).mean() > 0.95  # only years in which the gauge was read
both = both[both.index.year.isin(whole.index[whole])]
print(f"{whole.sum()} years, rain in a year: gauge {both.gauge.sum() / whole.sum():.0f} mm, cell {both.cell.sum() / whole.sum():.0f} mm")

laws = {}
for name in both:
    days = both[name].rename_axis("time").to_xarray()
    top = temporal_block_maxima(days, "YS").dropna("time").values
    laws[name] = [float(v) for v in gev_fit_l_moments(top)]
for T in (2.0, 10.0, 100.0):
    a, b = (float(gev_return_level(T, *laws[k])) for k in ("gauge", "cell"))
    print(f"once in {T:.0f} years: gauge {a:.0f} mm, cell {b:.0f} mm, {b / a:.0%}")

# what a mean over the cell alone would keep: two points of it, drawn again and again
rng = np.random.default_rng(0)
points = rng.random((2, 200_000, 2)) * [27.8, 21.5]  # km
away = np.linalg.norm(points[0] - points[1], axis=1)
print(f"the area alone: {np.sqrt(np.exp(-((away / 54.7) ** 0.499)).mean()):.0%}")
```

It has 46 years, since this copy of ERA5 starts in 1975, and it fits by [L-moments](#xev-l-moments). Here the ratio stays near 58 % for all three periods. That's what luck does to the tail of one record, and the reason why we don't stop at one gauge. The last line belongs to Step 2.
:::

(xev-station-or-cell-step-2)=
### Step 2: What must a square lose?

Suppose ERA5 were perfect, and its cell really were the mean over 28 × 21 km. How much of a gauge's wettest day would it keep? Hydrologists call this the *areal reduction factor*:

$$
\mathrm{ARF} = \frac{\text{wettest day of the mean}}{\text{mean of the wettest days}}
$$ (xev-station-or-cell-eq-arf)

Above is the square, and below all the points in it. We'd need a hundred gauges in one cell. We have at most a few. But we have many *pairs*, and a pair is a tiny square with two points. For two gauges at distance $d$ we can compute the factor from their records: average them day by day, and take the maximum.

:::{prf:assumption} Rain at two points is less alike the further they are apart
:label: xev-station-or-cell-a1
:enumerator: A1

$$
\rho(d) = \exp\!\left[-\left(d / L\right)^{p}\right]
$$

and the factor of any set of points is the square root of the mean of $\rho$ over all pairs in it.
:::

The square root is an old result for the standard deviation of a mean [@rodrigueziturbe1974], and hydrologists use it for maxima as well [@sivapalan1998]. For two gauges it gives $\sqrt{(1 + \rho)/2}$, because each of them is also a pair with itself. We fit $L$ and $p$ to 61 pairs closer than 100 km, with 1,116 common years, and then put a whole square into the same formula:

::::{figure}
:label: fig-xev-station-or-cell-square

:::{anywidget} figures/station_or_cell.mjs
:css: figures/start.css

{
  "figure": "square",
  "alt": "Dots: 61 pairs of gauges, with the wettest day of their mean over that of a gauge, from 0.97 at 5 kilometres to about 0.8 at 100. Line: the same for a full square, which falls faster, to 0.86 for 25 kilometres and 0.71 for 100. Near the Mediterranean it is 0.79 for 25 kilometres and elsewhere 0.90"
}
:::

Move the size of the square, and switch the region.
::::

For a cell of ERA5 it's 0.86 (0.77 to 0.92). Near the Mediterranean it's 0.79 (0.68 to 0.96), and elsewhere 0.90 (0.86 to 0.93). For the ranges I draw the *gauges* again and not the pairs, since one gauge sits in many pairs. The two regions overlap, so these pairs can't prove that the coast is different. It would fit with smaller storms there, though.

Does the formula hold for more than two points? There are 8 groups of three gauges that lie close together, all of them inland. The formula says that they keep 87 % on average, and they keep 86 %. That's less impressive than it sounds. The four groups with Navacerrada, up in the mountains above Madrid, all keep less than the formula says, and the other four a bit more. Height matters, too, and the formula only knows distance. And near the Mediterranean there's no such group, so nothing checks the number there.

(xev-station-or-cell-step-3)=
### Step 3: The rest belongs to the model

Uses [Step 2](#xev-station-or-cell-step-2).

Now what does ERA5 really keep? Here are all gauges with 15 or more complete years, each divided by the cells around it in the same years:

::::{figure}
:label: fig-xev-station-or-cell-kept

:::{anywidget} figures/station_or_cell.mjs
:css: figures/start.css

{
  "figure": "kept",
  "alt": "Map of 228 gauges, coloured by the wettest day of the cell over that of the gauge. Blue, 0.4 to 0.7, along the Mediterranean and in single places inland, and red, 0.8 to 1, over much of the interior and the north-west"
}
:::

Tap a gauge.
::::

| | A perfect square keeps | ERA5 keeps | so the model keeps of the square |
|---|--:|--:|--:|
| near the Mediterranean, 74 gauges | 79 % | 65 % (63 to 67) | 82 % |
| elsewhere, 154 gauges | 90 % | 75 % (74 to 76) | 83 % |

So roughly half of the gap is no error at all. It's the price of a mean, and no better model on this grid would close it. The rest is ERA5's. The two shares in the last column look alike, but they're loose: with the range of the perfect square it's 68 to 96 % at the Mediterranean and 81 to 87 % elsewhere. A likely reason is that a model with cells of 28 km can't make a thunderstorm. It has a recipe for them (*convective parametrisation*), and the recipe gives gentler rain. I can't show that with these data, though. ERA5 was also computed on a coarser grid of 31 km and then put onto our squares, and that would look the same.

The extreme case is Turís. On 29 October 2024 its gauge caught 710.8 mm. ERA5 has 79 mm there on that day, and no more than 99 mm anywhere within a degree. It knew that it would rain. It had no idea what kind of day this was.

(xev-station-or-cell-step-4)=
### Step 4: Don't convert the cell, ask it

Uses [Step 3](#xev-station-or-cell-step-3).

We could now divide each cell by its factor. But the factors differ from gauge to gauge, from 0.5 to 1. And in [13.4](#xev-level-maps) we already have a map that starts from the gauges and fills the space between them with what the land says. So turn the question around. Let ERA5 be one more thing that this map knows about a place:

:::{prf:assumption} Three fields that know the land and the reanalysis
:label: xev-station-or-cell-a2
:enumerator: A2

$$
\begin{aligned}\log \mu ={}& \beta_0 + b_1 \log \mu^{\text{E}} \\ &+ \mathbf{x}^\top \boldsymbol{\beta} + f_1 + e_1\end{aligned}
$$

$$
\begin{aligned}\log \tfrac{\sigma}{\mu} ={}& \gamma_0 + b_2 \log \tfrac{\sigma^{\text{E}}}{\mu^{\text{E}}} \\ &+ \mathbf{x}^\top \boldsymbol{\gamma} + f_2 + e_2\end{aligned}
$$

$$
\xi = \xi_0 + f_3 + e_3
$$

with $\mu^{\text{E}}$ and $\sigma^{\text{E}}$ from the GEV of the cells around the place, the land $\mathbf{x}$, a Gaussian process $f_k$, and a part $e_k$ that the place shares with nobody.
:::

The three $f$ and $e$ are those of [13.4](#xev-level-maps-step-1). New are only $b_1$ and $b_2$. There's no areal reduction in it: the fit finds out by itself how a gauge differs from a cell. The 110 long gauges teach it, and the 596 others, with 7,081 years, have never been seen:

::::{figure}
:label: fig-xev-station-or-cell-ways

:::{anywidget} figures/station_or_cell.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "Share of the years of 596 unseen gauges above their 1-in-10 height: 40.0 percent with the cell as it is, 11.4 with a corrected ERA5, 10.6 with the gauges and the land, and 10.2 with the gauges, the land and ERA5. A line marks 10"
}
:::

Look at the Mediterranean, too.
::::

| What it knows | Score, nats in 100 years | years above their 1-in-10 height | above their 1-in-100 height |
|---|--:|--:|--:|
| the cell as it is | −52.3 | 40.0 % | 13.09 % |
| ERA5, corrected by the 110 gauges | −2.2 | 11.4 % | 1.19 % |
| ERA5, corrected, and a field | −0.6 | 10.8 % | 1.02 % |
| the land and a field ([13.4](#xev-level-maps)) | 0 | 10.6 % | 1.23 % |
| **the land, ERA5 and a field** | **+3.8** | **10.2 %** | **1.03 %** |

A straight line in ERA5's own numbers does nearly as well as the whole map of 13.4, without any field and without a map of the land. That's remarkable for something that was off by a third. But near the Mediterranean it isn't enough. There 15.8 % of the years pass the 1-in-10 height.

Both together win by 3.8 nats in 100 years (3.0 to 4.6, with whole years drawn again). A few of the unseen gauges stand almost next to one that teaches. Without the 18 that are closer than 2 km it's 3.9, so they aren't the reason. For comparison, all the land in 13.4 was worth 7.2. And 73 years pass their 1-in-100 height, where 71 should. My guess is that the land knows where the hills are, and ERA5 where the wet winds come from. **The reanalysis is a poor answer and a very good hint.**

(xev-station-or-cell-map)=
## The map we wanted

::::{figure}
:label: fig-xev-station-or-cell-converted

:::{anywidget} figures/station_or_cell.mjs
:css: figures/start.css

{
  "figure": "converted",
  "alt": "Maps of the 100-year wettest day in Iberia: of the cells of ERA5, mostly below 120 millimetres, and of a gauge in each cell, from 62 on the northern plateau to 285 on the coast south of València. Their ratio goes mostly from 1.3 to 2.1. The high end of the range is about 1.8 times the low one everywhere"
}
:::

From the cell to a gauge somewhere in it.
::::

It goes from 62 to 285 mm. In the middle of the map a gauge has 1.61 times the level of its cell, and 1.25 to 2.08 times over 90 % of it. So no, there isn't one factor. Just south of València the cells say 122 mm, and a gauge there has 222 mm (163 to 307).

Now the ranges are wide again, 1.8 times from end to end, and that's how it should be. They now cover what the ranges in [23.3](#xev-reanalysis-maps) left out, that one garden isn't the mean of its square.

What does this map say to Turís? Its chance of more than 710.8 mm in a year is 0.010 %, once in some 10,000 years. In 13.4 it was 17,000. The two numbers aren't really different, given how little anyone knows that far out.

(xev-station-or-cell-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-station-or-cell-a1), only the distance counts | mountains, coasts | groups of gauges that keep less than the formula says | pairs from the same kind of terrain |
| [A1](#xev-station-or-cell-a1), the factor is the same for all rare days | the rarest storms are the smallest | pairs that keep less in their wettest years. Ours don't: 86.8 % in the wettest tenth and 86.3 % usually | pairs at the rarest days only, or [a model for storms](#xev-max-stable) |
| [A2](#xev-station-or-cell-a2), a line from cell to gauge | another climate, another grid | unseen gauges that pass too often in one region | teach it again there |
| the reanalysis is the same in all years | trends | the gap to the gauges [shrinks with time](#xev-reanalysis-maps-step-4) | use it for the pattern, not for the change |

(xev-station-or-cell-which)=
## Which one to use

| Your question | Take |
|---|---|
| rain on a street, a roof, a small drain | the converted map, or the nearest long gauge |
| rain on a basin of about 600 km² | the cell, but add the 20 % that the model itself loses |
| a model's extremes against stations | a square of gauges against the cell, or correct by the ARF first |
| there are no gauges at all | the cells for the pattern, and factors from a place with the same kind of rain. And say so |
| hot days | the cell, [with its height corrected](#xev-reanalysis-maps-heat) |

If you remember one thing: **a point and a square have different extremes, and both are right.**

That's the end of the chapter. The cube gave us [maxima without gaps](#xev-cube-maxima), [995 fits at once](#xev-every-cell), [a map with too much confidence](#xev-reanalysis-maps), and in the end a better map of the wettest day than the 110 gauges could give us alone.

(xev-station-or-cell-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $d$ | distance between two gauges | $\mathbb{R}_{\ge 0}$ | km |
| $\rho(d)$ | how alike the rain is at that distance | $[0, 1]$ | — |
| $L$, $p$ | how far that reaches, and how it fades | $\mathbb{R}_{>0}$ | km, — |
| $\mathrm{ARF}$ | areal reduction factor | $[0, 1]$ | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV at a gauge | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $\mu^{\text{E}}$, $\sigma^{\text{E}}$ | the same in ERA5, between the cells around it | $\mathbb{R}_{>0}$ | mm |
| $b_1$, $b_2$ | what a step in ERA5 does to a gauge | $\mathbb{R}$ | — |
| $\mathbf{x}$, $\boldsymbol{\beta}$, $\boldsymbol{\gamma}$ | the land at a place, and what the numbers make of it | $\mathbb{R}^4$ | mixed |
| $f_k$, $e_k$ | smooth field and own part of number $k$ | $\mathbb{R}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-cube/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-cube). Sources: ERA5 from the Copernicus Climate Change Service through the open copy of [Open-Meteo](https://open-meteo.com/), the gauge of València and the pairs from NOAA's GHCN-Daily [@menne2012], and the 706 gauges from AEMET.
