---
title: "2.1 · Annual, seasonal and r-largest maxima"
subtitle: "Extremes and events · getting the extremes out"
short_title: "2.1 Annual, seasonal, r-largest"
description: "Seville has 26,217 days of temperature, and the usual method keeps 72 of them. What else could you keep? One value per season answers another question. The three hottest days of each year give a narrower range that isn't more accurate, because they come from the same heatwave. One day per heatwave helps, but less than it seems."
label: "xev-block-maxima"
date: "2026-12-29"
keywords: ["extreme values", "block maxima", "seasonal maxima", "r largest order statistics", "declustering", "missing data", "return level", "GEV", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: No-U-Turn Sampler
  AEMET: Agencia Estatal de Meteorología, Spain's weather service
---

+++ {"part": "abstract"}

In [1.1](#xev-hottest-day) we kept the hottest day of each year in Seville and threw the other 364 away. So 72 numbers had to carry everything, and the 100-year level came out as anything from 45.9 to 48.2 °C. Can we keep more? Here we try three things on the same record: shorter blocks, one value per season, and the $r$ hottest days of each year. With ten days a year the range becomes three times as narrow. But on simulated records the answer isn't any closer to the truth, and that range misses it more often than not. The hottest days of a year come from the same heatwave, and one heatwave isn't ten events. We also look at what a missing month does, since a maximum doesn't complain about it.

+++

(xev-block-maxima-problem)=
## The problem

An extreme-value analysis starts with a decision that nobody talks about much: which numbers go in. Keep too few and the error bar is huge. Keep the wrong ones and the law doesn't hold. It's the same with a tide gauge or a wave buoy: a year of hourly data, and the question is which hours count as *the* extremes. **What do you keep of a long record?**

### Running example: 72 years in Seville

We use the airport of Seville again, from 1951 to 2022, as in [1.1](#xev-hottest-day). There are 26,217 days with a highest temperature. The figure shows four ways to choose from them:

::::{figure}
:label: fig-xev-block-maxima-record

:::{anywidget} figures/block_maxima.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1951 to 2022: every day in grey, going up and down with the seasons between 4 and 46.6 degrees. On top, the days that are kept. With one a year they form a row of 72 dark dots between 38 and 47 degrees. Three buttons change to one a season, in four colours, to the three hottest days and to the three hottest spells of each year"
}
:::

Every day in grey, and what we keep of it on top. Try the four buttons, and point at a year to read its values.
::::

One value a year gives 72 numbers, one a season 287, and three a year 216. More numbers sounds better. Is it?

:::{aside}
**Where the data is from.** AEMET's table has one value for each month, so it can't give us the second-hottest day. The days are NOAA's, for the same station [@menne2012]. The 72 yearly maxima are the same numbers as in [1.1](#xev-hottest-day). 81 days are missing.
:::

(xev-block-maxima-idea)=
## The idea

**ELI5: the school's best runners.** You want to know how good the runners of a school are, so you write down the winner of each year's race. That's few names. You could also write down the winner of each class, but then you mix the small children with the big ones. Or the first three of each year. That's a good idea, unless the three are siblings who train together. Then you've learned about one family, and not about three runners.

Classes are seasons, and siblings are the days of a heatwave.

:::{prf:algorithm} Keep the extremes of a record
:label: xev-block-maxima-alg

**Input:** a daily record, a block, and how many values $r$ to keep of each.

1. Choose a block that holds a whole cycle of the seasons, or one block per season ([Step 1](#xev-block-maxima-step-1), [Step 2](#xev-block-maxima-step-2)).
2. If you want more than one value: keep one day of each spell, then the $r$ largest of them ([Step 3](#xev-block-maxima-step-3)).
3. Throw out the blocks that miss too many of the days that matter ([Step 4](#xev-block-maxima-step-4)).
4. Fit the law of the $r$ largest values ([Step 5](#xev-block-maxima-step-5)).
5. Check that it still describes the largest one.

**Output:** the kept values with their dates, and a law for the block maximum.
:::

(xev-block-maxima-model)=
## What to keep

(xev-block-maxima-step-1)=
### Step 1: How long is a block?

Let $B_n$ be the days of block $n$, and $x_t$ the temperature of day $t$. We keep

$$
y_n = \max_{t \in B_n} x_t
$$ (xev-block-maxima-eq-max)

A short block gives many values, and a long block gives few. So why not weeks? We'd have 3,756 numbers and not 72.

:::{prf:assumption} The blocks are alike
:label: xev-block-maxima-a1
:enumerator: A1

All $y_n$ are independent and have the same law, a [GEV](#xev-hottest-day-eq-gev).
:::

If this holds, a year with $m$ blocks stays below $y$ with probability $F(y)^m$, and we can go from any block to a year. Let's do that with four lengths:

::::{figure}
:label: fig-xev-block-maxima-lengths

:::{anywidget} figures/block_maxima.mjs
:css: figures/start.css

{
  "figure": "lengths",
  "alt": "Histogram of block maxima with the curve of the best GEV. For weeks the histogram has two humps, near 19 and 37 degrees, and the curve has one in between, so it misses both and runs on to 50 degrees. For years the histogram has one hump near 42 degrees and the curve follows it"
}
:::

The maxima of all blocks, and the GEV that fits them best. Go from weeks to years.
::::

| Block | How many | A typical year has | Once in 100 years |
|---|--:|--:|--:|
| a week | 3,756 | 44.3 °C | 49.6 °C |
| a month | 864 | 42.2 °C | 46.9 °C |
| three months | 289 | 41.8 °C | 46.3 °C |
| a year | 72 | 42.4 °C | 46.2 °C |
| *in the record* | | *42.45 °C* | |

"A typical year" is the level that every second year passes, so we can check it. With weeks the law says 44.3 °C, and Seville gets that hot in one year out of six or so. The 100-year level is more than 3 °C too high.

The histogram shows why. A week in January and a week in July don't have the same law, so [A1](#xev-block-maxima-a1) is wrong, and the GEV has to stretch over both. With three months it gets nearly the right numbers from a curve that fits nothing. That's luck.

**A block has to hold the whole cycle.** For temperature that's a year. For the storm surge of a tide gauge it's a year as well, or a whole storm season.

:::{aside}
These four fits are maximum likelihood, since we only want to look. So the 46.2 °C for a year differs a bit from the 46.6 °C of [1.1](#xev-hottest-day), which has a prior on the shape.
:::

:::{dropdown} Code: the record, and blocks of four lengths

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.extraction import decluster_separation, r_largest_block_maxima, temporal_block_maxima
from pyrox_xtreme.primitives import gev_cdf, gev_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# every day at Seville airport, from NOAA's GHCN-Daily. A day without a reading isn't in the file
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SPE00120512.csv", dtype=str)
table = table[(table.ELEMENT == "TMAX") & table.Q_FLAG.isna()]
time = pd.to_datetime(table.DATE).to_numpy()
days = xr.DataArray(table.DATA_VALUE.to_numpy(float) / 10, coords={"time": time}, dims="time").sel(time=slice("1951", "2022"))

for name, block in {"weeks": "7D", "months": "MS", "seasons": "QS-DEC", "years": "YS"}.items():
    y = temporal_block_maxima(days, block)
    print(f"{y.notnull().sum().item()} {name}, on average {y.mean().item():.1f} °C")
```
:::

(xev-block-maxima-step-2)=
### Step 2: One law for each season

Seasons aren't useless. They just can't share one law. So give each season its own:

::::{figure}
:label: fig-xev-block-maxima-seasons

:::{anywidget} figures/block_maxima.mjs
:css: figures/start.css

{
  "figure": "seasons",
  "alt": "Return level against return period for the four seasons. At a hundred years summer is highest with 46.6 degrees, then autumn with 43.9, spring with 41.1 and winter with 28.1. The bands of summer and autumn come close to each other beyond a hundred years"
}
:::

The hottest day of each season, with the range of 90 % of the posterior. Point at a return period to read all four.
::::

| Season | Hottest day so far | Once in 100 years | 90 % range |
|---|--:|--:|--:|
| winter | 28.0 °C, 28 February 1960 | 28.1 °C | 27.0 to 30.5 °C |
| spring | 41.0 °C, 20 May 2022 | 41.1 °C | 40.1 to 43.3 °C |
| summer | 46.6 °C, 23 July 1995 | 46.6 °C | 45.8 to 48.2 °C |
| autumn | 44.8 °C, 5 September 2016 | 43.9 °C | 43.0 to 45.7 °C |

**This answers another question.** 41 °C in May is a problem for the wheat and for schools without cooling, and the yearly maximum never sees it. For the hottest day of the *year*, the seasons don't help. If they don't depend on each other, a year stays below $y$ when all four do,

$$
F_{\text{year}}(y) = \prod_{s=1}^{4} F_s(y)
$$ (xev-block-maxima-eq-seasons)

and that gives 46.7 °C (45.9 to 48.4). It's the answer of [1.1](#xev-hottest-day) again, and the range isn't any narrower. Only the summer matters for it, with a little help from September.

Two traps are in the calendar:

- **Winter crosses the new year.** December 2015 belongs to the winter of 2016. With blocks that start in January, `"3MS"`, you'd put December together with October. `"QS-DEC"` starts the seasons in December.
- **The heat doesn't read the calendar.** In 1970 and 2016 the hottest day of the year was 5 September. If you keep only June to August, 2016 gets 42.3 °C and not 44.8 °C.

:::{dropdown} Code: the seasons

```python
season = temporal_block_maxima(days, "QS-DEC", min_periods=80, keep_time=True)
for month, name in {12: "winter", 3: "spring", 6: "summer", 9: "autumn"}.items():
    y = season[season.time.dt.month == month].dropna("time")
    print(f"{name}: {y.size} blocks, the hottest day had {y.max().item()} °C on {str(y.time_of_max[y.argmax()].values)[:10]}")
```

The record starts in January 1951 and ends in December 2022, so the first and the last winter are cut. `min_periods=80` drops both, and 71 winters stay.
:::

(xev-block-maxima-step-3)=
### Step 3: More than one value a year

Now keep the year as the block, and take its $r$ largest values:

$$
y_n^{(1)} \ge y_n^{(2)} \ge \dots \ge y_n^{(r)}
$$ (xev-block-maxima-eq-largest)

It seems fair. In 1995 Seville had 46.6 °C, and the second-hottest day had 45.6 °C. That's hotter than the hottest day of almost every other year, and [1.1](#xev-hottest-day) threw it away. But look at when it was:

::::{figure}
:label: fig-xev-block-maxima-season

:::{anywidget} figures/block_maxima.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "The highest temperature of each day from April to October 1995. The three hottest days, 46.6, 45.6 and 44.4 degrees, sit on the same peak in the second half of July. With the other button, the three marks are on three separate peaks, on 23 July, 29 July and 13 August, each with a shaded band around it"
}
:::

One hot season. Switch between the hottest days and the hottest spells, and move through the years.
::::

The five hottest days of 1995 are 18, 19, 20, 22 and 23 July. **That's one heatwave, counted five times.** And 1995 isn't special. In 42 % of the years the second-hottest day is right next to the hottest one. The three hottest days come from two spells on average, and the ten hottest from four.

So before we keep the largest values, we keep only one day of each spell. We look at the peaks, the days that are hotter than the day before and the day after. We take the highest peak, cross out the ones around it, take the highest one that's left, and so on. Two peaks are at least 5 days apart. In 1995 this gives 46.6, 41.6 and 41.6 °C.

:::{aside}
**Why 5 days?** Take the usual temperature of the date away, and what's left still knows about yesterday, but after 5 days only a little (a correlation of 0.2). With 3, 7 or 10 days, the 100-year level of [Step 5](#xev-block-maxima-step-5) stays at 46.3 °C. [Chapter 3](#xev-ch3) does this properly.
:::

:::{dropdown} Code: the largest days, and the largest spells

```python
hottest_days = r_largest_block_maxima(days, "YS", r=3, keep_time=True)
peaks = decluster_separation(days, threshold=-np.inf, min_separation=5)
hottest_spells = r_largest_block_maxima(peaks, "YS", r=3, keep_time=True)
for name, top in {"days": hottest_days, "spells": hottest_spells}.items():
    one = top.sel(time="1995").squeeze()
    print(name, one.values, one.time_of_max.values.astype("datetime64[D]"))
```

`decluster_separation` looks for local peaks, days that are hotter than their neighbours. Here the missing days aren't in the series at all, so the days on both sides of a gap count as neighbours. If a missing day is in your series as `NaN`, it's no neighbour, and a hot day next to it can still be a peak.
:::

(xev-block-maxima-step-4)=
### Step 4: Was the block observed?

A mean with missing days is a bit noisier. A maximum with missing days is **too low, always**, and nothing tells you. We can measure it: Seville is nearly complete, so we take days away and look at what's left of the yearly maximum.

::::{figure}
:label: fig-xev-block-maxima-gaps

:::{anywidget} figures/block_maxima.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "Bars of how much too low a yearly maximum is. When days are lost in a row from the hot season, 30 days cost 0.49 degrees on average and 60 days 1.84. When days are lost here and there, 30 per cent of them cost 0.29 degrees and 60 per cent 0.82"
}
:::

What's missing from the yearly maximum, on average over 100 tries. Switch between a hole and single days.
::::

Look at the 30 %. If you lose 30 % of the days here and there, that's about 110 days a year, and the maximum drops by 0.29 °C. Lose 30 days in a row in the hot season, and it drops by 0.49 °C. **A heatwave protects you from single gaps, because its other days are still there. It doesn't protect you from a broken thermometer.**

The usual rule is to count the days of the year, with `min_periods=330` or so. This rule is blind for what matters. A year without July still has 334 days, so it passes, and its maximum is 0.7 °C too low on average and 5 °C in the worst year. Count the days of the hot season instead. In our record, the worst year has 110 of the 122 days from June to September, so we keep all 72.

:::{dropdown} Code: count the days that matter

```python
hot = days[days.time.dt.month.isin([6, 7, 8, 9])]
enough = hot.groupby("time.year").count() >= 110
print("years with fewer than 110 of the 122 hot days:", enough.year[~enough].values)
```
:::

(xev-block-maxima-step-5)=
### Step 5: The law of the r largest

Uses [Step 3](#xev-block-maxima-step-3).

For the largest value we have the GEV. What about the second and the third? Let's write the GEV with a shorthand,

$$
\begin{aligned}
F(y) &= e^{-t(y)} \\
t(y) &= \left[ 1 + \xi \, \frac{y - \mu}{\sigma} \right]^{-1/\xi}
\end{aligned}
$$ (xev-block-maxima-eq-rate)

Then $t(y)$ has a meaning: it's **how many events above $y$ you expect in a year**. If you expect $t$ of them and they come independently, the chance of none is $e^{-t}$, and that's the GEV. The same counting gives the law of the first $r$ values:

:::{prf:assumption} The values of one block are separate events
:label: xev-block-maxima-a2
:enumerator: A2

Events above a high level come independently of each other, and $y_n^{(1)}, \dots, y_n^{(r)}$ are the largest of them.
:::

:::{important} The r largest values of a block
$$
\begin{aligned}
& p\left( y^{(1)}, \dots, y^{(r)} \right) = \\
& \quad e^{-t(y^{(r)})} \prod_{k=1}^{r} \frac{t(y^{(k)})^{1+\xi}}{\sigma}
\end{aligned}
$$ (xev-block-maxima-eq-r)
:::

You can read it from right to left: there's an event at each of the $r$ values, and nothing else above the lowest of them. For $r = 1$ it's the GEV. **The three parameters are the same for every $r$**, and that's the trick: the second and third value teach us about the law of the first [@smith1986; @tawn1988]. The first of these two papers is about the $r$ largest events of a year, and the second one deals with our problem, for the sea level at Lowestoft and Great Yarmouth: first make the events independent.

The priors are those of [1.1](#xev-hottest-day-a3). And here's what we get for one to ten values a year:

::::{figure}
:label: fig-xev-block-maxima-more

:::{anywidget} figures/block_maxima.mjs
:css: figures/start.css

{
  "figure": "more",
  "alt": "Two rows of intervals for one to ten values a year. The 100-year level falls slowly from 46.6 to 46.1 degrees, and its range shrinks from 2.3 to below 1 degree, for days and for spells. With the other button, the typical year: from the hottest days it climbs from 42.3 to 43.3 degrees, away from the dashed line of the record at 42.45, and from the hottest spells it stays near the line up to six values"
}
:::

The 100-year level with its 90 % range. Then press "The typical year", where we know the answer: the dashed line.
::::

| Kept of each year | Once in 100 years | 90 % range | A typical year has |
|---|--:|--:|--:|
| the hottest day | 46.6 °C | 45.9 to 48.1 °C | 42.3 °C (42.0 to 42.7) |
| 3 hottest days | 46.4 °C | 45.9 to 47.2 °C | 43.0 °C (42.8 to 43.3) |
| 10 hottest days | 46.1 °C | 45.8 to 46.6 °C | 43.3 °C (43.1 to 43.5) |
| 3 hottest spells | 46.3 °C | 45.8 to 47.1 °C | 42.6 °C (42.3 to 42.9) |
| 10 hottest spells | 46.1 °C | 45.9 to 46.5 °C | 42.9 °C (42.7 to 43.2) |

The range shrinks a lot. If you stop here, ten days a year look like a great deal: 0.8 °C wide and not 2.3 °C.

:::{aside}
These fits come from a fine grid over the three parameters and not from chains, so a last digit can differ from [1.1](#xev-hottest-day).
:::

:::{dropdown} Code: the law and the fits

```python
def hottest(top):
    location = numpyro.sample("location", dist.Normal(40.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    t = -jnp.log(gev_cdf(top, location, scale, shape))
    # each value's GEV density without its exp(−t), then one exp(−t) for the lowest value of the year
    numpyro.factor("top", (gev_log_prob(top, location, scale, shape) + t).sum() - t[:, -1].sum())


def draw(top):
    top = jnp.asarray(top)
    start = {"location": top[:, 0].mean(), "scale": top[:, 0].std(), "shape": 0.0}
    kernel = NUTS(hottest, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), top)
    return run.get_samples()


for name, top in {"one a year": hottest_days[:, :1], "3 days": hottest_days, "3 spells": hottest_spells}.items():
    s = draw(top.values)
    for T in (2.0, 100.0):
        low, middle, high = np.quantile(gev_return_level(T, s["location"], s["scale"], s["shape"]), [0.05, 0.5, 0.95])
        print(f"{name}, once in {T:.0f} years: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```

pyrox-xtreme has no distribution for the $r$ largest values yet, so we write the density with `numpyro.factor`.
:::

(xev-block-maxima-test)=
## Does it hold?

### Does the law still describe the hottest day?

The last column of the table is the first warning. Every second year in the record passes 42.45 °C. The fit to the ten hottest days says 43.3 °C, and its range from 43.1 to 43.5 °C doesn't even come close. Here's the whole law against the 72 maxima:

::::{figure}
:label: fig-xev-block-maxima-levels

:::{anywidget} figures/block_maxima.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "Return levels of the hottest day of the year. The curve from ten days a year starts more than one degree above the yearly maxima, crosses the dashed curve from one value a year near twenty years and ends below it. The curve from three spells a year follows the maxima. The bands of both are much narrower than the grey one"
}
:::

The law of the yearly maximum, from one value a year in grey and from more values in colour. Move the slider from 1 to 10, for days and for spells.
::::

The curve from ten days is too high on the left and flat on the right. The law thinks it has seen ten separate events a year, all close to the top. So it expects the hottest one to be higher than it was. With three spells a year the curve goes through the points.

**This check costs nothing, so always do it:** fit with $r$ values, and compare the law of the first one with the block maxima.

### Is the narrower range right?

For this we need a climate whose 100-year level we know, so we simulate one. It has the seasonal cycle of Seville, its day-to-day scatter, and a memory from one day to the next, so it gets heatwaves. In 200,000 simulated years the 100-year level is 46.6 °C. Now make 400 records of 72 years, and fit each of them:

| Kept of each year | Width of the 90 % range | The truth is inside | Typical error of the level |
|---|--:|--:|--:|
| the hottest day | 2.4 °C | 91 % | 0.63 °C |
| 3 hottest days | 1.4 °C | 70 % | 0.63 °C |
| 10 hottest days | 0.8 °C | **45 %** | 0.63 °C |
| 2 hottest spells | 1.9 °C | 87 % | 0.57 °C |
| 3 hottest spells | 1.6 °C | 85 % | 0.54 °C |
| 5 hottest spells | 1.3 °C | 78 % | 0.54 °C |
| 10 hottest spells | 0.8 °C | 44 % | 0.62 °C |

Look at the last column first. With ten days a year the error is 0.63 °C, exactly as with one. **Nine more days a year taught us nothing about the 100-year level. They only made us sure.**

With one day per spell we do learn something: the error falls by 14 % with three spells. That's as much as you'd get from about a third more years of data. But the range shrinks faster than the error, so even here it's too narrow, and holds the truth in 85 % of the records.

And after five spells it gets worse again. The tenth-hottest spell of a year has 36 °C. That's an ordinary summer day in Seville, and the limit law was never made for it.

:::{aside}
**How close is the made-up climate?** Its yearly maxima have a mean of 42.5 °C and a spread of 1.6 °C, against 42.4 and 1.7 °C in Seville. The two hottest days are neighbours in 36 % of the years, against 42 %. It has no trend, and its years don't differ in anything but chance.
:::

### And the warming?

[1.1](#xev-hottest-day-test) ended with a problem: the second half of the record is hotter. Do more values a year help with that?

| Fitted to | The hottest day | 3 hottest spells |
|---|--:|--:|
| 1951 to 1986 | 45.8 °C (44.9 to 48.2) | 45.5 °C (44.8 to 46.9) |
| 1987 to 2022 | 47.6 °C (46.2 to 51.3) | 47.0 °C (46.1 to 49.0) |
| both | 46.6 °C (45.9 to 48.1) | 46.3 °C (45.8 to 47.1) |

No. They make it worse in a way: the range for the whole record ends at 47.1 °C, and the second half alone has its median at 47.0 °C. More values shrink the error that comes from having few numbers. **They don't touch the error that comes from a wrong assumption.** For the trend itself they're useful, though, and [chapter 8](#xev-ch8) needs all the help it can get.

(xev-block-maxima-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-block-maxima-a1), the blocks are alike | the block is shorter than the cycle | two humps in the histogram | a year, or a law for each season, or a [seasonal cycle in the parameters](#xev-ch7) |
| [A1](#xev-block-maxima-a1), full blocks | the thermometer was broken in summer | nothing! | count the days of the season that matters |
| [A1](#xev-block-maxima-a1), no trend | the climate warms | two halves with different levels | a trend in the location ([chapter 8](#xev-ch8)) |
| [A2](#xev-block-maxima-a2), separate events | the largest days are one heatwave, or the largest hours one storm | the law of the maximum is too high in a typical year | one value per event ([chapter 3](#xev-ch3)) |
| [A2](#xev-block-maxima-a2), all of them extreme | $r$ is too large | the level drifts as $r$ grows | a smaller $r$ |

(xev-block-maxima-which)=
## Which one to use

| You want | Keep |
|---|---|
| the hottest day of the year, from a long record | one value a year. It's honest |
| the same from a short record | the 2 or 3 largest **events** a year, and say that the range is a bit too narrow |
| heat in spring, or rain in autumn | one value a season, and a law for each |
| more than that from daily data | all events above a threshold ([chapter 3](#xev-ch3), [chapter 5](#xev-ch5)) |
| weekly or monthly maxima in one law | don't |

If you remember one thing: **count events, not days.** A narrower error bar isn't more knowledge if the new numbers say the same thing twice.

Next are [maxima in space](#xev-space-maxima), where neighbours are a problem again, only now they're places.

(xev-block-maxima-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_t$ | highest temperature of day $t$ | $\mathbb{R}$ | °C |
| $B_n$ | the days of block $n$ | set | — |
| $y_n$ | largest value of block $n$ | $\mathbb{R}$ | °C |
| $y_n^{(k)}$ | $k$-th largest value of block $n$ | $\mathbb{R}$ | °C |
| $r$ | number of values kept of each block | 1 to 10 | — |
| $m$ | number of blocks in a year | $\mathbb{R}_{>0}$ | — |
| $\mu$, $\sigma$ | location and scale of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C |
| $\xi$ | shape of the GEV | $\mathbb{R}$ | — |
| $F$, $F_s$ | probability that a block, or season $s$, stays below a value | $[0, 1]$ | — |
| $t(y)$ | events above $y$ that you expect in a block | $\mathbb{R}_{\ge 0}$ | — |

A **spell** is a run of hot days that we count as one event: here, all days less than 5 days from its peak. The **typical error** is the root of the mean squared error over the 400 records.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seville-block-maxima/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seville-block-maxima). Source of the days: NOAA.
