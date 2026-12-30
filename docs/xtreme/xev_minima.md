---
title: "2.3 · Minima: cold nights and low river flows"
subtitle: "Extremes and events · getting the extremes out"
short_title: "2.3 Minima"
description: "Extreme-value laws are made for maxima. For the coldest night in Zaragoza you flip the sign, and that's all. For the lowest flow of the Ebro it isn't: the law doesn't know that a river can't run below zero, and a quarter of it lies there. Tell it, and the error of the 100-year flow falls by more than half."
label: "xev-minima"
date: "2026-12-30"
keywords: ["extreme values", "block minima", "low flow", "7Q10", "drought", "cold nights", "return level", "GEV", "hydrological year", "Ebro", "Zaragoza", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: No-U-Turn Sampler
  AEMET: Agencia Estatal de Meteorología, Spain's weather service
  7Q10: the 7-day low flow that comes once in 10 years
---

+++ {"part": "abstract"}

Everything so far was about the largest value: the hottest day, the wettest day. But pipes burst on the coldest night, and a power plant stops when its river runs low. In this tutorial we take two minima from one city, Zaragoza: the coldest night of 75 winters, and the lowest flow of the Ebro in 28 years. The trick is one line, since a minimum is the maximum of the numbers with their sign flipped. For the nights that's enough, once the year is cut in summer and not in the middle of the cold. For the river it isn't. The law doesn't know that a river can't run below zero, so it says that it might. When we tell it, the typical error of the 100-year flow falls from 5.5 to 2.2 m³/s on simulated records.

+++

(xev-minima-problem)=
## The problem

The laws of [1.1](#xev-hottest-day) are laws of maxima. You can prove that the largest of many numbers goes to a [GEV](#xev-hottest-day-eq-gev), and the packages fit a GEV to the largest of many numbers. Then someone asks about the lowest sea level in a harbour, the smallest sea-ice cover, or the coldest water a reef has to survive. **What do you do with a minimum?**

### Running example: Zaragoza, on the Ebro

We take two records from the same city:

- **The nights.** The lowest temperature of every day at the airport, from July 1951 to June 2026.
- **The river.** The flow of the Ebro at Zaragoza, every day from 1992 to 2019. Forty thousand square kilometres drain to this point, and in summer there isn't much left of it.

::::{figure}
:label: fig-xev-minima-record

:::{anywidget} figures/minima.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1951 to 2026: every night in grey, going up and down with the seasons between minus 11 and 28 degrees, and along the lower edge the coldest night of each of 75 winters in blue, from minus 11.4 to minus 0.4 degrees, rising slowly. With the other button, the flow of the Ebro from 1992 to 2019 on an axis in steps that multiply, from 14 to nearly 2,700 cubic metres per second, and the lowest 7-day flow of each year in orange between 19 and 59"
}
:::

Every day in grey, and the smallest value of each year in colour. Switch between the two records, and point at a year.
::::

It's the plot of yearly maxima from [2.1](#xev-block-maxima), upside down. The coldest night was −11.4 °C, on 5 February 1963. The lowest week of the river was in July 2002, with 19 m³/s. A normal day has 99.

:::{aside}
**Where the data is from.** The nights are NOAA's [@menne2012]. The river comes from CAMELS-ES [@casado2025], which takes it from the yearbook of Spain's gauges. There it's rounded in mm per day, so at Zaragoza it goes in steps of 4.7 m³/s. In a flood nobody would notice. For a low flow it's a lot, and we come back to it in [Step 4](#xev-minima-step-4).
:::

(xev-minima-idea)=
## The idea

**ELI5: the deepest puddle.** You have a machine that finds the highest hill in a landscape, and you want the deepest hole. You don't need another machine. Turn the landscape upside down: every hole becomes a hill, and the deepest one is the highest. Run the machine, and turn the answer back.

There's one catch. A hole can have a floor of rock, and once it's upside down, it's a ceiling that the machine has never heard of. You have to tell it.

:::{prf:algorithm} The law of a minimum
:label: xev-minima-alg

**Input:** a daily record, and the question "how low?".

1. Flip the sign of every number ([Step 1](#xev-minima-step-1)).
2. Cut the record into years at the time when the minimum can't come ([Step 2](#xev-minima-step-2)).
3. Take the largest flipped value of each year, and fit a GEV ([Step 3](#xev-minima-step-3)).
4. If there's a value that can't be passed, such as zero flow, give the law this floor ([Step 4](#xev-minima-step-4)).
5. Flip the return level back.

**Output:** the level that a year falls below with a chance of $1/T$, and its range.
:::

(xev-minima-model)=
## From a minimum to a maximum and back

(xev-minima-step-1)=
### Step 1: Flip the sign

Let $B_n$ be the days of year $n$, and $x_t$ the value of day $t$. The smallest one is

$$
m_n = \min_{t \in B_n} x_t = -\max_{t \in B_n} (-x_t)
$$ (xev-minima-eq-flip)

So $y_n = -m_n$ is a maximum, and it gets the GEV, $P(y_n \le y) = F(y)$ with a location $\mu$, a scale $\sigma$ and a shape $\xi$. All three belong to the flipped numbers. The chance that a year goes below $x$ is the chance that its flipped value goes above $-x$,

$$
P(m_n < x) = 1 - F(-x)
$$ (xev-minima-eq-below)

and the level that comes once in $T$ years is the usual [return level](#xev-hottest-day) $y_T$ of the flipped numbers, with its sign turned back:

$$
x_T = -y_T
$$ (xev-minima-eq-level)

::::{figure}
:label: fig-xev-minima-mirror

:::{anywidget} figures/minima.mjs
:css: figures/start.css

{
  "figure": "mirror",
  "alt": "Histogram of the coldest night of 75 winters between minus 12 and 0 degrees, most of them near minus 4.5, with a curve that has its long side to the left. With the second button everything is mirrored: numbers from 0 to 12, and the long side is on the right. With the third button an orange curve that wasn't flipped follows the histogram nearly as well, but stops at 0.2 degrees on the right"
}
:::

The coldest night of 75 winters. Flip it, then press "If you forget to flip".
::::

**What if you forget?** The software won't complain. It fits the law of maxima to −4.7, −8.4, −11.4 and so on, and the curve looks fine. The likelihood is worse by 0.9 nats, which is nothing. But a GEV has one side made for the extremes and one side that just ends, and now they've changed places. This law says that no winter can stay above 0.2 °C, and its 100-year night has −10.1 °C and not −10.5 °C.

Before rounding that's 0.3 °C, so it's a small mistake. But you only know because we did both.

:::{aside}
These two curves are maximum likelihood, to compare like with like. The −10.8 °C of [Step 3](#xev-minima-step-3) is Bayesian, with a prior on the shape.
:::

:::{dropdown} Code: the nights, and the two ways to take a minimum

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.extraction import temporal_block_maxima, temporal_block_minima
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# every night at Zaragoza airport, from NOAA's GHCN-Daily
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000009434.csv", dtype=str)
table = table[(table.ELEMENT == "TMIN") & table.Q_FLAG.isna()]
nights = pd.Series(table.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(table.DATE))
# NOAA lacks 14 Februaries. AEMET has their coldest nights, and two of them were the coldest of the winter
nights = pd.concat([nights, pd.Series({pd.Timestamp("1953-02-04"): -8.4, pd.Timestamp("1973-02-04"): -5.4})])
nights = nights.sort_index()["1951-07":"2026-06"]
nights = xr.DataArray(nights.to_numpy(), coords={"time": nights.index.to_numpy()}, dims="time")

coldest = temporal_block_minima(nights, "YS-JUL", keep_time=True)
flipped = -temporal_block_maxima(-nights, "YS-JUL")
print("the same:", bool((coldest == flipped).all()))
print(f"{coldest.size} winters, the coldest night had {coldest.min().item()} °C on {str(coldest.time_of_min[coldest.argmin()].values)[:10]}")
```

`"YS-JUL"` starts the years in July. That's the next step.
:::

(xev-minima-step-2)=
### Step 2: Cut the year where nothing happens

For the hottest day of the year, 1 January is a good place to cut. For the coldest night it's the worst one.

::::{figure}
:label: fig-xev-minima-cut

:::{anywidget} figures/minima.mjs
:css: figures/start.css

{
  "figure": "cut",
  "alt": "Bars of the month in which the coldest night comes: January 28 times, December 20, February 15, November 6 and March 5. A dashed line marks where the year is cut. In January it goes through the middle of the cold season, and five times two years in a row have their coldest night within 30 days of each other. With a cut from April to November this never happens. With the other button, the lowest flows of the Ebro come from June to September"
}
:::

When the minimum comes, and where the year is cut. Move the cut, for the nights and for the river.
::::

With calendar years, the winter of 1963 gives two minima: −8.4 °C on Christmas Day 1962 and −11.4 °C on 5 February. They're in different years, so both are kept. **It happens with 13 winters: they're used twice. And 13 others aren't used at all**, because the winters on each side beat them. The law assumes that the numbers are independent, and one hard winter isn't two events.

So cut in summer. The winters run from July to June, and we name each one after its January.

The river is the other way round. Its low season usually goes from June to September, so the calendar year is fine. But hydrologists in Spain start their year in October, when the rains come back. That works here as well. Just don't cut in August.

**The rule: look at when your extreme comes, and cut on the other side of the year.**

And how much does the wrong cut cost? Not much, this time. The 100-year night goes from −10.8 to −11.0 °C. We keep the right one because it's free.

:::{admonition} Missing days make a minimum too high
:class: note

In [2.1](#xev-block-maxima-step-4) we saw that a maximum with missing days is too low. A minimum is too high, for the same reason, and again nothing tells you. NOAA's record of Zaragoza has no February in 14 of the 75 winters. Two of these Februaries had the coldest night. In 1953 that's −8.4 °C, and without it we'd have −5.6 °C. AEMET has the months that NOAA lacks, so we take them from there.
:::

(xev-minima-step-3)=
### Step 3: The coldest night

Now it's the model of [1.1](#xev-hottest-day), with the flipped numbers:

:::{prf:assumption} The winters are alike
:label: xev-minima-a1
:enumerator: A1

The $y_n = -m_n$ are independent, and all have the same GEV with $\mu$, $\sigma$ and $\xi$.
:::

The priors are wide for the location and the scale, $\mu \sim \mathcal{N}(5, 5^2)$ and $\sigma \sim \mathrm{HalfNormal}(5)$ in °C, and $\xi \sim \mathcal{N}(0, 0.2^2)$ as before. Mind the sign: a location of 5 means a typical winter with −5 °C.

::::{figure}
:label: fig-xev-minima-levels

:::{anywidget} figures/minima.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "Return levels of the coldest night, which go down as the return period grows: from minus 4 degrees every second winter to minus 10.8 once in a hundred years, with a band from minus 13.0 to minus 9.7. The 75 winters lie along the curve. With the other button there are two curves. That of 1989 to 2026 is about three degrees above that of 1952 to 1988 at a hundred years"
}
:::

The return level goes down now. Point at a return period, then press "Two halves".
::::

| Once in | Coldest night | 90 % range |
|---|--:|--:|
| 2 years | −4.7 °C | −5.1 to −4.3 °C |
| 10 years | −7.8 °C | −8.6 to −7.2 °C |
| 50 years | −10.0 °C | −11.7 to −9.1 °C |
| 100 years | −10.8 °C | −13.0 to −9.7 °C |

The range is longer on the cold side, as it was longer on the hot side in Seville. **The long end always points to the extremes**, and it's a good check that you flipped everything back.

:::{dropdown} Code: fit the flipped numbers, and flip the answer

```python
def smallest(y, centre, spread, floor=False):
    location = numpyro.sample("location", dist.Normal(centre, spread))
    scale = numpyro.sample("scale", dist.HalfNormal(spread))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    if floor:  # Step 4: x can't fall below zero
        numpyro.factor("floor", jnp.where((shape < 0) & (location * shape >= scale), 0.0, -jnp.inf))
    numpyro.factor("y", gev_log_prob(y, location, scale, shape).sum())


def levels(minima, centre, spread, floor=False):
    y = -jnp.asarray(minima)
    start = {"location": y.mean(), "scale": y.std(), "shape": -0.5 if floor else -0.1}
    kernel = NUTS(smallest, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=1000, num_samples=2000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y, centre, spread, floor)
    s = run.get_samples()
    for T in (10.0, 100.0):
        low, middle, high = np.quantile(-gev_return_level(T, s["location"], s["scale"], s["shape"]), [0.05, 0.5, 0.95])
        print(f"  once in {T:.0f} years: {middle:.1f} ({low:.1f} to {high:.1f})")


print("the coldest night, °C")
levels(coldest.values, 5.0, 5.0)
```
:::

(xev-minima-step-4)=
### Step 4: A river has a floor

Now the river, in the same way. First, what's the lowest flow of a year? A single day can be a sluice that someone closed, or a reading that went wrong. So it's usual to take the mean over 7 days, and then the smallest of these means [@smakhtin2001]. The level that comes once in 10 years even has a name, 7Q10, and rules about sewage plants are built on it.

We fit the plain GEV to the flipped flows. Look at the single days first:

::::{figure}
:label: fig-xev-minima-floor

:::{anywidget} figures/minima.mjs
:css: figures/start.css

{
  "figure": "floor",
  "alt": "Return levels of the lowest flow of a year, with a line at zero and the area below it shaded: here the river would run backwards. The band of the plain law crosses zero at a return period of about fifty years for single days. With a floor at zero, or on the logarithm, the band stays above the line. More buttons change from single days to means over 7 and 30 days"
}
:::

The lowest flow of a year under three laws. Start with the plain one, and look at where its band goes.
::::

The 100-year flow of a single day is 10 m³/s, with a range from **−5** to 15. The Ebro would run from the sea to the mountains. For the 7-day flow the range ends at 1.4 m³/s, so it looks fine, but a quarter of the posterior still allows less than nothing.

The GEV isn't broken. It has never heard of rivers. When $\xi < 0$, the flipped numbers have a ceiling at $\mu - \sigma/\xi$, and flipped back it's a floor:

$$
x_{\text{floor}} = \frac{\sigma}{\xi} - \mu
$$ (xev-minima-eq-floor)

When $\xi \ge 0$ there's no floor at all. So what we know about rivers is a condition on the parameters:

:::{prf:assumption} The floor is not below zero
:label: xev-minima-a2
:enumerator: A2

$\xi < 0$ and $x_{\text{floor}} \ge 0$: no year can have a negative flow.
:::

:::{important} A floor in one line
Give a law with $\xi \ge 0$, or with $x_{\text{floor}} < 0$, a probability of zero in the prior. Since $\xi$ is negative, $x_{\text{floor}} \ge 0$ is the same as

$$
\mu \xi \ge \sigma
$$ (xev-minima-eq-condition)
:::

There's another way that many people use: take the logarithm first, and fit the GEV to $-\log m_n$. Then every level is positive, whatever the parameters are. Here are the three, for the 7-day flow:

| Law | Once in 10 years (7Q10) | Once in 100 years | 90 % range |
|---|--:|--:|--:|
| plain GEV | 21.9 m³/s | 14.9 m³/s | 1.4 to 19.5 m³/s |
| with a floor at zero | 22.5 m³/s | 16.2 m³/s | 10.9 to 19.7 m³/s |
| on the logarithm | 22.1 m³/s | 15.8 m³/s | 8.8 to 19.6 m³/s |

The medians agree, and so do the upper ends. **Only the lower end moves**, and for a drought that's the end you plan for. With the floor the range is half as wide, and no data was added. We only said something that everybody knew.

:::{aside}
**And the rounding?** For single days the steps of 4.7 m³/s are visible in the figure, as rows of points. You can give each value the probability of its whole step, $F(-x + h) - F(-x - h)$ with half a step $h$, and not a density. With the floor, the 100-year flow of a day goes from 12.7 to 12.9 m³/s, and the range from 8.8–15.7 to 8.9–16.4. So it isn't what matters here.
:::

:::{dropdown} Code: the river

CAMELS-ES is one file of 400 MB, so here are the 28 values. The comment says how they come out of it.

```python
# import zipfile
# archive = zipfile.ZipFile("CAMELS-ES_v110.zip")  # from https://zenodo.org/records/15040948
# table = pd.read_csv(archive.open("v110/timeseries/csv/camelses/camelses_9011.csv"), index_col="date", parse_dates=True)
# flow = table.streamflow["1992":"2019"] * 40877 / 86.4  # mm/day over 40,877 km², in m³/s
# week = flow.rolling(7).mean().dropna()
# lowest = temporal_block_minima(xr.DataArray(week.to_numpy(), coords={"time": week.index.to_numpy()}, dims="time"), "YS")
lowest = np.array([
    28.39, 33.12, 29.07, 22.98, 27.04, 29.74, 33.80, 35.82, 34.47, 30.42, 18.92, 25.69, 37.17, 31.77,
    29.07, 37.85, 47.99, 42.58, 39.20, 22.31, 21.63, 50.01, 59.47, 37.17, 38.53, 22.31, 44.61, 39.20,
])  # fmt: skip
for floor in (False, True):
    print("the lowest 7-day flow, m³/s,", "with a floor" if floor else "without a floor")
    levels(lowest, -40.0, 40.0, floor)
```
:::

(xev-minima-test)=
## Does it hold?

### Is the narrower range right?

In [2.1](#xev-block-maxima-test) a narrower range was a trap. So we test this one too. We draw 300 records of 28 years from a law with a floor, whose 100-year flow is 15.4 m³/s, and fit all three:

| Law | Width of the 90 % range | The truth is inside | The range goes below zero | Typical error |
|---|--:|--:|--:|--:|
| plain GEV | 25.4 m³/s | 86 % | **81 %** | 5.5 m³/s |
| with a floor at zero | 8.0 m³/s | 92 % | 0 % | 2.2 m³/s |
| on the logarithm | 12.0 m³/s | 91 % | 0 % | 3.1 m³/s |

This time it's real. The range is a third as wide, it holds the truth as often as it should, and the error is less than half. When the records come from the logarithmic law, the floor still wins, with an error of 2.1 m³/s against 2.9 for the logarithm itself.

**What's the difference to the ten hottest days of [2.1](#xev-block-maxima)?** There we counted the same information twice. Here we added new information, and it was true.

:::{aside}
Part of the plain law's error comes from our prior. It pulls $\xi$ to zero, where there's no floor, and 28 years are too few to pull it back. With more years the plain law would find the floor by itself.
:::

### Are the winters alike?

You've seen it in the first figure: they aren't. The coldest night has warmed by 0.45 °C every ten years.

| Fitted to | Every second winter | Once in 100 years |
|---|--:|--:|
| 1952 to 1988 | −5.3 °C | −12.4 °C (−17.5 to −10.4) |
| 1989 to 2026 | −4.1 °C | −9.3 °C (−12.2 to −8.2) |
| both | −4.7 °C | −10.8 °C (−13.0 to −9.7) |

Stand in 1988 and compute the night that comes once in 10 years: −8.7 °C. In the 38 winters after that, you'd expect it about four times. It came once, in December 2001. For heat in Seville the old numbers were too low, and for cold in Zaragoza they're too careful. The trend itself is for [chapter 8](#xev-ch8).

### And the river?

Its mean low flow went *up*, from 29.9 m³/s in the first 14 years to 38.0 m³/s in the last 14. That doesn't mean that the droughts got weaker. There are reservoirs upstream, and canals that take water for the fields, so the lowest flow of a year is also what somebody decided. A flood is mostly weather. **A low flow is weather and management**, and a law fitted to the old rules says little about the new ones.

(xev-minima-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| the flip | you fit the minima as they are | nothing in the bulk! A limit on the wrong side | flip, and check that the long end of the range points to the extremes |
| [A1](#xev-minima-a1), independent years | the year is cut in the season of the minimum | two minima a few days apart | cut on the other side of the year |
| [A1](#xev-minima-a1), alike | the climate warms, or a dam is built | two halves with different levels | a trend ([chapter 8](#xev-ch8)), or only the years since the dam |
| full years | the cold month is missing | nothing! | count the days of the season that matters |
| [A2](#xev-minima-a2), a floor at zero | the river runs dry in some years | a pile of zeros | the chance of a dry year first, then a law for the others |

The last line isn't academic. In a dry country a small river can stop flowing every summer, and no GEV fits a pile of zeros.

(xev-minima-which)=
## Which one to use

| Your minimum | Use |
|---|---|
| can go as low as it likes (temperature, sea level) | the GEV of the flipped numbers |
| has a floor that you know (flow, sea-ice cover, oxygen) | the same, with the floor in the prior |
| has a floor, and your software has no place for a condition | the logarithm. It's nearly as good |
| is often exactly at the floor | two parts: how often, and how low otherwise |

If you remember one thing: **flipping the sign is the easy half. The other half is to say what you know about the bottom.**

This closes the chapter on blocks. Next in the plan are [thresholds](#xev-ch3), which keep every extreme day and not only one a year.

(xev-minima-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_t$ | lowest temperature of day $t$, or mean flow of the 7 days up to $t$ | $\mathbb{R}$ | °C, m³/s |
| $B_n$ | the days of year $n$ | set | — |
| $m_n$ | smallest value of year $n$ | $\mathbb{R}$ | °C, m³/s |
| $y_n$ | the same with its sign flipped, $-m_n$ | $\mathbb{R}$ | °C, m³/s |
| $F$ | probability that $y_n$ stays below a value | $[0, 1]$ | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV of $y_n$ | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | that of $x$, that of $x$, — |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $y_T$, $x_T$ | return level of the flipped numbers, and of the minima | $\mathbb{R}$ | °C, m³/s |
| $x_{\text{floor}}$ | the lowest value that the law allows | $\mathbb{R}$ | °C, m³/s |
| $h$ | half a step of the rounding | $\mathbb{R}_{>0}$ | m³/s |

The **typical error** is the root of the mean squared error over the 300 records.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-ebro-minima/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-ebro-minima). Sources: NOAA, AEMET, and CAMELS-ES (CC BY 4.0), whose flows we turned from mm per day into m³/s.
