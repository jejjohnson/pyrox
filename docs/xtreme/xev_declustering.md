---
title: "3.2 · Declustering: from days to events"
subtitle: "Extremes and events · getting the extremes out"
short_title: "3.2 Declustering"
description: "On 4 and 5 September 1989 it rained in València, a lot, twice. Is that two storms or one? 319 days of heavy rain are 270 storms, but 312 hot nights are only 174 heatwaves, and one of them lasted 24 nights. Two ways to count events, by runs and by separation, how to choose their one number, and what happens to your error bars when you count days instead."
label: "xev-declustering"
date: "2026-12-30"
keywords: ["extreme values", "declustering", "runs declustering", "peaks over threshold", "independent events", "heatwave", "tropical nights", "storm", "return level", "GPD", "València", "rainfall", "pyrox-xtreme"]
abbreviations:
  GPD: generalised Pareto distribution
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

Extreme days come in groups. A storm rains for two days, and a heatwave stays for weeks. If each day counts as an event of its own, you count the same storm twice, and you believe that you know more than you do. We take 88 years of València and turn the days above a line into events in two ways. By **runs**, an event is over after $r$ quiet days. By **separation**, two peaks have to be $d$ days apart. For the rain it hardly matters: 319 days are 270 storms, and the storm of 100 years stays where it was. For hot nights it matters a lot: 312 nights are 174 events. On simulated summers with a memory of weeks, a 90 % range from single nights holds the truth in 61 % of the cases, and one from events in 90 %.

+++

(xev-declustering-problem)=
## The problem

In [3.1](#xev-thresholds) we drew a line over València's rain, at 26.5 mm, and kept the 319 days above it. Then we treated each of them as a storm. Look at one week of 1989:

| 4 Sept | 5 Sept | 6 Sept | 7 Sept |
|--:|--:|--:|--:|
| **134.4 mm** | **60.5 mm** | 5.0 mm | **37.4 mm** |

Three days above the line. Three storms? A meteorologist would say one, and it rained out over four days. It's the same with a buoy: one storm gives you 30 hours above 4 m, and nobody would say that there were 30 storms.

**So how many events are there, and does it change the answer?**

### Running example: rain and hot nights in València

The rain is that of [3.1](#xev-thresholds). It forgets fast. So we add something that remembers: the lowest temperature of each night at the same station, from 1938 to 2025. Its 99th percentile is 24.3 °C, and 312 nights are above. In a night like that nobody sleeps.

::::{figure}
:label: fig-xev-declustering-record

:::{anywidget} figures/declustering.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1938 to 2025, every day with rain in grey. The 319 days above 26.5 millimetres are blue. With one dot per event, 270 are left. With the hot nights, 312 are above 24.3 degrees, 256 of them since 2000, and 174 events are left"
}
:::

Every day in grey, and what we keep of it. Switch from every day to one per event, then to the hot nights.
::::

With the rain you hardly see the difference. With the nights nearly half of the dots go away. You also see that 256 of the 312 hot nights came since 2000. That's the climate, and we'll meet it again in [chapter 8](#xev-ch8). Here we only count.

:::{aside}
**Where the data is from.** Both records are NOAA's [@menne2012]. The rain lacks 330 days and the nights 76. In this tutorial a missing day counts as a quiet one. [Step 2](#xev-declustering-step-2) says why we have to say so.
:::

(xev-declustering-idea)=
## The idea

**ELI5: how many parties?** Your neighbour is loud. You write down every hour with music. At the end of the month you have 20 hours in your notebook. Were that 20 parties? No. When the music stops for five minutes between two songs, it's still the same party. When it's quiet for a whole day and then starts again, it's a new one. So you need a rule: *how long does it have to be quiet before the party is over?*

That rule is all there is to declustering. **One number says how long the quiet has to be, and then you count parties and not hours.**

:::{prf:algorithm} From days to events
:label: xev-declustering-alg

**Input:** a daily record and a line $u$.

1. Say what a missing day is.
2. Decide what's one event: with a number $r$ of quiet days ([Step 1](#xev-declustering-step-1)) or a distance $d$ between peaks ([Step 2](#xev-declustering-step-2)).
3. Choose that number from what you know about the weather, and look if the record agrees ([Step 3](#xev-declustering-step-3)).
4. Keep one value of each event: its peak, or its total ([Step 4](#xev-declustering-step-4)).
5. Fit the law of the excess to the events, with the number of *events* a year.

**Output:** a list of events, and how many come in a year.
:::

(xev-declustering-model)=
## From days to events

Let $x_t$ be the value of day $t$, and $t_1 < t_2 < \dots < t_n$ the days above the line $u$.

(xev-declustering-step-1)=
### Step 1: By runs

An event is over when $r$ days in a row stay below the line. So two neighbours in the list belong to the same event if fewer than $r$ quiet days lie between them:

$$
t_{i+1} - t_i - 1 < r
$$ (xev-declustering-eq-runs)

With $r = 1$ one quiet day is enough to end it. With $r = 2$, 6 September 1989 doesn't end the storm, and the days 4, 5 and 7 are one event. **We use $r = 2$ for the rain and $r = 1$ for the nights.** Why, comes in [Step 3](#xev-declustering-step-3).

::::{figure}
:label: fig-xev-declustering-scene

:::{anywidget} figures/declustering.mjs
:css: figures/start.css

{
  "figure": "scene",
  "alt": "Bars for 24 days around September 1989, with the line at 26.5 millimetres. The days 4, 5 and 7 September are above. By runs with one quiet day they are two events, with two quiet days one. For the hot nights of 2023, 24 nights in a row are one event by runs, and seven peaks by separation with three days between them"
}
:::

A few weeks, day by day. The bracket is an event and the triangle its peak. Move the slider, change the year, and switch between the two rules.
::::

Go to the hot nights of 2023. From 11 July to 3 August every night was above 24.3 °C. That's 24 nights in our list and **one** event.

:::{dropdown} Code: the two records, and runs

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.extraction import decluster_runs, decluster_separation, quantile_threshold
from pyrox_xtreme.primitives import gpd_return_level

jax.config.update("jax_enable_x64", True)

# every day in València, from NOAA's GHCN-Daily
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)


def daily(element):
    seen = table[(table.ELEMENT == element) & table.Q_FLAG.isna()]
    days = pd.Series(seen.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(seen.DATE))
    days = days.reindex(pd.date_range("1938-01-01", "2025-12-31"))
    return xr.DataArray(days.to_numpy(), coords={"time": days.index.to_numpy()}, dims="time")


rain, nights = daily("PRCP"), daily("TMIN")
u, hot = quantile_threshold(rain, 0.99), quantile_threshold(nights, 0.99)
gauge = rain                                          # as NOAA has it, with its gaps
rain, nights = rain.fillna(0.0), nights.fillna(0.0)  # a missing day is a quiet day

for name, days, line in (("rain", rain, u), ("nights", nights, hot)):
    many = [decluster_runs(days, line, min_separation=r).count().item() for r in (1, 2, 3, 10)]
    print(f"{name}: {(days > line).sum().item()} days above {line:.1f}, events with r = 1, 2, 3, 10: {many}")
```
:::

(xev-declustering-step-2)=
### Step 2: By separation

The other way doesn't look at the quiet days at all. It looks for peaks, days that are higher than the day before and the day after. Then it takes the highest one, removes every peak that's less than $d$ days away, takes the highest one that's left, and so on. In the end all peaks $p_1 < p_2 < \dots$ that we kept have

$$
p_{j+1} - p_j \ge d
$$ (xev-declustering-eq-separation)

Oceanographers do this with storm surges and waves, often with two or three days. The two rules sound the same, and for short storms they are. For long events they're not:

::::{figure}
:label: fig-xev-declustering-counts

:::{anywidget} figures/declustering.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "The number of events against the days between them, from 1 to 30. For the rain both rules fall slowly together, from about 284 to 200. For the hot nights runs fall from 174 to 40 and separation from 197 to 55. Neither curve has a flat part"
}
:::

How many events each rule finds. Point at a number of days.
::::

| Days between two events | Rain, runs | Rain, separation | Nights, runs | Nights, separation |
|---|--:|--:|--:|--:|
| *every day alone* | *319* | *319* | *312* | *312* |
| 1 | 283 | 284 | 174 | 197 |
| 2 | 270 | 284 | 144 | 197 |
| 3 | 264 | 271 | 124 | 173 |
| 10 | 237 | 245 | 69 | 98 |
| 30 | 195 | 203 | 40 | 55 |

**Separation cuts a long event into pieces.** The 24 nights of 2023 are one event by runs, whatever $r$ is. By separation with $d = 3$ they're seven, because inside a long heatwave some nights are a bit hotter than their neighbours. That's fine for waves, where each low has its own peak. For a heatwave it's wrong.

**Runs glue events together.** With $r = 20$ the rain has a "storm" from 16 November 1989 to 7 January 1990. It's eight different days of rain, each one near enough to the next.

And neither curve has a flat part. There's no number that the figure gives you for free.

:::{warning} Three traps in the code
**A missing day can delete a storm.** A peak has to be higher than its two neighbours, and nothing is higher than `NaN`. On 11 October 2007 it rained 178.2 mm, the second-wettest day of the record. The gauge has no value for 12 October. If you look for peaks with `x[t] > x[t + 1]`, you lose this storm without a word, and four smaller ones. `decluster_separation` did that too, up to version 0.0.6 of pyrox-xtreme. Now a missing neighbour doesn't count, and all five stay.

**The day isn't the day of the peak.** `decluster_runs` puts the value on the *last* day of the event. The 134.4 mm of 4 September 1989 stand on 7 September. For 19 of the 270 storms it isn't the day of the peak.

**`min_separation` means two things.** In `decluster_runs` it counts the quiet days in between. In `decluster_separation` it's the distance from peak to peak. That's why 1 and 2 give the same there: two peaks can't be neighbours.
:::

:::{dropdown} Code: separation, and the storms beside a gap

```python
for name, days, line in (("rain", rain, u), ("nights", nights, hot)):
    many = [decluster_separation(days, line, d).size for d in (1, 2, 3, 10)]
    print(f"{name}: peaks with d = 1, 2, 3, 10: {many}")

gap = gauge.isnull()
beside = gap.shift(time=1, fill_value=False) | gap.shift(time=-1, fill_value=False)
kept = decluster_separation(gauge, u, 1)
gone = kept[beside.sel(time=kept.time)]
print("storms that a plain comparison with the neighbours loses:", [f"{t:%d %b %Y}: {v:.1f} mm" for t, v in gone.to_series().items()])
```
:::

(xev-declustering-step-3)=
### Step 3: How long is quiet enough?

First, what do you know about the weather? The heavy rain of València comes with cold lows that stay for a day or three. So $r$ has to be a few days, and not 20.

Then you can ask the record. If two heavy days had nothing to do with each other, how often would they be neighbours? More often than you'd think, because half of them come in autumn. So we make a record without weather but with its seasons: the 1st of January is taken from one year and the 2nd from another, and so on, always inside a block of 11 years, so that slow changes stay too. We do that 400 times and count the gaps.

::::{figure}
:label: fig-xev-declustering-gaps

:::{anywidget} figures/declustering.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "Bars for how often the next day above the line comes after 1 to 20 days. For the rain, one day later happens 36 times and chance would do it 7 times, two days later 13 against 7, and after that the bars are at the height of chance. For the hot nights one day later happens 138 times against 58"
}
:::

How many days it takes until the next day above the line. The dashed line is what chance and the season would do alone.
::::

- **Rain.** The next day is above the line 36 times, and chance would do it 7 times. Two days later it's 13 against 7. From three days on you can't tell the record from chance. So the storm is over after two days, and $r = 2$ joins just those.
- **Nights.** Only the next night stands out, 138 against 58. After that there are *fewer* than by chance, because so many nights have already found their neighbour. So $r = 1$. Look at the 58 too: since 2000 a hot summer has so many of these nights that they'd often touch each other by luck.

It's a check and not a proof. But if your $r$ is far from where the bars meet the line, you should have a good reason.

(xev-declustering-step-4)=
### Step 4: What to keep of an event

Usually we keep the **peak**, $y_j = \max x_t$ over the days of event $j$. It's what breaks things: the highest wave, the hottest night. But a river that floods or a soil that slides cares about the **total**, and then the list of the largest storms changes:

| | By the wettest day | By the days above the line together |
|---|---|---|
| 1 | November 1956, 262.6 mm | **October 1971, 311.7 mm** |
| 2 | October 2007, 178.2 mm | November 1956, 262.6 mm |
| 3 | May 2022, 172.4 mm | October 1969, 253.5 mm |
| 4 | October 1938, 169.0 mm | September 1989, 232.3 mm |

Our storm of September 1989 isn't in the first list at all, and it's fourth in the second one. It's the same record and the same rule, and only `reduction="sum"` is different.

:::{dropdown} Code: peaks and totals

```python
for how in ("max", "sum"):
    storms = decluster_runs(rain, u, reduction=how, min_separation=2).to_series().dropna()
    print(how, [f"{t:%b %Y}: {v:.1f} mm" for t, v in storms.nlargest(4).items()])
```
:::

(xev-declustering-step-5)=
### Step 5: The storm of 100 years, from events

Now we can say what we need, and it's weaker than in [3.1](#xev-thresholds-step-4), where the *days* had to be independent.

:::{prf:assumption} The peaks are alike
:label: xev-declustering-a1
:enumerator: A1

The excess $y_j - u$ of every event has the same generalised Pareto distribution (GPD), with scale $\sigma$ and shape $\xi$ [@davison1990; @coles2001]. Its chance to pass $e$ is $S(e) = [1 + \xi e / \sigma]^{-1/\xi}$.
:::

:::{prf:assumption} The events are independent
:label: xev-declustering-a2
:enumerator: A2

One event says nothing about the next one. The days inside an event may depend on each other as much as they like.
:::

With $\lambda$ events a year, the number of events a year that pass $z$ is $\lambda S(z - u)$. The level that comes once in $T$ years is where this is $1/T$:

$$
z_T = u + \frac{\sigma}{\xi} \left[ (\lambda T)^{\xi} - 1 \right]
$$ (xev-declustering-eq-level)

$\lambda$ counts **events**. If you take the peaks but leave the number of days in the formula, you get the worst of both.

With the priors of [3.1](#xev-thresholds-step-4):

| What counts | Events | Once in 100 years | 90 % range |
|---|--:|--:|--:|
| every day | 319 | 279 mm | 214 to 399 mm |
| runs, $r = 1$ | 283 | 295 mm | 221 to 432 mm |
| **runs, $r = 2$** | **270** | **294 mm** | **220 to 433 mm** |
| separation, $d = 2$ | 284 | 294 mm | 221 to 432 mm |
| runs, $r = 10$ | 237 | 274 mm | 210 to 398 mm |
| runs, $r = 30$ | 195 | 261 mm | 203 to 374 mm |
| *totals, $r = 2$* | *270* | *499 mm* | *346 to 804 mm* |

**For the rain it hardly matters.** All peaks give 261 to 295 mm, and every range holds all of them. Rain in València forgets so fast that nearly every day was already its own storm. The total is another question, with another answer.

:::{aside}
**279 or 280 mm?** 3.1 has 280 mm for every day. It left out the days without a reading, and here they count as quiet.
:::

:::{dropdown} Code: the level from any list of events

```python
def events(excess, years):
    rate = numpyro.sample("rate", dist.Gamma(0.5, 1e-6))  # events a year
    scale = numpyro.sample("scale", dist.HalfNormal(50.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("many", dist.Poisson(rate * years), obs=excess.size)
    numpyro.sample("excess", GeneralizedParetoDistribution(scale, shape), obs=excess)


ways = {
    "every day": rain.where(rain > u),
    "runs, r = 2": decluster_runs(rain, u, min_separation=2),
    "separation, d = 2": decluster_separation(rain, u, 2),
}
for name, kept in ways.items():
    excess = jnp.asarray(kept.dropna("time").values - u)
    start = {"rate": 3.0, "scale": excess.mean(), "shape": 0.1}
    kernel = NUTS(events, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), excess, 88)
    d = run.get_samples()
    levels = u + gpd_return_level(100 * d["rate"], d["scale"], d["shape"])
    low, middle, high = np.quantile(levels, [0.05, 0.5, 0.95])
    print(f"{name}: {excess.size} events, once in 100 years {middle:.0f} mm ({low:.0f} to {high:.0f})")
```

The page's numbers come from a grid, so yours can differ by a few mm.
:::

(xev-declustering-test)=
## Does it hold?

So why bother? Because not everything forgets as fast as rain. We can't test it on the hot nights of València, since their climate moves. So we make summers whose law we know. Each night has the law of a night in València between June and September since 2000, without the season, and it remembers the night before with a correlation of 0 (it forgets), 0.7 (a memory of days) or 0.9 (a memory of weeks). For each we draw 408 records of 88 summers, and ask for the night that a summer passes once in 100.

::::{figure}
:label: fig-xev-declustering-truth

:::{anywidget} figures/declustering.mjs
:css: figures/start.css

{
  "figure": "truth",
  "alt": "In how many records the 90 per cent range holds the truth, for seven ways to count. When nights forget, every night is at 89 per cent and runs with 30 days at 76. With a memory of weeks, every night is at 61 per cent and runs with one or three days at 90 and 89"
}
:::

How often the 90 % range holds the truth. It should be 90 %. Go through the three memories.
::::

| Memory | Every night | Runs, $r = 1$ | Runs, $r = 30$ | Separation, $d = 3$ |
|---|--:|--:|--:|--:|
| 0, nights that forget | 89 % | 88 % | **76 %** | 88 % |
| 0.7, days | 84 % | 90 % | 83 % | 90 % |
| 0.9, weeks | **61 %** | 90 % | 85 % | 82 % |

- **Counting nights makes you too sure.** With a memory of weeks, the range from single nights is half as wide as it should be, and in four records of ten the truth is outside. You have 323 nights, but only about 130 events.
- **The best guess hardly gets better.** Its typical error goes from 0.17 to 0.16, where the unit is the spread of the nights. Declustering doesn't find new information. It tells you how little you have.
- **Too much is wrong too.** If the nights forget and you still ask for 30 quiet days, you throw away half of the events, and the range holds the truth in 76 % of the records. The events you keep are then the maxima of long blocks, and their excess doesn't follow the simple law any more.
- **Separation sits in between** when the memory is long. It cuts the long events, and the pieces still depend on each other.

And the hot nights of València? Their 312 nights are 174 events, so they remember more than 0.7 (211 events of 322 nights) and less than 0.9 (129 of 323). Use events there.

(xev-declustering-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| a missing day is quiet | the gauge breaks *in* the storm | a storm cut in two, or gone | look at the gaps next to large days |
| [A1](#xev-declustering-a1), alike | the season changes the size of a storm | one month passes its level too often | [7.4](#xev-harmonics) |
| [A2](#xev-declustering-a2), independent | $r$ is too small | more short gaps than by chance | a larger $r$ |
| [A2](#xev-declustering-a2), independent | hot summers come in groups | many events in some years, none in others | let the rate move, [chapter 8](#xev-ch8) and [chapter 15](#xev-ch15) |
| one line fits the whole record | the climate moves, like our nights | all events at the end of the record | a line that moves, [3.4](#xev-quantile-regression) |

The fourth line is easy to miss. Declustering removes the memory of days. A warm sea that makes the *whole summer* hot is still there.

(xev-declustering-which)=
## Which one to use

| Your record | Rule |
|---|---|
| events that last, with no clear inner peak (heat, drought, a marine heatwave) | runs |
| events with one clear peak (surge, waves, floods) | separation, or runs |
| days that forget at once | runs with a small $r$, it does no harm |
| you only need the yearly maximum | nothing: [2.1](#xev-block-maxima) has one value a year already |

If you remember one thing: **count parties and not hours.** The number of events is what you know, and the number of days only looks like more.

Next is [the extremal index](#xev-extremal-index): one number that says how much a record clumps.

(xev-declustering-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_t$ | rain or lowest temperature of day $t$ | $\mathbb{R}$ | mm or °C |
| $u$ | the line | $\mathbb{R}$ | mm or °C |
| $t_1, \dots, t_n$ | the days above the line, in order | $\mathbb{N}$ | days |
| $r$ | quiet days that end an event, by runs | $\mathbb{N}$ | days |
| $p_j$, $d$ | day of a peak, and the least distance between two of them | $\mathbb{N}$ | days |
| $y_j$ | peak of event $j$ | $\mathbb{R}$ | mm or °C |
| $\sigma$, $\xi$ | scale and shape of the GPD | $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, — |
| $S$ | chance that an excess passes a value | $[0, 1]$ | — |
| $\lambda$ | events a year | $\mathbb{R}_{>0}$ | 1/year |
| $T$, $z_T$ | return period, and the amount that comes once in $T$ years | $\mathbb{R}_{>0}$ | years, mm |

The **memory** is the correlation of one night with the next, after the nights are turned into a normal law. The **typical error** is the root of the mean squared error over the 408 records.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-storms/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-storms). Source of the days: NOAA.
