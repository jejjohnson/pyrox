---
title: "3.3 · The extremal index: how much extremes clump"
subtitle: "Extremes and events · getting the extremes out"
short_title: "3.3 The extremal index"
description: "312 hot nights in 88 years is three and a half a year, so nearly every year should have one. But 48 of the 88 years had none. The extremal index θ is one number for that. We estimate it by runs and from the gaps alone, take it apart into weather, season and climate, and test it on records where we know the answer."
label: "xev-extremal-index"
date: "2026-12-30"
keywords: ["extreme values", "extremal index", "clusters of extremes", "runs estimator", "intervals estimator", "declustering", "return period", "stationarity", "seasonality", "heatwave", "València", "rainfall", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

If extreme days came one by one, 312 hot nights in 88 years would leave two or three years without any. In València 48 years had none, because hot nights come in clumps, and one summer takes them all. The extremal index $\theta$ says how much: 1 is no clumps, and $1/\theta$ is the mean number of days in a clump. We estimate it by runs, with a number that you have to choose, and from the gaps, with nothing to choose. For the rain it's about 0.85, and with that number the years without heavy rain come out right. For the nights it's 0.56 or 0.07, depending on whom you ask. The reason is that $\theta$ counts every clump, also those that the summer and the climate make. When we give each month and each decade its own line, 0.07 becomes 0.70.

+++

(xev-extremal-index-problem)=
## The problem

We have two records of València from [3.2](#xev-declustering), the rain and the lowest temperature of each night, for 88 years. Above the 99th percentile there are about as many days in both:

| | Days above the line | A year | Years without any, if days forget | Years without any |
|---|--:|--:|--:|--:|
| rain, 26.5 mm | 319 | 3.6 | 2.3 | **4** |
| nights, 24.3 °C | 312 | 3.5 | 2.5 | **48** |

The fourth column is simple. If every day forgets the day before, the number of days in a year follows a Poisson law, and a year has none with probability $e^{-3.5} = 3\,\%$. That's two or three years in 88.

For the rain that's nearly right. For the nights it's hopeless. More than half of the years had no hot night at all, and 2023 had one that lasted from 11 July to 3 August. **The same number of days, and a completely different risk.** We need a second number beside the percentile, and that's the extremal index.

(xev-extremal-index-idea)=
## The idea

**ELI5: the buses.** The timetable says that a bus comes every ten minutes. You wait for half an hour, and then three come at once. The timetable is right! There *are* six buses an hour. But if you want to know how long you'll stand in the rain, the number of buses doesn't help you. You need to know how many come together.

The extremal index is that: **one divided by the number of buses in a group.** With $\theta = 1$ they come alone. With $\theta = 1/3$ they come in threes, and there are three times fewer groups than the timetable makes you think.

::::{figure}
:label: fig-xev-extremal-index-chain

:::{anywidget} figures/extremal_index.mjs
:css: figures/start.css

{
  "figure": "chain",
  "alt": "Two years of simulated days with a line that 1 per cent of the days pass. With an extremal index of 0.3, 9 days are above the line in 3 clumps, and after each high day the values fall slowly. With an index of 1 also 9 days are above, each one alone"
}
:::

Simulated days that all have the same law, whatever $\theta$ is. Move the slider and look at the blue days.
::::

In this figure each day keeps the share $1 - \theta$ of the day before, or takes a new value if that's larger. It's a good picture of a soil that dries or a sea that cools after a warm spell. The *sizes* of the days are the same for every $\theta$. A histogram can't tell these records apart.

:::{prf:algorithm} How much does a record clump?
:label: xev-extremal-index-alg

**Input:** a daily record and a line $u$.

1. Mark the days above the line.
2. Estimate $\theta$ by runs ([Step 1](#xev-extremal-index-step-1)) and from the gaps ([Step 2](#xev-extremal-index-step-2)).
3. If the two don't agree, look for the season and the climate ([Step 3](#xev-extremal-index-step-3)).
4. Raise the line, and see if $\theta$ stays ([Step 4](#xev-extremal-index-step-4)).
5. Use $\theta$ to go from days to events ([Step 5](#xev-extremal-index-step-5)).

**Output:** one number between 0 and 1, and what it's made of.
:::

(xev-extremal-index-model)=
## What θ is

Let $F(u)$ be the share of days that stay below $u$, and $M_n$ the largest of $n$ days. If the days are independent, all of them stay below with probability $F(u)^n$. If they clump, and $u$ is high [@coles2001]:

$$
\Pr(M_n \le u) \approx F(u)^{n \theta}
$$ (xev-extremal-index-eq-max)

So $n$ days that clump are worth only $n\theta$ days that don't. This needs two things.

:::{prf:assumption} Every day has the same law
:label: xev-extremal-index-a1
:enumerator: A1

$F$ is the same in January and in July, in 1940 and in 2020.
:::

:::{prf:assumption} Far days are independent
:label: xev-extremal-index-a2
:enumerator: A2

Two high days that are far enough from each other have nothing to do with each other. Only near ones can.
:::

Keep [A1](#xev-extremal-index-a1) in mind. It's false for nearly everything that you measure outdoors, and it comes back in [Step 3](#xev-extremal-index-step-3).

(xev-extremal-index-step-1)=
### Step 1: By runs

In [3.2](#xev-declustering-step-1) we counted events: an event is over after $r$ quiet days. The mean number of days in an event is $1/\theta$, so

$$
\hat\theta_{\text{runs}} = \frac{\text{number of events}}{\text{number of days above}}
$$ (xev-extremal-index-eq-runs)

For the rain with $r = 2$ that's $270/319 = 0.85$, and for the nights with $r = 1$ it's $174/312 = 0.56$. It's one division. But the number $r$ is in there, and you've chosen it.

:::{dropdown} Code: the two records, and θ by runs

```python
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import estimate_extremal_index, quantile_threshold, temporal_threshold

table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)


def daily(element):
    seen = table[(table.ELEMENT == element) & table.Q_FLAG.isna()]
    days = pd.Series(seen.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(seen.DATE))
    days = days.reindex(pd.date_range("1938-01-01", "2025-12-31"))
    return xr.DataArray(days.to_numpy(), coords={"time": days.index.to_numpy()}, dims="time")


records = {"rain": daily("PRCP"), "nights": daily("TMIN")}
for name, days in records.items():
    u = quantile_threshold(days, 0.99)
    by_runs = {r: round(estimate_extremal_index(days, u, min_separation=r), 2) for r in (1, 2, 3, 10)}
    print(f"{name}: {(days > u).sum().item()} days above {u:.1f}, θ by runs {by_runs}")
```
:::

(xev-extremal-index-step-2)=
### Step 2: From the gaps, with nothing to choose

There's another way that doesn't need $r$. Write down the gaps $g_1, \dots, g_m$, the days from one day above the line to the next. If the days clump, the gaps are of two kinds: many tiny ones inside a clump, and a few very long ones between two clumps. So their spread is large compared with their mean, and how large depends only on $\theta$. This gives the **intervals estimator** [@ferro2003]:

$$
\hat\theta_{\text{gaps}} = \frac{2 \left[ \sum_i (g_i - 1) \right]^2}{m \sum_i (g_i - 1)(g_i - 2)}
$$ (xev-extremal-index-eq-gaps)

and never more than 1. (If no gap is longer than two days, leave out the $-1$ and $-2$.)

| | $r = 1$ | $r = 2$ | $r = 3$ | $r = 10$ | From the gaps |
|---|--:|--:|--:|--:|--:|
| rain | 0.89 | 0.85 | 0.83 | 0.74 | **0.87** |
| nights | 0.56 | 0.46 | 0.40 | 0.22 | **0.07** |

For the rain everybody agrees, more or less. For the nights the gaps say 0.07, which would be 14 nights in a clump! The longest one of the record has 24, and most have one or two. Something's wrong, and it isn't the formula.

:::{dropdown} Code: θ from the gaps

`estimate_extremal_index` knows this method by name (`method="intervals"`), but it isn't written yet. It's a few lines:

```python
def from_the_gaps(above):
    g = np.diff(np.flatnonzero(above)).astype(float)
    if g.max() > 2:
        return min(1.0, 2 * (g - 1).sum() ** 2 / (g.size * ((g - 1) * (g - 2)).sum()))
    return min(1.0, 2 * g.sum() ** 2 / (g.size * (g**2).sum()))


for name, days in records.items():
    print(f"{name}: θ from the gaps {from_the_gaps(days > quantile_threshold(days, 0.99)):.2f}")
```
:::

(xev-extremal-index-step-3)=
### Step 3: Whose clumps are they?

The gaps between two hot nights are of *three* kinds. One day, inside a heatwave. Ten months, from one summer to the next. And many years, up to 20, from one hot summer of the cool past to the next. The formula sees all three and has only one word for them. So does {eq}`xev-extremal-index-eq-max`, because it believes [A1](#xev-extremal-index-a1).

We can take them apart. Give each month its own 99th percentile, as in [3.1](#xev-thresholds-step-2), and the season is gone. Give each month of every 11 years its own, and the slow change of the climate is gone too. What's left is weather. As a check, we also shuffle the years as in [3.2](#xev-declustering-step-3). That keeps the season and the climate and throws the weather away.

::::{figure}
:label: fig-xev-extremal-index-layers

:::{anywidget} figures/extremal_index.mjs
:css: figures/start.css

{
  "figure": "layers",
  "alt": "The extremal index by five estimates, for the record in blue and for the record without its weather in black. For the hot nights with one line, the gaps give 0.07 for both. With a line for each month they give 0.35 and 0.50. With a line for each month of 11 years they give 0.70 and 0.99, and all five blue dots are between 0.70 and 0.84"
}
:::

Blue is the record and black the same record without its weather. Go from one line to a line for each month of 11 years. What stays between blue and black is weather.
::::

| θ from the gaps | Nights | Nights without weather | Rain | Rain without weather |
|---|--:|--:|--:|--:|
| one line for all days | 0.07 | **0.07** | 0.87 | 0.91 |
| a line for each month | 0.35 | 0.50 | 0.99 | 0.98 |
| each month of 11 years | **0.70** | 0.99 | 0.91 | 1.00 |

**The 0.07 has no weather in it.** The shuffled record has the same number, and there no night knows the one before. It's all season and climate. When both are gone, the nights are at 0.70 from the gaps (90 % range 0.61 to 0.81) and at 0.84 by runs, and the shuffled record is at 1, where it should be. So the weather alone keeps a warm night for one or two days. That's believable next to a warm sea.

Is 0.07 wrong, then? No. **It answers another question.** If you want to know how often a *year* has no hot night, you need all clumps, whoever made them. If you want to know how long a *heatwave* lasts, take the season and the climate away first.

:::{dropdown} Code: a line for each month, and for each month of 11 years

```python
for name, days in records.items():
    eleven = (days.time.dt.year - 1938) // 11
    monthly = temporal_threshold(days, 0.99, "time.month")
    both = xr.concat(
        [temporal_threshold(part, 0.99, "time.month") for _, part in days.groupby(eleven.rename("eleven"))], "time"
    )
    for what, line in (("each month", monthly), ("each month of 11 years", both)):
        above = days > line
        print(f"{name}, {what}: runs {estimate_extremal_index(days, line):.2f}, gaps {from_the_gaps(above):.2f}")
```
:::

(xev-extremal-index-step-4)=
### Step 4: Does it stay when the line goes up?

$\theta$ in {eq}`xev-extremal-index-eq-max` belongs to very high lines. We estimate it at 26.5 mm and use it at 150. So raise the line and look.

::::{figure}
:label: fig-xev-extremal-index-heights

:::{anywidget} figures/extremal_index.mjs
:css: figures/start.css

{
  "figure": "heights",
  "alt": "The extremal index against the percentile of the line, from 95 to 99.8. For the rain all estimates rise, from between 0.47 and 0.76 to about 0.9. For the hot nights runs with one quiet day rise from 0.35 to 0.65 and the gaps stay near 0.1 until the 99.25th percentile and then jump to 0.3"
}
:::

θ for one line at different heights. Point at a percentile.
::::

For the rain it rises, from 0.76 at the 95th percentile to 0.92 at the 99.8th ($r = 1$). That's common in nature: a moderate storm has neighbours, and a monster comes alone. For records like this, $\theta$ at your line is too *small* for the storm of 100 years. If you use it anyway, you believe in a bit more clumping than there is.

At the right end there are only 64 days left, so don't read the wiggles.

(xev-extremal-index-step-5)=
### Step 5: What it's good for

**The years.** With {eq}`xev-extremal-index-eq-max` we can go from the law of the days to the law of the yearly maximum. Try to find the $\theta$ that puts the blue curve on the black steps:

::::{figure}
:label: fig-xev-extremal-index-year

:::{anywidget} figures/extremal_index.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "The share of years that stay below a value. For the rain the record is a black staircase, the curve for days that forget is a little to the right of it, and the curve for an index of 0.85 lies on it for small amounts. For the hot nights the curve for days that forget is about one degree too far to the right, and 0.17 brings it onto the record"
}
:::

How many years stay below a value. Move θ until the blue curve fits, for the rain and then for the nights.
::::

For the rain, $\theta = 0.85$ gives 4 years without a day above the line, and there were 4. For the nights you need about 0.17. That's between the runs and the gaps: 0.56 gives 12 empty years and not 48. The curve can't be perfect, since the climate isn't one law.

**The return period.** Say an amount is passed on one *day* in 100 years, on average, as in [3.1](#xev-thresholds-step-4). An *event* with that amount is rarer, because some of those days share an event:

$$
T_{\text{event}} = \frac{T_{\text{day}}}{\theta}
$$ (xev-extremal-index-eq-period)

For the rain, 100 years become 118. With $\theta = 0.56$, a hot night that comes once in 100 years as a night comes in an event every 179 years. If somebody gives you a return period, ask if it counts days or events.

**How much you know.** 319 days with $\theta = 0.85$ are 270 events, and it's the events that make your error bars. In [3.2](#xev-declustering-test) you saw what happens if you forget this.

:::{dropdown} Code: years without a day above the line

```python
for name, theta in (("rain", 0.85), ("nights", 0.56), ("nights", 0.17)):
    days = records[name]
    u = quantile_threshold(days, 0.99)
    none = (days.groupby("time.year").max() <= u).sum().item()
    a_year = (days > u).sum().item() / 88
    print(f"{name}: {none} years without any; {88 * np.exp(-a_year):.1f} if days forget, {88 * np.exp(-theta * a_year):.1f} with θ = {theta}")
```
:::

(xev-extremal-index-test)=
## Does it hold?

The simulated days of the [first figure](#fig-xev-extremal-index-chain) have a $\theta$ that we know exactly. So we draw 400 records of 88 years, with $\theta$ 1, 0.6 and 0.3, and estimate it again. Then we give the same records a season, with a summer that is much stronger than the winter, and do it a second time.

::::{figure}
:label: fig-xev-extremal-index-known

:::{anywidget} figures/extremal_index.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "Estimates of the extremal index for records where it is 1, 0.6 or 0.3. Without a season all are near the truth, except runs with ten days, which gives 0.90 for 1. With a season the gaps give 0.68 for 1 and 0.51 for 0.6. With a line for each month they are back at 0.98 and 0.62"
}
:::

The dot is the mean estimate, the bar holds nine records of ten, and the dashed lines are the truth.
::::

| True $\theta$ | Runs, $r = 1$ | Runs, $r = 10$ | Gaps | Gaps, with a season | Gaps, a line for each month |
|--:|--:|--:|--:|--:|--:|
| 1 | 0.99 | 0.90 | 0.98 | **0.68** | 0.98 |
| 0.6 | 0.60 | 0.56 | 0.61 | **0.51** | 0.62 |
| 0.3 | 0.30 | 0.29 | 0.31 | 0.30 | 0.34 |

- **Without a season both ways work.** The gaps need no $r$, and they pay for it: where there are clumps, their typical error is 1.6 to 1.8 times that of the runs with $r = 1$.
- **A season looks like clumps**, and most of all when there aren't any: 1 becomes 0.68. The runs with $r = 1$ hardly notice (0.97), because they only look at neighbours.
- **A line for each month repairs it**, except that 0.3 comes out as 0.34. A clump that goes from one month into the next, or into a winter month with a much lower line, is counted a bit differently.
- **Too large an $r$ makes clumps** where there are none. With ten quiet days, 1 becomes 0.90.

This record is kind to the runs with $r = 1$: after a high day the values fall one by one, and a clump never has a hole. In real weather it does. That's why we asked the record in [3.2](#xev-declustering-step-3) before we chose.

(xev-extremal-index-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-extremal-index-a1), one law | there's a season or a trend | the gaps say much less than the runs | a line for each month, or a line that moves ([3.4](#xev-quantile-regression)) |
| [A2](#xev-extremal-index-a2), far days forget | El Niño, a warm sea for a whole year | the shuffled record isn't at 1 either | longer blocks, or a rate that depends on the state ([chapter 8](#xev-ch8)) |
| the line is high enough | $\theta$ still rises with it | the curve in [Step 4](#xev-extremal-index-step-4) isn't flat | give $\theta$ at the highest line that has enough days |
| $r$ is right, for the runs | clumps have holes, or $r$ is too large | $\theta$ falls with every $r$ | compare with the gaps |
| no gap in the record | days are missing in the middle of a clump | $\theta$ a bit too large | count the missing days next to high ones |

(xev-extremal-index-which)=
## Which one to use

| You want to know | Use |
|---|---|
| how long an event lasts | runs, with a line for each month |
| how often a year has none | one line and all clumps, then check with the yearly maxima |
| if your $r$ makes sense | the gaps, after the season is gone |
| the storm of 100 years | not $\theta$: decluster and fit the peaks ([3.2](#xev-declustering-step-5)) |

If you remember one thing: **$\theta$ doesn't know who made the clump.** Before you say "extremes cluster here", take away the season and the climate, and look at what's left.

Next are [thresholds from a regression](#xev-quantile-regression): a line that moves smoothly with the date and the climate, and not in steps of a month and 11 years.

(xev-extremal-index-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\theta$ | extremal index: 1 is no clumps, $1/\theta$ is the mean size of a clump | $(0, 1]$ | — |
| $u$ | the line | $\mathbb{R}$ | mm or °C |
| $F(u)$ | share of the days that stay below $u$ | $[0, 1]$ | — |
| $M_n$ | largest of $n$ days | $\mathbb{R}$ | mm or °C |
| $r$ | quiet days that end an event, by runs | $\mathbb{N}$ | days |
| $g_i$, $m$ | days from one day above the line to the next, and how many such gaps | $\mathbb{N}$ | days, — |
| $T_{\text{day}}$, $T_{\text{event}}$ | return period, counting days or events | $\mathbb{R}_{>0}$ | years |

The **range** of $\theta$ comes from 1,000 records made of whole years of the real one, drawn again. The **typical error** is the root of the mean squared error over the 400 records.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-clumps/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-clumps). Source of the days: NOAA.
