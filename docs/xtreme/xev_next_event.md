---
title: "18.2 · The next event and the count to come"
subtitle: "Extremes and events · is the model right?"
short_title: "18.2 The next event"
description: "It's the first of September. How many Atlantic hurricanes are still to come this season, and when does the next one arrive? We make both forecasts for 35 seasons, with everything we don't know in them, and check whether they were worth making."
label: "xev-next-event"
date: "2026-12-30"
keywords: ["predictive distribution", "count data", "waiting time", "negative binomial", "Gamma-Poisson", "posterior predictive", "seasonal forecast", "Atlantic hurricanes", "calibration", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

A rate is not a forecast. A forecast says how many events come until some date, or when the next one does, and how sure you are. We make both for the hurricanes of the Atlantic, from any day of the season. Three things make the count uncertain: chance, seasons that differ from each other, and a rate that you only know from a few seasons. For the next season four fifths of it is chance. For the next ten it's still two thirds, but the rate that you don't know has grown from 2 to 14 %. **And one thing isn't in any of them: a rate that drifts. For the coming weeks it hardly hurts. But even with all three inside, 11 of our 26 forecasts of a whole decade missed.**

+++

(xev-next-event-problem)=
## The problem

"The rate is 6.6 hurricanes a season." Fine, but nobody can plan with a rate. The people on an oil platform ask: is there another one coming before we change the crew? The insurance asks: how many more this year? And both ask *how sure are you?*

The first answer that comes to mind is to multiply the rate with the time that's left. `hpp_predict_count` and `ipp_predict_count` in `pyrox-xtreme` do that. But this gives you the average, and the average is only the middle of a forecast. **The hard part is the width.**

### Running example: hurricanes of the Atlantic

The 397 storms of the North Atlantic that became a hurricane from 1966 to 2025, with the day it happened. They come from the same tracks as in [15.1](#xev-homogeneous-poisson), but now it doesn't matter whether they reached land. We start in 1966, since satellites have watched the whole basin from then on.

::::{figure}
:label: fig-xev-next-event-calendar

:::{anywidget} figures/next_event.mjs
:css: figures/start.css

{
  "figure": "calendar",
  "alt": "A dot for each hurricane: the date across, the season down, from 1966 to 2025. Most dots are between the middle of August and the end of October. Two storms in January and late December are off the plot. Bars on the right give the number for each season, from 2 to 15"
}
:::

One row is one season. Touch a hurricane to see its name.
::::

(xev-next-event-idea)=
## The idea

**ELI5: guests at a party.** You've had parties before, and about 20 people came. It's nine o'clock now and 8 are here. How many more will come? You need three things. How many come usually. How many are usually there by nine. And whether 8 is a lot for nine o'clock, because then it's perhaps a big party and more will follow. But if guests come and go for their own reasons, 8 tells you nothing about the rest.

:::{prf:algorithm} A forecast from a rate
:label: xev-next-event-alg

**Input:** the events of the past seasons, and the ones of this season so far.

1. From the past, find the shape of the season and how much is left of it ([Step 1](#xev-next-event-step-1)).
2. Find out how much the seasons differ ([Step 2](#xev-next-event-step-2)).
3. Update both with this season so far, and add up all possible rates ([Step 3](#xev-next-event-step-3)).
4. For the next event, ask how likely it is that nothing comes until some date ([Step 4](#xev-next-event-step-4)).

**Output:** a chance for each count, and for each wait.
:::

(xev-next-event-model)=
## The model

(xev-next-event-step-1)=
### Step 1: How much of the season is left?

The rate on day $t$ of the season is

$$
\lambda(t) = g\, L\, s(t)
$$ (xev-next-event-eq-rate)

$L$ is the number of hurricanes in an average season. $s$ is the shape of the season and adds up to one. And $g$ says how active this season is, with 1 for a usual one. Let $S$ be the share of the season that's over. We take it from the dates of the past hurricanes, each spread over a few days. By 1 August 11 % have come, by 1 September 36 %, and by 1 October 72 %.

:::{prf:assumption} The shape stays the same
:label: xev-next-event-a1
:enumerator: A1

An active season has more hurricanes at every date, but it doesn't start earlier or end later.
:::

(xev-next-event-step-2)=
### Step 2: Do the seasons differ?

If all seasons had the same rate, the counts would be Poisson, and their variance would be the same as their mean. Here the variance is 1.27 times the mean. So there's a bit more than chance. We let the activity of a season follow a gamma law with mean 1:

$$
\begin{aligned}
g &\sim \mathrm{Gamma}(k, k) \\
N \mid g &\sim \mathrm{Poisson}(g L)
\end{aligned}
$$ (xev-next-event-eq-gamma)

Its variance is $1/k$. A large $k$ means that all seasons are alike. From the 60 seasons we get a standard deviation of 17 % for $g$, and it could be anything from 4 to 32 %.

That's less than I'd have thought. People talk about quiet and busy seasons all the time, and 2005 had 15 hurricanes. But with 6.6 on average, chance alone already goes from 3 to 11.

:::{prf:assumption} Seasons don't know each other
:label: xev-next-event-a2
:enumerator: A2

The activity of each season is a new draw. There's no trend, and no memory from one year to the next.
:::

(xev-next-event-step-3)=
### Step 3: The count to come

Now it's some day in the season. $n$ hurricanes have come, in the share $S$ of the season that's over. The gamma law makes the update easy:

$$
g \mid n \sim \mathrm{Gamma}(k + n,\; k + L S)
$$ (xev-next-event-eq-update)

Then the count to come, $M$, is Poisson with mean $g L (1 - S)$. Add up over all $g$, and you get a negative binomial law. We don't know $L$ and $k$ either. So we do this for each pair of values on a grid and weight them by how well they explain the past and this season so far. **That's all that "including the uncertainty" means: many forecasts, added up.**

::::{figure}
:label: fig-xev-next-event-rest

:::{anywidget} figures/next_event.mjs
:css: figures/start.css

{
  "figure": "rest",
  "alt": "Bars for the chance of 0, 1, 2 and more hurricanes still to come. On 1 September after two hurricanes the most likely number is 4. Later in the season the bars move to the left. More hurricanes so far move them only a little to the right"
}
:::

Move the day, and then the number so far. Which one matters more?
::::

The date matters a lot. The count so far matters little: on 1 September the forecast after 6 hurricanes is only a bit higher than after 2.

:::{dropdown} Code: the count to come

```python
import numpy as np
import pandas as pd
from scipy import stats

# IBTrACS from NOAA, 58 MB: the first time that each storm reaches 64 knots
source = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv"
columns = ["SID", "SEASON", "ISO_TIME", "TRACK_TYPE", "USA_STATUS", "USA_WIND"]
fixes = pd.read_csv(source, skiprows=[1], usecols=columns, parse_dates=["ISO_TIME"], keep_default_na=False)
wind = pd.to_numeric(fixes.USA_WIND, errors="coerce")
fixes = fixes[(fixes.SEASON >= 1966) & (fixes.SEASON <= 2025) & (wind >= 64) & (fixes.USA_STATUS == "HU")]
first = fixes.sort_values("ISO_TIME").groupby("SID").first()
day = (first.ISO_TIME - pd.to_datetime(first.SEASON.astype(str))).dt.total_seconds().to_numpy() / 86400
counts = np.bincount(first.SEASON - 1966)
print(len(first), "hurricanes,", counts.mean().round(2), "a season")


def share(until):
    """The share of a season that's over."""
    return stats.norm.cdf((until - day) / 8).mean()


# L and k on a grid, with what 60 seasons say about them
L, k = (v.ravel() for v in np.meshgrid(np.geomspace(2, 20, 120), np.geomspace(1, 3000, 40)))
log = stats.nbinom.logpmf(counts[:, None], k, k / (k + L)).sum(0)
log += -0.5 * (k**-0.5 / 0.5) ** 2 - 0.5 * np.log(k)  # a half-normal prior on the spread of the seasons


def to_come(so_far, S):
    """P(0), P(1), ... for the rest of the season."""
    now = log + stats.nbinom.logpmf(so_far, k, k / (k + L * S))
    weight = np.exp(now - now.max())
    m = np.arange(31)[:, None]
    odds = (k + L * S) / (k + L)
    return stats.nbinom.pmf(m, k + so_far, odds) @ (weight / weight.sum())


for name, date in {"1 August": 212, "1 September": 243, "1 October": 273}.items():
    for so_far in (1, 5):
        law = to_come(so_far, share(date))
        low, middle, high = np.searchsorted(law.cumsum(), [0.05, 0.5, 0.95])
        print(f"{name}, {so_far} so far: {middle} more ({low} to {high})")
```
:::

(xev-next-event-step-4)=
### Step 4: The next one

The next hurricane comes later than day $t + w$ if none comes until then. That's the count to come again, with a zero:

$$
P(W > w) = P(\text{none in } [t, t + w])
$$ (xev-next-event-eq-wait)

::::{figure}
:label: fig-xev-next-event-next

:::{anywidget} figures/next_event.mjs
:css: figures/start.css

{
  "figure": "next",
  "alt": "The chance that the next hurricane has come, against the days from now. From 1 October it rises to 80 percent within two months, stays flat over winter and spring, and rises again in summer. The steps of the 60 real seasons follow it. The mean wait, at 62 days, lies in the flat part"
}
:::

Choose a date. The steps are what happened in the 60 seasons. The curve has seen them too, so this isn't a test. It's for a season with a usual number so far.
::::

| From | Half are here within | 90 % between | Mean | None left this year |
|---|--:|--:|--:|--:|
| 1 August | 19 days | 3 and 49 | 22 days | 0.5 % |
| 1 September | 9 days | 1 and 47 | 18 days | 2 % |
| **1 October** | **15 days** | **1 and 319** | **62 days** | **17 %** |
| 1 November | 234 days | 2 and 307 | 163 days | 59 % |

Look at 1 October. The mean wait is 62 days, and that's 2 December. That's about the worst day you could name, because hardly any hurricane comes in December. Either there's another one within weeks, or it's next summer. **When a wait has two humps, don't say its mean. Say both.** The [next page](#xev-waiting) is about this mean, and what it's good for.

(xev-next-event-test)=
## Does it hold?

### Thirty-five seasons, each from the ones before

For each season from 1991 to 2025 we only use the seasons before it. On four dates we forecast the rest of the season, in four ways:

| Forecaster | Inside the 90 % range, on 4 dates | Better than the first, nats |
|---|--:|--:|
| one known rate | 83 to 86 % | 0 |
| one rate, not known exactly | 83 to 86 % | 0.2 to 0.3 |
| seasons that differ | 83 to 89 % | 1.1 to 1.9 |
| **the last ten seasons only** | **89 to 94 %** | **2.5 to 3.3** |

The gain is for all 35 seasons together. So 3 nats is less than a tenth of a nat each. **You could be proud of the fancy forecast, but the simple one is almost as good.** The ranges of the first ones are a little too narrow. But with 35 seasons 86 % and 90 % are the same thing.

And does the season so far help? The correlation between the count so far and the count to come is −0.06 on 1 August, 0.09 on 1 September and 0.37 on 1 October. So it helps only late, when there isn't much left to forecast.

### The next two weeks

At the start of each month from June to November we ask: is there a hurricane in the next 7, 14 or 30 days? That's 210 forecasts for each.

::::{figure}
:label: fig-xev-next-event-soon

:::{anywidget} figures/next_event.mjs
:css: figures/start.css

{
  "figure": "soon",
  "alt": "What was said against what came, for groups of cases. With the shape of the season the dots go from 7 to 67 percent, two of them above the diagonal and two below. With a constant rate there is one dot at 21 percent, where 36 percent came"
}
:::

Dots on the diagonal are good, and dots that are far apart are useful.
::::

With the season, the forecasts for two weeks go from 7 % to 67 %. A constant rate always says 21 %. In nats the season is 24 better for a week, 37 for two weeks and 52 for a month. **For the near future the shape of the season is nearly everything.**

But over the three horizons 8 of the 11 dots lie above the diagonal. In the 37 cases where the forecast for two weeks was surest it said 67 %, and a hurricane came in 84 %. One reason is that the past seasons had fewer hurricanes than the ones we forecast. The rest can be chance, with 37 cases.

### Ten seasons ahead

So something moves. Before 1991 there were 5.6 hurricanes a season, and since then 7.3. For two weeks this is a nuisance. Now forecast ten whole seasons:

::::{figure}
:label: fig-xev-next-event-decades

:::{anywidget} figures/next_event.mjs
:css: figures/start.css

{
  "figure": "decades",
  "alt": "For each start year from 1991 to 2016, the range that was said for the hurricanes of the next ten seasons, and a dot for what came. With one rate the ranges go from about 44 to 70, and the dots from 1995 on lie above most of them. With the last ten seasons only, the ranges are much wider and hold most of the dots"
}
:::

26 forecasts that overlap, so don't count them as 26 tests.
::::

In 1996 one rate would have said 55, with 90 % between 44 and 68. It was 82. **Of the 26 forecasts 17 missed with a known rate, and 11 when the seasons may differ.** If you only look at the last ten seasons, 4 miss, but the range is nearly twice as wide.

Why does the same model do well for a season and badly for ten? The rate was too low by about 1.7 a season. In one season this hides behind chance, which is about ±3. In ten seasons it adds up to 17, and the spread is only about ±10. **An error in the rate adds up, and chance averages out.** You see the same in the variance, even if nothing drifts:

| Variance of the count | Next season | Next ten |
|---|--:|--:|
| chance | 6.6 | 66 |
| seasons that differ | 1.7 | 17 |
| the rate isn't known exactly | 0.1 | 14 |

The error in the rate is the same in all ten seasons. So its variance grows with the square of the time. It's like dead reckoning on a ship: a random wind shakes you to both sides, and a compass that's off by one degree takes you further away every hour. **The longer you look ahead, the more the rate matters.** And this table still believes [A2](#xev-next-event-a2), a rate that doesn't drift. So even 14 is too small.

Why the rate went up is another question. The Atlantic got warmer, the air got cleaner, and the slow swings of the ocean play a part. [Chapter 8](#xev-linear-trend) has models for rates that move.

(xev-next-event-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-next-event-a1), one shape | a warm sea makes the season longer | too many early or late events | a shape that depends on a covariate, as in [15.3](#xev-covariate-poisson) |
| [A2](#xev-next-event-a2), no drift | climate, or better instruments | long forecasts that miss on the same side | a rate that moves, or recent seasons only |
| events don't bring events | earthquakes | busy weeks that the forecast can't believe | the made futures of [16.3](#xev-branching) |
| chance counts one by one | you ask for the damage and not the count | the largest one decides | sizes, as in [chapter 19](#xev-ch19) |

(xev-next-event-which)=
## Which one to use

| You need | Use |
|---|---|
| the count of the next weeks | the rate times its shape, and a Poisson law |
| the count of a season | the same with seasons that differ. It costs nothing |
| the count of many years | the error of the rate, and doubt about whether it stays |
| the next event | the chance that none comes. Give quantiles, not the mean |

If you remember one thing: **for the near future know the season, and for the far future doubt the rate.**

(xev-next-event-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$ | today, as a day of the year | $\mathbb{R}$ | days |
| $\lambda(t)$ | the rate of hurricanes | $\mathbb{R}_{>0}$ | 1/day |
| $L$ | hurricanes in an average season | $\mathbb{R}_{>0}$ | — |
| $s(t)$, $S$ | the shape of the season, and the share of it that's over | $\mathbb{R}_{\geq 0}$, $[0, 1]$ | 1/day, — |
| $g$ | how active the season is | $\mathbb{R}_{>0}$ | — |
| $k$ | how much the seasons are alike; the variance of $g$ is $1/k$ | $\mathbb{R}_{>0}$ | — |
| $n$, $M$ | hurricanes so far, and to come | $\mathbb{N}_0$ | — |
| $W$ | the wait for the next one | $\mathbb{R}_{>0}$ | days |

The prior of $L$ is flat in its logarithm. $1/\sqrt{k}$, the standard deviation of $g$, has a half-normal prior of width 0.5.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-checked-events/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-checked-events). The data is NOAA's IBTrACS [@knapp2010]. In [chapter 11](#xev-ch11) the rate gets to know the temperature of the air.
