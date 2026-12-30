---
title: "14.1 · Tail dependence: χ and χ̄"
subtitle: "Extremes and events · extremes that happen together"
short_title: "14.1 Tail dependence"
description: "If one station has one of its hottest days, does its neighbour too? And if it's the hottest day in ten years? We measure how extremes come together at 67 stations in Spain, with two numbers, χ and χ̄. As days get rarer, heavy rain loses its neighbours faster than heat does, and Málaga is hot when its neighbours aren't."
label: "xev-tail-dependence"
date: "2026-12-30"
keywords: ["extreme values", "tail dependence", "asymptotic dependence", "asymptotic independence", "extremal dependence", "joint exceedances", "copula", "ranks", "heatwave", "extreme rainfall", "Spain", "Iberia", "Málaga", "terral", "GHCN-Daily", "pyrox-xtreme"]
abbreviations:
  GHCN: Global Historical Climatology Network
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

Two places can agree on ordinary days and still part ways on the extreme ones. So the usual correlation can't tell you whether two extremes come together, and we need another number. We take every summer and autumn day since 1950 at 67 stations in Spain and ask one question at higher and higher levels: if this station passes its level, does the other one pass its own? For two stations up to 30 km apart, the answer on a 1-in-10 day is 74 % for heat and 79 % for rain. On a 1-in-100 day it's still 65 % for heat, but only 54 % for rain. At 30 to 75 km it's 49 % against 32 %. No pair of curves tells us for sure where they end, and that's part of the lesson. And two stations can be close and still not share their hot days: Málaga's hottest days are not those of Jerez.

+++

(xev-tail-dependence-problem)=
## The problem

Until now every station had its own law. In [chapter 12](#xev-pooling) the stations learned from each other, and we ended with a confession: one storm hits many stations at once, and the model counted it many times.

For some questions that doesn't matter. The 100-year rain of Valencia is what it is, whatever happens in Castellón. But these questions need more:

- Will two reservoirs of the same river fill up on the same day?
- How many towns need the fire brigade of the next province, on a day when the next province needs it too?
- If I average over 20 grid cells, is my extreme 20 extremes, or one?

You may want to answer with a correlation. But a correlation is made by all days, and most days are ordinary. Think of two altimeter tracks. On most days they agree because both see the same smooth sea. What happens when an eddy passes is another matter, and the correlation hardly notices it.

**If one station has an extreme day, how likely is it that the other one has one too? And does that change when the day gets rarer?**

### Running example: Hot days and wet days at 67 stations

The records are from NOAA's GHCN-Daily [@menne2012], which holds AEMET's stations. We take those in mainland Spain and the Balearic Islands with at least 45 years' worth of days of both heat and rain between 1950 and 2025. That's 67 stations. We look at the days on which each kind of extreme is at home:

- **heat**: the maximum temperature of each day in June, July and August, without the course of the season and without the trend (the reason comes [below](#xev-tail-dependence-trap))
- **rain**: the rain of each day in September, October and November, as it is

(xev-tail-dependence-idea)=
## The idea

**ELI5: two friends at school.** Two friends often have good marks in the same week, because they learn together. Now look only at the weeks in which one of them has the best mark of the whole year. Does the other one shine too? If they really learn everything together, yes. But maybe the very best mark comes from a book that only one of them read. Then they're friends on normal days, and alone on their best one.

That's all we do. We don't compare degrees with degrees or millimetres with millimetres, because 38 °C is nothing in Seville and a record in Santander. We compare ranks: *is this one of your own best 10 % of the days?*

:::{prf:algorithm} Do two extremes come together?
:label: xev-tail-dependence-alg

**Input:** daily values at some stations, with gaps.

1. Turn each station's days into ranks ([Step 1](#xev-tail-dependence-step-1)).
2. Count the days on which both pass a level, and let the level rise ([Step 2](#xev-tail-dependence-step-2)).
3. Put the count into χ and χ̄ ([Step 3](#xev-tail-dependence-step-3)).
4. Look at the pairs on a map ([Step 4](#xev-tail-dependence-step-4)).

**Output:** two curves for each pair of stations, that say whether they let go of each other.
:::

(xev-tail-dependence-model)=
## The pieces

(xev-tail-dependence-step-1)=
### Step 1: Every station gets the same scale

If a station has $n$ days, and day $t$ is the $r$-th smallest of them, we write

$$
u_t = \frac{r}{n + 1}
$$ (xev-tail-dependence-eq-rank)

So $u = 0.9$ means "hotter than 90 % of my days", at any station. What's left after this step is only *how the stations go together*. The law of each station by itself is gone. That's called a **copula**, and [14.2](#xev-gaussian-copula) builds one.

:::{prf:assumption} The days are alike
:label: xev-tail-dependence-a1
:enumerator: A1

The way two stations go together is the same on all the days that we compare. There's no season and no trend in it.
:::

(xev-tail-dependence-step-2)=
### Step 2: Count the corner

Uses [Step 1](#xev-tail-dependence-step-1).

Each dot is a day. Days in the orange corner are extreme at both stations:

::::{figure}
:label: fig-xev-tail-dependence-cloud

:::{anywidget} figures/tail_dependence.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "The summer days of Madrid and Toledo by their ranks. The dots lie along the diagonal, and the corner where both are among their hottest 10 percent is full. For Málaga and Jerez the dots fill the square, and that corner is nearly empty"
}
:::

Move the level up and watch the corner. Then try Málaga and Jerez, and then the wet days.
::::

Madrid and Toledo are 67 km apart. When one of them has one of its 10 % hottest summer days, so does the other in 76 % of the cases. By chance it would be 10 %.

And then there's Málaga and Jerez. They're 140 km apart, both in the south of Andalusia, and the corner is almost empty: 4 %. That's *less* than chance. We'll come back to it in [Step 4](#xev-tail-dependence-step-4).

(xev-tail-dependence-step-3)=
### Step 3: χ, and why one number isn't enough

Uses [Step 2](#xev-tail-dependence-step-2).

What we've counted is a conditional probability. The number that people quote is where it goes when the level goes all the way up:

$$
\begin{aligned}
\chi &= \lim_{q \to 1} \chi(q) \\
\chi(q) &= 2 - \frac{\log P(U \le q,\ V \le q)}{\log q}
\end{aligned}
$$ (xev-tail-dependence-eq-chi)

The formula looks odd, but for a level near 1 it's close to $P(V > q \mid U > q)$, the share that we counted. (Coles and his colleagues chose this form because it stays constant if the data come from a max-stable law [@coles1999]. Those come in [14.3](#xev-max-stable).) There are two cases:

- $\chi > 0$: **asymptotic dependence**. However rare the day, the chance that the other one joins doesn't shrink to nothing.
- $\chi = 0$: **asymptotic independence**. The rarer the day, the lonelier the station.

The second case needs a second number, since "zero in the end" can mean "zero already now" or "zero in a million years". Two stations with a perfectly normal link and a correlation of 0.9 have $\chi = 0$, but you'd never call them independent. So we also look at how fast the corner empties:

$$
\bar\chi(q) = \frac{2 \log P(U > q)}{\log P(U > q,\ V > q)} - 1
$$ (xev-tail-dependence-eq-bar)

It's 1 if the two are always extreme together, 0 if they're independent, and below 0 if they avoid each other. For a normal link it goes to the correlation $\rho$. So you read them as a pair [@coles1999; @ledford1996]:

| | $\bar\chi \to 1$ | $\bar\chi < 1$ |
|---|---|---|
| **what it means** | they stay together | they let go, sooner or later |
| **number to report** | $\chi$: how often they're together | $\bar\chi$: how slowly they let go |

Here are the curves of all pairs up to 600 km apart, sorted by distance:

::::{figure}
:label: fig-xev-tail-dependence-curves

:::{anywidget} figures/tail_dependence.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "The chance that the other station passes its level too, against the level, for six classes of distance. On hot days the closest pairs go from 74 percent at the 1-in-10 level to 65 percent at 1 in 100. On wet days they go from 79 to 54, and pairs 30 to 75 kilometres apart from 63 to 32"
}
:::

The figure starts with the share, as in the table below. The bands are 90 % ranges, from drawing whole years again. Switch between heat and rain, and then look at $\bar\chi$.
::::

| Distance | Heat, 1 day in 10 | 1 day in 100 | Rain, 1 day in 10 | 1 day in 100 |
|---|--:|--:|--:|--:|
| up to 30 km | 74 % | 65 % | 79 % | 54 % |
| 30 to 75 km | 63 % | 49 % | 63 % | 32 % |
| 75 to 150 km | 54 % | 38 % | 53 % | 20 % |
| 150 to 250 km | 47 % | 30 % | 42 % | 12 % |
| 250 to 400 km | 36 % | 17 % | 31 % | 5 % |
| 400 to 600 km | 27 % | 10 % | 25 % | 3 % |

At the 1-in-10 level, heat and rain look the same: 63 % at 30 to 75 km for both. If you'd stopped there, you'd have said that they're shared alike. Ten times rarer, and heat is at 49 % and rain at 32 %. A warm air mass covers half of the country. A front in autumn wets a large part of it too, on the same day. But the storm that brings the wettest day in years is probably much smaller.

$\bar\chi$ says it in one number. Between 1 day in 10 and 1 day in 100, it goes *up* for hot days, from 0.77 to 0.83 for the closest pairs, and *down* for wet days, from 0.81 to 0.76. At 150 to 250 km the gap is wider: 0.51 to 0.58 for heat, and 0.46 to 0.36 for rain.

**Do they go to zero?** I can't tell you, and be careful with anyone who can. All curves of the share still fall at the last level that we can count. The curves of $\chi$ don't touch zero. But they've no flat part either, though the closest rain pairs come near it, and $\bar\chi$ stays below 1. That fits with letting go. But the limit lies where there are no data, so the honest statement is about the levels that we've seen.

:::{dropdown} Code: χ and χ̄ of four stations

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.primitives import tail_dependence

jax.config.update("jax_enable_x64", True)

STATIONS = {"Madrid": "SP000003195", "Toledo": "SPE00120566", "Málaga": "SP000006155", "Jerez": "SPE00119945"}
SOURCE = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"
days = pd.date_range("1950-01-01", "2025-12-31")


def daily(code, element):
    """One column of a station's file from NOAA's GHCN-Daily, °C or mm; a day without a value is NaN."""
    table = pd.read_csv(SOURCE.format(code), dtype=str)
    seen = table[(table.ELEMENT == element) & table.Q_FLAG.isna()]
    return pd.Series(seen.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(seen.DATE)).reindex(days)


heat = pd.DataFrame({name: daily(code, "TMAX") for name, code in STATIONS.items()})
heat = heat[heat.index.month.isin([6, 7, 8])]

# take out the course of the summer and the trend: a parabola in each
a, b = (heat.index.dayofyear - 196) / 46, (heat.index.year - 1988) / 38
basis = np.stack([np.ones(len(a)), a, a**2, b, b**2], 1)
for name in heat:
    seen = heat[name].notna().to_numpy()
    fit = np.linalg.lstsq(basis[seen], heat.loc[seen, name], rcond=None)[0]
    heat[name] -= basis @ fit

levels = [0.8, 0.9, 0.95, 0.98]
chi, chi_bar = tail_dependence(jnp.asarray(heat.to_numpy()), jnp.array(levels))  # (level, station, station)
names = list(STATIONS)
for one, two in (("Madrid", "Toledo"), ("Málaga", "Jerez"), ("Toledo", "Jerez")):
    i, j = names.index(one), names.index(two)
    print(f"{one} and {two}")
    for k, q in enumerate(levels):
        print(f"  1 day in {1 / (1 - q):.0f}: chi {chi[k, i, j]:.2f}, chi-bar {chi_bar[k, i, j]:.2f}")
```

`tail_dependence` takes all stations at once, drops the days on which one of a pair is missing, and ranks each pair on the days that are left.
:::

(xev-tail-dependence-step-4)=
### Step 4: The map as one station sees it

Uses [Step 3](#xev-tail-dependence-step-3).

Averages by distance hide the odd ones. Pick a station and see who goes along with it:

::::{figure}
:label: fig-xev-tail-dependence-from

:::{anywidget} figures/tail_dependence.mjs
:css: figures/start.css

{
  "figure": "from",
  "alt": "A map of 67 stations, coloured by how often they have one of their 5 percent hottest days when Málaga has one. All stations in the west and in the middle are pale, also those next to Málaga. Only a few on the southeastern coast, near Murcia, have some colour"
}
:::

The colour says how often another station has one of its 5 % hottest days when the picked one does. It starts with Málaga. Then tap Madrid, and switch to rain.
::::

When Málaga has one of its hottest days, its neighbours don't. Of the stations of the map, San Javier near Murcia goes along best, 350 km away, with 32 %. Jerez, at 140 km, has 2 %.

The reason is the wind. On most summer days the sea cools Málaga. Its hottest days come when the wind turns and blows from the land, down from the mountains. People there call it the *terral* [@escudero2024]. Such a day can be an ordinary one in Jerez, and when Jerez bakes, Málaga often has its breeze. If you've ever seen a coastal SST front that's upwelling on one side of a cape and warm on the other, you know the pattern: what counts is where the wind comes from, and not how many kilometres there are.

With rain Málaga is a normal neighbour: 50 % with Jerez. So "how alike are two stations?" has no answer until you say *for what*.

(xev-tail-dependence-check)=
## Does it hold?

(xev-tail-dependence-trap)=
### A summer in common isn't a heatwave in common

What happens if we skip the cleaning, and take the temperatures as they are?

::::{figure}
:label: fig-xev-tail-dependence-trap

:::{anywidget} figures/tail_dependence.mjs
:css: figures/start.css

{
  "figure": "trap",
  "alt": "The chance that the other station is hot too, for stations 400 to 600 kilometres apart. With all days of the year it is 49 percent at the 1-in-10 level, with summer days 30 percent, and with season and trend removed 27 percent"
}
:::

The same stations, with three ways to say what a hot day is.
::::

If you rank all days of the year, two stations 400 to 600 km apart have their 10 % hottest days together in 49 % of the cases. That sounds like a strong link over half of Spain. But it's July at both stations. That's not weather, it's astronomy. With summer days only it's 30 %, and without the course of the summer and the warming it's 27 %.

It's A1 at work. Anything that all stations share and that moves slowly, a season or a trend, looks like tail dependence. You know the same trap from the ocean: two buoys have a wonderful correlation until you remove the seasonal cycle.

### How sure are we?

Hot days come in rows. A heatwave of a week isn't seven witnesses, and neighbours aren't independent either. So we don't count days for the error bars. We draw whole years again, the same ones for all stations, 400 times. At 30 to 75 km and 1 day in 100, that gives 90 % ranges of 44 to 54 % for heat and 30 to 34 % for rain. The two ranges are far apart, so the difference between heat and rain is real.

Summers with one large heatwave weigh a lot, so the heat has the wider band. For the closest pairs, it's already 11 points wide at 1 day in 100.

(xev-tail-dependence-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-tail-dependence-a1), days are alike | a season or a trend in the data | everything depends on everything | one season, and take out the trend |
| A1 again | two kinds of extreme days, like the sea breeze and the *terral* | a curve that bends for no reason | split the days by the wind |
| the same day counts | a storm that travels | $\chi$ falls with distance along the track | compare within a window of a day or two |
| enough joint days | a high level, a short record | $\bar\chi = -1$, curves that jump | stop at the level where you still have about 20 days |
| the limit can be read off | always, a bit | a curve that still falls | report $\chi(q)$ *with* its $q$ |

(xev-tail-dependence-which)=
## Which one to use

| You want to know | Take |
|---|---|
| whether two sensors agree on ordinary days | a correlation |
| how often two places are extreme together, at a level that you have data for | $\chi(q)$, or just the share that we counted |
| what happens at a level beyond the data | both curves, and then a model: [14.2](#xev-gaussian-copula) and [14.3](#xev-max-stable) |
| two *kinds* of extremes at one place | the same measures, in [14.4](#xev-hot-and-dry) |

If you remember one thing: **a link has a level. Always say at which one you've measured it.**

But a count is not a model. It can't tell you the chance that ten stations are extreme on the same day, and it ends where the data end. For that we need a law for all stations together. The first one that everybody reaches for is a multivariate normal, and in [14.2](#xev-gaussian-copula) we'll see how far it gets.

(xev-tail-dependence-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $u_t$; $U$, $V$ | rank of day $t$ on the uniform scale; the same for two stations as random variables | $(0, 1)$ | |
| $n$, $r$ | number of days of a station, and the place of a day among them | $\mathbb{N}$ | |
| $q$ | level, the share of days below it | $(0, 1)$ | |
| $\chi(q)$, $\chi$ | how often the other station passes the level too, and the limit of it | $(-\infty, 1]$, $[0, 1]$ | |
| $\bar\chi(q)$ | how slowly the joint days get rare | $[-1, 1]$ | |
| $\rho$ | correlation of a normal link | $(-1, 1)$ | |
:::

The data, the fits and the drawing code are in GeoBench, in [`reports/xev-iberia-together/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-together). Source of the records: NOAA, GHCN-Daily.
