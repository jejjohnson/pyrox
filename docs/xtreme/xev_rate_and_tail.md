---
title: "5.3 · Return levels from a rate and a tail"
subtitle: "Extremes and events · the limit laws"
short_title: "5.3 A rate and a tail"
description: "The storm of 100 years at València is 294 mm, and it's made of two parts: 3.1 storms a year above the line, and a law for how far they go. We take them apart. Twice as many storms means that everything comes twice as often. If you knew the rate exactly, the range at 100 years wouldn't get narrower. If you knew the tail, it would shrink to a tenth. And one half of the record says how many storms the other half has."
label: "xev-rate-and-tail"
date: "2026-12-30"
keywords: ["extreme values", "return level", "return period", "exceedance rate", "GPD", "peaks over threshold", "partial duration series", "annual maxima", "Poisson", "uncertainty", "València", "rainfall", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GPD: generalised Pareto distribution
---

+++ {"part": "abstract"}

A generalised Pareto (GPD) alone can't give you the storm of 100 years. It says how far a storm goes *once it has passed the line*, and nothing about how often that happens. So you need a rate as well. At València it's 3.1 storms a year above 26.5 mm, and with the tail of [5.1](#xev-gpd) that makes 294 mm for 100 years. Then we take the two parts apart. The rate moves the curve sideways, the tail bends it. After 88 years the rate is known to 10 %, and it adds next to nothing to the range of a rare level. Nearly all of it comes from the tail. We also clear up what "once in ten years" means when you count storms and not years, and let one half of the record predict the other.

+++

(xev-rate-and-tail-problem)=
## The problem

In [5.1](#xev-gpd) we found the law of the excess: once a storm in València has passed 26.5 mm, it goes further by a GPD with a scale of 19 mm and a shape of 0.28. Somebody who plans a storm drain can't use that. They ask: *which storm do we get once in 100 years?*

A GPD doesn't know what a year is. It would be the same law if storms came every week or every ten years. **The tail says how large, the rate says how often, and a return level needs both.** We've done the sum twice in passing, in [3.1](#xev-thresholds-step-4) and [5.2](#xev-picking-threshold). Now we look at what's inside.

And there's a reason to look. If you want a better number, what should you go and find? More storms, or larger ones?

### Running example: València, one more time

The 270 storms above 26.5 mm from [5.1](#xev-gpd), 1938 to 2025, with the same line and the same priors. All ranges are 90 % ranges.

(xev-rate-and-tail-idea)=
## The idea

**ELI5: a big fish.** You go fishing and want to know how long it takes until you catch one of more than 10 kg. Two things matter. How many fish do you catch in a day? And how many of them are that large? If one fish in 100 is over 10 kg and you catch five a day, you need about 20 days. Catch ten a day and you need 10. The fish didn't change, you only see more of them.

Storms are the same. One storm in 300 is larger than the one we're after, and we get about three a year. So we wait 100 years.

:::{prf:algorithm} A return level from storms
:label: xev-rate-and-tail-alg

**Input:** the peaks of the storms above a line $u$, the length of the record in years, and a period $T$.

1. The rate $\lambda$: storms per year ([Step 1](#xev-rate-and-tail-step-1)).
2. The tail: a GPD for the excess, as in [5.1](#xev-gpd).
3. In $T$ years there are $\lambda T$ storms. Find the size that one in $\lambda T$ of them passes ([Step 2](#xev-rate-and-tail-step-2)).
4. Do it for every draw of the posterior, and take the quantiles ([Step 4](#xev-rate-and-tail-step-4)).

**Output:** the level that's passed once in $T$ years on average, with a range.
:::

(xev-rate-and-tail-model)=
## The two parts

(xev-rate-and-tail-step-1)=
### Step 1: The rate

:::{prf:assumption} Storms come at random, at one rate
:label: xev-rate-and-tail-a1
:enumerator: A1

The number of storms above $u$ in a year is Poisson with the mean $\lambda$, and it was the same $\lambda$ in every year.
:::

:::{prf:assumption} Size and rate have nothing to do with each other
:label: xev-rate-and-tail-a2
:enumerator: A2

A year with many storms doesn't have larger ones. So the two parts can be fitted on their own.
:::

The best guess for the rate is what you'd do anyway, count and divide: 270 storms in 88 years, $\hat\lambda = 3.07$. With the [Poisson](#xev-homogeneous-poisson) and a vague prior, the posterior after $K$ storms in $n$ years is a Gamma:

$$
\lambda \mid K \sim \mathrm{Gamma}\!\left( K + \tfrac{1}{2},\; n \right)
$$ (xev-rate-and-tail-eq-gamma)

Its width is about $1/\sqrt{K}$ of its middle. So 270 storms give 3.07, from 2.77 to 3.39, or 10 % either way.

Is it Poisson? For a Poisson the variance of the yearly count is its mean. Here the ratio is 1.02. You'd expect 4.1 years without a single storm, and there are 4. That's as Poisson as it gets.

:::{aside}
330 days are missing from the record, 1 % of all. Leave them out of $n$ and the rate is 3.10. If your gauge has gaps every autumn, do more: divide by the time it was *running in the season that matters*.
:::

(xev-rate-and-tail-step-2)=
### Step 2: Put them together

The number of storms a year that pass a level $z$ is the rate times the chance that a storm goes that far:

$$
\Lambda(z) = \lambda \left[ 1 + \xi \, \frac{z - u}{\sigma} \right]^{-1/\xi}
$$ (xev-rate-and-tail-eq-rate)

Set it to $1/T$ and solve for $z$. That's the level that's passed once in $T$ years on average:

$$
z_T = u + \frac{\sigma}{\xi} \left[ (\lambda T)^{\xi} - 1 \right]
$$ (xev-rate-and-tail-eq-level)

Three pieces: the line, a scale, and how often you get to try. $\lambda T$ is the number of storms in $T$ years. For 100 years that's 307, so we look for the storm that one in 307 passes.

::::{figure}
:label: fig-xev-rate-and-tail-knobs

:::{anywidget} figures/rate_and_tail.mjs
:css: figures/start.css

{
  "figure": "knobs",
  "alt": "The size of a storm against how often it comes, on an axis in steps of ten from a third of a year to 1,000 years. Blue dots are the 270 storms at the place of their rank, and a violet curve that three sliders move, one for the rate, one for the scale and one for the shape, starts at the line of 26.5 millimetres and reaches 297 at 100 years. With twice the storms it goes to 367, with a shape that's 0.1 larger to 417"
}
:::

Move the rate, then the shape, and watch what the curve does. The buttons do one step each.
::::

Watch the difference:

- **The rate moves the curve sideways.** Look at {eq}`xev-rate-and-tail-eq-level` again: $\lambda$ and $T$ only come as a product. Twice the storms means that every size comes twice as often. The 100-year storm of today is then the 50-year storm. The curve keeps its form.
- **The shape bends it.** Near the line you see nothing. At 100 years, 0.1 more in $\xi$ adds more than doubling the rate does.

That's worth a thought if you work with warming. If the ocean only sends more storms and they stay the same size, you can read the new level off the old curve, by moving along it. If they also get a heavier tail, you can't.

:::{warning}
`gpd_return_level` in pyrox-xtreme counts in *storms*, not in years. It gives you the excess that one storm in so many passes. So hand it $\lambda T$, and add the line. With 100 in place of 307 you'd get 205 mm, without an error.
:::

(xev-rate-and-tail-step-3)=
### Step 3: Once in ten years, or one year in ten?

In [chapter 4](#xev-ch4) we had one number per year, and the 100-year level was the one that a year passes with a chance of 1 %. Here we count storms, and a year can have two of them. That's a different question. With the Poisson of [A1](#xev-rate-and-tail-a1), the chance of at least one storm above $z_T$ in a year is

$$
p_T = 1 - \mathrm{e}^{-1/T}
$$ (xev-rate-and-tail-eq-year)

::::{figure}
:label: fig-xev-rate-and-tail-years-with

:::{anywidget} figures/rate_and_tail.mjs
:css: figures/start.css

{
  "figure": "years_with",
  "alt": "A grid of 88 squares, one for each year from 1938 to 2025, with the number of storms above a level that a slider sets. Above 60 millimetres there are 66 storms, but they fall in only 46 of the 88 years, 52 per cent, and the formula says 53"
}
:::

Every square is a year, with the number of storms above your level. Start at 27 mm and go up.
::::

Above 60 mm there were 66 storms, one every 1.3 years. But 42 of the 88 years had none, and three years had three. The formula says 53 % of the years, and it's 52 %.

| Once in so many years, on average ($T$) | Chance in one year | So it's in one year out of |
|--:|--:|--:|
| 0.5 | 86 % | 1.2 |
| 1 | 63 % | 1.6 |
| 2 | 39 % | 2.5 |
| 10 | 9.5 % | 10.5 |
| 100 | 0.995 % | 100.5 |

For anything rarer than ten years you can forget the difference, it's half a year [@langbein1949]. For what comes every year or two you can't. And only storms can answer the question "what comes twice a year?", since a list of yearly maxima has no idea.

(xev-rate-and-tail-step-4)=
### Step 4: Who makes the range so wide?

Now with everything we don't know. We draw a $\lambda$ from {eq}`xev-rate-and-tail-eq-gamma`, and a $\sigma$ with its $\xi$ from the posterior of [5.1](#xev-gpd-step-3), and put each draw through {eq}`xev-rate-and-tail-eq-level`. Then we do it twice more. Once we pretend to know the tail and leave only the rate open, and once the other way round.

::::{figure}
:label: fig-xev-rate-and-tail-bands

:::{anywidget} figures/rate_and_tail.mjs
:css: figures/start.css

{
  "figure": "bands",
  "alt": "The level against how often it comes, with its 90 per cent range, which opens from a few millimetres at one year to between 370 and 1,140 at 1,000 years. With the tail known, the range shrinks to a thin line around the curve. With the rate known, it stays nearly as wide as before"
}
:::

Switch between the three, and point at a period.
::::

| Years | Level, mm | Range | Only the rate is open | Only the tail is open |
|--:|--:|--:|--:|--:|
| 1 | 52 | 48 to 56 | 49 to 54 | 49 to 55 |
| 10 | 136 | 118 to 162 | 131 to 141 | 119 to 162 |
| 100 | **294** | 221 to 434 | 286 to 305 | 221 to 432 |
| 1,000 | 593 | 367 to 1,137 | 583 to 619 | 369 to 1,132 |

At one year the two share the blame. At 100 years, the rate alone gives a range of 19 mm and the tail one of 212 mm. **For rare storms the rate hardly matters. You know it well enough, and it's the tail that you don't know.**

You can see why in the formula. An error of 10 % in $\lambda$ is the same as one of 10 % in $T$, and nobody cares if it's the storm of 100 years or of 110. But an error in $\xi$ sits in the exponent.

So where do you go for a better number? Not for more small storms, since they only pin down the rate. You need to know more about the shape: from [other gauges nearby](#xev-ch10), from old records of a few large floods, or from a prior that you can defend ([6.2](#xev-ch6)).

:::{dropdown} Code: the level, and its two parts

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import decluster_runs, quantile_threshold
from pyrox_xtreme.primitives import gpd_log_prob, gpd_return_level, gpd_survival

jax.config.update("jax_enable_x64", True)

# every day in València, from NOAA's GHCN-Daily
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(table.DATE))
rain = rain.reindex(pd.date_range("1938-01-01", "2025-12-31"))
rain = xr.DataArray(rain.to_numpy(), coords={"time": rain.index.to_numpy()}, dims="time")
u, years = quantile_threshold(rain, 0.99), 88
peaks = decluster_runs(rain.fillna(0.0), u, min_separation=2).dropna("time").values
excess = jnp.asarray(peaks - u)

# the tail: a posterior on a grid, and draws from it
scale, shape = (a.ravel() for a in jnp.meshgrid(jnp.linspace(8, 45, 112), jnp.linspace(-0.3, 0.9, 121)))
prior = -0.5 * (scale / 50) ** 2 - 0.5 * (shape / 0.2) ** 2
loglik = jax.vmap(lambda s, x: gpd_log_prob(excess, s, x).sum())(scale, shape)
rng = np.random.default_rng(0)
pick = rng.choice(scale.size, 20_000, p=np.asarray(jax.nn.softmax(prior + loglik)))
scale, shape = scale[pick], shape[pick]

# the rate: a Gamma law
rate = rng.gamma(len(peaks) + 0.5, size=20_000) / years
print(f"rate {np.median(rate):.2f} storms a year, scale {np.median(scale):.1f} mm, shape {np.median(shape):.2f}")


def level(period, rate, scale, shape):
    return u + gpd_return_level(period * rate, scale, shape)  # in storms, not in years


def show(z):
    low, middle, high = np.quantile(z, [0.05, 0.5, 0.95])
    return f"{middle:.0f} ({low:.0f} to {high:.0f})"


for period in (1, 10, 100, 1000):
    only_rate = level(period, rate, np.median(scale), np.median(shape))
    only_tail = level(period, np.median(rate), scale, shape)
    print(f"{period:>5} years: {show(level(period, rate, scale, shape))} mm, rate alone {show(only_rate)}, tail alone {show(only_tail)}")

wait = 1 / (rate * gpd_survival(262.6 - u, scale, shape))
print("a storm like 1956, once in", show(wait), "years")
```
:::

(xev-rate-and-tail-step-5)=
### Step 5: The other way round: how rare was 1956?

People often ask it from the other side. A storm has just happened. How rare was it? Take {eq}`xev-rate-and-tail-eq-rate` at that size, and turn it over: $T(z) = 1 / \Lambda(z)$.

::::{figure}
:label: fig-xev-rate-and-tail-rare

:::{anywidget} figures/rate_and_tail.mjs
:css: figures/start.css

{
  "figure": "rare",
  "alt": "Bars for how likely each waiting time is, on an axis in steps of ten years, for a storm whose size a slider sets. For the 262 millimetres of November 1956 they reach from 30 to 200 years around 70, and a line marks the 88 years of the record. For 150 millimetres they gather around 13 years"
}
:::

Set the size of a storm. The dark bars are the 90 % range.
::::

The 262.6 mm of 17 November 1956 come back once in **70 years, with a range from 31 to 212**. So on the news they'd say "a storm of the century", and maybe it's one that you see twice in a life. With one storm of that size in 88 years, nobody can do much better.

Give the range whenever you say something like that. The middle alone sounds as if somebody knew.

(xev-rate-and-tail-test)=
## Does it hold?

### One half predicts the other

We cut the record in the middle. The 127 storms of 1938 to 1981 give a rate and a tail, and those say how many storms the *next* 44 years should have, above any level.

::::{figure}
:label: fig-xev-rate-and-tail-halves

:::{anywidget} figures/rate_and_tail.mjs
:css: figures/start.css

{
  "figure": "halves",
  "alt": "For seven levels from 26.5 to 200 millimetres, the number of storms in 44 years that one half of the record expects, with its 90 per cent range, and an orange dot for the number that the other half had. All fourteen dots are inside their ranges"
}
:::

The violet bars are what one half says, and the orange dots are what came. Point at a row, and swap the halves.
::::

All 14 numbers are inside their range. Above 100 mm the first half says 9 storms (4 to 16), and there were 12. The second half says 10 for the first one, and there were 13.

But look at the two storms of 100 years:

| Fitted on | Storms | Rate | Shape | 100-year storm |
|---|--:|--:|--:|--:|
| 1938 to 1981 | 127 | 2.9 | 0.31 | 301 mm (208 to 516) |
| 1982 to 2025 | 143 | 3.3 | 0.18 | 249 mm (184 to 389) |

They're 52 mm apart, and nobody could tell from the counts. *Both* laws predict 44 years well. Is the rate going up? From 2.9 to 3.3, with ranges that overlap: this alone doesn't show it. [Chapter 8](#xev-ch8) asks properly.

### Does the range hold the truth?

600 made-up records of 88 years, from a rate and a tail that we know. How often does the 90 % range hold the true level?

| Period | Both open | Rate taken as known | Tail taken as known |
|--:|--:|--:|--:|
| 1 year | 89 % | **77 %** | 67 % |
| 10 years | 88 % | 87 % | 31 % |
| 100 years | 90 % | 90 % | **12 %** |
| 1,000 years | 90 % | 89 % | 6 % |

Many recipes put in $\hat\lambda = K/n$ as if it were known. Now you see when you can: from ten years on it costs you nothing. But if you put in the best $\sigma$ and $\xi$ and draw a single curve, the range you have left is worthless.

(xev-rate-and-tail-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| you counted storms, not days | no declustering | a rate that's too high, and levels too | [decluster](#xev-declustering) |
| [A1](#xev-rate-and-tail-a1), at random | storms come in groups, or in stormy winters | a variance of the yearly count far above its mean | a rate that follows [a driver](#xev-covariate-poisson) |
| [A1](#xev-rate-and-tail-a1), one rate | warming, or a new gauge | one half can't predict the other | [a rate that moves](#xev-ch8) |
| [A2](#xev-rate-and-tail-a2), apart | the season with more storms also has the larger ones | large storms pile up in the busy months | a rate and a tail for each season ([7.4](#xev-harmonics)) |
| the level is above the line | $T < 1/\lambda$, here four months | a "level" below 26.5 mm | lower the line |

(xev-rate-and-tail-which)=
## Which one to use

| You want | Use |
|---|---|
| a level that comes every year or two | storms, a rate and a tail. Yearly maxima can't say it |
| a level of 10 years or more | the same, or the GEV if you only have [yearly maxima](#xev-return-levels) |
| the chance for one year, or for the life of a building | {eq}`xev-rate-and-tail-eq-year`, and [4.5](#xev-return-levels-step-5) |
| the level after a change in the number of storms | the old curve at $T$ times the change |
| a narrower range | something that you know about the shape, not more small storms |

If you remember one thing: **the rate moves the curve sideways, the tail bends it, and for anything rare it's the bend that you don't know.**

So far we've fitted the two parts one after the other, and the line is in both. In [5.4](#xev-poisson-gev) we put them into one model, and there the line drops out.

(xev-rate-and-tail-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $u$ | the line | $\mathbb{R}_{\ge 0}$ | mm |
| $K$, $n$ | how many storms are above $u$, and the length of the record | $\mathbb{N}$, $\mathbb{R}_{>0}$ | —, years |
| $\lambda$ | rate: storms above $u$ in a year | $\mathbb{R}_{>0}$ | 1/year |
| $\sigma$, $\xi$ | scale and shape of the GPD at $u$ | $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, — |
| $\Lambda(z)$ | storms a year that pass $z$ | $\mathbb{R}_{\ge 0}$ | 1/year |
| $T$ | return period: a storm that large comes once in $T$ years on average | $\mathbb{R}_{>0}$ | years |
| $z_T$ | return level: the size that's passed once in $T$ years | $\mathbb{R}$ | mm |
| $p_T$ | chance of at least one such storm in a year | $[0, 1]$ | — |

:::

:::{dropdown} Words

- **Exceedance rate**: how many storms a year pass the line.
- **Partial duration series**: the hydrologists' name for a list of all storms above a line. An *annual series* is the list of yearly maxima.
- **Return period**: the average time between two storms of at least that size. It isn't a schedule. After the storm of 100 years, the next one can come in a week.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-peaks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-peaks). Source of the days: NOAA [@menne2012].
