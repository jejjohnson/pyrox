---
title: "1.1 · Seville's hottest day: maxima, GEV, return level"
subtitle: "Extremes and events · the whole path"
short_title: "1.1 Seville's hottest day"
description: "How hot is the day that comes once in a hundred years in Seville, if you only have 72 years? Keep the hottest day of each year, fit the one law that maxima follow, and read it off: 46.6 °C, and anything from 45.9 to 48.2 °C. Then the same fit is put to 36 years, and to the years that came after."
label: "xev-hottest-day"
date: "2026-12-29"
keywords: ["extreme values", "GEV", "block maxima", "return level", "return period", "Bayesian inference", "NUTS", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: No-U-Turn Sampler
  AEMET: Agencia Estatal de Meteorología, Spain's weather service
---

+++ {"part": "abstract"}

This is the whole path of an extreme-value analysis, once, on one station. We take the temperatures of Seville airport from 1951 to 2022, keep only the hottest day of each year, and fit the law that maxima have to follow. From it we read a temperature that we expect once in a hundred years, although we have only 72. It's 46.6 °C, and with what 72 years can tell us it could be anything from 45.9 to 48.2 °C. At the end we check the promise: on records where we know the truth, and on the real years that came later. The first check goes well. The second one shows what's missing, because the climate didn't stand still.

+++

(xev-hottest-day-problem)=
## The problem

Somebody has to choose a number. How hot must a hospital's cooling still work? What temperature must a rail survive without buckling? It's the same question as the hundred-year wave for a platform at sea, and it always has the same difficulty: **the event that you need to know about is rarer than your record is long.**

### Running example: The hottest day in Seville

Seville is one of the hottest cities in Europe. The airport has measured since 1951, and we use the record of AEMET until 2022. **How hot is the day that comes once in a hundred years?**

::::{figure}
:label: fig-xev-hottest-day-record

:::{anywidget} figures/hottest_day.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1951 to 2022. The highest temperature of every day goes up and down with the seasons, between 4 and 46.6 degrees. The hottest day of each year is a dark dot at the top, mostly between 40 and 45 degrees, and the highest one is 46.6 degrees in 1995"
}
:::

Every day in grey, and the hottest day of each year on top. Point at a year to read it, then press "AEMET alone" and look at 1965.
::::

The highest value is 46.6 °C, on 23 July 1995. Is this the hundred-year temperature? We can't know from the number alone. It could be a day that comes every 40 years, or one that Seville was lucky to see at all.

:::{aside}
**Where the data is from.** AEMET gives the highest temperature of each month with its day. Four of the 864 months are empty, and we filled them from the daily record of the same station at NOAA [@menne2012]. In the 860 months that both have, they are equal. The grey dots of the figure are the days of NOAA.
:::

(xev-hottest-day-idea)=
## The idea

**ELI5: only the winners.** You want to know how fast a runner has to be to win a race that's held once in a hundred years. The thousands who jog in the park tell you nothing about it. So you write down only the winner of each year. And winners have a pattern of their own. If you know the pattern, you can guess a winner that you haven't seen.

:::{prf:algorithm} From a record to a return level
:label: xev-hottest-day-alg

**Input:** a long record, a block (here a year), a return period $T$.

1. Keep the largest value of each block ([Step 1](#xev-hottest-day-step-1)).
2. Write down the law of the maxima, a GEV with three unknowns ([Step 2](#xev-hottest-day-step-2)), and what you believe about them before you look ([Step 3](#xev-hottest-day-step-3)).
3. Draw the unknowns from their posterior ([Step 4](#xev-hottest-day-step-4)).
4. Turn each draw into a $T$-year level ([Step 5](#xev-hottest-day-step-5)).
5. Check the law against the record.

**Output:** many plausible levels. Their median is the answer, and their spread is how much you should trust it.
:::

(xev-hottest-day-model)=
## The model

(xev-hottest-day-step-1)=
### Step 1: Keep the hottest day of each year

Let $x_{n,1}, \dots, x_{n,365}$ be the temperatures of year $n$. We keep one number:

$$
y_n = \max \{ x_{n,1}, \dots, x_{n,365} \}, \qquad n = 1, \dots, N
$$ (xev-hottest-day-eq-max)

That throws away more than 99 % of the data, and it's on purpose. A mild day in March knows nothing about the hottest day in July. If we fit a law to all days, the many ordinary ones decide everything, and the tail has to follow.

Why a year? Because a year has exactly one summer, so the maxima are comparable. The largest value of January and the one of July are not. [Chapter 2](#xev-ch2) looks at other blocks.

**A missing month isn't always harmless.** AEMET's table has no value for June 1965. Without it, the hottest day of 1965 had 42.8 °C. But NOAA has 25 days of that June, and on one of them it was 45.2 °C. So one gap makes the maximum 2.4 °C too low, and nothing in the 72 numbers would have told us. In a mean you would never notice it. Here the 100-year level changes by less than 0.1 °C, since it's one year of 72, but count the days in each block before you trust its maximum.

:::{dropdown} Code: a year from its months

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.extraction import temporal_block_maxima
from pyrox_xtreme.primitives import gev_icdf, gev_return_level

jax.config.update("jax_enable_x64", True)

# 1965, month by month, °C: June and October are missing at AEMET
months = [21.6, 21.8, 29.0, 30.6, 38.0, np.nan, 39.2, 42.8, 36.6, np.nan, 24.6, 20.0]
year = xr.DataArray(months, coords={"time": pd.date_range("1965-01-01", periods=12, freq="MS")}, dims="time")
print("whatever is there:", temporal_block_maxima(year, "YS").values)
print("only full years:  ", temporal_block_maxima(year, "YS", min_periods=12).values)

year.loc["1965-06-01"] = 45.2  # from NOAA
print("with June:        ", temporal_block_maxima(year, "YS").values)
```

`min_periods` is the safe choice: a year with too few values gives a gap and not a wrong maximum.
:::

(xev-hottest-day-step-2)=
### Step 2: The law of maxima

:::{prf:assumption} Many days, one law
:label: xev-hottest-day-a1
:enumerator: A1

The maximum of a year is taken over so many days that it follows the limit law of maxima.
:::

:::{prf:assumption} The years are alike
:label: xev-hottest-day-a2
:enumerator: A2

All $y_n$ are independent and have the same law. **A year in the fifties is like a year today.**
:::

You know the central limit theorem: a mean of many values is nearly normal, whatever the values were. Maxima have a theorem like this too [@fisher1928; @gnedenko1943]. If the maximum of many values settles to any law at all, after shifting and scaling, then it's this one:

:::{important} The generalised extreme-value distribution
$$
F(y) = \exp\left\{ - \left[ 1 + \xi \, \frac{y - \mu}{\sigma} \right]^{-1/\xi} \right\}, \qquad 1 + \xi \, \frac{y - \mu}{\sigma} > 0
$$ (xev-hottest-day-eq-gev)
:::

$F(y)$ is the probability that the hottest day of a year stays below $y$. There are three unknowns:

- the **location** $\mu$ says where the maxima sit;
- the **scale** $\sigma$ says how much they differ from year to year;
- the **shape** $\xi$ says what the tail does.

The shape is the important one. With $\xi < 0$ there's a ceiling at $\mu - \sigma / \xi$ that no year can pass. With $\xi > 0$ there's none, and the tail is heavy, like daily rain. For $\xi \to 0$ the bracket becomes an exponential, and this law is called Gumbel.

::::{figure}
:label: fig-xev-hottest-day-law

:::{anywidget} figures/hottest_day.mjs
:css: figures/start.css

{
  "figure": "law",
  "alt": "A histogram of the 72 yearly maxima between 38 and 47 degrees, and the curve of a GEV over it. Three sliders change its location, scale and shape. With a negative shape the curve ends at a ceiling"
}
:::

Try to fit the 72 years by hand. Then press "Same, with ξ = 0.2": the middle hardly changes, and the 100-year level jumps up.
::::

That's the whole difficulty in one picture. **The middle of the data can't see the shape, and the shape decides the answer.**

(xev-hottest-day-step-3)=
### Step 3: What we know before we look

Uses [A1](#xev-hottest-day-a1) and [A2](#xev-hottest-day-a2).

72 numbers are few for a tail, so we say what is believable:

:::{prf:assumption} Priors
:label: xev-hottest-day-a3
:enumerator: A3

$$
\mu \sim \mathcal{N}(40, 5^2), \qquad \sigma \sim \mathcal{N}^{+}(0, 5^2), \qquad \xi \sim \mathcal{N}(0, 0.2^2)
$$ (xev-hottest-day-eq-prior)

$\mu$ and $\sigma$ are in °C, and $\mathcal{N}^{+}$ is a normal cut off at zero.
:::

The first two are wide: a typical hottest day in southern Spain has 40 °C, give or take 5, and the years differ by some degrees. The third one matters. It says that a shape of 0.6 or −0.6 would be very strange. [Tutorial 6.2](#xev-shape-prior) shows what happens without it.

With the density $f$ that belongs to {eq}`xev-hottest-day-eq-gev`, the posterior is

$$
p(\mu, \sigma, \xi \mid y_{1:N}) \propto p(\mu) \, p(\sigma) \, p(\xi) \prod_{n=1}^{N} f(y_n \mid \mu, \sigma, \xi)
$$ (xev-hottest-day-eq-posterior)

(xev-hottest-day-step-4)=
### Step 4: Draw from the posterior

Uses [Step 3](#xev-hottest-day-step-3).

There are only three unknowns, and NUTS draws them in seconds.

::::{figure}
:label: fig-xev-hottest-day-belief

:::{anywidget} figures/hottest_day.mjs
:css: figures/start.css

{
  "figure": "belief",
  "alt": "Left, the shape before the data as a wide curve around zero, and after 72 years as a narrower one around minus 0.2. Right, the draws of shape and 100-year level: a cloud that is flat for negative shapes and rises steeply near zero"
}
:::

On the left, what 72 years say about the shape. On the right, why it matters: each dot is one draw.
::::

| | Median | 90 % of the draws |
|---|--:|--:|
| location $\mu$ | 41.7 °C | 41.4 to 42.1 °C |
| scale $\sigma$ | 1.7 °C | 1.5 to 2.0 °C |
| shape $\xi$ | −0.22 | −0.33 to −0.08 |
| ceiling $\mu - \sigma / \xi$ | 49.4 °C | 47.3 to 62.9 °C |

So there's a ceiling, in 99.3 % of the draws. This is common for temperatures. But look at the last row. The data say *that* there is a limit, and not *where*. Never use this ceiling as "the hottest possible day".

:::{warning} Start the chains at the data
We ran 20 chains from NumPyro's default start, and **all 20 got lost**. They ended at a shape near −1, most of them with a scale of about 40 °C. The default puts the location between −2 and 2 °C, so the chains begin with a hottest day at the freezing point. On their way they find a corner where the ceiling of the law touches the record of 46.6 °C, and stay there.

This corner isn't an answer. On a fine grid over the three parameters it has less than $10^{-11}$ of the probability. So give the sampler a start that allows all the data: the mean of the maxima, their standard deviation, and $\xi = 0$.
:::

:::{dropdown} Code: the model and the draws

```python
# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip


def hottest_day(y):
    location = numpyro.sample("location", dist.Normal(40.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


def draw(start, chains=4):
    kernel = NUTS(hottest_day, target_accept_prob=0.95, init_strategy=start)
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=chains, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y)
    return run


at_the_data = init_to_value(values={"location": y.mean(), "scale": y.std(), "shape": 0.0})
run = draw(at_the_data)
run.print_summary(prob=0.9)
```

About 2 % of the steps are reported as divergent. They tried to cross the ceiling, where the density is zero. We checked that this doesn't bend the answer: a grid over the parameters, which has no steps, gives the same 100-year level to 0.1 °C.
:::

(xev-hottest-day-step-5)=
### Step 5: Read off the return level

Uses [Step 4](#xev-hottest-day-step-4).

The **$T$-year return level** $z_T$ is the temperature that a year passes with probability $1/T$. So we solve $F(z_T) = 1 - 1/T$:

:::{important} The return level
$$
z_T = \mu + \frac{\sigma}{\xi} \left( y_{1/T}^{-\xi} - 1 \right), \qquad y_{1/T} = -\log\left( 1 - \frac{1}{T} \right)
$$ (xev-hottest-day-eq-level)
:::

One draw of $(\mu, \sigma, \xi)$ gives one level. All draws give a whole distribution of levels, with no extra work. You need no formula for the error bar.

::::{figure}
:label: fig-xev-hottest-day-levels

:::{anywidget} figures/hottest_day.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "Return level against return period on a logarithmic axis. The curve rises from 42 degrees at two years to 46.6 at a hundred and flattens. The 72 years follow it. The band is narrow inside the record and opens beyond it"
}
:::

The return levels. The shaded part is beyond the record, and there the law speaks alone.
::::

| Once in | Level | 90 % of the draws |
|---|--:|--:|
| 10 years | 44.7 °C | 44.3 to 45.3 °C |
| 50 years | 46.1 °C | 45.5 to 47.4 °C |
| **100 years** | **46.6 °C** | **45.9 to 48.2 °C** |
| 500 years | 47.4 °C | 46.4 to 49.9 °C |

**The range isn't symmetric.** It goes down by 0.7 °C and up by 1.6 °C. Downwards the data hold it, since Seville has already seen 45.9 and 46.6 °C. Upwards nothing does: the tail could be longer, and 72 years wouldn't show it. If you build something, the upper end is your number, not the median.

And 1995? The level of 46.6 °C comes back every 102 years in the median draw. The range goes from 26 years to 975. So "it was a once-in-a-century day" is a fair guess, and a very uncertain one.

:::{dropdown} Code: the levels

```python
draws = run.get_samples()
for T in (10.0, 50.0, 100.0, 500.0):
    level = gev_return_level(T, draws["location"], draws["scale"], draws["shape"])
    low, middle, high = np.quantile(level, [0.05, 0.5, 0.95])
    print(f"once in {T:.0f} years: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

**What "once in a hundred years" doesn't mean.** It's not a timetable. Each year has a chance of 1 %, and the years don't know of each other. In 30 years you'd see such a day with a probability of $1 - 0.99^{30} = 26$ %, and in a hundred years with 63 %. In the figure above you can move the number of years.

(xev-hottest-day-test)=
## Does it hold?

### Does the law fit the record?

Sort the 72 maxima, and ask the law what it expects at each rank:

::::{figure}
:label: fig-xev-hottest-day-check

:::{anywidget} figures/hottest_day.mjs
:css: figures/start.css

{
  "figure": "check",
  "alt": "The 72 maxima against the values that the law expects at their rank. All of them are close to the diagonal and inside the band of chance, which is widest at the two ends"
}
:::

The band is where 90 % of made-up records of 72 years have this rank.
::::

All 72 points are inside the band. So the record gives us no reason to doubt the law. It's a weak test, though: the band is widest at the top, and that's where we use it.

:::{dropdown} Code: the check

```python
best = [float(np.median(draws[k])) for k in ("location", "scale", "shape")]
rank = (np.arange(1, len(y) + 1) - 0.5) / len(y)
made = np.sort(gev_icdf(np.random.default_rng(0).uniform(size=(1000, len(y))), *best), axis=1)
low, high = np.quantile(made, [0.05, 0.95], axis=0)
seen = np.sort(y)
print(f"{((seen < low) | (seen > high)).sum()} of {len(y)} outside; at the top the law expects {gev_icdf(rank, *best)[-1]:.1f} °C, and {seen[-1]} came")
```
:::

### Can we trust the range?

Here we need a truth, so we make one. We take the fitted law as the real one, whose 100-year level is 46.6 °C, make 400 records from it, and fit each one again.

| Length of the record | The truth is in the 90 % range | Typical width of the range |
|--:|--:|--:|
| 36 years | 92 % | 4.7 °C |
| 72 years | 92 % | 2.5 °C |

**If the assumptions hold, the range is honest.** Twice the years make it about half as wide. Note also that in 47 % of the records of 72 years, no year ever reaches the 100-year level. That's why you can't just take the hottest day that you've seen.

### Would it have worked in 1986?

Now the real test. Stand at the end of some year, use only what was known then, and wait:

::::{figure}
:label: fig-xev-hottest-day-growing

:::{anywidget} figures/hottest_day.mjs
:css: figures/start.css

{
  "figure": "growing",
  "alt": "The 100-year level computed at the end of each year. Its range is eight degrees wide in 1970 and about two in 2022. The level falls to 45.8 degrees in 1986 and rises again after 1995. Two later years are above the level of 1986"
}
:::

The 100-year level, as you'd have computed it in any year from 1970 on. Open circles are the years after AEMET's record, from NOAA. No fit has seen them.
::::

At the end of 1986, the level was 45.8 °C, from 44.9 to 48.2 °C. Then came 46.6 °C in 1995 and 45.9 °C in 2012. That's two in 40 years, for something promised once in a hundred. The range did contain both, so this isn't a failure by itself. But let's fit the two halves of the record alone:

| Fitted to | 100-year level | 90 % of the draws |
|---|--:|--:|
| 1951 to 1986 | 45.8 °C | 44.9 to 48.1 °C |
| 1987 to 2022 | 47.6 °C | 46.3 to 51.5 °C |

The second half is hotter. If we let the location drift along a line, it rises by 0.21 °C in ten years (0.06 to 0.37). And the 100-year level becomes a moving thing: 45.7 °C in the climate of 1951, and 47.2 °C in the one of 2022.

**So the weakest part of this page isn't the tail. It's [A2](#xev-hottest-day-a2)**, the innocent sentence that a year in the fifties is like a year today. Our 46.6 °C is an average over a climate that's gone and one that's here. For a building that has to stand until 2070 it's too low. [Chapter 8](#xev-ch8) puts the trend in.

:::{aside}
**And the last four summers?** 43.7, 42.2, 44.9 and 44.0 °C, from 2023 to 2026. The law gives a year above 44.9 °C a chance of 9 %. Nothing strange, and four years can't test a 100-year level anyway.
:::

(xev-hottest-day-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-hottest-day-a1), many days in a block | the blocks are short, or only a few days count (rain in a desert) | the points leave the band at the top | longer blocks, or all values over a threshold ([chapter 5](#xev-ch5)) |
| [A1](#xev-hottest-day-a1), full blocks | days are missing in summer | nothing! | count the days, ask a second source, leave the year out |
| [A2](#xev-hottest-day-a2), the years are alike | the climate warms, the station moves, the city grows | two halves with different levels | a trend in the location ([chapter 8](#xev-ch8)), or a covariate ([chapter 7](#xev-ch7)) |
| [A3](#xev-hottest-day-a3), the prior on $\xi$ | the variable is known for a heavy tail | the answer changes with the prior | try two priors and report both ([6.2](#xev-shape-prior)) |

(xev-hottest-day-which)=
## Which number to use

| You want | Take |
|---|---|
| a level to talk about | the median, 46.6 °C, **with** its range |
| a level to build for | the upper end, 48.2 °C, or more if the thing has to last |
| one number with all doubt inside | the level that a new year passes with 1 %, averaged over the draws: 46.8 °C |
| how special a past day was | its return period, as a range |
| the hottest possible day | don't. The ceiling isn't known |

If you remember one thing: **a return level without a range is half an answer, and without a date it's not even that.**

You've now seen every piece once. The rest of the series opens them one by one: the maxima in [chapter 2](#xev-ch2), the law in [chapter 4](#xev-ch4), and the fit in [chapter 6](#xev-likelihood). The textbook for all of it is @coles2001.

(xev-hottest-day-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_{n,d}$ | highest temperature of day $d$ in year $n$ | $\mathbb{R}$ | °C |
| $y_n$ | hottest day of year $n$ | $\mathbb{R}$ | °C |
| $N$ | number of years | 72 | — |
| $\mu$, $\sigma$ | location and scale of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C |
| $\xi$ | shape of the GEV | $\mathbb{R}$ | — |
| $F$, $f$ | probability that a year stays below a value, and its density | $[0, 1]$, $\mathbb{R}_{\ge 0}$ | —, 1/°C |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $z_T$ | $T$-year return level | $\mathbb{R}$ | °C |
| $y_{1/T}$ | $-\log(1 - 1/T)$, close to $1/T$ | $\mathbb{R}_{>0}$ | — |

SciPy's `genextreme` has the opposite sign for the shape: its `c` is $-\xi$.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seville-hottest-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seville-hottest-day). Source of the monthly record: AEMET.
