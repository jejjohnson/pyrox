---
title: "7.4 · Seasons as waves in the parameters"
subtitle: "Extremes and events · covariates and trends"
short_title: "7.4 Seasons as waves"
description: "Valencia gets its big rain in the autumn, and next to nothing in July. We let the location and the scale of a GEV go round with the year, with three waves of cosines and sines, and fit all 1,056 months of the record at once. That's better on hidden years than one law, and better than twelve. Then we put the twelve months together again and get the wettest day of the year."
label: "xev-harmonics"
date: "2026-12-30"
keywords: ["extreme values", "seasonality", "harmonics", "Fourier series", "annual cycle", "monthly maxima", "design matrix", "censoring", "return level", "rain", "Valencia", "GEV", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NAO: North Atlantic Oscillation
  NOAA: National Oceanic and Atmospheric Administration
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

In [7.3](#xev-far-drivers) we searched for a driver at the other end of the world. This one you know from birth: the season. In Valencia the wettest day of October has 40 mm on average, and that of July has 6. So far we only kept the wettest day of the year, and threw eleven of the twelve months away. Now we keep them all. The location and the scale of the GEV go round with the year on three waves, 15 numbers for twelve months. On hidden years this gains 64 nats over one law for all months, and 9 over twelve separate laws, which need 36 numbers. An October now has a 100-year day of 214 mm, and a July one of 57. And twelve months make a year: put them together and you get the wettest day of the year back.

+++

(xev-harmonics-problem)=
## The problem

A festival in Valencia wants to know how much rain it has to be ready for. When is it? If it's in July, the answer is "not much". If it's in October, the ground under the stage may be a river.

The yearly maxima of [1.1](#xev-hottest-day) can't tell the two apart. The wettest day of the year is *some* day, and the law for it has no month. You could take only the Octobers, and fit a GEV to 88 numbers. Then you do it again for July, and again for May. But that's twelve small fits that don't talk to each other, as if you'd never seen a September when you start with October.

There's a mistake waiting on the other side too. In [5.4](#xev-poisson-gev) one law for the whole year expected 29 storms above 45 mm in the autumns of Valencia, and there were 60. The law didn't know what time of the year it was.

**What we want is one law that knows the month.**

### Running example: 88 years of rain in Valencia

It's the same rain gauge as in [chapter 5](#xev-ch5), from NOAA's daily records, from 1938 to 2025. Now we take the wettest day of each *month*. That gives 1,056 numbers instead of 88. All ranges are 90 % ranges.

::::{figure}
:label: fig-xev-harmonics-record

:::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "All rainy days in Valencia from 1938 to 2025 as grey dots, placed by the time of the year, with the wettest day of each month in black. From December to August few days pass 100 millimetres. In September, October and November many do, up to 263. The wettest day of a July has 6 millimetres on average, that of an October 40"
}
:::

Point at a month. October passed 45 mm in 25 of 88 years, July never did.
::::

(xev-harmonics-idea)=
## The idea

**ELI5: a clock, not a ruler.** Say you give the model the number of the month, 1 to 12, as a column. Then December and January are as far apart as they can be, 11 steps. But they're neighbours! The year is a clock. So you give the model the position of the hand instead: how far up it points, and how far to the right. Those are a cosine and a sine.

One hand that goes round once a year can only say "more on this side, less on the other". Add a second hand that goes round twice, and a third one that goes round three times, and you can draw nearly any shape that a year has.

If you've worked with tides you know this trick. You take a few waves whose periods you know, and the data only has to tell you how high each of them is and when it peaks. Here the longest wave has a period of one year, and we do it for the numbers of a GEV instead of the height of the water.

:::{prf:algorithm} Extremes that go round with the year
:label: xev-harmonics-alg

**Input:** the maximum of each month, over many years.

1. Make a column for each cosine and each sine ([Step 1](#xev-harmonics-step-1)).
2. Let the location and the scale follow them. Months with next to no rain only say "less than this" ([Step 2](#xev-harmonics-step-2)).
3. Pick the number of waves on hidden years ([Step 3](#xev-harmonics-step-3)).
4. Read a level for each month, and multiply the twelve to get the year ([Step 4](#xev-harmonics-step-4)).

**Output:** a law for each month, and one for the year.
:::

(xev-harmonics-fit)=
## One law for twelve months

(xev-harmonics-step-1)=
### Step 1: Waves are columns

The month $m$, from 1 to 12, has the angle $\tau_m = 2 \pi (m - 1) / 12$ on the clock. The location is a level plus $K$ waves:

$$
\begin{aligned}
\mu_m &= \beta_0 + \sum_{k=1}^{K} ( a_k \cos k \tau_m + b_k \sin k \tau_m )
\end{aligned}
$$ (xev-harmonics-eq-location)

It looks like more than it is. The cosines and sines are known numbers, so this is $\mathbf{X} \boldsymbol{\beta}$ again, the design matrix of [7.2](#xev-nao-rain-step-1). There a column was the NAO. Here it's a wave. Why two for each wave? Together they can put the peak in any month, and the model stays linear in its unknowns.

```python
turn = 2 * jnp.pi * (month - 1) / 12
X = design_matrix(jnp.stack([f(k * turn) for k in (1, 2, 3) for f in (jnp.cos, jnp.sin)], axis=1))
```

::::{figure}
:label: fig-xev-harmonics-waves

:::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "Above, the columns of the design matrix as strips over the twelve months, in blue for minus one and orange for plus one: the ones, then a cosine and a sine for each wave. Below, the location that they add up to. With three waves it is about 6 millimetres in winter, falls to minus 1 in July and peaks at 17 in October, and passes close to the dots of the separate fits, but for July"
}
:::

Start at "Ones only" and add one wave at a time. The dots are what each month says when you ask it alone.
::::

One wave gets the side of the year right and nothing else. The real curve is lopsided: a slow slide into the summer, and then within three months from the driest to the wettest. For that you need the quicker waves.

(xev-harmonics-step-2)=
### Step 2: The scale goes round too, and dry months say little

In October it's not only that the typical wettest day is wetter. The Octobers also differ more from each other. So the scale gets the same columns, on the logarithm, so that it can't go below zero:

$$
\begin{aligned}
\log \sigma_m &= \gamma_0 + \sum_{k=1}^{K} ( c_k \cos k \tau_m + d_k \sin k \tau_m )
\end{aligned}
$$ (xev-harmonics-eq-scale)

The shape $\xi$ is one number for the whole year. That's an assumption, and we come back to it:

:::{prf:assumption} One shape for all months
:label: xev-harmonics-a1
:enumerator: A1

The tail is equally heavy in every month, $\xi_m = \xi$. The months only move it and stretch it.
:::

With three waves that's 7 numbers for the location, 7 for the scale and 1 for the shape. Fifteen.

Now the dry months. A GEV is a law for the maximum of *many* wet days. A July in Valencia may have one, or none. In 37 of our months it didn't rain at all, and in 322 of them the wettest day had 5 mm or less. Those numbers aren't extremes of anything. If you feed them in as they are, the law bends to get them right, and it's the other end that you wanted.

You also can't throw them away. "This July had no real rain" is a fact about July. So we keep the fact and drop the number. A month below 5 mm adds the chance to be below 5 mm, and nothing more:

$$
\begin{aligned}
\ell_i &=
\begin{cases}
\log f_m(y_i) & \text{if } y_i > u \\
\log F_m(u) & \text{if } y_i \leq u
\end{cases}
\end{aligned}
$$ (xev-harmonics-eq-censored)

This is called **censoring**. $\ell_i$ is what the month $i$ adds to the log-likelihood, $f_m$ is the density of the GEV of its month of the year, $F_m$ is the chance to stay below, and $u$ is 5 mm. It's the same as with a satellite that can't see anything below its detection limit: you don't write down zero, you write down "below the limit".

Does it matter where the line is? Yes, and more than we'd like:

| Line $u$ | Months below | Shape $\xi$ | Wettest day of the year, once in 100 years |
|--:|--:|--:|--:|
| 1 mm | 102 | 0.40 | 439 mm |
| **5 mm** | **322** | **0.27** | **301 mm** |
| 10 mm | 504 | 0.24 | 284 mm |
| 20 mm | 732 | 0.18 | 274 mm |

At 1 mm the drizzle of July decides how rare the flood of October is. That's nonsense, and it costs you 140 mm. From 5 mm on the answer moves by less than its own range. It's the threshold question of [5.2](#xev-picking-threshold) again, in small.

(xev-harmonics-step-3)=
### Step 3: How many waves?

More waves always fit better. So we hide every eighth year, all twelve months of it, fit the rest, and ask how well the hidden months are forecast. We do that eight times, so each year is hidden once. We also ask twelve separate GEVs, one for each month:

::::{figure}
:label: fig-xev-harmonics-choice

:::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "choice",
  "alt": "Bars for the gain on hidden years compared with one law for all months: 24 nats for one wave, 55 for two, 64 for three, 65 for four, 62 for five, and 55 for twelve separate laws"
}
:::

Point at a bar. Three waves need 15 numbers, and twelve laws need 36.
::::

Two things to see here. The gain stops at three waves. The fourth adds 0.3 nats, which is nothing, and the fifth loses some. We take three.

And the twelve separate laws are *worse*, by 9 nats, although they can be anything they like. That's the price of not talking to each other. Each of them has 88 numbers to find a scale and a shape, and it can't know that September and November are right next to it. **A wave lends the data of one month to its neighbours.**

(xev-harmonics-step-4)=
### Step 4: A level for each month, and one for the year

Now the festival gets its answer. The 100-year level of a month is what that month passes once in 100 years:

::::{figure}
:label: fig-xev-harmonics-levels

:::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "The 100-year level of each month with its range over the dots of all months. With three waves it runs smoothly: 115 millimetres in January, 86 in March, 57 in July, 214 in October, 126 in December. With twelve separate laws it jumps, and October goes from 182 to 428. With one law it's the same for all months"
}
:::

Switch to "Twelve laws alone" and look at the range of October.
::::

| Once in 100 years | Three waves | Twelve laws alone |
|---|--:|--:|
| July | 57 mm (46 to 73) | 45 mm (35 to 67) |
| October | 214 mm (176 to 263) | 265 mm (182 to 428) |

October alone gives a range that's 246 mm wide. With the other months next to it, it's 87.

The year is the last step. The wettest day of the year stays below $z$ only if *all twelve* months do. If the months don't know of each other, you multiply:

$$
\begin{aligned}
\Pr(\text{year} \leq z) &= \prod_{m=1}^{12} F_m(z)
\end{aligned}
$$ (xev-harmonics-eq-year)

Set this to $1 - 1/100$ and solve for $z$. There's no formula for it, but it goes up with $z$, so halving an interval 50 times is enough.

:::{prf:assumption} The months of a year are independent
:label: xev-harmonics-a2
:enumerator: A2

Once you know the month, a wet September says nothing about the October after it. In this record the rank correlation of neighbouring months is 0.03, so that's fine.
:::

::::{figure}
:label: fig-xev-harmonics-year

:::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "The wettest day of the year against its return period. The curve from the twelve months and the one from the yearly maxima lie nearly on each other up to 20 years, where they are at about 175 and 170 millimetres. At 100 years the months give 301 millimetres with a range from 240 to 384, and the yearly maxima 261, from 204 to 377"
}
:::

Point at a return period. Up to 20 years the two curves are nearly the same.
::::

That's a good test, because the orange curve has never seen "the wettest day of the year". It only knows months, and still it runs through the yearly dots.

At 100 years it's higher, 301 mm against 261. Is that better? We can't say. Both ranges hold both numbers. The months have more data, so the range is a bit narrower (144 mm wide instead of 173). But they also ask for more: a shape that's the same for July and October, and a line at 5 mm.

:::{dropdown} Code: three waves in the location and the scale

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import design_matrix, gev_cdf, gev_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# the wettest day of each January, then of each February, … from 1938 to 2025 in Valencia, mm (NOAA)
months = [
"""22.7 9.3 57 17 23.7 0.7 0 7.7 26.7 5.1 4 11.9 24.9 8.7 9.4 2.7 2.6 15.7 2.2 76.8 19.2 6 28.8
3.2 5.4 9.5 2.1 4.7 2.7 16.9 59 27.5 9.4 4.1 5.5 0.3 0.8 1 0.4 27.9 11.4 49 54.2 5.7 17.8 0
10.6 9.2 4.7 51.8 22.8 7.5 38.5 32.4 4.3 5.3 1 0 13 13.5 55.4 2.5 16.6 10.8 17.9 9.2 3 3.3
16.2 66.2 6.5 33.5 29.8 9.4 49.6 3.2 2.2 4.3 0.6 76.6 10.9 0.7 53.5 22 7.2 0.6 9.1 13.6""",
"""0 5.4 27 10.4 10.3 8.2 12.5 10.1 4.4 16.4 102.1 36.3 2 1.8 8.8 6.6 9 5.2 14.9 1.5 23.1 25.8
26.5 1.2 15.4 9.3 3.3 9.7 4.7 30.2 14.8 10.2 0 19.1 4.2 1.5 17.8 11.4 9.7 4 5.9 3.3 101.5
15.9 30.5 8.3 62.8 7.5 22 18.3 3.1 41.8 0 29.5 33.2 46.1 3.2 12.2 8.3 3.9 16.5 1.3 0 23.7
2.3 18.7 22.1 24.7 28.7 27.6 17.5 12.2 15.4 2.3 0 72.2 6.5 2.2 1.3 3.4 22.4 0 1.2 11.3 2.8
30.2 3.4 3""",
"""2.9 1.4 4 7.4 7.4 9.6 8 8 15.1 8 7 18.9 4 23.1 5.4 26.6 39 5.4 8.1 0.1 6.4 19.6 7.7 4.9 17.1
0.2 14.5 3.4 2.1 25.3 37.1 17.2 4.1 45.1 23.8 27.6 70.5 72.5 0.4 10.8 7 8 5.4 6.2 64.9 3.6
11.6 12.3 1.8 3.7 1.2 14.7 5.9 46 2 26.8 0.6 2.7 4.4 5.5 3.8 15.7 30.8 6.9 10.5 16.3 57 4.6
1.1 21.7 6.3 47.1 17 37.2 32.5 23 17.5 26.5 2.8 39.7 6.4 15 13 22.4 47.7 1.2 8.6 31.2""",
"""6.6 15.3 2.5 3 30.5 13.7 3.2 4.6 44.5 0.4 23.8 9.4 3 28.3 10.2 4.2 18.4 5.5 11.1 15.3 38.5
9.3 36.9 1 15.1 21 1.2 9.4 8.2 18 10 38.9 2.2 26.9 2.4 14.8 29.1 4.4 17 13.7 29.3 12 11.8
51.2 105.6 2.6 12.9 6.7 12.9 2.3 23.4 11.4 12 14.9 1.3 7.5 21.1 4.4 9.9 19 9 5.1 5.2 21.7
20.2 52.2 16.9 9.6 3.3 15.6 3.7 16.5 9.5 47.4 10.8 23.3 6.8 2.6 11.6 15.5 6.7 33.8 17.4 24.8
40.7 0 9.3 6.6""",
"""24.5 7.1 2.1 9.9 1 4.8 37.7 25.6 15.1 16 5.7 16.4 61.7 7.2 4.3 3.3 26.7 5.7 30.4 18 12 40.2
10.8 11.3 34.4 1.8 4.9 7.1 3.5 1.5 3.3 7.6 2 32.1 6.6 8.9 14.6 21.1 23.7 32.6 11.1 43.5 21.9
2.6 19.6 0.1 25.6 12.8 9.1 12.5 8.7 12.2 21 5.4 33.9 9.3 10.8 1.4 26 13.4 28.4 1.3 7.6 8.8
63.6 40.9 54.7 9.7 14.8 19.6 38.5 1.8 22.2 24.1 0.4 4.5 7 15.4 14.2 10.3 8.1 8.3 8.2 16
172.4 14.2 3 11.8""",
"""6.3 5.4 16.4 1.7 19.5 0.6 15.2 16.2 2.8 0 2 4.7 0 5.9 2 7.6 11.8 8.6 12.4 10.8 123 19.2 24.4
8.8 13.6 10.1 17.6 17.7 8.2 18.8 9.8 1.2 5.6 6.8 17.7 101.4 14.9 16.6 28.8 13.5 2 2.2 25.3
8.4 27.7 3.5 9.7 3 2 0 22.8 6.8 4.5 8 65.8 0.9 2.5 6.4 3 8.2 3.5 2.1 18.7 5.6 128.7 1 25.6
8.2 14.5 2.9 18.2 0.7 6.1 18 0.4 7 12.3 31.2 1.2 14.3 92.8 0 28.3 5 2.2 11.5 20.5 9.5""",
"""2.9 8 2.2 11 0 19.6 0 2.4 4.4 1.2 8.2 1.5 0.2 1.6 18.6 2.2 17.7 0.2 1.9 2 0.4 2.6 10.7 0 0
3.5 2.1 0.4 10.8 0 2.2 7.5 0.5 0 0.2 23 18.4 0.2 9.7 14.4 0 9.9 2.3 0 0.3 7.1 0.2 0 43.8 39
0 2.1 4.2 4.6 4.6 3.5 1.9 3.6 0.5 6 0.2 10.6 1.8 0.7 8.7 0.2 1.3 2.4 1 0 10.7 33.9 1.7 3.6
0.2 2.6 32.3 7.3 0 0.7 1.2 3.9 4.2 8.6 3.5 36.5 20.5 5.8""",
"""10.3 20.9 0.5 15 23.5 0.6 0 8.7 0 53.5 31.1 47.8 26 19.7 57.5 4.2 0 51.6 10.9 8.9 0.7 3.5
14.6 13.3 8.3 17.1 9.3 13.8 4.8 2.6 22.6 2.8 2 1.5 11.9 5.5 24.4 16.5 19.3 3.8 0.8 0.1 5.7
11 39.2 76.7 10.1 19 29.8 3.5 2.2 9.3 1.2 18 1.7 8.9 0.8 9.9 9.9 19.1 8.5 0.5 4.6 1.7 14.7
1.5 0 7.2 6.7 10.5 9.2 27 19 4 0 16.6 0.3 11.6 27.7 16.5 7.9 4.3 2.9 28.2 7.2 20.4 0.8 2.4""",
"""25.4 19.7 45.6 96.9 35.4 36.1 38 5.8 11.4 18.6 2.3 40.5 19.8 77.6 5.1 38.4 1.8 19.6 21.5
61.1 3.2 36.3 14.9 37.4 16.6 111.1 16.8 4.5 19.4 0.2 35 26.2 3.2 23.9 32 12.6 19.6 15 20.3
71.7 0.2 21 2.8 4.5 34.7 0 10.1 34 41 28.4 56.5 134.4 16.7 28.8 7.8 12.3 55.5 23 41.7 17.6
7.3 24.6 3.4 127.4 26.7 11.8 93.5 26.2 8.8 96.7 15.4 119.4 31 36.7 32.5 0 25.5 37 32.8 4.2
43.8 31.5 13.5 41.4 13.1 73.5 21.5 96.8""",
"""169 27 7.5 17 9.2 29.2 13.4 4 80.4 49.8 71.9 17.7 152.3 19.2 36.3 43.7 0.5 24.7 67.2 125.1
50.8 30.7 22.2 65.8 92.7 0.4 20.8 147.5 148.4 25 0.7 108.2 40.5 140.3 57.4 6.5 6.1 30.7 13.7
25.2 2.7 23.8 2.5 16 56.9 4.9 9 24.8 98.1 25 15.9 9.6 25.2 74.3 19.3 59.5 25.6 13.4 3.7 5.9
7 14.3 165 10.7 12.4 28.9 14 8.9 23.9 178.2 112.8 11.2 50.8 23.7 10.6 12.7 4.2 19.4 16.2
13.4 136 12.5 2.7 8.4 14.2 2.4 23 65.6""",
"""6.3 4.8 1.5 8.8 22.9 9.8 4.6 21.4 18.1 13.9 0 1.9 3.2 20.4 7.1 9.4 4.4 7.9 262.6 20.3 52
10.1 1.4 21.5 34.3 4 7.4 6.3 25.1 28.3 25.2 33.6 10.5 98.2 48.1 1 0.4 33.3 2.3 13.1 32.7 0.3
52.4 0.2 7.6 43.4 59.4 12.4 40.6 45.6 33.6 63.5 12.2 14.3 0 17.6 16.6 3.2 17.2 3.9 18.4 17.3
2.1 25.4 2.4 7.2 4.8 37.9 66.4 0.3 25 0.5 7.2 40.3 14.6 9 40 47.6 130 4.4 115.3 1.4 92.8
47.9 34.5 0.2 18.9 6.8""",
"""22.1 5.3 2.1 12.4 5.8 23 70.8 11.1 15.8 1.8 47.4 39.3 34 28.8 4.8 2.5 5 33.7 2.8 12.6 22.3
1.6 27 4.3 13.9 17.7 44.5 6.4 0.6 1.5 41.6 12.8 27.3 40 16.4 45.7 0.7 81 36.8 25.9 5.3 0 2
2.4 0.1 3 2.7 9 2.9 16.9 0 53.7 24.7 78.2 61.7 4.6 2 32.7 25.4 11.7 61.6 5.1 4.3 26 20.9
17.3 37.8 4.2 7.5 17.3 57.8 21.6 8.6 8.2 5.2 8.5 43.4 0.1 74 1.4 9.7 29.3 2 0.5 4.7 1.9 14
40.4""",
]
rain = jnp.array([[float(v) for v in m.split()] for m in months])  # (month, year)
LOW = 5.0  # mm: below this a month just says "less"


def waves(many):
    turn = 2 * jnp.pi * jnp.arange(12) / 12
    return design_matrix(jnp.stack([f(k * turn) for k in range(1, many + 1) for f in (jnp.cos, jnp.sin)], axis=1))


X = waves(3)  # (month, 1 + 2 · 3)


def model(X, y):
    columns = X.shape[1]
    middle, wide = jnp.zeros(columns).at[0].set(15.0), jnp.full(columns, 15.0)
    beta = numpyro.sample("beta", dist.Normal(middle, wide).to_event(1))
    base = numpyro.sample("base", dist.HalfNormal(20.0))
    turn = numpyro.sample("turn", dist.Normal(0.0, 1.0).expand([columns - 1]).to_event(1))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    loc = (X @ beta)[:, None]                              # (month, 1)
    scale = (base * jnp.exp(X[:, 1:] @ turn))[:, None]     # (month, 1)
    wet = gev_log_prob(jnp.maximum(y, LOW), loc, scale, shape)
    dry = jnp.log(gev_cdf(LOW, loc, scale, shape))
    numpyro.factor("rain", jnp.where(y > LOW, wet, dry).sum())


start = {"beta": jnp.zeros(7).at[0].set(10.0), "base": 12.0, "turn": jnp.zeros(6), "shape": 0.1}
run = MCMC(NUTS(model, init_strategy=init_to_value(values=start)), num_warmup=600,
           num_samples=800, num_chains=2, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), X, rain)
v = run.get_samples()
loc = v["beta"] @ X.T                                      # (draw, month)
scale = v["base"][:, None] * jnp.exp(v["turn"] @ X[:, 1:].T)
shape = v["shape"][:, None]


def show(name, values, digits=0):
    low, mid, high = np.quantile(values, [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.{digits}f} ({low:.{digits}f} to {high:.{digits}f})")


show("shape", shape, 2)
level = gev_return_level(100.0, loc, scale, shape)
show("July, once in 100 years, mm", level[:, 6]), show("October, mm", level[:, 9])

# the year: the level that all twelve months stay below, with a chance of 1 - 1/100
low, high = jnp.full((len(loc), 1), 5.0), jnp.full((len(loc), 1), 20000.0)
for _ in range(50):
    middle = jnp.sqrt(low * high)
    enough = gev_cdf(middle, loc, scale, shape).prod(1, keepdims=True) > 1 - 1 / 100
    low, high = jnp.where(enough, low, middle), jnp.where(enough, middle, high)
show("the year, mm", high)
```
:::

(xev-harmonics-autumn)=
## Who brings the storm?

A law that knows the month can answer questions that a yearly one can't. If there's a day above 100 mm, when is it?

::::{figure}
:label: fig-xev-harmonics-who

:::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "who",
  "alt": "The share of each month among the months with a day above a level. At 100 millimetres, September brings 18 percent, October 30 and November 16. Together that's 64 percent. At 20 millimetres the autumn brings 41 percent, and at 300 millimetres the autumn has 72 percent"
}
:::

Move the level. The more it rains, the more it's an autumn thing.
::::

At 100 mm it's the autumn in 64 % of the cases, and at 300 mm in 72 %. But not always. The third wettest month of the whole record is a May, the one of 2022, with 172 mm in one day.

And the autumn storms that [5.4](#xev-poisson-gev) couldn't explain? Count the months from September to November with a day above 45 mm. In 88 years there were 54:

| Law | Autumn months above 45 mm | All months above 45 mm |
|---|--:|--:|
| observed | **54** | **106** |
| one law for all months | 26 (23 to 30) | 105 (92 to 118) |
| three waves | 59 (50 to 68) | 109 (97 to 123) |

One law gets the year about right and the autumn wrong by half. The waves get both.

(xev-harmonics-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-harmonics-a1), one shape | the summer rain comes from showers and the autumn rain from big storms at sea | the separate fits give shapes that differ by more than their ranges | a wave for $\xi$ too, but it needs a lot of data |
| [A2](#xev-harmonics-a2), independent months | something slow rules a whole season, like the NAO in winter | neighbouring months go up and down together | add that driver as a column |
| a month is a block of many wet days | dry months | the shape changes with the line $u$ | censor, or use longer blocks |
| the season is smooth | a monsoon that starts within days | the waves overshoot on both sides of the jump | more waves, or a column for each month |
| the season stays the same | the wet season moves in a warmer world | early and late years disagree | [a season that moves](#xev-ch8) |

About A1: the shapes of the separate fits go from −0.02 to 0.39, but each of them is so uncertain that you'd expect about this much spread if they were all the same (a $\chi^2$ of 12 for 11 degrees of freedom).

(xev-harmonics-which)=
## Which one to use

| You want | Use |
|---|---|
| only the wettest day of the year | the yearly maxima, they're simpler |
| a level for one month or one season | waves in $\mu$ and $\log \sigma$, on all months |
| twelve levels and you have centuries of data | twelve separate laws are fine |
| a level for the year, and the season it comes in | waves, and the product of the months |

This isn't new. The same model, with harmonics in the location and the scale and one shape for the year, was fitted to the monthly maxima of 689 rain gauges in the UK [@maraun2009; @rust2009].

If you remember one thing: **the season is a covariate that you know for free, so keep all the months and let the parameters go round.**

Next, in [7.5](#xev-which-covariates), we have twenty columns that could go into $\mathbf{X}$, and have to say no to most of them.

(xev-harmonics-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $m$ | the month, 1 to 12 | $\mathbb{N}$ | — |
| $y_i$ | the wettest day of one month of the record | $\mathbb{R}_{\geq 0}$ | mm |
| $\tau_m$ | the angle of the month on the clock | $\mathbb{R}$ | rad |
| $K$ | how many waves | $\mathbb{N}$ | — |
| $\mu_m$, $\sigma_m$ | location and scale of the GEV in month $m$ | $\mathbb{R}$, $\mathbb{R}_{>0}$ | mm |
| $\xi$ | shape, the same for all months | $\mathbb{R}$ | — |
| $\beta_0$, $a_k$, $b_k$ | the level of the location, and its waves | $\mathbb{R}$ | mm |
| $\gamma_0$, $c_k$, $d_k$ | the level of the log-scale, and its waves | $\mathbb{R}$ | — |
| $u$ | the line below which a month only says "less" | $\mathbb{R}_{>0}$ | mm |
| $f_m$, $F_m$ | density of the GEV of month $m$, and its chance to stay below | — | 1 / mm, — |
| $\ell_i$ | what one month adds to the log-likelihood | $\mathbb{R}$ | — |
| $z$ | a level of rain in one day | $\mathbb{R}_{>0}$ | mm |

:::

:::{dropdown} Words

- **Harmonic**: a cosine and a sine that go round a whole number of times in a year. We mostly say wave.
- **Design matrix**: the table of columns that the parameters are a weighted sum of.
- **Censoring**: a value that you only know to be below (or above) a line.
- **Hidden years**: years that the fit doesn't see, and that you score it on.
- **Nat**: the unit of a log-probability with the natural logarithm. A difference of 2.3 nats is a factor of ten.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-drivers/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-drivers). The rain is that of NOAA's Global Historical Climatology Network, station SP000008416.
