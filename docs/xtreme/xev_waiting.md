---
title: "18.3 · How long until the next storm?"
subtitle: "Extremes and events · is the model right?"
short_title: "18.3 The mean wait"
description: "With a rate that changes over the year, the mean wait for the next storm depends on when you ask. In Valencia it's shortest a month before the storm season peaks. We compute it for every date, compare it with 88 years, and see when you can forget the season."
label: "xev-waiting"
date: "2026-12-30"
keywords: ["mean residual life", "waiting time", "inhomogeneous Poisson process", "seasonality", "inspection paradox", "survival function", "return period", "heavy rain", "Valencia", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

A storm with 30 mm in a day comes to València every 142 days on average. So how long do you have to wait for the next one? It depends on the date. We compute the mean wait from every day of the year, for a rate with a season. It goes from 175 days at the end of January down to 96 at the start of September. **It's shortest a month before the storm season has its peak, because the wait looks ahead.** On 88 years of rain this holds up fairly well, and the real waits are a little shorter still. For very rare storms you can forget the season, and only then "once in so many days" means what people think it means.

+++

(xev-waiting-problem)=
## The problem

"The return period is 142 days." You see such numbers everywhere, with days or with years. And everybody reads them as "it'll be about 142 days until the next one".

For a rate that never changes that's right, and it's even right at any moment. A constant rate has no memory. But storms in Valencia have a season. Ask on 1 September, and the season is about to start. Ask on 1 December, and it's over. **One number can't be right for both.**

What we want is a function: today's date goes in, the mean wait comes out. In engineering it's called the *mean residual life*. There it's about a pump: it has run for ten years, how many more are left?

### Running example: storms in València

The 226 storms from [15.2](#xev-seasonal-poisson), 1938 to 2025. A storm is one or more days in a row with 30 mm or more, and it counts on its first day. We take the rate from that page too: three waves that go around the year, with the peak on 6 October. Here's the mean wait that follows from it:

::::{figure}
:label: fig-xev-waiting-wait

:::{anywidget} figures/waiting.mjs
:css: figures/start.css

{
  "figure": "wait",
  "alt": "The mean wait for the next storm against today's date. It's about 175 days at the end of January, stays near 165 until June, falls to 96 days in early September, and climbs again to 164 in December. A dashed line at 142 days is the constant rate. The rate of the storms is drawn small at the bottom, with its peak in October"
}
:::

Touch a date. At the bottom you see how often storms come.
::::

(xev-waiting-idea)=
## The idea

**ELI5: the ice cream van.** The van comes more often in summer. In March your mum says "you'll have to wait a long time". In late May she says "soon", though the van still hardly ever comes. She isn't looking at today, she's looking at the days ahead. And on the last hot day of September the van has just come by three times this week, but now you'll wait until next year.

That's the whole point. **The rate says how it is now. The wait says what's coming.**

:::{prf:algorithm} The mean wait from today
:label: xev-waiting-alg

**Input:** a rate that repeats every year, and today's date.

1. Find the chance that nothing comes until each later day ([Step 1](#xev-waiting-step-1)).
2. Add up these chances. That's the mean wait ([Step 2](#xev-waiting-step-2)).
3. Look at the whole law, because the mean can fall where nothing happens ([Step 3](#xev-waiting-step-3)).

**Output:** a mean wait for each date, with its law.
:::

(xev-waiting-model)=
## The model

(xev-waiting-step-1)=
### Step 1: Nothing yet

The storms follow a Poisson process with a rate $\lambda(t)$, as in [15.2](#xev-seasonal-poisson). Today is $t$. The chance that no storm comes in the next $w$ days is

$$
S_t(w) = \exp\left(-\int_t^{t+w} \lambda(r)\, \mathrm{d}r\right)
$$ (xev-waiting-eq-none)

The integral is the number of storms that you expect in these days. In September it grows fast, in June slowly.

:::{prf:assumption} The past doesn't matter
:label: xev-waiting-a1
:enumerator: A1

Only the date counts. It makes no difference whether the last storm was yesterday or half a year ago.
:::

(xev-waiting-step-2)=
### Step 2: Add it up

The mean of a wait is the area under this curve. That's true for any wait:

$$
m(t) = \int_0^\infty S_t(w)\, \mathrm{d}w
$$ (xev-waiting-eq-mean)

It looks as if you'd have to integrate for many years. You don't. After one year the season starts again, and the only difference is that you've already waited for a year without a storm. This has the chance $e^{-\Lambda_1}$, where $\Lambda_1$ is the number of storms in a year. So every year has the same shape, smaller by the same factor, and you can add them all up:

$$
m(t) = \frac{1}{1 - e^{-\Lambda_1}} \int_0^{1\,\text{year}} S_t(w)\, \mathrm{d}w
$$ (xev-waiting-eq-year)

With 2.6 storms a year the factor in front is 1.08. So one year in thirteen has no storm at all.

Now, why is the wait shortest *before* the peak? Move on by one day. If no storm comes, you've waited one day less. If one comes, you start again with a full wait of $m$. Together:

$$
\frac{\mathrm{d}m}{\mathrm{d}t} = \lambda(t)\, m(t) - 1
$$ (xev-waiting-eq-slope)

At the shortest wait the slope is zero, so there $m = 1 / \lambda$. While the rate still rises, $1/\lambda$ keeps falling, and it meets the curve of $m$ on its way down. It's like the ocean and the sun: the sea is warmest in late summer and not at the solstice, since it adds up what came before. Here it's the other way round. **The wait adds up what's still to come, so it's early and not late.** It's shortest on 7 September, and the rate peaks on 6 October.

| Date | Mean wait | 90 % range of the rate |
|---|--:|--:|
| 1 February | 175 days | 155 to 195 |
| 1 May | 163 days | 146 to 182 |
| 1 August | 115 days | 101 to 131 |
| **1 September** | **97 days** | **83 to 114** |
| 1 October | 108 days | 92 to 128 |
| 1 December | 164 days | 144 to 186 |

The range comes from the rate, which we only know from 226 storms. It says how well we know the *mean*. A single wait is much more uncertain.

:::{dropdown} Code: the mean wait with pyrox-xtreme

The rate here is written down with rounded numbers, so you can run it without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.primitives import ipp_mean_residual_life

jax.config.update("jax_enable_x64", True)

# the season of 15.2: a constant, and three waves. Times in years, storms a year
beta = jnp.array([0.729, 0.532, -0.395, -0.559, -0.261, 0.222, 0.228])


def log_rate(t):
    turns = 2 * jnp.pi * jnp.arange(1, 4) * jnp.asarray(t)[..., None]
    pairs = jnp.stack([jnp.cos(turns), jnp.sin(turns)], -1).reshape(*jnp.shape(t), 6)
    return beta[0] + pairs @ beta[1:]


# any date of the year, and any rate
dates = {"1 February": 31, "1 May": 120, "1 September": 243, "1 December": 334}
today = jnp.array(list(dates.values())) / 365
wait = 365 * ipp_mean_residual_life(today, log_rate)

# the same with one year and the factor in front
steps = 20_000
w = (jnp.arange(steps) + 0.5) / steps
for name, t, m in zip(dates, today, wait):
    expected = jnp.cumsum(jnp.exp(log_rate(t + w))) / steps
    short = 365 * jnp.exp(-expected).mean() / (1 - jnp.exp(-expected[-1]))
    print(f"{name}: {m:.0f} days, and by one year {short:.0f}")

grid = jnp.arange(365) / 365
m = 365 * ipp_mean_residual_life(grid, log_rate)
print("shortest on day", int(m.argmin()), "of the year, the rate peaks on day", int(log_rate(grid).argmax()))
```
:::

(xev-waiting-step-3)=
### Step 3: Don't trust a mean alone

::::{figure}
:label: fig-xev-waiting-law

:::{anywidget} figures/waiting.mjs
:css: figures/start.css

{
  "figure": "law",
  "alt": "Bars with the chance of each wait, in steps of 15 days. From 1 September most of it lies in the first 90 days, then the bars get small, and a second hump follows after a year. The median is at 46 days and the mean at 97. In spring the law is broad, with its hump in autumn"
}
:::

Move the date through the year and watch the hump walk towards you.
::::

On 1 September the mean is 97 days, but half of the waits are over after 46. By our rate, one in 13 takes more than a year. Mostly the storm comes this autumn, and if not, you may well wait until the next one. **97 days from now is early December, and that's nobody's best guess.** The mean is right on average over many years. For this year, say the median and a range.

(xev-waiting-test)=
## Does it hold?

### Against 88 years

This you can check without any model. Take every 1 September since 1938, count the days until the next storm, and take the mean. Then do it for every fifth day of the year:

::::{figure}
:label: fig-xev-waiting-record

:::{anywidget} figures/waiting.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots for the mean of the real waits from each date, below the curve of the rate for most of the year, by 10 to 25 days, and lowest at the end of August at 74. A grey band shows where nine in ten made records are. Most dots are inside it, some are just below"
}
:::

The band is from 400 made records, each with its own fit.
::::

The shape is right, with the lowest point at the same place. But the dots are lower than the curve on most dates. From 1 September the real mean was 71 days and not 97. Is that a problem? 17 of the 73 dates are outside the band, and you'd expect about 7. But the dates aren't independent: a long wait counts for all the dates that it covers. **In 32 % of the made records some date is as far off as our worst one.** So a single date can be chance.

But look at all of them together. 71 of the 73 dots are too low, by 14 days on average. Only 7 % of the made records are as low as that. The gaps between storms are more even than they should be. Their spread is 0.94 of their mean, and in the made records it's 0.93 to 1.14. And only 16 of the 88 autumns, from September to December, had no storm, where 20 would be usual (14 to 26). Waits of more than a year from 1 September came once in 88 years, and the rate expects seven (3 to 11). I picked this date because it's the interesting one, so don't make too much of that.

These aren't four proofs, since even gaps make all of them. And a bit of it is our own definition: two storms can't start on neighbouring days. **So it's borderline, and it points to one side: the storms may be a bit more regular than a Poisson process.**

### Does it help on new years?

Fit the rate to the years before 1982. Then ask on the first day of each month from 1982 on, 528 times, how long it'll take. We score the whole law and not just its mean, with the CRPS [@gneiting2007strictly]. It's in days, like an absolute error, and smaller is better:

| | With the season | Constant rate |
|---|--:|--:|
| January to June | 63.0 | 63.8 |
| **July to October** | **48.4** | **54.9** |
| November and December | 74.8 | 72.2 |
| all | 60.1 | 62.2 |

It helps when the season is ahead of you, on 1 September by a quarter. In November and December it's a bit worse. How sure is that? Draw the 44 years again, many times. From July to October the gain is 6.5 days (1.4 to 11.2), so that's real. In November and December it's −2.5 (−7.1 to 2.4), and that could be nothing. **Overall it's 2 days, or 3 %, and that could be nothing too (−0.7 to 5.1).** A single wait is very random, whatever you know about the date.

### When can I forget the season?

::::{figure}
:label: fig-xev-waiting-rarer

:::{anywidget} figures/waiting.mjs
:css: figures/start.css

{
  "figure": "rarer",
  "alt": "The mean wait as a multiple of the usual one, for each date. With 2.5 storms a year it goes from 0.7 to 1.2. With one in ten years the line is flat at one. With 30 a year it follows the dashed line of one over today's rate, from 0.4 to several times the usual wait"
}
:::

The same season, but more or fewer storms. Move the slider to both ends.
::::

| Storms with at least | In 88 years | Usual wait | Shortest | Longest |
|---|--:|--:|--:|--:|
| 30 mm | 226 | 142 days | 96 | 175 |
| 50 mm | 98 | 328 days | 275 | 361 |
| 75 mm | 43 | 747 days | 691 | 780 |
| 100 mm | 25 | 1,285 days | 1,227 | 1,317 |

(We only change how many storms there are here and keep the season.) The wait always moves by about 80 or 90 days, however rare the storm is. The date shifts *when in the year* it comes, and it can't shift more than that. **For a common event this is most of the wait. For a rare one it's nothing.** So for a return period of 50 years "once in 50 years" is fine on any date. For something that comes twice a year it isn't.

The other end is just as simple. If storms came every week, you'd never look further ahead than a few days. Then the mean wait is one over the rate of today.

### The average wait isn't the average gap

One more thing, because it confuses everybody once. The average gap between storms is 142 days. Right after a storm, that's also the mean wait by our rate. But if you take the mean wait of all 365 dates, you get 147.

A date that you pick at random falls more often into a long gap, just because it's longer. On the other hand, a part of that gap is already over. With a constant rate the two cancel, and both numbers are 142. A season makes the gaps more uneven, so the long ones win a little. In the record it's the other way round: 133 days from a random date, and 141 from storm to storm. The real gaps are more even than our rate says. **"From today" and "from the last storm" are two different questions.**

(xev-waiting-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-waiting-a1), only the date counts | a storm brings the next one | short waits after a storm, long ones otherwise | the history belongs into the rate, as in [16.4](#xev-drivers) |
| | the ground or a fault needs time to load | waits get shorter with the time since the last | a renewal process, [15.5](#xev-renewal) |
| the season repeats | a trend | waits that drift over the decades | the integral over many years, without the shortcut |
| the integral ends | the rate falls to zero for good | an infinite mean | say the chance that nothing comes at all |

(xev-waiting-which)=
## Which one to use

| You have | Use |
|---|---|
| a rate that never changes | one over the rate, on any date |
| a season, and events several times a year | the mean wait of the date, with its law |
| a season, and events every few years or less | one over the rate of the whole year |
| a question about this year | the median and a range |

If you remember one thing: **the wait doesn't ask how busy it is now. It asks how busy it'll be until something comes.**

(xev-waiting-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$ | today | $\mathbb{R}$ | days |
| $w$ | how long you wait | $\mathbb{R}_{\geq 0}$ | days |
| $\lambda(t)$ | the rate of storms | $\mathbb{R}_{>0}$ | 1/day |
| $S_t(w)$ | the chance that nothing comes within $w$ days from $t$ | $[0, 1]$ | — |
| $m(t)$ | the mean wait from $t$, the mean residual life | $\mathbb{R}_{>0}$ | days |
| $\Lambda_1$ | storms in a year | $\mathbb{R}_{>0}$ | — |

The rate is the exponential of a constant and three waves, with the priors of [15.2](#xev-seasonal-poisson). The CRPS is the integral of the squared distance between the law of the wait and a step at the wait that came.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-checked-events/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-checked-events). The rain is from NOAA's GHCN-Daily [@menne2012].
