---
title: "15.4 · Sampling by inversion and by thinning"
subtitle: "Extremes and events · events in time"
short_title: "15.4 Sampling"
description: "How do you make storms from a rate that changes with the season? Throw points on the clock and read them back, or throw too many and keep some. Both are exact, and with made storms you can answer questions that have no formula, like the chance of two storms in one week."
label: "xev-poisson-sampling"
date: "2026-12-30"
keywords: ["sampling", "simulation", "inversion", "thinning", "Lewis and Shedler", "inhomogeneous Poisson process", "Monte Carlo", "cumulative intensity", "heavy rain", "Valencia", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

In [15.2](#xev-seasonal-poisson) we fitted a rate to the storms of Valencia. It tells you the chance of a storm in October. But what's the chance of *two* storms in the same week, somewhere in the year? There's no simple formula for that. So we make 200,000 years of storms and count. There are two ways to do it. With **inversion** you throw points on the clock of the season and read them back on the calendar. With **thinning** you throw too many storms and keep some of them. Both are exact, and both are a few lines of code. And the answer: two storms in a week come in 15 % of the years. The record has 19 %, well within luck, and a constant rate says 11 %.

+++

(xev-poisson-sampling-problem)=
## The problem

A drain is blocked after a storm, and it takes a week to clean it. How often does the next storm arrive before that? The rate alone doesn't say. You'd have to go over all the pairs of dates in the year, with a different rate at each.

If you had thousands of years of rain, you'd simply count. We have 88. But we also have a rate that describes them well, and from a rate you can make as many years as you like. It's what a weather generator does, or an ensemble: **you don't derive the answer, you make the world many times and look.**

For a constant rate it's easy, and we did it in [15.1](#xev-homogeneous-poisson). Here the rate in October is 14 times that of July. **How do you make events that follow a rate like this one?**

### Running example: the seasonal rate of Valencia

It's the fit of [15.2](#xev-seasonal-poisson-step-2): three waves around the year, 2.57 storms a year, a peak of 6.9 storms a year in early October, and 0.5 in July. A storm is a day with 30 mm of rain or more.

(xev-poisson-sampling-idea)=
## The idea

**ELI5: rain on a roof.** You want raindrops that follow a pattern on the ground, many on the grass and few on the path. You can do it in two ways. Print the pattern on a rubber sheet and pull it until the rain falls evenly on it. Then let go, and the drops move together where the sheet shrinks. That's inversion. Or let it rain evenly, and hold a cloth over the ground with more holes in some places than in others. That's thinning.

:::{prf:algorithm} Making events from a rate
:label: xev-poisson-sampling-alg

**Input:** a rate $\lambda(t)$ on a window from $0$ to $\tau$.

*By inversion* ([Step 1](#xev-poisson-sampling-step-1)):

1. Add up the rate to get the clock $\Lambda(t)$.
2. Draw the number of events from a Poisson law with mean $\Lambda(\tau)$.
3. Throw them evenly on the clock, and read each one back as a time.

*By thinning* ([Step 2](#xev-poisson-sampling-step-2)):

1. Choose a ceiling $\bar\lambda$ that the rate never crosses.
2. Make events at the constant rate $\bar\lambda$.
3. Keep an event at $t$ with the probability $\lambda(t) / \bar\lambda$.

**Output:** the times of the events.
:::

(xev-poisson-sampling-model)=
## Two ways to make storms

(xev-poisson-sampling-step-1)=
### Step 1: Inversion, or throwing points on the clock

In [15.2](#xev-seasonal-poisson-step-4) the clock of the season showed how many storms to expect since 1 January:

$$
\Lambda(t) = \int_0^t \lambda(s) \, \mathrm{d}s
$$ (xev-poisson-sampling-eq-clock)

On this clock the storms had no season. They were spread evenly. So we go the other way. We throw points evenly on the clock, and turn them into dates:

$$
\begin{aligned}
K &\sim \mathrm{Poisson}(\Lambda(\tau)) \\
u_k &\sim \mathrm{Uniform}(0, \Lambda(\tau)) \\
t_k &= \Lambda^{-1}(u_k)
\end{aligned}
$$ (xev-poisson-sampling-eq-inversion)

It's the trick you know from drawing a normal number with a uniform one and the inverse of its cumulative distribution. Here it's done for a whole set of points.

::::{figure}
:label: fig-xev-poisson-sampling-inversion

:::{anywidget} figures/poisson_sampling.mjs
:css: figures/start.css

{
  "figure": "inversion",
  "alt": "The clock of the season, a curve from 0 on 1 January to 2.6 storms on 31 December, flat in summer and steep in autumn. Three points on the side axis go across to the curve and down to the calendar, where they become 2 February, 25 September and 14 November. A button makes another year, and another one makes 88 years: their ticks are even along the side and crowded in autumn along the bottom"
}
:::

Make another year, or 88 of them at once.
::::

The curve is steep in autumn, so a large part of the clock leads to September and October. That's all there is to it.

**What does it need?** The clock, and its inverse. For most rates neither has a formula. But the clock always goes up, so a table is enough. We add up the rate day by day, and to go back we look up the value between two rows, with `jnp.interp`.

(xev-poisson-sampling-step-2)=
### Step 2: Thinning, or throwing too many

Now without a clock [@lewis1979]. Put a flat ceiling $\bar\lambda$ above the rate and throw darts evenly at the area below it. Keep the darts that land under the curve:

::::{figure}
:label: fig-xev-poisson-sampling-darts

:::{anywidget} figures/poisson_sampling.mjs
:css: figures/start.css

{
  "figure": "darts",
  "alt": "The seasonal rate as a curve with its peak of 6.9 in early October, and a flat ceiling at 7.2 above it. Between them and the bottom are 643 darts: 226 lie under the curve and are kept, the others are thrown away. A slider moves the ceiling. Higher up more darts are wasted. Below 6.9 the top of the peak is cut off and storms are missing"
}
:::

Move the ceiling up, then move it down below the peak.
::::

At the date $t$ there's a column of height $\bar\lambda$, and the part under the curve is $\lambda(t)$. So a dart in it survives with the probability

$$
p(t) = \frac{\lambda(t)}{\bar\lambda}
$$ (xev-poisson-sampling-eq-keep)

and what's left has the rate $\bar\lambda \cdot p(t) = \lambda(t)$. You don't need the integral, or an inverse. You only need the rate at the darts.

**What does it cost?** The darts that you throw away. The share that you keep is the area under the curve over the area under the ceiling:

| Ceiling, storms a year | Kept |
|---|--:|
| 7.2, just above the peak | 36 % |
| 20, to be on the safe side | 13 % |
| one for each month | 81 % |

A high ceiling is slow, but still right. A ceiling that's too low is fast and wrong.

:::{prf:assumption} The ceiling is above the rate
:label: xev-poisson-sampling-a1
:enumerator: A1

$\lambda(t) \le \bar\lambda$ everywhere in the window.
:::

:::{dropdown} Code: both samplers, and the week with two storms

```python
import jax
import jax.numpy as jnp
from pyrox_xtreme.point_processes.primitives import ipp_sample_inversion, ipp_sample_thinning

jax.config.update("jax_enable_x64", True)

# the seasonal rate of 15.2: a level and three waves around the year
beta = jnp.array([0.7293, 0.532, -0.395, -0.5586, -0.2611, 0.2219, 0.2285])


def log_rate(t):
    turns = 2 * jnp.pi * jnp.arange(1, 4) * jnp.asarray(t)[..., None]
    return beta[0] + jnp.cos(turns) @ beta[1::2] + jnp.sin(turns) @ beta[2::2]


days = jnp.linspace(0, 1, 366)
middle = (days[1:] + days[:-1]) / 2
clock = jnp.append(0.0, jnp.cumsum(jnp.exp(log_rate(middle)) / 365))


def inversion(key):
    return ipp_sample_inversion(key, lambda y: jnp.interp(y, clock, days), clock[-1], max_events=40)


def thinning(key):
    ceiling = 1.05 * jnp.exp(log_rate(days)).max()
    return ipp_sample_thinning(key, log_rate, 1.0, ceiling, max_candidates=80)


keys = jax.random.split(jax.random.PRNGKey(0), 200_000)
for sampler in (inversion, thinning):
    times, mask, _ = jax.lax.map(sampler, keys, batch_size=10_000)
    october = (mask & (times >= 273 / 365) & (times < 304 / 365)).sum(1)
    gaps = jnp.where(mask[:, 1:], jnp.diff(times, axis=1), jnp.inf).min(1) * 365
    print(sampler.__name__, "storms a year:", mask.sum(1).mean(), "in October:", october.mean())
    print("   two storms within a week:", (gaps <= 7).mean())
```

Both give back a *padded* list. JAX wants the same length for every year, so each has room for 40 storms, or 80 darts, and `mask` says which ones count. The third output is the number that was drawn before it was cut to that room. If it's ever larger than the room, storms were lost.
:::

(xev-poisson-sampling-step-3)=
### Step 3: Are the made storms right?

A sampler that's a bit wrong looks fine. So we check it against something we know. The rate says how many storms to expect in each month, and with 200,000 years we can see an error of one percent:

::::{figure}
:label: fig-xev-poisson-sampling-months

:::{anywidget} figures/poisson_sampling.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "Bars with the made storms of each month, and a dark mark on each for what the rate expects, from 0.05 in July to 0.54 in October. With inversion and with thinning all bars end at their marks. With a ceiling at 5 storms a year October is 21 percent too low and September 10 percent. With a clock of only four steps July has two and a half times too many and September less than a third"
}
:::

Two samplers that work, and two that don't. The dark marks are the truth.
::::

- **A low ceiling.** With 5 storms a year instead of 7.2, October loses 21 % of its storms. The other months are fine, and the whole year is only 6 % short. **No error message tells you**, because the package can't know the peak of your rate.
- **A coarse clock.** With one step for each quarter of the year, the season is a staircase, and July gets 157 % too many. With a step a day you'd see nothing.

So for thinning, look at the maximum of the rate on a fine grid and add a margin. For inversion, take steps that are short next to the fastest change of the rate.

(xev-poisson-sampling-use)=
## What it's good for

### Questions without a formula

Back to the drain. For each made year we take the shortest time between two storms and count how often it's at most $d$ days.

::::{figure}
:label: fig-xev-poisson-sampling-close

:::{anywidget} figures/poisson_sampling.mjs
:css: figures/start.css

{
  "figure": "close",
  "alt": "The share of the years with two storms at most so many days apart, from 0 to 60 days. The seasonal rate rises to 15 percent at 7 days, 39 percent at 30 and 52 percent at 60. The constant rate stays below it, with 11 percent at 7 days. The dots of the record are above the curve for short times and close to it after a month, always inside the band"
}
:::

How often two storms come close together. Point at a number of days.
::::

| Two storms of a year within | 3 days | 7 days | 14 days | 30 days |
|---|--:|--:|--:|--:|
| seasonal rate | 7 % | 15 % | 25 % | 39 % |
| constant rate | 5 % | 11 % | 20 % | 33 % |
| the record, 88 years | 11 % | 19 % | 30 % | 40 % |
| usual for 88 years | 3 to 13 % | 9 to 22 % | 18 to 33 % | 31 to 48 % |

**A season alone brings events closer together.** Nothing in this model lets one storm bring the next. They meet more often than with a constant rate because they share the same few months. The record is a bit above the curve for short times. That could be a storm that comes back after a quiet day, but with 88 years it could also be luck.

And three storms or more in one October? The seasonal rate says 1.7 % of the years, one in 58. The constant rate says 0.13 %, one in 750. It happened 3 times in 88 years.

:::{aside}
**The rate isn't known exactly.** For each made year we first draw a rate from the posterior of [15.2](#xev-seasonal-poisson-step-2), and then the storms from that rate. Here it hardly matters: with the best rate alone the week has 14.9 % too. With a shorter record it would.
:::

### Can you tell which one is real?

Another use is to look at your model. If its records don't look like yours, it's missing something:

::::{figure}
:label: fig-xev-poisson-sampling-lineup

:::{anywidget} figures/poisson_sampling.mjs
:css: figures/start.css

{
  "figure": "lineup",
  "alt": "Four boxes, A to D, each with 88 rows for the years and dots for the storms of each year. All four are dense in autumn and thin in summer, and look much alike. One of them is the record of Valencia. After a tap on a box, the real one gets a frame"
}
:::

One of the four is Valencia. Tap the one you think it is.
::::

If you can't find it, that's good news for the rate. [Tutorial 18.1](#xev-rescaling) turns this game into tests.

### How many years do you have to make?

The answer from $M$ made years has an error of its own. It goes down with the root of $M$:

| Made years | Error of the 15 % |
|--:|--:|
| 100 | 3.5 points |
| 1,000 | 1.1 points |
| 10,000 | 0.4 points |

That's only the error of counting. **More made years don't make the rate any better.** That still rests on 226 storms.

### Clouds are a sampler too

Thinning is also something that happens to your data. Say a satellite sees only half of the storms from September to November, because of clouds. Each storm is kept or lost by chance, so what you see is a Poisson process again, with the rate

$$
\lambda_{\text{seen}}(t) = p(t) \, \lambda(t)
$$ (xev-poisson-sampling-eq-seen)

In the made years that's 1.94 storms instead of 2.57, and the variance of the yearly counts is still 1.00 times their mean. Nothing in the counts gives the clouds away. **From the record alone you only ever learn the product.** To take it apart you need to know $p(t)$ from somewhere else, like the hours of clear sky.

(xev-poisson-sampling-breaks)=
## When it breaks

| What goes wrong | What you see | Then |
|---|---|---|
| the ceiling is below the rate ([A1](#xev-poisson-sampling-a1)) | too few events at the peak, and no error | check the maximum of the rate on a fine grid |
| the ceiling is far above the rate | nearly all darts are thrown away | a ceiling for each month, or inversion |
| the clock has long steps | events in the wrong month | shorter steps |
| the padded list is too short | the busiest years are cut | compare the drawn number with the room |
| events bring other events | the made ones never come in bursts | thinning still works, with the rate after each event: [self-exciting events](#xev-ch16) |

The last line is why thinning is the more general one. If the rate depends on what has happened so far, there's no clock to draw up front. But you can still take one candidate after the other, and ask at each one how high the rate is now. [16.1](#xev-hawkes-step-2) has the code.

(xev-poisson-sampling-which)=
## Which one to use

| You have | Use |
|---|---|
| a rate in time that you can add up | inversion: nothing is wasted, and there's no ceiling to get wrong |
| a rate with a high, narrow peak | inversion, with short steps at the peak |
| a rate on a map, or in space and time | thinning. A clock needs a line |
| a rate that depends on earlier events | thinning, one event at a time |
| a known chance of missing an event | thinning, as a model of the instrument |

If you remember one thing: **inversion bends the time, thinning throws events away, and both give you the same storms.**

Next is [renewal](#xev-renewal): gaps that aren't exponential.

(xev-poisson-sampling-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda(t)$ | the rate at the time $t$ | $\mathbb{R}_{>0}$ | storms per year |
| $\Lambda(t)$ | the clock: storms expected since the start | $\mathbb{R}_{\ge 0}$ | storms |
| $\tau$ | length of the window, here one year | $\mathbb{R}_{>0}$ | years |
| $K$ | number of events | $\mathbb{N}$ | — |
| $u_k$ | a point on the clock | $\mathbb{R}_{\ge 0}$ | storms |
| $t_k$ | the time of an event | $[0, \tau]$ | years |
| $\bar\lambda$ | the ceiling | $\mathbb{R}_{>0}$ | storms per year |
| $p(t)$ | the chance to keep an event at $t$ | $[0, 1]$ | — |
| $M$ | number of made years | $\mathbb{N}$ | — |

The error of a share is the root of the mean squared difference to the share in 200,000 years.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-made-storms/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-made-storms). Source of the rain: NOAA, GHCN-Daily [@menne2012].
