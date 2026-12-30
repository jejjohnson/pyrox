---
title: "10.3 · Filtering return levels as years arrive"
subtitle: "Extremes and events · state-space extremes"
short_title: "10.3 Filtering return levels"
description: "Every fit so far looked back from the end of the record. Here the years arrive one by one, and we say what the 100-year level is before we see the next one. A bank of small filters does it, with two numbers each and no refitting. We look at what a single hot summer does to the level, at the difference between what we knew then and what we know now, and at whether 67 forecasts were any good."
label: "xev-filtering"
date: "2026-12-30"
keywords: ["extreme values", "return level", "filtering", "smoothing", "Kalman filter", "assumed density filter", "data assimilation", "online update", "forecast verification", "non-stationary GEV", "random walk", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

A return level is usually computed once, from a record that's complete. But the years go on, and the person who has to build something needs the number that was known *then*. With the random walk of 10.1 we can update instead of refit: one year passes, the location may have moved, a new maximum comes in, and Bayes' rule does the rest. For Seville the 100-year level was 47.0 °C at the end of 1960, with a range of eight degrees, and it's 47.1 °C now, with a range of three. In between, one summer did more than all others: 46.6 °C in 1995 lifted it by 1.1 °C overnight. Forecasts made for each year from 1960 to 2026, before it came, hold up at the hot end: 8 of 67 years passed the height that one in ten should pass, and one passed the height for one in a hundred. The middle runs a bit behind the warming.

+++

(xev-filtering-problem)=
## The problem

In [10.1](#xev-random-walk) we had 72 years and asked where the location was in each of them. The answer for 1980 knew about 1995 and 2022. That's fine for a climatologist. It's useless for the engineer who had to size a transformer in 1980.

You know this from the ocean. A reanalysis uses the data before *and* after each day, and it gives the best map of the past. A forecast uses only what came before. If you want to know how good your forecasts are, you can't test the reanalysis.

**What did the record say about the 100-year level in each year, and how does one new summer change it?**

### Running example: The hottest day of the year in Seville

The yearly maxima at the airport again, but now they come in one after the other, and we go on to 2026: 76 years.

(xev-filtering-idea)=
## The idea

**ELI5: the boat again.** In 10.1 a boat drifted in the dark, and once a year a stone splashed somewhere around it. This time you're on the pier with a pencil and a map. You draw a circle where you think the boat is. A year passes, the boat may have drifted, so you make the circle a bit larger. Then you hear a splash, and you move the circle a bit towards it. That's all, every year. You never need the old splashes again, because the circle has them in it.

Making it larger is the *forecast*, moving it is the *update*, and the two together are a *filter*.

:::{prf:algorithm} A return level that's updated every year
:label: xev-filtering-alg

**Input:** yearly maxima, one at a time.

1. **Forecast.** Let the location walk for one year ([Step 1](#xev-filtering-step-1)).
2. **Update.** Take the new maximum, and correct the belief ([Step 2](#xev-filtering-step-2)).
3. Do this for many settings side by side, and weigh them by how well they forecast ([Step 3](#xev-filtering-step-3)).
4. Read the return level of this year ([Step 4](#xev-filtering-step-4)). Go to 1.

**Output:** after each year, the return level that was known at that time, and the law of the next maximum.
:::

(xev-filtering-model)=
## The model, piece by piece

(xev-filtering-step-1)=
### Step 1: A year passes

The model is the one of 10.1, nothing new:

:::{prf:assumption} A location that walks, under a GEV
:label: xev-filtering-a1
:enumerator: A1

$$
\begin{aligned}
\eta_t &= \eta_{t-1} + \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, s^2) \\
y_t &\sim \text{GEV}(\eta_t, \sigma, \xi)
\end{aligned}
$$

The step size $s$, the scale $\sigma$ and the shape $\xi$ are the same in all years, but we don't know them.
:::

:::{prf:assumption} Two numbers are enough
:label: xev-filtering-a2
:enumerator: A2

For given $s$, $\sigma$ and $\xi$, what we know about the location after each year is a Gaussian, $\eta_t \sim \mathcal{N}(m_t, v_t)$.
:::

The first one gives us the forecast. If we believed $\mathcal{N}(m, v)$ at the end of last year, then for this year we believe

$$
\eta_t \sim \mathcal{N}(m,\ v + s^2)
$$

The middle stays, and the range opens a bit. In a weather model this step would be the expensive one. Here it's one addition.

(xev-filtering-step-2)=
### Step 2: The hottest day arrives

Uses [Step 1](#xev-filtering-step-1).

Now multiply that belief by the GEV of the new maximum, and you have the belief after the year. With a Gaussian likelihood this would be the Kalman filter. With a GEV the product isn't a Gaussian, so we compute its mean and its variance on 41 points, and go on with the Gaussian that has both. It's what [10.2](#xev-markov-gp) did for one month, only that we never come back to correct it. (The books call it *assumed density filtering*. It's the first round of expectation propagation.)

::::{figure}
:label: fig-xev-filtering-step

:::{anywidget} figures/filtering.mjs
:css: figures/start.css

{
  "figure": "step",
  "alt": "The belief in the location before and after one year, with the likelihood of that year's maximum. For 1995, with 46.6 degrees, the belief moves up by a quarter of a degree and gets wider"
}
:::

One year of the filter, with all settings averaged. Pick another year.
::::

Look at 1995. The maximum is 4.9 °C above the location, and the belief moves by 0.25 °C. The filter doesn't trust a single summer, and it's right: a maximum scatters by 1.7 °C around the climate, and 4.9 °C is far, but it can happen.

But there's something odd. After 1995 the belief is *wider* than before. In a Kalman filter that can't happen, there every reading makes you surer. And for one choice of the settings it doesn't happen here either. But this figure is an average over many settings, and after 1995 they no longer agree. If the climate walks fast, it just moved by a lot, and if it walks slowly, it hardly did. So we need the next step.

(xev-filtering-step-3)=
### Step 3: A bank of filters

Uses [Step 1](#xev-filtering-step-1) and [Step 2](#xev-filtering-step-2).

We don't know the step size, the scale and the shape. So we run a filter for each combination of them, 15 × 14 × 19 = 3,990 filters. Each one carries three numbers: a mean, a variance, and its score. The score is the sum of its log forecasts,

$$
S_t = S_{t-1} + \log p(y_t \mid y_{1:t-1}, s, \sigma, \xi)
$$

and the weight of a filter is proportional to $\exp(S_t)$, with the prior as $S_0$. A filter that keeps being surprised fades away. The priors are those of [10.1](#xev-random-walk-step-2), which like small steps.

It's an ensemble whose members don't differ in the state of the ocean, but in the physics.

:::{dropdown} Code: a bank of filters for the 100-year level, with JAX and pyrox-xtreme

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2026, °C. Source: AEMET, and NOAA for June 1965 and from 2023
y = np.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0, 39.8,
    42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8, 40.4, 42.6,
    44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3, 42.6, 43.6, 42.9,
    41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8, 43.7, 42.2, 44.9, 44.0,
])  # fmt: skip

# the bank: a filter for each step size, scale and shape
steps, scales, shapes = np.geomspace(0.02, 1.2, 15), np.geomspace(1.0, 2.8, 14), np.linspace(-0.6, 0.3, 19)
step, scale, shape = (jnp.asarray(v.ravel()) for v in np.meshgrid(steps, scales, shapes, indexing="ij"))
prior = -9.2 * step + jnp.log(step)  # small steps: above 0.5 °C a year with a chance of 1 %
prior += -0.5 * (scale / 5) ** 2 + jnp.log(scale) - 0.5 * (shape / 0.2) ** 2
up = gev_return_level(100.0, 0.0, scale, shape)  # how far the 100-year level is above the location
nodes = jnp.linspace(-5, 5, 41)
shares = jax.nn.log_softmax(-0.5 * nodes**2)


@jax.jit
def forecast(mean, var):
    """A year passes: the location may have walked."""
    return mean, var + step**2


@jax.jit
def update(mean, var, score, y):
    """The hottest day of the year arrives."""
    places = mean[:, None] + jnp.sqrt(var)[:, None] * nodes
    logs = shares + gev_log_prob(y, places, scale[:, None], shape[:, None])
    total = jax.nn.logsumexp(logs, axis=1)  # log p(this year | the years before)
    w = jnp.where(jnp.isfinite(total)[:, None], jnp.exp(logs - total[:, None]), jnp.exp(shares))
    mean = (w * places).sum(1)
    return mean, (w * (places - mean[:, None]) ** 2).sum(1), score + total


@jax.jit
def level(mean, var, score):
    """The 100-year level, with every filter weighed by how well it did: median and 90 %."""
    axis = jnp.arange(38.0, 70.0, 0.02)
    below = norm.cdf((axis[:, None] - mean - up) / jnp.sqrt(var)) @ jax.nn.softmax(score)
    return jnp.interp(jnp.array([0.5, 0.05, 0.95]), below, axis)


mean, var, score = jnp.full(len(step), 40.0), jnp.full(len(step), 25.0), prior
for t, top in enumerate(y):
    if t:
        mean, var = forecast(mean, var)
    mean, var, score = update(mean, var, score, top)
    if 1951 + t in (1960, 1980, 1994, 1995, 2010, 2026):
        middle, low, high = level(mean, var, score)
        print(f"{1951 + t}: {top} °C came, 100-year level {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

(The numbers below are from a slightly different set of step sizes, which has zero in it. So this code may be off by 0.1 °C.)

There's no sampler and no refit in it. A new year costs 3,990 sums over 41 points, however long the record is. For a station that's a detail. For all cells of a reanalysis, updated every year, it isn't.

(xev-filtering-step-4)=
### Step 4: The return level, year by year

Uses [Step 3](#xev-filtering-step-3).

Each filter has its own 100-year level: its location plus a fixed distance that comes from its scale and its shape. We mix them with their weights.

::::{figure}
:label: fig-xev-filtering-arrive

:::{anywidget} figures/filtering.mjs
:css: figures/start.css

{
  "figure": "arrive",
  "alt": "The 100-year level of Seville as it was known at the end of each year. In 1951 it is 50 degrees with a range from 45 to 61, and it falls to 46 by 1994 with a range from 45 to 48. The range of the coming year is drawn beside it, and in 1995 the maximum of 46.6 lies above it"
}
:::

Stand at the end of a year, or let the years arrive.
::::

| At the end of | Location | 100-year level |
|---|--:|--:|
| 1960 | 41.4 °C (40.6 to 42.3) | 47.0 °C (44.6 to 52.9) |
| 1980 | 41.2 °C (40.4 to 41.9) | 46.2 °C (44.9 to 49.6) |
| 1994 | 41.7 °C (41.1 to 42.5) | 45.9 °C (45.0 to 48.0) |
| 1995 | 41.9 °C (41.2 to 43.4) | 47.0 °C (45.9 to 49.4) |
| 2010 | 41.6 °C (41.1 to 42.3) | 46.6 °C (45.7 to 48.5) |
| 2026 | 42.4 °C (41.7 to 43.5) | 47.1 °C (46.1 to 48.9) |

The level is lower in 1994 than in 1960, and that isn't cooling, since the location went up by 0.2 °C. In the first ten years the scale settles. But even after 20 years a heavy tail is still possible: a shape above zero has a chance of 39 % in 1970, and it puts the 100-year level far up. By 1980 it's 5 %, and the level has come down with it. **An early return level is high because we know little, not because the climate was hot.**

In 1995 the maximum is above the old 100-year level itself, and from one day to the next the level is 1.1 °C higher.

(xev-filtering-turned)=
## What can one year do?

That jump made me curious. So I took three years and gave each one another maximum:

::::{figure}
:label: fig-xev-filtering-turned

:::{anywidget} figures/filtering.mjs
:css: figures/start.css

{
  "figure": "turned",
  "alt": "The 100-year level after one year, against the maximum of that year, for 1970, 1995 and 2022. The curve is nearly flat from 40 to 44 degrees and bends upwards above 45. In 1970 it has a small bump at 40 degrees"
}
:::

Give one year another hottest day.
::::

- **A usual summer does next to nothing.** Between 41 and 44 °C the level of 1995 stays within 0.1 °C of where it was, and that of 1970 within 0.2 °C.
- **A hot one does a lot.** 48 °C in 1995 would have lifted it by 2 °C. The curve isn't a line, so there's no single "gain" as in a Kalman filter.
- **It moves less when the record has seen it before.** 48 °C lifts the level by 2 °C in 1970 and in 1995, and by 1.0 °C in 2022. There are more years by then, and one of them had 46.6 °C.
- **A cool summer can push it up.** In 1970, with 19 years of record, a maximum of 40 °C gives a slightly higher level (47.5 °C) than one of 42 or 43 °C (47.3 °C). A cool year says that the location is lower. But then the hot years before it lie further above the location, and a heavy tail gets a bit more likely. The second effect can win.

I like this figure as a test for any warning system. If one summer can move your design value by a degree, the design value was never known to a degree.

(xev-filtering-test)=
## Does it hold?

### Are two numbers enough?

In 10.1 the location had its whole distribution on a grid, without [A2](#xev-filtering-a2). I ran both over the 76 years, and compared them from 1960 on:

| | Largest difference in any year |
|---|--:|
| middle of the location | 0.09 °C |
| middle of the 100-year level | 0.11 °C |
| upper end of its 90 % range | 0.6 °C |
| log forecast of a year | 0.08 nats |

The upper end is worst in the first years, when it's near 53 °C and nobody should read its decimals. So for this record, yes.

### Then and now

::::{figure}
:label: fig-xev-filtering-hindsight

:::{anywidget} figures/filtering.mjs
:css: figures/start.css

{
  "figure": "hindsight",
  "alt": "Two bands for the location: what the filter knew at the end of each year, and what the smoother knows with all 76 years. The first is wider, jagged, and from 1960 to 2010 it lies up to 0.6 degrees below the second"
}
:::

The filter and the smoother.
::::

In 1980 the filter said 41.2 °C for the location. Today, with 46 more years, we say 41.6 °C for the same year. From 1970 to 2010 the filter is behind nearly all the time, by 0.3 to 0.6 °C in most years. Two things do that. In 1972 and 1977 the hottest days were 38.8 and 38.4 °C, and they pulled the filter down. Later the climate warms, a walk doesn't expect it, and the filter runs after it. Only the summer of 1995 brings it level for two years. And the smoother cheats, in a way. It lifts 1980 *because* it has seen 2022.

Use the smoother to understand the past and the filter to judge a forecast. If you check a model against return levels that were fitted with all years, you'll think that you're better than you are.

### Were the forecasts any good?

Before each year from 1960 to 2026, the bank gave a law for its maximum:

::::{figure}
:label: fig-xev-filtering-forecast

:::{anywidget} figures/filtering.mjs
:css: figures/start.css

{
  "figure": "forecast",
  "alt": "The forecasts of each year's maximum from 1960 to 2026 with the maxima as dots. Eight of the 67 dots lie above the line that one year in ten should pass, and one, 1995, lies just above the line for one in a hundred"
}
:::

What we expected, and what came.
::::

| | Expected | Came |
|---|--:|--:|
| years above their own middle | 33.5 | 42 |
| years above their own 1-in-10 height | 6.7 | 8 |
| years above their own 1-in-100 height | 0.7 | 1 |
| years above 45 °C | 5.0 | 4 |

For the hot end, that's as good as 67 years can tell. The middle runs low: 42 of 67 is more than chance gives (about 5 %), and it's the lag from the section before. The chance of a year above 45 °C went from 5 % for 1990 to 14 % for 2026.

### On made-up records

One station is one story. So here are 100 records where the climate stands still, and the same 100 with a climate that stands still for 36 years and then climbs by 0.3 °C in ten years:

| Years of record | Stands still: typical error | Climbs from year 36: typical error | 90 % range holds the truth |
|--:|--:|--:|--:|
| 10 | 1.4 °C | the same | 92 % |
| 20 | 1.0 °C | the same | 92 % |
| 36 | 0.8 °C | the same | 90 % |
| 50 | 0.6 °C | 0.5 °C | 92 % and 92 % |
| 72 | 0.5 °C | 0.5 °C | 91 % and 92 % |

The filter follows the climb without being told, but not all the way. At the end it's 0.2 °C too low in the middle of the records, where the still climate has it 0.3 °C too high. So of a climb of 1.05 °C it missed about half a degree, and the usual error in the other direction hides that. And with 10 or 20 years the level is too high by about a degree, for the reason above.

(xev-filtering-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-filtering-a1), a walk without direction | the climate goes on warming | the filter stays behind, and more years than expected pass its heights | a slope in the state, or a covariate ([7.1](#xev-warming)) |
| [A1](#xev-filtering-a1), one scale and shape for ever | the scatter changes too | old years speak about a tail that's gone | let the scale walk as well, which needs a larger state |
| [A2](#xev-filtering-a2), a Gaussian | few years, or two groups of values | the upper end is off, as in the 1960s here | the grid of 10.1, or particles |
| the maximum is final | you update in July, and August is hotter | the level is too low until autumn | wait for the end of the season, or use months ([10.2](#xev-markov-gp)) |

(xev-filtering-which)=
## Which one to use

| You want | Take |
|---|---|
| this year's return level, every year | the filter |
| a test of how good such levels are | the filter, and only the filter |
| the best history of the climate | the smoother ([10.1](#xev-random-walk)) |
| a level for 2072 | neither: a walk stays where it is ([10.1](#xev-random-walk-step-4)) |
| a state with many numbers, such as a map | the next page |

If you remember one thing: **a return level has a date on it. It's what we knew at the end of a year, and the next summer can change it.**

One station forgets slowly and learns slowly. Next we let many stations learn from each other: [10.4](#xev-region).

(xev-filtering-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | hottest day of year $t$ | $\mathbb{R}$ | °C |
| $y_{1:t}$ | all years up to $t$ | $\mathbb{R}^t$ | °C |
| $\eta_t$ | location of the GEV in year $t$, the hidden state | $\mathbb{R}$ | °C |
| $\epsilon_t$, $s$ | the step into year $t$, and its size | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C |
| $\sigma$, $\xi$ | scale and shape, the same in all years | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $m_t$, $v_t$ | mean and variance of the belief after year $t$, for one filter | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C, °C² |
| $S_t$ | score of a filter after year $t$ | $\mathbb{R}$ | nats |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-drifting-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-drifting-heat). Source of the days: NOAA [@menne2012].
