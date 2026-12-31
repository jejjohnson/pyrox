---
title: "8.3 · A GP in time on the location"
subtitle: "Extremes and events · priors on the trend"
short_title: "8.3 A GP in time"
description: "The location of Seville's hottest days is a Gaussian process in time. We look at what a lengthscale claims, find that 72 summers hardly know it, and see what such a curve is good for: gaps in the record. After the last year it falls back to its mean, so the mean is where the trend belongs."
label: "xev-gp-trend"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "Gaussian process", "Matérn", "lengthscale", "trend", "extrapolation", "interpolation", "mean function", "NumPyro", "NUTS", "Seville", "temperature", "pyrox-gp", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  NUTS: no-U-turn sampler
---

+++ {"part": "abstract"}

A GP doesn't build a curve out of pieces. It says how alike two years are, and the closer they are, the more alike. Here it's the prior for the location of a GEV, on the hottest day of the year in Seville. It has a number that you can read, the lengthscale, and 72 noisy summers hardly know it: anything from 10 to 90 years fits. That's no problem in a gap of the record, where the GP knows what to do. But after the last year a GP forgets, and falls back to its mean. In made-up records with a steady warming, a GP with a flat mean is 0.7 °C too low after ten years and 1.7 °C after fifty. So the trend belongs in the mean, and the GP gets what's left.

+++

(xev-gp-trend-problem)=
## The problem

In [8.1](#xev-linear-trend) a line went through the hottest days of Seville, and in [8.2](#xev-splines) a curve of 12 bumps. The bumps did their job, but the prior was a rule for the weights of neighbouring bumps. It's hard to look at that rule and say if you believe it.

If you've ever mapped sea level from satellite tracks, you know another way. You don't think of bumps there. You say: two points 50 km apart are nearly the same, and at 500 km they've nothing to do with each other. Optimal interpolation does the rest. That's a GP, and we can do the same in time.

**How alike are the climates of two years, and what follows from that for the extremes?**

(xev-gp-trend-idea)=
## The idea

**ELI5: friends in a queue.** People stand in a long queue, and everyone wears a hat. Friends stand next to each other, and friends like the same hats. If you can't see one person, look at the hats next to them, and you'll guess quite well. If you want to guess a hat ten places further, you can't use those any more. Then you say "probably a normal hat". The *lengthscale* is how many places a friendship reaches.

And if the hats get taller all along the queue? The friends don't know that. Somebody has to tell you.

:::{prf:algorithm} A GEV whose location is a GP in time
:label: xev-gp-trend-alg

**Input:** yearly maxima with their years.

1. Say how alike two years are: a kernel, with a lengthscale and a size ([Step 1](#xev-gp-trend-step-1)).
2. Put priors on both ([Step 2](#xev-gp-trend-step-2)).
3. Draw the curve, the scale and the shape together ([Step 3](#xev-gp-trend-step-3)).
4. Put the trend in the mean if you want to leave the record ([Step 4](#xev-gp-trend-step-4)).

**Output:** a location for each year with a range, also for years that are missing.
:::

(xev-gp-trend-model)=
## The model, piece by piece

(xev-gp-trend-step-1)=
### Step 1: How alike are two years?

The law is a GEV that slides, as in [8.1](#xev-linear-trend-a1). The location is now a constant plus a random function of time:

$$
\begin{aligned}
y_t &\sim \text{GEV}(\mu_t, \sigma, \xi) \\
\mu_t &= \mu_0 + a f(t) \\
f &\sim \mathcal{GP}(0, k_\ell)
\end{aligned}
$$ (xev-gp-trend-eq-model)

:::{prf:assumption} Near years are alike
:label: xev-gp-trend-a1
:enumerator: A1

The correlation of $f$ in two years depends only on the time between them, $d$, through a Matérn kernel with smoothness $5/2$:

$$
\begin{aligned}
k_\ell(d) &= \left( 1 + q + \tfrac{1}{3} q^2 \right) e^{-q} \\
q &= \sqrt{5}\, d / \ell
\end{aligned}
$$
:::

$\ell$ is the lengthscale in years, and $a$ is the size in °C: how far the curve wanders from its mean $\mu_0$. What do they look like? Before any data, the prior draws curves like these:

::::{figure}
:label: fig-xev-gp-trend-prior

:::{anywidget} figures/gp_trend.mjs
:css: figures/start.css

{
  "figure": "prior",
  "alt": "Five random curves from the prior between 1951 and 2022, for a lengthscale between 5 and 80 years. With 5 years they go up and down many times. With 20 years each has two or three slow waves. With 80 years they are nearly straight, and some of them look like a trend"
}
:::

Five curves from the prior. Change the lengthscale.
::::

Look at 80 years. The curves are nearly straight there, and some of them look just like global warming. Remember that for later: **a long lengthscale can imitate a trend inside the record.**

(xev-gp-trend-step-2)=
### Step 2: What do we believe about the lengthscale?

Uses [Step 1](#xev-gp-trend-step-1).

:::{prf:assumption} Climate moves over decades, by about a degree
:label: xev-gp-trend-a2
:enumerator: A2

$\log \ell \sim \mathcal{N}(\log 25, 0.7^2)$ with $\ell$ in years, so 90 % of it is between 8 and 79 years. And $a \sim \mathcal{N}^{+}(0, 1^2)$ in °C.
:::

I took the first number from what I know of the ocean and the atmosphere. Below some eight years it would follow single El Niños, and that's weather for us. Above eighty years it's longer than the record, and nobody could see it.

::::{figure}
:label: fig-xev-gp-trend-lengths

:::{anywidget} figures/gp_trend.mjs
:css: figures/start.css

{
  "figure": "lengths",
  "alt": "The location of Seville's yearly maxima with a 90 percent band, for one lengthscale at a time. With 5 years the curve has small waves and a wide band. With 20 years it dips a little around 1970 and rises after it. With 80 years it's nearly a straight line"
}
:::

The same data with five lengthscales.
::::

So which one is right? Ask the record:

::::{figure}
:label: fig-xev-gp-trend-known

:::{anywidget} figures/gp_trend.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "Pairs of bars for nine lengthscales between 5 and 125 years: how much belief each one had before the data and has after them. The two are nearly equal. The short ones lose a little and the long ones win a little"
}
:::

What we believed before the data, and after them.
::::

**The record hardly has an opinion.** Before the data the lengthscale was between 8 and 79 years, and after them it's between 10 and 90. From the best lengthscale to the worst one the evidence changes by a factor of 3 only. It's the same as with the roughness in [8.2](#xev-splines-step-3): the noise of a single summer is ±2 °C, and we look for a few tenths.

That's a big difference to a map of sea level, where thousands of points tell you $\ell$ to a few percent. With one station, $\ell$ is something that *you* bring. So don't put one value in and forget about it. Give it a prior, and let the answer average over it.

(xev-gp-trend-step-3)=
### Step 3: Fit it

Uses [Step 1](#xev-gp-trend-step-1) and [Step 2](#xev-gp-trend-step-2).

With normal noise you could solve a GP with a pen, as in the [first GP tutorial](#gp-start). The noise here is a GEV, so we have to draw the whole curve. `gp_sample` with `whitened=True` does that with one standard normal number for each year, and NUTS likes those:

:::{dropdown} Code: a GP on the location, with pyrox-gp and NumPyro

```python
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # the matrices are small, and here one thread was much faster than four

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_gp import GPPrior, Matern, gp_sample
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip
years = np.r_[1951:2023, 2032:2073:10]  # the record, and every tenth year after it
decades = jnp.asarray((years - 1986.5) / 10)

kernel = Matern(nu=2.5)  # its variance stays 1, and `size` stretches the curve
kernel.set_prior("lengthscale", dist.LogNormal(jnp.log(2.5), 0.7))  # in ten years
trend = GPPrior(kernel, decades[:, None])


def model(y, lean):
    middle = numpyro.sample("middle", dist.Normal(40.0, 5.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 0.5)) if lean else 0.0  # Step 4
    size = numpyro.sample("size", dist.HalfNormal(1.0))
    curve = size * gp_sample("f", trend, whitened=True)
    location = numpyro.deterministic("location", middle + slope * decades + curve)
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    seen = location[: len(y)]
    numpyro.sample("y", GeneralizedExtremeValueDistribution(seen, scale, shape), obs=y)


start = init_to_value(values={"middle": y.mean(), "size": 0.3, "slope": 0.0, "scale": y.std(), "shape": 0.01})
run = MCMC(NUTS(model, init_strategy=start), num_warmup=500, num_samples=1000, progress_bar=False)
run.run(jax.random.PRNGKey(0), y, lean=False)  # lean=True puts the GP around a line
s = run.get_samples()
for year in (1951, 2022, 2072):
    low, middle, high = np.quantile(s["location"][:, years == year], [0.05, 0.5, 0.95])
    print(f"{year}: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

The years after 2022 are in the GP but not in the likelihood. That's all it takes to predict: the curve is one long random vector, and we've seen a part of it.

For the figures I computed the same posterior without a chain, with weighted draws for each lengthscale and size, and inside the record the two agree to 0.15 °C. Does the smoothness matter? With $3/2$ in place of $5/2$ this curve moves by less than 0.1 °C, and the ends of its range by up to 0.2.

(xev-gp-trend-step-4)=
### Step 4: After the last year, a GP goes home

Uses [Step 3](#xev-gp-trend-step-3).

::::{figure}
:label: fig-xev-gp-trend-future

:::{anywidget} figures/gp_trend.mjs
:css: figures/start.css

{
  "figure": "future",
  "alt": "The location from 1951 to 2072 with a 90 percent band. With a flat mean the curve rises to 42.2 degrees in 2022 and then sinks slowly to 41.9 in 2072, with a band from 40.6 to 43.7. Around a line it goes on rising to 43.5, with a band from 41.1 to 46.0"
}
:::

Switch between a flat mean and a line.
::::

With a flat mean the location goes *down* after 2022, from 42.2 to 41.9 °C. Nobody believes that Seville will get cooler. But the model does what we asked for: once the friends in the queue are too far away, the best guess is $\mu_0$, an average over the past.

The repair is simple. Put the trend in the mean, and let the GP describe what's left:

$$
\mu_t = \mu_0 + \beta x_t + a f(t)
$$ (xev-gp-trend-eq-both)

with $x_t$ in decades from the middle of the record and the prior of [8.1](#xev-linear-trend-a3), $\beta \sim \mathcal{N}(0, 0.5^2)$.

| Mean of the GP | Slope $\beta$ | Location in 2022 | Location in 2072 | 100-year level in 2072 |
|---|--:|--:|--:|--:|
| flat | — | 42.2 °C (41.6 to 43.2) | 41.9 °C (40.6 to 43.7) | 46.9 °C (45.3 to 49.1) |
| a line | 0.20 (−0.07 to 0.45) | 42.6 °C (41.8 to 43.4) | 43.5 °C (41.1 to 46.0) | 48.3 °C (45.8 to 51.0) |
| only a line ([8.1](#xev-linear-trend)) | 0.21 (0.05 to 0.37) | 42.5 °C | 43.5 °C (42.1 to 44.9) | 48.3 °C (46.8 to 50.2) |

Compare the last two rows. The middle is the same, but the band is almost twice as wide. The line alone says "I'm not sure about the slope". The line with a GP also says "and it may not be a line". That's the sentence that was missing in 8.1. You also see that $\beta$ isn't clearly above zero any more, because a slow wave can explain the same rise.

(xev-gp-trend-test)=
## Does it hold?

### In a gap

Stations break. Let's hide 15 years in the middle and see what the curve does there:

::::{figure}
:label: fig-xev-gp-trend-gap

:::{anywidget} figures/gp_trend.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "The yearly maxima of Seville with the years from 1980 to 1994 hidden and drawn as rings. The curve passes through the gap at 41.5 degrees, with a band that is half as wide again there, and twelve of the fifteen rings lie above it"
}
:::

The rings are hidden from the fit.
::::

It goes straight through, and in the middle the band is 1.5 °C wide, where it was 1.0 with all the years. Twelve of the 15 rings lie above the curve, but don't worry too much. The location isn't the middle of a year: for any GEV about 63 % of the years pass it, so I'd expect nine or ten. Here you have friends on both sides, and a GP is made for that. Optimal interpolation under clouds does the same.

For a real test I took the record until 2026 and hid ten years at a time, from the 1950s to the 2010s. Then I scored the seven gaps with all the models of this chapter. Higher is better:

| Law | Sum of the scores over seven gaps, nats |
|---|--:|
| stands still | −137.8 |
| line | −136.5 |
| P-spline | −136.9 |
| GP, flat mean | −137.1 |
| GP around a line | −137.2 |

They're all the same to within a nat, except for the law that stands still, and even that one isn't far behind. So this record can't tell you which curve is right. It's fair to choose the one whose prior you can explain. (The test of 8.1, where you predict each next year from the ones before it, says the same: −90.2 nats with a flat mean and −89.4 around a line, and the line alone has −89.5.)

### After the end

Now the opposite. I made 100 records of 72 years with a steady warming of 0.2 °C in ten years, fitted both, and asked for the location some years after the last one:

| Years after the last one | Flat mean: middle error, °C | Flat mean: truth in the 90 % range | Around a line: middle error, °C | Around a line: truth in the range |
|--:|--:|--:|--:|--:|
| 0 | −0.5 | 88 % | −0.1 | 98 % |
| 10 | −0.7 | 84 % | −0.1 | 100 % |
| 20 | −1.0 | 81 % | −0.2 | 100 % |
| 30 | −1.2 | 64 % | −0.2 | 100 % |
| 50 | −1.7 | 29 % | −0.3 | 100 % |

The flat mean is already too low in the last year of the record, because the band of friends has only one side there. After that it gets worse and worse. And the ranges don't warn you, since the truth walks out of them.

This is the most common mistake that I see with GPs in time. The curve looks great on the record, so people let it run on. **A GP with a flat mean assumes that the climate comes back to its average.**

(xev-gp-trend-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-gp-trend-a1), only the distance counts | the warming started in 1980 | one lengthscale is too long before and too short after | a mean with a bend, or [the warming of the globe](#xev-warming) |
| [A1](#xev-gp-trend-a1), after the record | there's a trend | the curve turns back to the mean | the trend goes in the mean ([Step 4](#xev-gp-trend-step-4)) |
| [A2](#xev-gp-trend-a2), decades and a degree | another variable, or months in place of years | $\ell$ after the data sits at the edge of its prior | think again about what you know |
| only the location moves | the spread changes too | late years scatter more | [8.4](#xev-all-moving) |

(xev-gp-trend-which)=
## Which one to use

| You have | Take |
|---|---|
| a gap in the record | a GP, or any other curve of this chapter |
| a belief about how long the climate remembers | a GP, it's the only one that takes it directly |
| a question about the years after the record | a GP around a line, or better a covariate that has a future ([7.1](#xev-warming)) |
| one number for the trend | a line ([8.1](#xev-linear-trend)) |
| thousands of days in place of 72 years | a GP that's written as a chain ([10.2](#xev-markov-gp)), since this one costs $N^3$ |
| many stations | a GP in space and time ([13.5](#xev-space-time)), and then the data do know the lengthscales |

If you remember one thing: **a GP is a good memory and a bad prophet. Whatever should go on after the last year has to be in the mean.**

Three pages, three ways to move the location, and always the same scale and shape. Next we let those two move as well: [8.4](#xev-all-moving).

(xev-gp-trend-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mu_t$ | location of the GEV in year $t$ | $\mathbb{R}$ | °C |
| $\mu_0$ | mean of the location | $\mathbb{R}$ | °C |
| $f$ | the curve, a GP with variance one | $\mathbb{R}^{N}$ | — |
| $a$ | size of the curve | $\mathbb{R}_{>0}$ | °C |
| $\ell$ | lengthscale | $\mathbb{R}_{>0}$ | years |
| $k_\ell(d)$ | correlation of two years that are $d$ apart | $\mathbb{R}$ | — |
| $\beta$, $x_t$ | slope of the mean, and decades from the middle of the record | $\mathbb{R}$ | °C per ten years, ten years |
| $\sigma$, $\xi$ | scale and shape, the same in all years | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-moving-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-moving-heat). Source of the days: NOAA [@menne2012].
