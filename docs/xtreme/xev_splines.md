---
title: "8.2 · P-splines"
subtitle: "Extremes and events · priors on the trend"
short_title: "8.2 P-splines"
description: "A line has one slope for all years. Here the location of Seville's hottest days follows a smooth curve made of small bumps, and a prior says how much it may bend. The number of bumps doesn't matter, the prior does. The curve costs little inside the record, and where it goes after the last year is the choice of its prior."
label: "xev-splines"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "P-spline", "B-spline", "random walk", "smoothing", "difference penalty", "trend", "extrapolation", "NumPyro", "NUTS", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: no-U-turn sampler
---

+++ {"part": "abstract"}

A straight line can't say that the warming started late, or that it's getting faster. So here we replace it by a smooth curve: a sum of small bumps, whose weights may not change too suddenly. That's a P-spline. For the hottest day of the year in Seville the curve climbs slowly until 1975 and faster after it, which a line can't show. And yet it doesn't predict the next year better than the line, because 72 noisy years can't tell the two apart. The number of bumps doesn't matter at all. What does matter is the rule for how the weights may change, and after the last year that rule decides everything but the starting point.

+++

(xev-splines-problem)=
## The problem

In [8.1](#xev-linear-trend) we put a line under the hottest days of Seville. It rises by 0.21 °C in ten years. Then we left out the first years, and the slope moved to 0.27, to 0.37, and back to 0.23. One slope for 72 years may be too simple. Maybe nothing much happened until the seventies, and all the warming came later.

It's the problem of the mean sea level again. A line through a tide gauge gives you a number for the century, and it's silent on whether the rise is speeding up. But if you take a curve with a lot of freedom, it follows every El Niño, and you'll "find" a new acceleration every few years.

**So how do you let the location bend where the data ask for it, without letting it follow the noise?**

(xev-splines-idea)=
## The idea

**ELI5: a bendy ruler.** You have dots on a piece of paper and want to draw a line through the middle of them. A wooden ruler can only be straight. A piece of string goes wherever you like, even through every single dot, and then it doesn't tell you anything. What you want is something in between: a thin metal ruler. It bends if many dots push it in the same direction, and one dot alone can't move it much. How stiff should it be? That's the real question, and we'll let the dots have a say in it.

When the dots end, the ruler sticks out over the edge of the paper. It just goes on in the direction it had.

:::{prf:algorithm} A GEV whose location follows a P-spline
:label: xev-splines-alg

**Input:** yearly maxima with their years.

1. Write the location as a weighted sum of bumps, more than you need ([Step 1](#xev-splines-step-1)).
2. Say how the weights may change from one bump to the next ([Step 2](#xev-splines-step-2)).
3. Put a prior on the roughness instead of choosing it ([Step 3](#xev-splines-step-3)).
4. Draw from the posterior, and read the curve ([Step 4](#xev-splines-step-4)).
5. Don't trust it after the last year ([Step 5](#xev-splines-step-5)).

**Output:** a location for each year with a range, and return levels with a date.
:::

(xev-splines-model)=
## The model, piece by piece

The law is the one of [8.1](#xev-linear-trend-a1): a GEV that slides, with the same scale and shape in all years. Only $\mu_t$ changes its form.

(xev-splines-step-1)=
### Step 1: A curve made of bumps

Put a knot every eight years. Over the knots stand small smooth bumps, the cubic B-splines. Each one is zero outside of four intervals, and in every year they add up to one. The location is their weighted sum:

$$
\mu_t = \sum_{k=1}^{K} \theta_k B_k(t)
$$ (xev-splines-eq-sum)

::::{figure}
:label: fig-xev-splines-bumps

:::{anywidget} figures/splines.mjs
:css: figures/start.css

{
  "figure": "bumps",
  "alt": "The yearly maxima of Seville as black dots, and below them 12 smooth bumps, one every eight years. A blue curve through the dots is the sum of the bumps, each times its weight. The weights lie between 41 and 43 degrees, so the curve does too"
}
:::

The bumps and their sum. Point at one of them to see its weight.
::::

Since the bumps add up to one, a weight is something that you can read. $\theta_k$ is about the location in °C where bump $k$ has its top. And it's local: when you change the weight of 1960, nothing happens in 2000. With a polynomial, one hot summer in 2022 would also bend the curve in 1951.

(xev-splines-step-2)=
### Step 2: The weights hold hands

Uses [Step 1](#xev-splines-step-1).

12 free weights for 72 noisy years is too many. So we add what we believe about their neighbours.

:::{prf:assumption} The slope changes slowly
:label: xev-splines-a1
:enumerator: A1

The weights are a random walk of the second order. The slope from one bump to the next is the slope before, plus a small normal step.
:::

$$
\begin{aligned}
\theta_{k+1} - 2 \theta_k + \theta_{k-1} &= \tau h^{3/2} \varepsilon_k \\
\varepsilon_k &\sim \mathcal{N}(0, 1)
\end{aligned}
$$ (xev-splines-eq-walk)

Here $h$ is the distance between two knots, in decades. $\tau$ is the *roughness*: by how much the slope typically changes over ten years, in °C per ten years. (Over forty years it's twice as much and not four times, since it's a random walk.) If $\tau$ is zero, the slope never changes and we're back at the line of 8.1. If it's huge, every weight does what it wants.

This is the "P" of P-spline, for *penalty* [@eilers1996]. For a given $\tau$ the log of this prior is, up to a constant, minus the sum of the squared second differences, divided by $2 \tau^2 h^3$. So a statistician who penalises wiggles, and one who believes in a random walk, write down the same thing.

It leaves two things open: how high the curve is, and its mean slope. They get the priors that they had in [8.1](#xev-linear-trend-a3), $\mathcal{N}(40, 5^2)$ in the middle of the record and $\mathcal{N}(0, 0.5^2)$ for the slope.

**How stiff should it be?** Try it:

::::{figure}
:label: fig-xev-splines-rough

:::{anywidget} figures/splines.mjs
:css: figures/start.css

{
  "figure": "rough",
  "alt": "The location of Seville's yearly maxima for seven values of the roughness. At 0.01 it's a straight line that uses 2 free numbers. At 1 it uses 4.2, is flat until 1975 and rises after it. At 10 it uses 8.5 and has several waves, with a dip around 1975"
}
:::

From the wooden ruler to the string.
::::

The number under the figure says how much freedom the curve really uses. All of them have the same bumps. With $\tau = 0.01$ it uses 2 free numbers, a height and a slope. With $\tau = 10$ it uses 8.5, and it makes waves that I wouldn't explain to anybody.

#### And why eight years between the knots?

Because it doesn't matter. The factor $h^{3/2}$ makes sure that $\tau$ means the same for any distance:

| Knots every | Bumps | Location in 1951 | Location in 2022 | 100-year level in 2022 |
|--:|--:|--:|--:|--:|
| 18 years | 7 | 41.2 °C (40.4 to 42.0) | 42.6 °C (41.8 to 43.5) | 47.4 °C (46.3 to 48.9) |
| 12 years | 9 | 41.2 °C (40.4 to 42.1) | 42.6 °C (41.8 to 43.5) | 47.4 °C (46.3 to 49.2) |
| 8 years | 12 | 41.2 °C (40.4 to 42.1) | 42.6 °C (41.8 to 43.5) | 47.4 °C (46.3 to 49.1) |
| 4 years | 21 | 41.2 °C (40.4 to 42.0) | 42.6 °C (41.9 to 43.5) | 47.4 °C (46.3 to 49.0) |

**Take more bumps than you need, and let the prior do the rest.** Many people spend days on where to put the knots. If you find that the knots change your answer, then the prior on the weights is missing, or it doesn't know about $h$.

(xev-splines-step-3)=
### Step 3: Let the data choose the roughness

Uses [Step 2](#xev-splines-step-2).

:::{prf:assumption} The slope doesn't jump
:label: xev-splines-a2
:enumerator: A2

$\tau \sim \mathcal{N}^{+}(0, 0.3^2)$, in °C per ten years. In ten years the slope may change by about as much as the slope itself.
:::

What does the record say about $\tau$? Not much:

| | Median | 90 % |
|---|--:|--:|
| $\tau$ before the data | 0.20 | 0.02 to 0.59 |
| $\tau$ after the data | 0.18 | 0.02 to 0.52 |

**72 maxima hardly know how much the curve bends.** The noise of a single year is ±2 °C, and the bend that we're looking for is a few tenths. So the prior on $\tau$ stays in the answer, and you should say which one you took. It's still better than choosing one value of $\tau$. Then the width of the band would be your choice too: in 2022 it's 1.4 °C wide with $\tau = 0.1$ and 2.4 °C with $\tau = 1$. With all values weighed it's 1.6 °C.

(xev-splines-step-4)=
### Step 4: Fit it

Uses [Step 1](#xev-splines-step-1), [Step 2](#xev-splines-step-2) and [Step 3](#xev-splines-step-3).

Don't sample the weights themselves. When $\tau$ is small they are squeezed into a very thin space, and when it's large they aren't, so NUTS finds no step size that fits both. Sample the standard normal steps $\varepsilon_k$, and build the weights from them:

:::{dropdown} Code: a P-spline in the location, in NumPyro

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_return_level
from scipy.interpolate import BSpline

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip
years = np.arange(1951, 2023)
spacing = 8.0  # years between two knots
first, last = 1951.0, 2072.0
knots = first + spacing * np.arange(-3, np.ceil((last - first) / spacing) + 4)
many = len(knots) - 4
bumps = lambda t: jnp.asarray(BSpline.design_matrix(np.atleast_1d(t).astype(float), knots, 3).toarray())
begin, middle, end = bumps([1951, 1986.5, 2022])
place = jnp.arange(many) * spacing / 10  # where the bumps are, in ten years


def model(B, y):
    height = numpyro.sample("height", dist.Normal(40.0, 5.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 0.5))
    rough = numpyro.sample("rough", dist.HalfNormal(0.3))
    turns = numpyro.sample("turns", dist.Normal(0.0, 1.0).expand([many - 2]))
    walk = jnp.concatenate([jnp.zeros(2), jnp.cumsum(jnp.cumsum(turns))]) * rough * (spacing / 10) ** 1.5
    walk = walk + (slope - (end - begin) @ walk / 7.1) * place  # the mean slope from 1951 to 2022
    theta = numpyro.deterministic("theta", walk + height - middle @ walk)  # the height in the middle
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(B @ theta, scale, shape), obs=y)


start = {"height": y.mean(), "slope": 0.0, "rough": 0.1, "turns": jnp.zeros(many - 2), "scale": y.std(), "shape": 0.01}
kernel = NUTS(model, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), bumps(years), y)
s = run.get_samples()
for year in (1951, 1975, 2022, 2072):
    location = s["theta"] @ bumps(year)[0]
    level = gev_return_level(100.0, location, s["scale"], s["shape"])
    ends = [np.quantile(v, [0.05, 0.5, 0.95]) for v in (location, level)]
    print(year, *(f"{m:.1f} °C ({a:.1f} to {b:.1f})" for a, m, b in ends))
```
:::

NUTS and my own way of weighing draws for each roughness agree here to 0.1 °C inside the record.

What does the curve say? From 1951 to 1975 the slope is 0.13 °C in ten years, and it could be anything from −0.29 to 0.40. From 1975 to 2022 it's 0.25 (0.06 to 0.48). The second one is steeper with a chance of 91 %. So the warming probably got faster, as we suspected in 8.1. But it's not certain, and the first slope isn't clearly zero either.

| Climate of | Line: 100-year level | P-spline: 100-year level |
|---|--:|--:|
| 1951 | 45.7 °C (44.8 to 47.3) | 46.0 °C (44.8 to 47.7) |
| 2022 | 47.2 °C (46.3 to 48.7) | 47.4 °C (46.3 to 49.1) |

That's nearly the same thing, and it's the usual outcome. If a line and a curve disagree a lot, look at your record before you look at your model.

(xev-splines-step-5)=
### Step 5: After the last year

Uses [Step 2](#xev-splines-step-2).

We can put bumps after 2022 too. The data only reach the first of them, so all the others follow the walk. And which walk is a choice. The one above says that the *slope* goes on. A walk of the first order says that the *level* goes on:

$$
\theta_{k+1} - \theta_k = \tau_1 h^{1/2} \varepsilon_k
$$ (xev-splines-eq-first)

For its roughness I took $\tau_1 \sim \mathcal{N}^{+}(0, 0.5^2)$, in °C over ten years. It needs no prior on a slope, because it has none.

::::{figure}
:label: fig-xev-splines-future

:::{anywidget} figures/splines.mjs
:css: figures/start.css

{
  "figure": "future",
  "alt": "The location from 1951 to 2072 with a 90 percent band. Until 2022 the walk of the second order, the one of the first order and the line are close to each other. After it the second order climbs to 44.0 degrees with a band from 40.5 to 49.2. The first order stays flat at 42.2, from 40.7 to 44.3. The line reaches 43.5, from 42.1 to 44.9"
}
:::

The same data, three rules for what comes next.
::::

| Rule | Location in 2022 | Location in 2072 | 100-year level in 2072 |
|---|--:|--:|--:|
| the level goes on (first order) | 42.2 °C | 42.2 °C (40.7 to 44.3) | 47.1 °C (45.4 to 49.7) |
| the slope goes on (second order) | 42.6 °C | 44.0 °C (40.5 to 49.2) | 48.9 °C (45.2 to 54.4) |
| a line | 42.5 °C | 43.5 °C (42.1 to 44.9) | 48.3 °C (46.8 to 50.2) |

Inside the record you'd have a hard time to tell them apart. Fifty years later the lowest and the highest median are almost 2 °C apart. The data say where the curve is in 2022 and which way it's going. **How it goes on from there isn't in the data. It's your prior.** The widest band is the most honest one, and it's of little use to anybody who has to build something. If you need 2072, bring in something that knows about 2072, like a climate model.

The old notebook on P-splines took the first order as a default. For a trend that's a strong choice: near the end of the record it pulls the curve flat, just where you care most. That's why its location in 2022 is 0.4 °C lower.

(xev-splines-test)=
## Does it hold?

### When we know the truth

Take 200 records of 72 years with Seville's noise, whose location moves in four ways: not at all, along a line, flat first and then up, and with one jump. When it rises, it's by 1.5 °C.

::::{figure}
:label: fig-xev-splines-judge

:::{anywidget} figures/splines.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "A made-up record as grey dots, the true location as a dashed line, and what a model says with its 90 percent band. One can choose between four truths and three models. In every case the line and the P-spline miss the truth by nearly the same amount"
}
:::

One of the 200 records. Choose how the truth moves, and who has to find it.
::::

How far off is the location in a typical year, in °C, and in how many of the years does the 90 % band hold it?

| The truth | Stands still | Line | P-spline |
|---|--:|--:|--:|
| nothing moves | 0.21, 90 % | 0.28, 90 % | 0.30, 92 % |
| a line | 0.49, 47 % | 0.29, 89 % | 0.30, 91 % |
| rest, then rise | 0.55, 43 % | 0.33, 84 % | 0.32, 91 % |
| a jump | 0.79, 6 % | 0.47, 63 % | 0.46, 73 % |

I expected the curve to beat the line clearly when the truth bends. It doesn't. The bend is there, but it's smaller than what the noise does to any of them. What the curve does better is to say so: its band holds the true location more often than the line's. With a jump both fail, since neither of them can jump. If you know that the station moved in 1986, tell the model.

### Would it have predicted the next year?

The same test as in [8.1](#xev-linear-trend-test): stand at the end of each year from 1980 on, and score the next one. Higher is better.

| Law | Sum of the scores over 46 years, nats |
|---|--:|
| stands still | −91.4 |
| line | −89.5 |
| P-spline, first order | −89.9 |
| P-spline, second order | −89.1 |

The line and both curves are the same within the noise of this test. The law that stands still comes last, but not by much.

(xev-splines-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-splines-a1), the slope changes slowly | the station moved, or got a new thermometer | the curve makes a ramp out of a step | give each part its own height |
| [A1](#xev-splines-a1), after the last year | always | the band opens like a trumpet | don't use it there |
| [A2](#xev-splines-a2), a sensible roughness | another variable or unit | $\tau$ after the data sits at the edge of its prior | think again in the units of the data |
| only the location moves | the spread of the summers changes too | late residuals are wider | [8.4](#xev-all-moving) |

(xev-splines-which)=
## Which one to use

| You want | Take |
|---|---|
| one number for the whole record | a line |
| to know if the warming started late, or got faster | a P-spline of the second order |
| the level of today's climate | either, and compare them |
| a level for 2072 | neither |
| no trend to be assumed after the record | the first order, and say so |

If you remember one thing: **take many bumps and don't worry about them. Worry about the rule that ties them together, because that's your prior.**

A random walk on bumps is one way to say "smooth". The other one is to say it directly, about any two years: how alike are they? That's a GP, and it comes next, in [8.3](#xev-gp-trend).

(xev-splines-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mu_t$ | location of the GEV in year $t$ | $\mathbb{R}$ | °C |
| $B_k(t)$ | bump $k$, a cubic B-spline | $\mathbb{R}_{\ge 0}$ | — |
| $\theta_k$ | weight of bump $k$ | $\mathbb{R}$ | °C |
| $K$ | number of bumps | $\mathbb{N}$ | — |
| $h$ | distance between two knots | $\mathbb{R}_{>0}$ | ten years |
| $\varepsilon_k$ | a standard normal step | $\mathbb{R}$ | — |
| $\tau$ | roughness of the second order: how much the slope changes in ten years | $\mathbb{R}_{>0}$ | °C per ten years |
| $\tau_1$ | roughness of the first order: how much the level changes in ten years | $\mathbb{R}_{>0}$ | °C |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-moving-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-moving-heat). Source of the days: NOAA [@menne2012].
