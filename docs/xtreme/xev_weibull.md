---
title: "4.4 · Weibull: a tail with an end point"
subtitle: "Extremes and events · the limit laws"
short_title: "4.4 Weibull: a tail that ends"
description: "The heat of Seville has a ceiling, says the shape of its yearly maxima. Where is it? In 1994 the best answer was 45.8 °C, and the next summer had 46.6. We follow the ceiling year by year, test how well a record can know it, pretend that we know it, and find that the 100-year level hardly cares."
label: "xev-weibull"
date: "2026-12-30"
keywords: ["extreme values", "Weibull", "reversed Weibull", "upper end point", "ceiling", "bounded tail", "maximum likelihood", "irregular likelihood", "Seville", "temperature", "heatwave", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

With a negative shape the law of maxima stops at $\mu - \sigma / \xi$. In Seville it's 49.5 °C, and no year may be hotter. That's a strong thing to say after 72 summers. On this page we ask what this number is worth. It turns out that the record knows *that* there's a ceiling and has little idea *where*: from 47.3 to 62 °C. In 1994 the most likely ceiling was 45.8 °C, and one year later it was broken. The good news is that most questions don't need it. Whether the ceiling is at 48 or at 55 °C, the 100-year level moves by about one degree.

+++

(xev-weibull-problem)=
## The problem

"What's the hottest it can ever get?" It's the first thing people ask, and here is a law that seems to answer. The number is right there in the formula. It's as tempting as reading the temperature at the bottom of the Mariana Trench off a polynomial that you fitted to the upper 500 m.

**What does the end point of the law mean, how well do 72 years know it, and what can you do with it?**

### Running example: The ceiling over Seville

The hottest day of each year at Seville airport, 1951 to 2022, as in [4.1](#xev-three-types). The posterior has $\mu = 41.7$ °C, $\sigma = 1.7$ °C and $\xi = -0.21$, and 99 % of it has a ceiling. The hottest day was 46.6 °C, on 23 July 1995.

(xev-weibull-idea)=
## The idea

**ELI5: guess the height of the ceiling.** You're outside a room with a blindfold on, and children in there are jumping. Each time, somebody tells you how high the best jump was. After a while the best jumps get closer and closer together: 2.1 m, 2.2, 2.25. You can tell that something is stopping them. But is the ceiling at 2.3 m, or at 3 m and they're just tired? Nobody has touched it. You know that it's there, and not where.

:::{prf:algorithm} Handle a ceiling with care
:label: xev-weibull-alg

**Input:** yearly maxima with $\xi < 0$.

1. Read the ceiling off the law, with its range ([Step 1](#xev-weibull-step-1)).
2. Look at how it moved in the past ([Step 2](#xev-weibull-step-2)).
3. Add what you know from elsewhere ([Step 3](#xev-weibull-step-3)).
4. Check how much your question depends on it ([Step 4](#xev-weibull-step-4)).
5. Keep the fit away from $\xi = -1$ ([Step 5](#xev-weibull-step-5)).

**Output:** return levels that you can trust, and a ceiling that you only quote with its range.
:::

(xev-weibull-model)=
## The ceiling, piece by piece

(xev-weibull-step-1)=
### Step 1: The law and its end

:::{prf:assumption} The curve flattens
:label: xev-weibull-a1
:enumerator: A1

The yearly maxima follow a GEV with $\xi < 0$.
:::

Then there's a largest possible value, the ceiling

$$
c = \mu - \frac{\sigma}{\xi}
$$ (xev-weibull-eq-ceiling)

and with $\beta = -1 / \xi$ the law only depends on the distance to it:

$$
F(y) = \exp\left\{ -\left( \frac{c - y}{c - \mu} \right)^{\beta} \right\}, \quad y < c
$$ (xev-weibull-eq-law)

That's a Weibull law for the distance $c - y$, and that's how it got its name. It's the mirror image of [the Fréchet](#xev-frechet-step-1): there you measure from a floor, here from a ceiling. And here all the moments exist, so averages are safe again.

How close to the ceiling do we get? The chance to pass $y$ is about the inner part of {eq}`xev-weibull-eq-law`, and $\beta$ is near 5. **Halving the distance to the ceiling is about 25 times as rare.**

::::{figure}
:label: fig-xev-weibull-approach

:::{anywidget} figures/weibull.mjs
:css: figures/start.css

{
  "figure": "approach",
  "alt": "Return levels in Seville up to a million years. The curve flattens below a dashed ceiling at 49.5 degrees, but even at a million years it is still half a degree below. The band grows from two degrees at 100 years to more than eight at a million, and it goes far above the ceiling of the middle law"
}
:::

Return levels up to a million years, and the ceiling of the middle law. Point at a return period to see how far it is from the ceiling.
::::

| Once in | Level |
|---|--:|
| 100 years | 46.6 °C (45.9 to 48.1) |
| 1,000 years | 47.7 °C (46.6 to 50.5) |
| 10,000 years | 48.4 °C (46.9 to 52.4) |
| never | 49.5 °C (47.3 to 62.1) |

With this law a year comes within one degree of the ceiling once in 14,000 years. So the record is silent about the last few degrees, and the formula fills them in. A climate doesn't even stay the same for 14,000 years.

(xev-weibull-step-2)=
### Step 2: The ceiling of 1994

Uses [Step 1](#xev-weibull-step-1).

Let's do again what a climatologist could have done in each past year: fit the GEV to the record so far, and write down the ceiling.

::::{figure}
:label: fig-xev-weibull-growing

:::{anywidget} figures/weibull.mjs
:css: figures/start.css

{
  "figure": "growing",
  "alt": "The ceiling after each year from 1975 to 2022. The most likely one goes down to 45.8 degrees in 1994. Then 1995 has 46.6 degrees, above it, and the estimate jumps to 48.3. The posterior's band starts just below the most likely value and reaches to 57 degrees or beyond, and it holds 46.6"
}
:::

The ceiling as each year would have seen it. The line is at 1994, the red dot is the summer after. Point at other years.
::::

For twenty years the most likely ceiling was very stable, near 46 °C, and it crept down with each ordinary summer. In 1994 it was 45.8 °C. **Then came the summer of 1995 with 46.6 °C, a temperature that this law had called impossible.** Not rare. Impossible, with probability zero. And the estimate jumped to 48.3 °C.

The posterior did better. In 1994 it said 45.6 to 57.0 °C, so 46.6 °C was well inside. It's the same law and the same data. The difference is that maximum likelihood gives you *one* ceiling, and the posterior gives you all that are possible.

:::{aside}
**A stable estimate isn't a sure one.** The ceiling looked settled because nothing had happened. Each quiet year pulled it down a bit, closer to the hottest day so far. You may know this from sea-ice models that are tuned on a calm decade.
:::

:::{dropdown} Code: the ceiling in 1994 and after

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution, WeibullType3GEVD
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip


def most_likely_ceiling(y):
    law = lambda v: WeibullType3GEVD(v[0], jnp.exp(v[1]), -jnp.exp(v[2]))
    loss = lambda v: float(np.nan_to_num(-law(v).log_prob(y).sum(), nan=1e10, posinf=1e10))
    m, s, x = minimize(loss, [y.mean() - 0.45 * y.std(), np.log(y.std()), np.log(0.2)], method="Nelder-Mead").x
    return m + np.exp(s) / np.exp(x)


def model(y):
    location = numpyro.sample("location", dist.Normal(40.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.deterministic("ceiling", jnp.where(shape < 0, location - scale / shape, jnp.inf))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


def posterior(y):
    start = init_to_value(values={"location": y.mean(), "scale": y.std(), "shape": 0.0})
    run = MCMC(NUTS(model, target_accept_prob=0.95, init_strategy=start), num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y)
    return run.get_samples()


for last in (1994, 1995, 2022):
    seen = y[: last - 1950]
    low, middle, high = np.quantile(posterior(seen)["ceiling"], [0.05, 0.5, 0.95])
    print(f"{last}: most likely {most_likely_ceiling(seen):.1f} °C, posterior {middle:.1f} °C ({low:.1f} to {high:.1f})")
```

The upper ends move by a few degrees with the seed. The tail of the ceiling's posterior is very long, because $c$ divides by a $\xi$ that can be close to zero.
:::

(xev-weibull-step-3)=
### Step 3: What we know from elsewhere

Uses [Step 1](#xev-weibull-step-1).

Can we do better than 47.3 to 62 °C? The record of one station is all that the fit has seen. We know more.

**A neighbour has been hotter.** On 14 August 2021 the station of La Rambla had 47.6 °C, Spain's record [@aemet2021rambla]. It's in the same valley, about 100 km to the east. If you believe that what happens there can happen here, then a ceiling below 47.6 °C is wrong, and we throw away that part of the posterior:

| | Ceiling | Once in 100 years |
|---|--:|--:|
| Seville's record alone | 49.5 °C (47.3 to 62.1) | 46.6 °C (45.9 to 48.1) |
| and not below La Rambla | 49.8 °C (47.8 to 63.5) | 46.7 °C (46.0 to 48.2) |

12 % of the posterior goes. The lower end moves up, and nothing happens at the upper end. A hot neighbour can only push the ceiling up.

**Physics has a ceiling as well.** When the ground gets too hot for the air above it, the column turns over, and clouds and rain end the heatwave. So the temperature some 5 km up, at 500 hPa, sets a limit at the ground. Zhang and Boos worked this out for the land between 40 and 65° N, and the yearly maxima there follow it well [@zhang2023]. Now look at what kind of ceiling that is. **It isn't a number, it's a function of the day's weather.** And it rises when the atmosphere warms, about twice as fast as the air up there. A single $c$ for all years, before and after, can't be this limit. It's a summary of the summers we had.

(xev-weibull-step-4)=
### Step 4: Suppose you knew it

Uses [Step 1](#xev-weibull-step-1) and [Step 3](#xev-weibull-step-3).

Say somebody hands you the true ceiling. For some variables this is real: relative humidity stops at 100 %, sea-ice cover at 1, a gauge at its last mark. Then {eq}`xev-weibull-eq-ceiling` fixes one of the three numbers,

$$
\xi = -\frac{\sigma}{c - \mu}
$$ (xev-weibull-eq-known)

and only two are left to fit. Let's do it for Seville, and try all the ceilings:

::::{figure}
:label: fig-xev-weibull-cap

:::{anywidget} figures/weibull.mjs
:css: figures/start.css

{
  "figure": "cap",
  "alt": "Return levels of the best law below an assumed ceiling, with the 72 years. When the ceiling goes from 46.7 to 60 degrees, the curve through the data hardly changes up to 20 years, and the 100-year level only goes from 45.8 to 47.8 degrees"
}
:::

Move the ceiling, and watch the red dot, the 100-year level. The text says how well the record goes with that ceiling.
::::

| Ceiling, if you knew it | Once in 100 years |
|--:|--:|
| 46.7 °C | 45.8 °C (45.5 to 46.0) |
| 47.9 °C | 46.2 °C (45.8 to 46.5) |
| 49.1 °C | 46.5 °C (46.0 to 47.0) |
| 51.5 °C | 47.0 °C (46.4 to 47.6) |
| 55.2 °C | 47.4 °C (46.8 to 48.2) |
| 60.0 °C | 47.8 °C (47.0 to 48.7) |

Move the ceiling by 12 °C, from 48 to 60 °C, and the 100-year level moves by 1.6 °C. **The level that you need is eight times less sensitive than the ceiling that you don't know.** And the record can't choose: a ceiling of 60 °C explains it only nine times worse than the best one. That's what a range up to 62 °C means.

So don't spend your time on the ceiling. If you have a known one, use it, since it makes the range of the level about half as wide. If you don't, quote the level.

:::{warning} A Gumbel walks through the ceiling
If the variable is really capped, a [Gumbel](#xev-gumbel) will tell you to expect 104 % humidity once in a thousand years. That's a helpful kind of wrong, because you see it. Any law that passes a physical limit at a return period that you care about is the wrong law.
:::

(xev-weibull-step-5)=
### Step 5: Where the likelihood breaks

Uses [Step 1](#xev-weibull-step-1).

There's a trap in the fit itself. Put the ceiling a tiny bit above the hottest year. For $\xi < -1$ the density of a Weibull is *infinite* at its end, so the hottest year gets a density as high as you like. The likelihood has no maximum. Each time the ceiling comes ten times closer you gain

$$
\Delta \log p = \left( 1 - \frac{1}{|\xi|} \right) \log 10
$$ (xev-weibull-eq-spike)

nats, without end. It's the same as a Gaussian mixture that puts one component on a single point and lets its variance go to zero. What does it mean in practice?

| Shape | The likelihood | What you do |
|---|---|---|
| above −0.5 | behaves, and the usual error bars hold [@smith1985] | nothing |
| −1 to −0.5 | has a maximum, but the usual error bars are wrong | use the posterior |
| below −1 | has no maximum | a prior, or a bound |

Weather is nearly always above −0.5, and so are all [twelve months of Seville](#xev-gumbel-step-4). But an optimiser or a sampler doesn't know this. It can walk there from a bad starting point. That's what happened to our 20 chains in [1.1](#xev-hottest-day-step-4): they ended near $\xi = -1$. Two things protect you: **start at the data, with $\xi = 0$, and give $\xi$ a prior** like $\mathcal{N}(0, 0.2^2)$. Then −1 is five standard deviations away.

(xev-weibull-test)=
## Does it hold?

### Can a record find a ceiling?

We make 200 records from a law that does have a ceiling, at 49.4 °C, with Seville's scale and a shape of −0.22. Then we look for it.

::::{figure}
:label: fig-xev-weibull-made

:::{anywidget} figures/weibull.mjs
:css: figures/start.css

{
  "figure": "made",
  "alt": "Sixty made-up records, each with a bar for the posterior range of the ceiling and a dot for the most likely one. With 30 years the dots go from 45 degrees to beyond 58, and the bars have no upper end. With 500 years all lie within two degrees of the true 49.4"
}
:::

The ceiling from 60 of the made-up records, sorted by the most likely one. Try 30 and 500 years.
::::

| Years | Most likely ceiling (90 % of the records) | Too low in | Passed in the next 50 years | Posterior range holds the truth |
|--:|--:|--:|--:|--:|
| 30 | 45.3 °C to none | 62 % | 22 % | 91 % |
| 72 | 46.4 to 56.2 °C | 61 % | 8 % | 91 % |
| 150 | 47.6 to 53.3 °C | 51 % | 2 % | 86 % |
| 500 | 48.2 to 50.7 °C | 49 % | 0 % | 91 % |

What happened in Seville in 1995 is ordinary. **With 30 years of data the "highest possible" temperature is passed within 50 years in more than one record out of five.** And these made-up climates don't even warm.

The posterior's range is honest, and that makes it look useless: with 72 years it's typically 21 °C wide. Both facts say the same. You'd need several hundred years to know the ceiling to within a degree or two, and no climate holds still that long.

(xev-weibull-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-weibull-a1), one ceiling | the climate warms | the ceiling jumps with each record | a trend in $\mu$, which moves the ceiling too ([chapter 8](#xev-ch8)) |
| [A1](#xev-weibull-a1), it flattens | the hot years come from dry soil, and the others don't | a kink at the top, instead of a bend | a covariate, such as soil moisture ([chapter 7](#xev-ch7)) |
| the sensor sees everything | the gauge is full, or the thermometer saturates | several years with the same maximum | a law for cut-off data, not a ceiling |
| $\xi > -0.5$ | very few years, or maxima that pile up at a cap | chains stuck near −1 | a prior on $\xi$, or the known cap |

(xev-weibull-which)=
## Which one to use

| You want | Take |
|---|---|
| a level for a building or a power line | the return level of the general GEV, with its range |
| "the hottest possible day" | say that you don't know, and give the range |
| a variable with a real cap | the Weibull with that cap built in, {eq}`xev-weibull-eq-known` |
| to use only `WeibullType3GEVD` | fine for heat, but then you can't find out that you're wrong |
| a limit from physics | the weather of the day, and not one number for a century |

If you remember one thing: **a negative shape tells you that a ceiling exists. It doesn't tell you where, and it never means "it can't get hotter than this".**

So we end up with return levels in all three cases. How exactly do you put an error bar on one? That's [the last page of the chapter](#xev-return-levels).

(xev-weibull-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y$ | hottest day of a year | $\mathbb{R}$ | °C |
| $F$ | probability that a year stays below $y$ | $[0, 1]$ | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}_{<0}$ | °C, °C, — |
| $c$ | ceiling, $\mu - \sigma / \xi$. The contents page calls it $z_+$ | $\mathbb{R}$ | °C |
| $\beta$ | $-1 / \xi$ | $\mathbb{R}_{>0}$ | — |
| $p$ | density of the record under the law | $\mathbb{R}_{\ge 0}$ | — |

A **nat** is the unit of a difference in log-probability: one nat better means $e \approx 2.7$ times as probable.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-three-tails/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-three-tails). Source of the days: NOAA [@menne2012].
