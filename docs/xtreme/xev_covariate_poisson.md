---
title: "15.3 · A rate with covariates: the NAO and storms"
subtitle: "Extremes and events · events in time"
short_title: "15.3 Covariates"
description: "Some winters send the storms to Iceland, others send more of them to Portugal. A Poisson rate that depends on the North Atlantic Oscillation explains it with one number a place: 27 % more lows near Iceland for each unit of the index, 35 % fewer near Portugal. And once the rate knows the index, the counts stop being too uneven."
label: "xev-covariate-poisson"
date: "2026-12-30"
keywords: ["Poisson regression", "covariates", "log-linear rate", "North Atlantic Oscillation", "extratropical cyclones", "overdispersion", "storm track", "ERA5", "pyrox-xtreme"]
abbreviations:
  NAO: North Atlantic Oscillation
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

In [15.2](#xev-seasonal-poisson) every October was the same October. But winters differ. In the winter of 2009/10 as many lows passed Portugal as Iceland. Five years later it was 4 against 34. In this tutorial the rate of the storms depends on something that we measure, the North Atlantic Oscillation. With one more number per place, a unit of the index means 27 % more lows near Iceland and 35 % fewer near Portugal. The total over the ocean doesn't change at all: the NAO doesn't make storms, it moves them. We also get a free test. If the counts are still too uneven afterwards, then the rate is missing something, and for Ireland it is.

+++

(xev-covariate-poisson-problem)=
## The problem

Count the lows that pass Portugal in a winter month. The mean is 1.2. If they came with one rate, the variance of the counts would be 1.2 as well. But it's a third larger. There are too many months with none, and too many with four or five.

You know this from other data. A cruise finds no chlorophyll on most stations and a lot on a few. The spread is larger than chance allows, and the usual reason is that the conditions weren't the same. **Can we measure the conditions, and put them into the rate?**

### Running example: two winters

A *low* here is the centre of a cyclone, found every six hours in the surface pressure of ERA5 [@li2026]. We look at December to March, for the 74 winters from 1950/51 to 2023/24. A low passes a place if its centre comes within 400 km.

The conditions are the NAO: how much deeper than usual the pressure is near Iceland, compared to the Azores. NOAA gives one value a month [@barnston1987]. Its standard deviation is about 1.

::::{figure}
:label: fig-xev-covariate-poisson-winters

:::{anywidget} figures/covariate_poisson.mjs
:css: figures/start.css

{
  "figure": "winters",
  "alt": "A map of the North Atlantic with the tracks of all lows of a winter, and circles of 400 kilometres around Iceland, Ireland and Portugal. In 2009/10, with a mean NAO of minus 1.9, 14 lows passed Iceland and 15 Portugal. In 2014/15, with plus 1.3, 34 passed Iceland and 4 Portugal"
}
:::

Change the winter, and follow the orange lines.
::::

Both winters had about the same number of lows on the map, 321 and 311. They only took different roads.

:::{aside}
**Where the data is from.** The tracks are those of Li (2026), found in the ERA5 reanalysis, with a licence that lets you use them (CC BY 4.0). The NAO is that of NOAA's Climate Prediction Center.
:::

(xev-covariate-poisson-idea)=
## The idea

**ELI5: ice cream.** A shop sells 20 ice creams on a normal day. On a hot day it's 40, and on a rainy one 5. If you only know the mean, the sales look wild. If you know the weather as well, each day is about what you'd expect. The sales are still random, but the wildness is gone. It was the weather all along.

The weather is the covariate. For our storms it's the NAO.

:::{prf:algorithm} A rate with covariates
:label: xev-covariate-poisson-alg

**Input:** the events of each month, and what we know about the month.

1. Write the logarithm of the rate as a level plus an effect for each covariate ([Step 1](#xev-covariate-poisson-step-1)).
2. Fit it. An effect of $\beta$ multiplies the rate by $e^{\beta}$ ([Step 2](#xev-covariate-poisson-step-2)).
3. For a new month, put its covariates in ([Step 3](#xev-covariate-poisson-step-3)).
4. Look at the spread that's left. If it's still too large, something is missing ([Step 4](#xev-covariate-poisson-step-4)).

**Output:** the effect of each covariate, and the number of events to expect.
:::

(xev-covariate-poisson-model)=
## A rate that follows the NAO

(xev-covariate-poisson-step-1)=
### Step 1: The effects multiply

Let $x_m$ be the NAO of month $m$. The rate during this month is

$$
\log \lambda_m = \beta_0 + \beta \, x_m
$$ (xev-covariate-poisson-eq-rate)

in lows per month. It's a [seasonal rate](#xev-seasonal-poisson-step-1) again, with the waves replaced by something that we measure. $\beta_0$ has its own value for December, January, February and March, so that the season can't be mistaken for the NAO.

Because of the logarithm, effects multiply. One more unit of the NAO multiplies the rate by $e^{\beta}$, whatever it was before. If $e^{\beta} = 1.27$, that's 27 % more lows.

:::{prf:assumption} The same effect at every value
:label: xev-covariate-poisson-a1
:enumerator: A1

From −2 to −1 the rate changes by the same factor as from 1 to 2.
:::

:::{prf:assumption} Nothing else matters
:label: xev-covariate-poisson-a2
:enumerator: A2

Once you know $x_m$, the lows come independently. This one is easy to break, and [Step 4](#xev-covariate-poisson-step-4) tests it.
:::

(xev-covariate-poisson-step-2)=
### Step 2: Fit it to the counts

The likelihood is that of [15.2](#xev-seasonal-poisson-step-2). The rate is constant within a month, so the integral is just a sum, and the exact day of a low doesn't matter. Only the count $n_m$ does:

$$
\log p = \sum_m \big( n_m \log \lambda_m - \lambda_m \big)
$$ (xev-covariate-poisson-eq-loglik)

People also call this *Poisson regression*. So if you've used that one, you've fitted a point process.

::::{figure}
:label: fig-xev-covariate-poisson-counts

:::{anywidget} figures/covariate_poisson.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "A dot for each of 296 winter months: across, its NAO from minus 3 to 2.2; upward, the lows within 400 kilometres. For Iceland the curve of the expected number rises from about 3 to 12. For Ireland it's flat at 3.3. For Portugal it falls from 3.6 to 0.4"
}
:::

Each dot is a month. Change the place, and point at the plot to read the curve.
::::

| Lows near | In 296 months | For one more unit of the NAO |
|---|--:|--:|
| Iceland | 1,988 | +27 % (+23 to +32) |
| Ireland | 971 | 0 % (−5 to +5) |
| Portugal | 358 | −35 % (−40 to −30) |
| anywhere on the map | 23,204 | 0 % (−1 to +1) |

Look at the last line. There are 78 lows a month on the whole map, and the NAO doesn't change that. **It doesn't make lows, it moves them.** If we fit every place by itself, we can see where to:

::::{figure}
:label: fig-xev-covariate-poisson-effect

:::{anywidget} figures/covariate_poisson.mjs
:css: figures/start.css

{
  "figure": "effect",
  "alt": "A map of the North Atlantic with a dot every five degrees. Blue dots, with more lows for a higher NAO, form a band from the Labrador Sea over Iceland to Norway, up to plus 31 percent. Orange dots, with fewer lows, form a band from the central Atlantic over the Azores and Iberia into the Mediterranean, down to minus 39 percent. Between them, over Ireland, the dots are grey"
}
:::

The effect at 178 places. Point at one for its number.
::::

Ireland sits on the hinge, so the NAO says nothing about it.

:::{dropdown} Code: the effect of the NAO on the lows near Portugal

```python
import io
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import (
    InhomogeneousPoissonProcess,
    PiecewiseConstantLogIntensity,
)

jax.config.update("jax_enable_x64", True)

# lows within 400 km of 41°N, 9°W: December to March, winter by winter from 1950/51 to 2023/24
digits = (
    "22311001312131020242121200111101203203212100111323506131132111200121013212"
    "31211121001132020010130114212131201210132101210000211100100001041010520431"
    "11000111310000430000211000301000521174002311120322002204100220112014100012"
    "31001100002210652251020000111502101102001111110011010020020201100120100212"
)
counts = np.array([int(d) for d in digits])

# the NAO of the same months, from NOAA
raw = urllib.request.urlopen("https://psl.noaa.gov/data/correlation/nao.data").read().decode()
nao = np.loadtxt(io.StringIO("\n".join(line for line in raw.splitlines()[1:] if len(line.split()) == 13)))
nao = {int(row[0]): row[1:] for row in nao}
x = np.array([[nao[y - 1][11], *nao[y][:3]] for y in range(1951, 2025)]).ravel()

months = len(counts)
season = jnp.tile(jnp.arange(4), months // 4)
# within a month the day doesn't matter, so every low gets the middle of its month
times = jnp.asarray(np.repeat(np.arange(months) + 0.5, counts))


def model(times):
    level = numpyro.sample("level", dist.Normal(1.0, 1.0).expand([4]).to_event(1))
    effect = numpyro.sample("effect", dist.Normal(0.0, 0.5))
    log_rate = level[season] + effect * x
    rate = PiecewiseConstantLogIntensity(jnp.arange(months + 1.0), log_rates=log_rate)
    process = InhomogeneousPoissonProcess(rate, float(months), integrated_intensity=jnp.exp(log_rate).sum())
    numpyro.factor("lows", process.log_prob(times, jnp.ones(times.shape, bool)))


run = MCMC(NUTS(model), num_warmup=500, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), times)
draws = run.get_samples()
print("one more unit multiplies the lows by", np.quantile(np.exp(draws["effect"]), [0.5, 0.05, 0.95]))

# Step 4: the spread that is left, over what a Poisson law allows
expected = np.exp(draws["level"].mean(0)[season] + draws["effect"].mean() * x)
print("spread with the NAO:", ((counts - expected) ** 2 / expected).sum() / (months - 5))
```
:::

The priors are wide: $\mathcal{N}(1, 1)$ for each level, and $\mathcal{N}(0, 0.5^2)$ for the effect, so a factor between 0.4 and 2.7 for one unit is no surprise.

(xev-covariate-poisson-step-3)=
### Step 3: What to expect this month

::::{figure}
:label: fig-xev-covariate-poisson-month

:::{anywidget} figures/covariate_poisson.mjs
:css: figures/start.css

{
  "figure": "month",
  "alt": "Bars with the chance of 0, 1, 2 and more lows near Portugal in a month with an NAO of minus 2: the highest bar is at 2 lows, and 5 or more have a chance of 9 percent. A dashed line for one rate in every month has its top at 1 low, and gives 0.8 percent. A slider changes the NAO"
}
:::

Move the slider. The dashed line is a rate that doesn't know the NAO.
::::

| | NAO of −2 | NAO of 0 | NAO of +2 |
|---|--:|--:|--:|
| lows near Iceland | 4.2 (3.9 to 4.6) | 6.8 (6.6 to 7.1) | 11.1 (10.3 to 12.0) |
| lows near Portugal | 2.4 (2.1 to 2.7) | 1.0 (0.9 to 1.1) | 0.4 (0.3 to 0.5) |
| 5 or more near Portugal | 9 % (6 to 14) | 0.4 % | 0.01 % |

Five lows near Portugal in one month are a lot. It happened 9 times in 296 months. **The mean changes by a factor of 6, and the chance of a bad month by a factor of 1,000.** That's how it always is with extremes: a moderate shift of the rate is a huge shift of the tail.

(xev-covariate-poisson-step-4)=
### Step 4: What is left over

For a Poisson law the variance is equal to the mean. So we take the squared distance of each count from what we expected, divide by what we expected, and average. If the rate is right, we get 1:

| Variance over mean | Only the season | + NAO | Usual |
|---|--:|--:|--:|
| Iceland | 1.45 | 1.08 | 0.87 to 1.14 |
| Portugal | 1.34 | 1.03 | 0.85 to 1.12 |
| Ireland | 1.37 | 1.38 | 0.87 to 1.14 |

For Iceland and Portugal the extra spread is gone. The storms seemed to come in clusters, and the reason was the NAO.

For Ireland it's not gone. **Its counts are as uneven as before, so something else moves its lows, and we didn't tell the rate.** We don't have to guess for long. The second pattern of the North Atlantic is the East Atlantic pattern, a bit like the NAO but moved to the south. If we add it, one unit means 17 % fewer lows near Ireland (−21 to −13), and the spread falls to 1.28. That's better, and still too much. Mailier and others did this for the whole hemisphere [@mailier2006]. For Europe they needed five patterns, and the NAO alone wasn't enough.

(xev-covariate-poisson-test)=
## Does it hold?

### On winters that it hasn't seen

We leave out 9 or 10 winters at a time, fit the others, and ask how likely the hidden counts were, compared to a rate that only knows the season:

| Gain on hidden winters | Iceland | Ireland | Portugal |
|---|--:|--:|--:|
| NAO of the same month | 63.5 nats | −2.2 nats | 43.0 nats |
| + East Atlantic pattern | 67.7 nats | 16.9 nats | 42.3 nats |
| NAO of the month before | 11.6 nats | −3.3 nats | 18.4 nats |

A covariate that doesn't help makes the prediction a bit worse, like the NAO for Ireland. So you can't just add everything.

Now the last line. In January you don't know the NAO of February yet. And the index is made from the pressure of the month, in which the lows themselves are a part. **So the first line explains a month, but it doesn't forecast it.** With the NAO of the month before you do have a forecast. It keeps less than a half of the gain for Portugal and less than a fifth for Iceland.

### Is the shape of the effect right?

[A1](#xev-covariate-poisson-a1) says that the curve is an exponential. We split the months into three groups and compare:

| Lows a month | NAO below −0.5 | in between | above 0.5 |
|---|--:|--:|--:|
| Iceland, counted | 4.9 | 7.3 | 8.4 |
| Portugal, counted | 1.9 | 1.0 | 0.6 |
| mean NAO of the group | −1.4 | 0.0 | +1.0 |

For Portugal the fitted curve gives 1.9, 1.0 and 0.7. For Iceland it gives 4.9, 6.9 and 8.8. So Iceland's curve should bend a little at the top. That makes sense, since there's only room for so many lows in a month. The distance of 400 km doesn't matter much either. With 300 or 500 km, the effect is +30 and +27 % for Iceland, and −35 and −36 % for Portugal.

### How many winters do you need?

We draw 1,000 records from the rate of Portugal, with an NAO that did happen, and fit them. In the second half of the table there's one more cause, which the model doesn't know:

| Winters | Range excludes "no effect" | Truth inside the 90 % range |
|---|--:|--:|
| **Only the NAO** | | |
| 10 | 87 % | 88 % |
| 20 | 99 % | 87 % |
| 74 | 100 % | 88 % |
| **And a hidden cause** | | |
| 10 | 78 % | 78 % |
| 20 | 98 % | 82 % |
| 74 | 100 % | 84 % |

A strong effect shows up in ten or twenty winters. But if something is missing, the ranges are too narrow, and 74 winters don't repair it. That's why you look at the [spread](#xev-covariate-poisson-step-4) before you trust them.

(xev-covariate-poisson-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-covariate-poisson-a1), the same effect | the rate saturates | groups off the curve | a bend, or [a Gaussian process](#xev-cox-process) |
| [A2](#xev-covariate-poisson-a2), nothing else | a cause is missing | variance over mean above 1 | another covariate, or [a random rate](#xev-cox-process) |
| [A2](#xev-covariate-poisson-a2), no memory | one low brings the next one | the same | [self-exciting events](#xev-ch16) |
| the covariate comes first | it's made from the events | a great fit, and a poor forecast | the value of the month before |

The two middle lines look the same in the counts. A family of lows on the same front and a hidden cause both give an uneven record. [Chapter 16](#xev-ch16) and [chapter 17](#xev-ch17) are about telling them apart.

(xev-covariate-poisson-which)=
## Which one to use

| You want | Use |
|---|---|
| to know why some months have more | covariates of the same month |
| a forecast | covariates that you know in time |
| the chance of a window in an average year | [the seasonal rate](#xev-seasonal-poisson). The covariates average out |
| ranges that you can trust | whatever brings the spread down to 1 |

If you remember one thing: **counts that are too uneven are a hint that the rate is missing something.**

Next is [sampling](#xev-poisson-sampling): how to draw events from any rate.

(xev-covariate-poisson-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $m$ | a winter month, from 1 to 296 | $\mathbb{N}$ | — |
| $x_m$ | the NAO of the month | $\mathbb{R}$ | — |
| $n_m$ | lows that passed the place in the month | $\mathbb{N}$ | — |
| $\lambda_m$ | the rate during the month | $\mathbb{R}_{>0}$ | lows per month |
| $\beta_0$ | the level, one for each of the four months | $\mathbb{R}^4$ | — |
| $\beta$ | the effect of the covariate on the log-rate | $\mathbb{R}$ | per unit of the NAO |

A **covariate** is something you measure beside the events and put into the rate. A **nat** is the unit of a log-probability with the natural logarithm.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-nao-storm-counts/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-nao-storm-counts). Sources: Li (2026), with modified Copernicus Climate Change Service information, and NOAA's Climate Prediction Center.
