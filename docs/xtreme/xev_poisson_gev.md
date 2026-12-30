---
title: "5.4 · One model for both: the Poisson–GEV"
subtitle: "Extremes and events · the limit laws"
short_title: "5.4 The Poisson–GEV"
description: "A rate for how often, a tail for how large, and a GEV for the largest of the year. They're one model with three numbers. We put València's storms on a plane of time and size, count points in boxes, and get the GEV of a year from all 270 storms. Its numbers don't depend on the line. So you can compare fits at different lines, leave out missing days, and add 44 old years where only the largest storm was written down."
label: "xev-poisson-gev"
date: "2026-12-30"
keywords: ["extreme values", "point process", "Poisson process", "GEV", "GPD", "peaks over threshold", "annual maxima", "likelihood", "missing data", "historical records", "reparameterisation", "NUTS", "València", "rainfall", "NumPyro", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GPD: generalised Pareto distribution
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

By now we have three laws for the same storms: the GEV for the largest of each year, the generalised Pareto (GPD) for how far a storm passes the line, and a rate for how often. They aren't three laws. Put every storm as a point on a plane, time to the right and size up, and one Poisson process describes them all, with the three numbers of the GEV. That's the Poisson–GEV. For València it gives the same storm of 100 years as the rate and the tail of [5.3](#xev-rate-and-tail), 295 mm. But its numbers don't belong to a line any more. So fits at two lines can be compared, days without a reading drop out by themselves, and a year where you only know the largest storm fits into the same model.

+++

(xev-poisson-gev-problem)=
## The problem

Say you have a gauge that reports every day since 1982. For the 44 years before that, there's only a yearbook with the largest storm of each year. That's how it often is: the daily sheets are lost, or nobody typed them in.

What do you do? With the GEV of [chapter 4](#xev-ch4) you can use both parts, but you throw away every storm since 1982 that wasn't the largest of its year. With the GPD of [5.1](#xev-gpd) you keep those storms, but then you can't use the yearbook. It has no line and no rate.

There's a second, smaller annoyance. The scale of a GPD belongs to its line. Fit at 15 mm and it's 15 mm, fit at 60 and it's 41. So you can't compare two fits.

**We'd like one set of numbers that describes the rain itself, whatever line or list we happened to use.**

### Running example: València, by day and by year

The 270 storms above 26.5 mm of [5.1](#xev-gpd), and the 88 yearly maxima of [1.2](#xev-normal-tail). It's the same gauge, so this time we know what we lose when we hide a part.

(xev-poisson-gev-idea)=
## The idea

**ELI5: rain on a pavement.** It has just started to rain, and drops fall on the pavement. You can count them in different ways. How many are on this slab? How far does the first one lie from the wall? How long until a drop hits the red tile? Those are three questions with three answers, but there's only one thing to know: how densely the drops fall, and where. Know that, and you can answer all of them.

Here the pavement is a plane: time to the right, size up. Every storm is a drop. They fall thick at the bottom and thin at the top. **Counting in a box gives a rate, looking up from a line gives a GPD, and the highest drop of a year is a GEV.**

:::{prf:algorithm} One model for storms and maxima
:label: xev-poisson-gev-alg

**Input:** a record by day, declustered, with a line, and a list of maxima for years without days.

1. Three unknowns, those of the GEV of a year: $\mu$, $\sigma$ and $\xi$ ([Step 1](#xev-poisson-gev-step-1)).
2. For the days: one term for each storm, and one for all the quiet days ([Step 2](#xev-poisson-gev-step-2)).
3. For the years with only a maximum: the density of the GEV ([Step 4](#xev-poisson-gev-step-4)).
4. Add them up, and sample. If it's slow, cut the record in as many blocks as there are storms ([Step 5](#xev-poisson-gev-step-5)).

**Output:** the GEV of a year, from everything you have.
:::

(xev-poisson-gev-model)=
## The model

(xev-poisson-gev-step-1)=
### Step 1: Points on a plane

:::{prf:assumption} The storms are a Poisson process on the plane
:label: xev-poisson-gev-a1
:enumerator: A1

Above a high line, the number of storms in any box of time and size is Poisson, and boxes that don't overlap have nothing to do with each other.
:::

:::{prf:assumption} The years are alike
:label: xev-poisson-gev-a2
:enumerator: A2

The three numbers are the same at all times. Within a year they aren't, and [Step 3](#xev-poisson-gev-step-3) says when that matters.
:::

Then all we need is the expected number in each box. For one year, and everything above $z$, it's

$$
\Lambda(z) = \left[ 1 + \xi \, \frac{z - \mu}{\sigma} \right]^{-1/\xi}
$$ (xev-poisson-gev-eq-intensity)

and for $n$ years it's $n \Lambda(z)$. We met this in [5.1](#xev-gpd-step-4). It's written with the $\mu$ and $\sigma$ of the GEV, and that's the whole trick. Look at $z = \mu$: there $\Lambda = 1$. **So the location is the size that's passed once a year on average.** For València that's 52 mm.

::::{figure}
:label: fig-xev-poisson-gev-plane

:::{anywidget} figures/poisson_gev.mjs
:css: figures/start.css

{
  "figure": "plane",
  "alt": "The 270 storms as dots, time from 1938 to 2025 to the right and size up. A box covers 1970 to 1999 above 75 millimetres. The law expects 13.7 storms in it and there were 11"
}
:::

Set the box, in time and in size. The law was fitted once, and it has to be right for all of them.
::::

Try a wide low box, then a narrow high one. The count should be off by about the root of what you expect, and mostly it's less.

Now ask the plane our three old questions:

| Question | Answer | Law |
|---|---|---|
| How many storms above $u$ in a year? | Poisson with the mean $\Lambda(u)$ | the rate $\lambda$ of [5.3](#xev-rate-and-tail-step-1) |
| A storm is above $u$. How far does it go? | $\Lambda(u + e) / \Lambda(u)$ | the GPD of [5.1](#xev-gpd), with the scale $\tilde\sigma = \sigma + \xi (u - \mu)$ |
| Is a whole year below $z$? | the box above $z$ is empty, $\mathrm{e}^{-\Lambda(z)}$ | the GEV of [4.1](#xev-three-types) |

Three numbers, three laws.

(xev-poisson-gev-step-2)=
### Step 2: The likelihood

What does the model say about a record of $n$ years, with $K$ storms above the line and sizes $y_j$? A Poisson process has two terms: how dense it is at each point, and minus how many points you expected in all.

$$
\ell(\mu, \sigma, \xi) = \sum_{j=1}^{K} \log\!\big[ -\Lambda'(y_j) \big] \;-\; n \, \Lambda(u)
$$ (xev-poisson-gev-eq-likelihood)

with the density in size

$$
-\Lambda'(y) = \frac{1}{\sigma} \left[ 1 + \xi \, \frac{y - \mu}{\sigma} \right]^{-1/\xi - 1}
$$ (xev-poisson-gev-eq-density)

The second term is easy to forget. It's what the *quiet* days say. A day on which nothing happened tells you that the rate can't be too high.

Is this the same as a rate and a tail? Multiply a Poisson for the count with a GPD for each excess, put in $\lambda = \Lambda(u)$ and $\tilde\sigma = \sigma + \xi(u - \mu)$, and it's {eq}`xev-poisson-gev-eq-likelihood` again, plus a number that doesn't depend on the parameters. We checked it at three very different laws, and the number is the same.

So why bother? The answer is the same, 295 mm (221 to 435) against 294 in [5.3](#xev-rate-and-tail). What's new is what you can do with it.

:::{dropdown} Code: storms and quiet days in one model

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.extraction import decluster_runs, quantile_threshold
from pyrox_xtreme.primitives import gev_log_prob, gev_point_process_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# every day in València, from NOAA's GHCN-Daily
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(table.DATE))
rain = rain.reindex(pd.date_range("1938-01-01", "2025-12-31"))
rain = xr.DataArray(rain.to_numpy(), coords={"time": rain.index.to_numpy()}, dims="time")

u = quantile_threshold(rain, 0.99)
storms = decluster_runs(rain.fillna(0.0), u, min_separation=2).dropna("time")
measured = rain.dropna("time")  # a day without a reading says nothing
top = jnp.asarray(rain.groupby("time.year").max().values)


def model(peaks, quiet, maxima=None):
    loc = numpyro.sample("loc", dist.Normal(60.0, 40.0))
    scale = numpyro.sample("scale", dist.HalfNormal(50.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    law = (loc, scale, shape)
    # days with a storm
    numpyro.factor("storms", gev_point_process_log_prob(peaks, u, *law, steps_per_block=365.25))
    # the quiet days all say the same, so one step stands for all of them
    numpyro.factor("quiet", gev_point_process_log_prob(u, u, *law, steps_per_block=365.25 / quiet))
    if maxima is not None:  # years of which we only know the largest storm
        numpyro.factor("years", gev_log_prob(maxima, *law).sum())


def fit(*data):
    start = {"loc": 60.0, "scale": 30.0, "shape": 0.1}  # here every storm is possible
    kernel = NUTS(model, target_accept_prob=0.9, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), *data)
    post = run.get_samples()
    z = gev_return_level(100.0, post["loc"], post["scale"], post["shape"])
    low, middle, high = np.quantile(z, [0.05, 0.5, 0.95])
    return f"location {np.median(post['loc']):.0f} mm, 100-year storm {middle:.0f} mm ({low:.0f} to {high:.0f})"


def since(year):
    peaks = storms.values[storms.time.dt.year >= year]
    return jnp.asarray(peaks), int((measured.time.dt.year >= year).sum()) - len(peaks)


print("all days:           ", fit(*since(1938)))
print("days since 1982:    ", fit(*since(1982)))
print("and 44 older maxima:", fit(*since(1982), top[:44]))
```

If your line or your parameters change from day to day, no two days say the same. Then hand the function the whole record, one value per day with the storms at their peaks and zeros in between, a line for each day, and `mask=` for the days without a reading.
:::

(xev-poisson-gev-step-3)=
### Step 3: What moves with the line, and what doesn't

$\mu$, $\sigma$ and $\xi$ describe a year. The line isn't in there. It only says which storms we look at. The GPD's scale $\tilde\sigma$ does have the line in it. Fit at seven lines and compare:

::::{figure}
:label: fig-xev-poisson-gev-moves

:::{anywidget} figures/poisson_gev.mjs
:css: figures/start.css

{
  "figure": "moves",
  "alt": "The location and the scale of the year, and the scale of the excess, fitted at seven lines from 15 to 60 millimetres, with their 90 per cent ranges. The location stays near 52. The scale of the excess climbs from 15 to 41. The scale of the year stays at 26 up to a line of 26.5 and climbs to 41 at 60, where its range is wide"
}
:::

Point at a line. Then look at the shape.
::::

- The **GPD's scale** climbs from 15 to 41 mm. It has to, with a heavy tail ([5.1](#xev-gpd-step-2)). It's an exact consequence of moving the line, and says nothing about the rain.
- The **location** stays: 51, 52, 52, 53, 53, 53, 48 mm.
- The **scale of the year** stays at 26 mm up to our line. After that it climbs too, and the shape falls. That isn't the line, it's the rain. It's the bend of [5.2](#xev-picking-threshold), and here you see it for what it is, because the numbers *should* have stayed.

**Can the line move with the season, then?** Large storms come from September to November, so you may want a line of 45 mm there and one of 20 mm in the other months. In the likelihood that's easy. Only the $u$ in the quiet term changes, day by day:

$$
n \, \Lambda(u) \;\longrightarrow\; \frac{1}{365.25} \sum_{t} \Lambda(u_t)
$$ (xev-poisson-gev-eq-moving)

But look at what the law of the whole year says about those storms, before you use it:

| Line | Season | It expects | There were |
|--:|---|--:|--:|
| 45 mm | September to November | 29 (19 to 39) | **60** |
| 20 mm | the other months | 289 (245 to 339) | **216** |

Autumn has twice as many large storms as it should, and the rest of the year too few small ones. With one line for all days nobody asks *when* a storm came, and the two errors cancel. With a line that moves they don't, and the fit goes wrong without a word. **If the line moves, the law has to move too.**

:::{note}
So [A2](#xev-poisson-gev-a2) is false within a year, and we get away with it because the line stands still. How to let $\mu$ and $\sigma$ follow the season comes in [7.4](#xev-harmonics). The function takes a value for each day for the line and for all three numbers.
:::

(xev-poisson-gev-step-4)=
### Step 4: Add the yearbook

Now the 44 years with only a maximum. The model already knows what to say about them: the largest of a year is a GEV with the *same* $\mu$, $\sigma$ and $\xi$. So we add its log-density $\log g$ for each of the old years $i$:

$$
\ell = \ell_{\text{since 1982}} + \sum_{i=1938}^{1981} \log g(m_i \mid \mu, \sigma, \xi)
$$ (xev-poisson-gev-eq-mixed)

That's all. No weights to choose, no units to convert.

::::{figure}
:label: fig-xev-poisson-gev-ways

:::{anywidget} figures/poisson_gev.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "On top, what each fit gets to see: 88 yearly maxima, all 270 storms, the 143 storms since 1982, or those and 44 older maxima. Below, the storm against how often it comes, with a 90 per cent range. The storm of 100 years is 261, 295, 250 and 274 millimetres"
}
:::

Choose a record. The grey band is what all 270 storms say.
::::

| The model sees | Storm of 100 years | Range |
|---|--:|--:|
| the days since 1982 | 250 mm | 185 to 394 mm |
| **and the 44 older maxima** | **274 mm** | 211 to 394 mm |
| all days, 270 storms | 295 mm | 221 to 435 mm |
| only the 88 maxima | 261 mm | 203 to 376 mm |

The days since 1982 don't have the storm of 1956. The yearbook does, and it moves the answer half of the way to what we'd have got from all days. The lower end goes from 185 to 211 mm: after 1956 you can't believe in a small 100-year storm any more.

You might wonder about the last row. Don't 88 numbers give a *narrower* range than 270 here, 173 against 213 mm? They do, but not because they know more. The storms give a heavier tail, and a heavier tail makes everything wider. On made-up records, where both see the same truth, the storms win, by a little: 142 mm against 151.

(xev-poisson-gev-step-5)=
### Step 5: If the sampler is slow

There's one thing to watch out for. The three numbers belong to a *year*, and that was a choice. You could take the largest storm of ten years, or of a month. It's the same model with other numbers:

$$
\begin{aligned}
\sigma_m &= \sigma \, (n/m)^{\xi} \\
\mu_m &= \mu + \frac{\sigma_m - \sigma}{\xi}
\end{aligned}
$$ (xev-poisson-gev-eq-blocks)

for a record of $n$ years cut in $m$ blocks. And how hard it is to sample depends on that choice.

::::{figure}
:label: fig-xev-poisson-gev-blocks

:::{anywidget} figures/poisson_gev.mjs
:css: figures/start.css

{
  "figure": "blocks",
  "alt": "300 draws from the posterior, the location of a block against its scale. With 88 blocks of a year they lie on a rising diagonal, correlation 0.78. With 270 blocks they're a round cloud, correlation about 0.1, and with 1,000 blocks they lie on a falling diagonal, correlation −0.9"
}
:::

Move the slider from 10 to 1,000 blocks. The law never changes, only the numbers that describe it.
::::

With blocks of a year, $\mu$ and $\sigma$ pull on each other. With 1,000 blocks they do too, the other way round. In between there's a place where they don't care about each other, and it's close to **as many blocks as there are storms** [@sharkey2017].

| Blocks | Correlation | Steps per draw | Independent draws from 1,000 gradients |
|--:|--:|--:|--:|
| 88, a year each | 0.79 | 12 | 34 |
| 270, one per storm | 0.13 | 8 | 67 |

It's twice as fast, for one changed number: `steps_per_block` becomes the days of the record divided by the number of storms. Then turn the draws back into years with {eq}`xev-poisson-gev-eq-blocks`. Here we didn't need it. With a season and a trend in $\mu$ you may be glad to have it.

The prior has to follow. Ours is on the numbers of the year, so for the 270 blocks we compute those first, and add the Jacobian of the change, $\xi \log(m/n)$. Forget that and you've changed the prior, not only the numbers.

(xev-poisson-gev-test)=
## Does it hold?

### What if days are missing?

Gauges fail. We make 240 records of 88 years from a law whose 100-year storm is 267 mm, and throw away 30 % of the days at random. Then we ask three ways: the largest of what's left of each year, the storms with the missing days treated as dry, and the storms with those days left out by the mask.

| Record | Fit | Middle | The 90 % range holds the truth |
|---|---|--:|--:|
| whole | yearly maxima | 254 mm | 88 % |
| whole | storms | 254 mm | 87 % |
| 30 % missing | yearly maxima | **228 mm** | 80 % |
| 30 % missing | storms, a gap counts as dry | **227 mm** | 80 % |
| 30 % missing | **storms, with the mask** | 250 mm | **87 %** |

A yearly maximum can't tell you that the largest storm fell into a gap. It's just a smaller number. So with holes the levels are too low, by another 26 mm. The same happens when you count a missing day as a dry one. With the mask, a day without a reading adds nothing to either term of {eq}`xev-poisson-gev-eq-likelihood`, and only the range gets wider.

(All of them are a bit low, also on the whole records. That's the prior on the shape, which prefers zero, as in [5.2](#xev-picking-threshold-test).)

:::{warning}
That works if the gaps come at random. If the gauge fails *because* of the storm, because it's flooded or blown away, the largest storms are the ones you miss, and no mask helps.
:::

In València only 1 % of the days are missing, so it makes no difference there. In the code above, a missing day is left out. In the numbers of this page it's counted as dry, as in the rest of the chapter.

(xev-poisson-gev-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| every day is in the record | you only gave it the storms, and no quiet days | a rate that's far too high | hand it all days, or the number of quiet ones |
| [A1](#xev-poisson-gev-a1), boxes don't know of each other | days of one storm, stormy winters | counts that scatter more than their root | [decluster](#xev-declustering), or a rate that follows [a driver](#xev-covariate-poisson) |
| [A2](#xev-poisson-gev-a2), alike | a trend, or a season | too many storms on one side of the plane | let $\mu_t$ move ([8](#xev-ch8)) |
| the line is high enough | ordinary rain is in the list | $\mu$, $\sigma$ and $\xi$ move with the line | [5.2](#xev-picking-threshold) |
| the yearbook is right | the old maximum is of another kind, by hour or by another gauge | old and new years disagree | an offset for the old gauge |
| every storm is possible at the start | the first guess of the sampler has a ceiling below 1956 | $-\infty$, and chains that don't move | start with $\xi > 0$ and a large $\sigma$ |

(xev-poisson-gev-which)=
## Which one to use

| You have | Use |
|---|---|
| yearly maxima and nothing else | the GEV ([4.1](#xev-three-types)) |
| days, and one fixed line | a rate and a GPD ([5.3](#xev-rate-and-tail)). It's the same model in two easy pieces |
| days, and a line that moves with the season | the Poisson–GEV, with a law that moves too |
| days for some years, maxima for others | the Poisson–GEV |
| gaps | the Poisson–GEV with a mask |
| a trend in the size of storms | the Poisson–GEV. $\mu_t$ means the same thing at every line |

If you remember one thing: **the GEV, the GPD and the rate are three views of the same points.** Describe the points, and you can use whatever part of them somebody wrote down.

That's the end of the chapter. We've used the posterior all along and never asked what else we could do. [Chapter 6](#xev-ch6) does: maximum likelihood, priors, and records that are too short for either.

(xev-poisson-gev-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $u$, $u_t$ | the line, and the line on day $t$ | $\mathbb{R}_{\ge 0}$ | mm |
| $y_j$, $K$ | peak of storm $j$, and how many there are above the line | $\mathbb{R}$, $\mathbb{N}$ | mm, — |
| $m_i$ | largest storm of year $i$ | $\mathbb{R}$ | mm |
| $n$ | length of the record | $\mathbb{R}_{>0}$ | years |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV of a year | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $\tilde\sigma$ | scale of the GPD at the line $u$ | $\mathbb{R}_{>0}$ | mm |
| $\Lambda(z)$ | storms a year that pass $z$ | $\mathbb{R}_{\ge 0}$ | 1/year |
| $g$ | density of the GEV | $\mathbb{R}_{\ge 0}$ | mm⁻¹ |
| $m$, $\mu_m$, $\sigma_m$ | number of blocks, and the location and scale of one | $\mathbb{N}$, $\mathbb{R}$, $\mathbb{R}_{>0}$ | —, mm, mm |

:::

:::{dropdown} Words

- **Point process**: a law for points that fall at random in time, or on a plane.
- **Poisson–GEV**, or the point-process model of extremes: the storms above a line are a Poisson process whose yearly maximum is a GEV [@smith1989; @coles2001].
- **Reparameterisation**: the same model with other numbers, so that a sampler finds it easier.
- **Mask**: marks the steps where nothing was measured.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-peaks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-peaks). Source of the days: NOAA [@menne2012].
