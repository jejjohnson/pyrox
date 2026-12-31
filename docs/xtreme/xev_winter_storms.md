---
title: "24.4 · Winter storms and the NAO"
subtitle: "Extremes and events · Capstones"
short_title: "24.4 Winter storms and the NAO"
description: "How many gales does the North Sea get in a winter, how strong are they, and what does the NAO know about it? In 74 winters one unit of the NAO brings 48 % more gales, although no more lows pass. It makes them a bit stronger, too. We put number and strength into one marked process, ask it about the flood storm of 1953, and measure what a seasonal forecast of the NAO is worth."
label: "xev-winter-storms"
date: "2026-12-31"
keywords: ["winter storms", "North Sea", "gales", "NAO", "North Atlantic Oscillation", "marked point process", "Poisson process", "generalised Pareto", "covariate", "seasonal forecast", "return period", "flood of 1953", "ERA5", "pyrox-xtreme"]
abbreviations:
  NAO: North Atlantic Oscillation
  GPD: generalised Pareto distribution
---

+++ {"part": "abstract"}

Over 74 winters the wind in the middle of the North Sea passed gale force in 448 storms. The NAO, one number a month for how hard the westerlies blow, knows a lot about them. One unit more brings 48 % more gales (37 to 60) and makes them reach 12 % further above the line (4 to 20). The number of lows that pass stays the same. In a winter with an NAO of +1 a wind like that of the flood storm of 1953 comes once in 6 winters, and with −1 once in 47. The storm itself came between a January with −0.1 and a February with −1.0, which shows what an index can't promise. On hidden winters nearly all of the gain is in the number of storms. And we measure what a November forecast of the NAO would bring: about a sixth of what the index itself knows.

+++

(xev-winter-storms-problem)=
## The problem

In the night to 1 February 1953 a storm pushed the North Sea against the Dutch and the English coast. More than 2,000 people died. The question came at once, and the Dutch dikes are built on its answer: how often?

"Once in so many years" sounds as if all winters were alike. They aren't. In some years one low after the other comes in from the Atlantic, and in others the air stands still for weeks. A good part of that difference is in the North Atlantic Oscillation, the NAO: how much higher the pressure is at the Azores than in Iceland.

We've used the NAO twice. In [15.3](#xev-covariate-poisson) it moved the number of lows near Iceland and Portugal. In [7.2](#xev-nao-rain) it moved the rain of Seville. **Does it bring more gales to the North Sea, or stronger ones? How much does the risk change from winter to winter? And does it help to know that, if you have to forecast the NAO first?**

### Running example: a point in the North Sea

We take the hourly wind at 10 m height from ERA5 [@hersbach2020] at 56° N, 4° E, halfway between Denmark and Scotland, for December to March of 1950/51 to 2023/24. A *gale* is 17.2 m/s or more, force 8. A storm is a peak of the wind above that line. If two peaks are closer than 48 hours we keep the stronger one, as in [3.2](#xev-declustering).

::::{figure}
:label: fig-xev-winter-storms-gales

:::{anywidget} figures/winter_storms.mjs
:css: figures/start.css

{
  "figure": "gales",
  "alt": "Dots for 448 gales from 1951 to 2024, by year and strongest hourly wind from 17.2 to 27.4 metres per second. Dots from months with a positive NAO are orange, with a negative one blue. Most of the strong ones are orange, but the flood storm of 1953 with 24.8 is blue."
}
:::

Point at a storm. The ring is the flood storm of 1953.
::::

(xev-winter-storms-idea)=
## The idea

**ELI5: a bus stop on two kinds of days.** On school days more buses come, and the buses are also fuller. If you count the people that arrive, both matter. But they're two different facts, and you find them in two different ways: count the buses, and look into them.

Storms are the buses, and wind is the people in them. That's a marked process ([19.1](#xev-marks)): a rate for *when*, and a law for *how strong*. The NAO is allowed to change both.

:::{prf:algorithm} Number and strength, both with a covariate
:label: xev-winter-storms-alg

**Input:** hourly wind, one index a month.

1. Find the storms. Count them by month ([Step 1](#xev-winter-storms-step-1)).
2. Let the index move the rate ([Step 1](#xev-winter-storms-step-1)) and the size ([Step 2](#xev-winter-storms-step-2)).
3. Put them together: how often does a winter pass a height ([Step 3](#xev-winter-storms-step-3))?
4. On hidden winters, see which part earns its keep, and what a forecast of the index is worth ([Step 4](#xev-winter-storms-step-4)).

**Output:** a return period for the winter that's coming, not for the average one.
:::

(xev-winter-storms-steps)=
## Step by step

(xev-winter-storms-step-1)=
### Step 1: More gales, not more lows

::::{figure}
:label: fig-xev-winter-storms-months

:::{anywidget} figures/winter_storms.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "Bars for months in five groups of the NAO. Gales a month go from 0.7 below minus 1.5 to 2.8 above 1.5. A second view shows lows that pass within 400 kilometres, between 3.0 and 3.9 in every group"
}
:::

Look at both views.
::::

:::{prf:assumption} The number follows the index
:label: xev-winter-storms-a1
:enumerator: A1

$$
N_m \sim \mathrm{Poisson}\!\left(e^{\,\alpha_{c(m)} + \beta x_m}\right)
$$

with $N_m$ the gales of month $m$, $x_m$ its NAO, and a level $\alpha$ for each of the four calendar months $c$.
:::

One unit of the NAO multiplies the gales by $e^{\beta} = 1.48$ (1.37 to 1.60). A winter with −1 in all of its months has 4.1 gales, one with 0 has 6.1, and one with +1 has 9.0.

Now count something else at the same place: the lows whose centre comes within 400 km, from the tracks of [15.3](#xev-covariate-poisson). Their factor is 1.03 (0.98 to 1.08), so it could well be nothing. **Not more lows come close, but there are more gales.** Why? The NAO is a pressure difference, and wind follows pressure differences. With a high NAO the westerlies over the northern Atlantic are stronger, and a low sits on top of them. It could also be that the lows are deeper then, or that the gales belong to lows that pass further away than 400 km. We haven't matched gales and lows, so take this as a guess.

You could worry that it's something else that drifted in the same decades, since the NAO rose from the 1960s to the 1990s, and ERA5 had fewer and fewer blind spots. So we let the rate also drift from winter to winter. The factor of the NAO becomes 1.52 (1.39 to 1.65), so the drift isn't the reason.

(xev-winter-storms-step-2)=
### Step 2: And they are stronger

Uses [Step 1](#xev-winter-storms-step-1).

:::{prf:assumption} The size follows the index
:label: xev-winter-storms-a2
:enumerator: A2

$$
v - u \,\big|\, v > u \;\sim\; \mathrm{GPD}\!\left(\sigma\, e^{\gamma x_m},\; \xi\right)
$$

with $v$ the strongest hour of a storm, $u = 17.2$ m/s, and one shape for all.
:::

The scale grows by a factor of 1.12 (1.04 to 1.20) for one unit. The shape is −0.06 (−0.13 to 0.03), a light tail.

::::{figure}
:label: fig-xev-winter-storms-effects

:::{anywidget} figures/winter_storms.mjs
:css: figures/start.css

{
  "figure": "effects",
  "alt": "Factors for one unit more of the NAO, with ranges. Lows that pass 1.03, gales 1.48, how far a gale goes above the line 1.12. Winds of 15 metres per second and more 1.28, of 18.5 1.61, of 20 1.69"
}
:::

One is no change.
::::

The three grey rows are a check that doesn't need A2 at all. Take another line and count again. At 15 m/s the factor is 1.28, at 20 m/s it's 1.69. The higher the line, the more the NAO matters. That's just what you get when it moves the size as well as the number.

(xev-winter-storms-step-3)=
### Step 3: The flood storm, by winter

Uses [Step 1](#xev-winter-storms-step-1) and [Step 2](#xev-winter-storms-step-2).

Number times size gives how often a winter passes a height $z$, and one over it is the return period in winters:

$$
\Lambda(z \mid x) = \sum_{c} e^{\alpha_c + \beta x} \left[1 + \xi\, \frac{z - u}{\sigma e^{\gamma x}}\right]^{-1/\xi}
$$ (xev-winter-storms-eq-rate)

::::{figure}
:label: fig-xev-winter-storms-curves

:::{anywidget} figures/winter_storms.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Return period in winters against the strongest hour, on a logarithmic scale, for an NAO of minus 1, 0 and plus 1, and for an NAO that is not known. At the 24.8 metres per second of the flood storm of 1953 they are 47, 17, 6 and 13 winters"
}
:::

Point at a wind. The dashed line is 1953.
::::

| NAO of the winter | gales | a wind like in 1953, once in | once in 50 winters |
|---|--:|--:|--:|
| −1 | 4.1 (3.6 to 4.7) | 47 winters (19 to 154) | 24.9 m/s |
| 0 | 6.1 (5.6 to 6.6) | 17 (9 to 34) | 26.4 m/s |
| +1 | 9.0 (8.2 to 9.9) | 6.5 (3.9 to 11.7) | 28.0 m/s |
| not known | | 13 (8 to 24) | 26.9 m/s |

A factor of seven between two winters. (Two rare ones: 4 of the 74 had a mean of +1 or more, and 12 of −1 or less.) An insurer who writes one-year contracts would like to know that.

The table is about the *wind* at one point in the open sea. It isn't about the flood. In 1953 the wind came from the north-west for a long time, and on a spring tide. That made the water so high, not a record wind. It's number 5 in our list.

And here's the best part of the example. The storm peaked two hours into February, a month with an NAO of −1.0, and January had −0.1. So nothing in the index said "watch out". Three of the seven strongest storms came in months below zero. An index moves the odds. It doesn't sign a contract.

::::{figure}
:label: fig-xev-winter-storms-share

:::{anywidget} figures/winter_storms.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "How many times as often a wind comes in a winter with an NAO of plus 1 as with minus 1, against the wind. If only the number changed it would be 2.2 for all winds. With the size changing too it goes from 2.3 at 17.5 to 6 at 24 and about 9 at 26, with a range that opens widely"
}
:::

The blue line is what the number alone would do.
::::

(xev-winter-storms-step-4)=
### Step 4: What is a forecast worth?

Uses [Step 3](#xev-winter-storms-step-3).

First on hidden winters, every eighth at a time, with the NAO of each month known:

| the NAO moves | gain in 74 winters, nats |
|---|--:|
| the number | 35.3 (21 to 49) |
| the size | 2.4 (−1.8 to 6.7) |
| both | 37.7 (23 to 52) |

The number is where the information is. In the fit the effect on the size is there, but it's too small to show in the score of 448 storms. If you want to keep it simple, let the NAO move the rate only, and know that you're too low for the strongest winds in the wildest winters.

But that's with the index known, and in November nobody knows it. Seasonal forecasts have a correlation of about 0.62 with the *mean* of the winter [@scaife2014]. A single month follows its winter's mean with 0.69, so for a month there's about 0.42 left. What is that worth? We make forecasts with any skill we like, let the model average over what the NAO may still be, and score it on the hidden winters. The zero is somebody who only knows which values the NAO usually takes.

::::{figure}
:label: fig-xev-winter-storms-skill

:::{anywidget} figures/winter_storms.mjs
:css: figures/start.css

{
  "figure": "skill",
  "alt": "Nats gained in 74 hidden winters against the correlation of a forecast of the NAO. The curve is flat at first, 1 at 0.2, 5 at 0.42, 14 at 0.69 and 33 at 1. Two points mark a November forecast and a winter mean that is known"
}
:::

Move the skill.
::::

5 nats, of 33. And even if you knew the mean of the winter perfectly, it'd be roughly 14. (Roughly, since our made forecasts miss each month on its own, and a forecast of the winter misses all four in the same way.) The curve is bent: **the first half of the skill brings less than a quarter of the value.** That's no reason to throw the forecast away. It's a reason to not sell it as if it were the index.

:::{dropdown} Code: the marked process, for 1976 to 2024

```python
import icechunk
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.extraction import decluster_separation
from pyrox_xtreme.primitives import gpd_survival

jax.config.update("jax_enable_x64", True)
gale = 17.2  # m/s

# the hourly wind in the middle of the North Sea, from an open copy of ERA5
storage = icechunk.s3_storage(bucket="earthmover-icechunk-era5", prefix="era5_surface_aws", region="us-east-1", anonymous=True)
store = icechunk.Repository.open(storage).readonly_session("main").store
era5 = xr.open_zarr(store, group="temporal", consolidated=False)[["u10", "v10"]]
wind = era5.sel(latitude=56.0, longitude=4.0).load()
speed = np.hypot(wind.u10, wind.v10).sel(time=slice("1975-12", "2024-03"))
storms = decluster_separation(speed, gale, 48).to_series()
storms = storms[(storms > gale) & storms.index.month.isin([12, 1, 2, 3])]

# the NAO of each month (NOAA)
rows = pd.read_csv("https://psl.noaa.gov/data/correlation/nao.data", sep=r"\s+", skiprows=1, nrows=77, header=None, index_col=0)
nao = {(y, m): rows.loc[y, m] for y in range(1975, 2025) for m in range(1, 13)}
months = [(y, m) for y in range(1975, 2025) for m in (1, 2, 3, 12) if (1975, 12) <= (y, m) <= (2024, 3)]
x = jnp.array([nao[k] for k in months])
which = jnp.array([[12, 1, 2, 3].index(m) for _, m in months])
count = storms.groupby([storms.index.year, storms.index.month]).size().reindex(months, fill_value=0)
x_storm = jnp.array([nao[k] for k in zip(storms.index.year, storms.index.month)])


def model():
    level = numpyro.sample("level", dist.Normal(0.0, 1.0).expand([4]).to_event(1))
    number = numpyro.sample("number", dist.Normal(0.0, 0.5))
    numpyro.sample("count", dist.Poisson(jnp.exp(level[which] + number * x)), obs=jnp.array(count.values))
    scale = numpyro.sample("scale", dist.LogNormal(1.0, 1.0))
    size = numpyro.sample("size", dist.Normal(0.0, 0.5))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("excess", GeneralizedParetoDistribution(scale * jnp.exp(size * x_storm), shape), obs=jnp.array(storms.values - gale))


run = MCMC(NUTS(model), num_warmup=1000, num_samples=2000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0))
s = run.get_samples()
say = lambda v, f: "{1:{0}} ({2:{0}} to {3:{0}})".format(f, *np.quantile(np.asarray(v), [0.5, 0.05, 0.95]))
print(f"{len(storms)} gales in {len(months) // 4} winters")
print("one unit of the NAO: number times", say(jnp.exp(s["number"]), ".2f"), "and excess times", say(jnp.exp(s["size"]), ".2f"))
for state in (-1.0, 0.0, 1.0):
    many = jnp.exp(s["level"] + s["number"][:, None] * state).sum(1)
    flood = many * gpd_survival(24.8 - gale, s["scale"] * jnp.exp(s["size"] * state), s["shape"])
    print(f"NAO {state:+.0f}: {say(many, '.1f')} gales a winter, 24.8 m/s once in {say(1 / flood, '.0f')} winters")
```

This open copy of ERA5 starts in 1975, so these are 49 winters and not 74. They say 1.56 for the number and 1.17 for the size, both within the ranges above or close to them.
:::

(xev-winter-storms-check)=
## Does it hold?

**Is it Poisson?** Without the NAO the storms of a winter scatter 1.4 times as much as a Poisson process would. With it, 1.2 times. So about half of the clumping of storms into wild winters is the NAO, and the other half is left over. For that you'd take a hidden rate, as in [17.1](#xev-cox-process).

**Why does this one work, when the rate in [24.3](#xev-marine-heatwaves) failed?** There the events were spells that grew together. A storm takes a day or two, and the wildest of the 74 winters had 14 of them in 121 days. There's plenty of room.

**Real winds?** ERA5 is a mean over a square and an hour. A ship would have felt more. The *ratios* between winters don't care much, the m/s do.

(xev-winter-storms-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-winter-storms-a1), one number per month says it all | the storm track lies further north or south than the NAO tells | winters that scatter too much | more patterns, such as the East Atlantic one |
| [A1](#xev-winter-storms-a1), storms don't know each other | families of lows on one front | several storms in a week | [16.1](#xev-hawkes), or a longer gap |
| [A2](#xev-winter-storms-a2), one shape | another kind of storm on top | the largest lie off the line | look at them one by one |
| the past NAO is like the coming one | a changed climate | nothing in these data | climate models |

(xev-winter-storms-which)=
## Which one to use

| Your question | Take |
|---|---|
| which wind must a platform stand? | the row "not known". It stands there in all winters |
| how many repair ships for this winter? | an average over what the forecast leaves open, as in [Step 4](#xev-winter-storms-step-4) |
| why was last winter so wild? | the NAO as it came |
| is the storm track changing? | the lows, not the gales, and [a trend](#xev-linear-trend) |

If you remember one thing: **ask of every driver whether it brings more events or larger ones. Then ask who tells you the driver.**

Next in this chapter: [24.6](#xev-methane-source), where we don't even see all of the events.

(xev-winter-storms-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N_m$ | gales in month $m$ | $\mathbb{N}$ | — |
| $x_m$ | the NAO of the month | $\mathbb{R}$ | — |
| $\alpha_c$, $\beta$ | log of the rate in calendar month $c$, effect of the NAO | $\mathbb{R}$ | — |
| $v$, $u$ | strongest hour of a storm, and the line | $\mathbb{R}_{>0}$ | m/s |
| $\sigma$, $\gamma$, $\xi$ | scale, what the NAO does to it, shape | $\mathbb{R}_{>0}$, $\mathbb{R}$, $\mathbb{R}$ | m/s, —, — |
| $\Lambda(z \mid x)$ | storms above $z$ in a winter with an NAO of $x$ | $\mathbb{R}_{>0}$ | 1/winter |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seven-cases/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seven-cases). Sources: ERA5 from the Copernicus Climate Change Service through the open copy of [Open-Meteo](https://open-meteo.com/), the NAO from NOAA, and the tracks of the lows as in [15.3](#xev-covariate-poisson). All ranges are 90 % ranges.
