---
title: "7.2 · Circulation: the NAO and winter rain"
subtitle: "Extremes and events · covariates and trends"
short_title: "7.2 The NAO and winter rain"
description: "In Seville, one unit more of the North Atlantic Oscillation takes 22 mm off the wettest five days of the winter. We build the location of a GEV from a design matrix, read off a return level for a winter whose index is known and for a winter we know nothing about, and ask what a forecast of the index would be worth. The index explains a lot of the past winters. For the next one it helps only as far as you can predict it."
label: "xev-nao-rain"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "covariate", "design matrix", "North Atlantic Oscillation", "NAO", "winter rain", "return level", "seasonal forecast", "Seville", "Iberia", "E-OBS", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NAO: North Atlantic Oscillation
  EA: East Atlantic pattern
  E-OBS: daily maps of Europe, made from the readings of weather stations
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

In [7.1](#xev-warming) the location followed the globe, which only goes up. The winds over the Atlantic are another kind of driver: they swing from one winter to the next. In Seville, one unit more of the North Atlantic Oscillation takes 22 mm off the wettest five days of the winter, and that's a third. We put it into a GEV with a design matrix, so that it's easy to add a second driver, and there we find a surprise: the globe matters only once the NAO is in. Then we read off return levels. If you know the index of a winter, the 100-year level is anything between 127 and 194 mm. If you don't, you average over the winters, and you get 162 mm. So what is the index good for? For explaining the past, and for a forecast, if somebody can tell you the index in autumn.

+++

(xev-nao-rain-problem)=
## The problem

The winter of 2009/10 was very wet in Andalusia. The Guadalquivir left its bed and flooded the plain between Córdoba and Seville. In the cell of Seville the wettest five days had 148 mm. Five years later, in 2014/15, it was 48 mm.

Those two winters weren't just lucky and unlucky. In the first one the storms of the Atlantic came to Iberia, one after the other. In the second they all went to Scotland and Norway. We saw this in [15.3](#xev-covariate-poisson), where we counted the storms. Now we ask what it does to the *extremes* of the rain.

There's one number that says where the storms go: the **North Atlantic Oscillation**, NAO for short. It compares the air pressure near Iceland with that near the Azores [@barnston1987]. If the difference is larger than usual the index is positive, the winds are strong, and they carry the storms to the north. If it's small the index is negative, and the storms come to us.

### Running example: five days of rain in Seville

We use the daily rain of the E-OBS maps [@cornes2018], in the cell of Seville, for the 76 winters from 1950/51 to 2025/26. A winter is December to February, and we give it the year of its January. From each winter we keep the most rain in **five days in a row**. One wet day fills the gutters. It takes several of them to fill a river. All ranges are 90 % ranges.

::::{figure}
:label: fig-xev-nao-record

:::{anywidget} figures/nao.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Above, dots from 1951 to 2026: the rain of every five days of each winter in grey, and the wettest five days in black, between 12 and 179 millimetres. Below, the North Atlantic Oscillation of each winter as bars from minus 2.1 to plus 1.4. The two wettest winters, 1963 and 2010, have the two lowest bars"
}
:::

Point at a winter, above or below. The two wettest ones have the two lowest indices.
::::

(xev-nao-rain-idea)=
## The idea

**ELI5: the garden hose.** Somebody waters the street with a hose and swings it to the left and to the right. You stand on the right. How wet you get depends a bit on luck, and a lot on where the hose points. If you only note how wet you were, it looks random. If you also note where the hose pointed, most of it makes sense.

The NAO tells you where the hose points. The storms are the water. Iberia stands on one side and Scotland on the other.

What's new compared to the globe? The hose swings back. So the question "which winter?" has three answers, and we'll need all three:

- a winter that's over, and you know its index;
- a winter that's coming, and you know nothing;
- a winter that's coming, and somebody gives you a forecast.

:::{prf:algorithm} A GEV with several drivers
:label: xev-nao-rain-alg

**Input:** the maximum of each winter, and one or more covariates.

1. Put the covariates side by side as the columns of a matrix, with a column of ones in front ([Step 1](#xev-nao-rain-step-1)).
2. Fit one effect for each column, the scale and the shape ([Step 2](#xev-nao-rain-step-2)).
3. If the covariate is known, put it in and read off the level. If it isn't, average the chance over the covariates that can come ([Step 3](#xev-nao-rain-step-3)).

**Output:** the effect of each driver, and a return level for the winter you ask about.
:::

(xev-nao-rain-model)=
## A location built from columns

(xev-nao-rain-step-1)=
### Step 1: The design matrix

Let $y_t$ be the wettest five days of winter $t$. With one driver we could write $\mu_t = \beta_0 + \beta_1 x_t$, as before. With two or three it's easier to stack them:

$$
\begin{aligned}
y_t &\sim \mathrm{GEV}(\mu_t, \sigma, \xi) \\
\boldsymbol{\mu} &= \mathbf{X} \boldsymbol{\beta} \\
\mathbf{X} &= \begin{bmatrix} 1 & x_{1,1} & \cdots & x_{1,D} \\ \vdots & \vdots & & \vdots \\ 1 & x_{N,1} & \cdots & x_{N,D} \end{bmatrix}
\end{aligned}
$$ (xev-nao-rain-eq-model)

A row is a winter, a column is a driver. The column of ones carries the level that all winters share. In pyrox-xtreme it's `design_matrix(covariates)`, which does nothing more than put the ones in front.

It's a small thing, but it changes how you work. **To try another driver you add a column, and the rest of the model stays as it is.**

:::{prf:assumption} The drivers add up
:label: xev-nao-rain-a1
:enumerator: A1

Each driver moves the location by its effect times its value, whatever the others do.
:::

:::{prf:assumption} The effect is the same in all winters
:label: xev-nao-rain-a2
:enumerator: A2

One unit of the NAO did in 1960 what it does in 2020.
:::

:::{prf:assumption} The winters to come are like the ones we had
:label: xev-nao-rain-a3
:enumerator: A3

The NAO of a future winter is drawn from the 76 values that we've seen. We need it only for the level of an unknown winter.
:::

(xev-nao-rain-step-2)=
### Step 2: What each column gets

First the fit with the NAO alone. To have the same priors in wet and dry places, we measure the rain in units of the mean of the 76 maxima, 68.8 mm in Seville. Then the priors are $\mathcal{N}(1, 1)$ for $\beta_0$, $\mathcal{N}(0, 0.5^2)$ for each effect, a half-normal of 1 for the scale and $\mathcal{N}(0, 0.2^2)$ for the shape.

| | Ones only | Ones and the NAO |
|---|--:|--:|
| effect of one unit of the NAO | — | **−22 mm** (−28 to −15) |
| scale $\sigma$ | 30 mm (26 to 36) | 26 mm (22 to 31) |
| shape $\xi$ | −0.06 (−0.19 to 0.11) | −0.09 (−0.24 to 0.09) |
| hidden winters, against ones only | 0 | **+11.5 nats** |

The hidden winters are those of [7.1](#xev-warming-step-4): every eighth is left out, and the fit has to say how likely it was. The index earns its place.

::::{figure}
:label: fig-xev-nao-against

:::{anywidget} figures/nao.mjs
:css: figures/start.css

{
  "figure": "against",
  "alt": "The wettest five days of each winter against its index, from minus 2.4 to 1.8. The typical winter falls from 115 to 21 millimetres, and the 100-year level from 203 to 109. The two wettest winters, 179 and 148 millimetres, are at the far left"
}
:::

Move the slider to an index.
::::

Now we add columns. Two candidates:

- the **East Atlantic pattern** (EA), the second pattern of the air pressure over the Atlantic. In 15.3 it helped to count the storms near Ireland;
- the **globe** of [7.1](#xev-warming), counted from its mean.

::::{figure}
:label: fig-xev-nao-columns

:::{anywidget} figures/nao.mjs
:css: figures/start.css

{
  "figure": "columns",
  "alt": "The columns of the design matrix as strips of 76 colours, one for each winter, and below them the location that they add up to, with the maxima as dots. The NAO flickers between blue and orange. The globe goes from blue to orange in one long sweep"
}
:::

Choose the columns. Each strip is a column of the matrix, with its effect above it, and the purple line is their sum.
::::

| Columns, next to the ones | Effect of the NAO | Effect of the other | Hidden winters |
|---|--:|--:|--:|
| NAO | −22 mm | — | +11.5 nats |
| NAO, EA | −22 mm | −4 mm (−12 to 4) | +11.1 nats |
| globe | — | −9 mm per °C (−27 to 9) | −0.5 nats |
| NAO, globe | −25 mm | **+17 mm per °C** (1 to 32) | +13.1 nats |

The East Atlantic pattern does nothing for Seville. Fine, we leave it out.

But look at the globe. By itself it's useless, and if anything the wet spells get *smaller*. Next to the NAO it changes its sign: the wet spells get larger, by 17 mm for each degree. How can that be?

The NAO isn't quite free of the globe. It was mostly low in the 1960s and mostly high since 1990, and the two have a correlation of 0.46. So two things happened at once. The storms moved away, which makes Seville drier. And the storms that do come bring more rain. If you only look at the globe, the two cancel. **An effect in a design matrix means "with the other columns held fixed". Change the columns, and you change the question.**

Don't bet the house on those 17 mm. The gain is 1.6 nats, the range nearly touches zero, and we've tried three columns to find it. Warm air holds about 7 % more water per degree, and this would be 25 %. But it shows how a driver that you leave out can hide another one. It works the other way round too, and [7.3](#xev-far-drivers) has a case where a driver takes the credit for something else.

:::{dropdown} Code: the design matrix and the fit

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import design_matrix, gev_return_level, nonstationary_return_level

jax.config.update("jax_enable_x64", True)
read = lambda s: jnp.array([float(v) for v in s.split()])

# the wettest five days of each winter from 1950/51 to 2025/26 in the cell of Seville, mm (E-OBS 34.0e)
rain = read("""
73.1 42.5 51.4 95.0 88.8 43.2 35.2 36.0 121.8 91.4 21.2 122.0 178.7 94.1 65.3 49.6 50.3 62.4 102.2
121.1 46.1 96.1 50.2 81.2 65.9 62.2 96.2 108.0 84.5 39.4 11.6 86.6 18.1 69.3 114.0 74.6 73.2 109.0
35.9 90.7 53.5 42.7 20.9 41.1 39.1 113.4 125.0 113.1 30.6 15.6 95.9 46.0 36.0 101.1 42.8 70.4 30.6
35.7 96.8 147.9 99.4 14.0 44.8 46.9 47.9 27.7 35.1 58.8 26.0 75.7 67.7 109.4 69.2 90.8 75.5 84.9
""")
# the NAO of each winter, the mean of December to February (NOAA)
nao = read("""
-0.37 0.11 -0.54 -0.07 -1.27 -0.80 0.13 -0.92 -0.64 -1.43 0.00 -0.36 -1.94 -1.85 -1.03 -1.13 -0.40
-0.93 -1.69 -0.78 -1.06 0.07 0.05 0.22 0.11 -0.09 -1.43 -1.23 -1.62 -0.31 0.38 -0.27 0.62 0.66 -1.16
-0.23 -0.76 0.44 1.05 0.24 0.45 0.15 0.61 0.71 1.07 -0.94 -0.33 -0.53 0.33 1.02 -0.26 -0.02 -0.34
-0.32 0.59 -0.18 -0.03 0.38 -0.42 -2.12 -0.99 1.05 -0.33 0.56 1.42 0.99 0.36 1.08 0.18 1.02 -0.82
0.79 0.44 0.74 0.42 -0.43
""")
# the globe of the year before, a mean over four years, from the mean of the record, °C (NOAAGlobalTemp 6.1)
globe = read("""
-0.38 -0.39 -0.37 -0.33 -0.32 -0.34 -0.40 -0.41 -0.37 -0.32 -0.28 -0.27 -0.28 -0.29 -0.33 -0.37 -0.39
-0.41 -0.37 -0.33 -0.31 -0.33 -0.30 -0.28 -0.31 -0.29 -0.32 -0.31 -0.27 -0.22 -0.13 -0.10 -0.09 -0.06
-0.09 -0.13 -0.12 -0.11 -0.06 -0.03 0.02 0.04 0.00 0.00 -0.03 -0.01 0.01 0.07 0.14 0.13 0.14 0.15 0.15
0.20 0.23 0.27 0.28 0.28 0.28 0.28 0.30 0.29 0.32 0.32 0.33 0.40 0.49 0.55 0.59 0.61 0.62 0.60 0.61
0.65 0.71 0.78
""")
unit = rain.mean()


def model(X, y):
    columns = X.shape[1]
    middle, wide = jnp.zeros(columns).at[0].set(1.0), jnp.full(columns, 0.5).at[0].set(1.0)
    beta = numpyro.sample("beta", dist.Normal(middle, wide).to_event(1))
    scale = numpyro.sample("scale", dist.HalfNormal(1.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("rain", GeneralizedExtremeValueDistribution(X @ beta, scale, shape), obs=y)


def fit(covariates):
    X = design_matrix(covariates)  # (winter, 1 + covariate)
    start = {"beta": jnp.zeros(X.shape[1]).at[0].set(0.8), "scale": 0.5, "shape": 0.0}
    run = MCMC(NUTS(model, init_strategy=init_to_value(values=start)), num_warmup=1000,
               num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), X, rain / unit)
    return X, run.get_samples()


def show(name, values):
    low, mid, high = np.quantile(unit * values, [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.0f} mm ({low:.0f} to {high:.0f})")


X, draws = fit(jnp.stack([nao, globe], axis=1))
show("NAO, with the globe held fixed", draws["beta"][:, 1])
show("globe, with the NAO held fixed", draws["beta"][:, 2])

X, draws = fit(nao)
beta, scale, shape = draws["beta"], draws["scale"], draws["shape"]
show("NAO, alone", beta[:, 1])
for index in (-2.0, 1.0):  # a winter whose index is known
    level = gev_return_level(100.0, beta[:, 0] + beta[:, 1] * index, scale, shape)
    show(f"100-year level, index of {index:+.0f}", level)
# any winter: every index of the record is as likely as the others
location = beta @ X.T  # (draw, winter)
level = nonstationary_return_level(100.0, location, jnp.broadcast_to(scale[:, None], location.shape),
                                   jnp.broadcast_to(shape[:, None], location.shape), time_axis=1)
show("100-year level, any winter", level)
```
:::

(xev-nao-rain-step-3)=
### Step 3: Which winter do you ask about?

**You know the index.** Then it's the formula of [7.1](#xev-warming-step-3): put it in, read off the level.

**You don't.** A dam that you build now has to stand through winters of every kind. The chance to pass a level $z$ in some winter is then the mean over the indices that can come, and the 100-year level is where that mean is 1 in 100:

$$
\begin{aligned}
\frac{1}{N} \sum_{t=1}^{N} \Pr\left( Y > z_T \mid x_t \right) &= \frac{1}{T}
\end{aligned}
$$ (xev-nao-rain-eq-any)

There's no formula for $z_T$, but the left side falls if $z$ rises, so you can close in on it by halving. That's what `nonstationary_return_level` does.

Be careful: average the *chances*, not the levels, and don't put in the mean index either. The mean of the NAO is −0.2 here, and the level of that winter is 153 mm. It's too low. The rare rain comes from the rare winters, and the mean winter doesn't know about them.

::::{figure}
:label: fig-xev-nao-levels

:::{anywidget} figures/nao.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "The return level against the return period, from 2 to 200 winters. A purple line for any winter reaches 162 millimetres at 100. A blue line for a winter with an index of minus 1.5 runs above it and reaches 183. At 100 the dashed line of the law that stands still is a bit above the purple one, at 174, inside its range"
}
:::

Move the slider from a low index to a high one.
::::

| 100-year level of the wettest five days | mm |
|---|--:|
| index of −2, like 2009/10 | 194 (170 to 241) |
| index of −1 | 171 (150 to 218) |
| index of 0 | 149 (128 to 197) |
| index of +1 | 127 (104 to 177) |
| any winter | **162** (145 to 206) |
| the law that stands still | 174 (150 to 232) |

Compare the last two lines, and remember Madrid. There the law that stands still was wrong for today, because the climate had left and didn't come back. Here it gives nearly the same answer as the average over the winters, well inside its range. **A driver that swings back and forth doesn't make the plain GEV wrong. It makes it an average.** If you design for any winter you can leave the NAO out. [A3](#xev-nao-rain-a3) is hidden in both.

So where does the danger come from? Take those 162 mm. In a winter with an index of −2 you pass them with a chance of 1 in 18, and with an index of +1 it's 1 in 1,000. 13 of the 76 winters had an index below −1. They're 17 % of the winters, and they bring 55 % of the chance.

(xev-nao-rain-forecast)=
## What a forecast is worth

It would be nice to know in November that the index will be −2. You could keep some room in the reservoirs. But the index that we used is the mean of December to February. You have it in March, when the rain has fallen. So the +11.5 nats *explain* the winters, they don't predict them.

What would a forecast give you? We make some up: noisy copies of the index, with a correlation that we choose, and each of them goes through the same fit and the same hidden winters.

::::{figure}
:label: fig-xev-nao-forecast

:::{anywidget} figures/nao.mjs
:css: figures/start.css

{
  "figure": "forecast",
  "alt": "The gain on hidden winters against the correlation of the forecast with the index. It's below zero up to 0.2, about 0.6 nats at 0.4, 3.7 at 0.6, 6.2 at 0.8 and 11.6 at 1"
}
:::

Point at a correlation. The band holds 90 % of the made-up forecasts.
::::

The curve starts flat, and that's the bad news. A forecast with a correlation of 0.4 gives you almost nothing. At 0.6 you get a third of the full gain. And 0.6 is about what the best models claim: the Met Office found 0.62 for winters started in November [@scaife2014]. That's from 20 winters, so the true number may be a good deal lower.

The same trap waits with any covariate that you measure in the season itself, like an El Niño index or the temperature of the sea next to a marine heatwave. **Ask when you know it.** If the answer is "afterwards", you have an explanation, and its score is the best that a forecast could reach.

(xev-nao-rain-test)=
## Does it hold?

**Is the effect the same in both halves?** We fit the first 38 winters and the last 38 apart, and get −23 mm (−33 to −12) and −26 mm (−37 to −16). [A2](#xev-nao-rain-a2) stands.

**Does the index move the location only?** We could also let the scale move, or let the NAO multiply the location and the scale together, which is natural for rain. The hidden winters get +11.5 and +10.5 nats. That's no better than moving the location alone, so we keep the simple one.

**Why five days, and not one?** The index is a mean over three months. The longer the rain that you add up, the more it feels the index:

| Rain in Seville | Mean of the 76 winters | One unit of the NAO | Hidden winters |
|---|--:|--:|--:|
| wettest day | 32 mm | −21 % (−29 to −13) | +6.4 nats |
| wettest five days | 69 mm | −32 % (−41 to −22) | +11.5 nats |
| the whole winter | 207 mm | −47 % (−58 to −35) | +20.6 nats |

This makes sense. The NAO decides how *many* storms come. For the wettest day you need only one of them. For the whole winter each of them counts.

(xev-nao-rain-map)=
## Everywhere in Iberia

::::{figure}
:label: fig-xev-nao-map

:::{anywidget} figures/nao.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia in cells of 0.25 degrees, coloured by the change of the wettest five days for one unit of the NAO. The south, the west and the centre are blue, down to minus 37 percent. The colour fades to the north and the east, and the coast of the Bay of Biscay is pale orange"
}
:::

Tap a cell, and switch to the wettest day.
::::

| | Mean | One unit of the NAO | Hidden winters |
|---|--:|--:|--:|
| Granada | 45 mm | −31 % (−37 to −24) | +17.8 nats |
| Madrid | 37 mm | −33 % (−41 to −24) | +16.3 nats |
| Seville | 69 mm | −32 % (−41 to −22) | +11.5 nats |
| Lisbon | 69 mm | −23 % (−30 to −15) | +8.9 nats |
| Barcelona | 46 mm | −16 % (−25 to −8) | +1.8 nats |
| Zaragoza | 22 mm | −11 % (−20 to −3) | +1.1 nats |
| Valencia | 35 mm | −13 % (−23 to −3) | +0.6 nats |
| Bilbao | 81 mm | +4 % (−6 to 13) | −0.8 nats |

You can see the mountains on this map. The storms come from the west and rain out on the way. The Ebro valley and the Mediterranean coast lie behind the mountains, and they get their heavy rain from the east, from storms that the NAO knows little about. Bilbao gets it from the north, when there's a high over the Atlantic.

In the middle cell one unit of the index takes away 21 %, and in 86 % of the cells it's clearly drier with a high index. For the wettest day it's 11 % and 68 %.

:::{warning}
The same warning as in [7.1](#xev-warming-map): neighbours share their storms, so the 997 cells are worth a few dozen places at most. And E-OBS draws a smooth map between its stations, so a wet mountain slope without a station is missing here.
:::

(xev-nao-rain-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-nao-rain-a1), they add up | the NAO matters more in a warmer ocean | the effect of one driver changes with the other | add the product as a column |
| [A2](#xev-nao-rain-a2), same effect | the centres of the pattern move, as they do over decades | halves of the record disagree | [an effect that moves](#xev-ch10), or other patterns |
| [A3](#xev-nao-rain-a3), winters like before | the NAO drifts, as from the 1960s to the 1990s | mostly one sign for 20 years | average over the indices of a climate model |
| the index is known | it's a winter to come | you can't fill in $x_t$ | average, or use a forecast |

(xev-nao-rain-which)=
## Which one to use

| You ask | Use |
|---|---|
| for a design that must stand in any winter | the plain GEV, or the average over the indices. They agree |
| why a winter was so wet | the index of that winter |
| about the winter that starts next month | a forecast of the index, and don't expect much |
| what warming does to the rain | both columns, the NAO and the globe |

If you remember one thing: **a covariate answers the question "given this". Before you use it, ask if you'll be given it.**

Next, in [7.3](#xev-far-drivers), we look further away. El Niño is on the other side of the world, and the Atlantic swings once in 60 years. Do they reach Iberia? And how do you find out, if you're allowed to try every season and every lag?

(xev-nao-rain-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$ | a winter, with the year of its January | $\mathbb{N}$ | — |
| $N$, $D$ | number of winters, number of drivers | $\mathbb{N}$ | — |
| $y_t$ | the wettest five days of the winter | $\mathbb{R}_{>0}$ | mm |
| $\mathbf{X}$ | the design matrix, with a column of ones in front | $\mathbb{R}^{N \times (1+D)}$ | that of the drivers |
| $\boldsymbol{\beta}$ | the level and the effects | $\mathbb{R}^{1+D}$ | mm, mm per unit |
| $\boldsymbol{\mu}$ | the location of each winter | $\mathbb{R}^{N}$ | mm |
| $\sigma$, $\xi$ | scale and shape | $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, — |
| $z_T$ | the level that is passed with a chance of $1/T$ | $\mathbb{R}$ | mm |

:::

:::{dropdown} Words

- **NAO**: the difference in air pressure between the Azores and Iceland, as an index around zero. High: the storms go to the north. Low: they come to Iberia.
- **Design matrix**: a table with a row for each winter and a column for each driver.
- **Conditional level**: the return level if you know the driver.
- **Marginal level**: the return level if you don't, an average of the chances over all values that can come.
- **Nat**: the unit of a log-probability with the natural logarithm. A difference of 2.3 nats is a factor of ten.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-drivers/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-drivers). We acknowledge the E-OBS dataset and the data providers in the ECA&D project. The indices are those of NOAA's Physical Sciences Laboratory and Climate Prediction Center.
