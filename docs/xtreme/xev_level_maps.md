---
title: "13.4 · Return-level maps with uncertainty"
subtitle: "Extremes and events · Spatial GPs on the parameters"
short_title: "13.4 Return-level maps"
description: "The map that engineers ask for: the wettest day in 100 years, at every place in Iberia, with its range. We build it from three Gaussian processes that know the land, and then look at what a single map hides. The map of the best guesses is smoother than any map that could be true, and on most of the land we can't say whether a pipe for 120 mm is large enough."
label: "xev-level-maps"
date: "2026-12-30"
keywords: ["extreme values", "return level", "return-level map", "GEV", "Gaussian process", "posterior predictive", "exceedance probability", "joint draws", "design rainfall", "land cover", "Turís", "Spain", "AEMET", "pyrox-gp", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
---

+++ {"part": "abstract"}

Nobody builds a drain for the location of a GEV. They ask for one number, the height that a year passes with a chance of 1 %, and they ask for it at their own place. Here we put the pieces of this chapter together: three fields for the three numbers of the law, the land in their means, and 2,000 possible maps of the wettest day in 100 years over Iberia. It goes from 66 mm in the Duero valley to 270 mm on the coast south of València, and for one spot on the map the high end of a range is 1.7 to 2.5 times the low one. At 7,081 unseen gauge-years, 86 pass their 1-in-100 height and 71 should. The part to take home is how to use such a map. The middle map is not one of the possible maps: it's too smooth, and its highest value is too low. So every question about more than one place goes to the draws, and the middle comes last.

+++

(xev-level-maps-problem)=
## The problem

In [13.2](#xev-three-fields) we got a map for each number of the law, and in [13.3](#xev-space-covariates) we learned to tell a map about the land. But three maps of $\mu$, $\sigma/\mu$ and $\xi$ aren't what people need. They need [a return level](#xev-return-levels): how much rain falls here on the wettest day in 100 years?

One formula turns the three numbers into a level. So take the three best maps, push them through the formula, done? You'd get a map, and it wouldn't look wrong. But it has no ranges, and it hides something that you know from your own field. The mean of an ensemble of ocean forecasts has no sharp eddies. Every member has them, each a bit elsewhere, and the mean blurs them all. **The ensemble mean is a good guess at each pixel, and a bad guess of what the ocean looks like.** A map of best guesses of the 100-year level has the same problem.

**How do we make the map with honest ranges, and which questions may we ask it?**

### Running example: The wettest day in 100 years

We're back in Iberia, with the wettest day of each year at 110 AEMET stations (1950 to 2025) that teach, and 596 other gauges with 7,081 years that test. The map has 997 cells of a quarter of a degree. All ranges are 90 % ranges.

(xev-level-maps-idea)=
## The idea

**ELI5: the class photo.** You want to know how tall the tallest kid in a class of thirty is, and all you have is a guess for each kid: "about 1.40 m, maybe a bit more or less". If you take the best guesses, all kids are about 1.40 m, and so is the tallest. But in every real class some kids are taller than you guessed, and the tallest is one of those. So don't ask your list of guesses. Imagine many whole classes that fit what you know, look up the tallest kid in each one, and only then take the middle.

A possible map is a whole class. The recipe is always the same: draw whole maps, ask each one the question, and summarise the answers.

:::{prf:algorithm} A map of return levels
:label: xev-level-maps-alg

**Input:** yearly maxima at stations, maps of the land, a return period $T$, and a question.

1. Fit a field for each number of the law, with the land in its mean ([Step 1](#xev-level-maps-step-1)).
2. Draw whole maps of all three numbers, and turn each into a map of the level ([Step 2](#xev-level-maps-step-2)).
3. Ask every map the question, and summarise the answers ([Step 3](#xev-level-maps-step-3)).
4. For a decision, turn the draws into a chance ([Step 4](#xev-level-maps-step-4)).

**Output:** a level with a range at each place, and an answer with a range for the whole map.
:::

(xev-level-maps-model)=
## The model, piece by piece

(xev-level-maps-step-1)=
### Step 1: Tell the rain about the land

:::{prf:assumption} Three fields that know the land
:label: xev-level-maps-a1
:enumerator: A1

$$
v_k = \beta_{0k} + \mathbf{x}^\top \boldsymbol{\beta}_k + f_k + e_k
$$

$$
v = \left(\log \mu,\ \log \tfrac{\sigma}{\mu},\ \xi\right)
$$

$$
f_k \sim \mathcal{GP}(0, k_k), \qquad e_k \sim \mathcal{N}(0, \tau_k^2)
$$

All of it at a place $s$. $\mathbf{x}(s)$ is what we know about the land there. It enters $\log \mu$ and $\log(\sigma/\mu)$, not $\xi$.
:::

:::{prf:assumption} A GEV on top, the same in all years
:label: xev-level-maps-a2
:enumerator: A2

$$
y_{jn} \sim \text{GEV}\!\left(\mu(s_j),\ \sigma(s_j),\ \xi(s_j)\right)
$$

for the wettest day of year $n$ at station $j$, and the years are independent.
:::

For the heat in the Alps the height did it all. For rain it's less simple, so we let the unseen gauges decide. Four sets of features, always with the three fields:

| The map knows | Evidence, nats | Score, nats in 100 years | years above their 1-in-10 height | the same above 900 m |
|---|--:|--:|--:|--:|
| nothing | 0 | 0 | 12.3 % | 20.0 % |
| the height | −1.3 | +2.5 | 11.7 % | 16.5 % |
| the forest | +11.7 | +7.0 | 9.8 % | 15.6 % |
| height, valley, sea and forest | +21.1 | +7.2 | 10.6 % | 15.1 % |

The first column comes from the 110 stations, the others from the gauges that no fit has seen.

The height is a surprise, after the Alps. To the evidence it's worth nothing (−1.3 nats), and at the unseen gauges it helps only a little, mostly above 900 m.

Of the two features that we tried alone, the better one is the **forest**, the share of trees within 5 km from a satellite. A place in a full forest gets a location that's 1.7 times that of a place without a tree (1.4 to 1.9). No, trees don't make cloudbursts. More likely it's the other way round: trees tend to grow where it rains. The forest is a rain gauge that has stood there for a century, and the satellite reads it at every place. **A covariate doesn't have to be a cause. It has to be known everywhere, and to go with the thing you want.** (It's also a trap. If you ask what happens after a forest fire, this map answers nonsense.)

We take the last row, with everything in. Above 900 m it still fails, with 15 % where 10 % should be, but it's better than the 20 % without the land.

(xev-level-maps-step-2)=
### Step 2: A level for each possible map

Uses [Step 1](#xev-level-maps-step-1).

One possible map $r$ is a draw of all three numbers at all places at once. Its level is the quantile from [4.5](#xev-return-levels):

$$
z_T^{(r)}(s) = \mu + \frac{\sigma}{\xi}\left[\left(-\log\!\left(1 - \tfrac{1}{T}\right)\right)^{-\xi} - 1\right]
$$ (xev-level-maps-eq-level)

with $\mu$, $\sigma$ and $\xi$ those of draw $r$ at $s$. In pyrox-xtreme it's `gev_return_level(T, loc, scale, shape)`, and it takes whole maps. We do it 2,000 times. Then each cell has 2,000 levels, and their middle and ends go on the map. These are for *one spot* in the cell, so each draw also gets the part $e_k$ that a place shares with nobody:

::::{figure}
:label: fig-xev-level-maps-levelmap

:::{anywidget} figures/level_maps.mjs
:css: figures/start.css

{
  "figure": "levelmap",
  "alt": "Map of Iberia with the 100-year level of the wettest day: blue in the Duero and Ebro valleys and in La Mancha, below 90 mm, red along the Mediterranean from Catalonia to Alicante, with 180 to 270 mm, and a paler red in Galicia. Buttons change the return period and show the low end, the high end and their ratio, which is largest at the coast of Portugal. Below, the return levels of one place with their range"
}
:::

Tap a cell for its curve. Then press *How unsure*.
::::

The last button is my favourite. The range is narrow where stations are close, and widest along the coast of Portugal, where the upper end is up to 2.5 times the lower one. AEMET has no stations there. The map still draws something, from the forest, the sea and the far neighbours, and says honestly that it doesn't know.

:::{dropdown} Code: the 100-year level in six towns

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from pyrox_gp import GPPrior
from pyrox_xtreme.primitives import gev_return_level

jax.config.update("jax_enable_x64", True)

# 25 stations within 280 km of València: latitude, longitude, then log μ, log(σ/μ) and ξ of the wettest day, each with its error
# (from a GEV for each station, 1950 to 2025; μ in mm). Source of the records: AEMET
STATIONS = """
40.96 0.87 4.21 0.12 -0.69 0.18 -0.05 0.16 / 41.15 1.16 4.00 0.06 -0.94 0.11 -0.02 0.09 / 40.84 -1.88 3.33 0.04 -1.11
0.09 0.06 0.10 / 40.63 -3.17 3.32 0.09 -1.08 0.19 0.24 0.22 / 39.49 -3.53 3.24 0.07 -1.00 0.15 0.14 0.17 / 37.60 -0.99
3.61 0.12 -0.64 0.16 0.29 0.18 / 37.79 -0.80 3.78 0.07 -0.59 0.09 0.22 0.08 / 37.66 -1.69 3.37 0.08 -0.71 0.11 0.09
0.11 / 37.86 -1.33 3.59 0.14 -0.63 0.18 0.12 0.18 / 37.96 -1.23 3.65 0.06 -0.78 0.09 0.12 0.08 / 38.14 -1.16 3.43 0.09
-1.24 0.25 0.61 0.16 / 38.28 -0.57 3.52 0.07 -0.79 0.11 0.37 0.11 / 38.37 -0.49 3.64 0.06 -0.77 0.09 0.35 0.09 / 40.07
-2.13 3.43 0.04 -1.12 0.09 0.13 0.09 / 38.95 -1.86 3.42 0.05 -1.05 0.10 0.31 0.11 / 40.35 -1.12 3.49 0.07 -1.03 0.13
0.04 0.15 / 39.48 -0.37 4.02 0.07 -0.66 0.09 0.22 0.11 / 39.96 -0.07 4.03 0.08 -0.72 0.11 0.06 0.15 / 40.87 -1.30 3.43
0.08 -1.04 0.16 0.17 0.20 / 41.11 -1.41 3.41 0.04 -1.03 0.09 0.01 0.06 / 41.66 -1.00 3.42 0.05 -1.08 0.09 -0.01 0.10 /
41.63 0.60 3.49 0.07 -0.96 0.12 -0.03 0.10 / 40.82 0.49 4.07 0.05 -1.05 0.10 0.24 0.11 / 39.56 2.74 3.70 0.04 -1.23
0.10 0.13 0.10 / 38.88 1.38 3.88 0.06 -0.77 0.10 0.06 0.10
"""
rows = np.array([[float(v) for v in r.split()] for r in STATIONS.replace("\n", " ").split("/")])
lat, lon = rows[:, 0], rows[:, 1]


def ball(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return jnp.asarray(6371.0 * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1))


# middle and spread of the prior, then size, lengthscale in km and own part of each field: the medians of the fit of 13.2
FIELDS = [(3.8, 1.0, 0.32, 206.0, 0.18), (-1.0, 0.5, 0.27, 540.0, 0.03), (0.0, 0.2, 0.06, 200.0, 0.03)]
towns = {"Castelló": (39.99, -0.04), "València": (39.47, -0.38), "Gandia": (38.97, -0.18), "Alicante": (38.35, -0.48)}
towns |= {"Requena": (39.49, -1.10), "Cuenca": (40.07, -2.13)}
X, Z = ball(lat, lon), ball(*np.array(list(towns.values())).T)

maps = []  # 4,000 possible maps of each number, at a new gauge in each town
for i, (centre, spread, size, length, own) in enumerate(FIELDS):
    said, error = rows[:, 2 + 2 * i], rows[:, 3 + 2 * i]
    kernel = kl.Matern(nu=1.5, lengthscale=length, variance=size**2) + kl.Constant(spread**2)
    after = GPPrior(kernel, X).condition(jnp.asarray(said - centre), jnp.asarray(own**2 + error**2))
    field, spot = jax.random.split(jax.random.PRNGKey(i))
    smooth = centre + after.sample(field, Z, 4000, joint=True)  # all towns together
    maps.append(smooth + own * jax.random.normal(spot, smooth.shape))  # and what each spot shares with nobody

log_loc, log_ratio, shape = maps
loc = jnp.exp(log_loc)
level = gev_return_level(100.0, loc, loc * jnp.exp(log_ratio), shape)  # (map, town), mm

for name, column in zip(towns, level.T):
    low, half, high = np.quantile(column, [0.05, 0.5, 0.95])
    print(f"{name}: {half:.0f} mm ({low:.0f} to {high:.0f}), above 120 mm with a chance of {(column > 120).mean():.0%}")

middles, worst = np.median(level, 0), level.max(1)
print(f"the wettest town of the middle map: {middles.max():.0f} mm")
print(f"the wettest town of each map: {np.median(worst):.0f} mm ({np.quantile(worst, 0.05):.0f} to {np.quantile(worst, 0.95):.0f})")
```

To keep it short, the GEV of each station is boiled down to its three numbers with their errors, the dials of the fields are fixed at the medians of [13.2](#xev-three-fields), and the land is left out. Each draw is a new gauge in each town, so it gets its own part, too. The last two lines are what [Step 3](#xev-level-maps-step-3) is about: the wettest town of the middle map has 197 mm, but the wettest town of a possible map has 238.
:::

**The order matters.** Level first, middle second. If you take the middle of $\mu$, $\sigma$ and $\xi$ first and then the level, you don't get the middle of the levels, because the formula is bent. And you lose the ranges.

(xev-level-maps-step-3)=
### Step 3: The middle map is not a possible map

Uses [Step 2](#xev-level-maps-step-2).

For questions about the whole map we take the smooth part and leave out $e_k$, since what a single garden does cancels within a cell. Here is the map of the middles, and next to it maps that could be true. Press the second button a few times:

::::{figure}
:label: fig-xev-level-maps-possible

:::{anywidget} figures/level_maps.mjs
:css: figures/start.css

{
  "figure": "possible",
  "alt": "Two kinds of map of the 100-year level. The middle map is smooth, with its highest cell at 270 mm. The possible maps have the same large pattern but differ from region to region, and their highest cells go from about 250 to 390 mm"
}
:::

Every possible map fits the records. The middle one fits them too, but no draw looks like it.
::::

All of them agree on the large picture. But each possible map has its own rough spots, and the middle map has ironed them out. So look at what happens when you ask for the extreme of the map. The highest cell of the middle map has 270 mm. The highest cell of a possible map has 288 (245 to 360). That's the tallest kid of the class.

The same for a share. How much of the land has a 100-year level above some height?

::::{figure}
:label: fig-xev-level-maps-land

:::{anywidget} figures/level_maps.mjs
:css: figures/start.css

{
  "figure": "land",
  "alt": "Share of the land whose 100-year level is above a height, from 50 to 300 mm. At 100 mm both ways of counting give 66 percent. At 160 mm the middle map says 14 percent and the possible maps 17, with a range from 11 to 23, and at 200 mm it is 3.1 against 4.6 percent"
}
:::

Move along the curve. The two lines cross near the middle and part at the ends.
::::

In the middle, at 100 mm, it doesn't matter. At 200 mm the middle map says 3.1 % of the land, and the possible maps 4.6 % (2.0 to 8.1). The middle map is too tame at both ends, so it has too little land with very high levels, and also too little with very low ones.

And there's a second trap for people who compute. To get the range of a sum or a mean over a region, all cells must come from the *same* draw. If you draw each cell by itself, the errors of 997 cells cancel, and the mean over the region looks far too sure. In `pyrox_gp` it's `sample(..., joint=True)`.

(xev-level-maps-step-4)=
### Step 4: Is the pipe large enough?

Uses [Step 2](#xev-level-maps-step-2).

An engineer has a pipe that takes 120 mm in a day, and the rule says it must survive the 100-year day. Give them the middle map, and they compare two numbers and get a yes or a no everywhere, also where nobody knows. The draws give a chance:

$$
p(s) = \frac{1}{R}\,\#\left\{r :\ z_{100}^{(r)}(s) > 120\ \text{mm}\right\}
$$ (xev-level-maps-eq-chance)

::::{figure}
:label: fig-xev-level-maps-pipe

:::{anywidget} figures/level_maps.mjs
:css: figures/start.css

{
  "figure": "pipe",
  "alt": "Map of the chance that the 100-year level is above the height of the slider. At 120 mm the Mediterranean coast, Galicia and the south-west are red, near 100 percent, the Duero and Ebro valleys and La Mancha are blue, near 0, and between them lies a broad zone in pale colours"
}
:::

Move the slider, and tap a cell.
::::

The pipe lies at one spot, so the draws are those of the spots again, with the part $e_k$. At 120 mm it's large enough on 17 % of the land, with a chance of at least 95 %. On 11 % it's too small, just as surely. **On the other 72 % we can't say.** That's the useful part of the map. It tells you where to buy a larger pipe, where to save the money, and where it pays to look for an old rain gauge.

(xev-level-maps-test)=
## Does it hold?

### Far out in the tail

A 100-year level is a claim about rare years. One gauge can't test it, but many can together. With 7,081 unseen gauge-years, about 71 should pass their 1-in-100 height and 7 their 1-in-1,000 height, if the ranges of the map are taken into account:

::::{figure}
:label: fig-xev-level-maps-rare

:::{anywidget} figures/level_maps.mjs
:css: figures/start.css

{
  "figure": "rare",
  "alt": "Years at unseen gauges above their 1-in-10, 1-in-100 and 1-in-1000 heights against the expected numbers. Without the land 871, 113 and 21 against 708, 71 and 7. With the land 754, 86 and 9"
}
:::

The grey bands are what luck does if all gauge-years are independent. They aren't, because one storm hits many gauges, so the true bands are wider.
::::

Without the land there are three times too many of the 1-in-1,000 years: 21 instead of 7. With it, 9. The 1-in-100 years are a bit too many still, 86 instead of 71, and most of the surplus comes from above 900 m (21 where 9 should be).

### The day of Turís

On 29 October 2024 it rained 710.8 mm in Turís, about 25 km south-west of València. That's more than twice the next highest value at our 596 unseen gauges (336 mm). The gauge has 12 whole years, so it isn't one of our teachers, and its second wettest year has 110.6 mm. What does the map say about it?

- Its 100-year level is 192 mm (136 to 272), and its 500-year level 273 mm (185 to 414).
- The chance of more than 710.8 mm in a year is 0.006 %, about once in 17,000 years.

Is the model broken, then? Count the lottery tickets. We've looked at 5,470 station-years and 7,081 gauge-years, 12,551 in total. If at each of them something like this had a chance of 1 in 17,000, we'd expect 0.7 such days *somewhere* in the table. We got one. That's generous, since at most gauges such a day is rarer than at Turís, so the true number is below 0.7. **Something that is absurd at one gauge isn't absurd somewhere in a network.** One such day is unusual, but it's no proof that the tail of the map is too light. (But don't read 17,000 as a number that we know. It hangs on the shape, and that's the number that the records [know least](#xev-three-fields-step-3).)

Which number should go into a building code, if you want just one? Not the middle. It's too low half of the time, and being too low is more expensive. You can take the height that next year passes with a chance of 1 %, when we also count that we don't know the law. For Turís that's 207 mm instead of 192. For 500 years it's 305 instead of 273. The rarer the level, the more our ignorance adds.

(xev-level-maps-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-level-maps-a1), forest goes with rain | irrigated land, burned forest, another continent | a coefficient that doesn't travel | a feature that is closer to the cause, for example the mean rain of a weather model |
| [A1](#xev-level-maps-a1), the land at a place | the lee and the windward side of one mountain | gauges that are wrong with the sign of the slope | the direction of the slope as a feature, with a wind for each region: [13.7](#xev-hillsides) |
| [A2](#xev-level-maps-a2), all years alike | heat, or rain in a climate that moves | the later years pass too often | [13.5](#xev-space-time) |
| [A2](#xev-level-maps-a2), one law for all storms | a rare kind of storm that most records never saw | one value far above all others, like Turís | more places, more years, or [a law for the storms themselves](#xev-poisson-gev) |
| a map of single places | "what's the most that this river basin gets in one day?" | the answer needs how storms look on the map, not only the law at each place | chapter 14 |

The last row matters. This map tells you the 100-year level at each place *on its own*. It doesn't say how likely it is that two towns get theirs on the same day.

(xev-level-maps-which)=
## Which one to use

| Your question | Take |
|---|---|
| what's the level at my place? | the middle and the ends of the draws there, with the part that the place has for itself |
| one number for a design | the height that a year passes with a chance of $1/T$ over all draws |
| is my pipe large enough? | the share of draws above it |
| the highest place, the mean of a region, the share of land | the answer of each joint draw, and then the middle |
| a picture for a talk | the middle map, and next to it two possible ones |

If you remember one thing: **ask the draws first, and take the middle last.**

So far every year was like the others. For heat that's plainly wrong, and the next page gives the map a clock: [space and time](#xev-ch13).

(xev-level-maps-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $s_j$ | a place, and that of station $j$ | $\mathbb{R}^3$ | km |
| $y_{jn}$ | wettest day of year $n$ at station $j$ | $\mathbb{R}_{>0}$ | mm |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $v_k$ | number $k$ of a place, on the scale of its field | $\mathbb{R}$ | — |
| $\mathbf{x}(s)$, $\boldsymbol{\beta}_k$ | the land at a place, and what number $k$ makes of it | $\mathbb{R}^4$ | mixed |
| $f_k$, $e_k$, $k_k$ | smooth field, own part and kernel of number $k$ | $\mathbb{R}$ | — |
| $\tau_k$ | how far two neighbours differ in number $k$ | $\mathbb{R}_{>0}$ | — |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $z_T^{(r)}(s)$ | $T$-year level at $s$ in possible map $r$ of $R$ | $\mathbb{R}_{>0}$ | mm |
| $p(s)$ | chance that the level is above a given height | $[0, 1]$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-spatial-fields/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-spatial-fields). Sources: the records are from AEMET, the heights from the Terrain Tiles on AWS, the forest from ESA WorldCover 2021, and the coast from Natural Earth.
