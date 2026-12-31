---
title: "13.7 · Slope and facing: the side of the mountain that gets the rain"
subtitle: "Extremes and events · Spatial GPs on the parameters"
short_title: "13.7 Slope and facing"
description: "Two rain gauges at nearly the same height, 23 km apart, and one gets nearly four times the rain on its wettest day. Between them runs a mountain range. We teach the map of extremes which way the land rises, find that this is useless until each region has its own wind, and then check the wind that 706 rain gauges imply against the real one."
label: "xev-hillsides"
date: "2026-12-31"
keywords: ["extreme values", "GEV", "Gaussian process", "covariates", "slope", "aspect", "orographic precipitation", "windward", "rain shadow", "spatially varying coefficients", "upslope model", "ERA5", "extreme rainfall", "Spain", "AEMET", "pyrox-gp"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  AEMET: the Spanish weather service
  ERA5: the reanalysis of the European weather centre
---

+++ {"part": "abstract"}

Does it matter for the wettest day of the year how steep the land is, and which way it faces? We ask 706 rain gauges in Iberia. How steep it is hardly helps the map. One effect of the facing for the whole peninsula does almost nothing, because the rain comes from the south in Gredos, from the north-east in València and from the north-west on the north coast. So we let each region have a wind of its own, as a Gaussian process, and learn it from the rain alone. Where a whole block of 110 km has no gauges, that map is better by 2.6 nats in 100 years than the best one we had. The wind that comes out points within 45° of the real wind of the wettest days at 88 % of the gauges, though the model has never seen a wind. Then we turn it round and give the model the real wind of ERA5. One number then does the work of the whole wind map: each cm/s by which the wind is lifted over the hills adds 6.8 % to the wettest day. What counts is the side of the whole mountain range, blurred over 20 km, and not the slope under your feet.

+++

(xev-hillsides-problem)=
## The problem

[13.3](#xev-space-covariates) told the map about the land: the height, the sea, the valleys, the forest and the towns. For rain, [13.4](#xev-level-maps) took four of them. But both pages end with the same open row in their tables: rain falls on the side of a mountain that faces the wind, and the map doesn't know that mountains have sides.

You know this from the ocean. When a current $\mathbf{u}$ runs over a sloping bottom $h$, the water can't go through the floor, so it moves up with $w = \mathbf{u} \cdot \nabla h$. On one side of a ridge it goes up, on the other side down. The slope alone tells you nothing about the sign, and neither does the current. You need both. In the air it's the same, only that lifted air cools, and its water falls out.

**Do the slope of the land and the way it faces help a map of extreme rain?**

### Running example: Two sides of the Sierra de Gredos

The Sierra de Gredos runs from west to east, west of Madrid. At 1,285 m, next to the pass that it's named after, there's a gauge called Puerto del Pico. 23 km to the north, behind the range, there's one in Muñotello, at 1,178 m. For the map of 13.4 these are close neighbours at nearly the same height, so they should be similar.

They have six whole years in common. In those the wettest day had 168 mm on average at Puerto del Pico, and 56 mm in Muñotello. Over all their years, the location of the wettest day is 132 mm at the pass and 35 mm behind the range.

As data we take all 706 gauges of AEMET from [13.6](#xev-many-places), with 12,551 wettest days between 1950 and 2025. All ranges are 90 % ranges.

(xev-hillsides-idea)=
## The idea

**ELI5: walking with an umbrella in the wind.** Which side of you gets wet? You can't say it from how you're built. If the wind comes from the front, it's your face, and if it comes from behind, it's your back. So if I see 700 people with wet clothes, I can tell you where the wind came from in each street, without a weather vane. And if I already know the wind, I can tell you which side of you gets wet.

That's all we do. The people are the gauges, their front and back is the way the land rises, and the wind is a smooth map.

:::{prf:algorithm} A map that knows which way the land faces
:label: xev-hillsides-alg

**Input:** yearly maxima at many gauges, a map of the height, and, if you have it, the wind on the wettest days.

1. Blur the height, and take its slope to the east and to the north at every place ([Step 1](#xev-hillsides-step-1)).
2. Give the location one effect for each of the two, and see that it fails ([Step 2](#xev-hillsides-step-2)).
3. Let the effects be fields: a rain wind for every place ([Step 3](#xev-hillsides-step-3)).
4. Or take the real wind, and learn one number ([Step 4](#xev-hillsides-step-4)).

**Output:** a map of the location that knows the wet and the dry sides, and a wind that you can check.
:::

(xev-hillsides-model)=
## The model, piece by piece

(xev-hillsides-step-1)=
### Step 1: How wide is a hillside?

The slope sounds like a number that every place has. It isn't. Stand on a path in the mountains, and the ground can fall to the north under your feet, on a ridge that falls to the west, on the south side of a range. All three are true. It depends on how far you look.

So first we blur the terrain with a bell curve of width $b$, and then we take the slope:

$$
\nabla h_b(s) = \left(\frac{\partial h_b}{\partial x},\ \frac{\partial h_b}{\partial y}\right)
$$ (xev-hillsides-eq-slope)

Two numbers: how many metres the land rises per km to the east, and to the north.

Take Puerto del Pico. The gauge stands just behind the pass, so with a blur of 0.5 km the ground falls to the north, by 43 m per km. With 20 km it *rises* to the north, by 13 m per km, because now the gauge is on the south side of the whole range. Same place, opposite signs. Here's a cut from south to north over Gredos, with the gauges near it below:

::::{figure}
:label: fig-xev-hillsides-section

:::{anywidget} figures/hillsides.mjs
:css: figures/start.css

{
  "figure": "section",
  "alt": "A cut from 39.4 to 41.2 degrees north over the Sierra de Gredos: hills and then flat land near 360 m in the south, a steep wall up to about 2,000 m near 40.25 north, and high plains near 1,000 m behind it. With a blur of 20 km one broad hill is left, and a low bump south of it. Below, the location of the wettest day at eleven gauges: 35 to 70 mm at four gauges far in the south, 73 to 132 mm at three on the south side and at the crest, and 21 to 35 mm at four north of it"
}
:::

Choose a blur, and move along the cut. The orange line is the slope that a gauge at that spot would get.
::::

With 0.5 km you see every gully, and the slope changes its sign every few steps. With 20 km the whole range is one hill with a south side and a north side. In the lower plot the rain goes with the wide hill: it's highest on its south side and drops behind the top.

**Don't use the compass angle.** Many people write the facing as a number from 0 to 360°. Then 359° and 1° are almost the same hillside and almost 360 apart, and flat land has an angle, too, which is pure noise. The two parts of $\nabla h_b$ have neither problem: they go smoothly through north, and on flat land they're zero.

(xev-hillsides-step-2)=
### Step 2: One effect for all, and why it fails

Uses [Step 1](#xev-hillsides-step-1).

The first try is the recipe of 13.3: put the new features into the mean. For the steepness that's $|\nabla h_b|$ with one slope. For the facing it's the two parts, with one slope each:

:::{prf:assumption} The facing has the same effect everywhere
:label: xev-hillsides-a1
:enumerator: A1

$$
\log \mu(s) = m(s) + \mathbf{w} \cdot \nabla h_b(s)
$$

$m(s)$ is all of [13.4](#xev-level-maps-a1): height, valley, sea and forest, a field, and the own part of a place. $\mathbf{w} = (w_x, w_y)$ is one pair of numbers for the whole map.
:::

Read $\mathbf{w}$ as a wind. If it points north, then land that rises to the north gets more rain, so it's a rain that comes from the south. I'll call it the *rain wind*. It isn't in m/s. It says by how much $\log \mu$ grows where the land rises by 10 m per km along it.

Here is what the two do, against the map of 13.4 with all 706 gauges:

| The map also knows | Evidence, nats |
|---|--:|
| nothing more | 0 |
| how steep the land is | +5 |
| the facing, one rain wind for all of Iberia | −1 |

A little for the steepness, and nothing for the facing: its two extra numbers cost more than they explain. If we stopped here, we'd write "slope and aspect hardly matter for extreme rain", and we'd be wrong. Turn the wind yourself and see why:

::::{figure}
:label: fig-xev-hillsides-leftovers

:::{anywidget} figures/hillsides.mjs
:css: figures/start.css

{
  "figure": "leftovers",
  "alt": "What the map without hillsides leaves over at gauges, against the rise of the land along a wind that the reader turns. In the south-west a wind from the south gives a clear upward line, with 47 percent more for a rise of 10 metres per km. On the east coast the best wind is from the north-east, with 20 percent, and on the north coast from the north-west, with 23. For all of Iberia no wind gives a line"
}
:::

Pick a region, and turn the wind until the correlation is as high as you can get it. Then try *All of Iberia*.
::::

In the south-west the line fits best for a wind from 210°, between south and south-west, with a correlation of 0.63. On the east coast it's 60°, with 0.39, and on the north coast 300°, with 0.30. For all of Iberia together no direction works: the best correlation is 0.08. **Three effects that point in different ways add up to nothing.** A regression with one slope can't tell "no effect" from "effects that cancel".

(xev-hillsides-step-3)=
### Step 3: A wind for every place

Uses [Step 2](#xev-hillsides-step-2).

The way out is the tool that we have used in this whole chapter. If a number differs from place to place, and smoothly, make it a field:

:::{prf:assumption} The rain wind is a smooth map
:label: xev-hillsides-a2
:enumerator: A2

$$
\log \mu(s) = m(s) + \mathbf{w}(s) \cdot \nabla h_b(s)
$$

$$
w_x,\ w_y \sim \mathcal{GP}(0,\ k_w)
$$

The two parts are independent and share one kernel $k_w$: a constant, plus a Matérn-3/2 with a size and a lengthscale of its own.
:::

In statistics it's called a *spatially varying coefficient*. It looks like a much harder model, a product of an unknown map and a known one. But for a fixed terrain it's still linear in $\mathbf{w}$, so it's still a Gaussian process, and all that changes is the kernel of $\log \mu$:

$$
\begin{aligned}
k_{\text{all}}(s, s') ={}& k_m(s, s') \\
&+ k_w(s, s')\ \nabla h_b(s) \cdot \nabla h_b(s')
\end{aligned}
$$ (xev-hillsides-eq-kernel)

Read the second term out loud. Two gauges tell each other something if they are *close* and if their hillsides *face the same way*. If they face opposite ways, the dot product is negative: a wet south side makes the north side behind it drier. On flat land it's zero, and flat places say nothing about the wind. In `kernellib` it's a product of two kernels, one on the place and one on the slope.

:::{dropdown} Code: find the wind with rain gauges

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_gp import GPPrior

jax.config.update("jax_enable_x64", True)

# 72 gauges on steep sides of mountains, 24 in each of three regions: latitude, longitude, how fast the land rises to the east
# and to the north (m per km, after a blur of 20 km), and what the land of 13.4 alone, without its field, leaves over of log μ,
# with its error (both times 100)
GAUGES = """
40.29 -4.59 -6 12 5 7 / 40.36 -5.52 5 4 -9 12 / 40.30 -6.81 0 7 45 8 / 40.34 -5.01 -5 13 98 14 / 40.47 -4.46 -5 10 -4
9 / 40.14 -5.31 -2 20 75 13 / 40.15 -5.37 -1 20 88 11 / 39.95 -5.58 0 9 42 9 / 40.11 -5.78 6 14 96 7 / 40.41 -6.24 2 7
50 9 / 40.19 -6.17 4 8 27 7 / 40.27 -5.86 10 8 51 16 / 40.08 -6.34 1 7 43 7 / 40.26 -5.68 7 10 54 10 / 40.12 -5.83 7
13 72 9 / 40.17 -6.72 -1 10 62 10 / 40.21 -6.90 0 9 39 10 / 37.58 -6.77 2 6 23 11 / 37.73 -6.94 3 5 49 6 / 38.02 -4.80
-2 7 15 14 / 37.23 -4.55 7 -3 -45 11 / 37.27 -4.83 4 -5 -3 9 / 37.79 -6.08 -2 8 48 13 / 37.24 -5.11 4 -6 -6 10 / 37.66
-1.69 -10 7 -31 8 / 38.28 -0.57 -5 9 -16 7 / 38.37 -0.49 -6 11 -7 6 / 39.96 -0.07 -9 8 24 8 / 40.82 0.49 -10 2 26 5 /
38.05 -1.70 -11 -2 -9 22 / 38.39 -0.76 -5 11 -3 15 / 38.29 -0.68 -6 10 2 14 / 38.85 -0.12 -8 -5 36 15 / 39.13 -0.79
-11 -3 30 13 / 39.39 -0.62 -11 1 38 14 / 39.75 -0.99 -6 10 -12 13 / 39.66 -0.65 -11 9 19 11 / 39.80 -0.49 -12 11 26 15
/ 39.70 -0.26 -8 6 17 14 / 40.09 -0.55 -11 13 14 14 / 40.36 -0.45 -10 7 -28 21 / 40.23 -0.17 -16 13 11 22 / 39.99
-0.03 -9 8 32 12 / 40.21 0.18 -10 8 42 13 / 40.69 0.17 -12 1 -3 14 / 40.83 -0.79 -5 -10 -12 12 / 41.17 -0.44 -6 -8 2
12 / 40.95 -0.24 -4 -11 -9 10 / 43.31 -2.04 1 -10 20 4 / 43.42 -3.83 1 -11 22 4 / 43.39 -4.39 -4 -16 30 6 / 43.18
-4.60 -8 -22 -3 5 / 43.35 -5.87 -2 -18 3 4 / 43.38 -4.12 -1 -14 15 6 / 43.28 -1.68 2 -12 56 8 / 43.33 -1.80 2 -11 36 9
/ 43.21 -1.88 2 -12 46 10 / 43.05 -2.23 1 -11 14 8 / 43.06 -2.18 1 -11 15 12 / 43.09 -1.95 2 -11 33 8 / 43.17 -2.27 0
-12 40 9 / 43.14 -2.50 0 -11 13 10 / 43.21 -2.41 -0 -11 44 13 / 43.20 -2.71 -0 -11 9 11 / 43.18 -3.21 -5 -12 8 9 /
43.26 -3.47 -3 -14 40 16 / 43.43 -3.83 1 -11 23 7 / 43.25 -3.85 0 -16 27 11 / 43.15 -4.21 -6 -18 23 9 / 43.36 -4.03 -0
-14 25 7 / 43.35 -5.87 -2 -18 7 7 / 43.10 -6.26 2 -17 -18 12
"""
rows = np.array([[float(v) for v in r.split()] for r in GAUGES.replace("\n", " ").split("/")])
lat, lon, left, error = rows[:, 0], rows[:, 1], jnp.asarray(rows[:, 4] / 100), jnp.asarray(rows[:, 5] / 100)


def points(lat, lon, rise):
    """Where a place lies on the globe, km, and next to it the rise of its land, 10 m per km."""
    a, b = np.radians(lat), np.radians(lon)
    ball = 6371.0 * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)
    return jnp.asarray(np.concatenate([ball, np.asarray(rise) / 10], -1))


def field(d, X):
    """A smooth field, plus the rise of the land times a wind that is a smooth field itself."""
    place, land = (0, 1, 2), (3, 4)
    smooth = kl.Matern(nu=1.5, lengthscale=d["length"], variance=d["size"] ** 2)
    wind = kl.Matern(nu=1.5, lengthscale=d["reach"], variance=d["gust"] ** 2)
    return GPPrior(kl.ActiveDims(smooth, place) + kl.ActiveDims(wind, place) * kl.ActiveDims(kl.Linear(), land), X)


def hillsides(X, left, error):
    d = dict(
        size=numpyro.sample("size", dist.HalfNormal(0.5)),
        length=numpyro.sample("length", dist.LogNormal(5.0, 0.8)),  # km
        own=numpyro.sample("own", dist.HalfNormal(0.25)),
        gust=numpyro.sample("gust", dist.HalfNormal(0.5)),
        reach=numpyro.sample("reach", dist.LogNormal(5.0, 0.8)),  # km
    )
    numpyro.factor("gauges", field(d, X).log_marginal(left, d["own"] ** 2 + error**2))


X = points(lat, lon, rows[:, 2:4])
run = MCMC(NUTS(hillsides), num_warmup=400, num_samples=400, num_chains=2, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), X, left, error)

# ask about each town three times: on flat land, on land that rises to the east, and on land that rises to the north
towns = {"Sierra de Gredos": (40.2, -5.2), "Alicante": (38.5, -0.5), "Bilbao": (43.2, -2.9)}
trial = np.array([[0, 0], [10, 0], [0, 10]])
Z = points(*(np.repeat([t[i] for t in towns.values()], 3) for i in (0, 1)), np.tile(trial, (len(towns), 1)))


def ask(key, d):
    after = field(d, X).condition(left, d["own"] ** 2 + error**2)
    flat, east, north = after.sample(key, Z, 1, joint=True).reshape(len(towns), 3).T
    return jnp.stack([east - flat, north - flat], -1)


draws = run.get_samples()
winds = np.asarray(jax.vmap(ask)(jax.random.split(jax.random.PRNGKey(1), 800), draws))  # (draw, town, east or north)
for name, w in zip(towns, winds.transpose(1, 0, 2)):
    e, n = w.mean(0)
    ends = np.quantile(np.hypot(e, n) * (w @ [e, n]) / (e**2 + n**2), [0.05, 0.95])
    print(f"{name}: a rain wind from {np.degrees(np.arctan2(-e, -n)) % 360:.0f}°,", end=" ")
    print(f"and {np.expm1(np.hypot(e, n)):+.0%} rain where it climbs by 10 m per km ({np.expm1(ends[0]):+.0%} to {np.expm1(ends[1]):+.0%})")
```

72 gauges in three regions, and no wind anywhere in the data. To keep it short, the GEV of each gauge is boiled down to one number with an error, and the land of 13.4 is already taken out of it. The trick for reading the wind is in the last part: ask the same Gaussian process about the same place three times, once with flat land and twice with made-up hills. The difference is the wind.

It prints a rain wind from 179° in Gredos, with +52 % (35 to 74) where the land climbs by 10 m per km along it. Near Alicante it's from 54° and in Bilbao from 338°, and both of these ranges reach just below zero.
:::

With all gauges, all three numbers of the law and the land:

| | The rain wind as a map |
|---|--:|
| evidence over the map of 13.4 | +28 nats |
| size of its smooth part, in log μ for 10 m per km | 0.22 (0.15 to 0.33) |
| its lengthscale | 304 km (151 to 545) |

And here it is. A lengthscale of 304 km means that Iberia has a few winds, not hundreds. The arrows are the rain wind, and the colours say what it makes of the hillside in each cell:

::::{figure}
:label: fig-xev-hillsides-winds

:::{anywidget} figures/hillsides.mjs
:css: figures/start.css

{
  "figure": "winds",
  "alt": "Map of Iberia with arrows. The wind that the rain gauges imply blows from the south in the centre and the south-west, from the east and north-east along the Mediterranean, and from the north-west on the north coast. The real wind of ERA5 on the wettest days shows nearly the same pattern. The colours show more rain on the south side of the Sierra de Gredos and less behind it"
}
:::

Pale arrows are those that we aren't sure of. Press the second button for the real wind, and tap a cell.
::::

(xev-hillsides-step-4)=
### Step 4: Ask the real wind

Uses [Step 3](#xev-hillsides-step-3).

The model has seen rain and terrain. It has never seen a wind, so here's a real test: is $\mathbf{w}(s)$ a wind?

We know the date of each wettest day, so we look up the wind 100 m above the ground in ERA5 for those 24 hours, and weight each hour by its rain. Then we take the mean over the wettest days of the gauges around a place, with a bell curve of 75 km. That's $\bar{\mathbf{u}}(s)$, and it's the second button of the figure.

The two winds agree. The angle between them is 16° at a typical gauge, below 45° at 88 % of the gauges and below 90° at 99 %. Remember what the first one is made of: rain in buckets, and a map of the height. No weather map was involved, and it still says that Gredos gets its rain from the south and Bilbao from the north-west. The agreement isn't a surprise from physics, but it's a good sign that the model has learned the cause and not a pattern that happens to fit.

That's more than a nice check. If the real wind does the same job, we don't need to learn a map at all:

:::{prf:assumption} Rain goes with the lift of the real wind
:label: xev-hillsides-a3
:enumerator: A3

$$
\log \mu(s) = m(s) + \beta\, w_\uparrow(s)
$$

$$
w_\uparrow(s) = \bar{\mathbf{u}}(s) \cdot \nabla h_b(s)
$$

$w_\uparrow$ is the speed at which air that follows the ground is lifted, in cm/s, and $\beta$ is one number for all of Iberia.
:::

This is $w = \mathbf{u} \cdot \nabla h$ from the beginning. 5 m/s of wind against a slope of 10 m per km lift the air by 5 cm/s. The fit says that each cm/s adds 6.8 % (5.7 to 7.9). At most gauges the lift is between −1.3 cm/s, where the air sinks, and 4.2 cm/s, and that alone makes 43 % between the two.

And the evidence is +43 nats over the map of 13.4, against +28 for the learned wind. **One number with the right cause does as well as two whole fields, and more cheaply.** That's the way I'd like every covariate to be: start with the feature, see that it needs a map of its own, ask what that map *is*, and put the answer in.

(xev-hillsides-test)=
## Does it hold?

### Hidden gauges

We hide a tenth of the gauges at a time, and score all their years by a map that never saw them. Then we do it again, but hide whole blocks of about 110 by 110 km. That's the harder exam, because a hidden gauge has no neighbours left that could just tell it the answer. As a control there's a model with *shuffled hillsides*: the same as Step 3, but each gauge gets the slope of another one.

::::{figure}
:label: fig-xev-hillsides-gains

:::{anywidget} figures/hillsides.mjs
:css: figures/start.css

{
  "figure": "gains",
  "alt": "Bars with 90 percent ranges for five models. With single gauges hidden the real wind gains 76 nats (20 to 139) and a wind for each region 28 (minus 32 to 90). With whole blocks hidden both gain about 330, with ranges from about 190 to 490. The steepness, one wind for all and shuffled hillsides gain nothing there"
}
:::

The bars are 90 % ranges from drawing whole blocks again. A few nats of noise from the draws of the dials come on top. To the right of the line is better than the map of 13.4.
::::

With single gauges hidden the lift gains 76 nats (20 to 139) over all 12,551 years. That's 0.6 nats in 100 years: real, but small. The rain wind gains 28 (−32 to 90), which could be nothing. The reason is the neighbours. If there's a gauge 10 km away on the same side of the mountain, it already knows that this side is wet.

With whole blocks hidden there's no such neighbour, and the gain is 328 nats (193 to 470) with the real wind and 329 (191 to 488) with the rain wind. That's 2.6 nats in 100 years. For comparison, all of the land together gave 7.2 in [13.4](#xev-level-maps), with other gauges and an easier test. Above 900 m it's 5.0 (1.4 to 9.2). The controls behave: with blocks hidden, the steepness, the one wind for all and the shuffled hillsides gain nothing that we can tell from zero. Only the one wind for all has something at single gauges, 19 nats (2 to 37).

What doesn't change is how honest the map is. With or without hillsides about 10.5 % of the hidden years pass their 1-in-10 height. The old map was wrong about *where* the rain falls, not about how unsure it was.

And our two gauges? With their block hidden, the old map gives 60 mm at the pass and 41 mm in Muñotello. With the lift it's 66 and 35. Muñotello is right now. Puerto del Pico moves in the right direction, but its own 12 years say 132 mm, still twice as much. Air pressed through a pass, and drops that the wind carries over the top, aren't in our one number. I'd not design a bridge up there with this map.

### How wide should the blur be?

::::{figure}
:label: fig-xev-hillsides-widths

:::{anywidget} figures/hillsides.mjs
:css: figures/start.css

{
  "figure": "widths",
  "alt": "Evidence over the map without hillsides against the width of the blur, from 1 to 30 km. With the real wind it is minus 6 at 1 km, minus 1 at 5, plus 22 at 10, plus 43 at 20 and plus 37 at 30. With a wind from the rain it goes from minus 11 to plus 28 at 20 km. The steepness stays between minus 2 and plus 6"
}
:::

Move along the curves.
::::

Up to 5 km the way the ground faces is worth next to nothing, whichever wind you take. It starts to count at 10 km and is best at 20. So the hill under the gauge doesn't matter, and the mountain range does.

It makes sense if you think of the air. It needs time to rise over a hill, to turn into drops and to let them fall, and meanwhile the wind carries it on for many kilometres. The rain can't follow every gully. PRISM, the method behind the rain maps of the United States, does the same: it takes its hillsides from smoothed terrain, since the finest ones are too small to matter for rain ([Daly et al., 2002](https://www.prism.oregonstate.edu/documents/pubs/2002climres_KBapproach_daly.pdf)).

A small print: I picked the 20 km from this curve, and the curve has seen all the gauges, also those that the test above hides. It's one choice out of six, so I don't expect much from it, but the test isn't fully blind.

(xev-hillsides-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-hillsides-a1), one effect for all | more than one kind of storm in your map | an effect of zero, and leftovers that lean one way in each region | a field for the effect, or the real wind |
| [A2](#xev-hillsides-a2), a smooth rain wind | few gauges: with the 110 long records of 13.4 alone the evidence falls by 4 nats | a wind that costs more than it explains | the real wind, which doesn't have to be learned: +6 nats with the same 110 |
| [A2](#xev-hillsides-a2), it is a wind | the slope goes with something else, such as the distance to a coast | arrows that no weather map knows | check it against a wind, as in Step 4 |
| [A3](#xev-hillsides-a3), one mean wind for each place | storms from two sides | a mean wind of nearly zero between two real ones | a lift for each day and then the mean, or a [mixture](#xev-regimes) |
| [A3](#xev-hillsides-a3), more lift, more rain | small mountains and fast air, which flows round or drops its water further on | the leeward side is wet, too | the blur and the drift in one model of the flow, such as that of Smith and Barstad (2004) |
| the years are alike and the gauges independent | one storm hits many gauges | ranges that are a bit narrow | [13.5](#xev-space-time) |

A word of care about the cause. The lift fits the physics, but the model only knows that wet places and lifted places are the same ones. And $\bar{\mathbf{u}}$ is the wind on days that we picked *because* it rained. That's fine for a map. It isn't a forecast for the next windy day.

(xev-hillsides-which)=
## Which one to use

| You have | Take |
|---|---|
| flat land | nothing. The slope is zero, and so is its effect |
| mountains, a dense network, no wind | the slope to the east and to the north, each with a field |
| mountains and a reanalysis | the lift of the wind on the wettest days, with one number |
| a place with many gauges around it | don't expect much: the neighbours know most of it already |
| a place without gauges in the mountains | this is where the lift pays |
| only "aspect" from a GIS, as an angle | go back to the terrain, blur it, and take the two parts |

If you remember one thing: **a slope has no sign until you know the wind.** So don't throw a feature away because its mean effect is zero. Ask first if it points the same way everywhere.

That's the end of this chapter. We have the law at every place, with the land, the wind, the years and the ranges. What we don't have: whether two places get their worst day *on the same day*. That's for [chapter 14](#xev-ch14).

(xev-hillsides-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$ | a place | $\mathbb{R}^3$ | km |
| $\mu$ | location of the GEV of the wettest day of the year | $\mathbb{R}_{>0}$ | mm |
| $m(s)$ | $\log \mu$ of [13.4](#xev-level-maps): land, field and own part | $\mathbb{R}$ | — |
| $h_b(s)$ | height of the land after a blur of width $b$ | $\mathbb{R}$ | m |
| $b$ | standard deviation of the blur | $\mathbb{R}_{>0}$ | km |
| $\nabla h_b(s)$ | rise of the land to the east and to the north | $\mathbb{R}^2$ | m per km |
| $\mathbf{w}(s)$ | rain wind: what the rise does to $\log \mu$ | $\mathbb{R}^2$ | per 10 m per km |
| $k_m$, $k_w$ | kernels of $m$ and of each part of $\mathbf{w}$ | $\mathbb{R}$ | — |
| $\mathbf{u}$, $\bar{\mathbf{u}}(s)$ | a wind, and the mean wind of the wettest days around $s$ | $\mathbb{R}^2$ | m/s |
| $w_\uparrow(s)$ | lift of air that follows the ground | $\mathbb{R}$ | cm/s |
| $\beta$ | what a cm/s of lift adds to $\log \mu$ | $\mathbb{R}$ | per cm/s |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-spatial-fields/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-spatial-fields). Sources: the records are from AEMET, the heights from the Terrain Tiles on AWS, the forest from ESA WorldCover 2021, the coast from Natural Earth, and the wind from ERA5 (Copernicus Climate Change Service) in the open copy of Open-Meteo. The model of rain from lifted air is that of Smith and Barstad (2004), *A linear theory of orographic precipitation*, Journal of the Atmospheric Sciences 61, 1377–1391.
