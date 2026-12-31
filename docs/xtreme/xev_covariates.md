---
title: "21.2 · What the land says"
subtitle: "Extremes and events · point patterns"
short_title: "21.2 Covariates"
description: "Why do fires start where they do? We let the rate of fires in Portugal depend on people, trees, terrain, height and crops, and fit it to 36,054 fires. People matter most, and rough ground comes second. Then we see that the ranges of the fit are up to twelve times too short, and that a plain map of past fires says better where next summer's fires will be. The model earns its keep where there's no such map."
label: "xev-covariates"
date: "2026-12-30"
keywords: ["inhomogeneous Poisson process", "spatial intensity", "covariates", "log-linear", "wildfire", "Portugal", "population", "block cross-validation", "NumPyro", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

[21.1](#xev-randomness) showed that fires start in the same regions every summer. Here we ask why those. We write the logarithm of the rate as a straight line in five features of the land: people, trees, rough ground, height and crops. Take a place with more people than nine tenths of the land, and one with fewer than nine tenths. The first has 13 times as many fires, everything else the same. For rough ground it's a factor of 6. The fit is very sure of itself, and it shouldn't be. **If you draw whole regions again instead of single fires, the ranges are 6 to 12 times as long.** And a smoothed map of past fires tells you better where next summer's fires start. Only in large regions without any record do the features catch up with it.

+++

(xev-covariates-problem)=
## The problem

A map of past fires tells you *where*. It doesn't tell you what a place has that others don't. And it's no help for a place without a record: another country, or the same one after its forests or villages have changed.

So we want the rate as a function of what we can see on a satellite image or a census map. You know the idea from ocean colour. You don't have a ship everywhere, so you learn the link between light and chlorophyll where you do, and then read chlorophyll from the image.

### Running example: five features of Portugal

We cut the mainland into 22,595 squares of 2 km, and give each one five numbers:

- **people** in a km², from Meta's map of about 2020 [@tiecke2017];
- **trees**, the share under tree cover in 2000, from Landsat [@hansen2013], so from before our fires;
- **rough ground**, how much the height spreads inside the square;
- **height** above the sea;
- **crops**, the share that's farmed, from ESA's map of 2021 [@zanaga2022].

The maps of people and crops are from after our fires. Fires may have changed a village or a field, so they aren't quite what you'd have known before.

The fires are the 45,382 of 21.1: a hectare or more, June to September. We learn from the ten summers 2001 to 2010 (36,054 fires) and hide 2011 to 2015 (9,328 fires).

::::{figure}
:label: fig-xev-covariates-land

:::{anywidget} figures/covariates.mjs
:css: figures/start.css

{
  "figure": "land",
  "alt": "Maps of Portugal for people, trees, rough ground, height, crops and the fitted rate, with the fires of 2015 as dots. People are dense along the coast from Lisbon to Braga. The fitted rate is highest in the north-west and lowest in the south-east"
}
:::

Go through the features. Which one looks most like the dots? Tap the map to read a square.
::::

(xev-covariates-idea)=
## The idea

**ELI5: mushrooms.** You've picked mushrooms for ten years and marked each spot on a map. Next year you're in a forest you've never been to. Your map is no use there. But maybe you've noticed that they like damp ground, moss and old spruce. Now you don't need the map. You look at the ground. That's a rate that depends on *features* and not on *places*.

:::{prf:algorithm} A rate from features
:label: xev-covariates-alg

**Input:** the places of the events, and maps of some features.

1. Write the log of the rate as a line in the features ([Step 1](#xev-covariates-step-1)).
2. Fit it: high where events are, and low everywhere else ([Step 2](#xev-covariates-step-2)).
3. Read the slopes as factors ([Step 3](#xev-covariates-step-3)).

**Output:** a rate for every place whose features you know.
:::

(xev-covariates-model)=
## The model

(xev-covariates-step-1)=
### Step 1: A line for the log of the rate

Put the features of the place $\mathbf{s}$ into a vector $\mathbf{x}(\mathbf{s})$. A rate must be positive, so the line goes into the logarithm:

$$
\log \lambda(\mathbf{s}) = \beta_0 + \boldsymbol{\beta}^\top \mathbf{x}(\mathbf{s})
$$ (xev-covariates-eq-line)

On the scale of the rate the features multiply. One more step of a feature makes the rate $e^{\beta_k}$ times as high, wherever you start. People, rough ground and trees go in as logarithms, since the step from 10 to 20 people matters more than the one from 1,000 to 1,010. Crops go in as a root. And every feature is scaled to have mean 0 and spread 1 over the land. So you can compare the slopes.

:::{prf:assumption} The features are enough
:label: xev-covariates-a1
:enumerator: A1

Two places with the same features have the same rate.
:::

:::{prf:assumption} Each fire on its own
:label: xev-covariates-a2
:enumerator: A2

Given the rate, the fires ignore each other: a Poisson process.
:::

(xev-covariates-step-2)=
### Step 2: The likelihood

It's the one from [15.1](#xev-homogeneous-poisson), with a map instead of a time axis:

$$
\log p = \sum_{i=1}^{n} \log \lambda(\mathbf{s}_i) - \int_W \lambda(\mathbf{s})\, \mathrm{d}\mathbf{s}
$$ (xev-covariates-eq-lik)

The sum wants a high rate where the fires were. The integral is the number of fires that you expect in total, and it wants a low rate everywhere. **So the empty places teach you as much as the fires.** If you only looked at the features where fires were, you'd learn that many fires are near people, and you couldn't say if that's more than the share of land near people.

Our features are constant inside a square. Then the integral is a plain sum over the squares, with no error, and the whole thing is a Poisson regression on the counts:

$$
\log p = \sum_{c} \Big( N_c \log \lambda_c - A_c\, \lambda_c \Big)
$$ (xev-covariates-eq-cells)

$N_c$ is the number of fires in square $c$ and $A_c$ its land, times the number of summers. We dropped a constant. This function has a single peak, and Newton's method finds it in a few steps. A chain with NUTS gives the same slopes and the same spreads, to the third decimal.

:::{dropdown} Code: a rate that follows a feature

Two made towns, and a rate that rises with the number of people. You can run it without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import RectangularDomain
from pyrox_xtreme.point_processes.distributions import InhomogeneousSpatialPP

jax.config.update("jax_enable_x64", True)
box = RectangularDomain.from_size([100.0, 100.0])  # km
towns = jnp.array([[30.0, 70.0], [70.0, 25.0]])


def people(s):
    """log(people in a km2): two towns that thin out."""
    away = jnp.linalg.norm(s[..., None, :] - towns, axis=-1)
    return jnp.log(20.0 + 3000.0 * jnp.exp(-((away / 12.0) ** 2)).sum(-1))


def fires(level, slope):
    """The law of a pattern, with a rate that is a power of the number of people."""
    return InhomogeneousSpatialPP(
        lambda s: level + slope * people(s),
        box,
        lambda_max=jnp.exp(level + slope * jnp.log(4000.0)),
        n_integration_points=4096,  # for the integral over the box
        max_candidates=6000,
    )


# a made pattern: twice the people make 2 ** 0.6 = 1.5 times the fires
seen = fires(-6.2, 0.6).sample(jax.random.key(0))
places, mask = seen[0], seen[1]
print(int(mask.sum()), "fires")


def model(places, mask):
    level = numpyro.sample("level", dist.Normal(-5.0, 5.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 2.0))
    numpyro.factor("fires", fires(level, slope).log_prob((places, mask)))


chain = MCMC(NUTS(model), num_warmup=300, num_samples=500, progress_bar=False)
chain.run(jax.random.key(1), places, mask)
low, mid, high = np.quantile(chain.get_samples()["slope"], [0.05, 0.5, 0.95])
print(f"slope: {mid:.2f} ({low:.2f} to {high:.2f})")
print(f"twice the people: {2**mid:.2f} times the fires")
```
:::

:::{dropdown} Code: the integral, if the feature isn't constant in a square

In the block above the number of people changes smoothly, so the integral isn't a sum over squares any more. There are two ways to do it. A grid with the trapezoid rule, or *Halton points*, which fill the box evenly but not in rows. The integral is the mean of the rate at the points times the area. It goes on from the block above:

```python
from pyrox_xtreme.point_processes import integrate_log_intensity_spatial

for method in ("qmc", "trapezoid"):
    for points in (64, 1024, 4096, 65_536):
        total = integrate_log_intensity_spatial(lambda s: -6.2 + 0.6 * people(s), box, points, method)
        print(f"{method}, {points} points: {total:.1f} fires expected")
```

| Points | Halton | Grid |
|--:|--:|--:|
| 64 | 404.2 | 438.9 |
| 1,024 | 441.4 | 440.3 |
| 4,096 | 440.3 | 440.4 |
| 65,536 | 440.5 | 440.5 |

On a map the grid needs fewer points. In three dimensions it's different, because a grid with 1,024 points has only about 10 along each side. The package uses Halton points unless you tell it something else. Always try it once with four times the points. A town that falls between them doesn't give an error, only a wrong total.
:::

(xev-covariates-step-3)=
### Step 3: Read the slopes

A slope in units of a spread is hard to picture. So sort the land by a feature. Take the place that a tenth of the land is below, and the one that a tenth is above. The other features stay as they are. How many times more fires?

| Feature | All five in the model | This feature alone |
|---|--:|--:|
| people | × 13.3 (10.2 to 16.0) | × 8.1 |
| rough ground | × 5.9 (4.0 to 7.1) | × 6.1 |
| height | × 2.1 (1.5 to 3.0) | × 1.9 |
| crops | × 1.6 (1.3 to 1.8) | × 0.6 |
| trees | × 1.2 (0.7 to 1.8) | × 3.2 |

People come first. If twice as many live somewhere, there are 1.4 times as many fires. The record names a cause for 29 % of the fires. Of those, 48 % were lit on purpose and 45 % by carelessness, and 2 % are natural. But the fit can't show you that. It only says that the two go together, and a fire near a village is also more likely to be seen and written down.

**Look at trees and crops, the last two rows.** Alone, trees make a factor of 3.2. In the full model it's 1.2, and it could as well be 0.7. The wooded land of Portugal is mostly in the rough and settled north. Once you've told the model about people and terrain, trees have little left to add. Crops even change direction. A slope is always an answer to "with *these* others held fixed".

And a slope only knows "more" or "less":

::::{figure}
:label: fig-xev-covariates-response

:::{anywidget} figures/covariates.mjs
:css: figures/start.css

{
  "figure": "response",
  "alt": "Bars for the number of fires in twelve parts of the land, sorted by one feature, with the fit as a line. For people the bars climb from 0.6 to 12.4 fires in 100 square kilometres. For trees they climb to 7 at a third under trees and fall back to 3 at sixty percent, and the line of the fit misses that fall"
}
:::

Press "Trees".
::::

The land with a third of its area under trees has the most fires, and the densest forest has fewer than half as many. A straight line can't do that. If you let each feature bend (its square goes in too), the gain on hidden summers rises only from 0.59 to 0.61 nats a fire, so we keep the lines. But "the slope of trees is about zero" doesn't mean "trees don't matter".

(xev-covariates-test)=
## Does it hold?

### How sure is it?

The fit gives the slope of people as 1.046 with a standard deviation of 0.006. That's a range of 1 % either way. Do you believe it?

It comes from A2: 36,054 fires, each one a fresh piece of evidence. Let's test that. We cut the country into squares of 50 km and draw 61 of them again with replacement, as in a bootstrap, and refit. If fires were independent, this would give the same spread. We also do it with whole summers.

::::{figure}
:label: fig-xev-covariates-slopes

:::{anywidget} figures/covariates.mjs
:css: figures/start.css

{
  "figure": "slopes",
  "alt": "The slopes of the five features with three ranges each. People 1.05, rough ground 0.68, height 0.28, crops 0.21 and trees 0.06. The ranges of the fit are shorter than the dots. The ranges from drawing summers again are longer, and those from drawing squares of land again are the longest. Only the range of trees includes zero"
}
:::
::::

**These ranges are 6 to 12 times as long.** You don't have 36,054 pieces of evidence about people and fires. You have a few dozen regions, each with habits of its own. For trees we don't even know the sign.

The fires may bring each other, which breaks A2, or the regions may differ in something we didn't measure, which breaks A1. Drawing squares again can't say which. But look where the fit is wrong. Take squares of 20 km, and compare the hidden summers with what the fit expects. (We scale its total to the fires that came, so only the map is on trial, and we use the squares with 5 or more expected.)

::::{figure}
:label: fig-xev-covariates-boxes

:::{anywidget} figures/covariates.mjs
:css: figures/start.css

{
  "figure": "boxes",
  "alt": "Portugal in squares of 20 kilometres, coloured by the number of fires that came against the number expected. The north and parts of the centre have several times as many as expected, and large areas of the south and along the central coast far fewer. Neighbouring squares have similar colours"
}
:::

Tap a square for its numbers.
::::

Only 83 of 235 squares have a count inside their 90 % range. The squared misses are 24 times as large as a Poisson law allows. And the colours come in patches: where one square has too many fires, so do its neighbours. **There's something about these regions that our five features don't know.**

### Is it better than a map?

Now the test that counts. The rival has no idea about people or trees. It puts a bump on each past fire, as in 21.1. We give it eight widths and always let it use its best one. First we hide the five summers. Then we make it harder: we hide *places* too, in squares of 50, 100 and 150 km, where neither model has seen a fire. There the map can only guess from the land next door. Each model gives a rate for the places it didn't see, and we scale the whole map to the same total before we score it.

::::{figure}
:label: fig-xev-covariates-scores

:::{anywidget} figures/covariates.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "The gain over an even map, in nats a fire, for five models of the land and five maps of past fires. In hidden summers the map with bumps of 1 kilometre has 0.90 and the land 0.59. In hidden squares of 150 kilometres the land has 0.50, and the best map 0.39"
}
:::
::::

| Hidden | Land, all five | Best map of past fires | Land minus map |
|---|--:|--:|--:|
| five summers | 0.59 | **0.90** (1 km) | −0.31 (−0.46 to −0.07) |
| and squares of 50 km | 0.55 | 0.69 (10 km) | −0.14 (−0.26 to 0.06) |
| and squares of 100 km | 0.52 | 0.66 (20 km) | −0.13 (−0.29 to 0.07) |
| and squares of 150 km | 0.50 | 0.39 (20 km) | 0.11 (−0.13 to 0.34) |

In brackets behind the map is the width of its bumps.

Read it from the top to the bottom. The land's score hardly moves. It doesn't care if it has seen a place, because it knows features and not places. That's what we wanted from it. The map loses more than half of its score.

But look how long it lasts. **In a hidden square of 100 km, what you know from the land next door is worth at least as much as the five features.** At 150 km the features seem to be ahead, but there are only a dozen such squares, and the range includes zero. So if you have a record, use it. A model with covariates is for the places where you have none. We could only test that inside Portugal. In another country people may live with fire in another way.

### Is the clumping explained?

One more look at 21.1. There we drew patterns from the map of the other summers. Now we draw them from the land:

::::{figure}
:label: fig-xev-covariates-clumps

:::{anywidget} figures/covariates.mjs
:css: figures/start.css

{
  "figure": "clumps",
  "alt": "L minus r against the distance. The fires of 2015 reach 19.5 kilometres at a distance of 20. Patterns drawn from the fit with five features reach 7.8, and an even map stays at zero"
}
:::
::::

The five features explain about 40 % of $L(r) - r$ at 10 to 20 km. The map of past summers explained about 80 %. The gap between the two can't be fires that start fires, or not much of it: the map of other summers doesn't know about this summer's fires. The patches from the map above are the likely reason.

(xev-covariates-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-covariates-a1), the features are enough | something you haven't measured differs between regions | misses in patches, ranges far too short | a smooth surprise on top, [21.3](#xev-lgcp) |
| a line in each feature | the most is in the middle | a hump in the bars that the fit cuts off | a bend or a spline, as in [8.2](#xev-splines) |
| [A2](#xev-covariates-a2), each on its own | fires bring fires | ranges too short, clumps at short distances | draw whole regions again, or [21.3](#xev-lgcp) |
| the squares are small enough | a feature changes inside a square | the slopes move with the size of the squares | smaller squares |

The last row is real here. With squares of 20 km instead of 2, the slope of height falls to a quarter and that of rough ground doubles. A village in a valley and the empty ridge above it are in one square then, and the mean of the two describes neither. If you've compared a coarse model grid with a mooring, you've seen this. The slope of people hardly changes.

(xev-covariates-which)=
## Which one to use

| You want | Use |
|---|---|
| next summer's fires, where you have a record | a map of past fires |
| a place without a record | the features of the land |
| to know what goes with fires | the features, with ranges from whole regions drawn again |
| both at once | features and a smooth surprise, [21.3](#xev-lgcp) |

If you remember one thing: **a rate from features can say something about places without a record. But don't trust its error bars, because fires in one region aren't separate pieces of evidence.**

(xev-covariates-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$, $\mathbf{s}_i$ | a place, and the place of fire $i$ | $\mathbb{R}^2$ | km |
| $W$ | the land | $\subset \mathbb{R}^2$ | — |
| $\lambda(\mathbf{s})$ | the rate of fires | $\mathbb{R}_{>0}$ | 1/km² in a summer |
| $\mathbf{x}(\mathbf{s})$ | the features, each with mean 0 and spread 1 | $\mathbb{R}^5$ | — |
| $\beta_0$ | the log of the rate where all features are at their mean | $\mathbb{R}$ | — |
| $\boldsymbol{\beta}$ | the slopes | $\mathbb{R}^5$ | — |
| $N_c$ | the fires in square $c$ | $\mathbb{N}$ | — |
| $A_c$ | the land in square $c$, times the summers | $\mathbb{R}_{>0}$ | km² |
| $\lambda_c$ | the rate in square $c$ | $\mathbb{R}_{>0}$ | 1/km² in a summer |

The features, before scaling: $\log(1 + \text{people in a km}^2)$, $\log(1 + \text{trees in \%})$, $\log(1 + \text{spread of the height in m})$, the height in km, and the root of the share of crops. The priors: $\mathcal{N}(-4, 5^2)$ for $\beta_0$ and $\mathcal{N}(0, 2^2)$ for each slope. In [the scores](#fig-xev-covariates-scores), a gain of 1 nat a fire means that the model puts $e = 2.7$ times as much rate at a typical fire as an even map does. The ranges are 90 %, from 400 draws of the 50 km squares.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-portugal-fires/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-portugal-fires). The fires are the record of the Portuguese forest service (ICNF), from the public-domain copy of [Central de Dados](https://github.com/centraldedados/incendios).
