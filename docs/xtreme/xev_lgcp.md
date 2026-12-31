---
title: "21.3 · A smooth surprise"
subtitle: "Extremes and events · point patterns"
short_title: "21.3 Spatial Cox process"
description: "Five features don't explain where the fires of Portugal start. Neighbouring regions miss in the same way. So we add a smooth random field to the log of the rate, a log-Gaussian Cox process. We put it on a triangle mesh and fit it with INLA in pyrox-lgm. The slopes of people and rough ground shrink, those of height and crops lose their sign, and the field finds the regions that the features don't know."
label: "xev-lgcp"
date: "2026-12-30"
keywords: ["log-Gaussian Cox process", "LGCP", "INLA", "SPDE", "Gaussian process", "Matérn", "triangle mesh", "wildfire", "Portugal", "pyrox-lgm"]
---

+++ {"part": "abstract"}

In [21.2](#xev-covariates) five features of the land said where fires start, and they were wrong by whole regions. Here we add a smooth random field that takes what the features leave, and fit both to one summer with INLA. The field reaches some tens of kilometres, and it's strong: on half of the land it doubles the rate or cuts it in half, or does more than that. **With the field there, the slope of people falls from 0.83 to 0.52 and that of rough ground from 0.87 to 0.37. For height and crops we no longer know the sign.** The field makes a much better map of hidden fires than the features alone. In whole hidden squares the lead isn't sure. A smoothed map of the same fires is about as good. But it can't tell you how sure it is, and this one can.

+++

(xev-lgcp-problem)=
## The problem

In [21.2](#xev-covariates) we wrote the rate of fires in Portugal as a line in five features: people, trees, rough ground, height and crops. It fails in patches. In some regions there are four times as many fires as it says, in others a quarter, and neighbours miss in the same direction. And the ranges of the slopes were 6 to 12 times too short, because the fit takes each fire for a separate piece of evidence.

You know this from mapping sea level. You take out the mean field and the tide, and what's left isn't white noise. It's eddies. You wouldn't write a formula for each eddy. You say how large and how strong they are, and let the data draw the map. That's optimal interpolation, or a Gaussian process.

**We do the same with the log of a rate.** The features say what they can. A smooth random field takes the rest.

### Running example: one summer

We take the summer of 2015: 1,747 fires of a hectare or more, from June to September. One summer is what you'd have at the end of the season, and it's few enough that the field has something to do. The fires are counted in 22,595 squares of 2 km.

(xev-lgcp-idea)=
## The idea

**ELI5: a teacher and a bumpy lawn.** Somebody scattered seeds on a lawn. You know that more seeds grow where it's sunny, so you make a guess from the sun. But in one corner there's far more grass than the sun explains, and it's not one lucky blade, it's the whole corner. The soil must be better there. You can't see soil. But you can say "around here, everything is a bit more", and you'd expect the same just next to it.

That "around here" is the field. It has two dials: how far it reaches and how strong it is.

:::{prf:algorithm} A rate with a smooth surprise
:label: xev-lgcp-alg

**Input:** the events, counted in small squares, and the features of the squares.

1. Add a smooth random field to the log of the rate ([Step 1](#xev-lgcp-step-1)).
2. Give the field a value at each corner of a triangle mesh ([Step 2](#xev-lgcp-step-2)).
3. Fit slopes, field and dials together with INLA ([Step 3](#xev-lgcp-step-3)).
4. Read the map, and how sure it is ([Step 4](#xev-lgcp-step-4)).

**Output:** a rate for every place with its range, split into what the features say and what they don't.
:::

(xev-lgcp-model)=
## The model

(xev-lgcp-step-1)=
### Step 1: A surprise in the log of the rate

$$
\log \lambda(\mathbf{s}) = \beta_0 + \boldsymbol{\beta}^\top \mathbf{x}(\mathbf{s}) + f(\mathbf{s})
$$ (xev-lgcp-eq-rate)

$$
f \sim \mathcal{GP}\big(0,\, k_{\rho, \sigma}\big)
$$ (xev-lgcp-eq-field)

The first two terms are those of 21.2. $f$ is a Gaussian process on the map, with a Matérn kernel. The range $\rho$ is the distance at which the correlation has dropped to 0.14, and $\sigma$ is how strong the field is. Since it's in the log, a surprise of $f = 0.7$ means twice as many fires.

Given the rate, the fires are a Poisson process. But the rate is random now too, so this is a **Cox process** [@moller1998; @diggle2013]. In time you've met it in [17.1](#xev-cox-process).

::::{figure}
:label: fig-xev-lgcp-surprise

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "surprise",
  "alt": "A map of Portugal with a random smooth field that makes some regions red, with more fires, and others blue, with fewer. Sliders change its range and its size"
}
:::

Draw a few surprises before you look at any data. With a range of 20 km the country is speckled. With 200 km there's one bump in the north and another in the south.
::::

:::{prf:assumption} One range and one size
:label: xev-lgcp-a1
:enumerator: A1

The surprise is as smooth and as strong in the north as in the south.
:::

:::{prf:assumption} The field is smooth
:label: xev-lgcp-a2
:enumerator: A2

What the features miss changes slowly from place to place, on scales larger than the mesh.
:::

(xev-lgcp-step-2)=
### Step 2: A mesh in place of 22,595 numbers

A Gaussian process on 22,595 squares needs a matrix with half a billion entries. So we give the field a value only at the 413 corners of a mesh of triangles, and draw a flat plate between them. If you've used a finite-element ocean model, that's the same object.

::::{figure}
:label: fig-xev-lgcp-mesh

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "mesh",
  "alt": "A mesh of triangles over Portugal, 20 kilometres wide on the land and wider in the sea and over Spain, with the fires of 2015 as dots"
}
:::
::::

A Matérn field is the solution of a diffusion equation with noise as its source [@lindgren2011spde]:

$$
\begin{aligned}
(\kappa^2 - \Delta)\, (\tau f)(\mathbf{s}) &= \mathcal{W}(\mathbf{s}) \\
\kappa &= \sqrt{8} / \rho
\end{aligned}
$$ (xev-lgcp-eq-spde)

$\mathcal{W}$ is white noise, $\Delta$ the Laplacian, and $\tau$ sets the size $\sigma$. On the mesh this becomes a system of equations in which each corner only talks to its neighbours, and to theirs. So the *inverse* of the covariance, the precision matrix $\mathbf{Q}$, is nearly empty, and that makes it fast.

The mesh goes on for 80 km past the border. At the rim of a mesh the field is wrong, and we don't want the rim in Porto.

(xev-lgcp-step-3)=
### Step 3: Fit it with INLA

We need the slopes, the field at each corner, and the two dials. The counts are Poisson, so there's no formula for the answer. But everything in [](#xev-lgcp-eq-rate) is Gaussian *before* it sees the counts, and INLA is made for that [@rue2009]:

1. fix the two dials, and find the most likely slopes and field, with a Gaussian around it (a Laplace approximation);
2. this also tells you how well these dials explain the counts;
3. do that for a few dials (35 here), and average with those weights. We also correct the means of each Gaussian a little, with a short variational step.

The dials get priors that prefer a simple world, with no field at all [@simpson2017penalising]. We say: a range below 20 km has a chance of 5 %, and a size above 3 too.

:::{dropdown} Code: a line and a field, with INLA

A made box of 80 km with a slope for people and two hidden regions. You can run it without the data, in about a minute.

```python
import jax
import numpy as np
import pyrox_lgm as lgm

jax.config.update("jax_enable_x64", True)

# squares of 4 km in a box of 80 km
x, y = np.meshgrid(np.arange(2.0, 80.0, 4.0), np.arange(2.0, 80.0, 4.0))
middle = np.column_stack([x.ravel(), y.ravel()])
area = np.full(len(middle), 16.0)  # km2


def mesh(low, high, edge):
    """Corners on a grid, and two triangles for each of its squares."""
    side = np.arange(low, high + edge / 2, edge)
    n = len(side)
    corners = np.array([(a, b) for b in side for a in side])
    first = np.array([i + n * j for j in range(n - 1) for i in range(n - 1)])
    lower = np.column_stack([first, first + 1, first + n])
    upper = np.column_stack([first + 1, first + n + 1, first + n])
    return corners, np.concatenate([lower, upper])


# a mesh that goes 20 km past the box, since a field is wrong near its rim
field = lgm.SPDE(
    mesh=mesh(-20.0, 100.0, 10.0),
    name="field",
    # P(range < 10 km) = 0.05 and P(size > 3) = 0.05
    prior=lgm.PCMatern(10.0, 0.05, 3.0, 0.05, d=2),
)

# a made truth: people thin out from the west, and two regions with more fires than that says
people = 1.0 - middle[:, 0] / 40.0
hidden = 1.6 * np.exp(-((middle - [60.0, 60.0]) ** 2).sum(1) / 300.0)
hidden -= 1.2 * np.exp(-((middle - [20.0, 25.0]) ** 2).sum(1) / 300.0)
rng = np.random.default_rng(0)
fires = rng.poisson(area * np.exp(-2.6 + 0.8 * people + hidden)).astype(float)
print(f"{fires.sum():.0f} fires in {len(fires)} squares")

data = {"y": fires, "offset": np.log(area), "field": middle, "people": people}
fixed = lgm.FixedEffects(("intercept", "people"), prior_precision=0.04)
model = lgm.LGM(components=(field,), fixed=fixed, likelihood=lgm.Poisson())
fit = lgm.inla(model, data, theta_init=np.log([40.0, 1.0]))

slope = fit.fixed["people"]
print(f"slope of people: {slope.mean:.2f} (sd {slope.sd:.2f}), the truth is 0.80")
dials = fit.hyperpar["field.range_sigma"]
print(
    f"range {dials.mean[0]:.0f} km (sd {dials.sd[0]:.0f}), size {dials.mean[1]:.2f} (sd {dials.sd[1]:.2f})"
)

# the log of the rate in each square, against the truth
log_rate = fit.theta_weights @ fit.predictor_means - np.log(area)
truth = -2.6 + 0.8 * people + hidden
print(f"correlation with the true map: {np.corrcoef(log_rate, truth)[0, 1]:.2f}")
print(f"with people alone it would be: {np.corrcoef(people, truth)[0, 1]:.2f}")
```
:::

For the fires of 2015 the dials are:

| Dial | Mean | 95 % range |
|---|--:|--:|
| range $\rho$ | 75 km | 53 to 106 |
| size $\sigma$ | 1.28 | 1.03 to 1.58 |

75 km is a bit less than from Porto to Viseu: regions, not villages. And one $\sigma$ is a factor of $e^{1.28} = 3.6$. That's a lot for something the features know nothing about. The size holds up when we check it [below](#xev-lgcp-nuts), the range less so.

(xev-lgcp-step-4)=
### Step 4: Read the map

::::{figure}
:label: fig-xev-lgcp-field

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "Three maps of Portugal. The first is what the land says, highest in the north-west. The second is the surprise, above one in the north, at the north-eastern border and around Lisbon, and below one in most of the south. The third is their product, with a circle at Porto"
}
:::

Tap the map. The rate is the product of the two.
::::

On a quarter of the land the surprise is more than a factor of 2, and on another quarter it's less than a half. It's largest in the north-east, at the Spanish border near Freixo de Espada à Cinta. The model with features alone expects 6 fires there, within 15 km. 34 came. With the field the fit says 30. Is that the place? Not much of it. The 14 other summers had 14 fires a year there, in years with nearly twice as many fires in the whole country. That would make 8 in a summer like 2015. So here the field is mostly this one summer. **The field doesn't tell you why. It tells you where to go and ask.**

A posterior also answers questions that one map can't. Where is the rate more than twice the country's mean, for sure?

::::{figure}
:label: fig-xev-lgcp-chance

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "chance",
  "alt": "A map of Portugal with the chance that the rate is more than twice the mean of the country. It's near one in the north-west, around Lisbon and at a spot on the north-eastern border, and near zero in most of the south"
}
:::
::::

Twice the mean is 4 fires in 100 km² in this summer. We say "for sure" when the chance is above 95 %. That's 8 % of the land. About 80 % is surely below, and for 12 % we can't say. If you only look at the middle map, 13 % of the land is above the line, and you don't see that a third of it is a guess.

(xev-lgcp-test)=
## Does it hold?

### What happened to the slopes?

::::{figure}
:label: fig-xev-lgcp-slopes

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "slopes",
  "alt": "The slopes of five features with their ranges, for the land alone and with the field. People fall from 0.83 to 0.52 and rough ground from 0.87 to 0.37. Trees, height and crops are near zero with the field"
}
:::
::::

| Feature | The land alone | With the field | 95 % range |
|---|--:|--:|--:|
| people | 0.83 | 0.52 | 0.44 to 0.60 |
| rough ground | 0.87 | 0.37 | 0.26 to 0.47 |
| height | 0.17 | 0.05 | −0.04 to 0.15 |
| trees | 0.01 | −0.02 | −0.13 to 0.09 |
| crops | 0.19 | −0.08 | −0.17 to 0.02 |

The ranges are 1.3 to 1.7 times as long as without the field. But that isn't the news. **The slopes moved much further than their old ranges allowed.** The land alone gave people 0.83 with a standard deviation of 0.03, and the answer with the field is 0.52.

Which one is right? They answer two questions. Alone, a slope may use everything, also that the whole north is hilly *and* has many fires, for whatever reason. The field takes what changes slowly, over tens of kilometres. So we read the new slopes as mostly a comparison of places in the same region: this valley and that ridge, the village and the land around it. People and rough ground still count there. For height and crops we can't tell.

You know this from sea level and temperature. Over the whole ocean the two go together, because the tropics are warm and high. Take out the large scales, and you see what an eddy does.

(xev-lgcp-nuts)=
### Is INLA right?

INLA approximates twice: a Gaussian around the most likely field, and a few dials in place of all. So we ran a chain with NUTS on the same model and the same mesh, 1,500 draws, no approximation.

| | INLA | NUTS | NUTS, finer mesh |
|---|--:|--:|--:|
| corners | 413 | 413 | 1,104 |
| triangles on the land | 20 km | 20 km | 12 km |
| slope of people | 0.52 | 0.52 | 0.53 |
| slope of rough ground | 0.37 | 0.37 | 0.36 |
| size $\sigma$ | 1.28 | 1.31 | 1.32 |
| range $\rho$ | 75 km | 76 km | **45 km** |

**For the slopes and the dials, INLA and the chain agree.** The maps are close. INLA's log rate is higher by 0.10 on average, 0.16 in the emptiest fifth of the squares and 0.03 in the busiest, where the posterior itself is unsure by 0.47. So INLA expects slightly too many fires where there are few.

Now look at the last column. With smaller triangles the range drops to 45 km (34 to 60). The coarse mesh can't draw a small bump, so it makes the field smoother than the fires want it. The slopes don't care. The map does a little: it has more detail, and it's less sure of itself, with a standard deviation that's a third larger on a typical square. **So don't read the range as a fact about Portugal.** It's a few tens of kilometres, and if you need it better, make the mesh finer until it stops moving. We didn't get that far.

### Does it forecast better?

::::{figure}
:label: fig-xev-lgcp-scores

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "Gains of five maps on hidden fires. The land 0.56, the field 0.87, both 0.90, a smoothed map of the same fires 0.87, and a map of the other summers 0.99. With squares hidden, the land has 0.56, the field 0.76, both 0.82, and the smoothed map 0.74"
}
:::
::::

First we toss a coin for each spot with a fire. Heads, we learn from it (883 fires), tails, we hide it (864). Then we hide whole squares of 50 km, a fifth of them at a time. A gain is in nats for each hidden fire, over an even map. (These fits take only the best value of the dials, with the mesh of 20 km. We didn't score the finer mesh.)

| Map | Half of the fires hidden | Squares of 50 km hidden |
|---|--:|--:|
| the land | 0.56 | 0.56 |
| the field | 0.87 | 0.76 |
| land and field | **0.90** | **0.82** |
| the same fires, smoothed | 0.87 (10 km) | 0.74 (20 km) |
| the 14 other summers, smoothed | **0.99** (1 km) | |

Now the differences, with the squares drawn again for the 90 % ranges:

- **Over the land alone** the field wins 0.33 nats a fire (0.14 to 0.49) on hidden fires. In hidden squares it's 0.26, but the range goes from −0.06 to 0.49.
- **Over a smoothed map** it's a tie, 0.03 (−0.01 to 0.07), and 0.09 (−0.04 to 0.20) in hidden squares. We let the smoothed maps, here and in the next line, use the width that turned out best on the hidden fires, which helps them a bit.
- **Against 14 other summers** it's −0.09 (−0.22 to 0.07). Half a summer with a good model isn't clearly worse than 14 summers with a simple one, and it isn't better.

So why bother? Because of the ranges. Cut the country into squares of 20 km and ask how many of the hidden fires are in each. We look at the squares where a model expects 2 or more. The land alone has 82 of 126 inside its 90 % range. With the field it's 86 of 94. The model itself would expect about 94 % (with counts, a 90 % range holds a bit more), so it's close. **A smoothed map gives you a number. This gives you a number and an honest try at its error.**

(xev-lgcp-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-lgcp-a1), one range and one size | the south behaves in another way than the north | misses that are too large in one part | a range that changes with the place, or a fit for each part |
| [A2](#xev-lgcp-a2), the field is smooth | events come in clumps smaller than a triangle | $g$ is still high at short distances | a finer mesh, or events that start events, [chapter 22](#xev-ch22) |
| the features and the field are separate | a feature is itself a smooth map | its slope gets a wide range, and the field takes its share | say that the data can't separate them |
| the mesh is fine enough | the range is near the length of a triangle | the range changes with the mesh | a finer mesh |
| the field stays the same | the regions change from summer to summer | last summer's field doesn't help | a field in space and time, [22.6](#xev-space-time-gp) |

(xev-lgcp-which)=
## Which one to use

| You want | Use |
|---|---|
| a map of one season, and nothing else | smooth it, and choose the width by hiding events |
| a map that says how sure it is | this page |
| the effect of a feature | this page, and say that the field is in the model |
| next year's map, and you have many years | start with a map of past events, [21.2](#xev-covariates) |
| a place far from every event | the features. At 150 km they seemed ahead of a map in [21.2](#xev-covariates), but not for sure |

If you remember one thing: **if your features miss by whole regions, put a smooth field in the model. The slopes may change a lot, and you get a range for every place.**

(xev-lgcp-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$ | a place | $\mathbb{R}^2$ | km |
| $\lambda(\mathbf{s})$ | the rate of fires | $\mathbb{R}_{>0}$ | 1/km² in a summer |
| $\mathbf{x}(\mathbf{s})$ | the five features, with mean 0 and spread 1 | $\mathbb{R}^5$ | — |
| $\beta_0$, $\boldsymbol{\beta}$ | level and slopes | $\mathbb{R}$, $\mathbb{R}^5$ | — |
| $f(\mathbf{s})$ | the field, the surprise in the log of the rate | $\mathbb{R}$ | — |
| $k_{\rho, \sigma}$ | the Matérn kernel of the field, with smoothness 1 | $\mathbb{R}$ | — |
| $\rho$ | the range, where the correlation is 0.14 | $\mathbb{R}_{>0}$ | km |
| $\sigma$ | the standard deviation of the field | $\mathbb{R}_{>0}$ | — |
| $\kappa$ | $\sqrt{8} / \rho$ | $\mathbb{R}_{>0}$ | 1/km |
| $\tau$ | the number that gives the field its size, $1 / (2 \sqrt{\pi}\, \kappa\, \sigma)$ | $\mathbb{R}_{>0}$ | km |
| $\Delta$, $\mathcal{W}$ | the Laplacian, and white noise | — | 1/km², 1/km |
| $\mathbf{Q}$ | the precision of the field at the corners | $\mathbb{R}^{V \times V}$ | — |

$V$ is the number of corners. The priors: $\mathcal{N}(-4, 2^2)$ for the level, $\mathcal{N}(0, 2^2)$ for each slope, and for the field $P(\rho < 20\ \text{km}) = 0.05$ and $P(\sigma > 3) = 0.05$.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-portugal-fires/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-portugal-fires). The fires are the record of the Portuguese forest service (ICNF), from the public-domain copy of [Central de Dados](https://github.com/centraldedados/incendios). A fit where INLA leaves some parameters to a chain is in [11.6](#sec-nb-sites-inla).
