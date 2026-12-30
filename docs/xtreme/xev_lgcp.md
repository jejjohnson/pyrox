---
title: "21.3 · A smooth surprise"
subtitle: "Extremes and events · point patterns"
short_title: "21.3 Spatial Cox process"
description: "Five features don't explain where the fires of Portugal start. Neighbouring regions miss in the same way. So we add a smooth random field to the log of the rate, a log-Gaussian Cox process. We put it on a triangle mesh and fit it with INLA in pyrox-lgm. The slopes change, their ranges get honest, and the field finds the regions that the features don't know."
label: "xev-lgcp"
date: "2026-12-30"
keywords: ["log-Gaussian Cox process", "LGCP", "INLA", "SPDE", "Gaussian process", "Matérn", "triangle mesh", "wildfire", "Portugal", "pyrox-lgm"]
---

+++ {"part": "abstract"}

ABSTRACT

+++

(xev-lgcp-problem)=
## The problem

In [21.2](#xev-covariates) we wrote the rate of fires in Portugal as a line in five features: people, trees, rough ground, height and crops. It fails in patches. In some regions there are four times as many fires as it says, in others a quarter, and neighbours miss in the same direction. The ranges of the slopes were 6 to 12 times too short, because the fit thinks that each fire is a separate piece of evidence.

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

A Gaussian process on 22,595 squares needs a matrix with half a billion entries. So we give the field a value only at the NODES corners of a mesh of triangles, and draw a flat plate between them. If you've used a finite-element ocean model, that's the same object.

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
(\kappa^2 - \Delta)\, (\tau f)(\mathbf{s}) = \mathcal{W}(\mathbf{s}),
\qquad \kappa = \sqrt{8} / \rho
$$ (xev-lgcp-eq-spde)

$\mathcal{W}$ is white noise, $\Delta$ the Laplacian, and $\tau$ sets the size $\sigma$. On the mesh this becomes a system of equations in which each corner only talks to its neighbours. So the *inverse* of the covariance, the precision matrix $\mathbf{Q}$, is nearly empty, and that makes it fast.

The mesh goes on for 80 km past the border. At the rim of a mesh the field is wrong, and we don't want the rim in Porto.

(xev-lgcp-step-3)=
### Step 3: Fit it with INLA

We need the slopes, the field at each corner, and the two dials. The counts are Poisson, so there's no formula for the answer. But everything in [](#xev-lgcp-eq-rate) is Gaussian *before* it sees the counts, and INLA is made for that [@rue2009]:

1. fix the two dials, and find the most likely slopes and field, with a Gaussian around it (a Laplace approximation);
2. this also tells you how well these dials explain the counts;
3. do that for a few dials (35 here), and average with those weights.

The dials get priors that prefer a simple world, with no field at all [@simpson2017penalising]. We say: a range below 20 km has a chance of 5 %, and a size above 3 too.

:::{dropdown} Code: a line and a field, with INLA

A made box of 80 km with a slope for people and two hidden regions. You can run it without the data, in about a minute.

```python
CODE
```
:::

DIALS

(xev-lgcp-step-4)=
### Step 4: Read the map

::::{figure}
:label: fig-xev-lgcp-field

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "FIELDALT"
}
:::

Tap the map. The rate is the product of the two.
::::

FIELDTEXT

A posterior also answers questions that one map can't. Where is the rate more than twice the country's mean, for sure?

::::{figure}
:label: fig-xev-lgcp-chance

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "chance",
  "alt": "CHANCEALT"
}
:::
::::

CHANCETEXT

(xev-lgcp-test)=
## Does it hold?

### What happened to the slopes?

::::{figure}
:label: fig-xev-lgcp-slopes

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "slopes",
  "alt": "SLOPESALT"
}
:::
::::

SLOPESTEXT

### Is INLA right?

NUTSTEXT

### Does it forecast better?

::::{figure}
:label: fig-xev-lgcp-scores

:::{anywidget} figures/lgcp.mjs
:css: figures/start.css

{
  "figure": "scores",
  "alt": "SCORESALT"
}
:::
::::

SCORESTEXT

BREAKS
