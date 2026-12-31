---
title: "21.1 · Thrown at random?"
subtitle: "Extremes and events · point patterns"
short_title: "21.1 Randomness"
description: "1,747 forest fires started in Portugal in the summer of 2015, and on a map they look clumped. We measure the clumping with Ripley's K, L and the pair correlation g, and see that at 10 km and beyond most of it comes from the map: fires start in the same regions every summer. What's left at short distances is partly an artefact of the record."
label: "xev-randomness"
date: "2026-12-30"
keywords: ["point pattern", "complete spatial randomness", "Ripley's K", "L function", "pair correlation", "wildfire", "Portugal", "edge correction", "envelope test", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

In the summer of 2015, 1,747 forest fires of a hectare or more started in Portugal. On a map they're clumped. Does one fire bring the next, or do fires just start in the same places every year? We count neighbours to find out. That's what Ripley's $K$ does, and $L$ and $g$ are two better ways to draw it. Against an even map the fires are far too close together. But the answer changes once we compare with a map of the other summers. **At 10 km, a fire has 22 neighbours more than on an even map, and 16 of them are there because of that map. They don't need fires that start fires.** Of what's left at short distances, a good part is place names in the record, and fires that were put out and came back.

+++

(xev-randomness-problem)=
## The problem

So far our events were dots on a line, the time axis. Now they're dots on a map. A lot carries over: there's a rate, and you can count. But a map has one question that comes up before any other. **Are the dots thrown at random?**

If they are, there's nothing more to learn from where they lie. If they aren't, there can be two quite different reasons:

1. **The land differs.** Some places have more forest, more people, more sparks. Each fire comes on its own, but the chance isn't the same everywhere.
2. **The events know each other.** A fire throws embers and starts a second one nearby.

You know this from drifters. They pile up in convergence zones, though no drifter knows any other. That's reason one. Fish pile up because they swim in schools. That's reason two. On a single map the two can look the same.

### Running example: a summer of fires in Portugal

The Portuguese forest service (ICNF) writes down every fire: when the alarm came, where, and how much burned. We take the forest fires of at least 1 hectare on the mainland, from June to September. In 2015 that's 1,747. The 14 other summers from 2001 to 2014 have 43,635, and we keep them for later.

::::{figure}
:label: fig-xev-randomness-record

:::{anywidget} figures/randomness.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "A map of Portugal with 1,747 dots, most of them in the north-west. A circle is drawn round one fire, and the fires inside it are marked and counted. Within 10 kilometres a fire has 28 others on average. With the same number of fires spread evenly it would be 6"
}
:::

Tap a fire to count its neighbours, and move the slider to change the distance.
::::

(xev-randomness-idea)=
## The idea

**ELI5: raisins in a cake.** Somebody bakes a raisin cake. Did they stir well? Pick a raisin and count how many others are within 1 cm. Do it for every raisin, and take the mean. If the dough was stirred well, you can work out what the mean should be: only the number of raisins and the size of the cake matter. If you count more, the raisins stick together. But look out: a layer of raisins at the bottom gives you a high count too, and no raisin sticks to any other. They just sank.

:::{prf:algorithm} Is a pattern random?
:label: xev-randomness-alg

**Input:** the places of the events, and the outline of the land.

1. Count the neighbours of each event at every distance: $K$, $L$, $g$ ([Step 1](#xev-randomness-step-1)).
2. Correct for the edge ([Step 2](#xev-randomness-step-2)).
3. Draw patterns from a map that you think explains it, and count in them too ([Step 3](#xev-randomness-step-3)).
4. See if the real counts stay among the drawn ones ([Step 4](#xev-randomness-step-4)).

**Output:** by how much, and at which distances, the events are closer together than that map says.
:::

(xev-randomness-model)=
## The model

(xev-randomness-step-1)=
### Step 1: Count the neighbours

Call the mean rate $\bar\lambda$, in events for each km². Stand on a typical event and count the others within a distance $r$. The mean of this count is $\bar\lambda\, K(r)$. So $K$ is a count divided by a rate:

$$
K(r) = \frac{1}{\bar\lambda}\; \mathbb{E}\!\left[
\begin{array}{c}\text{other events within } r \\ \text{of a typical one}\end{array}
\right]
$$ (xev-randomness-eq-k)

Its unit is km². You can read it as an area: how much land at the mean rate holds as many events as you see. If the events ignore each other and the rate is the same everywhere, then the land within $r$ is just a disc, and

$$
K(r) = \pi r^2
$$ (xev-randomness-eq-csr)

This case has a name, **complete spatial randomness**. It's a Poisson process with a constant rate, the map's version of [15.1](#xev-homogeneous-poisson).

$K$ grows like $r^2$, so everything on a plot of $K$ looks like a parabola. Take the root and you get a straight line. Subtract the line and randomness is zero:

$$
L(r) = \sqrt{K(r)/\pi}, \qquad L(r) - r = 0
$$ (xev-randomness-eq-l)

:::{dropdown} On a line, in a volume, and the nearest neighbour

In time there's only one direction, and in the ocean or the crust there are three. $K$ is then the length or the volume within $r$: $2r$ on a line, $\pi r^2$ on a map and $\tfrac{4}{3} \pi r^3$ in a volume. `csr_ripleys_k(r, n_dims)` has them all.

There's also a quicker look than $K$: how far is it to the nearest neighbour? For a random pattern on a map it's on average

$$
\frac{1}{2 \sqrt{\bar\lambda}}
$$

So with 2 fires in 100 km² the next one is 3.5 km away. If yours are much closer, there are clumps. (`hpp_spatial_nearest_neighbor_distance` does it in any dimension.) But it's one number, and it only sees the smallest distances.
:::

$K$ and $L$ add up everything *within* $r$. A clump of 2 km still lifts $K$ at 30 km. To see at which distance it happens, look at a thin ring instead of the disc:

$$
g(r) = \frac{1}{2 \pi r}\, \frac{\mathrm{d} K}{\mathrm{d} r}
$$ (xev-randomness-eq-g)

This is the **pair correlation**. $g(r) = 3$ says: pairs at this distance are three times as common as at random. If you've used a structure function or a variogram, it's the same step, from "up to this lag" to "at this lag".

::::{figure}
:label: fig-xev-randomness-curves

:::{anywidget} figures/randomness.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Curves against the distance from 0 to 50 kilometres. For the fires L minus r goes up from 3 kilometres to 35. Patterns from an even map stay near zero. Patterns from the map of the other summers go up to 31 and lie a bit below the fires. In g the fires start near 10, drop to 5 within the first kilometres and then fall slowly, and the map of the other summers starts at 5"
}
:::

The same fires as $K$, $L$ and $g$. Which one shows you most?
::::

(xev-randomness-step-2)=
### Step 2: Mind the edge

A fire on the coast has no neighbours in the sea, and one at the border none in Spain, because the record stops there. So a plain count is too low. We need to know how many pairs of a given lag *could* have been seen.

Take the shape $W$ of the land, copy it, and shift the copy by a lag $\mathbf{h}$. The area where the two overlap is $\gamma(\mathbf{h})$. Pairs with this lag can only start there. So each pair gets the weight $1/\gamma$:

$$
\hat K(r) = \frac{|W|^2}{n(n-1)} \sum_{i \neq j}
\frac{\mathbb{1}\big(\lVert \mathbf{s}_i - \mathbf{s}_j \rVert \leq r\big)}{\gamma(\mathbf{s}_i - \mathbf{s}_j)}
$$ (xev-randomness-eq-khat)

Here $n$ is the number of events and $|W|$ the area of the land. It's the same trick as the unbiased estimate of an autocovariance, where you divide by the number of pairs at each lag and not by the length of the series.

For a rectangle $\gamma$ is a product of two lengths. Portugal is no rectangle. We draw it in cells of 2 km, and get $\gamma$ for all shifts with one Fourier transform.

(xev-randomness-step-3)=
### Step 3: Draw what you'd expect

Is $L(r) - r = 11$ km at a distance of 10 km a lot? For that you need to know what chance does. The simplest way is to make it happen. We scatter 1,747 fires over the land, count, and do it 499 times. For an even map, that's this:

| Distance | The fires | 499 even patterns |
|--:|--:|--:|
| 1 km | 3.3 km | 0.0 km |
| 5 km | 6.8 km | 0.0 km |
| 10 km | 11.3 km | 0.0 km |
| 20 km | 19.5 km | 0.0 km |

Not even close. In plain counts: a fire has 28 others within 10 km, and in an even pattern it'd have 6.

So fires bring fires? **No. All we've shown is that Portugal isn't a well-stirred cake.** Most forest fires are in the north-west, and hardly any in the south-east. We threw darts at the wrong board.

A better board: the map of where fires *usually* start. We take the 43,635 fires of the 14 other summers and put a small bump of 1 km on each. The width was chosen by hiding each of the 14 summers in turn, and scoring its fires with a map of the others. (Bumps of 0.7 and 1.5 km score worse. That they're so narrow tells you how much fires come back to the same villages.) The sum of the bumps is a map of chances. Then we scatter 1,747 fires on *that* map, one by one. They don't know each other. Can you tell which is the real summer?

::::{figure}
:label: fig-xev-randomness-guess

:::{anywidget} figures/randomness.mjs
:css: figures/start.css

{
  "figure": "guess",
  "alt": "Three maps of Portugal with 1,747 dots each, in a random order. One is evenly filled. The two others are both dense in the north-west and round Lisbon and nearly empty in the south, and only one of them is the real summer"
}
:::
::::

(xev-randomness-step-4)=
### Step 4: Compare the whole curve

At each distance we have 499 values. It's tempting to take the middle 95 % of them at each $r$ and call everything outside a discovery. But you look at 100 distances, and then one of them is outside far more often than one time in 20. So we ask one question about the whole curve. How far is it from the mean $\bar L$ of the drawn ones at its worst point, in standard deviations $s$?

$$
T = \max_r \frac{\big| \hat L(r) - \bar L(r) \big|}{s(r)}
$$ (xev-randomness-eq-t)

Work out the same number for each drawn pattern. If the real $T$ is larger than all 499, the chance of that is at most $1/500$. The bands for $K$ and $L$ in [the figure](#fig-xev-randomness-curves) are drawn this way: a whole curve stays inside 95 times in 100. For $g$ the band is the simple one, at each distance on its own.

:::{prf:assumption} One rate, or a map we trust
:label: xev-randomness-a1
:enumerator: A1

The drawn patterns come from the right map of chances. If the map is wrong, the test tells you so, and you may mistake it for clumping.
:::

:::{prf:assumption} The places are right
:label: xev-randomness-a2
:enumerator: A2

An event is where the record says it is.
:::

:::{dropdown} Code: K of a pattern, and a test

The pattern here is made: a rate that rises towards the east, and no clumps. So you can run it without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes import RectangularDomain
from pyrox_xtreme.point_processes.primitives import (
    csr_ripleys_k,
    rectangle_set_covariance,
    ripleys_k,
)

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
side, r = 100.0, jnp.linspace(1.0, 25.0, 25)  # km
gamma = rectangle_set_covariance(RectangularDomain.from_size([side, side]))
all_real = jnp.ones(200, bool)  # no padding


def even():
    return rng.uniform(0, side, (200, 2))


def rising():
    """The rate is a straight line from the west (0) to the east (its top)."""
    return np.column_stack([side * np.sqrt(rng.uniform(size=200)), rng.uniform(0, side, 200)])


@jax.jit
def lifted(places):
    """L(r) - r."""
    return jnp.sqrt(ripleys_k(places, all_real, r, gamma) / jnp.pi) - r


def test(places, draw, many=199):
    """How often does a drawn pattern lie as far out as this one?"""
    drawn = np.array([lifted(draw()) for _ in range(many)])
    mean, sd = drawn.mean(0), drawn.std(0, ddof=1)
    far = lambda curve: np.max(np.abs(curve - mean) / sd, axis=-1)
    return (1 + np.sum(far(drawn) >= far(lifted(places)))) / (1 + many)


fires = rising()
print("K at 10 km:", round(float(ripleys_k(fires, all_real, r, gamma)[9])))
print("if random: ", round(float(csr_ripleys_k(r, 2)[9])))
print("chance, against an even map:  ", test(fires, even))
print("chance, against the right map:", test(fires, rising))
```
:::

(xev-randomness-test)=
## Does it hold?

Now the real fires against the better map:

| Distance | The fires | Map of the other summers |
|--:|--:|--:|
| 1 km | 3.3 km | 1.2 km |
| 5 km | 6.8 km | 4.9 km |
| 10 km | 11.3 km | 9.0 km |
| 20 km | 19.5 km | 16.2 km |

In counts at 10 km: 28 for the fires, 22.5 for the map of the other summers, 6 for an even map. **So 16 of the 22 neighbours too many are there because of the map.** At 1 km it's only about a fifth of them. That's reason one. The rest is real too: the fires lie outside the band, and none of the 499 drawn patterns is as far out.

### Can the test tell the reasons apart?

We can't look behind the real fires. But we can make patterns with a known recipe and see what the test says:

::::{figure}
:label: fig-xev-randomness-recipes

:::{anywidget} figures/randomness.mjs
:css: figures/start.css

{
  "figure": "recipes",
  "alt": "A made pattern on the map, and its curve of L minus r beside the bands of the two maps. A pattern drawn from the map of the other summers, without any clumps, is far above the band of the even map and inside the band of its own. With clumps on top it is above that band from the shortest distance on"
}
:::

Press the four recipes.
::::

| Made pattern | Alarms against an even map | Alarms against the other summers |
|---|--:|--:|
| even, no clumps | 9 of 100 | 100 of 100 |
| **other summers, no clumps** | **100 of 100** | 6 of 100 |
| even, clumps | 100 of 100 | 100 of 100 |
| other summers, clumps | 100 of 100 | 100 of 100 |

A fair test gives about 5 false alarms in 100, and 9 is still within luck. Look at the second row. There's no clumping in these patterns at all, and the test against an even map raises the alarm every time. The test isn't wrong. It asked "is this an even pattern?", and the answer is no. **It's only wrong if you read "not even" as "they attract each other".** And the first row shows the other side: hand the test the wrong map, and it raises the alarm on a pattern that's perfectly random.

### What's left at short distances?

Pairs of fires less than 1 km apart, but not at the same spot, are 1.62 times as common as the map says. Is that a fire that starts the next one? Look at the record before you say so.

- **Place names.** 438 of the 1,747 fires share their exact coordinates with another one, up to 13 at one spot. Many places in the record are the name of a village, and not where the fire was. If you keep one fire for each spot, which also throws out some that really were two, $L(r) - r$ at 1 km falls from 3.3 to 1.8 km, where the map alone gives 1.2. At 20 km nothing is left: 16.0 km, and the map gives 16.1.
- **Fires that came back.** 163 are marked as a *rekindling*: an old fire wasn't quite out. (76 of them are among the 438 above.) That's a fire that starts a fire. It's also something a fire brigade writes in its report, and not something you'd need $K$ for.
- **The map is drawn in squares of 2 km.** It can't know that a village is in one corner of its square. So below 2 km a part of the difference may be the map's own blur.
- **The same day.** 16 % of the pairs less than 1 km apart (but not at the same spot) began within a day of each other. If you shuffle the dates, it's 2 %. A hot, windy day lights up a whole district, so this doesn't prove that one fire lit the other.

Even with one fire a spot, the pattern doesn't pass the test, because of the short distances. So something's left, and one summer's map of places can't say what. For that you need time as well as space, and that's chapter 22, which starts with [22.1](#xev-space-time-rate).

### Is 2015 special?

::::{figure}
:label: fig-xev-randomness-summers

:::{anywidget} figures/randomness.mjs
:css: figures/start.css

{
  "figure": "summers",
  "alt": "For each of 15 summers, how common pairs of fires are at six distances, against the map of the other summers. In 2015 the curve falls from 1.62 below 1 kilometre to 1.13 at 20 to 40 kilometres. Some summers are above one at every distance, and others below"
}
:::

Move the slider through the summers.
::::

Some summers, such as 2005, 2009 and 2013, are above the line at *all* distances, up to 40 km. Others, such as 2007 and 2008, are below it. A clump of embers doesn't reach 40 km. So this isn't fires starting fires either: in some summers the fires gather more in the usual regions, and in others they spread out more. **Each summer has its own map.** [21.3](#xev-lgcp) draws one.

(xev-randomness-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-randomness-a1), the right map | the rate differs from place to place | $L(r) - r$ keeps rising to large distances | draw from a map of the rate, as here |
| | the map comes from the same events | the clumps are in the map, and the test finds less than there is | use other years, or features of the land, [21.2](#xev-covariates) |
| [A2](#xev-randomness-a2), the places are right | coordinates are rounded, or stand for a village | a jump in $g$ near zero | keep one event a spot, and don't read below the size of the rounding |
| the outline is right | a part of the land was never watched | too much clumping | take that part out of $W$ |

You may also meet the *inhomogeneous* $K$ [@baddeley2000]. It puts the map into the estimate, with a weight $1/(\lambda_i \lambda_j)$ for each pair. It's elegant, but a fire in a place where the map says "almost never" gets a huge weight. We tried it, and its answer changed with the width of the bumps. Drawing patterns from the map asks the same question and stays calm.

(xev-randomness-which)=
## Which one to use

| You want | Use |
|---|---|
| a yes or no: are these thrown evenly? | $L(r) - r$ with drawn patterns |
| the distance at which something happens | $g$ |
| to know if events attract each other | $g$ against a map of the rate, never against an even one |
| to know *why* some places have more | a model of the rate, [21.2](#xev-covariates) |

If you remember one thing: **$K$ compares with an even map. If the land isn't even, it finds clumps that no event has made.**

(xev-randomness-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}_i$ | the place of event $i$ | $\mathbb{R}^2$ | km |
| $n$ | how many events there are | $\mathbb{N}$ | — |
| $W$, $\lvert W \rvert$ | the land that's watched, and its area (87,979 km²) | $\subset \mathbb{R}^2$ | km² |
| $r$ | a distance | $\mathbb{R}_{\geq 0}$ | km |
| $\bar\lambda$ | the mean rate, $n / \lvert W \rvert$ | $\mathbb{R}_{>0}$ | 1/km² |
| $K(r)$ | Ripley's K: neighbours within $r$, over the mean rate | $\mathbb{R}_{\geq 0}$ | km² |
| $L(r)$ | the radius of a disc with that area | $\mathbb{R}_{\geq 0}$ | km |
| $g(r)$ | the pair correlation: pairs at $r$, against randomness | $\mathbb{R}_{\geq 0}$ | — |
| $\gamma(\mathbf{h})$ | the overlap of the land with its copy, shifted by $\mathbf{h}$ | $\mathbb{R}_{\geq 0}$ | km² |
| $\hat L$ | $L$ estimated from the pattern | $\mathbb{R}_{\geq 0}$ | km |
| $\lambda_i$ | the rate of the map at event $i$ | $\mathbb{R}_{>0}$ | 1/km² |
| $\bar L, s$ | mean and standard deviation of $L$ over the drawn patterns | $\mathbb{R}$ | km |
| $T$ | the largest distance of a curve from $\bar L$, in standard deviations | $\mathbb{R}_{\geq 0}$ | — |

:::

$K$ is from Ripley [@ripley1977]. The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-portugal-fires/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-portugal-fires). The fires are the record of the Portuguese forest service (ICNF), from the public-domain copy of [Central de Dados](https://github.com/centraldedados/incendios).
