---
title: "13.6 · Many stations: random features and sparse GPs"
subtitle: "Extremes and events · Spatial GPs on the parameters"
short_title: "13.6 Many stations"
description: "Can a rain gauge with five years of data teach a map of extremes? We boil each of 706 records down to a small Gaussian with its errors, and make the fields from a few shapes: random Fourier features, or inducing points. The short records improve the map, and too few random features make it very sure and wrong."
label: "xev-many-places"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "Gaussian process", "random Fourier features", "inducing points", "sparse GP", "FITC", "max-and-smooth", "latent Gaussian model", "scaling", "extreme rainfall", "Spain", "AEMET", "pyrox-nn", "pyrox-gp", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  AEMET: the Spanish weather service
  FITC: fully independent training conditional
  EP: expectation propagation
---

+++ {"part": "abstract"}

Until now 110 stations with long records drew our maps. Now all 706 gauges of AEMET help, even those with only 5 years. Two tricks make it possible. Each record becomes a small Gaussian that says what it knows and how unsure it is, and each field is made of a few shapes and not of one number per place. Waves (random Fourier features) and bumps (inducing points) cost the same: with 200 of them, 16,000 stations take about 0.7 s per look, where the full kernel needs 10 s for 4,000. But with too few of them the waves are sure of a wrong map, and the bumps are unsure of a rough one.

+++

(xev-many-places-problem)=
## The problem

In [13.1](#xev-gp-location) and [13.2](#xev-three-fields) only 110 stations could teach. The other 596 gauges were the exam, because their records are short, or because they stand close to a longer one. Now the exam is over, and we want all of them to teach. That makes two problems:

- **The records are too short.** Most of the 596 have between 5 and 20 years. Nobody would fit a GEV to that.
- **There are too many of them.** Three fields at 706 places are 2,118 hidden numbers that all depend on each other. A Gaussian process needs the root of that matrix, and its cost grows with the third power: ten times the stations, a thousand times the work. With 10,000 stations it's over.

You know the second one from altimetry. Nobody maps the sea level of the globe with one matrix over all along-track points. You take a few thousand waves or patches, and fit their amplitudes.

**How do we use every short record, and still get an answer today?**

### Running example: All the rain gauges of AEMET

The wettest day of each whole year at 706 places in mainland Spain and the Balearic Islands: 12,551 years between 1950 and 2025, from 5 to 76 at a gauge.

(xev-many-places-idea)=
## The idea

**ELI5: the school newspaper.** You want to know how the whole school feels about the new cafeteria. The slow way is to put all 706 kids in one room and let everybody talk to everybody. The quick way has two steps. First each class writes one line on a card: "we like it, 7 out of 10, quite sure" or "6 out of 10, we've only been there twice". Then somebody who knows how the classes are related reads the cards, and never talks to a kid again. The card of a class that isn't sure counts less, but it counts.

And if there are too many cards even for that, pick fifty classes spread over the building as reporters, and describe all the others by how close they are to a reporter.

:::{prf:algorithm} A map from very many short records
:label: xev-many-places-alg

**Input:** yearly maxima at many places.

1. Boil each record down to a bell curve over its three numbers: a card ([Step 1](#xev-many-places-step-1)).
2. Make each field from a few shapes, not from all places ([Step 2](#xev-many-places-step-2)).
3. Check with more shapes that nothing changes ([Step 3](#xev-many-places-step-3)).

**Output:** the maps of [13.2](#xev-three-fields), at a price that grows in step with the number of stations, as long as the number of shapes stays.
:::

(xev-many-places-model)=
## The model, piece by piece

(xev-many-places-step-1)=
### Step 1: Boil each record down

:::{prf:assumption} Each record is a bell curve
:label: xev-many-places-a1
:enumerator: A1

$$
\begin{aligned}
\log p(\mathbf{y}_j \mid \mathbf{v}_j) \approx{} & -\tfrac{1}{2} \mathbf{v}_j^\top \mathbf{W}_j \mathbf{v}_j \\
& + \mathbf{h}_j^\top \mathbf{v}_j + c_j
\end{aligned}
$$

with $\mathbf{v}_j = (\log \mu,\ \log \tfrac{\sigma}{\mu},\ \xi)$ at station $j$, and $c_j$ a constant.
:::

This is the shortcut that 13.1 to 13.4 kept using. $\mathbf{y}_j$ are the years of one station. Whatever they say about its three numbers, we write on a card: a 3 × 3 matrix $\mathbf{W}_j$ (how sure) and a vector $\mathbf{h}_j$ (where). After that the years aren't needed any more. In statistics it's called *max-and-smooth* [@hrafnkelsson2021]: first the most likely values of each station with their errors, then the smooth fields. (Our report takes the mean and the spread of each record's draws instead of the most likely values. The listing below takes the most likely ones.)

Isn't that rough for a record of 5 years? Look for yourself:

::::{figure}
:label: fig-xev-many-places-bell

:::{anywidget} figures/many_places.mjs
:css: figures/start.css

{
  "figure": "bell",
  "alt": "For five records of 5 to 76 years: what each says about its location, spread or shape as bars, and the bell curve that stands for it. The bars lean a little at some lengths. For 5 to 20 years they are about two to six times as wide as for 76"
}
:::

Change the length of the record and the number.
::::

The bars are what the record says together with a weak prior that keeps $\xi$ near zero, give or take 0.2. They lean a bit here and there, the bell doesn't. For the shape, 5 years say next to nothing: what you see there is nearly the prior. A card is made from the bell with that prior taken out again. **The short records aren't wrong, they're unsure, and the card says how unsure.** That's what makes them safe to use. A list with the best fits alone would be a disaster.

(xev-many-places-step-2)=
### Step 2: Make the field from a few shapes

Uses [Step 1](#xev-many-places-step-1).

:::{prf:assumption} A field is a sum of a few shapes
:label: xev-many-places-a2
:enumerator: A2

$$
f(s) \approx \sum_{m=1}^{M} \phi_m(s)\, w_m, \; w_m \sim \mathcal{N}(0, 1)
$$

$$
k(s, s') \approx \sum_{m=1}^{M} \phi_m(s)\, \phi_m(s')
$$
:::

Now a field is $M$ numbers, wherever and however many the stations are. With $q = 3$ fields the big matrix has $qM$ rows and not $3 \times 706$:

$$
\mathbf{P} = \mathbf{I} + \sum_{j} \mathbf{H}_j^\top \mathbf{S}_j\, \mathbf{H}_j
$$ (xev-many-places-eq-precision)

$\mathbf{H}_j$ holds the shapes at station $j$ (and in the code one mean for each number, left out here), and $\mathbf{S}_j$ is its card, made a bit softer by the part that the place shares with nobody: $\mathbf{S}_j = (\mathbf{W}_j^{-1} + \mathbf{D}_j)^{-1}$. The vector $\mathbf{h}_j$ gets softer in the same way. Each new station adds one more term to a sum. That's all.

There are two popular choices for the shapes.

**Waves.** Random Fourier features [@rahimi2007] are cosines and sines with random directions and wavelengths:

$$
\phi(s) = \frac{a}{\sqrt{M/2}} \cos\!\left(\boldsymbol{\omega}^\top s / \ell\right)
$$

and the same with a sine, with $a$ the size of the field and $\ell$ its lengthscale. For our Matérn-3/2 kernel $\boldsymbol{\omega}$ comes from a Student t with 3 degrees of freedom. In pyrox-nn they are layers: `MaternFourierFeatures`, and `RBFFourierFeatures` for the squared exponential. [Random features](#gp-features) tells their story.

**Bumps.** Inducing points [@snelson2006] are $M$ chosen places $Z$. We take gauges, each as far as it can be from the ones before. The shapes are the kernel round them:

$$
\boldsymbol{\phi}(s) = \mathbf{L}_{ZZ}^{-1}\, k(Z, s)
$$

with $\mathbf{L}_{ZZ} \mathbf{L}_{ZZ}^\top = k(Z, Z)$.

What the bumps can't say about a place, $k(s,s) - \boldsymbol{\phi}(s)^\top \boldsymbol{\phi}(s)$, goes into $\mathbf{D}_j$, the place's own part. That little trick has a name, [FITC](#gp-fitc-vfe), and it will save us in a moment.

::::{figure}
:label: fig-xev-many-places-kernel

:::{anywidget} figures/many_places.mjs
:css: figures/start.css

{
  "figure": "kernel",
  "alt": "The correlation of the field with one place along a line of 2,000 km. The true kernel is a smooth hill that is gone after about 700 km. A few waves follow it near the top, but far away they go up and down by 0.5 and more. With 200 waves the wiggles are about 0.1. A few bumps give a hill that is too low, and with 20 bumps it is right"
}
:::

Add shapes. For the waves, also press *Other waves*.
::::

The two fail in different ways. Waves are never done: far away, where the correlation should be zero, they leave a wiggle that shrinks only like $1/\sqrt{M}$. So the rain in Galicia gets an opinion about Murcia. Bumps are nearly right once there's one every half lengthscale, and before that they miss the detail between them.

(xev-many-places-step-3)=
### Step 3: How many are enough?

Uses [Step 2](#xev-many-places-step-2).

With 706 stations we can still do it exactly, so we know the truth. Our yardstick is the *evidence*: how well one setting of the *dials* (the sizes, the lengthscales and the own parts) explains all records, in nats. Here is how far off the shapes are:

::::{figure}
:label: fig-xev-many-places-ladder

:::{anywidget} figures/many_places.mjs
:css: figures/start.css

{
  "figure": "ladder",
  "alt": "How far the evidence is off for 10 to 800 shapes, on axes that jump by factors. Waves start above 1,000 nats and still miss 87 with 800 shapes. Bumps start at 311 and miss 8 with 400. Buttons show the error of the map, and the spread that it claims over the exact one: below 1 for the waves, above 1 for the bumps"
}
:::

Five draws at each number: new waves, or bumps that start from another place. Both axes jump by factors.
::::

The bumps win, and not by a little. With 400 of them the evidence is off by 8 nats, and the map by 0.2 of its own standard deviation. 400 waves still miss 141 nats.

That's a lot of bumps for a country of 1,000 km. Why? Because with 706 gauges the location has a much shorter lengthscale than in [13.1](#xev-gp-location): 53 km (43 to 66) and not 202. **The denser network sees details that the 110 stations couldn't**, probably valleys and slopes, and to draw a detail you need a bump near it. The other two numbers have long lengthscales, and for them 100 bumps are plenty. (Our own fit uses 400 for this reason, and takes about a quarter of an hour. One every half lengthscale would be about 800, more than we have gauges.)

Careful, though: a part of that shortness can be weather. Two close gauges with the same ten years have seen the same storms, and the model takes that for a detail of the climate.

Now press *Its ranges*. That's the spread that the map claims, over the spread that it should claim. The two kinds of shape are on different sides of 1. **Too few waves: too sure. Too few bumps: too unsure.** With 100 waves the spread is 0.4 times what it should be, with 100 bumps 1.5 times.

And this is what the map looks like:

::::{figure}
:label: fig-xev-many-places-shapes

:::{anywidget} figures/many_places.mjs
:css: figures/start.css

{
  "figure": "shapes",
  "alt": "The map of the location from all 706 gauges, 21 to 89 mm: blue in the Duero valley and La Mancha, red in Galicia, on the Cantabrian coast, in the Sierra de Gredos and at the Mediterranean. With 20 waves it's ripples all over the country, with 20 bumps a flat map with a spot at each bump, and with 200 bumps nearly the full map"
}
:::

Compare 20 waves and 20 bumps: first the map, then how unsure it is.
::::

The two maps from 20 shapes are both bad. But look at how unsure they are. In a typical cell of the exact map the location is known to 11.5 %. The bumps say 28.9 %: "I've got a spot here and there, in between I don't know". The waves say 2.4 %. They've drawn ripples all over the country, and they'd bet the house on them.

:::{dropdown} Code: 5,000 gauges in half a minute

```python
import time
from functools import partial

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from jax.scipy.linalg import cho_solve, solve_triangular
from jax.scipy.optimize import minimize
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)

# 5,000 made-up gauges on a map of 1,000 by 800 km, with 25 years each, and 1,000 places without a gauge
GAUGES, NEW, YEARS, SHAPES = 5000, 1000, 25, 200
places = jnp.asarray(rng.uniform(0, [1000, 800], (GAUGES + NEW, 2)))


def frequencies(many, seed):
    """Directions and wavelengths for a Matérn-3/2 kernel with a lengthscale of one: a Student t with three degrees of freedom."""
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.normal(size=(many, 2)) / np.sqrt(rng.chisquare(3, (many, 1)) / 3))


def waves(omega, length):
    """Random Fourier features: cosines and sines whose products are nearly the kernel."""
    at = places @ omega.T / length
    return jnp.concatenate([jnp.cos(at), jnp.sin(at)], 1) / np.sqrt(len(omega))


def bumps(Z, length):
    """Inducing points: the kernel round the places Z."""
    kernel = lambda A, B: kl.Matern(nu=1.5, lengthscale=length, variance=1.0)(A, B)
    root = jnp.linalg.cholesky(kernel(Z, Z) + 1e-8 * jnp.eye(len(Z)))
    return solve_triangular(root, kernel(Z, places), lower=True).T


# the truth, made of many other waves: log μ goes up and down by 0.3 and forgets itself over 200 km
truth = 3.8 + 0.3 * waves(frequencies(2000, 1), 200.0) @ rng.normal(size=4000)
loc = jnp.exp(truth[:GAUGES])[:, None]
rain = gev_icdf(jnp.asarray(rng.uniform(size=(GAUGES, YEARS))), loc, 0.35 * loc, 0.1)  # mm

# Step 1: boil each record down to a bell curve in v = (log μ, log(σ/μ), ξ)
CENTRE, SPREAD = jnp.array([3.8, -1.0, 0.0]), jnp.array([1.0, 0.5, 0.2])


def surprise(v, y):
    """Minus the log posterior of one gauge by itself."""
    loc = jnp.exp(v[0])
    return 0.5 * jnp.sum(((v - CENTRE) / SPREAD) ** 2) - gev_log_prob(y, loc, loc * jnp.exp(v[1]), v[2]).sum()


@jax.jit
@jax.vmap
def vote(y):
    top = minimize(surprise, jnp.array([jnp.log(y.mean()) - 0.15, -1.0, 0.05]), (y,), method="BFGS").x
    Q = jax.hessian(surprise)(top, y)
    W = Q - jnp.diag(1 / SPREAD**2)  # the prior taken out again
    return W, Q @ top - CENTRE / SPREAD**2


# Step 2: smooth the votes. The numbers are H w: shapes for log μ, and one number for all gauges for the other two
@partial(jax.jit, static_argnames="kind")
def smooth(dials, kind, about, W, h):
    size, length = jnp.exp(dials)
    Phi = size * kind(about, length)  # at the gauges, and then at the new places
    missed = jnp.maximum(size**2 - (Phi**2).sum(1), 0.0) if kind is bumps else jnp.zeros(len(Phi))  # what the shapes can't say (FITC)
    Phi, there, missed, on_top = Phi[:GAUGES], Phi[GAUGES:], missed[:GAUGES], missed[GAUGES:]
    one, zero = jnp.ones((GAUGES, 1)), jnp.zeros((GAUGES, 1))
    H = jnp.stack([jnp.concatenate(r, 1) for r in ((one, zero, zero, Phi), (zero, one, zero, 0 * Phi), (zero, zero, one, 0 * Phi))], 1)
    wide = jnp.eye(3) + W * jnp.stack([missed, 0 * missed, 0 * missed], 1)[:, None]  # it makes each vote softer
    S, g = jnp.linalg.solve(wide, W), jnp.linalg.solve(wide, h[..., None])[..., 0]
    prior = jnp.concatenate([1 / SPREAD**2, jnp.ones(Phi.shape[1])])
    first = jnp.concatenate([CENTRE, jnp.zeros(Phi.shape[1])])
    L = jnp.linalg.cholesky(jnp.einsum("jap,jab,jbr->pr", H, S, H) + jnp.diag(prior))
    b = jnp.einsum("jap,ja->p", H, g) + prior * first
    w = cho_solve((L, True), b)
    evidence = 0.5 * b @ w - jnp.log(jnp.diag(L)).sum() + 0.5 * (h[:, 0] * missed * g[:, 0]).sum() - 0.5 * jnp.linalg.slogdet(wide)[1].sum()
    new = jnp.concatenate([jnp.ones((NEW, 1)), jnp.zeros((NEW, 2)), there], 1)
    half = solve_triangular(L, new.T, lower=True)
    return evidence, w, new @ w, jnp.sqrt((half**2).sum(0) + on_top)


began = time.perf_counter()
W, h = jax.block_until_ready(vote(rain))
print(f"{GAUGES} votes: {time.perf_counter() - began:.0f} s")
grid = [(s, r) for s in (0.2, 0.25, 0.3, 0.35, 0.4) for r in (25, 50, 100, 150, 200, 250, 300)]
chosen = places[jax.random.choice(jax.random.PRNGKey(3), GAUGES, (SHAPES,), replace=False)]
for name, kind, about in (("waves", waves, frequencies(SHAPES // 2, 2)), ("bumps", bumps, chosen)):
    began = time.perf_counter()
    ask = lambda d: smooth(jnp.log(jnp.array(d, float)), kind, about, W, h)
    best = max(grid, key=lambda d: ask(d)[0])
    _, w, middle, sure = jax.block_until_ready(ask(best))
    inside = jnp.mean(jnp.abs(middle - truth[GAUGES:]) < 1.645 * sure)
    print(f"{SHAPES} {name}, {len(grid)} pairs of dials: {time.perf_counter() - began:.0f} s")
    print(f"  size {best[0]}, lengthscale {best[1]} km, σ/μ {jnp.exp(w[1]):.2f}, ξ {w[2]:.2f}")
    print(f"  a typical error of {jnp.sqrt(jnp.mean((middle - truth[GAUGES:]) ** 2)):.1%}, and the 90 % range holds the truth at {inside:.0%} of the new places")
```

There's no such network, so we make one up and know the truth. The votes (that's what the listing calls the cards) take some 10 s, most of it for compiling, and then a look at one pair of dials takes a tenth of a second. We ask at 1,000 places without a gauge. The typical error is 5 % with the waves and 4 % with the bumps, so not far apart. But the waves claim far more than they know: their 90 % ranges hold the truth at only 35 % of the places, and they choose a lengthscale of 50 km when the truth is 200. The bumps, which book what they miss as the place's own part, reach 93 %.
:::

**That's the thing to be afraid of, and it isn't the error of the map.** With 200 numbers and 5,000 gauges with 25 years each, the 200 numbers are known very well. So the map says "I'm sure", about a field that it can't even draw. The more data you have, the worse it gets. Either take more waves as the network grows, or take bumps, which can say what they miss. (Waves can't. Their variance at each place is already right, so nothing seems to be missing.)

(xev-many-places-cost)=
## What it costs

One look at the dials means one evidence, and a fit needs a few thousand of them. We time it on made-up networks:

::::{figure}
:label: fig-xev-many-places-clock

:::{anywidget} figures/many_places.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Seconds for one look at the dials against the number of stations, on axes that jump by factors. The kernel climbs steeply, from about 0.015 seconds for 250 stations to about ten seconds for 4,000. 200 waves and 200 bumps climb slowly and lie on each other"
}
:::

Point at a number of stations.
::::

With 250 stations the kernel is as fast as the shapes, and you'd be silly to approximate. At 1,000 it takes 291 ms, at 2,000 1.7 s and at 4,000 10 s for a single look. We didn't try more. With 200 bumps 16,000 stations take 659 ms, less than what the kernel takes for 2,000. With 400 shapes, as in our fit, count up to four times as much. (Four cores, no graphics card. The numbers move a bit from run to run, the slopes don't.)

| | Cost of one look | Memory |
|---|---|---|
| the kernel | $(qn)^3$ | $(qn)^2$ |
| waves or bumps | $n\,(qM)^2 + (qM)^3$ | $n\,q^2 M + (qM)^2$ |

with $n$ stations, $q = 3$ numbers and $M$ shapes for each.

(xev-many-places-test)=
## Does it hold?

### What the short records are worth

Now the question of the first line. Is it worth it to let the short records teach? We hide a tenth of all 706 at a time. Then we tell the years of the hidden gauges that chapter 12 left out, once from the long records that remain, and once from everybody who remains:

| Who teaches | Nats per year at the 596 other gauges | Years above the 1-in-10 height | Years above the 1-in-100 height |
|---|---|---|---|
| the long records that remain | −4.42 | 11.4 % | 1.4 % |
| all gauges that remain | **−4.34** | **9.2 %** | **0.9 %** |

It's worth it: 8 nats in 100 years. That's as much as the height, the sea, the valley and the forest together brought in [13.4](#xev-level-maps) (7 nats). In a typical cell the location was known to 22.3 % from the long records, and with the short ones to 11.5 %. (The dials are the same in both rows, learned from all gauges. So the first row had some help, too: with dials from the 110 alone it's 2 nats worse.)

But a part of these 8 nats can be weather. The neighbours have seen the same storms in the same years, and some of them stand next door. A stricter test would hide the years as well.

(xev-many-places-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-many-places-a1), a bell curve | one or two years at a gauge, or a shape far below zero | bars that lean or stop short of the bell | sample the exact law, or [EP](#gp-ep) |
| [A1](#xev-many-places-a1), records say nothing about each other | one storm hits many gauges | ranges that are too narrow, more so with a denser network | a push of the year that is a map, as in [13.5](#xev-space-time) |
| [A2](#xev-many-places-a2), enough shapes | the network gets denser than the shapes | waves: very sure and wrong. Bumps: a rough map, and unsure | more shapes, or bumps with FITC |
| [A2](#xev-many-places-a2), waves | a kernel that isn't the same everywhere | no fixed law to draw the waves from | bumps |
| one map for a continent | a lengthscale of 200 km and 5,000 km of land | thousands of bumps | [neighbours](#gp-local), or a [sparse precision](#gp-spde) |

The second row is the next honest step. In [13.1](#xev-gp-location-test) shared storms did little harm, with 110 stations at least 12 km apart and about 50 years each. With 706 gauges, some of them next door to each other and most with fewer than 20 years, I'd check again.

(xev-many-places-which)=
## Which one to use

| You have | Take |
|---|---|
| up to about 500 stations | the kernel. Don't make your life complicated |
| up to 10,000, and a lengthscale that isn't tiny | bumps with FITC, one for every half lengthscale |
| a neural network, or fields that move in many dimensions | waves, and many of them |
| very many places and short lengthscales | neighbours or a sparse precision |
| short records | use them, with their errors |

If you remember one thing: **a record of five years is worth nothing alone and something on a map, as long as you write down how unsure it is.**

One thing is still open from [13.3](#xev-space-covariates) and [13.4](#xev-level-maps): rain falls on the side of a mountain that faces the wind, and none of our maps knows which side that is. With all 706 gauges we can ask. That's [13.7](#xev-hillsides).

(xev-many-places-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $s_j$ | a place, and that of station $j$ of $n$ | $\mathbb{R}^3$ | km |
| $\mathbf{y}_j$ | wettest day of each year at station $j$ | $\mathbb{R}^{N_j}$ | mm |
| $n$, $q$ | how many stations, and how many numbers at each ($q = 3$) | $\mathbb{N}$ | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $\mathbf{v}_j$ | $\log \mu$, $\log (\sigma/\mu)$ and $\xi$ of station $j$ | $\mathbb{R}^q$ | — |
| $\mathbf{W}_j$, $\mathbf{h}_j$ | its card: how sure, and where | $\mathbb{R}^{q \times q}$, $\mathbb{R}^q$ | — |
| $\phi_m$, $w_m$ | shape $m$ of $M$, and its amplitude | $\mathbb{R}$ | — |
| $\boldsymbol{\phi}(s)$ | all $M$ shapes at $s$ | $\mathbb{R}^M$ | — |
| $\mathbf{L}_{ZZ}$ | root of the kernel between the bumps | $\mathbb{R}^{M \times M}$ | — |
| $k$, $a$, $\ell$ | kernel of a field, its size and its lengthscale | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$ | —, —, km |
| $\boldsymbol{\omega}$ | direction and frequency of a wave | $\mathbb{R}^3$ | — |
| $Z$ | places of the bumps | $\mathbb{R}^{M \times 3}$ | km |
| $\mathbf{D}_j$ | variances of the own parts, and of what the bumps miss | $\mathbb{R}^{q \times q}$ | — |
| $\mathbf{H}_j$ | all shapes of all numbers at station $j$ | $\mathbb{R}^{q \times qM}$ | — |
| $\mathbf{S}_j$, $\mathbf{P}$ | softened card, and precision of all amplitudes | $\mathbb{R}^{q \times q}$, $\mathbb{R}^{qM \times qM}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-spatial-fields/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-spatial-fields). Source of the records: AEMET.
