---
title: "10.3 · Guide families, and inducing variables that are averages"
subtitle: "Gaussian processes · too much data"
short_title: "10.3 Guide families"
description: "Five days of water vapour over the North Pacific, while an atmospheric river hits California. The sparse GP keeps a summary of the readings, and we choose what this summary looks like: one error bar per place or a full table, in which coordinates we fit it, how many numbers go to the mean and how many to the error bars, and whether it remembers places or averages."
label: "gp-guides"
date: "2026-12-26"
keywords: ["Gaussian processes", "sparse variational inference", "variational guide", "mean-field", "natural gradients", "decoupled inducing points", "inter-domain features", "atmospheric river", "AMSU-A", "pyrox"]
abbreviations:
  KL: Kullback–Leibler
---

+++ {"part": "abstract"}

A sparse GP doesn't keep the readings. It keeps a summary, a Gaussian $q(\vect{u})$ over a few numbers $\vect{u}$, and a bound tells us how good the summary is. On this page we look at the summary itself. How much may it say: one error bar per number, or a full table? In which coordinates do we fit it? Do the mean and the error bars need equally many numbers? And what are these numbers: the values at some places, or averages over boxes? We answer this with five days of water vapour from five satellites, 238,599 readings, while an atmospheric river hits California. On a patch where the exact GP still fits into memory, we can see what every choice costs.

+++

(gp-guides-problem)=
## The problem

In [chapter 9](#gp-ch9) we changed the prior until we could solve it. In this chapter we keep the prior and change the answer: the posterior is squeezed through $M$ {term}`inducing variables <Inducing variable>`. [10.1](#gp-fitc-vfe-step-3) derives the bound that this needs, and there the summary was as good as it can be for the chosen places. In practice we often can't have this. We fit with mini-batches, we want thousands of places, or the likelihood isn't Gaussian. Then somebody has to choose the form of $q(\vect{u})$, and NumPyro calls this choice the {term}`guide <Guide>`.

### Running example: A river in the sky

From the 17th to the 22nd of December 2010, a band of wet air reached from Hawaii to California and stayed there for days. More than 25 inches (63 cm) of rain fell in the San Bernardino Mountains, and the southern Sierra Nevada got more than three metres of snow [@noaa2011]. Such a band is called an {term}`atmospheric river <Atmospheric river>`, and this kind is also known as the Pineapple Express.

The rain gauges are on land, but the water comes over the sea. There we only have satellites. The microwave sounder {abbr}`AMSU-A (Advanced Microwave Sounding Unit A)` sees the {term}`total precipitable water <Total precipitable water>`: all the vapour above one square metre, in kg. This is the same as millimetres of rain, if all of it came down. Five satellites carried a working one that week, and NOAA keeps the readings as a climate record [@ferraro2016]. We take the ocean between 15 and 50° N and 175 and 115° W, from 17 to 21 December.

::::{figure}
:label: fig-gp-guides-data

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the North Pacific from Hawaii to California. A dark blue band of wet air reaches from the lower left to the coast of southern California. The air north of it is pale and dry. Orange cells inside the band mark where it rained too hard for a reading. A slider moves through five days in steps of twelve hours"
}
:::

The real readings. Move through the five days and watch the wet band turn towards the coast.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings, 17 to 21 December 2010 | $N$ | 238,599 | — |
| Passes of the five satellites over the box |  | 179 | — |
| Thrown away because of rain |  | 6,933 | — |
| Mean |  | 21.0 | kg/m² |
| Size of one pixel below the satellite |  | 48 | km |
| Table $\mat{A}$ in double precision | $8 N^2$ | 455 | GB |

We want to know two things: the map, and **how much water is above the sea off California**. The second one is a sum over thousands of places, and this is where the summaries on this page will differ the most.

**A warning about the rain.** The readings that are missing are not missing at random. They are missing where it rains hard, and there the air is full of water. So all our totals are a bit too low, and no error bar on this page knows about it.

:::{dropdown} Code: download the five days

One file is one orbit and has 0.3 MB. No login is needed. Careful: a file starts before the last one ends, so one reading in eight is in two files. If we keep the copies, a hidden pass is not really hidden.

```python
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import netCDF4
import numpy as np

FOLDER = "https://www.ncei.noaa.gov/data/hydrological-properties/access/2010/12/"
# NOAA-17 is there too, but its instrument was broken
SATELLITES = ("N15", "N16", "N18", "N19", "MOA")
START = (datetime(2010, 12, 17) - datetime(1998, 1, 1)).total_seconds()

fetch = lambda url: urllib.request.urlopen(url, timeout=60).read()
listing = fetch(FOLDER).decode()
names = sorted(set(re.findall(r'href="([^"]*AMSUA_TCDR_[^"]*\.nc)"', listing)))
# the day of the year in the name is the one in which the orbit starts
day = lambda name: int(name.split("_D10")[1][:3])
names = [n for n in names if n.split("_")[4] in SATELLITES and 350 <= day(n) < 357]
with ThreadPoolExecutor(6) as pool:
    contents = list(pool.map(lambda name: fetch(FOLDER + name), names))

rows, until = [], {}
# sorted names: one satellite after the other, and its files in time
for name, content in zip(names, contents):
    satellite = name.split("_")[4]
    with netCDF4.Dataset(name, memory=content) as file:
        file.set_auto_mask(False)
        place, said = file["Geolocation_Time_Fields"], file["Data_Fields"]
        lat, lon = place["latitude"][:], place["longitude"][:] % 360
        seconds = place["scan_time_since98"][:][:, None] - START
        hours = np.broadcast_to(seconds / 3600, lat.shape)
        # a whole scan can carry the flag "do not use"
        usable = ((said["flag_brightness_temperature"][:] & 128) == 0).all(1)
        keep = usable[:, None] & (said["surface_type"][:] == 0)
        keep &= (lat > 15) & (lat < 50) & (lon > 185) & (lon < 245)
        # half a scan (4 s) after the end of the last file, so every scan comes once
        keep &= (hours >= until.get(satellite, 0) + 4 / 3600) & (hours < 120)
        if keep.any():
            until[satellite] = hours[keep].max()
        # a negative value is a flag: it rained too hard
        keep &= said["TPW"][:] >= 0
        rows.append(np.stack([a[keep] for a in (lat, lon, hours, said["TPW"][:])], 1))
# (N, 4)
lat, lon, hours, vapour = np.concatenate(rows).astype(float).T
```
:::

(gp-guides-idea)=
## The idea

**ELI5: the handover.** At the end of a night on a research ship, one watch hands over to the next. The readings of the night fill a hundred pages, and nobody will read them. So the first watch writes a summary, and the captain has decided what it looks like. The simplest form has one line per station with a value and a "plus or minus". This is short and quick to write. But maybe one thermometer was used for all stations. Then all the lines are wrong **together**, and the form has no place to say this. Who computes the mean of all stations from this page will believe that the errors cancel, and they don't.

A better form has a second page that says which lines are wrong together. It is much longer. And maybe it is not worth it to have one line per station in the first place, and one line per **region** says more.

The form is the guide, the lines are the inducing variables, and the bound is the captain who compares each form with what happened during the night.

:::{prf:algorithm} Choose a summary, and know what it costs
:label: gp-guides-alg

**Input:** readings $\vect{y}$ at $\mat{X}$, a kernel $k$ and its settings.

1. Choose what the summary remembers: places, or averages over boxes ([Step 5](#gp-guides-step-5)). Their distance decides most of the gap.
2. Choose the family: a full table if you want sums and differences ([Step 2](#gp-guides-step-2)), a decoupled one if the map needs more inducing variables than you can afford in a table ([Step 4](#gp-guides-step-4)).
3. Choose the coordinates of the fit. If the likelihood is Gaussian, take natural steps ([Step 3](#gp-guides-step-3)).
4. On a patch, compare the bound with the exact score ([Step 1](#gp-guides-step-1)).
5. Hide whole passes and compare with a simple competitor ([below](#gp-guides-test)).

**Output:** a summary $q(\vect{u})$, a map with error bars, and the distance to the exact answer in nats.
:::

(gp-guides-model)=
## The model

Let $y_n$ be reading $n = 1, \dots, N$ in kg/m², after we take out the mean. It was taken at $\vect{x}_n \in \mathbb{R}^3$: km to the east and km to the north on a flat map that keeps areas, and hours since the 17th of December.

:::{prf:assumption} The field
:label: gp-guides-a1
:enumerator: A1

The vapour around its mean is a Gaussian process, $f \sim \mathcal{GP}(0, k)$, with

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{3} \, r \right) \exp \! \left( -\sqrt{3} \, r \right)
$$ (gp-guides-eq-kernel)

$$
r^2 = \frac{d^2}{\ell^2} + \frac{(t - t')^2}{\ell_t^2}
$$

where $d$ is the distance on the map in km and $t$ the time in hours.
:::

:::{aside}
**A1 breaks** at the edge of the river, where the vapour drops by half within a few hundred kilometres. The river also moves, and this kernel doesn't know the wind.
:::

:::{prf:assumption} Every reading has its own error
:label: gp-guides-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

independent of all others.
:::

:::{aside}
**A2 breaks** along a pass. The satellites don't agree perfectly with each other, and all readings of a pass share this. [Below](#gp-guides-test) we measure how much.
:::

The settings come from exact fits on 2,500 random readings, and we did this eight times:

| Setting | Symbol | Mean of eight fits | Unit |
|:--|:--|--:|:--|
| Size | $\sigma_f$ | 10.6 ± 0.2 | kg/m² |
| Reach on the map | $\ell$ | 722 ± 25 | km |
| Reach in time | $\ell_t$ | 30 ± 2 | hours |
| Noise, with the small detail | $\sigma_\varepsilon$ | 1.31 ± 0.09 | kg/m² |

:::{prf:assumption} The summary
:label: gp-guides-a3
:enumerator: A3

What the readings say about $f$ goes through $M$ inducing variables $\vect{u} \in \mathbb{R}^M$, and they get a Gaussian:

$$
q(f, \vect{u}) = p(f \mid \vect{u}) \, q(\vect{u})
$$

$$
q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})
$$ (gp-guides-eq-summary)
:::

:::{aside}
**A3 breaks** always, a bit. Between the inducing variables the summary falls back to the prior. The difference to chapter 9 is that here the bound tells us how much we lose.
:::

For now, $\vect{u} = f(\mat{Z})$ are the values at $M$ places. With their covariance $\mat{K}_{ZZ}$, the summary gives for a new place

$$
\mu_* = \vect{k}_{*Z} \mat{K}_{ZZ}^{-1} \vect{m}
$$

$$
v_* = k_{**} - \vect{k}_{*Z} \mat{K}_{ZZ}^{-1} \left( \mat{K}_{ZZ} - \mat{S} \right) \mat{K}_{ZZ}^{-1} \vect{k}_{Z*}
$$ (gp-guides-eq-predict)

**The patch.** To compare with the exact GP, we cut out 1,600 × 1,600 km of sea off California and 36 hours. It has 9,799 readings, and there the exact GP needs 0.8 GB. All comparisons in the steps are on this patch, with the settings of the table.

:::{dropdown} Code: a flat map, the patch and the prior

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
import pyrox_gp as pg

jax.config.update("jax_enable_x64", True)
EARTH = 6371.0
size, reach, memory, noise = 10.65, 722.0, 30.3, 1.31


def flat(lat, lon):
    """Degrees to km on a flat map around 32° N, 145° W that keeps every area."""
    a, b, a0 = np.radians(lat), np.radians(lon - 215.0), np.radians(32.0)
    up = np.sin(a0) * np.sin(a) + np.cos(a0) * np.cos(a) * np.cos(b)
    k = EARTH * np.sqrt(2 / (1 + up))
    north = np.cos(a0) * np.sin(a) - np.sin(a0) * np.cos(a) * np.cos(b)
    return np.stack([k * np.cos(a) * np.sin(b), k * north], 1)


# Shapes: N = 9,799 readings of the patch, D = 3 inputs
# km, km, hours
low, high = np.array([200.0, -900.0, 42.0]), np.array([1800.0, 700.0, 78.0])
where = np.concatenate([flat(lat, lon), hours[:, None]], 1)
inside = ((where >= low) & (where < high)).all(1)
# in units of the kernel, so that one reach is enough
unit = np.array([reach, reach, memory])
X = jnp.asarray(where[inside] / unit)
y = jnp.asarray(vapour[inside] - vapour.mean())


def grid(*count):
    """The centres of `count` boxes that fill the patch, and the widths of a box."""
    width = (high - low) / np.array(count)
    axes = [a + w * (np.arange(n) + 0.5) for a, w, n in zip(low, width, count)]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return jnp.asarray(centres / unit), jnp.asarray(width / unit)


kernel = pg.Matern(init_variance=size**2, init_lengthscale=1.0, nu=1.5)
likelihood = pg.GaussianLikelihood(noise**2)
# 8 × 8 places on the map, at 5 times
Z, width = grid(8, 8, 5)
jitter = 1e-6 * size**2
prior = pg.SparseGPPrior(kernel, Z=Z, jitter=jitter)
```
:::

(gp-guides-step-1)=
### Step 1: Every summary gets a grade

Uses [A3](#gp-guides-a3).

The bound $\mathcal{F}$ of any $q(\vect{u})$ is what the summary explains, minus how far it had to move away from the prior:

$$
\mathcal{F}(q) = \sum_{n=1}^{N} \mathbb{E}_{q} \left[ \log p(y_n \mid f(\vect{x}_n)) \right] - \mathrm{KL}\left( q(\vect{u}) \, \Vert \, p(\vect{u}) \right)
$$ (gp-guides-eq-bound)

It is never larger than the exact score. How far below is it? Let's take the inducing variables as given and look at $q$. The first term is quadratic in $\vect{u}$, and so is $\log p(\vect{u})$. So together they are the logarithm of a Gaussian in $\vect{u}$, up to a constant. We call this Gaussian $q^*$. It is the best summary there is, with the precision

$$
\gmat{\Lambda} = \mat{K}_{ZZ}^{-1} + \frac{1}{\sigma_\varepsilon^2} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX} \mat{K}_{XZ} \mat{K}_{ZZ}^{-1}
$$ (gp-guides-eq-best)

What is left of [Eq. %s](#gp-guides-eq-bound) is minus a KL divergence between $q$ and $q^*$, plus the constant. So the gap has two parts:

$$
\log p(\vect{y}) - \mathcal{F}(q) = \underbrace{\log p(\vect{y}) - \mathcal{F}(q^*)}_{\text{too few inducing variables}} + \underbrace{\mathrm{KL}(q \, \Vert \, q^*)}_{\text{the wrong family, or not converged}}
$$ (gp-guides-eq-gap)

This separates the two choices that this page is about. **The first part depends only on what the summary remembers. The second part depends only on how the summary is written down**, and it is a KL between two Gaussians with $M$ numbers, which we can compute without any reading.

For the 320 places of the code above, the exact score is −16,053 nats, and the best summary is 3,902 nats below it. This is a lot, but it is 0.4 nats per reading.

:::{dropdown} Code: the best summary in one step, and its grade

With a Gaussian likelihood and all readings, one natural step of size 1 lands exactly on $q^*$. [Step 3](#gp-guides-step-3) says why.

```python
# the prior as a summary that hasn't seen anything
# λ₁ = 0 and Λ₂ = −½ K_ZZ⁻¹
K_ZZ = prior.predictive_blocks(X[:1])[0].as_matrix()
P0 = jnp.linalg.inv(K_ZZ)
start = pg.NaturalGuide(jnp.zeros(len(Z)), -0.25 * (P0 + P0.T))
# today (pyrox-gp)
best = pg.ConjugateVI(damping=1.0).step(prior, start, likelihood, X, y)
F_best = pg.svgp_elbo(prior, best, likelihood, X, y)
```
:::

(gp-guides-step-2)=
### Step 2: One error bar per place is not enough for a sum

Uses [Eq. %s](#gp-guides-eq-gap).

A full table $\mat{S}$ has $M (M + 1) / 2$ numbers. With 5,000 places these are 12.5 million. The usual way out is {term}`mean-field <Mean-field>`: only a diagonal, $\mat{S} = \op{diag}(s_1, \dots, s_M)$, one error bar per place.

What is the best diagonal? The KL between $q$ and $q^*$ is

$$
\mathrm{KL}(q \Vert q^*) = \frac{1}{2} \left( \sum_m s_m \Lambda_{mm} - \sum_m \log s_m - \log \vert \gmat{\Lambda} \vert - M \right) + \frac{1}{2} (\vect{m} - \vect{m}^*)^\top \gmat{\Lambda} (\vect{m} - \vect{m}^*)
$$

The second half is zero if we take the same mean. **So the diagonal costs nothing for the map.** From the first half we get

$$
s_m = \frac{1}{\Lambda_{mm}}
$$ (gp-guides-eq-meanfield)

$$
\mathrm{KL}(q \Vert q^*) = \frac{1}{2} \left( \sum_m \log \Lambda_{mm} - \log \vert \gmat{\Lambda} \vert \right)
$$ (gp-guides-eq-fine)

Look at $1 / \Lambda_{mm}$. This is the variance of $u_m$ if we already **know all the others**, and it is smaller than the variance that we want. So the mean-field error bar of a place is too small or right, but never too large.

**Numbers check.** Take two places with the precision $\Lambda_{11} = \Lambda_{22} = 1$ and $\Lambda_{12} = -0.5$. The true variance of each is $1 / (1 - 0.25) = 1.33$ and mean-field says 1. The correlation is 0.5, so the variance of their mean is $1.33 \times (1 + 0.5) / 2 = 1$, and mean-field says $1 / 2$. The error bar of the mean is wrong by a factor of 1.4, and all of this costs only $-\frac{1}{2} \log 0.75 = 0.14$ nats ✓.

This is the thing to remember from this step. **The bound hardly notices.** Now the same with the vapour:

::::{figure}
:label: fig-gp-guides-together

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "together",
  "alt": "On the left the patch as eight by eight boxes. The box that was tapped is black, and its direct neighbours are light orange with correlations of about 0.1. All others are nearly white. On the right the error bar of the mean over a square, from 100 to 1,600 kilometres. The exact one falls from 0.33 to 0.03. The full table and one error bar per box follow it. One error bar per whitened value stays above 0.12"
}
:::

Computed on the patch with 320 boxes, at noon on 19 December. On the right, the error bar of the mean over a square in the middle of the patch.
::::

The correlations are small. Neighbours in the middle of the patch have about 0.1, and the largest one of all 320 boxes is 0.4. The readings are dense, so every box is known mostly from its own readings. And so with 320 inducing variables mean-field costs only a few nats, and the error bar of the total is about right. With more of them, the boxes become smaller and depend more on each other:

| Inducing variables (averages) | Gap, full table | Gap, one error bar each | Error bar of the mean over 1,600 km: full | one each |
|--:|--:|--:|--:|--:|
| 144 | 7,732 | 7,734 | 0.140 | 0.139 |
| 320 | 3,308 | 3,316 | 0.038 | 0.035 |
| 700 | 1,104 | 1,161 | 0.034 | 0.025 |
| 1,521 | 347 | 714 | **0.033** | **0.018** |

The exact GP says 0.033 kg/m². With 1,521 boxes mean-field is almost twice as certain as it should be about the total, although the map is the same and the error bar of a single place is only a fifth too small (0.40 instead of 0.49).

**Don't do it in whitened coordinates.** Many libraries fit $\vect{w}$ with $\vect{u} = \mat{L}_{ZZ} \vect{w}$ instead of $\vect{u}$, because the prior of $\vect{w}$ is $\mathcal{N}(\vect{0}, \mat{I})$. For a full table this is the same family, see [Step 3](#gp-guides-step-3). But a diagonal in $\vect{w}$ is another family than a diagonal in $\vect{u}$, and with many readings it is the worse one. One entry of $\vect{w}$ is a mixture of many places, and the readings tie these mixtures together. In our example it costs 3,073 instead of 714 nats, and the error bar of the total is now more than eight times too **large**. It even gets worse when we add inducing variables.

And if we let the bound choose the settings too, it bends them until this diagonal fits. We tried this with 2,000 readings of the patch and 700 places. The exact score chooses a size of 6.9 kg/m² and a reach of 430 km. The full table chooses a smoother field, 12.7 kg/m² and 980 km, because a smooth field loses less between the places. The whitened diagonal chooses 2.7 kg/m² and 300 km. A field with little size and a short reach needs no table, because then the readings say less about it.

::::{figure}
:label: fig-gp-guides-compare

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "compare",
  "alt": "Two charts against the number of inducing variables from 48 to 1,521. On the left the nats below the exact score fall for the full table from almost 25,000 to about 350. One error bar per box is close to it, and one per whitened value stops at about 3,000. On the right the error bar of the mean over 1,600 km. The full table arrives at the exact one, one error bar per box falls below it, and one per whitened value rises far above it"
}
:::

Every family against the exact GP on the patch.
::::

:::{dropdown} Code: the best diagonal

```python
# Λ = −2 Λ₂
precision = -2 * best.nat2
# s_m = 1 / Λ_mm
one_each = pg.MeanFieldGuide(best.mean, jnp.diag(precision) ** -0.5)
# the fine, from the two bounds
fine = F_best - pg.svgp_elbo(prior, one_each, likelihood, X, y)
# and from ½ (Σ log Λ_mm − log|Λ|), without any reading
logdet = jnp.linalg.slogdet(precision)[1]
also = 0.5 * (jnp.log(jnp.diag(precision)).sum() - logdet)
```
:::

(gp-guides-step-3)=
### Step 3: The same family, in three coordinates

Uses [Eq. %s](#gp-guides-eq-gap).

Now we take the full table. If we can see all readings at once, there is nothing to fit, because [Eq. %s](#gp-guides-eq-best) is the answer. With [mini-batches](#gp-svgp) we walk there in steps, and then it matters what we call a step. The same Gaussian can be written in three ways:

| Coordinates | The numbers that we change | In pyrox |
|:--|:--|:--|
| the values | $\vect{m}$, and $\mat{L}$ with $\mat{S} = \mat{L} \mat{L}^\top$ | `FullRankGuide` |
| the whitened values | $\vect{m}_w$, and $\mat{L}_w$ with $\mat{S}_w = \mat{L}_w \mat{L}_w^\top$ | `WhitenedGuide` |
| natural parameters | $\gvect{\lambda} = \mat{S}^{-1} \vect{m}$ and $\gmat{\Lambda} = \mat{S}^{-1}$ | `NaturalGuide` |

The best $q$ and its bound are the same for all three. The way is not. If two places are close to each other, then the prior finds it almost impossible that one of them moves alone. In the values, a step that does this makes the KL term explode. Whitening takes the prior out of this, and [10.4](#gp-whitened) shows how it makes the algebra simpler too. Then only the readings are left to tie the numbers together.

The third one is special. Look at [Eq. %s](#gp-guides-eq-best) again: the precision is the one of the prior, plus **a sum over the readings**. So a batch $\mathcal{I}$ of $B$ readings, scaled with $N / B$, gives an estimate of the final answer. A {term}`natural gradient <Natural gradient>` step does nothing but average these estimates [@hensman2013; @khan2017]. With $\vect{a}_n = \mat{K}_{ZZ}^{-1} \vect{k}_{Zn}$ and the step size $\rho$,

$$
\gmat{\Lambda} \leftarrow (1 - \rho) \, \gmat{\Lambda} + \rho \left( \mat{K}_{ZZ}^{-1} + \frac{N}{B} \sum_{n \in \mathcal{I}} \frac{\vect{a}_n \vect{a}_n^\top}{\sigma_\varepsilon^2} \right)
$$ (gp-guides-eq-natural)

$$
\gvect{\lambda} \leftarrow (1 - \rho) \, \gvect{\lambda} + \rho \, \frac{N}{B} \sum_{n \in \mathcal{I}} \frac{\vect{a}_n y_n}{\sigma_\varepsilon^2}
$$

If you know the information filter, this is its update, with a memory that fades. With $\rho = 1$ and all readings, we are there after one step.

::::{figure}
:label: fig-gp-guides-race

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "Two charts of the distance to the best summary, against the steps and against the seconds, on logarithmic scales. Natural steps fall to about 11,000 nats with the first step and reach the bottom long before the other two. Adam on the whitened values and Adam on the values start above 500,000 nats and come down slowly, and end at a few hundred"
}
:::

The way to the same summary: 320 averages, batches of 512 readings, all from the prior. Each line has the best of three step sizes.
::::

| Until we are | the values | the whitened values | natural parameters |
|:--|--:|--:|--:|
| 1,000 nats below the best | 850 steps | 675 steps | **16 steps** |
| at the end, after 1,000 steps | 331 nats | 884 nats | **16 nats** |
| One step | 92 ms | 48 ms | 54 ms |

Natural steps win by a lot. The first one alone gets as far as 100 steps with the whitened values. They don't go to zero, because every step replaces 1 % of the summary by the opinion of one batch. For the last few nats, let $\rho$ become smaller with time.

**Whitening helps less than we expected.** It is the usual advice, and for most of the way it is right: after 500 steps the whitened values are 1,511 nats away, and the values 11,701. But then they get stuck, and at the end the values are closer. The reason is the prior. Whitening is made for the case that the prior is what ties the inducing variables together. Here the readings are dense and decide almost everything. We saw in [Step 2](#gp-guides-step-2) that the errors of the boxes are almost independent in the values, and strongly tied together in the whitened values. This is the same thing that made the whitened diagonal so bad.

The step size matters as much as the coordinates. With larger steps the values need only 150 to 275 steps to come below 1,000 nats, but later they jump back, once to a million. The whitened values diverge if we make their steps three times larger. So if your readings are dense compared with the inducing variables, try both, and more than one step size.

If the likelihood is not Gaussian, the sum has no closed form, but the same step works with one Gaussian approximation per reading. This is [11.2](#gp-sites).

:::{dropdown} Code: three guides, three ways to walk

```python
B, N = 512, len(y)
rng = np.random.default_rng(0)
batches = [rng.choice(N, B, replace=False) for _ in range(200)]


# the values and the whitened values: gradients
def climb(guide, rate):
    adam = optax.adam(rate)
    state = adam.init(eqx.filter(guide, eqx.is_array))

    @eqx.filter_jit
    def step(guide, state, x, y):
        loss = lambda g: -pg.svgp_elbo(prior, g, likelihood, x, y, num_data=N)
        move, state = adam.update(eqx.filter_grad(loss)(guide), state)
        return eqx.apply_updates(guide, move), state

    for i in batches:
        guide, state = step(guide, state, X[i], y[i])
    return guide


values = climb(pg.FullRankGuide(jnp.zeros(len(Z)), jnp.linalg.cholesky(K_ZZ)), 0.1)
white = climb(pg.WhitenedGuide.init(len(Z)), 0.03)

# natural parameters: an average of estimates
rule = pg.ConjugateVI(damping=0.01)
step = eqx.filter_jit(lambda g, x, y: rule.step(prior, g, likelihood, x, y, num_data=N))
natural = start
for i in batches:
    natural = step(natural, X[i], y[i])

for guide in (values, white, natural):
    print(F_best - pg.svgp_elbo(prior, guide, likelihood, X, y))
```
:::

(gp-guides-step-4)=
### Step 4: Many for the mean, few for the error bars

Uses [A3](#gp-guides-a3).

A full table with $M$ inducing variables needs $M^3$ operations per step, and this ends at a few thousand. But not everything needs all of them. The error bar is usually a smooth thing. It is large between the passes and small below them. The **mean** has all the detail: the edge of the river, the eddies in it. So let's give them different numbers of inducing variables [@cheng2017].

There is a wrong way to do this, where the mean and the covariance no longer belong to one Gaussian over $\vect{u}$. The clean way [@salimbeni2018decoupled] splits $\vect{u}$ into a few, $\vect{u}_c$, and many more, $\vect{u}_e$. The few get any guide from above. For the others, we keep what the prior says once $\vect{u}_c$ is known, and only move the mean, with one weight each, $\vect{a} \in \mathbb{R}^{M_e}$:

$$
\mu_* = \underbrace{\vect{k}_{*c} \mat{K}_{cc}^{-1} \vect{m}_c}_{\text{from the few}} + \underbrace{\left( \vect{k}_{*e} - \vect{k}_{*c} \mat{K}_{cc}^{-1} \mat{K}_{ce} \right) \vect{a}}_{\text{detail that the few can't see}}
$$ (gp-guides-eq-decoupled)

The variance $v_*$ is the one of the few alone. And the bound pays for the detail with one more term:

$$
\mathrm{KL}(q \Vert p) = \mathrm{KL}(q(\vect{u}_c) \Vert p(\vect{u}_c)) + \frac{1}{2} \vect{a}^\top \mat{C} \vect{a}
$$

$$
\mat{C} = \mat{K}_{ee} - \mat{K}_{ec} \mat{K}_{cc}^{-1} \mat{K}_{ce}
$$ (gp-guides-eq-decoupled-kl)

We only factor $\mat{K}_{cc}$, the small one. The many appear in products alone.

**Units check.** $\vect{a}$ multiplies a covariance in (kg/m²)² and has to give kg/m², so its unit is (kg/m²)⁻¹. Then $\vect{a}^\top \mat{C} \vect{a}$ has no unit, like a KL ✓.

::::{figure}
:label: fig-gp-guides-split

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "On the left, the distance to the exact map falls with the number of averages behind it, equally fast for the full table and for the decoupled summary. The error bar of the decoupled summary stays where it is. On the right, the time of one step grows steeply for the full table and slowly for the decoupled summary"
}
:::

Computed on the patch, and timed on four cores.
::::

With 144 averages for the error bars and 1,521 more for the mean, the map is as good as with a full table of 1,521: they are 0.12 and 0.14 kg/m² away from the exact one. And one step on 512 readings is much cheaper. With 1,521 averages in total and 144 of them for the error bars, it takes 12 ms instead of 132 ms.

But the error bars now come from the 144 alone. They say 1.10 kg/m² where the exact GP says 0.47, and this is most of the 3,138 nats that are missing. The error bar is honest, because it is too wide and not too small. So decoupling is a good choice if you mostly need the map. If you need the error bar of a total, it isn't.

:::{dropdown} Code: a decoupled summary

```python
few, _ = grid(6, 6, 4)
many, _ = grid(10, 10, 7)
# the few come first
both = pg.SparseGPPrior(kernel, Z=jnp.concatenate([few, many]), jitter=jitter)
# today (pyrox-gp)
guide = pg.DecoupledGuide.init(pg.WhitenedGuide.init(len(few)), num_mean=len(many))
bound = pg.svgp_elbo(both, guide, likelihood, X[:B], y[:B], num_data=N)
# and any optimizer, as in Step 3
```
:::

(gp-guides-step-5)=
### Step 5: Remember averages, not places

Changes what $\vect{u}$ is in [A3](#gp-guides-a3).

Until now, an inducing variable was the value of the field at a place. But why should the summary remember single places? A pixel of AMSU-A is an average over at least 48 km, a grid cell of a model is an average too, and when we thin satellite data for an assimilation we often take the mean over a box and not one lucky pixel. A Gaussian process allows this. Any weighted sum of $f$ is Gaussian together with $f$, so we can take [@lazaro2009]

$$
u_m = \int g_m(\vect{x}) \, f(\vect{x}) \, d\vect{x}
$$ (gp-guides-eq-projection)

with any weight function $g_m$ that we like. This is a {term}`projection <Inter-domain feature>` of the field. If $g_m$ is a spike at one place, we are back at $f(\vect{z}_m)$.

**What has to change?** Only the two tables with $\vect{u}$ in them:

$$
\mathrm{cov}(f(\vect{x}), u_m) = \int k(\vect{x}, \vect{x}') \, g_m(\vect{x}') \, d\vect{x}'
$$ (gp-guides-eq-cross)

$$
\mathrm{cov}(u_m, u_{m'}) = \iint g_m(\vect{x}) \, k(\vect{x}, \vect{x}') \, g_{m'}(\vect{x}') \, d\vect{x} \, d\vect{x}'
$$

We put them where $\mat{K}_{XZ}$ and $\mat{K}_{ZZ}$ were, and every line of the steps above stays the same: the bound, the guides, the natural step. The readings also stay what they are. We don't average the data here, only the memory.

For an average over a box, $g_m$ is one over the volume inside of the box and zero outside. We replace the integral by a sum over a few nodes, with Gauss's rule and two nodes along each axis. So one box has $Q = 2^3 = 8$ nodes in space and time. This is not even an approximation of the bound: the weighted sum over the eight nodes is itself a projection, so $\mathcal{F}$ is still a bound.

**Why should this be better?** The gap depends on the [lost variance](#gp-fitc-vfe-step-1), which is what remains unknown about $f$ if we know all of $\vect{u}$. A place knows itself perfectly and says little about what is between it and the next one. An average knows no place perfectly, but it leaves nobody out:

::::{figure}
:label: fig-gp-guides-lost

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "lost",
  "alt": "The variance that is lost along a line. With values at eight places it is zero at the places and close to 40 percent between them. With eight averages it is about 5 percent in the middle of a box and 24 percent at its edges, and lower on average"
}
:::

Computed in your browser, for a line and the same kernel. Change the width too: boxes that just touch are close to the best, and very narrow ones are places again.
::::

On the patch, with the same number of inducing variables:

| $M$ | Gap in nats: places | averages | Lost variance: places | averages | Error bar of the total: places | averages |
|--:|--:|--:|--:|--:|--:|--:|
| 48 | 28,491 | 24,790 | 5.5 | 4.2 | 0.26 | 0.11 |
| 144 | 9,071 | 7,732 | 1.8 | 1.3 | 0.17 | 0.14 |
| 320 | 3,902 | 3,308 | 0.75 | 0.56 | 0.056 | 0.038 |
| 700 | 1,419 | 1,104 | 0.34 | 0.25 | 0.042 | 0.034 |
| 1,521 | 502 | 347 | 0.15 | 0.11 | 0.035 | 0.033 |

Averages lose about a quarter less variance, and the gap is 13 to 31 % smaller. For the total, 700 averages are as good as 1,521 places. But the **map** is not better. It is equally far from the exact map in both cases (0.74 and 0.76 kg/m² for 320). So this is a gain for the error bars and for the bound.

It is not free either. Each entry of $\mat{K}_{XZ}$ now needs eight evaluations of the kernel instead of one, and each entry of $\mat{K}_{ZZ}$ needs 64. If the kernel is cheap compared with the $N M^2$ of the algebra, as here, then we don't notice it.

**Other projections.** Averages are only one choice. Waves on a box or on a sphere make $\mat{K}_{ZZ}$ diagonal, and then we don't need its factor at all: this is [10.5](#gp-harmonic-features). In time, one can remember the whole state of a Kalman filter: this is [10.6](#gp-inducing-states).

:::{dropdown} Code: boxes instead of places

```python
centres, width = grid(8, 8, 5)
# today (pyrox-gp): 8 nodes a box
boxes = pg.ProjectedInducingFeatures.box_average(centres, width)
averaged = pg.SparseGPPrior(kernel, inducing=boxes, jitter=jitter)

# exactly the same as in Step 1
P0 = jnp.linalg.inv(averaged.predictive_blocks(X[:1])[0].as_matrix())
start_boxes = pg.NaturalGuide(jnp.zeros(len(centres)), -0.25 * (P0 + P0.T))
best_boxes = pg.ConjugateVI(damping=1.0).step(
    averaged, start_boxes, likelihood, X, y
)
gain = pg.svgp_elbo(averaged, best_boxes, likelihood, X, y) - F_best
```

`gain` is 596 nats. Your own projection is a `ProjectedInducingFeatures(nodes, weights)`: for example two nodes with the weights $+1$ and $-1$ remember a difference.
:::

(gp-guides-solved)=
### Running example: The water off California

Now we take all 238,599 readings. We cover the sea and the five days with boxes of 300 km and 12 hours, which makes 2,641 averages, and give them a full table. With a Gaussian likelihood and known settings we don't need batches, and add up [Eq. %s](#gp-guides-eq-best) over all readings.

::::{figure}
:label: fig-gp-guides-result

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "Two maps of the North Pacific, the best guess of the water vapour and its error bar, with a slider for the time. A dark band of wet air reaches the coast of California. An orange line marks the sea off California. Below, the water above this area rises from 56 to 70 billion tonnes at the start of 18 December and falls to about 51 on 21 December"
}
:::

The map from all readings, and the water vapour above the sea inside the orange line. The band is two error bars wide on each side.
::::

| Time (UTC) | Water off California | Unit |
|:--|--:|:--|
| 17 December, 12:00 | 64.5 ± 0.77 | billion tonnes |
| 18 December, 00:00 | **70.5 ± 0.60** | billion tonnes |
| 19 December, 00:00 | 62.8 ± 0.54 | billion tonnes |
| 20 December, 00:00 | 53.9 ± 0.54 | billion tonnes |
| 21 December, 00:00 | 50.6 ± 0.60 | billion tonnes |

At its peak, there are 70.5 billion tonnes of water vapour above 2.69 million km² of sea, or 26 kg above each square metre. This is what is in the air at one moment. The river carries new water through all the time, so it is not the amount that can rain down.

**Do the three families agree?** Here they do. One error bar per box is only 107 nats worse than the full table (out of a score of −638,267) and gives the same error bar for the total. We expected this from [Step 2](#gp-guides-step-2), because the boxes are large compared with the distance between readings. One error bar per whitened value costs 3,774 nats and makes the bar 10 % wider. Averages instead of places are worth 44,000 nats, and the error bar of the total is 0.54 instead of 0.71. So in this case, what the summary remembers is far more important than its family.

(gp-guides-test)=
### Running example: Hide whole passes

The bound is a grade for the summary, not for the forecast. So we also hide every pass of a satellite, one at a time, and predict it from all others. There are 149 passes with at least 200 readings.

| Method | Error on a hidden reading | Inside two error bars |
|:--|--:|--:|
| 2,641 averages, full table | 2.04 kg/m² | 93 % |
| the same, one error bar each | 2.04 kg/m² | 93 % |
| 360 averages for the bars, 2,641 for the mean | 2.04 kg/m² | 99 % |
| 2,641 places, full table | 2.05 kg/m² | 94 % |
| the exact GP on 5,000 random readings | 2.36 kg/m² | 93 % |
| the nearest reading of another pass | 2.04 kg/m² | — |

The family of the guide makes no difference here, because the mean is the same. All readings through 2,641 averages beat 5,000 readings with the exact GP. But they only draw with **the nearest reading**, which needs no model at all. Is the model bad, or the summary?

It is the summary, or better, the size of its boxes. Often there is another satellite over the same place within a few hours, and it has seen the small detail. Our summary has forgotten it, because it only knows boxes of 300 km and 12 hours. On the patch we can check this. We hide the 15 passes over it, one at a time:

| On the patch | Distance between two averages | Error on a hidden reading |
|:--|--:|--:|
| 144 averages | 267 km, 9 h | 2.06 kg/m² |
| 320 averages | 200 km, 7 h | 1.94 kg/m² |
| 700 averages | 160 km, 5 h | 1.73 kg/m² |
| 1,521 averages | 123 km, 4 h | 1.66 kg/m² |
| the exact GP | — | **1.64 kg/m²** |
| the nearest reading of another pass | — | 2.03 kg/m² |

So the exact GP is clearly better than the nearest reading, and the summary gets there when the boxes become small enough. For all five days this would need more than 40,000 of them, and no full table can do this. The other way is to let every reading look at its neighbours, as in [9.3](#gp-vecchia) and [9.7](#gp-fullscale). **For large areas and totals the summary is the right tool. For single pixels it needs small boxes, or it is not worth it.**

**A trap in this test.** One reading in eight is in two files of the archive, because a file starts before the last one ends. At first we didn't see this. Then a copy of the hidden pass was still in the data, and the nearest reading looked like the winner, with 1.65 kg/m². If the simplest method is surprisingly good, look for copies first.

::::{figure}
:label: fig-gp-guides-hidden

:::{anywidget} figures/guides.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The mean of each of 149 hidden passes minus the forecast, with error bars, over the five days. Most are within half a kilogram per square metre of zero. The passes of Metop-A are mostly below zero and those of NOAA-16 mostly above"
}
:::

One dot is one hidden pass: the mean of up to 400 of its readings, minus the forecast.
::::

This figure is a test of the error bars of **sums**, and there we fail. Only 98 of 149 passes (66 %) are inside two error bars. Look at the satellites one by one: Metop-A reads 0.28 kg/m² less than the forecast on average, and NOAA-16 reads 0.31 more. All readings of a pass share this error, and [A2](#gp-guides-a2) says that they don't. We estimate it to be 0.30 kg/m² per pass. For the water off California this is 0.8 billion tonnes if a single satellite had seen it, and this is more than the error bar in the table above. With many passes a part of it cancels, but we didn't put it into the model. [9.1](#gp-lowrank-step-7) shows how to do this for satellites that share their error, and [3.4](#gp-sums) how to give each satellite its own offset.

(gp-guides-cost)=
## What it costs

| Summary | Numbers to fit | Work for one step on $B$ readings |
|:--|--:|:--|
| Full table | $M + M (M + 1) / 2$ | $B M^2 + M^3$ |
| One error bar each | $2 M$ | $B M^2 + M^3$ |
| Decoupled | $M_c + M_c (M_c + 1) / 2 + M_e$ | $(B + M_e) M_c^2 + M_c^3 + M_e^2$ |
| Averages with $Q$ nodes instead of places | the same | $Q B M + Q^2 M^2$ evaluations of the kernel |

The second row is easy to miss. **Mean-field saves memory in the guide, but no work**, because $\mat{K}_{ZZ}$ is still a full table that has to be factored. This only changes if $\mat{K}_{ZZ}$ is diagonal too, as in [10.5](#gp-harmonic-features).

For all five days, adding up the 238,599 readings for 2,641 averages takes about two minutes on four cores, and the table $\mat{K}_{XZ}$ would have 5 GB. The exact table would have 455 GB.

(gp-guides-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-guides-a1), one kernel | the edge of the river is sharper than the rest | misses along the edge | a kernel that moves with the wind, or two reaches |
| [A2](#gp-guides-a2), independent errors | a satellite has an offset | hidden passes outside of their error bars | an offset per satellite or per pass |
| [A3](#gp-guides-a3), the summary | the inducing variables are too far apart | a large gap, and the nearest reading is as good | more of them, a decoupled guide, or [neighbours](#gp-fullscale) |
| the diagonal | the inducing variables are closer than the readings can tell apart | error bars of sums that are too small, and a bound that hardly changes | a full table |

(gp-guides-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Gaussian likelihood, $M$ up to a few thousand, all readings can be added up | the best $q$ in closed form ([Step 1](#gp-guides-step-1)) |
| The same with batches | **`NaturalGuide`** and `ConjugateVI` ([Step 3](#gp-guides-step-3)) |
| Another likelihood, and one optimizer for everything | `WhitenedGuide` if the readings are sparse, `FullRankGuide` if they are dense ([Step 3](#gp-guides-step-3)) |
| You need totals, differences or trends | a full table, never a diagonal |
| Dense readings, and you only need the map and rough bars | `MeanFieldGuide` in the values, not in whitened values |
| The map needs many more inducing variables than a table allows | `DecoupledGuide` ([Step 4](#gp-guides-step-4)) |
| A few inducing variables have to do, and you want sums | averages, `ProjectedInducingFeatures` ([Step 5](#gp-guides-step-5)) |
| Single pixels next to other readings | neighbours, [9.3](#gp-vecchia), or a summary with small boxes |

(gp-guides-reference)=
## Words and symbols

:::{glossary}
Inducing variable
: One of the few numbers through which the readings can speak about the field. A value at a place, or any weighted sum of the field.

Inter-domain feature
: An inducing variable that is a projection of the field and not a value of it.

Atmospheric river
: A long and narrow band of wet air that carries water from the tropics to higher latitudes.

Total precipitable water
: All the water vapour above one square metre, in kg/m² or millimetres.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$, $B$ | readings, inducing variables, size of a batch | — | — |
| $M_c$, $M_e$ | inducing variables for the error bars, and more for the mean only | — | — |
| $Q$ | nodes of one average | — | — |
| $\vect{y}$ | readings around their mean | $\mathbb{R}^{N}$ | kg/m² |
| $\vect{x}_n$, $\mat{X}$ | place and time of a reading, of all readings | $\mathbb{R}^{3}$, $\mathbb{R}^{N \times 3}$ | km, km, h |
| $\mat{Z}$, $\vect{u}$ | inducing places, inducing variables | $\mathbb{R}^{M \times 3}$, $\mathbb{R}^{M}$ | km, km, h; kg/m² |
| $q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})$ | the summary | $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | kg/m², (kg/m²)² |
| $q^*$, $\vect{m}^*$ | the best summary for these inducing variables, its mean | $\mathbb{R}^{M}$ | kg/m² |
| $\gmat{\Lambda}$, $\gvect{\lambda}$ | natural parameters: the precision, and the precision times the mean | $\mathbb{R}^{M \times M}$, $\mathbb{R}^{M}$ | (kg/m²)⁻², (kg/m²)⁻¹ |
| $\vect{w}$, $\vect{m}_w$, $\mat{S}_w$ | whitened values, $\vect{u} = \mat{L}_{ZZ} \vect{w}$, and their summary | $\mathbb{R}^{M}$, $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | — |
| $\mat{K}_{ZZ}$, $\mat{L}_{ZZ}$, $\mat{K}_{XZ}$ | covariance of $\vect{u}$, its Cholesky factor, covariance of readings and $\vect{u}$ | $\mathbb{R}^{M \times M}$, $\mathbb{R}^{M \times M}$, $\mathbb{R}^{N \times M}$ | (kg/m²)², kg/m², (kg/m²)² |
| $\mathcal{F}$ | the bound on the score | $\mathbb{R}$ | nats |
| $\vect{a}$, $\mat{C}$ | weights of the detail, and what the few leave open | $\mathbb{R}^{M_e}$, $\mathbb{R}^{M_e \times M_e}$ | (kg/m²)⁻¹, (kg/m²)² |
| $\vect{a}_n$ | how reading $n$ depends on $\vect{u}$, $\mat{K}_{ZZ}^{-1} \vect{k}_{Zn}$ | $\mathbb{R}^{M}$ | — |
| $\rho$, $\mathcal{I}$ | step size, a batch | — | — |
| $g_m$ | weight function of a projection | — | one over the volume, for an average |
| $\mu_*$, $v_*$ | best guess and variance at a new place | $\mathbb{R}$ | kg/m², (kg/m²)² |
| $\sigma_f$, $\ell$, $\ell_t$, $\sigma_\varepsilon$ | settings $\gvect{\theta}$ | $\mathbb{R}^{4}$ | kg/m², km, h, kg/m² |
:::

The whole five days, the patch and the race are in GeoBench, in [`reports/gp-sky-river/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-sky-river).
