---
title: "10.2 · SVGP and mini-batches"
subtitle: "Gaussian processes · an approximate posterior"
short_title: "10.2 SVGP and mini-batches"
description: "The cold wake of a hurricane, in 59 million pixels from a weather satellite. The bound with inducing points becomes a sum over the readings, so a random thousand of them are enough for one step. How to scale a batch, how to update the summary without a learning rate that you have to guess, when to look at all readings once, and what N means when neighbouring pixels share their error."
label: "gp-svgp"
date: "2026-12-26"
keywords: ["Gaussian processes", "SVGP", "stochastic variational inference", "mini-batches", "inducing points", "natural gradient", "sea surface temperature", "hurricane", "GOES-16", "pyrox"]
abbreviations:
  KL: Kullback–Leibler
  SVGP: Stochastic variational Gaussian process
---

+++ {"part": "abstract"}

A hurricane leaves a trail of cold water behind, and a weather satellite looks at it every hour. In September 2023 this gave 59 million good pixels around the wake of Hurricane Lee. The bound of [the last page](#gp-fitc-vfe) needs all of them for every single step. Here we write it in another way, so that it becomes a sum over the readings, and then a random thousand of them are enough for one step. We look at the factor that this needs, at a way to update the summary where nothing has to be tuned, and at what we lose. The training sees 1 % of the pixels and takes four minutes. At its largest, the wake covered 0.61 million km². Then we find out that $N$ is not only a number, but also a claim about the errors, and what happens to the error bars if the claim is wrong.

+++

(gp-svgp-problem)=
## The problem

In [chapter 9](#gp-ch9) we replaced the prior by a simpler one and solved that one exactly. In this chapter the prior stays, and we **summarise the answer** instead: we keep what we believe about the field at $M$ places $\mat{Z}$, and everything else follows from there. [10.1](#gp-fitc-vfe-step-3) has shown the best summary in closed form, together with a bound on the exact score. One look at that bound costs $N M^2$. This is fine for 100,000 readings. But to find the settings and the places we have to look at it a few hundred times, and what if there are 59 million readings?

### Running example: The cold wake of a hurricane

A hurricane lives from warm water, and it leaves cold water behind. The wind stirs the upper hundred metres of the ocean, and the cold water from below comes up [@price1981]. The trail that it draws on the sea is called the cold wake. The next hurricane that crosses it finds less to eat. So how cold was the wake, how large was it, and how long did it stay?

We look at Hurricane Lee. In September 2023 it passed north of the Caribbean islands with winds of up to 145 knots (270 km/h), slowed down to about 12 km/h from the 10th to the 14th, and then turned north. The weather satellite {abbr}`GOES (Geostationary Operational Environmental Satellite)`-16 stands still above the equator and measures the temperature of the sea surface every hour, with pixels of about 2 km. We only take the nights (seven looks from 3 to 9 UTC), because during the day the sun warms the first millimetres. But a hurricane is also a very large cloud, and the satellite can't see through it.

::::{figure}
:label: fig-gp-svgp-data

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the western Atlantic between the Caribbean islands and Bermuda, one for each night of September 2023. The sea is warm and pale orange until the 8th. While the hurricane passes, large parts of the map are empty because of the clouds. After the 15th a blue, cold band lies along the way of the hurricane"
}
:::

The real readings, averaged in squares of 40 km. Move through the nights: first the hurricane comes with its clouds, and when they are gone the sea is blue along its way.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Good readings, 25 nights, 175 hours | $N$ | 59,222,335 | — |
| Box |  | 16 to 32° N, 72 to 54° W | — |
| Sea that one night shows |  | 33 to 97 | % |
| Satellite minus buoys (six of them), typical size |  | 0.2 | °C |
| Table $\mat{A}$ in double precision | $8 N^2$ | 28,000 | TB |

**Why not the bound that we already have?** One look at the bound with all readings and 1,000 places takes 26 minutes on our computer (we measured it). If we want to climb with 600 steps then this is 11 days. And most of this work is wasted. At the beginning the settings are wrong anyway, so a rough idea of the direction would be enough, and a pixel tells us almost the same as the pixel next to it.

:::{dropdown} Code: download the nights

```python
import re
from concurrent.futures import ThreadPoolExecutor

import fsspec
import h5py
import numpy as np
import requests

BUCKET = "https://noaa-goes16.s3.amazonaws.com/"
SOUTH, NORTH, WESTMOST, EASTMOST = 16, 32, -72, -54


def opened(key):
    """A file of the public bucket, of which we only read the parts that we need."""
    files = fsspec.filesystem("http")
    return h5py.File(files.open(BUCKET + key, block_size=2**20))


def key_of(night, hour):
    """The product of one hour. Night 0 is 1 September, day 244 of 2023."""
    folder = f"ABI-L2-SSTF/2023/{244 + night}/{hour:02d}/"
    listing = requests.get(f"{BUCKET}?list-type=2&prefix={folder}", timeout=60).text
    found = re.findall(r"<Key>([^<]*\.nc)<", listing)
    return found[0] if found else None


def places(h):
    """Latitude and longitude of the pixels, from the angles of the scanner."""
    grid = h["goes_imager_projection"].attrs
    a, b = grid["semi_major_axis"][0], grid["semi_minor_axis"][0]
    # the distance to the centre of the Earth
    far = grid["perspective_point_height"][0] + a
    x, y = (
        h[n][:] * float(h[n].attrs["scale_factor"][0])
        + float(h[n].attrs["add_offset"][0])
        for n in ("x", "y")
    )
    x, y = np.meshgrid(x, y)
    # the line of sight meets the ellipsoid: p r² + q r + c = 0
    p = np.sin(x) ** 2 + np.cos(x) ** 2 * (
        np.cos(y) ** 2 + (a / b) ** 2 * np.sin(y) ** 2
    )
    q = -2 * far * np.cos(x) * np.cos(y)
    with np.errstate(invalid="ignore"):
        r = (-q - np.sqrt(q**2 - 4 * p * (far**2 - a**2))) / (2 * p)
    s = (r * np.cos(x) * np.cos(y), -r * np.sin(x), r * np.cos(x) * np.sin(y))
    lat = np.degrees(np.arctan((a / b) ** 2 * s[2] / np.hypot(far - s[0], s[1])))
    lon = grid["longitude_of_projection_origin"][0] - np.degrees(
        np.arctan(s[1] / (far - s[0]))
    )
    return lat, lon


with opened(key_of(0, 5)) as h:
    lat, lon = places(h)
box = (lat > SOUTH) & (lat < NORTH) & (lon > WESTMOST) & (lon < EASTMOST)
r, c = np.flatnonzero(box.any(1)), np.flatnonzero(box.any(0))
cut = (slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1))
box, lat, lon = box[cut], lat[cut], lon[cut]


def look(night, hour):
    """One hour: the time in days since 1 September, and the sea in °C."""
    with opened(key_of(night, hour)) as h:
        raw, flag = h["SST"][cut], h["DQF"][cut]
        scale, offset = (h["SST"].attrs[n][0] for n in ("scale_factor", "add_offset"))
        # the file counts seconds from noon on 1 January 2000
        day = h["t"][()] / 86400 - 8643.5
    # flag 0 is a clear pixel
    return day, np.where(box & (flag == 0), raw * scale + offset - 273.15, np.nan)


NIGHTS, HOURS = 25, range(3, 10)
jobs = [(night, hour) for night in range(NIGHTS) for hour in HOURS]
with ThreadPoolExecutor(8) as pool:
    looks = list(pool.map(lambda job: look(*job), jobs))
day = np.array([d for d, _ in looks])
# (175 hours, rows, columns)
sst = np.stack([s for _, s in looks]).astype("float32")
```
:::

(gp-svgp-idea)=
## The idea

**ELI5: the poll.** You want to know what a country of 59 million people thinks. You can ask everyone, or you ask a thousand people who you pick **at random**, and multiply. The answer is a bit off, but not in one direction, and you could do a new poll every morning for a year and still have asked fewer people than one census. And if you average over the polls of a month, then the noise is gone too.

There are two ways to do this badly. If you forget to multiply, you believe that the country has a thousand people. And if everybody in a family gives the same answer, then 59 million people are not 59 million opinions, and a poll that pretends they are is far too sure of itself.

:::{prf:algorithm} A GP from mini-batches
:label: gp-svgp-alg

**Input:** $N$ readings, a kernel, $M$ places $\mat{Z}$, the size $B$ of a batch, first settings $\gvect{\theta}$.

1. Take $B$ random readings.
2. **Summary:** compute what they say about the heights at the places, multiply by $N / B$, and average it with what we knew before ([Step 3](#gp-svgp-step-3)).
3. **Settings and places:** one step of Adam up the slope of the bound of this batch ([Step 4](#gp-svgp-step-4)).
4. Repeat 1 to 3 until the settings stand still.
5. Hold them, and average the summary over some more batches. If you can afford it, go through all readings once ([Step 6](#gp-svgp-step-6)).

**Output:** the summary $q(\vect{u})$, which gives the map with its error bars, and the settings.
:::

(gp-svgp-model)=
## The model

Let $y_n$ be a reading in °C, after we take out the mean of all of them. It has a place on a flat map in km, and a time in days, so $\vect{x}_n \in \mathbb{R}^3$. The map keeps every area, because we want to measure one at the end.

:::{prf:assumption} One smooth sea, in space and time
:label: gp-svgp-a1
:enumerator: A1

The temperature around its mean is a Gaussian process, $f \sim \mathcal{GP}(0, k)$, with

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{3}  d \right) \exp  \left( -\sqrt{3}  d \right)
$$ (gp-svgp-eq-kernel)

$$
d^2 = \frac{\Vert \vect{s} - \vect{s}' \Vert^2}{\ell_s^2} + \frac{(t - t')^2}{\ell_t^2}
$$

where $\vect{s} \in \mathbb{R}^2$ is the place in km and $t$ the time in days.
:::

:::{aside}
**A1 breaks** in the wake itself. The hurricane cools the sea within hours, and the kernel thinks that every change takes about as long as every other one.
:::

:::{prf:assumption} Every reading has its own error
:label: gp-svgp-a2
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
**A2 breaks** badly here, since two pixels next to each other see the same small eddy and the same thin cloud. We keep it until [Step 5](#gp-svgp-step-5), which repairs it.
:::

:::{prf:assumption} The heights at a few places sum it up
:label: gp-svgp-a3
:enumerator: A3

The posterior is described by the values $\vect{u} = f(\mat{Z}) \in \mathbb{R}^M$ at $M \ll N$ places. Everything else follows from them through the kernel:

$$
q(f, \vect{u}) = p(f \mid \vect{u})  q(\vect{u})
$$

$$
q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})
$$ (gp-svgp-eq-family)
:::

:::{aside}
**A3 breaks** when the sea has details that are smaller than the distance between the places. We can see how much this costs, and [Step 6](#gp-svgp-step-6) does.
:::

As first guesses we take $\sigma_f = 1$ °C, $\ell_s = 500$ km, $\ell_t = 9$ days and $\sigma_\varepsilon = 0.25$ °C. We also need the patterns from [9.1](#gp-lowrank-step-3). With the Cholesky factor $\mat{L}_{ZZ} \mat{L}_{ZZ}^\top = \mat{K}_{ZZ}$ they are

$$
\mat{U} = \mat{K}_{XZ} \mat{L}_{ZZ}^{-\top} \in \mathbb{R}^{N \times M}
$$ (gp-svgp-eq-patterns)

with one row $\gvect{\phi}_n^\top$ per reading, and we write the heights as $\vect{u} = \mat{L}_{ZZ} \vect{w}$ with $\vect{w} \sim \mathcal{N}(\vect{0}, \mat{I})$. So instead of the heights we summarise $q(\vect{w}) = \mathcal{N}(\vect{m}_w, \mat{S}_w)$. This is only another way to write the same thing, and [10.4](#gp-whitened) says why it is a good one.

:::{dropdown} Code: a flat map, random readings, and the model

`draw` picks a random group and then a random reading in it. [Step 5](#gp-svgp-step-5) says why. For independent errors, `pick = rng.integers(len(value), size=size)` and `TOTAL = len(value)` are enough.

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import pyrox_gp as px

jax.config.update("jax_enable_x64", True)
EARTH, MIDDLE = 6371.0, (24.0, -63.0)
rng = np.random.default_rng(0)


def flat(lat, lon):
    """Degrees to km east and north of the middle, on a map that keeps every area."""
    lat, east = np.radians(lat), np.radians(lon - MIDDLE[1])
    a = np.radians(MIDDLE[0])
    across = np.cos(lat) * np.sin(east)
    up = np.cos(a) * np.sin(lat) - np.sin(a) * np.cos(lat) * np.cos(east)
    ahead = np.sin(a) * np.sin(lat) + np.cos(a) * np.cos(lat) * np.cos(east)
    k = EARTH * np.sqrt(2 / (1 + ahead))
    return np.stack([k * across, k * up], -1)


# Shapes: N = 59,222,335 readings, G = 45,162 groups
# (rows × columns, 2)
pixel = flat(lat, lon).reshape(-1, 2)
# the hour and the pixel of every good reading, (N,) each
hour, at = np.nonzero(np.isfinite(sst.reshape(len(day), -1)))
hour, at = hour.astype("uint32"), at.astype("uint32")
value = sst.reshape(len(day), -1)[hour, at]

# the group of a reading: its night, and its square of 40 km
square = np.floor((pixel + 2000) / 40)
square = (np.nan_to_num(square) @ [1000, 1]).astype("int64")
group = (hour.astype("int64") // len(HOURS)) * 1_000_000 + square[at]
order = np.argsort(group, kind="stable")
_, start, members = np.unique(group[order], return_index=True, return_counts=True)
TOTAL = len(start)


def draw(size):
    """Random readings: (size, 3) places in km, km, days, and (size,) in °C."""
    g = rng.integers(TOTAL, size=size)
    pick = order[start[g] + rng.integers(members[g])]
    x = np.column_stack([pixel[at[pick]], day[hour[pick]]])
    return jnp.asarray(x), jnp.asarray(value[pick], dtype=float)


level = float(draw(5000)[1].mean())
# from here on, all readings are around their mean
value = value - level

# first guesses, as logarithms: °C, km, days, °C
theta = jnp.log(jnp.array([1.0, 500.0, 9.0, 0.25]))


# user
def prior_of(theta, places):
    size, reach, days, _ = jnp.exp(theta)
    # today (kernellib)
    # k = σ_f² (1 + √3 d) exp(−√3 d), with d² = |s − s'|² / ℓ_s² + (t − t')² / ℓ_t²
    kernel = kl.Matern(jnp.stack([reach, reach, days]), size**2, nu=1.5)
    # today (pyrox-gp)
    return px.SparseGPPrior(kernel, Z=places, jitter=1e-5)


# user
def likelihood_of(theta):
    # today (pyrox-gp)
    return px.GaussianLikelihood(jnp.exp(theta[3]) ** 2)


PLACES = 1000
# today (pyrox-gp)
# out of 15,000 readings, always the one that the others say the least about
# (15,000, 3) → (M, 3)
some = draw(15_000)[0]
kernel = prior_of(theta, some[:2]).kernel
key = jax.random.key(0)
Z = px.init_inducing(some, PLACES, kernel=kernel, method="greedy", key=key)
```
:::

(gp-svgp-step-1)=
### Step 1: A bound that is a sum over the readings

Uses [A2](#gp-svgp-a2) and [A3](#gp-svgp-a3).

The bound on the score is the distance between what we believe and what is true ([Eq. %s](#gp-approx-eq-gap)). For our $q$ it can be written in two parts:

$$
\mathcal{F} = \mathbb{E}_{q(f)} \left[ \log p(\vect{y} \mid f) \right] - \mathrm{KL} \left( q(\vect{u}) \Vert p(\vect{u}) \right)
$$

The first part asks how well $q$ explains the readings, and the second one is the price for moving away from the prior. The readings are independent once we know $f$ ([A2](#gp-svgp-a2)), so the logarithm turns the first part into a sum:

$$
\begin{aligned}
\mathcal{F} &= \sum_{n=1}^{N} g_n - \mathrm{KL} \left( q(\vect{u}) \Vert p(\vect{u}) \right) \\
g_n &= \mathbb{E}_{q(f_n)} \left[ \log p(y_n \mid f_n) \right]
\end{aligned}
$$ (gp-svgp-eq-bound)

What $q$ says about one reading is a Gaussian, with a mean and a variance that we get from its row of patterns:

$$
\mu_n = \gvect{\phi}_n^\top \vect{m}_w
$$

$$
v_n = \gvect{\phi}_n^\top \mat{S}_w \gvect{\phi}_n + v_n^\perp
$$ (gp-svgp-eq-marginal)

where $v_n^\perp = \sigma_f^2 - \gvect{\phi}_n^\top \gvect{\phi}_n$ is the {term}`lost variance <Lost variance>`, i.e. what the places can't see. For Gaussian noise the expectation has a closed form:

$$
g_n = \log \mathcal{N}(y_n; \mu_n, \sigma_\varepsilon^2) - \frac{v_n}{2 \sigma_\varepsilon^2}
$$ (gp-svgp-eq-one)

Look at what we need for $g_n$: one reading, and the summary. No other reading. This is the {term}`uncollapsed bound <Uncollapsed bound>` of @hensman2013.

**Where did the closed form go?** We can also ask for the best $q$ and put it back into the bound. This is the bound of @titsias2009, and we have [used it before](#gp-approx-eq-bound):

$$
\mathcal{F}^\star = \log \mathcal{N}(\vect{y}; \vect{0}, \mat{U} \mat{U}^\top + \sigma_\varepsilon^2 \mat{I}) - \frac{1}{2 \sigma_\varepsilon^2} \sum_{n=1}^{N} v_n^\perp
$$ (gp-svgp-eq-collapsed)

It is called collapsed, because $q$ is gone. That is very convenient, as there are only settings left to look for. But now there is a $\log \vert \mat{U} \mat{U}^\top + \sigma_\varepsilon^2 \mat{I} \vert$ in it, and a determinant is not a sum over the readings. The best $q$ depends on all of them at once. So we have to choose: a bound without $q$ that needs every reading, or a bound with $q$ that can take them one by one.

**Numbers check.** On 4,000 of the readings, with 300 places and our first guesses, the exact score is −1,043.6 and the collapsed bound −2,759.1. If we put the best $q$ into [Eq. %s](#gp-svgp-eq-bound), then we get −2,759.1 ✓.

(gp-svgp-step-2)=
### Step 2: One batch stands for all

Uses [Eq. %s](#gp-svgp-eq-bound).

If the bound is a sum, then we can estimate it like the poll. We take a batch $\mathcal{I}$ of $B$ random readings, add up their $g_n$, and scale the result to the size of the whole data set:

$$
\hat{\mathcal{F}} = \frac{N}{B} \sum_{n \in \mathcal{I}} g_n - \mathrm{KL} \left( q(\vect{u}) \Vert p(\vect{u}) \right)
$$ (gp-svgp-eq-batch)

Every reading has the same chance to be in the batch, so the expected value of the scaled sum is the whole sum, and $\mathbb{E}[\hat{\mathcal{F}}] = \mathcal{F}$. The same is true for the slope with respect to anything (the settings, the places, the summary), since the slope of a sum is the sum of the slopes.

There are two things that one can easily get wrong. The KL is **not** scaled. It is there once and not once per reading. And the readings have to be random. If we took one night after the other, then the batch wouldn't stand for the whole month, and the summary would always follow the last night that it has seen.

How noisy is it? If the $g_n$ have the standard deviation $s$, then the guess is off by about

$$
\mathrm{sd}(\hat{\mathcal{F}}) = \frac{N s}{\sqrt{B}}
$$ (gp-svgp-eq-noise)

so with four times as many readings we only get half the noise, and pay four times as much.

::::{figure}
:label: fig-gp-svgp-guesses

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "guesses",
  "alt": "Sixty guesses of the bound for each of five batch sizes. With 10 readings they are spread over thousands of nats, and with 1,000 they are close to the dashed line, which is the bound with all readings"
}
:::

Every dot is one batch, on 4,000 readings for which we can still compute the whole bound. The single guesses are bad, and their mean is right.
::::

In pyrox this is one argument. `num_data` is $N$, and the batch goes where all the readings went before.

:::{dropdown} Code: one batch of the bound

```python
# Shapes: B = 1,000 readings in a batch, M = 1,000 places

# user
@jax.jit
def batch_bound(theta, places, guide, x, y):
    """F̂ = N/B Σ g_n − KL, from one random batch."""
    # today (pyrox-gp)
    # → ()
    return px.svgp_elbo(
        prior_of(theta, places), guide, likelihood_of(theta), x, y, num_data=TOTAL
    )


# the summary that knows nothing yet: q(w) = p(w)
nothing = px.WhitenedGuide(jnp.zeros(PLACES), jnp.eye(PLACES))
x, y = draw(1000)
print(batch_bound(theta, Z, nothing, x, y))
```
:::

(gp-svgp-step-3)=
### Step 3: The summary is an average, not a search

Uses [Eq. %s](#gp-svgp-eq-batch).

Now we have a noisy slope, and the usual thing to do is to give it to an optimizer like Adam. For the summary this is not a good idea. With 1,000 places there are 501,500 numbers in it, and most of them are in a covariance matrix which has to stay positive. But we also know much more about this problem than Adam does.

In [9.1](#gp-lowrank-step-2) we found that everything the readings say is in two sums. The precision matrix and the vector of the best summary are

$$
\mat{B} = \mat{S}_w^{-1} = \mat{I} + \frac{1}{\sigma_\varepsilon^2} \sum_{n=1}^{N} \gvect{\phi}_n \gvect{\phi}_n^\top
$$

$$
\vect{b} = \mat{S}_w^{-1} \vect{m}_w = \frac{1}{\sigma_\varepsilon^2} \sum_{n=1}^{N} \gvect{\phi}_n  y_n
$$ (gp-svgp-eq-sums)

(Bold $\mat{B}$ is this matrix, and $B$ is the size of a batch.) These are sums over the readings again! So a batch gives us a guess of both, with the same $N / B$, and we move the summary a part $\rho$ of the way towards this guess:

$$
\mat{B} \leftarrow (1 - \rho)  \mat{B} + \rho \left( \mat{I} + \frac{N}{B  \sigma_\varepsilon^2} \sum_{n \in \mathcal{I}} \gvect{\phi}_n \gvect{\phi}_n^\top \right)
$$

$$
\vect{b} \leftarrow (1 - \rho)  \vect{b} + \rho  \frac{N}{B  \sigma_\varepsilon^2} \sum_{n \in \mathcal{I}} \gvect{\phi}_n  y_n
$$ (gp-svgp-eq-average)

This is called {term}`stochastic variational inference <Stochastic variational inference>` [@hoffman2013], and it is the same as a step of size $\rho$ along the natural gradient of the bound. The {term}`natural gradient <Natural gradient>` measures a step by how much the Gaussian changes and not by how much its numbers change, and in the numbers $(\vect{b}, \mat{B})$ it becomes this simple average. Two choices of $\rho$ are useful:

- $\rho_i = 1 / i$ for step $i$ gives the **plain average** of all batches. Nothing is forgotten. This is the right choice when the settings stand still.
- A fixed $\rho$, e.g. 0.05, gives a **running average** over the last $1 / \rho$ batches or so. We need this when the settings move, because the old batches were computed with the old settings.

There is nothing to tune in the first case, and $\mat{B}$ stays positive by itself, since we only average matrices that are positive.

::::{figure}
:label: fig-gp-svgp-batches

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "batches",
  "alt": "The sea temperature along 24 degrees north on 18 September, with a dip of more than two degrees where the hurricane passed. A green band shows the summary after a few random batches. It moves towards the dashed line, which uses all readings, with every new batch. Without the scaling by N over B the band stays wide and the dip is too shallow"
}
:::

Computed in your browser: one line of pixels through the wake, 16 places, and the average with $\rho = 1/i$. Take some more batches, and then switch the scaling off.
::::

::::{figure}
:label: fig-gp-svgp-ways

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "Nats below the best summary against the number of batches, on logarithmic scales. The plain average falls in a straight line and is the lowest at every point. The running average is close to it first and then stays on a level. Three versions of Adam need many more batches"
}
:::

The same 4,000 readings and 300 places, in batches of 100, with fixed settings.
::::

The plain average is 421 nats below the best summary after 20 batches, and 77 after 100. The best of the three Adams needs about 800 batches for the first of these numbers, and has not reached the second one after 1,200. With a larger step it is faster at the beginning, but then it stops at about 400 nats and shakes around there. The running average with $\rho = 0.05$ stays at about 200 nats, since it only remembers the last batches. This is the price for being able to follow settings that move. At the end we hold the settings and take the plain average, and get it back.

:::{dropdown} Code: the running average

`ConjugateVI` is this step for any likelihood. Here the noise is Gaussian, so we can also write the average down directly, and we do, since it is three lines and makes the next steps cheaper.

```python
import gaussx_linalg as gl
from jax.scipy.linalg import solve_triangular


# user
# U = K_XZ L_ZZ⁻ᵀ
# (B, 3) → (B, M)
def patterns(theta, places, x):
    # today (pyrox-gp)
    K_ZZ, K_XZ, _ = prior_of(theta, places).predictive_blocks(x)
    # today (gaussx)
    return gl.solve_columns(gl.cholesky(K_ZZ), K_XZ.T).T


# user
@jax.jit
def average(summary, theta, places, x, y, rho):
    """Move the summary (b, B) a part ρ towards what this batch says."""
    b, B = summary
    U = patterns(theta, places, x)
    # N / (B σ_ε²)
    weight = TOTAL / len(y) / jnp.exp(theta[3]) ** 2
    # b ← (1 − ρ) b + ρ N/(B σ_ε²) Uᵀ y
    b = (1 - rho) * b + rho * weight * U.T @ y
    # B ← (1 − ρ) B + ρ (I + N/(B σ_ε²) Uᵀ U)
    B = (1 - rho) * B + rho * (jnp.eye(len(b)) + weight * U.T @ U)
    return b, B


# user
def guide_of(summary):
    """q(w) = 𝒩(B⁻¹ b, B⁻¹), in the form that pyrox wants."""
    b, B = summary
    # C Cᵀ = B⁻¹ with C = L_B⁻ᵀ
    C = solve_triangular(jnp.linalg.cholesky(B), jnp.eye(len(b)), lower=True).T
    # today (pyrox-gp)
    return px.WhitenedGuide(C @ (C.T @ b), C)


empty = (jnp.zeros(PLACES), jnp.eye(PLACES))
summary = empty
for i in range(1, 21):
    summary = average(summary, theta, Z, *draw(1000), 1 / i)
print(batch_bound(theta, Z, guide_of(summary), *draw(1000)))
```
:::

(gp-svgp-step-4)=
### Step 4: Settings and places, in the same breath

Uses [Eq. %s](#gp-svgp-eq-batch) and [Eq. %s](#gp-svgp-eq-average).

For the settings $\gvect{\theta}$ and the places $\mat{Z}$ there is no closed form, so here Adam is fine. We hold the summary still and take the slope of $\hat{\mathcal{F}}$ for the same batch. So one step of the training is: average, then climb.

Why do we move the places at all? In [9.1](#gp-lowrank) an even honeycomb was enough. But now the places have three coordinates, 25 nights and a wake that is only a few hundred km wide, and 1,000 places are one every 140 km if we put one layer every four days. On a test with fewer readings, moving 500 places gained as much as adding a few hundred more. And the slope is almost free, as we need it for the settings anyway. To start, we take 15,000 random readings and choose the 1,000 that the others say the least about, as in [Step 10 of the opening](#gp-approx-step-10).

::::{figure}
:label: fig-gp-svgp-training

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "training",
  "alt": "The reach, the days, the noise and the error on other readings while we train, for 250, 500 and 1,000 places. After a few hundred batches the lines are flat. With fewer places the reach is longer and the noise is larger than what an exact GP finds"
}
:::

Four runs with 600 batches of 1,000 readings each, which is 1 % of the data. The dashed line is an exact GP on 5,000 random readings.
::::

After 300 batches not much happens any more, and a run with 1,000 places takes four minutes. But look at the dashed line. The reach ends at 895 km with 250 places, at 736 km with 500 and at 605 km with 1,000, and the exact GP on 5,000 readings says 379 km. The batches have done their job here, and the gap is made by the number of places. We come back to it in [Step 6](#gp-svgp-step-6).

:::{dropdown} Code: train everything at once

```python
import optax

# one step of Adam moves a place by up to 0.02 of these: km, km, days
SCALE = jnp.array([300.0, 300.0, 6.0])
adam = optax.adam(0.02)


# user
@jax.jit
def climb(theta, scaled, summary, memory, x, y, rho):
    """One batch: first the summary, then the settings and the places."""
    summary = average(summary, theta, scaled * SCALE, x, y, rho)
    guide = guide_of(summary)

    # −F̂ / N, so that the size of the slope doesn't depend on N
    def loss(theta, scaled):
        return -batch_bound(theta, scaled * SCALE, guide, x, y) / TOTAL

    slopes = jax.grad(loss, (0, 1))(theta, scaled)
    change, memory = adam.update(slopes, memory)
    theta, scaled = optax.apply_updates((theta, scaled), change)
    return theta, scaled, summary, memory


def train(theta, places, steps):
    scaled, summary = places / SCALE, empty
    memory = adam.init((theta, scaled))
    for i in range(1, steps + 1):
        # a plain average at first, and then a running one
        rho = max(0.05, 1 / i)
        theta, scaled, summary, memory = climb(
            theta, scaled, summary, memory, *draw(1000), rho
        )
    return theta, scaled * SCALE


# 600 steps take about four minutes on four cores
theta, Z = train(theta, Z, 600)
```
:::

(gp-svgp-step-5)=
### Step 5: N is a claim

Replaces [A2](#gp-svgp-a2).

The factor $N / B$ looks like bookkeeping. But it is the only place where the method learns how much data there is, and with it we tell the model: "there are 59 million readings like this one, and each of them has its own error". Is this true?

We take a first map, from an exact GP on 5,000 random readings, and look at what it leaves over. If the errors were independent, then neighbouring pixels would have nothing to do with each other there.

::::{figure}
:label: fig-gp-svgp-shared

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "shared",
  "alt": "On the left the correlation of what is left over between two pixels of the same hour, which falls from 0.7 at 8 kilometres to one over e at 42 kilometres. On the right the correlation of the same pixel with itself later: 0.6 after an hour, 0.3 after a night, and below 0.1 after nine nights"
}
:::

What the first map leaves over (0.26 °C on average), compared with itself some way off and some time later.
::::

They have a lot to do with each other. An hour later the same pixel has still 62 % of its error in common with now, and 42 km away the correlation has only fallen to $1 / e$. Most of this is not the instrument. It is the real sea, with its small eddies and filaments, which our smooth field with 1,000 places can't draw. So we do the same as in [9.1](#gp-lowrank-step-7):

:::{prf:assumption} One error per square and night
:label: gp-svgp-a4
:enumerator: A4

All readings of one night in the same square of 40 km share their error, so together they count as one reading.
:::

:::{aside}
**A4 breaks** since the shared error has no sharp edges, and 30 % of it is still there on the next night. So even the number of squares is a bit too large.
:::

There are $G = 45{,}162$ such groups, and a typical one has 1,496 readings. In the bound, every reading gets the weight $1 / N_g$, where $N_g$ is the number of readings in its group. And here the mini-batches make our life very easy. We don't need any weights. We draw the batch in another way: first a random **group**, and then a random reading in it. Every group has the same chance, and the bound stands for $G$ readings:

$$
\hat{\mathcal{F}} = \frac{G}{B} \sum_{n \in \mathcal{I}} g_n - \mathrm{KL} \left( q(\vect{u}) \Vert p(\vect{u}) \right)
$$ (gp-svgp-eq-groups)

Two lines change, the one that draws and the number that we give to `num_data`. In our code this is what `draw` and `TOTAL` do since the beginning.

What does it change? The map stays almost the same, and the error bar doesn't: with $N$ instead of $G$ it is on average ±0.046 °C, and with $G$ it is ±0.080 °C. We will see at the [buoys](#gp-svgp-buoys) and in the [holes](#gp-svgp-test) which one is right.

(gp-svgp-step-6)=
### Step 6: How far are we from the best answer?

Tests [A3](#gp-svgp-a3).

There are two gaps below the exact score, and they have different cures:

$$
\log p(\vect{y} \mid \gvect{\theta}) - \mathcal{F} = \underbrace{\left( \log p(\vect{y} \mid \gvect{\theta}) - \mathcal{F}^\star \right)}_{\text{too few places}} + \underbrace{\left( \mathcal{F}^\star - \mathcal{F} \right)}_{\text{too few batches}}
$$ (gp-svgp-eq-gaps)

**Too few batches.** The settings are fixed now, so there is a best summary, and [Eq. %s](#gp-svgp-eq-sums) says how to get it: one pass over all readings. For 26 minutes this is something that one can do **once**. We did it, and compared it with the average over the last 100 batches, which have only seen 100,000 readings:

| | 100 batches | All 59 million readings |
|:--|--:|--:|
| Readings | 100,000 | 59,222,335 |
| Time | 9 s | 26 min |
| Bound, in nats | −6,549 | −6,381 |
| Average error bar | ±0.076 °C | ±0.076 °C |
| The two maps differ by | 0.021 °C | |

(The bounds stand for the 45,162 groups of [Step 5](#gp-svgp-step-5), and are averages over two million random readings, the same ones for both.) So the summary from a six-hundredth of the readings is 167 nats below the best one, i.e. 0.004 nats per group. The two maps differ by a quarter of their error bar, and the error bars are the same. For our question we can stop here, and the pass over all readings was not needed.

:::{dropdown} Code: hold the settings, average, and one pass over all readings

```python
# the plain average over 100 batches, with fixed settings and places
summary = empty
for i in range(1, 101):
    summary = average(summary, theta, Z, *draw(1000), 1 / i)


# user
@jax.jit
def add(summary, theta, places, x, y, weight):
    """b + Uᵀ D⁻¹ y and B + Uᵀ D⁻¹ U, for a block of readings."""
    U = patterns(theta, places, x) * jnp.sqrt(weight)[:, None]
    return summary[0] + U.T @ (jnp.sqrt(weight) * y), summary[1] + U.T @ U


def one_pass(theta, places, block=100_000):
    noise = float(jnp.exp(theta[3]))
    # a reading has the weight 1 / (N_g σ_ε²), in the order of the groups
    weight = np.repeat(1 / members, members) / noise**2
    best = empty
    for i in range(0, len(order), block):
        pick = order[i : i + block]
        x = np.column_stack([pixel[at[pick]], day[hour[pick]]])
        y = value[pick].astype(float)
        best = add(best, theta, places, x, y, weight[i : i + block])
    return best


# this is the one that takes minutes
best = one_pass(theta, Z)
```
:::

**Too few places.** This part doesn't go away with more batches. To see it we go back to the 4,000 readings, for which we have the exact GP, and let the collapsed bound choose its settings with more and more places:

::::{figure}
:label: fig-gp-svgp-settings

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "On the left the gap to the exact score falls from 1,300 nats with 50 places to 270 with 800. On the right the settings that the bound chooses. The noise starts too large and comes down to the value of the exact GP"
}
:::

The number of places controls the error, and it also changes the settings.
::::

This is the most important warning of this page. With 50 places, the bound explains the sea with a reach of 15,000 km and calls everything else noise (0.41 °C instead of 0.23). It has a good reason. Every detail that the places can't hold is lost variance, and the bound pays a fine for it. So it prefers a prior that has no details. From 50 to 800 places the gap closes from 1,317 to 269 nats, and the settings walk towards the exact ones, but with 800 places for 4,000 readings they are still not there. The runs in [Step 4](#gp-svgp-step-4) show the same walk. So if you want to read something out of the settings (e.g. how large the eddies are), check that they stand still when you add places.

**How many places are enough?** On this page we had the exact score to compare with. Usually we don't, but on a part of the readings there is a cheap check. `prior.inducing_report(X, y, noise_var)` puts the score between two bounds, and it also gives the lost variance in units of the noise, `trace_gap`. Look at this number first. When it is well below 1, then more places change almost nothing. The upper bound is a proof, but it comes late: in a trial with 600 readings, 40 places were 16 nats below the exact score and the upper bound still 291 above it. And be careful, as the check is only about the settings that we give it. With a reach of 15,000 km, a few places are always enough.

**If you can't add places and need the error bars.** The score asks how likely the readings are for a typical field from $q$, and so it only fines the variance. We can also ask for the density of the prediction itself, $\log \mathcal{N}(y_n; \mu_n, \sigma_n^2 + \sigma_\varepsilon^2)$. Then the lost variance helps to explain the misfit at a front, and the noise doesn't have to [@jankowiak2020parametric]. This is [`svgp_predictive_objective`](xref:api#pyrox_gp.svgp_predictive_objective), with the same arguments. The error bars get better. But it's no bound any more, so it can't compare kernels, the mean can get a bit worse, and its noise is not the one of the instrument.

(gp-svgp-solved)=
### Running example: How cold, how large, how long?

We use the run with 1,000 places and shared errors.

| Setting | Symbol | First guess | Batches, 1,000 places | Exact GP, 5,000 readings | Unit |
|:--|:--|--:|--:|--:|:--|
| Size | $\sigma_f$ | 1 | 0.87 | 0.88 | °C |
| Reach | $\ell_s$ | 500 | 605 | 379 | km |
| Time | $\ell_t$ | 9 | 11.5 | 6.9 | days |
| Noise, with the small detail | $\sigma_\varepsilon$ | 0.25 | 0.27 | 0.24 | °C |

For the size of the wake we draw 200 possible seas from $q$, for 7 September and for each of the other nights together, and count the area. A possible sea has two parts: what the places know, and a random part for what they can't see ($v_*^\perp$). We need both. Without the second part the seas are too smooth, and too much alike.

::::{figure}
:label: fig-gp-svgp-result

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "Two maps for each night, the temperature and its error bar, and a curve of the area that is more than one degree colder than on 7 September. The area grows while the hurricane passes, is largest after the middle of the month and then shrinks slowly. The error bar is large under the clouds of the hurricane"
}
:::

The sea without clouds. The curve below is the area within 400 km of the track that is more than one degree colder than on 7 September, the last night before the hurricane came into the box, with 95 % of the possible maps.
::::

**What do these numbers say?** On 15 September, 0.61 million km² were more than one degree colder than before the hurricane, with 95 % of the possible maps between 0.57 and 0.65. This is a bit more than the area of France. The place that lost the most went from 29.6 to 27.0 °C in eight days. It lies about 80 km to the right of the way of the hurricane, and this is where the wake of a hurricane should be on the northern hemisphere: on this side the wind turns together with the current that it pushes, so it stirs the water more [@price1981]. We never told this to the GP. A week later, half of the area had warmed up again. The rest stayed cold until the end of our data, and a part of this may have nothing to do with Lee, because Hurricane Nigel passed the north-eastern corner of the box on 19 and 20 September.

If every pixel has its own error, then the same night has 0.62 million km², between 0.60 and 0.63. So the best guess is almost the same, and the interval is less than half as wide. On the 13th the two are further apart: 0.58 (0.55 to 0.60) against 0.53 million km² (0.48 to 0.58).

:::{dropdown} Code: the map of one night, and the area of the wake

```python
# Shapes: P = 58 × 50 squares of 40 km
east, north = np.meshgrid(-1060 + 40 * np.arange(58), -940 + 40 * np.arange(50))


# user
def night_of(n):
    """The middle of all squares, in the middle of night n: (P, 3)."""
    when = np.full(east.size, n + 0.27)
    return jnp.asarray(np.column_stack([east.ravel(), north.ravel(), when]))


# today (pyrox-gp)
sea = prior_of(theta, Z).condition(guide_of(summary))
# night 14 is 15 September: (P,), (P,)
mean, var = sea.predict(night_of(14))
print(f"{mean.min() + level:.1f} °C at the coldest place")

# 200 possible seas, on 7 and 15 September together: (2P, 3)
both = jnp.concatenate([night_of(6), night_of(14)])
q = guide_of(summary)
U = patterns(theta, Z, both)
known = U @ q.scale_tril
# V = U S_w Uᵀ, and K − U Uᵀ for what the places can't see: (2P, 2P)
V = known @ known.T + prior_of(theta, Z).kernel(both, both) - U @ U.T
root = jnp.linalg.cholesky(V + 1e-6 * jnp.eye(len(both)))
# f = U m_w + V^½ ε, (2P, 200)
noise = jax.random.normal(jax.random.key(1), (len(both), 200))
before, after = jnp.split((U @ q.mean)[:, None] + root @ noise, 2)
# in million km², here for the whole box
area = (before - after > 1.0).sum(0) * 40**2 / 1e6
print(np.percentile(area, [2.5, 50, 97.5]))
```
:::

(gp-svgp-buoys)=
### Running example: Ask the buoys

Six buoys of the {abbr}`NDBC (National Data Buoy Center)` float in this box. They measure the water a metre below the surface, also under a cloud, and the GP has never seen them.

::::{figure}
:label: fig-gp-svgp-buoys

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "buoys",
  "alt": "The temperature of the water at a buoy for the nights of September 2023, and the band of the GP. At buoy 41044 the water cools by more than a degree while the hurricane passes, under a cloud that lasts for several nights"
}
:::

The nights in grey had no clear pixel within 50 km of the buoy.
::::

| | Error, all 134 nights | Error, 16 nights under clouds | Inside two error bars, all nights |
|:--|--:|--:|--:|
| Batches, shared errors | 0.21 °C | **0.24 °C** | 99 % |
| Batches, every pixel its own error | 0.20 °C | 0.26 °C | 34 % |
| Exact GP, 5,000 readings | 0.25 °C | 0.24 °C | 99 % |
| Satellite at the buoy, straight line between the clear nights | **0.19 °C** | 0.28 °C | — |

(What a square shares is mostly a part of the real sea. So for the rows with a shared error, the error bar of the water at one place is $\sqrt{v_* + \sigma_\varepsilon^2}$. For the second row it is $\sqrt{v_*}$, because this is what the model claims there.)

With 59 million opinions, two of three nights are outside the error bars. With shared errors the bars are the other way round a bit too wide. The [holes](#gp-svgp-test) will say the same.

Look at buoy 41044. Lee passes right next to it, and from the 10th to the 12th there is no clear pixel around. The buoy goes down from 29.9 to 28.6 °C in these three nights, and the GP says 28.6 °C on the 12th. It knows this from what the satellite saw before, after, and next to the cloud.

On clear nights the GP is not the best thing to ask. There, the satellite sees the small eddy that the buoy is in, and our map with 1,000 places can't draw it ([A3](#gp-svgp-a3)).

(gp-svgp-test)=
### Running example: Twelve holes

The buoys are only six places. So we also cut holes into the data: twelve circles with a radius of 250 km, each for three nights, at random places and nights where the sky was mostly clear. All readings in them are taken away, and every method finds its settings, places and summary again without them. Then we predict the mean temperature of every square of 40 km in the holes.

| Model | Error on 4,452 hidden squares | Inside two error bars |
|:--|--:|--:|
| Straight line in time, in each square | 0.20 °C | — |
| Exact GP on 5,000 readings | 0.21 °C | 99 % |
| Batches, every pixel its own error | 0.19 °C | 46 % |
| Batches, shared errors | **0.18 °C** | 99.6 % |

::::{figure}
:label: fig-gp-svgp-hidden

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The error in each of the twelve holes for four methods"
}
:::

The typical error in each of the holes.
::::

- **More readings help, but not a lot.** Compared with the exact GP on 5,000 of them we gain 0.029 °C (0.018 to 0.042, if we draw the twelve holes again). Against the straight line in time it is only 0.008 °C (−0.021 to 0.045), so twelve holes don't settle this one.
- **The two ways to count give almost the same map.** The difference between them is 0.007 °C (−0.005 to 0.017), and this can be luck.
- **They don't give the same error bar.** If every pixel has its own error, then only 46 % of the squares are inside two error bars, where it should be 95 %. The model believes 59 million opinions, and is far too sure.
- **With shared errors the bars are too wide,** ±0.28 °C for a typical error of 0.18 °C. The mean of a square is less noisy than a single reading in it, and our model with one error per square doesn't know this. This is the better mistake of the two.

(gp-svgp-cost)=
## What it costs

| For one step of the settings | Memory | Work |
|:--|:--|:--|
| The exact GP | $N^2$ | $N^3 / 3$ |
| The collapsed bound, block by block | $M^2$, and one block | $N M^2$ |
| One batch | $M^2 + B M$ | $B M^2 + M^3$ |

::::{figure}
:label: fig-gp-svgp-cost

:::{anywidget} figures/svgp.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "The work for one step against the number of readings, on logarithmic scales. The exact GP grows with the cube of the readings, the bound with all readings in proportion to them, and the bound with one batch is a flat line"
}
:::

Counted, not timed.
::::

The number of readings is not in the last row at all. With a billion readings one step costs the same. What we pay for is $M^3$, so a batch that is smaller than $M$ doesn't make a step much cheaper, and $B = M$ is a good place to start.

| What we did, on four cores | Readings seen | Time |
|:--|--:|--:|
| One step of the training, 1,000 places | 1,000 | 0.4 s |
| 600 steps with 250, 500 and 1,000 places | 600,000 | 28 s, 74 s and 250 s |
| Average over 100 batches at the end | 100,000 | 9 s |
| One pass over everything | 59,222,335 | 26 min |

(gp-svgp-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-svgp-a1), one smooth sea | the hurricane cools the water in hours | a wake that begins a few nights too early in the map, under the clouds | a kernel that knows the wind, or a shorter time for one more field ([3.4](#gp-sums)) |
| [A2](#gp-svgp-a2), independent errors | pixels share small eddies and thin clouds | a tiny error bar that misses the buoys | count groups and not readings ([Step 5](#gp-svgp-step-5)) |
| [A3](#gp-svgp-a3), few places | the sea has details between the places | noise and reach that are both too large | more places, or neighbours for the rest ([9.7](#gp-fullscale)) |
| Random batches | the readings are read in the order of the file | a bound that goes up and down with the nights | shuffle once, or draw random indices |

(gp-svgp-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings | the exact GP, [chapter 3](#gp-ch3) |
| All readings fit into one pass of a few seconds, and the noise is Gaussian | the **collapsed bound** ([Eq. %s](#gp-svgp-eq-collapsed)). It has fewer things to find, and any optimizer works |
| So many readings that one pass hurts | **mini-batches**, with the average of [Step 3](#gp-svgp-step-3) |
| Counts, yes or no, bad outliers | mini-batches too, because then there is no collapsed bound at all. `ConjugateVI` does the average of Step 3 for any likelihood, see [11.5](#gp-vi) |
| A field with much more detail than a few thousand places can hold | [neighbours](#gp-vecchia), or [both](#gp-fullscale) |
| Readings that come in one after the other, for ever | [a filter](#gp-stream) |

(gp-svgp-reference)=
## Words and symbols

:::{glossary}
Lost variance
: The part of the variance of the field that the inducing places can't see.

Uncollapsed bound
: A bound on the score that still has the summary $q(\vect{u})$ in it. It is a sum over the readings.

Collapsed bound
: The same bound with the best summary put in. It needs all readings at once.

Stochastic variational inference
: Climbing a bound with random parts of the data. For the summary, this is a running average.

Natural gradient
: The steepest direction if a step is measured by how much the distribution changes, and not its numbers.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$ | readings, inducing places | — | — |
| $B$, $\mathcal{I}$ | size of a batch, and its readings | — | — |
| $G$, $N_g$ | groups that share an error, and the readings in one of them | — | — |
| $y_n$, $\vect{y}$ | reading around the mean, all of them | $\mathbb{R}$, $\mathbb{R}^{N}$ | °C |
| $\vect{x}_n = (\vect{s}_n, t_n)$, $\mat{X}$ | place and time of a reading, all of them | $\mathbb{R}^{3}$, $\mathbb{R}^{N \times 3}$ | km, days |
| $\mat{Z}$, $\vect{u} = f(\mat{Z})$ | inducing places, and the field there | $\mathbb{R}^{M \times 3}$, $\mathbb{R}^{M}$ | km and days, °C |
| $\mat{K}_{ZZ}$, $\mat{L}_{ZZ}$ | their covariance and its factor | $\mathbb{R}^{M \times M}$ | °C², °C |
| $\mat{U}$, $\gvect{\phi}_n$ | patterns at all readings, and at one | $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M}$ | °C |
| $q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})$ | the summary | $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | °C, °C² |
| $\vect{w}$, $\vect{m}_w$, $\mat{S}_w$ | the same without units, $\vect{u} = \mat{L}_{ZZ} \vect{w}$ | $\mathbb{R}^{M}$, $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | — |
| $\mat{B}$, $\vect{b}$ | the summary as its two sums | $\mathbb{R}^{M \times M}$, $\mathbb{R}^{M}$ | — |
| $\mu_n$, $v_n$, $v_n^\perp$ | mean, variance and lost variance at a reading | $\mathbb{R}$ | °C, °C², °C² |
| $g_n$ | what one reading adds to the bound | $\mathbb{R}$ | nats |
| $\mathcal{F}$, $\hat{\mathcal{F}}$, $\mathcal{F}^\star$ | the bound, its guess from one batch, the collapsed one | $\mathbb{R}$ | nats |
| $\rho$ | size of a step of the summary | $\mathbb{R}$ | — |
| $\sigma_f$, $\ell_s$, $\ell_t$, $\sigma_\varepsilon$ | settings $\gvect{\theta}$ | $\mathbb{R}^{4}$ | °C, km, days, °C |
:::

@salimbeni2018 show what the natural gradient does for other likelihoods, where it isn't a plain average any more, and how to choose its step.
