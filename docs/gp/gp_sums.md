---
title: "3.4 · Trend + season + space"
subtitle: "Gaussian processes · the moment form, composed"
short_title: "Trend + season + space"
description: "Forty-three years of sea-surface temperature in the Mediterranean as a sum of Gaussian processes: a slow trend, a season and the weather, solved exactly as a sum of two Kronecker products and then read one part at a time."
label: "gp-sums"
date: "2026-12-24"
keywords: ["Gaussian processes", "additive models", "Kronecker", "trend", "season", "Mediterranean", "pyrox"]
---

+++ {"part": "abstract"}

A thermometer gives us one number, and in this number are the slow warming, the time of the year and the weather of that month. If we give each of them its own Gaussian process and add them up, then we can take the sum apart again, with an error bar on every part. On a map with a value for every month the solve stays exact, because three parts fit in **two** Kronecker products.

+++

(gp-sums-problem)=
## The problem

In [3.3](#gp-grid) the covariance of a full grid was one Kronecker product, and two small eigendecompositions solved it. One product means one story: a single memory in time and a single width in space. But a real record of the ocean almost never has a single story. It has a part that changes over decades, a part that comes back every year, and a part that is gone after a few months.

### Running example: How warm was that August?

The Mediterranean is a small and nearly closed sea, and it warms faster than most of the ocean. Every few summers there is also a marine heatwave, and then the same question is in the news: is this climate change, or is it just a hot summer? For one month and one place, we would like to answer it with three numbers which add up to what the satellite saw.

The data are the monthly means of NOAA's daily temperature maps [@huang2021], from January 1982 to December 2024, averaged to boxes of one degree. NOAA already fills the gaps, so every box has a value in every month. The shape of the sea does not matter here. We need every **month** at every **place**, and the places can lie wherever they want.

::::{figure}
:label: fig-gp-sums-start

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "A map of the Mediterranean in coarse boxes, coloured by temperature, and below it the monthly temperature of one box from 1982 to 2024, which goes up and down every year and drifts upwards"
}
:::

Drag the month and the whole sea warms and cools. Tap a box to see its 43 years below.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Months, 1982 to 2024 | $N_t$ | 516 | — |
| Places, sea boxes of 1° | $N_s$ | 270 | — |
| Readings | $N = N_t N_s$ | 139,320 | — |
| Coldest and warmest reading | | 8.4 and 30.3 | °C |
| From the coldest to the warmest calendar month, mean over the boxes | | 10.9 | °C |

So the season is by far the largest signal, and the warming that we are looking for is ten times smaller.

::::{dropdown} Code: download 43 years and make the boxes

This reads the small part that we need of 15,706 daily maps. It took us three minutes with 48 downloads at a time.

```python
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numcodecs
import numpy as np
import pandas as pd

NOAA = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com"
NOAA += "/data/v2.1/avhrr-zarr"
MONTHS = pd.period_range("1982-01", "2024-12", freq="M")


# user
def read(address: str) -> bytes:
    for _ in range(5):
        try:
            with urllib.request.urlopen(address, timeout=60) as answer:
                return answer.read()
        except urllib.error.HTTPError:
            raise
        except Exception as problem:
            last = problem
    raise last


# user
# one day: temperature (°C) from 6° W to 37° E and 30 to 45° N, NaN on land
# (60, 172)
def one_day(day: pd.Timestamp) -> np.ndarray:
    name = f"{NOAA}/{day:%Y/%m}/oisst-avhrr-v02r01.{day:%Y%m%d}.zarr/sst"
    about = json.loads(read(f"{name}/.zarray"))
    codec = numcodecs.get_codec(about["compressor"])
    # a chunk is 45° wide: the last one before Greenwich, and the first after
    west, east = (
        np.frombuffer(codec.decode(read(f"{name}/0.0.2.{i}")), about["dtype"])
        for i in (7, 0)
    )
    west, east = west.reshape(180, 180), east.reshape(180, 180)
    cells = np.hstack([west[120:, 156:], east[120:, :148]])
    return np.where(cells == about["fill_value"], np.nan, 0.01 * cells)


# user
# the mean of a month; the archive lacks two days of the 43 years
def one_month(month: pd.Period) -> np.ndarray:
    maps = []
    for day in pd.date_range(month.start_time, month.end_time, freq="D"):
        try:
            maps.append(one_day(day))
        except urllib.error.HTTPError as problem:
            if problem.code != 404:
                raise
    return np.mean(maps, axis=0)


# 15,706 days, about 40 KB each
with ThreadPoolExecutor(48) as pool:
    cells = np.stack(list(pool.map(one_month, MONTHS)))
```

```python
# sixteen cells make a box of one degree; keep it if half of them are sea
sixteen = cells.reshape(516, 15, 4, 43, 4).swapaxes(2, 3).reshape(516, 15, 43, 16)
wet = np.isfinite(sixteen).all(axis=0)
lon, lat = np.meshgrid(np.arange(-6, 37) + 0.5, np.arange(30, 45) + 0.5)
atlantic = (lon < -5) | ((lon < 0) & (lat > 42))
black_sea = (lon > 26.9) & (lat > 40)
red_sea = (lon > 32) & (lat < 31)
keep = (wet.sum(axis=-1) >= 8) & ~(atlantic | black_sea | red_sea)

lon, lat, wet = lon[keep], lat[keep], wet[keep]
# (N_t, N_s) = (516, 270)
readings = np.where(wet, sixteen[:, keep], 0).sum(axis=-1) / wet.sum(axis=-1)
```
::::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{s}$, $t$ | place and month | $\mathbb{R}^{2}$, $\mathbb{R}$ | km, years |
| $y(\vect{s}, t)$, $\mat{Y}$ | temperature minus the mean of its box, and all of them as a table | $\mathbb{R}$, $\mathbb{R}^{N_t \times N_s}$ | °C |
| $f_\text{trend}$, $f_\text{season}$, $f_\text{weather}$ | the three parts | $\mathbb{R}$ | °C |
| $\sigma_\text{trend}$, $\sigma_\text{season}$ | sizes of the two slow parts | $\mathbb{R}_{>0}$ | °C |
| $\tau_\text{trend}$, $\tau_\text{season}$, $\tau_\text{weather}$ | the three memories | $\mathbb{R}_{>0}$ | years |
| $\ell_\text{season}$, $c$ | how smooth the season is within a year, and the mean of its kernel over a year | $\mathbb{R}_{>0}$ | — |
| $\sigma_\text{local}$, $\ell_\text{local}$ | what one place adds to the whole sea in the slow parts, and how wide that is | $\mathbb{R}_{>0}$ | —, km |
| $\sigma_\text{wide}$, $\ell_\text{wide}$, $\sigma_\text{narrow}$, $\ell_\text{narrow}$ | sizes and widths of the two kinds of weather | $\mathbb{R}_{>0}$ | °C, km |
| $\sigma_\varepsilon$ | size of the error | $\mathbb{R}_{>0}$ | °C |
| $\mat{K}_\text{trend}$, $\mat{K}_\text{season}$, $\mat{K}_\text{fast}$ | covariances between months | $\mathbb{R}^{N_t \times N_t}$ | °C² (the last: —) |
| $\mat{S}_\text{slow}$, $\mat{S}_\text{weather}$, $\mat{S}_\text{fast}$ | covariances between places (the last: with the error) | $\mathbb{R}^{N_s \times N_s}$ | —, °C², °C² |
| $\mat{A}$ | covariance of all readings, with noise | $\mathbb{R}^{N \times N}$ | °C² |
| $\mat{W}_t$, $\mat{W}_s$ | the patterns in time and in space ([Step 3](#gp-sums-step-3)) | $\mathbb{R}^{N_t \times N_t}$, $\mathbb{R}^{N_s \times N_s}$ | —, 1/°C |
| $\gvect{\gamma}_t$, $\gvect{\gamma}_s$ | how slow each pattern is | $\mathbb{R}^{N_t}$, $\mathbb{R}^{N_s}$ | °C², 1/°C² |
| $\mat{V}$ | the weights $\mat{A}^{-1} \mathrm{vec}(\mat{Y})$, as a table | $\mathbb{R}^{N_t \times N_s}$ | 1/°C |
| $\beta$, $\sigma_\beta$ | slope of the straight line in [Step 8](#gp-sums-step-8), and its size before the data | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C per year |

$\mathrm{vec}(\mat{Y})$ puts the rows of $\mat{Y}$ one after the other, so all places of the first month come first.
:::

(gp-sums-idea)=
## The idea

**ELI5: three people singing.** You hear a choir of three through a wall. You only get the sum of the voices, and still you can follow each one, because the first holds a long note, the second repeats a melody and the third hums whatever comes to mind. You never hear them alone. What helps you is that you know **how each of them behaves**. And if two of them hold the same long note, no trick in the world will separate them.

In our case the behaviour is the kernel. The trend remembers for years, the season looks the same after twelve months, and the weather forgets within a month or two.

:::{prf:algorithm} Take a sum apart
:label: gp-sums-alg

**Input:** a table $\mat{Y}$ of months by places, and one kernel for each part.

1. Write the readings as a sum of parts and add their kernels ([Step 1](#gp-sums-step-1)).
2. Group the parts into two Kronecker products, a slow one and a fast one ([Step 2](#gp-sums-step-2)).
3. Find the patterns that are independent under both ([Step 3](#gp-sums-step-3)), and divide each by one number ([Step 4](#gp-sums-step-4)). This gives the weights $\mat{V}$ and the score.
4. Multiply $\mat{V}$ with the kernel of one part to read that part ([Step 5](#gp-sums-step-5)).
5. Before you believe a part, look at what it could trade with the others ([Step 6](#gp-sums-step-6)).

**Output:** one map per month for every part, with error bars. The parts add up to the readings.
:::

(gp-sums-build)=
## Build the sum

:::{prf:assumption} Three independent parts
:label: gp-sums-a1
:enumerator: A1

Let's assume that the temperature (minus the mean of each box) is a sum of three Gaussian processes that know nothing about each other, plus a small independent error with variance $\sigma_\varepsilon^2$:

$$
y(\vect{s}, t) = f_\text{trend}(\vect{s}, t) + f_\text{season}(\vect{s}, t) + f_\text{weather}(\vect{s}, t) + \varepsilon
$$ (gp-sums-eq-sum)
:::

:::{aside}
**A1 breaks** if the parts act on each other. When summers warm faster than winters, the trend changes the season. The slow memory $\tau_\text{season}$ below can follow some of this, but the model doesn't know the reason.
:::

(gp-sums-step-1)=
### Step 1: Adding functions adds their kernels

Uses [A1](#gp-sums-a1).

The covariance of a sum of independent things is the sum of their covariances, so all the cross terms are zero and we have one kernel again:

$$
k = k_\text{trend} + k_\text{season} + k_\text{weather}
$$ (gp-sums-eq-kernels)

This is the oldest trick for building kernels, and the best known example is the CO₂ record of Mauna Loa [@rasmussen2006]. Each part is a memory in time multiplied by a map in space. With $\Delta t$ for the time between two months, the three memories are:

$$
k_\text{trend}(\Delta t) = \sigma_\text{trend}^2 \exp\left( -\frac{\Delta t^2}{2 \tau_\text{trend}^2} \right)
$$ (gp-sums-eq-trend)

$$
k_\text{season}(\Delta t) = \sigma_\text{season}^2 \frac{\exp\left( (\cos(2\pi \Delta t) - 1) / \ell_\text{season}^2 \right) - c}{1 - c} \exp\left( -\frac{\Delta t^2}{2 \tau_\text{season}^2} \right)
$$ (gp-sums-eq-season)

$$
k_\text{fast}(\Delta t) = \exp\left( -\frac{\vert \Delta t \vert}{\tau_\text{weather}} \right)
$$ (gp-sums-eq-fast)

where $\Delta t$ is in years. The season has two factors. The fraction repeats every year, and the last factor lets the shape of the year change slowly, so that the summers of the 2020s don't have to look like those of the 1980s.

With $c = 0$ the fraction is the periodic kernel from the textbooks. We take away its mean over a year, $c = \exp(-1/\ell_\text{season}^2) I_0(1/\ell_\text{season}^2)$ with the Bessel function $I_0$, so that a season can move heat from winter to summer but cannot make a whole year warmer. This looks like a detail, but in [Step 6](#gp-sums-step-6) the answer depends on it.

::::{figure}
:label: fig-gp-sums-build

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "build",
  "alt": "Three curves over twenty years: a slow trend, a season that repeats and a rough weather curve. Below them is their sum, and next to it the covariance between months, with a broad band, stripes every twelve months and a thin diagonal"
}
:::

Switch a part off and see what goes missing, on the left in the curve and on the right in the covariance between months. The season is the stripes, the weather is the thin line on the diagonal, and the trend is a broad and weak band that you only see when the season is off. The curves are draws from the kernels with the settings of [Step 4](#gp-sums-step-4), before they have seen any reading.
::::

(gp-sums-step-2)=
### Step 2: Three parts, two products

:::{prf:assumption} The slow parts share a map
:label: gp-sums-a2
:enumerator: A2

The trend and the season have the same map between places. The weather has its own, and the error of the readings lasts as long as the weather does.
:::

:::{aside}
**A2 breaks** when the trend is more even (or more local) than the season, which depends on the depth of the water and the coast. Then there are three products and [Step 3](#gp-sums-step-3) no longer works. See [the last table](#gp-sums-which).
:::

On a full grid every part is a Kronecker product, a table between months times a table between places. With the noise that would be four products, and for more than two there is no closed form. But with [A2](#gp-sums-a2) we can take the common map out of the bracket, just like with ordinary numbers:

$$
\mat{K}_\text{trend} \otimes \mat{S}_\text{slow} + \mat{K}_\text{season} \otimes \mat{S}_\text{slow} = (\mat{K}_\text{trend} + \mat{K}_\text{season}) \otimes \mat{S}_\text{slow}
$$ (gp-sums-eq-bracket)

The weather and the noise go together in the same way. The noise only adds to the diagonal of the map, $\mat{S}_\text{fast} = \mat{S}_\text{weather} + \sigma_\varepsilon^2 \mat{I}$. So we will have:

$$
\mat{A} = \mat{K}_\text{slow} \otimes \mat{S}_\text{slow} + \mat{K}_\text{fast} \otimes \mat{S}_\text{fast}
$$ (gp-sums-eq-two)

where $\mat{K}_\text{slow} = \mat{K}_\text{trend} + \mat{K}_\text{season} \in \mathbb{R}^{N_t \times N_t}$ and $\mat{S}_\text{slow} \in \mathbb{R}^{N_s \times N_s}$. You can add as many parts as you like (an El Niño, an eleven-year cycle), as long as each of them uses one of the two maps.

The maps can be sums too, and this costs nothing. For the slow parts we take the whole sea together plus what each place does on its own, and for the weather a wide and a narrow kind:

$$
\mat{S}_\text{slow} = \vect{1} \vect{1}^\top + \sigma_\text{local}^2 \mat{M}(\ell_\text{local})
$$

$$
\mat{S}_\text{weather} = \sigma_\text{wide}^2 \mat{M}(\ell_\text{wide}) + \sigma_\text{narrow}^2 \mat{M}(\ell_\text{narrow})
$$ (gp-sums-eq-maps)

where $\mat{M}(\ell) \in \mathbb{R}^{N_s \times N_s}$ is a Matérn-3/2 kernel of the distances with variance one, and $\vect{1} \in \mathbb{R}^{N_s}$ holds only ones. The first term matters. Without it, a warming of the whole sea would look to the model like a lot of places that warm by coincidence.

As one table, $\mat{A}$ has 139,320 rows. This is 155 GB, and we would need it only to factor it once and throw it away.

::::{dropdown} Code: three memories and two maps

```python
import jax
import jax.numpy as jnp
import kernellib as kl
from jax.scipy.special import i0e

jax.config.update("jax_enable_x64", True)

t = 1982 + (jnp.arange(516) + 0.5) / 12
# months between two rows, in years
# (N_t, N_t)
lag = jnp.abs(t[:, None] - t)
# places on a sphere of the size of the Earth, km
# (N_s, 3)
a, b = np.radians(lon), np.radians(lat)
P = 6371 * np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], axis=1)
P = jnp.asarray(P)

START = {
    "trend": 0.5, "trend_years": 10.0,
    "season": 3.0, "season_smooth": 1.0, "season_years": 50.0,
    "local": 0.2, "local_km": 500.0,
    "wide": 0.5, "wide_km": 1000.0,
    "narrow": 0.25, "narrow_km": 150.0,
    "weather_years": 0.12, "noise": 0.05,
}  # fmt: skip


# user
# the three memories
def in_time(s):
    K_trend = s["trend"] ** 2 * jnp.exp(-(lag**2) / (2 * s["trend_years"] ** 2))
    sharp = s["season_smooth"] ** -2
    # the mean of the first factor over a year
    c = i0e(sharp)
    year = (jnp.exp(sharp * (jnp.cos(2 * jnp.pi * lag) - 1)) - c) / (1 - c)
    slowly = jnp.exp(-(lag**2) / (2 * s["season_years"] ** 2))
    K_season = s["season"] ** 2 * year * slowly
    return K_trend, K_season, jnp.exp(-lag / s["weather_years"])


# user
# the two maps
def in_space(s):
    def matern(size, width):
        return kl.Matern(nu=1.5, variance=size**2, lengthscale=width)(P, P)

    S_slow = 1 + matern(s["local"], s["local_km"])
    S_weather = matern(s["wide"], s["wide_km"]) + matern(s["narrow"], s["narrow_km"])
    return S_slow, S_weather
```
::::

(gp-sums-solve)=
## Solve it with two small problems

(gp-sums-step-3)=
### Step 3: Patterns that are independent twice

Uses [A2](#gp-sums-a2).

For one Kronecker product plus white noise, [3.3](#gp-grid) rotates into the eigenvectors, and white noise doesn't care about a rotation. Our second product is not white, so we first make it white. In time, we factor $\mat{K}_\text{fast} = \mat{L}_t \mat{L}_t^\top$ and look at the slow table in these new units:

$$
\mat{L}_t^{-1} \mat{K}_\text{slow} \mat{L}_t^{-\top} = \mat{Q}_t \mathrm{diag}(\gvect{\gamma}_t) \mat{Q}_t^\top
$$ (gp-sums-eq-whiten)

With $\mat{W}_t = \mat{L}_t^{-\top} \mat{Q}_t \in \mathbb{R}^{N_t \times N_t}$, both tables become diagonal at once:

$$
\mat{W}_t^\top \mat{K}_\text{fast} \mat{W}_t = \mat{I}
$$

$$
\mat{W}_t^\top \mat{K}_\text{slow} \mat{W}_t = \mathrm{diag}(\gvect{\gamma}_t)
$$ (gp-sums-eq-both)

We do the same in space for $\mat{W}_s$ and $\gvect{\gamma}_s$. Then the large table is diagonal as well [@rakitsch2013]:

$$
(\mat{W}_t \otimes \mat{W}_s)^\top \mat{A} (\mat{W}_t \otimes \mat{W}_s) = \mathrm{diag}(\gvect{\gamma}_t \otimes \gvect{\gamma}_s + 1)
$$ (gp-sums-eq-diagonal)

Intuitively, a column of $\mat{W}_t$ is a pattern in time and a column of $\mat{W}_s$ is a map. For each pair of them, $\gamma_{t,i} \gamma_{s,j}$ says how much more of it is slow (trend or season) than fast (weather or noise). The 1 is the fast part, since we made that our unit.

::::{figure}
:label: fig-gp-sums-diagonal

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "diagonal",
  "alt": "A toy covariance of twelve months by five places as a picture of sixty by sixty cells. In three steps it goes from blocks everywhere, to the whitened matrix, to a single diagonal line"
}
:::

[Equation %s](#gp-sums-eq-diagonal) on a toy with 12 months and 5 places, so $\mat{A}$ is 60 × 60. Go through the three steps from left to right. (The settings are invented but the algebra is not: these matrices were computed.)
::::

(gp-sums-step-4)=
### Step 4: Divide, and rotate back

Uses [A1](#gp-sums-a1) and [A2](#gp-sums-a2).

To solve with a diagonal matrix is to divide. So the weights are three small operations on the table $\mat{Y}$, and $\mat{A}$ is never built:

$$
\mat{V} = \mat{W}_t \left( \frac{\mat{W}_t^\top \mat{Y} \mat{W}_s}{\gvect{\gamma}_t \gvect{\gamma}_s^\top + 1} \right) \mat{W}_s^\top
$$ (gp-sums-eq-weights)

where the fraction divides entry by entry. The score needs the determinant, and we already have everything for it:

$$
\log \vert \mat{A} \vert = \sum_{i,j} \log(\gamma_{t,i} \gamma_{s,j} + 1) + N_s \log \vert \mat{K}_\text{fast} \vert + N_t \log \vert \mat{S}_\text{fast} \vert
$$ (gp-sums-eq-logdet)

$$
\log p(\mat{Y}) = -\frac{1}{2} \sum_{i,j} Y_{ij} V_{ij} - \frac{1}{2} \log \vert \mat{A} \vert - \frac{N}{2} \log 2\pi
$$ (gp-sums-eq-score)

| | One big table | Two small ones |
|:--|--:|--:|
| Storage | $N^2$, 155 GB | $2 (N_t^2 + N_s^2)$, 5 MB |
| Work for one score | $N^3 / 3$, about $9 \times 10^{14}$ | about $10 (N_t^3 + N_s^3)$, about $2 \times 10^{9}$ |
| Measured on one core | does not fit | 0.4 s, with the gradient |

Both columns give the same answer. Nothing was approximated here, and that is why this trick is in Part I and not in Part II.

::::{dropdown} Code: two products in, weights and score out

gaussx sees that there are two Kronecker terms and does Steps 3 and 4 on its own.

```python
import gaussx_linalg as gl
import lineax as lx


# user
# a symmetric table with a promise that it is a covariance
def psd(table):
    return lx.MatrixLinearOperator(table, lx.positive_semidefinite_tag)


# today (gaussx)
def solve(s, Y):
    N_t, N_s = Y.shape
    K_trend, K_season, K_fast = in_time(s)
    S_slow, S_weather = in_space(s)
    # A = K_slow ⊗ S_slow + K_fast ⊗ S_fast
    # (N_t N_s, N_t N_s), never built
    A = gl.SumOfKroneckers(
        gl.Kronecker(psd(K_trend + K_season), psd(S_slow)),
        gl.Kronecker(psd(K_fast), psd(S_weather + s["noise"] ** 2 * jnp.eye(N_s))),
    )
    # vec(V) = A⁻¹ vec(Y)
    # (N_t, N_s)
    V = gl.solve(A, Y.ravel()).reshape(N_t, N_s)
    # log p(Y)
    score = -0.5 * (jnp.vdot(Y, V) + gl.logdet(A) + Y.size * jnp.log(2 * jnp.pi))
    return score, V
```
::::

**The settings.** We have 13 of them, and we take the ones with the highest score (plus a weak prior that keeps each within a factor of $e$ or so of a first guess). This took 105 scores and 31 seconds on one core.

| Part | Size | Memory | Width of its map |
|:--|--:|--:|--:|
| Trend | 0.38 °C | 3.1 years | the whole sea, and 0.26 of it local within 260 km |
| Season | 1.83 °C, smoothness 1.01 | 81 years | the same map |
| Weather, wide | 0.56 °C | 1.2 months | 875 km |
| Weather, narrow | 0.24 °C | the same | 125 km |
| Error | 0.009 °C | the same | none |

Two of these numbers tell us something. The error is almost zero, because NOAA's maps are already smooth. And the trend forgets in **three years**. So our "trend" is not a climate trend in the sense of a straight line, but the slow level of the sea, which rises and also wanders. This will come back in [Step 8](#gp-sums-step-8).

::::{dropdown} Code: fit the 13 settings

```python
from scipy.optimize import minimize

Y = jnp.asarray(readings - readings.mean(axis=0))
names = list(START)
start = np.log([START[name] for name in names])


# the score, and a weak prior: each setting is within a factor of e or so of its start
@jax.jit
@jax.value_and_grad
def loss(x):
    s = dict(zip(names, jnp.exp(x), strict=True))
    return -solve(s, Y)[0] + 0.5 * jnp.sum((x - start) ** 2)


found = minimize(
    loss, start, jac=True, method="L-BFGS-B", bounds=[(x - 3, x + 3) for x in start]
)
s = dict(zip(names, np.exp(found.x), strict=True))
```
::::

:::{dropdown} Numerics: the gradient of the score

To fit the settings we need the derivative of the score with respect to each setting $\theta$:

$$
\frac{\partial \log p(\mat{Y})}{\partial \theta} = \frac{1}{2} \vect{v}^\top \frac{\partial \mat{A}}{\partial \theta} \vect{v} - \frac{1}{2} \mathrm{tr}\left( \mat{A}^{-1} \frac{\partial \mat{A}}{\partial \theta} \right)
$$ (gp-sums-eq-gradient)

where $\vect{v} = \mathrm{vec}(\mat{V})$. There is no derivative of an eigenvector in it. This is good to know, since automatic differentiation of an eigendecomposition divides by differences of eigenvalues, and a smooth trend has hundreds of eigenvalues that are nearly the same. So we compared the two on all 139,320 readings, at the first guess and at the fitted settings. The gradient that JAX takes through gaussx and [Equation %s](#gp-sums-eq-gradient) agree in every digit that we printed (four after the point), for all 13 settings. On your own kernels, compare the gradient once with a finite difference before you start a fit.
:::

(gp-sums-read)=
## Read one part

(gp-sums-step-5)=
### Step 5: One solve, all the parts

Uses [A1](#gp-sums-a1).

Each part and the readings are jointly Gaussian, and the covariance between $f_\text{trend}$ and $\mat{Y}$ is only the kernel of the trend, since the other parts are independent of it. So we condition as always, with the same weights for every part:

$$
\mathbb{E}[\mat{F}_\text{trend} \mid \mat{Y}] = \mat{K}_\text{trend} \mat{V} \mat{S}_\text{slow}
$$

$$
\mathbb{E}[\mat{F}_\text{season} \mid \mat{Y}] = \mat{K}_\text{season} \mat{V} \mat{S}_\text{slow}
$$

$$
\mathbb{E}[\mat{F}_\text{weather} \mid \mat{Y}] = \mat{K}_\text{fast} \mat{V} \mat{S}_\text{weather}
$$ (gp-sums-eq-parts)

where $\mat{F}_\text{trend} \in \mathbb{R}^{N_t \times N_s}$ is the trend at every month and place. What is left is the estimated error, $\sigma_\varepsilon^2 \mat{K}_\text{fast} \mat{V}$. If you add up all four, you get $\mat{A}$ times its own inverse times the data, and this is $\mat{Y}$ again, to the last digit. So no warming gets lost on the way and none is counted twice.

::::{figure}
:label: fig-gp-sums-split

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "The temperature of one place from 2000 to 2024, and below it the trend, the season and the weather with their error bands. A chosen month is written out as a sum of its parts"
}
:::

Pick a place and a month, and the temperature is written out as a sum. The bands are two standard deviations. "Five draws" shows five versions of the parts that explain the readings equally well.
::::

So this is our answer to the question in the news, for two hot Augusts. Both were about 3.2 °C warmer than the mean August of these 43 years at their place, and they were not the same thing at all:

| °C above the mean August | Gulf of Lion, 2003 | Northern Adriatic, 2024 |
|:--|--:|--:|
| Trend | 0.06 | 1.05 |
| Season that has changed | 0.02 | 0.09 |
| Weather | 3.13 | 2.17 |
| **What the satellite saw** | **3.21** | **3.32** |

The first one was a hot summer and nothing else. In the second one, a third of the heat was already there before the summer began. (The standard deviation of each part is 0.1 to 0.2 °C.) Keep in mind that this splits the heat by **how long it lasts**. The model has never heard of greenhouse gases, so the trend is not yet a cause.

::::{dropdown} Code: read the parts

```python
_, V = solve(s, Y)
K_trend, K_season, K_fast = in_time(s)
S_slow, S_weather = in_space(s)
# (N_t, N_s) each
trend = K_trend @ V @ S_slow
season = K_season @ V @ S_slow
weather = K_fast @ V @ S_weather
error = s["noise"] ** 2 * K_fast @ V
# the parts add up to the readings
print(jnp.abs(trend + season + weather + error - Y).max())
```

This code uses the two products. Without a full grid, `GPPrior(trend + season + weather, X).condition(y, noise)` does the same: `predict_component(X_star, 0)` reads the trend, and `predict_components(X_star, cov=True)` reads all the parts and what they trade with each other in the next step ([`ConditionedGP`](xref:api#pyrox_gp.ConditionedGP)).
::::

(gp-sums-step-6)=
### Step 6: The parts know less than the sum

Uses [A1](#gp-sums-a1).

The parts were independent before we saw the data. Afterwards they are not, because we only know what they add up to. In the notation of one long vector, with $\mat{C}_i \in \mathbb{R}^{N \times N}$ for the prior covariance of part $i$ (so $\mat{C}_\text{trend} = \mat{K}_\text{trend} \otimes \mat{S}_\text{slow}$):

$$
\mathrm{Cov}[\vect{f}_i, \vect{f}_i \mid \vect{y}] = \mat{C}_i - \mat{C}_i \mat{A}^{-1} \mat{C}_i
$$

$$
\mathrm{Cov}[\vect{f}_i, \vect{f}_j \mid \vect{y}] = -\mat{C}_i \mat{A}^{-1} \mat{C}_j
$$ (gp-sums-eq-trade)

for $i \ne j$. Look at the minus sign. If the trend was a bit higher in 2003, then the weather must have been a bit lower, since the thermometer hasn't changed. Therefore the error bars of the parts can be wide while that of their sum is close to zero, and **you cannot add their variances** as if they were independent. This is also a good test of a model: two parts with wide bands and a strong negative covariance are two names for the same thing.

We ran into this ourselves. With the season kernel from the textbooks ($c = 0$ in [Equation %s](#gp-sums-eq-season)), the warming nearly disappeared from the trend. This kernel is never negative, so all months of the year have something in common, namely the mean of the year. With a memory of 75 years this mean moves slowly, and that is a trend with another name.

::::{figure}
:label: fig-gp-sums-leak

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "leak",
  "alt": "The yearly mean of the trend and of the season over the whole sea, 1982 to 2024. With the usual season kernel the season rises in a straight line and the trend stays nearly flat, both with wide bands. Without the yearly mean the season is zero and the trend rises by more than one degree with a narrow band"
}
:::

The mean of each year, over the whole sea. Switch between the two kernels. The sum of the two lines is nearly the same in both, but only one of them says where the warming is.
::::

| Fitted model | Score, compared with ours | Warming in the trend, °C |
|:--|--:|--:|
| **Ours** | 0 | 1.12 ± 0.07 |
| The season keeps its yearly mean | −500 | 0.35 ± 0.31 |
| Weather of one width | −3,420 | 1.15 ± 0.04 |
| A fourth part for spells of a few years, and a trend that remembers for 30 | −1 | 0.00 ± 0.02 |

(The warming is explained in [Step 7](#gp-sums-step-7).) The last row is the uncomfortable one. We offered the model a slow trend and separate spells of a few years, and the spells took everything while the score stayed the same. So these data cannot tell the two apart, at least not with a map that both have to share, and we keep only one of them. A part is only as good as the difference between its kernel and the others.

:::{dropdown} The error bar of one part, without the big table

The diagonal of [Equation %s](#gp-sums-eq-trade) comes from the same patterns as before. For month $n$ and place $m$:

$$
\mathbb{V}[f_\text{trend} \mid \mat{Y}]_{nm} = (\mat{K}_\text{trend})_{nn} (\mat{S}_\text{slow})_{mm} - \sum_{i,j} \frac{(\mat{K}_\text{trend} \mat{W}_t)_{ni}^2 (\mat{S}_\text{slow} \mat{W}_s)_{mj}^2}{\gamma_{t,i} \gamma_{s,j} + 1}
$$ (gp-sums-eq-variance)

These are again two products with small tables.
:::

(gp-sums-step-7)=
### Step 7: Ask for the warming and not for the trend

Uses [A1](#gp-sums-a1) and [A2](#gp-sums-a2).

The height of the trend in one year is not very interesting, because we have subtracted a mean and could have chosen another one. What we want is a **difference**, and a difference is a linear observation as in [3.2](#gp-linear). With $\vect{c} \in \mathbb{R}^{N_t}$, which is $1/120$ in the months of the last ten years, $-1/120$ in those of the first ten and zero elsewhere, the warming at all places is

$$
\mathbb{E}[\mat{F}_\text{trend}^\top \vect{c} \mid \mat{Y}] = \mat{S}_\text{slow} \mat{V}^\top \mat{K}_\text{trend} \vect{c}
$$ (gp-sums-eq-warming)

and in [Equation %s](#gp-sums-eq-variance) we only have to put $\vect{c}^\top \mat{K}_\text{trend}$ in place of one row of $\mat{K}_\text{trend}$ (and $\vect{c}^\top \mat{K}_\text{trend} \vect{c}$ for its diagonal).

::::{figure}
:label: fig-gp-sums-map

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "warming",
  "alt": "A map of the Mediterranean with the warming in every box, the last ten years minus the first ten. It can be switched between the sum of Gaussian processes, straight lines through each box, and the error bars of both"
}
:::

The mean of 2015 to 2024 minus the mean of 1982 to 1991. The usual way of the second button is explained below.
::::

The whole sea has warmed by **1.12 ± 0.07 °C** between these two decades, and the boxes by 0.89 to 1.36 °C. The sea west of Corsica has warmed the most and the sea south-east of Sicily the least.

::::{dropdown} Code: the warming and its error bar

```python
# the last ten years minus the first ten
# c: (N_t,)
c = np.zeros(516)
c[:120], c[-120:] = -1 / 120, 1 / 120
warming = c @ trend


# user
# W and γ of Step 3: Wᵀ fast W = I and Wᵀ slow W = diag(γ)
def patterns(slow, fast):
    L = jnp.linalg.cholesky(fast)
    half = jax.scipy.linalg.solve_triangular(L, slow, lower=True)
    white = jax.scipy.linalg.solve_triangular(L, half.T, lower=True)
    gamma, Q = jnp.linalg.eigh(white)
    return jax.scipy.linalg.solve_triangular(L.T, Q, lower=False), gamma


W_t, gamma_t = patterns(K_trend + K_season, K_fast)
W_s, gamma_s = patterns(S_slow, S_weather + s["noise"] ** 2 * jnp.eye(270))
row = c @ K_trend
known = (row @ W_t) ** 2 @ (1 / (jnp.outer(gamma_t, gamma_s) + 1))
error_bar = jnp.sqrt((row @ c) * jnp.diag(S_slow) - known @ ((S_slow @ W_s) ** 2).T)
# the coolest and the warmest box
print(warming.min(), warming.max(), error_bar.mean())
```
::::

(gp-sums-check)=
## Against the usual way

Most of us have done this in two lines: subtract the mean of each calendar month, and fit a straight line through what is left, box by box. This is a fine first look and it costs nothing. It is also a sum of a trend, a season and a rest, only with stiffer assumptions: the season never changes, the trend is a line, every month is a new and independent piece of weather, and no box has heard of its neighbour. The third one is the most harmful, since a heatwave of four months then counts as four pieces of evidence.

We compare the two on two tests:

1. **Know the truth.** Nobody can measure the true trend of a real sea, so we made up twelve seas. Their trend is bent and known, their season is the real one and grows by a tenth, and their weather is what the usual way leaves over in the real sea, with the years shuffled. None of this is a draw from our kernels. (The shuffling also breaks up the spells of a few years, which helps the straight lines a little.)
2. **Hide the end.** Fit on 1982 to 2020 and predict 2021 to 2024. When we hide whole months the grid stays full, so nothing in Steps 3 and 4 changes.

| Test | Usual way | Sum of GPs | With one line ([Step 8](#gp-sums-step-8)) |
|:--|--:|--:|--:|
| Made-up seas, error of the warming in a box (rms), °C | 0.115 | 0.113 | not run |
| Made-up seas, boxes inside two error bars, % | 80 | 85 | not run |
| Made-up seas, error for the whole sea (rms), °C | 0.068 | 0.076 | not run |
| Hidden months, error (rms), °C | 0.78 | 0.93 | **0.74** |
| Hidden months inside two error bars, % | 88 | 86 | **93** |
| Real warming of the whole sea, °C | 1.17 ± 0.05 | 1.12 ± 0.07 | 1.11 ± 0.29 |

For the warming alone the straight line is **as good as we are**. Each of the two wins in six of the twelve seas, and the error bars of both are too small. So if this is your only question, take the two lines of code. What we get on top is everything between the two ends: what a single August was made of, and an error bar for that.

(gp-sums-step-8)=
### Step 8: One line for the future

Uses [A1](#gp-sums-a1).

The hidden years were a defeat, and we can see the reason in the settings. Our trend forgets in three years, so after 2020 it goes back to the mean of the record, and by 2024 it is 1.0 °C too cold. The usual way continues its line.

But a line is also a Gaussian process, one with a single unknown number. We add $\beta \tilde{t}$ to the whole sea, where $\tilde{t}$ is the time from the middle of the record and $\beta \sim \mathcal{N}(0, \sigma_\beta^2)$ with $\sigma_\beta$ = 0.05 °C per year. This is a third product, but it only has one pattern, $\mat{L} = \tilde{\vect{t}} \vect{1}^\top \in \mathbb{R}^{N_t \times N_s}$. So it costs one more solve, $\mathrm{vec}(\mat{U}) = \mat{A}^{-1} \mathrm{vec}(\mat{L})$, and everything stays exact:

$$
\hat{\beta} = \frac{\sum_{ij} U_{ij} Y_{ij}}{\sigma_\beta^{-2} + \sum_{ij} L_{ij} U_{ij}}
$$

$$
\mat{V}_\text{line} = \mat{V} - \hat{\beta} \mat{U}
$$ (gp-sums-eq-line)

and one over the square root of the denominator is the standard deviation of $\hat{\beta}$. All the equations of [Step 5](#gp-sums-step-5) work with $\mat{V}_\text{line}$ in place of $\mat{V}$.

::::{figure}
:label: fig-gp-sums-future

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "future",
  "alt": "Ten years of monthly temperatures at one place, as differences from the mean of the calendar month, and four more years that were hidden. The prediction of the sum of Gaussian processes sinks back while the readings stay high. With one shared line, or with the usual way, it stays up"
}
:::

Grey dots were seen and black dots were hidden. Switch between the three ways. The bands are two error bars.
::::

With the line, the sum of GPs is the best of the three on the hidden months, and 93 % of them are inside two error bars. To be honest, we only added it after we saw the first version lose, so this last column is not a blind test. However, the score on 1982 to 2020 prefers the line as well (by 3), and that score has never seen a hidden month.

Look at the last row of the table again. The two error bars, 0.07 and 0.29, answer two different questions. The sea **has** warmed by 1.12 ± 0.07 °C between the two decades. The part of it that follows a **line**, and that we can continue into the future, is known four times less well, since three years of memory in 43 years leave only a few independent looks at it. The usual way gives ± 0.05 °C for that same line, because it thinks that every month is a new piece of evidence.

::::{dropdown} Code: one more vector

```python
# years from the middle of the record, the same for all places
# (N_t, N_s)
L = jnp.outer(t - t.mean(), jnp.ones(270))
_, U = solve(s, L)
# before the data: a slope of about 0.05 °C per year, up or down
precision = 0.05**-2 + jnp.vdot(L, U)
slope = jnp.vdot(U, Y) / precision
# the new weights, for every part
V_line = V - slope * U
print(slope, precision**-0.5)
```
::::

(gp-sums-which)=
## When two products are not enough

| Your situation | What happens | Then |
|:--|:--|:--|
| One product and white noise | $\mat{K}_\text{fast} = \mat{I}$ and $\mat{S}_\text{fast} = \sigma_\varepsilon^2 \mat{I}$, so $\mat{W}$ only rotates | [3.3](#gp-grid) |
| Many parts, two different maps (or two memories) | [Step 2](#gp-sums-step-2) still works | this page |
| A part with a single pattern (a line, one known index) | one more solve | [Step 8](#gp-sums-step-8) |
| A third map | no closed form, but products with $\mat{A}$ stay cheap | conjugate gradients, [8.1](#gp-cg) |
| A few months are missing somewhere | the grid has a hole and the products are gone | [3.3](#gp-grid) for a few holes, or [Part II](#gp-approx) |
| Thousands of months, few places | $N_t^3$ is now the expensive one | a filter with one state per part, [Chapter 6](#gp-ch6) |

**The thing to remember:** add the kernels, solve once, and multiply the weights with the kernel of the part that you want to see.

## How it was run

Every snippet was run in the order of the page, in float64 on a 4-core machine, with gaussx 0.10.0 and kernellib 0.0.24. The fit took 91 scores and 29 seconds and it ends at the same settings and the same warming as in the text. The settings, tables and figures come from a separate NumPy program, which was compared with the dense covariance on a small grid. The data are NOAA's daily OISST v2.1, downloaded in December 2026. NOAA's archive lacks two days in the format that we read. The snippet skips them, while the separate program took them from the NetCDF copy, and this changes two of the 516 months by up to 0.1 °C. The data, the fits, both tests and the figures are kept with DVC in [geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-trend-season-space).
