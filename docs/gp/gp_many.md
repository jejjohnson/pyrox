---
title: "1 · Many functions, one covariance"
subtitle: "Gaussian processes · what if there is more than one function?"
short_title: "Many functions"
description: "Sea level, current and temperature in the Kuroshio as one Gaussian process: seven satellites and thirteen drifting buoys, and three ways to tie one function to another."
label: "gp-many"
date: "2026-12-24"
keywords: ["Gaussian processes", "multi-output", "geostrophy", "Kuroshio", "drifters", "pyrox"]
---

+++ {"part": "abstract"}

A satellite measures the height of the sea, and a drifting buoy measures how fast the water moves and how warm it is. These are different functions of the same ocean, so each one should tell us something about the others.
[Part 1](#gp-many) has the data and the one idea that we need: several functions are one Gaussian process on a longer input. Then we tie them in three ways: [mixed](#gp-many-mixed), when they share a map, [by physics](#gp-many-physics), when one is the slope of the other, and [stacked](#gp-many-stacked), when one is a function of the other. [The reference](#gp-many-reference) has the words, symbols and checks. Every snippet was run on these data.

+++

(gp-many-problem)=
## The problem

In [the introduction](#gp-start), [the second tutorial](#gp-approx) and [the third one](#gp-unknowns) there was always one function: sea level around a ring, sea level on a map, temperature under the ice. But nobody measures an ocean with one instrument. We have satellites, buoys, floats and ships, and each of them sees something else. The usual way is to make one map per instrument and to compare them by eye at the end. This throws away most of what they know about each other.

### Running example: Thirteen buoys in the Kuroshio

The Kuroshio is the Gulf Stream of the Pacific. It carries warm water up the coast of Japan and leaves it at about 35° N, as a jet that swings from side to side and sheds eddies which are 200 km wide. The warm side of the jet stands more than a metre higher than the cold side, and the satellites can see that from space.

In the same ten days of February 2024 that we used in the first two tutorials, thirteen drifting buoys were also in this water. Such a buoy is a ball of the size of a football with a thermometer. A long fabric sock, the {term}`drogue <Drogue>`, hangs below it at 15 m, so that it goes where the water goes and not where the wind goes.

::::{figure}
:label: fig-gp-many-start

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "A map of the sea east of Japan. The heights along the satellite passes are low in the north and high in the south, with a sharp border near 36 degrees north. Thirteen buoys drift through it, most of them on the warm southern side, with arrows for their speed"
}
:::

Drag the day to see the data come in. Then switch to the answer for the temperature, which we hide from every model until we score them.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Heights from seven satellites | $N$ | 2,378 | — |
| Mean and standard deviation of the heights |  | 95, 48 | cm |
| Lowest and highest height |  | 9, 177 | cm |
| Days of a buoy, from 13 buoys | $M$ | 116 | — |
| Current of the buoys, one component (rms) |  | 0.38 | m/s |
| Fastest day of a buoy |  | 1.64 | m/s |
| Temperature of the buoys, mean and standard deviation |  | 17.9, 2.8 | °C |
| Size of the box, 141 to 153° E and 30 to 42° N |  | about 1,080 × 1,330 | km |

So we have a lot of one thing and very little of the other two. The heights cover the whole box. The buoys are 116 dots, and they are in the wrong places too: only one of them spent these days in the cold water north of the jet, and twelve were on the warm side. A map of the temperature from the buoys alone has to guess the whole north.

The buoys are from NOAA's Global Drifter Program [@lumpkin2017] and the heights from Copernicus Marine, and you can download both without an account. To check the temperature we use NOAA's daily map [@huang2021]. No model on these pages sees it, except for one small test at the end of Part 4. (It is not fully independent, since NOAA uses the temperatures of drifting buoys as well, next to those of satellites and ships. But over the cold north it is the best that we have.)

:::{dropdown} Code: download the satellites, the buoys and NOAA's map

```python
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numcodecs
import numpy as np
import pandas as pd

SEA = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
FOLDER = (
    "native/SEALEVEL_GLO_PHY_L3_MY_008_062/"
    "cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2024/02/"
)
DRIFT = "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/experimental"
DRIFT += "/gdp6h_ragged_dec24.zarr"
WARM = "https://noaa-cdr-sea-surface-temp-optimum-interpolation-pds.s3.amazonaws.com"
WARM += "/data/v2.1/avhrr/202402/oisst-avhrr-v02r01.20240210.nc"
# day 0
START = pd.Timestamp("2024-02-05")


# user
def read(address: str) -> bytes:
    with urllib.request.urlopen(address) as answer:
        return answer.read()


# user
# is it in the box, 141 to 153° E and 30 to 42° N?
def in_box(table):
    return table["lon"].between(141, 153) & table["lat"].between(30, 42)


# user
# one day of one satellite: day, place, height (cm)
def one_day(raw: bytes) -> pd.DataFrame:
    with netCDF4.Dataset("memory", memory=raw) as nc:
        day, lon, lat, anomaly, mean = (
            np.ma.filled(nc[v][:].astype(float), np.nan)
            for v in ("time", "longitude", "latitude", "sla_unfiltered", "mdt")
        )
    day = day - (START - pd.Timestamp("1950-01-01")).days
    height = 100 * (anomaly + mean)
    return pd.DataFrame({"day": day, "lon": lon, "lat": lat, "height": height})


# user
# some chunks of one column of the drifter archive, NaN elsewhere
def column(name: str, spans=None) -> np.ndarray:
    about = json.loads(read(f"{DRIFT}/{name}/.zarray"))
    codec = numcodecs.get_codec(about["compressor"])
    size, total = about["chunks"][0], about["shape"][0]
    spans = [(0, total)] if spans is None else spans
    wanted = {i for a, b in spans for i in range(a // size, (b - 1) // size + 1)}
    out = np.full((total // size + 1) * size, np.nan)

    def one(i):
        part = codec.decode(read(f"{DRIFT}/{name}/{i}"))
        for step in reversed(about["filters"] or []):
            part = numcodecs.get_codec(step).decode(part)
        out[i * size : (i + 1) * size] = np.frombuffer(part, about["dtype"])

    with ThreadPoolExecutor(12) as pool:
        list(pool.map(one, wanted))
    return out[:total]
```

```python
# the heights: five readings in a row (about 33 km) become one
files, passes = [], []
for satellite in ("j3n", "s6a-lr", "s3a", "s3b", "c2n", "h2b", "swon"):
    listing = read(f"{SEA}?list-type=2&prefix={FOLDER.format(satellite)}").decode()
    files.append(sorted(re.findall(r"<Key>(.*?)</Key>", listing))[3:15])
with ThreadPoolExecutor(12) as pool:
    raw = [list(pool.map(lambda key: read(f"{SEA}/{key}"), keys)) for keys in files]
for days in raw:
    track = pd.concat([one_day(day) for day in days])
    track = track[track["day"].between(0, 9.9156, inclusive="left") & in_box(track)]
    track = track.dropna()
    number = (track["day"].diff().abs() > 0.01).cumsum()
    fives = track.groupby(number).cumcount() // 5
    groups = track.groupby([number.rename("pass"), fives.rename("part")])
    passes.append(groups.mean()[groups.size() == 5])
heights = pd.concat(passes, ignore_index=True)

# the buoys: one mean for every day with at least three positions
begin = START.timestamp()
last = np.cumsum(column("rowsize").astype(int))
first = np.r_[0, last[:-1]]
# (no end date: still drifting when the archive was made)
alive = (column("start_date") < begin + 10 * 86400) & ~(column("end_date") < begin)
spans = list(zip(first[alive], last[alive], strict=True))
names = ["time", "lon", "lat", "ve", "vn", "temp"]
values = {name: column(name, spans) for name in names}
parts = []
for buoy, (a, b) in enumerate(spans):
    part = pd.DataFrame({name: value[a:b] for name, value in values.items()})
    parts.append(part.assign(buoy=buoy))
buoys = pd.concat(parts)
buoys["day"] = (buoys["time"] - begin) / 86400
buoys = buoys[buoys["day"].between(0, 10, inclusive="left")]
buoys = buoys[(buoys["ve"].abs() < 5) & buoys["temp"].between(-3, 40)]
groups = buoys.groupby(["buoy", buoys["day"].astype(int).rename("date")])
buoys = groups.mean()[groups.size() >= 3].reset_index()
buoys = buoys[in_box(buoys)].reset_index(drop=True)

# NOAA's map of the temperature on 10 February, only to check ours
with netCDF4.Dataset("memory", memory=read(WARM)) as nc:
    lon, lat = np.meshgrid(nc["lon"][:].data, nc["lat"][:].data)
    seen = np.ma.filled(nc["sst"][0, 0].astype(float), np.nan)
noaa = pd.DataFrame({"lon": lon.ravel(), "lat": lat.ravel(), "temp": seen.ravel()})
noaa = noaa[in_box(noaa)].dropna().reset_index(drop=True)
print(len(heights), len(buoys), buoys["buoy"].nunique(), len(noaa))
```
:::

(gp-many-idea)=
## The idea

**ELI5: two witnesses.** A car drives past two people. One of them only heard it and the other only saw it. Ask the first one about the colour and you get nothing. But if you know that loud cars in this town are mostly red, then the one who heard it can help with the colour after all. The value of a second witness depends on **what you know about how the two things go together**. If you know nothing about that, two witnesses are just two separate stories.

A probability model writes this down as a covariance. We already use one between two places: it says that a height here tells us something about the height 50 km away. Now we also need one between two **quantities**, so that a height here tells us something about the current 50 km away.

:::{prf:algorithm} How to tie functions together
:label: gp-many-alg-method

**Input:** readings of several quantities, and what you know about how they go together.

1. Fit every quantity on its own ([Step 1](#gp-many-step-1)). You need it to compare with.
2. Write all of them as one Gaussian process on a longer input ([Step 2](#gp-many-step-2)).
3. Choose the tie: a shared map ([Steps 3 to 5](#gp-many-mixed)), an equation ([Steps 6 to 9](#gp-many-physics)), or a function of a function ([Steps 10 to 12](#gp-many-stacked)).
4. Next to every tie, give each quantity something of its own, since no tie is perfect.
5. Hide a whole instrument and predict it ([Step 8](#gp-many-step-8)). Keep the ties that help.

**Output:** a map with error bars for every quantity, also where only the others were measured.
:::

(gp-many-model)=
## The model of one map

:::{prf:assumption} One stationary height that changes over a few days
:label: gp-many-a1
:enumerator: A1

Let's assume that the height of the sea is a {term}`Gaussian process <Gaussian process>`. Its {term}`kernel <Kernel>` depends on the distance $d$ between two places and on the time $\Delta t$ between two readings:

$$
\eta \sim \mathcal{GP}(\bar{\eta}, k_\eta)
$$

$$
k_\eta = \sigma^2 \left( 1 + \frac{\sqrt{5} d}{\ell} + \frac{5 d^2}{3 \ell^2} \right) \exp\left( -\frac{\sqrt{5} d}{\ell} \right) \exp\left( -\frac{\Delta t^2}{2 \tau^2} \right)
$$ (gp-many-eq-kernel)

where $\sigma$ is the size, $\ell$ the width and $\tau$ the memory. This is a Matérn-5/2 in space. We need one that is smooth enough to have a slope, which will matter in [Step 6](#gp-many-step-6).
:::

:::{aside}
**A1 breaks** at the jet itself, since the sea is much rougher there than in the quiet south. One width for all is a compromise.
:::

:::{prf:assumption} Independent noise on every reading
:label: gp-many-a2
:enumerator: A2

Each reading is the quantity at its place and day plus an independent Gaussian error, with one size for each kind of reading.
:::

:::{aside}
**A2 breaks** along a pass, where the error of the orbit is shared by all readings of the same satellite.
:::

(gp-many-step-1)=
### Step 1: Four maps, each on its own

Uses [A1](#gp-many-a1) and [A2](#gp-many-a2), once for each quantity.

We have four functions: the height $\eta$, the current to the east $u$ and to the north $v$, and the temperature $T$. The simplest model gives each of them its own Gaussian process and never mixes them. This is not a silly thing to do. The covariance falls apart into separate blocks, so it is cheap, and with a thousand similar quantities you would solve them all in one batch. For our heights, the settings with the highest score are $\sigma = 30$ cm, $\ell = 117$ km and $\tau = 4.6$ days, with a noise of 2.1 cm.

The height is easy: the error bar of its map is 2.7 cm on average. The other two are not. To score them honestly we have to hide some buoys, and hiding them one at a time is not enough. Some of these buoys travel in pairs, a few kilometres apart, and the twin gives away the answer. So we sort the thirteen buoys into six groups which never come within 150 km of each other on the same day, hide a whole group, fit the settings again, and predict it.

| On its own | Error (rms) | For comparison |
|:--|--:|:--|
| Current, hidden groups | 0.37 m/s | the current itself is 0.38 m/s |
| Temperature, against NOAA's map | 4.7 °C | the average of the buoys everywhere: 4.8 °C |

So on their own, the buoys tell us next to nothing about the places where there is no buoy. The patches are too small and the buoys too few.

(gp-many-step-2)=
### Step 2: One Gaussian process on a longer input

Uses [A1](#gp-many-a1).

Here is the trick on which the whole Part IV rests. We put all four functions into one, and let the first entry of its input say which of them we want:

$$
f(p, \vect{s}, t)
$$

$$
p \in \{\eta, u, v, T\}
$$

where $\vect{s} \in \mathbb{R}^{2}$ is the place and $t$ is the day. This is one function of a longer input, so it is one Gaussian process with one kernel:

$$
\mathrm{Cov}[f_p(\vect{s}, t), f_q(\vect{s}', t')] = k((p, \vect{s}, t), (q, \vect{s}', t'))
$$ (gp-many-eq-longer)

And this means that there is **no new theory**. We stack all readings in one vector $\vect{y}$, build one matrix $\mat{A}$ with their covariances and their noise, and condition as in [the introduction](#gp-start-step-3). Every form, every approximation and every unknown of the last three tutorials works on it. (There is a name for this in geostatistics, {term}`cokriging <Cokriging>`.) The only new thing is that we have to fill in the blocks of the matrix where $p$ and $q$ are different.

::::{figure}
:label: fig-gp-many-matrix

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "matrix",
  "alt": "A matrix of four by four blocks for height, current east, current north and temperature, along a line from southwest to northeast. The diagonal blocks are orange bands. With the ties on, the other blocks fill in, and those between height and current change sign across their diagonal"
}
:::

The covariance of the four quantities, along a line of 22 places which are 40 km apart. Tap a block to read it, and switch the two ties off. What is left is Step 1.
::::

:::{dropdown} Code: the longer input and the joint kernel

A row holds the place and the day, then how it looks at the height (its value, or its slope to the east or north, and how much of it), and then three columns that are 1 when a quantity has a map of its own. In [Part 2](#gp-many-step-3) the entry `ratio` is the tie of the temperature, and in [Part 3](#gp-many-step-7) `tied` is that of the current.

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

LON_0, LAT_0, DEGREE = 147.0, 36.0, np.pi * 6371.0 / 180


# user
# g / f, from cm per km to m/s
# (N,) → (N,)
def speed_of_slope(lat):
    return 9.81e-5 / (2 * 7.2921e-5 * np.sin(np.radians(lat)))


# user
# one row per reading: km east, km north, day, which slope (−1 for the value),
# how much of it we see, and one column for each map that is not shared
# (N,), (N,), (N,) → (N, 8)
def rows(table, day, kind, ratio=0.0, tied=True):
    lon, lat = table["lon"].to_numpy(), table["lat"].to_numpy()
    speed, squash = speed_of_slope(lat), np.cos(np.radians(LAT_0))
    # height: η.  east: u = −(g/f) ∂η/∂y.  north: v = (g/f) ∂η/∂x.  warm: ratio × η
    slope, share = {
        "height": (-1, np.ones(len(lat))),
        "east": (1, -speed * tied),
        "north": (0, speed * squash / np.cos(np.radians(lat)) * tied),
        "warm": (-1, np.full(len(lat), ratio)),
    }[kind]
    own = [np.full(len(lat), float(kind == k)) for k in ("warm", "east", "north")]
    east, north = (lon - LON_0) * DEGREE * squash, (lat - LAT_0) * DEGREE
    day = np.broadcast_to(day, len(lat))
    slope = np.full(len(lat), float(slope))
    return jnp.asarray(np.stack([east, north, day, slope, share, *own], axis=1))


# today (kernellib)
# σ² k_{5/2}(d; ℓ) exp(−(t − t′)² / 2τ²)
def patch(size, width, memory):
    space = kl.Matern(nu=2.5, variance=size**2, lengthscale=width)
    time = kl.RBF(variance=1.0, lengthscale=memory)
    return kl.Product(kl.ActiveDims(space, (0, 1)), kl.ActiveDims(time, (2,)))


# x_i x_j of one column: 0 unless both rows look at that map
def only(column):
    return kl.ActiveDims(kl.Linear(variance=1.0, bias=0.0), (column,))


# today (kernellib)
# the height: size 30.4 cm, width 117 km, memory 4.6 days, and its two slopes
sea = kl.DerivativeIndexed(patch(30.38, 116.9, 4.61))
height = kl.Product(kl.ActiveDims(sea, (0, 1, 2, 3)), only(4))


# user
# the height, a map for the temperature alone, and one for each part of the current
def joint(warm, stray):
    level = kl.Constant(variance=10.0**2)
    maps = [kl.Product(kl.Sum(level, patch(*warm)), only(5))]
    maps += [kl.Product(patch(*stray), only(c)) for c in (6, 7)]
    total = height
    for one in maps:
        total = kl.Sum(total, one)
    return total
```

The heights are 87 % of the readings and never change, so we condition on them once. After that, everything about the buoys is a small matrix.

```python
import equinox as eqx

see = eqx.filter_jit(height)
# y, the heights minus their mean, cm
# (2378,)
y = jnp.asarray((heights["height"] - heights["height"].mean()).to_numpy())
at_heights = rows(heights, heights["day"].to_numpy(), "height")
# today (kernellib)
# L Lᵀ = K + 2.06² I
# (2378, 2378)
L = jnp.linalg.cholesky(see(at_heights, at_heights) + 2.058**2 * jnp.eye(len(y)))
# log 𝒩(y ∣ 0, L Lᵀ)
white = jax.scipy.linalg.solve_triangular(L, y, lower=True)
score = -0.5 * white @ white - jnp.log(jnp.diag(L)).sum()
score -= 0.5 * len(y) * jnp.log(2 * jnp.pi)


# user
# what the heights say about some rows: a mean, and what is left of a covariance
# (N, 8), (M, 8) → (N,), (N, M)
@eqx.filter_jit
def after_heights(kernel, a, b):
    half_a = jax.scipy.linalg.solve_triangular(L, see(at_heights, a), lower=True)
    half_b = jax.scipy.linalg.solve_triangular(L, see(at_heights, b), lower=True)
    return half_a.T @ white, kernel(a, b) - half_a.T @ half_b


print(f"{len(y)} heights, score {score:.0f}")
```
:::

(gp-many-map)=
## Three ways to fill the blocks

You cannot fill these blocks with any numbers you like. The whole matrix has to be a covariance, so no combination of the four may end up with a negative variance. Therefore we don't choose the blocks. We say how the functions are **made**, and the blocks follow from that. There are three ways to do it:

| How they are tied | In our example | Still Gaussian? | Part |
|:--|:--|:--|:--|
| Not at all | four separate maps | yes | [Step 1](#gp-many-step-1) |
| Mixed: they share a map | warm water stands higher | yes | [2](#gp-many-mixed) |
| By physics: one is a derivative of the other | the slope of the sea drives the current | yes | [3](#gp-many-physics) |
| Stacked: one is a function of the other | temperature is a curve of the height | no | [4](#gp-many-stacked) |

(gp-many-which)=
## Which tie do you need?

| Your situation | Tie | Why |
|:--|:--|:--|
| Hundreds of similar quantities, each well measured | none | it is cheapest, and there is nothing to borrow |
| One quantity is measured well and a related one badly | [mixed](#gp-many-mixed) | the first fills the gaps of the second. A fast and a slow simulator are the same case ([Chapter 15](#gp-ch15)) |
| An equation links them (a derivative, an integral, a balance) | [physics](#gp-many-physics) | no new settings, and it is right far away from the data as well |
| The link is a curve, or has a threshold | [stacked](#gp-many-stacked) | a mixture can only be a straight line |
