---
title: "1 · One model, every unknown"
subtitle: "Gaussian processes · what else don't you know?"
short_title: "Every unknown"
description: "What a Gaussian process takes as known, and what happens when it isn't: 72 floats under the winter ice of the Weddell Sea, most of them lost, and one model that is honest about all of it."
label: "gp-unknowns"
date: "2026-12-24"
keywords: ["Gaussian processes", "uncertain inputs", "hyperparameters", "Argo", "Weddell Sea", "pyrox"]
abbreviations:
  GPS: Global Positioning System
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

A Gaussian process gives us a map with error bars, and those error bars are only honest if everything we told it is true. In practice we never know the mean, the settings of the kernel, where every measurement was taken, or why some of them are missing.
[Part 1](#gp-unknowns) has the data, the usual map, and the one equation that holds all the unknowns. Then we open them one at a time: [the mean](#gp-unknowns-prior), [the settings](#gp-unknowns-settings), and [the data themselves](#gp-unknowns-data), where we also put everything back together. [The reference](#gp-unknowns-reference) has the words, symbols and checks. Every snippet was run on these data.

+++

(gp-unknowns-problem)=
## The problem

In [the introduction](#gp-start) one Gaussian process gave the same map in four ways, and in [the second tutorial](#gp-approx) we approximated it when it was too large. Both times we conditioned one function on the data and took everything else as given. We picked the best settings and used them as if they were certain. We put every reading exactly where the file said it was. Satellites make this easy, since they know where they are to within a few centimetres.

So let's move to an instrument that does not.

### Running example: Seventy-two floats under the ice

An Argo float is a tube of the size of a person which drifts with the current, about a kilometre down. Every ten days it sinks to 2,000 m, measures the temperature on its way up, and at the surface it asks a satellite where it is. In the Weddell Sea, south of the Atlantic, the surface freezes over in winter. The float feels that the water is close to freezing and turns around before it hits the ice. It keeps the profile and sends it months later, when it finds open water, but nobody can tell it afterwards **where it was**.

::::{figure}
:label: fig-gp-unknowns-drift

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "drift",
  "alt": "A map of the Weddell Sea with 72 floats over a year. In summer most dots are filled, which means a satellite fix, and from May most become hollow, which means the position is a guess"
}
:::

Press play. A filled dot surfaced and has a position from a satellite. A hollow dot is under the ice, and its position is a guess that was made afterwards. The grey area is Antarctica with its ice shelves, and the finger on the left is the tip of the Antarctic Peninsula.
::::

We want to map the temperature at 300 m. This is where the warm water of the open ocean slides under the cold surface, and it matters because it is the water that can reach the ice shelves and melt them from below. We take all profiles from the forty days after 1 August 2023:

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Profiles, from 72 floats | $N$ | 270 | — |
| of them without a fix |  | 205 | — |
| Days between the two fixes around such a profile, median and largest |  | 225, 367 | days |
| Time covered, from 1 August 2023 |  | 40 | days |
| Size of the region |  | about 3,400 × 1,500 | km |
| Mean of the readings | $\bar{y}$ | 0.64 | °C |
| Standard deviation of the readings |  | 0.58 | °C |
| Lowest and highest reading |  | −1.85, 2.21 | °C |
| Profiles with a reading at 20 m, and how many of these have none at 10 m |  | 273, 136 | — |

The profiles are from the Argo programme [@argo], and nobody needs an account to download them. We left out 42 profiles: those of floats that were lost for more than 400 days or that never came back, since for them we have nothing to lean on. A float can also have gaps near the surface, for the same reason that it has no position. We come back to this in [Step 11](#gp-unknowns-step-11).

:::{dropdown} Code: download the floats and cut out the forty days

```python
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np
import pandas as pd

STORE = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub"
START = np.datetime64("2023-08-01")  # day 0
RADIUS, LON_0, LAT_0 = 6371.0, -22.5, np.radians(-64.0)


# user
# every cycle of one float: day, place, is it a fix?, °C at 10, 20 and 300 m
# str → (cycle, 8)
def one_float(folder: str) -> pd.DataFrame:
    name = folder.split("/")[1]
    file = urllib.request.urlopen(f"{STORE}/dac/{folder}/{name}_prof.nc").read()
    rows = []
    with netCDF4.Dataset("memory", memory=file) as nc:
        depth, temp, day, lon, lat, cycle = (
            np.ma.filled(nc[v][:].astype(float), np.nan)
            for v in ("PRES", "TEMP", "JULD", "LONGITUDE", "LATITUDE", "CYCLE_NUMBER")
        )
        good, fine, where = (
            np.ma.filled(nc[v][:], b" ").astype("S1").astype(str)
            for v in ("TEMP_QC", "PRES_QC", "POSITION_QC")
        )
    for i in np.flatnonzero(np.r_[True, np.diff(cycle) != 0]):
        ok = np.isin(good[i], ["1", "2"]) & np.isin(fine[i], ["1", "2"])
        p, t = depth[i][ok], temp[i][ok]
        order = np.argsort(p)
        at = [np.nan] * 3
        if len(p) > 5:
            at = np.interp([10, 20, 300], p[order], t[order], left=np.nan, right=np.nan)
        rows.append((name, day[i], lon[i], lat[i], where[i] in ("1", "2"), *at))
    names = ["float", "day", "lon", "lat", "fix", "t10", "t20", "t300"]
    table = pd.DataFrame(rows, columns=names)
    table["day"] -= (START - np.datetime64("1950-01-01")).astype(float)
    return table


# user
# km east and north of 22.5° W, 64° S, on a map that keeps areas
# (N,), (N,) → (N, 2)
def to_km(lon, lat):
    turn, lat = np.radians(lon - LON_0), np.radians(lat)
    up, side = np.sin(lat), np.cos(lat)
    k = 1 + np.sin(LAT_0) * up + np.cos(LAT_0) * side * np.cos(turn)
    k = RADIUS * np.sqrt(2 / k)
    north = np.cos(LAT_0) * up - np.sin(LAT_0) * side * np.cos(turn)
    return np.stack([k * side * np.sin(turn), k * north], axis=-1)


index = pd.read_csv(
    f"{STORE}/idx/ar_index_global_prof.txt.gz", comment="#", compression="gzip"
).dropna(subset=["date", "latitude", "longitude"])
inside = index["date"].between(20230801000000, 20230910000000, inclusive="left")
inside &= (index["latitude"] < -57) & index["longitude"].between(-55, 10)
folders = sorted({f.split("/profiles/")[0] for f in index["file"][inside]})
with ThreadPoolExecutor(12) as pool:
    floats = pd.concat(pool.map(one_float, folders))
floats = floats[floats["day"].between(-600, 900)].dropna(subset=["lon", "lat"])
floats = floats.sort_values(["float", "day"], ignore_index=True)
floats[["east", "north"]] = to_km(floats["lon"].to_numpy(), floats["lat"].to_numpy())
```

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# user
# days between the two fixes around a profile, 0 if it has its own
def between_fixes(row) -> float:
    if row.fix:
        return 0.0
    days = floats["day"][(floats["float"] == row.float) & floats["fix"]]
    return days[days > row.day].min() - days[days < row.day].max()


now = floats[floats["day"].between(0, 40) & (floats["lat"] < -57)]
now = now[now["lon"].between(-55, 10)].dropna(subset=["t300"])
now = now[[between_fixes(row) <= 400 for row in now.itertuples()]]
now = now.reset_index(drop=True)

# the places in the file, km
# (N, 2)
file_places = jnp.asarray(now[["east", "north"]].to_numpy())
# y, the temperature at 300 m, °C
# (N,)
y = jnp.asarray(now["t300"].to_numpy())


# user
# the inputs of the kernel: km east, km north, and 100 km north of 64° S
# (N, 2) → (N, 3)
def inputs(places):
    far = jnp.sqrt(jnp.sum(places**2, axis=-1) + 1e-12)
    angle = 2 * jnp.arcsin(far / (2 * RADIUS))
    along = places[..., 1] * jnp.sin(angle) * np.cos(LAT_0) / far
    lat = jnp.arcsin(jnp.cos(angle) * np.sin(LAT_0) + along)
    north = RADIUS * (lat - LAT_0) / 100
    return jnp.concatenate([places, north[..., None]], axis=-1)
```
:::

(gp-unknowns-idea)=
## The idea

**ELI5: how do you draw a map when your friends are lost?** You ask some friends to walk through a foggy valley and call you with the temperature. A few of them can see a signpost and tell you where they are. The others say "it's 4 degrees here, and I left the village three hours ago". You can 1) pretend that they are where you would expect them, and draw a map that looks precise, or 2) write down everywhere they **could** be, and draw the map which agrees with all of it. The second way can even help to find a friend: if somebody says that it is very warm, then they are probably near the hot spring. (Only if there is a hot spring. In a valley with the same temperature everywhere, it tells you nothing.)

The same goes for everything else that we usually take as given. A probability model does not care whether an unknown is the sea, a setting of the kernel or the position of a float. We give each one a distribution, and then we condition all of them on the readings at once:

$$
p(\vect{y}, f, \gvect{\theta}, \mat{X}) = p(\vect{y} \mid f) p(f \mid \mat{X}, \gvect{\theta}) p(\gvect{\theta}) p(\mat{X})
$$ (gp-unknowns-eq-joint)

where $\vect{y} \in \mathbb{R}^{N}$ are the readings, $f$ is the temperature of the sea, $\gvect{\theta}$ are the {term}`hyperparameters <Hyperparameters>` (the settings), and $\mat{X} \in \mathbb{R}^{N \times 2}$ are the places. The usual map is this equation with $p(\gvect{\theta})$ and $p(\mat{X})$ replaced by a single value.

::::{figure}
:label: fig-gp-unknowns-joint

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "joint",
  "alt": "Four circles joined by arrows: the places X and the settings theta point to the sea f, and f points to the readings y. Each one can be tapped to read what was assumed about it and what the floats say"
}
:::

The equation as a picture. An arrow means "you need this to make that". Tap a circle or a factor to see what we usually say about it, and what the floats say.
::::

:::{prf:algorithm} How to open a model
:label: gp-unknowns-alg-method

**Input:** readings $\vect{y}$, the places in the file, a kernel.

1. Make the usual map, with one value for everything ([Step 1](#gp-unknowns-step-1)). You need it to compare with.
2. List what you took as known, one factor of [the joint distribution](#gp-unknowns-eq-joint) at a time.
3. For each factor, write down what you would have believed **before** these readings, in units that you can check: °C per 100 km, km, days ([Steps 2, 5 and 8](#gp-unknowns-step-2)).
4. Integrate out by hand what is Gaussian ([Step 3](#gp-unknowns-step-3)), and sample the rest ([Steps 7 and 9](#gp-unknowns-step-7)).
5. Open the factors one by one, and look at what each does to the map ([Step 12](#gp-unknowns-step-12)).

**Output:** a map whose error bars include what you did not know, and a posterior for each unknown.
:::

(gp-unknowns-model)=
## The usual model

We start from the model that everybody writes down first. It has one sentence about the sea and one about the readings.

:::{prf:assumption} One stationary sea that stands still for forty days
:label: gp-unknowns-a1
:enumerator: A1

Let's assume the temperature at 300 m is a {term}`Gaussian process <Gaussian process>` with a constant mean, and a {term}`kernel <Kernel>` that only looks at the distance $d$ between two places:

$$
f \sim \mathcal{GP}(\mu, k_\theta)
$$

$$
k_\theta(d) = \sigma^2 \left( 1 + \frac{\sqrt{3} d}{\ell} \right) \exp\left( -\frac{\sqrt{3} d}{\ell} \right)
$$ (gp-unknowns-eq-kernel)
:::

:::{aside}
**A1 breaks** when the sea changes while we measure. We checked: a kernel with a memory in time finds that it lasts more than 6,000 days here, so forty days are too short to see anything change.
:::

:::{prf:assumption} The same small noise everywhere
:label: gp-unknowns-a2
:enumerator: A2

Let's also assume that a reading is the temperature at its place plus an independent Gaussian error of the same size everywhere.

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$
:::

:::{aside}
**A2 breaks** where small eddies stir the water between two profiles. We drop it in [Step 10](#gp-unknowns-step-10).
:::

(gp-unknowns-step-1)=
### Step 1: The usual map, with everything "known"

Uses [A1](#gp-unknowns-a1) and [A2](#gp-unknowns-a2).

We subtract the average of the readings, put every profile where the file says it was, and choose the three settings with the highest score. All three choices are common practice. So we will have the size $\sigma = 0.79$ °C, the width $\ell = 225$ km, and the noise $\sigma_\varepsilon = 0.032$ °C, with a score of 175 nats. The map and its error bar follow from the equations of [the introduction](#gp-start-step-3).

::::{figure}
:label: fig-gp-unknowns-known

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "Left: the usual map of temperature at 300 m, warm in the north and along a tongue in the east, cold in the southwest. Right: its error bar, small at the profiles and larger between them"
}
:::

The usual map. Left is the best guess, with 0 °C in white, and right is the error bar (one standard deviation). The map stops 300 km from the nearest profile, and where the water is shallower than 300 m.
::::

It looks convincing, and nothing in it tells you that three quarters of the dots are in the wrong place. The error bar is 0.41 °C on average, and we got it by saying four things that we do not know:

| We said | It is in | We open it in |
|:--|:--|:--|
| The mean is a constant | $\mu$ | [Steps 2 to 4](#gp-unknowns-prior) |
| The size, the width and the noise are exactly these | $\gvect{\theta}$ | [Steps 5 to 7](#gp-unknowns-settings) |
| Each profile was taken where the file says | $\mat{X}$ | [Steps 8 and 9](#gp-unknowns-step-8) |
| The noise is the same everywhere, and a gap means nothing | $\vect{y}$ | [Steps 10 and 11](#gp-unknowns-step-10) |

:::{dropdown} Code: the usual map

```python
import kernellib as kl
import pyrox_gp as px

# σ (°C), ℓ (km), σ_ε (°C): the best, rounded
size, width, noise = 0.79, 225.0, 0.032


# today (kernellib)
# k(d) = σ² (1 + √3 d/ℓ) exp(−√3 d/ℓ)
def sea_kernel(size, width):
    return kl.ActiveDims(
        kl.Matern(nu=1.5, variance=size**2, lengthscale=width), dims=(0, 1)
    )


# the map: every 100 km
# (N_new, 2)
grid = jnp.stack(
    jnp.meshgrid(jnp.arange(-1000, 1001, 100.0), jnp.arange(-600, 601, 100.0)), -1
).reshape(-1, 2)

# today (pyrox-gp)
# f ~ 𝒩(0, K), K_ij = k(x_i, x_j)
usual = px.GPPrior(sea_kernel(size, width), inputs(file_places), jitter=0.0)
# today (pyrox-gp)
# log 𝒩(y − ȳ ∣ 0, K + σ_ε² I)
# (N,) → ()
score_usual = usual.log_marginal(y - y.mean(), jnp.asarray(noise**2))
# today (pyrox-gp)
# μ_*, v_*
# (N_new, 3) → (N_new,), (N_new,)
mean_usual, var_usual = usual.condition(
    y - y.mean(), jnp.asarray(noise**2)
).predict(inputs(grid))
print(f"{len(y)} readings, score {score_usual:.1f}")
```
:::

(gp-unknowns-map)=
## Four unknowns and three things to do with them

For every unknown there are the same three options. You can keep one value, you can integrate it out by hand (this only works when it is Gaussian and enters the model linearly), or you can draw samples of it. Most of the methods that you will read about have a place in this table:

| | Keep one value | Integrate by hand | Sample, or approximate |
|:--|:--|:--|:--|
| The mean | subtract the average, or a fitted line | **universal kriging** | parameters of a simulator |
| The settings | the highest score (ML-II), MAP | | **NUTS**, variational inference, a grid |
| The places | the position in the file | the first moments, for a new place | **slice sampling**, [GP-LVM](#gp-lvm) |
| The noise and the gaps | one noise, drop the gaps | a gap that can be ignored | **a second GP**, **a model of the gap** |

We run the bold ones in this tutorial. [The list of tutorials](#gp-part-3) has a chapter for each group of rows.

(gp-unknowns-which)=
## Which one to open first

You do not always need all of them. This is what we would do, and [the last step](#gp-unknowns-step-12) shows what happened with our floats.

| Your situation | Open | Why |
|:--|:--|:--|
| You want to read a trend, or predict away from the data | [the mean](#gp-unknowns-prior) | it is Gaussian, so it costs almost nothing |
| Up to a few thousand readings | [the settings](#gp-unknowns-settings) | several sizes and widths fit equally well, and it takes seconds to minutes |
| The error of a position is not small compared with the width $\ell$ | [the places](#gp-unknowns-step-8) | the settings depend on them. But check the result, as we do in the last step |
| One region is rougher than another | [the noise](#gp-unknowns-step-10) | one noise for all is too large here and too small there |
| Data that are missing at one end of the scale | [the gaps](#gp-unknowns-step-11) | an average of what is left is biased |
