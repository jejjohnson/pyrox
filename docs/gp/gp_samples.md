---
title: "8.2 · Pathwise samples: one solve per draw"
subtitle: "Gaussian processes · products instead of factors"
short_title: "8.2 Pathwise samples"
description: "A drifting buoy in the Tasman Sea sends its last message. Where is it 20 days later? How to draw a possible sea that is a function and not a map, with random waves and one solve with conjugate gradients, so that a buoy can sail on it."
label: "gp-pathwise"
date: "2026-12-25"
keywords: ["Gaussian processes", "pathwise conditioning", "random Fourier features", "conjugate gradients", "posterior samples", "surface drifters", "geostrophic current", "Tasman Sea", "pyrox"]
---

+++ {"part": "abstract"}

A buoy drifts with the currents, and one day it stops sending. The satellites still measure the height of the sea around it, and the slopes of the sea tell us the currents. So where do we search? The best map gives one route, and this route is almost surely wrong. What we need is many possible seas, and a buoy that sails on each of them. But where the buoy looks at the sea tomorrow depends on where this sea has carried it today, so we can't choose the places before we draw. In this tutorial each draw is a function: a sum of random waves plus a correction from the readings. The correction costs one solve per draw, and conjugate gradients do all of them together. After that we can ask for the current anywhere and at any time.

+++

(gp-pathwise-problem)=
## The problem

In [7.2](#gp-matheron) we learned to draw a possible sea floor that agrees with a few ships. We drew all places of a map at once and then corrected them, and this works well as long as two things are true. We know the map before we draw, and there are few enough readings to factor their covariance.

Now we lose both. We have so many readings that we [solve with products](#gp-cg) and have no factor. And our question looks at the sample in places that we don't know yet.

### Running example: The buoy that stopped sending

Thousands of buoys drift through the oceans to measure the currents [@lumpkin2017]. Each one hangs on a {term}`drogue <Drogue>`, a large sock 15 m below the surface, so it goes with the water and not with the wind. We take number 6801911, in the Tasman Sea between Australia and New Zealand. Here the East Australian Current leaves the coast and breaks up into large eddies [@oke2019].

The buoy never stopped sending, we only pretend. We take its message from 10 November 2023, hide everything after it, and try to say where it is over the next 20 days. What we may use is the height of the sea along the tracks of seven satellites [@cmems_l3_sla], also from the days after the last message. An eighth one, Jason-3, is kept for [the test](#gp-pathwise-test). So this isn't a forecast. It is the question of somebody who wants to find an instrument that is already lost.

::::{figure}
:label: fig-gp-pathwise-data

:::{anywidget} figures/samples.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the Tasman Sea between 150 and 165 degrees east. Coloured lines are the heights of the sea along satellite tracks within five days. Three buoys start close together near 154 degrees east and 34 degrees south, and in 20 days one goes far to the east, one stays near, and one goes back to the coast"
}
:::

The real readings and the real buoys. First guess where the buoy goes. Then look at the answer, and at its two neighbours. A dotted line is a gap of some days in the messages.
::::

On that day two other buoys were 39 and 74 km away. Twenty days later the three are between 446 and 948 km from each other. So a small error at the start, or in the currents, becomes a very large one at the end. This is why one route is not an answer.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings from 5 November to 5 December, one every 20 km | $N$ | 14,729 | — |
| Passes of the seven satellites | | 289 | — |
| Mean of the readings | $m$ | 86 | cm |
| Smallest and largest height | | 23, 167 | cm |
| Distance from the last message after 20 days | | 679 | km |
| The way that it really made | | 1,490 | km |
| Buoys in the box with a drogue on that day | | 17 | — |

Each reading is the mean of three in a row. The matrix $\mat{A}$ of these readings needs 1.7 GB. With all 44,491 single readings it would be 16 GB, which is all the memory of a good laptop, and we would still have to factor it.

:::{dropdown} Code: download the readings

```python
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import netCDF4
import numcodecs
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

SEA = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
FOLDER = (
    "native/SEALEVEL_GLO_PHY_L3_MY_008_062/"
    "cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2023/{}/"
)
BUOYS = "https://noaa-oar-hourly-gdp-pds.s3.amazonaws.com/experimental"
BUOYS += "/gdp6h_ragged_dec24.zarr"
SATELLITES = ("alg", "c2n", "h2b", "s3a", "s3b", "s6a-lr", "swon")
# day 0, the last message of the buoy
LAST = pd.Timestamp("2023-11-10")


# user
def read(address: str) -> bytes:
    with urllib.request.urlopen(address) as answer:
        return answer.read()


# user
# one day of one satellite in the box 150 to 165° E, 40 to 28° S
def one_day(raw: bytes) -> pd.DataFrame:
    with netCDF4.Dataset("memory", memory=raw) as nc:
        day, lon, lat, anomaly, mean = (
            np.ma.filled(nc[name][:].astype(float), np.nan)
            for name in ("time", "longitude", "latitude", "sla_unfiltered", "mdt")
        )
    day = day - (LAST - pd.Timestamp("1950-01-01")).days
    table = pd.DataFrame({"day": day, "lon": lon, "lat": lat})
    # height of the sea above the geoid, cm
    table["height"] = 100 * (anomaly + mean)
    inside = table["lon"].between(150, 165) & table["lat"].between(-40, -28)
    return table[inside & table["day"].between(-5, 25)].dropna()


# three readings in a row (about 20 km) become one
passes = []
for satellite in SATELLITES:
    keys = []
    for month in ("11", "12"):
        prefix = FOLDER.format(satellite, month)
        listing = read(f"{SEA}?list-type=2&prefix={prefix}").decode()
        keys += re.findall(r"<Key>(.*?)</Key>", listing)
    keys = [key for key in keys if "20231104" < key.split("_")[-2] < "20231206"]
    # download in threads, but open one after the other: netCDF4 needs this
    with ThreadPoolExecutor(12) as pool:
        raw = list(pool.map(lambda key: read(f"{SEA}/{key}"), sorted(keys)))
    track = pd.concat([one_day(day) for day in raw])
    number = (track["day"].diff().abs() > 0.01).cumsum()
    threes = track.groupby(number).cumcount() // 3
    groups = track.groupby([number.rename("pass"), threes.rename("part")])
    passes.append(groups.mean()[groups.size() == 3])
heights = pd.concat(passes, ignore_index=True)


# user
# km east and north of 157.5° E, 34° S
def flat(lon, lat):
    return 111.32 * np.cos(np.radians(34)) * (lon - 157.5), 111.32 * (lat + 34)


# place and day of each reading
# (N, 3)
X = jnp.stack(
    [*flat(*heights[["lon", "lat"]].to_numpy().T), heights["day"].to_numpy()], axis=-1
)
level = heights["height"].mean()
# height minus the mean of the readings, cm
# (N,)
y = jnp.asarray((heights["height"] - level).to_numpy())
print(X.shape, round(level, 1))
```
:::

:::{dropdown} Code: the buoy

```python
# user
# one column of the drifter archive, or only the rows from a to b
def column(name: str, a: int = 0, b: int | None = None) -> np.ndarray:
    about = json.loads(read(f"{BUOYS}/{name}/.zarray"))
    codec, size = numcodecs.get_codec(about["compressor"]), about["chunks"][0]
    b = about["shape"][0] if b is None else b

    def chunk(i: int) -> np.ndarray:
        part = codec.decode(read(f"{BUOYS}/{name}/{i}"))
        for step in reversed(about["filters"] or []):
            part = numcodecs.get_codec(step).decode(part)
        return np.frombuffer(part, about["dtype"])

    start = a // size
    with ThreadPoolExecutor(12) as pool:
        rows = np.concatenate(list(pool.map(chunk, range(start, (b - 1) // size + 1))))
    return rows[a - start * size : b - start * size]


# the buoy with the WMO number 6801911, every six hours
which = int(np.flatnonzero(column("WMO") == 6801911)[0])
end = np.cumsum(column("rowsize").astype(int))
span = (int(end[which - 1]), int(end[which]))
day = (column("time", *span) - LAST.timestamp()) / 86400
keep = (day >= 0) & (day <= 20)
# (81, 2)
real = np.stack(flat(column("lon", *span) % 360, column("lat", *span)), axis=-1)[keep]
start = jnp.asarray(real[0])
```
:::

(gp-pathwise-idea)=
## The idea

**ELI5: the game master.** There are two ways to prepare a game in which somebody explores an unknown land. You can draw the whole map in advance, every village and every tree. This takes forever, and the players will see almost nothing of it. Or you make up a few **rules**, and when the players walk somewhere, the rules tell you what is there. If they come back later, the same rules give the same answer. So the land feels real, and you never had to draw it.

A sample from a Gaussian process can be made in the same way. We don't draw values on a map, we draw a recipe: some random waves, and one weight for each reading. Whoever wants to know the height at a place applies the recipe there. And for a second possible sea we need a second recipe, not a second map.

:::{prf:algorithm} Pathwise samples
:label: gp-pathwise-alg

**Input:** readings $\vect{y}$ with a known noise, a stationary kernel, and a solver that only needs products.

1. Draw the random waves of $S$ seas ([Step 2](#gp-pathwise-step-2)).
2. Read each sea at the places of the real readings, with its own noise. These are the pretend readings $\vect{y}_0^{(s)}$.
3. Solve once per draw for the weights $\vect{v}^{(s)}$, all in one batch ([Step 4](#gp-pathwise-step-4)).
4. Keep the waves and the weights. Together they are a function of place and time ([Step 5](#gp-pathwise-step-5)).
5. Use this function as if it were the real sea ([Step 6](#gp-pathwise-step-6)), and count the answers ([Step 7](#gp-pathwise-step-7)).

**Output:** $S$ possible seas that we can evaluate and differentiate anywhere.
:::

(gp-pathwise-model)=
## The model

:::{prf:assumption} The height of the sea is a Gaussian process in space and time
:label: gp-pathwise-a1
:enumerator: A1

Let's assume that the height at the place and day $\vect{x} = (x_\text{E}, x_\text{N}, t)$ is a mean $m$ plus a random part $\eta$, both in cm:

$$
\eta \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = \sigma^2 \left( 1 + \sqrt{5} \rho + \frac{5}{3} \rho^2 \right) \exp\left( -\sqrt{5} \rho \right)
$$

$$
\rho^2 = \frac{(x_\text{E} - x_\text{E}')^2 + (x_\text{N} - x_\text{N}')^2}{\ell^2} + \frac{(t - t')^2}{\tau^2}
$$ (gp-pathwise-eq-kernel)

where $\sigma$ is the typical size in cm, $\ell$ the reach in km and $\tau$ the memory in days. This is a Matérn-5/2. It is smooth enough to have a slope everywhere, and the slope itself is smooth enough for a buoy to follow it.
:::

:::{aside}
**A1 breaks** next to the coast. There the East Australian Current is a narrow jet that is always in the same place, and not a random eddy.
:::

:::{prf:assumption} Each reading is one height plus its own noise
:label: gp-pathwise-a2
:enumerator: A2

$$
\vect{y} = \eta(\mat{X}) + \gvect{\varepsilon}
$$

$$
\gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \sigma_\varepsilon^2 \mat{I})
$$ (gp-pathwise-eq-reading)

where $\mat{X} \in \mathbb{R}^{N \times 3}$ holds the places and days, and the readings $\vect{y} \in \mathbb{R}^{N}$ have the mean $m$ taken off.
:::

:::{aside}
**A2 breaks** if a whole pass is too high or too low. In [4.3](#gp-spacetime) we looked for this and found almost nothing.
:::

:::{prf:assumption} The buoy goes with the geostrophic current
:label: gp-pathwise-a3
:enumerator: A3

Let's assume that the pressure of a slope and the rotation of the Earth are in balance, and that the buoy follows this current:

$$
\frac{d \vect{p}}{dt} = \vect{c}(\vect{p}, t)
$$

$$
\vect{c} = \frac{g}{f_\text{c}} \begin{bmatrix} -\partial \eta / \partial x_\text{N} \\ \partial \eta / \partial x_\text{E} \end{bmatrix}
$$ (gp-pathwise-eq-current)

where $\vect{p}(t) \in \mathbb{R}^2$ is the place of the buoy, $g$ is gravity and $f_\text{c}$ the Coriolis parameter, which is negative in the south.
:::

:::{aside}
**A3 breaks** in strong wind, which moves the upper 15 m on its own, and in small and fast eddies, where the water also feels that it goes round a curve.
:::

The slope is what counts here, not the height. With [A1](#gp-pathwise-a1) it is also a Gaussian, and its size in each direction is $\sqrt{5/3} \, \sigma / \ell$. The [best settings](#gp-pathwise-result) for our readings are $\sigma = 15.1$ cm, $\ell = 85$ km, $\tau = 6.4$ days and $\sigma_\varepsilon = 1.6$ cm. Then a typical slope is 0.23 cm per km, and at 34° S this gives 0.28 m/s in each direction. This is reasonable for these eddies.

As in the whole chapter, $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$ is the covariance of the readings.

(gp-pathwise-step-1)=
### Step 1: One route is not enough

Uses [A3](#gp-pathwise-a3).

The first idea is to take the best map $\mu$, compute its currents, and let the buoy go. Two things go wrong.

**The best map is too calm.** It is the average of all seas that agree with the readings, and between the tracks these seas have eddies in different places. So the average has weak slopes there. We can say how weak. For the current at one place,

$$
\mathbb{E}\left[ \lVert \vect{c} \rVert^2 \right] = \lVert \mathbb{E}[\vect{c}] \rVert^2 + \op{tr} \operatorname{Cov}[\vect{c}]
$$ (gp-pathwise-eq-calm)

The left side is what the water really does, on average. The best map only has the first term on the right. So on average its currents are too slow, at every place, and by exactly the part that we are not sure about.

**The average route is not the route of the average.** The buoy asks for the current at the place where it is, and this place depends on all currents before:

$$
\vect{p}(t) = \vect{p}(0) + \int_0^t \vect{c}\big( \vect{p}(t'), t' \big) \, dt'
$$ (gp-pathwise-eq-route)

The current is inside itself. So the route is not a linear function of the sea, and we can't push the mean and the covariance through it, as we did in [3.2](#gp-linear). We have to sail on each sea separately.

::::{figure}
:label: fig-gp-pathwise-routes

:::{anywidget} figures/samples.mjs
:css: figures/start.css

{
  "figure": "routes",
  "alt": "A pretend sea of 600 by 600 km with eight satellite tracks. A buoy starts at a circle. The blue route on the best map is one line. Thirty orange routes on thirty possible seas start together and end spread over a large area"
}
:::

A pretend sea, which doesn't change in time, so that your browser can do it. Tap the map to start the buoy somewhere else, and compare a start on a track with one between two tracks.
::::

Try a few places. Sometimes all buoys stay together, and sometimes they split into two groups because there is a point where the current divides. An error bar around the blue route would not tell you this.

(gp-pathwise-step-2)=
### Step 2: Make a random sea out of waves

Uses [A1](#gp-pathwise-a1).

So we need a sample that we can ask anywhere. If we drew it on a table first, we would need a fine one. With a cell of 10 km and a step of 6 hours, our box has 1.5 million cells, and the covariance of the posterior between them needs 18,000 GB. The draw with an FFT from [7.2](#gp-matheron-step-4) could still make such a table from the prior, but then the buoy sails between the cells and we have to interpolate slopes.

Here is a better way. Every stationary kernel is an average over waves ([chapter 5](#gp-ch5)). So take $F$ waves with random directions and lengths, and add them up [@rahimi2007]:

$$
\eta_0(\vect{x}) = \sigma \sqrt{\frac{2}{F}} \sum_{i=1}^{F} w_i \cos(\gvect{\omega}_i^\top \vect{x} + b_i)
$$

$$
w_i \sim \mathcal{N}(0, 1)
$$

$$
b_i \sim \mathcal{U}(0, 2\pi)
$$ (gp-pathwise-eq-waves)

These are {term}`random Fourier features <Random Fourier features>`. The wavenumbers $\gvect{\omega}_i \in \mathbb{R}^3$ come from the spectrum of the kernel. For the Matérn-5/2 this is a Student-t distribution with 5 degrees of freedom, so we divide a Gaussian by the root of a random number:

$$
\gvect{\omega}_i = \op{diag}(\ell, \ell, \tau)^{-1} \, \vect{g}_i \sqrt{\frac{5}{q_i}}
$$

$$
\vect{g}_i \sim \mathcal{N}(\vect{0}, \mat{I}_3)
$$

$$
q_i \sim \chi^2_5
$$ (gp-pathwise-eq-spectrum)

This is a formula, not a table. We store $5F$ numbers, and it has a value and a slope at every place and every time.

(gp-pathwise-step-3)=
### Step 3: How many waves are enough?

Uses [Eq. %s](#gp-pathwise-eq-waves).

It sounds like an approximation that gets better with $F$. It is, but not in the way you may think. Let's compute the covariance of the heights at two places. The weights $w_i$ are independent, so only the products of a wave with itself are left. The random phase $b_i$ removes the sum of the angles:

$$
\operatorname{Cov}[\eta_0(\vect{x}), \eta_0(\vect{x}')] = \frac{2 \sigma^2}{F} \sum_{i=1}^{F} \mathbb{E}\left[ \cos(\gvect{\omega}_i^\top \vect{x} + b_i) \cos(\gvect{\omega}_i^\top \vect{x}' + b_i) \right]
$$

$$
\operatorname{Cov}[\eta_0(\vect{x}), \eta_0(\vect{x}')] = \sigma^2 \, \mathbb{E}\left[ \cos(\gvect{\omega}^\top (\vect{x} - \vect{x}')) \right] = k(\vect{x}, \vect{x}')
$$ (gp-pathwise-eq-exact)

The number of waves is gone! The covariance is exact for any $F$, even for a single wave. And since the correction in Step 4 is linear, the mean and the covariance of the corrected seas are also exact.

So what do more waves buy? The **shape**. One wave with a random height is not a Gaussian process, it is just a wave. The sum becomes Gaussian by the central limit theorem, and we can say how fast. The excess kurtosis tells how often a value is far out, and it is zero for a Gaussian. For a height and for a slope it is

$$
\kappa_\text{height} = \frac{3}{2F}
$$

$$
\kappa_\text{slope} = \frac{75}{2F}
$$ (gp-pathwise-eq-kurtosis)

The slope needs 25 times more waves than the height. A slope comes mostly from the few short waves in the tail of the Student-t, and it takes many draws until there are enough of them. With $F = 1{,}024$ the kurtosis of the slope is 0.04, and this is what we use.

:::{admonition} New waves for each draw
:class: warning

In [Eq. %s](#gp-pathwise-eq-exact) we also took the average over the wavenumbers. So it only holds if each draw gets **its own** waves. It is tempting to draw the waves once and to change only the weights $w_i$, because then we compute the cosines once. But then all seas have the same directions and lengths, some places vary too much, others too little, and more draws don't help. `PathwiseSampler` takes new waves for each draw.
:::

::::{figure}
:label: fig-gp-pathwise-waves

:::{anywidget} figures/samples.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "A curve of random height along 900 km that is a single cosine for one wave and looks like a random sea for many waves. Two other views show the spread over many seas, which is flat at 15 cm with new waves for each sea and uneven when all seas share the same waves"
}
:::

Start with one wave and add more. Then compare the spread over many seas with new waves and with the same ones.
::::

:::{dropdown} Where do 3/2 and 75/2 come from?

For fixed waves and phases, a height is Gaussian with the variance $V = \frac{2 \sigma^2}{F} \sum_i \cos^2(\cdot)$. A Gaussian with a random variance has the kurtosis $3 \op{Var}[V] / \mathbb{E}[V]^2$. The variance of $\cos^2$ with a random phase is $1/8$, so

$$
\kappa_\text{height} = 3 \cdot \frac{4}{F} \cdot \frac{1}{8} = \frac{3}{2F}
$$

For a slope, each term is $\omega^2 \sin^2(\cdot)$. With 5 degrees of freedom, $\mathbb{E}[\omega^4] = 9 \, \mathbb{E}[\omega^2]^2$, and $\mathbb{E}[\sin^4] = 3/8$ is $3/2$ times the square of $\mathbb{E}[\sin^2]$. This gives

$$
\kappa_\text{slope} = \frac{3}{F} \left( 9 \cdot \frac{3}{2} - 1 \right) = \frac{75}{2F}
$$

For a Matérn-3/2 the $\mathbb{E}[\omega^4]$ is infinite, and the slope gets Gaussian only very slowly.
:::

(gp-pathwise-step-4)=
### Step 4: One solve per draw

Uses [A2](#gp-pathwise-a2) and [Eq. %s](#gp-matheron-eq-rule).

Now the waves have to learn about the satellites. This is Matheron's rule from [7.2](#gp-matheron-step-3): read the random sea like the real one, and add the best guess for the miss. For the draw $s$,

$$
\vect{y}_0^{(s)} = \eta_0^{(s)}(\mat{X}) + \gvect{\varepsilon}_0^{(s)}
$$

$$
\mat{A} \vect{v}^{(s)} = \vect{y} - \vect{y}_0^{(s)}
$$ (gp-pathwise-eq-weights)

In 7.2 we factored $\mat{A}$ once, and then each draw was cheap. Here we have no factor, only products and [conjugate gradients](#gp-cg-step-2). They give the solution for one right side and nothing else, so each draw needs its own solve. This is the "one solve per draw" of the title.

That sounds expensive: for 100 seas we do 101 solves. But look at what costs time. We never store $\mat{A}$, so in each step we compute all $N^2$ values of the kernel again. These values don't depend on the draw. We stack the right sides in a matrix and do all solves side by side,

$$
\mat{A} \begin{bmatrix} \vect{v}^{(1)} & \cdots & \vect{v}^{(S)} \end{bmatrix} = \begin{bmatrix} \vect{y} - \vect{y}_0^{(1)} & \cdots & \vect{y} - \vect{y}_0^{(S)} \end{bmatrix}
$$ (gp-pathwise-eq-batch)

and then one pass over the kernel serves all of them. The [preconditioner](#gp-cg-step-4) is also built only once, because it depends on $\mat{A}$ and not on the right side.

::::{figure}
:label: fig-gp-pathwise-solves

:::{anywidget} figures/samples.mjs
:css: figures/start.css

{
  "figure": "solves",
  "alt": "The residual of nine solves against the number of products on a logarithmic scale. One blue line for the readings and eight orange lines for draws go down together"
}
:::

Nine solves on the pretend sea, without a preconditioner. Move the tolerance, and see when the last one is done and how wrong the heights are.
::::

When do we stop? The error of a solve goes into the sample, and it is there in **every** draw, so more draws don't average it away. The [bound from 8.1](#gp-cg-step-3) holds for each of them: a height is wrong by at most $\sigma \lVert \vect{r}^{(s)} \rVert / \sigma_\varepsilon$, where $\vect{r}^{(s)}$ is the residual. In practice it is far smaller. If you can't afford to solve that well, [8.6](#gp-stopping) counts the missing work in the error bar, and [8.5](#gp-sdd) gets the same weights with random rows instead of full products.

(gp-pathwise-step-5)=
### Step 5: A sample that is a function

Uses [Eq. %s](#gp-pathwise-eq-waves) and [Eq. %s](#gp-pathwise-eq-weights).

Now we put the two parts together. In 7.2 the correction was a vector for the places of the map. But $\vect{v}^{(s)}$ doesn't know anything about a map, it has one number for each **reading**. So we can write the correction for any $\vect{x}$:

:::{important} A pathwise sample
$$
\eta^{(s)}(\vect{x}) = \underbrace{\sigma \sqrt{\frac{2}{F}} \sum_{i=1}^{F} w_i^{(s)} \cos\big( \gvect{\omega}_i^{(s)\top} \vect{x} + b_i^{(s)} \big)}_{\text{random waves}} + \underbrace{\sum_{n=1}^{N} k(\vect{x}, \vect{x}_n) \, v_n^{(s)}}_{\text{what the readings say}}
$$ (gp-pathwise-eq-sample)

is one possible sea at every place and every time. After the solve, one value costs $F + N$ terms.
:::

The idea to use waves for the prior and the kernel for the correction is from @wilson2020, and it is the main tool of pathwise conditioning [@wilson2021]. Far from all readings the second sum is zero, and we see only the waves. Close to a reading it wins. And because both parts are formulas, we also have the slope. We don't need finite differences, JAX does it for us:

$$
\nabla \eta^{(s)}(\vect{x}) = -\sigma \sqrt{\frac{2}{F}} \sum_{i=1}^{F} w_i^{(s)} \sin\big( \gvect{\omega}_i^{(s)\top} \vect{x} + b_i^{(s)} \big) \, \gvect{\omega}_i^{(s)} + \sum_{n=1}^{N} v_n^{(s)} \, \nabla k(\vect{x}, \vect{x}_n)
$$ (gp-pathwise-eq-slope)

This is the current of [Eq. %s](#gp-pathwise-eq-current), up to a factor and a quarter turn.

:::{dropdown} Code: draw one hundred seas

```python
import kernellib as kl
import pyrox_gp as px

# the best settings: size and noise in cm, reach in km, memory in days
theta = {"size": 15.1, "reach": 84.6, "memory": 6.43, "noise": 1.58}

# today (kernellib)
# k(ρ) = σ² (1 + √5 ρ + 5ρ²/3) exp(−√5 ρ),  ρ² = d²/ℓ² + Δt²/τ²
kernel = kl.Matern(
    variance=theta["size"] ** 2,
    lengthscale=jnp.array([theta["reach"], theta["reach"], theta["memory"]]),
    nu=2.5,
)
# today (pyrox-gp)
# preconditioned conjugate gradients, K is never stored
solver = px.matfree_solver(rank=400, rtol=1e-2, key=jax.random.key(0))
prior = px.GPPrior(kernel=kernel, X=X, solver=solver, matrix_free=True)
# v = A⁻¹ y, one solve for the best map
posterior = prior.condition(y, jnp.asarray(theta["noise"] ** 2))
# v⁽ˢ⁾ = A⁻¹ (y − y₀⁽ˢ⁾), one hundred more in one batch
sampler = px.PathwiseSampler(posterior, n_features=1024)
paths = sampler.sample_paths(jax.random.key(1), n_paths=100)
# every draw at any place and day, for example at the last message
# (draws, 1)
print(level + paths(jnp.array([[*start, 0.0]])))
```

`paths` is one object with the waves and the weights of all draws. You can call it as often as you like, and the same place always gives the same answer.
:::

:::{dropdown} Code: the current of one sea

```python
import equinox as eqx

# what belongs to one draw: its weights v⁽ˢ⁾ and its waves (ω, b, w)
own = lambda p: (p.correction_weights, p.omega, p.phase, p.feature_weights)


# user
# η⁽ˢ⁾(x), one draw at one place and day
# (3,) → ()
def height(parts, x):
    one = eqx.tree_at(own, paths, tuple(part[None] for part in parts))
    return one(x[None])[0, 0]


# user
# dx/dt = (g / f_c) (−∂η/∂north, ∂η/∂east), in km per day
# (3,) → (2,)
def current(parts, place, day):
    east, north, _ = jax.grad(height, argnums=1)(parts, jnp.append(place, day))
    latitude = jnp.radians(-34 + place[1] / 111.32)
    coriolis = 2 * 7.2921e-5 * jnp.sin(latitude)
    # a km on our flat map against a km on the globe
    stretch = jnp.cos(jnp.radians(34)) / jnp.cos(latitude)
    # cm per km is 1e-5, and m/s is 86.4 km per day
    speed = 86.4 * 9.81 / coriolis * 1e-5 * stretch
    return speed * jnp.stack([-north, east])
```

`paths(X)` evaluates **every** draw at **every** place. Here each draw has its own buoy, so we take the draws apart first and look at one place for each.
:::

(gp-pathwise-step-6)=
### Step 6: Let the buoys go

Uses [A3](#gp-pathwise-a3) and [Step 5](#gp-pathwise-step-5).

Each sea gets its own buoy, and all of them start at the last message. Then we take small steps along the current. We use the Runge–Kutta method of order 4, which looks at the current four times in each step:

$$
\vect{p}_{j+1} = \vect{p}_j + \frac{h}{6} \left( \vect{k}_1 + 2 \vect{k}_2 + 2 \vect{k}_3 + \vect{k}_4 \right)
$$ (gp-pathwise-eq-rk)

where $h$ is 3 hours, and $\vect{k}_1$ to $\vect{k}_4$ are the currents at the beginning, twice in the middle, and at the end of the step.

This is where the function pays off. For 100 buoys and 20 days we need the current at 64,000 places, and we learn each of them only when a buoy gets there. This is $10^9$ terms in total, about as much as five passes over the kernel in one of our solves. On a table we would have computed 1.5 million cells for each sea, and most of them for nobody.

:::{dropdown} Code: sail for 20 days

```python
STEP, DAYS = 0.125, 20


# user
# one step of Runge–Kutta 4 along the current of one draw
# rest: a second current at the beginning, the middle and the end of the step
def advance(parts, place, day, rest):
    k1 = current(parts, place, day) + rest[0]
    k2 = current(parts, place + 0.5 * STEP * k1, day + 0.5 * STEP) + rest[1]
    k3 = current(parts, place + 0.5 * STEP * k2, day + 0.5 * STEP) + rest[1]
    k4 = current(parts, place + STEP * k3, day + STEP) + rest[2]
    return place + STEP * (k1 + 2 * k2 + 2 * k3 + k4) / 6


# user
# every draw carries its own buoy, all from the same start
# rest: (half steps + 1, draws, 2) → (draws, steps, 2)
@eqx.filter_jit
def drift(parts, start, rest):
    def move(places, now):
        day, extra = now
        places = jax.vmap(advance, in_axes=(0, 0, None, 1))(parts, places, day, extra)
        return places, places

    begin = jnp.broadcast_to(start, (parts[0].shape[0], 2))
    days = STEP * jnp.arange(round(DAYS / STEP))
    extras = jnp.stack([rest[:-2:2], rest[1:-1:2], rest[2::2]], axis=1)
    _, routes = jax.lax.scan(move, begin, (days, extras))
    return jnp.swapaxes(routes, 0, 1)


half_steps = 2 * round(DAYS / STEP) + 1
# only the slope of the sea moves the buoys
routes = drift(own(paths), start, jnp.zeros((half_steps, 100, 2)))
```
:::

(gp-pathwise-step-7)=
### Step 7: Where to send the ship

Uses [Step 6](#gp-pathwise-step-6).

On each day we now have a cloud of $S$ places. To get a probability for every place, we blur the cloud: we put a small Gaussian on each buoy and add them up,

$$
p(\vect{p} \mid \vect{y}) \approx \frac{1}{S} \sum_{s=1}^{S} \mathcal{N}\big( \vect{p} \mid \vect{p}^{(s)}(t), \, S^{-1/3} \, \mat{\Sigma}_p \big)
$$ (gp-pathwise-eq-density)

where $\mat{\Sigma}_p$ is the covariance of the cloud, so the blur gets smaller with more draws. A ship should start where this density is highest. So we lower a threshold until the area above it holds 90 % of the cloud. This is the smallest area with this probability, and it can have a strange shape or two separate parts.

:::{dropdown} Code: the area to search

```python
from scipy.stats import gaussian_kde


# user
# the smallest area with a share p of the buoys, km²
# (draws, 2) →
def search(places, p=0.9, cell=5.0):
    cloud = gaussian_kde(places.T)
    # a place adds to the density at itself, and we take this off again
    itself = 1 / (2 * np.pi * np.sqrt(np.linalg.det(cloud.covariance)))
    own = (cloud(places.T) * len(places) - itself) / (len(places) - 1)
    low, high = places.min(axis=0) - 100, places.max(axis=0) + 100
    axes = [np.arange(a, b, cell) for a, b in zip(low, high, strict=True)]
    grid = np.stack(np.meshgrid(*axes)).reshape(2, -1)
    return cell**2 * np.sum(cloud(grid) > np.quantile(own, 1 - p))


print(search(np.asarray(routes[:, -1])), "km² to search on day 20")
```

For the results below we use 500 draws, since a cloud of 100 has rough edges. This costs more memory, but not more passes over the kernel.
:::

(gp-pathwise-result)=
## What we get

We choose the settings by the score of [chapter 1](#gp-start), as always. For all readings at once each step of the search would need a factor and an inverse, so we cut the box in six parts, and add up their scores.

| Setting | Symbol | Best value | Unit |
|:--|:--|--:|:--|
| Size | $\sigma$ | 15.1 ± 0.4 | cm |
| Reach | $\ell$ | 84.6 ± 1.4 | km |
| Memory | $\tau$ | 6.4 ± 0.1 | days |
| Noise of a reading | $\sigma_\varepsilon$ | 1.58 ± 0.02 | cm |

The error bars are small because there are so many readings, and because the model believes that the whole sea is the same. It isn't. If each part gets its own settings, the size goes from 6 cm in the quiet southeast to 25 cm near the coast, and the memory from 5 to 15 days. The reach is similar everywhere, between 70 and 99 km.

Now we draw 500 seas and let the buoy go on each of them. From here on, all distances are the ones on our flat map, so the 679 km from above are 671 km.

::::{figure}
:label: fig-gp-pathwise-cloud

:::{anywidget} figures/samples.mjs
:css: figures/start.css

{
  "figure": "cloud",
  "alt": "A map of the Tasman Sea with a cloud of 500 orange dots, a blue route on the best map and a green area that holds 90 percent of the cloud. With only the slope of the sea the cloud is a narrow band and the real buoy is outside. With a second random current the cloud is several times larger and the real buoy is inside it"
}
:::

The real buoy, and where 500 possible seas would take it. Start with "only the slope of the sea", go through the days, and then show the real buoy.
::::

| Buoy 6801911, only the slope of the sea | Day 5 | Day 10 | Day 20 |
|:--|--:|--:|--:|
| It stays, distance to the real buoy, km | 419 | 481 | 671 |
| Best map, distance to the real buoy, km | 46 | 154 | 326 |
| Middle of the cloud, distance to the real buoy, km | 51 | 172 | 198 |
| Area to search for 90 %, km² | 1,100 | 8,100 | 99,300 |
| Is the real buoy in this area? | no | no | no |

The routes are good. The buoy went 419 km in five days, and the map follows it to 46 km. But the cloud is much too sure of itself. A ship that searches these areas comes home without the buoy, on all three days. So something is missing, and we have to find out what.

(gp-pathwise-test)=
### Can we trust it?

There are three things that can be wrong, and we check them one by one.

**Are the samples right?** On every tenth reading we can compute the exact mean and spread of the current. We compare them with 4,000 samples, at 200 places and days.

| 1,473 readings, against the exact posterior | $F = 16$ | $F = 64$ | $F = 1{,}024$ | $F = 1{,}024$, the same waves for all |
|:--|--:|--:|--:|--:|
| Error of the mean current, in error bars | 0.015 | 0.016 | 0.015 | 0.018 |
| Error of the spread | 2.3 % | 1.8 % | 1.1 % | 20.7 % |
| Further away than three error bars (0.27 % for a Gaussian) | 1.50 % | 0.90 % | 0.34 % | 0.77 % |

With 4,000 samples we expect errors of 0.016 and 1.1 % by chance alone. So the mean is right in every case, as [Step 3](#gp-pathwise-step-3) says. With new waves for each draw the spread is right too. It is a bit harder to measure with few waves, because some draws are far out. With 64 waves this happens three times more often than for a Gaussian, and with 1,024 it is almost normal. If all draws share their waves, the spread is wrong by 21 %, and here more draws don't help.

**Is the model of the sea right?** The satellite Jason-3 also flew over this box, and we have not used it anywhere. We predict its 2,227 readings from the other seven.

| Jason-3 | All | West of 153° E | East of it |
|:--|--:|--:|--:|
| Its heights vary by, cm | 18.7 | 22.7 | 17.6 |
| Typical miss of the best map, cm | 3.6 | 5.9 | 3.2 |
| Error bar, cm | 3.3 | 3.4 | 3.3 |
| Inside two error bars | 93 % | 82 % | 95 % |

This is good in the open sea. Close to the coast the error bars are too small, because the strong jet there breaks [A1](#gp-pathwise-a1). Our buoy starts at 154.6° E, so this is not the main problem.

**Does the buoy follow the slope?** Here is the problem. We take the other 16 buoys that still had a drogue, and compare their real speed with the current of the best map at the same place and time. The difference is 0.18 m/s in each direction, and the seas explain only 37 % of its variance. The rest is what [A3](#gp-pathwise-a3) leaves out: the wind, the tides, and eddies that are too small for the satellites.

So we give each buoy a second random current, on top of the one from its sea. It has the covariance

$$
\operatorname{Cov}\left[ c_\text{rest}(t), c_\text{rest}(t') \right] = \sigma_\text{rest}^2 \exp\left( -\frac{|t - t'|}{\tau_\text{rest}} \right)
$$ (gp-pathwise-eq-rest)

for each direction. We choose its size and memory so that it fills the gap between the real speeds and the seas, now, half a day later and a day later. For our buoy, the other 16 give $\sigma_\text{rest} = 0.15$ m/s and $\tau_\text{rest} = 0.8$ days. The same holds for all buoys: its second current never sees the buoy that it is tested on.

:::{dropdown} Code: a second random current

```python
# from the other 16 buoys: km a day in each direction, and days
SIZE, FORGET = 13.1, 0.77


# user
# random currents that forget: covariance SIZE² exp(−|t − t′| / FORGET)
# → (half steps + 1, draws, 2)
def forgetful(key, draws):
    keep = jnp.exp(-0.5 * STEP / FORGET)
    noise = SIZE * jax.random.normal(key, (half_steps, draws, 2))

    def move(before, new):
        now = keep * before + jnp.sqrt(1 - keep**2) * new
        return now, now

    _, after = jax.lax.scan(move, noise[0], noise[1:])
    return jnp.concatenate([noise[:1], after])


routes = drift(own(paths), start, forgetful(jax.random.key(2), 100))
print(search(np.asarray(routes[:, -1])), "km² to search on day 20")
```
:::

| Buoy 6801911, with the second current | Day 5 | Day 10 | Day 20 |
|:--|--:|--:|--:|
| Middle of the cloud, distance to the real buoy, km | 133 | 265 | 295 |
| Area to search for 90 %, km² | 42,000 | 183,000 | 518,000 |
| Is the real buoy in this area? | yes | yes | yes |

The cloud is now honest, but it is also huge. After 20 days it is as large as Spain.

One buoy can be right by luck, so we do the same for all 17 buoys in the box. We compare with two simple guesses that don't need a satellite: the buoy stays where it was, or it goes on as on its last day.

::::{figure}
:label: fig-gp-pathwise-trust

:::{anywidget} figures/samples.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "The median distance to the real buoy grows with the days for four methods. Going on as before is by far the worst after a few days, and the best map is the closest on most days. A second view shows that the areas from the slope alone hold far fewer real buoys than they should, and the ones with a second current follow the dashed line of an honest cloud"
}
:::

All 17 buoys. In the second view, an honest cloud follows the dashed line.
::::

| 17 buoys (13 on day 5) | Day 1 | Day 5 | Day 10 | Day 20 |
|:--|--:|--:|--:|--:|
| **Distance to the real buoy, median, km** | | | | |
| It stays where it was | 29 | 56 | 96 | 239 |
| It goes on as before | 22 | 141 | 368 | 583 |
| Best map | 16 | 46 | 107 | 140 |
| Middle of the cloud, only the slope | 16 | 51 | 114 | 175 |
| Middle of the cloud, with the second current | 17 | 54 | 161 | 185 |
| **The same, mean, km** | | | | |
| It stays where it was | 38 | 110 | 191 | 272 |
| It goes on as before | 24 | 144 | 397 | 754 |
| Best map | 18 | 80 | 168 | 268 |
| Middle of the cloud, only the slope | 18 | 77 | 171 | 226 |
| Middle of the cloud, with the second current | 17 | 78 | 182 | 239 |
| **Real buoys inside the 90 % area** | | | | |
| Only the slope | 9 | 4 | 9 | 10 |
| With the second current | 15 | 12 | 15 | 16 |
| **Score of the whole cloud, mean, km** | | | | |
| Only the slope | 14 | 61 | 134 | 179 |
| With the second current | 13 | 55 | 129 | 165 |

The last two rows are the energy score: the mean distance between the draws and the real buoy, minus half the mean distance between two draws. For a single place it is just the distance, so we can compare it with the mean distance of the best map. Smaller is better.

There are three lessons here.

There are three lessons here.

- **If you want one place, the best map and the middle of the cloud are about as good.** For the typical buoy the best map is closer. But its few large misses are larger, so in the mean the middle of the cloud wins after two weeks. And neither is a miracle: around day 10, the guess that the buoy stays is as good for half of the buoys, since many of them only go round in an eddy.
- **If you want to know where to search, take the samples, and with the second current.** Over all days and buoys, the 90 % areas hold the real buoy in 90 % of the cases. With the slope alone it is 55 %.
- **The areas are large.** For the typical buoy it is 2,600 km² after one day, 8,000 after two and 109,000 after ten. So a search only makes sense in the first days.

The 17 buoys are not 17 independent tests. Some of them go round in the same eddy, and the days of one buoy hang together. One of them even leaves the box to the south after 15 days, where we have no readings. So we can say that the clouds are about right, but not to a few percent.

(gp-pathwise-cost)=
## What it costs

For $S$ seas from $N$ readings with $F$ waves, $J$ steps of conjugate gradients and $M$ places where somebody looks:

| | Factor ([7.2](#gp-matheron)) | One solve per draw |
|:--|--:|--:|
| Once | $N^3$ | $J N^2$ for the kernel |
| For each sea | $N^2$ | $J N^2$ for the sums, $N F$ for the waves |
| For each place in a sea | $N + F$ | $N + F$ |
| Largest matrix, 14,729 readings | 1.7 GB | 0.05 GB, the preconditioner with rank 400 |
| Largest matrix, all 44,491 readings | 16 GB | 0.14 GB |
| Time for 100 seas, 14,729 readings | 40 s | 245 s |

The memory is counted with 8 bytes per number, and the times are on four cores of a small server without a GPU. The 19 s that it takes to read 100 random seas at all places are in both of them. The solver stops at a residual of 1 %, after 91 products, and then a height is off by 0.2 cm typically and 0.9 cm at most. This is well below the noise of a reading.

So for our 14,729 readings the factor is six times faster, and if you have the 1.7 GB you should use it. This is no surprise: 91 passes over the whole matrix are more work than one factor of it, and the kernel is computed again in each of them. The solver wins when the matrix no longer fits. For all 44,491 single readings one pass takes 25 s, so 91 of them take 38 minutes, but on a machine that can't even store the matrix. The kernel passes are also the kind of work that a GPU does well.

(gp-pathwise-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-pathwise-a1), one kernel everywhere | the jet at the coast is not an eddy | the long-term mean height as $m(\vect{x})$. It is added to every sea, and its slope adds the mean current |
| [A1](#gp-pathwise-a1), known settings | you have few readings and many possible settings | draw the settings too, and a few seas for each of them, see below |
| [A1](#gp-pathwise-a1), a stationary kernel | the waves of [Step 2](#gp-pathwise-step-2) don't exist | another draw from the prior: an [FFT](#gp-matheron-step-4), or a [sparse factor](#gp-spacetime) |
| [A2](#gp-pathwise-a2), Gaussian noise | the readings are counts, or some are very wrong | Matheron's rule needs a Gaussian, so [replace the likelihood](#gp-zoo) first |
| [A3](#gp-pathwise-a3), only the slope moves the buoy | wind, tides, small eddies: always, as we saw | a second random current for the rest, as in [the test](#gp-pathwise-test) and in [Step 9 of the Kuroshio](#gp-many-physics) |
| $\mat{A}$ is easy enough for the solver | the noise is tiny, or the readings are very dense | a [better preconditioner](#gp-cg-step-4), or [inducing points](#gp-ch10) |

:::{dropdown} If you don't know the settings

The settings $\gvect{\theta}$ have a posterior too. If you have draws $\gvect{\theta}^{(1)}, \dots, \gvect{\theta}^{(S)}$ from it, for example from NUTS, then make one sea for each of them: new settings, new waves, new weights. The cloud then also contains what you don't know about $\gvect{\theta}$.

The price is that $\mat{A}$ now changes with the draw. The solves can't share their products any more, and each needs its own preconditioner. So take some settings, and a few seas for each. The waves and the weights have to use the **same** settings, otherwise the rule of 7.2 is broken.

For our 14,729 readings the settings are known to 2 %, so this isn't worth it. But say that we only had the 124 readings of two days within 200 km of the buoy. Then a draw with NUTS costs almost nothing, since the matrix is small:

```python
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

# little to learn from: the readings of two days within 200 km of the buoy
near = np.hypot(*np.asarray(X[:, :2] - start).T) < 200
near &= np.abs(np.asarray(X[:, 2])) < 1
noise = jnp.asarray(theta["noise"] ** 2)


# user
# size, reach and memory are unknown, the noise is not
def model(X, y):
    kernel = px.Matern(nu=2.5, input_dim=3)
    kernel.set_prior("variance", dist.LogNormal(jnp.log(15.0**2), 1.0))
    middle = jnp.log(jnp.array([100.0, 100.0, 8.0]))
    kernel.set_prior("lengthscale", dist.LogNormal(middle, 0.5))
    px.gp_factor("y", px.GPPrior(kernel=kernel, X=X, jitter=1e-6), y, noise)


nuts = MCMC(NUTS(model), num_warmup=300, num_samples=200, progress_bar=False)
nuts.run(jax.random.key(3), X[near], y[near])
draws = nuts.get_samples()


# user
# seas with one draw of the settings: the waves and the weights use the same ones
# → (seas, 2), the slope at the last message, cm per km
def slopes(key, variance, lengthscale, seas):
    kernel = kl.Matern(variance=variance, lengthscale=lengthscale, nu=2.5)
    fixed = px.GPPrior(kernel=kernel, X=X[near], jitter=1e-6)
    sampler = px.PathwiseSampler(fixed.condition(y[near], noise), n_features=1024)
    some = sampler.sample_paths(key, n_paths=seas)
    return jax.jacfwd(lambda x: some(x[None])[:, 0])(jnp.append(start, 0.0))[:, :2]


settings = draws["Matern.variance"], draws["Matern.lengthscale"]
keys = jax.random.split(jax.random.key(4), 200)
# 200 settings with 10 seas each, against 2,000 seas with the middle ones
unknown = jax.lax.map(lambda job: slopes(*job, 10), (keys, *settings))
known = slopes(keys[0], *(jnp.median(part, axis=0) for part in settings), 2000)
print("spread of the slope:", known.std(axis=0), unknown.reshape(-1, 2).std(axis=0))
```

The slope of the sea at the last message then has a spread of 0.131 cm per km to the east and 0.080 to the north. With the middle settings alone it is 0.122 and 0.081. So here it makes a difference of 7 % in one direction and none in the other, even with so few readings. But this is something that you only know after you tried.
:::

(gp-pathwise-which)=
## Which one to use

| Your question | Use |
|:--|:--|
| A value or an error bar at given places | the mean and the variance, from a [cache](#gp-caches) |
| A maximum, a count or a route on a map that you know in advance | [Matheron's rule on the map](#gp-matheron) |
| The next place depends on the sample: a drifting buoy, a search for the maximum | a function, this page |
| The maximum of an unknown function in as few measurements as possible | draw one function, measure at its maximum, repeat. It is called Thompson sampling, see the end of [this notebook](../notebooks/gp_pathwise.ipynb) and [18.1](#gp-bayes-opt) |
| As many readings as your memory can factor, here about 20,000 | the same function, with a factor instead of conjugate gradients |
| A grid with holes | the same rule, with the products of [8.4](#gp-holes) |
| Millions of readings | weights on [inducing points](#gp-decoupled) instead of the readings |

(gp-pathwise-end)=
## What to take away

A posterior sample doesn't have to be a list of numbers. If we write the prior as a sum of random waves, and the correction as a sum over the readings, then a sample is a small recipe that we can apply anywhere. All the work is in the weights, one solve per draw, and conjugate gradients do these solves together because they share the expensive part.

Two things are easy to get wrong. Give each draw its own waves, and then even few of them have the right covariance. And if you use the slope, take many more waves than for the height.

The best map told us one route, and for our buoy it was a good one. But it can't tell us how large the area is that we have to search. The samples can, and only after we compared them with other buoys and added what the slope of the sea doesn't know. After a few days they also say something that no route would: it is better to stay at home.

::::{dropdown} Words and symbols on this page

:::{glossary}
Random Fourier features
: A random function made of a finite number of waves, with wavenumbers drawn from the spectrum of a kernel.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $S$, $F$, $J$ | readings, draws, waves per draw, steps of the solver | — | — |
| $\vect{x}$, $\mat{X}$ | a place and a day, and the ones of all readings | $\mathbb{R}^{3}$, $\mathbb{R}^{N \times 3}$ | km, km, days |
| $\eta$, $m$ | height of the sea minus the mean, and the mean | $\mathbb{R}$ | cm |
| $\sigma$, $\ell$, $\tau$, $\sigma_\varepsilon$ | size, reach, memory, and noise of a reading | $\mathbb{R}$ | cm, km, days, cm |
| $\vect{y}$, $\mat{A}$ | readings minus the mean, and their covariance | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | cm, cm² |
| $\eta_0^{(s)}$, $\vect{y}_0^{(s)}$ | a sea from the prior, and its pretend readings | —, $\mathbb{R}^{N}$ | cm |
| $\gvect{\omega}_i$, $b_i$, $w_i$ | wavenumber, phase and weight of a wave | $\mathbb{R}^{3}$, $\mathbb{R}$, $\mathbb{R}$ | 1/km, 1/km, 1/day; —; — |
| $\vect{v}^{(s)}$, $\vect{r}^{(s)}$ | weights of the readings for one draw, and the residual of their solve | $\mathbb{R}^{N}$ | 1/cm, cm |
| $\vect{p}$, $\vect{c}$ | place of the buoy, and the current | $\mathbb{R}^{2}$ | km, km/day |
| $g$, $f_\text{c}$ | gravity, Coriolis parameter | $\mathbb{R}$ | m/s², 1/s |
| $\kappa_\text{height}$, $\kappa_\text{slope}$ | excess kurtosis of a height and of a slope, zero for a Gaussian | $\mathbb{R}$ | — |
::::
