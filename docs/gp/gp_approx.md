---
title: "1 · One posterior, three approximations"
subtitle: "Gaussian processes · when no form is cheap"
short_title: "Three approximations"
description: "What to give up when a Gaussian process is too large to solve exactly: ten days of sea level from seven satellites, the exact answer, and the three places where an approximation can go."
label: "gp-approx"
date: "2026-12-24"
keywords: ["Gaussian processes", "approximation", "sea level", "satellite altimetry", "pyrox"]
abbreviations:
  CG: Conjugate gradients
  FFT: Fast Fourier transform
  FITC: Fully independent training conditional
  VFE: Variational free energy
---

+++ {"part": "abstract"}

A Gaussian process has four exact forms, and each one is cheap for a certain kind of data. Satellite tracks over a patch of ocean are none of those kinds, so something has to be approximated, and there are only three things it can be: the solver, the model or the posterior.
[Part 1](#gp-approx) has the data, the exact answer and the three choices. Then we approximate [the solver](#gp-approx-solver), [the model](#gp-approx-simpler) and [the posterior](#gp-approx-posterior), one page each, and compare every map with the exact one. [The reference](#gp-approx-reference) has the words, symbols and checks. Every snippet was run on these data.

+++

(gp-approx-problem)=
## The problem

In [the introduction](#gp-start) we mapped the height of the sea along one ring of latitude, and we could do it in four ways that gave the same answer. That worked because we picked the ring with care: the readings were evenly spaced, they closed a circle, and they lay on a line. Real maps have none of this. A satellite draws slanted lines across the ocean, the next one draws other lines on another day, and we want the height everywhere in between.

### Running example: Seven satellites over a patch of the Southern Ocean

We stay in the same ocean and in the same ten days. This time we take a box of 1,000 by 800 km in the South Pacific, around the place where the ring had its lowest sea (230.5° E, 57.5° S), and every satellite that measured in it.

::::{figure}
:label: fig-gp-approx-tracks

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "tracks",
  "alt": "A box of ocean 1,000 km wide and 800 km high, with 3,990 satellite readings of sea level that arrive over ten days along slanted tracks"
}
:::

Press play to watch the ten days. Every dot is one reading, and its colour is the height of the sea compared with the mean of the readings. The tracks cross each other on different days, so neighbours in space can be a week apart in time. Notice the patches of one colour, 100 to 200 km wide. These are eddies and meanders of the current.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings | $N$ | 3,990 | — |
| from Jason-3, Sentinel-6 |  | 776, 773 | — |
| from Sentinel-3A, Sentinel-3B |  | 580, 568 | — |
| from CryoSat-2, SWOT (nadir), Haiyang-2B |  | 582, 538, 173 | — |
| Passes of a satellite over the box |  | 117 | — |
| Size of the box |  | 1,000 × 800 | km |
| Distance between two readings on one pass, about |  | 20 | km |
| Time covered, from 5 February 2024 |  | 9.9 | days |
| Mean of the readings, which we subtract |  | 3.2 | cm |
| Standard deviation of the readings |  | 11.8 | cm |
| Lowest and highest reading, before we subtract the mean |  | −36.9, 62.5 | cm |

The heights are {term}`sea level anomalies <Sea level anomaly>` from the unfiltered along-track product of the Copernicus Marine Service [@cmems_l3_sla], and nobody needs an account to download them. We keep every third reading of a pass. With 3,990 readings we can still afford the exact answer, which is the reason for this size: **an approximation is only worth studying where we can check it.** All readings of the whole ocean in the same ten days would be about 5.4 million, and there we can not.

:::{dropdown} Code: download the seven satellites and cut out the box

```python
import re
import urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np

jax.config.update("jax_enable_x64", True)

STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
PRODUCT = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2024/02/"
LON, LAT = 230.5, -57.477  # the middle of the box
START, DAYS = np.datetime64("2024-02-05"), 9.9156
DEGREE = np.pi * 6371.0 / 180  # km


# user
# one satellite's readings in the box: km east, km north, day, height (cm)
# str → (reading, 4)
def in_the_box(satellite: str, folder: Path = Path("altimetry")) -> np.ndarray:
    folder.mkdir(exist_ok=True)
    listing = f"{STORE}?list-type=2&prefix={PRODUCT.format(satellite)}"
    keys = re.findall(
        r"<Key>(.*?)</Key>", urllib.request.urlopen(listing).read().decode()
    )
    rows = []
    for key in sorted(keys)[3:15]:  # 4 to 15 February
        file = folder / Path(key).name
        if not file.exists():
            urllib.request.urlretrieve(f"{STORE}/{key}", file)
        with netCDF4.Dataset(file) as day:
            names = ("time", "latitude", "longitude", "sla_unfiltered")
            rows.append(
                np.stack([np.ma.filled(day[n][:].astype(float), np.nan) for n in names])
            )
    time, lat, lon, height = np.concatenate(rows, axis=1)
    time = time - (START - np.datetime64("1950-01-01")).astype(float)
    east = ((lon - LON + 180) % 360 - 180) * DEGREE * np.cos(np.radians(lat))
    north = (lat - LAT) * DEGREE
    inside = (abs(east) < 500) & (abs(north) < 400) & (0 <= time) & (time < DAYS)
    there = np.stack([east, north, time, 100 * height], axis=1)
    there = there[inside & np.isfinite(height)]
    # every third reading of each pass, so one every 20 km or so
    passes = np.split(there, np.flatnonzero(np.diff(there[:, 2]) > 0.01) + 1)
    return np.concatenate([one[::3] for one in passes])


names = ("j3n", "s6a-lr", "s3a", "s3b", "c2n", "h2b", "swon")
readings = np.concatenate([in_the_box(name) for name in names])
# km east, km north, day
# (N, 3)
where = jnp.asarray(readings[:, :3])
# y, the heights minus their mean
# (N,)
y = jnp.asarray(readings[:, 3] - readings[:, 3].mean())
```
:::

(gp-approx-idea)=
## The idea

**ELI5: what can you do when the honest calculation takes too long?** Say that you have to add up a very long supermarket bill in your head. You can 1) add the big prices first and stop when the total hardly changes, 2) round every price to a whole euro and add those exactly, or 3) keep the prices as they are and describe the bill by a few typical items. The first person is **not finished**, but knows how much is left. The second one is finished, but with **another bill**. The third one has the right bill and a **summary** of it.

Those are the three families, and every scalable Gaussian process method belongs to one of them (or combines them). It helps to look at where in the calculation each one cuts:

```text
   the bet                       the calculation                 the answer
   k(x, x′)  ───────────────►  (K + σ_ε² I)⁻¹ y  ───────────►  p(f ∣ y)
      │                               │                              │
      ▼                               ▼                              ▼
   MODEL                           SOLVER                        POSTERIOR
   change the bet,                 keep the bet,                 keep the bet,
   then solve it exactly           stop when close enough        look for a simpler answer
      │                               │                              │
      ▼                               ▼                              ▼
   nothing says                    a residual says               a bound says
   how wrong it is                 how much is left              how good the summary is
```

The last row is what this tutorial is about. All three can be made as accurate as we like, and all three make a mistake. What differs is **who tells you about the mistake**. So in every part we draw the same two plots next to each other: what the method knows about its own error, and how far its map really is from the exact one.

:::{prf:algorithm} How to approximate a Gaussian process, and know what you did
:label: gp-approx-alg-method

**Input:** places $\mat{X}$ and readings $\vect{y}$, a kernel $k$ with its settings $\gvect{\theta}$, and a budget of time and memory.

1. Write down the model that you mean ([Step 1](#gp-approx-step-1)) and what the exact answer needs ([Step 2](#gp-approx-step-2)).
2. If one of the four forms is cheap for these data, use it and stop here ([Step 3](#gp-approx-step-3)).
3. Choose what to give up: some accuracy of the solve ([Steps 4 to 6](#gp-approx-solver)), a part of the model ([Steps 7 to 9](#gp-approx-simpler)), or a part of the answer ([Steps 10 to 14](#gp-approx-posterior)).
4. Turn its one knob (steps, neighbours or inducing points) until the error is smaller than what you care about.
5. Check it on a piece of the data that is small enough to solve exactly.

**Output:** a map with error bars and a score, and the name of what was approximated.
:::

(gp-approx-model)=
## The model

Before we give anything up, we write down the model that we mean. It has one sentence about the ocean and one about the instruments, as in the introduction, but the sea may now change from day to day.

:::{prf:assumption} One stationary sea, in space and in time
:label: gp-approx-a1
:enumerator: A1

Let's assume the height $f$ is a {term}`Gaussian process <Gaussian process>` whose {term}`kernel <Kernel>` only looks at the distance $d$ in space and at the time $s$ between two readings:

$$
f \sim \mathcal{GP}(0, k_\theta)
$$

$$
k_\theta(d, s) = \sigma^2 \left( 1 + \frac{\sqrt{3} d}{\ell} \right) \exp\left( -\frac{\sqrt{3} d}{\ell} \right) \exp\left( -\frac{s}{\tau} \right)
$$ (gp-approx-eq-kernel)
:::

:::{aside}
**A1 breaks** where one part of the box is rougher than another, or when eddies travel instead of fading in place. Then let the settings change over the map, or let the kernel move with the current.
:::

:::{prf:assumption} Independent Gaussian noise
:label: gp-approx-a2
:enumerator: A2

Let's also assume that every reading is the height at its place and time plus an error, and that the errors are Gaussian, equally large, and do not know about each other.

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$
:::

:::{aside}
**A2 breaks** when a whole pass is shifted, or when an observation is not a number at all. [Step 14](#gp-approx-step-14) has an example of the second kind.
:::

(gp-approx-step-1)=
### Step 1: The bet, with four settings

Uses [A1](#gp-approx-a1) and [A2](#gp-approx-a2).

Each reading has a place and a time, so $\vect{x}_n \in \mathbb{R}^{3}$ holds the km east, the km north and the day. The kernel says how much two of them have in common, and it has these {term}`hyperparameters <Hyperparameters>`: the size of the bumps $\sigma$, their width $\ell$ (the {term}`lengthscale <Lengthscale>`), and the memory $\tau$, which is how many days it takes until a height has lost about two thirds of its connection to the past. The noise $\sigma_\varepsilon$ is the fourth.

:::{dropdown} Code: the kernel

```python
import kernellib as kl
import pyrox_gp as px

# σ (cm), ℓ (km), τ (days), σ_ε² (cm²)
size, lengthscale, memory, noise_var = 8.9, 61.0, 17.0, 2.23**2

# today (kernellib)
# k = σ² (1 + √3 d/ℓ) exp(−√3 d/ℓ) · exp(−|t − t′|/τ)
kernel = kl.Product(
    kl.ActiveDims(
        kl.Matern(nu=1.5, variance=size**2, lengthscale=lengthscale), dims=(0, 1)
    ),
    kl.ActiveDims(kl.Matern(nu=0.5, variance=1.0, lengthscale=memory), dims=(2,)),
)
```
:::

(gp-approx-step-2)=
### Step 2: What the exact answer needs

Uses [A1](#gp-approx-a1) and [A2](#gp-approx-a2).

We put the covariance of every pair of readings in a table $\mat{K} \in \mathbb{R}^{N \times N}$ and add the noise to its diagonal, so we will have:

$$
\mat{A} = \mat{K} + \sigma_\varepsilon^2 \mat{I}
$$

$$
\mu_* = \vect{k}_*^\top \mat{A}^{-1} \vect{y}
$$ (gp-approx-eq-mean)

$$
v_* = \sigma^2 - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*
$$ (gp-approx-eq-var)

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \vect{y}^\top \mat{A}^{-1} \vect{y} - \frac{1}{2} \log \vert \mat{A} \vert - \frac{N}{2} \log 2\pi
$$ (gp-approx-eq-score)

where $\vect{k}_* \in \mathbb{R}^{N}$ is the covariance between a new place and time $\vect{x}_*$ and the readings. The first two equations are the best guess and its variance (the {term}`posterior <Posterior>`), and the third is the score of the settings (the {term}`marginal likelihood <Marginal likelihood>`). They are derived in [the introduction](#gp-start-step-3). Everything we want asks for the same two things: **a solve with $\mat{A}$, and its determinant.**

With 3,990 readings we can do both exactly. The best settings are 8.9 cm, 61 km, 17 days and 2.23 cm, with a score of −10,997.8, and this is the map.

::::{figure}
:label: fig-gp-approx-exact

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "exact",
  "alt": "Left: the exact map of sea level on day 5, with highs and lows 100 to 200 km wide. Right: its standard deviation, small along the tracks and larger between them"
}
:::

The exact answer for day 5. Left is the best guess and right is how sure it is. The error bar is smallest along recent tracks (1.4 cm, which is better than a single reading) and largest in the gaps and the corners (5.5 cm). On average it is 2.7 cm. **This is the map that every approximation has to reproduce.**
::::

In the units of the ocean, the settings say that eddies here are about 9 cm high, that two places 100 km apart still share 22 % of their ups and downs, and that a height is half forgotten after 12 days.

:::{dropdown} Code: the exact score and map

```python
# the map: day 5, every 12.5 km
east, north = jnp.meshgrid(jnp.linspace(-500, 500, 81), jnp.linspace(-400, 400, 65))
grid = jnp.stack([east.ravel(), north.ravel(), jnp.full(east.size, 5.0)], axis=1)

# today (pyrox-gp)
# f ~ 𝒩(0, K), K_ij = k(x_i, x_j)
sea = px.GPPrior(kernel, where, jitter=0.0)
# today (pyrox-gp)
# log 𝒩(y ∣ 0, K + σ_ε² I)
# (N,) → ()
score_exact = sea.log_marginal(y, jnp.asarray(noise_var))
# today (pyrox-gp)
# μ_* = K_*x A⁻¹ y,  v_* = k(0) − diag(K_*x A⁻¹ K_x*)
# (N_new, 3) → (N_new,), (N_new,)
map_exact, var_exact = sea.condition(y, jnp.asarray(noise_var)).predict(grid)


# user
# how far a map is from the exact one: root mean square over the box, cm
def off(other):
    return jnp.sqrt(jnp.mean((other - map_exact) ** 2))


print(f"score {score_exact:.2f}, typical error bar {jnp.sqrt(var_exact).mean():.2f} cm")
```
:::

(gp-approx-step-3)=
### Step 3: Why no form is cheap

The same Gaussian has four exact forms, and each of them is fast when the data have a certain structure. So let's ask our box for each one:

| Form | It is cheap when | Our box |
|:--|:--|:--|
| Moment | there are at most a few thousand readings | works today. Ten times more readings need 100 times the memory and 1,000 times the time |
| Precision | each place only depends on its neighbours | not exactly. A Matérn-3/2 field has that property on a line, and loses it on a map |
| Spectral | the readings fill an even grid | the tracks are slanted, so the waves mix |
| State space | there is one order to walk through | time gives an order, but the {term}`state <State>` would be a whole map |

This leaves us with the moment form, which stores $N^2$ numbers and needs about $N^3 / 3$ operations. For our box that is 127 MB and a third of a second. For a million readings the table alone takes 8 TB. We cannot store it, and we certainly cannot factor it.

(gp-approx-map)=
## Three families and four forms

Giving something up does not mean that we forget the four forms. In fact, every approximation leans on one of them, so most of the methods that you will read about have a place in this table:

| | Approximate the solver | Approximate the model | Approximate the posterior |
|:--|:--|:--|:--|
| Moment | **conjugate gradients** | Nyström, **FITC** | **VFE**, SVGP |
| Precision | conjugate gradients on a sparse matrix | **nearest neighbours**, SPDE on a mesh | INLA |
| Spectral | conjugate gradients with FFT products | random Fourier features, Hilbert-space GP | variational Fourier features |
| State space | a gain that no longer changes | a few harmonics | inducing states in time |

We run the bold ones in this tutorial. [The list of tutorials](#gp-part-2) has a chapter for each column.

(gp-approx-which)=
## Which one to use

| Your situation | Give up | Why |
|:--|:--|:--|
| Up to about 10,000 readings | nothing | the exact answer takes seconds |
| You need the exact map, and have time | [the solver](#gp-approx-solver) | its error is one number that you choose |
| A large area with a rough sea | [the model](#gp-approx-simpler) | each reading only needs the few around it, so the work grows with the area and not faster |
| Many readings of something smooth | [the posterior](#gp-approx-posterior) | a few hundred inducing points say it all, and a bound tells you when to stop |
| Observations that are not numbers with an error bar | [the posterior](#gp-approx-step-14) | even the exact solve has no Gaussian answer |

The numbers behind this table are in [the last step](#gp-approx-step-15), together with [a figure](#fig-gp-approx-clock) where you can choose the number of readings.
