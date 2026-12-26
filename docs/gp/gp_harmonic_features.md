---
title: "10.5 · Variational Fourier and spherical harmonics: a summary made of waves"
subtitle: "Gaussian processes · a shorter answer"
short_title: "10.5 Fourier and harmonic features"
description: "The day the winter vortex over the North Pole broke, seen by 141,083 temperature profiles all around the globe. Summarise a Gaussian process by spherical harmonics and waves in time instead of inducing places, get a diagonal table for free, and check the summary with a bound."
label: "gp-harmonic-features"
date: "2026-12-26"
keywords: ["Gaussian processes", "variational Fourier features", "spherical harmonics", "Slepian functions", "inducing features", "sparse GP", "evidence lower bound", "radio occultation", "sudden stratospheric warming", "pyrox"]
abbreviations:
  KL: Kullback–Leibler
---

+++ {"part": "abstract"}

A sparse Gaussian process sums up the readings by the heights of the field at a few inducing places. But the summary doesn't have to be made of heights. It can also be "how much of this wave is in the field", and on a globe the natural waves are the spherical harmonics. Then we have no places to choose, and the table between the numbers of the summary is diagonal. We use this for the temperature 31 km above the ground, while the winter vortex over the North Pole broke in January 2021: 141,083 profiles in 25 days. The same waves were a *prior* in tutorial 9.4. Here the prior stays, the waves only shorten the answer, and a bound tells us what they lose. For the same size, harmonics lose about a third less than the best places that we could find. But one number for the whole globe is not enough: the pole needs its own settings, and there we use a basis that lives in a cap.

+++

(gp-harmonic-features-problem)=
## The problem

In [10.1](#gp-fitc-vfe) a few inducing places carry the whole answer. Where do we put them? We can spread them evenly, take some of the readings, or move them until the bound is high. Each new place adds a row to the table $\mat{K}_{ZZ}$, and if two places are close to each other, this table is hard to factor.

On a sphere there is a more natural question. A forecaster doesn't describe the atmosphere by its values at 400 cities. They say: this much of the mean, this much of "warm in the south, cold in the north", this much of a wave with three crests around the pole. These are numbers too, and each of them is a sum over the field. So can we use them as the summary?

### Running example: The day the polar vortex broke

In winter there is no sun over the North Pole, and the air in the {term}`stratosphere <Stratosphere>` gets very cold. Around this cold air a strong wind blows from west to east, the polar vortex. In some winters large waves from below break in it, and then the pole becomes up to 50 K warmer within a few days. This is a {term}`sudden stratospheric warming <Sudden stratospheric warming>`, and weeks later it can bring cold weather to Europe and North America. One began around 5 January 2021 [@lee2021].

How warm was the pole cap, day by day? No thermometer flies there. But a small satellite can listen to a GPS satellite while it sets behind the Earth. The air bends the signal, and from the bending we get the temperature on the way down. This is called {term}`radio occultation <Radio occultation>` [@kursinski1997]. We take the profiles of eight missions from 21 December 2020 to 14 January 2021, and of each profile only one number: the temperature where the pressure is 10 hPa, about 31 km above the ground.

::::{figure}
:label: fig-gp-harmonic-features-data

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Two discs, the northern and the southern half of the Earth, with about 700 dots per day coloured by temperature. In December the north is blue around the pole. Around 5 January there is an orange area next to the pole. The south stays warm all the time"
}
:::

The real readings, 700 of each day. Both discs show half of the globe, with the pole in the middle. Move the slider to January and look at the North Pole.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Profiles in 25 days | $N$ | 141,083 | — |
| from COSMIC-2, which flies over the tropics |  | 74,127 | — |
| from Metop, which flies over the poles |  | 38,271 | — |
| from six smaller missions |  | 28,685 | — |
| Profiles on 5 January |  | 3,767 | — |
| Mean and standard deviation |  | 228.4, 8.5 | K |
| Table $\mat{A}$ in double precision | $8 N^2$ | 159 | GB |

A check removed 85 more profiles that were far from what their 20 closest neighbours said. 75 of them came from one satellite.

**What is the problem?** The table doesn't fit into our 16 GB, and its factor would take $N^3 / 3 \approx 10^{15}$ operations. The readings are all over a globe, at any time, so there is no grid. But the field is smooth: one warm area over Siberia is thousands of kilometres wide. We have many more readings than the field has shapes.

:::{dropdown} Code: download the profiles of one day

About 3,800 files of 47 kB from a public bucket of AWS. The other days work the same way.

```python
import datetime, io, re, urllib.request
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

BUCKET = "https://gnss-ro-data.s3.amazonaws.com/"
MISSIONS = ["cosmic2", "metop", "spire", "geoopt", "kompsat5", "paz", "tsx", "tdx"]
DAY = datetime.date(2021, 1, 5)  # about 3,800 files of 47 kB


def listed(mission):
    page = f"{BUCKET}?list-type=2&prefix=contributed/v2.0/gnssro_{mission}_ucar_l2b/{DAY:%Y/%m/%d}/"
    names, after = [], ""
    while True:  # S3 gives a thousand names at a time
        found = re.findall(r"<Key>([^<]*)</Key>", urllib.request.urlopen(page + after).read().decode())
        names += found
        if len(found) < 1000:
            return names
        after = "&start-after=" + found[-1]


def profile(name):
    """Latitude, longitude, and the temperature where the pressure is 10 hPa."""
    file = h5py.File(io.BytesIO(urllib.request.urlopen(BUCKET + name).read()))
    p, T = file["pressure"][()].astype(float), file["temperature"][()].astype(float)
    good = (p > 0) & (T > 0)
    p, T = p[good][np.argsort(p[good])], T[good][np.argsort(p[good])]
    if len(p) < 10 or not p[0] < 1000 < p[-1]:  # Pa
        return None
    place = file["reference_latitude"][()], file["reference_longitude"][()]
    return *map(float, place), np.interp(np.log(1000), np.log(p), T)


with ThreadPoolExecutor(32) as pool:
    names = [name for part in pool.map(listed, MISSIONS) for name in part]
    lat, lon, kelvin = np.array([row for row in pool.map(profile, names) if row]).T
```

This gives 3,767 profiles.
:::

(gp-harmonic-features-idea)=
## The idea

**ELI5: the drum and the report.** You stand next to a big drum and have to describe on the phone how its skin moves. You could read out the height of the skin at 400 points. The points have to be well spread, and two points next to each other tell the same story twice.

Or you use what you know about drums. A drum has its own patterns: all up and down together, left against right, inside against outside, and so on. So you say "three of the first pattern, minus one of the second, a bit of the fifth". No pattern repeats what another one said. Your friend can draw the skin from these numbers, and what they miss are only the finest wrinkles.

The numbers are the summary. The drum is the globe, and its patterns are the **spherical harmonics**. For the time we use the waves of a string.

:::{prf:algorithm} A summary made of waves
:label: gp-harmonic-features-alg

**Input:** readings $\vect{y}$ at $\mat{X}$, a kernel, and the number of waves.

1. Choose the waves that belong to the space: harmonics on a sphere, sines and cosines on a line. Work out what the kernel gives to each one, $\mat{K}_{ZZ}$ ([Step 2](#gp-harmonic-features-step-2), [Step 3](#gp-harmonic-features-step-3)).
2. Go through the readings once and add up the products of the waves ([Step 5](#gp-harmonic-features-step-5)).
3. For each setting, solve one system with $M$ unknowns. The bound says how good the summary is ([Step 4](#gp-harmonic-features-step-4)).
4. Is one region different from the rest? Use waves that live there ([Step 6](#gp-harmonic-features-step-6)).

**Output:** the map with its error bars, and a lower bound on the score of the exact answer.
:::

(gp-harmonic-features-model)=
## The model

Let $y_n$ be reading $n = 1, \dots, N$ in kelvin, minus the mean of all readings. It was taken at the place $\vect{x}_n \in \mathbb{R}^3$, a vector of length one from the centre of the Earth, and at the time $t_n$ in days.

:::{prf:assumption} One smooth field, the same everywhere
:label: gp-harmonic-features-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k\big( (\vect{x}, t), (\vect{x}', t') \big) = \sigma_f^2 \; k_{5/2} \! \left( \frac{\Vert \vect{x} - \vect{x}' \Vert}{\ell_s} \right) k_{3/2} \! \left( \frac{\vert t - t' \vert}{\ell_t} \right)
$$ (gp-harmonic-features-eq-kernel)

with a Matérn-5/2 kernel in space and a Matérn-3/2 kernel in time, both of size one. The distance $\Vert \vect{x} - \vect{x}' \Vert$ is the straight line *through* the Earth. This keeps the kernel valid, which is not true for every kernel if we take the way along the ground.
:::

:::{aside}
**A1 breaks** in our example. The tropics change by 2 K and the pole by 20 K. We come back to this in [Step 6](#gp-harmonic-features-step-6).
:::

:::{prf:assumption} Every profile has its own error
:label: gp-harmonic-features-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n, t_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

independent of all others.
:::

:::{aside}
**A2 breaks** if a satellite is always a bit too warm. And small waves in the air that the kernel doesn't know also end up in $\varepsilon_n$.
:::

:::{prf:assumption} The answer goes through a few numbers
:label: gp-harmonic-features-a3
:enumerator: A3

We don't touch the prior. We only look for the best answer of the form

$$
q(f, \vect{u}) = p(f \mid \vect{u}) \, q(\vect{u})
$$

where $\vect{u} \in \mathbb{R}^M$ are $M$ numbers that we compute from the field, and $q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})$.
:::

:::{aside}
**A3 breaks** if the field has more detail than $M$ numbers can carry. But then the bound of [Step 4](#gp-harmonic-features-step-4) is low, so we see it.
:::

The number of waves $M$ is the one number that controls the error. The steps use one day, 5 January, where the 3,767 readings are few enough for the exact answer. Its settings are $\sigma_f = 7.3$ K, $\ell_s = 0.342$ Earth radii (2,180 km) and $\sigma_\varepsilon = 1.91$ K.

:::{dropdown} Code: the readings and the kernel

```python
import gaussx_infer as gi
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx

jax.config.update("jax_enable_x64", True)
size, reach, noise = 7.3, 0.342, 1.91  # K, Earth radii (2,180 km), K


def on_sphere(lat, lon):  # (N, 3), unit vectors
    p, q = jnp.radians(lat), jnp.radians(lon)
    return jnp.stack([jnp.cos(p) * jnp.cos(q), jnp.cos(p) * jnp.sin(q), jnp.sin(p)], axis=-1)


X, y = on_sphere(lat, lon), jnp.asarray(kelvin - kelvin.mean())
kernel = kl.Matern(nu=2.5, variance=size**2, lengthscale=reach)
```
:::

(gp-harmonic-features-step-1)=
### Step 1: The summary doesn't have to be made of heights

Uses [A3](#gp-harmonic-features-a3).

In [10.1](#gp-fitc-vfe) each number of the summary is a height, $u_m = f(\vect{z}_m)$. But the algebra never asks for this. It only needs $\vect{u}$ and $f$ to be jointly Gaussian. This is true for **every weighted sum of the field**:

$$
u_m = \int g_m(\vect{x}) \, f(\vect{x}) \, \mathrm{d} \vect{x}
$$ (gp-harmonic-features-eq-projection)

If $g_m$ is a spike at one place, we have the height again. If it is a wave, $u_m$ says how much of this wave is in the field. We only have to know two tables:

$$
[\mat{K}_{ZZ}]_{m m'} = \mathrm{cov}(u_m, u_{m'}) = \iint g_m(\vect{x}) \, k(\vect{x}, \vect{x}') \, g_{m'}(\vect{x}') \, \mathrm{d} \vect{x} \, \mathrm{d} \vect{x}'
$$

$$
[\mat{K}_{XZ}]_{n m} = \mathrm{cov}(f(\vect{x}_n), u_m) = \int k(\vect{x}_n, \vect{x}) \, g_m(\vect{x}) \, \mathrm{d} \vect{x}
$$ (gp-harmonic-features-eq-tables)

We keep the letter $Z$, although there are no places any more. Everything after this is the same as with inducing places. What goes through the summary is $\mat{Q}_{XX} = \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX}$.

**So which waves?** Look at the second integral. If $g_m$ is an **eigenfunction** of the kernel, which means $\int k(\vect{x}, \vect{x}') g_m(\vect{x}') \mathrm{d} \vect{x}' = a_m g_m(\vect{x})$, then the integral is gone, and because eigenfunctions are orthogonal, $\mat{K}_{ZZ}$ is diagonal. There is nothing to factor and nothing to choose. The art is to know the eigenfunctions, and this depends on the space.

(gp-harmonic-features-step-2)=
### Step 2: Waves on a line

Uses [Eq. %s](#gp-harmonic-features-eq-tables).

Start with the time alone. On a circle the eigenfunctions of every stationary kernel are cosines and sines. But our 25 days are not a circle, they have two ends. @hensman2018 found what to do. They take an interval $[a, b]$ and the waves that fit into it,

$$
\phi_0(t) = 1
$$

$$
\phi_{2j-1}(t) = \cos \omega_j (t - a)
$$

$$
\phi_{2j}(t) = \sin \omega_j (t - a)
$$ (gp-harmonic-features-eq-waves)

with $\omega_j = 2 \pi j / (b - a)$ for $j = 1, \dots, F$. Then they don't use the plain integral for $u_m$, but the inner product that belongs to the kernel. The reward is that $[\mat{K}_{XZ}]_{nm} = \phi_m(t_n)$, just the wave, without any setting in it. And for the Matérn kernels

$$
\mat{K}_{ZZ} = \mathrm{diag}(\vect{d}) + \mat{V} \mat{P}_\infty^{-1} \mat{V}^\top
$$ (gp-harmonic-features-eq-line)

$$
d_j = \frac{b - a}{2 \, S(\omega_j)}
$$

where $S$ is the [spectral density](#gp-spectral-step-1) of the kernel ($d_0$ has no 2). The second part comes from the left end: the rows of $\mat{V}$ hold the value of each wave at $a$ and its slope, and $\mat{P}_\infty$ is the covariance of the field and its slope there. This is the same matrix as in the [state-space form](#gp-ch6). For Matérn-3/2 it has the size $2 \times 2$. So $\mat{K}_{ZZ}$ is a diagonal plus a rank of two, and we never need a dense factor.

Is it a good summary? Take the 90 profiles within 500 km of one place north of Siberia:

::::{figure}
:label: fig-gp-harmonic-features-walls

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "walls",
  "alt": "The temperature at 80° N 90° E over 25 days. It starts at about 200 K, rises to 240 K at the beginning of January and falls back to 215 K. With few waves the blue curve is too smooth. If the waves end where the data end, the curve is forced to the same value on both sides, and the gap stays at 15 nats. With eight days of room the curve lies on the exact one"
}
:::

The profiles near 80° N 90° E. Add waves in both cases, and watch the two ends of the curve.
::::

**Look at the ends.** A wave that fits into the interval has the same value at $a$ and at $b$. So the summary believes that the last day looks like the first one. With the interval cut at the data, 97 numbers for 90 readings still lose 15.4 nats, and more waves don't help. With eight days of room on both sides, about three times the memory, 25 numbers lose 3.1 nats and 49 lose 0.4. The field can then come back to the start where nobody looks. **Leave about three lengthscales of room at each end.**

:::{admonition} Tip: and the sines of a box?
:class: tip dropdown

In [9.4](#gp-features-step-3) we used sines that are zero on the walls of a box, and pyrox has them here as `FourierInducingFeatures`. They are eigenfunctions of the Laplacian and only *nearly* of the kernel. Far from the walls this makes no difference. Close to them the summary claims more than it knows, and then $\mathcal{F}$ is not a bound any more. We measured this with a Matérn-3/2 kernel. When the box ends at the data, $\mat{K}_{XX} - \mat{Q}_{XX}$ has negative eigenvalues down to $-0.3 \, \sigma_f^2$. With three lengthscales of room the two sets of waves lose the same. The waves of this step give a bound in both cases, only a poor one.
:::

:::{dropdown} Code: waves in time

```python
from pyrox_gp import MaternFourierInducingFeatures, SparseGPPrior


def bound(prior, X, y, noise):
    """The bound 𝓕 on the score, for any summary."""
    K_zz, K_xz, k_xx = prior.predictive_blocks(X)
    return gi.collapsed_elbo(y, k_xx, K_xz, K_zz, noise**2)


# 25 days with eight days of room on both sides, 12 pairs: 25 numbers
waves = MaternFourierInducingFeatures.init(-8.0, 33.0, num_frequencies=12)
in_time = SparseGPPrior(kl.Matern(nu=1.5, variance=13.2**2, lengthscale=2.64), inducing=waves)
K_zz = in_time.inducing_operator()  # a diagonal and a rank of two
```
:::

(gp-harmonic-features-step-3)=
### Step 3: Harmonics on a sphere

Uses [Eq. %s](#gp-harmonic-features-eq-tables).

A sphere has no ends, so here it is even easier. The {term}`spherical harmonics <Spherical harmonic>` $Y_{\ell m}$ are the waves of a sphere. The degree $\ell = 0, 1, 2, \dots$ says how fine they are, and for each degree there are $2 \ell + 1$ patterns, $m = -\ell, \dots, \ell$. The formula of Funk and Hecke says that they are eigenfunctions of **every** kernel that only depends on the distance:

$$
\int_{\mathbb{S}^2} k(\vect{x}, \vect{x}') \, Y_{\ell m}(\vect{x}') \, \mathrm{d} \vect{x}' = a_\ell \, Y_{\ell m}(\vect{x})
$$ (gp-harmonic-features-eq-funk)

$$
a_\ell = 2 \pi \int_{-1}^{1} k(z) \, P_\ell(z) \, \mathrm{d} z
$$

Here $z = \vect{x}^\top \vect{x}'$ and $P_\ell$ is the Legendre polynomial. The integral has one dimension, so we compute it with a few hundred points. With $u_{\ell m} = \int f \, Y_{\ell m}$ the two tables are [@dutordoir2020]

$$
\mat{K}_{ZZ} = \mathrm{diag}(a_\ell)
$$

$$
[\mat{K}_{XZ}]_{n, \ell m} = a_\ell \, Y_{\ell m}(\vect{x}_n)
$$ (gp-harmonic-features-eq-sphere)

If we keep all degrees up to $L$, we have $M = (L + 1)^2$ numbers.

::::{figure}
:label: fig-gp-harmonic-features-harmonics

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "harmonics",
  "alt": "On the left one spherical harmonic on the northern and southern half of the Earth, as orange and blue stripes or a chessboard. On the right bars with the share of the variance of each degree. For a reach of 2,700 km the bars are largest around degree 2 and small after degree 10. With a shorter reach they move to the right"
}
:::

Choose a degree and one of its patterns. Then make the reach shorter: the variance moves to finer patterns, and we need more of them.
::::

**The loss is known before we see any data.** At each place the squares of all patterns of one degree add up to the same number, $(2 \ell + 1) / 4 \pi$. So the variance that the summary can't see, the {term}`lost variance <Lost variance>`, is

$$
v^\perp = \sigma_f^2 - \sum_{\ell = 0}^{L} \frac{2 \ell + 1}{4 \pi} \, a_\ell
$$ (gp-harmonic-features-eq-lost)

and it is the same everywhere on the globe. With inducing places it depends on how far the next place is.

**Numbers check.** With $L = 16$ and the settings of 5 January, $v^\perp = 0.32$ K². This is much less than the noise, $\sigma_\varepsilon^2 = 3.65$ K². With $L = 8$ it is 3.8 K², which is more than the noise. As a rule, the finest wave around the globe has a length of $40{,}000 / L$ km, here 2,500 km, about as long as the reach.

**Units check.** On the unit sphere $\mathrm{d}\vect{x}$ and $Y$ have no unit, so $a_\ell$ is in K², as a variance should be ✓.

:::{dropdown} Code: harmonics

```python
from pyrox_gp import SphericalHarmonicInducingFeatures

harmonics = SphericalHarmonicInducingFeatures.init(l_max=16)  # 17² = 289 numbers
summary = SparseGPPrior(kernel, inducing=harmonics)
K_zz = summary.inducing_operator()  # a diagonal: nothing to factor
F = bound(summary, X, y, noise)
```
:::

(gp-harmonic-features-step-4)=
### Step 4: The same waves, but not the same model

Uses [A3](#gp-harmonic-features-a3) and [Eq. %s](#gp-harmonic-features-eq-sphere).

Let us whiten the summary, $\vect{u} = \mat{L}_{ZZ} \vect{w}$, and put the waves at all readings into $\mat{U} = \mat{K}_{XZ} \mat{L}_{ZZ}^{-\top}$. For the harmonics this is $U_{n, \ell m} = \sqrt{a_\ell} \, Y_{\ell m}(\vect{x}_n)$. And now we have seen this matrix before. It is exactly the $\mat{U}$ that we would get in [9.4](#gp-features-step-5), if we made a prior out of harmonics. So what is different? What we do with the part that is missing.

- **In 9.4 the waves are the prior.** The rest of the field doesn't exist. The score is $\log \mathcal{N}(\vect{y}; \vect{0}, \mat{Q}_{XX} + \sigma_\varepsilon^2 \mat{I})$, it belongs to another model, and nothing says how far this is from the one that we meant.
- **Here the waves are a summary.** The rest exists, the summary just doesn't know it. So we pay a fine for it, and the error bar gets it back.

$$
\mathcal{F} = \log \mathcal{N}(\vect{y}; \vect{0}, \mat{Q}_{XX} + \sigma_\varepsilon^2 \mat{I}) - \frac{1}{2 \sigma_\varepsilon^2} \sum_{n=1}^{N} v_n^\perp \; \le \; \log p(\vect{y})
$$ (gp-harmonic-features-eq-bound)

This is the bound of @titsias2009, and [10.1](#gp-fitc-vfe) shows where it comes from. The distance to the exact score is a {term}`Kullback–Leibler divergence <Kullback–Leibler divergence>`, so a higher $\mathcal{F}$ always means a better answer. With $\mat{B} = \mat{I} + \sigma_\varepsilon^{-2} \mat{U}^\top \mat{U}$ and $\vect{u}_* \in \mathbb{R}^M$ for the row of $\mat{U}$ at a new place, the map is

$$
\mu_* = \sigma_\varepsilon^{-2} \, \vect{u}_*^\top \mat{B}^{-1} \mat{U}^\top \vect{y}
$$

$$
v_* = \underbrace{\vect{u}_*^\top \mat{B}^{-1} \vect{u}_*}_{\text{what 9.4 has}} + \underbrace{k(\vect{x}_*, \vect{x}_*) - \vect{u}_*^\top \vect{u}_*}_{\text{what the waves can't see}}
$$ (gp-harmonic-features-eq-map)

The mean is the same in both. Only the error bar and the score change. Now fit the settings of 5 January to both scores, for more and more harmonics:

::::{figure}
:label: fig-gp-harmonic-features-readings

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "readings",
  "alt": "Two plots against the number of harmonics. On the left the fitted reach: the exact one is 2,180 km. As a summary the harmonics choose more than 10,000 km with 36 numbers and come down slowly to the exact value. As a prior they are close to it from 36 numbers on. On the right the fitted noise, which starts at 4.7 K for both and falls to 1.9 K"
}
:::

The settings with the highest score, for the two ways to read the same waves. The dashed line is the exact answer.
::::

**The noise says the same in both.** What the waves can't draw becomes noise: 3.3 K with 36 numbers, and still 2.2 K with 169 instead of 1.9 K.

**The reach doesn't.** The bound doesn't like lost variance, and there is an easy way to lose less: claim that the field is smoother. With 100 numbers it chooses a reach of 7,900 km, although the field has 2,180 km. The prior of 9.4 doesn't pay for the rest, and its reach is close to the true one much earlier. So the bound is honest about the *score*, and just because of this it bends the *settings*. **With too few numbers, don't fit the settings with the bound.** Take them from an exact fit of a few thousand readings, and use the bound to see if $M$ is large enough. [Below](#gp-harmonic-features-solved) this makes a visible difference.

:::{dropdown} Code: the score if the waves are the prior

```python
def score_as_prior(prior, X, y, noise):
    """The same waves as the prior itself (9.4): the bound without the fine."""
    K_zz, K_xz, k_xx = prior.predictive_blocks(X)
    U = K_xz / jnp.sqrt(lx.diagonal(K_zz))
    lost = jnp.sum(k_xx) - jnp.sum(U**2)
    return bound(prior, X, y, noise) + lost / (2 * noise**2)
```
:::

(gp-harmonic-features-step-5)=
### Step 5: Multiply space and time, and read the data once

Uses [A1](#gp-harmonic-features-a1), [Eq. %s](#gp-harmonic-features-eq-line) and [Eq. %s](#gp-harmonic-features-eq-sphere).

Our kernel is a product of space and time. So we multiply the waves too, each harmonic with each wave in time. The table of the products is the Kronecker product of two easy ones:

$$
\mat{K}_{ZZ} = \mathrm{diag}(a_\ell) \otimes \left( \mathrm{diag}(\vect{d}) + \mat{V} \mat{P}_\infty^{-1} \mat{V}^\top \right)
$$ (gp-harmonic-features-eq-product)

With degrees up to $L = 16$ and $F = 14$ pairs of waves we have $M = 289 \cdot 29 = 8{,}381$ numbers. This takes the place of 141,083 readings.

**And the readings are needed only once.** If we scale the numbers so that $\mat{K}_{XZ}$ holds the bare waves $\mat{\Phi}$, all settings sit in $\mat{K}_{ZZ}$. So we go through the data one time and add up $\mat{\Phi}^\top \mat{\Phi}$ and $\mat{\Phi}^\top \vect{y}$. After this a new setting costs one Cholesky factor of the size $M$. With inducing places every new reach needs a new pass, because $k(\vect{x}_n, \vect{z}_m)$ changes. There is one more gift: these sums can be subtracted. If we want to know what the answer would be without one satellite, we take its sums away and solve again. We use this [below](#gp-harmonic-features-test).

:::{admonition} Tip: we don't need all products
:class: tip dropdown

The finest harmonic times the fastest wave has almost no variance. One could keep only the products with the largest variances. But then $\mat{K}_{ZZ}$ is no Kronecker product any more, so we keep all.
:::

:::{dropdown} Code: space times time

```python
from pyrox_gp import KroneckerInducingFeatures

both = KroneckerInducingFeatures(space=harmonics, time=waves, space_dims=3)  # 289 × 25 numbers
space_time = kl.Product(
    kl.ActiveDims(kernel, dims=(0, 1, 2)),
    kl.ActiveDims(kl.Matern(nu=1.5, variance=1.0, lengthscale=3.8), dims=(3,)),
)
prior = SparseGPPrior(space_time, inducing=both)
```

And one pass over the readings, for any of these summaries. We show it with the harmonics of one day:

```python
from gaussx_linalg import cholesky, solve_columns


def sums(prior, X, y, block=4096):
    """One pass over the readings: UᵀU and Uᵀy, block by block, never an N × M table."""
    L = cholesky(prior.inducing_operator())
    G, b = 0.0, 0.0
    for i in range(0, len(y), block):
        U = solve_columns(L, prior.cross_covariance(X[i : i + block]).T)  # (M, B)
        G, b = G + U @ U.T, b + U @ y[i : i + block]
    return L, G, b


def predict(prior, X_new, L, G, b, noise):
    """Mean and standard deviation of the field at new places."""
    B = jnp.eye(len(b)) + G / noise**2
    half_B = cholesky(lx.MatrixLinearOperator(B, lx.positive_semidefinite_tag))
    U = solve_columns(L, prior.cross_covariance(X_new).T)
    half = solve_columns(half_B, U)
    c = solve_columns(half_B, b[:, None])[:, 0] / noise**2
    unseen = prior.kernel_diag(X_new) - jnp.sum(U**2, axis=0)
    return half.T @ c, jnp.sqrt(unseen + jnp.sum(half**2, axis=0))


mean, bar = predict(summary, on_sphere(jnp.array([90.0]), jnp.array([0.0])), *sums(summary, X, y), noise)
```
:::

(gp-harmonic-features-step-6)=
### Step 6: A summary for one region

Uses [Eq. %s](#gp-harmonic-features-eq-sphere), and repairs [A1](#gp-harmonic-features-a1).

[A1](#gp-harmonic-features-a1) says that the field is the same everywhere, and here it is not. The tropics are calm, and they have half of all readings. If we fit only the 15,476 profiles north of 40° N, the size is 9.5 K instead of 7.0, the reach 2,060 km instead of 2,730, and the memory 2.4 days instead of 3.8. So the pole should have its own model. But then harmonics are a waste: they describe the whole globe, and we only look at 18 % of it.

Can we mix the harmonics so that a mixture lives in the cap? Take a mixture $g(\vect{x}) = \sum_i C_i Y_i(\vect{x})$ and ask how much of its square is inside the cap. The best ones are the eigenvectors of the matrix

$$
D_{i i'} = \int_{\text{cap}} Y_i(\vect{x}) \, Y_{i'}(\vect{x}) \, \mathrm{d} \vect{x}
$$ (gp-harmonic-features-eq-cap)

and the eigenvalue is this share. These are the {term}`Slepian functions <Slepian function>` [@simons2006].

::::{figure}
:label: fig-gp-harmonic-features-cap

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "cap",
  "alt": "On the left a mixture of harmonics on both halves of the Earth. The first ones only have colour around the North Pole. On the right the share of each mixture that lies inside the cap: 100 % for the first 80, then it falls quickly, and it is below 5 % after 142"
}
:::

The mixtures of the 625 harmonics up to degree 24, for a cap of 50° around the pole. Go through them and watch when the colour leaves the cap.
::::

The share is almost 100 % or almost zero, and there is little in between. How many are inside? About as many as the cap has of the area: $625 \cdot 0.18 = 112$. We keep the 142 with more than 5 %. With their weights in $\mat{C}$ the tables are

$$
\mat{K}_{ZZ} = \mat{C}^\top \mathrm{diag}(a_\ell) \, \mat{C}
$$

$$
\mat{K}_{XZ} = \mat{Y}_X \, \mathrm{diag}(a_\ell) \, \mat{C}
$$ (gp-harmonic-features-eq-slepian)

So we pay with the diagonal: $\mat{K}_{ZZ}$ is dense again, but it is small. On the 564 profiles of 5 January north of 40° N, with their own settings:

| Degrees up to $L$ | All harmonics: numbers | Gap, nats | Mixtures for the cap: numbers | Gap, nats | As many places in the cap, evenly spread | Readings that are seen worst |
|--:|--:|--:|--:|--:|--:|--:|
| 12 | 169 | 133 | 44 | 145 | 164 | 175 |
| 16 | 289 | 45.8 | 72 | 47.8 | 71.8 | 50.2 |
| 20 | 441 | 19.4 | 103 | 20.6 | 27.2 | 19.4 |
| 24 | 625 | 7.9 | 142 | 8.2 | 13.2 | 6.0 |
| 28 | 841 | 4.0 | 185 | 4.1 | 6.2 | 2.9 |

**A quarter of the numbers does the same job.** But look at the last column too. In a region we can also choose the places one by one, always the reading that the others see worst, and this is as good or a little better. On the whole globe this is not so, as we see now.

:::{dropdown} Code: a summary for the cap

```python
from pyrox_gp import SlepianInducingFeatures

cap = SlepianInducingFeatures.init(l_max=24, cap_radius_deg=50.0, cap_centre_lonlat_deg=(0.0, 90.0))
regional = SparseGPPrior(kernel, inducing=cap)  # 142 numbers instead of 625
north = lat > 40
F_north = bound(regional, X[north], y[north], noise)
```
:::

(gp-harmonic-features-step-7)=
### Step 7: Compare with the exact answer, and with places

Tests [A3](#gp-harmonic-features-a3).

On 5 January the full table has 113 MB, so we know the exact score, $\log p(\vect{y}) = -8{,}383$ nats. How far is $\mathcal{F}$ below it, if we use the same number of harmonics or of places?

::::{figure}
:label: fig-gp-harmonic-features-gap

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "The gap to the exact score against the number M of the summary, on logarithmic scales. All five curves fall steeply. The harmonics are always lowest, with 720 nats at 169 numbers. Evenly spread places, clusters and the readings that are seen worst are close together at about 1,150, and random readings are far above"
}
:::

5 January 2021, the whole globe, with the same settings for all.
::::

At every size the harmonics lose least. With 169 numbers it is 720 nats, against 1,140 for places that are spread evenly, 1,162 for the middles of clusters, 1,163 for the readings that are seen worst and 2,752 for random readings. This is no accident. Of all sets of $M$ numbers, the first eigenfunctions keep the most variance if the readings are everywhere. And there is a second point. The table $\mat{K}_{ZZ}$ of the 625 evenly spread places has a condition number of $1.5 \cdot 10^4$, and that of random readings $1.9 \cdot 10^7$. The one of the harmonics is diagonal, so there is nothing that can go wrong.

Now the maps:

::::{figure}
:label: fig-gp-harmonic-features-patch

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "patch",
  "alt": "Two maps of the temperature on 5 January 2021, the exact one and the one from harmonics. With degrees up to 4 only a blurred warm and cold side is left. With degrees up to 12 the warm area next to the North Pole is there, and with 20 the two maps look the same"
}
:::

5 January 2021. Move the slider until you don't see a difference any more.
::::

| Degrees up to $L$ | $M$ | Gap, nats | per reading | Map off by, K | Error bar off by, K |
|--:|--:|--:|--:|--:|--:|
| 4 | 25 | 14,628 | 3.88 | 3.69 | 3.38 |
| 8 | 81 | 2,877 | 0.76 | 2.55 | 1.27 |
| 12 | 169 | 720 | 0.19 | 1.33 | 0.40 |
| 16 | 289 | 224 | 0.06 | 0.40 | 0.10 |
| 20 | 441 | 91 | 0.02 | 0.20 | 0.03 |
| 24 | 625 | 33 | 0.01 | 0.07 | 0.01 |

The exact error bar is 0.79 K on average. So with $L = 16$ the map is off by half an error bar, and with $L = 20$ by a quarter. **The bound is stricter than the map**: a gap of 224 nats sounds terrible, but it is 0.06 nats per reading, and nobody would see it on the map.

:::{dropdown} Code: the gap

```python
def exact_score(kernel, X, y, noise):
    A = kernel(X, X) + noise**2 * jnp.eye(len(y))
    return gi.gaussian_log_prob(jnp.zeros(len(y)), lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag), y)


gap = exact_score(kernel, X, y, noise) - F  # nats: 3,767 readings still fit
```
:::

(gp-harmonic-features-solved)=
### Running example: How warm did the pole get?

::::{figure}
:label: fig-gp-harmonic-features-result

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "On the left the northern cap from above. Until 29 December it is blue around the pole, with an orange area over Siberia that grows. On 4 January the orange area lies over the pole itself and the cold air is pushed to Europe. On the right the mean of the cap north of 60° N, around 206 K before Christmas, 237 K on 4 January, and back at 217 K on 9 January"
}
:::

The temperature at 10 hPa north of 40° N, from 15,476 profiles and 5,254 numbers. The curve is the mean of the cap north of 60° N. Switch to the error bar to see where the satellites had few profiles.
::::

**In six days the cap became 26 K warmer**, from 210 K at noon on 29 December to 236.5 ± 1.7 K at noon on 4 January (95 % bar). At the pole itself it was 52 K, from 204 K to 256 K. Go through the days: a warm area grows over western Siberia, reaches 268 K on 30 and 31 December, and then moves over the pole. The cold air has to make room, and on 4 January the coldest place on the map is over Europe.

Look at the black dots too. They are the plain mean of the readings of each day, and on 29 December this is 204 K, 6 K too cold. Why? On that day only 4 of the 202 profiles north of 60° N lie between 120° E and 240° E, which is a third of the circle, and most of the warm air was there. After 1 January there is not a single profile north of 66° N between 150° E and 215° E. A plain mean doesn't notice such a hole. The map fills it from the days before and from the sides, and its error bar there grows to more than 5 K.

The mean over the cap is again a weighted sum of the field. So its error bar comes from the same formula as in [Step 1](#gp-harmonic-features-step-1), with the average as the weight, and we don't need any samples.

These are the settings of all fits. The full table doesn't fit into memory, so the "exact" rows use 4,000 random readings:

| Fit | Numbers | Readings | $\sigma_f$, K | $\ell_s$, km | $\ell_t$, days | $\sigma_\varepsilon$, K |
|:--|--:|--:|--:|--:|--:|--:|
| Exact, globe | — | 4,000 | 7.0 | 2,730 | 3.8 | 1.75 |
| Bound, globe | 1,573 | 141,083 | 2.4 | 2,510 | 4.0 | 2.15 |
| Bound, globe | 8,381 | 141,083 | 3.4 | 2,200 | 3.0 | 1.85 |
| Waves as the prior, globe | 1,573 | 141,083 | 16.8 | 3,280 | 1.1 | 2.04 |
| Waves as the prior, globe | 8,381 | 141,083 | 6.3 | 2,370 | 1.9 | 1.78 |
| Exact, north of 40° N | — | 4,000 | 9.5 | 2,060 | 2.4 | 2.20 |

With 1,573 numbers the noise is too large, as in [Step 4](#gp-harmonic-features-step-4), and the bound makes the field much too small, 2.4 K. The map above uses the settings of the last row.

(gp-harmonic-features-test)=
### Running example: Hide a whole satellite

If we hide single profiles, the same satellite measured almost the same air a minute later, and the test is too easy. So we hide all readings of one mission and predict them from the others, for six groups of missions. The settings always come from all readings.

::::{figure}
:label: fig-gp-harmonic-features-hidden

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Bars with the error of nine ways to predict a hidden mission. North of 50° N the mean of the day has 13 K, the nearest reading 4.0 K, each day alone 3.1 K, 8,381 harmonics times waves 2.9 K, and the summary for the cap with its own settings 2.6 K"
}
:::

The typical error of the hidden readings, noise included. Switch between the whole globe, the north and the tropics.
::::

| Prediction from the other missions | Globe: error, K | inside the 95 % bar | North of 50° N: error, K | inside the 95 % bar |
|:--|--:|--:|--:|--:|
| The nearest reading | 2.60 | — | 3.99 | — |
| Each day alone, exact | 1.98 | 95 % | 3.07 | 84 % |
| 1,573 numbers | 2.16 | 95 % | 3.86 | 78 % |
| 8,381 numbers | 1.91 | 95 % | 2.88 | 86 % |
| the same 8,381 as the prior ([9.4](#gp-features)) | 1.90 | 94 % | 2.73 | 86 % |
| 5,254 numbers for the cap, settings of the globe | — | — | 2.76 | 86 % |
| 5,254 numbers for the cap, own settings | — | — | 2.57 | 94 % |

**On the globe the summary is good enough.** With 8,381 numbers its error is a little smaller than that of the exact answer of each day alone, because it also uses the days before and after. As the prior the same waves are a little better still, 1.90 against 1.91 K. So the fine doesn't make the map better, it tells us how much we lost.

**In the north one model for the globe is not enough**, however many numbers it has. Only 86 % of the hidden readings are inside its 95 % bar. The cap with the same settings has the same problem. With its own settings the error falls to 2.57 K, and 94 % are inside. So the bars are better because of the *settings*, and the basis for the cap is what makes these settings cheap.

What can we not learn from this test? All missions are processed by the same centre. If its profiles were all 1 K too warm, no hidden mission would show it. The settings and the mean that we take off also come from all missions, but this is the same for all summaries.

(gp-harmonic-features-cost)=
## What it costs

| | Memory | Work |
|:--|:--|:--|
| The full table, for each setting | $N^2$ | $N^3 / 3$ |
| One pass over the readings | $M^2$ | $N M^2$ |
| Each setting after that, harmonics and waves | $M^2$ | $M^3 / 3$ |
| Each new reach, inducing places | $M^2$ | $N M^2 + M^3 / 3$ |
| The map at one place | — | $M$, and $M^2$ with its error bar |

::::{figure}
:label: fig-gp-harmonic-features-cost

:::{anywidget} figures/harmonic_features.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Memory and work against the number of readings, on logarithmic scales. For the full table both rise steeply. For the summary they are flat, except for the one pass over the readings, which rises slowly"
}
:::

Counted, not timed. The dotted line is our 25 days.
::::

On four CPU cores the pass with 8,381 numbers took 92 s, and after that one score with its slopes 12 s. With 1,573 numbers it was 5.6 s and 0.3 s.

**What makes $M$ grow?** In space $M = (L + 1)^2$, and $L$ grows like one over the reach. For a field with a reach of 200 km, such as eddies in the ocean, we would need degrees up to about 200, which is 40,000 numbers. Then harmonics are the wrong tool. In time $M$ grows with the length of the record. So this is a method for **smooth fields on a whole globe**, with many readings.

(gp-harmonic-features-pyrox)=
## The same summary inside a larger model

All these waves are inducing features of `SparseGPPrior`. So they also work with the bound for mini-batches ([10.2](#gp-svgp)), with every guide ([10.3](#gp-guides)), and with other likelihoods. For example with a Student-t we don't have to remove the 85 strange profiles first:

```python
import jax.random as jr
import numpyro.distributions as dist
from gaussx_infer import GaussHermiteIntegrator
from pyrox_gp import DistLikelihood, WhitenedGuide, svgp_elbo

guide = WhitenedGuide.init(summary.num_inducing)
robust = DistLikelihood(lambda f: dist.StudentT(4.0, f, noise))
batch = jr.choice(jr.key(0), len(y), (256,), replace=False)
F_batch = svgp_elbo(
    summary, guide, robust, X[batch], y[batch],
    num_data=len(y), integrator=GaussHermiteIntegrator(order=20),
)
```

| Space | Features in pyrox | $\mat{K}_{ZZ}$ |
|:--|:--|:--|
| An interval, Matérn kernel | `MaternFourierInducingFeatures` | diagonal plus a rank of one to three |
| A box, far from the walls | `FourierInducingFeatures` | diagonal |
| The sphere | `SphericalHarmonicInducingFeatures` | diagonal |
| A cap of the sphere | `SlepianInducingFeatures` | dense and small |
| The nodes of a graph or a mesh | `LaplacianInducingFeatures` | diagonal |
| A product, such as space × time | `KroneckerInducingFeatures` | Kronecker product of the two |

(gp-harmonic-features-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-harmonic-features-a1), the same everywhere | one region is much wilder | bars that are too narrow there and too wide elsewhere | its own settings and a basis for the region ([Step 6](#gp-harmonic-features-step-6)), or many windows, [9.6](#gp-local) |
| [A1](#gp-harmonic-features-a1), only the distance counts | the field is longer from east to west than from north to south | too much detail in one direction | harmonics are no longer eigenfunctions. Use places, or the general integral of [Step 1](#gp-harmonic-features-step-1) |
| [A2](#gp-harmonic-features-a2), independent errors | a satellite that is always too warm | one mission that is always off | one more unknown per satellite, as in [9.4](#gp-features-test) |
| [A3](#gp-harmonic-features-a3), enough numbers | a rough field, or very exact readings | the bound still rises when we add waves, and the noise falls | more waves, or neighbours, [9.3](#gp-vecchia) |
| Room at the ends ([Step 2](#gp-harmonic-features-step-2)) | the interval ends at the data | the first and last day pull at each other | three lengthscales of room |

(gp-harmonic-features-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings | the exact answer, [chapter 3](#gp-ch3) |
| A smooth field on the whole globe | **spherical harmonics** |
| A region of the globe | **Slepian functions**, or inducing places that are chosen one by one ([10.1](#gp-fitc-vfe)) |
| A long and smooth record in time | **Fourier features**, or inducing states, which grow better with the length ([10.6](#gp-inducing-states)) |
| Readings only in some parts, and nothing in between | inducing places near the readings, [10.1](#gp-fitc-vfe) |
| You want a cheap model and don't need to know the loss | the waves as the prior, [9.4](#gp-features) |
| Fine detail close to each reading | neighbours, [9.3](#gp-vecchia) |

(gp-harmonic-features-reference)=
## Words and symbols

:::{glossary}
Stratosphere
: The layer of the atmosphere from about 10 to 50 km. There is almost no weather in it, but large waves from below reach it.

Sudden stratospheric warming
: In some winters the cold vortex over the pole breaks down, and the stratosphere there warms by tens of kelvin in a few days.

Radio occultation
: A satellite listens to a GPS signal that passes through the atmosphere. How much the air bends it gives the temperature.

Spherical harmonic
: One wave on a sphere. The degree $\ell$ says how many crests fit around the globe.

Slepian function
: A mixture of harmonics that has as much as possible of itself inside one region.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$ | readings, numbers in the summary | — | — |
| $\vect{y}$ | readings around the mean | $\mathbb{R}^{N}$ | K |
| $\vect{x}_n$, $t_n$ | place on the unit sphere, and time | $\mathbb{R}^3$, $\mathbb{R}$ | —, days |
| $k$ | the kernel, the same in the exact answer and here | — | K² |
| $\vect{u}$, $\vect{w}$ | the summary, and the same whitened | $\mathbb{R}^{M}$ | — |
| $q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})$ | our answer for the summary | $\mathbb{R}^M$, $\mathbb{R}^{M \times M}$ | — |
| $g_m$ | the weight that makes number $m$ out of the field | — | — |
| $Y_{\ell m}$, $a_\ell$ | harmonic of degree $\ell$, and its variance | — | —, K² |
| $L$ | highest degree | — | — |
| $\phi_j$, $\omega_j$, $F$ | waves in time, their frequency, number of pairs | — | —, 1/day, — |
| $a$, $b$ | the ends of the interval | $\mathbb{R}$ | days |
| $S(\omega)$ | spectral density of the kernel in time | — | days |
| $\mat{V}$, $\mat{P}_\infty$ | values and slopes of the waves at $a$, and their covariance | $\mathbb{R}^{(2F+1) \times 2}$, $\mathbb{R}^{2 \times 2}$ | — |
| $\mat{K}_{ZZ}$, $\mat{K}_{XZ}$ | tables of the summary, and between it and the readings | $\mathbb{R}^{M \times M}$, $\mathbb{R}^{N \times M}$ | — |
| $\mat{U}$, $\vect{u}_*$ | whitened waves at the readings, and at a new place | $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M}$ | K |
| $\mat{Q}_{XX} = \mat{U} \mat{U}^\top$ | what goes through the summary | $\mathbb{R}^{N \times N}$ | K² |
| $\mat{B}$ | precision of $\vect{w}$, given the readings | $\mathbb{R}^{M \times M}$ | — |
| $v_n^\perp$ | lost variance | $\mathbb{R}$ | K² |
| $\mathcal{F}$ | the bound on the score | $\mathbb{R}$ | nats |
| $\mat{C}$ | weights of the harmonics in each mixture | $\mathbb{R}^{(L+1)^2 \times M}$ | — |
| $\sigma_f$, $\ell_s$, $\ell_t$, $\sigma_\varepsilon$ | settings | $\mathbb{R}$ | K, Earth radii, days, K |

The unit of $\vect{u}$ depends on how the numbers are scaled, and nothing on this page depends on it.
:::

The waves on an interval are from @hensman2018, the harmonics from @dutordoir2020, and the bound from @titsias2009. The mixtures for a cap are from @simons2006. The profiles are the retrievals of UCAR in the open collection of radio occultation data at AWS. The data and the fits are in geobench, in [`reports/gp-polar-warming/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-polar-warming).
