---
title: "5.3 · 2-D grids, products and sums"
subtitle: "Gaussian processes · the spectral form, composed"
short_title: "2-D grids, products, sums"
description: "Forty-six years of daily cloudiness around the equator as a sum of travelling waves and red noise: one FFT over longitude and days, a spectrum for each part, and as many parts as we like at the price of one."
label: "gp-spectral-grids"
date: "2026-12-25"
keywords: ["Gaussian processes", "spectral form", "FFT", "red noise", "Madden-Julian oscillation", "Kelvin waves", "additive models", "gaussx"]
---

+++ {"part": "abstract"}

:::{warning} This is a draft, to judge the format
The equations are checked, the code runs and the data exist, but **nothing has been fitted**. Figures in a dashed frame marked **FILLER** show an invented field, and ▢▢ stands for a result that we don't have yet. The settings are first guesses. Links to 5.1 work once that page is published.
:::

On an evenly spaced grid that closes on itself, waves are the independent patterns of **every** stationary covariance. So if we add up five Gaussian processes, we don't have to look for new patterns: we add five numbers for each wave. We use this on the clouds around the equator, where slow storms going east, faster waves going east, others going west and plain weather all lie on top of each other, and we take them apart with one FFT.

+++

(gp-spectral-grids-problem)=
## The problem

In [5.1](#gp-fft) we had one line of readings and one signal, and the FFT turned the solve into a division. Real fields have two axes or more, and usually more than one thing going on. [3.4](#gp-sums) had both. It wrote a trend, a season and the weather as a sum of Kronecker products, and there was a hard limit: a sum of **two** products has an exact solution and a sum of three doesn't. We had to group the parts until only two were left.

In the spectral form this limit is gone. The price is on the other side: the grid must be even and complete, and every part has to behave in the same way everywhere.

### Running example: What was that cloud part of?

In March 2015 the Madden-Julian oscillation (MJO) was the strongest since we have satellites to watch it [@marshall2016]. The MJO is a region of heavy rain, thousands of kilometres wide, which forms over the Indian Ocean every 30 to 90 days and moves slowly to the east. The winds that come with it can push the warm water of the Pacific to the east as well. The El Niño of that year is the one in [the spectral walkthrough](#gp-spectral).

But the MJO is never alone. Kelvin waves cross it going east at three times its speed, Rossby waves go to the west, and most clouds belong to no wave at all. So for one place and one day, we would like to know: how much of this cloud was MJO, how much was one of the other waves, and how much was just weather?

The data are the daily maps of outgoing longwave radiation from NOAA [@lee2014olr], the heat that the Earth sends to space. High clouds are cold, so they send less, and a low number means a deep storm. We take the mean from 15° S to 15° N in boxes of 3° of longitude, for each day from 1979 to 2024. NOAA already fills the gaps, so the table is complete.

::::{figure}
:label: fig-gp-spectral-grids-start

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "Filler: a picture with longitude from left to right and 180 days from top to bottom. Blue patches of cloud and orange patches of clear sky form stripes, some tilted to the right and some to the left"
}
:::

FILLER. Longitude goes to the right and time goes down (oceanographers know this as a Hovmöller diagram). So anything that travels is a tilted stripe. Tap a place, and compare the stripe with two speeds.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Days, 1 January 1979 to 31 December 2024 | $N_t$ | 16,802 | — |
| Boxes of 3° around the equator | $N_\lambda$ | 120 | — |
| Readings, none missing | $N = N_t N_\lambda$ | 2,016,240 | — |
| Spread after the usual year is taken off | | ▢▢ | W/m² |

One axis of this grid really is a circle. If you go east for long enough, you come back. The other one is time, which has two ends, and we come back to this in [Step 7](#gp-spectral-grids-step-7).

:::{dropdown} Code: download 46 years and average the band

It reads 4.4 GB, one year at a time, and keeps 16 MB. No login is needed.

```python
import tempfile
import urllib.request

import netCDF4
import numpy as np

NOAA = "https://noaa-cdr-outgoing-longwave-radiation-daily-pds.s3.amazonaws.com"
YEARS = range(1979, 2025)


# user
# one year: the mean from 15° S to 15° N in boxes of 3° of longitude, W/m²
# (365 or 366, 120)
def one_year(year: int) -> np.ndarray:
    name = f"data/v02r00/OLR-Daily_v02r00_s{year}0101_e{year}1231.nc"
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        urllib.request.urlretrieve(f"{NOAA}/{name}", file.name)
        with netCDF4.Dataset(file.name) as data:
            band = np.asarray(data["olr"][:, 75:105])
    return band.mean(axis=1).reshape(-1, 120, 3).mean(axis=2)


# (N_t, N_λ) = (16802, 120)
readings = np.concatenate([one_year(year) for year in YEARS])
```
:::

:::{dropdown} Code: take off the usual year

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

N_t, N_lon = readings.shape
# the usual year of each box: a mean and three waves
# (N_t, 7)
year = 2 * np.pi * np.arange(N_t)[:, None] * np.arange(1, 4) / 365.25
usual = np.hstack([np.ones((N_t, 1)), np.cos(year), np.sin(year)])
# what is left is the anomaly
# (N_t, N_λ)
Y = jnp.asarray(readings - usual @ np.linalg.lstsq(usual, readings, rcond=None)[0])
```
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda$, $t$ | longitude and day | $\mathbb{R}$, $\mathbb{R}$ | °, days |
| $y(\lambda, t)$, $\mat{Y}$ | radiation minus its usual value for the place and the time of the year | $\mathbb{R}$, $\mathbb{R}^{N_t \times N_\lambda}$ | W/m² |
| $f_i$, $\mat{F}_i$ | part $i$: MJO, Kelvin, Rossby or red noise | $\mathbb{R}$, $\mathbb{R}^{N_t \times N_\lambda}$ | W/m² |
| $m$ | how many waves fit around the Earth, positive to the east | $\mathbb{Z}$ | — |
| $\omega$ | frequency, never negative | $\mathbb{R}_{\ge 0}$ | cycles per day |
| $\hat{y}_{m\omega}$ | how much of wave $(m, \omega)$ is in the readings | $\mathbb{C}$ | W/m² |
| $G_i(m, \omega)$ | shape of the spectrum of part $i$ | $\mathbb{R}_{\ge 0}$ | — |
| $s_{i, m\omega}$ | variance of wave $(m, \omega)$ in part $i$ | $\mathbb{R}_{\ge 0}$ | (W/m²)² |
| $a_{m\omega}$ | variance of that wave in the readings: all parts and the noise | $\mathbb{R}_{>0}$ | (W/m²)² |
| $\sigma_i$, $\sigma_\varepsilon$ | size of part $i$, and of the white noise | $\mathbb{R}_{>0}$ | W/m² |
| $c$ | speed of the Kelvin waves | $\mathbb{R}_{>0}$ | m/s |
| $\kappa = m / a_\text{Earth}$ | wavenumber | $\mathbb{R}$ | rad/m |
| $\beta$ | how fast the Coriolis parameter grows to the north, $2.28 \times 10^{-11}$ | $\mathbb{R}$ | 1/(m s) |
| $\tau_\text{red}$ | memory of the red noise | $\mathbb{R}_{>0}$ | days |
| $\mat{A}$ | covariance of all readings, never built | $\mathbb{R}^{N \times N}$ | (W/m²)² |
:::

(gp-spectral-grids-idea)=
## The idea

**ELI5: the mixing desk.** A band plays, and you have a desk with one slider for every pitch. You know roughly what each instrument does: the bass lives at the bottom, the flute at the top, and the drums are a bit everywhere. If you want to hear only the bass, you look at each slider and ask what share of this pitch usually comes from the bass, and you leave the slider at that height. For the flute you start again with other shares. A sixth musician walks in? No new desk is needed, just one more share.

Here a "pitch" is a wave with two numbers: how many times it fits around the Earth, and how often it passes by. And there is one more thing that sound doesn't have, namely a direction.

:::{prf:algorithm} Take a gridded field apart
:label: gp-spectral-grids-alg

**Input:** a complete and even table $\mat{Y}$ of days by longitudes, and a spectrum for each part.

1. Take one 2-D FFT of the readings ([Step 1](#gp-spectral-grids-step-1)).
2. Write one number per wave for each part. A product is one way to do it ([Step 2](#gp-spectral-grids-step-2)), a curve in the plane is another ([Step 3](#gp-spectral-grids-step-3)). Add them up, plus the noise.
3. Score the settings with a sum over the waves ([Step 4](#gp-spectral-grids-step-4)).
4. Multiply each wave with the share of one part, and transform back ([Step 5](#gp-spectral-grids-step-5)). The error bar is one more sum ([Step 6](#gp-spectral-grids-step-6)).

**Output:** a map and an error bar for each part. With the white noise, the maps add up to the readings.
:::

(gp-spectral-grids-build)=
## Build the spectrum

:::{prf:assumption} Independent and stationary parts
:label: gp-spectral-grids-a1
:enumerator: A1

Let's assume that the anomaly is a sum of independent Gaussian processes and white noise with variance $\sigma_\varepsilon^2$:

$$
y(\lambda, t) = \sum_i f_i(\lambda, t) + \varepsilon
$$ (gp-spectral-grids-eq-sum)

and that the covariance of each part depends only on the distance between two readings, in degrees $\Delta \lambda$ and in days $\Delta t$, and not on where and when they are.
:::

:::{aside}
**A1 breaks** in longitude, and quite clearly. The clouds of the MJO live over the warm water of the Indian Ocean and the West Pacific, and over the cold East Pacific there is almost nothing to see. See [the last table](#gp-spectral-grids-which) for a repair that keeps the FFT.
:::

:::{prf:assumption} The grid is even, complete and closes on itself
:label: gp-spectral-grids-a2
:enumerator: A2

There is a reading at each of the $N_t \times N_\lambda$ places. The last box lies next to the first one, and the last day next to the first day.
:::

:::{aside}
**A2 breaks** in time, since 31 December 2024 is no neighbour of 1 January 1979. The damage stays near the two ends, about as far in as the longest memory. With 46 years this is a small part, but a forecast lives exactly there ([Step 7](#gp-spectral-grids-step-7)).
:::

(gp-spectral-grids-step-1)=
### Step 1: One more axis, one more FFT

Uses [A1](#gp-spectral-grids-a1) and [A2](#gp-spectral-grids-a2).

In [5.1](#gp-fft-step-2), a stationary covariance on a ring became diagonal under the FFT. A grid that closes in both directions is a ring of rings, and the same argument works for one axis after the other. The patterns are now travelling waves:

$$
\cos\left( m \lambda - 2\pi \omega t + \varphi \right)
$$ (gp-spectral-grids-eq-wave)

where $\lambda$ is in radians here and $\varphi$ is any phase. With $m > 0$ the wave goes to the east and with $m < 0$ to the west. One 2-D FFT gives the amount $\hat{y}_{m\omega}$ of each of them. We take the unitary FFT, which doesn't change the sum of squares, so the covariance of all readings is

$$
\mat{A} = \mathcal{F}^{-1} \mathrm{diag}(a_{m\omega}) \mathcal{F}
$$ (gp-spectral-grids-eq-diagonal)

Notice what is **not** in $\mathcal{F}$: the kernel. The waves are the same for the MJO, for the weather and for any setting of either. In [3.4](#gp-sums-step-3) the patterns came from the kernels themselves, which had to be computed again for every new setting, and there were never patterns that suited three kernels at once.

:::{dropdown} Which way is east in an FFT?

The FFT gives each axis positive and negative numbers, so every wave of a real field appears twice, at $(f, j)$ and at $(-f, -j)$. The two are complex conjugates and carry the same information. We use $\omega = \vert f \vert$ and $m = -\mathrm{sign}(f) j$, which gives both copies the same name. Then any function $G(m, \omega)$ makes a proper real covariance and we cannot get this wrong. Only for $f = 0$ (a pattern that stands still) there is no direction, and we take the mean over $m$ and $-m$.
:::

(gp-spectral-grids-step-2)=
### Step 2: A product multiplies spectra, and has no direction

Uses [A1](#gp-spectral-grids-a1).

The easy way to get a kernel in two dimensions is to multiply one for each axis, as in [3.3](#gp-grid). In the spectral form the two spectra multiply, and the table has rank one:

$$
k(\Delta \lambda, \Delta t) = k_\lambda(\Delta \lambda) k_t(\Delta t)
$$

$$
G(m, \omega) = G_\lambda(m) G_t(\omega)
$$ (gp-spectral-grids-eq-product)

This is right for ordinary weather, which is born somewhere, lasts a few days and fades. We give it an exponential kernel in longitude and [a chain](#gp-ch4) in days, with $\rho = \exp(-1 / \tau_\text{red})$:

$$
G_\text{red}(m, \omega) = \frac{1}{1 + (m / m_\text{red})^2} \cdot \frac{1}{1 - 2 \rho \cos(2\pi\omega) + \rho^2}
$$ (gp-spectral-grids-eq-red)

This is what people call **red noise**: most of its variance is in the slow waves and the wide ones, like the red end of the light. It matters here, because a slow and wide pattern in the data is not yet a sign of the MJO. The red noise makes them too.

But look at $m$ and $-m$. Two readings vary together by the same amount if we swap them, so $k_\lambda$ is even and $G_\lambda(m) = G_\lambda(-m)$. Therefore a product gives **exactly the same variance to the east and to the west**. No setting can change this. For waves on the equator, where the direction is the whole point, a product cannot be enough.

(The other kind of product, two kernels on the **same** axis, is different. There the spectra are convolved, as for [the season of the CO₂](#gp-spectral-step-3).)

(gp-spectral-grids-step-3)=
### Step 3: A wave is a curve in the plane

Uses [A1](#gp-spectral-grids-a1).

We are free to write any $G(m, \omega) \ge 0$, and physics tells us where the variance of a wave should be. Waves that are trapped at the equator have a fixed relation between their length and their frequency [@kiladis2009]. For Kelvin waves it is a straight line, and for the longest Rossby waves a curve on the other side:

$$
2\pi \omega_\text{Kelvin}(m) = c \kappa
$$

$$
2\pi \omega_\text{Rossby}(m) = -\frac{\beta \kappa}{\kappa^2 + 3 \beta / c}
$$ (gp-spectral-grids-eq-dispersion)

where $\kappa = m / a_\text{Earth}$ is the wavenumber and the frequencies on the left are in radians per second. Both curves share **one** number, the speed $c$. With $c$ = 15 m/s, a Kelvin wave needs 31 days to go around the Earth. We put the variance in a band around each curve, and it gets smaller for shorter waves:

$$
G_\text{Kelvin}(m, \omega) = \exp\left( -\frac{m}{m_\text{Kelvin}} - \frac{(\omega - \omega_\text{Kelvin}(m))^2}{2 b_\text{Kelvin}^2} \right)
$$ (gp-spectral-grids-eq-kelvin)

for $m > 0$ and zero otherwise. The Rossby waves are the same with $m < 0$ and $\vert m \vert$ in the first term. The MJO has no curve that everybody agrees on. So we only say where it is, with one Gaussian bump around $m_\text{MJO}$ waves and a period of $P_\text{MJO}$ days:

$$
G_\text{MJO}(m, \omega) = \exp\left( -\frac{(m - m_\text{MJO})^2}{2 b_m^2} - \frac{(\omega - 1 / P_\text{MJO})^2}{2 b_\omega^2} \right)
$$ (gp-spectral-grids-eq-mjo)

This is one component of the spectral mixture of [5.2](#gp-ch5), in two dimensions. Each shape is then scaled so that $\sigma_i^2$ is the variance of the part at a single reading, and all of them are added:

$$
s_{i, m\omega} = \sigma_i^2 \frac{G_i(m, \omega)}{\frac{1}{N} \sum_{m\omega} G_i(m, \omega)}
$$

$$
a_{m\omega} = \sum_i s_{i, m\omega} + \sigma_\varepsilon^2
$$ (gp-spectral-grids-eq-add)

::::{figure}
:label: fig-gp-spectral-grids-spectra

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "spectra",
  "alt": "On the left the plane of waves, with waves around the Earth from 15 to the west to 15 to the east, and the period going up from slow to fast. On the right the covariance against the distance in longitude and days. Kelvin waves are a line on the left and a tilted stripe on the right"
}
:::

The spectrum and the covariance of the parts that are switched on (computed from [these equations](#gp-spectral-grids-eq-add) with the first guesses). Then press "Force one product", which keeps the covariance along each axis and multiplies them.
::::

So how bad is it to stay with Kronecker products? We can always write a table as a sum of products (this is its singular value decomposition). On a smaller grid with our first guesses, the four parts together need **27** products to be right to 1 %. The red noise is one of them, the MJO needs two (one bump and its mirror image) and the rest is for the two kinds of waves. [3.4](#gp-sums) can solve two.

:::{dropdown} Code: a table of variances for each part

```python
A_EARTH, BETA, DAY = 6.371e6, 2.28e-11, 86400.0

SETTINGS = {
    "mjo": 6.0, "mjo_waves": 1.8, "mjo_period": 45.0,
    "mjo_waves_width": 1.2, "mjo_freq_width": 0.006,
    "kelvin": 4.0, "kelvin_reach": 5.0, "kelvin_width": 0.012,
    "rossby": 5.0, "rossby_reach": 5.0, "rossby_width": 0.008,
    "speed": 15.0,
    "red": 11.0, "red_days": 4.0, "red_reach": 6.0,
    "noise": 2.0,
}  # fmt: skip


# user
# the waves of the grid: m waves around the Earth (east is positive), ω cycles a day
# (N_t, N_λ) each
def waves(N_t, N_lon):
    f = jnp.fft.fftfreq(N_t)[:, None]
    j = jnp.fft.fftfreq(N_lon, 1 / N_lon)[None, :]
    # cos(mλ - 2πωt) and its mirror image are the same wave
    return jnp.where(f > 0, -j, j) + 0 * f, jnp.abs(f) + 0 * j


# user
# a shape becomes a spectrum: the same for a wave and its mirror image, with mean σ²
def part(size, shape):
    mirror = jnp.roll(shape[::-1, ::-1], (1, 1), axis=(0, 1))
    shape = 0.5 * (shape + mirror)
    return size**2 * shape / shape.mean()


# user
def bell(x, width):
    return jnp.exp(-0.5 * (x / width) ** 2)


# user
# one table of variances for each part, (W/m²)²
def spectra(s, N_t, N_lon):
    m, w = waves(N_t, N_lon)
    # wavenumber in radians per metre, and cycles a day from radians a second
    k, cycles = m / A_EARTH, DAY / (2 * jnp.pi)
    # ω = c k to the east, ω = -β k / (k² + 3β/c) to the west
    kelvin = s["speed"] * k * cycles
    rossby = -BETA * k / (k**2 + 3 * BETA / s["speed"]) * cycles
    rho = jnp.exp(-1 / s["red_days"])
    return {
        "mjo": part(
            s["mjo"],
            bell(m - s["mjo_waves"], s["mjo_waves_width"])
            * bell(w - 1 / s["mjo_period"], s["mjo_freq_width"]),
        ),
        "kelvin": part(
            s["kelvin"],
            (m > 0)
            * jnp.exp(-m / s["kelvin_reach"])
            * bell(w - kelvin, s["kelvin_width"]),
        ),
        "rossby": part(
            s["rossby"],
            (m < 0)
            * jnp.exp(m / s["rossby_reach"])
            * bell(w - rossby, s["rossby_width"]),
        ),
        # a product: a chain in time, an exponential kernel in longitude
        "red": part(
            s["red"],
            1
            / (1 - 2 * rho * jnp.cos(2 * jnp.pi * w) + rho**2)
            / (1 + (m / s["red_reach"]) ** 2),
        ),
    }
```
:::

(gp-spectral-grids-solve)=
## Solve it wave by wave

(gp-spectral-grids-step-4)=
### Step 4: The score is a sum over the waves

Uses [A1](#gp-spectral-grids-a1) and [A2](#gp-spectral-grids-a2).

Every wave is now its own small problem: one number $\hat{y}_{m\omega}$ with a known variance $a_{m\omega}$. So the score of [5.1](#gp-fft-step-4) only gets a second index:

$$
\log p(\mat{Y}) = -\frac{1}{2} \sum_{m\omega} \left( \frac{\vert \hat{y}_{m\omega} \vert^2}{a_{m\omega}} + \log a_{m\omega} + \log 2\pi \right)
$$ (gp-spectral-grids-eq-score)

where the sum goes over all $N$ entries of the FFT, both copies of each wave. The readings come in only through $\vert \hat{y}_{m\omega} \vert^2$, their periodogram, and this never changes. So we take the FFT **once**, before the fit. After that a score is a few additions and a logarithm per wave, and the gradient has no eigendecomposition in it.

| | One big table | Two Kronecker products | Waves |
|:--|--:|--:|--:|
| Parts it can hold | any | those that fit in two products | any, if stationary |
| Storage | $N^2$, 33 TB | $2 (N_t^2 + N_\lambda^2)$, 4.5 GB | $N$ per part, 16 MB |
| Work, once | — | — | $5 N \log_2 N$, about $2 \times 10^{8}$ |
| Work for one score | $N^3 / 3$, about $3 \times 10^{18}$ | about $10 (N_t^3 + N_\lambda^3)$, about $5 \times 10^{13}$ | a few $N$ per part, about $10^{8}$ |
| Measured on one core | does not fit | not run | ▢▢ |

For a sum of two or three parts on a small grid all of this is a luxury. Here it decides if we can do the problem on a laptop.

:::{dropdown} Code: the score, twice

The first version is the equation. The second one is the same Gaussian as an operator in gaussx, which is useful when you want to give it to something else, for example to conjugate gradients when there are gaps.

```python
import gaussx_linalg as gl
import lineax as lx


# user
# log p(Y) from the periodogram
def score(s, power):
    total = sum(spectra(s, *power.shape).values()) + s["noise"] ** 2
    return -0.5 * jnp.sum(power / total + jnp.log(2 * jnp.pi * total))


# |ŷ|², once
# (N_t, N_λ)
power = jnp.abs(jnp.fft.fft2(Y, norm="ortho")) ** 2
value = score(SETTINGS, power)

# today (gaussx): the same number from the operator
# A = F⁻¹ diag(s) F
total = sum(spectra(SETTINGS, *Y.shape).values()) + SETTINGS["noise"] ** 2
A = gl.circulant_from_symbol(total, tags=lx.positive_semidefinite_tag)
y = Y.ravel()
same = -0.5 * (y @ gl.solve(A, y) + gl.logdet(A) + y.size * jnp.log(2 * jnp.pi))
```
:::

**The settings.** There are 16 of them, and we take the ones with the highest score.

| Part | Size | Where it lives | First guess | Fitted |
|:--|--:|:--|--:|--:|
| MJO | 6 W/m² | waves around the Earth, and period | 1.8, 45 days | ▢▢ |
| Kelvin waves | 4 W/m² | on the line of speed $c$ | 15 m/s | ▢▢ |
| Rossby waves | 5 W/m² | on the curve of the same $c$ | 15 m/s | ▢▢ |
| Red noise | 11 W/m² | everywhere, memory $\tau_\text{red}$ | 4 days | ▢▢ |
| White noise | 2 W/m² | everywhere | | ▢▢ |

The number that we are most curious about is $c$. It is a physical quantity, and there are measurements to compare it with.

(gp-spectral-grids-read)=
## Read one part

(gp-spectral-grids-step-5)=
### Step 5: Each part takes its share of each wave

Uses [A1](#gp-spectral-grids-a1) and [A2](#gp-spectral-grids-a2).

For one part and white noise, the posterior mean was [a filter](#gp-fft-step-3). With more parts, everything that isn't part $i$ plays the role of the noise:

$$
\hat{f}_{i, m\omega} = \frac{s_{i, m\omega}}{a_{m\omega}} \hat{y}_{m\omega}
$$

$$
\mathbb{E}[\mat{F}_i \mid \mat{Y}] = \mathcal{F}^{-1}[\hat{f}_i]
$$ (gp-spectral-grids-eq-share)

The shares of all parts and of the white noise add up to one for every wave, so the maps add up to the readings.

This has a well-known relative. Since 1999, the usual way to see the MJO or the Kelvin waves is to draw a box in this plane, keep all waves inside and drop the rest [@wheeler1999]. In our language, that is a share of **one** inside the box and **zero** outside. It is simple and it has served the field very well. But inside the box there is red noise too, and all of it is then called MJO.

::::{figure}
:label: fig-gp-spectral-grids-share

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "The plane of waves, coloured by the share that one part gets. For the MJO the share is high for one to three waves to the east every 30 to 60 days and fades around it. A dashed box shows the waves that the usual way keeps"
}
:::

Tap a wave to see who gets it. The dashed box is the usual way, which keeps everything inside. (Shares from the first guesses.)
::::

::::{figure}
:label: fig-gp-spectral-grids-split

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "Filler: the picture of the first figure, taken apart. The MJO is a few wide stripes that go slowly to the right, the Kelvin waves are thin and flatter stripes to the right, the Rossby waves lean to the left, and the red noise is patches without a direction"
}
:::

FILLER. Switch between the parts, and tap a place to see its sum.
::::

| W/m², 16 March 2015 at 160° E | GP | The usual way |
|:--|--:|--:|
| MJO | ▢▢ ± ▢▢ | ▢▢ |
| Kelvin waves | ▢▢ ± ▢▢ | ▢▢ |
| Rossby waves | ▢▢ ± ▢▢ | ▢▢ |
| Red noise and white noise | ▢▢ | ▢▢ |
| **What the satellite saw** | ▢▢ | ▢▢ |

:::{dropdown} Code: read the parts and their error bars

```python
parts = spectra(SETTINGS, *Y.shape)
# y in waves
Y_hat = jnp.fft.fft2(Y, norm="ortho")
# the share of each part in each wave, and back to longitude and days
# (N_t, N_λ) each
maps = {
    name: jnp.fft.ifft2(s_i / total * Y_hat, norm="ortho").real
    for name, s_i in parts.items()
}
# one error bar for the whole map
bars = {name: jnp.sqrt(jnp.mean(s_i - s_i**2 / total)) for name, s_i in parts.items()}
```
:::

(gp-spectral-grids-step-6)=
### Step 6: One error bar for the whole map

Uses [A1](#gp-spectral-grids-a1) and [A2](#gp-spectral-grids-a2).

What we still don't know about part $i$ is, for each wave, its prior variance minus what we learned. The variance at any place and day is the mean of this over all the waves, and the parts trade with each other as in [3.4](#gp-sums-step-6):

$$
\mathbb{V}[f_i \mid \mat{Y}] = \frac{1}{N} \sum_{m\omega} s_{i, m\omega} \left( 1 - \frac{s_{i, m\omega}}{a_{m\omega}} \right)
$$

$$
\mathrm{Cov}[f_i, f_j \mid \mat{Y}] = -\frac{1}{N} \sum_{m\omega} \frac{s_{i, m\omega} s_{j, m\omega}}{a_{m\omega}}
$$ (gp-spectral-grids-eq-variance)

for $i \ne j$, at the same place and day. There is no $\lambda$ and no $t$ on the right side. The error bar is **the same everywhere**, since the grid has no gaps and the model treats all places alike. This is convenient, and it is also a warning. If the errors turn out larger over Indonesia than over Peru, then the model is wrong about this ([A1](#gp-spectral-grids-a1)) and the single number will hide it.

The second equation tells us when a question has no answer. Two parts trade when they claim the **same waves**. With our first guesses, the errors of the Kelvin waves and of the Rossby waves have a correlation of 0.00, because one goes east and the other goes west. The MJO and the red noise have −0.54. So when somebody asks if a slow cloud was MJO or just red noise, the honest answer has a wide bar, for any method.

(gp-spectral-grids-step-7)=
### Step 7: Longitude is a circle and time is not

Uses [A1](#gp-spectral-grids-a1), and [A2](#gp-spectral-grids-a2) only for longitude.

If we want to know where the MJO will be in two weeks, we stand at the end of the record. There the FFT is at its worst, since for it the day after the last one is the first day of 1979. [5.1](#gp-fft-step-5) shows what this does.

But nobody forces us to transform both axes. We do it for longitude, where it is exact, and leave the days as they are. Each number of waves $m$ is still independent of the others, so instead of one system with all readings we have $N_\lambda$ small ones, with only the last $N_\text{past}$ days in each:

$$
C_{i, m}(\Delta t) = \frac{1}{N_\text{long}} \sum_{\omega} s_{i, m\omega} e^{2\pi \mathrm{i} \omega \Delta t}
$$ (gp-spectral-grids-eq-lags)

$$
\mathbb{E}[\hat{\vect{f}}_{i, m} \mid \mat{Y}] = \mat{C}_{i, m} \mat{A}_m^{-1} \hat{\vect{y}}_m
$$ (gp-spectral-grids-eq-ahead)

where $\hat{\vect{y}}_m \in \mathbb{C}^{N_\text{past}}$ is the FFT of the last days along longitude only, $\mat{A}_m \in \mathbb{C}^{N_\text{past} \times N_\text{past}}$ is its covariance (all parts and the noise), and $\mat{C}_{i, m} \in \mathbb{C}^{N_\text{ahead} \times N_\text{past}}$ is the covariance of part $i$ between the days ahead and the past ones. The frequencies in [Equation %s](#gp-spectral-grids-eq-lags) are positive and negative here, and $N_\text{long}$ is any number of days that is much longer than the memory. With 120 days of the past, this is 120 systems of size 120, which is nothing. The same trick gives clean maps for the last weeks of the record.

::::{figure}
:label: fig-gp-spectral-grids-ahead

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Filler: forty days before today and thirty days after it, longitude against time. The stripes of the forecast continue below the line and fade out, while in the other view they stay strong"
}
:::

FILLER. All waves without the noise, as we would have said it on that day, and as it came.
::::

The forecast fades because each part forgets, and the width of its bump in $\omega$ says how fast. A sharp line in the spectrum is a clock, which you can predict forever. A wide one is forgotten in a few days.

:::{dropdown} Code: thirty days ahead

```python
# user
# from the last N_past days to the next N_ahead, one system for each m
# past: (N_past, N_λ) → (N_ahead, N_λ)
def forecast(s, past, N_ahead, names, N_long=1024):
    N_past, N_lon = past.shape
    tables = spectra(s, N_long, N_lon)
    # covariance in days, for each m: C_m(t - t')
    # (N_long, N_λ)
    C_all = jnp.fft.ifft(sum(tables.values()) + s["noise"] ** 2, axis=0)
    C_part = jnp.fft.ifft(sum(tables[name] for name in names), axis=0)
    old, new = jnp.arange(N_past), N_past + jnp.arange(N_ahead)

    def one_wave(c_all, c_part, y_m):
        # (N_past, N_past), then (N_ahead, N_past)
        v = jnp.linalg.solve(c_all[old[:, None] - old], y_m)
        return c_part[new[:, None] - old] @ v

    past_hat = jnp.fft.fft(past, axis=1)
    ahead = jax.vmap(one_wave, in_axes=1, out_axes=1)(C_all, C_part, past_hat)
    return jnp.fft.ifft(ahead, axis=1).real


# the last 120 days, and the organised parts 30 days ahead
ahead = forecast(SETTINGS, Y[-120:], 30, ["mjo", "kelvin", "rossby"])
```
:::

(gp-spectral-grids-check)=
## Against the usual way

We will compare with the boxes of @wheeler1999 on two tests, and nothing here has been run yet:

1. **Know the truth.** Nobody can measure the true MJO without the weather. So we make up twelve fields: the waves come from boxes and not from our curves, and the red noise is made from the real record with its waves shuffled. None of it is a draw from our model.
2. **Hide the future.** Stand at 200 days between 2010 and 2024, use only what was known on that day, and predict the cloudiness 5, 10 and 20 days ahead. The boxes get zeros for the days that they don't have, which is how it is often done in real time. The settings are fitted on 1979 to 2009.

| Test | Climatology | Boxes | One product and noise | Sum of GPs |
|:--|--:|--:|--:|--:|
| Made-up fields, error of the MJO (rms), W/m² | — | ▢▢ | ▢▢ | ▢▢ |
| Made-up fields, readings inside two error bars, % | — | no bars | ▢▢ | ▢▢ |
| Hidden days, 5 ahead, error (rms), W/m² | ▢▢ | ▢▢ | ▢▢ | ▢▢ |
| Hidden days, 10 ahead | ▢▢ | ▢▢ | ▢▢ | ▢▢ |
| Hidden days, 20 ahead | ▢▢ | ▢▢ | ▢▢ | ▢▢ |
| Score on 1979 to 2009 | — | — | ▢▢ | ▢▢ |

The third column is there to see what the direction is worth. It is the best model that a single Kronecker product allows.

(gp-spectral-grids-which)=
## When the waves are not enough

| Your situation | What happens | Then |
|:--|:--|:--|
| One axis, one signal | the same with one index | [5.1](#gp-fft) |
| Three axes (longitude, latitude, time) | one more FFT, still $N \log N$ | this page |
| You don't know the shape of the spectrum | let the data choose the bumps | [5.2](#gp-ch5) |
| The parts are stronger in some places | divide each box by its own spread first, and multiply back at the end | this page, if all parts share that spread |
| Places are irregular, or the behaviour changes from place to place, but you only have two products | waves are no longer the patterns, eigenvectors are | [3.4](#gp-sums) |
| A few gaps | the solve is no longer a division, but a product with $\mat{A}$ still is two FFTs | conjugate gradients, [8.1](#gp-ch8) |
| Scattered readings, like satellite tracks | no grid at all | a few hundred waves and least squares, [the spectral walkthrough](#gp-spectral) |

So here is how sums compare in the two forms:

| | Kronecker ([3.4](#gp-sums)) | Spectral (this page) |
|:--|:--|:--|
| Independent patterns | come from the kernels | always the same waves |
| How many parts | any number, in at most two products | any number |
| Things that travel | no | yes |
| Uneven spacing, coastlines, trends | yes | no |

**The thing to remember:** on an even grid, parts add up wave by wave, and each part gets back its share.

## How it was run

Not yet. The snippets were run on small random grids, and the score, the parts, the error bars and the forecast agree with a dense solve to twelve digits or more. The download was tried on 2015, and NOAA's bucket has a file for every year from 1979 to 2024. The filler fields are one random draw from the model with the first guesses.
