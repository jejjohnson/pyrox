---
title: "5.3 · 2-D grids, products and sums"
subtitle: "Gaussian processes · the spectral form, composed"
short_title: "2-D grids, products, sums"
description: "Thirty-eight years of daily cloudiness around the equator as a sum of travelling waves, a slow part and red noise: one FFT over longitude and days, a spectrum for each part, and as many parts as we like at the price of one."
label: "gp-spectral-grids"
date: "2026-12-25"
keywords: ["Gaussian processes", "spectral form", "FFT", "red noise", "Madden-Julian oscillation", "Kelvin waves", "additive models", "gaussx"]
---

+++ {"part": "abstract"}

On an evenly spaced grid that closes on itself, waves are the independent patterns of **every** stationary covariance. So if we add up five Gaussian processes, we don't have to look for new patterns: we add five numbers for each wave. We use this on the clouds around the equator, where slow storms going east, faster waves going east, others going west, El Niño and plain weather all lie on top of each other, and we take them apart with one FFT.

+++

(gp-spectral-grids-problem)=
## The problem

In [5.1](#gp-fft) we had one line of readings and one signal, and the FFT turned the solve into a division. Real fields have two axes or more, and usually more than one thing going on. [3.4](#gp-sums) had both. It wrote a trend, a season and the weather as a sum of Kronecker products, and there was a hard limit: a sum of **two** products has an exact solution and a sum of three doesn't. We had to group the parts until only two were left.

In the spectral form this limit is gone. The price is on the other side: the grid must be even and complete, and every part has to behave in the same way everywhere.

### Running example: What was that cloud part of?

In March 2015 the Madden-Julian oscillation (MJO) was the strongest since we have satellites to watch it [@marshall2016]. The MJO is a region of heavy rain, thousands of kilometres wide, which forms over the Indian Ocean every 30 to 90 days and moves slowly to the east. The winds that come with it can push the warm water of the Pacific to the east as well. The El Niño of that year is the one in [the spectral walkthrough](#gp-spectral).

But the MJO is never alone. Kelvin waves cross it going east at more than twice its speed, Rossby waves go to the west, and most clouds belong to no wave at all. So for one place and one day, we would like to know: how much of this cloud was MJO, how much was one of the other waves, and how much was just weather?

The data are the daily maps of outgoing longwave radiation from NOAA [@lee2014olr], the heat that the Earth sends to space. High clouds are cold, so they send less, and a low number means a deep storm. We take the mean from 15° S to 15° N in boxes of 3° of longitude, for each day from 1987 to 2024. The record begins in 1979, but it has 26 empty days before the spring of 1986, and we need a table without holes.

::::{figure}
:label: fig-gp-spectral-grids-start

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "A picture with longitude from left to right and 180 days from top to bottom. Blue patches of cloud and orange patches of clear sky form stripes, some tilted to the right and some to the left"
}
:::

The first half of 2015. Longitude goes to the right and time goes down (oceanographers know this as a Hovmöller diagram). So anything that travels is a tilted stripe. Tap a place, and compare the stripe with two speeds. The square is the place that we take apart below.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Days, 1 January 1987 to 31 December 2024 | $N_t$ | 13,880 | — |
| Boxes of 3° around the equator | $N_\lambda$ | 120 | — |
| Readings, none missing | $N = N_t N_\lambda$ | 1,665,600 | — |
| Spread after the usual year is taken off | | 15.7 | W/m² |

One axis of this grid really is a circle. If you go east for long enough, you come back. The other one is time, which has two ends, and we come back to this in [Step 7](#gp-spectral-grids-step-7).

:::{dropdown} Code: download 38 years and average the band

It reads 3.6 GB, one year at a time, and keeps 13 MB. No login is needed.

```python
import tempfile
import urllib.request

import netCDF4
import numpy as np

NOAA = "https://noaa-cdr-outgoing-longwave-radiation-daily-pds.s3.amazonaws.com"
YEARS = range(1987, 2025)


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


# (N_t, N_λ) = (13880, 120)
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
| $f_i$, $\mat{F}_i$ | part $i$: MJO, Kelvin, Rossby, slow part or red noise | $\mathbb{R}$, $\mathbb{R}^{N_t \times N_\lambda}$ | W/m² |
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
| $\sigma_\text{red}(m)$, $\tau_\text{red}(m)$ | size of one wave of the red noise, and its memory | $\mathbb{R}_{>0}$ | W/m², days |
| $u_\text{red}$ | how fast the red noise drifts to the west | $\mathbb{R}_{>0}$ | m/s |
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
**A1 breaks** in longitude, and quite clearly. The clouds of the MJO live over the warm water of the Indian Ocean and the West Pacific, and over the cold East Pacific there is much less to see. The spread of the anomaly goes from 11 W/m² to 22 W/m² along the equator, and the model says 15.6 everywhere. See [the last table](#gp-spectral-grids-which) for a repair that keeps the FFT.
:::

:::{prf:assumption} The grid is even, complete and closes on itself
:label: gp-spectral-grids-a2
:enumerator: A2

There is a reading at each of the $N_t \times N_\lambda$ places. The last box lies next to the first one, and the last day next to the first day.
:::

:::{aside}
**A2 breaks** in time, since 31 December 2024 is no neighbour of 1 January 1987. The damage stays near the two ends, about as far in as the longest memory. With 38 years this is a small part, but a forecast lives exactly there ([Step 7](#gp-spectral-grids-step-7)).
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

This is the first thing to try for ordinary weather, which is born somewhere, lasts a few days and fades: any kernel in longitude, times [a chain](#gp-ch4) in days. Its spectrum has most of the variance in the slow waves and the wide ones, like the red end of the light, and therefore people call it **red noise**. It matters here, because a slow and wide pattern in the data is not yet a sign of the MJO. The red noise makes them too.

But look at $m$ and $-m$. Two readings vary together by the same amount if we swap them, so $k_\lambda$ is even and $G_\lambda(m) = G_\lambda(-m)$. Therefore a product gives **exactly the same variance to the east and to the west**. No setting can change this. For waves on the equator, where the direction is the whole point, a product cannot be enough.

It isn't enough for the weather either. A product has one memory for everything, but a small cluster of storms is gone after a day and a cloudy region as wide as an ocean stays for two weeks. In the plane of waves this costs us nothing to repair. We give each $m$ its own chain, with its own size and memory, and let all of them drift slowly to the west with the trade winds:

$$
s_{\text{red}, m\omega} = \sigma_\text{red}(m)^2 \frac{1 - \rho_m^2}{1 - 2 \rho_m \cos(2\pi\omega_m) + \rho_m^2}
$$ (gp-spectral-grids-eq-red)

where $\rho_m = \exp(-1 / \tau_\text{red}(m))$, and $\omega_m = \omega + u_\text{red} \kappa / 2\pi$ is the frequency for somebody who drifts along (in the same units). For $\sigma_\text{red}$ and $\tau_\text{red}$ we fit the values at ten widths and draw lines between them.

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

where $\kappa = m / a_\text{Earth}$ is the wavenumber and the frequencies on the left are in radians per second. Both curves share **one** number, the speed $c$. With $c$ = 12 m/s, a Kelvin wave needs 39 days to go around the Earth. We put the variance in a band around each curve, and it gets smaller for shorter waves:

$$
G_\text{Kelvin}(m, \omega) = \exp\left( -\frac{m}{m_\text{Kelvin}} - \frac{(\omega - \omega_\text{Kelvin}(m))^2}{2 b_\text{Kelvin}^2} \right)
$$ (gp-spectral-grids-eq-kelvin)

for $m > 0$ and zero otherwise. The Rossby waves are the same with $m < 0$ and $\vert m \vert$ in the first term. The MJO has no curve that everybody agrees on. So we only say where it is, with one Gaussian bump around $m_\text{MJO}$ waves and a period of $P_\text{MJO}$ days, for $m > 0$ and zero otherwise:

$$
G_\text{MJO}(m, \omega) = \exp\left( -\frac{(m - m_\text{MJO})^2}{2 b_m^2} - \frac{(\omega - 1 / P_\text{MJO})^2}{2 b_\omega^2} \right)
$$ (gp-spectral-grids-eq-mjo)

This is (half of) one component of the spectral mixture of [5.2](#gp-ch5), in two dimensions. The condition $m > 0$ looks like a detail and it is not. Without it the bump has a tail to the west, and then it also takes patterns that stand still and calls them MJO. On [made-up fields](#gp-spectral-grids-check) the error of the MJO was 4.8 W/m² with the tail and 3.0 without.

The fifth part is for El Niño, which moves the clouds over the Pacific for a year or more. It is a product again, a bump at frequency zero times a bump at two or three waves around the Earth, with no direction. Each of these four shapes is then scaled so that $\sigma_i^2$ is the variance of the part at a single reading, and all of them are added to the red noise, which has its size in it already:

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

The spectrum and the covariance of the parts that are switched on ([these equations](#gp-spectral-grids-eq-add) with the fitted settings of [Step 4](#gp-spectral-grids-step-4)). "Show the record" puts the power that the satellite saw next to it. "Force one product" keeps the covariance along each axis and multiplies them.
::::

So how bad is it to stay with Kronecker products? We can always write a table as a sum of products (this is its singular value decomposition). With one product, the table of variances of our fitted sum is off by 29 %. We need **three** products to be right to 10 % and **nine** for 1 %. [3.4](#gp-sums) can solve two.

:::{dropdown} Code: a table of variances for each part

```python
A_EARTH, BETA, DAY = 6.371e6, 2.28e-11, 86400.0

# the settings with the highest score
SETTINGS = {
    "mjo": 4.93, "mjo_waves": 0.62, "mjo_period": 47.1,
    "mjo_waves_width": 2.14, "mjo_freq_width": 0.0111,
    "kelvin": 6.62, "kelvin_reach": 2.70, "kelvin_width": 0.0665,
    "rossby": 4.77, "rossby_reach": 5.92, "rossby_width": 0.136,
    "speed": 11.8,
    "slow": 4.71, "slow_freq": 0.00112, "slow_waves": 2.39, "slow_waves_width": 1.08,
    # the red noise: size and memory at ten widths, and a drift to the west
    "red_size": [24.2, 21.1, 25.5, 27.2, 26.1, 21.1, 14.0, 7.52, 3.33, 1.13],
    "red_days": [5.90, 8.66, 13.4, 10.9, 5.51, 2.75, 1.27, 0.655, 0.538, 0.654],
    "drift": 0.814,
    "noise": 1.26,
}  # fmt: skip
KNOTS = jnp.array([0, 1, 2, 3, 5, 8, 13, 22, 36, 60])


# user
# the waves of the grid: m waves around the Earth (east is positive), ω cycles a day
# (N_t, N_λ) each
def waves(N_t, N_lon):
    f = jnp.fft.fftfreq(N_t)[:, None]
    j = jnp.fft.fftfreq(N_lon, 1 / N_lon)[None, :]
    # cos(mλ - 2πωt) and its mirror image are the same wave
    return jnp.where(f > 0, -j, j) + 0 * f, jnp.abs(f) + 0 * j


# user
# the same for a wave and its mirror image
def even(shape):
    return 0.5 * (shape + jnp.roll(shape[::-1, ::-1], (1, 1), axis=(0, 1)))


# user
# a shape becomes a spectrum with mean σ²
def part(size, shape):
    return size**2 * even(shape) / shape.mean()


# user
def bell(x, width):
    return jnp.exp(-0.5 * (x / width) ** 2)


# user
# a chain of days with its own size and memory for each m, seen by somebody who drifts
def red_noise(s, m, w, cycles):
    def between(values):
        x = jnp.log1p(jnp.abs(m))
        return jnp.exp(jnp.interp(x, jnp.log1p(KNOTS), jnp.log(jnp.array(values))))

    size, rho = between(s["red_size"]), jnp.exp(-1 / between(s["red_days"]))
    moved = w + s["drift"] * m / A_EARTH * cycles
    chain = (1 - rho**2) / (1 - 2 * rho * jnp.cos(2 * jnp.pi * moved) + rho**2)
    return even(size**2 * chain)


# user
# one table of variances for each part, (W/m²)²
def spectra(s, N_t, N_lon):
    m, w = waves(N_t, N_lon)
    # wavenumber in radians per metre, and cycles a day from radians a second
    k, cycles = m / A_EARTH, DAY / (2 * jnp.pi)
    # ω = c k to the east, ω = -β k / (k² + 3β/c) to the west
    kelvin = s["speed"] * k * cycles
    rossby = -BETA * k / (k**2 + 3 * BETA / s["speed"]) * cycles
    return {
        "mjo": part(
            s["mjo"],
            (m > 0)
            * bell(m - s["mjo_waves"], s["mjo_waves_width"])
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
        "slow": part(
            s["slow"],
            bell(w, s["slow_freq"])
            * bell(jnp.abs(m) - s["slow_waves"], s["slow_waves_width"]),
        ),
        "red": red_noise(s, m, w, cycles),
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
| Storage | $N^2$, 22 TB | $2 (N_t^2 + N_\lambda^2)$, 3.1 GB | $N$ per part, 13 MB |
| Work, once | — | — | $5 N \log_2 N$, about $2 \times 10^{8}$ |
| Work for one score | $N^3 / 3$, about $1.5 \times 10^{18}$ | about $10 (N_t^3 + N_\lambda^3)$, about $3 \times 10^{13}$ | a few $N$ per part, about $10^{8}$ |
| Measured on one core | does not fit | not run | 0.5 s |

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

In the fit we go one step further. The spectra are smooth, so we take the mean of the periodogram over neighbouring frequencies. This leaves 467 rows instead of 6,941, a score takes 9 ms, and the whole fit takes about 20 seconds on one core. At the end, the score with all waves differs by 2 in 5 million.

**The settings.** There are 38 of them (21 belong to the red noise), and we take the ones with the highest score.

| Part | Size | Where it lives |
|:--|--:|:--|
| MJO | 4.9 W/m² | 1 to 4 waves around the Earth, period of 47 days |
| Kelvin waves | 6.6 W/m² | on the line of speed $c$ = 11.8 m/s, in a wide band |
| Rossby waves | 4.8 W/m² | on the curve of the same $c$, in a very wide band |
| Slow part | 4.7 W/m² | about two waves around the Earth, slower than a year |
| Red noise | 11.4 W/m² | everywhere; memory of 13 days for two waves around the Earth and less than a day for 22; drifts to the west at 0.8 m/s |
| White noise | 1.3 W/m² | everywhere |

The number that we were most curious about is $c$. It is a physical quantity. A shallow layer of water with waves of 11.8 m/s would be 14 m deep, and the waves that carry clouds usually give 12 to 50 m [@kiladis2009]. With two waves around the Earth in 47 days, the MJO moves at 5 m/s.

The Rossby band deserves a warning. Its width is 0.14 cycles a day, which is more than the whole curve goes up. So this part isn't a clean wave. It is more like "anything that goes to the west and that the red noise can't explain". The Kelvin band has half that width, and part of this problem.

**Do we need all of this?** We can leave parts out and fit again:

| The sum | Settings | Score below the best | Period of the "MJO", days |
|:--|--:|--:|--:|
| All five parts | 38 | 0 | 47 |
| without the slow part | 34 | 365 | 171 |
| without the MJO | 33 | 793 | — |
| without the Kelvin waves | 35 | 6,091 | 63 |
| without the Rossby waves | 35 | 6,634 | 47 |
| only the red noise | 22 | 23,893 | — |
| the three waves and a red noise with one memory | 16 | 67,923 | 904 |
| one product, with a free size at each width and each tempo | 19 | 86,017 | — |

Look at the last column. Our first model was the one with three waves and a simple red noise, and its MJO had a period of two and a half years. The red noise had no room for El Niño, so the bump of the MJO went there, because that raised the score the most. A part doesn't know its name. It takes whatever the other parts leave on the table, so **the parts that we don't care about have to be good before we can trust the ones that we do**. In this form it is cheap to do so, since one more part is only one more table to add.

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
  "alt": "The plane of waves, coloured by the share that one part gets. For the MJO the share is high for one to three waves to the east every 30 to 60 days and fades around it. An orange line shows the waves that the usual way keeps"
}
:::

Tap a wave to see who gets it. The orange line is the usual way, which keeps everything inside. 
::::

::::{figure}
:label: fig-gp-spectral-grids-split

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "The picture of the first figure, taken apart. The MJO is a few wide stripes that go slowly to the right, the Kelvin waves are thin and flatter stripes to the right, the Rossby waves lean to the left, and the red noise is patches without a direction"
}
:::

Switch between the parts, and tap a place to see its sum. The parts are drawn with stronger colours than the readings.
::::

Let's go back to the question from the beginning. The MJO of March 2015 was strongest on the 10th, at 169.5° E. The satellite saw 88 W/m² less than usual there:

| W/m², 10 March 2015 at 169.5° E | GP | The usual way |
|:--|--:|--:|
| MJO | −14.0 ± 3.4 | −14.6 |
| Kelvin waves | −9.6 ± 3.9 | −7.9 |
| Rossby waves | −12.4 ± 3.7 | −20.0 |
| Slow part (El Niño) | −8.1 ± 2.1 | — |
| Red noise | −43.1 ± 5.8 | — |
| White noise, or what is left | −0.9 | −45.5 |
| **What the satellite saw** | **−88.1** | **−88.1** |

So about one sixth of this cloud was MJO, and half of it was no wave at all. For the MJO the two ways agree here, and over the 38 years they have a correlation of 0.90. But the boxes give a larger MJO (a spread of 5.6 W/m² against 3.7), since they also keep the red noise in the box. For the Rossby waves the correlation is only 0.32: these are two different things with the same name.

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

The second equation tells us when a question has no answer. Two parts trade when they claim the **same waves**. The errors of the Kelvin waves and of the Rossby waves have a correlation of 0.00, because one goes east and the other goes west. The MJO has −0.31 with the red noise and −0.38 with the Kelvin waves, and the Rossby waves have −0.62 with the red noise. So when somebody asks if a slow cloud was MJO or just red noise, the honest answer has a wide bar, for any method.

(gp-spectral-grids-step-7)=
### Step 7: Longitude is a circle and time is not

Uses [A1](#gp-spectral-grids-a1), and [A2](#gp-spectral-grids-a2) only for longitude.

If we want to know where the MJO will be in two weeks, we stand at the end of the record. There the FFT is at its worst, since for it the day after the last one is the first day of 1987. [5.1](#gp-fft-step-5) shows what this does.

But nobody forces us to transform both axes. We do it for longitude, where it is exact, and leave the days as they are. Each number of waves $m$ is still independent of the others, so instead of one system with all readings we have $N_\lambda$ small ones, with only the last $N_\text{past}$ days in each:

$$
C_{i, m}(\Delta t) = \frac{1}{N_\text{long}} \sum_{\omega} s_{i, m\omega} e^{2\pi \mathrm{i} \omega \Delta t}
$$ (gp-spectral-grids-eq-lags)

$$
\mathbb{E}[\hat{\vect{f}}_{i, m} \mid \mat{Y}] = \mat{C}_{i, m} \mat{A}_m^{-1} \hat{\vect{y}}_m
$$ (gp-spectral-grids-eq-ahead)

where $\hat{\vect{y}}_m \in \mathbb{C}^{N_\text{past}}$ is the FFT of the last days along longitude only, $\mat{A}_m \in \mathbb{C}^{N_\text{past} \times N_\text{past}}$ is its covariance (all parts and the noise), and $\mat{C}_{i, m} \in \mathbb{C}^{N_\text{ahead} \times N_\text{past}}$ is the covariance of part $i$ between the days ahead and the past ones. The frequencies in [Equation %s](#gp-spectral-grids-eq-lags) are positive and negative here, and $N_\text{long}$ is any number of days that is much longer than the memory. With one year of the past, this is 120 systems of size 365, which takes a few seconds. The same trick gives clean maps for the last weeks of the record.

::::{figure}
:label: fig-gp-spectral-grids-ahead

:::{anywidget} figures/spectral-grids.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Forty days before 16 March 2015 and thirty days after it, longitude against time. The small patches of the forecast are gone soon after the line and wide, pale regions stay, while in the other view the clouds are as strong as before"
}
:::

What we would have said on 16 March 2015, with settings from 1987 to 2009, and what came.
::::

The forecast fades because each part forgets, and the width of its bump in $\omega$ says how fast. A sharp line in the spectrum is a clock, which you can predict forever. A wide one is forgotten in a few days.

:::{dropdown} Code: thirty days ahead

```python
# user
# from the last N_past days to the next N_ahead, one system for each m
# past: (N_past, N_λ) → (N_ahead, N_λ)
def forecast(s, past, N_ahead, names, N_long=8192):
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


# the last year, and all parts 30 days ahead
ahead = forecast(SETTINGS, Y[-365:], 30, ["mjo", "kelvin", "rossby", "slow", "red"])
```
:::

(gp-spectral-grids-check)=
## Against the usual way

We compare with the boxes of @wheeler1999 on two tests.

**Hide the future.** We stand at 200 days between 2010 and 2024 and predict the cloudiness 5, 10 and 20 days ahead, with only what was known on that day. The settings and the usual year come from 1987 to 2009. The boxes get zeros for the days that they don't have, and the mean of the last 120 days stays, which is how it can be done in real time. Nobody can predict a single storm two weeks ahead, so we compare means over five days and 30° of longitude.

| Error (rms), W/m² | Usual year | Boxes | One product | Sum of GPs |
|:--|--:|--:|--:|--:|
| 5 days ahead | 10.5 | 10.1 | 9.3 | **8.7** |
| 10 days ahead | 10.4 | 10.3 | 9.8 | **9.4** |
| 20 days ahead | 10.2 | 9.8 | 9.6 | **9.4** |
| Correlation with what came, at 5, 10 and 20 days | — | 0.35, 0.31, 0.35 | 0.50, 0.35, 0.35 | **0.56, 0.43, 0.38** |
| Single readings inside two error bars, % | — | no bars | 90 | 94 to 95 |

The sum is the best at each lead, and each difference is at least four times its standard error over the 200 days. But the gain is modest. At 5 days we remove a sixth of the error and at 20 days a fourteenth, and most of the cloudiness stays unpredictable. The one product is what a single Kronecker product can do at best, and what the sum has on top of it is direction and a memory for each width.

**Know the truth.** Nobody can measure the true MJO without the weather. So we make up fields where we know it. The waves have the same variance everywhere inside their boxes, so their shapes are the ones of the usual way and not ours. The rest has the power of the real record with random phases, after we take the weaker one of east and west for each wave (the real waves go one way). None of it is a draw from our model.

| Eight made-up fields, error (rms), W/m² | Say nothing | Boxes | Sum of GPs | Inside two error bars, % |
|:--|--:|--:|--:|--:|
| MJO | 4.0 | 3.5 | **3.0** | 95 |
| Kelvin waves | 4.0 | 4.3 | 4.1 | 93 |
| Rossby waves | 4.0 | **4.2** | 4.5 | 90 |

For the MJO the sum is clearly better, even though the box is the true shape. For the Rossby waves it is worse than the box. And for the other two waves, neither way is better than a map of zeros! There is so much red noise in the same places that a wave of 4 W/m² can't be seen in a single day at a single place. This is the wide band from [Step 4](#gp-spectral-grids-step-4) again: our Rossby and Kelvin parts also collect weather that happens to go in their direction. So we would use this model for the MJO and for forecasts, and we would not trust its Rossby map.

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

The data, the fits and these figures are in GeoBench's [`reports/gp-equatorial-waves`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-equatorial-waves), and one command runs all of it again in about three minutes on four cores. The code there is in NumPy. The snippets on this page were run on the full record, with the same score and the same parts, and on small grids the score, the parts, the error bars and the forecast agree with a dense solve to twelve digits or more.

Two choices were made after we had seen results, both on a first set of made-up fields. The table above has eight new ones. The bump of the MJO got its condition $m > 0$, and the background became the weaker one of east and west instead of their mean, since the mean had half of the real waves in it. The slow part and the memories for each width came from the real record, after the first fit had put the MJO at 904 days. The settings have a weak prior, a log-normal around the first guess with a factor of $e$.

What is still missing in the model: the spread along the equator is not constant ([A1](#gp-spectral-grids-a1)), and the record has up to twice the power that the model gives it for some waves to the west with periods of 12 to 30 days.
