---
title: "5.1 · A periodic grid: solve by FFT"
subtitle: "Gaussian processes · the spectral form"
short_title: "5.1 Solve by FFT"
description: "One satellite pass from Kamchatka to Antarctica, 2,608 readings without a gap: why the FFT turns the big solve into one division per wave, why the posterior mean is a filter that nobody had to design, what goes wrong at the two ends, and how the filter does against five other satellites."
label: "gp-fft"
date: "2026-12-25"
keywords: ["Gaussian processes", "FFT", "circulant matrix", "Toeplitz matrix", "Whittle likelihood", "filter", "altimetry", "Sentinel-6", "gaussx"]
---

+++ {"part": "abstract"}

If a record is evenly spaced, has no gaps and closes into a ring, then the waves of the Fourier transform don't mix. The big system of equations falls apart into one division per wave, and the FFT takes us there and back. The best guess turns out to be a filter, the kind you would use to smooth a noisy record, but here the model chooses its shape. A satellite pass is even and complete, but it is not a ring. So we also look at what happens when we pretend that it is, how far from the ends this matters, and how to get the exact answer anyway. On 27,160 crossings with other satellites, the filter that comes out of three fitted numbers is as good as the one that experts tuned for the archive.

+++

(gp-fft-problem)=
## The problem

A Gaussian process on $N$ readings needs a solve with an $N \times N$ matrix. In [3.3](#gp-grid) we made this cheap by splitting the matrix into two smaller ones, and we still needed the eigenvectors of both. The question of this page is: when do we know the eigenvectors **before** we have seen the matrix?

We met the answer in [chapter 1](#gp-start-step-7): on an even ring they are always the same waves. There, the satellite tracks happened to cross a circle around Antarctica at even steps, so the ring was real. Most records are not that kind to us. They are even, but they start somewhere and stop somewhere else.

### Running example: One pass from Kamchatka to Antarctica

On 24 June 2022 at 23:05 UTC, the altimeter of Sentinel-6 left the coast of Kamchatka and flew over the open Pacific to the edge of Antarctica. This took 47 minutes. It measured the height of the sea about once per second, and not one of the 2,608 readings is missing. We looked at all 2,357 passes of that summer (June to August) in the archive [@cmems_l3_sla], and this is the longest piece without a gap.

The readings are noisy. The radar sees a footprint of a few kilometres full of waves, and what we get is the mean height with an error of about 2 cm. Many of the features that we care about, such as small eddies, are not much larger than that. So the usual thing to do is to smooth along the track. The archive has a smoothed version as well, and its filter is the same everywhere: on our pass it keeps nearly all of a wave that is longer than 90 km, about half of one of 70 km, and nothing below 55 km.

::::{figure}
:label: fig-gp-fft-data

:::{anywidget} figures/fft.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Sea level anomaly along one satellite pass from 52° N to 66° S, 16,185 km long. It varies between −36 and 46 cm. Zoomed in, the single readings scatter by about 2 cm around a smooth line"
}
:::

The real readings. Zoom in to see the noise, and then look at the two ends side by side. If we close this pass into a ring, Antarctica becomes the neighbour of Kamchatka.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings in a row, none missing | $N$ | 2,608 | — |
| Distance between two readings, mean | $\Delta$ | 6.21 | km |
| The same, smallest and largest | | 6.16, 6.24 | km |
| Length of the pass | | 16,185 | km |
| Mean height, which we take off | | 7.0 | cm |
| Standard deviation of the readings | | 10.5 | cm |
| Mean of the first 20 and of the last 20 readings | | 16.5, 9.1 | cm |

What we call height is the {term}`sea level anomaly <Sea level anomaly>`, so 0 is the usual height of that place. We want three things: the height without the noise and with an error bar, a filter that follows from the data and not from a rule, and the settings of the model.

:::{dropdown} Code: download the pass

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
FOLDER = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/"
FOLDER += "cmems_obs-sl_glo_phy-ssh_my_s6a-lr-l3-duacs_PT1S_202411/2022/06/"
listing = urllib.request.urlopen(f"{STORE}?list-type=2&prefix={FOLDER}").read()
(key,) = re.findall(r"<Key>([^<]*_20220624_[^<]*)</Key>", listing.decode())
file = Path(key).name
if not Path(file).exists():
    urllib.request.urlretrieve(f"{STORE}/{key}", file)

with netCDF4.Dataset(file) as day:
    names = ("time", "latitude", "longitude", "sla_unfiltered", "sla_filtered", "track")
    columns = [np.ma.filled(day[n][:].astype(float), np.nan) for n in names]
time, lat, lon, raw, official, track = np.stack(columns)[:, columns[-1] == 236]
# the longest piece without a missing second
breaks = np.flatnonzero(np.diff(time) * 86400 > 1.5) + 1
piece = max(np.split(np.arange(len(time)), breaks), key=len)
lat, lon = np.radians(lat[piece]), np.radians(lon[piece])
# the length of each step on the sphere, km
chord = np.sin(np.diff(lat) / 2) ** 2
chord += np.cos(lat[1:]) * np.cos(lat[:-1]) * np.sin(np.diff(lon) / 2) ** 2
steps = 2 * 6371.0 * np.arcsin(np.sqrt(chord))

# Shapes: N = 2,608 readings
N, DELTA = len(piece), steps.mean()
mean = 100 * raw[piece].mean()
# (N,), cm
y = jnp.asarray(100 * raw[piece] - mean)
print(N, DELTA.round(2), steps.min().round(2), steps.max().round(2))
```
:::

(gp-fft-idea)=
## The idea

**ELI5: the equaliser.** A song is many tones at once. An equaliser takes them apart, and then each tone has its own slider: a bit more bass, less of the hiss at the top. The nice thing is that the sliders don't get in each other's way. If you move the bass, then the treble stays where it was. After that all tones are added up again, and you hear a song with less hiss.

The height of the sea along a track is such a song. The long waves are eddies and currents, and they are much louder than the noise, so we leave them alone. The shortest ones are nearly all hiss, so we turn them down. A Gaussian process puts every slider in its place by one rule: **how loud is the sea at this wavelength, compared with the noise?**

And why don't the sliders get in each other's way? Because on a ring every place is like any other. This is the part that needs a proof, and it is also the part that fails at the ends of our pass.

:::{prf:algorithm} Exact inference on a ring
:label: gp-fft-alg-method

**Input:** readings $\vect{y}$ on an even ring of $N$ places, a stationary kernel, and the size of the noise.

1. Compute the covariance of the first place with all others, $\vect{c}$ ([Step 1](#gp-fft-step-1)).
2. FFT it. This gives the variance $s_j$ of each wave ([Step 2](#gp-fft-step-2)).
3. FFT the readings, multiply each wave by $s_j / (s_j + \sigma_\varepsilon^2)$, and transform back for the best guess ([Step 3](#gp-fft-step-3)).
4. Add up over the waves for the score ([Step 4](#gp-fft-step-4)).
5. If the record has two ends, repair them ([Step 5](#gp-fft-step-5)).

**Output:** the posterior and the score, both exact on the ring. No $N \times N$ matrix is ever built.
:::

(gp-fft-model)=
## The model

Let $f_n$ be the height at place $n = 0, \dots, N - 1$ along the track, minus the mean of the pass. We need three assumptions.

:::{prf:assumption} Stationary: every place is like any other
:label: gp-fft-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(x, x') = \sigma^2 \left( 1 + \sqrt{3} \frac{r}{\ell} \right) \exp\left( -\sqrt{3} \frac{r}{\ell} \right)
$$ (gp-fft-eq-kernel)

Let's assume that the covariance of two places depends only on their distance $r = |x - x'|$. We take a Matérn-3/2 with size $\sigma$ in cm and reach $\ell$ in km. Any other stationary kernel works in the same way.
:::

:::{aside}
**A1 breaks** where the sea changes its character. A pass over the Pacific sees the calm subtropics and the Antarctic Circumpolar Current in the same half hour.
:::

:::{prf:assumption} An even ring
:label: gp-fft-a2
:enumerator: A2

The places are $\Delta$ apart, none is missing, and after the last one comes the first one again. So the distance between places $n$ and $n'$ is the short way round:

$$
r_{nn'} = \Delta \min(|n - n'|, N - |n - n'|)
$$ (gp-fft-eq-distance)
:::

:::{aside}
**A2 breaks** at the two ends of our pass, which is what [Step 5](#gp-fft-step-5) is about. It also breaks with one missing reading.
:::

:::{prf:assumption} The same noise on every reading
:label: gp-fft-a3
:enumerator: A3

$$
y_n = f_n + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

with independent errors of one size $\sigma_\varepsilon$.
:::

:::{aside}
**A3 breaks** in rough seas and in heavy rain, where the radar is noisier. It also breaks if the errors of neighbours are related, but that is harmless here: see [the tip in Step 3](#gp-fft-tip-noise).
:::

The even steps are not quite true. The satellite moves over a slightly flattened, turning Earth, so its steps are between 6.16 and 6.24 km long. We take 6.21 km for all of them.

We fit the settings at the end. Until then, all numbers below use first guesses: $\sigma = 10$ cm, $\ell = 100$ km and $\sigma_\varepsilon = 2$ cm.

(gp-fft-step-1)=
### Step 1: On a ring, one row is enough

Uses [A1](#gp-fft-a1) and [A2](#gp-fft-a2).

Take the covariance of place 0 with all places, $\vect{c} \in \mathbb{R}^{N}$ with $c_n = k(r_{n0})$. What about the covariance of place 1 with all places? Everything is one step further along, so it is the same row, shifted by one. The last entry falls off the edge and comes back in at the front. So for the whole matrix:

$$
[\mat{K}]_{nn'} = c_{(n - n') \bmod N}
$$ (gp-fft-eq-circulant)

A matrix like this is called {term}`circulant <Circulant matrix>`. We never have to build it, because its first row says it all: 2,608 numbers and not 6.8 million.

::::{figure}
:label: fig-gp-fft-matrix

:::{anywidget} figures/fft.mjs
:css: figures/start.css

{
  "figure": "matrix",
  "alt": "A covariance matrix of sixteen places as coloured squares. On a ring the corners at the top right and bottom left are as dark as the diagonal. On a line with two ends these corners are empty"
}
:::

Sixteen places, on a ring and on a line. Tap an entry. The two matrices differ only in the two corners, where the ring thinks that the first and the last place are neighbours.
::::

On a line with two ends, the entries still depend only on $n - n'$, but nothing comes back in at the front. Such a matrix is called {term}`Toeplitz <Toeplitz matrix>`. Keep an eye on these two corners. They are the only difference between a problem that is trivial and one that is not.

(gp-fft-step-2)=
### Step 2: Waves come back as themselves

Uses [Eq. %s](#gp-fft-eq-circulant).

Multiplying with a circulant matrix is a moving average with weights $\vect{c}$ that goes around the ring. What does it do to a wave? Let's take the wave that fits $j$ times into the ring, with the entries $\phi_n = e^{2 \pi i j n / N}$, and use $m = n - n'$ for the lag:

$$
[\mat{K} \gvect{\phi}]_n = \sum_{n'=0}^{N-1} c_{(n - n') \bmod N} e^{2 \pi i j n' / N} = \left( \sum_{m=0}^{N-1} c_m e^{-2 \pi i j m / N} \right) e^{2 \pi i j n / N}
$$

The bracket doesn't depend on $n$. So the wave comes out as the same wave, times one number. It is an eigenvector of $\mat{K}$, and it would be one for **any** kernel, because we never said what $\vect{c}$ is. The number in the bracket is its variance, and all of them together are the discrete Fourier transform of $\vect{c}$:

$$
s_j = \sum_{m=0}^{N-1} c_m e^{-2 \pi i j m / N}
$$ (gp-fft-eq-symbol)

With the unitary Fourier matrix $\mat{F} \in \mathbb{C}^{N \times N}$, $[\mat{F}]_{jn} = \frac{1}{\sqrt{N}} e^{-2 \pi i j n / N}$, we will have:

$$
\mat{K} = \mat{F}^\mathsf{H} \op{diag}(\vect{s}) \mat{F}
$$ (gp-fft-eq-diagonal)

where $\mathsf{H}$ is the transpose with complex conjugates, and $\mat{F}^\mathsf{H} \mat{F} = \mat{I}$. This is the eigendecomposition that we had to compute in [3.3](#gp-grid-step-3), but now we know the eigenvectors in advance, and the FFT applies them in $N \log N$ steps.

::::{figure}
:label: fig-gp-fft-waves

:::{anywidget} figures/fft.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "A wave over 64 places in orange, and what the covariance makes of it in green. On the ring the green line is the same wave, only smaller. On a line with two ends it is bent near both ends"
}
:::

Send a wave through the covariance. On the ring it always comes back as itself. Then cut the ring open, and see how it is bent at the two ends.
::::

Each wave is a wavelength on the ground. Wave $j$ is $N \Delta / j$ long, so on our pass the longest one is 16,191 km and the shortest one is 12.4 km, two steps. A wave and its mirror image $N - j$ have the same variance, so there are 1,305 different ones.

:::{admonition} How is $s_j$ related to the spectral density?
:class: tip dropdown

They are close relatives. The {term}`spectral density <Spectral density>` $S(\omega)$ belongs to the kernel alone, and $s_j$ belongs to the kernel on our grid. If $\Delta$ is short and the ring is long, then $s_j \approx S(\omega_j) / \Delta$ at the frequency $\omega_j = 2 \pi j / (N \Delta)$. The shortest waves also collect what is below the resolution of the grid, which is aliasing. By taking the FFT of $\vect{c}$ we get this right without thinking about it.

One warning: the short way round is not always a valid covariance. If the reach is not small compared with the ring, some $s_j$ can come out negative. Our ring is 160 times longer than the reach, and the smallest $s_j$ is 0.01 cm².
:::

:::{dropdown} Code: the ring, from one row

```python
import gaussx_linalg as gl
import kernellib as kl

# first guesses: size and noise in cm, reach in km
theta = {"size": 10.0, "reach": 100.0, "noise": 2.0}


# user
# c_n = k(r_n), with r_n the short way round from place 0 to place n
# → (places,)
def first_column(theta, places=N):
    n = jnp.arange(places)
    short_way = jnp.minimum(n, places - n) * DELTA
    # today (kernellib)
    kernel = kl.Matern(variance=1.0, lengthscale=theta["reach"], nu=1.5)
    column = kernel(short_way[:, None], jnp.zeros((1, 1)))[:, 0]
    return theta["size"] ** 2 * column


# user
# s = DFT(c): the variance of each wave
# → (places,)
def wave_variances(theta, places=N):
    return jnp.fft.fft(first_column(theta, places)).real


s = wave_variances(theta)
# today (gaussx-linalg)
# K = Fᴴ diag(s) F: stores N numbers, not N²
K = gl.circulant_from_symbol(s)
```
:::

(gp-fft-step-3)=
### Step 3: The best guess is a filter

Uses [A3](#gp-fft-a3) and [Eq. %s](#gp-fft-eq-diagonal).

The noise adds $\sigma_\varepsilon^2 \mat{I}$ to the covariance. In the coordinates of the waves this is still the identity, so it adds the same number to each wave:

$$
\mat{K} + \sigma_\varepsilon^2 \mat{I} = \mat{F}^\mathsf{H} \op{diag}(\vect{s} + \sigma_\varepsilon^2) \mat{F}
$$ (gp-fft-eq-noisy)

Now the best guess $\gvect{\mu} = \mat{K} (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}$ is a product of matrices that all have the same waves. In between, $\mat{F} \mat{F}^\mathsf{H} = \mat{I}$ cancels. With $\hat{\vect{y}} = \mat{F} \vect{y}$ for how much of each wave is in the readings, and $\hat{\gvect{\mu}} = \mat{F} \gvect{\mu}$ in the best guess:

:::{important} One division per wave
$$
\hat{\mu}_j = \frac{s_j}{s_j + \sigma_\varepsilon^2} \hat{y}_j
$$ (gp-fft-eq-filter)

Transform, multiply, transform back.
:::

The fraction is between 0 and 1, and it is the slider of our equaliser. Where the sea is a lot louder than the noise it is close to 1, and where the noise is louder it is close to 0. Halfway, at $s_j = \sigma_\varepsilon^2$, the wave is cut in half. This is known as the {term}`Wiener filter <Wiener filter>`.

::::{figure}
:label: fig-gp-fft-filter

:::{anywidget} figures/fft.mjs
:css: figures/start.css

{
  "figure": "filter",
  "alt": "Left: the variance of each wave against its wavelength, falling towards short waves, and a flat noise level that it crosses at 67 km. Right: the weights that the best guess gives to the readings around it, a narrow peak about 60 km wide on each side with slightly negative edges"
}
:::

The same filter, seen twice: as a share of each wave, and as the weights of a moving average. Raise the noise, and the average gets wider.
::::

With our first guesses, a wave of 67 km is cut in half. The archive's filter does this at about 70 km. They are close, but they come from different places. Someone chose the archive's filter once, for every ocean and every season. Ours follows from three numbers that we can estimate from the readings, and if the sea gets rougher or the radar gets better, it moves by itself.

Look at the right side of the figure too. The covariance reaches over hundreds of kilometres, but the best guess listens only to the readings within about 60 km. Once we know the near ones, the far ones have little to add. This will save us at the two ends.

**The error bar** is even simpler. Each wave keeps the variance $s_j \sigma_\varepsilon^2 / (s_j + \sigma_\varepsilon^2)$. All places on the ring are alike, so they must all have the same error bar, and it is the mean over the waves:

$$
\mathbb{V}[f_n \mid \vect{y}] = \frac{1}{N} \sum_{j=0}^{N-1} \frac{s_j \sigma_\varepsilon^2}{s_j + \sigma_\varepsilon^2}
$$ (gp-fft-eq-variance)

One number for 2,608 places. With the first guesses it is $0.91^2$ cm², so the filter takes the error from 2 cm down to 0.91 cm. The heights $\vect{y}$ don't appear in it, so we know this before the satellite has flown.

(gp-fft-tip-noise)=
:::{admonition} Tip: noise that is related between neighbours
:class: tip dropdown

If the errors of neighbouring readings are related, but in the same way everywhere, then the noise is a stationary process too. It has a variance $n_j$ for each wave, and we write $s_j + n_j$ where we had $s_j + \sigma_\varepsilon^2$. Nothing else changes, and nothing costs more. In [5.3](#gp-spectral-grids) the noise is red, and this is how it is done there. What does **not** work is a noise that is larger in some places than in others, since then the places are no longer alike.
:::

:::{dropdown} Code: the best guess and its error bar

```python
import lineax as lx

noise_var = theta["noise"] ** 2
# today (gaussx-linalg)
# K + σ_ε² I = Fᴴ diag(s + σ_ε²) F: the noise lifts every wave by the same amount
noisy = gl.circulant_from_symbol(s + noise_var, tags=lx.positive_semidefinite_tag)
# μ = K (K + σ_ε² I)⁻¹ y: there and back with the FFT
# (N,) → (N,)
mu = K.mv(gl.solve(noisy, y))
# the same thing in one line of NumPy: keep the share s / (s + σ_ε²) of each wave
share = s / (s + noise_var)
by_hand = jnp.fft.ifft(share * jnp.fft.fft(y)).real
print(jnp.allclose(mu, by_hand))
# v = mean of s σ_ε² / (s + σ_ε²): one error bar for the whole ring
error_bar = jnp.sqrt(jnp.mean(share * noise_var))
```
:::

(gp-fft-step-4)=
### Step 4: The score needs only the periodogram

Uses [Eq. %s](#gp-fft-eq-noisy).

For the settings $\gvect{\theta} = (\sigma, \ell, \sigma_\varepsilon)$ we climb the {term}`marginal likelihood <Marginal likelihood>`. The Fourier matrix is a rotation, so it changes neither lengths nor volumes, and the logarithm of the determinant is a sum over the waves:

$$
\log p(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \sum_{j=0}^{N-1} \left( \frac{|\hat{y}_j|^2}{s_j + \sigma_\varepsilon^2} + \log 2 \pi (s_j + \sigma_\varepsilon^2) \right)
$$ (gp-fft-eq-score)

The readings enter only through $|\hat{y}_j|^2$, the power of each wave. This is the {term}`periodogram <Periodogram>`, the plot that every oceanographer makes first. So we compute it once and put the readings away. Then each score is one FFT of $\vect{c}$ and one sum.

One detail matters when we fit. Wave 0 is the mean of the record, and we have taken it off, so its power is 0. The model expects a lot of power there, and it would shrink the sea to explain why it finds none. So for the fits we start the sum at $j = 1$. On one pass this hardly matters, but over a whole summer of passes it moves the size and the reach by three error bars.

There is a nice way to read this. Fitting a Gaussian process on a ring means drawing a smooth curve $s_j + \sigma_\varepsilon^2$ through the periodogram, where the second term stops the curve from being too high everywhere. The flat part on the right is the noise, and it sets $\sigma_\varepsilon$. The bend sets the reach. If you have ever fitted a slope and a noise floor to an altimeter spectrum by eye, then you have done this already.

::::{figure}
:label: fig-gp-fft-score

:::{anywidget} figures/fft.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "The periodogram of the pass as dots, averaged over nearby waves. It falls from 10,000 cm² at the longest waves to about 5 cm² below 30 km, where it is flat. The curve of the model goes through the dots when the reach is 82 km and the noise 2.3 cm"
}
:::

Move the reach and the noise until the curve goes through the dots. The size stays at 10 cm for our pass, and at 8.2 cm for the summer.
::::

The gradient is safe here. In [3.3](#gp-grid-step-5) we had to keep autodiff away from the eigenvectors, because they moved with the settings. On a ring they are always the same waves, so there is nothing to differentiate.

On a record that is **not** a ring, the same sum is still used a lot, and there it goes by the name of {term}`Whittle likelihood <Whittle likelihood>` [@whittle1954]. It is then an approximation, and the next step says how good it is.

:::{dropdown} Code: the score and its slopes

```python
import gaussx_infer as gi

# |ŷ_j|² with the unitary FFT: all that the score wants to know about the readings
# (N,) → (N,)
power = jnp.abs(jnp.fft.fft(y, norm="ortho")) ** 2


# user
# log p(y; θ) = −½ Σ_j [ |ŷ_j|² / (s_j + σ_ε²) + log 2π(s_j + σ_ε²) ]
# → ()
def score(theta, power):
    noisy = wave_variances(theta) + theta["noise"] ** 2
    return -0.5 * jnp.sum(power / noisy + jnp.log(2 * jnp.pi * noisy))


value, slopes = jax.value_and_grad(score)(theta, power)
# today (gaussx-infer): the same value
library = gi.log_marginal_likelihood(jnp.zeros(N), noisy, y)
print(jnp.allclose(value, library))
```

With the first guesses this is the same number as the dense formula of [chapter 3](#gp-ch3), to ten digits.
:::

(gp-fft-step-5)=
### Step 5: A record with two ends

Breaks [A2](#gp-fft-a2).

Our pass is not a ring. By using the FFT we claimed that the sea off Kamchatka and the sea at the edge of Antarctica are 6 km apart. What does this do to the answer?

The true covariance is the Toeplitz matrix $\mat{T} \in \mathbb{R}^{N \times N}$ with $[\mat{T}]_{nn'} = k(\Delta |n - n'|)$. From [Step 1](#gp-fft-step-1) we know that it differs from the ring only in two corners. So the damage should stay near the ends, and we can say how near. The best guess is a weighted sum of readings, and the model alone gives us the weights:

::::{figure}
:label: fig-gp-fft-ends

:::{anywidget} figures/fft.mjs
:css: figures/start.css

{
  "figure": "ends",
  "alt": "Weights of the readings in the best guess of the first place, with the seam in the middle. On the ring, the last readings of the pass, left of the seam, count nearly as much as the first ones. On the line there is nothing left of the seam, and the first readings count for more"
}
:::

Whom does the best guess listen to? The dashed line is the seam, where the ring joins place 2,608 to place 1. Start at the first place and walk inwards. After about ten steps the two answers can't be told apart.
::::

| Steps from the end | Distance | Weight that the ring gives to the far end | Expected difference in the best guess |
|--:|--:|--:|--:|
| 0 | 0 km | 40 % | 5.6 cm |
| 2 | 12 km | 9 % | 1.3 cm |
| 5 | 31 km | −3 % | 0.4 cm |
| 10 | 62 km | −0.2 % | 0.03 cm |
| 20 | 124 km | 0 % | 0.001 cm |

This table needs no readings. It is an exact calculation from the model with our first guesses, and the last column is the root mean square that this model expects. So at the very end the ring takes 40 % of its answer from the other side of the Pacific, and it does so with full confidence: it says 0.91 cm for its error bar, where the true one is 1.37 cm. But 60 km further in, nothing is left of this. Of our 2,608 readings, about 20 are affected.

What can we do about it? There are three ways.

1. **Cut the ends off.** Use the ring, and throw away the first and the last 60 km or so. For a long record this is all that you need.
2. **Let the ring help.** We can't invert $\mat{T} + \sigma_\varepsilon^2 \mat{I}$ with an FFT, but we can multiply with it: put the $N$ places on a ring of $2N$, with zeros in the new half, and no place meets the other end any more. {term}`Conjugate gradients <Conjugate gradients>` need only such products. They converge quickly if we hand them a matrix that is almost the right one and easy to invert, and we have one: our ring [@chan1996].
3. **Walk along the track.** For a Matérn kernel, a [Kalman filter](#gp-state-space) gives the exact answer in one sweep. It doesn't care about ends or gaps.

:::{prf:algorithm} The exact answer for two ends
:label: gp-fft-alg-ends

**Input:** readings $\vect{y}$ on a line of $N$ even places, the first column of $\mat{T}$, and the ring's solve from [Step 3](#gp-fft-step-3).

1. Start from the ring's answer, $\gvect{\alpha} = (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}$.
2. Check what is left over, $\vect{r} = \vect{y} - (\mat{T} + \sigma_\varepsilon^2 \mat{I}) \gvect{\alpha}$, with FFTs of length $2N$.
3. Let the ring solve for $\vect{r}$, and step in that direction (by the rule of conjugate gradients). Repeat until nothing is left over.
4. $\gvect{\mu} = \mat{T} \gvect{\alpha}$.

**Output:** the best guess with both ends open, as exact as we like.
:::

On our pass this takes **5** rounds with the help of the ring, to ten digits. Without it, conjugate gradients need more than 300.

The score is a bit less lucky. The products give us the first term of [Eq. %s](#gp-fft-eq-score), but not the determinant. The good news is that the error of the ring's determinant stays about the same while the record gets longer, since there are never more than two ends. With our first guesses it is 1.5 nats, for a score of several thousand. We also climbed the exact score, dense and with both ends open, and the best settings moved by less than a tenth of their error bars: from 10.04 to 10.01 cm, from 82.0 to 81.7 km, and the noise not at all. So for a record of this length we can fit on the ring.

:::{admonition} Don't pull the ends together by hand
:class: warning

It is common to take off a straight line or to fade both ends to zero before an FFT, so that they fit. This is fine for looking at a spectrum. But for a Gaussian process it changes the readings, and the error bars don't know about it. If you need the ends, use the second or the third way.
:::

:::{dropdown} Code: both ends open

```python
n = jnp.arange(N)[:, None] * DELTA
kernel = kl.Matern(variance=theta["size"] ** 2, lengthscale=theta["reach"], nu=1.5)
# today (gaussx-linalg)
# T: a line with two ends. The same first column, but nothing wraps round
line = gl.Toeplitz(kernel(n, n[:1])[:, 0])
column = line.column.at[0].add(noise_var)
line_noisy = gl.Toeplitz(column, tags=lx.positive_semidefinite_tag)
# today (gaussx-linalg)
# conjugate gradients, with the ring's solve as the preconditioner
ring_solve = gl.OperatorPreconditioner(lambda v: gl.solve(noisy, v))
solver = gl.CGSolver(preconditioner=ring_solve, rtol=1e-10, atol=1e-10)
# μ = T (T + σ_ε² I)⁻¹ y, with both ends left open
# (N,) → (N,)
mu_line = line.mv(solver.solve(line_noisy, y))
```

This agrees with the dense solve to twelve digits.
:::

(gp-fft-result)=
## What we get

::::{figure}
:label: fig-gp-fft-result

:::{anywidget} figures/fft.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "Readings over 800 km of the pass as dots, and a smooth curve through them with a narrow band. The curve of the archive's filter lies almost on top of it"
}
:::

The pass with the best guess and two error bars, 800 km at a time. Switch on the archive's filter, and it is hard to tell the two lines apart.
::::

We fitted the settings twice. Once on our pass alone, and once on all 697 stretches of that summer in which Sentinel-6 didn't miss a reading for at least 1,000 seconds. Each stretch is a ring of its own, and the scores add up. That is 921,609 readings, and one score of all of them takes a fraction of a second.

| Setting | Symbol | First guess | Our pass | Whole summer | Unit |
|:--|:--|--:|--:|--:|:--|
| Size of the anomaly | $\sigma$ | 10 | 10.0 ± 0.6 | 8.25 ± 0.03 | cm |
| Reach | $\ell$ | 100 | 82 ± 5 | 90.8 ± 0.3 | km |
| Noise | $\sigma_\varepsilon$ | 2 | 2.34 ± 0.04 | 2.409 ± 0.002 | cm |
| Wavelength that is cut in half | | 67 | 62 | 76 | km |

The error bars come from the curvature of the score at its top, and they believe the model. The archive's filter cuts at about 70 km, right between our two answers. We also tried other kernels. The Matérn-3/2 is the best one on both: on our pass it beats the Matérn-1/2 by 11 nats, the Matérn-5/2 by 17 and the squared exponential by 62, and over the summer by thousands.

(gp-fft-crossings)=
### Does it hold? Ask another satellite

Can we trust the filter? The sea doesn't change much within a few hours. In that summer, five other satellites (Sentinel-3A and 3B, HY-2B, CryoSat-2 and Jason-3) crossed our 697 stretches 27,160 times within a day of Sentinel-6, and 3,195 times within three hours. At each crossing we have a second reading of the same height, with a noise of its own. A good filter should bring us closer to it.

| Our height at the crossing | Difference, within 3 hours | Within a day | Expected by the model |
|:--|--:|--:|--:|
| The raw reading | 3.72 cm | 4.00 cm | 3.41 cm |
| The archive's filter | 2.95 cm | 3.24 cm | — |
| Our filter, first guesses | 2.93 cm | 3.21 cm | 2.20 cm |
| Our filter, settings from our pass | 2.94 cm | 3.23 cm | 2.59 cm |
| Our filter, settings from the whole summer | **2.92 cm** | **3.19 cm** | 2.62 cm |

The differences are root mean squares. The last column assumes that the sea stands still and that the other satellites are as noisy as ours, so it is the least that we can hope for. Most of what is left is the noise of the other satellite, and no filter of ours can remove that.

There are three things to see here. First, the filter that we got from three fitted numbers is as good as the archive's. With the settings of the summer it is even a little better, by 1 %. This is more than chance (more than three times its error bar), but it is nothing that you would notice on a map. So the reason to do it this way is not a better line. It is that nobody had to choose the cutoff, and that we get an error bar.

Second, the best guess is not picky about the settings. Our first guesses do as well as the settings from the one pass. What they get wrong is the error bar: with a noise of 2 cm they expect 2.20 cm, which is too good to be true.

Third, with fitted settings the error bars are about right for a typical crossing. The root mean square is above the expected value because of a few rough places. If we go by the median of the misses instead, as if they were Gaussian, we get 3.41 cm for the raw reading and 2.59 cm for our filter, next to the expected 3.41 and 2.62 cm. The tails are heavier than the model thinks, which is [A1](#gp-fft-a1) failing: some parts of the ocean are a lot more alive than others.

### And the ends?

We cut each of the 697 stretches in the middle, close each half into a ring of its own, and compare the answers next to the cut with the ones from the whole stretch, where there is no cut:

| Distance from the cut | Ring | Both ends open |
|:--|--:|--:|
| 0 to 30 km | 2.50 cm | 0.60 cm |
| 30 to 60 km | 0.25 cm | 0.07 cm |
| 60 to 120 km | 0.03 cm | 0.01 cm |

The right column is not zero, because half of the neighbours are gone and nobody can know what they said. What the ring adds to this is its own fault. In the first 30 km it is as large as the noise of a single reading, and after 60 km it is below a millimetre, as [the table of Step 5](#gp-fft-step-5) said. The conjugate gradients needed 5 rounds on every one of the 1,394 halves.

### What the model gets wrong

Go back to [the periodogram](#fig-gp-fft-score) and switch to the whole summer. With so many waves the dots don't scatter any more, and we see that they don't follow the curve. Between 30 and 60 km there is up to 26 % more power than the model has, and below 15 km there is about a fifth less. So the noise is not equally loud at all wavelengths, and [A3](#gp-fft-a3) is not quite true.

This is a known property of this kind of radar. A small patch that reflects the radar much more strongly than the water around it, somewhere in the large footprint, spoils several readings in a row, and the spectrum gets a hump [@dibarboure2014]. For us this means that a part of the hump is taken for sea, and the error bars don't know it. The repair costs nothing on a ring: give the noise its own variance per wave, as in [the tip of Step 3](#gp-fft-tip-noise). We leave it out here, since from one satellite alone it is hard to say which part of the hump is noise and which is sea.

The long waves don't follow the curve either. The model has about 28 % too much power around 1,000 km and too little in waves that are longer than 3,000 km. The latter are whole ocean basins that are a few centimetres higher than usual. It makes no difference to the filter, since it keeps such long waves anyway, but a [second term with a long reach](#gp-sums) would be the honest way to write it.

(gp-fft-cost)=
## What it costs

| | Dense covariance | FFT |
|:--|--:|--:|
| Work for one score | grows with $N^3$ | grows with $N \log N$ |
| Numbers that we store, our 2,608 readings | 6,801,664 | 2,608 |
| Memory, our 2,608 readings | 54 MB | 21 kB |
| Memory, one day of this satellite, 48,477 readings | 19 GB | 0.4 MB |
| Time for one score, our 2,608 readings | 0.29 s | 0.0002 s |
| Time for the exact best guess with two ends | 0.35 s | 0.003 s |

The times are from NumPy and SciPy on one core. The memory is counted for the covariance only, with 8 bytes per number. The full day is only there to show the size. It crosses the continents, so in practice it is not one even record.

(gp-fft-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-fft-a1), stationary | the sea is calm in one part and full of eddies in another | shorter pieces, each with its own settings, and drop their ends |
| [A2](#gp-fft-a2), a ring | the record has two ends | [Step 5](#gp-fft-step-5) |
| [A2](#gp-fft-a2), complete | a few readings are missing | [the patch of 3.3](#gp-grid-step-6), which works with any fast solve: one solve per hole |
| [A2](#gp-fft-a2), complete | many are missing | a [Kalman filter](#gp-state-space), or an iterative solver with a mask ([8.4](#gp-holes)) |
| [A2](#gp-fft-a2), even | the places are scattered | [a sum of waves with fitted weights](#gp-spectral) |
| [A3](#gp-fft-a3), one noise | neighbours share their errors | [one noise per wave](#gp-fft-tip-noise), at no extra cost |
| [A3](#gp-fft-a3), one noise | the noise is larger in rough seas | an iterative solver, or a Kalman filter |

The third row is the one that you will meet first. Sentinel-6 flew over this track nine times in that summer, and ours is the only visit without a hole. The other eight miss between 9 and 73 readings. This is the price of the FFT: it is the fastest of all the methods in Part I, and the first one to break.

(gp-fft-which)=
## Which one to use

| Your data | Use |
|:--|:--|
| Even, complete, and really a ring: longitudes, hours of the day, days of the year | this page, and it is exact |
| Even and complete, and much longer than the reach | this page, and [mind the ends](#gp-fft-step-5) |
| A complete grid in two dimensions, or a sum of several signals | the same idea with a 2-D FFT, in [5.3](#gp-spectral-grids) |
| A spectrum with peaks that you want to find and continue into the future | [5.2, spectral mixtures](../notebooks/05_spectral/00_spectral_mixture.ipynb) |
| Smooth and scattered | [the walkthrough of the spectral form](#gp-spectral), with its map of the tropical Pacific |
| One long record with gaps | a [Kalman filter](#gp-state-space) or [a chain](#gp-ch4) |

(gp-fft-end)=
## What to take away

On a ring every place is like any other, so waves don't mix, and a Gaussian process is an equaliser with one slider per wave. Its position is $s_j / (s_j + \sigma_\varepsilon^2)$, and nobody has to choose a cutoff. On one summer of altimetry it does as well as the filter of the archive, and it comes with an error bar.

A record with two ends is not a ring. But the best guess listens only to its surroundings, so the mistake stays near the ends. And the ring is still so close to the truth that it helps an iterative solver to the exact answer in a few rounds.

::::{dropdown} Words and symbols on this page

:::{glossary}
Toeplitz matrix
: A matrix whose entries depend only on the distance from the diagonal. The covariance of an even record with a stationary kernel is one.

Wiener filter
: The filter that keeps the share $s / (s + n)$ of each wave, for a signal of variance $s$ and a noise of variance $n$.

Periodogram
: The power of each wave in a record, $|\hat{y}_j|^2$. It is a very noisy estimate of the spectrum.

Whittle likelihood
: The score of the ring, used for a record that is not a ring.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $n$, $N$, $\Delta$ | place, number of places, and the distance between two of them | — | —, —, km |
| $f_n$, $\vect{y}$ | height without the noise, and the readings, both minus the mean | $\mathbb{R}$, $\mathbb{R}^{N}$ | cm |
| $r$ | distance of two places, the short way round | $\mathbb{R}$ | km |
| $\sigma$, $\ell$, $\sigma_\varepsilon$, $\gvect{\theta}$ | size, reach, noise, and all three together | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{3}$ | cm, km, cm |
| $\vect{c}$ | covariance of the first place with all places | $\mathbb{R}^{N}$ | cm² |
| $\mat{K}$, $\mat{T}$ | covariance of all places, on the ring and on the line | $\mathbb{R}^{N \times N}$ | cm² |
| $\mat{F}$ | unitary Fourier transform | $\mathbb{C}^{N \times N}$ | — |
| $j$, $s_j$ | wave, and its variance under the model | —, $\mathbb{R}$ | —, cm² |
| $\hat{\vect{y}}$, $\hat{\gvect{\mu}}$ | waves of the readings and of the best guess | $\mathbb{C}^{N}$ | cm |
| $\gvect{\mu}$ | best guess | $\mathbb{R}^{N}$ | cm |
| $\gvect{\alpha}$, $\vect{r}$ | weights $(\mat{T} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}$, and what is left over on the way there | $\mathbb{R}^{N}$ | 1/cm, cm |
::::

Gray's review [@gray2006] has the proofs about circulant and Toeplitz matrices, including why they come so close for long records.

The data, the fits and the figures are in [geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-periodic-grid), tracked with DVC. The heights are the along-track sea level of Copernicus Marine [@cmems_l3_sla], June to August 2022, without the archive's smoothing. The fits come from a short NumPy version of the code on this page.
