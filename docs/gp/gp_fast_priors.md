---
title: "13.2 · Priors in the three fast forms"
subtitle: "Gaussian processes · the hyperparameters"
short_title: "13.2 Priors in the fast forms"
description: "How long does the soil remember the rain? One summer of daily moisture from a field in Oklahoma, a Gaussian process with priors on its settings, and NUTS. The same model is written with a sparse precision, with two FFTs and with a filter. All three find the same memory of about ten days. A gradient becomes nearly 600 times cheaper, but the number of steps doesn't change."
label: "gp-fast-priors"
date: "2026-12-27"
keywords: ["Gaussian processes", "hyperparameters", "priors", "GMRF", "precision matrix", "FFT", "circulant embedding", "Kalman filter", "NUTS", "NumPyro", "soil moisture", "red noise", "USCRN", "pyrox", "gaussx"]
abbreviations:
  GP: Gaussian process
  NUTS: No-U-Turn sampler
  FFT: fast Fourier transform
  AR(1): autoregressive process of order one
---

+++ {"part": "abstract"}

Sampling the settings of a Gaussian process needs thousands of gradients, and with the covariance matrix each of them costs $N^3$. But for a record in time we know three forms that cost about $N$: the sparse precision, the Fourier modes and the filter. This page puts priors on the settings in each of them. The precision becomes a sample site, the FFT makes the record from white noise, and the filter gives one number that we add. We use one summer of soil moisture in Oklahoma and ask how long the soil remembers the rain. The three forms agree: about ten days at 10 cm depth. And they show a rule that saves a lot of time: the form decides what a step costs, and what the sampler holds decides how many steps it needs.

+++

(gp-fast-priors-problem)=
## The problem

On [the last page](#gp-three-ways) we gave the settings $\gvect{\theta}$ of a Gaussian process (GP) a prior, and drew them with NUTS, a sampler that walks along the slope of the posterior. There were three ways to write the same model. We could integrate the function $\vect{f}$ out, sample it as it is, or make it from white noise. With 46 readings all of this took seconds.

But every gradient needed a Cholesky factor of a dense matrix, which costs $N^3/3$. For a season of daily values that's 3 milliseconds, for two years 90, and NUTS wants tens of thousands of them. In Part I we learned to avoid this matrix, with [a sparse precision](#gp-chain), with [the FFT](#gp-fft) and with [a filter](#gp-state-space). There we always took fixed settings, or the best ones. **Can we put priors on the settings there too? And which of the three ways does each form allow?**

### Running example: How long does the soil remember the rain?

After a rain the soil is wet, and then it dries, over days to weeks. This memory matters for the weather. Wet soil cools the air above it and feeds the next rain, so a forecast model that starts with the right soil has some skill weeks ahead. Delworth and Manabe gave a simple description of it: the rain is noise that nobody can predict, and the soil is a bucket with a leak that turns it into a slow signal [@delworth1988]. The bucket has one number, the time after which a wet day is mostly forgotten.

Near Stillwater in Oklahoma, a station of the U.S. Climate Reference Network measures the water at five depths, with three probes at each [@bell2013]. We take the growing season of 2013, from April to September.

::::{figure}
:label: fig-gp-fast-priors-data

:::{anywidget} figures/fast_priors.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Daily soil moisture from April to September 2013, with the rain hanging from the top. At 10 cm it jumps from 20 to 45 percent after each large rain and then dries over one or two weeks. In August and September it dries for five weeks down to 16 percent. At 50 and 100 cm there are far fewer jumps"
}
:::

The real data. Go deeper and watch how the small rains disappear.
::::

| | |
|:--|--:|
| Days $N$, April to September 2013 | 183 |
| of these with a reading at 10 cm | 182 |
| Range at 10 cm, % of the volume | 16 to 46 |
| Later seasons, only to judge | 2014 to 2019 |

:::{dropdown} Code: one season of soil moisture

No login is needed. It is a text file of 80 kB.

```python
import urllib.request

import numpy as np

URL = "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01/2013/CRND0103-2013-OK_Stillwater_2_W.txt"
with urllib.request.urlopen(URL) as page:
    rows = [line.split() for line in page.read().decode().splitlines()]

# column 19 is 10 cm deep, in m³ of water for each m³ of soil, and −99 is "missing"
year = np.array([float(row[19]) for row in rows])  # (365,)
season = np.where(year < -90, np.nan, 100 * year)[90:273]  # (183,), %, April to September
seen = ~np.isnan(season)
y = np.where(seen, season, 0.0)
```
:::

(gp-fast-priors-idea)=
## The idea

**ELI5: the hike and the shoes.** You want to cross a mountain. How long does it take? That's the number of steps times the time for each step. Better shoes make each step faster. A better path needs fewer steps. The shoes can't make the path shorter, and the path doesn't care about your shoes. So you should think about both, one after the other.

Here the path is *what the sampler holds in its hands*, which was the subject of the last page. The shoes are *the form in which we compute*. **The way decides how many steps, and the form decides what a step costs.**

Not every pair is equally natural. Each form has one thing that it does for nearly nothing:

| | $\vect{f}$ integrated out | $\vect{f}$ as a parameter | $\vect{f}$ from white noise |
|:--|:--|:--|:--|
| Covariance, $N^3$ ([13.1](#gp-three-ways)) | Cholesky of $\mat{K} + \sigma_\varepsilon^2 \mat{I}$ | Cholesky of $\mat{K}$ | Cholesky of $\mat{K}$ |
| **Precision**, $N$ | two determinants and a solve | **read off three diagonals** | a solve with the factor |
| **Fourier**, $N \log N$ | only on a full circle | one FFT, on a circle | **two FFTs** |
| **State space**, $N$ | **one run of the filter** | the chain rule, one day at a time | one run forward |

On this page we take the three bold ones.

:::{prf:algorithm} Priors on the settings of a long record
:label: gp-fast-priors-alg

**Input:** readings on a regular grid in time, a Matérn kernel, priors.

1. Choose the way as on the last page. Is the noise Gaussian? Then integrate $\vect{f}$ out. Otherwise sample $\vect{f}$ (precise readings) or white noise (weak readings).
2. Choose the form that does this way cheaply:
   - integrated out: the likelihood of the filter, as a factor ([Step 3](#gp-fast-priors-step-3));
   - $\vect{f}$ itself: a sparse precision, as a sample site ([Step 1](#gp-fast-priors-step-1));
   - white noise: the FFT on a circle that is twice as long ([Step 2](#gp-fast-priors-step-2)).
3. Time one gradient. Multiply it with the number of steps before you start ([Step 4](#gp-fast-priors-step-4)).
4. Run NUTS with four chains, and look at $\hat{R}$ for *every* setting ([Step 5](#gp-fast-priors-step-5)).

**Output:** draws of the settings, the same ones as from the dense model.
:::

(gp-fast-priors-model)=
## The model

:::{prf:assumption} A bucket with a leak
:label: gp-fast-priors-a1
:enumerator: A1

The water in the soil forgets at a constant rate, and the rain kicks it with noise. This is a GP with an exponential kernel (Matérn-1/2):

$$
f(t) \sim \mathcal{GP}(m, k), \qquad k(t, t') = \sigma^2 \exp\left(-\frac{|t - t'|}{\ell}\right)
$$ (gp-fast-priors-eq-model)

with a mean $m$ and a size $\sigma$ in % of the volume, and a memory $\ell$ in days.
:::

:::{aside}
**A1 breaks** because rain only goes up. At 10 cm the largest rise in a day is 17 %, and the largest fall is 7 %. A GP thinks that both are equally likely.
:::

:::{prf:assumption} We know the probes
:label: gp-fast-priors-a2
:enumerator: A2

$$
y_n = f_n + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2), \qquad \sigma_\varepsilon = 0.3\,\%
$$ (gp-fast-priors-eq-noise)

for the mean of a day and of three probes. In [Step 5](#gp-fast-priors-step-5) we let $\sigma_\varepsilon$ free, and there is a trap in it.
:::

:::{aside}
**A2 breaks** when one of the three probes fails. Then the mean of the others jumps, and it looks like rain.
:::

:::{prf:assumption} Priors
:label: gp-fast-priors-a3
:enumerator: A3

$$
m \sim \mathcal{N}(30, 10^2), \qquad
\log \sigma \sim \mathcal{N}(\log 7, 0.7^2), \qquad
\log \ell \sim \mathcal{N}(\log 15, 1)
$$ (gp-fast-priors-eq-priors)
:::

:::{aside}
**A3 breaks** in a peat bog, where 80 % of the volume can be water.
:::

In words: soil holds between dry sand and mud, a wet spell adds 2 to 28 %, and the memory is between two days and four months. The last one is wide on purpose, because we want to know it.

What does a memory look like? Take white noise, one number for each day, and let it leak. The next figure keeps the noise and only changes the settings.

::::{figure}
:label: fig-gp-fast-priors-noise

:::{anywidget} figures/fast_priors.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "Below, 183 dots of white noise. Above, the record made from it. With a memory of one day it jumps up and down like the noise itself. With a memory of 100 days it drifts slowly through the whole summer. The noise stays the same all the time"
}
:::

Computed in your browser. This is what the sampler does when it holds white noise: the dots stay, and the settings change the curve.
::::

A bad surprise is in the text below the figure. A season of 183 days with a memory of ten days has only about nine independent pieces in it. That isn't much, whatever the computer does.

(gp-fast-priors-step-1)=
### Step 1: The precision, as a sample site

Uses [A1](#gp-fast-priors-a1).

On a grid of days, the bucket is a chain. Today is a fraction $\rho$ of yesterday plus a kick:

$$
f_n - m = \rho \, (f_{n-1} - m) + \eta_n, \qquad \rho = e^{-1/\ell}, \qquad \eta_n \sim \mathcal{N}\left(0, (1 - \rho^2) \, \sigma^2\right)
$$ (gp-fast-priors-eq-chain)

The covariance of this chain is full, but its inverse has only [three diagonals](#gp-chain-step-1):

$$
\gmat{\Lambda}_{\gvect{\theta}} = \frac{1}{\sigma^2 (1 - \rho^2)}
\begin{pmatrix} 1 & -\rho & & \\ -\rho & 1 + \rho^2 & -\rho & \\ & \ddots & \ddots & \ddots \\ & & -\rho & 1 \end{pmatrix}
$$ (gp-fast-priors-eq-precision)

For the centred way, with $\vect{f}$ as a parameter, the sampler asks for one number, $\log p(\vect{f} \mid \gvect{\theta})$. With the precision we can read it off:

$$
\log p(\vect{f} \mid \gvect{\theta}) = \frac{1}{2} \log |\gmat{\Lambda}_{\gvect{\theta}}| - \frac{1}{2} (\vect{f} - m \vect{1})^\top \gmat{\Lambda}_{\gvect{\theta}} (\vect{f} - m \vect{1}) - \frac{N}{2} \log 2\pi
$$ (gp-fast-priors-eq-site)

Nothing has to be solved. The quadratic term touches each day and its neighbour, and the determinant is a product along the chain. In pyrox, `GMRFDistribution` takes such a precision and makes it a normal NumPyro distribution. So the program reads like the model: `f = numpyro.sample("f", ...)`, then `y` given `f`.

(gp-fast-priors-step-2)=
### Step 2: Two FFTs, and white noise

Uses [Eq. %s](#gp-fast-priors-eq-model).

For the non-centred way we need a square root of $\mat{K}$, something that turns white noise $\vect{u}$ into a record. On a circle this is easy: the covariance is a convolution, and the FFT makes it diagonal ([Step 1 of 5.1](#gp-fft-step-1)). A summer isn't a circle. The end of September would be the neighbour of the first of April, and this is wrong.

So we make the circle longer. Put the $N$ days on a circle of $M = 2N - 2$ days, with the distance measured along the shorter way round, and use only the first half. Between two days in this half the shorter way is always the direct one, so their covariance is exactly the one that we wanted [@dietrich1997]:

$$
c_j = \sigma^2 \exp\left(-\frac{\min(j, M - j)}{\ell}\right), \qquad \gvect{\lambda} = \mat{F} \vect{c}
$$

$$
\vect{u} \sim \mathcal{N}(\vect{0}, \mat{I}_M), \qquad \vect{f} = m \vect{1} + \left[\mat{F}^{-1} \left(\sqrt{\gvect{\lambda}} \odot \mat{F} \vect{u}\right)\right]_{1 \dots N}
$$ (gp-fast-priors-eq-field)

where $\mat{F}$ is the FFT. The price is that we carry 364 numbers of noise for 183 days. **This is not an approximation.** We formed the whole matrix once and compared: the covariance of $\vect{f}$ is that of [Eq. %s](#gp-fast-priors-eq-model) to nine digits, the ends included ✓.

It only works if no $\lambda$ is negative. For the exponential kernel this is always so. A very smooth and wide kernel may need an even longer circle.

(gp-fast-priors-step-3)=
### Step 3: The filter's score, as a factor

Uses [Eq. %s](#gp-fast-priors-eq-chain) and [A2](#gp-fast-priors-a2).

For the marginal way we need $\log p(\vect{y} \mid \gvect{\theta})$, with $\vect{f}$ integrated out. Go through the season day by day, and predict each reading from the ones before. The chain rule gives

$$
\log p(\vect{y} \mid \gvect{\theta}) = \sum_{n=1}^{N} \log \mathcal{N}\left(y_n; \; m + \mu_n, \; P_n + \sigma_\varepsilon^2\right)
$$ (gp-fast-priors-eq-filter)

where $\mu_n$ and $P_n$ are the prediction for day $n$ and its variance. After the reading we correct them, and one day later $\rho$ has pulled them back to the mean:

$$
G_n = \frac{P_n}{P_n + \sigma_\varepsilon^2}, \qquad
\mu_{n+1} = \rho \left(\mu_n + G_n (y_n - m - \mu_n)\right)
$$

$$
P_{n+1} = \rho^2 (1 - G_n) P_n + (1 - \rho^2) \sigma^2
$$ (gp-fast-priors-eq-update)

This is a [Kalman filter](#gp-state-space) with a single number as its state, eight lines of code. On a day without a reading $G_n = 0$, and nothing is added to the sum. The result isn't a sample of anything, it is a *factor*, like the evidence of the last page. For kernels with a longer state, `markov_gp_factor` of pyrox does the same.

:::{dropdown} Code: one model, three forms

```python
import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pyrox_gauss as pg

jax.config.update("jax_enable_x64", True)
NOISE = 0.3  # %, known


# user
# the filter: predict a day, look at the reading, correct, and go on
# (N,), (N,) → ()
def walk(mean, size, memory, noise, y, seen):
    keep = jnp.exp(-1 / memory)

    def day(state, today):
        (m, p), (r, o) = state, today
        spread, miss = p + noise**2, r - m
        gain = o * p / spread
        m, p = keep * (m + gain * miss), keep**2 * (1 - gain) * p + (1 - keep**2) * size**2
        return (m, p), -0.5 * o * (miss**2 / spread + jnp.log(2 * jnp.pi * spread))

    return jax.lax.scan(day, (0.0, size**2), (y - mean, 1.0 * seen))[1].sum()


# user
# f = m + F⁻¹ √λ F u, on a circle that is twice as long
# (2N − 2,) → (N,)
def field(mean, size, memory, u):
    around = len(u)
    steps = jnp.minimum(jnp.arange(around), around - jnp.arange(around))
    power = jnp.fft.rfft(size**2 * jnp.exp(-steps / memory)).real  # λ
    f = jnp.fft.irfft(jnp.sqrt(power) * jnp.fft.rfft(u), around)
    return mean + f[: around // 2 + 1]


def model(form, y, seen, noise=NOISE):
    n = len(y)
    mean = numpyro.sample("mean", dist.Normal(30, 10))
    size = numpyro.sample("size", dist.LogNormal(jnp.log(7), 0.7))
    memory = numpyro.sample("memory", dist.LogNormal(jnp.log(15), 1))
    if noise is None:
        noise = numpyro.sample("noise", dist.LogNormal(jnp.log(0.3), 1))

    if form == "filter":  # a factor
        numpyro.factor("y", walk(mean, size, memory, noise, y, seen))
        return
    if form == "precision":  # a sample site, with three diagonals
        chain = gl.ar1_precision(n, jnp.exp(-1 / memory), size**-2)
        # today (gaussx, pyrox-gauss)
        f = numpyro.sample("f", pg.GMRFDistribution(gi.GaussianMRF(mean * jnp.ones(n), chain)))
    if form == "waves":  # white noise, and two FFTs
        u = numpyro.sample("u", dist.Normal(0, 1).expand([2 * n - 2]).to_event(1))
        f = field(mean, size, memory, u)
    with numpyro.handlers.mask(mask=seen):
        numpyro.sample("y", dist.Normal(f, noise), obs=y)
```
:::

(gp-fast-priors-step-4)=
### Step 4: The same answer, and two prices

Uses all three forms.

::::{figure}
:label: fig-gp-fast-priors-settings

:::{anywidget} figures/fast_priors.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "The posterior of the mean, the size and the memory. The curves of the three forms lie on top of each other: a mean of 27 percent, a size of 8.5 percent and a memory of 10 days. The memory has a long tail up to 50 days"
}
:::

Computed, 1,200 draws from each form.
::::

They agree. A grid of 6,300 settings with the dense covariance, without any sampler, gives a median memory of 9.9 days. The three forms say 10.2, 10.2 and 10.9 ✓. The last one is the least sure, its four chains don't fully agree yet ($\hat{R}$ of 1.06).

First the price of a step. One gradient, measured on one core:

::::{figure}
:label: fig-gp-fast-priors-price

:::{anywidget} figures/fast_priors.mjs
:css: figures/start.css

{
  "figure": "price",
  "alt": "Milliseconds for a gradient over the length of the record, on logarithmic axes. The dense covariance goes from 2.9 at 183 days up to 91 at 732 days. The precision goes from 0.8 to 3.9 at 1,281 days, and the filter and the FFT stay between 0.1 and 0.5"
}
:::

Measured. The longer records are several seasons in a row, only for the clock.
::::

At two years the filter is nearly 600 times cheaper than the dense covariance, and it gives the same score to ten digits. Now the number of steps, from the real runs on 183 days:

| Form, way | One gradient | Steps per draw | Worst independent draws, of 1,200 | Work for one independent draw | Seconds for the run |
|:--|--:|--:|--:|--:|--:|
| Filter, integrated out | 0.13 ms | 13 | 220 | **9 ms** | 12 |
| Precision, $\vect{f}$ as a parameter | 0.85 ms | 28 | **621** | 47 ms | 29 |
| FFT, white noise | **0.09 ms** | 577 | 62 | 1,022 ms | 87 |
| *Dense, integrated out* | *2.87 ms* | *13* | *220* | *210 ms* | *not run* |

The fifth column is gradient times steps, divided by the share of independent draws. The dense row uses the steps of the filter, because it holds the same three numbers and has the same slope.

- **The cheapest gradient lost.** The FFT needs the least time for a step, and then it needs 577 of them. The probes are precise, 0.3 % against changes of 8 %, and white noise is the wrong way for precise readings. We saw this with [the drifters](#gp-three-ways-step-4), and no form can repair it.
- **$\vect{f}$ as a parameter is fine here.** For the ships it was a disaster. With precise readings it gives the most independent draws of all, half of what we asked for.
- **Integrating out is still the best**, but in the fast forms the lead is small. If your noise isn't Gaussian, you don't lose much.

:::{dropdown} Code: run two of them

```python
import jax.random as jr
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS


def run(form, **more):
    mcmc = MCMC(NUTS(model), num_warmup=300, num_samples=300, num_chains=4, chain_method="vectorized", progress_bar=False)
    mcmc.run(jr.key(1), form, jnp.asarray(y), jnp.asarray(seen), extra_fields=("num_steps",), **more)
    settings = {k: v for k, v in mcmc.get_samples(group_by_chain=True).items() if v.ndim == 2}
    said = summary(settings)
    print(form, float(mcmc.get_extra_fields()["num_steps"].mean()), {k: (round(float(v["median"]), 1), round(float(v["n_eff"])), round(float(v["r_hat"]), 2)) for k, v in said.items()})
    return settings


run("filter")
run("precision")
```

This takes about 40 seconds. The filter needs 13 steps, the precision 28, and both give a median memory of 10 days.

`chain_method="vectorized"` puts the four chains side by side into one program. With one chain per core, which is the usual advice, the gradient of the precision became five times slower here. The solvers of the small blocks get into each other's way. So time it.
:::

(gp-fast-priors-step-5)=
### Step 5: The trap, a noise that nobody told them

Uses [A2](#gp-fast-priors-a2) and [Eq. %s](#gp-fast-priors-eq-site).

So far $\sigma_\varepsilon$ was known. Give it a prior too, $\log \sigma_\varepsilon \sim \mathcal{N}(\log 0.3, 1)$, and run the filter and the precision again.

::::{figure}
:label: fig-gp-fast-priors-chains

:::{anywidget} figures/fast_priors.mjs
:css: figures/start.css

{
  "figure": "chains",
  "alt": "The noise over 200 draws for four chains. With f as a parameter one chain is near 0.1, one near 1 and two in between, and they move slowly. With f integrated out all four jump quickly over the whole range from 0.03 to 0.8"
}
:::

Computed. Switch between the two.
::::

**With $\vect{f}$ as a parameter, four chains of 200 draws are worth three.** And here is the nasty part: the mean, the size and the memory look good ($\hat{R}$ of 1.02 to 1.03), and there isn't a single warning about divergences. Only the noise tells you.

Why? The kernel is rough, so $\vect{f}$ can follow every reading. If the noise is small, $\vect{f}$ has to go through all 182 readings, and then it says: the noise is small. If the noise is large, $\vect{f}$ keeps some distance, and it says: the noise is large. Each one confirms the other. To move, all 182 days have to change together. If $\vect{f}$ is integrated out, this loop doesn't exist. The noise then goes freely from 0.06 to 0.64 %, which also tells you that a daily record can hardly separate it from the weather.

The memory hardly cares. With a free noise it is 10.3 days instead of 10.2.

(gp-fast-priors-solved)=
### Running example: The memory of five depths

The filter takes about 11 seconds for a depth, so we do all five, with a free noise:

| Depth | Memory, middle | 90 % of the draws |
|--:|--:|--:|
| 5 cm | 8 days | 5 to 18 |
| 10 cm | 10 days | 6 to 22 |
| 20 cm | 27 days | 15 to 68 |
| 50 cm | 32 days | 16 to 90 |
| 100 cm | 28 days | 12 to 74 |

**The top of the soil forgets the rain in one or two weeks, and below 20 cm it takes about a month.** The sun and the grass empty the upper layer, and only the large rains reach the lower ones. But look at the ranges. Between 20, 50 and 100 cm one season can't tell a difference, and if we had only reported the middle, you would have thought that 100 cm forgets faster than 50.

(gp-fast-priors-test)=
### Running example: Six later summers as the judge

A memory is a claim about forecasts: if you know the soil today, how much do you know in ten days? The model says $\rho^{10}$, which is about 0.4 at 10 cm. We test this on April to September of 2014 to 2019, which no fit has seen.

::::{figure}
:label: fig-gp-fast-priors-left

:::{anywidget} figures/fast_priors.mjs
:css: figures/start.css

{
  "figure": "left",
  "alt": "On the left, how much of today is left after 1 to 30 days, from the model and from the later seasons. At 10 cm both fall together, and after three weeks the later seasons keep a bit more. On the right the typical error of three forecasts. The model is never worse than the other two at 10 cm. At 100 cm the forecast that nothing changes wins"
}
:::

Computed from the fits to 2013, with 1,026 pairs of days for a forecast of ten days. Try 20 cm and 100 cm.
::::

| Ten days ahead, typical error | Model | "It stays as it is" | "It is the mean of 2013" | Inside two sd |
|--:|--:|--:|--:|--:|
| 5 cm | **9.8 %** | 11.8 % | 10.6 % | 96 % |
| 10 cm | **8.4 %** | 9.5 % | 9.8 % | 97 % |
| 20 cm | **6.4 %** | 7.2 % | 7.3 % | 88 % |
| 50 cm | **4.5 %** | 4.8 % | 7.6 % | 93 % |
| 100 cm | 3.4 % | **2.9 %** | 8.4 % | 100 % |

- **At four of five depths the model is the best**, but don't expect too much. At 10 cm it takes 14 % off the error of the simple mean. Most of the next ten days is rain that hasn't fallen yet.
- **At 20 cm the memory was too long.** The model thinks that 0.70 is left after ten days, and it was 0.50. So the error bars are too narrow there, 88 % instead of 95 %.
- **At 100 cm the model loses.** In 2013 the soil was dry after the drought of 2012, and then it filled up. In the later years it was wet nearly all the time. One season doesn't know what a normal year is, and the model pulls the forecast back to a mean that belongs to 2013 only. Its error bars know that something is wrong, they are far too wide (100 % inside).

(gp-fast-priors-cost)=
## What it costs

| Form | One gradient | Memory | Needs |
|:--|:--|:--|:--|
| Filter | $N d^3$ | $N d^2$ | an order in time, a state with $d$ numbers |
| Precision | $N d^3$ | $N d^2$ | neighbours: a chain, a grid, a mesh, a map of areas |
| FFT | $M \log M$ | $M$ | a regular grid, but gaps in the readings are fine |
| Dense | $N^3/3$ | $N^2$ | nothing |

For our kernel $d = 1$, for Matérn-3/2 it is 2 and for Matérn-5/2 it is 3. All final fits of this page together took four minutes, the slowest one 87 seconds.

Libraries make a difference as well. `markov_gp_factor` works for every state-space kernel, with matrices, and takes 5 ms for a gradient at 183 days. Our eight lines for a state with one number take 0.13 ms. If you need a million gradients, the special case is worth it. If you need it once, take the library.

(gp-fast-priors-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-fast-priors-a1), rises like falls | rain, always | error bars that allow a sudden dry-out | the rain as an input ([trends and physics](#gp-mean)), or a filter with jumps |
| [A1](#gp-fast-priors-a1), one mean | drought and wet years | a memory as long as the season, 100 cm above | more years, a mean per year |
| [A2](#gp-fast-priors-a2), known noise | you don't have it from the lab | $\hat{R}$ of 2 for the noise only | integrate $\vect{f}$ out |
| a regular grid | readings at any time | nothing for the FFT to do | the filter, which takes any gaps |
| a chain | maps, more than one dimension | no order | [neighbours](#gp-areas), [a mesh](#gp-spde), or [waves](#gp-features) |

(gp-fast-priors-which)=
## Which one to use

| Your problem | Take | In pyrox |
|:--|:--|:--|
| Gaussian noise, a record in time | the filter as a factor | `markov_gp_factor(name, prior, y, noise_var)` |
| not Gaussian, precise readings or many per node | the precision as a site | `GMRFDistribution(GaussianMRF(mean, precision))` |
| not Gaussian, weak readings, a chain | white noise, one run forward | `markov_gp_sample(name, prior, whitened=True)` |
| not Gaussian, weak readings, a regular grid in 1, 2 or 3 dimensions | white noise and the FFT | the ten lines of `field` above |
| not Gaussian, and too slow | integrate $\vect{f}$ out approximately | [sites in the fast forms](#gp-fast-sites) |

And before you start, do the multiplication: one gradient × steps × draws × chains. Take 30 steps for a good way and 500 for a bad one. If the answer is more than an hour, change the form or the way, not the computer.

(gp-fast-priors-reference)=
## Words and symbols

{term}`Marginal form <Marginal form>`, {term}`centred <Centred form>` and {term}`non-centred <Non-centred form>` are on [the last page](#gp-three-ways-reference). New here are:

:::{glossary}
Circulant embedding
: To put a record on a longer circle, where its covariance is a convolution, and to use only a part of the circle.

Sample site
: A line `sample(name, distribution)` in a probabilistic program. The sampler holds its value.

Factor
: A number that is added to the log probability of a program, without a new unknown.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | days of the season | 183 | — |
| $y_n$, $\vect{y}$ | water in the soil, as measured | $\mathbb{R}^N$ | % |
| $f_n$, $\vect{f}$ | water in the soil | $\mathbb{R}^N$ | % |
| $m$, $\sigma$ | mean and size | $\mathbb{R}$ | % |
| $\ell$ | memory | $\mathbb{R}_{>0}$ | days |
| $\sigma_\varepsilon$ | noise of a daily mean | $\mathbb{R}_{>0}$ | % |
| $\gvect{\theta}$ | the settings, $(m, \sigma, \ell)$ and sometimes $\sigma_\varepsilon$ | $\mathbb{R}^3$ | — |
| $\rho$ | what is left of today tomorrow | $(0, 1)$ | — |
| $\eta_n$ | the kick of a day | $\mathbb{R}$ | % |
| $\gmat{\Lambda}_{\gvect{\theta}}$ | precision of $\vect{f}$, three diagonals | $\mathbb{R}^{N \times N}$ | 1/%² |
| $M$ | days on the circle, $2N - 2$ | 364 | — |
| $\vect{c}$, $\gvect{\lambda}$ | covariance along the circle, and its FFT | $\mathbb{R}^M$ | %² |
| $\vect{u}$ | white noise | $\mathbb{R}^M$ | — |
| $\mu_n$, $P_n$, $G_n$ | prediction of the filter, its variance, its gain | $\mathbb{R}$ | %, %², — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-soil-memory/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-soil-memory).
