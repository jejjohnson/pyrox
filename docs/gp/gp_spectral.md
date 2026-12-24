---
title: "1 · Spectral form: the data and the model"
subtitle: "Fully Bayesian Gaussian processes · spectral form"
short_title: "Spectral form"
description: "The start of a four-page walkthrough of fully Bayesian Gaussian-process regression as a sum of waves: the sea level of the tropical Pacific during the El Niño of 2015, the model with kernellib's bases and pyrox, and a map of every inference scheme."
label: "gp-spectral"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "spectral form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  SVI: Stochastic variational inference
  RQ: Rational quadratic
  SE: Squared exponential
  FFT: Fast Fourier transform
  SST: Sea surface temperature
---

+++ {"part": "abstract"}

We write the Gaussian process as a sum of waves whose sizes follow the kernel's spectrum, which turns it into a Bayesian linear model, and then average over the plausible kernels. The running example is the sea level of the tropical Pacific during the El Niño of 2015, and every snippet was run on it.
[Part 1](#gp-spectral) has the data and the model, [Part 2](#gp-spectral-gaussian) the Gaussian case, [Part 3](#gp-spectral-other) the other likelihoods, and [the reference](#gp-spectral-reference) has the words, symbols, checks and costs.

+++

(gp-spectral-problem)=
## The problem

The moment form builds an $N \times N$ Gram and factorises it at every hyperparameter value. The spectral form asks how many frequencies the data can actually resolve. For a map of sea level over the tropical Pacific, about eight hundred waves are enough, whether the satellite takes ten thousand readings or a million. For CO₂ the answer is a few hundred: a multi-decade trend needs a couple of dozen long waves, the seasonal cycle a dozen harmonics, and the medium-term wiggles a few hundred more, so $M \ll N$ would already pay off, and for a regular grid (a gridded SST field, a daily tide-gauge record without gaps) the exact spectral route with the FFT costs only $O(N \log N)$.

### Running example: Sea level in the tropical Pacific during El Niño

From 11 October to 9 December 2015, one of the strongest El Niños on record was at its peak. The satellite Jason-2 measured the height of the sea along its tracks, which cross the Pacific every ten days. We want the map between the tracks. A smooth field over a large open {term}`box <Box>`, with many readings and few details, is what the spectral form is good at.

::::{figure}
:label: fig-gp-spectral-pa-data

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "pa-data",
  "alt": "Three maps of the tropical Pacific with one dot per place on a satellite track: sea level above normal, whether it rained, and the raw readings with the failed ones ringed"
}
:::

One dot is one place on a track, averaged over its visits. The box is the window that we use when a method is too slow for the whole map. In the last map, a ring marks a place where at least one reading failed the check, and we leave those readings in on purpose. The worst one says −5.8 m.
::::

| What is measured | Likelihood | Readings | In the window | Range | Mean | SD |
|:--|:--|--:|--:|--:|--:|--:|
| Sea level above normal, checked | Gaussian | 12,345 | 3,265 | −45 to 45 cm | 5.7 cm | 13.1 cm |
| Was there rain under the satellite? | Bernoulli | 14,268 | 3,696 | 825 rain, 13,443 dry | 0.06 | — |
| Sea level, one raw reading each, not checked | Student-t | 14,156 | 3,675 | −579 to 134 cm | 5.1 cm | 19.3 cm |

| The inputs | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Checked readings | $N$ | 12,345 | — |
| Input dimension: east, north | $D$ | 2 | — |
| Extent, west to east and south to north |  | 17,200 × 4,450 | km |
| Track length behind one reading |  | 200 | km |
| Distance to the nearest other reading in the same ten days, median |  | 102 | km |
| Visits to each track (ten-day cycles) |  | 6 | — |
| The window |  | 4,000 × 4,450 | km |
| One unit of input |  | 1,000 | km |
| Map cells to predict, 50 km wide | $N_*$ | 30,616 | — |
| Standard deviation of the checked sea level | $s_y$ | 13.1 | cm |

The table was made from NOAA's Jason-2 records. Time is not in the model, so whatever changes within the two months counts as noise.

### Second example: Mauna Loa monthly CO₂, extrapolated 15 years

The sea level needs only one kind of wave. The CO₂ record needs three kinds, and it is the example where averaging over kernels matters most, so we keep it next to the sea level.

::::{figure}
:label: fig-gp-spectral-co2

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "co2",
  "alt": "Monthly CO₂ at Mauna Loa from 1958 to 2019, with the last 15 years shaded"
}
:::

The record is a yearly cycle riding on a trend that steepens. The shaded 15 years are kept back, to test the forecast.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Training months (Mar 1958 to Jul 2003) | $N$ | 545 | — |
| Test months (Aug 2003 to Feb 2019) | $N_*$ | 187 | — |
| Training standard deviation of CO₂ | $s_y$ | 18.1 | ppm |

(gp-spectral-idea)=
## The idea

**ELI5: what does a spectrum have to do with a GP?** Think of a wave buoy record. Instead of saying how every moment relates to every other one, we can say **how much energy** sits at each wave period. A random signal with that spectrum is just a pile of sine waves with **random amplitudes**, each amplitude as large as the spectrum allows at its period. Keep enough of the waves, and the pile **is** the GP; fitting the {term}`hyperparameters <Hyperparameters>` is reshaping the spectrum.

A stationary kernel is the Fourier transform of its {term}`spectral density <Spectral density>` (Bochner). On a bounded box, the eigenfunctions of the Laplacian give a basis whose {term}`weights <Weights>` are independent with variances set by that density, so a GP becomes a Bayesian linear model:

$$
f(x) \approx \sum_{j=1}^{M} \sqrt{S_\theta(\omega_j)} \phi_j(x) w_j
$$

$$
w_j \sim \mathcal{N}(0, 1)
$$

The {term}`evidence <Marginal likelihood>` needs only an $M \times M$ Cholesky factor through the {term}`Woodbury identity <Woodbury identity>`. This is [Eq. %s](#gp-spectral-eq-score) of [Part 2](#gp-spectral-gaussian), where we derive it:

:::{embed} #gp-spectral-eq-score
:::

The hyperparameters enter through $S_\theta$ alone, since the basis $\phi_j$ does not depend on them, which is what makes gradients cheap and the {term}`non-centred <Whitening>` weights a natural parameterisation for joint NUTS.

We need six assumptions: 1) a Gaussian likelihood for the exact evidence, 2) positive hyperparameters in log space, 3) a stationary kernel with a spectral density, truncated to $M$ frequencies on a box larger than the data, 4) a Gaussian family in log space for VI, 5) a likelihood that factorises over observations, and 6) the waves as a summary of the function, for variational Fourier features. Practically speaking, 792 waves are enough to map the sea level of the whole tropical Pacific from 12,345 satellite readings, and one score of a kernel takes 90 ms on one core, however many readings there are. On Mauna Loa CO₂ the spectral version of the kernel in @lalchand2019 has 368 {term}`basis functions <Basis function>`; its {term}`ML-II <ML-II>` point extrapolates badly (5.37 ppm), and averaging over the hyperparameters with {term}`full-rank <Full-rank>` VI brings that down to 2.17 ppm.

:::{prf:algorithm} Fully Bayesian GP prediction with waves
:label: gp-spectral-alg-method

**Input:** readings $\mat{X}$ and $\vect{y}$, new places $\mat{X}_*$, a stationary kernel with priors on its settings, a box wider than the data, and $M$ waves on it.

1. Evaluate the $M$ waves at every reading, once ([Step 2](#gp-spectral-step-2)).
2. Weight each wave by the spectrum of the kernel, which gives $\gmat{\Phi}_\theta$ ([Step 4](#gp-spectral-step-4)).
3. Write the score of one kernel with an $M \times M$ factor: exactly ([Step 5](#gp-spectral-step-5)), or by Laplace on the weights ([Step 10](#gp-spectral-step-10)).
4. Draw $S$ kernels from $p(\gvect{\theta} \mid \vect{y})$ with VI, NUTS or an ensemble ([Steps 7 and 8](#gp-spectral-step-7)), or sample the weights and the settings together ([Step 12](#gp-spectral-step-12)).
5. For each kernel, take the posterior of the weights and evaluate the same waves at $\mat{X}_*$. Average the $S$ predictions ([Step 9](#gp-spectral-step-9)).

**Output:** a mean and a variance at each new place.
:::

(gp-spectral-model)=
## The model in pyrox: a sum of waves

We start from the same three-level model and rewrite its middle level in frequency. The plan is to state Bochner's theorem, use it two ways (exactly on a regular grid, and through a truncated basis everywhere else), build the periodic and product pieces, and end with the CO₂ feature matrix. The likelihood level is untouched.

### Start: The three-level model

$$
\gvect{\theta} \sim p(\gvect{\theta})
$$

$$
f \mid \gvect{\theta} \sim \mathcal{GP}(0, k_\theta)
$$

$$
\vect{y} \mid f, \gvect{\theta} \sim \prod_{i=1}^{N} p(y_i \mid f(x_i), \gvect{\theta})
$$

:::{prf:assumption} Stationary, with a spectral density, truncated on a box
:label: gp-spectral-a3
:enumerator: A3
Let's assume each kernel piece depends only on $\tau = x - x'$ and has a spectral density, and that $M$ frequencies on a box $[-L, L]$ larger than the data are enough. The box needs to be wider than the inputs by about a {term}`lengthscale <Lengthscale>`, and $M$ must reach the highest frequency the kernel has energy at.

$$
\omega_M = \frac{M\pi}{2L} \gtrsim \frac{c}{\ell}
$$
:::

:::{aside}
**A3 breaks** for non-stationary kernels, for a box too close to the data (the basis forces $f(\pm L) = 0$), and for short lengthscales on a long record (the short-term SE here); then use more functions, the state-space form, or the moment form.
:::

(gp-spectral-step-1)=
### Step 1: Bochner: a stationary kernel is a spectrum

Uses [A3](#gp-spectral-a3).

A stationary covariance is positive definite exactly when it is the Fourier transform of a non-negative measure, so we will have:

$$
k_\theta(\tau) = \frac{1}{2\pi} \int_{-\infty}^{\infty} S_\theta(\omega) e^{i\omega\tau} \mathrm{d}\omega
$$ (gp-spectral-eq-bochner)

$$
S_{\text{SE}}(\omega) = \sigma^2 \ell \sqrt{2\pi} e^{-\ell^2\omega^2/2}
$$

where the lengthscale sets the width of the spectrum and the variance its area, which is $2\pi\sigma^2$. In two dimensions, as for the sea level, the factor in front of the integral is $1/(2\pi)^2$. Two practical routes follow. On a regular grid of $N$ points with periodic boundaries, the Gram is circulant and diagonalised by the FFT, its eigenvalues are close to $S_\theta$ sampled at the grid's frequencies and divided by the grid spacing, and the evidence costs $O(N \log N)$ (the Whittle likelihood is its large-$N$ form); gaussx has this as `circulant_from_symbol`. For irregular inputs or extrapolation, which is the CO₂ case, we need a basis instead.

(gp-spectral-step-2)=
### Step 2: The Hilbert-space basis

Uses [A3](#gp-spectral-a3).

On $[-L, L]$ with zero boundary values, the Laplacian has sine eigenfunctions, and the kernel's operator is a function of the Laplacian whose eigenvalues are the spectral density at $\sqrt{\lambda_j}$, so we will have:

$$
\phi_j(x) = \frac{1}{\sqrt{L}} \sin\left( \frac{j\pi (x + L)}{2L} \right)
$$

$$
\omega_j = \sqrt{\lambda_j} = \frac{j\pi}{2L}
$$

$$
k_\theta(x, x') \approx \sum_{j=1}^{M} S_\theta(\omega_j) \phi_j(x) \phi_j(x')
$$ (gp-spectral-eq-basis)

As seen above, the basis depends only on $L$ and the inputs, and the hyperparameters enter only through the weights $S_\theta(\omega_j)$. That is the property every scheme below relies on: $\phi_j(x_i)$ is computed once, and changing $\gvect{\theta}$ only rescales its columns. For the CO₂ trend, $L = 69$ yr and $M = 24$ reach $\omega_{24} = 0.55$ rad/yr, which resolves lengthscales down to a few years, ample for a 60-year trend. In more dimensions the functions are products, one sine per axis, so $M$ multiplies. In kernellib this is `LaplaceEigenfunctionFeatures(M, L=L).fit(kernel, X)`, for any kernel with a registered spectral density (RBF, Matérn, RQ, and their sums and scalings).

::::{figure}
:label: fig-gp-spectral-waves

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "waves",
  "alt": "Three of the waves on the map of the Pacific: the longest one, a middle one, and the shortest one we keep"
}
:::

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-conv", "title": "Error of the score, in nats", "alt": "Error of the log evidence against the number of waves, on the window. For sea level it is about minus 34 at 128 waves and minus 2 at 242. For rain it is below one at every size"
    }
  ],
  "legend": [
    ["f1", "sea level"],
    ["f4", "rain"]
  ]
}
:::

Top: three of the 792 waves on the map. Bottom: how the score of a fixed kernel closes in on the exact one as we keep more of them (on the window, where we can still afford the exact one). Every map in this form is a constant plus a weighted sum of such waves.
::::

For the sea level we keep 36 waves from west to east and 22 from south to north. The shortest one repeats every 1,133 km east and 582 km north, so a single crest is about 570 by 290 km, and the map cannot show anything narrower than that. It is the same limit as the effective resolution of a gridded sea surface height product. The numbers of waves are not equal because the ocean is not: the field changes about two and a half times faster to the north than to the east, so it needs shorter waves there.

On the window, 242 waves give a score that is 2.1 nats below the exact one, and 128 waves miss it by 34. After that, more waves help very little. The score even ends up slightly above the exact one, because the box also changes the kernel near its edge. The rain is much easier: 18 waves already give the score to within half a nat.

(gp-spectral-step-3)=
### Step 3: Periodic and product pieces

The sea level does not need this step, but the CO₂ record does. A periodic kernel has a discrete spectrum, so its exact basis is a Fourier series in $2\pi x / p$ with coefficients from modified Bessel functions, and a product of two kernels is the product of their feature maps, so we will have:

$$
k_{\text{per}}(\tau) \approx \sum_{k=0}^{K} q_k \cos\left( \frac{2\pi k \tau}{p} \right)
$$

$$
q_k \propto I_k(\ell^{-2}) e^{-\ell^{-2}}
$$

$$
\gvect{\phi}^{\text{seas}}(x) = \gvect{\phi}^{\text{decay}}(x) \otimes \gvect{\phi}^{\text{per}}(x)
$$

:::{dropdown} Code: the CO₂ feature matrix

```python
import einx
import kernellib as kl

# Shapes: N_obs = 545; M = 24 + 8 × 13 + 240 = 368 basis functions; L = 69 yr


def co2_features(hypers, query_t):
    # today (kernellib)
    # φⱼ(t) √S_SE(ωⱼ), j = 1, …, 24
    trend = kl.LaplaceEigenfunctionFeatures(24, L=BOX_HALF_WIDTH).fit(
        kl.RBF(variance=hypers["trend_var"], lengthscale=hypers["trend_ell"]),
        train_t,
    )
    # today (kernellib)
    # seasonal decay: 8 SE eigenfunctions
    decay = kl.LaplaceEigenfunctionFeatures(8, L=BOX_HALF_WIDTH).fit(
        kl.RBF(variance=hypers["seas_var"], lengthscale=hypers["seas_ell"]),
        train_t,
    )
    # today (kernellib)
    # √q_k cos(2πkt/p), √q_k sin(2πkt/p), k = 0, …, 6
    periodic = kl.PeriodicFeatures(6, n_recurrence=64).fit(
        kl.Periodic(
            variance=1.0, lengthscale=hypers["per_ell"], period=hypers["period"]
        ),
        train_t,
    )
    # today (kernellib)
    # φⱼ(t) √S_RQ(ωⱼ), j = 1, …, 240
    medium = kl.LaplaceEigenfunctionFeatures(240, L=BOX_HALF_WIDTH).fit(
        kl.RationalQuadratic(
            variance=hypers["med_var"],
            lengthscale=hypers["med_ell"],
            alpha=hypers["med_alpha"],
        ),
        train_t,
    )
    # φ_seas = φ_decay ⊗ φ_per
    # (N, 8), (N, 13) → (N, 104)
    seasonal = einx.multiply("n i, n j -> n (i j)", decay(query_t), periodic(query_t))
    # Φ_θ = [Φ_trend | Φ_seas | Φ_med]
    # → (N, M)
    return jnp.concatenate([trend(query_t), seasonal, medium(query_t)], axis=1)
```
:::

With $K = 6$ harmonics the periodic block has $1 + 2K = 13$ features (a constant and a cosine and sine per harmonic), and the seasonal decay (a long SE) needs only 8 eigenfunctions, so the product has 104. The product is exact for the product kernel because $\mathrm{E}[(\vect{a}^\top \vect{u})(\vect{b}^\top \vect{v})]$ factorises for independent weights; in frequency, it is the convolution of a narrow SE spectrum with the periodic spikes, which broadens each harmonic into a peak. In kernellib this is `PeriodicFeatures(K, n_recurrence=64)`.

The short-term SE ($\ell \approx 0.1$ yr) would need $\omega \approx 20$ rad/yr, or about 900 eigenfunctions on this box, so it is dropped; the noise and the medium term absorb it.

(gp-spectral-step-4)=
### Step 4: The GP as a Bayesian linear model

Writing the truncated kernel as the covariance of a weighted sum gives the weight-space model, so we will have:

$$
f(\vect{x}) = \gmat{\Phi}_\theta \vect{w}
$$ (gp-spectral-eq-linear)

$$
(\gmat{\Phi}_\theta)_{ij} = \sqrt{S_\theta(\omega_j)} \phi_j(x_i)
$$

$$
\vect{w} \sim \mathcal{N}(\vect{0}, \mat{I}_M)
$$

so $\mathrm{Cov}[f(\vect{x})] = \gmat{\Phi}_\theta\gmat{\Phi}_\theta^\top$, a rank-$M$ Gram. This is already the non-centred (whitened) form of the [moment form](#gp-moment): $\vect{w}$ is a priori independent of $\gvect{\theta}$, which matters in [Part 3](#gp-spectral-other).

:::{dropdown} Code: the feature matrix of the sea level

```python
import kernellib as kl

# Shapes: N = 12,345 readings; D = 2; M = 1 + 36 × 22 = 793 weights


def sea_features(hypers, inputs):
    # offset: √b
    # → (N, 1)
    level = jnp.full((inputs.shape[0], 1), jnp.sqrt(hypers["level_var"]))
    # ℓ = (ℓ_east, ℓ_north), in 1,000 km
    # → (2,)
    lengthscale = jnp.stack([hypers["ell_east"], hypers["ell_north"]])
    # today (kernellib)
    # φ_j(x) √S_θ(ω_j), 36 waves east by 22 waves north
    waves = kl.LaplaceEigenfunctionFeatures(WAVES, L=BOX_HALF_WIDTHS).fit(
        kl.Matern(variance=hypers["var"], lengthscale=lengthscale, nu=2.5), inputs
    )
    # Φ_θ = [√b ∣ Φ_waves]
    # → (N, M)
    return jnp.concatenate([level, waves(inputs)], axis=1)
```
:::

### Running example: The model we give the sea level

The kernel is one Matérn-5/2 with two lengthscales, one along the equator and one across it, plus a constant offset. The ocean needs both, because currents and waves near the equator stretch everything from west to east.

| Piece | Moment form | Spectral form | Weights, whole map | Weights, window |
|:--|:--|:--|--:|--:|
| Offset | a constant | a column of ones | 1 | 1 |
| Sea level | `Matern`, $\nu = 5/2$, two lengthscales | waves east × waves north | 36 × 22 = 792 | 11 × 22 = 242 |
| **Total** | 12,345 × 12,345 Gram | 12,345 × 793 feature matrix | **793** | **243** |

| Quantity | Symbol | Whole map | Window | Unit |
|:--|:--|--:|--:|:--|
| Box half-widths, east and north | $L$ | 10,200, 3,200 | 3,000, 3,200 | km |
| Shortest wavelength, east and north | $2\pi/\omega_M$ | 1,133, 582 | 1,091, 582 | km |
| Offset variance, and variance of the field | $b, \sigma^2$ | LogNormal(0, 1) |  | $s_y^2$ |
| Lengthscales, east and north | $\ell_e, \ell_n$ | LogNormal(0, 1) |  | 1,000 km |
| Noise variance (Gaussian only) | $\sigma_n^2$ | LogNormal(−2, 1) |  | $s_y^2$ |
| Free hyperparameters, with Gaussian noise and for rain | $J$ | 5, 4 |  | — |

### Second example: The model we give the CO₂ record

Each piece becomes a block of basis functions. Sums concatenate blocks, and the product in the seasonal piece becomes the outer product of two blocks, since a product of kernels is a convolution of their spectra.

| Piece | Moment form | Spectral form | Basis functions |
|:--|:--|:--|:--|
| Trend | SE | SE, Laplacian eigenfunctions | 24 |
| Seasonal | SE × periodic | (SE eigenfunctions) ⊗ (periodic Fourier features, 6 harmonics) | 8 × 13 = 104 |
| Medium term | RQ | RQ, Laplacian eigenfunctions | 240 |
| Short term | SE, $\ell \approx 0.1$ yr | dropped (needs frequencies past the basis) | 0 |
| **Total** | 545 × 545 Gram | 545 × 368 feature matrix | **368** |

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Box half-width (1.3 × the longest distance from the middle of the box, 2011, to a month of the record) | $L$ | 69 | yr |
| Basis functions | $M$ | 368 | — |
| Hyperparameters | $J$ | 10 | — |

(gp-spectral-map)=
## Every scheme on one map

Here is where every scheme of the next two parts sits. The spectral form has no package of its own in pyrox: the bases come from kernellib, the inducing-feature version from pyrox-gp, and the weights are ordinary NumPyro sites. The rows are the outer problem ($\gvect{\theta}$) and the columns the inner one ($\vect{w}$).

| θ ↓ · w → | Exact (Gaussian lik.) | Laplace on the weights | Sampled (non-centred) | Variational Fourier features |
|:--|:--|:--|:--|:--|
| **Fixed** | Woodbury solve on $\gmat{\Phi}_\theta$ | Newton in $\mathbb{R}^M$ | `numpyro.sample("w", Normal)` | `SparseGPPrior(inducing=FourierInducingFeatures)` |
| **ML-II / MAP-II** | Woodbury evidence + SVI | Laplace evidence + SVI | — | `svgp_factor` + SVI |
| **Ensemble of MAPs** | `pyrox.inference.ensemble_map` | same | — | — |
| **NUTS** | Woodbury evidence + `NUTS` | Laplace evidence + `NUTS` | weights and θ jointly | — |
| **VI (MF / FR)** | Woodbury evidence + autoguide | — | autoguide on weights and θ | — |

(gp-spectral-which)=
## Which one to use

| Situation | Use | Why |
|:--|:--|:--|
| Regular grid, stationary kernel | circulant / FFT evidence (`circulant_from_symbol`) | $O(N \log N)$, exact on the torus |
| Low-dimensional inputs, smooth kernel, irregular data | Laplacian eigenfunctions + Woodbury | $O(NM^2)$, θ only rescales columns |
| Point estimate looks wrong out of sample | VI or NUTS on the Woodbury evidence | cheap enough to average over θ |
| Non-Gaussian, weak data | joint NUTS on non-centred weights | no funnel, no Laplace error |
| Large $N$, mini-batches | `FourierInducingFeatures` + `svgp_factor` | diagonal $\mat{K}_{uu}$, cost set by $M$ |
| Short lengthscales on a long record | the state-space form | the basis would need thousands of functions |

(gp-spectral-forms)=
## The same method in the other forms

These pages store a set of waves and their weights, which suits smooth fields with many readings. The other three forms store the same GP differently, so what changes is the price of a score, and how much structure you have to assume:

- **[1 Moment](#gp-moment)**: the full covariance, any kernel
- **[2 Precision](#gp-precision)**: its sparse inverse, on a lattice
- **[4 State space](#gp-state-space)**: a short state, for time series
