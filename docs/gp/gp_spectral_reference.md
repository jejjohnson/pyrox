---
title: "Spectral form: words, symbols, checks and costs"
subtitle: "Fully Bayesian Gaussian processes · spectral form"
short_title: "Reference"
description: "The reference page of the spectral-form walkthrough: glossary, symbols, when each assumption breaks, unit and number checks, the time and memory budget, the contract of the three functions, and every piece with the step that uses it."
label: "gp-spectral-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "spectral form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  ELBO: Evidence lower bound
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  RQ: Rational quadratic
---

+++ {"part": "abstract"}

Everything the three parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-spectral-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there. The words that all four forms share, such as {term}`mean-field <Mean-field>` or {term}`marginal likelihood <Marginal likelihood>`, are in [the moment form's list](#gp-moment-glossary).

:::{glossary}
Spectral density
: How much of the kernel's variance sits at each frequency, $S_\theta(\omega)$. A stationary kernel and its spectral density are a Fourier transform pair.

Basis function
: A fixed pattern on the box, $\phi_j$, here one sine wave per axis. The kernel does not change its shape, only how large it may be.

Weights
: The random amplitudes of the waves, $\vect{w}$. A priori they are independent standard normal values, because the size of each wave is already in $\gmat{\Phi}_\theta$.

Box
: The interval or rectangle on which the waves live. It has to be wider than the data, since every wave is zero on its edge.

Woodbury identity
: The matrix identity that turns a solve with an $N \times N$ matrix of rank $M$ plus noise into one with an $M \times M$ matrix.

Variational Fourier features
: A sparse variational GP that uses the waves instead of inducing points, so the prior covariance of the inducing values is diagonal.
:::

(gp-spectral-symbols)=
## Symbols

Let's fix some notation. $i = 1, \dots, N$ indexes observations and $j = 1, \dots, M$ {term}`basis functions <Basis function>`. Outputs are standardised, so $y$ is in units of $s_y$, and inputs are centred on the middle of the {term}`box <Box>`. East and north are in units of 1,000 km; for CO₂ the input is time in years. The table is written for one input dimension $x$ of length unit 1 (1,000 km or 1 yr).

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$, $\vect{y}$ | inputs, outputs | $\mathbb{R}^{N}$ | 1,000 km or yr, $s_y$ |
| $S_\theta(\omega)$ | spectral density | $\mathbb{R}_{\ge 0}$ | $s_y^2$ yr |
| $\omega_j = j\pi / 2L$ | frequency of basis function $j$ | $\mathbb{R}_{>0}$ | rad yr⁻¹ |
| $\phi_j(x)$ | Laplacian eigenfunction on $[-L, L]$ | $\mathbb{R}$ | $\mathrm{yr}^{-1/2}$ |
| $\gmat{\Phi}_\theta$ | weighted feature matrix, $\phi_j(x_i)\sqrt{S_\theta(\omega_j)}$ | $\mathbb{R}^{N \times M}$ | $s_y$ |
| $\vect{w}$ | whitened weights | $\mathbb{R}^{M}$ | — |
| $\mat{B}$ | $\mat{I} + \sigma_n^{-2}\gmat{\Phi}_\theta^\top\gmat{\Phi}_\theta$ | $\mathbb{R}^{M \times M}$ | — |
| $q_k$ | periodic-kernel Fourier coefficients | $\mathbb{R}_{\ge 0}$ | — |
| $\gvect{\theta}$, $\gvect{\psi} = \log \gvect{\theta}$ | hyperparameters, unconstrained | $\mathbb{R}^{J}_{>0}$, $\mathbb{R}^{J}$ | mixed, — |

(gp-spectral-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-spectral-a1) Gaussian likelihood | counts, outliers, labels | [Part 3](#gp-spectral-other) |
| [A2](#gp-spectral-a2) log-space priors | vague priors push $S_\theta$ to underflow | tighter priors; bound $\ell$ by $L$ and $\omega_M$ |
| [A3](#gp-spectral-a3) stationary, truncated | non-stationarity, box too tight, short lengthscales | larger $L$ and $M$; the state-space or moment form |
| [A4](#gp-spectral-a4) Gaussian in log space | multimodal period, $\alpha$–lengthscale ridges | NUTS, ensembles |
| [A5](#gp-spectral-a5) factorised likelihood | coupled observations | joint sampling |
| [A6](#gp-spectral-a6) basis as inducing set | energy past $\omega_M$ | raise $M$ |
| (all) many input dimensions | $M$ grows as $m^D$ | random Fourier features, or the moment form |

(gp-spectral-check)=
## Check

### Units: the spectral weights carry the units of the GP

- $S_\theta(\omega) \mathrm{d}\omega / 2\pi$: $s_y^2$ yr · rad yr⁻¹ = $s_y^2$
- $\phi_j(x)\phi_j(x')$: yr⁻¹, so $S \phi\phi$ is $s_y^2$ ✓
- $(\gmat{\Phi}_\theta)_{ij} = \sqrt{S}\phi_j$: $s_y$ (with $w$ dimensionless, $f$ in $s_y$)
- $\mat{B} = \mat{I} + \sigma_n^{-2}\gmat{\Phi}^\top\gmat{\Phi}$: $s_y^{-2}$ · $s_y^2$ = dimensionless
- $\omega_M = M\pi/2L$ vs $1/\ell$: both rad yr⁻¹ ✓

### Numbers: 12,345 sea level readings and CO₂ (545 train, 187 test months), pyrox main (66bbfc9)

- Weights, {term}`hyperparameters <Hyperparameters>`: sea level, CO₂: 793 and 5, 368 and 10
- Sea level, score at the settings of the earlier fit: ours / the earlier fit's: −36156.79 / −36156.79 ✓
- Sea level, score from the features / from the summaries: equal to 7 × 10⁻¹² ✓
- Window, score at the {term}`ML-II <ML-II>` kernel: 242 waves / 968 waves / exact: −1202.66 / −1199.36 / −1200.53
- Window, east {term}`lengthscale <Lengthscale>`: NUTS on waves / reweighted to the exact kernel: 1,208 / 1,076 km
- Rain, Laplace $\log \tilde{Z}$: 242 waves / 968 waves / dense: −833.82 / −833.82 / −834.25
- Rain, joint NUTS; VFF ELBO: 87 s, 2 divergences; −871.3
- CO₂, ML-II: time, $\log p(\vect{y} \mid \hat{\gvect{\theta}})$, RMSE / NLPD: 72 s, 1414.5, 5.37 ppm / 2.50
- CO₂, VI RMSE / NLPD: {term}`mean-field <Mean-field>`, {term}`full-rank <Full-rank>`: 2.49 / 2.69, 2.17 / 2.67
- CO₂, RQ $\alpha$: ML-II, MF median, FR median: 0.04, 0.43, 0.35
- The contract's score against the one in the fits: equal to 12 digits ✓

Lastly, the limits behave. As $M \to \infty$ and $L \to \infty$ together, the sum in [Step 2](#gp-spectral-step-2) becomes Bochner's integral and the {term}`Woodbury <Woodbury identity>` {term}`evidence <Marginal likelihood>` becomes the moment form's. As $\ell \to \infty$, $S_\theta$ concentrates at $\omega = 0$ and only the first few functions carry weight, which is why 24 suffice for the trend. As $\sigma_n \to 0$, $\mat{B}$ grows without bound and the evidence is dominated by how well $\vect{y}$ lies in the span of $\gmat{\Phi}_\theta$; with $M < N$ it cannot interpolate, so a small noise estimate here is a sign the basis is too small.

(gp-spectral-budget)=
## The budget

The unit of work is **one score with its gradient**. With the summaries of [Step 5](#gp-spectral-step-5) it depends on the number of {term}`weights <Weights>` $M$, and not on the number of readings:

| One score with its gradient | $N = 300$ | $N = 1{,}000$ | $N = 4{,}000$ | $N = 12{,}345$ | $N = 64{,}000$ |
|:--|--:|--:|--:|--:|--:|
| **243 weights**, summaries | 3.3 ms | 4.6 ms | 4.3 ms | 3.8 ms | 4.2 ms |
| **793 weights**, summaries | 97 ms | 0.12 s | 0.11 s | 90 ms | not run |
| **243 weights**, features built each time | 6 ms | 16 ms | 56 ms | 0.17 s | not run |
| **793 weights**, features built each time | 0.18 s | 0.18 s | 0.40 s | 0.86 s | not run |
| **Dense Gram** (moment form) | 9 ms | 0.23 s | 11 s | not run | not run |

All times are for one core in 64-bit numbers, on made-up points spread over the same box. The summaries themselves take about one second, once. Then the schemes, by how many scores they ask for:

| Scheme | Scores | Window, 243 weights | Whole map, 793 weights |
|:--|--:|--:|--:|
| **ML-II** | 1,000 (600 on the whole map) | 8 s | 65 s |
| `AutoNormal`, `AutoMultivariateNormal` | 8,000 (2,400 on the whole map) | 46, 43 s | 4.3, 4.9 min |
| `ensemble_map`, 8 members | 8,000 | ≈ 1 min | ≈ 12 min |
| `NUTS` on the Woodbury evidence, 1 chain | 5,800 after warm-up | 60 s | ≈ 15 min, not run |
| `NUTS` on weights and settings (rain), 1 chain | 72,000 after warm-up (no Cholesky) | 87 s | not run |
| `FourierInducingFeatures` with `svgp_factor` (rain) | 4,000 steps | 4.5 min | not run, but takes mini-batches |

The ≈ marks what we worked out from the time of one score. NUTS on the evidence ran 300 warm-up steps and 700 draws, and NUTS on the weights 400 and 700.

**The ceiling.** It is set by $M$ and not by $N$. The number of waves grows with the size of the box over the lengthscale, once for every dimension: a map of mesoscale eddies (100 km) over the same box of the Pacific would need about 300 × 80 waves, which is 24,000 in all, and their Gram alone would take 4.6 GB. The [precision form](#gp-precision) is the better choice there. For likelihoods that are not Gaussian there are no summaries, so $N$ comes back.

**The floor.** With fewer points than weights, the dense Gram is smaller than $\mat{B}$ and exact as well, so use the moment form.

(gp-spectral-contract)=
## The contract

The whole method can be written as one function. Here we open what that function calls. The spectral form has no class of its own in pyrox, so the contract is three short functions that you write (their code is in [Steps 4 and 5](#gp-spectral-step-4)), on top of the waves that kernellib ships. All three work at one fixed kernel, and the outer problem calls them many times.

- **Takes**: the settings $\gvect{\theta}$ by name, $N$ places and $N$ values, standardised, and how many waves to keep
- **Gives**: a score in nats, and a mean and variance of the signal at each new place, in units of $s_y$
- **Needs**: a stationary kernel with a known spectrum, few input dimensions, and a box wider than the data
- **Promises**: the exact score and posterior of the kernel that the $M$ waves make, and a slope for every setting
- **Does not promise**: the kernel you asked for: anything narrower than half the shortest wave is missing, and outside the box the map means nothing
- **Costs**: $O(NM^2 + M^3)$ per score, once $\gmat{\Phi}_\theta$ is built

:::{dropdown} Extra symbols in this code: the rest are under Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\mat{X}_*, N_*$ | new places, and how many | $\mathbb{R}^{N_* \times D}$, integer |
| $\gmat{\Phi}_{\theta *}$ | the same features at the new places | $\mathbb{R}^{N_* \times M}$ |
| $\bar{\vect{w}}$ | posterior mean of the weights | $\mathbb{R}^{M}$ |
| $\gvect{\mu}_*, \gvect{\sigma}^2_*$ | mean and variance of the signal there | $\mathbb{R}^{N_*}, \mathbb{R}_{>0}^{N_*}$ |
:::

:::{dropdown} Code: the contract: types, inputs, parameters, outputs, functions

```python
# Shapes: N readings; N_* new places; D inputs each; M weights (waves + offset)

# Types
# X ∈ ℝ^{N×D}
ReadingInputs = Float[Array, "reading input"]
# y ∈ ℝ^N, measured values
ReadingValues = Float[Array, "reading"]
# X_* ∈ ℝ^{N_*×D}
NewInputs = Float[Array, "new input"]
# θ ∈ ℝ₊^J, by name
Hypers = dict[str, Float[Array, ""]]
# Φ_θ ∈ ℝ^{N×M}
Features = Float[Array, "reading weight"]
# Φ_θ* ∈ ℝ^{N_*×M}
NewFeatures = Float[Array, "new weight"]
# log p(y ∣ θ) ∈ ℝ
Score = Float[Array, ""]
# μ_* ∈ ℝ^N_*
MapMean = Float[Array, "new"]
# σ²_* ∈ ℝ₊^N_*
MapVariance = Float[Array, "new"]


# Input
# x_n = (east, north), in 1,000 km
inputs: ReadingInputs
# y ~ 𝒩(Φ_θ w, σ²_n I)
values: ReadingValues
# x_*
new_inputs: NewInputs
# θ, with σ²_n under "noise_var"
hypers: Hypers


# Parameters
# M_waves = 36 × 22, the longest waves along each axis
waves_per_axis: tuple[int, int] = (36, 22)
# L, wider than the data on every side, in 1,000 km
box_half_widths: tuple[float, float] = (10.2, 3.2)


# Output
# log p(y ∣ θ), in nats
score: Score
# μ_* = 𝔼[f(x_*) ∣ y, θ]
mean: MapMean
# σ²_* = 𝕍[f(x_*) ∣ y, θ]
variance: MapVariance


# Function
# user
# (Φ_θ)_nj = √S_θ(ω_j) φ_j(x_n), through kernellib's LaplaceEigenfunctionFeatures
featurise: Callable[
    # inputs: hypers, inputs
    [Hypers, ReadingInputs],
    # output: Φ_θ
    Features,
] = sea_features
# user
# log p(y ∣ θ) = log 𝒩(y ∣ 0, Φ_θ Φ_θᵀ + σ²_n I)
log_marginal: Callable[
    # inputs: features, values, noise variance
    [Features, ReadingValues, Float[Array, ""]],
    # output: log p(y ∣ θ)
    Score,
] = woodbury_log_evidence
# user
# μ_* = Φ_θ* w̄,  σ²_* = diag(Φ_θ* B⁻¹ Φ_θ*ᵀ)
predict: Callable[
    # inputs: features, values, noise variance, new features
    [Features, ReadingValues, Float[Array, ""], NewFeatures],
    # output: μ_*, σ²_*
    tuple[MapMean, MapVariance],
] = predict_from_weights


# Use
# user
# (θ, X) → Φ_θ
features: Features = featurise(hypers, inputs)
# user
# (Φ_θ, y, σ²_n) → log p(y ∣ θ)
score: Score = log_marginal(features, values, hypers["noise_var"])
# user
# (Φ_θ, y, σ²_n, Φ_θ*) → (μ_*, σ²_*)
mean, variance = predict(
    features, values, hypers["noise_var"], featurise(hypers, new_inputs)
)
```
:::

:::{dropdown} Code: calling it, on sea level and then on rain or no rain

```python
import jax.numpy as jnp

# Shapes: N = 12,345 readings; N_* = 3 new places; M = 793 weights

# θ, fixed here: b, σ², ℓ_east, ℓ_north (in 1,000 km), σ²_n
hypers = {
    "level_var": 1.0,
    "var": 0.54,
    "ell_east": 1.14,
    "ell_north": 0.48,
    "noise_var": 0.107,
}
# user
# (Φ_θ)_nj = √S_θ(ω_j) φ_j(x_n)
# (N, 2) → (N, M)
features = sea_features(hypers, sea_xy)
# user
# log p(y ∣ θ) = log 𝒩(y ∣ 0, Φ_θ Φ_θᵀ + σ²_n I)
# → ()
score = woodbury_log_evidence(features, sea_level, hypers["noise_var"])
# user
# μ_* = Φ_θ* w̄,  σ²_* = diag(Φ_θ* B⁻¹ Φ_θ*ᵀ)
# → (N_*,), (N_*,)
mean, variance = predict_from_weights(
    features, sea_level, hypers["noise_var"], sea_features(hypers, new_xy)
)

# --- rain or no rain, on the window: the same waves, with the weights sampled ---
# (w, θ) ~ p(w, θ ∣ y), with model_joint from Step 12
rain_nuts = MCMC(NUTS(model_joint), num_warmup=400, num_samples=700)
rain_nuts.run(jr.key(3))
# p(rain at x_n ∣ y) ≈ (1/S) ∑_s σ(f_n⁽ˢ⁾)
# (S, N) → (N,)
rain_chance = einx.mean("s n -> n", jax.nn.sigmoid(rain_nuts.get_samples()["f"]))
```
:::

Between the two halves of the second block, the waves stay the same and only the treatment of the weights changes. At the settings above, the score of the sea level is −4429.4 nats.

(gp-spectral-pieces)=
## The pieces

The whole method fits in one sentence. We write the GP as a sum of waves under the readings, integrate out their weights exactly, by Laplace or by sampling, and average over the plausible kernels, drawn by VI or by NUTS. Here it is one kind of word at a time, and [every piece is in one table](#gp-spectral-every-piece) below.

### The nouns

**The readings** are $\mat{X}$ and $\vect{y}$: where each of the $N$ points is, and what the satellite measured there. **The waves** $\phi_j$ are fixed patterns on a box around the data, made by `LaplaceEigenfunctionFeatures` or `PeriodicFeatures`. **The spectrum** $S_\theta$ of the kernel says how large each wave may be, and the kernel's settings $\gvect{\theta}$ enter only there. **The likelihood** says how a measurement scatters around the signal.

### The verbs

**Score** a kernel against the measurements with `woodbury_log_evidence`, which only needs an $M \times M$ factor. **Condition** the weights on the measurements. **Predict** at new places by evaluating the same waves there, and **average** the predictions over the kernels.

### The adverbs

**How the weights are handled** (the inner problem). They are integrated out exactly for Gaussian noise. Otherwise they get a Laplace approximation, or they are sampled together with the settings, or fitted variationally with `FourierInducingFeatures`.

**How the kernels are drawn** (the outer problem). `NUTS` samples them, `AutoNormal` and `AutoMultivariateNormal` fit a Gaussian, and `ensemble_map` collects several best fits. ML-II keeps only one kernel, so it drops the average and is not a true swap.

### The noun phrases

There is only one in pyrox: **`SparseGPPrior`**, which ties a kernel to its Fourier {term}`inducing features <Variational Fourier features>`. Everywhere else the state is just the feature matrix $\gmat{\Phi}_\theta$ and the weights, so we pass arrays.

(gp-spectral-every-piece)=
## Every piece in one table

A piece marked floor is simple enough to stop at, and one marked opens could get a page of its own.

:::{dropdown} Table: 16 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `LaplaceEigenfunctionFeatures`, `PeriodicFeatures` | ⓪ structure | classes (kernellib) | [Step 2](#gp-spectral-step-2), [3](#gp-spectral-step-3) | opens |
| `Matern`, `RBF`, `RationalQuadratic`, `Periodic` | ⓪ structure | classes (kernellib) | [Step 2](#gp-spectral-step-2), [3](#gp-spectral-step-3) | floor |
| `BernoulliLikelihood` | ⓪ structure | class (Module) | [Step 13](#gp-spectral-step-13) | floor |
| `WhitenedGuide` | ⓪ structure | class, holds q(u) | [Step 13](#gp-spectral-step-13) | floor |
| `sea_features` | ① primitive | function you write | [Step 4](#gp-spectral-step-4) | floor |
| `woodbury_log_evidence`, `summary_log_evidence` | ① primitive | functions you write | [Step 5](#gp-spectral-step-5) | opens |
| `predict_from_weights` | ① primitive | function you write | [Step 5](#gp-spectral-step-5), [9](#gp-spectral-step-9) | floor |
| `solve`, `logdet` | ① primitive | functions (gaussx_linalg) | [Step 5](#gp-spectral-step-5) | floor |
| `AutoNormal`, `AutoMultivariateNormal` | ② strategy | classes (NumPyro) | [Step 8](#gp-spectral-step-8) | floor |
| `ensemble_map` | ② strategy | function | [Step 7](#gp-spectral-step-7) | opens |
| `NUTS` | ② strategy | class (NumPyro) | [Step 8](#gp-spectral-step-8), [12](#gp-spectral-step-12) | opens |
| `svgp_factor` | ② strategy | function | [Step 13](#gp-spectral-step-13) | opens |
| `GaussHermiteIntegrator` | ② strategy | class (gaussx) | [Step 13](#gp-spectral-step-13) | floor |
| `circulant_from_symbol` | ② strategy | function (gaussx) | [Step 1](#gp-spectral-step-1) | opens |
| `SparseGPPrior`, `FourierInducingFeatures` | ③ model | classes (Module) | [Step 13](#gp-spectral-step-13) | floor |
| `fully_bayesian_forecast` | ④ algorithm | function you write | [Step 5](#gp-spectral-step-5), [8](#gp-spectral-step-8), [9](#gp-spectral-step-9) | opens |
:::

## How it was run

Every snippet was run against pyrox `main` (66bbfc9) and kernellib on the two examples; numbers are from those runs (float64), and timings are from one core of a shared 4-core machine unless the text says otherwise. The best-settings fits of the whole map, the rain map and the other questions are earlier runs (kernellib 0.0.24); the averages, VI and NUTS were run for these pages. The CO₂ runs build the seasonal outer product with `jnp.einsum`; `einx.multiply` above is the same contraction in the house style. Imports assumed: `jax.numpy as jnp`, `jax.random as jr`, `einx`, `optax`, `numpyro`, `numpyro.distributions as dist`, `numpyro.infer` (`MCMC`, `NUTS`, `SVI`, `Trace_ELBO`, `init_to_value`), its autoguides, `kernellib as kl`, `gaussx_infer` and `pyrox_gp as px`.
