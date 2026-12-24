---
title: "Precision form: words, symbols, checks and costs"
subtitle: "Fully Bayesian Gaussian processes · precision form"
short_title: "Reference"
description: "The reference page of the precision-form walkthrough: glossary, symbols, when each assumption breaks, unit and number checks, the time and memory budget, the pyrox-lgm contract, and every piece with the step that uses it."
label: "gp-precision-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "precision form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  RQ: Rational quadratic
  SE: Squared exponential
  INLA: Integrated nested Laplace approximation
  CCD: Central composite design
---

+++ {"part": "abstract"}

Everything the three parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-precision-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there. The words that all four forms share, such as {term}`mean-field <Mean-field>` or {term}`marginal likelihood <Marginal likelihood>`, are in [the moment form's list](#gp-moment-glossary).

:::{glossary}
Gaussian Markov random field
: A Gaussian on a set of nodes whose precision matrix is sparse, so each node depends directly on a few neighbours only.

Precision matrix
: The inverse of the covariance, $\mat{Q}$. Its zeros say which pairs of nodes have nothing to tell each other once the rest is known.

Projector
: The sparse matrix $\mat{A}$ that reads the field at the measurements, for example with the bilinear weights of the four nodes around a place.

Fill-in
: Entries that are zero in a sparse matrix but not in its Cholesky factor. They set the cost of a score.

Intrinsic
: A prior whose precision has directions of zero cost, such as the level and the slope of a second-order random walk. It is improper, but its posterior is not.

Range
: The distance $r$ at which the correlation of a Matérn field has dropped to 0.14.

Penalised-complexity prior
: A prior that shrinks towards a simpler model, set by one statement such as "the range is below 100 km with a chance of 5 %".

Central composite design
: A small set of points around the mode of the settings: the centre, a few along each axis, and a few in the corners.

Selected inverse
: The entries of the inverse on the sparsity pattern of the factor. They hold the marginal variances, without the full dense inverse.
:::

(gp-precision-symbols)=
## Symbols

Let's fix some notation. $i = 1, \dots, N$ indexes observations, $j = 1, \dots, n$ latent nodes and $k$ {term}`hyperparameters <Hyperparameters>`. For CO₂ the outputs are standardised, so $y$ is in units of $s_y$, and time is in months for the random walks. The sea stays in °C (read °C for $s_y$ in the table), rain is in logits, and places are in km.

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{y}$ | observations | $\mathbb{R}^{N}$ | $s_y$ |
| $\vect{x}$ | latent field (all components and fixed effects stacked) | $\mathbb{R}^{n}$ | $s_y$ |
| $\mat{A}$ | sparse projector, $\gvect{\eta} = \mat{A}\vect{x}$ | $\mathbb{R}^{N \times n}$ | — |
| $\mat{Q}_\theta$ | prior precision of $\vect{x}$ | $\mathbb{R}^{n \times n}$, sparse | $s_y^{-2}$ |
| $\mat{Q}_{x \mid y}$ | posterior (or Laplace) precision | $\mathbb{R}^{n \times n}$, sparse | $s_y^{-2}$ |
| $\hat{\vect{x}}$ | posterior mean (or mode) | $\mathbb{R}^{n}$ | $s_y$ |
| $\mat{D}_2$ | second-difference matrix | $\mathbb{R}^{(n-2) \times n}$ | — |
| $r$, $\sigma$, $h$ | range and standard deviation of a Matérn field, lattice spacing | $\mathbb{R}_{>0}$ | km, °C or logits, km |
| $\mat{L}$ | five-point Laplacian of the lattice (in [Steps 2 and 13](#gp-precision-step-2); elsewhere it is a Cholesky factor) | $\mathbb{R}^{n \times n}$, sparse | — |
| $\tau$, $\rho$ | precision, lag-one correlation | $\mathbb{R}_{>0}$, $(-1, 1)$ | $s_y^{-2}$, — |
| $\gvect{\theta}$, $\vect{u}$ | hyperparameters, unconstrained | $\mathbb{R}^{J}$, $\mathbb{R}^{J}$ | mixed, — |
| $\mat{W}$ | negative Hessian of the log likelihood in $\gvect{\eta}$ | $\mathbb{R}^{N \times N}$, diagonal | $s_y^{-2}$ |

(gp-precision-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-precision-a1) Gaussian likelihood | counts, outliers, labels | [Part 3](#gp-precision-other) |
| [A2](#gp-precision-a2) PC priors | default scales far from the data's | set $(U, \alpha)$ from a physical statement |
| [A3](#gp-precision-a3) Markov field | SE / RQ kernels, a seasonal cycle with slowly varying amplitude | the moment or state-space form; a seasonal random walk |
| [A4](#gp-precision-a4) near-Gaussian θ posterior | parameters at a boundary, skewed marginals | a finer grid; NUTS |
| [A5](#gp-precision-a5) factorised likelihood | coupled observations | block $\mat{W}$; joint sampling |

(gp-precision-check)=
## Check

### Units: precisions carry inverse squared units, the evidence is dimensionless

- $\vect{x}^\top \mat{Q}_\theta \vect{x}$: $s_y$ · $s_y^{-2}$ · $s_y$ = dimensionless
- $\tau_n \mat{A}^\top \mat{A}$: $s_y^{-2}$ ($\mat{A}$ is dimensionless for components; covariates are unitless harmonics)
- $\mat{Q}_{x \mid y} \hat{\vect{x}} = \tau_n \mat{A}^\top \vect{y}$: $s_y^{-2}$ · $s_y$ on both sides ✓
- $1/\sqrt{\tau_{\text{ar}}} = 0.0275$: $s_y$, × 18.1 ppm = 0.50 ppm
- $\frac{1}{2}\log\det \mat{Q}_\theta - \frac{1}{2}\log\det \mat{Q}_{x \mid y}$: log of $s_y^{-n}$ / $s_y^{-n}$: dimensionless ✓

### Numbers: Gulf Stream, US stations and CO₂ (545 train, 187 test months), pyrox main (66bbfc9)

- Nodes, hyperparameters: sea, rain, CO₂: 16,898 and 3, 7,560 and 2, 1469 and 4
- One score on CO₂: with fixed effects / integrated out by hand: 21 s / 0.03 s
- The same score at the mode, both ways: 1387.7289 / 1387.7289 nats
- CO₂, EB mode: $\tau_{\text{trend}}$, AR sd, $\rho$, noise sd: 43.7, 0.50 ppm, 0.89, 0.17 ppm
- CO₂, EB test RMSE / NLPD (train RMSE): 1.69 ppm / 1.87 (0.11 ppm)
- CO₂, {term}`CCD <Central composite design>` test RMSE / NLPD: 1.65 ppm / 1.97
- Sea window, {term}`range <Range>`: INLA / NUTS: 130 / 134 km, 0 divergences
- Rain window, range: INLA / NUTS on Laplace / joint NUTS: 280 / 282 / 247 km, 0 divergences
- Sea window, $\log p(\vect{y})$: 46-point grid / 15-point CCD: 23.10 / 23.06 nats
- [Step 13](#gp-precision-step-13)'s {term}`whitening <Whitening>`: largest entry of $\mat{Q} \mathrm{Cov}[\vect{x}] - \mat{I}$: 9 × 10⁻¹⁴ ✓

Lastly, the limits behave. With $\tau_n \to \infty$ the data term dominates, $\hat{\vect{x}}$ interpolates the observed nodes, and the {term}`evidence <Marginal likelihood>` is set by the prior {term}`precision <Precision matrix>` alone. With $\tau_{\text{trend}} \to \infty$ the RW2 forbids any curvature and the trend becomes a straight line (its null space), and with $\rho \to 0$ the AR(1) becomes independent noise that cannot be told apart from $\varepsilon$, which is the identifiability point of [Step 3](#gp-precision-step-3). On CO₂, the train RMSE of 0.11 ppm against a noise of 0.17 ppm also says the fit is not interpolating the data.

(gp-precision-budget)=
## The budget

The unit of work is **one score with its gradient**. Here it depends on the number of nodes $n$, and hardly on the number of measurements: on the 4,320-node lattice of the Gulf Stream, 317, 3,165 and 31,644 pixels all take 0.20 seconds.

| One score with its gradient | $n \approx$ 1,000 to 2,000 | $n \approx$ 4,000 | $n =$ 7,560 | $n =$ 16,898 |
|:--|--:|--:|--:|--:|
| **Gulf Stream**, 31,644 pixels, exact | 0.02 s (40 km) | 0.20 s (20 km) | not run | 1.3 to 1.9 s (10 km) |
| **Rain**, 14,861 gauges, Laplace | 0.12 s (100 km) | 0.47 s (70 km) | 1.6 s (50 km) | not run |
| **CO₂**, 545 months, 5 fixed effects in the field | 21 s | — | — | — |
| **CO₂**, the fixed effects integrated out separately | 0.03 s | — | — | — |
| **Dense Gram** (moment form), 31,644 pixels | 8 GB for the matrix alone, not run |  |  |  |

All times are for one core in 64-bit numbers, and the lattice spacing is in brackets. Laplace costs more because every score runs a few Newton steps, with one factor each. Then the schemes:

| Scheme | Scores | Sea window, 961 nodes | Whole pass, 16,898 nodes |
|:--|--:|--:|--:|
| `inla`, `"eb"` | a few dozen | not timed | 1.8 min on 4 cores |
| `inla`, `"ccd"` | the same, + 15 fits | 31 s | 2.3 min |
| `inla`, `"grid"` | the same, + 46 fits | 39 s | not run |
| `AutoNormal`, `AutoMultivariateNormal` | 6,000 (400 on the whole pass) | 2.4, 2.2 min | 12, 14 min |
| `NUTS` on the evidence | 9,700 after warm-up | 4.3 min | ≈ 5 h, not run |
| `NUTS` on field and settings (rain window) | 89,000 after warm-up (no factor) | 33 s | not run |

The ≈ marks what we worked out from the time of one score. Much of the 31 seconds is compiling. NUTS ran 300 warm-up steps and 700 draws in one chain, and we keep it to the windows.

**The ceiling.** It is set by the area over the square of the spacing. A spacing of about a tenth of the range is enough here, so halving the range means four times the nodes, and about ten times the time per score. The Gulf Stream map is fine on a laptop, but a whole ocean basin at 10 km is not, and there you would split the domain or use an iterative solver.

**The floor.** With a few hundred scattered points the dense Gram of the [moment form](#gp-moment) is smaller than the lattice and needs no lattice at all. For a single time series, the [state-space filter](#gp-state-space) uses the same sparsity in one pass.

(gp-precision-contract)=
## The contract

The whole method can be written as one function. Here pyrox-lgm already has that function: `inla` takes a model and the measurements, and does the drawing, the conditioning and the averaging. The contract also lists `log_marginal`, because it is the score that every other scheme (VI, NUTS) calls.

- **Takes**: $N$ values and their places, a lattice that covers them with a margin, a likelihood, and priors on the kernel's settings
- **Gives**: a score in nats, and a mean and variance of the field at any place, in the units of the data
- **Needs**: a field whose precision is sparse (a Matérn, a random walk, an AR process), and a lattice spacing well below the range
- **Promises**: for Gaussian noise, the exact score and posterior of the field on the lattice, and a slope for every setting
- **Does not promise**: anything finer than the lattice; an exact answer for other likelihoods (it is a Laplace approximation); a fast score once a covariate touches every measurement
- **Costs**: one sparse factor of size $n$, the number of nodes. The number of measurements hardly matters

:::{dropdown} Extra symbols in this code: the rest are under Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\vect{s}_i, \vect{s}_*$ | place of a measurement, and a new place | $\mathbb{R}^{2}$ |
| $N_*, K$ | how many new places, and how many kernels in the average | integers |
| $\vect{u}_k, w_k$ | a kernel of the design, and its weight | $\mathbb{R}^{J}, \mathbb{R}_{>0}$ |
| $\gvect{\mu}_*, \gvect{\sigma}^2_*$ | mean and variance of the field there | $\mathbb{R}^{N_*}, \mathbb{R}_{>0}^{N_*}$ |
:::

:::{dropdown} Code: the contract: types, inputs, parameters, outputs, functions

```python
# Shapes: N measurements; n lattice nodes; J hyperparameters; N_* new places;
#         K kernels in the average

# Types
# y ∈ ℝ^N
Values = Float[Array, "obs"]
# s_i ∈ ℝ², east and north on the lattice, in km
Places = Float[Array, "obs 2"]
# s_* ∈ ℝ^{N_*×2}
NewPlaces = Float[Array, "new 2"]
# {"y": y, "field": s, "offset": known mean}, by name
Observations = dict[str, Float[Array, "obs *axes"]]
# {"field": s_*, "offset": known mean}, by name
NewData = dict[str, Float[Array, "new *axes"]]
# θ, by name: "field.range_sigma" = (r, σ), "lik.prec" = τ_n
Hypers = dict[str, Float[Array, "..."]]
# log p(y ∣ θ) ∈ ℝ
Score = Float[Array, ""]
# μ_*, σ²_* ∈ ℝ^N_*
Moments = tuple[Float[Array, "new"], Float[Array, "new"]]


# Input
# y_i = (A x)_i + ε_i
observations: Observations
# s_*
new_data: NewData


# Parameters
# number of nodes east and north, n = 119 × 142
lattice_shape: tuple[int, int] = (119, 142)
# h, in km: a tenth of the range or less
spacing: float = 10.0
# P(r < 100 km) = 0.05,  P(σ > 9 °C) = 0.05
kernel_prior: lgm.PCMatern = lgm.PCMatern(100.0, 0.05, 9.0, 0.05, d=2)
# the design over θ: "eb", "grid", "ccd" or "auto"
integration: str = "ccd"


# Output
# log p(y ∣ θ), in nats
score: Score
# μ_* = 𝔼[η_* ∣ y],  σ²_* = 𝕍[η_* ∣ y], averaged over θ
moments: Moments


# Function
# today (pyrox-lgm)
# log p(y ∣ θ) = log p(y ∣ x̂, θ) + log p(x̂ ∣ θ) - log p(x̂ ∣ y, θ)
log_marginal: Callable[
    # inputs: hypers, observations
    [Hypers, Observations],
    # output: log p(y ∣ θ)
    Score,
] = model.log_marginal
# today (pyrox-lgm)
# {(u_k, w_k)} from a design over θ, and x ∣ y, u_k at each point
fit_and_average: Callable[
    # inputs: model, observations
    [lgm.LGM, Observations],
    # output: the K kernels, their weights, and the field under each
    lgm.INLAResult,
] = lgm.inla
# today (pyrox-lgm)
# μ_* = ∑_k w_k μ_*(u_k),  σ²_* from the same mixture
predict: Callable[
    # inputs: new places
    [NewData],
    # output: μ_*, σ²_*
    Moments,
] = result.predict_moments


# Use
# today (pyrox-lgm)
# (θ, y) → log p(y ∣ θ)
score: Score = log_marginal(hypers, observations)
# today (pyrox-lgm)
# (model, y) → {(u_k, w_k)}, {x ∣ y, u_k}
result: lgm.INLAResult = fit_and_average(model, observations)
# today (pyrox-lgm)
# s_* → (μ_*, σ²_*)
moments: Moments = predict(new_data)
```
:::

:::{dropdown} Code: calling it, on sea temperature and then on rain or no rain

```python
import numpy as np
import pyrox_lgm as lgm

# Shapes: N = 31,644 clear pixels; n = 16,898 nodes; N_* = 3 new places

# θ, fixed here: (r, σ) in km and °C, τ_n in °C⁻²
hypers = {"field.range_sigma": np.array([300.0, 3.2]), "lik.prec": np.array(47.0)}
# today (pyrox-lgm)
# log p(y ∣ θ), with sea_model and sea_data from Step 3
# → ()
score = sea_model.log_marginal(hypers, sea_data)
# today (pyrox-lgm)
# {(u_k, w_k)}: 15 kernels around the best one, starting from a guess
sea_fit = lgm.inla(
    sea_model, sea_data, integration="ccd", theta_init=np.log([300.0, 3.0, 40.0])
)
# today (pyrox-lgm)
# μ_* = ∑_k w_k μ_*(u_k), and the variance of the same mixture
# → (N_*,), (N_*,)
mean, variance = sea_fit.predict_moments(new_sea_data)

# --- rain or no rain: the same call, with another likelihood ---
# today (pyrox-lgm)
# y_i ~ Bernoulli(σ(η_i)): each fit is now a Laplace approximation
rain_fit = lgm.inla(rain_model, rain_data, theta_init=np.log([400.0, 3.0]))
# today (pyrox-lgm)
# → (N_*,), (N_*,)
logit_mean, logit_variance = rain_fit.predict_moments(new_rain_data)
```
:::

Between the two halves of the second block only the likelihood changes. The field, the lattice and the call stay the same.

(gp-precision-pieces)=
## The pieces

The whole method fits in one sentence. We write the GP as a field on a lattice where each node knows only its neighbours, integrate out the field with a sparse factor, exactly or by Laplace, and average over the plausible kernels, on a small design, by VI or by NUTS. Here it is one kind of word at a time, and [every piece is in one table](#gp-precision-every-piece) below.

### The nouns

**The measurements** $\vect{y}$ can sit anywhere. **The field** $\vect{x}$ holds one value per node, and its components (`SPDE` on a map, `RW2` and `AR1` in time) each bring a sparse precision $\mat{Q}_\theta$. **The projector** $\mat{A}$ reads the field at the measurements. **The likelihood** says how a measurement scatters around that reading.

### The verbs

**Score** a kernel against the measurements with `log_marginal`, at the price of a sparse Cholesky factor. **Condition** the field on the measurements. **Predict** anywhere by reading the field there, and **average** the predictions over the kernels. `inla` does all four in one call.

### The adverbs

**How the field is handled** (the inner problem). It is integrated out exactly for Gaussian noise. Otherwise it gets a Laplace approximation, or it is sampled together with the settings.

**How the kernels are drawn** (the outer problem). `inla` visits a small fixed design (`"grid"` or `"ccd"`), `AutoNormal` and `AutoMultivariateNormal` fit a Gaussian, and `NUTS` samples. Empirical Bayes (`"eb"`) keeps only one kernel, so it drops the average and is not a true swap.

### The noun phrases

**`LGMPrior`** is the field and its components, **`LGM`** adds the likelihood, and **`INLAResult`** holds the kernels that were visited, their weights, and the field under each of them.

(gp-precision-every-piece)=
## Every piece in one table

A piece marked floor is simple enough to stop at, and one marked opens could get a page of its own.

:::{dropdown} Table: 17 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `SPDE` | ⓪ structure | class (component) | [Step 2](#gp-precision-step-2), [3](#gp-precision-step-3), [14](#gp-precision-step-14) | opens |
| `RW2`, `AR1`, `MarkovGP` | ⓪ structure | classes (components) | [Step 2](#gp-precision-step-2), [3](#gp-precision-step-3) | floor |
| `FixedEffects` | ⓪ structure | class | [Step 3](#gp-precision-step-3) | floor |
| `PCMatern` | ⓪ structure | class (prior) | [Step 3](#gp-precision-step-3) | floor |
| `Gaussian`, `Bernoulli`, `Poisson` | ⓪ structure | classes (likelihoods) | [Step 3](#gp-precision-step-3), [9](#gp-precision-step-9), [11](#gp-precision-step-11) | floor |
| `log_marginal` | ① primitive | method | [Step 5](#gp-precision-step-5) | opens |
| `condition`, `condition_nongauss` | ① primitive | methods | [Step 4](#gp-precision-step-4), [9](#gp-precision-step-9) | opens |
| `predict_moments` | ① primitive | method | [Step 7](#gp-precision-step-7) | floor |
| `co2_evidence` | ① primitive | function you write | [Step 6](#gp-precision-step-6) | floor |
| `inla` | ② strategy | function | [Step 6](#gp-precision-step-6), [7](#gp-precision-step-7), [11](#gp-precision-step-11) | opens |
| `lgm_factor`, `lgm_laplace_factor` | ② strategy | functions | [Step 8](#gp-precision-step-8), [12](#gp-precision-step-11) | floor |
| `AutoNormal`, `AutoMultivariateNormal` | ② strategy | classes (NumPyro) | [Step 8](#gp-precision-step-8) | floor |
| `NUTS` | ② strategy | class (NumPyro) | [Step 8](#gp-precision-step-8), [12](#gp-precision-step-11), [13](#gp-precision-step-13) | opens |
| `whitened_field` | ② strategy | function you write | [Step 13](#gp-precision-step-13) | floor |
| `LGMPrior`, `LGM` | ③ model | classes (Module) | [Step 3](#gp-precision-step-3) | floor |
| `INLAResult` | ③ model | class (Module) | [Step 7](#gp-precision-step-7), [11](#gp-precision-step-11) | floor |
| `fully_bayesian_forecast` | ④ algorithm | function you write | [Step 5](#gp-precision-step-5), [7](#gp-precision-step-7) | opens |
:::

## How it was run

Every snippet was run against pyrox `main` (66bbfc9); the numbers are from those runs (float64), and timings are from one core of a shared 4-core machine unless the text says otherwise. The best-settings fits of the sea, the rain and the three other questions are earlier runs (pyrox a17ed06); the averages, VI and NUTS were run for these pages. Imports assumed: `numpy as np`, `jax.random as jr`, `numpyro`, `numpyro.distributions as dist`, `numpyro.infer` (`MCMC`, `NUTS`), `pyrox_lgm as lgm`, `gaussx_linalg`, `Float` and `Array` from `jaxtyping`, and `MaternSDE` from `pyrox_ssm`.
