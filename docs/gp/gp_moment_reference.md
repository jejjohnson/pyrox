---
title: "Moment form: words, symbols, checks and costs"
subtitle: "Fully Bayesian Gaussian processes · moment form"
short_title: "Reference"
description: "The reference page of the moment-form walkthrough: glossary, symbols, when each assumption breaks, unit and number checks, the time and memory budget, the pyrox contract, and every piece with the step that uses it."
label: "gp-moment-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "moment form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  HMC: Hamiltonian Monte Carlo
  VI: Variational inference
  ELBO: Evidence lower bound
  SVGP: Sparse variational Gaussian process
  SVI: Stochastic variational inference
  EP: Expectation propagation
  NLPD: Negative log predictive density
  ESS: Effective sample size
---

+++ {"part": "abstract"}

Everything the four parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-moment-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there.

:::{glossary}
Latent function
: The signal behind the readings, $\vect{f}$: what a station would report with no noise. The GP is a prior on it.

Hyperparameters
: The kernel's settings, $\gvect{\theta}$: lengthscale, variances and noise.

Lengthscale
: How far apart two places can be and still say much about each other, $\ell$. For the kernel used here, two places about one lengthscale apart have a correlation of one half.

Marginal likelihood
: How well a kernel explains the readings once the signal is averaged out, $p(\vect{y} \mid \gvect{\theta})$. Also called the evidence, and its logarithm the score.

ML-II
: Fit the hyperparameters by maximising the marginal likelihood, then treat them as known.

MAP-II
: ML-II with the log prior added.

Guide
: The family of distributions that variational inference fits to the posterior.

Mean-field
: A Gaussian guide with no correlations between the hyperparameters. It is too sure of itself when they are correlated.

Full-rank
: A Gaussian guide with a full covariance, so it can tilt.

Leapfrog
: The step that NUTS and HMC use to move through the posterior. Each one needs a gradient of the score.

Site
: A pretend Gaussian measurement that stands in for one reading's likelihood, with its own mean $\tilde{\mu}_n$ and precision $\lambda_n$.

Cavity
: What the rest of the data say about one point: the posterior there with that point's own site divided out.

Log-concave
: A likelihood whose log has no upward curvature, such as Bernoulli or Poisson. Its sites always have a positive precision. Student-t is the usual exception.

Funnel
: The shape of a joint posterior where a small variance squeezes every latent value towards zero. Samplers get stuck in its neck.

Whitening
: Sampling independent standard normal values and mapping them through the Cholesky factor of the kernel, which removes the funnel.

Inducing points
: A few places $\mat{Z}$ whose function values stand in for the whole function.
:::

(gp-moment-symbols)=
## Symbols

Let's fix some notation first. $n = 1, \dots, N$ indexes training points, $j = 1, \dots, J$ {term}`hyperparameters <Hyperparameters>` and $m = 1, \dots, M$ {term}`inducing points <Inducing points>`. Inputs are $\vect{x}_n \in \mathbb{R}^{D}$, with east and north in units of 100 km and height in km; temperatures are standardised, so $y$ is in units of $s_y$.

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mat{X}$, $\vect{y}$ | training inputs, outputs | $\mathbb{R}^{N \times D}$, $\mathbb{R}^{N}$ | 100 km, 1 km, $s_y$ |
| $\vect{f}$ | latent function at $\mat{X}$ | $\mathbb{R}^{N}$ | $s_y$ |
| $\gvect{\theta}$, $\gvect{\psi} = \log \gvect{\theta}$ | hyperparameters, unconstrained | $\mathbb{R}_{>0}^{J}$, $\mathbb{R}^{J}$ | mixed, — |
| $\mat{K}_\theta$, $\sigma_n^2$ | Gram matrix, noise variance | $\mathbb{R}^{N \times N}$, $\mathbb{R}_{>0}$ | $s_y^2$ |
| $\mat{C}_\theta = \mat{K}_\theta + \sigma_n^2 \mat{I}$ | marginal covariance of $\vect{y}$ | $\mathbb{R}^{N \times N}$ | $s_y^2$ |
| $g_n$, $h_n$ | first, second derivative of $\log p(y_n \mid f_n)$ | $\mathbb{R}$ | $s_y^{-1}$, $s_y^{-2}$ |
| $\lambda_n$, $\tilde{\mu}_n$, $\gmat{\Lambda}$ | site precision, site mean, $\mathrm{diag}(\lambda_n)$ | $\mathbb{R}_{>0}$, $\mathbb{R}$, $\mathbb{R}^{N \times N}$ | $s_y^{-2}$, $s_y$ |
| $m^c_n$, $v^c_n$ | cavity mean, variance | $\mathbb{R}$, $\mathbb{R}_{>0}$ | $s_y$, $s_y^2$ |
| $\mat{Z}$, $\vect{u}$ | inducing inputs, inducing values | $\mathbb{R}^{M \times D}$, $\mathbb{R}^{M}$ | 100 km, 1 km, $s_y$ |
| $\vect{m}$, $\mat{L}$ | variational mean, Cholesky factor | $\mathbb{R}^{J}$ or $\mathbb{R}^{M}$, square | — |

(gp-moment-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-moment-a1) Gaussian likelihood | counts, outliers, labels | [Part 3](#gp-moment-sites) and [Part 4](#gp-moment-joint) |
| [A2](#gp-moment-a2) log-space priors | bounded or signed parameters; flat directions with vague priors | other bijectors; weakly informative or PC priors |
| [A3](#gp-moment-a3) finite average | poor mixing, missed modes | more chains, $\hat{R}$ and ESS checks, ensembles as starts |
| [A4](#gp-moment-a4) Gaussian in log space | multimodal or funnel posteriors | NUTS, ensembles, mixture or flow guides |
| [A5](#gp-moment-a5) factorised likelihood | coupled outputs (softmax, censoring) | multi-latent likelihoods with SVGP; joint NUTS |
| [A6](#gp-moment-a6) inducing summary | fine-scale structure between inducing points | more points, inter-domain features, exact GP |
| (all) $O(N^3)$ per density | $N \gtrsim 10^4$ | SVGP, or CG / BBMM solvers (`matfree_solver`) with Laplace |

(gp-moment-check)=
## Check

### Units: Every log density and site is consistent in $s_y$

- $\mat{C}_\theta = \mat{K}_\theta + \sigma_n^2 \mat{I}$; $\mat{A} = \mat{K}_\theta + \gmat{\Lambda}^{-1}$: $s_y^2$ both: a site precision is an inverse noise variance
- $\vect{y}^\top \mat{C}_\theta^{-1} \vect{y}$, $\tilde{\gvect{\mu}}^\top \mat{A}^{-1} \tilde{\gvect{\mu}}$: $s_y \cdot s_y^{-2} \cdot s_y$ = —
- $\tilde{\mu}_n = \hat{f}_n + g_n / \lambda_n$: $s_y + s_y^{-1} / s_y^{-2} = s_y$
- $\psi_j = \log \theta_j$, ELBO, $U$, $\mathbb{H}[q]$: — (nats)
- NLPD in °C: $-\log p(y_* \mid \vect{y}) |_{s_y} + \log s_y$: log °C⁻¹, comparable between methods

### Numbers: The inner strategies on the rainy day ($N = 145$, fixed $\sigma^2 = 8$, $\ell$ = 130 km)

- Laplace: evidence, Newton iterations: −55.293 nats, 8
- Gauss–Newton (Fisher = −Hessian for Bernoulli): −55.311 nats, 10
- Quasi-Newton (L-BFGS, {term}`whitened <Whitening>`): −55.293 nats, 63
- Posterior linearisation (Laplace-type evidence at its mean): −56.558 nats, 39
- EP (Laplace-type evidence at its mean): −55.463 nats, 31
- Conjugate VI, $M = 40$, 30 steps: ELBO: −58.888 nats, a lower bound, 3.6 nats below the Laplace value

### Numbers: Cost for the running example (mean highs, $N = 149$, $J = 5$)

- Cholesky of $\mat{C}_\theta$: $N^3/3$: 1.1 × 10⁶ flops per density
- NUTS, about 12 gradients × 1 500 iterations × 4 chains: ≈ 7 × 10⁴ Cholesky factors
- VI: $M = 4$ samples × 1 500 steps, per family: 6 × 10³ Cholesky factors
- {term}`Full-rank <Full-rank>` vs {term}`mean-field <Mean-field>` parameters, $J + J(J+1)/2$ vs $2J$: 20 vs 10

So on the rainy day Laplace and quasi-Newton agree to three decimals, as they must for a {term}`log-concave <Log-concave>` likelihood. Gauss–Newton is 0.02 nats away because its floor of 10⁻³ is higher than the curvature at the stations where rain is nearly certain. (Quasi-Newton stops at its default limit of 50 iterations, already at the same value, and needs 63 to report that it converged.) The two cavity-based strategies report an evidence 0.2 to 1.3 nats lower, since it is the Laplace-type evidence read at their mean and not at the mode. Conjugate VI pays for having 40 inducing points instead of 145 stations. On the mean highs, VI is about 12 times cheaper than NUTS in Cholesky factors. Two limits are worth keeping in mind. As $N \to \infty$ with a fixed kernel family, the hyperparameter posterior concentrates, the second term of [Eq. %s](#gp-moment-eq-variance) vanishes and every outer scheme collapses onto {term}`ML-II <ML-II>`; the fully Bayesian benefit is a small-data and extrapolation effect. In the other direction, as the likelihood becomes Gaussian, every site method of [Part 3](#gp-moment-sites) returns $\lambda_n = 1/\sigma_n^2$ and $\tilde{\mu}_n = y_n$ in one step, recovering [Part 2](#gp-moment-gaussian).

(gp-moment-budget)=
## The budget

The unit of work is **one score with its gradient**. The total is then a product: how many scores the outer scheme asks for, times what the inner scheme charges for one. First the outer schemes, with the exact inner one:

| Outer scheme | Scores | 149 stations | 1 hour | 12 hours |
|:--|--:|--:|--:|--:|
| **ML-II**, or `AutoDelta` | 1,000 | 2 s | ≈ 4,400 | ≈ 10,600 |
| `AutoNormal`, `AutoMultivariateNormal` | 1,500 | 6 s | 3,800 | ≈ 9,300 |
| `ensemble_map`, 8 members | 4,000 | 4 s | ≈ 2,500 | ≈ 5,200 (memory) |
| `NUTS`, at most | 384,000 | ≈ 1 min | ≈ 370 | ≈ 950 |

The last two columns are the largest $N$ you can fit in that time. Times are for a 4-core, 16 GB machine without a GPU, in 64-bit numbers, and ≈ marks what we worked out from separate timings of the dense score and did not run. The stations column was measured, on one core and with compilation included. NUTS there took about 71,000 scores, far below its limit. VI takes one Monte Carlo sample per step here; the check above counts four samples for 1,500 steps, which is 4 times as many scores.

Then the inner schemes. We timed them on made-up binary labels at a fixed kernel, on a record that gets longer with $N$ (8 points per {term}`lengthscale <Lengthscale>`), because we need more points than we have stations; the exact row uses a Gaussian copy of the same record.

| Inner scheme, one score | Iterations | $N = 250$ | $N = 500$ | $N = 1{,}000$ | Against exact |
|:--|--:|--:|--:|--:|--:|
| **Exact**, `log_marginal` | none | 5 ms | 36 ms | 0.13 s | 1× |
| `LaplaceInference` | 5 | 23 ms | 0.14 s | 0.59 s | 5× |
| `GaussNewtonInference` | 5 | 24 ms | 0.12 s | 0.68 s | 5× |
| `QuasiNewtonInference` | 26 | 43 ms | 0.18 s | 0.68 s | 5× |
| `PosteriorLinearization` | 27 | 0.33 s | 1.9 s | 8.5 s | 67× |
| `ExpectationPropagation` | 27 | 0.38 s | 1.9 s | 8.9 s | 70× |
| `svgp_elbo`, 50 inducing points | none | 12 ms | 4 ms | 12 ms | 0.1× |

The two {term}`cavity <Cavity>` methods are the expensive ones, because they need every marginal variance at every iteration ([Step 14](#gp-moment-step-14)). So Laplace inside VI is about 5 times the price of a Gaussian record of the same size, and EP inside NUTS is out of reach beyond a small problem. The `svgp_elbo` times are too short to read a trend from. We have not timed `ConjugateVI` or a GPU, and joint NUTS with `gp_sample` only once ([Step 18](#gp-moment-step-18)).

**The ceiling.** One exact score with its gradient needs $7N^2$ numbers, so 16 GB holds about 14,600 points, but time runs out first: twice the time buys only 26 % more points. Past that, change the inner scheme to SVGP, or the form to [state space](#gp-state-space) if you have a time series, or to [precision](#gp-precision) if you have a large map.

**The floor.** It does not depend on how the GP is stored: a record shorter than about four lengthscales mostly repeats your prior, and beyond about sixteen the best single kernel will do. The stations sit far below the ceiling. They are close to the floor, since the map is about 1,000 km wide and the lengthscale is about 300 km. That is why the lengthscale stays uncertain (300 km, give or take 78), although the map itself hardly depends on it.

(gp-moment-contract)=
## The contract

The whole method can be written as one function. Here we open what that function calls: `GPPrior` and its three methods, which ship in pyrox. All three work at one fixed kernel, and the outer problem calls them many times.

- **Takes**: a kernel and $N$ inputs; the $N$ values, standardised; then a noise variance, or a likelihood and a site strategy
- **Gives**: a score in nats, and a mean and variance of the signal at each new input, in units of $s_y$
- **Needs**: room for an $N \times N$ matrix, and a likelihood that factorises over points
- **Promises**: the exact score and posterior for Gaussian noise (up to a jitter of 10⁻⁶), for any valid kernel, and a slope for every setting
- **Does not promise**: an exact score with sites, or that the sites converged: check `converged`
- **Costs**: one Cholesky factor per exact score, $O(N^3)$, and several per score with sites

:::{dropdown} Extra symbols in this code: the rest are under Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\mat{X}_*, N_*$ | new inputs, and how many | $\mathbb{R}^{N_* \times D}$, integer |
| $\gvect{\mu}_*, \gvect{\sigma}^2_*$ | mean and variance of the signal there | $\mathbb{R}^{N_*}, \mathbb{R}_{>0}^{N_*}$ |
| $\mat{K}_*, \mat{K}_{**}$ | the kernel on seen × new and new × new inputs | $\mathbb{R}^{N \times N_*}, \mathbb{R}^{N_* \times N_*}$ |
| $\gvect{\alpha}$ | the solved vector $\mat{C}_\theta^{-1} \vect{y}$ | $\mathbb{R}^{N}$ |
| $\mat{A}$ | $\mat{K}_\theta + \gmat{\Lambda}^{-1}$, the covariance with sites in place of noise | $\mathbb{R}^{N \times N}$ |
:::

:::{dropdown} Code: the contract: types, inputs, parameters, outputs, methods

```python
# Shapes: N points in the record; N_* new points; D input dimensions

# Types
# X ∈ ℝ^(N×D)
RecordInputs = Float[Array, "point dim"]
# y ∈ ℝ^N, measured values, counts or labels
RecordValues = Float[Array, "point"]
# X_* ∈ ℝ^(N_*×D)
NewInputs = Float[Array, "new dim"]
# σ²_n ∈ ℝ₊
NoiseVariance = Float[Array, ""]
# log p(y ∣ θ) ∈ ℝ
Score = Float[Array, ""]
# μ_* ∈ ℝ^N_*
ForecastMean = Float[Array, "new"]
# σ²_* ∈ ℝ₊^N_*
ForecastVariance = Float[Array, "new"]


# Input
# X
inputs: RecordInputs
# y ~ ∏_n p(y_n ∣ f_n, θ)
values: RecordValues
# X_*, on the same scale as X
new_inputs: NewInputs
# k_θ(x, x'),  θ ~ p(θ) once it has priors
kernel: px.Kernel
# σ²_n, for Gaussian noise only
noise_variance: NoiseVariance
# log p(y_n ∣ f_n), for anything else
likelihood: px.Likelihood


# Parameters
# how each N × N system is solved, an adverb
solver: gaussx_linalg.AbstractSolverStrategy = gaussx_linalg.DenseSolver()
# how the sites (λ_n, μ̃_n) are chosen, an adverb
strategy: px.LaplaceInference = px.LaplaceInference()
# today (pyrox-gp)
# f ∣ θ ~ 𝒩(0, K_θ), the noun phrase
gp_prior: px.GPPrior = px.GPPrior(kernel, inputs, solver=solver)


# Output
# log p(y ∣ θ), in nats
score: Score
# μ_* = 𝔼[f(X_*) ∣ y, θ]
mean: ForecastMean
# σ²_* = 𝕍[f(X_*) ∣ y, θ]
variance: ForecastVariance


# Function
# today (pyrox-gp)
# log p(y ∣ θ) = -½ yᵀ C_θ⁻¹ y - ½ log det C_θ - (N / 2) log 2π
log_marginal: Callable[
    # inputs: gp_prior, values, noise_variance
    [px.GPPrior, RecordValues, NoiseVariance],
    # output: log p(y ∣ θ)
    Score,
] = px.GPPrior.log_marginal
# today (pyrox-gp)
# p(f ∣ y, θ) ∝ 𝒩(y ∣ f, σ²_n I) 𝒩(f ∣ 0, K_θ)
condition: Callable[
    # inputs: gp_prior, values, noise_variance
    [px.GPPrior, RecordValues, NoiseVariance],
    # output: p(f ∣ y, θ), holding α = C_θ⁻¹ y
    px.ConditionedGP,
] = px.GPPrior.condition
# today (pyrox-gp)
# q(f) ∝ ∏_n 𝒩(μ̃_n ∣ f_n, λ_n⁻¹) 𝒩(f ∣ 0, K_θ)  ≈ p(f ∣ y, θ)
condition_nongauss: Callable[
    # inputs: gp_prior, likelihood, values; parameter: strategy
    ...,
    # output: q(f), holding the sites and log q(y ∣ θ)
    px.ConditionedNonGaussGP,
] = px.GPPrior.condition_nongauss


# Use
# today (pyrox-gp)
# (k_θ, X, y, σ²_n) → log p(y ∣ θ)
score: Score = gp_prior.log_marginal(values, noise_variance)
# today (pyrox-gp)
# (k_θ, X, y, σ²_n) → p(f ∣ y, θ)
gp_post: px.ConditionedGP = gp_prior.condition(values, noise_variance)
# today (pyrox-gp)
# X_* → (μ_*, σ²_*)
mean, variance = gp_post.predict(new_inputs)
```
:::

:::{dropdown} Code: calling it, on mean highs and then on rain or no rain

```python
import jax.numpy as jnp
import pyrox_gp as px

# Shapes: N = 145 stations; D = 3 (east, north, height); N_* = 7,851 map cells

# today (pyrox-gp)
# k_plane(x, x') = σ²_p xᵀx' + b: a tilted plane
plane = px.Linear(init_variance=0.9, init_bias=1.2)
# today (pyrox-gp)
# k_map(r) = σ² (1 + √5 r/ℓ + 5r²/3ℓ²) exp(-√5 r/ℓ),  r = ‖x - x'‖
bumps = px.Matern(nu=2.5, init_variance=0.8, init_lengthscale=3.0)
# k_θ = k_plane + k_map,  θ fixed
kernel = plane + bumps
# today (pyrox-gp)
# f ∣ θ ~ 𝒩(0, K_θ)
gp_prior = px.GPPrior(kernel, inputs)

# --- Gaussian noise: exact ---
# σ²_n
# → ()
noise_variance = jnp.asarray(0.023)
# today (pyrox-gp)
# log p(y ∣ θ) = log 𝒩(y ∣ 0, K_θ + σ²_n I)
# → ()
score = gp_prior.log_marginal(values, noise_variance)
# today (pyrox-gp)
# μ_* = K_*ᵀ C_θ⁻¹ y,  σ²_* = diag(K_** - K_*ᵀ C_θ⁻¹ K_*)
# → (N_*,), (N_*,)
mean, variance = gp_prior.condition(values, noise_variance).predict(new_inputs)

# --- labels: the same prior, through Gaussian sites ---
# today (pyrox-gp)
# q(f) ∝ ∏_n 𝒩(μ̃_n ∣ f_n, λ_n⁻¹) 𝒩(f ∣ 0, K_θ)
label_post = gp_prior.condition_nongauss(
    px.BernoulliLikelihood(), labels, strategy=px.LaplaceInference()
)
# log q(y ∣ θ)
# → ()
label_score = label_post.log_marginal_approx
# today (pyrox-gp)
# μ_* = K_*ᵀ A⁻¹ μ̃,  σ²_* = diag(K_** - K_*ᵀ A⁻¹ K_*)
# → (N_*,), (N_*,)
label_mean, label_variance = label_post.predict(new_inputs)
```
:::

Between the two halves of the second block, only the method and its likelihood change; the prior is the same object. On the 145 stations with a rain reading, the exact score of their mean highs is 9.25 nats, and Laplace scores rain or no rain at −70.86 nats after 7 Newton steps.

(gp-moment-pieces)=
## The pieces

The whole method fits in one sentence. We write the GP as the full covariance of the stations, integrate out the signal (exactly, through Gaussian sites or by sampling), and average over the plausible kernels, drawn by VI or by NUTS. Here it is one kind of word at a time, and [every piece is in one table](#gp-moment-every-piece) below.

### The nouns

**The stations** are $\mat{X}$ and $\vect{y}$: where each of the $N$ points is, and what it measured. **The kernel** $k_\theta$, such as `Matern`, comes with a prior on its settings $\gvect{\theta}$. **The covariance** $\mat{C}_\theta \in \mathbb{R}^{N \times N}$ is what this form stores in full. **The likelihood** says how a measurement scatters around the signal, for example `GaussianLikelihood` or `BernoulliLikelihood`.

### The verbs

**Score** a kernel against the measurements with `log_marginal`, **condition** the GP on the data, **predict** at new inputs, and **average** the predictions over the kernels.

### The adverbs

**How the signal is handled** (the inner problem). It is exact for Gaussian noise. Otherwise it goes through sites chosen by `LaplaceInference`, `GaussNewtonInference`, `QuasiNewtonInference`, `PosteriorLinearization` or `ExpectationPropagation`, or it is sampled with `gp_sample`, or compressed with `svgp_factor`.

**How the kernels are drawn** (the outer problem). `NUTS` samples them, `AutoNormal` and `AutoMultivariateNormal` fit a Gaussian, and `ensemble_map` collects several best fits. ML-II and `AutoDelta` keep only one kernel, so they drop the average and are not a true swap.

### The noun phrases

**`GPPrior`** is a kernel tied to the inputs. Conditioning turns it into a **`ConditionedGP`**, or into a **`ConditionedNonGaussGP`** when the likelihood is not Gaussian. **`SparseGPPrior`** is the version with inducing points, in [Part 4](#gp-moment-joint).

(gp-moment-every-piece)=
## Every piece in one table

A piece marked floor is simple enough to stop at, and one marked opens could get a page of its own.

:::{dropdown} Table: 24 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `Linear`, `Matern`, `RBF`, `Periodic` | ⓪ structure | classes (Module) | [Step 1](#gp-moment-step-1) | opens |
| `GaussianLikelihood`, `BernoulliLikelihood`, `PoissonLikelihood`, `StudentTLikelihood`, `DistLikelihood` | ⓪ structure | classes (Module) | [Step 2](#gp-moment-step-2), [21](#gp-moment-step-21) | floor |
| `WhitenedGuide`, `FullRankGuide`, `MeanFieldGuide`, `DeltaGuide`, `NaturalGuide` | ⓪ structure | classes, hold q(u) | [Step 19](#gp-moment-step-19), [20](#gp-moment-step-20) | floor |
| `GPPrior.log_marginal` | ① primitive | method | [Step 3](#gp-moment-step-3) | opens |
| `gp_factor`, `gp_laplace_factor` | ① primitive | functions, add a score to a NumPyro model | [Step 4](#gp-moment-step-4), [17](#gp-moment-step-17) | floor |
| `ConditionedGP.predict` | ① primitive | method | [Step 10](#gp-moment-step-10) | floor |
| `ConditionedNonGaussGP.predict` | ① primitive | method | [Step 11](#gp-moment-step-11) | floor |
| `AutoDelta`, `AutoNormal`, `AutoMultivariateNormal` | ② strategy | classes (NumPyro) | [Step 5](#gp-moment-step-5), [8](#gp-moment-step-8) | floor |
| `ensemble_map` | ② strategy | function | [Step 6](#gp-moment-step-6) | opens |
| `NUTS` | ② strategy | class (NumPyro) | [Step 7](#gp-moment-step-7) | opens |
| `LaplaceInference`, `GaussNewtonInference`, `QuasiNewtonInference` | ② strategy | classes (Module) | [Step 12](#gp-moment-step-12), [13](#gp-moment-step-12) | opens |
| `PosteriorLinearization`, `ExpectationPropagation` | ② strategy | classes (Module) | [Step 15](#gp-moment-step-15), [16](#gp-moment-step-15) | opens |
| `gp_sample` | ② strategy | function | [Step 18](#gp-moment-step-18) | opens |
| `svgp_factor`, `svgp_elbo` | ② strategy | functions | [Step 19](#gp-moment-step-19) | opens |
| `ConjugateVI` | ② strategy | class | [Step 20](#gp-moment-step-20) | opens |
| `GaussHermiteIntegrator` | ② strategy | class (gaussx) | [Step 19](#gp-moment-step-19), [20](#gp-moment-step-20) | floor |
| `DenseSolver` | ② strategy | class (gaussx) | [Step 3](#gp-moment-step-3) | floor |
| `matfree_solver` | ② strategy | function, builds a solver | [When it breaks](#gp-moment-which) | opens |
| `GPPrior` | ③ model | class (Module) | [Step 1](#gp-moment-step-1) | floor |
| `SparseGPPrior` | ③ model | class (Module) | [Step 19](#gp-moment-step-19) | floor |
| `ConditionedGP`, `ConditionedNonGaussGP` | ③ model | classes (Module) | [Step 10](#gp-moment-step-10), [11](#gp-moment-step-11) | floor |
| `GPPrior.condition`, `GPPrior.condition_nongauss` | setup | methods | [Step 10](#gp-moment-step-10), [11](#gp-moment-step-11) | floor |
| `call_contexts` | setup | function | [Step 1](#gp-moment-step-1) | floor |
| `fully_bayesian_forecast` | ④ algorithm | function you write | [Step 4](#gp-moment-step-4), [8](#gp-moment-step-8), [10](#gp-moment-step-10) | opens |
:::

## How it was run

Every snippet was run against pyrox `main` (66bbfc9) on the station data. Imports assumed throughout: `jax`, `jax.numpy as jnp`, `jax.random as jr`, `optax`, `numpyro`, `numpyro.distributions as dist`, `numpyro.handlers as handlers`, `numpyro.infer` (`MCMC`, `NUTS`, `SVI`, `Trace_ELBO`, `init_to_median`), its autoguides, and `pyrox_gp as px`. The inner-scheme timings are from the same commit, and the outer-scheme budget comes from separate timings of the dense score (caef152).
