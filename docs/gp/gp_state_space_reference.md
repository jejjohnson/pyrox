---
title: "State-space form: words, symbols, checks and costs"
subtitle: "Fully Bayesian Gaussian processes · state-space form"
short_title: "Reference"
description: "The reference page of the state-space walkthrough: glossary, symbols, when each assumption breaks, unit and number checks, the time and memory budget, the pyrox-ssm contract, and every piece with the step that uses it."
label: "gp-state-space-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "state-space form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  RQ: Rational quadratic
  SE: Squared exponential
  SDE: Stochastic differential equation
---

+++ {"part": "abstract"}

Everything the four parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-state-space-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there. The words that all four forms share, such as {term}`mean-field <Mean-field>` or {term}`cavity <Cavity>`, are in [the moment form's list](#gp-moment-glossary).

:::{glossary}
State
: The short note that the filter carries from one time to the next, $\vect{z}$, with $d$ numbers. The signal is a fixed combination of them, $f = \mat{H}\vect{z}$.

Linear SDE
: A linear system driven by white noise. Its output, once it has settled, is a GP, and its matrices fix the kernel.

Rational spectrum
: A spectral density that is a ratio of polynomials in $\omega^2$. Only such a kernel has a state of finite size.

Kalman filter
: One pass forwards through the record that predicts each reading from the ones before it, and corrects the state with it.

Smoother
: A second pass, backwards, after which the state at each time also knows the readings that came later. Here it is the Rauch-Tung-Striebel one.

Innovation
: The part of a reading that the prediction did not expect, $v_k$. A whitened innovation of the prior, $\gvect{\varepsilon}_k$, is the fresh randomness that enters the state at one step.

Pseudo-observation
: The mean of a site, $\tilde{y}_k$, which the filter treats as a noisy reading with variance $\lambda_k^{-1}$.

Inducing time
: One of the few times $\mat{Z}$ whose function values stand in for the whole path.
:::

(gp-state-space-symbols)=
## Symbols

Let's fix some notation. $k = 1, \dots, N$ indexes observation times (sorted), $j = 1, \dots, J$ {term}`hyperparameters <Hyperparameters>` and $d$ is the {term}`state <State>` dimension. Outputs are standardised, so $y$ is in units of $s_y$, and time is in years. The transport stays in Sv, the station in °C and the rain in log-odds, and their time is in days.

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{t}$, $\vect{y}$ | observation times, outputs | $\mathbb{R}^{N}$ | yr or day, $s_y$ |
| $\vect{z}(t)$, $f(t) = \mat{H}\vect{z}(t)$ | state, latent function | $\mathbb{R}^{d}$, $\mathbb{R}$ | mixed, $s_y$ |
| $\mat{F}_\theta$, $\mat{L}$, $q_c$ | drift, noise loading, white-noise spectral density | $\mathbb{R}^{d \times d}$, $\mathbb{R}^{d \times 1}$, $\mathbb{R}_{>0}$ | yr⁻¹, —, mixed |
| $\mat{P}_\infty$ | stationary state covariance | $\mathbb{R}^{d \times d}$ | mixed |
| $\mat{A}_k$, $\mat{Q}_k$ | transition, process noise over $\Delta_k = t_{k+1} - t_k$ | $\mathbb{R}^{d \times d}$ | —, mixed |
| $\bar{\vect{z}}_k$, $\bar{\mat{P}}_k$ | predicted state mean, covariance | $\mathbb{R}^{d}$, $\mathbb{R}^{d \times d}$ | mixed |
| $\vect{m}_k$, $\mat{P}_k$ | filtered (or smoothed) state mean, covariance | $\mathbb{R}^{d}$, $\mathbb{R}^{d \times d}$ | mixed |
| $v_k$, $S_k$ | innovation, its variance | $\mathbb{R}$, $\mathbb{R}_{>0}$ | $s_y$, $s_y^2$ |
| $\gvect{\theta}$, $\gvect{\psi} = \log \gvect{\theta}$ | hyperparameters, unconstrained | $\mathbb{R}_{>0}^{J}$, $\mathbb{R}^{J}$ | mixed, — |
| $\lambda_k$, $\tilde{y}_k$ | site precision, site pseudo-observation | $\mathbb{R}_{>0}$, $\mathbb{R}$ | $s_y^{-2}$, $s_y$ |
| $\gvect{\varepsilon}_k$ | whitened innovation of the prior | $\mathbb{R}^{d}$ | — |

(gp-state-space-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-state-space-a1) Gaussian likelihood | counts, outliers, labels | [Part 3](#gp-state-space-sites) and [Part 4](#gp-state-space-joint) |
| [A2](#gp-state-space-a2) log-space priors | a period that can wander; flat directions | a tight prior on the period; PC priors |
| [A3](#gp-state-space-a3) rational spectrum | SE or RQ kernels kept exactly | the moment form; or a larger Taylor/Padé state |
| [A4](#gp-state-space-a4) Gaussian in log space | multimodal period, variance–lengthscale ridges | NUTS, ensembles |
| [A5](#gp-state-space-a5) factorised likelihood | coupled observations | augmented state; joint NUTS |
| [A6](#gp-state-space-a6) inducing summary | structure between inducing times | the exact Markov GP |
| (all) one ordered axis | space and time together | one state per place, or the precision form |

(gp-state-space-check)=
## Check

### Units: the filter's evidence is a sum of dimensionless terms

- $\mat{F}_\theta \Delta_k$: yr⁻¹ · yr = dimensionless, so $\mat{A}_k = e^{\mat{F}_\theta \Delta_k}$ is too
- $\mat{Q}_k = \mat{P}_\infty - \mat{A}_k \mat{P}_\infty \mat{A}_k^\top$: same units as $\mat{P}_\infty$ ($s_y^2$ for the $f$ entry)
- $S_k = \mat{H}\bar{\mat{P}}_k\mat{H}^\top + \sigma_n^2$: $s_y^2$
- $v_k^2 / S_k$: $s_y^2$ / $s_y^2$ = dimensionless
- $\sum_k \log S_k$ vs $\log \det \mat{C}_\theta$: both log of $s_y^{2N}$: the same constant ✓

### Numbers: The Florida Current, CO₂ (545 train, 187 test months) and the two weather records, pyrox main (66bbfc9)

- Transport, $\log p(\vect{y} \mid \hat{\gvect{\theta}})$ at the saved settings, here and in the earlier fit: −20,575.01 both ✓
- State dimension: transport, CO₂, rain, station: 9, 20, 7, 3
- Transport, quick {term}`lengthscale <Lengthscale>`: window by NUTS / whole record by {term}`full-rank <Full-rank>` VI: 4.0 / 3.0 days
- CO₂ {term}`ML-II <ML-II>`: time, $\log p(\vect{y} \mid \hat{\gvect{\theta}})$: 3 min, 1455.7
- CO₂ ML-II test RMSE / NLPD: 2.37 ppm / 1.93
- CO₂ VI predictive RMSE: {term}`mean-field <Mean-field>` / full-rank: 2.82 / 3.54 ppm
- Rain in 2009 and 2010, full-rank VI on the Laplace {term}`evidence <Marginal likelihood>` / joint NUTS: 4.7 min / 6.5 min
- Rain, 30 years, Laplace $\log \tilde{Z}$, here and in the earlier fit: −4,312.34 both ✓
- CO₂, the four parts of the state plus the residual: add up to the record, residual SD 0.06 ppm ✓

Lastly, the limits behave. With $\Delta_k \to 0$, $\mat{A}_k \to \mat{I}$ and $\mat{Q}_k \to \mat{0}$, so two readings at the same time are two noisy looks at one state. With $\Delta_k \to \infty$, $\mat{A}_k \to \mat{0}$ and $\mat{Q}_k \to \mat{P}_\infty$, so the state forgets and the prediction reverts to the stationary prior, which is the extrapolation behaviour we see beyond about one trend lengthscale. With $\sigma_n \to 0$, $S_k \to \mat{H}\bar{\mat{P}}_k\mat{H}^\top$, and the filter interpolates the data.

(gp-state-space-budget)=
## The budget

The unit of work is **one score with its gradient**. The total is then a product: how many scores the outer scheme asks for, times what the inner scheme charges for one. On CO₂, with 20 numbers in the state and 545 months, one score takes 87 ms on one core. On the transport, with 9 numbers and 14,899 days, it takes 0.3 s, and 45 ms on the window of 1,096 days. First the outer schemes:

| Outer scheme | Scores | CO₂ record | Transport | 1 hour | 12 hours |
|:--|--:|--:|--:|--:|--:|
| **ML-II** | 2,000 | 3 min | ≈ 10 min | ≈ 11,000 | ≈ 120,000 (memory) |
| `AutoNormal`, `AutoMultivariateNormal` | 2,000 | 3 to 4 min | ≈ 10 min | ≈ 11,000 | ≈ 120,000 (memory) |
| `ensemble_map`, 8 members | 16,000 | ≈ 23 min | ≈ 80 min | ≈ 1,400 | ≈ 15,000 (memory) |
| `NUTS`, at most | 384,000 | ≈ 9 h | ≈ 32 h | ≈ 60 | ≈ 700 |

The last two columns are the most months you can fit in that time, with the CO₂ kernel. The transport did well with half the steps, so its VI fits took 5 minutes, and NUTS on its window needed 13,900 scores and not 384,000. Times are for one core in 64-bit numbers, and ≈ marks what we worked out from the time of one score, which grows in proportion to $N$. The memory limit is for a 16 GB machine.

Then the inner schemes, at a fixed kernel. We timed them on made-up yes or no labels, because we need series of several lengths, with one Matérn-3/2 (so $d = 2$). The exact row uses Gaussian values on the same days.

| Inner scheme, one score | Iterations | $N = 500$ | $N = 2{,}000$ | $N = 8{,}000$ | Against exact |
|:--|--:|--:|--:|--:|--:|
| **Exact**, `log_marginal` | none | 8 ms | 20 ms | 61 ms | 1× |
| `LaplaceMarkovInference` | 7 | 0.25 s | 0.36 s | 1.4 s | 24× |
| `GaussNewtonMarkovInference` | 7 | 0.13 s | 0.37 s | 2.0 s | 32× |
| `PosteriorLinearizationMarkov` | 30, the cap | 0.21 s | 0.98 s | 4.1 s | 67× |
| `ExpectationPropagationMarkov` | 24 | 0.22 s | 0.67 s | 3.4 s | 55× |

The last column is for $N = 8{,}000$. Every row grows roughly in proportion to $N$, which is the point of this form: in the [moment form](#gp-moment-budget), twice the points cost eight times as much. The step from an exact score to sites is a bigger jump here than there (24 times against 5), because each site update is a pass forwards and a pass backwards, and the gradient has to solve for how the sites move. Joint NUTS avoids the sites: on two years of rain it was done in 6.5 minutes, while NUTS on the Laplace evidence had not finished after half an hour.

**The ceiling.** It is set by memory at about 120,000 months for the CO₂ kernel. The size of the state matters more than the length of the record: a kernel with $d = 2$ has a score about ten times cheaper than the one with $d = 20$. So keep the products of kernels small, and look at `SparseMarkovGPPrior` for a longer series.

**The floor.** Below about a thousand points, the dense score of the moment form is just as fast, and it takes any kernel. The CO₂ record has 545, so there the filter does not save time, and what it gives us is the split into parts. The transport is the case it is made for: 27 times more points than CO₂ for less than four times the price, where the dense matrix alone would take 1.5 GB. The other floor is the same for every form: a record shorter than about four lengthscales mostly repeats your prior, and the CO₂ trend sits below it, with a lengthscale of 78 years or more against 45 years of data.

(gp-state-space-contract)=
## The contract

The whole method can be written as one function. Here we open what that function calls: `MarkovGPPrior` and its three methods, which ship in pyrox. All three work at one fixed kernel, and the outer problem calls them many times. The methods have the same names as in the moment form, so only the kernel and the prior change.

- **Takes**: a kernel written as an {term}`SDE <Linear SDE>`, and $N$ times in order; the $N$ values, and which of them were measured; then a noise variance, or a likelihood and a site strategy
- **Gives**: a score in nats, and a mean and variance of the signal at each new time, in units of $s_y$
- **Needs**: one ordered axis, a kernel with a finite state, and a likelihood that factorises over time
- **Promises**: the exact score and posterior of that Markov kernel for Gaussian noise, with gaps and uneven steps allowed, and a slope for every setting
- **Does not promise**: every kernel you might ask for: a squared exponential has to be swapped for a Matérn first. With sites, the score is not exact and may not have converged: check `converged`
- **Costs**: one pass over the record per exact score, $O(N d^3)$, and several per score with sites

:::{dropdown} Extra symbols in this code: the rest are under Symbols

| Symbol | Meaning | Shape |
|:--|:--|:--|
| $\vect{t}_*, N_*$ | new times, and how many | $\mathbb{R}^{N_*}$, integer |
| $\gvect{\mu}_*, \gvect{\sigma}^2_*$ | mean and variance of the signal there | $\mathbb{R}^{N_*}, \mathbb{R}_{>0}^{N_*}$ |
| $\vect{m}_*, \mat{P}_*$ | smoothed state at a new time: mean, covariance | $\mathbb{R}^{d}, \mathbb{R}^{d \times d}$ |
:::

:::{dropdown} Code: the contract: types, inputs, parameters, outputs, methods

```python
# Shapes: N times in the record; N_* new times; d numbers in the state

# Types
# t ∈ ℝ^N, sorted
RecordTimes = Float[Array, "time"]
# y ∈ ℝ^N, measured values, counts or labels
RecordValues = Float[Array, "time"]
# which days have a value, {0, 1}^N
Measured = Bool[Array, "time"]
# t_* ∈ ℝ^N_*
NewTimes = Float[Array, "new"]
# σ²_n ∈ ℝ₊
NoiseVariance = Float[Array, ""]
# log p(y ∣ θ) ∈ ℝ
Score = Float[Array, ""]
# μ_* ∈ ℝ^N_*
ForecastMean = Float[Array, "new"]
# σ²_* ∈ ℝ₊^N_*
ForecastVariance = Float[Array, "new"]


# Input
# t_1 ≤ … ≤ t_N
times: RecordTimes
# y ~ ∏_k p(y_k ∣ H z_k, θ)
values: RecordValues
# False where nothing was measured: predicted, not scored
measured: Measured
# t_*, on the same clock as t
new_times: NewTimes
# dz = F_θ z dt + L dβ,  f = H z
sde_kernel: ssm.MaternSDE | ssm.SumSDE | ssm.QuasiPeriodicSDE
# σ²_n, for Gaussian noise only
noise_variance: NoiseVariance
# log p(y_k ∣ f_k), for anything else
likelihood: px.Likelihood


# Parameters
# how the sites (λ_k, ỹ_k) are chosen, an adverb
strategy: ssm.LaplaceMarkovInference = ssm.LaplaceMarkovInference()
# today (pyrox-ssm)
# z_{k+1} = A_k z_k + q_k,  q_k ~ 𝒩(0, Q_k), the noun phrase
markov_prior: ssm.MarkovGPPrior = ssm.MarkovGPPrior(sde_kernel, times)


# Output
# log p(y ∣ θ), in nats
score: Score
# μ_* = 𝔼[f(t_*) ∣ y, θ]
mean: ForecastMean
# σ²_* = 𝕍[f(t_*) ∣ y, θ]
variance: ForecastVariance


# Function
# today (pyrox-ssm)
# log p(y ∣ θ) = ∑_k log 𝒩(y_k ∣ H z̄_k, S_k)
log_marginal: Callable[
    # inputs: markov_prior, values, noise_variance; keyword: mask
    [ssm.MarkovGPPrior, RecordValues, NoiseVariance],
    # output: log p(y ∣ θ)
    Score,
] = ssm.MarkovGPPrior.log_marginal
# today (pyrox-ssm)
# p(z ∣ y, θ) ∝ p(z ∣ θ) ∏_k 𝒩(y_k ∣ H z_k, σ²_n)
condition: Callable[
    # inputs: markov_prior, values, noise_variance; keyword: mask
    [ssm.MarkovGPPrior, RecordValues, NoiseVariance],
    # output: p(z ∣ y, θ), holding the smoothed states
    ssm.ConditionedMarkovGP,
] = ssm.MarkovGPPrior.condition
# today (pyrox-ssm)
# q(z) ∝ p(z ∣ θ) ∏_k 𝒩(ỹ_k ∣ H z_k, λ_k⁻¹)  ≈ p(z ∣ y, θ)
condition_nongauss: Callable[
    # inputs: markov_prior, likelihood, values; keywords: strategy, mask
    ...,
    # output: q(z), holding the sites and log q(y ∣ θ)
    ssm.ConditionedNonGaussMarkovGP,
] = ssm.MarkovGPPrior.condition_nongauss


# Use
# today (pyrox-ssm)
# (F_θ, t, y, σ²_n) → log p(y ∣ θ)
score: Score = markov_prior.log_marginal(
    values, noise_variance, mask=measured
)
# today (pyrox-ssm)
# (F_θ, t, y, σ²_n) → p(z ∣ y, θ)
markov_post: ssm.ConditionedMarkovGP = markov_prior.condition(
    values, noise_variance, mask=measured
)
# today (pyrox-ssm)
# t_* → (μ_*, σ²_*)
mean, variance = markov_post.predict(new_times)
```
:::

:::{dropdown} Code: calling it, on the transport and then on rain or no rain

```python
import jax.numpy as jnp
import pyrox_gp as px
import pyrox_ssm as ssm

# Shapes: N = 14,899 days of transport, 10,958 of rain; N_* = 7 new days
# today (pyrox-ssm)
# yearly wave with σ = 1.1 Sv: a constant and 2 harmonics
season = ssm.PeriodicSDE(1.2, 0.9, 365.25, n_harmonics=2)
# today (pyrox-ssm)
# k = Matérn-3/2 (2.6 Sv, 3 days) + Matérn-1/2 (1.9 Sv, 87 days) + yearly wave
sde_kernel = ssm.SumSDE(
    (ssm.MaternSDE(6.7, 3.0, order=1), ssm.MaternSDE(3.6, 87.0, order=0), season)
)
# today (pyrox-ssm)
# z_{k+1} = A_k z_k + q_k,  q_k ~ 𝒩(0, Q_k), around a mean of 31.7 Sv
markov_prior = ssm.MarkovGPPrior(sde_kernel, times, mean_fn=lambda t: 0.0 * t + 31.7)

# --- Gaussian noise: exact ---
# σ²_n, in Sv²
# → ()
noise_variance = jnp.asarray(0.015**2)
# today (pyrox-ssm)
# log p(y ∣ θ) = ∑_k log 𝒩(y_k ∣ H z̄_k, S_k), over the measured days
# → ()
score = markov_prior.log_marginal(values, noise_variance, mask=measured)
# today (pyrox-ssm)
# μ_* = H m_*,  σ²_* = H P_* Hᵀ
# → (N_*,), (N_*,)
markov_post = markov_prior.condition(values, noise_variance, mask=measured)
mean, variance = markov_post.predict(new_times)

# --- rain or no rain: another kernel, through Gaussian sites ---
# today (pyrox-ssm)
# k = Matérn-1/2 (spells of 5 days) + yearly wave, in log-odds
rain_kernel = ssm.SumSDE(
    (
        ssm.MaternSDE(2.9, 5.0, order=0),
        ssm.PeriodicSDE(0.72, 0.31, 365.25, n_harmonics=2),
    )
)
# today (pyrox-ssm)
rain_model = ssm.MarkovGPPrior(rain_kernel, rain_day, mean_fn=lambda t: 0.0 * t - 2.5)
# today (pyrox-ssm)
# q(z) ∝ p(z ∣ θ) ∏_k 𝒩(ỹ_k ∣ H z_k, λ_k⁻¹)
rain_post = rain_model.condition_nongauss(
    px.BernoulliLikelihood(),
    rained,
    strategy=ssm.LaplaceMarkovInference(),
    mask=rain_measured,
)
# today (pyrox-ssm)
# log q(y ∣ θ)
# → ()
rain_score = rain_post.log_marginal_approx
```
:::

Between the two halves of the second block, only the method and its likelihood change; the prior is the same object. At these rounded settings, the score of the 40 years of transport is −20,575.0 nats, and Laplace scores the 30 years of rain at −4,312.4 nats after 8 smoother passes.

(gp-state-space-pieces)=
## The pieces

The whole method fits in one sentence. We write the GP as a short state carried along the record, filter out the signal exactly, through Gaussian sites or by sampling, and average over the plausible kernels, drawn by VI or by NUTS. Here it is one kind of word at a time, and [every piece is in one table](#gp-state-space-every-piece) below.

### The nouns

**The record** is $\vect{t}$ and $\vect{y}$: $N$ times in order, and what was measured at each. **The state** $\vect{z}$ is the short note the filter carries, with $d$ numbers. **The kernel** is written as an SDE that moves the state, such as `MaternSDE` or `PeriodicSDE`, and comes with a prior on its settings $\gvect{\theta}$. **The likelihood** says how a measurement scatters around the signal, for example `BernoulliLikelihood` or `StudentTLikelihood`.

### The verbs

**Score** a kernel against the record with `log_marginal`, which is one pass of the Kalman filter. **Condition** the state on the whole record, which adds a pass backwards. **Predict** at new times, and **average** the predictions over the kernels.

### The adverbs

**How the signal is handled** (the inner problem). It is exact for Gaussian noise. Otherwise it goes through sites chosen by `LaplaceMarkovInference`, `GaussNewtonMarkovInference`, `PosteriorLinearizationMarkov` or `ExpectationPropagationMarkov`, or it is sampled with `markov_gp_innovations_sample`, or compressed with `sparse_markov_factor`.

**How the kernels are drawn** (the outer problem). `NUTS` samples them, `AutoNormal` and `AutoMultivariateNormal` fit a Gaussian, and `ensemble_map` collects several best fits. ML-II keeps only one kernel, so it drops the average and is not a true swap.

### The noun phrases

**`MarkovGPPrior`** is an SDE kernel tied to the times. Conditioning turns it into a **`ConditionedMarkovGP`**, or into a **`ConditionedNonGaussMarkovGP`** when the likelihood is not Gaussian. **`SparseMarkovGPPrior`** is the version with inducing times, in [Part 4](#gp-state-space-joint).

(gp-state-space-every-piece)=
## Every piece in one table

A piece marked floor is simple enough to stop at, and one marked opens could get a page of its own.

:::{dropdown} Table: 20 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `MaternSDE`, `PeriodicSDE` | ⓪ structure | classes (Module) | [Step 1](#gp-state-space-step-1), [3](#gp-state-space-step-3) | floor |
| `SumSDE`, `ProductSDE`, `QuasiPeriodicSDE` | ⓪ structure | classes (Module) | [Step 3](#gp-state-space-step-3) | floor |
| `BernoulliLikelihood`, `StudentTLikelihood`, `DistLikelihood` | ⓪ structure | classes (Module) | [Step 4](#gp-state-space-step-4) | floor |
| `WhitenedGuide` | ⓪ structure | class, holds q(u) | [Step 17](#gp-state-space-step-17) | floor |
| `MarkovGPPrior.log_marginal` | ① primitive | method | [Step 5](#gp-state-space-step-5) | opens |
| `markov_gp_factor`, `markov_laplace_factor` | ① primitive | functions, add a score to a NumPyro model | [Step 5](#gp-state-space-step-5), [15](#gp-state-space-step-15) | floor |
| `ConditionedMarkovGP.predict`, `ConditionedNonGaussMarkovGP.predict` | ① primitive | methods | [Step 11](#gp-state-space-step-11), [12](#gp-state-space-step-12) | floor |
| `AutoNormal`, `AutoMultivariateNormal` | ② strategy | classes (NumPyro) | [Step 10](#gp-state-space-step-10) | floor |
| `ensemble_map` | ② strategy | function | [Step 8](#gp-state-space-step-8) | opens |
| `NUTS` | ② strategy | class (NumPyro) | [Step 9](#gp-state-space-step-9) | opens |
| `LaplaceMarkovInference`, `GaussNewtonMarkovInference` | ② strategy | classes (Module) | [Step 13](#gp-state-space-step-13) | opens |
| `PosteriorLinearizationMarkov`, `ExpectationPropagationMarkov` | ② strategy | classes (Module) | [Step 14](#gp-state-space-step-13) | opens |
| `markov_gp_innovations_sample` | ② strategy | function | [Step 16](#gp-state-space-step-16) | opens |
| `sparse_markov_factor` | ② strategy | function | [Step 17](#gp-state-space-step-17) | opens |
| `GaussHermiteIntegrator` | ② strategy | class (gaussx) | [Step 17](#gp-state-space-step-17) | floor |
| `MarkovGPPrior` | ③ model | class (Module) | [Step 2](#gp-state-space-step-2) | floor |
| `SparseMarkovGPPrior` | ③ model | class (Module) | [Step 17](#gp-state-space-step-17) | floor |
| `ConditionedMarkovGP`, `ConditionedNonGaussMarkovGP` | ③ model | classes (Module) | [Step 11](#gp-state-space-step-11), [12](#gp-state-space-step-12) | floor |
| `MarkovGPPrior.condition`, `MarkovGPPrior.condition_nongauss` | setup | methods | [Step 7](#gp-state-space-step-7), [12](#gp-state-space-step-12) | floor |
| `fully_bayesian_forecast` | ④ algorithm | function you write | [Step 5](#gp-state-space-step-5), [10](#gp-state-space-step-10), [11](#gp-state-space-step-11) | opens |
:::

## How it was run

Every snippet was run against pyrox `main` (66bbfc9) on the four records; numbers are from those runs (float64), and timings are from one core of a shared 4-core machine unless the text says otherwise. Imports assumed throughout: `jax`, `jax.numpy as jnp`, `jax.random as jr`, `optax`, `numpyro`, `numpyro.distributions as dist`, `numpyro.infer` (`MCMC`, `NUTS`, `SVI`, `Trace_ELBO`, `init_to_value`), its autoguides, `gaussx_infer`, `pyrox_gp as px`, and from `pyrox_ssm` the names in each snippet.
