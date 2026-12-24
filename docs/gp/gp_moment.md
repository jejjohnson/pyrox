---
title: "1 · Moment form: the data and the model"
subtitle: "Fully Bayesian Gaussian processes · moment form"
short_title: "Moment form"
description: "The start of a five-page walkthrough of fully Bayesian Gaussian-process regression with the dense covariance: 149 weather stations in Spain, the three-level model in pyrox, and a map of every inference scheme."
label: "gp-moment"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "moment form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  HMC: Hamiltonian Monte Carlo
  VI: Variational inference
  SVGP: Sparse variational Gaussian process
  SVI: Stochastic variational inference
  EP: Expectation propagation
  GEV: Generalised extreme value distribution
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  CVI: Conjugate-computation variational inference
---

+++ {"part": "abstract"}

We go through the maths behind @lalchand2019, and then widen it to every inference scheme in pyrox-gp: averaging a map over the plausible kernels instead of trusting the best one. The running example is 149 weather stations in Spain, and every snippet was run on them.
[Part 1](#gp-moment) has the data and the model, [Part 2](#gp-moment-gaussian) the Gaussian case, [Part 3](#gp-moment-sites) the other likelihoods, [Part 4](#gp-moment-joint) puts the two together, and [the reference](#gp-moment-reference) has the words, symbols, checks and costs.

+++

(gp-moment-problem)=
## The problem

A GP's behaviour away from the data is set almost entirely by its {term}`hyperparameters <Hyperparameters>`: a long {term}`lengthscale <Lengthscale>` carries what a station saw hundreds of kilometres into a gap, a short one forgets it after a few tens. With a few hundred points the {term}`marginal likelihood <Marginal likelihood>` can be fairly flat along some directions, and even multimodal, so the single {term}`ML-II <ML-II>` optimum can be a poor summary. @lalchand2019 ask whether averaging over the hyperparameter posterior gives better test RMSE and NLPD, and whether cheap VI gets close to HMC. The wider question here is what changes when the likelihood is not Gaussian, which is where most of pyrox-gp's inference code lives.

### Running example: 149 weather stations in Spain, measured four ways

We keep the same stations and the same kernel on all of these pages, and only change what is measured. So whatever changes from one part to the next comes from the likelihood. We want a map of the whole country, and each station only tells us about its own spot.

::::{figure}
:label: fig-gp-moment-data

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "figure": "sp-data",
  "alt": "Four maps of Spain with one dot per station: mean daytime high, rain on 25 April 2017, days of heavy rain in 2017, daytime high on 8 March 2016"
}
:::

One dot is one station; point at it, or tap it, to read its value and height. The ringed reading is filed under the wrong date: it says 20.8 °C at 2,247 m, where the height alone predicts −4.9 °C. In early 2016 this station's dates have the day and the month swapped, so what we see on 8 March is really 3 August. The lone dot at the bottom is Melilla, on the African coast. Notice how many stations crowd into the north-east, and how empty the middle is.
::::

| What is measured | Likelihood | Stations | Range | Mean | SD |
|:--|:--|--:|--:|--:|--:|
| Mean daytime high, 2010 to 2019 | Gaussian | 149 | 5.5 to 25.9 °C | 19.6 °C | 4.3 °C |
| Did it rain (1 mm or more) on 25 April 2017? | Bernoulli | 145 | 72 wet, 73 dry | 0.50 | — |
| Days with 20 mm of rain or more in 2017 | Poisson | 118 | 1 to 26 days | 6.0 days | 4.8 days |
| Daytime high on 8 March 2016, misfiled reading left in | Student-t | 149 | −9.8 to 20.8 °C | 11.2 °C | 6.1 °C |

| The inputs, the same for all four | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Stations | $N$ | 149 | — |
| Input dimension: east, north, height | $D$ | 3 | — |
| Extent, west to east and south to north |  | 1,094 × 922 | km |
| Station heights (median 353) |  | 1 to 2,535 | m |
| Distance to the nearest other station, median and largest |  | 17, 182 | km |
| One unit of input: east and north, height |  | 100, 1 | km |
| Map cells to predict, 8 km wide | $N_*$ | 7,851 | — |
| Standard deviation of the mean highs | $s_y$ | 4.28 | °C |

The days were not picked by looking at a map. 25 April is the day of 2017 closest to half wet, and 8 March 2016 is the day with the largest single fault. An empty reading means that the station did not report often enough. The readings are NOAA's GHCN-Daily [@menne2012].

(gp-moment-idea)=
## The idea

**ELI5: why average over kernels?** Imagine you are forecasting sea-surface temperature from a buoy record, and you have to decide how quickly the signal forgets the past (the **lengthscale**). ML-II asks one expert for their single best guess and trusts it completely. The fully Bayesian approach asks a whole **committee of experts**, each with a different but plausible lengthscale, and averages their forecasts. Near the data they all agree; far from it they **disagree**, and that disagreement is honest uncertainty that the single expert never reports.

Standard GP regression picks one set of hyperparameters by maximising the marginal likelihood (ML-II) and predicts as if they were known. The fully Bayesian alternative averages the GP prediction over the hyperparameter posterior, so the predictive becomes a mixture of Gaussians whose variance is the average GP variance plus the spread of the GP means. This is [Eq. %s](#gp-moment-eq-mixture) of Part 2, where we derive it:

:::{embed} #gp-moment-eq-mixture
:::

Every scheme answers two questions. The inner one is what to do with $\vect{f}$ given $\gvect{\theta}$: integrate it exactly (Gaussian likelihood), replace the likelihood with Gaussian sites (Laplace, Gauss–Newton, quasi-Newton, posterior linearisation, EP), sample it ({term}`whitened <Whitening>` NUTS), or compress it into {term}`inducing variables <Inducing points>` (SVGP, conjugate VI). The outer one is what to do with $\gvect{\theta}$: a point (ML-II, {term}`MAP-II <MAP-II>`), several points (an ensemble), samples (NUTS) or a Gaussian in log space ({term}`mean-field <Mean-field>` or {term}`full-rank <Full-rank>` VI), all maximising or exploring

$$
\log p(\gvect{\psi} \mid \vect{y}) = \log p(\vect{y} \mid \exp(\gvect{\psi})) + \log p(\gvect{\psi}) + \mathrm{const}
$$

We need six assumptions: 1) a Gaussian likelihood for the exact collapse, 2) positive hyperparameters handled in log space, 3) a predictive that is a finite average over draws, 4) a Gaussian family in log space for VI, 5) a likelihood that factorises over points for the site methods, and 6) a function summarised by a few inducing variables for SVGP. Practically speaking, the pyrox model is written once, and the schemes are mostly a one-line swap of the strategy or the NumPyro {term}`guide <Guide>`.

:::{prf:algorithm} Fully Bayesian GP prediction
:label: gp-moment-alg-method

**Input:** stations $\mat{X}$, readings $\vect{y}$, new places $\mat{X}_*$, a kernel with priors on its settings.

1. Write the score of one kernel, $\log p(\vect{y} \mid \gvect{\theta})$: exactly ([Step 3](#gp-moment-step-3)), or through sites ([Step 11](#gp-moment-step-11)).
2. Draw $S$ kernels $\gvect{\theta}_s$ from $p(\gvect{\theta} \mid \vect{y})$ with NUTS, VI or an ensemble ([Steps 6 to 8](#gp-moment-step-6)).
3. For each kernel, condition the GP on the readings and predict $\mu_s$ and $\sigma_s^2$ at $\mat{X}_*$.
4. Average the $S$ predictions ([Step 10](#gp-moment-step-10)).

**Output:** a mean, a variance, and how much of that variance is disagreement between kernels.
:::

(gp-moment-model)=
## The model in pyrox: prior and likelihood

We start from the full generative story, with three levels: hyperparameters, a {term}`latent function <Latent function>` and observations. The plan for this part is simply to write down each level and the pyrox object that represents it, because every scheme later on reuses these same objects. The key design point is that a pyrox kernel's hyperparameters are NumPyro sample sites once a prior is attached, so the same kernel object is a fixed function under one handler and a random one under another.

### Start: The three-level model

$$
\gvect{\theta} \sim p(\gvect{\theta})
$$

$$
\vect{f} \mid \gvect{\theta} \sim \mathcal{N}(\vect{0}, \mat{K}_\theta)
$$

$$
\vect{y} \mid \vect{f}, \gvect{\theta} \sim \prod_{n=1}^{N} p(y_n \mid f_n, \gvect{\theta})
$$

where the prior on $\gvect{\theta}$ is the new ingredient compared with standard GP regression. The joint posterior $p(\vect{f}, \gvect{\theta} \mid \vect{y})$ lives in $N + J$ dimensions (154 for the mean highs), and $\vect{f}$ and $\gvect{\theta}$ are strongly coupled (Neal's {term}`funnel <Funnel>`: a small signal variance squeezes every $f_n$ towards zero), so most schemes deal with $\vect{f}$ first and $\gvect{\theta}$ second.

:::{prf:assumption} Positive hyperparameters live in log space
:label: gp-moment-a2
:enumerator: A2
Let's assume every hyperparameter is positive and we work with $\gvect{\psi} = \log \gvect{\theta}$, with an independent Gaussian prior on each log hyperparameter. The paper uses a vague one, with a standard deviation of 3. Our examples use a standard deviation of 1, with $m_j = -2$ for the noise variance (${-1}$ for the scale of the GEV in [Step 21](#gp-moment-step-21)) and $m_j = 0$ for the rest. Lengthscales and variances vary over orders of magnitude, so log space is where a Gaussian makes sense.

$$
\psi_j = \log \theta_j \sim \mathcal{N}(m_j, 1)
$$
:::

:::{aside}
**A2 breaks** for parameters that can be negative or are bounded above (a correlation, a mixing weight); then use a logit or tanh bijector instead.
:::

(gp-moment-step-1)=
### Step 1: The prior: kernels with priors

Uses [A2](#gp-moment-a2).

A log-normal prior on $\theta_j$ is a normal prior on $\psi_j$, so in pyrox we attach `LogNormal` priors to the kernel's registered parameters, and kernels compose with kernellib's `+` and `*`. Here is the one kernel that every example uses, a tilted plane plus smooth bumps:

:::{dropdown} Code: the prior in pyrox-gp

```python
import numpyro.distributions as dist
import pyrox_gp as px

# Shapes: N_obs = 149 stations; D = 3 inputs (east, north, height)

# today (pyrox-gp)
# k_plane(x, x') = σ²_p xᵀx' + b: a tilted plane
plane_kernel = px.Linear(pyrox_name="plane")
# today (pyrox-gp)
# k_map(r) = σ² (1 + √5 r/ℓ + 5r²/3ℓ²) exp(-√5 r/ℓ),  r = ‖x - x'‖
map_kernel = px.Matern(pyrox_name="map", nu=2.5)
# today (pyrox-gp)
# σ²_p, b ~ LogNormal(0, 1)
plane_kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
plane_kernel.set_prior("bias", dist.LogNormal(0.0, 1.0))
# today (pyrox-gp)
# σ², ℓ ~ LogNormal(0, 1)
map_kernel.set_prior("variance", dist.LogNormal(0.0, 1.0))
map_kernel.set_prior("lengthscale", dist.LogNormal(0.0, 1.0))
# today (pyrox-gp)
# k_θ = k_plane + k_map
station_kernel = plane_kernel + map_kernel
leaves = [plane_kernel, map_kernel]
# today (pyrox-gp)
# kernels multiply too: along a time axis, k_seas = k_decay · k_per
seasonal_kernel = px.RBF(pyrox_name="decay") * px.Periodic(pyrox_name="per")
# today (pyrox-gp)
# f ∣ θ ~ 𝒩(0, K_θ), K_θ = [k(xᵢ, xⱼ; θ)]ᵢⱼ
# (N_obs, D) → event (N_obs,)
gp_prior = px.GPPrior(station_kernel, train_x)
with handlers.seed(rng_seed=0):
    # today (pyrox-gp)
    # f ~ 𝒩(0, K_θ)
    # → (N_obs,)
    prior_draw = gp_prior.sample(jr.key(1))
```
:::

Each leaf needs a distinct `pyrox_name`, since the sites are named `"<pyrox_name>.<param>"` and two leaves with the same name would collide in one trace. A leaf without a prior registers a `numpyro.param` instead, which SVI optimises and NUTS holds fixed, and that is exactly how ML-II is written in [Step 5](#gp-moment-step-5). When a model evaluates the kernel more than once per call (a Gram matrix and its diagonal, say), wrapping the call in `call_contexts(leaves)` makes every leaf draw its hyperparameters once.

(gp-moment-step-2)=
### Step 2: The likelihood: one factor per point

The observation model is a pyrox likelihood object, and everything in pyrox-gp that is not the exact Gaussian path takes one:

$$
\log p(\vect{y} \mid \vect{f}) = \sum_{n=1}^{N} \log p(y_n \mid f_n)
$$

:::{dropdown} Code: likelihoods

```python
# Shapes: N_obs = 149 stations

# today (pyrox-gp)
# y_n = f_n + ε_n, ε_n ~ 𝒩(0, σ²_n)
gauss_lik = px.GaussianLikelihood(noise_var=0.023)
# today (pyrox-gp)
# y_n ~ Student-t₄(f_n, 0.085), robust to outliers
student_lik = px.StudentTLikelihood(df=4.0, scale=0.085)
# today (pyrox-gp)
# y_n ~ Bernoulli(σ(f_n))
bernoulli_lik = px.BernoulliLikelihood()
# today (pyrox-gp)
# y_n ~ Poisson(exp f_n)
poisson_lik = px.PoissonLikelihood()
# today (pyrox-gp)
# y_n ~ Laplace(f_n, 0.085): any NumPyro family
laplace_lik = px.DistLikelihood(lambda latent: dist.Laplace(latent, 0.085))
# today (pyrox-gp)
# ∑_n log p(y_n ∣ f_n)
# (N_obs,), (N_obs,) → ()
student_loglik = student_lik.log_prob(latent_f, day_y)
```
:::

As seen above, only the Gaussian likelihood is conjugate to the GP prior, and it gets the closed-form paths (the exact marginal likelihood, and the closed-form expected log-likelihood in SVGP). Every other likelihood reaches the inner schemes through its per-point gradient $g_n$ and curvature $h_n$ (Laplace, Gauss–Newton) or through one-dimensional Gauss–Hermite integrals against it (posterior linearisation, EP, SVGP), which is why the factorisation over points matters.

### Running example: The model we give the stations

Now we can say what the GP gets to work with. The kernel is a sum of two parts: a tilted plane in east, north and height (`Linear`), and smooth bumps on top of it (`Matern`, $\nu = 5/2$). The plane matters because it is about 6 °C colder for every kilometre you climb. All four targets get this same kernel with the same priors, and only the likelihood changes.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Kernel | $k_\theta$ | Linear + Matérn-5/2 |  |
| Plane: variance per unit of input, and offset | $\sigma_p^2, b$ | LogNormal(0, 1) | $s_y^2$ |
| Bumps: variance | $\sigma^2$ | LogNormal(0, 1) | $s_y^2$ |
| Bumps: lengthscale | $\ell$ | LogNormal(0, 1) | 100 km |
| Noise variance (Gaussian only) | $\sigma_n^2$ | LogNormal(−2, 1) | $s_y^2$ |
| Free hyperparameters, with Gaussian noise and without | $J$ | 5, 4 | — |

One lengthscale serves all three inputs, so 100 km sideways counts as much as 1 km up.

(gp-moment-map)=
## Every scheme on one map

Here is where every scheme of the next three parts sits. The rows are the outer problem ($\gvect{\theta}$) and the columns the inner one ($\vect{f}$); an entry is the pyrox (or NumPyro) object that does it. @lalchand2019 live in the first column: exact $\vect{f}$, and ML-II, NUTS, mean-field and full-rank VI for $\gvect{\theta}$.

| θ ↓ · f → | Exact (Gaussian lik.) | Gaussian sites (non-Gaussian lik.) | Sampled | Sparse variational |
|:--|:--|:--|:--|:--|
| **Fixed** | `GPPrior.condition` | `condition_nongauss` + `LaplaceInference`, `GaussNewtonInference`, `QuasiNewtonInference`, `PosteriorLinearization`, `ExpectationPropagation` | `gp_sample` + NUTS | `ConjugateVI` + `NaturalGuide` |
| **ML-II / MAP-II** | `gp_factor` + SVI (no guide / `AutoDelta`) | `gp_laplace_factor` + SVI | — | `svgp_factor` + SVI |
| **Ensemble of MAPs** | `pyrox.inference.ensemble_map` | same, on `log_marginal_approx` | — | — |
| **NUTS** | `gp_factor` + `NUTS` | `gp_laplace_factor` + `NUTS` | `gp_sample(whitened=True)` + `NUTS` | — |
| **VI (MF / FR)** | `gp_factor` + `AutoNormal` / `AutoMultivariateNormal` | `gp_laplace_factor` + autoguide | autoguide on $(\vect{u}, \gvect{\theta})$ | — |

(gp-moment-which)=
## Which one to use

| Situation | Inner ($\vect{f}$) | Outer ($\gvect{\theta}$) |
|:--|:--|:--|
| Gaussian noise, $N \lesssim 5000$, extrapolation matters | exact (`gp_factor`) | NUTS, or full-rank VI to save time |
| Gaussian noise, multimodal marginal likelihood | exact | `ensemble_map` to find the modes, then NUTS from them |
| Classification or counts, moderate $N$ | Laplace or EP | `gp_laplace_factor` + NUTS or ML-II |
| Heavy-tailed noise (Student-t) | Laplace with damping, or EP; check `converged` | ML-II, or NUTS with whitened $\vect{f}$ |
| Yearly maxima (GEV) | Laplace with `damping=0.25`, starting above the data | full-rank VI or NUTS, with the scale and shape among $\gvect{\theta}$ |
| Reference answer for a small problem | joint NUTS with `gp_sample(whitened=True)` |  |
| Large $N$ | SVGP (`svgp_factor`), CVI for fixed $\gvect{\theta}$ | ML-II or VI inside the same SVI |

(gp-moment-forms)=
## The same method in the other forms

These pages store the full covariance, which works for any kernel. The other three forms store the same GP differently, so what changes is the price of a score, and how much structure you have to assume:

- **[2 Precision](#gp-precision)**: its sparse inverse, on a lattice
- **[3 Spectral](#gp-spectral)**: a sum of waves with random weights
- **[4 State space](#gp-state-space)**: a short state, for time series
