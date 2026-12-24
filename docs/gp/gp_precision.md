---
title: "1 · Precision form: the data and the model"
subtitle: "Fully Bayesian Gaussian processes · precision form"
short_title: "Precision form"
description: "The start of a four-page walkthrough of fully Bayesian Gaussian-process regression with a sparse precision matrix: a satellite pass over the Gulf Stream, thousands of US weather stations, the model in pyrox-lgm, and a map of every inference scheme."
label: "gp-precision"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "precision form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  SVI: Stochastic variational inference
  GEV: Generalised extreme value distribution
  RMSE: Root mean square error
  RQ: Rational quadratic
  SE: Squared exponential
  GMRF: Gaussian Markov random field
  INLA: Integrated nested Laplace approximation
  SPDE: Stochastic partial differential equation
  SDE: Stochastic differential equation
  CCD: Central composite design
  SST: Sea surface temperature
---

+++ {"part": "abstract"}

We write the Gaussian process as a field on a lattice where each node knows only its neighbours, which keeps the precision matrix sparse, and then average over the plausible kernels, as INLA does. The running examples are one satellite pass over the Gulf Stream and thousands of weather stations in the US, and every snippet was run on them.
[Part 1](#gp-precision) has the data and the model, [Part 2](#gp-precision-gaussian) the Gaussian case, [Part 3](#gp-precision-other) the other likelihoods, and [the reference](#gp-precision-reference) has the words, symbols, checks and costs.

+++

(gp-precision-problem)=
## The problem

A dense covariance between the 31,644 pixels of one satellite pass has a billion entries. Even for a short record the cost is there: in the CO₂ kernel of @lalchand2019 every month is correlated with every other month, so its covariance has ${545}^2$ nonzero entries and its Cholesky factor costs $O(N^3)$. The {term}`precision <Precision matrix>` form asks a different question, which is what each month needs to know about the others once its neighbours are known. For smooth trends and short memories, the answer is "only a few neighbours", and that sparsity is what INLA exploits, for time series, for maps of areal units and, through the SPDE link, for continuous fields such as sea surface temperature (SST).

### Running example: The Gulf Stream between clouds

A satellite passes over the Gulf Stream on 25 May 2018 and measures the temperature of the sea surface, but it cannot see through clouds. We want the whole map, with an honest error where there was cloud. This is the kind of problem that the precision form is made for: a dense covariance between all the clear pixels would take 8 GB before we compute anything.

::::{figure}
:label: fig-gp-precision-sea-data

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "figure": "sea-data",
  "alt": "Map of the sea surface temperature of the Gulf Stream on 25 May 2018, one cell per clear pixel, with empty cells where there was cloud"
}
:::

Every coloured cell is one clear pixel, about 4 km wide. The empty cells are cloud, or pixels that the quality check rejected. The box is the window that we use when a method is too slow for the whole map.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Clear pixels (quality 4 and 5) | $N$ | 31,644 | — |
| All pixels, 240 × 240 (45 % are hidden) |  | 57,600 | — |
| Extent, west to east and south to north |  | 873 × 1,107 | km |
| Pixel size, east and north |  | 3.7 × 4.6 | km |
| Range of the readings |  | 8.0 to 26.5 | °C |
| Mean and standard deviation |  | 22.0, 2.45 | °C |
| Pixels in the window (300 × 300 km) |  | 2,562 | — |

The readings are AVHRR Pathfinder 5.3 from NOAA [@saha2016pathfinder]. 25 May is the clearest pass of April and May 2018.

### Running example: Rain and heat at thousands of US stations

For the parts without Gaussian noise we go to land, where the question is not always "how many degrees". The main one is a yes or no question: did it rain on 23 May 2017? The other three are here to show that only the likelihood has to change.

::::{figure}
:label: fig-gp-precision-us-data

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "figure": "us-data",
  "alt": "Four maps of the United States with one dot per station: rain on 23 May 2017, days of heavy rain in 2017, hottest reading of 2017, and daytime high on 15 January 2017"
}
:::

One dot is one station. The box on the first map is the window used for NUTS. The rings on the last map are ten readings that failed NOAA's checks, and we leave them in on purpose. One of them says 53.9 °C in California, in January.
::::

| What is measured | Likelihood | Stations | Range | Mean | Nearest neighbour, median |
|:--|:--|--:|--:|--:|--:|
| Did the gauge collect 1 mm or more on 23 May 2017? | Bernoulli | 14,861 | 7,407 wet, 7,454 dry | 0.50 | 6 km |
| Days with 50 mm or more in 2017 | Poisson | 10,888 | 0 to 32 days | 2.2 days | 9 km |
| Hottest reading of 2017 | GEV | 6,485 | 17.8 to 52.8 °C | 35.7 °C | 15 km |
| Daytime high on 15 January 2017 | Student-t | 3,978 | −22.2 to 53.9 °C | 5.2 °C | 17 km |

The readings are NOAA's GHCN-Daily [@menne2012], over about 4,590 × 2,900 km. A rain gauge is read at a fixed hour, so we only keep the gauges that are read between 6 and 9 in the morning. That way they all cover nearly the same day.

### Second example: Mauna Loa monthly CO₂, extrapolated 15 years

The precision form also works in time, where the neighbours of a month are the months next to it. The other forms use the CO₂ record too, so they can be compared on the same forecast.

::::{figure}
:label: fig-gp-precision-co2

:::{anywidget} figures/precision.mjs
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

(gp-precision-idea)=
## The idea

**ELI5: why write a Gaussian through its precision?** Think of moorings along a current. The covariance says how **every mooring** relates to every other one, near or far, so it is a full table. The precision says only how each mooring relates to **its neighbours** once the neighbours are known, which is a short list per mooring. The two describe the **same Gaussian**, but the short lists are far cheaper to store and to solve with.

A {term}`GMRF <Gaussian Markov random field>` writes the prior of the latent vector through its precision $\mat{Q}_\theta = \gmat{\Sigma}_\theta^{-1}$, whose zeros are conditional independences. With a Gaussian likelihood the posterior precision is the prior one plus a sparse data term, and the {term}`evidence <Marginal likelihood>` follows from the Gaussian identity evaluated at the posterior mean. These are the two equations of [Part 2](#gp-precision-gaussian) that everything else leans on, [Eq. %s](#gp-precision-eq-posterior) and [Eq. %s](#gp-precision-eq-evidence):

:::{embed} #gp-precision-eq-posterior
:::

:::{embed} #gp-precision-eq-evidence
:::

Each term needs only $\log \det$ of a sparse matrix, so its cost is set by the {term}`fill-in <Fill-in>` of a sparse Cholesky factor, not by $N^3$. For a non-Gaussian likelihood, the same identity at the Laplace mode is the INLA approximation, and the integration over $\gvect{\theta}$ is a small grid or {term}`central composite design <Central composite design>` (CCD) of such Laplace fits.

We need five assumptions: 1) a Gaussian likelihood for the exact identity, 2) {term}`hyperparameters <Hyperparameters>` with {term}`PC priors <Penalised-complexity prior>` in an unconstrained space, 3) a latent field that is Markov (sparse precision), 4) a posterior over $\gvect{\theta}$ close to Gaussian for the CCD and VI, and 5) a likelihood that factorises over observations. Practically speaking, 31,644 satellite pixels take about two minutes on one core, with the average over 15 settings of the kernel. On Mauna Loa CO₂ a second-order random walk plus an AR(1) plus fixed harmonics has four hyperparameters, and INLA's {term}`empirical Bayes <ML-II>` fit extrapolates 15 years with an RMSE of 1.69 ppm (1.65 ppm with the average).

:::{prf:algorithm} Fully Bayesian GP prediction on a lattice
:label: gp-precision-alg-method

**Input:** measurements $\vect{y}$ and their places, a lattice with a margin around them, a likelihood, PC priors on the settings.

1. Build the sparse precision $\mat{Q}_\theta$ of the field and the {term}`projector <Projector>` $\mat{A}$ ([Steps 2 and 3](#gp-precision-step-2)).
2. Write the score of one kernel, $\log p(\vect{y} \mid \gvect{\theta})$, with a sparse factor: exactly ([Step 5](#gp-precision-step-5)), or at the Laplace mode ([Step 9](#gp-precision-step-9)).
3. Choose $K$ kernels and their weights $w_k$: a small design around the best one ([Step 7](#gp-precision-step-7)), or equal weights on draws from NUTS or VI ([Step 8](#gp-precision-step-8)).
4. For each kernel, compute the mean and the variance of the field at every node ([Step 4](#gp-precision-step-4)).
5. Average the $K$ fields with the weights $w_k$ ([Step 7](#gp-precision-step-7)), and read the average at any new place.

**Output:** a mean and a variance at any place, and the posterior of the settings.
:::

(gp-precision-model)=
## The model in pyrox: a field on a lattice

We start from the same three-level model, and rewrite the middle level as a GMRF. The plan is to see why the zeros of a precision are conditional independences, build the two Markov components of the CO₂ model and the Matérn field of the maps, and stack them with the fixed effects into one latent vector with a sparse projector to the observations. The likelihood level is untouched.

### Start: The three-level model, as a latent Gaussian model

$$
\gvect{\theta} \sim p(\gvect{\theta})
$$

$$
\vect{x} \mid \gvect{\theta} \sim \mathcal{N}(\vect{0}, \mat{Q}_\theta^{-1})
$$

$$
\vect{y} \mid \vect{x}, \gvect{\theta} \sim \prod_{i=1}^{N} p(y_i \mid \eta_i, \gvect{\theta})
$$

$$
\gvect{\eta} = \mat{A}\vect{x}
$$

where $\vect{x}$ stacks every latent component and the fixed-effect coefficients, and $\mat{A}$ picks, for each observation, the right node of each component and multiplies the covariates. A GP evaluated at the observations is the special case $\mat{A} = \mat{I}$ and $\mat{Q}_\theta = \mat{K}_\theta^{-1}$; the point of this form is to choose components whose $\mat{Q}_\theta$ is sparse.

:::{prf:assumption} A Markov latent field
:label: gp-precision-a3
:enumerator: A3
Let's assume each latent node is conditionally independent of all but a few others, given those few. For a smooth trend sampled monthly, a node depends on the two months either side; for a short memory, on one.

$$
x_j \perp x_l \mid \vect{x}_{-jl} \iff (\mat{Q}_\theta)_{jl} = 0
$$
:::

:::{aside}
**A3 breaks** for dense kernels such as the SE or RQ; then approximate them by a Matérn written as an SDE (the SPDE link, or `MarkovGP` in 1-D), or keep the moment form.
:::

(gp-precision-step-1)=
### Step 1: Zeros of the precision are conditional independences

Uses [A3](#gp-precision-a3).

Writing the Gaussian density through its precision and reading off one node's conditional gives the neighbourhood structure directly, so we will have:

$$
\log p(\vect{x} \mid \gvect{\theta}) = \frac{1}{2} \log \det \mat{Q}_\theta - \frac{1}{2} \vect{x}^\top \mat{Q}_\theta \vect{x} - \frac{n}{2} \log 2\pi
$$

$$
\mathbb{E}[x_j \mid \vect{x}_{-j}] = -\frac{1}{Q_{jj}} \sum_{l \ne j} Q_{jl} x_l
$$

$$
\mathrm{Var}[x_j \mid \vect{x}_{-j}] = \frac{1}{Q_{jj}}
$$

As seen above, the conditional mean of node $j$ involves only the nodes with $Q_{jl} \ne 0$, which is the Markov property. The covariance $\mat{Q}_\theta^{-1}$ is still dense (a random walk correlates every month with every other one), which is why the moment form never sees this sparsity.

(gp-precision-step-2)=
### Step 2: The components: RW2, AR(1) and a Matérn GMRF

A second-order random walk penalises the second differences of the trend, and an AR(1) is a first-order autoregression with stationary variance $1/\tau$, so we will have:

$$
\mat{Q}_{\text{RW2}} = \tau_{\text{trend}} \mat{D}_2^\top \mat{D}_2
$$

$$
(\mat{D}_2 \vect{x})_j = x_{j} - 2x_{j+1} + x_{j+2}
$$

$$
\mat{Q}_{\text{AR1}} = \frac{\tau_{\text{ar}}}{1 - \rho^2} \begin{bmatrix} 1 & -\rho & & \\ -\rho & 1 + \rho^2 & \ddots & \\ & \ddots & \ddots & -\rho \\ & & -\rho & 1 \end{bmatrix}
$$

The RW2 precision is pentadiagonal and has rank $n - 2$: it leaves the level and slope of the trend free (an {term}`intrinsic GMRF <Intrinsic>`), which is why it extrapolates as a straight line and why its evidence is only defined up to a constant. It is the discrete version of a cubic smoothing spline, or an integrated Wiener process, which is the Matérn-like trend the SE kernel is standing in for. For a Matérn-3/2 GP at irregular inputs, the transition of the [state-space form](#gp-state-space) gives a block-tridiagonal precision over the states $(f, f')$, which is what `MarkovGP` builds; its two hyperparameters are a practical {term}`range <Range>` $\rho = 2\ell$ and a standard deviation $\sigma$, with a PC prior.

On a map there is a similar link. A Matérn field solves a stochastic partial differential equation, a Laplacian driven by white noise (the SPDE link of @lindgren2011spde). If we write that Laplacian with finite differences on a lattice of spacing $h$, the precision for smoothness $\nu = 1$ is

$$
\mat{Q}_{\text{Matérn}} = \tau^2 h^2 \left( \kappa^2 \mat{I} + \frac{1}{h^2} \mat{L} \right)^2
$$ (gp-precision-eq-matern)

$$
\kappa = \frac{\sqrt{8}}{r}
$$

$$
\tau = \frac{1}{\sqrt{4\pi} \kappa \sigma}
$$

where $\mat{L}$ is the five-point Laplacian (4 on the node, −1 on its four neighbours), $r$ is the range, at which the correlation has dropped to 0.14, and $\sigma$ is the standard deviation of the field. An oceanographer will recognise it: it is the same stencil as in a diffusion model, applied twice. So each node touches 12 others and no more, whatever the range:

::::{figure}
:label: fig-gp-precision-r-cov

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "r-cov", "title": "One row of the covariance", "alt": "Correlation of one node with every other node of a 31 by 31 lattice: a wide smooth bump, nothing is zero"
    },
    {
      "name": "r-q", "title": "The same row of the precision", "alt": "The same row of the precision: only 13 of the 961 entries are not zero, in a diamond around the node"
    }
  ]
}
:::

What one node (in the middle) knows about the others, on a 31 × 31 lattice with 10 km spacing and a range of 80 km. Left: every entry counts. Right: 13 entries count and the other 948 are exactly zero.
::::

(gp-precision-step-3)=
### Step 3: Stack the components into one latent field

Independent components stack block-diagonally, fixed effects get a vague Gaussian prior, and the projector adds them up at each observation, so we will have:

$$
\mat{Q}_\theta = \mathrm{blkdiag}\left( \mat{Q}_{\text{RW2}}, \mat{Q}_{\text{AR1}}, \tau_\beta \mat{I}_5 \right)
$$

$$
\eta_i = x^{\text{trend}}_{m(i)} + x^{\text{ar}}_{m(i)} + \beta_0 + \beta_1 \cos 2\pi t_i + \beta_2 \sin 2\pi t_i + \beta_3 \cos 4\pi t_i + \beta_4 \sin 4\pi t_i
$$

For the maps there is one component, so $\mat{Q}_\theta$ is the Matérn precision of [Step 2](#gp-precision-step-2), and row $i$ of $\mat{A}$ holds the bilinear weights of the four nodes around place $i$. The equation above is the CO₂ model.

:::{dropdown} Code: the Gulf Stream model on its lattice

```python
import numpy as np
import pyrox_lgm as lgm

# Shapes: N = 31,644 clear pixels; n = 119 × 142 = 16,898 lattice nodes

# s_0: 150 km outside the south-west corner of the data
# (N, 2) → (2,)
corner = pixel_km.min(axis=0) - 150.0
# today (pyrox-lgm)
# Q_θ = τ² h² (κ² I + L / h²)²,  κ = √8 / r
# P(r < 100 km) = 0.05,  P(σ > 9 °C) = 0.05
sea_field = lgm.SPDE(
    grid=(119, 142),
    spacing=10.0,
    name="field",
    prior=lgm.PCMatern(100.0, 0.05, 9.0, 0.05, d=2),
)
# today (pyrox-lgm)
# y_i ∣ x ~ 𝒩((A x)_i + ȳ, 1/τ_n)
sea_model = lgm.LGM((sea_field,), likelihood=lgm.Gaussian())
sea_data = {
    "y": sea_temp,
    # places, measured from the corner of the lattice
    "field": pixel_km - corner,
    # ȳ, the known mean, in place of a fixed effect
    "offset": np.full(len(sea_temp), sea_temp.mean()),
}
```
:::

:::{dropdown} Code: the CO₂ latent Gaussian model

```python
import numpy as np
import pyrox_lgm as lgm

# Shapes: N_obs = 545 train months; N_month = 732 train + test months;
#         n = 2 × 732 + 5 = 1,469 latent nodes; J = 4 hyperparameters
N_MONTH = 732


def harmonics(times):
    # cos 2πt, sin 2πt, cos 4πt, sin 4πt
    # (N,) → 4 × (N,)
    return {
        "c1": np.cos(2 * np.pi * times),
        "s1": np.sin(2 * np.pi * times),
        "c2": np.cos(4 * np.pi * times),
        "s2": np.sin(4 * np.pi * times),
    }


# today (pyrox-lgm)
# x = (x_trend, x_ar, β), Q_θ = blkdiag(τ_trend D₂ᵀD₂, Q_AR1, τ_β I₅)
co2_lgm = lgm.LGM(
    components=(lgm.RW2(N_MONTH, name="trend"), lgm.AR1(N_MONTH, name="ar")),
    fixed=lgm.FixedEffects(("intercept", "c1", "s1", "c2", "s2")),
    likelihood=lgm.Gaussian(),
)
# ηᵢ = x_trend[m(i)] + x_ar[m(i)] + β₀ + Σ βⱼ hⱼ(tᵢ): node index per observation
train_data = {
    "y": train_y,
    "trend": np.arange(545),
    "ar": np.arange(545),
    **harmonics(train_t),
}
# today (pyrox-lgm)
# → trend.tau, ar.tau, ar.rho, lik.prec
list(co2_lgm.theta_spec())
```
:::

where $m(i)$ is the month of observation $i$. The 187 test months are latent nodes with no observation, so prediction is just reading off their posterior marginals; nothing extra is solved. As an aside, this sum of a trend and an AR(1) on the same month is not identifiable without the precisions' priors, since both can absorb a month-to-month wiggle; the PC priors ([A2](#gp-precision-a2)) are what split them.

### Running example: The model we give the Gulf Stream and the stations

Both are one Matérn field on a lattice, and each measurement reads the four nodes around it. The mean is a known constant, for a reason that shows up with CO₂ in [Part 2](#gp-precision-gaussian).

| Quantity | Symbol | Gulf Stream | Rain | Unit |
|:--|:--|--:|--:|:--|
| Measurements | $N$ | 31,644 | 14,861 | — |
| Lattice spacing | $h$ | 10 | 50 | km |
| Margin around the data |  | 150 | 300 | km |
| Nodes, east × north | $n$ | 119 × 142 = 16,898 | 105 × 72 = 7,560 | — |
| Known mean |  | 22.0 °C | 0 (even odds) |  |
| Range: 5 % prior chance of being below | $r$ | 100 | 200 | km |
| Field SD: 5 % prior chance of being above | $\sigma$ | 9 °C | 9 logits |  |
| Free hyperparameters: $r$, $\sigma$ and, for the sea, the noise | $J$ | 3 | 2 | — |

The margin is there because the lattice ends somewhere, and a node at the edge has fewer neighbours and a larger variance. With a margin of about half a range, that happens away from the data. A window uses the same model on a smaller lattice of 31 × 31 nodes (15 km apart for the sea, 50 km for rain).

### Second example: The model we give the CO₂ record

The precision form needs every piece to be Markov. The trend and the short-memory pieces translate directly; the seasonal piece is the awkward one, since a product of a long SE and a periodic kernel has no small neighbourhood, so here it becomes fixed harmonics with constant amplitude.

| Piece | Moment form | Precision form | Neighbours | θ |
|:--|:--|:--|:--|:--|
| Trend | SE, $\ell \approx 60$ yr | RW2 (second-order random walk) | ±2 months | $\tau_{\text{trend}}$ |
| Seasonal | SE × periodic | fixed effects: $\cos 2\pi t$, $\sin 2\pi t$, $\cos 4\pi t$, $\sin 4\pi t$ | — | — |
| Medium + short | RQ + SE | AR(1) on months | ±1 month | $\tau_{\text{ar}}$, $\rho_{\text{ar}}$ |
| Noise | $\sigma_n^2$ | Gaussian likelihood | — | $\tau_n$ |

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Latent nodes (trend + AR(1) over 732 months, 5 fixed effects) | $n$ | 1469 | — |
| Hyperparameters | $J$ | 4 | — |

(gp-precision-map)=
## Every scheme on one map

Here is where every scheme of the next two parts sits in pyrox-lgm. The rows are the outer problem ($\gvect{\theta}$) and the columns the inner one ($\vect{x}$), as in the [moment form](#gp-moment).

| θ ↓ · x → | Exact (Gaussian lik.) | Laplace (any lik.) | Sampled |
|:--|:--|:--|:--|
| **Fixed** | `LGMPrior.condition` | `LGMPrior.condition_nongauss` | `LGMPrior.sample` |
| **Empirical Bayes** | `inla(..., integration="eb")`, or `lgm_factor` + SVI | `inla(..., integration="eb")`, or `lgm_laplace_factor` + SVI | — |
| **Grid / CCD over θ** | `inla(..., integration="grid")`, or `"ccd"`, `"auto"` | same, with `strategy="vb"`, `"gaussian"` or `"sla"` | — |
| **NUTS** | `lgm_factor` + `NUTS` | `lgm_laplace_factor` + `NUTS` | whitened $\vect{x}$ + `NUTS` |
| **VI (MF / FR)** | `lgm_factor` + autoguide | `lgm_laplace_factor` + autoguide | — |

(gp-precision-which)=
## Which one to use

| Situation | Use | Why |
|:--|:--|:--|
| A few hyperparameters, any likelihood, need marginals fast | `inla` (`"auto"` or `"ccd"`) | deterministic, a handful of Laplace fits |
| Many hyperparameters or a slow evidence | `inla(..., integration="eb")` | one mode search; no design |
| Skewed or bounded hyperparameter posterior | `lgm_laplace_factor` + NUTS | no Gaussian assumption on $\gvect{\theta}$ |
| Gaussian likelihood, small $n$ | `lgm_factor` + NUTS | exact evidence, full posterior |
| Areal data, trends, seasonal random walks | RW1/RW2/AR1/BYM2 components | these are naturally Markov |
| Covariates or an intercept on a large field | an offset, or integrate them out separately | a full row fills the sparse factor |
| A field on a regular lattice, any likelihood, no Laplace | whitened field + NUTS | one cosine transform per step, no factor |
| A continuous field from scattered points | `SPDE` on a mesh | Matérn as a sparse precision |

(gp-precision-forms)=
## The same method in the other forms

These pages store the sparse precision of a field on a lattice, which suits maps and smooth trends. The other three forms store the same GP differently, so what changes is the price of a score, and how much structure you have to assume:

- **[1 Moment](#gp-moment)**: the full covariance, any kernel
- **[3 Spectral](#gp-spectral)**: a sum of waves with random weights
- **[4 State space](#gp-state-space)**: a short state, for time series
