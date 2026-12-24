---
title: "1 · State-space form: the data and the model"
subtitle: "Fully Bayesian Gaussian processes · state-space form"
short_title: "State-space form"
description: "The start of a five-page walkthrough of fully Bayesian Gaussian-process regression with a Kalman filter: forty years of daily transport in the Florida Current, the model in pyrox-ssm, and a map of every inference scheme."
label: "gp-state-space"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "state-space form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  SVI: Stochastic variational inference
  EP: Expectation propagation
  RMSE: Root mean square error
  RQ: Rational quadratic
  SE: Squared exponential
  INLA: Integrated nested Laplace approximation
  SDE: Stochastic differential equation
---

+++ {"part": "abstract"}

We write the Gaussian process as a short state carried through time by a Kalman filter, so the price grows in proportion to the length of the record, and then average over the plausible kernels. The running example is forty years of daily transport in the Florida Current, and every snippet was run on it or on the records next to it.
[Part 1](#gp-state-space) has the data and the model, [Part 2](#gp-state-space-gaussian) the Gaussian case, [Part 3](#gp-state-space-sites) the other likelihoods, [Part 4](#gp-state-space-joint) puts the two together, and [the reference](#gp-state-space-reference) has the words, symbols, checks and costs.

+++

(gp-state-space-problem)=
## The problem

The CO₂ kernel of @lalchand2019 is a sum of four pieces (a long squared-exponential trend, a squared-exponential times periodic seasonal cycle, a rational-quadratic medium term and a short squared-exponential), and its {term}`marginal likelihood <Marginal likelihood>` needs a 545 × 545 Cholesky factor at every NUTS {term}`leapfrog <Leapfrog>` step. That is fine for 545 months. For the 13,495 daily readings of the Florida Current, the matrix alone would take 1.5 GB, at every one of thousands of scores. The state-space question is whether we can write the same story with a {term}`state <State>` of a couple of dozen numbers per time step, and what we have to change in the kernel to do it.

### Running example: Forty years of the Florida Current

A {term}`Kalman filter <Kalman filter>` reads its data in order, so here we need a time series and not a map. The Florida Current carries warm water north between Florida and the Bahamas, where it becomes the Gulf Stream. An old telephone cable lies on the seabed there. Salty water moving through the Earth's magnetic field sets up a small voltage in it, and NOAA turns that voltage into a transport, once a day, since 1982. One sverdrup (Sv) is a million cubic metres of water per second.

We want the transport on every day, including the days that the cable missed, and we want to know how much of its change is weather, how much is season and how much is slower than that.

::::{figure}
:label: fig-gp-state-space-tr-data

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "tr-data",
  "alt": "Daily transport of the Florida Current from 1982 to 2022 with its longest gap shaded, and a closer look at the part inside a frame that you can move"
}
:::

Top: the whole record, with the longest gap shaded (605 days with no reading). Bottom: the part inside the grey frame, day by day. Click or drag on the top plot to move the frame. It opens on 2010 to 2012. We call those three years the window, and we use them when a method needs hundreds of scores and more.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Days, 18 March 1982 to 31 December 2022 | $N$ | 14,899 | — |
| Days with a reading |  | 13,495 | — |
| Days without one, in how many gaps |  | 1,404 in 117 | — |
| Longest gap, from 23 October 1998 |  | 605 | days |
| Input: time, one dimension | $D$ | 1 | — |
| Time step | $\Delta_k$ | 1 | day |
| Range of the daily transport |  | 17.1 to 45.2 | Sv |
| Mean and standard deviation |  | 31.7, 3.4 | Sv |
| Standard deviation of the change from one day to the next |  | 1.3 | Sv |
| Mean in July, in November |  | 33.6, 29.9 | Sv |
| The window, 2010 to 2012, no day missing |  | 1,096 | days |

We do not standardise this record, so its numbers stay in Sv. NOAA smooths the readings over a few days before it files them, and that will show up in the fit. The readings are from NOAA's Western Boundary Time Series project.

### Second example: Mauna Loa monthly CO₂, extrapolated 15 years

The transport has gaps to fill, and nothing to forecast beyond a few weeks. So next to it we keep the CO₂ record at Mauna Loa: 45 years of monthly means to learn from, and 15 more to forecast. It is short, but its kernel has more parts.

::::{figure}
:label: fig-gp-state-space-rec

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "rec",
  "alt": "Monthly CO₂ at Mauna Loa from 1958 to 2019, with the 15 years to forecast shaded"
}
:::

The record is a yearly cycle riding on a trend that steepens. The filter has to carry both into the shaded 15 years, whose measurements we keep back until [the forecast in Part 2](#gp-state-space-solved-co2).
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Whole record, monthly means, no month missing | $N + N_*$ | 732 | — |
| Training months (Mar 1958 to Jul 2003) | $N$ | 545 | — |
| Test months (Aug 2003 to Feb 2019) | $N_*$ | 187 | — |
| Input: time, one dimension | $D$ | 1 | — |
| Time step | $\Delta_k$ | 1 | month |
| Length of the training record |  | 45.3 | yr |
| Length of the forecast |  | 15.6 | yr |
| Training range of CO₂ |  | 312.4 to 378.8 | ppm |
| Training mean, subtracted before the fit |  | 341.0 | ppm |
| Training standard deviation of CO₂ | $s_y$ | 18.1 | ppm |
| Yearly cycle, peak to trough |  | about 6 | ppm |

### Third example: Two daily weather records that a Gaussian does not suit

The transport and the CO₂ record have Gaussian noise, so [Part 3](#gp-state-space-sites) and [Part 4](#gp-state-space-joint) need something else. The first record is whether it rained in Madrid. The second is the daytime high at a station in the Pyrenees minus the mean of its neighbours, where some readings were filed under the wrong date.

::::{figure}
:label: fig-gp-state-space-two-data

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "two-data",
  "alt": "Two daily records: rain or no rain in Madrid in 2009 and 2010, and a Pyrenees station minus its neighbours, with the readings filed under a wrong date marked"
}
:::

Top: Madrid in 2009 and 2010, one mark per day. The rainy days come in runs, and the summers are dry. Bottom: the Pyrenees station. From January to June 2016 the day and the month are swapped, so the high of 3 August was filed under 8 March. Most of those readings are far too warm for the season.
::::

| Quantity | Symbol | Rain in Madrid | Station minus neighbours |
|:--|:--|--:|--:|
| Likelihood |  | Bernoulli | Student-t |
| Whole record |  | 1991 to 2020 | 2010 to 2018 |
| Days, and days with a reading | $N$ | 10,958, 10,856 | 3,287, 3,129 |
| Time step | $\Delta_k$ | 1 day | 1 day |
| Values |  | 1,772 wet days (16 %) | −6.3 to 5.3 °C, SD 1.2 °C |
| Rain after a wet day, after a dry day |  | 44 %, 11 % | — |
| Wrong dates left in on purpose |  | — | 36, up to 28.7 °C |
| The part we use for NUTS |  | 2009 and 2010, 721 of 730 days | — |

The range and SD of the station are for the readings with a correct date. Both records are from NOAA's GHCN-Daily [@menne2012]. The rain is at the Retiro park, over the 30 years that the World Meteorological Organization uses as its present normal period.

(gp-state-space-idea)=
## The idea

**ELI5: what does a Kalman filter have to do with a GP?** Imagine a tide gauge that reports every few minutes for years. The moment form rereads the **whole record** every time it wants a number. The state-space form keeps a **short note** instead (the level now, how fast it is changing, where in the seasonal cycle we are) and updates the note as each reading arrives. For the right kernels the note loses nothing, so the two give the **same answer**; the note is just much cheaper to carry.

A stationary kernel with a {term}`rational spectrum <Rational spectrum>` is the covariance of a linear {term}`SDE <Linear SDE>`, so the {term}`latent function <Latent function>` is the output of a small linear system driven by white noise. Discretised between observation times, that system is a linear-Gaussian state-space model, and the Kalman filter returns the exact marginal likelihood one point at a time. This is [Eq. %s](#gp-state-space-eq-score) of [Part 2](#gp-state-space-gaussian), where we derive it:

:::{embed} #gp-state-space-eq-score
:::

Here $v_k$ is how far reading $k$ lands from the prediction, and $S_k$ is the variance of that surprise. That one number is all the outer schemes need, so the fully Bayesian machinery is the same as in the moment form; only the cost of one density changes. For non-Gaussian likelihoods each observation becomes a Gaussian site, which the filter treats as a {term}`pseudo-observation <Pseudo-observation>`, and Laplace, Gauss–Newton, posterior linearisation and EP become iterated Kalman smoothers.

We need six assumptions: 1) a Gaussian likelihood for the exact filter, 2) positive {term}`hyperparameters <Hyperparameters>` in log space, 3) a kernel with a rational spectrum (or a truncated one), 4) a Gaussian family in log space for VI, 5) a likelihood that factorises over time for the site smoothers, and 6) a few {term}`inducing times <Inducing time>` that summarise the function, for the sparse version. Practically speaking, 9 numbers are enough to carry forty years of daily ocean transport, and one score of those 14,899 days takes 0.3 seconds on one core, gaps included. On Mauna Loa CO₂ the Markov version of the kernel in @lalchand2019 has a 20-dimensional state, its {term}`ML-II <ML-II>` fit takes about 3 minutes on one core, and it extrapolates 15 years with an RMSE of 2.37 ppm.

:::{prf:algorithm} Fully Bayesian GP prediction with a filter
:label: gp-state-space-alg-method

**Input:** a record $\vect{t}$ and $\vect{y}$ in time order, new times, a kernel written as an SDE, and priors on its settings.

1. Turn the kernel into transitions $\mat{A}_k$ and $\mat{Q}_k$ between neighbouring times ([Steps 1 to 3](#gp-state-space-step-1)).
2. Write the score of one kernel with one pass of the filter: exactly ([Step 5](#gp-state-space-step-5)), or on Gaussian sites ([Step 12](#gp-state-space-step-12)).
3. Draw $S$ kernels from $p(\gvect{\theta} \mid \vect{y})$ with NUTS, VI or an ensemble ([Steps 8 to 10](#gp-state-space-step-8)), or sample the path and the settings together ([Step 16](#gp-state-space-step-16)).
4. For each kernel, run the filter forwards and the {term}`smoother <Smoother>` backwards over the record and the new times.
5. Average the $S$ predictions ([Step 11](#gp-state-space-step-11)).

**Output:** a mean and a variance at every time, and the same for each piece of the kernel.
:::

(gp-state-space-model)=
## The model in pyrox: a state that moves

We start from the same three-level generative story as the [moment form](#gp-moment), and rewrite only its middle level. The plan is to turn each kernel into a linear SDE, discretise the SDE between observation times, and compose the pieces by stacking states. The likelihood level does not change at all, which is why every pyrox likelihood object works here too.

### Start: The three-level model

$$
\gvect{\theta} \sim p(\gvect{\theta})
$$

$$
f \mid \gvect{\theta} \sim \mathcal{GP}(0, k_\theta)
$$

$$
\vect{y} \mid f, \gvect{\theta} \sim \prod_{k=1}^{N} p(y_k \mid f(t_k), \gvect{\theta})
$$

where the inputs are now times, sorted, and possibly irregular. The joint posterior over $(f(\vect{t}), \gvect{\theta})$ has the same {term}`funnel <Funnel>` geometry as before; the difference is that the prior over $f(\vect{t})$ will be represented by a chain of $d$-dimensional states rather than an $N \times N$ covariance.

:::{prf:assumption} A rational spectrum
:label: gp-state-space-a3
:enumerator: A3
Let's assume each piece of the kernel has a spectral density that is a ratio of polynomials in $\omega^2$, or is close to one. Matérn kernels with half-integer $\nu$ are exactly rational; the periodic kernel is a sum of cosines, each of which is rational, and can be truncated to a few harmonics; the squared exponential is not rational at all, so we swap it for a Matérn.

$$
S(\omega) = \frac{q_c}{{\vert P(i\omega) \vert}^2}
$$

$$
P \text{ a polynomial of degree } d
$$
:::

:::{aside}
**A3 breaks** for the SE and RQ kernels (no finite state); then use a Matérn of similar smoothness, or a Taylor or Padé expansion of the SE spectrum with a larger state.
:::

(gp-state-space-step-1)=
### Step 1: A kernel is an SDE

Uses [A3](#gp-state-space-a3).

Factorising $S(\omega) = q_c / {\vert P(i\omega) \vert}^2$ gives a transfer function $1/P(i\omega)$, and a transfer function of degree $d$ is a linear SDE on a $d$-dimensional state (the function and its first $d - 1$ derivatives), so we will have:

$$
\mathrm{d}\vect{z}(t) = \mat{F}_\theta \vect{z}(t) \mathrm{d}t + \mat{L} \mathrm{d}\beta(t)
$$ (gp-state-space-eq-sde)

$$
f(t) = \mat{H} \vect{z}(t)
$$

$$
\mathbb{E}[\mathrm{d}\beta^2] = q_c \mathrm{d}t
$$

$$
\mat{F}_\theta \mat{P}_\infty + \mat{P}_\infty \mat{F}_\theta^\top + \mat{L} q_c \mat{L}^\top = \mat{0}
$$

$$
k_\theta(\tau) = \mat{H} e^{\mat{F}_\theta \tau} \mat{P}_\infty \mat{H}^\top
$$ (gp-state-space-eq-kernel)

$$
\tau \ge 0
$$

The first two equations are the state and the signal we read from it. The one that equals zero is the Lyapunov equation for the stationary covariance $\mat{P}_\infty$, and the one after it says that the SDE started in its stationary state has exactly the kernel we began with. For Matérn-3/2 with $\kappa = \sqrt{3}/\ell$, the state is $(f, f')$ and $\mat{F}_\theta = [[0, 1], [-\kappa^2, -2\kappa]]$. In pyrox-ssm these are `MaternSDE(variance, lengthscale, order)` with `order` 0, 1, 2 for $\nu = \frac{1}{2}, \frac{3}{2}, \frac{5}{2}$; the periodic kernel becomes `PeriodicSDE`, a bank of undamped oscillators at the harmonics $2\pi j / p$ with weights from Bessel functions.

(gp-state-space-step-2)=
### Step 2: Discretise between observation times

Integrating the SDE exactly over one gap $\Delta_k = t_{k+1} - t_k$ gives a linear-Gaussian transition, so we will have:

$$
\vect{z}_{k+1} = \mat{A}_k \vect{z}_k + \vect{q}_k
$$ (gp-state-space-eq-transition)

$$
\vect{q}_k \sim \mathcal{N}(\vect{0}, \mat{Q}_k)
$$

$$
\mat{A}_k = e^{\mat{F}_\theta \Delta_k}
$$

$$
\mat{Q}_k = \mat{P}_\infty - \mat{A}_k \mat{P}_\infty \mat{A}_k^\top
$$

This formula for $\mat{Q}_k$ holds because the process is stationary, and it is both cheaper and more stable than integrating the noise. Irregular sampling only changes $\Delta_k$ per step, and a missing month just means a longer gap, which is a real advantage over the spectral form. In the code it is simpler to keep one step per day and pass a `mask`: the filter then predicts across the 1,404 days without a transport and skips their update. The transitions depend on $\gvect{\theta}$ through a matrix exponential, which JAX differentiates, so gradients reach every hyperparameter.

(gp-state-space-step-3)=
### Step 3: Sums stack states, products multiply them

An independent sum of GPs is the sum of their outputs, so the states stack block-diagonally; a product of two kernels is the covariance of a product of independent processes, so the states combine by Kronecker product:

$$
\mat{F}_{1+2} = \mathrm{blkdiag}(\mat{F}_1, \mat{F}_2)
$$

$$
\mat{H}_{1+2} = [\mat{H}_1, \mat{H}_2]
$$

for the sum $k_1 + k_2$, and for the product $k_1 k_2$:

$$
\mat{F}_{1 \times 2} = \mat{F}_1 \otimes \mat{I} + \mat{I} \otimes \mat{F}_2
$$

$$
\mat{H}_{1 \times 2} = \mat{H}_1 \otimes \mat{H}_2
$$

:::{dropdown} Code: the Markov CO₂ kernel

```python
from pyrox_ssm import MarkovGPPrior, MaternSDE, PeriodicSDE, QuasiPeriodicSDE, SumSDE

# Shapes: N_obs = 545 months; d = 20 states (3 + 14 + 2 + 1)


def co2_sde(hypers):
    # today (pyrox-ssm)
    # Matérn-5/2 ≈ SE trend, d = 3
    trend = MaternSDE(hypers["trend_var"], hypers["trend_ell"], order=2)
    # today (pyrox-ssm)
    # periodic: 6 undamped oscillators at 2πj/p
    periodic = PeriodicSDE(1.0, hypers["per_ell"], hypers["period"], n_harmonics=6)
    # today (pyrox-ssm)
    # F = F_decay ⊗ I + I ⊗ F_per, d = 1 × 14
    seasonal = QuasiPeriodicSDE(
        MaternSDE(hypers["seas_var"], hypers["seas_ell"], order=0), periodic
    )
    # today (pyrox-ssm)
    # Matérn-3/2 ≈ RQ, d = 2
    medium = MaternSDE(hypers["med_var"], hypers["med_ell"], order=1)
    # today (pyrox-ssm)
    # Matérn-1/2, d = 1
    short = MaternSDE(hypers["short_var"], hypers["short_ell"], order=0)
    # today (pyrox-ssm)
    # F = blkdiag(F_trend, F_seas, F_med, F_short), H = [H_trend, …]
    return SumSDE((trend, seasonal, medium, short))


# today (pyrox-ssm)
# f ∣ θ ~ GP(0, k_θ) as z_{k+1} = A_k z_k + q_k at the sorted times
# (N_obs,) → state-space prior, d = 20
markov_prior = MarkovGPPrior(co2_sde(init_hypers), train_t)
```
:::

So the seasonal piece (Matérn-1/2 × periodic with 6 harmonics) has $1 \times 14 = 14$ states, and the whole CO₂ kernel has $3 + 14 + 2 + 1 = 20$. This is what `SumSDE`, `ProductSDE` and `QuasiPeriodicSDE` build. Practically speaking, products are what make the state grow, so a product of two Matérn-5/2 kernels (9 states) is already larger than the whole trend.

(gp-state-space-step-4)=
### Step 4: The likelihood: one factor per time

The observation model is unchanged from the moment form, and the same pyrox likelihood objects plug in:

$$
\log p(\vect{y} \mid f) = \sum_{k=1}^{N} \log p(y_k \mid f(t_k))
$$

:::{dropdown} Code: likelihoods

```python
import pyrox_gp as px

# today (pyrox-gp)
# y_k ~ Student-t₄(f_k, 0.53 °C), robust to wrong dates
student_lik = px.StudentTLikelihood(df=4.0, scale=0.53)
# today (pyrox-gp)
# y_k ~ Bernoulli(σ(f_k))
bernoulli_lik = px.BernoulliLikelihood()
```
:::

As seen above, only a Gaussian likelihood keeps the filter exact. Every other likelihood enters through a Gaussian site per time step ([Part 3](#gp-state-space-sites)), which the filter treats exactly like a noisy measurement.

### Running example: The model we give the Florida Current

Now we can say what the filter gets to work with. The transport changes on three clocks, so the kernel is a sum of three pieces: a quick one for the weather over the straits, a slow one for whatever lasts for weeks to months, and a yearly wave for the season.

| Piece | Meant for | SDE | State size |
|:--|:--|:--|--:|
| Quick | wind and passing eddies, days | `MaternSDE`, order 1 (Matérn-3/2) | 2 |
| Slow | swings over weeks to months | `MaternSDE`, order 0 (Matérn-1/2) | 1 |
| Yearly wave | the season, the same shape every year | `PeriodicSDE`, period 365.25 days, 2 harmonics | 6 |
| **Total** |  | sum of three SDEs | **9** |

:::{dropdown} Code: the transport kernel, and a model that skips the days without a reading

```python
# Shapes: N_obs = 14,899 days, 13,495 of them measured; d = 9 states (2 + 1 + 6)


def transport_sde(hypers):
    # today (pyrox-ssm)
    # quick piece, Matérn-3/2, d = 2
    quick = MaternSDE(hypers["fast_sd"] ** 2, hypers["fast_ell"], order=1)
    # today (pyrox-ssm)
    # slow piece, Matérn-1/2, d = 1
    slow = MaternSDE(hypers["slow_sd"] ** 2, hypers["slow_ell"], order=0)
    # today (pyrox-ssm)
    # yearly wave: a constant and 2 undamped oscillators, d = 6
    season = PeriodicSDE(
        hypers["wave_sd"] ** 2, hypers["wave_ell"], 365.25, n_harmonics=2
    )
    # today (pyrox-ssm)
    # F = blkdiag(F_quick, F_slow, F_season)
    return SumSDE((quick, slow, season))


def model_transport() -> None:
    # θ_j ~ LogNormal(log θ_j⁽⁰⁾, 1)
    hypers = {
        name: numpyro.sample(name, dist.LogNormal(jnp.log(value), 1.0))
        for name, value in TRANSPORT_INIT.items()
    }
    # mean transport ~ 𝒩(32, 5²), in Sv
    level = numpyro.sample("level", dist.Normal(32.0, 5.0))
    # today (pyrox-ssm)
    # z_{k+1} = A_k z_k + q_k,  f_k = level + H z_k
    transport_prior = MarkovGPPrior(
        transport_sde(hypers), day, mean_fn=lambda t: 0.0 * t + level
    )
    # today (pyrox-ssm)
    # log p(y ∣ θ), where a day without a reading is predicted but not scored
    markov_gp_factor(
        "y", transport_prior, transport, hypers["noise"] ** 2, mask=measured
    )
```
:::

| Quantity | Symbol | Value or prior | Unit |
|:--|:--|--:|:--|
| Free hyperparameters: three sizes, three lengthscales, noise, mean | $J$ | 8 | — |
| Size of the quick, slow and yearly pieces |  | LogNormal around 2, 2, 1 | Sv |
| Lengthscale of the quick and slow pieces |  | LogNormal around 5, 60 | days |
| Lengthscale of the yearly wave (how wiggly its shape is) |  | LogNormal around 1 | — |
| Noise | $\sigma_n$ | LogNormal around 0.1 | Sv |
| Mean level |  | Normal, 32 ± 5 | Sv |

Every LogNormal has a width of 1 in log space, so it allows about a factor of seven in each direction. The likelihood is Gaussian noise. With a dense covariance, this record would need a 13,495 × 13,495 matrix, which is 1.5 GB in 64-bit numbers, for every score. The filter carries 9 numbers and their covariance instead.

### Second example: The model we give the CO₂ record

For CO₂ we start from the kernel of @lalchand2019, a sum of four parts: a slow trend, a yearly cycle that may drift, swings that last a few years, and errors that carry over from month to month.

Only the squared-exponential pieces lack a rational spectrum, so each is replaced by its nearest Markov relative. The table is the whole cost of moving to this form.

| Piece | Moment form | State-space form | State size |
|:--|:--|:--|:--|
| Trend | SE | Matérn-5/2 | 3 |
| Seasonal | SE × periodic | Matérn-1/2 × periodic (6 harmonics) | 1 × 14 |
| Medium term | RQ | Matérn-3/2 | 2 |
| Short term | SE | Matérn-1/2 | 1 |
| **Total** | 545 × 545 Gram | sum of four SDEs | **20** |

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Free hyperparameters (kernel + noise) | $J$ | 11 | — |
| State dimension of the Markov kernel | $d$ | 20 | — |

The likelihood is Gaussian noise. The two weather records get smaller kernels: the rain has one Matérn-1/2 and a yearly wave, so $d = 7$, and the station has a slow Matérn-3/2 and a quick Matérn-1/2, so $d = 3$.

(gp-state-space-map)=
## Every scheme on one map

Here is where every scheme of the next three parts sits in pyrox-ssm. The rows are the outer problem ($\gvect{\theta}$) and the columns the inner one ($\vect{f}$), as in the [moment form](#gp-moment), with every dense object swapped for its Kalman counterpart.

| θ ↓ · f → | Exact (Gaussian lik.) | Gaussian sites (non-Gaussian lik.) | Sampled | Sparse variational |
|:--|:--|:--|:--|:--|
| **Fixed** | `MarkovGPPrior.condition` | `condition_nongauss` + `LaplaceMarkovInference`, `GaussNewtonMarkovInference`, `PosteriorLinearizationMarkov`, `ExpectationPropagationMarkov` | `markov_gp_sample` | `SparseMarkovGPPrior` + a guide |
| **ML-II / MAP-II** | `markov_gp_factor` + SVI | `markov_laplace_factor` + SVI | — | `sparse_markov_factor` + SVI |
| **Ensemble of MAPs** | `pyrox.inference.ensemble_map` | same, on `log_marginal_approx` | — | — |
| **NUTS** | `markov_gp_factor` + `NUTS` | `markov_laplace_factor` + `NUTS` | `markov_gp_innovations_sample` + `NUTS` | — |
| **VI (MF / FR)** | `markov_gp_factor` + `AutoNormal` / `AutoMultivariateNormal` | `markov_laplace_factor` + autoguide | autoguide on innovations and $\gvect{\theta}$ | — |

(gp-state-space-which)=
## Which one to use

| Situation | Use | Why |
|:--|:--|:--|
| Long 1-D record, Gaussian noise, few hyperparameters | `markov_gp_factor` + NUTS | exact evidence in $O(N d^3)$; full posterior over $\gvect{\theta}$ |
| Many hyperparameters, need a quick answer | ML-II, then an ensemble | seconds per fit; the ensemble catches period multimodality |
| Non-Gaussian, smooth likelihood | `markov_laplace_factor` + NUTS | INLA on a Markov prior, still linear in $N$ |
| Outliers, heavy tails | `ExpectationPropagationMarkov` | cavity averaging softens a reading in the tail; check `converged` |
| Weak data, strongly non-Gaussian | joint NUTS on innovations | non-centred, no Laplace error |
| Very long or streaming record | `SparseMarkovGPPrior` + SVI | cost set by $M$, mini-batchable |

(gp-state-space-forms)=
## The same method in the other forms

These pages store a short state and carry it through time, which suits one long record. The other three forms store the same GP differently, so what changes is the price of a score, and how much structure you have to assume:

- **[1 Moment](#gp-moment)**: the full covariance, any kernel
- **[2 Precision](#gp-precision)**: its sparse inverse, on a lattice
- **[3 Spectral](#gp-spectral)**: a sum of waves with random weights
