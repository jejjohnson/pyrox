---
title: "2 · Gaussian noise: filter out the signal, then the kernel"
subtitle: "Fully Bayesian Gaussian processes · state-space form"
short_title: "Gaussian noise"
description: "Fully Bayesian GP regression with Gaussian noise in the state-space form: the Kalman filter's evidence, ML-II, ensembles, NUTS and variational inference, the Florida Current with its gaps filled, and CO₂ forecast 15 years ahead."
label: "gp-state-space-gaussian"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "state-space form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  ELBO: Evidence lower bound
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  SE: Squared exponential
  RTS: Rauch-Tung-Striebel
---

+++ {"part": "abstract"}

With Gaussian noise one pass of the Kalman filter gives the exact score. We derive it, run five schemes on it, fill the gaps of the cable in the Florida Current, and forecast 15 years of CO₂.

+++

This is the setting of @lalchand2019, in the new form. With a Gaussian likelihood the {term}`Kalman filter <Kalman filter>` integrates the latent states out exactly, one step at a time, and returns $\log p(\vect{y} \mid \gvect{\theta})$. The plan is to derive that {term}`evidence <Marginal likelihood>`, then go through the same five outer schemes as the [moment form](#gp-moment), and end with the predictive mixture, computed by a {term}`smoother <Smoother>` instead of a dense solve.

:::{prf:assumption} Gaussian likelihood
:label: gp-state-space-a1
:enumerator: A1
Let's assume the observations are the {term}`latent function <Latent function>` plus independent Gaussian noise. For a monthly CO₂ mean, the measurement and averaging error is small and roughly symmetric, so this is a fair model.

$$
y_k = \mat{H} \vect{z}_k + \varepsilon_k
$$

$$
\varepsilon_k \sim \mathcal{N}(0, \sigma_n^2)
$$
:::

:::{aside}
**A1 breaks** for counts, outliers or labels; then use [Part 3](#gp-state-space-sites) or [Part 4](#gp-state-space-joint).
:::

(gp-state-space-step-5)=
### Step 5: The evidence by prediction errors

Uses [A1](#gp-state-space-a1).

The chain rule splits the joint density of the data into one-step-ahead predictive densities, and with [A1](#gp-state-space-a1) each is Gaussian, so the filter's predict and update give:

$$
\bar{\vect{z}}_k = \mat{A}_{k-1} \vect{m}_{k-1}
$$

$$
\bar{\mat{P}}_k = \mat{A}_{k-1} \mat{P}_{k-1} \mat{A}_{k-1}^\top + \mat{Q}_{k-1}
$$

$$
v_k = y_k - \mat{H} \bar{\vect{z}}_k
$$

$$
S_k = \mat{H} \bar{\mat{P}}_k \mat{H}^\top + \sigma_n^2
$$

$$
\vect{m}_k = \bar{\vect{z}}_k + \bar{\mat{P}}_k \mat{H}^\top S_k^{-1} v_k
$$

$$
\mat{P}_k = \bar{\mat{P}}_k - \bar{\mat{P}}_k \mat{H}^\top S_k^{-1} \mat{H} \bar{\mat{P}}_k
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \sum_{k=1}^{N} \left( \frac{v_k^2}{S_k} + \log S_k + \log 2\pi \right)
$$ (gp-state-space-eq-score)

The last line is the moment form's $-\frac{1}{2} \vect{y}^\top \mat{C}_\theta^{-1} \vect{y} - \frac{1}{2} \log \det \mat{C}_\theta$ written as a sum: the {term}`innovations <Innovation>` $v_k / \sqrt{S_k}$ are $\vect{y}$ {term}`whitened <Whitening>` by the Cholesky factor of $\mat{C}_\theta$, computed recursively. Each step is $O(d^3)$ with $d = 20$, against one $O(N^3)$ factor with $N = 545$, so the filter wins once the record is long enough (about a thousand points, see [the budget](#gp-state-space-budget)). On the transport, with $d = 9$ and $N = 14{,}899$, one score with its gradient takes 0.3 seconds. And since the filter is a scan, JAX differentiates through it in reverse mode. In pyrox this is `MarkovGPPrior.log_marginal`, which `markov_gp_factor` registers as a NumPyro factor.

:::{prf:algorithm} One exact score by the Kalman filter
:label: gp-state-space-alg-filter

**Input:** the transitions $\mat{A}_k$, $\mat{Q}_k$ and the stationary covariance $\mat{P}_\infty$ of one kernel, the noise $\sigma_n^2$, the record $\vect{y}$.

1. Start from what we know before any reading: a mean of zero and the covariance $\mat{P}_\infty$.
2. For each time $k = 1, \dots, N$, in order:
   1. Predict the {term}`state <State>` from the one before, $\bar{\vect{z}}_k$ and $\bar{\mat{P}}_k$.
   2. If there is no reading, keep the prediction and go to the next time.
   3. Compare it with the reading: the innovation $v_k$ and its variance $S_k$.
   4. Add $-\frac{1}{2}(v_k^2 / S_k + \log S_k + \log 2\pi)$ to the score.
   5. Correct the state towards the reading, $\vect{m}_k$ and $\mat{P}_k$.

**Output:** the score, [Eq. %s](#gp-state-space-eq-score), and the filtered states that the smoother starts from.
:::

(gp-state-space-step-6)=
### Step 6: The posterior in the unconstrained space

Uses [A2](#gp-state-space-a2).

Nothing changes here from the moment form, which is the point of keeping the inner and outer problems apart:

$$
\log p(\gvect{\psi} \mid \vect{y}) = \log p(\vect{y} \mid \exp(\gvect{\psi})) + \log p_\theta(\exp(\gvect{\psi})) + \sum_{j=1}^{J} \psi_j + \mathrm{const}
$$ (gp-state-space-eq-posterior)

:::{dropdown} Code: the shared model

```python
# Shapes: N_obs = 545; J = 11 hyperparameters


def model_bayes() -> None:
    # θ_j ~ LogNormal(log θ_j⁽⁰⁾, 3)
    hypers = {
        name: numpyro.sample(name, dist.LogNormal(jnp.log(value), 3.0))
        for name, value in INIT.items()
    }
    # today (pyrox-ssm)
    # log p(y ∣ θ) = ∑_k log 𝒩(y_k ∣ H z̄_k, S_k), by the Kalman filter
    markov_gp_factor(
        "y", MarkovGPPrior(co2_sde(hypers), train_t), train_y, hypers["noise_var"]
    )
```
:::

:::{prf:assumption} Positive hyperparameters live in log space
:label: gp-state-space-a2
:enumerator: A2
Let's assume every hyperparameter is positive, with an independent vague log-normal prior, $\psi_j = \log \theta_j \sim \mathcal{N}(\log \theta_j^{(0)}, 3^2)$, centred on the starting values of @rasmussen2006. That is the prior for CO₂. The transport and the rain use a standard deviation of 1 instead of 3, around the starting values in their own code. NumPyro samples in $\gvect{\psi}$ and adds the Jacobian.

$$
\theta_j \sim \mathrm{LogNormal}(\log \theta_j^{(0)}, 3)
$$
:::

:::{aside}
**A2 breaks** for the period of the seasonal oscillator if its prior lets it wander far from one year: the evidence is then multimodal in $p$, and a tight prior on the period is the practical fix.
:::

(gp-state-space-step-7)=
### Step 7: ML-II and MAP-II

{term}`ML-II <ML-II>` maximises the filter's evidence alone, and {term}`MAP-II <MAP-II>` adds the log prior, so we will have:

$$
\hat{\gvect{\theta}}_{\text{ML}} = \arg\max_{\gvect{\theta}} \sum_{k} \log \mathcal{N}(y_k \mid \mat{H} \bar{\vect{z}}_k, S_k)
$$

:::{dropdown} Code: ML-II and prediction

```python
# Shapes: N_obs = 545; N_test = 187 test months


def model_ml2() -> None:
    # θ as positive param sites
    hypers = {
        name: numpyro.param(
            name, jnp.asarray(value), constraint=dist.constraints.positive
        )
        for name, value in INIT.items()
    }
    # today (pyrox-ssm)
    # log p(y ∣ θ) by the Kalman filter
    markov_gp_factor(
        "y", MarkovGPPrior(co2_sde(hypers), train_t), train_y, hypers["noise_var"]
    )


def empty_guide() -> None:
    return None


# θ̂_ML = argmax_θ ∑_k log 𝒩(y_k ∣ H z̄_k, S_k)
ml2_fit = SVI(model_ml2, empty_guide, optax.adam(0.02), Trace_ELBO()).run(
    jr.key(0), 2000
)
ml2_hypers = ml2_fit.params
# today (pyrox-ssm)
# filter and RTS smoother on the training times, at θ̂
markov_post = MarkovGPPrior(co2_sde(ml2_hypers), train_t).condition(
    train_y, ml2_hypers["noise_var"]
)
# today (pyrox-ssm)
# H m_*, H P_* Hᵀ at the test times
# → (N_test,), (N_test,)
pred_mean, pred_var = markov_post.predict(test_t)
```
:::

On the three-year window of the transport, 1000 Adam steps take 32 seconds and give a quick piece of 3.1 Sv over 3.9 days. For the whole record we read the best settings from an earlier fit (28 seconds with a quasi-Newton search), and our score at those settings is the same, −20,575.01 nats.

On CO₂ the 2000 Adam steps take about 3 minutes on one core and reach $\log p(\vect{y} \mid \hat{\gvect{\theta}}) = 1455.7$. The fitted seasonal decay is 1903 years, which is to say the Markov fit finds no decay at all in the seasonal amplitude (the moment form found 90 years with the original kernel), and the trend {term}`lengthscale <Lengthscale>` is 78 years. The 15-year extrapolation has an RMSE of 2.37 ppm and an NLPD of 1.93, against 4.21 ppm for the moment form's ML-II with the original kernel. The difference is the kernel, not the form: a Matérn-5/2 trend extrapolates its last slope further than an SE trend does, which happens to suit the accelerating CO₂ curve.

(gp-state-space-step-8)=
### Step 8: An ensemble of MAPs

Exactly as in the moment form, several MAP fits from different starts give a small set of points whose spread is a cheap proxy for the posterior spread:

$$
\{\hat{\gvect{\theta}}^{(r)}\}_{r=1}^{R}
$$

$$
\hat{\gvect{\theta}}^{(r)} = \arg\max_{\gvect{\theta}} \log p(\vect{y} \mid \gvect{\theta}) + \log p(\gvect{\theta}) \quad \text{from start } r
$$

With a Kalman evidence each fit takes about 3 minutes on CO₂, so a handful of restarts is affordable; `pyrox.inference.ensemble_map` vmaps them. The ensemble matters most for the period and the seasonal decay, whose evidence has several local optima.

::::{dropdown} The algorithm, from the moment form
:::{embed} #gp-moment-alg-ensemble
:::
::::

(gp-state-space-step-9)=
### Step 9: NUTS on the filter's evidence

Uses [A2](#gp-state-space-a2).

NUTS needs the log posterior and its gradient, and both come from one forward filter pass and its reverse-mode adjoint, so we will have:

$$
\nabla_{\gvect{\psi}} \log p(\gvect{\psi} \mid \vect{y}) = \nabla_{\gvect{\psi}} \sum_{k} \log \mathcal{N}(y_k \mid \mat{H} \bar{\vect{z}}_k, S_k) + \nabla_{\gvect{\psi}} \log p(\gvect{\psi})
$$

:::{dropdown} Code: NUTS over θ

```python
# Shapes: S = 150 draws; J = 11

# θ⁽ˢ⁾ ~ p(θ ∣ y); the latent path is filtered out at every leapfrog step
nuts = MCMC(
    NUTS(
        model_bayes,
        max_tree_depth=6,
        init_strategy=init_to_value(values=ml2_hypers),
    ),
    num_warmup=150,
    num_samples=150,
)
nuts.run(jr.key(1))
```
:::

Each gradient is one reverse pass through a 545-step scan over 20 × 20 matrices, about 87 ms on one core. However, NUTS still needs up to ${2}^6 - 1 = 63$ gradients per draw at tree depth 6, and with eleven {term}`hyperparameters <Hyperparameters>` on very different scales the warm-up is slow: a 150/150 run on CO₂ had not finished after 15 minutes, and I stopped it. So for CO₂ we use VI to get a distribution, and NUTS runs on the window of the transport, where a score takes 45 ms. There, 300 warm-up steps and 500 draws took 13,900 scores and 8.4 minutes, without a divergence.

:::{prf:assumption} Gaussian family in log space
:label: gp-state-space-a4
:enumerator: A4
Let's also assume the posterior over $\gvect{\psi}$ is close to a Gaussian, with a full covariance ({term}`full-rank <Full-rank>`) or a diagonal one ({term}`mean-field <Mean-field>`).

$$
q(\gvect{\psi}) = \mathcal{N}(\vect{m}, \mat{L}\mat{L}^\top)
$$
:::

:::{aside}
**A4 breaks** for the period's multimodality and for ridges between a variance and a lengthscale; then use NUTS or an ensemble.
:::

(gp-state-space-step-10)=
### Step 10: Mean-field and full-rank VI

Uses [A4](#gp-state-space-a4).

The ELBO needs only the log joint at sampled $\gvect{\psi}$, which the filter gives, so the autoguides work unchanged:

$$
\mathcal{L}(q) = \mathbb{E}_{q(\gvect{\psi})}\left[ \log p(\vect{y} \mid \exp(\gvect{\psi})) + \log p(\gvect{\psi}) \right] + \mathbb{H}[q]
$$ (gp-state-space-eq-elbo)

:::{dropdown} Code: mean-field and full-rank VI

```python
# Shapes: S = 50 draws

# q(ψ) = 𝒩(m, L Lᵀ), L full (AutoNormal for diagonal L)
guide = AutoMultivariateNormal(model_bayes)
# max_q 𝔼_q[log p(y, ψ)] + ℍ[q]
vi_fit = SVI(model_bayes, guide, optax.adam(0.01), Trace_ELBO()).run(
    jr.key(2), 2000
)
# ψ⁽ˢ⁾ ~ q(ψ)
# → {site: (S,)}
vi_draws = guide.sample_posterior(jr.key(3), vi_fit.params, sample_shape=(50,))
```
:::

On the window of the transport each fit takes about 46 seconds for 1000 steps, and 5 minutes on the whole record. The posteriors are drawn next to each other [further down](#gp-state-space-solved).

On CO₂ each fit takes 3 to 4 minutes for 2000 steps. The mean-field fit gives a trend lengthscale of 104 years (90 % interval 68 to 158) and a period of 0.9986 years (0.9905 to 1.0067); the full-rank fit widens the trend interval to 51 to 263 years. The predictive mixtures have RMSEs of 2.82 ppm (mean-field) and 3.54 ppm (full-rank), NLPDs of 2.17 and 2.19, so both are worse than the ML-II point here. Practically speaking, the period is part of the reason: its draws spread over about 0.8 % on each side, and after 15 years that shifts the seasonal cycle by up to a month and a half, which the averaging over draws turns into a blurred seasonal cycle. A tighter prior on the period ([A2](#gp-state-space-a2)) is the fix.

(gp-state-space-step-11)=
### Step 11: The predictive mixture by smoothing

Uses [A1](#gp-state-space-a1).

For each draw $\gvect{\theta}_s$, the test times are merged into the training grid with their observations masked, the filter and RTS smoother run once, and the smoothed state at a test time gives its Gaussian predictive, so we will have:

$$
p(f_* \mid \vect{y}) \approx \frac{1}{S} \sum_{s=1}^{S} \mathcal{N}\left( f_* \mid \mat{H} \vect{m}^{s}_{*}, \mat{H} \mat{P}^{s}_{*} \mat{H}^\top \right)
$$ (gp-state-space-eq-mixture)

where $\vect{m}^s_*$, $\mat{P}^s_*$ are the smoothed state moments at $t_*$ under $\gvect{\theta}_s$. The variance decomposition is the moment form's (mean of the variances plus variance of the means). Extrapolating 15 years past the data is just 187 masked steps of prediction, so the smoother's cost grows with $N + N_*$ rather than with $N N_*$.

:::{prf:algorithm} The averaged forecast by smoothing
:label: gp-state-space-alg-average

**Input:** $S$ draws $\gvect{\theta}_s$, the record, the new times.

1. Merge the new times into the record, marked as times without a reading.
2. For each draw $\gvect{\theta}_s$:
   1. Run the filter forwards over all the times.
   2. Run the smoother backwards, so that each state also knows what came after it.
   3. Read the mean and the variance of the signal at the new times, $\mat{H}\vect{m}^s_*$ and $\mat{H}\mat{P}^s_*\mat{H}^\top$.
3. Average the $S$ Gaussians ([Eq. %s](#gp-state-space-eq-mixture)).

**Output:** a mean and a variance at each new time.
:::

(gp-state-space-solved)=
### Running example: The Florida Current on every day, readings or not

We now have everything we need to solve the Gaussian case: the score ([Step 5](#gp-state-space-step-5)), a way of finding or drawing kernels ([Steps 7 to 10](#gp-state-space-step-7)) and the average over them ([Step 11](#gp-state-space-step-11)). We start with the hole in the record. From October 1998 to June 2000 the cable gave no reading, and the smoother still has something to say about those 605 days.

The curve is an average over 50 draws of the kernel's settings by full-rank VI, on the whole record. The kernel keeps its form, and each draw is one plausible set of its 8 settings (sizes, lengthscales, noise, mean). We run the smoother once per draw and average the curves, like the 50 members of an ensemble forecast where each member has slightly different physics parameters.

::::{figure}
:label: fig-gp-state-space-tr-hole

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "tr-hole",
  "alt": "The transport around its longest gap: the smoothed curve follows the readings, falls back to the season inside the gap, and its band opens"
}
:::

It opens on the longest gap; zoom out to see all forty years. Where the cable works, the curve follows it. In the hole it falls back to the season within a few months, and the band opens to ±5.3 Sv, which is how much the transport varies around its season.
::::

We never told the filter to treat the hole in a special way. It keeps predicting, day after day, without an update, and its covariance grows until it reaches the stationary one (the limit $\Delta_k \to \infty$ in the [check](#gp-state-space-check)).

Next, the part this form is for: the same filter and one posterior of the kernel per method. NUTS gets the window of three years, and VI gets both the window and the whole record.

::::{figure}
:label: fig-gp-state-space-p-fast

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-fast", "title": "Quick piece: whole record on the left, window on the right", "alt": "Posterior densities of the lengthscale of the quick piece. On the whole record they are narrow and centred on 3.0 days. On the window they are wider and centred on 3.9 days. Mean-field VI is narrower than full-rank VI and NUTS"
    },
    {
      "name": "p-slow", "title": "Slow piece: window on the left, whole record on the right", "alt": "Posterior densities of the size of the slow piece. On the window they are wide and near 0.4 sverdrups, on the whole record near 1.9"
    }
  ],
  "legend": [
    ["f4", "mean-field VI"],
    ["f3", "full-rank VI"],
    ["f2", "NUTS"],
    ["f1", "ML-II (whole record: dashed)"]
  ]
}
:::

Both panels hold two groups of curves. The two groups barely touch, although the window is a part of the record.
::::

| Method | Quick, days | Quick, Sv | Slow, days | Slow, Sv | Time |
|:--|--:|--:|--:|--:|--:|
| **The window**, 1,096 days |  |  |  |  |  |
| ML-II, 1,000 steps | 3.9 | 3.1 | 520 | 0.14 | 32 s |
| Mean-field VI, 1,000 steps | 3.9 \[3.8, 4.1\] | 3.1 \[3.0, 3.2\] | 140 \[42, 430\] | 0.33 \[0.16, 0.71\] | 45 s |
| Full-rank VI, 1,000 steps | 4.0 \[3.7, 4.2\] | 3.1 \[2.9, 3.3\] | 130 \[30, 540\] | 0.35 \[0.14, 0.91\] | 47 s |
| NUTS, 300 + 500 draws | 4.0 \[3.7, 4.2\] | 3.1 \[2.9, 3.4\] | 120 \[32, 560\] | 0.37 \[0.12, 0.89\] | 8.4 min |
| **The whole record**, 14,899 days |  |  |  |  |  |
| ML-II, from the earlier fit | 3.0 | 2.6 | 85 | 1.9 | 28 s |
| Mean-field VI, 1,000 steps | 3.0 \[3.0, 3.0\] | 2.6 \[2.5, 2.6\] | 87 \[75, 100\] | 1.9 \[1.8, 2.0\] | 4.8 min |
| Full-rank VI, 1,000 steps | 3.0 \[2.9, 3.1\] | 2.6 \[2.5, 2.7\] | 87 \[70, 110\] | 1.9 \[1.7, 2.1\] | 5.4 min |

Brackets hold 90 % of the posterior. On the window, full-rank VI and NUTS agree on the quick piece, and mean-field VI is again too sure of itself, because the size and the lengthscale of the quick piece rise and fall together (their correlation is 0.91 in log space) and mean-field VI cannot represent that. NUTS had no divergences. On the whole record it would need the same number of scores, each about ten times dearer, so we left it at VI.

The slow piece is where a distribution beats a point. Three years hold only a few swings of several weeks, so NUTS says that its size can be anything from 0.1 to 0.9 Sv and its memory anything from a month to a year and a half. ML-II picks 0.14 Sv and 520 days and says nothing about the rest.

However, no method warns us that the window and the record disagree. The kernel is stationary, so it assumes that 1998 and 2011 behave alike, and they don't: averaged over 60 days, the transport varied by 2.6 Sv around its season in 1998 to 2000 and by 1.4 Sv in the window. The day-to-day jumps of the 1990s were also up to one and a half times larger. The posterior of the whole record is narrow because it has many days, not because one kernel fits all of them. Averaging over the settings covers what we do not know about $\gvect{\theta}$, and it does not cover a wrong assumption about the kernel.

### What these numbers say about the current

The state has a second use. Its 9 numbers belong to the three pieces of the kernel, so after one smoother pass we can read each piece off by itself, in Sv.

::::{figure}
:label: fig-gp-state-space-tr-parts

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "tr-wave",
  "alt": "The yearly wave of the transport, highest in July and lowest in November, with a narrow band"
}
:::

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "tr-parts",
  "alt": "The slow piece and the quick piece of the transport, in Sv"
}
:::

The record split into its pieces, at the settings of the earlier fit. The band of the yearly wave holds 90 % of the 50 draws. The three pieces add up to the readings, to within 0.001 Sv.
::::

Here is what the settings mean, with full-rank VI on the whole record:

- **Quick piece: 2.6 Sv \[2.5, 2.7\] over 3.0 days \[2.9, 3.1\].** Two days 2.9 days apart still have a correlation of one half in this piece, and after a week and a half almost nothing is left. That is the time that a cold front or a passing eddy takes. It is the largest piece, so most of what the cable sees from day to day is weather.
- **Slow piece: 1.9 Sv \[1.7, 2.1\] over 87 days \[70, 110\].** Its memory halves in two months. These are the swings that would leak into a climate signal if we averaged over a season only.
- **Yearly wave: 3.0 Sv from trough to peak.** The current is strongest in July and weakest in November, which the monthly means in the fact table already hint at. It is only a tenth of the transport.
- **Noise: 0.015 Sv \[0.007, 0.031\].** That is practically zero, and the cable is not that good. NOAA smooths the readings over a few days before filing them, so there is no independent error left from one day to the next. What remains of the instrument's error sits inside the quick piece, so we should not read 0.015 Sv as the accuracy of the cable.
- **Mean: 31.7 Sv \[30.6, 32.8\].** It is less certain than a plain average of 13,495 days would suggest, because the constant term of the yearly wave can trade places with it.

Does the average over the settings change the curve? Where there are readings, never by more than 0.001 Sv. In the gaps it moves by up to 0.03 Sv, against a band of ±5.3 Sv. With this many days, the settings are known well enough that one best kernel gives the same answer. The CO₂ record, next, is where the choice matters.

(gp-state-space-solved-co2)=
### Second example: The CO₂ record, forecast 15 years ahead

Now the CO₂ record, with the same steps. Here are the forecasts next to the 187 months we kept back.

The methods differ in how many settings they forecast with. The kernel always has the same form, but its 11 settings $\gvect{\theta}$ (trend lengthscale, period, noise and so on) are uncertain. ML-II keeps the single best set and makes one forecast. VI gives a whole distribution over the settings, so we draw 50 sets from it, run the smoother once with each, and average the 50 forecasts. It is the same 50-member ensemble as above.

::::{figure}
:label: fig-gp-state-space-co2-sol

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "co2-sol",
  "alt": "Forecasts of CO₂ over the 15 years kept back: ML-II and full-rank VI both end a few ppm below the measurements, inside their bands"
}
:::

Both forecasts carry the last slope on for a while and then let it fade, so they end 6 to 8 ppm too low. Both bands contain every month we kept back, so they are wider than the 95 % we asked for.
::::

Next, the same filter and the same data, and one posterior of the kernel per method. We show the two settings that matter most for a forecast, which are how long the trend remembers and how long a year is.

::::{figure}
:label: fig-gp-state-space-p-ell

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-ell", "title": "Posterior of the trend's lengthscale", "alt": "Posterior density of the trend lengthscale. Mean-field VI peaks near 95 years. Full-rank VI is about twice as wide, from 50 to 260 years. ML-II is a line at 78 years. The record is 45 years long"
    },
    {
      "name": "p-per", "title": "Posterior of the period", "alt": "Posterior density of the period. Both VI fits spread over about 0.8 percent on each side of one year. ML-II is a line at 0.9996 years"
    }
  ],
  "legend": [
    ["f4", "mean-field VI"],
    ["f3", "full-rank VI"],
    ["f1", "ML-II"],
    ["ink", "exactly one year, dashed"]
  ]
}
:::

Left: the grey area is the length of the training record. Every method puts the lengthscale past it. Right: the two VI fits are nearly the same, and their spread looks small, but the forecast has to count 15 periods in a row.
::::

| Method | Trend lengthscale, yr | Period, days | Noise SD, ppm | RMSE, ppm | NLPD |
|:--|--:|--:|--:|--:|--:|
| ML-II, the best settings only | 78 | 365.1 | 0.13 | 2.37 | 1.93 |
| Mean-field VI, 50 draws of the settings | 104 \[68, 158\] | 364.7 \[362, 368\] | 0.15 \[0.13, 0.17\] | 2.82 | 2.17 |
| Full-rank VI, 50 draws of the settings | 114 \[51, 263\] | 364.3 \[361, 367\] | 0.14 \[0.12, 0.17\] | 3.54 | 2.19 |

Brackets hold 90 % of the posterior, and the number in front is its median. Full-rank VI gives the trend about twice the spread of mean-field, because it can let the variance and the lengthscale grow together. We did not get a NUTS posterior on this record ([Step 9](#gp-state-space-step-9)), so we cannot say which of the two is closer to the truth.

### What these numbers say about CO₂

The state has a second use. Its 20 numbers belong to the four parts of the kernel, so after one smoother pass we can read each part off by itself, in ppm. The trend's state even holds its slope, so the growth rate comes for free.

::::{figure}
:label: fig-gp-state-space-co2-parts

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "co2-parts",
  "alt": "The CO₂ record split into its trend, the slope of the trend, the yearly cycle and the swings over a few years"
}
:::

The record split into its parts, at the ML-II kernel. The fourth part (month to month, about 0.14 ppm) is too small to draw. The parts and a residual of 0.06 ppm add up to the record.
::::

Here is what the settings mean, with ML-II first and full-rank VI in brackets:

- **Trend: lengthscale 78 years \[51, 263\].** It is longer than the 45-year record, so the data never see the trend turn around. What they do pin down is its slope, which went from 0.7 ppm per year around 1960 to 1.9 in 2003. That is why the settings can disagree by a factor of five while the forecasts stay within 3 ppm of each other.
- **Period: 365.1 days \[361, 367\].** The land plants of the northern hemisphere breathe in every summer, so we know this should be one year. The posterior is only sure to about 0.8 %, and after 15 years that moves the cycle by up to a month and a half.
- **Yearly cycle: ±3 ppm, and it hardly drifts.** Its memory is 1,900 years for ML-II and 434 years \[345, 550\] for VI, which both mean "nearly the same shape every year". It still grows a little, from 5.6 ppm peak to trough in the first year to 6.2 in the last.
- **Swings: 0.5 ppm over 1.2 years \[1.0, 1.6\].** These are the years when land and ocean took up more or less carbon than usual. The high years around 1973 and 1988 come with El Niño, and the low of 1993 comes after the eruption of Pinatubo.
- **Noise: 0.13 ppm \[0.12, 0.17\].** What one monthly mean does on its own. It is about 2 % of the yearly cycle, so this is a very clean record.

So averaging over the settings does not help the forecast here, and ML-II wins. A tide gauge would behave the same way: if we let the tidal period vary, a tiny error grows into a wrong phase after enough cycles, however good the rest of the model is. We know the length of a year, so we should tell the model.
