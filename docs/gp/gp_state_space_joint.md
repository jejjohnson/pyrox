---
title: "4 · Other likelihoods, with the kernel unknown too"
subtitle: "Fully Bayesian Gaussian processes · state-space form"
short_title: "Both at once"
description: "Inferring the kernel's settings of a state-space GP with a non-Gaussian likelihood: the Laplace evidence, joint sampling on whitened innovations, and sparse Markov variational inference, on daily rain in Madrid."
label: "gp-state-space-joint"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "state-space form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  SVGP: Sparse variational Gaussian process
  SVI: Stochastic variational inference
  INLA: Integrated nested Laplace approximation
  SDE: Stochastic differential equation
---

+++ {"part": "abstract"}

Now the kernel's settings move again. We put the approximate score of Part 3 inside the schemes of Part 2, sample the whole path with the settings, or compress it into a few inducing times, and end with the chance of rain in Madrid on each day.

+++

Now we put the {term}`hyperparameters <Hyperparameters>` back. There are three ways to do it: plug the approximate {term}`evidence <Marginal likelihood>` of [Part 3](#gp-state-space-sites) into the outer schemes of [Part 2](#gp-state-space-gaussian) (INLA on a Markov prior), sample the latent path jointly with $\gvect{\theta}$ through its {term}`whitened <Whitening>` {term}`innovations <Innovation>`, and compress the path to a few {term}`inducing times <Inducing time>` with a variational bound.

(gp-state-space-step-15)=
### Step 15: Laplace evidence inside NUTS

Uses [A5](#gp-state-space-a5).

::::{dropdown} Assumption A5, from Part 3
:::{embed} #gp-state-space-a5
:::
::::

The Laplace evidence at the mode $\hat{\vect{f}}$ replaces the exact one, and its gradient with respect to $\gvect{\theta}$ is implicit at the fixed point, so we will have:

$$
\log p(\vect{y} \mid \gvect{\theta}) \approx \log p(\vect{y} \mid \hat{\vect{f}}) - \frac{1}{2} \hat{\vect{f}}^\top \mat{K}_\theta^{-1} \hat{\vect{f}} - \frac{1}{2} \log \det (\mat{I} + \gmat{\Lambda} \mat{K}_\theta)
$$ (gp-state-space-eq-laplace-evidence)

Here every term comes from the Kalman {term}`smoother <Smoother>` at the mode, so the whole thing stays $O(N d^3)$. This is the INLA recipe on a Markov prior, and `markov_laplace_factor` registers it as a NumPyro factor that NUTS, SVI or an ensemble can use.

:::{dropdown} Code: Laplace evidence inside NUTS

```python
# Shapes: N_obs = 730 days of 2009 and 2010; d = 7; J = 5


def rain_prior():
    # θ_j ~ LogNormal(log θ_j⁽⁰⁾, 1)
    hypers = {
        name: numpyro.sample(name, dist.LogNormal(jnp.log(value), 1.0))
        for name, value in RAIN_INIT.items()
    }
    # log-odds of rain on an average day ~ 𝒩(-2, 2²)
    level = numpyro.sample("level", dist.Normal(-2.0, 2.0))
    # today (pyrox-ssm)
    # Matérn-1/2 for wet and dry spells, d = 1
    spells = MaternSDE(hypers["fast_sd"] ** 2, hypers["fast_ell"], order=0)
    # today (pyrox-ssm)
    # yearly wave, d = 6
    season = PeriodicSDE(
        hypers["wave_sd"] ** 2, hypers["wave_ell"], 365.25, n_harmonics=2
    )
    # today (pyrox-ssm)
    return MarkovGPPrior(
        SumSDE((spells, season)), rain_day, mean_fn=lambda t: 0.0 * t + level
    )


def model_lap() -> None:
    # today (pyrox-ssm)
    # log q(y ∣ θ): the Laplace evidence from the Kalman smoother at the mode
    markov_laplace_factor(
        "y",
        rain_prior(),
        bernoulli_lik,
        rained,
        strategy=LaplaceMarkovInference(),
        mask=rain_measured,
    )
```
:::

On the rain of 2009 and 2010, one score with its gradient takes about 0.3 seconds, and {term}`full-rank <Full-rank>` VI on it takes 4.7 minutes for 1000 steps. The posterior medians are swings of 1.8 in log-odds and a memory of 4.4 days for a wet or dry spell. NUTS runs on the same factor, but it needs dozens of these scores per draw. We stopped it after half an hour, because [Step 16](#gp-state-space-step-16) does the same job in less time and without the approximation.

(gp-state-space-step-16)=
### Step 16: Joint NUTS on whitened innovations

Sampling $\vect{f}$ directly gives the {term}`funnel <Funnel>` of the [moment form](#gp-moment). The state-space version of whitening is to sample the standardised process-noise innovations and run the transition forward, so we will have:

$$
\gvect{\varepsilon}_0, \dots, \gvect{\varepsilon}_{N-1} \sim \mathcal{N}(\vect{0}, \mat{I}_d)
$$

$$
\vect{z}_1 = \mat{P}_\infty^{1/2} \gvect{\varepsilon}_0
$$

$$
\vect{z}_{k+1} = \mat{A}_k \vect{z}_k + \mat{Q}_k^{1/2} \gvect{\varepsilon}_k
$$ (gp-state-space-eq-innovations)

:::{dropdown} Code: joint NUTS on whitened innovations

```python
# Shapes: N_obs = 730 days; d = 7; J = 5


def model_joint() -> None:
    # today (pyrox-ssm)
    # ε_k ~ 𝒩(0, I_d), z₁ = P_∞^½ ε₀, z_{k+1} = A_k z_k + Q_k^½ ε_k, f = H z
    # "eigh" because the yearly wave has no process noise: Q_k is singular
    # → (N_obs,)
    latent_f = markov_gp_innovations_sample("f", rain_prior(), sqrt="eigh")
    # y_k ~ Bernoulli(σ(f_k)), on the days with a reading
    rain_law = dist.Bernoulli(logits=latent_f).mask(rain_measured)
    numpyro.sample("obs", rain_law, obs=rained)
```
:::

This is a non-centred parameterisation in which $\gvect{\varepsilon}$ is a priori independent of $\gvect{\theta}$, and it is built in one scan. `markov_gp_innovations_sample` registers the innovations and returns $f(\vect{t})$; on the rainy days, joint NUTS over $(\gvect{\varepsilon}, \gvect{\theta})$, 5,115 numbers in all, takes 6.5 minutes for 500 warm-up steps and 1,000 draws, with one divergence. The medians are swings of 3.5 in log-odds and a memory of 2.4 days, so the spells are shorter and stronger than Laplace finds. We compare the two at the end of this part.

:::{prf:algorithm} Joint NUTS on whitened innovations
:label: gp-state-space-alg-joint

**Input:** the times, $\vect{y}$, the likelihood, an {term}`SDE <Linear SDE>` kernel with priors.

1. At every point $(\gvect{\varepsilon}, \gvect{\psi})$ that NUTS visits:
   1. Compute the transitions $\mat{A}_k$, $\mat{Q}_k$ at $\gvect{\theta} = \exp(\gvect{\psi})$.
   2. Run the {term}`state <State>` forwards from $\gvect{\varepsilon}_0$, adding one scaled innovation per step ([Eq. %s](#gp-state-space-eq-innovations)), and read the path $f(t_k) = \mat{H}\vect{z}_k$.
   3. Score it, $\sum_k \log p(y_k \mid f(t_k)) + \log \mathcal{N}(\gvect{\varepsilon} \mid \vect{0}, \mat{I}) + \log p(\gvect{\psi})$.
   4. Move $\gvect{\varepsilon}$ and $\gvect{\psi}$ together along the gradient of that score.
2. After warm-up, keep the path and the settings from each draw.

**Output:** draws of the path and of the settings, with no Gaussian approximation.
:::

:::{prf:assumption} A few inducing times summarise the function
:label: gp-state-space-a6
:enumerator: A6
Lastly, let's assume the function's values at $M$ inducing times $\mat{Z}$ carry almost all the information the data have about it. For a smooth signal sampled much more densely than its {term}`lengthscale <Lengthscale>`, this is fair.

$$
q(\vect{f}, \vect{u}) = p(\vect{f} \mid \vect{u}) q(\vect{u})
$$

$$
\vect{u} = f(\mat{Z})
$$
:::

:::{aside}
**A6 breaks** when the signal changes between inducing times; then add times or use the exact Markov GP, which is already linear in $N$.
:::

(gp-state-space-step-17)=
### Step 17: Sparse Markov VI

Uses [A6](#gp-state-space-a6).

The SVGP bound of the [moment form](#gp-moment) applies with the inducing covariance computed from the SDE, $k_\theta(\tau) = \mat{H} e^{\mat{F}_\theta \tau} \mat{P}_\infty \mat{H}^\top$, so we will have:

$$
\mathcal{L} = \sum_{k} \mathbb{E}_{q(f_k)}\left[ \log p(y_k \mid f_k) \right] - \mathrm{KL}\left( q(\vect{u}) \Vert p(\vect{u} \mid \gvect{\theta}) \right)
$$ (gp-state-space-eq-bound)

::::{dropdown} The algorithm, from the moment form
:::{embed} #gp-moment-alg-svgp
:::
::::

:::{dropdown} Code: sparse Markov VI

```python
# Shapes: N_obs = 730 days; N_ind = 147 inducing times, one every 5 days


def model_sparse() -> None:
    # σ, ℓ as positive param sites, ℓ in days, and the level b
    size = numpyro.param("fast_sd", 1.7, constraint=dist.constraints.positive)
    lengthscale = numpyro.param("fast_ell", 5.0, constraint=dist.constraints.positive)
    level = numpyro.param("level", -2.5)
    # q(v) = 𝒩(m_v, L_v L_vᵀ), whitened
    guide_mean = numpyro.param("u_mean", jnp.zeros(147))
    guide_tril = numpyro.param(
        "u_tril", 0.3 * jnp.eye(147), constraint=dist.constraints.lower_cholesky
    )
    # today (pyrox-ssm)
    # k_θ(τ) = H exp(F_θ τ) P_∞ Hᵀ at the inducing times Z
    sparse_prior = SparseMarkovGPPrior(
        MaternSDE(size**2, lengthscale, order=0), inducing_t
    )
    # today (pyrox-gp)
    # y_k ~ Bernoulli(σ(b + f_k)): the sparse prior has mean zero
    likelihood = px.DistLikelihood(
        lambda f, theta, data: dist.Bernoulli(logits=f + theta["level"]),
        theta={"level": level},
    )
    # today (pyrox-ssm)
    # ℒ = ∑_k 𝔼_q(f_k)[log p(y_k ∣ f_k)] - KL(q(u) ‖ p(u ∣ θ))
    sparse_markov_factor(
        "elbo",
        sparse_prior,
        px.WhitenedGuide(guide_mean, guide_tril),
        likelihood,
        rain_day,
        rained,
        integrator=gaussx_infer.GaussHermiteIntegrator(order=20),
        mask=rain_measured,
    )
```
:::

On the rainy days, with an inducing time every 5 days, the bound reaches ${-325.6}$ nats in 1000 Adam steps (1.7 minutes), with swings of 1.2 in log-odds and a memory of 20 days. We left the yearly wave out here. Every pair of a day and an inducing time needs its own $e^{\mat{F}_\theta \tau}$, and with the 7 numbers of the full state 2000 steps had not finished after half an hour, so we stopped them. As the bound is variational, these are type-II point estimates of $\gvect{\theta}$; a Bayesian $\gvect{\theta}$ would add `numpyro.sample` sites and an autoguide. For a single long record the exact Markov GP is usually cheaper than this, since it is already linear in $N$; the sparse version pays off for very long series or for streaming.

### Third example: The chance of rain in Madrid, day by day

Now the rainy days of 2009 and 2010, with everything in this part switched on: the path and all five settings are sampled together ([Step 16](#gp-state-space-step-16)).

::::{figure}
:label: fig-gp-state-space-rain-fit

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "rain-fit",
  "alt": "The chance of rain in Madrid on each day of 2009 and 2010, with a 90 percent band and the days it rained"
}
:::

The marks at the top and bottom are the data. The curve is the average over the draws, so it already includes that we do not know the settings. The wettest month is around the turn of the year 2010, when the chance of rain averages 56 % over thirty days. In August 2009 it is about 2 %.
::::

And here is the posterior of the settings when the path is handled in two ways: sampled (joint NUTS), or integrated out with Laplace sites (full-rank VI on the evidence of [Step 15](#gp-state-space-step-15)).

::::{figure}
:label: fig-gp-state-space-p-rell

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-rell", "title": "How long a spell is remembered", "alt": "Posterior densities of the lengthscale of a spell. Joint NUTS peaks near 2.2 days, Laplace near 4 days with a long tail to 10. The 30-year Laplace fit is at 5 days"
    },
    {
      "name": "p-rsd", "title": "How strongly the odds swing", "alt": "Posterior densities of the size of the swings in log-odds. Laplace peaks near 1.7, joint NUTS near 3 with a tail to 7. The 30-year Laplace fit is at 1.7"
    }
  ],
  "legend": [
    ["f3", "path sampled, joint NUTS"],
    ["f2", "path integrated out by Laplace"],
    ["f1", "best settings on all 30 years, by Laplace, dashed"]
  ]
}
:::

The data and the priors are the same. Only the treatment of the path differs, and it moves both settings.
::::

| Method | What happens to the path | Memory of a spell, days | Size of the swings, log-odds | Time |
|:--|:--|--:|--:|--:|
| Full-rank VI on the Laplace evidence ([Step 15](#gp-state-space-step-15)) | integrated out, through sites | 4.4 \[2.6, 7.6\] | 1.8 \[1.3, 2.6\] | 4.7 min |
| Joint NUTS ([Step 16](#gp-state-space-step-16)) | sampled | 2.4 \[1.6, 4.0\] | 3.5 \[2.1, 5.9\] | 6.5 min |
| Sparse VI ([Step 17](#gp-state-space-step-17)), no yearly wave | 147 inducing times | 20 | 1.2 | 1.7 min |

Brackets hold 90 % of the posterior. Joint NUTS has no Gaussian approximation in it, so it is the one to believe here, although 1,000 draws of it are worth only about 80 independent ones. It says that the odds swing about twice as far as Laplace thinks, and that spells are forgotten faster. A single wet or dry day only says that the log-odds are positive or negative, and not how large they are, so the posterior of the path is skewed: it has a long tail away from zero. Laplace replaces it with a symmetric Gaussian at the mode, which cuts that tail and pulls the size down. Sparse VI gives one best value and no bracket, and its curve is the calmest of the three. With an inducing time only every 5 days it cannot follow spells of 2 or 3 days, and without a yearly wave its memory has to stretch to cover the season as well, so it settles for a memory of 20 days. From here on we use the joint draws.

The two settings have a plain meaning. The memory says that two days about 1.7 days apart \[1.1, 2.8\] still have a correlation of one half in this curve, so a wet spell in Madrid is mostly over after two or three days, which is about the time a front takes to cross Spain. The record says it more bluntly: after a wet day it rains again 44 % of the time, and after a dry day 11 %. The size says how far a spell moves the odds. Starting from a day with a chance of 10 %, one standard deviation up is about 78 %, and one down is less than 1 %. So the model wants to be nearly certain on most days, and the wide band tells us that single yes or no answers cannot pin it down.
