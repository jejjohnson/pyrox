---
title: "4 · Other likelihoods, with the kernel unknown too"
subtitle: "Fully Bayesian Gaussian processes · moment form"
short_title: "Both at once"
description: "Inferring the kernel's settings with a non-Gaussian likelihood: the Laplace evidence inside NUTS, joint sampling with whitening, sparse variational GPs, conjugate-computation VI, and a GEV likelihood for yearly maxima."
label: "gp-moment-joint"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "moment form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  ELBO: Evidence lower bound
  SVGP: Sparse variational Gaussian process
  SVI: Stochastic variational inference
  GEV: Generalised extreme value distribution
  CVI: Conjugate-computation variational inference
---

+++ {"part": "abstract"}

Now the kernel's settings move again. We use the approximate score of Part 3 inside the schemes of Part 2, sample everything together, or compress the signal into a few inducing points, and we end with the hottest reading of the year.

+++

[Part 3](#gp-moment-sites) fixed $\gvect{\theta}$. So in this last part we let the {term}`hyperparameters <Hyperparameters>` move again, in three ways that sit at different points of the cost–accuracy trade-off: use an approximate evidence from [Part 3](#gp-moment-sites) inside any outer scheme of [Part 2](#gp-moment-gaussian), sample $\vect{f}$ and $\gvect{\theta}$ jointly with NUTS, or compress $\vect{f}$ into $M \ll N$ {term}`inducing variables <Inducing points>` and fit everything variationally. We close with a likelihood that brings settings of its own ([Step 21](#gp-moment-step-21)).

(gp-moment-step-17)=
### Step 17: Laplace evidence inside NUTS (or ML-II, or VI)

Uses [A5](#gp-moment-a5), and so does [Step 21](#gp-moment-step-21).

:::::{dropdown} Assumption A5, from Part 3
::::{embed} #gp-moment-a5
::::
:::::

Replacing the exact {term}`marginal likelihood <Marginal likelihood>` with the Laplace evidence of [Step 12](#gp-moment-step-12), [Eq. %s](#gp-moment-eq-laplace-evidence), gives an approximate hyperparameter posterior that every outer scheme can use. This is the evidence, from Part 3:

:::{embed} #gp-moment-eq-laplace-evidence
:::

Adding the log prior gives:

$$
\log \tilde{p}(\gvect{\theta} \mid \vect{y}) = \log q_{\text{Laplace}}(\vect{y} \mid \gvect{\theta}) + \log p(\gvect{\theta}) + \mathrm{const}
$$

:::{dropdown} Code: Laplace evidence inside NUTS

```python
# Shapes: N_obs = 145; J = 4

# today (pyrox-gp)
# the same kernel and priors as Step 1, on the stations with a rain reading
rain_prior = px.GPPrior(station_kernel, rain_x)


def model_cls() -> None:
    # today (pyrox)
    # one draw of θ per model call
    with call_contexts(leaves):
        # today (pyrox-gp)
        # log q(y ∣ θ): Laplace evidence at the mode f̂(θ), implicitly differentiated
        px.gp_laplace_factor("y", rain_prior, bernoulli_lik, labels)


# θ⁽ˢ⁾ ~ q(θ ∣ y)
laplace_nuts = MCMC(NUTS(model_cls), num_warmup=300, num_samples=500)
laplace_nuts.run(jr.key(6))
```
:::

Each NUTS gradient now runs a Newton loop to convergence and differentiates the mode implicitly, so it costs a few Choleskys instead of one, but the sampler only sees $J$ dimensions and no {term}`funnel <Funnel>`. The same factor works with SVI ({term}`ML-II <ML-II>` or a VI {term}`guide <Guide>` over $\gvect{\theta}$) by swapping the guide, exactly as in [Part 2](#gp-moment-gaussian). The error is the Laplace error, which is small for {term}`log-concave <Log-concave>` likelihoods with enough data per region and larger for skewed posteriors. On the rainy day this run gives a {term}`lengthscale <Lengthscale>` of 131 ± 38 km.

(gp-moment-step-18)=
### Step 18: Joint NUTS with whitening

The exact alternative is to sample $\vect{f}$ too. Sampling $\vect{f}$ directly hits the funnel, so pyrox samples {term}`whitened <Whitening>` values $\vect{u}$ and maps them through $\mat{L}_\theta$, the Cholesky factor of the current $\mat{K}_\theta$ (the non-centred parameterisation of @murray2010):

$$
\vect{u} \sim \mathcal{N}(\vect{0}, \mat{I}_N)
$$ (gp-moment-eq-whitening)

:::{prf:algorithm} Joint NUTS with whitening
:label: gp-moment-alg-joint

**Input:** stations $\mat{X}$, observations $\vect{y}$, a kernel with priors, the likelihood.

1. At every point $(\vect{u}, \gvect{\psi})$ that NUTS visits:
   1. Build $\mat{K}_\theta$ at $\gvect{\theta} = \exp(\gvect{\psi})$ and factor it, $\mat{L}_\theta \mat{L}_\theta^\top = \mat{K}_\theta$.
   2. Map the whitened values to the signal, $\vect{f} = \mat{L}_\theta \vect{u}$.
   3. Score them, $\sum_n \log p(y_n \mid f_n) + \log \mathcal{N}(\vect{u} \mid \vect{0}, \mat{I}_N) + \log p(\gvect{\psi})$.
   4. Move $\vect{u}$ and $\gvect{\psi}$ together along the gradient of that score ([Step 7](#gp-moment-step-7)).
2. After warm-up, keep $\vect{f}$ and $\gvect{\theta}$ from each draw.

**Output:** draws of $(\vect{f}, \gvect{\theta})$ from the posterior, with no Gaussian approximation.
:::

:::{dropdown} Code: joint NUTS on whitened f

```python
# Shapes: N_obs = 145; J = 4


def model_joint() -> None:
    with call_contexts(leaves):
        # today (pyrox-gp)
        # u ~ 𝒩(0, I), f = L_θ u, K_θ = L_θ L_θᵀ
        # → (N_obs,)
        latent_f = px.gp_sample(
            "f", px.GPPrior(station_kernel, rain_x), whitened=True
        )
    # y_n ~ Bernoulli(σ(f_n))
    numpyro.sample("y", dist.Bernoulli(logits=latent_f), obs=labels)


# (u, θ) ~ p(u, θ ∣ y): N_obs + J dimensions, no approximation
joint_nuts = MCMC(
    NUTS(model_joint, init_strategy=init_to_median),
    num_warmup=500,
    num_samples=1000,
)
```
:::

In the whitened space the prior is isotropic and the coupling with $\gvect{\theta}$ moves into $\mat{L}_\theta$, which is far easier for NUTS. It is the gold standard (no Gaussian assumption anywhere) and the reference to check the others against, but each gradient needs a Cholesky of $\mat{K}_\theta$ and the sampler works in $N + J$ dimensions, so it is limited to a few hundred points. On the rainy day, 1,000 draws after 500 warm-up steps took about 2 minutes on one core. Joint NUTS gives a lengthscale of 120 ± 39 km, close to the Laplace evidence of [Step 17](#gp-moment-step-17). The chances of rain at the stations differ by 0.05 (RMS) and by 0.09 at most, which is what the Laplace approximation costs us here.

::::{figure}
:label: fig-gp-moment-rain-lengthscale

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-rain",
      "alt": "Posterior of the lengthscale for the rainy day. The three curves peak close to 110 km and nearly overlap, with joint NUTS a little shorter. ML-II is a line at 129 km"
    }
  ],
  "legend": [
    [
      "f3",
      "Laplace evidence, full-rank VI"
    ],
    [
      "f4",
      "Laplace evidence, NUTS"
    ],
    [
      "f2",
      "joint NUTS, the reference"
    ],
    [
      "f1",
      "Laplace evidence, ML-II"
    ]
  ]
}
:::

The rainy day again: the posterior of the lengthscale by each scheme. The Laplace evidence moves it slightly to longer lengthscales, and VI trims the long tail.
::::

:::{prf:assumption} A few inducing variables summarise the function
:label: gp-moment-a6
:enumerator: A6
Lastly, let's assume the function values at $M$ inducing inputs $\mat{Z}$ carry almost all the information about $\vect{f}$, so the posterior can be written through $q(\vect{u})$ alone.

$$
q(\vect{f}, \vect{u}) = p(\vect{f} \mid \vect{u}) q(\vect{u})
$$

$$
q(\vect{u}) = \mathcal{N}(\vect{u} \mid \vect{m}, \mat{S})
$$
:::

:::{aside}
**A6 breaks** when the function varies on scales finer than the spacing of $\mat{Z}$; then add inducing points, or use inter-domain features (Fourier, spherical harmonics).
:::

(gp-moment-step-19)=
### Step 19: SVGP: one ELBO for $\vect{u}$ and $\gvect{\theta}$

Uses [A6](#gp-moment-a6).

With $\vect{a}_n = \mat{K}_{ZZ}^{-1} \vect{k}_{Z}(\vect{x}_n)$, the marginal of $q$ at each training point is Gaussian, and the ELBO splits into one-dimensional expectations and one KL:

$$
q(f_n) = \mathcal{N}\left(\vect{a}_n^\top \vect{m}, k_{nn} - \vect{a}_n^\top \mat{K}_{ZZ} \vect{a}_n + \vect{a}_n^\top \mat{S} \vect{a}_n\right)
$$

$$
\mathcal{L}(\vect{m}, \mat{S}, \gvect{\theta}) = \sum_{n=1}^{N} \mathbb{E}_{q(f_n)}\left[\log p(y_n \mid f_n)\right] - \mathrm{KL}\left(q(\vect{u}) \Vert p(\vect{u} \mid \gvect{\theta})\right)
$$ (gp-moment-eq-svgp)

:::{prf:algorithm} Sparse variational GP
:label: gp-moment-alg-svgp

**Input:** stations $\mat{X}$, observations $\vect{y}$, the likelihood, $M$ inducing inputs $\mat{Z}$, first values of $\vect{m}$, $\mat{S}$ and $\gvect{\theta}$.

1. Repeat for a fixed number of steps:
   1. Build $\mat{K}_{ZZ}$ at the current $\gvect{\theta}$ and factor it.
   2. Compute the mean and variance of each $q(f_n)$.
   3. Average $\log p(y_n \mid f_n)$ over $q(f_n)$ by Gauss–Hermite quadrature, sum over $n$, and subtract the KL ([Eq. %s](#gp-moment-eq-svgp)).
   4. Move $\vect{m}$, $\mat{S}$ and $\gvect{\theta}$ together, one gradient step uphill.
2. Predict at new places from $q(\vect{u})$.

**Output:** $q(\vect{u})$, one $\gvect{\theta}$, and the ELBO.
:::

:::{dropdown} Code: sparse variational GP

```python
from gaussx_infer import GaussHermiteIntegrator

# Shapes: N_obs = 145; N_ind = 40 inducing inputs; N_test = 7,851 map cells


def model_svgp() -> None:
    num_inducing = inducing_x.shape[0]
    # q(v) = 𝒩(m_v, L_v L_vᵀ) in whitened coordinates, u = L_uu v
    guide_mean = numpyro.param("u_mean", jnp.zeros(num_inducing))
    guide_tril = numpyro.param(
        "u_tril",
        0.1 * jnp.eye(num_inducing),
        constraint=dist.constraints.lower_cholesky,
    )
    # today (pyrox-gp)
    guide = px.WhitenedGuide(mean=guide_mean, scale_tril=guide_tril)
    # today (pyrox-gp)
    # ℒ = ∑_n 𝔼_q(f_n)[log p(y_n ∣ f_n)] - KL(q(u) ‖ p(u ∣ θ))
    px.svgp_factor(
        "elbo",
        px.SparseGPPrior(sparse_kernel, Z=inducing_x),
        guide,
        bernoulli_lik,
        rain_x,
        labels,
        integrator=GaussHermiteIntegrator(order=20),
    )


# max over q(v) and θ of ℒ
svgp_fit = SVI(model_svgp, empty_guide, optax.adam(0.02), Trace_ELBO()).run(
    jr.key(8), 1500
)
with handlers.substitute(data=svgp_fit.params), handlers.seed(rng_seed=0):
    # today (pyrox-gp)
    fitted_guide = px.WhitenedGuide(
        mean=svgp_fit.params["u_mean"], scale_tril=svgp_fit.params["u_tril"]
    )
    # today (pyrox-gp)
    # q(f_*) = ∫ p(f_* ∣ u) q(u) du
    # → (N_test,), (N_test,)
    pred_mean, pred_var = (
        px.SparseGPPrior(sparse_kernel, Z=inducing_x)
        .condition(fitted_guide)
        .predict(test_x)
    )
```
:::

The cost is $O(N M^2 + M^3)$ per step instead of $O(N^3)$, and the sum over $n$ can be minibatched, which is what makes this the scheme for large $N$. The whitened guide ($\vect{u} = \mat{L}_{ZZ} \vect{v}$) plays the same role as in [Step 18](#gp-moment-step-18), decoupling $q$ from $\gvect{\theta}$; `FullRankGuide`, `MeanFieldGuide` and `DeltaGuide` are the unwhitened alternatives. For a Gaussian likelihood the expectation is closed form and no integrator is needed. Our 40 inducing points are stations picked to be far apart. Putting priors on `sparse_kernel` and an autoguide over its sites instead of the empty guide gives the fully Bayesian version.

(gp-moment-step-20)=
### Step 20: Conjugate VI: natural-gradient steps on $q(\vect{u})$

Uses [A6](#gp-moment-a6).

For a fixed $\gvect{\theta}$, the optimal $q(\vect{u})$ can be reached by natural-gradient steps in the natural parameters $\gvect{\eta} = (\mat{S}^{-1} \vect{m}, -\frac{1}{2} \mat{S}^{-1})$, which look like site updates projected onto the inducing variables [@khan2017], so we will have:

$$
\mat{S}^{-1} \leftarrow (1 - \rho) \mat{S}^{-1} + \rho \left(\mat{K}_{ZZ}^{-1} - \sum_{n=1}^{N} \bar{h}_n \vect{a}_n \vect{a}_n^\top\right)
$$

$$
\mat{S}^{-1} \vect{m} \leftarrow (1 - \rho) \mat{S}^{-1} \vect{m} + \rho \sum_{n=1}^{N} \vect{a}_n \left(\bar{g}_n - \bar{h}_n \mathbb{E}_q[f_n]\right)
$$

:::{prf:algorithm} Conjugate-computation VI
:label: gp-moment-alg-cvi

**Input:** a fixed $\gvect{\theta}$, the likelihood, $\vect{y}$, inducing inputs $\mat{Z}$, a first $q(\vect{u})$, a damping $\rho$.

1. Factor $\mat{K}_{ZZ}$ and compute the weights $\vect{a}_n$; they stay the same throughout.
2. Repeat until $q(\vect{u})$ stops changing:
   1. Compute the mean and variance of each $q(f_n)$ ([Step 19](#gp-moment-step-19)).
   2. Average the slope and curvature of $\log p(y_n \mid f_n)$ over $q(f_n)$, which gives $\bar{g}_n$ and $\bar{h}_n$.
   3. Move $\mat{S}^{-1}$ and $\mat{S}^{-1} \vect{m}$ a fraction $\rho$ of the way, by the two updates above.

**Output:** $q(\vect{u})$, and the ELBO at this $\gvect{\theta}$.
:::

:::{dropdown} Code: conjugate-computation VI

```python
# Shapes: N_obs = 145; N_ind = 40 inducing inputs

# today (pyrox-gp)
sparse_prior = px.SparseGPPrior(cvi_kernel, Z=inducing_x)
# today (pyrox-gp)
natural_guide = px.NaturalGuide.init(num_inducing=inducing_x.shape[0])
# today (pyrox-gp)
# η ← (1 - ρ) η + ρ η̂(ḡ, h̄), ρ = 0.5; ḡ, h̄ by Gauss–Hermite under q(f_n)
cvi = px.ConjugateVI(damping=0.5, integrator=GaussHermiteIntegrator(order=20))
with handlers.seed(rng_seed=0):
    for _ in range(30):
        # today (pyrox-gp)
        natural_guide = cvi.step(
            sparse_prior, natural_guide, bernoulli_lik, rain_x, labels
        )
    # today (pyrox-gp)
    # ℒ(η)
    # → ()
    elbo = px.svgp_elbo(
        sparse_prior,
        natural_guide,
        bernoulli_lik,
        rain_x,
        labels,
        integrator=GaussHermiteIntegrator(order=20),
    )
```
:::

With $\rho = 1$ and a Gaussian likelihood one step lands on the optimum, the sparse analogue of [Step 3](#gp-moment-step-3). CVI is the sparse sibling of the site methods: posterior linearisation ([Step 15](#gp-moment-step-15)) uses the same $\bar{g}_n$ and $\bar{h}_n$, averaged over the {term}`cavity <Cavity>` instead of $q(f_n)$.

(gp-moment-step-21)=
### Step 21: A likelihood with its own settings: the hottest reading of the year

Uses [A5](#gp-moment-a5).

So far the only settings beyond the kernel were a noise variance. For a yearly maximum the usual law is the generalised extreme value (GEV) distribution, which brings two settings of its own: a scale $\sigma_G$ and a shape $\xi$. We let the GP be the location, $f_n$, and share the other two between all stations. With $t_n = 1 + \xi (y_n - f_n) / \sigma_G > 0$, we will have:

$$
\log p(y_n \mid f_n) = -\log \sigma_G - \left(1 + \frac{1}{\xi}\right) \log t_n - t_n^{-1/\xi}
$$

$$
h_n = \frac{\partial^2 \log p(y_n \mid f_n)}{\partial f_n^2} = \frac{1 + \xi}{\sigma_G^2 t_n^2} \left(\xi - t_n^{-1/\xi}\right)
$$

For $-1 \le \xi \le 0$ the curvature $h_n$ is never positive, so the likelihood is log-concave and the Laplace sites of [Step 12](#gp-moment-step-12) work. A negative shape also means that the law has an upper limit, at $f_n + \sigma_G / |\xi|$. That limit is where the care goes: a location that puts a reading above it has zero probability and no slope to climb back. So we start the GP mean above every reading, and take short Newton steps.

:::{dropdown} Code: a GEV likelihood, its settings fitted with the kernel's

```python
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution as GEV

# Shapes: N_obs = 148 stations with a full summer; J = 6; S = 150 draws


def start_above(inputs):
    # m(x) = a h + c, a line in height just above every reading
    # (N, D) → (N,)
    return height_slope * inputs[:, 2] + highest_offset


def model_gev() -> None:
    # σ_G ~ LogNormal(-1, 1)
    gev_scale = numpyro.sample("gev_scale", dist.LogNormal(-1.0, 1.0))
    # ξ = -s, s ~ Beta(2, 6), so -1 < ξ < 0
    slant = numpyro.sample("slant", dist.Beta(2.0, 6.0))
    # today (pyrox-gp, pyrox-xtreme)
    # y_n ~ GEV(f_n, σ_G, ξ)
    gev_lik = px.DistLikelihood(
        lambda latent, theta, data: GEV(
            loc=latent, scale=theta["scale"], shape=theta["shape"]
        ),
        theta={"scale": gev_scale, "shape": -slant},
    )
    # today (pyrox)
    # one draw of θ per model call
    with call_contexts(leaves):
        # today (pyrox-gp)
        # log q(y ∣ θ, σ_G, ξ): the Laplace evidence, with short Newton steps
        px.gp_laplace_factor(
            "y",
            px.GPPrior(station_kernel, hot_x, mean_fn=start_above),
            gev_lik,
            hottest,
            strategy=px.LaplaceInference(max_iter=300, damping=0.25, tol=1e-5),
        )


# q(ψ) = 𝒩(m, L Lᵀ) over log θ, log σ_G and logit s
gev_guide = AutoMultivariateNormal(model_gev, init_loc_fn=init_to_median)
gev_fit = SVI(model_gev, gev_guide, optax.adam(0.02), Trace_ELBO()).run(
    jr.key(9), 1500
)
# (θ, σ_G, ξ)⁽ˢ⁾ ~ q
# → {site: (S,)}
gev_draws = gev_guide.sample_posterior(
    jr.key(10), gev_fit.params, sample_shape=(150,)
)
```
:::

The scale and shape have to go in `theta`. If the function closes over plain numbers instead, they are never fitted.

(gp-moment-gev-solved)=
### Running example: The hottest reading of 2017

This is a fifth measurement at the same stations: the highest temperature of 2017 at the 148 stations with a full summer. It runs from 19.9 to 46.9 °C, with a mean of 36.5 °C and a standard deviation of 5.1 °C.

::::{figure}
:label: fig-gp-moment-hot

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "figure": "sp-hot",
  "alt": "Two maps of Spain: the hottest reading at each station, and the mean of the fitted law"
}
:::

The second map is averaged over 150 draws from {term}`full-rank <Full-rank>` VI. It is the mean of the GEV at each place, not its upper limit.
::::

| Method | Shape $\xi$ | Scale $\sigma_G$ | Lengthscale $\ell$ |
|:--|--:|--:|--:|
| MAP-II, one kernel | −0.38 | 1.3 °C | 160 km |
| Full-rank VI | −0.36 ± 0.09 | 1.3 ± 0.1 °C | 190 ± 40 km |
| NUTS | −0.35 ± 0.09 | 1.3 °C | 190 ± 40 km |

What the GEV adds over Gaussian noise is a posterior for the tail. Full-rank VI gives a shape of $\xi$ = −0.36 ± 0.09, and so an upper limit about 3.7 °C above the location (90 % interval 2.7 to 5.5 °C). NUTS gives nearly the same settings, with no divergences. Two cautions before using this for risk. One maximum per station says little about a tail, so use more years. Also, 44 of the 148 stations peaked on the same day (3 August 2017), so [A5](#gp-moment-a5) is only an approximation here and the limits will look too certain.

One warning from testing: with full Newton steps, about one draw in five ended beyond the limit with an evidence of $-\infty$, and `converged` was still true. With `damping=0.25` none did.

Lastly, we can put the four likelihoods next to each other. The stations, the kernel and its priors never changed, so what differs is only what each measurement can say about the lengthscale:

::::{figure}
:label: fig-gp-moment-all-lengthscales

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-all",
      "alt": "Posterior of the lengthscale for four measurements: rain or not peaks near 110 km, the hottest reading near 175 km, heavy-rain days and mean highs between 200 and 300 km with long tails"
    }
  ],
  "legend": [
    [
      "f1",
      "mean highs, Gaussian"
    ],
    [
      "f4",
      "rain or not, Bernoulli"
    ],
    [
      "f3",
      "heavy-rain days, Poisson"
    ],
    [
      "f2",
      "hottest reading, GEV"
    ]
  ]
}
:::

Posterior of the lengthscale for each measurement, by NUTS (full-rank VI for the hottest reading). Rain on one day changes over about 130 km, and a ten-year mean over about 300 km.
::::

These lengths make sense for the weather behind them. One rainy day has a sharp edge between wet and dry, so a gauge stops being informative after about 130 km. Ten years of highs average the single days away, and what is left is climate, which changes slowly across a region. The hottest reading of one year sits in between: it comes from a single heat wave, but a heat wave covers a large area. We did not test these causes; they are our reading of the curves.
