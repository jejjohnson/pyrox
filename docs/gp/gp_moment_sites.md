---
title: "3 · Other likelihoods: Gaussian sites"
subtitle: "Fully Bayesian Gaussian processes · moment form"
short_title: "Gaussian sites"
description: "GP regression with rain or no rain, counts and outliers: Laplace, Gauss-Newton, quasi-Newton, posterior linearisation and expectation propagation as five ways of choosing Gaussian sites, on weather stations in Spain."
label: "gp-moment-sites"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "moment form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  SVGP: Sparse variational Gaussian process
  EP: Expectation propagation
---

+++ {"part": "abstract"}

Rain or no rain, a count of wet days, or a reading filed under the wrong date: none of them has Gaussian noise. We replace each reading with a pretend Gaussian measurement, and go through five ways of choosing it.

+++

However, once the likelihood is Bernoulli, Poisson or Student-t, [Step 3](#gp-moment-step-3) no longer works: the integral over $\vect{f}$ has no closed form. All five strategies in `pyrox_gp._inference_nongauss` share one idea, which is to replace each likelihood factor with an unnormalised Gaussian "{term}`site <Site>`" in $f_n$, so that the approximate posterior is again a GP regression with per-point pseudo-targets and pseudo-noise. The plan for this part is to write that site form once, then go through how each strategy chooses the sites: from the curvature at the mode (Laplace, Gauss–Newton, quasi-Newton), or from expectations under a {term}`cavity <Cavity>` (posterior linearisation, EP).

**ELI5: what is a site?** A Bernoulli label says "the function is probably positive here" but not by how much. A site **translates** each label into a pretend Gaussian measurement: a **pseudo-observation** $\tilde{\mu}_n$ with its own **error bar** $1/\lambda_n$. Once every label is translated, the problem is ordinary GP regression with uneven noise, which we know how to solve exactly. The strategies only differ in how they do the translation.

:::{prf:assumption} The likelihood factorises over points
:label: gp-moment-a5
:enumerator: A5
Let's assume each observation depends only on its own latent value, so the likelihood is a product of one-dimensional factors and each can be replaced by its own site. This holds for every pyrox-gp scalar likelihood.

$$
p(\vect{y} \mid \vect{f}) = \prod_{n=1}^{N} p(y_n \mid f_n) \approx \prod_{n=1}^{N} Z_n \mathcal{N}(\tilde{\mu}_n \mid f_n, \lambda_n^{-1})
$$
:::

:::{aside}
**A5 breaks** for likelihoods that couple points (a softmax over several latents per point, a censored sum); then use the multi-latent likelihoods with SVGP, or sample $\vect{f}$.
:::

(gp-moment-step-11)=
### Step 11: The site posterior is a GP regression

Uses [A5](#gp-moment-a5).

Multiplying the prior by $N$ Gaussian sites gives a Gaussian posterior, and with $\mat{A} = \mat{K}_\theta + \gmat{\Lambda}^{-1}$ we will have:

$$
q(\vect{f}) = \mathcal{N}(\vect{f} \mid \vect{m}_f, \mat{S}_f)
$$ (gp-moment-eq-site-posterior)

$$
\mat{S}_f = (\mat{K}_\theta^{-1} + \gmat{\Lambda})^{-1} = \mat{K}_\theta - \mat{K}_\theta \mat{A}^{-1} \mat{K}_\theta
$$

$$
\vect{m}_f = \mat{K}_\theta \mat{A}^{-1} \tilde{\gvect{\mu}}
$$

$$
\mu_* = \vect{k}_*^\top \mat{A}^{-1} \tilde{\gvect{\mu}}
$$

$$
\sigma_*^2 = k_{**} - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*
$$

[Eq. %s](#gp-moment-eq-site-posterior) is [Step 10](#gp-moment-step-10)'s GP predictive with $\sigma_n^2 \mat{I}$ replaced by $\gmat{\Lambda}^{-1}$ and $\vect{y}$ by $\tilde{\gvect{\mu}}$, which is exactly what `ConditionedNonGaussGP` stores (a `gaussx_infer.SitePosterior`). Every strategy below is a rule for $(\lambda_n, \tilde{\mu}_n)$; the rest is shared. Here is the whole family on the rainy day, a one-word swap each:

:::{dropdown} Code: five ways to choose the sites

```python
# Shapes: N_obs = 145 stations with a rain reading; N_test = 7,851 map cells

# today (pyrox-gp)
fixed_plane = px.Linear(pyrox_name="plane_fix", init_variance=1.5, init_bias=1.0)
# today (pyrox-gp)
fixed_map = px.Matern(
    pyrox_name="map_fix", nu=2.5, init_variance=8.0, init_lengthscale=1.3
)
# today (pyrox-gp)
# f ∣ θ ~ 𝒩(0, K_θ) at a fixed θ
fixed_prior = px.GPPrior(fixed_plane + fixed_map, rain_x)
# today (pyrox-gp)
strategies = (
    px.LaplaceInference(),
    px.GaussNewtonInference(),
    px.QuasiNewtonInference(),
    px.PosteriorLinearization(),
    px.ExpectationPropagation(),
)
for strategy in strategies:
    with handlers.seed(rng_seed=0):
        # today (pyrox-gp)
        # q(f ∣ y, θ) ∝ p(f ∣ θ) Π_n 𝒩(ỹ_n ∣ f_n, λ_n⁻¹)
        site_post = fixed_prior.condition_nongauss(
            bernoulli_lik, labels, strategy=strategy
        )
        # today (pyrox-gp)
        # q(f_*) latent moments
        # → (N_test,), (N_test,)
        latent_mean, latent_var = site_post.predict(test_x)
    # log q(y ∣ θ), iterations, convergence flag
    site_post.log_marginal_approx, site_post.n_iter, site_post.converged
```
:::

(gp-moment-step-12)=
### Steps 12 and 13: Sites from the curvature at the mode

Uses [A5](#gp-moment-a5).

:::::{tab-set}
::::{tab-item} Step 12 · Laplace
Laplace expands $\log p(y_n \mid f_n)$ to second order around the posterior mode $\hat{\vect{f}}$, so each site takes the local slope $g_n$ and curvature $h_n$, and Newton's method finds the mode (@rasmussen2006, Algorithm 3.1):

$$
\lambda_n = -h_n(\hat{f}_n)
$$

$$
\tilde{\mu}_n = \hat{f}_n + \frac{g_n(\hat{f}_n)}{\lambda_n}
$$

$$
\vect{f}^{(t+1)} = \mat{K}_\theta \mat{A}^{-1} \left(\vect{f}^{(t)} + \gmat{\Lambda}^{-1} \vect{g}\right)
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) \approx \sum_{n=1}^{N} \log p(y_n \mid \hat{f}_n) - \frac{1}{2} \hat{\vect{f}}^\top \mat{K}_\theta^{-1} \hat{\vect{f}} - \frac{1}{2} \log \det(\mat{I} + \gmat{\Lambda}^{1/2} \mat{K}_\theta \gmat{\Lambda}^{1/2})
$$ (gp-moment-eq-laplace-evidence)

For a {term}`log-concave <Log-concave>` likelihood (Bernoulli, Poisson) $\lambda_n > 0$ everywhere and Newton converges in a handful of iterations (8 on the rainy day). The last line is the Laplace evidence, `log_marginal_approx`, which is what `gp_laplace_factor` hands to an outer scheme in [Part 4](#gp-moment-joint). In pyrox the loop is `argminax.solve.laplace_mode_covariance`, a `lax.while_loop` whose mode is differentiated implicitly, so the evidence has a gradient in $\gvect{\theta}$ without unrolling the iterations. The weak spot is a non-log-concave likelihood like Student-t, where $h_n$ turns positive in the tails and $\lambda_n$ would go negative; pyrox floors it at `precision_floor` and you can damp the step with `damping`.

:::{prf:algorithm} Laplace sites
:label: gp-moment-alg-laplace

**Input:** $\mat{K}_\theta$, the likelihood, $\vect{y}$, a starting $\vect{f}$.

1. Repeat until $\vect{f}$ stops changing:
   1. Read the slope $g_n$ and curvature $h_n$ of $\log p(y_n \mid f_n)$ at the current $f_n$.
   2. Set $\lambda_n = -h_n$, floored at `precision_floor`.
   3. Take the Newton step $\vect{f} \leftarrow \mat{K}_\theta \mat{A}^{-1} (\vect{f} + \gmat{\Lambda}^{-1} \vect{g})$, shortened by `damping`.
2. Set the site means $\tilde{\mu}_n = \hat{f}_n + g_n / \lambda_n$ at the mode.

**Output:** the sites, and the Laplace evidence.
:::
::::

::::{tab-item} Step 13 · Gauss–Newton and quasi-Newton
Gauss–Newton keeps the Laplace loop but always uses a positive curvature, floored harder (${10}^{-3}$ against ${10}^{-6}$); quasi-Newton finds the same mode with L-BFGS in {term}`whitened <Whitening>` coordinates $\vect{f} = \mat{L}_\theta \vect{v}$, and forms the Laplace sites only once at the end:

$$
\lambda_n^{\text{GN}} = \max(-h_n, \lambda_{\min})
$$

$$
\hat{\vect{v}} = \arg\min_{\vect{v}} -\sum_{n=1}^{N} \log p(y_n \mid [\mat{L}_\theta \vect{v}]_n) + \frac{1}{2} \vect{v}^\top \vect{v}
$$

For Bernoulli and Poisson the Fisher information equals $-h_n$, so Gauss–Newton is Laplace, and on the rainy day all three find the same mode. Laplace and quasi-Newton report an evidence of −55.293, and Gauss–Newton −55.311 because of its harder floor. Quasi-Newton needs 63 L-BFGS iterations instead of 8 Newton steps but never forms the $N \times N$ Newton system per iteration, and the whitening makes the problem well conditioned (the prior term is just $\frac{1}{2} \vect{v}^\top \vect{v}$); it is dense-only, though, so a matrix-free prior raises. With Student-t noise the two differ only in the floor. On the day with the misfiled reading, both with `damping=0.5`, they give the same map: Laplace converges in 41 iterations and Gauss–Newton in 46. (On an earlier toy record with five outliers in 60 points, Gauss–Newton did not converge at all, while Laplace took 73 iterations.)
::::
:::::

(gp-moment-step-14)=
### Step 14: Cavities: removing one site

Uses [A5](#gp-moment-a5).

The next two strategies choose a site by looking at what the rest of the model says about $f_n$. That is the cavity: the marginal of $q$ at point $n$ with site $n$ divided out. With $q(f_n) = \mathcal{N}(m_n, s_n^2)$ from [Step 11](#gp-moment-step-11), we will have:

$$
v^c_n = \left(\frac{1}{s_n^2} - \lambda_n\right)^{-1}
$$ (gp-moment-eq-cavity)

$$
m^c_n = v^c_n \left(\frac{m_n}{s_n^2} - \lambda_n \tilde{\mu}_n\right)
$$

The cavity needs the posterior marginal variances $s_n^2 = [\mat{S}_f]_{nn}$ at every iteration, not just at the end, which costs one Cholesky of $\mat{A}$ with a dense solver or $N$ solves with an iterative one; above $N = 2048$ pyrox switches to a stochastic estimate and clamps it so every cavity precision stays positive. Since the update uses information from all the other points, these methods average the likelihood over a range of $f_n$ instead of reading it at one point, which is what makes them more robust than Laplace for skewed or heavy-tailed likelihoods.

:::{prf:algorithm} Sites from cavities
:label: gp-moment-alg-cavity

**Input:** $\mat{K}_\theta$, the likelihood, $\vect{y}$, first sites, a damping $\rho$.

1. Repeat until the sites stop changing:
   1. Compute the marginals $m_n$, $s_n^2$ of the site posterior ([Step 11](#gp-moment-step-11)).
   2. Divide out each site to get its cavity $m^c_n$, $v^c_n$.
   3. Choose each new site from its cavity: by expected derivatives ([Step 15](#gp-moment-step-15)) or by matching moments ([Step 16](#gp-moment-step-15)).
   4. Move each site a fraction $\rho$ of the way.

**Output:** the sites, and `converged`, which says whether they settled.
:::

(gp-moment-step-15)=
### Steps 15 and 16: Sites from the cavity

Uses [A5](#gp-moment-a5).

:::::{tab-set}
::::{tab-item} Step 15 · Posterior linearisation
Posterior linearisation (statistical linear regression) replaces the derivatives at a point with their expectations under the cavity, computed by Gauss–Hermite quadrature (order 20 by default), and damps the update:

$$
\bar{g}_n = \mathbb{E}_{\mathcal{N}(f_n \mid m^c_n, v^c_n)}\left[\partial_{f_n} \log p(y_n \mid f_n)\right]
$$

$$
\bar{h}_n = \mathbb{E}_{\mathcal{N}(f_n \mid m^c_n, v^c_n)}\left[\partial^2_{f_n} \log p(y_n \mid f_n)\right]
$$

$$
\lambda_n \leftarrow (1 - \rho) \lambda_n + \rho (-\bar{h}_n)
$$

$$
\lambda_n \tilde{\mu}_n \leftarrow (1 - \rho) \lambda_n \tilde{\mu}_n + \rho (\bar{g}_n - \bar{h}_n m^c_n)
$$

With a point-mass cavity this is the Newton update of [Step 12](#gp-moment-step-12); with a wide cavity, $\bar{h}_n$ averages over the tails, so a Student-t site no longer flips sign where one point sits in the wrong place. It converged on the rainy day (39 iterations). On the day with the misfiled reading it did not within 300, and its map is a little off (the table below). The fixed point runs through `argminax.solve.site_fixed_point`, so it traces under `jit` and its gradient in $\gvect{\theta}$ is implicit.
::::

::::{tab-item} Step 16 · Expectation propagation
EP goes one step further and matches moments instead of derivatives: multiply the cavity by the true likelihood factor (the tilted distribution), take its mean and variance, and choose the site that would make $q$ reproduce them:

$$
\hat{p}_n(f_n) \propto \mathcal{N}(f_n \mid m^c_n, v^c_n) p(y_n \mid f_n)
$$

$$
\hat{\mu}_n = \mathbb{E}_{\hat{p}_n}[f_n]
$$

$$
\hat{\sigma}_n^2 = \mathbb{V}_{\hat{p}_n}[f_n]
$$

$$
\lambda_n \leftarrow \frac{1}{\hat{\sigma}_n^2} - \frac{1}{v^c_n}
$$

$$
\lambda_n \tilde{\mu}_n \leftarrow \frac{\hat{\mu}_n}{\hat{\sigma}_n^2} - \frac{m^c_n}{v^c_n}
$$

pyrox runs parallel EP (all sites at once, damped by $\rho = 0.5$) with Gauss–Hermite tilted moments. EP minimises a local forward KL, $\mathrm{KL}(\hat{p}_n \Vert q_n)$, so it covers mass rather than seeking a mode, and for classification its predictive probabilities are usually the best calibrated of the five. Two caveats: on a non-log-concave likelihood EP can cycle (with Student-t noise on the day with the misfiled reading it did settle, in 35 iterations), and `converged` is the only signal; and the `log_marginal_approx` pyrox reports for EP and posterior linearisation is by default the Laplace-type evidence at their mean; `ExpectationPropagation(evidence="ep")` reports EP's own evidence, with the cavity normalisers.
::::
:::::

(gp-moment-toy-solved)=
### Running example: Rain, heavy rain and the misfiled reading

Here are the three targets that are not Gaussian, on the same stations and with the same kernel. First the two rain maps, with sites from `LaplaceInference` and averaged over kernels drawn by NUTS ([Step 17](#gp-moment-step-17) shows how).

::::{figure}
:label: fig-gp-moment-rain

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "figure": "sp-rain",
  "alt": "Two maps of Spain: chance of rain on 25 April 2017, and days of heavy rain in 2017"
}
:::

Left: Bernoulli. The map finds the edge between the wet north and the dry south-west, and the dry strip along the Catalan coast. Right: Poisson, with $\exp f$ as the expected number of days.
::::

Both maps come from the same prior. The likelihood decides how a station speaks: a wet gauge can only say "probably high here", while a count of 26 days pins the rate down much harder.

Next, the misfiled reading. We keep the kernel fixed at the best one for the good stations, and only change the likelihood. These maps show how far one bad reading moves the prediction, against the same GP with that reading removed by hand:

::::{figure}
:label: fig-gp-moment-pull

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "figure": "sp-pull",
  "alt": "Two maps of the Pyrenees: how far the bad reading moves the prediction with Gaussian noise and with Student-t noise"
}
:::

Both maps zoom in on the 300 km around the station with the bad reading, which is ringed. Gaussian noise lets it warm the high Pyrenees by up to 13.9 °C, and Student-t noise by 0.3 °C at most. It is the same problem as one bad buoy in a sea-surface temperature map.
::::

We can also read the posterior at that station itself. The good stations alone put it at −6.9 °C on that day:

| Likelihood and sites | Posterior at that station | Largest change at any station | Iterations |
|:--|--:|--:|--:|
| Gaussian, reading removed by hand | −6.9 ± 0.6 °C | — | exact |
| Gaussian, reading left in | **4.2 ± 0.5 °C** | **11.1 °C** | exact |
| Student-t, Laplace (`damping=0.5`) | −6.9 ± 0.6 °C | 0.4 °C | 41 |
| Student-t, Gauss–Newton (`damping=0.5`) | −6.9 ± 0.6 °C | 0.4 °C | 46 |
| Student-t, EP | −6.8 ± 0.6 °C | 0.5 °C | 35 |
| Student-t, posterior linearisation | −7.2 ± 1.1 °C | 2.2 °C | not converged in 300 |

With Gaussian noise the posterior is wrong by 11 °C and just as sure as before, which is the dangerous part. With Student-t noise it ignores the reading, and Laplace, Gauss–Newton and EP agree on the answer. Posterior linearisation did not settle here, because this likelihood is not log-concave, so check `converged`.
