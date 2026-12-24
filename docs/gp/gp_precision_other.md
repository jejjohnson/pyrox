---
title: "3 · Other likelihoods: Laplace, INLA and joint sampling"
subtitle: "Fully Bayesian Gaussian processes · precision form"
short_title: "Other likelihoods"
description: "Rain or no rain, counts, yearly maxima and broken thermometers with a sparse precision: the Laplace mode by Newton steps, INLA, NUTS on the Laplace evidence, and joint sampling whitened by a cosine transform."
label: "gp-precision-other"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "precision form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  SVGP: Sparse variational Gaussian process
  EP: Expectation propagation
  GEV: Generalised extreme value distribution
  GMRF: Gaussian Markov random field
  INLA: Integrated nested Laplace approximation
  SPDE: Stochastic partial differential equation
  SST: Sea surface temperature
---

+++ {"part": "abstract"}

Did it rain or not, on how many days, and what if a thermometer is broken? We first find the Laplace approximation at one fixed kernel, and then let the kernel's settings move again.

+++

Now the likelihood is not Gaussian, so the posterior of $\vect{x}$ is not Gaussian either. The plan is to find its mode by Newton's method, where every Newton step is a sparse solve, take the Gaussian at the mode (the Laplace approximation), and then look at the two corrections INLA makes to its marginals.

:::{prf:assumption} The likelihood factorises over observations
:label: gp-precision-a5
:enumerator: A5
Let's assume each observation depends on the field only through its own linear predictor. Then the Hessian of the log likelihood in $\gvect{\eta}$ is diagonal, and $\mat{A}^\top \mat{W} \mat{A}$ is as sparse as $\mat{A}^\top \mat{A}$.

$$
\log p(\vect{y} \mid \vect{x}) = \sum_{i} \log p(y_i \mid \eta_i)
$$

$$
\mat{W} = \mathrm{diag}\left( -\partial^2_{\eta_i} \log p(y_i \mid \eta_i) \right)
$$
:::

:::{aside}
**A5 breaks** for likelihoods that couple observations (a multinomial, a censored sum); then $\mat{W}$ has blocks and the posterior {term}`precision <Precision matrix>` fills in.
:::

(gp-precision-step-9)=
### Step 9: Newton on a sparse precision

Uses [A5](#gp-precision-a5).

At the current $\vect{x}$, a second-order expansion of the log likelihood in $\gvect{\eta}$ makes the log posterior quadratic, and its maximiser is the next iterate, so we will have:

$$
\left( \mat{Q}_\theta + \mat{A}^\top \mat{W} \mat{A} \right) \vect{x}^{\text{new}} = \mat{A}^\top \left( \mat{W} \gvect{\eta} + \nabla_{\gvect{\eta}} \log p(\vect{y} \mid \gvect{\eta}) \right)
$$ (gp-precision-eq-newton)

:::{dropdown} Code: Laplace at fixed θ

```python
# Shapes: N_* new places

# θ, fixed here: (r, σ) in km and logits
hypers = {"field.range_sigma": jnp.array([280.0, 4.7])}
# today (pyrox-lgm)
# (Q_θ + Aᵀ W A) x_new = Aᵀ(W η + ∇_η log p(y ∣ η)), iterated to the mode
laplace_post = rain_model.prior.condition_nongauss(hypers, lgm.Bernoulli(), rain_data)
# convergence flag, log q(y ∣ θ)
laplace_post.converged, laplace_post.log_marginal_approx
# today (pyrox-lgm)
# η_* moments under the Laplace posterior
# → (N_*,), (N_*,)
logit_mean, logit_variance = laplace_post.predict(new_rain_data)
```
:::

Each iteration is the Gaussian solve of [Step 4](#gp-precision-step-4) with the noise precision replaced by $\mat{W}$ and the data replaced by pseudo-observations, so it costs one sparse factorisation. At convergence, $\mat{Q}_{x \mid y} = \mat{Q}_\theta + \mat{A}^\top \mat{W} \mat{A}$ is the Laplace precision, and [Step 5](#gp-precision-step-5)'s identity at the mode is the Laplace {term}`evidence <Marginal likelihood>`. pyrox-lgm runs this as a damped Newton loop through `argminax.solve.laplace_mode`, so it traces and differentiates; on the rain window, at a {term}`range <Range>` of 280 km and a size of 4.7 logits, it converges to a log evidence of ${-386.28}$. For a Student-t point in the tail, $\mat{W}$ has a negative entry, which the damped loop handles, but it is the case to check `converged` on.

:::{prf:algorithm} The Laplace mode on a sparse precision
:label: gp-precision-alg-newton

**Input:** $\mat{Q}_\theta$, the {term}`projector <Projector>` $\mat{A}$, the likelihood, $\vect{y}$, a starting $\vect{x}$.

1. Repeat until $\vect{x}$ stops changing:
   1. Read the field at the measurements, $\gvect{\eta} = \mat{A}\vect{x}$.
   2. Take the slope and the curvature $\mat{W}$ of the log likelihood at $\gvect{\eta}$.
   3. Factor $\mat{Q}_\theta + \mat{A}^\top \mat{W} \mat{A}$, and solve [Eq. %s](#gp-precision-eq-newton) for the next $\vect{x}$.
   4. Move there, by a shorter (damped) step if the full one is too long.
2. Evaluate the evidence of [Step 5](#gp-precision-step-5) at the mode.

**Output:** the mode, the Laplace precision, the Laplace evidence, and `converged`, which says whether it settled.
:::

::::{dropdown} The evidence of Step 5, from Part 2
:::{embed} #gp-precision-eq-evidence
:::
::::

(gp-precision-step-10)=
### Step 10: Simplified Laplace and the VB mean correction

Uses [A5](#gp-precision-a5).

The Gaussian at the mode has the right curvature but not the right skewness or mean for a strongly non-Gaussian likelihood. INLA's simplified Laplace expands each latent marginal to third order, and its newer default shifts the mean in a low-dimensional subspace by a variational correction, so we will have:

$$
\tilde{p}(x_j \mid \vect{y}, \gvect{\theta}) = \mathcal{SN}\left( x_j \mid \hat{x}_j + \delta_j, \sigma_j^2, \gamma_j \right)
$$

where $\delta_j$ is the mean shift and $\gamma_j$ the skewness from the third derivatives of the log likelihood. In pyrox-lgm these are `strategy="sla"` and `strategy="vb"` (the default, as in R-INLA since 22.11), with `"gaussian"` keeping the plain Laplace marginals. For a Gaussian likelihood all three coincide. On the rain window the VB correction moves the field by up to 2.7 logits at the most extreme node, far from even odds, where it hardly changes a chance. There is no EP or posterior linearisation in pyrox-lgm; for those, the latent GP would go through pyrox-gp (moment form) or pyrox-ssm (state-space form).

(gp-precision-both)=
## The kernel's settings too

Now we put the {term}`hyperparameters <Hyperparameters>` back. There are three ways to do it: INLA's design over $\gvect{\theta}$ with the Laplace evidence of [Step 9](#gp-precision-step-9) (the full method), the same evidence inside NUTS, and joint sampling of $\vect{x}$ and $\gvect{\theta}$ after {term}`whitening <Whitening>` the field with its precision's Cholesky factor.

(gp-precision-step-11)=
### Steps 11 and 12: The Laplace evidence, inside INLA or NUTS

Uses [A5](#gp-precision-a5), and [Step 11](#gp-precision-step-11) also uses [A4](#gp-precision-a4).

:::::::{tab-set}
::::::{tab-item} Step 11 · INLA's design
[Step 7](#gp-precision-step-7)'s mixture is unchanged except that each design point's weight uses the Laplace evidence and its marginals use the corrected ones of [Step 10](#gp-precision-step-10), so we will have:

$$
\tilde{p}(\vect{u} \mid \vect{y}) \propto \left. \frac{p(\vect{y} \mid \vect{x}, \gvect{\theta}) p(\vect{x} \mid \gvect{\theta}) p(\gvect{\theta})}{\tilde{p}_G(\vect{x} \mid \vect{y}, \gvect{\theta})} \right\vert_{\vect{x} = \hat{\vect{x}}(\gvect{\theta})}
$$ (gp-precision-eq-laplace-posterior)

:::::{dropdown} The mixture of Step 7, from Part 2
::::{embed} #gp-precision-eq-mixture
::::
:::::

:::{dropdown} Code: full INLA on the rain gauges

```python
# Shapes: N = 14,861 gauges; n = 105 × 72 = 7,560 nodes; J = 2

# today (pyrox-lgm)
# p̃(u ∣ y) on R-INLA's grid, Laplace evidence and corrected marginals at each point
rain_fit = lgm.inla(
    rain_model, rain_data, theta_init=np.log([400.0, 3.0]), theta_tol=1e-2
)
# today (pyrox-lgm)
# (r, σ), in km and logits
range_sigma = rain_fit.hyperpar["field.range_sigma"]
range_sigma.mean, range_sigma.sd
```
:::

As seen above, this is the scheme that INLA is known for. On the rain window it takes 38 seconds, and it agrees with NUTS below to within a small fraction of a posterior standard deviation. On all 14,861 gauges it takes 2.2 minutes.
::::::

::::::{tab-item} Step 12 · NUTS
Replacing the design by NUTS draws over $\vect{u}$ gives the same posterior without [A4](#gp-precision-a4), at the cost of many more evidence evaluations, so we will have:

$$
\vect{u}^{(s)} \sim \tilde{p}(\vect{u} \mid \vect{y})
$$

$$
s = 1, \dots, S
$$

:::{dropdown} Code: Laplace evidence inside NUTS

```python
# Shapes: N = 1,091 gauges of the window; n = 31 × 31 = 961 nodes; J = 2

# today (pyrox-lgm)
rain_spec = rain_model.theta_spec()
# today (pyrox-lgm)
# (N, n) sparse operator
rain_projector = rain_model.projector(rain_data)


def model_laplace() -> None:
    # θ ~ PC prior on (r, σ)
    hypers = {
        name: numpyro.sample(name, prior) for name, (prior, _) in rain_spec.items()
    }
    # today (pyrox-lgm)
    # log p̃(y ∣ θ): the Laplace evidence at the mode x̂(θ)
    lgm.lgm_laplace_factor(
        "y",
        rain_model.prior,
        hypers,
        lgm.Bernoulli(),
        rain_data,
        projector=rain_projector,
    )


start = {"field.range_sigma": jnp.array([470.0, 6.2])}
# u⁽ˢ⁾ ~ p̃(u ∣ y)
nuts = MCMC(
    NUTS(model_laplace, init_strategy=init_to_value(values=start)),
    num_warmup=300,
    num_samples=700,
)
nuts.run(jr.key(2))
```
:::

On the rain window this takes 3.2 minutes for 700 draws with no divergences, and medians of 282 km for the range and 4.7 logits for the size, inside the INLA intervals. If the inner Newton loop gets near its iteration cap, divergences can appear, and `reject_unconverged=True` turns those draws into rejected proposals instead of wrong gradients.
::::::
:::::::

(gp-precision-step-13)=
### Step 13: Joint NUTS on a whitened GMRF

Sampling $\vect{x}$ directly gives the {term}`funnel <Funnel>` of the [moment form](#gp-moment). The precision-form version of whitening uses the Cholesky factor of $\mat{Q}_\theta$, not of the covariance, so we will have:

$$
\gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \mat{I}_n)
$$

$$
\mat{L}_\theta^\top \vect{x} = \gvect{\varepsilon}
$$

$$
\mat{Q}_\theta = \mat{L}_\theta \mat{L}_\theta^\top
$$

so $\vect{x} = \mat{L}_\theta^{-\top} \gvect{\varepsilon}$ is one sparse triangular solve, and $\mathrm{Cov}[\vect{x}] = \mat{Q}_\theta^{-1}$ as required. The intrinsic RW2 needs its null space (level and slope) handled separately, as two extra fixed effects. A {term}`GMRF <Gaussian Markov random field>` prior draw costs exactly this one solve, so joint NUTS over $(\gvect{\varepsilon}, \vect{u})$ needs a sparse factorisation of $\mat{Q}_\theta$ per {term}`leapfrog <Leapfrog>` step instead of one of $\mat{Q}_{x \mid y}$. On a regular lattice there is an even cheaper root. The Laplacian $\mat{L}$ of [Step 2](#gp-precision-step-2) has cosines as its eigenvectors, so a fast cosine transform $\mat{C}$ replaces the factor:

$$
\vect{x} = \mat{C}^\top \mathrm{diag}\left( \frac{1}{\tau h \left( \kappa^2 + \lambda_k / h^2 \right)} \right) \gvect{\varepsilon}
$$ (gp-precision-eq-transform)

$$
\mat{L} = \mat{C}^\top \mathrm{diag}(\lambda_k) \mat{C}
$$

:::{dropdown} Code: joint NUTS on the lattice, whitened by a cosine transform

```python
from jax.scipy.fft import idctn

# Shapes: n = 31 × 31 nodes, kept as a (31, 31) grid; N = 1,091 gauges

# ω_k = 2 - 2 cos(π k / 31): eigenvalues of the second difference along one axis
# → (31,)
axis_eigenvalues = 2.0 - 2.0 * jnp.cos(jnp.pi * jnp.arange(31) / 31)
# λ_kl = ω_k + ω_l: eigenvalues of the lattice Laplacian L
# (31,) → (31, 31)
laplacian_eigenvalues = axis_eigenvalues[:, None] + axis_eigenvalues[None, :]


def whitened_field(
    noise: Float[Array, "east north"],
    range_km: Float[Array, ""],
    marginal_sd: Float[Array, ""],
) -> Float[Array, "east north"]:
    # κ = √8 / r
    kappa = jnp.sqrt(8.0) / range_km
    # τ = 1 / (√(4π) κ σ)
    tau = 1.0 / (jnp.sqrt(4.0 * jnp.pi) * kappa * marginal_sd)
    # x = Cᵀ diag(1 / (τ h (κ² + λ / h²))) ε, with h = 50 km
    # (31, 31) → (31, 31)
    root = tau * 50.0 * (kappa**2 + laplacian_eigenvalues / 50.0**2)
    return idctn(noise / root, norm="ortho")


def model_joint() -> None:
    # (r, σ) ~ PC prior
    range_sigma = numpyro.sample("range_sigma", rain_spec["field.range_sigma"][0])
    # ε ~ 𝒩(0, I_n)
    noise = numpyro.sample("noise", dist.Normal(0, 1).expand([31, 31]).to_event(2))
    field = whitened_field(noise, range_sigma[0], range_sigma[1])
    # today (gaussx)
    # η = A x
    # (n,) → (N,)
    logits = rain_projector.mv(field.ravel())
    # y_i ~ Bernoulli(σ(η_i))
    numpyro.sample("y", dist.Bernoulli(logits=logits).to_event(1), obs=rain_data["y"])


# (ε, r, σ)⁽ˢ⁾ ~ p(ε, r, σ ∣ y)
joint_nuts = MCMC(NUTS(model_joint), num_warmup=500, num_samples=700)
joint_nuts.run(jr.key(3))
```
:::

:::{prf:algorithm} Joint NUTS on a whitened lattice field
:label: gp-precision-alg-joint

**Input:** measurements $\vect{y}$, the projector $\mat{A}$, the likelihood, a {term}`PC prior <Penalised-complexity prior>` on $r$ and $\sigma$, the eigenvalues $\lambda_k$ of the Laplacian.

1. At every point $(\gvect{\varepsilon}, r, \sigma)$ that NUTS visits:
   1. Compute $\kappa$ and $\tau$ from $r$ and $\sigma$ ([Step 2](#gp-precision-step-2)).
   2. Map the whitened values to the field with one cosine transform ([Eq. %s](#gp-precision-eq-transform)).
   3. Score it, $\sum_i \log p(y_i \mid \eta_i) + \log \mathcal{N}(\gvect{\varepsilon} \mid \vect{0}, \mat{I}_n) + \log p(r, \sigma)$, with $\gvect{\eta} = \mat{A}\vect{x}$.
   4. Move everything together along the gradient of that score.
2. After warm-up, keep the field and the settings from each draw.

**Output:** draws of the field and of its settings, with no Gaussian approximation and no sparse factor.
:::

This is where the precision form meets the [spectral form](#gp-spectral): the field on a lattice is also a sum of waves with random weights. On the rain window, 700 draws of the 961 nodes and the two settings take 33 seconds with no divergences, against 3.2 minutes for NUTS on the Laplace evidence. For a time series, `markov_gp_innovations_sample` ([Step 16 of the state-space form](#gp-state-space-step-16)) is the same idea built as a scan.

(gp-precision-step-14)=
### Step 14: A coarse mesh instead of inducing points

The precision form has no {term}`inducing points <Inducing points>` in the SVGP sense. Its analogue is to put the GMRF on a coarse mesh and interpolate to the observations, so we will have:

$$
\gvect{\eta} = \mat{A}_{\text{mesh}} \vect{x}_{\text{mesh}}
$$

$$
\mat{A}_{\text{mesh}} \in \mathbb{R}^{N \times n_{\text{mesh}}}
$$

This is what we have done all along on the maps, with 31,644 pixels on 16,898 nodes. Each row of $\mat{A}_{\text{mesh}}$ has only a few entries that are not zero. It is also how the SPDE approach handles SST from scattered drifters: the Matérn field lives on a triangulation with $n_{\text{mesh}} \ll N$ nodes, and each observation reads its triangle's three vertices. In pyrox-lgm this is the `SPDE` component with `project_points`; every scheme above applies unchanged, since only $\mat{A}$ changed.

### Running example: Where it rained on 23 May 2017

Now the rain, with INLA over all 14,861 gauges. The map is averaged over 33 settings of the kernel:

::::{figure}
:label: fig-gp-precision-wet-map

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "figure": "wet-map",
  "alt": "Map of the chance of rain over the United States on 23 May 2017"
}
:::

The chance that a gauge at each place collects 1 mm or more. Compare it with the dots in the first figure of the stations.
::::

And here are the different posteriors, on the window over the western plains and the Rockies (1,091 gauges, 961 nodes):

::::{figure}
:label: fig-gp-precision-p-rain

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-rain", "alt": "Posterior density of the range for rain. All five curves are wide, from about 150 to 500 km, and joint NUTS sits about 30 km to the left of the others"
    }
  ],
  "legend": [
    ["f4", "mean-field VI"],
    ["f3", "full-rank VI"],
    ["f2", "NUTS on the Laplace evidence"],
    ["f1", "INLA"],
    ["muted", "joint NUTS"]
  ]
}
:::

INLA's curve is drawn through its three quantiles.
::::

| Method | What happens to the field | Range $r$, km | Size $\sigma$, logits | Time |
|:--|:--|--:|--:|--:|
| **The window**, 1,091 gauges and 961 nodes |  |  |  |  |
| INLA ([Step 11](#gp-precision-step-11)) | Laplace | 280 \[175, 478\] | 4.5 \[3.2, 6.7\] | 38 s |
| Mean-field VI | Laplace | 279 \[184, 416\] | 4.5 \[3.3, 6.1\] | 5.0 min |
| Full-rank VI | Laplace | 289 \[176, 466\] | 4.7 \[3.3, 6.7\] | 5.1 min |
| NUTS ([Step 12](#gp-precision-step-11)) | Laplace | 282 \[178, 521\] | 4.7 \[3.2, 7.4\] | 3.2 min |
| Joint NUTS ([Step 13](#gp-precision-step-13)) | sampled | 247 \[151, 448\] | 4.8 \[3.5, 7.3\] | 33 s |
| **All gauges**, 14,861 gauges and 7,560 nodes |  |  |  |  |
| INLA, 33 settings | Laplace | 476 \[389, 594\] | 6.2 \[5.2, 7.5\] | 2.2 min |

Brackets hold 95 % of the posterior. The first four rows use the same Laplace evidence and only differ in how they explore the settings, and they agree. The ridge between range and size is weaker here than for the sea, so even {term}`mean-field <Mean-field>` VI does well. Joint NUTS does not use Laplace, and it prefers a range about 30 km shorter. That gap is what Laplace costs on yes or no data, and it is small next to the width of the brackets.

What does this say about the rain? At 211 km the correlation has dropped to one half, so the rain of that day came in patches of a few hundred kilometres, which is the size of a front and not of a single shower. The size of 6.2 logits says that the patches have sharp edges: one standard deviation above even odds is already a chance of 99.8 %. Only 41 % of the country has a chance between 10 and 90 %. This is also a warning about single storms, since nothing narrower than the 50 km lattice can be on this map.

### Running example: The same field under three other likelihoods

Finally, the other three questions. The lattice and the solver stay, and we swap the likelihood. The two temperature maps have a second field that multiplies the height of the ground, so that the cooling per kilometre can change from place to place. These fits use only the best settings of the kernel, without the average.

::::{figure}
:label: fig-gp-precision-us-maps

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "figure": "us-maps",
  "alt": "Four maps of the United States: expected days of heavy rain, hottest reading of 2017, daytime high of 15 January 2017 with a Student-t, and how far Gaussian noise moves that last map"
}
:::

The last map is the Gaussian fit minus the Student-t fit, in °C, with the ten failed readings ringed. The spots are the broken thermometers.
::::

| Question | Likelihood | What the settings mean |
|:--|:--|:--|
| Heavy-rain days | Poisson, rate $e^{\eta}$ | Range 452 km. A size of 1.58 on the log scale is a factor of 4.9 between a typical wet region and the average one. The map goes from almost 0 to 28 days |
| Hottest reading | GEV, location $\eta$ | Scale 1.12 °C and shape −0.14. A negative shape means that there is a hottest possible reading, here 8.2 °C above the location. On average the hottest reading drops by 2.2 °C per km of height |
| High of one day | Student-t, 4 degrees of freedom | Range 1,787 km: a winter day is set by air masses as large as half the country. The scale of a normal station is 1.3 °C |

The last row shows what the likelihood is for. A thermometer in California says 53.9 °C, and one in Oregon says 30.0 °C, both in January. The Student-t gives the two about 1 % of the weight of a normal station, and puts the real highs at 16.5 and 1.2 °C. Gaussian noise has to believe them a little, so its map is up to 5.5 °C off around such a station.

Two practical notes. The Laplace search did not converge with the Student-t, so that fit repeats a Gaussian solve and lowers the weight of the outliers each time. And the GEV density is zero above its upper limit, so the logarithm has to be continued smoothly just before that limit, or Newton's method fails.
