---
title: "3 · Other likelihoods: Laplace, joint sampling and Fourier features"
subtitle: "Fully Bayesian Gaussian processes · spectral form"
short_title: "Other likelihoods"
description: "Rain or no rain, storm counts, hottest days and unchecked readings as a sum of waves: Laplace in weight space, joint sampling of weights and settings, and variational Fourier features."
label: "gp-spectral-other"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "spectral form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  ELBO: Evidence lower bound
  SVGP: Sparse variational Gaussian process
  EP: Expectation propagation
  GEV: Generalised extreme value distribution
---

+++ {"part": "abstract"}

Was there rain under the satellite, and what if some readings are broken? We first find the Laplace approximation on the weights at one fixed kernel, and then let the kernel's settings move again.

+++

Now the likelihood is not Gaussian. The plan is the same as in the other forms: approximate the posterior of the latent by a Gaussian. The new part is that the latent is $\vect{w} \in \mathbb{R}^M$, not $f(\vect{x}) \in \mathbb{R}^N$, so Newton's method works on an $M \times M$ Hessian, and the site methods of the moment form apply with a low-rank Gram.

:::{prf:assumption} The likelihood factorises over observations
:label: gp-spectral-a5
:enumerator: A5
Let's assume each observation depends only on its own $f(x_i) = \gvect{\phi}_\theta(x_i)^\top \vect{w}$.

$$
p(\vect{y} \mid \vect{w}) = \prod_{i} p(y_i \mid \gvect{\phi}_\theta(x_i)^\top \vect{w})
$$
:::

:::{aside}
**A5 breaks** for coupled observations; then the Hessian below is no longer $\gmat{\Phi}^\top\mat{W}\gmat{\Phi}$ with diagonal $\mat{W}$.
:::

(gp-spectral-step-10)=
### Step 10: Laplace in weight space

Uses [A5](#gp-spectral-a5).

The log posterior of the {term}`weights <Weights>` is the log likelihood plus $-\frac{1}{2}\Vert\vect{w}\Vert^2$, so for a Newton step, and for the Laplace {term}`evidence <Marginal likelihood>` at the mode, we will have:

$$
\mat{H} = \mat{I}_M + \gmat{\Phi}_\theta^\top \mat{W} \gmat{\Phi}_\theta
$$

$$
\vect{w}^{\text{new}} = \vect{w} + \mat{H}^{-1}\left( \gmat{\Phi}_\theta^\top \nabla_{\vect{f}} \log p(\vect{y} \mid \vect{f}) - \vect{w} \right)
$$ (gp-spectral-eq-newton)

$$
\log p(\vect{y} \mid \gvect{\theta}) \approx \log p(\vect{y} \mid \hat{\vect{w}}) - \frac{1}{2}\Vert\hat{\vect{w}}\Vert^2 - \frac{1}{2}\log\det\mat{H}
$$ (gp-spectral-eq-laplace-evidence)

:::{prf:algorithm} Laplace on the weights
:label: gp-spectral-alg-laplace

**Input:** the features $\gmat{\Phi}_\theta$ of one kernel, the likelihood, $\vect{y}$, a starting $\vect{w}$.

1. Repeat until $\vect{w}$ stops changing:
   1. Compute the signal, $\vect{f} = \gmat{\Phi}_\theta \vect{w}$.
   2. Take the slope and the curvature $\mat{W}$ of the log likelihood at each $f_i$.
   3. Factor $\mat{H} = \mat{I}_M + \gmat{\Phi}_\theta^\top \mat{W} \gmat{\Phi}_\theta$ and take the Newton step ([Eq. %s](#gp-spectral-eq-newton)).
2. Evaluate the Laplace evidence at the mode $\hat{\vect{w}}$ ([Eq. %s](#gp-spectral-eq-laplace-evidence)).

**Output:** the Gaussian $\mathcal{N}(\hat{\vect{w}}, \mat{H}^{-1})$ over the weights, and the Laplace evidence.
:::

On the rain in the window, at a fixed kernel ($\sigma^2 = 1.4$, $\ell$ = 2,400 km east and 1,050 km north), Newton converges in 8 iterations to a log evidence of −833.82. The same Laplace approximation with the dense Gram gives −834.25 and takes 37 seconds instead of 4. The chance of rain moves by 0.02 at most, and four times as many {term}`waves <Basis function>` change nothing, so what is left comes from the {term}`box <Box>` and not from the waves. Gauss–Newton replaces $\mat{W}$ by the Fisher information, which is the same for the Bernoulli with a logit link.

(gp-spectral-step-11)=
### Step 11: Sites through a low-rank Gram

Uses [A5](#gp-spectral-a5).

The site methods of the moment form (posterior linearisation and EP) only need the prior covariance of $\vect{f}$, and here it is low rank, so the site posterior is, by {term}`Woodbury <Woodbury identity>` again:

$$
\mathrm{Cov}[\vect{f} \mid \text{sites}] = \gmat{\Phi}_\theta \left( \mat{I}_M + \gmat{\Phi}_\theta^\top \gmat{\Lambda} \gmat{\Phi}_\theta \right)^{-1} \gmat{\Phi}_\theta^\top
$$

with $\gmat{\Lambda}$ the diagonal site precisions. So each EP or PL sweep costs $O(NM^2)$. pyrox does not package these for a feature basis (pyrox-gp's strategies take a kernel and build its Gram); the Laplace and joint-sampling routes are the ones used here, and the {term}`cavity <Cavity>` rules are those of [Steps 15 and 16 of the moment form](#gp-moment-step-15).

(gp-spectral-both)=
## The kernel's settings too

Now we put the {term}`hyperparameters <Hyperparameters>` back. Two routes suit this form: sample the {term}`whitened <Whitening>` weights jointly with $\gvect{\theta}$, which has no {term}`funnel <Funnel>` since $\vect{w}$ is a priori independent of $\gvect{\theta}$, and use the basis as {term}`inducing features <Variational Fourier features>` in an SVGP bound, where the inducing covariance becomes diagonal.

(gp-spectral-step-12)=
### Step 12: Joint NUTS on non-centred weights

The joint density over weights and hyperparameters is a plain NumPyro model, so we will have:

$$
p(\vect{w}, \gvect{\psi} \mid \vect{y}) \propto \prod_i p(y_i \mid \gvect{\phi}_\theta(x_i)^\top\vect{w}) \mathcal{N}(\vect{w} \mid \vect{0}, \mat{I}_M) p(\gvect{\psi})
$$ (gp-spectral-eq-joint)

:::{dropdown} Code: joint NUTS on non-centred weights

```python
# Shapes: N = 3,696 readings; M = 243 weights; J = 4 (the window)


def model_joint() -> None:
    # θ_j ~ LogNormal(0, 1), and no noise variance
    hypers = {
        name: numpyro.sample(name, dist.LogNormal(0.0, 1.0))
        for name in INIT
        if name != "noise_var"
    }
    # w ~ 𝒩(0, I_M), independent of θ a priori
    # → (M,)
    weights = numpyro.sample("w", dist.Normal(0, 1).expand([243]).to_event(1))
    # user
    # (Φ_θ)_ij = √S_θ(ω_j) φ_j(x_i)
    # (N, 2) → (N, M)
    features = sea_features(hypers, rain_xy)
    # f = Φ_θ w
    # → (N,)
    latent_f = numpyro.deterministic("f", einx.dot("n m, m -> n", features, weights))
    # y_n ~ Bernoulli(σ(f_n))
    numpyro.sample("obs", dist.Bernoulli(logits=latent_f), obs=rained)


# (w, θ) ~ p(w, θ ∣ y)
nuts = MCMC(NUTS(model_joint), num_warmup=400, num_samples=700)
nuts.run(jr.key(3))
```
:::

:::{prf:algorithm} Joint NUTS on the weights and the settings
:label: gp-spectral-alg-joint

**Input:** the waves without a kernel $\gmat{\Phi}_0$, $\vect{y}$, the likelihood, a kernel with priors.

1. At every point $(\vect{w}, \gvect{\psi})$ that NUTS visits:
   1. Set $\gvect{\theta} = \exp(\gvect{\psi})$ and read the spectrum at each wave.
   2. Compute the signal, $\vect{f} = \gmat{\Phi}_0 \mat{D}_\theta \vect{w}$: one product, and no factor.
   3. Score it, $\sum_i \log p(y_i \mid f_i) + \log \mathcal{N}(\vect{w} \mid \vect{0}, \mat{I}_M) + \log p(\gvect{\psi})$.
   4. Move $\vect{w}$ and $\gvect{\psi}$ together along the gradient of that score.
2. After warm-up, keep the weights and the settings from each draw.

**Output:** draws of the signal and of the settings, with no Gaussian approximation.
:::

On the rain in the window this takes 87 seconds on one core with 2 divergences in 700 draws, with posterior medians $\sigma^2 = 0.69$ and $\ell$ = 1,990 km east and 640 km north. {term}`Mean-field <Mean-field>` VI on the same model takes 11 seconds and gives brackets that are too narrow (the table is at the end of this part).

To see what the likelihood does, we swap the Bernoulli for a Gaussian or a Student-t, on the raw readings of the window. Of those 3,675 readings, 262 fail the quality check, and the worst one is almost 5 m too low. We compare each fit with the map from the checked readings:

| Likelihood, joint NUTS | East, north lengthscale, km | Scale of the noise, cm | Typical, largest distance to the checked map, cm | Time |
|:--|--:|--:|--:|--:|
| Gaussian (1 divergent draw of 500) | 2,780, 710 | 12.9 | 2.1, 8.3 | 2.0 min |
| Student-t, 4 degrees of freedom (0 divergent) | 1,383, 620 | 5.5 | 1.2, 5.8 | 5.5 min |

So the Gaussian model blames the bad readings on noise everywhere. With a noise three times too large it trusts the good readings less, and it smooths the map until patches are twice as long as they should be. The Student-t model stays close to the checked map without anybody removing a reading. It needs a small step size: with NumPyro's default `target_accept_prob=0.8`, 115 of 400 draws diverged, and with 0.97 none did.

:::{prf:assumption} The basis is the inducing set
:label: gp-spectral-a6
:enumerator: A6
Lastly, let's assume the projections of $f$ onto the first $M$ eigenfunctions carry what the data say about it. Then they can be {term}`inducing variables <Inducing points>`, with a diagonal prior covariance.

$$
u_j = \langle f, \phi_j \rangle
$$

$$
\mathrm{Cov}[u_j, u_{j'}] = S_\theta(\omega_j) \delta_{jj'}
$$
:::

:::{aside}
**A6 breaks** for frequencies past $\omega_M$ that the data resolve; then raise $M$.
:::

(gp-spectral-step-13)=
### Step 13: Variational Fourier features

Uses [A6](#gp-spectral-a6).

The SVGP bound of the [moment form](#gp-moment) ([Step 19 there](#gp-moment-step-19)) applies with $\mat{K}_{uu}$ diagonal and $\mat{K}_{ux}\mat{K}_{uu}^{-1} = \gvect{\phi}(x)$, so we will have:

$$
\mathcal{L} = \sum_i \mathbb{E}_{q(f_i)}[\log p(y_i \mid f_i)] - \mathrm{KL}\left( q(\vect{u}) \Vert \mathcal{N}(\vect{0}, \mathrm{diag}S_\theta(\gvect{\omega})) \right)
$$ (gp-spectral-eq-vff)

:::{dropdown} Code: variational Fourier features

```python
import gaussx_infer
import pyrox_gp as px

# Shapes: N = 3,696 readings; M = 11 × 22 = 242 Fourier inducing features

# x̃ = (east / 2.3, north): one lengthscale for both axes of the squeezed map
# (N, 2) → (N, 2)
squeezed_xy = rain_xy / jnp.array([2.3, 1.0])


def model_vff() -> None:
    # today (pyrox-gp)
    # params Matern.variance, Matern.lengthscale
    kernel = px.Matern(init_variance=1.5, init_lengthscale=1.0, nu=2.5)
    # today (pyrox-gp)
    # K_uu = diag S_θ(ω_j), K_xu K_uu⁻¹ = φ(x)
    inducing = px.FourierInducingFeatures.init(
        in_features=2, num_basis_per_dim=(11, 22), L=SQUEEZED_HALF_WIDTHS
    )
    # today (pyrox-gp)
    sparse_prior = px.SparseGPPrior(kernel=kernel, inducing=inducing, jitter=1e-6)
    # q(v) = 𝒩(m_v, L_v L_vᵀ), whitened
    guide_mean = numpyro.param("u_mean", jnp.zeros(242))
    guide_tril = numpyro.param(
        "u_tril", 0.1 * jnp.eye(242), constraint=dist.constraints.lower_cholesky
    )
    # today (pyrox-gp)
    # ℒ = ∑_n 𝔼_q(f_n)[log p(y_n ∣ f_n)] - KL(q(u) ‖ 𝒩(0, diag S_θ(ω)))
    px.svgp_factor(
        "elbo",
        sparse_prior,
        px.WhitenedGuide(guide_mean, guide_tril),
        px.BernoulliLikelihood(),
        squeezed_xy,
        rained,
        integrator=gaussx_infer.GaussHermiteIntegrator(order=20),
    )


step_size = optax.cosine_decay_schedule(0.03, 4000, 0.02)
vff_fit = SVI(model_vff, empty_guide, optax.adam(step_size), Trace_ELBO()).run(
    jr.key(1), 4000
)
```
:::

:::{prf:algorithm} Variational Fourier features
:label: gp-spectral-alg-vff

**Input:** the readings, the likelihood, $M$ waves as inducing features, a first $q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})$ and a first $\gvect{\theta}$.

1. Repeat for a fixed number of steps:
   1. Read the prior variances of the features from the spectrum: they are a diagonal, so there is nothing to factor.
   2. Compute the mean and variance of each $q(f_i)$ from $q(\vect{u})$.
   3. Average $\log p(y_i \mid f_i)$ over $q(f_i)$ by quadrature, sum over $i$, and subtract the KL ([Eq. %s](#gp-spectral-eq-vff)).
   4. Move $\vect{m}$, $\mat{S}$ and $\gvect{\theta}$ one gradient step uphill.

**Output:** $q(\vect{u})$, one $\gvect{\theta}$, and the ELBO.
:::

On the rain in the window this takes 4.5 minutes and reaches an ELBO of −871.3 nats, with $\sigma^2 = 2.3$ and $\ell$ = 1,147 km east and 499 km north. The inducing features take one {term}`lengthscale <Lengthscale>` for all axes, so we first squeeze the map by 2.3 to the east, and this model has no offset. The Laplace evidence at the same settings is −860.7, so the bound sits 10.6 nats below it. My guess is that the 29,000 free entries of $\mat{L}_v$ are not fully converged after 4,000 Adam steps. The kernel's own parameters are registered by pyrox-gp's `Parameterized` kernel under `Matern.variance` and `Matern.lengthscale`, so they are type-II point estimates; a Bayesian $\gvect{\theta}$ would set priors on them with `set_prior` and add an autoguide.

### Running example: Where it rained under the satellite

Now the rain. The map uses all 14,268 readings and the Laplace approximation of [Step 10](#gp-spectral-step-10) at the best settings, from an earlier fit:

::::{figure}
:label: fig-gp-spectral-pa-rain

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "pa-rain",
  "alt": "Map of the chance of rain in one reading over the tropical Pacific, highest just north of the equator and in the far west"
}
:::

The rain follows the warm water: a band just north of the equator, and the far west. The dry corner in the south-east is over the cold water off Peru and Chile.
::::

And here are the different posteriors on the window, with everything in this part switched on:

| Method | What happens to the weights | East $\ell_e$, km | North $\ell_n$, km | Size $\sigma$, logits | Time |
|:--|:--|--:|--:|--:|--:|
| Joint NUTS ([Step 12](#gp-spectral-step-12)) | sampled | 1,990 \[810, 4,310\] | 640 \[220, 1,170\] | 0.83 \[0.53, 1.44\] | 87 s |
| Mean-field VI, same model | one Gaussian each | 2,120 \[1,440, 3,090\] | 610 \[430, 860\] | 0.61 \[0.52, 0.74\] | 11 s |
| Variational Fourier features ([Step 13](#gp-spectral-step-13)) | one joint Gaussian | 1,147 | 499 | 1.52 | 4.5 min |

Brackets hold 90 % of the posterior. Joint NUTS had 2 divergent draws out of 700. Mean-field VI is too sure of the settings again, but its chances of rain differ from those of NUTS by 0.016 at most. The last row has no offset, so its field also has to explain that rain is rare, and it comes out larger and with shorter patches.

What does this say about the rain? Its patches have about the same shape as those of the sea level, long to the east and short to the north, but we know their size far less well: the bracket to the north goes from 220 to 1,170 km, against 420 to 600 km for the sea level. A yes or no carries much less information than a height in centimetres, and only 226 of the 3,696 readings in the window say yes.

### Running example: The same waves under other likelihoods

The waves and the kernel do not care about the likelihood, so we can ask other questions of other seas. These are earlier fits, each at its best settings:

::::{figure}
:label: fig-gp-spectral-pa-hot

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "pa-storms",
  "alt": "Two maps: tropical storms born per cell from 1980 to 2024, and the expected number from the model"
}
:::

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "pa-hot",
  "alt": "Two maps: the mean of the hottest day of the year in the sea temperature, observed and from the model"
}
:::

Left: the data. Right: the fit. One cell is one degree wide. The storms are counted over 45 years, and the sea temperatures are averaged over the 20 years from 2005 to 2024.
::::

::::{figure}
:label: fig-gp-spectral-pa-raw

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "pa-raw",
  "alt": "Two maps: the sea level from the raw readings with a Student-t, and how far Gaussian noise moves that map"
}
:::

The last map is the Gaussian fit minus the Student-t fit, in cm.
::::

| Question | Likelihood | Rows, weights | What the settings mean |
|:--|:--|--:|:--|
| Storm births per cell | Poisson, rate $e^{f}$ | 2,398, 385 | 1,136 storms were born, and 71 % of the cells had none. The lengthscales are 5,100 km to the east and 950 km to the north: storms are born in one long band. The rate goes from almost 0 to 2.3 per cell in 45 years |
| Hottest day of the year | GEV, location $f$ | 8,960, 213 | Scale 0.35 °C and shape −0.13. A negative shape means that there is a hottest possible day, here 2.7 °C above the location. Each year gets its own weight as well: 2024 was 0.44 °C hotter than usual, and 2007 was 0.47 °C cooler |
| Raw sea level | Student-t, 3.2 degrees of freedom (fitted) | 14,156, 793 | The scale of a normal reading is 5.0 cm. Under a Gaussian it is 15.3 cm, three times larger, and the map moves by up to 14 cm |
