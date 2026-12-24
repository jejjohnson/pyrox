---
title: "2 · Gaussian noise: collapse the weights, then the kernel"
subtitle: "Fully Bayesian Gaussian processes · spectral form"
short_title: "Gaussian noise"
description: "Fully Bayesian GP regression with Gaussian noise in the spectral form: the Woodbury evidence, a score that no longer needs the readings, ML-II, ensembles, VI and NUTS, and the map of the El Niño of 2015 from 793 weights."
label: "gp-spectral-gaussian"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "spectral form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  ELBO: Evidence lower bound
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  RQ: Rational quadratic
---

+++ {"part": "abstract"}

With Gaussian noise the weights integrate out exactly. We derive the score, make its price independent of the number of readings, run four schemes on it, and map the El Niño.

+++

This is the setting of @lalchand2019 in the spectral form. The plan is to derive the {term}`evidence <Marginal likelihood>` of the linear model with an $M \times M$ factor, then go through the outer schemes, and end with the predictive mixture. The interesting result comes from CO₂, where the point estimate and the Bayesian average disagree by a factor of two in RMSE.

:::{prf:assumption} Gaussian likelihood
:label: gp-spectral-a1
:enumerator: A1
Let's assume the observations are the {term}`latent function <Latent function>` plus independent Gaussian noise. For a checked sea level averaged along 200 km of track, and for a monthly CO₂ mean, this is fair. Here the noise also absorbs whatever is too narrow for the {term}`waves <Basis function>`.

$$
y_i = f(x_i) + \varepsilon_i
$$

$$
\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)
$$
:::

:::{aside}
**A1 breaks** for counts, outliers or labels; then use [Part 3](#gp-spectral-other).
:::

(gp-spectral-step-5)=
### Step 5: The evidence by Woodbury

Uses [A1](#gp-spectral-a1).

The marginal of $\vect{y}$ has covariance $\gmat{\Phi}_\theta\gmat{\Phi}_\theta^\top + \sigma_n^2\mat{I}$, and the {term}`Woodbury identity <Woodbury identity>` and the matrix determinant lemma move both the solve and the determinant to $M \times M$, so we will have:

$$
\mat{B} = \mat{I}_M + \sigma_n^{-2} \gmat{\Phi}_\theta^\top \gmat{\Phi}_\theta = \mat{L}_B \mat{L}_B^\top
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2\sigma_n^2} \left( \vect{y}^\top\vect{y} - \sigma_n^{-2} \Vert \mat{L}_B^{-1} \gmat{\Phi}_\theta^\top \vect{y} \Vert^2 \right) - \sum_{j} \log (L_B)_{jj} - \frac{N}{2} \log 2\pi\sigma_n^2
$$ (gp-spectral-eq-score)

:::{dropdown} Code: the Woodbury evidence

```python
import gaussx_linalg as gl
import lineax as lx

# Shapes: N = 12,345 readings; M = 793 weights


def woodbury_log_evidence(features, values, noise_var):
    num_obs, num_weights = features.shape
    # Φ_θᵀ Φ_θ
    # → (M, M)
    gram = einx.dot("n i, n j -> i j", features, features)
    # today (lineax)
    # B = I_M + σ⁻² Φ_θᵀ Φ_θ
    # (M, M) PSD operator
    inner = lx.MatrixLinearOperator(
        jnp.eye(num_weights) + gram / noise_var, lx.positive_semidefinite_tag
    )
    # b = Φ_θᵀ y
    # → (M,)
    projected = einx.dot("n m, n -> m", features, values)
    # today (gaussx_linalg)
    # c = B⁻¹ b
    # → (M,)
    solved = gl.solve(inner, projected)
    # yᵀ(Φ_θ Φ_θᵀ + σ²_n I)⁻¹ y = σ⁻² yᵀy - σ⁻⁴ bᵀc
    # → ()
    quad_form = (
        einx.dot("n, n ->", values, values) / noise_var
        - einx.dot("m, m ->", projected, solved) / noise_var**2
    )
    # today (gaussx_linalg)
    # log det(Φ_θ Φ_θᵀ + σ²_n I) = log det B + N log σ²_n
    # → ()
    log_det = gl.logdet(inner) + num_obs * jnp.log(noise_var)
    # log p(y ∣ θ) = -½ yᵀC⁻¹y - ½ log det C - ½ N log 2π
    # → ()
    return -0.5 * quad_form - 0.5 * log_det - 0.5 * num_obs * jnp.log(2 * jnp.pi)
```
:::

The cost is $O(NM^2 + M^3)$: for the sea level, forming $\gmat{\Phi}_\theta^\top\gmat{\Phi}_\theta$ is $12{,}345 \times 793^2$ and the factor is ${793}^3$, and one value with its gradient takes 0.86 seconds on one core. For CO₂ it is $545 \times 368^2$ and ${368}^3$, and it takes 30 ms, against 87 ms for the [state-space filter](#gp-state-space-budget). The weight posterior is $\mathcal{N}(\sigma_n^{-2}\mat{B}^{-1}\gmat{\Phi}_\theta^\top\vect{y}, \mat{B}^{-1})$, and predictions are $\gmat{\Phi}_{\theta *}$ times it.

:::{dropdown} Code: the map from the weights

```python
# Shapes: N = 12,345 readings; N_* new places; M = 793 weights


def predict_from_weights(features, values, noise_var, new_features):
    # today (lineax)
    # B = I_M + σ⁻² Φ_θᵀ Φ_θ
    # (M, M) PSD operator
    inner = lx.MatrixLinearOperator(
        jnp.eye(features.shape[1])
        + einx.dot("n i, n j -> i j", features, features) / noise_var,
        lx.positive_semidefinite_tag,
    )
    # today (gaussx_linalg)
    # w̄ = σ⁻² B⁻¹ Φ_θᵀ y
    # → (M,)
    weight_mean = gl.solve(inner, einx.dot("n m, n -> m", features, values)) / noise_var
    # today (gaussx_linalg)
    # B⁻¹ Φ_θ*ᵀ, one solve per new place
    # (N_*, M) → (N_*, M)
    solved = jax.vmap(lambda row: gl.solve(inner, row))(new_features)
    # μ_* = Φ_θ* w̄
    # → (N_*,)
    mean = einx.dot("s m, m -> s", new_features, weight_mean)
    # σ²_* = diag(Φ_θ* B⁻¹ Φ_θ*ᵀ)
    # → (N_*,)
    variance = einx.dot("s m, s m -> s", new_features, solved)
    return mean, variance
```
:::

There is one more thing that only this form can do. The settings $\gvect{\theta}$ enter the features as one factor per wave, so we can pull them out of the sum over the readings:

$$
\gmat{\Phi}_\theta = \gmat{\Phi}_0 \mat{D}_\theta
$$

$$
\mat{D}_\theta = \mathrm{diag}\left( \sqrt{S_\theta(\omega_j)} \right)
$$

$$
\gmat{\Phi}_\theta^\top \gmat{\Phi}_\theta = \mat{D}_\theta \left( \gmat{\Phi}_0^\top \gmat{\Phi}_0 \right) \mat{D}_\theta
$$ (gp-spectral-eq-summaries)

where $\gmat{\Phi}_0$ holds the waves without a kernel. The matrix in the middle and the vector $\gmat{\Phi}_0^\top \vect{y}$ never change, so we compute them once and then forget the readings. It is like keeping the monthly means of a mooring instead of every sample, except that here nothing is lost. The score then costs $O(M^3)$ for any $N$: 90 ms instead of 0.86 seconds, with the same answer to 12 digits.

:::{prf:algorithm} Many scores from one pass over the readings
:label: gp-spectral-alg-summaries

**Input:** the waves without a kernel $\gmat{\Phi}_0$, the readings $\vect{y}$, and the kernels $\gvect{\theta}$ to score.

1. Compute $\gmat{\Phi}_0^\top \gmat{\Phi}_0$, $\gmat{\Phi}_0^\top \vect{y}$ and $\vect{y}^\top \vect{y}$, once. The readings are not needed any more.
2. For each kernel $\gvect{\theta}$ that the outer scheme asks for:
   1. Read the spectrum at each wave, $\mat{D}_\theta = \mathrm{diag}(\sqrt{S_\theta(\omega_j)})$.
   2. Rescale the summaries, $\mat{B} = \mat{I}_M + \sigma_n^{-2} \mat{D}_\theta (\gmat{\Phi}_0^\top \gmat{\Phi}_0) \mat{D}_\theta$.
   3. Factor $\mat{B} = \mat{L}_B \mat{L}_B^\top$ and evaluate [Eq. %s](#gp-spectral-eq-score).

**Output:** one exact score per kernel, at a price that does not depend on $N$.
:::

:::{dropdown} Code: the score from the summaries, without the readings

```python
# Shapes: N = 12,345 readings; M = 793 weights

# θ = 1 everywhere: only the waves matter here
unit_waves = kl.LaplaceEigenfunctionFeatures(WAVES, L=BOX_HALF_WIDTHS).fit(
    kl.Matern(nu=2.5), sea_xy
)
# today (kernellib)
# S_1(ω_j), the spectrum that has to come out again
# → (M - 1,)
unit_density = kl.Matern(nu=2.5).spectral_density(unit_waves.frequencies)
# φ_j(x_n), the waves without a kernel, and a column of ones for the offset
# → (N, M)
bare = jnp.concatenate(
    [jnp.ones((sea_xy.shape[0], 1)), unit_waves(sea_xy) / jnp.sqrt(unit_density)],
    axis=1,
)
# G = φᵀφ, g = φᵀy, yᵀy: the only things we keep from the readings
# → (M, M), (M,), ()
bare_gram = einx.dot("n i, n j -> i j", bare, bare)
bare_values = einx.dot("n m, n -> m", bare, sea_level)
sum_squares = einx.dot("n, n ->", sea_level, sea_level)


def summary_log_evidence(hypers, num_obs):
    kernel = kl.Matern(
        variance=hypers["var"],
        lengthscale=jnp.stack([hypers["ell_east"], hypers["ell_north"]]),
        nu=2.5,
    )
    # s_θ = (√b, √S_θ(ω_1), …), the only place where θ enters
    # → (M,)
    amplitude = jnp.concatenate(
        [
            jnp.sqrt(hypers["level_var"])[None],
            jnp.sqrt(kernel.spectral_density(unit_waves.frequencies)),
        ]
    )
    # Φ_θᵀ Φ_θ = diag(s_θ) G diag(s_θ)
    # → (M, M)
    gram = einx.multiply("i, i j, j -> i j", amplitude, bare_gram, amplitude)
    # today (lineax)
    # B = I_M + σ⁻² diag(s_θ) G diag(s_θ)
    # (M, M) PSD operator
    inner = lx.MatrixLinearOperator(
        jnp.eye(amplitude.shape[0]) + gram / hypers["noise_var"],
        lx.positive_semidefinite_tag,
    )
    # b = diag(s_θ) g
    # → (M,)
    projected = amplitude * bare_values
    # yᵀ C⁻¹ y = σ⁻² yᵀy - σ⁻⁴ bᵀ B⁻¹ b
    # → ()
    quad_form = (
        sum_squares / hypers["noise_var"]
        - einx.dot("m, m ->", projected, gl.solve(inner, projected))
        / hypers["noise_var"] ** 2
    )
    # today (gaussx_linalg)
    # log det C = log det B + N log σ²_n
    # → ()
    log_det = gl.logdet(inner) + num_obs * jnp.log(hypers["noise_var"])
    # log p(y ∣ θ) = -½ yᵀC⁻¹y - ½ log det C - ½ N log 2π
    # → ()
    return -0.5 * quad_form - 0.5 * log_det - 0.5 * num_obs * jnp.log(2 * jnp.pi)
```
:::

:::{prf:assumption} Positive hyperparameters in log space
:label: gp-spectral-a2
:enumerator: A2
Let's assume each hyperparameter is positive with a log-normal prior centred on one for the sea level (and on $e^{-2}$ for the noise variance), and on the values of @rasmussen2006 for CO₂. In the spectral form the prior needs to be tighter, $\psi_j \sim \mathcal{N}(\log\theta_j^{(0)}, 1)$, than the vague one of @lalchand2019, which has a standard deviation of 3 in log space, because an extreme draw of a {term}`lengthscale <Lengthscale>` pushes $S_\theta(\omega_j)$ to underflow for every $j$, and the features then return NaN.

$$
\theta_j \sim \mathrm{LogNormal}(\log \theta_j^{(0)}, 1)
$$
:::

:::{aside}
**A2 breaks** with the vague $\mathrm{LogNormal}(\cdot, 3)$ of @lalchand2019: the VI fits returned NaN on CO₂. Then tighten the prior, or bound the lengthscale by the {term}`box <Box>` ($\ell < L$) and by the highest frequency ($\ell > c/\omega_M$).
:::

(gp-spectral-step-6)=
### Step 6: ML-II

Uses [A2](#gp-spectral-a2).

{term}`ML-II <ML-II>` maximises the Woodbury evidence, so we will have:

$$
\hat{\gvect{\theta}}_{\text{ML}} = \arg\max_{\gvect{\theta}} \log \mathcal{N}\left( \vect{y} \mid \vect{0}, \gmat{\Phi}_\theta\gmat{\Phi}_\theta^\top + \sigma_n^2\mat{I} \right)
$$

:::{dropdown} Code: ML-II on the Woodbury evidence

```python
# Shapes: N = 3,265 readings; M = 243; J = 5 (the window)


def model_ml2() -> None:
    # θ as positive param sites
    hypers = {
        name: numpyro.param(
            name, jnp.asarray(value), constraint=dist.constraints.positive
        )
        for name, value in INIT.items()
    }
    # user
    # log p(y ∣ θ) by Woodbury on B = I + σ⁻² Φ_θᵀ Φ_θ (Step 5)
    log_evidence = woodbury_log_evidence(
        sea_features(hypers, sea_xy), sea_level, hypers["noise_var"]
    )
    numpyro.factor("y", log_evidence)


def empty_guide() -> None:
    return None


# θ̂_ML = argmax_θ log 𝒩(y ∣ 0, Φ_θ Φ_θᵀ + σ²_n I)
ml2_fit = SVI(model_ml2, empty_guide, optax.adam(0.02), Trace_ELBO()).run(
    jr.key(0), 1000
)
```
:::

On the window, 1000 steps take 8 seconds and reach $\log p(\vect{y} \mid \hat{\gvect{\theta}}) = -1202.7$, with lengthscales of 1,168 km to the east and 475 km to the north. The exact kernel gives −1200.5 at the same settings, so the missing short waves cost about 2 nats out of 1,200.

(gp-spectral-step-7)=
### Step 7: An ensemble of MAPs

As in the moment form, several MAP fits from different starts give a set of points whose spread stands in for the posterior's, so we will have:

$$
\{\hat{\gvect{\theta}}^{(r)}\}_{r=1}^{R}
$$

$$
\hat{\gvect{\theta}}^{(r)} = \arg\max_{\gvect{\theta}} \log p(\vect{y} \mid \gvect{\theta}) + \log p(\gvect{\theta}) \quad \text{from start } r
$$

At 8 seconds a fit on the window (72 on CO₂), this is cheap to ensemble, and `pyrox.inference.ensemble_map` vmaps the fits. On CO₂ it would show whether the small-$\alpha$ solution of the medium term is one of several modes.

::::{dropdown} The algorithm, from the moment form
:::{embed} #gp-moment-alg-ensemble
:::
::::

:::{prf:assumption} Gaussian family in log space
:label: gp-spectral-a4
:enumerator: A4
Let's also assume the posterior over $\gvect{\psi}$ is close to a Gaussian, diagonal ({term}`mean-field <Mean-field>`) or full ({term}`full-rank <Full-rank>`).

$$
q(\gvect{\psi}) = \mathcal{N}(\vect{m}, \mat{L}\mat{L}^\top)
$$
:::

:::{aside}
**A4 breaks** for multimodal periods and for ridges between $\alpha$ and the medium lengthscale; then use NUTS or an ensemble.
:::

(gp-spectral-step-8)=
### Step 8: VI and NUTS on the Woodbury evidence

Uses [A4](#gp-spectral-a4).

The ELBO needs the log joint at sampled $\gvect{\psi}$, which the Woodbury evidence gives, so we will have:

$$
\mathcal{L}(q) = \mathbb{E}_{q(\gvect{\psi})}\left[ \log p(\vect{y} \mid \exp(\gvect{\psi})) + \log p(\gvect{\psi}) \right] + \mathbb{H}[q]
$$ (gp-spectral-eq-elbo)

:::{dropdown} Code: VI on the Woodbury evidence

```python
# Shapes: N = 3,265 readings; M = 243; J = 5 (the window)


def model_bayes() -> None:
    # θ_j ~ LogNormal(m_j, 1), with m_j = -2 for the noise and 0 for the rest
    hypers = {
        name: numpyro.sample(name, dist.LogNormal(PRIOR_LOC[name], 1.0))
        for name in INIT
    }
    # user
    # log p(y ∣ θ) by Woodbury
    log_evidence = woodbury_log_evidence(
        sea_features(hypers, sea_xy), sea_level, hypers["noise_var"]
    )
    numpyro.factor("y", log_evidence)


# q(ψ) = 𝒩(m, L Lᵀ), started at θ̂_ML with a small scale
guide = AutoMultivariateNormal(
    model_bayes, init_loc_fn=init_to_value(values=ml2_fit.params), init_scale=0.05
)
# max_q 𝔼_q[log p(y, ψ)] + ℍ[q]
vi_fit = SVI(model_bayes, guide, optax.adam(0.01), Trace_ELBO(num_particles=4)).run(
    jr.key(1), 2000
)
# ψ⁽ˢ⁾ ~ p(ψ ∣ y), the same model under NUTS
nuts = MCMC(NUTS(model_bayes), num_warmup=300, num_samples=700)
nuts.run(jr.key(3))
```
:::

On the window the two VI fits take 46 seconds (mean-field) and 43 seconds (full-rank). NUTS on this evidence is the same factor under `NUTS`, and 1,000 steps take 60 seconds with no divergences. Full-rank VI and NUTS agree on both lengthscales, and mean-field VI gives narrower brackets. The figure is at the end of this part.

(gp-spectral-step-9)=
### Step 9: The predictive mixture

Uses [A1](#gp-spectral-a1).

For each draw $\gvect{\theta}_s$, the weight posterior gives a Gaussian predictive at the test inputs, and the mixture averages them, so we will have:

$$
p(f_* \mid \vect{y}) \approx \frac{1}{S}\sum_{s=1}^{S} \mathcal{N}\left( f_* \mid \gvect{\phi}_{\theta_s}(x_*)^\top \bar{\vect{w}}_s, \gvect{\phi}_{\theta_s}(x_*)^\top \mat{B}_s^{-1} \gvect{\phi}_{\theta_s}(x_*) \right)
$$ (gp-spectral-eq-mixture)

with $\bar{\vect{w}}_s = \sigma_n^{-2}\mat{B}_s^{-1}\gmat{\Phi}_{\theta_s}^\top\vect{y}$. On CO₂, a test input past the box would see $\phi_j \to 0$ and revert to zero, which is why $L$ is set from the test span too.

(gp-spectral-solved)=
### Running example: The El Niño map, from 793 weights

We now have everything we need to solve the Gaussian case: the score ([Step 5](#gp-spectral-step-5)), a way of finding or drawing kernels ([Steps 6 to 8](#gp-spectral-step-6)) and the average over them ([Step 9](#gp-spectral-step-9)). Here is the whole map, averaged over 20 draws of the kernel's settings by full-rank VI. The kernel keeps its form, and each draw is one plausible set of its settings (lengthscales, variances, noise). We make one map per draw and average the maps, like the members of an ensemble forecast.

::::{figure}
:label: fig-gp-spectral-pa-sla

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "figure": "pa-sla",
  "alt": "Two maps of the tropical Pacific: the predicted sea level above normal, with a warm tongue along the equator, and its standard deviation"
}
:::

Top: the warm tongue of El Niño along the equator, and the low that it leaves in the west. Bottom: about 0.7 cm wherever the satellite passes, and much more over land, where the map is not meant to be used.
::::

Next, the same model with one posterior of the kernel per method. We do this on the window, so that NUTS has little to do:

::::{figure}
:label: fig-gp-spectral-p-mean

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-mean", "title": "Lengthscales by method: north, then east", "alt": "Posterior densities of the two lengthscales. The northward one peaks near 490 km and the eastward one near 1,200 km. Mean-field VI is narrower than full-rank VI and NUTS, which nearly coincide"
    },
    {
      "name": "p-ex", "title": "What dropping the short waves costs", "alt": "Posterior densities of the two lengthscales from 242 waves and from the exact kernel. They overlap; the exact one is slightly longer to the north and slightly shorter to the east"
    }
  ],
  "legend": [
    ["f4", "mean-field VI"],
    ["f3", "full-rank VI"],
    ["f2", "NUTS"],
    ["f1", "ML-II"],
    ["muted", "every wave (exact kernel)"]
  ]
}
:::

Each panel has two groups of curves: the lengthscale to the north on the left, and to the east on the right. ML-II gives one value, so it is a line and not a curve. The exact kernel comes from reweighting the 700 NUTS draws with the exact score, which leaves an effective 54 draws, so take the shape of its curve loosely.
::::

| Method | East $\ell_e$, km | North $\ell_n$, km | Size $\sigma$, cm | Noise SD, cm | Time |
|:--|--:|--:|--:|--:|--:|
| **The window**, 3,265 readings and 243 weights |  |  |  |  |  |
| ML-II, 1,000 steps | 1,168 | 475 | 9.7 | 4.3 | 8 s |
| Mean-field VI | 1,189 \[1,056, 1,334\] | 487 \[435, 544\] | 10.2 \[9.1, 11.5\] | 4.3 \[4.2, 4.4\] | 46 s |
| Full-rank VI | 1,227 \[1,046, 1,442\] | 497 \[423, 585\] | 10.4 \[8.3, 13.2\] | 4.3 \[4.3, 4.4\] | 43 s |
| NUTS | 1,208 \[1,016, 1,446\] | 493 \[420, 597\] | 10.3 \[8.4, 13.9\] | 4.3 \[4.2, 4.4\] | 60 s |
| The NUTS draws, reweighted to the exact kernel | 1,076 \[952, 1,313\] | 516 \[465, 601\] | 9.6 \[7.7, 12.2\] | 4.3 \[4.2, 4.4\] | 8 min |
| **The whole map**, 12,345 readings and 793 weights |  |  |  |  |  |
| Best settings, from an earlier fit | 1,166 | 494 | 10.0 | 4.3 | 8 s on 4 cores |
| Mean-field VI, 1,200 steps | 1,138 \[1,074, 1,204\] | 487 \[457, 520\] | 9.6 \[9.0, 10.3\] | 4.3 \[4.3, 4.3\] | 4.3 min |
| Full-rank VI, 1,200 steps | 1,136 \[1,051, 1,228\] | 483 \[440, 529\] | 9.6 \[8.5, 10.8\] | 4.3 \[4.2, 4.3\] | 4.9 min |

Brackets hold 90 % of the posterior. Full-rank VI is very close to NUTS, and mean-field VI is a bit too sure of itself, as in the [moment form](#gp-moment). The exact kernel moves the lengthscales by 5 to 11 %, well inside the brackets, so 242 waves are enough here. The whole map has four times the readings, so its brackets are about half as wide.

### What these numbers say about the Pacific

::::{figure}
:label: fig-gp-spectral-p-spec

:::{anywidget} figures/spectral.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-spec", "alt": "Share of the variance held by waves longer than a given wavelength, to the north. For sea level under one percent sits in waves shorter than 582 km, the shortest one kept. For the rain it is even less at the median, but for a few draws it is several percent"
    }
  ],
  "legend": [
    ["f1", "sea level"],
    ["f4", "rain (from Part 3)"]
  ]
}
:::

How much of the field's variance sits in waves longer than a given wavelength, from south to north. The thick lines are the median lengthscales and each thin line is one posterior draw. The shaded side is what our 22 waves cannot represent.
::::

Here are the NUTS medians from the window, with the 90 % range in brackets:

- **Lengthscale along the equator $\ell_e$: 1,210 km \[1,020, 1,450\].** Two places 1,260 km apart from west to east still have a correlation of one half. That is about 11 degrees of longitude.
- **Lengthscale across the equator $\ell_n$: 490 km \[420, 600\].** To the north, the same correlation is reached after 510 km, or between 4 and 5 degrees of latitude. So a typical patch is 2.4 times \[2.1, 2.9\] longer than it is tall, which is the shape we expect from the equatorial waves and the currents that carry El Niño to the east.
- **Size $\sigma$: 10 cm \[8, 14\].** How far a patch sits above or below normal. El Niño itself is a 30 cm bump, so it is a three-sigma event under this kernel.
- **Noise $\sigma_n$: 4.3 cm.** Everything that the smooth map leaves out: the error of the altimeter, eddies narrower than a crest, and the changes over the two months, since we treat them as one moment.

In terms of waves, this kernel puts 99.7 % of its variance to the north in wavelengths longer than 582 km, so the 22 waves are enough. Do the different posteriors change the map? Barely: the averaged map never differs from the one with the best settings by more than 0.9 cm. With 12,345 readings of a smooth field, the readings decide.

### Second example: The CO₂ record, where the average beats the best fit

On CO₂ the 2000 ML-II steps take 72 seconds and reach $\log p(\vect{y} \mid \hat{\gvect{\theta}}) = 1414.5$. However, the extrapolation is poor: an RMSE of 5.37 ppm and an NLPD of 2.50. The fit explains why. It shortens the trend lengthscale to 15 years and drives the RQ's $\alpha$ to 0.04, which makes the medium term a very heavy-tailed mixture of lengthscales; that fits the training years well, but once extrapolated the long-range part of the RQ wanders away from the trend. This is the failure mode the fully Bayesian treatment is supposed to guard against.

Each VI fit takes about a minute and a half. The mean-field fit moves $\alpha$ to a median of 0.43 (a log-scale spread of 0.46), and the full-rank one to 0.35 (spread 0.80), both an order of magnitude above the ML-II value, with the trend lengthscale staying near 16 years. Mixing 50 draws, the extrapolation RMSE falls to 2.49 ppm (mean-field) and 2.17 ppm (full-rank), with NLPDs of 2.69 and 2.67. So here the Bayesian average fixes a bad point estimate by averaging over the RQ's $\alpha$, which is the argument of @lalchand2019 at its clearest across the four forms. The NLPD is a little worse than ML-II's, since the mixture is wider. NUTS on this evidence would be cheap enough at 30 ms a gradient, but we keep NUTS to the window.

| Method | Trend lengthscale, yr | $\alpha$ of the medium term | RMSE, ppm | NLPD | Time |
|:--|--:|--:|--:|--:|--:|
| ML-II, the best settings only | 15.5 | 0.04 | 5.37 | 2.50 | 72 s |
| Mean-field VI, 50 draws of the settings | 16.5 | 0.43 | 2.49 | 2.69 | 91 s |
| Full-rank VI, 50 draws of the settings | 16.7 | 0.35 | 2.17 | 2.67 | 83 s |

In physical terms, $\alpha$ says how many time scales the medium-term swings mix. A value of 0.04 mixes everything from months to far beyond the length of the record, so the medium term competes with the trend for the long run, and the two pull the forecast apart. The averaged kernels keep the swings to a few years, which is what we expect from El Niño and from the land taking up more or less carbon.
