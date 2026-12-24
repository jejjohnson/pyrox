---
title: "2 · Gaussian noise: collapse the signal, then the kernel"
subtitle: "Fully Bayesian Gaussian processes · moment form"
short_title: "Gaussian noise"
description: "Fully Bayesian GP regression with Gaussian noise: the exact marginal likelihood, ML-II, MAP-II, ensembles, NUTS and variational inference over the kernel's settings, and the averaged map of daytime highs in Spain."
label: "gp-moment-gaussian"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "moment form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  HMC: Hamiltonian Monte Carlo
  VI: Variational inference
  ELBO: Evidence lower bound
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  RQ: Rational quadratic
---

+++ {"part": "abstract"}

With Gaussian noise the signal integrates out exactly, so only the kernel's settings are left to infer. We derive the score, run five schemes on it, and average the maps.

+++

This is the setting of @lalchand2019. With a Gaussian likelihood the {term}`latent function <Latent function>` integrates out exactly, which leaves a $J$-dimensional posterior over the {term}`hyperparameters <Hyperparameters>`. The plan for this part is to derive that {term}`marginal likelihood <Marginal likelihood>`, write the posterior in log space, and then go through the five outer schemes pyrox can run on it ({term}`ML-II <ML-II>`, {term}`MAP-II <MAP-II>`, an ensemble of MAPs, NUTS, and Gaussian VI), followed by the mixture predictive that all the Bayesian ones share.

:::{prf:assumption} Gaussian likelihood
:label: gp-moment-a1
:enumerator: A1
Let's assume the observations are the latent function plus independent Gaussian noise. For a ten-year mean of daytime highs, the measurement and averaging error is small and roughly symmetric, so this is a fair model.

$$
p(\vect{y} \mid \vect{f}, \gvect{\theta}) = \mathcal{N}(\vect{y} \mid \vect{f}, \sigma_n^2 \mat{I})
$$
:::

:::{aside}
**A1 breaks** for counts, outliers or labels; then use [Part 3](#gp-moment-sites) or [Part 4](#gp-moment-joint).
:::

(gp-moment-step-3)=
### Step 3: Integrate out the latent function

Uses [A1](#gp-moment-a1).

With [A1](#gp-moment-a1) both factors are Gaussian in $\vect{f}$, and a Gaussian convolved with a Gaussian is a Gaussian whose covariances add, so we will have:

$$
p(\vect{y} \mid \gvect{\theta}) = \int \mathcal{N}(\vect{y} \mid \vect{f}, \sigma_n^2 \mat{I}) \mathcal{N}(\vect{f} \mid \vect{0}, \mat{K}_\theta) \mathrm{d}\vect{f} = \mathcal{N}(\vect{y} \mid \vect{0}, \mat{C}_\theta)
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \vect{y}^\top \mat{C}_\theta^{-1} \vect{y} - \frac{1}{2} \log \det \mat{C}_\theta - \frac{N}{2} \log 2\pi
$$ (gp-moment-eq-score)

The three terms are the data fit, the complexity penalty and a constant. The problem dropped from $N + J$ dimensions to $J$, which is why fully Bayesian GPR is affordable at all; the price is an $O(N^3)$ Cholesky factor of $\mat{C}_\theta$ per evaluation, with $\gvect{\theta}$ buried inside an inverse and a log-determinant, so no prior is conjugate to it. In pyrox this is `GPPrior.log_marginal`, which `gp_factor` registers as a NumPyro factor.

(gp-moment-step-4)=
### Step 4: The posterior in the unconstrained space

Uses [A2](#gp-moment-a2).

Bayes' rule gives the posterior up to the evidence, and changing variables to $\gvect{\psi}$ adds the log-Jacobian of $\gvect{\theta} = \exp(\gvect{\psi})$:

$$
p(\gvect{\theta} \mid \vect{y}) = \frac{p(\vect{y} \mid \gvect{\theta}) p(\gvect{\theta})}{p(\vect{y})}
$$

$$
\log p(\gvect{\psi} \mid \vect{y}) = \log p(\vect{y} \mid \exp(\gvect{\psi})) + \log p_\theta(\exp(\gvect{\psi})) + \sum_{j=1}^{J} \psi_j + \mathrm{const}
$$ (gp-moment-eq-posterior)

The evidence $p(\vect{y})$ is intractable but no scheme needs it. The Jacobian term $\sum_j \psi_j$ is easy to forget, and forgetting it shifts the posterior towards small values; NumPyro adds it automatically for every site with positive support, since it samples in the unconstrained space through `biject_to`. Here is the one Bayesian model that every outer scheme below runs on, unchanged:

:::{dropdown} Code: the shared model, log p(y | θ) + log p(θ)

```python
from pyrox._core import call_contexts

# Shapes: N_obs = 149; J = 5 hyperparameters


def model() -> None:
    # σ²_n ~ LogNormal(-2, 1)
    noise_var = numpyro.sample("noise_var", dist.LogNormal(-2.0, 1.0))
    # today (pyrox)
    # one draw of θ per model call
    with call_contexts(leaves):
        # today (pyrox-gp)
        # log p(y ∣ θ) = log 𝒩(y ∣ 0, K_θ + σ²_n I)
        px.gp_factor("y", px.GPPrior(station_kernel, train_x), train_y, noise_var)
```
:::

(gp-moment-step-5)=
### Step 5: ML-II and MAP-II: one point

ML-II maximises the marginal likelihood alone; MAP-II adds the log prior, so we will have:

$$
\hat{\gvect{\theta}}_{\text{ML}} = \arg\max_{\gvect{\theta}} \log p(\vect{y} \mid \gvect{\theta})
$$

$$
\hat{\gvect{\theta}}_{\text{MAP}} = \arg\max_{\gvect{\theta}} \log p(\vect{y} \mid \gvect{\theta}) + \log p(\gvect{\theta})
$$

:::{dropdown} Code: ML-II and MAP-II

```python
# Shapes: N_obs = 149


def model_ml2() -> None:
    # today (pyrox-gp)
    # θ = (σ²_p, b, σ², ℓ) as param sites, no priors
    ml2_kernel = px.Linear(
        pyrox_name="plane_ml2", init_bias=0.5
    ) + px.Matern(pyrox_name="map_ml2", nu=2.5)
    noise_var = numpyro.param(
        "noise_var", 0.1, constraint=dist.constraints.positive
    )
    # today (pyrox-gp)
    # log p(y ∣ θ)
    px.gp_factor("y", px.GPPrior(ml2_kernel, train_x), train_y, noise_var)


def empty_guide() -> None:
    return None


# θ̂_ML = argmax_θ log p(y ∣ θ)
ml2_fit = SVI(model_ml2, empty_guide, optax.adam(0.02), Trace_ELBO()).run(
    jr.key(0), 1000
)

# θ̂_MAP = argmax_θ log p(y ∣ θ) + log p(θ)
map_guide = AutoDelta(model)
map_fit = SVI(model, map_guide, optax.adam(0.02), Trace_ELBO()).run(
    jr.key(1), 1000
)
# → {site: ()}
theta_map = map_guide.median(map_fit.params)
```
:::

Both replace the posterior with a delta function, so the second term of the variance decomposition, [Eq. %s](#gp-moment-eq-variance) is zero. Note that `AutoDelta` finds the mode of the density in $\gvect{\theta}$, not in $\gvect{\psi}$ (no Jacobian), and that the mode is not invariant to the parameterisation, whereas the full posterior is. On the mean highs they agree on the noise ($\sigma_n^2 \approx 0.022$, which is 0.6 °C) and roughly on the {term}`lengthscale <Lengthscale>`: 280 km for ML-II and 240 km for MAP-II.

(gp-moment-step-6)=
### Step 6: An ensemble of MAPs: several points

A cheap step towards a distribution is to run $E$ MAP fits from random starts and treat them as an equally weighted set of point masses:

$$
p(\gvect{\psi} \mid \vect{y}) \approx \frac{1}{E} \sum_{e=1}^{E} \delta(\gvect{\psi} - \hat{\gvect{\psi}}_e)
$$

:::{prf:algorithm} An ensemble of MAP fits
:label: gp-moment-alg-ensemble

**Input:** stations $\mat{X}$, readings $\vect{y}$, a kernel with priors, the number of members $E$.

1. Draw $E$ random starts, $\hat{\gvect{\psi}}_e \sim \mathcal{N}(\vect{0}, \mat{I}_J)$.
2. For all members at once (a `vmap`), repeat for a fixed number of epochs:
   1. Score the member, $\log p(\vect{y} \mid \exp(\hat{\gvect{\psi}}_e)) + \log p(\hat{\gvect{\psi}}_e)$.
   2. Move $\hat{\gvect{\psi}}_e$ one gradient step uphill.

**Output:** $E$ settings of the kernel with equal weights, and the loss of each.
:::

:::{dropdown} Code: an ensemble of MAPs

```python
from pyrox.inference import ensemble_map

# Shapes: N_obs = 149; E = 8 members; J = 5 log-hyperparameters
HYPER_NAMES = (
    "plane.variance",
    "plane.bias",
    "map.variance",
    "map.lengthscale",
    "noise_var",
)


def log_joint(log_params, batch_x, batch_y):
    # θ = exp ψ
    hypers = jax.tree.map(jnp.exp, log_params)

    def evidence():
        # today (pyrox-gp)
        # log p(y ∣ θ)
        ens_prior = px.GPPrior(station_kernel, batch_x)
        return ens_prior.log_marginal(batch_y, hypers["noise_var"])

    # → ()
    log_lik = handlers.substitute(handlers.seed(evidence, 0), data=hypers)()
    # log p(ψ) = Σⱼ log 𝒩(ψⱼ ∣ mⱼ, 1), m = -2 for the noise, else 0
    # → ()
    log_prior = sum(
        dist.Normal(-2.0 if name == "noise_var" else 0.0, 1.0).log_prob(value)
        for name, value in log_params.items()
    )
    return log_lik, log_prior


def init_member(key):
    # ψ⁽ᵉ⁾ ~ 𝒩(0, I)
    return dict(zip(HYPER_NAMES, jr.normal(key, (5,))))


# today (pyrox)
# {θ̂⁽ᵉ⁾}, e = 1, …, E: one MAP fit per member, vmapped
# → (E,) per leaf
ensemble_params, ensemble_losses = ensemble_map(
    log_joint,
    init_member,
    ensemble_size=8,
    num_epochs=500,
    data=(train_x, train_y),
    seed=jr.key(5),
    learning_rate=0.05,
)
```
:::

On a unimodal posterior every member lands on the same MAP (all eight do on the mean highs, at $\ell$ = 296 km), so an ensemble adds nothing over a single MAP fit there. It is not the 240 km of [Step 5](#gp-moment-step-5), because the members maximise the density in $\gvect{\psi}$ and `AutoDelta` the one in $\gvect{\theta}$. It earns its keep when the marginal likelihood is multimodal, which is exactly what we hit on the Airline series, where a 5-year start and a 20-year start of the seasonal decay find optima 30 nats apart. There, the members are a crude but useful picture of the modes.

(gp-moment-step-7)=
### Step 7: NUTS: samples

Uses [A2](#gp-moment-a2).

HMC treats $U(\gvect{\psi}) = -\log p(\gvect{\psi} \mid \vect{y})$ as a potential, adds a momentum $\vect{r}$, and simulates the dynamics with {term}`leapfrog <Leapfrog>` steps:

$$
H(\gvect{\psi}, \vect{r}) = U(\gvect{\psi}) + \frac{1}{2} \vect{r}^\top \mat{M}^{-1} \vect{r}
$$

$$
\vect{r} \leftarrow \vect{r} - \frac{\epsilon}{2} \nabla_{\psi} U
$$

$$
\gvect{\psi} \leftarrow \gvect{\psi} + \epsilon \mat{M}^{-1} \vect{r}
$$

$$
\vect{r} \leftarrow \vect{r} - \frac{\epsilon}{2} \nabla_{\psi} U
$$

$$
\alpha_{\text{acc}} = \min\left(1, \exp\left(H(\gvect{\psi}, \vect{r}) - H(\gvect{\psi}', \vect{r}')\right)\right)
$$

Leapfrog is volume-preserving and reversible, so the only error is energy drift, which the accept step corrects; NUTS doubles the trajectory until it makes a U-turn and adapts $\epsilon$ and a diagonal $\mat{M}$ during warm-up. The expensive part is the gradient of the log marginal likelihood, with $\gvect{\alpha} = \mat{C}_\theta^{-1} \vect{y}$:

$$
\frac{\partial \log p(\vect{y} \mid \gvect{\theta})}{\partial \theta_j} = \frac{1}{2} \op{tr}\left((\gvect{\alpha} \gvect{\alpha}^\top - \mat{C}_\theta^{-1}) \frac{\partial \mat{C}_\theta}{\partial \theta_j}\right)
$$

:::{dropdown} Code: NUTS over θ

```python
# Shapes: S = 1,000 draws per chain, 4 chains

# θ⁽ˢ⁾ ~ p(θ ∣ y)
nuts = MCMC(NUTS(model), num_warmup=500, num_samples=1000, num_chains=4)
nuts.run(jr.key(2))
# → {site: (S,)}
theta_draws = nuts.get_samples()
```
:::

One Cholesky factor ($N^3/3$ flops) is shared by all $J$ derivatives and each trace is $O(N^2)$, so a gradient is $O(N^3 + J N^2)$, and NUTS calls it up to ${2}^{d}$ times per iteration for a tree of depth $d$. Nobody writes the trace formula in pyrox: JAX differentiates through gaussx's Cholesky solve and log-determinant.

:::{prf:assumption} Gaussian family in log space
:label: gp-moment-a4
:enumerator: A4
Let's also assume the posterior over $\gvect{\psi}$ is well approximated by a Gaussian, with a full covariance ({term}`full-rank <Full-rank>`) or a diagonal one ({term}`mean-field <Mean-field>`). Posteriors over log hyperparameters with a few hundred points are often close to Gaussian, the argument behind automatic variational inference [@kucukelbir2017].

$$
q(\gvect{\psi}) = \mathcal{N}(\gvect{\psi} \mid \vect{m}, \mat{L} \mat{L}^\top)
$$
:::

:::{aside}
**A4 breaks** for multimodal posteriors (two periods, two trend regimes) or heavy funnels; then use NUTS, an ensemble, or a mixture or flow {term}`guide <Guide>`.
:::

(gp-moment-step-8)=
### Step 8: Mean-field and full-rank VI: a Gaussian

Uses [A4](#gp-moment-a4).

Jensen's inequality on the log evidence gives the ELBO, and writing $\gvect{\psi} = \vect{m} + \mat{L} \gvect{\epsilon}$ with $\gvect{\epsilon} \sim \mathcal{N}(\vect{0}, \mat{I}_J)$ makes it differentiable in $(\vect{m}, \mat{L})$:

$$
\mathcal{L}(\vect{m}, \mat{L}) = \mathbb{E}_{\gvect{\epsilon}}\left[\log p(\vect{y}, \vect{m} + \mat{L} \gvect{\epsilon})\right] + \mathbb{H}[q]
$$ (gp-moment-eq-elbo)

$$
\log p(\vect{y}) - \mathcal{L}(\vect{m}, \mat{L}) = \mathrm{KL}\left(q(\gvect{\psi}) \Vert p(\gvect{\psi} \mid \vect{y})\right)
$$

$$
\mathbb{H}[q] = \frac{J}{2} \log(2\pi e) + \sum_{j=1}^{J} \log |L_{jj}|
$$

:::{dropdown} Code: mean-field and full-rank VI

```python
# Shapes: S = 300 draws

for guide_class in (AutoNormal, AutoMultivariateNormal):
    # q(ψ) = 𝒩(m, L Lᵀ): L diagonal (mean-field) or lower-triangular (full-rank)
    guide = guide_class(model)
    # max_q 𝔼_q[log p(y, ψ)] + ℍ[q]
    vi_fit = SVI(
        model, guide, optax.adam(0.02), Trace_ELBO(num_particles=4)
    ).run(jr.key(3), 1500)
    # ψ⁽ˢ⁾ ~ q(ψ)
    # → {site: (S,)}
    vi_draws = guide.sample_posterior(
        jr.key(4), vi_fit.params, sample_shape=(300,)
    )
```
:::

Each of the $M$ Monte Carlo samples costs one log-marginal gradient, the same object as one NUTS leapfrog step, so a VI step costs $M$ gradients against NUTS's ${2}^d$. Mean-field has $2J$ parameters, full-rank $J + J(J+1)/2$.

(gp-moment-step-9)=
### Step 9: Why mean-field is overconfident

Uses [A4](#gp-moment-a4).

Take a Gaussian target $\mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$ with precision $\gmat{\Lambda} = \gmat{\Sigma}^{-1}$. The reverse-KL optimum over diagonal Gaussians is $m_j = \mu_j$ and $s_j^2 = 1 / \Lambda_{jj}$, so:

**Result: mean-field variance shrinkage.**

$$
\frac{s_j^2}{\Sigma_{jj}} = \frac{1}{\Sigma_{jj} \Lambda_{jj}} = 1 - \rho_{j \mid -j}^2 \le 1
$$ (gp-moment-eq-shrinkage)

where $\rho_{j \mid -j}^2$ is the squared multiple correlation of $\psi_j$ with the other hyperparameters. Mean-field matches the means but shrinks each marginal by the fraction the others explain; full-rank loses nothing for a Gaussian target.

A signal variance and its lengthscale, or the RQ lengthscale and $\alpha$, are the classic correlated pairs in GP kernels, since the data only constrain a combination of them. At $\rho = 0.9$ the mean-field variance is 19 % of the true one, which is the paper's Figure 2 argument for full-rank VI. We see the same on the stations: $\log \sigma^2$ and $\log \ell$ of the bumps have a correlation of 0.87 under NUTS, and mean-field gives $\log \ell$ a standard deviation of 0.11, against 0.22 for full-rank and 0.26 for NUTS.

:::{prf:assumption} Finite average over the posterior
:label: gp-moment-a3
:enumerator: A3
Let's assume we have $S$ draws $\gvect{\theta}_s$ from NUTS, from a VI guide or from an ensemble, and a Monte Carlo average over them stands in for the integral over $p(\gvect{\theta} \mid \vect{y})$.

$$
\int g(\gvect{\theta}) p(\gvect{\theta} \mid \vect{y}) \mathrm{d}\gvect{\theta} \approx \frac{1}{S} \sum_{s=1}^{S} g(\gvect{\theta}_s)
$$
:::

:::{aside}
**A3 breaks** when the draws are autocorrelated or miss a mode; then check $\hat{R}$ and effective sample size, and run several chains.
:::

(gp-moment-step-10)=
### Step 10: The hierarchical predictive and its variance

Uses [A1](#gp-moment-a1), [A3](#gp-moment-a3).

Each draw gives a standard GP predictive, and the average over draws is a Gaussian mixture whose moments follow from the laws of total expectation and variance:

$$
\mu_s(\vect{x}_*) = \vect{k}_{\theta_s}(\vect{x}_*)^\top \mat{C}_{\theta_s}^{-1} \vect{y}
$$

$$
\sigma_s^2(\vect{x}_*) = k_{\theta_s}(\vect{x}_*, \vect{x}_*) - \vect{k}_{\theta_s}(\vect{x}_*)^\top \mat{C}_{\theta_s}^{-1} \vect{k}_{\theta_s}(\vect{x}_*)
$$

$$
p(f_* \mid \vect{y}) \approx \frac{1}{S} \sum_{s=1}^{S} \mathcal{N}(f_* \mid \mu_s, \sigma_s^2)
$$ (gp-moment-eq-mixture)

:::{prf:algorithm} The averaged prediction
:label: gp-moment-alg-average

**Input:** draws $\gvect{\theta}_1, \dots, \gvect{\theta}_S$, stations $\mat{X}$, readings $\vect{y}$, new places $\mat{X}_*$.

1. For each draw $\gvect{\theta}_s$:
   1. Build $\mat{C}_{\theta_s}$ and factor it once.
   2. Predict $\mu_s$ and $\sigma_s^2$ at every new place.
2. Average the means, $\bar{\mu} = \frac{1}{S} \sum_{s=1}^{S} \mu_s$.
3. Average the variances, and add the spread of the means around $\bar{\mu}$ ([Eq. %s](#gp-moment-eq-variance)).

**Output:** one mean $\bar{\mu}$ and one variance $\bar{\sigma}^2$ per new place.
:::

:::{dropdown} Code: the predictive mixture

```python
# Shapes: S draws; N_obs = 149; N_test = 7,851 map cells


def predict_one(theta_draw):
    def conditioned():
        noise_var = numpyro.sample("noise_var", dist.LogNormal(-2.0, 1.0))
        with call_contexts(leaves):
            # today (pyrox-gp)
            # μ_s = K_*θ (K_θ + σ²_n I)⁻¹ y
            # σ²_s = k_** - K_*θ (K_θ + σ²_n I)⁻¹ K_θ*
            gp_post = px.GPPrior(station_kernel, train_x).condition(train_y, noise_var)
            return gp_post.predict(test_x)

    return handlers.substitute(handlers.seed(conditioned, 0), data=theta_draw)()


def predict_all(draws):
    return jax.lax.map(predict_one, draws)


# p(f_* ∣ y) ≈ (1/S) ∑_s 𝒩(f_* ∣ μ_s, σ²_s)
# → (S, N_test), (S, N_test)
pred_means, pred_vars = jax.jit(predict_all)(theta_draws)
```
:::

**Result: predictive variance decomposition.**

$$
\bar{\sigma}^2(\vect{x}_*) = \underbrace{\frac{1}{S} \sum_{s=1}^{S} \sigma_s^2(\vect{x}_*)}_{\text{average GP variance}} + \underbrace{\frac{1}{S} \sum_{s=1}^{S} \left(\mu_s(\vect{x}_*) - \bar{\mu}(\vect{x}_*)\right)^2}_{\text{hyperparameter uncertainty}}
$$ (gp-moment-eq-variance)

The second term is zero for ML-II and MAP-II. So the fully Bayesian band is the point-estimate band plus the disagreement between plausible kernels, which grows exactly where the data stop constraining the function, in extrapolation.

RMSE uses $\bar{\mu}$, and the NLPD of a test point is $-\log \frac{1}{S} \sum_s \mathcal{N}(y_* \mid \mu_s, \sigma_s^2 + \sigma_{n,s}^2)$, with a log-sum-exp; the mixture is not Gaussian, so the paper's 95 % band (its Algorithm 1) is built by sampling.

:::{aside}
**In practice:** draws from a multi-chain NUTS run sit on several devices. Move them to one array (`np.asarray`) before the jitted predictive, or the map runs replicated and very slowly.
:::

(gp-moment-solved)=
### Running example: The mean daytime high, everywhere in Spain

We now have everything we need to solve the Gaussian case: the score ([Step 3](#gp-moment-step-3)), a way of drawing kernels ([Steps 5 to 8](#gp-moment-step-5)) and the average over them ([Step 10](#gp-moment-step-10)). Here is the map from all 149 stations, averaged over 167 draws of the kernel's settings by NUTS. The kernel keeps its form, and each draw is one plausible set of its settings (lengthscale, variances, noise). We make one map per draw and average the maps, like the members of an ensemble forecast.

::::{figure}
:label: fig-gp-moment-mean

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "figure": "sp-mean",
  "alt": "Three maps of Spain: predicted mean high, its standard deviation, and the share of the variance from the kernels disagreeing"
}
:::

First: the map, with the stations on it. A dot that blends in is a station that the map reproduces. Second: the uncertainty of the underlying signal. Third: the second term of [Eq. %s](#gp-moment-eq-variance) as a share of the total. The mountains show because the model knows the ground height.
::::

Now for the part these pages are about: the same model and the same data, and one posterior of the kernel per method. The lengthscale is the easiest one to picture, since it says how far a station can speak for its surroundings.

::::{figure}
:label: fig-gp-moment-methods

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-mean",
      "title": "Posterior of the lengthscale",
      "alt": "Posterior density of the lengthscale. Mean-field VI is a narrow peak near 290 km. Full-rank VI and NUTS are wide and nearly the same, from about 200 to 450 km. ML-II is a line at 276 km and MAP-II a line at 242 km"
    },
    {
      "name": "p-pair",
      "title": "Lengthscale and signal variance together",
      "alt": "NUTS draws of lengthscale and variance form a long tilted cloud. The full-rank ellipse follows the tilt, and the mean-field ellipse is small and upright inside it"
    }
  ],
  "legend": [
    [
      "f4",
      "mean-field VI"
    ],
    [
      "f3",
      "full-rank VI"
    ],
    [
      "f2",
      "NUTS"
    ],
    [
      "f1",
      "ML-II"
    ],
    [
      "ink",
      "MAP-II, dashed"
    ]
  ]
}
:::

Left: ML-II and MAP-II give one value each, so they are lines and not curves. Right: the dots are NUTS draws and each ellipse holds 95 % of that Gaussian. A long lengthscale with a large variance explains the stations as well as a short one with a small variance. Mean-field VI cannot tilt, so it only covers the middle of the cloud.
::::

| Method | Lengthscale $\ell$, km | Variance $\sigma^2$, $s_y^2$ | Noise SD, °C |
|:--|--:|--:|--:|
| ML-II | 276 | 0.52 | 0.63 |
| MAP-II | 242 | 0.38 | 0.63 |
| Mean-field VI | 290 \[244, 344\] | 0.59 \[0.39, 0.91\] | 0.65 \[0.58, 0.73\] |
| Full-rank VI | 293 \[206, 418\] | 0.72 \[0.28, 1.84\] | 0.65 \[0.57, 0.74\] |
| NUTS | 293 \[189, 443\] | 0.63 \[0.25, 2.08\] | 0.65 \[0.57, 0.74\] |

Brackets hold 90 % of the posterior. The noise is well known and every method agrees on it, but the lengthscale is only known to within a factor of about two. Full-rank VI is very close to NUTS, and mean-field VI is right about the centre and too sure of itself.

### What these numbers say about Spain

Each setting has a plain meaning once we put it back in kilometres and degrees. The plane already takes out the steady change with height, east and north, so the bumps are what is left: how a place differs from what its height and position alone would give.

::::{figure}
:label: fig-gp-moment-correlation

:::{anywidget} figures/moment.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-corr",
      "alt": "Correlation of the bumps between two places against their distance. It is 0.997 at 17 km, about 0.76 at 182 km and falls to one half near 306 km. Thin lines for single NUTS draws spread out beyond 100 km"
    }
  ]
}
:::

How alike two places at the same height are, against the distance between them. The thick line is the median lengthscale and each thin line is one NUTS draw. The marks are the distance from a station to its nearest neighbour: the median, and the most isolated station. At 17 km the draws say nearly the same, and at 182 km they already disagree.
::::

Here are the NUTS medians, with the 90 % range in brackets:

- **Lengthscale $\ell$: 293 km \[189, 443\].** Two places about 300 km apart still have a correlation of one half. That is the size of a region (the Ebro valley, the southern plateau), not of a single town.
- **Bump size $\sigma$: 3.4 °C \[2.2, 6.2\].** How far a region sits above or below what its height and position predict. It is about as large as half a kilometre of climbing (6 °C per km).
- **Noise $\sigma_n$: 0.65 °C \[0.57, 0.74\].** What one station does on its own: a valley floor, a town, a sea breeze, the instrument. It is larger than the 0.26 °C the bumps typically change over the 17 km to the next station.
- **Steepness $\sqrt{5/3} \sigma / \ell$: 1.5 °C per 100 km \[1.2, 2.0\].** How fast the map changes sideways at the same height. This is what the stations really measure.

The steepness also explains the tilt of the cloud. Most stations have a close neighbour, so the data tell us how *steep* the map is, but Spain only has room for a few 300 km regions, so they say much less about how big and how wide the bumps are. If we double the lengthscale, the variance has to grow 4 times to keep the map as steep, and in the NUTS draws it does grow about 4.4 times. An altimeter has the same problem: one pass over a few eddies gives the slope of the sea surface well, and the typical size of an eddy poorly.

Do the different posteriors change the map? Barely, in this case. The NUTS map never differs from the ML-II map by more than 0.11 °C, and in half of the country the disagreement between kernels is under 1.4 % of the variance. It peaks at 26 % between the crowded stations of the north-east, where the map is already sure to 0.2 °C. That is because most gaps between stations are short, and the kernels agree at short distances. The kernels matter more when we forecast beyond the data: at the end of a 15-year forecast of the CO₂ at Mauna Loa with this form, a third of the final variance is disagreement.
