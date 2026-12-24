---
title: "2 · Gaussian noise: a sparse factor, then the kernel"
subtitle: "Fully Bayesian Gaussian processes · precision form"
short_title: "Gaussian noise"
description: "Fully Bayesian GP regression with Gaussian noise in the precision form: the evidence from one sparse Cholesky factor, empirical Bayes, INLA's design, NUTS and variational inference, and the Gulf Stream without clouds."
label: "gp-precision-gaussian"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "precision form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  VI: Variational inference
  NLPD: Negative log predictive density
  RMSE: Root mean square error
  INLA: Integrated nested Laplace approximation
  CCD: Central composite design
---

+++ {"part": "abstract"}

With Gaussian noise the field integrates out exactly, and one sparse factor gives the score. We derive it, run four schemes on it, and fill in the sea surface temperature under the clouds.

+++

This is the setting of @lalchand2019 in the {term}`precision <Precision matrix>` form. The plan is to derive the posterior precision and the {term}`evidence <Marginal likelihood>`, both from sparse factorisations, then go through the outer schemes: {term}`empirical Bayes <ML-II>`, INLA's integration over $\gvect{\theta}$, NUTS and VI, and the predictive as a mixture over $\gvect{\theta}$.

:::{prf:assumption} Gaussian likelihood
:label: gp-precision-a1
:enumerator: A1
Let's assume each observation is its linear predictor plus independent Gaussian noise of precision $\tau_n = \sigma_n^{-2}$. For a satellite pixel that passed the quality check, and for a monthly CO₂ mean, this is fair.

$$
y_i = \eta_i + \varepsilon_i
$$

$$
\varepsilon_i \sim \mathcal{N}(0, \tau_n^{-1})
$$
:::

:::{aside}
**A1 breaks** for counts, outliers or labels; then use [Part 3](#gp-precision-other).
:::

(gp-precision-step-4)=
### Step 4: The posterior precision adds a sparse data term

Uses [A1](#gp-precision-a1).

Multiplying the {term}`GMRF <Gaussian Markov random field>` prior by the Gaussian likelihood and completing the square in $\vect{x}$ gives a Gaussian posterior, so we will have:

$$
\mat{Q}_{x \mid y} = \mat{Q}_\theta + \tau_n \mat{A}^\top \mat{A}
$$ (gp-precision-eq-posterior)

$$
\mat{Q}_{x \mid y} \hat{\vect{x}} = \tau_n \mat{A}^\top \vect{y}
$$

Since each observation touches only a handful of nodes, $\mat{A}^\top \mat{A}$ adds a few entries to the prior precision and keeps it sparse. Solving for $\hat{\vect{x}}$ is one sparse Cholesky factorisation, $\mat{Q}_{x \mid y} = \mat{L}\mat{L}^\top$, and two triangular solves; for a banded $\mat{Q}$ of bandwidth $b$ that is $O(n b^2)$. On a map the band is about one side of the lattice, and on the Gulf Stream lattice we measured a cost that grows like $n^{1.6}$. Marginal variances, which a prediction needs, come from the {term}`selected inverse <Selected inverse>` (the Takahashi recursions), which computes only the entries of $\mat{Q}^{-1}_{x \mid y}$ on the sparsity pattern of $\mat{L}$.

(gp-precision-step-5)=
### Step 5: The evidence from the Gaussian identity

Uses [A1](#gp-precision-a1).

Bayes' rule holds at every $\vect{x}$, and choosing $\vect{x} = \hat{\vect{x}}$ makes the posterior term a pure determinant, so we will have:

$$
\log p(\vect{y} \mid \gvect{\theta}) = \log p(\vect{y} \mid \hat{\vect{x}}, \gvect{\theta}) + \log p(\hat{\vect{x}} \mid \gvect{\theta}) - \log p(\hat{\vect{x}} \mid \vect{y}, \gvect{\theta})
$$ (gp-precision-eq-evidence)

$$
\log p(\hat{\vect{x}} \mid \vect{y}, \gvect{\theta}) = \frac{1}{2} \log \det \mat{Q}_{x \mid y} - \frac{n}{2} \log 2\pi = \sum_{j} \log L_{jj} - \frac{n}{2} \log 2\pi
$$

So the evidence needs $\log \det \mat{Q}_\theta$ (known in closed form for each component) and the diagonal of the posterior factor. Practically speaking, this identity is the same whether $\vect{x}$ has a Gaussian or a non-Gaussian likelihood, which is what makes INLA possible: for a non-Gaussian one, $\hat{\vect{x}}$ becomes the mode and the posterior term becomes its Laplace approximation ([Step 9](#gp-precision-step-9)). For the RW2, the prior is improper, so the value compares {term}`hyperparameters <Hyperparameters>` within one model, not models with different trends. In pyrox this is `LGMPrior.log_marginal`, which `lgm_factor` registers as a NumPyro factor.

:::{prf:algorithm} One exact score from a sparse factor
:label: gp-precision-alg-score

**Input:** one $\gvect{\theta}$, the measurements $\vect{y}$, the {term}`projector <Projector>` $\mat{A}$.

1. Build $\mat{Q}_\theta$ and take its $\log \det$.
2. Add the data, $\mat{Q}_{x \mid y} = \mat{Q}_\theta + \tau_n \mat{A}^\top \mat{A}$, and factor it, $\mat{L}\mat{L}^\top = \mat{Q}_{x \mid y}$.
3. Solve $\mat{L}\mat{L}^\top \hat{\vect{x}} = \tau_n \mat{A}^\top \vect{y}$ with two triangular solves.
4. Evaluate [Eq. %s](#gp-precision-eq-evidence) at $\hat{\vect{x}}$.

**Output:** the score, the mean $\hat{\vect{x}}$, and the factor $\mat{L}$ that the variances are read from.
:::

:::{prf:assumption} PC priors in an unconstrained space
:label: gp-precision-a2
:enumerator: A2
Let's assume each hyperparameter has a penalised-complexity prior, which shrinks towards the simpler model (no trend wiggle, no AR memory), and is optimised and sampled in an unconstrained space $\vect{u}$: $\log \tau$ for precisions and a scaled logistic map for $\rho$.

$$
\tau = e^{u_\tau}
$$

$$
\rho = 2 \mathrm{sigmoid}(u_\rho) - 1
$$

$$
p(\tau) \propto \tau^{-3/2} \exp\left( -\lambda \tau^{-1/2} \right)
$$
:::

:::{aside}
**A2 breaks** when the default scale of a {term}`PC prior <Penalised-complexity prior>` is far from the data's (here, units of $s_y$, or km for a {term}`range <Range>`); then set its $(U, \alpha)$ from a physical statement such as "the trend's monthly curvature rarely exceeds 0.1 ppm".
:::

(gp-precision-step-6)=
### Step 6: Empirical Bayes: INLA's mode of θ

Uses [A2](#gp-precision-a2).

Empirical Bayes maximises the evidence plus the log prior in $\vect{u}$, which is INLA's first step, so we will have:

$$
\hat{\vect{u}} = \arg\max_{\vect{u}} \log p(\vect{y} \mid \gvect{\theta}(\vect{u})) + \log p(\gvect{\theta}(\vect{u})) + \log \left\vert \frac{\partial \gvect{\theta}}{\partial \vect{u}} \right\vert
$$

:::{dropdown} Code: empirical Bayes: INLA's mode of θ

```python
# Shapes: N_test = 187 test months

# today (pyrox-lgm)
# û = argmax_u log p(y ∣ θ(u)) + log p(θ(u)) + log |∂θ/∂u|
eb_fit = lgm.inla(co2_lgm, train_data, integration="eb", theta_tol=1e-3)
test_data = {
    "trend": np.arange(545, N_MONTH),
    "ar": np.arange(545, N_MONTH),
    **harmonics(test_t),
}
# today (pyrox-lgm)
# η_* marginals at û
# → (N_test,), (N_test,)
pred_mean, pred_var = eb_fit.predict_moments(test_data)
```
:::

On the Gulf Stream this finds a range of 300 km, a field of 3.2 °C and a noise of 0.15 °C. The results are at the end of this part, next to the other posteriors.

:::{prf:assumption} A near-Gaussian posterior over θ
:label: gp-precision-a4
:enumerator: A4
Let's also assume the posterior over $\vect{u}$ is close to a Gaussian at its mode, with covariance from the Hessian. That is what places INLA's design points and what the full-rank VI family assumes.

$$
p(\vect{u} \mid \vect{y}) \approx \mathcal{N}(\hat{\vect{u}}, \mat{H}^{-1})
$$

$$
\mat{H} = -\nabla^2_{\vect{u}} \log p(\vect{u} \mid \vect{y}) \vert_{\hat{\vect{u}}}
$$
:::

:::{aside}
**A4 breaks** for a range or a correlation pressed against its boundary, or for very skewed marginals; then use a finer grid (`integration="grid"`) or NUTS.
:::

(gp-precision-step-7)=
### Step 7: INLA: a design over θ, a mixture over x

Uses [A4](#gp-precision-a4).

INLA places a small set of points $\vect{u}_k$ along the eigen-axes of $\mat{H}^{-1}$ (a grid for one or two hyperparameters, a central composite design above), weights each by its posterior density, and mixes the field's Gaussian marginals, so we will have:

$$
p(x_j \mid \vect{y}) \approx \sum_{k} w_k \mathcal{N}\left( x_j \mid \hat{x}_j(\vect{u}_k), [\mat{Q}^{-1}_{x \mid y}(\vect{u}_k)]_{jj} \right)
$$ (gp-precision-eq-mixture)

$$
w_k \propto p(\vect{y} \mid \gvect{\theta}(\vect{u}_k)) p(\vect{u}_k)
$$

:::{dropdown} Code: INLA over a CCD design

```python
# Shapes: n = 16,898 nodes; K = 15 kernels

# today (pyrox-lgm)
# p(xⱼ ∣ y) ≈ ∑ₖ wₖ 𝒩(xⱼ ∣ x̂ⱼ(uₖ), [Q⁻¹_{x|y}(uₖ)]ⱼⱼ), uₖ on a CCD
sea_fit = lgm.inla(
    sea_model,
    sea_data,
    integration="ccd",
    theta_init=np.log([300.0, 3.0, 40.0]),
    theta_tol=1e-2,
)
# today (pyrox-lgm)
# posterior mean, sd and 2.5, 50, 97.5 % points of (r, σ)
sea_fit.hyperpar["field.range_sigma"]
# today (pyrox-lgm)
# the field at every node, averaged over the K kernels
# → (n,), (n,)
node_mean, node_sd = sea_fit.random["field"].mean, sea_fit.random["field"].sd
# today (pyrox-lgm)
# log p(y), corrected by the design
sea_fit.log_marginal_likelihood
```
:::

:::{prf:algorithm} INLA over a small design
:label: gp-precision-alg-inla

**Input:** the score of a kernel, the PC priors, a starting $\vect{u}$.

1. Climb to the mode $\hat{\vect{u}}$ of $\log p(\vect{u} \mid \vect{y})$ ([Step 6](#gp-precision-step-6)).
2. Take the Hessian $\mat{H}$ there. The eigenvectors of $\mat{H}^{-1}$ are the axes of the design.
3. Place $K$ points $\vect{u}_k$ along those axes: a grid, or a central composite design.
4. At each point:
   1. Compute the score, and from it the weight $w_k$.
   2. Compute the mean $\hat{\vect{x}}(\vect{u}_k)$ and the marginal variances of the field.
5. Scale the weights so that they add up to one, and mix the $K$ Gaussians node by node ([Eq. %s](#gp-precision-eq-mixture)).

**Output:** a mean and a variance per node, the posterior of $\gvect{\theta}$, and $\log p(\vect{y})$.
:::

This is the same predictive mixture as NUTS in the [moment form](#gp-moment), with a deterministic design in place of random draws. A CCD needs $1 + 2J + 2^{J-p}$ points (9 for $J = 2$, about 25 for $J = 4$), each one evidence evaluation plus a selected inverse. On the window of the Gulf Stream, a 46-point grid takes 39 seconds and a 15-point CCD takes 31, and most of both is compiling and the search for the mode. On the whole pass, the search and a 15-point CCD take 2.3 minutes on one core. The CCD on CO₂ is in the second example at the end of this part.

(gp-precision-step-8)=
### Step 8: NUTS and VI on the sparse evidence

Since the evidence is differentiable in $\gvect{\theta}$, it plugs into NUTS and the autoguides exactly as the dense one did, so we will have:

$$
\log p(\vect{u} \mid \vect{y}) = \log p(\vect{y} \mid \gvect{\theta}(\vect{u})) + \log p(\gvect{\theta}(\vect{u})) + \log \left\vert \frac{\partial \gvect{\theta}}{\partial \vect{u}} \right\vert + \mathrm{const}
$$ (gp-precision-eq-log-posterior)

:::{dropdown} Code: NUTS on the sparse evidence

```python
import jax.random as jr
import numpyro
from numpyro.infer import MCMC, NUTS, init_to_value

# Shapes: N = 2,562 pixels of the window; n = 31 × 31 = 961 nodes; J = 3

# today (pyrox-lgm)
# prior and bijection of (r, σ) and of τ_n
theta_spec = window_model.theta_spec()
# today (pyrox-lgm)
# A, built once outside the traced loop
# (N, n) sparse operator
projector = window_model.projector(window_data)


def model_exact() -> None:
    # θ ~ PC priors
    hypers = {
        name: numpyro.sample(name, prior) for name, (prior, _) in theta_spec.items()
    }
    # today (pyrox-lgm)
    # log p(y ∣ θ) = log p(y ∣ x̂) + log p(x̂ ∣ θ) - log p(x̂ ∣ y, θ)
    lgm.lgm_factor(
        "y",
        window_model.prior,
        hypers,
        window_data,
        1.0 / hypers["lik.prec"],
        projector=projector,
    )


start = {"field.range_sigma": jnp.array([300.0, 3.2]), "lik.prec": jnp.array(47.0)}
# θ⁽ˢ⁾ ~ p(θ ∣ y)
nuts = MCMC(
    NUTS(model_exact, init_strategy=init_to_value(values=start)),
    num_warmup=300,
    num_samples=700,
)
nuts.run(jr.key(2))
```
:::

On the window this takes 4.3 minutes for 700 draws with no divergences, and gives posterior medians of 134 km for the range, 2.2 °C for the field and 0.19 °C for the noise. Passing the projector in keeps its host-side construction out of the traced loop. VI is the same model with `AutoNormal` or `AutoMultivariateNormal`. On the whole pass one evaluation takes more than a second, so NUTS would need about five hours, which is the practical reason INLA's deterministic design exists.

(gp-precision-solved)=
### Running example: The Gulf Stream without clouds

We now have everything we need for the Gaussian case: the score ([Step 5](#gp-precision-step-5)), a way of finding or drawing kernels ([Steps 6 to 8](#gp-precision-step-6)) and the average over them ([Step 7](#gp-precision-step-7)). Here is the map, averaged over 15 settings of the kernel. The kernel keeps its form, and each setting is one plausible choice of range, size and noise. We make one map per setting and average them by weight, like the members of an ensemble forecast.

::::{figure}
:label: fig-gp-precision-sea-map

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "figure": "sea-map",
  "alt": "Two maps of the Gulf Stream without gaps: the predicted temperature, and its standard deviation, which is large under the clouds"
}
:::

Left: the same colours as the data, with the holes filled. Right: the error is about 0.1 °C where the sky was clear, and it grows with the size of the cloud. In the corners it gets close to the prior, which means that the map knows almost nothing there.
::::

Next, the different posteriors of the kernel. We compare them on the window (2,562 pixels, 961 nodes), where NUTS is affordable:

::::{figure}
:label: fig-gp-precision-p-sea

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-sea", "title": "Posterior of the range, by method", "alt": "Posterior density of the range. Mean-field VI is a narrow peak near 125 km. Full-rank VI, NUTS and INLA are wide, from about 90 to 200 km"
    },
    {
      "name": "p-pair", "title": "Range and size go together", "alt": "Scatter of range against field size. The NUTS and full-rank draws lie along a thin rising line, and the mean-field draws form a small round cloud on it"
    }
  ],
  "legend": [
    ["f4", "mean-field VI"],
    ["f3", "full-rank VI"],
    ["f2", "NUTS"],
    ["f1", "INLA"]
  ]
}
:::

Left: INLA's curve is drawn through its three quantiles. Right: one dot is one draw, and the rings are the 15 settings of INLA's central composite design. Mean-field VI cannot draw a tilted cloud, so it keeps only the part of the ridge that fits in a small round one.
::::

| Method | Range $r$, km | Size $\sigma$, °C | Noise SD, °C | Time |
|:--|--:|--:|--:|--:|
| **The window**, 2,562 pixels and 961 nodes |  |  |  |  |
| INLA, grid of 46 settings | 130 \[91, 195\] | 2.14 \[1.57, 3.05\] | 0.185 \[0.180, 0.191\] | 39 s |
| INLA, CCD of 15 settings | 130 \[91, 195\] | 2.14 \[1.57, 3.05\] | 0.185 \[0.180, 0.191\] | 31 s |
| Mean-field VI | 126 \[114, 138\] | 2.08 \[1.91, 2.26\] | 0.186 \[0.180, 0.191\] | 2.4 min |
| Full-rank VI | 130 \[94, 179\] | 2.16 \[1.64, 2.83\] | 0.185 \[0.180, 0.191\] | 2.2 min |
| NUTS | 134 \[92, 222\] | 2.20 \[1.62, 3.50\] | 0.186 \[0.180, 0.192\] | 4.3 min |
| **The whole pass**, 31,644 pixels and 16,898 nodes |  |  |  |  |
| Empirical Bayes, the best settings only | 300 | 3.21 | 0.146 | 1.8 min on 4 cores |
| INLA, CCD of 15 settings | 302 \[246, 381\] | 3.23 \[2.64, 4.05\] | 0.146 \[0.144, 0.147\] | 2.3 min |
| Mean-field VI, 400 steps | 299 \[289, 309\] | 3.20 \[3.10, 3.31\] | 0.145 \[0.143, 0.147\] | 11.6 min |
| Full-rank VI, 400 steps (stopped early) | 299 \[288, 310\] | 3.21 \[3.07, 3.36\] | 0.146 \[0.144, 0.148\] | 14 min |

Brackets hold 95 % of the posterior, and times are on one core unless the table says otherwise. The two INLA rows of the window share their brackets, because both take them from the same curvature and skewness at the mode, and only the maps are averaged differently. INLA and NUTS agree on the middle, and NUTS has a somewhat longer upper tail. On the whole pass, one score takes more than a second, so we stopped VI after 400 steps. Full-rank VI had not yet found the width of the ridge by then, so I would not trust its brackets. INLA is the one to use at this size.

### What these numbers say about the Gulf Stream

- **Range $r$: 302 km \[246, 381\].** Two places 134 km apart still have a correlation of one half, and at 302 km it has dropped to 0.14. That is the size of the meanders and rings of the Gulf Stream, and it is why a cloud of 50 km is easy to fill and a cloud of 300 km is not.
- **Size $\sigma$: 3.2 °C \[2.6, 4.1\].** How far the water sits from the mean of 22 °C. The spread comes from the cold water in the north against the warm water in the south.
- **Noise $\sigma_n$: 0.146 °C.** How far one pixel sits from the field: the error of the sensor, plus anything narrower than the 10 km between nodes. It is known to within 0.002 °C, because every one of the 31,644 pixels tells us about it.
- **The ratio $\sigma / r$ is what the data really knows.** In the window, NUTS pins the ratio down to 6 %, but the range itself only to 24 % (one standard deviation). A tall wide hill and a small narrow one have the same slope, and the pixels mostly see slopes. This is the ridge in the figure.

The window sits on the front and prefers a shorter range (134 km) than the whole pass (302 km), although its brackets are wide. This makes sense, since the front is sharp, while the water south of it is smooth for hundreds of kilometres. One kernel for the whole map has to compromise between the two. In the averaged map the temperature changes by up to 3.9 °C from one node to the next along the front, which is 10 km.

Does the average over settings change the map? Barely. Between the best settings and the average, no place in the box moves by more than 0.1 °C, and the error bars grow by at most 13 %, where there is no data. With this many pixels the map is decided by the data. The average matters more when the data is short, as with the CO₂ record.

### Second example: The CO₂ record, and why five fixed effects were so slow

On CO₂ the mode search is an L-BFGS run over four hyperparameters, and each evidence evaluation (a sparse factorisation of the 1469-node posterior) takes about 21 seconds on one core in pyrox-lgm as the model is written above, so a search of 38 evaluations takes about 13 minutes. The mode is $\tau_{\text{trend}} = 43.7$, an AR(1) standard deviation of $1/\sqrt{1320} = 0.0275 s_y = 0.50$ ppm with $\rho = 0.89$ per month (a correlation time of about 8.6 months), and a noise standard deviation of 0.17 ppm. At that mode, the 15-year extrapolation has an RMSE of 1.69 ppm and an NLPD of 1.87, better than the moment form's ML-II (4.21 ppm) and the state-space form's (2.37 ppm). The reason is the RW2: its forecast is the straight line through the last few years' slope, which suits CO₂ better than a stationary trend that decays back to the mean.

So why does one score take 21 seconds for a model with only 1,469 nodes, when the Gulf Stream has 16,898 nodes and takes 1.3? The five fixed effects are the reason. Every month touches the intercept and the harmonics, so they add five full rows to $\mat{Q}_{x \mid y}$, and in the ordering that pyrox-lgm uses today those rows fill the whole Cholesky factor. Without them the same score takes 0.016 seconds. That is why the maps above use a known mean and not a fixed effect.

We can keep the fixed effects and still avoid the cost, by integrating them out separately. At fixed $\gvect{\theta}$, the evidence given the coefficients $\gvect{\beta}$ is a quadratic function $\ell(\gvect{\beta})$, so its slope and curvature at zero are all we need:

$$
\vect{b} = \nabla \ell(\vect{0})
$$

$$
\mat{C} = \lambda \mat{I} - \nabla^2 \ell
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) = \ell(\vect{0}) + \frac{1}{2} \vect{b}^\top \mat{C}^{-1} \vect{b} - \frac{1}{2} \log \det \mat{C} + \frac{P}{2} \log \lambda
$$

:::{dropdown} Code: CO₂, with the fixed effects integrated out separately

```python
import jax
import jax.numpy as jnp
import lineax as lx

# Shapes: N = 545 months; P = 5 fixed effects

# today (pyrox-lgm)
# x = (x_trend, x_ar): the same model without its fixed effects
walk_prior = lgm.LGMPrior((lgm.RW2(732, name="trend"), lgm.AR1(732, name="ar")))
# today (pyrox-lgm)
walk_projector = walk_prior.projector(walk_data)


def co2_evidence(hypers: dict, noise_var: Float[Array, ""]) -> Float[Array, ""]:
    """log p(y ∣ θ), with the P fixed effects integrated out by hand."""

    def given_beta(beta):
        # today (pyrox-lgm)
        # ℓ(β) = log p(y ∣ β, θ), quadratic in β
        return walk_prior.log_marginal(
            hypers,
            walk_data | {"offset": harmonic_design @ beta},
            noise_var,
            projector=walk_projector,
        )

    # ℓ(0) and b = ∇ℓ(0)
    # → (), (P,)
    at_zero, slope = jax.value_and_grad(given_beta)(jnp.zeros(5))
    # -∇²ℓ, one column per unit vector, since ∇ℓ is linear in β
    # → (P, P)
    curvature = -jax.vmap(lambda unit: jax.grad(given_beta)(unit) - slope)(jnp.eye(5))
    # C = λI - ∇²ℓ, with λ = 10⁻³ the prior precision of β
    # (P, P) PSD operator
    beta_precision = lx.MatrixLinearOperator(
        0.5 * (curvature + curvature.T) + 1e-3 * jnp.eye(5),
        lx.positive_semidefinite_tag,
    )
    # today (gaussx)
    # β̂ = C⁻¹ b
    # (P,) → (P,)
    beta_mean = gaussx_linalg.solve(beta_precision, slope)
    # today (gaussx)
    # log p(y ∣ θ) = ℓ(0) + ½ bᵀβ̂ - ½ log det C + ½ P log λ
    # → ()
    return (
        at_zero
        + 0.5 * jnp.vdot(slope, beta_mean)
        - 0.5 * gaussx_linalg.logdet(beta_precision)
        + 2.5 * jnp.log(1e-3)
    )
```
:::

where $P = 5$ and $\lambda = 10^{-3}$ is the prior precision of the coefficients. This is not an approximation. It gives the same score as the slow way to seven digits, in 0.03 seconds with its gradient, and the search for the best settings takes 0.4 seconds from a cold start, to the same mode. So we can also afford the average:

::::{figure}
:label: fig-gp-precision-p-co2

:::{anywidget} figures/precision.mjs
:css: figures/gp-figures.css

{
  "plots": [
    {
      "name": "p-co2", "alt": "Forecast error of CO2 over 15 years. Both forecasts fall slowly below the record, by about 4 ppm at the end, and their 90 percent bands widen to more than 10 ppm"
    }
  ],
  "legend": [
    ["ink", "observed"],
    ["f1", "best settings only"],
    ["f2", "averaged over 25 settings"]
  ]
}
:::

Forecast minus observed CO₂, with the 90 % bands. We draw the difference, because on the scale of the record itself the two forecasts cannot be told apart.
::::

| Method | RMSE, ppm | NLPD | Time |
|:--|--:|--:|--:|
| Empirical Bayes, the best settings only | 1.69 | 1.87 | 0.4 s |
| INLA's CCD, 25 settings | 1.65 | 1.97 | 20 s |
| Mean-field VI, 50 draws of the settings | 1.65 | 1.90 | 2.8 min |
| Full-rank VI, 50 draws of the settings | 1.70 | 1.93 | 1.4 min |

All four are within 0.05 ppm of each other, so on this form the average does not improve the forecast, and its wider bands even cost a little in NLPD. In the [spectral form](#gp-spectral) the average cut the error by more than half. The difference is the trend. Here every setting continues the last years as a straight line, and the settings only disagree on how many years to use: the 25 forecasts have RMSEs between 0.9 and 3.4 ppm, and their average ends up close to the best settings.
