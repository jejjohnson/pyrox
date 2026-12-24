---
title: "3 · Other likelihoods: sites for the filter"
subtitle: "Fully Bayesian Gaussian processes · state-space form"
short_title: "Gaussian sites"
description: "Rain or no rain and readings with a wrong date in a state-space GP: Laplace, Gauss-Newton, posterior linearisation and expectation propagation as iterated Kalman smoothers."
label: "gp-state-space-sites"
date: "2026-12-24"
keywords: ["Gaussian processes", "Bayesian inference", "state-space form", "pyrox"]
abbreviations:
  NUTS: No-U-Turn Sampler
  EP: Expectation propagation
  RTS: Rauch-Tung-Striebel
---

+++ {"part": "abstract"}

Rain or no rain, or a reading filed under the wrong date, does not have Gaussian noise. We replace each reading with a pretend Gaussian measurement that the filter can take in, and compare four ways of choosing it.

+++

Now the likelihood is not Gaussian, so the filter is not exact. The plan is the same as in the [moment form](#gp-moment): replace each likelihood factor by a Gaussian site, which turns the problem back into Kalman smoothing on {term}`pseudo-observations <Pseudo-observation>`, and choose the sites by Laplace, Gauss–Newton, posterior linearisation or EP. The new part is that every site update is a pass of the {term}`smoother <Smoother>`, so each strategy is linear in $N$.

:::{prf:assumption} The likelihood factorises over time
:label: gp-state-space-a5
:enumerator: A5
Let's assume each observation depends only on its own latent value. That is what lets a site be a scalar pseudo-measurement of $f(t_k)$ that the filter can absorb.

$$
p(\vect{y} \mid \vect{f}) = \prod_{k} p(y_k \mid f_k) \approx \prod_{k} \mathcal{N}(\tilde{y}_k \mid f_k, \lambda_k^{-1})
$$
:::

:::{aside}
**A5 breaks** for likelihoods that couple times (a cumulative count, a censored integral); then use a {term}`state <State>` augmented with the coupled quantity, or joint NUTS ([Part 4](#gp-state-space-joint)).
:::

(gp-state-space-step-12)=
### Step 12: The site posterior is a Kalman smoother

Uses [A5](#gp-state-space-a5).

With every factor replaced by its site, the model is a linear-Gaussian state-space model with observation $\tilde{y}_k$ and noise variance $\lambda_k^{-1}$ at each time, so we will have:

$$
q(\vect{z}_{1:N}) \propto p(\vect{z}_{1:N}) \prod_{k} \mathcal{N}(\tilde{y}_k \mid \mat{H} \vect{z}_k, \lambda_k^{-1})
$$ (gp-state-space-eq-sites)

and its marginals $q(f_k) = \mathcal{N}(\mu_k, \sigma_k^2)$ come from one filter and one RTS smoother pass in $O(N d^3)$. Every strategy below is a rule for updating $(\lambda_k, \tilde{y}_k)$ from these marginals; once they settle, the smoother's {term}`evidence <Marginal likelihood>` on the pseudo-data, corrected by the data fit at the mean, is the approximate $\log p(\vect{y} \mid \gvect{\theta})$ (`log_marginal_approx`).

(gp-state-space-step-13)=
### Steps 13 and 14: Choosing the sites

Uses [A5](#gp-state-space-a5).

A site can be read off at one point, the mode, or averaged over the {term}`cavity <Cavity>`. Both loops alternate between new sites and a pass of the smoother, and only the rule for a new site differs.

:::::{tab-set}
::::{tab-item} Step 13 · From the mode: Laplace and Gauss–Newton
At the current mean $\hat{f}_k$, a second-order expansion of $\log p(y_k \mid f_k)$ gives the Newton site, and smoothing on it is one Newton step on the log posterior, so we will have:

$$
\lambda_k = -\partial_f^2 \log p(y_k \mid \hat{f}_k)
$$

$$
\tilde{y}_k = \hat{f}_k + \lambda_k^{-1} \partial_f \log p(y_k \mid \hat{f}_k)
$$

Iterating site update and smoother pass to convergence finds the posterior mode, and the smoother's covariance at the mode is the Laplace approximation. Gauss–Newton uses the same loop with the expected (Fisher) curvature, which is always positive, so it never needs the floor that Laplace needs for a Student-t point sitting in the tail. In pyrox-ssm these are `LaplaceMarkovInference` and `GaussNewtonMarkovInference`; on the station with the wrong dates, both reach the same curve, although Gauss–Newton stops at its cap of 20 iterations just before its tolerance.

:::{prf:algorithm} Laplace sites with an iterated smoother
:label: gp-state-space-alg-laplace

**Input:** the transitions of one kernel, the likelihood, $\vect{y}$, a starting curve $\hat{\vect{f}}$.

1. Repeat until $\hat{\vect{f}}$ stops changing:
   1. Take the slope and the curvature of $\log p(y_k \mid f_k)$ at each $\hat{f}_k$.
   2. Set the site precision $\lambda_k$ and the pseudo-observation $\tilde{y}_k$ from them. Gauss–Newton takes the expected curvature here.
   3. Run the filter and the smoother on the pseudo-observations, with noise $\lambda_k^{-1}$. The smoothed mean is the next $\hat{\vect{f}}$.

**Output:** the sites, the smoothed curve with its variance, and the Laplace evidence.
:::
::::

::::{tab-item} Step 14 · From the cavity: posterior linearisation and EP
Removing site $k$ from the smoothed marginal gives the cavity $\mathcal{N}(m^c_k, v^c_k)$. Posterior linearisation fits the site by statistical linear regression of the likelihood under the cavity; EP matches the mean and variance of the tilted distribution and divides the cavity out, so we will have:

$$
v^c_k = (\sigma_k^{-2} - \lambda_k)^{-1}
$$ (gp-state-space-eq-cavity)

$$
m^c_k = v^c_k (\sigma_k^{-2} \mu_k - \lambda_k \tilde{y}_k)
$$

$$
\hat{p}_k(f) \propto \mathcal{N}(f \mid m^c_k, v^c_k) p(y_k \mid f)
$$

$$
\lambda_k^{\text{new}} = \mathrm{Var}_{\hat{p}_k}[f]^{-1} - (v^c_k)^{-1}
$$

$$
\lambda_k^{\text{new}} \tilde{y}_k^{\text{new}} = \frac{\mathbb{E}_{\hat{p}_k}[f]}{\mathrm{Var}_{\hat{p}_k}[f]} - \frac{m^c_k}{v^c_k}
$$

:::{prf:algorithm} Sites from cavities, with a smoother
:label: gp-state-space-alg-cavity

**Input:** the transitions of one kernel, the likelihood, $\vect{y}$, first sites, a damping $\rho$.

1. Repeat until the sites stop changing:
   1. Run the filter and the smoother on the sites, which gives $\mu_k$ and $\sigma_k^2$ at every time.
   2. Divide out each site to get its cavity $m^c_k$, $v^c_k$.
   3. Choose each new site from its cavity: by linear regression (posterior linearisation) or by matching moments (EP).
   4. Move each site a fraction $\rho$ of the way. All $N$ sites move at once.

**Output:** the sites, the approximate evidence, and `converged`, which says whether they settled.
:::
::::
:::::

Here is the code for all four strategies:

:::{dropdown} Code: four site strategies

```python
from pyrox_ssm import (
    ExpectationPropagationMarkov,
    GaussNewtonMarkovInference,
    LaplaceMarkovInference,
    PosteriorLinearizationMarkov,
)

# Shapes: N_obs = 3,287 days, 3,129 of them measured; d = 3

# today (pyrox-ssm)
# slow piece: 0.33 °C over 54 days;  quick piece: 0.85 °C over 1.1 days
gap_sde = SumSDE((MaternSDE(0.106, 54.5, order=1), MaternSDE(0.717, 1.10, order=0)))
# today (pyrox-ssm)
gap_prior = MarkovGPPrior(gap_sde, gap_day)
# today (pyrox-ssm)
strategies = (
    LaplaceMarkovInference(),
    GaussNewtonMarkovInference(),
    PosteriorLinearizationMarkov(),
    ExpectationPropagationMarkov(),
)
for strategy in strategies:
    # today (pyrox-ssm)
    # q(z_{1:N}) ∝ p(z_{1:N}) ∏_k 𝒩(ỹ_k ∣ H z_k, λ_k⁻¹), by iterated smoothing
    site_post = gap_prior.condition_nongauss(
        student_lik, station_gap, strategy=strategy, mask=gap_measured
    )
    # μ_k, σ²_k, log q(y ∣ θ), convergence flag
    # → (N_obs,), (N_obs,), (), ()
    (
        site_post.q_mean,
        site_post.q_var,
        site_post.log_marginal_approx,
        site_post.converged,
    )
```
:::

The tilted moments are one-dimensional Gauss–Hermite integrals, and all $N$ sites update in parallel between smoother passes (with damping 0.5). Averaging over the cavity instead of evaluating at one point is what makes EP robust to a reading in the tail. Here are the four strategies on both weather records, each at the kernel of an earlier fit (the rain with all 30 years):

| Strategy | Station, Student-t: $\log \tilde{Z}$ | Converged (iterations) | Farthest from the clean fit | Rain, Bernoulli: $\log \tilde{Z}$ | Converged (iterations) |
|:--|--:|:--|--:|--:|:--|
| Laplace | −5249.7 | yes (22) | 2.8 °C | −4312.3 | yes (8) |
| Gauss–Newton | −5249.7 | **no** (20, the cap) | 2.8 °C | −4312.3 | yes (8) |
| Posterior linearisation | −4368.4 | **no** (30, the cap) | 2.1 °C | −4316.4 | **no** (30, the cap) |
| EP | −4893.6 | yes (27) | 2.2 °C | −4286.5 | yes (24) |

The four curves are nearly the same on both records. The evidences are not: on the station they differ by almost 900 nats. The wrong dates are the reason, because each strategy gives a reading far out in the tail a different share of the evidence. So the curve can be trusted before the evidence can, and with outliers in the data we should not compare kernels across two strategies. Practically speaking, the `converged` flag is worth checking too: posterior linearisation hits its cap of 30 iterations on both records, and with a higher cap it settles at the same station curve after 52.

### Third example: The Pyrenees station, with the wrong dates left in

Here is what the likelihood changes for the station minus its neighbours. Both curves have the same kernel and the same noise variance. The only difference is the shape of the noise: Gaussian (the exact filter of [Part 2](#gp-state-space-gaussian)), or Student-t through the EP sites of [Step 14](#gp-state-space-step-13).

::::{figure}
:label: fig-gp-state-space-gap-fit

:::{anywidget} figures/state-space.mjs
:css: figures/gp-figures.css

{
  "figure": "gap-fit",
  "alt": "The Pyrenees station minus its neighbours in 2016: the Gaussian curve chases the readings with wrong dates and the Student-t curve stays near zero"
}
:::

From January to June 2016 every reading we can test has a wrong date. The Gaussian curve chases them. The Student-t curve stays near zero, and its band widens a little.
::::

We can say how far each curve strays, because we know the wrong dates and can fit without them. In those six months the Gaussian curve is up to 21 °C away from that clean fit, and the Student-t curve 2.2 °C at most. A Gaussian has to explain a 20 °C surprise with the signal, since its own tails make such an error impossible. A Student-t can say "bad reading" and move on. The model never sees which dates are wrong.

The kernel tells us what a normal difference looks like. A slow piece of 0.33 °C over 54 days follows the season and small changes at the station, and a quick piece of 0.85 °C over 1.1 days is weather that hits one side of a mountain and not the other. The Student-t scale is 0.53 °C. So after two days the smoother has forgotten a warm afternoon, and it needs several bad days in a row to be fooled, which is what happens here: the wrong dates come in runs of up to six days, so the curve still bends a little.

We keep the kernel fixed at the clean fit here. If we learn it with the wrong dates in, the Gaussian does even worse (up to 26 °C), because the kernel grows until it can explain them.
