---
title: "4 · Approximate the posterior"
subtitle: "Gaussian processes · when no form is cheap"
short_title: "The posterior"
description: "Inducing points on 3,990 sea level readings: the model stays, the answer is summarised by a few imaginary buoys, and a bound says how good the summary is. Then the three approximations side by side."
label: "gp-approx-posterior"
date: "2026-12-24"
keywords: ["Gaussian processes", "inducing points", "variational inference", "pyrox"]
abbreviations:
  EP: Expectation propagation
  FITC: Fully independent training conditional
  KL: Kullback–Leibler
  VFE: Variational free energy
---

+++ {"part": "abstract"}

We keep the model and use every reading, but we summarise the answer by the height of the sea at a few hundred imaginary buoys. A bound on the exact score says how good the summary is. The same buoys can also be read as a change of the model, and that gives another score and other settings. At the end we put the three approximations next to each other, and time them.

+++

In [Part 2](#gp-approx-solver) we stopped the solver early, and in [Part 3](#gp-approx-simpler) we made the model simpler. The third option leaves both alone. The {term}`posterior <Posterior>` of our model is a Gaussian over 3,990 heights with a full covariance matrix. Do we need all of that to describe a sea with a few dozen eddies in it?

:::{prf:assumption} A few buoys sum it up
:label: gp-approx-a5
:enumerator: A5

Let's assume that the posterior can be described by the heights $\vect{u} = f(\mat{Z})$ at $M \ll N$ places $\mat{Z}$. We believe something about $\vect{u}$, and everything else follows from $\vect{u}$ through the original kernel:

$$
q(f, \vect{u}) = p(f \mid \vect{u}) q(\vect{u})
$$

$$
q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})
$$ (gp-approx-eq-family)
:::

:::{aside}
**A5 breaks** when the sea is rough compared with the distance between the buoys, as it is here. Then the bound stays far below the score, and you need more buoys or [neighbours](#gp-approx-simpler).
:::

(gp-approx-step-10)=
### Step 10: Put out some buoys

Uses [A5](#gp-approx-a5).

The places $\mat{Z}$ are the {term}`inducing points <Inducing points>`. You can think of them as imaginary buoys that report the height of the sea without any error. If we know what the $M$ buoys say, then the kernel fills in the rest, and what is lost in this detour is the part of each height that the buoys cannot see:

$$
\mat{Q} = \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX}
$$

$$
\text{lost}_n = \sigma^2 - Q_{nn}
$$ (gp-approx-eq-nystrom)

where $\mat{K}_{XZ} \in \mathbb{R}^{N \times M}$ is the covariance between the readings and the buoys, and $\mat{K}_{ZZ} \in \mathbb{R}^{M \times M}$ that of the buoys. $\mat{Q}$ is the {term}`Nyström approximation <Nyström approximation>` of $\mat{K}$. It has the same form as the preparation of [Step 5](#gp-approx-step-5), and we also choose the places in the same way: we go through the readings and always take the one that the buoys so far say the least about. Our buoys have a place **and a day**, since the sea changes during the ten days.

With 400 buoys, 19 % of the variance is lost on average, and with 1,600 it is still 3 %. The reason is the size of the eddies. The correlation has dropped to a half 50 km from a buoy, and the box is 1,000 km wide. So this sea needs a lot of buoys, no matter how many readings there are.

(gp-approx-step-11)=
### Step 11: The best summary, and a bound on the score

Uses [A5](#gp-approx-a5).

Now we look for the $\vect{m}$ and $\mat{S}$ that bring $q$ as close as possible to the true posterior. Close means a small {term}`Kullback–Leibler divergence <Kullback–Leibler divergence>`, and there is a useful identity which connects it to the score:

$$
\log p(\vect{y} \mid \gvect{\theta}) = \mathcal{F} + \mathrm{KL}(q \Vert p(\cdot \mid \vect{y}))
$$ (gp-approx-eq-gap)

The left-hand side does not depend on $q$, and a KL divergence is never negative. So $\mathcal{F}$ is always below the exact score, and pushing it up brings $q$ closer to the posterior. This is why it is called an {term}`evidence lower bound <Evidence lower bound>`. For Gaussian noise we do not even have to search, since the best $q$ and its bound have a closed form [@titsias2009]:

$$
\mathcal{F} = \log \mathcal{N}(\vect{y}; \vect{0}, \mat{Q} + \sigma_\varepsilon^2 \mat{I}) - \frac{1}{2 \sigma_\varepsilon^2} \sum_{n=1}^{N} (\sigma^2 - Q_{nn})
$$ (gp-approx-eq-bound)

$$
\vect{m} = \frac{1}{\sigma_\varepsilon^2} \mat{K}_{ZZ} \mat{C}^{-1} \mat{K}_{ZX} \vect{y}
$$

$$
\mat{S} = \mat{K}_{ZZ} \mat{C}^{-1} \mat{K}_{ZZ}
$$

$$
\mat{C} = \mat{K}_{ZZ} + \frac{1}{\sigma_\varepsilon^2} \mat{K}_{ZX} \mat{K}_{XZ}
$$ (gp-approx-eq-best)

The first term of the bound looks like an ordinary score with $\mat{Q}$ instead of $\mat{K}$. The second one is a fine for everything that the buoys cannot see, in units of the noise. This method is known as VFE. The largest matrix that we factor is $M \times M$, and the work grows like $N M^2$.

:::{prf:algorithm} A summary with inducing points
:label: gp-approx-alg-buoys

**Input:** places $\mat{X}$, readings $\vect{y}$, the kernel, the number of buoys $M$.

1. Choose the places $\mat{Z}$: start with any reading, and add the one with the largest lost variance until there are $M$.
2. Collect what the readings say at the buoys: $\mat{K}_{ZX} \mat{K}_{XZ}$ and $\mat{K}_{ZX} \vect{y}$. These are sums over the readings, so they can be done in pieces.
3. Factor $\mat{C}$, and get $\vect{m}$, $\mat{S}$ and the bound $\mathcal{F}$.
4. For every place of the map, predict from the buoys.

**Output:** a map with error bars, and a score that the exact one can only be above.
:::

::::{figure}
:label: fig-gp-approx-posterior

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "ways",
  "way": "posterior",
  "alt": "The map from a chosen number of buoys, the same map minus the exact one, the bound against the exact score and the error of the map against the number of buoys"
}
:::

Drag the number of buoys. With 100 of them (the dots) the map is far too smooth, and the eddies between the buoys are missing. The sentence below the plots shows that the method knows it: the error bar has grown to 6.6 cm, where the exact one is 2.7 cm.
::::

| Buoys | Bound | Below the exact score | Error of the map | Error bar it reports |
|--:|--:|--:|--:|--:|
| 100 | −38,729 | 27,731 nats | 5.2 cm | 6.6 cm |
| 400 | −19,243 | 8,245 nats | 2.4 cm | 4.3 cm |
| 1,600 | −11,978 | 980 nats | 0.8 cm | 2.9 cm |

The exact error bar is 2.7 cm. So this family is honest twice: the bound goes up when we add buoys, and we can see that it has not levelled off yet, and the error bars are wide where the buoys do not reach.

:::{dropdown} Code: buoys, the best summary and its bound

```python
import gaussx_infer as gi

# the readings that say the most about the others, one after the other
# today (pyrox-gp)
# (N, D) → (M, D)
buoys = px.init_inducing(where, 1600, kernel=kernel, method="greedy", key=jr.key(0))


# user
# the best q(u) = 𝒩(m, S) in closed form, and the bound it reaches
# (M, D) → (), (M,), (M, M)
def fit_buoys(z, noise=noise_var):
    # today (pyrox-gp)
    prior = px.SparseGPPrior(kernel, Z=z)
    K_zz, K_xz, k_xx = prior.predictive_blocks(where)
    # today (gaussx)
    # log 𝒩(y ∣ 0, Q + σ_ε² I) − tr(K − Q) / 2σ_ε²
    bound = gi.collapsed_elbo(y, k_xx, K_xz, K_zz, noise)
    # B = K_zz + K_zx K_xz / σ_ε²
    B = jnp.linalg.cholesky(K_zz.as_matrix() + K_xz.T @ K_xz / noise)
    half = jax.scipy.linalg.solve_triangular(B, K_zz.as_matrix(), lower=True)
    # m = K_zz B⁻¹ K_zx y / σ_ε²,  S = K_zz B⁻¹ K_zz
    m = half.T @ jax.scipy.linalg.solve_triangular(B, K_xz.T @ y, lower=True) / noise
    S = half.T @ half
    guide = px.FullRankGuide(m, jnp.linalg.cholesky(S + 1e-8 * jnp.eye(len(z))))
    # today (pyrox-gp)
    return bound, prior.condition(guide)


for count in (100, 400, 1600):
    bound, posterior = fit_buoys(buoys[:count])
    mean, var = posterior.predict(grid)
    print(
        f"{count:5d} buoys: bound {bound:.0f}, {off(mean):.2f} cm off, "
        f"error bar {jnp.sqrt(var).mean():.2f} cm"
    )
```
:::

When there are millions of readings, even step 2 of the algorithm can be done on a random part of them at a time. The bound then becomes a noisy one that we climb with small steps [@hensman2013], and this is what `px.svgp_elbo` is for. [Tutorial 10.2](#gp-svgp) does it with 59 million of them.

(gp-approx-step-12)=
### Step 12: The same buoys, with another meaning

Changes [A5](#gp-approx-a5) into a change of the model.

The oldest methods with inducing points do something that looks almost the same. They take $\mat{Q}$, notice that its diagonal is too small, and put the missing variance back as if it were noise [@snelson2006]:

$$
\log \tilde{p}(\vect{y} \mid \gvect{\theta}) = \log \mathcal{N}(\vect{y}; \vect{0}, \tilde{\mat{A}})
$$

$$
\tilde{\mat{A}} = \mat{Q} + \op{diag}(\sigma^2 - Q_{nn}) + \sigma_\varepsilon^2 \mat{I}
$$ (gp-approx-eq-fitc)

This is FITC. Compare it with [the bound](#gp-approx-eq-bound): what was a fine there is a part of the covariance here. So FITC belongs in [Part 3](#gp-approx-simpler). It says that heights at different places are only related through the buoys, which is another sea, and then solves that sea exactly. The two share their buoys, their algebra and their cost, and in our box even their maps are close (with 400 buoys they are 2.4 and 2.7 cm away from the exact one). But their scores mean different things. [Tutorial 10.1](#gp-fitc-vfe) follows both on another sea, and shows what they do to the noise.

::::{figure}
:label: fig-gp-approx-strip

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "strip",
  "alt": "One pass of a satellite with 42 readings, the exact answer as dashed lines, and the answer from a chosen number of buoys as a coloured band, with the exact score and the score that the method reports"
}
:::

One pass of CryoSat-2 through the box, from the lowest to the highest sea. Everything is computed as you drag. Take buoys away and watch the score below the plot, first with "Keep the model" and then with "Change the model". Then make the lengthscale 200 km. A smooth sea needs only a handful of buoys, and this is the kind of problem where the method shines.
::::

:::{dropdown} Code: the score of the changed model

```python
# user
# log 𝒩(y ∣ 0, Q + diag(K − Q) + σ_ε² I): the same buoys, another model
# (M, D) → ()
def score_changed_model(z, noise=noise_var):
    # today (pyrox-gp)
    K_zz, K_xz, k_xx = px.SparseGPPrior(kernel, Z=z).predictive_blocks(where)
    # Q = W Wᵀ, with W = K_xz L⁻ᵀ and K_zz = L Lᵀ
    L = jnp.linalg.cholesky(K_zz.as_matrix())
    W = jax.scipy.linalg.solve_triangular(L, K_xz.T, lower=True).T
    lost = k_xx - jnp.sum(W**2, axis=1)
    # today (gaussx)
    changed = gl.low_rank_plus_diag(lost + noise, W)
    return gi.log_marginal_likelihood(jnp.zeros(len(y)), changed, y)


for count in (100, 400, 1600):
    bound, _ = fit_buoys(buoys[:count])
    print(
        f"{count:5d} buoys: bound {bound:.0f}, changed {score_changed_model(buoys[:count]):.0f}"
    )
```
:::

(gp-approx-step-13)=
### Step 13: The approximation moves the settings, too

Uses [A5](#gp-approx-a5), and tests it.

So far we used the best settings of the exact score. In practice we do not have those, and we choose the settings with the score that the method gives us. So let's do the same here and search for the best four settings of each score:

| Buoys | Noise, by the bound (VFE) | Noise, by the changed model (FITC) |
|--:|--:|--:|
| 100 | 6.34 cm | 4.18 cm |
| 200 | 4.95 cm | 3.68 cm |
| 400 | 4.17 cm | 2.76 cm |
| 800 | 3.67 cm | 2.08 cm |
| all 3,990 readings, exact | 2.23 cm | 2.23 cm |

With too few buoys, both of them find that the sea is too rough for what they can describe, and they call the rest noise. The bound does this the most, because every bit of variance that the buoys miss is divided by $\sigma_\varepsilon^2$ in [its second term](#gp-approx-eq-bound), so more noise makes the fine smaller. It also makes the sea smoother than it is: with 400 buoys the lengthscale goes to 250 km, instead of 61 km. FITC has the opposite habit as well. With 800 buoys its noise is **below** the true one, which was seen in other data too [@bauer2016].

This is an important point in practice. If you read the noise as the error of the altimeter, then the first column says that the instrument is almost three times worse than it is, and it is only the approximation talking. So before you interpret a setting, add buoys and see if it moves.

(gp-approx-step-14)=
### Step 14: When an observation is not a number

Replaces [A2](#gp-approx-a2).

There is a second reason to approximate the posterior, and it has nothing to do with the size of the data. Say a flood gauge does not send a height, only a flag: "the sea is higher than 10 cm above its mean". With the same noise as before, the probability of the flag is

$$
p(\text{flag} \mid f) = \Phi\left( \frac{f - 10}{\sigma_\varepsilon} \right)
$$ (gp-approx-eq-flag)

where $\Phi$ is the cumulative distribution of a standard normal. A Gaussian prior times this function is not a Gaussian any more, so the exact form is gone even with a single observation. The way out is a familiar one: we look for the Gaussian that stands in for it best. There are three popular opinions on what best means:

- **Laplace** puts the Gaussian on the peak, with the curvature that it finds there.
- **Moment matching** gives it the same mean and the same variance. With many observations this is done for one at a time, which is called expectation propagation [@minka2001].
- **Variational** inference takes the one with the highest [bound](#gp-approx-eq-gap), as in [Step 11](#gp-approx-step-11) [@opper2009].

::::{figure}
:label: fig-gp-approx-flag

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "flag",
  "alt": "The prior for the height at one place, the exact posterior after a report that the sea is higher than a threshold, which is lopsided, and three Gaussians that approximate it"
}
:::

What we believe about the height after the flag. Switch the three Gaussians on and off, and move the threshold. The exact answer leans to the right, because the flag rules out low water but not very high water. Laplace sits on the peak and does not see the long tail.
::::

| | Height, given the flag |
|:--|--:|
| Exact (by summing over a fine grid) | 13.8 ± 4.3 cm |
| Laplace | 11.9 ± 3.3 cm |
| Moment matching | 13.8 ± 4.3 cm |
| Variational | 13.6 ± 3.8 cm |

For one observation, moment matching is exact in the mean and the variance by construction. With many, it can fail to settle, whereas the other two always climb to a peak for a report like this one. The moment walkthrough uses all of them on [real rain and temperature data](#gp-moment-sites).

:::{dropdown} Code: the flag, three times

```python
import numpyro.distributions as dist
from jax.scipy.special import log_ndtr


# user
# p(report ∣ f) = Φ((f − 10) / σ_ε): "the sea is higher than 10 cm above its mean"
def higher_than(f):
    z = (f - 10.0) / jnp.sqrt(noise_var)
    return dist.Bernoulli(logits=log_ndtr(z) - log_ndtr(-z))


report = px.DistLikelihood(higher_than)
here, yes = jnp.zeros((1, 3)), jnp.ones(1)
one_place = px.GPPrior(kernel, here, jitter=0.0)

# today (pyrox-gp)
# q(f) = 𝒩(m, s²): at the peak, and by matching the mean and the variance
rule = gi.GaussHermiteIntegrator(order=60)
for strategy in (px.LaplaceInference(), px.ExpectationPropagation(rule)):
    q = one_place.condition_nongauss(report, yes, strategy=strategy)
    mean, var = q.predict(here)
    print(f"{type(strategy).__name__}: {mean[0]:.1f} ± {var[0] ** 0.5:.1f} cm")

# today (pyrox-gp)
# q(f) = 𝒩(m, s²) with the highest bound, in small natural-gradient steps
climb = px.ConjugateVI(damping=0.3, integrator=rule)
guide = px.NaturalGuide.init(num_inducing=1)
prior = px.SparseGPPrior(kernel, Z=here, jitter=0.0)
for _ in range(100):
    guide = climb.step(prior, guide, report, here, yes)
mean, var = prior.condition(guide).predict(here)
print(f"ConjugateVI: {mean[0]:.1f} ± {var[0] ** 0.5:.1f} cm")
```
:::

(gp-approx-step-15)=
## Step 15: The three, side by side

(gp-approx-solved)=
### Running example: The same box, exactly and in three ways

| | Exact | Solver, 28 prepared steps | Model, 12 neighbours | Posterior, 400 buoys |
|:--|--:|--:|--:|--:|
| Error of the map | — | 0.001 cm | 1.25 cm | 2.4 cm |
| Average error bar (exact: 2.7 cm) | 2.7 cm | same as exact | 3.0 cm | 4.3 cm |
| Score it reports | −10,997.8 | −11,004.9 | −11,032.7 | −19,243 |
| What that score is | the score | a noisy estimate of it | the score of another model | a lower bound |
| What tells you the error | — | the residual | the true kernel, on a piece | the gap, and the error bar |
| Time for 3,990 readings | 0.35 s | 2.6 s | 3.0 s | 0.06 s |

The times are for the score, except for the solver, where they are for the weights $\vect{v}$ alone. Our box is small enough for the exact answer, so here nobody needs an approximation, and most of them are even slower. That changes when we add readings.

::::{figure}
:label: fig-gp-approx-clock

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "Time against the number of readings on logarithmic axes for the exact answer, the solver, the neighbours and the buoys, measured up to 7,980 readings and extrapolated beyond"
}
:::

Drag the number of readings. Solid lines were measured on 4 cores, and dashed lines continue them with the power of $N$ that the method has. Below 10,000 readings, the exact answer is the one to take. Near 45,000 its table no longer fits in 16 GB. The neighbours are drawn with the simple search of our code; with a spatial index their line would run parallel to that of the buoys.
::::

It is tempting to read the plot as "the buoys win". But it keeps the box and only adds readings. If instead we keep the readings as dense as they are and make the **area** larger, then 400 buoys have to cover more and more eddies. The whole ocean is about 450 of our boxes. With 1,600 buoys in each of them we would need 720,000, and a table for that many buoys takes 4 TB, so we are back where we started. The neighbours do not care, since a reading in the Pacific never asks for one in the Atlantic. So the question is not only how many readings there are, but also **how many of them say something new.**

## What to take from this

| You gave up | because | and you know the error from | so watch out for |
|:--|:--|:--|:--|
| Digits of the solve | $N^3$ is too much, but $N^2$ is fine | the residual | noise in the score when you compare kernels |
| A part of the model | only nearby readings matter | a comparison on a piece | the silence: nothing warns you |
| A part of the answer | the readings repeat each other, or are not Gaussian | the bound | settings that move, the noise most of all |

They also combine well. The preparation of [Step 5](#gp-approx-step-5) is a model approximation that speeds up a solver, and buoys for the broad patterns with neighbours for the rest cover the weak point of each other. Whatever you choose, solve a small piece exactly first. It takes a third of a second, and it is the only way to see all three errors at the same time.

From here, [the list of tutorials](#gp-part-2) opens each family: [products instead of factors](#gp-ch8), [a simpler prior](#gp-ch9), and an approximate posterior because of [too much data](#gp-ch10) or because of [the likelihood](#gp-ch11).
