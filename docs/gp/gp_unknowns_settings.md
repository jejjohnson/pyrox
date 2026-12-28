---
title: "3 · The settings: many of them fit"
subtitle: "Gaussian processes · what else don't you know?"
short_title: "The settings"
description: "The size, width and noise of a kernel are estimated from the same few patches of sea as everything else. We look at the ridge of settings that fit, put priors on them, and average the map over all of them."
label: "gp-unknowns-settings"
date: "2026-12-24"
keywords: ["Gaussian processes", "hyperparameters", "NUTS", "Argo", "pyrox"]
abbreviations:
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

We picked the size, the width and the noise with the highest score and used them as if they were certain. Many other settings fit nearly as well. We write down what we believe about them in degrees and kilometres, sample the ones that fit, and average their maps.

+++

In [Part 2](#gp-unknowns-prior) we saw that the width of a patch decides how many independent readings we have. But we also estimated that width from the same readings, and then forgot that it was an estimate. How far off could it be?

(gp-unknowns-step-5)=
### Step 5: Look at the ridge

Uses [A1](#gp-unknowns-a1) and [A3](#gp-unknowns-a3).

The score of a setting is the {term}`marginal likelihood <Marginal likelihood>`, the probability of the readings when the sea and the trend are integrated out:

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \vect{y}^\top \mat{A}^{-1} \vect{y} - \frac{1}{2} \log \vert \mat{A} \vert - \frac{N}{2} \log 2 \pi
$$ (gp-unknowns-eq-score)

We can afford to compute it for a whole grid of sizes and widths, and look:

::::{figure}
:label: fig-gp-unknowns-ridge

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "ridge",
  "alt": "The score for every size and width: a long narrow ridge from small and narrow to large and wide. Below it, the map and the error bar for the chosen pair, computed in the browser"
}
:::

Every point is one size and one width, and it is darker where the score is higher. Tap anywhere to draw the map for that pair (it is computed in your browser from all 270 readings). Then try the two ends of the ridge.
::::

The good settings do not form a round spot. They lie on a **ridge**: a small sea with narrow patches fits nearly as well as a large sea with wide ones. Within 2 nats of the best score, the size goes from 0.60 to 0.93 °C and the width from 178 to 267 km. There is a simple reason for this. What the profiles see well are differences between neighbours, and for a Matérn kernel the size of a small difference mostly depends on the ratio of the two:

$$
\mathbb{V}[f(\vect{x}) - f(\vect{x}')] \approx \frac{3 \sigma^2}{\ell^2} d^2
$$ (gp-unknowns-eq-ridge)

for two places at a distance $d \ll \ell$. If you make the sea larger and its patches wider by the same factor, the slopes of the sea stay the same, and so does most of what we measured.

Now tap the two ends of the ridge again. The best guess near the profiles does not change. What changes is how sure we are far away from them.

(gp-unknowns-step-6)=
### Step 6: Say what you believed

Replaces "the best setting" by a distribution.

:::{prf:assumption} Priors that you can argue about
:label: gp-unknowns-a4
:enumerator: A4

Let's give each setting a log-normal prior, since they are positive and we know them to within a factor:

$$
\log \sigma \sim \mathcal{N}(\log 0.7, 0.5^2)
$$

$$
\log \ell \sim \mathcal{N}(\log 200, 0.7^2)
$$

$$
\log \sigma_\varepsilon \sim \mathcal{N}(\log 0.05, 1)
$$ (gp-unknowns-eq-priors)

with $\sigma$ and $\sigma_\varepsilon$ in °C and $\ell$ in km.
:::

:::{aside}
**A4 breaks** when the prior is much tighter than what you know. A quick test: draw a few seas from it, and see if you would believe them.
:::

In words, 95 % of our belief is on a size between 0.3 and 1.9 °C, a width between 50 and 790 km, and a noise between 0.007 and 0.36 °C. The scale of the gyre is more than 1,000 km and an eddy here is some 10 to 20 km across, so a patch that we can map lies in between. Always write a prior in the units of the thing and turn it into a sentence like this one. If you cannot say it to a colleague who goes to sea, then it is not a prior yet.

(gp-unknowns-step-7)=
### Step 7: Average the maps, not the settings

Uses [A4](#gp-unknowns-a4).

The map that we want does not depend on any particular setting. So we integrate them out as well:

$$
p(f_* \mid \vect{y}) = \int p(f_* \mid \vect{y}, \gvect{\theta}) p(\gvect{\theta} \mid \vect{y}) \mathrm{d}\gvect{\theta}
$$

where $f_*$ is the temperature at a place of the map. This integral has no closed form, but there are only three numbers in $\gvect{\theta}$, so NUTS gives us draws from $p(\gvect{\theta} \mid \vect{y})$ in a few seconds ([Chapter 13](#gp-three-ways) has the details). Each draw makes one map with mean $\mu_*^{(s)}$ and variance $v_*^{(s)}$, and the average over the $S$ draws is

$$
\mu_* = \frac{1}{S} \sum_{s=1}^{S} \mu_*^{(s)}
$$

$$
v_* = \frac{1}{S} \sum_{s=1}^{S} v_*^{(s)} + \frac{1}{S} \sum_{s=1}^{S} (\mu_*^{(s)} - \mu_*)^2
$$ (gp-unknowns-eq-average)

The first part of the variance is what every single map says about itself. The second one is how much the maps disagree, and you only get it by drawing more than one.

:::{prf:algorithm} A map that does not trust its settings
:label: gp-unknowns-alg-settings

**Input:** readings $\vect{y}$, the kernel with a trend, the priors of [A4](#gp-unknowns-a4).

1. Sample $\gvect{\theta}^{(s)}$ from the score plus the log-prior with NUTS.
2. For each draw, condition as usual and keep the mean and the variance of the map.
3. Average the means. Average the variances, and add the variance **of the means**.

**Output:** one map, whose error bar knows that the settings were estimated.
:::

:::{dropdown} Code: sample the settings and average the maps

```python
import jax.random as jr
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS


def model():
    # σ, ℓ, σ_ε ~ LogNormal
    size = numpyro.sample("size", dist.LogNormal(np.log(0.7), 0.5))
    width = numpyro.sample("width", dist.LogNormal(np.log(200.0), 0.7))
    noise = numpyro.sample("noise", dist.LogNormal(np.log(0.05), 1.0))
    # today (pyrox-gp)
    # log p(y ∣ θ), with the trend and the sea integrated out
    prior = px.GPPrior(open_kernel(size, width), x, jitter=0.0)
    px.gp_factor("y", prior, y, noise**2)


# θ⁽ˢ⁾ ~ p(θ ∣ y)
nuts = MCMC(NUTS(model), num_warmup=300, num_samples=500, progress_bar=False)
nuts.run(jr.key(0))
# → {site: (S,)}
settings = nuts.get_samples()


# user
# one draw of the settings, one map
@jax.jit
def map_of(draw):
    prior = px.GPPrior(open_kernel(draw["size"], draw["width"]), x, jitter=0.0)
    return prior.condition(y, draw["noise"] ** 2).predict(inputs(grid))


# every fifth draw is enough for a map
some = [{name: draws[s] for name, draws in settings.items()} for s in range(0, 500, 5)]
# → (S, N_new), (S, N_new)
means, variances = (jnp.stack(parts) for parts in zip(*map(map_of, some)))
# μ_* = avg μ_s,  v_* = avg v_s + 𝕍[μ_s]
mean_open, var_open = means.mean(0), variances.mean(0) + means.var(0)
```
:::

Here the draws put the size between 0.61 and 0.87 °C, the width between 178 and 256 km and the noise between 0.028 and 0.037 °C (90 % of the draws). You can show them on [the ridge](#fig-gp-unknowns-ridge) with the last button. 

And the map? It stays almost the same. The best guess moves by less than 0.01 °C at any place, and 200 to 300 km from the nearest profile the error bar grows from 0.589 to only 0.594 °C. Along the ridge, a larger sea comes with wider patches, and for the error bar these two nearly cancel.

## What this unknown taught us

The settings are not known, but for our map this matters less than you may have feared. This is what you would expect: 270 readings are enough to say how large and how wide the patches are to within a third. With 30 readings instead of 270 we would not be so lucky, and then this step is the first one to do.

But there is a catch. All of the settings along the ridge were computed with every profile at the place in the file. If the places are wrong, two neighbours that seem to disagree may in truth have been far apart, and the kernel takes the blame for it. [Part 4](#gp-unknowns-data) opens the data.
