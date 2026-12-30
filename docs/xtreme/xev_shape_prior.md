---
title: "6.2 · A Bayesian GEV in NumPyro: priors on ξ"
subtitle: "Extremes and events · fitting and checking"
short_title: "6.2 Priors on the shape"
description: "A short record doesn't know the shape of its own tail, so what you believed before decides a lot. We look at what four priors really claim about rare heat, learn one from the rest of Iberia, and count on made-up records what a good prior gives you and what a wrong one costs."
label: "xev-shape-prior"
date: "2026-12-30"
keywords: ["extreme values", "Bayesian inference", "prior", "shape parameter", "GEV", "NumPyro", "NUTS", "divergences", "prior predictive", "return level", "regional information", "Seville", "Iberia", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: no-U-turn sampler
---

+++ {"part": "abstract"}

With 15 years of data the shape of the tail is a guess, and the prior makes a large part of it. A flat prior looks like the modest choice. It isn't: for a town with ordinary summers it says that a "100-year heat" above 60 °C has a chance of one in three. We compare it with a mild prior, one from hydrology, and one that we learn from 842 other places in Iberia. When the prior fits the problem, it halves the error of a short record. When it's the wrong one, it's confidently wrong, in 6 of 10 records. With all 72 years of Seville it hardly matters any more.

+++

(xev-shape-prior-problem)=
## The problem

[The last tutorial](#xev-likelihood) ended with bad news. With 30 years, the most likely shape of a GEV scatters by ±0.16 just by luck, and that's the difference between a hard ceiling and a heavy tail. No optimiser fixes this. The record doesn't know.

But you know something. You know that no summer in Seville reaches 80 °C. You know what the rest of southern Europe looks like. In data assimilation nobody would run a model from the observations alone: there's a background, and the observations correct it. **A prior on the shape is the background for the tail.**

**So which prior do you take, what does it really claim, and what happens if it's wrong?**

### Running example: The hottest day of the year in Seville

The 72 yearly maxima of [4.1](#xev-three-types) again. This time we also pretend that the station is young, and use only its last 10, 15, 20, 30 or 50 years.

(xev-shape-prior-idea)=
## The idea

**ELI5: how tall will the baby get?** A baby is born and you want to know how tall it'll be as an adult. You can measure it every month. After two months you have two numbers, and if you extend the line through them you get an adult of eight metres. Nobody believes that, because everybody has seen adults. So you start from what adults look like and let the measurements correct it. Early on, what you've seen before does most of the work. After fifteen years the measurements do. But if you had only ever seen basketball players, you'd be wrong for a while, and very sure of it.

:::{prf:algorithm} A GEV with a prior on the shape
:label: xev-shape-prior-alg

**Input:** yearly maxima, and what you know about the shape from somewhere else.

1. Write the knowledge as a law for $\xi$, and look at the return levels that it implies ([Step 1](#xev-shape-prior-step-1)).
2. Multiply it with the record ([Step 2](#xev-shape-prior-step-2)).
3. If you have other places, learn the prior from them ([Step 3](#xev-shape-prior-step-3)).
4. Draw from the posterior, and check the sampler ([Step 4](#xev-shape-prior-step-4)).
5. Do it again with a second prior. If the answer moves, say so.

**Output:** draws of location, scale and shape, and return levels with a range.
:::

(xev-shape-prior-model)=
## The prior, piece by piece

(xev-shape-prior-step-1)=
### Step 1: What does a prior claim?

:::{prf:assumption} One law, and years that are alike
:label: xev-shape-prior-a1
:enumerator: A1

The yearly maxima follow one GEV with location $\mu$, scale $\sigma$ and shape $\xi$, and they're independent.
:::

Here are four candidates for the shape:

| Prior | Law of $\xi$ | Where it comes from |
|---|---|---|
| flat | uniform from −1 to 1 | "let the data speak" |
| mild | $\mathcal{N}(0, 0.2^2)$ | the one of this series, since [1.1](#xev-hottest-day-a3) |
| rivers | a Beta around 0.10, with a spread of 0.12 | floods and rain, from hydrology [@martins2000] |
| Iberia's heat | $\mathcal{N}(-0.24, 0.08^2)$ | learned from other places, in [Step 3](#xev-shape-prior-step-3) |

A number like "0.2" tells nobody much. So don't look at $\xi$. Look at what it does to a level that you can judge. Take a town whose ordinary years are known, $\mu = 41.8$ °C and $\sigma = 1.7$ °C, and draw the shape from the prior. This is a **prior predictive check**, and it needs no data:

::::{figure}
:label: fig-xev-shape-prior-alone

:::{anywidget} figures/shape_prior.mjs
:css: figures/start.css

{
  "figure": "alone",
  "alt": "Return levels from 2 to 1,000 years that a prior allows before it has seen any extreme. With the flat prior the 90 percent band runs from 44 to above 80 degrees already at 30 years. With the mild prior it reaches 60 degrees at 100 years, with the prior for rivers 58, and with the one from Iberia's heat 48"
}
:::

What each prior believes about rare heat, before it has seen a single extreme. The dashed line is the hottest day measured in Europe, 48.8 °C.
::::

| Prior | 100-year level, 90 % of the belief | Chance that it's above 60 °C |
|---|--:|--:|
| flat | 44 to 159 °C | 34 % |
| mild | 46 to 60 °C | 5 % |
| rivers | 48 to 58 °C | 2 % |
| Iberia's heat | 46 to 48 °C | nearly 0 |

**The flat prior isn't modest. It gives about one chance in seven to a "100-year heat" above the boiling point of water.** It's flat in $\xi$, but nobody cares about $\xi$. In the thing that you care about, it's the wildest opinion in the table.

:::{dropdown} Code: ask a prior what it thinks

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_return_level

jax.config.update("jax_enable_x64", True)

rivers = dist.TransformedDistribution(dist.Beta(9.0, 6.0), dist.transforms.AffineTransform(-0.5, 1.0))
priors = {
    "flat": dist.Uniform(-1.0, 1.0),
    "mild": dist.Normal(0.0, 0.2),
    "rivers": rivers,
    "Iberia's heat": dist.Normal(-0.24, 0.08),
}
for name, law in priors.items():
    shape = law.sample(jax.random.PRNGKey(0), (100_000,))
    level = gev_return_level(100.0, 41.8, 1.7, shape)
    low, high = np.quantile(level, [0.05, 0.95])
    print(f"{name}: {low:.0f} to {high:.0f} °C, above 60 °C with a chance of {(level > 60).mean():.1%}")
```
:::

(xev-shape-prior-step-2)=
### Step 2: Prior times record

Uses [Step 1](#xev-shape-prior-step-1).

:::{prf:assumption} Location and scale stay open
:label: xev-shape-prior-a2
:enumerator: A2

$\mu \sim \mathcal{N}(40, 5^2)$ and $\sigma \sim \mathcal{N}^{+}(0, 5^2)$, in °C, as in [1.1](#xev-hottest-day-a3). They're wide, and independent of $\xi$.
:::

A record knows $\mu$ and $\sigma$ after a few years. So average them out, and ask how likely the whole record $\mathbf{y}$ is for each shape:

$$
\mathcal{L}(\xi) = \iint p(\mathbf{y} \mid \mu, \sigma, \xi) \, p(\mu) \, p(\sigma) \, d\mu \, d\sigma
$$ (xev-shape-prior-eq-record)

That's a curve over $\xi$, and it's all the record has to say about the shape. Then Bayes' rule is a product of two curves:

$$
p(\xi \mid \mathbf{y}) \propto p(\xi) \, \mathcal{L}(\xi)
$$ (xev-shape-prior-eq-bayes)

::::{figure}
:label: fig-xev-shape-prior-update

:::{anywidget} figures/shape_prior.mjs
:css: figures/start.css

{
  "figure": "update",
  "alt": "Three curves over the shape: the prior, the record alone, and their product. With 10 years the record's curve is highest near minus 1 and very wide, and the product follows the prior. With 72 years the record's curve is narrow around minus 0.25, and the product follows the record for every prior except the one for rivers, which pulls it to minus 0.14"
}
:::

Move the number of years and watch who's in charge. Try 10 years with "Flat".
::::

With 10 years the record alone wants a shape of −0.8, a law that ends right above its hottest day. That's the eight-metre baby the other way round. Here's what comes out for the 100-year level:

| Years | Flat | Mild | Rivers | Iberia's heat |
|--:|--:|--:|--:|--:|
| 15 | 47.0 (45.8 to 59.4) | 48.3 (46.0 to 55.5) | 50.4 (47.0 to 58.1) | 47.0 (45.8 to 49.4) |
| 30 | 47.4 (46.2 to 52.5) | 48.0 (46.3 to 52.6) | 49.5 (47.0 to 55.0) | 47.1 (46.1 to 48.7) |
| 72 | 46.4 (45.8 to 47.8) | 46.6 (45.9 to 48.1) | 47.2 (46.1 to 49.2) | 46.4 (45.8 to 47.4) |

All in °C. With 15 years the four priors differ by 3.4 °C in the middle, and by 10 °C at the upper end. With 72 years the three that could be right are within 0.2 °C. **So the record does take over, but it needs two generations.**

(xev-shape-prior-step-3)=
### Step 3: Learn the prior from other places

Uses [Step 2](#xev-shape-prior-step-2).

Where does a good prior come from? From places like yours. The maps of [2.2](#xev-space-maxima) have the hottest day of each of 76 years for all of Iberia. We drop everything within 200 km of Seville, so that we don't use the same thermometer twice, and fit the most likely GEV to each of the 842 cells that are left.

Each cell $j$ gives a shape $\hat\xi_j$. It isn't the true one. It has an error of its own, and one that it shares with the others, because all of Iberia had the same summers:

$$
\hat\xi_j = \xi_j + \varepsilon_j + \eta
$$ (xev-shape-prior-eq-noise)

::::{figure}
:label: fig-xev-shape-prior-elsewhere

:::{anywidget} figures/shape_prior.mjs
:css: figures/start.css

{
  "figure": "elsewhere",
  "alt": "A histogram of the most likely shapes of 842 cells of Iberia, centred at minus 0.24. A bell curve with the width that noise alone would give lies nearly on top of it. Seville's own shape, minus 0.25, is a dashed line in the middle"
}
:::

The shapes of 842 cells, and what you'd get if all of them had the same true shape.
::::

How big are the parts? We draw whole years with replacement, the same ones for all cells, and fit everything again, 60 times. The errors that cells don't share, $\varepsilon_j$, change the scatter around the mean. The shared one, $\eta$, moves all of them together.

| | Standard deviation |
|---|--:|
| scatter that we see | 0.080 |
| errors of single cells, $\varepsilon_j$ | 0.077 |
| the error they share, $\eta$ | 0.035 |
| real differences between places, $\xi_j$ | 0.020 |

**So as far as 76 years can tell, the heat of all Iberia has nearly one and the same shape, about −0.24.** It's a strong result. The coast of Galicia and the plains of Aragón have very different summers, but the difference is in the location and the scale.

Note that the shared error isn't zero, although there are 842 cells. More cells don't make it smaller, only more years do. It's like an ensemble whose members all have the same bias.

You could now write a prior with a width of 0.04, from the last two rows. We take the whole scatter instead, as if all of it was real:

$$
\begin{aligned}
m &= \text{mean}_j \, \hat\xi_j = -0.24 \\
s &= \text{sd}_j \, \hat\xi_j = 0.08
\end{aligned}
$$ (xev-shape-prior-eq-learn)

It's twice as wide as it has to be, and that's on purpose. The cells of a map are averages, and a thermometer isn't. And you'll see below what a narrow prior does when it's in the wrong place.

:::{prf:assumption} Your place is one of them
:label: xev-shape-prior-a3
:enumerator: A3

The shape at your place comes from the same law as the shapes that you learned from: $\xi \sim \mathcal{N}(m, s^2)$.
:::

```{code-block} python
# `fit` is the careful Newton of 6.1, `maxima` has a row for each cell
v, spread = jax.vmap(fit)(maxima)
prior = dist.Normal(v[:, 2].mean(), v[:, 2].std())
```

:::{aside}
**A model of all places at once** would do this better. It learns $m$, $s$ and every $\xi_j$ together, and knows how much of the scatter is real. That's a hierarchical model, and it's the subject of [chapter 12](#xev-ch12). What we do here is its two-step version for the back of an envelope.
:::

(xev-shape-prior-step-4)=
### Step 4: The model in NumPyro

Uses [Step 1](#xev-shape-prior-step-1) and [Step 2](#xev-shape-prior-step-2).

The model has four lines, and the prior on the shape is an argument:

:::{dropdown} Code: the same record under four priors

```python
# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip


def model(y, law):
    location = numpyro.sample("location", dist.Normal(40.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", law)
    numpyro.sample("y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


def draw(y, law):
    start = init_to_value(values={"location": y.mean(), "scale": y.std(), "shape": 0.01})
    kernel = NUTS(model, target_accept_prob=0.95, init_strategy=start)
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y, law)
    return run


for years in (15, 72):
    for name, law in priors.items():
        run = draw(y[-years:], law)
        s, failed = run.get_samples(), run.get_extra_fields()["diverging"].mean()
        level = gev_return_level(100.0, s["location"], s["scale"], s["shape"])
        low, middle, high = np.quantile(level, [0.05, 0.5, 0.95])
        print(f"{years} years, {name}: {middle:.1f} °C ({low:.1f} to {high:.1f}), {failed:.0%} of the steps diverge")
```

The table in Step 2 comes from a fine grid. NUTS gives the same to about 0.1 °C, and to about 1 °C at the upper end of the flat prior, where few draws land.
:::

As in [1.1](#xev-hottest-day-step-4), the chains start at the data. The prior also decides how hard the sampler has to work. A divergent step is one that ran into the wall where the law forbids a year that happened:

| Prior | 15 years | 72 years |
|---|--:|--:|
| flat | 22 % | 3 % |
| mild | 2 % | 2 % |
| Iberia's heat | 1 % | 1 % |

Share of divergent steps, with `target_accept_prob=0.95` and 12 chains. The flat prior lets the shape go near −1, where the likelihood piles up against the wall. The chains that go there get stuck for a while: the 12 chains end with mean shapes between −0.35 and −0.15. The answers still agree with the grid here, but I wouldn't trust such a run without one. **Many divergences in a GEV are often a prior that allows nonsense, and not a problem of the sampler.**

(xev-shape-prior-test)=
## Does it hold?

### Made-up records: the right prior and the wrong one

We make 400 records each from three laws whose 100-year level we know, and give each of them to all the priors.

::::{figure}
:label: fig-xev-shape-prior-judge

:::{anywidget} figures/shape_prior.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "The typical 90 percent range of the 100-year level under four priors, against the true level. For heat the prior from Iberia gives a short range around the truth and the prior for rivers one that lies too high. For rain it's the other way round: the prior from Iberia gives a short range far below the truth and misses it in 60 to 80 percent of the records"
}
:::

A typical range under each prior. Red ones miss the truth far more often than they should. Switch from heat to rain.
::::

With 15 years:

| Truth | | Flat | Mild | Rivers | Iberia's heat |
|---|---|--:|--:|--:|--:|
| heat, $\xi = -0.22$ | typical error | 1.2 °C | 1.2 °C | 3.3 °C | **0.7 °C** |
| | misses | 11 % | 10 % | 43 % | 8 % |
| Gumbel, $\xi = 0$ | typical error | 3.0 °C | **1.6 °C** | 2.0 °C | 2.0 °C |
| | misses | 13 % | 8 % | 10 % | 35 % |
| rain, $\xi = 0.18$ | typical error | 5.9 °C | 3.0 °C | **2.5 °C** | 4.8 °C |
| | misses | 9 % | 9 % | 6 % | 63 % |

A 90 % range should miss 10 %. Three things to see here:

- **The right prior is worth a lot.** For heat it halves the error. That's what you'd get from roughly three times as many years.
- **The wrong prior is worse than a vague one, in a special way.** Look at rain with the prior of heat. Its error isn't even the largest. But its range is short and in the wrong place, and it misses in 63 % of the records. With 72 years it gets *worse*, 81 %, because the range shrinks faster than the prior gives way.
- **The mild prior never wins by much and never fails.** That's why this series uses it when there's nothing better.

### Hidden years of other places

Made-up records follow a GEV by construction. Real ones don't promise that. So take the 842 cells of Iberia, use 20 of their 76 years to fit, and score the other 56: the mean log density of a hidden year, averaged over three random splits. The prior for heat is learned again from those 20 years only, so it hasn't seen the hidden ones. It's wider this time, about ±0.21, because 20 years know less.

| Prior | Score of a hidden year | Against flat |
|---|--:|--:|
| rivers | −2.145 nats | −0.027 |
| flat | −2.118 nats | |
| mild | −2.110 nats | +0.008 |
| learned from Iberia | −2.098 nats | +0.021 |

The order is the same in all three splits at both ends: learned first, rivers last. The differences are small, because most hidden years are ordinary ones, and every prior does those well. The shape only shows in the few that aren't.

(xev-shape-prior-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-shape-prior-a1), years that are alike | the climate warms | the neighbours share the trend, so a learned prior takes it in | a law that moves ([chapter 8](#xev-ch8)) |
| [A2](#xev-shape-prior-a2), wide priors in °C | other units, or another variable | a location prior that's 100 scales away | set them from the size of the data, or standardise |
| [A3](#xev-shape-prior-a3), your place is one of them | a coast, a valley, other weather | prior and record hardly overlap in the figure of Step 2 | the mild prior, and ask why |
| more cells mean more knowledge | always wrong for maps | a prior that's far too narrow | draw whole years again for all cells, or a hierarchical model |

(xev-shape-prior-which)=
## Which one to use

| You have | Take |
|---|---|
| a variable with known physics or many similar places | a prior learned from them, with a width that isn't too proud |
| rain or river floods, and nothing else | the one of @martins2000 |
| nothing | the mild one, $\mathcal{N}(0, 0.2^2)$ |
| 70 years or more | any sensible one, and report that it doesn't matter |
| an expert who thinks in degrees, not in $\xi$ | priors on two or three return levels [@coles1996] |
| a wish to be "objective" | not a flat prior on $\xi$: draw its return levels first |

If you remember one thing: **a prior on the shape is a claim about rare events. Draw that claim in °C before you use it, and try a second one after.**

So now we have two ways to fit a GEV. Both will happily fit one to data that aren't GEV at all. How would you notice? [That's next](#xev-diagnostic-plots).

(xev-shape-prior-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{y}$ | the yearly maxima | $\mathbb{R}^{N}$ | °C |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $p(\xi)$ | the prior on the shape | $\mathbb{R}_{\geq 0}$ | — |
| $\mathcal{L}(\xi)$ | how likely the record is for a shape, with $\mu$ and $\sigma$ averaged out | $\mathbb{R}_{\geq 0}$ | |
| $p(\xi \mid \mathbf{y})$ | the posterior | $\mathbb{R}_{\geq 0}$ | — |
| $\xi_j$, $\hat\xi_j$ | true and most likely shape of cell $j$ | $\mathbb{R}$ | — |
| $\varepsilon_j$, $\eta$ | error of one cell, and the error that all cells share | $\mathbb{R}$ | — |
| $m$, $s$ | centre and width of the learned prior | $\mathbb{R}$, $\mathbb{R}_{>0}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seville-fits/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seville-fits). Source of the days: NOAA [@menne2012]. We acknowledge the E-OBS dataset [@cornes2018] and the data providers in the [ECA&D project](https://www.ecad.eu). E-OBS is for research and education that isn't commercial.
