---
title: "4.5 · Return levels and periods, with error bars"
subtitle: "Extremes and events · the limit laws"
short_title: "4.5 Return levels, with error bars"
description: "The hottest day in 100 years at Seville is 46.2 °C, give or take 0.8. Or is it plus 1.9? We put four kinds of error bar on the same return level, find out on made-up records which of them hold the truth, and turn the level into one for a building that has to stand for 50 years."
label: "xev-return-levels"
date: "2026-12-30"
keywords: ["extreme values", "return level", "return period", "delta method", "profile likelihood", "bootstrap", "posterior", "confidence interval", "design life", "predictive distribution", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

A return level without an error bar is half an answer. But which error bar? On the 72 summers of Seville, the delta method gives the 100-year level as 46.2 °C, 0.8 °C up or down. The likelihood itself allows 1.2 °C up and only 0.5 °C down. On made-up records the difference shows: the symmetric range is never too high and too low in one record out of six, so it fails on the side where it hurts. A profile likelihood or a posterior fixes most of it. At the end we go from "once in 100 years" to the question that a builder has: which level will this thing survive for 50 years, with a chance of 90 %?

+++

(xev-return-levels-problem)=
## The problem

The last three pages all ended with a return level: [a straight line](#xev-gumbel) for Seville, [a curve that bends up](#xev-frechet) for València's rain, [one that bends down](#xev-weibull) for the heat. Each came with a range, and we never said where the range came from.

You know the problem from other places. You fit a few parameters, and you need a function of them, far away from the data. How wrong can it be? For the density of seawater you take the errors in temperature and salinity and push them through the equation of state with its derivatives. That's fine, because the function is nearly a plane over the size of the errors. **A return level isn't. It's a curve that gets steeper on one side.**

**So how do you get an error bar on a level that's rarer than the record is long, and does it hold the truth as often as it says?**

### Running example: The 100-year heat of Seville

The hottest day of each year at Seville airport, 1951 to 2022, as in [4.1](#xev-three-types). This time we start from the most likely GEV: $\mu = 41.8$ °C, $\sigma = 1.66$ °C and $\xi = -0.26$. All ranges on this page are 90 % ranges.

(xev-return-levels-idea)=
## The idea

**ELI5: how far can the ball roll?** You left a ball at the lowest point of a valley, and it can roll a bit up on both sides. Somebody asks how far it may be from the bottom. The quick way: look at the bottom, see how curved it is, and pretend that both sides go up like that. But this valley has a steep wall on the left and a long gentle meadow on the right. The quick way says "one metre either way". The meadow says that three metres to the right are easy. To find that out you have to walk up both sides.

:::{prf:algorithm} A return level with an error bar
:label: xev-return-levels-alg

**Input:** yearly maxima, and a return period $T$.

1. Read the level off the law ([Step 1](#xev-return-levels-step-1)).
2. Quick look: the delta method ([Step 2](#xev-return-levels-step-2)).
3. For a range to publish: walk up the likelihood ([Step 3](#xev-return-levels-step-3)), or take the posterior ([Step 4](#xev-return-levels-step-4)).
4. For a decision: turn a lifetime and a chance into one level ([Step 5](#xev-return-levels-step-5)).

**Output:** a level, with a range that's longer on the side where it should be.
:::

(xev-return-levels-model)=
## The error bar, piece by piece

(xev-return-levels-step-1)=
### Step 1: One curve, read in two directions

:::{prf:assumption} One law, and years that are alike
:label: xev-return-levels-a1
:enumerator: A1

The yearly maxima follow one GEV, and they're independent.
:::

The level that a year passes with probability $1/T$ is

$$
\begin{aligned}
y_T &= \mu + \frac{\sigma}{\xi} \left\{ r^{-\xi} - 1 \right\} \\
r &= -\log\left( 1 - \tfrac{1}{T} \right)
\end{aligned}
$$ (xev-return-levels-eq-level)

$y_T$ is the **return level** and $T$ the **return period**. In pyrox it's `gev_return_level(T, μ, σ, ξ)`. It's one curve, and you can read it both ways:

- **Up from a period:** what comes once in 100 years? 46.6 °C (45.9 to 48.1), with the posterior of [4.1](#xev-three-types).
- **Across from a level:** how rare was the 46.6 °C of 1995? Once in 100 years (27 to 1,010).

The first range is 2 °C wide, and the second goes over a factor of nearly 40. It's the same curve and the same uncertainty. The curve is so flat out there that a small step in temperature is a giant step in years. **So quote the level if you can choose. A return period of a storm that just happened sounds precise and hardly ever is.**

(xev-return-levels-step-2)=
### Step 2: The delta method

Uses [Step 1](#xev-return-levels-step-1).

This is error propagation, as you'd do it for seawater. Put $\boldsymbol{\theta} = (\mu, \sigma, \xi)$. At the top of the log-likelihood $\ell$ the curvature says how well the three numbers are known:

$$
\boldsymbol{\Sigma} = \left\{ -\nabla^2 \ell(\hat{\boldsymbol{\theta}}) \right\}^{-1}
$$ (xev-return-levels-eq-hessian)

And the gradient of the level says how much each of them matters:

$$
\begin{aligned}
\mathbf{g} &= \nabla_{\boldsymbol{\theta}} \, y_T(\hat{\boldsymbol{\theta}}) \\
\text{se}^2 &= \mathbf{g}^\top \boldsymbol{\Sigma} \, \mathbf{g}
\end{aligned}
$$ (xev-return-levels-eq-delta)

The range is $\hat y_T \pm 1.645 \, \text{se}$. Books print the three derivatives in $\mathbf{g}$, and they're long. You don't need them. The level is a JAX function, so `jax.grad` and `jax.hessian` do it in two lines.

| Once in | Level | Standard error | Range |
|---|--:|--:|--:|
| 10 years | 44.6 °C | 0.26 °C | 44.2 to 45.0 °C |
| 50 years | 45.9 °C | 0.39 °C | 45.2 to 46.5 °C |
| 100 years | 46.2 °C | 0.47 °C | 45.5 to 47.0 °C |
| 1,000 years | 47.1 °C | 0.75 °C | 45.9 to 48.3 °C |

Now look at the lower ends. For 1,000 years it says 45.9 °C. But the record already has a 45.9 °C and a 46.6 °C, in 72 years. **A 1,000-year level that came twice in one lifetime isn't sensible.** The method can't know this, because it replaced the valley by a parabola. In the language of data assimilation, that's an extended Kalman filter: linear in the middle, and Gaussian everywhere.

(xev-return-levels-step-3)=
### Step 3: Walk up the likelihood

Uses [Step 1](#xev-return-levels-step-1) and [Step 2](#xev-return-levels-step-2).

A better way asks each level directly. Say the 100-year level is $z$. How well can a GEV explain the record, if this must be true? Turn {eq}`xev-return-levels-eq-level` around for $\mu$, so that $z$ takes its place, and let the other two be the best they can:

$$
\ell_{\text{p}}(z) = \max_{\sigma, \, \xi} \; \ell(z, \sigma, \xi)
$$ (xev-return-levels-eq-profile)

That's the **profile likelihood**. All the levels that lose less than 1.35 nats against the best one are in the range:

$$
\ell_{\text{p}}(z) > \ell_{\text{p}}(\hat y_T) - 1.35
$$ (xev-return-levels-eq-cut)

The 1.35 is half of the 90 % quantile of a $\chi^2$ with one degree of freedom. For a perfect parabola you'd get exactly the delta method back. So the figure shows what the parabola missed:

::::{figure}
:label: fig-xev-return-levels-pictures

:::{anywidget} figures/return_levels.mjs
:css: figures/start.css

{
  "figure": "pictures",
  "alt": "Three curves over the 100-year level. The normal curve of the delta method is symmetric around 46.2 degrees. The profile likelihood has the same top, falls faster on the left and much slower on the right, to beyond 49 degrees. The posterior looks like the profile, a bit further to the right. For 1,000 years the difference is larger, and for 10 years it nearly vanishes"
}
:::

How well each level goes with the record, in three pictures. Everything above the dashed line is in a 90 % range. Compare 10 and 1,000 years.
::::

For ten years the three agree, because the data are there. For 100 years the profile is steep on the left and lazy on the right: 45.7 to 47.5 °C, so minus 0.5 and plus 1.2. It makes sense. **A low level argues with the hot years that we've seen. A high level argues with nobody.**

:::{dropdown} Code: delta method, profile and posterior

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level, gev_survival
from scipy.optimize import brentq, minimize

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip


@jax.jit
def loss(theta):
    return -gev_log_prob(y, *theta).sum()


def lowest(f, start):
    safe = lambda v: float(np.nan_to_num(f(v), nan=1e10, posinf=1e10))
    return minimize(safe, start, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 4000})


T = 100.0
best = lowest(loss, [42.0, 1.7, -0.1])
theta = jnp.array(best.x)
level = float(gev_return_level(T, *theta))

# the delta method: the curvature at the top, and the gradient of the level
spread = jnp.linalg.inv(jax.hessian(loss)(theta))
g = jax.grad(lambda v: gev_return_level(T, *v))(theta)
error = float(jnp.sqrt(g @ spread @ g))
print(f"delta method: {level:.1f} °C ({level - 1.645 * error:.1f} to {level + 1.645 * error:.1f})")


# the profile: the level takes the place of the location
def lost(z):
    place = lambda v: z - gev_return_level(T, 0.0, v[0], v[1])
    return lowest(lambda v: loss(jnp.array([place(v), v[0], v[1]])), best.x[1:]).fun - best.fun


low, high = brentq(lambda z: lost(z) - 1.353, level - 2, level, xtol=0.01), brentq(lambda z: lost(z) - 1.353, level, level + 4, xtol=0.01)
print(f"profile: {level:.1f} °C ({low:.1f} to {high:.1f})")


def model(y):
    location = numpyro.sample("location", dist.Normal(40.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


start = init_to_value(values={"location": 42.0, "scale": 1.7, "shape": 0.0})
run = MCMC(NUTS(model, target_accept_prob=0.95, init_strategy=start), num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
draws = [run.get_samples()[k] for k in ("location", "scale", "shape")]
low, middle, high = np.quantile(gev_return_level(T, *draws), [0.05, 0.5, 0.95])
print(f"posterior: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

(xev-return-levels-step-4)=
### Step 4: Bootstrap and posterior

Uses [Step 2](#xev-return-levels-step-2) and [Step 3](#xev-return-levels-step-3).

Two more ways use many laws instead of one curve. Think of an ensemble.

- **The bootstrap.** Take the best law as the truth, make 1,000 records of 72 years from it, fit each one, and look at the 1,000 levels.
- **The posterior.** Start with priors, those of [1.1](#xev-hottest-day-a3), and keep all the laws that go with the record, each with its weight. Every one of them has a level, so you get the range for free. There's no derivative and no cut.

Here are all four along the whole curve:

::::{figure}
:label: fig-xev-return-levels-ways

:::{anywidget} figures/return_levels.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "Return levels in Seville from 1 to 10,000 years with the 72 hottest days, and a band from each of four methods. All bands are narrow up to 20 years. The band of the delta method and the bootstrap stay narrow and nearly symmetric. Those of the profile and the posterior open upwards, the posterior to above 52 degrees at 10,000 years"
}
:::

Four bands for the same record. Switch between them, and point at a return period.
::::

| | 10 years | 100 years | 1,000 years |
|---|--:|--:|--:|
| delta method | 44.2 to 45.0 | 45.5 to 47.0 | 45.9 to 48.3 |
| bootstrap | 44.1 to 45.0 | 45.3 to 46.9 | 45.8 to 48.4 |
| profile | 44.2 to 45.1 | 45.7 to 47.5 | 46.4 to 49.2 |
| posterior | 44.3 to 45.3 | 45.9 to 48.1 | 46.6 to 50.5 |

All in °C. The bootstrap looks careful with its 1,000 refits, and it's even lower than the delta method. Why? The most likely law of a short record tends to be too tame at the top. The bootstrap starts from such a law and then does the same mistake once more, on each of its records.

The posterior is the highest of the four. Part of it is the skew that the profile has as well. The other part is the prior: it pulls $\xi$ from −0.26 to −0.21, towards a straighter curve. That's an opinion, and you can disagree with it. But it's written down.

(xev-return-levels-step-5)=
### Step 5: A level for a building

Uses [Step 1](#xev-return-levels-step-1) and [Step 4](#xev-return-levels-step-4).

"Once in 100 years" is an odd way to talk to somebody who builds a substation. They know two other things: how long it has to stand, $L$ years, and which chance $p$ to be passed in that time they can live with. The two make a return period:

$$
T = \frac{1}{1 - (1 - p)^{1/L}} \approx \frac{L}{p}
$$ (xev-return-levels-eq-life)

The second form is good enough for small $p$. For 50 years and 10 % it's 475 years, a number that you may know from the maps of earthquake hazard. This is where it comes from. **So if something has to stand for 50 years, the 100-year level isn't the careful choice.** It gets passed in that time with a chance of 39 %.

Now the uncertainty. You can only build to *one* number, so what do you do with a range? Ask for the level $z$ that's passed in $L$ years with chance $p$, *averaged over all the laws in the posterior*:

$$
\mathbb{E}_{\boldsymbol{\theta}} \left[ 1 - F(z \mid \boldsymbol{\theta})^L \right] = p
$$ (xev-return-levels-eq-predictive)

This is the predictive level. Not knowing the law is one more way to be surprised, and here it's counted like the weather's own chance.

::::{figure}
:label: fig-xev-return-levels-design

:::{anywidget} figures/return_levels.mjs
:css: figures/start.css

{
  "figure": "design",
  "alt": "The level to design for against the years it has to stand, for an accepted chance of 10 percent. The median goes from 44.7 degrees for one year to 47.7 for a hundred, with 90 percent bars. The predictive level lies a bit above the median, 0.5 degrees at 50 years, and further above when the accepted chance is smaller"
}
:::

Choose how long it has to stand and the chance that you accept. Blue is the level with its range, orange is the one number with the doubt inside.
::::

| It stands for | Accepted chance | Return period | Level | One number |
|--:|--:|--:|--:|--:|
| 1 year | 1 % | 100 years | 46.6 °C (45.9 to 48.1) | 46.8 °C |
| 30 years | 10 % | 285 years | 47.2 °C (46.3 to 49.3) | 47.6 °C |
| 50 years | 10 % | 475 years | 47.4 °C (46.4 to 49.8) | 47.9 °C |
| 50 years | 1 % | 4,975 years | 48.2 °C (46.9 to 51.9) | 50.3 °C |
| 100 years | 1 % | 9,950 years | 48.4 °C (46.9 to 52.4) | 51.1 °C |

Look at the last column. For a modest wish the doubt costs 0.2 to 0.5 °C. For 1 % in 100 years it costs nearly 3 °C, because then the few laws in the posterior with a high curve decide everything. **The rarer the thing you want to be safe from, the more you pay for not knowing the law, and the less for the weather.**

:::{aside}
**Rootzén and Katz** proposed to talk about a design life level instead of a return level [@rootzen2013]. The main reason was a climate that changes: "once in 100 years" has no meaning if no two years have the same law, but "10 % between 2030 and 2080" still does. We'll need that in [8.5](#xev-moving-levels).
:::

:::{dropdown} Code: a level for 50 years

```python
years, chance = 50, 0.10
period = 1 / (1 - (1 - chance) ** (1 / years))
low, middle, high = np.quantile(gev_return_level(period, *draws), [0.05, 0.5, 0.95])


def passed(z):
    stays = 1 - gev_survival(z, *draws)
    return float((1 - stays**years).mean())


print(f"{period:.0f} years: {middle:.1f} °C ({low:.1f} to {high:.1f}), with the doubt inside {brentq(lambda z: passed(z) - chance, 40, 70):.1f} °C")
print(f"the 100-year level is passed within {years} years with a chance of {1 - 0.99**years:.0%}")
```

The last digit of the predictive level moves with the seed. The table comes from a fine grid instead of 4,000 draws.
:::

(xev-return-levels-test)=
## Does it hold?

### Which range holds the truth?

For Seville we can't know. So we make records from two laws whose 100-year level we do know: one like Seville's heat ($\xi = -0.22$) and one like València's rain ($\xi = 0.18$). We take 400 records each, of 30 and of 72 years, and ask three methods for a 90 % range. A good one misses 5 % on each side.

::::{figure}
:label: fig-xev-return-levels-misses

:::{anywidget} figures/return_levels.mjs
:css: figures/start.css

{
  "figure": "misses",
  "alt": "Bars for the share of records whose range is too low, to the right, and too high, to the left, with dashed lines at 5 percent. The delta method is too low in 16 to 23 percent of the records and never too high. The profile is too low in 8 to 10 percent and too high in 3 to 6. For heat the posterior is too high in 10 percent and too low in 0 to 2. For rain it is too low in 7 to 8 percent and too high in 2 to 3"
}
:::

Where the ranges miss the true level. Strong colours are too low, pale ones too high.
::::

| Made-up records | Method | Too low | Too high | Holds the truth |
|---|---|--:|--:|--:|
| heat, 72 years | delta method | 18 % | 0 % | 83 % |
| | profile | 9 % | 5 % | 86 % |
| | posterior | 2 % | 10 % | 88 % |
| rain, 72 years | delta method | 16 % | 0 % | 84 % |
| | profile | 8 % | 5 % | 87 % |
| | posterior | 8 % | 3 % | 89 % |

83 % instead of 90 % doesn't sound bad. But look at *where* the delta method misses. In 1,600 records it was never too high, not once. **Every miss is a level that's really higher than the range said.** For a dam that's the only miss that matters. If you use its upper end as a 95 % promise, it's kept in 82 to 84 % of the records with 72 years, and in 77 to 83 % with 30.

The profile is much better on both sides, and still a bit low. The posterior is the closest to 90 % overall, and its misses depend on the prior. The prior sits at $\xi = 0$. Heat has a shape below it, so the range is rather too high. Rain is above it, so it's rather too low. For rain a better prior helps, as we saw in [4.3](#xev-frechet-step-5).

### Does the level keep its promise?

A second test, and a harsher one. Somebody builds to your "100-year level". How often does a year really pass it? It should be 1 % per year. Averaged over the 400 records:

| They build to | Heat, 30 years | Heat, 72 years | Rain, 30 years | Rain, 72 years |
|---|--:|--:|--:|--:|
| the most likely level | 2.5 % | 1.6 % | 2.1 % | 1.4 % |
| the posterior's median | 0.8 % | 1.0 % | 2.0 % | 1.5 % |
| the predictive level | 0.3 % | 0.7 % | 1.4 % | 1.3 % |
| the posterior's upper end | 0.01 % | 0.1 % | 0.4 % | 0.4 % |

**With 30 years of data, the most likely "100-year level" is really a 40-year level**, when you average over everybody who builds with it. Nobody made an error. A level that's too low by one degree adds more risk than one that's too high by a degree takes away, so the average comes out above 1 %. The predictive level is made to correct this. It does so exactly when the truth looks like your prior. Here it goes a bit too far for heat, and not far enough for rain.

(xev-return-levels-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-return-levels-a1), years that are alike | the climate warms | the two halves of the record give different levels | a level for given years, not for ever ([chapter 8](#xev-ch8)) |
| [A1](#xev-return-levels-a1), one law | two kinds of storm in one record | a kink in the return-level plot | a law for each kind |
| the likelihood looks like a parabola | short records, long return periods, always for extremes | the delta method's lower end is below what you've seen | profile or posterior |
| $\xi > -0.5$ | very few years | a Hessian that can't be inverted, or no error bar at all | the posterior ([4.4](#xev-weibull-step-5)) |

And none of these ranges knows whether the GEV itself is right. They say how well you know *this* law, and not whether it's the law.

(xev-return-levels-which)=
## Which one to use

| You want | Take |
|---|---|
| a quick look, or thousands of grid cells | the delta method, for return periods well inside the record |
| a range without a prior | the profile likelihood |
| a range with everything you know | the posterior |
| to use a bootstrap | fine for a mean, not a good choice for a rare level |
| one number to build to | the predictive level for the lifetime and the chance |
| to say how rare last week was | its return period, with the range, or better not at all |

If you remember one thing: **the upper side of a return level is always less certain than the lower side, and an error bar that looks the same on both sides is hiding it.**

That's the end of the chapter. All of this used one number per year. Next we keep everything above a line, and that has a law of its own: [exceedances and the GPD](#xev-ch5).

(xev-return-levels-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_T$ | return level for the period $T$ | $\mathbb{R}$ | °C |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $r$ | $-\log(1 - 1/T)$, close to $1/T$ | $\mathbb{R}_{>0}$ | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $\boldsymbol{\theta}$ | the three together | $\mathbb{R}^3$ | |
| $\hat{\boldsymbol{\theta}}$, $\hat y_T$ | the most likely ones | $\mathbb{R}^3$, $\mathbb{R}$ | |
| $\ell$, $\ell_{\text{p}}$ | log-likelihood, and its profile over the level | $\mathbb{R}$ | nats |
| $\boldsymbol{\Sigma}$ | covariance of $\hat{\boldsymbol{\theta}}$ | $\mathbb{R}^{3 \times 3}$ | |
| $\mathbf{g}$ | gradient of the level | $\mathbb{R}^3$ | |
| $z$ | a level that we try | $\mathbb{R}$ | °C |
| $F$ | probability that a year stays below a level | $[0, 1]$ | — |
| $L$, $p$ | lifetime, and the chance to be passed in it | $\mathbb{N}$, $(0, 1)$ | years, — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-three-tails/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-three-tails). Source of the days: NOAA [@menne2012].
