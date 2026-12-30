---
title: "14.6 · Flows with heavy-tailed bases"
subtitle: "Extremes and events · extremes that happen together"
short_title: "14.6 Heavy-tailed bases"
description: "A normalising flow bends a simple base law until it fits the data. But where the data end, the bending ends too, and the base speaks alone. We put one flow on four bases, let it learn the storms of València, and get four answers to the same question: how much rain in 1,000 years?"
label: "xev-heavy-base"
date: "2026-12-30"
keywords: ["extreme values", "normalising flow", "heavy tails", "base distribution", "rational quadratic spline", "generalised Pareto distribution", "Lipschitz", "tail behaviour", "return level", "ensemble sampler", "València", "Mediterranean", "extreme rainfall", "NumPyro", "pyrox-flows", "pyrox-xtreme"]
abbreviations:
  GHCN: Global Historical Climatology Network
  GPD: generalised Pareto distribution
  GEV: generalised extreme-value distribution
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

A flow that starts from a normal has the tail of a normal, however well it fits. We show it with 20,000 made-up values with a heavy tail: flows on three of four bases stay close to the truth down to 1 in 1,000 (the exponential one leaves earlier), and then each one goes its own way. At 1 in a billion they say anything from 50 to 1,500, and the truth is 1,200. Then we do it with the 270 storms of València from [chapter 5](#xev-gpd). On hidden storms, a flow on a generalised Pareto base is about as good as the plain GPD of 5.1. But for the rain of 1,000 years, one says 335 mm and the other 597 mm. So a heavy-tailed base is needed, and it isn't enough. A flexible body can steal the storms that the tail needs to learn from.

+++

(xev-heavy-base-problem)=
## The problem

In [14.5](#xev-joint-flow) a flow learned how two stations go together, and in the middle of the data it did as well as a formula. But this series is about the edge. What does a flow say about a storm that's larger than all it has seen?

You know this problem from emulators. Train a network on an ocean model with today's forcing, and it's excellent. Ask it about a forcing that it never saw, and it gives you an answer too, just as calmly. That answer comes from how the network is built, and not from the ocean.

For a flow we can say exactly where it comes from.

### Running example: The storms of València

The storms are those of [5.1](#xev-gpd): 270 peaks above 26.5 mm between 1938 and 2025, from AEMET's and NOAA's record of the station [@menne2012]. The largest is 262.6 mm, on 17 November 1956. In 5.1 the excess over the line followed a GPD with a shape of about 0.28. That's a heavy tail: far out, each time a storm gets ten times rarer, its excess nearly doubles.

(xev-heavy-base-idea)=
## The idea

**ELI5: clay on a table.** You get a lump of clay, and you can push it into any shape. But you can only work where your hands reach. Beyond that, the clay stays as it came out of the box. If it came as a short sausage, there's nothing out there. If it came as a long string, there's a string. Your hands are the spline, your reach is where the data end, and the box is the base.

So you have to choose the box before you see the far end. That's the uncomfortable part.

:::{prf:algorithm} A flow for one variable, with a tail that you choose
:label: xev-heavy-base-alg

**Input:** excesses over a line.

1. Choose a base law on the positive numbers ([Step 1](#xev-heavy-base-step-1)).
2. Bend it with a spline that ends somewhere, and stretch it ([Step 2](#xev-heavy-base-step-2)).
3. Sample its numbers, don't take the top ([Step 3](#xev-heavy-base-step-3)).
4. Look beyond the data with more than one base ([Step 4](#xev-heavy-base-step-4)).

**Output:** a density that follows the data where there are any, and return levels with a warning label.
:::

(xev-heavy-base-model)=
## The pieces

(xev-heavy-base-step-1)=
### Step 1: Choose a base

A flow on the positive numbers is $x = g(e)$ with a base value $e > 0$. Here are four bases:

::::{figure}
:label: fig-xev-heavy-base-bases

:::{anywidget} figures/heavy_base.mjs
:css: figures/start.css

{
  "figure": "bases",
  "alt": "The chance that a value of each base passes a height, on a log scale. The half-normal drops like a stone, to 1 in a million at 5. The exponential is a straight line. The lognormal and the generalised Pareto with shape 0.28 stay far above and lie close together up to 20"
}
:::

The vertical axis is a chance, with a factor of 1,000 between two lines. Move along.
::::

A value above 5 comes less than once in a million times with the half-normal base, and once in 23 with the Pareto one. You can't bend one into the other with a gentle push. And that's a theorem: if the map $g$ has a slope that never gets larger than some number, a light-tailed base stays light-tailed [@jaini2020]. All common spline flows have such a slope, because outside of their interval they're a straight line.

:::{prf:assumption} The tail is the base's
:label: xev-heavy-base-a1
:enumerator: A1

Beyond the end of the spline, the excess is a stretched value of the base, and nothing else.
:::

The Pareto base has one number that the others don't: its shape $\xi$. So this flow can learn from the data how heavy its tail is. And at $\xi = 0$ it's the exponential one.

(xev-heavy-base-step-2)=
### Step 2: Bend the body, leave the tail

Uses [Step 1](#xev-heavy-base-step-1).

$$
x = \sigma \cdot s(e), \qquad s(e) = e \ \text{ for } e > c
$$ (xev-heavy-base-eq-flow)

$s$ is a rising rational quadratic spline between 0 and $c = 4$ [@durkan2019], and $\sigma$ a scale in mm. We fix the slope of the spline at its end to 1, so body and tail meet without a kink. The place where the tail begins, $\sigma c$, is learned with the rest.

If that sounds familiar: it's a **threshold**. We thought that we'd got rid of it in 5.1, by choosing a line. The flow brings a second one with it, hidden in $\sigma$.

First a test where we know the truth. We draw 20,000 values from a GPD with $\xi = 0.28$, and fit the same spline on each base:

::::{figure}
:label: fig-xev-heavy-base-beyond

:::{anywidget} figures/heavy_base.mjs
:css: figures/start.css

{
  "figure": "beyondData",
  "alt": "The value that is passed by 1 in so many, for the truth and four flows, on log scales. All five lie on top of each other down to about 1 in 1000, except the exponential one which leaves earlier. In the shaded part beyond 20,000 values the exponential and the half-normal go flat, the lognormal bends down, and only the Pareto one runs beside the truth"
}
:::

The shaded part is beyond the 20,000 values. Move into it.
::::

| Passed by 1 value in … | Truth | Half-normal | Exponential | Lognormal | Pareto |
|---|--:|--:|--:|--:|--:|
| 100 | 9.4 | 9.8 | 11.2 | 9.2 | 9.5 |
| 1,000 | 21.1 | 21.8 | 16.7 | 19.7 | 22.0 |
| 10,000 | 44 | 78 | 22.3 | 37 | 47 |
| a million | 167 | 146 | 33 | 104 | 191 |
| a billion | 1,179 | 182 | 50 | 361 | 1,494 |

On the density of the 20,000 values, three of the four are within 0.002 nats a value of each other, and the exponential is 0.007 behind. You'd look at a histogram and be happy with all of them. And only one of them has any idea about 1 in a billion.

Look at the half-normal curve just before the shaded part: it jumps. The base hardly ever goes above 4, and the values go up to 119.5. So the flow stretches the last bit of its spline enormously, until its end sits at 119.5, on the largest value. It fits, but it isn't a law of nature. It's a flow at the end of its reach. That it's near the truth at 1 in a million is luck.

(xev-heavy-base-step-3)=
### Step 3: Sample, don't take the top

Uses [Step 2](#xev-heavy-base-step-2).

The most likely flow has played a trick there: it put the end of its spline exactly on the largest value. Then nothing lies in the tail, and the tail costs nothing. It's the same kind of trap as in [12.2](#xev-pooling), where the top was in the wrong place.

So we give all numbers a prior and sample. The bends of the spline get a standard normal (zero is the straight line), and $\sigma$ and $\xi$ get the priors of chapter 5. NUTS doesn't like a spline: whenever a storm crosses a knot, the slope of the density jumps. We take an ensemble sampler, 100 walkers that move along the lines between each other and need no slope at all [@goodman2010]. NumPyro has it as `AIES`. If you've fitted an orbit or a spectrum with *emcee*, it's that one.

:::{dropdown} Code: one spline on two bases

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import paramax
from flowjax.bijections import Chain, RationalQuadraticSpline, Scale
from flowjax.distributions import Transformed
from jax.flatten_util import ravel_pytree
from pyrox_flows import NumpyroBase
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from scipy.optimize import minimize
from scipy.stats import genpareto

jax.config.update("jax_enable_x64", True)

truth = genpareto(0.28, scale=1.0)
y = jnp.asarray(truth.rvs(20_000, random_state=np.random.default_rng(0)))

BASES = {
    "half-normal": lambda shape: dist.HalfNormal(1.0),
    "generalised Pareto": lambda shape: GeneralizedParetoDistribution(scale=1.0, concentration=shape),
}

# a spline that bends the values between 0 and 4 and leaves larger ones alone, with slope 1 at its end
numbers, rest = eqx.partition(RationalQuadraticSpline(knots=8, interval=(0, 4)), eqx.is_inexact_array)
straight, shaped = ravel_pytree(numbers)


def flow(base, v):
    """excess = scale × spline(base)"""
    spline = paramax.unwrap(eqx.combine(shaped(straight.at[:-1].add(v[2:])), rest))
    return Transformed(NumpyroBase(dist=base(v[1])), Chain([spline, Scale(jnp.exp(v[0]))]))


for name, base in BASES.items():
    loss = jax.jit(jax.value_and_grad(lambda v, base=base: -flow(base, v).log_prob(y).mean()))
    start = np.r_[np.log(1.5), 0.1, np.zeros(len(straight) - 1)]
    v = minimize(lambda v: [np.asarray(o, float) for o in loss(v)], start, jac=True, method="L-BFGS-B").x
    fitted = flow(base, jnp.asarray(v))
    print(f"{name}: {fitted.log_prob(y).mean():.4f} nats a value, the truth {truth.logpdf(y).mean():.4f}")
    for chance in (1e-2, 1e-3, 1e-6):
        top = fitted.bijection.transform(base(v[1]).icdf(jnp.array(1 - chance)))
        print(f"  passed by 1 in {1 / chance:,.0f}: {top:.1f}, the truth {truth.isf(chance):.1f}")
```

Here the values are the 20,000 made-up ones, and that's enough to take the top. `NumpyroBase` turns any NumPyro law into the base of a flowjax flow. The way back is `flow_to_numpyro`, which makes a distribution of the whole flow, for use in a NumPyro model.
:::

(xev-heavy-base-step-4)=
### Step 4: Four answers for València

Uses [Step 3](#xev-heavy-base-step-3).

::::{figure}
:label: fig-xev-heavy-base-valencia

:::{anywidget} figures/heavy_base.mjs
:css: figures/start.css

{
  "figure": "valencia",
  "alt": "Return levels of the storms of Valencia for four bases and for the plain law of tutorial 5.1. Up to 20 years all curves run through the dots. At 1000 years the half-normal says 269 millimetres, the exponential 288, the Pareto 335, the lognormal 567, and the plain law without a flow 597"
}
:::

Pick a base to see its 90 % range. The dashed curve is the law of 5.1, without a flow.
::::

| Rain of a storm's wettest day | 10 years | 100 years | 1,000 years | Ahead of 5.1's law on hidden storms, nats |
|---|--:|--:|--:|--:|
| half-normal base | 140 mm | 208 mm (174 to 270) | 269 mm (215 to 342) | +4.8 (−2.8 to 11.1) |
| exponential base | 139 mm | 213 mm (187 to 250) | 288 mm (251 to 340) | +0.9 (−3.4 to 5.1) |
| lognormal base | 140 mm | 298 mm (270 to 330) | 567 mm (511 to 632) | +8.5 (0.2 to 17.3) |
| Pareto base | 139 mm | 233 mm (190 to 304) | 335 mm (248 to 556) | 0.0 (−4.5 to 4.0) |
| **no flow, the GPD of 5.1** | 136 mm | 295 mm (221 to 434) | 597 mm (369 to 1,130) | 0 |

For ten years, everybody agrees within 5 mm. For 1,000 years it's a factor of two.

Now look at the last column. We hid eleven years at a time, as in 5.1, and scored the hidden storms. Can they tell you which base is right? The half-normal does at least as well as the plain GPD, as far as we can tell, though the 110 stations of [12.2](#xev-pooling) say together that rain in Spain has a heavy tail. The lognormal does best, and only just more than chance. And its whole lead comes from the 27 storms below 28 mm, just above the line. For the larger ones it's slightly behind. Most hidden storms are of ordinary size, so they score the *body*. The score says very little about the place where the five laws differ.

(xev-heavy-base-check)=
## Does it hold?

### Why isn't the Pareto base like the plain GPD?

This surprised me. It has the right kind of tail, and if the spline stays straight it *is* the GPD of 5.1. Still its shape comes out at 0.05 ($-0.18$ to 0.25), and not at 0.28 (0.16 to 0.41).

The likely reason is the second threshold. The spline ends at 144 mm (104 to 279), and on average only 9 of the 270 storms lie above. Everything below can be explained by the bends. So $\xi$ learns mostly from nine storms, and otherwise from the prior, which sits at zero. In the plain GPD, all 270 storms work for $\xi$, because the law says that the body and the tail are *one thing*.

That's the bargain of extreme value theory, and it's worth seeing it from this side. The GPD is stiff. It can't follow every wiggle of the body. And because it's stiff, an ordinary storm tells you something about a storm that you've never seen. **Flexibility in the body costs you knowledge about the tail.**

### And if there's more data?

With 20,000 values, the flow on the Pareto base found a shape of 0.30, against a truth of 0.28. So it works, once enough values lie beyond the end of the spline. 270 storms in 88 years just aren't enough. You could try to help it: move the end of the spline inwards, or make the bends smaller with a tighter prior. If you do that all the way, you're back at the GPD.

### How sure is each one?

The lognormal flow gives the narrowest range at 1,000 years, compared with its size: 511 to 632 mm. That isn't knowledge. A lognormal tail has no shape that could be learned from the data, only a scale, and here 27 storms lie beyond the spline to fix that. So the flow can't be unsure about how heavy the tail is. If a range is narrow where there are no data, ask who has decided it.

(xev-heavy-base-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-heavy-base-a1), the tail is the base's | never, it's how this flow is built | four bases, four tails | choose the base for the tail, and say so |
| the spline ends inside the data | few data, many knots | the end sits on the largest value | sample, look at where it ends, count the storms above |
| the score finds the best tail | nearly all hidden values are ordinary | a light tail scores as well as a heavy one | score the largest values by themselves, or trust theory |
| one base for all directions | a flow for many variables, some heavy, some not | all of them get the same tail | a base with a tail per variable |
| NUTS works | a spline with moving knots | tiny steps, chains that don't agree | an ensemble sampler, or smooth bends |

(xev-heavy-base-which)=
## Which one to use

| You want | Take |
|---|---|
| return levels of one variable | the GPD or the GEV, no flow |
| the whole distribution of rain, body and tail, with lots of data | a flow on a Pareto base, and check where its spline ends |
| made-up fields or many variables, with the tail of each one right | the GPD for each variable, and a flow only for how they go together, as in [14.5](#xev-joint-flow) |
| a flow somebody else has trained | first ask for its base |

If you remember one thing: **beyond the data, a flow is its base.** You choose the tail when you choose the base, whether you think about it or not.

And that closes the chapter. We've measured how extremes go together ([14.1](#xev-tail-dependence)), joined stations with a normal ([14.2](#xev-gaussian-copula)) and with the laws of storms ([14.3](#xev-max-stable)), put heat and drought together ([14.4](#xev-hot-and-dry)), and let networks choose. The pattern was the same each time: on ordinary days all models agree, and what they say about the rare ones comes from their shape. So write down which shape you took. [Chapter 15](#xev-homogeneous-poisson) asks something else: not how much, but when.

(xev-heavy-base-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x$ | excess of a storm over the line of 26.5 mm | $\mathbb{R}_{+}$ | mm |
| $e$ | value of the base | $\mathbb{R}_{+}$ | |
| $g$ | the flow, $\mathbb{R}_{+} \to \mathbb{R}_{+}$ | | |
| $s$, $c$ | rational quadratic spline, and where it ends (4) | $\mathbb{R}_{+} \to \mathbb{R}_{+}$, $\mathbb{R}_{+}$ | |
| $\sigma$ | scale | $\mathbb{R}_{+}$ | mm |
| $\xi$ | shape of the Pareto base, above 0 for a heavy tail | $\mathbb{R}$ | |
:::

The data, the fits and the drawing code are in GeoBench, in [`reports/xev-iberia-together/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-together). Source of the records: AEMET, and NOAA, GHCN-Daily.
