---
title: "4.1 · The GEV: location, scale, shape, three types"
subtitle: "Extremes and events · the limit laws"
short_title: "4.1 The GEV and its three types"
description: "Why do the maxima of anything follow the same formula? Because a law for winners has to survive being asked for the winner of winners. We test that on Seville's hottest days, read the three numbers of the GEV as a height, a slope and a bend, and ask how many years a record needs before it knows which of the three types it is."
label: "xev-three-types"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "Gumbel", "Fréchet", "Weibull", "max-stability", "shape parameter", "block maxima", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

In [1.1](#xev-hottest-day) we wrote down a formula for the hottest day of the year in Seville, fitted it, and moved on. Here we open it. Where does it come from, and what do its three numbers mean? The answer to the first question is short: the hottest day of two years is also a maximum, so the law must work for it too, and only one family of laws can do that. We check it on Seville, and it works for blocks of two, three and four years without fitting anything again. Then we draw the law on an axis where the three numbers are a height, a slope and a bend. The sign of the bend gives the three types: Weibull, Gumbel and Fréchet. It moves Seville's 100-year level by almost 3 °C, and we end with how many years you need to know it.

+++

(xev-three-types-problem)=
## The problem

Textbooks have three laws for maxima, with three names, and software has a fourth that contains them all. If you've ever fitted a spectrum to waves, you know this situation: JONSWAP or Pierson–Moskowitz? You can try both and take the better one. For maxima this doesn't work so well, because the laws agree where you have data and differ where you don't. **So what are the three laws, why only three, and which one is Seville's?**

### Running example: Winners of winners

We use the hottest day of each year at Seville airport again, from 1951 to 2022, as in [1.1](#xev-hottest-day). But now we also ask for the hottest day of every two years, or three, or four.

::::{figure}
:label: fig-xev-three-types-record

:::{anywidget} figures/three_types.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1951 to 2022: every day in grey, between 4 and 46.6 degrees, and the hottest day of each year as a dark dot on top. With longer blocks only the hottest day of each block stays dark, and the other yearly maxima become open circles"
}
:::

Every day in grey, and the largest of each block in black. Make the blocks longer: the open circles are the yearly winners that lost against another year. Point at a block to read it.
::::

With blocks of one year we have 72 maxima, with an average of 42.4 °C. With blocks of four years 18 are left, and they sit higher. Same thermometer, same summers, another set of maxima. Keep this in mind, it's the key to everything below.

(xev-three-types-idea)=
## The idea

**ELI5: the school, the city, the country.** Each school has a fastest runner. The fastest runner of the city is the fastest of these. And the fastest of the country is the fastest of the city winners. If there's a rule for how fast winners are, it has to be the same kind of rule at each step, because a winner of winners is just a winner. Very few rules can do this. In fact it's one formula, with one number that decides what happens at the very top: the times get closer and closer to a limit, they keep improving at a steady pace, or now and then somebody comes who breaks everything.

:::{prf:algorithm} Meet a GEV
:label: xev-three-types-alg

**Input:** the maximum of each block of a record.

1. Ask where maxima come from: many values, and the largest of them ([Step 1](#xev-three-types-step-1)).
2. Ask for the maximum of several blocks. The law may only move and stretch ([Step 2](#xev-three-types-step-2)).
3. Draw the maxima against $-\log(-\log F)$ and read the height, the slope and the bend ([Step 3](#xev-three-types-step-3)).
4. The sign of the bend is the type ([Step 4](#xev-three-types-step-4)).
5. Ask how sure the record is about that sign ([Step 5](#xev-three-types-step-5)).

**Output:** location, scale and shape, and how much you know about the type.
:::

(xev-three-types-model)=
## The law, piece by piece

(xev-three-types-step-1)=
### Step 1: The largest of many

:::{prf:assumption} Many values, one law
:label: xev-three-types-a1
:enumerator: A1

A block has $n$ values. They are independent, and each stays below $x$ with probability $P(x)$.
:::

The largest value stays below $x$ when all of them do. So its law is

$$
\Pr(\max \le x) = P(x)^n
$$ (xev-three-types-eq-power)

That's exact, and it doesn't help much. We don't know $P$ well at its upper end, and a small error there is raised to the power 365. So we do what everybody does with a sum of many values: let $n$ grow, and look at what's left. A sum moves away and spreads out, and we subtract its mean and divide by its standard deviation. For the maximum we also move and scale, with some $b_n$ and $a_n$:

::::{figure}
:label: fig-xev-three-types-parents

:::{anywidget} figures/three_types.mjs
:css: figures/start.css

{
  "figure": "parents",
  "alt": "The density of the largest of n values as a grey area, moved and scaled, and the limit law as a line. With a slider n goes from 1 to 10,000. For the exponential law the two agree from about ten values on. For the normal law a small gap stays even at 10,000. The law with an end leads to a curve that stops at 1, the power law to one with a long tail to the right"
}
:::

The largest of $n$ values from four laws, and where it goes. Move the slider slowly, and try all four.
::::

Start with one value, and each law looks like itself. With ten values most of that is gone. The four laws go to three different places, and what decides is only their upper end:

| The values have | Example | Their maxima go to |
|---|---|---|
| an end that they can't pass | uniform | Weibull |
| a tail that falls like an exponential, or faster | exponential, gamma, normal | Gumbel |
| a tail that falls like a power | Pareto, Student-t | Fréchet |

How fast does it go? We can measure the largest gap between the exact probability $P(x)^n$ and the limit:

| Values in a block | uniform | exponential | power law | normal |
|--:|--:|--:|--:|--:|
| 1 | 0.264 | 0.111 | 0.102 | 0.075 |
| 10 | 0.046 | 0.007 | 0.006 | 0.043 |
| 100 | 0.005 | 0.001 | 0.001 | 0.026 |
| 365 | 0.001 | 0.000 | 0.000 | 0.021 |
| 10,000 | 0.000 | 0.000 | 0.000 | 0.014 |

**Look at the normal law.** It's the most famous one, and it's the slowest by far [@hall1979]. A block of 10,000 normal values is less close to its limit than a block of 100 exponential ones. So "in the limit it's a Gumbel" doesn't mean that a Gumbel is good for you. [4.2](#xev-gumbel) comes back to this.

:::{aside}
**But days aren't independent.** The hot days of one week belong together. The limit survives this, as long as days that are far apart don't know of each other [@leadbetter1974]. It's as if the block had fewer values. The location and the scale change, and the shape doesn't.
:::

(xev-three-types-step-2)=
### Step 2: A winner of winners is a winner

Uses [Step 1](#xev-three-types-step-1).

Now the argument from the beginning. Let $F$ be the limit law for the maximum of a year. The hottest day of $k$ years stays below $y$ with probability $F(y)^k$. But that's also the maximum of a long block, only longer. So it needs a law of the same form, up to a move and a stretch:

$$
F(y)^k = F\left( \frac{y - b_k}{a_k} \right).
$$ (xev-three-types-eq-stable)

This is called **max-stability**, and it's a hard condition. Try it with a normal law: the maximum of two normal numbers isn't normal. All the laws that pass are in one formula, first written like this by Jenkinson for yearly maxima of weather records [@jenkinson1955], after @fisher1928 and @gnedenko1943 had found the three pieces:

:::{important} The generalised extreme-value distribution
$$
F(y) = \exp\left\{ - \left[ 1 + \xi \, \frac{y - \mu}{\sigma} \right]^{-1/\xi} \right\}
$$ (xev-three-types-eq-gev)

where the bracket is positive. For $\xi = 0$ it's $F(y) = \exp\{ -e^{-(y - \mu)/\sigma} \}$.
:::

Put {eq}`xev-three-types-eq-gev` into {eq}`xev-three-types-eq-stable`, and you get what $k$ years do to the three numbers:

$$
\begin{aligned}
\mu_k &= \mu + \sigma \, \frac{k^\xi - 1}{\xi} \\
\sigma_k &= \sigma \, k^\xi \\
\xi_k &= \xi
\end{aligned}
$$ (xev-three-types-eq-longer)

**The shape doesn't change.** That's why it's the interesting one. The location and the scale depend on how you cut the record. The shape belongs to the climate of Seville.

We can test this, because it's a prediction. Take the posterior of the yearly law, move it with {eq}`xev-three-types-eq-longer`, and compare it with the maxima of longer blocks. Nothing is fitted again:

::::{figure}
:label: fig-xev-three-types-stable

:::{anywidget} figures/three_types.mjs
:css: figures/start.css

{
  "figure": "stable",
  "alt": "Return levels of the hottest day of a block. For blocks of 2, 3 and 4 years the curve predicted from the yearly law goes through the maxima of the blocks, above the dashed curve of one year"
}
:::

The hottest day of longer blocks, and what the yearly law says about it. The dashed line is the yearly law itself.
::::

| Block | Maxima | $\mu_k$ predicted | $\mu_k$ fitted alone | $\sigma_k$ predicted | $\sigma_k$ fitted alone |
|---|--:|--:|--:|--:|--:|
| 1 year | 72 | | 41.7 °C | | 1.7 °C |
| 2 years | 36 | 42.8 °C | 42.7 °C | 1.4 °C | 1.5 °C |
| 3 years | 24 | 43.4 °C | 43.3 °C | 1.3 °C | 1.2 °C |
| 4 years | 18 | 43.8 °C | 43.5 °C | 1.2 °C | 1.3 °C |

The numbers agree within a few tenths, and all of them are inside their ranges. So for the heat of Seville a year is long enough: a block four times as long tells the same story. If it didn't, that would be a sign that the limit is still far away.

:::{dropdown} Code: longer blocks

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import (
    FrechetType2GEVD,
    GeneralizedExtremeValueDistribution,
    GumbelType1GEVD,
    WeibullType3GEVD,
)
from pyrox_xtreme.primitives import gev_cdf, gev_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip


def model(y):
    location = numpyro.sample("location", dist.Normal(40.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


def draw(y):
    start = init_to_value(values={"location": y.mean(), "scale": y.std(), "shape": 0.0})
    run = MCMC(NUTS(model, target_accept_prob=0.95, init_strategy=start), num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y)
    return run.get_samples()


year = draw(y)
mu, sigma, xi = (year[k] for k in ("location", "scale", "shape"))
for k in (2, 3, 4):
    blocks = y[: len(y) // k * k].reshape(-1, k).max(1)
    alone = draw(blocks)
    says = [mu + sigma * (k**xi - 1) / xi, sigma * k**xi]
    print(f"{k} years: predicted {jnp.median(says[0]):.1f} and {jnp.median(says[1]):.1f} °C, "
          f"fitted alone {jnp.median(alone['location']):.1f} and {jnp.median(alone['scale']):.1f} °C")
```
:::

:::{dropdown} Which law ends up in which type?

You can tell from the tail alone [@gnedenko1943]. Let $S(y)$ be the chance that a single day passes $y$, and compare the chance a bit further out with the chance here:

| Type | What the tail does | In a formula, for each $c > 0$ | Laws that do it |
|---|---|---|---|
| Fréchet, $\xi > 0$ | go $c$ times as far, and the chance falls by the same factor, however far out you are | $S(cy)\, /\, S(y) \to c^{-1/\xi}$ as $y \to \infty$ | Pareto, Student $t$ |
| Weibull, $\xi < 0$ | the same, but measured backwards from an end $y_\text{end}$ | $S(y_\text{end} - ch)\, /\, S(y_\text{end} - h) \to c^{-1/\xi}$ as $h \to 0$ | uniform, beta |
| Gumbel, $\xi = 0$ | a step of the right size $a(y)$ always costs the same factor | $S(y + c\, a(y))\, /\, S(y) \to \mathrm{e}^{-c}$ as $y$ goes to the end | normal, log-normal, exponential, gamma |

Take the uniform law between 0 and 1. The chance to be within $h$ of the end is $h$, so the ratio is $c$, and $-1/\xi = 1$ gives $\xi = -1$, the same as in the table of [5.1](#xev-gpd-step-5).

There are laws that do none of the three, for example a count that follows a Poisson law. Its maxima jump from one whole number to the next, and no scaling makes that smooth.
:::

(xev-three-types-step-3)=
### Step 3: A height, a slope and a bend

Uses [Step 2](#xev-three-types-step-2).

What do $\mu$, $\sigma$ and $\xi$ mean? The formula doesn't show it. But there's an axis on which you can see all three. Solve {eq}`xev-three-types-eq-gev` for $y$, and write $x = -\log(-\log F)$ for the probability:

$$
y(x) = \mu + \sigma \, \frac{e^{\xi x} - 1}{\xi}
$$ (xev-three-types-eq-paper)

Now look at $x = 0$. There $y = \mu$, the slope is $\sigma$, and the bend is $\sigma \xi$. That's all there is to it: **the location is a height, the scale is a slope, and the shape says how the line bends.**

::::{figure}
:label: fig-xev-three-types-dials

:::{anywidget} figures/three_types.mjs
:css: figures/start.css

{
  "figure": "dials",
  "alt": "The 72 yearly maxima against their return period, and the curve of a GEV with three sliders. At a mark on the left the curve has the height of the location and the slope of the scale. With a negative shape it bends down towards a ceiling, with zero it is a straight line, with a positive shape it bends up"
}
:::

The years of Seville on that axis. Move one dial at a time: the first lifts the curve, the second turns it, the third bends it.
::::

The axis is written in return periods, since they're easier to read. For more than ten years or so it's nearly the logarithm of the return period.

Two mistakes are easy to make here:

- **$\mu$ isn't the mean.** It's the value that a year stays below with probability $e^{-1} = 37$ %, whatever the shape is. So 63 % of the years should be hotter than 41.7 °C. In Seville it's 47 of 72, and the law expects 46.
- **$\sigma$ isn't the standard deviation.** With this fit the mean is 42.4 °C and the standard deviation 1.74 °C, against $\mu = 41.7$ °C and $\sigma = 1.67$ °C. Here they're close. For a heavy tail they aren't, and the standard deviation can even be infinite ([4.3](#xev-frechet)).

(xev-three-types-step-4)=
### Step 4: Three types

Uses [Step 3](#xev-three-types-step-3).

Follow the curve to the right, to rarer and rarer years. It can do three things:

| | Weibull | Gumbel | Fréchet |
|---|---|---|---|
| shape | $\xi < 0$ | $\xi = 0$ | $\xi > 0$ |
| the curve | flattens | goes straight | bends up |
| largest value | $\mu - \sigma / \xi$ | none | none |
| smallest value | none | none | $\mu - \sigma / \xi$ |
| ten times rarer costs | less each time | the same each time, $2.3 \, \sigma$ | more each time |
| often seen in | heat | air pressure | rain, floods, losses |

In pyrox-xtreme each type is a law of its own, with the sign of $\xi$ built in: `WeibullType3GEVD`, `GumbelType1GEVD` and `FrechetType2GEVD`. The general one is `GeneralizedExtremeValueDistribution`, and it's smooth through $\xi = 0$, so a sampler can walk from one type to the next.

:::{warning} Two signs, two Weibulls
SciPy's `genextreme` writes the shape with the opposite sign: its `c` is $-\xi$. And the Weibull law of wind speeds is for *minima*, with an end on the left. Ours is the mirror image, with an end on the right.
:::

(xev-three-types-step-5)=
### Step 5: Which one is Seville?

Uses [Step 4](#xev-three-types-step-4).

Let's fit each type alone, by maximum likelihood, and see which one explains the 72 years best:

::::{figure}
:label: fig-xev-three-types-types

:::{anywidget} figures/three_types.mjs
:css: figures/start.css

{
  "figure": "types",
  "alt": "Return levels of the best law of each type. Up to about five years the Weibull and the Gumbel lie on each other and on the data. Beyond, the Gumbel goes on in a straight line to 49 degrees at 100 years, and the Weibull flattens at 46.2"
}
:::

The best Weibull and the best Gumbel for the same 72 years. Point at a return period to read both.
::::

| Type | Best shape | Log-likelihood | Once in 100 years |
|---|--:|--:|--:|
| Weibull | −0.26 | −139.5 | 46.2 °C |
| Gumbel | 0 | −143.7 | 49.0 °C |
| Fréchet | 0 | −143.7 | 49.0 °C |

The Fréchet row isn't a typo. The data want a negative shape, the Fréchet isn't allowed to have one, so it goes as far as it can and becomes the Gumbel.

The Weibull is better by 4.2 nats, so the 72 years are 67 times as probable under it. It paid for that with one more parameter. In the figure you see where the gain comes from: up to a return period of five years the two agree to 0.1 °C, and then the hottest years stay below the straight line. **The price of the wrong type is 2.7 °C at a hundred years**, and the ordinary years don't show it.

You don't have to choose a type, though. Fit the general law, and let the posterior say how much it knows. With the priors of [1.1](#xev-hottest-day-a3) the shape is −0.21 (−0.33 to −0.08), and 99.2 % of the posterior has a ceiling.

:::{aside}
**Why not 46.6 °C and −0.22, as in [1.1](#xev-hottest-day)?** The table here is maximum likelihood, without a prior. The prior of 1.1 pulls the shape a bit towards zero, and that lifts the level. The posterior on this page comes from a fine grid and not from chains, so a last digit can differ.
:::

:::{dropdown} Code: the best law of each type

```python
from scipy.optimize import minimize

TYPES = {
    "Weibull": lambda m, s, x: WeibullType3GEVD(m, s, -jnp.exp(x)),
    "Gumbel": lambda m, s, x: GumbelType1GEVD(m, s),
    "Fréchet": lambda m, s, x: FrechetType2GEVD(m, s, jnp.exp(x)),
}
for name, law in TYPES.items():
    loss = lambda v: float(np.nan_to_num(-law(v[0], jnp.exp(v[1]), v[2]).log_prob(y).sum(), nan=1e10, posinf=1e10))
    best = minimize(loss, [41.6, 0.4, -2.3], method="Nelder-Mead", options={"maxiter": 4000})
    m, s, x = best.x
    print(f"{name}: log-likelihood {-best.fun:.1f}, once in 100 years {law(m, jnp.exp(s), x).return_level(100.0):.1f} °C")

print(f"{(xi < 0).mean():.1%} of the posterior has a ceiling")
```
:::

(xev-three-types-test)=
## Does it hold?

### How long until a record knows its type?

Seville knows it. Was that luck? We make records from three laws. One has the shape of Seville's heat, $\xi = -0.22$, one is a Gumbel, and one has the shape of [Valencia's rain](#xev-normal-tail), $\xi = 0.18$. Then we fit the general law to each record, and call the type known when 95 % of the posterior is on one side of zero.

::::{figure}
:label: fig-xev-three-types-signs

:::{anywidget} figures/three_types.mjs
:css: figures/start.css

{
  "figure": "signs",
  "alt": "Three histograms of the estimated shape, for records from a law with shape minus 0.22, zero and 0.18. With 15 years all three lie over each other around zero. With 150 years they are apart"
}
:::

The estimated shape of 200 made-up records from each law. Start at 15 years and make the record longer.
::::

| Years | Ceiling known, if there is one | Heavy tail known, if there is one | A Gumbel, called something else |
|--:|--:|--:|--:|
| 15 | 3 % | 7 % | 2 % |
| 30 | 18 % | 28 % | 4 % |
| 50 | 53 % | 53 % | 7 % |
| 72 | 67 % | 69 % | 8 % |
| 150 | 96 % | 96 % | 13 % |

With 15 years, all three laws give about the same picture: a shape near zero. That's the prior speaking, because the data have nothing to say. **With 30 years, a common length for a station, you'd know the type in one record out of five or so.** With 72 it's two out of three. So Seville was a bit lucky, and most satellite records are hopeless for this.

You never see a wrong sign with confidence, though. In none of the 1,000 records with a ceiling does the fit claim a heavy tail, or the other way round. A short record doesn't lie. It says "I don't know", if you let it, and you do that by keeping $\xi$ free.

(xev-three-types-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-three-types-a1), many values | only a few days of the block matter | longer blocks don't follow {eq}`xev-three-types-eq-longer` | longer blocks |
| [A1](#xev-three-types-a1), one law | summer and winter, or two kinds of storm in one block | the points on the axis have a kink, not a bend | a law for each kind |
| [A1](#xev-three-types-a1), independent | a memory of months or years, as in lakes and rivers | neighbouring blocks have similar maxima | longer blocks, or cut the year where nothing happens ([2.3](#xev-minima)) |
| there is a limit | small counts, such as the most storms in a week | the maximum jumps between two whole numbers | a law for counts, or many more events in each block |
| nothing changes | the climate warms | later points sit higher | a trend in $\mu$ ([chapter 8](#xev-ch8)) |

(xev-three-types-which)=
## Which one to use

| You have | Take |
|---|---|
| maxima, and no strong reason for a type | the general GEV, with a prior on $\xi$. Nearly always this |
| a physical reason for an end, and few data | the Weibull ([4.4](#xev-weibull)) |
| a variable that is known for heavy tails | the general GEV with a prior on the positive side, or the Fréchet ([4.3](#xev-frechet)) |
| a very short record, or a rule that asks for it | the Gumbel, and say what it assumes ([4.2](#xev-gumbel)) |
| maxima of another block length | the same law, moved with {eq}`xev-three-types-eq-longer` |

If you remember one thing: **height, slope, bend. The data show you the first two, and the third decides what happens beyond them.**

The next three pages take one type each, and the first one is [the straight line](#xev-gumbel).

(xev-three-types-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y$ | hottest day of a block | $\mathbb{R}$ | °C |
| $P$ | probability that one value stays below $x$ | $[0, 1]$ | — |
| $n$ | values in a block | $\mathbb{N}$ | — |
| $k$ | years in a longer block | 1 to 4 | — |
| $a_n$, $b_n$ | stretch and move of the maximum | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C |
| $F$ | probability that a block stays below $y$ | $[0, 1]$ | — |
| $\mu$, $\sigma$ | location and scale | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C |
| $\xi$ | shape | $\mathbb{R}$ | — |
| $x$ | $-\log(-\log F)$, the axis of the figures | $\mathbb{R}$ | — |

A **nat** is the unit of a difference in log-probability: one nat better means $e \approx 2.7$ times as probable.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-three-tails/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-three-tails). Source of the days: NOAA [@menne2012].
