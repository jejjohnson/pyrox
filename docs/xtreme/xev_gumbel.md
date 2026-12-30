---
title: "4.2 · Gumbel: the light tail"
subtitle: "Extremes and events · the limit laws"
short_title: "4.2 Gumbel: the light tail"
description: "The Gumbel law is a straight line with two numbers, and you can fit it by hand. Each ten times rarer costs the same. That's why it's in so many handbooks, and in Seville it's 2.5 °C too hot at a hundred years. We look for a month where the line is right, find none, and ask when a wrong law with two numbers still beats a right one with three."
label: "xev-gumbel"
date: "2026-12-30"
keywords: ["extreme values", "Gumbel", "light tail", "return level", "method of moments", "bias and variance", "penultimate approximation", "attribution", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

In [4.1](#xev-three-types) the shape $\xi$ said how the curve of return levels bends, and with $\xi = 0$ it's a straight line. That's the Gumbel law. It has two numbers instead of three, you can fit it with a mean and a standard deviation, and handbooks have used it for eighty years. For the hottest day in Seville it's wrong: 49.1 °C once in a hundred years, where the full law says 46.6 °C. And it doesn't tell you. Its range is *narrower*. So why does anybody use it? Because on a short record a simple wrong law can be closer to the truth than a flexible right one. We measure when.

+++

(xev-gumbel-problem)=
## The problem

You have the yearly maxima of a station and need a 100-year level. The [GEV](#xev-three-types) has three numbers, and the third is hard to learn: with 30 years you know its sign in about one record out of five. So people fix it at zero. It's what you do when you fit a line to twelve points, although the ocean isn't linear: you'd rather have a bit of bias than a wild parabola.

**Is a straight line good enough? And if it isn't, would you notice?**

### Running example: Seville on a straight line

The same 72 yearly maxima as in [1.1](#xev-hottest-day) and [4.1](#xev-three-types), 1951 to 2022. The hottest is 46.6 °C, on a July day in 1995. We know already that the shape is negative there, with a chance of 99 %. That makes Seville a good place to see what the line does when it's wrong.

(xev-gumbel-idea)=
## The idea

**ELI5: the price of rare.** Say you collect cards. A card that only one child in ten has costs two euros. One in a hundred costs four, one in a thousand six. Each time you want something ten times rarer, you pay the same two euros on top. That's a Gumbel world. In a Weibull world each step is cheaper than the last, until there's nothing left to buy. In a Fréchet world each step is more expensive.

:::{prf:algorithm} Use a Gumbel, with your eyes open
:label: xev-gumbel-alg

**Input:** yearly maxima.

1. Fit the two numbers, by hand if you like ([Step 1](#xev-gumbel-step-1)).
2. Read any level: each ten times rarer costs $2.3 \, \sigma$ ([Step 2](#xev-gumbel-step-2)).
3. Ask what a warmer climate does to it ([Step 3](#xev-gumbel-step-3)).
4. Fit the GEV too, and compare ([Step 4](#xev-gumbel-step-4)).
5. Don't lean on "in the limit it's a Gumbel" ([Step 5](#xev-gumbel-step-5)).

**Output:** a level, and whether you can believe it.
:::

(xev-gumbel-model)=
## The line, piece by piece

(xev-gumbel-step-1)=
### Step 1: Two numbers, by hand

:::{prf:assumption} No bend
:label: xev-gumbel-a1
:enumerator: A1

The yearly maxima follow a GEV with $\xi = 0$.
:::

Then the probability that a year stays below $y$ is

$$
F(y) = \exp\left\{ -e^{-(y - \mu)/\sigma} \right\}
$$ (xev-gumbel-eq-law)

and the mean and the standard deviation are simple:

$$
\begin{aligned}
\text{mean} &= \mu + 0.577 \, \sigma \\
\text{std} &= \frac{\pi}{\sqrt{6}} \, \sigma = 1.28 \, \sigma
\end{aligned}
$$ (xev-gumbel-eq-moments)

The 0.577 is Euler's constant $\gamma$. **So you can fit a Gumbel on the back of an envelope:** divide the standard deviation by 1.28 and you have the slope. Take 0.577 slopes off the mean and you have the height. Before computers this mattered a lot, and Gumbel sold his law with exactly this kind of recipe, for floods [@gumbel1941].

There are other ways: draw a line through the ranked maxima, take the most likely law, or put priors on both numbers and get a posterior. Let's do all four:

| How | $\mu$ | $\sigma$ | Once in 100 years |
|---|--:|--:|--:|
| mean and standard deviation | 41.6 °C | 1.33 °C | 47.7 °C |
| a line through the ranked maxima | 41.6 °C | 1.39 °C | 48.0 °C |
| maximum likelihood | 41.6 °C | 1.61 °C | 49.0 °C |
| posterior, with the priors of [1.1](#xev-hottest-day-a3) | 41.6 °C | 1.64 °C | 49.1 °C (48.0 to 50.5) |

Four ways, one law, one record, and more than a degree between them. **That's a warning.** If the maxima really came from a Gumbel, the first and the third would differ this much in only 2 records out of 100. They look at different parts of the data: the standard deviation listens to the hottest years, and the likelihood listens most to the many normal ones. When the data bend, these two don't want the same line.

:::{dropdown} Code: four ways to a line

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution, GumbelType1GEVD
from scipy.stats import gumbel_r

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip


def by_moments(y):
    scale = y.std(ddof=1) * np.sqrt(6) / np.pi
    return y.mean() - np.euler_gamma * scale, scale


def by_line(y):
    rank = np.arange(1, len(y) + 1) / (len(y) + 1)
    slope, height = np.polyfit(-np.log(-np.log(rank)), np.sort(y), 1)
    return height, slope


for name, (loc, scale) in {"moments": by_moments(y), "line": by_line(y), "likelihood": gumbel_r.fit(y)}.items():
    level = GumbelType1GEVD(loc, scale).return_level(100.0)
    print(f"{name}: {loc:.1f} and {scale:.2f} °C, once in 100 years {level:.1f} °C")
```
:::

(xev-gumbel-step-2)=
### Step 2: Ten times rarer, always the same price

Uses [Step 1](#xev-gumbel-step-1).

Turn {eq}`xev-gumbel-eq-law` around. For more than ten years or so, the level that a year passes with probability $1/T$ is

$$
z_T = \mu + \sigma \log T
$$ (xev-gumbel-eq-level)

to within a small rounding. The logarithm of 10 is 2.3, so **each factor of ten in the return period adds $2.3 \, \sigma$**. For Seville that's 3.8 °C, from 10 to 100 years, and again from 100 to 1,000, and again after that. It never ends and it never slows down.

::::{figure}
:label: fig-xev-gumbel-steps

:::{anywidget} figures/gumbel.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "Return levels of the hottest day of the year in Seville. With the Gumbel, a straight line, the two steps from 10 to 100 and from 100 to 1000 years are both about 3.8 degrees high. With the GEV the steps are 1.9 and 1.1 degrees"
}
:::

Two steps, each to something ten times rarer. Switch to the GEV and look at their height.
::::

This gives you a quick test for any number you read. Someone tells you a 10-year and a 100-year level. If they used a Gumbel, you know their 1,000-year level without asking.

(xev-gumbel-step-3)=
### Step 3: One degree more

Uses [Step 2](#xev-gumbel-step-2).

What happens to rare heat when every summer gets one degree warmer? Then $\mu$ goes up by $\delta = 1$ °C and the rest stays. For a Gumbel the answer is a single number:

$$
\frac{\text{how often after}}{\text{how often before}} = e^{\delta / \sigma}
$$ (xev-gumbel-eq-factor)

Here it's 1.8. Every rare level is passed 1.8 times as often: the 20-year heat, the 100-year heat, any of them. Now do the same with the GEV.

::::{figure}
:label: fig-xev-gumbel-warmer

:::{anywidget} figures/gumbel.mjs
:css: figures/start.css

{
  "figure": "warmer",
  "alt": "How many times more often a level is passed after a warming of one degree, against the level from 42 to 50 degrees, on a logarithmic axis. The Gumbel's curve becomes flat at 1.8. The GEV's curve goes up without end as the level comes close to the old ceiling, near 49.5 degrees"
}
:::

How many times more often a level is passed, after some warming. Move the slider, and point at a level.
::::

The curves have nothing in common beyond 45 °C. With a ceiling, one degree more makes 46.6 °C almost four times as frequent, 48 °C about ten times, and just above the old ceiling it makes possible what wasn't. You may have read that a heatwave was "virtually impossible" without climate change. **Statements like that come from a law with $\xi < 0$. A Gumbel can't make them.** So the type isn't a detail when you ask how much of an event is due to warming. We do this properly, with a warming that is in the data, in [chapter 8](#xev-ch8).

(xev-gumbel-step-4)=
### Step 4: Would you notice?

Uses [Step 1](#xev-gumbel-step-1).

In Seville the line is wrong. How could you know, if you only fitted the line? Let's replay the record. After each year we fit both laws again to what was known then:

::::{figure}
:label: fig-xev-gumbel-growing

:::{anywidget} figures/gumbel.mjs
:css: figures/start.css

{
  "figure": "growing",
  "alt": "The 100-year level after each year from 1960 to 2022, with bands. In the first years the GEV's band goes from 44 to 54 degrees and holds the Gumbel's. From about 1980 on the two part: the Gumbel stays near 49 degrees with a band of 2.5 degrees, the GEV near 46.5"
}
:::

The 100-year level with the data up to a given year. Point at a year.
::::

| Years of data | Gumbel | GEV |
|--:|--:|--:|
| 10 | 46.9 °C (44.8 to 50.8) | 46.7 °C (44.4 to 54.4) |
| 30 | 48.9 °C (47.1 to 51.2) | 46.1 °C (45.0 to 49.3) |
| 72 | 49.1 °C (48.0 to 50.5) | 46.6 °C (45.9 to 48.1) |

With ten years the Gumbel does what we hoped: the same answer as the GEV with a range that's much narrower. With thirty years it's already off. And look at its range after 72 years: 48.0 to 50.5 °C, neat and small, and the full law gives the whole of it a chance of about one in twenty. **A range only says how well you know the numbers of your law. It doesn't say that the law is right.** More data make the wrong line more certain.

So the way to notice is to fit the GEV as well, and to look at the points on the axis of [4.1](#xev-three-types-step-3). Do they bend?

#### Is there a month with a straight line?

Maybe the yearly maximum is a bad example. Winter heat could be another story: no dry soil, no Saharan air for weeks. So we take the hottest day of each January, of each February, and so on, and fit each month on its own:

::::{figure}
:label: fig-xev-gumbel-months

:::{anywidget} figures/gumbel.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "The shape of the law of the hottest day of each calendar month, with bars for 90 percent. All twelve are between minus 0.4 and minus 0.16, and all twelve bars are below zero, December only just. Below, the maxima of the chosen month with the line and the curve"
}
:::

The shape of each month, and the data of the month below. Point at a month.
::::

There's none. All twelve shapes are negative, from −0.16 in December to −0.40 in October, and all twelve ranges stay below zero, December's only just. For the May heat the Gumbel says 48.4 °C once in a hundred years. The hottest May day in 72 years had 41.0 °C.

This isn't special to Seville. A shape below zero is what you find for daily heat in most places. So for temperature the Gumbel starts with the wrong guess. For the longest of many waiting times, which are close to exponential, it starts with a good one.

:::{dropdown} Code: both laws, on the first years and on all of them

```python
def model(y, bend=True):
    location = numpyro.sample("location", dist.Normal(40.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    if bend:
        law = GeneralizedExtremeValueDistribution(location, scale, numpyro.sample("shape", dist.Normal(0.0, 0.2)))
    else:
        law = GumbelType1GEVD(location, scale)
    numpyro.deterministic("level", law.return_level(100.0))
    numpyro.sample("y", law, obs=y)


for years in (10, 30, 72):
    for bend in (False, True):
        seen = y[:years]
        start = init_to_value(values={"location": seen.mean(), "scale": seen.std(), "shape": 0.0})
        run = MCMC(NUTS(model, target_accept_prob=0.95, init_strategy=start), num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
        run.run(jax.random.PRNGKey(0), seen, bend)
        low, middle, high = np.quantile(run.get_samples()["level"], [0.05, 0.5, 0.95])
        print(f"{years} years, {'GEV' if bend else 'Gumbel'}: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

(xev-gumbel-step-5)=
### Step 5: "In the limit it's a Gumbel"

Uses [Step 2](#xev-gumbel-step-2).

There's an argument that you'll hear. Daily temperatures are more or less normal, the maximum of many normal values goes to a Gumbel, so the yearly maximum is a Gumbel. The second part is a theorem. But it's a theorem about blocks without end, and [4.1](#xev-three-types-step-1) showed how slowly the normal law gets there. What does it look like on the way?

::::{figure}
:label: fig-xev-gumbel-normal

:::{anywidget} figures/gumbel.mjs
:css: figures/start.css

{
  "figure": "normal",
  "alt": "The exact return levels of the largest of n normal values, with the closest Gumbel, a straight line, and the closest GEV. For 365 values the exact curve bends below the line, and the GEV lies on the exact curve. For 10,000 values the bend is smaller but still visible"
}
:::

The largest of $n$ normal values, exactly, with the closest Gumbel and the closest GEV. More values make it straighter, very slowly.
::::

| Normal values in a block | Closest GEV has $\xi$ | Gumbel at 100 blocks is too high by |
|--:|--:|--:|
| 10 | −0.15 | 1.2 $\sigma$ |
| 100 | −0.10 | 0.8 $\sigma$ |
| 365 | −0.08 | 0.6 $\sigma$ |
| 10,000 | −0.05 | 0.4 $\sigma$ |

**The best law for a block of 365 normal days isn't the Gumbel. It's a Weibull with a shape of −0.08.** The limit is on the other side of a horizon, and a GEV with a small negative shape is a better map of this side. Fisher and Tippett knew this already in 1928 and called it the penultimate form [@fisher1928].

With Seville's $\sigma$ of 1.6 °C, 0.6 $\sigma$ is one degree. So even if the days were perfectly normal, the line would be a degree too hot. The real days are lighter still at the top, and that's the other degree and a half.

(xev-gumbel-test)=
## Does it hold?

### When does the simple law win?

Now the case for the Gumbel. We make 400 records from a GEV with a known shape, fit both laws, and compare the 100-year level with the true one. The dashed lines show the part of the error that's always in the same direction, the bias.

::::{figure}
:label: fig-xev-gumbel-trade

:::{anywidget} figures/gumbel.mjs
:css: figures/start.css

{
  "figure": "trade",
  "alt": "The typical error of the 100-year level against the length of the record from 10 to 150 years, for the Gumbel and the GEV, with a button for the true shape. For a shape of zero the Gumbel is closer at every length. For minus 0.22 the GEV is closer at every length, and the Gumbel's error stays at 2.6 degrees. For plus 0.1 the Gumbel is closer up to 72 years"
}
:::

The typical error of the 100-year level. Try all five shapes. The scale is Seville's, 1.7 °C.
::::

| True shape | 20 years: Gumbel | GEV | 72 years: Gumbel | GEV |
|--:|--:|--:|--:|--:|
| −0.22, Seville's heat | 3.0 °C | **1.6 °C** | 2.6 °C | **0.7 °C** |
| −0.10 | 2.2 °C | **1.9 °C** | 1.5 °C | **0.9 °C** |
| 0 | **1.7 °C** | 2.3 °C | **0.8 °C** | 1.3 °C |
| 0.10 | **2.3 °C** | 3.0 °C | **1.9 °C** | 2.1 °C |
| 0.18, [Valencia's rain](#xev-normal-tail) | **3.9 °C** | 4.1 °C | 3.5 °C | **2.8 °C** |

Three things to see:

1. **If the shape is zero, the Gumbel is always better**, by 13 to 45 %. That's what a parameter costs that you don't need.
2. **For a shape a bit above zero it's still better**, up to 72 years here. It's wrong, but its error is steady, and the GEV's jumps around.
3. **Below zero it loses**, even with ten years.

But look at the direction. For the heavy tail the Gumbel is too *low* by 3 °C on average, at any length. In this table a miss above and a miss below count the same. For a dam or a drain they don't. **For heavy tails the Gumbel wins the average and loses the flood.**

:::{aside}
**The GEV here has a prior,** $\xi \sim \mathcal{N}(0, 0.2^2)$, which pulls short records towards the Gumbel. That's most of why it loses by so little. Without a prior a GEV on 20 years can say almost anything. So there's a way between two numbers and three: keep the third, and tell it to stay small unless the data insist.
:::

(xev-gumbel-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-gumbel-a1), no bend | the variable has a ceiling, like heat | hand fit and likelihood disagree, the hottest years lie below the line | the GEV, or the Weibull ([4.4](#xev-weibull)) |
| [A1](#xev-gumbel-a1), no bend | the tail is heavy, like rain | the largest value lies far above the line | the GEV, or the Fréchet ([4.3](#xev-frechet)) |
| one line for all years | the climate warms | the line shifts from decade to decade | a trend in $\mu$ ([chapter 8](#xev-ch8)) |

(xev-gumbel-which)=
## Which one to use

| You have | Take |
|---|---|
| a record of any length, and a computer | the GEV with a prior on $\xi$ around zero |
| temperature | not the Gumbel |
| a rule that asks for a Gumbel | the Gumbel, with the GEV's number next to it |
| twenty years, and good reasons for $\xi$ near zero | the Gumbel |
| ten seconds and a pencil | the Gumbel by hand, {eq}`xev-gumbel-eq-moments` |

If you remember one thing: **a Gumbel is a GEV with a very strong opinion about $\xi$. Its narrow range is that opinion, and not something the data said.**

Next, the side where the line is too low: [heavy tails](#xev-frechet), and moments that don't exist.

(xev-gumbel-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y$ | hottest day of a year | $\mathbb{R}$ | °C |
| $F$ | probability that a year stays below $y$ | $[0, 1]$ | — |
| $\mu$, $\sigma$ | location and scale | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C |
| $\gamma$ | Euler's constant | 0.5772 | — |
| $\xi$ | shape of the GEV, 0 for a Gumbel | $\mathbb{R}$ | — |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $z_T$ | $T$-year return level | $\mathbb{R}$ | °C |
| $\delta$ | warming of every year | $\mathbb{R}$ | °C |
| $n$ | values in a block | $\mathbb{N}$ | — |

The **typical error** is the root of the mean squared error over the made-up records.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-three-tails/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-three-tails). Source of the days: NOAA [@menne2012].
