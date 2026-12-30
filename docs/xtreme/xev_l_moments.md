---
title: "6.4 · L-moments for short records"
subtitle: "Extremes and events · fitting and checking"
short_title: "6.4 L-moments for short records"
description: "A new weather station has 15 years of data. The likelihood gets nervous with so few, and sometimes gives no answer at all. L-moments are weighted sums of the sorted years, you could do them on a pocket calculator, and on short records they're often the better fit. We build them on the hottest days of Seville and count when they win."
label: "xev-l-moments"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "L-moments", "probability-weighted moments", "short records", "L-skewness", "L-kurtosis", "L-moment ratio diagram", "bootstrap", "regional frequency analysis", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GPD: generalised Pareto distribution
---

+++ {"part": "abstract"}

Many stations have 15 or 20 years of data, not 72. Then the likelihood wobbles, and with 10 years of heat it has no answer at all in one of six records. L-moments are a second way to fit: sort the years, add them up with four sets of weights, and solve one small equation. No optimiser and no starting point. One odd year hardly moves them, and with 15 years of a heavy tail their typical error is a quarter smaller than the likelihood's. With 72 years the two are equal. The price: there's no place for a prior or a trend, and nobody checks that the fitted law allows the years that you saw.

+++

(xev-l-moments-problem)=
## The problem

[Maximum likelihood](#xev-likelihood) is excellent with a lot of data. But most of us don't have a lot of data. A new station, a buoy that was put out in 2010, a satellite record: that's 15 yearly maxima, and you want three numbers from them.

The likelihood then does two unpleasant things. It chases the single largest year, because that one decides the shape. And with a negative shape there's sometimes no top to climb to, so you get no answer. [A prior](#xev-shape-prior) cures both, but you have to choose it, and defend it.

Hydrologists have had the same problem for as long as there have been dams. Their answer needs only sums.

**So can you fit a GEV with sums, and is it any good?**

### Running example: The hottest day of the year in Seville

The 72 yearly maxima of [4.1](#xev-three-types), 1951 to 2022. And we pretend that the station is new, and has only the last 15 of them.

(xev-l-moments-idea)=
## The idea

**ELI5: years out of a hat.** Write each year's hottest day on a piece of paper and put them all in a hat.

- Pull out **one**. What do you get, on average? That's the centre.
- Pull out **two**. How far apart are they? That's the spread.
- Pull out **three**, and put them in order. Is the one in the middle closer to the cool one or to the hot one? If it's usually closer to the cool one, the hot side sticks out. That's the lean.
- Pull out **four**. Is the gap between the two outer ones large compared to the gap between the two in the middle? That tells you how far the ends reach.

Nothing here is squared or cubed. So if one of the papers has a crazy number on it, it counts as one crazy number, and not as its cube.

:::{prf:algorithm} Fit a GEV with L-moments
:label: xev-l-moments-alg

**Input:** yearly maxima, in any order.

1. Sort them, and add them up with the weights of each L-moment ([Step 1](#xev-l-moments-step-1)).
2. Divide by the spread to get two ratios without a unit ([Step 2](#xev-l-moments-step-2)).
3. Find the shape that has your L-skewness, then the scale and the location ([Step 3](#xev-l-moments-step-3)).
4. Simulate records from your fit and fit them again, for a range ([Step 4](#xev-l-moments-step-4)).

**Output:** $\mu$, $\sigma$, $\xi$, and a range for the return level.
:::

(xev-l-moments-model)=
## The fit, piece by piece

:::{prf:assumption} One law, and years that are alike
:label: xev-l-moments-a1
:enumerator: A1

The yearly maxima follow one GEV, and they're independent.
:::

:::{prf:assumption} The mean exists
:label: xev-l-moments-a2
:enumerator: A2

The shape is below 1. Weather and climate stay far below it. Ordinary skewness is much pickier: it only exists for a shape below 1/3.
:::

(xev-l-moments-step-1)=
### Step 1: From the hat to a sum

Let $Y_{1:2} \leq Y_{2:2}$ be two years in order, and $Y_{1:3} \leq Y_{2:3} \leq Y_{3:3}$ three. The hat gives the **L-moments** [@hosking1990]:

$$
\begin{aligned}
\lambda_1 &= \mathbb{E}\left[ Y \right] \\
\lambda_2 &= \tfrac{1}{2} \, \mathbb{E}\left[ Y_{2:2} - Y_{1:2} \right] \\
\lambda_3 &= \tfrac{1}{3} \, \mathbb{E}\left[ Y_{3:3} - 2 Y_{2:3} + Y_{1:3} \right]
\end{aligned}
$$ (xev-l-moments-eq-hat)

You don't have to pull papers for hours. In a sorted record you can count in how many pairs a year is the hot one, and in how many the cool one. The hottest year is the hot one in all its pairs, so it's always added. The coolest is always taken away. So each year gets a fixed weight that depends only on its rank $i$. With

$$
b_r = \frac{1}{N} \sum_{i=1}^{N} \frac{\binom{i-1}{r}}{\binom{N-1}{r}} \, y_{(i)}
$$ (xev-l-moments-eq-b)

the L-moments of the sample are

$$
\begin{aligned}
\ell_1 &= b_0 \\
\ell_2 &= 2 b_1 - b_0 \\
\ell_3 &= 6 b_2 - 6 b_1 + b_0 \\
\ell_4 &= 20 b_3 - 30 b_2 + 12 b_1 - b_0
\end{aligned}
$$ (xev-l-moments-eq-sample)

The $b_r$ are called **probability-weighted moments**. You'll meet that name in older papers, and it's the same method.

::::{figure}
:label: fig-xev-l-moments-weights

:::{anywidget} figures/l_moments.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "Bars with the weight of each of the 72 ranked years in one L-moment. For the spread the weights rise in a straight line from minus one for the coolest year to plus one for the hottest. For the lean they form a bowl: both ends are added and the middle is taken away. For the ends they form an S"
}
:::

What each L-moment adds and takes away. The largest weight is 1, whatever the year was.
::::

For Seville $\ell_1$ is 42.40 °C, which is just the mean. $\ell_2$ is 0.97 °C, so two random years are on average 1.94 °C apart.

(xev-l-moments-step-2)=
### Step 2: Two ratios

Uses [Step 1](#xev-l-moments-step-1).

The lean in degrees isn't very useful, since a variable with a larger spread has a larger lean. Divide by the spread:

$$
\tau_3 = \frac{\ell_3}{\ell_2}, \qquad
\tau_4 = \frac{\ell_4}{\ell_2}
$$ (xev-l-moments-eq-ratios)

These are the **L-skewness** and the **L-kurtosis**. They're always between −1 and 1, whatever the data. Seville has 0.022 and 0.103, so its yearly maxima barely lean at all.

Now the promise from the hat. Move the hottest year, and see who panics:

::::{figure}
:label: fig-xev-l-moments-drag

:::{anywidget} figures/l_moments.mjs
:css: figures/start.css

{
  "figure": "drag",
  "alt": "Two curves against the position of the hottest year, from 44 to 60 degrees. The ordinary skewness climbs steeply from 0 to 4 while the L-skewness goes from 0 to 0.18. The spread, the shape and the 100-year level also change more smoothly with L-moments"
}
:::

One year of 72 is moved from 44 to 60 °C. Start with "Lean".
::::

At 60 °C the skewness has gone from 0.07 to 3.95. That isn't a statement about 72 years any more. It's a statement about one. The L-skewness goes from 0.02 to 0.18.

The 100-year level still moves a lot in both fits, to 49.4 and 50.1 °C. And it should: if Seville really had a day of 60 °C, you'd better change your mind about the tail. But L-moments change it in an even way, and the likelihood jumps most just above the real record.

(xev-l-moments-step-3)=
### Step 3: The GEV with the same L-moments

Uses [Step 2](#xev-l-moments-step-2).

A GEV has L-moments too, and formulas for them. Its L-skewness depends on nothing but the shape:

$$
\tau_3 = 2 \, \frac{3^{\xi} - 1}{2^{\xi} - 1} - 3
$$ (xev-l-moments-eq-shape)

So find the $\xi$ that has your $\tau_3$. It's one equation with one unknown, and it always has an answer below 1. The rest follows [@hosking1985], with $g = \Gamma(1 - \xi)$:

$$
\begin{aligned}
\sigma &= \frac{\ell_2 \, \xi}{\left( 2^{\xi} - 1 \right) g} \\
\mu &= \ell_1 - \sigma \, \frac{g - 1}{\xi}
\end{aligned}
$$ (xev-l-moments-eq-rest)

You can even do the shape on a pocket calculator, because there's a good approximation:

$$
\begin{aligned}
c &= \frac{2}{3 + \tau_3} - \frac{\log 2}{\log 3} \\
\xi &\approx -7.8590 \, c - 2.9554 \, c^2
\end{aligned}
$$ (xev-l-moments-eq-pocket)

For Seville $c = 2 / 3.0221 - 0.6309 = 0.0309$, so $\xi \approx -0.245$. The exact answer is −0.245 as well. The whole law is 41.77 °C, 1.68 °C and −0.245. The likelihood said 41.79, 1.66 and −0.261, so with 72 years it doesn't matter much whom you ask.

In pyrox it's one call:

:::{dropdown} Code: L-moments by hand, the fit, and a range

```python
import jax
import jax.numpy as jnp
from pyrox_xtreme.primitives import gev_fit_l_moments, gev_icdf, gev_return_level, sample_l_moments

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip

# the first two by hand: the mean, and hot minus cool
rank, n = jnp.arange(len(y)), len(y)
print("ℓ₁, ℓ₂:", jnp.mean(y), jnp.mean((2 * rank / (n - 1) - 1) * jnp.sort(y)))
print("pyrox: ", *(round(float(v), 4) for v in sample_l_moments(y)))

fit_all = jax.jit(jax.vmap(gev_fit_l_moments))


def with_range(y, key, again=5000):
    law = gev_fit_l_moments(y)
    u = jax.random.uniform(key, (again, len(y)))
    levels = gev_return_level(100.0, *fit_all(gev_icdf(u, *law)))
    return law, gev_return_level(100.0, *law), jnp.quantile(levels, jnp.array([0.05, 0.95]))


for years in (15, 30, 72):
    law, level, ends = with_range(y[-years:], jax.random.PRNGKey(0))
    print(
        f"{years} years: ξ = {law[2]:.2f}, 100-year level {level:.1f} °C ({ends[0]:.1f} to {ends[1]:.1f})"
    )
```
:::

With the two ratios you can also draw a map of laws. Every GEV is a point on one line, and each record is a dot:

::::{figure}
:label: fig-xev-l-moments-diagram

:::{anywidget} figures/l_moments.mjs
:css: figures/start.css

{
  "figure": "diagram",
  "alt": "L-kurtosis against L-skewness. A line for all GEVs bends upwards to the right. The heat of 842 cells of Iberia forms a cloud around the line near a shape of minus 0.25, with Seville inside it. The rain of València is further to the right and below the line. Records of 72 years from one law make a cloud of the same size, and records of 15 years one that is more than twice as wide"
}
:::

The L-moment ratio diagram. Compare the cells of Iberia with records that all come from one law.
::::

Hydrologists use this to choose a family: which line runs through my cloud? But look at the size of the clouds before you conclude anything. The 842 cells of Iberia scatter by ±0.05 in L-skewness, and 72-year records *from a single law* scatter by ±0.05 as well. With 15 years it's ±0.12. So the cloud of Iberia looks like one law and a lot of luck, and one short record says hardly anything about the family.

(xev-l-moments-step-4)=
### Step 4: How sure is it?

Uses [Step 3](#xev-l-moments-step-3).

There's no likelihood, so there's no curvature to read errors from. But the fit is so cheap that you can just repeat it: simulate many records from your law, fit each one again, and take the middle 90 % of the levels. This is a **parametric bootstrap**.

| Last … years of Seville | Shape, L-moments | Shape, likelihood | 100-year level, °C | 90 % range, °C |
|--:|--:|--:|--:|--:|
| 10 | −0.76 | no answer | 45.4 | 44.7 to 46.7 |
| 15 | −0.27 | −0.35 | 46.9 | 45.1 to 49.6 |
| 20 | −0.33 | −0.40 | 46.5 | 45.3 to 48.2 |
| 30 | −0.19 | −0.22 | 47.4 | 45.5 to 49.9 |
| 50 | −0.27 | −0.28 | 46.5 | 45.3 to 47.5 |
| 72 | −0.24 | −0.26 | 46.4 | 45.5 to 47.5 |

Look at the first row. With 10 years you do get an answer, and it's a silly one. A shape of −0.76 puts a hard ceiling at 45.5 °C, and in 1995 the same station measured 46.6. **"It always answers" isn't the same as "it's always right".**

(xev-l-moments-test)=
## Does it hold?

Take three laws that we know: heat like Seville's, a Gumbel, and a heavy tail like rain. Make 2,000 records of each length, fit each in both ways, and compare the 100-year level with the true one. On the first 400 we also try the mild prior of [6.2](#xev-shape-prior), $\xi \sim \mathcal{N}(0, 0.2^2)$.

::::{figure}
:label: fig-xev-l-moments-short

:::{anywidget} figures/l_moments.mjs
:css: figures/start.css

{
  "figure": "short",
  "alt": "Error of the 100-year level against the length of the record, for three laws and three fits. With 10 to 20 years the likelihood has the largest error for the Gumbel and the heavy tail, and L-moments are below it. From 50 years on the two lie on top of each other. The posterior is lowest for the Gumbel and the heavy tail and highest for the heat between 15 and 50 years"
}
:::

Short records are where they part. Choose "One in ten is worse" to see the bad days.
::::

The typical error, likelihood against L-moments:

| Years | Heat, ξ = −0.22 | Gumbel, ξ = 0 | Heavy, ξ = 0.18 |
|--:|--:|--:|--:|
| 10 | 1.7 → **1.4** °C | 3.7 → **2.8** °C | 7.1 → **5.1** °C |
| 15 | 1.1 → **1.0** °C | 2.6 → **2.2** °C | 5.7 → **4.3** °C |
| 30 | 0.7 → 0.7 °C | 1.7 → **1.5** °C | 3.4 → **3.0** °C |
| 72 | 0.4 → 0.4 °C | 1.1 → 1.0 °C | 2.2 → 2.1 °C |

- **On short records they win, and they win more when the tail is heavy.** With 10 years the likelihood has no top in 16 % of the records of heat. Its bad days are really bad: in one of ten records of the heavy tail it's off by more than 90 °C or has no answer, and L-moments are off by more than 10.
- **With 50 years or more it's a tie.** In theory the likelihood is the best that you can do *with enough data*. This is what "enough" looks like.
- **The mild prior is often better still.** For the Gumbel and the heavy tail it beats both. For the heat it doesn't, because it expects a shape around 0 and heat is at −0.22. [6.2](#xev-shape-prior) showed what a prior that knows about heat does: 0.7 °C instead of 1.2 with 15 years.
- **The ranges are a bit too short.** On those 400 records the 90 % ranges of [Step 4](#xev-l-moments-step-4) hold the truth in 82 to 90 % of the records of heat and in 77 to 86 % of the heavy ones, and when they miss, the truth is nearly always above.
- **In about 2 % of the records of heat, the fitted law forbids its own hottest year.** Its ceiling is below a day that happened. The likelihood can't do this, since such a law has a likelihood of zero. So compare $\mu - \sigma / \xi$ with your record, every time.

(xev-l-moments-breaks)=
## When the assumptions break

| What happens | What you see | Then |
|---|---|---|
| the years aren't alike ([A1](#xev-l-moments-a1)) | nothing: sorting throws the order away | draw [the years in their order](#xev-diagnostic-plots), and use a likelihood with a trend |
| the shape is close to 1 or above ([A2](#xev-l-moments-a2)) | $\tau_3$ close to 1 | not weather; check the data |
| the fit forbids a year that happened | $\mu - \sigma / \xi$ below the hottest year | take the likelihood or a prior |
| fewer than 10 years | a wild shape | don't fit a shape; fix it, or borrow it from the neighbours |
| rounded values, many equal years | hardly anything | fine, a sum doesn't mind |

(xev-l-moments-which)=
## Which one to use

| You have | Take |
|---|---|
| 50 years or more, one station | the likelihood or L-moments, it's the same |
| 10 to 30 years, and the shape is probably near 0 or above | [a mild prior](#xev-shape-prior) |
| 10 to 30 years, and you don't want to defend a prior | L-moments |
| 10 to 30 years, and a good idea about the shape | [a prior](#xev-shape-prior) |
| a trend, or anything else that explains the years | a likelihood; L-moments have no place for it |
| a starting point for an optimiser | L-moments, they're nearly there already |
| a million grid cells | L-moments first, then look at the odd ones |
| excesses over a threshold | the same idea for the GPD, `gpd_fit_l_moments` |
| many short records of one region | L-moments, averaged over the stations |

The last row is where hydrology uses them most. Each station has a few years and a noisy $\tau_3$, but the average over 20 similar stations is quite good. So everyone shares the shape and keeps their own size. It's the same thought as learning a prior from the neighbours, only with sums.

If you remember one thing: **L-moments are sums, so one year can't shout. Use them when the record is short, and check that the law allows what you've already seen.**

That was chapter 6. We can fit a GEV in three ways and check it in four. What we haven't done yet is to let the law change with something: the season, the ocean, the climate. That starts in [chapter 7](#xev-ch7).

(xev-l-moments-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | number of years | $\mathbb{N}$ | — |
| $y_{(i)}$ | the maximum with rank $i$, from the coolest | $\mathbb{R}$ | °C |
| $Y_{i:n}$ | the $i$-th smallest of $n$ random years | $\mathbb{R}$ | °C |
| $\lambda_r$, $\ell_r$ | L-moment of order $r$: of the law, and of the sample | $\mathbb{R}$ | °C |
| $b_r$ | probability-weighted moment of order $r$ | $\mathbb{R}$ | °C |
| $\tau_3$, $\tau_4$ | L-skewness and L-kurtosis | $(-1, 1)$ | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $\Gamma$, $g$ | the gamma function, and $\Gamma(1 - \xi)$ | $\mathbb{R}_{>0}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seville-fits/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seville-fits). Source of the days: NOAA [@menne2012]. We acknowledge the E-OBS dataset [@cornes2018] and the data providers in the [ECA&D project](https://www.ecad.eu). E-OBS is for research and education that isn't commercial.
