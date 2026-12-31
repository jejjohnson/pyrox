---
title: "6.3 · QQ, PP and return-level plots"
subtitle: "Extremes and events · fitting and checking"
short_title: "6.3 QQ, PP and return-level plots"
description: "A GEV fits anything you give it. So how do you see that it shouldn't have? We build the four standard plots for the hottest days of Seville, put an honest band around them, spoil the record in five ways, and count which problems the plots can find and which they never will."
label: "xev-diagnostic-plots"
date: "2026-12-30"
keywords: ["extreme values", "goodness of fit", "QQ plot", "PP plot", "return-level plot", "plotting position", "simultaneous band", "line-up", "Kolmogorov-Smirnov", "Anderson-Darling", "model checking", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  PP: probability against probability
  QQ: quantile against quantile
  KS: Kolmogorov-Smirnov
  AD: Anderson-Darling
---

+++ {"part": "abstract"}

A fit always gives you three numbers, also when the law is wrong. The usual check is a picture: put what came next to what the law expected and see if the dots follow the line. We draw it in four ways for Seville, and we add a band that takes into account that the law was fitted to the same dots. Then we break things on purpose. A typo, two seasons in one record and a stuck thermometer jump out. A Gumbel, 3 °C too high at the 100-year level, passes. And a warming of 3 °C is completely invisible, unless you draw the years in their order.

+++

(xev-diagnostic-plots-problem)=
## The problem

We can fit a GEV by [climbing the likelihood](#xev-likelihood) or [with a prior](#xev-shape-prior). Both will gladly fit one to the depths of the ocean, or to your phone number. The optimiser says "converged" and the chains look healthy, because they only answer "which GEV is the best one?". They never ask "is it a GEV at all?".

If you've verified an ensemble forecast you know the difference. A sharp ensemble can still be wrong, so you compare what it said with what happened, over many cases, for example with a rank histogram. Here it's the same idea. Each year is one case, and the fitted law is the forecast.

**So what does a good fit look like, how much may the dots wiggle by luck, and which mistakes can't you see at all?**

### Running example: The hottest day of the year in Seville

The 72 yearly maxima of [4.1](#xev-three-types), with the most likely GEV of [6.1](#xev-likelihood): 41.79 °C, 1.66 °C and −0.26.

(xev-diagnostic-plots-idea)=
## The idea

**ELI5: a class photo.** The school says that the children in this class are "normal eight-year-olds". You can't check it on one child, because some are tall and some are small. So line them all up by height, and beside each one put a cardboard figure: this is how tall the smallest of 72 normal children should be, this the second smallest, and so on. If the class is what the school says, every child stands next to a figure of about the same height. If the last three children are a head taller than their figures, something's off. Perhaps they're from another class.

:::{prf:algorithm} Check a fit
:label: xev-diagnostic-plots-alg

**Input:** yearly maxima, and the law that you fitted to them.

1. Sort the years, and give each rank the chance that it should have ([Step 1](#xev-diagnostic-plots-step-1)).
2. Draw data against law, as a QQ and as a return-level plot ([Step 2](#xev-diagnostic-plots-step-2)).
3. Add a band made from records that you simulate *and fit again* ([Step 3](#xev-diagnostic-plots-step-3)).
4. Draw the years in their order ([Step 4](#xev-diagnostic-plots-step-4)).
5. If you need a number, use a test with a limit from the same simulated records ([Step 5](#xev-diagnostic-plots-step-5)).

**Output:** a list of years that don't belong to the law, or no reason to doubt it. The second isn't a proof.
:::

(xev-diagnostic-plots-model)=
## The check, piece by piece

(xev-diagnostic-plots-step-1)=
### Step 1: What should the third-hottest year be?

:::{prf:assumption} One law, and years that are alike
:label: xev-diagnostic-plots-a1
:enumerator: A1

The yearly maxima follow one GEV, and they're independent. This time it's not what we rely on. It's what we test.
:::

Sort the maxima from the coolest to the hottest, $y_{(1)} \leq \dots \leq y_{(N)}$. The one with rank $i$ has $i$ of the $N$ years at or below it. So where on the scale from 0 to 1 does it belong? If the law is right, its chance $F(y_{(i)})$ is on average

$$
p_i = \frac{i}{N + 1}
$$ (xev-diagnostic-plots-eq-position)

This is the **plotting position**. The hottest of 72 years gets $72/73$, and not 1. That makes sense: a year that's hotter than all of these is still possible. You'll find other recipes, like $(i - 0.5)/N$, and they matter only for the first and last dot. The one here has a simple reading: the hottest of $N$ years counts as an event of once in $N + 1$ years.

(xev-diagnostic-plots-step-2)=
### Step 2: Four pictures of one comparison

Uses [Step 1](#xev-diagnostic-plots-step-1).

With $F$ the fitted law and $F^{-1}$ its quantiles, all the classic plots show the same 72 pairs:

| Plot | Across | Up | Good for |
|---|---|---|---|
| PP | $p_i$ | $F(y_{(i)})$ | the middle of the law |
| QQ | $F^{-1}(p_i)$ | $y_{(i)}$ | the ends, in °C |
| return level | $1 / (1 - p_i)$ years | $y_{(i)}$ | what you'll use the law for |
| density | °C | how many years | showing to other people |

::::{figure}
:label: fig-xev-diagnostic-plots-views

:::{anywidget} figures/diagnostic_plots.mjs
:css: figures/start.css

{
  "figure": "views",
  "alt": "The 72 hottest days of Seville against the fitted GEV in five pictures. In the QQ plot the dots follow the diagonal from 38 to 46.6 degrees and stay inside the band. In the return-level plot they follow a curve that flattens. In the picture by year a dashed line through the dots rises slightly"
}
:::

Seville and its GEV. Point at a dot, then change the picture: it's the same year in all of them.
::::

They aren't equally useful for extremes. In a PP plot all the hot years are squeezed into the upper right corner, because their chances are all close to 1. A 46.6 °C and a 50 °C would sit nearly on top of each other. **For extremes look at the QQ plot, which is in °C, or at the return-level plot, which is the same thing with the upper end stretched.** The density with its bars looks nice and shows the least.

In pyrox the QQ plot is one line, `gev_icdf(p, μ, σ, ξ)` against the sorted maxima:

:::{dropdown} Code: the fit, the plots and the band

```python
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from pyrox_xtreme.primitives import gev_cdf, gev_icdf, gev_log_prob

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip


def loss(v, y):
    total = -gev_log_prob(y, v[0], jnp.exp(v[1]), v[2]).sum()
    return jnp.where(v[2] > -1, total, jnp.inf)


def newton(v, y):
    size, Q = jnp.linalg.eigh(jax.hessian(loss)(v, y))
    step = -Q @ ((Q.T @ jax.grad(loss)(v, y)) / jnp.maximum(jnp.abs(size), 1e-3))
    tried = v + jnp.append(0.5 ** jnp.arange(12), 0.0)[:, None] * step
    found = jax.vmap(lambda u: loss(u, y))(tried)
    return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]


def fit(y):  # the careful Newton of 6.1
    scale = y.std() * jnp.sqrt(6) / jnp.pi
    v = jnp.array([y.mean() - 0.5772 * scale, jnp.log(scale), 0.0])
    v = jax.lax.fori_loop(0, 40, lambda _, v: newton(v, y), v)
    return jnp.array([v[0], jnp.exp(v[1]), v[2]])


law, n = fit(y), len(y)
p = jnp.arange(1, n + 1) / (n + 1)
expected, came = gev_icdf(p, *law), jnp.sort(y)

# the band: records from the law, each with a fit of its own
u = jax.random.uniform(jax.random.PRNGKey(0), (2000, n))
made = gev_icdf(u, *law)
again = jax.jit(jax.vmap(fit))(made)
chance = np.sort(jax.vmap(lambda y, law: gev_cdf(y, *law))(made, again), axis=1)

rank = chance.argsort(0).argsort(0)  # where each record is among all, at each rank of the years
edge = np.minimum(rank, 1999 - rank).min(1)  # its worst place
cut = int(np.quantile(edge, 0.1))  # so 90 % of the records stay inside at every rank
low, high = (gev_icdf(jnp.asarray(np.sort(chance, 0)[k]), *law) for k in (cut, -1 - cut))
print(f"years outside the band: {int(((came < low) | (came > high)).sum())}")
print(f"right records that leave a band made rank by rank: {(edge < 100).mean():.0%}")

figure, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
left.fill_between(expected, low, high, alpha=0.2)
left.plot(expected, expected)
left.plot(expected, came, "k.")
left.set(xlabel="what the law expects, °C", ylabel="what came, °C")
right.fill_between(1 / (1 - p), low, high, alpha=0.2)
right.semilogx(1 / (1 - p), expected)
right.semilogx(1 / (1 - p), came, "k.")
right.set(xlabel="return period, years", ylabel="level, °C")
```
:::

(xev-diagnostic-plots-step-3)=
### Step 3: How much may the dots wiggle?

Uses [Step 2](#xev-diagnostic-plots-step-2).

The dots never sit exactly on the line. So you need a band, and there are two traps.

**The first trap: 72 chances to be wrong.** The usual band asks each rank by itself: 90 % of all records have their third-hottest year in here. But there are 72 ranks, and you look at all of them. We simulated records from the right law, and **92 % of them leave such a band somewhere**. If you call a fit bad because one dot is outside, you'll throw away nearly every good one. What you want is a band in which 90 % of the records stay with *all* their dots.

**The second trap: the law has seen the answers.** It was fitted to these dots, so it runs closer to them than the truth would. A band for a law that you knew beforehand is too wide here, and it forgives too much.

Both have the same cure. Make 2,000 records from your fitted law, *fit each one again*, and see how far they stray from their own fit. That's the band in the figures here. The code above does it with the ten thousand fits of [6.1](#xev-likelihood-step-7).

There's also a way without a band. Hide the real plot among fake ones [@buja2009]:

::::{figure}
:label: fig-xev-diagnostic-plots-lineup

:::{anywidget} figures/diagnostic_plots.mjs
:css: figures/start.css

{
  "figure": "lineup",
  "alt": "Nine small QQ plots in three rows. One shows Seville and eight show made-up records from its fitted law. They all wiggle around the diagonal in a similar way, some with a hottest year above the line and some below"
}
:::

A police line-up. One of the nine is Seville. Tap the one that you think it is.
::::

If you can't find the real one, the data look like something that the law would make. It also trains your eye. Look how far the last dot is from the line in some of the fakes, and there's nothing wrong with any of them.

(xev-diagnostic-plots-step-4)=
### Step 4: What a bad fit looks like

Uses [Step 2](#xev-diagnostic-plots-step-2) and [Step 3](#xev-diagnostic-plots-step-3).

Now we spoil the record of Seville, or the law, in six ways:

- **A Gumbel**, so $\xi = 0$ although the record wants −0.26.
- **A normal law**, which isn't a law for maxima at all.
- **Two seasons**: the warm half and the cool half of each year in one record, 144 numbers.
- **A typo**: the 46.6 °C of 1995 is entered as 64.6.
- **A stuck needle**: the thermometer can't show more than 44 °C.
- **A trend**: 3 °C of warming from the first year to the last, added to the data.

::::{figure}
:label: fig-xev-diagnostic-plots-gallery

:::{anywidget} figures/diagnostic_plots.mjs
:css: figures/start.css

{
  "figure": "gallery",
  "alt": "Plots of a record and a law that don't go together. With two seasons the QQ plot is an S through the band with 88 dots outside. With a typo the last dot is far above the line and the others bend away. With a stuck needle the last dots form a flat step. With a Gumbel, a normal law or a trend all dots stay inside the band"
}
:::

Choose a problem, then a picture. Try "A trend" with "QQ", and then with "Year by year".
::::

| What we did | Dots outside | What you see | 100-year level |
|---|--:|---|--:|
| nothing, the GEV | 0 of 72 | | 46.2 °C |
| a Gumbel | 0 of 72 | the hot end sags below the line | 49.0 °C |
| a normal law | 0 of 72 | nothing | 46.3 °C |
| two seasons | 88 of 144 | an S, and two humps in the density | 46.1 °C |
| a typo | 6 of 72 | one dot far off, and it bends the rest | 50.8 °C |
| a stuck needle | 19 of 72 | a flat step at the end | 44.0 °C |
| a trend | 0 of 72 | nothing, except year by year | 47.2 °C |

The bottom row is the important one. Every plot on this page except the last one *sorts* the years first. The order is gone, and with it everything that has to do with time. **A QQ plot can't see the order of the years.** A trend of this size only makes the scale larger, from 1.66 to 2.04 °C, and the dots are back on the line. So always draw the years in their order as well. It costs nothing.

And the Gumbel? It stays inside the band, and it says 49.0 °C where the GEV says 46.2 °C. This is a difference that you'd care about if you build something. The plot isn't wrong, but it answers a wide question: "could *anything* be off?". If you already have a suspect, ask about that one. The free shape raises the log likelihood by 4.2, and twice that, 8.4, is what a **likelihood-ratio test** looks at. If the Gumbel were right, luck would give this much in only 0.4 % of the records. So the record does object to the Gumbel. You only have to ask it directly.

One warning about the stuck needle: its fit is an emergency stop. The likelihood keeps climbing as the shape falls, and the search ends at the lowest shape that we allow, −1. In our made-up records below that happens in 93 % of the stuck ones, and in none of the others. So a shape that sits exactly on your limit is an alarm by itself.

(xev-diagnostic-plots-step-5)=
### Step 5: Numbers for a map

Uses [Step 1](#xev-diagnostic-plots-step-1) and [Step 3](#xev-diagnostic-plots-step-3).

If you have thousands of grid cells, you can't look at every plot. Then you need a number for "how far from the line". With $u_i = F(y_{(i)})$, the two classic ones are

$$
\begin{aligned}
\text{KS} &= \max_i \left| u_i - \tfrac{i}{N} \right| \\
\text{AD} &= -N - \sum_i \tfrac{2i - 1}{N} \, a_i
\end{aligned}
$$ (xev-diagnostic-plots-eq-tests)

with $a_i = \log u_i + \log(1 - u_{N+1-i})$.

KS is the largest gap in the PP plot (the exact version also looks at the other side of each step). AD adds up all the gaps and gives more weight to the two ends, because the logarithms get large there. We add two of our own: how odd the hottest year is, and how much the ranks lean over time.

**Don't take the limits from a table.** The ones in books, like $1.36 / \sqrt{N}$ for KS at 5 %, are for a law that you knew before you saw the data. With a fitted law, that limit raised the alarm in *none* of 2,000 good records, instead of in 100. So it hardly ever finds anything, and all your fits look good. Take the limit from the refitted records of [Step 3](#xev-diagnostic-plots-step-3) instead.

For Seville: 66 % of the made-up records have a larger KS, 62 % a larger AD, and 32 % an odder hottest year. Nothing there. But only 3 % lean as much over time. The last decades of Seville are a bit hotter than the first ones, and that's a warning about [A1](#xev-diagnostic-plots-a1) which no QQ plot gave us. [Chapter 8](#xev-ch8) takes it from here.

:::{dropdown} Code: AIC, BIC and CRPS, if you have to choose between laws

KS and AD ask if *one* law is wrong. If you have several laws and want the best one, there are other numbers. Lower is better in all three:

- **AIC** is $2k - 2\ell$, with $\ell$ the log-likelihood at its top and $k$ the number of parameters. Each parameter has to earn one nat.
- **BIC** is $k \log N - 2\ell$. With 72 years each parameter has to earn 2.1 nats.
- **CRPS** is $\int (F(z) - \mathbb{1}[y \le z])^2\, \mathrm{d}z$, the mean over the years [@gneiting2007strictly]. It's in °C, and for a law that's a single point it's the plain absolute error.

```python
import numpy as np
from scipy import stats

# the same 72 years of Seville, °C
y = np.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip
z = np.linspace(25, 65, 8001)  # °C, wide enough for every law here

for name, family in (("GEV", stats.genextreme), ("Gumbel", stats.gumbel_r), ("normal", stats.norm)):
    numbers = family.fit(y)  # note that scipy's shape is −ξ
    law, k = family(*numbers), len(numbers)
    top = law.logpdf(y).sum()
    crps = np.trapezoid((law.cdf(z) - (y[:, None] <= z)) ** 2, z, axis=1).mean()
    print(f"{name}: AIC {2 * k - 2 * top:.1f}, BIC {k * np.log(len(y)) - 2 * top:.1f}, CRPS {crps:.3f} °C")
```

| Law | AIC | BIC | CRPS |
|---|--:|--:|--:|
| GEV | 285.0 | 291.8 | 0.960 °C |
| Gumbel | 291.4 | 296.0 | 0.969 °C |
| normal | 283.7 | 288.3 | 0.961 °C |

AIC and BIC turn the Gumbel down. They'd even take the normal law, by a little, because it does the same job with one number less. You know from [1.2](#xev-normal-tail) why you shouldn't: they score the 72 years, and not the years beyond them. The CRPS hardly sees a difference at all. It averages over all years, so the middle decides, and a bad tail costs almost nothing. Don't choose a law for extremes with it.

All of these score a law on the years that it was fitted to. [7.5](#xev-which-covariates) does it with hidden years.
:::

(xev-diagnostic-plots-test)=
## Does it hold?

One record isn't enough to say what a check can find. So take 2,000 made-up records of Seville's kind of heat, spoil each of them, and count how often each test raises the alarm. We let it be wrong in 5 % of the good ones. There's one more problem in the list, a nasty one: in 15 % of the years the hottest day comes from a second kind of weather that's 4 °C warmer.

::::{figure}
:label: fig-xev-diagnostic-plots-alarms

:::{anywidget} figures/diagnostic_plots.mjs
:css: figures/start.css

{
  "figure": "alarms",
  "alt": "Bars for the share of records in which a test raises the alarm, for seven situations. With 72 years the Anderson-Darling test finds a stuck needle always, a Gumbel in 45 percent, a typo in 29 percent, and a normal law, a second kind of hot day and a trend hardly more often than the 5 percent of false alarms"
}
:::

What each test finds. Try "Hottest year" on the typo, and "Lean over time" on the trend.
::::

With 72 years:

| Problem | KS | AD | Hottest year | Lean over time |
|---|--:|--:|--:|--:|
| nothing is wrong | 6 % | 5 % | 5 % | 5 % |
| a Gumbel for heat | 29 % | 45 % | 43 % | 4 % |
| a normal law for heat | 8 % | 9 % | 4 % | 5 % |
| 15 % of another kind of hot day | 5 % | 4 % | 4 % | 5 % |
| a typo of 10 °C | 17 % | 29 % | 90 % | 5 % |
| a needle stuck at 44 °C | 99 % | 100 % | 94 % | 5 % |
| a trend of 3 °C | 5 % | 4 % | 7 % | 98 % |

- **Each problem has its own test.** The typo needs the one that looks at the hottest year. The trend needs the one that knows the order. No single number does both.
- **Some problems have none.** A normal law for heat isn't found, because a GEV with a shape around −0.25 *looks* like a normal law. The two part only far beyond the record. The second kind of hot day isn't found either: the GEV bends a little and swallows it.
- **With 30 years it's worse.** The Gumbel is found in 12 to 18 % of the records. A short record forgives nearly every law.

So what does it mean if a fit passes? Only that the record has no objection. It isn't proof that the law holds at 1,000 years, where you want to use it, because there are no dots there.

(xev-diagnostic-plots-breaks)=
## When the assumptions break

| What you see | What it often is | Then |
|---|---|---|
| dots curve away at the hot end, upwards | a tail that's heavier than the law | free the shape, if you fixed it |
| dots curve away downwards | a tail that's lighter, or a limit | the same, or look for a ceiling in the instrument |
| one dot far off, the rest slightly bent | a typo, or the event of the century | look at that day in the archive, before you touch it |
| an S | two kinds of weather in one record | one law for each ([4.2](#xev-gumbel) does it by month) |
| steps | rounded values, or a stuck instrument | fine if they're small; otherwise a likelihood for intervals |
| all good, but the years lean | a climate that moves | a law that moves too ([chapter 8](#xev-ch8)) |
| all good in every cell of a map | a limit from a textbook | make the limit from refitted records |

(xev-diagnostic-plots-which)=
## Which one to use

| You want | Take |
|---|---|
| one look at one fit | the return-level plot with the band |
| to see where it goes wrong | the QQ plot |
| to find a change over time | the years in their order |
| to check thousands of cells | AD and the lean over time, with limits from refitted records |
| to convince yourself that the wiggles are luck | the line-up |
| to choose between a Gumbel and a GEV | not these plots: compare the two likelihoods, or put [a prior on the shape](#xev-shape-prior) |
| a PP plot | when the middle of the law matters, so rarely here |

If you remember one thing: **a check can only find what it looks at, and sorting the years throws away their order. Draw the QQ plot, and then draw the years in their order.**

There's one more way to fit a GEV. It needs no optimiser and no prior, only sums, and hydrologists love it for short records: [L-moments](#xev-l-moments).

(xev-diagnostic-plots-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | number of years | $\mathbb{N}$ | — |
| $y_{(i)}$ | the maximum with rank $i$, from the coolest | $\mathbb{R}$ | °C |
| $p_i$ | plotting position of rank $i$ | $(0, 1)$ | — |
| $F$, $F^{-1}$ | the fitted law: chance to stay below a level, and the level for a chance | | — , °C |
| $u_i$ | $F(y_{(i)})$, the chance that the law gives to less | $(0, 1)$ | — |
| $\xi$ | shape of the GEV | $\mathbb{R}$ | — |
| KS, AD | Kolmogorov-Smirnov and Anderson-Darling distance | $\mathbb{R}_{>0}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seville-fits/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seville-fits). Source of the days: NOAA [@menne2012].
