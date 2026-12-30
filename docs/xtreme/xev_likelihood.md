---
title: "6.1 · Maximum likelihood with JAX"
subtitle: "Extremes and events · fitting and checking"
short_title: "6.1 Maximum likelihood"
description: "Every tutorial so far used the most likely GEV, and none said how to find it. We open that up on the 72 hottest days of Seville: what each year adds, four ways to climb to the top, error bars from the curvature, the one year that decides the shape, and ten thousand fits in a few seconds."
label: "xev-likelihood"
date: "2026-12-30"
keywords: ["extreme values", "maximum likelihood", "GEV", "gradient", "Hessian", "Newton's method", "BFGS", "standard error", "influence", "automatic differentiation", "JAX", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  BFGS: Broyden, Fletcher, Goldfarb and Shanno
---

+++ {"part": "abstract"}

A GEV has three numbers, and you want the three that make your record the least surprising. It sounds like a one-liner, and with JAX it nearly is. But there's a cliff in the landscape: many laws say that your hottest year is *impossible*. From a random start, Newton's method as it is in the books reaches the top 1 time in 100. With two small repairs it always does, in about four steps. The curvature at the top then gives error bars for free, and one more line says which year decides the shape. In Seville it's 1995.

+++

(xev-likelihood-problem)=
## The problem

Chapter 4 kept saying "the most likely GEV of Seville is 41.8 °C, 1.66 °C and −0.26". We never said how to find it. SciPy will do it for you, but then you have three numbers and no idea if they can be trusted.

If you've trained a neural network you've done this before. You had a loss, you followed its gradient, and you stopped when it looked fine. Here it's the same game with three parameters instead of three million. This makes two things possible that you can't afford for a network: the full matrix of second derivatives, and going all the way to the top.

There's also one thing that a network's loss doesn't have. A GEV with a negative shape has a ceiling, and a record with a value above the ceiling has probability zero. **The loss isn't large there. It's infinite, and the gradient tells you nothing.**

**So how do you find the most likely law without falling off, and what does the way up tell you about the answer?**

### Running example: The hottest day of the year in Seville

The hottest day of each year at Seville airport, 1951 to 2022, as in [4.1](#xev-three-types): 72 numbers between 38.4 and 46.6 °C.

(xev-likelihood-idea)=
## The idea

**ELI5: climbing a hill in the fog.** You want to get to the top of a hill, but it's foggy. You can feel two things with your feet: which way is up, and how fast the ground is bending. If you only use the first, you take many small steps. If you use the second as well, you can guess where the top must be and walk straight there. But one side of this hill ends at a cliff, so before every big step you check that there's still ground. And when you're at the top, the bend under your feet says something too. A sharp peak means you're sure of the place. On a broad flat top, you could be a few metres off and wouldn't notice.

:::{prf:algorithm} Fit a GEV by maximum likelihood
:label: xev-likelihood-alg

**Input:** yearly maxima.

1. Write down the loss, one term for each year ([Step 1](#xev-likelihood-step-1)).
2. Choose coordinates and a start that allow every year ([Step 2](#xev-likelihood-step-2)).
3. Climb with the gradient and the Hessian ([Step 3](#xev-likelihood-step-3), [Step 4](#xev-likelihood-step-4)).
4. Turn the Hessian at the top into error bars ([Step 5](#xev-likelihood-step-5)).
5. Ask which years the answer hangs on ([Step 6](#xev-likelihood-step-6)).

**Output:** location, scale and shape, how well they're known, and by whose vote.
:::

(xev-likelihood-model)=
## The fit, piece by piece

(xev-likelihood-step-1)=
### Step 1: Every year votes

:::{prf:assumption} One law, and years that are alike
:label: xev-likelihood-a1
:enumerator: A1

The yearly maxima follow one GEV, and they're independent.
:::

Take any law $\boldsymbol{\theta} = (\mu, \sigma, \xi)$. It gives the maximum of year $n$ a density $p(y_n \mid \boldsymbol{\theta})$. Independent years multiply, so their logarithms add up:

$$
\ell(\boldsymbol{\theta}) = \sum_{n=1}^{N} \log p(y_n \mid \boldsymbol{\theta})
$$ (xev-likelihood-eq-sum)

This is the **log-likelihood**. For the GEV, one term of the sum, $\log p_n$ for short, is

$$
\begin{aligned}
\log p_n &= -\log \sigma - (1 + \xi) \, w_n - e^{-w_n} \\
w_n &= \tfrac{1}{\xi} \log \left\{ 1 + \xi \, \frac{y_n - \mu}{\sigma} \right\}
\end{aligned}
$$ (xev-likelihood-eq-density)

You don't have to type it. It's `gev_log_prob(y, μ, σ, ξ)` in pyrox, and it takes care of $\xi = 0$, where the formula divides by zero. Each year is a voter, and it likes laws that make its own temperature common. Point at a year to see how much it adds under the best law:

::::{figure}
:label: fig-xev-likelihood-record

:::{anywidget} figures/likelihood.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Every day's highest temperature in Seville from 1951 to 2022 as grey dots, with the hottest day of each year in black. Pointing at a year says how many nats it adds to the log-likelihood. 1995, with 46.6 degrees, adds minus 4.5, and the average year minus 1.9"
}
:::

Every day in Seville, and the hottest of each year. An ordinary year adds about −1.9 nats, and the odd ones add less.
::::

1995 has the lowest score, −4.5. It isn't an error. Some year has to be the hottest. But it's the first sign that not all votes weigh the same, and we'll get back to it in [Step 6](#xev-likelihood-step-6).

(xev-likelihood-step-2)=
### Step 2: Good coordinates, and a safe start

Uses [Step 1](#xev-likelihood-step-1).

Two places in this landscape are out of bounds. The first is a scale below zero. It's easy to get rid of: climb in $\log \sigma$ instead of $\sigma$, and every number is allowed. You know the trick from the positive parameters of a kernel.

The second is the wall. A law allows year $n$ only if

$$
1 + \xi \, \frac{y_n - \mu}{\sigma} > 0
$$ (xev-likelihood-eq-wall)

For $\xi < 0$, this says that the ceiling $\mu - \sigma / \xi$ is above the hottest year. No change of coordinates removes it for all years at once. But there's always a safe place: at $\xi = 0$ the wall is gone, because a Gumbel allows everything. So we start from the Gumbel that has the mean and the standard deviation of the record:

$$
\begin{aligned}
\sigma_0 &= \tfrac{\sqrt{6}}{\pi} \, \text{sd}(\mathbf{y}) \\
\mu_0 &= \text{mean}(\mathbf{y}) - 0.577 \, \sigma_0 \\
\xi_0 &= 0
\end{aligned}
$$ (xev-likelihood-eq-start)

A start pulled at random has more trouble. In a generous box around the answer, 22 % of all laws say that this record is impossible.

(xev-likelihood-step-3)=
### Step 3: The slope and the bend

Uses [Step 1](#xev-likelihood-step-1) and [Step 2](#xev-likelihood-step-2).

Write the three coordinates as $\mathbf{v} = (\mu, \log \sigma, \xi)$, and turn the hill upside down, because optimisers like to go down: the loss is $L(\mathbf{v}) = -\ell$. Near a point $\mathbf{v}$ it looks like

$$
\begin{aligned}
L(\mathbf{v} + \boldsymbol{\delta}) &\approx L(\mathbf{v}) + \mathbf{g}^\top \boldsymbol{\delta} + \tfrac{1}{2} \, \boldsymbol{\delta}^\top \mathbf{H} \, \boldsymbol{\delta} \\
\mathbf{g} &= \nabla L(\mathbf{v}) \\
\mathbf{H} &= \nabla^2 L(\mathbf{v})
\end{aligned}
$$ (xev-likelihood-eq-taylor)

$\mathbf{g}$ is the slope and $\mathbf{H}$ the **Hessian**, the bend in every direction. By hand, this takes a page of derivatives, and the case $\xi \to 0$ takes another. In JAX it's two lines:

```{code-block} python
slope = jax.grad(loss)
bend = jax.hessian(loss)
```

They're exact, up to the rounding of the computer. If you give SciPy only the loss, it makes the slope from small steps instead, and needs 88 evaluations of the loss for the same fit. With JAX's slope it needs 19.

(xev-likelihood-step-4)=
### Step 4: Four ways to the top

Uses [Step 3](#xev-likelihood-step-3).

The quadratic in {eq}`xev-likelihood-eq-taylor` has its lowest point at $\boldsymbol{\delta} = -\mathbf{H}^{-1} \mathbf{g}$. Jump there, and repeat. That's **Newton's method**. It's also what a variational data assimilation system does in its inner loop, only there $\mathbf{H}$ is too large to write down.

It's very fast close to the top. Far away it's a menace. Where the loss bends the wrong way, the "lowest point" is a highest one, and a step that's a bit too long lands behind the wall. So we make two repairs:

1. **Every bend counts as positive.** Split $\mathbf{H}$ into its three directions and take the absolute value of each curvature. Now the step always goes down.
2. **Check before you land.** If the new place is impossible, or worse than the other choices, take half the step, or a quarter, and so on.

$$
\boldsymbol{\delta} = - \alpha \, \mathbf{Q} \, |\boldsymbol{\Lambda}|^{-1} \mathbf{Q}^\top \mathbf{g}
$$ (xev-likelihood-eq-newton)

Here $\mathbf{H} = \mathbf{Q} \boldsymbol{\Lambda} \mathbf{Q}^\top$ is the split, and $\alpha \in \{1, \tfrac{1}{2}, \tfrac{1}{4}, \dots\}$ the length with the lowest loss. The two other ways in the figure are plain steps down the slope, and BFGS, which learns the bend from the slopes that it meets on its way.

::::{figure}
:label: fig-xev-likelihood-climb

:::{anywidget} figures/likelihood.mjs
:css: figures/start.css

{
  "figure": "climb",
  "alt": "A map of the likelihood over scale and shape, darkest around a scale of 1.66 degrees and a shape of minus 0.26, with a long tail towards larger scales. A path from a start that is too wide goes to the top in four steps of the careful Newton method. The plain Newton method leaves the map at its first step from this start"
}
:::

The likelihood of the 72 years, for the best location at each scale and shape. Choose a start and a way, and go back with the slider.
::::

| Way | From close by | Too wide | Too tight | From 200 random starts |
|---|--:|--:|--:|--:|
| down the slope | 76 steps | 182 steps | 137 steps | |
| Newton as it is | 3 steps | falls off | falls off | 1 % arrive |
| Newton with care | 3 steps | 4 steps | 5 steps | 100 % arrive |
| BFGS | 6 steps | 10 steps | 7 steps | 98 % arrive |

So the plain version isn't worse at Newton's game. From close by it takes the same three steps. **It's the start that kills it.** Down the slope works from all three, but the size of its steps had to be tuned, and it takes 76 to do what the others do in 3. We'll use the careful Newton for the rest of this page.

:::{dropdown} Code: the careful Newton, and the error bars

```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.primitives import gev_icdf, gev_log_prob, gev_return_level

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
    return jnp.where(v[2] > -1, total, jnp.inf)  # below −1 there is no top (4.4)


def start(y):
    scale = y.std() * jnp.sqrt(6) / jnp.pi
    return jnp.array([y.mean() - 0.5772 * scale, jnp.log(scale), 0.0])


def newton(v, y):
    g, H = jax.grad(loss)(v, y), jax.hessian(loss)(v, y)
    size, Q = jnp.linalg.eigh(H)
    step = -Q @ ((Q.T @ g) / jnp.maximum(jnp.abs(size), 1e-3))
    tried = v + jnp.append(0.5 ** jnp.arange(12), 0.0)[:, None] * step
    found = jax.vmap(lambda u: loss(u, y))(tried)
    return tried[jnp.argmin(jnp.where(jnp.isfinite(found), found, jnp.inf))]


def fit(y):
    v = jax.lax.fori_loop(0, 40, lambda _, v: newton(v, y), start(y))
    return v, jnp.linalg.inv(jax.hessian(loss)(v, y))


v, spread = fit(y)
error = jnp.sqrt(jnp.diag(spread))
location, scale, shape = v[0], jnp.exp(v[1]), v[2]
print(f"location {location:.2f} ± {error[0]:.2f} °C, scale {scale:.2f} ± {scale * error[1]:.2f} °C, shape {shape:.2f} ± {error[2]:.2f}")
print("correlations", np.round(spread / jnp.outer(error, error), 2).tolist())
print(f"log-likelihood {-loss(v, y):.1f} nats, 100-year level {gev_return_level(100.0, location, scale, shape):.1f} °C")
```
:::

(xev-likelihood-step-5)=
### Step 5: Error bars from the bend

Uses [Step 3](#xev-likelihood-step-3).

At the top the slope is zero, and only the bend is left. If it's sharp, a small change of the law costs a lot of likelihood, so the law is well known. The inverse of the Hessian says it in numbers:

$$
\begin{aligned}
\boldsymbol{\Sigma} &= \mathbf{H}(\hat{\mathbf{v}})^{-1} \\
\text{se}_j &= \sqrt{\Sigma_{jj}}
\end{aligned}
$$ (xev-likelihood-eq-se)

$\text{se}_j$ is the **standard error** of number $j$. For a scale, multiply the error of $\log \sigma$ by $\hat\sigma$.

| | Most likely | Standard error | 90 % range |
|---|--:|--:|--:|
| location $\mu$ | 41.79 °C | 0.22 °C | 41.4 to 42.1 °C |
| scale $\sigma$ | 1.66 °C | 0.15 °C | 1.4 to 1.9 °C |
| shape $\xi$ | −0.26 | 0.07 | −0.38 to −0.14 |

The location is known within a few tenths of a degree. The shape is the weak one: −0.38 is a hard ceiling, and −0.14 a soft one. The numbers also aren't independent. The errors of $\sigma$ and $\xi$ have a correlation of −0.56, so a wider law with a harder ceiling explains the record nearly as well. You can see it in the figure above, as a valley that's tilted.

:::{prf:assumption} Enough years for a parabola
:label: xev-likelihood-a2
:enumerator: A2

Near the top the log-likelihood looks like a parabola over the size of the errors, and $\xi > -0.5$.
:::

This is what makes the Hessian an error bar. For a GEV, the usual proof works only above $\xi = -0.5$ [@smith1985]. Seville is on the safe side, but not by a lot. And for a *return level* the parabola isn't good enough, which is what [4.5](#xev-return-levels-step-2) was about.

(xev-likelihood-step-6)=
### Step 6: Who decides the shape?

Uses [Step 1](#xev-likelihood-step-1) and [Step 5](#xev-likelihood-step-5).

At the top all the pulls cancel. That doesn't mean that nobody pulls. Look at one year's slope towards a larger shape:

$$
s_n = \frac{\partial}{\partial \xi} \log p(y_n \mid \hat{\boldsymbol{\theta}}),
\qquad
\sum_{n=1}^{N} s_n = 0
$$ (xev-likelihood-eq-score)

A year with $s_n > 0$ wants a heavier tail, and one with $s_n < 0$ a harder ceiling.

::::{figure}
:label: fig-xev-likelihood-votes

:::{anywidget} figures/likelihood.mjs
:css: figures/start.css

{
  "figure": "votes",
  "alt": "The pull of a year on the shape against its temperature. Between 40 and 45 degrees the curve stays within one of zero. Below 39 degrees it falls to minus 3.5, and above 45 it rises steeply: 4.3 at 45.9 degrees and 12.7 at 46.6 degrees, the year 1995"
}
:::

How hard a year with a given temperature pulls on the shape. The dots are the 72 years.
::::

Most of the 72 years hardly care. 1995 pulls with 12.7, three times as hard as the next one, and all the ordinary summers together hold against it. So what happens if it hadn't been measured? Fit again without it:

| Left out | Its hottest day | Shape | 100-year level |
|---|--:|--:|--:|
| nobody | | −0.26 | 46.2 °C |
| 1995 | 46.6 °C | −0.33 | 45.7 °C |
| 2012 | 45.9 °C | −0.26 | 46.1 °C |
| 1977 | 38.4 °C | −0.22 | 46.3 °C |

**One year out of 72 moves the shape by a full standard error.** And without 1995, the "100-year level" would be lower than what 1995 and 2012 really brought. The coldest maximum matters too, in the other direction. A law with three numbers has to bend as a whole, so a cool summer in 1977 has a say in the heat of the year 2100.

:::{aside}
**A guess without a new fit.** One Newton step away from the top says what the fit would be without year $n$: subtract its slope, multiply by $\boldsymbol{\Sigma}$. For 1995 it says −0.29 instead of −0.33, so it has the right direction but not the size. For the other 71 years it's right to within 0.015. Statisticians call this the influence of a point, and people in data assimilation the sensitivity to an observation.
:::

(xev-likelihood-step-7)=
### Step 7: Ten thousand fits at once

Uses [Step 4](#xev-likelihood-step-4).

The careful Newton has a fixed number of steps and no `if`. So `jax.vmap` can run it on many records side by side: every cell of a reanalysis, or made-up records to test the method itself.

```{code-block} python
fit_all = jax.jit(jax.vmap(fit))
```

10,000 records of 72 years take about five seconds on four cores. This is the real reason to write your own optimiser for a problem this small. SciPy's is fine, but it does one record at a time.

(xev-likelihood-test)=
## Does it hold?

Here's a use for ten thousand fits. We make records from a law that we know, fit each one, and look at two things: how much the shapes scatter, and whether the error bars know about it.

::::{figure}
:label: fig-xev-likelihood-errors

:::{anywidget} figures/likelihood.mjs
:css: figures/start.css

{
  "figure": "errors",
  "alt": "A histogram of the most likely shapes of 4,000 made-up records with a known shape, and the bell curve that the typical error bar promises. With 15 years the histogram is much wider than the curve, from minus 1 to above 0.5. With 150 years the two agree and are narrow"
}
:::

The most likely shapes of 4,000 made-up records. Move the length of the record.
::::

For a law like Seville's heat, $\xi = -0.22$:

| Years | The shapes scatter by | The error bar says | A 90 % range holds the truth |
|--:|--:|--:|--:|
| 15 | ±0.26 | ±0.23 | 85 % |
| 20 | ±0.21 | ±0.19 | 86 % |
| 30 | ±0.16 | ±0.14 | 87 % |
| 72 | ±0.08 | ±0.08 | 89 % |
| 150 | ±0.05 | ±0.05 | 89 % |

With 72 years it's in good shape. With 30 the error bar is a bit too short, and with 15 it gets worse: 5 % of the records have *no* top at all, because the likelihood keeps growing towards the wall (they count as misses in the table). The average shape is also a bit too low, by 0.03 to 0.04 below 30 years, so short records invent ceilings that are too hard.

But the first column is the one to remember. With 30 years, a scatter of ±0.16 means that a harmless Gumbel can look like a law with a hard ceiling or like a heavy tail, just by luck. **The method is fine. Three decades just don't know the shape.** No optimiser can fix that. More information can, and that's the subject of [the next tutorial](#xev-shape-prior).

(xev-likelihood-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-likelihood-a1), years that are alike | the climate warms | late years all pull in the same direction | let the law move ([chapter 8](#xev-ch8)) |
| [A1](#xev-likelihood-a1), one law | a typo, or a different kind of storm | one year with a huge pull | look at that day first, before you leave it out |
| [A2](#xev-likelihood-a2), a parabola | fewer than 30 years, or a shape near −0.5 | an error bar that's too short, or a Hessian with a negative direction | a posterior with a prior on the shape ([6.2](#xev-shape-prior)) |
| there's a top | $\xi$ runs to −1 | the loss goes to minus infinity at the wall | the same, or another start ([4.4](#xev-weibull-step-5)) |
| 64-bit numbers | JAX's default of 32 bits | steps that stop a bit too early | `jax_enable_x64` |

(xev-likelihood-which)=
## Which one to use

| You want | Take |
|---|---|
| one fit, quickly | BFGS from the Gumbel start, with JAX's gradient |
| thousands of fits | the careful Newton under `vmap` |
| error bars for $\mu$, $\sigma$ and $\xi$ | the inverse Hessian, with 50 years or more |
| error bars for a return level | a profile or a posterior ([4.5](#xev-return-levels)) |
| a fit to fewer than 30 years | not this one: use a prior on the shape |
| to know if you can trust the shape | the pull of each year, and a fit without the strongest |

If you remember one thing: **the most likely shape is the opinion of your two or three most extreme years. Always check whose it is.**

Next we add what the record can't know: [a prior on the shape](#xev-shape-prior).

(xev-likelihood-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_n$ | hottest day of year $n$ | $\mathbb{R}$ | °C |
| $\mathbf{y}$ | all $N = 72$ of them | $\mathbb{R}^{N}$ | °C |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $\boldsymbol{\theta}$ | the three together | $\mathbb{R}^3$ | |
| $\mathbf{v}$, $\hat{\mathbf{v}}$ | $(\mu, \log \sigma, \xi)$, and the most likely one | $\mathbb{R}^3$ | |
| $w_n$ | the year on the scale of a standard Gumbel | $\mathbb{R}$ | — |
| $\ell$, $L$ | log-likelihood, and the loss $-\ell$ | $\mathbb{R}$ | nats |
| $\mathbf{g}$ | gradient of the loss | $\mathbb{R}^3$ | |
| $\mathbf{H}$ | Hessian of the loss | $\mathbb{R}^{3 \times 3}$ | |
| $\mathbf{Q}$, $\boldsymbol{\Lambda}$ | its directions, and the curvature along each | $\mathbb{R}^{3 \times 3}$ | |
| $\boldsymbol{\delta}$, $\alpha$ | a step, and the part of it that we take | $\mathbb{R}^3$, $(0, 1]$ | |
| $\boldsymbol{\Sigma}$, $\text{se}_j$ | covariance of $\hat{\mathbf{v}}$, and a standard error | $\mathbb{R}^{3 \times 3}$, $\mathbb{R}_{>0}$ | |
| $s_n$ | pull of year $n$ on the shape | $\mathbb{R}$ | nats |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seville-fits/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seville-fits). Source of the days: NOAA [@menne2012].
