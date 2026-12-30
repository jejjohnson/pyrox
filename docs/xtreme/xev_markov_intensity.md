---
title: "17.2 · A Markov GP intensity: Kalman for counts"
subtitle: "Extremes and events · latent intensities"
short_title: "17.2 A Markov GP intensity"
description: "A Gaussian process needs a matrix with every pair of days, and 75 years of days don't fit. Some kernels need only today's state. Then a Kalman filter walks through the record once. We make it work for counts, look for a slow memory behind the rain of Valencia, and measure when the filter's Gaussian goes wrong."
label: "xev-markov-intensity"
date: "2026-12-30"
keywords: ["Markov Gaussian process", "Kalman filter", "state-space model", "Cox process", "expectation propagation", "Laplace approximation", "counts", "Valencia", "rain", "pyrox-ssm"]
abbreviations:
  GP: Gaussian process
  EP: expectation propagation
---

+++ {"part": "abstract"}

In [17.1](#xev-cox-process) we gave the rate a hidden curve, and we took a quick way without explaining it. Here it is. For some kernels tomorrow only needs today, so we can walk through the record once, like a Kalman filter. We use it to ask if the rain of Valencia has a memory of years next to the one of days. **The months do vary more than chance. But for a memory of years we find very little.** And we check what the filter leaves out: on monthly counts almost nothing, on wet and dry days a lot.

+++

(xev-markov-intensity-problem)=
## The problem

A Gaussian process looks at all pairs of times. For the 27,394 days of [17.1](#xev-cox-process) that's a matrix of 6 GB, and to work with it takes about $7 \cdot 10^{12}$ operations. For one value of $s$ and $\ell$. A fit needs thousands of them. **How do we fit a GP to a long record?**

Oceanographers know this problem well. Nobody inverts a matrix of all sea-level tracks of all times. You keep the state of the ocean of today, move it to tomorrow, and correct it with the new data. That's a Kalman filter, and it's a GP too.

### Running example: days with rain in a month

Same station as before, but a new question. In [17.1](#xev-cox-process) the memory was 1.6 days. That's weather. But some years in Spain are dry from January to December. Is there also a slow curve, with a memory of years?

For this we don't need heavy rain. We take every *day with rain*, 1 mm or more, and count them per month: 900 months, 3.7 days on average. Per year it's 44. And the yearly counts vary 2.3 times more than chance alone would make them.

::::{figure}
:label: fig-xev-markov-intensity-curves

:::{anywidget} figures/markov_intensity.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Days with rain of each year against what the season expects, from 1950 to 2024, as black dots between 0.5 and 1.7 times. The slow curve in orange stays close to 1, with a 90 percent range of about 20 percent to each side. The fast curve jumps up and down from month to month"
}
:::

What the two curves look like when we're done.
::::

(xev-markov-intensity-idea)=
## The idea

**ELI5: a night watch on a ship.** The next officer doesn't read the whole logbook since the ship left the harbour. The last one says: "We're here, about this sure, going this way." That's enough. Everything that happened before is already in these few words.

A Markov GP works like this. The few words are a mean and a variance.

:::{prf:algorithm} A Kalman filter for counts
:label: xev-markov-intensity-alg

**Input:** the counts of each month, and the numbers of the curves.

1. Write each curve as a state that forgets a bit and gets something new ([Step 1](#xev-markov-intensity-step-1)).
2. Move the mean and the variance to the next month ([Step 2](#xev-markov-intensity-step-2)).
3. See the count, and put a Gaussian in place of what comes out ([Step 3](#xev-markov-intensity-step-3)).
4. Do it for all months, add up the surprise, and walk back once ([Step 4](#xev-markov-intensity-step-4)).

**Output:** the log-probability of the counts, and the curves with their ranges.
:::

(xev-markov-intensity-model)=
## The model

(xev-markov-intensity-step-1)=
### Step 1: Curves as a state

We add two curves to the season, and count with a Poisson law:

$$
\begin{aligned}
f_t &= b_t + g^{\text{fast}}_t + g^{\text{slow}}_t \\
y_t &\sim \text{Poisson}\left(e^{f_t}\right)
\end{aligned}
$$ (xev-markov-intensity-eq-model)

The part without curves is a level, the waves of the year $\mathbf{x}_t$, and the share $n_t$ of the month that was measured:

$$
b_t = \beta_0 + \mathbf{x}_t^\top \boldsymbol{\beta} + \log n_t - \tfrac{1}{2} \left(s_{\text{fast}}^2 + s_{\text{slow}}^2\right)
$$ (xev-markov-intensity-eq-base)

The last term is there because $e^g$ is larger than 1 on average. With it, $e^{\beta_0}$ is the mean rate.

Both have the exponential kernel of [17.1](#xev-cox-process), each with its own spread $s$ and memory $\ell$. There we saw that a path of this kernel is easy to build: a bit of the last value, plus something new. We stack the two values into a state $\mathbf{z}_t$ and write the same thing with matrices:

$$
\begin{aligned}
\mathbf{z}_t &= \mathbf{A} \mathbf{z}_{t-1} + \boldsymbol{\eta}_t, \quad \boldsymbol{\eta}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}) \\
\mathbf{A} &= \mathrm{diag}\left(e^{-\Delta / \ell_k}\right) \\
\mathbf{Q} &= \mathrm{diag}\left(s_k^2 (1 - e^{-2 \Delta / \ell_k})\right)
\end{aligned}
$$ (xev-markov-intensity-eq-state)

$\Delta$ is a month. That's not an approximation. It's the same GP, written in another way.

:::{prf:assumption} The state is enough
:label: xev-markov-intensity-a1
:enumerator: A1

If you know the state of today, the past tells you nothing more about tomorrow.
:::

The exponential kernel needs one number in the state. A smoother one needs more: a Matérn 3/2 needs two, the value and its slope. A periodic one needs many. The squared exponential would need infinitely many, so there you have to cut.

(xev-markov-intensity-step-2)=
### Step 2: Predict

Say that after last month the state has the mean $\mathbf{m}$ and the covariance $\mathbf{P}$. Before we see the new count, we move both one month on:

$$
\begin{aligned}
\mathbf{m}^- &= \mathbf{A} \mathbf{m} \\
\mathbf{P}^- &= \mathbf{A} \mathbf{P} \mathbf{A}^\top + \mathbf{Q}
\end{aligned}
$$ (xev-markov-intensity-eq-predict)

The mean goes back towards zero, and the variance grows. It's a forecast, and we get it for free.

(xev-markov-intensity-step-3)=
### Step 3: See the count

Here's the only hard part. If $y_t$ were a temperature with a Gaussian error, the law after it would be Gaussian too. But it's a count. The law of $f_t$ after a count isn't Gaussian, and a filter can only carry a mean and a variance.

So we put a Gaussian in its place. There are two ways to choose it:

- take the peak of the law and its bend there. That's **Laplace**.
- take its mean and its variance. That's **moment matching**.

::::{figure}
:label: fig-xev-markov-intensity-update

:::{anywidget} figures/markov_intensity.mjs
:css: figures/start.css

{
  "figure": "update",
  "alt": "The law of a log-rate before and after one count. For a month with 6 days with rain the exact law and both Gaussians lie nearly on top of each other. For a single wet day and a large spread the exact law is wide and leans to high rates, and the Gaussian at its peak is much narrower"
}
:::

Compare a month with a wet day. Then make the spread of the wet day small.
::::

For a month the three curves can hardly be told apart. For a wet day and a large spread they can. One day says "the rate isn't tiny" and leaves the rest open, and the law that comes out leans to one side. The peak then misses the long side, and the Gaussian there is too narrow. With a small spread the day changes nearly nothing, and all is well again.

With $\hat{m}$ and $\hat{v}$ the new mean and variance of $f_t$, and $m_f$ and $v_f$ the ones before, the state moves along:

$$
\begin{aligned}
\mathbf{k} &= \mathbf{P}^- \mathbf{h} / v_f \\
\mathbf{m} &= \mathbf{m}^- + \mathbf{k} (\hat{m} - m_f) \\
\mathbf{P} &= \mathbf{P}^- - \mathbf{k} \mathbf{k}^\top (v_f - \hat{v})
\end{aligned}
$$ (xev-markov-intensity-eq-update)

$\mathbf{h}$ adds the two curves, so here it's $(1, 1)$. And $\mathbf{k}$ is the *gain*. It decides which curve gets the blame for a wet month. The curve that is less known gets more of it.

(xev-markov-intensity-step-4)=
### Step 4: Walk through the record

Now repeat. Press *Next month* and watch it:

::::{figure}
:label: fig-xev-markov-intensity-walk

:::{anywidget} figures/markov_intensity.mjs
:css: figures/start.css

{
  "figure": "walk",
  "alt": "The last 48 months. Black dots are the days with rain. An orange band is what the filter expects before each month, and it follows the dashed season with small steps. A blue bar shows the rate after the last count. Looking back, the band is pulled to the counts of each month"
}
:::

The filter only knows the months until now, and its numbers come from 1950 to 1989. *Looking back* knows all months.
::::

Each month also gives the probability of the count that came, before we saw it. Add up their logarithms, and you have the log-probability of the whole record. That's what a fit needs:

$$
\log p(\mathbf{y}) = \sum_t \log p(y_t \mid y_1, \ldots, y_{t-1})
$$ (xev-markov-intensity-eq-evidence)

At the end we walk back once, so that each month also learns from the ones after it. That's the *smoother*.

One thing can be better. In the first walk a month got its Gaussian without knowing what comes later. **Expectation propagation**, EP, walks forwards and backwards a few times. Each time it takes a month out, looks at what all the others say, and chooses its Gaussian again. It stops when nothing moves.

:::{dropdown} Code: two memories in pyrox-ssm

`condition_nongauss` gives you a `ConditionedNonGaussMarkovGP`. It holds the curves and the log-probability, and you can take gradients of it.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pandas as pd
from pyrox.likelihoods import DistLikelihood
from pyrox_ssm import ExpectationPropagationMarkov, MarkovGPPrior, MaternSDE, SumSDE
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

# the rain of each day in Valencia, in tenths of a millimetre
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.astype(float).to_numpy() / 10, pd.to_datetime(table.DATE))
rain = rain.asfreq("D").loc["1950":"2024"]

# days with rain in each month, and the days that were measured
count = jnp.asarray((rain >= 1).resample("MS").sum().to_numpy(), float)
part = rain.notna().resample("MS").sum() / 30.4
turn = 2 * np.pi * (part.index.month.to_numpy() - 0.5) / 12
waves = np.stack([f(k * turn) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)
years = jnp.arange(len(count)) / 12

poisson = DistLikelihood(lambda f, _, data: dist.Poisson(jnp.exp(f + data["base"])))


def curves(q):
    (fast, slow), (short, long) = jnp.exp(q[7:9]), jnp.exp(q[9:11])
    kernel = SumSDE((MaternSDE(fast**2, short, order=0), MaternSDE(slow**2, long, order=0)))
    base = q[0] + waves @ q[1:7] + np.log(part.to_numpy()) - (fast**2 + slow**2) / 2
    return MarkovGPPrior(kernel, years).condition_nongauss(
        poisson, count, strategy=ExpectationPropagationMarkov(evidence="ep"), data={"base": base}
    )


@jax.jit
@jax.value_and_grad
def loss(q):
    log_s, log_l = q[7:9], q[9:11]
    prior = -((q[0] - 1.4) ** 2) / 2 - (q[1:7] ** 2).sum() / 2
    prior += (log_s - (jnp.exp(log_s) / jnp.array([1, 0.5])) ** 2 / 2).sum()
    prior -= (((log_l - jnp.log(jnp.array([0.1, 5]))) / jnp.array([1, 0.7])) ** 2).sum() / 2
    return -prior - curves(q).log_marginal_approx


start = np.r_[1.4, np.zeros(6), np.log([0.5, 0.25, 0.1, 5])]
best = minimize(lambda q: [np.asarray(v) for v in loss(q)], start, jac=True, method="L-BFGS-B").x
print("spreads", np.exp(best[7:9]).round(2), "memories in years", np.exp(best[9:]).round(2))

# the curves of the next year, after the record has ended
mean, var = curves(best).predict(years[-1] + jnp.arange(1, 13) / 12)
print("next months, times the season", np.exp(mean).round(2))
```
:::

### What comes out

| | Middle | 90 % range |
|---|--:|--:|
| fast, spread | 0.41 | 0.37 to 0.46 |
| fast, memory | **12 days** | 3 to 21 days |
| slow, spread | **0.13** | 0.05 to 0.23 |
| slow, memory | 3.4 years | 1.5 to 9.0 years |

One standard deviation of the fast curve multiplies the rate by 1.5, or divides it by that. In the next month it's almost forgotten. The slow one moves it by 13 %. Its range is wide, and the prior does a lot of the work there. Go back to the [first figure](#fig-xev-markov-intensity-curves): the slow curve hardly leaves 1.

(xev-markov-intensity-test)=
## Does it hold?

### What does the Gaussian cost?

With one or two curves we can check. The grid of [17.1](#xev-cox-process) adds up all values of the state and needs no Gaussian. For the log-probability of the record, at 40 draws from the posterior:

| Way | Error, in nats |
|---|--:|
| EP | −0.001 (−0.01 to 0.00) |
| one walk forwards | −0.004 (−0.01 to 0.00) |
| Laplace | −0.4 (−1.1 to 0.5) |

For monthly counts you can take any of them. Now the wet days of [17.1](#xev-cox-process), with a memory of 1.7 days:

| Spread $s$ | EP | Laplace |
|---|--:|--:|
| 1 | −3 | +117 |
| 4.5 | −21 | **+564** |

**564 nats too many.** If you compared this model with another one, Laplace would make you choose the hidden curve for the wrong reason. EP is off by 21, which is much better, and still more than the 3 nats we argued about in 17.1. So look at your counts first. A few events per step and a small spread are fine. Zeros and ones with a large spread aren't.

### Why not always the grid?

| Curves | Grid | One walk | EP |
|---|--:|--:|--:|
| 1 | 0.002 s | 0.004 s | 0.07 s |
| 2 | 0.06 s | 0.004 s | 0.14 s |
| 3 | 4.1 s | 0.004 s | 0.16 s |

That's one log-probability for 900 months. Each new curve multiplies the grid by about 61, since every combination needs a cell. The filter only gets a slightly larger matrix. So with one curve take the grid: it's exact, and it's the fastest too. With two you can choose. With three the grid is out, and with a state of ten numbers you couldn't even store it.

### On hidden years

As before, we fit 1950 to 1989 and score 1990 to 2024. That's 420 months, in nats over a constant rate:

| Rate | Gain |
|---|--:|
| season | 70 |
| season, new noise each month | 107 |
| season, fast curve | 107 |
| season, fast and slow curve | 106 |

The second line is a curve without any memory. It's as good as the two with one. So months do vary more than a Poisson count, but the last month doesn't tell you much about the next. **The slow curve doesn't help at all.** If you came here for a forecast of a dry year, this record can't give you one.

What does get better is the range. We forecast each hidden month from the months before it. A 90 % range from the season has 86 % of what came, and with both curves 93 %.

### But the years vary so much

Remember that yearly counts vary 2.3 times more than chance. Doesn't this need a slow curve? Let the models make records:

| Variance over mean | 1 month | 1 year | 3 years | 5 years |
|---|--:|--:|--:|--:|
| **the record** | **1.7** | **2.3** | **2.6** | **1.9** |
| season | 0.9 to 1.1 | 0.7 to 1.3 | 0.6 to 1.6 | 0.5 to 1.9 |
| fast | 1.6 to 2.2 | 1.5 to 2.9 | 1.3 to 3.4 | 1.0 to 4.0 |
| fast and slow | 1.5 to 2.4 | 1.6 to 4.8 | 1.7 to 9.8 | 1.6 to 13 |

No, it doesn't. The months vary, a year is twelve of them, and that's enough: the fast curve alone makes everything that we see. That doesn't prove that there's no slow curve. The last line fits too. But a strong one would make the numbers grow to the right, and in the record windows of five years vary no more than single years. So be careful with a run of dry years. A few dry months are enough to make one.

(xev-markov-intensity-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-markov-intensity-a1), a short state | the kernel is very smooth or periodic with many waves | a state of 20 numbers or more | cut the kernel, or use a dense GP on a short record |
| the law after a count is nearly Gaussian | zeros and ones, and a large spread | Laplace and EP disagree | EP, or the grid if there's one curve |
| events are in order of time | they lie on a map | there is no "tomorrow" | [neighbours on a map](#xev-ch12) |
| one spread for all months | winters vary more than summers | too many surprises in one season | a spread for each season |

A cheap test for the second line: compute the log-probability with Laplace and with EP. If they differ by more than what you want to compare, don't trust the first one.

(xev-markov-intensity-which)=
## Which one to use

| You have | Use |
|---|---|
| fewer than about 2000 times | a dense GP, any kernel |
| a long record and a kernel with a short state | a Markov GP |
| Gaussian errors | the plain Kalman filter, it's exact |
| counts with a few events per step | any of them, EP is the safest |
| wet or dry, yes or no | the grid for one curve, EP for more |
| many curves in space and time | [inducing states](#gp-inducing-states) |

If you remember one thing: **a Kalman filter for counts makes one approximation, a Gaussian for what each count says. Check it on your counts, not on somebody else's.**

The hidden rate of 17.1 was nearly a switch, and we made a Gaussian curve act like one. Next we use a real switch, in [17.3](#xev-regimes).

(xev-markov-intensity-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | days with rain in month $t$ | $\mathbb{N}$ | — |
| $f_t$ | the log-rate | $\mathbb{R}$ | — |
| $g^{\text{fast}}_t$, $g^{\text{slow}}_t$ | the two curves | $\mathbb{R}$ | — |
| $s_k$, $\ell_k$ | the spread and the memory of curve $k$ | $\mathbb{R}_{>0}$ | —, years |
| $\Delta$ | the step, a month | $\mathbb{R}_{>0}$ | years |
| $\mathbf{z}_t$ | the state, a value of each curve | $\mathbb{R}^2$ | — |
| $\mathbf{A}$, $\mathbf{Q}$ | how the state moves, and what is new | $\mathbb{R}^{2 \times 2}$ | — |
| $\mathbf{m}$, $\mathbf{P}$ | mean and covariance of the state. With a minus: before the count | $\mathbb{R}^2$, $\mathbb{R}^{2 \times 2}$ | — |
| $m_f$, $v_f$, $\hat{m}$, $\hat{v}$ | mean and variance of $f_t$, before and after the count | $\mathbb{R}$, $\mathbb{R}_{>0}$ | — |
| $\mathbf{h}$, $\mathbf{k}$ | the row that adds the curves, and the gain | $\mathbb{R}^2$ | — |
| $b_t$ | the log-rate without the curves | $\mathbb{R}$ | — |
| $\mathbf{x}_t$, $\boldsymbol{\beta}$, $\beta_0$ | the waves of the season, their coefficients, the level | $\mathbb{R}^6$, $\mathbb{R}^6$, $\mathbb{R}$ | — |
| $n_t$ | measured days, over the 30.4 of a mean month | $\mathbb{R}_{>0}$ | — |

The level has a normal prior with middle 1.4 and width 1, and each wave one with width 1. The priors are half-normal for the spreads, with widths 1 (fast) and 0.5 (slow). The memories are log-normal, with middles of 0.1 and 5 years, and widths of the logarithm of 1 and 0.7. All ranges are 90 %.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-hidden-rate/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-hidden-rate).
