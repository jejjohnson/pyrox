---
title: "17.1 · A GP intensity in time: a Cox process"
subtitle: "Extremes and events · latent intensities"
short_title: "17.1 A Cox process"
description: "The wet days of Valencia come in bunches, and something behind them decides when. We don't measure it. We give the log-rate a Gaussian process, read the hidden rate off the rain, and find that it explains hidden years as well as rain that brings rain."
label: "xev-cox-process"
date: "2026-12-30"
keywords: ["Cox process", "log-Gaussian Cox process", "Gaussian process", "latent intensity", "overdispersion", "Valencia", "rain", "NumPyro", "pyrox-ssm"]
abbreviations:
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

The wet days of Valencia come in bunches. In [16.4](#xev-drivers) we said that rain brings rain. Here we tell another story: something behind the rain decides when it comes, and we never see it. We give the log of the rate a Gaussian process and fit it to 947 wet days. On 35 hidden years it gains 151 nats over a constant rate. The Hawkes process gained 148. **So the same record has two stories, and it hardly tells you which one is right.**

+++

(xev-cox-process-problem)=
## The problem

In [15.2](#xev-seasonal-poisson) the rate of the rain followed the season, and every October was the same October. In [16.4](#xev-drivers) we added the lows, since we had them. But often you know that there's a driver and nobody measured it. A buoy counts the waves above 5 m, and the storms that made them passed far away before the satellites. **What do we do with a rate that moves for a reason we can't see?**

You could ignore it. Then the model thinks that events come one by one, and bursts surprise it each time.

### Running example: the wet days of Valencia

It's the record of [16.4](#xev-drivers): 75 years of daily rain, 1950 to 2024, and 947 *wet days* with 10 mm or more. We don't use the lows this time. We act as if we didn't have them, and look at them at the end.

Count the wet days in windows of some length. If they came by themselves, with a rate that only knows the season, the variance of these counts would be about their mean:

::::{figure}
:label: fig-xev-cox-process-spread

:::{anywidget} figures/cox.mjs
:css: figures/start.css

{
  "figure": "spread",
  "alt": "Variance of the counts over their mean against the length of the window, on a log axis. The record rises from 0.96 on single days to about 1.5 in windows of two weeks, and stays there up to a year. The season alone makes a flat line just below 1. The Hawkes process and the hidden rate both make a band that rises like the record"
}
:::

How uneven the counts are, for windows from a day to a year. Change the model, and touch a point.
::::

They're not. In windows of two weeks and longer the variance is about 1.5 times the mean, and the season alone makes 0.96. Now try the other two buttons. *Rain before* is the Hawkes process of [16.4](#xev-drivers), and *Hidden rate* is what we'll build here. Both have it right.

:::{aside}
**Where the data is from.** NOAA's daily rain at Valencia [@menne2012], with 306 missing days. We take the season out of the counts first, or summer and autumn alone would make them uneven.
:::

(xev-cox-process-idea)=
## The idea

**ELI5: the restaurant next to the concert hall.** Some evenings it's full, others it's empty. The waiter has never seen the programme of the concert hall. But when ten people come in within five minutes, they know: there's a concert tonight, and more will come. They read the hidden thing off the guests.

We do the same. The guests are the wet days. The programme is a curve that we never see, and we say two things about it: how much it moves, and how long it stays the same. That's a Gaussian process.

:::{prf:algorithm} Events with a hidden rate
:label: xev-cox-process-alg

**Input:** the days with an event.

1. Give the log-rate a season plus a hidden curve $g$, and $g$ a Gaussian process ([Step 1](#xev-cox-process-step-1)).
2. Work out what such a curve does to the counts ([Step 2](#xev-cox-process-step-2)).
3. Draw the curve and its numbers together from the posterior ([Step 3](#xev-cox-process-step-3)).
4. Read the hidden rate of each day ([Step 4](#xev-cox-process-step-4)).

**Output:** how much the rate moves, how long its memory is, and the rate itself with a range.
:::

(xev-cox-process-model)=
## The model

(xev-cox-process-step-1)=
### Step 1: Two layers of chance

First chance draws a curve. Then chance draws the events from this curve:

$$
\begin{aligned}
g &\sim \mathcal{GP}(0, k) \\
\lambda(t) &= \exp\left(\beta_0 + \mathbf{x}_t^\top \boldsymbol{\beta} + g(t)\right) \\
\text{events} &\sim \text{Poisson process with rate } \lambda
\end{aligned}
$$ (xev-cox-process-eq-model)

$\mathbf{x}_t$ holds the waves of the season from [15.2](#xev-seasonal-poisson). A Poisson process with a random rate is a **Cox process** [@cox1955]. With a GP in the log it's a *log-Gaussian Cox process* [@moller1998]. The exponential keeps the rate above zero, and a bump of $g$ multiplies the rate, just like a covariate does. In fact $g$ is a covariate. We only have to guess its values.

For the kernel we take the exponential one:

$$
k(t, t') = s^2 \, e^{-|t - t'| / \ell}
$$ (xev-cox-process-eq-kernel)

$s$ is the **spread**: one standard deviation of $g$ multiplies the rate by $e^s$. And $\ell$ is the **memory**: after $\ell$ days the correlation has dropped to 0.37.

::::{figure}
:label: fig-xev-cox-process-toy

:::{anywidget} figures/cox.mjs
:css: figures/start.css

{
  "figure": "toy",
  "alt": "A random rate over half a year in orange, with a dashed line at its mean of 0.12 events a day, and the events as black dots below. With a spread of zero the rate is flat and the dots are scattered. With a larger spread the dots bunch under the bumps, and with a longer memory the bumps get wider"
}
:::

Set the spread to 0 and you're back at a Poisson process. Then turn it up.
::::

:::{prf:assumption} The hidden rate doesn't care about the events
:label: xev-cox-process-a1
:enumerator: A1

$g$ goes its own way. A wet day tells us something about $g$, but it doesn't change $g$.
:::

This is where it differs from a [Hawkes process](#xev-hawkes). There a wet day *lifts* the rate. Here it only *reveals* it.

(xev-cox-process-step-2)=
### Step 2: What it does to the counts

Take a window of $D$ days with a mean rate $\bar\lambda$. The mean count is $m = \bar\lambda D$, as always. But the variance gets a second part:

$$
\begin{aligned}
\mathrm{Var}[N] = {} & m + {} \\
& \bar\lambda^2 \iint_0^D \left(e^{k(t, t')} - 1\right) \mathrm{d}t \, \mathrm{d}t'
\end{aligned}
$$ (xev-cox-process-eq-variance)

The first part is the chance of the Poisson process. The second one is the chance of the hidden rate, and it's never negative. **So a hidden rate always makes counts more uneven.** People call this *overdispersion*.

Our wet days aren't quite events, since a day can only be wet once. That cuts the peaks of the rate off and makes the counts a bit more even, which is why single days have 0.96 and not 1. So take the formula as a guide here, not as a number.

It also tells you how to read the [first figure](#fig-xev-cox-process-spread). While the window is short against the memory, the ratio of variance and mean grows with the window. Once it's many memories long, the bumps average out within a window, and the ratio stays where it is. In the record it stops growing after about two weeks. So whatever drives these wet days, it doesn't last for months.

There's a second place where the kernel shows. After a wet day, how much more often is it wet again, against what the season says?

::::{figure}
:label: fig-xev-cox-process-again

:::{anywidget} figures/cox.mjs
:css: figures/start.css

{
  "figure": "again",
  "alt": "How much more often it's wet again so many days after a wet day, against the season. The record has 5.2 after one day, 2.4 after two, about 1.6 after three and four, and about 1 from the sixth day on. The season alone is flat at 1. The Hawkes process and the hidden rate both fall from about 5 to 1 within a week"
}
:::

The memory of the record, one lag at a time.
::::

The day after a wet day is wet 5.2 times more often than the season says. After two days it's 2.4 times, and from the sixth day on nothing is left. That's a short memory. Weather, not climate.

(xev-cox-process-step-3)=
### Step 3: Fit it

We have one number a day, wet or dry. So as in [16.4](#xev-drivers) the chance of a wet day is the chance of at least one event:

$$
p(y_d = 1 \mid g_d) = 1 - e^{-\lambda_d}
$$ (xev-cox-process-eq-chance)

Nine numbers are unknown, and one more for each of the 27,394 days. NUTS can draw all of them together. But a day and the next one are nearly the same value of $g$, and NUTS is slow when its unknowns hang together. So we don't draw $g$ itself, but independent steps $\varepsilon_d$ with a standard normal law. With the exponential kernel a path is easy to build from them: today is a bit of yesterday, plus something new.

$$
g_d = e^{-1/\ell} g_{d-1} + s \sqrt{1 - e^{-2/\ell}} \, \varepsilon_d
$$ (xev-cox-process-eq-path)

For any other kernel you'd multiply $\boldsymbol{\varepsilon}$ by the Cholesky factor of the kernel matrix. It's the same trick, only slower. In [17.2](#xev-markov-intensity) we'll make much more of this shortcut.

What comes out for the 75 years:

| | Middle | 90 % range |
|---|--:|--:|
| memory $\ell$ | **1.6 days** | 1.4 to 1.8 |
| spread $s$ | **4.9** | 3.4 to 6.7 |
| level $\beta_0$ | −10.0 | −13.4 to −7.4 |

The memory is what the figure told us. But look at the spread. One standard deviation of $g$ multiplies the rate by $e^{4.9}$, more than a hundred. So this isn't a rate that goes a bit up and down. **It's nearly off, or it's on.** The next step shows it.

:::{aside}
**How we got these numbers.** On the whole record NUTS is very slow. We used a quicker way that adds up all values of $g$ instead of drawing them, day after day. It's exact up to a fine grid, and it's the subject of [17.2](#xev-markov-intensity). The code below draws the steps, on 10 years.
:::

:::{dropdown} Code: a Cox process with a GP in the log-rate

`markov_gp_innovations_sample` in `pyrox-ssm` draws the steps and builds the path, for any kernel that has such a rule. We use the last 10 years here, which takes about three minutes. Expect wider ranges than with 75 years.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS
from pyrox_ssm import MarkovGPPrior, MaternSDE, markov_gp_innovations_sample

jax.config.update("jax_enable_x64", True)

# the rain of each day in Valencia, in tenths of a millimetre
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.astype(float).to_numpy() / 10, pd.to_datetime(table.DATE))
rain = rain.asfreq("D").loc["2015":"2024"]  # the last 10 years
wet = jnp.asarray(rain.fillna(0).to_numpy() >= 10, float)
there = rain.notna().to_numpy()

days = jnp.arange(len(rain), dtype=float)
turn = 2 * np.pi * (rain.index.dayofyear.to_numpy() - 0.5) / 365.25
waves = np.stack([f(k * turn) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)


def model():
    beta = numpyro.sample("beta", dist.Normal(0, 1).expand([6]).to_event(1))
    spread = numpyro.sample("spread", dist.HalfNormal(2))
    memory = numpyro.sample("memory", dist.LogNormal(np.log(3), 1))

    # the log-rate of the wettest 3 % of the days, easier to know than the level
    high = numpyro.sample("high", dist.Normal(-1, 1.5))
    level = numpyro.deterministic("level", high - 1.88 * spread)

    # the hidden curve: order 0 is the exponential kernel
    kernel = MaternSDE(variance=spread**2, lengthscale=memory, order=0)
    g = markov_gp_innovations_sample("g", MarkovGPPrior(kernel, days))

    rate = jnp.exp(level + waves @ beta + g)
    log_prob = jnp.where(wet > 0, jnp.log(-jnp.expm1(-rate)), -rate)
    numpyro.factor("days", jnp.where(there, log_prob, 0.0).sum())


chain = MCMC(NUTS(model), num_warmup=300, num_samples=500, progress_bar=False)
chain.run(jax.random.key(0))
draws = chain.get_samples()
for name in ("level", "spread", "memory"):
    print(name, np.quantile(draws[name], [0.5, 0.05, 0.95]).round(2))
```
:::

(xev-cox-process-step-4)=
### Step 4: Read the hidden rate

The posterior has a value of $g$ for every day, so we can look at the rate that nobody measured:

::::{figure}
:label: fig-xev-cox-process-hidden

:::{anywidget} figures/cox.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Rain per day on top and below the chance of a wet day, for three autumns. The hidden chance is near zero most of the time and jumps to between 60 and 100 percent on the wet days. The season is a flat dashed line below 10 percent"
}
:::

The rain, and the chance that the model sees behind it. Touch a day.
::::

On half of all days the chance of rain is below 0.02 %. On one day in a hundred it's above 97 %. There's little in between. It looks like a switch, and the Gaussian process has to bend itself into one. We'll come back to that in [17.3](#xev-regimes).

Look at the range as well. On a wet day of October 2024 it goes from 10 % to 100 %. **One wet day is one bit.** It says that the rate wasn't tiny, and not much more. A single point can't pin down its own rate. What we learn well are the numbers behind all of them: $\ell$, $s$ and the season.

(xev-cox-process-test)=
## Does it hold?

### On hidden years

We fit 1950 to 1989 and score the wet days of 1990 to 2024. For each day the model may use the days before it. The unit is a nat, a step in the log-probability, and we count from a constant rate:

| Rate | Gain |
|---|--:|
| the season | 42 |
| hidden rate, fitted to Poisson counts | 120 |
| season and rain before ([16.4](#xev-drivers)) | 148 |
| **season and hidden rate** | **151** |
| season and lows | 172 |
| season, lows and rain before | 253 |

The hidden rate beats the season by 110 nats. That's a lot. And it's as good as the Hawkes process. But neither comes near the last line. If you can measure the driver, measure it.

The second line is a warning. It's the same model and the same score, but in the fit each day was a Poisson count of 0 or 1. That's often done with the steps of a grid. It's fine when the rate in a step is small. Here a day is a long step, the rate goes well above one, and a day can't be wet twice. This costs 32 nats.

### Hidden rate or rain before?

The two stories say different things. In one, rain makes rain. In the other, rain only tells you that the weather is on. Can 75 years tell them apart? We make 40 records with each story and fit both models to all of them:

| Records made with | Hidden rate wins | By 3.3 nats or more |
|---|--:|--:|
| a hidden rate | 18 of 40 | 4 of 40 |
| rain before | 8 of 40 | 0 of 40 |

So even when the hidden rate is true, it loses more than half of the time. On our record it wins by 3.3 nats. None of the Hawkes records gave that much, so this speaks a little for the hidden rate. But I wouldn't build anything on it. Most records of this length can't tell, and the real rain follows neither model exactly.

:::{aside}
For these fits we took the most likely numbers of both models. In the first table only the hidden rate is averaged over its posterior, and the others are at their most likely numbers, as in [16.4](#xev-drivers). So the 3.3 isn't the difference of 151 and 148.
:::

### Do made records look real?

| | Wet after wet | Months with 6 or more |
|---|--:|--:|
| **the record** | **202** | **6** |
| season | 29 to 50 | 0 to 4 |
| season, rain before | 171 to 229 | 4 to 14 |
| season, hidden rate | 163 to 249 | 5 to 17 |

A *month* is 30 days in a row here, and the middle column counts the wet days that come right after another one. The records of the hidden rate use draws from its posterior, and the others the most likely numbers, so its ranges are a bit wider for that reason alone. With the season alone you'd plan for too few busy months. The hidden rate makes rather too many: 10 in a typical record, and the real one has 6.

### Did it find the lows?

We never told the model about the lows. So here's a test that it can't cheat on. Take the dry days only, and sort them by how high the hidden chance is against the season. How often was a low near the place that brings rain to Valencia?

| Dry days, by hidden chance | A low was near |
|---|--:|
| lowest half | 1.5 % |
| next 30 % | 1.7 % |
| next 15 % | 1.7 % |
| highest 5 % | **7.0 %** |

On the top days a low is four times as common as on the others. The model found part of a driver that it has never seen. But only a part: 93 % of these days had no low near. Something else was on, or nothing was.

(xev-cox-process-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-cox-process-a1), events don't change $g$ | events trigger others, like aftershocks | bursts that start with an event, never before it | a [Hawkes process](#xev-hawkes) |
| the log-rate is Gaussian | the rate is on or off | a very large $s$ | regimes, in [17.3](#xev-regimes) |
| one memory | weather and climate both move the rate | the variance ratio keeps growing for years | a second GP with a long memory |
| the same $k$ all year | storms last longer in winter | the lag figure differs between seasons | a kernel for each season |
| a small rate in each step | long steps, or busy ones | a loss against the chance in {eq}`xev-cox-process-eq-chance` | shorter steps, or that chance |

The second line is ours.

(xev-cox-process-which)=
## Which one to use

| You have | Use |
|---|---|
| counts with a variance about their mean | [a Poisson process](#xev-homogeneous-poisson) |
| uneven counts, and you measured why | [covariates](#xev-covariate-poisson) |
| uneven counts, and you don't know why | a Cox process |
| events that cause others | a [Hawkes process](#xev-hawkes) |
| a rate that is on or off | regimes, in [17.3](#xev-regimes) |

If you remember one thing: **bunches of events have two stories, "events bring events" and "something behind them moves". A good fit of one doesn't rule out the other.**

We did cheat a bit in Step 3. We took the quick way and didn't explain it. That's next, in [17.2](#xev-markov-intensity).

(xev-cox-process-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\lambda(t)$, $\lambda_d$ | the rate, at a time and on a day | $\mathbb{R}_{>0}$ | 1/day |
| $g(t)$, $g_d$ | the hidden part of the log-rate | $\mathbb{R}$ | — |
| $k$ | the kernel of $g$ | $\mathbb{R}$ | — |
| $s$ | the spread, one standard deviation of $g$ | $\mathbb{R}_{>0}$ | — |
| $\ell$ | the memory | $\mathbb{R}_{>0}$ | days |
| $\beta_0$, $\boldsymbol{\beta}$ | the level, and the coefficients of the season | $\mathbb{R}$, $\mathbb{R}^6$ | — |
| $\mathbf{x}_t$ | the waves of the season | $\mathbb{R}^6$ | — |
| $N$, $m$ | the count in a window, and its mean | $\mathbb{N}$, $\mathbb{R}_{>0}$ | — |
| $D$ | the length of the window | $\mathbb{R}_{>0}$ | days |
| $\boldsymbol{\varepsilon}$ | the steps that a path is built from | $\mathbb{R}^{27394}$ | — |
| $y_d$ | 1 on a wet day, 0 on a dry one | $\{0, 1\}$ | — |

The priors are $\mathcal{N}(0, 1)$ for the waves, a half-normal of width 2 for $s$, and $\log \ell \sim \mathcal{N}(\log 3, 1)$. For the level we put the prior on $\beta_0 + 1.88 \, s \sim \mathcal{N}(-1, 1.5^2)$, the log-rate that 3 % of the days are above. A low is **near** if its closeness is above 0.5, that's 470 km. All ranges are 90 %.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-hidden-rate/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-hidden-rate).

