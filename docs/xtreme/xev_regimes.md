---
title: "17.3 · Regimes: a Markov-modulated Poisson"
subtitle: "Extremes and events · latent intensities"
short_title: "17.3 Regimes"
description: "Some rates don't move smoothly. They're off, and then they're on. We put a hidden switch behind the wet days of Valencia, follow it with a filter that has no approximation, and see if a switch explains the rain as well as a hidden curve."
label: "xev-regimes"
date: "2026-12-30"
keywords: ["Markov-modulated Poisson process", "regimes", "hidden Markov model", "forward filter", "point process", "switching", "Valencia", "rain", "wet days"]
abbreviations:
  GP: Gaussian process
---

+++ {"part": "abstract"}

In [17.1](#xev-cox-process) the hidden rate behind the rain of Valencia was nearly a switch: off for weeks, and then on. So let's use a real switch. A chain jumps between off and on, and nine out of ten events come when it's on. We can follow it day after day without any approximation. **On hidden years it's as good as the hidden curve, with two numbers that you can explain to anybody: it's on for about a day, and off for about 19.** At the end we look at what all our models of this rain still miss.

+++

(xev-regimes-problem)=
## The problem

A Gaussian process likes to move a bit up and a bit down. But a storm track is over Valencia, or it isn't. An eddy sits on your mooring, or it's gone. A volcano sleeps, or it doesn't. In all of these the rate has a few *regimes*, and it jumps between them.

In [17.1](#xev-cox-process) we used a curve anyway. To act like a switch it needed a spread of 4.9, a factor of more than a hundred for one standard deviation. And in [17.2](#xev-markov-intensity) we saw that a Gaussian filter has trouble with exactly this. **What if we take a switch from the start?**

### Running example: the wet days of Valencia

The same as in 17.1: 75 years of days, 1950 to 2024, and 947 *wet days* with 10 mm or more. Here's what we'll get at the end, for three autumns:

::::{figure}
:label: fig-xev-regimes-states

:::{anywidget} figures/regimes.mjs
:css: figures/start.css

{
  "figure": "states",
  "alt": "Daily rain of an autumn on top, and below it the chance that the switch was on during each day. The chance is 80 to 100 percent on wet days, about 45 to 65 percent on most days right before and after them, and 4 to 11 percent in dry weeks. The hidden curve of 17.1 follows the same peaks but drops to zero on dry days"
}
:::

The orange bars are the chance that it was on at some time of the day. Touch a day.
::::

(xev-regimes-idea)=
## The idea

**ELI5: the neighbour's band.** They have a rehearsal, or they don't. During a rehearsal you hear a drum now and then. When you hear one, you know: they're there. When it's quiet for five minutes, you're not sure, maybe it's a break. After an hour they've gone home. You never see them, and still you have a good idea of when they play.

The band is the state. The drums are the events. All you need to know is how long they usually play, how long they usually don't, and how often they drum.

:::{prf:algorithm} Events from a hidden switch
:label: xev-regimes-alg

**Input:** for each day, if it was wet.

1. Choose the states, their rates, and how fast the chain jumps ([Step 1](#xev-regimes-step-1)).
2. Work out what a day does to the chances of the states, with rain and without ([Step 2](#xev-regimes-step-2)).
3. Walk through the record and fit the numbers ([Step 3](#xev-regimes-step-3)).
4. Look back, to see when it was on ([Step 4](#xev-regimes-step-4)).

**Output:** the numbers of the switch, the state of each day, and forecasts.
:::

(xev-regimes-model)=
## The model

(xev-regimes-step-1)=
### Step 1: A switch and its events

The state $z(t)$ is off or on. It switches on with rate $\alpha$ and off with rate $\beta$. The events are a Poisson process, with a small rate $\lambda_0$ when it's off and a large one $\lambda_1$ when it's on. All of this fits into two matrices:

$$
\begin{aligned}
\mathbf{G} &= \begin{pmatrix} -\alpha & \alpha \\ \beta & -\beta \end{pmatrix} \\
\mathbf{\Lambda} &= \mathrm{diag}(\lambda_0, \lambda_1)
\end{aligned}
$$ (xev-regimes-eq-model)

It stays on for $1 / \beta$ days on average, and off for $1 / \alpha$. This is a **Markov-modulated Poisson process**. Play with it:

::::{figure}
:label: fig-xev-regimes-toy

:::{anywidget} figures/regimes.mjs
:css: figures/start.css

{
  "figure": "toy",
  "alt": "A line that jumps between off and on over 180 days, with a shaded block for each time that it's on, and dots for the events below. Events come in groups under the blocks. Some short blocks have no event at all"
}
:::

Make the time on short, and count how often nothing comes.
::::

If the switch is on for a short time, it's often gone before anything happens. You'll never know about these.

Rain also has a season. We put it into the switching on, $\alpha_d = \alpha \exp(\mathbf{x}_d^\top \boldsymbol{\beta})$, with the same three waves of the year as before. So October has more spells, and each one is like any other.

:::{prf:assumption} The switch has no clock
:label: xev-regimes-a1
:enumerator: A1

The chance to jump in the next hour depends on the state, and not on how long it has been there.
:::

(xev-regimes-step-2)=
### Step 2: What a day does

We only see wet or dry, once a day. In between, the switch can jump more than once. That's fine. The matrix exponential adds up all the ways to do it:

$$
\begin{aligned}
\mathbf{A} &= \exp(\mathbf{G}) && \text{any day} \\
\mathbf{D} &= \exp(\mathbf{G} - \mathbf{\Lambda}) && \text{a dry day} \\
\mathbf{W} &= \mathbf{A} - \mathbf{D} && \text{a wet day}
\end{aligned}
$$ (xev-regimes-eq-day)

Entry $(i, j)$ of $\mathbf{D}$ is the probability to go from state $i$ to state $j$ in one day *and* to have no event. What's left over is a wet day.

There's nothing approximate here. No grid as in 17.1, no Gaussian as in 17.2. That's the nice side of a state with two values.

(xev-regimes-step-3)=
### Step 3: Walk through the record

Let $\boldsymbol{\pi}$ be a row with the chances of off and on, at the end of yesterday. Multiply it with the matrix of what came today:

$$
\begin{aligned}
\tilde{\boldsymbol{\pi}} &= \boldsymbol{\pi}_{d-1} \mathbf{W}_d \quad \text{or} \quad \boldsymbol{\pi}_{d-1} \mathbf{D}_d \\
p_d &= \tilde{\pi}_0 + \tilde{\pi}_1 \\
\boldsymbol{\pi}_d &= \tilde{\boldsymbol{\pi}} / p_d
\end{aligned}
$$ (xev-regimes-eq-filter)

$p_d$ is the probability of what came, given all days before. A missing day takes $\mathbf{A}$. Add up $\log p_d$ and you have what a fit needs. It's the Kalman filter of [17.2](#xev-markov-intensity), with two chances in place of a mean and a variance.

What comes out for the 75 years:

| | Middle | 90 % range |
|---|--:|--:|
| on, days | **1.2** | 0.9 to 1.5 |
| off, days | **19** | 15 to 26 |
| events a day, when on | 0.70 | 0.52 to 0.97 |
| events a day, when off | 0.004 | 0.0005 to 0.009 |
| share of the time that it's on | 6 % | 4 to 8 % |

A front passes in about a day, so this makes sense. And look at the numbers together: with these, 55 % of the times that it's on end without any wet day. **The model says that most chances for heavy rain come to nothing.**

:::{aside}
We draw the ten numbers from their posterior as in 17.1, with weighted draws around the peak.
:::

:::{dropdown} Code: fit the switch, and make events with it

The first part is the day-by-day filter from above, with slightly simpler priors than ours. If you know the time of each event, `MarkovModulatedPoisson` has the same chain without days. It has two states, and no event when it's off.

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy.linalg import expm
from pyrox_xtreme.point_processes.operators import MarkovModulatedPoisson
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

# the rain of each day in Valencia, in tenths of a millimetre
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.astype(float).to_numpy() / 10, pd.to_datetime(table.DATE))
rain = rain.asfreq("D").loc["1950":"2024"]
known, wet = rain.notna().to_numpy(), (rain >= 10).to_numpy()
day = rain.index.dayofyear.to_numpy() - 1
turn = 2 * np.pi * np.arange(366) / 365.25
waves = np.stack([f(k * turn) for k in (1, 2, 3) for f in (np.cos, np.sin)], 1)


def of_a_day(q):
    """For each day of the year: all moves of the chain, and those without an event."""
    rates = jnp.exp(q[:2])  # off, on
    up, down = jnp.exp(q[2] + waves @ q[4:]), jnp.exp(q[3])

    def day_of_year(a):
        g = jnp.array([[-a, a], [down, -down]])
        return expm(g), expm(g - jnp.diag(rates))

    return jax.vmap(day_of_year)(up)


@jax.jit
@jax.value_and_grad
def loss(q):
    every, dry = of_a_day(q)

    def step(now, seen):
        d, is_wet, is_known = seen
        no_event, any_day = now @ dry[d], now @ every[d]
        after = jnp.where(is_wet, any_day - no_event, no_event)
        after = jnp.where(is_known, after, any_day)
        return after / after.sum(), jnp.log(after.sum())

    log_p = jax.lax.scan(step, jnp.array([0.95, 0.05]), (day, wet, known))[1].sum()
    middle = jnp.array([-5, -0.5, -3, -0.5])
    return ((q[:4] - middle) ** 2).sum() / 8 + (q[4:] ** 2).sum() / 2 - log_p


start = np.r_[-5, -0.5, -3, -0.5, np.zeros(6)]
best = minimize(lambda q: [np.asarray(v) for v in loss(q)], start, jac=True, method="L-BFGS-B").x
low, high, up, down = np.exp(best[:4])
up *= np.exp(waves @ best[4:]).mean()  # the mean over the year
print(f"rate off {low:.4f} and on {high:.2f} a day, on for {1 / down:.1f} days, off for {1 / up:.0f}")

# when you know the times of the events, pyrox has the same chain without the day grid
source = MarkovModulatedPoisson(up, down, high, observation_window=365.0)
times, mask, _ = source.sample(jax.random.key(1), max_events=200)
print(int(mask.sum()), "events in a made year, log-probability", source.log_prob(times, mask))
now = source.filter_state(times, mask)  # at the end of the year
for days in (1.0, 7.0, 30.0):
    print(f"an event in the next {days:.0f} days: {1 - jnp.exp(source.log_prob_no_event(now, days)):.2f}")
```
:::

(xev-regimes-step-4)=
### Step 4: Look back

On the evening of a wet day the filter is nearly sure that it was on. But was it on yesterday too? For this we walk back once, as with the smoother. That's the [first figure](#fig-xev-regimes-states). A day before a wet one has a chance of about one half, although it was dry. The line is another question: the chance that such a day is *wet*, from the curve of 17.1.

Forecasts are easy as well. The chance of nothing in the next $\tau$ days is

$$
\Pr(\text{no event in } \tau) = \boldsymbol{\pi}_d \, e^{\tau (\mathbf{G} - \mathbf{\Lambda})} \, \mathbf{1}
$$ (xev-regimes-eq-ahead)

as long as the season doesn't change much on the way.

(xev-regimes-test)=
## Does it hold?

### On hidden years

We fit 1950 to 1989 and score each day of 1990 to 2024, given the days before it. In nats over a constant rate:

| Rate | Gain |
|---|--:|
| season | 42 |
| **two states, season in the switching** | **147** |
| two states, season in both rates | 148 |
| three states, season in the switching | 148 |
| three states, season in the rates | 150 |
| rain before, [16.4](#xev-drivers) | 148 |
| hidden curve, [17.1](#xev-cox-process) | 151 |

The regimes are here at their most likely numbers. For the first one we also did it with 200 draws, and it stays at 147.

All but the first are within 4 nats of each other. In [17.1](#xev-cox-process) we saw that a record like this one can't tell the curve from the Hawkes process, which are 3 nats apart. We didn't repeat that test here, but I wouldn't choose a model for 4 nats either. And a third state brings only one or two. So take the simplest one. Two states have the advantage that you can say them in a sentence.

### Does it find its own numbers?

With hidden things you should always ask this. We take the most likely numbers, make 40 records of 75 years, and fit each of them again:

| | Put in | Found, 90 % of the records |
|---|--:|--:|
| on, days | 1.13 | 0.91 to 1.38 |
| off, days | 19 | 15 to 23 |
| events a day, when on | 0.70 | 0.55 to 0.88 |
| events a day, when off | 0.004 | 0.001 to 0.006 |

It does. My worry was that on for longer with fewer events looks the same as on for shorter with more. The length of this record is enough to tell them apart.

### After dry days

Here's a test that isn't a sum over everything. Take all days of the hidden years, and sort them by how long ago the last wet day was. How often was the next one wet?

::::{figure}
:label: fig-xev-regimes-dry

:::{anywidget} figures/regimes.mjs
:css: figures/start.css

{
  "figure": "dry",
  "alt": "Chance of a wet day against the days since the last wet one, for 1990 to 2024. Black dots with ranges fall from 22 percent after one day to 6.5 percent after two, 6.1 after three to four, and 2 to 3.5 percent later. The regimes, the hidden curve and the Hawkes process follow them, except at three to four days, where they say about 4 percent. The season alone stays between 3 and 4 percent"
}
:::

Dots: what came, with a 90 % range. Change the model and look at 3–4 days.
::::

The regimes say 21 % after one day, and 22 % came. After two weeks and more they're right too. But **after 3 to 4 days 6.1 % of the days were wet, and the regimes said 3.6 %.** The Hawkes process and the hidden curve have the same hole.

My guess is that lows like to come in trains, one every few days. A switch without a clock can't do that. When it's off it has forgotten everything. We looked at seven groups of days, so one of them can be off by chance. But it's the first thing I'd try next.

### Did it find the lows?

As in 17.1, we ask if the state knows about the lows of [16.4](#xev-drivers), which it has never seen. Take only dry days. On the 5 % of them with the highest chance to be on, there was a low close by on 7.3 % of the days. On the others it was 1.4 to 1.9 %. That's nearly five times as often. It's something, but most of these days don't have a low.

(xev-regimes-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-regimes-a1), no clock | spells have a typical length, or come in trains | wrong chances some days after an event | more states in a row, or a [renewal process](#xev-renewal) for the spells |
| a few states | the rate also moves smoothly | more and more states, each a bit better | the hidden curve of [17.1](#xev-cox-process) |
| the season is only in the switching | winter spells last longer | spells too long in summer | the season in $\beta$ too |
| events don't push others | one event brings the next | the switch turns on at each event | [Hawkes](#xev-hawkes) |

(xev-regimes-which)=
## Which one to use

| You have | Use |
|---|---|
| a rate that's off or on | two states |
| exact times of the events | `MarkovModulatedPoisson` |
| wet or dry for each day | the matrices of [Step 2](#xev-regimes-step-2) |
| a rate that moves smoothly, few events per step | [17.1](#xev-cox-process), the grid |
| a rate that moves smoothly, many events per step | [17.2](#xev-markov-intensity), the Kalman filter |
| an idea of the state from somewhere else | put it in as a covariate, as in [16.4](#xev-drivers) |

If you remember one thing: **when a hidden curve wants a huge spread, it's trying to be a switch. Then use one: it's exact, it's fast, and its numbers are days.**

All the hidden rates so far get new surprises all the time. Next we try the opposite: everything is decided at the start, and then it follows an equation. That's [17.4](#xev-latent-ode).

(xev-regimes-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $z(t)$ | the state | off, on | — |
| $\alpha$, $\beta$ | the rates of switching on and off | $\mathbb{R}_{>0}$ | 1/day |
| $\alpha_d$ | $\alpha$ on day $d$, with the season | $\mathbb{R}_{>0}$ | 1/day |
| $\lambda_0$, $\lambda_1$ | the rates of the events when it's off and on | $\mathbb{R}_{>0}$ | 1/day |
| $\mathbf{G}$, $\mathbf{\Lambda}$ | how the chain jumps, and the rates of the events | $\mathbb{R}^{2 \times 2}$ | 1/day |
| $\mathbf{A}$, $\mathbf{D}$, $\mathbf{W}$ | what any, a dry and a wet day do to the chances | $\mathbb{R}^{2 \times 2}$ | — |
| $\boldsymbol{\pi}_d$ | the chances of off and on at the end of day $d$ | $[0, 1]^2$ | — |
| $p_d$ | the probability of what came on day $d$ | $[0, 1]$ | — |
| $\tau$ | the length of a forecast | $\mathbb{R}_{>0}$ | days |
| $\mathbf{x}_d$, $\boldsymbol{\beta}$ | the waves of the season and their coefficients | $\mathbb{R}^6$ | — |

$\boldsymbol{\beta}$ in bold are the coefficients of the season, and $\beta$ is the rate of switching off. The priors of the logarithms are normal: $-5 \pm 2$ for $\lambda_0$, $-0.5 \pm 1.5$ for the step up to $\lambda_1$, $-1.5 \pm 1.5$ for the switching, $0 \pm 1$ for the waves. "Off for 19 days" is the time that it's off in a year, over the number of times that it goes on. The lengths that you see in a figure are longer or shorter by chance, since they follow an exponential law. All ranges are 90 %.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-hidden-rate/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-hidden-rate).
