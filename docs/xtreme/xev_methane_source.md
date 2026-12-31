---
title: "24.6 · A methane source: on, off, and seen or not"
subtitle: "Extremes and events · Capstones"
short_title: "24.6 A methane source"
description: "An aircraft looked ten times at one source of methane in the Permian Basin and saw it five times. How much did it give off in 17 days? We draw its whole history from the ten looks: when it was on, at which rate, and what was missed. The answer has two humps. Then we test it on made sources and on hidden flights, and ask what a look that sees nothing means: off, hidden, or repaired?"
label: "xev-methane-source"
date: "2026-12-31"
keywords: ["methane", "Permian Basin", "super-emitter", "intermittency", "on-off source", "detection probability", "hidden Markov model", "persistence", "emission", "repair", "remote sensing", "Carbon Mapper", "pyrox-xtreme"]
abbreviations:
  HMM: hidden Markov model
---

+++ {"part": "abstract"}

A source of methane is looked at ten times in 17 days. Five looks saw a plume, five saw nothing. How much gas was it? The two usual sums say 81 tonnes, if it was always on, and 41, if it was on half of the time. We put [Chapter 20](#xev-ch20) together and draw 200 histories of the source that agree with the ten looks. Half of them give less than 18 tonnes, but the mean is 28 and the range goes from 7 to 52, with two humps: a leak that runs for weeks, or one that comes back for hours. Over all 497 sources it's 23,300 tonnes, against 33,800 for the simple sum. On made basins the histories hit the total, and the simple sum is 1.6 times too high. On real flights that we hid the histories are still too high by a fifth. And we ask what a look that sees nothing means.

+++

(xev-methane-source-problem)=
## The problem

Methane from oil and gas fields comes to a large part from few large leaks. An aircraft or a satellite flies over, sees a plume, and gives you a rate: 258 kg/h. That's one moment. What a company has to report, and what the climate gets, is a *sum*: tonnes in a month.

If you've filled gaps in satellite data, you know this problem. You have a few clear scenes, and you want the mean of the month. But here a gap isn't only a cloud. When a look sees nothing, there are three reasons:

- the source was **off**;
- it was **on, and not seen**: too small, or too much wind;
- somebody has **repaired** it.

They look exactly the same in the data. **How much did one source give off between a few looks? How sure can we be? And how many empty looks does it take until we may call it repaired?**

### Running example: ten looks at one source

The looks are from an aircraft campaign over the Permian Basin in Texas and New Mexico, from 30 April to 17 May 2024 [@cusworth2026]: 3,048 looks at 497 sources in 17 days. They're the data of [Chapter 20](#xev-ch20). We pick three sources that had ten looks each and were seen by nine, five and two of them. The middle one is our example.

::::{figure}
:label: fig-xev-methane-source-looks

:::{anywidget} figures/methane_source.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "Ten looks at a source in 17 days, as filled dots where they saw it and rings where not. The curve is the chance that it is on: 100 percent at the sightings on day 0 and day 14, and about 45 percent between them. Below are four histories that agree with the looks: two with short bursts, two with weeks of emission"
}
:::

Switch the source. The four rows at the bottom are four ways it could have been.
::::

(xev-methane-source-idea)=
## The idea

**ELI5: is the neighbour at home?** You pass your neighbour's house ten times in two weeks, and five times there's light. How many hours were they at home? "Half of the time" is a fair guess. But all five times with light were on two evenings. And sometimes they sit in the kitchen at the back, and you can't see the light. So you make up stories that fit what you saw: they were away for ten days, or they come home every evening late. Then you count the hours in each story.

One story is a **history**. We make up 200, each as likely as the model says it is, given the looks. Whatever you want to know, you compute it for each history. That's all.

:::{prf:algorithm} The sum of a source that's seen now and then
:label: xev-methane-source-alg

**Input:** for each look its time, its wind, and the plume or nothing.

1. A model for the source, and one for the look ([Step 1](#xev-methane-source-step-1)).
2. Run a filter forward through the looks, then draw backward ([Step 2](#xev-methane-source-step-2)).
3. Add up each history ([Step 3](#xev-methane-source-step-3)).
4. Test it where you know the truth ([Check](#xev-methane-source-check)).

**Output:** tonnes with a range, and the chance for each of the three reasons.
:::

(xev-methane-source-steps)=
## Step by step

(xev-methane-source-step-1)=
### Step 1: The source, and the look

Both models are finished, we only put them on top of each other. The source is the chain of [20.2](#xev-on-off), in the two kinds of [20.4](#xev-panel-filter):

:::{prf:assumption} A source is off, or on at a rate that it keeps
:label: xev-methane-source-a1
:enumerator: A1

$$
z(t) \in \{0, 50, 125, 300, 750, 2000\}
$$

in kg/h. It switches on with rate $a_k$, picks a level, and switches off with rate $b_k$. The kind $k$ is steady (a quarter of the sources, on 84 % of the time in spells of 25 days) or restless (the rest, on 14 % of the time in spells of 3 hours).
:::

The look is the one of [20.1](#xev-detection):

:::{prf:assumption} What a look gives depends on now, and only on now
:label: xev-methane-source-a2
:enumerator: A2

$$
\begin{aligned}
P(\text{seen} \mid z, u) &= p(z, u) \quad (0 \text{ if off}) \\
\log m &\sim \mathcal{N}(\log z,\, r^2)
\end{aligned}
$$

with the wind $u$, and $m$ the rate that's read when it's seen. Small leaks and strong wind make $p$ small.
:::

All numbers in it are fitted to the 3,048 looks together. From the ten looks of one source you couldn't learn how long a spell takes. And we draw them from their posterior, 200 times, so that the histories know how unsure they are.

(xev-methane-source-step-2)=
### Step 2: Forward, then backward

Uses [Step 1](#xev-methane-source-step-1).

[20.5](#xev-is-it-on) ran the filter forward to ask "is it on *now*?". For a sum over the past we need more: a whole path. The trick is old and short. Run the filter to the last look. Draw the last state. Then go back, one step at a time, and draw each state given the one that you just drew:

$$
\begin{aligned}
P(z_n = i \mid z_{n+1} = j,\ \text{looks} \le n) \\
\propto\; \alpha_n(i)\, \big[e^{G \tau_n}\big]_{ij}
\end{aligned}
$$ (xev-methane-source-eq-back)

$\alpha_n$ is what the filter knew at step $n$, and $e^{G\tau}$ the chance to go from $i$ to $j$ in the time $\tau$. If you know the Kalman smoother: that's its cousin, with drawing instead of averaging. We put a point every two hours between the looks, at which nobody looks, so that a history can also switch on and off in between.

Now look at the curve in the figure again. Between the sightings on day 0 and on day 14 it stands at about 45 %. That isn't "half on". It's the average over two kinds of histories. In 40 % of them the source is steady, and in the others it's restless.

(xev-methane-source-step-3)=
### Step 3: Add up

Uses [Step 2](#xev-methane-source-step-2).

$$
E = \int_0^{17\,\text{days}} z(t)\, \mathrm{d}t
$$ (xev-methane-source-eq-sum)

::::{figure}
:label: fig-xev-methane-source-tonnes

:::{anywidget} figures/methane_source.mjs
:css: figures/start.css

{
  "figure": "tonnes",
  "alt": "Histogram of the tonnes of methane in 200 histories of one source. For the source seen by five of ten looks it has two humps, one near 10 tonnes and one at 50. The simple sums are lines at 41 and 81"
}
:::

Switch the source.
::::

| The source | 200 histories | mean | rate × share of looks | rate, all the time |
|---|--:|--:|--:|--:|
| seen by 9 of 10 | 124 t (108 to 124) | 123 t | 149 t | 166 t |
| seen by 5 of 10 | 18 t (7 to 52) | 28 t | 41 t | 81 t |
| seen by 2 of 10 | 14 t (4 to 38) | 16 t | 8 t | 39 t |

(In the first row the median is also the highest value you see: a source that's on all the time at 300 kg/h. The six levels are coarse.)

**The sum of the middle source has two humps, and no single number describes it.** Most histories lie near 10 tonnes, with a restless source, or near 50, with a steady one. "28 ± 20" would hide that. My guess is that more looks on the same two days wouldn't help much. The looks we'd need are on days 3, 8 and 11.

Look at the last row as well. There the histories give *more* than the share of looks. Two sightings in ten, but the readings are small, near 90 kg/h, and a leak like that is missed in about every third look. So some of the empty looks are misses. And even more, the model doesn't trust two low readings. It knows that most leaks are larger, and puts the rate near 140 kg/h.

:::{dropdown} Code: the histories of one source

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.stats import norm
from pyrox_xtreme.point_processes.operators import OnOffRateSource

jax.config.update("jax_enable_x64", True)
# the numbers of Chapter 20, rounded: levels in kg/h and their weights, and (share, on, off) of each kind, in 1/day
levels = jnp.array([50.0, 125.0, 300.0, 750.0, 2000.0])
weights = jnp.array([0.13, 0.46, 0.345, 0.05, 0.015])
kinds = [(0.25, 0.17, 0.036), (0.75, 1.12, 7.25)]
sources = [OnOffRateSource(on, off, weights, levels) for _, on, off in kinds]

# the ten looks: day, what was read (kg/h, nan if nothing was seen), wind in m/s
day = [0.0125, 0.0182, 0.1158, 0.1218, 6.0066, 13.9898, 13.9956, 14.0904, 14.0965, 16.9815]
read = [np.nan, 258.3, np.nan, np.nan, np.nan, 291.7, 216.5, 110.0, 109.7, np.nan]
wind = [3.9, 3.7, 3.7, 3.6, 7.3, 4.3, 4.0, 3.8, 3.5, 1.4]


def look(m, u):
    """The chance of what a look gave, for each state: off first, then the levels."""
    half, blur, noise = 3.71 + 1.52 * np.log(u / 3.0), 0.85, 0.68
    if np.isnan(m):
        return np.r_[1.0, 1 - 0.91 * norm.cdf((jnp.log(levels) - half) / np.hypot(blur, noise))]
    return np.r_[0.0, 0.91 * norm.cdf((np.log(m) - half) / blur) * norm.pdf(np.log(m), jnp.log(levels), noise)]


# a point every two hours, at which nobody looks, so that it can switch in between
t = np.r_[day, np.arange(day[0], day[-1], 1 / 12)[1:]]
says = np.r_[[look(m, u) for m, u in zip(read, wind)], np.ones((len(t) - 10, 6))]
order = np.argsort(t)
t, says = jnp.array(t[order]), jnp.array(says[order])
gap = np.diff(t) * 24
hours = 0.5 * (np.r_[gap, 0] + np.r_[0, gap])  # that each point stands for

real = jnp.ones(len(t), bool)
weight = np.array([share * np.exp(s.log_prob(t, says, real)) for (share, *_), s in zip(kinds, sources)])
weight = weight / weight.sum()
print(f"a steady source with {weight[0]:.0%}")

rng = np.random.default_rng(0)
after = [np.asarray(s.filter(t, says, real)) for s in sources]
moves = [np.asarray(jax.vmap(s.transition_matrix)(jnp.diff(t))) for s in sources]
rates = np.r_[0.0, levels]
tonnes = []
for _ in range(1000):
    k = rng.choice(2, p=weight)
    state = np.empty(len(t), int)
    state[-1] = rng.choice(6, p=after[k][-1] / after[k][-1].sum())
    for n in range(len(t) - 2, -1, -1):  # and back, step by step
        p = after[k][n] * moves[k][n][:, state[n + 1]]
        state[n] = rng.choice(6, p=p / p.sum())
    tonnes.append((rates[state] * hours).sum() / 1000)
low, mid, high = np.quantile(tonnes, [0.05, 0.5, 0.95])
print(f"{mid:.0f} t ({low:.0f} to {high:.0f}), mean {np.mean(tonnes):.0f} t")
print("in bins of 10 t:", np.histogram(tonnes, np.arange(0, 91, 10))[0])
```

It gives 17 tonnes (7 to 51) for our source, with the two humps. The report has 18 (7 to 52), since there the numbers of the model are uncertain, too.
:::

(xev-methane-source-basin)=
### All 497 sources

::::{figure}
:label: fig-xev-methane-source-basin

:::{anywidget} figures/methane_source.mjs
:css: figures/start.css

{
  "figure": "basin",
  "alt": "Each of 497 sources as a dot: the simple sum against the mean of its histories, both in tonnes and on logarithmic scales. Sources with large simple sums lie below the diagonal and those with small ones above it"
}
:::

Point at a source.
::::

| All together, 17 days | tonnes |
|---|--:|
| the histories | 23,300 (21,400 to 25,400) |
| the histories, with 35 kinds in place of two[^kinds] | 23,900 (22,800 to 25,600) |
| rate × share of looks that saw it | 33,800 |
| rate, all the time | 63,300 |

[^kinds]: With one best set of numbers and only 40 histories, so its range is too narrow.

Half of it comes from 108 of the 497 sources. That's much less extreme than what you hear about super-emitters. But all of these *are* on the list because they were seen from the air.

Why is the simple sum too high? There are two reasons, about equally large. The first is the noise of the readings. They scatter by a factor of two, and by [A2](#xev-methane-source-a2) the mean of such readings lies 27 % above the true rate. A few much too high ones do that. The second is the list. A restless source that happened to be on during a flight is on it, and its twin that was off isn't. "Share of looks that saw it" counts the lucky look that put it there. The histories know the switching rates of *all* sources, also of those nobody saw, and expect less of a source that was seen once. It's the correction of [20.2](#xev-on-off) again, and the storm of [24.2](#xev-valencia-rain).

(xev-methane-source-check)=
## Does it hold?

**On made basins,** where we know every history: 20 of them, with the same flights in the same winds. (We don't fit the model again to each, so this checks the histories, and not the fit.)

::::{figure}
:label: fig-xev-methane-source-checks

:::{anywidget} figures/methane_source.mjs
:css: figures/start.css

{
  "figure": "checks",
  "alt": "Told over true, for three ways to sum. On made basins the histories give 1.01, the rate times the share of looks 1.57, the rate all the time 2.84. On hidden flights they give 1.21, 1.45 and 2.36"
}
:::

Look at the hidden flights, too.
::::

The histories hit the total, 1.01 times the truth (0.93 to 1.10). The simple sum is 1.57 times too high. In 88 % of the sources the truth lies in the 90 % range. The range of the *total* is a bit too narrow, though: it held the truth in 15 of 20 basins.

**On real flights.** A made basin follows our own model, so that test is a friendly one. For a harder one we hide every second day of flights, fit the rest, and predict what the hidden looks read on average, with a zero where they saw nothing. Then the other half. The histories come out at 1.21 times what was read (1.09 to 1.35), the simple sum at 1.45 (1.29 to 1.63).

**So the histories are better, and still a fifth too high.** How often a hidden look sees something comes out nearly right: 44 % told, and 42 % came. So it's mostly the rates that are too large. The model draws a new level from the same law for all sources whenever one switches on, and real sources are probably more faithful to their size than that. If you use the total of 23,300 tonnes, keep this fifth in mind. It's larger than the range in the table.

(xev-methane-source-empty)=
## What does an empty look mean?

Now to the third reason. Someone at the company says: we've repaired it. The next look sees nothing. Do you believe it?

Give each source a small chance $h$ a day to be repaired for good, and run the same filter with one more state. Start with a source that was seen four times in a row, in a wind of 3 m/s:

::::{figure}
:label: fig-xev-methane-source-empty

:::{anywidget} figures/methane_source.mjs
:css: figures/start.css

{
  "figure": "empty",
  "alt": "Three areas against the number of empty looks in a row: repaired, off for now, on but not seen. With a look a day and 3 percent repairs a day, 3 empty looks give 26 percent repaired, 68 percent off for now and 6 percent not seen. With a look a week the repaired part grows much faster"
}
:::

Change how often you look, and how often things get repaired.
::::

| 3 % repairs a day | after 2 empty looks | after 4 | after 10 |
|---|--:|--:|--:|
| one every hour | 2 % repaired | 4 % | 6 % |
| one every day | 19 % | 32 % | 61 % |
| one every week | 65 % | 87 % | 98 % |

Three things to take home. Looks in a row within hours mostly tell you what you've missed: after two empty ones, "on but not seen" still has 40 %. With a look a day it has 14 %, and after four 4 %. Ten looks in ten hours say little about a repair, since a source that's off now will be off in an hour as well. And the answer depends on $h$, which nobody can learn from 17 days. A source that takes a break for a week and a repaired one are the same thing in such data. **For a repair you don't need more looks. You need later ones.**

(xev-methane-source-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-methane-source-a1), a new spell draws a new level | each source has its own size | told is a fifth more than the hidden flights read | a size that belongs to the source, shared as in [12.2](#xev-pooling) |
| [A1](#xev-methane-source-a1), it switches at any hour | work in shifts, tanks emptied in the morning | gaps between sightings of 24 hours | a rate with a clock |
| [A2](#xev-methane-source-a2), only the noise of one reading | the wind is wrong in the same way all day | readings of one day that are all high | an error for each day |
| two kinds | many | the total moves little: 23,300 to 23,900 t | the 35 kinds of [20.4](#xev-panel-filter) |

(xev-methane-source-which)=
## Which one to use

| Your question | Take |
|---|---|
| how much did the whole field give off? | the histories, all sources in each history together |
| how much did *this* source give off? | the histogram. Don't boil it down to one number |
| you have no model and need a number today | rate × share of looks, and say that it's likely too high |
| is it on now? | [20.5](#xev-is-it-on), the filter without the way back |
| was it repaired? | another look in a week |

If you remember one thing: **a look that sees nothing is a reading, too. Give it a chance, and never a zero.**

(xev-methane-source-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $z(t)$ | the rate of the source, 0 when it's off | $\mathbb{R}_{\ge 0}$ | kg/h |
| $a_k$, $b_k$ | rate to switch on and off, for kind $k$ | $\mathbb{R}_{>0}$ | 1/day |
| $u$, $p(z, u)$ | wind, and the chance to see a rate in it | $\mathbb{R}_{>0}$, $[0, 1]$ | m/s, — |
| $m$, $r$ | rate that is read, and how far readings scatter | $\mathbb{R}_{>0}$ | kg/h, — |
| $\alpha_n$ | the filter's chance of each state after look $n$ | $[0, 1]^6$ | — |
| $G$ | the generator of the chain | $\mathbb{R}^{6 \times 6}$ | 1/day |
| $E$ | what a source gives off | $\mathbb{R}_{\ge 0}$ | t |
| $h$ | chance of a repair | $\mathbb{R}_{\ge 0}$ | 1/day |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seven-cases/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seven-cases), on top of those of [Chapter 20](#xev-ch20). The plumes and the looks are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0. All ranges are 90 % ranges.
