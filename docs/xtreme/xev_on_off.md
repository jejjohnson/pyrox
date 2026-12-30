---
title: "20.2 · A source that switches on and off"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "20.2 On–off sources"
description: "An aircraft looks at a methane source twelve times in 16 days and sees it six times. How often is it on, and for how long? We put a hidden switch behind the looks and follow it through the gaps. Two errors of simple counting turn out to cancel, and one switch for all sources turns out not to be enough."
label: "xev-on-off"
date: "2026-12-30"
keywords: ["hidden Markov model", "continuous time", "CT-HMM", "persistence", "intermittency", "ascertainment", "forward filter", "methane", "Permian Basin", "pyrox-xtreme"]
abbreviations:
  CT-HMM: continuous-time hidden Markov model
---

+++ {"part": "abstract"}

A methane source goes on and off, and an aircraft looks at it now and then. When a look sees nothing, the source is off, or it was too faint, and we don't know which. We model the source as a switch in continuous time and let every look say something about it, the empty ones too. Over the Permian Basin this gives sources that are **on for 42 % of the time, in spells of 9.6 days**. Plain counting gives 43 %, but only because two errors cancel. Then we ask the model how often a source is seen again after more than five days. It says 34 %, and the record says 58. So one switch for every source isn't the whole story.

+++

(xev-on-off-problem)=
## The problem

In [20.1](#xev-detection) a leak was there, and the question was if we see it. We only used looks that are minutes apart, so that the leak had no time to stop. Now let the days pass.

Here are three of the 497 sources that the aircraft saw over the Permian Basin in spring 2024 [@cusworth2026], with every look at them:

::::{figure}
:label: fig-xev-on-off-looks

:::{anywidget} figures/on_off.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "Three rows of dots over 18 days, one for each look at a source. Source A was seen in 10 of 11 looks, B in 6 of 12 and C in 1 of 11. Most looks come in twos or fours on the same day, with gaps of up to eight days between"
}
:::

Full dots saw a plume, hollow ones didn't. Then press *Is it on?* for the answer that we work out below.
::::

Source A was seen in nearly every look and B in half of them. How much of the time was B on? You could say half. But some of the empty looks may have missed it. And the looks come in bunches: four on one day tell you less than four spread over the month.

Why does it matter? Say that an operator repairs a source after a look that saw nothing. Was it repaired, was it off anyway, or did you just miss it? And if you want the methane of a whole year, you need to know how long a leak goes on after you've flown home.

(xev-on-off-idea)=
## The idea

**ELI5: is your neighbour at home?** You walk past the house now and then and look for a light. If you see one, they're in. If you see none, they're out, or they sit in a room at the back. After some weeks you still know a lot: how often they're in, how long they stay, and that five minutes after you saw a light they're surely still there, while after a week you know nothing.

So we need three things:

- **a switch**, that turns on and off at random moments,
- **a chance to see it** when it's on, from [20.1](#xev-detection),
- **a way to carry what we know through a gap**. The longer the gap, the less a look still tells.

You met the same machine in [17.3](#xev-regimes), with a hidden switch behind the rain. There we had an event or none on each day. Here time is continuous, and the looks come whenever they come.

:::{prf:algorithm} A switch behind the looks
:label: xev-on-off-alg

**Input:** for each source, the times of its looks and what each of them gave.

1. Write down how likely each state is after a gap of any length ([Step 1](#xev-on-off-step-1)).
2. Say how likely the result of a look is in each state ([Step 2](#xev-on-off-step-2)).
3. Go from look to look: carry the state through the gap, then weigh it with the look ([Step 3](#xev-on-off-step-3)).
4. Correct for the sources that nobody ever saw ([Step 4](#xev-on-off-step-4)).

**Output:** how often a source is on, how long its spells last, and the chance that it's on at any time.
:::

(xev-on-off-model)=
## The model

(xev-on-off-step-1)=
### Step 1: Two numbers make a switch

An off source turns on at the rate $a$, and one that's on turns off at the rate $b$, both for each day. So a spell lasts $1/b$ days on average and a pause $1/a$. From these two numbers comes everything else. The share of the time on is $\pi = a / (a + b)$, and if you know that the source is on now, the chance that it's on after $\tau$ days is

$$
\begin{aligned}
&\Pr(\text{on at } \tau \mid \text{on at } 0) \\
&\quad = \pi + (1 - \pi)\, e^{-(a + b)\tau}
\end{aligned}
$$ (xev-on-off-eq-forget)

It starts at one, and falls back to $\pi$. The time $1/(a + b)$ is the memory of the source: after it, about two thirds of what you knew are gone.

::::{figure}
:label: fig-xev-on-off-switching

:::{anywidget} figures/on_off.mjs
:css: figures/start.css

{
  "figure": "switching",
  "alt": "The chance that a source is on after a sighting, which falls from 100 percent to its share of the time on, over a strip that shows when one made source is on. With spells of 9.6 days and pauses of 13 it has lost two thirds of the way after 5.5 days"
}
:::

Make spells and pauses longer or shorter, and see how fast a sighting is forgotten.
::::

A source that's on also has a size. We give it one of five rates, from 50 to 2,000 kg/h, which it keeps for as long as the spell lasts. A new spell draws a new one. So the full state is *off* or one of five levels, six states in all, and pyrox-xtreme has the closed form for the step between them.

:::{prf:assumption} The switch has no memory
:label: xev-on-off-a1
:enumerator: A1

A spell that has lasted a week is as likely to stop tomorrow as one that has just begun. The same goes for pauses.
:::

(xev-on-off-step-2)=
### Step 2: What a look says about each state

Each look $k$ hands us a number for each state: how likely is what it gave, if the source were in that state?

| The look | if it's off | if it's on at level $q$ |
|---|--:|--:|
| saw nothing | 1 | $1 - p(q, u_k)$ |
| saw a plume of $m_k$ | 0 | $p(m_k, u_k)$ times how well $m_k$ fits $q$ |

Here $p$ is the chance to see a leak from [20.1](#xev-detection-step-2). The empty look isn't a zero. **In calm air it says that a large leak is surely off. In strong wind it says very little about a small one.**

We fit the line of $p$ again, together with the switch, as the looks here tell something about it too.

(xev-on-off-step-3)=
### Step 3: Carry it, weigh it

Let $\varphi_{k-1}$ be the chance of each state after look $k - 1$. The gap to the next look is $\Delta_k$, and $P(\Delta_k)$ is the table with the chance to go from any state to any other in this time. Then

$$
\begin{aligned}
\tilde\varphi_k &= \varphi_{k-1}\, P(\Delta_k) \\
c_k &= \textstyle\sum_s \tilde\varphi_{k,s}\, e_{k,s} \\
\varphi_k &= \tilde\varphi_k \odot e_k / c_k
\end{aligned}
$$ (xev-on-off-eq-filter)

The first line carries the state through the gap, and the last one weighs it with the look, where $e_k$ is the row of the table above. It's a Kalman filter for a switch. The number $c_k$ is the chance of this look given all before it, so the log-likelihood of a source is $\sum_k \log c_k$. **There's no approximation in it, and the gaps can be anything from a minute to a year.** `OnOffRateSource.filter` and `.log_prob` do this.

(xev-on-off-step-4)=
### Step 4: Nobody lists a source that they never saw

There's a trap left. The table holds sources that were seen *at least once*. A place with a leak that was off or too faint in every look isn't in it. So our 497 sources are a lucky selection, and they look more active than sources in general.

You repair it as with the pairs of 20.1. Divide the likelihood of each source by the chance that it's in the table at all:

$$
\begin{aligned}
\ell = \sum_i \big[ &\log p(\text{looks}_i) \\
&- \log\big(1 - p(\text{all empty})\big) \big]
\end{aligned}
$$ (xev-on-off-eq-listed)

The second part comes from the same filter, run once more with every look empty.

| How often is a source on? | |
|---|--:|
| the share of the looks that saw it | 43 % |
| the switch, without Step 4 | 66 % (63 to 69) |
| **the switch, with Step 4** | **42 % (34 to 48)** |

Look at the first and the last row. Counting gets it right! But not for a good reason. It makes two errors: it counts misses as *off*, which makes the share too small, and it forgets the sources that nobody saw, which makes it too large. Here they happen to cancel. If you correct only one of them, as in the middle row, you're worse off than if you'd done nothing. **So correct both or neither.**

With both, a spell lasts 9.6 days (7.4 to 12.2) and a pause 13 (9 to 22).

:::{dropdown} Code: a switch, seen now and then

Made sources with one level, so it runs without the data. They're on for a third of the time.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import OnOffRateSource

jax.config.update("jax_enable_x64", True)
days = jnp.array([0.0, 0.01, 0.1, 6.0, 6.01, 13.0, 13.1, 17.0])  # eight looks at each source
sees = 0.8  # the chance that a look sees a source that's on
every = jnp.ones(len(days), bool)


def switch(on, off):
    """One level only, so the source is off or on."""
    return OnOffRateSource(on, off, jnp.array([1.0]), jnp.array([200.0]))


def says(seen):
    """How well each look fits a source that's off, and one that's on."""
    return jnp.stack([1.0 - seen, jnp.where(seen, sees, 1 - sees)], -1)


# 600 made sources, on for 4 days and off for 8, so a third of the time
truth = switch(1 / 8, 1 / 4)
a, b = jax.random.split(jax.random.key(3))
state = jax.vmap(lambda k: truth.simulate(k, days))(jax.random.split(a, 600))
seen = (state > 0) & (jax.random.uniform(b, state.shape) < sees)
listed = seen[seen.any(1)]  # a source that nobody ever saw isn't in the table
print(len(listed), "of 600 sources are listed, and", f"{listed.mean():.0%} of their looks saw them")


def model(correct):
    spell = numpyro.sample("spell", dist.LogNormal(1.0, 1.5))
    pause = numpyro.sample("pause", dist.LogNormal(1.0, 1.5))
    source = switch(1 / pause, 1 / spell)
    looks = jax.vmap(lambda s: source.log_prob(days, says(s), every))(listed).sum()
    if correct:
        never = source.log_prob(days, says(jnp.zeros(len(days), bool)), every)
        looks -= len(listed) * jnp.log(-jnp.expm1(never))
    numpyro.factor("looks", looks)
    numpyro.deterministic("on", spell / (spell + pause))


for correct in (False, True):
    chain = MCMC(NUTS(model), num_warmup=300, num_samples=500, progress_bar=False)
    chain.run(jax.random.key(1), correct)
    low, mid, high = np.quantile(chain.get_samples()["on"], [0.05, 0.5, 0.95])
    print("list corrected:" if correct else "list ignored:  ", f"on {mid:.0%} ({low:.0%} to {high:.0%})")
```
:::

(xev-on-off-test)=
## Does it hold?

### On made sources, yes

I made 40 records from the fitted switch, with the looks at the same times and in the same winds, and kept only the sources that were seen. Then the truth is known:

::::{figure}
:label: fig-xev-on-off-counted

:::{anywidget} figures/on_off.mjs
:css: figures/start.css

{
  "figure": "counted",
  "alt": "Three dots for how often a source is on. On made sources with a truth of 42 percent, counting gives 42, the switch without the list correction 67, and the full model 42"
}
:::

Three answers to the same question, on the record and on made sources.
::::

The full model finds 42 % (36 to 48) when the truth is 42, and spells of 9.5 days (8.0 to 10.9) when it's 9.5.

### On the real ones, not quite

Now ask the model something that nobody fitted by hand. Take each look and the one before it. If the look before saw the source, how often does this one see it too? It must depend on the gap: after minutes nearly always, and after a week as often as for any source.

::::{figure}
:label: fig-xev-on-off-gaps

:::{anywidget} figures/on_off.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "The share of looks that see a source again after a sighting, by the time between. The record goes from 76 percent below an hour to 52 percent after two and a half to five days and 58 percent beyond. The model stays close up to five days, and then says 34 percent"
}
:::

The black dots are the record. The bars are what records made by the model give.
::::

| After a sighting, seen again | Record | Model |
|---|--:|--:|
| within an hour | 76 % | 71 % (66 to 75) |
| after 1½ to 2½ days | 58 % | 62 % (56 to 70) |
| **after more than 5 days** | **58 %** | **34 % (28 to 40)** |

**After a week the model has forgotten the source, and it looks as if the real source hasn't forgotten itself.** Those that were seen once keep being seen. (Or the flights came on lucky days: more on that in 20.4.) At the same time some sources come and go within hours, and the model is a bit too calm for them (71 % where the record has 76, and 12 hours later still 70 where it has 75).

One switch can't do both. It has a single memory of 5.5 days, and that looks like a compromise between sources that nearly never stop and sources that flicker. If you've ever fitted one decorrelation time to the ocean, you know the feeling: it lies between the eddies and the seasons and describes neither.

So is there more than one kind of source? [20.4](#xev-panel-filter) tests that on sources that the fit never saw, and the answer is a clear yes. But it closes only a part of this gap. So don't trust the 9.6 days.

### What about the sizes?

The model draws a new size for each spell, and within a spell the size stays. Does it? Take half the mean square of the log-ratio of two readings of a source. Within an hour it's 0.37 in the record, and the model says 0.48 (0.41 to 0.56). After more than five days it's 0.49, and the model says 0.53 (0.39 to 0.68). So over days the model is fine, and over minutes two real readings are more alike than it thinks. It doesn't matter much for the question of on and off.

(xev-on-off-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-on-off-a1), no memory | a tank that's emptied once a day | gaps between spells that are all alike | spells with a law of their own, or the hour of the day in the rates |
| all sources are alike | a leaking valve and a flare aren't the same thing | sources that are seen again after a week too often | several kinds, in [20.4](#xev-panel-filter) |
| the looks don't care about the source | people fly back to where they saw something | more looks after a sighting | nothing, if they only use what the looks have shown. If they get a tip, model it |
| misses are independent, given the state | a building always hides one source | one source with many empty looks in calm air | a chance to be seen for each source |

(xev-on-off-which)=
## Which one to use

| You want | Use |
|---|---|
| the share of the time on, and every look sees everything | count, and correct for the list |
| the same, with misses | the switch, with both corrections |
| how long a spell lasts | the switch, and only if some gaps are shorter than a spell ([20.3](#xev-overpasses)) |
| whether it's on *now* | the filter of Step 3, in [20.5](#xev-is-it-on) |

If you remember one thing: **an empty look is data. It says "off, or too faint", and how much it says depends on the wind.** And ask how a source got into your table before you take an average of it.

(xev-on-off-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $a, b$ | how fast a source turns on, and off | $\mathbb{R}_{>0}$ | 1/day |
| $\pi$ | the share of the time on, $a / (a + b)$ | $[0, 1]$ | — |
| $\tau, \Delta_k$ | a time ahead, and the gap before look $k$ | $\mathbb{R}_{\geq 0}$ | days |
| $P(\Delta)$ | the chance to go from each state to each other one in this time | $\mathbb{R}^{6 \times 6}$ | — |
| $e_k$ | how likely look $k$ is in each state | $\mathbb{R}^6$ | — |
| $\varphi_k$ | the chance of each state after look $k$ | $\mathbb{R}^6$ | — |
| $c_k$ | the chance of look $k$, given those before | $\mathbb{R}_{>0}$ | — |
| $q$ | the rate of a level: 50, 125, 300, 750 or 2,000 | $\mathbb{R}_{>0}$ | kg/h |
| $p(m, u)$ | the chance that a leak is seen, from 20.1 | $[0, 1]$ | — |
| $m_k, u_k$ | the rate and the wind of look $k$ | $\mathbb{R}_{>0}$ | kg/h, m/s |

A reading scatters round its level with a normal law of the logarithm. If a look saw a plume without a rate, the level is left open. Each source starts in the state that it would have after a long time. The priors are weak normal laws on the logarithms, and the draws come from importance sampling round the best fit.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-looks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-looks). The plumes and the looks are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0. Their own study of the same flights asks how long the largest sources last, with other methods, and is well worth your time.
