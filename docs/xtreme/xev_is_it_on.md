---
title: "20.5 · Is it on now?"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "20.5 Is it on now?"
description: "The last three looks at a methane source saw nothing. Is it off? In calm air probably, in strong wind you can't tell. We turn the history of a source into the chance that it's on now, and check the forecasts on looks that the model never saw, against rules as simple as asking what the last look said."
label: "xev-is-it-on"
date: "2026-12-30"
keywords: ["persistence", "filtering", "forecast", "hidden Markov model", "non-detection", "Brier score", "calibration", "monitoring", "methane", "Permian Basin", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

You've looked at a source a few times and now you want to know if it's on. Every look counts, also the empty ones, and how much each one counts depends on the wind and on how long ago it was. The filter of the last tutorials does this bookkeeping. **Say you've seen a source once, and then three hourly looks saw nothing. An hour later it's on with a chance of 11 % in calm air and 54 % in strong wind.** On 1,712 looks that the model hadn't seen, its forecasts are honest, and 7 % better than saying "as in the last look". But a small regression made for this one question does as well. And for the question whom to visit first, the simplest rules were good enough.

+++

(xev-is-it-on-problem)=
## The problem

A repair team has a list of sources and one day. Some were seen a week ago, some yesterday, some many times and then no more. Which of them are on now?

Most agencies answer this with a rule. It's on if it was seen in the last look. Or its *persistence* is the share of looks that saw it, so with 6 of 12 it's on half of the time. But compare these two sources, with the same 6 of 12:

- six hits, then six empty looks, all in calm air;
- hits and empty looks in turn, the empty ones in strong wind.

The first is probably off. The second is probably on all the time, and you only miss it when it blows. The share so far can't tell them apart.

In [20.2](#xev-on-off) we built a switch and in [20.4](#xev-panel-filter) many kinds of it. Now we use them for what they're good at.

(xev-is-it-on-idea)=
## The idea

**ELI5: a friend who doesn't answer.** You call and nobody picks up. Have they gone away? If they always pick up, yes, probably. If they often miss a call, it means little. If you call three times in an hour and get no answer, that's still only one hour. And if you call again next week, last week's silence is worth nothing.

You do all of that without thinking. As a rule for a computer it's this:

- An empty look counts for much if we would have seen the source, and for little if we wouldn't.
- What a look has told us fades, fast for sources that flicker and slowly for steady ones.
- And we don't know which of the two it is, so we learn that on the way too.

:::{prf:algorithm} The chance that it's on now
:label: xev-is-it-on-alg

**Input:** the looks at one source so far, and the kinds of source from [20.4](#xev-panel-filter).

1. Run the filter once for each kind, and note how well each kind explains the looks ([Step 1](#xev-is-it-on-step-1)).
2. Weigh the kinds by that ([Step 1](#xev-is-it-on-step-1)).
3. Let each kind forget until now, and mix ([Step 2](#xev-is-it-on-step-2)).

**Output:** the chance that the source is on at any time ahead, and the chance that a look with a given wind sees it.
:::

(xev-is-it-on-model)=
## The model

(xev-is-it-on-step-1)=
### Step 1: Which kind is it, so far?

Before the first look, kind $k$ has the share $w_k$ that it has among all sources. After $n$ looks its weight is

$$
v_{nk} = \frac{w_k L_{nk}}{\sum_j w_j L_{nj}}
$$ (xev-is-it-on-eq-kind)

$L_{nk}$ is how likely the first $n$ looks are for a source of kind $k$, and the filter gives it on the way. After one sighting the steady kinds gain, since they're seen more easily. Hits on different days gain them more, and empty looks in calm air cost them a lot.

(xev-is-it-on-step-2)=
### Step 2: Is it on, some time ahead?

For each kind the filter knows $\varphi_{nk}$, the chance of each state after the last look. Let it run on for $\tau$ days without a look, as in [Step 1 of 20.2](#xev-on-off-step-1), and mix:

$$
\Pr(\text{on at } \tau) = \sum_k v_{nk} \big(1 - [\varphi_{nk}\, P_k(\tau)]_\text{off}\big)
$$ (xev-is-it-on-eq-now)

Here are four real sources. Step through them:

::::{figure}
:label: fig-xev-is-it-on-now

:::{anywidget} figures/is_it_on.mjs
:css: figures/start.css

{
  "figure": "now",
  "alt": "The chance over 18 days that a source is on. It jumps to 100 percent at every sighting and falls after it. For a source that was seen in 11 of 12 looks it stays above 60 percent between them. For one that was seen in 5 of 13 it falls much faster, and empty looks push it down in steps"
}
:::

The chance that a source is on, from every look up to then. Touch a look.
::::

A sighting takes the chance to 100 %, whatever was before. Then it falls, first fast and then slowly. The fast part is the thought that this one may flicker, and the slow part the thought that it's steady. After many hits hardly any fast part is left. **So the same model forgets one source in hours and another one in weeks, and it finds out by itself which is which.**

(xev-is-it-on-step-3)=
### Step 3: What does an empty look tell you?

Say that you've seen a source once, and now you look every hour and see nothing. How often do you have to look until you believe it?

::::{figure}
:label: fig-xev-is-it-on-empties

:::{anywidget} figures/is_it_on.mjs
:css: figures/start.css

{
  "figure": "empties",
  "alt": "The chance that a source is on, an hour after the last of a number of empty looks. Seen once, in a wind of 2 metres a second, it falls to 11 % after three looks. In 8 metres a second it is still 54 %"
}
:::

In strong wind you need many more empty looks. Then press *Seen 8 times in a row*.
::::

| On, in %, after so many empty looks | 1 | 2 | 3 | 5 |
|---|--:|--:|--:|--:|
| seen once before, wind 2 m/s | 54 | 23 | 11 | 6 |
| seen once before, wind 8 m/s | 76 | 64 | 54 | 37 |
| seen 8 times before, wind 2 m/s | 90 | 59 | 24 | 5 |
| seen 8 times before, wind 8 m/s | 93 | 81 | 62 | 28 |

All of these are for an hour after the last look, so they count a source that has come back too. In calm air three empty looks nearly settle it. In a wind of 8 m/s, not even five do. **"We looked three times and it was off" is only news if you also say what the wind was.** Ayasse and others use the same thought when they join aircraft and satellites. Before an empty look counts against a source, they work out how likely it is that the source was on anyway [@ayasse2024].

And a source with a good record gets more patience at first, as a colleague would. Later it turns round: after five empty looks in strong wind, the one with the good record is the less likely one. That's because of its size. Whoever is seen eight times in strong wind must be a large leak, and even strong wind rarely hides those. So for this one each empty look counts for more.

:::{dropdown} Code: is it on now, and tomorrow, and in a week?

Two kinds in rounded numbers and one source with six looks, so it runs without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.operators import OnOffRateSource

jax.config.update("jax_enable_x64", True)
# two kinds of source, from 20.4 in round numbers: (share, spell, pause), in days
KINDS = [(0.25, 28.0, 6.0), (0.75, 0.14, 0.9)]
chains = [OnOffRateSource(1 / p, 1 / s, jnp.array([1.0]), jnp.array([200.0])) for _, s, p in KINDS]
days = jnp.array([0.0, 6.0, 6.01, 13.0, 13.04, 13.08])
seen = jnp.array([True, True, True, False, False, False])
every = jnp.ones(len(days), bool)


def on_now(sees, ahead):
    """The chance that it's on so many days after the last look."""
    says = jnp.stack([1.0 - seen, jnp.where(seen, sees, 1 - sees)], -1)
    weight = np.array([s * np.exp(c.log_prob(days, says, every)) for (s, *_), c in zip(KINDS, chains)])
    weight = weight / weight.sum()  # which kind is it, after these looks?
    on = np.array([c.prob_on_after(c.filter(days, says, every)[-1], ahead) for c in chains])
    return weight[0], weight @ on


# three empty looks at the end: in calm air each sees 80 % of what's on, in strong wind 35 %
for name, sees in (("calm air", 0.8), ("strong wind", 0.35)):
    steady, on = on_now(jnp.full(len(days), sees), jnp.array([0.0, 1.0, 7.0]))
    print(f"{name}: steady with {steady:.0%}, on now {on[0]:.0%}, tomorrow {on[1]:.0%}, in a week {on[2]:.0%}")
```
:::

In the example three empty looks within two hours end the record. In calm air the source is on now with a chance of 4 %, and it's back to 49 % in a week. For a steady one the pause will be over by then.

(xev-is-it-on-test)=
## Does it hold?

### Forecast the next look

A chance that something is on can't be checked, because nobody knows the truth. But you can check the chance that the *next look sees it*. So take a part of the basin away, learn the kinds from the rest, and walk through the hidden sources: forecast each look from those before it. We begin after the first sighting of each source, since before that it isn't on anybody's list. That makes 1,712 forecasts, and 47 % of the looks saw the source.

The rivals are simple rules, and they learn their numbers from the same other parts. The Brier score is the mean of (forecast − result)², and small is good:

::::{figure}
:label: fig-xev-is-it-on-rules

:::{anywidget} figures/is_it_on.mjs
:css: figures/start.css

{
  "figure": "rules",
  "alt": "Brier scores of seven rules. A regression made for this question 0.170, many kinds of switch 0.173, two kinds 0.177, as in the last look 0.187, one kind 0.193, the share so far 0.197, the usual share, for all 0.250"
}
:::

Who forecasts best? The thin lines are the four parts of the basin.
::::

| Rule | Brier score | How much better many chains are |
|---|--:|--:|
| A regression made for this question | 0.170 | −2 % (−5 to 1) |
| **Many kinds of switch** | 0.173 | — |
| Two kinds | 0.177 | 2 % (1 to 4) |
| As in the last look | 0.187 | 7 % (4 to 11) |
| One kind | 0.193 | 10 % (7 to 13) |
| The share so far | 0.197 | 12 % (8 to 16) |
| The usual share, for all | 0.250 | 31 % (27 to 35) |

Three things to take from it:

- **One kind of switch isn't worth the trouble.** It's worse than "as in the last look". The kinds make the difference.
- **Many chains beat every simple rule**, but not by a mile.
- **A regression that was made for this question is just as good.** It takes the last look, how long ago it was, the share so far and the wind, and that's six numbers and no theory.

So why bother with the chain? Because the regression can answer only the question that it was trained on. It says if the next *look* will see the source. It can't say if the source is *on*, or how long the leak will last. The chain does both, and is no worse at the one thing where we can check it.

### Are the chances honest?

::::{figure}
:label: fig-xev-is-it-on-honest

:::{anywidget} figures/is_it_on.mjs
:css: figures/start.css

{
  "figure": "honest",
  "alt": "The share of looks that saw a plume against the chance that was forecast, for eight groups. They lie close to the diagonal. Where the forecast is 5, 13, 24, 39, 54, 65, 74, 84 percent, the share is 7, 13, 28, 40, 60, 66, 71, 90"
}
:::

All forecasts in eight groups, from the smallest chances to the largest.
::::

When the model says 40 %, it's about 40 %. The largest misses are 6 points, at 54 and at 84 %, and there the model was too careful.

### Whom to visit first?

Now the team. It's the morning of 17 May. We know everything up to the day before, and 213 known sources will be flown over. The model ranks them by its chance, with a usual wind, as nobody knows the day's wind yet. How many of the first 25, 50 or 100 are found on? 71 of the 213 will be.

| Visits | Many chains | Share so far | Last look first |
|---|--:|--:|--:|
| 25 | 21 | 22 | 22 |
| 50 | 37 | 37 | 38 |
| 100 | 54 | 54 | 57 |

**Here the model wins nothing.** The simple rules find as many, and it's one day only, so a difference of two or three says nothing. For a *ranking* it's enough to know that a source was seen last time and often before. The chances themselves matter when you have to decide something with them: is it worth a trip of 500 dollars, or can we tell the operator that it's off?

I find this a good result to know, if not a glorious one. Don't build a hidden Markov model to sort a list.

(xev-is-it-on-breaks)=
## When the assumptions break

| It relies on | Fails when | What you see | Then |
|---|---|---|---|
| a chance to be seen that's right | another instrument, or snow under the plume | too many empty looks explained away | the line of [20.1](#xev-detection) for each instrument |
| kinds that are the same tomorrow | somebody repairs the source | the model goes on hoping for weeks | a state *gone*, or tell it about the repair |
| looks that don't influence the source | the operator hears about the flight | the source is off right after each sighting | a rate of switching off that rises after a report |
| the list | a new source that was never seen | no forecast at all | the shares $w_k$ of all sources, and a map of the wells |

(xev-is-it-on-which)=
## Which one to use

| You want | Use |
|---|---|
| an order for the visits | the last look, then the share so far |
| the chance that the next look sees it | a regression, or the chains |
| the chance that it's on, now or in a week | the chains |
| what an empty look is worth | the chains, with the wind of that look |

If you remember one thing: **"not seen" isn't "off". It's somewhere between the two, and you can work out where.**

That ends the chapter. We began with leaks that are too small to see, went on to those that are off, and to those that nobody looks at. Every time the way out was the same: write down how a look can fail, and then use every look, also the empty ones. In [part IX](#xev-part-9) the events get a place on the map.

(xev-is-it-on-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $n$ | the number of looks so far | $\mathbb{N}$ | — |
| $w_k$ | the share of kind $k$ among all sources | $[0, 1]$ | — |
| $L_{nk}$ | how likely the first $n$ looks are for kind $k$ | $\mathbb{R}_{>0}$ | — |
| $v_{nk}$ | the chance that the source is of kind $k$, after $n$ looks | $[0, 1]$ | — |
| $\varphi_{nk}$ | the chance of each state after look $n$, for kind $k$ | $\mathbb{R}^6$ | — |
| $P_k(\tau)$ | the step from state to state in $\tau$ days, for kind $k$ | $\mathbb{R}^{6 \times 6}$ | — |
| $[\,\cdot\,]_\text{off}$ | the part of the state *off* | $[0, 1]$ | — |

The model with many kinds is the grid of 35 chains of [20.4](#xev-panel-filter). "Share so far" is pulled a little towards the usual share, by a number of looks that's chosen on the other parts. The ranges come from drawing the sources again. The four sources of the first figure and the empty looks use a fit to all sources.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-looks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-looks). The plumes and the looks are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0.
