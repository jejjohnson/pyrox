---
title: "20.4 · Many sources at once"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "20.4 A panel filter"
description: "We have 497 methane sources, each with a handful of looks at its own times. None of them says much alone. One filter runs over all of them at once, and together they show two kinds of source: a few steady ones that carry most of the methane, and many that flicker."
label: "xev-panel-filter"
date: "2026-12-30"
keywords: ["panel data", "forward filter", "hidden Markov model", "mixture", "heterogeneity", "masking", "vmap", "cross-validation", "methane", "Permian Basin", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

One switch for every source failed in [20.2](#xev-on-off): real sources are seen again after a week far too often. Maybe sources differ. But with some six looks at each, how would you find out how? You fit all of them together. A panel filter runs over all 497 sources in one go, with looks at different times and different numbers of them. We find **two kinds: steady sources that are on for 83 % of the time, and flickering ones with 14 % and spells of a few hours**. Of all sources that emit now and then, a quarter are steady, and these carry two thirds of the methane. On parts of the basin that the fit never saw, two kinds beat one clearly. A whole range of kinds is better still.

+++

(xev-panel-filter-problem)=
## The problem

In [20.2](#xev-on-off) we gave all sources the same switch, on for 42 % of the time in spells of 9.6 days. It couldn't explain why a source that was seen last week is seen again so often.

The way out is easy to say: let the sources differ. But look at what we have. Each source has 1 to 15 looks, six in the middle. Nobody fits two switching rates to six looks. And there are 497 of them, all with their own times.

::::{figure}
:label: fig-xev-panel-filter-table

:::{anywidget} figures/panel_filter.mjs
:css: figures/start.css

{
  "figure": "table",
  "alt": "A table with 497 rows and 15 columns. The first cells of each row are filled with blue where a look saw a plume and grey where it didn't, and the rest of the row is empty. Sorted by kind, the upper rows are nearly all blue and the lower ones mostly grey"
}
:::

Every row is a source, every column one of its looks. Sort it, and you see the kinds that we'll find.
::::

Statisticians call such a table a panel: many short records of the same sort. Your Argo floats are one, and so are patients with a few visits each.

(xev-panel-filter-idea)=
## The idea

**ELI5: a class of pupils.** A teacher gives each of 500 pupils a handful of questions. You can't grade one pupil well from six answers. But all together they tell you that there are two groups, one that knows nearly everything and one that guesses. And once you know the groups, six answers are enough to say in which one a pupil probably is.

That's what we do here. The kinds are learned from everybody, and each source is then placed among them. It's the same thought as in the hierarchical models of [12.2](#xev-pooling), with groups in place of a smooth law.

And to make it fast, we don't go source by source. The filter of [20.2](#xev-on-off-step-3) is a loop over looks. All sources take their first step together, then their second one, and so on. A source that has run out of looks just waits.

:::{prf:algorithm} A panel filter with kinds
:label: xev-panel-filter-alg

**Input:** a table with the times of the looks and what each gave, filled up to one length, and a mask that says which places are real.

1. Run one filter over all rows at once ([Step 1](#xev-panel-filter-step-1)).
2. Do it once for each kind of source, and mix ([Step 2](#xev-panel-filter-step-2)).
3. Choose the number of kinds on sources that the fit never saw ([Step 3](#xev-panel-filter-step-3)).

**Output:** the kinds, how common each one is, and for each source the chance of each kind.
:::

(xev-panel-filter-model)=
## The model

(xev-panel-filter-step-1)=
### Step 1: One filter, all rows

The longest record has 15 looks. So make a table of 497 × 15 places, put in the 3,048 real looks, and mark the other places as empty. That's 7,455 places, and more than half of them are air.

What should the filter do at an empty place? Nothing at all:

$$
\begin{aligned}
\text{real:} \quad & \varphi_k \propto \big(\varphi_{k-1} P(\Delta_k)\big) \odot e_k \\
\text{empty:} \quad & \varphi_k = \varphi_{k-1}, \quad \log c_k = 0
\end{aligned}
$$ (xev-panel-filter-eq-mask)

An empty place isn't an empty *look*. An empty look saw nothing, and that's news. An empty place says nothing, not even that time has passed. And a flight with clouds is a third thing: time passes, and the look fits every state alike ($e_k = 1$). **Mix these three up and the answer is wrong without any error message.**

`panel_forward_filter` handles all three, and `jax.vmap` runs it over the rows. On four cores the whole table takes about 2 ms, and source by source it's 22. A fit needs some hundreds of these, with their gradients.

(xev-panel-filter-step-2)=
### Step 2: A chain for each kind

Say there are $K$ kinds, each with its own rates $a_k, b_k$, and that a share $w_k$ of all sources is of kind $k$. For source $i$ let $L_{ik}$ be the likelihood of its looks if it were of kind $k$. That's one run of the filter. And let $D_{ik}$ be the chance that such looks see a source of this kind at least once, as in [Step 4 of 20.2](#xev-on-off-step-4). Then

$$
\begin{aligned}
\log p(\text{looks}_i) = &\log \sum_k w_k L_{ik} \\
&- \log \sum_k w_k D_{ik}
\end{aligned}
$$ (xev-panel-filter-eq-mix)

The second part matters even more than before. A source that flickers is easily missed in all looks, and one that's steady nearly never. So the steady ones are over-represented in the table, and $w_k$ is the share among *all* sources and not among those on the list.

Afterwards Bayes places each source: the chance that it's of kind $k$ is $w_k L_{ik}$, divided by the sum over all kinds.

:::{prf:assumption} A source stays what it is
:label: xev-panel-filter-a1
:enumerator: A1

It belongs to one kind for the whole record, and nobody repairs a steady one.
:::

| | Steady | Flickering |
|---|--:|--:|
| on for this share of the time | 83 % (69 to 91) | 14 % (9 to 18) |
| a spell lasts | 28 days (15 to 55) | 3.3 hours (2.1 to 5.1) |
| a pause lasts | 5.7 days (2.3 to 19) | 21 hours (13 to 34) |
| share of all sources | 25 % (19 to 33) | 75 % (67 to 81) |
| share of the methane | 67 % (60 to 74) | 33 % (26 to 40) |

**So the single switch of 20.2 with its 9.6 days described nobody.** Most sources flicker, with spells of some hours. A quarter of them are on most of the time, and as they are on so much more, they carry most of the methane. If you had to send somebody to repair them, you'd know where to begin.

By the way, the line that hides small leaks is fitted again here, now with all looks. In 3 m/s the chance is half of its best at 41 kg/h, and that rate goes with the wind to the power 1.5. In [20.1](#xev-detection), from the pairs alone, it was 49 and 1.4. Two ways, one answer. With a single kind it had been 71 and 0.9, so the wrong switch had bent the line too.

::::{figure}
:label: fig-xev-panel-filter-kinds

:::{anywidget} figures/panel_filter.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "Dots by the number of looks and the number that saw a plume. Those near the diagonal are blue, for steady, and those near the bottom orange, for flickering. Sources with one or two looks lie between the two colours"
}
:::

Each dot is one or more sources, by how many looks they had and how many of these saw something.
::::

Most of them can't be placed for sure. Only 35 % have a kind with more than 95 %. With two hits minutes apart and nothing else, you just don't know. That's honest, and the fit doesn't need to know either. It uses the whole mixture.

(xev-panel-filter-step-3)=
### Step 3: How many kinds?

More kinds always fit better. So hide a part of the basin, fit to the rest, and score the hidden sources. We cut the 497 sources into four parts from west to east, with as many looks in each, and hide each part once. The unit is nats: one nat more means that the hidden looks were 2.7 times as likely.

::::{figure}
:label: fig-xev-panel-filter-how-many

:::{anywidget} figures/panel_filter.mjs
:css: figures/start.css

{
  "figure": "how_many",
  "alt": "Gains on hidden sources, in nats. Two kinds over one: 94, with a range from 62 to 126 and all four parts to the right of zero. Three over two: 20, from 6 to 33, with one part to the left. A grid of 35 kinds over two: 32, from 18 to 47, with all parts to the right"
}
:::

Dots to the right of the line mean that the larger model wins on sources that it never saw.
::::

| | Gain on hidden sources, nats |
|---|--:|
| two kinds, over one | **94 (62 to 126)** |
| three kinds, over two | 20 (6 to 33) |
| a grid of 35 kinds, over two | **32 (18 to 47)** |

Two kinds win clearly, in every part. The third one adds less, and loses in one of the four parts.

And the last row? There we didn't look for the best kinds at all. We put 35 of them on a grid, from nearly always off to nearly always on and with memories from six minutes to twelve days, and fitted only how common each one is. **That's better than two kinds, by 32 nats, and in every part.** So the two kinds are a good way to talk about the sources, and probably not how nature does it. There's a whole range between a valve that's stuck open and a tank that burps.

:::{dropdown} Code: a panel with two kinds

Made sources, so it runs without the data. The two `vmap`s are the whole trick: one over the rows, one over the kinds.

```python
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.optimize import minimize
from jax.scipy.special import logsumexp
from pyrox_xtreme.point_processes.operators import OnOffRateSource
from pyrox_xtreme.point_processes.primitives import panel_forward_filter

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
S, K, sees = 500, 12, 0.8  # sources, places in the table, the chance to see one that's on

# every source has its own number of looks at its own times, padded to one table
real = np.arange(K) < rng.integers(2, K + 1, S)[:, None]
days = jnp.asarray(np.sort(np.where(real, rng.uniform(0, 18, (S, K)), 99.0), 1))
real = jnp.asarray(real)


def kinds(q):
    """Two chains: the logit of the time on, and the logarithm of how fast they forget."""
    on, pace = jax.nn.sigmoid(q[:2]), jnp.exp(q[2:4])
    one = lambda a, b: OnOffRateSource(a, b, jnp.array([1.0]), jnp.array([200.0]))
    return jax.vmap(one)(pace * on, pace * (1 - on))


def filtered(source, days, says, real):
    return panel_forward_filter(
        source.generator(), source.stationary_state_probs(), days, says, real,
        transition_fn=source.transition_matrix,
    )[0]


def loglik(q, seen):
    """Rows of the table with one vmap, kinds with another."""
    says = jnp.stack([1.0 - seen, jnp.where(seen, sees, 1 - sees)], -1)
    never = jnp.broadcast_to(jnp.array([1.0, 1 - sees]), says.shape)
    rows = jax.vmap(filtered, (None, 0, 0, 0))
    by_kind = lambda e: jax.vmap(lambda source: rows(source, days, e, real))(kinds(q))
    share = jax.nn.log_sigmoid(jnp.array([q[4], -q[4]]))[:, None]
    listed = logsumexp(jnp.log(-jnp.expm1(by_kind(never))) + share, 0)
    return logsumexp(by_kind(says) + share, 0) - listed


# 40 % of the sources are on 80 % of the time and slow, the others 15 % and fast
truth = jnp.array([1.39, -1.73, np.log(0.2), np.log(8.0), np.log(0.4 / 0.6)])
kind = jnp.asarray((rng.random(S) > 0.4).astype(int))
source = jax.tree.map(lambda a: a[kind], kinds(truth))
state = jax.vmap(lambda s, k, t: s.simulate(k, t))(source, jax.random.split(jax.random.key(0), S), days)
seen = (state > 0) & (jnp.asarray(rng.random((S, K))) < sees) & real
use = seen.any(1)

loss = lambda q: -(use * loglik(q, seen)).sum() + 0.5 * ((q / 3) ** 2).sum()
found = minimize(loss, jnp.array([1.0, -1.0, -2.0, 2.0, 0.0]), method="BFGS").x
for name, q in (("true ", truth), ("found", found)):
    on, memory = jax.nn.sigmoid(q[:2]), 24 / jnp.exp(q[2:4])
    print(name, f"on {on[0]:.0%} and {on[1]:.0%}, memory {memory[0]:.0f} h and {memory[1]:.0f} h,",
          f"share of the slow kind {jax.nn.sigmoid(q[4]):.0%}")
```
:::

(xev-panel-filter-test)=
## Does it hold?

Back to the question that broke 20.2. How often is a source seen again, by the time between two looks?

::::{figure}
:label: fig-xev-panel-filter-gaps

:::{anywidget} figures/panel_filter.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "The share of looks that see a source again after a sighting, by the time between, with the ranges of three models. With many kinds the model says 72 percent within an hour and falls to 40 percent after more than 5 days, where the record is at 76 and 58"
}
:::

Try the three models on the gap of more than five days.
::::

| After a sighting, seen again | Record | One kind | Two kinds | Many kinds |
|---|--:|--:|--:|--:|
| within an hour | 76 % | 71 % (66 to 75) | 77 % (73 to 81) | 72 % (67 to 75) |
| after 1½ to 2½ days | 58 % | 62 % (56 to 70) | 56 % (50 to 64) | 59 % (51 to 66) |
| after more than 5 days | 58 % | 34 % (28 to 40) | 40 % (33 to 45) | 40 % (34 to 46) |

It's better, and it's still not right. After more than five days the kinds still say 40 %, and the record says 58 %. That's a quarter of the gap closed, and no more.

What could it be? The first suspect is the record itself. There are 13 flights only, so each long gap joins the same few days for many sources at once, and if one of these days was a busy one, all of them show it. Our ranges don't know this. And how many are seen again does differ a lot from day to day. The second suspect is the crew. If they went back to the sources that looked alive, those are not a fair sample. We can't tell the two apart with this record, so be careful with what the model says about next week.

(xev-panel-filter-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-panel-filter-a1), a source stays what it is | somebody repairs it, or a well is new | hits up to a day, and none from then on | a third state, *gone*, that nobody leaves |
| sources don't influence each other | one compressor feeds ten sites | neighbours that go on together | a shared term for each site |
| the kinds are the same everywhere | another basin | a part of the map that's hard to forecast when hidden | shares that differ by place |

(xev-panel-filter-which)=
## Which one to use

| You have | Use |
|---|---|
| one source with hundreds of looks | its own switch, as in [20.2](#xev-on-off) |
| many sources with few looks each | a panel filter with kinds |
| the wish to *explain* the sources | two kinds |
| the wish to *forecast* them | a grid of kinds, which is as easy and scores better |

If you remember one thing: **a short record tells you little about itself, and a lot about the crowd that it comes from.** Then the crowd tells you about each one.

(xev-panel-filter-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\varphi_k, e_k, c_k$ | the chance of each state, what a look says about each, and the chance of the look, as in 20.2 | $\mathbb{R}^6, \mathbb{R}^6, \mathbb{R}_{>0}$ | — |
| $P(\Delta)$ | the step from state to state over a gap | $\mathbb{R}^{6 \times 6}$ | — |
| $a_k, b_k$ | how fast a source of kind $k$ turns on and off | $\mathbb{R}_{>0}$ | 1/day |
| $w_k$ | the share of kind $k$ among all sources | $[0, 1]$ | — |
| $L_{ik}$ | how likely the looks at source $i$ are for kind $k$ | $\mathbb{R}_{>0}$ | — |
| $D_{ik}$ | the chance that looks like those at source $i$ see kind $k$ at least once | $[0, 1]$ | — |
| $K$ | the number of kinds | $\mathbb{N}$ | — |

"All sources" are those that would be on the list if somebody had looked for long enough. All kinds share the same five sizes. The shares on the grid are found by turns (EM), with a tenth of a source added to each cell. The ranges of the gains come from drawing the sources again.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-looks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-looks). The plumes and the looks are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0.
