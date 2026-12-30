---
title: "14.5 · A normalising flow for joint maxima"
subtitle: "Extremes and events · extremes that happen together"
short_title: "14.5 A flow for joint maxima"
description: "All our copulas had a shape that somebody chose. A normalising flow can learn the shape. We train one on the yearly maxima of pairs of stations in Spain and score it on hidden years. One pair has far too few years. All pairs together have enough to tie with a formula that has one number."
label: "xev-joint-flow"
date: "2026-12-30"
keywords: ["extreme values", "normalising flow", "coupling flow", "rational quadratic spline", "copula", "conditional flow", "annual maxima", "hidden years", "early stopping", "Gaussian copula", "Hüsler–Reiss", "spatial extremes", "Spain", "Iberia", "GHCN-Daily", "flowjax", "JAX"]
abbreviations:
  GHCN: Global Historical Climatology Network
  GP: Gaussian process
---

+++ {"part": "abstract"}

A Gaussian copula, a Gumbel copula, a max-stable process: each has a shape that somebody chose, and one or two numbers. A normalising flow learns the shape. It starts with two independent normals and bends them until they look like the data. We train one on the yearly maxima of pairs of stations in Spain, and score it on years that it hasn't seen. With one pair and its 60 to 76 years it does badly: it's behind the formula at 22 of 24 pairs, and at 8 of them it's worse than saying that the two stations have nothing to do with each other. On made-up records it needs 600 to 1,000 years to beat a formula, and then only the wrong one. But if all pairs share one flow that knows their distance, it gets as far as a Gaussian copula: on hidden years the two are 0.001 nats a year apart or less, for heat and for rain. That's a useful check of the formula, and not a proof. It isn't a reason to use the flow.

+++

(xev-joint-flow-problem)=
## The problem

In [14.3](#xev-max-stable) we compared two laws for yearly maxima, and neither was perfect. The max-stable law shares rare years too generously. The Gaussian copula does better, but nobody has derived it from anything. Is there a third shape that fits better than both?

You could try copulas from a list. There are dozens. Or you do what you'd do with a parametrization in an ocean model that you don't trust: replace it by a network, and let the data decide.

For a density, the network has to be special. It must be positive everywhere and integrate to one. A normalising flow is a network with that built in.

### Running example: Pairs of yearly maxima at 67 stations

The tops of [14.3](#xev-max-stable-problem): the hottest day of each summer without season and trend, and the wettest day of each year, from NOAA's GHCN-Daily [@menne2012]. As in 14.2 we turn each station's ranks into normal scores $z$. So every station is a standard normal by itself, and all that's left to learn is how two of them go together. There are 1,674 pairs up to 600 km apart.

(xev-joint-flow-idea)=
## The idea

**ELI5: the balloon with a grid on it.** Draw a grid on a balloon and dots everywhere, dense in the middle. Now pull at the rubber. Where you pull it apart, the dots get sparse. Where you squeeze it, they get dense. If you pull cleverly, the dots end up where your data are. And since you know how you pulled, you know at each place how much the rubber was stretched. That's the density.

The rule for pulling is that the rubber never folds or tears. Then you can always go back.

:::{prf:algorithm} Learn how two maxima go together
:label: xev-joint-flow-alg

**Input:** pairs of normal scores, and the distance of the two stations.

1. Build a map that can be undone, from layers that each move one of the two values ([Step 1](#xev-joint-flow-step-1)).
2. Train it on some years, and let others say when to stop ([Step 2](#xev-joint-flow-step-2)).
3. Give it the distance, so that all pairs can share it ([Step 3](#xev-joint-flow-step-3)).
4. Score it on hidden years, next to a formula ([Step 4](#xev-joint-flow-step-4)).

**Output:** a density of two maxima at any distance, and an honest answer to whether it was worth it.
:::

(xev-joint-flow-model)=
## The pieces

(xev-joint-flow-step-1)=
### Step 1: Bend two bell curves

Let $\mathbf{e} = (e_1, e_2)$ be two independent standard normal values, and $\mathbf{z} = g(\mathbf{e})$. If $g$ can be undone, the density of $\mathbf{z}$ is

$$
\begin{aligned}
\log p(\mathbf{z}) &= \log \mathcal{N}\bigl(g^{-1}(\mathbf{z})\bigr) \\
&\quad + \log \left| \det \frac{\partial g^{-1}}{\partial \mathbf{z}} \right|
\end{aligned}
$$ (xev-joint-flow-eq-flow)

The first part asks where the point came from. The second is the stretch of the rubber.

$g$ is a stack of simple layers. Each one keeps one value and moves the other, by a curve that depends on the one that's kept:

$$
e_1' = e_1, \qquad e_2' = s\bigl(e_2;\ \text{NN}(e_1)\bigr)
$$ (xev-joint-flow-eq-layer)

$s$ is a curve that always goes up, a *rational quadratic spline* [@durkan2019]. A small network looks at $e_1$ and picks its knots. Because $e_1$ is still there afterwards, you can ask the network again and undo the step. The next layer swaps the roles.

::::{figure}
:label: fig-xev-joint-flow-bend

:::{anywidget} figures/joint_flow.mjs
:css: figures/start.css

{
  "figure": "bend",
  "alt": "A net of upright and level lines. After each layer of the flow it is bent more, until the lines run along the diagonal for stations 20 kilometres apart"
}
:::

Move the slider from layer to layer. Then choose stations that are further apart: the net hardly bends.
::::

If you've seen a tracer field stirred by eddies, you know the picture. The flow stirs a round blob until it has the shape of the data, and keeps count of the volume.

(xev-joint-flow-step-2)=
### Step 2: Train, and stop in time

Uses [Step 1](#xev-joint-flow-step-1).

We maximise [](#xev-joint-flow-eq-flow) over the training years with Adam. A flow for one pair has about a thousand numbers, and the pair has 76 years. So left alone it'll put a small spike on every year. We hold back a fifth of the years, look at them after each step, and keep the flow that did best on *them*. Another fifth is hidden for the score. Then we rotate.

:::{prf:assumption} Years are alike and independent
:label: xev-joint-flow-a1
:enumerator: A1

The way two stations go together doesn't change over the years, and a year knows nothing about the one before.
:::

Whole years are hidden, for all pairs at once. Otherwise a storm that hit Madrid could be in the training set through Toledo and in the test set through Ávila. In [chapter 12](#xev-pooling) we fell for that.

(xev-joint-flow-step-3)=
### Step 3: One flow for all pairs

Uses [Step 2](#xev-joint-flow-step-2).

One pair is one dot on the map. But 1,674 pairs may be one thing seen at many distances. So we give the network the distance $h$ too, $\text{NN}(e_1, \log h)$, and train one flow on all pairs. Each pair goes in twice, in both orders, so that the flow learns no difference between "first" and "second".

:::{prf:assumption} Distance is enough
:label: xev-joint-flow-a2
:enumerator: A2

Two pairs with the same distance go together in the same way.
:::

You know from [14.2](#xev-gaussian-copula-step-3) that A2 is wrong for Málaga. But the formulas that we compare with make the same mistake.

::::{figure}
:label: fig-xev-joint-flow-learned

:::{anywidget} figures/joint_flow.mjs
:css: figures/start.css

{
  "figure": "learned",
  "alt": "Two maps of the plane of two normal scores, for the flow and for a Gaussian copula. Both are orange along the diagonal, where pairs come more often than by chance, and blue in the other two corners. The flow's map has the same layout, with wiggles towards the edges"
}
:::

Orange: more often than by chance. Blue: less often. Compare the two corners at the top right.
::::

The flow was never told what a Gaussian copula looks like. It drew roughly the same picture, with some wiggles at the edges, where there are few years. At 100 km, when one station has a 1-in-20 summer, the flow says that the other one has it too in 36 % of the cases, and the Gaussian copula says 30 %. For rain it's 8 % and 10 %. Whether these differences are real, only hidden years can tell.

:::{dropdown} Code: a flow for the hot days of two stations

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import optax
import pandas as pd
import paramax
from flowjax.bijections import RationalQuadraticSpline
from flowjax.distributions import Normal
from flowjax.flows import coupling_flow
from gaussx_infer import gaussian_log_prob
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

SOURCE = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"
days = pd.date_range("1950-01-01", "2025-12-31")


def summer(code):
    """The normal scores of a station's summer days, without the course of the season and the trend."""
    table = pd.read_csv(SOURCE.format(code), dtype=str)
    seen = table[(table.ELEMENT == "TMAX") & table.Q_FLAG.isna()]
    x = pd.Series(seen.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(seen.DATE)).reindex(days)
    x = x[x.index.month.isin([6, 7, 8])]
    a, b = (x.index.dayofyear - 196) / 46, (x.index.year - 1988) / 38
    basis, there = np.stack([np.ones(len(a)), a, a**2, b, b**2], 1), x.notna().to_numpy()
    x = x - basis @ np.linalg.lstsq(basis[there], x[there], rcond=None)[0]
    return pd.Series(norm.ppf(x.rank() / (x.count() + 1)), x.index)


both = pd.DataFrame({"madrid": summer("SP000003195"), "toledo": summer("SPE00120566")}).dropna()
z, year = both.to_numpy(), both.index.year
hidden, stop = np.isin(year % 5, [0]), np.isin(year % 5, [1])  # every fifth year scores, another fifth stops the training
fit, check, test = (jnp.asarray(z[m]) for m in (~hidden & ~stop, stop, hidden))

flow = coupling_flow(
    jr.key(0),
    base_dist=Normal(jnp.zeros(2)),
    transformer=RationalQuadraticSpline(knots=6, interval=4),
    flow_layers=4,
    nn_width=24,
)
params, static = eqx.partition(flow, eqx.is_inexact_array, is_leaf=lambda x: isinstance(x, paramax.NonTrainable))
adam = optax.adam(5e-3)


def loss(params, z):
    return -paramax.unwrap(eqx.combine(params, static)).log_prob(z).mean()


@jax.jit
def step(state, _):
    params, opt, best, low = state
    slope = jax.grad(loss)(params, fit)
    away = loss(params, check)
    best = jax.tree.map(lambda a, b: jnp.where(away < low, a, b), params, best)
    change, opt = adam.update(slope, opt)
    return (optax.apply_updates(params, change), opt, best, jnp.minimum(away, low)), away


(_, _, best, _), path = jax.lax.scan(step, (params, adam.init(params), params, jnp.inf), length=400)


rho = np.corrcoef(z[~hidden].T)[0, 1]
corr = lx.MatrixLinearOperator(jnp.array([[1, rho], [rho, 1]]), lx.positive_semidefinite_tag)
gaussian = jax.vmap(lambda z: gaussian_log_prob(jnp.zeros(2), corr, z))(test)
alone = norm.logpdf(test).sum(1)  # two stations that know nothing of each other
print(f"{len(fit)} days to learn from, {len(test)} hidden ones; the training stopped at step {int(path.argmin())}")
print(f"Gaussian copula, correlation {rho:.2f}: {(gaussian - alone).mean():.3f} nats a day better than no link")
print(f"flow: {(-loss(best, test) - alone.mean()):.3f}")
```

This one learns from *days* and not from yearly maxima, so it has 2,735 of them instead of 76 numbers. Still the Gaussian copula, with a single number, is ahead on the hidden years: 1.262 nats a day against 1.237.

It uses [flowjax](https://danielward27.github.io/flowjax/). If you want the flow inside a NumPyro model, `pyrox_flows.flow_to_numpyro(flow)` makes a distribution of it, as in [14.6](#xev-heavy-base).
:::

(xev-joint-flow-step-4)=
### Step 4: Hidden years

Uses [Step 3](#xev-joint-flow-step-3).

The score is the mean log density of the hidden years, minus that of the same two values without a link. So zero means "you've learned nothing about the link", and more is better. (The ranks know all years, so what's hidden is the link.) Next to the flow run two formulas, with one number for each class of distance, fitted to all years that aren't hidden: the Gaussian copula, and the *Hüsler–Reiss* copula, which is what the Brown–Resnick process of 14.3 says about two stations.

It isn't quite even. The flow gives up a fifth of the years to know when to stop, and the formulas don't. In return it sees the exact distance, and they only see the class.

::::{figure}
:label: fig-xev-joint-flow-hidden

:::{anywidget} figures/joint_flow.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Bars for the gain over independent stations on hidden years, for the flow, the Gaussian copula and the Hüsler-Reiss copula, for six classes of distance and all pairs. The bars of the flow and of the Gaussian copula are about the same length"
}
:::

The further apart, the less there is to know.
::::

:::{important} Two things that a flow gets paid for by mistake
With 76 years, the highest rank is always the same number, and no score lies beyond it. The formulas don't know that. The flow sees the empty edge, puts nothing there, and gets up to 0.05 nats a year for it, even for stations that have nothing to do with each other. So a rank only tells us in which 76th of all years a year lies, and we draw its place in there at random. Then there's no edge.

And the flow may be a bit wrong about each station by itself, which the formulas can't be. So we score only its copula, the link: each value moves to the place where the flow has as many of its own values below, and we subtract the flow's own density of each value alone. If you ever see a network beat a formula at pairs that can't be linked, look for something like this.
:::

| Gain, nats a year | Heat, flow | Gaussian | Hüsler–Reiss | Rain, flow | Gaussian | Hüsler–Reiss |
|---|--:|--:|--:|--:|--:|--:|
| up to 30 km | 0.498 | 0.490 | 0.397 | 0.207 | 0.201 | 0.182 |
| 30 to 75 km | 0.306 | 0.307 | 0.247 | 0.037 | 0.041 | 0.032 |
| 75 to 150 km | 0.217 | 0.211 | 0.170 | 0.016 | 0.015 | 0.010 |
| 150 to 250 km | 0.163 | 0.160 | 0.122 | 0.005 | 0.006 | 0.004 |
| 250 to 400 km | 0.078 | 0.078 | 0.051 | 0.000 | 0.001 | 0.000 |
| 400 to 600 km | 0.038 | 0.043 | 0.027 | -0.001 | 0.000 | 0.000 |
| **all pairs** | 0.099 | 0.100 | 0.073 | 0.005 | 0.006 | 0.004 |

**The flow ties with the Gaussian copula.** Over all pairs it's 0.001 nats a year behind for heat (90 % range of the lead: −0.007 to 0.007) and 0.001 behind for rain (−0.001 to 0.000). In no class of distance is it clearly ahead. Beyond 250 km, the wettest days of two stations have nearly nothing to do with each other, and the flow says so, too.

The Hüsler–Reiss copula is behind the Gaussian one, by 0.027 nats for heat (0.017 to 0.040) and by 0.001 for rain (0.001 to 0.002). That's the finding of [14.3](#xev-max-stable-step-4) again, by another road: the max-stable law of Brown and Resnick doesn't fit yearly maxima in Spain as well as the normal does. And the flow, which is free to draw other shapes, didn't find one that does better on these years. A small improvement could still be hidden, since the flow pays for its freedom, too.

(xev-joint-flow-check)=
## Does it hold?

### One pair at a time

What if we don't share? These are the closest pairs with at least 60 common years, each with a flow of its own:

::::{figure}
:label: fig-xev-joint-flow-alone

:::{anywidget} figures/joint_flow.mjs
:css: figures/start.css

{
  "figure": "alone",
  "alt": "For twelve pairs of stations, the gain on hidden years of a flow trained on that pair and of a Gaussian copula for that pair. The dots of the flow lie to the left of those of the formula, and several are below zero"
}
:::

The dashed line is "these two stations have nothing in common".
::::

At 22 of the 24 pairs (12 for heat, 12 for rain) the flow is behind the formula. At eight it falls to the left of the dashed line. So it would have been better to ignore the link than to learn it like that. It's the same kind of network, a bit smaller, and the same kind of data. What's mostly missing is years.

At one pair the flow is far ahead: the hottest days of Cuatro Vientos and Getafe, 10 km apart in the south of Madrid, with 0.59 against 0.33. Most of their summers agree closely, and a few, 1953 above all, don't at all. That may be why the flow wins: one number can't say that. We haven't looked into those summers. They could be weather, or a moved thermometer.

### How many years does a flow need?

On made-up records we know the truth, so we can measure what each one loses against it:

::::{figure}
:label: fig-xev-joint-flow-years

:::{anywidget} figures/joint_flow.mjs
:css: figures/start.css

{
  "figure": "years",
  "alt": "What the flow, the right formula and the wrong formula lose against the truth, against the length of the record from 40 to 4800 years, on log scales. The flow falls from 0.5 nats to 0.007, and crosses the wrong formula, which stays at 0.04, at about 600 years. The right formula is far below all the time"
}
:::

Move along the lengths, and switch the law that made the years. Both scales are logarithmic.
::::

| Lost against the truth, nats a year (Gaussian truth) | 76 years | 300 | 1,200 | 4,800 |
|---|--:|--:|--:|--:|
| flow | 0.16 | 0.07 | 0.02 | 0.007 |
| right formula, one number | 0.01 | 0.001 | 0.0004 | 0.0001 |
| wrong formula, one number | 0.05 | 0.04 | 0.04 | 0.04 |

The whole link between the two stations is worth 0.41 nats a year here. With 76 years, the flow loses 0.16 of it on average over eight records, and 0.32 in the worst one. If the years come from the Hüsler–Reiss copula, it's 0.42 of 0.52. Somewhere between 600 and 1,000 years it overtakes the *wrong* formula. It never overtakes the right one.

The wrong formula loses only 0.04 nats, out of 0.41. That's the real reason why flows have a hard time with extremes: a simple formula that's a little wrong is hard to beat when every year gives you one number.

(xev-joint-flow-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-joint-flow-a1), years are alike | a trend is left in the maxima | hidden recent years score badly | take the trend out first, or give the year to the network |
| [A2](#xev-joint-flow-a2), distance is enough | coasts, mountains | the flow blurs two kinds of pairs into one | more inputs, that's easy with a flow |
| there's enough data | one pair, one record | stops after a few steps, or spikes | share it over many pairs, or take a formula |
| each station stays normal | nothing forces the flow to keep it | the margins drift a bit | check them, or fix them after training |
| the corner is learned | few points out there | an opinion that comes from the base | see [14.6](#xev-heavy-base) |

The last line is the one to worry about. The flow ties with the formula on *all* hidden years, and most of those are ordinary. What it says about a 1-in-100 year at both stations rests on very few points.

(xev-joint-flow-which)=
## Which one to use

| You have | Take |
|---|---|
| one pair, one record | a formula with one number |
| many pairs that are alike | a formula, and a flow to check its shape |
| thousands of joint extremes, from a large ensemble of a climate model | a flow. Here it can show something that no formula has |
| a link that depends on many things, like season, height and pressure | a flow with these inputs, if there's the data |

If you remember one thing: **a flow doesn't need a formula, but it wants to be paid in data.** Yearly maxima are the most expensive data there are.

There's one place where more data don't help either. Beyond the largest value, a flow says whatever its base says. In [14.6](#xev-heavy-base) we look at that corner, with the storms of València.

(xev-joint-flow-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{z}$ | normal scores of the maxima of two stations in one year | $\mathbb{R}^{2}$ | |
| $\mathbf{e}$ | values of the base, two independent normals | $\mathbb{R}^{2}$ | |
| $g$, $g^{-1}$ | the flow, and its way back | $\mathbb{R}^{2} \to \mathbb{R}^{2}$ | |
| $s$ | rising spline that moves one value | $\mathbb{R} \to \mathbb{R}$ | |
| $\text{NN}$ | small network that picks the knots of $s$ | | |
| $h$ | distance of the two stations | $\mathbb{R}_{+}$ | km |
| $p(\mathbf{z})$ | density of the flow | $\mathbb{R}_{+}$ | |
:::

The data, the fits and the drawing code are in GeoBench, in [`reports/xev-iberia-together/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-together). Source of the records: NOAA, GHCN-Daily.
