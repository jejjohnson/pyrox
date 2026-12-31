---
title: "19.3 · A normalising flow for the sizes"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "19.3 A flow for the marks"
description: "A normalising flow learns the law of the marks instead of you naming it. For the rate of a methane plume it gains nothing over a lognormal. For the mass and the length together it gains, mostly by learning a line at 285 m, where the measurement seems to stop. And a plain mixture of normals gains the same in a fraction of the time."
label: "xev-flow-marks"
date: "2026-12-30"
keywords: ["normalising flow", "Gaussianization", "marked point process", "mixture of normals", "density estimation", "methane", "Permian Basin", "NumPyro", "pyrox-flows", "gauss_flows"]
---

+++ {"part": "abstract"}

So far we named the law of the sizes: lognormal. A normalising flow learns the law from the data, for one number or for several at once. We try it on the methane plumes over the Permian Basin. **For the rate of a plume it gains nothing.** For its mass and its length together it gains 0.46 nats a plume on hidden flights. But four fifths of that come from one plume in ten, whose length stops at exactly 285 m, and without them it's 0.09. And a mixture of normals gains just as much, about 20 times as fast. We also see how many marks it takes to learn a shape (about 300 for one number), and why a flow isn't the tool for the tail.

+++

(xev-flow-marks-problem)=
## The problem

In [19.1](#xev-marks) we tried four laws for the rate of a plume, and the lognormal won. That's fine for one number with one hump. But a mark can be more than one number. Each plume of 2024 has a **mass**, the methane that hangs in it, and a **length**. Here they are, 1,222 of them:

::::{figure}
:label: fig-xev-flow-marks-maps

:::{anywidget} figures/flow_marks.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Mass against length of 1,222 plumes, both on scales that grow by factors of ten, with the density of one law as a coloured map. The plumes make a band that bends and gets denser at a length of 285 metres, where many lie on one line. The normal law is an ellipse that covers empty places. The mixture and the flow follow the band and the line"
}
:::

The dots are the plumes, and the colour is the law. Press the three buttons. (The line at 285 m is drawn thicker than it is.)
::::

Longer plumes hold more methane, of course. But look at the shape. It isn't an ellipse. And there's a line of dots at the top: **one plume in ten has a length of exactly 285 m, and none is longer.** It looks as if the measurement stops there. Try to find the name of a law with that shape in a textbook.

Why do we want both numbers? In [19.2](#xev-moving-marks-step-3) the rate was the wind times the mass on each metre. Whether you see a plume also depends on these two. So a made record of plumes, one that you'd use to test a detector, needs mass and length that belong together.

(xev-flow-marks-idea)=
## The idea

**ELI5: play dough.** You have a round ball of play dough, and you want a dinosaur. You press here and pull there. You never tear it and never glue, so each crumb of the ball ends up at one place in the dinosaur, and you can go back. If you know how much dough was in each spot of the ball, and how much you stretched it there, you know how much is in each spot of the dinosaur.

The ball is a normal cloud. The dinosaur is the law of your marks. A flow is the pressing and pulling, and it learns it.

It's a change of coordinates, like going from depth to density in the ocean. That only works if the density always grows with depth, so that you can go back. And you have to carry the thickness of the layers along, or your budget is wrong. This thickness is the stretching.

:::{prf:algorithm} A flow for the marks
:label: xev-flow-marks-alg

**Input:** the marks, such as mass and length.

1. Take logarithms and standardise.
2. Learn a map that turns the marks into a normal cloud ([Step 1](#xev-flow-marks-step-1), [Step 2](#xev-flow-marks-step-2)).
3. Keep the flow that is best on marks that you set aside ([Step 3](#xev-flow-marks-step-3)).
4. Use it as the law of the sizes in a marked process ([Step 4](#xev-flow-marks-step-4)).

**Output:** a density for each mark, and new marks as often as you want.
:::

(xev-flow-marks-model)=
## The model

(xev-flow-marks-step-1)=
### Step 1: Stretch, and keep the books

Let $\mathbf{x}$ be a mark after the logarithm, and $g$ a smooth map that you can turn round. It takes the mark to $\mathbf{z} = g(\mathbf{x})$, and there the law is a standard normal cloud. Then the density of the mark is

$$
\begin{aligned}
\log f(\mathbf{x}) = {}& \log \mathcal{N}(g(\mathbf{x}); \mathbf{0}, \mathbf{I}) \\
&+ \log \left|\det \frac{\partial g}{\partial \mathbf{x}}\right|
\end{aligned}
$$ (xev-flow-marks-eq-change)

The last part is the bookkeeping. Where $g$ pulls the marks apart, they were dense before. **So you get the density exactly, and not only samples.** That's what the likelihood of a point process needs.

:::{prf:assumption} No tears
:label: xev-flow-marks-a1
:enumerator: A1

The marks have a smooth density. There's no value that comes again and again, and no edge.
:::

(xev-flow-marks-step-2)=
### Step 2: One layer

What should $g$ look like? We use a *Gaussianization flow* [@meng2020; @laparra2011]. Each layer does two simple things.

**First, straighten each number alone.** If $F_d$ is the cumulative law of number $d$, then $F_d(x_d)$ is even between 0 and 1. Send it through the quantiles of the normal law, and it's normal:

$$
z_d = \Phi^{-1}\big(F_d(x_d)\big)
$$ (xev-flow-marks-eq-marginal)

It's quantile mapping, only that the target is a normal law and not the observations. In data assimilation it's called Gaussian anamorphosis. For $F_d$ the flow takes the cumulative law of a mixture of eight normals, and learns where they sit.

**Then turn.** Each number alone can look normal, and the cloud still isn't round. So turn it and look at it from another side. There it's bent again, and the next layer has something to straighten. We take four such layers:

::::{figure}
:label: fig-xev-flow-marks-layers

:::{anywidget} figures/flow_marks.mjs
:css: figures/start.css

{
  "figure": "layers",
  "alt": "The plumes as a cloud that changes as layers are added. Without a layer they are a bent band with a flat line on top. After one layer they are an arch. After four they fill a round cloud, with the circles of a normal law on top. The plumes with the longest length end up together at one edge"
}
:::

Press *Play*. The circles are the cloud that we want.
::::

The correlation goes from 0.88 to −0.01. On the way it can look worse, though. The old recipe [@laparra2011] straightens one layer after the other. Ours learns all four at once [@meng2020], and only the last cloud has to be round. The largest skewness goes from 0.64 up to 1.66 before it ends at 0.07. The blue dots are the plumes with a length of 285 m. They stay together to the end, at one edge of the cloud. We'll come back to them.

**With a single number there's nothing to turn, and one layer is just a mixture of normals.** Keep that in mind for the results.

(xev-flow-marks-step-3)=
### Step 3: Learn it, and stop in time

We make the mean log-density as large as possible, with small gradient steps. A flow has many parameters, about 200 here for two numbers. So it can also learn each single plume by heart. We keep 15 % of the marks aside and take the flow that was best on them. (These are single plumes, from flights that it also learns from. Whole flights would be the stricter check.)

The rivals: a **normal law** of the logarithms (for a rate that's our lognormal), and a **mixture of normals** with 1 to 8 parts. The 15 % choose how many. It's fitted with EM, the two-step recipe from 1977: guess which part each plume belongs to, move the parts, and again.

(xev-flow-marks-step-4)=
### Step 4: Into the point process

A marked process takes any law for the sizes, as we saw in [19.1](#xev-marks-step-1). `flow_to_numpyro` makes the flow one that NumPyro understands. The mark is then the pair of standardised logarithms, and no longer a rate. If you want a density in kg and metres, take off $\log M + \log L$ and the logarithms of the two widths for each plume. That's the bookkeeping of Step 1 again.

:::{dropdown} Code: a flow as the law of the marks

Made marks with a bend, so it runs without the data. It needs `pyrox-flows`.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import paramax
from gauss_flows_models.flows import gaussianization_flow
from pyrox_flows import flow_to_numpyro
from pyrox_xtreme.point_processes import constant_mark_distribution
from pyrox_xtreme.point_processes.distributions import MarkedTemporalPointProcess
from pyrox_xtreme.point_processes.operators import HomogeneousPoissonProcess
from scipy import stats

# made pairs: a length that levels off as the mass grows, both as logarithms
rng = np.random.default_rng(0)
mass = rng.normal(0.0, 1.6, 1500)
length = 5.4 - np.log1p(np.exp(0.6 - 0.8 * mass)) + 0.25 * rng.normal(size=1500)
pair = np.c_[mass, length]
middle, wide = pair[:1000].mean(0), pair[:1000].std(0)
x = jnp.asarray((pair - middle) / wide, jnp.float32)
learn, check, hidden = x[:850], x[850:1000], x[1000:]

flow = gaussianization_flow(jax.random.key(0), n_dims=2, n_layers=4, n_components=8)
# the cloud at the end stays the standard one
flow = eqx.tree_at(lambda f: f.base_dist, flow, replace_fn=paramax.non_trainable)
params, static = eqx.partition(flow, eqx.is_inexact_array)
rule = optax.adam(0.01)


def loss(params, marks):
    return -eqx.combine(params, static).log_prob(marks).mean()


@jax.jit
def step(params, memory):
    move, memory = rule.update(jax.grad(loss)(params, learn), memory, params)
    params = optax.apply_updates(params, move)
    return params, memory, loss(params, check)


memory, best, lowest = rule.init(params), params, np.inf
for _ in range(600):
    params, memory, here = step(params, memory)
    if here < lowest:
        best, lowest = params, here
flow = eqx.combine(best, static)

normal = stats.multivariate_normal(np.zeros(2), np.cov(x[:1000].T)).logpdf(hidden)
print(f"on hidden marks: normal {normal.mean():.2f}, flow {-loss(best, hidden):.2f} nats")

# a marked process whose marks come from the flow
plumes = MarkedTemporalPointProcess(
    ground=HomogeneousPoissonProcess(25.0, 4.0),
    mark_distribution_fn=constant_mark_distribution(flow_to_numpyro(flow)),
    mark_dim=2,
    history_at_each_event=False,
    max_events=200,
)
times, mask, marks = plumes.sample(jax.random.key(1))
kg, metres = np.exp(np.asarray(marks[mask]) * wide + middle).T
print(int(mask.sum()), "made plumes in 4 hours, for example", kg[0].round(2), "kg over", metres[0].round(), "m")
print("log-likelihood of the made record:", round(float(plumes.log_prob((times, mask, marks))), 1))
```
:::

(xev-flow-marks-test)=
## Does it hold?

Split the flights into five parts with about as many plumes in each (43 flights in 2019, only 13 in 2024). Hide one part, learn from the rest, score the hidden plumes, and go on to the next part. A flow starts from random numbers, so we do all of it three times, each time with another 15 % for the check. Here's the gain over the normal law of the logarithms, in nats a plume, with 90 % ranges:

| Mark | Plumes | Mixture | Flow |
|---|--:|--:|--:|
| rate, 2019 | 3,067 | 0.000 (−0.009 to 0.007) | −0.002 (−0.013 to 0.006) |
| mass, 2024 | 1,222 | 0.081 (0.064 to 0.099) | 0.083 (0.067 to 0.102) |
| **mass and length** | 1,222 | **0.456 (0.370 to 0.546)** | **0.462 (0.378 to 0.557)** |

Three rows, three lessons.

**For the rate, the flow gains nothing.** The logarithms of the rates are nearly normal, with a skewness of 0.26. If the simple law is nearly right, a flow has little to find.

**For the mass it gains a bit.** Its logarithm is lopsided (skewness 0.64).

**For the pair it gains 0.46, and most of that is the line at 285 m.** Leave these plumes out of the score, and 0.09 are left. The 0.46 also depends on a choice of ours. The lengths come in steps of 5 m, so we spread each one at random over its 5 m. Otherwise you could make the density on the line as large as you like. With 2.5 m the gain would be larger. **So the 0.09 is the number to trust.**

### The simple rival

Look at the last two columns again. **The mixture is as good as the flow.** For the pair the difference is between −0.014 and 0.029, so it could be nothing. The runs of the flow differ among themselves by 0.02. And fifteen fits for the pair take 6 seconds for the mixture, against 2 minutes for the flow.

It isn't a perfectly even match. The mixture may not get quite as narrow as the line, and it often took all 8 parts that we allow. The flow never learns from the 15 %, and the mixture does in the end. We tuned neither.

So why does everybody talk about flows? With one or two numbers a few normals go a long way. With 20 you may need very many. Then a flow may well win, but we haven't tested that here. **For marks of one or two numbers, start with the mixture.**

### How many marks do you need?

For this we need a truth, so we make marks, with a single number each. (The flow has one layer then.) One truth has the shape of the masses, the other is a plain normal law. Each law learns from 30 to 1,000 made marks, eight times, and we ask what it loses against the truth:

::::{figure}
:label: fig-xev-flow-marks-study

:::{anywidget} figures/flow_marks.mjs
:css: figures/start.css

{
  "figure": "study",
  "alt": "What each law loses against the truth, for 30, 100, 300 and 1,000 marks. For the shape of the masses the normal law stays near 0.07 nats a mark. The flow and the mixture start far above it with 30 marks, meet it at 100, and are at 0.015 with 300 and 0.005 with 1,000"
}
:::

Each dot is one made record, and the lines are the medians.
::::

| Marks to learn from | Normal law | Mixture | Flow |
|---|--:|--:|--:|
| 30 | **0.082** | 0.175 | 0.299 |
| 100 | 0.077 | 0.077 | 0.078 |
| 300 | 0.070 | **0.014** | **0.015** |
| 1,000 | 0.068 | **0.005** | **0.005** |

The normal law is wrong, and it stays wrong by the same 0.07 however much you give it. The flow gets close to the truth in the end, but with 30 marks it's lost. It has 24 parameters, and only four or five marks tell it when to stop. **For one number they meet at about 100 marks, and from 300 on it pays to learn the shape.** One year of storms at a station isn't 300 marks. And if the truth is a normal law, the flow is still a little behind at 1,000.

Two warnings. These marks are independent, and plumes of one flight are alike, so they count for less. And the flow for two numbers has eight times as many parameters. We haven't tested how many marks that one needs.

### What it says about the tail

The biggest plumes decided the sum in [19.1](#xev-marks-step-3), and the lognormal expected too few of them. Does the flow do better?

::::{figure}
:label: fig-xev-flow-marks-tail

:::{anywidget} figures/flow_marks.mjs
:css: figures/start.css

{
  "figure": "tail",
  "alt": "How many of the 3,067 plumes of 2019 are larger than each rate, with two curves. The lognormal and the flow agree up to about 1,000 kilograms an hour. Above that the flow stays closer to the plumes, and both fall below the four largest"
}
:::

Both laws have seen the plumes of 2019 here. (The flow used 15 % of them only to stop.)
::::

| Plumes above | Lognormal | Flow | Found |
|---|--:|--:|--:|
| 5,000 kg/h | 7.5 | 14.7 | 18 |
| 10,000 kg/h | 0.6 | 1.7 | 4 |

It looks better. But it has *seen* these plumes. And the score on hidden flights can't settle it, because it's a mean over all plumes and hardly notices 18 of them. In 2020 and 2021 none of 1,505 plumes over the same basin was above 5,000, but then the typical plume was a third smaller too. So whether the flow found a tail or 18 plumes, I can't tell you.

And there's a deeper limit. Beyond the largest plume this flow falls off like its widest normal part. So the rate gets a lognormal tail, whatever the truth is. **This flow learns the middle of a law, not its tail.** For that you still want a Pareto law above a threshold ([chapter 5](#xev-ch5)), since there the theory says what the tail looks like.

### The line at 285 m

And [A1](#xev-flow-marks-a1), no tears? It's plainly wrong here. The flow does what it can: it puts 7 % of its plumes on the line, where 10 % are, and 2.5 % just below it, where there's hardly any. So it smears the line a little. For a made record that's fine.

But the line is hardly a property of the plumes. If the measurement stops there, a plume of 600 m is on it too. **Then the flow has learned the instrument together with the methane, and it can't tell you which is which.** If you want the real lengths, say "at least 285 m" for these plumes in the likelihood, and give the lengths a law that goes on behind it. Ask how the mass was counted too: if it stops at the same place, it's also only "at least".

(xev-flow-marks-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-flow-marks-a1), a smooth density | the instrument rounds, or has an end | a spike in the density, a score that grows for ever | spread the rounded values, and say "at least 285 m" for the end |
| enough marks | a short record | the check gets worse after a few steps | a law with a name |
| one law for all marks | the wind moves them | good on the flights it knows, bad on the others | a flow that takes the wind as an input, or a line as in [19.2](#xev-moving-marks) |
| the marks don't know each other | flights have a level | a range that's too short for a sum | a level for each flight, as in [19.1](#xev-marks-test) |

(xev-flow-marks-which)=
## Which one to use

| You have | Use |
|---|---|
| one mark with one hump | a law with a name: lognormal, gamma |
| marks of one or two numbers, with an odd shape | a mixture of normals |
| many numbers in each mark, and thousands of events | try a flow, with the mixture as its rival (not tested here) |
| fewer than about 100 events (more, if a mark has several numbers) | a law with a name |
| a question about the largest | a threshold and a Pareto law |

If you remember one thing: **a flow saves you from naming the shape. It doesn't save you from having enough data, and it knows nothing about what it hasn't seen.**

That's the end of the chapter. Marks are the easy half of a point process, since they're an ordinary density. The hard part is which events got a mark at all. That's [chapter 20](#xev-ch20).

(xev-flow-marks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{x}$ | a mark: the logarithms of mass and length, standardised | $\mathbb{R}^D$ | — |
| $D$ | how many numbers a mark has, here 1 or 2 | $\mathbb{N}$ | — |
| $\mathbf{z}$ | the mark in the round cloud | $\mathbb{R}^D$ | — |
| $g$ | the map from the marks to the cloud | $\mathbb{R}^D \to \mathbb{R}^D$ | — |
| $f$ | the density of the marks | $\mathbb{R}_{\geq 0}$ | — |
| $F_d$ | a cumulative law that a layer learns for number $d$ | $[0, 1]$ | — |
| $\Phi$ | the cumulative law of a standard normal | $[0, 1]$ | — |
| $M, L$ | the methane in a plume, and its length | $\mathbb{R}_{>0}$ | kg, m |

The flow has four layers for the pair and one for a single number, with eight normals for each number in a layer. It learns with Adam at a rate of 0.01, in 600 steps. The mixture takes 300 steps, and 0.0001 is added to its variances, so that no part shrinks to a point. The normal law and the mixture learn from the marks of the check too, once the number of parts is chosen. The ranges come from drawing the flights again.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-marks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-marks). The plumes of 2024 are from Cusworth and others [@cusworth2026], and those of 2019 to 2021 from an earlier paper [@cusworth2021]. The authors of the earlier ones ask you to contact them before you use them in research.
