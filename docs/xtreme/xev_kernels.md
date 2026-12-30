---
title: "16.2 · Kernels: exponential, power law, general"
subtitle: "Extremes and events · self-exciting events"
short_title: "16.2 Kernels"
description: "How long does the Earth remember a quake? An exponential kernel forgets it after a few hours. The quakes of Central Italy say: for months. We compare an exponential, two of them, Omori's power law, and a kernel without a formula, on ten hidden months."
label: "xev-kernels"
date: "2026-12-30"
keywords: ["Hawkes process", "kernel", "Omori's law", "Omori-Utsu", "power law", "EM algorithm", "aftershocks", "Central Italy", "Norcia", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

In a Hawkes process every event lifts the rate, and the **kernel** says how the lift fades. In [16.1](#xev-hawkes) we took an exponential, because it's easy. Here we ask the quakes. If we let the kernel have any shape, it comes out as a straight line on log scales, from one minute to a hundred days. That's a **power law**, and seismologists have known it since 1894. On ten hidden months it's better than the exponential by 155 nats in total. It also changes the answer to "how many children does a quake have?", from 0.75 to about 1. So the kernel isn't a detail.

+++

(xev-kernels-problem)=
## The problem

In [16.1](#xev-hawkes) the mean delay of a child was 1.5 hours. So half a day after a large quake the exponential says that it's over, and the rate is back at the background. If you live there, you know better. The ground was still shaking weeks later.

The kernel is the memory of the process. If you choose one that forgets too soon, two things go wrong. Late aftershocks have to come from somewhere, so the model puts them in the background, and that gets too high. And the forecast for next week is the same after a disaster as in a quiet summer. **How do we find out how long the memory is?**

It's the same question as for the drag of a glacier, or for the heat in the ocean. A single time scale is easy to work with. But if you mix fast and slow processes, you get a tail that no single time scale can follow.

### Running example: three quakes

We stay with the 1,038 quakes of [16.1](#xev-hawkes). First we look at them without a Hawkes process. Take one large quake, and count what comes after it: in the first 14 minutes, in the next 17, and so on, with bins that get longer.

::::{figure}
:label: fig-xev-kernels-decay

:::{anywidget} figures/kernels.mjs
:css: figures/start.css

{
  "figure": "decay",
  "alt": "Quakes a day against the time since a large one, both on log scales. After Norcia the dots fall along a straight line, from 3,000 a day in the first minutes to less than one a day after two months. The power law follows them. The exponential stays high for some hours, falls too fast, and then sits on its constant. Amatrice looks the same. After Campotosto there's a bump in the first hours, where more large quakes came"
}
:::

The rate after each of three large quakes. Both axes are logarithmic.
::::

After Norcia the dots lie on a line over four factors of ten. The rate falls like one over the time: ten times later, ten times fewer. Fusakichi Omori saw this in Japan in 1894, and Tokuji Utsu later added an exponent [@utsu1995].

Campotosto is less clean. Four large quakes came within four hours, each with its own aftershocks. There a single curve doesn't work, of any kind. **That's what we need the Hawkes process for: it adds up many curves.**

(xev-kernels-idea)=
## The idea

**ELI5: letters after a wedding.** You get most of the cards in the first days. But some come weeks later, and one arrives after half a year, from an aunt who was travelling. If you say "the mean delay is three days", you'd stop looking in the mailbox after two weeks. The late cards aren't mistakes. They're part of the same pattern.

An exponential has one time scale, and after a few of them there's nothing left. A power law has no scale. It always looks the same, in minutes, hours or months.

:::{prf:algorithm} Find the memory
:label: xev-kernels-alg

**Input:** the times of the events.

1. Write each kernel as a number of children times a law for their delay ([Step 1](#xev-kernels-step-1)).
2. Fit an exponential, two of them, and a power law ([Step 2](#xev-kernels-step-2)).
3. Fit a kernel without a formula, and see which one it looks like ([Step 3](#xev-kernels-step-3)).
4. Score them on hidden events, and on the question you have ([Step 4](#xev-kernels-step-4)).

**Output:** the kernel, and how many children it gives.
:::

(xev-kernels-model)=
## Four kernels

(xev-kernels-step-1)=
### Step 1: How many, and when

Any kernel can be written in two parts:

$$
\phi(s) = n^\star\, g(s), \qquad \int_0^\infty g(s)\, \mathrm{d}s = 1
$$ (xev-kernels-eq-parts)

$n^\star$ is the number of children of an event, and $g$ is the density of their delay. So changing the kernel means changing the law of the delay, like we changed the law of the gaps in [15.5](#xev-renewal). The law of Omori and Utsu is

$$
\phi(s) = \frac{K}{(c + s)^p}
$$ (xev-kernels-eq-omori)

- $p$ says how fast it falls. It has to be above 1, or the number of children is infinite.
- $c$ is a short time at the start. Without it the rate would be infinite at $s = 0$.
- $K$ is the height. The number of children is $n^\star = K c^{1 - p} / (p - 1)$.

::::{figure}
:label: fig-xev-kernels-spread

:::{anywidget} figures/kernels.mjs
:css: figures/start.css

{
  "figure": "spread",
  "alt": "Bars with the share of the children that come in each factor of ten of time, from seconds to decades. For an exponential nearly all are in two bars around its mean delay. For a power law with an exponent of 1.15 they are spread over all bars, with a quarter after more than 100 days. With an exponent of 2 they come early"
}
:::

Move $p$ towards 1, and look at the last bars.
::::

This is the plot to remember. **An exponential puts nearly all the children in one or two factors of ten. A power law with $p$ near 1 spreads them over all of them.** With $p = 1.15$ the mean delay is infinite. It isn't a useful number any more.

(xev-kernels-step-2)=
### Step 2: Fit them

The likelihood is the one of [16.1](#xev-hawkes-step-2), with another kernel in it:

$$
\begin{aligned}
\log p = {} & \sum_{k=1}^{K} \log \lambda(t_k) - \mu_b \tau \\
& - n^\star \sum_{k=1}^{K} G(\tau - t_k)
\end{aligned}
$$ (xev-kernels-eq-loglik)

$G(s)$ is the share of the children that have come after a time $s$. Only the exponential has the recursion with one number. For the others we need all pairs of events. With 1,000 quakes that's fast. With 100,000 it isn't. Then people take a sum of some exponentials, since each has its own recursion, and with enough of them you can get close to a power law.

Again we fit to the first two months and score on the ten hidden ones:

| Kernel | Numbers | Better than constant | Children |
|---|--:|--:|--:|
| exponential | 3 | 2.29 | 0.75 |
| two exponentials | 5 | 2.42 | 0.85 |
| **power law** | 4 | **2.48** | 1.20 |
| no formula | 13 | 2.49 | 0.96 |

The gain is in nats for each hidden quake. The number of children is from the whole year. The power law is better than two exponentials, with one number less. On the whole year it has $c = 2.9$ minutes and $p = 1.15$.

::::{figure}
:label: fig-xev-kernels-growing

:::{anywidget} figures/kernels.mjs
:css: figures/start.css

{
  "figure": "growing",
  "alt": "The lead over the exponential in nats through the hidden months. The power law jumps to 80 with the quakes of the end of October, to 120 in January, and then climbs slowly to 155 by August. Two exponentials end at 111"
}
:::

Where the power law wins.
::::

It wins in two ways. In the bursts it's a little better at every quake, and there are hundreds. After that it wins slowly in every quiet month, since it knows that the sequence is dying out.

:::{dropdown} Code: a kernel of your own in pyrox-xtreme

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.point_processes.operators import GeneralHawkesProcess
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)


class Omori(eqx.Module):
    children: jax.Array
    c: jax.Array
    p: jax.Array

    def kernel(self, s):
        return self.children * (self.p - 1) / self.c * (1 + s / self.c) ** -self.p

    def kernel_integral(self, a, b):
        left = lambda s: (1 + s / self.c) ** (1 - self.p)
        return self.children * (left(a) - left(b))


# the catalogue of Tan and others (2021), 106 MB
source = "https://zenodo.org/api/records/4736089/files/Amatrice_CAT5.v20210504.csv/content"
table = pd.read_csv(source)
table = table[(table.split == 0) & (table.mw >= 3)]
when = pd.to_datetime(table[["year", "month", "day", "hour", "minute"]])
days = (when - pd.Timestamp("2016-08-15")).dt.total_seconds() / 86400 + table.second / 86400
times = []
for day in np.sort(days):
    if not times or day - times[-1] > 10 / 86400:
        times.append(day)
times = jnp.array(times)
mask = jnp.ones(len(times), bool)


@jax.jit
@jax.value_and_grad
def loss(q):
    background, children, c, above_one = jnp.exp(q)
    process = GeneralHawkesProcess(background, Omori(children, c, 1 + above_one), 366.0)
    return -process.log_prob(times, mask)


start = np.log([0.2, 1.0, 0.01, 0.2])
best = minimize(lambda q: [np.asarray(v) for v in loss(q)], start, jac=True)
background, children, c, above_one = np.exp(best.x)
print(f"{background:.3f} a day, {children:.2f} children, c = {c * 1440:.1f} minutes, p = {1 + above_one:.2f}")
```
:::

:::{admonition} Give your kernel its integral
:class: warning

`GeneralHawkesProcess` also takes a kernel without `kernel_integral`. Then it adds up 100 points, evenly spaced from zero to the end of the record. That's fine for a smooth, slow kernel. But here a point stands for four days, and the kernel falls within minutes. The log-likelihood was −118,747 in place of 2,449, and no error came up.
:::

(xev-kernels-step-3)=
### Step 3: A kernel without a formula

Maybe it's neither of them. So cut the time into 12 pieces, evenly spaced on a log scale, and give each piece its own height. No shape is assumed.

You could fit the 12 heights with an optimiser. But there's a nicer way, with the families of [16.1](#xev-hawkes-step-3). If you knew who set off whom, you'd only have to count: how many children came in each piece? You don't know it, but you can guess, and repeat:

1. With the kernel you have, find for each pair the chance that event $k$ is a child of event $j$: $\rho_{kj} = \phi(t_k - t_j) / \lambda(t_k)$.
2. Count the children in each piece, each pair with its chance, and divide by the number of parents.
3. That's the new kernel. Go back to 1.

This is the EM algorithm, and for this problem it's also called stochastic declustering [@marsan2008].

::::{figure}
:label: fig-xev-kernels-kernels

:::{anywidget} figures/kernels.mjs
:css: figures/start.css

{
  "figure": "kernels",
  "alt": "Twelve flat pieces, the kernel without a formula, on log scales. From one minute to a hundred days they fall along a straight line, from 80 children a day to less than a thousandth. The power law goes through all of them. The exponential is too low in the first minutes and gone after half a day. Two exponentials are gone after a week"
}
:::

The black pieces don't know about any formula.
::::

**They fall along the power law, over five factors of ten.** Nobody told the pieces to line up.

On the hidden months the pieces are as good as the power law, 2.49 against 2.48. So there's nothing left that a better formula could find, at least if all quakes are alike.

(xev-kernels-step-4)=
### Step 4: The week ahead

A likelihood is about the next moment. Let's ask something you would ask: how many quakes will there be in the next seven days? At each hidden midnight we make 500 continuations with each model and count.

::::{figure}
:label: fig-xev-kernels-week

:::{anywidget} figures/kernels.mjs
:css: figures/start.css

{
  "figure": "week",
  "alt": "The number of quakes in the next seven days, at each midnight from October to August, with the 90 percent range of each model. The power law jumps after the large shocks and falls slowly to seven a week in summer. The exponential says about 20 a week on nearly every day. The record goes from more than 400 down to none"
}
:::

The dots are what came. Switch between the models.
::::

| | Constant | Exponential | Power law |
|---|--:|--:|--:|
| next day, off by a factor of | 2.8 | 1.8 | 1.5 |
| next 7 days, off by a factor of | 5.0 | 4.1 | 3.5 |
| the count is in the 90 % range | 6 % | 53 % | 68 % |

The factor is the typical one, and the last line is for the seven days.

The exponential says 20 a week, whatever happened. At midnight it has already forgotten the day. The power law goes up after each shock and comes down slowly. **But it isn't good either.** After Norcia it expects twice as many as came, and in the summer it's still too high. If you count the error in quakes and not as a factor, those weeks weigh the most, and then the exponential is even a bit closer. And before the large shocks nobody knew.

One reason is that the first two months, where we fitted it, were special. The other is that it treats all quakes alike.

(xev-kernels-test)=
## Does it hold?

### How many children does a quake have?

| Within | Exponential | Two exponentials | Power law |
|---|--:|--:|--:|
| an hour | 0.37 | 0.40 | 0.43 |
| a day | 0.75 | 0.80 | 0.71 |
| 10 days | 0.75 | 0.85 | 0.85 |
| 100 days | 0.75 | 0.85 | 0.95 |
| a year | 0.75 | 0.85 | 0.99 |
| ever | 0.75 | 0.85 | 1.20 |

For the first day all three agree. That's where the data is. After that the exponential stops, and the power law goes on. Its number for "ever" is 1.20, and with more than one child the quakes would never stop. But that number is about children that come in a hundred years, and we have one year. **Nobody has seen them. They're only there because the formula goes on.** So if somebody gives you a branching ratio, ask for the kernel and for how long. In [16.3](#xev-branching) we look at how sure we can be.

### Can a record tell them apart?

We make 100 records from each kernel, with 0.8 children, and fit both kernels to each. "Clearly" means better by 2 nats:

| Records made by a power law | 36 events | 158 events | 320 events |
|---|--:|--:|--:|
| the power law is clearly better | 31 % | 95 % | 100 % |
| children with the exponential, true value 0.80 | 0.47 | 0.54 | 0.54 |
| children with the power law | 0.65 | 0.75 | 0.78 |

With 150 events you see it. And the wrong kernel costs you a third of the children: the late ones look like background.

The other way round it's different. If the exponential is true, it's never clearly better, not even with 400 events. A power law with a large $c$ and a large $p$ looks just like an exponential, so it can copy it. And the number of children comes out right, 0.80. **So the power law is the safe choice.** You lose one number, and nothing else.

(xev-kernels-breaks)=
## When the assumptions break

| We assume | Fails when | What you see | Then |
|---|---|---|---|
| the lift comes at once | the effect needs time, like a tracer that travels | the first pieces are low, and there's a hump later | a kernel with a hump, such as a gamma law for the delay |
| events only add | an event can also calm things down | fewer events just after one | [renewal](#xev-renewal), if it needs to load again |
| all events are alike | a large quake has more children | too few in the bursts, too many later | [ETAS](#xev-ch22) |
| all events were found | after a large quake the small ones are hidden | the first piece is low, and $c$ too long | leave out the first minutes |

The last line is true here too. After Norcia the instruments shook so much that small quakes were lost, and 2.9 minutes is partly the time until one could see them again.

(xev-kernels-which)=
## Which one to use

| You have | Use |
|---|---|
| fewer than 100 events | an exponential, and don't trust the number of children |
| more, and all pairs fit in memory | a power law. If the truth is exponential, it copies it |
| a million events | a sum of exponentials, with delays a factor of ten apart |
| no idea of the shape, and 200 events or more | the pieces first, then a formula that looks like them |

If you remember one thing: **plot the kernel on log scales before you choose it. The late children are few on each day, but there are many days.**

(xev-kernels-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_1, \ldots, t_K$ | the times of the quakes | $\mathbb{R}^K$ | days |
| $\tau$ | end of the record | $\mathbb{R}_{>0}$ | days |
| $\lambda(t)$ | the rate, given all the quakes before $t$ | $\mathbb{R}_{>0}$ | 1/day |
| $\mu_b$ | the background | $\mathbb{R}_{>0}$ | 1/day |
| $\phi(s)$ | the kernel | $\mathbb{R}_{\ge 0}$ | 1/day |
| $n^\star$ | the branching ratio, children of an event on average | $\mathbb{R}_{\ge 0}$ | — |
| $g(s)$, $G(s)$ | density of the delay, and the share that has come until $s$ | functions | 1/day, — |
| $K$, $c$, $p$ | height, first delay and exponent of the power law | $\mathbb{R}_{>0}$ | $\text{day}^{p-1}$, days, — |
| $\rho_{kj}$ | the chance that event $k$ is a child of event $j$ | $[0, 1]$ | — |

$K$ is also the number of quakes, as in the rest of the series. Here the two never stand in the same formula with both meanings.

"Off by a factor" is the exponential of the mean of $\lvert \log (m + 1) - \log (y + 1) \rvert$, with $m$ the middle of the forecast and $y$ the count. The ones are there because of the zeros.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-central-italy/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-central-italy).
