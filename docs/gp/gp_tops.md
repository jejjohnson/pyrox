---
title: "13.4 · Many starts, many answers"
subtitle: "Gaussian processes · the hyperparameters"
short_title: "13.4 Many starts"
description: "After a tsunami, Monterey Bay swings for days. We ask twelve hours of a tide gauge for the periods of these swings. The settings of the Gaussian process have many best values, and an optimizer finds the one next to its start. We climb from 48 starts at once with ensemble_map, count the tops, weigh them, and see why the most popular answer is often wrong."
label: "gp-tops"
date: "2026-12-28"
keywords: ["Gaussian processes", "hyperparameters", "local optima", "multimodal", "ensembles", "ensemble_map", "Laplace approximation", "MAP", "aliasing", "seiche", "tsunami", "tide gauge", "Monterey Bay", "pyrox"]
abbreviations:
  GP: Gaussian process
  MAP: maximum a posteriori
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

An optimizer walks uphill and stops at the first top. With a ridge, as on the last page, this is fine: there is only one. With a period among the settings there are many, and the answer depends on where you started. The example is a bay. After a tsunami the water in Monterey Bay swings to and fro for days, and we want the periods of these swings from twelve hours of a tide gauge. Of 48 random starts, three find the best answer, 27, 35 and 57 minutes. These are the periods that others found for the same tsunami in another way. In 15 windows after three tsunamis one start finds the best top with a chance of one in four. The most popular answer isn't the best one in nine of them. For the forecast of the next three hours this hardly matters. For the question that we asked, it is everything.

+++

(gp-tops-problem)=
## The problem

On [the last page](#gp-ridge) the evidence of the settings was a long ridge. It was hard to say where on the ridge we are, but it was one hill, and every optimizer went up the same one.

Now one of the settings is a **period**. A wave with a wrong period fits in the beginning and then runs out of step with the data. If the period gets a little more wrong, it is in step again for some of the swings. So the evidence goes up and down, up and down. **How many starts do we need, and what do we do with all the answers?**

### Running example: How does the bay swing?

Water in a bay is like water in a bath tub. If you push it once, it swings to and fro, and the shape of the tub decides how long one swing takes. In a bay this is called a seiche. Monterey Bay in California has several such swings at once, like a bell with several notes. A tsunami is a good push.

The tide gauge in the harbour measures the sea level every six minutes. We take three tsunamis that crossed the Pacific: from Chile in February 2010, from Japan in March 2011 and from Tonga in January 2022. The tide is fitted on the month before and subtracted.

::::{figure}
:label: fig-gp-tops-data

:::{anywidget} figures/tops.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Sea level above the tide in Monterey harbour for three days in February 2010. For 14 hours it is a smooth line, then the tsunami arrives and the level swings by plus and minus 20 cm, for more than two days. The first twelve hours of this are shaded as the window that we fit, and the next three as the hidden ones"
}
:::

The real data. Twelve hours are 120 readings, and the next three hours are hidden.
::::

There is a judge. Breaker and others took the same gauge and the same tsunami of 2010 with methods that have nothing to do with a GP, and found 21 to 22, 26 to 27, 34 to 35 and 52 to 57 minutes [@breaker2011].

:::{dropdown} Code: three days of sea level

No login is needed.

```python
import io
import urllib.request

import numpy as np

SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/nosCoopsWLV6.csvp"


def readings(start, stop):
    """Sea level in Monterey harbour, cm, every six minutes."""
    ask = f"?time,waterLevel&stationID=%229413450%22&datum=%22MSL%22&time%3E={start}&time%3C{stop}"
    with urllib.request.urlopen(SERVER + ask) as page:
        text = io.StringIO(page.read().decode())
    return 100 * np.genfromtxt(text, delimiter=",", skip_header=1, usecols=1)


def waves(hours):
    periods = (12.4206, 12.0, 12.6583, 11.9672, 23.9345, 25.8193, 24.0659, 26.8684, 6.2103, 6.1033)
    turn = 2 * np.pi * hours[:, None] / np.array(periods)
    return np.concatenate([np.ones((len(hours), 1)), np.cos(turn), np.sin(turn)], axis=1)


before = readings("2010-01-30T06:00:00Z", "2010-02-27T06:00:00Z")
level = readings("2010-02-27T06:00:00Z", "2010-03-02T06:00:00Z")
# the tide of the month before, continued
A = waves(0.1 * np.arange(-len(before), 0))
tide = waves(0.1 * np.arange(len(level))) @ np.linalg.solve(A.T @ A + np.eye(21), A.T @ before)
first = 156  # one hour after the wave came
y, y_new = np.split((level - tide)[first : first + 150], [120])
```
:::

(gp-tops-idea)=
## The idea

**ELI5: rain on a mountain range.** You stand somewhere in the mountains in thick fog, and you want to reach the highest peak. You can only feel where it goes up. So you go up, and after an hour you stand on a peak. Is it the highest? You can't know. But if 48 friends start at 48 random places, and each one calls you from the top and tells you the height, then you take the highest. How many friends stand on the same peak tells you how *wide its foot* is. It doesn't tell you how high it is.

This last point is the trap of this page.

:::{prf:algorithm} Many starts
:label: gp-tops-alg

**Input:** readings $\vect{y}$, a kernel, a prior for the settings.

1. Draw $E$ starts from the prior, and climb from all of them at once ([Step 2](#gp-tops-step-2)).
2. Sort the names away: two answers that only swap the names of two swings are one answer ([Step 3](#gp-tops-step-3)).
3. Compare the *heights*, not the numbers of visitors ([Step 3](#gp-tops-step-3)).
4. If several tops are close, weigh each with the volume below it ([Step 4](#gp-tops-step-4)).

**Output:** the tops, and a weight for each.
:::

(gp-tops-model)=
## The model

:::{prf:assumption} Three swings that fade
:label: gp-tops-a1
:enumerator: A1

The sea level above the tide is a sum of three swings and a slow curve. With $d$, the time between two readings in hours,

$$
k(d) = e^{-|d| / \tau} \sum_{j=1}^{3} \sigma_j^2 \cos\!\left(\frac{2 \pi \cdot 60\, d}{T_j}\right) + 15^2 \exp\!\left(-\frac{d^2}{2 \cdot 4^2}\right)
$$ (gp-tops-eq-model)

with a period $T_j$ in minutes (hence the 60) and a size $\sigma_j$ in cm for each swing. The memory $\tau$, in hours, says how soon a swing forgets its beat.
:::

:::{aside}
**A1 breaks** when a new wave train comes in and pushes the bay again. The slow curve, 15 cm and four hours, is what the weather and the tide table leave over. It is fixed.
:::

Each term is a swing with a random start, that is pushed a little all the time. The noise $\sigma_\varepsilon$ is as before.

:::{prf:assumption} Swings of a bay
:label: gp-tops-a2
:enumerator: A2

$$
\log T_j \sim \mathcal{N}(\log 35, 0.5^2), \quad \log \sigma_j \sim \mathcal{N}(\log 8, 0.7^2), \quad \log \tau \sim \mathcal{N}(\log 6, 0.7^2), \quad \log \sigma_\varepsilon \sim \mathcal{N}(\log 1.5, 0.5^2)
$$ (gp-tops-eq-prior)
:::

:::{aside}
**A2 breaks** with a fourth note. There are at least four, and we give the model room for three. It must choose.
:::

These are eight settings: $\gvect{\theta} = (T_1, T_2, T_3, \sigma_1, \sigma_2, \sigma_3, \tau, \sigma_\varepsilon)$.

(gp-tops-step-1)=
### Step 1: Look at the tops

Uses [A1](#gp-tops-a1) and [A2](#gp-tops-a2).

Hold two swings at 35 and 57 minutes, and move the period of the third one:

::::{figure}
:label: fig-gp-tops-line

:::{anywidget} figures/tops.mjs
:css: figures/start.css

{
  "figure": "period",
  "alt": "The log posterior over the third period from 14 to 80 minutes. There are sharp tops at 17, 22 and 27 minutes and low, wide ones at 35 and 57. The one at 27 is the highest, the one at 17 is one nat lower and the one at 22 two nats"
}
:::

Computed for the first twelve hours after the tsunami of Chile.
::::

The tops at 22 and 27 minutes are notes of the bay. This isn't a numerical accident: **every top is a different true thing about the bay**, and the model has room for one of them.

How wide is such a top? The readings cover a time $W$. A wrong period is out of step by half a swing at the end when

$$
\left| \frac{W}{T} - \frac{W}{T'} \right| = \frac{1}{2} \quad \Longrightarrow \quad |T' - T| \approx \frac{T^2}{2 W}
$$ (gp-tops-eq-width)

For 27 minutes and twelve hours this is half a minute. In practice the tops are wider, because the swings forget, but the rule stays: **longer records make sharper tops, and sharper tops are harder to hit.** More data makes this problem worse, not better.

Now let two periods move:

::::{figure}
:label: fig-gp-tops-land

:::{anywidget} figures/tops.mjs
:css: figures/start.css

{
  "figure": "land",
  "alt": "A map over the first and the second period, both from 14 to 80 minutes. The good settings form a cross: one period must be near 35 minutes, the other can be nearly anything. On the arms of the cross are knots at 17, 22, 27 and 57 minutes. The map is the same if one swaps the two axes"
}
:::

Computed, with the third swing at 57 minutes. For each pair the best of nine pairs of sizes is taken.
::::

One period must be near 35 minutes, this is the loudest note. The map is a mirror of itself, because it doesn't matter which of the swings is called the first. With three swings each answer is there $3! = 6$ times.

(gp-tops-step-2)=
### Step 2: Climb from everywhere at once

Uses [Eq. %s](#gp-tops-eq-prior).

A good start is a draw from the prior: it is where the answer could be. All climbs do the same work on other numbers, so JAX can do them side by side. In pyrox this is `ensemble_map`. It takes a function that draws a start, and one that gives the log evidence and the log prior, and runs Adam for all $E$ members.

::::{figure}
:label: fig-gp-tops-climbs

:::{anywidget} figures/tops.mjs
:css: figures/start.css

{
  "figure": "climbs",
  "alt": "48 curves of the log posterior over 300 steps of the optimizer. All rise steeply in the first 50 steps and then lie flat on different heights, from 0 to 28 nats below the best one. Three of them, in green, reach the top"
}
:::

Computed. Move the slider to see another window. After 100 steps nearly nothing happens any more: more steps don't help, only more starts.
::::

:::{dropdown} Code: 48 climbs

It takes about half a minute.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import optax
from pyrox.inference import ensemble_map

jax.config.update("jax_enable_x64", True)
t, t_new = jnp.split(0.1 * jnp.arange(150), [120])  # hours
MIDDLE = dict(period=35.0, size=8.0, memory=6.0, noise=1.5)
SPREAD = dict(period=0.5, size=0.7, memory=0.7, noise=0.5)
SHAPE = dict(period=(3,), size=(3,), memory=(), noise=())


# user
def start(key):
    """A draw from the prior, in logarithms."""
    keys = dict(zip(MIDDLE, jr.split(key, 4)))
    return {k: jnp.log(MIDDLE[k]) + SPREAD[k] * jr.normal(keys[k], SHAPE[k]) for k in MIDDLE}


# user
def swings(d, p):
    d, p = abs(d), {k: jnp.exp(v) for k, v in p.items()}
    turn = jnp.cos(2 * jnp.pi * 60 * d[..., None] / p["period"])
    slow = 15**2 * jnp.exp(-0.5 * (d / 4) ** 2)
    return jnp.exp(-d / p["memory"]) * (p["size"] ** 2 * turn).sum(-1) + slow


# user
def log_joint(p, t, y):
    K = swings(t[:, None] - t, p) + jnp.exp(2 * p["noise"]) * jnp.eye(len(t))
    evidence = jax.scipy.stats.multivariate_normal.logpdf(y, jnp.zeros(len(t)), K)
    prior = sum(jax.scipy.stats.norm.logpdf(p[k], jnp.log(MIDDLE[k]), SPREAD[k]).sum() for k in MIDDLE)
    return evidence, prior


# today (pyrox)
ends, losses = ensemble_map(
    log_joint, start, ensemble_size=48, num_epochs=300, data=(t, jnp.asarray(y)),
    seed=jr.key(0), optimizer=optax.adam(optax.cosine_decay_schedule(0.1, 300)),
)  # fmt: skip
```
:::

(gp-tops-step-3)=
### Step 3: Popular is not good

How many of the 48 starts end on each top? And how much does this top weigh? (The weight comes in the next step.)

::::{figure}
:label: fig-gp-tops-tops

:::{anywidget} figures/tops.mjs
:css: figures/start.css

{
  "figure": "tops",
  "alt": "Two rows of bars for the tops of the first window. The best one, 27, 35 and 57 minutes, was found by 3 of 48 starts and has 32 percent of the weight. The most popular one, 17, 35 and 57 minutes, has 23 starts and 46 percent. 34, 36 and 57 has 12 starts and 11 percent"
}
:::

Computed. Go to window 9: one start of 48 finds the top with nearly all of the weight.
::::

In window 2, 18 of the 48 starts end with **three swings of the same period**, 36.9 minutes. It is the loudest note, all three swings run to it, and from there it is downhill in every direction. This answer is 10 nats worse than the best one, which three starts have found. If you only look at how often an answer comes back, you will be very sure of a wrong one.

Over all 15 windows:

| Starts | Chance to find the best top (of those that we know) |
|--:|--:|
| 1 | 25 % |
| 4 | 57 % |
| 8 | 72 % |
| 16 | 84 % |
| 32 | 93 % |

If a share $s$ of the starts reaches the best top, then $E$ starts miss it with the probability $(1 - s)^E$. To be 95 % sure we need

$$
E \ge \frac{\log 0.05}{\log (1 - s)} \approx \frac{3}{s}
$$ (gp-tops-eq-starts)

For $s = 1/4$ these are 11 starts, for our first window with $s = 3/48$ they are 47. We have used 48, so in some windows there may be a better top that nobody has seen. A simple check: **if only one start has found your best top, you don't have enough starts.**

(gp-tops-step-4)=
### Step 4: Weigh the tops

In the first window three tops are within two nats of each other. To pick the first one would be the mistake of [the last page](#gp-ridge) again. We want to average, and each top should count with its share of the posterior. This is its volume: the height, times how wide it is in every direction. With the curvature $\mat{H}_m$ of the log posterior at the top $\hat{\gvect{\theta}}_m$,

$$
w_m \propto p(\vect{y}, \hat{\gvect{\theta}}_m) \, |\mat{H}_m|^{-1/2}
$$ (gp-tops-eq-weight)

This is a Laplace approximation, done once for each top. The curvature is a matrix of $8 \times 8$, and JAX gives it to us. An end that isn't a real top, but a saddle, has a negative curvature and gets no weight.

An **ensemble** in the usual sense gives each of the 48 members the same weight. This is something else: the weight of a top is then the size of its foot. It is easy, and it isn't the posterior.

:::{dropdown} Code: count and weigh

```python
from jax.flatten_util import ravel_pytree

height = -np.asarray(losses[:, -1])
periods = np.sort(np.exp(ends["period"]), axis=1)  # the names of the swings mean nothing
tops = []  # (height, volume, periods, starts)
for j in np.argsort(-height):
    same = [q for q in tops if abs(periods[j] / q["periods"] - 1).max() < 0.015]
    if same:
        same[0]["starts"] += 1
        continue
    end, back = ravel_pytree({k: v[j] for k, v in ends.items()})
    H = -jax.hessian(lambda v: sum(log_joint(back(v), t, jnp.asarray(y))))(end)
    curved = np.linalg.eigvalsh(H)
    volume = height[j] - 0.5 * np.log(curved).sum() if curved.min() > 0 else -np.inf
    tops.append(dict(height=height[j], volume=volume, periods=periods[j], starts=1))

weight = np.exp([q["volume"] - max(q["volume"] for q in tops) for q in tops])
for q, w in list(zip(tops, weight / weight.sum()))[:5]:
    print(q["starts"], "starts", (q["height"] - tops[0]["height"]).round(1), "nats", f"{100 * w:.0f} %", q["periods"].round(1))
```

This gives 31 % for 27, 35 and 57 minutes, and 48 % for 17, 35 and 57. In the figure it is 32 % and 46 %, because there we climb the last bit with Newton steps, and tops with two equal swings count half: they have 3 copies and not 6.
:::

And what does NUTS say? It is the honest method of the last three pages, so let's try. We start four chains at random places, with 250 steps each:

| Chain | Middle of the periods, minutes | Weight of this top |
|--:|:--|--:|
| 1 | 16.9, 35.3, 57.2 | 46 % |
| 2 | 16.9, 34.9, 57.0 | 46 % |
| 3 | 22.2, 35.3, 57.0 | 7 % |
| 4 | 33.9, 35.8, 57.2 | 11 % |

**Each chain sits on one top and stays there.** The R-hat of the shortest period is 4.5, where it should be 1.0. NUTS explores a hill very well, but it doesn't jump over a valley. It took more than two minutes, four times as long as the 48 climbs. No chain has found the best top, and without R-hat we wouldn't know.

(gp-tops-test)=
### Running example: The next three hours

Does all of this matter for a forecast? We fit each of the 15 windows, and forecast the next 30 readings:

::::{figure}
:label: fig-gp-tops-next

:::{anywidget} figures/tops.mjs
:css: figures/start.css

{
  "figure": "next",
  "alt": "The last six hours of the first window as grey dots, and the next three hours in black, which swing between minus 5 and 33 cm. The blue forecast follows some of the swings, and its band holds nearly all readings"
}
:::

Computed. Compare the three ways to use the 48 climbs.
::::

| 450 hidden readings | Typical error | Inside, should be 95 % | Nats per reading |
|:--|--:|--:|--:|
| No swings at all, only the tide | 12.6 cm | | |
| One start, on average | | | −3.65 |
| All 48 the same | 10.3 cm | 99 % | −3.64 |
| Tops by weight | 10.4 cm | 98 % | −3.60 |
| Best top | 10.6 cm | 98 % | −3.59 |

The two averages are scored as one normal distribution with their mean and variance. For the tops by weight, the score of the mixture itself differs by less than 0.001 nats.

**The difference is small.** A random start loses 0.06 nats per reading, and the best top isn't better than the average over tops. The loud note at 35 minutes is in every answer, and it does most of the work. If you only want to fill a gap, then nearly every top will do.

(gp-tops-solved)=
### Running example: The notes of the bay

But we asked for the periods. Here they are, for all windows:

::::{figure}
:label: fig-gp-tops-chord

:::{anywidget} figures/tops.mjs
:css: figures/start.css

{
  "figure": "chord",
  "alt": "For each of the 15 windows the periods of the tops as dots, on an axis from 14 to 75 minutes. Four green bands show the periods from Breaker and others. The dots gather at 22, 27, 35 to 37 and 50 to 60 minutes, on or near the bands, and also at 16 minutes, where there is no band"
}
:::

Computed, against the published periods of the tsunami of 2010. Click on "Most popular end" to see what a vote would give.
::::

- **The loudest note is at 34 to 37 minutes**, in 13 of 15 windows. The best top of the first window, 27.3, 35.2 and 57.0 minutes, has three of the four published periods.
- **The model has room for three notes, and the bay has more.** So 22 and 27 minutes take turns, and the longest one appears in 9 windows.
- **At 16 minutes there is something that the paper doesn't name**, in 7 windows. Be careful with it. A clock that ticks every six minutes can't tell 16 minutes from its mirror, $1 / (1/6 - 1/16) = 9.6$ minutes. Some starts do end there, with the same fit. Only the prior prefers 16.
- **A vote loses notes.** The most popular ends have three equal periods in three windows. Of their dots 64 % lie near a published period, against 71 % with weights.

(gp-tops-cost)=
## What it costs

| Way | Work | One window of 120 readings |
|:--|:--|--:|
| 48 climbs with `ensemble_map` | $E \times$ 300 gradients, $N^3/3$ each, side by side | 30 s |
| The curvature of each top, after a few Newton steps | 8 gradients for each, a dozen tops | 10 s |
| NUTS, 4 chains, 250 steps | 27 gradients for each step | 140 s |

:::{tip}
Stop bad climbs early. After 100 of the 300 steps you can see in the figure which ones will not make it. Keep the best quarter, and use the time for new starts.
:::

(gp-tops-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-tops-a1), a steady memory | a second wave train arrives | a short memory, a large noise | shorter windows |
| [A2](#gp-tops-a2), three swings | there are more notes | different windows choose different notes | one swing more, and compare the evidence |
| enough starts | sharp tops, many settings | the best top has one visitor | [Eq. %s](#gp-tops-eq-starts), or starts from the peaks of a periodogram |
| round tops | short records | a weight from a curvature near zero | sample each top with NUTS |

(gp-tops-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| widths and sizes only, on one hill | one start, or two to be sure |
| a period, a change point, a mixture, a network for the inputs | 10 to 50 starts from the prior |
| you want a map or a short forecast | the best top is good enough |
| you want the settings themselves | all tops within a few nats, with weights |
| NUTS with R-hat above 1.05 | look at where the chains sit, before you make them longer |
| many similar records | [fit them together](#gp-groups): what one record can't decide, the others often can |

More on the tool itself is in the notebooks [ensemble primitives](../notebooks/ensemble_primitives_tutorial.ipynb) and [EnsembleMAP and EnsembleVI](../notebooks/ensemble_runner_tutorial.ipynb).

(gp-tops-words)=
## Words and symbols

{term}`MAP estimate <MAP estimate>` has its entry on the last page. New here are:

:::{glossary}
Seiche
: A standing swing of the water in a bay, a harbour or a lake. The shape of the basin decides the period.

Multimodal
: With several tops. A posterior is multimodal when quite different settings explain the data, and the ones between them don't.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $W$ | readings in a window, its length | 120, 12 | —, h |
| $d$ | time between two readings | $\mathbb{R}$ | h |
| $T_j$, $\sigma_j$ | period and size of a swing | $\mathbb{R}_{>0}$ | min, cm |
| $\tau$ | memory of the swings | $\mathbb{R}_{>0}$ | h |
| $\sigma_\varepsilon$ | noise | $\mathbb{R}_{>0}$ | cm |
| $\gvect{\theta}$ | all settings | $\mathbb{R}^8$ | — |
| $E$, $s$ | starts, and the share of them that ends on the best top | 48, $[0, 1]$ | — |
| $\hat{\gvect{\theta}}_m$, $\mat{H}_m$, $w_m$ | a top, its curvature, its weight | $\mathbb{R}^8$, $\mathbb{R}^{8 \times 8}$, $[0, 1]$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-ringing-bay/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-ringing-bay).
