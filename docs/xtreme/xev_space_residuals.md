---
title: "22.4 · Residuals in space and time"
subtitle: "Extremes and events · space-time events"
short_title: "22.4 Residuals"
description: "Count the quakes in cells and compare with what the model expects. It sounds easy, but the textbook's limit is wrong for a model with memory. Made years give the right one, and five ways to look at what's left over tell you which mistake the model makes."
label: "xev-space-residuals"
date: "2026-12-31"
keywords: ["Pearson residuals", "chi-square test", "goodness of fit", "ETAS", "point process residuals", "anisotropic aftershocks", "parametric bootstrap", "Central Italy", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

The model of [22.3](#xev-etas) draws clouds of aftershocks that are round. The faults of Central Italy are long, so that must be wrong. Would you have seen it? We count the quakes in cells and subtract what the model expects. The usual χ² test on a fine map finds nothing. **But its limit isn't valid here: made years of the same model stay far below it, and the real year lies above all 200 of them.** The directions of the aftershocks then say what's wrong. With long clouds that's mended, and on the map some patches stay.

+++

(xev-space-residuals-problem)=
## The problem

You have a model that says how many quakes to expect at each place and moment. A year has passed. **Where did it expect too many, where too few, and is that more than bad luck?**

If you've worked with a sea level model, you know the job. You subtract the model from the altimeter, make a map, and look for a pattern: a stripe along the coast, a blob where the eddies are. Each pattern tells you what the model doesn't know. Here there's no field to subtract, only dots. So first we have to turn dots into numbers.

Time alone we've checked in [18.1](#xev-rescaling), by stretching the clock. With places there's no clock to stretch, so we count in cells.

### Running example: ETAS in Central Italy

It's the year of [22.3](#xev-etas): 1,019 quakes of magnitude 3 or more, from August 2016 to August 2017, and the ETAS model with round clouds. One thing is different. Nine quakes had a magnitude of 5 or more. We take these as given, and count only the 1,010 smaller ones. Otherwise a made year would differ from the real one mostly by its large quakes, and next to that you'd see nothing.

(xev-space-residuals-idea)=
## The idea

**ELI5: the baker.** A baker bakes 100 rolls each day and writes down what's left. Three rolls left says nothing. But if on Mondays it's always 20, they're doing something wrong about Mondays. The total tells you *that* there's a mistake. Sorting the leftovers by day, by kind of roll or by shop tells you *which*. And how many leftovers are normal? For that the baker needs days on which they did everything right.

We have no such days. But we can make them, with the model itself.

:::{prf:algorithm} From a model to its mistakes
:label: xev-space-residuals-alg

**Input:** the events, and a model that gives the rate.

1. Count the events in cells, and add up the rate in each cell ([Step 1](#xev-space-residuals-step-1)).
2. Make years from the model, fit each one again, and see how large the leftovers usually are ([Step 2](#xev-space-residuals-step-2)).
3. Sort the leftovers in other ways: by time, by direction, by distance ([Step 3](#xev-space-residuals-step-3)).
4. Mend the model, and look where the new one is better ([Step 4](#xev-space-residuals-step-4)).

**Output:** what the model doesn't know, and where.
:::

(xev-space-residuals-model)=
## The steps

(xev-space-residuals-step-1)=
### Step 1: Came minus expected

Take a cell $A$ of the map and add up the rate in it over the whole year. That's the number of quakes that the model expects there, $\Lambda(A)$. Then $N(A)$ came. The **Pearson residual** divides the difference by its usual size, since a count with mean $\Lambda$ varies by about $\sqrt{\Lambda}$:

$$
R(A) = \frac{N(A) - \Lambda(A)}{\sqrt{\Lambda(A)}}
$$ (xev-space-residuals-eq-residual)

So 2 or −2 is a bit unusual, and 4 is a lot.

::::{figure}
:label: fig-xev-space-residuals-cells

:::{anywidget} figures/space_residuals.mjs
:css: figures/start.css

{
  "figure": "cells",
  "alt": "Maps of the window in cells. For the real year with round clouds one coarse cell with Visso in its southwest corner stands out, with 104 quakes where 70 were expected, a residual of 4.1. In the made year no cell goes beyond 3"
}
:::

Red cells had more quakes than expected, blue ones fewer. Compare the real year with a made one, where the model is right.
::::

Switch between "Came" and "Expected". They look nearly the same, and that's typical: a model with memory is always close, since it sees the quakes and follows them. **Only the residual shows you the rest.**

The cell with 104 quakes has Visso in its southwest corner. The model expected 70. Is that a mistake or luck? With 55 cells, one of them has to be the largest. In made years, where nothing is wrong, the largest is between 1.6 and 3.0 in nine of ten.

(xev-space-residuals-step-2)=
### Step 2: How large is usual?

To judge all cells at once, add up the squares:

$$
\chi^2 = \sum_A R(A)^2
$$ (xev-space-residuals-eq-chi)

The textbook says: with $K$ cells and $p$ fitted numbers, compare this with a χ² law with $K - p$ degrees of freedom. We do that on the fine map, with 330 cells and 8 numbers. The limit is 365, and we find 209. All fine?

No. That limit has two conditions. Each cell should expect at least about five quakes, and here 86 % of the cells expect fewer. Half of them expect less than 0.3. And the count and the expected number shouldn't know of each other. In a Hawkes process they do: when a burst comes in a cell, it raises the rate in that same cell, so $\Lambda(A)$ goes up with $N(A)$. The residual gets smaller than the textbook thinks.

:::{prf:assumption} The textbook's limit holds
:label: xev-space-residuals-a1
:enumerator: A1

The expected numbers are fixed before the quakes come, and they aren't small.
:::

So we make our own limit. Take the fitted model, make 200 years with it, **fit the model again to each made year**, and compute χ² for each of them. That's what you'd get if the model were right.

::::{figure}
:label: fig-xev-space-residuals-usual

:::{anywidget} figures/space_residuals.mjs
:css: figures/start.css

{
  "figure": "usual",
  "alt": "For five views the χ² of the real year, the range of made years and the textbook's limit. On the fine map the made years range from 133 to 192, the real year has 209, and the textbook's limit is 365. On directions the real year has 44 and the made ones 3 to 11"
}
:::

Red dots right of the band mean: the model is wrong here.
::::

| View, round clouds | Cells | This year | Made years, 90 % | Textbook's limit |
|---|--:|--:|--:|--:|
| map, 5 × 5 km | 330 | **209** | 133 to 192 | 365 |
| map, 15 × 10 km | 55 | **93** | 30 to 54 | 64 |
| year | 12 | **21** | 5 to 17 | 9 |
| direction | 12 | **44** | 3 to 11 | 9 |
| distance | 7 | 5 | 1 to 7 | |

Look at the first row. A right model gives about 160 there, half of what the textbook thinks. Our 209 lies above all 200 made years. **So on the fine map the textbook lets a wrong model pass with the best mark.** On the 12 parts of the year it's the other way round: there its limit is 9, and a right model would fail half of the time.

Why fit each made year again? Our own numbers were fitted to the year that we test, so they sit close to it. If you leave that out, the limits come out too high: 57 instead of 54 on the coarse map, and 8 instead of 7 for the distances. It's the same as in [18.1](#xev-rescaling).

Here's a small one that you can run. The model is right, by construction:

:::{dropdown} Code: a right model against the textbook's limit

```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.operators import SpatioTemporalHawkes
from scipy import stats

jax.config.update("jax_enable_x64", True)
side, length = 10.0, 40.0  # km, days
# quakes a day and km² by themselves, children each, one over their mean wait, width of the cloud in km
own, children, decay, width = 0.01, 0.6, 1.0, 0.7
box, days = RectangularDomain(jnp.zeros(2), jnp.full(2, side)), TemporalDomain(0.0, length)
model = SpatioTemporalHawkes(own, children, decay, width, box, days)


def make(rng):
    """A record of the model: quakes by themselves, then their children, and theirs."""
    first = rng.poisson(own * side**2 * length)
    parents = np.c_[rng.uniform(0, length, first), rng.uniform(0, side, (first, 2))]
    record = [parents]
    while len(parents):
        born = np.repeat(parents, rng.poisson(children, len(parents)), axis=0)
        born[:, 0] += rng.exponential(1 / decay, len(born))
        born[:, 1:] += rng.normal(0, width, (len(born), 2))
        inside = (born[:, 0] < length) & np.all((born[:, 1:] > 0) & (born[:, 1:] < side), axis=1)
        parents = born[inside]
        record.append(parents)
    record = np.concatenate(record)
    return record[np.argsort(record[:, 0])]


edges = [np.linspace(0, end, n + 1) for n, end in ((4, length), (5, side), (5, side))]
fine = [(np.arange(n) + 0.5) * end / n for n, end in ((160, length), (20, side), (20, side))]
nodes = np.stack([axis.ravel() for axis in np.meshgrid(*fine, indexing="ij")], axis=1)
volume = length * side**2 / len(nodes)  # days times km² a node stands for
rate = jax.jit(lambda *record: model.intensity(*record))  # given the quakes before each time

chi2, sizes = [], []
for seed in range(100):
    seen = make(np.random.default_rng(seed))
    padded = np.zeros((300, 3))
    padded[: len(seen)] = seen
    real = np.arange(300) < len(seen)
    rates = rate(nodes[:, 1:], nodes[:, 0], padded[:, 1:], padded[:, 0], real)
    count, _ = np.histogramdd(seen, edges)
    expected, _ = np.histogramdd(nodes, edges, weights=np.asarray(rates) * volume)
    chi2.append(((count - expected) ** 2 / expected).sum())
    sizes.append((len(seen), expected.sum()))

limit = stats.chi2.ppf(0.95, count.size)
print("quakes a record, made and expected: {:.0f} and {:.0f}".format(*np.mean(sizes, axis=0)))
print(f"chi-square {np.mean(chi2):.0f} on average, with {count.size} cells")
print(f"above the textbook's limit of {limit:.0f}: {np.mean(chi2 > limit):.0%} of the right models")
print(f"the limit from the made records: {np.quantile(chi2, 0.95):.0f}")
```

A right model with children has a χ² of 66 on 100 cells. Set `children` to nearly zero and raise `own` to 0.022, so that there are as many quakes: then it's 101, as the textbook says. So it's the children that make the difference. For one record, `ipp_spatiotemporal_pearson_residuals` in `pyrox-xtreme` does the counting, for any function that gives the log of the rate.
:::

(xev-space-residuals-step-3)=
### Step 3: Sort them another way

The map says that something's wrong. It doesn't say what. So ask questions that you'd have about the mistake.

**Does it hold through the year?** Cut the year into 12 parts of a month:

::::{figure}
:label: fig-xev-space-residuals-year

:::{anywidget} figures/space_residuals.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "Residuals through the year. The third part, from mid October to mid November, has 3.1, above the band. All later ones lie below zero, and the one with January's shocks below its band"
}
:::

Residuals of the 12 parts of the year.
::::

In the third part, with Visso and Norcia, 526 came and 460 were expected. After that all nine parts are a bit too high, but only the one with the shocks of January leaves its band. So the model was too low for the burst of Visso and Norcia, and not for those of August and January.

**Do the children lie on all sides?** For each small quake the model gives the chance that it's a child of one of the nine large ones ([Zhuang's trick](#xev-etas-test)). Add up these chances by the direction from the parent:

::::{figure}
:label: fig-xev-space-residuals-directions

:::{anywidget} figures/space_residuals.mjs
:css: figures/start.css

{
  "figure": "directions",
  "alt": "A rose of directions. Round clouds expect the same number in each of 12 directions, about 28. Between northwest and north there are 40 to 46, and from east-northeast to east-southeast only 17. Long clouds expect that shape"
}
:::

The area of a wedge is a number of children. Opposite directions are counted together.
::::

**There it is.** Round clouds expect 28 children in each direction. A little west of north, 46 came. Across that, only 17. These aren't counts, by the way. Nobody knows the parents, so "came" is a sum of chances, and the chances come from the model. With long clouds the same direction has 77. That's one more reason for made years: they go through the same steps.

The Apennines run from northwest to southeast, and so do their faults. χ² is 44, where made years have 3 to 11.

**Are they at the right distance?** Yes. χ² is 5, and made years have 1 to 7. So the long tail of 22.3 does its job.

Compare that with the map: 209 instead of 192, that's "something's odd". For the directions it's 44 instead of 11, with 12 numbers instead of 330. **A view that asks the right question beats a view with many cells.**

(xev-space-residuals-step-4)=
### Step 4: Mend it

Make the clouds long. Turn the axes by an angle $\varphi$ from north, and stretch:

$$
|\mathbf{r}|^2 \; \to \; \frac{r_\parallel^2}{s} + s\, r_\perp^2
$$ (xev-space-residuals-eq-long)

$r_\parallel$ is the way along the long axis and $r_\perp$ the way across it. The area stays the same, so nothing else in the model changes. The fit says $s = 2.1$ and an axis 16° west of north. So the clouds are twice as long as wide.

Now press "Long clouds" in the figures above. The directions fit: χ² is 6, and usual is 3 to 11. The coarse map goes from 93 to 75. But usual is 27 to 53, so it's still wrong. And the fine map even gets worse, from 209 to 229.

How can a better model have a worse χ²? More than half of the rise comes from one cell of 5 by 5 km, east of Visso. It had 26 quakes. The round clouds expected 11 there, the long ones only 9. We come back to it [below](#xev-space-residuals-left). χ² squares each miss, so one bad patch can outweigh many small gains. The likelihood counts each quake once. So for two models, compare their log-likelihoods, cell by cell:

$$
\begin{aligned}
\Delta(A) = {} & \sum_{k \in A} \log \frac{\lambda_2(t_k, \mathbf{x}_k)}{\lambda_1(t_k, \mathbf{x}_k)} \\
& - \big(\Lambda_2(A) - \Lambda_1(A)\big)
\end{aligned}
$$ (xev-space-residuals-eq-better)

These are the **deviance residuals** of Clements and others [@clements2011]. They add up to the whole gain.

::::{figure}
:label: fig-xev-space-residuals-better

:::{anywidget} figures/space_residuals.mjs
:css: figures/start.css

{
  "figure": "better",
  "alt": "A map of the gain in each cell. Red cells follow the band from north of Visso past Norcia to Amatrice. A few blue ones lie between them. All cells add up to 75 nats"
}
:::

Red: the long clouds say it better.
::::

Long clouds gain 75 nats on the year for two more numbers. That's a lot. On the ten hidden months, with fits to the first 62 days, they gain 0.04 nats a quake. For one quake that's little, and for all 818 it's about 30 nats. **So the mistake is real, but the forecast doesn't gain much from mending it.** I haven't tried it on the weekly maps of 22.3.

(xev-space-residuals-test)=
## Which view finds which mistake?

We were lucky to know what to look for. How good are these views in general? Make years with a known mistake, 60 of each kind, and count how often each view gives an alarm. The limit is the one that 95 % of the right years stay below.

::::{figure}
:label: fig-xev-space-residuals-study

:::{anywidget} figures/space_residuals.mjs
:css: figures/start.css

{
  "figure": "study",
  "alt": "A table of alarms. Long clouds are found by the direction in 100 % of the years and by the fine map in 22 %. A long tail is found by the distance in 100 % and by the fine map in 32 %. Missing magnitudes are found by every view. Lost quakes are found by the year in 25 % and by the others in 10 % or less"
}
:::

How often a view finds the mistake. The first row is a model without one.
::::

The mistakes are:

- **long clouds:** the year is made with long clouds, and the model has round ones.
- **a long tail:** the year has a power law in space, and the model a normal cloud.
- **magnitudes:** large quakes have more children and wider clouds, and the model doesn't know.
- **lost quakes:** half of the quakes in the twelve hours after each large one are missing from the list.

Three things to take home.

**For these two mistakes the right question finds it every time.** Direction finds the long clouds in all 60 years, and distance finds the tail in all 60. The two maps see the same mistakes in a fifth to half of the years. So look at the maps last, not first.

**A model that forgets the magnitudes fails everywhere.** That's the easy kind of mistake.

**And some mistakes stay hidden.** When half of the quakes are missing in the hours after each large one, the best view gives an alarm in one year of four. But the same view gives one in one year of six when nothing is wrong. So none of them really finds it. In a few of these years I looked at the fitted numbers: the fit lets the children come later, and so it covers the hole. None of these views shows you what isn't in the list. For that you have to know how the list was made.

The first row should be 5 %. It goes from 3 to 17 %, because 60 years are few, for the limits and for the count. So don't read much into a difference of 10.

(xev-space-residuals-left)=
### What's left

The cell with Visso in its corner still has 104 quakes, and the long clouds expect 73. Look closer: most of the extra ones came in a patch of 5 by 5 km. It had 26 quakes, 12 of them on 30 October, the day of Norcia, and the model expected 9 for the whole year. That patch lies 16 km northeast of the epicentre of Norcia. One possible reason: a rupture isn't a point, and ours is one. ETAS lets the cloud start at the epicentre, and only makes it wide.

I haven't tried to mend that. You'd need the shape of each rupture, for example from radar images of the ground before and after. **A residual that you can't mend still helps: now you know where not to trust the map.**

(xev-space-residuals-breaks)=
## When the assumptions break

| What you do | Fails when | Then |
|---|---|---|
| compare χ² with the textbook ([A1](#xev-space-residuals-a1)) | cells expect less than five, or the events trigger others | made years, fitted again |
| choose the cells | too fine: each cell is empty. Too coarse: the mistakes cancel | two sizes, and views that aren't cells |
| look at many views | one of twenty gives an alarm by chance | say how many you looked at |
| test on the data of the fit | a flexible model hides its mistakes | hidden months, as in [22.3](#xev-etas) |
| hold the large quakes fixed | you want to know if *these* are likely | the forecasts of 22.3 |

(xev-space-residuals-which)=
## Which one to use

| Your question | Use |
|---|---|
| is the timing right? | time rescaling, [18.1](#xev-rescaling) |
| is there a mistake on the map? | Pearson residuals on two sizes of cells, with made years |
| what kind of mistake? | sort by direction, distance, time of day, size |
| which of two models, and where? | the log-likelihood by cell |
| will it matter for my forecast? | hidden data |

If you remember one thing: **the model must make the years that you compare with. A limit from a table is for another problem.**

(xev-space-residuals-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $A$, $K$ | a cell, and how many there are | —, $\mathbb{N}$ | — |
| $N(A)$ | the quakes that came in the cell | $\mathbb{N}$ | — |
| $\Lambda(A)$ | the integral of the rate over the cell, given the quakes before | $\mathbb{R}_{>0}$ | — |
| $R(A)$ | the Pearson residual | $\mathbb{R}$ | — |
| $\chi^2$, $p$ | the sum of the squared residuals, and the count of fitted numbers | $\mathbb{R}_{>0}$, $\mathbb{N}$ | — |
| $s$, $\varphi$ | how much longer than wide a cloud is, and its direction | $\mathbb{R}_{>0}$, $\mathbb{R}$ | —, degrees |
| $r_\parallel$, $r_\perp$ | the way along and across the long axis | $\mathbb{R}$ | km |
| $\Delta(A)$ | the gain of model 2 over model 1 in the cell | $\mathbb{R}$ | nats |

The expected number in a cell uses the clouds as 2,000 points each, so it has no error from a grid in time, and only a small one in space. Made years keep the nine large quakes and draw the magnitudes of the others below 5. The children by direction and distance include the ones that are expected in the window only.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-italy-aftershocks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-italy-aftershocks). The data is the catalogue of Tan and others ([Zenodo](https://zenodo.org/records/4736089), CC BY 4.0). Residuals of point processes on a map are from [@baddeley2005].
