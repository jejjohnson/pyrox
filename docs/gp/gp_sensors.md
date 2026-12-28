---
title: "18.2 · Sensor placement: where to measure next"
subtitle: "Gaussian processes · decide"
short_title: "18.2 Sensor placement"
description: "You have eight thermometers for the Great Barrier Reef, and all of them have to be in the water before the first one says anything. A GP can choose the places, since its error bars don't depend on what you measure. But if you send the thermometers to where the GP is least sure, they end up at the edge of the map, and any eight places on the reef would have been better."
label: "gp-sensors"
date: "2026-12-28"
keywords: ["Gaussian processes", "sensor placement", "experimental design", "mutual information", "submodularity", "greedy algorithm", "Great Barrier Reef", "sea surface temperature", "pyrox"]
abbreviations:
  GP: Gaussian process
  SST: sea surface temperature
---

+++ {"part": "abstract"}

In [18.1](#gp-bayes-opt) each run told us where to do the next one. Sensors are often different. You choose all places first, and then you go out once and leave them there. With a GP you can do this, because its variance doesn't depend on the readings, only on where they are. We choose places for eight thermometers around the Great Barrier Reef and test them on 48 months that no rule has seen. One after the other is almost as good as trying every set, and there's a proof of why. The rule itself matters more. Eight thermometers that are placed for the reef are as good there as thirty that are placed for the whole sea.

+++

(gp-sensors-problem)=
## The problem

Every observing network started with somebody and a map: moorings across the equator, tide gauges, weather stations, seismometers. A place costs money for many years, and you can't try all of them out. Which ones are worth it?

### Running example: Eight thermometers for a reef

Corals live a bit below the temperature that kills them. If the sea is about 1 °C warmer than in a normal summer, and this goes on for weeks, they lose their algae and turn white. The Great Barrier Reef had such summers in 2016, 2017, 2020, 2022 and 2024, over hundreds of kilometres [@hughes2017].

Satellites see the temperature of the surface. Say that we also want thermometers in the water. **We get eight of them, for a sea of 1,600 by 1,300 km. Where do they go?**

::::{figure}
:label: fig-gp-sensors-summers

:::{anywidget} figures/sensors.mjs
:css: figures/start.css

{
  "figure": "summers",
  "alt": "A map of the sea off Queensland in March 2024, with cells of a quarter of a degree. Nearly everything is one to one and a half degrees warmer than normal, in large patches. Small circles mark the cells with reefs, in a band along the coast from the north to the south"
}
:::

How much warmer than normal the sea was, in six months. The circles are the 119 cells with reefs, out of 2,061.
::::

We use the satellite's monthly temperatures [@skirving2020] as the truth, so that we can test any choice. A thermometer in our test reads the temperature of its cell plus noise of 0.2 °C, since it hangs at one place and the cell is 28 km wide. **So the sea is real and the thermometers aren't.**

We look at January to March, at the end of the summer, and always at the difference to a normal month. The 74 months from 1986 to 2010 are for the settings. The 48 months from 2011 to 2026 are for the test.

:::{dropdown} Code: the sea in March 2024

A coarser version of the map, small enough to type it in. The letters are temperatures.

```python
import itertools

import jax.numpy as jnp
import kernellib as kl
import numpy as np
from pyrox_gp import GPPrior

# March 2024 on cells of half a degree, from 143° E, 11° S: a = normal, b = 0.1 °C warmer, ... A capital has reefs, a dot is land
MARCH_2024 = """
mmLmnnmnnmmmmmmlklkjjkkkkj
mNLmmmmmlllllllllmmlkjjkkj
.MMnmmlmmmmllkkklmmmlkklkk
.LMnnnmmmnnmllllllmmmllllk
.LMnnnnnononnmmmllmmmlllll
..Moooonoooonnnnmmnmmlllll
..KMNoooooonnnnnnnnnmmmmml
..j.MNoooooonmmnooonmmmnmm
.....kNnoooonnnooooonnnnmm
.....iMoooooooopoooonnnmll
.....HMooooooooooooonnmmll
.....iKooonnnnopopponmmmml
......JLoonnnnooppppommmmm
.......Inonmnnnoponoonnnmm
.......GKmmmmnnnnnopoooonm
.......gHJKlmmmmnopppooonn
.......hhiJKllllmopponnonn
........jiIJJKKkkmoooljlmn
...........jJKKkjkmnmjhhjl
............ikKKJjjlmkihil
............ijkKkjJJKkihjl
.............ikklKKKKjihjm
.............ijkklKKKjighk
..............gjkmlLLjhghi
................jllmmkhgij
................jkMmnlhhjl
.................jlmmliijk
...................lmmjjkl
""".split()
cells = [(row, column) for row, line in enumerate(MARCH_2024) for column, c in enumerate(line) if c != "."]
warmer = np.array([(ord(MARCH_2024[i][j].lower()) - ord("a")) / 10 for i, j in cells])
reef = np.array([MARCH_2024[i][j].isupper() for i, j in cells])
x = 111.2 * np.array([(-0.5 * i, 0.5 * j * np.cos(np.radians(18))) for i, j in cells])  # km

NOISE = 0.2  # °C, of a thermometer
field = kl.Matern(nu=0.5, lengthscale=2460.0, variance=0.58**2)  # the settings from 74 older months
C = np.asarray(field(jnp.asarray(x), jnp.asarray(x)))
print(f"{len(x)} cells of sea, {reef.sum()} with reefs; on the reef it was {warmer[reef].mean():.1f} °C too warm")
```
:::

(gp-sensors-idea)=
## The idea

**ELI5: friends in a dark house.** You're in a large dark house with four friends, and you want to know if somebody is in there. You wouldn't put two friends in the same room. That's half of it. The other half is easier to forget: if you only care about the kitchen, then don't send anybody to the attic, however little you know about the attic.

:::{prf:algorithm} Greedy placement
:label: gp-sensors-alg

**Input:** a kernel with its settings, the noise of a sensor, the places where a sensor may go, the places that you care about.

1. Compute how sure the GP would be with the sensors that are there. At first there are none.
2. For each free place: how much would one more sensor help there, for the places that you care about ([Step 2](#gp-sensors-step-2), [Step 4](#gp-sensors-step-4))?
3. Put a sensor where it helps the most. Go back to 1 until you have no more sensors.

**Output:** a list of places, in order of importance. No reading is needed.
:::

(gp-sensors-model)=
## The model

:::{prf:assumption} The field
:label: gp-sensors-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k), \qquad k(\vect{x}, \vect{x}') = \sigma_f^2 \exp\left( - \frac{\lVert \vect{x} - \vect{x}' \rVert}{\ell} \right)
$$ (gp-sensors-eq-kernel)

$f(\vect{x})$ is how much warmer than normal the sea is at $\vect{x}$. This is a Matérn-1/2 kernel, so the field is rough. We also tried smoother ones, and the 74 months are clearly against them.
:::

:::{prf:assumption} The sensors
:label: gp-sensors-a2
:enumerator: A2

$$
y_s = f(\vect{x}_s) + \varepsilon_s, \qquad \varepsilon_s \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-sensors-eq-noise)

All sensors have the same noise, and they don't move.
:::

:::{prf:assumption} The settings are known
:label: gp-sensors-a3
:enumerator: A3

$\sigma_f$, $\ell$ and $\sigma_\varepsilon$ are fixed before we choose. Here $\sigma_f = 0.58$ °C and $\ell = 2{,}463$ km from the older months, and $\sigma_\varepsilon = 0.2$ °C.
:::

:::{aside}
**A length of 2,463 km?** With this rough kernel, two places at 100 km still differ by typically 0.16 °C. The long length says that most of the warmth is shared by the whole sea.
:::

(gp-sensors-step-1)=
### Step 1: The error bars don't wait for the readings

Uses [A1](#gp-sensors-a1) to [A3](#gp-sensors-a3).

Look again at what a GP says at a place $\vect{x}_*$, after readings $\vect{y}$ at a set of places $S$:

$$
m_* = \vect{k}_*^\top \left( \mat{K}_{SS} + \sigma_\varepsilon^2 \mat{I} \right)^{-1} \vect{y}, \qquad
v_*(S) = k_{**} - \vect{k}_*^\top \left( \mat{K}_{SS} + \sigma_\varepsilon^2 \mat{I} \right)^{-1} \vect{k}_*
$$ (gp-sensors-eq-gp)

**There is no $\vect{y}$ in the variance.** It only knows where the sensors are. So you can compute how good a network will be before you buy it, and compare a thousand networks at your desk.

This is a special gift of a Gaussian with fixed settings. If the settings are learned from the same readings, or if the readings aren't Gaussian (as in [chapter 11](#gp-ch11)), then $\vect{y}$ comes back in.

::::{figure}
:label: fig-gp-sensors-spots

:::{anywidget} figures/sensors.mjs
:css: figures/start.css

{
  "figure": "spots",
  "alt": "The same map, coloured by how unsure the GP is. Without a thermometer everything is dark. Each thermometer makes a light spot around itself. The rule for the reef puts them along the band of reefs, and the rule of the largest doubt puts the first three into corners of the map"
}
:::

Try it: tap the sea, or let a rule choose. Eight with "Largest doubt", then start again and take eight with "The reef". It all runs in your browser, and no temperature is used.
::::

(gp-sensors-step-2)=
### Step 2: How much does a set of sensors tell us?

Uses [Step 1](#gp-sensors-step-1).

One number for a whole network is its **mutual information** with the field: how many nats of doubt about $f$ go away.

$$
I(f; \vect{y}_S) = \frac{1}{2} \log \left| \mat{I} + \sigma_\varepsilon^{-2} \mat{K}_{SS} \right|
$$ (gp-sensors-eq-info)

Now add the sensors one by one. The chain rule turns the determinant into a sum:

$$
I(f; \vect{y}_S) = \sum_{j=1}^{J} \frac{1}{2} \log\left( 1 + \frac{v(s_j \mid S_{j-1})}{\sigma_\varepsilon^2} \right)
$$ (gp-sensors-eq-chain)

Here $v(s_j \mid S_{j-1})$ is the variance at the place of the new sensor, given the ones before it. The logarithm only goes up. So with equal noise, **the next sensor that tells you the most is the one where the variance is largest**:

:::{important} The greedy rule
$$
s_{j+1} = \arg\max_{s} \; v(s \mid S_j)
$$ (gp-sensors-eq-greedy)
:::

After each choice, the covariance that is left gets one rank smaller, and we only need its diagonal and one new column. If you know the pivoted Cholesky factorisation from the low-rank methods in [9.1](#gp-lowrank), this is exactly the same algorithm. There it chooses columns of a matrix. Here a column is a place in the sea.

(gp-sensors-step-3)=
### Step 3: One after the other, how bad can it be?

Uses [Step 2](#gp-sensors-step-2).

Greedy is short-sighted. The best four places together don't have to contain the best single place. But trying every set isn't possible: for 8 out of 2,061 cells there are $8 \times 10^{21}$.

What helps is that sensors get in each other's way. A new one is worth less if there are already others:

::::{figure}
:label: fig-gp-sensors-gains

:::{anywidget} figures/sensors.mjs
:css: figures/start.css

{
  "figure": "gains",
  "alt": "Bars that get lower and lower: the first thermometer adds 1.1 nats, the fifth 0.7, the tenth 0.5 and the thirtieth 0.3"
}
:::

What each thermometer adds, in the greedy order.
::::

A function of sets with such **diminishing returns** is called submodular. (It follows from [Step 1](#gp-sensors-step-1): a reading can only lower a variance, never raise it. So the logarithm in {eq}`gp-sensors-eq-chain` for a given place only gets smaller.) And for these functions there's a famous result [@nemhauser1978]:

:::{important} The guarantee
$$
I(f; \vect{y}_{S_J}) \ge \left( 1 - \frac{1}{e} \right) \max_{|S| = J} I(f; \vect{y}_S) \approx 0.63 \, \max_{|S| = J} I(f; \vect{y}_S)
$$ (gp-sensors-eq-guarantee)
:::

Greedy is never worse than 63 % of the best. For any field and any number of sensors!

:::{dropdown} Why 1 − 1/e? The proof in four lines

Let $I^\star$ be the information of the best set with $J$ sensors, $I_j$ the one of the greedy set after $j$ steps, and $\Delta_{j+1} = I_{j+1} - I_j$ the gain of the next step.

Take the greedy set and add all $J$ sensors of the best set to it. The result knows at least as much as the best set. And because of the diminishing returns, each of the added ones brings at most $\Delta_{j+1}$, since greedy took the largest gain:

$$
I^\star \le I_j + J \, \Delta_{j+1}
$$ (gp-sensors-eq-proof-1)

So each step closes at least a part $1/J$ of the gap:

$$
I^\star - I_{j+1} \le \left( 1 - \frac{1}{J} \right) \left( I^\star - I_j \right)
$$ (gp-sensors-eq-proof-2)

After $J$ steps, starting from $I_0 = 0$, the gap is at most $(1 - 1/J)^J I^\star$, and this is always smaller than $I^\star / e$ ✓
:::

The guarantee is for the worst case. What is it in a normal one? Let's take 40 random cells and four thermometers. That's 91,390 sets, and we can try them all:

::::{figure}
:label: fig-gp-sensors-every

:::{anywidget} figures/sensors.mjs
:css: figures/start.css

{
  "figure": "every",
  "alt": "A histogram of the information of all 91,390 sets, like a bell around 3.2 nats. The greedy set is at the right end with 3.58, and the best one is a little further with 3.65"
}
:::

Each set of four, and where the greedy one is.
::::

Greedy has 98 % of the best. 164 sets are better, and 91,225 are not.

(gp-sensors-step-4)=
### Step 4: Which doubt do you want to lose?

Uses [Step 1](#gp-sensors-step-1).

So we have a good algorithm with a proof. Look at where it goes: the first three thermometers are in the corners of the map. One is at the tip of Cape York, one is far out in the southeast, and one is close to New Guinea.

This isn't a mistake. At the edge the GP has neighbours on one side only, so the doubt is largest there. But a sensor in a corner spends most of its knowledge on places outside of the map, where nobody asked.

There are two ways out. The first one is due to @krause2008. Don't ask how much a sensor tells you about its own place. Ask how much the sensors tell you about **all places without a sensor**:

$$
s_{j+1} = \arg\max_{s} \; \frac{v(s \mid S_j) + \sigma_\varepsilon^2}{v(s \mid \text{all the other free places}) + \sigma_\varepsilon^2}
$$ (gp-sensors-eq-krause)

The denominator is small for places with many neighbours. This moves the sensors away from the edges.

The second way is more direct, and we like it more. Write down what you want to know. We want the reef, so let $T$ be the 119 cells with reefs, and take the sensor that lowers their variance the most:

:::{important} Design for what you care about
$$
s_{j+1} = \arg\max_{s} \; \sum_{t \in T} \frac{\mathrm{Cov}\left[ f(\vect{x}_t), f(\vect{x}_s) \mid S_j \right]^2}{v(s \mid S_j) + \sigma_\varepsilon^2}
$$ (gp-sensors-eq-target)
:::

The sum is exactly by how much the summed variance goes down (it's the update of [6.1](#gp-stream), for one reading). A sensor can stand anywhere, but it only gets points for what it says about $T$. If $T$ is one number, such as the mean of the whole reef, the same formula works, since a mean is linear.

There's no guarantee of 63 % for this one in general. In our small test it's even better than before: only 12 of the 91,390 sets beat it.

:::{dropdown} Code: three rules in one loop

```python
def greedy(worth, count=8, among=None):
    """One thermometer after the other. P is the covariance that is left. No temperature goes in."""
    chosen, P = [], C.copy()
    for _ in range(count):
        w = worth(P, chosen)
        w[chosen] = -np.inf
        i = int(np.argmax(w if among is None else np.where(among, w, -np.inf)))
        chosen.append(i)
        P = P - np.outer(P[:, i], P[i]) / (P[i, i] + NOISE**2)
    return chosen


def doubt(P, chosen):
    return np.diag(P).copy()


def rest(P, chosen):
    """Mutual information with all cells that have no thermometer."""
    free = np.setdiff1d(np.arange(len(P)), chosen)
    given = np.ones(len(P))
    given[free] = 1 / np.diag(np.linalg.inv(C[np.ix_(free, free)] + NOISE**2 * np.eye(len(free))))
    return (np.diag(P) + NOISE**2) / given


def for_cells(wanted):
    return lambda P, chosen: (P[wanted] ** 2).sum(0) / (np.diag(P) + NOISE**2)


everything = np.ones(len(x), bool)
rules = {"largest doubt": doubt, "mutual information": rest, "whole sea": for_cells(everything), "reef": for_cells(reef)}
places = {name: greedy(rule) for name, rule in rules.items()}
for name, chosen in places.items():
    print(f"{name}: the first three at", *(f"{11 + i / 2:.1f}°S {143 + j / 2:.1f}°E" for i, j in np.array(cells)[chosen[:3]]), sep="  ")
```
:::

:::{dropdown} Code: greedy against every set

```python
def information(chosen):
    K = C[np.ix_(chosen, chosen)]
    return 0.5 * np.linalg.slogdet(np.eye(len(chosen)) + K / NOISE**2)[1]


few = np.random.default_rng(0).choice(len(x), 25, replace=False)
every = [information(list(s)) for s in itertools.combinations(few, 4)]
ours = information(greedy(doubt, 4, among=np.isin(np.arange(len(x)), few)))
print(f"one by one: {ours:.2f} nats. The best of {len(every)} sets: {max(every):.2f}")
```

With these 25 places, the greedy set is as good as the best one to two digits.
:::

(gp-sensors-test)=
## Does it hold?

So far everything was a promise of the GP to itself. Now we take the 48 months from 2011 to 2026, read the thermometers, make a map of each month, and compare it with the satellite.

::::{figure}
:label: fig-gp-sensors-errors

:::{anywidget} figures/sensors.mjs
:css: figures/start.css

{
  "figure": "errors",
  "alt": "The error on the reef against the number of thermometers from 1 to 30. The rule for the reef is lowest everywhere. Any places on the reef come next, then the rule for the whole sea, the even spread, and the largest doubt on top"
}
:::

The typical error on the reef, and in the whole sea. The dashed line is the median of 100 random sets on the reef, and the band has 80 of them.
::::

With eight thermometers:

| Rule | Error on the reef | Promised | Error in the whole sea |
|---|--:|--:|--:|
| Largest doubt | 0.26 °C | 0.22 °C | 0.25 °C |
| Evenly spread | 0.23 °C | 0.23 °C | 0.23 °C |
| Mutual information with the rest | 0.23 °C | 0.23 °C | 0.23 °C |
| For the whole sea | 0.20 °C | 0.22 °C | 0.23 °C |
| Any eight cells with reefs (median) | 0.17 °C | — | 0.28 °C |
| **For the reef** | **0.16 °C** | 0.18 °C | 0.27 °C |

- **The question counts more than the rule.** Eight thermometers for the reef are as good there as *thirty* for the whole sea.
- **A clever answer to the wrong question loses against no cleverness at all.** Eight random places on the reef beat every rule that asks about the whole sea.
- **On the reef, the design wins by little against chance.** 0.16 against 0.17 °C. What you buy is mostly that you can't have bad luck. That's worth something if you can go out only once.
- **You pay for it elsewhere.** The map of the open sea gets worse, from 0.23 to 0.27 °C. If somebody asks you later about the Coral Sea, you don't have it.
- **The mean of the reef** has an error of 0.07 °C with the thermometers for the reef, and 0.19 °C with the largest doubt.

::::{figure}
:label: fig-gp-sensors-maps

:::{anywidget} figures/sensors.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Two maps of March 2024: on the left the satellite's temperatures with many patches, on the right a smooth map made from eight thermometers along the reef. The reef has nearly the right warmth, and the patches of the open sea are missing"
}
:::

One month at a time, with readings that have noise. Eight thermometers don't give you the patches of the open sea. They give you how warm the reef is.
::::

### What if the settings are wrong?

This is a fair question. In real life there are no 74 older months. So we chose the places with a wrong length, and then looked at the error on the reef:

| Length, times the right one | Error, if only the choice was wrong | Error, if the map is wrong too | Promised |
|--:|--:|--:|--:|
| 1/4 | 0.17 °C | 0.18 °C | 0.26 °C |
| 1/2 | 0.17 °C | 0.17 °C | 0.21 °C |
| 1 | 0.16 °C | 0.16 °C | 0.18 °C |
| 2 | 0.16 °C | 0.16 °C | 0.15 °C |
| 4 | 0.16 °C | 0.16 °C | 0.12 °C |

**The places hardly care. The error bars do.** For the places, only the order of the variances counts, and this order is mostly geometry: not too close to each other, and close to the reef. So you can trust a design from a rough guess of the settings. Don't trust its promise. Once the first readings are in, learn the settings again.

:::{dropdown} Code: the promise, and one month

```python
# one month, one draw of the noise: too little to judge a rule, but enough to see how it's done
shaky = NOISE * np.random.default_rng(0).normal(size=8)
for name, chosen in places.items():
    gp = GPPrior(field, jnp.asarray(x[chosen])).condition(jnp.asarray(warmer[chosen] + shaky), jnp.asarray(NOISE**2))
    said = np.sqrt(np.asarray(gp.predict_var(jnp.asarray(x[reef]))).mean())
    off = np.asarray(gp.predict_mean(jnp.asarray(x[reef]))) - warmer[reef]
    print(f"{name}: promised {said:.2f} °C on the reef, and in March 2024 it was {np.sqrt((off**2).mean()):.2f} °C")
```

In this month all four networks are about equally good, and the one for the reef isn't even the best. A single month is one draw. This is why the table above has 48.
:::

(gp-sensors-cost)=
## What it costs

For $N$ possible places, $J$ sensors and $T$ places that you care about:

| Rule | Work | Here |
|---|---|--:|
| every set | $\binom{N}{J}$ determinants | $8 \times 10^{21}$ sets |
| largest doubt | $\mathcal{O}(N J^2)$ | 130 thousand |
| for the places $T$ | $\mathcal{O}(N T J^2)$ | 16 million, in your browser |
| mutual information with the rest | $\mathcal{O}(N^3 J)$ | 70 billion |

There's one more trick for large problems. A gain can only get smaller, so an old gain is an upper bound for the new one. Sort the places by their old gains and compute new ones from the top, until the best new one is above all the old ones that are left. Most places are never looked at again. This is called lazy greedy. It's exact for the information, where the gains can't grow.

(gp-sensors-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-sensors-a1), the same everywhere | a coast, a front, a current | sensors in quiet places, too few in lively ones | the covariance of old maps, if you have them (here it chooses nearly the same places, with the same 0.16 °C) |
| [A2](#gp-sensors-a2), equal noise and equal price | some places are hard to reach, some sensors are bad | — | divide the gain by the price, and use each sensor's own noise |
| [A2](#gp-sensors-a2), they work forever | sensors get lost | a hole where the most important one was | average the gain over which ones survive |
| [A3](#gp-sensors-a3), known settings | there are no old data | good places, wrong error bars | choose with a rough guess, learn the settings later |
| Gaussian readings | counts, or yes and no | the variance depends on the readings | choose one, read it, choose the next, as in [18.1](#gp-bayes-opt) |

(gp-sensors-which)=
## Which one to use

| You want | Take |
|---|---|
| a map of certain places | the variance of those places, [Step 4](#gp-sensors-step-4) |
| one number, such as a mean | the same, with the variance of this number |
| a map of everything | the variance of everything, or mutual information with the rest |
| the most information about the field, and you don't mind the edges | the largest doubt |
| a set of columns for a low-rank method | the largest doubt: it's the pivoted Cholesky |

If you remember one thing: **write down what you want to know before you ask where to measure.** The rest is a loop of ten lines.

(gp-sensors-chapter)=
## Chapter 18 on one page

| | You decide | The GP's part | What comes back | In our example |
|---|---|---|---|---|
| [18.1](#gp-bayes-opt) | the next run | says where it could be better | a reading that changes your mind | the source of a tsunami, in 24 runs and not in many hundreds |
| 18.2 | all sensors at once | says how sure it will be | nothing, it's all known before | eight thermometers for a reef |

Both have the same trap. In both, the rule "go where you know the least" sounds reasonable, and in both it sent us to the edge of the map and lost against chance.

This is also the end of [Part V](#gp-ch17). It asked two questions about a model that is finished: can you trust it, and what will you do with it? [Chapter 17](#gp-ch17) had the first one. It's not by accident that it comes before this one. All that we did here uses the error bars, and if they're wrong, so is the decision.

(gp-sensors-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$ | a place | $\mathbb{R}^{2}$ | km |
| $f(\vect{x})$ | how much warmer than normal it is there | $\mathbb{R}$ | °C |
| $y_s$, $\varepsilon_s$ | what a thermometer says, and its noise | $\mathbb{R}$ | °C |
| $S$, $S_j$ | a set of places with sensors, the greedy one after $j$ steps | — | — |
| $T$ | the places that we care about | 119 | — |
| $\mat{K}_{SS}$ | covariance of the field at the sensors | $\mathbb{R}^{J \times J}$ | (°C)² |
| $m_*$, $v_*(S)$ | mean and variance at a place, given the sensors in $S$ | $\mathbb{R}$ | °C, (°C)² |
| $v(s \mid S)$ | the same variance, at the place of a possible sensor | $\mathbb{R}$ | (°C)² |
| $I(f; \vect{y}_S)$ | mutual information of the field and the readings | $\mathbb{R}$ | nats |
| $I^\star$, $I_j$, $\Delta_j$ | the best information, the greedy one after $j$ steps, its last gain | $\mathbb{R}$ | nats |
| $\sigma_f$, $\ell$, $\sigma_\varepsilon$ | settings: size, length, noise of a sensor | $\mathbb{R}_{>0}$ | °C, km, °C |
| $N$, $J$ | possible places, sensors | 2,061, 8 | — |
:::

The data, the rules, the checks and the drawing code are in GeoBench, in [`reports/gp-reef-thermometers/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-reef-thermometers).
