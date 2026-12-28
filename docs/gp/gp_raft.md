---
title: "14.1 · Predicting at uncertain inputs"
subtitle: "Gaussian processes · the data"
short_title: "14.1 Uncertain inputs"
description: "A life raft lost its radio a few days ago. Where is it now, and how warm is the water there? We have good maps of the current and of the temperature, but we only know the place of the raft as a cloud that grows. Five ways to push such a cloud through a Gaussian process, once for the temperature and many times in a row for the way, judged by 444 losses of drifting buoys off Newfoundland."
label: "gp-raft"
date: "2026-12-28"
keywords: ["Gaussian processes", "uncertain inputs", "moment matching", "sigma points", "cubature", "Monte Carlo", "several steps ahead", "drifting buoys", "sea surface temperature", "Newfoundland", "pyrox"]
abbreviations:
  GP: Gaussian process
  RBF: radial basis function
---

+++ {"part": "abstract"}

So far we always knew *where* we wanted a prediction. Here we don't. A raft drifts off Newfoundland, next to one of the sharpest fronts in the ocean, and its last signal is some days old. If we take the best guess of its place and read the map there, then we get a sharp answer that is often wrong. The right answer is an average over all places where the raft may be. We compute it with a slope, with a few places, with a closed form and with a thousand rafts, and we do it again and again to follow the raft from day to day. Drifting buoys play the raft 444 times. After a week, the slope gives rings that should hold the buoy in 90 % of the cases and do so in 75 %. The closed form gets 89 %.

+++

(gp-raft-problem)=
## The problem

A GP gives a mean $m_*(\vect{x}_*)$ and a variance $v_*(\vect{x}_*)$ at any place $\vect{x}_*$. But what if the place itself has an error bar? This happens more often than it seems: a float under ice, an old ship report with a rounded position, a forecast that is used as the input of the next forecast. In [Part III's opening](#gp-unknowns-step-8) the *readings* had such places. Here the readings are fine, and it is the place of the **prediction** that we don't know.

### Running example: A lost raft

It is 11 June 2012. A raft south of Newfoundland sends its last signal at 42.8° N, 50.3° W, about 120 km north of where the Titanic sank. Every day since then satellites give us a map of the sea temperature and a map of the current. **Where is the raft after a few days, and how warm is the water around it?** The second question decides how long people survive in it.

There was no raft, of course. A drifting buoy plays the part, and it did go on sending. So we can look up the answer.

::::{figure}
:label: fig-gp-raft-data

:::{anywidget} figures/raft.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the sea between Newfoundland and 32 degrees west in June 2012. Cold blue water comes from the north along the coast and ends at about 43 degrees north, where the warm orange water of the Gulf Stream begins. Thin black lines are the ways of the drifting buoys. A circle marks the raft, right between the two"
}
:::

The real data. White is water of 10 °C. The cold Labrador Current and the warm Gulf Stream meet right where the raft was lost.
::::

The temperature is from satellites alone [@embury2024], so the buoys can judge it. The current comes from the slope of the sea level, measured by altimeters.

:::{dropdown} Code: a map of the water and a map of the current

No login is needed. These are three pieces of about one megabyte each.

```python
import json
import urllib.request

import numcodecs
import numpy as np

STORE = "https://s3.waw3-1.cloudferro.com/mdl-arco-time-0{}/arco/"
CURRENT = STORE.format(45) + "SEALEVEL_GLO_PHY_L4_MY_008_047/cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/timeChunked.zarr/"
WATER = STORE.format(46) + "SST_GLO_SST_L4_REP_OBSERVATIONS_010_024/ESACCI-GLO-SST-L4-REP-OBS-SST_202603/timeChunked.zarr/"
HOME = 42.785, -50.309  # the last signal, 11 June 2012
NARROW = np.cos(np.radians(HOME[0]))
fetch = lambda url: urllib.request.urlopen(url).read()


# one day of a map around the raft: places in km (N, 2), and values (N,)
def around(name, day, since, cells, every, reach=300.0):
    about, more = json.loads(fetch(name + "/.zarray")), json.loads(fetch(name + "/.zattrs"))
    _, rows, columns = about["chunks"]
    number = (np.datetime64(day) - np.datetime64(since)).astype(int)
    j, i = int((HOME[0] + 90) * cells) // rows, int((HOME[1] + 180) * cells) // columns
    raw = numcodecs.get_codec(about["compressor"]).decode(fetch(f"{name}/{number}.{j}.{i}"))
    z = np.frombuffer(raw, about["dtype"]).reshape(rows, columns)
    north = 111.2 * ((np.arange(rows) + j * rows + 0.5) / cells - 90 - HOME[0])
    east = 111.2 * NARROW * ((np.arange(columns) + i * columns + 0.5) / cells - 180 - HOME[1])
    r, c = (np.flatnonzero(abs(a) < reach)[::every] for a in (north, east))
    x = np.stack(np.meshgrid(east[c], north[r]), -1).reshape(-1, 2)
    return x, z[np.ix_(r, c)].ravel() * more["scale_factor"]


# °C on 16 June, and the current on 11 June in km per day
places, celsius = around(WATER + "analysed_sst", "2012-06-16", "1980-01-01", 20, 5)
cells, u = around(CURRENT + "ugos", "2012-06-11", "1993-01-01", 8, 2)
_, v = around(CURRENT + "vgos", "2012-06-11", "1993-01-01", 8, 2)
current = 86.4 * np.column_stack([u, v])
print(len(places), "cells of temperature,", celsius.min().round(1), "to", celsius.max().round(1), "°C;", len(cells), "of current, up to", np.hypot(*current.T).max().round(), "km a day")
```
:::

(gp-raft-idea)=
## The idea

**ELI5: lost keys.** You lost your keys on the way home, and somebody asks: "Is it wet where they are?" If you say "they are probably at the bus stop, and it's dry there", you only thought of one place. A better way is to think of all places where they may be, the bus stop, the park, the bridge, and to ask how wet each one is. If half of them are in the rain, then the answer is "maybe", even though you know exactly where it rains.

So there are two different reasons to be unsure: you may not know the map, and you may not know where on the map you are.

:::{prf:algorithm} Predict at a place with an error bar
:label: gp-raft-alg

**Input:** a fitted GP, and a place $\vect{x}_* \sim \mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$.

1. Take the average of the GP's mean over all places. This is the prediction ([Step 1](#gp-raft-step-1)).
2. Add the average of the GP's variance and the spread of its mean. This is the variance ([Step 1](#gp-raft-step-1)).
3. Compute the averages with a closed form, a few places, or many ([Step 2](#gp-raft-step-2) and [Step 3](#gp-raft-step-3)).
4. If the output is the next place, make it a Gaussian and go back to 1 ([Step 4](#gp-raft-step-4)).

**Output:** a mean and a variance, that know about both reasons.
:::

(gp-raft-model)=
## The model

:::{prf:assumption} The map
:label: gp-raft-a1
:enumerator: A1

The temperature $f$ of one day is a GP over east and north, with an RBF kernel of size 2.5 °C and length 37 km around the mean of the cells near the raft. A buoy measures $y = f(\vect{x}) + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 0.65^2)$ in °C.
:::

:::{aside}
**A1 breaks** at the front itself: the water changes by many degrees within a few kilometres, and a satellite map is smoother than this.
:::

:::{prf:assumption} The place
:label: gp-raft-a2
:enumerator: A2

$$
\vect{x}_* \sim \mathcal{N}(\gvect{\mu}, \gmat{\Sigma}), \qquad \gvect{\mu} \in \mathbb{R}^2, \quad \gmat{\Sigma} \in \mathbb{R}^{2 \times 2}
$$ (gp-raft-eq-place)

and the place doesn't depend on what we don't know about the map.
:::

:::{aside}
**A2 breaks** if the raft is caught by an eddy. Then the possible places form a ring, and the middle of a ring is the one place where it is not.
:::

The 0.65 °C and the settings of the kernel are from the maps and the buoys of April. All tests are in May and June.

(gp-raft-step-1)=
### Step 1: Two reasons to be unsure

Uses [A1](#gp-raft-a1) and [A2](#gp-raft-a2).

For each place we know what the GP says. We don't know the place, so we average over it. For the variance there is a rule from basic statistics, the law of total variance:

$$
\mathbb{E}[f_*] = \mathbb{E}_{\vect{x}_*}[m_*(\vect{x}_*)]
$$ (gp-raft-eq-mean)

$$
\mathrm{Var}[f_*] = \underbrace{\mathbb{E}_{\vect{x}_*}[v_*(\vect{x}_*)]}_{\text{the map}} + \underbrace{\mathrm{Var}_{\vect{x}_*}[m_*(\vect{x}_*)]}_{\text{the place}}
$$ (gp-raft-eq-total)

The first part is small if we have many readings. The second part doesn't care about our readings. It is zero where the map is flat, however lost we are, and large next to a front. Try it:

::::{figure}
:label: fig-gp-raft-front

:::{anywidget} figures/raft.mjs
:css: figures/start.css

{
  "figure": "front",
  "alt": "On the left a curve of temperature that rises from 4 to 14 degrees within 60 kilometres, and a grey bell below it for the place. On the right the temperatures that follow from this: a green shape with a high peak at 14 degrees and a long tail to 5, a wide blue bell for moment matching, and an orange bell for the slope"
}
:::

A made-up front, computed live. Put the best guess on the warm side, at 60 km, and make the error bar large. The slope sees nothing at all, but the cold water is only two error bars away.
::::

The green shape is what we really believe. It isn't a Gaussian, although the place is one. The blue curve is the Gaussian with the same mean and variance. This is called {term}`moment matching <Moment matching>`.

(gp-raft-step-2)=
### Step 2: The closed form

Uses [Eq. %s](#gp-raft-eq-mean) and [Eq. %s](#gp-raft-eq-total).

The mean of the GP is a sum of kernels, $m_*(\vect{x}) = \sum_n \alpha_n k(\vect{x}, \vect{x}_n)$. So to average the mean, we only have to average the kernel. Three averages are enough for everything:

$$
\begin{aligned}
\Psi_0 &= \mathbb{E}[k(\vect{x}_*, \vect{x}_*)], \qquad \Psi_{1,n} = \mathbb{E}[k(\vect{x}_*, \vect{x}_n)] \\
\Psi_{2,nm} &= \mathbb{E}[k(\vect{x}_*, \vect{x}_n) \, k(\vect{x}_*, \vect{x}_m)]
\end{aligned}
$$ (gp-raft-eq-psi)

with $\gvect{\Psi}_1 \in \mathbb{R}^N$ and $\gmat{\Psi}_2 \in \mathbb{R}^{N \times N}$. With $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$ and $\gvect{\alpha} = \mat{A}^{-1} \vect{y}$ we get [@girard2003]

$$
\mathbb{E}[f_*] = \gvect{\Psi}_1^\top \gvect{\alpha}, \qquad \mathrm{Var}[f_*] = \Psi_0 - \mathrm{tr}(\mat{A}^{-1} \gmat{\Psi}_2) + \gvect{\alpha}^\top \gmat{\Psi}_2 \gvect{\alpha} - \mathbb{E}[f_*]^2
$$ (gp-raft-eq-moments)

The first two terms of the variance are the map, and the last two are the place. For the RBF kernel and a Gaussian place, all three are again Gaussian integrals. For example,

$$
\Psi_{1,n} = \sigma_f^2 \, \vert \mat{I} + \gmat{\Sigma} / \ell^2 \vert^{-1/2} \exp\left( -\tfrac{1}{2} (\vect{x}_n - \gvect{\mu})^\top (\gmat{\Sigma} + \ell^2 \mat{I})^{-1} (\vect{x}_n - \gvect{\mu}) \right)
$$ (gp-raft-eq-rbf)

Read it like this: **a place with an error bar sees the map through a wider kernel.** The squared length grows from $\ell^2$ to $\ell^2 + \Sigma$, and the kernel gets lower. The map is blurred by exactly as much as we are lost.

(gp-raft-step-3)=
### Step 3: Without a closed form

Uses [Eq. %s](#gp-raft-eq-psi).

Most kernels have no closed form. But an average can always be computed from places:

- **The slope.** Replace the map by a straight line at the best guess. The mean doesn't change, and the variance gets $\vect{g}^\top \gmat{\Sigma} \, \vect{g}$ with the slope $\vect{g} = \nabla m_*(\gvect{\mu})$. This is what an extended Kalman filter does.
- **A few places.** Take $2D$ places that have the right mean and covariance, the {term}`sigma points <Sigma points>`, and average over them. In two dimensions these are 4 places.
- **A grid of places** with Gauss-Hermite weights ([11.2](#gp-sites-step-3)), here $20 \times 20$.
- **Many random places.** This is the only one that also gives you the *shape* of the green curve.

:::{dropdown} Code: one place, four, 400 or 4,000

`uncertain_gp_predict` takes any of the rules for the averages. Only the slope is written by hand, because the general rule would need the slope of all $N^2$ entries of $\gmat{\Psi}_2$, which is 1.5 TB here.

```python
import gaussx_infer as gi
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import pyrox_gp as px
from kernellib import RBF

jax.config.update("jax_enable_x64", True)
X, y = jnp.asarray(places), jnp.asarray(celsius - celsius.mean())
rbf = RBF(variance=2.48**2, lengthscale=37.1)  # fitted on the maps of April
k = lambda a, b: rbf(a[None], b[None])[0, 0]

# (N, N), (N,): what the readings leave behind
K_inv = jnp.linalg.inv(rbf(X, X) + 0.33**2 * jnp.eye(len(X)))
alpha = K_inv @ y
# where the raft may be after five days, from step 4, in km and km²
S = jnp.array([[2105.0, 506.0], [506.0, 2377.0]])
raft = gi.GaussianState(jnp.array([14.9, 6.0]), lx.MatrixLinearOperator(S, lx.positive_semidefinite_tag))


def at(x):
    row = rbf(x[None], X)[0]
    return row @ alpha, rbf.variance - row @ K_inv @ row


say = lambda name, m, v: print(f"{name:22} {m + celsius.mean():5.2f} ± {jnp.sqrt(v):.2f} °C")
m, v = at(raft.mean)
slope = jax.grad(lambda x: at(x)[0])(raft.mean)
say("one place", m, v)
say("the slope", m, v + slope @ S @ slope)
# today (pyrox-gp)
for name, rule in {"four places": gi.CubatureIntegrator(), "20 × 20 places": gi.GaussHermiteIntegrator(order=20)}.items():
    say(name, *px.uncertain_gp_predict(k, X, alpha, lx.MatrixLinearOperator(K_inv), raft, rule))
say("4,000 random places", *px.uncertain_gp_predict_mc(at, raft, 4000, jr.key(0)))
```
:::

| Five days after the last signal | Water |
|:--|--:|
| One place, the best guess | 9.8 ± 0.2 °C |
| The slope | 9.8 ± 3.8 °C |
| Four places | 10.7 ± 2.4 °C |
| $20 \times 20$ places | 10.8 ± 2.3 °C |
| 4,000 random places | 10.9 ± 2.3 °C |

The first line is the dangerous one. The map is good to 0.2 °C, so the answer looks great. But it is an answer to a question that nobody asked. The slope repairs the error bar, and goes too far: on a front, the slope at one point is much steeper than the whole step.

(gp-raft-step-4)=
### Step 4: Many steps in a row

Uses [A2](#gp-raft-a2) and [Eq. %s](#gp-raft-eq-moments).

Where does the $\gmat{\Sigma}$ come from? From the same idea. The map of the current is a GP too, with two outputs $\vect{u}$ (east and north). The raft goes where the water goes:

:::{prf:assumption} The way of a raft
:label: gp-raft-a3
:enumerator: A3

For a step of $h$ = half a day,

$$
\vect{x}_{t+h} = \vect{x}_t + h \, (\vect{u}(\vect{x}_t) + \vect{w}_t), \qquad \vect{w}_{t+h} = a \, \vect{w}_t + \vect{q}_t
$$ (gp-raft-eq-way)

where $\vect{w}$ is what the map of the current misses: wind, tides, small eddies. It has a size of 14.7 km per day, and half of it (0.49) is left after one day, so $a = \sqrt{0.49}$ and $\vect{q}_t \sim \mathcal{N}(\vect{0}, 14.7^2 (1 - a^2) \, \mat{I})$.
:::

:::{aside}
**A3 breaks** in a storm. Then the wind pushes the raft for days in one direction. The buoys have most of their body under water, and a real raft would feel the wind more.
:::

The place after one step is an output, and it is the input of the next step. So we predict at an uncertain input 14 times in a week. After each step we keep only the mean and the covariance of the state $(\vect{x}, \vect{w}) \in \mathbb{R}^4$. We need one thing more than before, the covariance between the place and the current there, because a raft further to the north also gets the current of further north:

$$
\mathrm{Cov}(\vect{x}_*, f_*) = \gmat{\Sigma} \, (\gmat{\Sigma} + \ell^2 \mat{I})^{-1} \sum_n \alpha_n \Psi_{1,n} \, (\vect{x}_n - \gvect{\mu})
$$ (gp-raft-eq-cross)

for the RBF kernel. If you forget it, the cloud can't be stretched by the current.

::::{figure}
:label: fig-gp-raft-way

:::{anywidget} figures/raft.mjs
:css: figures/start.css

{
  "figure": "way",
  "alt": "The temperature map around the raft, blue in the north and orange in the south. A white dot is the last signal, a black line goes to the north to the place after five days. Two blue rings around the best guess, the outer one about 200 kilometres wide, reach from the blue into the orange water"
}
:::

Computed, on the real map of each day. Move the days, and compare the ways. The dotted line is where the buoy really went. The thousand rafts (250 are shown) are not a nice ellipse: they follow the current in arms.
::::

:::{dropdown} Code: a week in fourteen steps

To keep it short, the current of the first day stays for the whole week, and we start without knowing $\vect{w}$. In the figure the maps change every day.

```python
Xc, drift = jnp.asarray(cells), jnp.asarray(current)
rbf_c = RBF(variance=20.5**2, lengthscale=41.7)
weights = jnp.linalg.solve(rbf_c(Xc, Xc) + jnp.eye(len(Xc)), drift - drift.mean(0))


# user
# half a day: (east, north, missed east, missed north) → the same, later
def step(s):
    flow = drift.mean(0) + rbf_c(s[None, :2], Xc)[0] @ weights
    return jnp.concatenate([s[:2] + 0.5 * (flow + s[2:]), jnp.sqrt(0.487) * s[2:]])


rest = 14.7**2 * (1 - 0.487)  # what the current misses is renewed all the time
for name, rule in {"the slope": gi.TaylorIntegrator(), "eight places": gi.CubatureIntegrator()}.items():
    S = jnp.diag(jnp.array([1.0, 1.0, 14.7**2, 14.7**2]))
    s = gi.GaussianState(jnp.zeros(4), lx.MatrixLinearOperator(S, lx.positive_semidefinite_tag))
    for half_day in range(14):
        s = rule.integrate(step, s).state
        S = s.cov.as_matrix() + jnp.diag(jnp.array([0.0, 0.0, rest, rest]))
        s = gi.GaussianState(s.mean, lx.MatrixLinearOperator(S, lx.positive_semidefinite_tag))
        if half_day in (1, 5, 13):
            print(f"{name:13} day {(half_day + 1) // 2}: {s.mean[:2].round(0)} km, error bar {jnp.sqrt(jnp.trace(S[:2, :2]) / 2):.0f} km")
```
:::

(gp-raft-solved)=
### Running example: How warm is the water?

::::{figure}
:label: fig-gp-raft-warm

:::{anywidget} figures/raft.mjs
:css: figures/start.css

{
  "figure": "warm",
  "alt": "Curves over the temperature from 0 to 20 degrees, five days after the last signal. The orange one, for one place, is narrow at 10 degrees. The green one, for a thousand rafts, has two humps at 9 and 12 degrees. The blue one is a wide bell around 11 degrees. A dashed line at 11.5 degrees is what the buoy measured"
}
:::

Computed. The buoy measured 11.5 °C, which is minus 0.2 °C for the offset between buoys and map.
::::

After five days the map at the best guess says 9.9 °C (0.1 °C more than in the short code above, which reads a smaller piece of the map), with an error of 0.7 °C against a buoy. The buoy measured 11.5 °C, more than two error bars away. With the average over the places it is 10.8 ± 2.4 °C, and the buoy is well inside. The green curve says it best: the raft is in cold water *or* in warm water, and less likely in between.

(gp-raft-test)=
## Does it hold?

One raft proves nothing. So we lose every buoy of May and June again every five days, 444 times in total, and compare with what it did afterwards.

::::{figure}
:label: fig-gp-raft-score

:::{anywidget} figures/raft.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "Four lines over the days since the last signal, for the score of the place. All start at minus 7.6 nats. After seven days the thousand rafts and moment matching are at minus 11.1 and minus 11.2, eight places at minus 11.9, and the slope far below at minus 13.6"
}
:::

Computed, the mean over all cases. There are four pictures behind the buttons.
::::

| After seven days | Error of the place | 90 % rings that hold | Place, nats | Time for a step |
|:--|--:|--:|--:|--:|
| The slope | 108 km | 75 % | −13.6 | 1.5 ms |
| Eight places | 100 km | 83 % | −11.9 | 1.4 ms |
| Moment matching, closed form | 99 km | 89 % | −11.2 | 25 ms |
| 1,000 rafts | **97 km** | 95 % | **−11.1** | 34 ms |

- **For three days it doesn't matter which one you take.** The cloud is smaller than the eddies, and the current looks like a straight line. After that the slope falls behind.
- **For the water, one place is the worst.** After seven days it has −1.41 nats, moment matching −1.21 and the rafts −1.14. The rafts are better here because they know that there are two humps.
- **A simple rival wins at first.** For three days, the last temperature that the buoy sent is a better guess of the water than all our maps (0.3 °C error after one day against 0.7 °C). This makes sense: the raft moves *with* the water, and takes its temperature along. From the fourth day on, the maps are better.

::::{figure}
:label: fig-gp-raft-parts

:::{anywidget} figures/raft.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "Seven stacked bars, one for each day. The grey part, the map against a buoy, is always 0.43. The blue part, the map, stays below 0.2. The orange part, the place, grows from 0.1 to 1.15 and is two thirds of the last bar"
}
:::

Computed, the mean over all cases. This is [Eq. %s](#gp-raft-eq-total), with the noise of a buoy below it.
::::

After the fourth day most of the variance is the place. A better satellite would not help this raft. A second radio would.

(gp-raft-cost)=
## What it costs

| Way | One prediction, with $N$ readings in $D$ dimensions |
|:--|:--|
| One place, or the slope | $\mathcal{O}(N^2)$ |
| $2D$ places | $\mathcal{O}(2D \, N^2)$ |
| Closed form | $\mathcal{O}(N^2 D)$, but with a new $N \times N$ table $\gmat{\Psi}_2$ for each place |
| $S$ random places | $\mathcal{O}(S N^2)$, or $\mathcal{O}(S N)$ without the variance of the map |

The $N^2$ disappears if the GP is summarised by $M$ inducing places ([10.4](#gp-whitened)). All formulas stay, with $M$ in the place of $N$, and $\mat{A}^{-1}$ becomes $\mat{K}_{ZZ}^{-1} - \mat{K}_{ZZ}^{-1} \mat{S} \, \mat{K}_{ZZ}^{-1}$.

:::{dropdown} Code: 120 places instead of 660 cells

```python
# M = 120 places instead of 660
keep = jr.choice(jr.key(1), len(X), (120,), replace=False)
Z = X[keep]
Kzz, Kzx = rbf(Z, Z) + 1e-4 * jnp.eye(120), rbf(Z, X)
# the best Gaussian summary of the readings at Z (tutorial 10.4)
middle = jnp.linalg.inv(Kzz + Kzx @ Kzx.T / 0.33**2)
few = middle @ Kzx @ y / 0.33**2
Q = middle - jnp.linalg.inv(Kzz)  # = Kzz⁻¹ S Kzz⁻¹ − Kzz⁻¹
say("660 places", *px.uncertain_gp_predict(k, X, alpha, lx.MatrixLinearOperator(K_inv), raft, gi.GaussHermiteIntegrator(order=20)))
say("120 places", *px.uncertain_svgp_predict(k, Z, few, lx.MatrixLinearOperator(Q), raft, gi.GaussHermiteIntegrator(order=20)))
```

With 120 places the answer is 10.8 ± 2.5 °C, and with all 660 cells it was 10.8 ± 2.3 °C. The table $\gmat{\Psi}_2$ is 30 times smaller.
:::

The whole test, 444 losses with four ways for seven days, took less than four minutes on four cores.

(gp-raft-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-raft-a1), a smooth map | fronts sharper than the cells | errors much larger than 0.65 °C near fronts | a kernel with a shorter length there, or a heavier tail |
| [A2](#gp-raft-a2), a Gaussian place | eddies, coasts, several days | arms and rings of rafts, moment matching gives a round cloud over land | keep the rafts |
| [A2](#gp-raft-a2), the place says nothing about the map | the raft itself measures the temperature | you throw away a hint about the place | update the rafts with each reading, a particle filter |
| [A3](#gp-raft-a3), forgetful errors | storms, a wrong current for a week | the rings are too small | a longer memory, or the wind as an input |

(gp-raft-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| the error of the place is much smaller than the length $\ell$ | the slope, or nothing at all |
| an RBF kernel, and you want a mean and a variance | the closed form |
| another kernel, or many steps in a hurry | $2D$ places |
| you need a chance ("below 5 °C?"), or there is a front | random places, and keep them |
| the *readings* have uncertain places | another problem: [Part III, step 8](#gp-unknowns-step-8) |
| *no* place is known at all | the [next page](#gp-ch14) |

If you remember one thing: **don't put a best guess into a GP as if it were a measurement.** The error bar that comes out only knows about the map.

(gp-raft-words)=
## Words and symbols

{term}`Uncertain input <Uncertain input>` and {term}`sigma points <Sigma points>` have their entries on other pages. New here is:

:::{glossary}
Moment matching
: To replace a distribution by the Gaussian with the same mean and the same covariance.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}_*$, $\gvect{\mu}$, $\gmat{\Sigma}$ | the place, its best guess and its covariance | $\mathbb{R}^2$, $\mathbb{R}^2$, $\mathbb{R}^{2 \times 2}$ | km, km, km² |
| $m_*(\vect{x})$, $v_*(\vect{x})$ | mean and variance of the map at a known place | $\mathbb{R}$ | °C, °C² |
| $\vect{x}_n$, $N$ | cells of the map, and their number | $\mathbb{R}^2$, up to 800 | km, — |
| $\mat{A}$, $\gvect{\alpha}$ | covariance of the readings, and the weights $\mat{A}^{-1} \vect{y}$ | $\mathbb{R}^{N \times N}$, $\mathbb{R}^N$ | °C², 1/°C |
| $\Psi_0$, $\gvect{\Psi}_1$, $\gmat{\Psi}_2$ | averages of the kernel over the place | $\mathbb{R}$, $\mathbb{R}^N$, $\mathbb{R}^{N \times N}$ | °C², °C², °C⁴ |
| $\sigma_f$, $\ell$, $\sigma_\varepsilon$ | size, length, noise | $\mathbb{R}_{>0}$ | °C, km, °C |
| $\vect{u}$, $\vect{w}$ | current of the map, and what it misses | $\mathbb{R}^2$ | km/day |
| $a$, $h$ | what is left of $\vect{w}$ after a step, length of a step | $\mathbb{R}$ | —, day |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-lost-raft/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-lost-raft).
