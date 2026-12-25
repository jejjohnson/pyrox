---
title: "6.3 · Space and time: a coast that steps through the days"
subtitle: "Gaussian processes · the state-space form, composed"
short_title: "6.3 Space and time"
description: "Twenty years of daily sea level at twelve tide gauges, from San Diego to Neah Bay: how one state per place turns a map into a Kalman filter, how one extra number lets the waves travel up the coast, and how a single sweep back finds the day on which a gauge jumped."
label: "gp-coast"
date: "2026-12-25"
keywords: ["Gaussian processes", "state-space form", "Kalman filter", "space-time", "non-separable kernel", "tide gauges", "coastal trapped waves", "changepoint", "pyrox-ssm"]
---

:::{warning} This is a draft, to judge the format
The equations, the counts, the costs and the two figures of Step 2 are real, and the code runs. Figures in a dashed frame marked **FILLER** show invented readings, and ▢▢ stands for a result that we don't have yet. Nothing has been fitted.
:::

+++ {"part": "abstract"}

A Kalman filter carries a short note from one day to the next. If we write one number per place on that note, it carries a whole map, and we get a Gaussian process in space and time that reads its data in order. We use it on twelve tide gauges along the west coast of the United States. The reason to step through time here is not only the cost. Waves travel up this coast, so what San Diego sees today says something about Oregon next week, and in this form a sea that moves is as easy as a sea that stands still. At the end we use the same filter backwards to ask when a gauge was knocked out of place.

+++

(gp-coast-problem)=
## The problem

This series has put space and time together twice already. [3.3](#gp-grid) multiplied two covariances and needed a complete table. [4.3](#gp-spacetime) multiplied two precisions and could take readings from anywhere. Both of them see the whole record at once, and in both of them the field stands still: a high sea slowly forgets that it was high, but it does not **go** anywhere.

The question of this page is: what do we gain if we walk through the days in order, with a map in our hands? The filter itself is not new. [6.1](#gp-stream) follows one place with it, and [6.2](../notebooks/ssm/markov_gp_training.ipynb) fits its settings. Here we only change what is written on the note.

### Running example: The waves that walk up the coast

If you stand on the beach in Oregon and the sea is 10 cm higher than usual for a few days, the reason may be a wind that blew in California last week. A coast on the right-hand side holds on to long waves in the northern hemisphere (this is the rotation of the Earth again), so on the west coast of America they can only go north. They are a few centimetres high and hundreds of kilometres long, and nobody on the beach would notice. A tide gauge does. Along this coast the monthly sea level moves together over thousands of kilometres, and part of it travels to the north [@enfield1980]. Later work used the wind further south to explain the sea level off Oregon and Washington [@battisti1984].

So we take the twelve gauges of NOAA on the open coast between San Diego and Neah Bay, and we ask three things. How high is the sea at the places between the gauges? How high will it be in the north a few days from now? And can we trust the gauges themselves, or did one of them move?

::::{figure}
:label: fig-gp-coast-start

:::{anywidget} figures/coast.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "Filler: sea level at twelve gauges over 90 days, one curve above the other, San Diego at the bottom and Neah Bay at the top. An orange line crosses them from the lower left to the upper right"
}
:::

FILLER. Twelve gauges, with the distance up the coast as the distance between the curves. Tap a day and change the speed of the orange line. If a wave travels, its bumps lie along such a line.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Gauges | $G$ | 12 | — |
| San Diego to Neah Bay, from gauge to gauge | | 1,993 | km |
| Shortest and longest gap between two gauges | | 49, 418 | km |
| Days, 1 January 2005 to 31 December 2024 | $T$ | 7,305 | — |
| Readings, if none is missing | $N = T G$ | 87,660 | — |
| Readings that are missing | | ▢▢ | — |
| Spread of the anomalies, San Diego and Neah Bay | | ▢▢, ▢▢ | cm |

The readings are hourly, and we need a few steps before they are the {term}`sea level anomaly <Sea level anomaly>` that we want. Three running means take the tides out, and one value per day is left. Then we take off the weight of the air (1 hPa more pressure pushes the sea down by about 1 cm), and last the mean, the trend and the usual season of each gauge. What remains is the part that comes and goes.

:::{dropdown} Code: download a gauge and take the tides out

No login is needed. The server gives 28 days at a time, about a second each, so the 20 years of all gauges take about an hour.

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/nosCoopsWLV60.csvp"
# NOAA's number of each gauge and its distance up the coast, km
GAUGES = {
    "San Diego": (9410170, 0),
    "Los Angeles": (9410660, 152),
    "Port San Luis": (9412110, 430),
    "Monterey": (9413450, 620),
    "San Francisco": (9414290, 763),
    "Point Reyes": (9415020, 812),
    "Arena Cove": (9416841, 933),
    "North Spit": (9418767, 1143),
    "Crescent City": (9419750, 1252),
    "Charleston": (9432780, 1430),
    "South Beach": (9435380, 1575),
    "Neah Bay": (9443090, 1993),
}


# user
# hourly sea level of one gauge, in cm above its mean level
def hourly(gauge, first, last):
    parts = []
    # the server answers for less than 30 days at a time
    for start in pd.date_range(first, last, freq="28D"):
        stop = min(start + pd.Timedelta("28D"), pd.Timestamp(last))
        url = f"{ERDDAP}?time,waterLevel&stationID=%22{gauge}%22&datum=%22MSL%22"
        url += f"&time%3E={start:%Y-%m-%dT%H:%M:%SZ}&time%3C{stop:%Y-%m-%dT%H:%M:%SZ}"
        parts.append(pd.read_csv(url, index_col=0, parse_dates=True))
    return 100 * pd.concat(parts).iloc[:, 0]


# user
# three running means take the tides out, and noon stands for the day
def daily(level):
    level = level.asfreq("h")
    for hours in (24, 24, 25):
        level = level.rolling(hours, center=True).mean()
    return level[level.index.hour == 12]
```
:::

(gp-coast-idea)=
## The idea

**ELI5: the coast guard's logbook.** Every evening somebody writes in a logbook how high the sea is, at every place along the coast. The next evening they don't start from an empty page. They copy the page of yesterday, a little fainter (because the sea forgets), and they **shift it up the coast**, because the waves have moved on. Then the twelve gauges call in, and the page is corrected where they disagree with it. Yesterday's page can go in the bin.

The page is the {term}`state <State>`, copying is the prediction and correcting is the update of the {term}`Kalman filter <Kalman filter>`. Nothing about the filter is new. We only decide what a page looks like, and how it is copied.

:::{prf:algorithm} A Gaussian process in space and time, one day after the other
:label: gp-coast-alg

**Input:** daily readings $\vect{y}_1, \dots, \vect{y}_T$ (with gaps), the places $\vect{s}$, and the settings.

1. Write the covariance of one map, $\mat{K}_s$ ([Step 1](#gp-coast-step-1)).
2. Build the copy of one day, $\mat{A}$ and $\mat{Q}$, with a shift for the waves ([Step 2](#gp-coast-step-2)).
3. Stack a second sea that stands still ([Step 3](#gp-coast-step-3)).
4. For every day: copy, compare with the gauges that called in, correct ([Step 4](#gp-coast-step-4)).
5. Go on copying after the last day for a forecast ([Step 5](#gp-coast-step-5)), or walk back for the best map of the past.

**Output:** a map with error bars for every day, a forecast, and the score of the settings ([Step 6](#gp-coast-step-6)).
:::

### Three ways to put space and time together

| | The field | Readings | What it carries | Choose it when |
|:--|:--|:--|:--|:--|
| [3.3](#gp-grid), covariances | stands still | a complete table | two small matrices | nothing is missing |
| [4.3](#gp-spacetime), precisions | stands still | anywhere | one large sparse matrix | the map is large, and you want all days at once |
| **6.3, this page** | **stands still or moves** | anywhere, in order | one map and its covariance | there are few places and many days, something travels, or tomorrow's readings are still to come |

(gp-coast-model)=
## The model

Let $f(s, t)$ be the anomaly in cm at $s \in \mathbb{R}$ km up the coast on day $t$. We keep it at $S$ places $\vect{s} \in \mathbb{R}^S$: the 12 gauges, and enough places between them that no two are more than 60 km apart. This gives $S = 39$.

:::{prf:assumption} The sea is a sum of two seas
:label: gp-coast-a1
:enumerator: A1

$$
f(s, t) = w(s, t) + b(s, t)
$$

The waves $w$ travel and are forgotten in days. The slow sea $b$ stands still and lasts for months (a warm year, for example). They don't know of each other.
:::

:::{aside}
**A1 breaks** if a bay has a life of its own, such as a river in flood. Then that gauge gets a third sea, which only it can see.
:::

:::{prf:assumption} Along the coast, close places are alike
:label: gp-coast-a2
:enumerator: A2

On any single day, $w$ is a Gaussian process with a Matérn-3/2 kernel of size $\sigma_w$ and range $\ell_w$:

$$
k_w(d) = \sigma_w^2 \left( 1 + \frac{\sqrt{3} |d|}{\ell_w} \right) e^{-\sqrt{3} |d| / \ell_w}
$$

for two places at a distance of $d$ km. The slow sea has the same form, with its own $\sigma_b$ and $\ell_b$.
:::

:::{aside}
**A2 breaks** at a cape, where the shelf changes its width and part of a wave is lost.
:::

:::{prf:assumption} From one day to the next, the sea forgets a little and moves a little
:label: gp-coast-a3
:enumerator: A3

$$
w(s, t + 1) = \rho_w w(s - c, t) + \text{news}
$$

with $\rho_w = e^{-1 / \tau_w}$ the share that is left after one day, $\tau_w$ the memory in days, and $c$ the way that a wave travels in one day, in km. For the slow sea, $c = 0$.
:::

:::{aside}
**A3 breaks** if long and short waves travel at different speeds, or if a storm travels along the coast too. The model can't tell the two apart.
:::

:::{prf:assumption} A gauge reads the sea at its own place, plus noise
:label: gp-coast-a4
:enumerator: A4

$$
y_{g,t} = f(s_g, t) + \varepsilon_{g,t}
$$

with $\varepsilon_{g,t} \sim \mathcal{N}(0, \sigma_\varepsilon^2)$, new for every gauge and every day.
:::

:::{aside}
**A4 breaks** when a gauge is moved or sinks. [Step 7](#gp-coast-step-7) looks for it.
:::

(gp-coast-step-1)=
### Step 1: One state per place

Uses [A2](#gp-coast-a2) and [A3](#gp-coast-a3), for now with $c = 0$.

Let's assume that nothing travels. If we only looked at one place, we would have the chain of [4.1](#gp-chain): tomorrow is $\rho_w$ times today plus a kick. With $S$ places we write the $S$ numbers below each other, $\vect{w}_t \in \mathbb{R}^S$, and every place does the same:

$$
\vect{w}_{t+1} = \mat{A} \vect{w}_t + \vect{q}_t
$$ (gp-coast-eq-step)

$$
\mat{A} = \rho_w \mat{I}
$$

where the kicks $\vect{q}_t \sim \mathcal{N}(\vect{0}, \mat{Q})$ are what ties the places together. How large do they have to be? The map of tomorrow must be as spread out as the map of today, $\mat{K}_s \in \mathbb{R}^{S \times S}$ with $[\mat{K}_s]_{ij} = k_w(s_i - s_j)$. After the copy, $\rho_w^2 \mat{K}_s$ of it is left, so the kicks have to bring back the rest:

$$
\mat{Q} = (1 - \rho_w^2) \mat{K}_s
$$ (gp-coast-eq-separable)

This is the same model as the product of [3.3](#gp-grid) and [4.3](#gp-spacetime), with the covariance $e^{-|t - t'| / \tau_w} k_w(s - s')$. We call it {term}`separable <Separable kernel>`. Any other kernel in time that has a short state works in the same way, and then every place gets more than one number [@sarkka2013spatiotemporal]. With a Matérn-3/2 in time it would be the height and its speed, and we would write $\mat{A} = \mat{A}_\text{time} \otimes \mat{I}$.

But look at what $\mat{A} = \rho_w \mat{I}$ says about tomorrow. The forecast for Neah Bay is $\rho_w$ times what we know about Neah Bay today, and no other place appears in it. So if the gauges are good, the neighbours are **useless for the forecast**. They help to fill a gap or to clean up a noisy reading, and that is all. This is true for every separable model with one memory, in whichever form we write it.

(gp-coast-step-2)=
### Step 2: Let it travel

Uses [A3](#gp-coast-a3), now with $c > 0$.

To know the wave at $s$ tomorrow, we have to look at $s - c$ today, which is 220 km further south if the wave does 220 km a day. There is probably no place of ours exactly there. So we do what we always do when we need a value between points that we know, we ask the Gaussian process. Let $\mat{K}_\text{up} \in \mathbb{R}^{S \times S}$ be the covariance between the upstream points and our places, $[\mat{K}_\text{up}]_{ij} = k_w(s_i - c - s_j)$. Then

$$
\mat{A} = \rho_w \mat{K}_\text{up} \mat{K}_s^{-1}
$$ (gp-coast-eq-travel)

$$
\mat{Q} = \mat{K}_s - \mat{A} \mat{K}_s \mat{A}^\top
$$ (gp-coast-eq-news)

The first line interpolates today's map at the upstream points and lets it fade. The second line has the same reason as before: whatever the copy could not bring must be news. With $c = 0$ we have $\mat{K}_\text{up} = \mat{K}_s$, and both lines fall back to [Step 1](#gp-coast-step-1). So the travelling sea costs us one more number, and the filter does not notice.

If you have worked with ocean or weather models, you have seen this before. It is a **semi-Lagrangian** step: go back along the current, interpolate, carry the value forward. So a wave may jump over several places in one day without any trouble. The difference is that ours also knows how bad its interpolation is, and puts this into $\mat{Q}$.

::::{figure}
:label: fig-gp-coast-step

:::{anywidget} figures/coast.mjs
:css: figures/start.css

{
  "figure": "step",
  "alt": "Sea level of a wave along the coast. The dashed blue curve is today, with a high in the south and a low in the north. The orange curve is the guess for some days later: shifted to the north, lower, and with a band around it that is widest in the south"
}
:::

If we knew the wave everywhere today (dashed), what would we say about the days after? Computed from the two equations above with our first guesses, a size of 5 cm, a range of 500 km and a memory of 6 days. Set the speed to zero to get Step 1 back.
::::

Look at the south in this figure. The water that reaches San Diego tomorrow is off Mexico today, where we have no gauge. We never told the model about this, but its error bar opens there first, because the interpolation has nothing to hold on to. In a numerical model we would have to write down a boundary condition. Here it follows from the kernel, and it says "I don't know".

What kernel have we built? If we follow a wave for $j$ days, the covariance is the one of the still sea, read at a shifted distance:

$$
\mathrm{cov}[w(s, t), w(s', t + j)] = e^{-|j| / \tau_w} k_w(s' - s - c j)
$$ (gp-coast-eq-kernel)

::::{figure}
:label: fig-gp-coast-kernel

:::{anywidget} figures/coast.mjs
:css: figures/start.css

{
  "figure": "kernel",
  "alt": "A heat map of the correlation between two readings against the days between them and the distance between them. Standing still it is a symmetric spot in the middle. With a speed the spot leans, so that later goes with further north"
}
:::

How alike two readings are, against the days and the distance between them. Computed. Tap a point to compare it with its mirror image. Standing still, "further north and later" and "further south and later" are the same thing. With a speed, they are not.
::::

This spot leans, and a product of one function of time and one of space cannot lean. So the matrix of all readings is not a Kronecker product any more, and the trick of [3.3](#gp-grid) is gone. The filter never used the product, so it doesn't miss it.

:::{admonition} Note: is this still exact?
:class: note dropdown

For one day, yes: $\mat{A} \mat{K}_s$ is $\rho_w \mat{K}_\text{up}$, which is [Eq. %s](#gp-coast-eq-kernel) for $j = 1$. For several days we interpolate what was already interpolated, and a little gets lost, since the map between our places is not on the page. We compared the two for our 39 places and the first guesses. The covariances after 3 and 6 days differ from [Eq. %s](#gp-coast-eq-kernel) by less than 0.004 cm², out of 25 cm². So the filter is exact for the model on the places, and that model is very close to the kernel in the figure. With $c = 0$ there is no difference at all.
:::

:::{dropdown} Code: the places and the first guesses

```python
# Shapes: S = 39 places, G = 12 gauges among them, D = 2 S = 78 numbers per day
gauges = np.array([0, 152, 430, 620, 763, 812, 933, 1143, 1252, 1430, 1575, 1993])
# fill every gap between two gauges with places at most 60 km apart
gaps = [
    np.linspace(a, b, int(np.ceil((b - a) / 60)), endpoint=False)
    for a, b in zip(gauges, gauges[1:])
]
# (S,) km up the coast
places = jnp.asarray(np.append(np.concatenate(gaps), gauges[-1]))
S, G = len(places), len(gauges)
# which place each gauge is
at_gauge = np.searchsorted(places, gauges)

# first guesses: sizes and noise in cm, ranges in km, memories in days, km per day
theta = {
    "wave_size": 5.0,
    "wave_range": 500.0,
    "wave_memory": 6.0,
    "speed": 220.0,
    "slow_size": 5.0,
    "slow_range": 1500.0,
    "slow_memory": 60.0,
    "noise": 1.0,
}
```
:::

:::{dropdown} Code: how a page is copied

```python
# user
# k_s(d) = (1 + √3|d|/ℓ) exp(−√3|d|/ℓ), a Matérn-3/2 of size 1
# (P,), (S,) → (P, S)
def alike(here, there, reach):
    d = jnp.sqrt(3.0) * jnp.abs(here[:, None] - there[None, :]) / reach
    return (1 + d) * jnp.exp(-d)


# user
# A = ρ K_s(s − cΔ, s) K_s⁻¹  and  Q = K_s − A K_s Aᵀ
# → (S, S), (S, S), (S, S)
def one_day(size, reach, memory, speed):
    # a hair on the diagonal keeps the solve stable
    K = size**2 * (alike(places, places, reach) + 1e-8 * jnp.eye(S))
    upstream = size**2 * alike(places - speed, places, reach)
    A = jnp.exp(-1.0 / memory) * jnp.linalg.solve(K, upstream.T).T
    Q = K - A @ K @ A.T
    return A, 0.5 * (Q + Q.T), K
```
:::

(gp-coast-step-3)=
### Step 3: Stack a second sea

Uses [A1](#gp-coast-a1) and [A4](#gp-coast-a4).

A sum of two seas is two maps on the same page, one below the other. The page has $D = 2S = 78$ numbers now, and each half is copied by its own rule:

$$
\vect{z}_t = \begin{bmatrix} \vect{w}_t \\ \vect{b}_t \end{bmatrix} \in \mathbb{R}^{D}
$$

$$
\mat{A} = \begin{bmatrix} \mat{A}_w & \mat{0} \\ \mat{0} & \mat{A}_b \end{bmatrix}
$$

$$
\mat{Q} = \begin{bmatrix} \mat{Q}_w & \mat{0} \\ \mat{0} & \mat{Q}_b \end{bmatrix}
$$ (gp-coast-eq-stack)

A gauge can't see the two seas separately, it only sees their sum. With $\mat{E} \in \{0, 1\}^{G \times S}$, which picks the 12 gauges out of the 39 places,

$$
\vect{y}_t = \mat{H} \vect{z}_t + \gvect{\varepsilon}_t
$$

$$
\mat{H} = [\mat{E}, \mat{E}]
$$ (gp-coast-eq-read)

This is the stacking of the [walkthrough](#gp-state-space-step-3) and of [4.3](#gp-spacetime-step-4). It makes sense to pay for it here, because the two seas need different things. If a high sea at San Diego is a wave, then Oregon should expect it. If it is a warm year, then Oregon already has it. One reading can't tell us which one it is, but twelve gauges over a week usually can.

:::{dropdown} Code: the whole prior

`LinearGaussianSSMPrior` takes the matrices as they are, so we don't need a kernel class for a sea that travels.

```python
import pyrox_ssm
from jax.scipy.linalg import block_diag


# user
# two seas, stacked: the waves travel, the slow part stands still
# → a state-space model of D = 2 S numbers over T days
def coast(theta, T):
    wave = [theta[f"wave_{k}"] for k in ("size", "range", "memory")]
    slow = [theta[f"slow_{k}"] for k in ("size", "range", "memory")]
    A, Q, K = map(block_diag, one_day(*wave, theta["speed"]), one_day(*slow, 0.0))
    # H = [E, E]: a gauge reads the sum of the two seas at its own place
    E = jnp.eye(S)[at_gauge]
    H = jnp.concatenate([E, E], axis=1)
    # today (pyrox-ssm)
    # z_k = A z_{k−1} + q_k,  y_k = H z_k + ε_k,  z_0 ~ 𝒩(0, K)
    return pyrox_ssm.LinearGaussianSSMPrior(
        transition=jnp.broadcast_to(A, (T, *A.shape)),
        obs_model=H,
        process_noise=jnp.broadcast_to(Q, (T, *Q.shape)),
        obs_noise=theta["noise"] ** 2 * jnp.eye(G),
        init_mean=jnp.zeros(2 * S),
        init_cov=K,
    )
```
:::

(gp-coast-step-4)=
### Step 4: The gauges call in

Uses [Eq. %s](#gp-coast-eq-stack) and [Eq. %s](#gp-coast-eq-read).

From here on it is the filter of [6.1](#gp-stream), with a map instead of a single number. Let $\vect{m}_t \in \mathbb{R}^D$ and $\mat{P}_t \in \mathbb{R}^{D \times D}$ be the page in the evening of day $t$ and its covariance. The next morning we copy it:

$$
\bar{\vect{m}}_{t+1} = \mat{A} \vect{m}_t
$$

$$
\bar{\mat{P}}_{t+1} = \mat{A} \mat{P}_t \mat{A}^\top + \mat{Q}
$$ (gp-coast-eq-predict)

Then the gauges call in, and we correct with the {term}`innovation <Innovation>` $\vect{v}_t = \vect{y}_t - \mat{H} \bar{\vect{m}}_t \in \mathbb{R}^G$:

$$
\mat{V}_t = \mat{H} \bar{\mat{P}}_t \mat{H}^\top + \sigma_\varepsilon^2 \mat{I}
$$

$$
\mat{G}_t = \bar{\mat{P}}_t \mat{H}^\top \mat{V}_t^{-1}
$$

$$
\vect{m}_t = \bar{\vect{m}}_t + \mat{G}_t \vect{v}_t
$$

$$
\mat{P}_t = \bar{\mat{P}}_t - \mat{G}_t \mat{H} \bar{\mat{P}}_t
$$ (gp-coast-eq-update)

The new part is in the gain $\mat{G}_t \in \mathbb{R}^{D \times G}$. It has one row per place and one column per gauge, so a surprise in Monterey corrects San Francisco too, and it corrects both seas at once.

If a gauge is silent, we leave its row out of $\vect{y}_t$ and $\mat{H}$ for that day. If all of them are silent, we copy and go to bed. A gauge that was built last year simply joins when it starts. So the table never has to be full, and the largest matrix that we ever solve with is $12 \times 12$.

What about the past? The evening page of day $t$ only knows the days until $t$. For the best map of a day in 2014 we want to use the days after it as well, and this is the {term}`smoother <Smoother>`: one walk back through the pages, as in [6.1](#gp-stream).

:::{dropdown} Code: forward and back

```python
# readings: (T, G) in cm, NaN where a gauge was silent
prior = coast(theta, len(readings))
seen = jnp.isfinite(readings)
# today (pyrox-ssm)
# what we know on the evening of each day, from this day and all days before
# → m: (T, D), P: (T, D, D), and the score
evening = prior.filter(readings, mask=seen)
# today (pyrox-ssm)
# the same days, now that we also know what came after
# → (T, D), (T, D, D), ()
mean, cov, _ = prior.smooth(readings, mask=seen)
# the sum of the two seas at every place, with its error bar
sea = mean[:, :S] + mean[:, S:]
both = jnp.concatenate([jnp.eye(S), jnp.eye(S)], axis=1)
error_bar = jnp.sqrt(jnp.einsum("sd,tde,se->ts", both, cov, both))
```
:::

(gp-coast-step-5)=
### Step 5: Look ahead

Uses [Eq. %s](#gp-coast-eq-predict).

A forecast is a row of silent days. We copy the last page again and again, and never correct it. After $j$ days this gives

$$
\bar{\vect{m}}_{t+j} = \mat{A}^j \vect{m}_t
$$

$$
\mathbb{E}[w(s, t + j) \mid \text{today}] \approx \rho_w^j \, \mathbb{E}[w(s - c j, t) \mid \text{today}]
$$ (gp-coast-eq-ahead)

Here is the point of the whole page. For the wave at South Beach in three days, the model reads its own page at $3c = 660$ km further south, near Arena Cove. And we have gauges there. After eight days it would have to read south of San Diego, where the page is empty. So the length of our coast sets a limit to the forecast, together with the memory: after $j$ days at most a share of $\rho_w^{2j}$ of the variance of the wave can still be known. For a memory of 6 days this is 37 % after three days and 10 % after a week.

::::{figure}
:label: fig-gp-coast-ahead

:::{anywidget} figures/coast.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Filler: sea level at South Beach for the last 25 days and a forecast with an error band for the next 12 days. With travelling waves the forecast moves, and without them it goes back to zero"
}
:::

FILLER. The forecast for South Beach, Oregon, by the three models. The two models without travel can only let today's value fade.
::::

:::{dropdown} Code: copy without correcting

```python
# user
# m ← A m,  P ← A P Aᵀ + Q, once for every day ahead
# (D,), (D, D) → (days, G), (days, G)
def ahead(prior, m, P, days):
    A, Q, H = prior.transition[0], prior.process_noise[0], prior.obs_model

    def next_day(state, _):
        m, P = state
        m, P = A @ m, A @ P @ A.T + Q
        # the bar for the reading: the sea and the noise of the gauge
        spread = jnp.diag(H @ P @ H.T) + theta["noise"] ** 2
        return (m, P), (H @ m, jnp.sqrt(spread))

    return jax.lax.scan(next_day, (m, P), length=days)[1]


# from the last evening, 10 days ahead
guess, bar = ahead(prior, evening.filtered_means[-1], evening.filtered_covs[-1], 10)
```
:::

(gp-coast-step-6)=
### Step 6: The score, and eight settings

Uses [Eq. %s](#gp-coast-eq-update).

Each morning the filter says what it expects from the gauges, and in the evening it learns how wrong it was. This gives us the {term}`marginal likelihood <Marginal likelihood>` as a sum over the days:

$$
\log p(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \sum_{t=1}^{T} \left( \vect{v}_t^\top \mat{V}_t^{-1} \vect{v}_t + \log |\mat{V}_t| + G_t \log 2 \pi \right)
$$ (gp-coast-eq-score)

where $G_t$ is the number of gauges that called in on day $t$. It is the same number that the dense solve would give (we checked it on 60 invented days with a tenth of the readings missing, and they agree to 11 digits).

The speed $c$ is a setting like all others. We don't have to look for waves first and measure how fast they are. The score has a slope with respect to $c$, because $\mat{K}_\text{up}$ depends on it smoothly, and the fit moves it until the forecasts of tomorrow are as good as they can be.

:::{dropdown} Code: the score and its slopes

```python
# user
# log p(y; θ), with every setting positive through its logarithm
# → ()
@jax.jit
@jax.value_and_grad
def score(log_theta):
    theta = jax.tree.map(jnp.exp, log_theta)
    # today (pyrox-ssm)
    return coast(theta, len(readings)).log_marginal(readings, mask=seen)


value, slopes = score(jax.tree.map(jnp.log, theta))
```
:::

(gp-coast-step-7)=
### Step 7: When did the gauge jump?

Uses [Eq. %s](#gp-coast-eq-update), and one idea more.

A tide gauge is a box on a pier. If the pier settles in an earthquake, or somebody replaces the box, all readings after that day are a few centimetres off. Let's say that gauge $g$ jumps by $\delta \sim \mathcal{N}(0, \sigma_\delta^2)$ on day $c_\delta$, and we know neither the gauge, nor the day, nor the size. The careful way would be to run the filter once for every gauge and every day, with a jump at that point. That is $12 \times 7305$ runs. Can we do it with one?

We can, because a jump adds to the readings in a **linear** way [@dejong1998]. We put one more number per gauge on the page, its offset, which is zero and stays zero. So the filter doesn't change. Then we ask how much the score would like to push this number on a given day. Two quantities tell us, and both come from one walk back over the innovations that we already have:

$$
\vect{r}_{t-1} = \mat{H}^\top \mat{V}_t^{-1} \vect{v}_t + \mat{L}_t^\top \vect{r}_t
$$

$$
\mat{N}_{t-1} = \mat{H}^\top \mat{V}_t^{-1} \mat{H} + \mat{L}_t^\top \mat{N}_t \mat{L}_t
$$ (gp-coast-eq-back)

$$
\mat{L}_t = \mat{A} (\mat{I} - \mat{G}_t \mat{H})
$$

Here $\mat{A}$ and $\mat{H}$ include the 12 offsets, $\mat{L}_t$ says what is left of a push after the correction of day $t$, and we start with zeros after the last day. The vector $\vect{r}_{t-1}$ collects all surprises from day $t$ on that a push on day $t$ would explain, and $\mat{N}_{t-1}$ is how surely we would notice it. With $r$ and $n$ the entries of gauge $g$ on day $c_\delta$, the jump would gain

$$
\Delta_{g, c_\delta} = \frac{1}{2} \left( \frac{r^2}{n + \sigma_\delta^{-2}} - \log(1 + \sigma_\delta^2 n) \right)
$$ (gp-coast-eq-gain)

nats, and its size would be $r / (n + \sigma_\delta^{-2})$. This is a trade: the first term is what the jump explains, and the second one is the price for having the freedom to jump. If we assume that there was exactly one jump and all days are equally likely, then $e^{\Delta}$ over its sum is the {term}`posterior <Posterior>` of the day. So we get an error bar on a **date**.

::::{figure}
:label: fig-gp-coast-jump

:::{anywidget} figures/coast.mjs
:css: figures/start.css

{
  "figure": "jump",
  "alt": "Filler: above, 120 days of sea level at North Spit. Below, the gain of a jump against its day. With the other gauges, North Spit has a clear peak at day 60. On its own there is no peak"
}
:::

FILLER. A jump of 5 cm that you can't see in the record. The other gauges make it visible, because they know what this gauge should have said.
::::

:::{admonition} Tip: a change that is not a jump
:class: tip dropdown

What if the sea itself changes its habits on some day, for example its memory or the size of its waves? This is a changepoint in the **kernel**. In the filter it is easy to write, we use one pair $\mat{A}$, $\mat{Q}$ before the day and another one after it. But the readings do not depend on it in a linear way, so the walk back can't try all days at once. We need one run for each candidate day. The runs share everything before the change, so we only pay for the days after it.
:::

:::{dropdown} Code: all gauges and all days in one walk back

```python
# user
# how many nats a jump at gauge g on day c would gain, for every g and every c
# → (T, G)
def jumps(prior, evening, y, seen, size=5.0):
    # a jump is a number per gauge that stays: A = I, Q = 0, H = I
    A = block_diag(prior.transition[0], jnp.eye(G))
    H = jnp.concatenate([prior.obs_model, jnp.eye(G)], axis=1)
    R = prior.obs_noise
    means = jnp.pad(evening.predicted_means, ((0, 0), (0, G)))
    covs = jnp.pad(evening.predicted_covs, ((0, 0), (0, G), (0, G)))

    def one_back(carry, day):
        r, N = carry
        m, P, y_k, seen_k = day
        H_k = seen_k[:, None] * H
        surprise = jnp.where(seen_k, y_k, 0.0) - H_k @ m
        # S⁻¹H and S⁻¹v
        weigh = jnp.linalg.solve(H_k @ P @ H_k.T + R, jnp.c_[H_k, surprise])
        # L = A (I − G_k H_k): what is left of a push after the correction
        L = A @ (jnp.eye(len(m)) - P @ H_k.T @ weigh[:, :-1])
        r = H_k.T @ weigh[:, -1] + L.T @ r
        N = H_k.T @ weigh[:, :-1] + L.T @ N @ L
        r_g, n_g = r[-G:], jnp.diag(N)[-G:]
        gain = r_g**2 / (n_g + size**-2) - jnp.log1p(size**2 * n_g)
        return (r, N), 0.5 * gain

    nothing = (jnp.zeros(len(A)), jnp.zeros(A.shape))
    days = (means, covs, y, seen)
    return jax.lax.scan(one_back, nothing, days, reverse=True)[1]


gain = jumps(prior, evening, readings, seen)
# if there was one jump: how likely is each gauge and each day?
chance = jax.nn.softmax(gain, axis=None).reshape(gain.shape)
```
:::

(gp-coast-solved)=
### Running example: The settings of the coast

We fit the eight settings on the first 14 years, 2005 to 2018, and keep the last six for the test.

| Setting | Symbol | First guess | Best value | Unit |
|:--|:--|--:|--:|:--|
| Speed of the waves | $c$ | 220 | ▢▢ | km a day |
| Size of the waves | $\sigma_w$ | 5 | ▢▢ | cm |
| Their range | $\ell_w$ | 500 | ▢▢ | km |
| Their memory | $\tau_w$ | 6 | ▢▢ | days |
| Size of the slow sea | $\sigma_b$ | 5 | ▢▢ | cm |
| Its range | $\ell_b$ | 1,500 | ▢▢ | km |
| Its memory | $\tau_b$ | 60 | ▢▢ | days |
| Noise of a gauge | $\sigma_\varepsilon$ | 1 | ▢▢ | cm |
| Score | | | ▢▢ | nats |
| Score with $c = 0$, all others fitted again | | | ▢▢ | nats |

**Is the speed real?** The fit will always return some number, so we need a control. We fit the model three times more: with the speed held at zero, with waves that are only allowed to go **south**, and on a copy of the data in which every gauge gets a different year. If the model finds waves in the last one, then it finds them everywhere, and we shouldn't believe it.

(gp-coast-test)=
### Running example: Six years of forecasts

On every day from 2019 to 2024 we make a forecast for the next 12 days, with the pages that we had on that evening and nothing later. We compare it with what the gauges read. The six northern gauges are the interesting ones, since they have some coast in the south to listen to.

| Forecast, error at the six northern gauges | 1 day | 3 days | 7 days | Inside two error bars, 3 days |
|:--|--:|--:|--:|--:|
| **The waves travel** | ▢▢ | ▢▢ | ▢▢ | ▢▢ |
| Everything stands still ($c = 0$) | ▢▢ | ▢▢ | ▢▢ | ▢▢ |
| Each gauge on its own | ▢▢ | ▢▢ | ▢▢ | ▢▢ |
| Today's value stays | ▢▢ | ▢▢ | ▢▢ | — |

::::{figure}
:label: fig-gp-coast-lead

:::{anywidget} figures/coast.mjs
:css: figures/start.css

{
  "figure": "lead",
  "alt": "Filler: the error of four forecasts against the days ahead. All curves rise and level off. The one with travelling waves is the lowest for the first week"
}
:::

FILLER. The error against the days ahead. What we look for is the distance between the orange and the blue curve, which is what the travel is worth.
::::

There are two more tests. We hide one gauge for the whole six years, and ask the other eleven what it said (this tests the map). And we add a jump of 2, 5 or 10 cm to one gauge on a random day, and count how often [Step 7](#gp-coast-step-7) finds the gauge and the week (this tests the alarm). Then we run the alarm on the real record as well, where we don't know the answer.

(gp-coast-cost)=
## What it costs

| Our 20 years | Dense covariance | One day after the other |
|:--|--:|--:|
| Work for one score | grows with $(T G)^3$ | grows with $T D^3$ |
| Largest matrix | 87,660 × 87,660 | 78 × 78 |
| Memory for it | 61 GB | 49 KB |
| Time for one score | about 55 min | about 1 s |
| Time for one score and its slopes | | about 4 s and 3 GB |
| One more day | everything again | 0.2 ms |

These are times on one core of a small cloud machine. "About" means that we measured a smaller problem and used the growth of the cost: 1,000 days for the filter, and the 10,174 readings of [4.3](#gp-spacetime-cost) for the dense solve.

Time is cheap here and space is not. Ten times more days is ten times the work, but ten times more places is a thousand times the work, because the covariance of the page is **dense**. A coast is a line and 39 places are enough. A map of $100 \times 100$ has 10,000 places, and its $\mat{P}$ alone would take 0.8 GB for each day and hours for each year. This is why weather centres use an ensemble instead of $\mat{P}$, and why we have [4.3](#gp-spacetime).

(gp-coast-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-coast-a1), two seas | a gauge sits in a bay with a life of its own | one more state for this gauge alone, as in [6.4](../notebooks/ssm/ssm_shared_plus_site.ipynb) |
| [A2](#gp-coast-a2), the same everywhere | part of a wave is lost at a cape | a $\rho_w$ that depends on the place |
| [A3](#gp-coast-a3), one speed | long waves are faster than short ones | two travelling seas, stacked, or one speed per wavelength ([5.3](#gp-spectral-grids)) |
| [A3](#gp-coast-a3), the news is random | we know where the news comes from, because we have the wind | add the wind to the step, $\vect{z}_{t+1} = \mat{A} \vect{z}_t + \mat{B} \vect{u}_t + \vect{q}_t$, with $\mat{B}$ fitted too |
| [A4](#gp-coast-a4), honest gauges | a gauge jumps | [Step 7](#gp-coast-step-7), and then fit its offset |

The fourth row is where this goes next. The step $\mat{A}$ does not have to come from a kernel. It can be one step of an ocean model, with $\mat{Q}$ for what that model gets wrong. Then the Gaussian process has become [data assimilation](https://en.wikipedia.org/wiki/Data_assimilation), and all equations of Steps 4 to 7 stay as they are.

(gp-coast-which)=
## Which one to use

| Your data | Use |
|:--|:--|
| Up to a few hundred places, many times | this page |
| The same, and you need a forecast or get new readings every day | this page |
| Something travels: waves, storms, a plume in the wind | this page, with a speed |
| A map with thousands of nodes, all days at once | [4.3](#gp-spacetime) |
| A complete table, and nothing travels | [3.3](#gp-grid) |
| An even grid around the Earth, and several kinds of waves | [5.3](#gp-spectral-grids) |
| A single place | [6.1](#gp-stream) |
| Many places that share a signal, but not through their distance | [6.4](../notebooks/ssm/ssm_hierarchical_sites.ipynb) |

(gp-coast-end)=
## What to take away

One number per place turns the filter into a map that steps through the days. Standing still, this is the separable model of the other two chapters in a different order, and we would choose it for the bookkeeping: new readings come in, gaps are skipped, and the past can be forgotten.

The real reason is the arrow of time. A covariance asks how much two readings have in common. A step asks **how today becomes tomorrow**, and to this question we can give an answer from physics, such as "it moves 220 km to the north". One number did this for us, and the neighbours, which were useless for the forecast before, became the forecast.

::::{dropdown} Words and symbols on this page

:::{glossary}
Coastal trapped wave
: A long wave that the rotation of the Earth and the slope of the shelf hold against a coast. In the northern hemisphere it travels with the coast on its right.

Semi-Lagrangian step
: A way to move a field in a numerical model: from each grid point go back along the flow, interpolate there, and carry this value forward.

Changepoint
: A time at which the rules behind a record change, here the zero of a gauge.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $\vect{s}$, $t$ | distance up the coast, our places, day | $\mathbb{R}$, $\mathbb{R}^S$, — | km, km, days |
| $S$, $G$, $G_t$ | places, gauges, gauges that called in on day $t$ | — | — |
| $T$, $N$, $D$ | days, readings, numbers on the page | — | — |
| $f$, $w$, $b$ | the sea, its waves, its slow part | $\mathbb{R}$ | cm |
| $\vect{w}_t$, $\vect{b}_t$, $\vect{z}_t$ | both seas at our places, and stacked | $\mathbb{R}^S$, $\mathbb{R}^S$, $\mathbb{R}^D$ | cm |
| $\vect{y}_t$, $\gvect{\varepsilon}_t$ | readings of one day and their noise | $\mathbb{R}^G$ | cm |
| $\mat{K}_s$, $\mat{K}_\text{up}$ | covariance of one map, and between the upstream points and the places | $\mathbb{R}^{S \times S}$ | cm² |
| $\mat{A}$, $\mat{Q}$, $\vect{q}_t$ | how a page is copied, the covariance of the news, and the news | $\mathbb{R}^{D \times D}$, $\mathbb{R}^{D \times D}$, $\mathbb{R}^D$ | —, cm², cm |
| $\mat{H}$, $\mat{E}$ | which numbers a gauge sees, and which place it is | $\mathbb{R}^{G \times D}$, $\{0, 1\}^{G \times S}$ | — |
| $\bar{\vect{m}}_t$, $\bar{\mat{P}}_t$ | the page in the morning, and its covariance | $\mathbb{R}^D$, $\mathbb{R}^{D \times D}$ | cm, cm² |
| $\vect{m}_t$, $\mat{P}_t$ | the same in the evening | $\mathbb{R}^D$, $\mathbb{R}^{D \times D}$ | cm, cm² |
| $\vect{v}_t$, $\mat{V}_t$, $\mat{G}_t$ | surprise, its covariance, the gain | $\mathbb{R}^G$, $\mathbb{R}^{G \times G}$, $\mathbb{R}^{D \times G}$ | cm, cm², — |
| $\vect{r}_t$, $\mat{N}_t$, $\mat{L}_t$ | what a push would explain, how surely we would see it, what is left of it a day later | $\mathbb{R}^{D + G}$, $\mathbb{R}^{(D + G) \times (D + G)}$, same | 1/cm, 1/cm², — |
| $\delta$, $c_\delta$, $\sigma_\delta$ | size of a jump, its day, its usual size | $\mathbb{R}$ | cm, days, cm |
| $c$ | way of a wave in one day | $\mathbb{R}$ | km |
| $\sigma$, $\ell$, $\tau$, $\rho$ | size, range, memory, and share left after a day, with $w$ or $b$ for the sea | $\mathbb{R}$ | cm, km, days, — |
| $\sigma_\varepsilon$, $\gvect{\theta}$ | noise, and all eight settings | $\mathbb{R}$, $\mathbb{R}^8$ | cm |
::::
