---
title: "6.1 · Kalman, streaming: keep a short note, forget the readings"
subtitle: "Gaussian processes · the state-space form"
short_title: "6.1 Kalman, streaming"
description: "A pressure recorder on the floor of the Pacific sends a reading every 15 seconds. A Kalman filter keeps the tide as a note of 30 numbers, says what the next reading should be, and notices when it is wrong. On 11 March 2011 it finds the tsunami at 19 recorders and is never fooled by the shaking."
label: "gp-stream"
date: "2026-12-25"
keywords: ["Gaussian processes", "Kalman filter", "state space", "streaming", "RTS smoother", "tides", "tsunami", "DART", "pyrox-ssm", "gaussx"]
---

+++ {"part": "abstract"}

A Gaussian process that is told one reading at a time doesn't have to remember any of them. If the future depends on the past only through a short state, then this state and its error bars are all that we need to keep, and a new reading changes them once and can be thrown away. We use this on a pressure recorder on the floor of the Pacific, which has to know the tide so well that a tsunami of 18 cm in more than 4 km of water stands out within minutes. A Kalman filter does this with a note of 30 numbers. With settings from one recorder, it finds the tsunami of 11 March 2011 at all 19 recorders that we tested, 9 minutes before a simple rule in the median, and it never rings for the earthquake itself. Two days before, it also finds a tsunami of 5 to 7 mm that nobody had to be warned about. In the 30 minutes after an alarm, a few filters side by side then say if it was a wave, a bad reading or a sensor that jumped.

+++

(gp-stream-problem)=
## The problem

In every chapter up to now we had all of the readings on the table before we started. We built a matrix from them, or its inverse, or its spectrum, and then we solved once. If one more reading arrived the next day, we would have to start again.

Some data never stop, and we cannot wait until they do. A warning is worth nothing on the next day. So in this tutorial we need an answer **after every reading**, and the work for the next reading cannot grow with the number of readings that we already have.

### Running example: A tide with a surprise in it

DART is NOAA's network of tsunami recorders in the deep ocean [@gonzalez2005]. Each one is a pressure sensor on the sea floor, which weighs the water above it every 15 seconds. We take station 46411, about 360 km off the coast of northern California in 4,260 m of water, from 1 to 20 March 2011.

On 11 March at 05:46 UTC, a magnitude 9 earthquake broke the sea floor off Japan, 7,500 km away.

::::{figure}
:label: fig-gp-stream-data

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Nineteen days of the height of the sea, with two tides a day and a range of 1.8 metres. The tsunami of 11 March cannot be seen in it. Two closer views show the shaking of the sea floor around 06:18, up to 5.6 cm, and the crest of the tsunami at 15:07, about 18 cm above the tide"
}
:::

The real readings. In the first view the tsunami is there, but the tide hides it.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings, 1 to 20 March 2011 | $N$ | 109,441 | — |
| of these, missing | | 19 | — |
| Time between two readings | $\Delta$ | 15 | s |
| Smallest step of the sensor | | 0.1 | cm |
| Range of the tide in these days | | 1.8 | m |
| Fastest change of the tide | | 38 | cm per hour |
| Shaking, largest distance from the tide | | 5.6 | cm |
| Crest of the tsunami above the tide, at 15:07 UTC | | 18 | cm |

The last two rows use the tide that NOAA took off afterwards, when all of the data were in. We want the tide at the time, when nobody had seen the rest of the day.

Is it plausible that this is the wave from Japan? In water of depth $D_\text{sea}$, a wave that is much longer than the depth travels with

$$
c = \sqrt{g D_\text{sea}}
$$ (gp-stream-eq-speed)

where $g = 9.81$ m/s² is gravity. At the recorder this is $\sqrt{9.81 \cdot 4260} = 204$ m/s, or 736 km per hour. The crest needed 9 hours and 21 minutes for its 7,481 km, which is 222 m/s on average, so the ocean on the way was 5 km deep on average. This is about right for the North Pacific.

Around 35 minutes after the crest had passed the recorder, at 15:42 UTC, the first water came into Crescent City, where it [sank 16 boats and destroyed the docks](https://www.conservation.ca.gov/cgs/pages/tsunami/tohoku.aspx). The coast had been warned hours before, from the earthquake alone. What a recorder in the deep ocean adds is **how large** the wave is, and for this it has to know the tide better than to a centimetre, at that moment, without any reading from later.

So we want three things: a forecast of the tide after every reading, an alarm when the readings don't follow it, and the height of the wave.

:::{dropdown} Code: download the readings

```python
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

FOLDER = "https://www.ngdc.noaa.gov/hazard/data/DART/20110311_honshu"
FILE = "dart46411_20110301to20110320_meter.txt"

# day of the year, date (6 columns), metres of water, tide, difference, pressure
rows = np.loadtxt(f"{FOLDER}/{FILE}", usecols=(0, 7))
# hours since 1 March 2011, 00:00 UTC
# → (N,)
hours = (rows[:, 0] - 60.0) * 24.0
# 9999 marks a reading that is missing
seen = rows[:, 1] < 9000.0
# height above the first reading, in cm, with NaN where there is none
# → (N,)
y = np.where(seen, 100.0 * (rows[:, 1] - rows[0, 1]), np.nan)
print(len(y), (~seen).sum())  # 109441 19
```
:::

(gp-stream-idea)=
## The idea

**ELI5: the ship's log.** You sail through thick fog, a long time before satellites. You don't know where you are, but you have a note: "we are about here, give or take a mile, and we go north at five knots". With this note you can say where you will be in ten minutes, and you are a bit less sure about it. Then a lighthouse shows up for a moment. It is not exactly where you expected it, so you move your position a bit towards what it says, and you write a new note. Now you can throw away the old one. You don't need to remember any of the lighthouses of last week, because everything that they taught you is in the note.

And if a lighthouse shows up in a completely wrong place, you know this at once, since you had written down what to expect.

:::{prf:algorithm} Listen to one reading at a time
:label: gp-stream-alg

**Input:** a model of the sea as a short state, with a rule that moves it by 15 seconds, and the noise of the recorder.

1. Start with a note that knows nothing but the usual size of each part.
2. For every new reading:
   1. Move the note by 15 seconds. This is the forecast ([Step 3](#gp-stream-step-3)).
   2. Compare the forecast with the reading ([Step 4](#gp-stream-step-4)). If there is no reading, go on with the forecast ([Step 6](#gp-stream-step-6)).
   3. If the last few readings are all too high or all too low, ring the alarm ([Step 8](#gp-stream-step-8)).
   4. Correct the note, and forget the reading.
3. After an alarm, go back to the note of ten minutes ago, give the wave two numbers of its own, and go on. From the same note, ask what it was ([Step 10](#gp-stream-step-10)). For the report, go back once over the kept notes ([Step 9](#gp-stream-step-9)).

**Output:** after every reading, the exact posterior given all readings so far, with the same work each time.
:::

(gp-stream-model)=
## The model

:::{prf:assumption} The sea fits in a short state
:label: gp-stream-a1
:enumerator: A1

Let's assume that there is a vector $\vect{z}_k \in \mathbb{R}^{D}$ for the time of reading $k = 1, \dots, N$, which holds everything about the past that matters for the future:

$$
\vect{z}_{k+1} = \mat{A} \vect{z}_k + \vect{q}_k
$$ (gp-stream-eq-move)

$$
\vect{q}_k \sim \mathcal{N}(\vect{0}, \mat{Q})
$$

$$
h_k = \mat{H} \vect{z}_k
$$ (gp-stream-eq-height)

where $h_k$ is the height of the sea in cm, $\mat{H} \in \mathbb{R}^{1 \times D}$ reads it off the {term}`state <State>`, $\mat{A} \in \mathbb{R}^{D \times D}$ moves the state by one step of $\Delta = 15$ s, and $\mat{Q} \in \mathbb{R}^{D \times D}$ is the size of the random kicks on the way. Before the first reading, $\vect{z}_1 \sim \mathcal{N}(\vect{0}, \mat{P}_\infty)$.
:::

:::{aside}
**A1 breaks** when something comes from outside that the state doesn't know about. This is exactly what a tsunami does, and we want to notice it.
:::

This is the chain of [tutorial 4.1](#gp-chain) with one difference: the thing that moves is a vector and not one number. The [walkthrough of the state-space form](#gp-state-space-step-1) shows how to get $\mat{A}$ and $\mat{Q}$ from a kernel. Here we only look at what they mean for a tide. Two notebooks go with this page: [SDE kernels](../notebooks/06_state_space/00_markov_gp_sde_kernels.ipynb) shows every kernel that has a short state and which one to use for which signal, and [daily means and composites](../notebooks/06_state_space/01_markov_gp_window_averages.ipynb) lets the filter read averages.

:::{prf:assumption} The recorder adds its own noise
:label: gp-stream-a2
:enumerator: A2

$$
y_k = h_k + \varepsilon_k
$$ (gp-stream-eq-reading)

$$
\varepsilon_k \sim \mathcal{N}(0, \sigma_n^2)
$$

where $y_k$ is the reading in cm, and the errors $\varepsilon_k$ are independent.
:::

:::{aside}
**A2 breaks** when the sea floor shakes, because then the errors are a lot larger than usual for hours.
:::

(gp-stream-step-1)=
### Step 1: A tide is a few hands that turn

Uses [A1](#gp-stream-a1).

The tide is a sum of waves whose periods we know from the orbits of the Moon and the Sun. What we don't know is how large each one is at this place, and when it is high. You could write one wave as a cosine with an amplitude and a phase, but then the phase is inside of the cosine, and nothing is linear.

There is an easier picture. Imagine the hand of a clock. As it turns, the height of its tip goes up and down like a cosine. If we store the tip of the hand $(a_k, b_k)$ instead of the amplitude and the phase, then a step in time is a small turn:

$$
\begin{bmatrix} a_{k+1} \\ b_{k+1} \end{bmatrix} = \begin{bmatrix} \cos \omega \Delta & -\sin \omega \Delta \\ \sin \omega \Delta & \cos \omega \Delta \end{bmatrix} \begin{bmatrix} a_k \\ b_k \end{bmatrix}
$$ (gp-stream-eq-turn)

where $\omega = 2 \pi / T$ is the frequency of a wave with the period $T$, and $a_k$ is its height. For the largest tide, with $T = 12.42$ hours, the hand turns by 0.12° in 15 seconds. Now it is linear, and the two unknowns are two numbers in the state.

::::{figure}
:label: fig-gp-stream-hands

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "hands",
  "alt": "On the left, two hands of a clock, the second one attached to the tip of the first. On the right, the height of the last tip against time, which gives an uneven tide with two high waters a day"
}
:::

Press Play. The second hand starts at the tip of the first one, so their heights add up. The sizes in this figure are made up.
::::

A sum of processes is a longer state, as in [Step 3 of the walkthrough](#gp-state-space-step-3). We take the six largest tides, with periods of 12.42, 12, 12.66, 23.93, 25.82 and 24.07 hours. There are many more, but in a few weeks of data they look the same as a wave of ours that slowly changes its size. So we let each hand change its length and its angle a bit, with a memory of a few weeks. For this it also has to carry how fast it is changing, so each wave needs four numbers.

(gp-stream-step-2)=
### Step 2: The weather, the level and the ripples

Uses [A1](#gp-stream-a1).

The weather and the currents also move the sea, slowly and by a few centimetres. We don't have a formula for this, so it gets a Matérn-3/2 kernel. Its state is a height $s_k$ and a speed $\dot{s}_k$, and one step is

$$
\begin{bmatrix} s_{k+1} \\ \dot{s}_{k+1} \end{bmatrix} = e^{-\lambda \Delta} \begin{bmatrix} 1 + \lambda \Delta & \Delta \\ -\lambda^2 \Delta & 1 - \lambda \Delta \end{bmatrix} \begin{bmatrix} s_k \\ \dot{s}_k \end{bmatrix} + \vect{q}_k
$$ (gp-stream-eq-slow)

where $\lambda = \sqrt{3} / \tau$ and $\tau$ is the memory. For a very short step this only says that the new height is the old one plus the speed times $\Delta$.

The mean level is not known either (we only know the height above the first reading), and the sensor drifts. So we add a part with the same slow drift as the tides, which is a hand that doesn't turn.

And there is one part that we had forgotten in our first model. The surface of the ocean is full of long, low waves with periods of minutes (infragravity waves), and these reach the bottom. In 4 km of water they are less than a millimetre high, but the recorder sees them, and they last for longer than 15 seconds. So they are not noise in the sense of [A2](#gp-stream-a2). They get a second Matérn-3/2 with a memory of half a minute, and we call them ripples. In total:

| Part | Size | Memory | Numbers in the state |
|:--|--:|--:|--:|
| Six tides | 50 cm each | 24 days | $6 \times 4$ |
| Level and drift of the sensor | 50 cm | 24 days | 2 |
| Weather and currents | $\sigma = 0.22$ cm | $\tau = 37$ minutes | 2 |
| Ripples | $\sigma_r = 0.076$ cm | $\tau_r = 33$ s | 2 |
| **State** | | | $D = 30$ |
| Noise of one reading | $\sigma_n = 0.034$ cm | | |

All of these numbers except the 50 cm are fitted to the first ten days of March ([below](#gp-stream-settings)). They are smaller and faster than we had guessed. Most of what the weather does over days goes into the slow changes of the tides and the level.

:::{dropdown} Code: the sea as a state

```python
import gaussx_infer as gi
from pyrox_ssm import CosineSDE, MaternSDE, ProductSDE, SumSDE

# Shapes: D = 30 numbers in the state, one reading every 15 s
STEP = 15.0 / 3600.0
# M2, S2, N2, K1, O1, P1: the periods of the largest tides, in hours
PERIODS = (12.4206, 12.0, 12.6583, 23.9345, 25.8193, 24.0659)

# sizes in cm, memories in hours, fitted to 1 to 10 March
theta = {"hand": 50.0, "drift": 580.0, "slow": 0.218, "memory": 0.617}
theta |= {"ripple": 0.0763, "ripple_memory": 0.00906, "noise": 0.0341}


# user
# h(t) = Σ_j hand_j(t) + level(t) + slow(t) + ripples(t)
def sea(theta):
    # today (pyrox-ssm)
    # something that changes its size and its phase over a few weeks
    drift = MaternSDE(theta["hand"] ** 2, theta["drift"], order=1)
    # a hand that turns once per period, 4 numbers each
    hands = [ProductSDE(drift, CosineSDE(1.0, 2 * np.pi / p)) for p in PERIODS]
    slow = MaternSDE(theta["slow"] ** 2, theta["memory"], order=1)
    ripples = MaternSDE(theta["ripple"] ** 2, theta["ripple_memory"], order=1)
    return SumSDE((*hands, drift, slow, ripples))


kernel = sea(theta)
# today (gaussx-infer)
# z_{k+1} = A z_k + q_k,  q_k ~ 𝒩(0, Q)
# → (D, D), (D, D)
A, Q = kernel.discretise(jnp.asarray(STEP))
# h_k = H z_k
# → (1, D)
H = kernel.sde_params().H
R = jnp.array([[theta["noise"] ** 2]])
```
:::

(gp-stream-step-3)=
### Step 3: Move the note

Uses [Eq. %s](#gp-stream-eq-move).

The note after reading $k - 1$ is a Gaussian, $\vect{z}_{k-1} \mid y_1, \dots, y_{k-1} \sim \mathcal{N}(\vect{m}_{k-1}, \mat{P}_{k-1})$. If we move a Gaussian with a matrix and add an independent kick, it stays a Gaussian:

$$
\bar{\vect{z}}_k = \mat{A} \vect{m}_{k-1}
$$

$$
\bar{\mat{P}}_k = \mat{A} \mat{P}_{k-1} \mat{A}^\top + \mat{Q}
$$ (gp-stream-eq-predict)

where the bar means "before we have seen reading $k$". The mean only follows the rule. The covariance does two things: the matrix $\mat{A}$ turns the errors around (if we don't know the speed, then soon we don't know the height), and $\mat{Q}$ adds what could have happened in the meantime. So a forecast is always less certain than the note that it comes from.

(gp-stream-step-4)=
### Step 4: Correct it with one reading

Uses [A2](#gp-stream-a2).

Now the reading arrives, and we look at how wrong the forecast was. This is the {term}`innovation <Innovation>`:

$$
v_k = y_k - \mat{H} \bar{\vect{z}}_k
$$ (gp-stream-eq-innovation)

$$
S_k = \mat{H} \bar{\mat{P}}_k \mat{H}^\top + \sigma_n^2
$$

where $S_k$ is the variance that we expect for $v_k$: the one of our forecast plus the one of the recorder. The state and the reading are jointly Gaussian, so this is the usual conditioning of a Gaussian process, but with **one** reading. The matrix that we have to invert is the number $S_k$:

:::{important} One reading, one correction
$$
\vect{g}_k = \frac{1}{S_k} \bar{\mat{P}}_k \mat{H}^\top
$$

$$
\vect{m}_k = \bar{\vect{z}}_k + \vect{g}_k v_k
$$

$$
\mat{P}_k = \bar{\mat{P}}_k - S_k \vect{g}_k \vect{g}_k^\top
$$ (gp-stream-eq-update)

The new note is the forecast, plus a part of the surprise.
:::

The vector $\vect{g}_k \in \mathbb{R}^{D}$ is the {term}`gain <Gain>`. For the height itself, it is the variance of the forecast divided by the variance of the forecast plus the noise. If we are unsure and the recorder is good, it is close to 1 and we believe the reading. If we are already very sure, it is close to 0 and the reading hardly changes anything.

::::{figure}
:label: fig-gp-stream-correct

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "correct",
  "alt": "Three bell curves on one axis: the forecast at zero, the reading at 1.2 cm, and the new note between them, closer to the reading and narrower than both"
}
:::

One correction for the height only. The new note is always narrower than the forecast and the reading, also when they don't agree at all.
::::

But why does a reading of the height also correct the speed, and all of the hands? This is what the other entries of $\vect{g}_k$ do. If the speed was wrong, then the height is wrong now too, and $\bar{\mat{P}}_k$ knows that the two errors belong together. After a few hours the six hands have moved apart, and the filter can say which of them was wrong.

This is all of the {term}`Kalman filter <Kalman filter>` [@kalman1960]. That it gives the same answer as a Gaussian process with the matching kernel was worked out by @hartikainen2010.

(gp-stream-step-5)=
### Step 5: Forget the reading

Uses [A1](#gp-stream-a1) and [A2](#gp-stream-a2).

Nothing in Steps 3 and 4 looks at $y_1, \dots, y_{k-1}$. They are all inside of $\vect{m}_{k-1}$ and $\mat{P}_{k-1}$. And we have not approximated anything, so the note is **exactly** the posterior that we would get from the big matrix with all readings so far.

::::{figure}
:label: fig-gp-stream-stream

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "stream",
  "alt": "Thirty blue readings of a slow wave, a green band that follows them, and an orange fan to the right of the last reading that opens over the next three hours"
}
:::

A small sea with two numbers in its state and made-up readings. Press Play. The orange fan is a new forecast after each reading. Then lose some readings, and watch the green band.
::::

[Tutorial 4.1](#gp-chain) solved the same kind of chain with its precision matrix, also exactly and also with a cost that grows with $N$. So what is new here?

| | The precision, [4.1](#gp-chain) | The state, this page |
|:--|:--|:--|
| What it stores | the whole chain, all $N$ steps | one step |
| When you get an answer | at the end | after every reading |
| One more reading | the last pivot is new, and then a sweep back | one correction |
| A silent day | nothing to add | nothing to correct |
| A part that never gets a kick, such as a pure wave | $\mat{Q}^{-1}$ doesn't exist | no problem, $\mat{Q}$ is only added |
| Sees the future | yes, always | only if you [go back](#gp-stream-step-9) |

The fifth row matters for tides. The blocks of the precision are made of $\mat{Q}^{-1}$, which says how strongly one step is tied to the next one. A perfect wave ties them with infinite strength. Our hands do change a bit, but in 15 seconds this is so little that the computer cannot tell the smallest kicks in $\mat{Q}$ from its own rounding. In the filter this doesn't matter, because the only thing that we divide by is $S_k$, and this one is never smaller than the noise.

:::{dropdown} Code: listen, one minute at a time

```python
# before the first reading: nothing but the prior
# (D,), (D, D)
note = (jnp.zeros(30), kernel.initial_covariance())


# user
# take in a few new readings, starting from the last note
# (B,) → B notes
@jax.jit
def listen(note, y_new, use):
    y_new = jnp.where(use, y_new, 0.0)[:, None]
    # today (gaussx-infer)
    # z̄_k = A m_{k-1},  P̄_k = A P_{k-1} Aᵀ + Q,  then the correction where `use`
    return gi.kalman_filter(A, H, Q, R, y_new, *note, mask=use)


# the readings arrive in packets of one minute
for start in range(0, 240, 4):
    packet = y[start : start + 4]
    out = listen(note, packet, np.isfinite(packet))
    # the last note is all that we keep
    note = (out.filtered_means[-1], out.filtered_covs[-1])
```

The packets can have any size, and the last note is the same. On one hour of made-up readings with a gap, it agrees with the dense formula of chapter 3 to nine digits.
:::

(gp-stream-step-6)=
### Step 6: Silence, and looking ahead

Uses [Eq. %s](#gp-stream-eq-predict).

If a reading is missing we skip Step 4. The forecast becomes the note, with a larger error bar, and that's it. This is also how we look into the future: a forecast for ten minutes from now is 40 missing readings in a row. We don't have to take 40 steps for it, since a kernel gives us $\mat{A}$ and $\mat{Q}$ for any length of time:

$$
\mat{A}(\Delta) = e^{\mat{F} \Delta}
$$

$$
\mat{Q}(\Delta) = \mat{P}_\infty - \mat{A}(\Delta) \mat{P}_\infty \mat{A}(\Delta)^\top
$$ (gp-stream-eq-any)

where $\mat{F} \in \mathbb{R}^{D \times D}$ is the [drift matrix of the SDE](#gp-state-space-eq-sde). So the readings don't have to be evenly spaced either.

:::{dropdown} Code: look ahead

```python
# user
# the height `lead` hours from now, and its error bar
# (D,), (D, D) → (), ()
def ahead(note, lead):
    m, P = note
    # today (gaussx-infer)
    A_lead, Q_lead = kernel.discretise(jnp.asarray(lead))
    # P̄ = A P Aᵀ + Q
    P_lead = A_lead @ P @ A_lead.T + Q_lead
    return (H @ A_lead @ m)[0], jnp.sqrt((H @ P_lead @ H.T)[0, 0])


height, error_bar = ahead(note, 10 / 60)
```
:::

(gp-stream-step-7)=
### Step 7: How sure it gets, before it has seen anything

Uses [Eq. %s](#gp-stream-eq-update).

Look again at the equations for $\bar{\mat{P}}_k$, $S_k$, $\vect{g}_k$ and $\mat{P}_k$. There is no $y$ in them. The error bars only depend on **when** we measure and not on **what** we measure, so we can work out how good our recorder will be before we drop it into the ocean.

::::{figure}
:label: fig-gp-stream-settle

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "settle",
  "alt": "Error bar of the forecast against the time since the start, both on logarithmic axes. All three curves fall and then become flat: 10 minutes ahead at 0.12 cm, 1 hour ahead at 0.48 cm and 6 hours ahead at 3.5 cm"
}
:::

Drag along the time axis. These are the error bars of the tide, without the ripples. Apart from the settings, no reading was used for this figure.
::::

For the next ten minutes, one hour of listening is enough (0.17 cm, and it never gets much better than 0.12 cm). For six hours ahead the filter has to know the tides, and it needs two days to tell them apart. After about five days nothing changes any more. Each new reading then teaches us as much as we forget in 15 seconds, and this is called the {term}`steady state <Steady state>`.

From there on $\vect{g}_k$ is always the same vector $\vect{g}$, so we can compute it once and keep it [@solin2018]. What is left for each reading is

$$
\vect{m}_k = \mat{A} \vect{m}_{k-1} + \vect{g} (y_k - \mat{H} \mat{A} \vect{m}_{k-1})
$$ (gp-stream-eq-steady)

which would fit on the small computer inside of a recorder. In gaussx this is `infinite_horizon_filter`. It only works as long as no reading is missing, because after a gap we are less sure and the gain has to go up again.

In the steady state, 17 % of each surprise goes into the tide. So the filter averages over about the last 6 readings, or 90 seconds. Keep this in mind for the next steps: whatever lasts for much longer than that, the filter will start to believe.

(gp-stream-step-8)=
### Step 8: Ring when it is wrong

Uses [Eq. %s](#gp-stream-eq-innovation).

If the model is right, then the innovations divided by their error bars,

$$
e_k = \frac{v_k}{\sqrt{S_k}}
$$ (gp-stream-eq-surprise)

are independent draws from $\mathcal{N}(0, 1)$. This is a strong statement. All of the tide is gone, and what remains should look like static on the radio. It is also how we found the ripples: without them, one surprise looks a lot like the next one (a correlation of 0.57, even with the best settings), and with them this is gone (0.01). So a tsunami no longer has to be found in a tide of 1.8 m. We only have to find it in noise with a known size.

One large $e_k$ is not enough though, because there are two very different ways to be wrong on this day. When the sea floor shakes, the readings jump up and down around the forecast. When a wave comes in, they are all too high for several minutes, and then all too low. So we look at the last $M = 20$ readings (5 minutes) and ask two questions. Is their sum too large, and do they all point to the same side?

$$
r_k = \frac{1}{\sqrt{M}} \left| \sum_{j=k-M+1}^{k} e_j \right|
$$ (gp-stream-eq-large)

$$
c_k = \frac{\left| \sum_j e_j \right|}{\sqrt{M \sum_j e_j^2}}
$$ (gp-stream-eq-sided)

where both sums in $c_k$ run over the same $M$ readings. The first one is again $|\mathcal{N}(0, 1)|$ if nothing happens. The second one is always between 0 and 1, by the Cauchy-Schwarz inequality. It is 1 if all surprises are the same, and around $1 / \sqrt{M} = 0.22$ if they are random, **no matter how large they are**. We ring if $r_k > 5$ and $c_k > 0.7$.

How often would we ring for nothing? The probability that $r_k > 5$ is $5.7 \times 10^{-7}$, and there are 5,760 readings in a day, so we expect at most about one false alarm in 300 days from the first question alone. This is only true if the model is right, so [we test it on quiet days](#gp-stream-result).

::::{figure}
:label: fig-gp-stream-surprise

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "surprise",
  "alt": "Surprises of single readings on top, and below how one-sided they were in the last five minutes. During the shaking they reach 150 error bars, but on both sides, and the one-sidedness stays below 0.15. When the wave arrives they are on one side and cross the dashed line at 0.7 at 14:57"
}
:::

The real surprises of 11 March. Switch between the shaking and the wave.
::::

The recorders in the ocean do this with [a simpler rule](https://www.ndbc.noaa.gov/dart/algorithm.shtml), by Harold Mofjeld at NOAA. They continue the last three hours with a cubic curve, and if a reading is more than 3 cm away from it, they start to report. It needs no model and hardly any memory. But 3 cm is a fixed number, and the shaking of 5.6 cm is above it too.

The same $v_k$ and $S_k$ also give the score of the settings, as [a sum over the readings](#gp-state-space-eq-score):

$$
\log p(y_1, \dots, y_N; \gvect{\theta}) = -\frac{1}{2} \sum_{k=1}^{N} \left( e_k^2 + \log 2 \pi S_k \right)
$$ (gp-stream-eq-score)

where $\gvect{\theta}$ holds the sizes, the memories and the noise. With this score we have fitted the settings. How to train with gradients is in [6.2](../notebooks/06_state_space/02_markov_gp_training.ipynb).

:::{dropdown} Code: the surprises and the alarm

```python
M = 20  # readings to look back, 5 minutes


# user
# e_k = (y_k − H z̄_k) / √S_k
# (B,), (B, D), (B, D, D) → (B,)
def surprises(y_new, out):
    guess = out.predicted_means @ H[0]
    S = jnp.einsum("d, bde, e -> b", H[0], out.predicted_covs, H[0]) + R[0, 0]
    # a missing reading is no surprise
    return jnp.nan_to_num((y_new - guess) / jnp.sqrt(S))


# user
# how large: |Σ e| / √M.  how one-sided: |Σ e| / √(M Σ e²)
# (M,) → bool
def alarm(last, size=5.0, sided=0.7):
    total = jnp.abs(last.sum())
    large = total / jnp.sqrt(M) > size
    one_sided = total / jnp.sqrt(M * (last**2).sum()) > sided
    return large & one_sided
```
:::

(gp-stream-step-9)=
### Step 9: Give the wave its own numbers

Uses [A1](#gp-stream-a1) and [Step 2](#gp-stream-step-2).

After the alarm we want the height of the wave, which is the reading minus the tide. But we know from [Step 7](#gp-stream-step-7) that the filter believes whatever lasts for longer than a few minutes. If we go on as before, the wave ends up in the tide. Of the 18 cm at the first crest, only 3 cm are left.

We could stop listening. We treat all readings as missing, so the filter only forecasts the tide, and the wave is what we see on top of it. This is fine for the first crest, but then nobody corrects the tide any more, and the error bar goes from 0.12 cm to 3.5 cm after six hours. And when do we start again? The sea is not quiet for days, and a filter that starts to listen in the middle of the later waves believes these.

The problem is that the wave has no place in the note, so it has to go somewhere else. The solution is the same as for the ripples: we make the state longer. After an alarm we add a third Matérn-3/2 with two numbers for the tsunami, with a size of 4.6 cm and a memory of 4 minutes. A sum in the kernel is only a longer state, so nothing else changes, and we go on listening. Each surprise is now split between the tide and the wave, in proportion to how much we expect from each of them. The two extra numbers can go away again after a few days.

There is one more detail. The alarm needs a few minutes of the wave before it rings, and in these minutes the filter has already believed some of it. So we also keep the notes of the last ten minutes (40 of them), and when the alarm rings we take the oldest one and start from there.

Later, when we write the report, we know something that we didn't know at the time, namely where the tide went. To use this we go back once over the kept notes, from the last one to the first [@rauch1965]:

$$
\mat{J}_k = \mat{P}_k \mat{A}^\top \bar{\mat{P}}_{k+1}^{-1}
$$

$$
\hat{\vect{m}}_k = \vect{m}_k + \mat{J}_k (\hat{\vect{m}}_{k+1} - \bar{\vect{z}}_{k+1})
$$

$$
\hat{\mat{P}}_k = \mat{P}_k + \mat{J}_k (\hat{\mat{P}}_{k+1} - \bar{\mat{P}}_{k+1}) \mat{J}_k^\top
$$ (gp-stream-eq-back)

where the hat means "given **all** readings", and at the last step it is the same as the note. In words: we forecast the next step at the time, and now we know better what it was. A part $\mat{J}_k \in \mathbb{R}^{D \times D}$ of this difference belongs to the step before. This is the {term}`smoother <Smoother>`, and it does the same job as the way back in [Step 6 of tutorial 4.1](#gp-chain-step-6).

::::{figure}
:label: fig-gp-stream-under

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "under",
  "alt": "What is left of the readings after the tide is taken off, for twelve hours. If the filter keeps listening, the first crest is 3 cm instead of 18 cm. If it stops, or if the wave has its own part, the crest is 19 cm and the later waves follow NOAA's version. The error band of the tide grows to 9 cm if it stops, and to 3 cm with the wave's own part"
}
:::

The real readings of 11 March without the tide, for four versions of the tide. The grey line behind them is NOAA's version, which was made afterwards.
::::

So the filter is for the alarm, and the smoother is for the report. For the way back we do have to keep the notes, but only those since the older note. Everything before it is still in this one note.

:::{dropdown} Code: the tide under the wave

```python
# reads the tide off the longer state: all but the ripples and the wave
# → (32,)
TIDE = jnp.concatenate([H[0, :28], jnp.zeros(4)])


# user
# the tide under a wave, from a note that is ten minutes older than the alarm
# (30,), (30, 30), (B,) → (B,), (B,)
def tide_under(note, y_part):
    m, P = note
    # today (pyrox-ssm)
    # two more numbers: a wave of about 5 cm that forgets itself in a few minutes
    wave = MaternSDE(4.58**2, 0.069, order=1)
    A2, Q2 = SumSDE((kernel, wave)).discretise(jnp.asarray(STEP))
    H2 = jnp.append(H, jnp.array([[1.0, 0.0]]), axis=1)
    m2 = jnp.append(m, jnp.zeros(2))
    P2 = jax.scipy.linalg.block_diag(P, wave.initial_covariance())
    use = np.isfinite(y_part)
    y_new = jnp.where(use, y_part, 0.0)[:, None]
    # today (gaussx-infer)
    out = gi.kalman_filter(A2, H2, Q2, R, y_new, m2, P2, mask=use)
    # m̂_k = m_k + J_k (m̂_{k+1} − A m_k), from the last note to the first
    m, P = gi.rts_smoother(out, A2)
    return m @ TIDE, jnp.sqrt(jnp.einsum("d, bde, e -> b", TIDE, P, TIDE))
```
:::

(gp-stream-step-10)=
### Step 10: Ask what it was

Uses [A1](#gp-stream-a1), [A2](#gp-stream-a2) and [Step 9](#gp-stream-step-9).

The alarm says that something doesn't fit, but not what it is. In Step 9 we simply believed that it was a wave. It could also be one bad reading, or a sensor that jumped by a centimetre and stays there, and then nobody has to be warned. At the first strange reading you cannot tell these apart. But you can a few minutes later, since they go on in different ways: a bad reading is over at once, a jump stays, and a wave goes up and comes down again.

So we don't decide yet. We let a few filters run side by side, and each one believes in a different story. Every story makes a forecast for the next reading, and the one with the best forecasts wins. We have to write the stories down before, and here they are:

| Story | What is different | How it goes on |
|:--|:--|:--|
| Nothing happens | nothing | any of the others can start at any reading |
| A bad reading | the noise is 4.6 cm for one reading | back to normal |
| The sensor jumps | the level gets kicks, 4.6 cm in total in a typical jump | after 1 to 8 readings the level is quiet again |
| A wave | the two numbers of the wave get their kicks | it stays |

A story also needs a start, and we don't know when it began. So for every reading, each filter that we have splits into one child for every way to go on. For the child of filter $i$ that goes on with story $j$, we have

$$
w^{(i,j)}_k = w^{(i)}_{k-1} + \log p_{ij} - \frac{1}{2} \left( \frac{v_k^2}{S_k} + \log 2 \pi S_k \right)
$$ (gp-stream-eq-weight)

where $w$ is the logarithm of its weight, $p_{ij}$ is the probability to go from the story of filter $i$ to story $j$ in one step, and $v_k$ and $S_k$ are the innovation of this child and its variance. The last term is the score of one reading from [Eq. %s](#gp-stream-eq-score). So a story is not only punished when it is wrong, but also when it is vague. The wave can explain almost everything, and this is why it doesn't win on a day when nothing happens.

After 160 readings there are already about 1,600 ways through our four stories, since each one can start at any reading and a jump can have eight lengths. If the stories could also follow each other, the number would explode. But almost all of the ways are hopeless, so after every reading we keep the 64 children with the largest weights and forget the others [@duranmartin2025]. (With 200 we get the same answers.) The probability of a story is the sum of the weights of its filters, divided by the sum of all of them.

::::{figure}
:label: fig-gp-stream-named

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "named",
  "alt": "Above, the height of the sea without the tide from ten minutes before an alarm to 30 minutes after it. Below, the chance of each of the four stories after every reading. For the large wave of 11 March the wave is at 100 percent when the alarm rings. For a sensor that jumps by 1.8 cm, the jump is. For a wave of 6 mm, the wave leads for 20 minutes, and then the jump wins, which is wrong"
}
:::

Three real alarms. Drag along the time axis to see what the filters believed at that moment.
::::

One detail matters more than all of the others. In our first version a jump could take as long as it wanted. Then three of the waves of 11 March, the ones that are the hardest to forecast, were called a jump, because a level that gets kicked again and again can follow anything. A story has to say what **cannot** happen. So a jump is over after 8 readings (2 minutes).

:::{dropdown} Code: a few stories side by side

```python
J = 13  # 0 nothing, 1 bad reading, 2 after it, 3 to 10 the jump, 11 after it, 12 a wave
LEVEL = 24  # where the height of the level is in the state

wave = MaternSDE(4.58**2, 0.069, order=1)
A2, Q2 = SumSDE((kernel, wave)).discretise(jnp.asarray(STEP))
H2 = jnp.append(H, jnp.array([[1.0, 0.0]]), axis=1)


# user
# L with L Lᵀ = C, also if C has rows of zeros
def root(C):
    values, vectors = jnp.linalg.eigh(C)
    return vectors * jnp.sqrt(jnp.maximum(values, 0.0))


# the state always has room for the wave, but only the last story kicks it
calm = Q2.at[-2:].set(0.0).at[:, -2:].set(0.0)
# 4.58 cm, spread over 4 readings in a typical jump
moving = calm.at[LEVEL, LEVEL].add(4.58**2 / 4)
# → (J, D, D)
kicks = jnp.stack([root(calm)] * 3 + [root(moving)] * 8 + [root(calm), root(Q2)])
# → (J, 1, 1)
noise = jnp.sqrt(jnp.full(J, R[0, 0]).at[1].add(4.58**2)).reshape(J, 1, 1)

# from the story in the row to the story in the column
turn = np.zeros((J, J))
turn[0, [0, 1, 3, 12]] = 0.97, 0.01, 0.01, 0.01
turn[[1, 2, 11, 12], [2, 2, 11, 12]] = 1.0
for stage in range(3, 10):
    turn[stage, [stage + 1, 11]] = 0.75, 0.25
turn[10, 11] = 1.0

rule = jnp.stack([A2] * J)
# today (gaussx-infer)
# entering a story does the same as staying in it, so the parts come twice
stories = gi.FilterBankModes(
    rule, kicks, noise, rule, jnp.zeros((J, 32)), kicks, jnp.log(turn)
)


# user
# the probability of each story after every reading, from the older note
# (30,), (30, 30), (B,) → (B, 4): nothing, bad reading, jump, wave
@jax.jit
def name_it(note, y_part):
    m, P = note
    m2 = jnp.append(m, jnp.zeros(2))
    L2 = jax.scipy.linalg.block_diag(root(P), jnp.zeros((2, 2)))

    def step(bank, y_new):
        use = jnp.isfinite(y_new)
        # today (gaussx-infer)
        # w = w + log p_ij + log 𝒩(v; 0, S) for all children, then the best 64
        bank = gi.filter_bank_step(bank, stories, H2, y_new[None], mask=use)
        _, _, p = gi.filter_bank_moments(bank, num_modes=J)
        return bank, jnp.stack([p[0], p[1:3].sum(), p[3:12].sum(), p[12]])

    # everything starts with "nothing happens"
    start = jnp.log(jnp.eye(J)[0])
    bank = gi.filter_bank_init(m2, L2, start, size=64)
    return jax.lax.scan(step, bank, y_part)[1]
```

This needs `filter_bank_step`, which is in gaussx-infer from 0.11.4 on. One reading takes about 20 ms on one core here (64 filters with 13 children each), and the next one comes after 15 seconds.
:::

(gp-stream-result)=
## What we get

(gp-stream-settings)=
### The settings

The first ten days of March are for the settings. We fit them at our recorder, 46411, with the score of [Eq. %s](#gp-stream-eq-score) and 57,600 readings. The other 18 recorders are never used for a fit.

| Setting | Symbol | First guess | Without ripples | Best value | Unit |
|:--|:--|--:|--:|--:|:--|
| Size of the weather and currents | $\sigma$ | 3 | 0.19 | 0.22 ± 0.02 | cm |
| Memory of the same | $\tau$ | 360 | 14 | 37 ± 3 | min |
| How fast the tides may change | | 60 | 21 | 24 ± 3 | days |
| Size of the ripples | $\sigma_r$ | 0.1 | — | 0.0763 ± 0.0005 | cm |
| Memory of the ripples | $\tau_r$ | 72 | — | 32.6 ± 0.4 | s |
| Noise of one reading | $\sigma_n$ | 0.1 | 0.070 | 0.0341 ± 0.0002 | cm |
| Score, more is better | | | 63,733 | 76,997 | nats |
| Correlation of a surprise with the next one | | | 0.57 | 0.01 | — |

The ripples are the best thing that we could add, since they are worth 13,000 nats. The noise that is left is very small. The sensor counts in steps of 0.1 cm, and rounding to these steps alone already makes an error of $0.1 / \sqrt{12} = 0.029$ cm.

The two numbers of the wave (4.6 cm and 4 minutes) are fitted to the 12 hours after the alarm of 11 March, at the same recorder.

### Quiet days

We compare the filter with two others that could run at sea. The tide table uses the same six waves with a fixed size, fitted again each midnight to all readings so far. The cubic curve is the rule by Mofjeld from [Step 8](#gp-stream-step-8). The test is every reading from 6 to 10 March at each of the 19 recorders, and the table shows the recorder in the middle (the median).

| Typical error of the forecast | Tide table | Cubic curve | Filter | Filter, inside two error bars |
|:--|--:|--:|--:|--:|
| 10 minutes ahead | 2.2 cm | 0.34 cm | **0.15 cm** | 94 % |
| 1 hour ahead | 2.2 cm | 3.1 cm | **0.58 cm** | 91 % |
| 3 hours ahead | 2.2 cm | 37 cm | **1.8 cm** | 91 % |
| 6 hours ahead | **2.2 cm** | 256 cm | 3.3 cm | 96 % |

For the next minutes and hours the filter is the best one by far. But for six hours ahead you should use the tide table. Our filter lets the tides change within a few weeks, so it listens a lot to the last day, and that costs it the long view.

It should be inside two error bars in 95 % of the cases. At our own recorder it is 96 % one hour ahead, but at the worst of the others it is only 80 %. Each place has its own ripples and its own weather, so a real network would fit the settings for each recorder.

### Two earthquakes

Now we let all three run from 2 March until the wave has passed, and count how often they ring. For the tide table we use the same 3 cm as for the cubic curve, and it starts on 6 March. A method that is already ringing in the hour before the shaking or the wave has not found it, and this is why the tide table finds so few. It is often wrong by 3 cm all day.

| Recorders that ring, out of 19 | Tide table | Cubic curve | Filter |
|:--|--:|--:|--:|
| For the shaking of 11 March | 6 | 13 | **0** |
| For the tsunami of 11 March | 8 | 19 | 19 |
| For the tsunami of 9 March | 1 | 0 | **6** |
| For nothing, all recorders together | 103 times in 100 days | **0 times** in 175 days | 3 times in 175 days |
| Time of the first ring at our recorder | — | 14:59:00 | **14:57:30** |
| Error of the first crest, median | 1.5 cm | 7.7 cm | **0.4 cm** |

**The shaking.** The two questions of [Step 8](#gp-stream-step-8) work at every recorder. The surprises reach 150 error bars, but they are never one-sided. (For NOAA it may be welcome that the shaking starts a report. But from the ring alone you cannot tell the two apart.)

**The wave.** The filter rings before the cubic curve at 17 of the 19 recorders, by 9 minutes in the median. At the other two, where the wave starts steeply, it is later by 30 and 60 seconds, because the sum over 20 readings needs some time. For the crest we compare with NOAA's version, where the tide was taken off afterwards. The cubic curve is not made for this, as its last ten minutes already contain the wave.

**The other tsunami.** At first we thought that these six were false alarms. They all came on 9 March, between 6:00 and 20:00 UTC. But at 02:45 UTC on this day there was [an earthquake of magnitude 7.3](https://www.tsunami.gov/previous.events/?p=03-09-11), only 40 km from the later one. The wave of 11 March gives us the travel time from there to each recorder, and all six alarms come between 16 and 38 minutes after this time. (A small wave has to come closer to its crest before we notice it.) The wave was 5 to 7 mm high, in water that is 2,700 to 5,500 m deep. Nobody at a beach far away would have noticed it, and a fixed limit of 3 cm cannot see it.

::::{figure}
:label: fig-gp-stream-stations

:::{anywidget} figures/stream.mjs
:css: figures/start.css

{
  "figure": "stations",
  "alt": "Hours until the alarm against the distance from the earthquake, for 19 recorders between 2,700 and 14,800 km. All of them lie close to a line of 215 metres per second. On 9 March six recorders ring, slightly above the same line. Below, the height without the tide around the alarm at one recorder"
}
:::

Every dot is one recorder and one alarm of the filter. Tap a dot to see the wave there, and then switch to 9 March (the empty circles are the alarms of 11 March).
::::

**For nothing.** Three alarms of the filter are left. In two of them the reading really jumps, by 1.2 and 1.7 cm within half a minute, and it doesn't come back. This is a fault of the sensor and not of the sea. We don't know what the third one is.

Without the ripples in the model there are 7 of them, and 3 recorders ring for the shaking or in the hours after it, before the wave can be there. (But it also finds the wave of 9 March at 8 recorders and not at 6, since it is more nervous in general.)

(gp-stream-named)=
### What was it?

For all 28 alarms of the filter, we ask 30 minutes later what it was. We only take an answer with a probability of 99 % or more.

| Alarm of the filter | A wave | A jump | Not sure |
|:--|--:|--:|--:|
| Tsunami of 11 March, 19 recorders | **19** | 0 | 0 |
| Tsunami of 9 March, 6 recorders | **1** | 4 | 1 |
| The reading really jumps, 2 recorders | 0 | **2** | 0 |
| We don't know, 1 recorder | 0 | 0 | 1 |

All of the large waves and both of the faults are right. For 11 of the 19 waves, the answer is already there when the alarm rings, and the last one needs 10 minutes.

But look at the second row. Four of the six small waves are called a jump, and the filters are more than 99.9 % sure of it. We told them that a wave is about 4.6 cm high, and these are 5 to 7 mm. What remains after half an hour is a level that is a few millimetres off, and for this a small jump is the better story. So don't read this number as "it is a jump". It says that among our four stories the jump is the best one, and none of the four was "a very small wave".

Two real jumps are not a test, so we also added some to quiet readings. For jumps of 1, 2, 4 and 8 cm that take one minute, 146 of 152 are found, and the other six are called a wave. If a jump takes three minutes, which is longer than our story allows, it is still found in 104 of 114 cases up to 4 cm. But at 8 cm all 38 are called a wave.

It also helps the tide. After a jump, the ordinary filter needs a long time to understand that the level is a different one, and until then it bends the tides. In the three hours after the answer, its typical error one hour ahead is 1.6 cm if the jump was 4 cm (median). If we go on from the note of the 64 filters, it is 0.55 cm, which is what we have on a quiet day.

### The hours after

How far is our wave from NOAA's version, later on the same day? The table shows the median of the 19 recorders.

| | Hours 0 to 3 | 3 to 6 | 6 to 9 | 9 to 12 |
|:--|--:|--:|--:|--:|
| Keep listening | 4.2 cm | 2.7 cm | 2.1 cm | 2.0 cm |
| Stop listening | 0.8 cm | 2.2 cm | 2.3 cm | 1.9 cm |
| Give the wave its own part | 0.7 cm | 1.2 cm | 0.9 cm | 0.6 cm |
| The same, and look back later | **0.5 cm** | **1.0 cm** | **0.8 cm** | 0.6 cm |

For the first crest it doesn't matter whether we stop or give the wave its own part. After three hours it does. NOAA's version is not the truth either, so we cannot say how much of the last 0.6 cm is ours.

:::{note} What this doesn't show
This is one large tsunami and one small one, from the same place. The two limits of the alarm (5 and 0.7) were chosen before we had seen the results, and we have not tuned them. The number of false alarms comes from one month in spring, without a large storm, and we left out one recorder (46407), because most of its readings before 9 March are missing. The rule that a jump ends after 8 readings is the one thing that we changed after we had seen the 28 alarms, and the jumps that we added were drawn after this change.
:::

(gp-stream-cost)=
## What it costs

| | Dense covariance | Precision, blocks | State, this page |
|:--|--:|--:|--:|
| Work for one more reading | grows with $N^2$ | a sweep back over $N$ | always the same |
| Numbers that we keep, 19 days | $1.2 \times 10^{10}$ | $2.0 \times 10^8$ | 930 |
| Memory for these | 96 GB | 1.6 GB | 7.4 kB |
| Time for one reading | — | — | 18 µs |
| the same, in the steady state | — | — | 6 µs |
| Time for all 19 days | — | — | 2.0 s |

The memory is counted with 8 bytes per number: $N^2$ for the dense matrix, two blocks of $30 \times 30$ per step for the precision, and $30 + 30^2$ for one note. After 19 years, the note is still 7.4 kB. The times are for our filter in NumPy, on one core. A reading comes every 15 seconds, so one core could listen to almost a million recorders. We did not run the other two on all 19 days.

The cost of the filter is in the state. One step multiplies matrices of $D \times D$, so it grows with $D^3$, and a state of a few hundred numbers is already slow. This is what limits this form on a map, which is the subject of [6.3](#gp-coast).

(gp-stream-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-stream-a1), a short state | the kernel has no short state, such as a squared exponential | a Matérn that is close to it ([the walkthrough](#gp-state-space-a3)) |
| [A1](#gp-stream-a1), the rule is linear | the state moves by a nonlinear model | [a nonlinear filter](../notebooks/ssm/ssm_nonlinear.ipynb) |
| [A1](#gp-stream-a1), known settings | the sea changes its habits, for example in a storm | fit again on the last weeks, or keep a few filters with different settings, as in [Step 10](#gp-stream-step-10), and trust the one with the best score |
| [A2](#gp-stream-a2), the noise is always the same | the sea floor shakes | a noise that follows the last few minutes, or [a likelihood with heavy tails](#gp-state-space-sites) |

There is also a danger that comes from the computer. In [Eq. %s](#gp-stream-eq-update) we take something away from $\bar{\mat{P}}_k$ more than a hundred thousand times. Our state starts with a variance of 2,500 cm² for each hand, and ends with an error bar of less than a millimetre for the height. In 32-bit numbers this would not survive, and the variance can become negative. So use 64-bit numbers, or carry the square root of $\mat{P}_k$ instead (`sqrt_kalman_update` in gaussx).

(gp-stream-which)=
## Which one to use

| Your data | Use |
|:--|:--|
| One series, and readings keep coming in | this page |
| One series that is finished, with gaps or several instruments | [the precision of a chain](#gp-chain), or this page with the way back |
| One long, finished series, and you want the settings with their uncertainty | [the walkthrough of the state-space form](#gp-state-space) |
| A finished series without gaps on an even grid | [the FFT](#gp-fft) |
| Many series at once | [many sites](../notebooks/06_state_space/03_ssm_hierarchical_sites.ipynb), or [6.3](#gp-coast) for a map |

(gp-stream-end)=
## What to take away

A Gaussian process with a short state doesn't need its data. It needs a note, a rule that moves the note, and one correction for each reading. In exchange we get an answer at any time, and the work for a reading is the same in the first minute and after ten years.

The forecast that comes before each correction is more than a step on the way. It says what should happen next and how sure we are, so it also tells us when something happens that is not in the model. For this, everything that we expect needs a place in the state. The ripples had none at first, and the alarm became nervous. The tsunami had none either, and the filter took it for the tide. And if we don't know what comes next, we can write down a few stories, let the forecasts decide between them, and remember that the best of our stories can still be wrong.

::::{dropdown} Words and symbols on this page

:::{glossary}
Gain
: How much of a surprise goes into the state, $\vect{g}_k = \bar{\mat{P}}_k \mat{H}^\top / S_k$. It is close to 1 for a good reading and a poor forecast, and close to 0 the other way around.

Steady state
: The point from which on the error bars of a filter don't change any more, because each reading teaches as much as one time step forgets.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $k$, $N$, $\Delta$ | reading, number of readings, time between two of them | — | —, —, s |
| $D_\text{sea}$, $g$, $c$ | depth of the sea, gravity, speed of the wave | $\mathbb{R}$ | m, m/s², m/s |
| $\vect{z}_k$, $D$ | state, and its length (30) | $\mathbb{R}^{D}$ | mixed |
| $\mat{A}$, $\mat{Q}$, $\mat{F}$ | the rule for one step, the size of its kicks, and the drift matrix they come from | $\mathbb{R}^{D \times D}$ | mixed |
| $\mat{P}_\infty$ | covariance of the state before any reading | $\mathbb{R}^{D \times D}$ | mixed |
| $h_k$, $\mat{H}$ | height of the sea, and what reads it off the state | $\mathbb{R}$, $\mathbb{R}^{1 \times D}$ | cm, — |
| $y_k$, $\sigma_n$ | reading, and its noise | $\mathbb{R}$ | cm |
| $a_k$, $b_k$, $\omega$, $T$ | tip of a hand, its frequency and its period | $\mathbb{R}$ | cm, cm, rad per hour, hours |
| $s_k$, $\dot{s}_k$ | slow part, and its speed | $\mathbb{R}$ | cm, cm per hour |
| $\sigma$, $\tau$, $\lambda$ | size and memory of the slow part, and $\sqrt{3} / \tau$ | $\mathbb{R}$ | cm, hours, 1/hour |
| $\sigma_r$, $\tau_r$ | size and memory of the ripples | $\mathbb{R}$ | cm, hours |
| $\bar{\vect{z}}_k$, $\bar{\mat{P}}_k$ | forecast of the state, before reading $k$ | $\mathbb{R}^{D}$, $\mathbb{R}^{D \times D}$ | mixed |
| $\vect{m}_k$, $\mat{P}_k$ | note, after reading $k$ | $\mathbb{R}^{D}$, $\mathbb{R}^{D \times D}$ | mixed |
| $v_k$, $S_k$, $\vect{g}_k$ | innovation, its variance, and the gain | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{D}$ | cm, cm², mixed |
| $e_k$, $M$, $r_k$, $c_k$ | surprise in error bars, how many we look at, how large and how one-sided they are | $\mathbb{R}$ | — |
| $w^{(i)}_k$, $p_{ij}$ | logarithm of the weight of filter $i$, and the probability to go from its story to story $j$ | $\mathbb{R}$ | — |
| $\mat{J}_k$, $\hat{\vect{m}}_k$, $\hat{\mat{P}}_k$ | share that goes back one step, and the note given all readings | $\mathbb{R}^{D \times D}$, $\mathbb{R}^{D}$, $\mathbb{R}^{D \times D}$ | mixed |
::::
