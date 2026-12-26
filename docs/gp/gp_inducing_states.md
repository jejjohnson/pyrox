---
title: "10.6 · Sparse Markov GPs: a few states for a long record"
subtitle: "Gaussian processes · an approximate posterior"
short_title: "10.6 Sparse Markov GPs"
description: "A seismometer on an island hears the waves of the ocean, once a second for a year. We summarise half a million noisy minutes in one small state every two hours, and use it to say how high the waves were while a buoy was silent. On the way we see why the height of the curve is not enough and its speed is needed too, how the spacing decides the error, and when the plain Kalman filter is the better choice."
label: "gp-inducing-states"
date: "2026-12-26"
keywords: ["Gaussian processes", "inducing points", "state space", "Kalman filter", "variational inference", "Markov", "microseisms", "wave height", "seismometer", "pyrox-ssm"]
---

+++ {"part": "abstract"}

In time, a Kalman filter is already linear in the number of readings. So why would we want inducing points there? In this tutorial we answer this with a record of 496,100 noisy minutes from a seismometer. We keep the state of the Markov GP (its height and its speed) at a few times, and every reading only talks to the two states around it. The half a million readings become 4,381 small states, and the bound tells us what this costs: 32 nats in 60 days with a state every two hours, and an eighth of it with one every hour. If the noise is Gaussian, then the filter over every minute is exact and just as fast, and we should use it. The states are worth it when the noise is not Gaussian, when the readings are many and the signal is slow, or when we want to keep something small. At the end the ground tells us how high the waves were in nine days of December 2021 in which the buoy said nothing.

+++

(gp-inducing-states-problem)=
## The problem

In [10.1](#gp-fitc-vfe) we wrote down what a field does at $M$ places instead of at all $N$ readings, and a bound told us how much is lost. This works for any kernel, but it has a price that grows with $M^3$. For a map of a few hundred kilometres this is fine. But time is different, because a record gets longer and longer. A year needs twelve times more inducing points than a month, and then $M^3$ is 1,728 times larger.

On the other hand, time has something that a map doesn't have. There is a before and an after. In [6.1](#gp-stream) a filter used this to read a record of any length with a short state. Can we have both, a short summary **and** the price of a filter?

### Running example: How high were the waves while the buoy was silent?

Ocean waves shake the ground. When two trains of waves meet, they push on the sea floor with twice their frequency [@longuethiggins1950], and a seismometer on land hears it as a hum that never stops. People have used this to estimate the height of the waves from land [@bromirski1999], also for years before there was any buoy.

Santa Barbara Island is a small rock 60 km off the coast of California. A seismometer there writes one number per second. We cut the year 2021 into minutes, and for every minute we take the power between 0.25 and 0.35 Hz, which belongs to waves with a period of 6 to 8 s. About 30 km to the north is NOAA's buoy 46025, which measures the height of the waves every hour. But from the 6th to the 15th of December it said nothing.

:::::{figure}
:label: fig-gp-inducing-states-data

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "The hum of the ground over the year 2021 on top, and the height of the waves at the buoy below. Both go up and down together, and both are higher in winter. The buoy has two holes, one in March and one in December. A second button shows one day with 1,440 scattered minutes and a smooth curve through them"
}
::::

The real readings. Switch to one day to see how noisy a single minute is, and how many there are.
:::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Minutes in the year | | 525,600 | — |
| of these, with a reading | $N$ | 496,100 | — |
| Spread of the hum in the year, logarithm of the power | | 1.2 | — |
| Spread of one minute around it | | 0.54 | — |
| Table of the kernel, if we stored it | $8 N^2$ | 1,970 | GB |
| Hours in which the buoy is silent, December | | 225 | h |

We work with the logarithm of the power, minus its median. So a change of 0.69 is a factor of two.

:::{dropdown} Code: from the seismometer to one number per minute

This downloads one day. The page uses all 365, which are 27 MB together. The script is geobench's [`fetch_data.py`](https://github.com/jejjohnson/geobench/blob/main/reports/gp-island-hum/fetch_data.py).

```python
import io
import urllib.request

import numpy as np
import obspy

ARCHIVE = "https://scedc-pds.s3.amazonaws.com/continuous_waveforms/"
with urllib.request.urlopen(ARCHIVE + "2021/2021_013/CISBI__LHZ___2021013.ms") as file:
    trace = obspy.read(io.BytesIO(file.read()))[0]
# one sample per second, and a row for each minute
# → (1439 or 1440, 60)
motion = trace.data[: len(trace.data) // 60 * 60].reshape(-1, 60).astype(float)
second = np.arange(60) - 29.5
# take out the mean and the straight line of the minute
motion = motion - motion.mean(1, keepdims=True)
motion = motion - np.outer(motion @ second, second) / (second @ second)
# power at each frequency, and its mean from 0.25 to 0.35 Hz
waves = np.abs(np.fft.rfft(motion * np.hanning(61)[:-1], axis=1)) ** 2
frequency = np.fft.rfftfreq(60)
band = (frequency > 0.249) & (frequency < 0.351)
# → (N,)
y = np.log(waves[:, band].mean(1))
print(len(y), y.std().round(2))
```
:::

(gp-inducing-states-idea)=
## The idea

**ELI5: the relay.** A message has to go along a very long road. We could ask everybody who lives there to pass it on, and this is what the filter does, it stops at each door. Or we put a runner every few kilometres. Everybody tells their news only to the two runners next to them, and later only the runners talk to each other.

But a runner needs to know more than where they are. If I tell you that a car is at kilometre 7, you can't say where it will be in a minute. If I also tell you how fast it goes, then you can, and it doesn't matter any more which way it came. Position and speed together are the **state**, and once we know the state, the past has nothing to add.

:::{prf:algorithm} Summarise a record in inducing states
:label: gp-inducing-states-alg

**Input:** a kernel with a short state, a noise model, $N$ readings, and $M$ inducing times.

1. For each reading, find the two states around it, how much it listens to each, and what they can't tell it ([Step 2](#gp-inducing-states-step-2)).
2. Add up what the readings say, pair by pair ([Step 3](#gp-inducing-states-step-3)). If the noise is not Gaussian, turn each reading into a Gaussian one first, and repeat until nothing changes ([Step 6](#gp-inducing-states-step-6)).
3. Go once forward and once back over the $M$ states.
4. Compute the bound ([Step 4](#gp-inducing-states-step-4)). Put in more states until it stops rising.

**Output:** $M$ small states with their covariances, the map at any time, and a number that says how good the summary is.
:::

(gp-inducing-states-model)=
## The model

:::{prf:assumption} The hum is a Markov process
:label: gp-inducing-states-a1
:enumerator: A1

Let's assume that the logarithm of the power is a Gaussian process $f(t)$ with mean $\mu$ and a Matérn-3/2 kernel

$$
k(\tau) = \sigma_f^2 \left( 1 + \frac{\sqrt{3} \, \tau}{\ell} \right) \exp\left( -\frac{\sqrt{3} \, \tau}{\ell} \right)
$$ (gp-inducing-states-eq-kernel)

where $\tau = |t - t'|$ is in days, $\sigma_f$ is the size and $\ell$ the memory. This process has a [state](#gp-state-space-step-1) $\vect{z}(t) \in \mathbb{R}^{d}$ with $d = 2$ numbers, the height above the mean and the speed. A step of length $\Delta$ is

$$
\vect{z}(t + \Delta) \mid \vect{z}(t) \sim \mathcal{N}\left( \mat{A}(\Delta) \vect{z}(t), \; \mat{Q}(\Delta) \right), \qquad f(t) = \mu + \mat{H} \vect{z}(t)
$$ (gp-inducing-states-eq-step)

where $\mat{H} = [1, 0]$ reads the height.
:::

:::{aside}
**A1 breaks** in every storm. The waves arrive within hours and fade over days, and a Matérn looks the same in both directions of time.
:::

:::{prf:assumption} Every minute has its own error
:label: gp-inducing-states-a2
:enumerator: A2

$$
y_n = f(t_n) + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-inducing-states-eq-reading)

with independent errors. In the data this is true for the independence: the correlation between the errors of two minutes in a row is below 0.01.
:::

:::{aside}
**A2 breaks** in earthquakes, and also the shape is wrong. We leave the earthquakes out until [Step 6](#gp-inducing-states-step-6), where we do it right.
:::

:::{prf:assumption} A few states are enough
:label: gp-inducing-states-a3
:enumerator: A3

Our belief about $f$ goes through the states $\vect{u}_m = \vect{z}(\tau_m)$ at $M$ **inducing times** $\tau_1 < \dots < \tau_M$:

$$
q(f, \vect{u}) = p(f \mid \vect{u}) \, q(\vect{u}), \qquad q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})
$$ (gp-inducing-states-eq-guide)

The prior stays as it is, as [everywhere in this chapter](#gp-fitc-vfe-step-3).
:::

:::{aside}
**A3 breaks** when the times are too far from each other. But here we get a warning, because the bound goes down.
:::

For the first five steps we take the first 60 days with 86,390 readings, without the 135 minutes of the year that belong to earthquakes. This is a case where the Kalman filter over every minute gives us the exact answer, so we can check everything. The best settings of the exact score are:

| Kernel | Size $\sigma_f$ | Memory $\ell$, days | Noise $\sigma_\varepsilon$ | Exact score, nats |
|:--|--:|--:|--:|--:|
| Matérn-1/2 | 1.32 | 6.1 | 0.541 | −71,085.0 |
| **Matérn-3/2** | **1.13** | **0.57** | **0.544** | **−71,012.6** |
| Matérn-5/2 | 1.03 | 0.34 | 0.544 | −71,087.5 |

So a Matérn-3/2 it is, by more than 70 nats, with a memory of about 14 hours.

(gp-inducing-states-step-1)=
### Step 1: A height is not enough

Uses [A1](#gp-inducing-states-a1).

What should the summary hold? In [10.1](#gp-fitc-vfe-step-1) it was the value of the field at each place, $u_m = f(\tau_m)$. Let's do this in time and ask what one such value tells us about the minutes after it.

:::::{figure}
:label: fig-gp-inducing-states-past

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "past",
  "alt": "A curve before and after one inducing time. If we only know the height, the best guess goes back to the mean on both sides, with a wide band. If we also know the speed, the curve arrives from below and goes on upwards, and the band next to the inducing time is much narrower"
}
::::

Change the speed. The height at the inducing time is always the same. Everything is exact, for a Matérn-3/2.
:::::

With the height alone, a rising hum and a falling one look the same. So the past of $\tau_m$ still has something to say about its future: a reading from an hour before would help us. And if the past and the future are still connected, then every reading depends on every inducing value, and we are back at full matrices.

With the whole state this is over. That is what "Markov" means:

$$
p(f_\text{after} \mid \vect{z}(\tau_m), f_\text{before}) = p(f_\text{after} \mid \vect{z}(\tau_m))
$$ (gp-inducing-states-eq-markov)

So we store $\vect{u}_m = \vect{z}(\tau_m)$, with $d$ numbers for each time instead of one. These are {term}`inducing states <Inducing state>` [@adam2020].

(gp-inducing-states-step-2)=
### Step 2: A reading listens to two states

Uses [A1](#gp-inducing-states-a1) and [Eq. %s](#gp-inducing-states-eq-markov).

Take a reading at $t_n$ between $\tau_m$ and $\tau_{m+1}$. The left state blocks everything before it, and the right one everything after it. So only these two matter:

:::{important} What two states know about a reading
$$
f(t_n) \mid \vect{u} \sim \mathcal{N}\left( \mu + \vect{w}_n^\top \begin{bmatrix} \vect{u}_m \\ \vect{u}_{m+1} \end{bmatrix}, \; v_n^\perp \right)
$$ (gp-inducing-states-eq-project)

The weights $\vect{w}_n \in \mathbb{R}^{2d}$ and the lost variance $v_n^\perp$ depend only on where $t_n$ is between the two times, and not on any reading.
:::

To get them, we do one step of a filter. Let $\mat{A}_1, \mat{Q}_1$ be the step from $\tau_m$ to $t_n$, and $\mat{A}_2, \mat{Q}_2$ the one from $t_n$ to $\tau_{m+1}$. Before we look at the right state, we expect $\vect{z}(t_n)$ at $\mat{A}_1 \vect{u}_m$ with covariance $\mat{Q}_1$. Now the right state comes as a "reading" of $\vect{z}(t_n)$, through $\mat{A}_2$ and with noise $\mat{Q}_2$. The [Kalman update](#gp-stream-step-4) for this is

$$
\mat{G}_n = \mat{Q}_1 \mat{A}_2^\top \left( \mat{A}_2 \mat{Q}_1 \mat{A}_2^\top + \mat{Q}_2 \right)^{-1}
$$ (gp-inducing-states-eq-gain)

$$
\vect{w}_n^\top = \mat{H} \begin{bmatrix} (\mat{I} - \mat{G}_n \mat{A}_2) \mat{A}_1 & \mat{G}_n \end{bmatrix}, \qquad
v_n^\perp = \mat{H} (\mat{I} - \mat{G}_n \mat{A}_2) \mat{Q}_1 \mat{H}^\top
$$ (gp-inducing-states-eq-weights)

:::::{figure}
:label: fig-gp-inducing-states-lost

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "lost",
  "alt": "The share of the variance that is lost between two inducing times. It is zero at both ends and largest halfway. The solid curve for states is always below the dashed one for values, and both fall quickly when the spacing gets smaller, except for the Matérn-1/2"
}
::::

Make the spacing smaller, then change the kernel. For the values we took a long row of them, not only two.
:::::

| Lost halfway, share of $\sigma_f^2$ | $\Delta = \ell$ | $\ell / 2$ | $\ell / 4$ | $\ell / 8$ |
|:--|--:|--:|--:|--:|
| Matérn-1/2, both | 46 % | 24 % | 12 % | 6.2 % |
| Matérn-3/2, states | 9.3 % | 1.3 % | 0.17 % | 0.02 % |
| Matérn-3/2, values | 16 % | 2.6 % | 0.35 % | 0.04 % |
| Matérn-5/2, states | 1.2 % | 0.04 % | < 0.01 % | < 0.01 % |
| Matérn-5/2, values | 8.1 % | 0.49 % | 0.02 % | < 0.01 % |

For the Matérn-3/2 there is a short formula for small $\Delta$. Halfway between two states, the lost share is

$$
\frac{v^\perp}{\sigma_f^2} \approx \frac{1}{48} \left( \frac{\sqrt{3} \, \Delta}{\ell} \right)^{3}
$$ (gp-inducing-states-eq-lost)

so half the spacing means an eighth of the loss. A smoother kernel gives a higher power (5 for the Matérn-5/2), and a rough one a lower power (1 for the Matérn-1/2). For the Matérn-1/2 the state is the height itself, so there is no difference between states and values.

**Units check.** $\Delta / \ell$ is days over days, and $v^\perp$ has the unit of $\sigma_f^2$ ✓.

(gp-inducing-states-step-3)=
### Step 3: Add up the readings, pair by pair

Uses [A2](#gp-inducing-states-a2) and [Eq. %s](#gp-inducing-states-eq-project).

By [Eq. %s](#gp-inducing-states-eq-project), a reading is a noisy look at one pair of states. For Gaussian errors, the logarithm of such a look is a square, so it adds a small matrix to the precision of $\vect{u}$, and a small vector next to it. All readings between the same two states add to the same block:

$$
\mat{\Lambda}_m = \sum_{n \in m} \frac{\vect{w}_n \vect{w}_n^\top}{\sigma_\varepsilon^2} \in \mathbb{R}^{2d \times 2d}, \qquad
\vect{\lambda}_m = \sum_{n \in m} \frac{\vect{w}_n (y_n - \mu)}{\sigma_\varepsilon^2} \in \mathbb{R}^{2d}
$$ (gp-inducing-states-eq-sites)

where $n \in m$ are the readings between $\tau_m$ and $\tau_{m+1}$. This is the whole trick. With a state every two hours, 120 readings turn into 4 + 10 numbers (the matrix is symmetric), and with a reading every second it would be 7,200 into 14.

The prior of the states is a [chain](#gp-chain), so its precision has blocks on the diagonal and next to it, and nothing else. The blocks $\mat{\Lambda}_m$ go exactly to these places:

:::{important} The best summary is a chain
$$
\mat{S}^{-1} = \underbrace{\mat{\Lambda}_{\vect{u}}}_{\text{prior}} + \sum_{m=1}^{M-1} \mat{E}_m \mat{\Lambda}_m \mat{E}_m^\top, \qquad
\mat{S}^{-1} \vect{m} = \sum_{m=1}^{M-1} \mat{E}_m \vect{\lambda}_m
$$ (gp-inducing-states-eq-posterior)

where $\mat{E}_m$ puts a block at the places of $\vect{u}_m$ and $\vect{u}_{m+1}$. This $\mat{S}^{-1}$ is block tridiagonal, so $\vect{m}$ and all the covariances that we need cost $M d^3$ and not $(M d)^3$.
:::

This is not an additional approximation. Among all Gaussians $q(\vect{u})$ this is the one with the highest bound, and it turns out to be a chain.

:::::{figure}
:label: fig-gp-inducing-states-matrices

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "matrices",
  "alt": "Two square tables. For inducing values nearly all squares are filled, and they get paler away from the diagonal. For inducing states only the blocks on the diagonal and next to it are filled, and the rest is empty"
}
::::

The precision $\mat{S}^{-1}$ of the best summary, for eight inducing times that are half a memory apart.
:::::

:::{dropdown} Code: from the readings to the states, by hand

```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_ssm import MaternSDE

jax.config.update("jax_enable_x64", True)

# Shapes: N = 14,400 readings (ten days), M = 121 states, d = 2 numbers each
size, memory, noise = 1.13, 0.57, 0.544
kernel = MaternSDE(size**2, memory, order=1)
rng = np.random.default_rng(0)
# → (N,)
t = np.arange(14_400) / 1440
y = np.sin(2 * np.pi * t / 3) + noise * rng.normal(size=len(t))
# a state every two hours
# → (M,)
tau = jnp.linspace(0.0, 10.0, 121)
H, P_inf = kernel.sde_params().H, kernel.sde_params().P_inf


# user
def two_states(t_n, m):
    A_1, Q_1 = kernel.discretise(t_n - tau[m])
    A_2, Q_2 = kernel.discretise(tau[m + 1] - t_n)
    # G = Q₁ A₂ᵀ (A₂ Q₁ A₂ᵀ + Q₂)⁻¹
    # → (d, d)
    G = jnp.linalg.solve(A_2 @ Q_1 @ A_2.T + Q_2, A_2 @ Q_1).T
    # what is left after we look at the right state: I − G A₂
    left = jnp.eye(2) - G @ A_2
    # wᵀ = H [(I − G A₂) A₁, G],  v⊥ = H (I − G A₂) Q₁ Hᵀ
    # → (2d,), ()
    return jnp.concatenate([H @ left @ A_1, H @ G], axis=1)[0], (H @ left @ Q_1 @ H.T)[0, 0]


# the pair of each reading
# → (N,), (N, 2d), (N,)
pair = jnp.clip(jnp.searchsorted(tau, t, side="right") - 1, 0, len(tau) - 2)
w, lost = jax.vmap(two_states)(t, pair)

# Λ_m = Σ w wᵀ / σ_ε²,  λ_m = Σ w y / σ_ε²
# → (M − 1, 2d, 2d), (M − 1, 2d)
Lam = jax.ops.segment_sum(w[:, :, None] * w[:, None, :] / noise**2, pair, len(tau) - 1)
lam = jax.ops.segment_sum(w * y[:, None] / noise**2, pair, len(tau) - 1)

# S⁻¹ as a full table, only to look at it. The library never builds it
# → (M d, M d)
A, Q = kernel.discretise(tau[1] - tau[0])
Q_inv = np.linalg.inv(Q)
step = np.block([[A.T @ Q_inv @ A, -A.T @ Q_inv], [-Q_inv @ A, Q_inv]])
S_inv, shift = np.zeros((242, 242)), np.zeros(242)
S_inv[:2, :2] = np.linalg.inv(P_inf)
for m in range(len(tau) - 1):
    here = slice(2 * m, 2 * m + 4)
    S_inv[here, here] += step + Lam[m]
    shift[here] += lam[m]
# the height at each inducing time
# → (M,)
height = np.linalg.solve(S_inv, shift)[::2]
```
:::

:::{dropdown} Code: the same with pyrox

```python
from pyrox.likelihoods import GaussianLikelihood
from pyrox_ssm import InducingStatesPrior, MarkovGPPrior

# today (pyrox-ssm)
# u_m = z(τ_m), at 121 times
prior = InducingStatesPrior(kernel, tau)
# today (pyrox-ssm)
# q(u) = 𝒩(m, S), once over the readings and once over the states
held = prior.condition(GaussianLikelihood(noise**2), jnp.asarray(t), jnp.asarray(y))
# the map at any time
# → (3,), (3,)
mean, var = held.predict(jnp.array([2.5, 7.123, 10.2]))
print(np.abs(held.state_means[:, 0] - height).max())  # below 1e-8

# today (pyrox-ssm)
# the exact score, with a filter that stops at every reading
exact = MarkovGPPrior(kernel, jnp.asarray(t)).log_marginal(jnp.asarray(y), noise**2)
print(float(exact - held.bound))  # nats lost
```
:::

(gp-inducing-states-step-4)=
### Step 4: The bound chooses the spacing

Uses [Eq. %s](#gp-inducing-states-eq-weights) and the bound of [10.1](#gp-fitc-vfe-step-3).

Nothing changes in the bound itself. For Gaussian errors, and with the best $q(\vect{u})$, it is

$$
\mathcal{F} = \log \mathcal{N}\left( \vect{y}; \mu, \mat{Q}_{XX} + \sigma_\varepsilon^2 \mat{I} \right) - \frac{1}{2 \sigma_\varepsilon^2} \sum_{n=1}^{N} v_n^\perp \; \leq \; \log p(\vect{y} \mid \gvect{\theta})
$$ (gp-inducing-states-eq-bound)

where $\mat{Q}_{XX} = \mat{W} \, \mathrm{Cov}(\vect{u}) \, \mat{W}^\top$ is what goes through the states, and the rows of $\mat{W}$ are the $\vect{w}_n$ at the places of their pairs. We never build this table: the first term comes out of the same way forward over the states that gives $\vect{m}$.

Before we compute anything, we can guess how far the bound will be from the exact score. Most of the gap is the second term, the fine. The lost share is largest halfway, and its mean over the gap is a bit less than half of that, so with [Eq. %s](#gp-inducing-states-eq-lost)

:::{important} A guess for the nats lost, Matérn-3/2
$$
\log p(\vect{y} \mid \gvect{\theta}) - \mathcal{F} \approx \frac{N}{40} \, \frac{\sigma_f^2}{\sigma_\varepsilon^2} \left( \frac{\Delta}{\ell} \right)^{3}
$$ (gp-inducing-states-eq-guess)
:::

**Numbers check.** With $N$ = 86,390, $\sigma_f^2 / \sigma_\varepsilon^2 = 4.3$, a state every two hours and a memory of 0.57 days, this is 30 nats. The computed gap is 32 ✓.

:::::{figure}
:label: fig-gp-inducing-states-nats

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "nats",
  "alt": "Nats lost against the number of inducing times per day, on logarithmic axes. For the Matérn-3/2 the states fall from 36,933 nats with one a day to 0.06 with 96 a day, and the values are three times higher. For the Matérn-1/2 the two are the same and fall slowly. A second button shows the error of the map"
}
::::

The first 60 days, always with the best settings of the exact score. The exact score comes from a Kalman filter over every minute.
:::::

| Matérn-3/2, inducing times a day | 1 | 2 | 4 | 8 | 12 | 24 | 48 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Spacing, in memories | 1.8 | 0.88 | 0.44 | 0.22 | 0.15 | 0.074 | 0.037 |
| Nats lost, states | 36,933 | 6,603 | 866 | 113 | 32 | 4.0 | 0.49 |
| Nats lost, values | 69,680 | 15,759 | 2,624 | 339 | 82 | — | — |
| Map with states, typical error | 0.17 | 0.083 | 0.024 | 0.0051 | 0.0018 | 0.0002 | 0.00002 |
| Its error bar over the exact one | 9.21 | 3.88 | 1.69 | 1.10 | 1.02 | 1.00 | 1.00 |

The error bar of the exact map is 0.05 on average, so with 12 states a day the map is right to 4 % of its own error bar. This is what we take for the rest of the page.

There are two things to learn from the figure:

- **The smoother the kernel, the faster it goes.** For the Matérn-5/2 the gap is below one nat with 12 a day. For the Matérn-1/2 it is still 142 nats with 96 a day. Such a process moves at every scale, and no small set of times can say what it did in between.
- **The more readings, the more states.** The gap has $N$ in front. If the seismometer gave us 60 times more readings, then the same gap would need $60^{1/3} \approx 4$ times more states. This is still a very good deal.

:::{admonition} Per number that we store, values are not worse
:class: note

A state has two numbers, so to be fair we should compare 4 states a day with 8 values a day. The states lose 866 nats and the values 339. So the values summarise better with the same storage. What the states give us is the chain: their cost grows with $M$, and the one of the values with $M^3$.
:::

(gp-inducing-states-step-5)=
### Step 5: Too few states change the settings

Tests [A3](#gp-inducing-states-a3).

Until now we held the settings. In practice we also climb the bound to find them, and [10.1](#gp-fitc-vfe-step-5) showed what can happen: if the places are too far from each other, then the bound prefers settings that make the fine small.

:::::{figure}
:label: fig-gp-inducing-states-settings

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "The memory that the bound picks against the number of states per day. It falls from 6 days with one state a day to 1 day with four, and reaches the exact 0.57 days with 24. Two other buttons show the noise and the size"
}
::::

The best settings of the bound for each number of states. The dashed line is the exact answer.
:::::

| States a day | Memory $\ell$, days | Size $\sigma_f$ | Noise $\sigma_\varepsilon$ |
|:--|--:|--:|--:|
| 1 | 5.98 | 4.67 | 0.570 |
| 2 | 2.19 | 2.16 | 0.555 |
| 4 | 1.01 | 1.37 | 0.547 |
| 8 | 0.68 | 1.19 | 0.545 |
| 12 | 0.61 | 1.15 | 0.544 |
| 24 | 0.57 | 1.13 | 0.544 |
| **exact** | **0.57** | **1.13** | **0.544** |

With one state a day, the hum seems to remember six days, and four times its true size. A long memory makes the process smooth, and then a few states can follow it. It is the bound that likes this, and not the data. The noise hardly notices (5 % too large with one a day), because we have so many readings that show it directly. In 10.1 it was the other way round, and the noise took most of the damage.

So a rule like "take a spacing of a quarter of the memory" has a trap, since the memory comes from the same fit. With four states a day the bound says 1.0 days, and a quarter of this is exactly the spacing we have. Everything looks fine, and the memory is wrong by a factor of 1.8. The only safe way is to **double the states and see if the settings move**.

(gp-inducing-states-step-6)=
### Step 6: Noise with a shape, and earthquakes

Replaces [A2](#gp-inducing-states-a2).

Up to here, a filter over every minute could do the same, exactly. Now we come to the part where the errors are not Gaussian. The power of a random hum in one minute is a sum of a few squares, so it follows a Gamma distribution around its mean, and the logarithm of it has a longer tail downwards. And from time to time there is an earthquake somewhere on Earth, and the minute has nothing to do with waves at all:

:::{prf:assumption} Hum, or an earthquake
:label: gp-inducing-states-a4
:enumerator: A4

$$
p(y_n \mid f_n) = (1 - \epsilon) \, \frac{\nu^\nu}{\Gamma(\nu)} \exp\left( \nu r_n - \nu e^{r_n} \right) + \frac{\epsilon}{16}, \qquad r_n = y_n - f_n
$$ (gp-inducing-states-eq-hum)

The first part is a Gamma with mean $e^{f_n}$, written for the logarithm of the power. A larger $\nu$ means less scatter. The second part says that with a small chance $\epsilon$ the reading can be anywhere in a range of 16.
:::

:::{aside}
**A4 breaks** when a large earthquake shakes the island for hours. Each minute is an outlier on its own here, and the model doesn't know that they come in groups.
:::

We can't add up this likelihood as in [Eq. %s](#gp-inducing-states-eq-sites), because its logarithm is not a square. But we can replace it by a square that is right near our current belief, add those up, get a better belief, and do it again. The question is only which square. The one that climbs the bound with natural gradients is very simple [@khan2017]:

$$
\begin{aligned}
\bar{g}_n &= \frac{\partial}{\partial \mu_n} \mathbb{E}_{\mathcal{N}(f; \mu_n, v_n)} \left[ \log p(y_n \mid f) \right] \\
\bar{h}_n &= \frac{\partial^2}{\partial \mu_n^2} \mathbb{E}_{\mathcal{N}(f; \mu_n, v_n)} \left[ \log p(y_n \mid f) \right]
\end{aligned}
$$ (gp-inducing-states-eq-slopes)

where $\mu_n$ and $v_n$ are the mean and variance that $q$ gives to $f(t_n)$ now. These are integrals in one dimension, so 20 points of a quadrature rule are plenty. Then reading $n$ acts like a Gaussian one with precision $-\bar{h}_n$:

$$
\mat{\Lambda}_m = \sum_{n \in m} (-\bar{h}_n) \, \vect{w}_n \vect{w}_n^\top, \qquad
\vect{\lambda}_m = \sum_{n \in m} \left( \bar{g}_n - \bar{h}_n (\mu_n - \mu) \right) \vect{w}_n
$$ (gp-inducing-states-eq-cvi)

For Gaussian errors $-\bar{h}_n = 1 / \sigma_\varepsilon^2$, and we get [Eq. %s](#gp-inducing-states-eq-sites) back ✓. Here it takes 19 rounds. This combination, inducing states with these sites, is due to @adam2020 and @wilkinson2021.

An important detail is where we store the result. We don't keep a square for each reading, only the sums $\mat{\Lambda}_m$ and $\vect{\lambda}_m$ for each pair. So what we carry from round to round doesn't grow with $N$.

:::{admonition} A minute that says nothing
:class: note

For an earthquake, the curve of $\log p(y_n \mid f)$ is flat near our belief, so $\bar{g}_n \approx 0$ and $\bar{h}_n \approx 0$, and the reading has no weight. In between, $\bar{h}_n$ can even be positive, which would be a negative precision. The other 119 readings of the pair normally outweigh it. If they don't, then pyrox counts such a reading as flat.
:::

:::{dropdown} Code: the noise of the hum, and the fit

```python
import equinox as eqx
from jax.scipy.special import gammaln
from pyrox.likelihoods import Likelihood


# user
class Hum(Likelihood):
    nu: jax.Array
    quake: jax.Array

    def log_prob(self, f, y, X=None):
        r = y - f
        # log Gamma density of the power, for its logarithm
        hum = self.nu * jnp.log(self.nu) - gammaln(self.nu) + self.nu * (r - jnp.exp(r))
        # or an earthquake, anywhere in a range of 16
        both = jnp.logaddexp(jnp.log1p(-self.quake) + hum, jnp.log(self.quake / 16.0))
        return jnp.sum(both)


# made up readings with two earthquakes, to see that they don't matter
power = rng.gamma(3.5, 1 / 3.5, size=len(t))
z = np.sin(2 * np.pi * t / 3) + np.log(power)
z[[2_000, 9_000]] += 7.0


# user
@eqx.filter_jit
def fit(theta):
    s2, ell, nu, quake = jnp.exp(theta)
    prior = InducingStatesPrior(MaternSDE(s2, ell, order=1), tau)
    # today (pyrox-ssm)
    # rounds of ḡ, h̄ and sums per pair, until the sums settle
    return prior.condition(Hum(nu, quake), jnp.asarray(t), jnp.asarray(z))


theta = jnp.log(jnp.array([1.3, 0.6, 3.5, 1e-3]))
held = fit(theta)
print(int(held.n_iter), bool(held.converged), float(held.bound))
# the slope of the bound for all settings, for any optimiser
# → (4,)
slope = jax.grad(lambda theta: fit(theta).bound)(theta)
```
:::

(gp-inducing-states-step-7)=
### Step 7: The other way, inducing values

pyrox also has the summary that we left behind in [Step 1](#gp-inducing-states-step-1). `SparseMarkovGPPrior` keeps the heights $u_m = f(\tau_m)$, exactly as in 10.1. With Gaussian errors the best summary is again known. With $\mat{B} = \mat{K}_{ZZ} + \sigma_\varepsilon^{-2} \mat{K}_{ZX} \mat{K}_{XZ}$ it is

$$
\mat{S} = \mat{K}_{ZZ} \mat{B}^{-1} \mat{K}_{ZZ}, \qquad \vect{m} = \sigma_\varepsilon^{-2} \, \mat{K}_{ZZ} \mat{B}^{-1} \mat{K}_{ZX} (\vect{y} - \mu)
$$ (gp-inducing-states-eq-values)

where the $\mat{K}$ are the tables of the kernel between inducing times ($Z$) and readings ($X$). Otherwise we choose a guide for $q(\vect{u})$ and climb the bound with a gradient, as in [10.2](#gp-svgp). It takes any [guide](#gp-guides) of pyrox-gp, and this is the reason to use it: a few dozen inducing times inside of a larger NumPyro model, where the guide is trained together with everything else. For our year it is out of the question. The table $\mat{K}_{XZ}$ alone would have 17 GB.

Both have a function that adds the bound to a NumPyro model, `inducing_states_factor` and `sparse_markov_factor`.

:::{admonition} Don't sample with a bound
:class: warning

These two factors are for SVI, or for finding the best settings. If you give a bound to NUTS, then it samples settings where the bound is high, and we saw in [Step 5](#gp-inducing-states-step-5) that these are not the ones where the score is high. For MCMC with Gaussian errors there is `markov_gp_factor`, which is exact and costs the same.
:::

:::{dropdown} Code: inducing values, and both as a part of a NumPyro model

```python
import numpyro
import numpyro.distributions as dist
from pyrox_gp import FullRankGuide
from pyrox_ssm import SparseMarkovGPPrior, inducing_states_factor, sparse_markov_elbo

# today (pyrox-ssm)
# u_m = f(τ_m), with the best q(u) for Gaussian errors
values = SparseMarkovGPPrior(kernel, tau)
K_ZZ, K_XZ, _ = values.predictive_blocks(jnp.asarray(t))
K_ZZ = K_ZZ.as_matrix()
# B = K_ZZ + K_ZX K_XZ / σ_ε²
# → (M, M)
B = K_ZZ + K_XZ.T @ K_XZ / noise**2
m = K_ZZ @ jnp.linalg.solve(B, K_XZ.T @ y) / noise**2
S = K_ZZ @ jnp.linalg.solve(B, K_ZZ)
guide = FullRankGuide(m, jnp.linalg.cholesky((S + S.T) / 2 + 1e-9 * jnp.eye(len(tau))))
bound = sparse_markov_elbo(
    values, guide, GaussianLikelihood(noise**2), jnp.asarray(t), jnp.asarray(y)
)
print(float(exact - bound))  # nats lost, more than with states


# user
def model(t, z):
    ell = numpyro.sample("ell", dist.LogNormal(0.0, 1.0))
    s2 = numpyro.sample("s2", dist.LogNormal(0.0, 1.0))
    prior = InducingStatesPrior(MaternSDE(s2, ell, order=1), tau)
    # today (pyrox-ssm)
    # adds the bound to the log density: for SVI, not for NUTS
    inducing_states_factor("hum", prior, Hum(jnp.array(3.5), jnp.array(1e-3)), t, z)
```
:::

(gp-inducing-states-solved)=
## What we get

Now the whole year, with [A4](#gp-inducing-states-a4) and a state every two hours. We climb the bound for all four settings:

| Setting | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Size | $\sigma_f$ | 1.17 | log power |
| Memory | $\ell$ | 0.64 | days |
| Shape of the Gamma | $\nu$ | 3.51 | — |
| Chance of an earthquake | $\epsilon$ | 0.0010 | — |
| Inducing states | $M$ | 4,381 | — |
| Readings | $N$ | 496,100 | — |

The model finds 345 minutes that are more likely an earthquake than hum. The scatter of a Gamma with this $\nu$ is 0.57 in the logarithm, and in [the winter](#gp-inducing-states-model) the Gaussian fit said 0.54.

What is left of the half a million readings are 4,381 states with 2 numbers and a 2 × 2 covariance each, and the covariance between neighbours. In double precision this is 0.4 MB. From this we can compute the hum at any time of the year, with its error bar, and we don't need the readings any more.

### From the hum to the waves

The map gives us $f$ at every hour, and the buoy gives us the height $h$ of the waves. We fit one line between the logarithms:

$$
\log h = a + b \, f + \text{rest}
$$ (gp-inducing-states-eq-line)

with $b$ = 0.19. The rest has a spread of 0.19, so a height from the hum is right to about 21 %. Compared to this the error bar of the map (0.008 after the line) is nothing. This will be important in a moment.

:::::{figure}
:label: fig-gp-inducing-states-silent

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "silent",
  "alt": "The height of the waves in December 2021. The buoy stops on the 6th and comes back on the 15th. The height from the hum goes down to 0.8 metres on the 8th, has a peak on the 10th and a larger one on the 15th. A straight line across the silence misses both storms. The next buoy shows the same two storms, higher and sharper"
}
::::

The silence of the buoy. Switch on the next buoy, which nobody on this page used for the fit of the hum. It is 40 km away, and its heights are scaled to the ones of buoy 46025 with a line of its own.
:::::

During the silence there were two storms, one on the 10th and one on the 14th and 15th. The hum has both. A straight line from the last reading to the first one after the hole would tell us that nothing happened. The next buoy confirms the storms, and it also shows what the hum does wrong: its peaks are too low and too wide. On the 10th we say 1.7 m and the other buoy says 2.3 m. On the 14th and 15th it is 2.2 m against 3.0 m. A line through noisy pairs always pulls the extremes to the middle, and the band has to cover it. Over the whole silence, the logarithm of the height from the hum is 0.17 away from the one of the other buoy, and for the straight line it is 0.41.

(gp-inducing-states-test)=
### A test: hide the buoy again and again

One hole is an anecdote. So we cut the year into pieces of 225 hours, as long as this silence, hide the buoy in each of them in turn, fit the line on the other pieces, and compare:

| How we fill the hole | Typical error of $\log h$ | in metres | Inside two error bars | Better than the straight line |
|:--|--:|--:|--:|--:|
| **From the hum, this page** | 0.194 | 0.24 | 95 % | 33 of 38 |
| From the median of the hum in each hour, no GP | 0.195 | 0.24 | 95 % | 33 of 38 |
| The mean of the other pieces | 0.300 | 0.37 | 96 % | 17 of 38 |
| One wave per year | 0.290 | 0.35 | 95 % | 19 of 38 |
| A straight line across the hole | 0.290 | 0.34 | — | — |
| The next buoy, 40 km away | 0.138 | 0.16 | 95 % | 37 of 38 |
| The next buoy and the hum | 0.125 | 0.15 | 95 % | 37 of 38 |

The hum is clearly better than a straight line or the mean, in 33 of 38 pieces. It is also clearly worse than another buoy, if there is one. So we would use a seismometer for the years and the coasts without buoys.

And now an uncomfortable line in the table: the **median of each hour**, without any GP, does the same job. This is no surprise. The error bar of our map is 23 times smaller than the rest of the line, so a better map can't help. What limits us is the relation between the ground and the waves, and not the noise of the minutes.

(gp-inducing-states-hidden)=
### A test for the summary itself

To see if the states lose something that matters, we go back to the 60 days and hide the seismometer: 12 hours in every four days, 15 pieces. Then we predict the mean of each hidden hour, with the exact filter and with states.

| | Exact filter | 1 a day | 2 | 4 | 8 | 12 | 24 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Typical error | 0.384 | 0.384 | 0.425 | 0.426 | 0.383 | 0.384 | 0.384 |
| Inside two error bars | 87 % | 84 % | 76 % | 83 % | 87 % | 87 % | 87 % |

From 8 states a day on, there is no difference to the exact filter. (One state a day looks fine too, but this is luck, two and four are worse.) What both share is that they are a bit too sure of themselves: only 87 % of the hours are inside of two error bars, and it should be 95 %. The hum moves faster than [A1](#gp-inducing-states-a1) thinks when a storm comes in, and no number of states can repair this.

(gp-inducing-states-cost)=
## What it costs, and is it worth it?

Here we have to be honest. We measured the time of everything on this page on one core:

:::::{figure}
:label: fig-gp-inducing-states-cost

::::{anywidget} figures/inducing_states.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Seconds against the length of the record, on logarithmic axes. The filter, the filter with the smoother and the inducing states grow in proportion to the record, and the last two lie nearly on top of each other. The inducing values grow much faster. With the real noise everything takes longer, and the states need about half of the time of the filter over every minute"
}
::::

One score of the Matérn-3/2, 12 inducing times a day, on one core of a small cloud machine, after the first call. The second button shows the noise of [Step 6](#gp-inducing-states-step-6), which needs several rounds. The machine is shared with others, so a single point can be off by a factor of two.
:::::

| One year, 525,600 minutes | Seconds | What we keep |
|:--|--:|--:|
| Filter over every minute, only the score | 1.2 | nothing |
| Filter and smoother over every minute | 2.4 | 525,600 states, 25 MB |
| Inducing states, score and summary | 2.2 | 4,381 states, 0.4 MB |
| Noise of [A4](#gp-inducing-states-a4), Laplace sites at every minute | 64 | the same 25 MB |
| Noise of [A4](#gp-inducing-states-a4), inducing states | 34 | 0.4 MB |

If the noise is Gaussian, then the inducing states **save nothing**. The filter over every minute is exact, it is as fast, and it has no spacing that we can choose wrongly. The reason is that we still have to look at every reading once, and with a state of two numbers a step of the filter is not more expensive than that.

There is also a simple rival. We can average the 60 minutes of each hour and give the averages to a normal filter, with a noise that is $\sqrt{60}$ times smaller:

| Blocks of | 10 min | 30 min | 1 h | 2 h | 6 h |
|:--|--:|--:|--:|--:|--:|
| Typical error of the map | 0.002 | 0.004 | 0.008 | 0.019 | 0.094 |
| Its error bar over the exact one | 1.00 | 1.00 | 1.00 | 1.03 | 2.30 |

With hourly averages the map moves by 0.008, and our states every two hours move it by 0.002. Both are far below the error bar of 0.05. But an average has no bound, it needs Gaussian errors and a regular record, and nothing tells us when the blocks are too long.

So when is it worth it? When at least one of these is true:

- **The noise is not Gaussian.** Then we need several rounds, and the states make each one cheaper. Here it is a factor of 1.9, and the sums per pair are all we carry along.
- **You want to keep the answer, not the data.** 0.4 MB for a year, for any time you ask, with the covariance between neighbours.
- **The state is long and the record is regular.** Then the weights $\vect{w}_n$ are the same in every gap, a reading costs $d^2$, and only the $M$ states cost $d^3$. With $d = 2$ there is nothing to gain, and pyrox doesn't use it yet: it computes the weights again for each reading.
- **The readings come in pieces, without an order, or from several instruments.** [Eq. %s](#gp-inducing-states-eq-sites) is a sum, so we can compute it a day at a time, on many machines, or on a [random batch](#gp-svgp).

(gp-inducing-states-breaks)=
## When the assumptions break

| Assumption | Fails when | What happens | Then use |
|:--|:--|:--|:--|
| [A1](#gp-inducing-states-a1), a Markov process | the kernel has no short state (RBF, periodic) | there is no $\vect{z}(t)$ | [a rational RBF, a few harmonics](#gp-harmonics) |
| [A1](#gp-inducing-states-a1), every step has noise | pure cosines and constants, such as a tide | $\mat{Q}$ is singular, and `InducingStatesPrior` refuses the kernel | multiply it with a slow Matérn, or the [filter](#gp-stream) |
| [A2](#gp-inducing-states-a2), independent errors | the instrument drifts, or neighbours share an error | the shared part ends up in the map | a second Matérn in the state |
| [A3](#gp-inducing-states-a3), enough states | the spacing is above a quarter of the memory | a memory that is too long, and a lower bound | double the states until the settings stay |
| [A3](#gp-inducing-states-a3), but not too many | the spacing is below 1/50 of the memory | $\mat{Q}(\Delta)$ gets tiny, and digits are lost | the filter over every reading. In single precision stop at a quarter |
| [A4](#gp-inducing-states-a4), outliers are alone | a long earthquake | hours of high "hum" | take the time out by hand |

(gp-inducing-states-which)=
## Which one to use

| Your situation | Use |
|:--|:--|
| Gaussian errors, a record in time | the Kalman filter, [chapter 6](#gp-stream). It is exact |
| New readings all the time, and you need the answer now | the filter as well |
| Errors with outliers, counts, or another shape, and up to about 100,000 readings | sites at every reading: `LaplaceMarkovInference` and its friends in pyrox-ssm |
| The same, with many readings per memory | **inducing states**, this page |
| Rough signals (Matérn-1/2) | a filter at every reading. No summary is small here |
| A small part of a larger model, trained with SVI | inducing values (`SparseMarkovGPPrior`) with a guide, or `inducing_states_factor` |
| MCMC over the settings | the exact factors, never a bound |
| Regular steps, no gaps, Gaussian errors | averages over short blocks and a filter. Check the blocks |
| Maps, not records | [10.1](#gp-fitc-vfe) and [10.2](#gp-svgp) |

(gp-inducing-states-end)=
## What to take away

In time we can keep the whole state at a few times, instead of only the height. Then the past and the future don't need each other any more, each reading talks to two states, and the summary is a chain that costs $M$ and not $M^3$. How good it is depends on one number, the spacing over the memory, and for a Matérn-3/2 half the spacing brings the nats lost down to an eighth.

But look at the settings, and not only at the map. With too few states the bound tells a nice story with a long memory, and the only way to see it is to add states.

And don't use it only because it exists. For Gaussian errors the filter was already there. It gives the exact answer in the same time.

::::{dropdown} Words and symbols on this page

:::{glossary}
Inducing state
: The whole state of a Markov process (height, speed, ...) at one chosen time, used as a part of a summary.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$, $d$ | readings, inducing times, numbers in one state | — | — |
| $y_n$, $t_n$ | logarithm of the power in one minute, and its time | $\mathbb{R}$ | —, days |
| $f(t)$, $\mu$ | the hum, and its mean | $\mathbb{R}$ | — |
| $\vect{z}(t)$ | state: height above the mean, and speed | $\mathbb{R}^{d}$ | —, 1/day |
| $\tau_m$, $\vect{u}_m$ | inducing time, and the state there | $\mathbb{R}$, $\mathbb{R}^{d}$ | days, as $\vect{z}$ |
| $\Delta$ | time between two inducing times | $\mathbb{R}$ | days |
| $\mat{A}(\Delta)$, $\mat{Q}(\Delta)$, $\mat{H}$ | one step, its random kicks, and what reads the height | $\mathbb{R}^{d \times d}$, $\mathbb{R}^{d \times d}$, $\mathbb{R}^{1 \times d}$ | mixed |
| $\mat{G}_n$ | how much the right state corrects the guess of the left one | $\mathbb{R}^{d \times d}$ | mixed |
| $\vect{w}_n$, $v_n^\perp$ | weights of a reading on its two states, and lost variance | $\mathbb{R}^{2d}$, $\mathbb{R}$ | mixed, — |
| $\mat{\Lambda}_m$, $\vect{\lambda}_m$ | what the readings of one pair add | $\mathbb{R}^{2d \times 2d}$, $\mathbb{R}^{2d}$ | mixed |
| $\mat{\Lambda}_{\vect{u}}$, $\mat{E}_m$ | precision of the states before any reading, and the places of a pair | $\mathbb{R}^{Md \times Md}$, $\mathbb{R}^{Md \times 2d}$ | mixed, — |
| $q(\vect{u})$, $\vect{m}$, $\mat{S}$ | the summary, its mean and covariance | $\mathbb{R}^{Md}$, $\mathbb{R}^{Md \times Md}$ | mixed |
| $\mathcal{F}$ | the bound on the exact score | $\mathbb{R}$ | nats |
| $\bar{g}_n$, $\bar{h}_n$ | mean slope and curvature of the log-likelihood of a reading | $\mathbb{R}$ | — |
| $\nu$, $\epsilon$ | shape of the Gamma, chance of an earthquake | $\mathbb{R}$ | — |
| $\sigma_f$, $\ell$, $\sigma_\varepsilon$ | size, memory, noise: the settings $\gvect{\theta}$ | $\mathbb{R}$ | —, days, — |
| $h$, $a$, $b$ | height of the waves, and the line to the hum | $\mathbb{R}$ | m, —, — |
::::
