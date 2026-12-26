---
title: "9.5 · State space: truncated harmonics and a rational RBF"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.5 Truncated harmonics"
description: "A buoy in the Gulf of Mexico measures the water every ten minutes for a year, and we want to know how much of each reading is only the Sun of that day. The kernels that we would write down, a repeating day and a smooth background, have no short state. We cut one after a few cosines, make the spectrum of the other a fraction, check what this costs, and then we hide everything but two looks a day."
label: "gp-harmonics"
date: "2026-12-26"
keywords: ["Gaussian processes", "state space", "periodic kernel", "RBF kernel", "harmonics", "Kalman filter", "sea surface temperature", "diurnal warming", "pyrox-ssm", "gaussx"]
---

+++ {"part": "abstract"}

A Kalman filter reads a long record in one pass, but only if the kernel fits in a short state. Two of the most popular kernels don't: the periodic one and the RBF. In this tutorial we change both a little so that they do. The periodic kernel is a sum of infinitely many cosines, and we keep the first few. The RBF has a spectrum that is not a fraction of two polynomials, and we replace it by one that is. The first change makes the prior a bit too small and the second one makes it a bit too large, and in both cases one number says by how much. We use it on a year of water temperatures from a buoy, 52,210 readings, to separate the warming of each day from the slow sea below it, with a state of 35 numbers. Then we give the model only two looks a day, as from a satellite, and see what the prior knows about the hours between them.

+++

(gp-harmonics-problem)=
## The problem

In [6.1](#gp-stream) a filter kept the tide as a short note, and threw every reading away after using it. This was exact, because every part of that kernel had a short state: a few waves with known periods, and some Matérn kernels.

But what if the kernel that we want doesn't have one? This happens quickly. For something that repeats every day, but not as a cosine, we would write a periodic kernel. For something smooth we would write an RBF (it is the default nearly everywhere). Both need a state with infinitely many numbers. So either we go back to the big matrix, or we change the prior.

### Running example: How much of it is only the Sun of today?

Around noon the Sun warms the first metres of the ocean, and at night this warmth is mixed down and lost again [@kawai2007]. On a calm day this is more than one degree, and with a strong wind it is nearly nothing. A satellite that passes at 13:30 sees the warm water, and the same satellite at 01:30 does not. If we want to compare the two, or follow a marine heatwave over weeks, we have to know which part of a reading belongs to the day.

NOAA's buoy 42001 is in the middle of the Gulf of Mexico, at 25.9° N, 89.7° W. It measures the water a bit below the surface, every ten minutes. We take all of 2023, when the Gulf was very warm.

:::::{figure}
:label: fig-gp-harmonics-data

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "The water temperature at the buoy during 2023, from 23 degrees in winter to more than 32 degrees in August. A second view shows two weeks in June in which the water warms by up to 1.7 degrees on calm days, and hardly at all on the windy days at the end"
}
::::

The real readings. Switch to the two weeks in June and look at the wind: it was calm in the first week, and then it was not.
:::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Steps of 10 minutes in 2023 | $K$ | 52,560 | — |
| of these, with a reading | $N$ | 52,210 | — |
| Smallest step of the thermometer | | 0.1 | °C |
| Lowest and highest reading | | 23.2, 32.5 | °C |
| Warmest minus coldest reading of a day, median | | 0.5 | °C |
| the same, for 68 days with less than 3 m/s of wind | | 0.9 | °C |
| the same, for 114 days with more than 7 m/s | | 0.2 | °C |
| Covariance of the readings, if we stored it | $N \times N$ | 21.8 | GB |

We want the {term}`warming <Warming>` of every day at 13:30 solar time (which is around 19:30 UTC here), with an error bar.

:::{dropdown} Code: download the readings

```python
import urllib.parse

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

SERVER = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/cwwcNDBCMet.csvp?"
ASK = 'time,WTMP&station="42001"&time>=2023-01-01&time<2024-01-01'
table = pd.read_csv(SERVER + urllib.parse.quote(ASK, safe="=&,"))
table.columns = ["time", "water"]
table["time"] = pd.to_datetime(table["time"]).dt.tz_localize(None)

# one row for every 10 minutes of the year, with NaN where there is no reading
every = pd.date_range("2023-01-01", "2024-01-01", freq="10min", inclusive="left")
water = table.drop_duplicates("time").set_index("time")["water"].reindex(every)
seen = water.notna().to_numpy()
level = water.mean()
# °C above the mean of the year
# → (K,)
y = water.to_numpy() - level
print(len(y), seen.sum())  # 52560 52210
```
:::

(gp-harmonics-idea)=
## The idea

**ELI5: the music box.** You want to describe a melody to somebody who has only tuning forks. A fork can do one thing, it hums one pure note. With one fork you get the beat of the melody, with three you recognise it, and with infinitely many it is perfect. So you take a handful, and you write down how hard to hit each of them. Nobody needs the melody any more, only the forks and what they are doing right now.

The background is different, because it never repeats. For this you take a heavy weight on a spring, in thick honey, and you push it at random. One weight moves too nervously. But if you push a weight that pushes a weight that pushes a weight, the last one moves very smoothly.

So a few forks and a short chain of weights are our state. Both are a bit wrong, and we can say how wrong before we have seen any data.

:::{prf:algorithm} Make the kernel short, then filter
:label: gp-harmonics-alg

**Input:** a periodic kernel and an RBF with their settings, and a long record.

1. Write the periodic kernel as cosines, and keep the first $J$ ([Step 1](#gp-harmonics-step-1), [Step 2](#gp-harmonics-step-2)).
2. Let the cosines change slowly, so that no two days are the same ([Step 3](#gp-harmonics-step-3)).
3. Replace the spectrum of the RBF by one over a polynomial of order $P$, and read a chain of $P$ numbers off it ([Step 4](#gp-harmonics-step-4)).
4. Compare the new prior with the one that you meant, on a piece of the record that is short enough for both ([Step 5](#gp-harmonics-step-5)). If it is too far away, take a larger $J$ or $P$.
5. Stack everything in one state, go once forward and once back, and read off the part that you want ([Step 6](#gp-harmonics-step-6)).

**Output:** the exact posterior of the simpler prior, with a cost that grows like $N$.
:::

(gp-harmonics-model)=
## The model

This is the kernel that we mean. The simpler one gets a tilde, as in the whole chapter.

:::{prf:assumption} The water is slow, plus a day, plus a rest
:label: gp-harmonics-a1
:enumerator: A1

Let's assume that the temperature at time $t$ (in days) is the mean of the year plus three independent Gaussian processes, all in °C:

$$
f(t) = f_\text{s}(t) + f_\text{d}(t) + f_\text{r}(t)
$$ (gp-harmonics-eq-sum)

The slow part is an RBF, and the rest is an exponential kernel:

$$
k_\text{s}(\tau) = \sigma_\text{s}^2 \exp\left( -\frac{\tau^2}{2 \ell_\text{s}^2} \right), \qquad k_\text{r}(\tau) = \sigma_\text{r}^2 \exp\left( -\frac{\tau}{\ell_\text{r}} \right)
$$ (gp-harmonics-eq-slow)

The day has two parts, one that is the same all year and one that changes. Both repeat with the same periodic kernel, but the second one is multiplied with a Matérn-3/2:

$$
k_\text{d}(\tau) = \underbrace{\exp\left( -\frac{2 \sin^2(\pi \tau)}{\ell_\text{d}^2} \right)}_{\text{repeats every day}} \Bigg[ \underbrace{\sigma_\text{a}^2}_{\text{always}} + \underbrace{\sigma_\text{d}^2 \left( 1 + \frac{\sqrt{3} \tau}{\ell_\text{c}} \right) \exp\left( -\frac{\sqrt{3} \tau}{\ell_\text{c}} \right)}_{\text{forgets}} \Bigg]
$$ (gp-harmonics-eq-day)

where $\tau = |t - t'|$ is the time between two readings, the $\sigma$ are sizes, $\ell_\text{s}$, $\ell_\text{c}$ and $\ell_\text{r}$ are memories in days, and $\ell_\text{d}$ has no unit and says how much detail one day can have.
:::

:::{aside}
**A1 breaks** when the wind changes. A calm day warms more than a windy one, and nothing in A1 knows the wind.
:::

:::{prf:assumption} The thermometer adds its own noise
:label: gp-harmonics-a2
:enumerator: A2

$$
y_k = f(t_k) + \varepsilon_k
$$

$$
\varepsilon_k \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-harmonics-eq-reading)

where $y_k$ is reading $k$ with the mean taken off, and the errors are independent.
:::

:::{aside}
**A2 breaks** a little here, since the readings are rounded to 0.1 °C. In a very quiet night the same number comes twenty times in a row.
:::

We don't guess the settings. The filter gives us the score of all readings, JAX gives us its slope, and we take the best values on the first half of the year (25,887 readings). We started the search from two places, because the score has more than one peak: in one of them the rest lasts for hours, and in the other one for days.

| Setting | Symbol | Best value | Unit |
|:--|:--|--:|:--|
| Size and memory of the slow part | $\sigma_\text{s}$, $\ell_\text{s}$ | 1.56, 8.4 | °C, days |
| Size of the day that is always the same | $\sigma_\text{a}$ | 0.22 | °C |
| Size of the day that changes, and how long it lasts | $\sigma_\text{d}$, $\ell_\text{c}$ | 0.24, 0.9 | °C, days |
| Shape of both | $\ell_\text{d}$ | 2.2 | — |
| Size and memory of the rest | $\sigma_\text{r}$, $\ell_\text{r}$ | 0.08, 0.08 | °C, days |
| Noise | $\sigma_\varepsilon$ | 0.020 | °C |

So a bit less than half of the day's variance is the same all year, and the other part is forgotten after a day, which is also about how fast the wind changes. The score is worth it: without any day it is 258 nats lower.

:::{prf:assumption} A simpler prior is good enough
:label: gp-harmonics-a3
:enumerator: A3

We replace $k_\text{d}$ by $\tilde{k}_\text{d}$ with $J$ harmonics, and $k_\text{s}$ by $\tilde{k}_\text{s}$ with $P$ numbers in the state. After this nothing else is approximated.
:::

:::{aside}
**A3 breaks** without any warning. The filter is exact for the prior it gets, and it doesn't know which one we meant. This is why there is a [Step 5](#gp-harmonics-step-5).
:::

(gp-harmonics-step-1)=
### Step 1: A day is a few cosines

Everything that repeats every day is a sum of cosines and sines that turn once, twice, three times a day (this is Fourier's theorem). These are the {term}`harmonics <Harmonic>`. How many we need depends on how sharp the shape is.

:::::{figure}
:label: fig-gp-harmonics-cosines

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "cosines",
  "alt": "On top the shape of one day and a sum of a few cosines that follows it, below the size of each harmonic. The mean summer day at the buoy needs only two cosines, while sunlight, which starts suddenly at sunrise, still has small errors after six"
}
::::

Add cosines one by one. The water is the real mean day of June, July and August. The sunlight is a clear day at the equator, from a formula.
:::::

This is a nice surprise. The sunlight starts suddenly at sunrise and stops suddenly at sunset, and so it needs many harmonics. But the water collects the heat over hours, and this makes everything softer. The mean summer day at the buoy is a cosine of 0.22 °C, a second one of 0.03 °C, and all others are below 0.01 °C.

(gp-harmonics-step-2)=
### Step 2: Cut the periodic kernel

Uses [A1](#gp-harmonics-a1) and [A3](#gp-harmonics-a3).

That was one curve. The kernel describes all the curves that we find plausible, but it repeats every day as well, so it is also a sum of cosines. @solin2014 worked out the weights:

$$
\exp\left( -\frac{2 \sin^2(\pi \tau)}{\ell_\text{d}^2} \right) = \sum_{j=0}^{\infty} q_j^2 \cos(j \omega_0 \tau)
$$ (gp-harmonics-eq-series)

$$
q_0^2 = e^{-1/\ell_\text{d}^2} \, I_0\left( \ell_\text{d}^{-2} \right), \qquad q_j^2 = 2 e^{-1/\ell_\text{d}^2} \, I_j\left( \ell_\text{d}^{-2} \right)
$$ (gp-harmonics-eq-weights)

where $\omega_0 = 2 \pi$ per day is one turn per day, and $I_j$ is the modified Bessel function of order $j$ (SciPy has it as `ive`, already with the exponential). To get there, write $2 \sin^2(\pi \tau) = 1 - \cos(\omega_0 \tau)$, and use the known series of $\exp(x \cos \theta)$.

All of the $q_j^2$ are positive and they add up to one. So $q_j^2$ is the **share of the variance** that belongs to harmonic $j$, and we can stop when we have enough:

:::{important} Truncated harmonics are always a bit too small
$$
\tilde{k}(\tau) = \sum_{j=0}^{J} q_j^2 \cos(j \omega_0 \tau)
$$

$$
k(0) - \tilde{k}(0) = \sum_{j > J} q_j^2 \geq 0
$$ (gp-harmonics-eq-cut)

What we leave out is variance that we believe in and don't tell the model.
:::

At $\tau = 0$ all cosines are one, so there the gap is largest, and it is never larger than this at any other $\tau$.

:::::{figure}
:label: fig-gp-harmonics-harmonics

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "harmonics",
  "alt": "On the left the periodic kernel over one day and the sum of the first few harmonics. On the right the share of the variance of each harmonic, orange for the ones we keep. A small shape parameter needs more of them"
}
::::

Move $\ell_\text{d}$ to a small value, which allows sharp days, and see how many harmonics you need to get the kernel back.
:::::

The water at the buoy is soft. For its $\ell_\text{d} = 2.2$ we leave out 0.9 % of the variance with $J = 1$, and 0.03 % with $J = 2$. For $\ell_\text{d} = 1$ the same two numbers are 12 % and 1.9 %. For $\ell_\text{d} = 0.3$ even $J = 10$ leaves out 0.2 %. A simple rule is to start with $J \approx 3 / \ell_\text{d}$ and then look at the sum.

These frequencies are fixed, and we did not have to draw them. This is the difference to random features. [9.4](#gp-features) compares the two in general, also for more than one dimension.

(gp-harmonics-step-3)=
### Step 3: Each cosine is a hand that turns

Uses [Eq. %s](#gp-harmonics-eq-cut).

We know from [6.1](#gp-stream-step-1) what to do with a cosine. We store the tip of a clock hand $(a_j, b_j)$ instead of an amplitude and a phase, and a step of length $\Delta$ is a small turn:

$$
\begin{bmatrix} a_j \\ b_j \end{bmatrix} \leftarrow \begin{bmatrix} \cos j \omega_0 \Delta & -\sin j \omega_0 \Delta \\ \sin j \omega_0 \Delta & \cos j \omega_0 \Delta \end{bmatrix} \begin{bmatrix} a_j \\ b_j \end{bmatrix}
$$ (gp-harmonics-eq-turn)

where both numbers start as independent draws from $\mathcal{N}(0, \sigma_\text{a}^2 q_j^2)$. The covariance of $a_j$ with itself after a time $\tau$ is then $\sigma_\text{a}^2 q_j^2 \cos(j \omega_0 \tau)$, exactly one term of the sum. So [Eq. %s](#gp-harmonics-eq-cut) is $J + 1$ hands, where hand 0 doesn't turn. With two numbers per hand this is the steady day, $2 (J + 1) = 10$ numbers for $J = 4$.

But a hand that only turns makes every day the same, forever. For the part that changes we need the second factor in [Eq. %s](#gp-harmonics-eq-day). A product of two kernels is again a short state, with one number for each pair. The Matérn-3/2 has two numbers (a value and its speed), so each hand gets four:

$$
\mat{F}_\text{d} = \mat{F}_\text{c} \otimes \mat{I} + \mat{I} \otimes \mat{F}_\text{hands}
$$ (gp-harmonics-eq-product)

where $\mat{F}_\text{c}$ is the [drift matrix](#gp-state-space-eq-sde) of the Matérn, and $\mat{F}_\text{hands}$ the one that turns all hands. This makes $4 (J + 1) = 20$ more numbers. Each of these hands can change its length and its angle, which means that the day can get warmer, or have its maximum later.

(gp-harmonics-step-4)=
### Step 4: Make the RBF rational

Uses [A1](#gp-harmonics-a1) and [A3](#gp-harmonics-a3).

Now the slow part. When does a kernel have a short state? The state is a linear system that is pushed by white noise, and the spectrum of what comes out is always one polynomial in $\omega^2$ divided by another one. The [Matérn kernels](#gp-state-space-step-1) have such a spectrum. The one of the RBF is again a Gaussian:

$$
S_\text{s}(\omega) = \sigma_\text{s}^2 \sqrt{2 \pi} \, \ell_\text{s} \, e^{-x}, \qquad x = \frac{\omega^2 \ell_\text{s}^2}{2}
$$ (gp-harmonics-eq-spectrum)

and $e^{-x}$ is not a fraction of polynomials. So no finite state gives us an RBF. But $e^{-x} = 1 / e^{x}$, and we all know the series of $e^x$. @hartikainen2010 cut it after $P$ terms:

:::{important} A rational RBF is always a bit too large
$$
\tilde{S}_\text{s}(\omega) = \frac{\sigma_\text{s}^2 \sqrt{2 \pi} \, \ell_\text{s}}{E_P(x)}, \qquad E_P(x) = \sum_{n=0}^{P} \frac{x^n}{n!}
$$ (gp-harmonics-eq-rational)

$$
E_P(x) \leq e^x \quad \Rightarrow \quad \tilde{S}_\text{s}(\omega) \geq S_\text{s}(\omega)
$$

All terms of the series are positive, so we divide by too little, and get too much variance at every frequency.
:::

It is important to cut the series of $e^{x}$ and not the one of $e^{-x}$. The second one has changing signs. If we stop at an odd term, it gives us a negative variance, and if we stop at an even one, a variance that grows without end.

:::::{figure}
:label: fig-gp-harmonics-rational

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "rational",
  "alt": "The spectrum of the RBF as a dashed curve that falls very fast, and the rational one above it, which leaves it at high frequencies. Two other views show the kernel and the gap between the two kernels. The gap at zero is 0.77 for one number, 0.14 for two and 0.017 for four"
}
::::

Add numbers to the state. In the first view, look at where the two curves separate. In the second one the kernel is too high at zero, a bit too low around one memory, and right again after two.
:::::

| Numbers in the state, $P$ | 1 | 2 | 3 | 4 | 6 | 8 |
|:--|--:|--:|--:|--:|--:|--:|
| Too much variance, $\tilde{k}(0) / k(0) - 1$ | 77 % | 14 % | 4.5 % | 1.7 % | 0.3 % | 0.06 % |

**From the fraction to the state.** The last thing is to find the linear system that has this spectrum. In the numerator we have a constant, so we only need the denominator, and we have to split it into two halves:

$$
E_P\left( \frac{\omega^2 \ell_\text{s}^2}{2} \right) = c \, | a(i \omega) |^2, \qquad a(s) = \prod_{p=1}^{P} (s - s_p)
$$ (gp-harmonics-eq-factor)

where $s = i \omega$, the constant $c$ collects what is left, and the $s_p$ are roots of the left side. If $s_p$ is a root then $-s_p$ is one too, and from each pair we take the one with a negative real part. This one is the system that calms down by itself, the other one explodes. The $P$ lower coefficients of $a(s)$, with a minus sign, are the last row of $\mat{F}_\text{s}$, and the state is $f_\text{s}$ with its first $P - 1$ derivatives.

If we measure time in units of $\ell_\text{s}$, then the roots depend only on $P$. So this has to be done once for every $P$, and never again while we fit the settings.

:::{admonition} Why not just a smoother Matérn?
:class: note

The Matérn kernels become an RBF too, if we make them smoother and smoother. But this is slow. With three numbers in the state, the largest gap between a Matérn-5/2 and the RBF is 8.4 %, and with $P = 3$ it is 4.5 %. With six numbers it is 4.0 % against 0.3 %. The Matérn takes the same root six times, and we are free to put the roots at better places.

There are also better fractions than one over a polynomial. @sarkka2014 study how fast this converges.
:::

:::{admonition} Not too many numbers
:class: warning

The numbers in the state are derivatives, and they have very different sizes. The condition number of $\mat{P}_\infty$ is 130 for $P = 4$, 20,000 for $P = 6$, and 7 million for $P = 8$. So we would stop at 6, and at 4 in single precision.
:::

:::{dropdown} Code: from the fraction to the state

The function does the steps of [Eq. %s](#gp-harmonics-eq-factor) with plain NumPy. In the library this is `RBFSDE`, which stretches the time by $\ell_\text{s}$ and scales the size, and the last lines check that both agree.

```python
import math

import gaussx_infer as gi
import scipy.linalg as sl


# the pieces for σ = 1 and ℓ = 1, once per P, with plain NumPy
# user
def rational_rbf(P):
    # E_P(x) = Σ_n xⁿ / n! at x = ω²/2, as a polynomial in ω²
    # → (P + 1,)
    c = np.array([1 / (2**n * math.factorial(n)) for n in range(P + 1)])
    # the roots ω², and s² = −ω²: keep the s that decays, Re s < 0
    # → (P,)
    s = -np.sqrt(-np.roots(c[::-1]) + 0j)
    # Π (s − s_p) = s^P + a_{P−1} s^{P−1} + … + a_0
    # → (P + 1,)
    a = np.poly(s).real
    # each number is the slope of the one before, the last row closes the loop
    # → (P, P)
    F = np.diag(np.ones(P - 1), 1)
    F[-1] = -a[:0:-1]
    # → (P, 1)
    L = np.eye(P)[:, -1:]
    # strength of the kicks: √(2π) / c_P
    q = math.sqrt(2 * math.pi) / c[-1]
    # F P∞ + P∞ Fᵀ + q L Lᵀ = 0
    # → (P, P)
    P_inf = sl.solve_continuous_lyapunov(F, -q * L @ L.T)
    return F, L, q, P_inf


F, L, q, P_inf = rational_rbf(4)
# today (gaussx-infer)
# the same for σ = 2 °C and ℓ = 3 days: F / ℓ and σ² P∞
library = gi.RBFSDE(jnp.array(2.0**2), jnp.array(3.0), order=4).sde_params()
print(np.abs(library.F - F / 3).max(), np.abs(library.P_inf - 4 * P_inf).max())
```
:::

:::{dropdown} Code: the whole model as one state

```python
from pyrox_ssm import MaternSDE, PeriodicSDE, ProductSDE, RBFSDE, SumSDE

# Shapes: K = 52,560 steps of 10 minutes, D = 35 numbers in the state
STEP = 1 / 144  # days
J, P = 4, 4
# the best settings: sizes in °C, memories in days, no unit for the shape
theta = {"slow": 1.56, "slow_memory": 8.4, "steady": 0.215, "day": 0.243}
theta |= {"shape": 2.19, "change": 0.91, "rest": 0.079, "rest_memory": 0.082}
theta |= {"noise": 0.020}


# user
# f(t) = slow(t) + changing day(t) + steady day(t) + rest(t)
def sea(theta):
    # today (pyrox-ssm)
    # S̃(ω) = σ_s² √(2π) ℓ_s / E_P(ω²ℓ_s²/2)
    slow = RBFSDE(theta["slow"] ** 2, theta["slow_memory"], order=P)
    # today (pyrox-ssm)
    # k̃(τ) = Σ_{j ≤ J} q_j² cos(j ω₀ τ), with one turn per day
    steady = PeriodicSDE(theta["steady"] ** 2, theta["shape"], 1.0, n_harmonics=J)
    clock = PeriodicSDE(1.0, theta["shape"], 1.0, n_harmonics=J)
    # today (pyrox-ssm)
    # these hands may change their length and their angle within a day or so
    change = MaternSDE(theta["day"] ** 2, theta["change"], order=1)
    rest = MaternSDE(theta["rest"] ** 2, theta["rest_memory"], order=0)
    return SumSDE((slow, ProductSDE(change, clock), steady, rest))


kernel = sea(theta)
# today (gaussx-infer)
# z_{k+1} = A z_k + q_k,  q_k ~ 𝒩(0, Q)
# → (D, D), (D, D)
A, Q = kernel.discretise(jnp.asarray(STEP))
# → (1, D)
H = kernel.sde_params().H
```

The kernel that comes out of this state agrees with [Eq. %s](#gp-harmonics-eq-cut) and [Eq. %s](#gp-harmonics-eq-rational) to twelve digits.
:::

(gp-harmonics-step-5)=
### Step 5: Compare with the prior you meant

Uses [A3](#gp-harmonics-a3).

We know now how much variance is missing in the day, and how much there is too much in the slow part. Is this a lot? The kernel alone can't tell us, because it depends on what the readings can see. So, as in [9.1](#gp-lowrank), we take a piece of the record that is short enough for the dense formula, and compute how far the two priors are from each other for exactly these readings:

$$
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \left( \mathrm{tr}(\tilde{\mat{A}}^{-1} \mat{A}) - N + \log \frac{\det \tilde{\mat{A}}}{\det \mat{A}} \right)
$$ (gp-harmonics-eq-kl)

where $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$ is the covariance of the readings under the kernel that we meant ($\mat{K}_{XX}$ holds the kernel between all pairs of times), and $\tilde{\mat{A}}$ the one under the simpler one. It is the number of {term}`nats <Nat>` that we lose on average if the first one is true and we use the second one. Below one nat we can hardly tell the two apart from these readings.

:::::{figure}
:label: fig-gp-harmonics-nats

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "nats",
  "alt": "Nats lost against the number of harmonics or the size of the state, on a logarithmic axis. The harmonics fall from 67 nats to 4.5 with one and 0.06 with two. The rational RBF falls from 1,060 to 1.2 with two numbers and 0.05 with four"
}
::::

Two weeks in June with 1,996 readings, one change at a time. The other part of the kernel is exact.
:::::

There is something to learn from the two curves. With $J = 1$ the kernel misses only 0.9 % of the day, and it costs 4.5 nats. With $P = 2$ the slow part is 14 % too large, and it costs 1.2 nats. So **the size of the gap doesn't tell you the damage**. The second harmonic is a sharp line in the spectrum, and two weeks are enough to see that it is not there. The extra variance of the RBF is spread over all the slow changes, and two weeks contain only a few waves to judge by.

And to be fair, for the slow part a Matérn-3/2 with two numbers costs 1.1 nats, about the same as our RBF with $P = 2$. With a reading every ten minutes, these data hardly see which smooth kernel we took.

What about the answer? Nearly nothing happens to it. Even with $J = 1$ the posterior mean of these two weeks moves by 0.001 °C at most, because there are readings everywhere.

:::{admonition} It adds up
:class: note

These are nats for two weeks, and a longer record sees more. For half a year we can't use the dense formula, but we can compare the scores of the filter on the real readings. With $J = 1$ we lose 103 nats, with $J = 2$ still 1.7, and with $J = 3$ nothing any more. So for this buoy $J = 2$ or 3 and $P = 3$ would be enough. We stay with 4 and 4 on this page, since the whole year takes only seconds.
:::

(gp-harmonics-step-6)=
### Step 6: Filter, smooth, and take the day out

Uses [A2](#gp-harmonics-a2).

From here on nothing is new. All parts are stacked in one state $\vect{z}_k \in \mathbb{R}^{D}$ with

$$
D = \underbrace{P}_{\text{slow}} + \underbrace{4 (J + 1)}_{\text{day that changes}} + \underbrace{2 (J + 1)}_{\text{same day}} + \underbrace{1}_{\text{rest}} = 35
$$ (gp-harmonics-eq-size)

and we run the [Kalman filter](#gp-stream-step-4) forward and the smoother back. This gives us a mean $\vect{m}_k$ and a covariance $\mat{S}_k$ of the state for each step, given **all** readings.

Since the parts have their own places in the state, we can read each of them alone. Let $\vect{h}_\text{d}$ be the vector that adds up the heights of all hands from 1 to $J$, of both kinds of days. We leave out the two hands 0, because they don't turn. They are just another slow part, and the readings can't tell them from $f_\text{s}$. The warming from just before sunrise (step $a$, at 06:30 solar time) to the pass of the satellite (step $b$, at 13:30) is then

$$
w = \vect{h}_\text{d}^\top (\vect{z}_b - \vect{z}_a)
$$ (gp-harmonics-eq-warming)

$$
w \mid \vect{y} \sim \mathcal{N}\left( \vect{h}_\text{d}^\top (\vect{m}_b - \vect{m}_a), \; \vect{h}_\text{d}^\top (\mat{S}_a + \mat{S}_b - 2 \mat{S}_{ab}) \vect{h}_\text{d} \right)
$$

The mean is easy. For the error bar we also need $\mat{S}_{ab}$, the covariance between the two times, because an error of the morning is still partly there at noon. The smoother has it for free. On its way back it uses a gain $\mat{G}_k$ for each step, and we only have to multiply the ones in between:

$$
\mat{S}_{ab} = \mat{G}_a \mat{G}_{a+1} \cdots \mat{G}_{b-1} \mat{S}_b, \qquad \mat{G}_k = \mat{P}_k \mat{A}^\top \bar{\mat{P}}_{k+1}^{-1}
$$ (gp-harmonics-eq-between)

where $\mat{A}$ is now the matrix of one step of ten minutes, $\mat{P}_k$ is the covariance of the filter after reading $k$, and $\bar{\mat{P}}_{k+1}$ the one that it expects for the next step.

:::{dropdown} Code: once forward and once back

```python
# user
# (K,), (K,) → notes of the filter, then mean and covariance of every state
@jax.jit
def listen(y, seen):
    data = jnp.where(seen, y, 0.0)[:, None]
    R = jnp.array([[theta["noise"] ** 2]])
    start = jnp.zeros(kernel.state_dim), kernel.initial_covariance()
    # today (gaussx-infer)
    # once forward, and correct where there is a reading
    notes = gi.kalman_filter(A, H, Q, R, data, *start, mask=seen)
    # today (gaussx-infer)
    # once back
    # → (K, D), (K, D, D)
    m, S = gi.rts_smoother(notes, A)
    return notes, m, S


notes, m, S = listen(y, seen)
```
:::

:::{dropdown} Code: the warming at 13:30

```python
# after the slow part: the heights of the hands that change, then their speeds, then
# the steady hands. The first two numbers of each group are hand 0, which we skip
HANDS = 2 * (J + 1)
changing = P + jnp.arange(2, HANDS)
steady = P + 2 * HANDS + jnp.arange(2, HANDS)
turning = jnp.concatenate([changing, steady])
# → (D,)
h_day = jnp.zeros(kernel.state_dim).at[turning].set(H[0, turning])

# steps at 06:30 solar time, which is 12:30 UTC here, and 7 hours later
morning = 75 + 144 * jnp.arange(365)
LAG = 7 * 6
# w = h_dᵀ (m_b − m_a)
# → (365,)
warming = (m[morning + LAG] - m[morning]) @ h_day


# user
# S_ab h_d = G_a … G_{b−1} S_b h_d, from the right to the left
@jax.vmap
def error_bar(a):
    def back(v, k):
        # G_k v = P_k Aᵀ P̄_{k+1}⁻¹ v
        ahead = jnp.linalg.solve(notes.predicted_covs[k + 1], v)
        return notes.filtered_covs[k] @ (A.T @ ahead), None

    b = a + LAG
    steps = a + jnp.arange(LAG)
    between, _ = jax.lax.scan(back, S[b] @ h_day, steps, reverse=True)
    return jnp.sqrt(h_day @ (S[a] + S[b]) @ h_day - 2 * h_day @ between)


# → (365,)
bars = error_bar(morning)
print(warming[181:212].mean(), 1.96 * bars.mean())  # July: 0.35 °C, ± 0.16 °C
```
:::

(gp-harmonics-result)=
## What we get

:::::{figure}
:label: fig-gp-harmonics-split

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "Three stacked curves for two weeks in June: the slow sea, which rises by about one degree, the day, which goes up and down once a day and is strongest around the 11th and 12th, and the rest, which is irregular with a few short peaks. The readings are shown as thin dots behind the slow part"
}
::::

Two weeks from the run on the whole year. The three curves add up to the readings, up to the noise. The hands 0 are drawn with the slow part.
:::::

| Mean warming from 06:30 to 13:30 | Days | Day part, °C | Difference of the readings, °C |
|:--|--:|--:|--:|
| July | 31 | 0.35 | 0.39 |
| December | 31 | 0.05 | 0.01 |
| Wind below 3 m/s | 81 | 0.33 | 0.35 |
| 3 to 5 m/s | 88 | 0.25 | 0.28 |
| 5 to 7 m/s | 85 | 0.16 | 0.14 |
| above 7 m/s | 111 | 0.12 | 0.08 |

The wind is the mean from 06:30 to 16:30, and the model has never seen it. But the day part follows it, because the hands that change can do this within a day. For one single day the 95 % bar is $\pm 0.16$ °C.

Why not simply subtract the two readings? On average this is nearly the same, but the difference also contains what the slow sea and the rest did in these seven hours. In December the Gulf cools, and this hides a part of the warming.

(gp-harmonics-test)=
### Running example: Two looks a day

With a reading every ten minutes we don't really need a model to see the day. A satellite has a harder job. If the sky is clear it gives us two readings, at 01:30 and at 13:30, and we never see the sunrise or the maximum.

So this is the test. In the first half of 2023 the model sees all readings, and there we also fitted its settings. From July on we hide everything except these two looks, and predict the hours between them.

The first thing that we learned is that two looks are not enough:

:::::{figure}
:label: fig-gp-harmonics-phase

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "phase",
  "alt": "Two days in solar time with a reading at 01:30 and one at 13:30. Nine cosines with different sizes, with their maximum between 09:30 and 17:30, go through all readings. A slider picks one of them"
}
::::

Move the maximum. The two looks are half a day apart, so they only see one number of the first harmonic, and a hand has two. This is exact, there is no data in it.
:::::

And the kernel can't help us. It knows that the days repeat, but it depends only on the time **between** two readings. So it has no idea when the water is warmest. A periodic kernel says that there is a clock, and not what time it is.

The state knows it. After half a year with all readings, the steady hands have the right length and the right angle, and we only have to keep turning them. This is what $\sigma_\text{a}$ is for, and it is also the reason why we don't forget the first half in this test.

:::::{figure}
:label: fig-gp-harmonics-looks

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "Six days in August 2023. Dots mark two looks per day, a curve with a band goes through them, and a thin line shows the hidden readings, with sharp peaks of up to 0.9 degrees above the curve on three afternoons. Buttons switch to the same model without the first half, and to straight lines"
}
::::

Real readings, hidden from the model. Switch to "Without the first half" and look at when the curve is highest.
:::::

| Second half of 2023, two looks a day | State | Hidden readings, °C | Warming until 13:30, °C | until 16:30, °C | Inside the 95 % bar |
|:--|--:|--:|--:|--:|--:|
| Straight lines between the looks | — | 0.154 | 0.182 | 0.308 | — |
| Mean day of the first half, plus straight lines | — | 0.137 | 0.143 | 0.239 | — |
| **This page**, $J = 4$, $P = 4$ | 35 | 0.135 | 0.138 | 0.232 | 95 % |
| One cosine, $J = 1$ | 17 | 0.136 | 0.138 | 0.229 | 95 % |
| A Matérn-3/2 for the slow part | 33 | 0.135 | 0.138 | 0.232 | 95 % |
| No steady day, one that forgets after 113 days | 25 | 0.133 | 0.122 | 0.208 | 95 % |
| No day at all | 5 | 0.154 | 0.184 | 0.309 | 74 % |
| This page, but it never saw the first half | 35 | 0.152 | 0.174 | 0.288 | 89 % |

These are typical errors (root mean square). The warming starts at 06:30, which is hidden too, and 16:30 is around the maximum. The last column is for this one. Each model was fitted on the first half. The one in the last row has the settings of this page, but its state starts from nothing in July. For this last row, the exact kernels with the dense formula give the same numbers. The two curves are never more than 0.02 °C apart. So the small state is not the problem here.

:::{dropdown} Code: hide everything but two looks a day

```python
# 01:30 and 13:30 solar time are 07:30 and 19:30 UTC here
step = np.arange(len(y))
first_half = step < 181 * 144
looks = np.isin(step % 144, [45, 117])
hidden = seen & ~first_half & ~looks
# the same filter and smoother, which now see much less in the second half
_, m_test, _ = listen(y, seen & (first_half | looks))
miss = (y - m_test @ H[0])[hidden]
print(np.sqrt(np.mean(miss**2)))  # 0.135 °C
```
:::

What do we learn from this?

- **The first half is worth more than anything else.** Without it, all our work on the kernel is hardly better than a straight line.
- **One cosine is enough for this test.** We expected it to be worse, and it is not. Each model got its own fit, and with one cosine the settings move (the slow part now remembers 48 days). On the readings of the first half it is still 50 nats worse. Two looks half a day apart can't see the second harmonic anyway.
- **The mean day is a strong rival.** It is nearly as good, with ten lines of code. What the GP adds is the error bar, and it is honest: $\pm 0.42$ °C, and 95 % of the days are inside.
- **A better score doesn't mean a better warming.** If the day has no steady part, the fit chooses a memory of 113 days. This version has 13 nats less on the first half, but its warming is better.
- **The calm days are the hard ones.** Below 3 m/s the water really warms by 0.45 °C until 16:30, and the page says 0.29 °C. Above 7 m/s there is no warming at all, and it says 0.17 °C. Two looks don't tell it which day it is, but the wind would.

(gp-harmonics-cost)=
## What it costs

| | Dense formula | Short state |
|:--|--:|--:|
| Work | $N^3 / 3$ | about $K D^3$ |
| To keep, filter only | $N^2$ | $D^2$ |
| To keep, for the way back | $N^2$ | $K D^2$ |
| To keep, one year at 10 minutes | 21.8 GB | 0.52 GB per covariance, and we keep three |
| Time, one year, once forward and once back | not tried | 3.2 s |

The time is from a small cloud machine without a GPU, after the first call. For the fit of the settings we only go forward, but with the slope, and around 100 times per start. This took some minutes. The price of a better prior is in $D^3$: ten harmonics instead of four make $D = 71$, and this is around 8 times as much work.

Three of our 35 numbers do nothing. Hand 0 doesn't turn, so nobody ever sees its second number, but `PeriodicSDE` keeps it to have the same block for every hand. This is one number in the steady day, and two in the day that changes.

(gp-harmonics-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-harmonics-a1), the day has no other input | you see only a few readings per day, and the wind changes | the wind as an input that scales the day |
| [A1](#gp-harmonics-a1), the period is known | tides, with several periods close to each other | one hand per period, as in [6.1](#gp-stream-step-1) |
| [A1](#gp-harmonics-a1), an RBF is right | the sea has fronts, which are not smooth at all | a Matérn, which has a short state without any change |
| [A2](#gp-harmonics-a2), independent noise | very quiet nights, because of the rounding | a rounding likelihood, or a noise that is a bit larger |
| [A1](#gp-harmonics-a1), the readings show the phase | they come at the same one or two hours every day | a stretch with all readings, or a mean day that you know |
| [A3](#gp-harmonics-a3), simple but good enough | sharp shapes ($\ell_\text{d}$ below 0.7 for $J = 4$), long gaps | more harmonics, a larger $P$, and always [Step 5](#gp-harmonics-step-5) |

(gp-harmonics-which)=
## Which one to use

| Your situation | Use |
|:--|:--|
| A long record in time, and something repeats | this page |
| You know the periods, and each one is a pure wave | [6.1](#gp-stream), it is exact |
| You wrote an RBF because it is the default | try a Matérn-3/2 or 5/2 first, it is shorter and exact. Here the Matérn-3/2 even had a better score, by 9 nats |
| You need an RBF, because you compare with a model that has one | $P = 4$, or 6 if you have long gaps |
| Regular steps without gaps, and one map at the end | [5.1](#gp-fft), which can take any kernel |
| A few thousand readings | the dense formula, and no approximation at all |

(gp-harmonics-end)=
## What to take away

The filter needs a short state, and we can give one to nearly every stationary kernel if we change it a bit. For something that repeats we keep a few harmonics, and the prior gets a little too small. For the RBF we take a fraction as its spectrum, and the prior gets a little too large. Both changes are one number that we can turn up, and both can be computed before we see any data.

But the filter will never complain. It gives the exact answer for the prior it got, with a nice error bar. So take two weeks, compute the dense answer once, and count the nats.

And a kernel is not a forecast. It knew that the days repeat, but only the readings could tell it when the water is warm.

::::{dropdown} Words and symbols on this page

:::{glossary}
Harmonic
: A cosine that turns a whole number of times in one period. Harmonic 1 turns once a day, harmonic 2 twice.

Warming
: Here, the day part of the temperature at 13:30 solar time minus the same at 06:30, just before the Sun starts to warm the water.

Nat
: The unit of a log-probability with the natural logarithm. A loss of one nat makes the readings 2.7 times less probable.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $K$, $N$ | steps of ten minutes, and the ones with a reading | — | — |
| $f_\text{s}$, $f_\text{d}$, $f_\text{r}$ | slow part, day, rest | $\mathbb{R}$ | °C |
| $\sigma_\text{s}$, $\sigma_\text{r}$, $\sigma_\varepsilon$ | size of the slow part, of the rest, and of the noise | $\mathbb{R}$ | °C |
| $\sigma_\text{a}$, $\sigma_\text{d}$ | size of the day that is always the same, and of the one that changes | $\mathbb{R}$ | °C |
| $\ell_\text{s}$, $\ell_\text{c}$, $\ell_\text{r}$ | memory of the slow part, of the day that changes, and of the rest | $\mathbb{R}$ | days |
| $\ell_\text{d}$ | how much detail a day can have | $\mathbb{R}$ | — |
| $J$, $q_j^2$ | number of harmonics, and the share of the variance of harmonic $j$ | —, $\mathbb{R}$ | — |
| $\omega_0$ | one turn per day | $\mathbb{R}$ | 1/day |
| $S$, $\tilde{S}$ | spectrum of the kernel, and of the simpler one | $\mathbb{R}$ | °C² day |
| $P$, $E_P$ | order of the fraction, and the first terms of $e^x$ | — | — |
| $s_p$ | roots of the denominator that calm down | $\mathbb{C}$ | 1/day |
| $w$ | warming from 06:30 to 13:30 | $\mathbb{R}$ | °C |
| $\vect{z}_k$, $\vect{m}_k$, $\mat{S}_k$ | state, its mean and its covariance given all readings | $\mathbb{R}^{D}$, $\mathbb{R}^{D}$, $\mathbb{R}^{D \times D}$ | mixed |
| $\mat{F}$, $\mat{A}(\Delta)$, $\mat{Q}$ | drift, one step of length $\Delta$, and its random kicks | $\mathbb{R}^{D \times D}$ | mixed |
| $\mat{P}_\infty$ | covariance of the state before any reading | $\mathbb{R}^{D \times D}$ | mixed |
| $\mat{P}_k$, $\bar{\mat{P}}_{k+1}$, $\mat{G}_k$ | covariance after reading $k$ and before the next one, and the gain of the way back | $\mathbb{R}^{D \times D}$ | mixed |
| $\vect{h}_\text{d}$ | reads the turning hands off the state | $\mathbb{R}^{D}$ | — |
| $\mat{A}$, $\tilde{\mat{A}}$ | covariance of the readings, and the simpler one (only in [Step 5](#gp-harmonics-step-5)) | $\mathbb{R}^{N \times N}$ | °C² |
::::
