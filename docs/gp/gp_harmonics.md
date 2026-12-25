---
title: "9.5 · State space: truncated harmonics and a rational RBF"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.5 Truncated harmonics"
description: "A buoy in the Gulf of Mexico measures the water every ten minutes for a year, and we want to know how much of each reading is only the Sun of that day. The kernels that we would write down, a repeating day and a smooth background, have no short state. We cut one after a few cosines, make the spectrum of the other a fraction, and check what this costs."
label: "gp-harmonics"
date: "2026-12-25"
keywords: ["Gaussian processes", "state space", "periodic kernel", "RBF kernel", "harmonics", "Kalman filter", "sea surface temperature", "diurnal warming", "pyrox-ssm", "gaussx"]
---

+++ {"part": "abstract"}

A Kalman filter reads a long record in one pass, but only if the kernel fits in a short state. Two of the most popular kernels don't: the periodic one and the RBF. In this tutorial we change both a little so that they do. The periodic kernel is a sum of infinitely many cosines, and we keep the first few. The RBF has a spectrum that is not a fraction of two polynomials, and we replace it by one that is. The first change makes the prior a bit too small and the second one makes it a bit too large, and in both cases one number says by how much. We use it on a year of water temperatures from a buoy, 52,210 readings, to separate the warming of each day from the slow sea below it, with a state of 25 numbers.

+++

:::{admonition} This is a draft, to judge the format
:class: warning

The readings, the equations and the code are real, and we ran the code on the whole year. The figures are computed too, but **with first guesses for the settings**, because we did not fit them properly yet. The one figure in a dashed frame marked **FILLER** shows invented numbers, and ▢▢ stands for a result that we don't have yet. The RBF as a short state [is not in our libraries](#gp-harmonics-build), so this page brings its own version. The links to 9.1 and 9.4 don't work yet, because these are drafts too.
:::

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

The slow part is an RBF, the rest is an exponential kernel, and the day is a periodic kernel times a Matérn-3/2:

$$
k_\text{s}(\tau) = \sigma_\text{s}^2 \exp\left( -\frac{\tau^2}{2 \ell_\text{s}^2} \right), \qquad k_\text{r}(\tau) = \sigma_\text{r}^2 \exp\left( -\frac{\tau}{\ell_\text{r}} \right)
$$ (gp-harmonics-eq-slow)

$$
k_\text{d}(\tau) = \sigma_\text{d}^2 \underbrace{\exp\left( -\frac{2 \sin^2(\pi \tau)}{\ell_\text{d}^2} \right)}_{\text{repeats every day}} \underbrace{\left( 1 + \frac{\sqrt{3} \tau}{\ell_\text{c}} \right) \exp\left( -\frac{\sqrt{3} \tau}{\ell_\text{c}} \right)}_{\text{forgets over some days}}
$$ (gp-harmonics-eq-day)

where $\tau = |t - t'|$ is the time between two readings, the $\sigma$ are sizes, $\ell_\text{s}$, $\ell_\text{c}$ and $\ell_\text{r}$ are memories in days, and $\ell_\text{d}$ has no unit and says how much detail one day can have.
:::

:::{aside}
**A1 breaks** when the wind changes. The warming of tomorrow is then not like the one of today, and the day part needs some days to notice it.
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

Our first guesses are $\sigma_\text{s} = 0.8$ °C with $\ell_\text{s} = 7$ days, $\sigma_\text{d} = 0.3$ °C with $\ell_\text{d} = 1$ and $\ell_\text{c} = 10$ days, $\sigma_\text{r} = 0.18$ °C with $\ell_\text{r} = 0.3$ days, and $\sigma_\varepsilon = 0.055$ °C. They are close to what a quick fit to the hourly readings of two months gives. Only the shape is different: this fit wanted a day that is even softer, with $\ell_\text{d}$ at the largest value that we allowed, which was 3.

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

For $\ell_\text{d} = 1$ we leave out 1.9 % of the variance with $J = 2$, and 0.02 % with $J = 4$. For $\ell_\text{d} = 0.3$ even $J = 10$ leaves out 0.2 %. A simple rule is to start with $J \approx 3 / \ell_\text{d}$ and then look at the sum.

These frequencies are fixed, and we did not have to draw them. This is the difference to random features. [9.4](#gp-features) compares the two in general, also for more than one dimension.

(gp-harmonics-step-3)=
### Step 3: Each cosine is a hand that turns

Uses [Eq. %s](#gp-harmonics-eq-cut).

We know from [6.1](#gp-stream-step-1) what to do with a cosine. We store the tip of a clock hand $(a_j, b_j)$ instead of an amplitude and a phase, and a step of length $\Delta$ is a small turn:

$$
\begin{bmatrix} a_j \\ b_j \end{bmatrix} \leftarrow \begin{bmatrix} \cos j \omega_0 \Delta & -\sin j \omega_0 \Delta \\ \sin j \omega_0 \Delta & \cos j \omega_0 \Delta \end{bmatrix} \begin{bmatrix} a_j \\ b_j \end{bmatrix}
$$ (gp-harmonics-eq-turn)

where both numbers start as independent draws from $\mathcal{N}(0, \sigma_\text{d}^2 q_j^2)$. The covariance of $a_j$ with itself after a time $\tau$ is then $\sigma_\text{d}^2 q_j^2 \cos(j \omega_0 \tau)$, exactly one term of the sum. So [Eq. %s](#gp-harmonics-eq-cut) is $J + 1$ hands, where hand 0 doesn't turn.

But a hand that only turns makes every day the same, forever. This is what the second factor in [Eq. %s](#gp-harmonics-eq-day) is for. A product of two kernels is again a short state, with one number for each pair. The Matérn-3/2 has two numbers (a value and its speed), so each hand gets four:

$$
\mat{F}_\text{d} = \mat{F}_\text{c} \otimes \mat{I} + \mat{I} \otimes \mat{F}_\text{hands}
$$ (gp-harmonics-eq-product)

where $\mat{F}$ is the [drift matrix](#gp-state-space-eq-sde) of each part. With $J = 4$ the day has $4 (J + 1) = 20$ numbers. Each hand can now slowly change its length and its angle, which means that the day can get warmer, or have its maximum later.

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

It is important to cut the series of $e^{x}$ and not the one of $e^{-x}$. The second one has changing signs, and after some terms it gives us a negative variance.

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

where $s = i \omega$, the constant $c$ collects what is left, and the $s_p$ are roots of the left side. If $s_p$ is a root then $-s_p$ is one too, and from each pair we take the one with a negative real part. This one is the system that calms down by itself, the other one explodes. The $P$ coefficients of $a(s)$ are the last row of $\mat{F}_\text{s}$, and the state is $f_\text{s}$ with its first $P - 1$ derivatives.

If we measure time in units of $\ell_\text{s}$, then the roots depend only on $P$. So this has to be done once for every $P$, and never again while we fit the settings.

:::{admonition} Why not just a smoother Matérn?
:class: note

The Matérn kernels become an RBF too, if we make them smoother and smoother. But this is slow. With three numbers in the state, the largest gap between a Matérn-5/2 and the RBF is 8.4 %, and with $P = 3$ it is 4.5 %. With six numbers it is 4.0 % against 0.3 %. The Matérn takes the same root six times, and we are free to put the roots at better places.

There are also better fractions than one over a polynomial. @sarkka2014 study how fast this converges.
:::

:::{dropdown} Code: the RBF as a short state

This class is not in gaussx yet, but it runs. The first function has no settings in it, and the class only stretches the time and scales the size.

```python
import math

import equinox as eqx
import gaussx_infer as gi
import scipy.linalg as sl


# the pieces for σ = 1 and ℓ = 1, once per P, with plain NumPy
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


# proposed (gaussx-infer)
class RBFSDE(gi.SDEKernel):
    variance: jax.Array
    lengthscale: jax.Array
    order: int = eqx.field(static=True, default=4)

    @property
    def state_dim(self):
        return self.order

    # S̃(ω) = σ² √(2π) ℓ / E_P(ω²ℓ²/2)
    def sde_params(self):
        F, L, q, P_inf = rational_rbf(self.order)
        ell, var = self.lengthscale, self.variance
        H = jnp.eye(self.order)[:1]
        # time runs in units of ℓ, so only F and the kicks change with it
        kicks = var * q / ell * jnp.eye(1)
        return gi.SDEParams(F / ell, jnp.asarray(L), H, kicks, var * P_inf)
```
:::

:::{dropdown} Code: the whole model as one state

```python
from pyrox_ssm import MaternSDE, PeriodicSDE, ProductSDE, SumSDE

# Shapes: K = 52,560 steps of 10 minutes, D = 25 numbers in the state
STEP = 1 / 144  # days
J, P = 4, 4
# first guesses: sizes in °C, memories in days, no unit for the shape
theta = {"slow": 0.8, "slow_memory": 7.0, "day": 0.3, "shape": 1.0}
theta |= {"change": 10.0, "rough": 0.18, "rough_memory": 0.3, "noise": 0.055}


# user
# f(t) = slow(t) + day(t) + rough(t)
def sea(theta):
    slow = RBFSDE(theta["slow"] ** 2, theta["slow_memory"], order=P)
    # today (pyrox-ssm)
    # k̃(τ) = Σ_{j ≤ J} q_j² cos(j ω₀ τ), with one turn per day
    clock = PeriodicSDE(theta["day"] ** 2, theta["shape"], 1.0, n_harmonics=J)
    # today (pyrox-ssm)
    # the hands may change their length and their phase over some days
    day = ProductSDE(MaternSDE(1.0, theta["change"], order=1), clock)
    rough = MaternSDE(theta["rough"] ** 2, theta["rough_memory"], order=0)
    return SumSDE((slow, day, rough))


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

We know now that the day is 0.02 % too small with $J = 4$, and the background 1.7 % too large with $P = 4$. Is this a lot? The kernel alone can't tell us, because it depends on what the readings can see. So, as in [9.1](#gp-lowrank-step-6), we take a piece of the record that is short enough for the dense formula, and compute how far the two priors are from each other for exactly these readings:

$$
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \left( \mathrm{tr}(\tilde{\mat{A}}^{-1} \mat{A}) - N + \log \frac{\det \tilde{\mat{A}}}{\det \mat{A}} \right)
$$ (gp-harmonics-eq-kl)

where $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$ is the covariance of the readings under the kernel that we meant, and $\tilde{\mat{A}}$ the one under the simpler one. It is the number of {term}`nats <Nat>` that we lose on average if the first one is true and we use the second one. Below one nat nobody could tell the two apart from these readings.

:::::{figure}
:label: fig-gp-harmonics-nats

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "nats",
  "alt": "Nats lost against the number of harmonics or the size of the state, on a logarithmic axis. The harmonics fall from 108 nats to 0.07 with four. The rational RBF falls from 130 to 1.2 with two numbers and 0.05 with four"
}
::::

Two weeks in June with 1,996 readings, one change at a time. The other part of the kernel is exact.
:::::

There is something to learn from the two curves. With $J = 2$ the kernel misses only 1.9 % of the day, and it costs 14 nats. With $P = 2$ the background is 14 % too large, and it costs 1.2 nats. So **the size of the gap doesn't tell you the damage**. The third harmonic is a sharp line in the spectrum. At this frequency the prior that we meant expects around 30 times more than what is left without it, and two weeks are enough to see such a line. The extra variance of the RBF is spread over slow changes, where the factor is 1.5 and not 30, and where two weeks contain only a few waves to judge by. For faster changes it disappears below the rest $f_\text{r}$.

And to be fair, for the slow part a Matérn-3/2 with two numbers costs 1.1 nats, about the same as our RBF with $P = 2$. With a reading every ten minutes, these data hardly see which smooth kernel we took. This is different when we have to fill long gaps.

What about the answer? With $J = 4$ the posterior mean of these two weeks moves by less than 0.001 °C, and the same is true for $P = 4$. Even with $J = 2$ it moves by 0.004 °C only, because there are readings everywhere.

:::{admonition} It adds up
:class: note

These are nats for two weeks. A longer record sees more, and we expect that the loss grows about in proportion to its length. For the whole year this would be 26 times as much, so 1.9 nats for $J = 4$ and 360 nats for $J = 2$. We can't check it with the dense formula, and this is the reason why we take $J = 4$ and not $J = 3$.
:::

(gp-harmonics-step-6)=
### Step 6: Filter, smooth, and take the day out

Uses [A2](#gp-harmonics-a2).

From here on nothing is new. The three parts are stacked in one state $\vect{z}_k \in \mathbb{R}^{D}$ with

$$
D = \underbrace{P}_{\text{slow}} + \underbrace{4 (J + 1)}_{\text{day}} + \underbrace{1}_{\text{rest}} = 25
$$ (gp-harmonics-eq-size)

and we run the [Kalman filter](#gp-stream-step-4) forward and the smoother back. This gives us a mean $\vect{m}_k$ and a covariance $\mat{S}_k$ of the state for each step, given **all** readings.

Since the parts have their own places in the state, we can read each of them alone. And we can read off more than this. The hands at sunrise already know what the day will look like, because we only have to turn them. Let $\vect{h}_\text{d}$ be the vector that adds up the heights of hands 1 to $J$. We leave out hand 0, because it doesn't turn. It is just another slow part, and the readings can't tell it from $f_\text{s}$. The warming from just before sunrise (06:30 solar time) to the pass of the satellite, $\delta = 7$ hours later, is

$$
w_k = \vect{h}_\text{d}^\top \mat{A}(\delta) \vect{z}_k - \vect{h}_\text{d}^\top \vect{z}_k = \vect{h}_\text{w}^\top \vect{z}_k
$$ (gp-harmonics-eq-warming)

$$
w_k \mid \vect{y} \sim \mathcal{N}\left( \vect{h}_\text{w}^\top \vect{m}_k, \; \vect{h}_\text{w}^\top \mat{S}_k \vect{h}_\text{w} \right)
$$

where $\mat{A}(\delta) = e^{\mat{F} \delta}$ moves the state by seven hours. We leave out the random kicks in these seven hours. They are tiny, because the hands change over days: the mean differs by 0.002 °C at most from the one with the kicks.

:::{dropdown} Code: once forward and once back

```python
# user
# (K,), (K,) → score, and mean and covariance of the state at every step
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
    return notes.log_likelihood, m, S


score, m, S = listen(y, seen)
```

On one week of readings the score, the mean and the error bar agree with the dense formula for the same simpler kernel to ten digits or more.
:::

:::{dropdown} Code: the warming at 13:30

```python
# after the slow part come 2 (J + 1) values of the hands, and then their speeds.
# We leave out hand 0, which doesn't turn
hands = P + jnp.arange(2, 2 * (J + 1))
# H reads the sum of the heights, here only of hands 1 to J
# → (D,)
h_day = jnp.zeros(kernel.state_dim).at[hands].set(H[0, hands])

# steps between just before sunrise and the satellite, 06:30 and 13:30 solar time
LAG = 7 * 6
# A⁷ʰ moves the hands on to 13:30, if nothing kicks them
# → (D, D)
A_lag = kernel.discretise(jnp.asarray(LAG * STEP))[0]
# w(t) = day(t + 7 h) − day(t), read off one state
# → (D,)
h_warm = h_day @ A_lag - h_day
# → (K,), (K,)
warming = m @ h_warm
error_bar = jnp.sqrt(jnp.einsum("d, kde, e -> k", h_warm, S, h_warm))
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
  "alt": "Three stacked curves for two weeks in June: the slow sea, which rises by about half a degree, the day, which goes up and down once a day and gets weaker at the end, and the rest, which is irregular. The readings are shown as thin dots behind the slow part"
}
::::

Two weeks from the run on the whole year, with first guesses for the settings. The three curves add up to the readings, up to the noise. Hand 0 is drawn with the slow part.
:::::

With the guessed settings, the mean warming at 13:30 is 0.37 °C in July and 0.02 °C in December. On the 68 calm days (below 3 m/s) it is 0.31 °C, and on the 114 windy ones (above 7 m/s) it is 0.12 °C. The error bar of one day is around 0.08 °C. If we just subtract the reading of 06:30 from the one of 13:30, we get 0.35 and 0.08 °C. So our day part is too lazy: it remembers for ten days, and the wind changes faster than this. What it misses goes into the rest $f_\text{r}$. A shorter memory $\ell_\text{c}$ would help, and the fit has to decide this.

| Setting | Symbol | First guess | Best value | Unit |
|:--|:--|--:|--:|:--|
| Size and memory of the slow part | $\sigma_\text{s}$, $\ell_\text{s}$ | 0.8, 7 | ▢▢ | °C, days |
| Size and shape of the day | $\sigma_\text{d}$, $\ell_\text{d}$ | 0.3, 1 | ▢▢ | °C, — |
| How long a day is remembered | $\ell_\text{c}$ | 10 | ▢▢ | days |
| Size and memory of the rest | $\sigma_\text{r}$, $\ell_\text{r}$ | 0.18, 0.3 | ▢▢ | °C, days |
| Noise | $\sigma_\varepsilon$ | 0.055 | ▢▢ | °C |

(gp-harmonics-test)=
### Two looks a day

With a reading every ten minutes we don't really need a model to see the day. A satellite has a harder job. If the sky is clear it gives us two readings, at 01:30 and at 13:30, and we never see the sunrise or the maximum.

So this is the test. We learn the settings from the first half of the year with all readings. In the second half we hide everything except these two looks, and predict the warming. Then we compare with what the buoy really measured.

:::::{figure}
:label: fig-gp-harmonics-looks

::::{anywidget} figures/harmonics.mjs
:css: figures/start.css

{
  "figure": "looks",
  "alt": "Filler: five invented days with two readings per day, a curve through them with its band, and the hidden readings as a thin line"
}
::::

**FILLER.** With two looks a day, the shape between them has to come from the prior. Here a wrong $J$ should hurt.
:::::

| Second half of 2023, two looks a day | State | Error of the warming, °C | Inside the 95 % bar |
|:--|--:|--:|--:|
| The mean day of each month | — | ▢▢ | — |
| Reading at 13:30 minus reading at 01:30 | — | ▢▢ | — |
| One cosine, $J = 1$ | 13 | ▢▢ | ▢▢ % |
| This page, $J = 4$, $P = 4$ | 25 | ▢▢ | ▢▢ % |
| The same with a Matérn-3/2 for the slow part | 23 | ▢▢ | ▢▢ % |
| The dense formula with the true kernels, some weeks only | — | ▢▢ | ▢▢ % |

(gp-harmonics-build)=
## What has to be built first

The periodic half is there. For the RBF we need one new class, and we found some smaller things on the way.

| Piece | Today | To build |
|:--|:--|:--|
| Periodic kernel with $J$ harmonics | `PeriodicSDE` in gaussx-infer | — |
| Harmonics that change | `ProductSDE`, `QuasiPeriodicSDE` | — |
| **RBF with $P$ numbers** | — | `RBFSDE` in gaussx-infer, as in [Step 4](#gp-harmonics-step-4), also exported by pyrox-ssm |
| How large to take $J$ and $P$ | a rule of thumb in the docstring of `PeriodicSDE` | a small function that returns the share left out, or the variance too much |
| Hand 0 | two numbers, and the second one is never seen | one number is enough. With a Matérn-3/2 this saves 2 of our 25 |
| The kicks $\mat{Q}$ of a very smooth part | $\mat{P}_\infty - \mat{A} \mat{P}_\infty \mat{A}^\top$ | the same from one matrix exponential (`discretize_mfd`), because for a short step the difference is mostly rounding |

The last row doesn't hurt the filter, since it only adds $\mat{Q}$. But there is a limit for $P$ here. The numbers in the state are derivatives, and they have very different sizes. The condition number of $\mat{P}_\infty$ is 130 for $P = 4$, 20,000 for $P = 6$, and 7 million for $P = 8$. So we would stop at 6, and at 4 in single precision.

(gp-harmonics-cost)=
## What it costs

| | Dense formula | Short state |
|:--|--:|--:|
| Work | $N^3 / 3$ | about $K D^3$ |
| To keep, filter only | $N^2$ | $D^2$ |
| To keep, for the way back | $N^2$ | $K D^2$ |
| To keep, one year at 10 minutes | 21.8 GB | 0.26 GB per covariance stored |
| Time, one year, once forward and once back | not tried | 2.5 s |

The time is from a small cloud machine without a GPU, after the first call. The price of a better prior is in $D^3$: ten harmonics instead of four make $D = 49$, and this is around 7 times as much work.

(gp-harmonics-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-harmonics-a1), the day changes slowly | the wind changes from one day to the next | a shorter memory $\ell_\text{c}$, or the wind as an input that scales the day |
| [A1](#gp-harmonics-a1), the period is known | tides, with several periods close to each other | one hand per period, as in [6.1](#gp-stream-step-1) |
| [A1](#gp-harmonics-a1), an RBF is right | the sea has fronts, which are not smooth at all | a Matérn, which has a short state without any change |
| [A2](#gp-harmonics-a2), independent noise | very quiet nights, because of the rounding | a rounding likelihood, or a noise that is a bit larger |
| [A3](#gp-harmonics-a3), simple but good enough | sharp shapes ($\ell_\text{d}$ below 0.3), long gaps | more harmonics, a larger $P$, and always [Step 5](#gp-harmonics-step-5) |

(gp-harmonics-which)=
## Which one to use

| Your situation | Use |
|:--|:--|
| A long record in time, and something repeats | this page |
| You know the periods, and each one is a pure wave | [6.1](#gp-stream), it is exact |
| You wrote an RBF because it is the default | try a Matérn-3/2 or 5/2 first, it is shorter and exact |
| You need an RBF, because you compare with a model that has one | $P = 4$, or 6 if you have long gaps |
| Regular steps without gaps, and one map at the end | [5.1](#gp-fft), which can take any kernel |
| A few thousand readings | the dense formula, and no approximation at all |

(gp-harmonics-end)=
## What to take away

The filter needs a short state, and we can give one to nearly every stationary kernel if we change it a bit. For something that repeats we keep a few harmonics, and the prior gets a little too small. For the RBF we take a fraction as its spectrum, and the prior gets a little too large. Both changes are one number that we can turn up, and both can be computed before we see any data.

But the filter will never complain. It gives the exact answer for the prior it got, with a nice error bar. So take two weeks, compute the dense answer once, and count the nats.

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
| $\sigma_\text{s}$, $\sigma_\text{d}$, $\sigma_\text{r}$, $\sigma_\varepsilon$ | their sizes, and the noise | $\mathbb{R}$ | °C |
| $\ell_\text{s}$, $\ell_\text{c}$, $\ell_\text{r}$ | memory of the slow part, of the shape of a day, and of the rest | $\mathbb{R}$ | days |
| $\ell_\text{d}$ | how much detail a day can have | $\mathbb{R}$ | — |
| $J$, $q_j^2$ | number of harmonics, and the share of the variance of harmonic $j$ | —, $\mathbb{R}$ | — |
| $\omega_0$ | one turn per day | $\mathbb{R}$ | 1/day |
| $S$, $\tilde{S}$ | spectrum of the kernel, and of the simpler one | $\mathbb{R}$ | °C² day |
| $P$, $E_P$ | order of the fraction, and the first terms of $e^x$ | — | — |
| $s_p$ | roots of the denominator that calm down | $\mathbb{C}$ | 1/day |
| $\vect{z}_k$, $\vect{m}_k$, $\mat{S}_k$ | state, its mean and its covariance given all readings | $\mathbb{R}^{D}$, $\mathbb{R}^{D}$, $\mathbb{R}^{D \times D}$ | mixed |
| $\mat{F}$, $\mat{A}(\Delta)$, $\mat{Q}$ | drift, one step of length $\Delta$, and its random kicks | $\mathbb{R}^{D \times D}$ | mixed |
| $\mat{P}_\infty$ | covariance of the state before any reading | $\mathbb{R}^{D \times D}$ | mixed |
| $\vect{h}_\text{d}$, $\vect{h}_\text{w}$ | read the day, and the warming, off the state | $\mathbb{R}^{D}$ | — |
| $\mat{A}$, $\tilde{\mat{A}}$ | covariance of the readings, and the simpler one (only in [Step 5](#gp-harmonics-step-5)) | $\mathbb{R}^{N \times N}$ | °C² |
::::
