---
title: "4.1 · A Markov chain: every reading is an addition"
subtitle: "Gaussian processes · the precision form"
short_title: "4.1 A Markov chain"
description: "One buoy in the tropical Atlantic that went silent for 172 days, and a satellite that kept looking: why the precision of a daily temperature has only three diagonals, and why learning from a reading is an addition."
label: "gp-chain"
date: "2026-12-25"
keywords: ["Gaussian processes", "precision matrix", "Markov chain", "AR(1)", "data fusion", "sea surface temperature", "PIRATA", "gaussx"]
---

+++ {"part": "abstract"}

If you know the temperature of the sea yesterday and tomorrow, then last month has nothing to add about today. A covariance matrix cannot show you this, because all days vary together and every entry is filled. Its inverse, the precision, shows it at once: it has three diagonals, and the rest is exactly zero. In this form a new reading is one number added to the diagonal, and so is a second instrument. We use it to fuse a buoy with a satellite, and to look into the 172 days on which the buoy was silent. Then we hide good days in the other years since 1998 to see how far we can trust it: up to three months the satellite hardly helps, and over half a year it does.

+++

(gp-chain-problem)=
## The problem

In chapter 3 we described a Gaussian process with its covariance, which says how much every pair of readings varies together. This gave us a full matrix, and conditioning on the data meant solving with it. We could only avoid the big matrix when the readings filled [a complete table](#gp-grid), and then one silent thermometer was already a problem.

In this chapter we describe the same Gaussian with the inverse of that matrix. It asks a different question: not "do these two days vary together?" but "do they still have something to tell each other, once I know all the other days?" For a lot of records the answer is no for almost every pair.

### Running example: One buoy, one satellite and a long silence

At 15° N, 38° W, in the trade winds halfway between Africa and the Caribbean, a buoy of the PIRATA array [@bourles2019] measures the temperature of the sea one metre below the surface. We take its daily means for 2012 and 2013. On 24 December 2012 the record stops, and it only starts again on 14 June 2013.

A satellite passes over the same place every night. It sees the surface in the infrared [@saha2016pathfinder], so it needs a clear sky, and it is a lot less exact than a thermometer in the water. But it was there during the silence.

::::{figure}
:label: fig-gp-chain-data

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Two years of daily temperature at one buoy, between 24 and 28.4 °C with a clear yearly cycle, and a gap from December 2012 to June 2013. Seventy-two satellite readings are scattered around and mostly below the buoy, twenty of them in the gap"
}
:::

The real readings. Switch to "Without the season" to see the part that we model on this page.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Days, 1 January 2012 to 31 December 2013 | $N$ | 731 | — |
| Days with a reading from the buoy | $N_\text{b}$ | 559 | — |
| Silent days, all in one piece | | 172 | — |
| Clear nights from the satellite | $N_\text{s}$ | 72 | — |
| of these, during the silence | | 20 | — |
| of these, together with the buoy | | 52 | — |
| Satellite minus buoy on the shared days, mean and spread | | −0.55, 0.43 | °C |

The season is easy: it comes back every year. We fit a yearly and a half-yearly wave to all 8,023 days that this buoy measured from 1998 to 2023, and take them off. What is left is the {term}`anomaly <Anomaly>`, for example a sea that is 0.5 °C warmer than it usually is in March. We also take off the 0.55 °C by which the satellite reads colder.

We want three things: the anomaly on every day with an error bar, a fair way to weigh a good instrument against a poor one, and the settings of the model.

:::{dropdown} Code: download the buoy and the satellite

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap"
BUOY = "/tabledap/pmelTaoDySst.csvp?time,T_25&station=%2215n38w%22"
BUOY += "&time%3C2024-01-01"
NIGHT = "/griddap/nceiPH53sstn1day.csvp"
# two years, one pixel
WHERE = "[(2012-01-01):1:(2013-12-31T12:00:00Z)][(15.0)][(-38.0)]"

# daily means at 1 m, °C, 1998 to 2023
buoy = pd.read_csv(ERDDAP + BUOY)
buoy = buoy.set_axis(["time", "temp"], axis=1).dropna()
buoy = buoy.set_index(pd.to_datetime(buoy["time"]).dt.date)["temp"]
# the satellite's pixel over the buoy, every night (this takes a few minutes)
url = f"{NIGHT}?sea_surface_temperature{WHERE},quality_level{WHERE}"
night = pd.read_csv(ERDDAP + url)
night.columns = ["time", "lat", "lon", "temp", "quality"]
night = night.set_index(pd.to_datetime(night["time"]).dt.date)
night = night["temp"][night["quality"] >= 4]
```
:::

:::{dropdown} Code: from temperatures to anomalies

```python
# Shapes: N = 731 days
N = 731
days = pd.date_range("2012-01-01", periods=N).date


# user
# mean, yearly and half-yearly wave: the usual season
# (A,) → (A, 5)
def waves(dates):
    start = pd.Timestamp("2012-01-01")
    angle = 2 * np.pi * (pd.to_datetime(dates) - start).days.to_numpy() / 365.25
    pairs = [f(k * angle) for k in (1, 2) for f in (np.cos, np.sin)]
    return np.stack([np.ones(len(angle)), *pairs], axis=1)


amounts = np.linalg.lstsq(waves(buoy.index), buoy.to_numpy(), rcond=None)[0]
season = pd.Series(waves(days) @ amounts, index=days)
# anomalies, with NaN on a day without a reading
# (N,), (N,)
y_buoy = (buoy.reindex(days) - season).to_numpy()
y_night = (night.reindex(days) - season).to_numpy()
# the satellite reads colder: take off the mean difference of the shared days
y_night = y_night - np.nanmean(y_night - y_buoy)
print(np.isfinite(y_buoy).sum(), np.isfinite(y_night).sum())  # 559 72
```
:::

(gp-chain-idea)=
## The idea

**ELI5: the queue.** You stand in a long queue in the dark, and everybody holds hands with the person in front and the person behind. You want to know where you are. If your two neighbours tell you where they stand, you know it almost exactly, and somebody ten places further ahead cannot add anything. This doesn't mean that they have nothing to do with you. If they take a big step, the pull arrives at your hand as well, but it has to come **through** your neighbours.

So there are two ways to describe the queue. "How much do two people move together?" gives a number for every pair. "Who holds whose hand?" gives a very short list. The first is the covariance and the second is the precision.

And now somebody with a torch calls out where person 17 stands. The list of hands doesn't change, we only write a note next to person 17. A second torch is a second note.

:::{prf:algorithm} Learn from readings by adding
:label: gp-chain-alg

**Input:** readings from one or more instruments with known noises, and the size and the memory of the anomaly.

1. Write the precision of the chain, with three diagonals ([Step 1](#gp-chain-step-1)).
2. For every reading, add one number to the diagonal and one to a vector ([Step 3](#gp-chain-step-3)). Do this for each instrument ([Step 4](#gp-chain-step-4)).
3. Sweep forward and back once for the best guess ([Step 5](#gp-chain-step-5)).
4. On the way back, collect the error bars ([Step 6](#gp-chain-step-6)).
5. Read the score off the same sweep ([Step 7](#gp-chain-step-7)).

**Output:** the exact posterior and the exact score, with a cost that grows with $N$ and not with $N^3$.
:::

(gp-chain-model)=
## The model

:::{prf:assumption} The sea remembers one day
:label: gp-chain-a1
:enumerator: A1

Let's assume that the anomaly $f_t$ on day $t = 1, \dots, N$ is a part of yesterday's anomaly plus a random kick:

$$
f_{t+1} = \rho f_t + q_t
$$ (gp-chain-eq-chain)

$$
q_t \sim \mathcal{N}(0, \sigma_q^2)
$$

$$
\rho = e^{-1 / \tau}
$$

$$
\sigma_q^2 = \sigma^2 (1 - \rho^2)
$$

where $\tau$ is the memory in days, $\rho$ the part that is left after one day, $\sigma$ the usual size of the anomaly in °C and $\sigma_q$ the size of a kick. The first day is $f_1 \sim \mathcal{N}(0, \sigma^2)$. A sequence in which tomorrow depends on the past only through today is a {term}`Markov chain <Markov chain>`.
:::

:::{aside}
**A1 breaks** when today's value is not enough to know where things are going, for example if the temperature has a trend. Then the chain has to carry [more than one number](#gp-chain-breaks).
:::

This is old physics. The upper ocean is a thick layer of water that gets heated and cooled by the weather, a bit differently every day, and it slowly gives an extra degree back to the air. Hasselmann's idea was to treat the weather as random kicks, and together with Frankignoul he showed that this explains a lot of how the temperature of the sea surface varies [@frankignoul1977]. For a layer of 40 m that loses 30 W/m² for each extra degree, the memory is

$$
\tau = \frac{\rho_\text{w} c_\text{w} h_\text{mix}}{\lambda_\text{air}} = \frac{4.1 \times 10^6 \cdot 40}{30} \text{ s} \approx 63 \text{ days}
$$ (gp-chain-eq-physics)

where $\rho_\text{w} c_\text{w}$ is the heat that one cubic metre of sea water takes up per degree, in J/(m³ °C), $h_\text{mix}$ the depth of the layer and $\lambda_\text{air}$ the loss. The layer is thicker in winter than in summer, and currents and eddies carry the warm water away too, so this is only a first idea. But we expect months, and not days or years.

It is also a Gaussian process that we have met before. If we follow the chain for $d$ days, the correlation is $\rho^d$, so the covariance of two days is

$$
k(t, t') = \sigma^2 e^{-|t - t'| / \tau}
$$ (gp-chain-eq-kernel)

This is the exponential kernel, or Matérn-1/2, the one that [won on the cable at 110° W](#gp-grid-kernels). We don't approximate anything on this page. We only write the same process in another way.

:::{prf:assumption} Each reading is one day plus its own noise
:label: gp-chain-a2
:enumerator: A2

$$
y_n = f_{t_n} + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_n^2)
$$ (gp-chain-eq-reading)

where $t_n$ is the day of reading $n$. The errors are independent, and $\sigma_n$ is $\sigma_\text{b}$ for the buoy and $\sigma_\text{s}$ for the satellite.
:::

:::{aside}
**A2 breaks** when errors last longer than a day. Saharan dust makes an infrared satellite read too cold, and a cloud of dust can stay for several days.
:::

Until we fit them, we use first guesses for the settings: $\sigma = 0.3$ °C, $\tau = 30$ days, $\sigma_\text{b} = 0.05$ °C and $\sigma_\text{s} = 0.45$ °C.

(gp-chain-step-1)=
### Step 1: Write the chain, and the matrix is already inverted

Uses [A1](#gp-chain-a1).

The usual way would be to fill the covariance with [Eq. %s](#gp-chain-eq-kernel) and to invert it. We don't need to. The chain is a product of small Gaussians, one for each step, so its logarithm is a sum over **pairs of neighbours**:

$$
\log p(\vect{f}) = -\frac{1}{2} \left( \frac{f_1^2}{\sigma^2} + \sum_{t=1}^{N-1} \frac{(f_{t+1} - \rho f_t)^2}{\sigma_q^2} \right) + \mathrm{const}
$$ (gp-chain-eq-sum)

where $\vect{f} \in \mathbb{R}^{N}$ holds the anomalies of all days. Every Gaussian with mean zero can be written as $-\frac{1}{2} \vect{f}^\top \gmat{\Lambda} \vect{f}$, where $\gmat{\Lambda} \in \mathbb{R}^{N \times N}$ is its {term}`precision matrix <Precision matrix>`. So we only have to expand the squares and sort the terms:

- $f_t f_{t+1}$ appears once, in the step from $t$ to $t + 1$, with $-\rho / \sigma_q^2$ on each side of the diagonal.
- $f_t^2$ appears twice, as the end of one step and as the start of the next one. This gives $(1 + \rho^2) / \sigma_q^2$.
- The first and the last day have only one neighbour, and they get $1 / \sigma_q^2$.

:::{important} The precision of a Markov chain
$$
\gmat{\Lambda} = \frac{1}{\sigma_q^2} \begin{bmatrix} 1 & -\rho & & & \\ -\rho & 1 + \rho^2 & -\rho & & \\ & \ddots & \ddots & \ddots & \\ & & -\rho & 1 + \rho^2 & -\rho \\ & & & -\rho & 1 \end{bmatrix}
$$ (gp-chain-eq-precision)

Everything that is not written is exactly zero, since two days that are not neighbours never meet in [the sum](#gp-chain-eq-sum).
:::

::::{figure}
:label: fig-gp-chain-matrices

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "matrices",
  "alt": "Two matrices of the same twelve days. The covariance on the left is filled everywhere and fades away from the diagonal. The precision on the right has a positive diagonal, a negative one on each side, and zeros everywhere else"
}
:::

The same twelve days, written twice. Tap a cell to read both numbers. Make the memory longer: the covariance fills up, and the precision keeps its three diagonals.
::::

For our 731 days the covariance has 534,361 entries. The precision has 731 numbers on the diagonal and 730 next to it.

:::{dropdown} Code: the prior

```python
import gaussx_linalg as gl
import pyrox_gauss as pg

# first guesses: size and noises in °C, memory in days
theta = {"size": 0.3, "memory": 30.0, "noise_buoy": 0.05, "noise_night": 0.45}


# user
# ρ = exp(−1 / τ),  Λ = tridiag(−ρ, 1 + ρ², −ρ) / σ_q², with 1 in the corners
# → (N, N) operator, three diagonals
def chain(theta):
    rho = jnp.exp(-1.0 / theta["memory"])
    # today (gaussx-linalg)
    return gl.ar1_precision(N, rho=rho, tau=theta["size"] ** -2)


Lambda = chain(theta)
# today (pyrox-gauss)
# f ~ 𝒩(0, Λ⁻¹)
prior = pg.MultivariateNormalPrecision(jnp.zeros(N), Lambda)
# five histories that the chain finds plausible
# → (5, N)
histories = prior.sample(jax.random.key(0), (5,))
```
:::

(gp-chain-step-2)=
### Step 2: A zero means "nothing left to say"

Uses [Eq. %s](#gp-chain-eq-precision).

What do these numbers mean? Let's split the days into two groups, $A$ and $B$, and say that somebody tells us all of $\vect{f}_B$. If we collect the terms with $\vect{f}_A$ in $\vect{f}^\top \gmat{\Lambda} \vect{f}$ and complete the square, we get:

$$
\vect{f}_A \mid \vect{f}_B \sim \mathcal{N}(-\gmat{\Lambda}_{AA}^{-1} \gmat{\Lambda}_{AB} \vect{f}_B, \gmat{\Lambda}_{AA}^{-1})
$$ (gp-chain-eq-slice)

The precision of what we still don't know is a **slice** of the matrix that we had. No solve was needed for it. If $A$ is one single day in the middle, then

$$
\mathbb{E}[f_t \mid \text{all other days}] = \frac{\rho}{1 + \rho^2} (f_{t-1} + f_{t+1})
$$

$$
\mathbb{V}[f_t \mid \text{all other days}] = \frac{1}{\Lambda_{tt}} = \frac{\sigma_q^2}{1 + \rho^2}
$$ (gp-chain-eq-between)

With our first guesses, the weight is 0.4997. So the best guess for today is almost exactly the mean of yesterday and tomorrow, and the error bar is 0.055 °C. The other 728 days don't appear.

::::{figure}
:label: fig-gp-chain-neighbours

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "Fifteen days as dots in a row, with day 8 in orange. Days 7 and 9 are known and each has a bar with a weight of one half. All other days have no weight"
}
:::

Tap days to learn or to forget their temperature. Only the nearest known day on each side ever counts, no matter how many others you add.
::::

Now try the other thing in this figure: forget the neighbours. Then the days behind them **do** count. So a zero in the precision doesn't say that two days have nothing to do with each other. It says that they have nothing left to say to each other **once the days in between are known**. The opposite mistake is just as common, which is to throw away a day by deleting its row from $\gmat{\Lambda}$. This doesn't forget the day, it claims that we know it.

| We want to… | With the covariance $\mat{K}$ | With the precision $\gmat{\Lambda}$ |
|:--|:--|:--|
| **learn** the value of some days | solve | take a slice |
| **forget** some days | take a slice | solve |

The two forms are good at opposite things. Data are something that we learn, and this is why this form is good at them.

(gp-chain-step-3)=
### Step 3: A reading is an addition

Uses [A2](#gp-chain-a2).

A reading is a bit less than knowing the day, because it has noise. By Bayes' rule we add its log-likelihood to [the prior](#gp-chain-eq-sum). For one reading $y_n$ of day $t$ this is

$$
-\frac{(y_n - f_t)^2}{2 \sigma_n^2} = -\frac{1}{2} \frac{1}{\sigma_n^2} f_t^2 + \frac{y_n}{\sigma_n^2} f_t + \mathrm{const}
$$ (gp-chain-eq-one)

Look at where these terms go. The first one is a number in front of $f_t^2$, so it belongs to the diagonal of $\gmat{\Lambda}$. The second one is a number in front of $f_t$, and we collect these in a vector $\vect{b} \in \mathbb{R}^{N}$, the {term}`information vector <Information vector>`. So for each reading we do

$$
\Lambda_{tt} \leftarrow \Lambda_{tt} + \frac{1}{\sigma_n^2}
$$

$$
b_t \leftarrow b_t + \frac{y_n}{\sigma_n^2}
$$ (gp-chain-eq-add)

and that is all of the learning. The three diagonals stay three diagonals. A day without a reading adds nothing, so a gap needs no special treatment. In [3.3](#gp-grid-step-6), 75 missing days broke the structure of the matrix and we had to patch it. Here, 172 missing days are 172 additions that we don't make.

There is a trap in reading the result. The buoy adds $1 / 0.05^2 = 400$ per °C² to a diagonal of 333, which looks like a lot. The satellite adds only $1 / 0.45^2 = 4.9$, which looks like nothing. But 333 is how firmly the **neighbours** hold this day. If nobody has measured the neighbours either, the day is known to $1 / \sigma^2 = 11$ per °C², and then 4.9 is a good deal.

(gp-chain-step-4)=
### Step 4: Two instruments are two additions

Uses [A2](#gp-chain-a2).

Since every reading is an addition, a second instrument is just more of them. With a matrix $\mat{H}_\text{b} \in \{0, 1\}^{N_\text{b} \times N}$ that picks the days of the buoy, and $\mat{H}_\text{s} \in \{0, 1\}^{N_\text{s} \times N}$ for those of the satellite, we will have:

:::{important} Learning is adding
$$
\gmat{\Lambda}_\text{post} = \gmat{\Lambda} + \frac{1}{\sigma_\text{b}^2} \mat{H}_\text{b}^\top \mat{H}_\text{b} + \frac{1}{\sigma_\text{s}^2} \mat{H}_\text{s}^\top \mat{H}_\text{s}
$$

$$
\vect{b} = \frac{1}{\sigma_\text{b}^2} \mat{H}_\text{b}^\top \vect{y}_\text{b} + \frac{1}{\sigma_\text{s}^2} \mat{H}_\text{s}^\top \vect{y}_\text{s}
$$ (gp-chain-eq-fuse)

One term for the prior, and one for each instrument, in any order.
:::

where $\vect{y}_\text{b} \in \mathbb{R}^{N_\text{b}}$ and $\vect{y}_\text{s} \in \mathbb{R}^{N_\text{s}}$ are the readings. This also answers how to weigh a good instrument against a poor one: by $1 / \sigma^2$. A thermometer with 0.05 °C counts as much as 81 satellite nights with 0.45 °C. We never had to decide this by hand.

::::{figure}
:label: fig-gp-chain-add

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "add",
  "alt": "On the left, a matrix of forty days with three diagonals, where the days with a reading are coloured on the main diagonal. On the right, the error bar of each day: small where the buoy has measured, and wide in the silent weeks between"
}
:::

Forty days with a silence in the middle. Add the satellite: five numbers on the diagonal change, and the error bar goes down on **all** of the silent days, because the neighbours pass it on.
::::

:::{admonition} Don't add the same evidence twice
:class: warning

[Eq. %s](#gp-chain-eq-fuse) needs independent errors. It is tempting to take a ready-made daily map of the temperature instead of the raw satellite, since it has no gaps. But many of these maps, such as NOAA's OISST [@reynolds2007], have already used the buoys. We would then add the same thermometer twice, and the error bar gets too small without any warning. So for the fusion we take a product that comes from the satellite alone.
:::

:::{dropdown} Code: add the readings

```python
# user
# what one instrument adds: Hᵀ H / σ_r² on the diagonal, and Hᵀ y / σ_r²
# (N,) → (N, N) operator, (N,)
def evidence(y, noise):
    seen = jnp.isfinite(y)
    # a day without a reading adds zero
    weight = seen / noise**2
    info = weight * jnp.where(seen, y, 0.0)
    # today (gaussx-linalg)
    nothing = jnp.zeros((N - 1, 1, 1))
    return gl.BlockTriDiag(weight[:, None, None], nothing), info


# Λ_post = Λ + H_bᵀ H_b / σ_b² + H_sᵀ H_s / σ_s²
from_buoy, info_buoy = evidence(y_buoy, theta["noise_buoy"])
from_night, info_night = evidence(y_night, theta["noise_night"])
Lambda_post = Lambda + from_buoy + from_night
info = info_buoy + info_night
```
:::

(gp-chain-step-5)=
### Step 5: One sweep forward, one sweep back

Uses [Eq. %s](#gp-chain-eq-fuse).

The best guess is where the posterior is highest, $\gmat{\Lambda}_\text{post} \gvect{\mu} = \vect{b}$. With three diagonals, this is the elimination that you do by hand in school: use the first equation to remove $\mu_1$ from the second one, use that one to remove $\mu_2$ from the third, and so on. Each equation only knows its neighbours, so there is never anything else to remove.

In matrices, this is the Cholesky factor $\gmat{\Lambda}_\text{post} = \mat{L} \mat{L}^\top$. For a full matrix, $\mat{L}$ fills the whole triangle. Here it has two diagonals: $\ell_t$ on the main one, and $m_t$ below it. From $t = 1$ to $N$,

$$
\ell_t^2 = [\gmat{\Lambda}_\text{post}]_{tt} - m_{t-1}^2
$$

$$
m_t = -\frac{\rho}{\sigma_q^2 \ell_t}
$$ (gp-chain-eq-forward)

with $m_0 = 0$. A sparse matrix whose factor has new entries is said to have {term}`fill-in <Fill-in>`. A chain has none at all, and this is what makes it so cheap. On a map we will not be so lucky, as we will see in [4.2](#gp-areas) and in 4.3.

Then we solve twice with $\mat{L}$, once forward and once back:

$$
z_t = \frac{b_t - m_{t-1} z_{t-1}}{\ell_t}
$$

$$
\mu_t = \frac{z_t}{\ell_t} + g_t \mu_{t+1}
$$

$$
g_t = -\frac{m_t}{\ell_t} = \frac{\rho}{\sigma_q^2 \ell_t^2}
$$ (gp-chain-eq-back)

where $z_0 = 0$ and, on the last day, $\mu_N = z_N / \ell_N$. The number $g_t$ says how much of tomorrow's value we take over into today.

:::{admonition} If this looks like a Kalman filter
:class: tip dropdown

It is one, in other words. The forward sweep collects what the past knows about each day, and the backward sweep corrects it with the future, which is a Kalman filter and its smoother. The numbers on the way are not the same: $1 / \ell_t^2$ is the variance of day $t$ given the readings so far **and** the true value of tomorrow, whereas the filter doesn't know tomorrow. To get the precision of the filter, take the pull of tomorrow off again: $\ell_t^2 - \rho^2 / \sigma_q^2$ for $t < N$. The filter is the better choice when readings keep coming in, and [6.1](#gp-ch6) is about that.
:::

(gp-chain-step-6)=
### Step 6: The error bars, without the inverse

Uses [Eq. %s](#gp-chain-eq-forward).

This is the painful side of the precision form. The error bar of day $t$ is the square root of $[\gmat{\Lambda}_\text{post}^{-1}]_{tt}$, and the inverse is a full matrix again. It is very tempting to take $1 / [\gmat{\Lambda}_\text{post}]_{tt}$ instead. But from [Step 2](#gp-chain-step-2) we know what this is: the variance of day $t$ if somebody told us all other days. In the middle of the silence this would give 0.055 °C, for a day that nobody has measured for months.

We only need the diagonal of the inverse though, and not all of it. Let $\mat{S} = \gmat{\Lambda}_\text{post}^{-1} \in \mathbb{R}^{N \times N}$. From $\mat{L}^\top \mat{S} = \mat{L}^{-1}$, where the right side is zero above its diagonal, we can read off one row at a time, from the last day to the first:

$$
S_{t,t+1} = g_t S_{t+1,t+1}
$$

$$
S_{tt} = \frac{1}{\ell_t^2} + g_t^2 S_{t+1,t+1}
$$ (gp-chain-eq-takahashi)

which starts with $S_{NN} = 1 / \ell_N^2$. The second line is easy to say in words: what we don't know about today is what we would not know **even if somebody told us tomorrow**, plus our share of what we don't know about tomorrow. The entries that we get in this way are called the {term}`selected inverse <Selected inverse>` [@rue2005], and they cost about as much as the solve.

::::{figure}
:label: fig-gp-chain-sweep

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "sweep",
  "alt": "Error bar against the day for forty days. An orange line grows from left to right and stays below 0.08 °C, and a green line comes back from right to left and rises to 0.17 °C in the silent weeks"
}
:::

Press Play, or drag. The orange line on the way out is far too sure in the silent weeks, because it still assumes that tomorrow is known. The green line on the way back repairs this.
::::

:::{dropdown} Code: the best guess and its error bars

```python
# today (gaussx-linalg)
# Λ_post μ = b: one sweep forward, one back
# (N,) → (N,)
mu = gl.solve(Lambda_post, info)
# today (pyrox-gauss)
# f | y ~ 𝒩(μ, Λ_post⁻¹)
posterior = pg.MultivariateNormalPrecision(mu, Lambda_post)
# diag(Λ_post⁻¹) by the backward recursion, never the whole inverse
# → (N,)
error_bar = jnp.sqrt(posterior.variance)
# today (gaussx-linalg)
# the same numbers, with the covariance of each day with the next one
band = gl.selected_inverse(Lambda_post)
print(jnp.allclose(band.diagonal[:, 0, 0], posterior.variance))
```
:::

(gp-chain-step-7)=
### Step 7: The score comes with it

Uses [Eq. %s](#gp-chain-eq-forward).

We have four settings, $\gvect{\theta} = (\sigma, \tau, \sigma_\text{b}, \sigma_\text{s})$, and we look for the ones with the highest {term}`marginal likelihood <Marginal likelihood>`. Bayes' rule holds for every $\vect{f}$, so we can evaluate it at $\vect{f} = \gvect{\mu}$, where it is shortest:

$$
\log p(\vect{y}; \gvect{\theta}) = \frac{1}{2} \left( \log |\gmat{\Lambda}| - \log |\gmat{\Lambda}_\text{post}| + \vect{b}^\top \gvect{\mu} - \sum_{n} \left( \frac{y_n^2}{\sigma_n^2} + \log 2 \pi \sigma_n^2 \right) \right)
$$ (gp-chain-eq-score)

where the sum runs over all $N_\text{b} + N_\text{s} = 631$ readings of both instruments. Both determinants are cheap. The one of the data is in the factor, and the one of the chain we can do by hand, since it is a first day and $N - 1$ kicks:

$$
\log |\gmat{\Lambda}_\text{post}| = 2 \sum_{t=1}^{N} \log \ell_t
$$

$$
\log |\gmat{\Lambda}| = -\log \sigma^2 - (N - 1) \log \sigma_q^2
$$ (gp-chain-eq-logdet)

The difference of the two says how much the readings have taught us, and it only grows with each addition.

::::{figure}
:label: fig-gp-chain-score

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "Two curves of the score against the memory on a logarithmic axis. The one of two years is wide, with its best value at 25 days. The one of 26 years is narrow, with its best value at 95 days"
}
:::

Move the memory, and watch how much worse the score gets. Two years allow for a lot of memories, and 26 years for only a few.
::::

This figure is a warning. On the two years of this page, the best memory is 25 days. But a memory of 95 days fills only a handful of independent pieces into two years, so they have little to say about it. The buoy has 26 years of data, and since the cost only grows with $N$, we can simply use all of them: 9,496 days take 3 milliseconds for each score. The answer is then 95 days, and the first and the second half of the record agree on it (101 and 92 days).

:::{dropdown} Code: the score and its slopes

```python
from scipy.optimize import minimize


# user
# log p(y; θ) = ½ (log|Λ| − log|Λ_post| + bᵀμ − Σ_n (y_n² / σ_n² + log 2πσ_n²))
# → ()
def score(theta):
    before = chain(theta)
    after, info = before, jnp.zeros(N)
    misfit = 0.0
    for y, name in [(y_buoy, "noise_buoy"), (y_night, "noise_night")]:
        added, more = evidence(y, theta[name])
        after, info = after + added, info + more
        seen = jnp.isfinite(y)
        misfit += jnp.sum(jnp.where(seen, y, 0.0) ** 2) / theta[name] ** 2
        misfit += seen.sum() * jnp.log(2 * jnp.pi * theta[name] ** 2)
    # today (gaussx-linalg)
    volume = gl.logdet(before) - gl.logdet(after)
    return 0.5 * (volume + info @ gl.solve(after, info) - misfit)


value, slopes = jax.jit(jax.value_and_grad(score))(theta)

names = list(theta)


# user
# the slopes by the logarithm of each setting, for an optimiser that goes downhill
# (4,) → (), (4,)
def cost(log_theta):
    return -score(dict(zip(names, jnp.exp(log_theta), strict=True)))


downhill = jax.jit(jax.value_and_grad(cost))
start = np.log(list(theta.values()))
# the buoy's thermometer is not better than 0.02 °C
free, floor = (None, None), (np.log(0.02), None)
found = minimize(downhill, start, jac=True, bounds=[free, free, floor, floor])
best = dict(zip(names, np.exp(found.x), strict=True))
print(best)  # 0.32 °C, 25 days, 0.02 °C, 0.42 °C
```

With the first guesses this is the same number as the dense formula of chapter 3, to ten digits. For the 26 years we call the same function with more days, and with one offset per year, since the satellites changed.
:::

(gp-chain-result)=
## What we get

| Setting | Symbol | These two years | All 26 years | Unit |
|:--|:--|--:|--:|:--|
| Size of the anomaly | $\sigma$ | 0.32 (0.24 to 0.43) | 0.53 (0.46 to 0.62) | °C |
| Memory | $\tau$ | 25 (14 to 45) | 95 (71 to 127) | days |
| Noise of the buoy | $\sigma_\text{b}$ | 0.02 | 0.02 | °C |
| Noise of the satellite | $\sigma_\text{s}$ | 0.42 (0.35 to 0.50) | 0.61 (0.59 to 0.64) | °C |

In brackets are two error bars, from the curvature of the score. The noise of the buoy goes as low as we allow it, and we stop it at the accuracy of its thermometer. The fit cannot tell this noise from a small kick of the sea.

A memory of 95 days is longer than the 63 days of [the simple formula](#gp-chain-eq-physics), but it is the same kind of number: a layer of 60 m instead of 40 m would do it.

So which column do we take? The memory belongs to the **sea**, and the long record knows more about it. The noise belongs to the **instrument**, and the satellites of 2012 and 2013 are not the ones of 1998 (0.72 °C up to 2010, and 0.45 °C after). So from now on we use the size and the memory of the 26 years, and the noises of our two years.

::::{figure}
:label: fig-gp-chain-result

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "The anomaly with its error band from autumn 2012 to autumn 2013. With the buoy alone, the band opens widely in the silent months. With the satellite it stays about half as wide, and the sea is warmer than usual by 0.1 to 0.6 °C"
}
:::

The silence with the buoy, with the satellite and with both. Choose "Satellite" to see the buoy that it was not shown.
::::

With the buoy alone, the error bar in the middle of the silence is 0.45 °C, which is most of the 0.53 °C that we would have without any reading. The nearest day of the buoy is 86 days away, and only $e^{-86 / 95} = 40$ % of its anomaly is left by then. The 20 nights of the satellite bring the error bar down to 0.20 °C. The sea was probably warmer than usual for the whole time, by 0.4 °C on average.

(gp-chain-test)=
### Can we trust it?

For this we need silent days for which we know the answer. So we take the other years of the buoy, from 1998 to 2023, hide a stretch of good days, predict it, and go on to the next stretch. The size and the memory come from the other half of the record (up to 2010, or after), and the offset and the noise of the satellite from the days around it.

::::{figure}
:label: fig-gp-chain-hidden

:::{anywidget} figures/chain.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Typical error against the length of the silence, from 5 to 180 days. The season alone stays at 0.54 °C and the satellite alone at 0.35 °C. The buoy alone grows from 0.09 to 0.35 °C, on top of a straight line across the gap. Both instruments together follow the buoy up to 90 days and then stay lower, at 0.29 °C"
}
:::

Drag to change the length of the silence. The dashed line is what you would draw with a ruler.
::::

| We use | 10 hidden days | 30 | 90 | 180 | Inside two error bars |
|:--|--:|--:|--:|--:|--:|
| Only the season | 0.54 °C | 0.54 °C | 0.54 °C | 0.51 °C | — |
| A straight line across the gap | 0.12 °C | 0.20 °C | 0.28 °C | 0.35 °C | — |
| The chain, satellite alone | 0.34 °C | 0.34 °C | 0.36 °C | 0.35 °C | 90 to 91 % |
| The chain, buoy alone | 0.12 °C | 0.20 °C | 0.28 °C | 0.35 °C | 93 to 96 % |
| The chain, both | 0.12 °C | 0.19 °C | 0.28 °C | 0.29 °C | 92 to 94 % |
| Stretches | 732 | 238 | 73 | 32 | |

There are three things to learn from this table:

1. **With one instrument, the chain draws a straight line.** The gaps are not much longer than the memory, and then the best guess between two known days is almost the line between them. What we get on top is an honest error bar, which a ruler doesn't have.
2. **The poor instrument needs a long silence to be worth it.** Up to 90 days the gain is 0.01 °C or less. At 180 days, about the length of our silence, the error goes from 0.35 to 0.29 °C. With 32 stretches this is only just more than chance (the gain is between 0.00 and 0.11 °C).
3. **The error bars are a bit too small when the satellite is in.** Two of them should hold 95 % of the days, and they hold 92 or 93 % when the silence is a month or longer.

The second and the third probably have the same reason, which is that [A2](#gp-chain-a2) is not true for this satellite. If we take the buoy off, two nights in a row still look alike (their correlation is 0.43), and it is 0.15 to 0.2 for nights that are one or two weeks apart. So ten nights are not ten independent opinions, but our additions count them as if they were.

One more warning from the same test. If we use the settings of the two years, the chain with the buoy alone is worse than the ruler: 0.34 against 0.28 °C at 90 days. A memory that is too short pulls the guess back to the usual temperature too early.

:::{dropdown} Where the numbers come from

The data, the fits and the figures are in [geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-markov-chain), tracked with DVC. The buoy is from PMEL and the satellite is AVHRR Pathfinder 5.3, the pixel over the buoy at night with a quality of 4 or 5. The errors are over all hidden days of a length, and the ranges are from drawing the stretches again, 2,000 times.
:::

(gp-chain-cost)=
## What it costs

| | Dense covariance | Three diagonals |
|:--|--:|--:|
| Work for one score | grows with $N^3$ | grows with $N$ |
| Numbers in the matrix, our 731 days | 534,361 | 1,461 |
| Numbers in the matrix, ten years of hourly readings | $7.7 \times 10^9$ | 175,319 |
| Memory for these ten years | 61 GB | 1.4 MB |
| Time for one score, our 731 days | 12 ms | 0.3 ms |

The memory is counted for the matrix only, with 8 bytes per number. The times are for one core with NumPy, and the 0.3 ms include the slopes and the error bars.

(gp-chain-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-chain-a1), one day of memory | the anomaly is smooth, so its direction matters too (a Matérn-3/2) | a chain of pairs, value and slope: three diagonals of $2 \times 2$ blocks, as in [the introduction](#gp-start-step-6) |
| [A1](#gp-chain-a1), one day of memory | a slow and a fast part add up | two chains, stacked, which is in 4.3 in [chapter 4](#gp-ch4) |
| [A2](#gp-chain-a2), independent errors | the satellite is wrong for days in a row ([ours is](#gp-chain-test)) | give its error a chain of its own, and stack that too |
| [A2](#gp-chain-a2), a known offset | we don't know by how much the satellite reads colder | one more unknown. It touches all satellite nights, so it adds a full row to the matrix |

There is one more way to break it, and it happens to careful people. The chain is the **sea**, not the readings. If we add the noise first and then invert, $(\mat{K} + \sigma_\text{b}^2 \mat{I})^{-1}$ has no zeros at all. This makes sense: a noisy reading of yesterday doesn't tell us all there is to know about yesterday, so the day before can still help. So keep the hidden temperature in the model, put the chain on it, and let the readings add to it.

(gp-chain-which)=
## Which one to use

| Your data | Use |
|:--|:--|
| One record in time, with gaps or with several instruments | this page |
| The same, but readings keep coming in | a [Kalman filter](#gp-state-space), which is this page one day at a time |
| Under a few thousand readings and any kernel | [the dense solve](../notebooks/exact_gp_regression.ipynb), it is simpler |
| Regions that touch each other, or a map | the same idea with more neighbours: [4.2](#gp-areas) for named regions, 4.3 in [chapter 4](#gp-ch4), and [the walkthrough](#gp-precision) for a whole satellite scene |

(gp-chain-end)=
## What to take away

We didn't change the model, we changed the question. The covariance asks which days vary together, and the answer is all of them. The precision asks which days still have something to tell each other, and the answer is only the neighbours. In this form, learning is adding, a gap is an addition that we don't make, and a second instrument is a second addition.

This makes long records cheap, and for a slow sea we need them: two years were not enough to find a memory of three months. And the addition is only as honest as the noise that we divide by. Our satellite repeats its errors for days, so it was worth less than it claimed.

What we pay for it is that the error bars are no longer on the table. For a chain, one sweep back gets them. On a map the neighbours go around in circles, and this is what the rest of the chapter is about.

::::{dropdown} Words and symbols on this page

:::{glossary}
Markov chain
: A sequence in which the next value depends on the past only through the present one.

Anomaly
: A value minus what is usual for its place and its day of the year.

Information vector
: The precision times the mean, $\vect{b} = \gmat{\Lambda}_\text{post} \gvect{\mu}$. Each reading adds itself to it, divided by its variance.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$, $N$ | day, and the number of days | — | days |
| $f_t$, $\vect{f}$ | anomaly on day $t$, and on all days | $\mathbb{R}$, $\mathbb{R}^{N}$ | °C |
| $\sigma$, $\tau$, $\rho$ | size and memory of the anomaly, and what is left of it after one day | $\mathbb{R}$ | °C, days, — |
| $q_t$, $\sigma_q$ | the kick of one day, and its size | $\mathbb{R}$ | °C |
| $\mat{K}$, $\gmat{\Lambda}$ | covariance and precision of $\vect{f}$ | $\mathbb{R}^{N \times N}$ | °C², 1/°C² |
| $\vect{y}_\text{b}$, $\vect{y}_\text{s}$ | readings of the buoy and of the satellite, minus the season | $\mathbb{R}^{N_\text{b}}$, $\mathbb{R}^{N_\text{s}}$ | °C |
| $\sigma_\text{b}$, $\sigma_\text{s}$ | their noises; $\sigma_n$ is the noise of reading $n$ | $\mathbb{R}$ | °C |
| $\mat{H}_\text{b}$, $\mat{H}_\text{s}$ | which day each reading belongs to | $\{0, 1\}^{N_\text{b} \times N}$, $\{0, 1\}^{N_\text{s} \times N}$ | — |
| $\gmat{\Lambda}_\text{post}$, $\vect{b}$ | precision after the readings, and the information vector | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | 1/°C², 1/°C |
| $\gvect{\mu}$, $\mat{S}$ | mean and covariance after the readings | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | °C, °C² |
| $\mat{L}$, $\ell_t$, $m_t$ | Cholesky factor of $\gmat{\Lambda}_\text{post}$, its diagonal, and the one below it | $\mathbb{R}^{N \times N}$, $\mathbb{R}$, $\mathbb{R}$ | 1/°C |
| $z_t$, $g_t$ | result of the forward sweep, and how much of tomorrow goes into today | $\mathbb{R}$ | — |
::::
