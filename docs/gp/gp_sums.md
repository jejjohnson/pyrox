---
title: "3.4 · Trend + season + space"
subtitle: "Gaussian processes · the moment form, composed"
short_title: "Trend + season + space"
description: "Forty-three years of sea-surface temperature in the Mediterranean as a sum of Gaussian processes: a trend, a season and the weather, solved exactly as a sum of two Kronecker products and then read one part at a time."
label: "gp-sums"
date: "2026-12-24"
keywords: ["Gaussian processes", "additive models", "Kronecker", "trend", "season", "Mediterranean", "pyrox"]
---

+++ {"part": "abstract"}

A thermometer gives us one number, and in this number are the slow warming, the time of the year and the weather of that month. If we give each of them its own Gaussian process and add them up, then we can take the sum apart again, with an error bar on every part. On a map with a value for every month the solve stays exact, because three parts fit in **two** Kronecker products.

+++

:::{warning} Draft: only the words and the equations are real
This page is here to judge the format, and nothing was run on the data yet. **Every figure with a striped banner shows made-up numbers**, and **[to run]** stands where a result will go. The sizes in the text are arithmetic and not measurements. This box goes away with the experiments.
:::

(gp-sums-problem)=
## The problem

In [3.3](#gp-ch3) the covariance of a full grid was one Kronecker product, and two small eigendecompositions solved it. One product means one story: a single memory in time and a single width in space. But a real record of the ocean almost never has a single story. It has a part that changes over decades, a part that comes back every year, and a part that is gone after a few months.

### Running example: How warm was that August?

The Mediterranean is a small and nearly closed sea, and it warms faster than most of the ocean. Every few summers there is also a marine heatwave, and then the same question is in the news: is this climate change, or is it just a hot summer? For one month and one place, we would like to answer it with three numbers which add up to what the satellite saw.

The data are the monthly means of NOAA's daily temperature maps [@huang2021], from January 1982 to December 2024, averaged to boxes of one degree. NOAA already fills the gaps, so every box has a value in every month. The shape of the sea does not matter here. We need every **month** at every **place**, and the places can lie wherever they want.

::::{figure}
:label: fig-gp-sums-start

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "Placeholder with made-up numbers. A map of the Mediterranean in coarse boxes, coloured by temperature, and below it the monthly temperature of one box from 1982 to 2024, which goes up and down every year and drifts upwards"
}
:::

Drag the month and the whole sea warms and cools. Tap a box to see its 43 years below.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Months, 1982 to 2024 | $N_t$ | 516 | — |
| Places, sea boxes of 1° | $N_s$ | about 250 | — |
| Readings | $N = N_t N_s$ | about 129,000 | — |
| Coldest and warmest month | | **[to run]** | °C |
| Range of the season, mean over the boxes | | **[to run]** | °C |

So the season is by far the largest signal, and the warming that we are looking for is much smaller.

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{s}$, $t$ | place and month | $\mathbb{R}^{2}$, $\mathbb{R}$ | km, years |
| $y(\vect{s}, t)$, $\mat{Y}$ | temperature minus the mean of its box, and all of them as a table | $\mathbb{R}$, $\mathbb{R}^{N_t \times N_s}$ | °C |
| $f_\text{trend}$, $f_\text{season}$, $f_\text{weather}$ | the three parts | $\mathbb{R}$ | °C |
| $\sigma_\text{trend}$, $\sigma_\text{season}$, $\sigma_\text{weather}$ | their sizes | $\mathbb{R}_{>0}$ | °C |
| $\tau_\text{trend}$, $\tau_\text{season}$, $\tau_\text{weather}$ | their memories | $\mathbb{R}_{>0}$ | years |
| $\ell_\text{season}$ | how smooth the season is within a year | $\mathbb{R}_{>0}$ | — |
| $\ell_\text{slow}$, $\ell_\text{fast}$ | widths of the maps | $\mathbb{R}_{>0}$ | km |
| $\mat{K}_\text{trend}$, $\mat{K}_\text{season}$, $\mat{K}_\text{fast}$ | covariances between months | $\mathbb{R}^{N_t \times N_t}$ | °C² (the last: —) |
| $\mat{S}_\text{slow}$, $\mat{S}_\text{fast}$ | covariances between places | $\mathbb{R}^{N_s \times N_s}$ | —, °C² |
| $\mat{A}$ | covariance of all readings, with noise | $\mathbb{R}^{N \times N}$ | °C² |
| $\mat{W}_t$, $\mat{W}_s$ | the patterns in time and in space ([Step 3](#gp-sums-step-3)) | $\mathbb{R}^{N_t \times N_t}$, $\mathbb{R}^{N_s \times N_s}$ | —, 1/°C |
| $\gvect{\gamma}_t$, $\gvect{\gamma}_s$ | how slow each pattern is | $\mathbb{R}^{N_t}$, $\mathbb{R}^{N_s}$ | °C², 1/°C² |
| $\mat{V}$ | the weights $\mat{A}^{-1} \mathrm{vec}(\mat{Y})$, as a table | $\mathbb{R}^{N_t \times N_s}$ | 1/°C |

$\mathrm{vec}(\mat{Y})$ puts the rows of $\mat{Y}$ one after the other, so all places of the first month come first.
:::

(gp-sums-idea)=
## The idea

**ELI5: three people singing.** You hear a choir of three through a wall. You only get the sum of the voices, and still you can follow each one, because the first holds a long note, the second repeats a melody and the third hums whatever comes to mind. You never hear them alone. What helps you is that you know **how each of them behaves**. And if two of them hold the same long note, no trick in the world will separate them.

In our case the behaviour is the kernel. The trend remembers for decades, the season looks the same after twelve months, and the weather forgets within a few months.

:::{prf:algorithm} Take a sum apart
:label: gp-sums-alg

**Input:** a table $\mat{Y}$ of months by places, and one kernel for each part.

1. Write the readings as a sum of parts and add their kernels ([Step 1](#gp-sums-step-1)).
2. Group the parts into two Kronecker products, a slow one and a fast one ([Step 2](#gp-sums-step-2)).
3. Find the patterns that are independent under both ([Step 3](#gp-sums-step-3)), and divide each by one number ([Step 4](#gp-sums-step-4)). This gives the weights $\mat{V}$ and the score.
4. Multiply $\mat{V}$ with the kernel of one part to read that part ([Step 5](#gp-sums-step-5)).
5. Before you believe a part, look at what it could trade with the others ([Step 6](#gp-sums-step-6)).

**Output:** one map per month for every part, with error bars. The parts add up to the readings.
:::

(gp-sums-build)=
## Build the sum

:::{prf:assumption} Three independent parts
:label: gp-sums-a1
:enumerator: A1

Let's assume that the temperature (minus the mean of each box) is a sum of three Gaussian processes that know nothing about each other, plus a small independent error with variance $\sigma_\varepsilon^2$:

$$
y(\vect{s}, t) = f_\text{trend}(\vect{s}, t) + f_\text{season}(\vect{s}, t) + f_\text{weather}(\vect{s}, t) + \varepsilon
$$ (gp-sums-eq-sum)
:::

:::{aside}
**A1 breaks** if the parts act on each other. When summers warm faster than winters, the trend changes the season. The slow memory $\tau_\text{season}$ below can follow some of this, but the model doesn't know the reason.
:::

(gp-sums-step-1)=
### Step 1: Adding functions adds their kernels

Uses [A1](#gp-sums-a1).

The covariance of a sum of independent things is the sum of their covariances, so all the cross terms are zero and we have one kernel again:

$$
k = k_\text{trend} + k_\text{season} + k_\text{weather}
$$ (gp-sums-eq-kernels)

This is the oldest trick for building kernels, and the best known example is the CO₂ record of Mauna Loa [@rasmussen2006]. Each part is a memory in time multiplied by a map in space. With $\Delta t$ for the time between two months, the three memories are:

$$
k_\text{trend}(\Delta t) = \sigma_\text{trend}^2 \exp\left( -\frac{\Delta t^2}{2 \tau_\text{trend}^2} \right)
$$ (gp-sums-eq-trend)

$$
k_\text{season}(\Delta t) = \sigma_\text{season}^2 \exp\left( -\frac{2 \sin^2(\pi \Delta t / 1 \text{ year})}{\ell_\text{season}^2} \right) \exp\left( -\frac{\Delta t^2}{2 \tau_\text{season}^2} \right)
$$ (gp-sums-eq-season)

$$
k_\text{fast}(\Delta t) = \exp\left( -\frac{\vert \Delta t \vert}{\tau_\text{weather}} \right)
$$ (gp-sums-eq-fast)

The season has two factors. The first one repeats every year, and the second one lets the shape of the year change slowly, so that the summers of the 2020s don't have to look like those of the 1980s.

::::{figure}
:label: fig-gp-sums-build

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "build",
  "alt": "Placeholder with made-up numbers. Three curves over twenty years: a slow trend, a season that repeats and a rough weather curve. Below them is their sum, and next to it the covariance between months, with a broad plateau, stripes every twelve months and a thin diagonal"
}
:::

Switch a part off and see what goes missing, on the left in the curve and on the right in the covariance between months. The season is the stripes, the weather is the thin line on the diagonal, and the trend lifts everything a little.
::::

(gp-sums-step-2)=
### Step 2: Three parts, but two products

:::{prf:assumption} The slow parts share a map
:label: gp-sums-a2
:enumerator: A2

The trend and the season are correlated over the same distance $\ell_\text{slow}$. The weather has its own, shorter distance $\ell_\text{fast}$, and the error of the readings lasts as long as the weather does.
:::

:::{aside}
**A2 breaks** when the trend is more local than the season, which mostly follows the sun. Then there are three products and [Step 3](#gp-sums-step-3) no longer works. See [the last table](#gp-sums-which).
:::

On a full grid every part is a Kronecker product, a table between months times a table between places. With the noise that would be four products, and for more than two there is no closed form. But with [A2](#gp-sums-a2) we can take the common map out of the bracket, just like with ordinary numbers:

$$
\mat{K}_\text{trend} \otimes \mat{S}_\text{slow} + \mat{K}_\text{season} \otimes \mat{S}_\text{slow} = (\mat{K}_\text{trend} + \mat{K}_\text{season}) \otimes \mat{S}_\text{slow}
$$ (gp-sums-eq-bracket)

The weather and the noise go together in the same way. The noise only adds to the diagonal of the map, $\mat{S}_\text{fast} = \mat{S}_\text{weather} + \sigma_\varepsilon^2 \mat{I}$. So we will have:

$$
\mat{A} = \mat{K}_\text{slow} \otimes \mat{S}_\text{slow} + \mat{K}_\text{fast} \otimes \mat{S}_\text{fast}
$$ (gp-sums-eq-two)

where $\mat{K}_\text{slow} = \mat{K}_\text{trend} + \mat{K}_\text{season} \in \mathbb{R}^{N_t \times N_t}$ and $\mat{S}_\text{slow} \in \mathbb{R}^{N_s \times N_s}$. You can add as many parts as you like (an El Niño, an eleven-year cycle), as long as each of them uses one of the two maps.

As one table, $\mat{A}$ has 129,000 rows. This is 133 GB, and we would need it only to factor it once and throw it away.

(gp-sums-solve)=
## Solve it with two small problems

(gp-sums-step-3)=
### Step 3: Patterns that are independent twice

Uses [A2](#gp-sums-a2).

For one Kronecker product plus white noise, [3.3](#gp-ch3) rotates into the eigenvectors, and white noise doesn't care about a rotation. Our second product is not white, so we first make it white. In time, we factor $\mat{K}_\text{fast} = \mat{L}_t \mat{L}_t^\top$ and look at the slow table in these new units:

$$
\mat{L}_t^{-1} \mat{K}_\text{slow} \mat{L}_t^{-\top} = \mat{Q}_t \mathrm{diag}(\gvect{\gamma}_t) \mat{Q}_t^\top
$$ (gp-sums-eq-whiten)

With $\mat{W}_t = \mat{L}_t^{-\top} \mat{Q}_t \in \mathbb{R}^{N_t \times N_t}$, both tables become diagonal at once:

$$
\mat{W}_t^\top \mat{K}_\text{fast} \mat{W}_t = \mat{I}
$$

$$
\mat{W}_t^\top \mat{K}_\text{slow} \mat{W}_t = \mathrm{diag}(\gvect{\gamma}_t)
$$ (gp-sums-eq-both)

We do the same in space for $\mat{W}_s$ and $\gvect{\gamma}_s$. Then the large table is diagonal as well [@rakitsch2013]:

$$
(\mat{W}_t \otimes \mat{W}_s)^\top \mat{A} (\mat{W}_t \otimes \mat{W}_s) = \mathrm{diag}(\gvect{\gamma}_t \otimes \gvect{\gamma}_s + 1)
$$ (gp-sums-eq-diagonal)

Intuitively, a column of $\mat{W}_t$ is a pattern in time and a column of $\mat{W}_s$ is a map. For each pair of them, $\gamma_{t,i} \gamma_{s,j}$ says how much more of it is slow (trend or season) than fast (weather or noise). The 1 is the fast part, since we made that our unit.

::::{figure}
:label: fig-gp-sums-diagonal

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "diagonal",
  "alt": "A toy covariance of twelve months by five places as a picture of sixty by sixty cells. In three steps it goes from blocks everywhere, to the whitened matrix, to a single diagonal line"
}
:::

[Equation %s](#gp-sums-eq-diagonal) on a toy with 12 months and 5 places, so $\mat{A}$ is 60 × 60. Go through the three steps from left to right. (The settings are invented but the algebra is not: these matrices were computed.)
::::

(gp-sums-step-4)=
### Step 4: Divide, and rotate back

Uses [A1](#gp-sums-a1) and [A2](#gp-sums-a2).

To solve with a diagonal matrix is to divide. So the weights are three small operations on the table $\mat{Y}$, and $\mat{A}$ is never built:

$$
\mat{V} = \mat{W}_t \left( \frac{\mat{W}_t^\top \mat{Y} \mat{W}_s}{\gvect{\gamma}_t \gvect{\gamma}_s^\top + 1} \right) \mat{W}_s^\top
$$ (gp-sums-eq-weights)

where the fraction divides entry by entry. The score needs the determinant, and we already have everything for it:

$$
\log \vert \mat{A} \vert = \sum_{i,j} \log(\gamma_{t,i} \gamma_{s,j} + 1) + N_s \log \vert \mat{K}_\text{fast} \vert + N_t \log \vert \mat{S}_\text{fast} \vert
$$ (gp-sums-eq-logdet)

$$
\log p(\mat{Y}) = -\frac{1}{2} \sum_{i,j} Y_{ij} V_{ij} - \frac{1}{2} \log \vert \mat{A} \vert - \frac{N}{2} \log 2\pi
$$ (gp-sums-eq-score)

| | One big table | Two small ones |
|:--|--:|--:|
| Storage | $N^2$, 133 GB | $2 (N_t^2 + N_s^2)$, 5 MB |
| Work for one score | $N^3 / 3$, about $7 \times 10^{14}$ | about $10 (N_t^3 + N_s^3)$, about $2 \times 10^{9}$ |
| Measured | does not fit | **[to run]** |

Both columns give the same answer. Nothing was approximated here, and that is why this trick is in Part I and not in Part II.

:::{dropdown} Code: two products in, weights and score out (planned)

gaussx sees that there are two Kronecker terms and does Steps 3 and 4 on its own.

```python
import gaussx_linalg as gl
import jax.numpy as jnp
import lineax as lx


# user
# a symmetric table with a promise that it is a covariance
def psd(table):
    return lx.MatrixLinearOperator(table, lx.positive_semidefinite_tag)


# today (gaussx)
# A = K_slow ⊗ S_slow + K_fast ⊗ S_fast
# (N_t N_s, N_t N_s), never built
A = gl.SumOfKroneckers(
    gl.Kronecker(psd(K_trend + K_season), psd(S_slow)),
    gl.Kronecker(psd(K_fast), psd(S_weather + noise_var * jnp.eye(N_s))),
)
# vec(V) = A⁻¹ vec(Y)
# (N_t, N_s)
V = gl.solve(A, Y.ravel()).reshape(N_t, N_s)
# log p(Y)
score = -0.5 * (jnp.vdot(Y, V) + gl.logdet(A) + Y.size * jnp.log(2 * jnp.pi))
```
:::

:::{dropdown} Numerics: the gradient of the score

To fit the settings we need the derivative of the score with respect to each setting $\theta$:

$$
\frac{\partial \log p(\mat{Y})}{\partial \theta} = \frac{1}{2} \vect{v}^\top \frac{\partial \mat{A}}{\partial \theta} \vect{v} - \frac{1}{2} \mathrm{tr}\left( \mat{A}^{-1} \frac{\partial \mat{A}}{\partial \theta} \right)
$$ (gp-sums-eq-gradient)

where $\vect{v} = \mathrm{vec}(\mat{V})$. There is no derivative of an eigenvector in it, and it is better to keep it that way. Automatic differentiation through an eigendecomposition divides by differences of eigenvalues, and a smooth trend has hundreds of eigenvalues that are nearly the same. The score is then right and its gradient is not. So always compare the gradient with a finite difference before you start a fit. **[to run]**
:::

(gp-sums-read)=
## Read one part

(gp-sums-step-5)=
### Step 5: One solve, all the parts

Uses [A1](#gp-sums-a1).

Each part and the readings are jointly Gaussian, and the covariance between $f_\text{trend}$ and $\mat{Y}$ is only the kernel of the trend, since the other parts are independent of it. So we condition as always, with the same weights for every part:

$$
\mathbb{E}[\mat{F}_\text{trend} \mid \mat{Y}] = \mat{K}_\text{trend} \mat{V} \mat{S}_\text{slow}
$$

$$
\mathbb{E}[\mat{F}_\text{season} \mid \mat{Y}] = \mat{K}_\text{season} \mat{V} \mat{S}_\text{slow}
$$

$$
\mathbb{E}[\mat{F}_\text{weather} \mid \mat{Y}] = \mat{K}_\text{fast} \mat{V} \mat{S}_\text{weather}
$$ (gp-sums-eq-parts)

where $\mat{F}_\text{trend} \in \mathbb{R}^{N_t \times N_s}$ is the trend at every month and place. What is left is the estimated error, $\sigma_\varepsilon^2 \mat{K}_\text{fast} \mat{V}$. If you add up all four, you get $\mat{A}$ times its own inverse times the data, and this is $\mat{Y}$ again, to the last digit. So no warming gets lost on the way and none is counted twice.

::::{figure}
:label: fig-gp-sums-split

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "split",
  "alt": "Placeholder with made-up numbers. The temperature of one place from 2000 to 2024, and below it the trend, the season and the weather with their error bands. A chosen month is written out as a sum of its parts"
}
:::

Pick a month, and its temperature is written out as a sum. "Five draws" shows five versions of the parts that explain the readings equally well.
::::

So this is our answer to the question in the news. For August **[to run]** in the **[to run]**, the sea was **[to run]** °C warmer than the mean August of 1982 to 2024. Of this, **[to run]** °C is the trend, **[to run]** °C a season that has changed, and **[to run]** °C the weather of that summer.

(gp-sums-step-6)=
### Step 6: The parts know less than the sum

Uses [A1](#gp-sums-a1).

The parts were independent before we saw the data. Afterwards they are not, because we only know what they add up to. In the notation of one long vector, with $\mat{C}_i \in \mathbb{R}^{N \times N}$ for the prior covariance of part $i$ (so $\mat{C}_\text{trend} = \mat{K}_\text{trend} \otimes \mat{S}_\text{slow}$):

$$
\mathrm{Cov}[\vect{f}_i, \vect{f}_i \mid \vect{y}] = \mat{C}_i - \mat{C}_i \mat{A}^{-1} \mat{C}_i
$$

$$
\mathrm{Cov}[\vect{f}_i, \vect{f}_j \mid \vect{y}] = -\mat{C}_i \mat{A}^{-1} \mat{C}_j
$$ (gp-sums-eq-trade)

for $i \ne j$. Look at the minus sign. If the trend was a bit higher in 2003, then the weather must have been a bit lower, since the thermometer hasn't changed. Therefore the error bars of the parts can be wide while that of their sum is close to zero, and **you cannot add their variances** as if they were independent. This is also a good test of a model: two parts with wide bands and a strong negative covariance are two names for the same thing.

:::{dropdown} The error bar of one part, without the big table

The diagonal of [Equation %s](#gp-sums-eq-trade) comes from the same patterns as before. For month $n$ and place $m$:

$$
\mathbb{V}[f_\text{trend} \mid \mat{Y}]_{nm} = (\mat{K}_\text{trend})_{nn} (\mat{S}_\text{slow})_{mm} - \sum_{i,j} \frac{(\mat{K}_\text{trend} \mat{W}_t)_{ni}^2 (\mat{S}_\text{slow} \mat{W}_s)_{mj}^2}{\gamma_{t,i} \gamma_{s,j} + 1}
$$ (gp-sums-eq-variance)

These are again two products with small tables.
:::

(gp-sums-step-7)=
### Step 7: Ask for the warming and not for the trend

Uses [A1](#gp-sums-a1) and [A2](#gp-sums-a2).

The height of the trend in one year is not very interesting, because we have subtracted a mean and could have chosen another one. What we want is a **difference**, and a difference is a linear observation as in [3.2](#gp-ch3). With $\vect{c} \in \mathbb{R}^{N_t}$, which is $1/12$ in the months of 2024, $-1/12$ in those of 1982 and zero elsewhere, the warming at all places is

$$
\mathbb{E}[\mat{F}_\text{trend}^\top \vect{c} \mid \mat{Y}] = \mat{S}_\text{slow} \mat{V}^\top \mat{K}_\text{trend} \vect{c}
$$ (gp-sums-eq-warming)

and in [Equation %s](#gp-sums-eq-variance) we only have to put $\vect{c}^\top \mat{K}_\text{trend}$ in place of one row of $\mat{K}_\text{trend}$ (and $\vect{c}^\top \mat{K}_\text{trend} \vect{c}$ for its diagonal). This error bar is honest about a warm last year, which a straight line would happily take for climate.

::::{figure}
:label: fig-gp-sums-map

:::{anywidget} figures/sums.mjs
:css: figures/start.css

{
  "figure": "warming",
  "alt": "Placeholder with made-up numbers. A map of the Mediterranean with the warming from 1982 to 2024 in every box, which can be switched between the Gaussian process, its error bar, and the usual straight line through each box"
}
:::

The warming from 1982 to 2024. Switch between our map, its error bar and the usual way, which is below.
::::

(gp-sums-check)=
## Against the usual way

Most of us have done this in two lines: subtract the mean of each calendar month, and fit a straight line through what is left, box by box. This is a fine first look and it costs nothing. It is also a sum of a trend, a season and a rest, only with stiffer assumptions: the season never changes, the trend is a line, every month is a new and independent piece of weather, and no box has heard of its neighbour. The third one is the most harmful, since a heatwave of four months then counts as four pieces of evidence.

We compare the two on two tests:

1. **Hide the end.** Fit on 1982 to 2020 and predict 2021 to 2024. When we hide whole months the grid stays full, so nothing in Steps 3 and 4 changes.
2. **Know the truth.** Make up a trend, a season and a weather, add them, and see if we get each of them back. We need this one because nobody can measure the true trend of a real sea.

| Test | Usual way | Sum of GPs |
|:--|--:|--:|
| Hidden months, error (rms), °C | **[to run]** | **[to run]** |
| Hidden months inside two error bars, % | **[to run]** | **[to run]** |
| Made-up trend, error of the warming (rms), °C | **[to run]** | **[to run]** |
| Made-up trend inside two error bars, % | **[to run]** | **[to run]** |
| Warming 1982 to 2024, mean of the sea, °C | **[to run]** | **[to run]** |

(gp-sums-which)=
## When two products are not enough

| Your situation | What happens | Then |
|:--|:--|:--|
| One product and white noise | $\mat{K}_\text{fast} = \mat{I}$ and $\mat{S}_\text{fast} = \sigma_\varepsilon^2 \mat{I}$, so $\mat{W}$ only rotates | [3.3](#gp-ch3) |
| Many parts, two different maps (or two memories) | [Step 2](#gp-sums-step-2) still works | this page |
| A third map | no closed form, but products with $\mat{A}$ stay cheap | conjugate gradients, [8.1](#gp-ch8) |
| A few months are missing somewhere | the grid has a hole and the products are gone | [3.3](#gp-ch3) for a few holes, or [Part II](#gp-approx) |
| Thousands of months, few places | $N_t^3$ is now the expensive one | a filter with one state per part, [Chapter 6](#gp-ch6) |

**The thing to remember:** add the kernels, solve once, and multiply the weights with the kernel of the part that you want to see.
