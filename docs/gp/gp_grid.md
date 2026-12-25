---
title: "3.3 · A full grid: one big solve becomes two small ones"
subtitle: "Gaussian processes · the moment form"
short_title: "3.3 Kronecker on a full grid"
description: "Ten thermometers on one cable at the equator, read every day through the El Niño of 1997: why their covariance is a Kronecker product, how two small eigendecompositions replace one big solve, and what one silent thermometer breaks."
label: "gp-grid"
date: "2026-12-24"
keywords: ["Gaussian processes", "Kronecker product", "Roth's lemma", "eigendecomposition", "El Niño", "TAO", "gaussx"]
---

+++ {"part": "abstract"}

When every thermometer is read on every day, the readings fill a complete table. If the model is separable too, the covariance of the whole table is a product of two small matrices, one for the days and one for the depths, and we never have to build the big one. We get the exact map, its error bars and the score from two small eigendecompositions. Then a thermometer goes silent for 75 days, and we repair that exactly as well. At the end we test the model on thermometers that we hide from it, and we see what the product costs us: its error bars are about twice too wide.

+++

(gp-grid-problem)=
## The problem

In [the dense solve](../notebooks/exact_gp_regression.ipynb) we conditioned a Gaussian process on $N$ readings with one matrix of $N \times N$ numbers. This always works, until $N$ is a few thousand. The matrix then fills the memory, and the work grows with $N^3$. So the question of this page is: when is the matrix so regular that we don't need to build it?

### Running example: Ten thermometers and one El Niño

On the equator at 110° W, a buoy is anchored to the bottom of the Pacific. A cable hangs below it with thermometers at fixed depths, and once a day the buoy reports the mean temperature of each one. It belongs to NOAA's TAO/TRITON array, which was built to see El Niño coming [@mcphaden1998].

In a normal year the warm water here is a thin layer, and at 60 m it is already 5 °C colder than at the surface. In 1997 the trade winds gave way, warm water came over from the west, and the border between warm and cold (the {term}`thermocline <Thermocline>`) went down by about 100 m. This was one of the strongest El Niños ever measured, and our cable hung right in it.

::::{figure}
:label: fig-gp-grid-data

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Temperature of ten thermometers from 1 to 500 m, one strip each, over 600 days. In 1996 only the upper strips are warm. From spring 1997 the warm colours reach down to 120 m and more, and in January 1998 they retreat. The strip at 80 m has two gaps in the middle of 1997"
}
:::

The real readings. Every strip is one thermometer and every column is one day. Tap the second button to add the thermometer at 80 m, which went silent just when it got interesting.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Days, 1 June 1996 to 21 January 1998 | $N_t$ | 600 | — |
| Depths: 1, 10, 25, 45, 60, 100, 120, 140, 200 and 500 m | $N_s$ | 10 | — |
| Readings, none missing | $N = N_t N_s$ | 6,000 | — |
| Coldest and warmest reading |  | 7.5, 29.1 | °C |
| Standard deviation at 60 m, and at 500 m |  | 4.5, 0.3 | °C |
| Silent days of the eleventh thermometer, at 80 m | $M$ | 75 | — |

We want three things: the temperature **between** the thermometers with an error bar, the settings of the model from the data, and the 75 days that the thermometer at 80 m has missed.

:::{dropdown} Code: download the thermometers

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

TAO = "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/pmelTaoDyT.csvp"
QUERY = "?time,depth,T_20&latitude=0&longitude=250"
QUERY += "&time%3E=1996-06-01&time%3C1998-01-22"
DEPTHS = [1, 10, 25, 45, 60, 100, 120, 140, 200, 500]

# one row per day, one column per depth, °C
table = pd.read_csv(TAO + QUERY)
table.columns = ["time", "depth", "temp"]
table["day"] = pd.to_datetime(table["time"]).dt.date
wide = table.pivot_table(index="day", columns="depth", values="temp")
grid = wide[DEPTHS]
print(grid.shape, "missing:", int(grid.isna().sum().sum()))
```
:::

(gp-grid-idea)=
## The idea

**ELI5: the multiplication table.** A multiplication table of 600 rows and 10 columns has 6,000 entries, but nobody has to remember 6,000 numbers. You need the 600 numbers along one edge and the 10 along the other, and every entry is a product of two of them. This only works because the table is **complete** and because every entry is made by the **same rule**. Scratch out one entry, and what is left is not a multiplication table any more.

Our covariance is such a table. How alike are the readings of two thermometers on two days? If the answer is always "how alike the two days are, times how alike the two depths are", then the big matrix is made of two small ones. The name for this is a {term}`Kronecker product <Kronecker product>`.

:::{prf:algorithm} Exact inference on a full grid
:label: gp-grid-alg-method

**Input:** a complete table $\mat{Y}$ of $N_t$ days by $N_s$ depths, a kernel for each side, and the size of the noise.

1. Build the two small matrices $\mat{K}_t$ and $\mat{K}_s$ ([Step 1](#gp-grid-step-1)).
2. Split each of them into its patterns, with one eigendecomposition per side ([Step 3](#gp-grid-step-3)).
3. Rotate the readings into these patterns, one side at a time ([Step 2](#gp-grid-step-2)).
4. Divide each pattern by its variance plus the noise ([Step 3](#gp-grid-step-3)).
5. Rotate back for the map ([Step 4](#gp-grid-step-4)), or add up for the score ([Step 5](#gp-grid-step-5)).
6. If a few readings are missing, patch them ([Step 6](#gp-grid-step-6)).

**Output:** the exact posterior and the exact score. No step approximates anything.
:::

(gp-grid-model)=
## The model

Let $f(t, s)$ be the temperature on day $t$ at depth $s$, minus the mean of that depth over the 600 days. We need three assumptions, and each of them buys something.

:::{prf:assumption} Separable: days and depths don't interact
:label: gp-grid-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k((t, s), (t', s')) = k_t(t, t') k_s(s, s')
$$ (gp-grid-eq-separable)

Let's assume that the {term}`kernel <Kernel>` is {term}`separable <Separable kernel>`: a product of one kernel for the days and one for the depths. Here $k_t(t, t') = \exp(-|t - t'| / \tau)$ with memory $\tau$. For the depths, $k_s(s, s') = a(s) a(s') \exp(-|\tilde{s} - \tilde{s}'| / \ell)$ has one size $a$ for each thermometer, in °C, and a reach $\ell$ in the stretched depth $\tilde{s} = \log(1 + s / 50 \text{ m})$, where the first metres count for more than the last.
:::

:::{aside}
**A1 breaks** when the depths behave differently in different seasons, for example if the thermocline moves through the thermometers. Ours does, so [we come back to it](#gp-grid-breaks).
:::

:::{prf:assumption} A complete grid
:label: gp-grid-a2
:enumerator: A2

Every depth is read on every day. The days and the depths don't have to be evenly spaced (ours are not, from 1 to 500 m), but no pair of them may be missing.
:::

:::{aside}
**A2 breaks** with a single missing reading. [Step 6](#gp-grid-step-6) is about that.
:::

:::{prf:assumption} The same noise on every reading
:label: gp-grid-a3
:enumerator: A3

$$
y_{ij} = f(t_i, s_j) + \varepsilon_{ij}
$$

$$
\varepsilon_{ij} \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

with independent errors of one size $\sigma_\varepsilon$, for day $i = 1, \dots, N_t$ and depth $j = 1, \dots, N_s$.
:::

:::{aside}
**A3 breaks** if some thermometers are noisier than others. One noise per depth is still fine, see [the tip in Step 3](#gp-grid-tip-noise).
:::

Why the exponential, and not something smoother? We let the score decide ([below](#gp-grid-kernels)), and the water under the buoy turns out to be rough.

Notice that A1 says nothing about $k_s$ being smooth, stationary or even a formula. Any valid covariance between ten depths will do. This is useful, since the ocean at 60 m swings by 4.5 °C and at 500 m by 0.3 °C, and no stationary kernel would allow that.

(gp-grid-step-1)=
### Step 1: Write the covariance as a product

Uses [A1](#gp-grid-a1) and [A2](#gp-grid-a2).

We put the readings in a table $\mat{Y} \in \mathbb{R}^{N_t \times N_s}$ with one row per day. To write down a covariance we need them in one long vector, so we read the table row by row: first all depths of day 1, then all depths of day 2, and so on. This gives $\vect{y} = \op{vec}(\mat{Y}) \in \mathbb{R}^{N}$. The order matters, because it decides which matrix comes first.

With $\mat{K}_t \in \mathbb{R}^{N_t \times N_t}$ for the days and $\mat{K}_s \in \mathbb{R}^{N_s \times N_s}$ for the depths, [Eq. %s](#gp-grid-eq-separable) for all pairs of readings at once is

$$
\mat{K} = \mat{K}_t \otimes \mat{K}_s
$$

$$
\mat{K} = \begin{bmatrix} [\mat{K}_t]_{1,1} \mat{K}_s & \ldots & [\mat{K}_t]_{1,N_t} \mat{K}_s \\ \vdots & \ddots & \vdots \\ [\mat{K}_t]_{N_t,1} \mat{K}_s & \ldots & [\mat{K}_t]_{N_t,N_t} \mat{K}_s \end{bmatrix}
$$ (gp-grid-eq-kron)

So the big matrix is $600 \times 600$ copies of the same small one, and each copy is scaled by how alike the two days are.

::::{figure}
:label: fig-gp-grid-product

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "product",
  "alt": "Two small matrices, days by days and depths by depths, next to the large matrix of all readings. The large one is made of scaled copies of the small depth matrix. The chosen entry and its two factors have an orange frame"
}
:::

The same thing for 6 days and 4 depths. Point at the large matrix: every entry is one number from the left, times another one from the left.
::::

The big matrix would have 36 million entries. The two small ones have 360,100 together.

:::{dropdown} Code: the two small matrices

The settings in `theta` are the best ones, which we find [further down](#gp-grid-solved). We give each depth its own size, and we stretch the depths so that the first metres count for more than the last.

```python
import kernellib as kl

# Shapes: T = 600 days; D = 10 depths; N = T D = 6,000 readings

# (T,), (D,), (T, D)
days = jnp.arange(600.0)
depths = jnp.asarray(DEPTHS, dtype=float)
mean = jnp.asarray(grid.to_numpy().mean(axis=0))
Y = jnp.asarray(grid.to_numpy()) - mean


# user
# K_t = [k_t(tᵢ, tⱼ)]: how alike two days are, 1 on the diagonal
# (A,), (B,) → (A, B)
def time_factor(days_a, days_b, theta):
    kernel = kl.Matern(nu=0.5, lengthscale=jnp.exp(theta["log_memory"]))
    return kernel(days_a[:, None], days_b[:, None])


# user
# K_s = [aᵢ aⱼ k_s(wᵢ, wⱼ)]: how alike two depths are, in °C²
# (A,), (B,) → (A, B)
def depth_factor(depths_a, depths_b, theta):
    kernel = kl.Matern(nu=0.5, lengthscale=jnp.exp(theta["log_reach"]))
    # s̃ = log(1 + s / 50 m): the first metres count more than the last
    stretched_a = jnp.log1p(depths_a / 50.0)
    stretched_b = jnp.log1p(depths_b / 50.0)
    # a(s): one size per thermometer, a straight line between them
    size_a = jnp.interp(depths_a, depths, jnp.exp(theta["log_size"]))
    size_b = jnp.interp(depths_b, depths, jnp.exp(theta["log_size"]))
    alike = kernel(stretched_a[:, None], stretched_b[:, None])
    return size_a[:, None] * alike * size_b[None, :]


# the best settings, from the fit further down
SIZES = [1.086, 1.102, 1.805, 2.708, 3.050, 4.233, 3.977, 3.315, 0.814, 0.555]
theta = {
    "log_memory": jnp.log(40.41),
    "log_reach": jnp.log(0.338),
    "log_size": jnp.log(jnp.asarray(SIZES)),
    "log_noise": jnp.log(0.02),
}
K_t = time_factor(days, days, theta)
K_s = depth_factor(depths, depths, theta)
noise_var = jnp.exp(2 * theta["log_noise"])
```
:::

(gp-grid-step-2)=
### Step 2: Multiply one side at a time

Uses [Step 1](#gp-grid-step-1).

Storing less is nice, but we also have to calculate with it. Take any table $\mat{V} \in \mathbb{R}^{N_t \times N_s}$ and multiply its long vector with the big matrix. Written out for one entry, this is a sum over all days and all depths, and the kernel falls apart into a part for each:

$$
[\mat{K} \op{vec}(\mat{V})]_{ij} = \sum_{i'=1}^{N_t} [\mat{K}_t]_{ii'} \sum_{j'=1}^{N_s} V_{i'j'} [\mat{K}_s]_{jj'}
$$

The inner sum doesn't know about $i$, so we need it only once for all days. In matrices, this is **{term}`Roth's lemma <Roth's lemma>`**:

$$
(\mat{K}_t \otimes \mat{K}_s) \op{vec}(\mat{V}) = \op{vec}(\mat{K}_t \mat{V} \mat{K}_s^\top)
$$ (gp-grid-eq-roth)

In other words: first mix the days within each depth, then mix the depths within each day. It is what you do when you blur a picture along the rows and then along the columns, and not over every pair of pixels.

::::{figure}
:label: fig-gp-grid-sweep

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "sweep",
  "alt": "Two bars on a logarithmic scale with the number of multiplications for the large matrix and for one side after the other. For 600 days and 10 depths they are 36 million and 3.66 million"
}
:::

Count the multiplications for a grid of your own. The more even the two sides are, the more you win.
::::

For our cable this is about 10 times less work, since one side is so short. With a satellite image of $300 \times 300$ pixels it would be 150 times less.

:::{dropdown} Code: the lemma, by hand and in the library

```python
import gaussx_linalg as gl
import lineax as lx

psd = lx.positive_semidefinite_tag
factors = [lx.MatrixLinearOperator(K, psd) for K in (K_t, K_s)]

# today (gaussx-linalg)
# K = K_t ⊗ K_s: stores 600² + 10² numbers, not 6,000²
K = gl.Kronecker(*factors)
# K vec(V) = vec(K_t V K_sᵀ)
# (N,) → (N,)
lemma = K.mv(Y.ravel())
by_hand = K_t @ Y @ K_s.T
print(jnp.allclose(lemma.reshape(Y.shape), by_hand))
```
:::

(gp-grid-step-3)=
### Step 3: Two small eigendecompositions, and the noise

Uses [A3](#gp-grid-a3) and [Eq. %s](#gp-grid-eq-roth).

Without noise we would be done. The inverse of a product is the product of the inverses, $\mat{K}^{-1} = \mat{K}_t^{-1} \otimes \mat{K}_s^{-1}$. But the matrix we have to solve with is

$$
\mat{A} = \mat{K}_t \otimes \mat{K}_s + \sigma_\varepsilon^2 \mat{I}
$$

and a sum of a product and an identity is not a product. This looks like the end of it. However, the identity has a nice property: it is the identity in **every** rotated coordinate system. So let's rotate to the system where $\mat{K}$ is diagonal, and there the noise simply adds a number to each entry.

We get that system from the {term}`eigendecompositions <Eigendecomposition>` of the two small matrices:

$$
\mat{K}_t = \mat{Q}_t \op{diag}(\gvect{\gamma}_t) \mat{Q}_t^\top
$$

$$
\mat{K}_s = \mat{Q}_s \op{diag}(\gvect{\gamma}_s) \mat{Q}_s^\top
$$ (gp-grid-eq-eigen)

where the columns of $\mat{Q}_t \in \mathbb{R}^{N_t \times N_t}$ are patterns in time, the columns of $\mat{Q}_s \in \mathbb{R}^{N_s \times N_s}$ are patterns in depth, and $\gvect{\gamma}_t \in \mathbb{R}^{N_t}$ and $\gvect{\gamma}_s \in \mathbb{R}^{N_s}$ are their variances. If you know {term}`EOFs <Empirical orthogonal function>`, these are the EOFs of the **model** and not of the data. With $\mat{Q} = \mat{Q}_t \otimes \mat{Q}_s$, which is a rotation too, we will have:

$$
\mat{A} = \mat{Q} \left( \op{diag}(\gvect{\gamma}_t \otimes \gvect{\gamma}_s) + \sigma_\varepsilon^2 \mat{I} \right) \mat{Q}^\top
$$ (gp-grid-eq-rotated)

The matrix in the middle is diagonal, so its inverse is a division. We write the variances as a table $\gmat{\Gamma} = \gvect{\gamma}_t \gvect{\gamma}_s^\top \in \mathbb{R}^{N_t \times N_s}$, use Roth's lemma for the two rotations, and never leave the shape of the data:

$$
\mat{C} = \mat{Q}_t^\top \mat{Y} \mat{Q}_s
$$

$$
\op{mat}(\mat{A}^{-1} \vect{y}) = \mat{Q}_t \left( \mat{C} \oslash (\gmat{\Gamma} + \sigma_\varepsilon^2) \right) \mat{Q}_s^\top
$$ (gp-grid-eq-solve)

where $\mat{C} \in \mathbb{R}^{N_t \times N_s}$ says how much of each pattern is in the data, $\oslash$ divides entry by entry, and $\op{mat}$ puts a long vector back into the table.

There is a nice way to read this. Every pair of a time pattern $i$ and a depth pattern $j$ is a sheet of $600 \times 10$ numbers. The map keeps a share of it:

$$
c_{ij} \mapsto \frac{\Gamma_{ij}}{\Gamma_{ij} + \sigma_\varepsilon^2} c_{ij}
$$ (gp-grid-eq-shrink)

So the Gaussian process is a filter. A sheet with a lot more variance than the noise passes, and one that is below the noise is removed.

::::{figure}
:label: fig-gp-grid-patterns

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "patterns",
  "alt": "A pattern in time along the top, a pattern in depth on the left, and their product as a coloured sheet. Below it, the share of this sheet that the map keeps, which falls when the noise is raised"
}
:::

Choose one pattern from each side of our cable. The first few are slow and reach over many depths, and further up they are wiggles. Our thermometers have so little noise that the map keeps nearly all of them. Raise the noise, and the wiggles go first.
::::

The price is two eigendecompositions, which grow like $N_t^3 + N_s^3$ and not like $(N_t N_s)^3$.

(gp-grid-tip-noise)=
:::{admonition} Tip: one noise per depth is still fine
:class: tip dropdown

If each thermometer has its own noise, with $\mat{D} = \op{diag}(\sigma_1^2, \dots, \sigma_{N_s}^2)$, then divide every depth by its $\sigma_j$ first. The covariance becomes $\mat{K}_t \otimes \mat{D}^{-1/2} \mat{K}_s \mat{D}^{-1/2} + \mat{I}$, which is [Eq. %s](#gp-grid-eq-rotated) again. Remember to add $-N_t \sum_j \log \sigma_j$ to the score. But a noise that is different for **every single reading** breaks the trick, just like a missing reading does (which is a reading with infinite noise).
:::

:::{dropdown} Code: the solve in five lines

```python
# K_t = Q_t diag(γ_t) Q_tᵀ and K_s = Q_s diag(γ_s) Q_sᵀ
gamma_t, Q_t = jnp.linalg.eigh(K_t)
gamma_s, Q_s = jnp.linalg.eigh(K_s)
# Γ_ij = γ_t,i γ_s,j: the variance of pattern (i, j)
# (T,), (D,) → (T, D)
Gamma = jnp.outer(gamma_t, gamma_s)


# user
# A⁻¹ v, one side at a time
# (T, D) → (T, D)
def solve(V):
    # C = Q_tᵀ V Q_s: how much of each pattern
    amounts = Q_t.T @ V @ Q_s
    # Q_t (C ⊘ (Γ + σ_ε²)) Q_sᵀ
    return Q_t @ (amounts / (Gamma + noise_var)) @ Q_s.T
```
:::

(gp-grid-step-4)=
### Step 4: The map and its error bars

Uses [Eq. %s](#gp-grid-eq-solve).

We want the temperature on every day at depths where no thermometer hangs. The new places are a grid too, $N_{t*}$ days by $N_{s*}$ depths, so the covariance between new and old places is again a product, with $\mat{K}_{*t} \in \mathbb{R}^{N_{t*} \times N_t}$ and $\mat{K}_{*s} \in \mathbb{R}^{N_{s*} \times N_s}$. With $\gvect{\alpha} = \op{mat}(\mat{A}^{-1} \vect{y})$, the mean is Roth's lemma once more:

$$
\mat{M}_* = \mat{K}_{*t} \gvect{\alpha} \mat{K}_{*s}^\top
$$ (gp-grid-eq-mean)

The variance looks harder, since it needs the diagonal of a very large matrix. In the rotated system it is not. With $\mat{B}_t = \mat{K}_{*t} \mat{Q}_t$ and $\mat{B}_s = \mat{K}_{*s} \mat{Q}_s$, the variance on new day $p$ at new depth $q$ is

$$
v_{pq} = k_t(t_p, t_p) k_s(s_q, s_q) - r_{pq}
$$

$$
r_{pq} = \sum_{i=1}^{N_t} \sum_{j=1}^{N_s} \frac{[\mat{B}_t]_{pi}^2 [\mat{B}_s]_{qj}^2}{\Gamma_{ij} + \sigma_\varepsilon^2}
$$ (gp-grid-eq-variance)

where $r_{pq}$ is how much the readings have taught us about this place. This double sum is a product of two matrices with squared entries around a table. So the error bars cost about as much as the map.

::::{figure}
:label: fig-gp-grid-field

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "A map of temperature from the surface to 200 m over 600 days. Warm water fills the upper 40 m in 1996 and reaches below 120 m at the end of 1997. A second view shows an error bar that is almost zero at the thermometers and up to 2.4 °C between them"
}
:::

The upper 200 m on every day, from ten thermometers. Switch to the error bar: it is almost zero at each thermometer and grows in between, up to 2.4 °C in the 40 m gap around 80 m.
::::

:::{dropdown} Code: the map on every day, every 5 m

```python
import gaussx_infer as gi

# a finer grid: every day, every 5 m from the surface to 200 m
new_depths = jnp.arange(0.0, 201.0, 5.0)
prior = [jnp.ones(len(days)), jnp.diag(depth_factor(new_depths, new_depths, theta))]
cross = [
    time_factor(days, days, theta),
    depth_factor(new_depths, depths, theta),
]
# today (gaussx-infer)
# μ_* = K_*X A⁻¹ y and σ_*² = diag(K_** − K_*X A⁻¹ K_X*)
# (T, 41), (T, 41)
mu, var = gi.kronecker_posterior_predictive(
    factors, Y.ravel(), noise_var, Y.shape, cross, K_test_diag_factors=prior
)
mu, var = mu.reshape(len(days), -1), var.reshape(len(days), -1)
```
:::

(gp-grid-step-5)=
### Step 5: The score, and a gradient you can trust

Uses [Eq. %s](#gp-grid-eq-rotated).

We have 13 settings: a size for each of the ten depths, the memory $\tau$, the reach $\ell$ and the noise $\sigma_\varepsilon$. We write them as $\gvect{\theta} \in \mathbb{R}^{13}$ and look for the ones with the highest {term}`marginal likelihood <Marginal likelihood>`. A rotation changes neither a length nor a volume, so it is a sum over the table. With $e_{ij} = \Gamma_{ij} + \sigma_\varepsilon^2$ for the variance of a pattern plus the noise, it is

$$
\log p(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \sum_{i,j} \left( \frac{c_{ij}^2}{e_{ij}} + \log 2 \pi e_{ij} \right)
$$ (gp-grid-eq-score)

The first term asks if each pattern is as large as the model expects, and the second one punishes a model that expects too much of everything.

::::{figure}
:label: fig-gp-grid-dial

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "The score against the memory in time as a curve with one maximum at 40 days, with its two parts and the slope at the chosen point"
}
:::

Move the memory, with all other settings held, and follow the orange slope. A longer memory makes a simpler model that fits less well, and the best trade is at 40 days.
::::

To climb we need the gradient, and here is a trap. If we let autodiff go through the eigendecomposition, it needs the derivative of the eigenvectors, which contains $1 / (\gamma_i - \gamma_{i'})$. A smooth kernel has a lot of eigenvalues that are zero up to rounding. Their differences are rounding errors, and we divide by them. The value of the score is right to the last digit, the gradient can be off by a factor of two, and nothing warns you. (On a grid of $25 \times 25$ with a Gaussian kernel, autodiff gives −285 where −153 is right, see [gaussx#989](https://github.com/jejjohnson/gaussx/issues/989).) Our exponential is rough, so its eigenvalues are far enough apart and it would get away with it. But you don't want your optimiser to depend on that.

But the eigenvectors are only a tool, and the score doesn't depend on which ones we take inside a group of equal eigenvalues. So we don't need their derivative at all. With $\vect{w} = \mat{A}^{-1} \vect{y} \in \mathbb{R}^{N}$ (this is $\gvect{\alpha}$ as one long vector), and $\partial$ for the derivative with respect to one of the settings, the gradient of any Gaussian score is

$$
\partial \log p = \frac{1}{2} \vect{w}^\top (\partial \mat{A}) \vect{w} - \frac{1}{2} \op{tr}(\mat{A}^{-1} \partial \mat{A})
$$ (gp-grid-eq-gradient)

and the trace only asks how each **eigenvalue** moves, which is harmless:

$$
\partial \gamma_i = \vect{q}_i^\top (\partial \mat{K}_t) \vect{q}_i
$$

where $\vect{q}_i \in \mathbb{R}^{N_t}$ is column $i$ of $\mat{Q}_t$ (and the same for the depths). In code this is two calls to `stop_gradient`.

:::{dropdown} Code: a score with the right gradient

`kronecker_mll` in gaussx gives the same value. Its gradient still goes through the eigenvectors ([gaussx#989](https://github.com/jejjohnson/gaussx/issues/989)), so use it to compare models, and use this one to fit them.

```python
# user
# log p(y; θ) with a gradient that never differentiates an eigenvector
# → ()
def score(theta, Y):
    K_t = time_factor(days, days, theta)
    K_s = depth_factor(depths, depths, theta)
    noise_var = jnp.exp(2 * theta["log_noise"])
    stop = jax.lax.stop_gradient
    Q_t = jnp.linalg.eigh(stop(K_t))[1]
    Q_s = jnp.linalg.eigh(stop(K_s))[1]
    # γ_i = q_iᵀ K q_i, so ∂γ_i = q_iᵀ (∂K) q_i
    gamma_t = jnp.sum(Q_t * (K_t @ Q_t), axis=0)
    gamma_s = jnp.sum(Q_s * (K_s @ Q_s), axis=0)
    noisy = jnp.outer(gamma_t, gamma_s) + noise_var
    # α = A⁻¹ y
    alpha = stop(Q_t @ ((Q_t.T @ Y @ Q_s) / noisy) @ Q_s.T)
    # 2 yᵀα − αᵀ A α: equal to yᵀ A⁻¹ y, and so is its first derivative
    fit = 2 * jnp.sum(Y * alpha)
    fit -= jnp.sum(alpha * (K_t @ alpha @ K_s.T + noise_var * alpha))
    volume = jnp.sum(jnp.log(noisy))
    return -0.5 * (fit + volume + Y.size * jnp.log(2 * jnp.pi))


value, slopes = jax.value_and_grad(score)(theta, Y)
# today (gaussx-infer): the same value
library = gi.kronecker_mll(factors, Y.ravel(), noise_var, Y.shape)
print(jnp.allclose(value, library))
```
:::

(gp-grid-solved)=
### Running example: The settings of the cable

| Setting | Symbol | Best value | Unit |
|:--|:--|--:|:--|
| Size at 1, 60, 100 and 500 m | $a$ | 1.1, 3.0, 4.2, 0.6 | °C |
| Memory in time | $\tau$ | 40 | days |
| Reach in depth, near 60 m | $\ell$ | 37 | m |
| Noise | $\sigma_\varepsilon$ | 0.02 (the least we allow) | °C |
| Score |  | −2,124 | nats |

**What these numbers say about the Pacific.** The sizes follow the thermocline: the temperature moves most between 60 and 140 m, where the warm water came down, and hardly at all at 500 m. After 40 days, two readings of the same thermometer still have a correlation of $e^{-1}$, about 0.37. And one thermometer can speak for its neighbours over a few tens of metres, so the cable is only just dense enough.

The noise needs an honest word. The score would like it to be zero, because a daily mean of a good thermometer has no scatter that this model can tell from real weather. We don't let it go below 0.02 °C, which is the accuracy that [NOAA gives for the better ones](https://pmel.noaa.gov/gtmba/node/18). So on this cable the noise is nearly nothing. The two eigendecompositions don't care, and with a satellite or a cheap sensor they are the part that you can't do without.

(gp-grid-kernels)=
**How rough is the water?** We fitted all settings again for a smoother kernel on each side, the Matérn-3/2, which has a slope everywhere:

| Kernel in time | Kernel in depth | Memory, days | Noise, °C | Score, nats |
|:--|:--|--:|--:|--:|
| exponential | exponential | 40 | 0.02 | **−2,124** |
| exponential | Matérn-3/2 | 51 | 0.02 | −2,221 |
| Matérn-3/2 | exponential | 3.9 | 0.09 | −2,977 |
| Matérn-3/2 | Matérn-3/2 | 5.1 | 0.15 | −3,098 |

A smooth curve in time is worse by more than 850 nats. The temperature at the thermocline jumps by degrees from one day to the next, since internal waves lift and drop it. To follow that, a smooth kernel has to shorten its memory to a few days and call the rest noise.

:::{dropdown} Code: fit the settings

```python
from jax.flatten_util import ravel_pytree
from scipy.optimize import minimize

# a first guess
start = {
    "log_memory": jnp.log(30.0),
    "log_reach": jnp.log(0.5),
    "log_size": jnp.log(jnp.std(Y, axis=0)),
    "log_noise": jnp.log(0.1),
}
flat, unflatten = ravel_pytree(start)
climb = jax.jit(jax.value_and_grad(lambda v: -score(unflatten(v), Y)))
# the noise may not go below 0.02 °C
lowest = unflatten(jnp.full(flat.shape, -jnp.inf)) | {"log_noise": jnp.log(0.02)}
bounds = [(low, None) for low in np.asarray(ravel_pytree(lowest)[0])]
found = minimize(climb, flat, jac=True, method="L-BFGS-B", bounds=bounds)
best = unflatten(jnp.asarray(found.x))
print(-found.fun, jnp.exp(best["log_memory"]))  # −2123.9 nats, 40.4 days
```
:::

(gp-grid-test)=
### Running example: Hide a thermometer

Is the map right between the thermometers? We can't see it there, but we can hide a thermometer that we do have. We take one away, fit all settings again without it, and predict its 600 days from the other nine. We do this for the eight depths from 10 to 200 m.

::::{figure}
:label: fig-gp-grid-hidden

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Daily temperature at a hidden depth as a black line, with the guess from the other thermometers in blue and a wide band around it. The guess follows the black line, and the band is about twice as wide as the errors"
}
:::

Choose the thermometer to hide. The guess follows the big swings of the El Niño at every depth. The band is a lot wider than it needs to be.
::::

| Hidden | Our error | The simple rival | Its error | Mean error bar | Inside two error bars |
|:--|--:|:--|--:|--:|--:|
| One thermometer, 10 to 200 m | 1.01 °C | a straight line between the neighbours | 1.01 °C | 2.0 °C | 99.9 % |
| 40 days at 80 m, six times | 0.57 °C | a straight line between the neighbours | 0.58 °C | 1.2 °C | 100 % |

The errors are root mean squares. For the second row we bring back the thermometer at 80 m, hide 40 of its good days at a time, and patch them as in [Step 6](#gp-grid-step-6). A straight line in **time** through these gaps is off by 1.17 °C.

So overall our Gaussian process is as good as a straight line between the neighbours, and not better. It wins at 140 and 200 m, where the gaps are wide, and it loses from 45 to 120 m, right in the thermocline. This is not a bug, and we can read it off [Eq. %s](#gp-grid-eq-mean). Without noise, $\gvect{\alpha} = \mat{K}_t^{-1} \mat{Y} \mat{K}_s^{-1}$, and on the days that we have measured $\mat{K}_{*t} = \mat{K}_t$. So the two time matrices cancel:

$$
\mat{M}_* = \mat{K}_t \mat{K}_t^{-1} \mat{Y} \mat{K}_s^{-1} \mat{K}_{*s}^\top = \mat{Y} \mat{K}_s^{-1} \mat{K}_{*s}^\top
$$ (gp-grid-eq-cancel)

Each day is a weighted mean of the readings **of that day**, and the other 599 days don't enter. This holds for every separable kernel on a full grid without noise, no matter how good $k_t$ is. The memory only starts to help when there is noise to average away, a hole to fill, or a whole day without readings.

What we do get on top of the straight line is an error bar, and here it is about twice too wide. The table below says why. It shows how alike two neighbouring thermometers are from one day to the next, how alike their monthly means are, and what the model believes:

| Neighbours | Day to day | Month to month | The model |
|:--|--:|--:|--:|
| 25 and 45 m | 0.37 | 0.99 | 0.50 |
| 60 and 100 m | 0.30 | 0.94 | 0.40 |
| 120 and 140 m | 0.62 | 0.98 | 0.72 |

The slow changes move the whole cable together, while the daily ones are almost private to each depth. A product has only **one** $\mat{K}_s$ for both. It settles close to the daily answer, since there are a lot more days than months, and then it thinks that a neighbour knows less about the slow changes than it really does. This is [A1](#gp-grid-a1) failing. The repair is a sum of two products, one slow and one fast, and that is the next tutorial, 3.4 in [chapter 3](#gp-ch3).

(gp-grid-step-6)=
### Step 6: One missing reading, and how to patch it

Breaks [A2](#gp-grid-a2).

Now we bring back the eleventh thermometer, at 80 m. It worked for 525 days and was silent for 75, from 28 May to 1 July and from 12 July to 20 August 1997. We now have $600 \times 11 = 6{,}600$ places and 6,525 readings.

What happens to our product? For a missing reading we have to delete one row and one column of the big matrix. The copy of $\mat{K}_s$ for that day is now smaller than all the others, so it is no longer "the same matrix, scaled". And 6,599 readings can't be written as a number of days times a number of depths in the first place.

::::{figure}
:label: fig-gp-grid-hole

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "hole",
  "alt": "A table of seven days by five depths next to its covariance matrix. Tapping a reading removes it, and a row and a column of the matrix with it. One missing reading breaks the product, a whole missing day or depth does not"
}
:::

Tap readings to remove them. A single one breaks the product, but a whole day or a whole depth doesn't.
::::

The usual ways out are not great. We can drop the thermometer or drop the 75 days, and lose hundreds of good readings. We can go back to the dense matrix. Or we can interpolate the hole first and pretend that we measured it, which makes the error bar far too small.

So let's do something better. We keep the full grid, and we ask what it takes to make the holes irrelevant. Let $\mat{P} = \mat{A}^{-1}$ be the inverse for the **full** grid, and sort its rows into observed ($o$, 6,525 of them) and missing ($m$, 75 of them). The inverse that we want is the one of the observed block $\mat{A}_{oo}$, and by the block inverse (a Schur complement) it is

$$
\mat{A}_{oo}^{-1} = \mat{P}_{oo} - \mat{P}_{om} \mat{P}_{mm}^{-1} \mat{P}_{mo}
$$ (gp-grid-eq-patch)

$$
\log |\mat{A}_{oo}| = \log |\mat{A}| + \log |\mat{P}_{mm}|
$$ (gp-grid-eq-patch-volume)

All blocks of $\mat{P}$ come from [Step 3](#gp-grid-step-3): column $m$ of $\mat{P}$ is one solve with a table that is 1 at the hole and 0 everywhere else. So we need 75 cheap solves, and one dense matrix of $75 \times 75$. The result is exact.

:::{prf:algorithm} Patch a few holes
:label: gp-grid-alg-patch

**Input:** a table $\mat{Y}_0$ with zeros in its $M$ holes, and the solve of [Step 3](#gp-grid-step-3).

1. Solve as if the zeros were readings: $\gvect{\alpha}_0 = \mat{P} \vect{y}_0$.
2. For each hole, solve with a 1 in it, for the columns $\mat{P}_{\cdot m} \in \mathbb{R}^{N \times M}$.
3. Take away what the zeros did: $\gvect{\alpha} = \gvect{\alpha}_0 - \mat{P}_{\cdot m} \mat{P}_{mm}^{-1} [\gvect{\alpha}_0]_m$.

**Output:** the exact weights $\gvect{\alpha}$. They are zero in every hole, which is a free check.
:::

::::{figure}
:label: fig-gp-grid-silent

:::{anywidget} figures/grid.mjs
:css: figures/start.css

{
  "figure": "silent",
  "alt": "The daily readings at 80 m from April to September 1997 with two gaps. A curve fills the gaps and follows the wiggles of the thermometers at 60 and 100 m, with a band that is widest in the middle of each gap"
}
:::

The thermometer at 80 m in 1997, with its two gaps filled from all other readings. The curve gets its wiggles from the neighbours at 60 and 100 m, which kept working, and its ends from the last and first days at 80 m.
::::

Here the memory in time does help. [Eq. %s](#gp-grid-eq-cancel) needs a complete table, and with a hole in it the days before and after count too. We have already tested this on 40 good days at a time ([above](#gp-grid-test)): the patch is off by 0.57 °C, and a straight line in time by twice as much.

This is good as long as the holes are few, since we need one solve per hole and then $M^3$. A satellite image with half of its pixels under clouds has far too many. Then we go for an iterative solver, which only needs products and not an inverse: multiply on the full grid, and mask. This is [chapter 8](#gp-ch8), and 8.4 is exactly this case.

:::{dropdown} Code: patch the 75 holes

```python
# eleven thermometers now: 80 m is back, with its 75 silent days
with_80 = jnp.asarray(wide[sorted([*DEPTHS, 80])].to_numpy())
depths_11 = jnp.asarray(sorted([*DEPTHS, 80]), dtype=float)
holes = jnp.isnan(with_80)
day_of, depth_of = jnp.nonzero(holes)
# a hole gets the value 0; the patch below makes sure that it doesn't matter
Y_11 = jnp.where(holes, 0.0, with_80 - jnp.nanmean(with_80, axis=0))

# the size at 80 m is a straight line between its neighbours here
gamma_s, Q_s = jnp.linalg.eigh(depth_factor(depths_11, depths_11, theta))
Gamma = jnp.outer(gamma_t, gamma_s)

# P_·m = A⁻¹ E_m: one solve per hole
# (75,) → (75, T, 11)
units = jnp.zeros((len(day_of), *Y_11.shape))
units = units.at[jnp.arange(len(day_of)), day_of, depth_of].set(1.0)
columns = jax.vmap(solve)(units)
# P_mm: how the holes talk to each other
# (75, 75)
P_mm = columns[:, day_of, depth_of]
# α = P y₀ − P_·m P_mm⁻¹ [P y₀]_m
# (T, 11)
rough = solve(Y_11)
repair = jnp.linalg.solve(P_mm, rough[day_of, depth_of])
alpha = rough - jnp.einsum("m,mij->ij", repair, columns)
# the holes have no say
print(jnp.abs(alpha[day_of, depth_of]).max() < 1e-9)
```
:::

(gp-grid-cost)=
## What it costs

We timed one score on a cloud machine with four cores, the settings and the readings as above. Both ways give the same −2,123.8539 nats.

| Job | Dense | Two small ones |
|:--|--:|--:|
| Numbers in the covariance | 36,000,000 | 360,100 |
| Memory for one score, our 6,000 readings | 576 MB | 14 MB |
| Time for one score, our 6,000 readings | 0.63 s | 0.03 s |
| Memory for ten years of the same cable, 36,500 readings | about 21 GB (not run) | 0.53 GB |
| Time for ten years of the same cable | about 2.5 min (not run) | 2.4 s |

The two that we did not run are scaled up from our 6,000 readings, the memory with $N^2$ and the time with $N^3$. A fit needs a few dozen scores. For the ten years that is two minutes against an afternoon.

The time of the second column is almost only the 600 days. This is typical: **the longest side decides**. When one side is very long, like ten years of hourly data, give that side to a [Kalman filter](#gp-state-space) and keep the other side as it is.

And nothing stops at two sides. This cable has neighbours all along the equator. So days, depths and longitudes would be $\mat{K}_t \otimes \mat{K}_s \otimes \mat{K}_\lambda$, with three small eigendecompositions and everything else as before.

(gp-grid-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-grid-a1), separable | slow and fast changes reach over different depths ([ours do](#gp-grid-test)) | a sum of two products, which is 3.4 in [chapter 3](#gp-ch3) |
| [A1](#gp-grid-a1), separable | the depths behave differently in different seasons, or a signal travels: down the cable, or along the equator | settings that change in time, or a kernel that knows the speed |
| [A2](#gp-grid-a2), complete | a few readings are missing | [the patch](#gp-grid-step-6) |
| [A2](#gp-grid-a2), complete | many are missing, or the places are scattered | an iterative solver with a mask ([chapter 8](#gp-ch8)) |
| [A3](#gp-grid-a3), one noise | each depth has its own | [divide by it first](#gp-grid-tip-noise) |
| [A3](#gp-grid-a3), one noise | each reading has its own | an iterative solver, as for many holes |

The second row deserves a word, because we know that it is wrong here too. In 1996 the thermocline was at about 40 m, and there the thermometers at 25 and 60 m told different stories. At the end of 1997 it was at 130 m, and the same two were in the same warm water. One $\mat{K}_s$ for all 600 days has to be a compromise between these.

How much does this cost us? We cut the record into two halves of 300 days and fit them once with shared settings and once with settings of their own. The score goes from −2,061 to −999 nats, which is a lot for 13 more settings. The first half wants its largest size at 60 m (2.1 °C) and the second half at 120 m (3.7 °C), so the thermocline is what the settings are chasing. The honest answer is to pay for a richer model, and not to keep the product because it is cheap.

(gp-grid-which)=
## Which one to use

| Your data | Use |
|:--|:--|
| A complete table, up to a few thousand on the longest side | this page |
| A complete table with a few hundred holes | this page, with [the patch](#gp-grid-step-6) |
| Under about 5,000 readings, any shape | [the dense solve](../notebooks/exact_gp_regression.ipynb), it is simpler |
| A complete and even grid that wraps round, and a stationary kernel | the [FFT](#gp-spectral), with no eigendecomposition at all |
| One very long side | a [Kalman filter](#gp-state-space) along it |

(gp-grid-reference)=
## Words and symbols

:::{glossary}
Kronecker product
: The matrix $\mat{A} \otimes \mat{B}$, made of one copy of $\mat{B}$ for each entry of $\mat{A}$, scaled by that entry.

Separable kernel
: A kernel that is a product of one kernel for each input, for example one for time and one for depth.

Roth's lemma
: The rule that a Kronecker product times a long vector is the same as multiplying the table from its two sides. Also called the vec trick [@vanloan2000].

Eigendecomposition
: A symmetric matrix written as a rotation, a stretch along each axis, and the rotation back.

Empirical orthogonal function
: A pattern from the eigendecomposition of the covariance that was estimated from data. The oceanographer's name for a principal component.

Thermocline
: The layer where the temperature drops quickly with depth. It separates the warm water at the surface from the cold water below.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$, $s$ | day, depth | $\mathbb{R}$ | days, m |
| $\tilde{s}$ | stretched depth, $\log(1 + s / 50 \text{ m})$ | $\mathbb{R}$ | — |
| $N_t$, $N_s$, $N$, $M$ | days, depths, places on the grid, holes | — | — |
| $\mat{Y}$, $\vect{y}$ | readings minus the mean of their depth, as a table and row by row | $\mathbb{R}^{N_t \times N_s}$, $\mathbb{R}^{N}$ | °C |
| $\mat{K}_t$, $\mat{K}_s$ | covariance of the days, and of the depths | $\mathbb{R}^{N_t \times N_t}$, $\mathbb{R}^{N_s \times N_s}$ | —, °C² |
| $\mat{K}$, $\mat{A}$ | covariance of all places, without and with the noise | $\mathbb{R}^{N \times N}$ | °C² |
| $\mat{Q}_t$, $\mat{Q}_s$ | patterns in time and in depth, one per column | $\mathbb{R}^{N_t \times N_t}$, $\mathbb{R}^{N_s \times N_s}$ | — |
| $\gvect{\gamma}_t$, $\gvect{\gamma}_s$, $\gmat{\Gamma}$ | variances of the patterns, and of each pair | $\mathbb{R}^{N_t}$, $\mathbb{R}^{N_s}$, $\mathbb{R}^{N_t \times N_s}$ | —, °C², °C² |
| $\mat{C}$ | how much of each pair of patterns is in the readings | $\mathbb{R}^{N_t \times N_s}$ | °C |
| $\gvect{\alpha}$ | weights $\mat{A}^{-1} \vect{y}$, as a table | $\mathbb{R}^{N_t \times N_s}$ | 1/°C |
| $\mat{M}_*$, $v_{pq}$ | mean and variance at the new places | $\mathbb{R}^{N_{t*} \times N_{s*}}$, $\mathbb{R}$ | °C, °C² |
| $\mat{P}$ | inverse of $\mat{A}$ for the full grid | $\mathbb{R}^{N \times N}$ | 1/°C² |
| $a$, $\tau$, $\ell$, $\sigma_\varepsilon$, $\gvect{\theta}$ | size of each depth, memory, reach, noise, and all 13 together | $\mathbb{R}^{N_s}$, $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{13}$ | °C, days, stretched depth, °C |
:::

The readings, the fits and the figures are in [GeoBench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-full-grid). The method for a full grid is from Saatçi's thesis [@saatci2012], which also treats more than two sides. The page grew out of gaussx's notebook on [a 2-D grid](https://jejjohnson.github.io/gaussx/gp-2d-grid/).
