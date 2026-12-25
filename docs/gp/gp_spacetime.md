---
title: "4.3 · Space × time: neighbours on the map and in the calendar"
subtitle: "Gaussian processes · the precision form"
short_title: "4.3 Space × time"
description: "Sixty days of sea level south of Africa from seven satellites: how the precision of a map and the precision of a time series multiply into one sparse matrix, how a second field is stacked next to the first, and what the extra dimension costs."
label: "gp-spacetime"
date: "2026-12-25"
keywords: ["Gaussian processes", "precision matrix", "space-time", "Kronecker product", "SPDE", "altimetry", "Agulhas rings", "pyrox-lgm"]
---

+++ {"part": "abstract"}

A satellite only sees the sea along a thin line, so to draw a map we have to borrow from the lines of the days before and after. In the precision form this is a small step: the map has a list of neighbours in space, the calendar has a list of neighbours in time, and the product of the two is still a short list. The readings may lie anywhere, since they only add to it. We use this to follow the sea level south of Africa for 60 days, and we stack a second field next to the first one, for the error that a whole satellite pass has in common. It predicts a satellite that it has never seen to 5.8 cm, where a map that ignores the time makes an error of 8 to 10 cm. At the end we count what the third dimension costs us, because this is where the sparse matrix stops being cheap.

+++

(gp-spacetime-problem)=
## The problem

In [3.3](#gp-grid) we multiplied a covariance in time with a covariance in depth, and the big solve became two small ones. This needed a full table, with every thermometer read on every day. Satellites don't give us that. An altimeter measures the height of the sea straight below it, along a line, and it comes back to the same line after 10 days or more. So on any day most of the map is empty, and the few lines that we have are never the same ones.

The question of this page is: can we keep the idea of the product, one part for space and one for time, when the readings are scattered all over the place?

### Running example: The rings that leave the Agulhas

South of Africa the warm Agulhas Current comes down from the Indian Ocean, turns around and flows back. At the turn it loses large rings of warm water, a few hundred kilometres wide, which drift away to the north-west into the Atlantic [@schouten2000]. The water in a ring is warm and light, so the sea stands several tens of centimetres higher there, and an altimeter can see it.

::::{figure}
:label: fig-gp-spacetime-data

:::{anywidget} figures/spacetime.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A box of ocean south of Africa with the satellite tracks of three days as coloured dots, high water in orange and low water in blue. A slider moves through 60 days, and a button collects the tracks of nine days"
}
:::

What seven satellites see in three days, and in nine. Move through the 60 days: the tracks change every time, and the rings underneath move slowly.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Box, 8 to 20° E and 44 to 36° S |  | 1,020 × 890 | km |
| Days, from 5 February 2024 |  | 60 | days |
| Readings, each the mean of 33 km along a track | $N$ | 10,174 | — |
| Passes of a satellite over the box | $N_b$ | 454 | — |
| Mean of the readings |  | 12 | cm |
| Lowest and highest reading |  | −89 to 98 | cm |
| Nodes in space, every 50 km, with a margin of 150 km | $N_s$ | 28 × 25 = 700 | — |
| Steps in time, every 3 days | $N_t$ | 21 | — |
| Nodes in space and time | $N_x = N_s N_t$ | 14,700 | — |

The readings are the {term}`sea level anomaly <Sea level anomaly>` of Copernicus Marine [@taburet2019], the same product as in [chapter 1](#gp-start). The sea stands 12 cm higher than its mean from 1993 to 2012 (this is mostly the sea level rise since then), and we take this mean out before we start. We want three things: a map for every step with an error bar, the settings of the model, and an honest test on a satellite that the model has never seen.

(gp-spacetime-idea)=
## The idea

**ELI5: the observer and the neighbours.** You look after one square of the map, and you want to guess its height today. You could call every other square on every other day, all 14,699 of them. Or you call the squares around you, and you look at what your own square and the squares around it did in the step before and will do in the step after. Once you know these, a call to somebody far away or to last month tells you nothing new. So everybody keeps a **short list**, and the lists of all squares together are the whole model.

There are two lists that we already know. A map has one, which is the lattice of the [precision form](#gp-precision-step-2), and a time series has one too: yesterday and tomorrow. The product of two short lists is a short list.

:::{prf:algorithm} A map in space and time from scattered readings
:label: gp-spacetime-alg-method

**Input:** readings $\vect{y}$ with their place, day and pass, a lattice in space, steps in time, and the settings.

1. Write the sparse precision of the map, $\gmat{\Lambda}_s$, and of the time steps, $\gmat{\Lambda}_t$ ([Step 1](#gp-spacetime-step-1)).
2. Multiply them into the precision of the sea in space and time ([Step 2](#gp-spacetime-step-2)).
3. Stack one offset per satellite pass below it ([Step 4](#gp-spacetime-step-4)).
4. Add what the readings know ([Step 3](#gp-spacetime-step-3)).
5. Factor the sum once ([Step 5](#gp-spacetime-step-5)).
6. Read the maps and the error bars from the factor ([Step 6](#gp-spacetime-step-6)), or the score ([Step 7](#gp-spacetime-step-7)).

**Output:** the exact posterior of the model on the lattice, for every step at once.
:::

### What is new compared to its neighbours

This is the third time that space and time meet in this series, so it is worth saying who does what:

| | What is multiplied | Readings | What it stores |
|:--|:--|:--|:--|
| [3.3, a full grid](#gp-grid) | two covariances | a complete table | two small dense matrices |
| **4.3, this page** | two **precisions** | anywhere | one large sparse matrix |
| 6.3, state space ([chapter 6](#gp-ch6)) | a map that steps through time | anywhere, one step after the other | one dense covariance of the map per step |

The last two are close relatives, and [Step 5](#gp-spacetime-step-5) shows where they are the same.

(gp-spacetime-model)=
## The model

Let $x(\vect{s}, t)$ be the height of the sea at place $\vect{s} \in \mathbb{R}^2$ (km east and north) and time $t \in \mathbb{R}$ (days). We only keep it at the nodes: $x_{t,s}$ is the height at step $t = 1, \dots, N_t$ and node $s = 1, \dots, N_s$. We read them step by step into one long vector $\vect{x} \in \mathbb{R}^{N_x}$, first the whole map of step 1, then the whole map of step 2, and so on.

:::{prf:assumption} In space, a node only needs the nodes around it
:label: gp-spacetime-a1
:enumerator: A1

Let's assume that the map of one step is a Matérn field with smoothness 1, written on a lattice of spacing $h$ as in the [precision form](#gp-precision-step-2). Given its 12 nearest nodes, a node does not depend on the rest of the map.
:::

:::{aside}
**A1 breaks** if the sea has features smaller than two or three nodes. Then we need a finer lattice, and [Step 5](#gp-spacetime-step-5) shows the bill.
:::

:::{prf:assumption} In time, a step only needs the step before and the step after
:label: gp-spacetime-a2
:enumerator: A2

$$
x_{t,s} = \rho x_{t-1,s} + \eta_{t,s}
$$

$$
\rho = e^{-\Delta_t / \tau}
$$ (gp-spacetime-eq-rho)

where $\Delta_t = 3$ days is the length of a step, $\tau$ the memory in days, and $\rho \in (0, 1)$ the share that is left after one step. What is new in a step, $\eta_{t,s}$, does not depend on the past.
:::

:::{aside}
**A2 breaks** if the sea changes smoothly, with a speed that carries over from one step to the next. Then each node needs its speed as a second number, as in [chapter 1](#gp-start-forms).
:::

:::{prf:assumption} Separable: the new part looks like the old part
:label: gp-spacetime-a3
:enumerator: A3

The new part $\gvect{\eta}_t \in \mathbb{R}^{N_s}$ has the same pattern in space as the map itself, only smaller: its covariance is $(1 - \rho^2) \gmat{\Sigma}_s$, where $\gmat{\Sigma}_s = \gmat{\Lambda}_s^{-1}$ is the covariance of one map. So large and small features are forgotten at the same speed, and nothing travels.
:::

:::{aside}
**A3 breaks** when a ring drifts, and our rings do. [We come back to it](#gp-spacetime-breaks).
:::

:::{prf:assumption} A reading is the sea, plus an error of its pass, plus noise
:label: gp-spacetime-a4
:enumerator: A4

$$
y_n = \vect{h}_n^\top \vect{x} + b_{p(n)} + \varepsilon_n
$$

$$
b_p \sim \mathcal{N}(0, \sigma_b^2)
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-spacetime-eq-reading)

for reading $n = 1, \dots, N$ on pass $p(n) \in \{1, \dots, N_b\}$. The weights $\vect{h}_n \in \mathbb{R}^{N_x}$ interpolate between the nodes around the reading. The offset $b_p$ is the same for a whole pass, and the noise $\varepsilon_n$ is new for each reading.
:::

:::{aside}
**A4 breaks** if the error of a pass is a slope and not a constant. Then a pass gets two numbers instead of one.
:::

Why the offset? A satellite crosses our box in about two minutes. If its orbit is known 2 cm too high, then every reading of this pass is 2 cm too high. The data centre removes most of this before we get the data, so what is left may be very small. We let the score decide.

(gp-spacetime-step-1)=
### Step 1: Two short lists

Uses [A1](#gp-spacetime-a1) and [A2](#gp-spacetime-a2).

For the map we take the sparse {term}`precision <Precision matrix>` that we derived for the Gulf Stream, where it was called $\mat{Q}$ ([Eq. %s](#gp-precision-eq-matern) of the precision form):

$$
\gmat{\Lambda}_s = \frac{h^2}{4 \pi \kappa^2 \sigma_x^2} \left( \kappa^2 \mat{I} + \frac{1}{h^2} \mat{L}_s \right)^2
$$ (gp-spacetime-eq-space)

with $\kappa = \sqrt{8} / r$, where $r$ is the {term}`range <Range>` in km, $\sigma_x$ is the size of the anomalies in cm, and $\mat{L}_s \in \mathbb{R}^{N_s \times N_s}$ is the five-point Laplacian of the lattice. For the time steps, the precision of [A2](#gp-spacetime-a2) with variance 1 has three diagonals (this is the chain of 4.1 in [chapter 4](#gp-ch4)):

$$
\gmat{\Lambda}_t = \frac{1}{1 - \rho^2} \begin{bmatrix} 1 & -\rho & & \\ -\rho & 1 + \rho^2 & \ddots & \\ & \ddots & \ddots & -\rho \\ & & -\rho & 1 \end{bmatrix}
$$ (gp-spacetime-eq-time)

The size $\sigma_x$ is only in one of them. If both had a size, the data could only tell us their product.

(gp-spacetime-step-2)=
### Step 2: Multiply the lists

Uses [A3](#gp-spacetime-a3).

The separable covariance is a {term}`Kronecker product <Kronecker product>`, $\gmat{\Sigma}_x = \gmat{\Sigma}_t \otimes \gmat{\Sigma}_s$, and the inverse of a product is the product of the inverses. So we will have:

$$
\gmat{\Lambda}_x = \gmat{\Lambda}_t \otimes \gmat{\Lambda}_s
$$ (gp-spacetime-eq-product)

$$
\gmat{\Lambda}_x = \frac{1}{1 - \rho^2} \begin{bmatrix} \gmat{\Lambda}_s & -\rho \gmat{\Lambda}_s & & \\ -\rho \gmat{\Lambda}_s & (1 + \rho^2) \gmat{\Lambda}_s & \ddots & \\ & \ddots & \ddots & -\rho \gmat{\Lambda}_s \\ & & -\rho \gmat{\Lambda}_s & \gmat{\Lambda}_s \end{bmatrix}
$$

A row of $\gmat{\Lambda}_s$ has at most 13 entries and a row of $\gmat{\Lambda}_t$ at most 3, so a row of the product has at most 39. The covariance of the same 14,700 nodes has 216 million entries and none of them is zero, whereas the precision has 523,014.

What does such a row say? Let's take the height of one node, given all others. For a single map, the best guess from the nodes around it is

$$
\bar{x}_{t,s} = -\frac{1}{[\gmat{\Lambda}_s]_{ss}} \sum_{s' \neq s} [\gmat{\Lambda}_s]_{ss'} x_{t,s'}
$$

and with the steps before and after, [Eq. %s](#gp-spacetime-eq-product) gives

$$
\mathbb{E}[x_{t,s} \mid \text{all others}] = \bar{x}_{t,s} + \frac{\rho}{1 + \rho^2} \sum_{t' = t \pm 1} \left( x_{t',s} - \bar{x}_{t',s} \right)
$$ (gp-spacetime-eq-conditional)

This is how a forecaster would do it. Start from what the neighbours say **today**. Then ask how wrong the neighbours were about this node in the step before and in the step after, and correct for a part of it. If the neighbours are always too low here, then they are probably too low today as well.

::::{figure}
:label: fig-gp-spacetime-neighbours

:::{anywidget} figures/spacetime.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "Three small maps of five by five nodes, for the step before, the same step and the step after. The node in question is in the middle one. The weights of the four nearest nodes are positive in the same step and negative in the steps before and after, and the node itself has a positive weight in the steps before and after"
}
:::

The 38 neighbours of one node and their weights, computed from the equations above. Orange counts for, blue counts against, and a cross marks a node with no say at all. Make the memory shorter and the steps before and after fade away.
::::

Notice the signs in the steps before and after: the node itself counts for, but the nodes around it count **against**. They are the $\bar{x}_{t',s}$ of the equation, with a minus in front.

(gp-spacetime-step-3)=
### Step 3: The readings add to the list

Uses [A4](#gp-spacetime-a4), for now without the offsets.

A reading lies between four nodes in space and between two steps in time, so its row $\vect{h}_n$ has 8 weights that add up to one. We stack the rows in $\mat{H}_x \in \mathbb{R}^{N \times N_x}$. Conditioning is an addition, as always in this form:

$$
\gmat{\Lambda}_{x \mid y} = \gmat{\Lambda}_x + \frac{1}{\sigma_\varepsilon^2} \mat{H}_x^\top \mat{H}_x
$$ (gp-spacetime-eq-add)

$$
\gmat{\Lambda}_{x \mid y} \gvect{\mu}_{x \mid y} = \frac{1}{\sigma_\varepsilon^2} \mat{H}_x^\top \vect{y}
$$

Here is the point of the whole page. In 3.3 the noise and a missing reading both destroyed the product, and we had to work around them. The sum above is not a product any more either, but we never needed it to be one. We only need it to be **sparse**, and it is. A reading ties its 8 nodes together, and these 8 were already on each other's lists. So the readings change the numbers in the matrix, and they don't add a single new entry.

This has a nice consequence: a second reading in the same place costs nothing in the solve. We could use every reading along the track instead of the mean of five, and the matrix would keep its size and its pattern.

(gp-spacetime-step-4)=
### Step 4: A second field, stacked and not added

Uses [A4](#gp-spacetime-a4).

A reading is now a **sum** of two unknown fields, the sea $\vect{x}$ and the offsets $\vect{b} \in \mathbb{R}^{N_b}$. In the moment form we would simply add the two covariances, as [3.4](#gp-sums) does. Can we add the two precisions? No, because the precision of a sum is

$$
\left( \mat{H}_x \gmat{\Lambda}_x^{-1} \mat{H}_x^\top + \sigma_b^2 \mat{H}_b \mat{H}_b^\top \right)^{-1}
$$

with $\mat{H}_b \in \mathbb{R}^{N \times N_b}$, which has a one in each row at the pass of the reading. This matrix is dense, since knowing one reading of a pass tells us about the offset, and so about all others.

What we do instead is to keep both fields as unknowns, one below the other. With $\vect{z} = [\vect{x}; \vect{b}] \in \mathbb{R}^{N_x + N_b}$ and $\mat{H} = [\mat{H}_x, \mat{H}_b]$:

$$
\gmat{\Lambda}_z = \begin{bmatrix} \gmat{\Lambda}_x & \mat{0} \\ \mat{0} & \sigma_b^{-2} \mat{I} \end{bmatrix}
$$

$$
\gmat{\Lambda}_{z \mid y} = \gmat{\Lambda}_z + \frac{1}{\sigma_\varepsilon^2} \begin{bmatrix} \mat{H}_x^\top \mat{H}_x & \mat{H}_x^\top \mat{H}_b \\ \mat{H}_b^\top \mat{H}_x & \mat{H}_b^\top \mat{H}_b \end{bmatrix}
$$ (gp-spacetime-eq-stack)

Before we see data, the two fields know nothing of each other. The readings couple them through the block $\mat{H}_x^\top \mat{H}_b$, and this makes sense: a reading that is too high is either high water or a high satellite, and the model has to share it out.

::::{figure}
:label: fig-gp-spacetime-stack

:::{anywidget} figures/spacetime.mjs
:css: figures/start.css

{
  "figure": "stack",
  "alt": "A small precision matrix of 12 places on a line and three satellite passes. Three buttons show the sea alone with three diagonals, the sum of sea and offsets as one field with no zeros, and the two fields stacked, which is a band with a thin border"
}
:::

Twelve places on a line and three passes, computed exactly. As one field, the sum of sea and offsets has no zeros. With three more unknowns the zeros are back.
::::

So we make the problem larger to make it cheaper. The price is 454 unknowns more, next to 14,700. An offset only touches the nodes along its own track in two steps, so it stays a thin border. A mean height for the **whole** box would touch every node instead, and this is what made the CO₂ model of the [precision form](#gp-precision-gaussian) so slow.

:::{dropdown} Code: the two fields

The pieces exist in pyrox-lgm. `Kronecker` puts the time steps inside each node of the map, $\gmat{\Lambda}_s \otimes \gmat{\Lambda}_t$, whereas we wrote the maps inside each time step. It is the same field with its nodes in a different order. The readings come from [geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-space-time): `height` (cm, without their mean), `places` (km from the corner of the lattice), `days` and the number of the pass, `passes`.

```python
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import numpy as np
import pyrox_lgm as lgm

jax.config.update("jax_enable_x64", True)

# Shapes: N = 10,174 readings; 28 × 25 nodes in space; 21 steps; P = 454 passes
NX, NY, NT = 28, 25, 21
STEP, GAP = 50.0, 3.0  # km, days

# today (pyrox-lgm)
# Λ_s: a Matérn map on the lattice;  Λ_t: three diagonals
space = lgm.SPDE(grid=(NX, NY), spacing=STEP, name="space")
time = lgm.AR1(NT, name="time")
# Λ_x = Λ_s ⊗ Λ_t: every node of the map, at every step
sea = lgm.Kronecker(space, time, name="sea")
# Λ_b = I / σ_b²: one number per pass
offsets = lgm.IID(passes.max() + 1, name="pass")
# Λ_z = blkdiag(Λ_x, Λ_b)
prior = lgm.LGMPrior((sea, offsets))

# the settings of Step 7: r = 202 km, σ_x = 22.3 cm, τ = 6.2 days, σ_b = 0.4 cm
theta = {
    "sea.space_range_sigma": jnp.array([202.4, 22.27]),
    "sea.time_rho": jnp.exp(-GAP / 6.17),
    "pass.tau": 1 / 0.40**2,
}
```
:::

:::{dropdown} Code: where each reading looks

```python
# user
# H = [H_x, H_b]: 8 weights on the sea and a 1 on the pass, for each reading
# (N, 2) km, (N,) days, (N,) → (N, N_x + P) sparse
def observe(places, days, passes):
    row = np.arange(len(days))
    before = np.minimum((days // GAP).astype(int), NT - 2)
    late = days / GAP - before
    # the two steps around each reading
    in_time = gl.SparseOperator.from_coo(
        np.tile(row, 2),
        np.concatenate([before, before + 1]),
        jnp.concatenate([1 - late, late]),
        (len(days), NT),
    )
    # today (pyrox-lgm, gaussx-linalg): 4 nodes × 2 steps
    on_sea = gl.row_kron(space.project_points(places), in_time)
    return gl.SparseOperator.from_coo(
        np.concatenate([on_sea.pattern.rows, row]),
        np.concatenate([on_sea.pattern.cols, sea.n_nodes + passes]),
        jnp.concatenate([on_sea.values, jnp.ones(len(days))]),
        (len(days), prior.n_latent),
    )


H = observe(places, days, passes)
```
:::

(gp-spacetime-step-5)=
### Step 5: One factor, and why time makes it full

Uses [Eq. %s](#gp-spacetime-eq-stack).

Everything that we want comes from one sparse Cholesky factor, $\gmat{\Lambda}_{z \mid y} = \mat{L}_z \mat{L}_z^\top$. The matrix is very sparse, but how about the factor? This is the {term}`fill-in <Fill-in>`, and we have to look at it, because in space and time it is a lot worse than on a map.

Factoring means to remove the nodes one after the other. When a node goes, all nodes on its list have to be put on each other's lists, since they were connected through it. So the lists grow. On a line the front between the removed nodes and the rest is a single node. On a map the front is a line of nodes, and in space and time it is a **whole map**. So at some point every node of a map has all others of that map on its list, and a block of $700 \times 700$ numbers is full.

::::{figure}
:label: fig-gp-spacetime-fill

:::{anywidget} figures/spacetime.mjs
:css: figures/start.css

{
  "figure": "fillin",
  "alt": "Two triangular matrices of 120 nodes side by side, for a map of 12 by 10 nodes and for 4 steps of a map of 6 by 5 nodes. Entries of the precision are blue and fill-in is orange. The space-time matrix has much more orange"
}
:::

The same 120 nodes, once as a single map and once as four steps of a smaller map. Blue is in the precision, and orange is only in its factor. Computed, and not drawn by hand.
::::

For our sizes we counted the entries of the factor (of the sea alone):

| 14,700 nodes or so, as | Order of the nodes | Entries in the factor | Multiplications |
|:--|:--|--:|--:|
| one map, 122 × 121 | band | 2.4 million | 0.4 billion |
| **21 steps of a 28 × 25 map** | step by step | 10.5 million | 7.7 billion |
| **21 steps of a 28 × 25 map** | band (gaussx's default) | 12.9 million | 13.0 billion |
| all pairs, no zeros |  | 108 million | 1,059 billion |

In the same order, the third dimension costs about 30 times more than a map with as many nodes, and it is still about 80 times less than the dense matrix.

The offsets are almost free if we remove them **first**. An offset is only connected to the nodes along its track in two steps, so removing it connects these nodes to each other, and they were going to be connected anyway. A general order doesn't know this: a band has 18.5 million entries with the offsets in, and twice the multiplications.

:::{admonition} Tip: step by step, this is a Kalman filter
:class: tip dropdown

If we remove the nodes one time step after the other, the front is the map of the current step. What we keep for it is the precision of this map given all readings so far, and this is what a {term}`Kalman filter <Kalman filter>` keeps too (as a covariance). The way back through the factor is the {term}`smoother <Smoother>`. So with this order the two methods do the same work, and at 700 nodes neither is the winner.

What the precision form gives us is the choice. We may take a different order, we may stack fields that don't step through time at all, and we don't have to write a filter. What the state-space form gives us is a map that is updated when tomorrow's pass comes in, without touching the past.
:::

(gp-spacetime-step-6)=
### Step 6: The maps and their error bars

Uses [Step 5](#gp-spacetime-step-5).

Two triangular solves with $\mat{L}_z$ give the posterior mean of all 21 maps and all offsets at once:

$$
\mat{L}_z \mat{L}_z^\top \gvect{\mu}_{z \mid y} = \frac{1}{\sigma_\varepsilon^2} \mat{H}^\top \vect{y}
$$ (gp-spacetime-eq-mean)

The error bars are the diagonal of $\gmat{\Lambda}_{z \mid y}^{-1}$, which is the painful part of this form. We don't compute the inverse. The {term}`selected inverse <Selected inverse>` only gives us its entries where the factor has one, and the diagonal is among them. For a place between the nodes we need the covariance of the 8 nodes around it, and these are there too, for the same reason as in [Step 3](#gp-spacetime-step-3).

::::{figure}
:label: fig-gp-spacetime-field

:::{anywidget} figures/spacetime.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "Maps of sea level for one of 21 steps, with two high rings that drift to the north-west. A second view shows the error bar, which is small along the tracks and larger between them"
}
:::

The map at every step, and its error bar. The error is smallest along the tracks of the same days, and it grows to 10 to 15 cm in the holes between them (and to 20 cm at the first and the last step, which have readings on one side only).
::::

:::{dropdown} Code: all maps at once

```python
noise_var = 2.67**2  # cm²
# today (pyrox-lgm)
# Λ_z∣y = Λ_z + HᵀH / σ_ε², one sparse factor
posterior = prior.condition(theta, {"y": height}, noise_var, projector=H)
# μ_z∣y and diag(Λ_z∣y⁻¹)
# → (N_x + P,), (N_x + P,)
mean, var = posterior.predict_latent()
maps = mean[: sea.n_nodes].reshape(NX, NY, NT)
errors = jnp.sqrt(var[: sea.n_nodes]).reshape(NX, NY, NT)
```
:::

(gp-spacetime-step-7)=
### Step 7: The score, with half of it known on paper

Uses [Eq. %s](#gp-spacetime-eq-product) and [Eq. %s](#gp-spacetime-eq-mean).

The settings are $\gvect{\theta} = (r, \sigma_x, \tau, \sigma_b, \sigma_\varepsilon) \in \mathbb{R}^5$, and we look for the ones with the highest {term}`marginal likelihood <Marginal likelihood>`. It is the same identity as for a single map ([Eq. %s](#gp-precision-eq-evidence) of the precision form), and with everything filled in it reads:

$$
\log p(\vect{y}; \gvect{\theta}) = \frac{1}{2} \log |\gmat{\Lambda}_z| - \frac{1}{2} \log |\gmat{\Lambda}_{z \mid y}| - \frac{1}{2} E - \frac{N}{2} \log 2 \pi \sigma_\varepsilon^2
$$ (gp-spacetime-eq-score)

$$
E = \frac{1}{\sigma_\varepsilon^2} \vect{y}^\top \vect{y} - \gvect{\mu}_{z \mid y}^\top \gmat{\Lambda}_{z \mid y} \gvect{\mu}_{z \mid y}
$$

The second determinant comes from the diagonal of $\mat{L}_z$. For the first one we don't need a factor of the large matrix, because the determinant of a Kronecker product falls apart:

$$
\log |\gmat{\Lambda}_z| = N_t \log |\gmat{\Lambda}_s| - N_s (N_t - 1) \log (1 - \rho^2) - N_b \log \sigma_b^2
$$ (gp-spacetime-eq-logdet)

So the prior only costs us one small map. Here the product still pays, even though the posterior has lost it.

::::{figure}
:label: fig-gp-spacetime-dial

:::{anywidget} figures/spacetime.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "The score against the memory in time, a curve with one maximum. The left end is a sea without memory and the right end a frozen sea"
}
:::

The score against the memory, with the other settings fitted again at every dot. On the left every step is on its own. On the right the sea forgets nothing, but it also gets a larger size $\sigma_x$, and then it wanders like a random walk.
::::

:::{dropdown} Code: the score and its gradient

```python
# user
# log p(y; θ), exact
# → ()
def score(theta, noise_var):
    # today (pyrox-lgm)
    return prior.log_marginal(theta, {"y": height}, noise_var, projector=H)


value, slopes = jax.value_and_grad(score)(theta, noise_var)
```
:::

(gp-spacetime-solved)=
### Running example: The settings of the Agulhas

| Setting | Symbol | Best value | Unit |
|:--|:--|--:|:--|
| Range | $r$ | 202 | km |
| Size of the anomalies | $\sigma_x$ | 22.3 | cm |
| Memory | $\tau$ | 6.2 | days |
| Offset of a pass | $\sigma_b$ | 0.4 | cm |
| Noise | $\sigma_\varepsilon$ | 2.7 | cm |
| Score |  | −31,381 | nats |

**What do these numbers say?** The range is the size of a ring, as we hoped. The memory is short: after one step of 3 days 62 % is left, and after 10 days only 20 %. So a satellite that comes back to its line after 10 days hardly remembers what it saw there, and the maps live from the other six, which pass nearby a day or two before and after.

The offset of a pass is 0.4 cm, against a noise of 2.7 cm. The data centre has done its job, and there was almost nothing left for our second field to find.

(gp-spacetime-test)=
### Running example: Hide a satellite

Is borrowing from other days worth it? We take one of the seven satellites away, fit the settings without it, and predict its readings along each pass. Then we do this for the other satellites too, so that every reading is predicted once. We give the same six satellites to three simpler models. Two of them use the same map as we do, but the sea stands still: they take all readings of three or ten days around the hidden pass, as if they came from the same moment (this is what we did in [Part II](#gp-approx)), and they get settings of their own.

| Model | Error, cm | Mean error bar, cm | Inside two error bars |
|:--|--:|--:|--:|
| **Space × time, with offsets** | **5.8** | 4.9 | 93 % |
| Space × time, no offsets ($\sigma_b = 0$) | 5.8 | 4.9 | 93 % |
| One map from ten days | 8.3 | 9.4 | 96 % |
| One map from three days | 9.8 | 7.4 | 93 % |

::::{figure}
:label: fig-gp-spacetime-hidden

:::{anywidget} figures/spacetime.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Sea level along one hidden pass from south to north: the readings as dots, the guess of the space-time model with a narrow band that follows them, and the guess from a single step, which misses the ring"
}
:::

What a hidden satellite measured along one pass, and what the other six would have told us. These are the passes with the largest differences in height, one each for three satellites.
::::

The readings themselves vary by 26 cm. With three days of data there are holes in the map, and with ten days the holes are closed but the sea has moved in the meantime. Space × time doesn't have to choose, and it is the best one for each of the seven satellites (5.2 to 6.4 cm, against 7.3 to 11.0 cm for the two still maps).

The offsets change nothing here, so for this data we would leave them out. We keep them on the page because the next data set may not come so clean, and because a second field is stacked the same way whatever it is.

One warning: 93 % inside two error bars is a little less than the 95 % that we asked for. So our error bars are slightly too small.

(gp-spacetime-cost)=
## What it costs

These are times on one core of a small cloud machine. The dense column only has the Cholesky factor, without filling the matrix. "About" marks what we computed from the first measurement and the growth of the cost.

| Job | Dense, reading by reading | Sparse, step by step |
|:--|--:|--:|
| Numbers in the matrix | 104 million | 0.5 million |
| Memory of the factor | 0.8 GB | 0.2 GB |
| Time for one score | 5.1 s | 0.8 s |
| Time for one score, all 51,793 readings along the tracks | about 11 min, 21 GB | 0.8 s |
| Time for one score, a year instead of 60 days | about 19 min, 31 GB | about 5 s |

So for these 60 days the sparse form is 6 times faster, which is nice but not a reason to change your method. The reason comes with more data.

The sparse column doesn't care how many readings there are. It cares about the nodes, and mostly about the **map**: twice as many steps is twice the work, but half the spacing in space is 4 times more nodes per step and about 64 times more work. For a lattice of 10 km this form is out of reach with an exact factor, and we would need the iterative solvers of [chapter 8](#gp-ch8).

:::{admonition} Note: which code made these numbers
:class: note dropdown

The fits come from a short NumPy solver that removes the offsets first and then goes step by step ([geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-space-time)). The pyrox-lgm code on this page gives the same score on the full data, to all the digits that we print. It is slower: one score takes 20 s and 4.5 GB, and only when gaussx factors the matrix in dense blocks. With its current rule it just misses this route for our matrix and goes column by column, and we stopped that after 28 minutes. So for now, use the code of this page for up to a few thousand nodes.
:::

(gp-spacetime-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-spacetime-a1), neighbours in space | the features are as small as the lattice | a finer lattice, or an iterative solver ([chapter 8](#gp-ch8)) |
| [A2](#gp-spacetime-a2), neighbours in time | the sea changes smoothly from step to step | the height and its speed at every node |
| [A3](#gp-spacetime-a3), separable | features travel | a precision that moves with the current (below) |
| [A3](#gp-spacetime-a3), separable | small features are forgotten faster than large ones | two seas, a slow wide one and a fast narrow one, stacked as in [Step 4](#gp-spacetime-step-4) |
| [A4](#gp-spacetime-a4), one offset per pass | the error of a pass is a slope | two numbers per pass |

The third row is the one to worry about in our example, because rings drift. A ring that moves at 5 cm/s goes about 4 km a day, so 85 km in 20 days. The model sees the water fall on one side of the ring and rise on the other, and it can only explain this by forgetting. So we expected the drift to be the reason for the short memory, and we tested it: we let the whole lattice travel at a steady speed, and fitted the same model again.

| Speed of the lattice | Score against standing still, nats | Memory, days |
|:--|--:|--:|
| 2 km a day to the west | +24 | 6.3 |
| 4 km a day to the west | −55 | 6.1 |
| 1.5 km a day to the north | +65 | 5.9 |
| 2 km to the west and 1.5 km to the north | +62 | 6.1 |
| 4 km to the west and 3 km to the north | −205 | 5.4 |

**We were wrong.** A slow drift helps the score a little, but the memory never gets longer than 6.3 days, for all eleven speeds that we tried. So a drift that the whole box shares is not the reason. Our guess is that the features go in different directions, turn around each other and change their shape, and no single speed can follow this.

The precision form has a natural way to go further, which the covariance does not have. A time step does not have to be $\rho$ times the old map. It can be any sparse matrix $\mat{F} \in \mathbb{R}^{N_s \times N_s}$ that takes the old map to the new one, such as one step of an advection scheme:

$$
\vect{x}_t = \mat{F} \vect{x}_{t-1} + \gvect{\eta}_t
$$

The precision is then still sparse, block by block, but it is no longer a product. This is where a statistical model turns into a small ocean model, and it is the subject of 6.3 in [chapter 6](#gp-ch6).

(gp-spacetime-which)=
## Which one to use

| Your data | Use |
|:--|:--|
| Scattered in space and time, up to a few thousand nodes per map | this page |
| A complete table | [3.3](#gp-grid), it is much cheaper |
| Under about 5,000 readings, any shape | [the dense solve](../notebooks/exact_gp_regression.ipynb), with a product of two kernels |
| Yes or no, or counts, instead of heights | this page, with a Laplace step inside ([precision form](#gp-precision-other)) |
| Readings that keep coming in | a Kalman filter over the map ([chapter 6](#gp-ch6)) |
| Areas instead of a lattice | the same product, with the neighbours of 4.2 in [chapter 4](#gp-ch4) |

(gp-spacetime-reference)=
## Words and symbols

:::{glossary}
Agulhas ring
: A large eddy of warm water that the Agulhas Current loses where it turns back south of Africa. It drifts into the Atlantic.

Along-track reading
: A measurement of the height of the sea straight below an altimeter. All readings of one crossing are a pass.

Stacked fields
: Two or more unknown fields in one long vector. The precision keeps its zeros this way, even if the data only see their sum.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{s}$, $t$ | place, time (also the number of the step) | $\mathbb{R}^2$, $\mathbb{R}$ | km, days |
| $N$, $N_b$ | readings, passes | — | — |
| $N_s$, $N_t$, $N_x$ | nodes of a map, steps, nodes in space and time | — | — |
| $\vect{x}$, $\vect{b}$, $\vect{z}$ | the sea at the nodes, the offsets, and both stacked | $\mathbb{R}^{N_x}$, $\mathbb{R}^{N_b}$, $\mathbb{R}^{N_x + N_b}$ | cm |
| $\vect{y}$ | readings | $\mathbb{R}^{N}$ | cm |
| $\gmat{\Lambda}_s$, $\gmat{\Lambda}_t$ | precision of one map, and of the steps | $\mathbb{R}^{N_s \times N_s}$, $\mathbb{R}^{N_t \times N_t}$ | 1/cm², — |
| $\gmat{\Lambda}_x$, $\gmat{\Lambda}_z$ | precision of the sea, and of both fields | $\mathbb{R}^{N_x \times N_x}$, $\mathbb{R}^{(N_x + N_b) \times (N_x + N_b)}$ | 1/cm² |
| $\gmat{\Lambda}_{z \mid y}$, $\gvect{\mu}_{z \mid y}$ | posterior precision and mean | as $\gmat{\Lambda}_z$, $\vect{z}$ | 1/cm², cm |
| $\mat{L}_z$ | Cholesky factor of $\gmat{\Lambda}_{z \mid y}$ | as $\gmat{\Lambda}_z$ | 1/cm |
| $\mat{L}_s$, $h$, $\kappa$ | Laplacian of the lattice, its spacing, and $\sqrt{8} / r$ | $\mathbb{R}^{N_s \times N_s}$, $\mathbb{R}$, $\mathbb{R}$ | —, km, 1/km |
| $\mat{H}_x$, $\mat{H}_b$, $\mat{H}$ | which nodes and which pass a reading sees | $\mathbb{R}^{N \times N_x}$, $\mathbb{R}^{N \times N_b}$, $\mathbb{R}^{N \times (N_x + N_b)}$ | — |
| $r$, $\sigma_x$, $\tau$, $\rho$ | range, size, memory, and what is left after one step | $\mathbb{R}$ | km, cm, days, — |
| $\sigma_b$, $\sigma_\varepsilon$, $\gvect{\theta}$ | size of the offsets, noise, and all five settings together | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^5$ | cm |
:::

A map that remembers a share of itself from one step to the next, with this lattice in space, is the model that @cameletti2013 use for air pollution in the north of Italy. The lattice itself is from @lindgren2011spde.
