---
title: "7.1 · One graph, two ways: neighbours or patterns"
subtitle: "Gaussian processes · what the forms share"
short_title: "7.1 One graph, two ways"
description: "The sea on both sides of Baja California as a graph of water cells. Its Laplacian gives one Gaussian field in two forms: a sparse precision and a short list of patterns. What each one costs, how many patterns are enough, and a test on 20 nights with hidden stretches of coast."
label: "gp-graph"
date: "2026-12-25"
keywords: ["Gaussian processes", "graph Laplacian", "graph Matérn", "precision matrix", "eigenvectors", "sea surface temperature", "Gulf of California", "kernellib", "gaussx"]
---

+++ {"part": "abstract"}

At 28.5° N, the Pacific and the Gulf of California are 125 km apart, and in June one is 10 °C colder than the other. The land between them is what matters, and a kernel that only knows the distance doesn't see it. A graph does: we join every patch of water to the patches beside it, and nothing else. From the links we get one Gaussian field, and we can write it down in two ways. As a list of neighbours it is a sparse precision, as in chapter 4. As a sum of patterns that fit into this sea it is a spectrum, as in chapter 5. Both give the same answer. This page is about when you want which one. It depends on how many patterns you need, and for this sea, where the readings are exact, we need so many that the neighbours win. We also hide stretches of coast on 20 nights to see what the graph is worth.

+++

(gp-graph-problem)=
## The problem

We have now met four forms of the same Gaussian, and in chapters 4 and 5 two of them made a big solve cheap. The [precision form](#gp-chain) needs short lists of neighbours. The [spectral form](#gp-fft) needs a grid without gaps whose edges join up, because only then are the sines and cosines the right patterns.

But where do these two things come from? In every example so far we picked the form first, and then looked for a model that fits into it. In this tutorial we go the other way. We write down **one** object, which places are joined to which, and both forms come out of it. We take an example where the usual distance is simply wrong.

### Running example: Two seas, one peninsula

Baja California is a strip of land, 1,200 km long and in many places only about 100 km wide. On its west side the wind of spring and summer pulls cold water up along the coast of the Pacific. On its east side the Gulf of California lies between two deserts and gets hot. The two seas only meet around the cape in the south.

::::{figure}
:label: fig-gp-graph-data

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the sea around Baja California on the night of 18 June 2013. The Gulf of California in the east is orange, up to 29 degrees, the Pacific coast in the west is blue, down to 16 degrees, and most of the Pacific is hidden by clouds. A button changes from 4 km pixels to 25 km nodes"
}
:::

The night of 18 June 2013, seen by a satellite. Most of the Pacific coast is under clouds, and it is the coast that we want to know.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Box, 118.5 to 105° W and 20.5 to 32.7° N |  | 1,340 × 1,350 | km |
| Pixels of water, 4 km wide |  | 54,315 | — |
| of these, with a good reading |  | 19,060 | — |
| Nodes, every 25 km, more than half water | $N_x$ | 1,656 | — |
| Links between nodes that touch | | 3,136 | — |
| Nodes with a reading | $N$ | 935 | — |
| Mean of the readings |  | 22.9 | °C |
| Lowest and highest reading |  | 16.1 to 29.0 | °C |

The readings are the night-time {abbr}`SST (sea surface temperature)` of Pathfinder 5.3 [@saha2016pathfinder], the same product as in [4.1](#gp-chain). We keep the two best quality levels, average the pixels of each node, and take the mean out before we start.

Now look at one line of the map, at 28.5° N. On the Pacific side the last reading before the clouds is 18.3 °C. On the Gulf side, right behind the peninsula, it is 27.4 °C. The water at the Pacific coast in between is hidden. Within 200 km of it there are 40 nodes with a reading, and 37 of them are in the hot Gulf. A kernel of the distance will listen to the wrong sea.

(gp-graph-idea)=
## The idea

**ELI5: the swimmer and the drum.** You want to describe a sea with a strange shape to somebody who has never seen it.

The first way is to ask a swimmer. In every patch of water they tell you which patches they can reach with a few strokes. Nobody needs a map of the whole sea for this, just a **short list** for each patch. And no swimmer crosses the desert, so the two coasts of the peninsula are never on the same list.

The second way is to hit it like a drum. A drum with a strange shape has its own tones, and each tone is a **pattern** on the skin: a slow one, where one half goes up while the other goes down, then faster ones with more hills and valleys. Any shape of the skin is a sum of these patterns, and for a smooth one you only need the slow ones.

The list and the patterns describe the same drum. In fact, the patterns are computed from the list.

:::{prf:algorithm} One field on a graph, written two ways
:label: gp-graph-alg-method

**Input:** readings $\vect{y}$ at some of the nodes, the links between the nodes, and the settings.

1. Draw the graph and write its Laplacian $\mat{L}$ ([Step 1](#gp-graph-step-1)).
2. **Neighbours:** turn $\mat{L}$ into a sparse precision ([Step 2](#gp-graph-step-2)). **Patterns:** compute the first $M$ eigenvectors of $\mat{L}$, once ([Step 3](#gp-graph-step-3)).
3. Add what the readings know, to the nodes or to the patterns ([Step 4](#gp-graph-step-4)).
4. For patterns, check that $M$ is large enough ([Step 5](#gp-graph-step-5)).
5. Factor once, and read the map, the error bars and the score ([Step 6](#gp-graph-step-6)).

**Output:** the posterior at every node. It is the same for both ways if $M = N_x$, and close if $M$ is large enough.
:::

### What is new compared to its neighbours

| | What the links are | What it stores |
|:--|:--|:--|
| [4.2, areas](#gp-areas) | two seas with a common border | a sparse precision |
| [4.3, space × time](#gp-spacetime) | nodes of a full lattice, and steps in time | a sparse precision |
| [5.1, solve by FFT](#gp-fft) | a ring, although we never called it one | a spectrum |
| **7.1, this page** | any list of links | **either one** |

So nothing on this page is a fifth form. It is the bridge between two that we already have.

(gp-graph-model)=
## The model

Let $x_i$ be the temperature at node $i = 1, \dots, N_x$, in °C from the mean, and $\vect{x} \in \mathbb{R}^{N_x}$ all of them together. We write $i \sim j$ if two nodes are joined by a link.

:::{prf:assumption} Heat goes by water
:label: gp-graph-a1
:enumerator: A1

Two nodes are joined if they are side by side and both are water. All links have the same weight, 1. Whatever one node says about another has to pass along the links.
:::

:::{aside}
**A1 breaks** where the air does the work, since wind and sun cross a peninsula without any trouble. It also breaks at the edge of our box: the graph ends there, and to the model this looks like a coast.
:::

:::{prf:assumption} The field is a Matérn on the graph
:label: gp-graph-a2
:enumerator: A2

$$
\vect{x} \sim \mathcal{N}(\vect{0}, \gmat{\Lambda}_x^{-1})
$$

$$
\gmat{\Lambda}_x = \frac{h^2}{4 \pi \kappa^2 \sigma_x^2} \left( \kappa^2 \mat{I} + \frac{1}{h^2} \mat{L} \right)^2
$$ (gp-graph-eq-prior)

with the spacing $h = 25$ km, the {term}`range <Range>` $r$ in km, $\kappa = \sqrt{8} / r$, and $\sigma_x$ the size of the anomalies in the open sea, in °C. $\mat{L} \in \mathbb{R}^{N_x \times N_x}$ is the {term}`graph Laplacian <Graph Laplacian>` of [Step 1](#gp-graph-step-1).
:::

:::{aside}
**A2 breaks** if the range is different in the two seas. Then $\kappa$ becomes one number per node. The neighbours don't mind, but the patterns would have to be computed again for every new setting.
:::

:::{prf:assumption} A reading is its node, plus noise
:label: gp-graph-a3
:enumerator: A3

$$
y_n = x_{i(n)} + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-graph-eq-reading)

for reading $n = 1, \dots, N$ at node $i(n)$. We stack this as $\vect{y} = \mat{S} \vect{x} + \gvect{\varepsilon}$, where the row $n$ of $\mat{S} \in \{0, 1\}^{N \times N_x}$ has a single one, at $i(n)$.
:::

:::{aside}
**A3 breaks** near clouds, where the satellite reads too cold, and it does so for many nodes at once.
:::

The equation in [A2](#gp-graph-a2) is the one of [4.3](#gp-spacetime-step-1), letter by letter. This is no accident: a full lattice is a graph too. The only new thing is that some of the links are missing.

(gp-graph-step-1)=
### Step 1: From a coastline to a matrix

Uses [A1](#gp-graph-a1).

Let $\mat{W} \in \{0, 1\}^{N_x \times N_x}$ have a one for each link, and let $\mat{D}$ be diagonal with the number of neighbours $d_i$ of each node (4 in the open sea, fewer at a coast). The Laplacian is their difference, and it does something very simple to a map:

$$
\mat{L} = \mat{D} - \mat{W}
$$ (gp-graph-eq-laplacian)

$$
[\mat{L} \vect{x}]_i = \sum_{j \sim i} (x_i - x_j)
$$

It asks each node how much warmer it is than the water around it. If we sum this over the map, every link is counted once:

$$
\vect{x}^\top \mat{L} \vect{x} = \sum_{i \sim j} (x_i - x_j)^2
$$ (gp-graph-eq-roughness)

This is the **roughness** of a map, and here we can see what the graph does for us. A map with a cold Pacific and a hot Gulf has a jump of 10 °C across the peninsula. In [Eq. %s](#gp-graph-eq-roughness) this jump costs nothing, because no link crosses the land. The map only pays for the slow change around the cape.

::::{figure}
:label: fig-gp-graph-reach

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "reach",
  "alt": "Two maps of the same sea, each showing how much a reading at one node in the Gulf changes our guess everywhere else. On the graph the influence stays in the Gulf. With the straight distance it also covers the Pacific coast"
}
:::

A reading is one degree warmer than we thought. How much warmer do we now expect the rest of the sea to be? Computed for every node, before any noise. Tap another node to move the reading.
::::

With a range of 500 km, a kernel of the distance carries almost three quarters of a surprise in the Gulf over to the Pacific coast. On the graph nothing arrives, because the way around the cape is 2,275 km long at 28.5° N, counted along the links.

:::{dropdown} Code: the sea as a graph

`wet` is the map of the water cells, `True` or `False`, with the first row in the south. Any other list of links works the same way: the reaches of a river, or the edges of a mesh.

```python
import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import kernellib as kl
import kernellib.functional as kf
import numpy as np

jax.config.update("jax_enable_x64", True)

# user
# node[r, c]: the number of a water cell, −1 on land
# (rows, cols) → (rows, cols)
node = np.where(wet, np.cumsum(wet).reshape(wet.shape) - 1, -1)
# every cell with the one to its east, and with the one to its north
# → (2, pairs)
east = np.stack([node[:, :-1].ravel(), node[:, 1:].ravel()])
north = np.stack([node[:-1].ravel(), node[1:].ravel()])
links = np.concatenate([east, north], axis=1)
# a link needs water on both sides
start, stop = links[:, (links >= 0).all(axis=0)]
# today (kernellib)
sea = kl.graph_from_edges(start, stop, int(wet.sum()))
```
:::

(gp-graph-step-2)=
### Step 2: The first way, a list of neighbours

Uses [A2](#gp-graph-a2) and [Eq. %s](#gp-graph-eq-laplacian).

A row of $\mat{L}$ has at most 5 entries. We square it in [Eq. %s](#gp-graph-eq-prior), so the neighbours of the neighbours come in, and a row of $\gmat{\Lambda}_x$ has at most 13. For our sea this makes 19,950 entries out of 2.7 million. The covariance $\gmat{\Lambda}_x^{-1}$ has no zeros at all, since every patch of water can be reached from every other one.

This is the precision form, and all of [chapter 4](#gp-ch4) holds for it.

:::{dropdown} Code: the sparse precision

`reach`, `size` and `noise` are the settings $r$, $\sigma_x$ and $\sigma_\varepsilon$, and `SPACING` is 25 km.

```python
# user
# Λ_x = h² / (4π κ² σ_x²) · (κ² I + L / h²)²,  κ = √8 / r
# → (N_x, N_x) sparse
def precision(reach, size):
    kappa2 = 8.0 / reach**2
    # today (kernellib): L = D − W
    lap = sea.laplacian_operator()
    # today (gaussx-linalg): (κh)² I + L
    root = lap.add_diagonal(kappa2 * SPACING**2 * jnp.ones(sea.n_nodes))
    weight = 1.0 / (4.0 * jnp.pi * kappa2 * SPACING**2 * size**2)
    # rootᵀ · weight · root
    return root.congruence(root, weight * jnp.ones(sea.n_nodes))


prior = gi.GaussianMRF(jnp.zeros(sea.n_nodes), precision(reach, size))
```
:::

(gp-graph-step-3)=
### Step 3: The second way, patterns that fit into the sea

Uses [Eq. %s](#gp-graph-eq-prior).

$\mat{L}$ is symmetric, so it has an {term}`eigendecomposition <Eigendecomposition>`. We write its eigenvectors as the columns of $\mat{U} \in \mathbb{R}^{N_x \times N_x}$, sorted by their eigenvalue:

$$
\mat{L} \vect{u}_j = \lambda_j \vect{u}_j
$$

$$
0 = \lambda_0 < \lambda_1 \le \dots \le \lambda_{N_x - 1}
$$

What does $\lambda_j$ mean? If we put $\vect{u}_j$ into [Eq. %s](#gp-graph-eq-roughness), we get $\vect{u}_j^\top \mat{L} \vect{u}_j = \lambda_j$. So the eigenvalue **is** the roughness of the pattern, and the patterns are sorted from smooth to rough.

Now comes the step that makes the second form. The precision is built from $\mat{L}$ and $\mat{I}$ only, and both are diagonal in the patterns. So the precision and the covariance are diagonal too:

$$
\gmat{\Sigma}_x = \gmat{\Lambda}_x^{-1} = \mat{U} \, \mathrm{diag}(\gvect{\varphi}) \, \mat{U}^\top
$$ (gp-graph-eq-spectral)

$$
\varphi_j = \frac{4 \pi \kappa^2 \sigma_x^2}{h^2} \left( \kappa^2 + \frac{\lambda_j}{h^2} \right)^{-2}
$$ (gp-graph-eq-phi)

The settings only appear in $\gvect{\varphi} \in \mathbb{R}^{N_x}$, and the coastline only in $\mat{U}$ and $\gvect{\lambda}$. A field is then a sum of patterns with independent weights, $\vect{x} = \mat{U} \vect{w}$ and $w_j \sim \mathcal{N}(0, \varphi_j)$. This is the spectral form of [chapter 5](#gp-ch5), and $\gvect{\varphi}$ is its spectrum.

::::{figure}
:label: fig-gp-graph-patterns

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "patterns",
  "alt": "On the left, one pattern of the sea around Baja California. The first one is positive in the Gulf and negative in the Pacific. On the right, bars with the share of the variance of the first 60 patterns, falling from 16 percent to less than a tenth of a percent"
}
:::

The first 60 patterns of this sea, computed from its links. Nobody told the model that there is a Gulf, and still the first pattern after the constant is the Gulf against the Pacific.
::::

:::{admonition} Tip: where the FFT was hiding
:class: tip dropdown

Take a ring of nodes, each one joined to the one before and the one after. The eigenvectors of its Laplacian are the sines and cosines that go around the ring a whole number of times. So [5.1](#gp-fft) is this page with a ring as the graph, and it is fast because the FFT multiplies by $\mat{U}$ without ever storing it. For the coast of Mexico there is no such shortcut, and we have to compute the patterns and keep them.
:::

:::{dropdown} Code: the patterns and their spectrum

`n_patterns` is $M$. The patterns are computed once, and only `spectrum` depends on the settings.

```python
# today (kernellib): L uⱼ = λⱼ uⱼ, the M smallest, once
# → (M,), (N_x, M)
lam, patterns = kl.laplacian_eigpairs(sea, n_patterns, method="arpack")


# user
# φⱼ = 4π κ² σ_x² / h² · (κ² + λⱼ / h²)⁻²
# → (M,)
def spectrum(reach, size):
    kappa2 = 8.0 / reach**2 * SPACING**2
    # today (kernellib): (2ν / ℓ² + λ)^(−ν), with ν = 2 and 2ν / ℓ² = κ²
    return kf.graph_matern_spectrum(
        lam,
        nu=2.0,
        lengthscale=2.0 / jnp.sqrt(kappa2),
        variance=4.0 * jnp.pi * kappa2 * size**2,
    )
```
:::

Here are both ways side by side, for a sea that is small enough to print every number.

::::{figure}
:label: fig-gp-graph-twice

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "twice",
  "alt": "A tiny sea of 26 nodes with two arms that join at the bottom, and land between them. Four buttons show the matrix of its links, its precision, its covariance and its patterns, and the marked column of the matrix is drawn on the sea"
}
:::

A tiny sea with two arms, and every matrix of this page in full. Look at the same node in the precision and in the covariance: eight entries in one, all of them in the other. Computed for $\kappa^2 h^2 = 0.2$.
::::

(gp-graph-step-4)=
### Step 4: Add the readings, in either language

Uses [A3](#gp-graph-a3).

Conditioning is an addition in the precision form. We can add at the nodes:

$$
\gmat{\Lambda}_{x \mid y} = \gmat{\Lambda}_x + \frac{1}{\sigma_\varepsilon^2} \mat{S}^\top \mat{S}
$$ (gp-graph-eq-nodes)

or, with the first $M$ patterns $\mat{U}_M \in \mathbb{R}^{N_x \times M}$ and their weights $\vect{w} \in \mathbb{R}^M$ as the unknowns, at the patterns:

$$
\gmat{\Lambda}_{w \mid y} = \mathrm{diag}(\gvect{\varphi})^{-1} + \frac{1}{\sigma_\varepsilon^2} (\mat{S} \mat{U}_M)^\top (\mat{S} \mat{U}_M)
$$ (gp-graph-eq-modes)

If we keep all patterns, the second line is the first one multiplied by $\mat{U}^\top$ from the left and by $\mat{U}$ from the right. So it is the same sum, and only the coordinates are different. But look at which part is easy:

| | The prior | The readings | The sum |
|:--|:--|:--|:--|
| At the nodes | sparse | **diagonal** | sparse, $N_x \times N_x$ |
| At the patterns | **diagonal** | dense | dense, $M \times M$ |

Each way makes one part simple and pays for it in the other. At the nodes a reading only touches its own node, so the new matrix has exactly the zeros of the old one. At the patterns a reading sees all patterns at once, and it mixes them.

:::{admonition} Tip: a night without clouds
:class: tip dropdown

If every node has a reading, then $\mat{S} = \mat{I}$. The columns of $\mat{U}_M$ are orthogonal with length one, so $\mat{U}_M^\top \mat{U}_M = \mat{I}$ and [Eq. %s](#gp-graph-eq-modes) is diagonal as well. Then each pattern is its own small problem, the weight $\vect{u}_j^\top \vect{y}$ is multiplied by $\varphi_j / (\varphi_j + \sigma_\varepsilon^2)$, and no matrix is factored at all. It is the filter of [5.1](#gp-fft), and it is the clouds that take it away from us.
:::

The mean and the error bars follow in the same way for both. With $\gvect{\mu}_{w \mid y} = \frac{1}{\sigma_\varepsilon^2} \gmat{\Lambda}_{w \mid y}^{-1} (\mat{S} \mat{U}_M)^\top \vect{y}$ we go back to the map by

$$
\gvect{\mu}_{x \mid y} = \mat{U}_M \gvect{\mu}_{w \mid y}
$$ (gp-graph-eq-back)

$$
\gmat{\Sigma}_{x \mid y} = \mat{U}_M \gmat{\Lambda}_{w \mid y}^{-1} \mat{U}_M^\top
$$

For the neighbours, the error bars come from the {term}`selected inverse <Selected inverse>`, as in [4.3](#gp-spacetime-step-6). If you need whole maps that could all be true, and not only a mean and an error bar, that is the subject of 7.2 in [this chapter](#gp-ch7).

:::{dropdown} Code: the posterior at the nodes

`seen` holds the numbers of the nodes with a reading, and `readings` their values without the mean.

```python
# S: one row per reading, with a 1 at its node
# → (N, N_x) sparse
count = len(seen)
select = gl.SparseOperator.from_coo(
    np.arange(count), seen, jnp.ones(count), (count, sea.n_nodes)
)
# today (gaussx-infer)
# Λ_x∣y = Λ_x + Sᵀ S / σ_ε²
nodes = prior.condition_on_observations(select, 1.0 / noise**2, readings)
# μ_x∣y and diag(Λ_x∣y⁻¹)
# → (N_x,), (N_x,)
mean, var = nodes.mean, nodes.marginal_variances()
```
:::

:::{dropdown} Code: the posterior at the patterns

```python
# user
# Λ_w∣y = diag(1 / φ) + (S U)ᵀ (S U) / σ_ε²
# → (M, M)
on_seen = patterns[seen]
gram = on_seen.T @ on_seen  # once per night, for all settings
precision_w = jnp.diag(1.0 / spectrum(reach, size)) + gram / noise**2
# L_w L_wᵀ = Λ_w∣y
chol = jnp.linalg.cholesky(precision_w)
# μ_w∣y = Λ_w∣y⁻¹ (S U)ᵀ y / σ_ε²
# → (M,)
weights = jax.scipy.linalg.cho_solve((chol, True), on_seen.T @ readings) / noise**2
# μ_x∣y = U μ_w∣y  and  diag(U Λ_w∣y⁻¹ Uᵀ)
# → (N_x,), (N_x,)
mean_m = patterns @ weights
half = jax.scipy.linalg.solve_triangular(chol, patterns.T, lower=True)
var_m = jnp.sum(half**2, axis=0)
```
:::

(gp-graph-step-5)=
### Step 5: How many patterns are enough?

Uses [Eq. %s](#gp-graph-eq-phi).

The second way only pays off if we stop early, at $M \ll N_x$. What we throw away are the roughest patterns, and we would like to know how much variance is in them.

For this we need to know how the $\lambda_j$ grow. There is an old result for drums, Weyl's law, which says that the number of slow tones depends on the area $A = N_x h^2$ and hardly on the shape:

$$
\frac{\lambda_M}{h^2} \approx \frac{4 \pi M}{A}
$$ (gp-graph-eq-weyl)

We put this into [Eq. %s](#gp-graph-eq-phi) and replace the sum over the patterns by an integral. The share of the variance that the first $M$ patterns keep is then

$$
p \approx 1 - \frac{\kappa^2}{\kappa^2 + 4 \pi M / A}
$$

and we solve for $M$, with $\kappa^2 = 8 / r^2$:

$$
M \approx \frac{2}{\pi} \frac{A}{r^2} \frac{p}{1 - p}
$$ (gp-graph-eq-howmany)

What does this say? $A / r^2$ is how many squares of one range fit into the sea, and we need a fixed number of patterns for each of them. For 95 % of the variance this number is about 12. The spacing $h$ is gone. We can make the grid as fine as we like, and the number of patterns stays the same.

**Numbers check.** Our sea has $A = 1.04 \times 10^6$ km². For a range of 500 km, 4.1 squares fit in, and $M \approx \frac{2}{\pi} \times 4.1 \times 19 = 50$. Counting with the real eigenvalues gives 39. For 150 km the formula says 556 and the count is 636, and for 1,000 km it is 13 against 9. So it is good to about 45 %, which is enough to choose a method.

::::{figure}
:label: fig-gp-graph-cut

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "cut",
  "alt": "The share of the variance kept against the number of patterns, for ranges of 150, 300 and 600 km. The longer the range, the fewer patterns are needed"
}
:::

The variance that we keep, computed from the eigenvalues of this sea.
::::

But is 95 % enough? This is where I was wrong at first. What we cut away doesn't go anywhere. It is still in the readings, and the model has to call it noise. So the cut part has to be small compared to the noise of the readings, and not only compared to the field. We ask for $(1 - p) \, \sigma_x^2 < \sigma_\varepsilon^2$ and get a second rule:

$$
M \gtrsim \frac{2}{\pi} \frac{A}{r^2} \frac{\sigma_x^2}{\sigma_\varepsilon^2}
$$ (gp-graph-eq-noise)

This number can be a lot larger. For the settings that we find [below](#gp-graph-solved), a node average has a noise of 0.09 °C and the field a size of 2.1 °C, so the last factor is 562 and $M \approx 1{,}460$. This is almost every one of our 1,656 nodes. Exact readings need many patterns, and noisy ones need few.

There is a trap in this too. If you cut too early and keep the settings, the model doesn't know that anything is missing, and its error bars get **smaller**. An error bar that shrinks because we saved some work is the wrong kind of good news. So fit the noise again after the cut, and it will tell you how much you lost.

(gp-graph-step-6)=
### Step 6: The score

Uses [Eq. %s](#gp-graph-eq-nodes) and [Eq. %s](#gp-graph-eq-modes).

The settings $\gvect{\theta} = (r, \sigma_x, \sigma_\varepsilon) \in \mathbb{R}^3$ are the ones with the highest {term}`marginal likelihood <Marginal likelihood>`. Both ways are a precision with readings added to it, so there is one equation for both, the one that we know from [4.3](#gp-spacetime-step-7). Here $z$ stands for $x$ or for $w$:

$$
\log p(\vect{y}; \gvect{\theta}) = \frac{1}{2} \log |\gmat{\Lambda}_z| - \frac{1}{2} \log |\gmat{\Lambda}_{z \mid y}| - \frac{1}{2} E - \frac{N}{2} \log 2 \pi \sigma_\varepsilon^2
$$ (gp-graph-eq-score)

$$
E = \frac{1}{\sigma_\varepsilon^2} \vect{y}^\top \vect{y} - \gvect{\mu}_{z \mid y}^\top \gmat{\Lambda}_{z \mid y} \gvect{\mu}_{z \mid y}
$$

At the patterns, the first term is a sum of $M$ logarithms, $\log |\gmat{\Lambda}_w| = -\sum_j \log \varphi_j$. The matrix $(\mat{S} \mat{U}_M)^\top (\mat{S} \mat{U}_M)$ doesn't depend on the settings, so we compute it once per night. After that, a new setting costs one Cholesky factor of size $M$, and neither the number of nodes nor the number of readings comes in.

At the nodes we need one sparse factor for $\gmat{\Lambda}_{x \mid y}$, and one more for $\kappa^2 \mat{I} + \mat{L} / h^2$, which gives the first term.

:::{dropdown} Code: the score and its gradient, at the patterns

```python
# user
# log p(y; θ) from the patterns
# → ()
def score(reach, size, noise):
    phi = spectrum(reach, size)
    chol = jnp.linalg.cholesky(jnp.diag(1.0 / phi) + gram / noise**2)
    # L_w⁻¹ (S U)ᵀ y / σ_ε²
    pull = jax.scipy.linalg.solve_triangular(
        chol, on_seen.T @ readings / noise**2, lower=True
    )
    fit = jnp.sum(readings**2) / noise**2 - jnp.sum(pull**2)
    volume = jnp.sum(jnp.log(phi)) + 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
    return -0.5 * (fit + volume + count * jnp.log(2.0 * jnp.pi * noise**2))


value, slopes = jax.value_and_grad(score, argnums=(0, 1, 2))(reach, size, noise)
```

At the nodes, the score is `log_prob` of the prior and the posterior, as in [4.1](#gp-chain).
:::

:::{dropdown} Code: check it on a small graph

kernellib has this field as a kernel, `GraphMatern`. It works with the full covariance, so it is only for small graphs, and this makes it a good judge for the other two. One difference to remember: its `variance` is the average over all nodes, whereas our $\sigma_x^2$ is the variance in the open sea.

```python
# today (kernellib): the same field as a covariance, for a small graph
kernel = kl.GraphMatern(
    sea,
    nu=2.0,
    lengthscale=reach / (jnp.sqrt(2.0) * SPACING),
    variance=jnp.mean(prior.marginal_variances()),
    normalization="unnormalized",
)
every = jnp.arange(sea.n_nodes)[:, None]
# Λ_x Σ_x = I
# → (N_x, N_x)
identity = prior.precision.as_matrix() @ kernel(every, every)
```
:::

(gp-graph-solved)=
### Running example: The sea on 18 June 2013

::::{figure}
:label: fig-gp-graph-result

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "Two maps of the same night, by water and by the straight distance. The second one has warmer water on the cloudy Pacific coast in the north, next to the hot Gulf"
}
:::

The map by water, and the map from a Matérn kernel of the straight distance. Both get the same readings, and each has its own best settings.
::::

::::{figure}
:label: fig-gp-graph-section

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "section",
  "alt": "Temperature along 28.5 degrees north, from the Pacific over the peninsula to the Gulf. Towards the land, the guess of the straight distance rises to the warm Gulf, and the guess by water does not"
}
:::

One line of the same maps, from the Pacific over the land into the Gulf.
::::

The settings don't come from this night. We take ten other June nights from odd years, and look for the settings with the highest score of all ten together:

| Setting | Symbol | Neighbours | 194 patterns | Straight distance | Two separate maps | Unit |
|:--|:--|--:|--:|--:|--:|:--|
| Range | $r$ | 504 | 577 | 682 | 515 | km |
| Size in the open sea | $\sigma_x$ | 2.1 | 2.1 | 4.0 | 2.6 | °C |
| Noise | $\sigma_\varepsilon$ | 0.09 | 0.36 | 0.05 | 0.11 | °C |
| Score, ten nights |  | −4,479 | −6,105 | −4,963 | −4,386 | nats |

The last column is what you would do by hand: cut the map in two along the peninsula, and from the cape on along a line to the mainland. Then use the straight distance on each side, with a mean of its own.

**What do these numbers say?** At the hidden Pacific coast at 28.5° N, the graph expects 17.1 ± 2.9 °C and the straight distance 20.2 ± 1.9 °C. The nearest reading on this line is 375 km away, so we have no idea what the truth was, and an error bar of 3 °C is an honest answer. The straight distance is warmer **and** more certain, since it believes that the Gulf next door told it something. Its fit is also worse by 483 nats over the ten nights, and it needs a size of 4 °C to explain how two places so close together can be so different.

The 194 patterns keep 99 % of the variance, and still the score drops by 1,626 nats. The noise goes up from 0.09 to 0.36 °C. The satellite didn't get worse, this is the missing 1 %.

(gp-graph-test)=
### Running example: Hide a piece of coast

On the night of the figure nobody knows the truth. So we take 20 other nights, all from even years and none of them used for the settings, and hide readings that we do have:

- **A large cloud:** all readings along 400 km of the peninsula on one side, out to 300 km. This is what 18 June looks like.
- **A strip of coast:** 200 km along the peninsula, out to 100 km.
- **The open sea:** squares of 200 km, at least 200 km away from the peninsula.

For the first two we only score the readings within 100 km of the coast.

::::{figure}
:label: fig-gp-graph-hidden

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The error of the hidden readings for seven models, on both sides of the peninsula. Under a large cloud the straight distance is off by more than 2 degrees, the neighbours by 1.2 and two separate maps by 1.1. With 38 patterns the error is almost as large as with the straight distance"
}
:::

The error of the hidden readings, on 20 nights that no model has seen.
::::

| Model | Large cloud, °C | Strip of coast, °C | Open sea, °C | Inside two error bars, cloud | the same, strip |
|:--|--:|--:|--:|--:|--:|
| Neighbours | 1.22 | 0.86 | 0.49 | 98 % | 93 % |
| 1,101 patterns (99.9 %) | 1.21 | 0.86 | 0.48 | 97 % | 93 % |
| 194 patterns (99 %) | 1.30 | 0.92 | 0.55 | 96 % | 91 % |
| 38 patterns (95 %) | 1.94 | 1.02 | 0.77 | 80 % | 85 % |
| Straight distance | 2.30 | 1.01 | 0.49 | 82 % | 89 % |
| Two separate maps | 1.09 | 0.78 | 0.58 | 97 % | 93 % |
| Two separate graphs | 1.22 | 0.86 | 0.57 | 97 % | 92 % |

**The graph is much better than the straight distance where it should be.** Under a large cloud the error goes from 2.30 to 1.22 °C, and it is better on all 20 nights. For a small strip it only helps on the Pacific side (0.86 against 1.13 °C). In the Gulf it makes no difference, because there the nearest readings are in the Gulf as well. In the open sea the two are the same, as they should be.

**Two maps cut by hand are better still at the coast.** They reach 1.09 °C under a cloud, and beat the graph on 19 of the 20 nights. This surprised me, so we checked where it comes from. If we cut the **graph** at the same line, and give each half its own mean, we get 1.22 °C, the same as the graph in one piece. So it is not the way around the cape, and it is not the mean. What is left is how a graph behaves at a coast: the temperature of a node there cannot leave through the land, and the model lets it vary much more than in the open sea ([below](#gp-graph-breaks)). The straight distance on each side doesn't do this, and on these nights it is right. What you pay for the cut is an error at the cut: in the open sea, which the line crosses south of the cape, two maps have 0.58 °C and the graph 0.49 °C.

So if your coast is as simple as this one, a pair of scissors is hard to beat. The graph is for the cases where you don't know where to cut: a coast with a hundred islands, a delta, or a river network.

**38 patterns are far too few,** although they keep 95 % of the variance. With 1.94 °C they lose most of what the graph has won. With 194 patterns we come close to the neighbours, and 1,101 are just as good. So for filling a large hole the rule of the noise in [Eq. %s](#gp-graph-eq-noise) is too strict, and the 95 % are too loose. If you want one number to start with, take 99 %.

(gp-graph-cost)=
## What it costs

We take the readings of 18 June 2013 and make the nodes finer and finer. All times are for one core of a small cloud machine.

| Spacing, km | Nodes $N_x$ | Readings $N$ | Entries in the sparse factor | Score, neighbours | Score, 194 patterns | Before the first score, 194 patterns | Score, full covariance |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 50 | 415 | 276 | 6,446 | 3.6 ms | 0.5 ms | 188 ms | 10 ms |
| 25 | 1,656 | 935 | 43,634 | 13 ms | 0.5 ms | 645 ms | 121 ms |
| 12.5 | 6,629 | 3,145 | 274,865 | 65 ms | 0.9 ms | 3.8 s | 2.3 s |
| 10 | 10,315 | 4,603 | 485,637 | 118 ms | 0.6 ms | 7.1 s | 5.2 s |
| 5 | 41,367 | 15,034 | 2,824,444 | 758 ms | 0.5 ms | 25.9 s | — |

::::{figure}
:label: fig-gp-graph-cost

:::{anywidget} figures/graph.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Seconds for one score against the number of nodes, on logarithmic axes. The full covariance is far above. The neighbours grow with the nodes, and the patterns stay flat below a millisecond"
}
:::

The same times. The second button adds what has to be done before the first score.
::::

The two ways pay for different things. The neighbours pay for the **nodes** and don't care about the range or the noise. The patterns pay for the **number of patterns** and don't care about the nodes: with 194 of them a score takes about half a millisecond, for 415 nodes and for 41,367.

But there are two bills that don't show up in one score:

- **The patterns themselves**, once per coastline. For 194 patterns this takes 645 ms at 25 km and 26 s at 5 km. In the same time the neighbours compute 52 and 34 scores.
- **The patterns that we really need.** A score with $M$ patterns grows with $M^3$. The 1,101 patterns that are as good as the neighbours take 37 ms per score, and at 25 km this is 3 times **slower** than the neighbours.

So for this sea and this satellite we use the neighbours. The patterns win when the same sea comes back many times and 99 % of the variance is good enough. Then we pay for them once, and every new night or setting is almost free.

(gp-graph-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-graph-a1), heat goes by water | the air warms both coasts at once | a second field on a full lattice, stacked as in [4.3](#gp-spacetime-step-4) |
| [A1](#gp-graph-a1), equal weights | the nodes are not evenly spaced, or a strait is narrower than a node | a weight per link: the width of the opening over the distance |
| [A2](#gp-graph-a2), one range | the Gulf has smaller features than the Pacific | one $\kappa$ per node, at the nodes |
| [A3](#gp-graph-a3), independent noise | the edges of clouds | a larger noise near clouds |

The second assumption has a side effect that is easy to miss. The model is not equally sure of itself everywhere, even before it sees any data. In the open sea the {abbr}`standard deviation (the size of a typical anomaly)` is $\sigma_x$, as we asked. But at a coast the influence of a node cannot leave through the land, so it stays and adds up. For our range of 504 km, the standard deviation is 3.1 times $\sigma_x$ at the far end of the Gulf. The same happens at the edges of our box, where there is no coast at all. For the edges, the cure is a margin of extra nodes, one range wide. For a real coast it is a choice: @bakka2019 build a model for exactly this case, where the land is a barrier and the variance stays even.

(gp-graph-which)=
## Which one to use

First count how many squares of one range fit into your domain, $A / r^2$. Multiply by 12 for 95 % of the variance, or by 63 for 99 %. If $\frac{2}{\pi} \sigma_x^2 / \sigma_\varepsilon^2$ is larger than that, your readings are exact, and you lose something by stopping there. Now you have your $M$.

| Your problem | Use |
|:--|:--|
| One map, or a new graph every time | neighbours |
| Readings that are much more exact than the field is large | neighbours |
| A range that is short compared to the domain ($M$ above a few thousand) | neighbours |
| The settings change from place to place | neighbours |
| The same graph for many nights or many settings, and $M$ below about 1,000 | patterns |
| The field is one part of a larger model, and every unknown counts (NUTS, a neural network) | patterns, $M$ weights instead of $N_x$ nodes |
| An exponent that is not a whole number, or a spectrum of your own | patterns, since [Eq. %s](#gp-graph-eq-phi) can be any function of $\lambda_j$ |
| A graph where a few nodes are joined to almost everything | patterns, because the sparse factor fills up |
| One simple coast, and you know where to cut | [two maps](#gp-graph-test), each side on its own |
| No land, no gaps, edges that join up | [5.1](#gp-fft), the patterns are free |
| A river network, a mesh, a power grid | this page, with your own list of links |

(gp-graph-reference)=
## Words and symbols

:::{glossary}
Graph
: A set of nodes and a list of which ones are joined. It knows nothing of coordinates.

Pattern of a graph
: An eigenvector of the graph Laplacian. The smooth ones come first, and their eigenvalue says how rough they are.

Truncation
: Keeping only the first patterns. It saves work, and it takes variance out of the model.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N_x$, $N$, $M$ | nodes, readings, patterns kept | — | — |
| $\vect{x}$, $\vect{y}$ | temperature at the nodes, and the readings, both from the mean | $\mathbb{R}^{N_x}$, $\mathbb{R}^{N}$ | °C |
| $\mat{W}$, $\mat{D}$, $\mat{L}$ | links, number of neighbours, and the Laplacian | $\mathbb{R}^{N_x \times N_x}$ | — |
| $\mat{U}$, $\mat{U}_M$, $\gvect{\lambda}$ | patterns, the first $M$ of them, and their roughness | $\mathbb{R}^{N_x \times N_x}$, $\mathbb{R}^{N_x \times M}$, $\mathbb{R}^{N_x}$ | — |
| $\vect{w}$, $\gvect{\varphi}$ | weights of the patterns, and their prior variance | $\mathbb{R}^{M}$ | °C, °C² |
| $\gmat{\Lambda}_x$, $\gmat{\Lambda}_{x \mid y}$ | precision of the nodes, before and after the readings | $\mathbb{R}^{N_x \times N_x}$ | 1/°C² |
| $\gmat{\Lambda}_w$, $\gmat{\Lambda}_{w \mid y}$ | precision of the weights, before and after the readings | $\mathbb{R}^{M \times M}$ | 1/°C² |
| $\gmat{\Sigma}_x$, $\gmat{\Sigma}_{x \mid y}$ | covariance of the nodes, before and after the readings | $\mathbb{R}^{N_x \times N_x}$ | °C² |
| $\mat{S}$ | which node a reading sees | $\{0, 1\}^{N \times N_x}$ | — |
| $h$, $A$ | spacing of the nodes, area of the sea | $\mathbb{R}$ | km, km² |
| $r$, $\kappa$ | range, and $\sqrt{8} / r$ | $\mathbb{R}$ | km, 1/km |
| $\sigma_x$, $\sigma_\varepsilon$, $\gvect{\theta}$ | size in the open sea, noise, and all three settings | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^3$ | °C |
| $p$ | share of the variance that we keep | $[0, 1]$ | — |
:::

Kernels from the spectrum of a graph Laplacian go back to @smola2003, and the Matérn on a graph is from @borovitskiy2021. The lattice version, and the link to a Matérn field in the plane, is from @lindgren2011spde.
