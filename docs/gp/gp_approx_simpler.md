---
title: "3 · Approximate the model"
subtitle: "Gaussian processes · when no form is cheap"
short_title: "The model"
description: "Nearest neighbours on 3,990 sea level readings: each reading listens to a few others, the arithmetic is exact, and only the kernel that we meant can say how wrong the result is."
label: "gp-approx-simpler"
date: "2026-12-24"
keywords: ["Gaussian processes", "nearest neighbours", "Vecchia approximation", "pyrox"]
abbreviations:
  KL: Kullback–Leibler
---

+++ {"part": "abstract"}

We replace the Gaussian process by a simpler one, in which each reading only listens to a few others, and solve that one exactly. It is the easiest of the three families to understand and to run on many computers. However, nothing in the result says how far it is from the model that we meant.

+++

In [Part 2](#gp-approx-solver) we kept the model and stopped the solver early. Every step still had to look at all pairs of readings. But do we need all pairs? The height of the sea 800 km away has nothing to say about the water here, and even the reading 60 km away has little to add once we know three closer ones.

:::{prf:assumption} A few neighbours say it all
:label: gp-approx-a4
:enumerator: A4

Let's assume that, once a reading knows its $m$ closest readings, the others have nothing more to tell it. Here $c(i)$ is the list of those $m$ readings, chosen among the ones that come before $i$ in some order:

$$
p(y_i \mid y_1, \dots, y_{i-1}) \approx p(y_i \mid \vect{y}_{c(i)})
$$ (gp-approx-eq-listen)
:::

:::{aside}
**A4 breaks** when the sea is smooth over long distances and the readings are noisy. Then many far readings together know more than a few close ones. Use inducing points, or both at once.
:::

(gp-approx-step-7)=
### Step 7: Listen to the closest few

Uses [A4](#gp-approx-a4).

For the map this is as simple as it sounds. For every place we look up the $m$ readings with the largest covariance, and then use the equations of [Step 2](#gp-approx-step-2) with those readings alone, so we solve a system of $m$ equations instead of $N$:

$$
\mu_* = \vect{k}_{*c}^\top (\mat{K}_{cc} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}_c
$$

$$
v_* = \sigma^2 - \vect{k}_{*c}^\top (\mat{K}_{cc} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{k}_{*c}
$$ (gp-approx-eq-local)

where $\vect{y}_c \in \mathbb{R}^{m}$ holds the chosen readings, and $\mat{K}_{cc} \in \mathbb{R}^{m \times m}$ and $\vect{k}_{*c} \in \mathbb{R}^{m}$ their covariances. Closest means most related under the kernel. So a reading 30 km away from today can be closer than one 10 km away from last week.

With one neighbour we can check it by hand. Say a satellite passed 20 km from here today and read 15 cm below the mean. The kernel gives $k = 0.889 \times 79.2 = 70.4$ cm², so $\mu_* = 70.4 / (79.2 + 5.0) \times (-15) = -12.5$ cm, and $v_* = 79.2 - 70.4^2 / 84.2 = 20.3$ cm², which is 12.5 cm below the mean, give or take 4.5 cm.

::::{figure}
:label: fig-gp-approx-neighbours

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "A zoom on a part of the box with one place marked by a cross and lines to the readings that it listens to, larger circles for the readings that weigh more"
}
:::

Tap anywhere on the map to move the cross, and change the number of neighbours. Then drag the day. The neighbours jump to other tracks, because a fresh reading that is farther away can beat an old one next door. Compare the best guess with the one from all 3,990 readings.
::::

(gp-approx-step-8)=
### Step 8: It is a real model, with a sparse precision matrix

Uses [A4](#gp-approx-a4).

A method that works place by place does not give a score yet, and we need one to choose the settings. Any joint probability is a product of conditional ones: how likely is the first reading, how likely is the second one given the first, and so on. If we put [assumption A4](#gp-approx-a4) in each factor, then we get the {term}`Vecchia approximation <Vecchia approximation>` [@vecchia1988]:

$$
\log \tilde{p}(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \sum_{i=1}^{N} \left( \frac{(y_i - \mu_i)^2}{s_i} + \log s_i + \log 2\pi \right)
$$ (gp-approx-eq-vecchia)

where $\mu_i$ is the best guess of reading $i$ from its neighbours $c(i)$, and $s_i$ is the variance of that guess plus the noise. This is not only a shortcut. It is the exact score of another Gaussian, which has a precision matrix that we can write down:

$$
\tilde{\mat{A}}^{-1} = (\mat{I} - \mat{B})^\top \mat{D}^{-1} (\mat{I} - \mat{B})
$$ (gp-approx-eq-sparse)

where row $i$ of $\mat{B} \in \mathbb{R}^{N \times N}$ holds the weights of the $m$ neighbours and zeros elsewhere, and $\mat{D} = \op{diag}(\vect{s})$. So we have made a {term}`precision matrix <Precision matrix>` that is sparse by decree. In the statistics of large maps this model is known as the nearest-neighbour Gaussian process [@datta2016], and a lot of older approximations are special cases of it [@katzfuss2021].

The order of the readings matters a little, since a reading may only listen to those before it. We use a random order, so that the readings before it lie on all sides.

:::{prf:algorithm} A Gaussian process with neighbours
:label: gp-approx-alg-neighbours

**Input:** places $\mat{X}$ and readings $\vect{y}$ in a random order, the kernel, the number of neighbours $m$.

1. For $i = 1, \dots, N$, all at the same time if you like:
   1. Find the $m$ readings before $i$ with the largest covariance.
   2. Predict reading $i$ from them: $\mu_i$ and $s_i$.
   3. Add $-\frac{1}{2} ((y_i - \mu_i)^2 / s_i + \log s_i + \log 2\pi)$ to the score.
2. For every place of the map, find its $m$ closest readings and predict from them.

**Output:** the exact score and map of a **simpler** model.
:::

::::{figure}
:label: fig-gp-approx-model

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "ways",
  "way": "model",
  "alt": "The map with a chosen number of neighbours, the same map minus the exact one, the score of the simpler model and the error of its map against the number of neighbours"
}
:::

Drag the number of neighbours. With few of them the map has small creases, where one place listens to other readings than the place next to it. Compare this with the smooth errors of [the solver](#fig-gp-approx-solver). The errors here are small and everywhere.
::::

:::{dropdown} Code: a Gaussian process with neighbours

```python
# user
# mean and variance at one place from a few readings, or fewer: `known` marks the real ones
# (D,), (m, D), (m,), (m,) → (), ()
def listen(there, x, y, known):
    k = kernel(x, there[None])[:, 0] * known
    both = known[:, None] * known[None, :]
    C = kernel(x, x) * both + jnp.diag(jnp.where(known, noise_var, 1.0))
    w = jnp.linalg.solve(C, k)
    return w @ y, size**2 - w @ k


# user
# ∏_i p(y_i ∣ the m readings before i that are most related to it)
# (N, D), (N,) → ()
def score_by_neighbours(x, y, m):
    def one(i):
        # Σ_ij for j < i, and nothing for the rest
        related = jnp.where(jnp.arange(len(y)) < i, kernel(x[i][None], x)[0], -1.0)
        closest, near = jax.lax.top_k(related, m)
        mean, var = listen(x[i], x[near], y[near], closest >= 0)
        s = var + noise_var
        return -0.5 * ((y[i] - mean) ** 2 / s + jnp.log(2 * jnp.pi * s))

    return jax.lax.map(one, jnp.arange(len(y)), batch_size=256).sum()


# user
# (N_new, D) → (N_new,), (N_new,)
def map_by_neighbours(there, x, y, m):
    def one(place):
        _, near = jax.lax.top_k(kernel(place[None], x)[0], m)
        return listen(place, x[near], y[near], jnp.ones(m, bool))

    return jax.lax.map(one, there, batch_size=256)


# a random order, so that "the readings before" lie on all sides
order = np.random.default_rng(0).permutation(len(y))
for m in (3, 12, 30):
    score = eqx.filter_jit(score_by_neighbours)(where[order], y[order], m)
    mean, var = eqx.filter_jit(map_by_neighbours)(grid, where, y, m)
    print(f"{m:3d} neighbours: score {score:.1f}, {off(mean):.2f} cm off")
```

This is written out by hand, because pyrox does not have a nearest-neighbour prior yet ([9.3 in the list](#gp-ch9)).
:::

(gp-approx-step-9)=
### Step 9: Only the true kernel can tell you how wrong it is

Tests [A4](#gp-approx-a4).

Now look at the bottom left of the figure again, and imagine that the dashed line is not there. This is what you have when you use this method on a data set that is too large to check. With five neighbours it reports a score of −11,150. It is an honest score, and the computation is exact, but the score belongs to the simpler model. There is no residual, and no bound that says "you are 150 below the truth". The error bars of the map do grow a little, from 2.7 to 3.2 cm, but we only notice because we have the exact ones next to them.

So we have to measure the distance to the model that we meant ourselves. A natural measure is the {term}`Kullback–Leibler divergence <Kullback–Leibler divergence>` between the two Gaussians, which says how many nats the simpler model loses on average on readings that the true one makes. For this family it is easy to write down, because the misfit of both is the same on average:

$$
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \left( \sum_{i=1}^{N} \log s_i - \log \vert \mat{A} \vert \right)
$$ (gp-approx-eq-kl)

| Neighbours | Its own score | KL from the true model | Error of the map |
|--:|--:|--:|--:|
| 1 | −12,420 | 1,211 nats | 3.7 cm |
| 5 | −11,150 | 239 nats | 1.8 cm |
| 12 | −11,033 | 104 nats | 1.3 cm |
| 30 | −11,004 | 21 nats | 0.7 cm |
| 50 | −11,003 | 6 nats | 0.5 cm |

You need $\log \vert \mat{A} \vert$ of the true model for this, which is the number that we could not afford. The way out is to do it on a piece of the data. The kernel and the noise are the same everywhere ([A1](#gp-approx-a1)), so a box like ours is a fair test for a whole ocean: pick $m$ here, then go large.

## What we gave up, and what we know about it

- **What stays:** exact arithmetic. The same input always gives the same score, and it can be used like any other score.
- **What we gave up:** the kernel that we wrote down. Far readings have lost their (small) say.
- **Who tells us:** nobody. We have to compare with the true kernel, on a piece that is small enough.
- **What it costs:** $N$ small systems of $m$ equations, about $N m^3 / 3$ operations, and they do not have to wait for each other. The code above also compares every reading with every other one to find the neighbours, which grows like $N^2$ and is what takes most of the time. For large data use a spatial index, and then the whole method grows like $N$.

There is one more way out. We can keep the kernel, look at all of the readings, and shorten the **answer**. This is [the next part](#gp-approx-posterior).
