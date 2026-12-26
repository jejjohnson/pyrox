---
title: "9.1 · Low rank: from Woodbury to KISS-GP"
subtitle: "Gaussian processes · a simpler prior, moment form"
short_title: "9.1 Low rank"
description: "The ozone hole on one day, seen by a satellite in 4.9 million pixels. The exact GP needs a table of 192 TB. How to replace the prior by one with a few hundred patterns, solve that one exactly, see what it has forgotten, get many more patterns back with a grid, and find out what 4.9 million pixels are worth when their errors are not independent."
label: "gp-lowrank"
date: "2026-12-25"
keywords: ["Gaussian processes", "low rank", "Woodbury identity", "Nyström", "FITC", "KISS-GP", "inducing points", "ozone hole", "TROPOMI", "gaussx"]
abbreviations:
  KL: Kullback–Leibler
  FITC: Fully independent training conditional
---

+++ {"part": "abstract"}

A satellite measures the ozone hole in 4.9 million pixels a day. The exact GP begins with a table of 192 TB. But the hole is one big, smooth thing, and a few hundred numbers are enough to describe it. So on this page we replace the prior by one that only knows a few hundred patterns, and then do everything exactly. We start with a prior where this is not even an approximation, continue with any kernel seen through a few places (Nyström), look at what it forgets, and bring most of it back with a grid (KISS-GP). Then the whole day takes 18 seconds. But the error bar it gives is wrong, because the pixels of one orbit share their error, and the last step repairs this. It is the first page of the chapter, and the others use its notation.

+++

(gp-lowrank-problem)=
## The problem

In [chapter 8](#gp-ch8) we kept the kernel that we wanted and changed the solver. This works as long as we can afford to look at all pairs of readings a few dozen times. Now we have so many readings that even one look is too much. The way out in this chapter is a different one: we **change the prior** into something simpler, and solve that one exactly.

### Running example: How large is the hole?

Every spring, sunlight comes back to the Antarctic and starts a chemistry that destroys ozone, inside a ring of strong winds that keeps the air of the lower latitudes out. The result is the ozone hole. It is measured in {abbr}`DU (Dobson units)`: if we bring all the ozone above our heads down to the ground, then 100 DU are a layer of one millimetre. Normal is about 300, and by convention the hole is where we have less than 220.

The instrument {abbr}`TROPOMI (Tropospheric Monitoring Instrument)` on the satellite Sentinel-5P [@veefkind2012] sees all of it once per day, in 14 orbits, with pixels of a few kilometres. We take the 1st of October 2024 and everything south of 45° S.

::::{figure}
:label: fig-gp-lowrank-data

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map around the South Pole. A large blue area with little ozone covers Antarctica and reaches towards South America. Orange, ozone-rich air lies around it, mostly on the side of Australia. A second button shows a single orbit as a wide strip"
}
:::

The real readings. The blue area is the hole. Look at single orbits too: close to the pole they overlap a lot, and further out they barely touch.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings on 1 October 2024 | $N$ | 4,905,147 | — |
| Lowest and highest reading |  | 119 to 479 | DU |
| Mean |  | 286 | DU |
| Standard deviation |  | 107 | DU |
| Typical spread inside one cell of 100 km |  | 10 | DU |
| Table $\mat{A}$ in double precision | $8 N^2$ | 192 | TB |

If we just count cells of 100 km with a mean below 220, then the hole has 20.2 million km², which is larger than South America. But how sure are we about this number? For this we need a map with error bars, and so we need a GP.

**Why not take every thousandth reading?** This is what most people do, and then the exact GP works again. For the big shape it is even fine. But we throw away 99.9 % of the measurements before we know if they had something to say. On this page all readings are used, and we give up something else. At the end we [hide whole orbits](#gp-lowrank-test) and see who wins.

:::{dropdown} Code: download the day

```python
import re
import urllib.request

import fsspec
import h5py
import numpy as np

# all 14 orbits of the day, from the public copy on Amazon
BUCKET = "https://meeo-s5p.s3.amazonaws.com/"
FOLDER = "OFFL/L2__O3____/2024/10/01/"
listing = urllib.request.urlopen(f"{BUCKET}?list-type=2&prefix={FOLDER}").read()
names = re.findall(r"<Key>(.*?)</Key>", listing.decode())

lat, lon, ozone, orbit = [], [], [], []
for number, name in enumerate(names):
    # one file has 330 MB, and this reads only the parts that we need
    with h5py.File(fsspec.open(BUCKET + name).open()) as file:
        product = file["PRODUCT"]
        # the southern half of the orbit
        read = lambda key: product[key][0, :2087]
        north, value = read("latitude"), read("ozone_total_vertical_column")
        good = (north < -45) & (read("qa_value") > 50) & (value > 0) & (value < 1)
        lat.append(north[good])
        lon.append(read("longitude")[good])
        # mol m⁻² → DU
        ozone.append(value[good] * 2241.15)
        orbit.append(np.full(good.sum(), number))
lat, lon, ozone, orbit = map(np.concatenate, (lat, lon, ozone, orbit))
```
:::

(gp-lowrank-idea)=
## The idea

**ELI5: the sound engineer.** A band plays with a hundred instruments, and you have to describe the sound at each of the 10,000 seats of a stadium. You could compare every seat with every other one. Or you notice that all of it comes out of eight loudspeakers. If you know how loud each loudspeaker is, and how far each seat is from each of them, then you know the sound at **every** seat. The stadium has 10,000 seats, but there are only eight things to know.

The seats are our readings and the loudspeakers are the **patterns** of the prior. "Low rank" means that there are fewer patterns than readings. The danger is easy to see too. If somebody whispers in row 40, then no loudspeaker carries it. In the model with eight loudspeakers this whisper doesn't exist, and the model is **sure** that it doesn't exist.

:::{prf:algorithm} A GP with a low rank prior
:label: gp-lowrank-alg

**Input:** readings $\vect{y}$ at places $\mat{X}$, a kernel $k$, the noise $\sigma_\varepsilon$, the number of patterns $M$.

1. Write the prior as a table of patterns, $\tilde{\mat{K}}_{XX} = \mat{U} \mat{U}^\top$ with $M$ columns ([Step 1](#gp-lowrank-step-1), or [Step 3](#gp-lowrank-step-3) for any kernel).
2. Add up two small things, block by block: $\mat{U}^\top \mat{U}$ and $\mat{U}^\top \vect{y}$.
3. Solve $M$ equations instead of $N$. This gives the map and the score ([Step 2](#gp-lowrank-step-2)).
4. Add the forgotten variance back to the error bars ([Step 4](#gp-lowrank-step-4)).
5. On a few thousand readings, compare with the kernel that you meant. If it is too far off, take a larger $M$, or a grid ([Step 5](#gp-lowrank-step-5), [Step 6](#gp-lowrank-step-6)).
6. If neighbours share their error, let them count as one reading ([Step 7](#gp-lowrank-step-7)).

**Output:** the exact map, error bars and score of a **simpler** prior.
:::

(gp-lowrank-model)=
## The model

Let $y_n$ be the reading $n = 1, \dots, N$ in DU, after we take out the mean of all readings. It was taken at the place $\vect{x}_n \in \mathbb{R}^2$ on a flat map, in km from the pole. We use the projection that keeps every area, because we want to measure one at the end.

:::{prf:assumption} The kernel that we mean
:label: gp-lowrank-a1
:enumerator: A1

The ozone around its mean is a Gaussian process, $f \sim \mathcal{GP}(0, k)$, with

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \frac{\sqrt{3} \, d}{\ell} \right) \exp \! \left( -\frac{\sqrt{3} \, d}{\ell} \right)
$$ (gp-lowrank-eq-kernel)

where $d$ is the distance between the two places on the map in km.
:::

:::{aside}
**A1 breaks** at the edge of the hole, where the ozone changes faster than anywhere else. The distances are also off by up to 8 % at the rim of the map, since we made a sphere flat.
:::

As first guesses we use $\sigma_f = 80$ DU and $\ell = 1{,}600$ km. The [fit at the end](#gp-lowrank-solved) gives almost the same.

:::{prf:assumption} Every reading has its own error
:label: gp-lowrank-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

independent of all others, with $\sigma_\varepsilon = 10$ DU as a first guess.
:::

:::{aside}
**A2 breaks** here more than usual. The instrument itself is good to about 1.5 DU. The rest of the 10 DU is small detail, and the air that moved between two orbits. Pixels next to each other share it, and [Step 7](#gp-lowrank-step-7) is about this.
:::

So the covariance of the readings is $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$, as in [chapter 8](#gp-ch8). In this chapter we never use it for all readings. We replace $k$ by a simpler kernel $\tilde{k}$, and from now on **a tilde means "of the simpler prior"**:

$$
\tilde{\mat{A}} = \tilde{\mat{K}}_{XX} + \sigma_\varepsilon^2 \mat{I}
$$ (gp-lowrank-eq-system)

:::{dropdown} Code: a flat map, and 5,000 readings to compare with

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
EARTH = 6371.0


def flat(lat, lon):
    """Degrees to km on a flat map around the pole that keeps every area."""
    south, east = np.radians(90.0 + lat), np.radians(lon)
    # r = 2 R sin(½ angle to the pole)
    r = 2 * EARTH * np.sin(south / 2)
    return np.stack([r * np.sin(east), r * np.cos(east)], 1)


# Shapes: N = 4,905,147 readings, D = 2 inputs
# (N, D), (N,)
where = flat(lat.astype(float), lon.astype(float))
level = ozone.mean(dtype=float)
y = ozone - level
# the edge of the map: 45° S, in km from the pole
RIM = 2 * EARTH * np.sin(np.radians(45.0) / 2)

# 5,000 random readings, for which the exact GP is still possible
few = np.random.default_rng(0).choice(len(y), 5000, replace=False)
X, y_few = jnp.asarray(where[few]), jnp.asarray(y[few])
```
:::

(gp-lowrank-step-1)=
### Step 1: A few patterns are a prior too

Let's forget the kernel for a moment, and ask what a meteorologist would draw. There is a ring of wind around the pole, and it has waves: one side is pushed out and the other one is pushed in. These are the planetary waves, and usually only the first two or three matter. So we take 8 rings, and on each of them (except the pole) waves that go once, twice or three times around. This makes 50 patterns $\phi_j(\vect{x})$, and we write the ozone as

$$
f(\vect{x}) = \sum_{j=1}^{M} \sigma_f \, \phi_j(\vect{x}) \, w_j
$$

$$
w_j \sim \mathcal{N}(0, 1)
$$ (gp-lowrank-eq-weights)

where the $w_j$ say how much of each pattern we have on this day. This is a linear regression with a prior on its weights, and it is also a Gaussian process. We only have to compute its covariance. The weights are independent, so all mixed terms vanish:

$$
\tilde{k}(\vect{x}, \vect{x}') = \sum_{j=1}^{M} \sigma_f^2 \, \phi_j(\vect{x}) \, \phi_j(\vect{x}')
$$

Now we collect the patterns at all readings in a table $\mat{U} \in \mathbb{R}^{N \times M}$ with $U_{nj} = \sigma_f \phi_j(\vect{x}_n)$. Then

$$
\tilde{\mat{K}}_{XX} = \mat{U} \mat{U}^\top
$$ (gp-lowrank-eq-factor)

The table on the left has $N^2$ entries, but its {term}`rank <Low rank>` is at most $M$. And here nothing is approximated. If you believe in 50 patterns, then this **is** your prior.

::::{figure}
:label: fig-gp-lowrank-waves

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "On the left the ozone made of rings and waves. Without waves it is a round hole. With one wave the hole moves off the pole, with two it becomes an ellipse. On the right what is left out, which is large without waves and becomes small detail along the edge of the hole with four waves"
}
:::

All 4.9 million readings, described by a few patterns. The first wave shifts the hole away from the pole and the second one makes it longer. What is left over looks like nothing in particular, and it follows the edge of the hole.
::::

With three waves we miss a reading by 22 DU on average, out of 107. This is a lot for 50 numbers. But we have to know the right patterns before we start, and for most problems nobody can draw them. [Step 3](#gp-lowrank-step-3) gets them from the kernel. Before that, we look at why the factor $\mat{U}$ makes everything cheap, no matter where it comes from.

:::{dropdown} Code: rings and waves

```python
import gaussx_linalg as gl

size, noise = 80.0, 10.0


# φ_j(x): 8 rings around the pole, and waves with 1, 2, …, W crests on them
# (N, 2) → (N, 8 + 14 W)
def patterns(x, waves):
    r, east = jnp.hypot(x[:, 0], x[:, 1]), jnp.arctan2(x[:, 0], x[:, 1])
    centres = jnp.linspace(0.0, RIM, 8)
    step = centres[1]
    ring = jnp.clip(1 - jnp.abs(r[:, None] - centres) / step, 0.0)
    # a wave has to vanish at the pole
    wavy = ring[:, 1:] * jnp.clip(r / step, 0.0, 1.0)[:, None]
    parts = [ring]
    for w in range(1, waves + 1):
        turn = w * east[:, None]
        parts += [wavy * jnp.cos(turn), wavy * jnp.sin(turn)]
    return jnp.concatenate(parts, 1)


# K̃_XX = U Uᵀ, with one column per pattern
# (N, M)
U = size * patterns(X, 3)
# today (gaussx-linalg)
# Ã = U Uᵀ + σ_ε² I, stored as its two pieces
A = gl.low_rank_plus_diag(jnp.full(len(X), noise**2), U, psd=True)
# Ã⁻¹ y and log|Ã|, by Woodbury
# → (N,), ()
v = gl.solve(A, y_few)
score = -0.5 * (y_few @ v + gl.logdet(A) + len(X) * jnp.log(2 * jnp.pi))
```
:::

(gp-lowrank-step-2)=
### Step 2: Solve for the patterns, not for the readings

Uses [Eq. %s](#gp-lowrank-eq-factor) and [A2](#gp-lowrank-a2).

If the $M$ weights are all there is to know, then we only need **their** posterior. The readings are $\vect{y} = \mat{U} \vect{w} + \gvect{\varepsilon}$. We multiply the prior of the weights with the likelihood, and collect what is quadratic in $\vect{w}$ and what is linear:

$$
\log p(\vect{w} \mid \vect{y}) = -\frac{1}{2} \vect{w}^\top \left( \mat{I} + \frac{1}{\sigma_\varepsilon^2} \mat{U}^\top \mat{U} \right) \vect{w} + \frac{1}{\sigma_\varepsilon^2} \vect{w}^\top \mat{U}^\top \vect{y} + \text{const}
$$

This is a Gaussian with the precision matrix in the brackets. We call it $\mat{B} \in \mathbb{R}^{M \times M}$:

$$
\mat{B} = \mat{I} + \frac{1}{\sigma_\varepsilon^2} \mat{U}^\top \mat{U}
$$ (gp-lowrank-eq-small)

So for a new place, with $\vect{u}_* \in \mathbb{R}^M$ for its row of patterns, the mean and the variance are

$$
\tilde{\mu}_* = \frac{1}{\sigma_\varepsilon^2} \vect{u}_*^\top \mat{B}^{-1} \mat{U}^\top \vect{y}
$$ (gp-lowrank-eq-post)

$$
\tilde{v}_* = \vect{u}_*^\top \mat{B}^{-1} \vect{u}_*
$$

Look at what the readings do here. They only appear in $\mat{U}^\top \mat{U}$ and $\mat{U}^\top \vect{y}$, and both are **sums over the readings**. So we can take 100,000 readings, add them, forget them, and take the next ones. In the end 4.9 million readings have become a table of $M \times M$ and a vector of $M$ numbers. And if we keep the sums of each orbit, we can take an orbit out again without starting over. We will use this to [test the map](#gp-lowrank-test).

**The same thing, seen from the readings.** Sometimes we need $\tilde{\mat{A}}^{-1}$ itself, for example inside another solver. The {term}`Woodbury identity <Woodbury identity>` gives it with the same $\mat{B}$:

$$
\tilde{\mat{A}}^{-1} = \frac{1}{\sigma_\varepsilon^2} \mat{I} - \frac{1}{\sigma_\varepsilon^4} \mat{U} \mat{B}^{-1} \mat{U}^\top
$$ (gp-lowrank-eq-woodbury)

You can check it by multiplying with $\tilde{\mat{A}} = \mat{U} \mat{U}^\top + \sigma_\varepsilon^2 \mat{I}$ and using $\mat{U}^\top \mat{U} = \sigma_\varepsilon^2 (\mat{B} - \mat{I})$. For the score we also need the determinant, and it shrinks in the same way:

$$
\log \vert \tilde{\mat{A}} \vert = \log \vert \mat{B} \vert + N \log \sigma_\varepsilon^2
$$ (gp-lowrank-eq-logdet)

**Numbers check.** Take the smallest possible case: one pattern that is the same everywhere, and four readings of −100, −90, −110 and −100 DU. Then $\mat{U}$ is a column of four times 80, and $B = 1 + 4 \times 6{,}400 / 100 = 257$. The best guess is $80 \times 80 \times (-400) / (100 \times 257) = -99.6$ DU, and its error bar is $80 / \sqrt{257} = 5.0$ DU. This is the average of the four readings with the error $10 / \sqrt{4}$ ✓, and the prior pulls it a tiny bit towards zero.

**Units check.** $\mat{U}$ is in DU, so $\mat{U}^\top \mat{U} / \sigma_\varepsilon^2$ has no unit, like the $\mat{I}$ next to it ✓.

:::{admonition} Tip: don't store U for all readings
:class: tip dropdown

`low_rank_plus_diag` keeps $\mat{U}$ in memory. For 5,000 readings this is nothing, but for the whole day and 400 patterns it is 16 GB. So for large $N$ we add up $\mat{B}$ block by block as described above, and never have more than one block of $\mat{U}$. The code for this is in [Step 3](#gp-lowrank-step-3).
:::

(gp-lowrank-step-3)=
### Step 3: Any kernel, seen through a few places

Uses [A1](#gp-lowrank-a1).

Now we go back to the kernel that we mean. It has infinitely many patterns, but maybe a few of them are enough. How do we find them? The simple answer is to choose $M$ places $\mat{Z}$, for example spread evenly over the map, and to pretend that everything goes **through** them:

:::{prf:assumption} The places know everything
:label: gp-lowrank-a3
:enumerator: A3

Once we know $f$ at the $M$ places $\mat{Z}$, we know it everywhere:

$$
f(\vect{x}) = \vect{k}_Z(\vect{x})^\top \mat{K}_{ZZ}^{-1} f(\mat{Z})
$$

where $\vect{k}_Z(\vect{x}) \in \mathbb{R}^M$ has the kernel between $\vect{x}$ and each of the places.
:::

:::{aside}
**A3 breaks** always, a bit. The question is how much is left between the places, and this is [Step 4](#gp-lowrank-step-4).
:::

The right-hand side is the best guess of a GP that has seen $f(\mat{Z})$ without noise. In the exact model there would be an error bar around it, and here we simply drop it. The places are called {term}`inducing places <Inducing places>`, and $f(\mat{Z})$ has the covariance $\mat{K}_{ZZ}$. So the covariance between all readings becomes

$$
\mat{Q}_{XX} = \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX}
$$ (gp-lowrank-eq-nystrom)

which is the {term}`Nyström approximation <Nyström approximation>` of $\mat{K}_{XX}$ [@williams2001]. It fits into [Step 2](#gp-lowrank-step-2) right away. With the Cholesky factor $\mat{L}_{ZZ} \mat{L}_{ZZ}^\top = \mat{K}_{ZZ}$ we get

$$
\mat{U} = \mat{K}_{XZ} \mat{L}_{ZZ}^{-\top}
$$ (gp-lowrank-eq-nystrom-factor)

so $\mat{U} \mat{U}^\top = \mat{Q}_{XX}$, and everything from there on is the same code.

::::{figure}
:label: fig-gp-lowrank-kernel

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "kernel",
  "alt": "On the left a map with evenly spread green places and one orange place. On the right the covariance of the orange place with all places along a line. The kernel we meant has a peak at the orange place. The kernel through 20 places is lower at the peak, and with 160 places the two are almost the same"
}
:::

Computed in your browser. Tap the map between the green places and then on top of one of them. The simpler kernel is exact at the places, too low between them, and it depends on where you are, although the kernel that we meant doesn't.
::::

**Where do the places go?** They have to cover the region evenly, with distances clearly shorter than $\ell$. Here an even honeycomb is the natural choice. If the readings are very uneven, one can take a subset of the readings that keeps its distance, as in [8.1](#gp-cg-step-4) with the pivoted Cholesky factor. One can also move the places with an optimizer, but then they become hundreds of additional settings.

:::{dropdown} Code: Nyström for 5,000 readings, then for the whole day

`spread` makes the honeycomb. We ask for 400 places and get 433, because it covers a bit more than the map.

```python
import kernellib as kl

# first guesses: km, DU²
kernel = kl.Matern(1600.0, size**2, nu=1.5)


def spread(count):
    """About `count` places on a honeycomb that covers the map, (M, 2)."""
    # the distance between two places of a honeycomb: a² √3 / 2 = area / count
    a = np.sqrt(2 / np.sqrt(3) * np.pi * RIM**2 / count)
    i, j = np.mgrid[-60:61, -60:61]
    z = np.stack([a * (i + 0.5 * (j % 2)), a * np.sqrt(3) / 2 * j], -1).reshape(-1, 2)
    return jnp.asarray(z[np.hypot(*z.T) < RIM + 0.35 * a])


Z = spread(400)
# L_ZZ L_ZZᵀ = K_ZZ, with a tiny bit added so that the factor exists
L_ZZ = jnp.linalg.cholesky(kernel(Z, Z) + 1e-6 * size**2 * jnp.eye(len(Z)))


# U = K_XZ L_ZZ⁻ᵀ, so that U Uᵀ = K_XZ K_ZZ⁻¹ K_ZX
# (N, 2) → (N, M)
def factor(x):
    return jax.scipy.linalg.solve_triangular(L_ZZ, kernel(Z, x), lower=True).T


# today (gaussx-linalg)
U = factor(X)
A = gl.low_rank_plus_diag(jnp.full(len(X), noise**2), U, psd=True)
score = -0.5 * (y_few @ gl.solve(A, y_few) + gl.logdet(A) + len(X) * jnp.log(2 * jnp.pi))
```

And the same thing for all readings, block by block:

```python
# B = I + Uᵀ U / σ_ε² and b = Uᵀ y / σ_ε², added up block by block
@jax.jit
def add(B, b, x, y):
    U = factor(x)
    return B + U.T @ U / noise**2, b + U.T @ y / noise**2


def summarise(x, y, block=100_000):
    B, b = jnp.eye(len(Z)), jnp.zeros(len(Z))
    for i in range(0, len(y), block):
        B, b = add(B, b, jnp.asarray(x[i : i + block]), jnp.asarray(y[i : i + block]))
    # L_B L_Bᵀ = B and c = L_B⁻¹ b
    L_B = jnp.linalg.cholesky(B)
    return L_B, jax.scipy.linalg.solve_triangular(L_B, b, lower=True)


def score_from(L_B, c, y):
    # yᵀ Ã⁻¹ y = yᵀ y / σ_ε² − cᵀ c
    fit = (y @ y) / noise**2 - c @ c
    # log|Ã| = log|B| + N log σ_ε²
    logdet = 2 * jnp.log(jnp.diag(L_B)).sum() + len(y) * jnp.log(noise**2)
    return -0.5 * (fit + logdet + len(y) * jnp.log(2 * jnp.pi))


def predict(there, L_B, c):
    # u_* = L_ZZ⁻¹ k_Z(x_*), one row per place
    # (N_new, M)
    u = factor(there)
    # t = L_B⁻¹ u_*
    t = jax.scipy.linalg.solve_triangular(L_B, u.T, lower=True)
    mean = t.T @ c
    # what the simpler prior knows it doesn't know
    var = (t**2).sum(0)
    # and what it has forgotten: k(x_*, x_*) − q(x_*, x_*)
    lost = size**2 - (u**2).sum(1)
    return mean, var, lost


L_B, c = summarise(where, y)
score = score_from(L_B, c, y)
```

On the 5,000 readings, the two versions give the same score: −19,764.1.
:::

(gp-lowrank-step-4)=
### Step 4: What it has forgotten

Tests [A3](#gp-lowrank-a3).

How much of the variance goes through the places? For one place $\vect{x}$ the difference between the two priors is

$$
\begin{aligned}
k(\vect{x}, \vect{x}) &- \tilde{k}(\vect{x}, \vect{x}) \\
&= k(\vect{x}, \vect{x}) - \vect{k}_Z(\vect{x})^\top \mat{K}_{ZZ}^{-1} \vect{k}_Z(\vect{x}) \ge 0
\end{aligned}
$$ (gp-lowrank-eq-lost)

This is the variance of a GP that has seen the places $\mat{Z}$, so it is never negative. **A low rank prior always has less variance than the one that we meant.** It is zero at the places and largest between them.

And here is the part that is easy to miss. With less variance, the prior is more **certain**. Think of the whisper in row 40 again. So with few places the error bars are too small, also where nobody has measured and they should be largest:

::::{figure}
:label: fig-gp-lowrank-ring

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "ring",
  "alt": "The error bar along the circle of 55 degrees south. The exact one is about 5 DU where there are readings, and 64 DU in a wedge without readings. The simpler prior with 31 places stays near 1 DU outside and reaches only 23 DU in the wedge. With 433 places the two almost agree"
}
:::

Computed with 4,244 readings, after we hid the ones between 60 and 120° E (except within 1,500 km of the pole). With 31 places the simpler prior claims ±23 DU in the middle of the wedge, where the exact GP says ±64 DU.
::::

There are two repairs, and both are one line of code.

**For the map**, we add the forgotten variance back when we predict. This gives the purple line in the figure:

$$
\tilde{v}_*^{+} = \tilde{v}_* + k(\vect{x}_*, \vect{x}_*) - \tilde{k}(\vect{x}_*, \vect{x}_*)
$$ (gp-lowrank-eq-back)

Now it is large where the places are too far apart. This is honest, but it is not the exact error bar: with 31 places it is too large where we have many readings.

**For the readings**, we can give each one its own forgotten variance as additional noise. This is called {abbr}`FITC (Fully independent training conditional)` [@snelson2006; @quinonero2005]:

$$
\tilde{\mat{A}} = \mat{Q}_{XX} + \op{diag}(\mat{K}_{XX} - \mat{Q}_{XX}) + \sigma_\varepsilon^2 \mat{I}
$$ (gp-lowrank-eq-fitc)

It costs nothing more, since [Step 2](#gp-lowrank-step-2) also works if every reading has its own noise. We only replace $\sigma_\varepsilon^2 \mat{I}$ by this diagonal. A related method uses the same places and keeps the prior as it is, and there the forgotten part becomes a penalty. The two are easy to confuse, and [10.1](#gp-approx-step-12) puts them next to each other.

What neither of the two brings back is the **covariance** of the forgotten part: that two neighbours are wrong in the same direction. For this we need neighbours, and this is [9.7](#gp-fullscale).

(gp-lowrank-step-5)=
### Step 5: KISS-GP, or many places on a grid

Uses [Eq. %s](#gp-lowrank-eq-nystrom).

More places would solve all of this. But the work grows like $N M^2$, so with ten times the places we wait a hundred times longer. Can we have thousands of places and not pay for them?

Let's look at Nyström once more, and write it a bit differently:

$$
\mat{Q}_{XX} = \left( \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \right) \mat{K}_{ZZ} \left( \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \right)^\top
$$

The matrix in the brackets says how to compute a reading from the values at the places. In other words, it is an **interpolation**, and it is the best one, but every reading looks at every place. In a satellite product nobody would interpolate like this. If the values are on a regular grid, then we take the closest grid points and are done. So we put the places on a grid with $G$ points and replace the brackets by the weights $\mat{W} \in \mathbb{R}^{N \times G}$ of a normal cubic interpolation [@keys1981]:

$$
\mat{K}_{XX} \approx \mat{W} \mat{K}_{ZZ} \mat{W}^\top
$$ (gp-lowrank-eq-kiss)

This is {term}`KISS-GP <KISS-GP>` [@wilson2015]. Two things are now cheap:

- **$\mat{W}$ is almost empty.** Every row has 16 numbers (4 × 4 grid points), no matter how large the grid is.
- **$\mat{K}_{ZZ}$ is a kernel on a grid.** It only depends on the distance between two grid points, so a product with it is an FFT, as in [chapter 5](#gp-fft).

::::{figure}
:label: fig-gp-lowrank-weights

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "On the left a reading between the points of a grid, with circles that show how much it takes from each grid point. The four closest have the large weights and the outer ones small negative weights. On the right the worst error of the kernel falls when the grid becomes finer, faster for 16 grid points than for four"
}
:::

On the left, the weights of one reading, computed in your browser. On the right, the largest difference between the two kernels over all pairs of the 5,000 readings.
::::

The price is the rank. It is now up to $G$, which is thousands. There are two ways to go on.

**A large grid: use the product.** We have a fast product with $\tilde{\mat{A}}$: spread the readings on the grid, one FFT, and read them out again. A fast product is everything that [chapter 8](#gp-cg-step-1) asks for, so conjugate gradients do the rest. This is how the method is usually run. But with 4.9 million readings of a smooth field it needs a good preconditioner. Without one, we stopped after 765 steps and seven and a half minutes, and the residual was still larger than the readings themselves.

**A small grid: go back to [Step 2](#gp-lowrank-step-2).** Here the grid is small, because the ozone is smooth. With $\mat{L}_{ZZ} \mat{L}_{ZZ}^\top = \mat{K}_{ZZ}$, KISS-GP is a low rank prior too, with $\mat{U} = \mat{W} \mat{L}_{ZZ}$. Then

$$
\mat{B} = \mat{I} + \mat{L}_{ZZ}^\top \left( \frac{1}{\sigma_\varepsilon^2} \mat{W}^\top \mat{W} \right) \mat{L}_{ZZ}
$$ (gp-lowrank-eq-grid-sum)

and the readings are only in $\mat{W}^\top \mat{W}$. This is again a sum over the readings, and each of them adds just $16 \times 16$ numbers to it. With Nyström and 433 places it adds $433 \times 433$. So the grid with 3,025 points is the cheaper one, and we get the exact score and the exact error bars of this prior, without any solver. The same sum makes it possible to add new readings to a KISS-GP one after the other [@stanton2021].

One more difference. $\mat{W} \mat{K}_{ZZ} \mat{W}^\top$ is an interpolation and not a projection, so $k - \tilde{k}$ can now have both signs. There is no "forgotten variance" that we could simply add back.

:::{admonition} Tip: this looks like an averaging kernel
:class: tip dropdown

If you work with satellite retrievals, then you have seen $\mat{W} \mat{K} \mat{W}^\top$ before: a column measured by TROPOMI is also a weighted sum of a field, with the averaging kernel as its weights. The algebra is the same and the meaning is not. $\mat{W}$ is horizontal, and it is an approximation that disappears with a finer grid. The averaging kernel is vertical, and it is what the instrument really does. The explainer on the [averaging kernel and KISS-GP](../explainers/averaging_kernel_kiss_gp.md) goes through one example with both.
:::

:::{dropdown} Code: KISS-GP

```python
import lineax as lx
from functax.geometry import Axis, Points, RectilinearGrid
from functax.interp import Cubic

# a square grid every 200 km, with a margin for the four neighbours
step = 200.0
axis = step * jnp.arange(-27.0, 28.0)
n = len(axis)
# W: every reading looks at its 4 × 4 closest grid points
# today (functax)
plan = Cubic().plan(RectilinearGrid((Axis(axis), Axis(axis))), Points(X[:, ::-1]))
indices, weights = plan.to_gaussx()

# K_ZZ u by the FFT: the kernel from one corner, on a grid of twice the size
lag = step * jnp.minimum(jnp.arange(2 * n), 2 * n - jnp.arange(2 * n))
pairs = jnp.stack(jnp.meshgrid(lag, lag, indexing="ij"), -1).reshape(-1, 2)
spectrum = jnp.fft.rfft2(kernel(pairs, jnp.zeros((1, 2))).reshape(2 * n, 2 * n))


def grid_product(u):
    wide = jnp.fft.rfft2(u.reshape(n, n), s=(2 * n, 2 * n))
    return jnp.fft.irfft2(spectrum * wide, s=(2 * n, 2 * n))[:n, :n].ravel()


psd = lx.positive_semidefinite_tag
K_ZZ = lx.FunctionLinearOperator(
    grid_product, jax.eval_shape(lambda: jnp.zeros(n * n)), tags=psd
)
# today (gaussx-linalg)
# K̃_XX = W K_ZZ Wᵀ
K = gl.InterpolatedOperator(K_ZZ, indices, weights)
A = lx.TaggedLinearOperator(
    K + lx.DiagonalLinearOperator(jnp.full(len(X), noise**2)), psd
)
# chapter 8 does the rest, with products only
solver = gl.CGSolver(rtol=0.0, atol=0.01 * float(jnp.std(y_few)), max_steps=2000)
v = solver.solve(A, y_few)
# the mean on the grid itself: K_ZZ Wᵀ v
on_grid = grid_product(jnp.zeros(n * n).at[indices].add(weights * v[:, None]))
```

With 5,000 readings and a grid point every 200 km, the kernel is off by at most 14 DU² out of 6,400. On the grid points the map differs from the exact one by 0.4 DU, which includes the tolerance of the solver.
:::

:::{dropdown} Code: KISS-GP for the whole day, without a solver

The functions `score_from`, `axis`, `n` and `step` are the ones from above.

```python
# S = Wᵀ D⁻¹ W and b = Wᵀ D⁻¹ y on the grid, with D⁻¹ = diag(weight)
@jax.jit
def add_grid(S, b, x, y, weight):
    grid = RectilinearGrid((Axis(axis), Axis(axis)))
    i, w = Cubic().plan(grid, Points(x[:, ::-1])).to_gaussx()
    # every reading adds 16 × 16 numbers, however large the grid is
    pairs = weight[:, None, None] * w[:, :, None] * w[:, None, :]
    return S.at[i[:, :, None], i[:, None, :]].add(pairs), b.at[i].add(
        (weight * y)[:, None] * w
    )


def summarise_grid(x, y, weight, block=100_000):
    S, b = jnp.zeros((n * n, n * n)), jnp.zeros(n * n)
    for i in range(0, len(y), block):
        part = slice(i, i + block)
        S, b = add_grid(S, b, *(jnp.asarray(a[part]) for a in (x, y, weight)))
    return S, b


grid = jnp.stack(jnp.meshgrid(axis, axis, indexing="ij")[::-1], -1).reshape(-1, 2)
L_grid = jnp.linalg.cholesky(kernel(grid, grid) + 1e-7 * size**2 * jnp.eye(n * n))
S, b = summarise_grid(where, y, np.full(len(y), 1 / noise**2))
# with U = W L_ZZ it is Step 2 again: B = I + L_ZZᵀ S L_ZZ
L_B = jnp.linalg.cholesky(jnp.eye(n * n) + L_grid.T @ S @ L_grid)
c = jax.scipy.linalg.solve_triangular(L_B, L_grid.T @ b, lower=True)
score = score_from(L_B, c, y)
# the mean and the error bar on the grid
t = jax.scipy.linalg.solve_triangular(L_B, L_grid.T, lower=True)
on_grid, bar = t.T @ c, jnp.sqrt((t**2).sum(0))
```
:::

(gp-lowrank-step-6)=
### Step 6: Compare with the kernel that you meant

Tests [A3](#gp-lowrank-a3).

In chapter 8 the solver told us at each step what was left. Here nobody does. The arithmetic is exact, the score is an honest score, and both belong to another prior ([Part II](#gp-approx-step-9) has seen this with neighbours). So we take a piece that is small enough for the exact GP, and compare there.

Two numbers are enough, and all the pages of this chapter use them. The first one is the {term}`Kullback–Leibler divergence <Kullback–Leibler divergence>` between the two priors for the readings. It says how many nats the simpler one loses, on average, on readings that the kernel we meant would make:

$$
\begin{aligned}
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \Big( &\mathrm{tr}(\tilde{\mat{A}}^{-1} \mat{A}) - N \\
&+ \log \vert \tilde{\mat{A}} \vert - \log \vert \mat{A} \vert \Big)
\end{aligned}
$$ (gp-lowrank-eq-kl)

The second one is the difference of the two maps in DU, because in the end this is what we look at.

::::{figure}
:label: fig-gp-lowrank-compare

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "compare",
  "alt": "Two plots against the number of places, both with logarithmic scales. The nats lost fall from 16,000 with 31 places to 2 with 1,651. The error of the map falls from 22 to 0.4 DU. FITC is better than Nyström with few places and the same with many. KISS-GP needs more grid points, but they are cheap"
}
:::

Computed on 5,000 random readings, where the exact GP is the judge. On the right, Nyström and FITC lie on top of each other.
::::

| Prior | Places | Nats lost | Map is off by | Error bar on average |
|:--|--:|--:|--:|--:|
| The kernel that we meant | — | 0 | 0 | 4.3 DU |
| Nyström | 61 | 6,234 | 15.0 DU | 1.1 DU |
| Nyström | 211 | 645 | 5.9 DU | 2.1 DU |
| Nyström | 433 | 119 | 2.5 DU | 2.9 DU |
| Nyström | 847 | 16 | 1.1 DU | 3.6 DU |
| FITC | 61 | 2,749 | 15.2 DU | 2.3 DU |
| FITC | 433 | 100 | 2.5 DU | 3.2 DU |
| KISS-GP, every 400 km | 961 | 143 | 2.6 DU | 3.0 DU |
| KISS-GP, every 200 km | 3,025 | 5 | 0.7 DU | 3.6 DU |

The error bars here are the ones of the simpler prior itself, without [Eq. %s](#gp-lowrank-eq-back).

**How many places do we need?** Look at the distance between them. With 433 places it is 464 km, a bit less than a third of $\ell$, and the forgotten part is 5 DU, half of the noise. This is about where the map becomes good. So as a rule of thumb: start with a third of a lengthscale, and go on until the forgotten part disappears in the noise. For an area $S$ this makes

$$
M \approx \frac{2}{\sqrt{3}} \frac{S}{(\ell / 3)^2} \approx 10 \, \frac{S}{\ell^2}
$$ (gp-lowrank-eq-count)

There is no $N$ in this. It is the **field** that decides how many places we need. For ozone with $\ell = 1{,}600$ km and 75 million km² we get about 300. For ocean eddies with $\ell = 100$ km on the same area we get 75,000, and low rank is the wrong idea.

**But careful with 4.9 million readings.** The rule compares the forgotten part with the noise of **one** reading. If a thousand readings look at the same 100 km, then together they see through the noise, and they notice details that the places can't follow. The lost nats grow with $N$ if we keep $M$ fixed. On the whole day, the score with a grid point every 200 km is 330,000 nats better than with 433 places. This sounds like a lot of real detail. The next step shows that most of it is something else.

:::{dropdown} Code: the nats lost

```python
# KL(p ‖ p̃) = ½ (tr(Ã⁻¹ A) − N + log|Ã| − log|A|)
# (N, N), (N, N) → ()
def nats_lost(A, A_simple):
    L, L_simple = jnp.linalg.cholesky(A), jnp.linalg.cholesky(A_simple)
    ratio = jax.scipy.linalg.solve_triangular(L_simple, L, lower=True)
    logdets = jnp.log(jnp.diag(L_simple)).sum() - jnp.log(jnp.diag(L)).sum()
    return 0.5 * ((ratio**2).sum() - len(A)) + logdets


eye = noise**2 * jnp.eye(len(X))
exact = kernel(X, X) + eye
print(nats_lost(exact, U @ U.T + eye), nats_lost(exact, K.as_matrix() + eye))
```

This prints 118.6 nats for Nyström with the 433 places from above, and 5.2 for KISS-GP.
:::

(gp-lowrank-step-7)=
### Step 7: What is one reading worth?

Repairs [A2](#gp-lowrank-a2).

Until now, every pixel had its own error. Then a thousand pixels in the same place are a thousand opinions, and their mean is known to $10 / \sqrt{1000} = 0.3$ DU. Is this true? We can test it, because close to the pole one orbit sees again what the last one saw 100 minutes before. In the difference of the two, the ozone field drops out and only the errors are left:

::::{figure}
:label: fig-gp-lowrank-shared

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "shared",
  "alt": "On the left a map of the difference between two orbits that follow each other, with large patches of orange and blue. On the right the correlation of the difference with itself. It falls slowly with the distance and reaches 0.37 at 551 km"
}
:::

Real readings, in cells of 100 km. If the errors were independent, then the map would show nothing but fine grain, and the correlation would drop to zero at once.
::::

The two orbits differ by 7.6 DU on average, and in patches that are hundreds of kilometres wide. This is not a surprise if we think of what is in there. The wind moves the hole, the satellite looks from another angle, and all pixels of an orbit see the same moment. At 551 km the correlation has fallen to $1/e$. So the thousand pixels are not a thousand opinions. They are more like one opinion that was written down a thousand times.

In data assimilation people have the same problem with satellite data, and there they thin the readings or inflate their errors. We do the second one:

:::{prf:assumption} One error per group
:label: gp-lowrank-a4
:enumerator: A4

We cut the map into squares of 550 km. All pixels of the same orbit in the same square are a group, and they count as **one** reading together. If the group of reading $n$ has $N_g$ members, then

$$
\sigma_n^2 = N_g \, \sigma_\varepsilon^2
$$ (gp-lowrank-eq-group)
:::

:::{aside}
**A4 breaks** at the borders of the squares, and because the differences are still a bit related at 1,000 km. The side of the square is a choice, and [below](#gp-lowrank-solved) we try others.
:::

**Numbers check.** The mean of $N_g$ independent readings, each with the variance $N_g \, \sigma_\varepsilon^2$, has the variance $N_g \, \sigma_\varepsilon^2 / N_g = \sigma_\varepsilon^2$. So a group is known to 10 DU, no matter if it has ten pixels or ten thousand ✓.

This changes nothing in the algorithm. Every reading has its own noise already, as in [FITC](#gp-lowrank-step-4), and we only put another number on the diagonal. But it changes the answer a lot. Our 4,905,147 pixels are now 809 groups.

:::{dropdown} Code: count the neighbours of the same orbit

`weight` goes into `summarise_grid` from [Step 5](#gp-lowrank-step-5), in place of the constant one. For the score, $N \log \sigma_\varepsilon^2$ and $\vect{y}^\top \vect{y} / \sigma_\varepsilon^2$ become sums over the single variances.

```python
def crowd(x, orbit, side=550.0):
    """How many readings of its orbit share a square of `side` km with each reading."""
    column, row = (np.floor(x / side).astype(int) + 100).T
    square = (orbit * 200 + row) * 200 + column
    return np.bincount(square)[square]


# σ_n² = σ_ε² × the number of readings in the group
weight = 1 / (noise**2 * crowd(where, orbit))
```
:::

(gp-lowrank-solved)=
### Running example: The hole, with an error bar

**Where the settings come from.** We fit them with the exact GP on 4,000 random readings, and we do this for eight different draws. 4,000 readings on this map are about 140 km apart, so they share less of their error than neighbouring pixels do (but not nothing, as we saw in [Step 7](#gp-lowrank-step-7)). In the table is the mean of the eight, and how much they differ.

| Setting | Symbol | First guess | Fitted | Unit |
|:--|:--|--:|--:|:--|
| Size | $\sigma_f$ | 80 | 80 ± 2 | DU |
| Reach | $\ell$ | 1,600 | 1,647 ± 95 | km |
| Noise, with the small detail | $\sigma_\varepsilon$ | 10 | 9.9 ± 0.5 | DU |

Then we take all readings and a grid point every 200 km. For the size of the hole we draw 400 maps from the posterior, and count in each of them the area below 220 DU.

::::{figure}
:label: fig-gp-lowrank-result

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "The ozone on 1 October 2024 with the hole over Antarctica, reaching towards South America, and the error bar of the map. Below, the size of the hole in 400 possible maps. With shared errors they go from 19.7 to 20.5 million square kilometres. If every pixel has its own error, they are all within a tiny range around 20.3"
}
:::

The ozone on 1 October 2024 from all 4.9 million readings, and the size of the hole. Switch between the two ways to treat the errors: the maps look almost the same, and the error bars don't.
::::

| Area below 220 DU, in million km² | Every pixel its own error | Shared errors |
|:--|--:|--:|
| Nyström, 433 places | 20.331 ± 0.004 | 20.13 ± 0.12 |
| KISS-GP, every 200 km | 20.316 ± 0.005 | **20.10 ± 0.13** |
| KISS-GP, every 100 km | 20.330 ± 0.008 | 20.11 ± 0.12 |

**What do these numbers say?** The hole had 20.1 million km², and 95 % of the maps are between 19.85 and 20.36. If we just count cells we get 20.2, which is inside. This is about as large as Russia and Argentina together.

Now look at the column with the independent errors. It claims to know the area to 5,000 km², which is a quarter of Slovenia. But then the first two rows are three error bars apart, with the same readings and the same settings. So at least one of them is wrong, and it is very sure about it. With shared errors the three priors agree. The same thing happens with the score. The 330,000 nats between 433 places and the finer grid shrink to 30. So most of this "detail" was orbits that disagree with each other, and the finer grid was better at drawing the seams.

How much do our choices matter? With squares of 100, 250 and 1,000 km instead of 550, the area is 20.27 ± 0.04, 20.22 ± 0.07 and 20.08 ± 0.19. With the settings of each of the eight draws it stays between 20.10 and 20.17. So the best guess is quite stable, and the error bar depends on what we believe about the errors.

One thing is not in this error bar. The first and the last orbit look at the same region 22 hours apart, and there they differ by 57 DU. The hole had moved. So our map is an average over the day, and nobody saw it like this at any moment. To do better we need time in the model, as in [4.3](#gp-spacetime).

(gp-lowrank-test)=
### Running example: Hide whole orbits

If we hid single pixels, their neighbours would give the answer away. So we hide a complete orbit, predict it from the other 13, and do this for each orbit in turn. We only count the places that no other orbit has seen, which are 10 % of the pixels. For the low rank priors this is almost free: we leave out the sums of the hidden orbit, and solve again. We also measure the side of the squares again without the hidden orbit, and it stays between 500 and 600 km.

| Model | Error on hidden orbits | Inside two error bars |
|:--|--:|--:|
| Only the mean of each latitude | 48.7 DU | — |
| Rings and three waves, shared errors | 22.0 DU | 65 % |
| Every thousandth reading, exact GP | 12.9 DU | 97 % |
| Nyström, all readings, every pixel its own error | 18.2 DU | 79 % |
| KISS-GP, all readings, every pixel its own error | 14.9 DU | 90 % |
| Nyström, all readings, shared errors | **11.0 DU** | 98 % |
| KISS-GP, all readings, shared errors | **11.1 DU** | 99 % |

::::{figure}
:label: fig-gp-lowrank-hidden

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The error on each of the 14 hidden orbits for four ways. The mean of the latitude is far worse for most orbits. With all readings and shared errors the error is between 4 and 19 DU, and for most orbits it is lower than with independent errors"
}
:::

The typical error on each hidden orbit.
::::

This is the table that we were most curious about, and it has a warning in it.

- **All the readings can be worse than a few of them.** With independent errors, the 4.9 million pixels lose against 4,900 of them (14.9 and 18.2 against 12.9 DU). The model believes every single orbit so much that it bends the map to fit the seams between them, and the hidden orbit is right next to such a seam. Who takes every thousandth reading is mostly protected from this, without knowing it.
- **With shared errors, all the readings are probably better.** The gain over every thousandth reading is 1.7 DU (0.0 to 3.3, if we draw the 14 orbits again), so 14 orbits are just not enough to be sure. This is not much for a thousand times more data. A field this smooth is almost known from 4,900 readings.
- **Between Nyström and the grid there is no difference here.** The ozone is smooth, so 433 places are enough. The grid is only faster.
- **50 patterns are not enough,** and the model doesn't know it. Only 65 % of the readings are inside its error bars. This is the whisper from the beginning, that no loudspeaker carries.
- **Our error bars are now a bit too wide,** with 98 to 99 % inside where we want 95 %.

So for this day, the exact GP on a small random subset is a good and honest choice, and it takes two minutes to write. The low rank prior probably wins by a little, and only if we think about the errors first. We expect that it is worth more when the field has more detail than 5,000 readings can hold.

(gp-lowrank-cost)=
## What it costs

| | Memory | Work |
|:--|:--|:--|
| The exact GP | $N^2$ | $N^3 / 3$ |
| Low rank, $\mat{U}$ stored | $N M$ | $N M^2$ |
| Low rank, block by block | $M^2$, and one block | $N M^2$ |
| KISS-GP, added up on the grid | $G^2$, and one block | $16^2 N$, and a few times $G^3$ |
| KISS-GP, one product for a solver | $16 N + G$ | $64 N$, and two FFTs of $4 G$ points |

::::{figure}
:label: fig-gp-lowrank-cost

:::{anywidget} figures/lowrank.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Memory and work against the number of readings, on logarithmic scales. The exact table passes 16 GB at 45,000 readings and needs 192 TB for one day. The low rank prior added block by block stays below 1 GB at every size. The work of the exact GP grows with the cube of the readings, the other two in proportion to them"
}
:::

Counted, not timed, with about 50 operations for one entry of the kernel. KISS-GP is the version that is added up on the grid.
::::

The memory of the block version doesn't depend on $N$ at all. We could add tomorrow's orbits to the same $\mat{B}$, and it would not get any larger.

| For the whole day | Places | Time | Memory |
|:--|--:|--:|--:|
| Nyström, map, error bars and score | 433 | 63 s | 1.8 GB |
| KISS-GP, the same three | 3,025 | 18 s | 1.6 GB |

This is the code of this page on four cores, and it includes the time to compile. Half a gigabyte of the memory is the readings themselves.

(gp-lowrank-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-lowrank-a1), one kernel everywhere | the edge of the hole is sharper than the rest | misses along the edge | a second, shorter kernel |
| [A2](#gp-lowrank-a2), independent errors | neighbours share the small detail | error bars that are far too small, and a map that is pulled around by single orbits | let a group count as one reading ([Step 7](#gp-lowrank-step-7)), or model the detail ([9.7](#gp-fullscale)) |
| [A4](#gp-lowrank-a4), one error per group | the shared error has no sharp edges, and the last orbit comes 22 hours after the first | bars that depend on the size of the group | a field in space and time ([4.3](#gp-spacetime)) |
| [A3](#gp-lowrank-a3), the places know everything | the places are too far apart | a map that is too smooth **and** too certain | more places, a grid, or [Eq. %s](#gp-lowrank-eq-back) for the error bars |

(gp-lowrank-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings | the exact GP, [chapter 3](#gp-ch3) |
| You can write down the patterns (tides, seasons, planetary waves) | [Step 1](#gp-lowrank-step-1), and nothing is approximated |
| A smooth field, with $10 \, S / \ell^2$ below a few thousand | **Nyström**, [Step 3](#gp-lowrank-step-3) |
| The same, with millions of readings in one or two dimensions, and a stationary kernel | **KISS-GP** added up on the grid, [Step 5](#gp-lowrank-step-5) |
| More detail, so that the grid has many thousand points | KISS-GP with a solver, and a good preconditioner from [8.1](#gp-cg) |
| Short and rough: eddies, fronts, filaments | [neighbours](#gp-vecchia) or a [mesh](#gp-spde) |
| Both at once, broad and rough | [9.7](#gp-fullscale) |
| You want to keep the prior, and a bound that tells you how good it is | [chapter 10](#gp-ch10) |

(gp-lowrank-chapter)=
## The rest of the chapter

Each of the four forms has its own way to be simpler. What changes is the number that you turn:

| Page | The prior is simpler because it has | The number to turn |
|:--|:--|:--|
| **9.1, this page** | fewer patterns | the places $M$, or the grid $G$ |
| [9.2](#gp-spde) | a mesh instead of a continuous sea | the size of the triangles |
| [9.3](#gp-vecchia) | fewer neighbours | the neighbours $m$ |
| [9.4](#gp-features) | fewer frequencies | the features $F$ or $J$ |
| [9.5](#gp-harmonics) | a shorter memory | the harmonics $J$ |
| [9.6](#gp-local) | many small maps instead of one | the size of a window |
| [9.7](#gp-fullscale) | few patterns, and few neighbours for the rest | $M$ and $m$ |

(gp-lowrank-reference)=
## Words and symbols

:::{glossary}
Low rank
: A matrix with fewer patterns than rows. It is a product of a tall and a wide table.

Inducing places
: A few places through which the simpler prior sees everything else.

KISS-GP
: A kernel on a fine grid, interpolated to the readings.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$, $G$ | readings, places (or patterns), grid points | — | — |
| $\vect{y}$ | readings around their mean | $\mathbb{R}^{N}$ | DU |
| $\vect{x}_n$, $\mat{X}$ | place of a reading, all places | $\mathbb{R}^{2}$, $\mathbb{R}^{N \times 2}$ | km |
| $k$, $\tilde{k}$ | the kernel that we mean, the simpler one | — | DU² |
| $\mat{K}_{XX}$, $\tilde{\mat{K}}_{XX}$ | their tables between all readings | $\mathbb{R}^{N \times N}$ | DU² |
| $\mat{A}$, $\tilde{\mat{A}}$ | the same with the noise | $\mathbb{R}^{N \times N}$ | DU² |
| $\mat{U}$, $\vect{u}_*$ | patterns at the readings, and at a new place | $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M}$ | DU |
| $\phi_j$, $\vect{w}$ | a pattern, and how much of each we have | —, $\mathbb{R}^{M}$ | — |
| $\mat{B}$ | precision of the weights | $\mathbb{R}^{M \times M}$ | — |
| $\mat{Z}$, $\mat{K}_{ZZ}$, $\mat{L}_{ZZ}$ | inducing places, their covariance and its factor | $\mathbb{R}^{M \times 2}$, $\mathbb{R}^{M \times M}$ | km, DU², DU |
| $\mat{Q}_{XX}$ | Nyström approximation of $\mat{K}_{XX}$ | $\mathbb{R}^{N \times N}$ | DU² |
| $\mat{W}$ | interpolation weights, 16 per row | $\mathbb{R}^{N \times G}$ | — |
| $N_g$ | readings in the group of a reading | — | — |
| $\tilde{\mu}_*$, $\tilde{v}_*$ | best guess and variance of the simpler prior | $\mathbb{R}$ | DU, DU² |
| $\sigma_f$, $\ell$, $\sigma_\varepsilon$ | settings $\gvect{\theta}$ | $\mathbb{R}^{3}$ | DU, km, DU |
| $S$ | area of the map | $\mathbb{R}$ | km² |
:::

The review of @quinonero2005 puts most of the older methods with inducing places into one frame, and it is still the best place to see which one makes which assumption.
