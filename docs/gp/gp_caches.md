---
title: "8.3 · Predicting: caches and stochastic variances"
subtitle: "Gaussian processes · products instead of factors"
short_title: "8.3 Prediction caches"
description: "1,440 floats measure the salt in the deep Pacific, and some of their sensors drift. To find them we need a prediction and an error bar at a lot of places. What to compute once and keep, how good an error bar from a cache is, and why random estimates of a variance can fail badly."
label: "gp-caches"
date: "2026-12-25"
keywords: ["Gaussian processes", "prediction cache", "LOVE", "Lanczos", "predictive variance", "stochastic probes", "leave-one-out", "Argo", "salinity", "gaussx"]
---

+++ {"part": "abstract"}

With conjugate gradients we solve one system of equations, and we get the best guess everywhere. The error bars are a different story, because every place needs a solve of its own. In this tutorial we look at what we can compute once and keep. A few hundred products with the covariance give a small table that turns out error bars for any place, always a bit too large and never too small. Random probes are the other way, and here we have to be careful: one version of them is useless for our problem, and another one works very well. We use all of this to look for floats in the Pacific that send the wrong salinity, and we compare our alarm with what the experts found later.

+++

(gp-caches-problem)=
## The problem

In [8.1](#gp-cg) we gave up on factoring the covariance of the readings, $\mat{A}$. We only multiplied with it, and after a few steps of conjugate gradients we had the weights $\vect{v} = \mat{A}^{-1} \vect{y}$. This gives the best guess at any place.

But nobody wants a best guess without an error bar. With a factor the error bars came almost for free, and now the factor is gone. If we do it naively, each error bar costs as much as the whole solve before. For a map with 200,000 places this means 200,000 solves.

So here is the question for this page: **what do we compute once, so that all later predictions are cheap?**

### Running example: Which float is wrong?

About 4,000 Argo floats drift through the ocean [@argo; @wong2020]. Every ten days each of them sinks to 2,000 m, measures temperature and salinity on the way up, and sends the profile home. Nobody ever visits them again. Over the years some of the salinity sensors start to drift, and then the float reports water that is a bit too salty.

In the deep ocean the water hardly changes, so this can be seen. If a float reports 34.63 and all floats around it say 34.59, then it is probably the float and not the ocean. An expert looks at each float, usually months later, and publishes a correction. We want an alarm on the day when the profile arrives. This is an old idea in oceanography [@gaillard2009], and it needs exactly what we are after: a prediction **with an error bar** at each new profile, from all the others.

We take one month, January 2020, in the Pacific, at a pressure of 1,500 dbar (which is at a depth of about 1,500 m). We use the salinity as it was sent, and we keep the correction of the experts for checking.

::::{figure}
:label: fig-gp-caches-data

:::{anywidget} figures/caches.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the Pacific with 1,440 dots, one for each float, coloured by salinity at 1,500 dbar: fresh in the north and in the far south, saltier near the equator. A second view colours each dot by the correction that an expert made later, and about a fifth of the dots are orange, too salty"
}
:::

The real floats. First look for dots that don't fit to their neighbours, and then see what the experts found.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings, one per profile | $N$ | 4,570 | — |
| Floats | | 1,440 | — |
| Readings per float, most often | | 3 | — |
| Mean of the readings | $m$ | 34.57 | — |
| Floats that an expert corrected or confirmed later | | 1,284 | — |
| Of these, too salty by more than 0.010 | | 234 | — |
| Floats that the expert threw away | | 87 | — |
| Places on a map of the box, every quarter of a degree | $M$ | 188,209 | — |

Salinity on the practical scale has no unit, and the differences that we look for are in the third digit. So from here on we count in steps of 0.001.

With $N = 4{,}570$ we could still factor $\mat{A}$ in half a second. We choose it like this on purpose, because then we can compare everything with the exact answer. What happens with more readings is in [Step 2](#gp-caches-step-2).

:::{dropdown} Code: download one month of Argo

```python
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import netCDF4
import numpy as np

BUCKET = "https://argo-gdac-sandbox.s3.amazonaws.com/pub/geo/pacific_ocean/2020/01/"
FOLDER = Path("argo")
FOLDER.mkdir(exist_ok=True)


# one file per day with all profiles of the Pacific, 424 MB in total
def download(day):
    path = FOLDER / f"202001{day:02d}_prof.nc"
    if not path.exists():
        urllib.request.urlretrieve(BUCKET + path.name, path)
    return path


# salinity at 1,500 dbar, between the readings above and below, in 10⁻³
def at_depth(pressure, salinity):
    use = np.isfinite(pressure + salinity) & (abs(pressure - 1500) < 200)
    p, s = pressure[use], salinity[use]
    order = np.argsort(p)
    inside = use.sum() > 1 and p.min() <= 1500 <= p.max()
    return 1000 * np.interp(1500, p[order], s[order]) if inside else np.nan


profiles = []
with ThreadPoolExecutor(8) as pool:
    paths = list(pool.map(download, range(1, 32)))
for path in paths:
    with netCDF4.Dataset(path) as file:

        def read(name):
            return np.ma.filled(file[name][:].astype(float), np.nan)

        names = netCDF4.chartostring(file["PLATFORM_NUMBER"][:]).astype(int)
        # what the float sent, and what was made of it later
        sent = map(at_depth, read("PRES"), read("PSAL"))
        judged = map(at_depth, read("PRES_ADJUSTED"), read("PSAL_ADJUSTED"))
        # only positions with a good flag
        good = np.ma.filled(file["POSITION_QC"][:], b"9") == b"1"
        where = read("LATITUDE"), read("LONGITUDE") % 360
        rows = np.stack([names, *where, list(sent), list(judged)], axis=1)
        profiles.append(rows[good])
profiles = np.concatenate(profiles)
```
:::

:::{dropdown} Code: choose the readings

```python
# degrees north and east → a point on the sphere, km
# → (n, 3)
def on_sphere(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    flat = np.cos(lat)
    return 6371.0 * np.stack(
        [flat * np.cos(lon), flat * np.sin(lon), np.sin(lat)], axis=-1
    )


name, lat, lon, sent, judged = profiles.T
sea_of_japan = (lat > 34) & (lat < 52) & (lon > 127) & (lon < 141.3)
box = (lat > -40) & (lat < 60) & (lon > 120) & (lon < 290) & ~sea_of_japan
use = box & (sent > 33_800) & (sent < 35_200)
name, lat, lon, sent, judged = profiles[use].T

# a coarse check first: within 0.1 of the median of the 20 nearest profiles of others
where = on_sphere(lat, lon)
near = where @ where.T
near[name[:, None] == name] = -np.inf
nearest = np.argpartition(-near, 20, axis=1)[:, :20]
use = abs(sent - np.median(sent[nearest], axis=1)) < 100
name, lat, lon, sent, judged, where = (
    a[use] for a in (name, lat, lon, sent, judged, where)
)
print(len(sent), len(np.unique(name)))  # 4570 profiles, 1440 floats
```

The coarse check takes out sensors that are completely broken. Each reading only has to be within 0.1 of its surroundings, which is ten times more than the drifts that we look for.
:::

(gp-caches-idea)=
## The idea

**ELI5: the tax office.** You ask the tax office how much you owe. The first time, somebody has to collect all your papers, and this takes weeks. If they then throw everything away, your next question takes weeks again. But if they keep a good summary in a thin folder, any clerk can answer the next question in a minute. The answer from the folder is not always as sharp as the one from the full archive. So a good clerk also tells you how far off it can be.

For us the archive is $\mat{A}$. For the best guess the folder is a single vector, and it loses nothing. For the error bars we have to choose what goes into it.

:::{prf:algorithm} Solve once, predict many times
:label: gp-caches-alg

**Input:** products with $\mat{A}$, the readings $\vect{y}$, a number of Lanczos steps $J$.

1. Solve $\mat{A} \vect{v} = \vect{y}$ and keep $\vect{v}$ ([Step 1](#gp-caches-step-1)).
2. Run $J$ Lanczos steps and keep $\mat{Q}_J$ and $\mat{T}_J$ ([Step 3](#gp-caches-step-3)).
3. For each new place, compute $\vect{k}_*$ and from it the best guess and the error bar. No solve is needed.
4. At a few places, solve exactly and check by how much the error bar is too large ([Step 4](#gp-caches-step-4)). If it is too much, go back to 2 with more steps.

**Output:** predictions with error bars that are never too small. If the settings or the readings change, start again.
:::

(gp-caches-model)=
## The model

:::{prf:assumption} The salinity is a stationary Gaussian process
:label: gp-caches-a1
:enumerator: A1

Let's assume that the salinity at place $\vect{x}$ is a mean plus a random part $f$:

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{3} \frac{r}{\ell} \right) \exp\left( -\sqrt{3} \frac{r}{\ell} \right)
$$ (gp-caches-eq-kernel)

where $r$ is the distance between the two places in km, $\sigma_f$ the typical size of the differences and $\ell$ their reach. We measure $r$ straight through the Earth, which keeps the kernel valid on a sphere. We also ignore that a month has 31 days.
:::

:::{aside}
**A1 breaks** at the edge of the Southern Ocean, where the water masses change over a short distance. In the tropics the deep salinity varies by a few times less than there, and one $\sigma_f$ can't be right for both.
:::

:::{prf:assumption} Each float has an offset, and each reading its noise
:label: gp-caches-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + b_{i(n)} + \varepsilon_n
$$

$$
b_i \sim \mathcal{N}(0, \sigma_b^2), \quad \varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-caches-eq-reading)

where $i(n)$ is the float that sent the reading $n$. The offset $b_i$ is the same in all readings of a float, because a sensor that drifts is wrong in the same way each time. The noise contains the rest, for example eddies and internal waves that are too small for our kernel.
:::

:::{aside}
**A2 breaks** because most sensors are fine and have no offset at all, and the ones that drift are nearly always too salty. A Gaussian around zero knows neither.
:::

So the covariance of the readings has one more part than before:

$$
\mat{A} = \mat{K}_{XX} + \sigma_b^2 \mat{Z} \mat{Z}^\top + \sigma_\varepsilon^2 \mat{I} \in \mathbb{R}^{N \times N}
$$ (gp-caches-eq-a)

where $[\mat{Z} \mat{Z}^\top]_{nn'}$ is one if both readings come from the same float, and zero if not. For all that follows, this changes nothing: we can still multiply with $\mat{A}$, and it has no eigenvalue below $\sigma_\varepsilon^2$.

We fit the four settings to the readings of January 2020 with the marginal likelihood, and nobody's corrections are used for this. We get $\sigma_f = 33.2$, $\ell = 797$ km, $\sigma_\varepsilon = 4.3$ and $\sigma_b = 17.0$.

:::{admonition} What happens without the offset?
:class: tip dropdown

Then the model has to explain a wrong sensor with the ocean. The best reach drops from 797 to 250 km, because a small salty patch around each drifting float is the only way out. The floats around it are then too far away to say anything against it. The log-likelihood is lower by 1,522, and we find fewer of the bad floats ([below](#gp-caches-test)). This is a good example of why you should look at the fitted settings, and not only at the predictions.
:::

(gp-caches-step-1)=
### Step 1: The best guess needs one solve

Uses [A1](#gp-caches-a1) and [A2](#gp-caches-a2).

At a new place $\vect{x}_*$ the posterior has the mean and the variance

$$
\mu_* = \vect{k}_*^\top \mat{A}^{-1} \vect{y}
$$

$$
\sigma_*^2 = k(\vect{x}_*, \vect{x}_*) - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*
$$ (gp-caches-eq-posterior)

where $\vect{k}_* \in \mathbb{R}^{N}$ holds the covariances between the new place and the readings. Look at where the new place appears. In the mean, it only appears on the left. All the rest, $\vect{v} = \mat{A}^{-1} \vect{y}$, doesn't know where we want to predict. So we solve for it once, we keep it, and each new best guess is a single dot product:

$$
\mu_* = \vect{k}_*^\top \vect{v}
$$ (gp-caches-eq-mean)

This is the first cache, and it is exact (up to the tolerance of [8.1](#gp-cg-step-3)). It has 4,570 numbers and works for any place on Earth.

In the variance, the new place is on **both** sides. There is nothing that we can solve for in advance, because the right-hand side is $\vect{k}_*$ itself. On the other hand, there are no readings $\vect{y}$ in it: the error bars only depend on where the floats are, and not on what they say.

:::{dropdown} Code: the first cache

```python
import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx

jax.config.update("jax_enable_x64", True)

# the fitted settings: size, noise and offset in 10⁻³, reach in km
size, reach, noise, offset = 33.2, 797.0, 4.26, 17.0
psd = lx.positive_semidefinite_tag
# today (kernellib)
kernel = kl.Matern(variance=size**2, lengthscale=reach, nu=1.5)
X = jnp.asarray(where)
mean = sent.mean()
# (N,)
y = jnp.asarray(sent - mean)

# A = K_XX + σ_b² Z Zᵀ + σ_ε² I, where Z Zᵀ is 1 for two readings of the same float
# (N, N)
same = jnp.asarray(name[:, None] == name)
K = lx.MatrixLinearOperator(kernel(X, X) + offset**2 * same, psd)
A = lx.MatrixLinearOperator(K.matrix + noise**2 * jnp.eye(len(y)), psd)
# today (gaussx)
# P ≈ A, built once, see 8.1
ready = gl.PartialCholeskyPreconditioner.from_operator(K, rank=400, shift=noise**2)
solver = gl.PreconditionedCGSolver(preconditioner=ready, rtol=1e-8, atol=1e-8)
# today (gaussx-infer)
# v = A⁻¹ y, the slow part, only once
cache = gi.build_prediction_cache(A, y, solver=solver)


# user
# μ_* = K_*X v, for any places at any time
# (M, 3) → (M,)
@jax.jit
def best_guess(places):
    return mean + gi.predict_mean(cache, kernel(places, X))


# one place, 20° N 180° E
print(best_guess(jnp.asarray(on_sphere(np.array([20.0]), np.array([180.0])))))
```
:::

(gp-caches-step-2)=
### Step 2: What could we keep for the error bars?

Uses [Eq. %s](#gp-caches-eq-posterior).

Here are four answers. The first two are the extremes, and the other two are what this page is about:

| We keep | Numbers in memory | Work for each error bar | Error bar is |
|:--|--:|--:|:--|
| The Cholesky factor of $\mat{A}$ | $N^2$ | $N^2 / 2$ | exact |
| Nothing, and solve each time | — | one solve, about 60 products with $\mat{A}$ | exact, up to the tolerance |
| $J$ Lanczos steps ([Step 3](#gp-caches-step-3)) | $J N$ | $J N$ | a bit too large |
| $S$ random misses ([Step 5](#gp-caches-step-5)) | $S N$ | $S N$ | random, off by a few percent |

Which one is the best depends on two numbers, how many readings we have and how many error bars we want. We can simply count the multiplications:

::::{figure}
:label: fig-gp-caches-cost

:::{anywidget} figures/caches.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Number of multiplications against the number of error bars, both on logarithmic axes, for four ways. Each curve is flat at first, where the work that is done once dominates, and then rises. A new solve for each place starts lowest and becomes the most expensive very soon"
}
:::

Counted, not timed, with $J = 400$, $S = 100$ and 60 products per solve. Move the readings up to a million, and see what happens to the factor.
::::

Every curve is flat at first and then goes up. The flat part is what we pay once. So a cache is a bad idea if you want ten error bars, and a very good one if you want a map every day.

:::{admonition} The factor is not the enemy
:class: tip dropdown

For our 4,570 readings the factor takes less than a second and 167 MB, and everything after it is exact. If it fits, use it. `build_prediction_cache` does this by itself when it gets a dense covariance and no iterative solver, and `predict_variance` then uses the factor again. The rest of this page is for the case where the factor doesn't fit. At 100,000 readings it has 80 GB.
:::

(gp-caches-step-3)=
### Step 3: Keep the Lanczos steps

Uses [Eq. %s](#gp-caches-eq-posterior).

In [8.1](#gp-cg-step-5) we already met the {term}`Lanczos steps <Lanczos steps>`. We start from the readings, $\vect{q}_1 = \vect{y} / \Vert \vect{y} \Vert$, multiply with $\mat{A}$ again and again, and make each new vector orthogonal to the ones before. After $J$ steps we have

$$
\mat{Q}_J^\top \mat{A} \mat{Q}_J = \mat{T}_J
$$ (gp-caches-eq-lanczos)

where $\mat{Q}_J \in \mathbb{R}^{N \times J}$ has orthonormal columns and $\mat{T}_J \in \mathbb{R}^{J \times J}$ has only three diagonals. In 8.1 we used them for the score, and then we threw them away. The idea of LOVE [@pleiss2018] is to keep them (the name is short for Lanczos variance estimates). If we replace the inverse by the one in this small space,

$$
\mat{A}^{-1} \approx \mat{Q}_J \mat{T}_J^{-1} \mat{Q}_J^\top
$$ (gp-caches-eq-inverse)

then the error bar only needs $J$ dot products and a small solve:

$$
\sigma_{*,J}^2 = k(\vect{x}_*, \vect{x}_*) - \vect{k}_*^\top \mat{Q}_J \mat{T}_J^{-1} \mat{Q}_J^\top \vect{k}_*
$$ (gp-caches-eq-love)

What did we lose? There is a nice way to see this. The part of the variance that the readings explain is the solution of a maximization:

$$
\vect{k}_*^\top \mat{A}^{-1} \vect{k}_* = \max_{\vect{w} \in \mathbb{R}^N} \left( 2 \vect{w}^\top \vect{k}_* - \vect{w}^\top \mat{A} \vect{w} \right)
$$ (gp-caches-eq-max)

(set the derivative to zero, and you get $\vect{w} = \mat{A}^{-1} \vect{k}_*$, which are the weights for this place). If we only allow weights of the form $\vect{w} = \mat{Q}_J \vect{c}$, then the same calculation gives $\vect{k}_*^\top \mat{Q}_J \mat{T}_J^{-1} \mat{Q}_J^\top \vect{k}_*$. But a maximum over fewer choices can never be larger. So we always explain too little:

:::{important} A cached error bar is never too small
$$
\sigma_{*,J}^2 \geq \sigma_{*,J+1}^2 \geq \dots \geq \sigma_*^2
$$ (gp-caches-eq-above)

With each step the error bar gets smaller, until it arrives at the exact one from above.
:::

For our alarm, this is a good property to have. If the cache is too coarse, then we overlook a few bad floats, but we never blame a good one because of the shortcut.

::::{figure}
:label: fig-gp-caches-steps

:::{anywidget} figures/caches.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "A map of the Pacific coloured by the size of the error bar after a chosen number of Lanczos steps, and below it a curve for one marked place: the error bar falls from 32 to about 11 between 10 and 1,000 steps, and gets close to a dashed line, the exact one"
}
:::

Drag the steps from left to right, and tap the map to choose a place. White is shallower than 1,500 m or outside of our box. After few steps the whole ocean looks unknown. Then switch to the third view: the error bars that are too large the longest are in a few regions, like the one east of Japan.
::::

| Lanczos steps $J$ | 100 | 200 | 400 | 600 | 1,000 |
|:--|--:|--:|--:|--:|--:|
| Error bar, times too large, typical place | 1.86 | 1.42 | 1.18 | 1.12 | 1.06 |

This is slower than for the mean. There, 63 prepared steps bring the residual down to $10^{-4}$. There are two reasons. First, the cache has to work for **all** places at once, and not only for one right-hand side. So $J$ has to be about as large as the number of patterns that stand out from the noise, and this number depends mostly on the kernel and the noise, and grows only slowly with $N$. And second, between many floats the readings explain nearly everything: of the 1,100 that we start with, only about 96 are left. If we miss 4 % of the explained part, then the variance is already 40 % too large. This is what happens at $J = 400$.

:::{dropdown} Code: the second cache

```python
# today (gaussx-infer)
# A⁻¹ ≈ Q_J T_J⁻¹ Q_Jᵀ, from J = 400 products with A
love = gi.love_cache(A, lanczos_order=400, initial_vector=y)


# user
# σ_*² = k(x_*, x_*) − ‖T_J^(−½) Q_Jᵀ k_*‖²
# (M, 3) → (M,)
@jax.jit
def error_bar(places):
    explained = jax.vmap(gi.love_variance, (None, 0))(love, kernel(places, X))
    return jnp.sqrt(size**2 - explained)


# user
# the most by which σ_*² can be too large, ‖r_*‖² / σ_ε²
# (M, 3) → (M,)
@jax.jit
def at_most(places):
    bound = jax.vmap(gi.love_variance_error_bound, (None, None, 0, None))
    return bound(love, A, kernel(places, X), noise**2)
```
:::

(gp-caches-step-4)=
### Step 4: How much too large is it?

Uses [Eq. %s](#gp-caches-eq-love).

In the figure we know the exact error bar, because our problem is small. In real life we don't. But we can compute how well the cached weights solve the equations for this place. Their residual is

$$
\vect{r}_* = \vect{k}_* - \mat{A} \mat{Q}_J \mat{T}_J^{-1} \mat{Q}_J^\top \vect{k}_*
$$ (gp-caches-eq-residual)

and if we put this into [Eq. %s](#gp-caches-eq-max), then the difference between the cached and the exact variance is

$$
\sigma_{*,J}^2 - \sigma_*^2 = \vect{r}_*^\top \mat{A}^{-1} \vect{r}_*
$$ (gp-caches-eq-gap)

We can't compute this either, because of the $\mat{A}^{-1}$. But no eigenvalue of $\mat{A}$ is below $\sigma_\varepsilon^2$, since it is a covariance plus noise. This gives us a guarantee:

$$
0 \leq \sigma_{*,J}^2 - \sigma_*^2 \leq \frac{\Vert \vect{r}_* \Vert^2}{\sigma_\varepsilon^2}
$$ (gp-caches-eq-bound)

Is this useful? For our floats, not really. At $J = 400$ the variance is typically too large by 40, and the guarantee says it is at most 2,458, which is more than the variance of the prior. The reason is that the noise of a single reading is so small. The smallest eigenvalue is $\sigma_\varepsilon^2 = 18$, but the residual mostly lies in directions where $\mat{A}$ is much larger. With more noise, or many more steps, the guarantee gets better: at $J = 1{,}000$ it is down to 190.

So let's do the simple thing. We choose twenty places, spread over the map and including the ones with the most floats, and there we solve [Eq. %s](#gp-caches-eq-posterior) with conjugate gradients. One place takes 23 steps to get to $10^{-4}$, so all of them together cost about as much as the cache. Then we compare, and we know what our $J$ is worth.

(gp-caches-step-5)=
### Step 5: Or let random numbers do it

Uses [Eq. %s](#gp-caches-eq-posterior).

In [8.1](#gp-cg-step-5) we got the log-determinant from a few random vectors. Can we do the same for the variances? For a whole map with the places $\mat{X}_*$ we need the diagonal of $\mat{B} = \mat{K}_{*X} \mat{A}^{-1} \mat{K}_{X*} \in \mathbb{R}^{M \times M}$. There is a classic estimator for the diagonal of a matrix that we can only multiply with [@bekas2007]:

$$
\op{diag}(\mat{B}) \approx \frac{1}{S} \sum_{s=1}^{S} \vect{z}_s \odot \mat{B} \vect{z}_s
$$ (gp-caches-eq-signs)

where each entry of $\vect{z}_s \in \{-1, 1\}^M$ is a random sign. It is correct on average, each probe costs one solve, and it gives us all $M$ places at once.

But is it any good? The sum in row $m$ also contains all the other entries of this row, with random signs. On average they cancel, but in a single estimate they don't. The error of the estimate is

$$
\operatorname{Var}\left[ \widehat{B}_{mm} \right] = \frac{1}{S} \sum_{m' \neq m} B_{mm'}^2
$$ (gp-caches-eq-signs-error)

and for a smooth field the neighbours have nearly the same $B$ as the diagonal. So the error is not a small part of $B_{mm}$, it can even be larger. And then we subtract the result from $k(\vect{x}_*, \vect{x}_*)$, to find a small number between two large ones:

::::{figure}
:label: fig-gp-caches-probes

:::{anywidget} figures/caches.mjs
:css: figures/start.css

{
  "figure": "probes",
  "alt": "The error bar along a line from south to north. The estimates from random signs scatter wildly around the exact dashed curve, and at many places the variance is negative. The estimates from the spread of the misses follow the exact curve closely"
}
:::

Both ways use the same number of solves. Start with the random signs, and go up to 1,000. Then switch to the misses, and go down to 10.
::::

This is what happens when you look for the weight of the captain by weighing the ship with and without the captain on board.

There is a better way, and we know it from [7.2](#gp-matheron-step-3). Let's draw a pretend ocean $\vect{f}_0$ from the prior, send the floats through it, and let them measure $\vect{y}_0$, with offsets and noise. From these readings we compute the best guess, and see by how much it misses the pretend ocean that we know:

$$
\vect{d}_s = \vect{f}_0 - \mat{K}_{*X} \mat{A}^{-1} \vect{y}_0
$$ (gp-caches-eq-miss)

There we showed that this miss has the mean zero and exactly the covariance of the posterior. So its spread **is** the error bar, and we don't subtract anything at the end:

$$
\sigma_*^2 \approx \frac{1}{S} \sum_{s=1}^{S} d_{s,*}^2
$$ (gp-caches-eq-spread)

The error of this is easy to remember. An error bar from $S$ misses is off by about $1 / \sqrt{2 S}$ of itself, for any kernel, any noise and any place. With $S = 100$ this is 7 %.

| Typical error of the variance (0.001²), where the variance itself is typically 96 | 10 solves | 100 solves | 1,000 solves |
|:--|--:|--:|--:|
| Random signs, [Eq. %s](#gp-caches-eq-signs) | 1,845 | 564 | 183 |
| Random draws for the explained part, then subtract [@gyger2024] | 481 | 160 | 42 |
| Spread of the misses, [Eq. %s](#gp-caches-eq-spread) | 54 | 19 | 6 |

The misses are also a cache. Each one is a pretend ocean plus one vector of weights, $\mat{A}^{-1} \vect{y}_{0,s}$. If we can evaluate the pretend ocean anywhere, as in [8.2](#gp-pathwise), then we can keep these $S$ vectors and get an error bar for any place later on.

:::{admonition} When are random signs the right choice?
:class: tip dropdown

When the entries next to the diagonal are small. This is the case when the places on the map are far from each other compared with the reach, or when the readings explain little, so that nothing cancels. The method only needs products with $\mat{K}_{*X}$ and solves with $\mat{A}$, and no draw from the prior. So it also works where drawing is hard.
:::

:::{dropdown} Code: random signs and misses

```python
# every 2 degrees, as a small example
# (M, 3)
grid = np.meshgrid(np.arange(-39, 60, 2.0), np.arange(121, 290, 2.0), indexing="ij")
grid = jnp.asarray(on_sphere(*grid).reshape(-1, 3))
cross = kernel(grid, X)

# a tolerance that is good enough for a random estimate
rough = gl.PreconditionedCGSolver(preconditioner=ready, rtol=1e-4, atol=1e-3)

# today (gaussx-infer)
# σ_*² ≈ k(x_*, x_*) − mean of z ⊙ K_*X A⁻¹ K_X* z, with random signs z
by_probes = gi.predictive_variance_spv(
    jax.random.key(0),
    deterministic_part=jnp.full(len(grid), size**2),
    quadratic_fn=lambda z: cross @ rough.solve(A, cross.T @ z),
    num_probes=100,
)


# user
# d = f₀ − K_*X A⁻¹ (H f₀ + ε₀), how far a pretend truth is from its own best guess
# → (M,)
def one_miss(key):
    key_f, key_b, key_e = jax.random.split(key, 3)
    # a draw from the prior on the grid and at the readings (8.2)
    f0 = root @ jax.random.normal(key_f, (len(root),))
    b0 = offset * jax.random.normal(key_b, (len(floats),))[owner]
    y0 = f0[len(grid) :] + b0 + noise * jax.random.normal(key_e, y.shape)
    return f0[: len(grid)] - cross @ rough.solve(A, y0)


floats, owner = np.unique(name, return_inverse=True)
both = jnp.concatenate([grid, X])
root = jnp.linalg.cholesky(kernel(both, both) + 1e-6 * size**2 * jnp.eye(len(both)))
# (100, M)
misses = jax.lax.map(one_miss, jax.random.split(jax.random.key(1), 100))
# σ_* ≈ their spread, with no subtraction
by_misses = jnp.sqrt(jnp.mean(misses**2, axis=0))
```

Where the sea is deeper than 1,500 m, `by_probes` is cut off at zero for 42 % of the places, and `by_misses` is off by 7 %. To draw $\vect{f}_0$ we use a dense factor here, which is fine for 9,000 places and not for more.
:::

(gp-caches-step-6)=
### Step 6: Check a float against all the others

Uses [A2](#gp-caches-a2) and [Step 1](#gp-caches-step-1).

Now to the floats. When a **new** float sends a profile, everything is ready: from the caches we get $\mu_*$ and $\sigma_*$ at its place, and we raise an alarm if the reading is too far off, compared with $\sqrt{\sigma_*^2 + \sigma_\varepsilon^2}$. This is how far off a float can be that has no offset.

But most profiles come from floats that we already know, and their old readings are part of $\vect{y}$. If we compare such a float with the prediction, then we compare it partly with itself. We have to take its readings $S$ out first. Do we have to solve everything again without them? No. Let $\mat{C}_S$ be the inverse of the small block of $\mat{A}^{-1}$ that belongs to them. Then the misses are

$$
\vect{y}_S - \gvect{\mu}_S^{\text{without}} = \mat{C}_S \vect{v}_S
$$

$$
\mat{C}_S = \left( [\mat{A}^{-1}]_{SS} \right)^{-1}
$$ (gp-caches-eq-leave)

and $\mat{C}_S$ is also their covariance, with the noise and the offset included. (To ask how far off a **fine** float can be, we subtract $\sigma_b^2$ again.) The vector $\vect{v}$ is our first cache! The only new thing is the small block, and it needs one solve per reading of the float. So we can check a float with three solves, and the answer is exact.

:::{admonition} Where does this come from?
:class: tip dropdown

Order the readings such that the ones of the float come first, and call the others $R$. The rule for the inverse of a matrix with blocks says that $([\mat{A}^{-1}]_{SS})^{-1} = \mat{A}_{SS} - \mat{A}_{SR} \mat{A}_{RR}^{-1} \mat{A}_{RS}$. This is the covariance of $\vect{y}_S$ given the others. The first rows of $\vect{v} = \mat{A}^{-1} \vect{y}$ are $\vect{v}_S = [\mat{A}^{-1}]_{SS} (\vect{y}_S - \mat{A}_{SR} \mat{A}_{RR}^{-1} \vect{y}_R)$. The bracket is the miss, so we multiply with $\mat{C}_S$ and we have it. For a single reading this is the well-known shortcut for leave-one-out [@rasmussen2006].
:::

What do we have to leave out, one reading or the whole float? A float that drifts sends three wrong values in a month, and they agree with each other. If we only take one out, the other two vouch for it. The model says that this float simply has an offset, and that the third reading is just as expected.

And there is another problem. About one float in five drifts, so the neighbours that we compare with are often wrong too, and nearly always in the same direction. So before we start, we take out all floats that look suspicious, with the simplest rule that we can think of: their reading is more than 12 away from the median of the twenty nearest floats. This is about a third of all floats, and many of them are fine. But we only need the others to be good. The suspicious ones are then like new floats, and we ask the caches for a prediction at their places.

::::{figure}
:label: fig-gp-caches-without

:::{anywidget} figures/caches.mjs
:css: figures/start.css

{
  "figure": "without",
  "alt": "For one float, four dots with error bars: its salinity minus the prediction, with all readings, without this reading, without all readings of this float, and also without all suspicious floats. Without the reading the dot is close to zero, and the last dot is the closest to a dashed line, which is the correction that the expert made later"
}
:::

Six real floats. Look at the second dot: if only one reading is left out, nothing seems to be wrong. The last float is fine, and we would blame it anyway.
::::

In January 2020 the experts took 22 off from a typical drifting float. We see 10 of it if everything stays in, less than 1 without the reading, 13 without the float, and 19 if we also take out the suspicious ones.

:::{dropdown} Code: leave one float out

```python
# user
# C_S = ([A⁻¹]_SS)⁻¹ and y_S − μ_S = C_S v_S, without the readings S of one float
# → its miss and the standard deviation of the miss, 10⁻³
def without(float_name):
    own = np.flatnonzero(name == float_name)
    # one solve for each reading of this float
    columns = jnp.eye(len(y))[own]
    inverse = jnp.stack([solver.solve(A, column) for column in columns])[:, own]
    C = jnp.linalg.inv(inverse)
    miss = C @ cache.alpha[own]
    # if the float is fine, it has no offset
    return miss.mean(), jnp.sqrt(C.mean() - offset**2)


print(without(4902402))  # 30.7 too salty, give or take 8.1
```
:::

:::{admonition} Don't read the block from the Lanczos cache
:class: warning

It is tempting to save the solves, and to take $[\mat{A}^{-1}]_{nn} \approx [\mat{Q}_J \mat{T}_J^{-1} \mat{Q}_J^\top]_{nn}$ from [Step 3](#gp-caches-step-3). On a small and smooth example this works. For our floats and $J = 400$, the error bars come out 20 times too large, and even with $J = 1{,}000$ it is a factor of 8. The reason is that the cache is made for smooth vectors like $\vect{k}_*$, and here we ask it for a vector with a single one in it. So use the cache for new places, and solve for the readings that are already in.
:::

(gp-caches-result)=
## What we get

| Setting | Symbol | Best value | Unit |
|:--|:--|--:|:--|
| Size of the differences | $\sigma_f$ | 33.2 | 0.001 |
| Reach | $\ell$ | 797 | km |
| Noise of a reading | $\sigma_\varepsilon$ | 4.3 | 0.001 |
| Offset of a float | $\sigma_b$ | 17.0 | 0.001 |

::::{figure}
:label: fig-gp-caches-found

:::{anywidget} figures/caches.mjs
:css: figures/start.css

{
  "figure": "found",
  "alt": "For 1,284 floats of January 2020, what we found against the correction of the expert. Most drifting floats lie close to the dashed diagonal and raise an alarm, and a few fine floats raise one too"
}
:::

The real floats of January 2020. Move the slider to choose how many fine floats we are allowed to blame, and compare the three ways.
::::

(gp-caches-test)=
### Can we trust it?

The correction of the experts is our truth here. We call a float bad if they took off more than 0.010, and fine if it was less than 0.003. For each way we set the bar so that 5 % of the fine floats raise an alarm, and count how many of the bad ones we find.

We decided what to compare on January 2020. Then we took nine other months, January and July of the years 2017 to 2021 and kept the settings. This is the average over these nine months, with about 1,300 floats and 250 bad ones in each:

| | Bad floats found | Typical error of the drift, 0.001 |
|:--|--:|--:|
| Mean of the five nearest floats | 51 % | 10.3 |
| Median of the twenty nearest floats | 60 % | 7.1 |
| Our model without offsets, without the float | 41 % | 9.1 |
| Our model, with all readings | 50 % | 13.2 |
| Our model, without the reading | 47 % | 20.2 |
| Our model, without the float | 51 % | 10.1 |
| Our model, also without the suspicious floats | 63 % | 6.5 |
| The same, with error bars from the Lanczos cache | 62 % | 6.5 |

What do we see?

- **The shortcut costs almost nothing.** With 400 Lanczos steps the error bars of the suspicious floats are 10 % too large, and we find 62 % instead of 63 %.
- **What we compare with matters more than the model.** Leaving out only the reading, or keeping the neighbours that drift, is worse than a simple median.
- **As an alarm, the best model is not clearly better than the median of twenty neighbours.** It finds 2.8 ± 1.7 points more, and it wins in 6 of the 9 months. In real life we would also have to choose the bar in advance. With the one from January 2020, both find 60 or 61 % and blame about 5 % of the fine floats. If you only want a list of suspicious floats, take the median.
- **It is better at the size of the drift**, by 0.6 ± 0.2, in 7 of 9 months. And it comes with an error bar, which the median doesn't have.
- **The error bars are right on average, but not everywhere.** For the fine floats, the misses divided by their error bars should have a spread of 1, and it is 1.01. But in the tropics it is 0.6 to 0.7, so the error bars are too large, and between 20° N and 40° N it is 1.4, so they are too small. This is [A1](#gp-caches-a1) breaking: one size can't be right for both.

Most floats are in more than one of these months. So for the ± we draw whole floats again, with all of their months.

Why do we miss more than a third? A drift of 0.010 is about as large as our error bar, so there is not much that we could do at a fixed pressure. When an eddy moves the water up or down by 50 m, then the salinity at 1,500 dbar changes, and nothing is wrong with the sensor. The experts avoid this and compare salinities at the same temperature [@wong2020]. They also look at the whole life of a float, and not at a single month.

(gp-caches-cost)=
## What it costs

For $N$ readings, $M$ places, $J$ Lanczos steps, $S$ misses and $n_\text{cg}$ steps per solve:

| | Factor | Lanczos cache | Misses |
|:--|--:|--:|--:|
| Once | $N^3 / 3$ | $J N^2 + J^2 N$ | $S n_\text{cg} N^2$ |
| For each error bar | $N^2 / 2$ | $J N$ | $S N$ |
| Memory | $N^2$ | $J N$ | $S N$ |
| Memory, our floats | 167 MB | 15 MB | 4 MB |
| Memory, 100,000 readings | 80 GB | 320 MB | 80 MB |
| Time to build it, our floats | 0.7 s | 6.3 s | 9.0 s |
| Time for all 188,209 error bars | 83 s | 11 s | 6.3 s |

The memory is counted for the cache only, with 8 bytes per number, $J = 400$ and $S = 100$. The products with $\mat{A}$ need no memory if we compute its entries on the way, as in [8.1](#gp-cg-step-1).

The times are for one core. Each way also needs the covariances between the places and the readings, which takes another 21 s, and the best guess itself takes 0.5 s. For the misses, the time to evaluate the pretend oceans on the map is not included, because it depends on how you draw them.

(gp-caches-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-caches-a1), one size everywhere | the tropics are quiet and the south is not | a kernel whose size changes with the place, or one model per region |
| [A1](#gp-caches-a1), distance as the crow flies | two floats are close, but there is land between them | distances through the water, as in [7.1](#gp-graph) |
| [A2](#gp-caches-a2), offsets around zero | nearly all drifts are too salty | take out the suspicious floats first, like here |
| [A2](#gp-caches-a2), Gaussian noise | a sensor is broken and sends nonsense | a coarse check before, like ours, or a noise with long tails ([11.1](#gp-zoo-step-6)) |
| The settings stay the same | you fit them again every day | all caches are lost and have to be built again |
| The readings stay the same | new profiles arrive every day | build again from the old $\vect{v}$ as the first guess, or use a filter if it is about time ([6.1](#gp-stream)) |

(gp-caches-which)=
## Which one to use

| Your situation | Use |
|:--|:--|
| The factor fits into memory | keep the factor, it is exact |
| Only the best guess | keep $\vect{v}$ |
| Error bars at a handful of places | one solve for each |
| Error bars at many places, and they must not be too small | Lanczos steps, compared with a few exact solves |
| Error bars at many places, a few percent off is fine | the spread of 100 misses |
| Samples, or questions about the whole map | you need the misses anyway: [7.2](#gp-matheron) and [8.2](#gp-pathwise) |
| Places far apart, and no way to draw from the prior | random signs |
| You stop the solver early, and want to know what this costs you | [8.6](#gp-stopping) |

(gp-caches-end)=
## What to take away

The best guess at a new place is a dot product, once we have solved for the weights. The error bar isn't, because it asks a new question for every place. So we have to keep more than one vector, and the two good choices are quite different. The Lanczos steps give an error bar that is always a bit too large, and a few exact solves tell us by how much. The misses give one that is off by a few percent in either direction, everywhere and for any kernel.

And one thing to remember beyond this page: if the answer is a small difference between two large numbers, then don't estimate one of the large numbers with random probes. Look for a way to estimate the small one directly.

Until now, we could multiply with any $\mat{A}$, but each product looked at all pairs. In [8.4](#gp-holes) the readings sit on a grid with holes, and the product becomes much cheaper.

::::{dropdown} Words and symbols on this page

:::{glossary}
Lanczos steps
: Multiply a vector with a matrix again and again, and make each result orthogonal to the ones before. This gives a small matrix with three diagonals that behaves like the large one.

Prediction cache
: What we keep from the training data, so that a prediction at a new place needs no solve.

Leave-one-out
: Predict each reading, or each group of readings, from all the others.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$, $J$, $S$ | readings, places to predict, Lanczos steps, probes or misses | — | — |
| $\sigma_f$, $\ell$, $\sigma_\varepsilon$, $\sigma_b$ | size of the differences, their reach, the noise of a reading, and the offset of a float | $\mathbb{R}$ | 0.001, km, 0.001, 0.001 |
| $b_i$, $\mat{Z}$ | offset of the float $i$, and which reading is from which float | $\mathbb{R}$, $\{0, 1\}^{N \times 1440}$ | 0.001, — |
| $\vect{y}$, $\mat{A}$ | readings minus their mean, and their covariance | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | 0.001, 0.001² |
| $\vect{v}$ | the weights, our first cache | $\mathbb{R}^{N}$ | 1/0.001 |
| $\vect{k}_*$, $\mu_*$, $\sigma_*^2$ | covariances of a new place with the readings, its best guess and its variance | $\mathbb{R}^{N}$, $\mathbb{R}$, $\mathbb{R}$ | 0.001², 0.001, 0.001² |
| $\mat{Q}_J$, $\mat{T}_J$ | basis and small matrix of the Lanczos steps, our second cache | $\mathbb{R}^{N \times J}$, $\mathbb{R}^{J \times J}$ | —, 0.001² |
| $\sigma_{*,J}^2$, $\vect{r}_*$ | the variance from $J$ steps, and what its weights leave over | $\mathbb{R}$, $\mathbb{R}^{N}$ | 0.001² |
| $\mat{B}$, $\vect{z}_s$ | explained covariance of the map, and a vector of random signs | $\mathbb{R}^{M \times M}$, $\{-1, 1\}^{M}$ | 0.001², — |
| $\vect{f}_0$, $\vect{y}_0$, $\vect{d}_s$ | a pretend ocean, its readings, and the miss of its best guess | $\mathbb{R}^{M}$, $\mathbb{R}^{N}$, $\mathbb{R}^{M}$ | 0.001 |
| $\vect{v}_S$, $\mat{C}_S$ | weights of the readings of one float, and the covariance of their misses | $\mathbb{R}^{\vert S \vert}$, $\mathbb{R}^{\vert S \vert \times \vert S \vert}$ | 1/0.001, 0.001² |
::::
