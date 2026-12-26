---
title: "10.4 · SVGP as linear algebra"
subtitle: "Gaussian processes · an approximate posterior, moment form"
short_title: "10.4 SVGP as linear algebra"
description: "The speed of a Greenland glacier through twelve years, from 211,752 satellite readings. An SVGP is usually trained with many small steps. For Gaussian noise it is a linear regression in disguise: whiten the inducing values, add up one small matrix, and solve once. What whitening repairs, what it doesn't, and what each part of the bound costs."
label: "gp-whitened"
date: "2026-12-26"
keywords: ["Gaussian processes", "SVGP", "whitening", "Bayesian linear regression", "inducing points", "conditioning", "Kronecker", "natural gradients", "glacier", "Jakobshavn", "ITS_LIVE", "gaussx"]
abbreviations:
  KL: Kullback–Leibler
  SVGP: Sparse variational Gaussian process
  BLR: Bayesian linear regression
---

+++ {"part": "abstract"}

A sparse variational GP (SVGP) summarises millions of readings by a few hundred numbers, and most people train these numbers like a neural network, with thousands of small steps. On this page we open it up. We first change the unknowns, so that the prior becomes the simplest one possible (whitening). Then the whole method turns out to be a Bayesian linear regression with one extra term, and for Gaussian noise the thousands of steps become **one solve**. We look at what whitening really repairs, because it is less than most people think, and we count what every piece of the bound costs. The example is the fastest glacier of Greenland, which slowed down by a quarter, sped up again, and sends its summers inland with a delay of a month.

+++

(gp-whitened-problem)=
## The problem

In this chapter the prior stays as we want it, and we shorten the answer instead: we only keep what we believe about the function at $M$ {term}`inducing places <Inducing places>`. The [opening of Part II](#gp-approx-step-11) and [10.1](#gp-fitc-vfe) say why this is a good idea, and what the bound means. Here we ask a more practical question. **How do we compute it, so that it is fast and doesn't break?**

### Running example: Does the glacier feel the ocean?

Sermeq Kujalleq, also known as Jakobshavn Isbræ, drains about 7 % of the Greenland ice sheet into Disko Bay. It ends in the sea, so it feels both the warm water at its front and the summer. Near the front it moves by 15.6 metres on a usual **day**. Around 2016 the water in the bay became colder, and the glacier slowed down and got thicker, which nobody had expected [@khazendar2019]. How far inland did this go? And how long does a summer at the front need to arrive 40 km further up?

The data come from pairs of satellite images. If we find the same crevasses in both of them, then we know how far the ice has moved, and the project {abbr}`ITS_LIVE (Inter-mission Time Series of Land Ice Velocity and Elevation)` has done this for all glaciers and all images [@gardner2018ice; @lei2021]. We follow the centre line of the glacier for 48 km, from near the front into the ice sheet, and read the speed every 500 m, from every pair of optical images (Landsat and Sentinel-2) that are at most 33 days apart.

::::{figure}
:label: fig-gp-whitened-data

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the glacier, a fast narrow stream that ends in the sea, with a line along its centre. On the right the speed at one place through the years. Below, all readings as a table of colours, years across and distance inland up. The ice is fast until 2016, slow from 2017 to 2019, and has a very fast summer in 2021"
}
:::

The real readings. Choose a place, and compare the front with the ice 40 km inland. The grey stripes in the table are the polar nights, when the satellites see nothing.
::::

The front is 7.5 times faster than the far end, so we don't work with metres. For each place we take the median of all years as its usual speed, and write every reading as a percentage above or below it.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings, March 2013 to 2025 | $N$ | 211,752 | — |
| Pairs of images |  | 4,214 | — |
| Usual speed at the front and 48 km inland |  | 6,869 and 914 | m per year |
| Standard deviation around the usual speed |  | 11.4 | % |
| Table $\mat{K}_{XX}$ in double precision | $8 N^2$ | 359 | GB |

```python
import numpy as np
import zarr

ROOT = "https://its-live-data.s3.amazonaws.com"
TILE = "N60W040/ITS_LIVE_vel{}_EPSG3413_{}_X-150000_Y-2250000.zarr"
MEAN = f"{ROOT}/composites/annual/v2-updated-september2025/" + TILE.format("ocity", "120m")
CUBE = f"{ROOT}/datacubes/v2-updated-october2024/" + TILE.format("", "G0120")

# the centre line: start in the fastest ice 60 km inland, and follow the mean flow
mean = zarr.open(MEAN, mode="r")
px, py = mean["x"][:], mean["y"][:]
flow = np.nan_to_num(np.stack([mean["vx0"][:], mean["vy0"][:]]).astype(float))
column = np.abs(px + 120_000).argmin()
trunk = (py > -2_282_000) & (py < -2_262_000)
speed_there = np.where(trunk, np.nan_to_num(mean["v0"][:, column]), -1)
line = [np.array([px[column], py[speed_there.argmax()]])]
for _ in range(1500):
    c, r = (line[-1][0] - px[0]) / 120, (py[0] - line[-1][1]) / 120
    i, j = int(r), int(c)
    near = np.outer([1 - r + i, r - i], [1 - c + j, c - j])
    v = (flow[:, i : i + 2, j : j + 2] * near).sum((1, 2))
    line.append(line[-1] + 50 * v / np.hypot(*v))
line = np.array(line)
# 97 places on it, one every 500 m, from 48 km inland to near the front
index = np.arange(240, 1201, 10)
along = line[index + 20] - line[index - 20]
along /= np.hypot(*along.T)[:, None]

# all pairs of optical images with at most 33 days in between, since March 2013
cube = zarr.open(CUBE, mode="r")
day, apart = cube["mid_date"][:], cube["date_dt"][:]
optical = np.isin(cube["mission_img1"][:], ["L", "S"]) & (cube["satellite_img1"][:] != "1A")
optical &= cube["satellite_img1"][:] != "1B"
error = np.hypot(cube["vx_error"][:], cube["vy_error"][:]) / np.sqrt(2)
use = np.flatnonzero(optical & (apart <= 33) & (day > 15_779) & np.isfinite(error))
use = use[np.argsort(day[use], kind="stable")]

parts = []
for place, k in enumerate(index):
    row = np.abs(cube["y"][:] - line[k, 1]).argmin()
    col = np.abs(cube["x"][:] - line[k, 0]).argmin()
    east, north = cube["vx"][:, row, col][use], cube["vy"][:, row, col][use]
    good = (east != -32767) & (north != -32767)
    speed = (east * along[place, 0] + north * along[place, 1])[good]
    pair, usual = use[good], np.median(speed)
    # in percent of the usual speed of this place
    y, e = 100 * (speed / usual - 1), 100 * error[pair] / usual
    # leave out false matches: far from the median of the month before and after
    a = np.searchsorted(day[pair], day[pair] - 30)
    b = np.searchsorted(day[pair], day[pair] + 30, side="right")
    middle = np.array([np.median(y[i:j]) for i, j in zip(a, b)])
    fine = np.abs(y - middle) < 5 * np.hypot(3.0, e)
    when, one = 1970 + day[pair] / 365.25, np.ones(len(y))
    parts.append(np.stack([(48 - place / 2) * one, when, y, e, pair, place * one])[:, fine])
# km inland, year, %, %
x, t, y, e, pair, place = np.concatenate(parts, 1)
```

(gp-whitened-idea)=
## The idea

**ELI5: the orchestra.** You want to describe a piece of music by 300 microphones in the hall. But microphones next to each other hear almost the same, so their 300 signals are nearly copies. If you try to work out the music from them, you subtract large numbers that are almost equal, and small errors become huge. A sound engineer does something else first. The first microphone counts fully. From the second one we keep only what the first one hasn't heard yet, from the third one only what the first two haven't heard, and so on. It is the same information, but now each channel says something **new**.

This is whitening. The microphones are the inducing places, and the new channels are weights that are independent of each other before we have seen any data. With such weights, the GP is a normal linear regression, and we have known how to solve that for two hundred years.

:::{prf:algorithm} An SVGP with Gaussian noise, in one solve
:label: gp-whitened-alg

**Input:** readings $\vect{y}$ at $\mat{X}$ with the noise variances $\mat{D}$, a kernel $k$, inducing places $\mat{Z}$.

1. Factor the prior of the inducing values, $\mat{K}_{ZZ} = \mat{L}_{ZZ} \mat{L}_{ZZ}^\top$. On a grid this is two tiny factors ([Step 5](#gp-whitened-step-5)).
2. Whiten the readings, $\mat{U} = \mat{K}_{XZ} \mat{L}_{ZZ}^{-\top}$ ([Step 2](#gp-whitened-step-2)).
3. Add up $\mat{B} = \mat{I} + \mat{U}^\top \mat{D}^{-1} \mat{U}$ and $\vect{b} = \mat{U}^\top \mat{D}^{-1} \vect{y}$, block by block ([Step 3](#gp-whitened-step-3)).
4. Solve once: $\vect{m}_w = \mat{B}^{-1} \vect{b}$ and $\mat{S}_w = \mat{B}^{-1}$. This is the best summary there is.
5. Read the bound off the same factors ([Step 5](#gp-whitened-step-5)), and use it to choose the settings and the number of places.

**Output:** a map with error bars from $M$ weights, and a bound on the exact score.
:::

(gp-whitened-model)=
## The model

Let $y_n$ be the reading $n = 1, \dots, N$ in percent. It was taken $x_n$ kilometres inland, in the year $t_n$ (with a fraction, so 2021.5 is the start of July), and we write $\vect{x}_n = (x_n, t_n)$.

:::{prf:assumption} A field over distance and time
:label: gp-whitened-a1
:enumerator: A1

The speed around its usual value is a Gaussian process, $f \sim \mathcal{GP}(0, k)$. Its kernel is a product of one for the distance and one for the time:

$$
k\big( (x, t), (x', t') \big) = k_x(x, x') \, k_t(t, t')
$$

$$
k_x(x, x') = a(x) \, a(x') \, \rho \! \left( \frac{|x - x'|}{\ell_x} \right)
$$

$$
k_t(t, t') = \rho \! \left( \frac{|t - t'|}{\ell_t} \right)
$$ (gp-whitened-eq-kernel)

with the Matérn-3/2 shape $\rho(r) = (1 + \sqrt{3} \, r) \exp(-\sqrt{3} \, r)$. The size $a(x) = \sigma_f \exp(-x / \lambda)$ fades inland, because the ocean and the summer act at the front.
:::

:::{aside}
**A1 breaks** because a product cannot say that a change arrives *later* further inland. The data can still say it, and [at the end](#gp-whitened-solved) they do.
:::

:::{prf:assumption} Errors of a pair are shared
:label: gp-whitened-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_n^2)
$$

$$
\sigma_n^2 = N_g \, (\sigma_\varepsilon^2 + c^2 e_n^2)
$$ (gp-whitened-eq-noise)

where $e_n$ is the error that the provider gives for the pair of images. The factor $c$ corrects it if it is too small or too large, and $\sigma_\varepsilon$ is the small detail that a smooth field can't follow. $N_g$ counts the readings of the same pair in the same 5 km. They share their error, so together they count as one, as in [9.1](#gp-lowrank-step-7). The diagonal matrix with all $\sigma_n^2$ is $\mat{D}$.
:::

:::{aside}
**A2 breaks** for wrong matches: sometimes the software finds the wrong crevasse. We left out the 0.4 % of the readings that are more than five errors away from the others of the same month.
:::

:::{prf:assumption} The inducing places sum it up
:label: gp-whitened-a3
:enumerator: A3

We only keep a Gaussian belief about the values $\vect{u} = f(\mat{Z})$ at $M$ places. Everything else follows from them through the prior:

$$
q(f, \vect{u}) = p(f \mid \vect{u}) \, q(\vect{u})
$$

$$
q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})
$$ (gp-whitened-eq-family)
:::

:::{aside}
**A3 breaks** when the field has detail between the places. Then the [last part of the bound](#gp-whitened-eq-bound) is large, so here we are warned.
:::

Our places are a grid: every 6 km along the line and every 15 days, so $9 \times 300 = 2{,}700$ of them. This will pay off twice.

```python
import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx

jax.config.update("jax_enable_x64", True)

# Shapes: N = 211,752 readings, M = M_x M_t = 9 × 300 inducing places
# σ_f in %, λ in km, ℓ_x in km, ℓ_t in years, σ_ε in %, c without a unit
size, fade, reach, memory, detail, scale = 12.24, 44.63, 35.66, 0.1937, 1.887, 1.245
along_line, in_time = kl.Matern(reach, size**2, nu=1.5), kl.Matern(memory, 1.0, nu=1.5)


# the two halves of the kernel: k = k_x × k_t
def k_x(a, b):
    return along_line(a[:, None], b[:, None]) * jnp.exp(-(a[:, None] + b) / fade)


def k_t(a, b):
    return in_time(a[:, None], b[:, None])


# σ_n² = N_g (σ_ε² + c² e_n²): readings of one pair within 5 km share their error
_, which, members = np.unique(
    pair * 100 + place // 10, return_inverse=True, return_counts=True
)
D = members[which] * (detail**2 + (scale * e) ** 2)

# the inducing places: every 6 km, and every 15 days
z_x = jnp.linspace(0.0, 48.0, 9)
z_t = jnp.linspace(2013.2, 2025.45, 300)
```

(gp-whitened-step-1)=
### Step 1: What an SVGP asks us to compute

Uses [A3](#gp-whitened-a3).

We look for the $\vect{m}$ and $\mat{S}$ with the highest {term}`bound <Evidence lower bound>`. It has two parts, how well the summary fits the readings and how far it moved away from the prior:

$$
\mathcal{F} = \sum_{n=1}^{N} \mathbb{E}_{q} \big[ \log p(y_n \mid f_n) \big] - \mathrm{KL}\big( q(\vect{u}) \, \Vert \, p(\vect{u}) \big)
$$ (gp-whitened-eq-elbo)

For the first part we need the mean and the variance of $q$ at each reading. With $\vect{k}_n \in \mathbb{R}^M$ for the covariances between the reading and the places, they are

$$
\mu_n = \vect{k}_n^\top \mat{K}_{ZZ}^{-1} \vect{m}
$$

$$
v_n = k_{nn} - \vect{k}_n^\top \mat{K}_{ZZ}^{-1} \vect{k}_n + \vect{k}_n^\top \mat{K}_{ZZ}^{-1} \mat{S} \mat{K}_{ZZ}^{-1} \vect{k}_n
$$ (gp-whitened-eq-raw)

and the second part needs $\mat{K}_{ZZ}^{-1}$ and $\log \vert \mat{K}_{ZZ} \vert$ too. So the inverse of $\mat{K}_{ZZ}$ is everywhere, and this is a problem. We put the places close together on purpose, because the field between them should not get lost. But then neighbours have almost the same covariances, two rows of $\mat{K}_{ZZ}$ are almost equal, and the matrix is almost singular. The better our summary is, the worse is this matrix.

(gp-whitened-step-2)=
### Step 2: Whitening, or only count what is new

Let's take the Cholesky factor $\mat{L}_{ZZ} \mat{L}_{ZZ}^\top = \mat{K}_{ZZ}$ and write the values as

$$
\vect{u} = \mat{L}_{ZZ} \vect{w}
$$

$$
\vect{w} \sim \mathcal{N}(\vect{0}, \mat{I})
$$ (gp-whitened-eq-white)

This is the usual way to draw from a Gaussian, so $\vect{u}$ still has the covariance $\mat{K}_{ZZ}$, and we changed nothing about the model. But the weights $\vect{w} \in \mathbb{R}^M$ are independent, all of the same size, and without a unit. This is the {term}`whitening <Whitening>`. $\mat{L}_{ZZ}$ is a lower triangle, so the value at place 3 only uses the weights 1 to 3, and weight 3 is what place 3 adds to the first two.

Now the readings. We put this into [Eq. %s](#gp-whitened-eq-raw) with $q(\vect{w}) = \mathcal{N}(\vect{m}_w, \mat{S}_w)$, so $\vect{m} = \mat{L}_{ZZ} \vect{m}_w$ and $\mat{S} = \mat{L}_{ZZ} \mat{S}_w \mat{L}_{ZZ}^\top$, and all inverses collapse into one triangular solve:

$$
\vect{u}_n = \mat{L}_{ZZ}^{-1} \vect{k}_n
$$

$$
\mu_n = \vect{u}_n^\top \vect{m}_w
$$

$$
v_n = \underbrace{k_{nn} - \vect{u}_n^\top \vect{u}_n}_{v_n^\perp} + \vect{u}_n^\top \mat{S}_w \vect{u}_n
$$ (gp-whitened-eq-predict)

We collect the $\vect{u}_n$ as the rows of $\mat{U} = \mat{K}_{XZ} \mat{L}_{ZZ}^{-\top} \in \mathbb{R}^{N \times M}$. This is the same $\mat{U}$ as [in 9.1](#gp-lowrank-eq-nystrom-factor), with $\mat{U} \mat{U}^\top = \mat{Q}_{XX}$. The first part of the variance, $v_n^\perp$, is what the places can't see. It doesn't depend on $q$ at all.

::::{figure}
:label: fig-gp-whitened-columns

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "columns",
  "alt": "Two plots over three years. On the left twelve overlapping bumps, one around each inducing place. On the right what the whitened weights do. The first one is a full bump, and the others are smaller bumps that are zero at all the places before them"
}
:::

Computed in your browser. Choose a place, and then make the memory longer. On the left the bumps become copies of each other. On the right each one is zero at all the places before it, and only adds something new.
::::

The KL divergence becomes simple as well, since the prior is a standard normal:

$$
\mathrm{KL} = \frac{1}{2} \left( \Vert \vect{m}_w \Vert^2 + \mathrm{tr}(\mat{S}_w) - \log \vert \mat{S}_w \vert - M \right)
$$ (gp-whitened-eq-kl)

There is no $\mat{K}_{ZZ}$ left in it. The kernel is now only in $\mat{U}$, and this is also why it is easier to train the settings and the weights at the same time: if the lengthscale changes, then the values $\vect{u}$ have to follow, and the weights mostly don't.

**Units check.** $\vect{u}$ and $\mat{L}_{ZZ}$ are in %, so $\vect{w}$ has no unit. $\vect{k}_n$ is in %² and $\mat{L}_{ZZ}^{-1}$ in 1/%, so $\vect{u}_n$ is in %, and $\mu_n$ too ✓.

```python
def table(K):
    # with a tiny bit added so that the factor exists
    K = K + 1e-9 * jnp.diag(jnp.diag(K))
    return lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)


# today (gaussx-linalg)
# K_ZZ = K_x ⊗ K_t, stored as its two small tables: (9, 9) and (300, 300)
K_ZZ = gl.Kronecker(table(k_x(z_x, z_x)), table(k_t(z_t, z_t)))
# L_ZZ = L_x ⊗ L_t
L_ZZ = gl.cholesky(K_ZZ)


# K_XZ, one row per reading
# (N,), (N,) → (N, M)
def cross(x, t):
    return (k_x(x, z_x)[:, :, None] * k_t(t, z_t)[:, None, :]).reshape(len(x), -1)


# U = K_XZ L_ZZ⁻ᵀ, the readings seen by the whitened values
# (N, M) → (N, M)
def whiten(K_XZ):
    return gl.solve_columns(L_ZZ, K_XZ.T).T
```

(gp-whitened-step-3)=
### Step 3: It is a Bayesian linear regression

Uses [A2](#gp-whitened-a2).

Look at $\mu_n = \vect{u}_n^\top \vect{m}_w$ again. It is a sum of $M$ known numbers times $M$ unknown weights, and the weights have the prior $\mathcal{N}(\vect{0}, \mat{I})$. We know this model. It is a linear regression:

$$
\vect{y} = \mat{U} \vect{w} + \gvect{\varepsilon}
$$ (gp-whitened-eq-blr)

Is it only similar, or is it the same? We put the mean and the variance into the bound. For Gaussian noise the expectation is $\log \mathcal{N}(y_n; \mu_n, \sigma_n^2) - v_n / 2 \sigma_n^2$, and so

$$
\begin{aligned}
\mathcal{F} = &-\frac{1}{2} \sum_{n=1}^{N} \left( \frac{(y_n - \vect{u}_n^\top \vect{m}_w)^2 + \vect{u}_n^\top \mat{S}_w \vect{u}_n}{\sigma_n^2} + \log 2 \pi \sigma_n^2 \right) \\
&- \mathrm{KL} - \frac{1}{2} \sum_{n=1}^{N} \frac{v_n^\perp}{\sigma_n^2}
\end{aligned}
$$

The first two parts are exactly the bound of the linear regression. The last part doesn't contain $q$. So **the best $q$ is the exact posterior of the regression**, and that one has a closed form. We set the slopes to zero:

$$
\frac{\partial \mathcal{F}}{\partial \vect{m}_w} = \vect{b} - \mat{B} \vect{m}_w
$$

$$
\frac{\partial \mathcal{F}}{\partial \mat{S}_w} = \frac{1}{2} \left( \mat{S}_w^{-1} - \mat{B} \right)
$$ (gp-whitened-eq-slopes)

$$
\mat{B} = \mat{I} + \mat{U}^\top \mat{D}^{-1} \mat{U}
$$

$$
\vect{b} = \mat{U}^\top \mat{D}^{-1} \vect{y}
$$ (gp-whitened-eq-sums)

$$
\vect{m}_w = \mat{B}^{-1} \vect{b}
$$

$$
\mat{S}_w = \mat{B}^{-1}
$$ (gp-whitened-eq-best)

$\mat{B}$ is the same small matrix as in [9.1](#gp-lowrank-eq-small), where it was the exact answer of a simpler prior. Here it is the best summary under the prior that we meant, and the difference is in two places: the error bars get the forgotten part $v_*^\perp$ back, and the score gets a fine for it. [10.1](#gp-fitc-vfe-step-3) is about this difference.

**Numbers check.** Take one place with $\sigma_f = 10$ %, and four readings right there with $\sigma_n = 2$ % and a mean of 8 %. Then $\mat{U}$ is a column with four times 10, $B = 1 + 4 \times 100 / 4 = 101$ and $b = 4 \times 10 \times 8 / 4 = 80$. The weight is $80 / 101 = 0.79$, so the value is $10 \times 0.79 = 7.9$ %, and its error bar is $10 / \sqrt{101} = 1.0$ %. This is the mean of the four readings with the error $2 / \sqrt{4}$ ✓, and the prior pulls it a tiny bit towards zero.

::::{figure}
:label: fig-gp-whitened-strip

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "strip",
  "alt": "On top the speed 4 km inland from 2019 to 2022, with the exact GP as a dashed line and the summary as a green line with a band. Below the weights with their error bars, against the grey band of the prior. With few weights the summary misses the fast summer of 2021, with about 45 it lies on the exact line"
}
:::

One place of the glacier, computed in your browser from real readings. Every weight starts in the grey band. Those with many readings get a small error bar, and those in a polar night stay almost as they were. Drag the number of places until the nats are gone.
::::

The view as a regression is useful beyond this page. Anything else that is linear, for example an offset between two satellites or a trend, is just another column in $\mat{U}$ with its own weight. And if the noise is not Gaussian, then we go back to this regression again and again, with new pseudo-readings each time ([11.2](#gp-sites-step-6)).

```python
# B = I + Uᵀ D⁻¹ U, b = Uᵀ D⁻¹ y and Σ v_n^⊥ / σ_n², added up block by block
@jax.jit
def add(sums, x, t, y, D):
    B, b, lost = sums
    U = whiten(cross(x, t))
    unseen = size**2 * jnp.exp(-2 * x / fade) - (U**2).sum(1)
    return B + U.T @ (U / D[:, None]), b + U.T @ (y / D), lost + (unseen / D).sum()


def summarise(x, t, y, D, block=20_000):
    M = len(z_x) * len(z_t)
    sums = jnp.eye(M), jnp.zeros(M), 0.0
    for i in range(0, len(y), block):
        some = (jnp.asarray(v[i : i + block]) for v in (x, t, y, D))
        sums = add(sums, *some)
    return sums


B, b, lost = summarise(x, t, y, D)
# L_B L_Bᵀ = B
L_B = jnp.linalg.cholesky(B)
# the best q(w) = 𝒩(m_w, S_w): m_w = B⁻¹ b, and S_w = B⁻¹ = R Rᵀ with R = L_B⁻ᵀ
m_w = jax.scipy.linalg.cho_solve((L_B, True), b)
R = jax.scipy.linalg.solve_triangular(L_B, jnp.eye(len(b)), lower=True).T


# today (gaussx-infer)
# the mean and the variance at any place and time, from the summary alone
def predict(x, t):
    before = size**2 * jnp.exp(-2 * x / fade)
    return gi.whitened_svgp_predict(K_ZZ, cross(x, t), m_w, R, before)


# 4 km inland, in the middle of July 2021
mean, var = predict(jnp.array([4.0]), jnp.array([2021.54]))
```

(gp-whitened-step-4)=
### Step 4: What whitening repairs, and what it doesn't

Whitening has the reputation of making the training fast. Let's check it on the glacier. How hard it is to work with a matrix is measured by its {term}`condition number <Condition number>` $\kappa$, the largest eigenvalue over the smallest one. We lose about $\log_{10} \kappa$ digits in a solve, and the number of gradient steps grows in proportion to $\kappa$. There are four matrices to look at:

| Matrix | Where we need it |
|:--|:--|
| $\mat{K}_{ZZ}$ | the prior of the values |
| $\mat{C} = \mat{K}_{ZZ} + \mat{K}_{ZX} \mat{D}^{-1} \mat{K}_{XZ} = \mat{L}_{ZZ} \mat{B} \mat{L}_{ZZ}^\top$ | the solve for the raw values |
| $\mat{L}_{ZZ}^{-\top} \mat{B} \mat{L}_{ZZ}^{-1}$ | the curvature of the bound for the raw mean |
| $\mat{B}$ | both, for the whitened weights |

::::{figure}
:label: fig-gp-whitened-uneven

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "uneven",
  "alt": "The condition number of four matrices against the number of inducing places, on logarithmic scales. The raw ones keep growing with every place that we add. The whitened one stays at about the same value"
}
:::

All readings, with finer and finer grids of places. Above the dashed line, single precision (the default on most graphics cards) has no digits left.
::::

The raw solve is in trouble from the start. Its condition number is already $1.2 \times 10^7$ with 195 places, and $3.1 \times 10^{11}$ with 2,700. The whitened matrix stops at $2.7 \times 10^4$, and doesn't care how many places we add. This decides what we can compute with. In single precision, the factor of $\mat{C}$ doesn't exist from 532 places on, and the program stops or returns `nan`. The whitened map is off by 0.0005 %, and nobody can see that.

But look at the left side of the figure, too. With few places, the raw curvature (blue) is **better** than the whitened one, 1,100 against 23,000. The lines only cross when the places are closer than about 50 days, and the memory of the glacier is 71 days. So for gradient steps whitening is no gift that always helps. It helps when the places are close together.

**Why does it stop?** All eigenvalues of $\mat{B}$ are at least 1, because of the $\mat{I}$. And the largest one can't grow forever either. $\mat{U} \mat{U}^\top = \mat{Q}_{XX}$ is never larger than the prior $\mat{K}_{XX}$ itself, and so for **any** places

$$
\kappa(\mat{B}) \le 1 + \lambda_{\max} \! \left( \mat{D}^{-1/2} \mat{K}_{XX} \mat{D}^{-1/2} \right)
$$ (gp-whitened-eq-limit)

The right-hand side has no $\mat{Z}$ in it. It is roughly how much better the readings know the broadest pattern than the prior does. So whitening removes the part of the problem that **we** made by putting the places close together. The part that comes from having many good readings stays, and it is large.

Now the training. If we climb the bound with gradient steps for the mean, then this is what happens:

::::{figure}
:label: fig-gp-whitened-climb

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "climb",
  "alt": "The nats that are missing against the number of gradient steps, on logarithmic scales, for raw and for whitened values. Both need many thousands of steps. A single dot marks one solve, which is there at once"
}
:::

With 2,700 places and all readings, starting at zero, with the largest step that is still stable. Computed from the eigenvalues, so there is no luck in it.
::::

With 2,700 places, the raw values need 1.8 million steps until fewer than 10 nats are missing, and the whitened ones need about 32,000. So whitening makes the training 56 times shorter here, and with 532 places it makes it six times **longer** (press the button). In both cases it is still a lot of steps for something that one solve does at once. This is why SVGPs are trained with better steps than these, and for Gaussian noise the best step of all is known.

**One solve is also a gradient step.** If we don't move $\vect{m}_w$ and $\mat{S}_w$ themselves but the pair $\mat{S}_w^{-1} \vect{m}_w$ and $\mat{S}_w^{-1}$, then the step is called a {term}`natural gradient <Natural gradient>` step, and with a step size $\gamma$ it is just an average of the old and the new:

$$
\mat{S}_w^{-1} \leftarrow (1 - \gamma) \, \mat{S}_w^{-1} + \gamma \, \mat{B}
$$

$$
\mat{S}_w^{-1} \vect{m}_w \leftarrow (1 - \gamma) \, \mat{S}_w^{-1} \vect{m}_w + \gamma \, \vect{b}
$$ (gp-whitened-eq-natural)

With $\gamma = 1$ we land on [Eq. %s](#gp-whitened-eq-best) in one step, no matter where we start. When the readings come in small batches, then $\mat{B}$ and $\vect{b}$ are only estimates, and we take a smaller $\gamma$ to average over them. This is the bridge to the training in [10.2](#gp-svgp) [@hensman2013; @salimbeni2018].

```python
# today (gaussx-infer)
# start at the prior w ~ 𝒩(0, I): natural parameters 0 and −½ I
M = len(b)
nat1, nat2 = jnp.zeros(M), -0.5 * jnp.eye(M)
# the slope and the curvature of the log posterior at w = 0
slope, curvature = b, -B
nat1, nat2 = gi.blr_full_update(nat1, nat2, slope, curvature, lr=1.0)
# nat1 is now B m_w and nat2 is −½ B: one step, and we are there
```

(gp-whitened-step-5)=
### Step 5: The bound as four solves

We put the best $q$ back into the bound. With $\mat{L}_B \mat{L}_B^\top = \mat{B}$ and $\vect{c} = \mat{L}_B^{-1} \vect{b}$, what remains is

$$
\begin{aligned}
\mathcal{F} = -\frac{1}{2} \Big( &\vect{y}^\top \mat{D}^{-1} \vect{y} - \vect{c}^\top \vect{c} + \log \vert \mat{B} \vert \\
&+ \sum_{n=1}^{N} \log 2 \pi \sigma_n^2 + \sum_{n=1}^{N} \frac{v_n^\perp}{\sigma_n^2} \Big)
\end{aligned}
$$ (gp-whitened-eq-bound)

This is the {abbr}`VFE (Variational free energy)` bound of the [opening](#gp-approx-eq-bound) [@titsias2009], and we never had to form a matrix with $N$ rows and $N$ columns. The pieces come from four operations, and all of them have something to exploit:

| Operation | Without structure | Places on a grid |
|:--|:--|:--|
| 1. Factor $\mat{K}_{ZZ}$ | $M^3 / 3$ | $(M_x^3 + M_t^3) / 3$ |
| 2. Whiten: $\mat{U} = \mat{K}_{XZ} \mat{L}_{ZZ}^{-\top}$ | $N M^2$ | $N M (M_x + M_t)$ |
| 3. Add up $\mat{B}$ and $\vect{b}$ | $N M^2$ | $N M^2$ |
| 4. Factor $\mat{B}$ | $M^3 / 3$ | $M^3 / 3$ |

The kernel is a product and the places are a grid, so $\mat{K}_{ZZ} = \mat{K}_x \otimes \mat{K}_t$ is a {term}`Kronecker product <Kronecker product>` as in [3.3](#gp-grid), and so is its factor: $\mat{L}_{ZZ} = \mat{L}_x \otimes \mat{L}_t$. Instead of a factor of $2{,}700 \times 2{,}700$, we need one of $9 \times 9$ and one of $300 \times 300$.

::::{figure}
:label: fig-gp-whitened-solves

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "solves",
  "alt": "Four horizontal bars with the number of operations of each step of the bound. Without structure the second and the third are the longest. With the places on a grid the first two shrink. If the readings also repeat the same 97 places, the third one shrinks as well"
}
:::

Counted, not timed. Look at which bar is the longest before you optimise anything.
::::

This is a useful lesson about structure. The grid makes the first two operations almost free, but the third one is now the longest, and there the grid alone doesn't help. So all in all we have won a factor of two. To win more, the **readings** need a structure too. Ours have one: they sit on only 97 places $p$ along the line. At one of them, a row of $\mat{U}$ is $\vect{u}_x \otimes \vect{u}_t$ with the same $\vect{u}_x$ for all readings, and so

$$
\mat{B} = \mat{I} + \sum_{p=1}^{97} \left( \vect{u}_{x,p} \vect{u}_{x,p}^\top \right) \otimes \left( \mat{U}_{t,p}^\top \mat{D}_p^{-1} \mat{U}_{t,p} \right)
$$ (gp-whitened-eq-places)

Now a reading adds $300 \times 300$ numbers and not $2{,}700 \times 2{,}700$. On four processor cores, the simple code of [Step 3](#gp-whitened-step-3) sums up all readings in 41 seconds with 3.4 GB of memory, and this formula needs 5 seconds for the same number.

**Which part of the bound tells you what?** The last sum in [Eq. %s](#gp-whitened-eq-bound) is the fine for what the places can't see. If it is large, take more places. The rest is the score of the regression. And since the best $q$ is already inside, the bound only depends on the settings $\gvect{\theta}$ and the places, and an optimizer has six numbers to find and not 3,649,050 ($M$ means and $M (M + 1) / 2$ covariances).

```python
# 𝓕 = −½ (yᵀ D⁻¹ y − cᵀ c + Σ log 2π σ_n² + log|B| + Σ v_n^⊥ / σ_n²)
# with c = L_B⁻¹ b
def bound(B, b, lost, y, D):
    L_B = jnp.linalg.cholesky(B)
    c = jax.scipy.linalg.solve_triangular(L_B, b, lower=True)
    fit = (y**2 / D).sum() - c @ c
    logdets = jnp.log(2 * jnp.pi * D).sum() + 2 * jnp.log(jnp.diag(L_B)).sum()
    return -0.5 * (fit + logdets + lost)


# today (gaussx-infer)
# the same number, from any q(w): expected fit minus KL(q ‖ p)
def bound_of(m_w, S_w, x, t, y, D, block=20_000):
    root, fit = jnp.linalg.cholesky(S_w), 0.0
    for i in range(0, len(y), block):
        xs, ts, ys, noise = (jnp.asarray(v[i : i + block]) for v in (x, t, y, D))
        before = size**2 * jnp.exp(-2 * xs / fade)
        mean, var = gi.whitened_svgp_predict(K_ZZ, cross(xs, ts), m_w, root, before)
        # 𝔼_q[log 𝒩(y_n ∣ f_n, σ_n²)]
        fit -= 0.5 * (((ys - mean) ** 2 + var) / noise + jnp.log(2 * jnp.pi * noise)).sum()
    S = lx.MatrixLinearOperator(S_w, lx.positive_semidefinite_tag)
    return fit - gi.kl_standard_normal(m_w, S)
```

(gp-whitened-solved)=
### Running example: Twelve years of the glacier

We choose the settings with the highest bound. For this we take only one reading of each group, because the bound doesn't know that the readings of a group are copies of each other. If it sees them all, then the noise looks too small to it: with 195 places it finds a small detail of 1.0 % and not of 3.1 %.

| Setting | Symbol | Value |
|:--|:--|--:|
| Size at the front | $\sigma_f$ | 12.2 % |
| It fades inland over | $\lambda$ | 45 km |
| Reach along the line | $\ell_x$ | 36 km |
| Memory | $\ell_t$ | 0.19 years, or 71 days |
| Small detail | $\sigma_\varepsilon$ | 1.9 % |
| Factor on the provider's errors | $c$ | 1.24 |

::::{figure}
:label: fig-gp-whitened-result

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "A map of the speed with the years across and the distance inland up. It is orange until 2016, blue from 2017 to 2020, and has an orange peak in the summer of 2021 that leans to the right further inland. Below, the speed at one place with its error band, which gets wide in every winter"
}
:::

From all 211,752 readings and 2,700 weights. Choose a place, and switch to the error bar to see the polar nights.
::::

**How far inland did it go?** We compare the two years 2018 and 2019 with 2014 and 2015. At the front the glacier was 27 ± 1 % slower, 20 km inland 19 ± 1 %, and at the far end of our line, 48 km inland, still 8 ± 1 %. So the whole trunk slowed down, and the change got weaker on its way. This page can't say that the water was the reason. For this we would need the ocean in the model, and @khazendar2019 have looked at it.

**How long does a summer need?** In 2021 the front was fastest around 20 July (17 to 22 July). At 40 km it was around 20 August (11 to 27 August), with a peak that was four times smaller. So the summer needs **about a month** to arrive. Our prior knows nothing about a delay ([A1](#gp-whitened-a1)), and it is still there, because the readings say it.

### How far is this from the exact GP?

We can't compute the exact answer for all readings, but we can for a piece. We take 100 pairs of the year 2021 with 4,463 readings, and give them to both.

| Places | Every | Nats that are missing | Difference to the exact map | Error bar |
|--:|:--|--:|--:|--:|
| 195 | 12 km, 120 days | 907 | 2.8 % | 3.7 % |
| 532 | 8 km, 60 days | 201 | 2.8 % | 2.3 % |
| 909 | 6 km, 45 days | 73 | 0.9 % | 2.1 % |
| 1,359 | 6 km, 30 days | 42 | 0.8 % | 2.0 % |
| 2,025 | 6 km, 20 days | 13 | 0.2 % | 1.9 % |
| **2,700** | 6 km, 15 days | **6** | **0.1 %** | 1.9 % |
| exact GP |  | 0 | 0 | 1.9 % |

With 2,700 places we lose 6 nats out of 15,443, and the map differs by a tenth of a percent. The second row shows what the bound does **not** say. It went up by 700 nats, and the map didn't get any better. The bound is about the score and not about the error of the map.

**And the noise?** On 3,000 random readings that we give to both, the exact GP finds a small detail of 2.16 % and the bound one of 2.31 %. What the places can't see goes into the noise, but with 2,700 of them it is only a little.

(gp-whitened-test)=
### Running example: Weeks that nobody saw

The satellites are blind in every winter, so what we want to know is how good the map is in a gap. We hide 45 days in each year from 2014 to 2024, at all places, together with every pair of images that touches them. The settings and the usual speeds are found again without them. These are 46,517 readings, plus 146 false matches that we leave out. Each pair counts by what it is worth.

| | Typical error | Inside two error bars |
|:--|--:|--:|
| The same month of the other years | 8.9 % | — |
| A straight line between monthly means | 4.9 % | — |
| Exact GP on 5,000 random readings | 3.9 % | 97 % |
| SVGP with 195 places | 5.0 % | 95 % |
| SVGP with 909 places | 5.3 % | 79 % |
| **SVGP with 2,700 places** | **3.9 %** | 96 % |

::::{figure}
:label: fig-gp-whitened-hidden

:::{anywidget} figures/whitened.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The typical error in the eleven hidden windows for four methods. The other years are the worst with up to 17 percent. The SVGP and the exact GP on 5,000 readings are close together between 2 and 7 percent, and the straight line is mostly a little above them"
}
:::

Each group of dots is one hidden window. Move the slider to read the numbers.
::::

There are two lessons here.

**All readings are not better than 5,000 of them.** Inside a gap it doesn't matter how well we know its edges, and 5,000 readings know them well enough. We should have expected this: 211,752 readings are only 25,879 groups, and the glacier forgets within 71 days. So before you build an SVGP, try the exact GP on a random piece. And between other readings? We also hid a tenth of the pairs, anywhere in time. There the summary is off by 3.2 % and the 5,000 readings by 3.5 %, and nearly all of this is the noise of the hidden readings themselves. So all readings win, but not by much.

**In between, more places made it worse.** With 909 places, 45 days apart, the error is larger than with 195, and one reading in five is outside its bar. The curve can't follow the readings between two places, so it bends in the gap to make up for it. The last part of the bound has seen this. Over all readings, it is a fine of 5,987 nats with 909 places and 385 with 2,700. So keep adding places until this fine is small.

As a last check there is a satellite that sees in the dark. Sentinel-1 is a radar, and we never showed it to the model. Near the front it reads about 2 % less than the others all year, so we take this out first, place by place. In the polar nights from 2016 to 2022 the summary is then off by 4.6 %, with 97 % inside two bars. The straight line is off by 4.3 %, so in the middle of the winter, with nothing to go on, the GP is not better than a ruler. But it tells you how much to trust it.

(gp-whitened-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-whitened-a1), distance times time | the change travels, or the front has its own events | errors at the start of a summer | places that are not a grid, or a kernel with a delay |
| [A2](#gp-whitened-a2), one error per 5 km of a pair | wrong matches, or errors shared over longer distances | error bars that are too small | a likelihood with heavier tails ([11.1](#gp-zoo-step-6)), larger groups |
| [A2](#gp-whitened-a2), Gaussian noise | counts, flags, limits | no closed form for $q$ | the same regression in a loop, with natural steps ([chapter 11](#gp-ch11)) |
| [A3](#gp-whitened-a3), the places sum it up | the detail is finer than the grid | a large fine in the bound | more places, or [states in time](#gp-inducing-states) (10.6) |

(gp-whitened-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Gaussian noise, and one pass over the data takes seconds or minutes | **one solve**, [Step 3](#gp-whitened-step-3), and an optimizer only for the settings |
| Gaussian noise, and even one pass is too long | natural steps on small batches, [Eq. %s](#gp-whitened-eq-natural) and [10.2](#gp-svgp) |
| Another likelihood | whitened weights, natural steps for $q$, and a gradient optimizer for the settings |
| You have to train $q$ with a gradient optimizer | whiten, always. It costs one triangular solve |
| Single precision | whitened only |
| A product kernel in few dimensions | places on a grid, [Step 5](#gp-whitened-step-5) |
| Which shape should $\mat{S}_w$ have? | [10.3](#gp-guides) |

(gp-whitened-reference)=
## Words and symbols

:::{glossary}
Natural gradient
: A gradient step that measures distances between distributions and not between their parameters.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M = M_x M_t$ | readings, inducing places (along the line times in time) | — | — |
| $\vect{y}$ | readings, relative to the usual speed | $\mathbb{R}^{N}$ | % |
| $x$, $t$ | distance inland, time | $\mathbb{R}$ | km, year |
| $\mat{D}$, $\sigma_n^2$ | noise variances | $\mathbb{R}^{N \times N}$, diagonal | %² |
| $e_n$, $N_g$ | error of the provider, readings that share it | $\mathbb{R}$ | %, — |
| $\mat{Z}$, $\vect{u}$ | inducing places, values there | $\mathbb{R}^{M \times 2}$, $\mathbb{R}^{M}$ | —, % |
| $\mat{K}_{ZZ}$, $\mat{L}_{ZZ}$ | their covariance and its factor | $\mathbb{R}^{M \times M}$ | %², % |
| $\vect{w}$ | whitened weights, $\vect{u} = \mat{L}_{ZZ} \vect{w}$ | $\mathbb{R}^{M}$ | — |
| $q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})$ | summary, raw | $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | %, %² |
| $q(\vect{w}) = \mathcal{N}(\vect{m}_w, \mat{S}_w)$ | summary, whitened | $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | — |
| $\mat{U}$, $\vect{u}_n$ | whitened readings, and one row | $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M}$ | % |
| $\mat{B}$, $\mat{L}_B$, $\vect{b}$ | precision of the weights, its factor, right-hand side | $\mathbb{R}^{M \times M}$, $\mathbb{R}^{M}$ | — |
| $v_n^\perp$ | variance that the places can't see | $\mathbb{R}$ | %² |
| $\mathcal{F}$ | bound on the score | $\mathbb{R}$ | nats |
| $\kappa$ | condition number | $\mathbb{R}$ | — |
| $\gamma$ | step size | $\mathbb{R}$ | — |
| $\sigma_f$, $\sigma_\varepsilon$ | size of the changes, small detail | $\mathbb{R}$ | % |
| $\lambda$, $\ell_x$, $\ell_t$ | fading, reach along the line, memory | $\mathbb{R}$ | km, km, year |
| $c$ | factor on the provider's errors | $\mathbb{R}$ | — |
:::

The velocities are from ITS_LIVE, version 2 [@gardner2018ice], the software behind them is described by @lei2021, and the slow-down and its cause by @khazendar2019.
