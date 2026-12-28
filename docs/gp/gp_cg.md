---
title: "8.1 · Preconditioned CG: the mean and the evidence, from products"
subtitle: "Gaussian processes · products instead of factors"
short_title: "8.1 Preconditioned CG"
description: "Twenty years of CO₂ in the surface water of the North Atlantic, measured by ships. The table of the exact GP doesn't fit into the computer any more. How to solve it by guessing and correcting, when to stop, how to prepare, and how to get the score and its slopes without a factor."
label: "gp-cg"
date: "2026-12-25"
keywords: ["Gaussian processes", "conjugate gradients", "preconditioner", "pivoted Cholesky", "log-determinant", "stochastic Lanczos quadrature", "surface ocean CO2", "SOCAT", "gaussx", "pyrox"]
abbreviations:
  CG: Conjugate gradients
---

+++ {"part": "abstract"}

For twenty years, ships have measured the CO₂ in the water while they cross the North Atlantic. This makes 55,456 hourly readings, and the exact GP begins with a table of 24.6 GB that it then has to factor. We don't need the table, and we don't need the factor. We only need to multiply with the table, and for this we can compute each entry when it is its turn and forget it again. This page builds everything that we need from such products: the map, a rule for when to stop, a preparation that saves most of the steps, the score, and its slopes. The other pages of this chapter build on it.

+++

(gp-cg-problem)=
## The problem

Every form in chapters 3 to 6 was fast because we could **factor** something: a small table, a short list of neighbours, a spectrum, a chain. In [the opening of Part II](#gp-approx) we met a patch of ocean where no form was cheap, and one of the ways out was to [keep the model and approximate the solver](#gp-approx-solver). There, however, the factor was still possible, and in fact faster. On this page we take a problem where it is not.

### Running example: The ocean breathes, and the ships listen

The North Atlantic takes up CO₂ from the air, but not everywhere and not all year. Two things work against each other. Warm water holds less gas, so the CO₂ in the water rises by about 4 % for each degree [@takahashi2009]. And in spring the algae grow and take it out again, until the winter storms bring new CO₂ up from the deep. In the south the temperature wins, in the north the algae win. So the two halves of the ocean breathe in opposite rhythm.

We know this from ships. Cargo ships, ferries and research ships carry an instrument that measures the water while they sail, and all their readings are collected in {abbr}`SOCAT (Surface Ocean CO₂ Atlas)` [@bakker2016]. We take version 2025, from 35 to 65° N and from 70° W to 0°, and average each ship over one hour.

::::{figure}
:label: fig-gp-cg-data

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the North Atlantic with the CO2 in the water, compared with the trend. In winter the north is up to 50 microatmospheres high and the south slightly low. In summer it is the other way around. A third button shows the ships of one month of 2016 as lines of dots"
}
:::

The real readings. Compare 20 winters with 20 summers, and then look at what a single month looks like: a few ships, and nothing in between.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Hourly readings, 2005 to 2024 | $N$ | 55,456 | — |
| of these, in 2016 |  | 4,772 | — |
| Cruises |  | 1,095 | — |
| Lowest and highest reading |  | 171 to 487 | µatm |
| Trend, a straight line through all readings |  | +1.5 | µatm per year |
| Standard deviation around the trend |  | 28 | µatm |
| Table $\mat{A}$ in double precision | $8 N^2$ | 24.6 | GB |

The unit is a millionth of an atmosphere: the pressure that the CO₂ in the water would have in air. (Strictly speaking it is the fugacity, which is almost the same number.)

**Why not one map per year?** Then each table would be small, and we would be done. But the rhythm comes back every year, and a ship in the August of 2008 says something about the August of 2016. In some places and years this is the only thing we have. If we cut the record into years, we throw this away. ([At the end](#gp-cg-test) we test how much this is worth.) So all readings belong into one table, and this table doesn't fit into a computer with 16 GB.

And none of the four forms helps. The ships don't sail on a grid (no [Kronecker](#gp-grid), no [FFT](#gp-fft)), the readings are not one long chain (no [Kalman filter](#gp-stream)), and a rhythm that links all years has no short list of neighbours (no [sparse precision](#gp-spacetime)).

:::{dropdown} Code: download the ships

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

SOCAT = "https://www.ncei.noaa.gov/data/oceans/ncei/ocads/data/0304549/"
SOCAT += "SOCATv2025_NorthAtlantic.tsv"
names = ["ship", "year", "month", "day", "hour", "lon", "lat", "co2", "flag"]
# 547 MB; the first 2,211 lines describe the cruises
table = pd.read_csv(
    SOCAT, sep="\t", skiprows=2211, names=names, usecols=[0, 4, 5, 6, 7, 10, 11, 29, 31]
)
table["lon"] = (table.lon + 180) % 360 - 180
inside = table.lat.between(35, 65) & table.lon.between(-70, 0)
table = table[inside & (table.flag == 2) & table.year.between(2005, 2024)]
# one mean per ship and hour
hours = table.groupby(["ship", "year", "month", "day", "hour"])
hourly = hours[["lon", "lat", "co2"]].mean().reset_index()
print(len(hourly))  # 55456
```
:::

(gp-cg-idea)=
## The idea

**ELI5: the piano tuner.** A piano has more than 200 strings, and they all pull on the same frame. If you tighten one, the others go a little flat. In theory you could write down how much every string changes every other string, and compute the right tension for all of them at once. No tuner does this. They play, **listen** to what is still off, and correct. Then they listen again. Each round the piano is closer, and they stop when nobody in the hall can hear the difference.

There is one more trick. A good tuner first gives the whole piano a rough pass, so that the tension of the frame is about right. After this the fine tuning needs only a few rounds.

Listening is a product with $\mat{A}$. What is still off is the residual. The rough pass is the preconditioner, and the hall is the tolerance.

:::{prf:algorithm} A GP from products only
:label: gp-cg-alg-gp

**Input:** readings $\vect{y}$, a kernel, the noise, a tolerance $\delta$, the size $R$ of the preparation.

1. Write a function that multiplies any vector with $\mat{A}$, without storing $\mat{A}$ ([Step 1](#gp-cg-step-1)).
2. Pick the $R$ readings that say the most, and build the preconditioner $\mat{P}$ from them ([Step 4](#gp-cg-step-4)).
3. Guess, check and correct until the residual is below $\delta$ ([Step 2](#gp-cg-step-2), [Step 3](#gp-cg-step-3)). This gives the map.
4. Send $N_z$ random probes through the same products. This gives the score ([Step 5](#gp-cg-step-5)).
5. Solve for the probes too. This gives the slopes of the score ([Step 6](#gp-cg-step-6)).

**Output:** the mean everywhere, the score, and its slopes. No factor of $\mat{A}$ is ever built.
:::

(gp-cg-model)=
## The model

Let $y_n$ be the reading $n = 1, \dots, N$ in µatm, after we take out the straight line through all readings. It was taken at a place $\vect{s}_n$ on the globe and on day $t_n$, and we write $\vect{x}_n = (\vect{s}_n, t_n)$ for both together.

:::{prf:assumption} A rhythm, some weather and the detail
:label: gp-cg-a1
:enumerator: A1

The CO₂ around the trend is the sum of three Gaussian processes, $f \sim \mathcal{GP}(0, k)$ with $k = k_s + k_w + k_d$. The first one comes back every year,

$$
k_s(\vect{x}, \vect{x}') = \sigma_s^2 \, m \! \left( \frac{d}{\ell_s} \right) \exp \! \left( -2 \sin^2 \frac{\pi (t - t')}{T} \right)
$$ (gp-cg-eq-kernel)

and the other two pass:

$$
k_w(\vect{x}, \vect{x}') = \sigma_w^2 \, m \! \left( \frac{d}{\ell_w} \right) m \! \left( \frac{\vert t - t' \vert}{\tau_w} \right)
$$

$$
k_d(\vect{x}, \vect{x}') = \sigma_d^2 \, m \! \left( \frac{d}{\ell_d} \right) m \! \left( \frac{\vert t - t' \vert}{\tau_d} \right)
$$

Here $d$ is the distance between the two places in km, $T$ is one year, and $m(u) = (1 + \sqrt{3} u) \, e^{-\sqrt{3} u}$ is the Matérn-3/2 shape. We call $\sigma_f^2 = \sigma_s^2 + \sigma_w^2 + \sigma_d^2$ the variance of the whole field.
:::

:::{aside}
**A1 breaks** at the coasts and on the shelves, where rivers and tides make their own rhythm. It also breaks if the rhythm changes over the 20 years.
:::

The first part is the **rhythm**: a yearly cycle that is different from place to place, but the same every year. The second one is the **weather** of the ocean: a warm month, a storm or a bloom that moves the CO₂ of a whole region for some weeks. The third one is the **detail**: fronts, tides and river plumes, some tens of km wide, which a ship crosses in a few hours.

| Part | Size | Reach | Memory |
|:--|--:|--:|--:|
| Rhythm | $\sigma_s = 27$ µatm | $\ell_s = 1{,}280$ km | comes back every year |
| Weather | $\sigma_w = 13$ µatm | $\ell_w = 580$ km | $\tau_w = 16$ days |
| Detail | $\sigma_d = 7$ µatm | $\ell_d = 63$ km | $\tau_d = 3.4$ hours |
| Noise ([A2](#gp-cg-a2)) | $\sigma_\varepsilon = 2.2$ µatm | — | — |

These numbers are fitted, and [further down](#gp-cg-solved) we say how. We use them on the whole page.

:::{prf:assumption} Every reading has its own error
:label: gp-cg-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

independent of all others.
:::

:::{aside}
**A2 breaks** if the instrument of one ship is off for a whole cruise. Then its readings are wrong together. This is one more kernel in the sum, "same cruise", and the products don't mind.
:::

With $\mat{K}_{XX} \in \mathbb{R}^{N \times N}$ for the kernel between all pairs of readings, the covariance of the readings is

$$
\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}
$$ (gp-cg-eq-system)

We want two things from it, and we know both from [3.1](#gp-moment-gaussian): the best guess at a new place and day $\vect{x}_*$, and the score of the settings $\gvect{\theta}$:

$$
\mu_* = \vect{k}_*^\top \vect{v}
$$ (gp-cg-eq-mean)

$$
\vect{v} = \mat{A}^{-1} \vect{y}
$$

$$
\log p(\vect{y}; \gvect{\theta}) = -\frac{1}{2} \vect{y}^\top \vect{v} - \frac{1}{2} \log \vert \mat{A} \vert - \frac{N}{2} \log 2 \pi
$$ (gp-cg-eq-score)

where $\vect{k}_* \in \mathbb{R}^N$ has the kernel between $\vect{x}_*$ and each reading. So we need the **weights** $\vect{v} \in \mathbb{R}^N$, one per reading, and the log-determinant. The usual way gets both from one Cholesky factor. We now get them without it.

:::{dropdown} Code: the readings and the kernel

```python
# Shapes: N = 55,456 readings, D = 4 inputs
# day 0 is the first of January 2015
date = pd.to_datetime(hourly[["year", "month", "day", "hour"]])
day = ((date - pd.Timestamp("2015-01-01")) / pd.Timedelta(days=1)).to_numpy()
# m + b (t − t₀) by least squares, µatm and µatm per year
rate, level = np.polyfit(day / 365.25, hourly.co2, 1)
# (N,)
y = jnp.asarray(hourly.co2 - level - rate * day / 365.25)


def places(lon, lat, day):
    """Longitude, latitude and day to km from the centre of the Earth, and day."""
    east, north = np.radians(lon), np.radians(lat)
    flat = np.cos(north)
    xyz = [flat * np.cos(east), flat * np.sin(east), np.sin(north)]
    return jnp.stack([*(6371.0 * jnp.asarray(c) for c in xyz), jnp.asarray(day)], 1)


# (N, D)
where = places(hourly.lon.to_numpy(), hourly.lat.to_numpy(), day)
```

```python
import kernellib as kl


# size² · m(distance / reach) · m(days / memory)
def passing(size, reach, memory):
    # today (kernellib)
    near = kl.ActiveDims(kl.Matern(reach, size**2, nu=1.5), (0, 1, 2))
    return near * kl.ActiveDims(kl.Matern(memory, nu=1.5), (3,))


# k = rhythm + weather + detail
def covariance(size_s, far_s, size_w, far_w, long_w, size_d, far_d, long_d):
    # today (kernellib)
    yearly = kl.ActiveDims(kl.Periodic(lengthscale=1.0, period=365.25), (3,))
    rhythm = kl.ActiveDims(kl.Matern(far_s, size_s**2, nu=1.5), (0, 1, 2)) * yearly
    return rhythm + passing(size_w, far_w, long_w) + passing(size_d, far_d, long_d)


# µatm, km | µatm, km, days | µatm, km, days
kernel = covariance(27.2, 1280.0, 12.5, 583.0, 16.3, 6.7, 62.8, 0.14)
noise = 2.19
```
:::

(gp-cg-step-1)=
### Step 1: A product is all you need

Uses [A1](#gp-cg-a1) and [A2](#gp-cg-a2).

Take any vector $\vect{u} \in \mathbb{R}^N$. The entry $n$ of the product is a sum over all readings:

$$
[\mat{A} \vect{u}]_n = \sum_{m=1}^{N} k(\vect{x}_n, \vect{x}_m) \, u_m + \sigma_\varepsilon^2 u_n
$$ (gp-cg-eq-product)

To compute it we need the row $n$ of the table, and afterwards we never look at it again. So we take 256 rows, multiply, forget them, and go on with the next 256. The memory is $256 \times N$ numbers, which is 0.1 GB instead of 24.6 GB. The price is that each product computes all $N^2 = 3.1$ billion entries again.

And here is why this chapter exists. In [Eq. %s](#gp-cg-eq-product) nobody asks where the numbers come from. If you have a faster way to multiply (an FFT, a Kronecker product, a sparse matrix), then you put it here, and nothing else on this page changes. We come back to this [at the end](#gp-cg-forms).

:::{dropdown} Code: multiply without a table

```python
import pyrox_gp as px

# today (pyrox-gp)
# K_XX as something that multiplies; 256 rows are computed, used and forgotten
prior = px.GPPrior(kernel, where, matrix_free=True, block_size=256, jitter=0.0)
```
:::

(gp-cg-step-2)=
### Step 2: Guess, check, correct

Uses [Eq. %s](#gp-cg-eq-system).

Solving $\mat{A} \vect{v} = \vect{y}$ is the same as walking to the bottom of a valley. Consider the function

$$
q(\vect{u}) = \frac{1}{2} \vect{u}^\top \mat{A} \vect{u} - \vect{u}^\top \vect{y}
$$ (gp-cg-eq-valley)

$\mat{A}$ is positive definite, so this is a bowl with a single lowest point, and at this point the slope $\mat{A} \vect{u} - \vect{y}$ is zero. This is our $\vect{v}$. At any other guess $\vect{v}_j$, the direction straight down is what we have not explained yet, the {term}`residual <Residual>`:

$$
\vect{r}_j = \vect{y} - \mat{A} \vect{v}_j
$$ (gp-cg-eq-residual)

We could walk straight down, step by step. But in a long and narrow valley this goes from one wall to the other, and each step destroys part of what the last one did. {term}`Conjugate gradients <Conjugate gradients>` [@hestenes1952] picks its directions $\vect{s}_j$ such that this cannot happen, $\vect{s}_i^\top \mat{A} \vect{s}_j = 0$ for all $i \ne j$. Then each step solves its own direction once and for all:

$$
\vect{v}_{j+1} = \vect{v}_j + a_j \vect{s}_j
$$ (gp-cg-eq-cg)

$$
a_j = \frac{\vect{r}_j^\top \vect{r}_j}{\vect{s}_j^\top \mat{A} \vect{s}_j}
$$

$$
\vect{s}_{j+1} = \vect{r}_{j+1} + \frac{\vect{r}_{j+1}^\top \vect{r}_{j+1}}{\vect{r}_j^\top \vect{r}_j} \, \vect{s}_j
$$

We start with $\vect{v}_0 = \vect{0}$ and $\vect{s}_0 = \vect{r}_0 = \vect{y}$. The surprising part is the last line. It is enough to correct the new direction with the previous one, and it is automatically right for all the older ones. So we keep four vectors and no history.

::::{figure}
:label: fig-gp-cg-steps

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "99 real readings of one ship from 35 degrees north, 54 degrees west to 49 degrees north, 14 degrees west, and the guess after a chosen number of steps. After two steps the guess only has the long slope, after ten steps most of the bumps. Bars below show what is not explained yet"
}
:::

One real crossing of August 2016, solved in your browser. Add the steps one by one: the long slope comes first, the short bumps later. Then go back to 2 steps and prepare with a few readings ([Step 4](#gp-cg-step-4)).
::::

How many steps do we need? In exact arithmetic at most $N$, but this is not why anybody uses it. In practice it is the {term}`condition number <Condition number>` $\kappa$ that decides, the largest eigenvalue of $\mat{A}$ over the smallest. It says how long and narrow the valley is:

$$
{\Vert \vect{v}_j - \vect{v} \Vert}_{\mat{A}} \le 2 \left( \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \right)^j {\Vert \vect{v} \Vert}_{\mat{A}}
$$ (gp-cg-eq-rate)

with the length ${\Vert \vect{u} \Vert}_{\mat{A}}^2 = \vect{u}^\top \mat{A} \vect{u}$.

For a GP we can see where $\kappa$ comes from. The smallest eigenvalue is at least $\sigma_\varepsilon^2$, because of the noise. The largest one is at most the sum of all of them, which is $N (\sigma_f^2 + \sigma_\varepsilon^2)$. So

$$
\kappa \le N \left( 1 + \frac{\sigma_f^2}{\sigma_\varepsilon^2} \right)
$$ (gp-cg-eq-kappa)

**More readings and better instruments make the problem harder.** This is a bit unfair, but it makes sense: many good readings of the same water agree on the broad pattern, which makes the large eigenvalues larger, and they differ only by the noise, which keeps the small ones small.

**Numbers check.** For 2016 we have $N = 4{,}772$ and $\sigma_f^2 / \sigma_\varepsilon^2 = 941 / 4.8 = 196$, so the bound is about 940,000. The real value is about 155,000. Then [Eq. %s](#gp-cg-eq-rate) promises only 0.5 % less error per step. It goes faster than this, but it still takes 267 steps to bring the residual to 1 %.

(gp-cg-step-3)=
### Step 3: When to stop

:::{prf:assumption} Close enough is good enough
:label: gp-cg-a3
:enumerator: A3

We accept the first $\vect{v}_j$ with

$$
\Vert \vect{r}_j \Vert \le \delta \Vert \vect{y} \Vert
$$ (gp-cg-eq-stop)

for a {term}`tolerance <Tolerance>` $\delta$ that we choose.
:::

:::{aside}
**A3 breaks** if you need the last digits, for example for a small difference between two maps. Then use the same tolerance and the same preparation for both.
:::

The solver knows the residual at every step. But we are interested in the map, and the residual is not the error of the map. How are they connected? From [Eq. %s](#gp-cg-eq-residual) we get $\vect{v} - \vect{v}_j = \mat{A}^{-1} \vect{r}_j$, so the map is off by $\vect{k}_*^\top \mat{A}^{-1} \vect{r}_j$. We split this with the Cauchy–Schwarz inequality:

$$
\vert \mu_* - \vect{k}_*^\top \vect{v}_j \vert \le \sqrt{\vect{k}_*^\top \mat{A}^{-1} \vect{k}_*} \; \sqrt{\vect{r}_j^\top \mat{A}^{-1} \vect{r}_j}
$$

The first root is at most $\sigma_f$, because $\sigma_f^2 - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*$ is the variance of the posterior, and this is never negative. For the second one, no eigenvalue of $\mat{A}^{-1}$ is larger than $1 / \sigma_\varepsilon^2$. So

$$
\vert \mu_* - \vect{k}_*^\top \vect{v}_j \vert \le \frac{\sigma_f}{\sigma_\varepsilon} \Vert \vect{r}_j \Vert
$$ (gp-cg-eq-bound)

**Units check.** $\sigma_f / \sigma_\varepsilon$ has no unit and the residual is in µatm ✓.

This is a guarantee, and it holds everywhere on the map. But it is a very careful one. For 2016 and $\delta = 1$ %, it says that the map is off by less than 260 µatm. In reality the largest error on our map of 15 August is below 1 µatm.

::::{figure}
:label: fig-gp-cg-curves

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Two plots against the number of steps, both with a logarithmic scale. The residual falls slowly without preparation, 267 steps to one percent, and faster and faster with 100, 400, 800 and 1,600 readings to prepare. The error of the map falls in the same way"
}
:::

Computed for the 4,772 readings of 2016. On the left what the solver sees, on the right what we care about. The error is the typical one (root mean square) over a map of 15 August.
::::

What we see in the figure is that both go down together. So the residual is a good clock, although it doesn't show the right time. A tolerance of 1 % gives a typical error of 0.2 to 0.3 µatm, which is seven to ten times less than the noise of a single reading. For a map this is enough. If you want an honest error bar for the steps that you didn't take, and not a worst case, this is the subject of [8.6](#gp-stopping).

:::{admonition} Tip: the tolerance in the code is a different one
:class: tip dropdown

gaussx (through lineax) checks each entry of the residual on its own: $\vert r_{j,n} \vert \le \texttt{atol} + \texttt{rtol} \, \vert y_n \vert$. With `atol=0`, a single reading close to zero can keep the solver busy for hundreds of steps. So we set `rtol=0` and give `atol` in µatm: $\delta$ times the root mean square of the readings. This is a bit stricter than [Eq. %s](#gp-cg-eq-stop), because now the largest entry has to pass and not the typical one.
:::

(gp-cg-step-4)=
### Step 4: Prepare, and most of the steps disappear

Uses [Eq. %s](#gp-cg-eq-kappa).

The rough pass of the tuner is a matrix $\mat{P} \in \mathbb{R}^{N \times N}$ that looks like $\mat{A}$ but is easy to solve with. We take the kernel of a few readings only:

$$
\mat{P} = \mat{L}_R \mat{L}_R^\top + \sigma_\varepsilon^2 \mat{I}
$$ (gp-cg-eq-ready)

where $\mat{L}_R \in \mathbb{R}^{N \times R}$ is a {term}`pivoted Cholesky factor <Pivoted Cholesky factor>` of $\mat{K}_{XX}$ that we stop after $R$ columns [@harbrecht2012]. It works like this. Look for the reading that we know the least about, given the ones we already picked. Take it, compute its column of $\mat{K}_{XX}$, and update what we know about the others. Repeat $R$ times. We only ever compute $R$ columns of the table.

::::{figure}
:label: fig-gp-cg-pivots

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "pivots",
  "alt": "On the left, the ships of 2016 as thin grey lines, with the readings that are used to prepare in orange. They spread evenly over all lines. On the right, bars with the number of steps, which falls from 267 without preparation to 11 with 1,600 readings"
}
:::

The readings in the order in which they are picked, for 2016. They keep away from each other in space and in time, since two readings of the same water say the same thing.
::::

Solving with $\mat{P}$ is cheap, because the {term}`Woodbury identity <Woodbury identity>` turns it into a small system of size $R$:

$$
\mat{P}^{-1} \vect{r} = \frac{1}{\sigma_\varepsilon^2} \left( \vect{r} - \mat{L}_R (\sigma_\varepsilon^2 \mat{I} + \mat{L}_R^\top \mat{L}_R)^{-1} \mat{L}_R^\top \vect{r} \right)
$$ (gp-cg-eq-woodbury)

In conjugate gradients we then replace the residual by the prepared residual $\mat{P}^{-1} \vect{r}_j$ whenever we choose a direction. That is the only change:

:::{prf:algorithm} Preconditioned conjugate gradients
:label: gp-cg-alg

**Input:** products with $\mat{A}$, solves with $\mat{P}$, the readings $\vect{y}$ and a tolerance $\delta$.

1. Start with $\vect{v} = \vect{0}$, $\vect{r} = \vect{y}$, and $\vect{s} = \vect{q} = \mat{P}^{-1} \vect{r}$.
2. While $\Vert \vect{r} \Vert > \delta \Vert \vect{y} \Vert$:
   1. Multiply: $\vect{w} = \mat{A} \vect{s}$. This is the only expensive line.
   2. Correct: $a = \vect{r}^\top \vect{q} / \vect{s}^\top \vect{w}$ and $\vect{v} \leftarrow \vect{v} + a \vect{s}$.
   3. Check: $\vect{r}' = \vect{r} - a \vect{w}$ and $\vect{q}' = \mat{P}^{-1} \vect{r}'$.
   4. Turn: $\vect{s} \leftarrow \vect{q}' + (\vect{r}'^\top \vect{q}' / \vect{r}^\top \vect{q}) \, \vect{s}$, then $\vect{r} \leftarrow \vect{r}'$ and $\vect{q} \leftarrow \vect{q}'$.

**Output:** the weights $\vect{v}$, and the residual that is left.
:::

The preparation doesn't change the answer. A bad $\mat{P}$ costs you time, but it does not give you a wrong map. What changes is the $\kappa$ in [Eq. %s](#gp-cg-eq-rate), which is now the one of $\mat{P}^{-1} \mat{A}$. For 2016 and $R = 400$ it falls from 155,000 to 238, and the 267 steps become 31.

**How large should $R$ be?** The preparation has to describe the patterns that stand out of the noise, and we can count these. If $\lambda_i$ are the eigenvalues of $\mat{K}_{XX}$, then the {term}`effective dimension <Effective dimension>` is

$$
d_\text{eff} = \sum_{i=1}^{N} \frac{\lambda_i}{\lambda_i + \sigma_\varepsilon^2}
$$ (gp-cg-eq-deff)

Each pattern counts as almost 1 if it is far above the noise, and as almost 0 if it is far below. For 2016 this is 3,369 out of 4,772, which is a lot. Most of these patterns are detail: almost every ship crosses fronts that no other ship sees.

Do we need $R = 3{,}369$ then? Luckily no. The broad patterns are the ones with the huge eigenvalues, and these are few. The first 400 readings catch them, and what is left are many small patterns that are all more or less alike. This is exactly what conjugate gradients are good at. So for the map a small $R$ is enough. For the score it is worth to go further, as we will see now.

:::{dropdown} Code: the map

`rank` is $R$ (we take 4,000 for all 20 years), and `grid` has the places of the map as rows of (place, day), from `places`.

We hand over the `diagonal` and one `column` at a time. A solver that you only give the numbers $R$ and $\sigma_\varepsilon^2$, like `PreconditionedCGSolver`, has to get each column from a full product, and for all 20 years these are 1,600 products before the first step. The map comes in pieces of 500 places, because the table between 8,400 places and 55,456 readings doesn't fit either.

```python
import gaussx_linalg as gl


# user
# P = L_R L_Rᵀ + σ_ε² I, from the diagonal and R columns of the kernel
def prepare(kernel, noise):
    # today (kernellib)
    table = kl.ImplicitKernelOperator(kernel, where)
    # today (gaussx-linalg)
    return gl.PartialCholeskyPreconditioner.from_operator(
        table,
        rank,
        shift=noise**2,
        diagonal=kernel.diag(where),
        column=lambda n: kernel(where, where[n][None])[:, 0],
    )


ready = prepare(kernel, noise)
# δ, as a share of the size of the readings
tolerance = 1e-2
size = float(jnp.sqrt(jnp.mean(y**2)))
# today (gaussx-linalg)
solver = gl.compose_solver(
    gl.CGSolver(rtol=0.0, atol=tolerance * size), preconditioner=ready
)
# today (pyrox-gp)
prior = px.GPPrior(kernel, where, solver=solver, matrix_free=True, jitter=0.0)
# v ≈ A⁻¹ y
posterior = prior.condition(y, jnp.asarray(noise**2))
# μ_* = k_*ᵀ v, 500 places at a time
# (M, D) → (M,)
parts = [posterior.predict_mean(grid[i : i + 500]) for i in range(0, len(grid), 500)]
mean = jnp.concatenate(parts)
```
:::

(gp-cg-step-5)=
### Step 5: The score, from random probes

Uses [Eq. %s](#gp-cg-eq-score).

The first term of the score comes for free, and it is even better than the map. For conjugate gradients that start at zero, one can show that

$$
\vect{y}^\top \vect{v} - \vect{y}^\top \vect{v}_j = {\Vert \vect{v} - \vect{v}_j \Vert}_{\mat{A}}^2
$$ (gp-cg-eq-fit)

The error is a square. So if the weights are off by 1 %, then this term is off by 0.01 %, and always to the same side: we think that the model fits a bit better than it does.

The hard part is $\log \vert \mat{A} \vert$. Without a factor there is no diagonal to read it from. We first use the preparation, for which we know the determinant exactly, and look only at the rest:

$$
\log \vert \mat{A} \vert = \log \vert \mat{P} \vert + \mathrm{tr} \log \! \left( \mat{P}^{-1/2} \mat{A} \mat{P}^{-1/2} \right)
$$ (gp-cg-eq-logdet)

If $\mat{P}$ is good then the matrix in the brackets is close to $\mat{I}$, and its logarithm is close to zero. We call this logarithm $\mat{M} \in \mathbb{R}^{N \times N}$. Now we need its trace, and there is a simple trick for a matrix that we can only multiply with. Take a {term}`probe <Random probes>` $\vect{z} \in \{-1, 1\}^N$ with random signs. Then

$$
\mathbb{E}[\vect{z}^\top \mat{M} \vect{z}] = \sum_{n, m} M_{nm} \, \mathbb{E}[z_n z_m] = \sum_n M_{nn} = \mathrm{tr} \, \mat{M}
$$

because two different signs are $+1$ as often as $-1$ when we multiply them. So we average over $N_z$ probes:

$$
\mathrm{tr} \, \mat{M} \approx \frac{1}{N_z} \sum_{p=1}^{N_z} \vect{z}_p^\top \mat{M} \vect{z}_p
$$ (gp-cg-eq-probes)

What is left is the product with a logarithm. For each probe we take $J$ {term}`Lanczos steps <Lanczos steps>`. They need the same products as conjugate gradients, and they squeeze the matrix into a small tridiagonal one, $\mat{T}_J \in \mathbb{R}^{J \times J}$ with $J \approx 30$. Its logarithm is easy, and its first entry is what we need [@ubaru2017]:

$$
\vect{z}^\top \mat{M} \vect{z} \approx N \, [\log \mat{T}_J]_{11}
$$ (gp-cg-eq-slq)

::::{figure}
:label: fig-gp-cg-probes

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "probes",
  "alt": "Three rows of dots, one dot per probe, against the exact log-determinant. Without preparation all dots are more than 800 nats too high. Prepared with 400 readings they are spread around the exact value by about 120 nats, and with 1,600 readings by about 60 nats"
}
:::

The log-determinant for 2016, one dot per probe, with $J = 30$. Add probes and look at the thick lines.
::::

There are two different errors in this figure, and it is worth keeping them apart.

- **The row at the top is wrong, not only noisy.** All its probes are too high, by 1,235 nats on average, and more probes don't help. 30 Lanczos steps are not enough for a matrix with $\kappa = 155{,}000$. This is an error of $J$, and the preparation removes it.
- **The other two are right on average, but noisy.** One probe is typically off by 118 nats for $R = 400$ and by 60 nats for $R = 1{,}600$. With 50 probes this becomes 17 and 9 nats, since the noise only falls with $\sqrt{N_z}$.

So for the score, it is better to spend the time on the preparation than on the probes [@wenger2022preconditioning]. Half the spread saves four times the probes. Is 9 nats good enough? To compare two kernels that differ by 100 nats, yes. For a sampler like NUTS, which looks at differences of one nat, it is not.

:::{admonition} Tip: keep the probes fixed
:class: tip dropdown

If we draw new probes for every setting, the score jumps up and down between two settings that are almost the same, and an optimizer gets lost. With the same probes for all settings (the same `seed`), it is a smooth function that is shifted by some nats. This shift is almost the same for neighbouring settings, so the top of the hill hardly moves. The notebook on [choosing the solver](../notebooks/08_products/00_gp_solver_choices.ipynb) shows both curves.
:::

:::{dropdown} Code: the score

The same preparation, and now also a rule for the log-determinant:

```python
# today (gaussx-linalg)
# log|A| = log|P| + tr log(P^(−½) A P^(−½)), with N_z = 50 probes and J = 30
strategy = gl.compose_solver(
    gl.CGSolver(rtol=0.0, atol=tolerance * size),
    preconditioner=ready,
    logdet=gl.SLQLogdet(num_probes=50, lanczos_order=30, seed=0),
)
# today (pyrox-gp)
prior = px.GPPrior(kernel, where, solver=strategy, matrix_free=True, jitter=0.0)
# log p(y; θ)
# → ()
score = prior.log_marginal(y, jnp.asarray(noise**2))
```
:::

(gp-cg-step-6)=
### Step 6: The slopes, without looking inside the solver

Uses [Eq. %s](#gp-cg-eq-score).

To fit the settings we need the slope of the score for each $\theta_i$. We take the derivative of [Eq. %s](#gp-cg-eq-score) by hand:

$$
\frac{\partial \log p}{\partial \theta_i} = \frac{1}{2} \vect{v}^\top \frac{\partial \mat{A}}{\partial \theta_i} \vect{v} - \frac{1}{2} \mathrm{tr} \! \left( \mat{A}^{-1} \frac{\partial \mat{A}}{\partial \theta_i} \right)
$$ (gp-cg-eq-slopes)

The first term needs only the weights that we already have. The second one is a trace, so we use probes again [@gardner2018]:

$$
\mathrm{tr} \! \left( \mat{A}^{-1} \frac{\partial \mat{A}}{\partial \theta_i} \right) \approx \frac{1}{N_z} \sum_{p=1}^{N_z} (\mat{A}^{-1} \vect{z}_p)^\top \frac{\partial \mat{A}}{\partial \theta_i} \vect{z}_p
$$

This is one solve per probe, and then it is good for **all** settings at once. We can send all right-hand sides through the products together, so a block of 256 rows is computed once and used 51 times.

**What about automatic differentiation?** This is the part where one can do it wrong. If we let JAX differentiate through the loop of conjugate gradients, it has to remember every step, and it gives us the slope of an unfinished calculation. But we know what the loop computes: a solution of $\mat{A} \vect{v} = \vect{y}$. If we change $\theta_i$ a little, the equation has to stay true,

$$
\frac{\partial \mat{A}}{\partial \theta_i} \vect{v} + \mat{A} \frac{\partial \vect{v}}{\partial \theta_i} = \vect{0}
$$

$$
\frac{\partial \vect{v}}{\partial \theta_i} = -\mat{A}^{-1} \frac{\partial \mat{A}}{\partial \theta_i} \vect{v}
$$ (gp-cg-eq-implicit)

So the derivative of a solve is **one more solve with the same matrix**. We need no memory of the steps, and we can use the same preparation. lineax does it like this, and so everything in gaussx and pyrox that calls it. You just write `jax.grad`.

**And the preparation?** It also depends on the settings, but the answer doesn't depend on the preparation. So we may build $\mat{P}$ once, outside of the function that we differentiate, and make a new one when the settings have moved. This saves the $R$ columns at every step of the fit. You can also build it inside. Then gaussx takes its derivative from the $R$ columns alone, and the slopes are just as good. For 5,000 readings and $R = 1{,}600$ the whole calculation then needs 3 GB. If JAX has to remember every step of the factorization, as with gaussx before 0.11.3, it asks for 102 GB.

**And the probes?** gaussx takes the derivative of the log-determinant through its 30 Lanczos steps, for all probes at once. This needs memory for $J^2$ numbers per probe and reading. If this is too much, write `SLQLogdet(..., probe_batch_size=10)`. The probes are the same, and so are the score and the slopes, but only ten of them are in memory at a time. The price is that each batch is computed once more on the way back. For 10,000 readings this needs 2.3 GB instead of 6 GB. For all 55,456 it still needs 36 GB, because the derivative of the Lanczos steps now keeps one table of $N \times N$ numbers, which is the table that we wanted to avoid. So for the slopes, this is the limit today.

One thing to remember: the slope is only as exact as this second solve. If the tolerance is loose, the slope is not exactly the slope of the score that you computed, and an optimizer that does a line search may complain.

:::{dropdown} Code: the slopes

```python
# user
# log p(y; θ) with θ = (σ_s, ℓ_s, σ_w, ℓ_w, τ_w, σ_d, ℓ_d, τ_d, σ_ε)
# (9,) → ()
def score_of(settings):
    *shape, noise = settings
    # today (pyrox-gp)
    # the strategy, and P in it, comes from outside: built once for many settings
    prior = px.GPPrior(
        covariance(*shape), where, solver=strategy, matrix_free=True, jitter=0.0
    )
    return prior.log_marginal(y, noise**2)


settings = jnp.array([27.2, 1280.0, 12.5, 583.0, 16.3, 6.7, 62.8, 0.14, 2.19])
# (9,) → (), (9,)
value, slopes = jax.value_and_grad(score_of)(settings)
```

We compared this with a dense solve on 955 readings of 2016 (every fifth one), with $R = 300$. The mean along 50° N is off by 0.05 µatm at most, and the score by 2.6 nats out of 3,520.

| Slope for | From products | Dense | Unit |
|:--|--:|--:|:--|
| $\sigma_s$ | −1.00 | −1.08 | nats per µatm |
| $\ell_s$ | 0.032 | 0.033 | nats per km |
| $\sigma_w$ | −6.07 | −6.11 | nats per µatm |
| $\ell_w$ | 0.068 | 0.070 | nats per km |
| $\tau_w$ | 0.53 | 0.50 | nats per day |
| $\sigma_d$ | −12.3 | −12.0 | nats per µatm |
| $\ell_d$ | 0.042 | 0.042 | nats per km |
| $\tau_d$ | 82.9 | 79.0 | nats per day |
| $\sigma_\varepsilon$ | −4.63 | −4.50 | nats per µatm |
:::

(gp-cg-solved)=
### Running example: Twenty years in one solve

**Where the settings come from.** We need many scores to fit nine numbers, and for this we don't need all readings at once. We took eight parts of the record, four draws of whole cruises from all years and four single years, with 1,700 to 5,500 readings each. The sum of their eight dense scores is what we maximised. This is a common shortcut, and the settings are then fixed for everything else. The 110 cruises that we hide below were not in it.

The two kinds of parts agree on the size of the rhythm, on the detail and on the noise. They don't agree on the reach of the rhythm (1,450 km from the cruises, 930 km from the single years), and not on the weather: from single years alone it is gone after one day, which is the shortest that we allowed. So take the 1,280 km and the 16 days as rough numbers.

Then we solve once, for all 55,456 readings and with $R = 4{,}000$. After 44 steps the residual is at 1 %.

::::{figure}
:label: fig-gp-cg-result

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "Two maps of the CO2 around the trend, for a day in February and a day in August of 2016. In August the south is up to 76 microatmospheres high and the north up to 64 low. In February it is the other way around, but weaker"
}
:::

The CO₂ around the trend on two days of 2016, from all 20 years.
::::

The two halves breathe in opposite rhythm, as we said at the start. South of Greenland the water has 29 µatm more than the trend in February and 33 less in August. Between 35 and 45° N it is 6 less and 38 more. In the figure at the top of the page, this had holes wherever no ship went.

Two checks. If we go on for 28 more steps, until the residual is at 0.01 %, the maps change by 0.26 µatm typically and by 0.6 at most. And the effective dimension, which we get from eight random probes, is 38,561 out of 55,456. So a preparation with 4,000 readings is far below it, and it is still good enough, for the reason we saw in [Step 4](#gp-cg-step-4).

(gp-cg-test)=
### Running example: Hide the ships

Two questions. Is the answer of the solver right, and was it worth to use all 20 years?

**Is it right?** For this we need a judge, so we use the year 2016 alone, where the dense solve is still possible. On the hidden readings of that year, the products and the dense solve differ by 0.17 µatm typically and by 0.36 µatm at most. So yes, at a tolerance of 1 % the solver is not what we have to worry about.

**Was it worth it?** We hide every tenth cruise of the 20 years, all its readings at once, and predict them. If we hid single readings, their neighbours on the same ship would give the answer away. And then we do something harder: we pretend that no ship sailed in 2016 at all. For this one we also fit the settings again, without 2016.

| Model | 110 hidden cruises | Inside two error bars | No ships in 2016 |
|:--|--:|--:|--:|
| Only the trend | 25.7 µatm | — | 26.9 µatm |
| A yearly cycle per 5° box | 15.8 µatm | — | 13.1 µatm |
| A GP that sees one year only, dense | 14.2 µatm | 91 % | nothing to work with |
| The GP on all years, from products | **14.1 µatm** | 90 % | **12.1 µatm** |

The second row is what one would do in an afternoon without any GP: a mean, a wave per year and a wave per half year for each box. It is a serious rival.

::::{figure}
:label: fig-gp-cg-hidden

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "One dot per hidden cruise, the error of the GP on all 20 years against the error of a rival. Against the yearly cycle most dots are below the diagonal. Against a GP that sees one year only they are scattered around it"
}
:::

The typical error on each hidden cruise. Below the dashed line, the GP on all 20 years is the better one.
::::

What we see is not what we expected when we started this page.

- **For a hidden cruise, one year is enough.** With 14.1 against 14.2 µatm there is no difference. Nine out of ten cruises are still there, so there is nearly always another ship close by in the same year, and it knows more than all the Augusts before.
- **If no ship sails, the 20 years are all we have.** Then the GP is off by 12.1 µatm. This is less than half of the error of the trend, and a bit better than the cycle per box (by 0.3 to 1.7 µatm, if we draw the cruises again). This is where the rhythm pays off.
- **The error bars are a little too small.** About 90 % of the hidden readings are inside two error bars, and it should be 95 %. A few cruises are wrong as a whole, one of them by more than 60 µatm. This is where [A2](#gp-cg-a2) breaks.

So if you want a map of a year with many ships, cut the record and use the dense solve. If you want a map for the years, the months or the places without ships, then you need everything in one table, and this page. The error bars need one solve per place, and [8.3](#gp-caches) shows how to get them for less.

(gp-cg-cost)=
## What it costs

| | Memory | Work |
|:--|:--|:--|
| Factor the table | $N^2$ | $N^3 / 3$ |
| The preparation, once per setting | $N R$ | $N R^2$, and $R$ columns of the kernel |
| One step | $256 \, N$ | $N^2$ entries of the kernel |
| The map | $N R$ | the preparation + $j$ steps |
| The score | $N (R + J N_z)$ | the map + $J N_z$ products |
| The slopes | $N (R + J^2 N_z)$ | about three times the score |

::::{figure}
:label: fig-gp-cg-cost

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Memory and work against the number of readings, on logarithmic scales. The table passes 16 gigabytes at about 45,000 readings, the products stay below one gigabyte for our 55,456. The work of the products falls below the one of the factor at about 10,000 readings for 60 steps"
}
:::

Counted, not timed, with $R = 1{,}600$ and about 50 operations for one entry of the kernel (a rough count). The dotted lines are our two problems.
::::

Two different things happen when $N$ grows. The **memory** decides if we can do it at all: a table of 45,000 readings fills 16 GB. The **work** decides if we want to: $N^3 / 3$ against $50 j N^2$, so the products win from $N \approx 150 j$ on, which is about 10,000 readings for 60 steps. This fits to what the [solver notebook](../notebooks/08_products/00_gp_solver_choices.ipynb) measured, where the dense solve was the fastest at all sizes up to 8,000.

| With pyrox, on four cores | 10,000 readings, $R = 1{,}600$ | All 55,456 readings |
|:--|--:|--:|
| The map | 49 s, 1.4 GB | 37 minutes, 4 GB |
| One score | 66 s, 1.4 GB | about 50 minutes |
| One score with its slopes | 3 minutes, 7 GB | about 2 hours, 58 GB (ten probes at a time: 36 GB) |

The first column is measured, and so is the map of all readings, with $R = 4{,}000$. The other two times are rough estimates, since the work grows with $N^2$ and one step takes 20 seconds. The memory for the slopes of all readings is what JAX asks for when it compiles them. gaussx also asks each single reading to be below the tolerance, not only the typical one, so it takes more than the 44 steps from above. So this is why we fitted the settings on parts of the record: 25 scores with slopes on all readings would run for more than a day. With a GPU all of this is much faster, because a product is just the kind of work that a GPU is made for.

(gp-cg-forms)=
## One case per form

Nothing in Steps 2 to 6 knows that we have a table of kernel values. So whenever one of the four forms loses its factorization, we can look for what it still has: a fast product, and an easier problem nearby that we can use to prepare.

| Form | What breaks the factor | The product that is left | Prepare with |
|:--|:--|:--|:--|
| [Moment](#gp-ch3) | too many readings, anywhere | $\mat{K}_{XX}$, block by block | the readings that say the most (this page) |
| [Moment, on a grid](#gp-grid) | holes in the grid | the Kronecker product of the full grid, then forget the holes | see [8.4](#gp-holes) |
| [Precision](#gp-ch4) | a mesh in three dimensions, where the sparse factor fills up | the sparse matrix itself | coarser meshes (multigrid) |
| [Spectral](#gp-ch5) | edges that don't join, or uneven noise | an FFT on a larger ring | the ring itself, solved by one FFT |
| [State space](#gp-ch6) | a second term that is not a chain | one pass of the filter, plus the second term | the chain alone, by a Kalman smoother |

In every row the preparation is **the problem that we could have solved**, if the world were a little simpler. This is a good way to look for one.

One warning for the precision form. There we solve with $\gmat{\Lambda}_{x \mid y}$, and the broad patterns are its **smallest** eigenvalues and not the largest. A pivoted Cholesky factor picks up the large ones, so it is of no use there.

(gp-cg-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-cg-a1), one kernel | the shelves have their own rhythm | large misses close to the coast | one more term in the sum, the products don't mind |
| [A2](#gp-cg-a2), independent errors | one instrument is off for a whole cruise | a cruise that is wrong as a whole | a term "same cruise" |
| [A2](#gp-cg-a2), noise that is not tiny | $\sigma_\varepsilon \to 0$ | $\kappa$ explodes, hundreds of steps | a larger $R$, or a small extra noise |
| [A3](#gp-cg-a3), a tolerance | the residual stops falling | more steps, and nothing happens | double precision, then a larger $R$ |

(gp-cg-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings | the dense solve, [chapter 3](#gp-ch3) |
| A grid, a chain, or short lists of neighbours | the form that fits, [chapters 4 to 6](#gp-ch4) |
| More readings, and a smooth field ($d_\text{eff}$ up to a few thousand) | **this page** |
| You need whole maps, not only the mean | [8.2](#gp-pathwise), one solve per map |
| You need error bars at many places | [8.3](#gp-caches) |
| A grid with holes | [8.4](#gp-holes) |
| So many readings that even one look at all pairs is too much | [8.5](#gp-sdd), or a simpler model, [chapter 9](#gp-lowrank) |
| You have to stop early, and want to know what it costs you | [8.6](#gp-stopping) |
| NUTS over the settings | not this score. It is too noisy unless $R$ is large |

(gp-cg-reference)=
## Words and symbols

:::{glossary}
Pivoted Cholesky factor
: A Cholesky factor that takes the points in the order of how much news they bring, so one can stop after a few columns.

Effective dimension
: How many patterns of the kernel stand out of the noise. It says how large the preparation has to be.

Lanczos steps
: Products with a matrix that squeeze it into a small tridiagonal one, as seen from one starting vector.

Tolerance
: The part of the readings that we leave unexplained when we stop.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $R$ | readings, readings used to prepare | — | — |
| $\vect{y}$ | readings around the trend | $\mathbb{R}^{N}$ | µatm |
| $\vect{x}_n = (\vect{s}_n, t_n)$ | place and day of a reading | $\mathbb{R}^{4}$ | km, days |
| $\mat{K}_{XX}$, $\mat{A}$ | covariance of the field, and of the readings | $\mathbb{R}^{N \times N}$ | µatm² |
| $\vect{v}$, $\vect{v}_j$ | the weights, and the weights after $j$ steps | $\mathbb{R}^{N}$ | 1/µatm |
| $\vect{r}_j$ | residual | $\mathbb{R}^{N}$ | µatm |
| $\vect{s}_j$, $a_j$ | direction and length of a step | $\mathbb{R}^{N}$, $\mathbb{R}$ | |
| $\delta$ | tolerance | $\mathbb{R}$ | — |
| $\mat{P}$, $\mat{L}_R$ | preconditioner and its factor | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N \times R}$ | µatm², µatm |
| $\kappa$, $d_\text{eff}$ | condition number, effective dimension | $\mathbb{R}$ | — |
| $\vect{z}_p$, $N_z$ | probes, and how many | $\{-1, 1\}^{N}$ | — |
| $J$, $\mat{T}_J$ | Lanczos steps, and their small matrix | $\mathbb{R}^{J \times J}$ | — |
| $\mat{M}$ | logarithm of the prepared matrix | $\mathbb{R}^{N \times N}$ | — |
| $\vect{k}_*$, $\mu_*$ | covariances with a new place, and the best guess there | $\mathbb{R}^{N}$, $\mathbb{R}$ | µatm², µatm |
| $\sigma_s$, $\ell_s$, $\sigma_w$, $\ell_w$, $\tau_w$, $\sigma_\varepsilon$ | settings $\gvect{\theta}$ | $\mathbb{R}^{6}$ | µatm, km, days |
| $\sigma_f$ | size of the whole field, $\sqrt{\sigma_s^2 + \sigma_w^2}$ | $\mathbb{R}$ | µatm |

$\vect{s}_n$ with a reading $n$ is a place, and $\vect{s}_j$ with a step $j$ is a direction. They never meet in one equation.
:::

Conjugate gradients are from @hestenes1952. The idea to run a whole GP on products, with probes for the score, is worked out by @gardner2018, and @wang2019 took it to more than a million readings.
