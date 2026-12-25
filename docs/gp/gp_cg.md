---
title: "8.1 · Preconditioned CG: the mean and the evidence, from products"
subtitle: "Gaussian processes · products instead of factors"
short_title: "8.1 Preconditioned CG"
description: "DRAFT. Twenty years of CO₂ in the surface water of the North Atlantic, measured by ships. The table of the exact GP doesn't fit into the computer any more. How to solve it by guessing and correcting, when to stop, how to prepare, and how to get the score and its slopes without a factor."
label: "gp-cg"
date: "2026-12-25"
keywords: ["Gaussian processes", "conjugate gradients", "preconditioner", "pivoted Cholesky", "log-determinant", "stochastic Lanczos quadrature", "surface ocean CO2", "SOCAT", "gaussx", "pyrox"]
abbreviations:
  CG: Conjugate gradients
---

+++ {"part": "abstract"}

For twenty years, ships have measured the CO₂ in the water while they cross the North Atlantic. This makes 55,456 hourly readings, and the exact GP begins with a table of 24.6 GB that it then has to factor. We don't need the table, and we don't need the factor. We only need to multiply with the table, and for this we can compute each entry when it is its turn and forget it again. This page builds everything that we need from such products: the map, a rule for when to stop, a preparation that saves most of the steps, the score, and its slopes. The other pages of this chapter build on it.

+++

:::{admonition} This is a draft, to judge the format
:class: warning

The equations, the readings and the code are real. The figures that explain the steps are computed exactly, but with first guesses for the settings, and for the year 2016 only. The figure in a dashed frame marked **FILLER** shows invented maps, and ▢▢ stands for a result that we don't have yet. Nothing has been fitted, and nothing has been run on all 20 years.
:::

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

**Why not one map per year?** Then each table would be small, and we would be done. But the rhythm comes back every year, and a ship in the August of 2008 says something about the August of 2016. In many places this is the only thing we have. If we cut the record into years, we throw this away. So all readings belong into one table, and this table doesn't fit into a computer with 16 GB.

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
print(len(hourly))  # 55455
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

:::{prf:assumption} A rhythm and some weather
:label: gp-cg-a1
:enumerator: A1

The CO₂ around the trend is the sum of two Gaussian processes, $f \sim \mathcal{GP}(0, k)$ with

$$
k(\vect{x}, \vect{x}') = \sigma_s^2 \, m \! \left( \frac{d}{\ell_s} \right) \exp \! \left( -2 \sin^2 \frac{\pi (t - t')}{T} \right) + \sigma_w^2 \, m \! \left( \frac{d}{\ell_w} \right) m \! \left( \frac{\vert t - t' \vert}{\tau_w} \right)
$$ (gp-cg-eq-kernel)

where $d$ is the distance between the two places in km, $T$ is one year, and $m(u) = (1 + \sqrt{3} u) \, e^{-\sqrt{3} u}$ is the Matérn-3/2 shape. We call $\sigma_f^2 = \sigma_s^2 + \sigma_w^2$ the variance of the whole field.
:::

:::{aside}
**A1 breaks** at the coasts and on the shelves, where rivers and tides make their own rhythm. It also breaks if the rhythm changes over the 20 years.
:::

The first part is the **rhythm**: a yearly cycle that is different from place to place, but the same every year. The second one is the **weather** of the ocean: eddies, storms and blooms, a few hundred km wide, which are gone after a month or two. Here we use $\sigma_s = 20$ µatm, $\ell_s = 800$ km, $\sigma_w = 15$ µatm, $\ell_w = 200$ km and $\tau_w = 30$ days. These are first guesses.

:::{prf:assumption} Every reading has its own error
:label: gp-cg-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

independent of all others, with $\sigma_\varepsilon = 3$ µatm as a first guess.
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
# Shapes: N = 55,455 readings, D = 4 inputs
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


# k = season(space) · season(day) + weather(space) · weather(day)
def covariance(size_s, far_s, size_w, far_w, long_w):
    space, time = (0, 1, 2), (3,)
    # today (kernellib)
    season = kl.ActiveDims(kl.Matern(far_s, size_s**2, nu=1.5), space) * kl.ActiveDims(
        kl.Periodic(lengthscale=1.0, period=365.25), time
    )
    weather = kl.ActiveDims(kl.Matern(far_w, size_w**2, nu=1.5), space) * kl.ActiveDims(
        kl.Matern(long_w, nu=1.5), time
    )
    return season + weather


# first guesses: µatm, km, µatm, km, days
kernel = covariance(20.0, 800.0, 15.0, 200.0, 30.0)
noise = 3.0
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

**Numbers check.** For 2016 we have $N = 4{,}772$ and $\sigma_f^2 / \sigma_\varepsilon^2 = 625 / 9 = 69$, so the bound is 336,000. The real value is about 32,000. Then [Eq. %s](#gp-cg-eq-rate) promises only 1.1 % less error per step, and in fact it takes 190 steps to bring the residual to 1 %.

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

This is a guarantee, and it holds everywhere on the map. But it is a very careful one. For 2016 and $\delta = 1$ %, it says that the map is off by less than 155 µatm. In reality the largest error on our map of 15 August is below 1 µatm.

::::{figure}
:label: fig-gp-cg-curves

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Two plots against the number of steps, both with a logarithmic scale. The residual falls slowly without preparation, 190 steps to one percent, and faster and faster with 100, 400, 800 and 1,600 readings to prepare. The error of the map falls in the same way"
}
:::

Computed for the 4,772 readings of 2016. On the left what the solver sees, on the right what we care about. The error is the typical one (root mean square) over a map of 15 August.
::::

What we see in the figure is that both go down together. So the residual is a good clock, although it doesn't show the right time. A tolerance of 1 % gives a typical error of 0.1 to 0.3 µatm, which is ten times less than the noise of a single reading. For a map this is enough. If you want an honest error bar for the steps that you didn't take, and not a worst case, this is the subject of [8.6](#gp-stopping).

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
  "alt": "On the left, the ships of 2016 as thin grey lines, with the readings that are used to prepare in orange. They spread evenly over all lines. On the right, bars with the number of steps, which falls from 190 without preparation to 6 with 1,600 readings"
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

The preparation doesn't change the answer. A bad $\mat{P}$ costs you time, but it does not give you a wrong map. What changes is the $\kappa$ in [Eq. %s](#gp-cg-eq-rate), which is now the one of $\mat{P}^{-1} \mat{A}$. For 2016 and $R = 400$ it falls from 32,000 to 219, and the 190 steps become 33.

**How large should $R$ be?** The preparation has to describe the patterns that stand out of the noise, and we can count these. If $\lambda_i$ are the eigenvalues of $\mat{K}_{XX}$, then the {term}`effective dimension <Effective dimension>` is

$$
d_\text{eff} = \sum_{i=1}^{N} \frac{\lambda_i}{\lambda_i + \sigma_\varepsilon^2}
$$ (gp-cg-eq-deff)

Each pattern counts as almost 1 if it is far above the noise, and as almost 0 if it is far below. For 2016 this is 1,738 out of 4,772, which is a lot. The ocean weather is short, and most ships see weather that no other ship sees. With $R$ close to this number the steps nearly vanish (6 steps at $R = 1{,}600$). For the map alone we don't have to go this far. For the score we do, as we will see now.

:::{dropdown} Code: the map

`rank` is $R$, and `grid` has the places of the map as rows of (place, day), from `places`.

```python
import gaussx_linalg as gl

# δ, as a share of the size of the readings
tolerance = 1e-2
size = float(jnp.sqrt(jnp.mean(y**2)))
# today (gaussx-linalg)
# P = L_R L_Rᵀ + σ_ε² I, rebuilt from A at every solve
solver = gl.PreconditionedCGSolver(
    preconditioner_rank=rank, shift=noise**2, rtol=0.0, atol=tolerance * size
)
# today (pyrox-gp)
prior = px.GPPrior(kernel, where, solver=solver, matrix_free=True, jitter=0.0)
# v ≈ A⁻¹ y
posterior = prior.condition(y, jnp.asarray(noise**2))
# μ_* = k_*ᵀ v
# (M, D) → (M,)
mean = posterior.predict_mean(grid)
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
  "alt": "Three rows of dots, one dot per probe, against the exact log-determinant. Without preparation all dots are several hundred nats too high. Prepared with 400 readings they are spread around the exact value by about 110 nats, and with 1,600 readings by about 19 nats"
}
:::

The log-determinant for 2016, one dot per probe, with $J = 30$. Add probes and look at the thick lines.
::::

There are two different errors in this figure, and it is worth keeping them apart.

- **The row at the top is wrong, not only noisy.** All its probes are too high, by 660 nats on average, and more probes don't help. 30 Lanczos steps are not enough for a matrix with $\kappa = 32{,}000$. This is an error of $J$, and the preparation removes it.
- **The other two are right on average, but noisy.** One probe is typically off by 114 nats for $R = 400$ and by 19 nats for $R = 1{,}600$. With 50 probes this becomes 16 and 3 nats, since the noise only falls with $\sqrt{N_z}$.

So for the score, it is better to spend the time on the preparation than on the probes [@wenger2022]. Is 3 nats good enough? To compare two kernels that differ by 100 nats, yes. For a sampler like NUTS, which looks at differences of one nat, it is not.

:::{admonition} Tip: keep the probes fixed
:class: tip dropdown

If we draw new probes for every setting, the score jumps up and down between two settings that are almost the same, and an optimizer gets lost. With the same probes for all settings (the same `seed`), it is a smooth function that is shifted by some nats. This shift is almost the same for neighbouring settings, so the top of the hill hardly moves. The notebook on [choosing the solver](../notebooks/gp_solver_choices.ipynb) shows both curves.
:::

:::{dropdown} Code: the score

`PreconditionedCGSolver` uses its preparation for the solve, but not for its own log-determinant. So for the score we put the two parts together ourselves:

```python
# today (gaussx-linalg)
# log|A| = log|P| + tr log(P^(−½) A P^(−½)), with N_z = 50 probes and J = 30
ready = gl.PartialCholeskyPreconditioner(rank=rank, shift=noise**2)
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

One thing to remember: the slope is only as exact as this second solve. If the tolerance is loose, the slope is not exactly the slope of the score that you computed, and an optimizer that does a line search may complain.

:::{dropdown} Code: the slopes

```python
# user
# log p(y; θ) with θ = (σ_s, ℓ_s, σ_w, ℓ_w, τ_w, σ_ε)
# (6,) → ()
def score_of(settings):
    *shape, noise = settings
    strategy = gl.compose_solver(
        gl.CGSolver(rtol=0.0, atol=tolerance * size),
        preconditioner=gl.PartialCholeskyPreconditioner(rank=rank, shift=noise**2),
        logdet=gl.SLQLogdet(num_probes=50, lanczos_order=30, seed=0),
    )
    prior = px.GPPrior(
        covariance(*shape), where, solver=strategy, matrix_free=True, jitter=0.0
    )
    return prior.log_marginal(y, noise**2)


settings = jnp.array([20.0, 800.0, 15.0, 200.0, 30.0, 3.0])
# (6,) → (), (6,)
value, slopes = jax.value_and_grad(score_of)(settings)
```

We compared this with a dense solve on 955 readings of 2016 (every fifth one), with $R = 300$. The mean along 50° N is off by 0.06 µatm at most, and the score by 13 nats out of 3,651.

| Slope for | From products | Dense | Unit |
|:--|--:|--:|:--|
| $\sigma_s$ | −1.26 | −0.73 | nats per µatm |
| $\ell_s$ | 0.063 | 0.067 | nats per km |
| $\sigma_w$ | −7.64 | −7.74 | nats per µatm |
| $\ell_w$ | 0.196 | 0.197 | nats per km |
| $\tau_w$ | −2.57 | −2.66 | nats per day |
| $\sigma_\varepsilon$ | 48.6 | 45.6 | nats per µatm |
:::

(gp-cg-solved)=
### Running example: Twenty years in one solve

::::{figure}
:label: fig-gp-cg-result

:::{anywidget} figures/cg.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "FILLER. Two invented maps of the CO2 around the trend, for a day in February and a day in August. In August the south is high and the north is low, in February the other way around"
}
:::

The CO₂ around the trend on two days of 2016, from all 20 years.
::::

| Setting | Symbol | First guess | Fitted | Unit |
|:--|:--|--:|--:|:--|
| Rhythm, size and reach | $\sigma_s$, $\ell_s$ | 20, 800 | ▢▢ | µatm, km |
| Weather, size and reach | $\sigma_w$, $\ell_w$ | 15, 200 | ▢▢ | µatm, km |
| Weather, memory | $\tau_w$ | 30 | ▢▢ | days |
| Noise | $\sigma_\varepsilon$ | 3 | ▢▢ | µatm |

**What do these numbers say?** ▢▢

(gp-cg-test)=
### Running example: Hide whole cruises

Two questions. Is the answer of the solver right, and was it worth to use all 20 years?

For the first one we need a judge, so we use the year 2016 alone, where the dense solve is still possible. For the second one we hide every tenth cruise of 2016, all its readings at once, and predict them. If we hid single readings, their neighbours on the same ship would give the answer away.

| Model | Readings | Error on hidden cruises, µatm | Inside two error bars |
|:--|--:|--:|--:|
| Only the trend | 55,456 | ▢▢ | — |
| One yearly cycle per 5° box | 55,456 | ▢▢ | — |
| 2016 alone, dense | 4,772 | ▢▢ | ▢▢ |
| 2016 alone, from products | 4,772 | ▢▢ | ▢▢ |
| All 20 years, from products | 55,456 | ▢▢ | ▢▢ |

The second row is the one to beat, because it is what one would do in an afternoon without any GP. The third and the fourth have to be the same number. The error bars need one solve per place, and [8.3](#gp-caches) shows how to get them for less.

(gp-cg-cost)=
## What it costs

| | Memory | Work |
|:--|:--|:--|
| Factor the table | $N^2$ | $N^3 / 3$ |
| The preparation, once per setting | $N R$ | $N R^2$, and $R$ columns of the kernel |
| One step | $256 \, N$ | $N^2$ entries of the kernel |
| The map | $N R$ | the preparation + $j$ steps |
| The score | $N (R + J N_z)$ | the map + $J N_z$ products |
| The slopes | $N (R + N_z)$ | the score + about $j N_z$ products |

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

Two different things happen when $N$ grows. The **memory** decides if we can do it at all: a table of 45,000 readings fills 16 GB. The **work** decides if we want to: $N^3 / 3$ against $50 j N^2$, so the products win from $N \approx 150 j$ on, which is about 10,000 readings for 60 steps. This fits to what the [solver notebook](../notebooks/gp_solver_choices.ipynb) measured, where the dense solve was the fastest at all sizes up to 8,000.

| For all 20 years | Steps | Time | Memory |
|:--|--:|--:|--:|
| The map | ▢▢ | ▢▢ | ▢▢ |
| One score | ▢▢ | ▢▢ | ▢▢ |
| One score with its slopes | ▢▢ | ▢▢ | ▢▢ |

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
| So many readings that even one look at all pairs is too much | [8.5](#gp-sdd), or a simpler model, [chapter 9](#gp-ch9) |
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
