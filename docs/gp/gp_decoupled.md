---
title: "10.7 · Decoupled samples: Matheron with inducing points"
subtitle: "Gaussian processes · because there is too much data"
short_title: "10.7 Decoupled samples"
description: "Drifting profilers measured the warm layer under the Arctic sea ice. How much of the basin is warmer than 1 °C, and how sure are we? How to draw whole samples from a small summary of 743,730 readings: random waves for the prior, and a correction from the inducing places."
label: "gp-decoupled"
date: "2026-12-26"
keywords: ["Gaussian processes", "decoupled sampling", "pathwise conditioning", "inducing points", "random Fourier features", "variance starvation", "Arctic Ocean", "ice-tethered profilers", "pyrox"]
---

+++ {"part": "abstract"}

With inducing places we can press millions of readings into a small summary, and then every prediction is cheap. But a prediction is a mean and an error bar at one place, and some questions need a whole possible world. We could draw the world from random waves, and let the readings choose the weights of these waves. This works for a few readings. With many, the waves have to use all their freedom to go through the data, and nothing is left for the places without data. In this tutorial we split the work. The waves only draw the prior, where they are good. The readings speak through the inducing places, where they are already summarized. Matheron's rule puts the two together, and each sample is again a function that we can ask anywhere.

+++

(gp-decoupled-problem)=
## The problem

In [7.2](#gp-matheron) we learned a rule for samples: draw from the prior, look at how much the draw misses the readings, and spread this miss over the map. In [8.2](#gp-pathwise) we wrote the draw as a sum of random waves and the correction as a sum over the readings, and so each sample became a function. But it needs one weight for each reading, and one solve per draw to find them.

Now we have so many readings that we don't want to touch them again for each draw. In this chapter we replace them by a summary at a few [inducing places](#gp-fitc-vfe). Can we draw samples from the summary alone? Yes, and it is cheaper than anything in chapter 8. There is also a shortcut that looks even simpler, and we will see why it fails exactly when there are many readings.

### Running example: The warm layer under the ice

Under the Arctic sea ice the water is close to freezing. But a few hundred metres further down there is a warm layer. It is water from the Atlantic, which comes in through Fram Strait between Greenland and Svalbard, sinks under the cold and fresh surface water, and flows around the basin for years [@woodgate2001]. On its way it cools. The warmest temperature of a profile is called the {term}`core <Core>` of the layer, and oceanographers use it to follow this water.

How do you measure a sea with ice on top? You let the ice carry the instrument. An ice-tethered profiler [@toole2006] hangs on a cable under a floe, climbs up and down a few times a day, and sends each profile home. We take all of them from 2007 and 2008 in the World Ocean Database [@mishonov2024]. This is 27 instruments and 11,442 profiles north of Fram Strait, and we average each profile in slices of 10 m, from 100 to 740 m.

::::{figure}
:label: fig-gp-decoupled-data

:::{anywidget} figures/decoupled.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map around the North Pole with the tracks of 27 drifting instruments. The warmest temperature of their profiles is below 0.7 degrees on the side of Canada and Alaska and above 1 degree on the side of Siberia and near Fram Strait. Next to it, profiles of temperature against depth with their warmest point between 200 and 560 m"
}
:::

The real readings. Tap a track to see its profile, and look at how the core gets colder and deeper on the way to Canada.
::::

So here is the question: **on 1 January 2008, how much of the deep basin has a core warmer than 1 °C, and how sure are we?** The instruments go where the ice goes, and large parts of the map have no track at all. An error bar at each place and depth is not enough here. The core is the maximum of a whole profile, and the area depends on all places together.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings, each the mean of 10 m of a profile | | 743,730 | — |
| Visits, one instrument over four days | $V$ | 1,363 | — |
| Depths | $L$ | 65 | — |
| Numbers that we use, $N = V L$ | $N$ | 88,595 | — |
| Coldest and warmest core of a visit | | 0.39, 1.89 | °C |
| Shallowest and deepest core of a visit | | 200, 560 | m |
| The deep basin, in squares of 50 km | | 4.06 | million km² |
| Places and depths on the map, $1{,}623 \times 65$ | $P$ | 105,495 | — |

A visit is the mean profile of one instrument over four days, in which it drifts about 20 km and makes 8 profiles. Profiles that are this close tell us the same, so we lose very little by this. The covariance of all single readings would need 4.4 TB, and the one of the visits still 63 GB.

:::{dropdown} Code: download the profiles

```python
import tempfile
import urllib.request

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np

jax.config.update("jax_enable_x64", True)

ICE = "https://noaa-wod-pds.s3.amazonaws.com/{0}/wod_drb_{0}.nc"
# 65 slices of 10 m, and their middles
EDGES = np.arange(95, 746, 10)
z = EDGES[:-1] + 5.0


# user
# km on a flat, equal-area map around the pole
def flat(lon, lat):
    r = 2 * 6371 * np.sin(np.radians(90 - lat) / 2)
    return r * np.sin(np.radians(lon)), -r * np.cos(np.radians(lon))


# user
# one row per profile: east, north, day, instrument, and the mean of each slice
def profiles(year):
    rows = []
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        urllib.request.urlretrieve(ICE.format(year), file.name)
        with netCDF4.Dataset(file.name) as nc:
            lon, lat, day = (
                nc[name][:].filled(np.nan) for name in ("lon", "lat", "time")
            )
            size = nc["Temperature_row_size"][:].filled(0).astype(int)
            both = size == nc["z_row_size"][:].filled(0)
            name = netCDF4.chartostring(nc["WOD_cruise_identifier"][:])
            depth, warm = (nc[key][:].filled(np.nan) for key in ("z", "Temperature"))
            good = nc["Temperature_WODflag"][:].filled(9) == 0
    end = np.cumsum(size)
    # days since the first day of 2007; the file counts from 1770
    day = day - (np.datetime64("2007-01-01") - np.datetime64("1770-01-01")).astype(int)
    x, y = flat(lon, lat)
    for i in np.flatnonzero((lat > 70) & (y > -850) & (size > 100) & both):
        own = slice(end[i] - size[i], end[i])
        t, d = warm[own][good[own]], depth[own][good[own]]
        keep = (t > -2.5) & (t < 10) & (d >= EDGES[0]) & (d < EDGES[-1])
        box = np.digitize(d[keep], EDGES) - 1
        count = np.bincount(box, minlength=len(z))
        if count.min() > 0:
            number = int(name[i][2:])
            rows.append(
                [x[i], y[i], day[i], number, *np.bincount(box, t[keep]) / count]
            )
    return rows


table = np.array(profiles(2007) + profiles(2008))
# a visit: the mean of what one instrument measured in four days
_, first, visit, count = np.unique(
    table[:, 3] * 1000 + table[:, 2] // 4,
    return_index=True,
    return_inverse=True,
    return_counts=True,
)
total = np.zeros((len(first), table.shape[1]))
np.add.at(total, visit, table)
visits = total / count[:, None]
# east, north, day (V, 3) and temperature in °C (V, L)
place, celsius = visits[:, :3], visits[:, 4:]
print(len(table) * len(z), "readings in", len(place), "visits")
```

The two files have 240 MB together. The bucket is public and needs no account.
:::

(gp-decoupled-idea)=
## The idea

**ELI5: the coastline on a new map.** Imagine that you draw maps of islands that nobody has visited completely. Your friend sails around the known half, and gives you a list of a few hundred points where the coast is. Now you need a complete map. In the unknown half you can only invent a coast, and it has to look like a real one. So you invent a coast for the whole island, without looking at the list. Then you check the points, and wherever your coast is wrong you bend it until it fits. Close to the points you follow your friend, and far from them you keep what you invented. For a second map you invent a new coast.

The shortcut is to use a set of a hundred stamps with pieces of coast, and to choose and turn them until all points fit. With a few points this looks great. With many points you need all stamps to fit them, and they also decide what the unknown half looks like. So all your maps show the same invented coast, and somebody will believe it.

:::{prf:algorithm} Decoupled samples
:label: gp-decoupled-alg

**Input:** readings with a known noise, a stationary kernel, and $M$ inducing places $\mat{Z}$.

1. Press the readings into the summary $q(\vect{u})$ at the places, once ([Step 2](#gp-decoupled-step-2)).
2. For each draw, take new random waves $f_0^{(s)}$ from the prior ([Step 6](#gp-decoupled-step-6)).
3. Draw the values $\vect{u}^{(s)}$ from the summary, and compare them with $f_0^{(s)}(\mat{Z})$ ([Step 5](#gp-decoupled-step-5)).
4. Turn the miss into $M$ weights $\vect{v}^{(s)}$ with the factor of $\mat{K}_{ZZ}$ ([Step 6](#gp-decoupled-step-6)).
5. Ask the function anywhere, and compute what you want to know from each draw ([Step 7](#gp-decoupled-step-7)).

**Output:** $S$ functions. The readings are only used in the first step.
:::

(gp-decoupled-model)=
## The model

:::{prf:assumption} The temperature is a mean profile plus a Gaussian process
:label: gp-decoupled-a1
:enumerator: A1

Let's assume that the temperature at $\vect{x} = (x_\text{E}, x_\text{N}, t, z)$, a place, a day and a depth, is

$$
T(\vect{x}) = m(z) + s(z) \, f(\vect{x})
$$

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{5} \rho + \frac{5}{3} \rho^2 \right) \exp\left( -\sqrt{5} \rho \right)
$$

$$
\rho^2 = \frac{(x_\text{E} - x_\text{E}')^2 + (x_\text{N} - x_\text{N}')^2}{\ell^2} + \frac{(t - t')^2}{\tau^2} + \frac{(z - z')^2}{\ell_z^2}
$$ (gp-decoupled-eq-kernel)

where $m(z)$ and $s(z)$ are the mean and the spread of the profiles at each depth, in °C, and every instrument counts the same in them. So $f$ has no unit, and it says how many spreads the water is warmer than usual. $\ell$ is the reach in km, $\tau$ the memory in days, and $\ell_z$ the reach along the depth in m.
:::

:::{aside}
**A1 breaks** if the layer moves up or down as a whole. Then the warm part of the profile is at another depth, and this isn't a sum of a mean and a Gaussian. We will [see it](#gp-decoupled-test).
:::

:::{prf:assumption} Each visit has ripples of its own
:label: gp-decoupled-a2
:enumerator: A2

Eddies and layers that are smaller than the way between two visits belong to one visit only. For the profile of visit $v$, divided by $s$ after $m$ is taken off,

$$
\vect{y}_v = f(\vect{x}_v, \cdot) + \gvect{\varepsilon}_v
$$

$$
\gvect{\varepsilon}_v \sim \mathcal{N}(\vect{0}, \mat{R})
$$

$$
R_{ij} = \sigma_r^2 \left( 1 + \sqrt{3} \, \frac{|z_i - z_j|}{\ell_r} \right) \exp\left( -\sqrt{3} \, \frac{|z_i - z_j|}{\ell_r} \right) + \sigma_\varepsilon^2 \delta_{ij}
$$ (gp-decoupled-eq-reading)

where $\mat{R} \in \mathbb{R}^{L \times L}$ is the same for all visits. All readings together have the noise $\mat{D} = \mat{I}_V \otimes \mat{R}$, which is one small block again and again.
:::

:::{aside}
**A2 breaks** if two instruments sit in the same eddy. Then their ripples are the same, and we count this eddy twice.
:::

:::{prf:assumption} The places tell the whole story
:label: gp-decoupled-a3
:enumerator: A3

Let $\vect{u} = f(\mat{Z}) \in \mathbb{R}^{M}$ be the values at $M$ inducing places $\mat{Z} \in \mathbb{R}^{M \times 4}$. We look for the posterior among the distributions

$$
q(f, \vect{u}) = p(f \mid \vect{u}) \, q(\vect{u})
$$

$$
q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})
$$ (gp-decoupled-eq-family)

So the readings may change what we think about $\vect{u}$, and nothing else. This is the assumption of the whole chapter [@titsias2009].
:::

:::{aside}
**A3 breaks** if there are too few places. The more readings and the smaller the noise, the more places we need.
:::

The [best settings](#gp-decoupled-result) for our visits are $\sigma_f = 1.43$, $\ell = 588$ km, $\tau = 978$ days, $\ell_z = 102$ m, $\sigma_r = 0.27$ over $\ell_r = 253$ m, and $\sigma_\varepsilon = 0.05$. At a depth of 300 m, where $s = 0.40$ °C, the ripples are 0.11 °C.

(gp-decoupled-step-1)=
### Step 1: The core is not the core of the mean

Uses [A1](#gp-decoupled-a1).

Why can't we just take the best map and look for the warmest depth? Because the maximum isn't linear. For any random profile,

$$
\mathbb{E}\Big[ \max_z T(z) \Big] \ge \max_z \mathbb{E}\big[ T(z) \big]
$$ (gp-decoupled-eq-max)

since the maximum of each profile is at least as large as its value at any fixed depth. So the best map is too cold in its cores, by an amount that depends on how unsure we are. On our map the mean core is 0.97 °C on the best map, and 1.02 °C (0.95 to 1.11) over the samples.

The area is a second step of the same kind. We count the squares $c$ with a core above 1 °C,

$$
A^{(s)} = \Delta A \sum_{c} \mathbf{1}\Big[ \max_z T^{(s)}(\vect{x}_c, z) > 1 \Big]
$$ (gp-decoupled-eq-area)

where $\Delta A = 0.0025$ million km² is the area of one square. We could compute the chance of each square alone, and their sum is even the right mean of $A$. But for its spread we need to know if the squares are warm together, or one instead of the other. This is in the sample as a whole, and nowhere else.

(gp-decoupled-step-2)=
### Step 2: Press the visits into a few places

Uses [A2](#gp-decoupled-a2) and [A3](#gp-decoupled-a3).

This is the algebra of [9.1](#gp-lowrank) and of the [bound of 10.1](#gp-fitc-vfe-step-3), so we go through it quickly. Factor $\mat{K}_{ZZ} = \mat{L}_{ZZ} \mat{L}_{ZZ}^\top$, and use the whitened values $\vect{w}$ with $\vect{u} = \mat{L}_{ZZ} \vect{w}$. A reading sees them through

$$
\mat{U} = \mat{K}_{XZ} \mat{L}_{ZZ}^{-\top} \in \mathbb{R}^{N \times M}
$$

and the best summary under [A3](#gp-decoupled-a3) is

$$
\mat{B} = \mat{I} + \mat{U}^\top \mat{D}^{-1} \mat{U}
$$

$$
q(\vect{w}) = \mathcal{N}\left( \mat{B}^{-1} \mat{U}^\top \mat{D}^{-1} \vect{y}, \; \mat{B}^{-1} \right)
$$ (gp-decoupled-eq-summary)

Both $\mat{B}$ and the right side are sums over the visits. We go once through the data, add up, and then we can forget it. Because all visits have the same block $\mat{R}$, one factor of size 65 takes the ripples out of all of them.

Where do we put the places? We start with the visits themselves, at every third depth, and take one after the other. Each time we take the place that we know least about, given the ones that we have. This is a pivoted Cholesky factor, the same tool that built the [preconditioner in 8.1](#gp-cg-step-4). We take $M = 2{,}000$ of them.

:::{dropdown} Code: the kernel and the places

```python
import gaussx_sketch as gs
import kernellib as kl
from jax.scipy.linalg import solve_triangular

# the best settings, for temperatures divided by s(z)
theta = {"size": 1.43, "reach": 588.0, "memory": 978.0, "tall": 102.0}
theta |= {"ripple": 0.271, "ripple_tall": 253.0, "noise": 0.050}

# m(z) and s(z): every instrument counts the same
_, who = np.unique(visits[:, 3], return_inverse=True)
share = 1 / np.bincount(who)[who]
share /= share.sum()
m = jnp.asarray(share @ celsius)
s = jnp.sqrt(jnp.asarray(share) @ (jnp.asarray(celsius) - m) ** 2)
# (V, L)
y = (jnp.asarray(celsius) - m) / s

# today (kernellib)
# k(ρ) = σ² (1 + √5 ρ + 5ρ²/3) exp(−√5 ρ)
scales = jnp.array([theta["reach"], theta["reach"], theta["memory"], theta["tall"]])
kernel = kl.Matern(variance=theta["size"] ** 2, lengthscale=scales, nu=2.5)
# R = σ_r² (Matérn-3/2) + σ_ε² I, what belongs to one visit only
own = kl.Matern(variance=theta["ripple"] ** 2, lengthscale=theta["ripple_tall"], nu=1.5)
depths = jnp.asarray(z)[:, None]
R = own(depths, depths) + theta["noise"] ** 2 * jnp.eye(len(z))


# user
# places (P, 3) at every depth → (P L, 4)
def at_depths(where, depths=z):
    where = jnp.asarray(where)
    rows = jnp.repeat(where, len(depths), axis=0)
    return jnp.column_stack([rows, jnp.tile(jnp.asarray(depths), len(where))])


# today (gaussx-sketch)
# Z: always take the place that we know least about
some = at_depths(place, z[::3])
_, pivots = gs.rp_cholesky(
    jnp.full(len(some), theta["size"] ** 2),
    lambda i: kernel(some, some[i][None])[:, 0],
    2000,
    pivoting="greedy",
)
# (M, 4)
Z = some[pivots]
```
:::

:::{dropdown} Code: the summary

```python
import gaussx_infer as gi


JITTER = 1e-6
# K_ZZ = L Lᵀ and R = C Cᵀ
L = jnp.linalg.cholesky(kernel(Z, Z) + JITTER * jnp.eye(len(Z)))
C = jnp.linalg.cholesky(R)


# user
# what 50 visits add to B and to the right side, with their ripples taken to one
@jax.jit
def add(sums, part):
    where, seen = part
    # Uᵀ = L⁻¹ K_ZX, (M, 50 L)
    U = solve_triangular(L, kernel(Z, at_depths(where)), lower=True)
    white = lambda a: solve_triangular(C, a.reshape(-1, len(z)).T, lower=True)
    U, seen = white(U).reshape(len(z), len(Z), -1), white(seen)
    B, b = sums
    U = U.transpose(1, 0, 2).reshape(len(Z), -1)
    return (B + U @ U.T, b + U @ seen.reshape(-1)), None


B, b = jnp.eye(len(Z)), jnp.zeros(len(Z))
for i in range(0, len(place), 50):
    (B, b), _ = add((B, b), (jnp.asarray(place[i : i + 50]), y[i : i + 50]))
# today (gaussx-infer)
# q(w) = 𝒩(B⁻¹ b, B⁻¹), with u = L w: the mean, and a factor of the covariance
mean, spread = gi.natural_to_mean_chol(b, -0.5 * B)
```
:::

(gp-decoupled-step-3)=
### Step 3: The shortcut, and why it starves

Uses [Eq. %s](#gp-decoupled-eq-summary).

Here is the shortcut. In [8.2](#gp-pathwise-step-2) we wrote the prior as a sum of $F$ random waves. So why not write **everything** with them? Take $F$ waves once, call their values at one place $\gvect{\phi}(\vect{x}) \in \mathbb{R}^{F}$, and let the readings choose the weights:

$$
f(\vect{x}) \approx \gvect{\phi}(\vect{x})^\top \vect{w}
$$

$$
\vect{w} \sim \mathcal{N}(\vect{0}, \mat{I})
$$

This is Bayesian linear regression, with the same equations as in Step 2 and $\gmat{\Phi}$ instead of $\mat{U}$. We need no inducing places, and a sample of $\vect{w}$ gives a function directly. We also did this in [9.4](#gp-features), and it was fine there. What can go wrong?

Take some place $\vect{x}_*$ far from all readings. Its waves $\gvect{\phi}(\vect{x}_*)$ are a list of $F$ numbers. As soon as $N \ge F$ readings are different enough, we can write this list as a mix of the lists of the readings:

$$
\gvect{\phi}(\vect{x}_*) = \gmat{\Phi}^\top \vect{c}
$$

$$
f(\vect{x}_*) = \vect{c}^\top f(\mat{X})
$$ (gp-decoupled-eq-mix)

So in this model the value at $\vect{x}_*$ is a fixed mix of the values at the readings, no matter how far away it is. If we know those, we know everything. For independent noise $\sigma_\varepsilon^2$, the variance that is left is smaller than the one of the readings' own noise in this mix:

:::{important} Variance starvation
$$
\op{Var}[f(\vect{x}_*) \mid \vect{y}] = \gvect{\phi}_*^\top \left( \mat{I} + \frac{\gmat{\Phi}^\top \gmat{\Phi}}{\sigma_\varepsilon^2} \right)^{-1} \gvect{\phi}_* \; \le \; \sigma_\varepsilon^2 \, \lVert \vect{c} \rVert^2
$$ (gp-decoupled-eq-starve)

where $\vect{c}$ is the shortest mix that solves [Eq. %s](#gp-decoupled-eq-mix). If every place is measured $n$ times, the right side is divided by $n$. So with more readings at the same places the error bar goes to zero **everywhere**, also where nobody ever looked.
:::

The exact Gaussian process doesn't do this. There the variance far away stays $\sigma_f^2$, however often we measure somewhere else. And the mean suffers too: the weights are chosen to fit the readings, and what they do in between is an accident. The more waves we use, the later it happens, but it happens for any fixed number. This is known as {term}`variance starvation <Variance starvation>` [@wilson2020].

::::{figure}
:label: fig-gp-decoupled-starve

:::{anywidget} figures/decoupled.mjs
:css: figures/start.css

{
  "figure": "starve",
  "alt": "A pretend line of 3,000 km with readings at both ends and a gap of 1,050 km in the middle. With 20 shared waves and 200 readings, all orange draws run together through the gap, while the exact band is wide. With places and own waves the green draws fill the exact band"
}
:::

A pretend line under the ice, with a gap in the middle. Add readings and watch the orange draws in the gap. They get surer and surer, about a place without a single reading. Then switch to the places.
::::

:::{dropdown} Where does the bound come from?

Leave out the $\mat{I}$ in [Eq. %s](#gp-decoupled-eq-starve). The matrix in the brackets gets smaller, so its inverse gets larger, and

$$
\op{Var}[f(\vect{x}_*) \mid \vect{y}] \le \sigma_\varepsilon^2 \, \gvect{\phi}_*^\top \left( \gmat{\Phi}^\top \gmat{\Phi} \right)^{-1} \gvect{\phi}_*
$$

The shortest solution of [Eq. %s](#gp-decoupled-eq-mix) is $\vect{c} = \gmat{\Phi} (\gmat{\Phi}^\top \gmat{\Phi})^{-1} \gvect{\phi}_*$. Its squared length is exactly the term after $\sigma_\varepsilon^2$. And if every reading is there $n$ times, $\gmat{\Phi}^\top \gmat{\Phi}$ is $n$ times larger.
:::

(gp-decoupled-step-4)=
### Step 4: Places alone are also too sure

Uses [Eq. %s](#gp-decoupled-eq-family).

Now back to the places. The simplest sample is to draw $\vect{u}$ from the summary and to connect the values with the kernel, $k(\vect{x}, \mat{Z}) \mat{K}_{ZZ}^{-1} \vect{u}$. Is this enough? Look at the variance of $f(\vect{x})$ under [A3](#gp-decoupled-a3). It has two parts, one for each factor of $q$:

$$
\op{Var}_q[f(\vect{x})] = \underbrace{k(\vect{x}, \vect{x}) - \vect{k}_Z^\top \mat{K}_{ZZ}^{-1} \vect{k}_Z}_{\text{what the places can't see}} + \underbrace{\vect{k}_Z^\top \mat{K}_{ZZ}^{-1} \, \mat{S} \, \mat{K}_{ZZ}^{-1} \vect{k}_Z}_{\text{what we don't know about the places}}
$$ (gp-decoupled-eq-parts)

where $\vect{k}_Z = k(\mat{Z}, \vect{x}) \in \mathbb{R}^{M}$. The simple sample only has the second part. The first one comes from $p(f \mid \vect{u})$, and far from all places it is all there is: $\sigma_f^2$. If we forget it, the samples go back to the mean there, all of them.

For a mean and an error bar we just add the first part. For a sample we have to draw it, and it is correlated between places. The direct way is to build its covariance for all $P$ places of the map and to factor it. For our map this matrix has 89 GB.

(gp-decoupled-step-5)=
### Step 5: Matheron's rule, with places instead of readings

Uses [A3](#gp-decoupled-a3) and [Eq. %s](#gp-matheron-eq-rule).

But we know how to draw from a prior that is tied to some values. This is what [Matheron's rule](#gp-matheron-step-3) does. In 7.2 the values were the readings. Here they are $\vect{u}$, and they have no noise. So take a draw $f_0$ from the prior, look at it at the places, and correct the miss:

:::{important} A decoupled sample
$$
f(\cdot) = \underbrace{f_0(\cdot)}_{\text{a draw from the prior}} + \; k(\cdot, \mat{Z}) \, \mat{K}_{ZZ}^{-1} \big( \underbrace{\vect{u}}_{\text{from } q(\vect{u})} - f_0(\mat{Z}) \big)
$$ (gp-decoupled-eq-rule)

has exactly the distribution $q(f)$ of [A3](#gp-decoupled-a3), if $f_0 \sim \mathcal{GP}(0, k)$ and $\vect{u} \sim q(\vect{u})$ are independent.
:::

Let's check it. Sort the terms into two groups:

$$
f = \Big( f_0 - k(\cdot, \mat{Z}) \mat{K}_{ZZ}^{-1} f_0(\mat{Z}) \Big) + k(\cdot, \mat{Z}) \mat{K}_{ZZ}^{-1} \vect{u}
$$

The first group is what is left of $f_0$ when its values at the places are taken out. It has the mean zero, and its covariance is

$$
k(\vect{x}, \vect{x}') - k(\vect{x}, \mat{Z}) \, \mat{K}_{ZZ}^{-1} \, k(\mat{Z}, \vect{x}')
$$

which is the covariance of $p(f \mid \vect{u})$, and for $\vect{x} = \vect{x}'$ it is the first part of [Eq. %s](#gp-decoupled-eq-parts). The second group is the mean of $p(f \mid \vect{u})$. The two are independent because $f_0$ and $\vect{u}$ are. So for each $\vect{u}$ we get a draw from $p(f \mid \vect{u})$, and with $\vect{u} \sim q$ this is $q(f)$.

This is why it is called **decoupled** [@wilson2020; @wilson2021]. The prior and the readings are now two separate jobs, and each one gets the tool that is good at it. Waves are good for a stationary prior over the whole space, and the kernel at the places is good for a correction that has to go through many readings and then has to end.

::::{figure}
:label: fig-gp-decoupled-rule

:::{anywidget} figures/decoupled.mjs
:css: figures/start.css

{
  "figure": "rule",
  "alt": "The pretend line with a gap. First a purple random curve that ignores twelve orange dots. Then vertical bars from the curve to the dots and a blue correction that goes to zero in the gap. Last a green curve through the dots that follows the purple one in the middle of the gap"
}
:::

One sample in three steps. Take another draw, and look at the gap: there it keeps the waves that it was born with.
::::

(gp-decoupled-step-6)=
### Step 6: Waves for the prior, weights for the places

Uses [Eq. %s](#gp-decoupled-eq-rule) and [Eq. %s](#gp-pathwise-eq-waves).

For $f_0$ we take the random waves of [8.2](#gp-pathwise-step-2), and now they are harmless, because no reading ever touches their weights. For the draw $s$,

$$
f_0^{(s)}(\vect{x}) = \sigma_f \sqrt{\frac{2}{F}} \sum_{i=1}^{F} a_i^{(s)} \cos\big( \gvect{\omega}_i^{(s)\top} \vect{x} + b_i^{(s)} \big)
$$

$$
\mat{K}_{ZZ} \vect{v}^{(s)} = \vect{u}^{(s)} - f_0^{(s)}(\mat{Z})
$$ (gp-decoupled-eq-weights)

with $a_i \sim \mathcal{N}(0, 1)$, a random phase $b_i$, and wavenumbers $\gvect{\omega}_i \in \mathbb{R}^4$ from the spectrum of the kernel. We already have the factor of $\mat{K}_{ZZ}$, so the weights cost two triangular solves. The sample is

$$
f^{(s)}(\vect{x}) = f_0^{(s)}(\vect{x}) + \sum_{m=1}^{M} k(\vect{x}, \vect{z}_m) \, v_m^{(s)}
$$ (gp-decoupled-eq-sample)

These are $6F + M$ numbers for each draw, and one value costs $F + M$ terms. Compare this with 8.2: there the sum went over all $N$ readings, and each draw needed a solve with $\mat{A}$.

Two warnings from 8.2 still hold. Each draw needs **its own** waves, or the spread is wrong. With new waves the covariance is right for any $F$, and more waves only make the shape more Gaussian. We take $F = 1{,}024$.

:::{dropdown} Code: one hundred functions

```python
import pyrox_gp as px

# today (pyrox-gp)
prior = px.SparseGPPrior(kernel=kernel, Z=Z, jitter=JITTER)
guide = px.WhitenedGuide(mean=mean, scale_tril=spread)
sampler = px.DecoupledPathwiseSampler(prior, guide, n_features=1024)
paths = sampler.sample_paths(jax.random.key(0), n_paths=100)
# °C at the pole on 1 January 2008, 300 m deep: slice 20 of every draw
# (100, 1)
pole = paths(jnp.array([[0.0, 0.0, 365.0, z[20]]]))
pole = m[20] + s[20] * pole
print(z[20], "m:", round(pole.mean(), 2), "±", round(pole.std(), 2), "°C")
```

`WhitenedGuide` tells the sampler that our summary is about $\vect{w}$ and not about $\vect{u}$. The sampler then does Steps 5 and 6. In the last lines we ask all draws for the temperature under the North Pole.
:::

(gp-decoupled-step-7)=
### Step 7: Count the warm squares

Uses [Eq. %s](#gp-decoupled-eq-area) and [Eq. %s](#gp-decoupled-eq-sample).

Now each draw is a possible ocean, and we can do with it what we would do with the real one. We go through the basin a few squares at a time, evaluate all depths of all draws, and keep only the warmest temperature and its depth. We never have the whole map of all depths in memory. And because the draws are functions, the blocks fit together: a front that ends at the edge of one block goes on in the next one.

:::{dropdown} Code: the cores of the whole basin

```python
from scipy.ndimage import label

FLOOR = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv?altitude"
FLOOR += "%5B(66):6:(90)%5D%5B(-180):15:(180)%5D"

# squares of 50 km where the sea is deeper than 1 km, in one piece with the pole
with urllib.request.urlopen(FLOOR) as answer:
    lines = answer.read().decode().splitlines()[2:]
lat, lon, height = np.array([line.split(",") for line in lines], float).T
edges = np.arange(-2500, 2501, 50)
floor, _, _ = np.histogram2d(*flat(lon, lat), bins=(edges, edges), weights=height)
number, _, _ = np.histogram2d(*flat(lon, lat), bins=(edges, edges))
middle = edges[:-1] + 25.0
piece, _ = label((floor < -1000 * number) & (middle > -850))
i, j = np.nonzero(piece == piece[50, 50])
# (squares, 3), all on 1 January 2008
squares = np.column_stack([middle[i], middle[j], np.full(len(i), 365.0)])


# user
# the warmest of the 65 depths of every draw, °C and m: (P, 3) → (draws, P) twice
@jax.jit
def cores(where):
    warm = m + s * paths(at_depths(where)).reshape(-1, len(where), len(z))
    return warm.max(axis=2), jnp.asarray(z)[warm.argmax(axis=2)]


# 14 squares at a time, because a call holds draws x places x waves numbers
blocks = np.array_split(squares, len(squares) // 14)
warm, deep = (
    np.concatenate(part, axis=1) for part in zip(*map(cores, blocks), strict=True)
)
# million km² with a core above 1 °C, one number a draw
area = 0.05**2 * (warm > 1).sum(axis=1)
print("area above 1 °C:", np.quantile(area, [0.025, 0.5, 0.975]), "million km²")
```

We do 14 squares at a time because the sampler holds one number for each draw, place and wave.
:::

(gp-decoupled-result)=
## What we get

First the settings. We take 160 random visits at every third depth, which are 3,520 numbers, and maximize the exact score of [chapter 1](#gp-start). We do this eight times and take the median.

| Setting | Symbol | Best value | Lowest and highest of eight | Unit |
|:--|:--|--:|--:|:--|
| Size | $\sigma_f$ | 1.43 | 1.14, 1.58 | — |
| Reach | $\ell$ | 588 | 390, 682 | km |
| Memory | $\tau$ | 978 | 280, 1,265 | days |
| Reach along the depth | $\ell_z$ | 102 | 85, 111 | m |
| Size of the ripples | $\sigma_r$ | 0.27 | 0.22, 0.34 | — |
| Reach of the ripples | $\ell_r$ | 253 | 199, 333 | m |
| Noise | $\sigma_\varepsilon$ | 0.050 | 0.043, 0.054 | — |

A reach of 588 km and a memory of almost three years: this layer is large and slow. The ripples are the part that surprised us. They are about a fifth of the field, they reach over 250 m of depth, and without them the model would believe each visit far too much.

With these settings we draw 200 oceans for 1 January 2008.

::::{figure}
:label: fig-gp-decoupled-result

:::{anywidget} figures/decoupled.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "A map of the deep Arctic basin in squares of 50 km. The core is warm on the side of Siberia and cold towards Canada and Alaska, with a front near the North Pole. Next to it, histograms of the area with a core above 1 degree, around 1.7 million square kilometres for places plus own waves and a bit narrower without the prior's part"
}
:::

The basin on 1 January 2008. Compare the best map with some draws, first the temperature and then the depth. The chance map shows where we are not sure.
::::

| 1 January 2008, median and 95 % of the draws | Core above 1 °C, million km² | Core less than 300 m deep, million km² | Mean core, °C |
|:--|--:|--:|--:|
| Places plus own waves | 1.69 (1.48 to 1.86) | 1.16 (0.73 to 1.54) | 1.02 (0.95 to 1.11) |
| Places, without the prior's part | 1.65 (1.47 to 1.77) | 1.16 (0.75 to 1.45) | 0.97 (0.93 to 1.04) |
| 2,000 shared waves | 1.77 (1.68 to 1.84) | 1.49 (1.38 to 1.58) | 1.21 (1.13 to 1.27) |
| Best map | 1.67 | 1.26 | 0.97 |

So about 1.7 of the 4.06 million km² are warmer than 1 °C, and we know it to about 0.2. The front is well placed by the tracks around the pole, so the best map already gives a good number. What it can't give is the range.

The shared waves look the most certain. Their range for the area is less than half as wide, and the one for the shallow cores is a quarter. But their mean core of 1.21 °C is outside of what the decoupled samples allow. The two can't both be right, so we have to test them.

(gp-decoupled-test)=
### Can we trust it?

**Against the exact answer.** For 130 random visits, 8,450 numbers, we can still do the exact Gaussian process. We compare the three kinds of samples with it at 60 squares of the map and all depths. The number that controls the error is $M$, the places or the shared waves.

::::{figure}
:label: fig-gp-decoupled-compare

:::{anywidget} figures/decoupled.mjs
:css: figures/start.css

{
  "figure": "compare",
  "alt": "Two charts against the number of places or shared waves, from 100 to 1,600. The spread of the draws relative to the exact one starts at 142 percent for places plus own waves and is 100 percent from 800 on. Shared waves go from 32 to 72 percent, and places without the prior's part from 24 to 58 percent. The error of the core's distribution falls to 0.04 degrees for places and stays at 0.14 for shared waves"
}
:::

130 visits against the exact Gaussian process. On the left, 100 % is an honest spread.
::::

| $M$ | 100 | 200 | 400 | 800 | 1,600 |
|:--|--:|--:|--:|--:|--:|
| Gap of the bound to the exact score, nats | 56,739 | 34,301 | 15,344 | 4,994 | 1,247 |
| The same, for each number | 6.7 | 4.1 | 1.8 | 0.59 | 0.15 |
| **Spread of the draws, exact = 100 %** | | | | | |
| Places plus own waves | 142 % | 118 % | 104 % | 100 % | 100 % |
| Places, without the prior's part | 24 % | 30 % | 39 % | 50 % | 58 % |
| Shared waves | 32 % | 44 % | 56 % | 67 % | 72 % |
| **Error of the core's distribution, °C** | | | | | |
| Places plus own waves | 0.25 | 0.13 | 0.15 | 0.10 | 0.04 |
| Shared waves | 0.20 | 0.30 | 0.17 | 0.15 | 0.14 |

The last rows compare the sorted draws of the core with the sorted exact ones, and by chance alone they would differ by 0.01 °C. Two things are worth a look:

- **The errors go in opposite directions.** With too few places, the decoupled samples are too wide. They lose some of what the readings say, and the prior fills it up. With too few waves the samples are too narrow. If I have to be wrong, I prefer the first one.
- **The prior's part is almost half of the spread.** At 1,600 places, the samples without it still only have 58 % of the spread, since the places sit on the tracks and most of the map is somewhere else.

And is $M = 2{,}000$ enough for all 1,363 visits? Here we have no exact answer, but we can add places and look at what changes:

| All visits, $M$ | 500 | 1,000 | 2,000 | 3,000 |
|:--|--:|--:|--:|--:|
| Bound, nats | −85,243 | 26,893 | 72,619 | 83,693 |
| Area above 1 °C on the best map, million km² | 1.58 | 1.62 | 1.67 | 1.67 |
| Mean core on the best map, °C | 0.94 | 1.11 | 0.97 | 0.96 |

The bound is still growing, by 0.12 nats for each number. So there is detail along the tracks that 2,000 places don't have. But our map doesn't change anymore, and this is what we asked for.

**Against hidden instruments.** We hide one instrument with all its visits, predict its cores from the others, and do this 27 times. The settings and the places are from all visits, but the mean profile and its spread are computed again. The samples get their own ripples here, because the real profiles have them too.

::::{figure}
:label: fig-gp-decoupled-hidden

:::{anywidget} figures/decoupled.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "Bars of the typical error of the core for four methods and four distances to the nearest other visit. Up to 200 km the four are similar and the nearest visit is best below 50 km. Beyond 200 km the error is 0.10 degrees for places plus own waves, 0.20 for the nearest visit and 0.27 for shared waves. A second view shows how many hidden cores are in the 90 percent range"
}
:::

1,363 hidden visits, sorted by how far the nearest visit of another instrument is. The second view asks if the ranges are honest.
::::

| Distance to the nearest other visit, km | all | 0 to 50 | 50 to 100 | 100 to 200 | over 200 |
|:--|--:|--:|--:|--:|--:|
| Hidden visits | 1,363 | 600 | 334 | 349 | 80 |
| **Mean miss of the core, °C** | | | | | |
| Nearest visit | 0.085 | 0.041 | 0.079 | 0.139 | 0.200 |
| Best map | 0.090 | 0.058 | 0.087 | 0.140 | 0.124 |
| Places plus own waves, median | 0.088 | 0.061 | 0.086 | 0.133 | 0.095 |
| 2,000 shared waves, median | 0.110 | 0.066 | 0.102 | 0.155 | 0.271 |
| **Inside the 90 % range** | | | | | |
| Places plus own waves | 77 % | 87 % | 79 % | 60 % | 71 % |
| 2,000 shared waves | 83 % | 92 % | 76 % | 82 % | 56 % |

What do we learn from this?

- **Far from the tracks the starving is real.** Beyond 200 km the shared waves miss by 0.27 °C, which is worse than taking the nearest visit, and their ranges hold only 56 % of the cores. The decoupled samples miss by 0.10 °C. This group has only 80 visits, and 68 of them are from three instruments.
- **Close to a track you don't need any of this.** Within 50 km the nearest visit is the best guess. The Gaussian process smooths over ripples that two neighbours in fact share, so [A2](#gp-decoupled-a2) isn't quite right.
- **Our ranges are too narrow.** They should hold 90 %, and they hold 77 %. A large part comes from a few instruments. One of them drifted north of Greenland and Ellesmere Island, in the coldest water of the map. Without it we predict 0.61 °C and the real cores have 0.42 °C, and not a single one of its 65 visits is inside. The Atlantic water has already gone around the whole basin when it gets there, and a kernel that only knows distances can't know that. So the 1.48 to 1.86 million km² above are a bit too sure as well.
- **This test can't see the prior's part.** Without it we also get 77 %. The places sit on all tracks, also on the hidden ones, so there is little left that they can't see. The exact comparison above does see it.

**The depth is harder.** For the depth of the core we miss by 39 m, and the nearest visit only by 24 m. This is [A1](#gp-decoupled-a1). Under the ice the layer goes up and down as a whole, and we describe it as a bit warmer here and a bit colder there. So I would trust the temperature on our map, and not much the depth.

We also tried a rougher kernel, a Matérn-3/2. It has a higher score in all four subsets that we tested, by 38 to 88 nats, but with a reach of over 2,000 km and a memory of more than 20 years, far outside of our data. It would also need more places. We kept the Matérn-5/2, and didn't test the other one on hidden instruments.

(gp-decoupled-cost)=
## What it costs

For $N$ readings, $M$ places, $S$ draws with $F$ waves, and $P$ places on the map:

| | Joint draw on the map | Pathwise ([8.2](#gp-pathwise)) | Decoupled |
|:--|--:|--:|--:|
| Once | $N M^2$ for the summary, $P^3 / 3$ | — | $N M^2 + M^3$ |
| For each draw | $P^2$ | a solve with $N \times N$ | $M F + M^2$ |
| For each place in a draw | — | $N + F$ | $M + F$ |
| Largest matrix, here | 89 GB | 63 GB, or products | 0.03 GB |

The largest matrix is $P \times P$ in the first column, $N \times N$ in the second and $M \times M$ in the third. While we add up the summary, we also hold $\mat{U}$ for one block of 50 visits, which is 0.05 GB.

::::{figure}
:label: fig-gp-decoupled-cost

:::{anywidget} figures/decoupled.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Memory against the number of places on the map, both logarithmic. The line for one factor of all places passes 16 GB near 45,000 places and reaches 8 TB at one million. The line for one hundred functions stays flat below 0.1 GB"
}
:::

Counted with 8 bytes per number. Move the map to a finer grid and see what happens to the two.
::::

The code of this page takes about three minutes on four cores without a GPU: 3 s to choose the places, 84 s for the summary, 10 s for the 100 functions, and 71 s to evaluate them on the whole map. The most memory that it needs is 4.4 GB, in the last step. For another day, another region or a finer map, only the last step has to run again.

(gp-decoupled-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-decoupled-a1), a mean plus a Gaussian | the layer moves up and down | density instead of depth as the fourth coordinate, or a random shift of the depth |
| [A1](#gp-decoupled-a1), a stationary kernel | the waves of [Step 6](#gp-decoupled-step-6) don't exist | another exact draw from the prior, for example with an [FFT](#gp-matheron-step-4) or a [sparse factor](#gp-spacetime). The correction stays the same |
| [A1](#gp-decoupled-a1), one kernel everywhere | the water remembers its way around the basin | a mean that follows the current, or a distance along the slope |
| [A2](#gp-decoupled-a2), independent ripples | two instruments drift together | a second and short process for the eddies |
| [A3](#gp-decoupled-a3), enough places | the bound still grows, and the map with it | more places, or [low rank plus neighbours](#gp-fullscale) |

(gp-decoupled-which)=
## Which one to use

| You want | Then use |
|:--|:--|
| A mean and an error bar at each place | no samples at all, the formula of [Step 4](#gp-decoupled-step-4) |
| Something linear, like the mean over a region | also no samples, [one more row of weights](#gp-linear) |
| A maximum, an area, a route, and up to some ten thousand readings | [pathwise samples](#gp-pathwise) on the readings themselves |
| The same with many readings | decoupled samples, this page |
| A few hundred places on the map | the joint draw. The factor is cheap and there are no waves |
| Samples from a prior that is itself made of waves | [9.4](#gp-features), with many more waves than the data can use up |

(gp-decoupled-end)=
## What to take away

A posterior sample has two jobs. It has to agree with the readings where we have some, and it has to look like a possible world everywhere else. If one set of random waves does both, the readings win, and with enough of them nothing is left for the rest of the map. The draws then agree with each other, and this looks like knowledge.

Matheron's rule gives each job its own tool. The waves draw the prior and never see a reading. The inducing places hold what the readings say, and correct the waves close to them. Each draw is then a function with a few thousand numbers, for as many readings as we like.

In the Arctic of January 2008, between 1.48 and 1.86 million km² had a core above 1 °C. This is the range of the model, and the hidden instruments say that it is still too narrow. The best map alone would have said 1.67, and nothing about how far off that can be.

::::{dropdown} Words and symbols on this page

:::{glossary}
Core
: The warmest water of a profile below the cold surface layer. Its temperature and its depth say how far the Atlantic water has come.

Variance starvation
: A model with a fixed number of patterns uses all of them to fit many readings, and then it has no uncertainty left where there are no readings.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $V$, $L$, $N$, $P$ | visits, depths, numbers $V L$, places and depths on the map | — | — |
| $M$, $F$, $S$ | inducing places, waves, draws | — | — |
| $\vect{x}$, $\mat{X}$ | a place, a day and a depth, and the ones of all readings | $\mathbb{R}^{4}$, $\mathbb{R}^{N \times 4}$ | km, km, days, m |
| $T$, $m$, $s$ | temperature, its mean and its spread at each depth | $\mathbb{R}$ | °C |
| $f$, $\vect{y}$ | temperature minus the mean, divided by the spread, and its readings | $\mathbb{R}$, $\mathbb{R}^{N}$ | — |
| $\sigma_f$, $\ell$, $\tau$, $\ell_z$ | size, reach, memory, reach along the depth | $\mathbb{R}$ | —, km, days, m |
| $\sigma_r$, $\ell_r$, $\sigma_\varepsilon$ | size and reach of the ripples, noise | $\mathbb{R}$ | —, m, — |
| $\mat{R}$, $\mat{D}$ | covariance of the ripples and noise of one visit, and of all | $\mathbb{R}^{L \times L}$, $\mathbb{R}^{N \times N}$ | — |
| $\mat{Z}$, $\vect{u}$, $\vect{m}$, $\mat{S}$ | inducing places, the values there, their mean and covariance | $\mathbb{R}^{M \times 4}$, $\mathbb{R}^{M}$, $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | km, km, days, m; — |
| $\mat{K}_{ZZ}$, $\mat{L}_{ZZ}$, $\mat{U}$, $\mat{B}$ | covariance of $\vect{u}$, its factor, what the readings see, precision of $\vect{w}$ | $\mathbb{R}^{M \times M}$, $\mathbb{R}^{N \times M}$ for $\mat{U}$ | — |
| $\vect{w}$ | the whitened values, and in Step 3 the weights of the shared waves | $\mathbb{R}^{M}$, $\mathbb{R}^{F}$ | — |
| $\gvect{\phi}(\vect{x})$, $\gmat{\Phi}$, $\vect{c}$ | shared waves at one place and at all readings, and a mix of readings | $\mathbb{R}^{F}$, $\mathbb{R}^{N \times F}$, $\mathbb{R}^{N}$ | — |
| $f_0^{(s)}$; $\gvect{\omega}_i$, $b_i$, $a_i$ | a draw from the prior; wavenumber, phase and weight of a wave | —; $\mathbb{R}^{4}$, $\mathbb{R}$, $\mathbb{R}$ | —; 1/km, 1/km, 1/day, 1/m; —; — |
| $\vect{v}^{(s)}$ | weights of the places for one draw | $\mathbb{R}^{M}$ | — |
| $A^{(s)}$, $\Delta A$ | area with a warm core in one draw, area of one square | $\mathbb{R}$ | million km² |
::::
