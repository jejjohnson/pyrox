---
title: "9.4 · Random features and Hilbert space: a prior made of waves"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.4 A prior made of waves"
description: "One stormy week of air pressure over the North Pacific, from drifting barometers, moored buoys and ships. Replace the kernel by a sum of waves, drawn at random or fixed by a box, solve it exactly, and find out what the missing waves cost."
label: "gp-features"
date: "2026-12-25"
keywords: ["Gaussian processes", "random Fourier features", "Hilbert space", "HSGP", "reduced rank", "spectral density", "sea level pressure", "drifting buoys", "kernellib", "pyrox"]
abbreviations:
  KL: Kullback–Leibler
---

+++ {"part": "abstract"}

A stationary kernel is a mix of infinitely many waves. If we keep only some of them, the Gaussian process becomes a regression with one weight per wave, and the cost no longer depends on how many readings we have. There are two ways to choose the waves: roll dice, or take the ones that fit into a box. We try both on a stormy week over the North Pacific, with 34,265 barometer readings. For a map of one hour the fixed waves win clearly. When time joins as a third dimension, their lead is almost gone. And in both cases the waves that we left out make the map too sure of itself. At the end we hide whole barometers, and something simpler wins: each hour alone, with the kernel that we meant.

+++

(gp-features-problem)=
## The problem

This chapter replaces the prior by a simpler one and then solves it exactly. In [9.1](#gp-lowrank) the simpler prior looks at the field through a few places, and in [9.3](#gp-vecchia) each reading listens to a few neighbours. Here we simplify the **spectrum**. We met the basis already in the [spectral walkthrough](#gp-spectral-step-2), where a few hundred waves were enough for the sea level of the Pacific. The questions of this page are the ones that we skipped there: which waves, how many, and how would we know that they are not enough?

### Running example: A stormy week, felt by 453 barometers

In October 2021 one low after the other crossed the North Pacific. On 22 October a drifting buoy south-west of Alaska measured 951 hPa, about 60 hPa less than on an average day. Weather maps need the pressure at the surface, because its slope drives the wind. Satellites do not measure it directly, so it comes from barometers that float: drifting buoys, moored buoys and ships.

NOAA collects their reports in the Global Marine data set. We take the box from 22 to 60° N and from 180 to 120° W, from 20 to 27 October 2021, with one reading per hour from each barometer.

::::{figure}
:label: fig-gp-features-data

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the North Pacific with about 190 dots per hour, coloured by the air pressure. A low with 951 hPa lies south-west of Alaska on 22 October, and a high with more than 1,030 hPa in the south-east. Moving the slider shows how the lows travel east"
}
:::

The real readings, every fourth hour. Move the slider and follow the lows (blue) from west to east.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Hourly readings in 8 days | $N$ | 34,265 | — |
| from drifting buoys, moored buoys, ships |  | 19,691, 10,356, 4,218 | — |
| Barometers |  | 453 | — |
| Readings in a typical hour |  | 180 | — |
| Mean, lowest and highest pressure |  | 1,009.6, 951.0, 1,036.0 | hPa |
| Standard deviation |  | 14.2 | hPa |
| Table $\mat{A}$ in double precision | $8 N^2$ | 9.4 | GB |

We removed 40 readings that no neighbour could confirm: each was more than six error bars away from what the others said in the same hour.

**What is the problem with 9.4 GB?** We could still store the table on a good workstation. But the Cholesky factor takes $N^3 / 3$, or 13 trillion operations, and we need a new one for every setting that we try. The barometers are not on a grid, and the lows are too wide for a short list of neighbours. What helps us is that air pressure is **smooth**. A low is a thousand kilometres wide, and 34,265 readings are far more than we need to describe a handful of them.

:::{dropdown} Code: download the barometers

```python
import csv, io, tarfile, urllib.request
from datetime import datetime

import numpy as np

# all ships, buoys and coastal stations of October 2021, 88 MB
address = "https://www.ncei.noaa.gov/data/global-marine/archive/202110.tar.gz"
urllib.request.urlretrieve(address, "202110.tar.gz")

start, hourly = datetime(2021, 10, 20), {}
with tarfile.open("202110.tar.gz") as box:
    for file in box:
        west = file.name.split("/")[-1].split("_")[1:2]  # 10° boxes: north_west_…
        if not west or not -180 <= float(west[0]) <= -120:
            continue
        for row in csv.DictReader(io.TextIOWrapper(box.extractfile(file))):
            # 5, 6, 7: ships, moored buoys, drifting buoys; 0, 1: no known duplicate
            if row.get("PLATFORM_ID") not in ("5", "6", "7") or not row.get("SEA_LVL_PRES"):
                continue
            lat, lon = float(row["LATITUDE"]), float(row["LONGITUDE"])
            hour = round((datetime.fromisoformat(row["DATE"]) - start).total_seconds() / 3600)
            if 22 <= lat <= 60 and -180 <= lon <= -120 and 0 <= hour < 192 and row["DUP_STATUS"] in "01":
                reading = (lat, lon, float(row["SEA_LVL_PRES"]) / 10)
                hourly.setdefault((row["STATION"], hour), []).append(reading)

lat, lon, hpa = np.array([np.median(r, axis=0) for r in hourly.values()]).T
hour = np.array([h for _, h in hourly], dtype=float)
```

This gives 34,305 readings. The 40 strange ones are still among them.
:::

(gp-features-idea)=
## The idea

**ELI5: the lottery orchestra and the guitar.** You want to play any song of a certain style, but you can only afford a few tones. There are two ways to choose them.

The first one is a **lottery**. You put all tones into a hat, the ones that this style uses often many times and the others rarely, and you draw. With enough draws the mix sounds right. With few draws you may get three times almost the same tone, and none of another one that you need.

The second one is a **guitar string**. It is fixed at both ends, so it can only swing in tones that fit: one belly, two bellies, three. You don't choose anything. You only decide how loud each tone may be, and at which one you stop. But close to the ends the string cannot move, so you should not play there.

The song is our field, and the style is the kernel. The lottery is called **random Fourier features**, and the string is the **Hilbert-space GP**.

:::{prf:algorithm} A GP made of waves
:label: gp-features-alg

**Input:** readings $\vect{y}$ at $\mat{X}$, a stationary kernel, the noise, and the number of waves.

1. Write the kernel as a mix of waves ([Step 1](#gp-features-step-1)).
2. Choose the waves, at random ([Step 2](#gp-features-step-2)) or from a box ([Step 3](#gp-features-step-3), [Step 4](#gp-features-step-4)). Evaluate each at each reading: this is $\mat{U}$.
3. Go through the readings once and add up $\mat{U}^\top \mat{U}$ and $\mat{U}^\top \vect{y}$. Solve for one weight per wave ([Step 5](#gp-features-step-5)).
4. On a small patch, compare with the kernel that you meant ([Step 6](#gp-features-step-6)). If the waves are not enough, take more.

**Output:** the map, its error bars and the score, all exact for the simpler prior.
:::

(gp-features-model)=
## The model

Let $y_n$ be the reading $n = 1, \dots, N$ in hPa, minus the mean of all readings. It was taken at the place $(e_n, n_n)$, in km to the east and to the north on a flat, equal-area map, and at the hour $t_n$. We measure each direction in its own {term}`lengthscale <Lengthscale>`:

$$
\vect{x}_n = \left( \frac{e_n}{\ell_s}, \; \frac{n_n}{\ell_s}, \; \frac{t_n}{\ell_t} \right) \in \mathbb{R}^{D}
$$ (gp-features-eq-inputs)

with $D = 3$, or $D = 2$ if we look at one hour only. Then one unit is always "as far as the field remembers", and the kernel needs no lengthscale any more.

:::{prf:assumption} One smooth field, the same everywhere
:label: gp-features-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{5} r + \frac{5}{3} r^2 \right) e^{-\sqrt{5} r}
$$ (gp-features-eq-kernel)

with $r = \Vert \vect{x} - \vect{x}' \Vert$. This is the Matérn-5/2 kernel. It is {term}`stationary <Stationary>`: only the difference between two points counts, not where they are.
:::

:::{aside}
**A1 breaks** at sharp fronts, where the pressure has a kink, and because the lows travel. A low that moves east has an axis that is tilted in space and time, and this kernel doesn't know about it.
:::

:::{prf:assumption} Every barometer has its own error
:label: gp-features-a2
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
**A2 breaks** if a barometer has an offset, because then all its readings are wrong together.
:::

For the steps we use first guesses: $\sigma_f = 12$ hPa, $\ell_s = 1{,}100$ km, $\ell_t = 15$ hours and $\sigma_\varepsilon = 1$ hPa. We read the first two and the last one off eight single hours, and the memory off the moored buoys. [Later](#gp-features-solved) we fit them to the whole week.

:::{prf:assumption} A limited number of waves is enough
:label: gp-features-a3
:enumerator: A3

We replace $k$ by a kernel that is a finite sum,

$$
\tilde{k}(\vect{x}, \vect{x}') = \sum_{j=1}^{J} u_j(\vect{x}) \, u_j(\vect{x}')
$$ (gp-features-eq-simple)

where each $u_j$ is one wave. We write $F$ instead of $J$ for the number of features when we draw them at random.
:::

:::{aside}
**A3 breaks** for rough fields, for many dimensions, and for very exact instruments. All three happen on this page.
:::

As in the rest of the chapter, a tilde means "of the simpler prior". The number of waves is the only thing that controls the error, and nothing in the solution will tell us if it is too small.

:::{dropdown} Code: the readings and the kernel

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)
size, reach, memory, noise = 12.0, 1100.0, 15.0, 1.0  # hPa, km, h, hPa


def flat(lat, lon, lat_0=41.0, lon_0=-150.0):
    """Places on the globe as km on a flat, equal-area map around (lat_0, lon_0)."""
    p, q, p_0 = np.radians(lat), np.radians(lon - lon_0), np.radians(lat_0)
    k = 6371 * np.sqrt(2 / (1 + np.sin(p_0) * np.sin(p) + np.cos(p_0) * np.cos(p) * np.cos(q)))
    north = np.cos(p_0) * np.sin(p) - np.sin(p_0) * np.cos(p) * np.cos(q)
    return k * np.cos(p) * np.sin(q), k * north


def scaled(lat, lon, hour):  # (N, 3): two places and a time, in lengthscales
    east, north = flat(lat, lon)
    return jnp.stack([east / reach, north / reach, (hour - 95.5) / memory], axis=1)


X, y = scaled(lat, lon, hour), jnp.asarray(hpa - hpa.mean())
kernel = kl.Matern(nu=2.5, variance=size**2, lengthscale=1.0)
```
:::

(gp-features-step-1)=
### Step 1: A kernel is a mix of waves

Uses [A1](#gp-features-a1).

This is [Bochner's theorem](#gp-spectral-step-1), here in $D$ dimensions:

$$
k(\vect{x}, \vect{x}') = \frac{1}{(2 \pi)^D} \int S(\vect{w}) \cos \! \left( \vect{w}^\top (\vect{x} - \vect{x}') \right) \mathrm{d} \vect{w}
$$ (gp-features-eq-bochner)

Each $\vect{w} \in \mathbb{R}^D$ is one wave: its direction, and how many radians it turns per unit. The {term}`spectral density <Spectral density>` $S(\vect{w}) \ge 0$ says how much variance that wave has. For our kernel it is

$$
S(\vect{w}) = \sigma_f^2 \, \frac{2^D \pi^{D/2} \, \Gamma(\frac{5}{2} + \frac{D}{2}) \, 5^{5/2}}{\Gamma(\frac{5}{2})} \left( 5 + \Vert \vect{w} \Vert^2 \right)^{-(5 + D)/2}
$$ (gp-features-eq-density)

Look at the last factor. For short waves the variance falls like $\Vert \vect{w} \Vert^{-(5 + D)}$. This is quick, but it never stops. For a squared exponential kernel it falls like $e^{-\Vert \vect{w} \Vert^2 / 2}$, which is practically zero after a few units. So how many waves we need is decided here, before we have seen any data.

The integral at $\vect{x} = \vect{x}'$ gives $\sigma_f^2$. This means that $S(\vect{w}) / ((2 \pi)^D \sigma_f^2)$ is positive and integrates to one, so we can read it as a **probability**. And then we know two things to do with it. We can draw from it, or we can replace the integral by a sum on a lattice.

(gp-features-step-2)=
### Step 2: Draw the waves at random

Uses [Eq. %s](#gp-features-eq-bochner) and [A3](#gp-features-a3).

If $S$ is a probability, the kernel is an average: $k(\vect{x}, \vect{x}') = \sigma_f^2 \, \mathbb{E}[\cos(\vect{w}^\top (\vect{x} - \vect{x}'))]$. So we draw $F / 2$ waves and take the mean [@rahimi2007]. With $\cos(a - b) = \cos a \cos b + \sin a \sin b$, each wave becomes two {term}`features <Feature>`:

$$
\vect{w}_j \sim \frac{S(\vect{w})}{(2 \pi)^D \sigma_f^2}
$$

$$
\left( u_{2j-1}(\vect{x}), \; u_{2j}(\vect{x}) \right) = \sigma_f \sqrt{\frac{2}{F}} \left( \cos \vect{w}_j^\top \vect{x}, \; \sin \vect{w}_j^\top \vect{x} \right)
$$ (gp-features-eq-random)

for $j = 1, \dots, F/2$. Drawing is easy too. For the squared exponential kernel $\vect{w}_j$ is standard normal, and for a Matérn-$\nu$ kernel it follows a multivariate Student-t distribution with $2 \nu$ degrees of freedom (here 5).

On average this is exactly the kernel that we meant. But we roll only once. How far off is one roll? The mean of $F/2$ independent cosines has the variance of one cosine divided by $F/2$. With $\cos^2 a = \frac{1}{2}(1 + \cos 2a)$ and $\rho(\vect{r}) = k / \sigma_f^2$ for the correlation at the distance $\vect{r}$:

$$
\mathrm{Var}[\tilde{k}(\vect{r})] = \frac{\sigma_f^4}{F} \left( 1 + \rho(2 \vect{r}) - 2 \rho(\vect{r})^2 \right)
$$ (gp-features-eq-noise)

This tells us three things.

- **At distance zero the error is zero.** The variance of the field is always right.
- **Far away the error is $\sigma_f^2 / \sqrt{F}$.** Two places that have nothing to do with each other now have a small covariance, and it does not fade with distance.
- **It falls only with $\sqrt{F}$.** For one digit more we need a hundred times more waves. On the other hand, there is no $D$ in this formula. The largest error over a whole region falls almost as fast, like $\sqrt{\log F / F}$ [@rahimi2007].

**Numbers check.** With $F = 2{,}420$ features the covariance is off by $144 / \sqrt{2420} = 2.9$ hPa² far away. To get it below 1 % of $\sigma_f^2$, we need $F = 10{,}000$.

:::{admonition} Tip: other ways to draw
:class: tip dropdown

You will also find $u_j(\vect{x}) = \sigma_f \sqrt{2 / F} \cos(\vect{w}_j^\top \vect{x} + b_j)$, with one wave per feature and a random phase $b_j$ between 0 and $2 \pi$. It has twice as many different waves for the same $F$, but then two things are only right on average: the sum of the angles does not cancel any more, and the variance at distance zero is not exact. For a smooth kernel this makes the error larger at short distances [@sutherland2015].

A third way keeps the pairs and draws the waves in groups of $D$ that stand at right angles to each other [@yu2016]. Then two waves of a group can never be almost the same.

**Does it matter?** Not here. These are the nats lost for the readings of one hour ([Step 6](#gp-features-step-6)), as a mean of twenty rolls:

| Features | Pairs | Random phase | Pairs at right angles |
|--:|--:|--:|--:|
| 256 | 117 | 107 | 114 |
| 1,024 | 36 | 37 | 36 |
| 4,096 | 10.9 | 10.4 | 11.2 |

The three are the same within the luck of the rolls. We take the pairs, because their variance is right without any luck. In kernellib the waves at right angles are `OrthogonalRandomFeatures`, and pyrox has [layers for all three](#gp-features-layers).
:::

:::{dropdown} Code: random waves

kernellib counts waves and not features, so `1210` gives 2,420 columns.

```python
# 1,210 waves, each one as a cosine and a sine: F = 2,420 features
random = kl.RandomFourierFeatures(1210, jax.random.key(0)).fit(kernel, X)
U = random(X)  # (N, F)
```
:::

(gp-features-step-3)=
### Step 3: Take the waves that fit into a box

Uses [Eq. %s](#gp-features-eq-bochner) and [A3](#gp-features-a3).

Now the guitar. We put the data into a box that reaches from $-L_d$ to $L_d$ in each dimension $d$, and we ask that the field is zero on the walls. Then only the sines that fit are possible. In the [spectral walkthrough](#gp-spectral-step-2) we had them in one dimension. In more dimensions we multiply one sine per direction, and number them with $\vect{j} = (j_1, \dots, j_D)$:

$$
\phi_{\vect{j}}(\vect{x}) = \prod_{d=1}^{D} \frac{1}{\sqrt{L_d}} \sin \! \left( w_{j_d} (x_d + L_d) \right)
$$

$$
w_{j_d} = \frac{\pi j_d}{2 L_d}
$$ (gp-features-eq-sines)

These are the eigenfunctions of the Laplacian: if we take the second derivatives, we get the same wave back, times $-\Vert \vect{w}_{\vect{j}} \Vert^2$. A stationary kernel does nothing else than multiply each wave with $S$. So in this basis it is (nearly) diagonal [@solin2020]:

$$
\tilde{k}(\vect{x}, \vect{x}') = \sum_{\vect{j}} S(\vect{w}_{\vect{j}}) \, \phi_{\vect{j}}(\vect{x}) \, \phi_{\vect{j}}(\vect{x}')
$$ (gp-features-eq-fixed)

$$
u_{\vect{j}}(\vect{x}) = \sqrt{S(\vect{w}_{\vect{j}})} \, \phi_{\vect{j}}(\vect{x})
$$

With $m_d$ sines in direction $d$ we have $J = m_1 m_2 \cdots m_D$ waves.

::::{figure}
:label: fig-gp-features-waves

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "On the left the plane of waves, with circles at wavelengths of 5,000, 2,500 and 1,500 km. Random waves are scattered dots, dense in the middle. Fixed waves form a regular lattice, with larger dots in the middle. On the right one field that is made of these waves"
}
:::

Each dot is a wave: long ones in the middle, short ones outside. Compare the 25 random waves with the 25 fixed ones, and then add more.
::::

**What is the difference?** The random waves put the weight into *where* the dots are, and all have the same size. The fixed waves are everywhere on the lattice, and the weight is in their *size*. A lattice has no holes and no doubles. This is why it is so much better in one and two dimensions. But it also spends waves in the corners, where the kernel has almost nothing.

**Units check.** In lengthscales $\vect{x}$ and $\vect{w}$ have no unit. $S$ has hPa² and $\phi \phi$ has none, so $\tilde{k}$ is in hPa² ✓.

(gp-features-step-4)=
### Step 4: How wide is the box, and how many waves

Uses [Eq. %s](#gp-features-eq-sines).

The walls are not real. No barometer reads zero anomaly at 120° W because our box ends there. So the box has to be wider than the data, and we write $L_d = c_d \, h_d$, where $h_d$ is half the width of the data and $c_d > 1$ is the {term}`boundary factor <Boundary factor>`.

::::{figure}
:label: fig-gp-features-edge

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "edge",
  "alt": "The size of the prior from west to east. With a box as wide as the data it falls to zero at both ends. With a box that is 1.5 times as wide it is close to 12 hPa inside the data. If the box gets wider and the number of waves stays the same, the prior is too small everywhere"
}
:::

The size of the prior, $\sqrt{\tilde{k}(\vect{x}, \vect{x})}$, from west to east. First make the box wider and watch the ends. Then go on to 3 without adding waves.
::::

There is a price. In a box that is twice as wide the waves are twice as close together, so we need twice as many to reach the same shortest one. This is how the two numbers belong together. @riutortmayol2022 tried many cases and give a rule for each kernel, for lengthscales measured as we do it:

| Kernel | Box at least | Waves per direction |
|:--|:--|:--|
| Squared exponential | $c_d = \max(1.2, \; 3.2 / h_d)$ | $m_d = 1.75 \, c_d \, h_d$ |
| Matérn-5/2 | $c_d = \max(1.2, \; 4.1 / h_d)$ | $m_d = 2.65 \, c_d \, h_d$ |
| Matérn-3/2 | $c_d = \max(1.2, \; 4.5 / h_d)$ | $m_d = 3.42 \, c_d \, h_d$ |

**Numbers check.** For our week:

| Direction | Half width of the data | in lengthscales, $h_d$ | $c_d$ | $m_d$ |
|:--|--:|--:|--:|--:|
| East | 3,028 km | 2.75 | 1.49 | 11 |
| North | 2,212 km | 2.01 | 2.04 | 11 |
| Time | 95.5 h | 6.37 | 1.2 | 20 |

This gives $J = 11 \cdot 11 \cdot 20 = 2{,}420$ waves, instead of 34,265 readings. The shortest wave that goes east has a length of $4 L / m \approx 1{,}640$ km. For one hour alone it would be $11 \cdot 11 = 121$ waves.

And here we see the weak point. **The numbers multiply.** The time costs a factor of 20, and a fourth dimension would cost another one.

:::{dropdown} Code: fixed waves

```python
half = jnp.max(jnp.abs(X), axis=0)  # half the width of the data, in lengthscales
factor = jnp.maximum(1.2, 4.1 / half)  # how much wider the box is
modes = tuple(int(m) for m in jnp.round(2.65 * factor * half))  # (11, 11, 20)

fixed = kl.LaplaceEigenfunctionFeatures(modes, L=tuple(map(float, factor * half))).fit(kernel, X)
U = fixed(X)  # (N, J)
```
:::

(gp-features-step-5)=
### Step 5: Solve for the waves, not for the readings

Uses [Eq. %s](#gp-features-eq-simple) and [A2](#gp-features-a2).

From here on the two ways are the same. We put all waves at all readings into one matrix $\mat{U} \in \mathbb{R}^{N \times J}$ with $U_{nj} = u_j(\vect{x}_n)$. The simpler prior says that the field is a sum of waves with one unknown weight each:

$$
\vect{f} = \mat{U} \vect{b}
$$

$$
\vect{b} \sim \mathcal{N}(\vect{0}, \mat{I}_J)
$$ (gp-features-eq-weights)

This is Bayesian linear regression. The table of the readings is $\tilde{\mat{A}} = \mat{U} \mat{U}^\top + \sigma_\varepsilon^2 \mat{I}$, and the [Woodbury identity of 9.1](#gp-ch9) turns it into a system with $J$ equations:

$$
\mat{B} = \mat{I}_J + \sigma_\varepsilon^{-2} \, \mat{U}^\top \mat{U}
$$

$$
\vect{b} \mid \vect{y} \sim \mathcal{N} \! \left( \sigma_\varepsilon^{-2} \, \mat{B}^{-1} \mat{U}^\top \vect{y}, \; \mat{B}^{-1} \right)
$$ (gp-features-eq-posterior)

$$
\log \vert \tilde{\mat{A}} \vert = \log \vert \mat{B} \vert + N \log \sigma_\varepsilon^2
$$

At a new place we have $\tilde{\mu}_* = \vect{u}_*^\top \, \mathbb{E}[\vect{b} \mid \vect{y}]$ and $\tilde{v}_* = \vect{u}_*^\top \mat{B}^{-1} \vect{u}_*$, where $\vect{u}_* \in \mathbb{R}^{J}$ has all waves at that place. The answer is a function that we can evaluate anywhere, and a draw of it is one draw of $\vect{b}$. This is what [8.2](#gp-pathwise) uses for its prior.

**The readings are needed only once.** For the fixed waves there is one more gift. The sines in [Eq. %s](#gp-features-eq-sines) know the box, but they don't know the settings. These enter only through $S$. So with $\mat{\Phi} \in \mathbb{R}^{N \times J}$ for the bare sines and $\mat{S} = \mathrm{diag}(S(\vect{w}_{\vect{j}}))$ we have

$$
\mat{U}^\top \mat{U} = \mat{S}^{1/2} \, (\mat{\Phi}^\top \mat{\Phi}) \, \mat{S}^{1/2}
$$ (gp-features-eq-once)

We go through the 34,265 readings a single time and add up $\mat{\Phi}^\top \mat{\Phi}$ and $\mat{\Phi}^\top \vect{y}$. After this we can try as many settings as we like, and never look at a reading again. For the random waves this works for $\sigma_f$ and $\sigma_\varepsilon$ but not for the lengthscales, because a new lengthscale moves every wave.

One condition: the box must stay as it is, so choose it for the longest lengthscale that you want to try, and the number of waves for the shortest.

:::{admonition} Tip: the wind comes for free
:class: tip dropdown

The slope of a wave is again a wave. So we get the slope of the pressure by differentiating $\vect{u}_*$ and using the same weights. Away from the equator and above the friction of the surface, the wind blows along the lines of equal pressure, with the speed

$$
v = \frac{1}{\rho_a f_c} \, \Vert \nabla p \Vert
$$

where $\rho_a = 1.2$ kg/m³ is the density of the air and $f_c$ the Coriolis parameter. At 50° N a slope of 3 hPa per 100 km gives 22 m/s, which is a storm. In code this is one `jax.jacfwd`.
:::

:::{dropdown} Code: one pass, then solve

```python
import lineax as lx
from pyrox_gp import FeatureGPPrior

# one standard normal weight per wave: fixed(X) already carries the size of each
prior = FeatureGPPrior(fixed, lx.DiagonalLinearOperator(jnp.ones(len(fixed.frequencies))))


def read(prior, noise, block=4096):
    """One pass over the readings: UᵀU, Uᵀy and yᵀy over σ², block by block."""
    blocks = [slice(i, i + block) for i in range(0, len(y), block)]
    total = prior.statistics(X[blocks[0]], y[blocks[0]], noise**2)
    for rows in blocks[1:]:
        total = total + prior.statistics(X[rows], y[rows], noise**2)
    return total


total = read(prior, noise)
score = prior.log_marginal(total)
posterior = prior.condition(total)  # the weights of the waves, no N × N anywhere
X_map = scaled(np.array([55.7, 48.4]), np.array([-167.3, -134.0]), np.array([52.0, 112.0]))
mean, var = posterior.predict(X_map)
bar = jnp.sqrt(var)
```

[`FeatureGPPrior`](xref:api#pyrox_gp.FeatureGPPrior) takes any function that gives features. The sums can also come from different files, and `posterior.condition_on` adds the readings of the next day.

A new setting for the fixed waves, without the readings:

```python
# the bare sines, once: the size of each wave now goes into the prior of its weight
root_S = jnp.sqrt(kernel.spectral_density(fixed.frequencies))  # (J,)


def bare(X):
    return fixed(X) / root_S


def with_size(size):
    new = kl.Matern(nu=2.5, variance=size**2, lengthscale=1.0)
    S = new.spectral_density(fixed.frequencies)
    return FeatureGPPrior(bare, lx.DiagonalLinearOperator(S))


total_bare = read(with_size(size), noise)


def score_at(size):  # new settings, and no reading is touched
    return with_size(size).log_marginal(total_bare)
```

On four CPU cores the pass over all readings takes a few seconds, and each new score 0.3 s.
:::

(gp-features-step-6)=
### Step 6: Compare with the kernel that you meant

Tests [A3](#gp-features-a3).

Everything in Step 5 is exact, but for $\tilde{k}$. Nothing warns us that $\tilde{k}$ is not $k$. So we compare, as on [every page of this chapter](#gp-ch9). First the kernels themselves. For this we need no data at all:

::::{figure}
:label: fig-gp-features-gap

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "The covariance against the distance. On the left five random versions of the kernel scatter around the true one, also at large distances. On the right the fixed version with 121 waves lies on the true curve. With 16 or 36 waves it starts too low"
}
:::

The kernel for one hour, from random and from fixed waves. Change the number of features, and then the kernel.
::::

The two are wrong in different ways. The random kernel starts at the right height and then wiggles around the truth, at any distance. The fixed one has no wiggles, but it starts too low when the short waves are missing. **Random waves invent connections, and too few fixed waves lose variance.**

Now the map. For one hour we have $N = 195$ readings, and the kernel that we meant is no problem:

::::{figure}
:label: fig-gp-features-patch

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "patch",
  "alt": "Two maps of the air pressure on 22 October at 06:00 UTC, with lines of equal pressure. On the left the exact one with a deep low south-west of Alaska. On the right the one from waves. With 121 random features it has wrong lows and highs where there are no barometers, with 256 fixed waves it is almost the same as the exact one"
}
:::

22 October 2021, 06:00 UTC, solved in your browser. The small dots are the barometers, and the lines are 10 hPa apart. Roll again and look at the empty parts of the ocean. Then switch to the fixed waves.
::::

Look at the two error bars below the maps. With few waves the map is not only wrong, it is also **too sure**. A sum of 64 waves can only make 64 different patterns. Once the 195 barometers have settled the weights, there is nothing left to be uncertain about, also in places where nobody measured. The truth has more patterns than this, and the simpler prior has declared them impossible.

::::{figure}
:label: fig-gp-features-errors

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "errors",
  "alt": "Two plots against the number of features, on logarithmic scales. For the random waves both errors fall slowly along a straight line. For the fixed waves they fall much faster, and for the smoother kernel they drop to almost zero at 121 waves. For the rough kernel both are bad"
}
:::

The same hour, with the same settings and three different kernels. On the left the {term}`Kullback–Leibler divergence <Kullback–Leibler divergence>` between the two priors for the readings, on the right the typical error of the map.
::::

For one hour the case is clear: 256 fixed waves lose 3.6 nats, and 4,096 random features still lose 11. But the week has three dimensions. We can check it on the 12 hours in the middle, where $N = 2{,}188$:

| Features | Random: nats lost | Fixed: nats lost | Random: map error, hPa | Fixed: map error, hPa |
|--:|--:|--:|--:|--:|
| 200 | 2,225 | 5,985 | 2.1 | 2.5 |
| 896 | 714 | 1,201 | 2.1 | 2.1 |
| 2,420 (the rule) | 406 | 384 | 1.8 | 1.6 |
| 5,096 | 185 | 132 | 1.3 | 1.1 |
| 8,704 | 170 | 62 | 1.2 | 0.9 |

The random columns are the mean of two rolls.

This is a surprise. **With three dimensions the fixed waves have lost their lead.** With few features the random ones are even better, because the lattice wastes its waves in the corners. And 2,420 waves, the number of the rule, are not enough. Why?

The rule promises a good *kernel*, and it keeps the promise: on average the 2,420 waves have 140.9 of the 144 hPa² that they should have. What is missing is 3.1 hPa², or 1.8 hPa. For most data nobody would notice. But our barometers are good to about 1 hPa, so they do see it. **How many waves we need depends on how exact the readings are**, and the rule doesn't ask for this.

**What can we do?** Take more waves until the missing variance is well below $\sigma_\varepsilon^2$. Or keep the number, and give the missing variance back to the diagonal, which is what [9.1](#gp-lowrank) does for its low rank.

:::{dropdown} Code: nats lost on a patch

```python
import gaussx_infer as gi
import lineax as lx


def nats_lost(features, X_patch):
    """KL(p ‖ p̃) of the readings of a patch: the kernel you meant against the waves."""
    zero, eye = jnp.zeros(len(X_patch)), noise**2 * jnp.eye(len(X_patch))
    U = features(X_patch)
    A = lx.MatrixLinearOperator(kernel(X_patch, X_patch) + eye, lx.positive_semidefinite_tag)
    A_waves = lx.MatrixLinearOperator(U @ U.T + eye, lx.positive_semidefinite_tag)
    return gi.gaussian_kl(zero, A, zero, A_waves)


patch = hour == 54  # one hour: small enough for the kernel you meant
lost = nats_lost(fixed, X[patch])
```
:::

(gp-features-solved)=
### Running example: The week on one map

::::{figure}
:label: fig-gp-features-result

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "result",
  "alt": "A map of the air pressure over the North Pacific with lines of equal pressure, and a slider for the time. Several deep lows cross the map from west to east. A second view shows the error bar, which is small near the barometers and up to 8 hPa in the empty north-west"
}
:::

The air pressure from all 34,265 readings and 8,704 fixed waves, with the fitted settings. The small dots are the barometers of that hour, and the lines are 5 hPa apart. Switch to the error bar to see where nobody measures.
::::

We fit the four settings to all readings, by climbing the score of [Step 5](#gp-features-step-5). The full table of the kernel that we meant is too large, so we fit it to every fourth hour, which leaves 8,822 readings:

| Setting | Symbol | First guess | 2,420 fixed | 8,704 fixed | 2,420 random | The kernel we meant, every fourth hour | Unit |
|:--|:--|--:|--:|--:|--:|--:|:--|
| Size | $\sigma_f$ | 12 | 23.6 | 11.2 | 12.6 | 8.3 | hPa |
| Reach | $\ell_s$ | 1,100 | 418 | 584 | 347 | 719 | km |
| Memory | $\ell_t$ | 15 | 11.6 | 13.5 | 6.0 | 14.0 | hours |
| Noise | $\sigma_\varepsilon$ | 1.0 | 1.10 | 0.87 | 1.03 | 0.68 | hPa |
| Score |  |  | −56,094 | −50,158 | −55,874 | (other readings) | nats |

**What do these numbers say?** Read the row of the noise first. The kernel that we meant finds barometers that are good to 0.7 hPa. The 2,420 waves say 1.1 hPa, because everything that they cannot draw must be noise. With 8,704 waves we are in between, and the score is 5,900 nats higher. So **a fitted noise that falls when we add waves is a sign that there were too few.** We don't need the true kernel to see it.

The other settings bend too. With 2,420 waves the fit makes the field twice as large and the reach much shorter. This is not what the weather looks like. It is the only way to give more weight to the shortest waves that are left. So don't read lengthscales off a prior with too few waves.

(gp-features-test)=
### Running example: Hide whole barometers

We hide every tenth barometer for the whole week and predict its readings, and we do this ten times until each one was hidden once. If we hid single hours, the same buoy one hour earlier would give the answer away. The settings are the ones from above, and the 40 strange readings are left out for every model. For the waves this is cheap: we subtract the hidden readings from the sums of [Step 5](#gp-features-step-5) and solve again.

| Model | Error, hPa | Typical miss (median), hPa | Inside the 95 % bar | Time for one score and its slopes |
|:--|--:|--:|--:|--:|
| Mean of the hour | 13.9 | 10.5 | — | — |
| The nearest barometer in the same hour | 2.8 | 1.0 | — | — |
| **Each hour alone, the kernel we meant** | **1.40** | **0.52** | **95 %** | 0.3 s |
| The kernel we meant with time, every fourth hour | 1.46 | 0.62 | 93 % | 18 s |
| 2,420 fixed waves | 1.72 | 0.75 | 92 % | 0.3 s, after 1.3 s once |
| 2,420 random features | 1.80 | 0.80 | 87 % | 9 s |
| 8,704 fixed waves | 1.69 | 0.73 | 88 % | 7 s, after 16 s once |

**The simplest exact model wins.** One hour has only 180 readings. Then the full table is tiny, nothing has to be left out, and the bar holds what it promises. The waves pay for the other hours with detail that they lose, and this trade is bad here, because in every hour there are enough barometers to see the lows directly.

Look at the two rows of fixed waves as well. With more waves the error hardly gets smaller, but the bar does, and fewer readings are inside. The waves fit the known barometers better and become more certain, but not more right.

::::{figure}
:label: fig-gp-features-hidden

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The pressure at one hidden barometer over eight days, with the prediction from all other barometers and its 95 % bar. The fixed waves follow the passing lows, with a narrow bar that some readings miss. A slider goes through eight barometers from west to east"
}
:::

Eight barometers with a full record. None of the dots was used for the line.
::::

**Look closely at the first barometer.** Its dots go up and down twice a day, by about 1 hPa. This is the {term}`tide of the atmosphere <Atmospheric tide>`: the sun heats the upper air, and the pressure at the ground answers with two waves a day, strongest in the tropics. The blue line has none of it, and Step 4 tells us why. The shortest wave in time has a period of $4 L_t / m_t$, which is $458 / 20 = 23$ hours for the small set and $458 / 34 = 13.5$ hours for the large one. A tide of 12 hours **does not exist** in either prior. Each hour alone has no such limit, and it follows every crest.

**Is it the time or the waves?** Both, a little. The kernel with time is also behind the single hours. One reason is [A2](#gp-features-a2): some barometers are wrong by the same amount all week. A model with a memory sees a constant offset for days and believes it. We can test this. In a model made of waves it takes one more column of $\mat{U}$ per barometer, which is one where the reading is its own and zero elsewhere:

| 8,704 fixed waves | Score, nats | Noise, hPa | Error, hPa | Inside the 95 % bar |
|:--|--:|--:|--:|--:|
| as before | −50,158 | 0.87 | 1.69 | 88 % |
| and 453 offsets | −43,364 | 0.68 | 1.63 | 98 % |

The fitted offsets have a size of 2.0 hPa, and the score jumps. The bars are now too wide instead of too narrow, because a few bad barometers make the offsets of all others look large. The error gets a little better, but the single hours stay in front.

So when are waves worth it? When **one slice alone has more readings than we can factor**, as in a satellite swath with 100,000 pixels, or when we need the answer between the hours. The map above is such a case: it is one function of place and time.

(gp-features-cost)=
## What it costs

| | Memory | Work |
|:--|:--|:--|
| The kernel we meant, for each setting | $N^2$ | $N^3 / 3$ |
| One pass over the readings | $J^2$ | $N J^2$ |
| Each setting after that, fixed waves | $J^2$ | $J^3 / 3$ |
| Each new lengthscale, random waves | $F^2$ | $N F^2$ |
| The map at one place | — | $J$, and $J^2$ with its error bar |

::::{figure}
:label: fig-gp-features-cost

:::{anywidget} figures/features.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Memory and work against the number of readings, on logarithmic scales. For the full table both rise steeply. For the waves they are flat, except for one pass over the readings, which rises slowly"
}
:::

Counted, not timed. The dotted line is our week.
::::

For the waves both lines are flat. A whole winter would cost one longer pass, if the number of waves could stay the same. It cannot: a longer record needs more waves in time, $m_t \propto T$, and so $J^3$ grows with $T^3$. **Waves are for many readings in a small box, not for a long record.** For a long record we take the [state-space form](#gp-coast), which only grows with $T$.

(gp-features-pyrox)=
## The same waves inside a larger model

`HSGPFeatures` in pyrox is the same sum with the weights $\vect{b}$ as unknowns of the model. We don't get the closed form of Step 5, but we can change the likelihood. For example with a Student-t, we don't have to remove the 40 strange readings by hand:

```python
import numpyro
import numpyro.distributions as dist
from pyrox_nn import HSGPFeatures

pressure = HSGPFeatures.init(3, modes, fixed.half_widths, kernel=kernel)


def model(X, y=None):
    f = pressure(X)  # draws one weight per wave
    numpyro.sample("y", dist.StudentT(4.0, f, noise), obs=y)
```

NUTS or a guide then finds the 2,420 weights. It takes one lengthscale for all directions, which is why we measure each direction in its own lengthscale before. If the lengthscales are unknown too, use Step 5.

(gp-features-layers)=
:::{dropdown} The random waves as layers

`pyrox_nn` has the random waves of Step 2 as layers with their own prior, one for each kernel. The waves $\vect{w}_j$ and the lengthscale are unknowns of the model, so a guide can learn them:

| Kernel | The waves are drawn from | Cosine and sine | One cosine with a random phase |
|:--|:--|:--|:--|
| Squared exponential | a normal | `RBFFourierFeatures` | `RBFCosineFeatures` |
| Matérn-$\nu$ | a multivariate Student-t with $2 \nu$ degrees of freedom | `MaternFourierFeatures` | `MaternCosineFeatures` |
| Matérn-1/2 (Laplace) | a multivariate Cauchy | `LaplaceFourierFeatures` | `LaplaceCosineFeatures` |

For the squared exponential kernel there is also `OrthogonalRandomFeatures`. Its waves are at right angles, and they are not learned. The layers have a size of one, so multiply by $\sigma_f$. What happens when we learn the waves is in [random Fourier features](../notebooks/random_fourier_features.ipynb), and the same layers as a neural network are in [random features as networks](../notebooks/rff_as_neural_networks.ipynb).
:::

(gp-features-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-features-a1), smooth | a rough field | many waves don't help ([figure](#fig-gp-features-errors)) | neighbours, [9.3](#gp-vecchia), or waves for the long scales and neighbours for the rest, [9.7](#gp-fullscale) |
| [A1](#gp-features-a1), stationary | the field is different from place to place | large misses in one region | [9.6](#gp-local), or a mesh, [9.2](#gp-spde) |
| [A2](#gp-features-a2), independent errors | a barometer with an offset | one buoy that is always wrong | one more unknown per barometer ([tested above](#gp-features-test)) |
| [A3](#gp-features-a3), enough waves | very exact instruments | the fitted noise falls when we add waves | more waves, until the missing variance is below $\sigma_\varepsilon^2$ |
| [A3](#gp-features-a3), few dimensions | $D \ge 4$ | $J = m^D$ explodes | random waves, their error doesn't know $D$ |
| [A3](#gp-features-a3), a wide box | the lengthscale grows in the fit | the prior goes to zero at the edges | a wider box, and more waves |

(gp-features-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings | the kernel you meant, [chapter 3](#gp-ch3) |
| Many readings, but few in each hour or day | each slice alone with the kernel you meant, [as here](#gp-features-test) |
| A smooth field in one or two dimensions | **fixed waves** |
| Three dimensions | both are possible, compare them on a patch |
| Four or more dimensions | **random waves** |
| You need many draws of the prior, and not the posterior | random waves, as in [8.2](#gp-pathwise) |
| A regular grid without gaps | the FFT, [5.1](#gp-fft), which keeps all waves |
| A long record in time | [chapter 6](#gp-ch6), or [9.5](#gp-harmonics) if it repeats |
| A rough field, with detail close to each reading | neighbours, [9.3](#gp-vecchia) |
| You want to keep the prior and shorten the answer | [chapter 10](#gp-ch10). The same sines also work there, and [10.5](#gp-harmonic-features) compares the two ways |

(gp-features-reference)=
## Words and symbols

:::{glossary}
Feature
: One function of the place and the time that enters the model with one unknown weight. Here, a wave.

Atmospheric tide
: The pressure at the ground rises and falls twice a day, because the sun heats the ozone and the water vapour in the air.

Boundary factor
: How much wider the box of the fixed waves is than the data.

Stationary
: Only the difference between two points counts, and not where they are.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | readings, dimensions | — | — |
| $\vect{y}$ | readings around the mean | $\mathbb{R}^{N}$ | hPa |
| $\vect{x}_n$ | place and time of a reading, in lengthscales | $\mathbb{R}^{D}$ | — |
| $k$, $\tilde{k}$ | the kernel we meant, and the simpler one | — | hPa² |
| $S$ | spectral density | — | hPa² |
| $\vect{w}$ | one wave, in radians per lengthscale | $\mathbb{R}^{D}$ | — |
| $F$, $J$ | number of random features, of fixed waves | — | — |
| $\mat{U}$, $\vect{u}_*$ | all waves at all readings, and at a new place | $\mathbb{R}^{N \times J}$, $\mathbb{R}^{J}$ | hPa |
| $\mat{\Phi}$, $\phi_{\vect{j}}$ | the bare sines | $\mathbb{R}^{N \times J}$ | — |
| $\vect{b}$ | one weight per wave | $\mathbb{R}^{J}$ | — |
| $\mat{B}$ | precision of the weights, given the readings | $\mathbb{R}^{J \times J}$ | — |
| $\tilde{\mat{A}}$ | covariance of the readings in the simpler prior | $\mathbb{R}^{N \times N}$ | hPa² |
| $h_d$, $L_d$, $c_d$ | half the width of the data, of the box, and their ratio | $\mathbb{R}$ | — |
| $m_d$ | fixed waves in direction $d$ | — | — |
| $\sigma_f$, $\ell_s$, $\ell_t$, $\sigma_\varepsilon$ | settings | $\mathbb{R}$ | hPa, km, hours, hPa |

In the list of tutorials $\mat{W}$ has the random waves $\vect{w}_j$ as its rows. The $\mat{W}$ of [9.1](#gp-lowrank) is something else, the weights of an interpolation.
:::

Random Fourier features are from @rahimi2007, @sutherland2015 compare the pairs with the random phase, and the waves at right angles are from @yu2016. The Hilbert-space method is from @solin2020, and the rules for the box and the number of waves from @riutortmayol2022. The data and the fits are in geobench, in [`reports/gp-made-of-waves/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-made-of-waves).
