---
title: "7.2 · Matheron's rule: condition a sample, not a covariance"
subtitle: "Gaussian processes · what the forms share"
short_title: "7.2 Matheron's rule"
description: "Six ship crossings over a deep passage in the Pacific, and a question that no error bar can answer: how deep is the sill? How to turn a random sea floor into one that agrees with the ships, why this is exact, and how to draw in one form and correct in another."
label: "gp-matheron"
date: "2026-12-25"
keywords: ["Gaussian processes", "Matheron's rule", "conditional simulation", "pathwise conditioning", "posterior samples", "bathymetry", "Samoan Passage", "sill depth", "gaussx"]
---

+++ {"part": "abstract"}

The best guess of a map is not a map that could exist. It is smoother than any real one, and for a question like "how deep is the shallowest place on the way through?" this matters. For such questions we need samples of the whole map. The usual way is to build the covariance of the posterior and to factor it, and for a map this is often too big. Matheron's rule does it differently: draw a map from the prior, see by how much it misses the data, and spread this miss over the map. The result is an exact sample, and we never build the big covariance. It also doesn't care which form of the Gaussian we use, so we can draw in one and correct in another. We use it to ask how deep the sill of the Samoan Passage is, if all we have is six ship crossings. The possible sills go from 4,546 to 4,909 m, and the real one is at 4,863 m. Then we try the same in 57 other pieces of the ocean. There the rule does its job, but the Gaussian model blocks the channels a bit too often: only 45 of the 57 real sills are inside the 95 % range.

+++

(gp-matheron-problem)=
## The problem

In chapters 3 to 6 we solved the same Gaussian in four forms. Each time we ended up with a best guess and an error bar for every place. For a lot of questions this is all we need: "how warm was it here?" is about one place, and the mean over a region is only [one more row of weights](#gp-linear).

But some questions are about the whole map at once, and they are not linear. How many eddies are there? How long is the ice edge? Where will a float go that drifts through these currents? The error bars cannot answer them, because an error bar says nothing about what the neighbours do. And the best guess cannot answer them either, as we will see in [Step 1](#gp-matheron-step-1).

### Running example: The lowest door to the North Pacific

The bottom water of the North Pacific comes from the south. Most of it squeezes through the Samoan Passage, a gap about 40 km wide in the sea floor between 10° S and 8° S [@roemmich1996; @alford2013]. The water is colder and denser the deeper you go. So the shallowest place on the deepest route, which is called the {term}`sill <Sill>`, decides which water can flow through and which has to stay behind. It is like the lowest door in a wall.

Today a good part of the passage is mapped by ships with a multibeam echo sounder. We take the map of GEBCO [@gebco2025], averaged over one arc minute, which is about 1.8 km. Then we hide it, and keep only what six ships would have seen on their way from west to east. The rest of the map is for checking.

::::{figure}
:label: fig-gp-matheron-data

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the Samoan Passage, 176 km wide and 221 km high. First only six thin lines from west to east are coloured by depth. Then the whole sea floor, with deep water in the south and north and a deep channel between seamounts, and the deepest route through it with its sill in the east"
}
:::

The real depths. Start with what the ships saw, and guess where you would go through. Then look at the whole sea floor and at the deepest route.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Places on the map, 120 × 96 | $G$ | 11,520 | — |
| Readings on the six crossings | $N$ | 576 | — |
| Distance between two crossings | | 37 | km |
| Shallowest and deepest place | | 2,775, 5,544 | m |
| Mean of the readings | $m$ | 4,737 | m |
| Part of the map measured by ships | | 86 | % |
| The real sill, 8.22° S, 168.68° W | | 4,863 | m |

The last number is what we are after. It depends on the size of our cells: a groove that is narrower than 1.8 km is averaged away. So on this page "the sill" always means the one of the map in cells of one arc minute, for the real map and for ours. We also only look between the first and the last crossing, since behind them we would guess without any ship on the other side.

:::{dropdown} Code: download the sea floor

```python
import fsspec
import h5py
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

GEBCO = "https://dap.ceda.ac.uk/bodc/gebco/global/gebco_2025/"
GEBCO += "sub_ice_topography_bathymetry/netcdf/gebco_2025_sub_ice.nc"
# corner at 170° W, 9.6° S; one arc minute is four cells of GEBCO
WEST, SOUTH, NX, NY = -170.0, -9.6, 96, 120

web = fsspec.filesystem("http")
with web.open(GEBCO, block_size=2**17) as file, h5py.File(file) as grid:
    begin = grid["elevation"].id.get_offset()
# the file holds one row per latitude, 86,400 numbers of two bytes each
first = round((SOUTH + 90) * 240), round((WEST + 180) * 240)
starts = [begin + 2 * (86400 * (first[0] + j) + first[1]) for j in range(4 * NY)]
rows = web.cat_ranges([GEBCO] * len(starts), starts, [a + 8 * NX for a in starts])
fine = -np.stack([np.frombuffer(row, "<i2") for row in rows])
# depth in m, means over one arc minute
# (NY, NX)
depth = fine.reshape(NY, 4, NX, 4).mean(axis=(1, 3))
print(depth.shape, depth.min().round(), depth.max().round())  # (120, 96) 2775 5544
```
:::

:::{dropdown} Code: send six ships

```python
# Shapes: N = 576 readings, G = 120 × 96 = 11,520 places
# six crossings from west to east, 20 cells apart, each one a bit tilted
column = np.tile(np.arange(NX), 6)
tilt = np.array([4, -4, 4, -4, 4, -4])[:, None] * (np.arange(NX) / (NX - 1) - 0.5)
row = np.rint(10 + 20 * np.arange(6)[:, None] + tilt).astype(int).ravel()
# where each reading sits in the map, when the map is one long vector
# (N,)
seen = row * NX + column
level = depth[row, column].mean()
# depth minus the mean of the readings, m
# (N,)
y = jnp.asarray(depth[row, column] - level)
```
:::

(gp-matheron-idea)=
## The idea

**ELI5: the suit off the rack.** You need a suit that fits. A tailor could weave the cloth and cut everything to your size, and this takes weeks. Or you buy one off the rack. It is a real suit, with real seams and pockets, but it was not made for you. So you put it on, the tailor sees that the sleeve is 3 cm too long and the waist 2 cm too wide, and corrects only this. The correction is spread over the cloth, so there is no step at the place of the pin.

A sample from the prior is a suit off the rack. It is a complete sea floor with the right roughness, but it doesn't know about our ships. We send the ships over it, we see by how much the readings are off, and we spread the difference. If we want ten samples, then we buy ten suits. There is only one tailor, who has to learn the job only once.

:::{prf:algorithm} Matheron's rule
:label: gp-matheron-alg

**Input:** readings $\vect{y}$ with a known noise, a way to draw from the prior, and a way to solve with the covariance of the readings.

1. Draw a whole map $\vect{f}_0$ from the prior ([Step 4](#gp-matheron-step-4)).
2. Measure it like the real one, with its own random noise. These are the pretend readings $\vect{y}_0$ ([Step 3](#gp-matheron-step-3)).
3. Compute the miss $\vect{y} - \vect{y}_0$, and the best guess for a map with these readings ([Step 5](#gp-matheron-step-5)).
4. Add this correction to $\vect{f}_0$.
5. Repeat for as many maps as you want, and ask each one your question ([Step 7](#gp-matheron-step-7)).

**Output:** exact and independent samples of the posterior. No covariance between the places of the map is ever built.
:::

(gp-matheron-model)=
## The model

:::{prf:assumption} The sea floor is a stationary Gaussian process
:label: gp-matheron-a1
:enumerator: A1

Let's assume that the depth at place $\vect{x}$ is a mean plus a random part $f$, both in m:

$$
f \sim \mathcal{GP}(0, k)
$$

$$
k(\vect{x}, \vect{x}') = \sigma^2 \left( 1 + \sqrt{3} \frac{r}{\ell} \right) \exp\left( -\sqrt{3} \frac{r}{\ell} \right)
$$ (gp-matheron-eq-kernel)

where $r = \lVert \vect{x} - \vect{x}' \rVert$ is the distance in km, $\sigma$ the typical height of the relief and $\ell$ its reach. This is a Matérn-3/2, the one of [5.1](#gp-fft). For the mean depth $m$ we take the mean of the readings.
:::

:::{aside}
**A1 breaks** where the sea floor has two characters. Sediment fills the basins and makes them flat, and a volcano is steep on all sides. Neither looks like a draw from one Gaussian.
:::

It is not a new idea to treat the sea floor as a random field. @goff1988 did it with one of the first multibeam sounders, with a covariance from the same family.

:::{prf:assumption} Each reading is one place plus its own noise
:label: gp-matheron-a2
:enumerator: A2

$$
\vect{y} = \mat{H} \vect{f} + \gvect{\varepsilon}
$$

$$
\gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \sigma_\varepsilon^2 \mat{I})
$$ (gp-matheron-eq-reading)

where $\vect{f} \in \mathbb{R}^{G}$ is the map, and $\mat{H} \in \{0, 1\}^{N \times G}$ picks the places under the ships. The readings $\vect{y} \in \mathbb{R}^{N}$ have the mean $m$ taken off.
:::

:::{aside}
**A2 breaks** if a whole crossing is off by the same amount, for example because of a wrong speed of sound in the water. Then the pretend ships need the same kind of error, and the rule still works.
:::

We need three covariances from this: $\mat{K} \in \mathbb{R}^{G \times G}$ between all places of the map, $\mat{K}_{*X} = \mat{K} \mat{H}^\top \in \mathbb{R}^{G \times N}$ between the places and the readings, and the one of the readings themselves,

$$
\mat{A} = \mat{H} \mat{K} \mat{H}^\top + \sigma_\varepsilon^2 \mat{I} \in \mathbb{R}^{N \times N}
$$ (gp-matheron-eq-a)

For the settings we take the ones with the highest score on the 576 readings, as in [5.1](#gp-fft):

| Setting | Symbol | Best value | Unit |
|:--|:--|--:|:--|
| Height of the relief | $\sigma$ | 385 ± 29 | m |
| Reach | $\ell$ | 10.0 ± 0.7 | km |
| Noise of a reading | $\sigma_\varepsilon$ | 24 ± 4 | m |

The reach is short, compared with the 37 km between two crossings. So in the middle between two ships the model knows very little, and this is where the samples will differ most. A Matérn-1/2 is 50 nats worse on the same readings, and a Matérn-5/2 is 20 nats worse.

(gp-matheron-step-1)=
### Step 1: The best guess is not a sea floor

Uses [A1](#gp-matheron-a1).

We already know the best guess and the covariance of the posterior, from [chapter 3](#gp-ch3):

$$
\gvect{\mu} = \mat{K}_{*X} \mat{A}^{-1} \vect{y}
$$

$$
\gmat{\Sigma} = \mat{K} - \mat{K}_{*X} \mat{A}^{-1} \mat{K}_{*X}^\top
$$ (gp-matheron-eq-posterior)

The mean is the best guess for **each place**, and it is the average over all sea floors that agree with the ships. But an average of rough maps is a smooth map. A hill that could be here or there is a bit of a hill everywhere, and so it is nowhere.

Let's see what this does to a simple question. We go along one straight line from south to north, and ask for its shallowest place. This is a minimum over the places $g$ on the line. The minimum of an average is never below the average of the minima, so

$$
\mathbb{E}\left[ \min_g f_g \mid \vect{y} \right] \leq \min_g \mu_g
$$ (gp-matheron-eq-jensen)

On a fixed line, the best guess is **always** too deep on average, or at best equal. For somebody who lays a cable or sails a submarine, this is the wrong side to err on.

::::{figure}
:label: fig-gp-matheron-best

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "best",
  "alt": "Depth along a line of 220 km from south to north with six readings. The best guess in blue is a smooth curve through the readings. A possible sea floor in orange passes the same readings but is rough between them, and its shallowest place is shallower than the one of the blue curve"
}
:::

One line through the passage at 168.68° W, with the six readings on it. The curves use only these six. Draw a few sea floors and compare the big dots.
::::

For the sill it is less clear. It is the best one of many routes, and each route is as deep as its shallowest place. The minimum pulls the best guess to the deep side, but a rough sea floor also has more routes to choose from, and this pulls to the other side. We can't say in advance which one wins. So we need to look at whole sea floors.

(gp-matheron-step-2)=
### Step 2: The usual way, and where it stops

Uses [Eq. %s](#gp-matheron-eq-posterior).

A textbook would now factor the covariance of the posterior, $\gmat{\Sigma} = \mat{L} \mat{L}^\top$, and turn random numbers into samples:

$$
\vect{f} = \gvect{\mu} + \mat{L} \vect{z}
$$

$$
\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})
$$ (gp-matheron-eq-dense)

This is right, and for a few thousand places there is nothing wrong with it. But look at the size. We have only 576 readings, and still $\gmat{\Sigma}$ has a row for each of the 11,520 places of the **map**. This is 1.1 GB. If we want the map at the full resolution of GEBCO, 15 arc seconds, it has 184,320 places and $\gmat{\Sigma}$ needs 272 GB.

It gets worse. The prior was stationary, and this is what made it cheap in [chapter 5](#gp-ch5). The posterior isn't: a place under a ship is not like a place between two ships. So all the structure that we had is gone, exactly when we want to use it.

(gp-matheron-step-3)=
### Step 3: Slide, don't select

Uses [A2](#gp-matheron-a2).

Here is the other way to think about it. Imagine that we draw a lot of sea floors from the prior, and send our ships over each of them. Conditioning on the data means that we keep only the ones for which the pretend readings are the same as the real ones. This is correct and hopeless, because no draw will ever agree with 576 readings.

But do we have to throw the others away? Let's write the pretend readings of a draw as

$$
\vect{y}_0 = \mat{H} \vect{f}_0 + \gvect{\varepsilon}_0
$$ (gp-matheron-eq-pretend)

where $\vect{f}_0 \sim \mathcal{N}(\vect{0}, \mat{K})$ is the draw and $\gvect{\varepsilon}_0 \sim \mathcal{N}(\vect{0}, \sigma_\varepsilon^2 \mat{I})$ is new noise. Now we split the draw into two parts, the one that its readings explain and the rest:

$$
\vect{f}_0 = \mat{K}_{*X} \mat{A}^{-1} \vect{y}_0 + \vect{r}
$$ (gp-matheron-eq-split)

What does the rest $\vect{r}$ have to do with the readings? We compute their covariance:

$$
\operatorname{Cov}[\vect{r}, \vect{y}_0] = \operatorname{Cov}[\vect{f}_0, \vect{y}_0] - \mat{K}_{*X} \mat{A}^{-1} \operatorname{Cov}[\vect{y}_0, \vect{y}_0] = \mat{K}_{*X} - \mat{K}_{*X} \mat{A}^{-1} \mat{A} = \mat{0}
$$ (gp-matheron-eq-independent)

Nothing! And since everything here is Gaussian, no covariance means that they are independent. So the rest is the same for whatever the ships measure. We can take the pretend readings out, put the real ones in, and leave the rest as it is:

:::{important} Matheron's rule
$$
\vect{f} = \vect{f}_0 + \mat{K}_{*X} \mat{A}^{-1} (\vect{y} - \vect{y}_0)
$$ (gp-matheron-eq-rule)

is an exact sample of the posterior: a draw from the prior, plus the best guess for its miss.
:::

It is quick to check. The mean of the right side is $\mat{K}_{*X} \mat{A}^{-1} \vect{y} = \gvect{\mu}$, because $\vect{f}_0$ and $\vect{y}_0$ have mean zero. What still varies is $\vect{r}$, and its covariance is

$$
\operatorname{Cov}[\vect{r}] = \mat{K} - \mat{K}_{*X} \mat{A}^{-1} \mat{K}_{*X}^\top = \gmat{\Sigma}
$$ (gp-matheron-eq-check)

::::{figure}
:label: fig-gp-matheron-pairs

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "Four hundred dots in a tilted cloud: the reading of a ship on the horizontal axis and the depth at a place nearby on the vertical axis. One view keeps only the dots in a thin strip around the real reading. The other view slides every dot along parallel lines onto the real reading"
}
:::

One reading and one place nearby. First keep only the draws that fit, and count how few there are. Then slide them all: each dot moves along the same slope, and keeps its distance to it.
::::

The slope in this figure is $\mat{K}_{*X} \mat{A}^{-1}$, for one reading. A dot that lies above the line before still lies above it by the same amount after, and this amount is $\vect{r}$. Now the same thing for a whole line of the map:

::::{figure}
:label: fig-gp-matheron-rule

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "rule",
  "alt": "A line of 220 km from south to north, in five steps. A random curve in violet, six pretend readings on it, green bars from these to the six real readings, a smooth green curve through the bars, and the sum in orange, which passes the real readings and is as rough as the violet curve"
}
:::

Go through the five steps. The correction is smooth, and all the roughness of the result comes from the draw.
::::

The rule is much older than machine learning. It comes from the group of Georges Matheron, who worked on ore deposits, and there it is called {term}`conditional simulation <Conditional simulation>` [@chiles2012]. In mining the best guess has the same problem as here: a smooth map of the gold hides the rich and the poor spots. Astronomers found it again to make up universes that agree with the galaxies that we see [@hoffman1991], and in machine learning it is known as {term}`pathwise conditioning <Pathwise conditioning>` [@wilson2021].

:::{admonition} Don't forget the noise of the pretend ships
:class: warning

The easiest mistake is to leave out $\gvect{\varepsilon}_0$ and to use $\vect{y}_0 = \mat{H} \vect{f}_0$. The maps still look fine. But then the covariance of the pretend readings is not $\mat{A}$, [Eq. %s](#gp-matheron-eq-independent) is no longer zero, and the samples are too sure of themselves near the ships.
:::

(gp-matheron-step-4)=
### Step 4: Draw the sea floor in the spectral form

Uses [A1](#gp-matheron-a1).

What did we gain? The two hard jobs are now separate. We have to draw from the **prior** on the whole map, and we have to solve with the **readings**. The prior is still stationary, so we can use what we learned in chapter 5.

There we saw that on an even ring, waves are the eigenvectors of every stationary kernel ([5.1](#gp-fft-step-2)), and in two dimensions the ring becomes a torus ([5.3](#gp-spectral-grids)). So we give each wave its own random amplitude, and an FFT adds them up:

$$
\vect{f}_0 = \mat{F}^\mathsf{H} \op{diag}(\sqrt{\vect{s}}) \mat{F} \vect{z}
$$

$$
\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})
$$ (gp-matheron-eq-draw)

where $\mat{F}$ is the unitary two-dimensional Fourier transform, and $\vect{s}$ holds the variances of the waves, which are the FFT of the covariance of one place with all others. The covariance of $\vect{f}_0$ is then $\mat{F}^\mathsf{H} \op{diag}(\vect{s}) \mat{F}$, which is the kernel on the torus.

But the sea floor is not a torus. If we draw on a torus of the size of our map, then the north edge fits to the south edge, and this is wrong. In [5.1](#gp-fft-step-5) we had to repair the two ends. For a draw there is an easier way. We take a torus that is about twice as wide in both directions, draw on all of it, and **cut out** our map [@dietrich1997]. Between two places of the map, the short way round is then always the direct way. So the kernel on this part is exactly the one of [A1](#gp-matheron-a1).

::::{figure}
:label: fig-gp-matheron-torus

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "torus",
  "alt": "A random sea floor on a large rectangle, with hills in orange and basins in blue. A smaller rectangle in one corner is our map. When the edges are moved to the middle, there is no seam"
}
:::

One draw on the torus, which is here a bit wider than in the code. Move the edges to the middle: there is no seam, because left continues on the right and top on the bottom. Our map in the corner doesn't see this.
::::

:::{admonition} When a wave gets a negative variance
:class: tip dropdown

If the torus is too small for the reach, some entries of $\vect{s}$ come out negative, and there is no square root. With our reach of 10 km none of the 49,152 is negative. With 25 km there are a few tiny ones, and we can set them to zero. If they get large, take a larger torus.
:::

:::{dropdown} Code: a hundred sea floors from the prior

```python
import kernellib as kl

# the best settings: size and noise in m, reach in km
theta = {"size": 385.0, "reach": 10.0, "noise": 24.0}
# one arc minute at 8.6° S, km north and km east
DY, DX = 1.843, 1.834
# the torus: about twice as wide as the map in both directions
TY, TX = 256, 192


# user
# k(r) = σ² (1 + √3 r/ℓ) exp(−√3 r/ℓ), from place 0 to every place, short way round
# → (TY, TX)
def first_map(theta):
    north = DY * jnp.minimum(jnp.arange(TY), TY - jnp.arange(TY))
    east = DX * jnp.minimum(jnp.arange(TX), TX - jnp.arange(TX))
    places = jnp.stack(jnp.meshgrid(north, east, indexing="ij"), axis=-1)
    # today (kernellib)
    kernel = kl.Matern(variance=1.0, lengthscale=theta["reach"], nu=1.5)
    column = kernel(places.reshape(-1, 2), jnp.zeros((1, 2)))
    return theta["size"] ** 2 * column.reshape(TY, TX)


# user
# f₀ = F⁻¹ (√s ⊙ F z),  z ~ 𝒩(0, I),  s = DFT₂(first map)
# → (draws, G)
def draw_prior(key, theta, draws):
    s = jnp.fft.fft2(first_map(theta)).real
    z = jax.random.normal(key, (draws, TY, TX))
    torus = jnp.fft.ifft2(jnp.sqrt(jnp.maximum(s, 0.0)) * jnp.fft.fft2(z)).real
    # keep the corner that is our map
    return torus[:, :NY, :NX].reshape(draws, -1)


f0 = draw_prior(jax.random.key(0), theta, 100)
```
:::

(gp-matheron-step-5)=
### Step 5: Correct it in the moment form

Uses [Eq. %s](#gp-matheron-eq-rule).

The ships sail on lines, not on a full grid, so the FFT can't solve for us. But there are only 576 readings, and this is a small problem for the form of [chapter 3](#gp-ch3). For each draw we need

$$
\vect{w} = \mat{A}^{-1} (\vect{y} - \vect{y}_0)
$$

$$
\vect{f} = \vect{f}_0 + \mat{K}_{*X} \vect{w}
$$ (gp-matheron-eq-weights)

with one weight $w_n$ for each reading. The matrix $\mat{A}$ doesn't depend on the draw. So we factor it **once**, and each further sea floor costs only two small triangular solves and one product. This is the tailor who learns the job once.

::::{figure}
:label: fig-gp-matheron-maps

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A map of the passage in four views: a random draw with the six ship lines, the smooth correction, the possible sea floor that is their sum with the deepest route in pink, and the best guess, which is smooth between the ship lines"
}
:::

The whole rule on the whole map, computed in your browser. Draw again a few times, and watch where the deepest route goes.
::::

Compare a possible sea floor with the best guess. Both agree with the ships, but only one of them is as rough as the bottom of an ocean. From one place to the next one in the east, the real depth changes by 107 m (standard deviation). On the possible sea floors it is also 107 m, and on the best guess only 46 m.

But look at the shapes too. The real passage has long channels and ridges, and our draws have round blobs. We will come back to this.

:::{admonition} The product can go back to the waves
:class: tip dropdown

For a finer map, $\mat{K}_{*X}$ becomes the largest matrix: 0.8 GB at 15 arc seconds. We don't need to build it. Since $\mat{K}_{*X} \vect{w} = \mat{K} \mat{H}^\top \vect{w}$, we write the weights into an empty map at the places of the readings, and multiply this map with $\mat{K}$. On the torus this is an FFT, a product with $\vect{s}$ and an FFT back. The figure above does it like this.
:::

:::{dropdown} Code: correct all hundred at once

```python
import gaussx_infer as gi
import lineax as lx

# km north and east of the corner, for every place of the map
# (G, 2)
grid = jnp.stack(jnp.meshgrid(DY * jnp.arange(NY), DX * jnp.arange(NX), indexing="ij"))
grid = grid.reshape(2, -1).T
# today (kernellib)
kernel = kl.Matern(variance=theta["size"] ** 2, lengthscale=theta["reach"], nu=1.5)
# K_*X: every place with every reading
# (G, N)
K_cross = kernel(grid, grid[seen])
# A = K_XX + σ_ε² I
# (N, N)
A = K_cross[seen] + theta["noise"] ** 2 * jnp.eye(len(y))

# the pretend readings: the same places, and noise of the same size
# y₀ = H f₀ + ε₀
# (draws, N)
noise = theta["noise"] * jax.random.normal(jax.random.key(1), (100, len(y)))
y0 = f0[:, seen] + noise
# today (gaussx-infer)
# f = f₀ + K_*X A⁻¹ (y − y₀)
# (draws, G)
f = gi.matheron_update(
    f0,
    y0,
    y,
    cross_covariance=lx.MatrixLinearOperator(K_cross),
    conditioning_covariance=lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag),
)
# one hundred sea floors that agree with the ships, m
maps = np.asarray(level + f).reshape(-1, NY, NX)
```

The operators `K_cross` and `A` are dense here. With a structured operator from gaussx in their place, the same call uses its fast solve.
:::

(gp-matheron-step-6)=
### Step 6: The same rule in any form

Uses [Eq. %s](#gp-matheron-eq-rule).

We drew with waves and corrected with a covariance. Nothing in [Step 3](#gp-matheron-step-3) asked how the draw was made, or how the solve was done. We only need two things: something that **draws** from the prior and something that **finds the best guess** for given readings. And each form of chapters 3 to 6 has its own way for both:

| Form | Draw $\vect{f}_0$ from the prior | Best guess for the miss | Shown in |
|:--|:--|:--|:--|
| Moment | $\mat{L} \vect{z}$ with $\mat{K} = \mat{L} \mat{L}^\top$, or one small factor per axis on a table | solve with $\mat{A}$ | [3.2](#gp-linear), [3.3](#gp-grid) |
| Precision | solve $\mat{L}^\top \vect{f}_0 = \vect{z}$ with $\gmat{\Lambda} = \mat{L} \mat{L}^\top$ | solve with $\gmat{\Lambda}_\text{post}$ | [4.1](#gp-chain), [4.3](#gp-spacetime) |
| Spectral | a random size for each wave, one FFT | one division per wave, if the grid is full | [5.1](#gp-fft), [5.3](#gp-spectral-grids) |
| State space | run the model forward with random kicks | filter forward, smooth back | [6.1](#gp-stream), [6.3](#gp-coast) |

The third column is what we already did in these chapters, only that the readings are now the misses. In the precision form, for example, the rule becomes

$$
\vect{f} = \vect{f}_0 + \frac{1}{\sigma_\varepsilon^2} \gmat{\Lambda}_\text{post}^{-1} \mat{H}^\top (\vect{y} - \vect{y}_0)
$$

$$
\gmat{\Lambda}_\text{post} = \gmat{\Lambda} + \frac{1}{\sigma_\varepsilon^2} \mat{H}^\top \mat{H}
$$ (gp-matheron-eq-precision)

which is the same map as [Eq. %s](#gp-matheron-eq-rule) if $\gmat{\Lambda} = \mat{K}^{-1}$. In the state-space form it says: run the model forward with random kicks, take readings from this run, and smooth the difference to the real ones. This is the simulation smoother of @durbin2002, and in ocean and weather forecasting the ensemble Kalman filter with perturbed observations corrects each member with the same formula, only with a covariance that is estimated from the ensemble itself.

:::{prf:assumption} Both halves speak of the same prior
:label: gp-matheron-a3
:enumerator: A3

The draw $\vect{f}_0$ has the covariance $\mat{K}$, the same one that is in $\mat{K}_{*X}$ and in $\mat{A}$.
:::

:::{aside}
**A3 breaks** if the draws are approximate, for example with the same few random waves for every draw. With new waves each time the covariance is right, and only the shape is not Gaussian. Close to the data the correction hides the error, and far from the data nothing does. See [8.2](#gp-ch8) and [10.7](#gp-ch10).
:::

This is the one condition for mixing forms. Our torus and our kernel agree to the last digit on the map. But a [Matérn on a lattice](#gp-spacetime) is only close to the kernel with the same name, so if you draw with one then also correct with it.

:::{admonition} Do I always need the rule?
:class: tip dropdown

No. If you have a sparse factor of $\gmat{\Lambda}_\text{post}$, solve $\mat{L}_\text{post}^\top (\vect{f} - \gvect{\mu}) = \vect{z}$ and you have a sample of the posterior directly. A Kalman filter can also draw on its way back. And with a full grid the posterior is still diagonal in the waves. The rule pays when the prior is easy and the posterior isn't, like here, or when the solve is done by an iterative method that gives no factor at all.
:::

(gp-matheron-step-7)=
### Step 7: Ask every sea floor the same question

Uses [Step 5](#gp-matheron-step-5).

Now the rest is counting. Let $h$ be any function that takes a map and gives a number. For us it is the depth of the sill:

$$
h(\vect{f}) = m + \max_{\text{routes}} \, \min_{g \in \text{route}} f_g
$$ (gp-matheron-eq-sill)

It looks like we have to try all routes, but there is a trick. Keep only the places that are deeper than some level, and see if you can still go from the first crossing to the last one. If you can, try a deeper level, and if not, a shallower one. We halve the interval each time, and after 15 steps we know the sill to 0.1 m.

With $S$ sea floors $\vect{f}^{(1)}, \dots, \vect{f}^{(S)}$, the probability that the sill is deeper than some depth $d$ is just the share of the maps for which it is:

$$
p(h > d \mid \vect{y}) \approx \frac{1}{S} \sum_{s=1}^{S} \mathbb{1}[h(\vect{f}^{(s)}) > d]
$$ (gp-matheron-eq-count)

The samples are independent, so the error of this share $p$ is $\sqrt{p (1 - p) / S}$. With $S = 100$ and $p = 5$ % this is 2.2 %, which is nearly half of the answer. With $S = 1{,}000$ it is 0.7 %.

:::{dropdown} Code: the sill of each map

```python
from scipy.ndimage import label


# user
# the deepest level at which the first and the last crossing are still connected
# (NY, NX) → ()
def sill(depth):
    # only what lies between the ships, rows 10 to 110
    depth = depth[10:111]
    low, high = depth.min(), depth.max()
    # halve the interval until it is shorter than 0.1 m
    while high - low > 0.1:
        level = 0.5 * (low + high)
        basins, _ = label(depth >= level)
        south, north = set(basins[0]) - {0}, set(basins[-1]) - {0}
        if south & north:
            low = level
        else:
            high = level
    return low


print(sill(depth))  # 4863 m, the real one
sills = np.array([sill(one) for one in maps])
```
:::

(gp-matheron-result)=
## What we get

We draw 1,000 possible sea floors and ask each one for its sill.

::::{figure}
:label: fig-gp-matheron-histogram

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "histogram",
  "alt": "A histogram of the sill depth of 1,000 possible sea floors, from about 4,450 to 5,000 m, with its middle at 4,724 m. The sill of the best guess is at 4,774 m, and the real one at 4,863 m, in the right part of the histogram"
}
:::

Move the slider to read off how likely it is that water from a certain depth gets through. Then look at what happens if we draw each place on its own.
::::

| The sill, from six crossings | Depth, m |
|:--|--:|
| On the best guess | 4,774 |
| On 1,000 possible sea floors, the middle one | 4,724 |
| 95 % of them are between | 4,546 and 4,909 |
| The real one | 4,863 |

So the best guess has one answer and doesn't tell us how good it is, and it is wrong by 89 m. The samples give a range, and the real sill is inside. But it is not in the middle: only 6 % of our sea floors have a deeper sill. One case doesn't tell us if this is chance.

There is a second question that comes for free: **where** is the sill? We only have to write down the place each time.

::::{figure}
:label: fig-gp-matheron-where

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "where",
  "alt": "The map of the passage with the six ship lines and about a thousand pink dots, one for the sill of each possible sea floor. Most dots are in the eastern half, in a band from south to north, and the ring for the real sill is among them"
}
:::

The place of the sill on each of the 1,000 sea floors, on top of the real depths, which the model has not seen.
::::

The six ships are enough to say which side: 79 % of the sills are in the eastern half, where the real one is. The passage has more than one channel [@voet2015], and the western ones get the rest. But they are not enough to say which place, because only 14 % are within 20 km of the real one. With one more ship, we would sail along this pink band.

(gp-matheron-test)=
### Can we trust it?

There are two things to check, and they are not the same.

**Is the rule right?** This we can test without any data. The rule multiplies the draw and its pretend readings with a fixed matrix, so we can compute the covariance of the result and compare it with $\gmat{\Sigma}$ from the dense formula. On 312 places spread over the map, they agree to 14 digits. The samples then only have to agree up to chance, and they do. With a hundred times more samples, the error is ten times smaller:

| 312 places, against the dense posterior | 100 samples | 1,000 samples | 10,000 samples |
|:--|--:|--:|--:|
| Error of the mean, compared with the error bar | 9.9 % | 3.2 % | 1.1 % |
| Error of the spread | 6.7 % | 2.2 % | 0.7 % |

**Is the model right?** One sill is one number, and it can be right by luck. Other ships over the same passage would not help much, because the answer stays the same. So we go to other places. We cut the ocean between 46° S and 46° N into boxes of the size of ours, and keep a box if ships have measured at least 85 % of it, if its sill is really measured, and if it is nowhere shallower than 500 m. From these we take one per region of 10° × 10°, by chance. This gives 57 boxes, and we made this rule before we fitted anything. In each box we keep six crossings, fit the settings again, and draw 1,000 sea floors.

::::{figure}
:label: fig-gp-matheron-trust

:::{anywidget} figures/matheron.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "For 57 other pieces of the ocean, a vertical bar with the range of the possible sills around the real one. 45 bars contain the real sill and 12 do not. Most of the bars reach further to the shallow side than to the deep side"
}
:::

Each bar is another piece of the ocean, and the black line is its real sill. If the model were honest, about 54 of the 57 bars would touch the line.
::::

| The sill in 57 other boxes | Typical error, m | Half of the errors are below, m | Too deep (+) or too shallow (−), m | Real one inside the 95 % range |
|:--|--:|--:|--:|--:|
| Best guess | 143 | 49 | −18 ± 19 | — |
| Each place drawn on its own, from its error bar | 179 | 82 | −80 ± 21 | 19 of 57 |
| Matheron's rule, mean of the samples | 170 | 63 | −54 ± 22 | 45 of 57 |

The second row is what we get if we ignore that neighbours vary together. Each place is then a random number around the best guess, the map is full of spikes, and every route is blocked by one of them. Its range is far too narrow. So the joint samples matter a lot.

But the third row is not good either. The range holds the real sill in 79 % of the boxes and not in 95 %, and the possible sills are too shallow by about 54 m. If we only want **one number** for the sill, then the best guess is the better one here. The rule is exact, we just checked this, so it must be the model. Our best explanation is that it thinks that the deep places are blobs that lie around by chance. A real channel is long, because something has made it, like a fault or the flow itself. So the real sea floor lets the water through more easily than a Gaussian with the same covariance. In groundwater this is a known trap: two rocks with the same covariance can let through very different amounts of water [@gomezhernandez1998].

So where are the samples better? For a question that the best guess gets wrong **on purpose**. In [Step 1](#gp-matheron-step-1) we asked for the shallowest place on a straight line, and we saw that the best guess has to be too deep. So let's ask this in the 57 boxes too, on the line from south to north through the middle of each one:

| The shallowest place on a line, 57 boxes | Too deep (+) or too shallow (−), m | Typical error, m | Real one inside the 95 % range |
|:--|--:|--:|--:|
| Best guess | +270 ± 59 | 521 | — |
| Each place drawn on its own, from its error bar | −170 ± 60 | 481 | 19 of 57 |
| Matheron's rule, mean of the samples | −12 ± 55 | 408 | 37 of 57 |

Here it is as the theory says. The best guess would send the submarine 270 m too deep, and the samples have no such error on average. But their range is again too narrow, and it misses on both sides: 9 of the real ones are shallower and 11 are deeper. Probably one size and one reach are not enough for a box that has flat basins and steep seamounts ([A1](#gp-matheron-a1)).

We also tried the two other Matérns. The 3/2 has the highest score in 48 of the 57 boxes. But for the sill, the 1/2 does better: its range is narrower (194 m, compared with 266 m) and it still holds 43 of the 57. So the kernel that describes the readings best is not always the best one for the question.

:::{dropdown} Where the numbers come from

The fits, the 57 boxes and the figures are in geobench, in [`reports/gp-matheron-rule`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-matheron-rule). `fit.py` makes the numbers for the passage, `boxes.py` the ones for the other boxes, and `check.py` compares the code with the dense formulas. The depths are from GEBCO 2025, which can be downloaded without an account. The best guess of a box uses the settings of the Matérn-3/2.
:::

(gp-matheron-cost)=
## What it costs

For $S$ samples of a map with $G$ places from $N$ readings, on a torus with $T$ places:

| | Factor the posterior ([Step 2](#gp-matheron-step-2)) | Matheron's rule |
|:--|--:|--:|
| Once | $N^3 + N^2 G + N G^2 + G^3$ | $N^3$ |
| For each sample | $G^2$ | $T \log T + N^2 + N G$ |
| Largest matrix, our map | 1.1 GB | 53 MB |
| Largest matrix, at 15 arc seconds | 272 GB | 2.7 MB, with the product by FFT |
| Time for 1,000 samples, our map | 25 s | 3.3 s |

The memory is counted for the matrix only, with 8 bytes per number. The times are for one core, with the product by FFT. On our small map the usual way still works, it is only 8 times slower. The point is the first row, because it decides what happens on a larger map. The cube of the **map** is gone, and only the cube of the readings is left.

(gp-matheron-breaks)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| [A1](#gp-matheron-a1), one kernel for the whole map | basins are flat and seamounts are steep | a kernel whose size changes from place to place. The draw is still cheap: draw, then multiply |
| [A1](#gp-matheron-a1), Gaussian | the depths have a long tail | transform the depths first, use the rule, and transform each sample back |
| [A1](#gp-matheron-a1), Gaussian | the question is about long connected shapes, like our channels | a prior that knows them, for example one that was trained on other sea floors. This is what we have not solved here |
| [A1](#gp-matheron-a1), known settings | six crossings say little about the reach | draw the settings too, and use the rule once for each of them, as in [part III](#gp-unknowns) |
| [A2](#gp-matheron-a2), Gaussian noise | the readings are counts or yes and no | the rule needs a Gaussian. Replace the likelihood first, as in [chapter 11](#gp-ch11) |
| [A3](#gp-matheron-a3), the same prior | all draws share the same few random waves | new waves for each draw, more of them, or an exact draw where you can |
| $N$ is small, which we used in [Step 5](#gp-matheron-step-5) | there are 50,000 readings | conjugate gradients: one solve per sample, in [8.2](#gp-ch8) |

(gp-matheron-which)=
## Which one to use

| Your question | Use |
|:--|:--|
| A value or an error bar at some places | the mean and the variance, no samples |
| A mean, a sum, a slope or any other linear question | [one row of weights](#gp-linear), it is exact |
| A maximum, a count, a route, a first crossing | samples of the whole map, this page |
| The same on a map with less than about 2,000 places | factor the posterior, it is simpler |
| The same with a sparse precision or along time | draw from the posterior factor directly ([4.3](#gp-spacetime)), or on the way back of the filter ([6.1](#gp-stream)) |
| You don't know yet where you will evaluate the sample | [pathwise sampling](../notebooks/gp_pathwise.ipynb), which gives you a function and not a map |
| A graph and not a map | the same rule, with a draw from [7.1](#gp-graph) |

(gp-matheron-end)=
## What to take away

The four forms are four ways to write down one Gaussian, and until now we picked one of them for the whole problem. Matheron's rule shows that we don't have to. A posterior sample is a prior sample plus a correction. The first needs a form that draws well, and the second one a form that solves well, and they only have to agree on the prior.

And why samples? Because the best guess is an average, and the average of many possible worlds is not one of them. If your question is about one place, then you will not notice. But if you ask for a route, a maximum or a count, ask each possible world, and then count the answers. The rule makes these worlds exactly as the prior describes them, and no better. In our 57 boxes the prior didn't know about channels, and so the counts were a bit off. So before you trust a count, test your question where you know the answer.

This closes Part I. In all of these chapters some structure made the exact answer cheap. In [Part II](#gp-approx) there is no such structure any more, and we have to decide what to give up.

::::{dropdown} Words and symbols on this page

:::{glossary}
Sill
: The shallowest place on the deepest route between two basins. Water from below it has to be lifted to get across.

Conditional simulation
: The name of geostatistics for drawing a random field that agrees with the data.

Pathwise conditioning
: The name of machine learning for the same thing: change the sample, and not its distribution.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $G$, $N$, $S$, $T$ | places on the map, readings, samples, places on the torus | — | — |
| $\vect{f}$, $m$ | depth of all places minus the mean, and the mean depth | $\mathbb{R}^{G}$, $\mathbb{R}$ | m |
| $\sigma$, $\ell$, $\sigma_\varepsilon$ | height of the relief, its reach, and the noise of a reading | $\mathbb{R}$ | m, km, m |
| $\vect{y}$, $\mat{H}$ | readings minus the mean, and the places that they belong to | $\mathbb{R}^{N}$, $\{0, 1\}^{N \times G}$ | m, — |
| $\mat{K}$, $\mat{K}_{*X}$, $\mat{A}$ | covariance of the map, of the map with the readings, and of the readings | $\mathbb{R}^{G \times G}$, $\mathbb{R}^{G \times N}$, $\mathbb{R}^{N \times N}$ | m² |
| $\gvect{\mu}$, $\gmat{\Sigma}$ | mean and covariance of the posterior | $\mathbb{R}^{G}$, $\mathbb{R}^{G \times G}$ | m, m² |
| $\vect{f}_0$, $\gvect{\varepsilon}_0$, $\vect{y}_0$ | a draw from the prior, its noise, and its pretend readings | $\mathbb{R}^{G}$, $\mathbb{R}^{N}$, $\mathbb{R}^{N}$ | m |
| $\vect{r}$ | the part of the draw that its readings don't explain | $\mathbb{R}^{G}$ | m |
| $\vect{w}$ | one weight for each reading | $\mathbb{R}^{N}$ | 1/m |
| $\mat{F}$, $\vect{s}$ | Fourier transform on the torus, and the variance of each wave | $\mathbb{C}^{T \times T}$, $\mathbb{R}^{T}$ | —, m² |
| $\gmat{\Lambda}$, $\gmat{\Lambda}_\text{post}$ | precision of the map, before and after the readings | $\mathbb{R}^{G \times G}$ | 1/m² |
| $h$ | the question: the depth of the sill | $\mathbb{R}^{G} \to \mathbb{R}$ | m |
::::
