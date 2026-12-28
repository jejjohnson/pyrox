---
title: "15.3 · Tied by physics: winds from weather balloons"
subtitle: "Gaussian processes · vectors of GPs"
short_title: "15.3 Tied by physics"
description: "Twice a day, some 70 balloons measure the wind over North America. What does it do between them? If we say that the wind is the turned slope of one hidden function, a seventh of the error goes away, and nothing has to be learned for it. If we say that this function is the height of the pressure surface, the heights help the winds and the winds help the heights."
label: "gp-winds"
date: "2026-12-28"
keywords: ["Gaussian processes", "vector fields", "divergence-free", "curl-free", "Helmholtz", "geostrophic balance", "radiosonde", "wind", "derivatives", "pyrox"]
abbreviations:
  GP: Gaussian process
  ICM: intrinsic coregionalisation model
---

+++ {"part": "abstract"}

In [15.2](#gp-mixed) we learned from data how several functions go together. Sometimes you don't have to learn this, because an equation tells you. A wind has two components, and if the air doesn't pile up anywhere, both are slopes of one hidden function. We put this into the covariance and try it on weather balloons. The wind at a hidden balloon gets better by 14 %, and it needs two thirds of the balloons for the same error. Then we give the hidden function a name: it's the height of the pressure surface, and the balloons measure this too. A mix as in 15.2 finds no connection between height and wind at all. The physics finds a strong one.

+++

(gp-winds-problem)=
## The problem

[Part IV's opening](#gp-many-physics) had an example of this already: ocean currents that are the slope of the sea level. There we used it in one direction and moved on. Now we look at the kernels that do it, at what else one can say about a vector field, and at what happens if we say the wrong thing.

### Running example: The wind over North America

Twice a day, at 0 and 12 UTC, weather services all over the world let balloons go at the same time. A balloon reports its height and the wind on its way up. We take them where the air pressure is 500 hPa, which is about 5.5 km above the sea [@durre2006]. If you have seen a weather map with a jet stream and large waves on it, it was probably from around there.

There are 93 stations in our box, and on a typical map 73 of them report. Between two of them there are easily 400 km of nothing. **How does the wind blow there?**

::::{figure}
:label: fig-gp-winds-map

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of North America with an arrow at each balloon station. The wind blows around a deep wave from the northwest to the southeast and back up along the Atlantic coast. Thin lines follow the arrows. At the hidden stations two arrows, the measured and the predicted wind, mostly point the same way"
}
:::

A winter storm, computed in your browser. Hide some balloons, and see what the others say about them. The four buttons below the map are the four models of this page.
::::

We take 0 UTC on every third day of January to March and of November to 22 December 2026, 48 maps. From half of them we learn the settings, and the other half judges.

:::{aside}
**The map.** We use a conformal map of the region (Lambert's), since slopes have to be slopes. In degrees of latitude and longitude they aren't: at 50° north, a degree to the east is only 71 km. The winds are turned to the axes of the map.
:::

:::{dropdown} Code: the balloons of 16 January 2026

One map, small enough to type it in. The numbers are from NOAA's radiosonde archive.

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from pyrox_gp import GPPrior
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
# 16 January 2026, 0 UTC, 500 hPa: degrees north and west, height [m], where the wind comes from [degrees], speed [m/s]
SOUNDINGS = """
50.7 127.4 5830 295 16; 53.5 114.1 5520 345 54; 43.8 66.1 5410 230 60; 46.1 76.1 5170 60 6; 50.2 66.2 5230 230 22; 53.3 60.4 5250 215 29; 51.4 90.2
5220 300 10; 54.0 101.1 5230 315 15; 53.9 122.8 5710 315 31; 50.2 119.3 5740 330 26; 49.4 82.4 5220 340 15; 24.6 81.8 5758 281 31; 25.8 80.4 5723 278
34; 30.5 81.7 5521 291 41; 32.9 80.0 5356 273 27; 27.7 82.4 5655 283 38; 33.4 84.6 5473 321 37; 33.2 86.8 5521 320 31; 30.3 89.8 5651 296 30; 32.3
90.1 5596 307 31; 30.1 93.2 5684 308 23; 32.5 93.8 5645 308 25; 32.8 97.3 5683 316 23; 25.9 97.4 5768 293 21; 27.8 97.5 5741 300 15; 29.4 100.9 5764
325 13; 31.9 102.2 5748 322 17; 32.2 111.0 5806 256 6; 32.8 117.1 5803 102 6; 34.8 76.9 5329 216 38; 36.1 79.9 5240 287 16; 37.2 80.4 5240 343 15;
36.2 86.5 5441 330 33; 34.8 92.3 5575 317 28; 35.2 97.4 5632 294 26; 35.2 101.7 5690 291 22; 31.9 106.7 5793 312 12; 35.0 106.6 5755 301 22; 35.2
111.8 5803 335 12; 36.0 115.2 5822 9 8; 34.8 120.6 5790 85 15; 39.0 77.5 5223 253 15; 39.4 83.8 5298 345 34; 37.2 93.4 5543 313 29; 37.8 100.0 5612
308 26; 39.1 95.6 5518 300 30; 39.1 108.5 5711 337 22; 39.6 119.8 5835 7 11; 37.7 122.2 5840 62 8; 40.9 72.9 5268 216 48; 40.5 80.2 5221 325 19; 42.9
78.7 5174 337 20; 41.3 96.4 5469 318 25; 40.8 112.0 5746 340 23; 40.9 115.7 5797 338 17; 42.4 122.9 5859 347 7; 42.7 83.5 5272 343 30; 44.9 84.7 5282
332 24; 44.8 93.6 5352 285 20; 45.5 98.4 5359 293 33; 44.0 103.1 5455 290 38; 43.1 108.5 5637 333 31; 43.6 116.2 5781 332 24; 44.9 123.0 5845 341 12;
46.9 68.0 5270 220 29; 48.6 93.4 5245 309 14; 48.2 106.6 5406 335 34; 47.9 124.6 5844 340 20; 43.9 70.3 5280 210 34; 41.6 90.6 5464 309 22; 40.2 89.3
5423 313 20; 28.5 80.5 5600 280 41
"""
lat, west, height, comes_from, speed = np.array([row.split() for row in SOUNDINGS.split(";")], float).T


def lambert(lat, lon):
    """A conformal map: places in 1000 km, its scale, and by how much north is turned."""
    n, F = 0.66508, 1.89286  # for the parallels 33 and 50 degrees north
    r = 6.371 * F * np.tan(np.pi / 4 - np.radians(lat) / 2) ** n
    r0, turn = 6.371 * F * np.tan(np.pi / 4 - np.radians(40) / 2) ** n, n * np.radians(lon + 97)
    return np.stack([r * np.sin(turn), r0 - r * np.cos(turn)], -1), n * r / (6.371 * np.cos(np.radians(lat))), turn


x, scale, turn = lambert(lat, -west)
angle = np.radians(comes_from) - turn
wind = np.stack([-speed * np.sin(angle), -speed * np.cos(angle)], -1)  # u and v along the axes of the map
order = np.random.default_rng(1).permutation(len(x))
old, new = order[:40], order[40:]  # 40 balloons to learn from, 32 to judge
print(f"{len(x)} balloons, the typical wind is {np.sqrt((wind**2).sum(1).mean()):.0f} m/s")
```
:::

(gp-winds-idea)=
## The idea

**ELI5: water on a hill, air around a hill.** Think of a map with height lines. If you let water go on it, it runs down, straight across the lines. A slope. But the large winds don't do this. The Earth turns under them, and so they run *along* the lines, with the hill on their right (in the northern hemisphere). A turned slope. In both cases you don't need two maps, one for each component of the arrow. One map of the hill is enough, and the arrows come for free.

:::{prf:algorithm} A vector field from one hidden function
:label: gp-winds-alg

**Input:** arrows at some places, maybe also readings of the hidden function itself.

1. Say which operator makes the arrows from the hidden function: the slope, the turned slope, or a sum of both ([Step 1](#gp-winds-step-1), [Step 2](#gp-winds-step-2)).
2. Apply this operator to both sides of the kernel of the hidden function. This is the kernel of the arrows.
3. If you also measure the hidden function, put its readings in the same matrix ([Step 3](#gp-winds-step-3)).
4. Do a normal GP regression, with two rows for each arrow.

**Output:** arrows everywhere that obey the equation exactly, with error bars, and the hidden function.
:::

(gp-winds-model)=
## The model

:::{prf:assumption} One hidden function
:label: gp-winds-a1
:enumerator: A1

$$
\psi \sim \mathcal{GP}(0, k), \qquad \vect{w}(\vect{x}) = \mat{R} \nabla \psi(\vect{x}), \qquad \mat{R} = \begin{pmatrix} 0 & -1 \\ 1 & 0 \end{pmatrix}
$$ (gp-winds-eq-hidden)

The wind $\vect{w} = (u, v)$ at the place $\vect{x}$ is the slope of $\psi$, turned by 90° to the left. In fluid dynamics $\psi$ is called the streamfunction.
:::

:::{prf:assumption} Smooth, but not too smooth
:label: gp-winds-a2
:enumerator: A2

$k$ is a Matérn-5/2 kernel. Its samples have two derivatives, so the wind has one.
:::

:::{prf:assumption} Noise
:label: gp-winds-a3
:enumerator: A3

$$
\vect{y}_n = \vect{w}(\vect{x}_n) + \vect{\varepsilon}_n, \qquad \vect{\varepsilon}_n \sim \mathcal{N}(\vect{0}, \sigma^2 \mat{I})
$$ (gp-winds-eq-noise)

This is the error of the balloon, and also everything that is smaller than the distance between the balloons.
:::

:::{prf:assumption} Balance
:label: gp-winds-a4
:enumerator: A4

$$
\vect{w}(\vect{x}) = \frac{g}{f} \, \mat{R} \nabla h(\vect{x}), \qquad f = 2 \Omega \sin \varphi
$$ (gp-winds-eq-balance)

The hidden function is the height $h$ of the 500 hPa surface. The factor is gravity over the Coriolis parameter at the latitude $\varphi$. We only need this from [Step 3](#gp-winds-step-3) on. (If $f$ were the same everywhere, this would be [A1](#gp-winds-a1) with $\psi = g h / f$. It isn't, so this wind has a small divergence.)
:::

All models also have a mean wind, the same for the whole map, with a wide prior of 30 m/s.

(gp-winds-step-1)=
### Step 1: The covariance of a slope

Uses [A1](#gp-winds-a1) and [A2](#gp-winds-a2).

From [3.2](#gp-linear) we know the rule: a linear operator on a GP gives a GP, and the operator goes on both sides of the kernel. For the plain slope $\nabla \psi$ this is a small matrix for each pair of places:

$$
\mathrm{Cov}\left[ \nabla \psi(\vect{x}), \nabla \psi(\vect{x}') \right] = \nabla_{\vect{x}} \nabla_{\vect{x}'}^\top k(\vect{x}, \vect{x}') =: \mat{H}(\vect{x}, \vect{x}')
$$ (gp-winds-eq-slope)

This is `CurlFree` in kernellib. The name says what such a field can't do: it can't go round in a circle, since on a hill you can't go up all the way and be back at the start.

For the turned slope, we turn on both sides:

$$
\mathrm{Cov}\left[ \vect{w}(\vect{x}), \vect{w}(\vect{x}') \right] = \mat{R} \, \mat{H}(\vect{x}, \vect{x}') \, \mat{R}^\top
$$ (gp-winds-eq-turned)

This is `DivergenceFree`. (It turns to the other side, but the two signs cancel.) What can't it do? Take the divergence:

$$
\nabla \cdot \vect{w} = -\frac{\partial^2 \psi}{\partial x_1 \partial x_2} + \frac{\partial^2 \psi}{\partial x_2 \partial x_1} = 0
$$ (gp-winds-eq-nodiv)

So nothing piles up. This is true for **every** sample and for every prediction, everywhere, and not only on a grid or on average.

It's easier to see what this means if there's only one reading:

::::{figure}
:label: fig-gp-winds-one

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "one",
  "alt": "Three fields of small arrows around one large arrow. With separate GPs all arrows are parallel to it and get shorter with the distance. For a slope, the arrows come out of a point behind it and run into a point in front of it. For a turned slope, there are two whirls, one on each side of the arrow"
}
:::

One measured arrow, and the most likely wind around it. Turn it.
::::

- **Separate GPs** for $u$ and $v$ know that the wind is similar nearby, and that's all.
- **The turned slope** gives two whirls, one on each side. The air that goes through the middle has to come back somewhere. This is a jet stream between a low and a high.
- **The slope** gives a source behind the arrow and a sink in front of it. This is how heat flows, or water in the ground.

Same kernel $k$, same reading, and three different worlds.

(gp-winds-step-2)=
### Step 2: Which one is it?

Uses [A1](#gp-winds-a1) to [A3](#gp-winds-a3).

Nobody has to believe us that wind is a turned slope. We can ask. Helmholtz has shown that any reasonable field is a sum of both, so let's give each its own hidden function and learn how much of each there is [@berlinghieri2023]:

$$
\vect{w} = \nabla \phi + \mat{R} \nabla \psi, \qquad \phi \perp \psi
$$ (gp-winds-eq-helmholtz)

This is `Helmholtz(potential, stream)`. Fitted on 24 maps:

| Model | log evidence, against separate GPs | What was learned |
|---|--:|---|
| $u$ and $v$ apart | 0 | |
| a slope | −1,999 | takes most of the wind for noise (9.8 m/s) |
| a turned slope | +480 | size 9.1 m/s, length 1,700 km, noise 3.0 m/s |
| both | +505 | turned 9.0 m/s, plain **0.9** m/s, noise 2.7 m/s |

So the wind at this height is a turned slope, and the plain one has only about one percent of the variance. That's a famous fact of meteorology, and the GP finds it from arrows alone. The small part isn't nothing. Where the air spreads out up here, it rises from below, and this is where the rain is.

:::{admonition} It's not always so
:class: tip dropdown

Near the ground, friction makes the wind blow into the low, and the plain part gets larger. In the ocean, large eddies are turned slopes, while in small fronts and in upwelling the water does come together. If you don't know, take `Helmholtz` and look at the two sizes. It costs you two more settings.
:::

:::{dropdown} Code: three kernels for a wind

A `GPPrior` takes any kernel, also one from kernellib. `vector_inputs` makes two rows of each place, one for $u$ and one for $v$.

```python
mean = wind[old].mean(0)
X, y = kl.vector_inputs(jnp.asarray(x[old])), jnp.asarray((wind[old] - mean).ravel())  # a row [place, 0 or 1] for each number


class Apart(kl.AbstractPointwiseKernel):
    """u and v know nothing about each other."""

    kernel: kl.AbstractKernel

    def pairwise(self, a, b):
        return self.kernel.pairwise(a[:-1], b[:-1]) * (a[-1] == b[-1])


def prior(kind, s):
    length, size, noise = jnp.exp(s)
    hidden = kl.Matern(nu=2.5, lengthscale=length, variance=size**2 if kind is Apart else (size * length) ** 2)
    return GPPrior(kind(hidden), X), noise**2


for name, kind in {"u and v apart": Apart, "a slope": kl.CurlFree, "a turned slope": kl.DivergenceFree}.items():

    def loss(s, kind=kind):
        gp, noise = prior(kind, s)
        return -gp.log_marginal(y, noise)

    best = minimize(jax.jit(jax.value_and_grad(loss)), np.log([1.0, 12.0, 3.0]), jac=True, method="L-BFGS-B").x
    gp, noise = prior(kind, best)
    guess = mean + np.asarray(gp.condition(y, noise).predict_mean(kl.vector_inputs(jnp.asarray(x[new])))).reshape(-1, 2)
    print(f"{name}: evidence {-loss(best):.0f}, a hidden wind is wrong by {np.sqrt(((guess - wind[new]) ** 2).sum(1).mean()):.1f} m/s")
```
:::

(gp-winds-step-3)=
### Step 3: The hidden function has a name

Uses [A4](#gp-winds-a4).

So far $\psi$ was only a trick. But balloons also report the height $h$ of the pressure surface, and for large winds the push from high to low is balanced by the turning of the Earth:

$$
u = -\frac{g}{f} \frac{\partial h}{\partial x_2}, \qquad v = \frac{g}{f} \frac{\partial h}{\partial x_1}
$$ (gp-winds-eq-geostrophic)

This is the same structure, with a factor that we know. **So a wind reading is a reading of the slope of $h$**, and all three quantities go into one matrix. For example, between a height and the wind next to it:

$$
\mathrm{Cov}\left[ h(\vect{x}), v(\vect{x}') \right] = \frac{g}{f} \frac{\partial}{\partial x_1'} k(\vect{x}, \vect{x}')
$$ (gp-winds-eq-cross)

::::{figure}
:label: fig-gp-winds-blocks

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "blocks",
  "alt": "Nine small maps, for a reading of the height, of u or of v in the middle, and what it says about each of the three around it. Between height and wind the maps are blue on one side, red on the other one and white in the middle. For a learned mix these maps are white everywhere"
}
:::

A reading in the middle (one row for each kind), and its correlation with the three quantities around it. Now switch to the mix that we learned as in 15.2.
::::

**Look at the middle of the maps between height and wind: they're white.** At the same place, the height says nothing about the wind. This makes sense: if I tell you that you stand at 1,500 m, do you know which way the slope goes? What counts is whether it's higher *next* to you.

And this is why a mix can't find it. In an ICM, the covariance between two outputs is a number times $k$, so it's largest at the same place and has the same sign on both sides. The best number for the shape in our figure is zero, and that's what it learned: 0.02 for $u$ and 0.09 for $v$. The heights are there, the connection is strong, and the model can't see it. **More data would not help.** It isn't in the family.

:::{admonition} Weather forecasts have done this for a long time
:class: note dropdown

The same matrix, with the height, both winds and the geostrophic balance, was the heart of the "optimal interpolation" that made the first guess of the weather for forecast models in the 1980s [@lorenc1981]. Today's systems let the forecast model find such covariances, but the idea is still there.
:::

The balance isn't exact, so we give the wind a small rest that the height can't explain. It is a `Helmholtz` field with its own settings, and it learns 1.9 m/s for the turned part and 1.3 m/s for the plain one.

:::{dropdown} Code: heights and winds in one matrix

`DerivativeIndexed` is the covariance of a function and its own slopes. We divide each wind by $g/f$, so it's a reading of a slope. There's no rest here, to keep it short.

```python
push = 9.80665 / (2 * 7.2921e-5 * np.sin(np.radians(lat))) * scale * 1e-6  # m/s for a slope of 1 m in 1000 km
R = kl.derivative_inputs(jnp.asarray(x))  # all heights, then all slopes to the east, then all slopes to the north
readings = np.r_[height - 5500, wind[:, 1] / push, -wind[:, 0] / push]  # a wind is a reading of a slope
per_wind = np.r_[np.ones(72), 1 / push, 1 / push]  # and its noise too
is_height, station = np.arange(216) < 72, np.tile(np.arange(72), 3)
plane = jnp.concatenate([jnp.c_[jnp.ones(72), x], jnp.tile(jnp.array([0.0, 1, 0]), (72, 1)), jnp.tile(jnp.array([0.0, 0, 1]), (72, 1))]) * jnp.array([300.0, 200, 200])


# a height with a constant slope and a Matérn GP, and its own slopes; the settings are about those of the report, from 24 maps
hidden = kl.Matern(nu=2.5, lengthscale=1.7, variance=160.0**2)
K = np.asarray(kl.DerivativeIndexed(hidden)(R, R) + plane @ plane.T)
noise = np.where(is_height, 7.0, 4.0 * per_wind) ** 2
used = np.isin(station, old)
for name, given in {"heights": used & is_height, "winds and one height": used & (~is_height | (station == old[0])), "both": used}.items():
    guess = K[:, given] @ np.linalg.solve(K[given][:, given] + np.diag(noise[given]), readings[given])
    off = (guess - readings).reshape(3, 72)[:, new] * [np.ones(32), push[new], push[new]]
    print(f"from {name}: a hidden height is wrong by {np.sqrt((off[0] ** 2).mean()):.0f} m, a hidden wind by {np.sqrt((off[1:] ** 2).sum(0).mean()):.1f} m/s")
```

This is only one storm. The table below has the average over 24 maps.
:::

(gp-winds-test)=
## Does it hold?

We hide a fifth of the stations, predict them from the others, and do this five times for each of the 24 maps that were not used for the settings. The typical wind is 24 m/s.

::::{figure}
:label: fig-gp-winds-few

:::{anywidget} figures/winds.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "The error of a hidden wind against the number of balloons. Separate GPs fall from 13.0 metres per second with 10 balloons to 7.8 with 59. The turned slope is always below, from 11.5 to 6.7, and with the heights from 11.0 to 6.3. The plain slope stays at 15 to 17"
}
:::

The typical length of the error arrow. The physics is worth about a third of the balloons.
::::

**With 40 balloons, the turned slope is as good (7.6 m/s) as separate GPs with 59 (7.8 m/s).** And if you take the wrong operator, no number of balloons saves you.

Now with the heights. What do we know about a wind, or a height, from which readings?

| Hidden | Read | Physics | Learned mix |
|---|---|--:|--:|
| wind | winds elsewhere | 6.8 m/s | 7.9 m/s |
| wind | heights elsewhere | **8.2 m/s** | 24.2 m/s |
| wind | both elsewhere | 6.3 m/s | 7.9 m/s |
| height | heights elsewhere | 18.2 m | 18.3 m |
| height | both elsewhere | **13.9 m** | 18.2 m |
| all heights | all winds, and one height | 28 m | 197 m |

- **Heights alone give the wind to 8 m/s**, without a single wind reading. This is how people made wind maps before there were many wind readings.
- **Winds help the heights more than heights help the winds.** A height is a sum over many slopes, and a wind reading is exactly a slope.
- **From the winds alone you get the heights only up to a constant.** One height fixes it.
- **$f$ matters.** With one $f$ for the whole map, the heights from winds are wrong by 39 m and not by 28 m. From Florida to Hudson Bay it doubles.
- **The error bars are fine.** In all rows with the physics, the 90 % ranges hold in 90 to 92 % of the cases.

But an average isn't a promise. Take 17 March in the first figure, with 40 balloons: separate GPs are wrong by 11.6 m/s, and the turned slope by 11.8. Our guess is that this wave is too narrow and too strong for 40 balloons, and then no kernel can help.

(gp-winds-cost)=
## What it costs

For $N$ balloons, with two rows for each wind:

| What | Work | Here |
|---|---|--:|
| $u$ and $v$ apart | $\mathcal{O}(N^3)$ | 59 rows |
| one hidden function | $\mathcal{O}((2N)^3)$ | 118 rows |
| with heights | $\mathcal{O}((3N)^3)$ | 177 rows |
| fit the settings on 24 maps, three starts each | — | 2 to 5 s for winds, 12 to 37 s with heights |

So we pay a factor of 8, since the two components don't fall apart any more. For 60 balloons nobody cares. For a million wind vectors from a satellite, `DivergenceFreeFeatures` in kernellib is the low-rank version. Its waves are free of divergence one by one, so the equation still holds exactly.

(gp-winds-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-winds-a1), a turned slope | near the ground, in a front, in a thunderstorm | large noise, short lengths | `Helmholtz` |
| [A1](#gp-winds-a1) on a flat map | the region is as large as a continent or more | errors at the edges | a conformal map as here, or a kernel on the sphere |
| [A2](#gp-winds-a2) | $k$ is a Matérn-1/2 | kernellib refuses: its samples have no slope | Matérn-3/2 or smoother |
| [A4](#gp-winds-a4), balance | the air goes around a tight bend, or near the equator, where $f = 0$ | the height wants a wind that is too strong around a low | a larger rest, or a balance with the curvature |

(gp-winds-which)=
## Which one to use

| Your vectors are | Take |
|---|---|
| large winds or currents, away from the ground and the equator | `DivergenceFree` |
| the flow of heat or of water in the ground, a force from a potential | `CurlFree` |
| something of both, or you don't know | `Helmholtz` |
| slopes of something that you measure as well | `DerivativeIndexed`, all readings in one matrix |
| related, but by no equation that you know | a learned mix, [15.2](#gp-mixed) |

If you remember one thing: **an equation can tie two quantities that have no correlation at the same place.** You don't find this with a learned matrix, and with the equation it costs you nothing.

(gp-winds-chapter)=
## Chapter 15 on one page

| | Many functions that are … | Shared | Read this if | In our example |
|---|---|---|---|---|
| [15.1](#gp-batch) | side by side | at most the settings | you have thousands of small, separate problems | fields in Kansas |
| [15.2](#gp-mixed) | mixed | a few hidden functions, the matrix is learned | one is cheap or complete, and its relative isn't | two simulators of a storm surge |
| 15.3 | tied by physics | one hidden function, the operator is known | you can write down the equation | balloons over North America |

All three are still Gaussian, because all ties are linear. In [chapter 16](#gp-layers) they won't be.

(gp-winds-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$ | a place on the map | $\mathbb{R}^{2}$ | 1000 km |
| $\vect{w} = (u, v)$ | wind to the right and upwards on the map | $\mathbb{R}^{2}$ | m/s |
| $\vect{y}_n$, $\vect{\varepsilon}_n$ | what a balloon says, and its noise | $\mathbb{R}^{2}$ | m/s |
| $\psi$, $\phi$ | hidden functions: streamfunction and potential | $\mathbb{R}$ | 10⁶ m²/s |
| $h$ | height of the 500 hPa surface | $\mathbb{R}$ | m |
| $k$ | kernel of the hidden function | $\mathbb{R}$ | its unit squared |
| $\mat{H}$ | covariance of two slopes | $\mathbb{R}^{2 \times 2}$ | (m/s)² |
| $\mat{R}$ | turn by 90° to the left | $\mathbb{R}^{2 \times 2}$ | — |
| $g$, $f$ | gravity, Coriolis parameter | $\mathbb{R}$ | m/s², 1/s |
| $\Omega$, $\varphi$ | rotation of the Earth, latitude | $\mathbb{R}$ | 1/s, ° |
| $\sigma$ | noise of a wind component | $\mathbb{R}_{>0}$ | m/s |
| $N$ | balloons | 59 | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/gp-balloon-winds/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-balloon-winds).
