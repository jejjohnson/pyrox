---
title: "3.2 · Linear observations"
subtitle: "Gaussian processes · what if you never measure the function itself?"
short_title: "3.2 Linear observations"
description: "A satellite pixel is an average, the edge of the ice is a known value and a front is a slope: how one rule puts all three into the same Gaussian process."
label: "gp-linear"
date: "2026-12-24"
keywords: ["Gaussian processes", "linear operators", "footprint", "boundary conditions", "derivatives", "sea surface temperature", "pyrox"]
---

+++ {"part": "abstract"}

You almost never measure a function at a point. A satellite pixel is an average over 50 km, the edge of the sea ice tells you a temperature that nobody measured, and what you want in the end may be a slope. All three are linear in the function, and for a Gaussian process this is all that matters. One rule covers them, and the solve stays the one from [the introduction](#gp-start-step-3).

+++

(gp-linear-problem)=
## The problem

In [the exact solve](../notebooks/03_moment/00_dense_solve.ipynb) every reading was the function at one place, plus noise. This is what most tutorials assume, and it is what most instruments don't do.

### Running example: Warm water next to the ice

In March, the sea ice off Labrador reaches its southern edge. A few hundred kilometres further out there is water that comes from the Gulf Stream, so the temperature climbs from freezing to almost nine degrees, in one or several sharp fronts. Fishermen, weather models and the ice itself care about where these fronts are.

It is also one of the cloudiest places on Earth. An infrared satellite sees the temperature in fine detail, but not through clouds. A microwave satellite sees through the clouds, but at a wavelength of a few centimetres even a large antenna cannot focus well, so each pixel is a blurred average over about 50 km. And close to the ice, even a corner of ice in the pixel spoils it, so these pixels are thrown away. This leaves us with a blurred picture that stops short of the ice. We take 21 March 2024, the day of that month on which the infrared saw the most of this sea.

::::{figure}
:label: fig-gp-linear-start

:::{anywidget} figures/linear.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "A map of the sea off Labrador. Ice on the left with its edge marked by dots, a band without pixels next to it, and 826 microwave pixels from cold blue in the west to warm orange in the east"
}
:::

The microwave pixels of 21 March 2024. Switch to see how large they really are, and what the infrared satellites saw through the holes in the clouds. The infrared stays hidden from every model.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Microwave pixels | $N$ | 826 | — |
| Width of a pixel, where the antenna has half its strength | | about 50 | km |
| Points along the edge of the ice, one every 60 km | $M$ | 19 | — |
| Gap between the ice and the nearest pixel | | 41 | km |
| Infrared readings, hidden, to check the answer | | 4,833 | — |

:::{admonition} Where the data come from
:class: dropdown

Everything is from Copernicus Marine and needs no account. The pixels are from one radiometer (AMSR2, whose footprint at 6.9 GHz is 35 by 62 km) and the infrared is from several satellites, both in Ifremer's daily files of one sensor type each. They are adjusted to a common reference at large scales, so what we compare is the detail and not the average. The ice is OSI SAF's daily map, and its edge is the line of 15 % of ice. The scripts, the fits and the figures are in [GeoBench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-linear-observations).
:::

So there are three things here which are not "the temperature at a place":

| What we have or want | What it really is |
|:--|:--|
| a microwave pixel | an **average** of the temperature over 50 km |
| the edge of the ice | a **known value**: water that touches ice is at its freezing point |
| the strength of a front | a **slope** of the temperature |

(gp-linear-idea)=
## The idea

**ELI5: the shopping bill.** You buy apples and bread, and you only keep the total: 7 euros. Nobody told you the price of the apples, but the total does say something about it. If bread is usually 3 euros, the apples were probably about 4. And if you find out later that the bread was 4, you change your mind about the apples right away. A total is not a worse kind of reading. It is a reading of **several things at once**, and it can be used as long as you know what was added up.

A pixel is such a total, with thousands of places on the bill. A slope is one as well: the price here minus the price next door.

:::{prf:algorithm} How to use a reading that is not at a point
:label: gp-linear-alg

**Input:** a kernel, the readings, and for each reading how it looks at the function.

1. Write every reading as a linear map of the function ([Step 1](#gp-linear-step-1)).
2. Apply that map to the kernel, once for each side: an average ([Step 2](#gp-linear-step-2)), a known value ([Step 3](#gp-linear-step-3)) or a slope ([Step 4](#gp-linear-step-4)).
3. Do the same for what you want to predict.
4. Condition as always ([Step 5](#gp-linear-step-5)).

**Output:** the function, or any linear map of it, with error bars.
:::

(gp-linear-model)=
## The model

:::{prf:assumption} One stationary temperature
:label: gp-linear-a1
:enumerator: A1

Let's assume that the temperature of the sea surface on this day is a {term}`Gaussian process <Gaussian process>` over places $\vect{s} \in \mathbb{R}^{2}$, in km:

$$
f \sim \mathcal{GP}(\mu, k)
$$

$$
k(\vect{s}, \vect{s}') = \sigma^2 \left( 1 + \frac{\sqrt{5} d}{\ell} + \frac{5 d^2}{3 \ell^2} \right) \exp\left( -\frac{\sqrt{5} d}{\ell} \right)
$$ (gp-linear-eq-kernel)

where $d = \Vert \vect{s} - \vect{s}' \Vert_2$ is the distance, $\sigma$ the size and $\ell$ the width. This is a Matérn-5/2, which is smooth enough to have a slope.
:::

:::{aside}
**A1 breaks** at the front, where the water changes much faster than on either side.
:::

:::{prf:assumption} Each reading is a known linear map, plus noise
:label: gp-linear-a2
:enumerator: A2

$$
y_n = \mathcal{L}_n[f] + \varepsilon_n
$$ (gp-linear-eq-reading)

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_n^2)
$$

where $\mathcal{L}_n$ takes a whole function and returns one number. {term}`Linear <Linear functional>` means that $\mathcal{L}_n[a f + b g] = a \mathcal{L}_n[f] + b \mathcal{L}_n[g]$ for two functions $f$, $g$ and two numbers $a$, $b$. The errors are independent, and each reading may have its own size $\sigma_n$.
:::

:::{aside}
**A2 breaks** for pixels that overlap or were put on a finer grid, since neighbours then share a part of their error. This happens to us [below](#gp-linear-shared).
:::

(gp-linear-step-1)=
### Step 1: Everything linear stays Gaussian

Uses [A1](#gp-linear-a1) and [A2](#gp-linear-a2).

Let's start with the simplest case: a reading that adds up the function at a few places $\vect{p}_1, \dots, \vect{p}_J$ with known weights $w_j$. Then

$$
\mathcal{L}[f] = \sum_{j=1}^{J} w_j f(\vect{p}_j)
$$ (gp-linear-eq-sum)

The values $f(\vect{p}_j)$ are jointly Gaussian, and a weighted sum of Gaussian numbers is Gaussian. So we only need its mean and its covariances. The covariance of two sums is the sum over all pairs, so we will have:

$$
\mathrm{Cov}\left[ \mathcal{L}[f], f(\vect{s}') \right] = \sum_{j=1}^{J} w_j k(\vect{p}_j, \vect{s}')
$$

$$
\mathrm{Cov}\left[ \mathcal{L}[f], \mathcal{L}'[f] \right] = \sum_{i=1}^{J} \sum_{j=1}^{J} w_i w_j' k(\vect{p}_i, \vect{p}_j')
$$ (gp-linear-eq-pairs)

Look at what happened: the first line is the map applied to $k$ as a function of its first argument, and the second line applies the other map to the second argument as well. An integral is a limit of such sums and so is a derivative, so the same holds for them. (The limit has to exist, which will matter in [Step 4](#gp-linear-step-4).)

:::{important} The one rule of this page
$$
\mathrm{Cov}\left[ \mathcal{L}[f], f(\vect{s}') \right] = \mathcal{L}_{\vect{s}} k(\vect{s}, \vect{s}')
$$

$$
\mathrm{Cov}\left[ \mathcal{L}[f], \mathcal{L}'[f] \right] = \mathcal{L}_{\vect{s}} \mathcal{L}'_{\vect{s}'} k(\vect{s}, \vect{s}')
$$ (gp-linear-eq-rule)

To observe a linear map of $f$, apply it to the kernel, once for each side. The small letter says on which argument it works.
:::

The mean follows in the same way, $\mathbb{E}[\mathcal{L}[f]] = \mathcal{L}[\mu]$. This is old knowledge: in geostatistics it is the change of support problem [@gotway2002], and in machine learning Särkkä wrote it down for general operators [@sarkka2011].

| The reading | $\mathcal{L}[f]$ | Covariance with $f(\vect{s}')$ | Step |
|:--|:--|:--|:--|
| a point | $f(\vect{s}_n)$ | $k(\vect{s}_n, \vect{s}')$ | [the introduction](#gp-start-step-1) |
| an average | $\int w(\vect{s} - \vect{s}_n) f(\vect{s}) \mathrm{d}\vect{s}$ | $\int w(\vect{s} - \vect{s}_n) k(\vect{s}, \vect{s}') \mathrm{d}\vect{s}$ | [2](#gp-linear-step-2) |
| a known value | $f(\vect{b}_m)$, with almost no noise | $k(\vect{b}_m, \vect{s}')$ | [3](#gp-linear-step-3) |
| a slope | $\partial f / \partial s_i$ at $\vect{s}_n$ | $\partial k(\vect{s}_n, \vect{s}') / \partial s_i$ | [4](#gp-linear-step-4) |

::::{figure}
:label: fig-gp-linear-matrix

:::{anywidget} figures/linear.mjs
:css: figures/start.css

{
  "figure": "matrix",
  "alt": "A matrix of four by four blocks for value, pixel, edge and slope. The blocks between pixels are the widest bands, and the blocks with a slope change sign across their diagonal"
}
:::

The correlations between four kinds of readings at the same 14 places on a line, 25 km apart, for a sea of width 73 km. Tap a block to see which map was applied to which side.
::::

(gp-linear-step-2)=
### Step 2: A pixel is an average

Uses [A2](#gp-linear-a2) and one more assumption.

:::{prf:assumption} A round antenna with a known width
:label: gp-linear-a3
:enumerator: A3

The {term}`footprint <Footprint>` of a pixel is a Gaussian bump that adds up to one:

$$
w(\vect{r}) = \frac{1}{2 \pi b^2} \exp\left( -\frac{\Vert \vect{r} \Vert_2^2}{2 b^2} \right)
$$ (gp-linear-eq-beam)

where $\vect{r} \in \mathbb{R}^{2}$ is the offset from the centre of the pixel and $b$ the width of the beam, in km.
:::

:::{aside}
**A3 breaks** a little for every real antenna: its footprint is an ellipse that turns along the scan. Only the weights change then, not the method.
:::

Instruments are described by the full width at half of the strength, which is $2 \sqrt{2 \ln 2} b = 2.35 b$. So a pixel of 50 km has $b = 21.2$ km.

What does such an average do to the sea? A wave of length $L$ keeps the fraction $\exp(-2 \pi^2 b^2 / L^2)$ of its height. For our pixel this is 80 % at 200 km, 41 % at 100 km and only 3 % at 50 km. A sharp front loses the most. If the water jumps by 6 °C, the blurred picture can never be steeper than $6 / (b \sqrt{2 \pi}) = 0.11$ °C per km, no matter how sharp the real one is.

::::{figure}
:label: fig-gp-linear-beam

:::{anywidget} figures/linear.mjs
:css: figures/start.css

{
  "figure": "beam",
  "alt": "Three plots under a slider for the width of a pixel: a sharp front and its blurred version, the covariance of points and pixels against the distance, and how well the blurred infrared matches the pixels, best near 50 km"
}
:::

Drag the width of a pixel from 0 to 100 km. **Top:** a front, and what is left of it. **Middle:** the covariances get lower and flatter. **Bottom:** we blurred the hidden infrared with every width and compared it with the pixels. It looks most like them at 50 km on our day, and at 40 to 50 km on seven other days, so the footprint is right.
::::

Now we need the two integrals of [the rule](#gp-linear-eq-rule). For one kernel we can do them by hand. If $k$ is Gaussian too, $k = \sigma^2 \exp(-d^2 / 2 \ell^2)$, then we have to blur a Gaussian with a Gaussian, which adds their squared widths:

$$
\mathrm{Cov}\left[ \mathcal{L}_n[f], f(\vect{s}') \right] = \sigma^2 \frac{\ell^2}{\ell^2 + b^2} \exp\left( -\frac{d^2}{2 (\ell^2 + b^2)} \right)
$$

$$
\mathrm{Cov}\left[ \mathcal{L}_n[f], \mathcal{L}_m[f] \right] = \sigma^2 \frac{\ell^2}{\ell^2 + 2 b^2} \exp\left( -\frac{d^2}{2 (\ell^2 + 2 b^2)} \right)
$$ (gp-linear-eq-blur)

One pixel adds $b^2$ and two pixels add $2 b^2$. So pixels vary **less** than points, and they stay similar over **longer** distances. We can check what this means at $d = 0$:

| Width of the sea, $\ell$ | Spread of a pixel, relative to a point | Correlation of a pixel with its own centre |
|--:|--:|--:|
| 50 km | 0.86 | 0.99 |
| 20 km | 0.55 | 0.85 |

For slow water the pixel is nearly a point, and nobody would notice the difference. For a sea with features of 20 km the pixel has lost almost half of the spread. If we treat it as a point anyway, the model has to explain a sea that looks smooth, and the easiest way to do so is a width $\ell$ that is too long. And then it is too sure of the detail.

For our Matérn there is no formula this short, so we go back to [the sum](#gp-linear-eq-sum). We put $J = 25$ places in every pixel, five along each side, with the weights of a {term}`Gauss-Hermite rule <Gauss-Hermite rule>`. At $\ell = 50$ km the spread of a pixel is then right to 0.1 %. At 20 km it is 2 % off, and then you need more places. This works for every kernel and every shape of the antenna.

:::{tip} A cheaper way, for a round antenna
If the footprint is round and the kernel only depends on the distance, then so do both integrals. So we can compute them once for a row of distances, and read all pairs off a smooth curve through these values. This is what we did for the fits on this page: 826 pixels then cost the same as 826 points. And two pixels are one blur of width $\sqrt{2} b$, because the squared widths add for every kernel, not only for the Gaussian one.
:::

:::{dropdown} Code: a kernel for pixels, edges and slopes

All kinds of readings fit in one table: $J$ places for each reading, what we look at there (−1 for the value, 0 or 1 for the slope to the east or north), and the weights. A point is a pixel with all of its weight on one place.

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np

jax.config.update("jax_enable_x64", True)
BEAM = 50.0 / 2.3548  # b, km


# user
# J = 25 offsets and weights of a round beam: ∫ w(r) g(r) dr ≈ Σ_j w_j g(r_j)
# → (J, 2), (J,)
def beam_nodes(b: float, per_side: int = 5):
    x, w = np.polynomial.hermite_e.hermegauss(per_side)
    w = w / w.sum()
    r = b * np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)
    return jnp.asarray(r), jnp.asarray(np.outer(w, w).ravel())


# user
# N pixels as rows [place, −1] and weights
# (N, 2) → (N, J, 3), (N, J)
def pixels(centres, b=BEAM):
    r, w = beam_nodes(b)
    places = centres[:, None, :] + r
    kind = -jnp.ones((*places.shape[:2], 1))
    return jnp.concatenate([places, kind], axis=-1), jnp.tile(w, (len(centres), 1))


# user
# N values (kind −1) or slopes (kind 0 or 1) at a place: one row, weight 1
# (N, 2) → (N, 1, 3), (N, 1)
def at_places(places, kind=-1):
    row = jnp.concatenate([places, jnp.full((len(places), 1), float(kind))], axis=-1)
    return row[:, None, :], jnp.ones((len(places), 1))


# user
# Cov[ℒ_n f, ℒ′_m f] = Σ_i Σ_j w_ni w′_mj k_∂(p_ni, p′_mj), 50 rows at a time
# (N, J, 3), (M, I, 3) → (N, M)
def covariance(kernel, a, b):
    rows_b, w_b = b

    def one(reading):
        rows, w = reading
        # today (kernellib)
        # k_∂ knows the values and the slopes
        K = kernel(rows, rows_b.reshape(-1, 3)).reshape(len(w), *w_b.shape)
        return jnp.einsum("i,imj,mj->m", w, K, w_b)

    return jax.lax.map(one, a, batch_size=50)


# today (kernellib)
# k_{5/2}, and all of its slopes
def sea(size, width):
    return kl.DerivativeIndexed(kl.Matern(nu=2.5, variance=size**2, lengthscale=width))
```

The rows are done 50 at a time to save memory ([the cost](#gp-linear-cost)).
:::

(gp-linear-step-3)=
### Step 3: The edge of the ice is a reading that nobody took

Uses one more assumption.

:::{prf:assumption} Water at the ice is at its freezing point
:label: gp-linear-a4
:enumerator: A4

At $M$ places $\vect{b}_1, \dots, \vect{b}_M$ along the edge of the ice,

$$
f(\vect{b}_m) = T_\text{freeze}
$$ (gp-linear-eq-edge)

with $T_\text{freeze} = -1.8$ °C.
:::

:::{aside}
**A4 breaks** where warm water has just been blown under the ice and is still melting it.
:::

This is a {term}`boundary condition <Boundary condition>`. In a numerical model you would build it into the solver. Here it is just more data: $M$ readings of the value −1.8 °C. What is special about them is the noise, which is almost zero. Let's see what one of them does to the variance around it, at a distance $d$ from the edge:

$$
v(d) = \sigma^2 - \frac{k(d)^2}{\sigma^2 + \sigma_\text{edge}^2}
$$ (gp-linear-eq-pinch)

With $\sigma_\text{edge} = 0$ this is zero at the edge, since $k(0) = \sigma^2$, and it grows back to $\sigma^2$ within one or two widths $\ell$. So the edge pins the map down exactly where the pixels are missing.

How large should $\sigma_\text{edge}$ be? Zero is tempting, but it is not honest and it is also bad for the numbers. The freezing point of sea water depends on its salt, by about 0.06 °C for each g/kg, and we don't know the salt better than that. So $\sigma_\text{edge} = 0.06$ °C is what the salt leaves open. It also keeps the matrix healthy. Without noise, two edge points that are close together are nearly the same reading twice, and the Cholesky factor can fail. Therefore we also don't need many of them: about one every $\ell / 2$ is enough, because the kernel fills in the rest.

This is the physics, but look at what A4 really says: the water is at its freezing point **at our line**, which is a contour of a map of the ice with cells of 25 km. We can ask the infrared of the other days how warm the water is within 12 km of that line. Half of the readings are above −1.0 °C, and one in ten is above 2.8 °C. So for our data, $\sigma_\text{edge} \approx 1.3$ °C is more honest, and we will try both.

::::{figure}
:label: fig-gp-linear-edge

:::{anywidget} figures/linear.mjs
:css: figures/start.css

{
  "figure": "edge",
  "alt": "Temperature against the distance from the ice, with an error band. Without the edge the band is wide next to the ice, and with the edge it closes"
}
:::

A line from the ice into the warm water, 700 km long, with the last model of [the results](#gp-linear-result). The slider sets how sure we are of the −1.8 °C. Being too sure is worse than not using the edge at all.
::::

:::{admonition} Other kinds of boundaries
:class: tip dropdown

**A wall.** If no heat flows through a coast, then the slope across it is zero. This is a condition on a slope, so it is a reading of the value 0 with the map of [Step 4](#gp-linear-step-4), in the direction that points away from the coast.

**Everywhere on the boundary, exactly.** A finite number of points leaves the map free to move a little between them. For simple shapes you can build a kernel that is zero on the whole boundary from the start, for example by subtracting a mirror image of the sea behind a straight edge. This is exact, but it is a different prior, and you need a new one for every shape. There is a good survey of these [@swiler2020].

**Limits.** "The sea is never colder than −1.8 °C" is not a linear map, and the answer is not Gaussian any more. It belongs to [14.4](#gp-gaps).
:::

(gp-linear-step-4)=
### Step 4: A front is a slope

Uses [A1](#gp-linear-a1).

So far we changed what goes **in**. The rule doesn't care, so we can use it for what comes **out** as well. The strength of a front is how fast the temperature changes, and a slope is the limit of a difference between two places. [The rule](#gp-linear-eq-rule) gives

$$
\mathrm{Cov}\left[ \frac{\partial f}{\partial s_i}, f(\vect{s}') \right] = \frac{\partial k(\vect{s}, \vect{s}')}{\partial s_i}
$$

$$
\mathrm{Cov}\left[ \frac{\partial f}{\partial s_i}, \frac{\partial f}{\partial s_j'} \right] = \frac{\partial^2 k(\vect{s}, \vect{s}')}{\partial s_i \partial s_j'}
$$ (gp-linear-eq-slope)

Here the limit has to exist, and this depends on the kernel. For our Matérn-5/2, one component of the slope has the spread $\sqrt{5/3} \sigma / \ell$. For the rough Matérn-1/2, this would be infinite: its draws have a corner at every place and no slope anywhere. An average never has this problem, because it only makes things smoother.

::::{figure}
:label: fig-gp-linear-slope

:::{anywidget} figures/linear.mjs
:css: figures/start.css

{
  "figure": "slope",
  "alt": "Above, the temperature along a line with its error band. Below, its slope towards the east with an error band and the slopes of the infrared as dots"
}
:::

The temperature along the same line and its slope towards the east, both with two error bars. Switch between the models. With the averages the slopes get steeper, but they also start to swing where the infrared does not.
::::

There is one trap. Both components of the slope are Gaussian, but the **strength** of the front is the length of the vector, $\Vert \nabla f \Vert_2$, and a length is not linear. So its average is not the length of the average slope: where we know nothing, the average slope is zero, although the sea surely has some slope. To get the strength with an error bar, draw slopes from the posterior and take the length of each draw.

Slopes can also be readings. This is how a drifting buoy, which feels the slope of the sea, corrects a map of its height. We don't repeat it here, since [the tutorial on the Kuroshio](#gp-many-physics) does it with real buoys and [the notebook on gradients](../notebooks/03_moment/01_gp_derivatives.ipynb) with a small example.

(gp-linear-step-5)=
### Step 5: Solve all of it at once

Uses [A1](#gp-linear-a1) to [A4](#gp-linear-a4).

We stack the $N$ pixels and the $M$ edge points in one vector $\vect{y} \in \mathbb{R}^{N + M}$. Each entry has its own map $\mathcal{L}_n$ and its own noise $\sigma_n$, and the matrix is filled by [the rule](#gp-linear-eq-rule):

$$
A_{nm} = \mathcal{L}_{n,\vect{s}} \mathcal{L}_{m,\vect{s}'} k(\vect{s}, \vect{s}') + \sigma_n^2 \delta_{nm}
$$ (gp-linear-eq-matrix)

where $\delta_{nm}$ is 1 if $n = m$ and 0 otherwise. For anything linear that we want to know, $\mathcal{L}_*[f]$, we need its covariance with every reading:

$$
[\vect{k}_*]_n = \mathcal{L}_{n,\vect{s}} \mathcal{L}_{*,\vect{s}'} k(\vect{s}, \vect{s}')
$$

And then we condition, as always:

$$
\mu_* = \mathcal{L}_*[\mu] + \vect{k}_*^\top \mat{A}^{-1} (\vect{y} - \gvect{\mu}_y)
$$

$$
v_* = \mathcal{L}_{*,\vect{s}} \mathcal{L}_{*,\vect{s}'} k(\vect{s}, \vect{s}') - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*
$$ (gp-linear-eq-posterior)

where $\vect{k}_* \in \mathbb{R}^{N + M}$, and $\gvect{\mu}_y \in \mathbb{R}^{N + M}$ holds $\mathcal{L}_n[\mu]$ for each reading. The score of the settings is the same as before too, with this $\mat{A}$ in it.

Notice that the matrix has one row for each **reading**, not for each place inside of it. We never solve for the sea inside the pixels, although we can ask for it afterwards. This also answers a common question: yes, the map can be finer than the pixels. But the detail comes from the overlap of the pixels, from the edge and from the kernel, and where these say nothing the error bar tells you so.

:::{dropdown} Code: the solve

```python
# centres (N, 2), temps (N,), edge (M, 2), fine_grid (P, 2); mean, size, width,
# noise come from the score
kernel = sea(size, width)
y = jnp.concatenate([temps, jnp.full(len(edge), -1.8)]) - mean

# user
# A = [pixel–pixel, pixel–edge; edge–pixel, edge–edge] + diag(σ_n²)
# (N + M, N + M)
kinds = [pixels(centres), at_places(edge)]
A = jnp.block([[covariance(kernel, a, b) for b in kinds] for a in kinds])
sizes = jnp.r_[jnp.full(len(centres), noise), jnp.full(len(edge), 0.06)]
L = jnp.linalg.cholesky(A + jnp.diag(sizes**2))


# user
# μ_* = μ + k_*ᵀ A⁻¹ (y − μ_y),  v_* = k_** − k_*ᵀ A⁻¹ k_*
# → (P,), (P,)
def ask(target, prior_mean, prior_var):
    k_star = jnp.concatenate([covariance(kernel, a, target) for a in kinds])
    half = jax.scipy.linalg.solve_triangular(L, k_star, lower=True)
    white = jax.scipy.linalg.solve_triangular(L, y, lower=True)
    return prior_mean + half.T @ white, prior_var - jnp.sum(half**2, axis=0)


# the temperature on a fine grid, and its slope to the east
warm = ask(at_places(fine_grid), mean, size**2)
east = ask(at_places(fine_grid, kind=0), 0.0, 5 / 3 * (size / width) ** 2)
```

For the third model of [the results](#gp-linear-result), with a size of 2.08 °C, a width of 72.5 km, a noise of 0.107 °C and a mean of 2.35 °C, this gives the map of the figures to 0.01 °C.
:::

(gp-linear-result)=
## What we get

We compare three models, which differ in one thing at a time:

1. every pixel is a point at its centre, which is what people often do;
2. every pixel is an average ([Step 2](#gp-linear-step-2));
3. every pixel is an average, and we know the edge of the ice to 0.06 °C ([Step 3](#gp-linear-step-3)).

The infrared readings were hidden from all of them, and they are fine enough to be used as points:

| Model | Width $\ell$ | Error, everywhere (rms) | Error, within 100 km of the ice | Error, near a pixel | Inside two error bars |
|:--|--:|--:|--:|--:|--:|
| 1. Pixels are points | 88 km | 0.95 °C | 1.89 °C | 0.42 °C | 34 % |
| 2. Pixels are averages | 61 km | 1.15 °C | 2.30 °C | 0.51 °C | 65 % |
| 3. Averages and the edge | 73 km | 0.70 °C | 0.85 °C | 0.49 °C | 68 % |

The edge did what we hoped for: the error next to the ice is less than half of what it was. The averages did not. They bring the width down, as they should, and they make the error bars a lot more honest. But the map itself got **worse**, even right next to the pixels, and this is true for all of the eight days that we tried. This is not what we expected, so we should find out why.

(gp-linear-shared)=
### Why the averages did not help

The footprint is not the problem, since [the figure above](#fig-gp-linear-beam) shows that the blurred infrared matches the pixels at 50 km. So let's look at what is left after this blur: the error of each pixel. [A2](#gp-linear-a2) says that these errors have nothing to do with each other. We measured them on 16 other days, and they do: neighbours, which are 17 to 28 km apart, share a good part of their error.

| Distance between two pixels | 0 km | 19 km | 32 km | 45 km | 62 km | 87 km |
|:--|--:|--:|--:|--:|--:|--:|
| Covariance of their errors, °C² | 0.092 | 0.064 | 0.049 | 0.027 | 0.010 | 0.002 |

Now it makes sense. An error that several neighbours agree on looks like a small feature of the sea. The points take it as it is. The averages know that a pixel makes small features weaker, so they conclude that the real feature must have been **stronger**, and they blow the error up. You can see it as rings and ripples in the front strength of model 2 in [the figure below](#fig-gp-linear-maps).

The repair is easy, because nothing forces the error to be independent. We give the pixels a covariance of their own, a Matérn-3/2 with the size $\sigma_\text{s} = 0.30$ °C and the width $\ell_\text{s} = 31$ km that fit the table above:

$$
A_{nm} = \mathcal{L}_{n,\vect{s}} \mathcal{L}_{m,\vect{s}'} k(\vect{s}, \vect{s}') + \sigma_\text{s}^2 \left( 1 + \frac{\sqrt{3} d_{nm}}{\ell_\text{s}} \right) \exp\left( -\frac{\sqrt{3} d_{nm}}{\ell_\text{s}} \right)
$$ (gp-linear-eq-shared)

for two pixels at the distance $d_{nm}$, and as before for everything else. The edge gets the error that we measured too, 1.3 °C. Both come from other days, so the infrared of our day is still hidden. This is our fourth model:

| Model | Width $\ell$ | Error, everywhere (rms) | Error, within 100 km of the ice | Error, near a pixel | Inside two error bars |
|:--|--:|--:|--:|--:|--:|
| 4. Averages and the edge, with measured errors | 228 km | 0.43 °C | 0.58 °C | 0.41 °C | 80 % |
| The same, but pixels are points | 252 km | 0.44 °C | 0.60 °C | 0.42 °C | 75 % |

::::{figure}
:label: fig-gp-linear-maps

:::{anywidget} figures/linear.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A map of the temperature off Labrador with buttons for four models and for the temperature, its difference to the infrared, its error bar, the strength of the front and the infrared itself"
}
:::

The maps of all four models. "Against the infrared" shows where each one is wrong: the first is several degrees too warm next to the ice, where it has no pixels.
::::

### Is it only this day?

No. This is the median of eight days in March with pixels, an edge and enough clear sky:

| Model | Error, everywhere (rms) | Error, within 100 km of the ice | Error, near a pixel | Inside two error bars |
|:--|--:|--:|--:|--:|
| 1. Pixels are points | 1.15 °C | 1.95 °C | 0.38 °C | 56 % |
| 2. Pixels are averages | 1.25 °C | 2.25 °C | 0.45 °C | 76 % |
| 3. Averages and the edge | 0.85 °C | 1.11 °C | 0.47 °C | 75 % |
| 4. With measured errors | 0.52 °C | 0.82 °C | 0.39 °C | 87 % |
| The same, but pixels are points | 0.50 °C | 0.79 °C | 0.39 °C | 84 % |

So with honest errors, the averages give better error bars but **not** a better map than the points. On this sea and with this instrument, the footprint matters less than the error does. And none of the maps sees the full front: where the infrared is steepest, it has a slope of 0.07 °C per km on our day, and our maps have between 0.03 and 0.05. (The infrared has some noise as well, which makes its slopes look a bit steeper than they are.) What the antenna has removed is gone, and the model can only say how much is missing.

### When do the averages pay?

This leaves the question whether [Step 2](#gp-linear-step-2) is worth it at all. We can answer it with a sea that we make ourselves. We draw it from the model, let 826 pixels look at it, and give them one of two errors of the same size: a new one for each pixel, or one that neighbours share. The numbers are the error of the map near the pixels, the average of six seas:

| The sea | The error | Points | Averages | Averages with the shared error in the model |
|:--|:--|--:|--:|--:|
| 80 km wide | its own for each pixel | 0.38 °C | **0.28 °C** | 0.63 °C |
| 80 km wide | shared by neighbours | 0.43 °C | 0.51 °C | **0.39 °C** |
| 40 km wide | its own for each pixel | 0.83 °C | **0.60 °C** | 0.77 °C |
| 40 km wide | shared by neighbours | 0.82 °C | 0.70 °C | **0.66 °C** |

So the averages pay when their assumptions hold, and more so when the sea has features as small as the pixel. If the error is shared and the model doesn't know it, they can do harm. And the last column shows that the opposite mistake is just as bad, so measure the error and don't guess it. The second row looks a lot like our real sea.

(gp-linear-cost)=
## What it costs, and when it breaks

The solve costs the same as before, since $\mat{A}$ has one row for each reading. With our 845 rows, one fit takes a few seconds. Filling the matrix costs more, because each pair of pixels needs $J^2$ values of the kernel. For 2,000 pixels with 25 places each:

| | Numbers | Memory |
|:--|--:|--:|
| The matrix $\mat{A}$ | $2{,}000^2 = 4 \times 10^6$ | 32 MB |
| The kernel values behind it, all at once | $50{,}000^2 = 2.5 \times 10^9$ | 20 GB |
| The same, 50 pixels at a time | $1{,}250 \times 50{,}000 = 6.3 \times 10^7$ | 0.5 GB |
| With the row of distances of [Step 2](#gp-linear-step-2) | about 220 distances, 121 places each | nothing |

So fill it in blocks, or use the distances if your antenna is round.

| Your reading | Is it linear? | What to do |
|:--|:--|:--|
| An average, a total, a difference, a slope, a wave of a Fourier series | yes | this page |
| A product with a known number, such as a calibration factor | yes | put the number into the weights |
| A product with an **unknown** number, such as an unknown calibration factor | no, but it is once you fix the number | treat it as one more setting ([Chapter 13](#gp-ridge)) |
| The brightness that a sensor sees, as a curved function of the temperature | no | linearise it, or use [another likelihood](#gp-zoo) |
| The strongest slope, a maximum, a length | no | draw from the posterior, and compute it for each draw |

(gp-linear-end)=
## What to take away

A Gaussian process doesn't need readings of the function. It needs readings that are **linear** in the function, and the description of an instrument is often exactly that. Apply the map to the kernel, once for each side, and the solve and the score stay as they were.

The data added a second half to this. The map says what the instrument looked at, but a correct map does not rescue a wrong error. On our day it took both: the averages **and** an honest description of the error of the pixels and of the edge.

All that we asked for was one dense solve with a few thousand rows. When the readings fill a complete grid we can do a lot better, and this is the subject of [3.3](#gp-grid).

::::{dropdown} Words and symbols on this page

:::{glossary}
Linear functional
: A map that takes a whole function and returns one number, and that respects sums and multiples. An average, a slope at a place and the value at a place are examples.

Footprint
: The weights with which a satellite pixel averages the surface below it.

Boundary condition
: Something that is known about a function at the edge of its region, such as its value or its slope.

Gauss-Hermite rule
: A few places with weights that stand in for an integral against a Gaussian bump.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $f$, $\mu$ | temperature of the sea surface as a function of the place, and its mean | $\mathbb{R}$ | °C |
| $\vect{s}$, $d$ | place, and the distance between two places | $\mathbb{R}^{2}$, $\mathbb{R}$ | km |
| $k$, $\sigma$, $\ell$ | kernel, its size and its width | $\mathbb{R}$ | °C², °C, km |
| $\mathcal{L}_n$ | how reading $n$ looks at the function | function to $\mathbb{R}$ | — |
| $\vect{y}$, $\sigma_n$ | readings, and the noise of each | $\mathbb{R}^{N + M}$, $\mathbb{R}$ | °C |
| $w$, $b$ | footprint, and the width of the beam | $\mathbb{R}$ | 1/km², km |
| $\vect{p}_j$, $w_j$, $J$ | places inside a pixel, their weights, and how many | $\mathbb{R}^{2}$, $\mathbb{R}$, 25 | km, — |
| $\vect{b}_m$, $M$ | places along the edge of the ice, and how many | $\mathbb{R}^{2}$ | km |
| $\sigma_\text{edge}$, $T_\text{freeze}$ | how sure we are of the freezing point, and its value | $\mathbb{R}$ | °C |
| $\sigma_\text{s}$, $\ell_\text{s}$ | size and width of the error that neighbouring pixels share | $\mathbb{R}$ | °C, km |
| $\mat{A}$, $\vect{k}_*$ | covariance of the readings, and of the readings with what we ask for | $\mathbb{R}^{(N + M) \times (N + M)}$, $\mathbb{R}^{N + M}$ | °C² for temperatures |
::::
