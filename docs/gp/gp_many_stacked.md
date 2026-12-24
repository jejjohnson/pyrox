---
title: "4 · Stacked: a function of a function"
subtitle: "Gaussian processes · what if there is more than one function?"
short_title: "Stacked"
description: "Temperature as an unknown curve of an uncertain height: a Gaussian process inside another one, how to send its uncertainty through with samples or sigma points, and all the ties together."
label: "gp-many-stacked"
date: "2026-12-24"
keywords: ["Gaussian processes", "deep Gaussian processes", "sigma points", "uncertain inputs", "Kuroshio", "pyrox"]
---

+++ {"part": "abstract"}

A front is flat, then steep, then flat again, and no single width describes that. We put one Gaussian process inside another: a height for every place, and a temperature for every height. The composition is not Gaussian any more, so we have to choose how to carry the uncertainty through. At the end we switch all ties on and off.

+++

[Part 2](#gp-many-mixed) made the temperature a straight line in the height. Let's look at what the ocean does along one line across the jet.

(gp-many-step-10)=
### Step 10: A front breaks the straight line

Tests [A3](#gp-many-a3).

If you walk north along 144.6° E, the water stays between 18 and 19 °C from 32 to 39° N. Then it drops to 5 °C within two degrees.

::::{figure}
:label: fig-gp-many-walk

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "walk",
  "alt": "Temperature from 32 to 42 degrees north. NOAA's map is flat at 18 degrees and falls steeply north of 40. The model without a tie stays flat all the way, and the ones with a tie fall as well, but not as far"
}
:::

The same walk with three models. The black line is NOAA's map, which none of them has seen.
::::

On its own, the temperature does not know about the front at all. The mixed model sees it, but it pays for it: the same straight line also turns every bump of the height on the flat side into temperature. We want something that is flat on the warm side and steep at the front. You could look for a kernel whose width changes from place to place. Or you could notice that we already have an axis on which the front is not steep. Plotted against the **height**, the temperature is a smooth curve: cold water at 10 cm, 18 °C at 80 cm, and then no change up to 170 cm.

(gp-many-step-11)=
### Step 11: One Gaussian process inside another

Replaces [A3](#gp-many-a3).

:::{prf:assumption} Temperature is an unknown curve of the height
:label: gp-many-a5
:enumerator: A5

$$
T(\vect{s}, t) = f_2(\eta(\vect{s}, t)) + g_T(\vect{s}, t)
$$

$$
f_2 \sim \mathcal{GP}(\bar{T}, k_2)
$$ (gp-many-eq-stack)

Let's assume that $f_2$ is smooth, with $k_2(\eta, \eta') = \sigma_2^2 \exp(-(\eta - \eta')^2 / 2 \ell_2^2)$. Its input is a height, so $\ell_2$ is in cm. The height is the Gaussian process that we had before, and $g_T$ is a small map for everything that is not a curve.
:::

:::{aside}
**A5 breaks** where the same height goes with two temperatures. North of the front there is water of the same height with 3 °C and with 10 °C, and no curve can be both.
:::

So the output of the first Gaussian process is the input of the second one. This is a {term}`deep Gaussian process <Deep Gaussian process>` [@damianou2013] with two layers. The first one bends the map, such that places which are far apart in kilometres but have the same height become neighbours. It stretches the front, where the height changes fast, and it squeezes the quiet south into almost one point. In most papers nobody measures the layer in the middle, and the model has to find it by itself. Ours has a name and 2,378 readings, so this is much easier.

What we lose is the Gaussian. The kernel $k_2$ looks at $\eta$, and $\eta$ is random:

$$
p(T_* \mid \vect{y}) = \int p(T_* \mid \vect{y}_T, \gvect{\eta}) p(\gvect{\eta} \mid \vect{y}) \mathrm{d}\gvect{\eta}
$$ (gp-many-eq-integral)

where $\vect{y}_T \in \mathbb{R}^{M}$ are the temperatures of the buoys, and $\gvect{\eta} \in \mathbb{R}^{M + 1}$ holds the heights at the $M$ days of the buoys and at the new place. The first factor is a normal Gaussian process if you know the heights. The second one is the posterior of the height from [Part 3](#gp-many-physics). There is no closed form for the integral over both, for the same reason as for the lost floats in [the third tutorial](#gp-unknowns-step-9): the unknown sits inside a kernel.

(gp-many-step-12)=
### Step 12: Samples or sigma points

Uses [A5](#gp-many-a5).

There are three things that you can do with an uncertain height:

1. **Plug in the best guess**, and forget its error bar.
2. **Draw samples.** Draw whole height maps from the posterior, solve the second layer for each one, and average the answers, weighted by how well each of them explains the temperatures.
3. **Use {term}`sigma points <Sigma points>`.** Choose a few heights and weights by hand such that they have the right mean and variance, send those through, and take the weighted average.

::::{figure}
:label: fig-gp-many-bend

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "bend",
  "alt": "A curve from height to temperature, rising from 10 degrees at 20 cm to 18 degrees at 80 cm and flat above that. Heights enter from below, go up to the curve and leave to the left as temperatures"
}
:::

Drag the height and its error bar. On the flat part the error disappears, and on the steep part it becomes an error of the temperature. The grey dots are NOAA's temperatures, which the curve has not seen.
::::

For the sigma points we don't need to send a whole map through. The kernel $k_2$ only looks at the **difference** of two heights, and this is one Gaussian number. So we average the kernel itself:

$$
\bar{k}_2(\eta, \eta') = \sum_{j = 1}^{7} w_j k_2(m + \sqrt{v} \xi_j, m')
$$ (gp-many-eq-sigma)

$$
v = \mathbb{V}[\eta - \eta' \mid \vect{y}]
$$

where $m$ and $m'$ are the best guesses of the two heights, $v$ is the variance of their difference, and $\xi_j$ and $w_j$ are the seven points and weights of Gauss–Hermite quadrature. Two heights next to each other have the same error, so their difference is known well, and this formula knows that. After this step it is a normal Gaussian process again, with one matrix to solve.

| How the height goes through | Error against NOAA | Error bar | Inside two | Solves |
|:--|--:|--:|--:|--:|
| Best guess only | 2.2 °C | 0.9 °C | 73 % | 1 |
| Seven sigma points | 2.2 °C | 0.8 °C | 70 % | 1 |
| 200 draws | 2.3 °C | 0.7 °C | 60 % | 200 |

They all give almost the same map. This is not a surprise if you look at the numbers: we know the height at a typical buoy to about 2 cm, and the curve needs 37 cm to change. So the error of the height is too small to matter **here**. Set the error bar in the figure to 2 cm, and compare that with the 10 to 35 cm that you would have with a single satellite.

The draws have another problem. We can draw 200 height maps, but the temperatures prefer some of them so clearly that in the end the average has the worth of fewer than two draws. This happens whenever you draw from a prior and weight afterwards. The deep Gaussian processes in the literature avoid it by learning where to draw, with one variational distribution per layer [@salimbeni2017]. With sigma points between the layers you get a different model, not a better approximation of the same one [@jankowiak2020]. [Chapter 16](#gp-ch16) compares both.

:::{dropdown} Code: two layers and seven sigma points

```python
# layer 1: the height at the buoys and on the map, after the satellites and the currents
kernel = joint(own_map, (0.116, 68.7, 4.4))
slopes = jnp.concatenate([rows(buoys, buoy_days, k) for k in ("east", "north")])
places = jnp.concatenate([rows(buoys, buoy_days, "height"), rows(noaa, 5.5, "height")])
mean_slopes, K_slopes = after_heights(kernel, slopes, slopes)
# Cov(η, currents)
# (116 + 2274, 232)
mean, cross = after_heights(kernel, places, slopes)
A = K_slopes + 0.042**2 * jnp.eye(len(current))
gain = jnp.linalg.solve(A, cross.T).T
n = len(warmth)
# m, the height, and C, its covariance with the height at the buoys
# (116 + 2274,), (116 + 2274, 116)
m = mean + gain @ (current - mean_slopes)
C = after_heights(kernel, places, places[:n])[1] - gain @ cross[:n].T
half = jax.scipy.linalg.solve_triangular(L, see(at_heights, places), lower=True)
# v, its variance
# (116 + 2274,)
v = 30.38**2 - jnp.sum(half**2, axis=0) - jnp.sum(gain * cross, axis=1)

# seven sigma points of a standard normal and their weights
points, weights = np.polynomial.hermite_e.hermegauss(7)
weights = weights / weights.sum()


# user
# layer 2: 𝔼[k₂(η, η′)], averaged over what we don't know about two heights
# (116 + 2274, 116)
def curve(size, width):
    # 𝕍[η − η′] = v + v′ − 2c
    spread = jnp.sqrt(jnp.maximum(v[:, None] + v[None, :n] - 2 * C, 0.0))
    spread = spread.at[jnp.arange(n), jnp.arange(n)].set(0.0)
    gap = m[:, None] - m[None, :n]
    return size**2 * sum(
        w * jnp.exp(-0.5 * ((gap + spread * p) / width) ** 2)
        for p, w in zip(points, weights, strict=True)
    )


# T = f₂(η) + a small map of its own
own = joint((0.80, 141.5, 9.0), (0.1, 100.0, 5.0))
flat = jnp.concatenate([rows(buoys, buoy_days, "warm"), rows(noaa, 5.5, "warm")])
K = curve(3.25, 36.9) + own(flat, flat[:n])
mean_stack = K[n:] @ jnp.linalg.solve(K[:n] + 0.061**2 * jnp.eye(n), warmth)
error = mean_stack + buoys["temp"].mean() - truth
print(f"stacked: off by {jnp.sqrt(jnp.mean(error**2)):.1f} °C from NOAA's map")
```
:::

(gp-many-step-13)=
### Step 13: Was it worth it?

Compares [A3](#gp-many-a3) with [A5](#gp-many-a5).

| Temperature, against NOAA's map | Whole box | North of 38° N | Error bar |
|:--|--:|--:|--:|
| On its own | 4.7 °C | 8.0 °C | 1.7 °C |
| Mixed with the height | 3.2 °C | 5.5 °C | 1.3 °C |
| Mixed, and the height also uses the currents | 3.0 °C | 5.2 °C | 1.2 °C |
| A curve of the height | 2.2 °C | 3.5 °C | 0.8 °C |

The error of the map is less than half of what we started with, and we still have the same 116 readings of the temperature. But there are two things that we don't like:

1. **The error bars are too small**, in every row, and more so with every tie. Two error bars should hold 95 % of the map, and they hold about 70 %. The cold north has one buoy, and it sat in an eddy of 9 to 10 °C. So the model believes that water with a low height is about 10 °C, everywhere. NOAA has 3 °C in the far north. No tie can tell us what no buoy has seen, and none of our models knows that it is missing something.
2. **With whole groups hidden, the curve does not win.** Its error is 2.8 °C, where the mixed model with the same readings has 2.4 °C. This is mostly because of one group. If you hide the only buoy that was in cold water, then nothing is left that could teach the curve about the cold, and it stays flat. The straight line is lucky, since it goes on falling.

So for this ocean, we would use the curve and give it more cold readings, from a satellite or from a few more buoys. A straight line needs less data and forgives more. A second layer is worth it when you have readings at both ends of it.

:::{admonition} What if nobody measures the middle?
:class: tip dropdown

We also tried a second layer without a name, as in the papers: along eleven lines like the one in Step 10, a hidden Gaussian process that bends the axis, learned from 16 temperatures of NOAA's map per line (we kept its best value and not its whole posterior). A plain Gaussian process with one width was better. It was off by 0.4 °C and the bent one by 1.1 °C, with only 29 % of the hidden temperatures inside two of its error bars. With so few readings there are many ways to bend the axis, and picking one of them pretends that we know it. If you want to try it on a larger problem, `DeepVSSGP` in pyrox stacks layers which are written with random features.
:::

(gp-many-together)=
## All together

Now we put everything in one model: the heights of seven satellites, the currents and the temperatures of thirteen buoys. Each tie can be on or off.

::::{figure}
:label: fig-gp-many-together

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "together",
  "alt": "One map with buttons for the ties and for the quantity to show. Without ties the temperature is warm everywhere. With the curve on, the cold north appears, and with the slope on, the current shows the jet"
}
:::

Switch the ties on one at a time, and look at the temperature, the current and the height. The curve needs the height with the currents in it, so it switches the slope on.
::::

Three things stand out:

1. **Every tie helps the quantity that is measured badly.** The current gets better with the slope, and the temperature with the mixture or the curve. The height hardly changes, because it was already good.
2. **The ties work through each other.** Nobody tied the temperature to the current. But once both are tied to the height, a buoy that drifts fast moves the height, and this moves the temperature (from 3.2 to 3.0 °C).
3. **The more you know about a tie, the less it asks of you.** The equation had nothing to fit and its error bars are right. The straight line had one number and the curve a whole function, and both were let down by the readings that we don't have.

(gp-many-practice)=
## Which one, then?

1. Start with each quantity on its own, and hide a whole instrument (or a whole group) to see how bad it is.
2. If there is an equation, use it. Give it a small map for what it leaves out.
3. If there is no equation, then mix. Give every quantity a map of its own, and look at **where** the readings are that decide the weights.
4. Only stack when you can plot the curve and see that it bends, and when you have readings along all of it.
5. Check the error bars after every tie. Sharing always makes them smaller, and it does not always deserve to.

We hope that this makes you look twice at the instruments which "measure something else". [The reference](#gp-many-reference) has the checks and the costs, and [Part IV of the contents](#gp-part-4) lists the notebooks that will open each tie further.
