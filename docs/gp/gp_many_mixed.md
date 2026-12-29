---
title: "2 · Mixed: they share a map"
subtitle: "Gaussian processes · what if there is more than one function?"
short_title: "Mixed"
description: "Temperature as a multiple of the height of the sea plus a map of its own: the linear model of coregionalisation on real data, how many hidden maps to use, and what sharing cannot do."
label: "gp-many-mixed"
date: "2026-12-24"
keywords: ["Gaussian processes", "multi-output", "coregionalisation", "LMC", "ICM", "Kuroshio", "pyrox"]
abbreviations:
  ICM: Intrinsic coregionalisation model
  LMC: Linear model of coregionalisation
---

+++ {"part": "abstract"}

Warm water expands, so it stands higher. We use this to fill in a temperature map from the heights, and compare it with a map that we did not use. The error goes from 4.7 to 3.2 °C with one extra number in the model.

+++

In [Part 1](#gp-many) the temperature from the buoys alone was not better than their average, because twelve of the thirteen buoys were on the warm side. But we do have a good map of something else. The whole column of water below a warm patch expands a little, and so the sea stands higher there. In this box, the height and NOAA's temperature have a correlation of 0.86. So the height should be able to tell us where the cold water starts.

(gp-many-step-3)=
### Step 3: Two quantities share a hidden map

Uses [A1](#gp-many-a1), and fills the blocks between $\eta$ and $T$.

:::{prf:assumption} Temperature is a multiple of the height, plus a map of its own
:label: gp-many-a3
:enumerator: A3

$$
T(\vect{s}, t) = \bar{T} + a (\eta(\vect{s}, t) - \bar{\eta}) + g_T(\vect{s}, t)
$$ (gp-many-eq-mixed)

Let's assume that $a$ is one number for the whole box, in °C per cm, and that $g_T$ is another Gaussian process which is independent of the height and has its own size, width and memory.
:::

:::{aside}
**A3 breaks** when a cm of height is worth more degrees in one place than in another. It does here, and [Part 4](#gp-many-stacked) is about that.
:::

If the height is a Gaussian process, then so is $a$ times the height, and a sum of Gaussians is Gaussian. So the blocks follow by putting [this equation](#gp-many-eq-mixed) into a covariance:

$$
\mathrm{Cov}[T, \eta'] = a k_\eta
$$

$$
\mathrm{Cov}[T, T'] = a^2 k_\eta + k_T
$$ (gp-many-eq-mixed-blocks)

where $k_\eta$ and $k_T$ are the kernels of the height and of $g_T$, and the prime means the other place and day. For $a = 0$ we are back at two separate maps.

::::{figure}
:label: fig-gp-many-share

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "Left: our temperature map, which turns cold in the north as the ratio grows. Right: NOAA's map, with cold water north of the jet. Below: the error of our map and the score of the buoys"
}
:::

Drag the ratio $a$ from zero upwards (the height already uses the currents from [Part 3](#gp-many-physics) here). The warm tongue along the coast and the cold north come from the satellites, since no buoy was there.
::::

The settings with the highest score have $a = 0.035$ °C per cm, and a remaining map $g_T$ with a size of 1.5 °C. Before, it needed 2.1 °C. Against NOAA's map the error goes from 4.7 to 3.2 °C. North of 38° N, where no buoy ever went, it goes from 8.0 to 5.5 °C.

Look at the slider again. The buoys give the best score to a ratio of about 0.04, but a ratio of 0.08 would have matched NOAA's map best. The model is not wrong about the buoys. Most of them drift on the warm side, where the temperature hardly changes with the height, and they are the only ones who get to vote on $a$.

:::{dropdown} Code: the shared map

```python
# the temperature of the buoys, °C above their mean
# (116,)
warmth = jnp.asarray((buoys["temp"] - buoys["temp"].mean()).to_numpy())
buoy_days = buoys["day"].to_numpy()


# user
# the temperature of the buoys as ratio × height + a map of its own
# → score, and the map on noon of 10 February
def share(ratio, own, noise=0.058):
    kernel = joint(own, (0.46, 81.5, 11.0))
    here = rows(buoys, buoy_days, "warm", ratio)
    there = rows(noaa, 5.5, "warm", ratio)
    mean, K = after_heights(kernel, here, here)
    mean_new, K_new = after_heights(kernel, there, here)
    A = K + noise**2 * jnp.eye(len(warmth))
    misfit = jnp.linalg.solve(A, warmth - mean)
    score = -0.5 * (warmth - mean) @ misfit - 0.5 * jnp.linalg.slogdet(A)[1]
    score -= 0.5 * len(warmth) * jnp.log(2 * jnp.pi)
    return score, mean_new + K_new @ misfit + buoys["temp"].mean()


alone, map_alone = share(0.0, (2.12, 117.0, 19.8))
mixed, map_mixed = share(0.0345, (1.48, 96.6, 15.2))
truth = noaa["temp"].to_numpy()
for name, value, guess in (("alone", alone, map_alone), ("mixed", mixed, map_mixed)):
    error = jnp.sqrt(jnp.mean((guess - truth) ** 2))
    print(f"{name}: score {value:.1f}, off by {error:.1f} °C from NOAA's map")
```
:::

(gp-many-step-4)=
### Step 4: How many hidden maps?

Generalises [A3](#gp-many-a3).

With more than two quantities it helps to turn this around. Instead of tying $T$ to $\eta$, we say that there are $Q$ hidden maps which nobody measures, and that every quantity is a mixture of them:

$$
\vect{f}(\vect{s}, t) = \mat{H} \vect{g}(\vect{s}, t)
$$ (gp-many-eq-lmc)

where $\vect{f} \in \mathbb{R}^{P}$ are the $P$ quantities, $\vect{g} \in \mathbb{R}^{Q}$ are the hidden maps, which are independent Gaussian processes with kernels $k_q$, and $\mat{H} \in \mathbb{R}^{P \times Q}$ holds the weights. The blocks are

$$
\mathrm{Cov}[f_p, f_{p'}'] = \sum_{q = 1}^{Q} H_{pq} H_{p'q} k_q
$$ (gp-many-eq-lmc-blocks)

This is the {term}`linear model of coregionalisation <Linear model of coregionalisation>` (LMC). Our Step 3 is the case with $P = 2$ and $Q = 2$: the hidden maps are the height and $g_T$, and the first row of $\mat{H}$ is $(1, 0)$ and the second one is $(a, 1)$. If all hidden maps have the same kernel, only the matrix $\mat{B} = \mat{H} \mat{H}^\top$ is left. This is known as the intrinsic coregionalisation model [ICM, @bonilla2007], and the covariance becomes a Kronecker product $\mat{B} \otimes \mat{K}_{XX}$ when all quantities are read at the same places. That is much faster, but our satellites and buoys never meet, so we don't get to use it.

So how many hidden maps do we need? We can ask the score. If the temperature has to be a copy of the height, without a map of its own ($Q = 1$), then the score drops by 169 nats. The model can only explain what is left as noise, and claims that a thermometer is off by 1.3 °C. With the second map this is 0.06 °C, which is what you would expect from a daily mean of a good thermometer. So two quantities need two hidden maps here. With twenty quantities, a handful is often enough, and this is where the LMC pays off.

:::{admonition} The weights are not unique
:class: tip dropdown

You can rotate the hidden maps and rotate $\mat{H}$ back, and no reading will notice if the kernels are the same. So do not read the maps as "the warm map" or "the salty map". If you need them to be unique, then fix some entries of $\mat{H}$ as we did, or ask for orthogonal columns, which also makes the hidden maps independent after the data came in (`OILMMKernel` in pyrox).
:::

In pyrox this is `LMCKernel`, or `ICMKernel` when all hidden maps share a kernel. For the theory and many more variants see [@alvarez2012]. Both want every quantity at every place, though, and our buoys never meet a satellite track. When each reading is of one quantity at a place of its own, put the number of the quantity in a column and use `Index`: it looks up $\mathrm{Cov}[f_p, f_{p'}']$ by that column, and it takes priors on the weights.

:::{dropdown} Code: two quantities, each at its own places

```python
import jax.numpy as jnp
import kernellib as kl
import numpyro.distributions as dist
import pyrox_gp as pg

# Shapes: N = 5 readings, 3 heights along a track and 2 temperatures of buoys
# column 0 is the quantity (0 = height, 1 = temperature), then the place in km
X = jnp.array([[0, 10], [0, 40], [0, 70], [1, 25], [1, 95]], dtype=float)
y = jnp.array([0.9, 0.4, -0.2, 0.8, -0.5])

# B = W Wᵀ + diag(κ), with priors on both
quantity = pg.Index(num_outputs=2, rank=1)
quantity.set_prior("weights", dist.Normal(0.0, 1.0).expand((2, 1)).to_event(2))
quantity.set_prior("diagonal", dist.HalfNormal(0.5).expand((2,)).to_event(1))

# Cov[f_p(s), f_p′(s′)] = B_pp′ k(s, s′), and k has the variance 1
place = kl.Matern(lengthscale=50.0)
kernel = kl.ActiveDims(quantity, (0,)) * kl.ActiveDims(place, (1,))

# one noise variance per quantity
# (N,)
noise_var = jnp.array([0.01, 0.04])[X[:, 0].astype(int)]


# the weights are drawn once, and the score follows
def model():
    pg.gp_factor("y", pg.GPPrior(kernel, X), y, noise_var)
```

Give this model to NUTS or SVI. The weights can change sign together, so look at `quantity.covariance()` and not at them. In our own problem the link goes through the currents too, and Step 3 wrote it by hand.
:::

(gp-many-step-5)=
### Step 5: What sharing can't buy

Tests [A3](#gp-many-a3).

Sharing is not free information. We hid each group of buoys again, and predicted its temperature:

| Temperature, hidden groups | Error (rms) | Error bar | Inside two |
|:--|--:|--:|--:|
| On its own | 2.9 °C | 1.8 °C | 91 % |
| Mixed with the height | 2.6 °C | 1.3 °C | 81 % |

It helps a bit on average, but the average hides two different stories. For the group with the only cold buoy the error goes from 5.5 to 4.6 °C. For the largest group, four buoys on the warm side, it goes **up**, from 0.45 to 1.6 °C. The jet and its eddies make a lot of height there, and our straight line turns all of that into temperature which is not there. The error bars also get too small, since the model is now sure of a rule that only holds on average. In general:

1. **A tie moves information from where you have it to where you don't.** If a quantity is already measured well at a place, sharing does nothing there. (With all quantities read at the same places without noise and one shared kernel, it does exactly nothing.)
2. **A wrong tie hurts most where the other quantity is loud.** This is why each quantity needs a map of its own, which can disagree.
3. **One number for the whole box is a strong claim.** Here the data did not contradict it, because there was hardly any data in the cold.

## What this tie taught us

One extra number removed a third of the error, and it came from an instrument that has never measured a temperature. But we had to **learn** the number from 116 readings in the wrong places. For the current, we can do better than that. The link between the height and the current is an equation from a textbook, and it has nothing to fit. [Part 3](#gp-many-physics) puts it into the covariance.
