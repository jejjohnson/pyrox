---
title: "3 · Tied by physics: the slope drives the current"
subtitle: "Gaussian processes · what if there is more than one function?"
short_title: "By physics"
description: "The current of the ocean as the slope of its height, written into the covariance: how to differentiate a kernel, how well satellites predict a buoy that nobody told them about, and what the buoys give back."
label: "gp-many-physics"
date: "2026-12-24"
keywords: ["Gaussian processes", "geostrophy", "derivative kernels", "physics-informed", "drifters", "pyrox"]
---

+++ {"part": "abstract"}

The current follows from the slope of the sea, and a slope is something that a kernel can do. We tie the two without a single new setting, hide whole groups of buoys, and predict their speed to 0.17 m/s, where the other buoys alone are off by 0.37 m/s. It also works in the other direction, and the buoys repair the height.

+++

In [Part 2](#gp-many-mixed) we knew that warm water stands high, but not by how much, so we had to fit a number. For the current we know the whole equation.

(gp-many-step-6)=
### Step 6: The slope of the sea drives the current

Replaces "each on its own" for $u$ and $v$.

**ELI5: why does the water not just run downhill?** The sea is a metre higher on one side of the Kuroshio than on the other. In a bathtub this would be gone in a second. But the ocean is large and slow, and the Earth turns underneath it. The water starts to run down, the rotation pushes it to the right (in the northern hemisphere), and it ends up running **along** the slope, with the high side on its right. As long as nothing else pushes, the slope and the rotation are in balance.

:::{prf:assumption} Geostrophic balance, plus something else
:label: gp-many-a4
:enumerator: A4

$$
u = -c_\text{geo} \frac{\partial \eta}{\partial s_\text{north}} + g_u
$$

$$
v = c_\text{geo} \frac{\partial \eta}{\partial s_\text{east}} + g_v
$$ (gp-many-eq-geostrophy)

Let's assume that the current is {term}`geostrophic <Geostrophic current>` up to two small maps $g_u$ and $g_v$, which are independent of the height. Here $c_\text{geo} = g / f_\text{c}$ is gravity over the Coriolis parameter, $f_\text{c} = 2 \Omega_\text{E} \sin \varphi$, with the rotation $\Omega_\text{E}$ of the Earth and the latitude $\varphi$.
:::

:::{aside}
**A4 breaks** close to the equator, where $f_\text{c}$ goes to zero, and for anything that is faster than a day or smaller than about 10 km.
:::

At 36° N, $c_\text{geo}$ is 1.14 m/s for a slope of 1 cm per km. So a current of 1 m/s needs a slope of 87 cm over 100 km, and the Kuroshio has more than that.

(gp-many-step-7)=
### Step 7: Differentiate the kernel

Uses [A1](#gp-many-a1) and [A4](#gp-many-a4).

A slope is the limit of a difference: the height a bit further north, minus the height here, divided by the distance. A difference of Gaussians is Gaussian, and so is its limit. So **the derivative of a Gaussian process is a Gaussian process**, and we get its covariance by differentiating the kernel, once for each side that has a slope:

$$
\mathrm{Cov}\left[ \frac{\partial \eta}{\partial s_i}, \eta' \right] = \frac{\partial k_\eta}{\partial s_i}
$$

$$
\mathrm{Cov}\left[ \frac{\partial \eta}{\partial s_i}, \frac{\partial \eta'}{\partial s_j'} \right] = \frac{\partial^2 k_\eta}{\partial s_i \partial s_j'}
$$ (gp-many-eq-derivative)

Now it's easy to fill in the blocks. For example, the one between the height and the current to the east is

$$
\mathrm{Cov}[\eta, u'] = -c_\text{geo} \frac{\partial k_\eta}{\partial s_\text{north}'}
$$ (gp-many-eq-block)

This is why the block in [the picture of the matrix](#fig-gp-many-matrix) changes sign: north of a current to the east the sea is low, south of it the sea is high, and exactly at the buoy the current says nothing about the height. We need a kernel that can be differentiated twice for this, and it is the reason for the Matérn-5/2 in [A1](#gp-many-a1). The physical oceanographers did this fifty years ago [@bretherton1976], and derived these covariances by hand. Today JAX does it for us.

::::{figure}
:label: fig-gp-many-push

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "push",
  "alt": "An arrow for the drift of a buoy in the middle of a square of 640 km. The height is raised on the right of the arrow and lowered on its left. The pattern turns with the arrow and grows with the speed"
}
:::

One buoy and nothing else. Drag the arrow: the model moves the height on both sides of it, before it has seen a single satellite.
::::

Notice what we did not do. We did not add a penalty on the equation, and there is no weight to tune between data and physics. Every single draw from this model obeys the balance, up to $g_u$ and $g_v$. The settings of the height also set the settings of the current. This gives a nice check: the size and the width that we fitted to the satellites say that one component of the current should be $c_\text{geo} \sqrt{5/3} \sigma / \ell = 0.38$ m/s, and the buoys, which had no part in that fit, measured 0.38 m/s.

(gp-many-step-8)=
### Step 8: Hide a buoy and predict it

Tests [A4](#gp-many-a4).

Now the test. We hide one of the six groups of buoys, fit the settings of $g_u$ and $g_v$ again without them, and ask how fast they went.

::::{figure}
:label: fig-gp-many-hidden

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "A map of the height with one group of buoys hidden. Black arrows show what the hidden buoys did. Green arrows, predicted from the slope of the height, follow them closely, and orange arrows, predicted from the other buoys, are short or point elsewhere"
}
:::

Choose a group to hide. Black is what the buoys did, green is what the satellites say, and orange is what we would guess from the other buoys.
::::

| Current, hidden groups | Error (rms) | Error bar | Inside two |
|:--|--:|--:|--:|
| From the other buoys, no tie | 0.37 m/s | 0.42 m/s | 91 % |
| With the slope of the height | 0.17 m/s | 0.19 m/s | 96 % |

The error is less than half, and the error bars are right. The largest gain is in the second group. Two of its three buoys rode the jet at up to 1.6 m/s, and without the tie we are off by 0.63 m/s, because no other buoy was near it. With the tie this is 0.17 m/s. For the fifth group, two buoys in the slow water at the southern edge of our box, it does not help at all (0.23 against 0.22 m/s). We cut the satellites off at the edge of the box, so the slope there is not well known.

:::{dropdown} Code: hide the fastest buoy and everybody near it

```python
# the current of the buoys, m/s, first east and then north
# (232,)
current = jnp.asarray(np.r_[buoys["ve"].to_numpy(), buoys["vn"].to_numpy()])
own_map = (2.12, 117.0, 19.8)

# the fastest buoy, and everyone who comes within 150 km of it on the same day
speeds = np.hypot(buoys["ve"], buoys["vn"]).groupby(buoys["buoy"]).mean()
fast = buoys[buoys["buoy"] == speeds.idxmax()]
near = buoys.merge(fast, on="date", suffixes=("", "_fast"))
km = np.hypot(
    (near["lon"] - near["lon_fast"]) * DEGREE * np.cos(np.radians(LAT_0)),
    (near["lat"] - near["lat_fast"]) * DEGREE,
)
hidden = buoys["buoy"].isin(near["buoy"][km < 150]).to_numpy()


# user
# predict the current of the hidden buoys from the heights and the other buoys
# → (), the error (rms) in m/s
def hide(tied, stray, noise):
    kernel = joint(own_map, stray)
    kinds = ("east", "north")
    x = jnp.concatenate([rows(buoys, buoy_days, k, tied=tied) for k in kinds])
    mean, K = after_heights(kernel, x, x)
    out, rest = np.flatnonzero(np.tile(hidden, 2)), np.flatnonzero(np.tile(~hidden, 2))
    A = K[rest][:, rest] + noise**2 * jnp.eye(len(rest))
    weights = jnp.linalg.solve(A, current[rest] - mean[rest])
    left = current[out] - mean[out] - K[out][:, rest] @ weights
    return jnp.sqrt(jnp.mean(left**2))


print(f"{hidden.sum()} days of {buoys['buoy'][hidden].nunique()} buoys are hidden")
print(f"on its own: off by {hide(False, (0.46, 81.5, 11.0), 0.057):.2f} m/s")
print(f"as a slope: off by {hide(True, (0.116, 68.7, 4.4), 0.042):.2f} m/s")
```

These use fixed settings, so the first number is a little lower than the one in the text, where they were fitted again.
:::

#### The buoys give something back

A covariance has no direction. If the height predicts the current, then a current also corrects the height. With seven satellites we don't notice it much, since the height is already known to 2.7 cm. So let's pretend that only one of them was in orbit, as in the 1980s:

::::{figure}
:label: fig-gp-many-back

:::{anywidget} figures/many.mjs
:css: figures/start.css

{
  "figure": "back",
  "alt": "Left: the height from one satellite, with nothing but the average between its passes in the middle of the box. Right: the same with the currents of the buoys, which bring back the jet and an eddy in the middle"
}
:::

One satellite, before and after we add the currents of the buoys. Compare with the map from all seven.
::::

The middle of the box is empty for this satellite, and the buoys draw the jet and a warm eddy into it. They have never measured a height. The readings of the other six satellites, within 75 km and two days of a buoy, tell us if that is right:

| The only satellite | Error without buoys | Error with buoys |
|:--|--:|--:|
| CryoSat-2 | 35 cm | 24 cm |
| HY-2B | 23 cm | 12 cm |
| Sentinel-3B | 19 cm | 13 cm |
| Jason-3 | 18 cm | 10 cm |
| Sentinel-3A | 18 cm | 14 cm |
| Sentinel-6 | 13 cm | 9 cm |
| SWOT, its altimeter that looks straight down | 10 cm | 8 cm |

The buoys help every one of them. To be fair, we fitted all settings again for each row, with only that satellite and the buoys.

(gp-many-step-9)=
### Step 9: What isn't geostrophic

Uses [A4](#gp-many-a4).

Is the balance the whole story? We can ask the score, as in [Step 4](#gp-many-step-4). Without $g_u$ and $g_v$, so with the pure equation and some noise, it is 22 nats lower. The two extra maps have a size of 0.12 m/s and a width of 69 km, and they forget after four days. So about nine tenths of the variance of the current is the slope, and the rest is something else. We can think of a few things: the wind pushes the upper metres, the water in a tight bend also feels its own curvature, and our map of the height is too smooth to see a small eddy.

One more candidate is the buoy itself. Four of the thirteen had lost their drogue, and without it a buoy feels the wind and slides over the water. If this mattered here, they would be harder to predict. They are not: the error is 0.15 m/s without a drogue and 0.17 m/s with one. (They were in slower water, so this is not a proof that they are fine. In a windy place we would give them their own noise.)

:::{admonition} When you don't have the height
:class: tip dropdown

Sometimes there are only currents, for example from a coastal radar. Then nobody measures $\eta$, but you can still say that there **is** such a map. The current is then a turned slope of a hidden streamfunction, and every draw is free of divergence: no water piles up anywhere. If you use the plain slope instead, the field is free of rotation. In kernellib these are `DivergenceFree` and `CurlFree`, and `Helmholtz` is the sum of both. [Tutorial 15.3](#gp-winds) is about them.
:::

## What this tie taught us

An equation is the best tie that you can have. It has nothing to fit, it holds where there is no buoy, and it works in both directions. All it asks for is a kernel with enough derivatives, and a small map for everything that the equation leaves out.

But both ties so far were **linear**: a multiple in Part 2 and a derivative in this one. This is what kept everything Gaussian. The temperature was not happy with that, since one number for the whole box was too simple. [Part 4](#gp-many-stacked) lets the link itself be unknown.
