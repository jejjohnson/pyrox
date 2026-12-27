---
title: "2 · The mean: a trend you don't know"
subtitle: "Gaussian processes · what else don't you know?"
short_title: "The mean"
description: "A trend with unknown coefficients next to a Gaussian process: how to integrate it out, why a plain line is too sure of itself, and what happens when the trend and the Gaussian process compete for the same data."
label: "gp-unknowns-prior"
date: "2026-12-24"
keywords: ["Gaussian processes", "universal kriging", "trend", "Argo", "pyrox"]
abbreviations:
  GLS: Generalised least squares
---

+++ {"part": "abstract"}

We said that the mean of the sea is a constant, and the readings disagree: it is warmer to the north. We give the mean a slope that we do not know, integrate it out in one line, and find that a plain line fit would have been four times too sure about it.

+++

In [Part 1](#gp-unknowns) we subtracted the average of the readings and let the Gaussian process explain everything else. That is fine in the middle of the data. Away from them the map falls back to the average, no matter if we look at the edge of Antarctica or at the open ocean. We know better than that, since water gets warmer when we go north. We just do not know by how much.

(gp-unknowns-step-2)=
### Step 2: Write down a trend with unknown coefficients

Replaces the constant mean of [A1](#gp-unknowns-a1).

:::{prf:assumption} A level and a slope that we don't know
:label: gp-unknowns-a3
:enumerator: A3

Let's assume the mean is a straight line in $h$, the distance north of 64° S in units of 100 km. We give its two coefficients a wide Gaussian prior:

$$
\mu(\vect{x}) = \beta_0 + \beta_1 h(\vect{x})
$$

$$
\beta_0 \sim \mathcal{N}(0, b^2)
$$

$$
\beta_1 \sim \mathcal{N}(0, s^2)
$$ (gp-unknowns-eq-trend)

with $b = 3$ °C and $s = 0.5$ °C per 100 km.
:::

:::{aside}
**A3 breaks** when the change is not a line but a step, as at a front. Then use a covariate that knows about the front (the depth of the water, or sea level), or a physical model as the mean.
:::

The prior is wide on purpose, but it is not nonsense. A slope of 0.5 °C per 100 km would mean 7 °C from one end of our map to the other, and the whole Weddell Sea at this depth fits in 4 °C. So it covers everything that we would believe, and a bit more.

(gp-unknowns-step-3)=
### Step 3: Integrate it out

Uses [A3](#gp-unknowns-a3).

Now we have two more unknowns, but we do not need a new algorithm. A line with Gaussian coefficients is itself a Gaussian process, because a sum of Gaussians is Gaussian. Its kernel is

$$
k_\mu(\vect{x}, \vect{x}') = b^2 + s^2 h(\vect{x}) h(\vect{x}')
$$ (gp-unknowns-eq-trend-kernel)

so we add it to the kernel of the sea and condition as always. We never have to choose $\beta_0$ and $\beta_1$. They are {term}`integrated out <Integrated out>`, and the error bar of the map now contains our doubt about them. If we do want to see the slope, it is one more Gaussian to condition:

$$
\mathbb{E}[\beta_1 \mid \vect{y}] = s^2 \vect{h}^\top \mat{A}^{-1} \vect{y}
$$

$$
\mathbb{V}[\beta_1 \mid \vect{y}] = s^2 - s^4 \vect{h}^\top \mat{A}^{-1} \vect{h}
$$ (gp-unknowns-eq-slope)

where $\vect{h} \in \mathbb{R}^{N}$ holds the distances north, and $\mat{A} \in \mathbb{R}^{N \times N}$ is the covariance of the readings, that is, the trend, the sea and the noise together. When $b$ and $s$ go to infinity this becomes generalised least squares, and the map is known as {term}`universal kriging <Universal kriging>` in geostatistics.

:::{dropdown} Code: the trend, and its slope in two ways

```python
# today (kernellib)
# b² + s² h h′ + k(d): a level and a slope with priors 𝒩(0, 3²) and 𝒩(0, 0.5²)
def open_kernel(size, width):
    trend = kl.Linear(variance=0.5**2, bias=3.0**2)
    return kl.Sum(kl.ActiveDims(trend, dims=(2,)), sea_kernel(size, width))


# user
# the slope β₁ and its standard deviation, °C per 100 km
# (N, 3) → (), ()
def slope_of(x, size, width, noise):
    K = open_kernel(size, width)(x, x) + noise**2 * jnp.eye(len(y))
    # Cov(β₁, y) = s² h
    cross = 0.5**2 * x[:, 2]
    weights = jnp.linalg.solve(K, cross)
    # 𝔼[β₁ ∣ y] = cᵀ K⁻¹ y,  𝕍[β₁ ∣ y] = s² − cᵀ K⁻¹ c
    return weights @ y, jnp.sqrt(0.5**2 - weights @ cross)


x = inputs(file_places)
beside_gp = slope_of(x, 0.722, 211.0, 0.0321)

# the plain line: y = β₀ + β₁ h + ε, errors all independent
design = jnp.stack([jnp.ones(len(y)), x[:, 2]], axis=1)
line, left_over, _, _ = jnp.linalg.lstsq(design, y)
spread = jnp.sum((x[:, 2] - x[:, 2].mean()) ** 2)
line_sd = jnp.sqrt(left_over[0] / (len(y) - 2) / spread)
print(f"plain line {line[1]:.3f} ± {line_sd:.3f}, with a GP", *beside_gp)
```
:::

(gp-unknowns-step-4)=
### Step 4: The trend and the Gaussian process compete

Uses [A3](#gp-unknowns-a3), and compares it with a plain line.

You could also fit a straight line first and give what is left to the Gaussian process. This is done a lot, and it goes wrong in an interesting way:

| | Slope, °C per 100 km north |
|:--|--:|
| A plain line through the readings | 0.033 ± 0.008 |
| The line next to a Gaussian process | 0.110 ± 0.031 |

::::{figure}
:label: fig-gp-unknowns-slope

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "slope",
  "alt": "Temperature at 300 m against the distance north of 64 degrees south, with a plain line and its narrow band, and the steeper line from the model with a Gaussian process and its wide band"
}
:::

Every dot is a profile. The orange line is a plain fit and the green one is the trend of the full model, both with two standard errors of the slope. Look at the vertical strings of dots: each is one patch of water, visited by a float that hardly moved.
::::

The two answers differ in both numbers, and they do so for one reason. The plain line believes that it has 270 independent readings. But a patch of this sea is a few hundred kilometres wide, and a float that reports four times from the same patch tells us once how warm it is. The Gaussian process knows this from the kernel, so it counts patches instead of readings, and there are not that many. This is why its error bar is four times larger. It also stops the crowded corners from pulling the line, so the slope itself changes.

The price is that the two parts now **compete**, which is also known as {term}`confounding <Confounding>`. A warm north can be a trend, or it can be one large warm patch that happens to lie in the north. Both explain the readings, and the data alone cannot separate them well. The score agrees: with a trend it is 175.0 nats and without one 174.9, so the readings do not prefer either of them. So we should not read 0.110 as a law of the Weddell Sea. What the model does give us is a map that leans on a trend where it has nothing better, and says how unsure it is of that.

:::{dropdown} The same problem with physics in the mean

Instead of a line you can use a simulator $\mathcal{M}(\vect{x}; \gvect{\phi})$ with a few unknown parameters $\gvect{\phi}$, and let the Gaussian process describe what the simulator gets wrong. The competition is then more serious. A flexible Gaussian process can explain the readings for **any** $\gvect{\phi}$, so the parameters end up with wide error bars or with wrong values [@kennedy2001]. What helps is a prior that says how wrong the simulator can be. [Tutorial 12.1](#gp-mean) is about this.
:::

## What this unknown taught us

A trend costs one more term in the kernel, so there is no reason to leave it out. In our map it changes little between the profiles, and more in the corners. Its slope is only as certain as the number of **independent** patches allows.

But we cheated. All of these numbers were computed with one size and one width for the sea, and Step 4 showed that the width decides how many readings we really have. So the next question is how well we know the width. [Part 3](#gp-unknowns-settings) opens the settings.
