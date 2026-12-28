---
title: "16.1 · The layers: the edge of the sea ice"
subtitle: "Gaussian processes · stacked"
short_title: "16.1 The layers"
description: "Open water is 0 % ice, the pack is 100 %, and the way from one to the other is short. A smooth Gaussian process has a hard time with this. Put a second one on top of it, and the first one can learn where the edge is and the second one how steep it is. We write each layer in two ways, with inducing points and with random waves, and look at what this does to the error bars."
label: "gp-layers"
date: "2026-12-28"
keywords: ["Gaussian processes", "deep Gaussian processes", "inducing points", "random Fourier features", "variational inference", "Bayesian neural networks", "sea ice", "Svalbard", "pyrox"]
abbreviations:
  GP: Gaussian process
  KL: Kullback–Leibler divergence
---

+++ {"part": "abstract"}

A deep GP is a function of a function, and both are GPs. We use it for the edge of the sea ice near Svalbard, where the share of ice jumps from 0 to 100 %. With 200 readings, two layers are wrong by 4.6 % of ice on average and one smooth layer by 5.4 %, and the error bars get much better too. Then we open a layer. It's a linear regression on a list of columns, and you can choose the columns: inducing points or random waves. This is not a detail. Points tell the next layer what they have missed, and waves don't, and in the first layer this costs almost half of the log score. And there is a surprise at the end: one layer with an S-curve that we wrote down by hand is better than two layers that had to learn it.

+++

(gp-layers-problem)=
## The problem

In [chapter 15](#gp-winds) we had many functions side by side, and all ties between them were linear. Now we put one function *into* another one. We did this once already: in [Part IV's opening](#gp-many-step-12) a map of the sea level went into a curve that gives the temperature. There, both functions had their own readings. In this chapter only the last one has.

### Running example: The edge of the ice

In March the sea ice around Svalbard is about as large as it gets. A warm current keeps the west coast open, and to the east the edge goes down into the Barents Sea. Satellites see how much of the sea is ice, and NOAA makes a map of it every day [@huang2021].

We take a square of 2,000 km around Svalbard on 15 March of ten years, 2015 to 2024. From each map we pick 200 cells at random and hide the rest. It's a stand-in for reports from ships. We know the truth everywhere, so we can check. **Where is the ice between the readings?**

::::{figure}
:label: fig-gp-layers-map

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "Left, a map of the sea around Svalbard with ice in the north and open water in the south and west, and 200 dots. Right, the share of ice along a line to the north: zero, then a steep rise to nearly one hundred percent. The smooth model rises more slowly and swings below zero and above one hundred percent, two layers follow the step"
}
:::

15 March 2020. Choose a model, and look at the section along the dashed line.
::::

Look at the smooth layer along the line. It has two problems, and they are the same problem. A stationary kernel has one length for the whole map. Here nearly nothing happens for 700 km, and then everything within 100. If the length fits the edge, the model has wide error bars over the open water, where it should be bored. If it fits the open water, the edge gets washed out.

:::{dropdown} Code: 220 readings of 15 March 2020

One map, small enough to type it in. From NOAA's OISST, version 2.1.

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import optax
import pyrox_gp as px
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
# 15 March 2020: km to the east and to the north of 76 N 20 E on an equal-area map, and how much of the sea is ice [%]
READINGS = """
-766 -340 0; -293 183 0; 687 360 93; 256 -527 0; -410 566 99; -650 667 97; -822 447 99; -792 426 100; 452 -635 0; -15 209 92; -959 102 94; 444 831 99;
-576 -231 0; -580 35 0; 59 126 84; 149 217 99; -484 -142 0; -840 -639 0; -471 -632 0; 30 -458 0; 654 280 89; -46 -375 0; -200 -337 0; -259 -554 0;
-349 -203 0; 4 -181 51; -466 716 97; 322 133 97; 400 -334 0; 660 474 96; -257 -162 0; 536 -359 0; -482 568 99; 468 440 99; 358 817 98; 336 -403 0;
-429 424 98; -700 336 100; -120 521 99; -123 -733 0; 468 685 97; -544 -529 0; -113 -734 0; 117 18 92; 808 577 95; 263 177 99; -256 148 0; 68 990 99;
316 217 100; -365 -904 0; -498 -282 0; 37 14 98; 378 146 98; 304 884 99; -561 -60 0; -82 -457 0; 432 45 82; 209 535 97; 273 -328 0; -653 -116 0; -279
814 100; 736 -676 23; -654 535 99; 791 563 95; 435 958 99; 908 338 61; -321 985 99; 664 -81 0; 342 -204 0; 856 -543 0; -315 -434 0; 926 -269 0; 663
316 93; -41 98 97; 414 659 99; 741 137 17; 907 -673 23; 945 -69 0; 393 208 99; -918 -334 0; 743 632 96; 430 955 99; 385 -535 0; -259 318 0; -713 -61
0; 274 -524 0; -349 874 99; -456 169 0; -377 -986 0; 226 2 39; 55 682 99; 414 -586 0; 561 451 98; -980 -49 0; -544 -154 0; -679 420 100; -378 -395 0;
-933 -602 0; 860 -115 0; -425 -499 0; -313 503 97; 434 -69 29; -392 -872 0; -931 -572 0; -572 -115 0; -965 -527 0; 654 -234 0; -734 -705 0; 439 -525
0; 504 274 99; 103 -94 30; 439 894 99; -620 -187 0; 332 -432 0; -614 384 99; -865 273 99; -171 641 100; -305 -13 0; -340 -599 0; 740 492 95; 9 153 97;
-556 -468 0; 849 -754 18; 484 -84 0; -842 498 91; 851 690 97; 86 545 98; -249 -331 0; 538 168 95; 732 226 59; -997 -573 0; 326 -122 0; 304 -548 0; 517
-621 0; 878 490 25; -110 -678 0; -785 -89 0; -281 874 99; -755 -669 0; 324 448 97; -974 462 0; 180 699 99; -256 -610 0; 65 600 98; 865 -540 0; 951 516
44; -48 -486 0; -908 -732 0; -225 567 99; -105 743 99; -526 818 99; -828 -162 0; 163 246 99; -95 -67 54; -526 923 98; 781 -61 0; 855 -514 0; -274 -524
0; -254 631 99; 552 -641 0; 431 248 99; -720 -593 0; -516 987 91; 272 578 98; 669 -984 59; -692 -368 0; -186 390 48; 617 -334 0; -718 648 96; 229 -530
0; -590 159 25; 739 -80 0; -550 -412 0; -237 917 100; -759 -253 0; -750 -346 0; -499 607 99; 931 -451 0; 493 270 99; 217 794 98; 802 720 97; -452 463
99; -671 -78 0; 329 -178 0; -945 -926 0; -673 -286 0; -563 -867 0; -886 -349 0; -108 799 99; -995 -544 0; -109 -177 0; 988 -819 59; -917 -699 0; 825
183 0; 193 816 99; -285 -411 0; 878 -353 0; 348 812 98; 299 213 100; 645 338 95; -886 -441 0; -221 882 100; 955 -191 0; -783 -542 0; -11 -125 62; -325
478 94; -346 842 99; -950 196 99; 282 409 98; 770 -4 0; 375 290 99; 115 -288 0; 459 941 99; 263 -442 0; 280 964 99; -626 53 0; -812 440 99; -687 360
99; -992 440 0; 121 325 98
"""
rows = np.array([row.split() for row in READINGS.split(";")], float)
x, ice = jnp.asarray(rows[:, :2] / 1000), rows[:, 2]  # places in 1000 km
old, new = slice(0, 160), slice(160, None)  # 160 readings to learn from, 60 to judge
mean, spread = ice[old].mean(), ice[old].std()
y = jnp.asarray((ice - mean) / spread)
print(f"open water: {(ice < 15).mean():.0%}, ice: {(ice > 80).mean():.0%}, something between: {((ice >= 15) & (ice <= 80)).mean():.0%}")
```
:::

(gp-layers-idea)=
## The idea

**ELI5: a crumpled map.** You have a smooth pencil line on a sheet of paper, and you need a sudden jump. You can't draw one, your hand is too slow. But you can fold the paper first. If you fold it exactly along the edge of the ice, a slow line on the folded sheet is a jump on the flat one. The first layer folds, the second layer draws.

:::{prf:algorithm} A stack of two layers
:label: gp-layers-alg

**Input:** places $\mat{X}$, readings $\vect{y}$, and the kind of each layer: points or waves.

1. For each layer, write its columns: how much of each unit an input gets ([Step 1](#gp-layers-step-1)).
2. Give each unit a weight with a mean and a covariance. In a layer of points, also keep the variance that the points miss.
3. Send each place through the first layer. Out comes a number with an error bar. Draw one value from it and send it on ([Step 2](#gp-layers-step-2)).
4. Compare what comes out with the reading, subtract the KL divergences of the weights, and take a step uphill. Repeat 2,000 times.

**Output:** for a new place, a handful of ways through the stack, each with a mean and a variance.
:::

(gp-layers-model)=
## The model

:::{prf:assumption} A function of a function
:label: gp-layers-a1
:enumerator: A1

$$
f(\vect{x}) = f_2 \big( f_1(\vect{x}) \big), \qquad f_1(\vect{x}) = \vect{a}^\top \vect{x} + g(\vect{x})
$$ (gp-layers-eq-stack)

The first layer makes one hidden number $h = f_1(\vect{x})$ from each place. Its linear part is there from the start, and $g$ bends it.
:::

:::{prf:assumption} Both are GPs
:label: gp-layers-a2
:enumerator: A2

$$
g \sim \mathcal{GP}(0, k_1), \qquad f_2 \sim \mathcal{GP}(0, k_2)
$$ (gp-layers-eq-gps)

Both kernels are Matérn-3/2, with their own lengths and sizes. $f_1$ and $f_2$ are independent before we see data.
:::

:::{prf:assumption} Noise
:label: gp-layers-a3
:enumerator: A3

$$
y_n = f(\vect{x}_n) + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma^2)
$$ (gp-layers-eq-noise)

:::

:::{prf:assumption} The posterior keeps the layers apart
:label: gp-layers-a4
:enumerator: A4

$$
q(\vect{w}_1, \vect{w}_2) = \mathcal{N}(\vect{m}_1, \mat{S}_1) \, \mathcal{N}(\vect{m}_2, \mat{S}_2)
$$ (gp-layers-eq-guide)

The weights of a layer (see [Step 1](#gp-layers-step-1)) are Gaussian and may depend on each other, but not on those of the other layer. This is an approximation. The sampling is from @salimbeni2017.
:::

$f$ itself is **not** a GP any more. $f_2$ is Gaussian for a given input, but its input is random. So no kernel, no exact answer, and no evidence that we could write down.

(gp-layers-step-1)=
### Step 1: A layer is a regression

Uses [A2](#gp-layers-a2).

Forget the stack for a moment and take one layer. We always write it like this:

$$
f(h) = \vect{u}(h)^\top \vect{w} + r(h), \qquad \vect{w} \sim \mathcal{N}(\vect{0}, \mat{I})
$$ (gp-layers-eq-layer)

There is a list of columns $\vect{u}$, a weight for each one, and a rest $r$. With $q(\vect{w}) = \mathcal{N}(\vect{m}, \mat{S})$ we get the mean and the variance of the output at once:

$$
\mu(h) = \vect{u}^\top \vect{m}, \qquad v(h) = \underbrace{\vect{u}^\top \mat{S} \, \vect{u}}_{\text{what the weights know}} + \underbrace{k(h, h) - \vect{u}^\top \vect{u}}_{\text{the rest}}
$$ (gp-layers-eq-moments)

This is the same for both kinds. Only the columns are different.

**Inducing points.** We choose $M$ places $\mat{Z}$, and the weights are the whitened values of $f$ there, as in [10.4](#gp-whitened):

$$
\vect{u}(h) = \mat{L}^{-1} k(\mat{Z}, h), \qquad \mat{L} \mat{L}^\top = k(\mat{Z}, \mat{Z})
$$ (gp-layers-eq-points)

A column is large near the points and goes to zero far away. The rest is what the points can't say about $f(h)$. It's zero at a point, and the full $k(h, h)$ far from all of them.

**Random waves.** We draw $F$ frequencies from the spectrum of the kernel, as in [9.4](#gp-features):

$$
\vect{u}(h) = \sqrt{\tfrac{k(h, h)}{F}} \, \big[ \cos(\omega_1 h), \sin(\omega_1 h), \ldots, \cos(\omega_F h), \sin(\omega_F h) \big]
$$ (gp-layers-eq-waves)

Since $\cos^2 + \sin^2 = 1$, we have $\vect{u}^\top \vect{u} = k(h, h)$ for any number of waves. **So the rest is zero, always.** This sounds great, but it's the opposite. The prior was replaced by one with $2F$ weights, and the layer has no idea that something is missing.

::::{figure}
:label: fig-gp-layers-layer

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "layer",
  "alt": "Readings of the share of ice against the hidden number, with the exact GP as dashed lines. With few inducing points a green band around the curve shows what the points miss, and it disappears as points are added. With 4 waves there is no such band, the curve is nearly a straight line and its range is almost zero"
}
:::

The second layer alone, on 25 of the readings, computed in your browser. Switch between the two kinds, and then add weights.
::::

With 4 points the curve is too stiff, but the green band says so. With 4 waves it's nearly a straight line, it misses many of the readings, and it's very sure of itself. From about 20 weights on, both are close to the exact GP wherever there are readings. In one dimension that's easy. The first layer has two inputs, and there it isn't.

:::{dropdown} Code: the two layers

Both have the variance of the kernel. We set the covariance of the weights to zero, as if we knew them, and look at what's left.

```python
kernel = kl.Matern(lengthscale=0.5, variance=1.0, nu=1.5)
points = px.InducingLayer.init(px.SparseGPPrior(kernel, Z=x[old][:40]), out_features=1)
waves = px.RandomFeatureLayer.init(jax.random.key(0), kernel, in_features=2, out_features=1, num_features=20)

for name, layer in {"40 points": points, "40 waves": waves}.items():
    _, var = layer(x[new])  # weights at their prior: the variance should be 1 everywhere
    no_weights = px.WhitenedGuide(layer.guide.mean, 0 * layer.guide.scale_tril)
    rest = type(layer)(**{**vars(layer), "guide": no_weights})(x[new])[1]  # what is left if we know every weight
    print(f"{name}: variance {var.min():.2f} to {var.max():.2f}, of which the weights don't explain {rest.max():.2f} at the most")
```
:::

(gp-layers-step-2)=
### Step 2: Stack them

Uses [A1](#gp-layers-a1), [A3](#gp-layers-a3) and [A4](#gp-layers-a4).

The output of the first layer is $\mathcal{N}(\mu_1, v_1)$. We draw from it and use the draw as the input of the second:

$$
h_n = \vect{a}^\top \vect{x}_n + \mu_1(\vect{x}_n) + \sqrt{v_1(\vect{x}_n)} \, \epsilon_n, \qquad \epsilon_n \sim \mathcal{N}(0, 1)
$$ (gp-layers-eq-sample)

One number for each reading is enough, since each reading only needs its own $h_n$ and not the whole function. Now everything goes into the usual lower bound of the evidence:

$$
\mathcal{L} = \sum_{n=1}^{N} \mathbb{E}_{h_n} \big[ \mathbb{E}_{f_n \mid h_n} \log \mathcal{N}(y_n \mid f_n, \sigma^2) \big] - \sum_{l=1}^{2} \mathrm{KL}\big[ q(\vect{w}_l) \,\|\, \mathcal{N}(\vect{0}, \mat{I}) \big]
$$ (gp-layers-eq-bound)

The inner average has a formula, because $f_n$ is Gaussian for a given $h_n$. The outer one we sample. What else you can do with it is the topic of [16.2](#gp-between). For now one random draw for each reading and each step is fine.

What did it learn? The hidden number has no unit and we never told the model what it should be:

::::{figure}
:label: fig-gp-layers-two

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "two",
  "alt": "Left, a map of the hidden number. It is flat over the open water and over the ice and changes quickly along the edge. Right, the share of ice against the hidden number: zero below 0, a steep rise between 0 and 0.6, and nearly one hundred percent above. On the far left the curve rises again to 60 percent"
}
:::

The two layers for 15 March 2020. Point at the map and see where you are on the curve.
::::

**It's the distance to the ice edge**, more or less, but only where it matters. Far from the edge the first layer hardly moves, and the second one is flat as well. Together this gives open water with a small error bar, and right beside it a step.

The left end of the curve is funny. It goes up again, to 60 %. There is a second, small patch of ice in the southeast corner, in the mouth of the White Sea. It's on the wrong side of the open water, so the hidden number would have to come back up there. The model has found it easier to go on down and to bend the curve. So don't read too much into hidden numbers: you can flip their sign, stretch them, and the second layer undoes it.

:::{dropdown} Code: learn the two layers

About ten seconds on a laptop. All settings are numbers without limits, so sizes and lengths are exponentials.

```python
uphill = np.linalg.lstsq(np.c_[x[old], np.ones(160)], np.asarray(y[old]), rcond=None)[0][:2, None]
uphill = jnp.asarray(uphill / np.linalg.norm(uphill))  # the direction in which the ice gets more
start = dict(
    first=dict(points=x[old][:60], length=jnp.zeros(2) - 0.7, size=jnp.array(-2.3), mean=jnp.zeros((1, 60)), scale=0.01 * jnp.eye(60)[None], linear=uphill),
    second=dict(points=jnp.linspace(-1.5, 1.5, 20)[:, None], length=jnp.zeros(1) - 0.7, size=jnp.array(0.0), mean=jnp.zeros((1, 20)), scale=jnp.eye(20)[None]),
    noise=jnp.array(-4.6),
)


def layer(p):
    prior = px.SparseGPPrior(kl.Matern(jnp.exp(p["length"]), jnp.exp(p["size"]), nu=1.5), Z=p["points"], jitter=1e-5)
    return px.InducingLayer(prior, px.WhitenedGuide(p["mean"], p["scale"]), p.get("linear"))


def loss(p, key):
    deep = px.DeepGP([layer(p["first"]), layer(p["second"])])
    return -px.deep_gp_elbo(deep, px.GaussianLikelihood(jnp.exp(p["noise"])), x[old], y[old], key) / 160


adam = optax.adam(optax.cosine_decay_schedule(0.02, 1500, 0.05))


@jax.jit
def learn(p, keys):
    def step(carry, key):
        slope = jax.grad(loss)(carry[0], key)
        change, state = adam.update(slope, carry[1])
        return (optax.apply_updates(carry[0], change), state), None

    return jax.lax.scan(step, (p, adam.init(p)), keys)[0][0]


p = learn(start, jax.random.split(jax.random.key(0), 1500))
deep = px.DeepGP([layer(p["first"]), layer(p["second"])])


def judge(name, m, v):
    """Means and variances of the hidden cells, a row for each way through the stack."""
    m, sd = mean + spread * np.asarray(m), spread * np.sqrt(np.asarray(v))
    density = np.mean(np.exp(-0.5 * ((ice[new] - m) / sd) ** 2) / sd / np.sqrt(2 * np.pi), 0)
    print(f"{name}: wrong by {abs(m.mean(0) - ice[new]).mean():.1f} % of ice, log score {np.log(100 * density).mean():.2f}")


ways, var = deep.propagate(x[new], jax.random.normal(jax.random.key(1), (30, 60, 1)))
judge("two layers", ways[..., 0], var[..., 0] + jnp.exp(p["noise"]))
```
:::

:::{dropdown} Code: one smooth layer, and a look at the hidden number

```python
def evidence(s):
    prior = px.GPPrior(kl.Matern(jnp.exp(s[:2]), jnp.exp(s[2]), nu=1.5), x[old])
    return -prior.log_marginal(y[old], jnp.exp(s[3]) + 1e-5)


s = jnp.asarray(minimize(jax.jit(jax.value_and_grad(evidence)), [-0.7, -0.7, 0.0, -4.6], jac=True, method="L-BFGS-B").x)
prior = px.GPPrior(kl.Matern(jnp.exp(s[:2]), jnp.exp(s[2]), nu=1.5), x[old])
m, v = prior.condition(y[old], jnp.exp(s[3])).predict(x[new])
judge("one smooth layer", m[None], v[None] + jnp.exp(s[3]))

hidden = np.array(deep.layers[0](x)[0][:, 0])
hidden *= np.sign(np.corrcoef(hidden, ice)[0, 1])  # its sign means nothing
for low, high in ((0, 15), (15, 80), (80, 101)):
    there = (ice >= low) & (ice < high)
    print(f"ice from {low} to {min(high, 100)} %: hidden numbers from {np.quantile(hidden[there], 0.1):.2f} to {np.quantile(hidden[there], 0.9):.2f}")
```

Sixty cells are few, and most of them are in open water or in the pack, where everybody is right. The figure in [the test](#gp-layers-test) has 4,000 cells on ten maps.
:::

(gp-layers-step-3)=
### Step 3: Why the linear part

Uses [A1](#gp-layers-a1) and [A2](#gp-layers-a2).

Why not simply $f_1 \sim \mathcal{GP}(0, k_1)$? Let's look at the prior. The slope of a stack is a product, by the chain rule:

$$
\frac{\mathrm{d} f}{\mathrm{d} x} = f_L'(h_{L-1}) \cdots f_2'(h_1) \, f_1'(x)
$$ (gp-layers-eq-chain)

For a kernel of length and size one (RBF), each factor is a standard normal number $z$. On average, its square is 1, so nothing seems to happen. But the typical size of a product is decided by the average of the logarithm:

$$
\mathbb{E}[\log |z|] = -0.635 \quad \Rightarrow \quad \text{each layer multiplies a typical slope by } e^{-0.635} = 0.53
$$ (gp-layers-eq-log)

After ten layers this is a factor of 570. The function is flat nearly everywhere, and since the average square is still 1, it has to make up for it in a few places, with jumps [@duvenaud2014].

::::{figure}
:label: fig-gp-layers-depth

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "depth",
  "alt": "One random function. With one layer it is a smooth curve. With more layers of mean zero it becomes a staircase of flat pieces and jumps. If every layer only changes its input a little, it stays a curve that goes up"
}
:::

Draws from the prior of a stack with up to ten layers, computed in your browser. Go to 6 layers, then switch.
::::

If a function has forgotten its input after three layers, no fourth layer can bring it back. With a linear part, each layer starts as "do nothing" and only learns the change. If you know residual networks, it's the same trick for the same reason.

In our example you see it already with two layers. Without the linear part the error of two layers goes from 4.6 % to 6.4 %, worse than one smooth layer. With five layers it's 12.3 %, and 4.7 % with it.

:::{dropdown} Code: the typical slope, layer by layer

```python
def draw(depth, linear, key, n=201):
    """One function of the prior after each layer, on a line from -2 to 2."""
    line = h = jnp.linspace(-2.0, 2.0, n)
    layers = []
    for k in jax.random.split(key, depth):
        K = kl.RBF(1.0, 0.1 if linear else 1.0)(h[:, None], h[:, None]) + 1e-8 * jnp.eye(n)
        h = linear * h + jnp.linalg.cholesky(K) @ jax.random.normal(k, (n,))
        layers.append(jnp.abs(jnp.diff(h) / (line[1] - line[0])))
    return jnp.stack(layers)


for linear in (False, True):
    slopes = jax.vmap(lambda k: draw(10, linear, k))(jax.random.split(jax.random.key(0), 100))
    middle, square = jnp.median(slopes, (0, 2)), (slopes**2).mean((0, 2))
    print("with" if linear else "without", "the linear part:", ", ".join(f"{d} layers, typical slope {middle[d - 1]:.3f}" for d in (1, 2, 3, 5)))
```

The numbers are 0.62, 0.37, 0.19 and 0.04 without the linear part. That's a factor of about 0.53 for each layer, as the formula says. (After more layers you only see the small number on the diagonal.) With it, they stay near one.
:::

(gp-layers-step-4)=
### Step 4: It's a network

Uses [A4](#gp-layers-a4).

Two layers of equation {eq}`gp-layers-eq-layer`, one after the other. Draw it, and you've seen the picture before:

::::{figure}
:label: fig-gp-layers-net

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "net",
  "alt": "A network. Two input nodes for the place are connected to a column of units, these to one hidden number, that to a second column of units and those to the share of ice. A dashed line carries the linear part around the first column. With inducing points, an arrow with the rest enters at the hidden number and at the output. With waves there is no such arrow"
}
:::

The same stack as a network. The blue lines are the weights, and each has an error bar.
::::

With waves, it's exactly a Bayesian neural network: cosines and sines as activations, random and fixed weights into the units, learned Gaussian weights out of them, and a narrow layer in the middle [@cutajar2017]. In [pyrox-nn](../nn/neural-network-uncertainty.md) this is `DeepVSSGP`, where the frequencies are uncertain too ([the notebook](../notebooks/deep_random_fourier_features.ipynb)). With points, it's a network whose units answer near a point, and with one more thing that networks don't have: the green arrow.

(gp-layers-test)=
## Does it hold?

Ten maps, 200 readings each, and 4,000 other cells to judge. Each layer has 80 weights, except that a layer of points with only one input gets by with 20.

::::{figure}
:label: fig-gp-layers-kinds

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "Log scores of eight models on ten maps. The average is 0.86 for one exact layer, 1.44 for one layer in an S-curve, 1.23 for points then points, 1.20 for points then waves, 0.65 for waves then points and 0.72 for waves then waves"
}
:::

Every dot is a map, every bar the average. All numbers come from the report.
::::

| | Average error | Log score | 90 % ranges that hold |
|---|--:|--:|--:|
| one layer, exact GP | 5.4 % | 0.86 | 90 % |
| one layer, 80 points | 6.7 % | 0.76 | 91 % |
| one layer, 40 waves | 12.8 % | 0.33 | 87 % |
| **points, then points** | **4.6 %** | **1.23** | 94 % |
| points, then waves | 4.7 % | 1.20 | 93 % |
| waves, then points | 6.2 % | 0.65 | 88 % |
| waves, then waves | 6.0 % | 0.72 | 88 % |
| one layer in an S-curve | 4.4 % | 1.44 | 93 % |

- **Two layers beat one.** The log score goes up by 0.37 for each cell. It is better on all ten maps.
- **What counts is the first layer.** Points there give 1.2, waves 0.7, and the second layer doesn't care. The first layer has two inputs and a lot of map to cover. 40 waves are too few for this, and they don't tell the second layer. A wrong hidden number with a small error bar is the worst that you can send on.
- **More weights help the points and not the waves.** From 20 to 80 weights, points go from 0.91 to 1.23. Waves stay at 0.7.
- **More layers don't help.** Three layers get 1.22 and five get 1.17, for two and three times the time. Two hidden numbers instead of one: 1.25, so nothing either.

### The S-curve

And the last row? It's *one* GP, but we put it into a curve that we typed in, $1 / (1 + e^{-f})$. This is a stack too, only that somebody has already told us the second layer. It is better than everything that we learned.

::::{figure}
:label: fig-gp-layers-counts

:::{anywidget} figures/layers.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "Average error and log score against the number of readings, from 50 to 400. The error of one smooth layer falls from 12.0 to 3.9 percent, of two layers from 10.2 to 3.7 and of the S-curve from 9.2 to 3.6. The log score goes from minus 0.10 to 1.16, from 0.58 to 1.34 and from 1.19 to 1.44"
}
:::

With 50 readings the S-curve is far ahead. With 400 two layers have nearly learned it.
::::

**If you know the second layer, write it down.** A share is between 0 and 1, and everybody knows this before the first reading. A deep GP is for when you suspect that there's a curve like this but can't say which one. It gets there with enough data. With 100 readings, two layers are about as good (1.06) as one smooth layer with 400 (1.16).

(gp-layers-cost)=
## What it costs

For $N$ readings, $M$ weights in a layer and $S$ draws:

| What | Work for one step | Here |
|---|---|--:|
| one exact layer | $\mathcal{O}(N^3)$ | 2 s for the whole fit |
| a layer of points | $\mathcal{O}(S N M^2 + M^3)$ | |
| a layer of waves | $\mathcal{O}(S N M^2)$ | |
| two layers, 2,000 steps | the sum of both | 9 s on one core |

Nothing here has $N^3$, so you can take mini-batches, and the data can be as large as you want. That's the real reason why people use the waves: no matrix to factorise, only products, which is what a GPU likes. With a full covariance for the weights, as we have it here, this advantage is small.

(gp-layers-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-layers-a1) | the function is simply smooth | two layers and one layer score the same | one layer, it's exact and has fewer settings |
| [A1](#gp-layers-a1), one hidden number | the function has two reasons to change | a second layer with strange turns, like our White Sea | more hidden numbers (`out_features=2`) |
| [A2](#gp-layers-a2), waves | few waves, two inputs or more | ranges that hold too rarely, 88 % here | points, or many more waves |
| [A4](#gp-layers-a4) | few readings | another start gives another answer | several starts, compare their bounds |

About the last one: for all fits we start $\vect{a}$ in the direction in which the ice increases. In our first tries it started somewhere, and on some maps the model stayed there.

(gp-layers-which)=
## Which one to use

| Your problem | Take |
|---|---|
| smooth everywhere | one GP, [Part I](#gp-ch1) |
| there's a limit, a share or a category, and you know the curve | one GP and a likelihood, [chapter 11](#gp-zoo) |
| flat here and steep there, and you don't know why | two layers, `InducingLayer` first |
| the same, with more than a handful of inputs and a GPU | `RandomFeatureLayer`, with as many waves as you can pay |
| more than two layers | first check that two are better than one |

If you remember one thing: **a layer has to tell the next one what it doesn't know.** Inducing points do this for free.

(gp-layers-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$ | a place on the map | $\mathbb{R}^{2}$ | 1000 km |
| $h$ | hidden number, the output of the first layer | $\mathbb{R}$ | — |
| $y$, $\varepsilon$ | share of ice (scaled to mean 0 and variance 1), and its noise | $\mathbb{R}$ | — |
| $f_1$, $f_2$, $f$ | first layer, second layer, both together | $\mathbb{R}$ | — |
| $\vect{a}$, $g$ | the linear part and the bent part of $f_1$ | $\mathbb{R}^{2}$, $\mathbb{R}$ | 1/(1000 km), — |
| $k_1$, $k_2$ | kernels of the two layers | $\mathbb{R}$ | — |
| $\vect{u}$, $\vect{w}$ | columns of a layer, and their weights | $\mathbb{R}^{M}$ | — |
| $r$ | the rest that the columns miss | $\mathbb{R}$ | — |
| $\vect{m}$, $\mat{S}$ | mean and covariance of the weights | $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | — |
| $\mu$, $v$ | mean and variance of the output of a layer | $\mathbb{R}$ | — |
| $\mat{Z}$ | inducing points | $\mathbb{R}^{M \times D}$ | as the input |
| $\omega$ | a random frequency | $\mathbb{R}^{D}$ | 1 / input |
| $\epsilon$ | the number that we draw between the layers | $\mathbb{R}$ | — |
| $\sigma$ | noise of a reading | $\mathbb{R}_{>0}$ | — |
| $N$, $M$, $F$, $S$, $L$ | readings, weights, waves, draws, layers | 200, 80, 40, 1, 2 | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/gp-ice-edge/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-ice-edge).
