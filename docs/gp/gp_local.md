---
title: "9.6 · Local GPs, neighbourhoods and experts"
subtitle: "Gaussian processes · a simpler prior"
short_title: "9.6 Local GPs"
description: "How high the Arctic sea ice stands above the water, from 175,185 radar readings in nine days. One small Gaussian process per window, how to put the windows together again, what the seams tell us, and why the finished map belongs to no single model."
label: "gp-local"
date: "2026-12-25"
keywords: ["Gaussian processes", "local kriging", "moving window", "product of experts", "Bayesian committee machine", "nested kriging", "sea ice freeboard", "CryoSat-2", "pyrox"]
---

+++ {"part": "abstract"}

If the table of all readings is too big, we can cut the map into windows and solve a small Gaussian process in each one. It is simple, it runs on many computers at once, and each window can have its own settings. A lot of maps of the ocean and the ice are made like this. But then we have many small answers and we want one map. We look at how to put them together, what goes wrong at the borders, and what we can't ask such a map any more. The example is the sea ice of the Arctic, seen by three radar satellites.

+++

(gp-local-problem)=
## The problem

The other pages of this chapter take one big Gaussian process and make its prior simpler, so that we can solve it. Here we do something more direct. We don't solve the big one at all. We solve many small ones.

There are two reasons why this can be a good idea:

1. **The table is too big.** Exact inference needs the covariance between all pairs of readings.
2. **The ocean is not the same everywhere.** One size, one reach and one noise for the whole Arctic is a strong assumption, and with small windows we don't need it.

The second reason is the more interesting one. The other pages give up something of the model that we meant. A local GP can have **more** freedom than this model.

### Running example: how high does the ice stand?

Sea ice floats, and about a tenth of it is above the water. If we measure this part, the {term}`freeboard <Freeboard>`, then we can say how thick the ice is. As a rule of thumb, 1 cm more freeboard is 10 cm more ice (without snow). So small errors matter here.

A radar altimeter measures the height of the ice and the height of the water in the cracks next to it. Three satellites did this in the winter of 2018 to 2019: CryoSat-2, Sentinel-3A and Sentinel-3B. We take the means over 5 km for the nine days around 1 March 2019. They were published with @gregory2024, and the data are free to download [@gregory2024data].

::::{figure}
:label: fig-gp-local-data

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the Arctic with the pole in the middle, coloured by the height of the ice above the water. The ice is high, 30 to 50 cm, in a band north of Greenland and Canada, and low, about 10 cm, towards Siberia and Alaska. The tracks of nine days fill the map, except for a round hole at the pole. One day alone leaves large gaps"
}
:::

The real readings, averaged over 20 km for this picture. The orange square is the patch where we check our methods, and the dashed line is one pass that we follow from close. Around the pole there is a hole, because no satellite comes there.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings in nine days | $N$ | 175,185 | — |
| Their covariance table | $\mat{A}$ | 246 | GB |
| Readings in the patch of 600 km | | 13,027 | — |
| Their covariance table | | 1.4 | GB |
| Mean and spread of the readings in the patch | | 16.2, 8.9 | cm |

The old ice north of Greenland and Canada was pushed together for years. It is high and rough. The ice near Siberia froze this winter, and it is low and flat. So where is the one reach that is right for both?

(gp-local-idea)=
## The idea

**ELI5: the ice reporters.** You want to know how the ice looks in the whole Arctic. One person can't read all the reports. So you send a hundred reporters, and each one gets a square, reads the reports from there, and writes one page. This is fast, because nobody has to wait for anybody. And the reporter in the north knows the thick ice, and the one near Siberia knows the thin ice.

Then you put the hundred pages on the floor, side by side. At the edges they don't match: here somebody writes 25 cm, and one step to the right somebody else writes 20 cm. You can let them talk about the edges, or paint over the edges. But there is one thing that you can't do any more. If you ask how sure we are about the **whole** Arctic, nobody can answer, because nobody has read everything.

:::{prf:algorithm} One GP per window
:label: gp-local-alg

**Input:** readings $\vect{y}$ at places $\mat{X}$, windows $1, \dots, J$, and how far a window may borrow readings from its neighbours, $h$.

1. For each window $j$, all at the same time if you like:
   1. Take the readings in the window and up to $h$ around it ([Step 1](#gp-local-step-1), [Step 3](#gp-local-step-3)).
   2. Fit the settings $\gvect{\theta}_j$ of this window ([Step 5](#gp-local-step-5)).
   3. Compute its mean $\mu_j$ and variance $v_j$ on its part of the map.
2. Put the windows together ([Step 4](#gp-local-step-4) or [Step 6](#gp-local-step-6)).

**Output:** a mean and an error bar for each place, **one place at a time**.
:::

This is an old idea. In geostatistics it is known as kriging with a moving window [@haas1990]. The maps of sea level that come from the altimeters are made with nearby readings only, and also maps of the temperature at depth from Argo floats [@kuusela2018]. For sea ice, @gregory2024 have done exactly what we do here, and they cut the time for one winter from 4,539 hours to 9 (with a GPU).

(gp-local-model)=
## The model

:::{prf:assumption} Inside a window, the ice is the same everywhere
:label: gp-local-a1
:enumerator: A1

Let's assume that in window $j$ the freeboard at place and day $\vect{x}$ is a mean $m_j$ plus a random part $f_j$, both in cm:

$$
f_j \sim \mathcal{GP}(0, k_j)
$$

$$
k_j(\vect{x}, \vect{x}') = \sigma_{f,j}^2 \left( 1 + \sqrt{3} r \right) \exp\left( -\sqrt{3} r \right), \qquad r^2 = \frac{d^2}{\ell_j^2} + \frac{(t - t')^2}{\tau_j^2}
$$ (gp-local-eq-kernel)

where $d$ is the distance in km, $t - t'$ the difference in days, $\sigma_{f,j}$ the size of the bumps, $\ell_j$ their reach and $\tau_j$ their memory.
:::

:::{aside}
**A1 breaks** where the border of the old ice goes through a window. Then one half is rough and the other one is flat. Use smaller windows there, or a kernel whose reach changes with the place.
:::

:::{prf:assumption} Each reading has its own noise
:label: gp-local-a2
:enumerator: A2

$$
y_n = m_j + f_j(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_{\varepsilon,j}^2)
$$ (gp-local-eq-reading)
:::

:::{aside}
**A2 breaks** along a pass. The height of the water between two cracks is interpolated, so readings next to each other share the same error. We come back to this [at the end](#gp-local-shared).
:::

:::{prf:assumption} What is far away has nothing to add
:label: gp-local-a3
:enumerator: A3

Let's assume that once we know the readings in the window and up to $h$ around it, all the others don't change the answer.
:::

:::{aside}
**A3 breaks** where the window itself has few readings, like in the hole at the pole. There the far ones are all we have.
:::

For now all windows have the **same** settings, so that the only thing we change is the cut. We fitted them on the patch: $\sigma_f = 5.7$ cm, $\ell = 205$ km, $\tau = 13.4$ days and $\sigma_\varepsilon = 7.2$ cm. The noise is larger than the bumps. This will be important in Step 3.

:::{dropdown} Code: download the ice

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)

# CryoSat-2, Sentinel-3A and Sentinel-3B, means of 5 km, 248 MB
SOURCE = (
    "https://zenodo.org/api/records/13218449/files/"
    "GPOD_5km_binned_freeboard_2018-2019.csv/content"
)
table = pd.read_csv(SOURCE)
# days from 1 March 2019, and the nine days around it
table["day"] = table["t"] - table.loc[table["date"] == 20190301, "t"].iloc[0]
table = table[table["day"].abs() <= 4]
print(len(table))  # 175185

# the patch: 600 km × 600 km, places in km from its lower left corner
place = table[["x", "y"]].to_numpy() / 1e3 - np.array([-900.0, 500.0])
inside = ((place >= 0) & (place < 600)).all(axis=1)
# (x, y, day)
# (N, 3)
X = np.column_stack([place[inside], table["day"][inside]])
# height above the water, cm
# (N,)
height = 100 * table["freeboard"].to_numpy()[inside]
print(len(height))  # 13027
```
:::

(gp-local-step-1)=
### Step 1: Only look at what is near

Uses [A1](#gp-local-a1), [A2](#gp-local-a2) and [A3](#gp-local-a3).

There is no new equation here. We take the usual one, and we only put in the readings of window $j$. Let $\vect{y}_j \in \mathbb{R}^{N_j}$ be these readings without their mean, $\mat{A}_{jj} \in \mathbb{R}^{N_j \times N_j}$ their covariance with the noise, and $\vect{k}_{*j} \in \mathbb{R}^{N_j}$ the covariance of a place $\vect{x}_*$ with them:

:::{important} One window
$$
\mu_j(\vect{x}_*) = \vect{k}_{*j}^\top \mat{A}_{jj}^{-1} \vect{y}_j
$$

$$
v_j(\vect{x}_*) = \sigma_f^2 - \vect{k}_{*j}^\top \mat{A}_{jj}^{-1} \vect{k}_{*j}
$$ (gp-local-eq-window)
:::

If all settings are the same, then this is an honest posterior. It is what the big GP would say if it had only seen these readings. More readings can only make the variance smaller, so $v_j$ is never below the variance from all the readings. A window that has read less is less sure, and it tells us.

And it is fast, since the cost grows with the third power. With $J$ windows of $N / J$ readings each:

$$
J \cdot \frac{1}{3} \left( \frac{N}{J} \right)^3 = \frac{1}{J^2} \cdot \frac{N^3}{3}
$$ (gp-local-eq-cost)

So for nine windows it is 81 times less work. This is a lot for something that needs no new mathematics.

(gp-local-step-2)=
### Step 2: Cut

Uses [Step 1](#gp-local-step-1).

The first way to make one map: every place belongs to one window, and we take the answer of this window. Let's follow one pass from close. It starts near the pole and ends in the high ice north of Canada, and we cut it into five windows of 250 km. The dots are means over 25 km. So they have less noise than single readings, 4.5 cm, and this pass has larger bumps, 11 cm.

::::{figure}
:label: fig-gp-local-windows

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "windows",
  "alt": "Freeboard along 1,250 km of one satellite pass, 48 dots that rise from 12 cm to a peak of 52 cm at 1,000 km. Five blue curves, one per window of 250 km, follow the dots. At the borders they don't meet, with a step of 5.5 cm at 500 km. A dashed curve shows the answer from all readings"
}
:::

Each window has only seen its own dots. The bars get wide at every border, because half of the neighbours are missing. Then drag the slider and let the windows borrow readings from each other.
::::

At 500 km the left window says one thing and the right window another one, and they are 5.5 cm apart. For the thickness this is half a metre of ice, between two places that touch each other. There is no wall in the ice at this place. It is us.

Now the surprise. This map with its ugly steps is the only one on this page that comes from **one proper Gaussian process**. If each reading and each place has exactly one window, then we have solved exactly the model with the kernel

$$
\tilde{k}(\vect{x}, \vect{x}') = \begin{cases} k(\vect{x}, \vect{x}') & \text{same window} \\ 0 & \text{else} \end{cases}
$$ (gp-local-eq-blocks)

It is a strange prior. It says that the ice in one window knows nothing about the ice in the next one. But it is a valid one, so we can measure how far it is from the prior that we meant, [as on the other pages](#gp-lowrank-step-6). The table $\tilde{\mat{A}}$ has blocks on the diagonal and zeros elsewhere, and the {term}`Kullback–Leibler divergence <Kullback–Leibler divergence>` becomes very simple:

$$
\mathrm{KL}(p \Vert \tilde{p}) = \frac{1}{2} \left( \sum_{j=1}^{J} \log \vert \mat{A}_{jj} \vert - \log \vert \mat{A} \vert \right)
$$ (gp-local-eq-kl)

For our patch, cut into nine windows of 200 km, this gives 42 nats. For 13,027 readings this is not much. Yet the map has steps of up to 5 cm. So the score hardly notices what everybody sees at first sight. Look at the map, and not only at the number.

(gp-local-step-3)=
### Step 3: Borrow from the neighbours

Uses [A3](#gp-local-a3).

The windows are bad at the border because they can't see behind it. So let them. Each window still answers for its own square only, but it may read up to $h$ kilometres outside:

| Borrowed, $h$ | Readings per window | Off from the exact map | Step at the borders | Time for the patch |
|--:|--:|--:|--:|--:|
| 0 km | 1,447 | 0.56 cm | 1.94 cm | 4 s |
| 25 km | 2,022 | 0.21 cm | 0.70 cm | 7 s |
| 50 km | 2,683 | 0.18 cm | 0.48 cm | 11 s |
| 100 km | 4,227 | 0.09 cm | 0.37 cm | 22 s |
| 150 km | 6,141 | 0.03 cm | 0.31 cm | 44 s |
| Everything | 13,027 | 0 | 0.30 cm | 19 s |

The step in the last row is what we see between two pixels of the exact map anyway. The error bar of the exact map is 0.88 cm. So with $h = 50$ km, a quarter of the reach, we are off by a fifth of an error bar. This $h$ is the number that controls the error on this page.

There are two things to see here. First, 25 km already repair most of it. A strip of readings on the other side is enough, because it stands between us and all the others. Second, the last two rows: when we borrow a lot, nine windows take longer than one exact solve. In a small patch there is nothing to win. The windows are good because their number grows with the size of the Arctic, and the size of each one doesn't.

:::{dropdown} Code: one GP per window

```python
import kernellib as kl

# Shapes: N = 13,027 readings, J = 9 windows, G = 3,600 places,
#         n = readings in the fullest window
# size and noise in cm, reach in km, memory in days
theta = {"size": 5.7, "reach": 204.8, "memory": 13.4, "noise": 7.2}
scales = jnp.array([theta["reach"], theta["reach"], theta["memory"]])
# today (kernellib)
# k(r) = σ_f² (1 + √3 r) exp(−√3 r)
kernel = kl.Matern(variance=theta["size"] ** 2, lengthscale=1.0, nu=1.5)


# user
# distance to the own square of window c, 0 inside
# (P, 2), (2,) → (P,)
def outside(place, centre, half=100.0):
    return np.maximum(np.abs(place - centre) - half, 0).max(axis=1)


# user
# μ_j(x) = k_*jᵀ A_jj⁻¹ y_j  and  v_j(x) = σ_f² − k_*jᵀ A_jj⁻¹ k_*j
# (n, 3), (n,), (n,), (G, 3) → (G,), (G,)
def one_window(x, y, known, grid):
    # an empty seat has no covariance with anything, and a noise of 1
    pair = known[:, None] * known[None, :]
    noise = jnp.where(known > 0, theta["noise"] ** 2, 1.0)
    A = kernel(x / scales, x / scales) * pair + jnp.diag(noise)
    K_cross = kernel(grid / scales, x / scales) * known
    factor = jax.scipy.linalg.cho_factor(A, lower=True)
    weights = jax.scipy.linalg.cho_solve(factor, K_cross.T)
    return weights.T @ y, theta["size"] ** 2 - (K_cross.T * weights).sum(axis=0)


axis = np.arange(5, 600, 10.0)
east, north = np.meshgrid(axis, axis)
grid = np.column_stack([east.ravel(), north.ravel(), np.zeros(axis.size**2)])
centres = np.array([(a, b) for b in (100, 300, 500) for a in (100, 300, 500)], float)

borrow = 50.0
level = height.mean()
members = [np.flatnonzero(outside(X[:, :2], c) <= borrow) for c in centres]
seats = max(len(m) for m in members)
# every window gets the same number of seats, so that one compiled function does all
# (J, n)
known = np.stack([np.arange(seats) < len(m) for m in members]).astype(float)
index = np.stack([np.pad(m, (0, seats - len(m))) for m in members])
# one after the other. With enough memory: jax.vmap
# (J, G), (J, G)
means, variances = jax.lax.map(
    lambda job: one_window(*job, grid),
    (jnp.asarray(X[index]), jnp.asarray(height[index] - level) * known, known),
)
```
:::

**What if each place gets a window of its own?** This is the other end: as many windows as places, and each place reads its $m$ closest readings. We did this in [the overview of Part II](#gp-approx-step-7), and @gramacy2015 pick these readings one by one, such that each new one helps the most. There is no border now. But when we go from one pixel to the next one, one reading leaves the list and another one enters, so we have a small step nearly everywhere.

::::{figure}
:label: fig-gp-local-seams

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "seams",
  "alt": "The patch of 600 km, mapped with nine windows. With no borrowed readings the borders between the squares are clearly visible as steps. With 50 km borrowed they are almost gone. With one neighbourhood per place, the map looks crumpled. The exact map is smooth"
}
:::

The patch, with the exact map to compare. Start with the windows and no borrowing, then look at "each place its own". Switch to "minus the exact map" to see where the errors are.
::::

And here is a trap. Thirty neighbours are often said to be enough, and for many problems this is true. Here they are 1.55 cm off, and with 300 it is still 0.43 cm. The windows of Step 3 were better than this with 25 km. The reason is the noise. One reading has a noise of 7.2 cm, and only the mean of many readings tells us something. A few close neighbours don't stand between us and the rest, when each of them is so noisy. So count the readings that you need **to average out the noise**, and not only the ones next to you.

(gp-local-step-4)=
### Step 4: Fade the borders

Uses [Step 3](#gp-local-step-3).

We can also hide the step. Each window gets a weight $w_j(\vect{x})$ that is 1 inside and falls smoothly to 0 behind its border. The weights of all windows add up to 1 at each place, and so we will have:

$$
\tilde{\mu}(\vect{x}) = \sum_{j=1}^{J} w_j(\vect{x}) \, \mu_j(\vect{x})
$$

$$
\tilde{v}(\vect{x}) = \sum_{j=1}^{J} w_j(\vect{x}) \left( v_j(\vect{x}) + \left( \mu_j(\vect{x}) - \tilde{\mu}(\vect{x}) \right)^2 \right)
$$ (gp-local-eq-fade)

The variance has two parts. The first one is what the windows say about themselves. The second one is large where they disagree, so a seam makes the bar wider and doesn't disappear without a trace.

As a check, take a place on the border, where both weights are 0.5. The left window says 20 ± 2 cm and the right one 25 ± 2 cm. Then $\tilde{\mu} = 22.5$ cm and $\tilde{v} = 4 + 2.5^2 = 10.25$ cm², so ± 3.2 cm.

:::{dropdown} Code: cut and fade

```python
# user
# cut: the window in whose square we are
# (G,)
home = np.argmin([np.abs(grid[:, :2] - c).max(axis=1) for c in centres], axis=0)
cut = level + means[home, jnp.arange(len(grid))]


# user
# 1 inside, 0 outside, smooth over `width` km across the border
# (G, 2), (2,) → (G,)
def fade(place, centre, half=100.0, width=100.0):
    u = jnp.clip((jnp.abs(place - centre) - half) / width + 0.5, 0, 1)
    return (1 - u**2 * (3 - 2 * u)).prod(axis=1)


# w_j(x), with Σ_j w_j(x) = 1
# (J, G)
w = jnp.stack([fade(grid[:, :2], c) for c in centres])
w = w / w.sum(axis=0)
# μ̃ = Σ_j w_j μ_j
# (G,)
faded = (w * means).sum(axis=0)
# ṽ = Σ_j w_j (v_j + (μ_j − μ̃)²)
# (G,)
faded_var = (w * (variances + (means - faded) ** 2)).sum(axis=0)
faded = level + faded
```
:::

With $h = 0$ this brings the error in the patch from 0.56 to 0.35 cm, and with $h = 50$ km from 0.18 to 0.15 cm. It is not only cosmetics: close to the border the neighbour knows something, and we use it.

:::{admonition} A smooth map can still be wrong
:class: warning

A step is honest. It shows us that two windows don't agree, and by how much. After the fade we don't see it any more. So look at the steps first, and fade when they are small compared to the error bar. If they are not, then borrow more.
:::

(gp-local-step-5)=
### Step 5: Each window gets its own settings

Uses [A1](#gp-local-a1).

Until now we only lost something: we know the model that we want, and the windows are a cheap copy. Now we use the freedom that we got. Each window looks for its own best settings, with its own small score:

$$
\hat{\gvect{\theta}}_j = \operatorname*{arg\,max}_{\gvect{\theta}_j} \; \log \mathcal{N}(\vect{y}_j; \vect{0}, \mat{A}_{jj}(\gvect{\theta}_j)) + \log p(\gvect{\theta}_j)
$$ (gp-local-eq-fit)

We did this for the whole Arctic, with 293 windows of 200 km. Each one only used 450 random readings for the fit, and a weak prior on the settings.

::::{figure}
:label: fig-gp-local-settings

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "The Arctic as a mosaic of squares of 200 km, coloured by the mean freeboard of each window: 30 to 37 cm north of Greenland and Canada, about 10 cm elsewhere. Other views show the size of the bumps, the reach and the noise, which change a lot from one window to the next"
}
:::

What each window found. The mean and the size of the bumps draw a map of the old ice, and nobody told them about it. The reach looks much less tidy. Tap on a window to read its numbers.
::::

| Setting | Lowest | Middle half of the windows | Highest | Unit |
|:--|--:|--:|--:|:--|
| Mean, $m_j$ | 1.5 | 8 to 15 | 37 | cm |
| Size, $\sigma_{f,j}$ | 0.9 | 2.5 to 5.9 | 28 | cm |
| Reach, $\ell_j$ | 10 | 39 to 125 | 293 | km |
| Memory, $\tau_j$ | 0.4 | 2.9 to 7.6 | 15 | days |
| Noise, $\sigma_{\varepsilon,j}$ | 4.9 | 7.1 to 10.3 | 17 | cm |

This is the best argument for local GPs. A size of 2.5 cm and one of 5.9 cm are not the same ice, and one Gaussian process with one $\sigma_f$ has to be wrong in both places.

But be careful with the reach. If it is 40 km in one window and 200 km in the next one, is this the ice, or is it the luck of 450 readings? With few and noisy readings the score is flat, and nearly every reach is fine. So the freedom has a price, and there are three ways to pay less:

- a prior on $\gvect{\theta}_j$, as in [Eq. %s](#gp-local-eq-fit),
- smooth the settings over the map after the fit,
- let the settings themselves come from a second, slow Gaussian process.

The last one is no longer local, and it brings us to [chapter 13](#gp-ch13).

Now we can make the whole map. Every window borrows 50 km:

::::{figure}
:label: fig-gp-local-arctic

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "arctic",
  "alt": "The finished map of the Arctic for 1 March 2019 on a 20 km grid. With the borders cut, the squares are visible in the old ice north of Canada. Faded, they are mostly gone. The error bar is small in the central Arctic and large in the hole at the pole and along the coasts"
}
:::

The whole Arctic on 1 March 2019, with 293 windows. It took one minute on four cores, together with the fits. In the view with the cut borders, look for the squares in the old ice.
::::

At the borders between two windows the typical step is 1.0 cm, and everywhere else it is 0.5 cm between two pixels. This is fine. But one in twenty is larger than 5 cm, and the worst one is 13 cm. In the patch, where all windows had the same settings, 50 km were enough. **With different settings the windows can disagree even if they read the same data**, and no amount of borrowing repairs this.

(gp-local-step-6)=
### Step 6: Ask all the windows

Uses [Eq. %s](#gp-local-eq-window).

There is another way to think about it. A window can say something about each place, also about one that is far away. Then it will mostly answer "I don't know", with a variance close to the prior. So for each place we have $J$ opinions, and we have to make one out of them. In this picture the windows are called {term}`experts <Expert>`. They even don't need to be windows: random parts of the readings work as well.

The question is how to combine them. The simplest way is to multiply the Gaussians, and then the precisions add up:

$$
\frac{1}{\tilde{v}} = \sum_{j=1}^{J} \frac{1}{v_j}
$$

$$
\tilde{\mu} = \tilde{v} \sum_{j=1}^{J} \frac{\mu_j}{v_j}
$$ (gp-local-eq-product)

And this is wrong. Take five experts who know nothing. Each of them says $0 \pm \sigma_f$, because this is the prior. The product is $0 \pm \sigma_f / \sqrt{5}$, so five people who don't know anything are together quite sure. The prior was counted five times.

:::{prf:assumption} The experts know different things
:label: gp-local-a4
:enumerator: A4

Let's assume that, if we knew the ice at $\vect{x}_*$, then the readings of one expert would tell us nothing about the readings of another one.
:::

:::{aside}
**A4 breaks** always, a bit. Two windows next to each other see the same bump. If they borrow, they even have the same readings, and then these count twice.
:::

With A4, Bayes' rule tells us what to do. We count the prior once and take the other $J - 1$ away. This is the {term}`Bayesian committee machine <Bayesian committee machine>` [@tresp2000]. Later came weights $\beta_j$, so that an expert who has learned nothing here gets no vote [@cao2014; @deisenroth2015]. All of them fit in one equation:

:::{important} Combining experts
$$
\frac{1}{\tilde{v}} = \sum_{j=1}^{J} \frac{\beta_j}{v_j} + \left( 1 - \sum_{j=1}^{J} \beta_j \right) \frac{1}{\sigma_f^2}
$$

$$
\tilde{\mu} = \tilde{v} \sum_{j=1}^{J} \beta_j \frac{\mu_j}{v_j}
$$ (gp-local-eq-committee)

With $\beta_j = 1$ this is the committee, and with $\beta_j = \frac{1}{2} \log (\sigma_f^2 / v_j)$, the nats that expert $j$ has gained at this place, it is the weighted committee.
:::

Five experts without any knowledge now give $\frac{1}{\tilde{v}} = \frac{5}{\sigma_f^2} - \frac{4}{\sigma_f^2} = \frac{1}{\sigma_f^2}$, the prior, as it should be.

**Or we don't assume A4 at all.** The means $\mu_1, \dots, \mu_J$ are weighted sums of the readings, so they are Gaussian too, and we can compute how they are correlated. Then they are just $J$ readings of a new kind, and we condition on them. This is {term}`nested kriging <Nested kriging>` [@rulliere2018]:

$$
\tilde{\mu} = \vect{c}^\top \mat{M}^{-1} \gvect{\mu}
$$

$$
\tilde{v} = \sigma_f^2 - \vect{c}^\top \mat{M}^{-1} \vect{c}
$$ (gp-local-eq-nested)

where $\gvect{\mu} \in \mathbb{R}^{J}$ holds the means of the experts, $\mat{M} = \op{Cov}[\gvect{\mu}] \in \mathbb{R}^{J \times J}$, and $\vect{c} = \op{Cov}[\gvect{\mu}, f(\vect{x}_*)] \in \mathbb{R}^{J}$. This one is exact: it is the right answer, if the $J$ opinions are all we have. The price is that $\mat{M}$ needs the covariances between **all** pairs of readings again. We never have to store them or to factor them, but we have to compute them.

::::{figure}
:label: fig-gp-local-experts

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "experts",
  "alt": "The same pass with five experts who all speak about every place. When they are multiplied, the orange curve is pulled down at the peak and the band is too narrow. When they are averaged, the band is twice as wide as it should be. The committees and nested kriging lie almost on the dashed curve of all readings"
}
:::

The same pass and the same five windows, now all of them speak about each place. The dotted lines are the error bars that we should get. There are no steps any more, with none of the rules.
::::

In the patch, with nine windows and no borrowed readings:

| Rule | Off from the exact map | Its error bar |
|:--|--:|--:|
| Cut at the borders | 0.56 cm | 1.00 cm |
| Faded | 0.35 cm | 1.21 cm |
| Multiply | 0.86 cm | 0.75 cm |
| Average ($\beta_j = 1/J$) | 0.86 cm | 2.24 cm |
| Committee | 0.32 cm | 0.82 cm |
| Weighted committee | 0.27 cm | 0.69 cm |
| Nested kriging | 0.27 cm | 0.91 cm |
| All readings | 0 | 0.88 cm |

Compare the last column with its last row. Nobody can know more than all the readings together, so a bar below 0.88 cm is too good to be true. Multiplying and both committees are below it. The windows and nested kriging are on the safe side.

:::{dropdown} Code: the committees

```python
import gaussx_infer as gi

# every reading in one window only: `borrow = 0` above gives these means and variances
prior = theta["size"] ** 2

# today (gaussx-infer, from the release after 0.11.2)
# 1/ṽ = Σ_j β_j / v_j + (1 − Σ_j β_j) / σ_f²  and  μ̃ = ṽ Σ_j β_j μ_j / v_j
# (J, G), (J, G) → (G,), (G,)
mean, var = gi.combine_experts(means, variances, prior, rule="committee")
mean, var = gi.combine_experts(means, variances, prior, rule="robust_committee")

# today (gaussx-infer, from the release after 0.11.2)
# μ̃ = cᵀ M⁻¹ μ  and  ṽ = σ_f² − cᵀ M⁻¹ c
# M = Cov[μ]: (G, J, J), c = Cov[μ, f]: (J, G)
mean, var = gi.nested_experts(means, M, c, prior)
```
:::

(gp-local-step-7)=
### Step 7: There is no single process behind this map

Uses [Eq. %s](#gp-local-eq-fade) and [Eq. %s](#gp-local-eq-committee).

So let's say we have borrowed and faded, each window has its own settings, and the map looks good. Which Gaussian process does it come from? None. We have a mean and a bar for each place, but we don't have a joint distribution behind them.

We can see it in two ways. The first one is a single reading that two windows have borrowed. The left window says it has the variance $\sigma_{f,1}^2 + \sigma_{\varepsilon,1}^2$, and the right one says $\sigma_{f,2}^2 + \sigma_{\varepsilon,2}^2$. It is one reading, and it has two different priors.

For the second one we take three places and two windows, and we try to write down the covariance table that both windows would sign:

::::{figure}
:label: fig-gp-local-triangle

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "triangle",
  "alt": "Three places in a row. Window 1 holds places 1 and 2, window 2 holds places 2 and 3. Inside a window the correlation is 0.9. Between places 1 and 3 it is 0, because no window has both of them"
}
:::

Each window is a perfectly good Gaussian. Drag the correlation above 0.71, and together they are not.
::::

$$
\op{Var}\left[ f_1 - \sqrt{2} f_2 + f_3 \right] = 4 - 4 \sqrt{2} \rho
$$ (gp-local-eq-triangle)

For $\rho = 0.9$ this is −1.09. No Gaussian has a negative variance, so such a process does not exist. If 1 looks like 2 and 2 looks like 3, then 1 must look a bit like 3. The windows never say this, because nobody asked them. With $\rho = 0.9$ any correlation between 0.62 and 1 would be fine for places 1 and 3, and the windows can't tell us which one.

This is not only for mathematicians. Everything that needs two places at the same time is gone:

- **How much ice is there in total?** For the mean over the patch we need the covariance of all pairs of places. The exact GP gives this mean with a bar of ± 0.13 cm. With the bars of a local map we have to guess:

  | We say that… | Bar of the mean over the patch |
  |:--|--:|
  | the pixels are independent (400 of them) | 0.04 cm, three times too sure |
  | the pixels move together | 0.84 cm, seven times too careful |
  | the windows are independent, exact inside | 0.12 cm |
  | the windows move together, exact inside | 0.34 cm |
  | exact | 0.13 cm |

  The third one is a good guess here. But we only know this because we have the last row.
- **Samples.** We can't draw one possible Arctic. We can draw in each window, and then the draws don't meet at the borders.
- **A score.** The sum of the scores of the windows counts the borrowed readings two or more times, so we can't compare it with another model. Compare on hidden readings.

:::{admonition} Ways back to one process
:class: tip dropdown

If you need totals or samples, there are models that stay close to the windows and are one proper Gaussian process:

- **Blocks**, [Step 2](#gp-local-step-2): no borrowing, and we live with the steps.
- **Fade before we look at the data, not after.** Take independent processes $f_j$, each with its own settings, and add them up with the weights [see @nott2002 for this family]:

  $$
  f(\vect{x}) = \sum_{j=1}^{J} \sqrt{w_j(\vect{x})} \, f_j(\vect{x})
  $$

  $$
  \tilde{k}(\vect{x}, \vect{x}') = \sum_{j=1}^{J} \sqrt{w_j(\vect{x}) \, w_j(\vect{x}')} \; k_j(\vect{x}, \vect{x}')
  $$ (gp-local-eq-sum)

  This is one kernel, and it is valid for all settings. But the windows are now connected through the readings where they overlap, so we can't solve them one by one any more. We get one large table with many zeros instead.
- **Neighbours in one fixed order**, [9.3](#gp-vecchia). There each reading listens only to some of those before it. This order is what makes it consistent, and it is what a local GP doesn't have.
:::

(gp-local-forms)=
## One case per form

Nothing here asked how a window is solved. A window is a small problem, so we take the form that is best for it:

| Form | One window is | How the windows meet |
|:--|:--|:--|
| [Moment](#gp-ch3) | a small dense table (this page) | borrow readings, then fade |
| [Precision](#gp-ch4) | a small mesh | give the mesh a margin around the window, so that its edge is not in the picture |
| [Spectral](#gp-ch5) | an FFT over the window | the FFT thinks that the window is a ring, so taper its edges and let the windows overlap |
| [State space](#gp-ch6) | a piece of the time series | start the filter some time before the window, and let the smoother run some time past it |

In all four rows we compute a bit more than we need, and then we throw the edge away. The edge has to be about as wide as the reach. In the state-space form we can even avoid it, because the state at the border knows all we need from the other side. There the windows are only a way to use many cores, and the answer stays exact. It is the only form with this gift.

(gp-local-library)=
## The same with pyrox

By now the code by hand is a page long, and most of it is about seats, masks and weights. `LocalGP` in pyrox-gp does this work, and it gives the same two maps as the code above, to seven digits. `Windows` says who reads what, and `LocalGP` holds the settings, one set for all or one per window:

:::{dropdown} Code: windows, both maps, and own settings

```python
import jax.random as jr
import pyrox_gp as px

# Shapes: N = 13,027 readings, J = 9 windows, G = 3,600 places

# today (pyrox-gp)
# which readings each window sees: its square, and 50 km around it. `min_count`
# leaves out the windows next to the patch, which only have the ones in their margin
# index and known: (J, n), n = readings in the fullest window
windows = px.Windows.tile(
    X[:, :2], 200.0, margin=50.0, key=jr.key(0), origin=jnp.zeros(2), min_count=700
)

# today (pyrox-gp)
# μ_j and v_j for all windows, with one setting
unscaled = kl.Matern(variance=theta["size"] ** 2, lengthscale=scales, nu=1.5)
local = px.LocalGP(
    unscaled, X, windows, noise_var=theta["noise"] ** 2, loc=height.mean()
)

# today (pyrox-gp)
# μ̃(x) and ṽ(x), one place at a time, cut or faded
# → (G,), (G,)
cut, cut_var = local.predict(height, grid, fade=0.0)
faded, faded_var = local.predict(height, grid)

# today (pyrox-gp)
# θ_j = argmax log p(y_j ∣ θ_j) + log p(θ_j), and then smooth over the map
own = local.fit(height, max_readings=450).smooth_settings(reach=200.0)
mean, variance = own.predict(height, grid)
```
:::

| You want | You call |
|:--|:--|
| Which readings each window sees | [`Windows.tile`](xref:api#pyrox_gp.Windows) |
| The map, cut (`fade=0`) or faded | [`LocalGP.predict`](xref:api#pyrox_gp.LocalGP) |
| Own settings, with a prior that holds them together | `LocalGP.fit`, then `smooth_settings` |
| What each window says about every place | `LocalGP.predict_windows` |
| One answer from many experts | `combine_experts` and `nested_experts` in gaussx |
| Joint samples | nothing: `LocalGP.sample` raises an error that says why ([Step 7](#gp-local-step-7)) |

The kernel is any kernel of pyrox-gp or kernellib. The solver of a window is dense, and you can pass another one, for example [conjugate gradients](#gp-cg) for very full windows.

(gp-local-test)=
## Can we trust it?

In the patch we compared with the exact answer of **one** model, and there the windows can only lose. Against real readings they could win, because the one model is wrong too. So does the freedom of the windows pay?

We hide one satellite, map the ice from the other two, and predict what the hidden one saw on the middle day. All settings are fitted without it. If we only hid single readings, then the ones next to them on the same pass would give the answer away. We do this for the three satellites in five periods of the winter, so we have 15 runs and 62,142 hidden readings. (Another 26,018 are too far from what the other two saw, most of them close to the pole, where only CryoSat-2 comes. We leave them out.) And we ask a simple rival too: the plain mean of all readings within 100 km, with their spread as the bar.

A single reading is mostly noise, so all methods miss it by about 9.5 cm. We see more if we first average the hidden readings over squares of 50 km:

| | Error, noise as in [A2](#gp-local-a2) | Error, with a shared part |
|:--|--:|--:|
| Plain mean within 100 km | 5.13 cm | 5.13 cm |
| One setting, faded | 5.22 cm | 5.05 cm |
| One setting, weighted committee | 5.25 cm | 5.05 cm |
| Own settings, cut | 5.19 cm | 5.05 cm |
| Own settings, faded | 5.16 cm | 5.03 cm |
| Own settings, smoothed over the map, faded | 5.11 cm | **5.00 cm** |

Look at the first column. After all this work, no Gaussian process on this page is clearly better than a plain mean. We didn't expect this, and there is a reason for it.

(gp-local-shared)=
### The readings of one pass are wrong together

[A2](#gp-local-a2) says that each reading has a new error. But the satellite measures the ice **against the water**, and there is only water where the ice has a crack. Between two cracks the height of the water is a guess, and all readings there have the same wrong guess. So a whole piece of a pass is too high, and the pass next to it is not.

What does the GP do with this? It has to explain it with something. The noise can't do it, because the noise has no memory. So it bends the ice: it finds a short reach of 95 km and a memory of only 7 days, and it draws bumps that belong to the satellite. The plain mean has no such idea, and it averages over many passes.

We can tell the model about it. Let's add an error that the readings of one pass share, if they are close to each other. As a pass we take one satellite on one day:

$$
\op{Cov}[y_n, y_m] = k(\vect{x}_n, \vect{x}_m) + \sigma_\varepsilon^2 \, \delta_{nm} + \begin{cases} \sigma_c^2 \exp(-d_{nm} / \ell_c) & \text{same pass} \\ 0 & \text{else} \end{cases}
$$ (gp-local-eq-shared)

It goes into $\mat{A}_{jj}$ but not into $\vect{k}_{*j}$, since we don't want it in the map. This is the trick of [3.4](#gp-sums): a sum of parts, and then we only ask for one of them. The fit, for the whole Arctic with one setting (the middle of the 15 runs):

| | Size $\sigma_f$ | Reach $\ell$ | Memory $\tau$ | Noise $\sigma_\varepsilon$ | Shared error $\sigma_c$, over $\ell_c$ |
|:--|--:|--:|--:|--:|--:|
| Noise as in A2 | 7.7 cm | 95 km | 7 days | 9.1 cm | — |
| With a shared part | 7.6 cm | 260 km | 34 days | 7.2 cm | 6.8 cm, 10 km |

The ice is now nearly three times as smooth, and it remembers for a month and not for a week. This makes more sense for ice in the middle of the winter. And in the second column of the first table every way is now ahead of the plain mean. The best one wins in 14 of the 15 runs. The others are just at the edge of what we can tell with five periods.

::::{figure}
:label: fig-gp-local-trust

:::{anywidget} figures/local.mjs
:css: figures/start.css

{
  "figure": "trust",
  "alt": "Five ways to map the ice, compared with a plain mean at the hidden satellite. With noise that is new in every reading, all five are within their error bars of the plain mean. With an error shared along a pass, all five are 0.09 to 0.15 cm better. In the score, one setting for all loses 0.09 nats per reading, and own settings are equal to the plain mean. By region, the windows are ahead in the thick ice, 6.7 against 7.4 cm"
}
:::

What we win over the plain mean. Go to "By region" to see where it comes from: it is nearly all in the thick ice. And in "Score" there is a large gap between one setting and own settings.
::::

But the win is small, 0.15 cm out of 5. Averaging a lot of noisy readings is most of the work, and a plain mean can do this too.

### What the own settings are good for

They hardly change the map. One setting and own settings are 0.02 cm apart if both are faded. They change **the bar**:

| Hidden readings inside the 95 % bar | One setting | Own settings |
|:--|--:|--:|
| Thick ice | 89 % | 95 % |
| Within 150 km of the thick ice | 91 % | 95 % |
| Thin ice | 97 % | 95 % |
| Everywhere | 95 % | 95 % |

This is with the shared error, faded. The last row looks perfect for both, and it hides the problem. One setting is too sure in the rough ice, and too careful in the flat one, and in the mean this cancels. In the score this is 0.09 nats for each reading, which is a lot more than all the rest on this page. So look at the bars region by region.

And the seams? The hidden readings within 10 km of a border are not worse than the ones in the middle of a window. For the steps we compare what two neighbours say at their common border. With own settings, one in twenty is above 3.3 cm. If we smooth the settings over the map (200 km, [Step 5](#gp-local-step-5)), then this goes down to 2.3 cm, as with one setting for all, and the error is the lowest. We pay for it with bars that are a bit too small in the thick ice, 92 % and not 95. It is the cheapest repair of the seams that we found.

(gp-local-cost)=
## What it costs

For $N$ readings, $J$ windows with $N_j$ readings each, and $G$ places:

| | Exact | Windows | Nested kriging |
|:--|--:|--:|--:|
| Solve | $N^3 / 3$ | $\sum_j N_j^3 / 3$ | $\sum_j N_j^3 / 3$ |
| Mean and bar on the map | $N^2 G$ | $\sum_j N_j^2 G_j$ | $N^2 G$ |
| To keep at one time | $N^2$ | $N_j^2$ | $N_j^2$ and $N G$ |
| Solve, whole Arctic | $1.8 \cdot 10^{15}$ | $7.6 \cdot 10^{11}$ | $7.6 \cdot 10^{11}$ or less |
| To keep, whole Arctic | 246 GB | 0.17 GB | 40 GB, or in pieces |

The whole Arctic is with $h = 50$ km, where the fullest of the 293 windows has 4,618 readings. The solve is 2,350 times less work. The 40 GB are the weights of all experts for the 28,707 pixels of the map. For the map of Step 5 we stopped at 3,000 readings per window.

(gp-local-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-local-a1), the same ice in a window | the border of the old ice goes through it | large steps to all sides | smaller windows there |
| [A2](#gp-local-a2), independent noise | errors that follow a track | stripes along the passes, and a reach that is too short | an error that the readings of a pass [share](#gp-local-shared) |
| [A3](#gp-local-a3), the far ones add nothing | few or very noisy readings | steps that don't go away | borrow more, or first take out the broad part with [inducing points](#gp-lowrank) and make only the rest local, which is the idea of [9.7](#gp-fullscale) |
| [A4](#gp-local-a4), experts know different things | windows that borrow | bars that are too narrow | nested kriging, or fade |

(gp-local-which)=
## Which one to use

| Your situation | Use |
|:--|:--|
| The factor fits in memory, and one setting is fine | the exact GP. It is simpler and there are no seams |
| The field changes its character over the map | windows with their own settings (this page) |
| You need a map with a bar for each pixel, very fast | windows, borrow a quarter to a half of the reach, then fade |
| The readings are spread over many computers and can't move | experts, with the weighted committee, and check its bars |
| You need totals, samples or a score | [9.3](#gp-vecchia), or another page of this chapter with one proper prior |
| A long time series | [the state-space form](#gp-state-space), which is exact |

(gp-local-end)=
## What to take away

A local GP is the easiest way to get around a table that is too big. We make many small tables, and each one is a normal Gaussian process with nothing new in it. If the windows borrow some readings from their neighbours, then the map is close to the exact one. And the windows can have their own settings, which one stationary model can't do. On our ice this didn't make the map much better, but it made the error bars honest in the thick ice and in the thin ice.

What we lose is the whole. The map is a collection of answers, one for each place, and together they are not a probability for the Arctic. For a picture this doesn't matter. For the total amount of ice it does. So first ask what the map is for, and then decide if you may cut it.

::::{dropdown} Words and symbols on this page

:::{glossary}
Freeboard
: The height of the ice above the water. The radar freeboard on this page is not corrected for the snow, which slows the radar down.

Expert
: One of many small models, which has seen a part of the readings and gives an opinion about each place.

Bayesian committee machine
: A rule to combine experts that counts the prior only once.

Nested kriging
: Combine the experts by conditioning on their means, with the correlations between them.
:::

| Symbol | Meaning | Size |
|:--|:--|:--|
| $N$, $N_j$ | readings, and those that window $j$ reads | — |
| $J$, $G$ | windows or experts, places on the map | — |
| $h$ | how far a window borrows readings | km |
| $\mat{A}$, $\mat{A}_{jj}$ | covariance of the readings with their noise, and the part of window $j$ | $N \times N$, $N_j \times N_j$ |
| $\vect{k}_{*j}$ | covariance of a place with the readings of window $j$ | $N_j$ |
| $\mu_j$, $v_j$ | mean and variance of window $j$ at a place | — |
| $\tilde{\mu}$, $\tilde{v}$ | mean and variance after putting the windows together | — |
| $w_j(\vect{x})$ | weight of window $j$ at a place, all add up to 1 | — |
| $\beta_j$ | vote of expert $j$ | — |
| $\gvect{\mu}$, $\mat{M}$, $\vect{c}$ | means of the experts, their covariance, their covariance with the ice at a place | $J$, $J \times J$, $J$ |
| $\sigma_c$, $\ell_c$ | size and reach of the error that a pass shares | cm, km |
| $\gvect{\theta}_j$ | settings of window $j$: size, reach, memory, noise | 4 |
::::
