---
title: "15.2 · Mixed: one coast, two simulators"
subtitle: "Gaussian processes · vectors of GPs"
short_title: "15.2 Mixed"
description: "How high does the water go if a hurricane comes ashore here, or there? We ask at 60 points of the coast of Texas and Louisiana, and we have a slow simulator and a fast one. A few shared functions are enough for all points, and a few slow runs with many fast ones beat slow runs alone at every budget."
label: "gp-mixed"
date: "2026-12-28"
keywords: ["Gaussian processes", "multi-output", "coregionalisation", "ICM", "LMC", "multi-fidelity", "cokriging", "emulator", "storm surge", "pyrox"]
abbreviations:
  GP: Gaussian process
  ICM: intrinsic coregionalisation model
  LMC: linear model of coregionalisation
---

+++ {"part": "abstract"}

A simulation of a storm surge takes a while, and there are more hurricanes to ask about than time. So we put a Gaussian process in place of the simulator. This page is about what we gain if several functions share something. First we do it for 60 points along the coast, which all see the same storms. Here sharing helps with less than you would think, and there's a nice reason for it. Then we take a second simulator, which is fast and a bit wrong. Here sharing helps a lot: with 108 fast runs in place of two slow ones, the error gets smaller by a factor of 5 if there's time for 6 slow runs, and still by a third if there's time for 48.

+++

(gp-mixed-problem)=
## The problem

In [15.1](#gp-batch) we had many functions and pretended that they know nothing about each other. Mostly this isn't true. Two gauges on the same coast, temperature and salinity, a coarse and a fine model: if you know one of them, then you know something about the other one.

In [Part IV's opening](#gp-many-mixed) we saw the trick. Every function is a mix of a few hidden ones, and this gives a large covariance between all readings. Now we ask when it is worth it.

### Running example: A hurricane in the Gulf of Mexico

If a hurricane comes ashore, its wind pushes the water of the shallow shelf against the land. That's the storm surge. It depends on where the storm lands, how deep its pressure is, how large it is and how fast it moves. **How high does the water go at each point of the coast, for any storm?**

We wrote a small simulator for this: the shallow-water equations without the advection of momentum, a standard wind profile [@holland1980] and the true depths of the Gulf [@amante2009]. It exists twice. With cells of 4 km a storm takes 9 seconds, and with cells of 16 km only 0.16 seconds.

::::{figure}
:label: fig-gp-mixed-film

:::{anywidget} figures/mixed.mjs
:css: figures/start.css

{
  "figure": "film",
  "alt": "A map of the northwestern Gulf of Mexico during the landfall of a hurricane at Galveston. East of the landfall the water at the coast is four metres high, west of it it falls below normal. Below the map, the highest level along the coast in both simulators: nearly the same, and the coarse one has some spikes"
}
:::

One storm, simulated. Play it, and look at the coarse run too. The wind turns against the clock, so the water is high on the right side of the landfall and low on the left.
::::

:::{aside}
**It's a toy.** The coast is a wall, so no land is flooded, and there are no tides and no waves. We didn't compare it with a real storm. It's good enough to be slow and to have a fast version that is a bit wrong, and this is all we need here.
:::

The input is a storm $\vect{x}$ with four numbers: the place of the landfall (300 km of coast), the pressure drop (30 to 100 hPa), the radius (20 to 70 km) and the speed (3 to 9 m/s). The outputs are the highest levels at $P = 60$ points on 800 km of coast. We have 48 fine runs to learn from and 56 to judge.

:::{dropdown} Code: a storm surge simulator

This is the simulator of the page. The fine version has cells of 8 km here, so that you don't have to wait: the runs take about a minute.

```python
import urllib.request

import jax
import jax.numpy as jnp
import numpy as np
from scipy.io import netcdf_file
from scipy.ndimage import map_coordinates

jax.config.update("jax_enable_x64", True)
WEST, SOUTH, KM = -98.0, 26.0, 111.2  # the southwest corner, and km in a degree
G, F, SQUEEZE = 9.81, 6.96e-5, np.cos(np.radians(28.5))  # gravity, Coriolis, the width of a degree of longitude
url = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.nc?altitude%5B(25.9):1:(30.8)%5D%5B(-98.2):1:(-87.8)%5D"
urllib.request.urlretrieve(url, "etopo.nc")
with netcdf_file("etopo.nc", mmap=False) as file:
    height, lat, lon = (np.array(file.variables[k][:], float) for k in ("altitude", "latitude", "longitude"))
line = np.array([[-97.3, 27.2], [-96.4, 28.35], [-95.2, 28.95], [-94.7, 29.35], [-93.8, 29.7], [-92.3, 29.53], [-91.3, 29.2], [-90.2, 29.1]])
line = (line - [WEST, SOUTH]) * [KM * SQUEEZE, KM]
along = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
shore = lambda km: np.stack([np.interp(km, along, line[:, k]) for k in (0, 1)], -1)  # the place so many km along the coast


def simulator(cell):
    """storm -> the highest water level [m] at 60 points of the coast, on cells of so many km."""
    x, y = np.arange(0.5, 960), np.arange(0.5, 512)
    rows, columns = (SOUTH + y / KM - lat[0]) * 60, (WEST + x / KM / SQUEEZE - lon[0]) * 60
    blocks = map_coordinates(height, np.meshgrid(rows, columns, indexing="ij"), order=1).reshape(512 // cell, cell, 960 // cell, cell)
    blocks = blocks.swapaxes(1, 2).reshape(512 // cell, 960 // cell, -1)
    sea = (blocks < 0).mean(-1) >= 0.5
    depth = jnp.asarray(np.where(sea, np.maximum(-np.minimum(blocks, 0).sum(-1) / np.maximum((blocks < 0).sum(-1), 1), 2.0), 0), jnp.float32)
    X, Y = (jnp.asarray(a, jnp.float32) for a in np.meshgrid(x[: 960 // cell] * cell, y[: 512 // cell] * cell))
    row, column = np.nonzero(sea)
    points = shore((np.arange(60) + 0.5) * along[-1] / 60)
    near = ((points[:, None] - (np.stack([column, row], -1) + 0.5) * cell) ** 2).sum(-1).argmin(1)
    m, steps = 1000 * cell, int(np.ceil(39 * 3600 * np.sqrt(2 * G * float(depth.max())) / (600 * cell)))
    dt = float(39 * 3600 / steps)
    east_door, north_door = sea[:, 1:] & sea[:, :-1], sea[1:] & sea[:-1]
    edge = (Y < cell) | (X > 960 - cell)  # the open sea

    def weather(storm, hour):
        x0, y0, drop, radius, speed = storm
        go = -0.574 * speed, 0.819 * speed  # to the northwest
        dx, dy = X - x0 - go[0] * hour * 3.6, Y - y0 - go[1] * hour * 3.6
        r = jnp.sqrt(dx**2 + dy**2 + 1.0)
        near = (radius / r) ** 1.4
        wind = 0.85 * (jnp.sqrt(140 * drop / 1.15 * near * jnp.exp(-near) + (500 * r * F) ** 2) - 500 * r * F)
        share = 0.5 * wind / (wind.max() + 1e-3)
        u, v = wind * (-0.94 * dy - 0.34 * dx) / r + share * go[0], wind * (0.94 * dx - 0.34 * dy) / r + share * go[1]
        push = 1.15e-3 * jnp.minimum(0.75 + 0.067 * jnp.hypot(u, v), 3.0) * jnp.hypot(u, v) / 1025
        return push * u, push * v, drop * (1 - jnp.exp(-near)) / 100.6  # the last one is in m of water

    @jax.jit
    def run(storm):
        def step(state, k):
            level, u, v, most = state
            east, north, lift = weather(storm, k * dt / 3600 - 30)
            head, thick = level - lift, jnp.maximum(depth + level, 0.3)
            hu, hv = (thick[:, 1:] + thick[:, :-1]) / 2, (thick[1:] + thick[:-1]) / 2
            U, V = jnp.pad(u, ((0, 0), (1, 1))), jnp.pad(v, ((1, 1), (0, 0)))
            v_at_u, u_at_v = (V[:-1, 1:] + V[1:, 1:] + V[:-1, :-1] + V[1:, :-1]) / 4, (U[1:, :-1] + U[1:, 1:] + U[:-1, :-1] + U[:-1, 1:]) / 4
            new_u = u + dt * (F * v_at_u - G * (head[:, 1:] - head[:, :-1]) / m + (east[:, 1:] + east[:, :-1]) / (2 * hu))
            new_v = v + dt * (-F * u_at_v - G * (head[1:] - head[:-1]) / m + (north[1:] + north[:-1]) / (2 * hv))
            u = east_door * new_u / (1 + dt * 0.0025 * jnp.hypot(u, v_at_u) / hu)  # friction on the ground
            v = north_door * new_v / (1 + dt * 0.0025 * jnp.hypot(v, u_at_v) / hv)
            out = jnp.diff(jnp.pad(hu * u, ((0, 0), (1, 1))), axis=1) + jnp.diff(jnp.pad(hv * v, ((1, 1), (0, 0))), axis=0)
            level = jnp.where(edge, lift, level - dt * out / m) * sea
            return (level, u, v, jnp.maximum(most, level)), None

        zero = jnp.zeros(depth.shape, jnp.float32)
        return jax.lax.scan(step, (zero, zero[:, 1:], zero[1:], zero), jnp.arange(steps, dtype=jnp.float32))[0][3][row[near], column[near]]

    def storms(table):
        return np.array([run(jnp.asarray([*shore(place), drop, radius, speed], jnp.float32)) for place, drop, radius, speed in table], float)

    return storms


from scipy.stats import qmc

LEAST, MOST = np.array([200.0, 30.0, 20.0, 3.0]), np.array([500.0, 100.0, 70.0, 9.0])  # place km, drop hPa, radius km, speed m/s
draw = lambda count, seed: qmc.Sobol(4, seed=seed).random(count)  # storms in the unit box
fine, coarse = simulator(8), simulator(16)
X, new, many = draw(16, 1), draw(16, 2), draw(128, 3)
Y, truth, cheap = fine(LEAST + X * (MOST - LEAST)), fine(LEAST + new * (MOST - LEAST)), coarse(LEAST + many * (MOST - LEAST))
print(f"{len(X)} fine runs and {len(cheap)} coarse ones, the highest water is {Y.max():.1f} m")
```
:::

(gp-mixed-idea)=
## The idea

**ELI5: two thermometers.** You have a cheap thermometer that you can read all day, and a good one that you may read three times. The cheap one is always a bit too warm. So you read it all day, and with the three good readings you find out by how much it's wrong. You don't need the good one to tell you that it's warmer at noon.

:::{prf:algorithm} GPs that share something
:label: gp-mixed-alg

**Input:** readings of several functions of the same input, maybe not in the same places.

1. Write each function as a mix of a few hidden GPs. This gives a covariance between any two readings ([Step 1](#gp-mixed-step-1)).
2. Look at who was read where. If all functions were read in the same places and with little noise, separate GPs are as good, and you only mix to save time ([Step 2](#gp-mixed-step-2)).
3. For many outputs, find the few directions they need, and fit one GP for each ([Step 3](#gp-mixed-step-3)).
4. For a cheap and an expensive version, say that the second one is a multiple of the first, plus a rest. Read the cheap one often ([Step 4](#gp-mixed-step-4)).

**Output:** every function with an error bar, also where only its relatives were read.
:::

(gp-mixed-model)=
## The model

:::{prf:assumption} A mix of hidden functions
:label: gp-mixed-a1
:enumerator: A1

$$
f_p(\vect{x}) = m_p + \sum_{q=1}^{Q} W_{pq} \, g_q(\vect{x}), \qquad g_q \sim \mathcal{GP}(0, k_q)
$$ (gp-mixed-eq-mix)

The hidden functions $g_q$ are independent. The matrix $\mat{W}$ says how much of each goes into the output $p$.
:::

:::{prf:assumption} Smooth in the storm
:label: gp-mixed-a2
:enumerator: A2

Each $k_q$ is a Matérn-5/2 kernel of the storms, with its own length for each of the four numbers.
:::

:::{prf:assumption} A little noise
:label: gp-mixed-a3
:enumerator: A3

$$
y_{pn} = f_p(\vect{x}_n) + \varepsilon_{pn}, \qquad \varepsilon_{pn} \sim \mathcal{N}(0, \sigma^2)
$$ (gp-mixed-eq-noise)
:::

A simulator gives the same answer every time, so there's no noise in the usual sense. But the grid makes small steps in the level, and we shouldn't ask the GP to go through each of them.

(gp-mixed-step-1)=
### Step 1: What the mix does to the covariance

Uses [A1](#gp-mixed-a1).

The hidden functions are independent, so the covariance between output $p$ in storm $\vect{x}$ and output $r$ in storm $\vect{x}'$ is a sum over them:

$$
\mathrm{Cov}\left[ f_p(\vect{x}), f_r(\vect{x}') \right] = \sum_{q=1}^{Q} W_{pq} W_{rq} \, k_q(\vect{x}, \vect{x}')
$$ (gp-mixed-eq-lmc)

This is the **LMC**, the linear model of coregionalisation [@alvarez2012]. `LMCKernel` in pyrox is exactly this formula. If all hidden functions have the same kernel $k$, we can take it out of the sum:

$$
\mathrm{Cov}\left[ f_p(\vect{x}), f_r(\vect{x}') \right] = B_{pr} \, k(\vect{x}, \vect{x}'), \qquad \mat{B} = \mat{W} \mat{W}^\top
$$ (gp-mixed-eq-icm)

This is the **ICM** [@bonilla2007], and it's the one you should try first. $\mat{B}$ is a simple thing: the covariance between the points of the coast. If every point is read in every storm, the full covariance is $\mat{B} \otimes \mat{K}$, and we know from [3.3](#gp-grid) that this is easy to solve.

(gp-mixed-step-2)=
### Step 2: When sharing does nothing

Uses [Eq. %s](#gp-mixed-eq-icm).

Now a surprise. We read all $P$ points in the same $N$ storms, with one kernel for all and no noise. What does the prediction for a new storm look like?

$$
\left( \mat{B} \otimes \vect{k}_*^\top \right) \left( \mat{B} \otimes \mat{K} \right)^{-1} = \mat{B} \mat{B}^{-1} \otimes \vect{k}_*^\top \mat{K}^{-1} = \mat{I} \otimes \vect{k}_*^\top \mat{K}^{-1}
$$ (gp-mixed-eq-cancel)

$\mat{B}$ is gone. **Every point is predicted from its own readings only, and we could have used separate GPs.** In geostatistics this has long been known as autokrigeability. It makes sense if you think about it: the neighbours have seen the same storms as you, so what should they tell you about a storm that nobody has seen?

It's different if the points were not read in the same storms. Say that a gauge is broken most of the time and has seen only 8 of the 48 storms, but its six neighbours have seen all of them. We tried this for 11 gauges:

| | Typical error on new storms |
|---|--:|
| 8 storms, alone | 0.60 m |
| 8 storms, and six neighbours with 48 | **0.19 m** |
| all 48 storms | 0.13 m |

So sharing brings storms to a point that has missed them. (With noise there's a second gain. Then the matrix is $\mat{B} \otimes \mat{K} + \sigma^2 \mat{I}$, $\mat{B}$ doesn't cancel, and the neighbours help to average out the noise. Our simulator has almost none.) For $\mat{B}$ and the means we took the covariance and the average of the coarse runs. They are cheap, and good enough to say which points go together.

:::{dropdown} Code: sharing for nothing, and sharing for a broken gauge

```python
from pyrox_gp import ICMKernel, Matern

near = [24, 27, 30]  # three points of the coast between Galveston and Sabine Pass
B = np.cov(cheap[:, near].T)  # how they go together
k = Matern(init_lengthscale=1.0)
lengths = np.array([0.4, 2.0, 2.0, 4.0])  # in units of the box, about what the runs of the report say
A, A_new = jnp.asarray(X / lengths), jnp.asarray(new / lengths)
shared = ICMKernel(k, jnp.linalg.cholesky(jnp.asarray(B)))
wide = lambda blocks: np.asarray(blocks).transpose(0, 2, 1, 3).reshape(len(blocks) * blocks.shape[2], -1)  # (P, P, N, M) to one matrix
off = Y[:, near] - cheap[:, near].mean(0)

together = wide(shared.output_covariance(A_new, A)) @ np.linalg.solve(wide(shared.output_covariance(A, A)), off.T.ravel())
alone = np.asarray(k(A_new, A)) @ np.linalg.solve(np.asarray(k(A, A)), off)
print(f"all points read in all storms: the largest difference is {abs(together.reshape(3, -1).T - alone).max():.0e} m")

# now the middle point has only seen the first four storms
seen = np.ones((3, len(X)), bool)
seen[1, 4:] = False
seen = seen.ravel()
K = wide(shared.output_covariance(A, A))[np.ix_(seen, seen)]
helped = wide(shared.output_covariance(A_new, A))[:, seen] @ np.linalg.solve(K, off.T.ravel()[seen])
k_new, k_old = np.asarray(k(A_new, A[:4])), np.asarray(k(A[:4], A[:4]))
error = lambda guess: np.sqrt(np.mean((guess + cheap[:, 27].mean() - truth[:, 27]) ** 2))
print(f"the middle point read in four storms: error {error(k_new @ np.linalg.solve(k_old, off[:4, 1])):.2f} m alone, {error(helped.reshape(3, -1)[1]):.2f} m with its neighbours")
```
:::

(gp-mixed-step-3)=
### Step 3: How many functions does a coast need?

Uses [A1](#gp-mixed-a1) and [A2](#gp-mixed-a2).

There's another reason to mix: 60 points don't do 60 different things. Let the columns of $\mat{W}$ be orthogonal, for example the first singular vectors of the runs. Then we can project the readings of each storm on them, and the likelihood falls apart into $Q$ small GPs and a rest [@bruinsma2020]:

$$
\log p(\mat{Y}) = \sum_{q=1}^{Q} \log \mathcal{N}\left( \mat{Y} \vect{w}_q \mid \vect{0}, \; \mat{K}_q + \sigma^2 \mat{I} \right) - \frac{N (P - Q)}{2} \log 2 \pi \sigma^2 - \frac{1}{2 \sigma^2} \left\lVert \mat{Y} - \mat{Y} \mat{W} \mat{W}^\top \right\rVert^2
$$ (gp-mixed-eq-oilmm)

Here $\mat{Y}$ has a row for each storm and no mean. If you know EOFs from oceanography: that's what the $\vect{w}_q$ are, and each amplitude gets a GP over the storms. `OILMMGPPrior` does this.

::::{figure}
:label: fig-gp-mixed-latent

:::{anywidget} figures/mixed.mjs
:css: figures/start.css

{
  "figure": "latent",
  "alt": "On the left the first three shapes along the coast, waves with one, two and three bumps around Galveston. On the right the error on new storms against the number of latent functions. It falls from 0.71 metres with one to 0.13 with five. With one kernel for all it is smallest at eight, 0.10 metres, and with a kernel for each it stays at 0.14"
}
:::

Fitted on 48 fine runs, judged on 56 others. Add functions, and see what the error does.
::::

- **Eight functions are as good as 60 separate GPs** (0.10 against 0.11 m).
- **More freedom doesn't help.** With a kernel for each function, the error is larger from the sixth function on. The last functions are small, and four lengths for each of them is a lot to learn from 48 storms. Some of the lengths go down to a tenth of the box, so these GPs learn the storms by heart. ICM is the LMC that can't do this.
- **The evidence doesn't tell you when to stop.** It goes up and up, to the 14 functions where we stopped, because we took $\mat{W}$ from the same runs. Ask storms that the model hasn't seen.

With this we have what we wanted. Make your own storm:

::::{figure}
:label: fig-gp-mixed-storm

:::{anywidget} figures/mixed.mjs
:css: figures/start.css

{
  "figure": "storm",
  "alt": "Four sliders for the landfall, the pressure drop, the radius and the speed of a storm, and the predicted highest level along the coast with a narrow band. For a landfall at Galveston with 65 hectopascals it is highest 56 kilometres to the right, 3.6 metres"
}
:::

Computed in your browser, from 48 runs of the fine simulator: eight GPs with one kernel. The curve follows your finger, and the simulator would need 9 seconds.
::::

:::{dropdown} Code: a few functions for all points

```python
from pyrox_gp import OILMMKernel, OILMMGPPrior
from scipy.optimize import minimize

middle = cheap.mean(0)
shapes = np.linalg.svd(cheap - middle, full_matrices=False)[2].T  # directions of the coarse runs
for count in (1, 2, 4, 8):
    W = jnp.asarray(shapes[:, :count])

    def prior(settings):  # sizes, then the lengths that all share, then the noise
        kernels = tuple(Matern(pyrox_name=f"g{q}", init_variance=jnp.exp(2 * settings[q])) for q in range(count))
        return OILMMGPPrior(OILMMKernel(kernels, W), jnp.asarray(X) / jnp.exp(settings[count : count + 4])), jnp.exp(2 * settings[-1])

    def loss(settings):
        gp, noise = prior(settings)
        return -gp.log_marginal(jnp.asarray(Y - middle), noise) + 0.5 * jnp.sum(settings[count : count + 4] ** 2)

    start = np.r_[np.log(((Y - middle) @ W).std(0)), np.zeros(4), -2.0]
    best = minimize(jax.jit(jax.value_and_grad(loss)), start, jac=True, method="L-BFGS-B").x
    gp, noise = prior(best)
    guess = middle + gp.condition(jnp.asarray(Y - middle), noise).predict_mean(jnp.asarray(new) / jnp.exp(best[count : count + 4]))
    print(f"{count} functions for 60 points: error {np.sqrt(np.mean((guess - truth) ** 2)):.2f} m")
```
:::

(gp-mixed-step-4)=
### Step 4: A coarse and a fine simulator

Uses [A1](#gp-mixed-a1).

Now two functions at one point: the level in the coarse simulator and the level in the fine one. The coarse one isn't stupid. It has the same wind and the same equations, only the coast is a staircase. So we say that the fine level is a multiple of the coarse one, plus a rest [@kennedy2000]:

$$
f_{\mathrm{fine}}(\vect{x}) = \rho \, f_{\mathrm{coarse}}(\vect{x}) + \delta(\vect{x})
$$ (gp-mixed-eq-fine)

with a GP for $f_{\mathrm{coarse}}$ and another one for $\delta$. This is nothing new for us. It's the LMC with two hidden functions, and the mixing matrix is a triangle:

$$
\begin{pmatrix} f_{\mathrm{coarse}} \\ f_{\mathrm{fine}} \end{pmatrix} = \begin{pmatrix} 1 & 0 \\ \rho & 1 \end{pmatrix} \begin{pmatrix} g_1 \\ g_2 \end{pmatrix}, \qquad g_1 = f_{\mathrm{coarse}}, \quad g_2 = \delta
$$ (gp-mixed-eq-triangle)

And here the cancellation of [Step 2](#gp-mixed-step-2) doesn't happen. The two functions have different kernels, and most of all, they are read in different storms: the coarse one in many, the fine one in few.

::::{figure}
:label: fig-gp-mixed-slice

:::{anywidget} figures/mixed.mjs
:css: figures/start.css

{
  "figure": "slice",
  "alt": "The highest level at one point against the place of the landfall, a hill of four metres. 52 orange coarse runs lie up to half a metre above the fine level. With only five fine runs, the GP that uses both follows all fine runs within a few centimetres"
}
:::

One storm that lands in different places, seen from High Island near Galveston. Switch the coarse runs off, and see how many fine ones you need then. Or put the ratio to zero: now the coarse runs say nothing about the fine level, and only the small rest is left.
::::

Look at what each one contributes. The coarse runs give the *shape*, a steep hill with a flat foot, and that's the part that needs many runs. The fine runs only have to correct it, and the correction is small and smooth. **That's why a few are enough.**

:::{dropdown} Code: four fine runs and 128 coarse ones

`output_covariance` gives the covariance for all pairs of outputs. Each run is only one of the two, so we pick the entries that belong to it.

```python
import gaussx_infer as gi
import lineax as lx
from pyrox_gp import LMCKernel

# every coarse run and four fine ones, at High Island
storms = jnp.asarray(np.r_[many, X[:4]])
is_fine = np.r_[np.zeros(len(many), int), np.ones(4, int)]
levels = jnp.asarray(np.r_[cheap[:, 28], Y[:4, 28]] - middle[28])


def covariance(s, a, b, which_a, which_b):
    """Of runs at the storms a and b; `which` is 0 for a coarse run and 1 for a fine one."""
    kernels = Matern(pyrox_name="coarse", init_variance=jnp.exp(2 * s[4])), Matern(pyrox_name="rest", init_variance=jnp.exp(2 * s[5]))
    mixing = jnp.array([[1.0, 0.0], [0.0, 1.0]]).at[1, 0].set(s[6])  # fine = ratio * coarse + rest
    blocks = LMCKernel(kernels, mixing).output_covariance(a / jnp.exp(s[:4]), b / jnp.exp(s[:4]))
    return blocks[which_a[:, None], which_b, np.arange(len(a))[:, None], np.arange(len(b))]


def loss(s):
    K = covariance(s, storms, storms, is_fine, is_fine) + jnp.exp(2 * s[7]) * jnp.eye(len(storms))
    wide_priors = 0.5 * jnp.sum(s[:5] ** 2) + 0.5 * (s[5] + 1.5) ** 2 + 2 * (s[6] - 1) ** 2 + 0.5 * (s[7] + 4) ** 2
    return -gi.gaussian_log_prob(jnp.zeros(len(storms)), lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag), levels) + wide_priors


s = minimize(jax.jit(jax.value_and_grad(loss)), np.array([0, 0, 0, 0, 0, -1.5, 1.0, -4.0]), jac=True, method="L-BFGS-B").x
K = covariance(s, storms, storms, is_fine, is_fine) + np.exp(2 * s[7]) * np.eye(len(storms))
across = covariance(s, jnp.asarray(new), storms, np.ones(len(new), int), is_fine)
guess = middle[28] + across @ np.linalg.solve(K, levels)
rest = across[:, is_fine == 1]  # what the four fine runs could say without the coarse ones
only = middle[28] + rest @ np.linalg.solve(np.asarray(K)[np.ix_(is_fine == 1, is_fine == 1)], levels[is_fine == 1])
error = lambda g: np.sqrt(np.mean((g - truth[:, 28]) ** 2))
print(f"ratio {s[6]:.2f}; error of 4 fine runs {error(only):.2f} m, with {len(many)} coarse runs {error(guess):.2f} m")
```
:::

(gp-mixed-test)=
## Does it hold?

A fair test has to count the time. In the time of one fine run we can do 54 coarse ones. So we give the same time to both sides: one takes only fine runs, and the other one gives up two of them and gets 108 coarse runs. All 60 points are predicted, for 56 new storms.

::::{figure}
:label: fig-gp-mixed-budget

:::{anywidget} figures/mixed.mjs
:css: figures/start.css

{
  "figure": "budget",
  "alt": "Error against computing time, both on logarithmic axes. With fine runs only it falls from 0.73 metres for six runs to 0.11 for 48. With 108 coarse runs in place of two fine ones it falls from 0.15 to 0.07. The coarse run itself is wrong by 0.14 metres"
}
:::

Means over three sets of runs for 6 and 12, two for 24 and one for 48.
::::

| Time, in fine runs | Fine runs only | With coarse runs | … and a coarse run of the new storm |
|--:|--:|--:|--:|
| 6 | 0.73 m | 0.15 m | 0.14 m |
| 12 | 0.38 m | 0.11 m | 0.09 m |
| 24 | 0.19 m | 0.09 m | 0.07 m |
| 48 | 0.11 m | 0.07 m | 0.06 m |

- **The coarse runs win at every budget**, and most of all if there's little time. The two ways get closer with more runs, since at some point the fine runs know the shape by themselves.
- **For the last column we also run the coarse simulator for the new storm.** This only takes 0.16 seconds, so why not. Then the GP has to guess only the rest.
- **Look at the dashed line too.** A coarse run by itself, without any GP, is wrong by 0.14 m. With four fine runs we aren't better than this, and it's good to know it.
- **The error bars are too small with four fine runs.** In all ways the 90 % ranges hold in 76 to 83 % of the cases. From 12 on they hold in 89 to 94 %. The rest $\delta$ is learned from the fine runs only, and four of them can agree by accident.

(gp-mixed-cost)=
## What it costs

For $N$ storms, $P$ points, $Q$ hidden functions, and $N_c$ coarse runs:

| What | Work | Here |
|---|---|--:|
| All points in one matrix | $\mathcal{O}(N^3 P^3)$ | 2,880 rows |
| ICM, all points read in all storms | $\mathcal{O}(N^3 + P^3)$ | 48 and 60 rows |
| A few functions, orthogonal | $\mathcal{O}(Q N^3)$ | fitted in 3 s |
| Coarse and fine, for each point | $\mathcal{O}(P (N_c + N)^3)$ | 60 times 154 rows, fitted in 24 s |
| One fine run | — | 8.8 s |
| One coarse run | — | 0.16 s |

The matrices aren't the problem here. The simulator is.

(gp-mixed-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-mixed-a1), a mix with fixed weights | the coarse model is right for one kind of storm and wrong for another | a large rest $\delta$ with short lengths | a ratio that depends on the storm, or [layers](#gp-many-stacked) |
| [A2](#gp-mixed-a2), smooth | land is flooded only above some level | misses around this level | a kernel with a change point, or more runs there |
| [A3](#gp-mixed-a3), the same noise everywhere | one output is much noisier than the others | its error bars are too small, the ones of the others too large | [a noise for each](#gp-uneven) |

(gp-mixed-which)=
## Which one to use

| Your situation | Take |
|---|---|
| all outputs read in the same places, with little noise | separate GPs, or a few functions to save time |
| all outputs read in the same places, but noisy | ICM: the relatives help to average out the noise |
| some outputs have gaps, their relatives don't | ICM |
| relatives with different lengths, and a lot of data | LMC |
| hundreds of outputs, a map | orthogonal directions, one GP for each |
| a cheap and an expensive version | coarse to fine, with most of the runs in the cheap one |
| the outputs are tied by an equation | don't learn the mix, take it from the physics: [15.3](#gp-winds) |

If you remember one thing: **sharing brings readings to where they're missing.** If nothing is missing and there's little noise, there's not much to bring.

(gp-mixed-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$ | a storm: place, pressure drop, radius, speed | $\mathbb{R}^{4}$ | scaled to the box |
| $f_p$, $m_p$ | highest level at the point $p$, and its mean | $\mathbb{R}$ | m |
| $g_q$, $k_q$ | hidden function $q$ and its kernel | $\mathbb{R}$ | m, m² |
| $\mat{W}$, $\vect{w}_q$ | mixing matrix, and one of its columns | $\mathbb{R}^{60 \times Q}$ | — |
| $\mat{B}$ | how the points go together, $\mat{W} \mat{W}^\top$ | $\mathbb{R}^{60 \times 60}$ | m² |
| $\mat{K}$, $\vect{k}_*$ | kernel between the storms, and to a new one | $\mathbb{R}^{48 \times 48}$, $\mathbb{R}^{48}$ | — |
| $\mat{Y}$ | levels without their means | $\mathbb{R}^{48 \times 60}$ | m |
| $\rho$, $\delta$ | ratio of fine and coarse, and the rest | $\mathbb{R}$ | —, m |
| $N$, $N_c$, $P$, $Q$ | fine runs, coarse runs, points, hidden functions | 48, 108, 60, 8 | — |
| $\sigma$ | noise | $\mathbb{R}_{>0}$ | m |
:::

The simulator, the fits, the checks and the drawing code are in GeoBench, in [`reports/gp-storm-surge/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-storm-surge).
