---
title: "14.2 · GP-LVM: when no input is known"
subtitle: "Gaussian processes · the data"
short_title: "14.2 Hidden inputs"
description: "Twelve temperatures from the surface to 1,800 m describe the water south of Australia. We ask a Gaussian process for the one number behind all twelve, without saying what it is. It finds a coordinate across the Antarctic Circumpolar Current. One such number on a curve fills in the deep part of a new profile as well as six numbers of a principal component analysis, but only if the number keeps its error bar."
label: "gp-lvm"
date: "2026-12-28"
keywords: ["Gaussian processes", "GP-LVM", "latent variables", "principal component analysis", "dimension reduction", "variational inference", "Argo", "Antarctic Circumpolar Current", "gravest empirical mode", "pyrox"]
abbreviations:
  GP: Gaussian process
  PCA: principal component analysis
  RBF: radial basis function
  LVM: latent variable model
---

+++ {"part": "abstract"}

In the [last tutorial](#gp-raft) the place had an error bar. Now we don't know it at all, not even what it would be a place *of*. Argo floats measured 12,533 temperature profiles south of Australia, and all of them look like members of one family. A Gaussian process latent variable model gives each profile a hidden number, and learns the numbers and the curve that they run along at the same time. The number turns out to be the position across the Antarctic Circumpolar Current. With it we can fill in the deep part of a new profile from its top 300 m with an error of 0.42 °C. PCA needs six numbers for this. We also see what goes wrong: point estimates of the hidden numbers are far too sure of themselves, and the Bayesian version still is, a bit.

+++

(gp-lvm-problem)=
## The problem

We have $N$ observations with $D$ numbers each, and *no input*. A regression can't even start: there is nothing to put on the $x$ axis. But the $D$ numbers are not free. They move together, and we believe that a few hidden numbers move them.

PCA is the usual answer. It looks for the straight line (or plane) that is closest to the data. And if the data lie on a curve?

### Running example: One number for a whole profile

South of Australia the water changes from subtropical to polar within 2,000 km. The Antarctic Circumpolar Current flows between the two, from west to east. **How many numbers do you need to say which water you are in?**

::::{figure}
:label: fig-gp-lvm-data

:::{anywidget} figures/lvm.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left the places of 300 profiles between 130 and 150 degrees east and 44 and 62 degrees south, orange in the north and blue in the south. On the right the profiles themselves: blue ones with 2 degrees at almost all depths, orange ones with 9 degrees down to 700 metres, and pale ones that bend from one group to the other in between"
}
:::

The real data: temperatures from Argo floats [@argo], 2010 to 2020. We learn from 300 profiles, and test on 300 of other floats.
::::

Oceanographers know this family. If you sort the profiles by the *dynamic height*, which is the sea level that belongs to their density, then they line up nicely. This is called the gravest empirical mode [@sun2001]. We don't tell the model about it. The dynamic height needs the salinity too, and no fit sees it, so it can be the judge.

:::{dropdown} Code: 24 floats from the open Argo store

```python
import io
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.io import netcdf_file

# 24 Argo floats, from the store on AWS, by the data centre that keeps them
FLOATS = {
    "aoml": "1901406 5902251 5902257 5902374 5902376 5902495 5904435 5904494 5904678 5904794",
    "csiro": "1901145 1901149 5900875 5901147 5903246 5903250 5903258 5903649 5903666 5903667 5903673 5903675 5903928 5903929",
}
LEVELS = np.array([10, 50, 100, 160, 200, 300, 400, 500, 700, 1000, 1400, 1800])


def one_float(centre, number):
    """The profiles of a float at the twelve levels, in °C."""
    url = f"https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub/dac/{centre}/{number}/{number}_prof.nc"
    try:
        raw = urllib.request.urlopen(url, timeout=120).read()
    except urllib.error.HTTPError:
        return []
    out = []
    with netcdf_file(io.BytesIO(raw), mmap=False) as f:
        get = lambda name: f.variables[name].data
        lat, lon = get("LATITUDE"), get("LONGITUDE") % 360
        for i in np.flatnonzero((lat > -62) & (lat < -44) & (lon > 130) & (lon < 150)):
            p, t = get("PRES_ADJUSTED")[i], get("TEMP_ADJUSTED")[i]
            good = (get("PRES_ADJUSTED_QC")[i] == b"1") & (get("TEMP_ADJUSTED_QC")[i] == b"1")
            p, t = p[good], t[good]
            if len(p) > 40 and p.min() <= 10 and p.max() >= 1800 and np.all(np.diff(p) > 0) and np.diff(p).max() < 160:
                out.append(np.interp(LEVELS, p, t))
    return out


with ThreadPoolExecutor(12) as pool:
    parts = list(pool.map(lambda a: one_float(*a), [(c, n) for c, many in FLOATS.items() for n in many.split()]))
parts = [np.array(p) for p in parts if len(p)]
rng = np.random.default_rng(0)
test = rng.permutation(np.concatenate(parts[::6]))[:200]  # whole floats for the test
profiles = rng.permutation(np.concatenate([p for i, p in enumerate(parts) if i % 6]))[:300]
print(f"{len(parts)} floats, {len(profiles)} profiles to learn from and {len(test)} for the test")
```
:::

(gp-lvm-idea)=
## The idea

**ELI5: photos of a walk.** A friend shows you 300 photos of one walk, in random order and without any map. You can still sort them: this one with the forest comes close to that one with the last trees, and then there is the beach. After sorting you have a line, and each photo has a place on it. You never saw the map, but you know that there was *one* path, and that things change slowly along it.

The GP-LVM does the same. The smoothness of a GP says "things change slowly along the path", and this is enough to find the order.

:::{prf:algorithm} GP-LVM
:label: gp-lvm-alg

**Input:** $N$ observations of $D$ numbers, a kernel, and the largest number $Q$ of hidden numbers.

1. Start with the first $Q$ principal components ([Step 1](#gp-lvm-step-1)).
2. Give each hidden number a mean and a variance ([Step 2](#gp-lvm-step-2)).
3. Improve them and the settings of the kernel together, with one score ([Step 3](#gp-lvm-step-3)).
4. See which hidden numbers the kernel still uses ([Step 4](#gp-lvm-step-4)).
5. For a new observation, find its hidden number from the part that was seen, and predict the rest ([Step 5](#gp-lvm-step-5)).

**Output:** a hidden place for each observation, and a curve through all of them.
:::

(gp-lvm-model)=
## The model

:::{prf:assumption} One family
:label: gp-lvm-a1
:enumerator: A1

Each profile $n$ has a hidden place $\vect{x}_n \in \mathbb{R}^Q$. Each level $d$ has its own GP over the hidden places, and all share the kernel:

$$
y_{nd} = f_d(\vect{x}_n) + \varepsilon_{nd}, \qquad f_d \sim \mathcal{GP}(0, k)
$$ (gp-lvm-eq-model)

with an RBF kernel that has a length $\ell_q$ for each hidden number. The temperatures are standardised, level by level.
:::

:::{aside}
**A1 breaks** where two different waters meet at the same depth. Tasman Sea water and water south of Tasmania are not on one line. This is why the curve makes a loop at its warm end.
:::

:::{prf:assumption} The hidden places
:label: gp-lvm-a2
:enumerator: A2

$$
\vect{x}_n \sim \mathcal{N}(\vect{0}, \mat{I}_Q)
$$ (gp-lvm-eq-prior)

This only fixes the unit. Without it the hidden places could grow and the lengths with them, and nothing would change.
:::

:::{prf:assumption} The rest is noise
:label: gp-lvm-a3
:enumerator: A3

$\varepsilon_{nd} \sim \mathcal{N}(0, \sigma_d^2)$ with a variance for each level, and nothing in common between the levels.
:::

:::{aside}
**A3 breaks** here. If a profile is a bit too warm for its place on the curve at 500 m, then it is also too warm at 700 m. You will see what this does to the error bars.
:::

(gp-lvm-step-1)=
### Step 1: PCA is the straight version

Uses [A1](#gp-lvm-a1) and [A2](#gp-lvm-a2).

If the kernel is linear, $k(\vect{x}, \vect{x}') = \vect{x}^\top \vect{x}'$, then the best hidden places are the principal components [@lawrence2005]. So the GP-LVM is PCA with a curved kernel. This gives us a good start, and also the right rival.

::::{figure}
:label: fig-gp-lvm-bend

:::{anywidget} figures/lvm.mjs
:css: figures/start.css

{
  "figure": "bend",
  "alt": "On the left 300 dots, the temperature at 700 metres against that at 300 metres. They rise slowly at first and then steeply. A purple straight line of PCA misses them in the middle by one to two degrees, a blue curve follows them and ends in a small loop at the warm end. On the right the profile that belongs to the black dot on the curve"
}
:::

Computed, with one hidden number. Move it from left to right: this is a walk from the ice to Tasmania.
::::

The dots lie on a curve, because on the way north the warm layer reaches 300 m first, and 700 m only later. A straight line can't do this. PCA can add a second and a third number to get closer, but then it needs three numbers for something that has one.

(gp-lvm-step-2)=
### Step 2: A hidden number needs an error bar

Uses [Eq. %s](#gp-lvm-eq-model) and [Eq. %s](#gp-lvm-eq-prior).

The first idea is to treat the hidden places like settings, and to look for the best ones:

$$
\max_{\mat{X}} \; \sum_{d=1}^{D} \log \mathcal{N}(\vect{y}_d \mid \vect{0}, \mat{K}_{XX} + \sigma_d^2 \mat{I}) + \log p(\mat{X})
$$ (gp-lvm-eq-point)

with $\vect{y}_d \in \mathbb{R}^N$ the readings of level $d$. This works for the picture above. But count: with $Q = 5$ and 300 profiles these are 1,500 free numbers for 3,600 readings. The model can place each profile exactly where it fits best, and then it believes that the curve is perfect. In our fits the noise of some levels goes to almost zero.

The Bayesian way keeps a distribution for each place, $q(\vect{x}_n) = \mathcal{N}(\gvect{\mu}_n, \mathrm{diag}(\vect{v}_n))$. Now each profile is an [uncertain input](#gp-raft), as in the last tutorial. The difference is that there we *knew* the distribution of the place, and here we learn it.

(gp-lvm-step-3)=
### Step 3: One score for everything

Uses [Eq. %s](#gp-lvm-eq-prior) and [A3](#gp-lvm-a3).

We would like to have $\log p(\mat{Y})$ without the hidden places, but they sit inside of an inverse matrix. So we take a lower bound [@titsias2010]:

$$
\log p(\mat{Y}) \ge \mathbb{E}_{q(\mat{X})}[\log p(\mat{Y} \mid \mat{X})] - \mathrm{KL}(q(\mat{X}) \, \Vert \, p(\mat{X}))
$$ (gp-lvm-eq-bound)

The first term wants a good fit, and the second one costs something for each profile that is placed very exactly. The expectation is still hard, so the curve is summarised at $M$ inducing places $\mat{Z}$, as in [10.1](#gp-fitc-vfe). With $\mat{K} = \mat{K}_{ZZ} \in \mathbb{R}^{M \times M}$ only averages of the kernel are left, and we know them from [14.1](#gp-raft-step-2):

$$
\Psi_{1,nm} = \mathbb{E}_{q}[k(\vect{x}_n, \vect{z}_m)], \qquad \gmat{\Psi}_2 = \sum_{n=1}^{N} \mathbb{E}_{q}[k(\mat{Z}, \vect{x}_n) \, k(\vect{x}_n, \mat{Z})]
$$ (gp-lvm-eq-psi)

For each level, with $\mat{B}_d = \mat{K} + \gmat{\Psi}_2 / \sigma_d^2$,

$$
\begin{aligned}
\mathcal{L}_d = &-\tfrac{1}{2} \left( N \log 2 \pi \sigma_d^2 + \log \frac{\vert \mat{B}_d \vert}{\vert \mat{K} \vert} + \frac{\vect{y}_d^\top \vect{y}_d}{\sigma_d^2} - \frac{\vect{y}_d^\top \gmat{\Psi}_1 \mat{B}_d^{-1} \gmat{\Psi}_1^\top \vect{y}_d}{\sigma_d^4} \right) \\
&- \frac{1}{2 \sigma_d^2} \left( N \sigma_f^2 - \mathrm{tr}(\mat{K}^{-1} \gmat{\Psi}_2) \right)
\end{aligned}
$$ (gp-lvm-eq-level)

and the score is $\sum_d \mathcal{L}_d$ minus the KL. The first line is a sparse GP regression, where the places are blurred. The second line is a fine for everything that $M$ places can't see. All of it is a formula, so we can take gradients.

:::{dropdown} Code: the bound and its fit

```python
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import lineax as lx
from jax.flatten_util import ravel_pytree
from kernellib.functional import rbf_kernel
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
middle, scale = profiles.mean(0), profiles.std(0)
Y = jnp.asarray((profiles - middle) / scale)
N, D = Y.shape
psd = lambda A: lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)


def psi(mu, v, Z, ell, size):
    """Ψ₁ (N, M) and Ψ₂ (N, M, M): the RBF kernel averaged over 𝒩(mu, v)."""
    one = size * jnp.exp(-0.5 * ((mu[:, None] - Z) ** 2 / (v[:, None] + ell**2)).sum(-1)) / jnp.sqrt((1 + v / ell**2).prod(-1))[:, None]
    half, apart, w = (Z[:, None] + Z) / 2, Z[:, None] - Z, v[:, None, None]
    two = jnp.exp(-(apart**2 / (4 * ell**2)).sum(-1) - ((mu[:, None, None] - half) ** 2 / (2 * w + ell**2)).sum(-1))
    return one, size**2 * two / jnp.sqrt((1 + 2 * w / ell**2).prod(-1))


def prior(Z, ell, size):
    return rbf_kernel(Z, Z, size, ell) + 1e-6 * size * jnp.eye(len(Z))


def bound(p):
    """log p(Y) is at least this. The noise is a variance for each level."""
    ell, size, noise, v = (jnp.exp(p[k]) for k in ("ell", "size", "noise", "v"))
    one, two = psi(p["mu"], v, p["Z"], ell, size)
    K, Psi2 = prior(p["Z"], ell, size), two.sum(0)

    def level(y, s):
        B = psd(K + Psi2 / s)
        r = one.T @ y / s
        fit = N * jnp.log(2 * jnp.pi * s) + gl.logdet(B) - gl.logdet(psd(K)) + y @ y / s - r @ gl.solve(B, r)
        return -0.5 * (fit + (N * size - jnp.trace(gl.solve_columns(psd(K), Psi2))) / s)

    distance = 0.5 * (v + p["mu"] ** 2 - 1 - jnp.log(v)).sum()
    return jax.vmap(level, (1, 0))(Y, noise).sum() - distance


def fit(Q, M=20, steps=300):
    start = jnp.linalg.svd(Y, full_matrices=False)[0][:, :Q] * jnp.sqrt(N)  # PCA
    p = dict(mu=start, v=jnp.full((N, Q), -2.3), Z=start[:M], ell=jnp.full(Q, 0.7), size=jnp.zeros(()), noise=jnp.full(D, -3.0))
    x, back = ravel_pytree(p)
    slope = jax.jit(jax.value_and_grad(lambda x: -bound(back(x)) / 1e3))
    best = minimize(lambda x: [np.asarray(a) for a in slope(x)], x, jac=True, method="L-BFGS-B", options=dict(maxiter=steps))
    return back(jnp.asarray(best.x))


for Q in (1, 4):
    p = fit(Q)
    weight = p["mu"].std(0) / jnp.exp(p["ell"])  # how much each number can change the curve
    print(f"{Q} hidden: bound {bound(p):.0f}, weights {jnp.sort(weight)[::-1].round(2)}")
```

The fit with one hidden number has a score of 1,776 and with four 2,337. The four weights are 0.88, 0.04, 0.03 and 0.03: one number does nearly all the work.

Here we could do the averages in $\gmat{\Psi}$ with a pencil, because the kernel is an RBF. For another kernel, `pyrox_gp.bgplvm_elbo(kernel, Z, x_mean, x_var, Y, noise_var)` gives the same score with averages over a grid of points, for up to three hidden numbers.
:::

::::{figure}
:label: fig-gp-lvm-meaning

:::{anywidget} figures/lvm.mjs
:css: figures/start.css

{
  "figure": "meaning",
  "alt": "300 blue dots, the dynamic height against the hidden number. They lie close to one S-shaped curve from 0.6 metres on the left to 1.8 metres in the middle, and then stay at 1.6 to 1.8 metres"
}
:::

The hidden numbers are computed, the rest is real.
::::

So what did it find? **The hidden number is the position across the current.** Its order is that of the dynamic height, with a rank correlation of 0.97, and the model only saw temperatures. At the warm end the points leave the straight part: there the height hardly changes any more, but the water still does.

Read such a picture with care. The hidden number has no unit, and no direction: turn all signs around, and the score is the same. Also the distances don't mean much. Only "close" and "far" and the order do.

(gp-lvm-step-4)=
### Step 4: Spare numbers are switched off

Uses [Eq. %s](#gp-lvm-eq-bound).

How many hidden numbers are enough? Give the model more than you think that it needs. If a number doesn't help, then the bound makes its length $\ell_q$ long, so that the curve doesn't change along it. And if it doesn't matter, its places go back to the prior, which costs nothing. The weight $\mathrm{sd}(\mu_q) / \ell_q$ shows what is left.

::::{figure}
:label: fig-gp-lvm-spare

:::{anywidget} figures/lvm.mjs
:css: figures/start.css

{
  "figure": "spare",
  "alt": "Three groups of five bars, for 30, 100 and 300 profiles. In each group the first bar is 1 and the others are below 0.1. With 30 profiles two of them are zero, with 300 profiles one"
}
:::

Computed, with five hidden numbers. For 30 and 100 profiles this is the mean over six draws.
::::

- **One number is always far ahead.** The others change the curve by a few percent of it.
- **More data switch more numbers on.** With 30 profiles two of the five stay at zero, with 300 only one. A small effect needs many profiles before it is worth its price.
- **The second number is the summer, a bit.** With two hidden numbers, a yearly wave explains 20 % of the second one, and 4 % of the first.

This is not a proof that there are three or four "real" numbers. The bound has many tops ([13.4](#gp-tops)), and from another start you may get another small bar.

(gp-lvm-step-5)=
### Step 5: A new profile

Uses [Eq. %s](#gp-lvm-eq-psi).

A ship drops a thermometer that only reaches 300 m. What is below? First we look for the hidden place of the new profile, with the same bound but only with the levels $\mathcal{O}$ that we have, and the curve stays as it is:

$$
\max_{\gvect{\mu}_*, \vect{v}_*} \; \sum_{d \in \mathcal{O}} \mathbb{E}_{q(\vect{x}_*)}[\log p(y_{*d} \mid \vect{x}_*)] - \mathrm{KL}(q(\vect{x}_*) \, \Vert \, p(\vect{x}_*))
$$ (gp-lvm-eq-new)

Then we predict the other levels at this uncertain place. This is [Eq. %s](#gp-raft-eq-moments) of the last tutorial, once for each level.

::::{figure}
:label: fig-gp-lvm-top

:::{anywidget} figures/lvm.mjs
:css: figures/start.css

{
  "figure": "top",
  "alt": "On the left a profile. Black dots are readings from the top, open circles the ones below that the model doesn't see. A blue line with a pale band follows them. On the right a blue bell for the hidden number, that gets narrow with more readings, over a flat dashed bell of the prior"
}
:::

Computed, for a test profile with a typical error. Take more readings from the top, and watch the hidden number.
::::

One reading at 10 m already says a lot, but the surface is also warm in summer. So the bell is wide. The readings at 100 and 160 m are below the summer, and they make it narrow.

:::{dropdown} Code: fill in the deep part, with `uncertain_bgplvm_predict`

```python
import gaussx_infer as gi
import pyrox_gp as px

p = fit(1)
ell, size, noise, v = (jnp.exp(p[k]) for k in ("ell", "size", "noise", "v"))
Z = p["Z"]
one, two = psi(p["mu"], v, Z, ell, size)
K, eye = prior(Z, ell, size), jnp.eye(len(Z))
inverse = lambda A: gl.solve_columns(psd(A), eye)
known = [inverse(K) - inverse(K + two.sum(0) / s) for s in noise]  # one (M, M) for each level
alpha = jnp.stack([gl.solve(psd(K + two.sum(0) / s), one.T @ y / s) for y, s in zip(Y.T, noise)], 1)  # (M, D)
k = lambda a, b: rbf_kernel(a[None], b[None], size, ell)[0, 0]
seen = LEVELS <= 300


def predict(x, var):
    """Mean and variance of all levels of the curve at an uncertain place."""
    place = gi.GaussianState(x, psd(jnp.diag(var)))
    rule = gi.GaussHermiteIntegrator(order=20)
    levels = [px.uncertain_bgplvm_predict(k, Z, alpha[:, [d]], lx.MatrixLinearOperator(known[d]), place, rule) for d in range(D)]
    return jnp.concatenate([m for m, _ in levels]), jnp.concatenate([s for _, s in levels])


@jax.jit
def loss(q, y):
    """What the seen levels say about the hidden number of a new profile."""
    x, var = q[:1], jnp.exp(q[1:])
    m, s = predict(x, var)
    return (0.5 * ((y - m) ** 2 + s) / noise)[seen].sum() + 0.5 * (var + x**2 - 1 - q[1:]).sum()


slope = jax.jit(jax.value_and_grad(loss))
new = jnp.asarray((test[:60] - middle) / scale)
errors, inside = [], []
for y in new:
    near = p["mu"][((one @ alpha - y)[:, seen] ** 2 / noise[seen]).sum(1).argmin()]  # the most similar profile
    q = minimize(lambda q: [np.asarray(a) for a in slope(q, y)], np.r_[near, -4.0], jac=True).x
    m, s = predict(jnp.asarray(q[:1]), jnp.exp(q[1:]))
    miss = np.asarray((y - m) * scale)[~seen]
    errors.append(miss)
    inside.append(abs(miss) < 1.645 * np.asarray(jnp.sqrt(s + noise) * scale)[~seen])
print(f"below 300 m: typical error {np.sqrt(np.mean(np.square(errors))):.2f} °C, 90 % ranges that hold {100 * np.mean(inside):.0f} %")

# the rival: a straight line, which is PCA
C = np.cov(np.asarray(Y).T)
w, V = np.linalg.eigh(C)
rest = w[:-1].mean()
C = (w[-1] - rest) * np.outer(V[:, -1], V[:, -1]) + rest * np.eye(D)
line = np.asarray(new)[:, seen] @ np.linalg.solve(C[np.ix_(seen, seen)], C[seen])
print(f"one component of PCA: {np.sqrt(np.mean(((line - new) * scale)[:, ~seen] ** 2)):.2f} °C")
```

With these 24 floats and 60 test profiles the error is 0.47 °C, and 0.62 °C for one component of PCA. Only 72 % of the 90 % ranges hold.
:::

(gp-lvm-test)=
## Does it hold?

We hide everything below 300 m in 300 profiles of other floats, and compare three ways.

::::{figure}
:label: fig-gp-lvm-score

:::{anywidget} figures/lvm.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "Three lines over the number of hidden numbers from 1 to 6. The error of PCA falls from 0.60 to 0.44 degrees, that of the Bayesian GP-LVM is 0.42 with one number and 0.40 with five, and the point estimates lie in between with 0.46 to 0.52"
}
:::

Computed. "Point estimates" is [Eq. %s](#gp-lvm-eq-point).
::::

| 300 profiles | Error below 300 m | 90 % ranges that hold | Factor that repairs them |
|:--|--:|--:|--:|
| The mean of all profiles | 2.27 °C | 98 % | — |
| PCA, 1 component | 0.60 °C | 82 % | 1.3 |
| PCA, 6 components | 0.44 °C | 90 % | 1.0 |
| Point estimates, 1 number | 0.52 °C | 49 % | 36 |
| Point estimates, 5 numbers | 0.48 °C | 32 % | 19 |
| Bayesian, 1 number | 0.42 °C | 71 % | 2.1 |
| Bayesian, 5 numbers | **0.40 °C** | 59 % | 3.0 |

- **One number on a curve is as good as six on a plane.** This is what we hoped for.
- **Point estimates are dangerous.** The error in °C looks fine. But the error bars are too small, for some levels by a lot, since the model thinks that its curve is exact.
- **Even the Bayesian ranges are too narrow.** This is [A3](#gp-lvm-a3). Six readings from the top that share their errors are counted as six independent ones. So the model is too sure of the hidden place, and more hidden numbers make it worse.
- **PCA is honest,** because its noise is large. If you have many profiles and don't care how many numbers you need, take PCA.

The repair is simple. Keep some profiles aside (here 200 of 40 other floats), and look by which factor the errors are larger than the error bars. Multiply all error bars by it. With this factor of 2.1 the ranges of the Bayesian model with one number hold in 90 % of the test.

(gp-lvm-cost)=
## What it costs

| Way | One step of the fit | The whole fit, one hidden number |
|:--|:--|--:|
| PCA | $\mathcal{O}(N D^2)$, once | below 1 ms |
| Point estimates | $\mathcal{O}(D N^3)$ | 17 s |
| Bayesian | $\mathcal{O}(N M^2 Q + D M^3)$ | 9 s |

The Bayesian version needs *less* time than the point estimates, because of the $M = 25$ inducing places. The memory is $\mathcal{O}(N M^2)$ for $\gmat{\Psi}_2$, and you can sum it up in pieces. All 78 fits of the comparison took less than four minutes on three cores.

(gp-lvm-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-lvm-a1), one smooth family | two groups that don't touch | a curve that jumps through empty space between them | a model for each group first |
| [A1](#gp-lvm-a1), smooth | hidden places in the wrong order from a bad start | neighbours on the curve that look different | start from PCA, and try several starts |
| [A2](#gp-lvm-a2), nothing known about the places | you know the time or the latitude | a hidden number that is the latitude with noise | put the known input into the kernel, and hide only the rest |
| [A3](#gp-lvm-a3), independent noise | levels close to each other | ranges that are too narrow | the factor above, or fewer levels |

(gp-lvm-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| many observations, and you only want to compress them | PCA |
| few numbers matter, or the data are clearly bent | the Bayesian GP-LVM |
| a quick picture in two dimensions | point estimates, and don't trust their error bars |
| you know the input, but not exactly | [14.1](#gp-raft) for a new place, [Part III, step 8](#gp-unknowns-step-8) for the readings |
| you know the inputs, but they are too many | [12.2](#gp-deep-kernel), a network that finds the few that matter |

If you remember one thing: **a hidden number is a guess, so treat it as one.** It needs a prior, an error bar, and a test on data that it has never seen.

(gp-lvm-words)=
## Words and symbols

:::{glossary}
GP-LVM
: Gaussian process latent variable model. A GP regression whose inputs are unknown and learned from the outputs.

Hidden number
: A coordinate of the input that nobody measured. Also called a latent variable.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_{nd}$, $\vect{y}_d$, $\mat{Y}$ | standardised temperatures of profile $n$ at level $d$ | $\mathbb{R}$, $\mathbb{R}^N$, $\mathbb{R}^{N \times D}$ | — |
| $N$, $D$, $Q$, $M$ | profiles, levels, hidden numbers, inducing places | 300, 12, 1 to 5, 25 | — |
| $\vect{x}_n$, $\mat{X}$ | hidden places | $\mathbb{R}^Q$, $\mathbb{R}^{N \times Q}$ | — |
| $\gvect{\mu}_n$, $\vect{v}_n$ | mean and variance of a hidden place | $\mathbb{R}^Q$ | — |
| $\mat{Z}$, $\mat{K}$ | inducing places, and their covariance | $\mathbb{R}^{M \times Q}$, $\mathbb{R}^{M \times M}$ | — |
| $\gmat{\Psi}_1$, $\gmat{\Psi}_2$ | the kernel, and products of two, averaged over $q$ | $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M \times M}$ | — |
| $\ell_q$, $\sigma_f^2$, $\sigma_d^2$ | length of a hidden number, size, noise of a level | $\mathbb{R}_{>0}$ | — |
| $\mathcal{O}$ | the levels that were seen | 6 of 12 | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-one-number/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-one-number).
