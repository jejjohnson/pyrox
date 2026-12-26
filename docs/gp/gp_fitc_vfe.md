---
title: "10.1 · Same inducing points, two meanings: FITC and VFE"
subtitle: "Gaussian processes · an approximate posterior, moment form"
short_title: "10.1 FITC and VFE"
description: "How noisy is one reading of a satellite that measures the salt of the sea? Nine days over the plume of the Amazon, and a few hundred inducing places that can't see everything. FITC calls the rest noise, VFE takes it off the score. What each choice does to the noise that we find, and how one of the two can make it disappear."
label: "gp-fitc-vfe"
date: "2026-12-26"
keywords: ["Gaussian processes", "inducing points", "FITC", "VFE", "variational inference", "power expectation propagation", "sea surface salinity", "SMOS", "Amazon plume", "gaussx"]
abbreviations:
  FITC: Fully independent training conditional
  KL: Kullback–Leibler
  VFE: Variational free energy
---

+++ {"part": "abstract"}

A satellite measures the salt in the sea off the mouth of the Amazon, and we want to know how noisy one reading is. A Gaussian process can tell us, because the noise is one of its settings. With a few hundred inducing places it is cheap, but the places don't see everything. There are two ways to deal with the part that they miss, and both are one line of code. FITC calls it noise and gets another model. VFE takes it off the score and gets a bound on the right one. We compare both with the exact GP in eight different weeks of the year, and with pairs of passes that need no GP at all. VFE always finds too much noise. FITC is closer, until we let it move its places. Then it tells us that the satellite has no noise. It is the first page of the chapter, and the others use its notation.

+++

(gp-fitc-vfe-problem)=
## The problem

In [chapter 9](#gp-lowrank) we replaced the prior by a simpler one and solved that one exactly. In this chapter we do something else: the prior stays as it is, and we **shorten the answer**. The posterior is summarised by the values of the field at a few places. The two ideas use the same matrices and often the same code, and it is easy to mix them up. So we begin with the one case where they are next to each other, line by line.

### Running example: How noisy is one reading?

The Amazon brings more water into the sea than any other river. It is fresh, so it floats, and the currents carry it more than a thousand kilometres into the Atlantic. From space we can see it as a tongue with little salt. The satellite {abbr}`SMOS (Soil Moisture and Ocean Salinity)` listens to the weak microwave radiation of the sea surface, and this changes a bit with the salt [@boutin2018]. Salinity is given in {abbr}`psu (practical salinity units)`, which is about grams of salt per kilogram of water. The open Atlantic has 36 or 37, and the plume 30 to 34.

The signal is tiny, so the readings are noisy. **How noisy?** If we know it, we can say how many passes we have to average, and how much a single pass is worth next to a ship. We take nine days, from the 2nd to the 10th of September 2024.

::::{figure}
:label: fig-gp-fitc-vfe-data

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "The sea off the mouth of the Amazon. A blue tongue of fresh water leaves the coast, turns to the east near 7 degrees north and reaches 40 degrees west. The water around it is orange and salty. A second button shows single passes, which are strips full of speckle"
}
:::

The real readings, in cells of 25 km. Look at single passes: the plume is there each time, and so is the speckle.
::::

Neighbouring cells share a part of their error, since the antenna sees about 45 km at once. So from here on we use every third cell in both directions, and the readings are 75 km apart.

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings in nine days, every third cell | $N$ | 3,347 | — |
| Lowest and highest reading |  | 16.9 to 38.8 | psu |
| Mean |  | 35.1 | psu |
| Standard deviation |  | 1.59 | psu |
| Table $\mat{A}$ in double precision | $8 N^2$ | 90 | MB |

This is small enough for the exact GP, and we chose it for this reason: on this page we always want to know the right answer. For the [whole season](#gp-fitc-vfe-season) it is not possible any more.

**An answer without any GP.** SMOS flies north in the morning and south in the evening, and often the two see the same cell within a day. In the difference of the two readings the salinity drops out, and what is left are two errors. So the spread of the difference, divided by $\sqrt{2}$, is the noise of one reading. We have 950 such pairs, and they give **0.65 psu**. No method on this page gets to see this number. It is our judge.

:::{aside}
It is not perfect. In a day the sea changes a bit, and this makes the number too large. An error that both passes share makes it too small.
:::

:::{dropdown} Code: download the nine days

```python
import io
import re
import urllib.request

import h5py
import numpy as np

# one file per day and direction, from the public bucket of Copernicus Marine
BUCKET = "https://s3.waw3-1.cloudferro.com/mdl-native-12/"
FOLDER = (
    "native/MULTIOBS_GLO_PHY_SSS_L3_MYNRT_015_014/"
    "cmems_obs-mob_glo_phy-sss_mynrt_smos-{}_P1D_202411/2024/"
)
# 2 September 2024, counted from 1 January 2000
START = 9011


def read(key):
    """Longitude, latitude, day, salinity and direction, for every third cell."""
    raw = urllib.request.urlopen(BUCKET + key).read()
    with h5py.File(io.BytesIO(raw)) as file:
        lat, lon = file["lat"][:], file["lon"][:]
        i, j = np.meshgrid(np.arange(len(lat)), np.arange(len(lon)), indexing="ij")
        # stored as whole numbers: thousandths above 30, and −32,767 for nothing
        stored = file["Sea_Surface_Salinity"][0]
        salt = 30 + stored / 1000
        time = file["Mean_Acq_Time"][0] - START
        good = (stored > -32767) & (file["Sea_Surface_Salinity_QC"][0] == 0)
        good &= (time >= 0) & (time < 9) & (i % 3 == 0) & (j % 3 == 0)
        good &= (lon[j] > -60) & (lon[j] < -36) & (lat[i] > 2) & (lat[i] < 17)
        up = np.full(good.sum(), "smos-asc" in key)
        return lon[j][good], lat[i][good], time[good], salt[good], up


parts = []
for way in ("asc", "des"):
    url = f"{BUCKET}?list-type=2&prefix={FOLDER.format(way)}"
    keys = re.findall(r"<Key>(.*?)</Key>", urllib.request.urlopen(url).read().decode())
    # one file more on each side, because a pass can be around midnight
    days = [f"202409{day:02d}T00" for day in range(1, 12)]
    parts += [read(key) for key in keys if any(day in key for day in days)]
lon, lat, day, salt, up = map(np.concatenate, zip(*parts, strict=True))
```
:::

(gp-fitc-vfe-idea)=
## The idea

**ELI5: the newspaper.** A newspaper has 20 correspondents, and they have to cover a whole country. Everything that happens close to one of them is in the paper. What happens far away from all of them is not. Two editors have to deal with this.

The first one prints: "Whatever our correspondents didn't see was pure chance." This is convenient, because now the newspaper explains everything. But some of these things did have a reason, and only nobody was there. The second editor changes nothing in the story, and prints a number below it: "This is how much of the country we did not cover." This number is subtracted from the grade of the newspaper.

The correspondents are the **inducing places**. The first editor is FITC and the second one is VFE. Now imagine that both are allowed to send their people somewhere else to get a better grade. The second editor can only win by covering more. The first one can also win by finding good places for the "pure chance".

:::{prf:algorithm} Learn the settings with inducing places
:label: gp-fitc-vfe-alg

**Input:** readings $\vect{y}$ at $\mat{X}$, a kernel $k$, the number of places $M$.

1. Spread $M$ places $\mat{Z}$ over the readings, and compute what goes through them and what is lost ([Step 1](#gp-fitc-vfe-step-1)).
2. Decide what the lost part is: noise ([Step 2](#gp-fitc-vfe-step-2)), or a fine ([Step 3](#gp-fitc-vfe-step-3)).
3. Climb the score over the settings $\gvect{\theta}$, and for VFE also over the places if you like ([Step 6](#gp-fitc-vfe-step-6)).
4. Do it again with more places. If the noise still moves, then it is not the noise of the instrument ([Step 5](#gp-fitc-vfe-step-5)).

**Output:** settings, a map with error bars, and for VFE a score that the exact one can only be above.
:::

(gp-fitc-vfe-model)=
## The model

Let $y_n$ be the reading $n = 1, \dots, N$ in psu, after we take out the mean of its direction of flight. It was taken at $\vect{x}_n \in \mathbb{R}^3$, which is km to the east, km to the north, and days.

:::{prf:assumption} The kernel
:label: gp-fitc-vfe-a1
:enumerator: A1

The salinity around its mean is a Gaussian process, $f \sim \mathcal{GP}(0, k)$, with the Matérn-3/2 kernel

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{3} \, d \right) \exp \! \left( -\sqrt{3} \, d \right)
$$ (gp-fitc-vfe-eq-kernel)

where $d$ is the distance between the two in lengthscales, with one for the east, one for the north and one for the time.
:::

:::{aside}
**A1 breaks** because the plume is much rougher than the open ocean, and one kernel has to do both.
:::

:::{prf:assumption} The noise
:label: gp-fitc-vfe-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$

independent of all others. This $\sigma_\varepsilon$ is the number that we want to know.
:::

:::{aside}
**A2 breaks** a bit. At 75 km the errors of two cells are still correlated by about 0.2, and at the edge of a pass the instrument is worse than in the middle.
:::

With $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$ the exact score is

$$
\log p(\vect{y} \mid \gvect{\theta}) = \log \mathcal{N}(\vect{y}; \vect{0}, \mat{A})
$$ (gp-fitc-vfe-eq-exact)

Its highest point is at $\sigma_f = 1.83$ psu, lengthscales of 224 km to the east, 250 km to the north and 4.5 days, and a noise of **0.63 psu**. This agrees well with the crossing passes. So the question of this page has an answer, and we can see which of the cheap methods find it.

:::{dropdown} Code: inputs and kernel

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)

# Shapes: N = 3,347 readings, D = 3 inputs (km east, km north, days)
# (N, D)
X = jnp.stack(
    [(lon + 60) * 111.2 * np.cos(np.radians(9.5)), (lat - 2) * 111.2, day], 1
)
# each direction of flight has its own mean
y = jnp.asarray(salt - np.where(up, salt[up].mean(), salt[~up].mean()))

# θ = log(σ_f, ℓ_east, ℓ_north, ℓ_time, σ_ε), as the exact GP finds them
theta = jnp.log(jnp.array([1.83, 224.0, 250.0, 4.5, 0.629]))


def kernel(theta):
    return kl.Matern(jnp.exp(theta[1:4]), jnp.exp(2 * theta[0]), nu=1.5)
```
:::

(gp-fitc-vfe-step-1)=
### Step 1: What goes through the places, and what is lost

Uses [A1](#gp-fitc-vfe-a1).

We choose $M$ places $\mat{Z}$ and look at the field there, $\vect{u} = f(\mat{Z})$. Here a place is a point in the sea **and** a day. If we knew $\vect{u}$, what would we know about the salinity at a reading? This is a GP with $M$ perfect readings, so we can write it down:

$$
f(\vect{x}_n) \mid \vect{u} \sim \mathcal{N} \! \left( \vect{k}_n^\top \mat{K}_{ZZ}^{-1} \vect{u}, \; v_n^\perp \right)
$$ (gp-fitc-vfe-eq-given)

where $\vect{k}_n \in \mathbb{R}^M$ has the kernel between the reading and the places. The mean is what goes through the places. The variance is what they can't see:

$$
v_n^\perp = k(\vect{x}_n, \vect{x}_n) - \vect{k}_n^\top \mat{K}_{ZZ}^{-1} \vect{k}_n
$$ (gp-fitc-vfe-eq-lost)

We call it the {term}`lost variance <Lost variance>`. It is zero at a place and close to $\sigma_f^2$ far away from all of them. As in [9.1](#gp-lowrank-step-3), the covariance that does go through is

$$
\mat{Q}_{XX} = \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX} = \mat{U} \mat{U}^\top
$$ (gp-fitc-vfe-eq-nystrom)

with $\mat{U} \in \mathbb{R}^{N \times M}$, so everything we need costs $N M^2$ and not $N^3$. The $v_n^\perp$ are the diagonal of $\mat{K}_{XX} - \mat{Q}_{XX}$.

Up to here there is nothing to decide. Both methods have the same $\mat{Z}$, the same $\mat{Q}_{XX}$ and the same $v_n^\perp$. With 400 places a typical reading loses 0.51 psu, which is almost as much as the noise. So it matters what we do with it.

:::{dropdown} Code: through the places

```python
def spread(count):
    """Rows of X that keep their distance: always the one farthest from those before."""
    x = np.asarray(X / jnp.exp(theta[1:4]))
    rows = [int(((x - x.mean(0)) ** 2).sum(1).argmin())]
    far = ((x - x[rows[0]]) ** 2).sum(1)
    while len(rows) < count:
        rows.append(int(far.argmax()))
        far = np.minimum(far, ((x - x[rows[-1]]) ** 2).sum(1))
    return X[np.array(rows)]


# U with U Uᵀ = Q_XX, and v⊥ = diag(K_XX − Q_XX)
# (M, D), (N, D) → (N, M), (N,)
def through(theta, Z, x):
    k = kernel(theta)
    size2 = jnp.exp(2 * theta[0])
    # L_ZZ L_ZZᵀ = K_ZZ
    L_ZZ = jnp.linalg.cholesky(k(Z, Z) + 1e-6 * size2 * jnp.eye(len(Z)))
    # U = K_XZ L_ZZ⁻ᵀ
    U = jax.scipy.linalg.solve_triangular(L_ZZ, k(Z, x), lower=True).T
    return U, jnp.maximum(size2 - (U**2).sum(1), 0.0)


Z = spread(400)
U, lost = through(theta, Z, X)
print(f"{jnp.sqrt(lost.mean()):.2f} psu are lost at a typical reading")
```
:::

(gp-fitc-vfe-step-2)=
### Step 2: FITC, the lost part is noise

Uses [Eq. %s](#gp-fitc-vfe-eq-given) and [A2](#gp-fitc-vfe-a2).

:::{prf:assumption} Nothing is left between two readings
:label: gp-fitc-vfe-a3
:enumerator: A3

Once we know $\vect{u}$, what is lost at one reading has nothing to do with what is lost at another one:

$$
\tilde{p}(\vect{f} \mid \vect{u}) = \prod_{n=1}^{N} p(f(\vect{x}_n) \mid \vect{u})
$$
:::

:::{aside}
**A3 breaks** if two readings are close to each other and far from all places. They see the same eddy, and FITC treats it as two accidents.
:::

Each reading then has two independent errors on top of what goes through: the lost part with the variance $v_n^\perp$, and the instrument with $\sigma_\varepsilon^2$. Variances of independent things add up, so

$$
y_n \mid \vect{u} \sim \mathcal{N} \! \left( \vect{k}_n^\top \mat{K}_{ZZ}^{-1} \vect{u}, \; \sigma_\varepsilon^2 + v_n^\perp \right)
$$

Now $\vect{u} \sim \mathcal{N}(\vect{0}, \mat{K}_{ZZ})$ is integrated out. All of this is Gaussian, and we get {abbr}`FITC (Fully independent training conditional)` [@snelson2006; @quinonero2005]:

$$
\log \tilde{p}(\vect{y} \mid \gvect{\theta}) = \log \mathcal{N}(\vect{y}; \vect{0}, \tilde{\mat{A}})
$$

$$
\tilde{\mat{A}} = \mat{Q}_{XX} + \op{diag}(\vect{v}^\perp) + \sigma_\varepsilon^2 \mat{I}
$$ (gp-fitc-vfe-eq-fitc)

The diagonal of $\tilde{\mat{A}}$ is now exactly the one of $\mat{A}$. Every single reading has the right variance, and only what two readings have in common is wrong. The tilde says that this is **another model**, as in chapter 9. Its score is an honest score, but it belongs to a sea in which A3 is true.

(gp-fitc-vfe-step-3)=
### Step 3: VFE, the lost part is a fine

Uses [Eq. %s](#gp-fitc-vfe-eq-given) and [A2](#gp-fitc-vfe-a2).

This time we don't touch the model. We only look for a cheap number that is never above its score. For a given $\vect{u}$, the logarithm of an average is never smaller than the average of the logarithm (Jensen's inequality), so

$$
\begin{aligned}
\log p(\vect{y} \mid \vect{u}) &= \log \mathbb{E}_{p(\vect{f} \mid \vect{u})} \left[ p(\vect{y} \mid \vect{f}) \right] \\
&\ge \mathbb{E}_{p(\vect{f} \mid \vect{u})} \left[ \log p(\vect{y} \mid \vect{f}) \right]
\end{aligned}
$$

The right-hand side is easy. $\log p(\vect{y} \mid \vect{f})$ is a sum over the readings, and each term has a square $(y_n - f_n)^2$ in it. The average of this square is the square with the mean of $f_n$, plus the variance of $f_n$, and this is $v_n^\perp$. So

$$
\log p(\vect{y} \mid \vect{u}) \ge \log \mathcal{N} \! \left( \vect{y}; \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \vect{u}, \sigma_\varepsilon^2 \mat{I} \right) - \frac{1}{2 \sigma_\varepsilon^2} \sum_{n=1}^{N} v_n^\perp
$$

The last term doesn't depend on $\vect{u}$, so it stays outside when we integrate $\vect{u}$ out. What we get is the bound of Titsias [@titsias2009], and the method is called {abbr}`VFE (Variational free energy)`:

$$
\mathcal{F} = \log \mathcal{N}(\vect{y}; \vect{0}, \mat{Q}_{XX} + \sigma_\varepsilon^2 \mat{I}) - \frac{1}{2 \sigma_\varepsilon^2} \sum_{n=1}^{N} v_n^\perp
$$ (gp-fitc-vfe-eq-bound)

$$
\mathcal{F} \le \log p(\vect{y} \mid \gvect{\theta})
$$

Note that there was no A3 here. We never said that the lost parts are independent. They still have their full covariance, and the inequality is the price for not looking at it.

**What is the summary?** The bound belongs to an approximate posterior, in which we believe $q(\vect{u}) = \mathcal{N}(\vect{m}, \mat{S})$ about the places and everything else follows from the **original** kernel, $q(f, \vect{u}) = p(f \mid \vect{u}) \, q(\vect{u})$. With the best $\vect{m}$ and $\mat{S}$, the distance to the exact score has a name ([Part II](#gp-approx-step-11) derives it):

$$
\log p(\vect{y} \mid \gvect{\theta}) - \mathcal{F} = \mathrm{KL}(q \Vert p(\cdot \mid \vect{y}))
$$ (gp-fitc-vfe-eq-gap)

So a higher bound at the same settings means a better summary of the right answer. FITC has nothing like this. If its score goes up, then we only know that its own model likes the readings better.

**Numbers check.** Take one reading of $y = 2$ psu, one place 75 km north of it, and round numbers: $\sigma_f^2 = 3.35$, $\sigma_\varepsilon^2 = 0.40$, $\ell = 250$ km. Then 2.74 of the 3.35 psu² go through the place, and $v^\perp = 0.61$.

| | Variance of the reading | $\log \mathcal{N}$ | Fine | Score |
|:--|:--|--:|--:|--:|
| Exact | 3.35 + 0.40 = 3.75 | −2.11 | — | −2.11 |
| FITC | 2.74 + 0.61 + 0.40 = 3.75 | −2.11 | — | −2.11 |
| VFE | 2.74 + 0.40 = 3.14 | −2.13 | 0.61 / 0.80 = 0.76 | −2.89 |

With a single reading FITC is exact ✓, since it can only be wrong about what two readings have in common. And VFE is below the exact score ✓.

**Units check.** The fine is psu² divided by psu², so it has no unit, like the logarithm next to it ✓.

::::{figure}
:label: fig-gp-fitc-vfe-strip

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "strip",
  "alt": "Salinity against latitude along 47 degrees west. The readings fall from 36 to about 32 near 9 degrees north and rise again. A dashed line is the exact map. The coloured map goes through a chosen number of inducing places, with a narrow and a wide band"
}
:::

One pass along 47° W, straight across the plume. Everything is computed in your browser, with the settings of the exact GP. Take places away and switch between the two meanings. The maps are not very different, and the scores are.
::::

:::{dropdown} Code: the same places, three scores

The last of the three comes in [Step 7](#gp-fitc-vfe-step-7).

```python
import gaussx_infer as gi
import gaussx_linalg as gl


# (5,), (M, D) → ()
def score(theta, Z, way):
    U, lost = through(theta, Z, X)
    noise2 = jnp.exp(2 * theta[4]) * jnp.ones(len(y))
    if way == "fitc":
        # D = σ_ε² + v⊥, and no fine
        D, fine = noise2 + lost, 0.0
    elif way == "vfe":
        # D = σ_ε², and Σ v⊥ / 2σ_ε²
        D, fine = noise2, 0.5 * (lost / noise2).sum()
    elif way == "tight":
        # D = σ_ε², and ½ Σ log(1 + v⊥ / σ_ε²), see Step 7
        D, fine = noise2, 0.5 * jnp.log1p(lost / noise2).sum()
    # today (gaussx)
    # log 𝒩(y ∣ 0, U Uᵀ + D) − fine
    A = gl.low_rank_plus_diag(D, U, psd=True)
    return gi.log_marginal_likelihood(jnp.zeros(len(y)), A, y) - fine


# log 𝒩(y ∣ 0, K_XX + σ_ε² I)
def exact_score(theta):
    A = kernel(theta)(X, X) + jnp.exp(2 * theta[4]) * jnp.eye(len(y))
    L = jnp.linalg.cholesky(A)
    a = jax.scipy.linalg.solve_triangular(L, y, lower=True)
    return -0.5 * (a @ a + len(y) * jnp.log(2 * jnp.pi)) - jnp.log(jnp.diag(L)).sum()


print(f"exact {exact_score(theta):.0f}")
for way in ("fitc", "vfe", "tight"):
    print(f"{way} {score(theta, Z, way):.0f}")
```

This prints −4,199 for the exact GP, −4,350 for FITC, −5,582 for VFE and −5,281 for the tighter bound. For the VFE score alone there is also a ready function, `gi.collapsed_elbo`, and it gives the same number.
:::

(gp-fitc-vfe-step-4)=
### Step 4: What this does to the noise

Uses [Eq. %s](#gp-fitc-vfe-eq-fitc) and [Eq. %s](#gp-fitc-vfe-eq-bound).

Until now we held the settings. But we want to **learn** the noise, so we have to look at where each score has its peak. We can already guess it from the two formulas.

**VFE pushes the noise up.** $\sigma_\varepsilon^2$ is in the denominator of the fine. How much does the bound gain if we raise the noise a bit?

$$
\frac{\partial}{\partial \sigma_\varepsilon^2} \left( - \frac{1}{2 \sigma_\varepsilon^2} \sum_{n=1}^{N} v_n^\perp \right) = \frac{1}{2 \sigma_\varepsilon^4} \sum_{n=1}^{N} v_n^\perp \ge 0
$$ (gp-fitc-vfe-eq-push)

This is always positive. So on top of what the readings say, there is a push towards more noise, and it only stops when nothing is lost any more. There is a second way to a smaller fine: a longer lengthscale. Then the places see more, and $v_n^\perp$ shrinks. So we expect a sea that is too noisy **and** too smooth.

**FITC pushes the noise down.** In $\tilde{\mat{A}}$ the noise only appears as the sum $\sigma_\varepsilon^2 + v_n^\perp$. If the same total is needed to explain the scatter, and $v_n^\perp$ already has a part of it, then less is left for the instrument. In the extreme case the lost variance does everything, and $\sigma_\varepsilon$ can go to zero.

There is one more effect, and it is the same for both. What the places can't describe is still in the readings, for example the sharp edge of the plume. It has to go somewhere, and the only somewhere is the noise. So with few places both methods find too much, and FITC then corrects it downwards.

::::{figure}
:label: fig-gp-fitc-vfe-peak

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "peak",
  "alt": "Four curves of the score against the noise for the readings along one line. The dashed exact curve is the highest of the bounds. The peak of VFE is further to the right and lower, that of the tighter bound is between, and that of FITC is close to the exact one"
}
:::

The same line as before. We try every noise from 0.3 to 2.2 psu, and the dots are the peaks. Computed in your browser. With few places the peak of VFE walks to the right. With 16 all of them meet.
::::

(gp-fitc-vfe-step-5)=
### Step 5: Add places

Tests [A3](#gp-fitc-vfe-a3).

Now all 3,347 readings. First we hold the exact settings and only add places:

::::{figure}
:label: fig-gp-fitc-vfe-gap

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "Nats below the exact score against the number of places, both on logarithmic scales. VFE falls from 12,600 with 25 places to 189 with 1,600. The tighter bound is about half of it with few places. FITC is much closer, from 1,600 to 15"
}
:::

Computed with all readings, at the settings of the exact GP.
::::

| Places | Lost at a typical reading | VFE is below by | FITC is below by | Map of VFE is off by | Map of FITC is off by |
|--:|--:|--:|--:|--:|--:|
| 100 | 0.98 psu | 5,074 nats | 681 nats | 0.54 psu | 0.53 psu |
| 400 | 0.51 psu | 1,351 nats | 134 nats | 0.30 psu | 0.33 psu |
| 1,600 | 0.19 psu | 189 nats | 15 nats | 0.08 psu | 0.09 psu |

Two things in this table are worth a second look. The **maps** are about equally good. And the **score** of FITC is ten times closer to the exact one. So is FITC simply better? For the value of the score, yes, here. But we can't use it. When the bound of VFE goes up by 1,000 nats, then we know that the summary has improved by 1,000 nats. An additional place can also never make it worse [@bauer2016]. FITC may go up or down, and it may end above the exact score, as we will see in [Step 6](#gp-fitc-vfe-step-6).

Now we let the settings go, and each score looks for its own favourite:

::::{figure}
:label: fig-gp-fitc-vfe-noise

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "On the left the noise that each score finds against the number of places. VFE falls from 1.05 to 0.72 psu and is still above the exact 0.63 with 1,600 places. FITC falls from 0.94 to 0.63 with 800 places. On the right the error of the map after fitting, which falls from 0.65 to 0.18 for VFE and to 0.10 for FITC"
}
:::

Computed with all readings. The green line is the noise from the crossing passes.
::::

| Places | Noise, VFE | Noise, FITC | Reach to the north, VFE | Reach to the north, FITC |
|--:|--:|--:|--:|--:|
| 100 | 0.94 psu | 0.81 psu | 1,471 km | 792 km |
| 400 | 0.82 psu | 0.67 psu | 1,132 km | 329 km |
| 1,600 | 0.72 psu | 0.65 psu | 483 km | 271 km |
| all readings, exact | 0.63 psu | 0.63 psu | 250 km | 250 km |

This is what we expected in [Step 4](#gp-fitc-vfe-step-4), and more of it than we thought. With 400 places VFE says that the satellite is a third worse than it is. It also says that the salinity hardly changes over a thousand kilometres, off the mouth of the largest river on Earth. If someone published this number as the noise of SMOS, then it would be a number about 400 inducing places.

**And the bound is only honest about the score.** After the fit, the map of VFE with 400 places is off by 0.39 psu, and it claims an error bar of 0.26 (on points every 100 km, in the middle of the nine days). At the settings of the exact GP it was off by 0.30 and claimed 0.59. So a VFE map can be too sure of itself. It is not the places that do this, it is the lengthscale that was stretched to please them.

:::{dropdown} Code: fit the settings

```python
from scipy.optimize import minimize


def climb(f, start, steps=60):
    slope = jax.jit(jax.value_and_grad(lambda p: -f(p)))
    down = lambda p: [np.asarray(v, float) for v in slope(p)]
    return minimize(down, start, jac=True, method="L-BFGS-B", options={"maxiter": steps})


for way in ("fitc", "vfe"):
    found = climb(lambda p: score(p, Z, way), theta)
    print(f"{way}: noise {np.exp(found.x[4]):.2f} psu, score {-found.fun:.0f}")
```

This prints a noise of 0.69 psu for FITC and 0.82 psu for VFE.
:::

(gp-fitc-vfe-step-6)=
### Step 6: Let the places move

Tests [A3](#gp-fitc-vfe-a3).

Where should the places be? So far we spread them evenly. But $\mat{Z}$ is in the score, so why not climb over it too? Many papers and most libraries do this. It adds three numbers for each place, so with 150 places we have 455 unknowns.

For VFE nothing can go wrong in principle. The places are not a part of the model, they only say how we summarise. A better $\mat{Z}$ gives a higher bound, and the bound is still a bound.

For FITC, $\mat{Z}$ is a part of $\tilde{\mat{A}}$. So these are 450 new settings of the **model**, and the score has every right to use them for something that we didn't think of:

::::{figure}
:label: fig-gp-fitc-vfe-move

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "move",
  "alt": "Two plots against the steps of the optimizer. The noise of FITC falls from 0.63 to below 0.01 psu, and that of VFE rises to 0.84. The score of FITC climbs above the dashed line of the exact GP, and that of VFE stays below it"
}
:::

Both climbs begin at the settings of the exact GP, with 150 evenly spread places. Drag the steps and watch what FITC does with the noise.
::::

| 150 places that move | Noise | Lost at a typical reading | Score against the exact one |
|:--|--:|--:|--:|
| VFE | 0.84 psu | 0.24 psu | 298 nats below |
| FITC | **0.0055 psu** | 0.79 psu | **503 nats above** |

FITC says that the satellite has no noise. And its score is 500 nats better than that of the exact GP, so if we only looked at scores, we would believe it.

Where did the noise go? It is in the second column. The scatter of the readings is still there, FITC only calls it by another name. The lost variance has grown to 0.79 psu at a typical reading, and it does the job of the noise. For FITC this is even the better noise, because $v_n^\perp$ is different at each reading. It is small close to a place and large far away from all of them. So by moving the places, FITC can choose where the sea is quiet and where it is restless. In the plume the scatter really is larger, so the readings like this.

In other words, the 150 places don't summarise the field any more. They describe **the noise**. Others have found the same with other data [@bauer2016]. The map from these settings is off by 0.41 psu, which is no disaster. But its error bar is 0.78 psu where the exact one is 0.41, since it now thinks that all the speckle is salt. It is largest off the mouth of the river, where the readings scatter the most.

:::{admonition} Tip: is this overfitting?
:class: tip dropdown

Not in the usual sense, where a model learns the readings by heart. FITC with moved places is a valid model with a noise that depends on the place. But it doesn't answer our question any more, because $\sigma_\varepsilon$ is not the noise of the instrument in it. And if we [hide a pass](#gp-fitc-vfe-test), then it also predicts worse than the others. If you want a noise that depends on the place, then it is better to say so and to write it into the model.
:::

:::{dropdown} Code: move the places

```python
M = 150
unit = jnp.exp(theta[1:4])
# all 455 numbers in one vector: five settings, and three for each place
start = jnp.concatenate([theta, (spread(M) / unit).ravel()])


def moving(p, way):
    return score(p[:5], p[5:].reshape(M, 3) * unit, way)


for way in ("fitc", "vfe"):
    found = climb(lambda p: moving(p, way), start, steps=200)
    print(f"{way}: noise {np.exp(found.x[4]):.3f} psu, score {-found.fun:.0f}")
```

This prints a noise of 0.011 psu and a score of −3,712. The figure and the table are from 600 steps instead of 200.
:::

(gp-fitc-vfe-step-7)=
### Step 7: Is there something in between?

Uses [Eq. %s](#gp-fitc-vfe-eq-fitc) and [Eq. %s](#gp-fitc-vfe-eq-bound).

One method gives all of the lost variance to the noise, and the other one gives none and pays a fine. So we could also give a part $\alpha$ to the noise and pay a fine for the rest. This is {abbr}`power EP (Power expectation propagation)` [@bui2017], and its score is

$$
\begin{aligned}
\mathcal{L}_\alpha = \log &\, \mathcal{N}(\vect{y}; \vect{0}, \mat{Q}_{XX} + \alpha \op{diag}(\vect{v}^\perp) + \sigma_\varepsilon^2 \mat{I}) \\
&- \frac{1 - \alpha}{2 \alpha} \sum_{n=1}^{N} \log \left( 1 + \frac{\alpha \, v_n^\perp}{\sigma_\varepsilon^2} \right)
\end{aligned}
$$ (gp-fitc-vfe-eq-power)

With $\alpha = 1$ the fine is gone and we have FITC. For $\alpha \to 0$ we use $\log(1 + x) \approx x$, the two $\alpha$ cancel, and we have VFE ✓. The grey line in the last two figures is $\alpha = 1/2$, and it is in the middle of the two in everything that we measured. It is no bound any more.

**Can we keep the bound and lower the fine?** Yes, and this is surprisingly new. In [Step 3](#gp-fitc-vfe-step-3) we kept the original $p(\vect{f} \mid \vect{u})$ in the summary, with its full lost variance, although the readings know better. Titsias now allows this variance to shrink, by its own factor at each reading [@titsias2025]. If the factor is $c_n$, then reading $n$ pays

$$
\frac{c_n v_n^\perp}{2 \sigma_\varepsilon^2} + \frac{1}{2} \left( c_n - 1 - \log c_n \right)
$$

The first part is the old fine, now smaller. The second one is the KL divergence that we pay for changing the variance. The derivative is zero at $c_n = 1 / (1 + v_n^\perp / \sigma_\varepsilon^2)$, and when we put this in, the fine becomes

$$
\mathcal{F}_{\text{tight}} = \log \mathcal{N}(\vect{y}; \vect{0}, \mat{Q}_{XX} + \sigma_\varepsilon^2 \mat{I}) - \frac{1}{2} \sum_{n=1}^{N} \log \left( 1 + \frac{v_n^\perp}{\sigma_\varepsilon^2} \right)
$$ (gp-fitc-vfe-eq-tight)

Since $\log(1 + x) \le x$, it is never below the old bound, and it costs nothing more. In the numbers check from above the fine goes from 0.76 to 0.46 nats.

Does it help? At the settings of the exact GP it does. With 100 places, 2,081 of the 5,074 missing nats are back. But for the noise it does almost nothing: with 400 places it finds 0.818 psu instead of 0.820. The reason is simple. After the fit, VFE has already made the lost variance small. It is 4 % of the noise variance on average, and for such small numbers $\log(1 + x)$ and $x$ are the same. The tighter bound is still free, so there is no reason not to take it. It only doesn't repair the noise here.

(gp-fitc-vfe-solved)=
### Running example: Eight weeks of 2024

One week can be luck. So we take eight windows of nine days, from January to December, and do all of it again in each of them.

::::{figure}
:label: fig-gp-fitc-vfe-windows

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "windows",
  "alt": "The noise in eight windows of the year. The crossing passes and the exact GP agree within 0.13 psu in each window. VFE is above both everywhere, by up to 0.37 psu. FITC with places that stay is a little above the exact GP, and with places that move it is at zero in all eight windows"
}
:::

The noise of one reading in each window. Switch to the places that may move.
::::

| Window begins | Crossing passes | Exact GP | VFE, 400 | FITC, 400 | 400 random readings | VFE, 150 moved | FITC, 150 moved |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 20 January | 0.84 | 0.81 | 0.84 | 0.82 | 0.80 | 0.85 | 0.009 |
| 5 March | 0.76 | 0.76 | 0.83 | 0.76 | 0.76 | 0.84 | 0.007 |
| 20 April | 0.70 | 0.64 | 1.01 | 0.90 | 0.81 | 1.02 | 0.009 |
| 5 June | 0.74 | 0.78 | 1.07 | 0.80 | 0.71 | 1.08 | 0.015 |
| 15 July | 0.66 | 0.66 | 0.91 | 0.78 | 0.80 | 0.93 | 0.006 |
| 2 September | 0.65 | 0.63 | 0.82 | 0.67 | 0.74 | 0.84 | 0.009 |
| 15 October | 0.78 | 0.74 | 0.85 | 0.76 | 0.76 | 0.86 | 0.007 |
| 30 November | 0.89 | 0.75 | 0.87 | 0.82 | 0.85 | 0.87 | 0.003 |

All numbers are in psu. "400 random readings" is the exact GP on so few readings, and the mean of five draws. The fits that move their places stop after 200 steps here, where FITC is still falling (0.009 psu in September, and 0.0055 after the 600 steps of Step 6).

**So how noisy is one reading?** Between 0.63 and 0.81 psu, depending on the week. The exact GP and the crossing passes agree to 0.03 psu on average, although they use completely different information. In November the difference is the largest (0.14), and there the passes to the north and to the south also differ by 0.6 psu as a whole, so this is not only noise.

And the approximations:

- **VFE is too high in all eight weeks**, by 0.18 psu on average and by up to 0.37. It is worst from April to July, when the plume has the most detail for the places to miss.
- **FITC with places that stay is much closer.** It is too high by 0.07 psu on average, and never below the exact one.
- **FITC with places that move says zero, eight out of eight times.** So this was no accident in September.
- **400 random readings are a serious competitor.** They are off by 0.06 psu on average, and nobody had to think about inducing places. But a single draw can be far away: in September the five draws are between 0.62 and 0.93.

This is what the maps look like in the middle of the nine days of September:

::::{figure}
:label: fig-gp-fitc-vfe-maps

:::{anywidget} figures/fitc_vfe.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Two maps, the salinity and its error bar. The exact one shows the plume as a blue tongue to the east. With 400 places the plume is smoother. After moving the places FITC has an error bar that is twice as large, with small quiet spots around the places"
}
:::

All with the settings that each method found for itself.
::::

:::{dropdown} Code: the map

```python
# mean and variance of the salinity at new places
# (M, D), (N_new, D) → (N_new,), (N_new,)
def predict(theta, Z, new, way):
    U, lost = through(theta, Z, X)
    D = jnp.exp(2 * theta[4]) + (lost if way == "fitc" else 0.0 * lost)
    # B = I + Uᵀ D⁻¹ U = L_B L_Bᵀ
    L_B = jnp.linalg.cholesky(jnp.eye(len(Z)) + (U / D[:, None]).T @ U)
    c = jax.scipy.linalg.solve_triangular(L_B, U.T @ (y / D), lower=True)
    u, lost_new = through(theta, Z, new)
    t = jax.scipy.linalg.solve_triangular(L_B, u.T, lower=True)
    # what the places don't see is still unknown there
    return t.T @ c, (t**2).sum(0) + lost_new


# the mouth of the Amazon to the open ocean, in the middle of the nine days
new = jnp.array([[east, 700.0, 4.5] for east in np.arange(800.0, 2600.0, 300.0)])
mean, var = predict(theta, Z, new, "vfe")
```
:::

(gp-fitc-vfe-test)=
### Running example: Hide whole passes

Until now we compared everything with the exact GP. But the sea doesn't know the exact GP. So we hide a whole pass, fit everything again without it, and predict its readings. Then the next pass, and so on, until each of the 22 passes with at least 20 readings was hidden once. A pass is a strip of up to 1,700 km, and the day before and the day after are there to help.

| Method | Error | Said | Inside two error bars | Nats per reading, against the exact GP | Better than the exact GP |
|:--|--:|--:|--:|--:|--:|
| Mean of all readings | 1.60 psu | 1.59 psu | 97 % | −0.55 ± 0.03 | 0 of 22 |
| 400 random readings | 1.16 psu | 0.95 psu | 93 % | −0.22 ± 0.06 | 3 of 22 |
| **FITC, 150 moved** | 1.02 psu | 0.85 psu | 89 % | **−0.35 ± 0.14** | 0 of 22 |
| FITC, 400 | 0.95 psu | 0.86 psu | 94 % | −0.05 ± 0.02 | 7 of 22 |
| VFE, 400 | 0.95 psu | 0.88 psu | 95 % | −0.05 ± 0.02 | 7 of 22 |
| VFE, 150 moved | 0.94 psu | 0.90 psu | 95 % | −0.04 ± 0.02 | 5 of 22 |
| Exact GP | 0.92 psu | 0.83 psu | 94 % | 0 | — |

"Said" is the error that the method expected. (All methods start from the settings and the mean of all readings, the hidden ones too. One pass moves the mean by less than 0.1 psu, so this doesn't decide anything.) Remember that the hidden readings are noisy themselves, so even a perfect map is off by about 0.65 psu here. The last two columns are over whole passes, with the standard error of the 22.

- **VFE and FITC with 400 places are the same**, and both are close to the exact GP. The wrong noise of VFE does no harm here, because what it adds to the noise it takes from the error bar of the sea, and for a new reading only the sum counts.
- **Moving the places helps VFE.** With 150 of them it is as good as with 400 that stay.
- **Moving the places hurts FITC.** It has the highest score of all on the readings that it has seen, far above the exact GP, and it is worse than the exact GP in every single pass that it has not seen. Close to a place it expects hardly any error, and this is expensive when it is wrong.
- 400 random readings were good for the noise. For the map they are the worst choice, since 2,900 readings are thrown away.

(gp-fitc-vfe-season)=
### Running example: The whole season

Now all of July, August and September 2024, again with every third cell. These are 34,903 readings, and the table has 9.7 GB. With its factor and the slopes for the fit it is over the 16 GB of our laptop, so here we have no exact answer any more. But we still have the passes that cross each other: 10,052 pairs say **0.70 psu**.

| 92 days, 34,903 readings | Noise | Reach to the north | Memory in time |
|:--|--:|--:|--:|
| Crossing passes, no GP | 0.70 psu | — | — |
| VFE, 400 places | 1.08 psu | 2,455 km | 492 days |
| VFE, 1,200 places | 1.02 psu | 1,778 km | 216 days |
| FITC, 400 places | 0.99 psu | 2,130 km | 424 days |
| FITC, 1,200 places | 0.87 psu | 1,464 km | 57 days |
| 3,000 random readings, three draws | 0.92 to 1.03 psu | 316 to 423 km | 53 to 70 days |

**Every fit is wrong here**, and we think for the same reason. An eddy or a piece of the plume is about 250 km wide and lives for a few days. In 92 days and a box of 2,600 by 1,700 km there are more than a thousand of them, and each one needs several places. We have 1,200 at most. So the places give up on the eddies and describe the season, and the eddies end up in the noise. The random readings have the same problem: with one reading in twelve, most eddies are seen only once, and what is seen only once looks like noise.

In the nine days of September, 400 places were not enough either. The season is ten times longer, so to be just as good (or as bad) it needs 4,000. The number of places grows with the size of the problem in lengthscales, not with the number of readings.

What we should do instead is simple. The satellite doesn't change from week to week, so we **learn the settings on a few short windows** with the exact GP, as we did [above](#gp-fitc-vfe-solved), and hold them. The windows from July and September say 0.66 and 0.63 psu, and that is much closer to 0.70 than anything in this table.

(gp-fitc-vfe-cost)=
## What it costs

| | Memory | Work for one look at the score |
|:--|:--|:--|
| The exact GP | $N^2$ | $N^3 / 3$ |
| FITC, VFE, power EP and the tighter bound | $N M$ | $N M^2$ |
| The same with places that move | $N M$ | $N M^2$, but many more looks |
| The exact GP on $n$ random readings | $n^2$ | $n^3 / 3$ |

There is no difference between FITC and VFE here. The two lines that differ cost nothing, so the price is never a reason to choose one of them.

For the season, one look at the score with its slopes takes 1.6 s with 400 places and 6.4 s with 1,200, on four cores. A fit needs about 25 looks. With 4,000 places it would be about a minute for one look. For comparison, the exact GP on the 3,347 readings of one window is a table of 90 MB.

(gp-fitc-vfe-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-fitc-vfe-a1), one kernel everywhere | the plume is rough and the ocean is smooth | misses along the edge of the plume | two kernels, or [local settings](#gp-local) |
| [A2](#gp-fitc-vfe-a2), independent noise | neighbouring cells share their error | the shared part ends up in the map | take fewer cells as we did, or [let a group count as one](#gp-lowrank-step-7) |
| [A3](#gp-fitc-vfe-a3), nothing left between readings (FITC) | the places are further apart than the eddies | a noise that depends on the places, down to zero | hold the places, or VFE |
| The places see almost everything (VFE) | the same | too much noise, a sea that is too smooth, error bars that are too small | more places, until the noise stops moving |

(gp-fitc-vfe-which)=
## Which one to use

| Your problem | Use |
|:--|:--|
| Up to about 10,000 readings | the exact GP, [chapter 3](#gp-ch3) |
| You want the **settings**: noise, lengthscale | the exact GP on a few windows that are small and keep all their readings. Then hold the result |
| You want the **map**, and you have the settings | VFE or FITC, they are the same. Take VFE and look at the bound |
| Everything at once, with places that you move | **VFE**, or the tighter bound. Never FITC |
| Everything at once, with places that stay | FITC is often closer. Do VFE too, and add places until both agree |
| Millions of readings | [10.2](#gp-svgp), mini-batches. They need a bound, so it is VFE |
| The noise really depends on the place | write it into the model, don't let the places do it |
| A rough field, where even 1,000s of places lose a lot | [neighbours](#gp-vecchia) or a [mesh](#gp-spde) |

(gp-fitc-vfe-chapter)=
## The rest of the chapter

All the other pages go on with the bound. What changes is how the summary is written, and what its $M$ numbers are:

| Page | What it changes |
|:--|:--|
| **10.1, this page** | what the lost part means |
| [10.2](#gp-svgp) | the readings come in small batches |
| [10.3](#gp-guides) | the shape of $q(\vect{u})$, and what $\vect{u}$ is |
| [10.4](#gp-whitened) | the same algebra as a small linear regression |
| [10.5](#gp-harmonic-features) | waves instead of places |
| [10.6](#gp-inducing-states) | places in time, for long records |
| [10.7](#gp-decoupled) | samples from the summary |

(gp-fitc-vfe-reference)=
## Words and symbols

:::{glossary}
Lost variance
: What is still unknown about the field at a reading when we know it at all inducing places.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$ | readings, inducing places | — | — |
| $\vect{y}$ | readings around their mean | $\mathbb{R}^{N}$ | psu |
| $\vect{x}_n$, $\mat{X}$ | place and day of a reading, all of them | $\mathbb{R}^{3}$, $\mathbb{R}^{N \times 3}$ | km, km, days |
| $\mat{Z}$, $\vect{u}$ | inducing places, the field there | $\mathbb{R}^{M \times 3}$, $\mathbb{R}^{M}$ | as $\mat{X}$, psu |
| $\mat{K}_{XX}$, $\mat{K}_{XZ}$, $\mat{K}_{ZZ}$ | tables of the kernel | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N \times M}$, $\mathbb{R}^{M \times M}$ | psu² |
| $\mat{Q}_{XX} = \mat{U} \mat{U}^\top$ | what goes through the places | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N \times M}$ | psu², psu |
| $v_n^\perp$, $\vect{v}^\perp$ | lost variance | $\mathbb{R}$, $\mathbb{R}^{N}$ | psu² |
| $\mat{A}$, $\tilde{\mat{A}}$ | covariance of the readings, exact and FITC's | $\mathbb{R}^{N \times N}$ | psu² |
| $\mathcal{F}$, $\mathcal{F}_{\text{tight}}$ | bounds on the exact score | $\mathbb{R}$ | nats |
| $q(\vect{u})$, $\vect{m}$, $\mat{S}$ | the summary, its mean and covariance | $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | psu, psu² |
| $\alpha$ | part of the lost variance that becomes noise | $\mathbb{R}$ | — |
| $\sigma_f$, $\ell$, $\sigma_\varepsilon$ | settings $\gvect{\theta}$ | $\mathbb{R}^{5}$ | psu, km or days, psu |
:::

Bauer, van der Wilk and Rasmussen [@bauer2016] go through the differences between FITC and VFE one by one, and it is still the best paper to read next.
