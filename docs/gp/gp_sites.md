---
title: "11.2 · Gaussian sites, and expectations under a Gaussian"
subtitle: "Gaussian processes · the likelihood isn't Gaussian"
short_title: "11.2 Gaussian sites"
description: "A radar altimeter measures how strong the wind is, but not where it blows to. We replace each speed by a made-up plain reading with its own error bar, a site, and then the map of the wind is a regression again. For this we need averages under a Gaussian: Gauss-Hermite, cubature, sigma points, and a straight line that fits on average."
label: "gp-sites"
date: "2026-12-26"
keywords: ["Gaussian processes", "Gaussian sites", "Gauss-Hermite", "cubature", "sigma points", "statistical linear regression", "wind", "altimeter", "ASCAT", "pyrox"]
abbreviations:
  ASCAT: Advanced Scatterometer
  TAO: Tropical Atmosphere Ocean array
---

+++ {"part": "abstract"}

Sometimes a reading doesn't fit into a GP. It is a count, a category, or a bent function of what we want to know. All methods of this chapter do the same thing with it. They replace it by a made-up plain reading with its own error bar, which is called a site. Then the map is a regression again, and we know how to solve that in four forms. On this page we look at the site itself, and at the tool that we need to make one: the average of a function under a Gaussian. The example is a satellite that measures how strong the wind is, but not where it blows to.

+++

(gp-sites-problem)=
## The problem

In [11.1](#gp-zoo) we wrote down likelihoods for many kinds of readings, and then we called a function for the posterior. Now we want to know what happens inside. Let $\vect{f}$ be the field at all readings. The prior is Gaussian, and the likelihood is a product with one factor for each reading:

$$
p(\vect{f} \mid \vect{y}) \propto \mathcal{N}(\vect{f} \mid \gvect{\mu}, \mat{K}) \prod_{n=1}^{N} p(y_n \mid f_n)
$$ (gp-sites-eq-posterior)

If each factor were Gaussian in $f_n$, then the product would be Gaussian and we could solve it with one matrix. So this page has two questions. **What does it mean to replace a factor by a Gaussian one? And how do we compute the averages that we need for this?** How to choose the *best* replacement is the subject of [11.3](#gp-laplace) to [11.5](#gp-vi). Here one simple recipe is enough.

### Running example: How strong, but not where to

A radar altimeter looks straight down and measures the height of the sea. It also hears how rough the water is, and this gives the speed of the wind. But it can't see the direction. A scatterometer like ASCAT looks from the side, from several angles, and it gives both.

In October 2026 the wind over the central Pacific turned around. Usually the trade winds blow from the east there. But on 11 October, the nine buoys within 2.5° of the equator reported 6.5 m/s from the west on average. This is a westerly wind burst. Our data are

- the **buoys** of the TAO array [@hayes1991]. They measure both parts of the wind, but there are only 18 to 20 of them in a box of 5,500 × 2,800 km,
- the **altimeters** of five satellites [@waves2026]. They cross the box about 21 times per day, and they only measure the speed.

From these we make a map of the wind for 5 to 14 October. **How strong was the wind between the buoys, and where did it blow to?** We don't use ASCAT [@winds2026]. It sees almost 80 % of the box on each day, so it can be our judge.

::::{figure}
:label: fig-gp-sites-data

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "A map of the equatorial Pacific from 160 degrees east to 150 degrees west. Narrow tracks of dots cross it from north to south, and their colour is the speed of the wind. Eighteen blue arrows on four lines of longitude are the buoys, and near the equator they point to the east. A button shows the winds of ASCAT, which cover nearly everything"
}
:::

The real readings of one day. An arrow points to where the air goes. The dots have a colour but no arrow, and this is the whole problem.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Speeds, means over 200 km of track | $N$ | 2,232 | — |
| Pieces of track behind each speed |  | 4 | — |
| Hidden numbers behind each speed | $D$ | 8 | — |
| Daily means of buoys |  | 186 | — |
| Error of a speed | $\sigma$ | 0.48 | m/s |
| Error of a buoy, east and north |  | 1.1 and 1.4 | m/s |
| ASCAT cells, only for the judge |  | 20,000 | — |

The settings and errors come from the ten days before, so they haven't seen these winds. Only three of the five satellites met ASCAT in that time, and we use their error for all of them.

:::{dropdown} Code: download two days

To keep the code on this page fast, it only uses 9 and 10 October, and speeds up to 1,200 km from 175° W. This needs no login, but the package `netCDF4`.

```python
import csv
import io
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np

STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-05"
FILES = "native/WAVE_GLO_PHY_SWH_L3_NRT_014_001/cmems_obs-wave_glo_phy-swh_nrt_"
TAO = (
    "https://coastwatch.pfeg.noaa.gov/erddap/tabledap/pmelTaoDyW.csv0"
    "?latitude,longitude,time,WU_422,WV_423"
    "&time%3E=2026-10-05&time%3C=2026-10-15&longitude%3E=160&longitude%3C=210"
    "&latitude%3E=-12.5&latitude%3C=12.5"
)
START = np.datetime64("2026-10-05T00")


def read(url):
    return urllib.request.urlopen(url, timeout=300).read()


def flat(lat, lon, hours):
    """Km east of 185° E, km north of the equator, hours since START."""
    return np.stack([(lon - 185) * 111.2, lat * 111.2, hours], -1)


def track(raw):
    """One reading a second: place (n, 3) and speed (n,)."""
    with netCDF4.Dataset("memory", memory=raw) as nc:
        names = "time", "latitude", "longitude", "WIND_SPEED"
        t, lat, lon, v = (np.ma.filled(nc[n][:].astype(float), np.nan) for n in names)
    hours = t / 3600 - (START - np.datetime64("2000-01-01T00")) / np.timedelta64(1, "h")
    lon = lon % 360
    keep = (abs(lat) < 12.5) & (abs(lon - 185) < 25) & np.isfinite(v)
    keep &= (hours >= 96) & (hours < 144)
    return flat(lat, lon, hours)[keep], v[keep]


def files(key):
    """The addresses of one satellite's files from 8 to 10 October."""
    found = read(f"{STORE}?list-type=2&prefix={FILES}{key}-l3_PT1S_202211/2026/10/")
    names = re.findall(r"<Key>(.*?)</Key>", found.decode())
    days = "20261008", "20261009", "20261010"
    return [f"{STORE}/{n}" for n in names if n.split("_")[-3][:8] in days]


# where (N, 4, 3), four pieces of 52 km for each reading, and their mean speed (N,)
where, y = [], []
with ThreadPoolExecutor(16) as pool:
    for satellite in "c2", "j3", "s3a", "s3b", "s6a":
        x, v = map(np.concatenate, zip(*map(track, pool.map(read, files(satellite)))))
        _, first = np.unique(np.round(x[:, 2] * 3600), return_index=True)
        x, v = x[first], v[first]
        for one in np.split(
            np.arange(len(x)), np.flatnonzero(np.diff(x[:, 2]) > 0.2) + 1
        ):
            piece = ((x[one, 2] - x[one[0], 2]) * 3600 / 7.4).astype(int)
            for n in range(piece[-1] // 4 + 1):
                four = [one[piece == 4 * n + k] for k in range(4)]
                if min(map(len, four)) >= 5:
                    where.append([x[p].mean(0) for p in four])
                    y.append(np.mean([v[p].mean() for p in four]))
where, y = np.array(where), np.array(y)
near = abs(where[..., 0].mean(1)) < 1200
where, y = where[near], y[near]

rows = [r for r in csv.reader(io.StringIO(read(TAO).decode())) if "NaN" not in r]
lat, lon, east, north = np.array([[r[0], r[1], r[3], r[4]] for r in rows], float).T
hours = [(np.datetime64(r[2][:-1]) - START) / np.timedelta64(1, "h") for r in rows]
moored = flat(lat, lon % 360, np.array(hours))
# (B, 2), from the 4 m of a buoy to the 10 m of a satellite
wind = np.log(10 / 1.5e-4) / np.log(4 / 1.5e-4) * np.stack([east, north], 1)
```
:::

(gp-sites-idea)=
## The idea

**ELI5: the sailor on the phone.** You keep a notebook with the wind at many places. It has two columns, *wind to the east* and *wind to the north*, and each entry has an error bar. Now a sailor calls and says: "We have 9 m/s here!" And then the line breaks. He didn't say where from.

What do you write down? If all your neighbours say that the wind comes from the west, then you write *to the east: about 9*, and you make the error bar a bit larger than his, because it could come from the south-west as well. In the column *to the north* you write nothing, because about this he said nothing. But if you have no idea where the wind comes from, then you can't write anything into any column, although the sailor measured very well.

This entry is the site. It is **not what he said**. It is the plain entry that has about the same effect on your map, given what you already know. And if you learn more about the direction later, you should go back and write a better one.

::::{figure}
:label: fig-gp-sites-ring

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "ring",
  "alt": "The plane of wind to the east and wind to the north. The exact answer after one speed is a piece of a ring around zero. A dashed blue circle is what we believed before. A black ellipse is the Gaussian after the made-up reading. It is narrow towards the east and as wide as before towards the north. Three sliders change the reading, the wind that we believed before and its error bar"
}
:::

Computed in your browser. One speed says "somewhere on this ring". Set the wind that we believed before to zero, and look at what each button does.
::::

:::{prf:algorithm} Regression on made-up readings
:label: gp-sites-alg

**Input:** a Gaussian prior, readings $\vect{y}$, a function $h$ that says what the instrument sees, a rule with points and weights.

1. Start with what we believe before the odd readings, here from the prior and the buoys.
2. For each reading $n$, take the Gaussian $\mathcal{N}(\vect{m}_n, \mat{S}_n)$ of its own $D$ hidden numbers.
3. Send the points of the rule through $h$ ([Steps 3](#gp-sites-step-3) and [4](#gp-sites-step-4)). This gives a straight line and an extra variance ([Step 5](#gp-sites-step-5)), which is the site ([Step 1](#gp-sites-step-1)).
4. Solve the regression on all sites ([Step 2](#gp-sites-step-2)).
5. Go back to 2 with the new Gaussians, once or twice ([Step 6](#gp-sites-step-6)).

**Output:** a Gaussian for the field everywhere.
:::

(gp-sites-model)=
## The model

:::{prf:assumption} Two smooth fields, and squalls
:label: gp-sites-a1
:enumerator: A1

The wind to the east and to the north are two independent Gaussian processes, each with a constant mean and a Matérn-3/2 kernel in space and time. The first one has a size of 4.0 m/s and reaches 1,190 km to the east, 620 km to the north, and 39 hours. A small second kernel (1.1 m/s, about 100 km, one hour) is for squalls.
:::

:::{aside}
**A1 breaks** at a front, or at the edge of a storm, where the wind changes within some km. And real wind is one flow, so the two parts are not independent.
:::

:::{prf:assumption} The instrument sees a mean speed
:label: gp-sites-a2
:enumerator: A2

Reading $n$ covers 200 km of track. We cut it into four pieces with the winds $\vect{u}_1, \ldots, \vect{u}_4 \in \mathbb{R}^2$, and stack them into one vector $\vect{w}_n \in \mathbb{R}^{8}$:

$$
y_n = h(\vect{w}_n) + \varepsilon_n, \qquad h(\vect{w}_n) = \frac{1}{4} \sum_{k=1}^{4} \lVert \vect{u}_k \rVert, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma^2)
$$ (gp-sites-eq-instrument)
:::

:::{aside}
**A2 breaks** in heavy rain, which also makes the sea rough. And the water itself moves, so a radar sees the wind relative to the current.
:::

:::{prf:assumption} One hump is enough
:label: gp-sites-a3
:enumerator: A3

After all readings, what we believe about $\vect{w}_n$ is close to a Gaussian.
:::

:::{aside}
**A3 breaks** where nobody knows the direction. Then the truth is a ring, and no Gaussian looks like a ring.
:::

So one reading depends on **eight** hidden numbers and not on one, and it depends on them through a bent function. In [11.1](#gp-zoo-a2) it was one number per reading. We need both cases in this chapter, so we do the simple one first in each step.

(gp-sites-step-1)=
### Step 1: The site

A {term}`site <Site>` is a Gaussian function that stands in for the likelihood of one reading. In the simple case with one hidden number $f_n$,

$$
p(y_n \mid f_n) \approx c_n \, \mathcal{N}(\tilde{y}_n \mid f_n, \tilde{v}_n)
$$ (gp-sites-eq-site)

It has the **made-up reading** $\tilde{y}_n$ and its **variance** $\tilde{v}_n$. A tilde means "of a site" here. (In [chapter 9](#gp-ch9) it meant "of the simpler prior", and an [older page](#gp-moment-sites) writes $\tilde{\mu}_n$ for $\tilde{y}_n$.) The factor $c_n$ doesn't change the map. For most formulas the **precision** $\lambda_n = 1 / \tilde{v}_n$ is easier, because of what happens in the exponent:

$$
\log \mathcal{N}(\tilde{y}_n \mid f_n, \tilde{v}_n) = -\tfrac{1}{2} \lambda_n f_n^2 + \lambda_n \tilde{y}_n f_n + \text{const}
$$ (gp-sites-eq-natural)

If we multiply Gaussians, then these two numbers just add up. So $\lambda_n$ says **how much this reading adds to what we know**. Zero means that the reading says nothing. A Gaussian reading is its own site, with $\tilde{y}_n = y_n$ and $\tilde{v}_n = \sigma^2$.

**With many hidden numbers.** Our speed depends on eight numbers. We make its site from a straight line (the subject of [Step 5](#gp-sites-step-5)), $y_n \approx \vect{a}_n^\top \vect{w}_n + b_n + \text{noise}$. Then the made-up reading is $\tilde{y}_n = y_n - b_n$, and it is a plain reading of the one number $\vect{a}_n^\top \vect{w}_n$. Its precision about all eight numbers is a matrix:

$$
\gmat{\Lambda}_n = \lambda_n \, \vect{a}_n \vect{a}_n^\top \in \mathbb{R}^{8 \times 8}
$$ (gp-sites-eq-rank)

This matrix has rank one. It knows something in the direction $\vect{a}_n$ and nothing in the seven others. For one wind vector this is what we have seen in the figure. The ellipse gets narrow along the wind and stays as wide as before across it.

**What would a negative precision mean?** That the reading takes knowledge away. This sounds wrong, but look at the ring. Say we believe that both parts of the wind are $0 \pm 3$ m/s, and then a speed of 8 m/s comes in. Before, the wind was somewhere near zero. Now it is on a ring with a radius of 8, and we still don't know where. The variance of each part goes from 9 to 31. A Gaussian with this variance needs

$$
\lambda = \frac{1}{30.8} - \frac{1}{9} = -0.08
$$ (gp-sites-eq-negative)

**Numbers check.** On a thin ring with the radius $r$ each part has the variance $r^2 / 2$, and $8^2 / 2 = 32$ ✓. So a negative precision isn't a bug. It is the honest description of a surprise. But there is no made-up reading with a negative error bar, and many programs break if one appears, `site_posterior` too. For yes or no and for Poisson counts it can't happen, because their log likelihood bends down everywhere. For [Student-t noise](#gp-zoo-step-6) it does. [11.3](#gp-laplace-step-4) and [11.4](#gp-ep-step-6) come back to this.

(gp-sites-step-2)=
### Step 2: Regression on given sites

Uses [A1](#gp-sites-a1) and [Eq. %s](#gp-sites-eq-natural).

Say somebody gives us all sites. Then we multiply the prior with $N$ Gaussian factors, the precisions add up, and with $\gmat{\Lambda} = \mathrm{diag}(\lambda_n)$ we get

$$
q(\vect{f}) = \mathcal{N}(\vect{f} \mid \vect{m}, \mat{S})
$$

$$
\mat{S} = \left( \mat{K}^{-1} + \gmat{\Lambda} \right)^{-1}
$$ (gp-sites-eq-covariance)

$$
\vect{m} = \gvect{\mu} + \mat{K} \left( \mat{K} + \gmat{\Lambda}^{-1} \right)^{-1} \left( \tilde{\vect{y}} - \gvect{\mu} \right)
$$ (gp-sites-eq-mean)

The last line is the usual GP regression. We only write $\tilde{\vect{y}}$ instead of the readings, and $\tilde{v}_n$ instead of one noise for all. **Nothing else changes, and this is why sites are so useful.** Every form of a GP can take a plain reading with an error bar, so every form can take a site:

| Form | Where the site goes |
|:--|:--|
| [Moment](#gp-moment) | $\tilde{v}_n$ is added to the diagonal of $\mat{K}$ |
| [Precision](#gp-precision) | $\lambda_n$ is added to the diagonal of the prior precision |
| [State space](#gp-state-space) | the Kalman filter gets the reading $\tilde{y}_n$ with the noise $\tilde{v}_n$ |
| [Spectral](#gp-spectral), low rank | least squares with the weights $\lambda_n$ |

For our speeds we don't need the $8 \times 8$ matrices. The number $g_n = \vect{a}_n^\top \vect{w}_n$ is linear in the field, so $\vect{g}$ is Gaussian too, and we do the regression on $\vect{g}$, with one row for each reading. With this trick a buoy is just a row with a single one in it. This is the same as in [3.2](#gp-linear).

**The check.** If we give the buoys as sites, with $\tilde{y}_n = y_n$ and $\tilde{v}_n = \sigma^2$, then we must get the exact GP back. We do: the two maps differ by $3 \times 10^{-14}$ m/s.

:::{dropdown} Code: the prior, and regression on sites

First the prior table for all hidden numbers. We write the settings in as numbers.

```python
import jax
import jax.numpy as jnp
import lineax as lx
import pyrox_gp as pg

jax.config.update("jax_enable_x64", True)
# (east, north): size, and reach in km, km and hours; mean; squalls: size and reach
SIZE, REACH = (3.963, 2.939), ([1191.8, 615.7, 39.2], [601.4, 474.5, 22.3])
MEAN, SMALL = jnp.array([-1.896, 1.622]), (1.084, 1.084)
SHORT = ([106.0, 106.0, 0.98], [83.0, 83.0, 0.69])
BUOY, NOISE = jnp.array([1.090, 1.447]), 0.48


def table(size, reach, a, b):
    k = pg.Matern(init_variance=size**2, init_lengthscale=1.0, nu=1.5)
    return k(jnp.asarray(a / np.array(reach)), jnp.asarray(b / np.array(reach)))


# all hidden places: the pieces of the readings, then the buoys. (2, P, P)
pieces = where.reshape(-1, 3)
places = np.concatenate([pieces, moored])
N, B, P = len(y), len(moored), len(places)
K = jnp.stack([table(SIZE[c], REACH[c], places, places) for c in range(2)])
squalls = jnp.stack([table(SMALL[c], SHORT[c], pieces, pieces) for c in range(2)])
K = K.at[:, : 4 * N, : 4 * N].add(squalls)
```

Then one function for everything that follows, and the check against two plain GPs on the buoys.

```python
import gaussx_infer as gi


def regress(H, reading, var):
    """A reading is H · w + noise, with H: (R, P, 2).

    Returns the mean of w, (P, 2), and a root V, (R, P, 2).
    The covariance of w afterwards is K − Vᵀ V.
    """
    # Cov(reading, w), (R, P, 2)
    cross = jnp.einsum("rpc,cpq->rqc", H, K)
    prior = jnp.einsum("rqc,sqc->rs", cross, H)
    prior = lx.MatrixLinearOperator(prior, lx.positive_semidefinite_tag)
    # today (gaussx): the posterior of N readings with N error bars
    out = gi.site_posterior(H.sum(1) @ MEAN, prior, reading / var, 1 / var)
    root = out.factor.as_matrix()
    V = jax.scipy.linalg.solve_triangular(root, cross.reshape(len(H), -1), lower=True)
    return MEAN + jnp.einsum("rqc,r->qc", cross, out.weights), V.reshape(cross.shape)


# a buoy reads one place and one component, so its row has a single one
H_buoy = jnp.zeros((2 * B, P, 2))
r = jnp.arange(2 * B)
H_buoy = H_buoy.at[r, 4 * N + r // 2, r % 2].set(1.0)
y_buoy, v_buoy = jnp.asarray(wind.ravel()), jnp.tile(BUOY**2, B)
m0, V0 = regress(H_buoy, y_buoy, v_buoy)

# the check: two plain GPs on the same buoys
for c in range(2):
    kernel = pg.Matern(init_variance=SIZE[c] ** 2, init_lengthscale=1.0, nu=1.5)
    prior = pg.GPPrior(
        kernel,
        jnp.asarray(moored / REACH[c]),
        mean_fn=lambda x: MEAN[c] * jnp.ones(len(x)),
        jitter=0.0,
    )
    exact = prior.condition(jnp.asarray(wind[:, c]), BUOY[c] ** 2)
    gap = exact.predict_mean(jnp.asarray(pieces / REACH[c])) - m0[: 4 * N, c]
    assert abs(gap).max() < 1e-10


def own(m, V):
    """Mean (N, 8) and covariance (N, 8, 8) of the numbers behind each reading."""
    mine = jnp.arange(4 * N).reshape(N, 4)
    V = V[:, mine].transpose(1, 0, 2, 3).reshape(N, -1, 8)
    prior = jnp.zeros((N, 4, 2, 4, 2))
    for c in range(2):
        prior = prior.at[:, :, c, :, c].set(K[c][mine[:, :, None], mine[:, None]])
    return m[mine].reshape(N, 8), prior.reshape(N, 8, 8) - jnp.swapaxes(V, 1, 2) @ V


mean, cov = own(m0, V0)
```
:::

(gp-sites-step-3)=
### Step 3: The average of a function in one dimension

To make a site, we always need the same kind of number: the mean of some function $g$ if its input is Gaussian,

$$
\mathbb{E}[g(f)] = \int g(f) \, \mathcal{N}(f \mid m, s^2) \, df
$$ (gp-sites-eq-average)

We could draw a million random $f$. But we have to do this for each reading and in each round, so we want a few points instead. We look at $g$ at $p$ places $m + s \, \xi_i$, and we take a weighted mean:

$$
\mathbb{E}[g(f)] \approx \sum_{i=1}^{p} \omega_i \, g(m + s \, \xi_i)
$$ (gp-sites-eq-rule)

**Which places, and which weights?** We have $p$ places and $p$ weights, so $2p$ numbers to choose. So we can ask for $2p$ things. We ask that the rule is exact for $1, f, f^2, \ldots, f^{2p-1}$. This has exactly one solution, and it is called the {term}`Gauss-Hermite rule <Gauss-Hermite rule>`. It is exact for **every polynomial up to degree $2p - 1$**. We don't have to solve anything, because the places are the eigenvalues of a small matrix [@golub1969].

**Numbers check** with $p = 2$. The places are $\pm 1$ and the weights $\frac{1}{2}$. The mean of $\xi$ is 0 ✓, of $\xi^2$ it is 1 ✓, of $\xi^3$ it is 0 ✓. Of $\xi^4$ it says 1, but the truth is 3. So degree 3 is the end, and $2 \cdot 2 - 1 = 3$ ✓.

::::{figure}
:label: fig-gp-sites-hermite

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "hermite",
  "alt": "A curve over a Gaussian bump, and a few black points on the curve where the rule looks at it. Buttons choose a square, an exponential, a length with a corner at zero, or a step at two. For the square two points are exact. For the exponential the error falls quickly with more points. For the length and for the step it falls slowly"
}
:::

Computed in your browser. The bump is $1 \pm 1.5$. Take the step, and go through the number of points.
::::

This is what we learn from it, for $f = 1 \pm 1.5$:

- **Smooth functions are easy.** The mean of $e^f$ is 8.37. Three points are off by 0.44, five by 0.009, eight by 0.000006.
- **A corner is hard.** The mean of $\lvert f \rvert$ is 1.453. Eight points are off by 0.05, and twenty still by 0.02. A corner is not a polynomial of any degree.
- **A step is worse.** The chance of $f > 2$ is 0.252. Twenty points say 0.239, and forty say 0.309, which is even worse.

So a rule is only as good as the function is smooth *on the scale of the bump*. If the bump is far away from the corner, then the corner doesn't matter. For a step we can often do the integral by hand, with $\Phi$ like in [11.1](#gp-zoo-step-1).

:::{dropdown} Code: five points

```python
def power(k, order):
    """The mean of f to the power k for f = 1 ± 1.5, from `order` points."""
    xi, weight = gi.gauss_hermite_points(order, 1)
    return weight @ (1.0 + 1.5 * xi[:, 0]) ** k


# exact, exact, and not exact any more
[(power(k, 5), power(k, 30)) for k in (8, 9, 10)]
```

Five points are exact for $f^8$ and $f^9$. For $f^{10}$ they say 520,983, and the truth is 538,329.
:::

(gp-sites-step-4)=
### Step 4: More dimensions

Uses [A2](#gp-sites-a2).

Our speed needs the average over eight numbers. First we make them simple. With $\mat{S}_n = \mat{L} \mat{L}^\top$ we write $\vect{w} = \vect{m}_n + \mat{L} \gvect{\xi}$, and then $\gvect{\xi} \sim \mathcal{N}(\vect{0}, \mat{I})$. So we only need rules for this one round Gaussian in $D$ dimensions.

**A grid.** We can take the $p$ places on every axis, and all combinations. This is $p^D$ points. For $p = 5$ and $D = 8$ these are 390,625 calls of $h$, for every reading. In one or two dimensions a grid is the best choice. In eight it isn't one.

**Cubature.** We don't need all combinations if we ask for less. Take only two points on each axis, at the distance $\sqrt{D}$ from the middle, all with the same weight:

$$
\gvect{\xi} = \pm \sqrt{D} \, \vect{e}_i, \qquad \omega = \frac{1}{2D}, \qquad i = 1, \ldots, D
$$ (gp-sites-eq-cubature)

**Numbers check.** The mean of $\xi_1$ is 0, because of the signs ✓. For $\xi_1^2$ only two points count, and they give $2 \cdot D \cdot \frac{1}{2D} = 1$ ✓. For $\xi_1 \xi_2$ all points give 0 ✓. So this {term}`cubature rule <Cubature rule>` has $2D$ points and is exact up to degree 3 [@arasaratnam2009]. With one more point in the middle one gets the [sigma points](#gp-many-reference) of the unscented transform [@julier2004], which can also get $\xi_1^4$ right.

**Fifth order.** If we add all pairs of axes, we get $2D^2 + 1$ points, and the rule is exact up to degree 5 [@mcnamee1967]. For us these are 129 points.

::::{figure}
:label: fig-gp-sites-growth

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "growth",
  "alt": "On the left the number of points against the number of hidden numbers, from 2 to 32. A grid with three points on each axis grows to ten to the fifteen, the fifth order rule to 2,049, cubature and unscented to about 64. On the right the error of the mean speed. All rules are between 0.05 and 0.2 metres per second up to 16 dimensions. Fifth order and unscented rise to 0.3 at 32, where random draws are the best"
}
:::

Computed for 60 real tracks, cut into 1 to 16 pieces. Random draws get as many points as the rule of fifth order.
::::

With eight hidden numbers the cubature rule is off by 0.15 m/s on average, with 16 points. The fifth order is off by 0.08 m/s, and a grid of three by 0.045 m/s, but with 6,561 points. The instrument has an error of 0.48 m/s, so all three are good enough. **For smooth functions a higher order is a lot better. A length has a corner, and here a higher order only helps a bit.**

Two warnings. First, in more than four dimensions the fifth-order rule has negative weights. The unscented one with the usual choice has one from $D = 4$ on. This isn't wrong, but errors no longer average out. You see it at $D = 32$ in the figure, where random draws win. The error of random draws falls slowly, but it doesn't know what a dimension is. Second, the variance of $h$ can come out negative with such a rule, so check it.

**Look at the structure first.** Our $h$ is a mean of four lengths, and each length only depends on two numbers. So $\mathbb{E}[h]$ is a mean of four integrals in *two* dimensions, and there a grid is cheap. Many instruments are like this. Before you take a rule for $D$ dimensions, ask if the function really has so many.

:::{dropdown} Code: the rules of gaussx

Every rule is an integrator, and they all have the same calls.

```python
def speed(w):
    """(8,) to (1,): the mean speed over the four pieces."""
    return jnp.sqrt((w.reshape(4, 2) ** 2).sum(1) + 1e-12).mean(keepdims=True)


def belief(mean, cov):
    cov = lx.MatrixLinearOperator(cov, lx.positive_semidefinite_tag)
    return gi.GaussianState(mean, cov)


rules = {
    "cubature": gi.CubatureIntegrator(),
    "unscented": gi.UnscentedIntegrator(alpha=1.0),
    "fifth order": gi.FifthOrderCubatureIntegrator(),
    "Gauss-Hermite": gi.GaussHermiteIntegrator(order=5),
}
one = belief(mean[40], cov[40])
xi = jax.random.normal(jax.random.key(0), (1_000_000, 8))
z = mean[40] + xi @ jnp.linalg.cholesky(cov[40]).T
draws = jax.vmap(speed)(z).mean()
said = {name: gi.mean_expectation(speed, one, rule) for name, rule in rules.items()}
```

A million draws say 7.523 m/s for this reading. The rules say 7.532 (cubature, 16 points), 7.527 (fifth order, 129) and 7.527 (a grid of five, 390,625). `UnscentedIntegrator(alpha=1.0)` gives exactly the same as cubature, because its middle point has the weight zero then. The default is `alpha=1e-3`, which puts all points very close to the middle, so it nearly is a slope.
:::

(gp-sites-step-5)=
### Step 5: A straight line for a bent instrument

Uses [A2](#gp-sites-a2) and [Eq. %s](#gp-sites-eq-rule).

Now we make the site. We need a straight line, $h(\vect{w}) \approx \vect{a}^\top \vect{w} + b$. (We leave out the index $n$ here.)

**The first idea is Taylor.** We take the slope at the mean, $\vect{a} = \nabla h(\vect{m})$. For one wind vector this is $\vect{m} / \lVert \vect{m} \rVert$, the direction that we believe in. It has two problems. The slope belongs to one point, but we believe in a whole cloud of points. And it is always sure of itself. If we believe in a wind of $0.1 \pm 3$ m/s to the east, then it says that the speed *is* the wind to the east. But we know nothing about the direction!

**The second idea is to fit the line on average.** We take the line with the smallest mean squared error for all $\vect{w}$ that we believe in:

$$
\vect{a}, b = \arg\min \; \mathbb{E} \left[ \left( h(\vect{w}) - \vect{a}^\top \vect{w} - b \right)^2 \right], \qquad \vect{w} \sim \mathcal{N}(\vect{m}, \mat{S})
$$ (gp-sites-eq-fit)

This is linear regression, only with a Gaussian instead of a cloud of data. So it is called {term}`statistical linear regression <Statistical linear regression>` [@garciafernandez2015]. The answer has the same form as always:

$$
\vect{a} = \mat{S}^{-1} \, \mathrm{Cov}[\vect{w}, h(\vect{w})], \qquad b = \mathbb{E}[h(\vect{w})] - \vect{a}^\top \vect{m}
$$ (gp-sites-eq-line)

And we also know how badly the line fits. What is left over is an extra variance:

$$
\Omega = \mathrm{Var}[h(\vect{w})] - \vect{a}^\top \mat{S} \, \vect{a}
$$ (gp-sites-eq-extra)

The three averages in here are the ones that we can do with the points of [Step 4](#gp-sites-step-4). Then the site of a speed is

$$
\tilde{y}_n = y_n - b_n, \qquad \tilde{v}_n = \sigma^2 + \Omega_n
$$ (gp-sites-eq-made)

::::{figure}
:label: fig-gp-sites-straight

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "straight",
  "alt": "The speed against the wind to the east is a curve with a rounded corner at zero. A blue bump is what we believe. The green dashed line is the slope at the mean and touches the curve. The orange line fits on average. It is flatter, lies higher, and has a wide band for what a line can't follow. If the bump is far from zero, both lines are the same and the band is gone"
}
:::

Computed in your browser. Move the bump away from zero, and then make it narrow.
::::

Look at three cases:

- **Far away from zero** the speed is nearly a straight line. Both ideas give the same, and $\Omega$ is almost zero.
- **At zero** the covariance is zero, because east and west give the same speed. So $\vect{a} = \vect{0}$, and the site says *nothing*. This is the honest answer to the sailor without a direction.
- **Between them** the line gets flatter. One can show that $\vect{a} = \mathbb{E}[\nabla h(\vect{w})]$. So it is the mean of all slopes, and not the slope at the mean.

**Numbers check.** Take one wind vector with $\vect{m} = \vect{0}$ and 3 m/s for each part. The mean speed is $3 \sqrt{\pi / 2} = 3.76$ m/s, where Taylor says 0. All of the variance is left over, $\Omega = (2 - \pi / 2) \cdot 9 = 3.9$, so the error bar of the site is $\sqrt{0.48^2 + 3.9} = 2.0$ m/s ✓. The instrument is four times better, but a line can't use it.

**On the real data** the extra error bar is 1.0 m/s on average in the first round. So the bend of the instrument costs us more than its noise.

:::{dropdown} Code: both lines, and the site

```python
def by_moments(mean, cov):
    """The straight line that fits best on average: slope, offset, variance."""
    rule = gi.FifthOrderCubatureIntegrator()
    noise = lambda w: jnp.array([NOISE**2])
    # today (gaussx): omega is σ² plus what the line can't follow
    out = gi.statistical_linear_regression(speed, noise, belief(mean, cov), rule)
    return out.A[0], out.b[0], out.omega[0, 0]


def by_slope(mean, cov):
    a = jax.jacfwd(speed)(mean)[0]
    return a, speed(mean)[0] - a @ mean, NOISE**2


a, b, var = jax.vmap(by_moments)(mean, cov)
extra = jnp.sqrt(var - NOISE**2).mean()

# the same sites, about all eight hidden numbers at once
sites = gi.GaussianSites(
    nat1=a * ((y - b) / var)[:, None],
    nat2=-0.5 * a[:, :, None] * a[:, None] / var[:, None, None],
)
eigenvalues = jnp.linalg.eigvalsh(-2 * sites.nat2[40])
```

The last lines write the site as gaussx does it for many hidden numbers, with $\gmat{\Lambda}_n \tilde{\vect{y}}_n$ and $-\frac{1}{2} \gmat{\Lambda}_n$ from [Eq. %s](#gp-sites-eq-natural). Of the eight eigenvalues of its precision, seven are zero and one is 0.54.
:::

(gp-sites-step-6)=
### Step 6: The recipe, and how often to repeat it

Uses [A3](#gp-sites-a3).

Now we have everything. The buoys give the first Gaussian for each reading. From this we make $N$ sites, and we solve one regression.

But after this we know more. The sites were made for the old Gaussians, and the new ones are narrower and in another place. So we make new sites and solve again. Like the sailor, whose entry gets better when we learn the direction. In later rounds we don't take the new lines as they are, because otherwise the speeds with two possible directions jump to and fro. We take the mean of the old and the new line, weighted with their precisions. (The usual damping takes the mean of the matrices $\gmat{\Lambda}_n$. Then a speed would no longer be one plain reading, but several.) If we do this until nothing changes, it is called iterated posterior linearisation, and [11.3](#gp-laplace-step-6) has it.

**How many rounds?** To find out, we need the truth. For three pieces of two days (186 to 211 speeds) we have drawn from the exact posterior, with a sampler that brings in the likelihood slowly, so that it can end on both sides of a ring. Four runs agree to about 0.07 m/s.

::::{figure}
:label: fig-gp-sites-judge

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "Draws from the exact posterior in the plane of wind to the east and to the north, for one of nine places. Where the buoys don't know the direction, the draws are a bent band or a ring. After one round the ellipse covers most of them. After ten rounds it is smaller and leaves out a part of the draws. With the slope it can lie on the wrong side"
}
:::

Computed for 9 and 10 October. The places go from no idea about the direction to a good one.
::::

| Site from | Distance to the exact mean, east | north | Error bar, exact is 1, east | north | Log score against ASCAT |
|:--|--:|--:|--:|--:|--:|
| no speeds, only the buoys | 1.73 | 1.60 | 1.77 | 1.20 | −4.74 |
| the slope, one round | 0.91 | 1.52 | 0.79 | 0.92 | −5.11 |
| the slope, ten rounds | 0.67 | 1.54 | 0.90 | 0.84 | −5.17 |
| **moments, one round** | 0.48 | 0.71 | 1.00 | 1.06 | **−4.62** |
| moments, two rounds | 0.34 | **0.42** | 0.96 | 0.99 | −4.76 |
| moments, three rounds | 0.28 | 0.44 | 0.95 | 0.96 | −4.82 |
| moments, ten rounds | **0.25** | 0.76 | 0.96 | 0.90 | −4.98 |
| the exact posterior | 0 | 0 | 1 | 1 | −4.64 |

Distances in m/s, together for the three pieces. The first round brings us most of the way. The second one gets closer still. After that the wind to the north moves away again, and its error bar gets too small: the Gaussian settles on one side of a ring and forgets the other one. At 6 to 20 % of the places the exact posterior is really wider than before the speeds, as in [Step 1](#gp-sites-step-1), and no site with a positive precision can say this.

**The slope never recovers.** In the first round it decides for a direction, and in the next rounds it looks only from there.

:::{dropdown} Code: two rounds

```python
def solve(a, b, var):
    """Regression on the sites of the speeds, together with the buoys."""
    H = jnp.zeros((N, P, 2))
    H = H.at[jnp.arange(4 * N) // 4, jnp.arange(4 * N)].set(a.reshape(-1, 2))
    H = jnp.concatenate([H, H_buoy])
    made_up = jnp.concatenate([y - b, y_buoy])
    return own(*regress(H, made_up, jnp.concatenate([var, v_buoy])))


mean1, cov1 = solve(a, b, var)


def mix(old, new):
    """The mean of two lines, weighted with their precisions."""
    half, other = 0.5 / old[2], 0.5 / new[2]
    blend = lambda u, v: ((u.T * half + v.T * other) / (half + other)).T
    return blend(old[0], new[0]), blend(old[1], new[1]), 1 / (half + other)


second = mix((a, b, var), jax.vmap(by_moments)(mean1, cov1))
mean2, cov2 = solve(*second)
```

All code on this page together takes about half a minute. For these two days, the first round is 0.34 m/s (east) and 0.56 m/s (north) away from the exact mean, and the second one 0.26 and 0.42 m/s.
:::

(gp-sites-solved)=
### Running example: What the speeds add to the map

We run the recipe with one round, on all ten days. It takes two seconds.

::::{figure}
:label: fig-gp-sites-maps

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Two maps of the wind with arrows, and a slider for the time. On the left from the buoys alone, on the right from the buoys and the speeds. On both, the wind blows to the east in a belt along the equator. South of it, the wind blows to the north-west, and it is stronger on the right. A button shows the error bar, which is smaller along the tracks"
}
:::

Computed every twelve hours. Compare the south of the two maps. There are only two buoys there, but many tracks.
::::

**On the equator the speeds change little.** The buoys are already there, and they say that the wind blew to the east with 5.6 m/s on average over the ten days. With the speeds it is 5.7 m/s. ASCAT saw 5.0. It is slower than the buoys on most days, and one possible reason is the [current](#gp-sites-a2). We didn't check this.

**South of it, from 7° to 13° S, the speeds repair the map.** Here the trade wind blows to the north-west. The buoys alone say 5.4 m/s, because far away from a buoy the map goes back to its mean, and this is weak. With the speeds the map says 7.9 m/s, and ASCAT saw 7.9 as well. The buoys knew roughly *where to*, and the speeds knew *how strong*. Together they know the wind.

(gp-sites-test)=
### Running example: Ask ASCAT

Now we do this for all of the box. We take 20,000 random cells of ASCAT and compare its vectors with each map. The log score is the density that a method gave to the true vector, in nats, so higher is better. The {term}`Brier score <Brier score>` is for the question "more than 8 m/s?".

| Method | Error, wind to the east | to the north | Error of the speed | Log score | Brier score |
|:--|--:|--:|--:|--:|--:|
| Only the buoys | 2.42 | 3.01 | 2.08 | −4.81 | 0.141 |
| **Moments, one round** | 2.17 | **2.96** | 1.45 | **−4.74** | 0.082 |
| Moments, two rounds | 2.10 | 3.10 | 1.41 | −4.92 | 0.080 |
| Moments, ten rounds | **2.06** | 3.31 | **1.40** | −5.23 | **0.078** |
| Slope, one round | 2.28 | 3.51 | 1.58 | −5.59 | 0.091 |
| Slope, ten rounds | 2.11 | 3.45 | 1.49 | −5.50 | 0.085 |
| A map of speeds, with the direction of the buoys | 2.51 | 3.17 | 1.43 | — | 0.103 |
| Always the same chance | — | — | — | — | 0.172 |

Errors in m/s. There is good news and bad news:

- **How strong?** Here the speeds help a lot. The error falls from 2.1 to 1.4 m/s. But the simple competitor, a normal GP on the speeds alone, is just as good at this. You need the vectors only if you want the arrows, or the chance of a strong wind.
- **Where to?** Here they help little. The wind to the east gets 10 % better and the wind to the north 1 %. The log score is better by 0.07 ± 0.04 nats for each cell.
- **More rounds make it worse.** The mean gets a bit closer in the east, but the error bars get too small, and the log score is worse than from the buoys alone.
- **The slope has a worse score than using no speeds at all.** It is sure of a direction that nobody knows.

Why is the gain so small? Because it is a sum of a gain and a loss. We sort the cells by how well the buoys know the direction, which is the length of their mean wind divided by its error bar:

::::{figure}
:label: fig-gp-sites-known

:::{anywidget} figures/sites.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "On the left the log score minus that of the buoys, against the mean wind of the buoys in units of its error bar. One round is below zero where this is less than one and above zero everywhere else. Ten rounds and the slope fall to minus two and minus three on the left side. On the right the error of the wind to the east falls from 2.9 to 1.4 metres per second with one round, and is smaller than with the buoys alone. For the wind to the north both are nearly the same"
}
:::

Cells within about 250 km or ten hours of a track. In the left part, zero means as good as the buoys alone.
::::

**Where the buoys know the direction, a speed is worth a lot.** With a mean of more than three error bars, the wind to the east is 22 % better and the score 0.30 nats higher. **Where they don't, the site does harm,** even with one round (−0.35 nats). There the truth is a ring, and [A3](#gp-sites-a3) is broken.

One more honest number. We asked each map how much of the box has more than 8 m/s on each day. Together with the speeds the map says 20 to 34 %, and ASCAT saw 16 to 27 %. The map is too high on all ten days, by 3 to 9 points, and on four of them ASCAT is outside of its 95 % interval. The ellipse is the reason. It sticks out of the ring on both sides, and there the wind is always stronger. For this question, the buoys alone are closer.

(gp-sites-cost)=
## What it costs

| Step | Work | Here |
|:--|:--|:--|
| The rule | $P$ calls of $h$ for each reading | $129 \times 2{,}232$, no time at all |
| A grid instead | $p^D$ calls | $390{,}625 \times 2{,}232$, 900 million |
| The regression on the sites | $N^3$, as for any GP | 2 s |
| Its memory | the prior for all pieces, $(4N)^2$ numbers twice | 1.3 GB |
| Each more round | the same again | 2 s |

Making the sites is cheap, and it runs in parallel. The regression costs what it always costs, so for more readings take one of the fast forms from [Step 2](#gp-sites-step-2) or the summaries of [chapter 10](#gp-ch10). The sites don't care.

(gp-sites-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-sites-a1), two smooth fields | a front, or the edge of a storm | sites that fit well and a map that is wrong between the tracks | a kernel for flows, or a third field |
| [A2](#gp-sites-a2), the instrument | rain, currents | a shift against the buoys | an offset, or $\sigma$ from the data |
| [A3](#gp-sites-a3), one hump | the mean is smaller than its error bar | the score falls below that of the prior, sites change from round to round | only one round, leave these readings out, or sample |
| a smooth $h$ | corners and steps inside of the bump | the average changes with the order of the rule | do it in two dimensions with a fine grid, or by hand |
| a positive precision | the reading is a surprise | $\lambda_n < 0$ | keep it above zero, or [11.3](#gp-laplace-step-4) and [11.4](#gp-ep-step-6) |
| positive weights in the rule | fifth order for $D > 4$ | an extra variance below zero | cubature, or random draws |

(gp-sites-which)=
## Which one to use

| You need the average of | Rule | In gaussx |
|:--|:--|:--|
| a polynomial, $e^f$, a square | do it by hand | — |
| one number, a smooth function | [Gauss-Hermite](#gp-sites-step-3), 5 to 20 points | `GaussHermiteIntegrator(order)` |
| one number, a step | $\Phi$ | — |
| two numbers | [a grid](#gp-sites-step-4), 5 to 20 on each axis | `GaussHermiteIntegrator(order)` |
| 3 to about 10 numbers | [fifth order](#gp-sites-step-4) | `FifthOrderCubatureIntegrator()` |
| more, or an expensive $h$ | [cubature](#gp-sites-step-4) | `CubatureIntegrator()` |
| many numbers and a rough $h$ | random draws | `MonteCarloIntegrator` |
| a function that is nearly straight | [the slope](#gp-sites-step-5) | `TaylorIntegrator()` |

And for the site itself: match the moments and not the slope, unless the bump is much smaller than the bend. Start with one round. Do more only where the first round already knows the direction.

The same rules also send an uncertain *input* through a model, and for this gaussx has [an executed notebook](https://jejjohnson.github.io/gaussx/uncertainty-propagation/).

(gp-sites-chapter)=
## The rest of the chapter

All other pages use the same regression on sites. They differ in how they choose $\tilde{y}_n$ and $\tilde{v}_n$, and nearly all of them need the averages from this page:

| Page | The site comes from | Average under a Gaussian |
|:--|:--|:--|
| [11.1](#gp-zoo) | nothing, it only has the likelihoods | the chance of a new reading, $\mathbb{E}[p(y_* \mid f_*)]$ |
| **11.2, this page** | a straight line for the instrument | $\mathbb{E}[h]$, $\mathrm{Cov}[\vect{w}, h]$, $\mathrm{Var}[h]$ |
| [11.3](#gp-laplace) | slope and bend of $\log p(y_n \mid f_n)$ at the highest point of the posterior | none for Laplace, the mean slope and bend for posterior linearisation |
| [11.4](#gp-ep) | the right mean and variance for each reading | mean and variance of the Gaussian times $p(y_n \mid f_n)$ |
| [11.5](#gp-vi) | the best bound on the evidence | $\mathbb{E}[\log p(y_n \mid f_n)]$ and its slopes |
| [11.6](#gp-fast-sites) | any of these | the same, inside of a Kalman smoother or a sparse precision |

(gp-sites-reference)=
## Words and symbols

{term}`Site <Site>`, {term}`cavity <Cavity>` and {term}`sigma points <Sigma points>` have their entries on other pages. New here are:

:::{glossary}
Cubature rule
: A few places with weights that stand in for an integral in several dimensions. The simplest one for a Gaussian has two places on each axis and is exact up to degree three.

Statistical linear regression
: The straight line that has the smallest mean squared error under a Gaussian, together with the variance that it can't explain. A Taylor series only looks at one point instead.

Altimeter
: A radar that looks straight down from a satellite. It measures the height of the sea, and from the roughness of the water also the speed of the wind.

Scatterometer
: A radar that looks at the sea from the side and from several angles. The ripples answer differently along and across the wind, so it gives speed and direction.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $D$ | readings, hidden numbers behind one reading | — | — |
| $P$, $p$ | points of a rule, places on one axis | — | — |
| $y_n$, $\vect{y}$ | reading $n$, all readings | $\mathbb{R}$, $\mathbb{R}^{N}$ | m/s |
| $f_n$, $\vect{f}$ | the hidden field at one reading, at all of them | $\mathbb{R}$, $\mathbb{R}^{N}$ | that of the field |
| $\gvect{\mu}$, $\mat{K}$ | mean and covariance of the prior at the readings | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | m/s, m²/s² |
| $\vect{u}_k$, $\vect{w}_n$ | the wind in one piece, in all pieces of reading $n$ | $\mathbb{R}^{2}$, $\mathbb{R}^{8}$ | m/s |
| $h$ | what the instrument sees | $\mathbb{R}^{8} \to \mathbb{R}$ | m/s |
| $\sigma$, $\varepsilon_n$ | size and value of its noise | $\mathbb{R}$ | m/s |
| $\tilde{y}_n$, $\tilde{v}_n$, $c_n$ | made-up reading, its variance, and a factor | $\mathbb{R}$ | m/s, m²/s², — |
| $\lambda_n$, $\gmat{\Lambda}$, $\gmat{\Lambda}_n$ | precision of a site, of all sites, of one site with many hidden numbers | $\mathbb{R}$, $\mathbb{R}^{N \times N}$, $\mathbb{R}^{8 \times 8}$ | s²/m² |
| $q(\vect{f})$, $\vect{m}$, $\mat{S}$ | the Gaussian posterior, its mean and covariance | —, $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | —, m/s, m²/s² |
| $\vect{m}_n$, $\mat{S}_n$ | mean and covariance of $\vect{w}_n$ | $\mathbb{R}^{8}$, $\mathbb{R}^{8 \times 8}$ | m/s, m²/s² |
| $\vect{a}_n$, $b_n$ | slope and offset of the straight line | $\mathbb{R}^{8}$, $\mathbb{R}$ | —, m/s |
| $g_n$ | the number that a site reads, $\vect{a}_n^\top \vect{w}_n$ | $\mathbb{R}$ | m/s |
| $\Omega_n$ | the extra variance, what the line can't follow | $\mathbb{R}$ | m²/s² |
| $g$, $m$, $s$ in [Step 3](#gp-sites-step-3) | any function, and mean and standard deviation of its input | — | — |
| $\xi_i$, $\gvect{\xi}$, $\omega_i$ | places and weights of a rule | $\mathbb{R}$, $\mathbb{R}^{D}$, $\mathbb{R}$ | — |
| $\mat{L}$ | a root, $\mat{L} \mat{L}^\top = \mat{S}_n$ | $\mathbb{R}^{8 \times 8}$ | m/s |
:::

The fits, the exact sampler, the checks and the drawing code are in GeoBench, in [`reports/gp-wind-burst/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-wind-burst).
