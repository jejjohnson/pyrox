---
title: "11.5 · Variational inference"
subtitle: "Gaussian processes · the likelihood isn't Gaussian"
short_title: "11.5 Variational inference"
description: "Sentinel-2 takes a picture of each place in Costa Rica every five days, and often there is only a cloud on it. From one month of clear or cloudy we map the chance of a clear sky. We choose the sites by climbing a score that is always below the true one. We look at why two numbers per look are enough, at the length of a step, at error bars that are too small, and at settings that don't run away."
label: "gp-vi"
date: "2026-12-26"
keywords: ["Gaussian processes", "variational inference", "evidence lower bound", "natural gradient", "conjugate-computation variational inference", "probit", "mean-field", "cloud mask", "Sentinel-2", "GOES-16", "pyrox"]
abbreviations:
  VI: variational inference
  EP: expectation propagation
  KL: Kullback-Leibler divergence
  GOES: Geostationary Operational Environmental Satellite
  UTC: Coordinated Universal Time
---

+++ {"part": "abstract"}

We have chosen sites at the summit of the hill ([11.3](#gp-laplace)) and by asking the other readings ([11.4](#gp-ep)). On this page we choose them in a third way. There is a score for every Gaussian, and it is always below the true $\log p(\vect{y})$. So we simply climb it. This is variational inference (VI). Our readings are the pictures that the satellite Sentinel-2 took of Costa Rica in January 2024, and each one says only "clear" or "cloudy". The question is where the sky opens for an optical satellite, and how often.

+++

(gp-vi-problem)=
## The problem

The methods of this chapter replace each likelihood by a {term}`site <Site>`, which is a made-up plain reading $\tilde{y}_n$ with a precision $\lambda_n$. Then the map is a regression ([11.2](#gp-sites)). Laplace and expectation propagation (EP) find good sites, but there is something missing in both. They follow a rule until nothing moves any more, and then we hope that the result is good. EP can swing without an end, and then no number tells us which round was the best one. Laplace's evidence can run away, and then we get settings that make no sense.

It would be nicer to have one number that says how good a Gaussian is. Then we could compare any two of them, and "better" would mean "higher". **Is there such a number? What do we pay for it? And can we trust it for the settings as well?**

### Running example: Will there be a cloud on the picture?

Sentinel-2 is a pair of satellites that take pictures of all land with 10 m pixels [@drusch2012]. They pass over a place every five days, always at the same time of day. In Costa Rica this is shortly after 10 in the morning. If there is a cloud at this moment, you wait another five days. So if you want to see a forest, a volcano or a coast from above, the first question is: how often is the sky open there?

A month gives about six looks at each place. That's not much. So we also use the neighbours.

::::{figure}
:label: fig-gp-vi-data

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of Costa Rica with clear pixels in blue and cloudy ones in grey. On many days the Caribbean side and the mountains are grey and the Pacific side is blue. On days with a pass of Sentinel-2, dots show the places that it saw, filled if clear and empty if cloudy. On the right one bar for each day of January to March 2024 with the clear share of the country, which jumps between 5 and 99 percent"
}
:::

The real sky of each morning. Go through the days: the circles are all that Sentinel-2 saw.
::::

Where do we know the sky from? The weather satellite GOES-16 looks at this part of the world all the time, and every ten minutes it says for each pixel of 2 km if there is a cloud [@heidinger2013]. So we take the real passes of Sentinel-2 in January 2024 with their real outlines, and ask GOES what the sky was like at this minute. This gives us our looks. And GOES also knows the days in between, so at the end it can tell us if our map was right. (Is it allowed to replace one satellite by the other? We compared 248 images. The cloud cover that Sentinel-2 reports itself and the one of GOES have a correlation of 0.96, and they differ by 6 points on average.)

| January 2024 | Value |
|:--|--:|
| Passes of Sentinel-2 over the country | 11 |
| Places, one every 0.2° (22 km) | 108 |
| Looks | 599 |
| Clear ones | 415 |

**The size of a pixel matters.** Over the whole season, from January to March, a pixel of 2 km was clear in 64 % of the mornings. A square of 10 km was *completely* clear in only 42 %. And 90 % of the country at once was clear on 4 of 90 mornings. So "clear" means on this page that there is no cloud on 2 km. If you need a larger piece, then the chance is smaller, and you have to make the readings again with your own size.

:::{dropdown} Code: the looks of January

The list of images comes from an open catalogue, and the cloud masks from a public bucket. No login is needed. It reads about 250 MB and takes less than a minute. (It needs `netCDF4` and `shapely`.)

```python
import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import netCDF4
import numpy as np
from shapely import contains_xy
from shapely.geometry import shape

CATALOGUE = "https://earth-search.aws.element84.com/v1/search"
BUCKET = "https://noaa-goes16.s3.amazonaws.com/"
COUNTRIES = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
    "ne_10m_admin_0_countries.geojson"
)


def fetch(url, body=None):
    kind = {"content-type": "application/json"} if body else {}
    body = json.dumps(body).encode() if body else None
    return urllib.request.urlopen(urllib.request.Request(url, body, kind)).read()


# the images of Sentinel-2 in January, and the time and the outline of each
ask = {
    "collections": ["sentinel-2-l2a"],
    "bbox": [-86, 8, -82, 11.4],
    "datetime": "2024-01-01T00:00:00Z/2024-01-31T23:59:59Z",
    "limit": 500,
}
outlines = {}
for image in json.loads(fetch(CATALOGUE, ask))["features"]:
    at = datetime.fromisoformat(image["properties"]["datetime"])
    ten = round((at.hour * 60 + at.minute + at.second / 60) / 10) - 96  # after 16:00
    outlines.setdefault((at.day - 1, ten), []).append(shape(image["geometry"]))


def mask(day, ten):
    """The cloud mask of GOES-16 at this time, if there is one."""
    folder = f"{BUCKET}?list-type=2&prefix=ABI-L2-ACMF/2024/{day + 1:03d}/16/"
    names = sorted(re.findall(r"<Key>(.*?)</Key>", fetch(folder).decode()))
    names = [n for n in names if re.search(rf"_s\d{{9}}{ten}[0-4]", n)]
    return fetch(BUCKET + names[0]) if names else None


with ThreadPoolExecutor(4) as pool:
    images = dict(zip(outlines, pool.map(lambda k: mask(*k), outlines), strict=True))


def ground(nc):
    """Latitude and longitude of each pixel in the middle of the image."""
    g = nc["goes_imager_projection"]
    a, b = g.semi_major_axis, g.semi_minor_axis
    high = g.perspective_point_height + a
    x, y = np.meshgrid(nc["x"][CUT].data, nc["y"][CUT].data)
    A = np.sin(x) ** 2 + (np.cos(x) * np.cos(y)) ** 2
    A += (a / b * np.cos(x) * np.sin(y)) ** 2
    B = -2 * high * np.cos(x) * np.cos(y)
    r = (-B - np.sqrt(B**2 - 4 * A * (high**2 - a**2))) / (2 * A)
    px, py, pz = r * np.cos(x) * np.cos(y), -r * np.sin(x), r * np.cos(x) * np.sin(y)
    lat = np.degrees(np.arctan((a / b) ** 2 * pz / np.hypot(high - px, py)))
    return lat, g.longitude_of_projection_origin - np.degrees(np.arctan(py / (high - px)))


CUT = slice(1800, 2700)
clear = {}
for key, raw in images.items():
    if raw:
        with netCDF4.Dataset("mask", memory=raw) as nc:
            clear[key] = nc["ACM"][CUT, CUT].data <= 1  # clear, or probably clear
            lat, lon = ground(nc)

# a place every 0.2 degrees, on land: the nearest pixel of GOES
borders = json.loads(fetch(COUNTRIES))["features"]
land = next(shape(f["geometry"]) for f in borders if f["properties"]["ADMIN"] == "Costa Rica")
land = max(land.geoms, key=lambda g: g.area)
flat = lambda la, lo: np.stack([(lo + 84) * 111.2 * np.cos(np.radians(10)), (la - 9.7) * 111.2], -1)
inside = contains_xy(land, lon, lat)
pixels, row, column = flat(lat[inside], lon[inside]), *np.nonzero(inside)
grid = np.meshgrid(np.arange(8.1, 11.4, 0.2), np.arange(-85.9, -82, 0.2), indexing="ij")
far = np.linalg.norm(flat(*(g.ravel() for g in grid))[:, None] - pixels[None], axis=2)
places = far.argmin(1)[far.min(1) < 2]

where, day, y = [], [], []
for (d, ten), sky in sorted(clear.items()):
    seen = np.zeros(len(places), bool)
    spots = lon[row[places], column[places]], lat[row[places], column[places]]
    for outline in outlines[d, ten]:
        seen |= contains_xy(outline, *spots)
    for k in places[seen]:
        where.append(pixels[k])
        day.append(d)
        y.append(1.0 if sky[row[k], column[k]] else -1.0)
where, day, y = np.array(where), np.array(day, float), np.array(y)
```
:::

(gp-vi-idea)=
## The idea

**ELI5: the balloon under the ceiling.** You are in a dark room and want to know how high the ceiling is. You can't see it. But you have a balloon on a stick, and you can push it up at any place. The balloon never goes through the ceiling. So wherever you are, the ceiling is *at least* as high as the balloon. If you push it a bit higher, then you know a bit more. And if you have pushed it as high as it goes, then you have a good guess for the ceiling, and you also know in which place you should stand.

The ceiling is the true score $\log p(\vect{y})$, which we can't compute. The place where you stand is a Gaussian $q$. The height of the balloon is the **bound** $\mathcal{F}(q)$, and this one we can compute.

And the best thing is that the distance to the ceiling has a meaning. **It tells you how different your Gaussian is from the true posterior.** So if you push the balloon higher, you automatically get a better Gaussian.

::::{figure}
:label: fig-gp-vi-one

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "one",
  "alt": "On the left the wide prior, the falling likelihood of a cloudy look, the exact posterior with its middle near minus 1.2 and a longer tail to the left, and your own Gaussian, that can be moved. On the right a map of the bound over the middle and the width of the Gaussian. It has one top. Expectation propagation is slightly above it with a larger width, and Laplace is to the right and below"
}
:::

Computed in your browser. Try to find the top by hand, and then press "One step up" from the start.
::::

:::{prf:algorithm} Variational inference with sites
:label: gp-vi-alg

**Input:** prior mean $\gvect{\mu}$ and covariance $\mat{K}$, readings $\vect{y}$, a likelihood, a step size $\rho$.

1. Start with empty sites, $\lambda_n = 0$. The regression gives the prior.
2. For each reading, average the slope and the bend of $\log p(y_n \mid f)$ over the Gaussian that we have now ([Step 2](#gp-vi-step-2)).
3. This gives a new site. Move a part $\rho$ of the way to it ([Step 3](#gp-vi-step-3)).
4. Do the regression with the new sites, and compute the bound.
5. Go back to 2 until the bound doesn't rise any more.

**Output:** the Gaussian of the last regression, and the bound, which we also use to choose the settings ([Step 6](#gp-vi-step-6)).
:::

(gp-vi-model)=
## The model

:::{prf:assumption} A map that stays, and weather that changes
:label: gp-vi-a1
:enumerator: A1

The hidden value of look $n$, at the place $\vect{x}_n$ on day $d_n$, is

$$
f_n = \mu + c(\vect{x}_n) + w_{d_n}(\vect{x}_n)
$$ (gp-vi-eq-parts)

The map $c$ is the same on all days. The weather $w_d$ is a new draw on each day of a pass, and knows nothing about the other days. Both are Gaussian processes with a Matérn-3/2 kernel.
:::

:::{aside}
**A1 breaks** if a cloudy week lasts longer than the five days between two passes, and where a mountain stands next to a dry valley.
:::

:::{prf:assumption} Clear if it is above zero
:label: gp-vi-a2
:enumerator: A2

We write $y_n = 1$ for a clear look and $y_n = -1$ for a cloudy one. Given $f_n$, the looks are independent, with

$$
p(y_n \mid f_n) = \Phi(y_n f_n)
$$ (gp-vi-eq-probit)

where $\Phi$ is the cumulative distribution of the standard normal. This is the [probit likelihood](#gp-zoo-eq-threshold).
:::

:::{aside}
**A2 breaks** if the cloud mask is wrong in the same way each day, for example over a bright crater.
:::

:::{prf:assumption} A Gaussian posterior
:label: gp-vi-a3
:enumerator: A3

We look for the best $q(\vect{f}) = \mathcal{N}(\vect{m}, \mat{S})$, with any mean and any covariance.
:::

:::{aside}
**A3 breaks** where all looks say the same. Then the true posterior has a long tail on one side.
:::

Why do we need the weather in A1? Clouds are larger than 22 km. So if one place is cloudy, then its neighbour is probably cloudy on the same day too. We would count the same cloud twenty times, and believe that we have seen twenty independent things. We have met this trap in [10.2](#gp-svgp-step-5) already. With the weather, looks of the same day are allowed to agree for another reason than the map. At the [end of the page](#gp-vi-test) we try what happens without it.

The settings are the ones with the highest bound: $\mu = 1.78$, a map with a size of 1.72 and a reach of 36 km, and weather with a size of 1.94 and a reach of 84 km.

(gp-vi-step-1)=
### Step 1: A score that is never too high

Uses [A2](#gp-vi-a2).

Take a single look first, with the prior $p(f) = \mathcal{N}(M, V)$. The true score is $\log p(y) = \log \int p(f) \, p(y \mid f) \, df$. We write any other distribution $q(f)$ into it, multiply and divide:

$$
\log p(y) = \log \mathbb{E}_{q} \left[ \frac{p(f) \, p(y \mid f)}{q(f)} \right] \geq \mathbb{E}_{q} \left[ \log \frac{p(f) \, p(y \mid f)}{q(f)} \right] = \mathcal{F}(q)
$$ (gp-vi-eq-jensen)

The logarithm is bent downwards, so the logarithm of an average is never smaller than the average of the logarithms. That's all. Now we sort the parts:

$$
\mathcal{F}(q) = \underbrace{\mathbb{E}_{q} [\log p(y \mid f)]}_{\text{fit the look}} - \underbrace{\mathrm{KL}(q \Vert p)}_{\text{stay near the prior}}
$$ (gp-vi-eq-bound-one)

This is the same bound as in [10.1](#gp-fitc-vfe-step-3) and [10.2](#gp-svgp-step-1). There the reading was Gaussian, and the bound was needed because of the inducing points. Here we need it because of the likelihood.

**How far below are we?** We write $p(f) \, p(y \mid f) = p(f \mid y) \, p(y)$ into [Eq. %s](#gp-vi-eq-jensen), and get

$$
\log p(y) - \mathcal{F}(q) = \mathrm{KL}\left( q(f) \, \Vert \, p(f \mid y) \right) \geq 0
$$ (gp-vi-eq-gap)

So the gap is the Kullback-Leibler divergence (KL) from our $q$ to the true posterior. We can't compute the gap, because we don't know $\log p(y)$. But $\log p(y)$ doesn't depend on $q$. So the highest bound belongs to the Gaussian with the smallest gap.

**Numbers check.** One place, before we saw anything: $M = 1.78$ and $V = 1.72^2 + 1.94^2 = 2.59^2$. Now a cloudy look. We start with $q$ equal to the prior. The KL is zero, and the look alone costs $-5.95$ on average, so $\mathcal{F} = -5.95$. The best Gaussian is $\mathcal{N}(-1.20, 1.42^2)$ with $\mathcal{F} = -1.368$. The true score is $\log \Phi(-1.78 / \sqrt{1 + 2.59^2}) = -1.342$. So the gap is 0.026 nats ✓, and the balloon is almost at the ceiling.

:::{dropdown} Code: one look

```python
import jax
import jax.numpy as jnp
import gaussx_infer as gi
from jax.scipy.special import log_ndtr

jax.config.update("jax_enable_x64", True)
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(40)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def look(y, f):
    """log Φ(y f), its slope and its bend."""
    log_p = log_ndtr(y * f)
    r = jnp.exp(-0.5 * f**2 - 0.5 * jnp.log(2 * jnp.pi) - log_p)
    return log_p, y * r, -r * (y * f + r)


def average(y, m, v):
    """The averages of the three over N(m, v)."""
    f = m[..., None] + jnp.sqrt(v)[..., None] * NODES
    return tuple(part @ WEIGHTS for part in look(y[..., None], f))


# the prior at one place, and a cloudy look
M, V, cloudy = jnp.array(1.776), jnp.array(1.718**2 + 1.940**2), jnp.array(-1.0)


def score(m, v):
    """The bound of the Gaussian N(m, v)."""
    kl = 0.5 * (v / V + (m - M) ** 2 / V - 1 + jnp.log(V / v))
    return average(cloudy, m, v)[0] - kl


m, v = M, V
heights = []
for _ in range(30):
    heights.append(float(score(m, v)))
    _, g, h = average(cloudy, m, v)
    precision, information = -h, g - h * m  # the site
    v = 1 / (1 / V + precision)
    m = v * (M / V + information)
true_score = float(log_ndtr(cloudy * M / jnp.sqrt(1 + V)))
```

`heights` starts at −5.95, −1.434, −1.375, and ends at −1.368.
:::

(gp-vi-step-2)=
### Step 2: Two numbers per look

Uses [A3](#gp-vi-a3) and [Eq. %s](#gp-vi-eq-bound-one).

For all looks together nothing changes. The likelihood is a product, so its logarithm is a sum, and each part needs only the marginal $\mathcal{N}(m_n, s_n^2)$ of its own look:

$$
\mathcal{F} = \sum_{n=1}^{N} \mathbb{E}_{\mathcal{N}(m_n, s_n^2)} [\log p(y_n \mid f)] - \mathrm{KL} \left( \mathcal{N}(\vect{m}, \mat{S}) \, \Vert \, \mathcal{N}(\gvect{\mu}, \mat{K}) \right)
$$ (gp-vi-eq-bound)

But now $\mat{S}$ has $N (N + 1) / 2$ numbers. For our 599 looks, $\vect{m}$ and $\mat{S}$ together are 180,299 numbers. Do we really have to search for all of them?

No! Look at which part of the bound knows about which part of $\mat{S}$. The expected log likelihood only sees the diagonal. All other entries appear in the KL alone, and this one is known. We take the derivative with respect to $\mat{S}$ and set it to zero:

$$
\frac{\partial \mathcal{F}}{\partial \mat{S}} = -\frac{1}{2} \gmat{\Lambda} - \frac{1}{2} \mat{K}^{-1} + \frac{1}{2} \mat{S}^{-1} = \mat{0}
$$ (gp-vi-eq-stationary)

Here $\gmat{\Lambda}$ is diagonal, with

$$
\lambda_n = -2 \, \frac{\partial}{\partial s_n^2} \mathbb{E}_{\mathcal{N}(m_n, s_n^2)} [\log p(y_n \mid f)] = -\mathbb{E}_{\mathcal{N}(m_n, s_n^2)} \left[ \frac{\partial^2}{\partial f^2} \log p(y_n \mid f) \right]
$$ (gp-vi-eq-precision)

(The second equality is an old rule for Gaussians: a derivative in the variance is half of the average second derivative [@opper2009].) So $\mat{S}^{-1} = \mat{K}^{-1} + \gmat{\Lambda}$, which is exactly the covariance of a regression on sites. In the same way the derivative in $\vect{m}$ gives $\mat{K}^{-1} (\vect{m} - \gvect{\mu}) = \vect{g}$ with the average slope $g_n$. Together, the site of look $n$ is

$$
\lambda_n = -\mathbb{E}_{q}[h_n(f)], \qquad \lambda_n \tilde{y}_n = \mathbb{E}_{q}[g_n(f)] + \lambda_n m_n
$$ (gp-vi-eq-site)

where $g_n(f)$ and $h_n(f)$ are the slope and the bend of $\log p(y_n \mid f)$.

**This is worth to remember.** Nobody told the method to use sites. We allowed *every* Gaussian, and the best one has this form by itself. So the 180,299 numbers are really 1,198, a made-up reading and its precision for each look [@opper2009].

**Numbers check.** For the cloudy look from above, the average over $\mathcal{N}(-1.20, 1.42^2)$ gives a precision of 0.347, and the made-up reading is $-2.48$. The regression with the prior gives $1 / (1 / 2.59^2 + 0.347) = 2.02 = 1.42^2$ ✓.

The averages are integrals over one number, so a [Gauss-Hermite rule](#gp-sites-step-3) with 20 to 40 nodes does them.

(gp-vi-step-3)=
### Step 3: Climb, but in the right direction

Uses [Eq. %s](#gp-vi-eq-site).

The averages in [Eq. %s](#gp-vi-eq-site) depend on $\vect{m}$ and $\mat{S}$, and these depend on the sites. So we go in rounds. We compute the averages with the Gaussian that we have, and move a part $\rho$ of the way:

$$
\begin{aligned}
\lambda_n &\leftarrow (1 - \rho) \, \lambda_n - \rho \, \mathbb{E}_{q}[h_n] \\
\lambda_n \tilde{y}_n &\leftarrow (1 - \rho) \, \lambda_n \tilde{y}_n + \rho \left( \mathbb{E}_{q}[g_n] - \mathbb{E}_{q}[h_n] \, m_n \right)
\end{aligned}
$$ (gp-vi-eq-step)

This looks like a rule that somebody made up. But it is a real gradient step on the bound, the {term}`natural gradient <Natural gradient>`, which we know from [10.4](#gp-whitened-step-4). A normal gradient asks which direction is the steepest if we change the *numbers* $\vect{m}$ and $\mat{S}$. But a change of 0.1 in the mean is a lot if the error bar is 0.05, and nothing if it is 5. The natural gradient measures the size of a step by how much the *distribution* changes. For a Gaussian this needs no extra work. If we write it with $\mat{S}^{-1} \vect{m}$ and $\mat{S}^{-1}$, then the natural step is an average of the old and the new, as in [Eq. %s](#gp-vi-eq-step). It is called conjugate-computation VI [@khan2017], because each step is a regression with a conjugate, plain reading.

And the other way? We could just give all 180,299 numbers to Adam. We tried it twice: with a mean and a Cholesky factor of $\mat{S}$, and with both in the round coordinates $\vect{f} = \gvect{\mu} + \mat{L} \vect{u}$, where $\mat{L} \mat{L}^\top = \mat{K}$.

::::{figure}
:label: fig-gp-vi-climb

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "climb",
  "alt": "The distance to the top of the bound over the number of steps, both on logarithmic axes. Natural steps of 0.7 fall below 0.01 nats after 9 steps. Full steps are slower and need 22. Steps of 0.1 need 52. Adam in round coordinates needs 228 steps to come within 0.1 nats and then jumps around, and Adam on the mean and the factor is still 0.25 nats away after 2,000"
}
:::

Computed for the 599 looks. Look at the first ten steps, and then at the far end.
::::

| From the prior to 0.1 nats below the top | Steps |
|:--|--:|
| **Natural steps**, $\rho = 0.7$ | 7 |
| Natural steps, $\rho = 1$ | 11 |
| Natural steps, $\rho = 0.1$ | 34 |
| Adam, round coordinates, learning rate 0.03 | 228 |
| Adam, round coordinates, learning rate 0.003 | 1,937 |
| Adam, mean and Cholesky factor, three learning rates | not in 2,000 |

**Both ways climb the same hill, and they arrive at the same Gaussian. But the natural steps need ten and not hundreds.** And they carry only two numbers per look.

**How long should a step be?** A full step $\rho = 1$ takes the new sites and forgets the old ones. It sounds like the fastest way, but it jumps over the summit again and again. With $\rho = 0.7$ to 0.8 this error cancels. We saw the same with EP, [and for the same reason](#gp-ep-step-3): neighbours don't know that the others move too. How often does it matter? Further down we make 88 maps, one for each morning. With full steps 18 of them never settle, and one of them loses 139 nats in a single round. With $\rho = 0.7$ all of them settle, and the bound never falls. But if we make the fields five times larger, then even 0.7 is too long for 50 of the 88, and 0.5 for 10.

There is one difference to EP, and we like it a lot. **We can look at the height.** If the bound falls in a round, then the step was too long, so take half of it. EP has no such number.

:::{dropdown} Code: all looks, with natural steps

```python
from kernellib.functional import matern_kernel

P = {"mean": 1.776, "map": (1.718, 36.12), "weather": (1.940, 84.43)}
where, day, y = jnp.asarray(where), jnp.asarray(day), jnp.asarray(y)
N = len(y)


def matern(size, km, a, b):
    return matern_kernel(a, b, size**2, km, 1.5)


def table(p):
    """The prior covariance of all looks: the map, and the weather of the same day."""
    same = day[:, None] == day[None]
    K = matern(*p["map"], where, where) + same * matern(*p["weather"], where, where)
    return K + 1e-4 * jnp.eye(N)


def regress(L, mean, sites):
    """The Gaussian of the prior and the sites, and the integral of both.

    `gi.site_posterior` gives the Gaussian too, but not for an empty site.
    """
    nat, lam = sites.nat1[:, 0], -2 * sites.nat2[:, 0, 0]
    root = jnp.linalg.cholesky(jnp.eye(N) + L.T @ (lam[:, None] * L))
    half = jax.scipy.linalg.solve_triangular(root, L.T, lower=True)
    S, r = half.T @ half, nat - lam * mean
    integral = 0.5 * r @ S @ r - jnp.log(jnp.diag(root)).sum()
    integral += (nat * mean - 0.5 * lam * mean**2).sum()
    return mean + S @ r, S, integral


@jax.jit
def bound(L, mean, sites):
    m, S, integral = regress(L, mean, sites)
    v = jnp.diag(S)
    nat, lam = sites.nat1[:, 0], -2 * sites.nat2[:, 0, 0]
    left_out = average(y, m, v)[0] - (nat * m - 0.5 * lam * (m**2 + v))
    return integral + left_out.sum()


@jax.jit
def step(L, mean, sites, rate):
    """One natural-gradient step."""
    m, S, _ = regress(L, mean, sites)
    _, g, h = average(y, m, jnp.diag(S))
    # today (gaussx): the information g − h m and minus half the precision
    return gi.cvi_update_sites(sites, (g - h * m)[:, None], 0.5 * h[:, None, None], rate)


L = jnp.linalg.cholesky(table(P))
sites = gi.GaussianSites(jnp.zeros((N, 1)), jnp.zeros((N, 1, 1)))
climb = [float(bound(L, P["mean"], sites))]
for _ in range(30):
    sites = step(L, P["mean"], sites, 0.7)
    climb.append(float(bound(L, P["mean"], sites)))
m, S, _ = regress(L, P["mean"], sites)
```

`climb` goes from −1478.4 over −274.0 and −250.9 to −245.34. For your own data, also check that it never falls.
:::

:::{dropdown} Code: the same with Adam

```python
import optax


@jax.jit
@jax.value_and_grad
def minus_bound(q):
    """−𝓕 for a mean and a factor in the round coordinates f = mean + L u."""
    u, T = q[0], jnp.tril(q[1])
    m, v = P["mean"] + L @ u, ((L @ T) ** 2).sum(1)
    kl = 0.5 * ((T**2).sum() + u @ u - N) - jnp.log(jnp.abs(jnp.diag(T))).sum()
    return kl - average(y, m, v)[0].sum()


q = (jnp.zeros(N), jnp.eye(N))
rule = optax.adam(0.03)
state, slow = rule.init(q), []
for _ in range(300):
    value, slope = minus_bound(q)
    slow.append(-float(value))
    move, state = rule.update(slope, state)
    q = optax.apply_updates(q, move)
```

After 300 steps it is at −245.35.
:::

(gp-vi-step-4)=
### Step 4: Where does it look?

Uses [Eq. %s](#gp-vi-eq-site).

Now we can put the three methods next to each other. All of them use a slope and a bend of the log likelihood. They only look at them in different places:

| | Slope and bend of | Seen from |
|:--|:--|:--|
| [Laplace](#gp-laplace-eq-site) | $\log p(y_n \mid f)$ | one point, the summit |
| [EP](#gp-ep-eq-site) | $\log \int p(y_n \mid f) \, \mathcal{N}(f; m_n^c, v_n^c) \, df$ | the {term}`cavity <Cavity>`, what the others expect |
| **VI** | $\int \log p(y_n \mid f) \, \mathcal{N}(f; m_n, s_n^2) \, df$ | the posterior itself, with this look in it |

So VI doesn't take a look out. This makes it simpler: no cavity, and no variance that can become negative. And the logarithm is *inside* of the average. EP asks "how likely is this look?", and VI asks "how much does it hurt on average?".

This is a real difference, and we can see it in the KL. VI makes $\mathrm{KL}(q \Vert p)$ small, which is an average over $q$. If $q$ has mass where the true posterior has almost none, then the logarithm is huge. If $q$ has *no* mass where the posterior has some, then this place isn't even counted. So VI prefers to be too narrow. EP makes the other direction $\mathrm{KL}(p \Vert q)$ small for each look, which is an average over the truth. So it has to cover everything, and it matches the mean and the variance.

| One look, prior $\mathcal{N}(1.78, 2.59^2)$ | Cloudy: mean | Width | Clear: mean | Width |
|:--|--:|--:|--:|--:|
| Exact, and EP | −1.23 | 1.52 | 2.84 | 1.98 |
| VI | −1.20 | 1.42 | 2.86 | 1.85 |
| Laplace | −0.77 | 1.31 | 2.09 | 2.01 |

VI is almost right in the middle, but 7 % too narrow. Laplace has its own problem. It sits on the summit, and the summit isn't in the middle.

**And between EP and VI there is a dial.** Take out only a part $\alpha$ of the site and put back $p(y_n \mid f)^\alpha$, and you have [power EP](#gp-ep-step-7). For $\alpha \to 0$ the cavity becomes the posterior itself, and $\frac{1}{\alpha} \log \mathbb{E}[p^\alpha]$ becomes $\mathbb{E}[\log p]$. This is VI [@bui2017]. We checked it with $\alpha = 0.001$, and the sites are the same.

Laplace is a special case too. Give $q$ no width, $s_n^2 \to 0$, and the averages become the values at one point.

(gp-vi-step-5)=
### Step 5: What is too small

Uses [A3](#gp-vi-a3).

"Variational inference underestimates the error bars." You find this sentence everywhere, and it is true. But by how much? There are three different things in it.

**1. The error bar of a single look.** We have exact draws for the same settings, from {term}`elliptical slice sampling <Elliptical slice sampling>` [@murray2010elliptical]. Against these, the error bars of VI are 3 % too small on average, and never more than 7 %. With EP it is 1 %.

**2. The error bar of a sum.** The covariances are a bit too small as well, all in the same direction, and in a sum they add up. The sum of $f$ over all 599 looks has an error bar that is 9 % too small. With EP it is 6 %, and with Laplace 5 %. So nobody is perfect here.

**3. If you forbid the correlations.** This is where the sentence comes from. Many programs use a $q$ in which all numbers are independent (it is called {term}`mean-field <Mean-field>`), because then $\mat{S}$ is only a diagonal. What does this do?

::::{figure}
:label: fig-gp-vi-pair

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "pair",
  "alt": "Two neighbours with a strong correlation. The true posterior is a long narrow ellipse along the diagonal. The best Gaussian without a correlation is a small circle that fits inside of the ellipse, in its narrow direction"
}
:::

Computed in your browser. Move the correlation up, and watch the circle.
::::

The circle has to stay inside of the ellipse, because VI doesn't like mass where the truth has none. So its width is the *narrow* side of the ellipse. For our looks this is a disaster:

| Against the exact answer, 599 looks | $f$ off by | At worst | Error bar of one look | Error bar of the sum |
|:--|--:|--:|--:|--:|
| **VI** | 0.03 | 0.10 | 0.97 | 0.91 |
| EP | 0.02 | 0.06 | 0.99 | 0.94 |
| Laplace | 0.70 | 1.80 | 0.96 | 0.95 |
| VI without correlations | 0.63 | 1.62 | **0.30** | **0.10** |

The error bar of the sum is ten times too small. Even the mean is wrong. And the bound tells us so: it is −565.6, and with all correlations it is −245.3. **So if you hear that VI is overconfident, ask first if the correlations were allowed.** [10.3](#gp-guides) has the same story for inducing points. And with [Step 2](#gp-vi-step-2) there is no reason to forbid them. A diagonal $\mat{S}$ also has two numbers per look, so it saves nothing.

::::{figure}
:label: fig-gp-vi-gap

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "For each look, how far the mean is off and how wide the error bar is, against the exact answer. For variational inference and expectation propagation the dots lie on the lines. With Laplace clear looks are too low by up to 1.8. Without correlations the error bars are between 15 and 60 percent of the exact ones"
}
:::

Computed, against 16,000 exact draws. Go through the four methods.
::::

(gp-vi-step-6)=
### Step 6: The settings, by the bound

Uses [Eq. %s](#gp-vi-eq-gap).

The bound is below $\log p(\vect{y} \mid \gvect{\theta})$ for *every* setting $\gvect{\theta}$. So we can also push the balloon up by moving $\gvect{\theta}$. For the bound of a finished fit there is a nice formula with the sites, which needs no $\mat{K}^{-1}$:

$$
\mathcal{F} = \log \int p(\vect{f}) \prod_n t_n(f_n) \, d\vect{f} + \sum_{n=1}^{N} \mathbb{E}_{q} \left[ \log p(y_n \mid f_n) - \log t_n(f_n) \right]
$$ (gp-vi-eq-sites)

with $t_n(f) = \exp(\lambda_n \tilde{y}_n f - \frac{1}{2} \lambda_n f^2)$. The first part is the evidence of the regression, and the second part is what each site leaves out. (Compare it with [EP's evidence](#gp-ep-eq-evidence): the logarithm has moved to the inside again.) At the top the bound doesn't change if a site moves a little. So for the slope in $\gvect{\theta}$ we hold all sites still.

::::{figure}
:label: fig-gp-vi-settings

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "The score over the size of the weather. The black dots are exact. Expectation propagation goes almost through them. The bound is below them everywhere, by half a nat for a small size and by many nats for a large one, so its top is further to the left"
}
:::

Computed, with one setting changed and the others fixed.
::::

| Settings with the highest … | Size of the map | Size of the weather | Its score there | Exact score there |
|:--|--:|--:|--:|--:|
| bound (VI) | 1.72 | 1.94 | −245.3 | −243.50 ± 0.02 |
| EP evidence | 1.90 | 2.22 | −243.8 | −243.12 ± 0.02 |
| Laplace evidence | 1.74 | 2.02 | −246.6 | −243.76 ± 0.02 |

**The gap isn't the same everywhere, and this is what we pay.** With a large field the posterior is less round, so the gap is wider: 0.5 nats for a weather of size 0.5, and 12 nats for a size of 8. So the bound pulls the settings to a smaller field, where its own assumption is less wrong. Here the sizes are 10 to 13 % smaller than with EP. In the exact score this costs 0.4 nats, so it doesn't matter much. We have seen this in [10.1](#gp-fitc-vfe) too: a bound likes the settings that make the bound tight.

**Now the good side.** To see if this was only luck, we made a map for each morning of the season. There are 88 mornings with at least five clear and five cloudy places. On each one we have 108 looks at the same moment, a single field without the split of A1, and three ways to choose its settings.

::::{figure}
:label: fig-gp-vi-days

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "On the left what each method claims minus the exact score, over the reach that it chose. With Laplace a group of days sits far up, at a reach of less than 10 km. With variational inference all dots are at or below zero. On the right the clear share of the country, estimated against true. With Laplace the same days are far below the line"
}
:::

Computed. Each dot is a morning. Compare Laplace with the other two.
::::

| 88 mornings | Score minus the exact one, at most | Clear share off by | True share inside the 95 % interval |
|:--|--:|--:|--:|
| **VI** | −0.001 nats | 2.4 points | 87 |
| EP | +0.3 ± 0.3 nats | 2.4 points | 87 |
| Laplace | **+39 nats** | 7.7 points | 79 |
| Counting the clear places, no map | | 2.6 points | |

**The bound can't run away.** This isn't luck, it is [Eq. %s](#gp-vi-eq-gap). If the bound says −30, then the true score is at least −30. Laplace has no such promise. For a morning with a few clouds it says that each place is almost alone, and that all of the huge prior agrees with the looks ([11.4](#gp-ep-step-4) explains why). On 9 of the 88 mornings its score is 22 to 39 nats too high, and the reach goes down to 6 to 11 km. Its maps say there that 61 to 71 % of the country is clear. In truth it was 76 to 92 %.

**The careful side of VI.** On 14 mornings EP takes a field with a size above 10 and a normal reach. This is not a mistake of EP. The exact score really is a bit higher there, by 0.6 nats on average. If we only know yes or no, then nothing limits the size, because $\Phi(10)$ and $\Phi(100)$ are the same. VI never does this, since its gap grows with the size. The maps are almost the same, they differ by one point at most.

And to be honest: for the share of the country you don't need any of this. If you just count the clear places, you are off by 2.6 points. The map is for the places in between, and for the months in which we have few looks.

:::{dropdown} Code: settings with the highest bound

```python
import scipy.optimize as so


def settings(q):
    a = jnp.exp(q[1:])
    return {"mean": q[0], "map": (a[0], a[1]), "weather": (a[2], a[3])}


@jax.jit
@jax.value_and_grad
def minus(q, sites):
    """−𝓕 with the sites held still: at the top the bound doesn't notice when they move."""
    p = settings(q)
    return -bound(jnp.linalg.cholesky(table(p)), p["mean"], sites)


def score_at(q):
    global sites
    p = settings(jnp.asarray(q))
    root = jnp.linalg.cholesky(table(p))
    for _ in range(12):
        sites = step(root, p["mean"], sites, 0.7)
    value, slope = minus(jnp.asarray(q), sites)
    return float(value), np.asarray(slope)


start = np.array([1.0, 0.0, np.log(80), 0.0, np.log(80)])
found = so.minimize(score_at, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-8})
chosen = settings(found.x)
```

It finds 1.776, a map of 1.72 and 36.1 km, and weather of 1.94 and 84.4 km. From this start it takes about ten seconds.
:::

(gp-vi-solved)=
### Running example: Where does the sky open?

We have the posterior at the looks. For the chance at a new place on a new day, we take the map $c$ from it. The weather of a new day is unknown, so we average it out. For the probit this has a closed form:

$$
\pi(\vect{x}) = \Phi\left( \frac{\mu + c(\vect{x})}{\sqrt{1 + \sigma_w^2}} \right)
$$ (gp-vi-eq-chance)

where $\sigma_w$ is the size of the weather. We do this for each draw of the map.

::::{figure}
:label: fig-gp-vi-map

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "On the left a map of the chance of a clear sky. It is above 90 percent in the north-west, on the Pacific side, and below 40 percent along the mountains and on the Caribbean side. The truth from all days has the same pattern, with a much sharper line of clouds along the volcanoes. On the right the clear share of the country on an average day, with a peak near 69 percent, and the true share of 64 percent inside"
}
:::

Computed from the 599 looks of January. Compare it with the truth, and then look where it is unsure.
::::

| Clear share of the country on an average morning | Median | 95 % interval |
|:--|--:|:--|
| Exact draws | 69.3 % | 60.1 to 77.7 % |
| **VI** | 69.4 % | 60.1 to 77.7 % |
| EP | 69.3 % | 60.1 to 77.7 % |
| Laplace | 68.2 % | 58.3 to 76.9 % |
| What GOES saw, January | 67.1 % | |
| What GOES saw, January to March | 64.1 % | |

**In January the sky over Costa Rica was open on 69 % of the mornings, give or take 9 points.** The Pacific side in the north-west is above 90 %. Along the volcanoes and on the Caribbean side it is often below 50 %, because the trade wind pushes wet air from the north-east against the mountains.

Did the small error bars of VI do any harm? No. All methods give the same interval here. The uncertainty comes from the days that we didn't see and from the places between our places, and this part is in the prior and not in the sites.

**How long do you have to wait?** Now we can answer the question of somebody who orders pictures. Each cell has a chance $\pi$, so after $k$ looks it was clear at least once with a chance of $1 - (1 - \pi)^k$. We take the map of January, and forecast February and March with the real passes.

::::{figure}
:label: fig-gp-vi-once

:::{anywidget} figures/vi.mjs
:css: figures/start.css

{
  "figure": "once",
  "alt": "Stairs that rise with each pass in February and March: the share of the country that was clear in at least one image. The forecast with the map and the forecast with one chance for all places are drawn next to what happened"
}
:::

The forecast was made with the looks of January only.
::::

After the first two passes, on 4 February, 88 % of the country had been clear at least once. Both forecasts said 70 %, so the first days of February were clearer than usual. And look at the end of the month. One chance for everybody says that only 0.1 % is still waiting. The map says 2.2 %, since it knows that some places are often cloudy. In truth it was 0.5 %, so the map is a bit too careful, and the simple forecast too sure.

**So a month is enough almost everywhere**, if you only need a clear pixel once. But this says nothing about how long you wait for a *whole* image without a cloud.

:::{dropdown} Code: the map and the share

```python
from jax.scipy.linalg import cho_solve

p, root = P, jnp.linalg.cholesky(table(P))
new = jnp.asarray(pixels[::8])
cross = matern(*p["map"], new, where)
A = cho_solve((root, True), cross.T).T
f = p["mean"] + A @ (m - p["mean"])
C = matern(*p["map"], new, new) - A @ cross.T + A @ S @ A.T
rng = np.random.default_rng(0)
half = np.linalg.cholesky(C + 1e-6 * np.eye(len(new)))
maps = np.asarray(f) + rng.normal(size=(4000, len(new))) @ half.T
# the weather of a new day is averaged out
chance = np.asarray(jax.scipy.stats.norm.cdf(maps / np.sqrt(1 + p["weather"][0] ** 2)))
share = np.quantile(chance.mean(1), [0.025, 0.5, 0.975])
once = (1 - (1 - chance) ** 6).mean(0)  # clear in at least one of six images
```
:::

:::{dropdown} Code: the same with pyrox

`ConjugateVI` is made for the inducing points of [chapter 10](#gp-ch10). If we put them on the looks themselves, then there is no approximation left, and it does the steps of this page. The guide is a `NaturalGuide`, which stores $\mat{S}^{-1} \vect{m}$ and $-\frac{1}{2} \mat{S}^{-1}$. `svgp_elbo` is the bound.

```python
import kernellib
import numpyro.distributions as dist
import pyrox_gp as pg

# the weather sees the day as a third coordinate, so stretched that two days never meet
inputs = jnp.column_stack([where, 1e6 * day])
weather = pg.Matern(pyrox_name="weather", init_variance=1.940**2, init_lengthscale=84.43, nu=1.5)
lasting = pg.Matern(pyrox_name="map", init_variance=1.718**2, init_lengthscale=36.12, nu=1.5)
kernel = kernellib.Sum(kernellib.ActiveDims(lasting, (0, 1)), weather)
prior = pg.SparseGPPrior(
    kernel, Z=inputs, mean_fn=lambda x: P["mean"] * jnp.ones(len(x)), jitter=1e-4
)
yes_no = pg.DistLikelihood(lambda f, s, _: dist.Bernoulli(jax.scipy.stats.norm.cdf(f)))
rule = gi.GaussHermiteIntegrator(order=40)
cvi = pg.ConjugateVI(damping=0.7, integrator=rule)
guide = pg.NaturalGuide.init(N)
for _ in range(30):
    guide = cvi.step(prior, guide, yes_no, inputs, (y + 1) / 2)
same = pg.svgp_elbo(prior, guide, yes_no, inputs, (y + 1) / 2, integrator=rule)
```

`same` is −245.35, and the mean agrees with the one from above to 0.001. It is much slower than our own loop, because it does the algebra of the inducing points for nothing. Use it if you have fewer places than readings.
:::

(gp-vi-test)=
### Running example: All the other mornings

GOES knows the mornings on which Sentinel-2 didn't come. So we ask each method for one number per pixel, its chance of a clear sky, and compare it with every pixel on every other morning of the season. We do this three times: with the looks of January, of February and of March. The settings are fitted again each time. The {term}`Brier score <Brier score>` is lower for a better forecast, and nats are higher. "Map" is the distance to the true share of clear mornings at each pixel.

| Average of the three months | Nats per pixel | Brier score | Map off by | True share in the 95 % interval |
|:--|--:|--:|--:|--:|
| **VI** | −0.620 | 0.211 | 17.0 points | 3 of 3 |
| EP | −0.620 | 0.211 | 17.1 points | 3 of 3 |
| Laplace | −0.613 | 0.211 | 17.2 points | 3 of 3 |
| VI without the weather | −0.642 | 0.213 | 17.7 points | 0 of 3 |
| The five nearest places, no GP | −0.636 | 0.214 | 18.0 points |  |
| The nearest place, no GP | −0.639 | 0.219 | 19.2 points |  |
| One chance for the whole country | −0.670 | 0.237 | 23.8 points |  |

- **The three ways are the same here.** Laplace is even a bit ahead in nats. It pulls high chances down, and the forecasts of all three are too sure at the upper end: where VI says 93 % from the looks of January, it was 81 %. So a method that is a little less sure wins here, and we wouldn't read more into it.
- **Without the weather the map is only a little worse, but the error bar is wrong.** The interval for the share of the country is only a third as wide with the looks of January or February, and it misses the truth in all three months. With the weather, the truth is inside each time, once only just. This is the trap from [the model](#gp-vi-model): twenty places under one cloud are not twenty looks.
- **The GP beats the simple rivals, but not by much.** Most of the error isn't about places at all. One month isn't the next one, and nobody knows on which day the clouds come.

(gp-vi-cost)=
## What it costs

| Step | Work | 500 looks | 1,878 looks |
|:--|:--|--:|--:|
| One regression on sites, with all variances | $N^3$ | 0.02 s | 0.38 s |
| **VI**, $\rho = 0.7$ | 27 to 28 rounds | 0.59 s | 11 s |
| VI, full steps | 48 to 60 rounds | 1.3 s | 18 s |
| EP, all together, $\rho = 0.7$ | 19 to 22 rounds | 0.39 s | 8.7 s |
| Laplace | 7 to 8 steps | 0.12 s | 2.2 s |
| Adam in round coordinates, 100 steps | $N^3$ for each step | 0.53 s | |

On four cores, until no site moves by more than $10^{-6}$. So VI costs about as much as EP, and about five times as much as Laplace. Most of it is the regression with all variances. A step of Adam is cheaper than a natural step, but you need hundreds of them, and a learning rate.

The search for the settings repeats the fit, and each one can start at the sites of the last one. For our 599 looks it takes about ten seconds.

**More readings.** The regression costs $N^3$, so a few thousand looks are the end on a laptop. But look at [Eq. %s](#gp-vi-eq-bound) again: its first part is a sum over the readings. This is the big advantage of VI over the other two. With a summary at $M$ inducing points, a random batch gives a fair estimate of the sum, and each step is an average with $N / B$ in it. This works for any likelihood, and it is [10.2](#gp-svgp-step-2) step by step [@hensman2013]. In pyrox it is the code from above with fewer places in `Z` and with `num_data`.

(gp-vi-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-vi-a1), a map and weather | a ridge between two places, a rainy fortnight | a map that is too smooth, a true share outside of the interval | the height as an input, or weather with a memory in time |
| [A2](#gp-vi-a2), independent looks | a cloud mask that is always wrong at one place | a place that never opens | look at some of the pictures yourself |
| [A3](#gp-vi-a3), a Gaussian | few looks that all agree, a large field | sums with an error bar about 10 % too small, a size that is too small | EP, or exact draws |
| the correlations are allowed | a mean-field $q$ | a bound that is much lower, tiny error bars | two numbers per look, as in [Step 2](#gp-vi-step-2) |
| the step isn't too long | full steps, many looks at one thing | a bound that falls, or that rises slowly | $\rho = 0.7$, and half of it if the bound falls |
| $\lambda_n > 0$ | readings that can be wrong, Student-t | a negative precision | allow it, as in [11.4](#gp-ep-step-6), and check the bound |

(gp-vi-which)=
## Which one to use

| Your problem | Take | In pyrox |
|:--|:--|:--|
| you need the settings, and you can't watch each fit | **VI**, because its score can't run away | the loop of [Step 3](#gp-vi-step-3), with `gaussx_infer.cvi_update_sites` |
| many thousand readings | **VI** in mini-batches, with inducing points | `ConjugateVI` with a `NaturalGuide`, or `svgp_elbo` |
| up to some thousand yes or no, limits, intervals | [EP](#gp-ep-which) is a bit closer | `ExpectationPropagation(max_iter=200, evidence="ep")` |
| counts, one quick map | [Laplace](#gp-laplace-which) | `LaplaceInference(damping=0.5, max_iter=100)` |
| $q$ isn't what you want to compute, but a sum over it | EP, or exact draws from a good start | — |

If you compare two *models*, be careful with the bound. A model with a tight bound can win against a better one with a loose bound. Use it for the settings of one model.

(gp-vi-chapter)=
## The rest of the chapter

| Page | Where it looks at the likelihood |
|:--|:--|
| [11.1](#gp-zoo) | nowhere yet, it chooses the likelihood |
| [11.2](#gp-sites) | a straight line on average, for one round |
| [11.3](#gp-laplace) | slope and bend at the summit |
| [11.4](#gp-ep) | the mean and the variance of the cavity times the likelihood |
| **11.5, this page** | the mean slope and bend over the posterior itself, so that a bound is as high as possible |
| [11.6](#gp-fast-sites) | any of these, with a fast regression |

The old notebook of gaussx on [natural-gradient VI](https://github.com/jejjohnson/gaussx/blob/main/docs/notebooks/natural_gradient_vi.ipynb) builds the same steps on a small made-up example, with random draws in place of the rule.

(gp-vi-reference)=
## Words and symbols

{term}`Site <Site>`, {term}`cavity <Cavity>`, {term}`mean-field <Mean-field>` and {term}`natural gradient <Natural gradient>` have their entries on other pages. New here are:

:::{glossary}
Conjugate-computation variational inference
: Natural-gradient steps on the bound, written as an update of the sites. Each step is a regression with made-up plain readings.

Cloud mask
: A yes or no for each pixel of a satellite image that says if there is a cloud.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | looks | — | — |
| $y_n$, $\vect{y}$ | look $n$, 1 for clear and −1 for cloudy, all of them | — | — |
| $\vect{x}_n$, $d_n$ | place and day of look $n$ | $\mathbb{R}^2$, — | km, days |
| $f_n$, $\vect{f}$ | the hidden value of a look, of all | $\mathbb{R}$, $\mathbb{R}^{N}$ | — |
| $\mu$, $c$, $w_d$ | mean, the map that stays, the weather of day $d$ | functions | — |
| $\sigma_w$ | size of the weather | $\mathbb{R}$ | — |
| $\gvect{\mu}$, $\mat{K}$ | mean and covariance of the prior at the looks | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | — |
| $M$, $V$ | mean and variance of the prior at one place | $\mathbb{R}$ | — |
| $q$, $\vect{m}$, $\mat{S}$, $m_n$, $s_n^2$ | our Gaussian, its mean and covariance, and those of one look | — | — |
| $\mathcal{F}$ | the bound on $\log p(\vect{y} \mid \gvect{\theta})$ | $\mathbb{R}$ | nats |
| $g_n(f)$, $h_n(f)$ | slope and bend of $\log p(y_n \mid f)$ | $\mathbb{R}$ | — |
| $\tilde{y}_n$, $\lambda_n$, $\gmat{\Lambda}$ | made-up reading and precision of a site, all precisions | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{N \times N}$ | — |
| $t_n(f)$ | the site without its factor | $\mathbb{R} \to \mathbb{R}$ | — |
| $m_n^c$, $v_n^c$ | mean and variance of the cavity | $\mathbb{R}$ | — |
| $\rho$ | length of a step, 1 is a full one | $\mathbb{R}$ | — |
| $\mat{L}$, $\vect{u}$ | a root of $\mat{K}$, round coordinates | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\alpha$ | the part of a reading in power EP | $\mathbb{R}$ | — |
| $\pi(\vect{x})$ | the chance of a clear sky on a new day | $[0, 1]$ | — |
| $\gvect{\theta}$ | the settings: $\mu$, two sizes, two reaches | $\mathbb{R}^{5}$ | — |
:::

The fits, the exact sampler, the checks and the drawing code are in GeoBench, in [`reports/gp-clear-sky/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-clear-sky).
