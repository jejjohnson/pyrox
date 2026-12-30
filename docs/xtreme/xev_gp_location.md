---
title: "13.1 · A GP on the location"
subtitle: "Extremes and events · Spatial GPs on the parameters"
short_title: "13.1 A GP on the location"
description: "110 rain gauges know their own extremes, and nobody knows what happens between them. We put a Gaussian process under the location of the GEV, so that near stations count more than far ones, and get a map of the wettest day of the year with an honest range. Then we ask 596 gauges that the model has never seen: it wins, except where a mountain stands in the way."
label: "xev-gp-location"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "Gaussian process", "kriging", "spatial extremes", "lengthscale", "nugget", "Matérn", "latent field", "extreme rainfall", "Spain", "Iberia", "AEMET", "NumPyro", "NUTS", "pyrox-gp", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  NUTS: no-U-turn sampler
  AEMET: the Spanish weather service
---

+++ {"part": "abstract"}

A return level at a rain gauge is fine, but nobody lives in a rain gauge. We want the map in between. In [12.2](#xev-pooling) the stations learned from each other as a group in which everybody is equally far from everybody. Here we give them places: the location of the GEV becomes a smooth field over Iberia, a Gaussian process, plus a small part that each place keeps for itself. The records of 110 stations say that the field forgets itself over about 200 km (120 to 400), that it goes up and down by about 40 %, and that two neighbours still differ by about 20 % each for reasons of their own. At 596 gauges that no fit has seen, the field beats a group without a map by 13 nats in 100 years. It also shows its weak spot. Above 900 m, 18 % of the years pass a height that 10 % should, since the model has never heard of mountains.

+++

(xev-gp-location-problem)=
## The problem

In [chapter 12](#xev-pooling) we ended with a GEV for each of 110 stations. But ask that model about Utiel, a town between Valencia and Albacete that has no station in our list, and it says: "some member of the group". It would say the same about Vigo. It doesn't know that Utiel is about 70 km from Valencia.

You know the job from the other side of the coast. An altimeter gives you sea level along a few tracks, and you want the map. Optimal interpolation does it: near tracks count more than far ones, and there's an error map for the gaps. The only difference is what we interpolate. There it's a measurement. Here it's a *parameter of a law*, and nobody has ever measured one.

**What is the wettest day of a normal year at a place without a gauge, and how sure are we?**

### Running example: 110 stations that teach, 596 gauges that test

The teachers are the stations of chapter 12: 110 records of AEMET with 20 to 76 whole years, 5,470 wettest days of the year in all. For the exam we take 596 other gauges of AEMET, with 5 whole years or more. They were left out of chapter 12 because they're short or close to another one. No fit on this page sees them.

::::{figure}
:label: fig-xev-gp-location-places

:::{anywidget} figures/gp_location.mjs
:css: figures/start.css

{
  "figure": "places",
  "alt": "Map of Iberia with 110 stations as dots, coloured by the middle of their wettest days: blue, 30 to 40 millimetres, in the interior and on the plateau, and orange, 60 to 90, in Galicia, on the north coast, in Catalonia and at Valencia. There are none in Portugal. The other button shows 596 test gauges"
}
:::

The middle of the wettest days at each place. Look at the teachers, then at the test. Neither has a gauge in Portugal.
::::

You can nearly draw the map with your finger: orange in Galicia, on the north coast and in Catalonia, blue on the plateau. That's all a Gaussian process does. It also says how far your finger is allowed to go.

(xev-gp-location-idea)=
## The idea

**ELI5: the lost phone.** You ask three friends where they last saw your phone. The one who sat beside you gets most of your trust, the one across the room a bit, and the one who was in another town none. Nobody has to tell you these weights. They follow from one thing that you know about phones: how far they usually travel in an evening. If it's a phone in a school, you'd trust the far friend a bit more.

That "how far" is the **lengthscale**. It turns distances into trust, and we'll learn it from the records.

:::{prf:algorithm} A Gaussian process under the location
:label: xev-gp-location-alg

**Input:** yearly maxima at many stations, and where the stations are.

1. Say what a map looks like before we have data ([Step 1](#xev-gp-location-step-1)).
2. Put it under the location of the GEV, and fit all of it together ([Step 2](#xev-gp-location-step-2)).
3. Ask the field about places without a gauge ([Step 3](#xev-gp-location-step-3)).
4. Check what the lengthscale does to the map ([Step 4](#xev-gp-location-step-4)).

**Output:** the location at every place, with a range.
:::

(xev-gp-location-model)=
## The model, piece by piece

(xev-gp-location-step-1)=
### Step 1: What maps look like

:::{prf:assumption} A smooth field, and an own part
:label: xev-gp-location-a1
:enumerator: A1

The logarithm of the location at place $s$ is a mean, a smooth field and a bit that no other place has:

$$
\log \mu(s) = m + f(s) + e(s)
$$

$$
f \sim \mathcal{GP}(0,\ k), \qquad e(s) \sim \mathcal{N}(0, \tau^2)
$$

:::

The kernel $k$ says how alike two places are that lie $d$ km apart. We take a Matérn-3/2:

$$
k(d) = a^2 \left(1 + \tfrac{\sqrt{3}\, d}{\ell}\right) e^{-\sqrt{3}\, d / \ell}
$$ (xev-gp-location-eq-kernel)

It has two dials. The size $a$ says how far the field goes up and down, and the lengthscale $\ell$ over which distance it does so. See what $\ell$ means:

::::{figure}
:label: fig-xev-gp-location-wiggles

:::{anywidget} figures/gp_location.mjs
:css: figures/start.css

{
  "figure": "wiggles",
  "alt": "A random smooth field over Iberia, in blue and orange. With a lengthscale of 200 kilometres it has a few large patches. With 20 kilometres it is fine grained, and with 2000 nearly one colour"
}
:::

A map before any data. Turn the lengthscale, and roll a few more.
::::

At 20 km it's a leopard. At 2,000 km all of Iberia has one colour. Neither looks like the map of dots above, so the dots must know something about $\ell$. Compare it with the Rossby radius when you map eddies: it's the scale of the thing, not of your network.

The own part $e$ is less pretty but just as important. In geostatistics it's called the **nugget**, after the lump of gold that you find at one spot and not a metre further. A gauge in a valley gets less rain than one on the slope next to it, and no smooth map can follow that.

Two practical points. We work with the logarithm, so a field of 0.1 means 10 % more rain, at a dry place and at a wet one. And distances go in a straight line through the Earth between points in space, in km. Up to 1,000 km that's the way along the ground to within 0.1 %, and it has the advantage that the kernel stays a valid one on a sphere.

(xev-gp-location-step-2)=
### Step 2: Put it under the GEV

Uses [Step 1](#xev-gp-location-step-1).

:::{prf:assumption} A GEV on top, and the rest is the same everywhere
:label: xev-gp-location-a2
:enumerator: A2

$$
y_{jn} \sim \text{GEV}(\mu(s_j),\ \rho\, \mu(s_j),\ \xi)
$$

The relative spread $\rho = \sigma/\mu$ and the shape $\xi$ are one number each for all of Iberia. Given the field, the stations are independent of each other.
:::

:::{prf:assumption} Priors for the dials
:label: xev-gp-location-a3
:enumerator: A3

- $\ell$ is around 150 km: 40 to 550 with a chance of 90 %
- $a$ is half-normal with size 1, and $\tau$ with size 0.5
- $m$, $\log \rho$ and $\xi$ have the priors of [12.1](#xev-one-by-one-a2)
:::

```{code-block} text
places s_j ──▶ kernel: size a, length ℓ
                  │
                  ▼
           smooth field f(s) ─────▶ the map
                  │  + own part e, + mean m
                  ▼
110           log μ_j        ρ, ξ (shared)
stations         └──────┬──────┘
                        ▼
20 to 76              y_jn
years each
```

A2 is a bold one. [12.2](#xev-pooling-coast) showed that the relative spread is larger near the Mediterranean, and we ignore it for now. One field at a time. [13.2](#xev-three-fields) gives the other two numbers their own maps.

In NumPyro the plate of chapter 12 loses its group and gets a `GPPrior` instead:

:::{dropdown} Code: a map from 40 stations

```python
import re

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_gp import GPPrior, gp_sample
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution

jax.config.update("jax_enable_x64", True)

# latitude, longitude and the wettest day of each whole year since 1986 at 40 of the 110 stations, mm. Source: AEMET
RECORDS = """
A Coruña 43.37 -8.42: 28 53 43 67 53 41 30 65 55 42 42 36 39 133 44 49 35 96 40 42 64 38 38 29 41 42 37 62 51 32 95 53
48 50 57 43 68 A Gudiña 42.03 -7.18: 68 67 57 50 75 67 120 43 77 79 73 61 36 52 62 53 125 45 48 88 81 58 Albacete
38.95 -1.86: 60 27 48 37 31 25 52 53 43 24 147 39 33 28 21 24 58 30 38 30 22 24 104 28 70 20 60 57 47 33 20 41 61 64
35 44 43 34 74 27 Alicante airport 38.28 -0.57: 62 56 52 65 30 26 45 41 24 24 48 78 41 44 50 44 24 38 19 24 45 23 59
25 34 19 24 17 53 44 76 62 153 44 68 132 57 28 69 Almagro 38.95 -3.74: 26 24 35 47 42 28 37 31 47 52 36 28 27 24 26 19
35 52 26 34 38 30 Asturias airport 43.57 -6.04: 90 73 33 35 34 60 66 63 71 38 42 82 33 57 129 86 40 34 53 38 52 37 33
96 50 36 53 38 33 82 57 53 67 61 51 43 56 53 Barcelona 41.42 2.12: 56 144 59 39 44 93 68 90 115 74 73 61 88 75 36 61
120 47 31 69 95 74 56 73 57 82 66 40 100 47 66 115 97 101 76 32 43 34 60 49 Burgos 42.36 -3.62: 44 26 30 33 22 37 36
31 23 51 31 52 42 32 25 30 42 27 38 35 33 44 24 34 32 48 19 40 30 28 35 32 28 46 34 25 24 33 41 24 Cillorigo de
Liébana 43.18 -4.60: 52 62 58 71 61 56 47 47 48 37 56 57 38 65 42 57 136 60 58 60 63 69 44 30 43 64 45 57 Cuenca 40.07
-2.13: 33 35 45 21 27 32 37 16 20 52 33 41 21 46 33 25 50 38 29 24 37 46 26 29 68 28 42 29 31 26 29 98 33 39 32 51 44
40 52 22 Cáceres 39.47 -6.34: 36 55 44 46 53 33 26 29 50 45 56 128 32 38 42 49 35 31 50 49 60 56 31 34 47 37 53 44 40
36 31 43 55 39 40 56 52 64 39 36 Córdoba 37.85 -4.85: 60 48 86 35 66 54 49 34 37 58 154 38 43 43 80 42 39 44 91 52 109
61 77 65 30 60 45 56 39 37 33 26 50 58 39 31 37 50 67 Daroca 41.11 -1.41: 47 26 28 39 32 37 21 32 31 36 30 24 15 26 25
10 37 42 20 29 69 36 40 21 18 34 37 31 26 30 34 28 64 55 60 95 17 43 36 39 El Ejido 36.77 -2.81: 35 25 58 74 89 46 33
29 29 24 39 48 30 38 37 30 21 29 4 34 16 Hondarribia 43.36 -1.79: 63 72 50 71 67 133 78 62 87 74 124 98 55 70 63 38
185 40 79 73 104 74 65 87 115 68 76 99 84 97 66 86 54 92 90 98 125 86 119 60 Huelva 37.28 -6.91: 45 28 94 51 21 28 33
42 46 52 131 160 30 47 83 98 40 49 74 40 55 30 65 46 39 36 36 49 52 82 75 38 78 26 79 68 55 95 Huesca 42.08 -0.33: 55
57 48 39 46 35 51 55 88 46 57 40 34 29 45 41 38 24 63 38 25 42 61 29 64 34 44 37 49 59 68 72 39 41 27 28 38 42 Ibiza
38.88 1.38: 40 28 23 54 53 74 109 56 53 52 137 54 73 36 62 74 58 82 38 156 53 49 22 97 35 39 81 46 31 49 76 34 65 77
62 78 67 72 39 127 Jaén 37.78 -3.81: 30 36 40 53 21 76 20 81 46 28 52 29 42 27 30 29 27 35 69 52 60 43 38 53 54 32 36
47 37 42 48 29 23 34 43 54 33 La Bisbal d'Empordà 41.97 3.04: 52 57 71 87 68 177 52 80 76 49 50 67 74 90 105 108 36 64
65 71 64 47 82 78 118 110 103 49 75 41 40 47 León 42.59 -5.65: 42 98 32 33 40 27 33 56 22 37 34 34 22 24 31 36 26 32
33 25 31 26 47 36 25 30 20 37 53 40 23 37 28 39 53 19 26 39 29 32 Lorca 37.66 -1.69: 95 45 37 28 16 26 27 42 35 30 29
10 18 58 36 30 18 33 59 Lugo airport 43.11 -7.46: 50 66 38 42 37 38 60 53 63 54 44 50 46 73 47 44 38 35 54 26 46 45 74
68 34 68 49 48 38 64 47 51 32 53 63 Madrid airport 40.47 -3.56: 30 38 36 36 16 27 16 34 20 31 23 39 30 30 24 20 21 31
28 28 29 38 59 21 29 27 26 18 51 25 31 45 26 33 27 48 28 74 32 29 Menorca 39.85 4.22: 26 49 53 76 96 40 30 30 35 74 53
77 65 61 36 88 47 58 36 80 34 92 42 45 87 73 32 69 33 91 36 54 55 74 72 75 90 52 93 32 Málaga 36.67 -4.48: 63 73 39
140 37 57 37 33 97 64 66 83 92 41 78 54 69 85 102 37 92 46 109 79 133 36 79 60 42 53 75 29 58 60 71 56 47 31 73 64
Palma 39.56 2.74: 53 53 24 31 39 56 44 35 46 56 39 25 34 29 44 56 47 36 38 35 88 50 69 39 107 34 56 37 44 86 103 51 48
53 71 40 52 52 80 44 Peraleda del Zaucejo 38.48 -5.58: 44 48 51 23 40 40 37 49 51 25 29 30 23 33 36 23 36 24 32 117 39
Reus 41.15 1.16: 34 102 77 62 60 76 74 71 57 56 34 42 55 51 66 56 68 72 138 26 56 28 95 70 80 54 49 46 37 145 108 46
98 44 Rota 36.64 -6.33: 84 44 92 47 35 28 35 64 42 38 56 41 31 56 74 60 29 57 42 126 58 56 36 53 28 64 89 121 29 44 25
71 45 33 36 47 37 Sant Maurici 42.58 1.01: 132 95 78 52 68 65 47 37 64 49 37 59 60 94 56 87 107 70 Seville 37.42
-5.88: 42 48 52 69 50 47 33 34 35 80 54 109 35 38 33 48 70 61 42 42 67 106 41 47 36 43 63 34 63 38 72 35 30 53 24 48
28 Soria 41.77 -2.48: 28 28 40 17 42 40 28 60 35 69 23 50 23 48 40 28 34 38 23 28 26 25 36 33 27 22 34 40 34 32 33 38
63 48 35 19 39 38 39 Tarifa 36.01 -5.60: 40 83 94 73 42 72 82 41 61 37 36 58 67 50 27 100 98 57 62 56 Teruel 40.35
-1.12: 32 34 37 45 82 22 24 27 46 43 33 37 32 60 23 54 45 36 34 20 51 26 30 57 41 39 23 19 26 48 39 65 54 42 33 52 70
35 Valencia 39.48 -0.37: 98 52 56 134 38 78 66 60 56 33 42 19 62 25 165 127 129 52 94 38 178 113 119 51 47 50 72 43 48
130 77 136 34 93 48 172 74 23 97 Vigo 42.24 -8.62: 71 107 70 63 79 59 94 78 69 80 94 100 54 93 73 172 71 95 62 68 75
48 55 76 118 82 81 74 64 136 94 51 109 88 73 118 113 99 76 Vitoria 42.88 -2.73: 32 39 46 57 28 50 46 78 55 37 39 82 37
30 42 35 32 43 44 42 39 33 45 53 26 28 29 43 39 77 72 38 33 43 66 62 40 40 58 33 Zamora 41.52 -5.74: 44 23 29 27 22 22
24 31 28 37 38 51 21 31 26 26 37 44 20 22 50 41 25 24 21 20 31 40 34 22 36 29 24 25 29 40 25 31 54 37 Ávila 40.66
-4.68: 26 43 24 74 23 34 17 20 21 32 45 89 30 16 28 30 24 38 35 23 30 40 40 15 24 25 35 19 31 21 35 51 25 19 39 32 38
71 21 58
"""
found = re.findall(r"([^\d;]+?) ([\d.]+) ([-\d.]+): ([\d ]+)", RECORDS.replace("\n", " "))
names = [f[0].strip() for f in found]
lat, lon = np.array([[float(f[1]), float(f[2])] for f in found]).T
rows = [[float(v) for v in f[3].split()] for f in found]
longest = max(map(len, rows))
seen = np.array([[i < len(r) for i in range(longest)] for r in rows])
y = np.array([r + [np.mean(r)] * (longest - len(r)) for r in rows])  # (station, year), with fillers that don't count


def ball(lat, lon):
    """Places in space, km: a straight line between two stations is nearly the way along the ground."""
    a, b = np.radians(lat), np.radians(lon)
    return jnp.asarray(6371.0 * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1))


def network(X, y, seen):
    mean = numpyro.sample("mean", dist.Normal(3.8, 1.0))
    relative = numpyro.sample("relative", dist.Normal(-1.0, 0.5))  # log(σ/μ), the same everywhere
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))  # ξ, the same everywhere
    size = numpyro.sample("size", dist.HalfNormal(1.0))
    length = numpyro.sample("length", dist.LogNormal(5.0, 0.8))  # km
    own = numpyro.sample("own", dist.HalfNormal(0.5))
    kernel = kl.Matern(nu=1.5, lengthscale=length, variance=size**2) + kl.White(own**2)
    a = gp_sample("a", GPPrior(kernel, X, mean_fn=lambda X: jnp.full(len(X), mean)))  # log μ of each station
    law = GeneralizedExtremeValueDistribution(jnp.exp(a)[:, None], jnp.exp(a + relative)[:, None], shape)
    numpyro.factor("y", jnp.where(seen, law.log_prob(y), 0.0).sum())


X = ball(lat, lon)
start = dict(mean=3.7, relative=-1.1, shape=0.1, size=0.3, length=150.0, own=0.15)
start = {k: jnp.array(v) for k, v in start.items()} | {"a": jnp.log(0.85 * y.mean(1))}
kernel = NUTS(network, target_accept_prob=0.9, init_strategy=init_to_value(values=start))
run = MCMC(kernel, num_warmup=500, num_samples=500, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), X, y, seen)
draws = run.get_samples()
for k in ("size", "length", "own"):
    low, middle, high = np.quantile(draws[k], [0.05, 0.5, 0.95])
    print(f"{k}: {middle:.3g} ({low:.3g} to {high:.3g})")


# the map: for each draw, what the stations say about new places
def guess(key, d, Z):
    field = GPPrior(kl.Matern(nu=1.5, lengthscale=d["length"], variance=d["size"] ** 2), X)
    after = field.condition(d["a"] - d["mean"], d["own"] ** 2)
    middle, var = after.predict(Z)
    return d["mean"] + middle + jnp.sqrt(var) * jax.random.normal(key, middle.shape)


places = {"Utiel": (39.57, -1.21), "Lisbon": (38.72, -9.14), "Santiago": (42.88, -8.54)}
Z = ball(*np.array(list(places.values())).T)
kept = {k: draws[k] for k in ("a", "mean", "size", "length", "own")}
maps = jnp.exp(jax.vmap(guess, (0, 0, None))(jax.random.split(jax.random.PRNGKey(1), 2000), kept, Z))
for name, m in zip(places, maps.T):
    low, middle, high = np.quantile(m, [0.05, 0.5, 0.95])
    print(f"{name}: location {middle:.0f} mm ({low:.0f} to {high:.0f})")
```

With 40 stations and only the years from 1986, the lengthscale is less well known than with all 110. Look at Lisbon: there are no Portuguese stations, and the range says so.
:::

With all 110 stations NUTS needs about 25 seconds, with no divergent steps. Here is what it finds, and what the bell curves say that we'll use for the map in a moment:

| | NUTS | Bell curves |
|---|--:|--:|
| lengthscale $\ell$ | 204 km (122 to 424) | 202 km (121 to 405) |
| size $a$ | 0.32 (0.23 to 0.59) | 0.32 (0.22 to 0.57) |
| own part $\tau$ | 0.18 (0.15 to 0.21) | 0.18 (0.15 to 0.22) |
| relative spread $\rho$ | 0.34 | 0.33 |
| shape $\xi$ | 0.10 (0.08 to 0.12) | 0.11 (0.09 to 0.12) |

So the smooth map goes up and down by about 40 %, over about 200 km. And each place is off by another 20 % for its own reasons.

**What are the bell curves?** For the many fits of the tests I use a shortcut. Each station's record says something about its own three numbers, and that something is nearly a Gaussian. So we boil each record down once, and from then on the whole model is Gaussian and can be solved with linear algebra. That's quick enough to fit it hundreds of times, and it gives nearly the same answer here: the relative spread comes out 4 % lower, which is small next to the rest. [13.6](#xev-many-places) opens this up.

(xev-gp-location-step-3)=
### Step 3: Ask about a place

Uses [Step 2](#xev-gp-location-step-2).

For one setting of the dials, the guess at a new place is a weighted sum of what the stations say:

$$
\log \hat\mu(s) = m + \sum_{j} w_j(s)\, (z_j - m)
$$

$$
\mathbf{w}(s) = (\mathbf{K} + \mathbf{D})^{-1}\, \mathbf{k}(s)
$$ (xev-gp-location-eq-weights)

Here $z_j$ is the log-location of station $j$ on its own, $\mathbf{k}(s)$ says how alike the place is to each station, $\mathbf{K}$ how alike the stations are to each other, and $\mathbf{D}$ holds the own parts and the noise of the records. Geologists call this [kriging](#gp-matheron), and oceanographers optimal interpolation. Same formula.

::::{figure}
:label: fig-xev-gp-location-weights

:::{anywidget} figures/gp_location.mjs
:css: figures/start.css

{
  "figure": "weights",
  "alt": "Map with the 110 stations as dots whose size is their weight in the guess for a place inland of Valencia. Valencia and Albacete have about a quarter each, then Cuenca. Far stations have tiny or slightly negative weights, with a dashed edge"
}
:::

Tap anywhere on the map. The ring is your place, and the dots are the stations that answer.
::::

Two things to try. Turn the lengthscale down to 20 km: now the place has no friends, all 110 stations count about the same, and the guess is the mean of the network. (That's the group of 12.2. The mean $m$ isn't known either. The figure learns it from the stations too, and that's where the small equal weights come from.) And ask about a place next to a cluster, near Alicante or Barcelona. The stations of a cluster share their weight, because they say the same thing twice. Nobody programmed that. It's what the inverse in {eq}`xev-gp-location-eq-weights` does, and it's why a map from a GP is better than weights that only look at distances.

Now all places at once, with the dials drawn from what the records say about them:

::::{figure}
:label: fig-xev-gp-location-field

:::{anywidget} figures/gp_location.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "Map of the location of the wettest day of the year over Iberia: 67 millimetres in Galicia, about 27 on the northern plateau, and a second wet corner in Catalonia. The other button shows how unsure it is: least in Spain and most in Portugal, far from every station"
}
:::

The map, and then how unsure it is. Tap a place for its numbers.
::::

| Place | Smooth field | A gauge put there |
|---|--:|--:|
| Madrid | 31 mm (27 to 36) | 31 mm (22 to 44) |
| Vigo | 64 mm (55 to 74) | 64 mm (46 to 92) |
| Utiel | 40 mm (33 to 48) | 40 mm (27 to 58) |
| Lisbon | 43 mm (27 to 71) | 43 mm (26 to 78) |

There are two ranges, and they answer two questions. The first is about the smooth map. The second is about a gauge that you put there tomorrow, and it includes the own part. Mixing them up is a classic, and it matters: at a typical place the upper end of the range is 1.5 times the lower one for the map and 2.1 times for a gauge. Use the first if you study the climate of a region, and the second if you build a bridge.

Portugal is the honest part. All stations are in Spain, so the map gets wider the further west you go. In the middle of the unsure region the factor is above 2 even for the smooth map. An interpolation without an error map would have painted Lisbon in the same firm colour as Madrid.

**More years or more stations?** At a typical station the record alone pins the location down to about 5 % (one standard deviation). The own part is 18 %. So the noise in the map doesn't come from short records. Another 50 years at the same stations would hardly change it, and 50 more stations would.

(xev-gp-location-step-4)=
### Step 4: How long is the lengthscale?

Uses [Step 3](#xev-gp-location-step-3).

Fix $\ell$ by hand, fit everything else, and ask two judges. The first is how well the model explains the 110 stations. The second is how well it guesses the years at the 596 test gauges:

::::{figure}
:label: fig-xev-gp-location-lengths

:::{anywidget} figures/gp_location.mjs
:css: figures/start.css

{
  "figure": "lengths",
  "alt": "Two curves against the lengthscale. How well it explains the 110 stations rises by 20 nats from 20 to 200 kilometres and then falls slowly by 6 to 2000. How well it guesses the unseen gauges is best near 63 kilometres and 2 nats in 100 years lower at 200. Below, the map for the lengthscale that is picked"
}
:::

Drag along the curves, and watch the map below.
::::

The left side is steep: a field with 20 km is 20 nats worse. The right side is a gentle slope, and you lose only 6 nats on the way to 2,000 km. Look at what happens to the size there: it grows from 0.32 to 1.7. A long, tall wave looks the same as a short, low one if you only see the part over Iberia. So the two dials trade against each other, and **you shouldn't read much into either of them alone**. The map hardly changes from 150 to 600 km.

And the two judges don't agree. The gauges like a lengthscale around 60 km, by 2 nats in 100 years. I find that interesting. The model has one field with one lengthscale, but the rain has several: Galicia against the plateau is hundreds of km, and a mountain range is 30. One lengthscale has to serve both, and the two tests weigh them differently. I can't say for sure why. (It's not the distance: the gauges stand 33 km from the nearest teacher, and the teachers 32 km from each other.) It's a hint that something with a short scale is missing.

(xev-gp-location-test)=
## Does it hold?

### Gauges that nobody has seen

The exam: 7,081 years at 596 gauges. We compare the field with two simple rivals:

- **a group without a map**: every new place is a member of the group of all stations, as in [12.2](#xev-pooling), here with one relative spread and one shape
- **the nearest station**: copy all three numbers from it

::::{figure}
:label: fig-xev-gp-location-tests

:::{anywidget} figures/gp_location.mjs
:css: figures/start.css

{
  "figure": "tests",
  "alt": "Bars of how far the field and the nearest station are ahead of a group without a map, in nats per 100 years. By distance to the nearest station: under 15 kilometres 21 and 26, 15 to 30 13 and 8, 30 to 45 14 and 11, and over 45 1 and minus 11"
}
:::

Further right is better. Zero is the group without a map.
::::

Over all gauges the field is 13 nats in 100 years ahead of the group. The nearest station is 9 ahead, so the field beats it by 4. But look at the parts:

- **Under 15 km the nearest station wins.** Part of it is that it brings its own relative spread, and the field has only one for all of Iberia. That's a point for 13.2, but it closes only a third of the gap. The rest is probably rain patterns that are shorter than the 200 km of the field, and the model books those as own parts that nobody shares.
- **Between 15 and 45 km the field wins.** That's what a map is for.
- **Beyond 45 km nobody knows much.** The nearest station is now worse than no map at all, because it's sure of itself and wrong. The field knows that it's far away, and falls back to the mean. It's still not better than the group there.

### The heights are too low

A good score isn't enough. Each fit gives every year a height that it should pass with a chance of 1 in 10, and one for 1 in 100:

| | pass the 1-in-10 height | pass the 1-in-100 height |
|---|--:|--:|
| the right answer | 10 % | 1 % |
| the field, at the 110 stations, each left out | 9.8 % | 1.2 % |
| the field, at the 596 gauges | 13.0 % | 2.0 % |
| the group without a map, at the gauges | 10.7 % | 1.2 % |

At its own stations, left out one tenth at a time, the field is spot on. At the gauges too many years pass the heights. So the exam found something that leaving out our own stations did not. **The test gauges stand in other places than the teachers.** Half of the teachers are below 270 m, many of them at airports and in cities. Half of the gauges are above 470 m. (They're also younger: the record of a typical gauge is centred on 2017, that of a station on 1991.) Which gauges are it?

::::{figure}
:label: fig-xev-gp-location-wrong

:::{anywidget} figures/gp_location.mjs
:css: figures/start.css

{
  "figure": "wrong",
  "alt": "Each test gauge as a dot: its height above the sea, and the mean chance of a wetter day, which is 0.5 if the field is right. The mean of the gauges is close to 0.5 up to 900 metres and falls to 0.33 at 1500 metres. The lowest dots are Puerto del Pico, Garganta la Olla and Piornal"
}
:::

A dot low down is a gauge that is wetter than the field thinks. Point at the lowest ones.
::::

The names tell most of the story. Puerto del Pico, Piornal and La Covatilla are in the mountains west of Madrid, and Grazalema is the first wall that the Atlantic air hits in the south. The middle of the wettest days at Puerto del Pico is 169 mm. The field, which hardly has a teacher that high, expected about a fifth of that. Above 900 m, 18 % of the years pass their 1-in-10 height and 4 % their 1-in-100 height. Not all of the worst gauges are high, though. Garganta la Olla and Madrigal de la Vera lie at the foot of the same mountains. So it's the terrain around a gauge, and not only its own height. Below 900 m it's still 12 % instead of 10.

No lengthscale can fix this. A smooth map between stations in the valleys doesn't know that there's a mountain in the middle. We have to tell it, and [13.3](#xev-space-covariates) does.

### Made-up networks, with and without shared storms

A2 says that the stations are independent once we know the field. They aren't: one storm hits many of them. In our records good and bad years agree with a rank correlation of 0.44 for stations closer than 30 km. Does that break the map? I made 20 networks with a field that I know and the gaps of the real records, and fitted each. Then I did it again with storms that are shared as in the real records:

| | 90 % range holds the true field | typical error of the map |
|---|--:|--:|
| each station has its own storms | 89 % | 13 % |
| neighbours share them, as in Spain | 89 % | 13 % |

The map doesn't care. A shared storm moves the locations of a few neighbours by a small amount in the same direction, and with 50 years per station that's little next to the own parts. So for *this* map the simple model is fine. For the chance that two towns are flooded on the same day it's hopeless, and that's [chapter 14](#xev-ch14).

(xev-gp-location-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-gp-location-a1), one smooth field | mountains, a coast, a rain shadow | unseen gauges that are wrong in the same way at the same height | give it the height first ([13.3](#xev-space-covariates)) |
| [A1](#xev-gp-location-a1), one lengthscale | large and small patterns in one map | the evidence and the unseen gauges want different ones | two fields, or covariates for the small one |
| [A2](#xev-gp-location-a2), one relative spread and shape | the Mediterranean | 18 % of the years pass their 1-in-10 height there | maps for them, too ([13.2](#xev-three-fields)) |
| [A2](#xev-gp-location-a2), independent stations | any question about several places at once | nothing, on the map of the location | [chapter 14](#xev-ch14) |
| [A3](#xev-gp-location-a3), priors of the dials | few stations | the lengthscale does what the prior says | say so, or borrow it from a denser region |

(xev-gp-location-which)=
## Which one to use

| You have | Take |
|---|---|
| a station within 15 km with a long record | that station |
| a network, and questions in between | this map |
| the same, in the mountains | not this map. See [13.3](#xev-space-covariates) |
| a place outside the network | the map, and believe its range. It's wide for a reason |
| only a list of stations without places | [a group](#xev-pooling) |

People have done this for a while. Cooley and others mapped the extreme rain of Colorado with a Gaussian process under a law for the tail [@cooley2007], and there's a good review of the family [@davison2012]. What they call the *latent process* is our field.

If you remember one thing: **a map needs an own part, an error map and an exam at places that differ from your stations.** The first makes the range honest, the second shows where you're guessing, and the third finds what the first two can't.

Next, the other two numbers want their own maps, and it isn't clear that the data can pay for them. That's [13.2](#xev-three-fields).

(xev-gp-location-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $s_j$ | a place, and that of station $j$ | $\mathbb{R}^3$ | km |
| $y_{jn}$ | wettest day of year $n$ at station $j$ | $\mathbb{R}_{>0}$ | mm |
| $\mu(s)$ | location of the GEV at a place | $\mathbb{R}_{>0}$ | mm |
| $m$ | mean of the log-location | $\mathbb{R}$ | — |
| $f(s)$, $e(s)$ | smooth field and own part | $\mathbb{R}$ | — |
| $k$, $a$, $\ell$ | kernel, its size and its lengthscale | $\mathbb{R}_{>0}$ | —, —, km |
| $d$ | distance between two places | $\mathbb{R}_{\geq 0}$ | km |
| $\tau$ | size of the own part (nugget) | $\mathbb{R}_{>0}$ | — |
| $\rho$, $\xi$ | relative spread $\sigma/\mu$ and shape | $\mathbb{R}_{>0}$, $\mathbb{R}$ | — |
| $\mathbf{w}(s)$ | weights of the stations in a guess | $\mathbb{R}^{110}$ | — |
| $\mathbf{K}$, $\mathbf{k}(s)$ | kernel between stations, and to a place | $\mathbb{R}^{110 \times 110}$, $\mathbb{R}^{110}$ | — |
| $\mathbf{D}$ | own parts and noise of the records, on the diagonal | $\mathbb{R}^{110 \times 110}$ | — |
| $z_j$ | log-location of station $j$ from its own record | $\mathbb{R}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-spatial-fields/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-spatial-fields). Source of the records: AEMET, the monthly extremes of its stations.
