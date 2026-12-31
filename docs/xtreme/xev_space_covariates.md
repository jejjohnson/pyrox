---
title: "13.3 · Covariates in space: height, coast, land"
subtitle: "Extremes and events · Spatial GPs on the parameters"
short_title: "13.3 Covariates in space"
description: "How hot is the hottest day of the summer on a mountain that has no station? A smooth map says 31 °C at 3,100 m, because the stations around it are in valleys. We tell the Gaussian process how high each place is, and it says 12. Then the leftovers tell us what to add next: the sea and the shape of the valley, but not the forest or the towns."
label: "xev-space-covariates"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "Gaussian process", "covariates", "mean function", "elevation", "lapse rate", "distance to the coast", "land cover", "regression kriging", "external drift", "extreme heat", "Alps", "GHCN-Daily", "pyrox-gp", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
---

+++ {"part": "abstract"}

A Gaussian process knows only one thing about a place: how far it is from the others. In the mountains that's not enough, because 10 km to the side can be 2 km up. We map the hottest day of the summer in the Alps from 121 stations. Without the height, the typical error at a new station is 4.4 °C, and 11.6 above 1,000 m. With one more number per place, its height, it's 1.1 and 0.9 °C. The slope comes out at −7.9 °C per km (−8.1 to −7.7). Then we read the leftovers. Nice is too cool and Embrun, deep in its valley, too hot. The distance to the sea and the depth of the valley take the error to 0.9 °C. Forest and towns add nothing that these stations could show. And even a map that has only seen stations below 1,000 m is typically off by only 2 °C on the peaks, if it knows the height.

+++

(xev-space-covariates-problem)=
## The problem

The maps of rain in [13.1](#xev-gp-location-test) and [13.2](#xev-three-fields) failed in the same place: above 900 m. Their stations stand in towns and at airports, and between two valleys the field draws a straight and very wrong line over the mountain.

No lengthscale helps. A field that could follow the terrain would have to change within a few km, and the stations are 30 km apart. It would forget everything between them.

You've met this at a shelf break. If you interpolate bottom temperature between CTD stations by distance alone, you smear the warm shelf into the cold deep sea. But you *have* a map of the depth, for every pixel. So you interpolate the temperature after taking the depth out. Same here: nobody has measured the hottest day on every mountain, but satellites and planes have measured every mountain.

**What do we have to tell the map about the land, and how do we find out?**

### Running example: The hottest day of the summer in the Alps

Rain is a hard case for this, so we take an easier one and come back to rain in [13.4](#xev-level-maps). For heat the effect of the height is large and simple. We use 121 stations between 43.5 and 48.5° N and 5 and 16.6° E, from GHCN-Daily, with 15 to 35 whole summers between 1991 and 2025. That's 3,675 hottest days (June to September). The lowest station is at 2 m, and the highest is Sonnblick in Austria at 3,106 m. Only 13 are above 1,000 m, but more than a quarter of the map is.

Turn the slope until what's left is as small as possible:

::::{figure}
:label: fig-xev-space-covariates-height

:::{anywidget} figures/space_covariates.mjs
:css: figures/start.css

{
  "figure": "height",
  "alt": "The location of the hottest day at 121 stations against their height: from 36 °C at sea level to 13 °C at 3,106 metres, nearly on a line. Below, a map of the Alps with what the line leaves over at each station. With no slope a typical leftover is 4.3 degrees, and with minus 7.2 per kilometre it is about 1"
}
:::

Slide to the left. The map below shows the leftovers. Point at a dot in the upper plot for its name.
::::

(xev-space-covariates-idea)=
## The idea

**ELI5: guessing somebody's shoe size.** You want to guess the shoe size of a new kid in class. You could ask the kids in the next seats, but that's a bad idea, because who sits next to whom has little to do with feet. Better look how tall the kid is. Tall kids have large feet, and that gets you most of the way. Only *then* ask the others: "is there anything else about this corner of the room?" Maybe it's the corner of the basketball team.

First what you can see about the place, then the neighbours for what's left over. In geostatistics it's called kriging with external drift, or regression kriging. For a Gaussian process it's just a [mean function](#gp-mean).

:::{prf:algorithm} A map that knows the land
:label: xev-space-covariates-alg

**Input:** yearly maxima at stations, and maps of the land that cover every place.

1. Put the height into the mean of the field, and learn its slope together with the field ([Step 1](#xev-space-covariates-step-1)).
2. Draw the map with the height of every cell ([Step 2](#xev-space-covariates-step-2)).
3. Look at the stations that are still wrong, and add what they have in common ([Step 3](#xev-space-covariates-step-3)).

**Output:** a map with the detail of the land and the ranges of the records.
:::

(xev-space-covariates-model)=
## The model, piece by piece

(xev-space-covariates-step-1)=
### Step 1: Height goes into the mean

:::{prf:assumption} A straight line in the height, plus a field
:label: xev-space-covariates-a1
:enumerator: A1

$$
\mu(s) = \beta_0 + \beta_1\, h(s) + f(s) + e(s)
$$

$$
f \sim \mathcal{GP}(0,\ k), \qquad e(s) \sim \mathcal{N}(0, \tau^2)
$$

$$
\beta_0 \sim \mathcal{N}(35, 10^2), \quad \beta_1 \sim \mathcal{N}(0, 10^2)
$$

Here $h(s)$ is the height in km. The slope is the same everywhere.
:::

:::{prf:assumption} A GEV on top, with maps for scale and shape
:label: xev-space-covariates-a2
:enumerator: A2

$$
y_{jn} \sim \text{GEV}\!\left(\mu(s_j),\ \sigma(s_j),\ \xi(s_j)\right)
$$

$\log \sigma$ and $\xi$ have fields too, as in [13.2](#xev-three-fields-a1), but no height. One law for 1991 to 2025.
:::

For heat we leave the location in °C and don't take logarithms: 0 °C isn't "nothing". The climate warmed during these 35 years, and A2 ignores it. Most stations saw about the same years, so for them it does little harm. But a few records stop around 2006 and a few others start around 2008, and between those two groups the warming alone makes about 1 °C. [13.5](#xev-space-time) puts it in.

The slope and the field are learned **together**, and that matters. If you first fit a line and then put a field on the leftovers, the line doesn't know that ten stations in one valley are not ten opinions.

In the algebra, not much happens. A straight line with a Gaussian slope is itself a Gaussian process, so it's one more term in the kernel:

$$
k_{\text{all}}(s, s') = b_0^2 + b_1^2\, h(s)\, h(s') + k(s, s')
$$ (xev-space-covariates-eq-kernel)

with $b_0$ and $b_1$ the spreads of the priors of the coefficients.

:::{dropdown} Code: how hot does it get on the Aiguille du Midi?

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_gp import GPPrior

jax.config.update("jax_enable_x64", True)

# 121 stations: latitude, longitude, height in m, and the location of the hottest day of the summer with its error, °C
# (from a GEV for each station, 1991 to 2025). Source of the records: GHCN-Daily
STATIONS = """
48.05 14.13 383 33.6 0.3 / 48.23 16.35 199 34.6 0.4 / 47.80 13.00 437 33.3 0.3 / 47.27 11.40 577 34.6 0.3 / 47.05
12.95 3106 12.6 0.3 / 47.08 15.45 366 33.3 0.3 / 47.82 13.72 1620 24.6 0.4 / 48.18 15.62 273 34.8 0.4 / 45.73 5.08 235
35.3 0.4 / 47.27 5.09 219 34.4 0.4 / 44.57 6.50 871 33.6 0.3 / 43.65 7.21 2 32.9 0.4 / 47.61 7.51 263 35.0 0.4 / 47.42
10.99 2964 14.9 0.2 / 48.17 11.50 515 33.7 0.4 / 47.80 11.01 977 29.1 0.3 / 48.43 10.94 461 32.8 0.3 / 47.68 9.19 443
33.8 0.3 / 47.72 10.34 705 31.9 0.3 / 47.88 8.00 1490 23.7 0.3 / 48.45 8.41 797 30.5 0.3 / 48.37 7.83 155 34.6 0.4 /
47.40 10.28 806 31.2 0.3 / 47.70 12.01 1832 22.8 0.4 / 48.10 11.99 592 31.9 0.3 / 48.20 8.11 440 33.6 0.4 / 48.14 7.84
201 34.5 0.3 / 48.48 12.73 472 32.7 0.3 / 48.41 11.31 510 32.7 0.4 / 48.02 7.84 236 34.8 0.3 / 48.02 12.29 515 32.2
0.3 / 47.92 8.65 672 33.2 0.4 / 48.43 7.99 176 34.5 0.4 / 48.38 8.98 522 33.2 0.3 / 47.88 11.37 672 31.3 0.3 / 47.88
11.70 685 31.9 0.3 / 47.87 10.60 716 31.1 0.4 / 48.09 10.86 585 32.1 0.5 / 47.81 7.64 273 34.3 0.4 / 47.67 11.08 740
31.3 0.3 / 47.98 10.14 615 31.9 0.3 / 47.48 11.27 981 31.0 0.3 / 48.28 12.50 405 33.2 0.3 / 48.39 9.48 750 30.8 0.3 /
48.31 10.38 495 33.0 0.3 / 47.62 12.17 518 32.6 0.4 / 48.24 11.55 484 32.1 0.6 / 47.64 10.39 872 30.7 0.3 / 47.94 9.29
630 31.6 0.3 / 47.81 9.62 440 33.4 0.3 / 47.72 12.88 470 32.9 0.4 / 47.56 7.79 287 35.0 0.4 / 48.15 9.46 533 33.1 0.4
/ 47.88 12.13 444 32.9 0.3 / 48.18 8.64 588 32.8 0.4 / 48.07 9.20 580 32.6 0.3 / 47.58 9.74 507 32.3 0.3 / 48.27 13.03
360 33.2 0.3 / 48.03 12.54 559 32.7 0.3 / 48.38 9.95 567 31.5 0.4 / 48.05 8.46 720 31.9 0.3 / 47.88 11.16 550 33.7 0.4
/ 48.30 8.24 291 34.3 0.3 / 47.68 8.38 398 34.1 0.4 / 47.68 12.47 685 32.4 0.4 / 47.69 9.44 459 33.1 0.4 / 47.77 8.82
445 34.1 0.4 / 48.21 11.20 530 33.0 0.4 / 47.84 12.66 721 31.4 0.3 / 48.22 8.98 759 31.4 0.4 / 47.80 10.03 672 31.6
0.3 / 47.77 12.91 458 33.4 0.4 / 48.01 11.55 604 33.2 0.4 / 47.96 8.00 445 32.6 0.4 / 47.89 12.54 551 32.4 0.3 / 48.11
8.76 973 29.7 0.4 / 48.40 11.70 477 32.4 0.4 / 48.37 11.80 444 32.6 0.3 / 47.48 11.06 719 32.0 0.4 / 45.82 15.98 157
34.7 0.4 / 44.55 15.37 564 33.4 0.4 / 45.33 14.45 120 35.6 0.4 / 43.52 16.43 122 35.8 0.3 / 44.82 14.98 1594 24.3 0.4
/ 44.04 16.21 255 38.1 0.4 / 46.28 16.36 167 33.6 0.4 / 44.13 15.21 5 33.9 0.3 / 45.20 15.27 326 33.5 0.4 / 45.38
10.87 68 35.9 0.5 / 44.20 10.70 2165 20.1 0.4 / 46.15 11.03 2125 20.2 0.4 / 45.47 9.19 150 35.1 0.6 / 46.75 10.53 1461
27.4 0.5 / 43.68 10.39 2 35.6 0.5 / 46.38 13.85 2514 17.0 0.3 / 45.60 15.20 157 34.7 0.4 / 45.60 14.90 467 33.4 0.4 /
46.40 14.20 515 31.8 0.4 / 46.10 14.39 680 30.5 0.4 / 46.00 13.90 1067 27.8 0.4 / 45.80 14.50 722 31.5 0.4 / 45.80
14.20 533 32.5 0.4 / 46.80 16.30 308 32.4 0.5 / 45.90 13.60 55 35.5 0.4 / 45.80 15.20 220 34.1 0.4 / 46.50 15.10 444
31.9 0.4 / 46.20 14.50 364 32.9 0.4 / 46.50 15.70 264 33.5 0.4 / 45.50 13.60 2 34.7 0.3 / 46.10 15.30 943 28.5 0.5 /
46.70 16.20 188 33.7 0.4 / 46.50 13.70 864 31.0 0.3 / 46.07 14.52 299 34.5 0.4 / 47.53 7.58 316 33.9 0.3 / 47.25 9.35
2502 17.5 0.2 / 47.38 8.57 555 32.2 0.3 / 45.87 7.17 2472 18.6 0.3 / 46.25 6.13 420 33.8 0.4 / 46.00 8.97 273 32.0 0.3
/ 46.22 7.33 482 34.4 0.4 / 46.82 6.95 490 32.6 0.4
"""
rows = np.array([[float(v) for v in r.split()] for r in STATIONS.replace("\n", " ").split("/")])
lat, lon, height, location, error = rows.T
height = height / 1000  # km


def ball(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return jnp.asarray(6371.0 * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1))


def field(d, X):
    """The Gaussian process of what the height leaves over, without the own part."""
    return GPPrior(kl.Matern(nu=1.5, lengthscale=d["length"], variance=d["size"] ** 2), X)


def alps(X, height, location, error, know_height=True):
    d = dict(
        base=numpyro.sample("base", dist.Normal(35, 10)),  # °C at sea level
        slope=numpyro.sample("slope", dist.Normal(0, 10)) if know_height else 0.0,  # °C per km
        size=numpyro.sample("size", dist.HalfNormal(5)),
        length=numpyro.sample("length", dist.LogNormal(5.0, 0.8)),  # km
        own=numpyro.sample("own", dist.HalfNormal(2.5)),
    )
    left_over = location - d["base"] - d["slope"] * height
    numpyro.factor("stations", field(d, X).log_marginal(left_over, d["own"] ** 2 + error**2))


def ask(d, Z, z_height):
    """The middle of the location at new places."""
    slope = d.get("slope", 0.0)
    after = field(d, X).condition(location - d["base"] - slope * height, d["own"] ** 2 + error**2)
    return d["base"] + slope * z_height + after.predict_mean(Z)


X = ball(lat, lon)
places = {"Chamonix": (45.92, 6.87, 1.035), "Aiguille du Midi": (45.88, 6.89, 3.842), "Zermatt": (46.02, 7.75, 1.608)}
Z, tall = ball(*np.array(list(places.values())).T[:2]), jnp.array([p[2] for p in places.values()])
for know in (False, True):
    run = MCMC(NUTS(alps), num_warmup=400, num_samples=400, num_chains=2, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), X, height, location, error, know)
    draws = run.get_samples()
    told = jax.vmap(ask, (0, None, None))(draws, Z, tall)
    print("with the height" if know else "without the height")
    if know:
        low, middle, high = np.quantile(draws["slope"], [0.05, 0.5, 0.95])
        print(f"  {middle:.1f} °C per km ({low:.1f} to {high:.1f})")
    print(f"  what the field has to explain: {np.median(draws['size']):.1f} °C, own part {np.median(draws['own']):.1f} °C")
    for name, t in zip(places, told.T):
        print(f"  {name}: {np.median(t):.0f} °C")
```

The same field twice, without and with the height. To keep it short, the GEV of each station is already boiled down to its location and an error. Without the height, the valley town of Chamonix, the peak 2,800 m above it and Zermatt all get 31 °C. With it they get 30, 8 and 25.
:::

Here is what the full fit says:

| | Without the height | With the height |
|---|--:|--:|
| slope | — | −7.9 °C per km (−8.1 to −7.7) |
| size of the field | 2.5 °C (0.6 to 5.2) | 1.7 °C (1.2 to 2.9) |
| own part of a place | 4.0 °C (3.5 to 4.5) | 0.3 °C (0.1 to 0.4) |
| evidence, nats | 0 | +190.9 |

Read the third row. Without the height, the model says that each place is off by 4 °C for reasons of its own, and it gives up on the map. With the height that falls to 0.3 °C. **An own part that large is a cry for help: something about the place is missing.**

And is −7.9 °C per km a sensible number? Dry air that rises cools by 9.8 °C per km, and air in which clouds form by about 4 to 7. The mean over a year in the mountains is often taken as 6.5. The hottest day of the summer is dry and sunny, with a well-mixed air column, so something between 6.5 and 9.8 is what you'd expect. Nobody told the model.

:::{dropdown} Code: or the height as a third direction

There's another way to use the height. Leave the mean alone, and make the height a third direction of the kernel, with a length of its own. So "near" means near on the map *and* at a similar height. (It's called ARD, for *automatic relevance determination*.) It goes on from the block above:

```python
from scipy.optimize import minimize

deg = np.pi / 180 * 6371.0  # km
place = np.column_stack([(lon - 10) * deg * np.cos(np.radians(46.5)), (lat - 46.5) * deg, height])  # km east, north, up
spread = place.std(0)  # so that a length of 1 means the same in each direction
centred = jnp.asarray(location - location.mean())


def loss(v):
    """Minus the evidence. A length of its own for east, north and up."""
    lengths, size, own = jnp.exp(v[:3]), jnp.exp(v[3]), jnp.exp(v[4])
    field = GPPrior(kl.Matern(nu=1.5, variance=size**2), jnp.asarray(place / spread) / lengths)
    return -field.log_marginal(centred, own**2 + error**2)


f = jax.jit(jax.value_and_grad(loss))
found = minimize(lambda v: [np.asarray(o) for o in f(v)], np.log([1.0, 1.0, 3.0, 5.0, 0.5]), jac=True)
east, north, up, size, own = np.exp(found.x)
print(f"lengths in spreads of the stations: east {east:.0f}, north {north:.1f}, up {up:.1f}; own part {own:.1f} °C")
print(f"in km: north {north * spread[1]:.0f}, up {up * spread[2]:.1f}")
```

The lengths are in spreads of the stations: 6.2 upwards, 7.7 to the north and 28 to the east. **The shorter one counts more, and one that's far longer than your network says "I see no change this way".** So the height counts most, and east and west hardly at all. That's handy if you've ten features and no idea. But divide each feature by its spread first, as the code does. In km the two lengths are 3.6 upwards and 1,065 to the north, and you can't compare those: they mostly say that mountains are lower than countries are wide.

If the directions aren't the ones on your map, for example because a mountain range runs from the southwest to the northeast, `kl.LinearTransform` takes a full matrix and turns the axes as well.

I still prefer the height in the mean. A slope of −7.9 °C per km goes on above the highest station. A kernel with a length goes back to the average there, like [the GP in time](#xev-gp-trend-step-4) after its last year. To compare the two at stations that are left out you don't have to fit again: the [leave-one-out scores](#gp-evidence) come from the same factor.
:::

(xev-space-covariates-step-2)=
### Step 2: Draw the map

Uses [Step 1](#xev-space-covariates-step-1).

At a new cell we need its height, and we have it for all 3,404 cells, from a terrain model with pixels of about 200 m:

::::{figure}
:label: fig-xev-space-covariates-alps

:::{anywidget} figures/space_covariates.mjs
:css: figures/start.css

{
  "figure": "alps",
  "alt": "Three maps of the Alps. Without the height the hottest day is 29 to 34 °C everywhere, and the mountains can't be seen. With the height the whole arc of the Alps appears in blue, down to 11 °C, and the Po valley is at 35. The third map shows what the field adds after the height: smooth patches between minus 3 and plus 4 °C"
}
:::

The same 121 stations, two maps. The third button shows what's left for the field. Tap a cell.
::::

The first map isn't stupid. It does what we asked for: near stations count more. But it doesn't know that the Alps exist. In the second one you see every large valley, though there's no station in most of them. All of this detail comes from the terrain, and only one number, the slope, was learned from the weather. The field in the third map is what the slope can't explain, and it's smooth, as a field should be.

Now cut through it from south to north:

::::{figure}
:label: fig-xev-space-covariates-section

:::{anywidget} figures/space_covariates.mjs
:css: figures/start.css

{
  "figure": "section",
  "alt": "A cut along 8 degrees east from 43.9 to 48.5 north. Without the height a flat line near 31 °C. With it, 35 °C over the Po valley, a drop to 12 °C over the Bernese Alps at 46.5 north, and 33 north of them. Below, the height of the land with its peak above 3,000 metres"
}
:::

Move the cut to the east and to the west, and point at a place.
::::

Look at the ranges, too. At the Bernese Alps the first map says 31 °C, 28 to 34. It isn't only wrong, it's *sure*. (The smooth field is. A single place could be off by 4 °C more, says the own part, but not by 19.) A model can't warn you about something it has never heard of.

(xev-space-covariates-step-3)=
### Step 3: Read the leftovers

Uses [Step 2](#xev-space-covariates-step-2).

We leave out a tenth of the stations, ask the others about them, and repeat for all tenths:

::::{figure}
:label: fig-xev-space-covariates-guessed

:::{anywidget} figures/space_covariates.mjs
:css: figures/start.css

{
  "figure": "guessed",
  "alt": "What the other stations say about each station against its own record. Without the height all guesses are between 25 and 34 °C, also for the 13 high stations, which have 13 to 28. With the height they lie on the diagonal, with a few low stations off by up to 5 degrees. Learned only in the valleys, the high ones are still within 2 degrees of it on average, and a bit too hot"
}
:::

On the line is right. Point at the blue dots that are off it when the height is in.
::::

Who's still wrong when the height is in? The worst four are:

| Station | Height | Off by | What's special |
|---|--:|--:|---|
| Nice | 2 m | the map is 5.2 °C too hot | on the beach |
| Embrun | 871 m | 4.8 °C too cool | the land around it is 650 m higher |
| Zadar | 5 m | 4.1 °C too hot | on the beach |
| Knin | 255 m | 3.8 °C too cool | behind the coast, 44 km inland |

You don't need statistics for that. **The sea** cools the beach, and the field smears it inland. And **a valley** traps the heat, so a town at the bottom of a deep one is hotter than its height says. So we add two features. For the sea it's $e^{-d/50}$, with $d$ the distance to the coast in km. It's 1 on the beach and nearly 0 at 200 km. For the valley it's how far the place lies above the mean of the land within 10 km around it. For a valley floor that's negative. And because everybody suggests them, we also try the share of forest and of buildings within 5 km, from a satellite map.

| The map knows | Evidence, nats | Typical error | above 1,000 m | Score, nats in 100 years |
|---|--:|--:|--:|--:|
| nothing | −190.9 | 4.4 °C | 11.6 °C | −297 |
| the height, but no field | −15.8 | 1.0 °C | 0.9 °C | −209 |
| the height | 0 | 1.1 °C | 0.9 °C | −209 |
| height and sea | +6.3 | 0.9 °C | 0.8 °C | −206 |
| height and valley | +6.0 | 0.9 °C | 0.9 °C | −207 |
| height, sea and valley | +8.4 | 0.9 °C | 0.8 °C | −206 |
| height, sea and forest | +2.8 | 0.9 °C | 0.8 °C | −206 |
| height, sea and towns | +4.0 | 0.9 °C | 0.8 °C | −206 |

Look at the second row. A plain line in the height, without any map, is as good at new stations as the line with the field. The evidence likes the field by 16 nats, since neighbours do agree in what's left over, but it doesn't make the guesses at new stations better. **Most of the work is done by the covariate, and the field gets the rest.** If you only have an afternoon, look for the covariate.

The sea and the valley both help, and together they help a little more. The coefficients make sense: a beach is 3.7 °C cooler (2.1 to 5.3) than a place far inland, and each km that a valley floor lies below the land around it makes it 1.8 °C hotter (1.1 to 2.4).

The worst stations get better, but they aren't cured: Embrun and Knin are still about 3 °C too cool on the map, and Nice and Zadar about 3 °C too hot. A beach is a narrow thing.

The forest and the towns lower the evidence compared to height and sea alone. The coefficient of the forest is 0.0 °C (−0.5 to 0.6), and that of the towns 0.6 (−0.2 to 1.4), from no buildings to only buildings. **That doesn't mean that cities aren't hotter.** The number leans that way, only its range includes zero. And weather stations are meant to stand on grass, away from buildings, so they may well miss the hottest streets.

(xev-space-covariates-climb)=
## Does it hold?

### Learned in the valleys

Here's the harder exam. Most networks have no mountain stations at all. So we throw out the 13 stations above 1,000 m, fit on the 108 others, and ask about the 13:

| | Typical error at the 13 high stations | Score, nats in 100 years |
|---|--:|--:|
| without the height | 13.1 °C | −2509 |
| with the height | 2.1 °C | −254 |

From 1,000 m up to 3,106 m, with nothing to hold on to, it's typically off by 2 °C. That's good. But press the third button in the figure above: most dots are above the line, so the map is too *hot* up there. Hardly any year passed its height (1 % where 10 % should), and at Sonnblick, the highest one, the map is 3.9 °C too hot. Down in the valleys the slope is a bit less steep than between the valleys and the peaks, and the model carried it up. **A covariate lets you leave the range of your stations, and it doesn't tell you when you've gone too far.** So a few stations on top are worth a lot.

### Which heights to believe

With all stations in and one tenth left out at a time, 10.3 % of the years pass their 1-in-10 height and 1.5 % their 1-in-100 height. Above 1,000 m it's 6.7 and 0.8 %, from 357 years. That's a map I'd use.

(xev-space-covariates-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-space-covariates-a1), a straight line | cold nights, when the cold air sinks and valleys are colder than slopes | leftovers that bend with the height | a [spline](#xev-splines) in the height, or minima by [2.3](#xev-minima) |
| [A1](#xev-space-covariates-a1), one slope everywhere | rain: more on the side that faces the wind | leftovers with the sign of the slope's direction | a slope that has a field itself, or the way the hillside faces as a feature: [13.7](#xev-hillsides) |
| the feature of a cell is that of the place | cells of 10 km in steep terrain | the map is right for the mean height of the cell, not for your village | take the height of the village |
| [A2](#xev-space-covariates-a2), no height in the scale | heat: high stations may jump less from year to year | too many or too few years pass high up | let the scale have a slope, too |
| the stations cover the feature | mountains, towns, forests | a coefficient with a range as wide as its prior, or none that you'd trust | say "we don't know" and ask for a station |

The third row is a trap that I nearly fell into. The cell with Innsbruck has a mean height of 1,072 m, but the city lies at 575. The map gives the cell 30.5 °C, and at 7.9 °C per km the city should get about 4 °C more.

(xev-space-covariates-which)=
## Which one to use

| You have | Take |
|---|---|
| flat land | the field of [13.1](#xev-gp-location) |
| mountains, and a terrain map | the height in the mean. Always |
| a coast | the distance to it, with a length after which it stops |
| an own part $\tau$ that is large | go and look for a covariate |
| ten more features that somebody likes | add them one by one, and let the evidence and the unseen stations vote |

If you remember one thing: **first the land, then the neighbours.** A Gaussian process is for what you can't explain. Don't make it guess where the mountains are.

Next we go back to the rain in Iberia, take the height with us, and draw the map that people ask for: [the 100-year level](#xev-level-maps).

(xev-space-covariates-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $s_j$ | a place, and that of station $j$ | $\mathbb{R}^3$ | km |
| $y_{jn}$ | hottest day of summer $n$ at station $j$ | $\mathbb{R}$ | °C |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $h(s)$ | height of a place | $\mathbb{R}$ | km |
| $\beta_0$, $\beta_1$ | location at sea level, and slope with the height | $\mathbb{R}$ | °C, °C per km |
| $b_0$, $b_1$ | spreads of their priors | $\mathbb{R}_{>0}$ | °C, °C per km |
| $f(s)$, $e(s)$ | smooth field and own part | $\mathbb{R}$ | °C |
| $\tau$ | size of the own part | $\mathbb{R}_{>0}$ | °C |
| $k$ | kernel of the field | $\mathbb{R}$ | °C² |
| $d$ | distance to the coast | $\mathbb{R}_{\geq 0}$ | km |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-spatial-fields/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-spatial-fields). Sources: the records are from NOAA's GHCN-Daily, the heights from the Terrain Tiles on AWS, the forest and the buildings from ESA WorldCover 2021, and the coast from Natural Earth.
