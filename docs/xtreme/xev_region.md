---
title: "10.4 · A regional signal plus local departures"
subtitle: "Extremes and events · state-space extremes"
short_title: "10.4 Regional plus local"
description: "36 stations in mainland Spain saw the same climate and the same hot summers, but each one also drifts by itself. We put all of them into one state-space model with a GEV for every maximum. The shared climate rose by 2.9 °C since 1975, Tortosa warmed more than the others, and a station that stops for 30 years is filled in by the rest. And we see where sharing hurts."
label: "xev-region"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "state-space model", "shared signal", "regional", "local departures", "hierarchical", "Kalman filter", "expectation propagation", "station network", "tide gauges", "missing data", "Spain", "temperature", "pyrox-ssm", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  EP: expectation propagation
---

+++ {"part": "abstract"}

One station has one maximum a year, and that's little to see a climate with. But 36 stations stood under the same sky. Here all of them go into one state-space model: a climate that walks and that everybody shares, the weather of each summer that everybody shares too, and a slow walk for each station alone. The climate rose by 2.9 °C since 1975 (2.0 to 4.0). Since 1950, Tortosa warmed by 2.5 °C more than the mean of the stations, and Alicante by 1.9 °C less. If a third of the stations had stopped in 1995, the others could still say how hot their years were, with a typical error of 1.5 °C instead of 1.9. But the model believes that all stations follow the shared signal one to one. Some, such as Alicante, don't, and there a station can do better alone.

+++

(xev-region-problem)=
## The problem

In [10.1](#xev-random-walk) we asked Seville how fast its climate moves, and it could hardly tell a small step from none. In [10.2](#xev-markov-gp) we asked the same station more often. This time we ask more stations.

If you've worked with tide gauges, you know the setting. Each gauge measures the sea level, which many of them share, and also the ground that it stands on, which sinks or rises at each place by its own rate. One gauge can't tell the two apart. A network can.

**How much of the change in the hottest day is shared by all stations, and how much belongs to each one?**

### Running example: The hottest day of the year at 36 stations

We take the stations of [9.2](#xev-intensity) that have the hottest day of at least 65 years, from 1950 to 2025, in mainland Spain. Some of them are neighbours, and two thermometers in one city would count its climate twice. So of two stations that are closer than 30 km, we keep the longer record. That leaves 36 stations and 2,630 maxima. A year counts if all months from June to September are there.

::::{figure}
:label: fig-xev-region-together

:::{anywidget} figures/region.mjs
:css: figures/start.css

{
  "figure": "together",
  "alt": "The hottest days of 36 stations, each counted from its own mean, as thin lines, with the climate that they share as a band. The band falls from 0 in 1950 to minus 1 in 1970 and rises to plus 2 in 2025. The weather of the summers goes up and down around it, with a low in 1977 and highs in 1995 and 2003"
}
:::

All stations, on top of each other. Add the weather, and point at a year.
::::

The thin lines go up and down *together*. In 2003 nearly all stations were hot, and in 1977 nearly all were cool. That's not climate, it's one summer. But it's not luck of a single thermometer either.

(xev-region-idea)=
## The idea

**ELI5: a fleet of boats.** In 10.1 one boat drifted in the dark. Now there are 36, and they're all in the same current. The current carries them all along (the climate). A gust pushes the whole fleet to one side and is gone the next time we look (the weather of a summer). And each boat has somebody at the oars who rows a bit (the station's own drift). If you only see one boat, you can't say who moved it. If all 36 moved, it was the current or the gust. If the fleet stays there, it was the current.

:::{prf:algorithm} A network of extremes
:label: xev-region-alg

**Input:** yearly maxima of many stations, with gaps.

1. Write each location as a shared climate, a shared weather and an own part ([Step 1](#xev-region-step-1)).
2. Put all of them into one state, and run a Kalman filter and a smoother over it ([Step 2](#xev-region-step-2)).
3. Find a Gaussian for each maximum, and the settings that explain the maxima best ([Step 3](#xev-region-step-3)).
4. Split the state again, into the region and the departures ([Step 4](#xev-region-step-4)).

**Output:** the climate of the region, what each station adds to it, and a return level for each station.
:::

(xev-region-model)=
## The model, piece by piece

(xev-region-step-1)=
### Step 1: Three reasons to be hot

:::{prf:assumption} A shared climate, a shared weather, and a walk for each station
:label: xev-region-a1
:enumerator: A1

$$
\begin{aligned}
r_t &= r_{t-1} + \mathcal{N}(0, s_r^2) &&\text{the climate} \\
w_t &\sim \mathcal{N}(0, \tau^2) &&\text{the weather of the summer} \\
d_{t,n} &= d_{t-1,n} + \mathcal{N}(0, s_d^2) &&\text{the own part of station } n
\end{aligned}
$$

:::

:::{prf:assumption} A GEV on top, and the same weights for all
:label: xev-region-a2
:enumerator: A2

$$
y_{t,n} \sim \text{GEV}(r_t + w_t + d_{t,n},\ \sigma_n,\ \xi)
$$

Every station feels the full climate and the full weather. Each one has its own scale $\sigma_n$, and all have one shape $\xi$.
:::

The climate starts at zero in 1950, so the own part of a station also holds its level: Bilbao isn't Seville.

Here is one maximum, taken apart:

::::{figure}
:label: fig-xev-region-parts

:::{anywidget} figures/region.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "One maximum as a sum. Seville in 1995: the mean location of 42 degrees, 0.1 from the climate, nothing from its own drift, 1.7 from the weather of the summer and 2.8 of luck give 46.6"
}
:::

Where the hottest day came from. Pick a station and a year.
::::

In 1995 Seville had 46.6 °C, the hottest day of its record. Its location that year was 42.1 °C, the hot summer added 1.7 °C, and 2.8 °C were luck. (Luck here is the distance to the location of the GEV. Most years lie a bit above it, so luck is positive more often than not. In [10.3](#xev-filtering) that same day pushed the return level up by 1.1 °C. A filter that had seen the other stations would have blamed the summer for a part of it.) Now look at Tortosa in the same year. It had the same hot summer, but its luck was −1.9 °C, and nobody there remembers 1995.

(xev-region-step-2)=
### Step 2: One state for the whole network

Uses [Step 1](#xev-region-step-1).

Stack everything that's hidden in one year into a vector,

$$
\mathbf{x}_t = (r_t,\ w_t,\ d_{t,1},\ \dots,\ d_{t,36})
$$

with 38 numbers. From one year to the next, all of them stay and get some noise, only $w_t$ is thrown away and drawn again. A station sees $r_t + w_t + d_{t,n}$, so its row in the measurement matrix has three ones. That's a linear state-space model, and the Kalman filter does the rest.

It's also what you do when you assimilate satellites that each have a bias: the bias of each instrument goes into the state, next to the ocean.

What does the filter do with a hot station? Suppose that we stand at the end of 2025, and in 2026 some of the stations are 3 °C hotter than we expected:

::::{figure}
:label: fig-xev-region-hot

:::{anywidget} figures/region.mjs
:css: figures/start.css

{
  "figure": "hot",
  "alt": "How an anomaly of 3 degrees is split if it is seen at 1 to 36 stations. At one station the climate gets 0.16 degrees, the weather 0.52, the station 0.15 and the rest is luck. At all 36, the weather gets 2.21, the climate 0.70 and the stations next to nothing"
}
:::

Who gets the blame? Move the slider from one station to all.
::::

- **One hot station means little.** Of its 3 °C, the model believes 0.8 °C, and most of that goes to the weather. The rest is luck.
- **All of them hot means a hot summer.** Now it believes 2.9 °C, and gives 2.2 °C to the weather and 0.7 °C to the climate. After one year you can't separate those two well. If the heat stays for some years, more and more of it goes to the climate.
- **The own part gets smaller**, from 0.15 to 0.01 °C. If everybody is hot, it wasn't you.

(xev-region-step-3)=
### Step 3: From Gaussians to extremes

Uses [Step 1](#xev-region-step-1) and [Step 2](#xev-region-step-2).

A maximum isn't Gaussian, and its GEV has a wall: with $\xi < 0$ there's a highest possible day. So we do as in [Step 3 of 10.2](#xev-markov-gp-step-3) and use EP. Each maximum is replaced by a Gaussian reading, which is corrected, given all the others, until nothing changes. The only new thing is what "the others" are. In 10.2 they were other months of Seville. Now they're also Burgos and Málaga.

The settings are the three sizes $s_r$, $\tau$ and $s_d$, the shape, and the scale of each station. The scales share a prior of their own, so a station with a short record borrows from the rest. We climb to the best settings, and take their uncertainty from the curvature there:

| Setting | | Middle | 90 % |
|---|---|--:|--:|
| $s_r$ | step of the climate, per year | 0.24 °C | 0.14 to 0.41 |
| $\tau$ | weather of a summer | 0.89 °C | 0.74 to 1.02 |
| $s_d$ | own step of a station, per year | 0.14 °C | 0.11 to 0.17 |
| $\xi$ | shape | −0.19 | −0.21 to −0.16 |

In 10.1 Seville alone couldn't tell a small step from none. The network puts it between 0.14 and 0.41 °C, and the rise since 1975 is clearly above zero, as we'll see in [Step 4](#xev-region-step-4).

:::{dropdown} Code: a network of 10 stations, with pyrox-ssm and pyrox-xtreme

```python
import re

import jax
import jax.numpy as jnp
import numpy as np
from pyrox_ssm import LinearGaussianSSMPrior, MaternSDE, SharedPlusSiteMarkovGPPrior, SumSDE
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_log_prob

jax.config.update("jax_enable_x64", True)

# the hottest day of each year from 1950 to 2025 at 10 of the 36 stations, °C. Source: AEMET
# "-": a summer month is missing
RECORDS = """
Burgos: 34.8 36.6 34 33.4 34.2 32.5 34 37 36 34.6 32.2 33.8 34 33 35 35 35.4 33.2 35.2 34 33.8 32.8 32 34 36 35.6 35.6
31.8 34.8 34.8 35.4 37.8 37.8 33.8 33.6 34.6 34.5 38 36.8 36.4 35.7 36.8 35.6 36.2 35.2 37.4 35 32.9 37.3 35.6 36.4
36.6 36.4 38.8 36.2 37 36.5 36.8 35.7 35 34.5 36.7 37.2 34.2 34.6 35.9 35.6 36.8 36.7 38.8 38.2 38 39.3 39 37.6 38.5
Bilbao: 41.2 35.6 37.4 36.5 33.5 37.4 37 38 39 36.6 36.4 37.6 38.6 36.6 37.4 40 38.4 34.6 39.2 38.4 36.2 35.6 34.8
35.4 38.6 39.6 35.8 35 35 34 34.6 38.4 40.4 38.6 39.4 39.3 40.3 40.6 41.7 37.6 39.2 35 35.1 35.7 36 35.9 36 34 37.3
34.5 36.5 35.3 35.1 41.9 36.8 37.8 37.8 35.6 38.1 39.3 35.1 41 36.2 40.3 36.4 38.8 40.4 38.4 38.8 40.7 41.5 38.8 41.2
44 42.9 43.5
Zaragoza: - 40.2 38.9 36.6 37.4 37 37.8 39.6 39 37.6 36.4 39.7 37.6 37.6 39.2 41 38.8 40 39.4 38.6 37.3 37.6 34 38
38.6 38.4 38 35 42.6 38.6 37.5 39.2 41.2 40.8 38.6 38.2 38 41.2 38 39 39 39.2 38 39.8 42.5 40.6 39.1 36.7 39.5 39.4
38.2 40.5 38.5 39.6 39.8 42.3 39.7 39 38 43.1 42.8 41.1 41.4 37.8 38.2 44.5 42 40.1 39.2 43.2 - - - 41.8 41.7 42
Barcelona: 32.8 29.6 32 30.8 28.6 34.2 31.6 34.5 31.2 32 30 32.2 29.8 32 32.4 31.8 29.4 31.2 30.8 31.2 32.2 31.6 28.8
30.8 32 32.6 32.4 30 30.6 31.2 31.8 31.4 32.8 34.2 29.6 33.5 33.5 32.5 32.4 32.6 33.8 30 31.6 32 34 32.4 32.6 31.4 32
32.3 34 30.2 30.3 37.3 34 34.9 33.5 31.8 32.1 35.6 37.4 33 34 33 33.2 33 31.8 34.3 37 - - - 34.6 35.1 34.5 36.7
Tortosa: 35.1 34.9 36.8 35.2 33.2 34.4 34.4 34.2 36.5 34.4 34.8 36.9 - - - 34.3 36.5 35.8 37.3 35.5 37 36.2 33 36.4
35.7 37.2 36 33.4 36.4 37.2 36.8 37.4 43 37.7 36 36 38.4 40 36.6 36.8 38.6 38 37 39 40 37.1 36.1 36.6 37.4 36.2 38
36.7 36.9 40 38.2 38.2 38.5 37.4 38.1 39.4 41.1 36.5 40 35.5 37.3 38.7 41.4 40.7 42.3 42.4 38.2 39.9 40.2 43.9 39.3
41.7
Madrid: 40 40 38.5 38 38 36 37 39.5 39.5 39.5 36.7 36.2 37.7 35.6 36.4 38.5 39.6 38.4 38 38.4 37.4 36.8 36.2 38.6 39
38.4 38.6 35.4 39 37.8 38.2 39.6 38.8 35.8 38.6 38 37.8 40 39 38.6 37.4 39.4 38.6 40.6 39.6 40.6 37.4 37.4 38.4 39 38
38.8 38.8 40.6 39.2 39.6 38.5 39 38.6 38.1 37.7 39.2 40.6 37.7 38.4 40.2 39.5 40.6 40.8 40.5 40 42.2 41.5 39.8 40.5 41
Valencia: 34.6 34.2 37.6 34.6 38.9 37.4 39.1 36.1 34 35 34.8 35.8 41 36 37 35.4 39.5 36.4 36.6 37.5 36.6 36.7 31.6
34.8 40 34.2 35.6 37.6 35.2 32.6 37.4 34.6 37.2 35.6 35.6 38.6 41.8 36 37.8 34.8 37 36.7 36.2 37.2 42.5 36 37.8 36.2
38.2 38.4 40.3 39 35 38.4 38.8 37.5 33.2 39 38.5 39.5 43 37.1 38.2 36.5 41.6 42 35.1 37 37.2 41.4 34.6 39.6 38 44.5
34.8 38.7
Albacete: 39 40 39.3 38 39.8 37.4 37 38.5 39.2 38.6 36.2 37.5 38 36.4 36.8 38.5 39 40 38 37.5 38 38.2 35.6 40.2 37.6
40.8 40 37.2 42.6 40.2 39.4 38.6 41 38.6 40 38.2 38.2 38.4 38 38 36.6 39 37.4 37 40.4 39.4 39.1 36 39.2 40.6 38.5 39.6
37.5 38.8 39.5 40.6 38.4 38.8 37.4 40 38.2 37.6 42 37 37.6 40.5 39 40.8 40.7 38.7 40.4 43.3 41 42.9 41.3 41.2
Alicante: 36.4 39.8 38.1 35 37.4 39.2 39.6 39.6 38.4 37.3 36.7 41.2 39.4 36.4 37.6 37.8 36.8 39.8 37.4 39.2 37.4 38.8
32.6 33.2 35 37.4 34.4 32.8 36.4 35.4 36.6 32.2 35.2 34.2 38.2 34.8 37.6 35.8 39.8 37.6 36.6 36.4 34.6 36.6 41.4 35.6
35.6 35.2 35.6 38.2 36.4 36.8 34.8 35.4 36 36.7 34.8 34.1 36.4 38.2 40.4 37.6 38.4 36.9 38 38.2 38.8 35.4 36.4 36.6
34.7 39.5 42 36 36.4 39.9
Seville: - 43.2 41.7 40.7 42.3 41.3 40.5 42.6 44.3 43.1 40.8 40.8 43.2 40.5 41.2 - 41 44.6 43 39.8 42.4 40 38.8 41.6
42.2 44 42.6 38.4 44 42.6 41.8 43 43.4 40.4 42.4 42.6 40.8 40.4 42.6 44.8 42 44.4 43.2 42.4 43.9 46.6 42.2 39.7 41.2
41.2 41.8 40.5 40.3 45.2 44.3 42.6 43.6 42.9 41.2 42 42.5 42 45.9 42.8 40.6 42.9 44.8 43.6 44.5 40.8 - 44.9 44.8 - - -
"""
found = re.findall(r"([^\W\d]+): ([^:]+?)(?=\s[^\W\d]+:|\s*$)", RECORDS)
names = [name for name, _ in found]
y = np.array([[np.nan if v == "-" else float(v) for v in row.split()] for _, row in found]).T  # (year, station)
seen, base = np.isfinite(y), np.nanmean(y, 0)
years, S = 1950 + np.arange(len(y)), y.shape[1]

# the settings, from the fit with all 36 stations, °C
step, summer, own, shape = 0.238, 0.873, 0.137, -0.185
scale = jnp.array([0.71, 1.87, 1.22, 1.54, 1.35, 0.59, 2.25, 1.07, 1.88, 1.13])

# the state of a year: the climate, the weather of the summer, and the own part of each station
see = jnp.concatenate([jnp.ones((S, 2)), jnp.eye(S)], axis=1)
keep = jnp.diag(jnp.ones(S + 2).at[1].set(0.0))  # only the weather is forgotten
moves = jnp.diag(jnp.r_[step**2, summer**2, jnp.full(S, own**2)])
first = jnp.zeros(S + 2), jnp.diag(jnp.r_[0.0, 0.0, jnp.full(S, 25.0)])


def smooth(readings, variance):
    """The state of each year, given a Gaussian reading in place of each maximum."""
    noise = jax.vmap(jnp.diag)(variance)
    stay = jnp.broadcast_to(keep, (len(y), S + 2, S + 2))
    shift = jnp.broadcast_to(base, y.shape)
    model = LinearGaussianSSMPrior(stay, see, jnp.broadcast_to(moves, stay.shape), noise, *first, obs_offset=shift)
    return model.smooth(readings, mask=jnp.asarray(seen))


nodes = jnp.linspace(-6, 6, 61)
shares = jax.nn.log_softmax(-0.5 * nodes**2)
data = jnp.where(seen, y, base)


@jax.jit
def once(readings, variance):
    """One round of expectation propagation: correct every Gaussian reading with the GEV of its maximum."""
    path = smooth(readings, variance)
    mean = base + path[0] @ see.T  # each station's location in each year, the summer's weather included
    var = jnp.einsum("si,tij,sj->ts", see, path[1], see)
    rest = jnp.where(seen, 1 / var - 1 / variance, 1 / var)  # what the other maxima say
    middle = jnp.where(seen, mean / var - readings / variance, mean / var) / rest
    places = middle[..., None] + nodes / jnp.sqrt(rest)[..., None]
    w = jax.nn.softmax(shares + gev_log_prob(data[..., None], places, scale[:, None], shape), axis=-1)
    new = (w * places).sum(-1)
    sure = jnp.maximum(1 / (w * (places - new[..., None]) ** 2).sum(-1) - rest, 1e-4)
    pull = (rest + sure) * new - rest * middle
    sure = 0.3 / variance + 0.7 * sure  # a cautious step
    pull = 0.3 * readings / variance + 0.7 * pull
    return pull / sure, 1 / sure, path


readings, variance = data, jnp.broadcast_to(1.5 * scale**2, y.shape)
for _ in range(20):
    readings, variance, (state, *_) = once(readings, variance)


# the quick way: a Gaussian with the mean and the variance of each GEV. A walk is a Matérn GP that takes ages to forget
def walk(size, ages=1000.0):
    return MaternSDE(variance=size**2 * ages / 2, lengthscale=ages, order=0)


law = GeneralizedExtremeValueDistribution(jnp.zeros(S), scale, shape)
shared = SumSDE((walk(step), MaternSDE(variance=summer**2, lengthscale=0.05, order=0)))
quick = SharedPlusSiteMarkovGPPrior(shared, walk(own), jnp.asarray(years, float), jnp.asarray(seen))
signal, _ = quick.decompose(jnp.asarray(y - base), law.variance)

at = {year: year - 1950 for year in (1950, 1975, 2025)}
location = base + state[:, :1] + state[:, 2:]
region = location.mean(1)
apart = location - region[:, None]
print(f"all ten since 1975: {region[at[2025]] - region[at[1975]]:+.1f} °C")
both = state[:, :2].sum(1)  # the shared signal: climate and weather
gap = jnp.abs((both - both.mean()) - (signal - signal.mean())).max()
print(f"the shared signal with a Gaussian in place of the GEV: at most {gap:.1f} °C away")
for s, name in enumerate(names):
    then, now, own_part = location[at[1975], s], location[-1, s], apart[-1, s] - apart[0, s]
    print(f"{name:9} {then:.1f} → {now:.1f} °C since 1975, and {own_part:+.1f} °C by itself since 1950")
```
:::

(It runs in ten seconds. With 10 stations instead of 36 the numbers differ from those below by up to 0.4 °C.)

The last part of the code is the short way. pyrox-ssm has this model as an object, `SharedPlusSiteMarkovGPPrior`, with Gaussian noise. It wants a GP for the shared part and one for each station, and a walk is a GP that takes ages to forget. If I give it the mean and the variance of each GEV, its shared signal is never more than 0.3 °C away from the one of the GEV. **If you only want the signal, a Gaussian is enough.** You need the GEV for the settings, and for everything that you want to say about a rare day.

(xev-region-step-4)=
### Step 4: Split it again

Uses [Step 2](#xev-region-step-2) and [Step 3](#xev-region-step-3).

There's a catch. If all 36 own parts went up by one degree and the climate went down by one, no thermometer would notice. So don't read $r_t$ directly. We define the region as the mean of all locations without the weather, and the departure of a station as its distance to that mean:

$$
\begin{aligned}
R_t &= r_t + \tfrac{1}{36} \sum_m d_{t,m} \\
D_{t,n} &= d_{t,n} - \tfrac{1}{36} \sum_m d_{t,m}
\end{aligned}
$$

The region, counted from its own mean of all years:

| Year | Region | 90 % |
|---|--:|--:|
| 1950 | −0.1 °C | −0.7 to 0.6 |
| 1970 | −1.0 °C | −1.6 to −0.5 |
| 1985 | −0.2 °C | −0.7 to 0.3 |
| 2005 | +0.4 °C | −0.2 to 0.9 |
| 2025 | +2.1 °C | 1.3 to 2.9 |

From 1975 to 2025 that's a rise of 2.9 °C (2.0 to 4.0), and from 1950 it's 2.2 °C (1.2 to 3.1). The fifties were warmer than the seventies, so a line from 1950 on would hide half of the story. And the last ten years rose faster than the twenty before. The walk was never told to do any of that.

The 90 % range is still about one degree wide, with 36 thermometers. More stations don't help much there, because they all have the same summers. A summer moves the region by 0.9 °C, and each year has only one.

(xev-region-map)=
## Who goes its own way

::::{figure}
:label: fig-xev-region-map

:::{anywidget} figures/region.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of mainland Spain with 36 dots. Orange ones warmed more than the mean since 1950, with Tortosa at plus 2.5 degrees, and blue ones less, with Alicante at minus 1.9. Below it, the record of the station that is picked, with its location from the network and alone"
}
:::

Tap a station. A dark ring means that zero is outside of its 90 % range.
::::

| Station | Beside the others since 1950 | 90 % |
|---|--:|--:|
| Tortosa | +2.5 °C | 1.6 to 3.5 |
| Zamora | +1.3 °C | 0.5 to 2.1 |
| Burgos | +1.0 °C | 0.3 to 1.7 |
| Seville | −0.7 °C | −1.8 to 0.3 |
| León | −1.0 °C | −1.8 to −0.3 |
| Molina de Aragón | −1.3 °C | −2.0 to −0.6 |
| Alicante | −1.9 °C | −3.0 to −0.6 |

Tortosa lies 20 km from the sea in the valley of the Ebro, and it warmed by twice as much as the mean since 1950. I can't tell you why. It can be the climate of that valley. It can also be a new building beside the station, or a thermometer that moved. Nothing in these records is corrected for that, and the model calls all of it "own part". So don't take the map as a map of climate change. Take it as a list of stations to look at, and start with the ringed ones.

### The return level

Seville's 100-year level for 2025 is 47.7 °C (46.6 to 49.0) with the network, and 47.3 °C (45.8 to 48.9) alone. Over all years and stations the 90 % range is 1.9 °C wide with the network and 2.1 °C alone. That's not a big gain. The network knows the climate, but the return level also needs the station's own level and its scale, and there the other stations help only through the shape and the prior of the scales. (With all months, [10.2](#xev-markov-gp) had 1.1 °C.)

(xev-region-test)=
## Does it hold?

### A station that stopped

Here the network should shine. I took every third station, hid everything from 1996 on, fitted the rest, and compared. Then I did the same with the next third, and the next. That's 1,046 hidden years. I did it with three models: the full one, one without own drifts, and one where each station has only its own walk. I call that one *alone*, but it still takes its step size, its shape and the prior of its scale from all stations.

::::{figure}
:label: fig-xev-region-hidden

:::{anywidget} figures/region.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "The record of Barcelona with the years after 1995 hidden. The model with the shared signal goes up and down with the summers and rises with the climate, but it stays 1.1 degrees too low in the mean. Alone, the station's line stays flat after 1995"
}
:::

The years behind the grey area weren't in the fit. Switch between the models.
::::

| Model | Score, nats | A single year is off by | The mean of a station's hidden years is off by |
|---|--:|--:|--:|
| shared and own | 0 | 1.48 °C | 0.53 °C |
| shared only | −58 | 1.50 °C | 0.58 °C |
| alone | −297 | 1.93 °C | 0.64 °C |

(The last two columns are root mean squares.)

- **The network knows the summers.** That's where most of the gain is: a single year is off by 1.5 instead of 1.9 °C.
- **Alone, a station misses the warming.** Its walk stays where it was in 1995, and it ends up 0.3 °C too low in the mean of all stations. In the last ten years it's 1.5 °C too low. The network's mean error is zero.
- **The own drift is mostly honesty.** It hardly improves the middle, because a station that stopped can't show us its drift. But it says so: the range opens with the years. The model without it is too sure, and that's probably most of the 58 nats.

It's how gaps in the sea surface temperature are filled from the buoys around, only that our "map" has a single pattern: everybody moves by the same amount.

### On made-up networks

I drew 8 networks from the model, with the settings and the gaps of the real one, and fitted each. Now we know the truth:

| | Typical error | 90 % range holds the truth |
|---|--:|--:|
| region | 0.3 °C | 88 % |
| departure of a station | 0.3 °C | 91 % |
| location of a station | 0.5 °C | 88 % |
| 100-year level | 0.7 °C | 86 % |

Fitted alone, the errors of the last two are 0.6 and 0.8 °C. So the ranges are about right, a bit too narrow for the levels. For the region 8 networks are few, so don't read much into its 88 %.

This test was worth it, by the way. In my first version the ranges held the truth in only 70 % of the cases, because I had drawn the paths from the smoother's output where the filter's belongs. All the curves looked fine.

### Where sharing hurts

[A2](#xev-region-a2) says that every station feels the whole signal. We can check that: how much do the maxima of a station go up if the shared signal goes up by 1 °C?

| Station | For 1 °C of the shared signal | Hidden years: network | alone |
|---|--:|--:|--:|
| Burgos | 1.27 °C | −0.1 °C | −0.4 °C |
| Seville | 1.04 °C | +0.6 °C | +0.9 °C |
| A Coruña | 0.61 °C | +0.7 °C | +0.1 °C |
| Valencia | 0.49 °C | −0.5 °C | −0.9 °C |
| Alicante | 0.35 °C | +0.5 °C | −0.1 °C |

(The last two columns are errors of the mean of the hidden years.)

When the shared signal goes up by 1 °C, the maxima of Alicante go up by a third of that. The sea may be the reason, but it isn't as simple as "the coast is different": Bilbao and San Sebastián follow fully.

Look at what this does to the return level. At Burgos the network explains a part of the scatter as weather, and the scale falls from 1.27 °C alone to 0.71. At Alicante it doesn't fall (1.75 alone, 1.88 with the network), because the shared weather explains nothing there. But the return level still gets the full weather on top. So it comes out higher: 43.7 °C with the network, 42.2 °C alone. The hottest day in its record is 42.0 °C. I'd trust the second number.

At 15 of the 36 stations the lonely fit was closer to the mean of the hidden years. **A network helps on average, but you don't build on the average. Look at your station.**

(xev-region-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-region-a1), one shared signal | the north has other summers than the south | own parts of neighbours that move together | a few signals, or one that fades with the distance ([13](#xev-ch13)) |
| [A1](#xev-region-a1), own parts walk | a thermometer moves to another place | a jump, smeared over years | a break at a known date, or a homogenised series |
| [A2](#xev-region-a2), the same weights | some stations hardly follow the shared signal | a scale that doesn't shrink in the network, and a higher return level | a weight for each station. `WeightedMarkovGPPrior` in pyrox-ssm has them, if you know the weights |
| [A2](#xev-region-a2), one shape | islands, mountains, or rain | the plots of [6.3](#xev-diagnostic-plots) bend at the end | a shape for each station with a shared prior ([12.2](#xev-pooling)) |
| maxima that are independent, given the state | two stations under the same heatwave | ranges that are too narrow | a model for dependence ([14](#xev-max-stable)) |

(xev-region-which)=
## Which one to use

| You want | Take |
|---|---|
| the climate of a region, from maxima | the network. Even one with Gaussian noise |
| the maxima of a station that stopped | the network with own drifts |
| a station that behaves oddly | the network, and look at the departures |
| the return level of a station that follows the others | the network, but the gain is small. More months help more ([10.2](#xev-markov-gp)) |
| the return level of a station that doesn't | compare both. At Alicante I'd take the station alone |
| more than some hundred stations | not this. The filter's cost grows with the cube of their number |

If you remember one thing: **a network tells you what's shared. What's left over tells you about your station.**

That's the end of the chapter. We had one walk, then two states, then a filter, and now a network, and all of them were a hidden state with a GEV on top. But a walk has no reason to go anywhere. Next the climate gets one, as the solution of an equation: [11](#xev-ch11).

(xev-region-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_{t,n}$ | hottest day of year $t$ at station $n$ | $\mathbb{R}$ | °C |
| $r_t$ | the shared climate | $\mathbb{R}$ | °C |
| $w_t$ | the shared weather of summer $t$ | $\mathbb{R}$ | °C |
| $d_{t,n}$ | the own part of station $n$ | $\mathbb{R}$ | °C |
| $\mathbf{x}_t$ | the state of year $t$ | $\mathbb{R}^{38}$ | °C |
| $s_r$, $s_d$ | step of the climate, and of an own part | $\mathbb{R}_{>0}$ | °C |
| $\tau$ | size of the weather | $\mathbb{R}_{>0}$ | °C |
| $\sigma_n$, $\xi$ | scale of station $n$, and the shape of all | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $R_t$, $D_{t,n}$ | the region, and the departure of station $n$ from it | $\mathbb{R}$ | °C |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-drifting-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-drifting-heat). Source of the stations: AEMET.
