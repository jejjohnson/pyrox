---
title: "14.3 · Max-stable processes"
subtitle: "Extremes and events · extremes that happen together"
short_title: "14.3 Max-stable processes"
description: "One storm can hold the record at many stations. Max-stable processes are the laws that have this built in, as the GEV is the law of a single maximum. We fit two of them to 76 years of heat and rain in Spain, make up networks from the better one, and find that it shares the rare years too generously."
label: "xev-max-stable"
date: "2026-12-30"
keywords: ["extreme values", "max-stable process", "Brown–Resnick", "Schlather", "pairwise likelihood", "composite likelihood", "extremal coefficient", "spatial extremes", "annual maxima", "extremal functions", "heatwave", "extreme rainfall", "Spain", "Iberia", "Valencia", "GHCN-Daily", "pyrox-xtreme"]
abbreviations:
  GHCN: Global Historical Climatology Network
  GEV: generalised extreme-value distribution
  GP: Gaussian process
---

+++ {"part": "abstract"}

The GEV is the law of the highest value of a year at one station. A max-stable process is the same for a whole map: the yearly maximum of many storms, each with its own shape. We fit two of them, Schlather's and Brown and Resnick's, to the hottest and the wettest day of each year at 67 stations in Spain. Then we make up whole networks from the better fit, Brown and Resnick's, and look for differences with the record. For ordinary years they are small. For rare ones the process promises company that the record doesn't have: at 30 to 75 km, 55 % of the 1-in-10 summers are shared in the made-up networks, and 37 % in the record. For the wettest day it's 31 % against 18 %. A plain Gaussian copula comes closer. So the law with the theorem behind it isn't always the right one. The theorem speaks about a limit, and a year may be too short to reach it.

+++

(xev-max-stable-problem)=
## The problem

Which day was the wettest of the year? In Valencia and in Castellón, 58 km up the coast, in 3 years of 10 the two days are the same, or one day apart. Then it was most likely one storm, and it holds two records.

If you treat the two stations as independent, you count that storm twice. In [12.2](#xev-pooling) we did exactly that with 110 stations, and saw that the error bars came out too narrow. And some questions can't be asked at all without a law for the whole map:

- In how many years will *some* station in Spain pass its 100-year height?
- How likely is a year in which ten of them do?
- If I average over a box of my satellite product, how many independent extremes are in it?

[14.2](#xev-gaussian-copula) has given us one law. But it was built for ordinary days and then pushed upwards. For maxima there's a family with a theorem.

### Running example: The top of each year at 67 stations

NOAA's GHCN-Daily [@menne2012] once more, 1950 to 2025, with the 67 stations of [14.1](#xev-tail-dependence). This time only the top of each year counts: the hottest summer day (without the course of the season and the trend) and the wettest day of the whole year.

::::{figure}
:label: fig-xev-max-stable-record

:::{anywidget} figures/max_stable.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Two panels with all wet days of Valencia and of Castellon in grey and the wettest day of each year on top. In 15 of the 50 years that both have, the two tops come from the same storm, marked in orange"
}
:::

All wet days in grey, and the wettest of each year on top. Orange means that the two days are at most a day apart, and we call that one storm. Move along the years.
::::

In 15 of the 50 years that both stations have, one storm made both tops. Over all pairs closer than 30 km it's 43 % of the years for rain, and 68 % for heat.

(xev-max-stable-idea)=
## The idea

**ELI5: the highest splash on the harbour wall.** Many waves hit a wall during a night. Each one is high in one place and low in another. In the morning you walk along the wall and look at the wet line: at each place, it shows the highest splash of the night. One big wave has made ten metres of that line. Then another wave takes over. If you know how wide the waves are, you know how the line at two places goes together.

The wet line is the map of yearly maxima. The waves are the storms.

:::{prf:algorithm} Fit a law of storms to yearly maxima
:label: xev-max-stable-alg

**Input:** the maximum of each year at some stations, with gaps.

1. Think of a year as the highest of many storms ([Step 1](#xev-max-stable-step-1)).
2. Choose how a storm looks ([Step 2](#xev-max-stable-step-2)).
3. Fit its width to all pairs of stations ([Step 3](#xev-max-stable-step-3)).
4. Make up whole networks, and compare them with the record ([Step 4](#xev-max-stable-step-4)).

**Output:** a law for the maxima at all stations, and also at places between them.
:::

(xev-max-stable-model)=
## The pieces

(xev-max-stable-step-1)=
### Step 1: A year is the highest of many storms

First we take each station's own law away, as in 14.2, but with another scale. A rank $u$ becomes $z = -1/\log u$. That's the *unit Fréchet* scale, and its nice feature is that heights are return periods: $z = 100$ is about the 100-year height, at every station.

On this scale a year is

$$
Z(s) = \max_{i = 1, 2, \dots} \frac{Y_i(s)}{T_i}
$$ (xev-max-stable-eq-storms)

Storm $i$ has a shape $Y_i(s)$ over the map, with a mean of 1 everywhere, and a size $1 / T_i$. The $T_i$ are the arrival times of a Poisson process with rate 1. So there are a few large storms and endlessly many small ones.

::::{figure}
:label: fig-xev-max-stable-storms

:::{anywidget} figures/max_stable.mjs
:css: figures/start.css

{
  "figure": "storms",
  "alt": "Made-up storms as curves along a line of 300 kilometres, on a logarithmic height. The black line follows the highest curve at each place, and a few storms make all of it"
}
:::

Press "Next storm" a few times. The black line is the year. These storms are smoother than the ones that we fit below, so that you can see them.
::::

After six or so the line hardly changes: the small ones never get to the top. And two places that lie under the same storm share their maximum.

Why this form and no other? Because it's the only one that keeps its shape. Take the maximum over ten such years and divide by ten, and you get the same law again. That's the *max-stable* property. It's the one with which the GEV was found, and the theorem says the same: if the maxima over longer and longer blocks settle down to a law on the whole map, it has the form of [](#xev-max-stable-eq-storms) [@davison2012].

:::{prf:assumption} The year is long enough
:label: xev-max-stable-a1
:enumerator: A1

A year holds so many storms that its maximum follows the limit law, at each station *and in the way the stations go together*.
:::

The second half of A1 is easy to miss. It says that the link is the same for rare years and for common ones. We'll test it.

(xev-max-stable-step-2)=
### Step 2: How a storm looks

Uses [Step 1](#xev-max-stable-step-1).

Two shapes are the classics:

- **Schlather** [@schlather2002]: a storm is a Gaussian field with the negative part cut off. The field has the correlation $\rho(h) = e^{-(h/\lambda)^\kappa}$.
- **Brown–Resnick** [@kabluchko2009]: a storm is $e^{W(s) - \gamma(s)/2}$. The Gaussian field $W$ is zero at a starting place and wanders away from it. The variance of its difference between two places grows with their distance, $\gamma(h) = (h/\lambda)^\kappa$, and $\gamma(s)$ is that of $s$ and the starting place.

$\lambda$ is the reach of a storm in km and $\kappa$ says how smooth it is. If you do kriging, $\gamma$ is your old friend: it's the variogram (twice the semivariogram).

For two places, all of it ends up in one number, the **extremal coefficient** $\theta$. It gives the chance that neither place passes its $T$-year height in a year:

$$
P(\text{neither passes}) = \Bigl(1 - \frac{1}{T}\Bigr)^{\theta(h)}
$$ (xev-max-stable-eq-theta)

$$
\begin{aligned}
\theta_{\text{BR}}(h) &= 2\, \Phi\bigl(\tfrac{1}{2}\sqrt{\gamma(h)}\bigr) \\
\theta_{\text{S}}(h) &= 1 + \sqrt{\tfrac{1}{2}(1 - \rho(h))}
\end{aligned}
$$ (xev-max-stable-eq-two)

with BR for Brown–Resnick and S for Schlather. So **two stations are worth $\theta$ independent ones**, between 1 (one and the same) and 2 (nothing in common). And with $\chi$ from [14.1](#xev-tail-dependence) it's simply $\chi = 2 - \theta$. Note that no level appears in $\theta$. That's A1 at work. (It isn't the $\theta$ of Gumbel's copula in 14.2. Call that one $\theta_G$, and this one is $2^{1/\theta_G}$.)

(xev-max-stable-step-3)=
### Step 3: Fit the pairs

Uses [Step 2](#xev-max-stable-step-2).

For 67 stations the joint density has one term for each way to share the stations out among storms. Already for ten stations that's 115,975 terms, so nobody writes it down. For *two* stations it's one line. So we add up the log densities of all pairs [@padoan2010]:

$$
\ell(\lambda, \kappa) = \sum_{i < j} \sum_{t} \log f\bigl(z_{ti}, z_{tj};\ h_{ij}\bigr)
$$ (xev-max-stable-eq-pairs)

This isn't a real likelihood, because each year is used many times. The best $\lambda$ and $\kappa$ are fine, but the usual error bars from the curvature would be far too narrow. So we draw whole years again and fit again, 100 times, and give the 90 % range. We leave out pairs more than 600 km apart.

| | Reach $\lambda$ | Power $\kappa$ |
|---|--:|--:|
| Brown–Resnick, hottest days | 27 km (23 to 32) | 0.58 |
| Brown–Resnick, wettest days | 3.9 km (2.5 to 5.4) | 0.62 |
| Schlather, hottest days | 108 km | 0.90 |
| Schlather, wettest days | 14.5 km | 1.10 |

Don't compare the reach of one model with that of the other. They mean different things. Compare $\theta$:

::::{figure}
:label: fig-xev-max-stable-theta

:::{anywidget} figures/max_stable.mjs
:css: figures/start.css

{
  "figure": "theta",
  "alt": "The extremal coefficient of each pair of stations against its distance, with the curves of the two models. The dots rise from about 1.4 to 2. Schlather's curve stops at 1.7, and the Brown-Resnick curve goes on towards 2"
}
:::

Every dot is a pair. Where a dot sits above 2, chance is at play. Switch between the wettest and the hottest days.
::::

Schlather's curve can't get above 1.71. In this model two places never become independent, even on two different continents. For rain the dots go on to nearly 2, and for heat they rise above 1.71 too. The pairwise score agrees: Brown–Resnick is ahead for both kinds, more for rain. We go on with it.

:::{dropdown} Code: a Brown–Resnick process for eight stations, and networks made from it

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.primitives import extremal_coefficient, max_stable_pairwise_log_prob
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

# code at NOAA, latitude, longitude
STATIONS = {
    "Madrid": ("SP000003195", 40.41, -3.68), "Toledo": ("SPE00120566", 39.88, -4.05),
    "Salamanca": ("SPE00120422", 40.96, -5.66), "Valladolid": ("SPE00120602", 41.70, -4.85),
    "Ciudad Real": ("SPE00120035", 38.99, -3.92), "Albacete": ("SP000008280", 38.95, -1.86),
    "Badajoz": ("SP000004452", 38.88, -6.83), "Córdoba": ("SP000008410", 37.84, -4.85),
}
SOURCE = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"
days = pd.date_range("1950-01-01", "2025-12-31")


def tops(code):
    """The hottest day of each summer above the course of the season and the trend, °C; NaN where too many days are missing."""
    table = pd.read_csv(SOURCE.format(code), dtype=str)
    seen = table[(table.ELEMENT == "TMAX") & table.Q_FLAG.isna()]
    x = pd.Series(seen.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(seen.DATE)).reindex(days)
    x = x[x.index.month.isin([6, 7, 8])]
    a, b = (x.index.dayofyear - 196) / 46, (x.index.year - 1988) / 38
    basis, there = np.stack([np.ones(len(a)), a, a**2, b, b**2], 1), x.notna().to_numpy()
    x = x - basis @ np.linalg.lstsq(basis[there], x[there], rcond=None)[0]
    by_year = x.groupby(x.index.year)
    return by_year.max().where(by_year.count() >= 87)


y = pd.DataFrame({name: tops(code) for name, (code, _, _) in STATIONS.items()})
u = y.rank() / (y.count() + 1)
seen = jnp.asarray(u.notna().to_numpy())
z = jnp.asarray((-1 / np.log(u)).fillna(1.0).to_numpy())  # the unit Fréchet scale

lat, lon = np.radians([s[1] for s in STATIONS.values()]), np.radians([s[2] for s in STATIONS.values()])
half = np.sin((lat[:, None] - lat) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
km = jnp.asarray(2 * 6371 * np.arcsin(np.sqrt(half)))
ones = jnp.ones((3, len(STATIONS)))  # unit Fréchet is a GEV with location, scale and shape 1


def variogram(v, h):
    """γ(h) = (h / λ)^κ, with κ below 2."""
    safe = jnp.where(h > 0, h, 1.0)
    return jnp.where(h > 0, (safe / jnp.exp(v[0])) ** (2 * jax.nn.sigmoid(v[1])), 0.0)


@jax.jit
@jax.value_and_grad
def loss(v):
    return -max_stable_pairwise_log_prob(z, *ones, variogram(v, km), model="brown_resnick", mask=seen)


v = minimize(lambda v: [np.asarray(o, float) for o in loss(v)], [np.log(100.0), 0.0], jac=True).x
print(f"{int(seen.sum())} summers at {len(STATIONS)} stations: reach {np.exp(v[0]):.0f} km, power {2 / (1 + np.exp(-v[1])):.2f}")
for h in (50.0, 150.0, 300.0):
    theta = extremal_coefficient(variogram(v, jnp.array(h)), model="brown_resnick")
    print(f"{h:.0f} km apart: theta {theta:.2f}, so chi {2 - theta:.2f}")


def networks(gamma, years, rng):
    """Made-up maxima, exact: a storm counts only if the stations before don't top it (Dombry and others, 2016)."""
    n = len(gamma)
    size, turn = np.linalg.eigh(0.5 * (gamma[:, :1] + gamma[:1] - gamma)[1:, 1:])
    root, out = turn * np.sqrt(np.maximum(size, 0)), np.zeros((years, n))
    for j in range(n):
        time = rng.exponential(size=years)
        while (busy := np.flatnonzero(1 / time > out[:, j])).size:
            w = np.zeros((busy.size, n))
            w[:, 1:] = rng.standard_normal((busy.size, n - 1)) @ root.T
            storm = np.exp(w - w[:, [j]] - gamma[j] / 2) / time[busy, None]
            new = (storm[:, :j] < out[busy, :j]).all(1)
            out[busy[new]] = np.maximum(out[busy[new]], storm[new])
            time[busy] += rng.exponential(size=busy.size)
    return np.exp(-1 / out)


made = networks(np.asarray(variogram(v, km)), 50_000, np.random.default_rng(0))
for years in (10, 100):
    none = (made <= 1 - 1 / years).all(1).mean()
    print(f"{years}-year heights: one of the eight passes in 1 year in {1 / (1 - none):.1f}, all eight in {100 * (made > 1 - 1 / years).all(1).mean():.2f} % of the years")
```

For these eight stations inland, the reach is 127 km and not 27. That's not a mistake. The heat of the interior is one large thing, and the 67 stations include all the coasts, and Málaga. One pair of numbers for the whole country is an average over places that don't behave alike.
:::

(xev-max-stable-step-4)=
### Step 4: Make up networks, and compare

Uses [Step 3](#xev-max-stable-step-3).

You can't sum endlessly many storms, but you don't have to. There's an exact way: go from station to station, and let in only storms that beat what's there [@dombry2016]. We make 300 networks like that, with 76 years and the gaps of the record. And we make 300 more from a Gaussian copula that is fitted to the same yearly maxima.

::::{figure}
:label: fig-xev-max-stable-rarer

:::{anywidget} figures/max_stable.mjs
:css: figures/start.css

{
  "figure": "rarer",
  "alt": "The chance that the other station passes the same height in that year, against how rare the height is, for hottest days and stations 30 to 75 kilometres apart. All start near 75 percent at 1 year in 2. At 1 year in 10 the Brown-Resnick networks are at 55 percent, the Gaussian ones at 46 and the record at 37"
}
:::

It starts with the hottest days of stations 30 to 75 km apart. Then try other distances, and the wettest days.
::::

| Shared 1-in-10 years | Heat, record | Brown–Resnick | Gaussian | Rain, record | Brown–Resnick | Gaussian |
|---|--:|--:|--:|--:|--:|--:|
| up to 30 km | 51 % | 68 % | 61 % | 35 % | 48 % | 36 % |
| 30 to 75 km | 37 % | 55 % | 46 % | 18 % | 31 % | 21 % |
| 75 to 150 km | 32 % | 47 % | 37 % | 16 % | 22 % | 15 % |
| 150 to 250 km | 28 % | 41 % | 30 % | 12 % | 17 % | 12 % |
| 250 to 400 km | 22 % | 35 % | 25 % | 11 % | 13 % | 11 % |
| 400 to 600 km | 19 % | 30 % | 20 % | 10 % | 11 % | 10 % |

(Two stations that have nothing to do with each other would share 10 %.)

At heights that are passed every second year, on the left of the figure, the three are within a few points of each other. Then the record comes down, and the Brown–Resnick process doesn't come down fast enough. For heat, the record lies below the 90 % range of the made-up networks at every distance, though only just at 400 to 600 km. The process has no choice: its $\theta$ is the same at every height, and it learned it from all years, of which most are ordinary.

(Its curve falls a bit too. That's chance: at a height that's passed every second year, two stations often pass it together without any link. $\theta$ takes that out. At 30 to 75 km, the record's own $\theta$ goes from 1.37 at 1 year in 2 to 1.69 at 1 year in 10. In a max-stable law it would stay where it is.)

The Gaussian copula gets the rain right. For heat it's still a bit too generous to close stations.

We've seen that before. In 14.1 the curves of $\chi(q)$ kept falling, and for a max-stable law they're flat. I expected the theorem to win here. But a summer has only 92 days, and they come in a handful of hot spells. Its maximum is probably not close to the limit yet. We haven't tested that with longer blocks.

This isn't only Spain. Huser, Opitz and Wadsworth review the limits of max-stable processes, and argue that they shouldn't be the default for environmental data any more [@huser2025].

(xev-max-stable-check)=
## Does it hold?

### All of Spain in one year

How much does the difference matter for a whole country? Here's what each law says about whole years:

::::{figure}
:label: fig-xev-max-stable-region

:::{anywidget} figures/max_stable.mjs
:css: figures/start.css

{
  "figure": "region",
  "alt": "The share of years in which at least 1, 3, 5, 10 or 20 of the 67 stations pass their 100-year height in rain, for networks from both laws. Ten or more happen in 0.65 percent of the years with Brown-Resnick and practically never with the Gaussian copula"
}
:::

It starts with 100-year rain. Try the other heights. These are made-up records of 20,000 years without gaps.
::::

At the **10-year height** the record can vote. To be fair, the networks get its 76 years and its gaps too, and the heights come from ranks. So these shares are a bit lower than in the figure:

| Share of years with at least … stations above it | 1 | 3 | 5 | 10 | 20 |
|---|--:|--:|--:|--:|--:|
| Rain, record | 97 % | 88 % | 59 % | 13 % | 0 % |
| Brown–Resnick | 96 % | 77 % | 54 % | 17 % | 2 % |
| Gaussian | 97 % | 83 % | 60 % | 15 % | 0.3 % |

For rain, the Gaussian is closer in every column. For heat it's closer in all but one: for ten stations or more, Brown–Resnick is.

At the **100-year height** nobody can vote, and the two laws go separate ways. Ten stations or more above their 100-year rain in the same year: 0.65 % of the years with Brown–Resnick, practically never with the Gaussian. For heat it's 1.7 % against 1.1 %.

And here's the other side of it. All 67 stations together are worth 13 independent ones for heat and 37 for rain with Brown–Resnick, at every height. With the Gaussian copula, the number grows: from 14.5 at the 10-year height to 27 at the 100-year height for heat, and from 42 to 56 for rain. So if you ask how often *some* station in Spain passes its 100-year heat, one law says about every 8 years, and the other about every 4. That's the number a national warning service would plan with.

:::{note} Which mistake is cheaper?
If the Gaussian is wrong, you've promised too few years in which many places are hit at once. If the max-stable law is wrong, you've promised too few years in which somebody is hit. An insurer fears the first, and a rescue service the second.
:::

(xev-max-stable-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-max-stable-a1), the year is long enough | the link gets weaker with rarity | $\theta$ rises with the height | a copula that lets go, like the Gaussian in [14.2](#xev-gaussian-copula), or a flow, [14.5](#xev-joint-flow) |
| one reach for all | coast and interior, valleys and ridges | a wide cloud around $\theta(h)$, a reach that depends on who's in the fit | groups, or other inputs than the distance |
| no direction | storms that move along the coast | pairs along the track are more alike than pairs across it | a variogram with a direction |
| the tops of a year belong together | the wettest day in autumn here, in spring there | $\theta$ near 2 although storms are shared | use one season, or days instead of years |
| the pairwise score is a likelihood | always | ranges that are far too narrow | draw years again |

(xev-max-stable-which)=
## Which one to use

| You have | Take |
|---|---|
| a short description of how yearly maxima go together | a max-stable law. It gives you $\theta$, one number that you can explain |
| the chance of a *rare* shared year | look at [the rarer-years figure](#fig-xev-max-stable-rarer) first. Here the Gaussian was closer |
| daily values | not this. Yearly tops throw away on which day it happened, so go back to 14.2 |
| shared extremes that really don't get weaker, when you go up | a max-stable law, that's what it's for |

If you remember one thing: **a max-stable law has decided that rare years are shared like common ones. Before you use it, check that yours are.**

So far, two places and one kind of extreme. But a hot summer does the most harm when it's also a dry one. That's two kinds of extremes at one place, and [14.4](#xev-hot-and-dry) is about them.

(xev-max-stable-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s$, $t$ | place or station; year | | |
| $u$, $z$ | rank of a year's maximum, and $-1/\log u$ | $(0, 1)$, $\mathbb{R}_{+}$ | |
| $Z(s)$ | the maximum of a year on the unit Fréchet scale | $\mathbb{R}_{+}$ | |
| $Y_i(s)$, $T_i$ | shape and arrival time of storm $i$ | $\mathbb{R}_{\ge 0}$, $\mathbb{R}_{+}$ | |
| $W(s)$ | Gaussian field behind a Brown–Resnick storm | $\mathbb{R}$ | |
| $h$ | distance of two places | $\mathbb{R}_{+}$ | km |
| $\gamma(h)$; $\lambda$, $\kappa$ | variogram; reach and power | $\mathbb{R}_{\ge 0}$; $\mathbb{R}_{+}$, $(0, 2]$ | –; km, – |
| $\rho(h)$ | correlation in Schlather's model | $[0, 1]$ | |
| $\theta(h)$ | extremal coefficient | $[1, 2]$ | |
| $\chi$ | tail dependence, $2 - \theta$ | $[0, 1]$ | |
| $\Phi$ | standard normal distribution function | | |
| $T$ | return period | $(1, \infty)$ | year |
:::

The data, the fits and the drawing code are in GeoBench, in [`reports/xev-iberia-together/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-together). Source of the records: NOAA, GHCN-Daily.
