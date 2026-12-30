---
title: "14.4 · Compound events: hot and dry at once"
subtitle: "Extremes and events · extremes that happen together"
short_title: "14.4 Hot and dry at once"
description: "A summer that is hot and dry does more harm than a hot one and a dry one. How rare is it? We join heat and rain in Spain with one correlation, tell the return period of hot AND dry from that of hot OR dry, and watch what warming does to both."
label: "xev-hot-and-dry"
date: "2026-12-30"
keywords: ["extreme values", "compound events", "drought", "heatwave", "concurrent extremes", "joint return period", "AND return period", "OR return period", "copula", "soil moisture", "non-stationarity", "climate change", "Madrid", "Spain", "Iberia", "GHCN-Daily", "NumPyro"]
abbreviations:
  GHCN: Global Historical Climatology Network
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

The summer of 2022 in Madrid was the hottest but one, and the third driest, in 76 years. How rare is that? If you multiply the two chances, you get once in 470 years. But hot summers are often dry ones too: dry ground can't cool itself, and the same high brings the sun and keeps the rain away. With that link it's about once in 120 years, and the data allow anything from 40 to 470. We count such summers at 66 stations in Spain, and they come 1.7 times as often as by chance if each is 1 in 5. Then we let the climate warm. By the measures of 1965, nearly every summer in Madrid is now hot. So whether a summer is hot *and* dry is no longer decided by the heat. It's decided by the rain.

+++

(xev-hot-and-dry-problem)=
## The problem

A heatwave in a wet summer is unpleasant. A heatwave in a dry summer burns forests, empties reservoirs and kills crops. The harm comes from the two *together*, and people call that a **compound event**.

You know the type from the coast. A storm surge at low tide does nothing. A smaller one at high tide, with the river full, floods the town. If you only look at the surge, you miss it.

So we have two variables at one place, instead of one variable at two places. And two questions which sound alike and aren't:

- How often is a summer hot **and** dry?
- How often is it hot **or** dry?

### Running example: 76 summers in Madrid, and 65 more stations

The records are those of the chapter, NOAA's GHCN-Daily [@menne2012]. For each summer since 1950 we take two numbers:

- **heat**: the mean of the daily maxima from June to August
- **rain**: the sum from May to August. May counts because its rain is what the ground still has in June.

::::{figure}
:label: fig-xev-hot-and-dry-summers

:::{anywidget} figures/hot_and_dry.mjs
:css: figures/start.css

{
  "figure": "summers",
  "alt": "The 76 summers of Madrid, with the mean of the daily maxima across and the rain upwards. The dots fall from cool and wet to hot and dry. The summers since 1988 lie further to the right than those before. A corner at the bottom right marks the summers that are both hot and dry"
}
:::

Each dot is a summer. Move the two lines, and read how many summers land in the corner, and how many you'd expect by chance.
::::

(xev-hot-and-dry-idea)=
## The idea

**ELI5: the wet T-shirt.** On a hot day you put on a wet T-shirt, and it cools you, as long as it's wet. The sun's heat goes into drying the shirt and not into you. When the shirt is dry, all the heat is for you. The ground does the same. After a rainy spring the sun spends its energy on drying the soil and the plants. When nothing is left to dry, it heats the air.

So a lack of rain *makes* heat [@seneviratne2010]. And the two can share a cause: a high that sits over Spain for weeks brings a clear sky and no rain, and both numbers get extreme for the same reason. Either way they don't fall like two independent dice.

:::{prf:algorithm} How rare is a summer that is hot and dry?
:label: xev-hot-and-dry-alg

**Input:** heat and rain of each summer.

1. Give each its own law, and let it move with the climate ([Step 1](#xev-hot-and-dry-step-1)).
2. Join the two with a copula ([Step 2](#xev-hot-and-dry-step-2)).
3. Read the corner: *and*, or *or* ([Step 3](#xev-hot-and-dry-step-3)).
4. Compare the same corner in two climates ([Step 4](#xev-hot-and-dry-step-4)).

**Output:** a joint return period with its range, for a climate that you name.
:::

(xev-hot-and-dry-model)=
## The pieces

(xev-hot-and-dry-step-1)=
### Step 1: Two laws, in a climate that moves

These are means and sums over a whole season, not maxima. So we don't need a GEV. A normal law does for the heat $x_t$. Rain can't be below zero and has a longer upper tail, but its square root $r_t$ is close to normal. Both means may move along a line in time:

$$
\begin{aligned}
x_t &\sim \mathcal{N}(\mu_x + \beta_x t,\ \sigma_x^2) \\
r_t &\sim \mathcal{N}(\mu_r + \beta_r t,\ \sigma_r^2)
\end{aligned}
$$ (xev-hot-and-dry-eq-laws)

In Madrid the summers warm by 0.65 °C per decade (0.55 to 0.74). The rain goes down a bit, but its range includes no change at all.

:::{prf:assumption} The two laws move, the link stays
:label: xev-hot-and-dry-a1
:enumerator: A1

The means follow straight lines. The spreads and the correlation are the same in all years.
:::

(xev-hot-and-dry-step-2)=
### Step 2: One number for the link

Uses [Step 1](#xev-hot-and-dry-step-1).

With two normal laws, the Gaussian copula of [14.2](#xev-gaussian-copula) is just a bivariate normal with a correlation $\rho$. In Madrid it's $-0.43$ ($-0.57$ to $-0.25$): the less rain, the hotter.

It matters that the trend is taken out first. Otherwise $\rho$ would mix two things: that dry summers are hot, and that late summers are hot and a little drier.

::::{figure}
:label: fig-xev-hot-and-dry-map

:::{anywidget} figures/hot_and_dry.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Spain with the correlation of heat and rain at each station. It is strong and negative in much of the north and the interior, and near zero at some stations on the southern and eastern coasts, like Cádiz and Valencia"
}
:::

Tap the stations. Orange: dry summers are hot.
::::

It's negative at 61 of 66 stations, and $-0.35$ on average. The strongest is Lugo in green Galicia with $-0.66$, Toledo has $-0.63$. On the coast of Valencia and in Cádiz there's no link at all. That fits with the T-shirt. In Lugo there's water in the ground to lose. In Cádiz the sea decides about the heat, and the summer is dry every year anyway.

(xev-hot-and-dry-step-3)=
### Step 3: And, or

Uses [Step 2](#xev-hot-and-dry-step-2).

Let hot mean above $a$, with the return period $T_a$, and dry mean below $b$, with $T_b$. Then

$$
\begin{aligned}
\frac{1}{T_{\text{and}}} &= P(X > a,\ R < b) \\
\frac{1}{T_{\text{or}}} &= \frac{1}{T_a} + \frac{1}{T_b} - \frac{1}{T_{\text{and}}}
\end{aligned}
$$ (xev-hot-and-dry-eq-and-or)

::::{figure}
:label: fig-xev-hot-and-dry-periods

:::{anywidget} figures/hot_and_dry.mjs
:css: figures/start.css

{
  "figure": "periods",
  "alt": "The return period of hot and dry, and of hot or dry, against the strength of the link, when each by itself comes once in 10 years. Without a link, both come together once in 100 years. With the link of Madrid it is once in 35 years, and at least one of them comes once in 5.8 years"
}
:::

It starts with Madrid's link. Turn it down to zero, and up to one.
::::

Take a 1-in-10 heat and a 1-in-10 drought. Without a link they'd meet once in 100 years. With Madrid's link it's about once in 35 years (27 to 52). And at least one of the two comes every 5.8 years.

So the same summer can be a "35-year event" or a "6-year event", and both are right. **A joint return period without the word *and* or *or* means nothing.** Which one you need depends on what breaks: a power grid that fails in heat or in drought needs the *or*. A forest that burns when both meet needs the *and*.

And 2022? It had 34.1 °C and 21 mm:

| In the climate of 2022 | Once in … years |
|---|--:|
| at least that hot | 16 (8 to 37) |
| at least that dry | 29 (13 to 86) |
| both, if you multiply the chances | 470 (130 to 2,100) |
| **both, with the link** | **120 (40 to 470)** |

Look at the last range. You have 76 summers and you're asking about a corner with a handful of dots. The link makes the event four times as likely as the product, and the data allow a factor of ten in between. Both belong in the sentence that you write.

:::{dropdown} Code: the summers of Madrid, and how rare 2022 was

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS
from scipy.stats import multivariate_normal, norm

jax.config.update("jax_enable_x64", True)

# Madrid, El Retiro, from NOAA's GHCN-Daily
SOURCE = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000003195.csv"
days = pd.date_range("1950-01-01", "2025-12-31")
table = pd.read_csv(SOURCE, dtype=str)


def season(element, months):
    """The mean of a season's days in each year; missing where more than a tenth of them is missing."""
    seen = table[(table.ELEMENT == element) & table.Q_FLAG.isna()]
    x = pd.Series(seen.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(seen.DATE)).reindex(days)
    by_year = x[x.index.month.isin(months)].groupby(lambda d: d.year)
    return by_year.mean().where(by_year.count() >= 0.9 * by_year.size())


both = pd.DataFrame({"heat": season("TMAX", [6, 7, 8]), "rain": 123 * season("PRCP", [5, 6, 7, 8])}).dropna()
decade = jnp.asarray((both.index.to_numpy() - 1988) / 10)
y = jnp.stack([jnp.asarray(both.heat.to_numpy()), jnp.sqrt(jnp.asarray(both.rain.to_numpy()))], 1)


def summers(decade, y=None):
    at = numpyro.sample("at", dist.Normal(jnp.array([30.0, 9.0]), jnp.array([5.0, 4.0])).to_event(1))  # °C, √mm
    drift = numpyro.sample("drift", dist.Normal(0.0, 0.5).expand([2]).to_event(1))                     # per decade
    size = numpyro.sample("size", dist.HalfNormal(jnp.array([3.0, 5.0])).to_event(1))
    rho = numpyro.sample("rho", dist.Uniform(-1.0, 1.0))
    corr = jnp.array([[1.0, 0.0], [0.0, 1.0]]) + rho * jnp.array([[0.0, 1.0], [1.0, 0.0]])
    numpyro.sample("y", dist.MultivariateNormal(at + decade[:, None] * drift, jnp.outer(size, size) * corr), obs=y)


run = MCMC(NUTS(summers), num_warmup=500, num_samples=500, num_chains=2, chain_method="vectorized", progress_bar=False)
run.run(jax.random.key(0), decade, y)
p = {k: np.asarray(v) for k, v in run.get_samples().items()}
low, mid, high = np.quantile(p["rho"], [0.05, 0.5, 0.95])
print(f"{len(both)} summers, correlation of heat and rain {mid:.2f} ({low:.2f} to {high:.2f})")


def years(year, heat, rain):
    """How rare it is to be hotter, drier, and both, in the climate of a year: the return periods of each draw."""
    mean = p["at"] + p["drift"] * (year - 1988) / 10
    a, b = (heat - mean[:, 0]) / p["size"][:, 0], (np.sqrt(rain) - mean[:, 1]) / p["size"][:, 1]
    # P(X > a, Y < b) = P(-X < -a, Y < b), and -X and Y have the correlation -ρ
    joint = [multivariate_normal([0, 0], [[1, -r], [-r, 1]]).cdf([-i, j]) for i, j, r in zip(a, b, p["rho"])]
    return 1 / norm.sf(a), 1 / norm.cdf(b), 1 / np.array(joint)


heat, rain = both.loc[2022]
print(f"2022: {heat:.1f} °C and {rain:.0f} mm. One summer in ...")
for name, draws in zip(("hotter", "drier", "both"), years(2022, heat, rain)):
    low, mid, high = np.quantile(draws, [0.05, 0.5, 0.95])
    print(f"  {name}: {mid:.0f} years ({low:.0f} to {high:.0f})")
```

It samples with NUTS for half a minute. The numbers differ a little from the table, because the chain is shorter.
:::

(xev-hot-and-dry-step-4)=
### Step 4: Hot by whose measure?

Uses [Step 1](#xev-hot-and-dry-step-1) and [Step 3](#xev-hot-and-dry-step-3).

Up to now, hot meant hot for *its* year. But trees and reservoirs don't adjust to the trend. So we fix the lines. In the climate of 1965, 1 summer in 10 in Madrid was above 30.1 °C, and 1 in 10 had less than 42 mm. Now let the years go by:

::::{figure}
:label: fig-xev-hot-and-dry-warming

:::{anywidget} figures/hot_and_dry.mjs
:css: figures/start.css

{
  "figure": "warming",
  "alt": "The chance of a summer above 30.1 degrees, below 42 millimetres, and both, from 1950 to 2025 in Madrid. Hot goes from 2 to 98 percent. Dry goes from 9 to 16 percent. Both rises from 1 to 16 percent and meets the curve of dry at the end"
}
:::

Move along the years. The black curve is both at once.
::::

| Madrid | 1950 | 1965 | 1990 | 2025 |
|---|--:|--:|--:|--:|
| hot | 2 % | 10 % | 56 % | 98 % |
| dry | 9 % | 10 % | 12 % | 16 % |
| hot and dry | 0.6 % | 3 % | 10 % | 16 % |

In 1965, a hot and dry summer needed two pieces of bad luck. Since about 2015 it needs one. The black curve has reached the blue one: **practically every dry summer is now also a hot one.** The heat has stopped being the thing that decides.

That has a consequence that surprised me. If you want to know how many compound summers Madrid will have in 2050, a better forecast of the warming doesn't help you any more. You need the rain, and that's the part on which climate models agree least. Bevacqua and his colleagues found the same for most of the world's land [@bevacqua2022].

(xev-hot-and-dry-check)=
## Does it hold?

### Is the link real, or only Madrid's?

One station has a corner with a handful of dots. So we count at all 66 stations, with the trends removed:

| Hot and dry, each 1 summer in … | Seen, compared with chance | Gaussian copula says |
|---|--:|--:|
| 3 | 1.4 times (1.2 to 1.5) | 1.5 times |
| 5 | 1.7 times (1.5 to 2.1) | 1.8 times |
| 10 | 2.5 times (2.0 to 3.2) | 2.5 times |

It's above chance each time, and the copula with one number per station gets it right. So here, unlike for the rain of [14.2](#xev-gaussian-copula-step-4), a normal link will do. (Chance is counted at each station from its own hot and dry summers.) Zscheischler and Seneviratne find the same direction over most land: hot and dry come together more often than by chance, so treating them apart underrates the risk [@zscheischler2017].

### What about the whole of Spain?

Here nothing is fitted. For the 33 stations with enough early summers, hot and dry are the 1-in-5 lines of 1950 to 1979. Then we count stations:

::::{figure}
:label: fig-xev-hot-and-dry-shares

:::{anywidget} figures/hot_and_dry.mjs
:css: figures/start.css

{
  "figure": "shares",
  "alt": "Bars for each summer: the share of 33 stations that were hot, and the share that were hot and dry. Before 1985 most bars are low, with a few exceptions like 1950 and 1962. Since 2003 most stations are hot in most summers, and in some, like 2012 and 2022, more than 70 percent were both"
}
:::

Tap a year. The wide bars are hot stations, and the dark ones are both.
::::

| Mean share of stations | 1950 to 1979 | 2006 to 2025 |
|---|--:|--:|
| hot | 21 % | 86 % |
| dry | 20 % | 42 % |
| hot and dry | 7 % | 36 % |

In 2022, 83 % of the stations were both. And here the rain does change: its line in time goes down at 61 of the 66 stations. One station alone couldn't show that. But neighbours share their weather, so these aren't 61 separate witnesses. But I wouldn't draw that line into the future. The 1950s to the 1970s were wet decades in Spain, and a straight line through 76 years knows nothing about the next wet spell.

(xev-hot-and-dry-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-hot-and-dry-a1), straight lines | the warming speeds up | the last summers all above the line | a curve, [8.2](#xev-splines) |
| A1, one link for all years | the ground is dry every summer | $\rho$ goes towards zero in the late years | let $\rho$ move, if you have the data for it |
| the tails are normal | you ask about 1965 with the heat of 2022 | "once in three million years" | say "practically never", and not the number |
| a season is one number | a wet week in June, then nothing | a mean summer that burned | shorter windows, or soil moisture |
| two variables are enough | wind decides if it burns | dry and hot summers without fires | a third variable, and the matrix of 14.2 |

(xev-hot-and-dry-which)=
## Which one to use

| You want | Take |
|---|---|
| how rare a past compound event was | *and*, with the link, in the climate of that year |
| what to design for, if either one breaks it | *or* |
| what warming changes | fixed lines, and moving laws |
| two maxima at one place, like surge and rain | the same steps, with a GEV or GPD for each |
| more than two or three variables | [14.5](#xev-joint-flow), if you've a lot of data |

If you remember one thing: **two extremes with a common cause aren't two coincidences.** Multiply their chances, and you'll tell people that they're safe when they aren't.

All our copulas so far had one shape, chosen by us: normal, Gumbel, max-stable. In [14.5](#xev-joint-flow) we let a neural network choose the shape, and see how much data it wants for that.

(xev-hot-and-dry-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_t$, $X$ | mean of the daily maxima of a summer | $\mathbb{R}$ | °C |
| $r_t$, $R$ | square root of the rain from May to August | $\mathbb{R}$ | √mm |
| $t$ | year, from 1988 on | $\mathbb{R}$ | decade |
| $\mu_x$, $\mu_r$; $\beta_x$, $\beta_r$ | means in 1988; slopes | $\mathbb{R}$ | °C, √mm; per decade |
| $\sigma_x$, $\sigma_r$ | spread around the line | $\mathbb{R}_{+}$ | °C, √mm |
| $\rho$ | correlation of the two | $(-1, 1)$ | |
| $a$, $b$ | the lines for hot and for dry | $\mathbb{R}$ | °C, √mm |
| $T_a$, $T_b$ | return period of each by itself | $(1, \infty)$ | year |
| $T_{\text{and}}$, $T_{\text{or}}$ | return period of both, and of at least one | $(1, \infty)$ | year |
:::

The data, the fits and the drawing code are in GeoBench, in [`reports/xev-iberia-together/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-together). Source of the records: NOAA, GHCN-Daily.
