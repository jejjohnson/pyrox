---
title: "14.2 · A Gaussian copula, and where it fails"
subtitle: "Extremes and events · extremes that happen together"
short_title: "14.2 A Gaussian copula"
description: "A Gaussian copula joins 67 stations with one correlation matrix. We let it agree with the days at the 1-in-10 level, and ask it about rarer days. For heat it does well down to 1 day in 100. For heavy rain it promises shared storms that don't come."
label: "xev-gaussian-copula"
date: "2026-12-30"
keywords: ["extreme values", "copula", "Gaussian copula", "Gumbel copula", "tail dependence", "normal scores", "joint exceedances", "spatial extremes", "heatwave", "extreme rainfall", "Spain", "Iberia", "GHCN-Daily", "NumPyro", "pyrox-xtreme"]
abbreviations:
  GHCN: Global Historical Climatology Network
  GEV: generalised extreme-value distribution
  GP: Gaussian process
---

+++ {"part": "abstract"}

We want one law for all stations at once. The easy way is a copula: every station keeps its own law, and a multivariate normal says how they go together. We build it for 67 stations in Spain, let it agree with the record on 1-in-10 days, and then ask it about rarer ones. For hot days it's surprisingly good: at 30 to 75 km and 1 day in 100, it says that the neighbour joins in 47 % of the cases, and the record says 49 %. For wet autumn days it says 47 % too, and the record says 32 %. The other famous copula, Gumbel's, says 61 % both times and is wrong both times. The textbooks warn that a Gaussian copula makes extremes too lonely. Here it mostly doesn't. For rain it makes them too sociable. And 76 years of one pair of stations hardly tell you which copula is right.

+++

(xev-gaussian-copula-problem)=
## The problem

In [14.1](#xev-tail-dependence) we counted how often two stations are extreme on the same day. A count is honest, but it can't answer these:

- How likely is it that ten stations or more pass their 1-in-100 level on one day?
- What happens on a 1-in-1,000 day, when the record holds only a few of them?
- Can I draw 10,000 made-up summers for the whole country, to feed a fire or a hydrology model?

For that we need a law for all stations *together*. But we've put a lot of work into the law of each station alone: a GEV with a trend here, a GPD with a season there. We don't want to throw that away.

If you've done data assimilation, you know the trick already. Sea ice concentration isn't Gaussian, so you transform it until it is, do your optimal interpolation there, and transform back. It's called Gaussian anamorphosis. A Gaussian copula is the same trick, with one question added: **is the transformed field still Gaussian where it matters, in the corner?**

### Running example: Hot days and wet days at 67 stations

The same as in 14.1: NOAA's GHCN-Daily [@menne2012], 1950 to 2025, 67 stations in mainland Spain and the Balearic Islands. Heat is the maximum temperature in June, July and August, without the course of the season and the trend. Rain is the daily rain in September, October and November.

(xev-gaussian-copula-idea)=
## The idea

**ELI5: the orchestra.** Every musician can play their own part. That's the law of each station. But an orchestra is more than 67 people who can play: somebody has to say who comes in together with whom. That's the conductor, and that's the copula. You can keep the musicians and change the conductor.

Our first conductor is a multivariate normal. It knows one number for each pair, the correlation, and nothing else. So whatever it does with the loud moments follows from what it learned in the quiet ones.

:::{prf:algorithm} Join the stations with a normal
:label: xev-gaussian-copula-alg

**Input:** days at some stations, each with its own law.

1. Turn each value into a normal score ([Step 1](#xev-gaussian-copula-step-1)).
2. Find the correlation of each pair ([Step 2](#xev-gaussian-copula-step-2)).
3. Give it a shape in space, if you want places without a station ([Step 3](#xev-gaussian-copula-step-3)).
4. Go to a rarer level and compare with the days ([Step 4](#xev-gaussian-copula-step-4)).

**Output:** a law for all stations at once, and the level up to which you can trust it.
:::

(xev-gaussian-copula-model)=
## The pieces

(xev-gaussian-copula-step-1)=
### Step 1: Everybody gets a normal

Let $F_s$ be the law of station $s$ (or just its ranks, as here) and $\Phi$ the standard normal distribution function. The **normal score** of a value $y_s$ is

$$
z_s = \Phi^{-1}\bigl(F_s(y_s)\bigr)
$$ (xev-gaussian-copula-eq-score)

A station's median day gets $z = 0$, its 1-in-10 day $z = 1.28$ and its 1-in-100 day $z = 2.33$, however many degrees or millimetres that is. Every station is now standard normal by itself, by construction. (For rain that holds only at the wet end. Most autumn days are dry and share one rank. We only look at the wet end, so it does no harm.)

:::{prf:assumption} The link is normal
:label: xev-gaussian-copula-a1
:enumerator: A1

The scores of all stations *together* are multivariate normal, $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{R})$, with 1 on the diagonal of $\mathbf{R}$.
:::

A1 is the leap. With it, the density of a day splits into the musicians and the conductor:

$$
\begin{aligned}
\log p(\mathbf{y}) &= \underbrace{\textstyle\sum_{s} \log f_s(y_s)}_{\text{each station}} \\
&+ \underbrace{\log \frac{\mathcal{N}(\mathbf{z};\, \mathbf{0}, \mathbf{R})}{\prod_s \mathcal{N}(z_s;\, 0, 1)}}_{\text{the copula}}
\end{aligned}
$$ (xev-gaussian-copula-eq-split)

(xev-gaussian-copula-step-2)=
### Step 2: What the correlation decides

Uses [Step 1](#xev-gaussian-copula-step-1).

Two stations have one number, $\rho$. Turn it, and look at what happens to $\chi(q)$, the chance that the other station passes its level too:

::::{figure}
:label: fig-xev-gaussian-copula-dial

:::{anywidget} figures/gaussian_copula.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "The chance that the other station passes its level too, against the level, for a Gaussian and a Gumbel copula with the same rank correlation. They start together. With a correlation of 0.7 the Gaussian falls to 27 percent at 1 day in 100 and to 10 percent at 1 in 10,000, while the Gumbel stays at 58 percent"
}
:::

Two copulas that agree on ordinary days. Move the correlation.
::::

The blue curve always falls to zero, for every $\rho < 1$. In the words of 14.1, a Gaussian copula is asymptotically *independent*: $\chi = 0$ and $\bar\chi = \rho$ [@coles1999; @ledford1996].

The orange one is Gumbel's copula. It has one number too, $\theta \ge 1$, and it was made for extremes:

$$
\begin{aligned}
C(u, v) &= \exp\bigl\{-[a^{\theta} + b^{\theta}]^{1/\theta}\bigr\} \\
a &= -\log u, \quad b = -\log v \\
\chi &= 2 - 2^{1/\theta}
\end{aligned}
$$ (xev-gaussian-copula-eq-gumbel)

It never lets go: the curve goes flat. With $\rho = 0.7$, and a $\theta$ that gives the same rank correlation, the Gaussian says 27 % at 1 day in 100, and the Gumbel 58 %. On ordinary days you can't tell the two apart. **So a model that looks fine on ordinary days hasn't proved anything about the extreme ones.**

For our stations we don't use the rank correlation, but what we care about: we take the $\rho$, or the $\theta$, with which the copula agrees with the record at 1 day in 10. After that, each copula is on its own.

(xev-gaussian-copula-step-3)=
### Step 3: From pairs to a map

Uses [Step 2](#xev-gaussian-copula-step-2).

67 stations have 2,211 pairs, and so 2,211 correlations. If we want a place without a station, the correlation has to come from the position. That's a GP kernel on the normal scores, nothing more. We use one with two ranges:

$$
\rho(h) = w\, e^{-h / a} + (1 - w)\, e^{-h / b}
$$ (xev-gaussian-copula-eq-kernel)

::::{figure}
:label: fig-xev-gaussian-copula-apart

:::{anywidget} figures/gaussian_copula.mjs
:css: figures/start.css

{
  "figure": "apart",
  "alt": "The correlation of each pair of stations against its distance. The dots fall from about 0.9 to 0.2 over 1000 kilometres, in a wide cloud around one curve. Most pairs of Málaga lie far below the curve for hot days, with values below zero even at short distances"
}
:::

Every dot is a pair. It starts with Málaga. Tap other stations, and switch to rain.
::::

The curve is right on average, and wrong for almost everybody. The dots scatter around it by 0.22 for heat and 0.16 for rain. And Málaga breaks it: with all 8 stations within 200 km, its correlation for hot days is *below* zero. We've met the reason in [14.1](#xev-tail-dependence-step-4), the wind that blows from the land. A kernel that knows only the distance can't say "close, but on the other side of the mountains". That's the point where you'd add the distance to the coast, or the height, to the kernel.

:::{prf:assumption} Distance is enough
:label: xev-gaussian-copula-a2
:enumerator: A2

If we use the curve and not the pairs: two pairs with the same distance have the same correlation.
:::

:::{dropdown} Code: a Gaussian copula for eight stations, with its kernel

```python
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from gaussx_linalg import logdet, solve_matrix
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.primitives import two_range_correlation
from scipy.stats import norm

jax.config.update("jax_enable_x64", True)

# code at NOAA, latitude, longitude
STATIONS = {
    "Madrid": ("SP000003195", 40.41, -3.68), "Toledo": ("SPE00120566", 39.88, -4.05),
    "Salamanca": ("SPE00120422", 40.96, -5.66), "Valladolid": ("SPE00120602", 41.70, -4.85),
    "Ciudad Real": ("SPE00120035", 38.99, -3.92), "Albacete": ("SP000008280", 38.95, -1.86),
    "Badajoz": ("SP000004452", 38.88, -6.83), "Córdoba": ("SP000008410", 37.84, -4.85),
}
SOURCE = "https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{}.csv"
days = pd.date_range("1980-01-01", "2025-12-31")


def summer(code):
    """The ranks of a station's hot days from 1980 on, without the course of the summer and the trend."""
    table = pd.read_csv(SOURCE.format(code), dtype=str)
    seen = table[(table.ELEMENT == "TMAX") & table.Q_FLAG.isna()]
    x = pd.Series(seen.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(seen.DATE)).reindex(days)
    x = x[x.index.month.isin([6, 7, 8])]
    a, b = (x.index.dayofyear - 196) / 46, (x.index.year - 2003) / 23
    basis, there = np.stack([np.ones(len(a)), a, a**2, b, b**2], 1), x.notna().to_numpy()
    x = x - basis @ np.linalg.lstsq(basis[there], x[there], rcond=None)[0]
    return x.rank() / (x.count() + 1)


u = pd.DataFrame({name: summer(code) for name, (code, _, _) in STATIONS.items()}).dropna().to_numpy()
z = jnp.asarray(norm.ppf(u))  # the normal scores

lat, lon = np.radians([s[1] for s in STATIONS.values()]), np.radians([s[2] for s in STATIONS.values()])
half = np.sin((lat[:, None] - lat) / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
km = jnp.asarray(2 * 6371 * np.arcsin(np.sqrt(half)))


def copula(n, cov):  # the days, and the mean of z zᵀ over them: all that a normal law needs
    share = numpyro.sample("share", dist.Beta(1, 3))                  # of the short range
    short = numpyro.sample("short", dist.LogNormal(jnp.log(30.0), 1.0))    # km
    extra = numpyro.sample("extra", dist.LogNormal(jnp.log(600.0), 0.7))   # km
    corr = two_range_correlation(km, share, short, short + extra) + 1e-6 * jnp.eye(len(km))
    corr = lx.MatrixLinearOperator(corr, lx.positive_semidefinite_tag)
    numpyro.factor("z", -0.5 * n * (logdet(corr) + jnp.trace(solve_matrix(corr, cov))))


run = MCMC(NUTS(copula), num_warmup=500, num_samples=500, num_chains=2, chain_method="vectorized", progress_bar=False)
run.run(jax.random.key(0), len(z), z.T @ z / len(z))
p = {k: v.mean() for k, v in run.get_samples().items()}
corr = two_range_correlation(km, p["share"], p["short"], p["short"] + p["extra"])
made = jax.random.multivariate_normal(jax.random.key(1), jnp.zeros(len(km)), corr, (400_000,))

print(f"{len(z)} days, correlation from {corr.min():.2f} to {jnp.sort(corr.ravel())[-len(km) - 1]:.2f}")
for q in (0.9, 0.99):
    for many in (1, 4, 8):
        seen = ((u > q).sum(1) >= many).mean()
        says = ((made > norm.ppf(q)).sum(1) >= many).mean()
        print(f"1 day in {1 / (1 - q):.0f}, at {many} or more of the 8 stations: {100 * seen:.2f} % of the days, copula {100 * says:.2f} %")
```

It takes the days on which all eight stations have a value, so $\mathbf{R}$ is learned from all days at once and not only at the 1-in-10 level. It prints that at 1 day in 100, four stations or more pass their level on 0.77 % of the days, and the copula says 0.75 %. With all eight at once on 1-in-10 days, it says a bit too much: 2.3 % against 1.8 %.
:::

(xev-gaussian-copula-step-4)=
### Step 4: Go up, and compare

Uses [Step 2](#xev-gaussian-copula-step-2).

Now the test. Both copulas agree with the record at 1 day in 10. What do they say when the days get rarer?

::::{figure}
:label: fig-xev-gaussian-copula-against

:::{anywidget} figures/gaussian_copula.mjs
:css: figures/start.css

{
  "figure": "against",
  "alt": "The chance that the other station passes its level too, against the level, for wet days and stations 30 to 75 kilometres apart. The days fall fastest, to 32 percent at 1 day in 100. The Gaussian copulas say 47 percent and the Gumbel copulas 61 percent. For hot days, the Gaussian copulas go through the dots down to about 1 day in 200"
}
:::

Move the level. Start with rain, then switch to heat, and then try other distances. (At five stations in the dry southeast and south, even a 1-in-5 autumn day is a dry one, so don't read much into the left end for rain.)
::::

| 1 day in 100 | Heat, days | Gaussian | Gumbel | Rain, days | Gaussian | Gumbel |
|---|--:|--:|--:|--:|--:|--:|
| up to 30 km | 65 % | 60 % | 71 % | 54 % | 67 % | 77 % |
| 30 to 75 km | 49 % | 47 % | 61 % | 32 % | 47 % | 61 % |
| 75 to 150 km | 38 % | 39 % | 51 % | 20 % | 34 % | 49 % |
| 150 to 250 km | 29 % | 29 % | 43 % | 11 % | 23 % | 37 % |
| 250 to 400 km | 17 % | 18 % | 30 % | 5 % | 13 % | 25 % |
| 400 to 600 km | 10 % | 10 % | 20 % | 3 % | 8 % | 17 % |

(These are means over the pairs. 14.1 pools their days, so two of the numbers there differ by a point.)

For **heat**, the Gaussian copula is right within a few points at every distance, although it learned from days that are ten times more common. The Gumbel copula promises too much company everywhere.

For **rain**, both promise too much. Already the Gaussian, the one that lets go, doesn't let go fast enough. At 150 to 250 km it says twice what we see. I expected it the other way round, because the usual warning is that a Gaussian copula makes extremes too lonely. But remember what we matched. A 1-in-10 autumn day is probably a front, which wets a large part of the country. A 1-in-100 day is more often a smaller storm. Then the copula has learned how sociable *fronts* are, and we asked it about *storms*. We haven't checked it on weather maps, but it would explain the numbers.

(xev-gaussian-copula-check)=
## Does it hold?

### Ten stations on one day

This is the question that needs the whole matrix. How often do at least 10 of the 67 stations pass their level on the same day?

::::{figure}
:label: fig-xev-gaussian-copula-crowds

:::{anywidget} figures/gaussian_copula.mjs
:css: figures/start.css

{
  "figure": "crowds",
  "alt": "The share of days on which at least so many of the 67 stations pass their 1-in-100 level, for rain. The days start above the copula for one station and fall below it from five stations on. Ten stations or more happen on 1 day in 149 in the record and 1 in 66 with the copula"
}
:::

The vertical axis goes in steps of ten. Switch between rain and heat, and raise the level.
::::

For heat at 1 day in 100, ten stations or more come once in 59 days in the record, and once in 62 with the copula. That's a good result for a model that knows only pairs.

For rain it's once in 149 days, against once in 66. The copula makes large wet days more than twice as common as they are. And look at the left side of the figure: on 22 % of the days, *at least one* station has a 1-in-100 day, and the copula says 18 %. It's the same mistake seen twice. In the real autumn the heavy rain falls here today and there tomorrow. The copula puts too many of them on the same day. If you plan fire engines, it matters which one you believe: many small calls or a few huge ones.

### Is it still right further up?

For heat, not quite. At 1 day in 500, the record is below the Gaussian at every distance. At 30 to 75 km it says 33 %, with a range from 21 to 38 %, and the copula says 40 %. So the hottest days of all seem to let go a bit faster than the normal does. But that's the count of few heatwaves, so I'd say "maybe". It's one more reason to write the level next to the number.

### Can one pair tell you which copula is right?

You have two stations and 76 years. Can the data choose between a Gaussian and a Gumbel copula? We made records with one of them, both with the same share of common 1-in-10 days, and let the likelihood choose. It looks at the days on which both pass, and at the lower of the two ranks. The pair is a close one, with a correlation of 0.92:

::::{figure}
:label: fig-xev-gaussian-copula-tell

:::{anywidget} figures/gaussian_copula.mjs
:css: figures/start.css

{
  "figure": "tell",
  "alt": "How often the right copula wins, against the length of the record. 56 percent with 10 summers, 67 percent with 76, and 90 percent with 600"
}
:::

A coin gets 50 %.
::::

With 76 summers the right copula wins in 67 % of the cases. For 90 % you need 600 summers. By this test one pair can't answer the question. That's why the comparison above pools many pairs, from 19 in the closest class to 631 in the furthest. (The test counts 30 independent days per summer, since hot days come in rows.)

(xev-gaussian-copula-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-gaussian-copula-a1), the link is normal | the extremes stay together | too few shared extremes in the model | a max-stable law, [14.3](#xev-max-stable) |
| A1 again | ordinary and extreme days have different causes, like fronts and storms | too *many* shared extremes in the model | match it at a higher level, or split the days by their cause |
| [A2](#xev-gaussian-copula-a2), distance is enough | a coast, a mountain range | a wide cloud around the curve | more inputs in the kernel |
| the matrix is one that can exist | each pair gets its own $\rho$ | negative eigenvalues (we had to lift 12 to 14 of the 67) | fit all stations at once, as in the code |
| the days are alike | a season or a trend is left | everything goes together | see [the trap in 14.1](#xev-tail-dependence-trap) |

(xev-gaussian-copula-which)=
## Which one to use

| You want | Take |
|---|---|
| made-up days for many places, at levels that you can check | a Gaussian copula, checked at those levels |
| the same, for hot days in Spain up to about 1 day in 100 | this one, it did well. At 1 in 200 it's up to 3 points too high |
| shared cloudbursts | not a copula that learned from wet days. Learn it from the storms |
| yearly maxima, and a rare year for many places | [14.3](#xev-max-stable), and compare it with this one |
| two variables at one place | the same copula, with one $\rho$: [14.4](#xev-hot-and-dry) |

If you remember one thing: **a copula learns from the days that you show it. Check it at the level you'll use it for.**

There's a family of laws that is made for shared extremes, with a theorem behind it, as the GEV has one for a single station. It's the grown-up version of Gumbel's copula, and [14.3](#xev-max-stable) puts it on the map.

(xev-gaussian-copula-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_s$, $\mathbf{y}$ | value of a day at station $s$, and at all stations | $\mathbb{R}$, $\mathbb{R}^{S}$ | °C or mm |
| $F_s$, $f_s$ | distribution function and density of station $s$ | | |
| $\Phi$ | standard normal distribution function | | |
| $z_s$, $\mathbf{z}$ | normal scores | $\mathbb{R}$, $\mathbb{R}^{S}$ | |
| $\mathbf{R}$, $\rho$ | correlations of the scores | $\mathbb{R}^{S \times S}$, $(-1, 1)$ | |
| $h$; $a$, $b$ | distance; short and long range of the kernel | $\mathbb{R}_{+}$ | km |
| $w$ | share of the short range | $[0, 1]$ | |
| $C(u, v)$ | copula, the joint distribution function of two ranks | $[0, 1]$ | |
| $a$, $b$ in the Gumbel copula | $-\log u$ and $-\log v$ | $\mathbb{R}_{+}$ | |
| $\theta$ | how strong a Gumbel copula is, 1 for independent | $[1, \infty)$ | |
| $q$, $\chi(q)$, $\chi$, $\bar\chi$ | level, and the measures of [14.1](#xev-tail-dependence-step-3) | | |
:::

The data, the fits and the drawing code are in GeoBench, in [`reports/xev-iberia-together/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-together). Source of the records: NOAA, GHCN-Daily.
