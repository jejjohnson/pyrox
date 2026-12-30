---
title: "3.1 · Thresholds: constant, quantile, seasonal, rolling"
subtitle: "Extremes and events · getting the extremes out"
short_title: "3.1 Thresholds"
description: "Keep every day above a line, and València gives you 319 days of heavy rain and not 88. But which line? The 99th percentile is 26 mm or 78 mm, depending on which days you count. A line for each month asks another question than one line for all. And a rolling line can throw away the largest storms without telling you."
label: "xev-thresholds"
date: "2026-12-30"
keywords: ["extreme values", "threshold", "peaks over threshold", "percentile", "wet days", "seasonal threshold", "rolling window", "marine heatwave", "return level", "GPD", "València", "rainfall", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GPD: generalised Pareto distribution
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

So far we kept one value per block, the largest. Now we keep every day above a line. In València that gives 319 days of heavy rain, where the yearly maximum has 88. The hard part is to say where the line goes. We try four kinds on the same 88 years: one amount, a percentile, a line for each season or month, and a line that rolls along with the weather. The same words, "the 99th percentile", give 26 mm or 78 mm. A line for each month finds the storms that are rare for July, and leaves out a day in October with 58 mm. A line that rolls over 15 days calls a tenth of a millimetre extreme. For the storm that comes once in 100 years, the *kind* of line matters less than its *height*, and on simulated records the rolling one does worst.

+++

(xev-thresholds-problem)=
## The problem

In [1.2](#xev-normal-tail) we kept the wettest day of each year in València. Look at what that does to 1989. On 4 September it rained 134.4 mm, and that's the day we kept. But 1989 had ten more days with heavy rain, one of them with 63.5 mm. All gone. And 2024 gave us 23.0 mm, because every year has a wettest day, also a dry one.

So why not keep every day that's above some line? It's what you'd do with a wave buoy: every hour above 4 m is a storm. **But where do you put the line, and should it stay where it is?**

### Running example: 88 years of rain in València

It's the record of [1.2](#xev-normal-tail) again, 1938 to 2025, but this time with all 31,812 days and not only the largest.

::::{figure}
:label: fig-xev-thresholds-record

:::{anywidget} figures/thresholds.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1938 to 2025, every day with rain in grey. With the first button, the wettest day of each year is dark: 88 dots between 19 and 263 millimetres. With the second, all days above an orange line are blue. With the line at 26 millimetres that's 327 days, and a slider moves the line from 10 to 100"
}
:::

Every day with rain in grey. Switch from the wettest day of each year to every day above a line, and move the line.
::::

At 10 mm you keep 1,072 days, and most of them are ordinary rain. At 80 mm you keep 39 days, and 56 of the 88 years have none. There's no height where the figure tells you "here".

:::{aside}
**Where the data is from.** The days are NOAA's [@menne2012]. 330 days are missing, all of them since 2000, a few in most months. Remember them for [Step 3](#xev-thresholds-step-3).
:::

(xev-thresholds-idea)=
## The idea

**ELI5: the mark on the door.** You want to find the tall people in a school, so you make a mark on the door at 1.80 m. You find some teachers and a few teenagers. That's the right mark if you worry about their heads. But if you want to know which children are tall *for their age*, each class needs its own mark. And if you only compare everybody with the two people next to them in the queue, somebody is always "tall", also among the smallest.

The three marks are three kinds of threshold. **One line finds what is large. A line for each season finds what is unusual for the date. A line that rolls finds what is unusual for this week.**

:::{prf:algorithm} Put a line over a record
:label: xev-thresholds-alg

**Input:** a daily record, and a question.

1. If the question has an amount in it ("when does the drain overflow?"), use that amount.
2. If not, choose a percentile, and say of which days ([Step 1](#xev-thresholds-step-1)).
3. If the question is about the date, use a line for each season, month or date ([Step 2](#xev-thresholds-step-2)).
4. If the climate moves, let the line follow it slowly. Count how many days it's made of, and look for days without a line ([Step 3](#xev-thresholds-step-3)).
5. Look at what the line leaves out.

**Output:** the days above the line, and by how much they pass it.
:::

(xev-thresholds-model)=
## Where the line goes

Let $x_t$ be the rain of day $t$ and $u_t$ the line on that day. We keep the days with $x_t > u_t$, and of each one the **excess**

$$
e_t = x_t - u_t
$$ (xev-thresholds-eq-excess)

With one line for all days, $u_t = u$.

(xev-thresholds-step-1)=
### Step 1: A percentile, but of which days?

Nobody knows if 26 mm is a lot, but everybody understands "one day in a hundred". So the line is often a percentile. The line at the 99th percentile is the $u$ with

$$
\Pr(x_t > u) = 1 - q, \qquad q = 0.99
$$ (xev-thresholds-eq-quantile)

It looks like we've avoided the choice. We haven't: it's hidden in the word "days". In València it rains at least 1 mm on one day in eight. Do the dry days count?

::::{figure}
:label: fig-xev-thresholds-heaps

:::{anywidget} figures/thresholds.mjs
:css: figures/start.css

{
  "figure": "heaps",
  "alt": "The share of days that pass an amount of rain, on an axis in steps of ten. The curve of all days crosses 1 per cent at 26.5 millimetres and the curve of wet days at 78.5. A slider moves the percentile from 90 to 99.5"
}
:::

The same percentile on two heaps of days. Move the slider and compare the two amounts.
::::

| Percentile | Of all days | Days above | Of wet days | Days above |
|---|--:|--:|--:|--:|
| 90th | 1.7 mm | 3,162 | 23.7 mm | 389 |
| 95th | 6.2 mm | 1,585 | 36.7 mm | 194 |
| 99th | **26.5 mm** | 319 | **78.5 mm** | 39 |

**The same label, and a factor of three to fourteen between the amounts.** Both are used in papers. The percentile of all days gives you a number of events that you know in advance, 1 % of the days. The percentile of wet days depends on how often it drizzles. If you call a day wet from 0.1 mm and not from 1 mm, the 99th percentile falls from 78.5 to 65.8 mm, and not a single storm has changed. In a climate where the light rain disappears, this line rises by itself, and that has confused more than one trend [@schar2016].

We take all days from here on. If you read "the 99th percentile" somewhere, ask of which days.

:::{dropdown} Code: the record, and one line

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.extraction import quantile_threshold, rolling_threshold, seasonal_threshold, temporal_threshold
from pyrox_xtreme.primitives import gpd_survival

jax.config.update("jax_enable_x64", True)

# every day in València, from NOAA's GHCN-Daily. A day without a reading becomes NaN
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(table.DATE))
rain = rain.reindex(pd.date_range("1938-01-01", "2025-12-31"))
rain = xr.DataArray(rain.to_numpy(), coords={"time": rain.index.to_numpy()}, dims="time")

for name, days in {"all days": rain, "wet days": rain.where(rain >= 1.0)}.items():
    u = quantile_threshold(days, 0.99)
    print(f"the 99th percentile of {name}: {u:.1f} mm, {(rain > u).sum().item()} days above")
```
:::

(xev-thresholds-step-2)=
### Step 2: A line that knows the date

With one line, 120 of the 319 days come in September and October, and 5 in July. If you plan drains for the city, that's what you want. But 25 mm in July does something else than 25 mm in October: the ground is dry and hard, and nobody expects it. So take the percentile inside each group of days, for example each month $M(t)$:

$$
\begin{aligned}
& u_t = \text{the } q\text{-quantile of} \\
& \quad \{ x_s : M(s) = M(t) \}
\end{aligned}
$$ (xev-thresholds-eq-monthly)

::::{figure}
:label: fig-xev-thresholds-season

:::{anywidget} figures/thresholds.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "All days of 88 years against the date, on an axis in steps that multiply, with a line that 99 per cent of the days stay below. With four seasons the line has four steps, from 15 millimetres in summer to 42 in autumn. With twelve months it goes from 7.5 in July to 59 in October. With each date alone it jumps wildly between 0.2 and 170. With 15 days on each side of the date it's a smooth curve from 8 in July to 60 in October"
}
:::

All years on top of each other. Go through the four buttons, and point at a date.
::::

| Line | Goes from … to | Days above | Wettest day that it leaves out |
|---|--:|--:|--:|
| constant | 26.5 mm | 319 | 26.4 mm |
| four seasons | 14.6 to 41.6 mm | 319 | 41.4 mm |
| twelve months | 7.5 to 58.7 mm | 325 | 58.7 mm |
| dates, 15 days around | 8.0 to 59.8 mm | 309 | 57.1 mm |
| each date alone | 0.2 to 170 mm | 363 | **169.0 mm** |

They keep nearly the same *number* of days, about 1 %. But they're different days: only 239 of the 325 days above the monthly line are also above the constant one. **The line didn't become better, the question changed**, from "how much rain?" to "how unusual for the date?".

Three things to look at in the figure:

- **Four seasons are too coarse here.** Autumn has one line, at 41.6 mm. October alone would be at 58.7 mm, and November at 33.6 mm.
- **The months have edges.** 40 mm is extreme on 30 September and ordinary on 1 October. The smooth line doesn't have this problem. It takes the days of *all years* that are at most 15 days away from the date. Marine heatwaves are defined like this, with the 90th percentile and 5 days on each side [@hobday2016].
- **Each date alone is a trap.** On 11 October 1938 it rained 169.0 mm, the fourth-wettest day of the record. This line leaves it out! Another storm came on the same date in 2007, with 178.2 mm, so the first one isn't above the 99th percentile of the 11ths of October.

The last one is simple arithmetic, and it comes back in the next step.

:::{important} How many days make a percentile
With $n$ days, only the $(1 - q)(n - 1)$ largest can be above the line, rounded up. When

$$
n \le 1 + \frac{1}{1 - q}
$$ (xev-thresholds-eq-enough)

that's **one** day: the largest, whatever its size. For $q = 0.99$ you need more than 101 days, and for a line that you trust many times that.
:::

One date in 88 years has 88 days. A month has 2,700.

:::{dropdown} Code: a line for each season, month and date

```python
lines = {
    "constant": xr.full_like(rain, quantile_threshold(rain, 0.99)),
    "seasons": seasonal_threshold(rain, 0.99),
    "months": temporal_threshold(rain, 0.99, "time.month"),
    "each date alone": temporal_threshold(rain, 0.99, "time.dayofyear"),
}
# the smooth line: 31 days around each date, of all years
near = rain.rolling(time=31, center=True).construct("near")
smooth = near.groupby("time.dayofyear").quantile(0.99, dim=["time", "near"])
lines["dates, 15 days around"] = smooth.sel(dayofyear=rain.time.dt.dayofyear).drop_vars("quantile")

for name, u in lines.items():
    print(f"{name}: {(rain > u).sum().item()} days above, the wettest one left out had {rain.where(rain <= u).max().item():.1f} mm")
```
:::

(xev-thresholds-step-3)=
### Step 3: A line that follows the weather

The fourth kind takes the $w$ days around $t$ in the *same* year, and moves on with them:

$$
\begin{aligned}
& u_t = \text{the } q\text{-quantile of} \\
& \quad \{ x_s : |s - t| \le w/2 \}
\end{aligned}
$$ (xev-thresholds-eq-rolling)

It's popular because it needs no calendar and follows everything: the season, a wet year, the climate.

::::{figure}
:label: fig-xev-thresholds-rolling

:::{anywidget} figures/thresholds.mjs
:css: figures/start.css

{
  "figure": "rolling",
  "alt": "Three years of daily rain, 1970 to 1972, with a rolling line. With a window of 15 days the line jumps up and down with every shower, up to 134 millimetres. With 91 days it's a staircase that hides a day of 98 millimetres. With 365 days it stays between 9 and 57, and with 10 years it's almost flat at 28"
}
:::

Three years of rain with a rolling 99th percentile. Start with 15 days, then make the window longer, and move through the years.
::::

With 15 days the line follows every shower. **It keeps 1,649 days, the smallest with 0.1 mm, and it leaves out 95.0 mm on 5 October 1971**, because the next day had even more. That's {eq}`xev-thresholds-eq-enough` again: 15 days are fewer than 101, so the only day that can be above the line is the wettest of its fortnight. This isn't a threshold any more. It finds local peaks.

:::{warning} The window of 15 days is the default
`rolling_threshold(rain, 0.95)` uses 15 days. For the 95th percentile you need more than 21, so here too you get the wettest day of each fortnight, and exactly the same 1,649 days.
:::

| Window | Days above | Smallest | Days over 50 mm that it leaves out, of 108 |
|---|--:|--:|--:|
| 15 days | 1,649 | 0.1 mm | 16 |
| 31 days | 969 | 0.1 mm | 19 |
| 91 days | 329 | 0.8 mm | 31 |
| 365 days | 334 | 12.0 mm | 4 |
| 10 years | 297 | 22.7 mm | 9 |

And why does the line of 10 years leave out nine large days? Look for the 172.4 mm of 3 May 2022. The line isn't above it. **There is no line.** A window that's centred on 2022 needs days until 2027. Every rolling line ends half a window before the record does (we let it go on until a tenth of the window is missing), and the newest storm is usually the one that people ask about.

**Gaps do the same, and it's worse.** By default, `rolling_threshold` wants every day of the window. Since 2000 a few days are missing in most months. With a window of 91 days, 89 % of the days since 2000 have no line, and with 365 days all of them. Then `rain > line` compares with `NaN`, and that's `False`. No error and no warning, just a record that seems to have no extremes after 2000. Set `min_periods`, as we do in the code, and count the days without a line.

:::{dropdown} Code: a rolling line, and the days without one

```python
large = rain > 50
for window in (15, 91, 365, 3650):
    u = rolling_threshold(rain, 0.99, window, min_periods=int(0.9 * window))
    lost = (large & ~(rain > u)).sum().item()
    print(f"{window} days: {(rain > u).sum().item()} above, {lost} of {large.sum().item()} large days left out, {u.isnull().sum().item()} days without a line")

careless = rolling_threshold(rain, 0.99, 91)
print(f"without min_periods, {careless.sel(time=slice('2000', None)).isnull().mean().item():.0%} of the days since 2000 have no line")
```

The windows of ten years take a few seconds and a few hundred MB.
:::

**So when is a rolling line good?** When the climate moves and the question moves with it: which days are hot for *today's* summers? Then the window must be years long. In València the heavy rain hasn't moved. The constant line has 3.4 days a year above it before 1982 and 3.9 after, and that's well within chance ($p = 0.33$). So there's nothing to follow, and the line of ten years ends up at 21 to 37 mm, close to the constant one. A smoother way to let the line move is a regression, in [3.4](#xev-quantile-regression).

(xev-thresholds-step-4)=
### Step 4: From the days above to the storm of 100 years

What do we do with 319 excesses? There's a law for them, as the GEV is for maxima. Above a high line, the excess follows a **generalised Pareto distribution** (GPD) with a scale $\sigma$ and a shape $\xi$ [@davison1990; @coles2001]:

:::{prf:assumption} The excesses are alike
:label: xev-thresholds-a1
:enumerator: A1

Every excess $e_t$ has the same GPD, on whatever day it comes. Its chance to pass $e$ is

$$
S(e) = \left[ 1 + \xi \, \frac{e}{\sigma} \right]^{-1/\xi}
$$ (xev-thresholds-eq-gpd)
:::

:::{prf:assumption} The days are independent
:label: xev-thresholds-a2
:enumerator: A2

A day above the line says nothing about the next one.
:::

The shape $\xi$ is that of the GEV: positive means that there's no ceiling. [5.1](#xev-gpd) is about this law. Here we only need it to see what the line does. If a day is above its line with probability $p$, the number of days with more than $z$ that you expect in a year is

$$
\Lambda(z) = 365.25 \; p \; \frac{1}{N} \sum_{t=1}^{N} S(z - u_t)
$$ (xev-thresholds-eq-rate)

for an amount $z$ above all the lines. The amount that comes once in $T$ years has $\Lambda(z_T) = 1/T$. **This works for every kind of line**, and with a constant one the mean disappears, since all $u_t$ are the same.

With the priors of [1.2](#xev-normal-tail), $\sigma \sim \mathrm{HalfNormal}(50)$ in mm and $\xi \sim \mathcal{N}(0, 0.2^2)$, we get:

| What we keep | Days | Once in 100 years | 90 % range |
|---|--:|--:|--:|
| *the wettest day of each year ([1.2](#xev-normal-tail))* | *88* | *261 mm* | *203 to 376 mm* |
| constant line, 26.5 mm | 319 | 280 mm | 215 to 401 mm |
| a line for each season | 319 | 274 mm | 207 to 399 mm |
| a line for each month | 325 | 264 mm | 201 to 383 mm |
| dates, 15 days around | 309 | 254 mm | 196 to 364 mm |
| rolling, 365 days | 334 | 277 mm | 211 to 401 mm |

It's the same answer five times. The storm of 1956, with 262.6 mm, is about a storm of 100 years for all of them. And with 319 days the range isn't any narrower than with 88! The largest storms carry the information about the tail, and they were already in the yearly maxima.

Now keep the line constant and change its **height**:

| Line | Days | Once in 100 years | 90 % range | Shape $\xi$ |
|---|--:|--:|--:|--:|
| 10 mm | 1,072 | 319 mm | 251 to 422 mm | 0.32 |
| 20 mm | 496 | 306 mm | 233 to 431 mm | 0.30 |
| 30 mm | 255 | 252 mm | 200 to 348 mm | 0.18 |
| 40 mm | 162 | 248 mm | 197 to 350 mm | 0.16 |
| 60 mm | 75 | 231 mm | 193 to 314 mm | 0.04 |

**The height moves the answer more than the kind of line does**, from 319 to 231 mm. It should be flat if [A1](#xev-thresholds-a1) held at every height. How to choose the height is [5.2](#xev-picking-threshold).

:::{dropdown} Code: the 100-year storm from any line

```python
def heavy_days(excess, days):
    p = numpyro.sample("p", dist.Beta(0.5, 0.5))  # the chance that a day is above its line
    scale = numpyro.sample("scale", dist.HalfNormal(50.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("many", dist.Binomial(days, p), obs=excess.size)
    numpyro.sample("excess", GeneralizedParetoDistribution(scale, shape), obs=excess)


def once_in(T, line, draws, levels=jnp.geomspace(60.0, 2000.0, 200)):
    u, share = np.unique(line, return_counts=True)  # the values of the line, and their share of the days
    u, share = jnp.asarray(u), jnp.asarray(share / share.sum())

    def one(d):
        passed = 365.25 * d["p"] * gpd_survival(levels[:, None] - u, d["scale"], d["shape"]) @ share
        return jnp.interp(jnp.log(T), -jnp.log(passed), levels)

    return jax.lax.map(one, draws)


for name in ("constant", "months"):
    seen = (rain.notnull() & lines[name].notnull()).values
    x, u = rain.values[seen], lines[name].values[seen]
    excess = jnp.asarray((x - u)[x > u])
    start = {"p": 0.01, "scale": excess.mean(), "shape": 0.1}
    kernel = NUTS(heavy_days, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), excess, x.size)
    low, middle, high = np.quantile(once_in(100.0, u, run.get_samples()), [0.05, 0.5, 0.95])
    print(f"{name}: {excess.size} days, once in 100 years {middle:.0f} mm ({low:.0f} to {high:.0f})")
```

The page's numbers come from a grid, so yours can differ by a few mm.
:::

(xev-thresholds-test)=
## Does it hold?

### Is each month treated fairly?

For the whole year, the constant line and the monthly one agree. For a single month they can't. Take the law of each, and ask for the amount that a *given* month passes once in 10 years. In 88 years every month should pass its own amount about 9 times.

::::{figure}
:label: fig-xev-thresholds-months

:::{anywidget} figures/thresholds.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "Bars for the twelve months: in how many of 88 years the month passed its 10-year amount. With one line for all days, July has none, October has 22, and April 3, where 8.8 are expected and chance allows 4 to 14. With a line for each month all bars are between 5 and 14"
}
:::

How often each month passed the amount that should come once in 10 years. Switch between the two lines, and point at a month.
::::

One line for all days says 51 mm for every month. No July ever had that much, and 22 Octobers did. With a line for each month it's 28 mm in July and 79 mm in October, and all twelve months are inside what chance allows. October and September are at 14 and 12, a bit high: their storms are also *larger* above the line, and [A1](#xev-thresholds-a1) gives all months the same excess. Letting $\sigma$ move with the season is [7.4](#xev-harmonics).

**So the line has to match the question.** For the drain, one line is enough. For a warning in July, it's useless.

### Which line gets the 100-year storm right?

In València we don't know the truth. So we make a climate where we do: every month has its own wet days, its own line and its own excess, as in the record. Then we draw 300 records of 88 years. The storm of 100 years has 349 mm there, somewhat more than our fits say for the real one.

| What we keep | Width of the 90 % range | The truth is inside | Typical error |
|---|--:|--:|--:|
| the wettest day of each year | 231 mm | 93 % | 63 mm |
| constant line, 99th percentile | 239 mm | 95 % | 64 mm |
| a line for each month | 249 mm | 94 % | 63 mm |
| rolling, 365 days | 333 mm | 89 % | **93 mm** |
| constant line, 10 mm | 172 mm | 87 % | 54 mm |
| constant line, 50 mm | 211 mm | 88 % | 69 mm |

- **Constant or monthly: no difference**, although each month has another law in this climate. And neither beats the yearly maximum.
- **The rolling line is the worst.** Its error is half as large again, and its level is 46 mm too high. In the real record this line moves between 5 and 63 mm, and nothing in the climate asked for it. We think that's the reason: in a dry year it sinks and lets ordinary days in, and after a storm it rises.
- **10 mm looks best here, and don't trust that.** We made this climate with a law that holds from low amounts on. A real one doesn't have to, and the second table of [Step 4](#xev-thresholds-step-4) says that ours doesn't.

### Is every day an event?

No. 36 of the 319 days come right after another day above the line. On 4 and 5 September 1989 it rained 134.4 and 60.5 mm. That's one storm, and we counted it twice, against [A2](#xev-thresholds-a2). In [2.1](#xev-block-maxima-test) this made the range too narrow. For rain it's one day in nine, and for heat it would be most of them. It's the subject of the [next tutorial](#xev-declustering).

(xev-thresholds-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| the percentile | nobody says of which days | the same label, three times the amount | write "of all days" or "of days with 1 mm" |
| enough days in the group | the window is short, or each date is alone | tiny amounts above the line, large ones below | many times $1 / (1-q)$ days |
| a line on every day | gaps, or the ends of the record | nothing! | set `min_periods`, count the days without a line |
| [A1](#xev-thresholds-a1), alike | storms are larger in one season | one month passes its level too often | a line for each month, then a scale for each ([7.4](#xev-harmonics)) |
| [A1](#xev-thresholds-a1), high enough | the line is too low | the level drifts as you raise the line | [5.2](#xev-picking-threshold) |
| [A2](#xev-thresholds-a2), independent | storms last for days | days in a row above the line | one value per storm ([3.2](#xev-declustering)) |

The third line is the one that hurts. Everything else gives you a wrong number, and this one gives you a quiet record.

(xev-thresholds-which)=
## Which one to use

| Your question | Line |
|---|---|
| has an amount in it (a drain, a dyke, a heat warning) | that amount |
| how rare is a storm of this size? | constant, at a percentile of all days |
| what's unusual for the date? | a line for each month, or smooth over the date |
| what's unusual for today's climate? | rolling over many years, or a regression ([3.4](#xev-quantile-regression)) |
| where are the peaks in this series? | don't use a line. Use a peak finder ([3.2](#xev-declustering)) |

If you remember one thing: **a threshold is a question.** Before you compute one, say what the days above it are supposed to be.

Next is [declustering](#xev-declustering): how to turn the days above a line into storms.

(xev-thresholds-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_t$ | rain of day $t$ | $\mathbb{R}_{\ge 0}$ | mm |
| $u$, $u_t$ | the line, for all days or on day $t$ | $\mathbb{R}_{\ge 0}$ | mm |
| $q$ | share of the days that stay below the line | $(0, 1)$ | — |
| $e_t$ | excess, by how much day $t$ passes its line | $\mathbb{R}_{>0}$ | mm |
| $M(t)$ | month of day $t$ | $\{1, \dots, 12\}$ | — |
| $n$, $w$ | days that a percentile is made of, and days in a rolling window | $\mathbb{N}$ | days |
| $S$ | chance that an excess passes a value | $[0, 1]$ | — |
| $\sigma$, $\xi$ | scale and shape of the GPD | $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, — |
| $p$ | chance that a day is above its line | $[0, 1]$ | — |
| $N$ | days with a reading and a line | $\mathbb{N}$ | days |
| $\Lambda(z)$ | expected number of days a year with more than $z$ | $\mathbb{R}_{\ge 0}$ | 1/year |
| $T$, $z_T$ | return period, and the amount that comes once in $T$ years | $\mathbb{R}_{>0}$ | years, mm |

The **typical error** is the root of the mean squared error over the 300 records.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-thresholds/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-thresholds). Source of the days: NOAA.
