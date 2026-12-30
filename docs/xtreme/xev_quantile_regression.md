---
title: "3.4 · Quantile-regression thresholds: a line that moves with the climate"
subtitle: "Extremes and events · getting the extremes out"
short_title: "3.4 Quantile-regression thresholds"
description: "One value for all years had two days a summer above it in the 1950s and 13 in the 2020s. A quantile regression draws a line that knows the year, the date or the warmth of the peninsula, and that about one day in twenty passes in every decade. We do it for the summers of Seville and for all of Iberia, and test it on climates whose warming we know."
label: "xev-quantile-regression"
date: "2026-12-30"
keywords: ["extreme values", "quantile regression", "threshold", "peaks over threshold", "pinball loss", "non-stationary", "trend", "climate change", "covariates", "heatwave", "Iberia", "Seville", "E-OBS", "pyrox-xtreme"]
abbreviations:
  GPD: generalised Pareto distribution
  E-OBS: daily maps of Europe, made from the readings of weather stations
---

+++ {"part": "abstract"}

In Seville one summer day in twenty is hotter than 40.5 °C. That's true for the 76 summers since 1950 together. In the 1950s it was 2 days a summer, and in the 2020s it's 13. So a line at 40.5 °C asks a different question in every decade. A quantile regression fits a line with a share $\tau$ of the days below it, and lets it depend on what you like: the year, the date, or how warm the peninsula is. In Seville it rises by 0.31 °C in ten years (0.20 to 0.43), and in all of Iberia by 0.46 °C, a bit more than an ordinary summer day. With the moving line, the day of 100 years is 47.2 °C for today's climate, and not 46.0. On simulated climates that warm, the fixed line is 0.6 °C too low, and the moving one is close. But its range is too narrow until you count that the line is a guess too.

+++

(xev-quantile-regression-problem)=
## The problem

In [2.2](#xev-space-maxima) we had maps of Iberia: E-OBS [@cornes2018], the highest temperature of every day from 1950 to 2025, in 997 cells. Take the cell of Seville and only June, July and August. The 95th percentile of these 6,992 days is 40.5 °C. That's a perfectly good constant line, as in [3.1](#xev-thresholds-step-1). Now count the days above it, decade by decade:

::::{figure}
:label: fig-xev-quantile-regression-record

:::{anywidget} figures/quantile_regression.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "All summer days of Seville from 1950 to 2025 with a line, and bars for the days above it in a summer. With one value, 40.5 degrees, there are 2 to 3 days until the 1980s and 13 in the 2020s. With a line that knows the year there are between 3 and 9, and with one that knows the warmth of the peninsula between 2 and 7"
}
:::

The dashed line is one day in twenty, 4.6 days in a summer. Start with one value, and then let the line know something.
::::

One value gives 2.2 days a summer in the 1950s and 13.3 in the 2020s. Is that wrong? **It depends on your question.** If 40.5 °C is where a transformer fails, it's exactly what you want to know. But the recipe for the storm of 100 years ([3.1](#xev-thresholds-step-4)) needs a *rate*, so many days a year, and there isn't one here. And most of the peaks come from the last few summers, with their own climate.

In [3.1](#xev-thresholds-step-3) we let the line roll with a window. That works, but it needs years of days on both sides, and it can't tell you *why* it moved. We'd like a line with a formula.

(xev-quantile-regression-idea)=
## The idea

**ELI5: the high-water mark on a beach.** You want to put your towel where only one wave in twenty gets it wet. You look at the waves for a while and draw a line in the sand. But the tide is rising. If you keep your line, soon every wave wets the towel. So you don't draw a line in one place, you draw a *rule*: so many metres up the beach for each hour. One wave in twenty, now and in three hours.

Ordinary regression draws a rule through the *middle* of the waves. We need one near the top of them. That's quantile regression [@koenker1978].

:::{prf:algorithm} A threshold that moves
:label: xev-quantile-regression-alg

**Input:** daily values $y_n$, what the line may know $\boldsymbol{x}_n$ (year, date, warmth), a share $\tau$.

1. Fit $u(\boldsymbol{x})$ with the pinball loss ([Step 1](#xev-quantile-regression-step-1)).
2. Choose what the line knows ([Step 2](#xev-quantile-regression-step-2)).
3. Count the days above it by decade and by month. One day in $1/(1-\tau)$ everywhere? Then go on.
4. Get a range for the slope from whole summers drawn again ([Step 3](#xev-quantile-regression-step-3)).
5. Fit a GPD to the excess over $u(\boldsymbol{x}_n)$, and add the line of the year you ask about ([Step 5](#xev-quantile-regression-step-5)).

**Output:** a line for each day, and levels that belong to a climate and not to a record.
:::

(xev-quantile-regression-model)=
## The line

$$
\begin{gathered}
u(\boldsymbol{x}) = \beta_0 + \boldsymbol{x}^\top \boldsymbol{\beta} \\
\Pr\left(y \le u(\boldsymbol{x}) \mid \boldsymbol{x}\right) = \tau
\end{gathered}
$$ (xev-quantile-regression-eq-line)

It's a straight line in $\boldsymbol{x}$, but $\boldsymbol{x}$ can be a wave of the date, so it doesn't have to look straight. It needs two things:

:::{prf:assumption} The line has the right shape
:label: xev-quantile-regression-a1
:enumerator: A1

The $\tau$-quantile really goes up and down with $\boldsymbol{x}$ in the way we write it.
:::

:::{prf:assumption} The tail moves with the line
:label: xev-quantile-regression-a2
:enumerator: A2

How far a hot day goes *over* the line has the same law in every year. Only the line moves.
:::

The first is for the line, and the second only for [Step 5](#xev-quantile-regression-step-5).

(xev-quantile-regression-step-1)=
### Step 1: A loss whose best line has 95 % of the days below it

If you minimise the squared error, you get a mean. If you minimise the absolute error, you get a median. For any other share, make the two sides cost differently. That's the **pinball loss** of $r = y - u(\boldsymbol{x})$:

$$
\rho_\tau(r) =
\begin{cases}
\tau\, r & r \ge 0 \\
(1 - \tau)\,|r| & r < 0
\end{cases}
$$ (xev-quantile-regression-eq-pinball)

With $\tau = 0.95$ a day above the line costs 19 times as much per degree as a day below it. So the line goes up until only few days are above. How few? Lift it by a hair. Each day above gets cheaper by $\tau$, each day below gets more expensive by $1 - \tau$, and at the best height the two balance. That's exactly when a share $\tau$ is below.

Try it by hand:

::::{figure}
:label: fig-xev-quantile-regression-tilt

:::{anywidget} figures/quantile_regression.mjs
:css: figures/start.css

{
  "figure": "tilt",
  "alt": "The summer days of Seville with a line that you move with two sliders, its height and its rise. The best line for a share of 0.95 is at 40.45 degrees in the middle of the record and rises by 0.31 degrees in ten years, with a mean loss of 0.370"
}
:::

Move the height until 95 % of the days are below. Then change the rise and look at the loss.
::::

Many lines have 95 % of the days below them. A line that falls can do it too! Only one of them also has the least loss, and that's the one that has 95 % below it in the early *and* in the late years.

Nothing here says that the days are Gaussian, or anything else. And the hottest day of the record can be 46 or 60 °C, and the line doesn't move at all. It only counts who's above.

The library solves this as a linear program, so there's no step size and no local minimum:

:::{dropdown} Code: the summers of Seville, and two lines

`quantile_regression_threshold` needs scikit-learn: install `pyrox-xtreme[threshold]`. The file is E-OBS's daily maximum for all of Europe, 900 MB, free for research and education, from the [download page](https://www.ecad.eu/download/ensembles/download.php).

```python
import numpy as np
import xarray as xr
from pyrox_xtreme.extraction import quantile_threshold
from pyrox_xtreme.extraction.quantile_regression import XarrayQuantileRegressor, quantile_regression_threshold

europe = xr.open_dataset("tx_ens_mean_0.25deg_reg_v34.0e.nc").tx
days = europe.sel(latitude=37.4, longitude=-5.9, method="nearest").sel(time=slice("1950", "2025"))
days = days.load().astype(float).drop_vars(["latitude", "longitude"])
summer = days.sel(time=days.time.dt.month.isin([6, 7, 8]))

lines = {
    "one value": quantile_threshold(summer, 0.95) * xr.ones_like(summer),
    "the year": quantile_regression_threshold(summer, 0.95, "time"),
}
for name, line in lines.items():
    above = (summer > line).groupby(summer.time.dt.year // 10 * 10).mean() * 92
    print(f"{name}: {line[0].item():.1f} to {line[-1].item():.1f} °C, days a summer by decade {above.values.round(1)}")
```
:::

(xev-quantile-regression-step-2)=
### Step 2: What should the line know?

**The year.** The line goes from 39.3 °C in 1950 to 41.6 °C in 2025. The 1950s now have 5.9 days a summer above it and the 2020s 8.5. Much better than 2.2 and 13.3. But look at the bars again: the 1970s and 1980s have too few and the 2020s still too many. The climate didn't warm along a straight line: it even cooled a little until the 1970s, and lately it warms faster. (The 2000s and 2010s are low too, and that's more than this can explain.)

**How warm it is.** So give the line something that knows this. Take the mean of the daily highest temperature over all of Iberia in each year, smooth it over 15 years (8 at the two ends, where there's nothing beyond), and use that in place of the year. This curve goes from 18.7 °C in 1950 down to 18.4 around 1970 and up to 20.8 now. The line follows it, and for each degree of the peninsula, Seville's hot summer days get 1.16 °C hotter. The decades are now between 2.4 and 7.2 days. That's as even as weather gets. This is also how attribution studies do it, mostly with the temperature of the whole globe.

| The line knows | In 1950 | In 2025 | Days above, 1950s | 2020s | Loss |
|---|--:|--:|--:|--:|--:|
| nothing | 40.5 °C | 40.5 °C | 2.2 | 13.3 | 0.378 |
| the year | 39.3 °C | 41.6 °C | 5.9 | 8.5 | 0.370 |
| the warmth | 39.7 °C | 42.1 °C | 4.2 | 6.7 | **0.368** |

**The date.** Until now we only had summer. For the whole year, a line that knows only the year still asks "is it July?". Give it the date as two waves, one for the year and one for half a year:

::::{figure}
:label: fig-xev-quantile-regression-season

:::{anywidget} figures/quantile_regression.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "Days above the line in each month, for the whole year in 76 years. With one value, or a line that knows the year, about 600 are in July and more than 500 in August, and none from October to April. With a line that knows the date and the warmth, each month has between 72 and 157"
}
:::

The days above a line for the whole year. Let the line know the date.
::::

With the date and the warmth, each month has between 72 and 157 days above the line, and 116 would be even. March has the most and April the fewest, because two waves can't follow every bump. In [3.1](#xev-thresholds-step-2) we needed 12 lines with a jump on the first of each month. Here it's one smooth line with six numbers.

:::{dropdown} Code: a line that knows the date and the warmth

`quantile_regression_threshold` always puts the time in as well. If you don't want that, because the warmth already says it, use `XarrayQuantileRegressor` and make the columns yourself. The mean over this box has a bit of France and Africa in it, which hardly matters. The fit takes 20 seconds.

```python
box = europe.sel(latitude=slice(36, 43.8), longitude=slice(-9.5, 3.3), time=slice("1950", "2025"))
yearly = box.mean(("latitude", "longitude")).groupby("time.year").mean().load()
warmth = yearly.rolling(year=15, center=True, min_periods=8).mean()

date = 2 * np.pi * days.time.dt.dayofyear.values / 365.25
columns = [np.cos(date), np.sin(date), np.cos(2 * date), np.sin(2 * date), warmth.sel(year=days.time.dt.year.values).values]
x = xr.DataArray(np.column_stack(columns), coords={"time": days.time}, dims=("time", "feature"))
line = XarrayQuantileRegressor(quantile=0.95).fit(x, days).predict(x)
print("days above the line in each month", (days > line).groupby("time.month").sum().values)
```
:::

**A trap.** Give the line two things that say the same, like the year *and* the warmth, and the fit won't complain. But the two slopes lean on each other, and neither means anything alone.

(xev-quantile-regression-step-3)=
### Step 3: How sure is the slope?

The regression gives 0.31 °C in ten years and no range. The usual way is the bootstrap: draw days again from the record, fit, repeat. But the days of a heatwave come together ([3.3](#xev-extremal-index)), and so do the days of a hot summer. So draw whole *summers*:

| 90 % range of the slope, °C in ten years | Low | High |
|---|--:|--:|
| single days drawn again | 0.26 | 0.38 |
| whole summers drawn again | **0.20** | **0.43** |

The second is nearly twice as wide. In the [test](#xev-quantile-regression-test) we'll see that the first one is simply wrong.

(xev-quantile-regression-step-4)=
### Step 4: A slope for every cell

One fit takes less than a second, so we can do it for all 997 cells: once for the hot days, $\tau = 0.95$, and once for the ordinary ones, $\tau = 0.5$.

::::{figure}
:label: fig-xev-quantile-regression-map

:::{anywidget} figures/quantile_regression.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "Maps of Iberia with the rise of the summer days in ten years. For the hot days nearly every cell is between 0 and 0.9 degrees. The difference between hot and ordinary days is positive along the north and west coast and round Valencia, and a bit negative in the middle of the north and in parts of the east"
}
:::

The rise in ten years. Look at the difference, and tap a cell to read it.
::::

| Mean over Iberia, °C in ten years | Rise | 90 % range |
|---|--:|--:|
| hot days, $\tau = 0.95$ | 0.46 | 0.39 to 0.55 |
| ordinary days, $\tau = 0.5$ | 0.40 | 0.33 to 0.50 |
| the difference | 0.06 | 0.01 to 0.11 |

(The rise is that of all cells. For the ranges we drew the summers 200 times, for every tenth cell.)

So the hot days warm a bit faster than the ordinary ones, and this is something that a regression of the mean can never tell you. The difference is mostly at the coast, in the north and in the west. One story that fits: on an ordinary day the sea keeps the coast cool, and on the hottest ones the wind comes from the land. We haven't tested it.

**Don't trust single cells.** 11 of the 997 have a line that falls, and next to them are cells that rise fast. E-OBS is made of stations, stations move and close, and the maps aren't corrected for it. A trend is exactly what this spoils.

(xev-quantile-regression-step-5)=
### Step 5: The day of 100 years, today

Now the usual steps. Take the excess over the line, keep one peak for each event ([3.2](#xev-declustering), $r = 3$), and fit a GPD with scale $\sigma$ and shape $\xi$, as in [3.1](#xev-thresholds-step-4). With $\lambda$ events a year, the level that one event in $T$ years passes is

$$
z_T(\boldsymbol{x}) = u(\boldsymbol{x}) + \frac{\sigma}{\xi} \left[ (\lambda T)^{\xi} - 1 \right]
$$ (xev-quantile-regression-eq-level)

The second part doesn't depend on $\boldsymbol{x}$, by [A2](#xev-quantile-regression-a2). So the level moves up and down with the line, and "the day of 100 years" needs a date. In 2025 it means: if the climate stayed as it is in 2025, for a very long time.

| The line knows | Events | Over the line | For 1950 | For 2025 |
|---|--:|--:|--:|--:|
| nothing | 148 | 5.5 °C | 46.0 °C | 46.0 °C |
| the year | 158 | 5.6 °C | 44.9 °C | **47.2 °C** |
| the warmth | 153 | 5.8 °C | 45.5 °C | 47.9 °C |

One value for all years gives 46.0 °C, which is about right for the middle of the record and for nobody who lives now. With the year it's 47.2 °C, with a 90 % range from 46.2 to 48.8. This range knows that the line is a guess too. We add the two uncertainties like independent errors, and without that it would be 46.5 to 48.7.

And yes, this cell has passed 46 °C. These are means over a cell of 21 by 28 km, not one thermometer.

:::{dropdown} Code: the level for 1950 and for 2025

`decluster_runs` takes a line that moves. We fit by maximum likelihood here to keep it short, so the numbers are a bit lower than the ones of the posterior in the table. The summers are glued together, so an event could go from August to the next June. It happens rarely enough.

```python
import jax.numpy as jnp
from pyrox_xtreme.extraction import decluster_runs
from pyrox_xtreme.primitives import gpd_log_prob, gpd_return_level
from scipy.optimize import minimize

line = lines["the year"]
peaks = decluster_runs(summer - line, 0.0, min_separation=3).dropna("time").values


def cost(theta):
    return -float(jnp.sum(gpd_log_prob(jnp.asarray(peaks), jnp.exp(theta[0]), theta[1])))


log_scale, shape = minimize(cost, [0.5, -0.1], method="Nelder-Mead").x
over = float(gpd_return_level(100 * len(peaks) / 76, np.exp(log_scale), shape))
print(f"{len(peaks)} events, {over:.1f} °C over the line: {line[0].item() + over:.1f} °C in 1950 and {line[-1].item() + over:.1f} °C in 2025")
```
:::

(xev-quantile-regression-test)=
## Does it hold?

We can't check a level of 100 years for the climate of 2025. But we can make climates. Take summers like those of Seville, with their season, their tail and their memory from one day to the next, and warm them by exactly 0.3 °C in ten years. The 100-year level of the last year is 46.5 °C, from 400,000 simulated summers. Then we give the method 400 records of 76 summers.

**The slope.** The mean estimate is 0.29, so it's right on average.

| 90 % range from | Truth inside |
|---|--:|
| single days drawn again | **58 %** |
| whole summers drawn again | 88 % |

**The level.**

::::{figure}
:label: fig-xev-quantile-regression-known

:::{anywidget} figures/quantile_regression.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "Estimates of today's 100-year level on simulated records, where the truth is 46.5 degrees. If it warms all the time, one value gives 45.9 on average and a line that knows the year 46.6. If it warms since 1975, one value gives 45.9, the year 46.5 and the warmth 46.6. Without warming one value gives 46.7 and the year 46.6"
}
:::

The dot is the mean estimate, the bar holds nine records of ten, and the dashed line is the truth.
::::

| It warms by 0.3 °C in ten years | Mean estimate | Typical error | Truth inside the 90 % range |
|---|--:|--:|--:|
| one value | 45.9 °C | 0.75 °C | 90 % |
| the year | 46.6 °C | **0.55 °C** | 82 % |
| the year, and the range knows that the line is a guess | 46.6 °C | 0.55 °C | **92 %** |

- **One value is 0.6 °C too low**, nearly always on the same side. Its range still holds the truth in 90 %, and that's luck: it's wide, and it reaches just far enough up.
- **The moving line is close**, 0.2 °C too high. So is one value when nothing warms, so that's from the GPD and its prior and not from the line.
- **Count the line as a guess.** Otherwise your 90 % is 82 %.
- **If nothing warms, you don't pay much** for a line that could have moved: a typical error of 0.55 °C and not 0.50.
- **If it only warms since 1975**, a straight line gets 46.5 °C, and that looks perfect. But two errors cancel here: the line ends about 0.15 °C too low, and the GPD goes 0.2 °C too far. The line that knows the warmth only has the second one. It knows the *true* warmth, though, and in a real record you have to estimate that.

(xev-quantile-regression-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-quantile-regression-a1), the shape of the line | the warming isn't straight | decades with too many or too few days | another covariate, or a smooth curve ([8.2](#xev-splines)) |
| [A2](#xev-quantile-regression-a2), the tail moves along | hot days get more variable too | the excess grows with the years | a scale that moves as well ([chapter 8](#xev-ch8)) |
| enough days above | $\tau$ is very high | the slope jumps when you change $\tau$ a little | a lower $\tau$, and leave the rest to the GPD |
| days forget | always | a range that's too narrow | draw whole summers |
| lines don't cross | two fits with a different $\tau$ | the 95 % line is under the 90 % one, usually at the ends | fit them together, or don't go so far |
| the future is like the line | you follow it to 2100 | nothing, and that's the danger | don't. Use a climate model's warmth as covariate |

(xev-quantile-regression-which)=
## Which one to use

| Your question | Line |
|---|---|
| does it pass what my cable can stand? | one value |
| what's unusual for this date? | the date, or a line for each month ([3.1](#xev-thresholds-step-2)) |
| what's rare in today's climate? | the year or the warmth, and a GPD on top |
| do hot days warm faster than the others? | the same regression with two values of $\tau$ |
| does the *tail* change? | not this: a GPD with a trend ([chapter 8](#xev-ch8)) |

If you remember one thing: **a level of 100 years belongs to a climate.** If the climate moves, let the line move, and say for which year your level is.

That's the end of chapter 3. We have lines, events and a number for how much they clump. Next come the laws that say how the maxima and the peaks are distributed, in [chapter 4](#xev-ch4) and [chapter 5](#xev-ch5).

(xev-quantile-regression-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_n$ | highest temperature of summer day $n$ | $\mathbb{R}$ | °C |
| $\boldsymbol{x}_n$ | what the line knows on that day: the year, waves of the date, the warmth | $\mathbb{R}^{D}$ | years, —, °C |
| $\tau$ | share of the days below the line | $(0, 1)$ | — |
| $u(\boldsymbol{x})$ | the line | $\mathbb{R}$ | °C |
| $\beta_0$, $\boldsymbol{\beta}$ | its start and its slopes | $\mathbb{R}$, $\mathbb{R}^{D}$ | °C, °C for each unit of $\boldsymbol{x}$ |
| $\rho_\tau(r)$ | pinball loss of a day that is $r$ above the line | $\mathbb{R}_{\ge 0}$ | °C |
| $\sigma$, $\xi$ | scale and shape of the excess over the line | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $\lambda$ | events a year | $\mathbb{R}_{>0}$ | 1/year |
| $z_T(\boldsymbol{x})$ | level that one event in $T$ years passes | $\mathbb{R}$ | °C |

The **typical error** is the root of the mean squared error over the 400 records. **The warmth** is the mean of the daily highest temperature over the 997 cells and all days of a year, averaged over 15 years, and over fewer at the two ends: the value of 2025 is the mean of 2018 to 2025.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-moving-line/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-moving-line). We acknowledge the E-OBS dataset and the data providers in the [ECA&D project](https://www.ecad.eu). E-OBS is for research and education that isn't commercial.
