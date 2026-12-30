---
title: "15.2 · Inhomogeneous Poisson: a seasonal rate"
subtitle: "Extremes and events · events in time"
short_title: "15.2 Inhomogeneous Poisson"
description: "Heavy rain in Valencia has a season: the rate in early October is 14 times that of July. A Poisson process whose rate follows the year gives the chance of a storm in any window you like, and a clock on which the storms have no season at all."
label: "xev-seasonal-poisson"
date: "2026-12-30"
keywords: ["inhomogeneous Poisson process", "intensity", "seasonal rate", "harmonics", "cumulative intensity", "time rescaling", "heavy rain", "Valencia", "gota fría", "pyrox-xtreme"]
abbreviations:
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

In [15.1](#xev-homogeneous-poisson) the events had one rate, and it worked as long as we counted whole seasons. But if you plan a wedding in Valencia, you don't care about whole years. You want to know about the second weekend of October. In this tutorial the rate follows the time of the year. With seven numbers and 226 storms since 1938 we get a smooth curve that peaks in early October, 14 times higher than in July. The chance of a storm in a window is then the area under the curve: 41 % for October, where a constant rate says 20 %. And if you let the clock run as fast as the rate, the season is gone, and the storms are a plain Poisson process again.

+++

(xev-seasonal-poisson-problem)=
## The problem

A constant rate has no calendar. It gives every week the same chance, and we saw in the [gaps between hurricanes](#xev-homogeneous-poisson-step-4) that this can't be right. For many events it's the first thing you know about them: dust storms, algal blooms, sea-ice break-up, heavy rain. All of them have their months.

You could count each month by itself. But then 30 September and 1 October are strangers to each other, and the storms get split into twelve small heaps. **How do we let the rate change with the date, without running out of data?**

### Running example: the storms of Valencia

It's the rain of [1.2](#xev-normal-tail), from 1938 to 2025. This time we ask for the days, not for the amounts. A *storm* is a day with 30 mm of rain or more. If the next day is heavy as well, it's the same storm. That gives 226 storms in 88 years, 2.6 a year.

::::{figure}
:label: fig-xev-seasonal-poisson-calendar

:::{anywidget} figures/seasonal_poisson.mjs
:css: figures/start.css

{
  "figure": "calendar",
  "alt": "A row for each year from 1938 to 2025 and a dot for each storm, placed by the day of the year. The dots are dense from September to December and thin from June to August, with a few in spring. From one row to the next there is no pattern. The largest dot is 17 November 1956 with 262.6 millimetres"
}
:::

Every storm, by its year and its date. Point at one.
::::

Look at it in two directions. From left to right there's a clear season: 85 of the 226 storms came in September and October, and 5 in July. From top to bottom there's nothing to see.

:::{aside}
**Where the data is from.** NOAA's daily rain at Valencia [@menne2012]. 330 days are missing, all since 2000. In [1.2](#xev-normal-tail) we compared the monthly totals with AEMET's, and no storm is hidden in the missing days.
:::

(xev-seasonal-poisson-idea)=
## The idea

**ELI5: buses.** At noon a bus comes every five minutes, and at night every hour. If somebody asks "how many buses a day?", the answer is a number, but it doesn't help you at 3 in the morning. You want the timetable of the *rate*: how often do they come at this time of day? To know how many will pass while you wait, you add up the rate over your wait.

Here the day is a year, and the buses don't keep to any timetable. Only their rate does.

:::{prf:algorithm} Events with a season
:label: xev-seasonal-poisson-alg

**Input:** the times of the events, and the times when somebody was watching.

1. Write the logarithm of the rate as a level plus a few waves that go around the year ([Step 1](#xev-seasonal-poisson-step-1)).
2. Fit it: high where the events are, and with a small area ([Step 2](#xev-seasonal-poisson-step-2)).
3. For the chance in a window, take the area under the rate ([Step 3](#xev-seasonal-poisson-step-3)).
4. To check it, look at the events on the clock of the rate ([Step 4](#xev-seasonal-poisson-step-4)).

**Output:** the rate at every date, and the chance of an event in any window.
:::

(xev-seasonal-poisson-model)=
## A rate that follows the year

(xev-seasonal-poisson-step-1)=
### Step 1: Waves around the year

Let $t$ be the time in years, and $\lambda(t)$ the rate at that time, in storms per year. A rate can't be negative, so we model its logarithm. And 31 December has to fit to 1 January, so we build it from waves that close after a year:

$$
\begin{aligned}
\log \lambda(t) = \beta_0 + \sum_{j=1}^{J} \big( & \beta_{2j-1} \cos 2\pi j t \\
{} + {} & \beta_{2j} \sin 2\pi j t \big)
\end{aligned}
$$ (xev-seasonal-poisson-eq-rate)

It's what you'd do for the annual cycle of sea-surface temperature. The first wave goes around once a year, the second twice, and so on. With $J$ waves there are $1 + 2J$ numbers. If all the waves are zero, we're back at the constant rate.

:::{prf:assumption} Every year has the same season
:label: xev-seasonal-poisson-a1
:enumerator: A1

$\lambda(t + 1) = \lambda(t)$: the rate depends on the date, and not on the year.
:::

:::{prf:assumption} No memory
:label: xev-seasonal-poisson-a2
:enumerator: A2

A storm doesn't change the chance of the next one. It's [A2 of the last tutorial](#xev-homogeneous-poisson-a2), and nothing about it is new.
:::

::::{figure}
:label: fig-xev-seasonal-poisson-rate

:::{anywidget} figures/seasonal_poisson.mjs
:css: figures/start.css

{
  "figure": "rate",
  "alt": "Grey bars with the storms of each month, as a rate: about 2 a year from January to May, 1 or less from June to August, nearly 6 in September and October, then 4 and 3. With the first button a flat line at 2.6. With the second, one level for each month with a wide band. With the third, a smooth curve that is lowest in July and peaks in early October at 6.9, with a band around it; a slider changes the number of waves"
}
:::

Three ways to give the storms a rate. Press "Waves", then change how many there are.
::::

(xev-seasonal-poisson-step-2)=
### Step 2: High where the storms are, but with a small area

How likely are the storms under a given rate? Cut the time into tiny steps. A step with a storm has the probability $\lambda(t_k) \, \mathrm{d}t$, and a step without one has $1 - \lambda(t) \, \mathrm{d}t$. Multiply them all, and take the logarithm:

$$
\begin{aligned}
\log p(t_1, \ldots, t_K) = {} & \sum_{k=1}^{K} \log \lambda(t_k) \\
& - \int_0^{\tau} \lambda(t) \, \mathrm{d}t
\end{aligned}
$$ (xev-seasonal-poisson-eq-loglik)

The two terms pull against each other. The sum wants a high rate at each storm. The integral makes you pay for it everywhere, also on the quiet days. **So the days without rain are data too.** If you only fit a curve to the dates of the storms, you know when they come, but not how often.

The priors are $\beta_0 \sim \mathcal{N}(1, 1)$ for the level and $\beta_j \sim \mathcal{N}(0, 1)$ for the waves. For the months, each one gets the gamma law of [15.1](#xev-homogeneous-poisson-step-2).

**How many waves?** We leave out 11 years at a time, fit the others, and ask how likely the storms of the hidden years were:

| Rate | Numbers | Better than constant, on hidden years |
|---|--:|--:|
| constant | 1 | 0 |
| one a month | 12 | 35.4 nats |
| 1 wave | 3 | 23.6 nats |
| 2 waves | 5 | 37.4 nats |
| **3 waves** | 7 | **41.4 nats** |
| 4 waves | 9 | 41.4 nats |
| 5 waves | 11 | 39.8 nats |

One wave isn't enough, because autumn is short and steep. From the third on there's nothing to gain, so we take three. The peak is on 6 October (29 September to 14 October), with 6.9 storms a year. In early July it's 0.5. The ratio of the two is 14, with a range from 8 to 25.

:::{dropdown} Code: the storms and the seasonal rate

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import InhomogeneousPoissonProcess

jax.config.update("jax_enable_x64", True)

# every day of rain at Valencia, from NOAA's GHCN-Daily
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(table.DATE))["1938":"2025"]

heavy = rain[rain >= 30].index
storms = heavy[np.r_[True, np.diff(heavy) > np.timedelta64(1, "D")]]  # the first day of each
times = (storms.year - 1938) + (storms.day_of_year - 0.5) / np.where(storms.is_leap_year, 366, 365)
times, years = jnp.asarray(times), 88.0
print(len(times), "storms")


def log_rate(beta):
    def of(t):
        turns = 2 * jnp.pi * jnp.arange(1, 4) * jnp.asarray(t)[..., None]
        return beta[0] + jnp.cos(turns) @ beta[1::2] + jnp.sin(turns) @ beta[2::2]

    return of


def model(times):
    level = numpyro.sample("level", dist.Normal(1.0, 1.0))
    waves = numpyro.sample("waves", dist.Normal(0.0, 1.0).expand([6]).to_event(1))
    beta = numpyro.deterministic("beta", jnp.concatenate([level[None], waves]))
    # 24 points a year for the integral
    process = InhomogeneousPoissonProcess(log_rate(beta), years, n_integration_points=88 * 24 + 1)
    numpyro.factor("storms", process.log_prob(times, jnp.ones(times.shape, bool)))


run = MCMC(NUTS(model), num_warmup=500, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), times)
beta = run.get_samples()["beta"]
year = (jnp.arange(365) + 0.5) / 365
rate = jax.vmap(lambda b: jnp.exp(log_rate(b)(year)))(beta)
print("the peak, day of the year:", np.quantile(rate.argmax(1) + 1, [0.5, 0.05, 0.95]))
```
:::

:::{admonition} Watch the integral
:class: warning

`InhomogeneousPoissonProcess` computes the integral on 100 points by default, spread over the whole record. Our record has 88 years, so that's about one point a year. With 100 points we're lucky, because they fall on different dates. At the posterior mean the sum is 223 storms, as it should be. With 177 points every second one falls on 1 January and the others on 1 July, and the sum says 133. Nothing warns you. So give it enough points for the fastest wave. Here we take 24 a year.
:::

(xev-seasonal-poisson-step-3)=
### Step 3: The chance in a window

Between $a$ and $b$ we expect as many storms as the area under the rate, and their number still has a Poisson law:

$$
\begin{aligned}
N(a, b) &\sim \mathrm{Poisson}(\Lambda) \\
\Lambda &= \int_a^b \lambda(t) \, \mathrm{d}t
\end{aligned}
$$ (xev-seasonal-poisson-eq-count)

So the chance of at least one is $1 - e^{-\Lambda}$.

::::{figure}
:label: fig-xev-seasonal-poisson-window

:::{anywidget} figures/seasonal_poisson.mjs
:css: figures/start.css

{
  "figure": "chance",
  "alt": "The seasonal rate with a coloured area under it from 1 to 14 October. The chance of at least one storm in these two weeks is 23 percent, with a range from 19 to 27, and the constant rate says 9 percent. Two sliders move the window and make it longer"
}
:::

Choose your dates. The chance follows from the coloured area.
::::

| At least one storm in | Seasonal rate | One a month | Constant | Years that had one |
|---|--:|--:|--:|--:|
| October | 41 % (35 to 48) | 39 % (32 to 46) | 20 % | 30 of 88 |
| May | 15 % (11 to 20) | 16 % (11 to 23) | 20 % | 14 of 88 |
| July | 5 % (3 to 7) | 6 % (3 to 11) | 20 % | 5 of 88 |
| the whole year | 92 % (90 to 94) | 93 % (91 to 95) | 92 % | 83 of 88 |

The last line is the reason why the constant rate seemed fine in 15.1. **Over a whole year all three agree.** They only disagree about where the storms are in it. The smooth rate is also a bit surer than the months, and its range for July is only half as wide. It uses the storms of late September for early October, and the months can't.

(xev-seasonal-poisson-step-4)=
### Step 4: The clock of the season

In [15.1](#xev-homogeneous-poisson-step-4) we had a clock that stood still in winter. Now we can say what it is. It shows the expected number of storms so far,

$$
\Lambda(t) = \int_0^t \lambda(s) \, \mathrm{d}s
$$ (xev-seasonal-poisson-eq-clock)

and it's called the **cumulative intensity**. In October it races, and in July it hardly moves.

::::{figure}
:label: fig-xev-seasonal-poisson-clock

:::{anywidget} figures/seasonal_poisson.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "The seasonal rate added up from 1 January, as a curve from 0 to 2.6 storms. It rises slowly until August and steeply from September to November, below the straight line of a constant rate. Ticks for the 226 storms are crowded in autumn along the bottom axis, and spread evenly along the side axis"
}
:::

The ticks are the same storms on both axes. At the bottom they're crowded in autumn. On the left, on the clock, they're spread evenly.
::::

If the rate is right, then on this clock the events are a Poisson process with a rate of 1. The gaps are exponential, whatever the season was. **It works for any rate, so it's a test for any rate.** We measure the largest distance between the gaps and the exponential law:

| Clock | Largest distance | Usual, if the model is right |
|---|--:|--:|
| calendar | 7.8 points | 4.7 (3.0 to 7.3) |
| season | 3.8 points | 4.7 (3.0 to 7.3) |

By the calendar the gaps are too uneven. On the clock of the season they're as close as those of a true Poisson process.

:::{aside}
The usual distance comes from 1,000 simulated records, each with its own fit. That matters: a clock that was fitted to the same storms always looks a bit better than it is. [Tutorial 18.1](#xev-rescaling) is about tests like this one.
:::

(xev-seasonal-poisson-test)=
## Does it hold?

### Which rate gives the right chance?

We draw 1,000 records from the smooth rate, so we know the truth: 41 % for October and 15 % for May. Then we fit all three to each record:

| | October, 88 years | October, 22 years | May, 88 years | May, 22 years |
|---|--:|--:|--:|--:|
| **Typical error** | | | | |
| constant | 22.0 | 22.0 | 4.5 | 4.9 |
| one a month | 4.5 | 8.8 | 3.6 | 7.0 |
| 3 waves | 3.6 | 7.1 | 2.7 | 5.2 |
| **Truth inside the 90 % range** | | | | |
| constant | 0 % | 0 % | 1 % | 35 % |
| one a month | 90 % | 89 % | 90 % | 90 % |
| 3 waves | 91 % | 91 % | 90 % | 91 % |

The errors are in points of the chance. The smooth rate is a fifth to a quarter better than the months. To get that from more data, you'd need about one and a half times as many years.

And look at May with 22 years. There the constant rate has the smallest error. By luck the rate in May is close to the mean of the year, so a model that ignores the season isn't far off. **But its range is wrong, and it doesn't know that it was lucky.** Records drawn from the smooth rate also give the waves an advantage. That's why the hidden years in [Step 2](#xev-seasonal-poisson-step-2) come first.

### Is every year alike?

That was [A1](#xev-seasonal-poisson-a1). In the first 44 years there were 103 storms, and in the last 44 there were 123. That's a difference you'd get from luck alone, about one time in five. The season itself:

| | 1938 to 1981 | 1982 to 2025 |
|---|--:|--:|
| peak of the rate | 5 October (28 September to 13 October) | 8 October (23 September to 8 November) |
| a storm in October | 45 % (37 to 54) | 37 % (29 to 46) |
| a storm in July | 3 % (1 to 5) | 7 % (4 to 12) |

The later years look a bit flatter, with less in October and more in summer. The ranges overlap, though, so one station can't say if that's real. It would be a question for [many stations](#xev-ch10) at once.

### Does one storm bring another?

For [A2](#xev-seasonal-poisson-a2) we count the storms of each month and year. If they come in groups, the variance is larger than the mean. Over all months it's 1.00 times the mean. But only because we merged the days that follow each other. If you count all the 256 heavy days, it's 1.18 times the mean. The second day of a storm isn't independent of the first.

(xev-seasonal-poisson-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| somebody was watching | the gauge is off in winter, or clouds hide the fires | a season that isn't there | take the integral only over the time that was watched |
| [A1](#xev-seasonal-poisson-a1), the same season | the climate changes, or some years are special | halves that differ | [covariates in the rate](#xev-covariate-poisson), the next tutorial |
| [A2](#xev-seasonal-poisson-a2), no memory | one storm counts for two days | variance over mean above 1 | [merge what belongs together](#xev-ch3), or [self-exciting events](#xev-ch16) |
| the waves can follow the season | it starts from one day to the next, like a monsoon | waves that swing below and above | more waves, or [a Gaussian process](#xev-cox-process) |

The first line is the most dangerous one. A satellite sees no fire under clouds. If the wet season is cloudy, you'll find that fires avoid the wet season, and part of it is only the clouds.

(xev-seasonal-poisson-which)=
## Which one to use

| You want | Use |
|---|---|
| counts of whole years | [the constant rate](#xev-homogeneous-poisson). It's enough |
| a chance for some dates, with little data | two or three waves |
| the same, with thousands of events | anything. One rate a week does it as well |
| to test if the rate is right | the gaps on its clock |

If you remember one thing: **the rate tells you when, its area tells you how many.**

Next is [a rate with covariates](#xev-covariate-poisson), where the winters are no longer alike.

(xev-seasonal-poisson-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_1, \ldots, t_K$ | the first day of each storm | $\mathbb{R}^K$ | years |
| $K$ | number of storms | $\mathbb{N}$ | — |
| $\tau$ | length of the record | $\mathbb{R}_{>0}$ | years |
| $\lambda(t)$ | the rate at the time $t$, also called the intensity | $\mathbb{R}_{>0}$ | storms per year |
| $J$ | number of waves around the year | $\mathbb{N}$ | — |
| $\beta_0, \ldots, \beta_{2J}$ | the level and the waves of the log-rate | $\mathbb{R}^{1 + 2J}$ | — |
| $N(a, b)$ | number of storms between $a$ and $b$ | $\mathbb{N}$ | — |
| $\Lambda$, $\Lambda(t)$ | expected storms in a window, or since the start | $\mathbb{R}_{>0}$ | storms |

A **nat** is the unit of a log-probability with the natural logarithm. The **typical error** is the root of the mean squared error over the simulated records.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-rain-season/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-rain-season). Source: NOAA, GHCN-Daily.
