---
title: "15.1 · Homogeneous Poisson: counts and gaps"
subtitle: "Extremes and events · events in time"
short_title: "15.1 Homogeneous Poisson"
description: "From 2005 to 2017 no major hurricane reached the United States, 11.8 years in a row. Is that luck? A Poisson process with one constant rate answers it: 1 in 700 for a single gap, but 1 in 10 for a record of 126 years, because it has 70 gaps."
label: "xev-homogeneous-poisson"
date: "2026-12-30"
keywords: ["Poisson process", "event times", "counts", "gaps", "exponential law", "memoryless", "return period", "hurricanes", "landfall", "overdispersion", "pyrox-xtreme"]
abbreviations:
  NUTS: No-U-Turn Sampler
  NOAA: the National Oceanic and Atmospheric Administration of the United States
---

+++ {"part": "abstract"}

So far we asked how large an extreme can be. Now we ask how often it comes. On 24 October 2005 Hurricane Wilma reached Florida, and then no major hurricane reached the United States for 11.8 years. Was the coast protected, or was it luck? In this tutorial we give 126 seasons of hurricanes the simplest law there is for events in time: one constant rate, and no memory. It's enough for the counts, and for the long wait too. A gap like that has a chance of 1 in 700. But the record has 70 gaps, so about one record in ten has a wait that long somewhere. We also see where the law fails: by the calendar, the gaps aren't what it says.

+++

(xev-homogeneous-poisson-problem)=
## The problem

In the tutorials on [maxima](#xev-hottest-day), every year gave us one number. Many questions aren't like that. How many marine heatwaves come in ten years? How long until the next storm surge? For these there's no "largest value". There's only a list of times.

Then something strange happens in the list, and people want an explanation. Hurricanes are the best known case. After 2005 the coast of the United States had no major landfall for years. The newspapers called it the hurricane drought. **How long does a wait have to be before we need a reason for it?**

### Running example: hurricanes that reach the United States

We take every hurricane that reached the coast of the contiguous United States from 1900 to 2025. That's 126 seasons and 205 hurricanes. A *major* one has a wind of 96 knots (178 km/h) or more, and there are 70 of them.

::::{figure}
:label: fig-xev-homogeneous-poisson-record

:::{anywidget} figures/homogeneous_poisson.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Blocks stacked for each season from 1900 to 2025: one block for each hurricane that reached the United States, from none to six a season, with major hurricanes in orange. They are spread over the whole record without a clear pattern. A bracket marks 11.8 years from 2005 to 2017 without an orange block"
}
:::

Every season, with one block for each hurricane. Point at a season to see their names.
::::

There's no trend that you'd bet on, and no rhythm. Some seasons have five or six, and 29 have none.

:::{aside}
**Where the data is from.** NOAA's IBTrACS [@knapp2010], which has the position and the wind of every storm, and a mark when it reaches land. We take the date of the first landfall of each hurricane in the United States, and the wind of its strongest. Before 1900 parts of the coast were nearly empty, so a landfall could be missed.
:::

:::{admonition} Look for the holes first
:class: warning

IBTrACS has **no landfall marks from 1976 to 1982**. If you only count marks, you find 7.9 years without a hurricane, and it never happened: Frederic hit Alabama in 1979, and Allen hit Texas in 1980. For these seven seasons we take the landfalls from the tracks. It gives back six hurricanes, two of them major.

A list of events can't tell you that an event is missing. A missing temperature is a gap in the series. A missing hurricane looks exactly like a quiet year.
:::

(xev-homogeneous-poisson-idea)=
## The idea

**ELI5: rain on a tile.** Sit next to a floor tile when it starts to rain, and wait for drops to fall on it. They come at random, a few every minute. You can't say when the next one comes, and it doesn't help to know when the last one came: the rain doesn't keep a list. But you can count for an hour, and then you know the rate. From the rate you know how many drops to expect in the next ten minutes, and how often you'll wait long for one.

That's a Poisson process with a constant rate. "Homogeneous" only means that the rate is the same at all times.

:::{prf:algorithm} Events with a constant rate
:label: xev-homogeneous-poisson-alg

**Input:** a list of event times, and the length of the record.

1. Count the events and divide by the years: that's the rate ([Step 1](#xev-homogeneous-poisson-step-1)).
2. Put a range around it ([Step 2](#xev-homogeneous-poisson-step-2)).
3. Compare the counts and the gaps with the two laws that follow from the rate ([Step 3](#xev-homogeneous-poisson-step-3) and [Step 4](#xev-homogeneous-poisson-step-4)).

**Output:** the chance of any number of events in any time, and how long a wait can be.
:::

(xev-homogeneous-poisson-model)=
## One rate

(xev-homogeneous-poisson-step-1)=
### Step 1: From a rate to counts

Let $\lambda$ be the rate, in hurricanes per season, and $N$ the number that come in $\tau$ seasons. Two assumptions are enough:

:::{prf:assumption} The rate is constant
:label: xev-homogeneous-poisson-a1
:enumerator: A1

In every short time $\mathrm{d}t$, the chance of an event is $\lambda \, \mathrm{d}t$, with the same $\lambda$ at all times.
:::

:::{prf:assumption} No memory
:label: xev-homogeneous-poisson-a2
:enumerator: A2

What happened before doesn't change the chance of an event now.
:::

Then the count has a Poisson law,

$$
P(N = k) = \frac{(\lambda \tau)^k}{k!} e^{-\lambda \tau}
$$ (xev-homogeneous-poisson-eq-count)

Its mean is $\lambda \tau$, and so is its variance. There's only one number to choose, so the law can't be wide *and* have the right mean. That makes it easy to catch when it's wrong.

::::{figure}
:label: fig-xev-homogeneous-poisson-counts

:::{anywidget} figures/homogeneous_poisson.mjs
:css: figures/start.css

{
  "figure": "counts",
  "alt": "Bars with the number of seasons that had 0, 1, 2 and more hurricanes: 29, 35, 34, 17, 6, 3 and 2 of 126. Dots for the Poisson law with a rate of 1.63 follow them: 25, 40, 33, 18, 7, 2 and 1. With the second button the major hurricanes: 73 seasons without any, 40 with one, 10 with two, 2 with three and one with four, and the dots are within one or two seasons of each bar"
}
:::

How many seasons had none, one, two and so on. Move the rate, and see how the dots leave the bars.
::::

The best rate is what you'd guess. All that matters is how many came, and not when:

$$
\log p(t_1, \ldots, t_K) = K \log \lambda - \lambda \tau
$$ (xev-homogeneous-poisson-eq-loglik)

With $K$ events in $\tau$ seasons, it's largest at $\hat\lambda = K / \tau$. For all hurricanes that's $205 / 126 = 1.63$ a season, and for major ones $70 / 126 = 0.56$.

And the dots are close to the bars. The law expects 25 seasons without any hurricane, and there were 29. The variance of the counts is 1.15 times their mean. For a record of this length, anything up to 1.22 is normal.

(xev-homogeneous-poisson-step-2)=
### Step 2: How well do we know the rate?

If 205 came, it could as well have been 190 or 220. So the rate has a range. We take a gamma prior, which has the same form as the likelihood. Then the posterior is a gamma law too, and we don't need to sample anything:

$$
\begin{aligned}
\text{prior:} \quad & \lambda \sim \mathrm{Gamma}(a, b) \\
\text{posterior:} \quad & \lambda \sim \mathrm{Gamma}(a + K, \, b + \tau)
\end{aligned}
$$ (xev-homogeneous-poisson-eq-posterior)

You can read the prior as data that you had before: $a$ events in $b$ seasons. We take $a = 1$ and $b = 0.5$, which is next to nothing.

| | All hurricanes | Major ones |
|---|--:|--:|
| rate, a season | 1.63 (1.45 to 1.82) | 0.56 (0.46 to 0.68) |
| a season without any | 20 % (16 to 24 %) | 57 % (51 to 63 %) |
| in the next 10 seasons | 16 (10 to 23) | 5 (2 to 10) |

The ranges hold 90 %. In the last line there are two reasons for the range: we don't know the rate exactly, and even with the exact rate the count is random. **The second one is much larger.** Another century of data would hardly make the forecast of the next ten seasons better.

:::{dropdown} Code: the landfalls, the rate and the count to come

The file has 58 MB, so the first line takes a moment.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import HomogeneousPoissonProcess

jax.config.update("jax_enable_x64", True)

url = "https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/v04r01/access/csv/ibtracs.NA.list.v04r01.csv"
columns = ["SID", "SEASON", "ISO_TIME", "USA_LAT", "USA_LON", "USA_RECORD", "USA_STATUS", "USA_WIND", "LANDFALL", "DIST2LAND"]
fixes = pd.read_csv(url, skiprows=[1], usecols=columns, keep_default_na=False, dtype=str)
for name in ("SEASON", "USA_LAT", "USA_LON", "USA_WIND", "LANDFALL", "DIST2LAND"):
    fixes[name] = pd.to_numeric(fixes[name], errors="coerce")
fixes = fixes[(fixes.USA_WIND >= 64) & (fixes.USA_STATUS == "HU") & fixes.SEASON.between(1900, 2025)]

# a landfall is a mark, or from 1976 to 1982 the last fix before the track reaches land
marked = fixes.USA_RECORD == "L"
crossed = (fixes.LANDFALL == 0) & (fixes.DIST2LAND > 0) & fixes.SEASON.between(1976, 1982)
lat, lon = fixes.USA_LAT, fixes.USA_LON
states = (lat >= 24.4) & lon.between(-97.6, -66.9)
states &= ~((lon > -79.95) & (lat < 29.0))  # the Bahamas
states &= ~((lon < -97.1) & (lat < 25.9))  # Mexico
there = fixes[(marked | crossed) & states].sort_values("ISO_TIME").groupby("SID")
storms = there.agg(time=("ISO_TIME", "first"), season=("SEASON", "first"), wind=("USA_WIND", "max"))
storms["time"] = pd.to_datetime(storms.time)
storms = storms.sort_values("time")
major = storms[storms.wind >= 96]

years = 126.0
for name, some in {"all": storms, "major": major}.items():
    K = len(some)
    rate = dist.Gamma(1.0 + K, 0.5 + years).sample(jax.random.PRNGKey(0), (100_000,))
    ahead = dist.Poisson(10 * rate).sample(jax.random.PRNGKey(1))
    print(name, K, np.quantile(rate, [0.5, 0.05, 0.95]).round(2), np.quantile(ahead, [0.5, 0.05, 0.95]))


# the same with NUTS: you need it as soon as the rate has more than one unknown
def model(K):
    rate = numpyro.sample("rate", dist.Gamma(1.0, 0.5))
    numpyro.factor("events", HomogeneousPoissonProcess(rate, years).log_prob(jnp.asarray(K)))


run = MCMC(NUTS(model), num_warmup=500, num_samples=2000, progress_bar=False)
run.run(jax.random.PRNGKey(0), len(major))
print("NUTS, major", np.quantile(run.get_samples()["rate"], [0.5, 0.05, 0.95]).round(2))
```
:::

(xev-homogeneous-poisson-step-3)=
### Step 3: From a rate to waits

Now turn it around. You don't wait for a count, you wait for the next event. Let $\Delta t$ be this wait. It's longer than $s$ when nothing comes in a time $s$, and that's [Eq. %s](#xev-homogeneous-poisson-eq-count) with $k = 0$:

$$
P(\Delta t > s) = e^{-\lambda s}
$$ (xev-homogeneous-poisson-eq-wait)

So the gaps have an exponential law, with a mean of $1 / \lambda$. For major hurricanes that's 1.8 years.

People read "once in 1.8 years" as a timetable. It isn't one. **The most common gap is a short one**, and half of them are shorter than 1.2 years. How long do you have to wait until an event has come with a chance $p$? Solve the same equation for $s$:

$$
s_p = -\frac{\log(1 - p)}{\lambda}
$$ (xev-homogeneous-poisson-eq-period)

| Chance of at least one | All hurricanes | Major ones |
|--:|--:|--:|
| 50 % | 0.4 seasons | 1.2 seasons |
| 90 % | 1.4 seasons | 4.1 seasons |
| 99 % | 2.8 seasons | 8.3 seasons |

After 1.8 years, the mean gap, the chance isn't 100 % but 63 %. It's the same 63 % that the 100-year level has [in 100 years](#xev-hottest-day). There it was one extreme a century, here it's a few in ten years, and the law is the same.

:::{important} It's never overdue
Say you've waited $w$ years already. The chance to wait another $s$ is

$$
\begin{aligned}
P(\Delta t > w + s \mid \Delta t > w) &= \frac{e^{-\lambda (w + s)}}{e^{-\lambda w}} \\
&= e^{-\lambda s}
\end{aligned}
$$ (xev-homogeneous-poisson-eq-memory)

and $w$ is gone. In 2016, after eleven years without a major landfall, the chance for the next season was the usual 43 %. It wasn't higher because one was "due", and it wasn't lower because the coast was "safe".
:::

And the record agrees. After a season without a hurricane the next one had 1.57 on average, and after a season with some it had 1.65.

(xev-homogeneous-poisson-step-4)=
### Step 4: The gaps need the right clock

So let's compare the gaps of all 205 hurricanes with the exponential law. On this axis the law is a straight line:

::::{figure}
:label: fig-xev-homogeneous-poisson-gaps

:::{anywidget} figures/homogeneous_poisson.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "Share of the gaps that are longer than so many years, on an axis on which the exponential law is a straight line. By the calendar the curve is a staircase: a third of the gaps are shorter than a month, hardly any are between 3 and 8 months, and then it falls again after one, two and three years. With the season clock the staircase is gone, and the curve follows the line"
}
:::

The share of gaps that are longer than a given time. Start with the calendar, then press "Season clock".
::::

By the calendar it's a staircase. 32 % of the gaps are shorter than a month, and the law says 13 %. Then there's hardly any gap of 3 to 8 months. Of course: hurricanes come from June to November. Two in the same autumn are a few weeks apart, and the next one has to wait for the next summer.

So [A1](#xev-homogeneous-poisson-a1) is wrong, and we knew it from the start. The rate isn't the same in January and in September. It's the same **from one season to the next**.

You can see this with another clock. Let it stand still in winter, and in the season let it run as fast as hurricanes usually come. So it goes fastest in September. On this clock a season has the length 1, and the gaps follow the line. 7 % of them are shorter than a twelfth of a season, where the law says 13 %, and the largest distance between the two curves is 7 points. A true Poisson process with as many events usually has 5, and up to 7.5 is normal.

:::{aside}
In this record the clock is measured from the same hurricanes, so it fits a bit too well. In the next tutorial the season gets a law of its own, and the clock gets a name: the cumulative intensity.
:::

**The lesson for your own events: choose a time step on which the rate can be constant.** For hurricanes and heatwaves count by season. For storm tides, count by winter. If you need the date itself, you need a rate that changes with it.

(xev-homogeneous-poisson-test)=
## Does it hold?

### Was the long wait luck?

From Wilma on 24 October 2005 to Harvey on 26 August 2017 it was 11.8 years. With a rate of 0.56, [Eq. %s](#xev-homogeneous-poisson-eq-wait) gives $e^{-0.56 \times 11.8} = 0.14\,\%$, which is 1 in 700. In most papers that's enough to look for a reason.

But it's the answer to another question. It says how rare such a gap is **if you choose the gap first**. Nobody did. We looked at a century, found the longest gap, and then asked how rare it is. There were 70 chances to find one. So ask for the whole record: draw 126 seasons with a constant rate, and look at the longest wait.

::::{figure}
:label: fig-xev-homogeneous-poisson-again

:::{anywidget} figures/homogeneous_poisson.mjs
:css: figures/start.css

{
  "figure": "again",
  "alt": "Lines with ticks for the major landfalls of 126 years. The real record is on top in orange, with its wait of 11.8 years marked. Below it are 14 records drawn with the same constant rate. They look like the real one, with clusters and long waits, and one or two of them have a wait of 11.8 years or more"
}
:::

The real record on top, and records drawn with a constant rate below. The longest wait of each is marked. Draw 100 more.
::::

**A wait of 11.8 years or more is in 10 % of the records.** The longest one is usually about 8 years, and 13 isn't strange. So the hurricane drought was a bit unusual, and it's no evidence that something had changed. Others came to the same answer from the other side: with simulated hurricane tracks from 1950 to 2012, a wait of nine years comes about once in 177 years, and it's mostly luck [@hall2015].

That doesn't prove that nothing changed. It only says that this gap can't show it. And look at the clusters in the drawn records. They're as striking as the ones in the real record, and there's no reason behind any of them.

### Is the rate the same in both halves?

| | 1900 to 1962 | 1963 to 2025 |
|---|--:|--:|
| all hurricanes | 109 | 96 |
| major ones | 38 | 32 |

Stand at the end of 1962, with 109 hurricanes in 63 seasons, and forecast the next 63. The model says 109, with a range from 86 to 134. It was 96. For the major ones it says 38 (25 to 54), and it was 32.

### Do the ranges hold the truth?

We draw 4,000 records with a rate of 1.6 and count how often the 90 % range of the rate has it inside. We also draw records where the rate changes from season to season, by itself, and the model doesn't know. Then the variance of the counts is larger than their mean:

| Variance over mean | 10 seasons | 30 seasons | 126 seasons |
|--:|--:|--:|--:|
| 1 (constant rate) | 91 % | 89 % | 91 % |
| 1.25 | 88 % | 86 % | 85 % |
| 1.5 | 86 % | 83 % | 82 % |
| 2 | 78 % | 76 % | 77 % |
| 3 | 70 % | 67 % | 66 % |

With a constant rate the range is right, even with ten seasons. When the counts spread more, it's too narrow, and **more data doesn't help**: the range shrinks, but around a law that's wrong.

(xev-homogeneous-poisson-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| all events are in the list | nobody was there, or a file has a hole | a quiet time that ends suddenly | find out when the record is complete, and start there |
| [A1](#xev-homogeneous-poisson-a1), within a year | the events have a season | gaps in a staircase | count by season, or [a seasonal rate](#xev-seasonal-poisson) |
| [A1](#xev-homogeneous-poisson-a1), over the years | the climate changes, or the network grows | two halves with different counts | a rate with [covariates](#xev-covariate-poisson) |
| [A2](#xev-homogeneous-poisson-a2), no memory | an event brings others, like aftershocks | variance over mean far above 1 | [self-exciting events](#xev-ch16) |
| [A2](#xev-homogeneous-poisson-a2), no memory | something has to fill up again, like a geyser | variance over mean below 1 | [renewal](#xev-renewal) |

You don't have to go far for a case that fails. Take *all* the hurricanes of the Atlantic, also those that stay at sea. Since 1966 satellites have watched the whole ocean, so none is missing. From 1966 to 1995 there were 5.6 a season, and from 1996 to 2025 there were 7.7. The ranges of the two rates don't touch.

So the ocean makes more hurricanes than it did, but the number that reach the United States didn't follow. Three out of four never get there, and with so few it's hard to see a change.

(xev-homogeneous-poisson-which)=
## Which one to use

| You want | Use |
|---|---|
| how many events in the next years | the Poisson law, with the rate as uncertain as it is |
| how long until the next one | the exponential law, from *now*, whatever came before |
| whether a wait is unusual | the longest wait of whole simulated records |
| the chance on a given date | not this model |

If you remember one thing: **random events come in clusters and leave long gaps, and neither needs a reason.** Before you explain a gap, count how many gaps you looked at.

Next is [a rate that follows the season](#xev-seasonal-poisson): heavy rain in Valencia, which has its own month.

(xev-homogeneous-poisson-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_1, \ldots, t_K$ | times of the events | $\mathbb{R}^K$ | seasons |
| $K$ | number of events in the record | $\mathbb{N}$ | — |
| $\tau$ | length of the record, or of the time you ask about | $\mathbb{R}_{>0}$ | seasons |
| $N$ | number of events in the time $\tau$ | $\mathbb{N}$ | — |
| $\lambda$, $\hat\lambda$ | the rate, and its most likely value | $\mathbb{R}_{>0}$ | per season |
| $a$, $b$ | the prior: so many events in so many seasons | $\mathbb{R}_{>0}$ | —, seasons |
| $\Delta t$ | the wait until the next event | $\mathbb{R}_{>0}$ | seasons |
| $s$, $w$ | some time ahead, and the time waited already | $\mathbb{R}_{>0}$ | seasons |
| $s_p$ | the time in which an event comes with a chance $p$ | $\mathbb{R}_{>0}$ | seasons |

One season is one year here, because only whole seasons count. The **variance over mean** of the counts is also called their dispersion.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-atlantic-landfalls/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-atlantic-landfalls). Source: IBTrACS v04r01, NOAA National Centers for Environmental Information.
