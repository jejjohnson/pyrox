---
title: "8.1 · A linear trend in the location"
subtitle: "Extremes and events · priors on the trend"
short_title: "8.1 A linear trend"
description: "The hottest day of the year in Seville isn't what it was. We let the GEV move along a straight line in time, look at what the prior on the slope claims, and get a 100-year level that has a date on it. Then we ask how many years a record needs before a slope shows at all."
label: "xev-linear-trend"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "linear trend", "climate change", "slope", "prior", "return level", "detection", "NumPyro", "NUTS", "Seville", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: no-U-turn sampler
---

+++ {"part": "abstract"}

So far every year in this series was like every other year. In a warming climate that's wrong, and here we take the smallest step away from it: the location of the GEV follows a straight line in time. It costs one more number, the slope. For Seville that's 0.21 °C in ten years, from 0.05 to 0.37. So "the 100-year heat" now needs a date: 45.7 °C in the climate of 1951, and 47.2 °C in the one of 2022. The catch is that a slope like this hides very well. On made-up records it shows in 65 % of those with 72 years, and in 10 % of those with 30. And what happens after the last year is not in the data at all. It's in the line that you chose.

+++

(xev-linear-trend-problem)=
## The problem

In [1.1](#xev-hottest-day) we fitted one law to 72 summers of Seville and got a 100-year level of 46.6 °C. At the end of that page we cut the record in two. The first half said 45.8 °C, and the second half 47.6 °C. Which of the three numbers would you give to somebody who builds a hospital?

You know this from sea level. A storm surge is measured from the mean sea level, and the mean sea level is rising. If you put all the surges of a century in one bag, the old ones are too low and the new ones too high, and the bag describes a sea that never existed. **You have to say how the reference moves, before you can say what's extreme.**

**So how do you let a law of extremes move in time, what do you have to believe to do it, and when can the data see it?**

### Running example: The hottest day of the year in Seville

The hottest day of each year at Seville airport, from 1951 to 2022, once more:

::::{figure}
:label: fig-xev-linear-trend-record

:::{anywidget} figures/linear_trend.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Every day in Seville from 1951 to 2022 as a grey dot, and the hottest day of each year as a black one, between 38.4 and 46.6 degrees. The black dots scatter by nearly two degrees from year to year. With the eye alone one can hardly see that they climb"
}
:::

Every day in grey, the hottest one of each year in black. Point at a year.
::::

Do the black dots climb? I can't tell by eye. They jump by almost 2 °C from one year to the next, and whatever the climate does over 72 years has to be found under that.

(xev-linear-trend-idea)=
## The idea

**ELI5: marks on the door frame.** Every birthday a child jumps as high as they can and you make a mark on the door frame. Some years they had a good jump, some years a bad one. How high will the mark be next year? If you take the average over all birthdays, you'll guess too low, because the child is growing. The jump is one thing, and the child under it is another. So you draw a line for how tall the child is, and measure every jump from that line.

Just don't extend the line until they're forty.

:::{prf:algorithm} A GEV that moves along a line
:label: xev-linear-trend-alg

**Input:** yearly maxima with their years.

1. Give the location a slope ([Step 1](#xev-linear-trend-step-1)).
2. Count the years from the middle of the record ([Step 2](#xev-linear-trend-step-2)).
3. Put a prior on the slope, and look at what it claims in °C ([Step 3](#xev-linear-trend-step-3)).
4. Draw from the posterior ([Step 4](#xev-linear-trend-step-4)).
5. Read the return level *for a year* ([Step 5](#xev-linear-trend-step-5)).

**Output:** a slope with a range, and return levels with a date.
:::

(xev-linear-trend-model)=
## The model, piece by piece

(xev-linear-trend-step-1)=
### Step 1: One more number

:::{prf:assumption} The law slides, and doesn't change its form
:label: xev-linear-trend-a1
:enumerator: A1

The maximum of year $t$ follows a GEV with location $\mu_t$, and the same scale $\sigma$ and shape $\xi$ in every year. Given the law, the years are independent.
:::

:::{prf:assumption} A straight line
:label: xev-linear-trend-a2
:enumerator: A2

The location changes by the same amount every year.
:::

Together:

$$
\begin{aligned}
y_t &\sim \text{GEV}(\mu_t, \sigma, \xi) \\
\mu_t &= \mu_0 + \beta x_t \\
x_t &= (t - t_0) / 10
\end{aligned}
$$ (xev-linear-trend-eq-model)

$x_t$ counts decades from some year $t_0$, so $\beta$ is the slope in °C per ten years. $\mu_0$ is the location in the year $t_0$. It's a linear regression, but the noise around the line is a GEV and not a normal law.

Why does the location get the slope, and not the scale or the shape? Because we can see it best. We'll let the other two move in [8.4](#xev-all-moving), and it doesn't go well.

::::{figure}
:label: fig-xev-linear-trend-dial

:::{anywidget} figures/linear_trend.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "The 72 yearly maxima of Seville with a line for the location and a dashed line for the 100-year level. Two sliders change the slope and the height. With the best fit the line rises by 1.5 degrees from 1951 to 2022, and the 100-year level rises with it, from 45.7 to 47.2 degrees"
}
:::

Lean the line yourself, and watch how much the fit gets worse. The scale and the shape stay at their best values.
::::

Try a slope of zero. The fit only gets worse by about 2 nats. That's a hint, not a proof, and we'll come back to it. Note also that the dashed line moves together with the solid one. **If only the location moves, every return level moves by the same amount.**

(xev-linear-trend-step-2)=
### Step 2: Where do you start to count?

Uses [Step 1](#xev-linear-trend-step-1).

Mathematically $t_0$ doesn't matter. Put it anywhere and you can describe the same lines. For the sampler it matters a lot. If you plug in the calendar year as it is, $t_0$ is the year 0, and $\mu_0$ is the hottest day in Seville when Augustus was emperor, about 1 °C. Tilt the line a tiny bit in 1986 and that number changes by degrees.

So $\mu_0$ and $\beta$ are tied together, and NUTS has to crawl through a very thin and long valley. For this table $\mu_0$ has a prior of ±50 °C, because the year 0 is a long way off:

| $t_0$ | Correlation of $\mu_0$ and $\beta$ | Steps for one draw | 2,000 draws are worth |
|---|--:|--:|--:|
| the year 0 | −1.00 | 372 | 520 |
| 1951, the first year | −0.86 | 14 | 910 |
| 1986.5, the middle | 0.01 | 10 | 1,570 |

**Subtract the middle of your record, always.** It's free, and it also gives $\mu_0$ a meaning: the location in an average year of the record. Then the prior that we used before, $\mu_0 \sim \mathcal{N}(40, 5^2)$, still makes sense.

(xev-linear-trend-step-3)=
### Step 3: What does a prior on the slope claim?

Uses [Step 2](#xev-linear-trend-step-2).

:::{prf:assumption} The slope is of a size that climates have
:label: xev-linear-trend-a3
:enumerator: A3

$\beta \sim \mathcal{N}(0, 0.5^2)$, in °C per ten years. The others are those of [1.1](#xev-hottest-day-a3): $\mu_0 \sim \mathcal{N}(40, 5^2)$, $\sigma \sim \mathcal{N}^{+}(0, 5^2)$ and $\xi \sim \mathcal{N}(0, 0.2^2)$.
:::

As with [the shape](#xev-shape-prior-step-1), don't judge a prior in its own units. Ask what it says about something that you can picture. How far does the law move from 1951 to 2022?

::::{figure}
:label: fig-xev-linear-trend-belief

:::{anywidget} figures/linear_trend.mjs
:css: figures/start.css

{
  "figure": "belief",
  "alt": "Three curves over the slope: the prior, what the record says alone, and the posterior. The record alone peaks near 0.21 degrees in ten years and reaches from 0.05 to 0.38. With a prior of plus minus 0.5 or 2 the posterior lies on top of the record's curve. With one of plus minus 0.05 it is squeezed towards zero, at 0.04"
}
:::

The prior on the slope, the record alone, and what comes out. Compare ±0.05 with ±2.
::::

| Prior on $\beta$ | Change from 1951 to 2022 that it allows | Posterior slope | 100-year level in 2072 |
|---|--:|--:|--:|
| ±0.05 | ±0.6 °C | 0.04 (−0.03 to 0.12) | 47.0 °C (46.0 to 48.5) |
| ±0.2 | ±2.3 °C | 0.17 (0.03 to 0.32) | 48.0 °C (46.6 to 49.9) |
| **±0.5** | ±5.8 °C | 0.21 (0.05 to 0.37) | 48.3 °C (46.8 to 50.2) |
| ±2 | ±23 °C | 0.21 (0.05 to 0.38) | 48.3 °C (46.8 to 50.3) |

The second column is 90 % of the prior. The last prior allows that Seville got 23 °C hotter since 1951. That's absurd, and it does no harm, because 72 years know better. The first one is the dangerous one. It sounds careful, "let's not claim a trend", and it takes most of the trend away. **A prior that's tight around zero isn't neutral. It's a strong claim that nothing changes.**

(xev-linear-trend-step-4)=
### Step 4: Fit it

Uses [Step 2](#xev-linear-trend-step-2) and [Step 3](#xev-linear-trend-step-3).

It's the model of [6.2](#xev-shape-prior-step-4) with one more line:

:::{dropdown} Code: the moving law in NumPyro

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_return_level, gev_survival

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip
years = np.arange(1951, 2023)
decades = lambda t: (t - years.mean()) / 10  # from the middle of the record


def model(x, y):
    middle = numpyro.sample("middle", dist.Normal(40.0, 5.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 0.5))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(middle + slope * x, scale, shape), obs=y)


start = init_to_value(values={"middle": y.mean(), "slope": 0.0, "scale": y.std(), "shape": 0.01})
kernel = NUTS(model, target_accept_prob=0.95, init_strategy=start)
run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), jnp.asarray(decades(years)), y)
s = run.get_samples()
low, middle, high = np.quantile(s["slope"], [0.05, 0.5, 0.95])
print(f"slope {middle:.2f} °C in ten years ({low:.2f} to {high:.2f}), above zero with a chance of {(s['slope'] > 0).mean():.1%}")
```
:::

As in [1.1](#xev-hottest-day-step-4), the chains start at the data. NUTS may still warn about a few draws (divergences), at the edge where one of the 72 years would be impossible. I computed the same posterior a second way, with weighted draws and no chain, and the slope is the same to within 0.01. What comes out:

| | Stands still | Moves |
|---|--:|--:|
| slope $\beta$, °C in ten years | — | 0.21 (0.05 to 0.37) |
| location $\mu_0$ | 41.7 °C | 41.8 °C |
| scale $\sigma$ | 1.67 °C (1.46 to 1.95) | 1.63 °C (1.42 to 1.91) |
| shape $\xi$ | −0.22 (−0.33 to −0.08) | −0.22 (−0.34 to −0.09) |

The slope is above zero with a chance of 98 %. Over the 72 years that's 1.5 °C.

Look at the scale. You often read that a law that stands still hides the trend in its scale. In Madrid it does, as we saw in [7.1](#xev-warming). Here it's only 0.04 °C. Seville's trend is small next to the noise of single years, and a bit of trend adds hardly anything to a lot of noise. So the scale won't warn you. Neither will a QQ plot, as we saw in [6.3](#xev-diagnostic-plots).

(xev-linear-trend-step-5)=
### Step 5: A return level with a date

Uses [Step 1](#xev-linear-trend-step-1) and [Step 4](#xev-linear-trend-step-4).

Take the formula of the return level and put in the location of the year:

$$
\begin{aligned}
y_T(t) &= \mu_t + \frac{\sigma}{\xi} \left\{ r^{-\xi} - 1 \right\} \\
r &= -\log\left( 1 - \tfrac{1}{T} \right)
\end{aligned}
$$ (xev-linear-trend-eq-level)

$y_T(t)$ is what a year is hotter than with a chance of $1/T$, *if the climate were that of year $t$*. Nobody has to live through a hundred copies of 2022 for that. It's the chance in one year, and that always makes sense.

::::{figure}
:label: fig-xev-linear-trend-levels

:::{anywidget} figures/linear_trend.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "The 100-year level of each year from 1951 to 2072 with a 90 percent band. With the moving law it climbs from 45.7 to 47.2 degrees in 2022, and on to 48.3 in 2072, where the band reaches from 46.8 to 50.2. With the law that stands still it's flat at 46.6"
}
:::

Return levels for the climate of each year. The rings are 2023 to 2026, which the fit hasn't seen.
::::

| Climate of | 100-year level | A year above 45 °C has a chance of |
|---|--:|--:|
| 1951 | 45.7 °C (44.8 to 47.3) | 3 % (1 to 8) |
| 1986 | 46.4 °C (45.7 to 47.9) | 7 % (4 to 12) |
| 2022 | 47.2 °C (46.3 to 48.7) | 14 % (7 to 25) |
| 2050, if the line goes on | 47.8 °C (46.6 to 49.5) | 23 % (9 to 44) |
| stands still | 46.6 °C (45.9 to 48.1) | 8 % (4 to 13) |

1.5 °C doesn't sound like much. But the tail is steep there, so **the same small step makes a summer above 45 °C nearly five times as likely, from once in 33 years to once in 7.** That's why a change in extremes is easier to notice in counts than in degrees.

:::{dropdown} Code: levels and chances for a year

```python
for year in (1951, 1986, 2022, 2050):
    place = s["middle"] + s["slope"] * decades(year)
    low, level, high = np.quantile(gev_return_level(100.0, place, s["scale"], s["shape"]), [0.05, 0.5, 0.95])
    chance = np.median(gev_survival(45.0, place, s["scale"], s["shape"]))
    print(f"{year}: {level:.1f} °C ({low:.1f} to {high:.1f}), above 45 °C with a chance of {chance:.0%}")
```
:::

(xev-linear-trend-test)=
## Does it hold?

### How long does a record have to be?

Here we need slopes that we know. So we make 400 records for each length and each slope, from a law like Seville's, and count how often the posterior is at least 95 % sure that the slope is above zero.

::::{figure}
:label: fig-xev-linear-trend-judge

:::{anywidget} figures/linear_trend.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "The share of made-up records in which a slope shows, against the length of the record. Without a slope it stays below 6 percent. A slope of 0.2 degrees in ten years shows in 10 percent of the records of 30 years, 27 percent with 50, 65 percent with 72 and 95 percent with 100. A slope of 0.4 shows in 72 percent with 50 years"
}
:::

How often a slope shows. The grey line has no slope, so everything there is a false alarm.
::::

With 30 years, a slope like Seville's shows in 10 % of the records. (With so few years the prior also has a say, and it says zero.) The other 90 % would make you write "no significant trend", and all of them have one. **"We found no trend" says something about the length of your record before it says anything about the climate.** It's the same with a trend in sea level from a satellite that has only flown for ten years.

The ranges are fine, by the way. The 90 % range holds the true slope in 87 to 99 % of the records. It's just very wide when the record is short.

### Is the moving law always better?

You'd think so when the truth moves. Take a slope of 0.2 °C in ten years, and ask both laws for the 100-year level in the *last* year of the record:

| Length | Typical error, moves | Typical error, stands still |
|--:|--:|--:|
| 30 years | 0.73 °C | **0.64 °C** |
| 50 years | 0.53 °C | **0.46 °C** |
| 72 years | **0.46 °C** | 0.53 °C |
| 100 years | **0.44 °C** | 0.62 °C |

With 50 years or less, the law that's wrong wins. Its error from ignoring the trend is smaller than the error that you make by guessing the slope. But look at how the right column goes: from 50 years on it gets *worse* with more data. The older years pull it to a climate that's gone. With 100 years its whole 90 % range is too low in 21 % of the records, and it should be 5.

So that's the trade. A slope is worth its price when the record is long enough that the trend across it is bigger than what you don't know about it. If Seville's slope is 0.2, we're just past that point. If it's 0.1, which the record allows too, standing still would even win with 100 years.

### Would it have predicted the next year?

And now the real years. Stand at the end of 1980, fit both laws to what's known then, and score the maximum of 1981. Then stand in 1981, and so on until 2026:

::::{figure}
:label: fig-xev-linear-trend-ahead

:::{anywidget} figures/linear_trend.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "The lead of the moving law over the one that stands still, added up over the years from 1981 to 2026. It falls to minus 1 nat around 2002, comes back to zero around 2018, and ends at plus 1.9 in 2026. Nearly all of the gain is in the last ten years"
}
:::

The lead of the moving law, added up. Point at a year to see what it did.
::::

Apart from the record heat of 1995, the slope mostly cost something at first. In 2002 you'd have said that it was a bad idea. Nearly all of the gain is from the last ten years, and at the end the moving law leads by 1.9 nats. But the single years jump so much that this sum is only known to about ±1.6. So the years lean towards the slope, and they don't prove it. I think that's an honest summary of what one thermometer can say.

What a single station can't do, a region can. In [7.1](#xev-warming) we put the warming of the globe in place of the calendar, for all of Iberia.

### Move the start

One more test, and it's a simple one. Leave out the first years:

| Record starts in | Slope, °C in ten years |
|---|--:|
| 1951 | 0.21 (0.05 to 0.37) |
| 1961 | 0.27 (0.07 to 0.47) |
| 1971 | 0.37 (0.11 to 0.62) |
| 1981 | 0.23 (−0.10 to 0.56) |
| 1991 | 0.23 (−0.25 to 0.71) |

From 1951 to 1971 the slope nearly doubles, and then it comes back. The ranges overlap a lot, so that may well be luck. But it's also what you'd see if the seventies were a cool dip and the warming started after them. **A line has no way to say that.** It gives you one slope for all the years, and the slope depends on where you begin.

(xev-linear-trend-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-linear-trend-a1), only the location moves | summers get more variable as well | the late years scatter more around the line | let the scale move too ([8.4](#xev-all-moving)) |
| [A2](#xev-linear-trend-a2), a straight line | the warming speeds up, or pauses | the slope changes with the first year | a smooth curve ([8.2](#xev-splines)) |
| [A2](#xev-linear-trend-a2), a straight line | the station moved, or a new thermometer | a step, with flat parts on both sides | find the date, and give each part its own location |
| [A2](#xev-linear-trend-a2), after the last year | always | nothing, that's the problem | tie it to something that has a future, like the warming of the globe ([7.1](#xev-warming)) |
| [A3](#xev-linear-trend-a3), a sensible size | another variable or unit | the prior and the record hardly overlap | think again in the units of the data |

The fourth row is the important one. The band in 2072 is 3.4 °C wide, and it's still too narrow, since it takes the line for granted. It knows that we aren't sure about the slope. It doesn't know that we aren't sure about the *line*.

(xev-linear-trend-which)=
## Which one to use

| You have | Take |
|---|---|
| less than about 50 years, and no other information | a law that stands still, and say that you couldn't have seen a trend |
| a long record, and a question about today | a line |
| a question about 2070 | not a line in time alone |
| a slope that changes when you move the start | something smoother than a line |
| many stations nearby | all of them together, they share the trend |

If you remember one thing: **a return level in a changing climate has a date. Say which year you mean.**

A line was the simplest guess. Next we let the data draw the curve, and only ask that it's smooth: [P-splines](#xev-splines).

(xev-linear-trend-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest day of year $t$ | $\mathbb{R}$ | °C |
| $\mu_t$ | location of the GEV in year $t$ | $\mathbb{R}$ | °C |
| $\mu_0$ | location in the year $t_0$ | $\mathbb{R}$ | °C |
| $\beta$ | slope of the location | $\mathbb{R}$ | °C per ten years |
| $x_t$ | decades since $t_0$ | $\mathbb{R}$ | ten years |
| $t_0$ | where we start to count, the middle of the record | $\mathbb{R}$ | year |
| $\sigma$, $\xi$ | scale and shape, the same in all years | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $y_T(t)$ | return level for the period $T$ in the climate of year $t$ | $\mathbb{R}$ | °C |
| $r$ | $-\log(1 - 1/T)$ | $\mathbb{R}_{>0}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-moving-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-moving-heat). Source of the days: NOAA [@menne2012].
