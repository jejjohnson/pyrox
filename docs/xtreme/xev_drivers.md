---
title: "16.4 · A background that moves with covariates"
subtitle: "Extremes and events · self-exciting events"
short_title: "16.4 A moving background"
description: "After a rainy day in Valencia another one is six times more likely. Does rain bring rain, or does the same low bring both? We give a Hawkes process a background that follows the season and the lows, and see how many children are left. Then we make records without any triggering, and find some anyway."
label: "xev-drivers"
date: "2026-12-30"
keywords: ["Hawkes process", "covariates", "background rate", "triggering", "confounding", "Valencia", "rain", "cut-off low", "seasonality", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

After a wet day in Valencia the next day is wet in 22 % of the cases. On any day it's 3.5 %. A Hawkes process looks at this and says: rain brings rain. But a season also puts wet days close together, and so does a low that stays for two days. Here we let the background $\mu_b$ move with both. After a dry day, a low nearby makes a wet day nine times more likely, and on 35 hidden years the lows are worth more than the triggering. The children go down from 0.27 to 0.22. They don't go to zero. **So count children only after you've put in all the drivers you know, and don't take the ones that are left for a cause.** In records that we made without any triggering, a process that knows of no driver still finds 0.19.

+++

(xev-drivers-problem)=
## The problem

In [16.1](#xev-hawkes) every quake set off others, and the background was a constant. For quakes that's fine. The Earth pushes at the same speed all year.

The rain isn't like that. Autumn is wet and July is dry. And sometimes a low sits south of Spain, turns the wind, and pushes humid air from the sea against the coast for days. If you give such a record to a Hawkes process, it only has one way to explain two wet days in a row: the first one set off the second.

You know this problem from the ocean. Two moorings warm up on the same day. Did one warm the other? Or did an eddy pass both? **How do we tell triggering from a driver that we forgot?**

### Running example: the wet days of Valencia

It's the daily rain of [1.2](#xev-normal-tail), from 1950 to 2024. A *wet day* has 10 mm or more. There are 947, one day in 29. For the lows we take their centres, every six hours, as found in the ERA5 reanalysis [@li2026].

First we look at where the lows are on the days when it rains:

::::{figure}
:label: fig-xev-drivers-map

:::{anywidget} figures/drivers.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia in boxes. In each one is the chance of a wet day in Valencia if a low is there. Around the Strait of Gibraltar and the Alboran Sea it's 25 to 32 percent. Over the Bay of Biscay and north of the Pyrenees it's 1 to 6 percent"
}
:::

If there's a low in this box, how often is it a wet day in Valencia? On any day it's 3.5 %.
::::

The rain doesn't come when the low is over Valencia. It comes when it's to the southwest. Air turns against the clock around a low, so then the wind in Valencia comes from the sea.

:::{aside}
**Where the data is from.** NOAA's daily rain at Valencia [@menne2012], with 306 missing days. The lows are those of Li (2026), with a licence that lets you use them (CC BY 4.0).
:::

(xev-drivers-idea)=
## The idea

**ELI5: yawning.** In a lecture one student yawns, and then another one. Is yawning contagious? Maybe. But maybe the room is just warm and the lecture long. If you only count the yawns, you can't tell. You need a thermometer. If you know how warm it is at each moment, you can ask: are there more yawns after a yawn than the warm room explains?

The thermometer is the covariate. Whatever it explains isn't contagion. What's left could be contagion, or something else that you didn't measure.

:::{prf:algorithm} Triggering or driver?
:label: xev-drivers-alg

**Input:** the days with an event, and the covariates of each day.

1. Let the background follow the covariates, and add the children on top ([Step 1](#xev-drivers-step-1)).
2. Fit it with and without each part, and score them on hidden years ([Step 2](#xev-drivers-step-2)).
3. Split the rate of each day into its parts ([Step 3](#xev-drivers-step-3)).
4. Make records without any children, and see how many you find ([Step 4](#xev-drivers-step-4)).

**Output:** what each driver does, and what's left for the triggering.
:::

(xev-drivers-model)=
## The model

(xev-drivers-step-1)=
### Step 1: A background that moves

The rate has the two parts of [16.1](#xev-hawkes). But now the background follows covariates $\mathbf{x}_t$, as in [15.3](#xev-covariate-poisson):

$$
\lambda(t \mid \mathcal{H}_t) = \underbrace{\exp(\mathbf{x}_t^\top \boldsymbol{\beta})}_{\text{background}} + \underbrace{\sum_{t_k < t} \phi(t - t_k)}_{\text{children}}
$$ (xev-drivers-eq-rate)

The background is an exponential of a sum, so each covariate multiplies it. The children are added. That's the difference that lets us tell them apart: **a driver works on every day, also when it was dry before. A child needs a parent.**

We have one number a day, so the process goes in steps of a day. The kernel does too. Of the $n^\star$ children of a wet day, a share $1 - r$ comes on the next day, and each day later it's $r$ times the day before:

$$
\lambda_d = e^{\mathbf{x}_d^\top \boldsymbol{\beta}} + n^\star (1 - r) \sum_{k \ge 1} r^{k-1} y_{d-k}
$$ (xev-drivers-eq-daily)

$y_d$ is 1 on a wet day and 0 on a dry one. The chance that a day is wet is the chance of at least one event:

$$
p(y_d = 1) = 1 - e^{-\lambda_d}
$$ (xev-drivers-eq-chance)

The covariates are

- three waves around the year, as in [15.2](#xev-seasonal-poisson),
- the closeness of the nearest low to the place where lows bring rain, $e^{-\frac{1}{2}(\text{distance} / \ell)^2}$. It's 1 if the low is right there, and close to 0 if it's far away.

We don't choose the place by hand. We try 231 of them and take the one that explains the first 40 years best. It's at 36° N and 3° W, in the Alboran Sea, with $\ell$ = 400 km.

:::{prf:assumption} We know the drivers
:label: xev-drivers-a1
:enumerator: A1

Everything that moves the background is in $\mathbf{x}_t$. Given that, a wet day only comes from the background or from an earlier wet day.
:::

You can't check [A1](#xev-drivers-a1), and it's never quite true. Keep it in mind when we get to the numbers.

(xev-drivers-step-2)=
### Step 2: Take the parts out

We fit six rates to 1950–1989. Then we hide 1990–2024, with 440 wet days, and ask how likely each rate finds them:

| Background | No children | With children | Children $n^\star$ |
|---|--:|--:|--:|
| constant | 0 | 119 | 0.27 |
| season | 42 | 148 | 0.25 |
| season and lows | 172 | **253** | **0.22** |

The first two columns are nats better than a constant rate, for all the hidden years together. The children are from the whole record, and their 90 % range is about 0.03 to each side.

Read the last line first. **You need both parts.** Added to the season, the lows gain 131 nats and the children 106, and the children still add 80 that the lows can't explain. And look at the last column. Each driver that we add takes some of the children away. The model now gives these days to the season, or to a low that stayed.

The effect of the low is large. Right at the place it multiplies the background by 30 (25 to 38). That's a little too much, as we'll see [below](#xev-drivers-test).

:::{dropdown} Code: a Hawkes process with a moving background

Our record only says if a day was wet, not when it rained. So the process goes in steps of a day, and its likelihood is short enough to write ourselves. If you have the times of your events, `pyrox-xtreme` does it for you. That's in the second block.

```python
import io
import urllib.request
import zipfile

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS

jax.config.update("jax_enable_x64", True)

# the rain of each day in Valencia, in tenths of a millimetre
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.astype(float).to_numpy() / 10, pd.to_datetime(table.DATE))
rain = rain.asfreq("D").loc["1950":"2024"]
wet = jnp.asarray(rain.fillna(0).to_numpy() >= 10, float)
there = rain.notna().to_numpy()

# the lows of Li (2026), 195 MB
source = "https://zenodo.org/api/records/24207510/files/ERA5_NH_Cyclone_System_Tracks_1940-2024.zip/content"
archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(source).read()))
lows = []
for name in archive.namelist():
    if name.endswith(".csv"):
        rows = pd.read_csv(archive.open(name), usecols=["dtime", "lat", "lon", "type"])
        near = rows.lat.between(28, 50) & rows.lon.between(-20, 15)
        lows.append(rows[near & (rows.type != 0)])
lows = pd.concat(lows, ignore_index=True)

# how close the nearest low of each day comes to 36° N, 3° W
lat, lon = np.radians(lows.lat), np.radians(lows.lon)
north, east = np.radians(36.0), np.radians(-3.0)
angle = np.arccos(np.sin(lat) * np.sin(north) + np.cos(lat) * np.cos(north) * np.cos(lon - east))
day = pd.to_datetime(lows.dtime.astype(str).str[:8])
close = np.exp(-0.5 * (6371 * angle / 400) ** 2).groupby(day).max()
close = close.reindex(rain.index).fillna(0).to_numpy()

turn = 2 * np.pi * (rain.index.dayofyear.to_numpy() - 0.5) / 365.25
waves = [f(k * turn) for k in (1, 2, 3) for f in (np.cos, np.sin)]


def model(covariates):
    level = numpyro.sample("level", dist.Normal(np.log(0.035), 1.5))
    beta = numpyro.sample("beta", dist.Normal(0, 1).expand([6]).to_event(1))
    log_background = level + jnp.stack(waves, 1) @ beta
    if covariates:
        low = numpyro.sample("low", dist.Normal(0, 3))
        log_background += low * close
    children = numpyro.sample("children", dist.Uniform(0, 1))
    stay = numpyro.sample("stay", dist.Uniform(0, 1))

    # what is left on each day of the wet days before it
    def step(left, y):
        return stay * left + y, left

    left = jax.lax.scan(step, 0.0, wet)[1]
    rate = jnp.exp(log_background) + children * (1 - stay) * left
    log_prob = jnp.where(wet > 0, jnp.log(-jnp.expm1(-rate)), -rate)
    numpyro.factor("days", jnp.where(there, log_prob, 0.0).sum())


for covariates in (False, True):
    chain = MCMC(NUTS(model), num_warmup=300, num_samples=500, progress_bar=False)
    chain.run(jax.random.key(0), covariates)
    draws = chain.get_samples()
    print("with the lows" if covariates else "season only")
    print("children", np.quantile(draws["children"], [0.5, 0.05, 0.95]).round(2))
    if covariates:
        print("a low multiplies by", np.exp(np.quantile(draws["low"], [0.5, 0.05, 0.95])).round(0))
```

With event times you give the background to `ExponentialHawkes` as a Poisson process. Here it has one rate for each day:

```python
from pyrox_xtreme.point_processes.operators import ExponentialHawkes, InhomogeneousPoissonProcess


def hawkes(log_background, children, delay):
    n_days = len(log_background)
    background = InhomogeneousPoissonProcess.from_piecewise_constant(jnp.arange(n_days + 1.0), jnp.exp(log_background))
    return ExponentialHawkes(background, children / delay, 1 / delay, observation_window=n_days)


# in a model: numpyro.factor("events", hawkes(log_background, children, delay).log_prob(times, mask))
```
:::

(xev-drivers-step-3)=
### Step 3: Split the rate of a day

Since the parts are added, you can split each day:

::::{figure}
:label: fig-xev-drivers-parts

:::{anywidget} figures/drivers.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "The rain of some weeks on top, and below the rate of each day as stacked bars. The season is a thin strip of 0.03 to 0.05. On 29 October 2024 a low lifts the rate to about 1. After each wet day the rain before lifts it to about 0.2 for a day or two"
}
:::

Rain on top, and the rate below in three colours. On 29 October 2024 the rate is the highest of that autumn, but this gauge had 1.3 mm. The heavy rain fell further inland.
::::

Over the 75 years, 57 % of the rate is the season, 24 % the lows, and 20 % comes from the wet days before (rounded).

Does the model get the days right? There are four kinds of them: with a low nearby or without one, and wet or dry the day before.

::::{figure}
:label: fig-xev-drivers-kinds

:::{anywidget} figures/drivers.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "Bars for four kinds of days. What came: 2.5 percent wet days without a low and dry before, 19 percent without a low and wet before, 22 percent with a low and dry before, 40 percent with both. The model with both parts says 2.5, 19, 22 and 38 percent. With only the rain before it says 3 percent for a low after a dry day, and with only the lows 4 percent after a wet one"
}
:::

Black is the record. Take a part out of the model and see which bars go wrong.
::::

**A dry day before and a low nearby: 22 % were wet.** A Hawkes process without covariates says 3 %, since nothing has happened yet. This is why it never sees the first event of a burst. The low does.

(xev-drivers-step-4)=
### Step 4: Records without children

Now the test that you should always do. We take the season and the lows, and make 100 records of 75 years where no wet day ever sets off another one. Then we fit a Hawkes process to them.

::::{figure}
:label: fig-xev-drivers-found

:::{anywidget} figures/drivers.mjs
:css: figures/start.css

{
  "figure": "found",
  "alt": "A dot for each made record. The truth is no children. With a constant background the fits find about 0.19, with the season 0.03, with the season and the lows 0.02. If the records do have 0.22 children, the three backgrounds find 0.25, 0.23 and 0.21"
}
:::

Each dot is a record of 75 years. The dashed line is the truth.
::::

**With a constant background we find 0.19 children. There are none.** And the range doesn't warn you. It goes from 0.13 to 0.26 in a typical record. [16.3](#xev-branching) told us that a range only knows the noise, and this is the same trap again.

If we do put 0.22 children into the records, all three find some. But the 90 % range of the constant background has the truth in only 45 % of the records. With the season it's 80 %, and with the lows too 91 %.

(xev-drivers-test)=
## Does it hold?

### Is one memory as good as another?

So far the children came quickly, with a mean delay of 1.4 days. What if we look for a longer memory? We hold the delay fixed and fit the rest:

::::{figure}
:label: fig-xev-drivers-memory

:::{anywidget} figures/drivers.mjs
:css: figures/start.css

{
  "figure": "memory",
  "alt": "Children of a wet day against the mean delay from 1.5 to 90 days. With a constant background they rise from 0.28 to 0.47. With the season they rise to 0.36 and fall again. With the season and the lows they stay near 0.24 and fall to 0.10 at 90 days"
}
:::

The longer the memory, the more it looks like a season.
::::

With a delay of 30 days and a constant background, a wet day has 0.46 children. It's not hard to guess what they are: October. A wet day in October has many others in the weeks around it, and none of them needs it. With the season and the lows it's 0.19.

The scores would warn you here. With a constant background the short memory gains 252 nats over no children, and the one of 30 days only 72. But if you'd only tried the long one, you'd have got 72 nats and a wrong story. **A slow kernel can stand in for a season that you left out.** So be careful with the power law of [16.2](#xev-kernels) if your record has seasons.

### Is the effect of a low right?

We sort the days by how close the low came:

| Closeness | Days | Wet | The model says |
|---|--:|--:|--:|
| 0.3 to 0.5 | 632 | 13 % | 10 % |
| 0.5 to 0.7 | 288 | 22 % | 16 % |
| 0.7 to 0.9 | 223 | 28 % | 27 % |
| 0.9 to 1 | 137 | **28 %** | **41 %** |

Not quite. The real effect stops growing when the low is near enough, and ours goes on. A low right at the place doesn't bring more rain than one 300 km away. A curve that can flatten would fix this, for example a spline of the closeness.

### Do made records look real?

We let each model make 500 records of 75 years:

| | Wet after wet | Busiest week |
|---|--:|--:|
| **the record** | **202** | **5** |
| season | 29 to 51 | 3 to 5 |
| season and lows | 43 to 67 | 3 to 5 |
| season, lows, children | 158 to 211 | 5 to 7 |

The middle column counts the wet days that come right after another wet day. The season and the lows together only give a quarter of what we see. So there's a memory that our drivers don't have.

### Does rain bring rain, then?

We don't know, and the model can't tell us. There are good reasons for both. Wet ground gives water back to the air. But more likely the air was still humid, the sea was still warm, and there was a trough higher up that has no centre at the ground. None of them is in $\mathbf{x}_t$. **0.22 (0.19 to 0.25) is what's left after the drivers we have.** If the ones we miss also bunch the wet days, and these three would, then the real triggering is smaller.

For a forecast this doesn't matter. The rain of yesterday helps you, whatever the reason. It matters if you want to change something. If you could stop the rain of today, would tomorrow be drier? For quakes and for epidemics that's a real question.

(xev-drivers-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-drivers-a1), we know the drivers | something you didn't measure lasts for days | children that go down with every driver you add | add it, or call them "what's left" |
| the driver works on the same day | it needs time, like a swell that travels | children with a delay that fits the travel | the covariate of some days before |
| a closer low, more rain | the effect levels off | too much rain said for the closest lows | a spline of the covariate |
| all wet days are alike | more rain, more children | bursts after the largest events | [marks](#xev-marks), such as the rain of the parent |
| the drivers are known in advance | you need a forecast, and the low has one of its own | good scores on the past, worse ones tomorrow | the forecast of the low, with its error |

The last line is a real one. We gave the model the lows that really came. For tomorrow you'd only have a forecast.

(xev-drivers-which)=
## Which one to use

| You have | Use |
|---|---|
| bursts, and nothing measured | a Hawkes process, and say that $n^\star$ may be a hidden driver |
| bursts that follow a season | waves in the background, before you count children |
| bursts and a driver | both parts, and take them out one by one |
| a driver that explains everything | [a Poisson process with covariates](#xev-covariate-poisson) |
| a driver that nobody measured | [a hidden rate](#xev-cox-process), the next chapter |

If you remember one thing: **make records without any triggering and fit your process to them. What you find there is the size of your mistake.**

That's the end of the chapter. We had events that bring others, how long they do it, how sure we are, and now what else it could be. In [chapter 17](#xev-ch17) the driver is there, but nobody has seen it.

(xev-drivers-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_1, \ldots, t_K$ | the times of the events | $\mathbb{R}^K$ | days |
| $\mathcal{H}_t$ | the history: every event before $t$ | a set | — |
| $\lambda(t \mid \mathcal{H}_t)$, $\lambda_d$ | the rate, at a time and on a day | $\mathbb{R}_{>0}$ | 1/day |
| $\mathbf{x}_t$, $\mathbf{x}_d$ | the covariates: 1, six waves, the closeness of a low | $\mathbb{R}^8$ | — |
| $\boldsymbol{\beta}$ | their coefficients | $\mathbb{R}^8$ | — |
| $\phi(s)$ | the kernel | $\mathbb{R}_{\ge 0}$ | 1/day |
| $n^\star$ | the branching ratio, children of an event on average | $[0, 1)$ | — |
| $r$ | what is left of a lift one day later. The mean delay is $1/(1 - r)$ days | $[0, 1)$ | — |
| $y_d$ | 1 on a wet day, 0 on a dry one | $\{0, 1\}$ | — |
| $\ell$ | how far away a low still counts | $\mathbb{R}_{>0}$ | km |

The priors are $\beta_0 \sim \mathcal{N}(\log 0.035, 1.5^2)$, $\mathcal{N}(0, 1)$ for the waves, $\mathcal{N}(0, 3^2)$ for the low, and flat ones from 0 to 1 for $n^\star$ and $r$. A low is **near** if its closeness is above 0.5, that's 470 km. All ranges are 90 %.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-rain-drivers/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-rain-drivers).
