---
title: "22.1 · A rate that moves in space and time"
subtitle: "Extremes and events · space-time events"
short_title: "22.1 A moving rate"
description: "Fires in Portugal have a map and a calendar, and the two don't separate: March burns in the north and hardly in the south. We write one rate for every place and every day, test whether a map times a clock would do, and add the weather of the day. On five hidden years the weather adds more than the calendar does, and dry air says more than heat."
label: "xev-space-time-rate"
date: "2026-12-31"
keywords: ["space-time point process", "inhomogeneous Poisson process", "separability", "wildfire", "vapour pressure deficit", "ERA5", "Portugal", "Poisson regression", "NumPyro", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

[Chapter 21](#xev-ch21) made maps of fires, and [chapter 15](#xev-ch15) made calendars. Here one rate does both: so many fires in a day and a square kilometre, for each place and each day. The simplest one is a map times a clock, and for Portugal that's wrong. In March the north has 10 % of its yearly fires and the south 3 %. We let each place have its own clock, and then we add the weather of the day. **On five hidden years the calendar adds 0.27 nats a fire to the map, and the weather another 0.40.** What counts most is how thirsty the air is, more than how hot. But the model learnt from 2001 to 2010, and it expects 56 % more fires than came in 2011 to 2015, nearly all of them in summer.

+++

(xev-space-time-rate-problem)=
## The problem

It's Saturday, 25 February 2012. In Portugal that's the middle of the wet season. That day 83 fires start, 66 of them north of 41° N. How many should you have expected, and where?

A map of past fires can't tell you. It says "the north", on every day of the year. A calendar can't either. It says "late February, not many", for the whole country. **You need a rate that knows the place and the day at once.**

It's the same with a phytoplankton bloom. A map of mean chlorophyll tells you which seas are green, and a seasonal cycle tells you when. But the bloom moves north with the spring. No map times one cycle can move.

### Running example: fifteen years of fires

It's the record of [chapter 21](#xev-randomness), now with the whole year and not only the summer: 68,922 fires of 1 ha or more, from 2001 to 2015, each with a place and a time. The weather is ERA5, in boxes of 0.25° (about 21 by 28 km), as in [chapter 23](#xev-ch23). That's 193 boxes and 5,478 days.

::::{figure}
:label: fig-xev-space-time-rate-months

:::{anywidget} figures/space_time_rate.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "Map of Portugal with the fires of the chosen month, and below it the share of each month in the north, the centre and the south. In March the north has 10 percent of its fires, the centre 7 and the south 3. In August each has more than a fifth"
}
:::

Move the slider from March to August. Watch the south.
::::

There are two seasons in the north, and one in the south. In the north-west, shepherds burn scrub to get fresh pasture, mostly from December to April [@oliveira2023]. Our record can't say if that's what makes the second peak, but the months and the place fit.

The fires also come in bunches. **Half of all fires began on 464 of the 5,478 days.**

(xev-space-time-rate-idea)=
## The idea

**ELI5: a shop with many branches.** One branch at the beach, one at the ski lift. You know how much each one sells in a year, and how much the whole chain sells each month. If you multiply the two, the ski shop sells sun cream in July. So give each branch a calendar of its own. And if you want to be good, look out of the window in the morning too.

:::{prf:algorithm} A rate for each place and each day
:label: xev-space-time-rate-alg

**Input:** the place and the time of each event, and features that you know for every place and day.

1. Write the log of the rate as a map plus a clock ([Step 1](#xev-space-time-rate-step-1)).
2. Test if that's enough, and give each place its own clock if not ([Step 2](#xev-space-time-rate-step-2)).
3. Add what changes from day to day ([Step 3](#xev-space-time-rate-step-3)).
4. Fit it: high where and when events are, and low everywhere and always else ([Step 4](#xev-space-time-rate-step-4)).

**Output:** the number of events to expect in any region and any span of time.
:::

(xev-space-time-rate-model)=
## The model

(xev-space-time-rate-step-1)=
### Step 1: A map times a clock

The rate $\lambda(\mathbf{s}, t)$ counts fires per square kilometre and day. The simplest form has one map $m$ and one clock $c$:

$$
\lambda(\mathbf{s}, t) = m(\mathbf{s})\; c(t)
$$ (xev-space-time-rate-eq-apart)

People call this **separable**. The map is the one that won in [21.2](#xev-covariates): bumps of 1 km on the past fires. (We chose the width on 2008 to 2010, with a map from the years before.) The clock is a sum of four waves with periods of a year, half a year, a third and a quarter, in the logarithm.

It has a strong consequence. Take any two places, and the ratio of their rates is the same on every day. Take any two days, and the ratio is the same at every place. That's what we test next.

(xev-space-time-rate-step-2)=
### Step 2: Is it a map times a clock?

Count the fires in squares of 50 km and by month. If the rate separates, then each square's share of March is the country's share of March, up to chance. The distance from that is a $\chi^2$:

$$
\chi^2 = \sum_{a,\,b} \frac{(N_{ab} - N_{a\cdot} N_{\cdot b} / N)^2}{N_{a\cdot} N_{\cdot b} / N}
$$ (xev-space-time-rate-eq-chi)

$N_{ab}$ is the number of fires in square $a$ and month $b$, $N_{a\cdot}$ and $N_{\cdot b}$ are the sums over months and squares, and $N$ is all of them.

How large is it by chance? Shuffle and see. The usual way is to let the fires swap their months. But fires of the same day aren't on their own: one dry day lights up a whole region. So we also let whole *days* swap their months, with all their fires.

::::{figure}
:label: fig-xev-space-time-rate-apart

:::{anywidget} figures/space_time_rate.mjs
:css: figures/start.css

{
  "figure": "apart",
  "alt": "The distance from a map times a clock on a log axis. Shuffles of single fires lie round 650, shuffles of whole days round 900, and the record at 8,916"
}
:::

Every dot is one shuffle.
::::

Whole days give larger distances than single fires, so the usual test would be too sure. Here it doesn't matter: the record is eight times as far out as the furthest shuffle. **It isn't a map times a clock.**

So each place gets its own clock. The first three waves are multiplied with a plane and its bends over the country:

$$
\begin{aligned}
\log \lambda(\mathbf{s}, t) &= \log m(\mathbf{s}) + \sum_{k} \beta_k\, w_k(t) \\
&\quad + \sum_{j,\,k} \gamma_{jk}\, p_j(\mathbf{s})\, w_k(t)
\end{aligned}
$$ (xev-space-time-rate-eq-place)

$w_k$ are the waves, and $p_j$ are the functions $x$, $y$, $xy$, $x^2$ and $y^2$ of the place. That's 30 more numbers.

::::{figure}
:label: fig-xev-space-time-rate-clocks

:::{anywidget} figures/space_time_rate.mjs
:css: figures/start.css

{
  "figure": "clocks",
  "alt": "Fires in each month of 2001 to 2010 as bars, for three parts of the country, with two fitted clocks. In the north the clock of the whole country is too low in March and too high in June. In the south it expects several times the fires that came in March. A clock for each place follows the bars"
}
:::

Look at March in the north, and then in the south.
::::

:::{dropdown} Code: is March another month in the north?

A made country, 100 km wide, where the fires of March are in the north. You can run it without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.distributions import InhomogeneousSpatioTemporalPP

jax.config.update("jax_enable_x64", True)
box = RectangularDomain.from_size([100.0, 100.0])  # km
year = TemporalDomain(0.0, 365.0)  # days


def features(s, t):
    """How far north, from -1 to 1, and two clocks: one for March and one for August."""
    north = s[..., 1] / 50.0 - 1.0
    march = jnp.exp(-0.5 * ((t - 75.0) / 20.0) ** 2)
    august = jnp.exp(-0.5 * ((t - 225.0) / 30.0) ** 2)
    return north, march, august


def fires(level, up, march, august, only_north):
    """A map, a clock, and a March that is stronger in the north (`only_north`)."""

    def log_rate(s, t):
        n, m, a = features(s, t)
        return level + up * n + march * m + august * a + only_north * n * m

    # never below the rate: `sample` throws candidates at this height, and keeps some
    top = jnp.exp(level + jnp.abs(up) + jnp.maximum(jnp.abs(march) + jnp.abs(only_north), jnp.abs(august)))
    return InhomogeneousSpatioTemporalPP(
        log_rate, box, year, lambda_max=top, n_integration_points=4096, max_candidates=30000
    )


# a made record in which March burns only in the north
seen = fires(-9.0, 0.5, 1.0, 3.0, 2.0).sample(jax.random.key(0))
places, times, mask = seen[0], seen[1], seen[2]
kept = np.asarray(mask)
places, times, mask = places[kept], times[kept], mask[kept]
print(kept.sum(), "fires")


def model(places, times, mask):
    level = numpyro.sample("level", dist.Normal(-8.0, 5.0))
    slopes = [
        numpyro.sample(k, dist.Normal(0.0, 3.0)) for k in ("up", "march", "august", "only_north")
    ]
    numpyro.factor("fires", fires(level, *slopes).log_prob((places, times, mask)))


chain = MCMC(NUTS(model), num_warmup=300, num_samples=300, progress_bar=False)
chain.run(jax.random.key(1), places, times, mask)
low, mid, high = np.quantile(chain.get_samples()["only_north"], [0.05, 0.5, 0.95])
print(f"March is another one in the north: {mid:.1f} ({low:.1f} to {high:.1f})")
print("a map times a clock would have 0 here")
```

`sample` throws candidates at the height `lambda_max` and keeps some of them. If there are more candidates than `max_candidates`, the record ends early. So choose a bound that is close to the highest rate, and leave room.
:::

:::{dropdown} Code: only the map, or only the clock

A rate in space and time has a clock of the whole country, if you add up over the places, and a map of the whole year, if you add up over the days. For a rate that isn't a map times a clock they don't tell the whole story, but they're the two things that you plot first. It goes on from the block above, with the true rate:

```python
from pyrox_xtreme.point_processes.primitives import (
    ipp_spatiotemporal_marginal_spatial_intensity,
    ipp_spatiotemporal_marginal_temporal_intensity,
)


def log_rate(s, t):
    n, m, a = features(s, t)
    return -9.0 + 0.5 * n + 1.0 * m + 3.0 * a + 2.0 * n * m


clock = ipp_spatiotemporal_marginal_temporal_intensity(jnp.array([75.0, 225.0]), log_rate, box, 4096)
print("fires a day in the whole country, middle of March and of August:", clock.round(1))
map_ = ipp_spatiotemporal_marginal_spatial_intensity(jnp.array([[50.0, 10.0], [50.0, 90.0]]), log_rate, year, 366)
print("fires a year in a km², south and north:", map_.round(3))
```

It says 8.1 fires a day in the middle of March and 25.8 in August. (4096 is the number of places for the sum. With the 256 that you get if you leave it out, March has 7.9.) Over the year it's 0.10 fires per km² in the south and 0.31 in the north.
:::

(xev-space-time-rate-step-3)=
### Step 3: The weather of the day

A calendar only knows the usual. The weather knows today. We take three numbers for each box and day from ERA5:

- the **thirst of the air** in its driest hour. Meteorologists call it the vapour pressure deficit: how much more water vapour the air could hold, in hPa. It rises when it gets hotter, and when it gets drier.
- the **wind** in the afternoon, in m/s.
- the **rain** of the day, in mm.

Thirst and rain go in as logarithms. Thirst and wind may also bend, and work together.

::::{figure}
:label: fig-xev-space-time-rate-weather

:::{anywidget} figures/space_time_rate.mjs
:css: figures/start.css

{
  "figure": "weather",
  "alt": "The factor on the rate against the thirst of the air, the wind and the rain. From 10 to 40 hectopascal the rate grows 7.1 times, and the curve is steepest at the low end. From 2 to 6 metres a second it grows 1.6 times. With 5 millimetres of rain it halves"
}
:::

The dot is a middling summer day.
::::

From 10 to 40 hPa there are 7.1 times as many fires. Wind from 2 to 6 m/s gives 1.6 times as many. With 5 mm of rain you get about half (× 0.47).

:::{prf:assumption} Each fire on its own
:label: xev-space-time-rate-a1
:enumerator: A1

Given the rate, the fires ignore each other: a Poisson process.
:::

:::{prf:assumption} The past years are like the next ones
:label: xev-space-time-rate-a2
:enumerator: A2

The same place, the same date and the same weather give the same rate in every year.
:::

(xev-space-time-rate-step-4)=
### Step 4: Fit it

The likelihood is the one of [21.2](#xev-covariates-step-2), and now the integral runs over the country and the years:

$$
\log p = \sum_{i=1}^{n} \log \lambda(\mathbf{s}_i, t_i) - \int_0^{\tau}\!\!\int_W \lambda(\mathbf{s}, t)\, \mathrm{d}\mathbf{s}\, \mathrm{d}t
$$ (xev-space-time-rate-eq-lik)

Our features are constant in a box for a day. So the integral is a sum over 193 boxes and the days, and it's a Poisson regression again, with 704,836 rows for the ten years. Each slope has a normal prior with a spread of 1, which is wide here. Newton's method needs a few seconds.

**The empty days teach you as much as the days with fires.** On a wet day in January no box has a fire, and the model must learn that too.

(xev-space-time-rate-test)=
## Does it hold?

### One day

::::{figure}
:label: fig-xev-space-time-rate-days

:::{anywidget} figures/space_time_rate.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "Two maps of Portugal for one day, the first from the place and the season and the second with the weather of the day, with the fires of that day as dots. On 25 February 2012 the first is pale and the second is dark in the north, where most of the 83 fires are"
}
:::

Slide through eight days of the hidden years. Both maps have the same colours.
::::

The air was dry for February, drier than on 99 % of its days. On 25 February 2012 the place and the season expect 9 fires. With the weather it's 27, and 83 came. So the weather goes the right way, but not nearly far enough. That winter was very dry: north of 41° N, December to February brought 89 mm in ERA5, and a middling winter of our record 279 mm. **Our rate only looks at today, and it can't know that.** We come back to it in [22.5](#xev-space-time-ode).

### Five hidden years

We fitted everything on 2001 to 2010. Now each model says how likely the 17,495 fires of 2011 to 2015 were, with their weather. The rival is one rate that's the same everywhere and always. The gain splits into two parts: *when*, and *where* given when.

::::{figure}
:label: fig-xev-space-time-rate-ladder

:::{anywidget} figures/space_time_rate.mjs
:css: figures/start.css

{
  "figure": "ladder",
  "alt": "Gains in nats a fire. A map gains 1.04, a map times one clock 1.26, a clock for each place 1.30, with the weather of the day 1.70. A map times a perfect clock, which knows how many fires each day will have, gains 2.17"
}
:::

Switch between when and where.
::::

| Model | When | Where | Behind the next one |
|---|--:|--:|--:|
| a map | 0 | 1.04 | 0.03 to 0.45 |
| × one clock | 0.22 | 1.04 | 0.02 to 0.06 |
| a clock for each place | 0.22 | 1.08 | 0.31 to 0.50 |
| **+ thirst, wind, rain** | **0.62** | **1.09** | |

The numbers are nats a fire, and the last column is a 90 % range that we get by drawing pieces of four weeks again.

**The calendar adds 0.27 nats to the map (0.08 to 0.50), and the weather of the day 0.40 on top (0.31 to 0.50).** The weather works by saying *when*. For *where* it adds 0.01 (−0.01 to 0.03), so maybe nothing. That makes sense if you think of the size of weather. A dry spell covers all of Portugal, and it moves all rates up together.

The clock for each place is a small step in the score, 0.04 nats (0.02 to 0.06), though the test of Step 2 was so clear. The two answer different questions. The test asks if there's a difference, and with 68,922 fires you see small ones. The score asks what it's worth for the next fire. In March in the south the difference is large, but few fires come then, and a few fires don't move a mean.

How far could you get? If a perfect clock told you each day how many fires will come in the whole country, *when* would be worth 1.13. We're at 0.62. So there's half a nat left to find.

### Hot, or dry?

Replace the thirst by the temperature of the hottest hour, and keep wind and rain. The gain falls by 0.11 nats (0.07 to 0.15). **Dry air says more about fires than hot air.** That's what you'd expect if a fire needs dry fuel: a hot day at the coast with damp air doesn't dry the grass. The Canadian fire weather index [@vanwagner1987] doesn't use the heat alone either.

### The level

::::{figure}
:label: fig-xev-space-time-rate-daily

:::{anywidget} figures/space_time_rate.mjs
:css: figures/start.css

{
  "figure": "daily",
  "alt": "Fires a day over one hidden year, with the rate from map and season and the rate with the weather. In 2012 the peaks in February and March reach 100 a day, up to three and a half times what the weather expects. In summer the expected rate is above the fires on most days"
}
:::

Look at 2012, and then at 2014.
::::

In five hidden years the model expects 27,326 fires, and 17,495 came. That's 56 % too many. It's too high in each of the five years, and in 2014 it's four times as many as came. **So A2 fails.**

Where in the year is it off?

| Hidden years | Expected | Came |
|---|--:|--:|
| June to September | 18,374 | 9,328 |
| February and March | 3,187 | 3,727 |
| the other months | 5,764 | 4,440 |

It's the summer. And it didn't begin in 2011. Over the years that the model learnt from, it expects too few fires in each year up to 2005, and too many in each one after. So summer fires have been getting rarer since about 2006, and the weather of the day doesn't explain it. It can be fewer people on the land, other rules for burning, faster crews that stop a fire before it has a hectare, or another way to write them down. The record can't tell us which.

What does it cost? If somebody had told the model the sum of the five years, it would gain another 0.12 nats a fire. A field that learns the level as it goes can find that by itself. That's [22.6](#xev-space-time-gp).

(xev-space-time-rate-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| a map times a clock | seasons differ between places | $\chi^2$ far outside the shuffles of whole days | a clock for each place |
| [A1](#xev-space-time-rate-a1), each on its own | events set off others, or share something you didn't measure | too many on the same day | [22.3](#xev-etas), or a field, [22.6](#xev-space-time-gp) |
| [A2](#xev-space-time-rate-a2), years alike | rules, people or the way of counting change | the sum of each new year is off in the same direction | let the level move |
| only today matters | the ground remembers | misses that last for weeks, as in early 2012 | a memory, [22.5](#xev-space-time-ode) |
| the features are known | you want tomorrow | nothing, until you use it | the weather forecast, with its own errors |

The last row is easy to forget. We used the weather that *was*. For next Tuesday you need a forecast, and the gain will be smaller.

(xev-space-time-rate-which)=
## Which one to use

| You want | Use |
|---|---|
| a mean year, for a plan | a map times a clock, but test it first |
| which month to be ready, in each region | a clock for each place |
| what to expect today | the weather of the day too |
| events that bring others | [22.3](#xev-etas) |
| how large the fires get | [22.2](#xev-space-time-marks) |

If you remember one thing: **a map and a calendar aren't enough when the season moves across the map. And on any single day it's the weather that knows how many.**

(xev-space-time-rate-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}_i$, $t_i$ | the place and the time of fire $i$ | $\mathbb{R}^2$, $\mathbb{R}$ | km, days |
| $\lambda(\mathbf{s}, t)$ | the rate | $\mathbb{R}_{>0}$ | 1/(km² day) |
| $m(\mathbf{s})$, $c(t)$ | a map and a clock | $\mathbb{R}_{>0}$ | 1/km², 1/day |
| $w_k(t)$, $\beta_k$ | waves of a year, and their slopes | $\mathbb{R}$ | — |
| $p_j(\mathbf{s})$, $\gamma_{jk}$ | a plane and its bends, and how they change the waves | $\mathbb{R}$ | — |
| $N_{ab}$ | fires in square $a$ and month $b$ | $\mathbb{N}$ | — |
| $W$, $\tau$ | the mainland, and the length of the record | — | km², days |

The slopes have normal priors with a spread of 1, and the level has none. The weather is scaled to a spread of 1 over the known days, and the waves go from −1 to 1. A day runs from midnight to midnight UTC. ERA5 gives the rain of the hour before each stamp, so the rain of our day runs from 23 h to 23 h. A box is as large as the land in it. Inside a box the map of past fires says where, and that part doesn't change with the day.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-fires-by-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-fires-by-day). The fires are ICNF's record, from [Central de Dados](https://github.com/centraldedados/incendios) (public domain). The weather is ERA5 [@hersbach2020], from the open copy of Open-Meteo.
