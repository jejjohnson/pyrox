---
title: "20.3 · What the overpasses let through"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "20.3 Revisits and clouds"
description: "A satellite flies over every five days, and often there are clouds. Which leaks does it catch? The real flights and the real clouds of 2024 over the Permian Basin turn into one function that says how likely an event is seen. Short leaks nearly all slip through, and gaps between flights hide how long a leak lasts."
label: "xev-overpasses"
date: "2026-12-30"
keywords: ["thinning", "satellite revisit", "overpass schedule", "clouds", "retention", "length-biased sampling", "sampling design", "methane", "Sentinel-2", "Landsat", "Permian Basin", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

An aircraft flies when you send it. A satellite comes when it comes, and then there may be clouds. So we take every flight of Sentinel-2 over the Permian Basin in 2024, with the cloud of that day, and turn them into the chance that an event is seen. **A leak that lasts 3.3 hours on average is caught in only 2 % of the cases, and one that lasts 28 days in 85 %.** With this chance you can correct a count: in made years with one event every two days, plain counting finds a seventh of them, and the corrected rate is right. But for that you must know how long a leak lasts. And when all gaps between the looks are longer than the leaks, the looks can't tell you that any more.

+++

(xev-overpasses-problem)=
## The problem

In [20.1](#xev-detection) a leak went unseen because it was small, and in [20.2](#xev-on-off) because it was off when somebody looked. Now nobody is there to look.

Sentinel-2 passes over the middle of our sources every five days. Its images can show large methane plumes. In 2024 there were 72 flights. The sky was covered in cloud for 28 % on average, but an average says little here: many days are clear, and some are shut. The longest time without a mostly clear sky was 30 days.

So a satellite gives you a list of a few events. How many were there really? And which ones are missing?

(xev-overpasses-idea)=
## The idea

**ELI5: the night guard.** A guard walks round a building every two hours. A party that goes on all night is noticed. Somebody who climbs in and out within ten minutes is noticed only if the guard happens to pass right then. So the guard's list of incidents has many long ones and few short ones. It's not that short ones are rare.

You can say how likely an incident is noticed, if you know the times of the rounds and how long the incident lasts. It doesn't depend on anything else. Clouds are rounds on which the guard has their eyes closed.

That's thinning again, as in [20.1](#xev-detection-step-1). Only now the chance to be kept depends on the *time* of the event and not on its size.

:::{prf:algorithm} Correct a count for the schedule
:label: xev-overpasses-alg

**Input:** the times of the flights, how cloudy each one was, how long an event lasts, and the times of those that were seen.

1. Turn the flights into a chance that an event is seen, for each moment at which it may start ([Step 1](#xev-overpasses-step-1)).
2. Average it over the year, to see which lengths get through ([Step 2](#xev-overpasses-step-2)).
3. Put it into the likelihood of a thinned process ([Step 3](#xev-overpasses-step-3)).

**Output:** the rate of all events, seen or not.
:::

(xev-overpasses-model)=
## The model

(xev-overpasses-step-1)=
### Step 1: From flights to a chance

An event starts at $t$ and lasts $d$ days. It's seen if at least one flight falls between $t$ and $t + d$ and finds a clear sky. Say that $\kappa_j$ is the share of the sky in cloud at flight $j$, at the time $t_j$. Then the chance that a flight is clear at our place is $1 - \kappa_j$, and

$$
p(t) = 1 - \prod_{j:\, t \le t_j \le t + d} \kappa_j
$$ (xev-overpasses-eq-chance)

In words: an event is missed only if *every* flight during its life is cloudy. With no flight in it at all, the product is empty, which makes one, and the chance is zero.

::::{figure}
:label: fig-xev-overpasses-year

:::{anywidget} figures/overpasses.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "The chance through 2024 that an event is seen, by the day on which it starts, over a row of marks for the flights that are paler the cloudier it was. For events of 3 days there are bars with gaps between, and holes of weeks in winter where it was cloudy. Sentinel-2 sees 43 percent of these events, and 59 percent with Landsat"
}
:::

Move the slider. Below half a week, the year is mostly empty space.
::::

:::{prf:assumption} Clouds come and go between two flights
:label: xev-overpasses-a1
:enumerator: A1

Whether one flight is clear says nothing about the next one.
:::

Is that so? The cloud cover of one flight and the next, five days later, has a correlation of 0.12. For Landsat with its eight days it's 0.05. So yes, near enough. The weather over Texas has forgotten itself by then.

(xev-overpasses-step-2)=
### Step 2: Which events get through?

Average $p(t)$ over the year:

::::{figure}
:label: fig-xev-overpasses-lengths

:::{anywidget} figures/overpasses.mjs
:css: figures/start.css

{
  "figure": "lengths",
  "alt": "The share of the events that Sentinel-2 sees, against how long they last. It rises slowly to 14 percent for a day, and then fast to 70 percent for five days and nearly all for a month. With Landsat it lies somewhat higher, and without any cloud Sentinel-2 would reach nearly all at five days"
}
:::

How long must an event last to be seen?
::::

For short events the share is simply the clear flights per day times the length. Twice as long, twice as likely. Only beyond five days, the gap between two flights, does the curve bend.

And [20.4](#xev-panel-filter) will find two kinds of sources, with spells of 3.3 hours and of 28 days on average. What does a satellite make of them?

| Spells that last | Sentinel-2 sees | With Landsat | Those seen last, on average |
|---|--:|--:|--:|
| 3.3 hours on average | 2 % | 3 % | 6.5 hours |
| 28 days on average | 85 % | 90 % | 32 days |

**The short ones all but disappear.** And look at the last column. A spell that you catch is not a usual spell. Among the short ones, those that are seen last twice as long as the usual one, as a long spell has more chances to be hit. It's the bus-stop effect that you may know from [18.3](#xev-waiting). So never take the mean length of what you saw.

This is without the size. With EMIT, a spectrometer on the space station, 2 % of leaks with 244 kg/h are seen, and 90 % of those with 1,060, in a wind of 3 m/s [@ayasse2024]. A sensor with this line would see about 11 % of the leaks of 20.1. Both chances multiply.

(xev-overpasses-step-3)=
### Step 3: Correct the count

If the events come at a constant rate $\lambda$, the likelihood of a thinned process has a simple best answer. Divide the number of events that you saw by the days that you *effectively* watched:

$$
\hat\lambda = \frac{N_\text{seen}}{\int_0^T p(t)\, \mathrm{d}t}
$$ (xev-overpasses-eq-rate)

I made 200 years with one event every two days, each a day long, and let the real Sentinel-2 flights look at them through the real clouds:

::::{figure}
:label: fig-xev-overpasses-corrected

:::{anywidget} figures/overpasses.mjs
:css: figures/start.css

{
  "figure": "corrected",
  "alt": "Two dots with ranges and a dashed line at the truth of 0.5 events a day. Counting gives 0.07, and the corrected rate 0.48"
}
:::

The same made years, counted and corrected.
::::

Counting finds 0.07 events a day, a seventh of the truth. The corrected rate is 0.48 (0.34 to 0.65), where the truth is 0.5. The range is wide, and it should be: there are only some 25 events in a year to go on.

:::{dropdown} Code: a schedule as a retention

Made flights and clouds, so it runs without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.distributions import ThinningProcess
from pyrox_xtreme.point_processes.operators import HomogeneousPoissonProcess, ScheduleRetention

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)
year, length = 365.0, 1.0  # days, and each event lasts one
flights = np.arange(2.4, year, 5.0)  # every five days
cloud = rng.beta(0.3, 0.8, len(flights))  # mostly clear or mostly cloudy

# the chance that an event which starts at t is seen
schedule = ScheduleRetention(jnp.asarray(flights), jnp.asarray(cloud), length)
faint = 0.7  # and a clear flight sees seven of ten: a number is a retention too
keep = schedule * faint

# a made year: 0.5 events a day. A flight sees one if it's clear and the event is on
start = np.sort(rng.uniform(0, year, rng.poisson(0.5 * year)))
over = (flights >= start[:, None]) & (flights <= start[:, None] + length)
clear = rng.random(over.shape) > cloud
seen = (over & clear).any(1) & (rng.random(len(start)) < faint)
print(f"{len(start)} events, {seen.sum()} seen: {seen.sum() / year:.2f} a day")


def model(record):
    rate = numpyro.sample("rate", dist.Gamma(1.0, 1.0))
    process = ThinningProcess(HomogeneousPoissonProcess(rate, year), keep)
    numpyro.sample("events", process, obs=record)


chain = MCMC(NUTS(model), num_warmup=500, num_samples=1000, progress_bar=False)
chain.run(jax.random.key(0), (jnp.asarray(start[seen]), jnp.ones(seen.sum(), bool)))
low, mid, high = np.quantile(chain.get_samples()["rate"], [0.05, 0.5, 0.95])
print(f"with the schedule: {mid:.2f} a day ({low:.2f} to {high:.2f})")
```
:::

`ScheduleRetention` is this $p(t)$, with its jumps in the right places, and `schedule * faint` multiplies it with any other chance: a number, or a function of the size. In the example 183 events happen and 22 are seen. The corrected rate is 0.63 a day (0.45 to 0.86), and the truth is 0.5.

(xev-overpasses-test)=
## Does it hold?

### Two satellites on one day are one look

Why not just add Landsat? With its 46 flights we'd have 118 looks instead of 72. But on nine days both came over within the same half hour. Are these two looks, or one?

The cloud cover that they report on these days has a correlation of 0.96. If one saw nothing, the other one didn't either. So we count such a day as one look, and take the clearer of the two. **What matters isn't how many looks you have, but how many times the weather was rolled afresh.** Two altimeters that cross the same eddy on the same day are no better off.

That leaves 109 looks with 3.5 days between them in the middle. The longest time without a mostly clear sky falls from 30 days to 16.

### A gap longer than the leak

Now the harder question. Take the real sources of [20.2](#xev-on-off), and pretend that the aircraft had come less often. Keep every look, or at most one in half a day, or one in four days. Then fit the two kinds of source again.

::::{figure}
:label: fig-xev-overpasses-fewer

:::{anywidget} figures/overpasses.mjs
:css: figures/start.css

{
  "figure": "fewer",
  "alt": "Dots with ranges for the two kinds of source, by how many looks are kept. The spells of the flickering kind last 3 hours with every look, 24 hours with one look in half a day and 20 hours with one in 4 days. The steady kind stays between 26 and 44 days. The share of the time on of the flickering kind stays near 15 percent"
}
:::

What you'd have believed about the same sources, with fewer looks.
::::

The fit starts from a first guess of how long a source remembers its state, a prior. A good way to see if the looks have anything to say is to change this guess, and see if the answer follows. So here is how long a flickering spell lasts, for three guesses:

| Looks that are kept | Guess 3 hours | Guess 1 day | Guess 8 days |
|---|--:|--:|--:|
| all 3,048 | 3 hours | 3 hours | 3 hours |
| one in half a day, 1,508 | 25 hours | 24 hours | 26 hours |
| one in 4 days, 970 | 4 hours | 20 hours | 40 hours |

With all looks the guess doesn't matter. With one look in four days the answer follows the guess, from 4 to 40 hours, and the three fits explain the looks equally well. So all that these looks can say is that it isn't many days.

The middle row is the nasty one. Every guess gives a day, so you'd trust it, and it isn't the three hours that we get from all looks. My reading is that real sources have more than one rhythm, and that looks half a day apart only catch the slow ones. **Too few looks don't always leave you unsure. They can also make you sure of something else.**

What about the share of the time on? For the flickering kind it holds up: 13, 16 and 17 %. For the steady kind it falls from 79 % to 57 and 43 %, with ranges as wide as from 40 to 91 %. So with few looks the fit can't tell well either who is steady.

Why is the length lost first? A satellite that comes every five days and a source that's on for three hours at a time meet by chance. Each look is a coin with the source's share of the time on, whether its spells last three hours or one. **Looks far apart can tell you how often such a source is on. Only looks close together tell you for how long.** That's why the nine-minute pairs and the visits on the same day were worth so much. It's the old rule of sampling: you can't see what changes faster than you look.

(xev-overpasses-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-overpasses-a1), clouds don't last | a monsoon, sea fog, or two satellites on one day | cloudy flights that follow one another | clouds with a memory, or one look for each spell of weather |
| cloud over the whole picture is cloud over the place | thin or broken cloud | clear flights that still see nothing | the cloud mask at the place itself |
| you know how long an event lasts | you nearly never do | a rate that changes with your guess | take the length from looks close together, or show the rate for several $d$ |
| the event doesn't care when the satellite comes | leaks from work in the day time, and a satellite that always comes a little before noon | towers that watch all day find less | looks at other hours |

The last row isn't a joke. Cusworth and others compared flights in the day with towers that measure all the time, and found that surveys by day alone may be too high by up to 27 % [@cusworth2026].

(xev-overpasses-which)=
## Which one to use

| You have | Use |
|---|---|
| events of a known length and a list of flights | `ScheduleRetention` and the corrected rate |
| events that also differ in size | the product, `schedule * detection` |
| a source that goes on and off, and looks at it | the switch of [20.2](#xev-on-off). A cloudy flight is a look that fits every state |
| the choice of when to look | some looks close together and some far apart |

If you remember one thing: **before you interpret a gap in your record, check whether anybody could have seen something.**

(xev-overpasses-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_j, \kappa_j$ | the time of flight $j$, and the share of its sky in cloud | $\mathbb{R}, [0, 1]$ | days, — |
| $d$ | how long an event lasts | $\mathbb{R}_{>0}$ | days |
| $p(t)$ | the chance that an event which starts at $t$ is seen | $[0, 1]$ | — |
| $\lambda, \hat\lambda$ | the rate of the events, and its best answer | $\mathbb{R}_{>0}$ | 1/day |
| $N_\text{seen}$ | how many were seen | $\mathbb{N}$ | — |
| $T$ | the length of the record | $\mathbb{R}_{>0}$ | days |

The flights are the scenes that cover 32.1° N, 103.69° W, and the cloud is the share that comes with each scene. The spells of the table have exponential lengths. "Mostly clear" means less than 30 % cloud. The ranges with fewer looks come from fits to sources drawn again, 40 times. The table of the guesses is the best fit to all sources, from three starts each.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-looks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-looks). The lists of flights are from the open [Earth Search](https://earth-search.aws.element84.com/v1) catalogue. They contain modified Copernicus Sentinel data of 2024, and Landsat 8 and 9 scenes from the U.S. Geological Survey. The looks of the aircraft are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0.
