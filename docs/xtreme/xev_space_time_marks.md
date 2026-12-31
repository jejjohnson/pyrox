---
title: "22.2 · Where, when, and how large"
subtitle: "Extremes and events · space-time events"
short_title: "22.2 Marks in space and time"
description: "Each fire in Portugal gets a place, a day and a size. The place said little about the size. The weather of the day says more: on the driest tenth of fires 25 times as many pass 100 hectares as on the dampest. If you watch 2 percent of all boxes and days, you see half of the burned area. But the sum of a year still falls outside its range in 7 years of 15."
label: "xev-space-time-marks"
date: "2026-12-31"
keywords: ["marked space-time point process", "burned area", "wildfire", "vapour pressure deficit", "lognormal", "exceedance", "Portugal", "ERA5", "NumPyro", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

In [21.4](#xev-burned) we asked if a place tells you how large its fires get, and the answer was: hardly. We suspected the weather, and here we test it. The law of the size now depends on the place *and* the day. **Of the hidden fires that passed 1,000 ha, 72 % were among the tenth that looked worst by the weather of their day. With the place alone it's 23 %.** And if you may watch only 2 % of all boxes and days, you see 53 % of the burned area when you choose them by the hectares you expect. If you choose them by the fires, it's 33 %. What the weather of the day doesn't explain is why two fires that start side by side are alike in size.

+++

(xev-space-time-marks-problem)=
## The problem

On 1 and 2 August 2003, 253 fires began in Portugal. That's a lot, but it happens: 5 other pairs of days in 15 Augusts had as many. The hectares are what never came again. These fires burned 167,609 ha, and that's more than all fires of the year in 13 of the 15 years of our record.

You have a few planes and a few hundred people to keep ready, and you can't be everywhere. On which days, and where, do you keep them? A rate of fires is the wrong thing to look at: most fires stay small. **You want the rate of hectares, and it needs a law for the size that knows the day.**

You know this from the ocean. A few strong storms can do more to deepen the mixed layer than all the weak ones of a winter. If you want to know when it happens, you don't count storms. You weigh them.

### Running example: hectares by the day

These are the 68,922 fires of [22.1](#xev-space-time-rate), each with the area that it burned. A fire counts for the day on which it began.

::::{figure}
:label: fig-xev-space-time-marks-calendar

:::{anywidget} figures/space_time_marks.mjs
:css: figures/start.css

{
  "figure": "calendar",
  "alt": "Fires a day and hectares a day over one year. In 2003 the fires come from June to October, with several days above 100. The hectares are almost all in the first days of August, with 97 thousand on 2 August"
}
:::

Move the slider. How many days have half of the year's burned area?
::::

In 15 years 1.97 million hectares burned, and **half of them in fires that began on 67 of the 5,478 days**. The fires themselves are more spread out: for half of them you need 464 days.

(xev-space-time-marks-idea)=
## The idea

**ELI5: sparks and wood.** A spark falls on wet wood, and nothing happens. On dry wood the same spark makes a flame, and with wind the flame gets away from you. So dry days count twice. There are more sparks that catch, and each one gets further.

:::{prf:algorithm} Events with sizes, in space and time
:label: xev-space-time-marks-alg

**Input:** the place, the time and the size of each event, and features for every place and day.

1. Fit the rate as if there were no sizes ([Step 1](#xev-space-time-marks-step-1)).
2. Fit the chance that a size passes a line, and the law above it, with the same features ([Step 2](#xev-space-time-marks-step-2)).
3. Multiply: rate times mean size ([Step 3](#xev-space-time-marks-step-3)).

**Output:** for each place and day, how many events to expect, how many large ones, and how much in total.
:::

(xev-space-time-marks-model)=
## The model

(xev-space-time-marks-step-1)=
### Step 1: Split the rate

An event is a place $\mathbf{s}$, a time $t$ and a mark $m$, here the hectares. The rate splits as it did in [21.4](#xev-burned), with the time in it:

$$
\lambda(\mathbf{s}, t, m) = \lambda_g(\mathbf{s}, t)\; f(m \mid \mathbf{s}, t)
$$ (xev-space-time-marks-eq-split)

$\lambda_g$ is the rate of fires of any size, from [22.1](#xev-space-time-rate), with the weather of the day in it. $f$ is the law of the size, given a fire at $\mathbf{s}$ on day $t$. The two share their features, but not their numbers. So you fit them one after the other.

:::{prf:assumption} Sizes on their own
:label: xev-space-time-marks-a1
:enumerator: A1

Given its place and its weather, the size of a fire doesn't depend on the other fires.
:::

(xev-space-time-marks-step-2)=
### Step 2: A size that knows the day

We keep the two parts of [21.4](#xev-burned-step-2). Does the fire pass 10 ha? And if it does, how large does it get? The first is a chance, the second a lognormal law that starts at 10 ha:

$$
\begin{aligned}
\operatorname{logit} P(m > 10 \mid \mathbf{s}, t) &= a_0 + \mathbf{a}^\top \mathbf{x}(\mathbf{s}, t) \\
\mu(\mathbf{s}, t) &= b_0 + \mathbf{b}^\top \mathbf{x}(\mathbf{s}, t)
\end{aligned}
$$ (xev-space-time-marks-eq-lines)

$\mu$ is the level of the lognormal. The features $\mathbf{x}$ come in groups: the five of the land from [21.2](#xev-covariates), the four waves of the year, and the thirst of the air, the wind and the rain of the day from [22.1](#xev-space-time-rate-step-3).

What do the fires themselves say? Sort them by the weather of their day, and cut them into ten groups:

::::{figure}
:label: fig-xev-space-time-marks-chances

:::{anywidget} figures/space_time_marks.mjs
:css: figures/start.css

{
  "figure": "chances",
  "alt": "The share of fires above 10, 100 and 1,000 hectares against the thirst of the air on a log axis. From the lowest tenth to the highest the share above 10 hectares goes from 7 to 28 percent, above 100 from 0.4 to 10.6 percent, and above 1,000 from 0.01 to 2.6 percent. For the wind the lines for 10 and 100 hectares are nearly flat, and the one for 1,000 goes up three times"
}
:::

The groups have the same number of fires. For the hour, each dot is one hour.
::::

| Fires that pass | dampest tenth (6 hPa) | driest tenth (42 hPa) | How many times |
|---|--:|--:|--:|
| 10 ha | 7.2 % | 27.5 % | 4 |
| 100 ha | 0.42 % | 10.6 % | 25 |
| 1,000 ha | 0.01 % | 2.6 % | 176 |

**The further you go into the tail, the more the dryness matters.** Careful with the last cell: in the dampest tenth one single fire passed 1,000 ha.

The wind looks weak here, but for the largest fires, and that surprised me. But the windy days are the moist ones: over the fires, the wind and the thirst of the air have a correlation of −0.28. If you hold the thirst fixed, as the fit does, more wind goes with larger fires. And the hour matters: of the fires that begin at 14 h (UTC), 4.5 % pass 100 ha, and of those at 22 h, 2.3 %.

:::{dropdown} Code: a pattern with sizes, in space and time

A made summer with dry spells every 15 days. You can run it without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain, operators
from pyrox_xtreme.point_processes.distributions import MarkedSpatioTemporalPP

jax.config.update("jax_enable_x64", True)
box = RectangularDomain.from_size([100.0, 100.0])  # km
summer = TemporalDomain(0.0, 90.0)  # days


def dry(t):
    """How dry the air is: it goes up and down with the weather, every 15 days."""
    return jnp.sin(2 * jnp.pi * t / 15.0)


def fires(rate, more, size, larger, spread):
    """Dry air brings more fires (`more`), and larger ones (`larger`)."""
    when_where = operators.InhomogeneousSpatioTemporalPP(
        lambda s, t: rate + more * dry(t),
        box,
        summer,
        lambda_max=jnp.exp(rate + jnp.abs(more)),
    )
    return MarkedSpatioTemporalPP(
        when_where,
        lambda s, t: dist.LogNormal(size + larger * dry(t), spread),
        max_events=8000,
    )


truth = fires(-7.0, 0.8, 1.0, 0.7, 1.5)
places, times, mask, areas = truth.sample(jax.random.key(0))[:4]
print(int(mask.sum()), "fires")


def model(places, times, mask, areas):
    rate = numpyro.sample("rate", dist.Normal(-7.0, 3.0))
    more = numpyro.sample("more", dist.Normal(0.0, 1.0))
    size = numpyro.sample("size", dist.Normal(0.0, 3.0))
    larger = numpyro.sample("larger", dist.Normal(0.0, 1.0))
    spread = numpyro.sample("spread", dist.HalfNormal(3.0))
    law = fires(rate, more, size, larger, spread)
    numpyro.factor("fires", law.log_prob((places, times, mask, areas)))


chain = MCMC(NUTS(model), num_warmup=300, num_samples=300, progress_bar=False)
chain.run(jax.random.key(1), places, times, mask, areas)
for name in ("more", "larger"):
    low, mid, high = np.quantile(chain.get_samples()[name], [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.2f} ({low:.2f} to {high:.2f})")

is_dry = np.asarray(dry(times) > 0.7) & np.asarray(mask)
kept = np.asarray(mask)
print("days with dry air: 25 % of the summer")
print(f"their share of the fires: {is_dry.sum() / kept.sum():.0%}")
print(f"their share of the area:  {float(areas[is_dry].sum() / areas[kept].sum()):.0%}")
```
:::

(xev-space-time-marks-step-3)=
### Step 3: The rate of hectares

$$
h(\mathbf{s}, t) = \lambda_g(\mathbf{s}, t)\; \mathbb{E}[m \mid \mathbf{s}, t]
$$ (xev-space-time-marks-eq-area)

The dryness is in both factors. In the made summer of the code, a quarter of the days have 46 % of the fires and 53 % of the area. In Portugal the difference is much larger: half of the area is from 67 days, and half of the fires from 464.

(xev-space-time-marks-test)=
## Does it hold?

We fit on 2001 to 2010 and score on the 17,495 fires of 2011 to 2015.

### What is worth knowing when a fire begins?

A fire has started. Is it one of those? Sort the hidden fires by their chance to pass a size, and take the tenth that looks worst. How many of the large ones are in it? By chance it would be a tenth.

::::{figure}
:label: fig-xev-space-time-marks-worth

:::{anywidget} figures/space_time_marks.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "Bars for the share of the large fires in the tenth that looked worst. For 100 hectares the place has 20 percent, with the time of the year 25, with the weather of the day 36, with the hour 41. For 1,000 hectares it is 23, 37, 72 and 72 percent"
}
:::

Compare 10 ha with 1,000 ha.
::::

| What you know | > 10 ha | > 100 ha | > 1,000 ha |
|---|--:|--:|--:|
| the place | 16 % | 20 % | 23 % |
| + the time of the year | 17 % | 25 % | 37 % |
| **+ the weather of the day** | 19 % | **36 %** | **72 %** |
| + the hour | 19 % | 41 % | 72 % |

That's the answer to the question that 21.4 left open. **The place said little, and the weather of the day says a lot, but only about the largest.** Whether a fire passes 10 ha stays hard to say. Only 57 hidden fires passed 1,000 ha, so read the 72 % as "most of them": it's 41 fires.

And be careful with the clock. The weather of the day is the weather of the *whole* day, with the driest hour of the afternoon and the rain until midnight. 34 of the 57 fires began before 14 h (UTC). For these you'd need the forecast for the afternoon, and that's less sure than what we used.

In nats it looks small. The weather gains 0.015 a fire (0.010 to 0.020) on passing 10 ha, on top of the place and the season. For *where* and *when* a fire starts, we had more than one nat. Large fires are rare, and a score that is a mean over all fires hardly sees them. **So don't judge a model for rare large events by its mean score alone.**

### Where and when would you watch?

You may watch 2 % of all boxes and days in the hidden years. That's 7,048 of 352,418. You choose them by one of three numbers.

::::{figure}
:label: fig-xev-space-time-marks-watch

:::{anywidget} figures/space_time_marks.mjs
:css: figures/start.css

{
  "figure": "watch",
  "alt": "The share of the burned area that falls into the watched boxes and days, for each hidden year. By expected hectares 53 percent over all five years, from 22 percent in 2014 to 73 in 2013. By expected fires 33 percent, and always the same boxes 7 percent"
}
:::

Switch between fires and hectares.
::::

| Choose by | Fires seen | Hectares seen |
|---|--:|--:|
| the map alone, the same boxes every day | 16 % | 7 % |
| the fires you expect | **38 %** | 33 % |
| the hectares you expect | 25 % | **53 %** |

In 21.4 we could only choose places, and there a map of hectares was no better than a map of fires. **Now that we can choose days too, it matters what you ask for.** The two lists differ. By fires, 89 % of what you watch lies in the north, from 41° N up, spread over 590 days. By hectares it's 54 %, on 309 days, and the air is drier (33 hPa in the middle, not 22). It doesn't work equally well in every year. You see 73 % in 2013, but 22 % in 2014. And in 2011 the list by fires has more, 34 % against 24 %.

One caution. Half of all hectares in these five years are from 146 fires, so the shares jump around. If we draw pieces of four weeks again, the 53 % goes from 35 to 65 %, and the 33 % from 19 to 44 %. We used the weather that was, and not a forecast of it.

### The sum of a year

In 21.4 the sum of a whole summer was the hard test. We do it again, now with whole years: leave one out, fit the sizes on the others, and draw as many fires as the year had, at their places and on their days.

::::{figure}
:label: fig-xev-space-time-marks-years

:::{anywidget} figures/space_time_marks.mjs
:css: figures/start.css

{
  "figure": "years",
  "alt": "The hectares of 15 years with the 90 percent ranges of a model. With the weather, 2003 has a range from 246 to 544 thousand and 468 thousand burned. Eight years lie inside, and of the other seven six are below their range"
}
:::

Look at 2003 with one law, and then with the weather.
::::

| Sizes | Years inside their 90 % range |
|---|--:|
| one law | 6 of 15 |
| a law by place and season | 5 of 15 |
| a law by place, season and weather | 8 of 15 |

2003 was the year that no model of 21.4 could make. **With the weather its range is 246,000 to 544,000 ha, and 468,000 burned.** The model knew how many fires there were, on which days and in which weather. Nobody told it how large they got. That's a good sign.

But 8 of 15 isn't 13 or 14. Six of the seven misses burned *less* than the range allows. So the ranges are too narrow, and A1 fails: something that the fires of a year share is still missing.

### Are neighbours still alike?

Take two fires that began within two days and 2 km of each other. In 21.4 the correlation of their log sizes was 0.18 in summer. Over the whole year it's 0.19. If the weather were the reason, it should vanish once we take out what the weather expects.

::::{figure}
:label: fig-xev-space-time-marks-alike

:::{anywidget} figures/space_time_marks.mjs
:css: figures/start.css

{
  "figure": "alike",
  "alt": "The correlation of the log sizes of two fires within two days against their distance. Less the place it stays. Less the weather it falls from 0.05 to 0.02 at 20 to 50 kilometres, but at under 2 kilometres only from 0.19 to 0.18"
}
:::

The grey band is chance.
::::

Far apart it works: at 20 to 50 km the season and the weather take away half of it, from 0.048 to 0.023, and the weather has the larger part. **Right next door it stays, 0.18.** So we were wrong about the first suspect, at least at that distance. Our weather is a mean over a box of 21 by 28 km, and two fires in the same valley may share more than that: the slope, the scrub, the gusts, the crew that was busy with the first one. It could also be one event that was written down as two.

(xev-space-time-marks-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| the features are known when it begins | you use something that you only know later, like the wind of the next day | a score that's too good | only use what was there at the start |
| [A1](#xev-space-time-marks-a1), sizes on their own | neighbours share a valley or a crew | correlated sizes, sums with ranges that are too narrow | a push for each region and day, as in [22.6](#xev-space-time-gp) |
| a lognormal above 10 ha | you want the largest fire of a century | the laws of [21.4](#xev-burned-step-2) agree on the score and not on the largest fires | say which law you used |
| the size belongs to the first day | a large fire burns for a week | the weather of the first day gets all the credit | follow the fire day by day |

(xev-space-time-marks-which)=
## Which one to use

| You want | Use |
|---|---|
| the number of fires to expect | the rate alone, [22.1](#xev-space-time-rate) |
| where to keep crews for large fires, today | the rate of hectares |
| to sort calls as they come in | the chance to pass 100 ha or more, with the weather and the hour |
| the sum of a year | this, but with wider ranges than it gives you |

If you remember one thing: **the weather of the day says little about which fires pass 10 ha, and a lot about which ones pass 1,000. So ask for what you want to protect against, hectares or fires, before you choose the days.**

(xev-space-time-marks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$, $t$, $m$ | the place, the time and the burned area of a fire | $\mathbb{R}^2$, $\mathbb{R}$, $\mathbb{R}_{>0}$ | km, days, ha |
| $\lambda_g(\mathbf{s}, t)$ | the rate of fires of any size | $\mathbb{R}_{>0}$ | 1/(km² day) |
| $f(m \mid \mathbf{s}, t)$ | the law of the size | $\mathbb{R}_{>0}$ | 1/ha |
| $\mathbf{x}(\mathbf{s}, t)$ | land, season and weather | $\mathbb{R}^{19}$ | — |
| $\mathbf{a}$, $\mathbf{b}$ | slopes of the chance to pass 10 ha, and of the level above it | $\mathbb{R}^{19}$ | — |
| $\mu$, $\sigma$ | the level and the spread of the lognormal, in log ha | $\mathbb{R}$, $\mathbb{R}_{>0}$ | — |
| $h(\mathbf{s}, t)$ | the rate of burned area | $\mathbb{R}_{>0}$ | ha/(km² day) |

The chances to pass 100 and 1,000 ha are fits of their own, not read from the lognormal. The hour goes in as waves of a day and half a day. For the ranges of a gain, pieces of four weeks are drawn again. In the table of the watched boxes the land of a box is the mean over the places of its past fires.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-fires-by-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-fires-by-day). The fires are ICNF's record, from [Central de Dados](https://github.com/centraldedados/incendios) (public domain). The weather is ERA5 [@hersbach2020], from the open copy of Open-Meteo.
