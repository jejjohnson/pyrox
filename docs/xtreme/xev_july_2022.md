---
title: "24.1 · Iberia, July 2022: how rare, how much likelier"
subtitle: "Extremes and events · Capstones"
short_title: "24.1 Iberia, July 2022"
description: "The hottest week of July 2022 was the hottest week of all of Iberia in 76 years. We ask how rare it was and what the warming did to its odds, and then ask again with fifty definitions of the same heatwave. The answer goes from once in 5 to once in 51 years. We work out what it costs to pick the definition after the event, and what the record until 2021 would have told us."
label: "xev-july-2022"
date: "2026-12-31"
keywords: ["extreme values", "event attribution", "heatwave", "July 2022", "Iberia", "Spain", "Portugal", "event definition", "selection bias", "return period", "probability ratio", "GEV", "multiple testing", "E-OBS", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

In the middle of July 2022 all of Iberia was 8 °C too hot. Over the hottest week the days reached 37.1 °C on average, over every square of Spain and Portugal, and no week since 1950 had been hotter. How rare was that? In the climate of 2022 about once in 41 years (14 to 227), and in a climate without the warming, for most of our draws, never. So far it's the method of [9.1](#xev-probability-ratio). But "the hottest week, all of Iberia" was our choice. We try fifty ways to define the same heatwave, and they go from once in 5 years to once in 51. If you pick the rarest one every year, a completely normal year looks like once in 6 years. We correct for that, and then we check what a fit that ended in 2021 would have said about the years after it.

+++

(xev-july-2022-problem)=
## The problem

This is the last chapter, and it has no new method in it. It has questions that people ask after something happened, and we answer them with what we have.

The first one is about heat. Between 9 and 26 July 2022 Spain was in one long heatwave. You could write three headlines about it:

- "Madrid's hottest day was 41.9 °C." That's once in 6 years.
- "The hottest week in all of Iberia since 1950." That's once in 41 years.
- "Five days over the middle of the peninsula." Once in 51 years.

They're all true, and they're about the same air. If you've ever looked for an eddy in a sea level map, you know the feeling: how large and how strong it is depends on where you put the last contour. **So how rare was July 2022? How much likelier has the warming made it? And how much of the answer is the event, and how much is us?**

### Running example: the middle of July

The data are E-OBS maps of the highest temperature of each day [@cornes2018], in 997 cells of 0.25° from 1950 to 2025. These are the same maps as in [2.2](#xev-space-maxima) and [7.1](#xev-warming).

::::{figure}
:label: fig-xev-july-2022-month

:::{anywidget} figures/july_2022.mjs
:css: figures/start.css

{
  "figure": "month",
  "alt": "Map of Iberia with a slider for the days from 5 to 28 July 2022, coloured by how far the highest temperature was from usual. On 14 July nearly all cells are red, 8 degrees above usual on average. Bars below show the mean of all cells for each day, above 4 degrees from 9 to 18 July and again around 24 July"
}
:::

Move through the month. On 14 July it's hot everywhere, not only in one place.
::::

(xev-july-2022-idea)=
## The idea

**ELI5: the fishing story.** Your uncle caught a fish. It isn't the longest of the year, so he tells you about its weight. It isn't the heaviest either, so he tells you that it's the heaviest *caught on a Tuesday, from that bridge*. He isn't lying. But every year he has a record fish.

An event has a length and a size on the map, and somebody has to choose both. If you choose before you look, a return period means what it says. If you try fifty and tell the best one, you're the uncle. The way out isn't to stop choosing. It's to say what you chose, to show what the others give, and to count how many tries you had.

:::{prf:algorithm} How rare, how much likelier, and who chose
:label: xev-july-2022-alg

**Input:** maps of daily temperature, the warming of the globe, an event.

1. Write down a definition: how many days, how large an area ([Step 1](#xev-july-2022-step-1)).
2. Fit a law that follows the globe, and ask it in two climates ([Step 2](#xev-july-2022-step-2)).
3. Do the same for all the definitions that you could have taken ([Step 3](#xev-july-2022-step-3)).
4. Take the rarest of them in *every* year, and see how rare a normal year looks ([Step 4](#xev-july-2022-step-4)).

**Output:** a return period, a ratio, and the part of them that is your choice.
:::

(xev-july-2022-steps)=
## Step by step

(xev-july-2022-step-1)=
### Step 1: One definition, written down first

A heatwave hurts when it's long and when it's everywhere: the nights stay hot, and no region can send its fire engines to another one. So we take **a week, and all of Iberia**. For each day we average the 997 cells, and for each year we take the hottest seven days in a row.

::::{figure}
:label: fig-xev-july-2022-record

:::{anywidget} figures/july_2022.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Every day from 1950 to 2025 in grey, the mean over Iberia of the highest temperature, between 0 and 40 degrees, with the hottest week of each year as a dot. The dots go from about 32 degrees in the 1950s to 35 after 2015, and 2022 is the highest with 37.1. A close-up shows the dots against the fitted middle of the law"
}
:::

Point at a year. The lower panel is the same dots, close up.
::::

37.1 °C, number 1 of 76. The next one is 2025 with 36.8 °C, and then comes 2023.

(xev-july-2022-step-2)=
### Step 2: One law, two climates

Uses [Step 1](#xev-july-2022-step-1), and all of [9.1](#xev-probability-ratio).

:::{prf:assumption} The hottest week follows the globe
:label: xev-july-2022-a1
:enumerator: A1

$$
y_t \sim \mathrm{GEV}(\mu_0 + \mu_1 x_t,\; \sigma,\; \xi)
$$

with $x_t$ how much warmer the globe was in year $t$ than in 1850 to 1900, as a mean over four years.
:::

The hottest week warms by 3.0 °C (2.4 to 3.7) for each degree of the globe. Compared with a law that stands still, the likelihood goes up by 22 nats, so there's no doubt that it moves. Now we put in two climates, that of 2022 with $x_1 = 1.11$ °C, and that of 1850 to 1900 with $x_0 = 0$:

$$
\begin{aligned}
T_1 &= \frac{1}{p(y \ge 37.1 \mid x_1)} \\
\mathrm{PR} &= \frac{p(y \ge 37.1 \mid x_1)}{p(y \ge 37.1 \mid x_0)}
\end{aligned}
$$ (xev-july-2022-eq-pr)

| | the hottest week of July 2022 |
|---|--:|
| once in, climate of 2022 | **41 years (14 to 227)** |
| once in, climate of 1850 to 1900 | never, for 90 % of the draws. The low end of the range is 19,000 years |
| how much likelier | at least some hundred times. There's no upper end |
| how much hotter than the same week without the warming | **3.4 °C (2.6 to 4.1)** |

The third row has no neat number for the reason that we saw in 9.1. The shape is negative (−0.26), so the law has a highest possible value, and for most draws the old climate's highest value lies below 37.1 °C. A chance of next to nothing is no good to divide by. The low end depends on the law: with A1 it's about 900, and if the scale may move with the globe as well it's about 320. So I'd say "hundreds of times, at least" and put my money on the last row. The degrees are the better answer: they have two ends.

And from here on?

::::{figure}
:label: fig-xev-july-2022-climates

:::{anywidget} figures/july_2022.mjs
:css: figures/start.css

{
  "figure": "climates",
  "alt": "The chance of a week of 37.1 degrees in a year against the warming of the globe from 1.1 to 2.0 degrees. It goes from 2 percent at 1.1 to 7 at 1.28, 18 at 1.5 and 65 at 2.0, with a wide band"
}
:::

Move the globe. In 2025 it stood at 1.28 °C.
::::

At 1.28 °C, where the globe stood in 2025, it's once in 15 years (6 to 46). At 1.5 °C it's once in 5.5 (2.7 to 14.5), and at 2 °C in two years out of three. That's a straight line drawn beyond the data, so take the last one as "often".

:::{dropdown} Code: the week of July 2022 in two climates

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import nonstationary_return_period

jax.config.update("jax_enable_x64", True)

# the hottest week of each year from 1950 to 2025, mean over all of Iberia, °C (E-OBS 34.0e)
week = jnp.array([float(v) for v in """
32.64 30.75 31.49 31.90 32.49 31.86 30.93 33.36 33.35 33.26 31.22 32.04 33.75 31.17 32.41 31.52
32.53 32.84 32.78 33.66 31.64 30.30 29.64 32.96 32.00 32.49 32.40 29.95 32.71 32.33 32.22 34.00
32.81 31.19 32.18 32.82 32.02 33.09 33.17 34.19 34.79 34.47 33.59 32.28 33.26 35.40 32.72 32.05
34.22 31.65 32.14 32.79 31.43 35.84 33.39 32.91 33.71 33.50 32.33 33.40 33.18 33.30 34.26 33.74
31.46 34.13 34.58 34.50 35.61 33.97 34.74 35.22 37.09 36.22 35.02 36.77
""".split()])
# the globe above 1850 to 1900, a mean over four years, °C (NOAAGlobalTemp 6.1)
globe = jnp.array([float(v) for v in """
0.12 0.12 0.14 0.18 0.19 0.16 0.11 0.10 0.14 0.19 0.23 0.23 0.22 0.22 0.17 0.13 0.11 0.10 0.13 0.18
0.19 0.17 0.20 0.22 0.20 0.22 0.19 0.20 0.24 0.29 0.37 0.41 0.42 0.45 0.42 0.37 0.39 0.39 0.44 0.47
0.52 0.54 0.50 0.50 0.48 0.49 0.52 0.57 0.65 0.63 0.65 0.66 0.66 0.71 0.74 0.77 0.78 0.79 0.79 0.78
0.80 0.80 0.82 0.83 0.83 0.90 0.99 1.06 1.09 1.12 1.12 1.11 1.11 1.16 1.22 1.28
""".split()])
middle = globe.mean()


def model(y):
    at_middle = numpyro.sample("at_middle", dist.Normal(33.0, 8.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    location = at_middle + slope * (globe - middle)
    numpyro.sample("weeks", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


start = init_to_value(values={"at_middle": 32.5, "slope": 0.0, "scale": 1.5, "shape": 0.0})
run = MCMC(NUTS(model, init_strategy=start), num_warmup=1000, num_samples=2000, num_chains=4,
           chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), week)
s = run.get_samples()

event = float(week[2022 - 1950])
for name, warming in (("2022", 1.11), ("2025", 1.28), ("1850 to 1900", 0.0)):
    location = s["at_middle"] + s["slope"] * (warming - middle)
    years = np.asarray(nonstationary_return_period(event, location, s["scale"], s["shape"]))
    # some draws never get there: take values of the list, since a mean with infinity is no use
    low, mid, high = np.quantile(years, [0.05, 0.5, 0.95], method="inverted_cdf")
    print(f"climate of {name}: once in {mid:.0f} years ({low:.0f} to {high:.0f}), never in {np.isinf(years).mean():.0%} of the draws")
low, mid, high = np.quantile(1.11 * s["slope"], [0.05, 0.5, 0.95])
print(f"hotter by {mid:.1f} °C ({low:.1f} to {high:.1f})")
```

It takes a few seconds, and gives what the table says up to the noise of the draws.
:::

(xev-july-2022-step-3)=
### Step 3: Forty-nine other definitions

Uses [Step 2](#xev-july-2022-step-2).

We could have taken one day, or a month. We could have taken one cell in Madrid, or a square of 525 km round it. Ten lengths times five areas are fifty definitions, and each one gets its own maxima, its own fit and its own answer:

::::{figure}
:label: fig-xev-july-2022-definitions

:::{anywidget} figures/july_2022.mjs
:css: figures/start.css

{
  "figure": "definitions",
  "alt": "A table with ten lengths from 1 to 31 days and five areas from one cell to all of Iberia. The return periods go from 5 years, for one or two days over a small area, to 51 years for five days over 525 kilometres or all of Iberia. 27 of the 50 have rank 1. The warming in degrees goes from 2.6 to 4.5"
}
:::

Tap a field. Then look at how much hotter each of them became.
::::

Two things are in here. First, July 2022 has a *size*. It was rare as an event of 5 to 10 days over an area of 500 km or more, and quite ordinary as one hot day in one cell. That's knowledge about the event, and it's a good reason to look at the table.

Second, the return periods differ by a factor of ten, and nobody forced us to take the week. (The degrees differ, too, but only from 2.6 to 4.5. Small areas warmed more in our maps than all of Iberia did.) With the best definition we'd say "once in 51 years", and with the worst "once in 5".

It gets even wider when you go to the cells:

::::{figure}
:label: fig-xev-july-2022-cells

:::{anywidget} figures/july_2022.mjs
:css: figures/start.css

{
  "figure": "cells",
  "alt": "Map of Iberia: the return period of the hottest week of July 2022 in each cell. Red in parts of the north, with 100 to 300 years, blue along the south-east coast with one or two years, and about 10 years in Madrid"
}
:::

Tap a cell.
::::

In 398 of the 997 cells it was the hottest week of the record. In nearly half of them it comes back within 10 years, and in 8 % of them it takes more than 100.

(xev-july-2022-step-4)=
### Step 4: What does choosing cost?

Uses [Step 3](#xev-july-2022-step-3).

Now be the uncle on purpose. In every year, take the definition that looks rarest *for that year*. If the fifty definitions were the same thing, this would change nothing. If they were fifty strangers, a normal year would look like once in 70. The truth lies in between, and we can measure it. If a rarest chance $q$ behaves like the smallest of $\theta$ independent ones,

$$
\begin{aligned}
P(\text{some definition is rarer} &\text{ than } q) \\
&= 1 - (1 - q)^{\theta}
\end{aligned}
$$ (xev-july-2022-eq-theta)

then the share of years that pass tells us $\theta$. It's 5.4 (4.0 to 7.1). **Our fifty definitions are worth about five independent ones.**

::::{figure}
:label: fig-xev-july-2022-picked

:::{anywidget} figures/july_2022.mjs
:css: figures/start.css

{
  "figure": "picked",
  "alt": "Bars for the 76 years: the return period of the rarest of the 50 definitions. 33 years pass 10 years, 1995 has 153, 2003 137, 1966 95 and 2022 58. With the choice counted in, 4 years pass 10, and 2022 has 11"
}
:::

Switch to the second view.
::::

| When you pick the best definition each year | should be | is |
|---|--:|--:|
| years that look like once in 10 or rarer | 7.6 | 33 |
| once in 20 or rarer | 3.8 | 18 |
| once in 50 or rarer | 1.5 | 4 |

The summer of 2022, by its best definition, looks like once in 58 years. (That's a bit more than the 51 of the table. Here the windows may leave July, and it's one over the mean chance.) With [](#xev-july-2022-eq-theta) that becomes once in 11 (9 to 15). The formula takes its $\theta$ from the 1-in-10 height, though. Simply counted, 4 of the 76 years were at least as strange, so once in 19. Let's say once in ten or twenty years. And it isn't even the winner. By this measure 1995, 2003 and 1966 were stranger, *for their own climate*. That's a different question from "which was the hottest", and the law with the globe in it answers both.

So which number goes in the newspaper, 41 or 11? Both, but for different sentences. "A week like this over all of Iberia comes once in 41 years" is right if you wanted to know about that week. "Something as unusual as the summer of 2022 happens once in 41 years" is wrong. Something like that happens once in ten or twenty.

(xev-july-2022-check)=
## Does it hold?

**Would we have known?** Stop the record in 2021 and fit again. Then a week of 37.1 °C in the climate of 2022 comes once in 135 years (24 to 27,000). With the event in the data it's 41. Both ranges are honest and they overlap, but look at the high end: a record without the event can't exclude "practically never". In the four years from 2022 to 2025 the early fit expected 0.09 such weeks, and one came. That's a bit unlucky for the fit, but no proof against it.

**Is the event allowed to stay?** We fitted the law with 2022 in it, and we look at 2022 because it was extreme. As [9.1](#xev-probability-ratio) showed on made records, that can make an event look 1.3 times too common if the trend is weak, and not at all if it's strong, as here. Leaving it out made it look too rare. So the 41 may be fine. The 135 also lacks 2023 and 2025, the third and the second hottest, so it isn't just "without the event", and [24.2](#xev-valencia-rain) looks at this much more closely, for an event where it matters more.

**Another data set.** In ERA5, from [23.1](#xev-cube-maxima), the same week has 36.0 °C, also number 1, and comes once in 40 years (14 to 184). The level is one degree lower, and the rarity is the same. That's good news: the return period lives mostly from the event's place among the other years, and not from a perfect thermometer.

**A law that stands still** says once in 105 years (31 to 738). It's the wrong answer to "how rare is it now", because it thinks that 1955 and 2022 are the same die.

(xev-july-2022-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-july-2022-a1), only the location moves | the hot tail warms faster than the middle | the lowest possible ratio falls, here from 900 to 320 | let the scale move too, and tell both |
| [A1](#xev-july-2022-a1), a straight line in the globe | far beyond the data, as at 2 °C | nothing, that's the problem | say "often", or ask climate models |
| the globe stands for our emissions | the region has its own reasons to warm: drier soils, cleaner air | a slope above that of the models | say "with the warming", not "because of us" |
| the definition came first | somebody shows the rarest of many | every year has its once-in-50 | count the tries, [](#xev-july-2022-eq-theta) |

(xev-july-2022-which)=
## Which one to use

| Your question | Take |
|---|---|
| what did the warming do to this event? | the degrees. They depend much less on the definition than the odds |
| how often must a hospital be ready for this? | the definition of the hospital: its city, its number of days |
| how unusual was it, all in all? | the rarest of a list written before, with the list counted in |
| which part of the country had it worst? | the map of the cells |
| the chance next year | the climate of next year, not of the record |

That there's no single right definition is well known in this field. One proposal is to take, on purpose, the one that makes the event rarest, and use it for *comparing* events [@cattiaux2018]. That's fine, as long as nobody reads the period as a waiting time.

If you remember one thing: **write down the event before you compute how rare it was. If you couldn't, count your tries.**

Next: [24.2](#xev-valencia-rain), an event so far above its record that the data hardly have a say.

(xev-july-2022-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest week of year $t$ | $\mathbb{R}$ | °C |
| $x_t$ | the globe above 1850 to 1900 | $\mathbb{R}$ | °C |
| $\mu_0$, $\mu_1$ | location, and what a degree of the globe adds to it | $\mathbb{R}$ | °C, — |
| $\sigma$, $\xi$ | scale and shape | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $T_1$ | return period in the climate of the event | $\mathbb{R}_{\ge 1}$ | years |
| $\mathrm{PR}$ | probability ratio | $\mathbb{R}_{>0}$ | — |
| $q$ | the smallest chance among the definitions | $[0, 1]$ | — |
| $\theta$ | how many independent definitions ours are worth | $[1, 50]$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seven-cases/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seven-cases). We acknowledge the E-OBS dataset and the data providers in the ECA&D project (<https://www.ecad.eu>). The global temperature is NOAAGlobalTemp 6.1 [@vose2021]. All ranges are 90 % ranges.
