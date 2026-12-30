---
title: "7.1 · Global warming as a covariate"
subtitle: "Extremes and events · covariates and trends"
short_title: "7.1 Global warming"
description: "In Madrid the hottest day of the year warms by 3.6 °C for each degree of the globe. We put the temperature of the globe into the location of a GEV. The 100-year level goes from 42.3 °C, if we act as if nothing changed, to 44.2 °C for the climate of today. On years that the fit hasn't seen, the law that knows the globe wins clearly, but the calendar would do as well. The difference shows only when you ask about the future."
label: "xev-warming"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "covariate", "global warming", "GMST", "return level", "heat", "Madrid", "Iberia", "E-OBS", "NOAAGlobalTemp", "attribution", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GMST: global mean surface temperature
  E-OBS: daily maps of Europe, made from the readings of weather stations
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

Until now every year was like the others. For heat that's wrong, and you can see it with the naked eye: in Madrid, all nine years that passed the "10-year level" are in the second half of the record. In this tutorial the location of the GEV follows the temperature of the globe. One more number, and it says that the hottest day of the year in Madrid warms by 3.6 °C for each degree of global warming. The 100-year level becomes a function of the climate: 44.2 °C today, and not 42.3 °C. We check it on 25 years that the fit hasn't seen, do the same in all 997 cells of a map of Iberia, and ask an awkward question: would the calendar have done just as well?

+++

(xev-warming-problem)=
## The problem

You design the cooling of a hospital in Madrid, and you ask for the day that comes once in 100 years. We know how to do that since [1.1](#xev-hottest-day): take the hottest day of each year, fit a GEV, read off the level. For Madrid it gives 42.3 °C.

Now look at the record. The hottest day of 2021 had 42.2 °C, and that of 2022 had 42.0 °C. Two years in a row, right at a level that should come once in a century. **Either we've been unlucky, or the years aren't alike.**

### Running example: the cell of Madrid

The heat is that of [2.2](#xev-space-maxima): E-OBS maps of the highest temperature of each day, from 1950 to 2025 [@cornes2018]. We take the cell that holds Madrid, and come back to the other 996 at the end.

The new part is the globe. We take NOAA's global mean surface temperature, GMST for short [@vose2021], and count it from the mean of 1850 to 1900. All ranges are 90 % ranges.

::::{figure}
:label: fig-xev-warming-record

:::{anywidget} figures/warming.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Above, dots from 1950 to 2025: the highest temperature of every day in the cell of Madrid in grey, and the hottest day of each year in black. They lie between 34.6 and 39.7 degrees until 1980 and between 37.8 and 42.2 after 2000. Below, the warming of the globe, which stays near 0.2 degrees until 1975 and then rises to 1.28 degrees in 2025"
}
:::

Point at a year, above or below. The purple line is the mean of the last four years.
::::

:::{aside}
**Why four years?** A single year of the globe jumps up in an El Niño and down after a volcano. That's not the warming we mean, and it hardly reaches the summer of Madrid. So people who study heatwaves take a running mean over four years [@philip2020], and so do we.
:::

(xev-warming-idea)=
## The idea

**ELI5: waves and tide.** You want to know how high the waves reach on a beach, and you put a stick in the sand every day at the highest wet spot. If you forget about the tide, the sticks are all over the place, and you'd say "the waves here are wild". Then somebody gives you the tide table. You subtract the tide, and the waves are quite regular. They just ride on something that goes up and down.

The global temperature is our tide, except that it only goes up. The hottest day of a year is a wave on top of it.

So we don't throw away the GEV. We let it ride: same shape, same width, but its location follows the globe.

:::{prf:algorithm} A GEV that follows a covariate
:label: xev-warming-alg

**Input:** the maximum of each year, and the covariate of each year.

1. Write the location as a level plus a slope times the covariate ([Step 1](#xev-warming-step-1)).
2. Fit the level, the slope, the scale and the shape together ([Step 2](#xev-warming-step-2)).
3. Pick a climate, put its covariate in, and read off the return level ([Step 3](#xev-warming-step-3)).
4. Hide years and see if the slope earns its place ([Step 4](#xev-warming-step-4)).

**Output:** the effect of the covariate, and a return level for each climate.
:::

(xev-warming-model)=
## A location that follows the globe

(xev-warming-step-1)=
### Step 1: One more number

Let $y_t$ be the hottest day of year $t$, and $x_t$ the warming of the globe in that year. Then

$$
\begin{aligned}
y_t &\sim \mathrm{GEV}(\mu_t, \sigma, \xi) \\
\mu_t &= \beta_0 + \beta_1 \, x_t
\end{aligned}
$$ (xev-warming-eq-model)

$\beta_0$ is where the location would be with a globe like that of 1850 to 1900. $\beta_1$ says how many degrees Madrid gets for each degree of the globe. With $\beta_1 = 0$ we're back at the law that stands still.

:::{prf:assumption} The law moves, and keeps its form
:label: xev-warming-a1
:enumerator: A1

The covariate moves the location. The scale $\sigma$ and the shape $\xi$ are the same in every year.
:::

:::{prf:assumption} A straight line
:label: xev-warming-a2
:enumerator: A2

The step from 0.2 to 0.3 °C of warming does the same as the one from 1.1 to 1.2 °C.
:::

:::{prf:assumption} Given the covariate, the years are independent
:label: xev-warming-a3
:enumerator: A3

Once you know $x_t$, a hot year says nothing about the next one.
:::

Why the location, and not the scale or the shape? The location is where the maxima sit, and warming moves the whole summer. The shape is the last one you should touch. One GEV for all years already struggles to pin it down, and a slope on it needs far more years than anybody has [@coles2001]. We test the scale in [Step 4](#xev-warming-step-4), and [8.4](#xev-all-moving) lets all three move.

(xev-warming-step-2)=
### Step 2: Fit all four together

The likelihood is that of a GEV, with density $f$, only that each year has its own location:

$$
\begin{aligned}
\log p(y \mid \theta) &= \sum_t \log f(y_t \mid \mu_t, \sigma, \xi) \\
\theta &= (\beta_0, \beta_1, \sigma, \xi)
\end{aligned}
$$ (xev-warming-eq-loglik)

The priors are wide: $\mathcal{N}(37, 8^2)$ for $\beta_0$, $\mathcal{N}(0, 5^2)$ for the slope, a half-normal of 5 °C for the scale and $\mathcal{N}(0, 0.2^2)$ for the shape.

| | Stands still | Follows the globe |
|---|--:|--:|
| slope $\beta_1$, °C per °C | — | **3.6** (2.8 to 4.3) |
| scale $\sigma$, °C | 1.70 (1.49 to 1.95) | 1.20 (1.04 to 1.39) |
| shape $\xi$ | −0.29 (−0.39 to −0.16) | −0.25 (−0.36 to −0.09) |
| 100-year level, 1950 | 42.3 °C | 40.0 °C (39.5 to 41.0) |
| 100-year level, 2025 | 42.3 °C | **44.2 °C** (43.3 to 45.5) |

Two things to see here. First, Madrid's hottest day warms more than three times as fast as the globe. That's less odd than it sounds: most of the globe is ocean, which warms slowly, and a dry summer soil can't cool itself by evaporation.

Second, look at the scale. The law that stands still has nowhere to put the warming, so it calls it scatter. **A trend that you don't model doesn't disappear, it hides in $\sigma$.** That's the wild beach without the tide table.

:::{dropdown} Code: the fit with NumPyro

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

# the hottest day of each year from 1950 to 2025 in the cell of Madrid, °C (E-OBS 34.0e)
y = jnp.array([float(v) for v in """
37.7 39.0 36.6 35.1 36.3 34.6 35.7 38.3 38.4 38.5 36.6 35.9 37.1 35.4 36.1 38.8 39.7 38.6 37.7 37.3
36.8 36.9 35.9 37.6 38.5 38.5 38.8 35.0 39.3 37.7 37.8 39.0 38.9 36.6 38.6 38.4 38.2 40.0 39.0 39.0
38.7 39.9 38.5 40.6 39.3 41.2 38.1 37.9 38.4 38.6 38.1 38.2 37.8 40.2 39.4 39.8 39.3 38.9 38.7 38.5
37.8 39.2 40.9 38.2 38.2 40.6 39.8 40.8 41.0 41.1 40.3 42.2 42.0 40.5 40.8 41.0
""".split()])
# the globe above 1850 to 1900, a mean over four years, °C (NOAAGlobalTemp 6.1)
x = jnp.array([float(v) for v in """
0.12 0.12 0.14 0.18 0.19 0.16 0.11 0.10 0.14 0.19 0.23 0.23 0.22 0.22 0.17 0.13 0.11 0.10 0.13 0.18
0.19 0.17 0.20 0.22 0.20 0.22 0.19 0.20 0.24 0.29 0.37 0.41 0.42 0.45 0.42 0.37 0.39 0.39 0.44 0.47
0.52 0.54 0.50 0.50 0.48 0.49 0.52 0.57 0.65 0.63 0.65 0.66 0.66 0.71 0.74 0.77 0.78 0.79 0.79 0.78
0.80 0.80 0.82 0.83 0.83 0.90 0.99 1.06 1.09 1.12 1.12 1.11 1.11 1.16 1.22 1.28
""".split()])
middle = x.mean()  # NUTS likes a covariate that is centred


def model(y):
    at_middle = numpyro.sample("at_middle", dist.Normal(37.0, 8.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    location = at_middle + slope * (x - middle)
    numpyro.sample("tops", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


# start where every year is possible
start = init_to_value(values={"at_middle": 38.0, "slope": 0.0, "scale": 1.7, "shape": 0.0})
run = MCMC(NUTS(model, init_strategy=start), num_warmup=1000, num_samples=2000, num_chains=4,
           chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
draws = run.get_samples()


def show(name, values):
    low, mid, high = np.quantile(values, [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.2f} ({low:.2f} to {high:.2f})")


show("slope, °C per °C of the globe", draws["slope"])
show("scale, °C", draws["scale"])
for name, warming in (("1950", x[0]), ("2025", x[-1]), ("a globe 2 °C warmer", 2.0)):
    location = draws["at_middle"] + draws["slope"] * (warming - middle)
    show(f"100-year level, {name}", gev_return_level(100.0, location, draws["scale"], draws["shape"]))
    show(f"chance of a day above 40 °C, {name}", gev_survival(40.0, location, draws["scale"], draws["shape"]))
```
:::

(xev-warming-step-3)=
### Step 3: A return level needs a climate

With a law that moves, "the 100-year level" isn't one number any more. You have to say in which climate. Put the covariate of that climate in, and use the formula of [4.5](#xev-return-levels):

$$
\begin{aligned}
z_T(x) &= \beta_0 + \beta_1 x + \frac{\sigma}{\xi} \left[ c_T^{-\xi} - 1 \right] \\
c_T &= -\log(1 - 1/T)
\end{aligned}
$$ (xev-warming-eq-level)

Only the first part knows the climate. So all levels move at the same pace: the typical year, the 100-year level and the 1,000-year level each go up by 3.6 °C for each degree of the globe.

::::{figure}
:label: fig-xev-warming-against

:::{anywidget} figures/warming.mjs
:css: figures/start.css

{
  "figure": "against",
  "alt": "The hottest day of each year against the warming of the globe, from 0 to 2.5 degrees. A blue line for the typical year rises from 36.7 degrees at no warming to 41.2 today and 43.8 at 2 degrees. An orange line for the 100-year level runs above it, from 39.6 to 44.2 and 46.7, with a range that opens beyond today. A dashed grey line at 42.3 is the level of the law that stands still"
}
:::

Move the slider to a warmer globe. Right of today, on the shaded side, it's the straight line of [A2](#xev-warming-a2) that speaks, and no data.
::::

And what does it mean for a day that people remember? Take 40 °C:

::::{figure}
:label: fig-xev-warming-climates

:::{anywidget} figures/warming.mjs
:css: figures/start.css

{
  "figure": "climates",
  "alt": "Two bell-shaped curves over the hottest day of the year. A dashed grey one, the law that stands still, is wide and centred near 38.5 degrees. An orange one for the climate of 2025 is narrower and centred near 41. The part above 40 degrees is filled, 85 per cent of the years. In the climate of 1950 it is 1 per cent"
}
:::

Pick a year and a temperature. The dots are the maxima within five years of it.
::::

| A day above 40 °C in Madrid | Chance in one year |
|---|--:|
| climate of 1950 | 1 % (0.1 to 3) |
| the law that stands still, any year | about 20 % |
| climate of 2025 | 85 % (70 to 95) |

**A shift of four degrees isn't much for the mean. For the tail it's the difference between "never seen" and "nearly every summer".** You'll find the same with marine heatwaves: a small shift of the mean, and a threshold that was rare is passed every year. How to turn this into "climate change made it so many times more likely" is [9.1](#xev-probability-ratio).

The "100-year level" of the law that stands still, 42.3 °C, comes back once in 5 years in the climate of today (2.6 to 10).

(xev-warming-step-4)=
### Step 4: Does it earn its place?

A slope always improves the fit on the years it has seen. So we ask about years it hasn't seen. We hide every eighth year, fit the others, and add up how likely the hidden ones were. Then the next eighth, until each year was hidden once:

::::{figure}
:label: fig-xev-warming-follow

:::{anywidget} figures/warming.mjs
:css: figures/start.css

{
  "figure": "follow",
  "alt": "The hottest day of each year from 1950 to 2025, with the typical year of four laws to switch between. If the location follows nothing it is a flat band at 38.3 degrees. If it follows the globe it rises from 37 to 41 degrees, with small steps. If it follows the calendar it is a straight line from 37 to 40.5"
}
:::

Change what the location follows.
::::

| The location follows | Slope | Hidden years, against nothing |
|---|--:|--:|
| the globe, a mean of four years | 3.6 °C per °C | +23.1 nats |
| the globe, that year alone | 3.2 °C per °C | +22.5 nats |
| the calendar | 2.7 °C in 50 years | **+25.1 nats** |

23 nats are a lot: the hidden years are $10^{10}$ times more likely if you know the globe. But look at the last line. **The calendar does as well, even a bit better.** Of course it does. Between 1950 and 2025 the globe and the calendar have a correlation of 0.96, and 76 noisy summers can't tell them apart.

So why bother with the globe? Because of what you can ask afterwards. "The hottest day in 2050" has no answer in {eq}`xev-warming-eq-model`, and it shouldn't have one: it depends on what we burn until then. "The hottest day in a world that's 2 °C warmer" has one, 43.8 °C in the typical year. The calendar would simply go on with its straight line, whatever we do.

**The data can't choose between them, but the question can.**

Two more things we can put to the same test:

- **Does the slope change?** We give the years after 1987 a slope of their own. It's 3.9 before (1.5 to 6.3) and 3.5 after (2.4 to 4.6). That's the same, and the hidden years get 2 nats worse. So [A2](#xev-warming-a2) stands, as far as we can see.
- **Does the scale change?** With $\log \sigma_t = \gamma_0 + \gamma_1 x_t$ the hidden years gain 4 more nats, and the scale *shrinks* with warming. The 100-year level of today would then be 43.2 °C (42.5 to 44.3) in place of 44.2. So for Madrid [A1](#xev-warming-a1) is in doubt. In the rest of Iberia it mostly isn't: a shrinking scale is clear in 12 % of the cells, and 5 % would be there by chance. We come back to it in [8.4](#xev-all-moving).

(xev-warming-test)=
## Does it hold?

### On the next 25 years

Hiding every eighth year is kind to a trend, since there are always neighbours on both sides. A harder test is the one that a planner faces. It's the end of 2000. You fit what you have, and then 25 years come that nobody has seen.

::::{figure}
:label: fig-xev-warming-ahead

:::{anywidget} figures/warming.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "The hottest day of each year from 1950 to 2025, with a law fitted on the years until 2000. If it stands still, 23 of the 25 later years are hotter than its typical year, and 2 are hotter than its 100-year level. If it follows the globe, its typical year goes on rising to 41.8 degrees in 2025, 6 of the later years are hotter than that, and none passes the 100-year level"
}
:::

Switch between the two laws. Blue and orange dots came after the fit.
::::

If nothing changes, half of the later years should be hotter than the typical year. For the law that stands still it's 23 of 25. Two of them even pass its 100-year level. The law that follows the globe is 21 nats better.

But it isn't perfect. It gave the globe its real temperature, and still only 6 of 25 years were hotter than its middle. It rose a bit too fast. With a globe that had warmed by only 0.5 °C, the slope wasn't well known yet, and you see it in the band: for 2025 the typical year is anywhere from 40.0 to 43.6 °C.

### Is the rare level passed as often as it should?

Take the level that a year passes with a chance of 1 in 10. In 38 years that's 3.8 times.

| Passed the 10-year level | 1950 to 1987 | 1988 to 2025 |
|---|--:|--:|
| the law stands still | **0** | **9** |
| it follows the globe | 4 | 2 |

The total is fine for both, give or take a year that lies right on the line. The law that stands still is right on average, too high in the first half and too low in the second. So check a return level in pieces of the record, not only on all of it.

### If we knew the truth

400 made-up records of 76 years, from a law with Madrid's numbers. We know the 100-year level of the last year, and ask each fit for it:

| True slope | Fit | Typical error | Truth inside the 90 % range |
|--:|---|--:|--:|
| 0 | stands still | 0.41 °C | 89 % |
| 0 | follows the globe | 0.52 °C | 92 % |
| 1 | stands still | 0.63 °C | 85 % |
| 1 | follows the globe | 0.58 °C | 87 % |
| 3.5 | stands still | 1.31 °C | 72 % |
| 3.5 | follows the globe | 0.55 °C | 90 % |

If there's no trend, the extra number costs you 0.1 °C. If there is one and you leave it out, you're 1.2 °C too low on average. And with a true slope of 1, 76 years are enough to see it in 79 % of the records.

(xev-warming-map)=
## Everywhere in Iberia

The same fit in each of the 997 cells:

::::{figure}
:label: fig-xev-warming-map

:::{anywidget} figures/warming.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia in cells of 0.25 degrees, coloured by the warming of the hottest day for each degree of the globe. Nearly all of it is orange, about 3 degrees, with the strongest colour near Barcelona and Valencia, above 5 degrees, and paler cells in the west. A few cells in the Pyrenees are blue"
}
:::

Tap a cell for its numbers, and switch to what the law that stands still would miss.
::::

| | Per °C of the globe | 100-year level, today | …if the law stood still |
|---|--:|--:|--:|
| Lisbon | 1.4 (0.4 to 2.4) | 42.2 °C | 41.3 °C |
| Seville | 1.6 (0.7 to 2.5) | 47.5 °C | 46.2 °C |
| Granada | 2.0 (1.3 to 2.7) | 42.4 °C | 41.5 °C |
| Bilbao | 3.2 (2.1 to 4.2) | 42.8 °C | 41.7 °C |
| Zaragoza | 3.3 (2.4 to 4.3) | 45.4 °C | 43.7 °C |
| Madrid | 3.6 (2.8 to 4.3) | 44.2 °C | 42.3 °C |
| Valencia | 5.2 (4.2 to 6.1) | 45.7 °C | 43.8 °C |
| Barcelona | 5.8 (4.9 to 6.7) | 45.4 °C | 42.2 °C |

(The map uses fewer random draws for each cell, so the last digit can differ from the table.) In the middle cell the hottest day warms by 3.0 °C for each degree of the globe, and in 95 % of the cells the range is above zero. If we fit until 2000 and look at the 25 years after it, the globe helps in 84 % of the cells.

:::{warning}
Don't read 95 % of 997 cells as 946 proofs. Neighbours share their hot summers, and [all of Iberia is worth about 20 places](#xev-space-maxima). And don't trust a single cell too much either. E-OBS is made from stations, and these come, go and move. The blue cells in the Pyrenees, next to orange ones, look more like a station than like a climate. For Barcelona I'd want to see the station before I believe 5.8. [Chapter 12](#xev-ch12) and [chapter 13](#xev-ch13) let the cells help each other.
:::

(xev-warming-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-warming-a1), same form | dry soils make hot years hotter, or a cap is near | hidden years like a second slope on $\log \sigma$ | [all three move](#xev-ch8) |
| [A2](#xev-warming-a2), a line | the haze of the 1970s cooled Europe more than the globe | one slope before, another one after | a bend, or [a smooth curve](#xev-ch8) |
| [A3](#xev-warming-a3), independent | the soil remembers a dry winter | hot years in pairs | [a state that carries over](#xev-ch10) |
| the covariate stands for the cause | anything else that rose since 1950: the city, the station | it fits, and it's not the climate | a rural station, more places |

The last one has no test. A slope on the globe is not a proof that the globe did it. Any index that goes up gives a good fit here, and [7.5](#xev-which-covariates) is about that trap.

(xev-warming-which)=
## Which one to use

| You want | Use |
|---|---|
| the level for a record without a trend | the [GEV that stands still](#xev-return-levels). It's 0.1 °C better |
| the level for the climate of today | the globe, with today's value |
| the level for a world at 2 °C | the globe, and say that it's beyond the data |
| a description of the past, no future | the calendar is fine |
| to know which years were driven by the winds | [the covariate that did it](#xev-nao-rain) |

If you remember one thing: **a return level belongs to a climate. If the record changes and your law doesn't, it's right on average and wrong today.**

The globe is a covariate that only goes one way. In [7.2](#xev-nao-rain) we take one that goes up and down, the North Atlantic Oscillation, and we'll see that it needs another way to read off a return level.

(xev-warming-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$ | a year, from 1950 to 2025 | $\mathbb{N}$ | — |
| $y_t$ | the hottest day of the year | $\mathbb{R}$ | °C |
| $x_t$ | warming of the globe since 1850 to 1900, a mean of four years | $\mathbb{R}$ | °C |
| $\mu_t$ | location of the GEV in year $t$ | $\mathbb{R}$ | °C |
| $\beta_0$ | the location for $x = 0$ | $\mathbb{R}$ | °C |
| $\beta_1$ | the effect: degrees here for each degree of the globe | $\mathbb{R}$ | °C / °C |
| $\sigma$, $\xi$ | scale and shape | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $z_T(x)$ | the level that a year in climate $x$ passes with a chance of $1/T$ | $\mathbb{R}$ | °C |

:::

:::{dropdown} Words

- **Covariate**: something you know about each year besides the maximum, and put into the law.
- **Stationary**: the law is the same in every year. We say that it stands still.
- **Typical year**: the level that every second year passes, $z_2$.
- **Nat**: the unit of a log-probability with the natural logarithm. A difference of 2.3 nats is a factor of ten.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-drivers/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-drivers). We acknowledge the E-OBS dataset and the data providers in the ECA&D project. The global temperature is NOAAGlobalTemp 6.1.
