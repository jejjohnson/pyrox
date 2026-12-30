---
title: "8.5 · Return levels that change year by year"
subtitle: "Extremes and events · priors on the trend"
short_title: "8.5 Moving return levels"
description: "What is a 100-year level when every year has its own law? It's one of three things: the level of a single year, a level for a window of years that is passed once on average, or one that holds for the whole window with a given chance. We compute all three for the hottest days of Iberia, and test them on years that came later."
label: "xev-moving-levels"
date: "2026-12-30"
keywords: ["extreme values", "return level", "return period", "effective return level", "design life level", "non-stationary GEV", "climate change", "scenario", "Iberia", "Madrid", "E-OBS", "temperature", "NumPyro", "NUTS", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: no-U-turn sampler
---

+++ {"part": "abstract"}

"Once in 100 years" needs 100 years that are alike. With a location that moves there aren't any. So you have to say which years you mean: one year, or a window of them. We do both for the hottest day of the year in Madrid. The 100-year level of 1950 was 39.2 °C, and in the climate of 2025 a year passes it with a chance of 82 %. For something that should stand from 2026 to 2075 and be passed with a chance of 10 % at most, the level is 46.2 °C, and a law that stands still says 43.2 °C. In all of Iberia, levels built in 2000 with a law that stands still were passed 5.5 times in the 25 years after, in place of once. But a level for the future also needs a guess about the future: between a warming that stops and one that doubles, the level moves by almost 5 °C.

+++

(xev-moving-levels-problem)=
## The problem

You're asked for the 100-year level of the hottest day in Madrid. Somebody lays rails there and wants to know how much they will expand.

In [4.5](#xev-return-levels) that was one number. A level $z$ that a year passes with a chance of 1 %. So in 100 years it's passed once on average. The two sentences say the same as long as all years have the same law.

Now the location moves, by half a degree in ten years. The first sentence still works, but it needs a date. The second one is broken: the 100 years that you'd have to wait are not alike. It's the same with a tide gauge. If the mean sea level rises by 30 cm while the wall stands, which "100-year flood" was the wall built for?

**So what do we tell them, and does the answer hold when the years come?**

### Running example: The hottest day of the year in Madrid

The hottest day of each year from 1950 to 2025 in the cell of Madrid (E-OBS, [@cornes2018]), as in [8.4](#xev-all-moving), and later all 997 cells of Iberia. The law is the one that won there: a line in the location, and the same scale and shape in all years. What we build should stand from 2026 to 2075.

(xev-moving-levels-idea)=
## The idea

**ELI5: a rising staircase of dice.** Every year you throw a die, and you lose if you get more than some number. If it's always the same die, "how often do I lose?" has one answer. But someone gives you a die with bigger numbers each year. Then you can ask three things. How likely do I lose *this* year? How often do I lose in the next 50 years? And what's the chance that I don't lose at all in these 50? All three are good questions. They have different answers, and only one of them is what the person with the rails wants to know.

:::{prf:algorithm} A level for a climate that moves
:label: xev-moving-levels-alg

**Input:** draws of a GEV with a trend, the years that matter, the chance that you accept.

1. For one year: put the year into the law, and take its level ([Step 1](#xev-moving-levels-step-1)).
2. For a window: take the level that's passed once in it on average ([Step 2](#xev-moving-levels-step-2)).
3. Or the level that holds in all of its years with a given chance ([Step 3](#xev-moving-levels-step-3)).
4. Say what you assumed about the years after the record, and try others ([Step 4](#xev-moving-levels-step-4)).

**Output:** a level that comes with its years.
:::

(xev-moving-levels-model)=
## The levels, piece by piece

:::{prf:assumption} The law, and it goes on
:label: xev-moving-levels-a1
:enumerator: A1

$$
\begin{aligned}
y_t &\sim \text{GEV}(\mu_t, \sigma, \xi) \\
\mu_t &= \mu_0 + \mu_1 x_t
\end{aligned}
$$

$x_t$ is the time in decades from the middle of the record, with the priors of [8.4](#xev-all-moving-a2). The line goes on after 2025 with the same slope. Given the law, the years are independent.
:::

(xev-moving-levels-step-1)=
### Step 1: One year

Uses [A1](#xev-moving-levels-a1).

The simplest one. Fix the year $t$ and pretend that its climate lasts forever:

$$
z_T(t) = \mu_t + \frac{\sigma}{\xi} \left( \left( -\log \left( 1 - \tfrac{1}{T} \right) \right)^{-\xi} - 1 \right)
$$ (xev-moving-levels-eq-year)

It's often called an *effective* return level. For Madrid it's 39.2 °C (38.7 to 40.1) in 1950 and 43.2 °C (42.5 to 44.4) in 2025. The law that stands still says 42.3 °C for both, so too much for 1950 and too little for today.

You can also turn it around. Take the 100-year level of 1950 and follow it. How likely does a year pass it later?

::::{figure}
:label: fig-xev-moving-levels-fate

:::{anywidget} figures/moving_levels.mjs
:css: figures/start.css

{
  "figure": "fate",
  "alt": "The chance that a year in Madrid passes the 100-year level of 1950, for each year from 1950 to 2075, with a 90 percent band. It starts at 1 percent, is 14 percent in 1975, crosses a half around 2002 and reaches 82 percent in 2025, where the band goes from 56 to 97 percent"
}
:::

The 100-year level of 1950 in later climates.
::::

In 1950 it was one year in a hundred. In the climate of 1975 it's one in 7, and in 2000 about one in two. In 2025 it's 82 %, so it's an unusual summer that *doesn't* pass it. (The chance climbs that fast because the location moved by 4 °C in 75 years, and the scale is only 1.2 °C.)

This is a good way to explain a trend to people who don't care about locations and scales. It has a limit though. Nobody builds for one year.

(xev-moving-levels-step-2)=
### Step 2: Once in a window

Uses [Step 1](#xev-moving-levels-step-1).

Say which years, $t_1$ to $t_2$. Each of them passes a level $z$ with its own chance, and the sum of the chances is how many years pass it on average. Then look for the $z$ where the sum is one:

$$
\sum_{t = t_1}^{t_2} \left( 1 - F_t(z) \right) = 1
$$ (xev-moving-levels-eq-once)

$F_t$ is the distribution function of the GEV of year $t$. When all years are alike and there are $T$ of them, each term is $1/T$ and you're back at the old return level. So this is the honest translation of "once in $T$ years".

There's no formula for $z$ any more, but the sum only goes down when $z$ goes up, so you halve an interval until you have it. `nonstationary_return_level` does that. Its `return_period` is the number of years for each pass, so with a period equal to the length of the window you get one pass.

(xev-moving-levels-step-3)=
### Step 3: Never in a window, nearly

Uses [Step 1](#xev-moving-levels-step-1).

"Once on average" isn't what you want for rails, though. In that case it's quite likely that they bend. You want a level that holds in *all* the years, with a chance of 90 %, say. That's the design life level of [Rootzén and Katz](#xev-return-levels-step-5) [@rootzen2013]:

$$
\prod_{t = t_1}^{t_2} F_t(z) = 0.9
$$ (xev-moving-levels-eq-life)

We don't know the law, we only have draws of it. So average the left side over the draws, *then* solve. In that way the level also covers that we could be wrong about the slope. (The same was the predictive level in [4.5](#xev-return-levels-step-5).)

::::{figure}
:label: fig-xev-moving-levels-meanings

:::{anywidget} figures/moving_levels.mjs
:css: figures/start.css

{
  "figure": "meanings",
  "alt": "Madrid's hottest day of each year with the 100-year level of each year, which rises from 39 degrees in 1950 to 46 in 2075. After 2026 two flat lines show the level that is passed once on average in the life of the building, and above it the one that is passed with a chance of 10 percent. Both rise with the length of the life. If the law stands still they're about three degrees lower for a life of fifty years"
}
:::

Change how long it has to stand.
::::

| It stands from 2026 for | Once on average, still | Once on average, moving | Passed with 10 %, still | Passed with 10 %, moving |
|--:|--:|--:|--:|--:|
| 10 years | 40.8 °C | 42.5 °C | 42.4 °C | 43.7 °C |
| 25 years | 41.6 °C | 43.6 °C | 42.9 °C | 44.8 °C |
| 50 years | 42.0 °C | 45.0 °C | 43.2 °C | 46.2 °C |
| 75 years | 42.3 °C | 46.5 °C | 43.4 °C | 47.7 °C |

(Both levels average the chances over the draws before they solve for $z$. With one level for each draw, as in the code below, "once on average" is 44.8 °C (43.9 to 46.0) for the 50 years.)

Two things to see. A longer life needs a higher level even if nothing moves, because there are more throws of the die. And with a trend the last years count most, so the difference between the two laws grows with the life: 1.9 °C for 25 years and 4.3 °C for 75.

:::{dropdown} Code: the three levels in Madrid, with NumPyro and pyrox-xtreme

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_return_level, gev_survival, nonstationary_return_level

jax.config.update("jax_enable_x64", True)

# the hottest day of each year from 1950 to 2025 in the cell of Madrid, °C (E-OBS 34.0e)
y = jnp.array([float(v) for v in """
37.7 39.0 36.6 35.1 36.3 34.6 35.7 38.3 38.4 38.5 36.6 35.9 37.1 35.4 36.1 38.8 39.7 38.6 37.7 37.3
36.8 36.9 35.9 37.6 38.5 38.5 38.8 35.0 39.3 37.7 37.8 39.0 38.9 36.6 38.6 38.4 38.2 40.0 39.0 39.0
38.7 39.9 38.5 40.6 39.3 41.2 38.1 37.9 38.4 38.6 38.1 38.2 37.8 40.2 39.4 39.8 39.3 38.9 38.7 38.5
37.8 39.2 40.9 38.2 38.2 40.6 39.8 40.8 41.0 41.1 40.3 42.2 42.0 40.5 40.8 41.0
""".split()])
decades = lambda year: (jnp.atleast_1d(year) - 1987.5) / 10
window = decades(jnp.arange(2026, 2076))


def model(y):
    mu0 = numpyro.sample("mu0", dist.Normal(37.0, 8.0))
    mu1 = numpyro.sample("mu1", dist.Normal(0.0, 1.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    loc = mu0 + mu1 * decades(jnp.arange(1950, 2026))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(loc, scale, shape), obs=y)


begin = {"mu0": 38.5, "mu1": 0.0, "scale": 1.5, "shape": -0.1}
kernel = NUTS(model, target_accept_prob=0.95, init_strategy=init_to_value(values=begin))
run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
s = run.get_samples()
show = lambda words, v: print(words, "%.1f °C (%.1f to %.1f)" % tuple(np.quantile(v, [0.5, 0.05, 0.95])))

# one year
for year in (1950, 2025, 2075):
    loc = s["mu0"] + s["mu1"] * decades(year)
    show(f"100-year level of {year}:", gev_return_level(100.0, loc, s["scale"], s["shape"]))

# the law of each year of the window, for each draw: (draw, year)
loc = s["mu0"][:, None] + s["mu1"][:, None] * window
scale, shape = (jnp.broadcast_to(s[k][:, None], loc.shape) for k in ("scale", "shape"))

# passed once in the window, on average: a level for each draw
show("once from 2026 to 2075:", nonstationary_return_level(50.0, loc, scale, shape, time_axis=1))

# never passed in the window, with a chance of 90 %: one level for all draws together
never = lambda z: jnp.exp(jnp.log1p(-gev_survival(z, loc, scale, shape)).sum(1)).mean()
low, high = 30.0, 70.0
for _ in range(40):
    middle = (low + high) / 2
    low, high = (middle, high) if never(middle) < 0.9 else (low, middle)
print(f"holds from 2026 to 2075 with a chance of 90 %: {high:.1f} °C")
```
:::

(xev-moving-levels-step-4)=
### Step 4: And if the line doesn't go on?

Uses [Step 3](#xev-moving-levels-step-3).

Everything after 2025 rests on [A1](#xev-moving-levels-a1). The band in the figures says how well we know the slope of the *past*. It says nothing about whether the slope stays. That depends on what we burn, and no yearly maximum up to 2025 knows about it.

So take the level that we built with the line, 46.2 °C, and see what happens to it if the slope is another one after the record:

::::{figure}
:label: fig-xev-moving-levels-slopes

:::{anywidget} figures/moving_levels.mjs
:css: figures/start.css

{
  "figure": "slopes",
  "alt": "The chance that the level is passed at least once from 2026 to 2075, against the slope after the record as a share of the one before. It's near zero if the warming stops, 10 percent if the slope stays, 46 percent if it's half as steep again and 86 percent if it doubles"
}
:::

The same building in other futures.
::::

| Slope after 2025 | Chance to pass 46.2 °C until 2075 | You should have built for |
|---|--:|--:|
| zero, the warming stops | less than 1 % | 44.1 °C |
| half of it | 2 % | 45.1 °C |
| the same | 10 % | 46.2 °C |
| half as steep again | 46 % | 47.5 °C |
| twice | 86 % | 48.9 °C |

So between "it stops" and "it doubles" there are almost 5 °C.

Compare that with the shape or the prior, which we spent chapters on. **For a level 50 years ahead, the future slope can matter more than all of that, and it isn't in the data.** If you have a covariate with scenarios, use it: with the warming of the globe from [7.1](#xev-warming) you can put in one curve for each path of emissions, and the question becomes one that climate models can answer.

(xev-moving-levels-test)=
## Does it hold?

We can't wait until 2075. But we can go back to 1980, 1990 and 2000, act as if we were building then, and look at the 25 years that came. In all 997 cells:

::::{figure}
:label: fig-xev-moving-levels-test

:::{anywidget} figures/moving_levels.mjs
:css: figures/start.css

{
  "figure": "test",
  "alt": "How many of the next 25 years passed the level that should be passed once on average, as a share of the cells, for a law that stands still and for one whose location moves. Built after 2000, most cells passed it four times or more with the law that stands still, and 5.5 times on average. With the location that moves it's 2.5 times"
}
:::

The level that should be passed once in the next 25 years.
::::

| Built after | Passed, should be once: still | moving | The 10 % level, passed in how many cells: still | moving |
|---|--:|--:|--:|--:|
| 1980 | 3.9 times | 4.1 times | 34 % | 31 % |
| 1990 | 2.5 times | 1.1 times | 25 % | 9 % |
| 2000 | 5.5 times | 2.5 times | 43 % | 16 % |

The law that stands still is wrong every time. Whoever built in 2000 for "once in the next 25 years" got it five or six times.

The moving law is much better in 1990 and 2000, but look at 1980: there it's no better at all. That's not a bug. Until 1980 the middle cell had warmed by only 0.07 °C in ten years, so the line was flat. Then the hottest days jumped by about a degree and stayed there for 25 years, and no straight line knows about a jump. In 2000 the slope until then was 0.31, but the summers after it got hotter faster than that. So 2.5 times and not once. It's what [Step 4](#xev-moving-levels-step-4) says, only that this time it really happened: **the past slope wasn't the future slope.**

(Neighbouring cells share their summers. So these are more like 20 places than 997, and three starts that overlap. Take the numbers as what happened, not as a precise error rate.)

(xev-moving-levels-map)=
### And everywhere?

::::{figure}
:label: fig-xev-moving-levels-map

:::{anywidget} figures/moving_levels.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia with the level that is passed from 2026 to 2075 with a chance of 10 percent. It goes from 38 degrees and less in the Pyrenees and on parts of the north coast to about 52 in the southwest"
}
:::

Tap a cell.
::::

The level itself mostly shows where it's hot. The difference is more interesting. In the middle cell the moving law asks for 1.9 °C more than the one that stands still, and 90 % of the cells are between 0.2 and 3.3 °C. (In 4 % of the cells it asks for less, mostly where the hottest days cooled or hardly warmed.)

And the fate of 1950's level? In the middle cell a year in the climate of 2025 passes it with a chance of 36 %. "Once in 100 years" became once in three. In 86 % of the cells it's more than one year in ten.

As in [8.4](#xev-all-moving), don't trust a single cell too much. (The last digit of a level can also differ from the table above, since each cell has fewer draws.) Each one was fitted alone, and the slope of one cell can be off because a station moved. [Chapter 13](#xev-ch13) lets them share.

(xev-moving-levels-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-moving-levels-a1), the line goes on | emissions change, or the past slope had a part that comes and goes | nothing, until it's too late | several futures ([Step 4](#xev-moving-levels-step-4)), or a covariate with scenarios ([7.1](#xev-warming)) |
| [A1](#xev-moving-levels-a1), a line at all | the warming started late | levels from early fits are too low | [8.2](#xev-splines), [8.3](#xev-gp-trend), or the globe |
| [A1](#xev-moving-levels-a1), only the location | the spread changes too | the level of a far year is off, in Madrid by 0.7 °C in 2075 | [8.4](#xev-all-moving) |
| the years are independent | one drought dries the soil for two summers | passes come in pairs | the average number still holds. "Never in the window" is then a bit too careful |

(xev-moving-levels-which)=
## Which one to use

| The question | Take |
|---|---|
| how extreme was this summer? | the level, or the chance, of that year ([Step 1](#xev-moving-levels-step-1)) |
| how has the risk changed since 1950? | the chance to pass an old level ([Step 1](#xev-moving-levels-step-1)) |
| something that may fail now and then, and gets repaired | once in a window ([Step 2](#xev-moving-levels-step-2)) |
| something that must not fail | the level that holds for the whole window ([Step 3](#xev-moving-levels-step-3)) |
| more than 20 or 30 years ahead | any of them, for several futures ([Step 4](#xev-moving-levels-step-4)) |

If you remember one thing: **a return level needs its years next to it. "46.2 °C, passed with a chance of 10 % between 2026 and 2075 if the warming goes on" can be checked and argued about. "The 100-year level" can't.**

That's the end of the chapter. Every trend here was a function of the year, and the scale and the shape could have one too. Next we put two climates into one law, and ask how much more likely the warming made a hot day: [9.1](#xev-probability-ratio). Parameters that move on their own, from one year to the next, like the state of an ocean model, come in [chapter 10](#xev-ch10).

(xev-moving-levels-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest day of year $t$ in one cell | $\mathbb{R}$ | °C |
| $x_t$ | decades from the middle of the record | $\mathbb{R}$ | ten years |
| $\mu_t$, $\sigma$, $\xi$ | location of year $t$, scale and shape | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $\mu_0$, $\mu_1$ | location in the middle, and its slope | $\mathbb{R}$ | °C, °C per ten years |
| $F_t$ | distribution function of the GEV of year $t$ | $[0, 1]$ | — |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $z_T(t)$ | $T$-year level in the climate of year $t$ | $\mathbb{R}$ | °C |
| $z$ | one level for a whole window | $\mathbb{R}$ | °C |
| $t_1$, $t_2$ | first and last year of the window | $\mathbb{N}$ | year |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-moving-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-moving-heat).

We acknowledge the E-OBS dataset from the EU-FP6 project UERRA (<https://uerra.eu>) and the Copernicus Climate Change Service, and the data providers in the ECA&D project (<https://www.ecad.eu>) [@cornes2018]. It's free for research and education that isn't commercial.
