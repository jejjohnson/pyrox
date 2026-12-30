---
title: "8.4 · Location, scale and shape all moving"
subtitle: "Extremes and events · priors on the trend"
short_title: "8.4 All three moving"
description: "Do hot summers in Iberia only get hotter, or also more variable? We give the scale and the shape of the GEV a line in time too, in 997 cells. The location moves nearly everywhere. The other two move in about as many cells as shuffled years give, and they make every return level much less sure."
label: "xev-all-moving"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "trend in the scale", "trend in the shape", "link function", "variability", "field significance", "shuffled years", "Iberia", "E-OBS", "temperature", "NumPyro", "NUTS", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: no-U-turn sampler
---

+++ {"part": "abstract"}

A GEV has three numbers, and so far only one of them moved. Here all three get a line in time: the location, the logarithm of the scale, and the shape. That's easy to write down, and we fit it to the hottest day of each year in 997 cells of Iberia. The location clearly goes up in 93 % of them. The scale shows a trend in 8 % and the shape in 2 %, and shuffled years give you as many. On hidden years the bigger laws don't do better. They have a price too: with a moving scale the range of today's 100-year level is 30 % wider, and with a moving shape it's twice as wide. But if the scale does change and you leave that out, your range is too narrow or in the wrong place. So move the location, add the scale if a range matters to you, and leave the shape alone.

+++

(xev-all-moving-problem)=
## The problem

In 2003 Europe had a summer that didn't fit. Not even a warmer climate explained it well, unless the summers also got more *variable*: a wider bell, not only a shifted one. If that's true, then the hottest days rise faster than the typical ones, and all of our return levels so far are too low.

You find the same question everywhere. Does the sea level at the coast only rise, or do the surges on top of it change too? Does chlorophyll only decline, or are the blooms more erratic? One is a shift of the mean and the other a change of the spread, and people often look at one and talk about the other.

[7.1](#xev-warming) gave us a hint. In Madrid the scale seemed to *shrink*. **So should we let the scale and the shape move as well, and would we see it if they did?**

### Running example: The hottest day of the year in Iberia

The same data as in [2.2](#xev-space-maxima) and [7.1](#xev-warming): the hottest day of each year from 1950 to 2025, in 997 cells of 0.25° (E-OBS, [@cornes2018]). We start in the cell of Madrid, and then do all of them.

(xev-all-moving-idea)=
## The idea

**ELI5: a dartboard on a truck.** Someone throws darts at a board and you only see where they land. If the board moves to the right, all darts move to the right. That's the location, and you notice it after a few throws. If the player gets tired, the darts spread out more. That's the scale. You need many throws for that, since a single bad dart says nothing. And if only the *very worst* throws get worse? That's the shape. You'd have to watch for a very long time, since there are so few of them.

You have 76 throws.

:::{prf:algorithm} A GEV with three lines
:label: xev-all-moving-alg

**Input:** yearly maxima with their years, in one place or in many.

1. Give each parameter a line, on a scale where a line makes sense ([Step 1](#xev-all-moving-step-1)).
2. Put a prior on each trend, and look at what it allows ([Step 2](#xev-all-moving-step-2)).
3. Fit the small law, then the larger ones ([Step 3](#xev-all-moving-step-3)).
4. Do it everywhere, and count how many places show a trend by luck ([Step 4](#xev-all-moving-step-4)).

**Output:** the trends that you can defend, and return levels with a date.
:::

(xev-all-moving-model)=
## The model, piece by piece

(xev-all-moving-step-1)=
### Step 1: Three lines

:::{prf:assumption} Each parameter follows a line
:label: xev-all-moving-a1
:enumerator: A1

$$
\begin{aligned}
y_t &\sim \text{GEV}(\mu_t, \sigma_t, \xi_t) \\
\mu_t &= \mu_0 + \mu_1 x_t \\
\log \sigma_t &= \eta_0 + \eta_1 x_t \\
\xi_t &= \xi_0 + \xi_1 x_t
\end{aligned}
$$

$x_t$ is the time in decades from the middle of the record. Given the law, the years are independent.
:::

Why the logarithm for the scale? A scale has to be positive, and a line isn't. With the logarithm it stays positive wherever the line goes. It also gives $\eta_1$ a meaning that you can say: $\eta_1 = 0.05$ is 5 % more spread every ten years. The function in between is called a *link*.

The shape may have any sign, so it gets no link. But that's a trap for later: nothing stops a line in the shape from walking off to 0.5 or −1.

What does each of them do to the extremes? Try it:

::::{figure}
:label: fig-xev-all-moving-dials

:::{anywidget} figures/all_moving.mjs
:css: figures/start.css

{
  "figure": "dials",
  "alt": "Two bell-shaped curves for the hottest day of the year, for the climates of 1950 and 2025, with upright lines at their 100-year levels. Three sliders change the trend in the location, the scale and the shape. With 0.5 degrees in ten years for the location alone, the curve and its level both move by 3.8 degrees. A growing scale makes the later curve wider and its level moves further than the typical year"
}
:::

Move one slider at a time, and compare the typical year with the 100-year level.
::::

- **Location:** the typical year and the 100-year level move by the same amount.
- **Scale:** the typical year hardly moves, and the 100-year level does.
- **Shape:** you see almost nothing in the curve, and still the level moves. That's the problem with it.

In code all three are one call. `assemble_nonstationary_gev_fields` builds the parameters for every year and every place:

```python
from pyrox_xtreme.primitives import assemble_nonstationary_gev_fields

# mu0, mu1, eta0, eta1, xi0, xi1: a value for each place, (S,). x: decades, (N,)
loc, scale, shape = assemble_nonstationary_gev_fields(mu0, mu1, eta0, xi0, x, log_sigma1=eta1, shape1=xi1)
# each of them is (N, S)
```

(xev-all-moving-step-2)=
### Step 2: How much may each one move?

Uses [Step 1](#xev-all-moving-step-1).

:::{prf:assumption} Trends of a sensible size
:label: xev-all-moving-a2
:enumerator: A2

Per ten years: $\mu_1 \sim \mathcal{N}(0, 1^2)$ °C, $\eta_1 \sim \mathcal{N}(0, 0.1^2)$ and $\xi_1 \sim \mathcal{N}(0, 0.05^2)$. The values in the middle of the record have the priors of [7.1](#xev-warming).
:::

As in [8.1](#xev-linear-trend-step-3), look at what that allows over the whole record, 7.5 decades:

| Trend | Prior, per ten years (one standard deviation) | Over 75 years, 90 % of the prior |
|---|--:|--:|
| location | ±1 °C | ±12 °C |
| scale | ±10 % | from a third of it to 3.4 times as much |
| shape | ±0.05 | ±0.62 |

These aren't tight. A shape that moves by 0.6 is the way from heat with a hard ceiling to rain with a heavy tail. If anything, I let the shape move too much.

(xev-all-moving-step-3)=
### Step 3: One cell

Uses [Step 1](#xev-all-moving-step-1) and [Step 2](#xev-all-moving-step-2).

:::{dropdown} Code: three lines in Madrid, with NumPyro

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import assemble_nonstationary_gev_fields, gev_return_level

jax.config.update("jax_enable_x64", True)

# the hottest day of each year from 1950 to 2025 in the cell of Madrid, °C (E-OBS 34.0e)
y = jnp.array([float(v) for v in """
37.7 39.0 36.6 35.1 36.3 34.6 35.7 38.3 38.4 38.5 36.6 35.9 37.1 35.4 36.1 38.8 39.7 38.6 37.7 37.3
36.8 36.9 35.9 37.6 38.5 38.5 38.8 35.0 39.3 37.7 37.8 39.0 38.9 36.6 38.6 38.4 38.2 40.0 39.0 39.0
38.7 39.9 38.5 40.6 39.3 41.2 38.1 37.9 38.4 38.6 38.1 38.2 37.8 40.2 39.4 39.8 39.3 38.9 38.7 38.5
37.8 39.2 40.9 38.2 38.2 40.6 39.8 40.8 41.0 41.1 40.3 42.2 42.0 40.5 40.8 41.0
""".split()])
decades = lambda year: (jnp.atleast_1d(year) - 1987.5) / 10
MOVES = {"location": ["mu1"], "+ scale": ["mu1", "eta1"], "+ shape": ["mu1", "eta1", "xi1"]}


def parameters(s, x):
    fields = assemble_nonstationary_gev_fields(
        s["mu0"][None], s["mu1"][None], s["eta0"][None], s["xi0"][None], x,
        log_sigma1=s["eta1"][None], shape1=s["xi1"][None],
    )
    return [field[:, 0] for field in fields]  # one place


def model(y, moves):
    s = {
        "mu0": numpyro.sample("mu0", dist.Normal(37.0, 8.0)),
        "eta0": jnp.log(numpyro.sample("scale0", dist.HalfNormal(5.0))),
        "xi0": numpyro.sample("xi0", dist.Normal(0.0, 0.2)),
    }
    for name, width in {"mu1": 1.0, "eta1": 0.1, "xi1": 0.05}.items():
        s[name] = numpyro.sample(name, dist.Normal(0.0, width)) if name in moves else jnp.zeros(())
        numpyro.deterministic(f"{name}_used", s[name])
    x = decades(jnp.arange(1950, 2026))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(*parameters(s, x)), obs=y)


begin = {"mu0": 38.5, "mu1": 0.0, "scale0": 1.5, "eta1": 0.0, "xi0": -0.1, "xi1": 0.0}
begin = {k: jnp.array(v) for k, v in begin.items()}
for name, moves in MOVES.items():
    kernel = NUTS(model, target_accept_prob=0.95, init_strategy=init_to_value(values=begin))
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y, moves)
    d = run.get_samples()
    s = {"mu0": d["mu0"], "eta0": jnp.log(d["scale0"]), "xi0": d["xi0"]}
    s |= {k: d[f"{k}_used"] for k in ("mu1", "eta1", "xi1")}
    for year in (2025, 2075):
        law = jax.vmap(lambda one: parameters(one, decades(year)))(s)
        low, middle, high = np.quantile(gev_return_level(100.0, *law), [0.05, 0.5, 0.95])
        print(f"{name}, 100-year level of {year}: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

::::{figure}
:label: fig-xev-all-moving-cell

:::{anywidget} figures/all_moving.mjs
:css: figures/start.css

{
  "figure": "cell",
  "alt": "Madrid's hottest day of each year from 1950 to 2025, with the typical year in blue and the 100-year level in orange, both with 90 percent bands and drawn on to 2075. With a line in the location only, the bands stay narrow. With a line in the scale the two bands come a little closer over time. With a line in the shape too, the orange band opens widely after 2025 and before 1960"
}
:::

Add one line after the other, and look at the orange band.
::::

| What moves | Scale, per ten years | Shape, per ten years | 100-year level, 2025 | 100-year level, 2075 |
|---|--:|--:|--:|--:|
| location | — | — | 43.2 °C (42.5 to 44.4) | 45.9 °C (44.8 to 47.5) |
| + scale | −4 % (−9 % to +1 %) | — | 42.8 °C (42.3 to 44.0) | 45.2 °C (44.2 to 46.8) |
| + shape | −4 % (−10 % to +2 %) | 0.00 (−0.06 to 0.05) | 42.8 °C (42.3 to 44.4) | 45.2 °C (44.2 to 48.5) |

The scale shrinks a bit, as in 7.1, but the range now has zero in it. (There it followed the globe, and here it follows the calendar.) Today's level hardly changes, 43.2 or 42.8 °C. And the shape? The record knows little about its trend: before the data it was ±0.08, and after them it's still ±0.05.

Then look at 2075. The shape of that year is anything from −0.74 to 0.20, so from a hard ceiling to a tail like that of the storms of València. **A line in the shape is harmless inside the record and wild outside of it.**

(xev-all-moving-step-4)=
### Step 4: All the cells, and luck

Uses [Step 3](#xev-all-moving-step-3).

One place can't settle it. But we have 997, so let's fit them all:

::::{figure}
:label: fig-xev-all-moving-map

:::{anywidget} figures/all_moving.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia in cells of 0.25 degrees. For the location nearly all of it is orange, around half a degree in ten years, with a few blue cells in the Pyrenees, on the coast of Portugal and in the north. For the scale it is a patchwork of pale blue and pale orange areas. For the shape too, and paler still"
}
:::

Switch between the three trends, and tap a cell.
::::

| Trend | Shows, going up | Shows, going down | Middle cell, per ten years | 90 % of the cells |
|---|--:|--:|--:|--:|
| location | 93 % | 0.3 % | +0.43 °C | 0.11 to 0.80 °C |
| scale | 6 % | 2 % | +1 % | −5 to +7 % |
| shape | 1.3 % | 0.4 % | +0.01 | −0.03 to 0.04 |

(Each trend comes from the smallest law that has it.)

I say that a trend *shows* if the posterior is at least 95 % sure of its sign. If nothing moved at all you'd still expect that in 10 % of the cells, 5 % on each side. With the prior pulling towards zero, a bit less. So 8 % for the scale isn't much of a discovery.

But "about 10 % by luck" is only the average. The cells aren't independent, since a hot summer covers half of Iberia. By luck you get either no cell or a whole region. How many are too many? We can find out with the data themselves. Take out the line of the location. Then shuffle the years, with *the same shuffle for all cells*. Now any trend in the scale is gone, and the pattern in space is still there. Fit again, and count. And that a hundred times:

::::{figure}
:label: fig-xev-all-moving-luck

:::{anywidget} figures/all_moving.mjs
:css: figures/start.css

{
  "figure": "luck",
  "alt": "A histogram of the share of cells that show a trend in the scale in 100 records with shuffled years. Most of them have between 2 and 10 percent, but some have 20 or 30. The real record has 8 percent and stands in the middle of them"
}
:::

The real record among the shuffled ones.
::::

(To save time I used one cell in five here, and fewer draws. So the numbers aren't exactly those of the table.)

The real record has a trend in the scale in 8 % of these cells. The shuffled ones have 8 % too, on average, and 35 of the 100 have at least as many as the real one. But look at how far they spread: eight of them reach 20 % or more. In one it's 36 %, a third of Iberia with a "significant" trend, out of nothing. For the shape it's the same story: 3.5 % of the cells in the real record, and 36 shuffled ones that have as many or more.

So we didn't find a change in the spread. And what about Madrid, where the scale seemed to shrink in 7.1? On the real map one cell in five looks clearer than Madrid does, up or down. That's nothing special.

This isn't only about extremes. Every map with little dots on it for "significant" has this problem, be it trends in sea surface temperature or in chlorophyll. **Don't count the dots. Ask how many dots luck would give you.**

(xev-all-moving-test)=
## Does it hold?

### Hidden years

I hid every eighth year in turn, and also all the years after 2000. The score is the sum of the log-probabilities of the hidden years, one at a time, and here it's the difference to the law where only the location moves:

| Law | Every eighth year, middle cell | Better in | After 2000, middle cell | Better in |
|---|--:|--:|--:|--:|
| stands still | −11.1 nats | 6 % of the cells | −10.2 nats | 12 % |
| location | 0 | | 0 | |
| + scale | −0.6 nats | 24 % | −0.4 nats | 36 % |
| + shape | −0.8 nats | 24 % | −0.6 nats | 35 % |

The line in the location is worth a lot. The other two lines cost about half a nat in most of the cells, so very little, and they don't bring anything.

### Would we see it if it were true?

"We didn't see a trend" can mean that there is none. Or that nobody could see it. So I made 300 records with Madrid's numbers and 76 years for each of four truths. The location always warms by 0.55 °C in ten years:

| The truth | A trend in the scale shows | A trend in the shape shows | Range holds the 100-year level: location | + scale | + shape |
|---|--:|--:|--:|--:|--:|
| only the location moves | 6 % | 3 % | 90 % | 93 % | 93 % |
| scale +5 % in ten years | 31 % | 3 % | 82 % | 93 % | 94 % |
| scale −5 % in ten years | 35 % | 3 % | 52 % | 93 % | 94 % |
| shape +0.04 in ten years | 12 % | 11 % | 64 % | 80 % | 93 % |

The range should hold the truth in 90 % of the records. (It's the 100-year level in the climate of the last year.)

Look at the first two columns. With 5 % in ten years the spread grows by 45 % over the record. That's a lot, and 76 years show it in only a third of the records. For the shape it's one in nine. So "no trend" on our map means "nothing that's *that* big, nearly everywhere", and not more.

And then the three columns on the right. If the scale does change and your law can't, the range holds the truth in 82 or even 52 % of the records. With a line in the scale it's 93 %. What do you pay for that when nothing changes? The range is 2.4 °C wide in place of 1.8, and the typical error is 0.40 °C in place of 0.34. That's cheap insurance, and I'd buy it if somebody builds something on my range. A line in the shape costs much more: 3.4 °C.

(xev-all-moving-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-all-moving-a1), a line in the location | the warming bends | the scale "moves", because the line misses the years at the ends | first get the location right: [8.2](#xev-splines), [8.3](#xev-gp-trend) or [7.1](#xev-warming) |
| [A1](#xev-all-moving-a1), a line in the scale | more stations came into the grid, so the cells got smoother or rougher | a trend in the scale that follows the borders of countries | look at the stations behind the cell |
| [A1](#xev-all-moving-a1), a line in the shape | you leave the record | levels from another planet | don't |
| [A2](#xev-all-moving-a2), sensible sizes | rain, or wind | the prior and the data fight | look at what it allows, as in [Step 2](#xev-all-moving-step-2) |

The first row is the one that catches people. A scale that grows is often a location that was modelled badly.

(xev-all-moving-which)=
## Which one to use

| You have | Let this move |
|---|---|
| one record of less than 100 years, and you want the trend | the location |
| the same record, and somebody relies on the range of a level | the scale too, even if it doesn't show |
| a reason why the spread should change (drier soils, less sea ice) | the scale too |
| hundreds of places that share the same change | the scale, with one trend for all of them |
| the shape | nothing. Keep it the same in all years |

If you remember one thing: **a trend in the location shows in one record, a trend in the scale needs a big change or many records, and a trend in the shape hardly ever shows. A trend that you can't see can still make your range wrong.**

Now we have laws with a date. What do you tell somebody who builds a bridge that will stand until 2075? That's the last page of this chapter, [8.5](#xev-moving-levels).

(xev-all-moving-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest day of year $t$ in one cell | $\mathbb{R}$ | °C |
| $x_t$ | decades from the middle of the record | $\mathbb{R}$ | ten years |
| $\mu_t$, $\sigma_t$, $\xi_t$ | location, scale and shape in year $t$ | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |
| $\mu_0$, $\mu_1$ | location in the middle, and its trend | $\mathbb{R}$ | °C, °C per ten years |
| $\eta_0$, $\eta_1$ | logarithm of the scale in the middle, and its trend | $\mathbb{R}$ | —, per ten years |
| $\xi_0$, $\xi_1$ | shape in the middle, and its trend | $\mathbb{R}$ | —, per ten years |
| $N$, $S$ | how many years, how many places | $\mathbb{N}$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-moving-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-moving-heat).

We acknowledge the E-OBS dataset from the EU-FP6 project UERRA (<https://uerra.eu>) and the Copernicus Climate Change Service, and the data providers in the ECA&D project (<https://www.ecad.eu>) [@cornes2018]. It's free for research and education that isn't commercial.
