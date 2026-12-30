---
title: "2.2 · Maxima in space: spatial and sliding blocks"
subtitle: "Extremes and events · getting the extremes out"
short_title: "2.2 Maxima in space"
description: "A map has a maximum in every cell and in every year. You can take the largest of a block of cells, or let a window slide. We do both with 76 years of heat in Iberia. A bigger block asks another question, its borders can move the answer by almost 4 °C, and 25 neighbours count as two places."
label: "xev-space-maxima"
date: "2026-12-29"
keywords: ["extreme values", "block maxima", "spatial maxima", "sliding blocks", "extremal coefficient", "spatial dependence", "return level", "GEV", "Iberia", "E-OBS", "temperature", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  E-OBS: daily maps of Europe, made from the readings of weather stations
---

+++ {"part": "abstract"}

In [2.1](#xev-block-maxima) we had one thermometer in Seville. Now we have a map: the highest temperature of every day since 1950, in 997 cells of Iberia. That's a maximum for every cell and every year, 75,772 of them. What do we do with so many? We can take the largest value of a block of cells, and we can let a block slide, over the map or through time. A bigger block answers another question, and its borders can move the answer by almost 4 °C. Neighbours are hot in the same years, so a block of 25 cells is worth about two places. But unlike the days of one heatwave, neighbours do teach us something: the error of the 100-year level falls by about a quarter, if we count them for what they're worth.

+++

(xev-space-maxima-problem)=
## The problem

You run the power grid of a region. When it's hot, everybody switches on the air conditioning, and it doesn't matter to you if the heat is in this town or in the next one. So the question isn't how hot it gets *at the airport*. It's how hot it gets *somewhere in your region*. If you've worked with satellite maps of sea surface temperature, you know the question from marine heatwaves: one pixel, or the whole reef?

And there's a second temptation. Each cell has 76 yearly maxima, which isn't a lot. The cell next to it has 76 more. **Can we use the neighbours as if they were more years?**

### Running example: 76 years of maps

The maps are E-OBS [@cornes2018]: weather stations all over Europe, put on a grid of 0.25°. A cell is about 28 km from south to north and 21 km from west to east. We take the mainland of Spain and Portugal from 1950 to 2025.

::::{figure}
:label: fig-xev-space-maxima-record

:::{anywidget} figures/space_maxima.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Above, dots from 1950 to 2025: the hottest cell of each day in grey, and the hottest day of each year in black, between 38 and 47 degrees. Below, a map of Iberia with the highest temperature of the chosen year in each cell. In 2003 the south-west is darkest, and a ring marks the hottest cell, in the south of Portugal, with 46.0 degrees"
}
:::

Above, the hottest cell of every day, and each year's maximum in black. Below, the map of one year. Point at a year to see its map.
::::

:::{aside}
**A cell isn't a thermometer.** A map between stations is smooth, so it cuts the peaks a bit. The airport of Seville is 0.3 °C hotter than its cell in an average year, and its 100-year level is 46.6 °C against 46.2 °C, for the same 75 years. So a cell is already a kind of block, one that averages.
:::

(xev-space-maxima-idea)=
## The idea

**ELI5: the tallest child.** You ask every class of a school for its tallest child. If you ask for the tallest of the whole school instead, you get a taller child, but you've asked something else. It also matters how the classes were made: put the tall child in the other class, and both answers change. And if you want to know how tall children get, asking five siblings isn't the same as asking five families.

Classes are blocks, and siblings are neighbouring cells.

:::{prf:algorithm} Maxima of a map
:label: xev-space-maxima-alg

**Input:** daily maps, and a place or a region.

1. Take the largest value of each year in each cell ([Step 1](#xev-space-maxima-step-1)).
2. If the question is about a region, take the largest value over the region ([Step 2](#xev-space-maxima-step-2)), and make its borders those of the question ([Step 3](#xev-space-maxima-step-3)).
3. Find out how many places the block is worth ([Step 4](#xev-space-maxima-step-4)).
4. If you use overlapping windows or neighbours as more data, give each value a vote, so that copies don't count twice ([Step 5](#xev-space-maxima-step-5)).

**Output:** one maximum a year for the region, or many with their votes.
:::

(xev-space-maxima-model)=
## Blocks and windows

(xev-space-maxima-step-1)=
### Step 1: A maximum for each cell and year

Let $x_{s,t}$ be the temperature in cell $s$ on day $t$, and $B_n$ the days of year $n$. In time it's what we did in [2.1](#xev-block-maxima-eq-max), once per cell:

$$
y_{s,n} = \max_{t \in B_n} x_{s,t}
$$ (xev-space-maxima-eq-time)

For a block $D$ of cells we take the largest again:

$$
y_{D,n} = \max_{s \in D} \, y_{s,n}
$$ (xev-space-maxima-eq-space)

You can also start with space: take the hottest cell of each day, and then the hottest day of the year. It gives the same numbers, since **the largest of the largest is the largest**. So do time first. It turns 27,759 maps into 76, and everything after that is cheap. With a mean and a maximum it's not like that! The hottest day of the region's mean isn't the mean of the cells' hottest days.

:::{dropdown} Code: from days to blocks

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.extraction import sliding_block_maxima, spatial_block_maxima, temporal_block_maxima
from pyrox_xtreme.primitives import gev_log_prob, gev_return_level

jax.config.update("jax_enable_x64", True)

# 900 MB, free for research and education: https://www.ecad.eu/download/ensembles/download.php
europe = xr.open_dataset("tx_ens_mean_0.25deg_reg_v34.0e.nc").tx
south = europe.sel(time=slice("1950", "2025"), latitude=slice(36.7, 38.1), longitude=slice(-6.6, -2.9)).load()

yearly = temporal_block_maxima(south, "YS")
blocks = spatial_block_maxima(yearly, {"latitude": 5, "longitude": 5}, keep_coords=True)
print(yearly.shape, "->", blocks.shape)
west = blocks.isel(latitude=0, longitude=0).sel(time="2021").squeeze()
print(f"{west.item():.1f} °C at {west.latitude_of_max.item():.2f} N, {west.longitude_of_max.item():.2f} E")
```

`keep_coords=True` also says where in the block the maximum was.
:::

(xev-space-maxima-step-2)=
### Step 2: How big is the block?

Take a block round a place and let it grow. Its maximum can only go up:

::::{figure}
:label: fig-xev-space-maxima-size

:::{anywidget} figures/space_maxima.mjs
:css: figures/start.css

{
  "figure": "size",
  "alt": "The 100-year level of the hottest day in a block, for blocks from 28 to 361 km round four places. Round Seville it hardly grows, from 46.2 to 47.1 degrees. Round Granada it climbs from 41.5 to 47.0 degrees and reaches Seville's line. Round Madrid it goes from 42.3 to 45.1, and round Bilbao from 41.7 to 42.6"
}
:::

The 100-year level of the hottest day in the block, with its 90 % range. Or press "The typical year", the level that every second year passes.
::::

| Block round | One cell | 5 × 5 cells | 13 × 13 cells |
|---|--:|--:|--:|
| Seville | 46.2 °C (45.5 to 47.6) | 46.4 °C (45.8 to 47.9) | 47.1 °C (46.4 to 48.5) |
| Granada | 41.5 °C (41.0 to 42.7) | 44.4 °C (43.7 to 45.9) | 47.0 °C (46.2 to 48.6) |
| Madrid | 42.3 °C (41.7 to 43.4) | 43.5 °C (43.0 to 44.6) | 45.1 °C (44.5 to 46.3) |
| Bilbao | 41.7 °C (40.5 to 44.2) | 41.6 °C (40.7 to 43.5) | 42.6 °C (42.0 to 43.9) |

Look at Granada. The city is next to the mountains, and the 100-year level of its cell is 41.5 °C. With the largest block it's 47.0 °C. Has Granada become hotter? No, the block has reached the valley of the Guadalquivir, and now it reports the valley. **The maximum of a block tells you about its hottest cell, and nothing about the others.** It's like the seasons in [2.1](#xev-block-maxima-step-2), where the summer decided the year.

For all of Iberia it's extreme: in 20 of the 76 years the hottest cell is the one of Seville. The other 56 years are spread over 38 cells.

So the size of the block isn't a setting that you tune. **It's part of the question.** If the grid of a region fails when any part of it gets too hot, the block is the region.

(xev-space-maxima-step-3)=
### Step 3: Where does the block start?

A year has a natural border: winter, when nothing happens. A map doesn't have one. If you cut it into blocks of 5 × 5 cells, there are 25 ways to lay the borders. Try them:

::::{figure}
:label: fig-xev-space-maxima-blocks

:::{anywidget} figures/space_maxima.mjs
:css: figures/start.css

{
  "figure": "blocks",
  "alt": "A map of Iberia in blocks of 5 by 5 cells, coloured by the level that the hottest day of the block passes in every second year. A square marks the block of Granada, with 38.8 degrees. When the borders move, the square takes in cells of the valley and its level jumps. With the sliding window each cell has a block of its own round it, and the map is smooth"
}
:::

The typical year of each block. Move the borders and watch the block of Granada. Then press "Sliding window".
::::

| The block of 5 × 5 cells that holds | Lowest | Highest |
|---|--:|--:|
| Seville | 42.2 °C | 42.4 °C |
| Granada | 38.1 °C | 41.9 °C |
| Madrid | 38.5 °C | 40.3 °C |
| Bilbao | 35.6 °C | 37.7 °C |

This is the typical year, for all 25 ways. In Granada the borders alone move it by 3.8 °C, more than the whole 90 % range of its 100-year level. If your region has real borders, use them. If you want a map, let the block **slide**: each cell gets a window with itself in the middle, so nobody has to choose where the borders are.

The price is that windows overlap. The windows of two neighbours share 20 of their 25 cells, and the hottest valley shows up in all the windows that touch it. The sliding map is nice to look at, but it has no more information than the blocks.

:::{dropdown} Code: borders that move, and a window that slides

```python
granada = dict(latitude=37.125, longitude=-3.625)
for first in (0, 3):  # leave out the first cells, and all borders move
    moved = spatial_block_maxima(yearly.isel(longitude=slice(first, None)), {"latitude": 5, "longitude": 5})
    print(f"borders from cell {first}: {moved.median('time').sel(granada, method='nearest').item():.1f} °C")

# one dimension after the other; `min_periods=1` keeps the windows at the coast
slid = sliding_block_maxima(yearly, 5, dim="latitude", center=True, min_periods=1)
slid = sliding_block_maxima(slid, 5, dim="longitude", center=True, min_periods=1)
print(f"sliding: {slid.median('time').sel(granada).item():.1f} °C")
```
:::

(xev-space-maxima-step-4)=
### Step 4: How many places is a block worth?

Until now we compared temperatures, and the valley always wins. Let's ask something else: when is a year extreme **for its own cell**? 36 °C is nothing in Seville and a lot on the north coast.

Take each cell's own level, the one it passes once in $T$ years. If cells had nothing to do with each other, it would happen somewhere almost all the time. If they were all copies, it'd happen once in $T$ years. The truth is in between, and one number says where:

:::{prf:assumption} One number for the dependence
:label: xev-space-maxima-a1
:enumerator: A1

$$
\begin{aligned}
& P\left( \text{no cell of } D \text{ passes its own level} \right) \\
& \quad = \left( 1 - \tfrac{1}{T} \right)^{\theta_D}
\end{aligned}
$$ (xev-space-maxima-eq-coefficient)

with the same $\theta_D$ for every $T$.
:::

$\theta_D$ is called the **extremal coefficient** [@schlather2003]. For independent cells it's the number of cells, and for copies it's 1. So you can read it as **how many independent places the block is worth**.

It's also easy to estimate. Let $F_s$ be the law of the yearly maxima in cell $s$, and

$$
e_{s,n} = -\log F_s\left( y_{s,n} \right)
$$ (xev-space-maxima-eq-rarity)

This number is small in an extreme year, and it follows the exponential law with mean 1, whatever the climate of the cell. With [A1](#xev-space-maxima-a1), the smallest one of a block is exponential too, with mean $1 / \theta_D$. So over $N$ years

:::{important} The extremal coefficient
$$
\hat\theta_D = \left[ \frac{1}{N} \sum_{n=1}^{N} \min_{s \in D} e_{s,n} \right]^{-1}
$$ (xev-space-maxima-eq-estimate)
:::

For $F_s$ we only need the ranks of the 76 years, so there's nothing to fit.

Start with two cells. Then $\theta$ is between 1 and 2, and $2 - \theta$ goes from 0 (never extreme in the same years) to 1 (always):

::::{figure}
:label: fig-xev-space-maxima-neighbours

:::{anywidget} figures/space_maxima.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "A map of Iberia coloured by how much each cell has its extreme years together with the cell of Seville. It's dark around Seville and in the south and pale at the coasts. Below, the same number against distance: it falls from 1 to 0.7 at 100 km and to about 0.5 at 300 km, and stays there"
}
:::

How far do extreme years reach? Choose a city, or tap the map.
::::

From Seville it's 0.70 at 100 km and 0.53 at 300 km, and then it hardly falls. A hot summer in Seville is often a hot summer in most of Iberia, and we'll see in a moment that the warming helps with that. The coasts are different, because the sea has its own opinion.

Now whole blocks. This is the mean over all blocks of that size that are on land:

| Block | Side, south to north | Cells | Worth, on average | From the lowest to the highest |
|---|--:|--:|--:|--:|
| 3 × 3 | 83 km | 9 | 1.5 places | 1.2 to 2.2 |
| 5 × 5 | 139 km | 25 | 2.0 places | 1.6 to 3.2 |
| 9 × 9 | 250 km | 81 | 3.0 places | 2.3 to 4.6 |
| 13 × 13 | 361 km | 169 | 4.2 places | 3.4 to 6.7 |
| all of Iberia | | 997 | 20 places | |

**25 cells are worth two places.** It's the heatwave of [2.1](#xev-block-maxima-step-3) again, now in space: many numbers, few events.

:::{aside}
**A limit of this estimate.** With 76 years it can't see more than about 150 places, even if all 997 cells were independent. For 20 places that's no problem.
:::

But 20 places is a lot more than one, and it has a consequence that surprises people. Choose a level that each cell passes once in 10 years, and count the years in which it happened *somewhere*:

::::{figure}
:label: fig-xev-space-maxima-somewhere

:::{anywidget} figures/space_maxima.mjs
:css: figures/start.css

{
  "figure": "somewhere",
  "alt": "Bars from 1950 to 2025 with the share of Iberia that passed its own 10-year level. Most years before 1978 have a tiny bar. There are peaks in 1995, 2003 and 2012, and every bar from 2021 on is above 40 per cent, with more than 70 in 2022 and 2023. Somewhere it happened in 66 of the 76 years"
}
:::

How much of Iberia passes its own level, year by year. Move the slider to rarer levels.
::::

| Each cell's own level | One cell passes it in | Somewhere in Iberia it's passed in | Worth |
|---|--:|--:|--:|
| once in 5 years | 20 % of the years | 96 % (92 to 100) | 14 places |
| once in 10 years | 10 % | 87 % (80 to 93) | 19 places |
| once in 20 years | 5 % | 72 % (63 to 80) | 25 places |
| once in 50 years | 2 % | 55 % (46 to 64) | 40 places |

**A once-in-50-years day comes to some corner of Iberia in every second year.** So when the news says "a once-in-50-years event", ask: once in 50 years *where*? If you watch enough places, rare things happen all the time.

Look at the last column too. [A1](#xev-space-maxima-a1) says it should be the same number in every row, and it grows from 14 to 40. The rarer the heat, the more local it is. So $\theta$ is a good summary for ordinary extremes, and for the very rare ones a block is worth more places than it says.

:::{dropdown} Code: how many places

```python
def places(y):
    """How many independent places a block is worth: y has a row for each year and a column for each cell."""
    ranks = y.argsort(0, kind="stable").argsort(0, kind="stable") + 0.5
    e = -np.log(ranks / len(y))
    return 1 / (e / e.mean(0)).min(1).mean()


seville = dict(latitude=slice(36.8, 37.9), longitude=slice(-6.4, -5.3))  # 5 x 5 cells
block = yearly.sel(seville).values.reshape(76, -1).astype(float)
print(f"{block.shape[1]} cells, worth {places(block):.2f} places")
```

The names of the Greek letters are a trap. $\theta$ is also the letter of the [extremal *index*](#xev-extremal-index), which does the same job for days: it says how much the extremes of a series clump in time.
:::

(xev-space-maxima-step-5)=
### Step 5: Slide the window through time

Uses [Step 4](#xev-space-maxima-step-4).

If blocks can slide over a map, they can slide through time. Instead of January to December, take *any* 365 days in a row:

::::{figure}
:label: fig-xev-space-maxima-windows

:::{anywidget} figures/space_maxima.mjs
:css: figures/start.css

{
  "figure": "windows",
  "alt": "The daily temperatures of the cell of Seville from 2012 to 2017, with a blue band of 365 days that slides. A line gives the maximum of each window. It has long flat steps, because the same hot day is the maximum of up to 365 windows"
}
:::

A window of a year over the cell of Seville. Move it, and watch how rarely the maximum changes.
::::

From 76 years we get 27,395 windows, and not 76. But their maxima come from only **203 different days**. One hot day can be the maximum of 365 windows. So give each window a vote of $v = 1/365$, and let the votes add up in the likelihood:

$$
\begin{aligned}
& \log p(\mathbf{y} \mid \mu, \sigma, \xi) \\
& \quad \approx \sum_i v_i \, \log p(y_i \mid \mu, \sigma, \xi)
\end{aligned}
$$ (xev-space-maxima-eq-votes)

The same trick works for neighbours. If a block of $|D|$ cells is worth $\theta_D$ places, each cell gets a vote of $v = \theta_D / |D|$. For our 25 cells round Seville, worth 1.85 places, that's 0.07.

:::{aside}
This isn't a real likelihood any more. It's a composite one: the shape is right, and the votes set how sure we are. That's why we test it below.
:::

For the neighbours we need one more assumption:

:::{prf:assumption} The cells of a block share one law
:label: xev-space-maxima-a2
:enumerator: A2

After each cell is moved to the same mean, the yearly maxima of all cells in the block have the same GEV.
:::

And here's the 100-year level of the cell of Seville:

| Data | Values | Votes | Once in 100 years | 90 % range |
|---|--:|--:|--:|--:|
| one value a year | 76 | 1 | 46.2 °C | 45.5 to 47.6 °C |
| all windows | 27,395 | 1 | 45.8 °C | 45.8 to 45.9 °C |
| all windows | 27,395 | 1/365 | 46.2 °C | 45.5 to 47.6 °C |
| 25 cells | 1,900 | 1 | 46.7 °C | 46.5 to 46.9 °C |
| 25 cells | 1,900 | 0.07 | 46.9 °C | 46.3 to 48.0 °C |

Rows two and four look like a miracle, and they're wrong. Two of these ranges don't even overlap! With votes, the windows give the same answer as one value a year, to the last digit. The 25 cells give a narrower range, but also a higher level. Which ones should we believe?

:::{dropdown} Code: a fit with votes

```python
def hottest(y, votes):
    location = numpyro.sample("location", dist.Normal(37.0, 8.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.factor("years", (votes * gev_log_prob(y, location, scale, shape)).sum())


def draw(y, votes):
    start = {"location": y.mean(), "scale": y.std(), "shape": 0.0}
    kernel = NUTS(hottest, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), jnp.asarray(y), jnp.asarray(votes))
    return run.get_samples()


cell = south.sel(latitude=37.375, longitude=-5.875)
own = temporal_block_maxima(cell, "YS").values.astype(float)
windows, copies = np.unique(sliding_block_maxima(cell, 365).dropna("time"), return_counts=True)
moved = (block - block.mean(0) + own.mean()).ravel()
for name, y, votes in [
    ("one a year", own, 1.0),
    ("windows", windows.astype(float), copies / 365),
    ("25 cells", moved, places(block) / 25),
]:
    s = draw(y, votes)
    low, middle, high = np.quantile(gev_return_level(100.0, s["location"], s["scale"], s["shape"]), [0.05, 0.5, 0.95])
    print(f"{name}: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```

The priors are those of [1.1](#xev-hottest-day-a3), with a wider one for the location, since a mountain isn't Seville.
:::

(xev-space-maxima-test)=
## Does it hold?

### Do the windows help?

We need a climate whose 100-year level we know. For time, we use the simulated Seville of [2.1](#xev-block-maxima-test), with its season and its heatwaves. And we make a second one without any season, where the hottest day can come in any month. From each one we draw 400 records of 72 years:

| Climate | Data | Width of the 90 % range | The truth is inside | Typical error |
|---|---|--:|--:|--:|
| with a season | one value a year | 2.3 °C | 90 % | 0.57 °C |
| | all windows, a full vote each | 0.1 °C | **5 %** | 0.53 °C |
| | all windows, 1/365 of a vote | 2.3 °C | 91 % | 0.56 °C |
| without | one value a year | 1.7 °C | 90 % | 0.44 °C |
| | all windows, a full vote each | 0.1 °C | **8 %** | 0.38 °C |
| | all windows, 1/365 of a vote | 1.7 °C | 92 % | 0.41 °C |

With a season, sliding gives nearly nothing: the error falls by 2 %. A window that starts in January and one that starts in March have the same summer in them. Without a season it falls by 7 %, because a year with two hot spells keeps only one, and a window that starts later finds the other. The theory says the same, for heavy tails and long series: sliding blocks are never worse, and often a bit better [@bucher2018].

If you look closely, full votes have the smallest error. That's probably because the median of a wide, lopsided range sits a bit too high, and a very narrow range has no such problem. But a range that holds the truth in 5 % of the cases is useless.

### Do the neighbours help?

For space we simulate the 25 cells round Seville, 400 times for 76 years. All cells have the same law, so [A2](#xev-space-maxima-a2) holds, and they're about as much alike as in the record. The number of places is estimated again from each simulated record, 2.0 on average:

| Data | Width of the 90 % range | The truth is inside | Typical error |
|---|--:|--:|--:|
| the cell alone | 2.5 °C | 91 % | 0.63 °C |
| 25 cells, a full vote each | 0.4 °C | **34 %** | 0.44 °C |
| 25 cells, worth about 2 places | 1.5 °C | 85 % | 0.46 °C |
| 25 cells, worth one place | 2.5 °C | 93 % | 0.55 °C |

This is a different story from the ten hottest days of [2.1](#xev-block-maxima-test). There, more days taught us nothing. **Here the error falls from 0.63 to 0.46 °C, a quarter less.** To get that from one cell, you'd need a record almost twice as long, and that's about what two places promise. The range is still a bit too narrow, 85 % and not 90 %, but it's honest enough to use.

### So why is the real answer higher?

Because the real cells don't share one law. In the simulation they do. In the record, the spread of the yearly maxima goes from 1.6 °C in the valley to 2.5 °C at the edge of the block, where the mountains of Ronda begin. Put them all in one GEV, and Seville gets some of the mountains' spread. So [A2](#xev-space-maxima-a2) fails, and 46.9 °C is a biased answer with a nice narrow range.

What we'd like is something in between: neighbours that are similar but not the same. That's a hierarchical model, and it's in [chapter 12](#xev-ch12).

### And the warming?

In the [figure above](#fig-xev-space-maxima-somewhere), the large bars are on the right. The yearly maximum rises by 0.43 °C per decade in the median cell (0.1 to 0.8 °C in 90 % of the cells). So all cells have their extreme years at the end of the record, and that makes them look more alike than the weather does. Take a straight line out of each cell first, and Iberia is worth 25 places, not 20.

The stations behind the maps also change over the years, so don't take that slope as exact. [Chapter 8](#xev-ch8) puts the trend in the model.

(xev-space-maxima-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| the block is the question | the block has a hot corner | the maximum comes from the same cell every year | smaller blocks, or each cell against its own level |
| the borders don't matter | nobody gave you any | the level jumps when they move | a sliding window |
| [A1](#xev-space-maxima-a1), one number for the dependence | the rarest events are more local | $\theta$ grows with $T$ | estimate it at the level you need, or [a model for dependent extremes](#xev-max-stable) |
| [A2](#xev-space-maxima-a2), one law in the block | mountains, coasts | spreads that differ from cell to cell | [a hierarchical model](#xev-ch12) |
| a value has one vote | windows or neighbours overlap | a range that's much too narrow | votes of $1/365$ or $\theta_D / \lvert D \rvert$ |

(xev-space-maxima-which)=
## Which one to use

| You want | Use |
|---|---|
| the heat somewhere in a region | the maximum over the region, one value a year |
| a map without borders | a window that slides over the map |
| how often something rare happens somewhere | $\theta$, or just count the years |
| a better answer for one place | its neighbours, with votes, if their spreads are alike |
| a better answer from the same series | sliding windows with votes, if there's no season. With one, don't bother |

If you remember one thing: **a neighbour is worth something, but not a whole new record.** Find out how much before you count it.

Next are [minima](#xev-minima): cold nights, and rivers that run low.

(xev-space-maxima-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_{s,t}$ | highest temperature in cell $s$ on day $t$ | $\mathbb{R}$ | °C |
| $B_n$ | the days of year $n$ | set | — |
| $D$, $\lvert D \rvert$ | a block of cells, and how many it has | set, integer | — |
| $y_{s,n}$, $y_{D,n}$ | largest value of year $n$ in a cell, or in a block | $\mathbb{R}$ | °C |
| $N$ | number of years | 76 | — |
| $F_s$ | probability that a year stays below a value in cell $s$ | $[0, 1]$ | — |
| $e_{s,n}$ | how ordinary year $n$ was in cell $s$: small means extreme | $\mathbb{R}_{\ge 0}$ | — |
| $\theta_D$ | extremal coefficient, the places a block is worth | 1 to $\lvert D \rvert$ | — |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $v_i$ | vote of a value | $[0, 1]$ | — |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, °C, — |

The **typical year** is the level that every second year passes. The **typical error** is the root of the mean squared error over the 400 records.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-space-maxima/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-space-maxima). We acknowledge the E-OBS dataset and the data providers in the [ECA&D project](https://www.ecad.eu). E-OBS is for research and education that isn't commercial.
