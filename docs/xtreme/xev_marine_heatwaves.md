---
title: "24.3 · Mediterranean marine heatwaves under warming"
subtitle: "Extremes and events · Capstones"
short_title: "24.3 Marine heatwaves"
description: "The Mediterranean had 11 days of marine heatwave a year around 1990 and 310 a year since 2022. But the number of heatwaves went down in the last years. We find out why with an experiment: the same weather in a warmer sea. Heatwaves first become more, then they grow together. Then we forecast 2004 to 2025 from the data until 2003, and see that a rate that simply grows with the warming fails."
label: "xev-marine-heatwaves"
date: "2026-12-31"
keywords: ["marine heatwave", "Mediterranean", "sea surface temperature", "OISST", "threshold", "spell", "duration", "Poisson process", "alternating renewal", "covariate", "shifting baseline", "forecast", "warming", "pyrox-xtreme"]
abbreviations:
  SST: sea surface temperature
---

+++ {"part": "abstract"}

A marine heatwave is a spell of at least five days on which the sea is warmer than on 90 % of the old days of the same date. Around 1990 the Mediterranean had 11 such days a year. In the last four years it had 310. So extremes get more common, that's no surprise. But look at how many heatwaves *began* in a year: 0.8, then 4.2, and lately 2.5. Fewer heatwaves in a warmer sea? We take the weather of 44 years and put it into a sea that is warmer and warmer. The number goes up until +0.7 °C, and then it falls, because the heatwaves grow together. The point process of [Part VIII](#xev-ch15), with a rate that follows the globe, doesn't know that. Told in 2003, it expects 369 heatwaves for the years until 2025. 74 came. The shifted weather expects 92.

+++

(xev-marine-heatwaves-problem)=
## The problem

On 17 June 2003 the Mediterranean was 2.5 °C too warm, and along the coasts of France and Italy corals and sponges died. People called it the event of a lifetime. In 2022 it was too warm from May to the end of the year, and in 2025 on 341 days.

We know how to count events that get more frequent. Take a rate, let it follow the globe, done ([15.3](#xev-covariate-poisson)). **What happens to heatwaves when the whole sea gets warmer? Would a rate with a covariate have seen it coming? And was 2022 the new 2003?**

### Running example: the surface of the Mediterranean

Our data are NOAA's daily maps of the sea surface temperature, OISST 2.1 [@huang2021], from 1982 to 2025 in 4,226 cells of 0.25°. For most of the page we use one number a day, the mean over the basin. From each day we take off the usual temperature of its date in the 30 years from 1982 to 2011.

::::{figure}
:label: fig-xev-marine-heatwaves-record

:::{anywidget} figures/marine_heatwaves.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Every day from 1982 to 2025 as a grey dot, the temperature of the Mediterranean away from usual, between minus 1.9 and plus 3.1 degrees. Days in a heatwave are orange: a few before 2000, most of them after 2015. The largest of each year is marked. A line for the globe's warming rises from minus 0.4 to plus 1.3"
}
:::

Point at a year. In orange are the days in a heatwave.
::::

(xev-marine-heatwaves-idea)=
## The idea

**ELI5: rocks at low tide.** When the tide starts to fall, single rocks come out of the water. The lower it gets, the more rocks you count. But at some point the sand between them falls dry, two rocks become one, and in the end there's one big beach. The number of rocks went up and then down. The dry area only went up.

Here the sea goes up and the line stays, but it's the same picture turned over. The line is a height, the days above it are the dry land, and a heatwave is a rock.

:::{prf:algorithm} Spells above a line, in a sea that warms
:label: xev-marine-heatwaves-alg

**Input:** a daily temperature, the warming of the globe.

1. Draw the line from the old years, and find the spells above it ([Step 1](#xev-marine-heatwaves-step-1)).
2. Split the sea into its warming and its weather ([Step 2](#xev-marine-heatwaves-step-2)).
3. Put the same weather into warmer seas, and count again ([Step 3](#xev-marine-heatwaves-step-3)).
4. Stop in 2003, tell the years after it, and compare with rivals ([Step 4](#xev-marine-heatwaves-step-4)).

**Output:** how many heatwaves and how many days, for any warming.
:::

(xev-marine-heatwaves-steps)=
## Step by step

(xev-marine-heatwaves-step-1)=
### Step 1: The line, and the spells above it

The definition is that of Hobday and others [@hobday2016]:

- **The line** of a date is the height that 90 % of the days near that date stayed below in the baseline years. Near means 5 days before to 5 after, and it's smoothed over a month.
- **A heatwave** is at least five days in a row above the line. If two are no more than two days apart, they're one.

In our words from [Chapter 3](#xev-ch3), it's a threshold that knows the season, and a way to decluster.

::::{figure}
:label: fig-xev-marine-heatwaves-season

:::{anywidget} figures/marine_heatwaves.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "The year 2022: the temperature away from usual against the line of the dates, which lies between 0.4 and 1.1 degrees. From late May to the end of the year the sea stays above it, shaded as one heatwave. A second view takes the warming out, and only short pieces stay shaded"
}
:::

Try 2003 and 2022, with the warming and without.
::::

| Years | heatwaves that began, a year | days in one, a year |
|---|--:|--:|
| 1982–1986 | 0.2 | 1 |
| 1987–1991 | 0.8 | 11 |
| 1992–1996 | 0.4 | 11 |
| 1997–2001 | 2.6 | 36 |
| 2002–2006 | 1.8 | 42 |
| 2007–2011 | 4.0 | 47 |
| 2012–2016 | 4.2 | 176 |
| 2017–2021 | 3.8 | 221 |
| 2022–2025 | 2.5 | 310 |

The days only go up. The number goes up and comes down again. The longest heatwave began on 24 May 2022 and took 316 days.

(xev-marine-heatwaves-step-2)=
### Step 2: Warming and weather

Uses [Step 1](#xev-marine-heatwaves-step-1).

The yearly mean of the sea follows the globe on a straight line. For each degree of the globe the Mediterranean warms by 1.8 °C. What's left over, day by day, we call the weather:

:::{prf:assumption} The sea is its warming plus its weather
:label: xev-marine-heatwaves-a1
:enumerator: A1

$$
a_t = \underbrace{\beta_0 + \beta_1 x_t}_{\text{warming}} + w_t
$$

where the warming moves all days of a year alike, and the weather $w_t$ doesn't change its habits: not how strong it swings, and not how long.
:::

If you've worked with altimetry, you do this all the time. It's the sea level rise and the eddies. You'd never say that there are more eddies today because more pixels are above last century's mean.

Now we can ask who made the two famous summers:

| | days in a heatwave | without the warming | peak | without the warming |
|---|--:|--:|--:|--:|
| 2003 | 120 | 101, the most of all 44 years | +2.5 °C | +2.3 °C |
| 2022 | 273 | 58, only number 8 | +2.1 °C | +1.1 °C |

**2003 was weather, and 2022 was mostly warming.** In the sea of the baseline years 2003 would still have been the worst year of the record, and 2022 a normal bad one.

(xev-marine-heatwaves-step-3)=
### Step 3: The same weather in a warmer sea

Uses [Step 2](#xev-marine-heatwaves-step-2).

With the two apart, we can do what nobody can do with the real sea. Keep the weather of 44 years, day by day, add a constant $\Delta$ to all of it, and count again.

::::{figure}
:label: fig-xev-marine-heatwaves-warmer

:::{anywidget} figures/marine_heatwaves.mjs
:css: figures/start.css

{
  "figure": "warmer",
  "alt": "A slider warms the sea from 0 to 3 degrees. Rows of days fill up with orange. The number of heatwaves a year goes from 1.4 at 0 to 5.9 at 0.7 degrees and back to 0.4 at 2 degrees. The days a year go from 24 to 181 and 360"
}
:::

Warm the sea slowly, and watch the pieces grow together.
::::

At first each degree brings more heatwaves: 1.4 a year in the old sea, 5.9 at +0.7 °C (the top lies between 0.7 and 0.9 °C). Then it falls. At +1.3 °C, about where the sea is now, it's 2.7 a year, and they cover 323 days. At +2 °C not even one year in two has a new one, since the last one never ended.

Why at 0.7 °C? The line lies about 0.7 °C above the old mean (0.4 in winter, 1.1 in early summer). When the sea has warmed by just that much, its *usual* state lies on the line, and it crosses it as often as it can. After that a heatwave is the normal state, and what gets counted are the breaks in it.

:::{prf:remark}
:label: xev-marine-heatwaves-rem

A line that stays fixed measures the warming, once the warming is larger than the distance to the line. It doesn't measure extremes any more.
:::

That isn't an argument against the fixed line. A coral doesn't care whether we call it an extreme or the new normal. But the *number* of heatwaves is a bad headline.

(xev-marine-heatwaves-step-4)=
### Step 4: Told in 2003

Uses [Step 3](#xev-marine-heatwaves-step-3), and [18.4](#xev-event-skill) for how to be fair.

Now a real test. We go back to the end of 2003 and keep the 22 years of weather until then, and a slope of 2.0 °C per degree of the globe (give or take 0.5), fitted to those years. Two things we take from later. The globe is as it came, since that isn't what we're testing. And the usual temperatures and the line are those of the definition, from 1982 to 2011, so they know eight of the years that we forecast. For each year after it we shift the 22 old years to where the line puts the sea, and count.

::::{figure}
:label: fig-xev-marine-heatwaves-forecast

:::{anywidget} figures/marine_heatwaves.mjs
:css: figures/start.css

{
  "figure": "forecast",
  "alt": "Days in a heatwave for each year. Dots: a few tens until 2010, then a rise to over 300. Band: the forecast made with the data until 2003, rising from about 70 days in 2004 to over 300 with a wide range. All but one of the 22 dots lie inside. A second view shows the number of heatwaves"
}
:::

Look at both views.
::::

| for 2004 to 2025 | heatwaves | days in one |
|---|--:|--:|
| **came** | **74** | **3,528** |
| the old weather, shifted | 92 (71 to 112) | 4,277 (2,114 to 5,770) |
| nothing changes | 25 | 433 |
| a Poisson rate that follows the globe | 369 (87 to 1,759) | — |
| two rates, one to begin and one to end | 129 (60 to 266) | 4,057 (1,999 to 5,518) |

Look at the fourth row. That's the recipe of [15.3](#xev-covariate-poisson), $\lambda = \exp(\alpha + \beta x)$, and it's off by a factor of five. It had learned that a warmer globe brings more events, and it has no way to know that a sea that's already in a heatwave can't start one.

The last row can be told. Let a heatwave begin only on a free day:

:::{prf:assumption} Two rates that take turns
:label: xev-marine-heatwaves-a2
:enumerator: A2

$$
\begin{aligned}
\text{free} \to \text{heatwave:} \quad & \lambda(x) = e^{\alpha + \beta x} \\
\text{heatwave} \to \text{free:} \quad & \nu(x) = e^{-(\gamma + \delta x)}
\end{aligned}
$$
:::

In the long run that gives $1 / (1/\lambda + 1/\nu)$ starts a day. This formula has a top all by itself, where a free spell gets about as short as a heatwave. It's the on-off source of [20.2](#xev-on-off), and it brings the forecast from 369 down to 129. On the number the shifted weather is still closer (92 against 129). On the days the two rates are a bit closer, and both say too much, by a fifth or more. In both columns 21 of 22 years lie within its 90 % range, where about 20 should.

:::{dropdown} Code: heatwaves in one cell, in a sea that is warmer and warmer

```python
import icechunk
import numpy as np
import xarray as xr

# the sea surface south of Mallorca, every six hours from 1975, in an open copy of ERA5
storage = icechunk.s3_storage(bucket="earthmover-icechunk-era5", prefix="era5_surface_aws", region="us-east-1", anonymous=True)
store = icechunk.Repository.open(storage).readonly_session("main").store
era5 = xr.open_zarr(store, group="temporal", consolidated=False)["sst"]
sea = era5.sel(latitude=39.0, longitude=3.0).load().resample(time="1D").mean() - 273.15
sea = sea.sel(time=slice("1982", "2024")).dropna("time")
year, date = sea.time.dt.year.values, np.minimum(sea.time.dt.dayofyear.values, 365) - 1
sea = sea.values

# the usual temperature of each date, and the line that 90 % of the old days stay below
old = (year >= 1982) & (year <= 2011)
usual, line = np.empty(365), np.empty(365)
for d in range(365):
    away = np.abs(date - d)
    near = sea[old & (np.minimum(away, 365 - away) <= 5)]
    usual[d], line[d] = near.mean(), np.quantile(near, 0.9)
smooth = lambda a: np.convolve(np.r_[a[-15:], a, a[:15]], np.ones(31) / 31, "valid")
usual, line = smooth(usual), smooth(line)


def heatwaves(temperature):
    """At least five days in a row above the line; two that are at most two days apart are one."""
    turn = np.diff(np.r_[0, (temperature > line[date]).astype(int), 0])
    first, after = np.flatnonzero(turn == 1), np.flatnonzero(turn == -1)
    long = after - first >= 5
    first, after = first[long], after[long]
    new = np.r_[True, first[1:] - after[:-1] > 2]
    return first[new], after[np.r_[new[1:], True]]


years = np.unique(year)
begin, end = heatwaves(sea)
for a in range(1985, 2025, 10):
    some = (year[begin] >= a) & (year[begin] < a + 10)
    print(f"{a} to {min(a + 9, 2024)}: {some.sum() / min(10, 2025 - a):.1f} heatwaves a year, longest {(end - begin)[some].max()} days")

# take the slow warming out, then put the same weather into warmer and warmer seas
mean = np.array([(sea - usual[date])[year == y].mean() for y in years])
trend = np.polynomial.Polynomial.fit(years, mean, 1)
weather = sea - trend(year)
for warmer in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
    begin, end = heatwaves(weather + warmer)
    print(f"+{warmer} °C: {len(begin) / len(years):.1f} heatwaves a year, {(end - begin).sum() / len(years):.0f} days")
```

This is one point south of Mallorca, from ERA5 this time, and with a straight line over the years as its warming. The rocks at low tide are there as well: 1.8 heatwaves a year in the old sea, 6.0 at +1 °C, 2.2 at +2 °C.
:::

(xev-marine-heatwaves-map)=
## Everywhere at once

::::{figure}
:label: fig-xev-marine-heatwaves-maps

:::{anywidget} figures/marine_heatwaves.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Map of the Mediterranean, days of a year in a heatwave from 2016 to 2025. Most cells have 100 to 220, the most in the Levantine Basin and in the Gulf of Lion's south, the fewest in the Alboran Sea in the west. The same weather without the warming gives about 30 almost everywhere, like the years 1982 to 2011"
}
:::

Switch the warming off.
::::

A single cell in the last ten years had 158 days a year in a heatwave. Take the warming out, and it's 29, not far from the 23 of the old years. So the pattern on the map is mostly one of slopes, from 1.4 to 2.2 °C per degree of the globe over 90 % of the sea. (A cell has fewer days than the basin's mean has. Its weather swings more, so it needs more warming to stay above.)

(xev-marine-heatwaves-ahead)=
## What comes

| globe | sea, above 1982–2011 | heatwaves a year | days a year |
|---|--:|--:|--:|
| 1.28 °C, as in 2025 | +1.3 °C | 2.7 (2.4 to 3.1) | 323 (314 to 330) |
| 1.5 °C | +1.7 °C | 1.1 (0.8 to 1.4) | 352 (347 to 356) |
| 2.0 °C | +2.6 °C | 0.1 (0.0 to 0.2) | 365 |

The ranges come from drawing the 44 years of weather again. They don't hold how unsure the slope is, so the true ones are wider. At 2 °C the word has lost its meaning. If you want to talk about extremes then, you need a line that moves with the sea.

(xev-marine-heatwaves-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-marine-heatwaves-a1), all dates warm alike | summers warm faster than winters. They do: about twice as fast in July as in March | too few heatwaves told in summer, too many in winter | a slope for each season |
| [A1](#xev-marine-heatwaves-a1), the weather keeps its habits | a warmer top layer is thinner and swings more | peaks that rise faster than the mean | let the swing change, too |
| a straight line in the globe | cleaner air since the 1980s warms the sea as well [@nabat2014] | a slope that is too steep for what comes | another covariate |
| the satellites are the same in all years | a new sensor | a jump in one year | a look at moored buoys |

The third one is real. The air over Europe became cleaner in just these decades, and in a climate model that explains 23 % of the warming over Europe from 1980 to 2012 [@nabat2014]. Our slope can't tell that from the greenhouse gases.

(xev-marine-heatwaves-which)=
## Which one to use

| Your question | Take |
|---|---|
| what does a coral have to bear? | days above a fixed line, or degrees above it added up |
| is this summer unusual for *today's* sea? | a line that moves with the warming |
| how many heatwaves in 2040? | the old weather, shifted. Not a rate |
| was this one the weather or the warming? | take the warming out, and see what's left |
| events that can't overlap or grow together, like [storms](#xev-winter-storms) | a rate with a covariate is fine |

Whether the line should move is an old debate in this field, and both sides are right about their own question [@oliver2021; @fernandezalvarez2025].

If you remember one thing: **when the usual reaches the line, count the days and not the events.**

Next: [24.4](#xev-winter-storms), where a rate with a covariate is just the right thing.

(xev-marine-heatwaves-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $a_t$ | the sea on day $t$, away from the usual of its date | $\mathbb{R}$ | °C |
| $x_t$ | the globe above 1850 to 1900 in the year of day $t$ | $\mathbb{R}$ | °C |
| $\beta_0$, $\beta_1$ | the line from the globe to the sea | $\mathbb{R}$ | °C, — |
| $w_t$ | the weather | $\mathbb{R}$ | °C |
| $\Delta$ | how much warmer we make the sea | $\mathbb{R}_{\ge 0}$ | °C |
| $\lambda$, $\nu$ | rate to begin on a free day, and to end | $\mathbb{R}_{>0}$ | 1/day |
| $\alpha$, $\beta$, $\gamma$, $\delta$ | how the two follow the globe | $\mathbb{R}$ | mixed |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seven-cases/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seven-cases). The sea is NOAA's OISST 2.1, and the globe NOAAGlobalTemp 6.1 [@vose2021]. All ranges are 90 % ranges.
