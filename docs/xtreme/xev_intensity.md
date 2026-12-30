---
title: "9.2 · How much more intense? The change in return level"
subtitle: "Extremes and events · attribution and records"
short_title: "9.2 The change in intensity"
description: "The warming made the hottest day of Madrid's record more than 100 times as likely, or an infinite number of times. That's a strange way to measure something, so we turn the question round: how much cooler would an equally rare day have been without the warming? About 4 °C if only the location of the law moves, and 2.5 °C if its scale moves too, with an upper end this time. Then we try the same on rain, where the maps of Iberia say that the wettest days got a lot wetter, and 40 rain gauges say no such thing."
label: "xev-intensity"
date: "2026-12-30"
keywords: ["extreme values", "attribution", "extreme event attribution", "change in intensity", "return level", "quantile mapping", "counterfactual", "non-stationary GEV", "Clausius-Clapeyron", "heatwave", "extreme rain", "inhomogeneity", "station network", "E-OBS", "AEMET", "Madrid", "Iberia", "NumPyro", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GMST: global mean surface temperature
  E-OBS: daily maps of Europe, made from the readings of weather stations
  AEMET: Agencia Estatal de Meteorología, Spain's weather service
  PR: probability ratio
  NAO: North Atlantic Oscillation
---

+++ {"part": "abstract"}

In [9.1](#xev-probability-ratio) we asked how much more likely the warming made the hottest day of Madrid's record, and the answer had no upper limit. Here we ask about the same day in degrees. We look for the day that would have been *just as rare* in a climate without the warming. It has 38.3 °C and not 42.2, so the warming made this day about 4 °C hotter (3.1 to 4.8). That's a number with two ends, and it asks nothing of the ceiling of the law. We'll see why, and where it still depends on a choice. Then we do rain, in percent. The maps say that the wettest day of the year got a lot wetter in most of Iberia. 40 rain gauges say it didn't, and the map disagrees with them even in the cells right next to them. Most likely it's the map that drifts, and we'll see how to find out.

+++

(xev-intensity-problem)=
## The problem

"The warming made this day more than 100 times as likely." Fine. But what do you do with it? You can't design a hospital with a factor of 100. It doesn't tell you whether the day would have been a bit cooler or a lot. And if you compare two cities by it, you compare [how well each one knows its ceiling](#xev-probability-ratio-map), not how much each one warmed.

So let's turn it round. **How hot would this day have been without the warming?**

That has the same trouble as before. Nobody can say what 14 August 2021 would have been in another climate. Without the warming that week would have had other weather. So again we change it into a question with an answer: **how hot is the day that's just as rare in the other climate?**

### Running example: Madrid's hottest day, and Iberia's wettest ones

It's the event of [9.1](#xev-probability-ratio): 42.2 °C in the cell of Madrid on 14 August 2021, the hottest day in the E-OBS maps from 1950 to 2025 [@cornes2018]. The globe [@vose2021] was 1.11 °C warmer than in 1850 to 1900. The law is the same one too, a GEV whose location follows the globe:

$$
\begin{aligned}
y_t &\sim \mathrm{GEV}(\mu(x_t), \sigma, \xi) \\
\mu(x) &= \beta_0 + \beta_1 \, x
\end{aligned}
$$ (xev-intensity-eq-model)

For the second half we take the wettest day of each year, from the maps and from AEMET's stations with at least 65 whole years since 1950. (For rain a year is whole if no month is missing, for heat if June to September are there.) There are 40 of those with rain, and 41 with heat. All ranges are 90 % ranges.

(xev-intensity-idea)=
## The idea

**ELI5: the same place in another race.** A runner comes 9th out of 100 in a flat marathon, in 3 hours. How fast is 3 hours, really? You could ask what place it would have got in the mountain race. Maybe the first, by far, and then all you learn is "very fast". Or you ask for the *time* of the 9th in the mountain race. Say it's 3 hours 40. Then the mountain costs 40 minutes at that place. That's something you can work with.

9.1 keeps the height and compares the ranks. Here we keep the rank and compare the heights. If you've ever corrected a climate model with observations you know this trick: it's *quantile mapping*, with one climate in the place of the model and the other one in the place of the observations.

::::{figure}
:label: fig-xev-intensity-gap

:::{anywidget} figures/intensity.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "Two rising curves of the hottest day of the year in Madrid against how many years pass between two of them, on a logarithmic axis. The orange one is the climate of 2021, the blue one without the warming lies 4 degrees below. From the event, 42.2 degrees once in 9 years, a purple line goes down 4 degrees to the blue curve, and a green line goes right and never meets it"
}
:::

One event and its two gaps. Purple, straight down, is the topic of this page. Green, to the right, was 9.1. (The curves use the median of each number.)
::::

Here's the whole chapter in one figure. The curves are nearly flat on the right, because this law has a ceiling. So a step to the side can be endless, while the step down stays about 4 °C.

:::{prf:algorithm} The change in intensity
:label: xev-intensity-alg

**Input:** the maximum of each year, the warming of the globe, and an event of height $z$ in the climate $x_1$.

1. Fit one law to all years, as in [9.1](#xev-probability-ratio-step-1).
2. Find the equally rare event of the other climate ([Step 1](#xev-intensity-step-1)).
3. Subtract, or divide for rain, for each draw of the posterior ([Step 2](#xev-intensity-step-2)).
4. Try a second law ([Step 3](#xev-intensity-step-3)).

**Output:** "… °C hotter", or "… % wetter", with its range.
:::

(xev-intensity-model)=
## From a law to degrees

(xev-intensity-step-1)=
### Step 1: An equally rare day

Let $F_x$ be the distribution function of the hottest day in the climate $x$. The event has the rank $F_{x_1}(z)$. Look up the same rank in the other climate, $x_0$:

$$
z_0 = F_{x_0}^{-1}\left( F_{x_1}(z) \right)
$$ (xev-intensity-eq-map)

:::{prf:assumption} Same rank, same event
:label: xev-intensity-a1
:enumerator: A1

The day that takes the place of the event in the other climate is the one that's equally rare there.
:::

That's a choice and not a fact of nature. I think it's a good one: if you're the city's doctor, a day that comes once in 9 years is what you prepare for, in any climate.

The formula looks like we need the tail, the ceiling and the million-year trouble of 9.1 again. We don't. For a GEV the rank only depends on $(z - \mu)/\sigma$ and on $\xi$. If $\xi$ is the same in both climates, then the same rank means the same $(z - \mu) / \sigma$, so

$$
\begin{aligned}
\frac{z_0 - \mu(x_0)}{\sigma(x_0)} &= \frac{z - \mu(x_1)}{\sigma(x_1)} \\
z_0 &= \mu(x_0) + \frac{\sigma(x_0)}{\sigma(x_1)} \left( z - \mu(x_1) \right)
\end{aligned}
$$ (xev-intensity-eq-line)

**The shape has dropped out.** The number that 76 years [can't tell you](#xev-weibull) isn't in there. It's a straight line in $z$. (One detail: a $z$ above the ceiling of its own climate has no rank any more. There the line simply goes on, and that's an extrapolation and not an equally rare day.)

(xev-intensity-step-2)=
### Step 2: Subtract

With a location that moves and a scale that doesn't, it gets even simpler:

$$
\Delta = z - z_0 = \beta_1 \, (x_1 - x_0)
$$ (xev-intensity-eq-change)

The event isn't in it any more. Every day of the year's top moved up by the same amount. (That's the slope of [7.1](#xev-warming-step-3) times the warming. You could have done this one in your head.)

| | How likely, as [before](#xev-probability-ratio-step-3) | Without the warming | Hotter by |
|---|--:|--:|--:|
| 38 °C or more | at least 4 times | 34.0 °C (33.2 to 34.9) | 4.0 °C (3.1 to 4.8) |
| 40 °C or more | at least 28 times | 36.0 °C (35.2 to 36.9) | 4.0 °C (3.1 to 4.8) |
| **the event, 42.2 °C** | at least 150 times | **38.3 °C (37.4 to 39.1)** | **4.0 °C (3.1 to 4.8)** |

So here's a sentence for the journalist: *"An equally rare day would have had about 38 °C without the warming. This one was about 4 °C hotter."* No infinity, and no "at least".

Note that it's 4 °C for a globe that warmed by 1.1. Land warms faster than the ocean, summers in Iberia dry out, and a dry soil doesn't cool the air above it.

:::{dropdown} Code: the equally rare day

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import nonstationary_return_level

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
middle = x.mean()


def model(y, scale_moves):
    at_middle = numpyro.sample("at_middle", dist.Normal(37.0, 8.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    stretch = numpyro.sample("stretch", dist.Normal(0.0, 0.5)) if scale_moves else 0.0
    location = at_middle + slope * (x - middle)
    law = GeneralizedExtremeValueDistribution(location, scale * jnp.exp(stretch * (x - middle)), shape)
    numpyro.sample("tops", law, obs=y)


def ends(v):
    return np.quantile(np.asarray(v), [0.5, 0.05, 0.95]).round(1)


event, now = 42.2, 1.11  # °C, and the warming of the globe in 2021
for scale_moves in (False, True):
    values = {"at_middle": 38.0, "slope": 0.0, "scale": 1.7, "shape": 0.0} | ({"stretch": 0.0} if scale_moves else {})
    run = MCMC(NUTS(model, init_strategy=init_to_value(values=values)), num_warmup=1000, num_samples=2000,
               num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y, scale_moves)
    s = run.get_samples()

    def law(warming):
        """Location, scale and shape in a climate, for each draw."""
        return (s["at_middle"] + s["slope"] * (warming - middle),
                s["scale"] * jnp.exp(s.get("stretch", 0.0) * (warming - middle)), s["shape"])

    (m1, s1, _), (m0, s0, _) = law(now), law(0.0)
    before = m0 + s0 / s1 * (event - m1)  # equally rare in the climate without the warming
    print("the scale moves too" if scale_moves else "only the location moves")
    print("   without the warming", ends(before), "°C, so hotter by", ends(event - before))
    # the same from two return levels, for a day that comes once in so many years
    for years in (2, 10, 100):
        change = nonstationary_return_level(float(years), *law(now)) - nonstationary_return_level(float(years), *law(0.0))
        print(f"   once in {years} years: {ends(change)}")
```
:::

(xev-intensity-step-3)=
### Step 3: Try a second law

In 9.1 it cost us nearly everything to let the scale move too: "at least 150 times" became "at least 2". What does it do here?

| The fit | Times as likely, at least | Hotter by |
|---|--:|--:|
| all years | 150 | 4.0 °C (3.1 to 4.8) |
| without the event itself | 160 | 3.8 °C (3.0 to 4.7) |
| only the years until 2021 | 120 | 3.9 °C (2.9 to 4.9) |
| **the scale moves too** | **2** | **2.5 °C (0.6 to 3.9)** |

It moves, from 4.0 to 2.5, and the range gets wide. But it's still the same kind of answer: "a few degrees". Why does it get smaller? In that fit the hot years of today are closer together than they used to be. A normal year warmed as before, a rare hot one less, and a cool one more: for a year with only 38 °C it's 6.3 °C (4.4 to 8.8).

::::{figure}
:label: fig-xev-intensity-rarity

:::{anywidget} figures/intensity.mjs
:css: figures/start.css

{
  "figure": "rarity",
  "alt": "How much hotter the warming made a day, against how rare the day is. With a location that moves it is a flat line at 4 degrees with a band from 3.1 to 4.8. If the scale moves too it falls from 4.6 degrees for the commonest years over 3.9 at once in two years to 1.6 at once in 1,000 years, and its band widens until it holds zero"
}
:::

The change for common and for rare days, with two laws.
::::

Look at the days that come every second year, where both laws agree. Such a day got 4.0 °C hotter with one law (3.1 to 4.8), and 3.9 with the other (3.3 to 4.6). **That's the most solid number on this page**, because 76 years hold a lot of such days. At once in 100 years they say 4.0 and 2.1, and at once in 1,000 years the second one isn't sure of anything any more (−1.1 to 3.3).

:::{important} Results · what a change in degrees can and can't do
It doesn't need the shape, so it never becomes infinite, and what you do with the event hardly matters. It does need to know how the *scale* moved, and for rare days 76 years don't tell you that well.
:::

### And in a warmer world?

Nothing in {eq}`xev-intensity-eq-line` says that $x_0$ must lie in the past. The day that's as rare as the one of 2021:

| The globe | Only the location moves | The scale moves too |
|---|--:|--:|
| without the warming | 38.3 °C (37.4 to 39.1) | 39.7 °C (38.3 to 41.6) |
| 2021, at 1.11 °C | **42.2 °C** | **42.2 °C** |
| at 1.5 °C | 43.6 °C (43.3 to 43.9) | 43.4 °C (43.0 to 43.7) |
| at 2 °C | 45.4 °C (44.7 to 46.1) | 44.9 °C (44.2 to 45.6) |
| at 3 °C | 49.0 °C (47.6 to 50.4) | 48.2 °C (46.9 to 49.6) |

Don't trust the last line too much. The record ends at 1.28 °C, and 3 °C is a straight line drawn far out of it.

(xev-intensity-rain)=
## Rain: in percent

A warm air can hold more water, about 7 % more for each degree (that's the *Clausius-Clapeyron* relation). So for rain we don't expect "10 mm more" everywhere, but "so many percent more". Then the law should stretch as a whole:

$$
\begin{aligned}
\mu(x) &= \mu_0 \, e^{\alpha x} \, , \quad \sigma(x) = \sigma_0 \, e^{\alpha x} \\
z_0 &= z \, e^{-\alpha (x_1 - x_0)}
\end{aligned}
$$ (xev-intensity-eq-rain)

:::{prf:assumption} Rain scales as a whole
:label: xev-intensity-a2
:enumerator: A2

The warming makes the wettest day of each year larger or smaller by the same factor, whether it was a modest or a terrible one.
:::

It's {eq}`xev-intensity-eq-line` again, and now each event changes by the same *percentage*. The 7 % are a guide for the globe, and it fits there: at the rain gauges of the world the wettest day of the year grew by 6.6 % (5.1 to 8.2) for each degree of the globe [@sun2021]. For one region there's no such rule. There the rain also depends on whether the storms still come by.

### One rain gauge knows next to nothing

València knows about rain. Take a day with 150 mm at its station, which in today's climate comes once in 15 years (6 to 43). What did the warming do to it?

- **How much wetter:** −7 % (−37 to +37).
- **How much more likely:** 0.8 times (0.2 to 2.7).

That's no answer. If somebody attributes a flood to the warming from one rain gauge, this is about how much they know. The year-to-year noise of the rain is just much larger than any effect of 5 or 10 %. The heat had it easy: Madrid's moved by more than three times its own scale.

So we need many places at once.

### The maps say: much wetter

Fit {eq}`xev-intensity-eq-rain` in each of the 997 cells of the E-OBS maps, and ask what the warming until 2025 did.

::::{figure}
:label: fig-xev-intensity-map

:::{anywidget} figures/intensity.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia in cells of 0.25 degrees with 41 stations as circles in the same colours. For the hottest day the cells and the circles are both orange nearly everywhere, by 3 to 4 degrees in the middle. For the wettest day most cells are orange, many beyond 60 percent, and nearly all the circles on them are pale or blue"
}
:::

How much the warming until 2025 changed a rare day. Tap a cell, and switch to rain. The circles are weather stations, in the same colours.
::::

Heat first. In 95 % of the cells it's sure that hot days got hotter, in the middle one by 3.8 °C. And 40 of the 41 stations say so too, by 3.1 °C in the middle.

Now switch to the wettest day. In **62 %** of the cells it's sure that it got wetter, and in the middle cell by 33 %. That's 25 % for each degree, more than three times the 7 %. You could write a paper with that map.

But look at the circles.

(xev-intensity-gauges)=
### The rain gauges say: no

Not one of the 40 stations is sure of getting wetter. Four are sure of getting *drier*, and the middle one says −8 %. Now, the stations aren't everywhere, so compare them with the cells next to them only. There the map is calmer than elsewhere, but it still says +10 % in the middle, and 35 % of these cells are sure of it. Near Bilbao it says +43 % (+15 to +75), and the rain gauge at the airport −13 % (−28 to +7).

To see where they part, take the wettest day of each year at the 40 stations, and from the map only the nearest cell of each, in the same years. Divide each one by its own mean, and average.

::::{figure}
:label: fig-xev-intensity-network

:::{anywidget} figures/intensity.mjs
:css: figures/start.css

{
  "figure": "network",
  "alt": "The wettest day of each year against its long-term mean, averaged over 40 places, with running means over 11 years. The stations fall from about plus 8 percent in the 1950s to minus 6 around 2003 and end near plus 2. The nearest cells of the map start near zero, dip to about minus 7 in the 1980s and climb to plus 15 after 2000. Switched to heat, the two lines lie on top of each other"
}
:::

The same 40 places, seen by their rain gauges and by the map. The lines are means over 11 years.
::::

The gauges fall until 2000, and the map falls less. Then both rise, and the map rises more. So the two drift apart all the time, and fastest after 2000.

| For each degree of the globe | At the stations | In the nearest cells |
|---|--:|--:|
| the hottest day | +2.6 °C (2.0 to 3.1) | +2.8 °C (2.2 to 3.3) |
| the wettest day | **−4 % (−10 to +2)** | **+17 % (+9 to +24)** |

(That's a line through the average of all places. For the ranges we drew the years again, 4,000 times, since all stations share the same weather.)

It's the same places and the same years. So one of them drifts, and here's a hint which one:

| Years | The wettest day of a cell, as a share of its station's (median) |
|---|--:|
| 1950s | 74 % |
| 1960s | 75 % |
| 1970s | 77 % |
| 1980s | 78 % |
| 1990s | 78 % |
| 2000s | 82 % |
| 2010s | 89 % |
| 2020 to 2025 | 88 % |

A cell is usually below its station. That's fine: the map draws a smooth field through the rain gauges, and a smooth field cuts the peaks. It's the same with sea level maps made from altimeters, where an eddy between two tracks comes out too flat. But how much it cuts depends on how many gauges there are. Give the map more of them and the peaks grow, without a single extra drop of rain. The people who make E-OBS [warn of just that](https://surfobs.climate.copernicus.eu/userguidance/known_issues_eobs.php): "the station density is not constant through time", so trends "should therefore be treated with caution". It has also been shown for gridded data in general [@hofstra2009]. I haven't counted the gauges of each year here, so take this as the likely reason, not as a proven one.

Could it be the stations that are wrong? A study of 341 rain gauges in Spain, from 1951 to 2020, found only a small effect of time, in no clear direction, and more of them went down than up [@begueria2025]. I'd go with the gauges. And heat doesn't have this trouble. A hot day covers half of Iberia, so a smooth map loses little, and always the same: 98 or 99 % in each of the eight decades.

**A trend in a gridded extreme can be a trend in the grid.** Before you attribute one to the climate, look at a few plain stations.

(xev-intensity-test)=
## Does it hold?

It's the end of 2000 again. At each station we fit the years until then, feed in the temperature that the globe really had, and say how much the mean of the yearly maxima will change after 2000. Then we look.

::::{figure}
:label: fig-xev-intensity-ahead

:::{anywidget} figures/intensity.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "For each station the change that was foreseen in 2000 against the one that came. For heat the points lie between 0.3 and 2.8 degrees of real change, scattered round the dashed line of a perfect forecast from minus 1 to plus 3. For rain the forecasts reach from minus 32 to plus 6 percent while what came lies between minus 23 and plus 19, and nothing lines up"
}
:::

Each point is a station. Point at one to see its name.
::::

| Change after 2000, at the stations | Foreseen | Came | Typical error | …if you say "no change" |
|---|--:|--:|--:|--:|
| the hottest day | +1.2 °C | +1.5 °C | 0.9 °C | 1.6 °C |
| the wettest day | −10 % | −2 % | 17 % | **9 %** |

For heat it works. The forecast was better than "nothing changes", and what came lay in the 90 % range at 39 of the 41 stations. For rain it was *worse* than doing nothing. A slope fitted to 51 noisy years, and stretched to a warmer globe, is mostly noise. Its ranges were honest about it, though: they held at 37 of the 40.

There's a hint in the heat, too. If you give every station the *average* forecast of all of them, the typical error falls from 0.9 to 0.7 °C. So a good part of the difference between two stations is luck. The stations should share what they know, and that's what [chapter 12](#xev-ch12) does.

(xev-intensity-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-intensity-a1), same rank | you care about a fixed limit, like a dam's crest | a change in cm, when the question was "how often" | use [PR](#xev-probability-ratio) |
| the shape doesn't move | the tail itself changes | nothing, in 76 years ([8.4](#xev-all-moving)) | {eq}`xev-intensity-eq-map` still works, {eq}`xev-intensity-eq-line` doesn't |
| the scale doesn't move | summers get more alike, or less | a change that depends on the rarity | show both laws, and trust the common days |
| [A2](#xev-intensity-a2), rain scales as a whole | short storms grow, long rains don't | another percentage for each duration | one fit for each kind of rain |
| the data didn't change how they measure | more gauges, a new satellite, a station that moved | cells and stations part | look at the raw stations |

(xev-intensity-which)=
## Which one to use

| You want | Use |
|---|---|
| a sentence for the news | both: "at least … times as likely, and about … °C hotter" |
| to plan a building or a dam | the change, in degrees or percent |
| to compare two places | the change |
| to know how often a fixed limit will be passed | PR, or the [return period](#xev-moving-levels) |
| rain at one station | neither. Pool many stations first |

If you remember one thing: **keep the rank and compare the heights. It gives a number with two ends, and it's only as good as the data's own steadiness.**

There's an even simpler way to see a climate change. No law, no fit, only counting: how often does a record fall? In a climate that stands still that gets rarer and rarer, and it's known exactly how fast. That's [9.3](#xev-records).

(xev-intensity-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest, or the wettest, day of year $t$ | $\mathbb{R}$ | °C, mm |
| $x_1$, $x_0$ | the climate of the event, and the other one, as warming of the globe since 1850 to 1900 | $\mathbb{R}$ | °C |
| $F_x$ | distribution function of a yearly maximum in climate $x$ | $[0, 1]$ | — |
| $\mu(x)$, $\sigma(x)$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C or mm, the same, — |
| $\beta_0$, $\beta_1$ | location for $x = 0$, and degrees here for each degree of the globe | $\mathbb{R}$ | °C, °C / °C |
| $\alpha$ | growth of the rain for each degree of the globe, on a log scale | $\mathbb{R}$ | 1 / °C |
| $z$, $z_0$ | height of the event, and of the equally rare one in the other climate | $\mathbb{R}$ | °C, mm |
| $\Delta$ | change in intensity, $z - z_0$ | $\mathbb{R}$ | °C |

:::

:::{dropdown} Words

- **Change in intensity**: how much higher an event is than the equally rare one of another climate.
- **Quantile mapping**: replacing a value by the one with the same rank in another distribution.
- **Clausius-Clapeyron**: warm air can hold about 7 % more water vapour for each degree.
- **Inhomogeneity**: a jump or a drift in a record that comes from how it was measured.

:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-two-climates/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-two-climates). The stations are from AEMET. We acknowledge the E-OBS dataset and the data providers in the ECA&D project (<https://www.ecad.eu>). The global temperature is NOAAGlobalTemp 6.1.
