---
title: "7.6 · The sea next door: does a warm sea make València's rain heavier?"
subtitle: "Extremes and events · covariates and trends"
short_title: "7.6 The sea next door"
description: "After the flood of October 2024 everybody pointed at the warm sea. We ask the rain gauge of València, and it can't tell. Then we work out that no single gauge could. So we ask 22 gauges along the coast, take out the calendar and the globe, and get about 9 % more rain for each degree, close to what physics says. And still it's no forecast."
label: "xev-local-sea"
date: "2026-12-31"
keywords: ["extreme values", "sea surface temperature", "SST", "Clausius-Clapeyron", "Mediterranean", "Valencia", "DANA", "heavy rain", "covariate", "statistical power", "composite likelihood", "pooling", "ERSST", "OISST", "AEMET", "GEV", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  SST: sea surface temperature
  NAO: North Atlantic Oscillation
  AEMET: the Spanish weather service
  ERSST: monthly maps of the temperature of the sea surface, from ships and buoys
  OISST: daily maps of the temperature of the sea surface, from satellites, ships and buoys
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

In [7.3](#xev-far-drivers) we looked for drivers an ocean away. This one is next door: the sea off València. Warm water loads the air with vapour, and the vapour comes down as rain. So does a warm sea make the heaviest rain of the autumn heavier? The gauge of València says +7 % for each °C in the month before, with a range from −8 to +23, so it can't tell. We make up records with a known effect and find that this isn't bad luck. With 76 years, one gauge sees a true effect of 7 % in 25 of 100 records. Then we ask 22 gauges along the coast at once. Together they say +9 % (1 to 17), and physics says about 7. The warming of the globe doesn't take it away, and shuffled years do as well in 4 % of the cases. That's a good hint, not a proof: on hidden years the sea gains nothing, and in October alone there's nothing to see.

+++

(xev-local-sea-problem)=
## The problem

On 29 October 2024 more than 700 mm of rain fell in a day at Turís, west of València. You've met this storm in [24.2](#xev-valencia-rain). In the days after it you could read the same sentence everywhere: *the sea was too warm*.

It's a good story, and there's physics in it. Rain is water that was in the air, and the air gets it from the sea. Warm air can hold more of it, about 7 % for each degree. Models agree. If you change the temperature of the sea under the path of the air in a simulation, the rain over València changes [@pastor2015]. And a simulation of October 2024 with the climate of today has about 20 % more rain over València than one with the climate of 1950, when the western Mediterranean was some 2 °C colder [@campos2026].

But that's a model world. **Can you see it in the rain gauges?**

You know the same question from hurricanes and warm water. A warm sea is fuel. It doesn't start the engine. For València the engine is a low over the western Mediterranean that lifts the wet air, like the ones in [16.4](#xev-drivers). Without a low, a hot sea in October is just nice for swimming.

### Running example: València's autumns and the sea before

- **Rain.** The wettest day of each September, October and November at the gauge of València, 1950 to 2025, from AEMET. That's 228 months. Later we add 21 more gauges.
- **Sea.** The temperature of the water off the city, from 38 to 42° N and 0 to 4° E, in each month, from ERSST v5 [@huang2017].

All ranges are 90 % ranges.

::::{figure}
:label: fig-xev-local-sea-record

:::{anywidget} figures/local_sea.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Above, every autumn day in València from 1950 to 2025 as grey dots, with the wettest day of each autumn in black, up to 263 millimetres in 1956. Below, the sea from August to October as bars. Seven of ten are below the usual until 1997, and all are above it since 2011. The rain shows no such step"
}
:::

Point at a year. The wettest day of all came in 1956, an autumn with a cool sea before it.
::::

Look at the two panels. The sea has warmed a lot. The rain doesn't look like it cares. Is that the end of the story?

(xev-local-sea-idea)=
## The idea

**ELI5: the quiet voice in a loud room.** A friend whispers something to you at a party, and you hear nothing. Does that mean that nobody spoke? No. It means that the room is louder than the voice. You can shout "what?" all night. Or you ask the other 21 people at the table if they heard it too.

The whisper is a change of 7 %. The room is the weather, in which one October brings 4 mm on its wettest day and another 178. Before you say "there's no effect", ask **if you would have heard it**.

:::{prf:algorithm} A weak driver next door
:label: xev-local-sea-alg

**Input:** maxima at a gauge, its neighbours, and a local driver.

1. Choose the driver so that neither the calendar nor the storm itself is in it ([Step 1](#xev-local-sea-step-1)).
2. Fit it at your gauge ([Step 2](#xev-local-sea-step-2)).
3. If the answer is "can't tell", work out if it ever could ([Step 3](#xev-local-sea-step-3)).
4. Ask the neighbours with the same law, and count one storm once ([Step 4](#xev-local-sea-step-4)).
5. Try to break the answer ([Step 5](#xev-local-sea-step-5)).
6. Bring it home: the effect from the coast, and the rest from your gauge ([Step 6](#xev-local-sea-step-6)).

**Output:** an effect with an honest range, and what it means for the 100-year level.
:::

(xev-local-sea-physics)=
### What should come out?

It's good to know that before you look. The rain rate $P$ is the vapour in the air, $\rho q$, times the speed $w$ at which it's lifted, times the share $\varepsilon$ that falls out:

$$
\begin{aligned}
P &\approx \varepsilon \, \rho \, q \, w
\end{aligned}
$$ (xev-local-sea-eq-rain)

If the air is close to full, $q$ follows the most that it can hold. That's the law of Clausius and Clapeyron, and near 20 °C it says

$$
\begin{aligned}
\frac{\mathrm{d} \log q}{\mathrm{d} T} &\approx 0.06 \text{ to } 0.07 \ \text{per °C}
\end{aligned}
$$ (xev-local-sea-eq-cc)

So if the lift stays the same, each degree in the sea gives **about 7 % more rain**. It's a *factor*, not a number of millimetres. More can come out if the extra heat makes the storm itself stronger, and less if the air isn't full. So 7 % is our yardstick, not our prior.

(xev-local-sea-steps)=
## One gauge

(xev-local-sea-step-1)=
### Step 1: Which sea?

The obvious choice is the sea in the ten days before the wettest day of each autumn. We have daily maps since 1982, OISST [@huang2021]. Try it:

::::{figure}
:label: fig-xev-local-sea-calendar

:::{anywidget} figures/local_sea.mjs
:css: figures/start.css

{
  "figure": "calendar",
  "alt": "Dots for 44 autumns: the date of the wettest day against the sea in the ten days before. They fall along the calendar from 27 degrees in early September to 19 in late November. Measured from what is usual on each date, the dots scatter evenly around zero. A third view shows the sea around the storm: it drops by 0.2 to 0.3 degrees on the wettest day and the two days after"
}
:::

Switch the views.
::::

There are three traps here.

**The calendar.** The first view is nearly a straight line, with a rank correlation of −0.92 between the sea and the date. If the storm comes in September, the sea before it is warm, and if it comes in November, it's cool. So this number doesn't tell you what the sea was like. It tells you *when the storm came*. Taken from what's usual on that date, the correlation is 0.18.

**The storm itself.** Look at the third view. When the storm comes, the sea cools by 0.2 to 0.3 °C, because the wind stirs it, the sun is gone and rain falls on it. A mean over the month *of* the storm has some of that in it. Then heavy rain makes a cool sea, and you'd read it as "cool seas bring heavy rain", or at least lose some of the real effect.

**The wettest day chooses.** "The sea before the wettest day" exists only after you know the wettest day.

All three go away with two simple choices. We take the wettest day of each *month*, and the sea of the *month before*, measured from what's usual in that month:

:::{prf:assumption} The sea moves the whole law by one factor
:label: xev-local-sea-a1
:enumerator: A1

$$
\begin{aligned}
y_{mt} &= \frac{\text{wettest day of month } m \text{ in year } t}{\text{mean of that over all years}} \\
y_{mt} &\sim \mathrm{GEV}\left(\mu \, e^{\beta x_{mt}},\ \sigma \, e^{\beta x_{mt}},\ \xi\right)
\end{aligned}
$$

where $x_{mt}$ is the sea of the month before, in °C from the usual. The three months share $\mu$, $\sigma$, $\xi$ and $\beta$.
:::

One factor on both $\mu$ and $\sigma$ makes *every* quantile larger by the same share. That's what the physics says, and it's why we don't add $\beta x$ to the location as in 7.3. The effect in percent is $100\,(e^\beta - 1)$. A month below 0.15 of its mean just counts as "less than that", as in [7.4](#xev-harmonics), so that dry months don't bend the tail.

The monthly maps go back to before the satellites. Since 1982 we can check them against the daily ones, and for the autumn months the two have a correlation of 0.93.

(xev-local-sea-step-2)=
### Step 2: Ask València

Uses [A1](#xev-local-sea-a1).

::::{figure}
:label: fig-xev-local-sea-city

:::{anywidget} figures/local_sea.mjs
:css: figures/start.css

{
  "figure": "city",
  "alt": "228 months in València: the wettest day over the mean of its month, against the sea of the month before. The dots are a wide cloud with no visible slope. The lines that agree with the gauge alone fan out, some falling and some rising. The lines from all gauges together mostly rise, close to the dashed line of 7 percent per degree"
}
:::

On this scale one factor is a straight line. Switch to all gauges to see how much less the lines fan out.
::::

**+7 % for 1 °C, from −8 to +23.** The middle is right on the yardstick. But the range holds "nothing", "just as the physics says" and "three times the physics" all at once.

People would now write "we found no significant effect of the sea", and somebody else would read "the sea has no effect". That's not the same thing.

(xev-local-sea-step-3)=
### Step 3: Could it have told us?

Uses [Step 2](#xev-local-sea-step-2).

Let's make our own records, where we know the truth. We take the real autumns of the sea, draw them again as often as we need, and make rain from [A1](#xev-local-sea-a1) with an effect of 0, 7 or 14 %. Then we fit each record and ask if its 90 % range lies above zero.

::::{figure}
:label: fig-xev-local-sea-power

:::{anywidget} figures/local_sea.mjs
:css: figures/start.css

{
  "figure": "power",
  "alt": "The share of made records whose range lies above zero, against the length of the record. With a true effect of 7 percent it rises from 25 percent at 76 years to 50 at 300 and 98 at 1,200. With 14 percent it is 57 at 76 years and 97 at 300. With no effect it stays between 5 and 9 percent"
}
:::

Move along the years.
::::

| Years at one gauge | no effect | 7 % for 1 °C | 14 % for 1 °C |
|--:|--:|--:|--:|
| 76 | 6 % | **25 %** | 57 % |
| 150 | 5 % | 41 % | 80 % |
| 300 | 7 % | 50 % | 97 % |
| 600 | 9 % | 87 % | 100 % |
| 1,200 | 9 % | 98 % | 100 % |

With the 76 years that we have, three of four records miss an effect that's there. To see 7 % in four of five records you need **some 500 years at one gauge**. (In the first column 5 % is what you'd expect. 200 records wobble by about 1.5 points round that, and at 1,200 years it's a bit more than wobbling.)

So the answer of Step 2 was nearly written before we looked. "Can't tell" was the most likely result, whatever the sea does.

:::{prf:remark}
:label: xev-local-sea-rem

"No significant effect" says something only if the record could have seen the effect that you expect. Work that out *before* you look at the answer.
:::

(xev-local-sea-coast)=
## The whole coast

(xev-local-sea-step-4)=
### Step 4: Ask the neighbours

Uses [Step 1](#xev-local-sea-step-1).

We can't wait. But the same sea lies in front of the whole coast, and the physics is the same everywhere. So we take all gauges of AEMET from Girona to Almería and on the Balearic Islands that lie below 250 m, within 50 km of the sea, and have at least 35 years. That's 22 gauges with 3,726 months. Each gauge has its own mean for each month, and they share the rest of [A1](#xev-local-sea-a1).

There's a catch, and you know it from [24.2](#xev-valencia-rain). **One storm wets many gauges.** 3,726 months aren't 3,726 pieces of evidence. We compare how much the years really scatter with how much they would if all values were independent [@chandler2007]. Each month then counts for 0.16, so the whole coast is worth about 600 independent months. That's 2.6 times València, not 22 times.

::::{figure}
:label: fig-xev-local-sea-coast

:::{anywidget} figures/local_sea.mjs
:css: figures/start.css

{
  "figure": "coast",
  "alt": "The change of the rain for one degree in the sea at each of 22 gauges from north to south, with its range. 19 of the middles are above zero, from minus 5 percent in Alicante to plus 30 in Vandellòs, and most ranges hold both zero and 7 percent. All together they give plus 9 percent, from 1 to 17"
}
:::

Point at a gauge.
::::

**All together: +9 % for 1 °C (1 to 17).** 19 of the 22 middles are above zero. Only four of the gauges would tell you this by themselves.

Don't read too much into the gauges that stand out, like Vandellòs with +30 % or Ibiza with +25 %. With 22 noisy numbers some have to be large. The ranges of the single gauges also take each month at full value.

(xev-local-sea-step-5)=
### Step 5: Try to break it

Uses [Step 4](#xev-local-sea-step-4).

::::{figure}
:label: fig-xev-local-sea-checks

:::{anywidget} figures/local_sea.mjs
:css: figures/start.css

{
  "figure": "checks",
  "alt": "The effect of one degree in the sea from eleven fits, with their ranges. The sea of the month before gives between 8 and 13 percent in nearly all of them: next to the globe, next to the lows, in both halves, in September, in November, and without València. In October alone it is 0. The sea of the same month gives 5 percent, and minus 1 next to the month before"
}
:::

Point at a row.
::::

**Is it the globe in disguise?** That's what happened to the Atlantic in [7.3](#xev-far-drivers-step-4). The sea off València has warmed with the globe too, and the two have a correlation of 0.56. So we put the globe in as a second column:

| Columns | Effect of the sea | Effect of the globe |
|---|--:|--:|
| sea | **+9 %** (1 to 17) | — |
| globe | — | +4 % (−12 to 22) |
| both | **+11 %** (3 to 21) | −10 % (−27 to 10) |

This time the local driver stays. What it knows isn't the slow warming, but the ups and downs from year to year. It worked the other way round with the Atlantic, and the reason is the correlation: 0.56 leaves room to tell two things apart, 0.89 doesn't.

Careful with the last number, though. −10 % doesn't mean that a warmer world is drier. The range goes from −27 to +10, so on the globe itself this record says next to nothing.

**Is it the lows?** We count the days of each month with a low within 600 km of the coast, from the tracks of 16.4. They matter a lot, +15 % for each such day (10 to 22). They're the engine. With them in the model the sea still has +10 % (1 to 18), and the two drivers have a correlation of only 0.12. So the sea isn't just a sign that lows are coming.

**Does it hold twice?** Until 1987 it's +12 % (−5 to 33), and since then +8 % (0 to 17). In 7.3 the Pacific failed this test. The sea passes, as far as a first half with few gauges can say it.

**Is it luck?** Give every year the sea of another year, 200 times. The coast then says +9 % or more in 3 % of the cases. We also tried the sea of the *same* month, so count two tries: 4 %. I had a reason to choose the month before, but I did look at both.

**The same month.** It gives +5 % (−2 to 13), and next to the month before it gives −1 % (−10 to 8). That fits with a storm that cools the water. It would also fit with plain noise.

Now the things that speak against it. They're just as real:

- **October has nothing**, 0 % (−12 to 14). September has +12 % and November +13 %. October is the month of the big storms! With ranges this wide the three months don't contradict each other, but I'd feel better if it were the other way round.
- **Hidden years don't gain.** Hide every eighth year, and the sea is worth −0.2 nats, with a standard error of 2.4. The NAO of [7.2](#xev-nao-rain) got +11.5 at one place.

Why can both be true, a range above zero and no gain? A typical swing of the sea is 0.85 °C, so it moves the rain by 8 %. The rain itself scatters by a factor of ten and more. Knowing the sea hardly helps you to guess a single October, even if the effect is real. **An effect can be there and still be useless as a forecast.**

(xev-local-sea-raw)=
### What if you fall into the trap?

For fun, do it wrong. Take the sea as it is, 25 °C in August and 22 in October, and give each gauge one mean for all three months. You get +5 % for 1 °C (2 to 8). Look how narrow the range is, and all of it is above zero! It's the best-looking result on this page, and it's mostly the calendar: September and October are wetter than November, and the sea before them is warmer. You can check it. Give every year the *usual* sea of its month, so that no year has a warm or a cool sea at all, and you still get +4 % (0 to 8).

(xev-local-sea-step-6)=
### Step 6: Back to València

Uses [Step 2](#xev-local-sea-step-2) and [Step 4](#xev-local-sea-step-4).

Now use what the coast has found for the one gauge you care about. The first idea is to take the word of the other 21 gauges, +9 % (2 to 17), as a prior for $\beta$, and let València's rain update it. I did that first, and it gives +8 % (2 to 16). Nice and narrow, even narrower than the whole coast with València in it. That should make you suspicious.

**It counts the same storms twice.** A prior has to come from *other* data. But the storm that filled the gauge of València also filled the ones next to it. If you look at how each year pushes the two answers, the pushes have a correlation of 0.54. The range claims a spread of 0.039 on the logarithm, and it's really 0.046. The other gauges alone have 0.043. So multiplying in València's record made the answer *look* better and made it worse.

The honest way is simpler. València's storms are already in the answer of the coast, so take $\beta$ from there, and only the rest from València:

| València | 1 °C in the sea | $\mu$, $\sigma$, $\xi$ |
|---|--:|---|
| alone | +7 % (−8 to 23) | its own |
| with the effect of the coast | **+9 %** (1 to 17) | its own |

It's pooling as in [12.2](#xev-pooling), done by hand for the one number that the gauge can't find by itself.

And the 100-year day of the autumn? Put the three months together, as in [7.4](#xev-harmonics), with the same sea before each of them:

::::{figure}
:label: fig-xev-local-sea-levels

:::{anywidget} figures/local_sea.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "The 100-year day of València's autumn against the sea of the month before. It rises from 280 millimetres at one degree below the usual to 306 at the usual, 334 at one degree above and 364 at two. The band around it goes from about 220 to 460 millimetres at the usual sea, much wider than the whole rise"
}
:::

Move along the sea, and compare the rise of the line with the width of the band.
::::

| Sea before the months | once in 100 autumns |
|---|--:|
| 1 °C below the usual | 280 mm (202 to 427) |
| usual | 306 mm (222 to 460) |
| 1 °C above | 334 mm (240 to 504) |
| 2 °C above | 364 mm (257 to 565) |

One degree is worth 28 mm. The range at each sea is more than 200 mm wide. **What we don't know about the tail is much larger than what the sea does to it.** If you build a drain, the shape $\xi$ should keep you awake, not the thermometer.

Now October 2024. The sea in the September before was 0.8 °C above the usual. By our number that makes the rain 7 % heavier. So of the 710.8 mm at Turís, some 45 mm (8 to 84) would be due to the sea, if the law holds that far out, and I wouldn't bet on it. If the effect is real, the sea made a terrible storm a bit worse. It didn't make the storm.

:::{dropdown} Code: València alone, and its 100-year day with the effect of the coast

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import gev_cdf, gev_log_prob

jax.config.update("jax_enable_x64", True)
read = lambda s: [float(v) for v in s.split()]

# València: the wettest day of each September, October and November from 1950 to 2025, mm (AEMET),
# and the sea off the city in the month before, °C from what is usual (ERSST v5)
top = [read(s) for s in (
"""19.8 77.6 5.1 38.4 1.8 19.6 21.5 61.1 3.2 36.3 14.9 37.4 16.6 111.1 16.8 4.5 19.4 0.2 35 26.2 3.2
23.9 32 12.6 19.6 15 20.3 71.7 0.2 21 2.8 4.5 34.7 0 10.1 34 41 28.4 56.5 134.4 16.7 28.8 7.8 12.3
55.5 23 41.7 17.6 7.3 24.6 3.4 127.4 26.7 11.8 93.5 26.2 8.8 96.7 15.4 119.4 31 36.7 32.5 0 25.5 37
32.8 4.2 43.8 31.5 13.5 41.4 13.1 73.5 21.5 96.8""",
"""152.3 19.2 36.3 43.7 0.5 24.7 67.2 125.1 50.8 30.7 22.2 65.8 92.7 0.4 20.8 147.5 148.4 25 0.7 108.2
40.5 140.3 57.4 6.5 6.1 30.7 13.7 25.2 2.7 23.8 2.5 16 56.9 4.9 9 24.8 98.1 25 15.9 9.6 25.2 74.3
19.3 59.5 25.6 13.4 3.7 5.9 7 14.3 165 10.7 12.4 28.9 14 8.9 23.9 178.2 112.8 11.2 50.8 23.7 10.6
12.7 4.2 19.4 16.2 13.4 136 12.5 2.7 8.4 14.2 2.4 23 65.6""",
"""3.2 20.4 7.1 9.4 4.4 7.9 262.6 20.3 52 10.1 1.4 21.5 34.3 4 7.4 6.3 25.1 28.3 25.2 33.6 10.5 98.2
48.1 1 0.4 33.3 2.3 13.1 32.7 0.3 52.4 0.2 7.6 43.4 59.4 12.4 40.6 45.6 33.6 63.5 12.2 14.3 0 17.6
16.6 3.2 17.2 3.9 18.4 17.3 2.1 25.4 2.4 7.2 4.8 37.9 66.4 0.3 25 0.5 7.2 40.3 14.6 9 40 47.6 130
4.4 115.3 1.4 92.8 47.9 34.5 0.2 18.9 6.8""")]
sea = [read(s) for s in (
"""0.69 -0.83 0.65 -0.30 -1.84 -0.27 -0.85 -0.52 -0.67 -0.17 0.03 -0.39 0.40 -0.43 -0.22 -0.32 -0.81
0.21 -0.88 -0.32 -0.60 0.26 -1.70 -0.09 -0.68 0.40 -0.66 -1.97 -0.81 -0.70 -0.97 -1.23 -0.57 -0.64
-1.08 -0.78 -0.07 -0.12 0.34 0.81 0.41 0.01 0.39 -0.33 0.53 0.31 -0.03 -0.08 -0.46 0.57 -0.14 0.12
-1.32 2.13 0.28 -0.60 -0.08 -0.69 0.32 1.39 -0.13 0.13 1.32 0.81 0.14 0.70 0.17 1.02 1.34 0.84 1.27
0.66 2.00 1.64 2.40 1.31""",
"""-0.24 -0.33 -0.55 0.52 -0.56 0.30 -0.40 -0.91 0.52 0.34 0.00 0.54 1.12 -1.25 0.49 -1.20 0.04 -0.38
-0.91 -1.25 0.30 0.00 -1.79 0.37 -0.43 -0.49 -1.19 -1.27 -0.54 -0.70 0.09 -0.13 -0.57 -0.41 -1.17
0.15 0.20 1.19 -0.20 -0.41 0.28 1.36 -0.50 -0.83 -0.56 -1.79 -1.32 0.20 -0.60 0.25 -0.08 -0.77 -0.84
0.65 0.33 -0.33 0.14 -0.40 0.35 0.84 -0.06 1.10 0.25 0.52 1.46 0.65 1.24 0.03 1.17 0.91 0.98 1.06
1.94 1.31 0.79 1.14""",
"""0.10 -0.96 -0.54 0.54 -0.20 -0.43 0.12 -0.28 0.12 0.02 -0.79 0.39 1.20 -0.29 -0.32 -0.11 0.10 0.80
0.55 -0.13 -0.34 0.21 -1.49 -0.57 -2.06 -0.52 -1.08 -0.44 -1.25 -0.39 -0.47 -0.35 -0.69 0.32 -1.39
0.90 0.41 0.13 0.18 -0.42 0.20 -0.92 -1.47 -1.78 -0.55 -0.41 -1.98 0.85 -1.08 0.00 -0.63 0.66 -0.57
0.35 0.44 0.03 0.64 0.31 -0.04 0.71 -0.68 1.21 0.62 1.79 1.92 0.16 1.12 0.73 0.96 0.98 -0.67 0.91
1.22 2.11 0.84 1.57""")]
top, sea = jnp.array(top), jnp.array(sea)              # (month, year)
y, x = top / top.mean(1, keepdims=True), sea - sea.mean()
LOW = 0.15  # of the mean of its month: below this a month just says "less"


def model(x, y):
    base = numpyro.sample("base", dist.Normal(0.5, 0.5))
    scale = numpyro.sample("scale", dist.HalfNormal(1.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    effect = numpyro.sample("effect", dist.Normal(0.0, 0.3))  # of 1 °C, on the logarithm
    by = jnp.exp(effect * x)                           # (month, year), the same factor for both
    wet = gev_log_prob(jnp.maximum(y, LOW), base * by, scale * by, shape)
    dry = jnp.log(gev_cdf(LOW, base * by, scale * by, shape))
    numpyro.factor("rain", jnp.where(y > LOW, wet, dry).sum())


start = {"base": 0.5, "scale": 0.5, "shape": 0.1, "effect": 0.0}
run = MCMC(NUTS(model, init_strategy=init_to_value(values=start)), num_warmup=500,
           num_samples=1000, num_chains=2, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), x, y)
alone = run.get_samples()
said = lambda v: "{1:.0f} ({0:.0f} to {2:.0f})".format(*np.quantile(v, [0.05, 0.5, 0.95]))
print("València alone, % for 1 °C:", said(100 * jnp.expm1(alone["effect"])))

# the effect from the 22 gauges of the coast (its middle and spread), and the rest from València
coast = 0.085 + 0.044 * jax.random.normal(jax.random.PRNGKey(1), alone["effect"].shape)


def level(sea, period=100):
    """What the wettest day of an autumn passes once in `period` years, mm, by halving."""
    by = jnp.exp(coast * sea)[:, None] * top.mean(1)   # (draw, month)
    law = alone["base"][:, None] * by, alone["scale"][:, None] * by, alone["shape"][:, None]
    low, high = jnp.full(len(by), 5.0), jnp.full(len(by), 2e4)
    for _ in range(50):
        z = jnp.sqrt(low * high)
        rare = gev_cdf(z[:, None], *law).prod(1) > 1 - 1 / period
        low, high = jnp.where(rare, low, z), jnp.where(rare, z, high)
    return z


for sea in (-1, 0, 1, 2):
    print(f"{sea:+d} °C: once in 100 autumns", said(level(sea)), "mm")
```
:::

(xev-local-sea-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-local-sea-a1), one factor for the whole law | the heat of the sea makes the storm itself stronger, so that the rarest rain grows faster | $\sigma$ wants an effect of its own | a second $\beta$ for $\sigma$. It needs far more data than we have |
| [A1](#xev-local-sea-a1), the sea of the month before | the water of the last days matters, and it has changed since | the effect gets smaller than it is | the vapour that the wind brings in on the day |
| one box of the sea for all gauges | the air comes from elsewhere, like the Alboran Sea or North Africa | gauges in the south disagree with those in the north | the sea under the path of the air, as in [@pastor2015] |
| the calendar is out | a mean over all months | a narrow range that looks great | measure from the usual of the month |
| neighbours are different storms | always, on a coast | ranges that are far too narrow | let each value count for less |

(xev-local-sea-which)=
## Which one to use

| You have | Use |
|---|---|
| a weak effect and one gauge | first made records. Maybe you can stop there |
| a weak effect and many gauges in the same weather | one shared effect, and each month at a part of its value |
| a gauge that you care about | the shared effect, and its own numbers for the rest |
| neighbours that you want to use as a prior | only if they had other storms. Here they didn't |
| a driver that the event itself can change | its value from before the event |
| the question "was it the sea?" for one storm | a simulation with the sea made cooler. A gauge can't replay a day |

If you remember one thing: **before you say that a record shows no effect, ask if it could have shown one.**

That's the end of the chapter on covariates. In [chapter 8](#xev-ch8) nobody hands you a driver at all: you only know that things change with time. And if you want to see the sea as the extreme itself, go to [24.3](#xev-marine-heatwaves).

(xev-local-sea-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $m$, $t$ | a month from September to November, and a year from 1950 to 2025 | $\mathbb{N}$ | — |
| $y_{mt}$ | the wettest day of a month, over the mean of that month | $\mathbb{R}_{\geq 0}$ | — |
| $x_{mt}$ | the sea of the month before, from what's usual | $\mathbb{R}$ | °C |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV at the usual sea | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | — |
| $\beta$ | the effect of the sea, on the logarithm | $\mathbb{R}$ | 1 / °C |
| $P$, $\varepsilon$ | the rain rate, and the share of the lifted vapour that falls out | $\mathbb{R}_{\geq 0}$ | kg m⁻² s⁻¹, — |
| $\rho$, $q$ | the density of the air, and the vapour in each kg of it | $\mathbb{R}_{\geq 0}$ | kg m⁻³, kg kg⁻¹ |
| $w$ | the speed of the lift | $\mathbb{R}$ | m s⁻¹ |
| $T$ | the temperature of the air over the sea | $\mathbb{R}$ | °C |

:::

:::{dropdown} Words

- **SST**: the temperature of the surface of the sea.
- **Clausius–Clapeyron**: the law for how much vapour air can hold. Near 20 °C it's 6 to 7 % more for each degree.
- **Power**: the chance that a record of a given length sees an effect that is really there.
- **Confounding**: two things move together, and one gets the credit of the other. Here the calendar tries it, and the globe.
- **Shuffle test**: compare the real effect with those after the years are put in random order.
- **Prior**: what you know before you look at the data. If it comes from the same storms, you count them twice.
- **Composite likelihood**: a likelihood that treats neighbours as independent, and is then corrected because they aren't.
- **Nat**: the unit of a log-probability with the natural logarithm. A difference of 2.3 nats is a factor of ten.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-drivers/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-drivers). The rain of the gauges is from AEMET's OpenData, and the daily rain in the first figure from NOAA's GHCN-Daily. The sea is ERSST v5 and OISST 2.1, the globe NOAAGlobalTemp 6.1, all from NOAA. The lows are the tracks of 16.4.
