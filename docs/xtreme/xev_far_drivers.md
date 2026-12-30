---
title: "7.3 · ENSO and the AMO: far-away drivers"
subtitle: "Extremes and events · covariates and trends"
short_title: "7.3 Far-away drivers"
description: "Does El Niño reach the heavy rain of Iberia, and does the slow swing of the Atlantic make its summers hotter? We try four seasons and thirteen lags and work out what such a search costs. The Pacific passes the test for autumn rain, and a summer index would even give a forecast. But nearly all of it comes from the years before 1988. The Atlantic looks strong too, and so do more than half of the series that we make up ourselves."
label: "xev-far-drivers"
date: "2026-12-30"
keywords: ["extreme values", "teleconnection", "ENSO", "El Niño", "Niño 3.4", "AMO", "Atlantic multidecadal variability", "lag", "multiple testing", "permutation test", "autocorrelation", "confounding", "autumn rain", "heat", "Seville", "Madrid", "Iberia", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  ENSO: El Niño–Southern Oscillation
  AMO: Atlantic Multidecadal Oscillation
  NAO: North Atlantic Oscillation
  E-OBS: daily maps of Europe, made from the readings of weather stations
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

The NAO of [7.2](#xev-nao-rain) blows right over our heads. In this tutorial the drivers are far away: El Niño, on the other side of the world, and the North Atlantic, which warms and cools over decades. For these you don't know which season to look at, or how long the signal takes, so you try a few. And that has a price. We search four seasons and thirteen lags, and the Pacific passes for one of them: heavy autumn rain. In Seville 1 °C in the Pacific in summer means 15 mm more in the wettest five days of the autumn. That would be a real forecast, months ahead. Then we cut the record in two, and it falls apart: 23 mm before 1988, 6 mm since. The Atlantic fails in another way. It explains the hot days of Madrid very well, until the globe is in the model. And 54 % of the slow series that we *make up* do well too.

+++

(xev-far-drivers-problem)=
## The problem

Somebody tells you: "It's an El Niño year, so Spain will have a wet autumn." Is there anything to it?

El Niño is a warm tropical Pacific. It moves the big rain clouds there, and that shakes the air all around the globe. If a place feels something that happens an ocean away, people call it a **teleconnection**. For Europe the shaking is weak and late by the time it arrives. There's an old finding that rain in the western Mediterranean goes up in the autumn of an El Niño [@mariotti2002]. And if it holds, it's worth a lot. The ocean is slow, so in August you already know what the Pacific will be like in October. The NAO never gave us that.

The second far-away driver is even slower. The surface of the North Atlantic was warm in the 1950s, cool in the 1970s and is warm again now. This is the Atlantic Multidecadal Oscillation, AMO for short [@enfield2001]. A warm Atlantic next door should give us hotter summers. Shouldn't it?

Both have the same problem: **nobody hands you the season, the lag or the reason. You look for them in the same record that you then use as proof.**

### Running example: Seville's autumns and Madrid's summers

- **Rain.** The wettest five days in a row of each autumn, September to November, in the cell of Seville, 1951 to 2025. It's the same E-OBS record [@cornes2018] as in 7.2.
- **Heat.** The hottest day of each year in the cell of Madrid, from [7.1](#xev-warming).
- **The Pacific.** Niño 3.4, the temperature of a box in the middle of the tropical Pacific, as a difference from what's usual in that month.
- **The Atlantic.** The surface of the North Atlantic from 0 to 60° N, as a mean over each year.

All ranges are 90 % ranges.

::::{figure}
:label: fig-xev-far-record

:::{anywidget} figures/far.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Above, dots from 1951 to 2025: the rain of every five days of each autumn in Seville in grey, and the wettest five days in black, between 5 and 152 millimetres. Below, the Pacific in June to August as bars from minus 1.4 to plus 1.6 degrees. High bars and wet autumns go together in some years, like 1997, and not in others"
}
:::

Point at a year. In 1997 it works very well, and in 1961 it doesn't.
::::

(xev-far-drivers-idea)=
## The idea

**ELI5: the friend with the lucky socks.** Your friend says that their team wins if they wear the green socks. You ask: how many pairs have you tried? If it's one, that's odd. If it's twenty, one of them had to be the lucky one.

A lag is a pair of socks, and so is a season. It doesn't mean that the search is wrong. You have to search, since nobody told you the lag. You just have to **ask how lucky the luckiest pair is, not how lucky any pair is.**

There's a second trap, and it has nothing to do with counting.

**ELI5: two people on a slow walk.** Watch two strangers for ten seconds. If both happen to walk to the right, it looks like they're together. Watch them for an hour and you'll know. For a series that takes 60 years to swing once, 75 years are the ten seconds.

:::{prf:algorithm} A far-away driver, without fooling yourself
:label: xev-far-drivers-alg

**Input:** maxima for a few seasons, and a monthly index.

1. List everything that you're going to try, before you try it ([Step 1](#xev-far-drivers-step-1)).
2. Score each try, and compare the best one with the best one of shuffled years ([Step 2](#xev-far-drivers-step-2)).
3. Fit the survivor with a GEV, and ask if it holds in both halves ([Step 3](#xev-far-drivers-step-3)).
4. If the driver is slow, put the other slow things next to it as columns ([Step 4](#xev-far-drivers-step-4)).

**Output:** an effect, or a good reason not to believe in it.
:::

(xev-far-drivers-pacific)=
## The Pacific

(xev-far-drivers-step-1)=
### Step 1: What we're going to try

The location follows the index $\ell$ months earlier:

$$
\begin{aligned}
\mu_t &= \beta_0 + \beta_1 \, x_{t - \ell}
\end{aligned}
$$ (xev-far-drivers-eq-lag)

Here $x$ is a mean over three months, and $\ell$ counts from the end of the season. For the autumn, a lag of 0 is September to November and a lag of 3 is June to August.

We try four seasons: the rain of autumn, winter and spring, and the heat of the summer, where we first take out what follows the globe. And we try thirteen lags, from 0 to 12 months. That makes 52 tries.

(xev-far-drivers-step-2)=
### Step 2: What the search costs

As the score of one try we take the squared rank correlation with the index, and average it over all 997 cells. (The longest lags reach back before the index begins, so here we have 74 years.) That's crude, but it's fast, it needs no model, and it uses the whole map.

How large is it if the Pacific does nothing? We don't need a formula for that. **Shuffle the years.** If every map gets the Pacific of another year, any link is gone, while the neighbours in space and the likeness of nearby lags stay as they are. We do that 1,000 times and keep the best score of each search:

$$
\begin{aligned}
p &= \Pr\left( \max_{j \,\in\, \text{tries}} s_j^{\text{shuffled}} \geq \max_{j \,\in\, \text{tries}} s_j \right)
\end{aligned}
$$ (xev-far-drivers-eq-search)

The maximum is on both sides. That's the whole trick.

:::{prf:assumption} Shuffled years are as good as the real ones
:label: xev-far-drivers-a1
:enumerator: A1

Without the driver, one year of the maxima is independent of the next one. For the rain of an autumn that's fine, since its correlation from year to year is 0.07. For anything that's slow it isn't.
:::

::::{figure}
:label: fig-xev-far-search

:::{anywidget} figures/far.mjs
:css: figures/start.css

{
  "figure": "search",
  "alt": "Bars for the lags from 0 to 12 months, with the share of the variance of the ranks that the Pacific explains, a mean over the cells. For autumn rain the bars rise from 4.3 percent to 5.6 at a lag of 2 months and are below 2 from 5 months on. Three lines show what chance passes in 5 percent of the cases: 2.7 for one lag, 3.6 for 13 lags, 5.2 for the whole search. Only the bar at 2 months passes all three"
}
:::

Switch the season. A bar has to pass the line of the search that you really did.
::::

| | Best lag | Score | One try | 13 lags | All 52 tries |
|---|--:|--:|--:|--:|--:|
| autumn rain | 2 months | 5.6 % | < 0.001 | **0.002** | **0.03** |
| winter rain | 8 months | 1.2 % | 0.41 | 0.81 | 1.00 |
| spring rain | 9 months | 2.4 % | 0.07 | 0.22 | 0.72 |
| heat | 12 months | 2.5 % | 0.09 | 0.27 | 0.68 |

The last three columns are the chance to do as well without any link. Look at the line for spring. If you'd only tell people about the 9 months, 0.07 sounds like something. With all the lags that you tried it's 0.22, and that's nothing.

In numbers: with 13 lags, chance gives you at least one "significant" result in 18 % of the searches. That's less than you'd expect from 13 tries, because neighbouring lags are nearly the same number. With all 52 tries it's 53 %. **Every second search of this size finds something, even if there's nothing to find.**

But autumn rain survives the whole thing. So we look closer.

(xev-far-drivers-step-3)=
### Step 3: Does it hold?

Now the GEV, for the cell of Seville. We measure the rain in units of the mean of its maxima, 66 mm, with the priors of [7.2](#xev-nao-rain-step-2), and do one fit for each lag:

::::{figure}
:label: fig-xev-far-lags

:::{anywidget} figures/far.mjs
:css: figures/start.css

{
  "figure": "lags",
  "alt": "The effect of one degree in the Pacific on the wettest five days of the autumn in Seville, for lags from 0 to 12 months, with their ranges. It's 10 millimetres at lag 0, rises to 16 at 4 months, and falls to 3 at 12 months. Up to 7 months the ranges are above zero"
}
:::

Point at a lag. The orange one is June to August, the summer before the autumn.
::::

The summer before does as well as the autumn itself, even a bit better: +15 mm for each degree (8 to 23), and +4.6 nats on hidden autumns. This is no surprise. The Pacific of June to August and that of September to November have a correlation of 0.92. So here we have what we missed in 7.2, a driver that you know in advance. For the Madrid of 7.1 we had 23 nats and for the NAO 11.5, so it isn't much, but it would be a forecast in August.

It would be a nice place to stop. We've searched, paid the price, fitted, hidden years, and it all held.

Now cut the record in the middle:

::::{figure}
:label: fig-xev-far-map

:::{anywidget} figures/far.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "Maps of Iberia, coloured by the change of the wettest five days of the autumn for one degree in the Pacific. Until 1987 most of it is deep blue, around plus 22 percent, up to 42. Since 1988 nearly all of it is pale, around plus 3 percent"
}
:::

Switch between the halves of the record.
::::

| Effect of 1 °C in the Pacific | 1951 to 1987 | 1988 to 2025 |
|---|--:|--:|
| Seville | +23 mm (13 to 35) | +6 mm (−7 to 17) |
| the middle cell of the map | +22 % | +3 % |
| cells that are clearly wetter | 77 % | 5 % |

**In the first half it's everywhere. In the second it's nearly gone.** Take the fit of the years until 1987 and use it to forecast the 38 autumns after it. They get 0.3 nats *worse* than without the Pacific. Somebody who found this in 1987 and built a forecast on it would have got nothing for it.

Why did the hidden autumns not warn us? Because we hid every eighth one. Each hidden year from the 1960s had its neighbours in the fit, so the test could only say that the link was there on average over the 75 years. It was. It just wasn't there all the time.

What happened? There are two stories, and 75 years can't choose between them. The link may really come and go, since the path of the signal over the Atlantic depends on winds that change over decades. Or there was always a weak link, and the first half was lucky. The chance that the effect is smaller in the second half is 97 % for Seville, but we also picked this season and this place because they looked good. In both stories the advice is the same: don't sell a forecast on it.

(xev-far-drivers-atlantic)=
## The slow Atlantic

(xev-far-drivers-step-4)=
### Step 4: Two slow things side by side

Now the heat of Madrid and the temperature of the North Atlantic. No search this time, only one season and no lag. We build the design matrix of [7.2](#xev-nao-rain-step-1), once with the Atlantic, once with the globe, once with both:

::::{figure}
:label: fig-xev-far-atlantic

:::{anywidget} figures/far.mjs
:css: figures/start.css

{
  "figure": "atlantic",
  "alt": "The hottest day of each year in Madrid as dots, with the location that follows the Atlantic, the globe, or both. The strips of the two drivers look alike: blue until 1990, orange since 2000"
}
:::

Switch the columns. The two strips are nearly the same.
::::

| Columns, next to the ones | Effect of the Atlantic | Effect of the globe | Hidden years |
|---|--:|--:|--:|
| Atlantic | **+2.6** (1.9 to 3.4) | — | **+14.2 nats** |
| globe | — | +3.6 (2.9 to 4.4) | +22.9 nats |
| both | −1.3 (−2.7 to 0.2) | +4.9 (3.2 to 6.5) | +22.3 nats |

The effects are in °C for each °C of the driver.

On its own the Atlantic looks great. It adds 14 nats on years that the fit hasn't seen, more than the NAO gave us for the rain. You could write a paper about it: a warm Atlantic makes the summers of Madrid hotter.

Put the globe next to it, and it's all gone. The effect even turns its sign. The North Atlantic is a part of the globe, and it warms with it. The two series have a correlation of 0.89. **The Atlantic got the credit for the warming.** That's why people take the globe out of the AMO before they use it [@trenberth2006]. Our second column does the same.

In 7.2 it was the other way round: there the NAO *hid* the effect of the globe. Same reason both times. If two drivers move together and you put in only one, it answers for both.

:::{dropdown} Code: the slow Atlantic, with and without the globe

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import design_matrix

jax.config.update("jax_enable_x64", True)
read = lambda s: jnp.array([float(v) for v in s.split()])

# the hottest day of each year from 1951 to 2025 in the cell of Madrid, °C (E-OBS 34.0e)
heat = read("""
39.0 36.6 35.1 36.3 34.6 35.7 38.3 38.4 38.5 36.6 35.9 37.1 35.4 36.1 38.8 39.7 38.6 37.7 37.3 36.8
36.9 35.9 37.6 38.5 38.5 38.8 35.0 39.3 37.7 37.8 39.0 38.9 36.6 38.6 38.4 38.2 40.0 39.0 39.0 38.7
39.9 38.5 40.6 39.3 41.2 38.1 37.9 38.4 38.6 38.1 38.2 37.8 40.2 39.4 39.8 39.3 38.9 38.7 38.5 37.8
39.2 40.9 38.2 38.2 40.6 39.8 40.8 41.0 41.1 40.3 42.2 42.0 40.5 40.8 41.0
""")
# the surface of the North Atlantic, from what is usual, °C (ERSST v5)
atlantic = read("""
0.10 0.15 0.14 -0.09 0.07 -0.15 -0.06 0.12 -0.05 0.10 0.08 0.02 -0.05 -0.19 -0.24 -0.07 -0.16 -0.23
-0.03 -0.14 -0.30 -0.36 -0.14 -0.44 -0.20 -0.29 -0.12 -0.08 0.00 0.08 0.06 -0.13 0.08 -0.11 -0.20
-0.25 0.19 0.10 0.08 0.11 -0.05 -0.16 -0.13 -0.09 0.29 0.02 0.18 0.47 0.31 0.21 0.32 0.26 0.42 0.42
0.57 0.54 0.41 0.46 0.30 0.65 0.40 0.55 0.49 0.41 0.47 0.69 0.74 0.45 0.56 0.76 0.69 0.73 1.12 1.22 0.83
""")
# the globe, a mean over four years, from the mean of the record, °C (NOAAGlobalTemp 6.1)
globe = read("""
-0.39 -0.37 -0.33 -0.32 -0.35 -0.40 -0.41 -0.37 -0.32 -0.28 -0.28 -0.29 -0.29 -0.34 -0.38 -0.40 -0.41
-0.38 -0.34 -0.32 -0.34 -0.31 -0.29 -0.31 -0.29 -0.32 -0.31 -0.27 -0.22 -0.14 -0.10 -0.09 -0.06 -0.09
-0.14 -0.12 -0.12 -0.07 -0.04 0.01 0.03 -0.01 -0.01 -0.03 -0.02 0.01 0.06 0.14 0.12 0.14 0.15 0.15 0.20
0.23 0.26 0.27 0.28 0.28 0.27 0.29 0.29 0.31 0.32 0.32 0.39 0.48 0.55 0.58 0.61 0.61 0.60 0.60 0.65 0.71 0.77
""")


def model(X, y):
    columns = X.shape[1]
    middle, wide = jnp.zeros(columns).at[0].set(37.0), jnp.full(columns, 5.0).at[0].set(8.0)
    beta = numpyro.sample("beta", dist.Normal(middle, wide).to_event(1))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("tops", GeneralizedExtremeValueDistribution(X @ beta, scale, shape), obs=y)


def effects(names, *drivers):
    X = design_matrix(jnp.stack(drivers, axis=1))  # (year, 1 + driver)
    start = {"beta": jnp.zeros(X.shape[1]).at[0].set(38.0), "scale": 1.7, "shape": 0.0}
    run = MCMC(NUTS(model, init_strategy=init_to_value(values=start)), num_warmup=1000,
               num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), X, heat)
    for name, values in zip(names, run.get_samples()["beta"].T[1:]):
        low, mid, high = np.quantile(values, [0.05, 0.5, 0.95])
        print(f"  {name}: {mid:+.1f} °C per °C ({low:.1f} to {high:.1f})")


print("the Atlantic alone"), effects(["Atlantic"], atlantic)
print("both"), effects(["Atlantic", "globe"], atlantic, globe)

# made-up series that are as slow as the Atlantic: its waves, each started at a random time
rng = np.random.default_rng(0)
waves = np.abs(np.fft.rfft(atlantic - atlantic.mean()))
turns = np.exp(2j * np.pi * rng.random((2000, len(waves))))
slow = np.fft.irfft(waves * turns, len(atlantic))
noise = rng.standard_normal(slow.shape)
for name, series in (("slow", slow), ("noise", noise)):
    r = np.array([np.corrcoef(s, heat)[0, 1] for s in series])
    print(f"{name}: {100 * np.mean(np.abs(r) > 0.227):.0f} % pass a test at 5 %")
```
:::

(xev-far-drivers-wiggles)=
### What if you don't know about the globe?

We were lucky. We knew what the Atlantic was hiding, so we could put it in. What if you don't know?

Then you should at least know how easy it is for *any* slow series to look good. So we make some up. We take the waves that the AMO is made of and let each of them start at a random time. That gives a series that's as slow as the Atlantic and has nothing to do with anything. We do this 200 times, and ask each of them about the hottest day in Madrid:

::::{figure}
:label: fig-xev-far-wiggles

:::{anywidget} figures/far.mjs
:css: figures/start.css

{
  "figure": "wiggles",
  "alt": "Above, the hottest day of each year in Madrid with a made-up slow series laid over it, which seems to follow the dots. Below, the gains of 200 made-up series on hidden years: for slow ones they go from minus 2 to plus 13 nats, and 54 percent gain more than 2. For noise, and for slow series next to the globe, most lose a bit, and only 2 in 100 gain more than 2"
}
:::

Press the button a few times. Then switch to noise, and to slow series next to the globe.
::::

| 200 made-up series | Pass a test at 5 % | Gain more than 2 nats on hidden years |
|---|--:|--:|
| as slow as the Atlantic | **61 %** | **54 %** |
| pure noise | 4 % | 2 % |
| as slow as the Atlantic, next to the globe | — | 2 % |

Read the first line again. **More than half of the series that mean nothing pass the test, and hidden years don't help.** If a slow series runs through 2 of 8 waves of the record, it also runs through the hidden years between them.

The usual test counts 75 independent years. But the maxima of Madrid drift, and so does the series. Two things that drift have only a handful of chances to disagree. The number to have in mind isn't 75, it's how often the driver has swung. For the AMO that's about once.

The last line tells you what to do. As soon as the globe is in, the maxima have no drift left, and the slow series have nothing to hold on to. So it's enough if *one* of the two is quick. That's why the Pacific was easier to judge: autumn rain doesn't drift.

(xev-far-drivers-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-far-drivers-a1), years can be shuffled | the maxima drift, like the heat | slow series that mean nothing pass | take the drift out first, or compare with made-up slow series |
| the list of tries is complete | you forgot the ones you did last week | $p$ is too small | write the list down before |
| the link is always there | the winds that carry it change | the halves disagree | fit the halves, [let the effect move](#xev-ch10) |
| one driver, one cause | something else moves with it | a second column takes the effect away | add the column |

We only searched one index. With twenty of them the price goes up again, and [7.5](#xev-which-covariates) works that out.

(xev-far-drivers-which)=
## Which one to use

| You have | Use |
|---|---|
| a quick driver, one season, one lag | the GEV with its column, as in 7.2 |
| a quick driver, and you don't know when it works | the search, against shuffled years |
| a slow driver and slow maxima | never the driver alone. Put the globe next to it |
| a link that passed everything | cut the record in two, before you tell anybody |

If you remember one thing: **a far-away driver has to beat the best of all the things you tried, and it has to do it twice.**

Next, in [7.4](#xev-harmonics), comes a driver that nobody has to search for, and that never fails: the season.

(xev-far-drivers-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$ | a year, from 1951 to 2025 | $\mathbb{N}$ | — |
| $\ell$ | the lag, from the end of the season back | $\mathbb{N}$ | months |
| $x_{t - \ell}$ | the driver of year $t$, so many months earlier, a mean of three months | $\mathbb{R}$ | °C |
| $\mu_t$ | location of the GEV in year $t$ | $\mathbb{R}$ | mm or °C |
| $\beta_0$, $\beta_1$ | the level, and the effect of the driver | $\mathbb{R}$ | mm, mm / °C |
| $s_j$ | the score of try $j$: a season and a lag | $\mathbb{R}_{\geq 0}$ | — |
| $p$ | the chance to do as well without a link | $\mathbb{R}_{\geq 0}$ | — |

:::

:::{dropdown} Words

- **Teleconnection**: a link between the weather of two places that are far apart.
- **ENSO**: the swing of the tropical Pacific between warm (El Niño) and cold (La Niña), every 2 to 7 years.
- **AMO**: the slow warming and cooling of the North Atlantic over decades. Here it still has the warming of the globe in it.
- **Lag**: how long the driver comes before what it drives.
- **Shuffle test**: compare the real score with the scores after the years are put in random order.
- **Confounding**: two drivers move together, and one gets the credit of the other.
- **Nat**: the unit of a log-probability with the natural logarithm. A difference of 2.3 nats is a factor of ten.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-drivers/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-drivers). We acknowledge the E-OBS dataset and the data providers in the ECA&D project. Niño 3.4 is that of NOAA's Physical Sciences Laboratory, and the Atlantic is ERSST v5 of its National Centers for Environmental Information.
