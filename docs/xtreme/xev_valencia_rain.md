---
title: "24.2 · Valencia, October 2024: the rain's return level"
subtitle: "Extremes and events · Capstones"
short_title: "24.2 Valencia, October 2024"
description: "On 29 October 2024 the gauge of Turís caught 710.8 mm, more than twice as much as any gauge near València had seen before. How rare was that? One reasonable fit says once in 19,000 years, and another once in 8 million. The 100-year level hardly moves. We show why, what the event itself does to the fit, how to put it in without fooling yourself, and what 31 gauges can say that one can't."
label: "xev-valencia-rain"
date: "2026-12-31"
keywords: ["extreme values", "Valencia", "València", "Turís", "October 2024", "DANA", "rain", "return period", "return level", "generalised Pareto", "peaks over threshold", "selection bias", "stopping rule", "extrapolation", "AEMET", "pyrox-xtreme"]
abbreviations:
  GPD: generalised Pareto distribution
---

+++ {"part": "abstract"}

On 29 October 2024 the gauge of Turís, some 20 km west of the city of València, caught 710.8 mm of rain. In the 75 years before, no gauge within 100 km of the city had seen more than 297 mm in a day. We fit one law to the rain of 31 gauges and ask how rare that was. With the event in the data it's once in 54,000 years, with a range from 6,000 to 2 million. With the record until 2023 it's once in 4 million. Neither is worth much, and we show why. But the same fits agree on what an engineer needs: the rain of 100 years is about 200 to 240 mm at this gauge, whatever we do with the event. We also show what happens when a storm *makes* you study a record: on made data its chance comes out three times too high, and 1.4 times if you leave it out or tell the law why you are looking.

+++

(xev-valencia-rain-problem)=
## The problem

Imagine a tide gauge with twenty years of data. Surges of 60 cm, 80 cm, once 95. Then one night it reads 2.30 m. You check the instrument, and it's fine. Your phone rings, and somebody asks: once in how many years?

That's the situation in València. The storm of 29 October 2024 killed more than 200 people, most of them downstream of where the rain fell. The question of the return period came the next morning, and people gave numbers. **What can the data say about a value that far above the record? Should the event itself be in the fit? And is there a question that we can answer?**

### Running example: 31 gauges round the city

We take AEMET's gauges within 100 km of the city that have at least 8 years of data, and for each month the wettest day. That's 8,350 months from 1950 to 2025.

::::{figure}
:label: fig-xev-valencia-rain-gauges

:::{anywidget} figures/valencia_rain.mjs
:css: figures/start.css

{
  "figure": "gauges",
  "alt": "Map of 31 gauges within 100 kilometres of València, as circles whose area is the rain of the wettest day in October 2024. Turís has by far the largest with 710.8 millimetres, then Utiel with 215.2 and Chelva with 174.6. The gauges in the city itself had little. A second view shows the highest day on record"
}
:::

Tap a gauge, then look at the records.
::::

Turís lies in the hills west of the city, and in the city itself it hardly rained. In [23.4](#xev-station-or-cell) we saw that the reanalysis ERA5 has 79 mm there. Here's all that the gauge knew before:

::::{figure}
:label: fig-xev-valencia-rain-record

:::{anywidget} figures/valencia_rain.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "The wettest day of each month at the gauge of Turís from 2008 to 2025. All months but one are at 165 millimetres or below. October 2024 stands alone at 710.8"
}
:::

198 months, and one of them.
::::

(xev-valencia-rain-idea)=
## The idea

**ELI5: the tall stranger.** You've measured the children in your school, and you have a good curve for their heights. Then a basketball player walks in. You can ask your curve how rare a child of 2.20 m is, and it'll give you a number with many zeros. But the number says little about basketball players. It says how far you've stretched your curve.

A tail law is a curve that may be stretched, that's what it's made for. But it stretches well only a bit beyond the data. From 300 mm to 710 mm is no longer a bit.

:::{prf:algorithm} A return period for a value far above the record
:label: xev-valencia-rain-alg

**Input:** monthly maxima of many gauges, one event.

1. One tail for all gauges, each in units of its own line ([Step 1](#xev-valencia-rain-step-1)).
2. Fit it with the event, without it, and with the record from before it ([Step 2](#xev-valencia-rain-step-2)).
3. Ask the same question in other reasonable ways, and see which answers stay ([Step 3](#xev-valencia-rain-step-3)).
4. If the event is why you're here, tell the likelihood ([Step 4](#xev-valencia-rain-step-4)).
5. Ask for the whole network, too ([Step 5](#xev-valencia-rain-step-5)).

**Output:** a level that you can build with, and an honest "we don't know" for the rest.
:::

(xev-valencia-rain-steps)=
## Step by step

(xev-valencia-rain-step-1)=
### Step 1: One tail for 31 gauges

One gauge with 17 years can't say anything about a tail, so we pool, as in [12.2](#xev-pooling). Each gauge $s$ gets a line $u_s$, the height that 90 % of its months stay below. It's 49 mm at Turís. What goes above, we count in units of the line:

:::{prf:assumption} The gauges share a tail, up to a size
:label: xev-valencia-rain-a1
:enumerator: A1

$$
\begin{aligned}
e = \tfrac{y - u_s}{u_s} &\sim \mathrm{GPD}(\sigma_m,\, \xi) \\
\log \sigma_m &= \log\sigma + \delta\, [\text{autumn}]
\end{aligned}
$$

for every month with $y > u_s$. Months pass the line with one rate in autumn, September to November, and another in the rest of the year.
:::

It's the GPD of [5.1](#xev-gpd) and the rate of [5.3](#xev-rate-and-tail), with a season. In autumn months pass the line in 19 % of the cases, in the rest of the year in 7 %, and they pass it 1.5 times as far (1.2 to 1.8).

841 months lie above their lines. But that's not 841 pieces of evidence, since one storm wets ten gauges. We compare how much the years scatter with what 841 independent values would do, and let each one count for 0.44 [@chandler2007]. It's the same correction as in [23.2](#xev-every-cell). Without it all ranges here would be a third too narrow.

(xev-valencia-rain-step-2)=
### Step 2: With the event, and without it

Uses [Step 1](#xev-valencia-rain-step-1).

::::{figure}
:label: fig-xev-valencia-rain-curves

:::{anywidget} figures/valencia_rain.mjs
:css: figures/start.css

{
  "figure": "curves",
  "alt": "Return period against the wettest day in a year at the gauge of Turís, on a logarithmic scale, for three fits. The two until 2025 agree up to about 150 millimetres, the one until 2023 lies a bit apart, and then they open like a fan. At 710.8 millimetres the fit with the event says 54,000 years, the fit without it 370,000, and the record until 2023 4 million"
}
:::

Move along the curves. Where do the three part?
::::

| The data | shape $\xi$ | once in 100 years | 710.8 mm: once in |
|---|--:|--:|--:|
| until 2025, with the event | 0.10 (0.03 to 0.18) | 240 mm (213 to 279) | 54,000 years (6,000 to 2 million) |
| until 2025, without it | 0.06 (−0.01 to 0.14) | 225 mm (204 to 254) | 370,000 years (19,000 to 190 million) |
| until 2023 | 0.04 (−0.03 to 0.12) | 200 mm (181 to 227) | 4 million years (57,000 to over 100 million) |

One value out of 841 changes the period by a factor of seven. And yet it changes the 100-year level by 15 mm. (The third row also has another line, since the wet years 2024 and 2025 aren't in it. That's why it's lower still.)

So who's right? Look at the last column again, at the ranges. They cover two and a half powers of ten and more. **The fit isn't wrong, it's telling us that it doesn't know.** The middle number is what people quote, and it's the least useful thing in the row.

(xev-valencia-rain-step-3)=
### Step 3: Ask it fifteen ways

Uses [Step 2](#xev-valencia-rain-step-2).

A range covers what the data leave open *if the law is right*. It says nothing about the choices that came before. So we make them differently: other lines, a wider prior for the shape, the event in or out.

::::{figure}
:label: fig-xev-valencia-rain-answers

:::{anywidget} figures/valencia_rain.mjs
:css: figures/start.css

{
  "figure": "answers",
  "alt": "Fifteen fits as dots with ranges. For the return period of 710.8 millimetres the middle answers go from 19,000 to 7.7 million years, a factor of 410. For the 100-year height they go from 195 to 241 millimetres, a factor of 1.2"
}
:::

Switch between the two questions.
::::

The same fifteen fits. One question gets answers that differ by a factor of 410, the other by a factor of 1.2. It's easy to see why. With 8,350 months from 31 gauges, once in 100 years lies about where the data end. A level there is nearly read off. The return period of 710 mm is the other way round: you go up to a height where nothing is, and ask the curve.

:::{prf:remark}
:label: xev-valencia-rain-rem

A level at a given period is stable, and a period at a given height is not. The curve is nearly flat, so a small step in height is a giant step in years.
:::

That's also why the literature seems to disagree. One study puts such rain *somewhere in the basin of the Júcar* at once in 130 ± 40 years [@perezdegregorio2026]. Our own pages said 17,000 at the gauge in [13.4](#xev-level-maps) and 10,000 in [23.4](#xev-station-or-cell). Somewhere in a basin is not at this gauge, other data give another tail, and no two of these numbers are as far apart as our own fifteen.

(xev-valencia-rain-step-4)=
### Step 4: You came because of the storm

Uses [Step 2](#xev-valencia-rain-step-2).

Without October 2024 nobody would be reading a page about Turís. That's a problem for the fit. If you only ever study a gauge after something terrible, then the terrible thing is in your data for sure, not by chance.

How bad is it? Take 400 made records with a known tail. In each, the last value is a storm so large that only one record in ten has one. It's the reason for the study. Then fit:

::::{figure}
:label: fig-xev-valencia-rain-chosen

:::{anywidget} figures/valencia_rain.mjs
:css: figures/start.css

{
  "figure": "chosen",
  "alt": "Three ways to fit 400 made records that end with a storm. With the storm in the data and nothing else said, the fitted chance of such a storm is 3.2 times the true one, and the 90 percent range holds the truth in 81 percent of the records. Leaving the storm out gives 1.4 times and 97 percent, and so does telling the law why the storm is there"
}
:::

Look at both views.
::::

With the storm in, its chance comes out three times too high, so it looks too common. You can leave it out. Then you throw away the best information you have, and in our records that costs little. Or you keep it and *say why it's there*. Divide the likelihood by the chance that somebody looks:

$$
L(\sigma, \xi) = \frac{\prod_i p(y_i \mid \sigma, \xi)}{P(y > y_\text{news} \mid \sigma, \xi)}
$$ (xev-valencia-rain-eq-news)

Below is the chance of a storm that makes the news, above $y_\text{news}$. If the law makes such storms likely, then having one is no surprise, and it earns less for it. It's the same trick as in [20.2](#xev-on-off), where a source of methane is on the list only because somebody saw it once.

For Turís, the news starts somewhere between 300 and 500 mm. With 300 the event comes once in 83,000 years, and with 500 once in 140,000. That lies between "in" and "out", as it should. All of this moves the answer by a factor of seven at most, though, and the range in each row is far wider than that. Nice to have, but the correction isn't our main problem here.

:::{dropdown} Code: with the storm, without it, and with the reason

The gauges of AEMET can't be shared as a link, but the long record of València can. It has a storm of its own: 262.6 mm on 1956's wettest day.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import gpd_log_prob, gpd_log_survival, gpd_survival

jax.config.update("jax_enable_x64", True)

# the wettest day of each month in València, mm (GHCN-Daily, tenths of a mm)
url = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/SP000008416.csv.gz"
names = ["id", "date", "what", "value", "m", "quality", "s", "hour"]
rows = pd.read_csv(url, names=names, dtype={"value": float, "hour": str}, low_memory=False)
rows = rows[(rows.what == "PRCP") & rows.quality.isna()]
rain = pd.Series(rows.value.values / 10, pd.to_datetime(rows.date.astype(str))).sort_index().loc["1950":"2024"]
top = rain.resample("MS").max().dropna()
event = top.max()
print(f"{len(top)} months, the storm: {event:.1f} mm on {rain.idxmax():%d %B %Y}")

rest = top.drop(top.idxmax())
line = rest.quantile(0.9)  # the event doesn't move its own line
over = jnp.asarray(top[top > line].values / line - 1)
is_event = over == over.max()


def model(over, weight, asked):
    """`weight` 0 leaves the event out; `asked` is the height at which somebody starts a study."""
    scale = numpyro.sample("scale", numpyro.distributions.LogNormal(-0.7, 1.0))
    shape = numpyro.sample("shape", numpyro.distributions.Normal(0.1, 0.1))
    logs = gpd_log_prob(over, scale, shape)
    numpyro.factor("storms", jnp.where(is_event, weight, 1.0) @ jnp.where(jnp.isfinite(logs), logs, -1e6))
    if asked is not None:
        chance = gpd_log_survival(asked / line - 1, scale, shape)
        numpyro.factor("reason", jnp.where(jnp.isfinite(chance), -chance, 0.0))


def answer(weight, asked=None):
    run = MCMC(NUTS(model, init_strategy=init_to_value(values={"scale": 0.7, "shape": 0.1})),
               num_warmup=500, num_samples=2000, num_chains=2, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), over, weight, asked)
    s = run.get_samples()
    # storms over the line in a year, then over a height
    many = 12 * (len(over) - 1 + weight) / len(top)
    p = lambda z: many * np.asarray(gpd_survival(z / line - 1, s["scale"], s["shape"]))
    z = np.linspace(line, 1500, 3000)
    level = np.array([z[np.argmax(many * np.asarray(gpd_survival(z / line - 1, a, b)) < 0.01)]
                      for a, b in zip(s["scale"][::20], s["shape"][::20])])
    return np.quantile(1 / np.maximum(p(event), 1e-9), [0.5, 0.05, 0.95]), np.quantile(level, [0.5, 0.05, 0.95])


for name, how in (("in", (1.0,)), ("left out", (0.0,)), ("in, and asked at 200 mm", (1.0, 200.0))):
    years, level = answer(*how)
    print(f"{name}: once in {years[0]:,.0f} years ({years[1]:,.0f} to {years[2]:,.0f}), "
          f"1 in 100 years: {level[0]:.0f} mm ({level[1]:.0f} to {level[2]:.0f})")
```
:::

(xev-valencia-rain-step-5)=
### Step 5: At this gauge, or at any?

Uses [Step 1](#xev-valencia-rain-step-1).

"Once in 100 years" is meant for one gauge. But the news doesn't come from one gauge. It comes from the one that had it worst. How often does *some* gauge near València pass its own 100-year height?

::::{figure}
:label: fig-xev-valencia-rain-network

:::{anywidget} figures/valencia_rain.mjs
:css: figures/start.css

{
  "figure": "network",
  "alt": "Bars for the years 2009 to 2025: how rare the rarest rain was at any of the gauges, for that gauge. Most are between 10 and 100 years. 2019, 2023 and 2024 pass 100"
}
:::

October 2024 at Turís isn't counted here.
::::

In 3 of 17 years, about once in six, although on average only 29 gauges were running. The rain of a hundred years is on the news twice in a decade, and nothing is wrong with that. It's always somewhere else.

(xev-valencia-rain-check)=
## Does it hold?

Hide every eighth year, fit the rest, and look at the hidden ones. That's 483 whole years at all the gauges, without the event:

| | should be | is |
|---|--:|--:|
| gauge-years above their 1-in-10 height | 10 % | 11.6 % (8.4 to 15.4) |
| above their 1-in-100 height | 1 % | 1.2 % (0.2 to 2.5) |

So nothing speaks against the law where it can be checked, up to 200 or 300 mm. (For the 1-in-100 height that's six cases, so it isn't a strict test.) Nothing here checks it at 710. Nothing can, with 700 gauge-years.

And maybe [A1](#xev-valencia-rain-a1) just doesn't hold up there. The storm of October 2024 stood in one place for hours and rained itself out. It could be that such storms are a kind of their own, with their own law, and the 840 other values above the line know nothing about them. I can't show that with one storm. But it would be the kind of thing that makes "once in 54,000 years" wrong by a factor of a hundred.

What we *can* say is that it was possible. A record that has never seen 300 mm isn't a reason to believe that 700 can't come.

(xev-valencia-rain-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-valencia-rain-a1), one tail | storms of a rare kind | one value that stands alone | a mixture, if you have several of them. Else say so |
| [A1](#xev-valencia-rain-a1), one size per gauge | hills that catch the rain | gauges that pass too often | [a field for the size](#xev-three-fields) |
| the climate stands still | warmer air, warmer sea | the newest years pass too often | [a covariate](#xev-warming), and more years. We haven't tried it here |
| you'd have looked anyway | the event is the reason | its chance is too high | the [reason](#xev-valencia-rain-eq-news) in the likelihood |

(xev-valencia-rain-which)=
## Which one to use

| Your question | Take |
|---|---|
| how much must a drain carry once in 100 years? | the level: 240 mm in a day (213 to 279), with the event in |
| how rare was 710.8 mm? | "Far beyond what 76 years can tell. More than some thousand years, if the law holds." |
| how large a flood should we be ready for? | the event itself. It happened. Move it over other valleys and see |
| was it the climate? | not from this record. Physics and models, for example that warmer air holds 7 % more water for each degree |

If you remember one thing: **the 100-year level is a measurement. The return period of a storm at twice the record is a guess with a formula.**

Next: [24.3](#xev-marine-heatwaves), where the climate changes so fast that the extreme becomes the usual.

(xev-valencia-rain-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y$ | wettest day of a month | $\mathbb{R}_{\ge 0}$ | mm |
| $u_s$ | the line of gauge $s$ | $\mathbb{R}_{>0}$ | mm |
| $\sigma_m$ | scale of the excess in month $m$, in lines | $\mathbb{R}_{>0}$ | — |
| $\delta$ | what autumn adds to its logarithm | $\mathbb{R}$ | — |
| $\xi$ | shape | $\mathbb{R}$ | — |
| $y_\text{news}$ | from here on somebody studies the record | $\mathbb{R}_{>0}$ | mm |
| $L$ | likelihood | $\mathbb{R}_{\ge 0}$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seven-cases/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seven-cases). The rain is from AEMET. All ranges are 90 % ranges.
