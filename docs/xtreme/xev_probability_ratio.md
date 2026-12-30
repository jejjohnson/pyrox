---
title: "9.1 · How much more likely? The probability ratio"
subtitle: "Extremes and events · attribution and records"
short_title: "9.1 The probability ratio"
description: "On 14 August 2021 Madrid had 42.2 °C, the hottest day of its record. Did the warming of the globe do that? We take one fitted law, put two climates into it and divide the two chances. If only the location of the law moves, the warming made such a day more than 100 times as likely, and if its scale moves too, at least twice. For most draws there's no ratio at all, since the old climate never gets there. We check the method on made-up records that end with a record, and on 25 years that it hadn't seen."
label: "xev-probability-ratio"
date: "2026-12-30"
keywords: ["extreme values", "attribution", "extreme event attribution", "probability ratio", "risk ratio", "fraction of attributable risk", "counterfactual", "non-stationary GEV", "global warming", "GMST", "heatwave", "selection bias", "Madrid", "Iberia", "E-OBS", "NumPyro", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GMST: global mean surface temperature
  E-OBS: daily maps of Europe, made from the readings of weather stations
  NUTS: No-U-Turn Sampler
  PR: probability ratio
  FAR: fraction of attributable risk
---

+++ {"part": "abstract"}

After each heatwave somebody asks: was that climate change? For a single day there's no yes or no. But there is a number. We take the law of [7.1](#xev-warming), whose location follows the temperature of the globe, and ask it twice for the chance of the same day: once in the climate of the event, and once in a climate without the warming. The hottest day of Madrid's record, 42.2 °C in August 2021, comes once in 9 years in the first one. In the second one it practically never comes, so the ratio of the two has no upper limit, and what we can say is "more than 100 times as likely", if the warming moves only the location. If it moves the scale too, all that's left is "at least twice". We'll see why heat often gives answers like these, what goes wrong when you study an event *because* it was a record, and that a ratio stated in the year 2000 would have been about right, on average, for the 25 years after it.

+++

(xev-probability-ratio-problem)=
## The problem

On 14 August 2021 Spain measured the highest temperature of its history, 47.6 °C in La Rambla near Córdoba ([AEMET](https://aemetblog.es/2022/08/02/14-de-agosto-de-2021se-batio-el-record-de-temperatura-mas-alta-registrada-en-espana/)). On the same day the cell of Madrid had 42.2 °C, more than on any other day since 1950.

The next morning a journalist calls. **Was that climate change?**

You can't answer that one. There were hot days before, and no single day carries a label. It's like a sailor who smokes and gets ill: maybe he would have got ill anyway. But over many sailors you can say how much more often the smokers get ill. So we change the question to one with an answer: **how much more likely did the warming make a day like this?**

### Running example: the hottest day of Madrid's record

The heat is that of [7.1](#xev-warming): E-OBS maps of the highest temperature of each day from 1950 to 2025 [@cornes2018], in the cell of Madrid, and later in all 997 cells of Iberia. The globe is NOAA's global mean surface temperature [@vose2021], as a mean over four years, counted from 1850 to 1900. In 2021 it stood at 1.11 °C. All ranges are 90 % ranges.

::::{figure}
:label: fig-xev-probability-ratio-event

:::{anywidget} figures/probability_ratio.mjs
:css: figures/start.css

{
  "figure": "event",
  "alt": "Every daily maximum in the cell of Madrid from 1950 to 2025 in grey, with the hottest day of each year in black. The yearly maxima rise from about 37 degrees to about 41. One of them, 42.2 degrees on 14 August 2021, is orange, and a dashed line at its height shows that no other day reaches it"
}
:::

The event, among 76 years of days. Point at another year to see its hottest day.
::::

(xev-probability-ratio-idea)=
## The idea

**ELI5: a loaded die.** Somebody throws a six, and you suspect that the die is loaded. This one six proves nothing. But suppose you know the die well: it shows a six in one throw out of two, and a fair one in one out of six. Then you can say "with this die a six is three times as likely". And of all the sixes you'll see with it, two out of three wouldn't have been there with a fair die.

The warming loaded the die. We've only ever thrown the loaded one, though. Nobody has a record of Madrid in 2021 without the warming. So the fair die has to come out of a model, and that's what makes attribution hard.

The good news is that we already have the model. In [7.1](#xev-warming) the location of the GEV follows the globe. Put in today's globe and you get today's die. Put in the globe of 1850 to 1900, and you get the fair one.

:::{prf:algorithm} The probability ratio
:label: xev-probability-ratio-alg

**Input:** the maximum of each year, the warming of the globe, and an event: a height $z$ in the climate $x_1$.

1. Fit one law to all years, with a location that follows the globe ([Step 1](#xev-probability-ratio-step-1)).
2. Ask it for the chance of the event in the climate $x_1$, and in the climate without the warming ([Step 2](#xev-probability-ratio-step-2)).
3. Divide, for each draw of the posterior ([Step 3](#xev-probability-ratio-step-3)).
4. Report what you're sure of: the low end of the range ([Step 4](#xev-probability-ratio-step-4)).

**Output:** "at least so many times as likely".
:::

(xev-probability-ratio-model)=
## From a law to a ratio

(xev-probability-ratio-step-1)=
### Step 1: One law for both climates

It's the law of [7.1](#xev-warming-step-1). With $y_t$ the hottest day of year $t$ and $x_t$ the warming of the globe,

$$
\begin{aligned}
y_t &\sim \mathrm{GEV}(\mu(x_t), \sigma, \xi) \\
\mu(x) &= \beta_0 + \beta_1 \, x
\end{aligned}
$$ (xev-probability-ratio-eq-model)

:::{prf:assumption} The law moves, and keeps its form
:label: xev-probability-ratio-a1
:enumerator: A1

The globe moves the location along a straight line. The scale $\sigma$ and the shape $\xi$ are the same in every climate.
:::

:::{prf:assumption} The world without the warming
:label: xev-probability-ratio-a2
:enumerator: A2

It's the same law with $x = 0$. So the only thing that's different in it is the temperature of the globe, and what follows from it.
:::

[A2](#xev-probability-ratio-a2) hides two jumps. First, $x = 0$ lies outside the data: in 1950 the globe was at 0.12 °C. That's a small jump. Second, and more important, this says "the warming" and not "humans". For the last step you need climate models, which can be run without our emissions. They say that nearly all of it is us: 1.07 °C (0.8 to 1.3) of the 1.06 °C between 1850–1900 and 2010–2019 [@ipcc2021]. And if the city around the station grew at the same time as the globe warmed, the line can't tell them apart.

(xev-probability-ratio-step-2)=
### Step 2: The same day in two climates

The event is "the hottest day of the year has $z$ or more". It's important to say *or more*. The chance of exactly 42.23 °C is zero in any climate.

$$
\begin{aligned}
p(z, x) &= 1 - \exp\left( -a^{-1/\xi} \right) \\
a &= 1 + \xi \, \frac{z - \mu(x)}{\sigma}
\end{aligned}
$$ (xev-probability-ratio-eq-chance)

$p_1 = p(z, x_1)$ is the chance in the climate of the event, the *factual* one, and $p_0 = p(z, 0)$ in the *counterfactual* one. (With a negative $\xi$, $a$ can fall below zero. Then $z$ lies above the upper end of the law, and the chance is zero. Remember that one.)

::::{figure}
:label: fig-xev-probability-ratio-worlds

:::{anywidget} figures/probability_ratio.mjs
:css: figures/start.css

{
  "figure": "worlds",
  "alt": "Two bell-shaped curves of the same form over the hottest day of the year in Madrid. The blue one, without the warming, is centred near 36.6 degrees and ends near 41. The orange one, for the climate of 2021, is centred near 40.5. A dashed line marks 42.2 degrees: a tenth of the orange curve lies to its right, and nothing of the blue one"
}
:::

Move the event, and the climate that you compare with. (The curves use the median of each number.)
::::

| In the climate of 2021 | Chance in one year | Comes once in |
|---|--:|--:|
| 40 °C or more | 70 % (54 to 83) | 1.4 years (1.2 to 1.8) |
| 41 °C or more | 39 % (25 to 54) | 2.6 years (1.9 to 4.0) |
| **the event, 42.2 °C or more** | **11 % (4 to 21)** | **9 years (5 to 23)** |

So the hottest day in 72 years wasn't that special for its own climate. **A record isn't always a rare event. It can also be a common event of a climate that hasn't been here before.**

(xev-probability-ratio-step-3)=
### Step 3: Divide

$$
\mathrm{PR} = \frac{p_1}{p_0} \, ,
\qquad
\mathrm{FAR} = 1 - \frac{1}{\mathrm{PR}}
$$ (xev-probability-ratio-eq-ratio)

PR is the *probability ratio*, or risk ratio: how many times as likely. FAR is the *fraction of attributable risk* [@allen2003; @stott2004]. It's our two sixes out of three: among many such days in today's climate, the share that wouldn't have come without the warming. A PR of 3 is a FAR of 67 %, and a PR of 100 one of 99 %. They say the same thing. But a FAR of 99 % sounds like "we're 99 % sure that it was climate change", and it doesn't mean that. I'd use PR.

Do the division for each draw of the posterior, and then take the median and the range. Both chances of a draw come from the same four numbers, and only the division inside of a draw knows about it.

| | Without the warming, once in | Times as likely, at least | Median | FAR, at least |
|---|--:|--:|--:|--:|
| 40 °C or more | 300 years (42 to no limit) | **28** | 210 | 96.5 % |
| 41 °C or more | 190,000 years (160 to no limit) | **65** | 70,000 | 98.5 % |
| the event, 42.2 °C or more | never (1,000 to no limit) | **150** | no limit | 99.4 % |

("At least" is the low end of the 90 % range, so we're 95 % sure of it.) "No limit" isn't a figure of speech here. In 76 % of the draws the climate without the warming practically never gets to 42.2 °C, by which I mean less than once in a million years. Mostly the chance is exactly zero, and then you divide by zero.

::::{figure}
:label: fig-xev-probability-ratio-draws

:::{anywidget} figures/probability_ratio.mjs
:css: figures/start.css

{
  "figure": "draws",
  "alt": "A histogram of the probability ratio of the event over the draws, on a logarithmic axis. The draws that have a ratio spread thinly from about 10 to 200,000. One tall bar at infinity holds the other 76 percent"
}
:::

The ratio of each draw, for the event.
::::

:::{dropdown} Code: the fit, and the two climates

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


def model(y):
    at_middle = numpyro.sample("at_middle", dist.Normal(37.0, 8.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 5.0))
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    location = at_middle + slope * (x - middle)
    numpyro.sample("tops", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


start = init_to_value(values={"at_middle": 38.0, "slope": 0.0, "scale": 1.7, "shape": 0.0})
run = MCMC(NUTS(model, init_strategy=start), num_warmup=1000, num_samples=2000, num_chains=4,
           chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
s = run.get_samples()

event, now = 42.2, 1.11  # °C, and the warming of the globe in 2021


def period(height, warming):
    """How many years between two of them, for each draw: infinite if this climate never gets there."""
    location = s["at_middle"] + s["slope"] * (warming - middle)
    return np.asarray(nonstationary_return_period(height, location, s["scale"], s["shape"]))


def ends(v):
    """The low end, the median and the high end, all of them values of the list: a mean with infinity is no use."""
    return np.quantile(v, [0.05, 0.5, 0.95], method="inverted_cdf")


for height in (40.0, 41.0, event):
    with_it, without = period(height, now), period(height, 0.0)
    ratio = without / with_it  # p1 / p0 = T0 / T1
    print(f"{height} °C: once in {ends(with_it).round(1)} years, without the warming {ends(without).round(0)}")
    print(f"   {ends(ratio)[0]:.0f} times as likely at least, median {ends(ratio)[1]:.3g},",
          f"attributable at least {100 * (1 - 1 / ends(ratio)[0]):.1f} %")
```

`nonstationary_return_period` gives $T = 1/p$ for each draw, so PR is $T_0 / T_1$. NUTS takes other draws than our fits, and here the maxima are rounded to 0.1 °C. So the last digits differ, most of all for the event, where the low end comes out between about 160 and 210.
:::

(xev-probability-ratio-step-4)=
### Step 4: Say what you're sure of

Why is there no upper limit? Look at the shape. Madrid's is −0.24 (−0.36 to −0.08), and a negative shape has a [ceiling](#xev-weibull), at $\mu(x) - \sigma / \xi$. Without the warming it's at 41.3 °C (40.0 to 50.2), and the event is above it. In 2021 the ceiling was at 45.2.

As long as only the location moves, the shape decides how PR behaves when you ask for hotter events:

| Shape | What PR does as $z$ goes up | For example |
|---|---|---|
| $\xi < 0$, a ceiling | goes to infinity | heat |
| $\xi = 0$ | settles at $e^{\beta_1 (x_1 - x_0) / \sigma}$. With Madrid's slope and scale that's 27 | some winds |
| $\xi > 0$, a heavy tail | goes back to 1 | rain, if only its location moved |

::::{figure}
:label: fig-xev-probability-ratio-height

:::{anywidget} figures/probability_ratio.mjs
:css: figures/start.css

{
  "figure": "height",
  "alt": "The probability ratio against the height of the event from 38 to 43 degrees, on a logarithmic axis. The median rises from 6 to infinity at 41.1 degrees. The low end of the range rises slowly, from 4 at 38 degrees to about 150 at 42.2. If the scale moves too, the low end stays between 3 and 9 until 41 degrees and falls to 2 at the event"
}
:::

Move the event. The purple line is the number to report.
::::

**So a PR belongs to a height, not to a place.** "Climate change made heat in Madrid 150 times as likely" is wrong. For 40 °C it's at least 28 times, and for 38 °C at least 4.

Three ways to write it down, from bad to good:

- "The median is infinite." True for this model, and nobody can use it. It hangs on where exactly the ceiling lies, which 76 years [don't tell you](#xev-weibull).
- "580 times as likely." That's the chance averaged over the draws, for each climate, and then divided: 11.6 % by 0.02 %. It's always finite, but the 0.02 % come from the few draws with the heaviest tails. It looks exact and isn't.
- **"More than 100 times as likely."** The low end of the range, rounded down. It asks nothing of the ceiling. And why not 150? With other random draws the low end lies between 140 and 170, and with maxima rounded to 0.1 °C between 160 and 200. The first digit is all you have, and only if you trust the law. That's next.

The people who do this for a living end up at the same kind of sentence. For the heat of April 2023 in Spain, Portugal, Morocco and Algeria they said "at least 100 times more likely" ([Carbon Brief](https://www.carbonbrief.org/western-mediterranean-heatwave-almost-impossible-without-climate-change/)), and their protocol is the one that we follow here, with climate models on top [@philip2020].

(xev-probability-ratio-breaks-model)=
#### And if the scale moves too?

Switch the figure to "the scale moves too". In [7.1](#xev-warming-step-4) hidden years liked a scale that shrinks with the warming a bit better. With it the event was rarer, once in 26 years (8 to 160), and the low end falls from 150 to **2**. Two! Both laws fit the 76 years well, and for the event itself they're far apart.

Look at 40 °C instead: at least 28 with one law, and at least 9 with the other. Still not the same, but the message is. So before you tell the journalist a number, try a second law, and if the event is out where the laws disagree, say something about a milder one.

(xev-probability-ratio-test)=
## Does it hold?

### You only looked because it was a record

Nobody studies an ordinary summer. The study starts *because* the last value was extreme, and then this value goes into the fit. That's like measuring waves until a huge one comes, and then stopping. Your record ends with a huge wave, and so you'll think that they're common.

Some leave the event out. But then you throw away the one value that says most about the tail. In between there's an honest way [@miralles2023]: keep it, but tell the likelihood why there's a study at all. We *know* that the last year beat all others. So divide the likelihood of the whole record by the chance of that:

$$
\begin{gathered}
\frac{\prod_{t=1}^{n} f_t(y_t)}{\Pr(Y_n > \text{all others})} \\
\Pr(Y_n > \text{all others}) = \int f_n(y) \prod_{t<n} F_t(y) \, dy
\end{gathered}
$$ (xev-probability-ratio-eq-stopped)

$f_t$ and $F_t$ are the density and the distribution function of year $t$. The integral has one dimension, so a sum over 24 points does it.

We make records of 76 years with a known law and keep 400 of those that end with their hottest year:

| Trend | The last year is… | Its chance, against the truth | Truth in the range |
|--:|---|--:|--:|
| weak, 1.5 °C per °C | in the fit | 1.3 times | 89 % |
| | left out | 0.9 times | 90 % |
| | in, with {eq}`xev-probability-ratio-eq-stopped` | 1.2 times | 89 % |
| like Madrid's, 3.5 | in the fit | 1.0 times | 86 % |
| | left out | 0.8 times | 86 % |
| | in, with {eq}`xev-probability-ratio-eq-stopped` | 1.0 times | 85 % |

With the event in the fit you believe that it's more common than it is, and without it, less. Without it, 1 % of the fits even say that the thing which just happened is impossible. The correction did surprisingly little. Why? Take a climate without a trend. Then each of the $n$ years has the same chance to be the highest, $1/n$, whatever the scale and the shape are. So dividing by it changes nothing. All that the correction can do is doubt the trend a bit, since a rising climate makes it likelier that the last year wins. With a strong trend the whole question hardly matters, and all three ranges are a bit too narrow, 85 or 86 % in place of 90.

And the low end of PR, the number that we'd report? With the weak trend it was below the truth in 96 to 98 % of the records with a finite truth, and 95 % was the promise. With a trend like Madrid's the true ratio has no limit in any of the 400 records, so there we can't check it.

What would a study in the week after 14 August 2021 have said, with only the years until then? Once in 9 years (4 to 27) with the event, 11 years (5 to 40) without it, and 9 years (4 to 28) with the correction. The low end of PR would have been about 120, 120 and 70. All of them say "a lot more likely". **For Madrid the choice of the law matters far more than what you do with the event.**

### Said in 2000, and what came

A ratio is a claim about how often things happen. So let's test it like one. It's the end of 2000. In each of the 997 cells we fit the law on the years until then, and take as the event the level that comes once in 10 years in the mean climate of 1950 to 2000. Then we feed in the temperature that the globe really had, and count.

::::{figure}
:label: fig-xev-probability-ratio-ahead

:::{anywidget} figures/probability_ratio.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Bars for each year from 1950 to 2025 with the share of the 997 cells that passed their level. Most are below 10 percent until 1977. After 2000 they jump between 0 and 88 percent, and from 2021 they are all near 70 or above. A blue line, foreseen by fits that end in 2000, rises from 7 percent to 25 in 2000 and 59 in 2025, through the middle of the bars"
}
:::

The share of the cells in which the year passed its level.
::::

| Years that pass the level | Foreseen | Came |
|---|--:|--:|
| 1950 to 2000 | 11.7 % | 9.7 % |
| 2001 to 2025 | 40.9 % | 41.2 % |
| so it became more frequent by a factor of | **3.5** | **4.2** |

That's a good result on average, for a fit that hadn't seen those years. In pieces it's less good: until 2012 it foresaw too many (32 % against 26 %), and after that too few (49 % against 56 %). So don't read the 41 against 41 as "exact to 1 %". Neighbouring cells share their summers, and 25 years with a few enormous ones (2012, 2022, 2023) are really not many. It's also an easy event. For events like that of 2021 no such test exists, and there won't be one: you'd have to wait for the climate of 1900 to bring one.

(xev-probability-ratio-map)=
## Everywhere in Iberia

In each cell we take the day that comes once in 100 years *in the climate of 2025*, and ask how much the warming had to do with it.

::::{figure}
:label: fig-xev-probability-ratio-map

:::{anywidget} figures/probability_ratio.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia in cells of 0.25 degrees. The colour is how many times as likely, at least, the warming made the day that comes once in 100 years today. Most of it is orange, darkest in the west along the border of Spain and Portugal, around Madrid, in the northeast and near Valencia, where it is 1,000 or more. About 50 cells are blue, below 1, most of them in the Pyrenees and the north, and some near Lisbon and in the south"
}
:::

Tap a cell.
::::

| A day that comes once in 100 years in 2025 | How hot | Times as likely, at least |
|---|--:|--:|
| Lisbon | 42.1 °C | 1.7 |
| Seville | 47.4 °C | 4.4 |
| Bilbao | 42.9 °C | 14 |
| Barcelona | 45.4 °C | 23 |
| Madrid | 44.2 °C | 770 |

In 95 % of the cells we're sure that the warming made it more likely, and in 74 % by a factor of ten or more. In the middle cell it's at least 31 times.

:::{warning}
The colours jump a lot from cell to cell, much more than the climate does. The low end of a ratio depends on how well a cell knows its own ceiling, and each cell is alone here. A dark cell isn't a place that warmed more, but one where the old climate surely couldn't do it. For "where did it warm most" use the map of [7.1](#xev-warming-map), or the change in degrees of [9.2](#xev-intensity).
:::

(xev-probability-ratio-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-probability-ratio-a1), same scale | hot years get more, or less, variable | two laws with a very different low end | report the smaller one, or a milder event |
| [A1](#xev-probability-ratio-a1), a straight line | dust and smoke cooled the 1970s | one slope before, another one after | [a bend](#xev-warming-step-4), [a smooth curve](#xev-splines) |
| [A2](#xev-probability-ratio-a2), only the globe differs | a city grew around the station, or the station moved | a fine fit, and a wrong cause | a rural station, neighbours, climate models |
| the event was picked beforehand | it's in the news because it's extreme | the fit finds it too common | {eq}`xev-probability-ratio-eq-stopped` |
| one place, one day | you also picked the worst place, and the worst number of days | the ratio grows with your freedom | say what you'd study before it happens |

The last line has no formula here. If you're free to choose between one day and five, Madrid and Seville, heat and drought, you'll find something with a huge ratio. A protocol that fixes it beforehand is worth more than a better likelihood.

(xev-probability-ratio-which)=
## Which one to use

| You want | Use |
|---|---|
| a sentence for the news | "at least … times as likely", with the height and the climate |
| the share of such days that the warming brought | FAR, at least … % |
| to compare two places | not PR. Take the [change in degrees](#xev-ch9) |
| rain, or anything with a heavy tail | PR works, and is usually far smaller than for heat |
| to know if it was *humans* | climate models too, with and without our emissions |

If you remember one thing: **attribution is one law and two climates. For heat the ratio often has no upper end, so report the lower one.**

A ratio that can be infinite is a strange way to measure something. There's a second question with a calmer answer: not "how much more often", but "how many degrees hotter was this day because of the warming?" That's [9.2](#xev-intensity).

(xev-probability-ratio-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest day of year $t$ | $\mathbb{R}$ | °C |
| $x_t$ | warming of the globe since 1850 to 1900, a mean of four years | $\mathbb{R}$ | °C |
| $x_1$, $x_0$ | the climate of the event, and the one without the warming, $x_0 = 0$ | $\mathbb{R}$ | °C |
| $\mu(x)$ | location of the GEV in climate $x$ | $\mathbb{R}$ | °C |
| $\beta_0$, $\beta_1$ | location for $x = 0$, and degrees here for each degree of the globe | $\mathbb{R}$ | °C, °C / °C |
| $\sigma$, $\xi$ | scale and shape | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $z$ | height of the event | $\mathbb{R}$ | °C |
| $p_1$, $p_0$ | chance that a year passes $z$, with and without the warming | $[0, 1]$ | — |
| $\mathrm{PR}$ | probability ratio, $p_1 / p_0$ | $[0, \infty]$ | — |
| $\mathrm{FAR}$ | fraction of attributable risk, $1 - 1/\mathrm{PR}$ | $(-\infty, 1]$ | — |

:::

:::{dropdown} Words

- **Factual, counterfactual**: the climate that we have, and the one that we'd have if one thing were different.
- **Attribution**: saying how much of the chance, or of the size, of an event is due to one cause.
- **Practically never**: a chance below one in a million in a year.
- **Selection**: you look at data because of what's in them. Then they aren't a fair sample any more.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-two-climates/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-two-climates). We acknowledge the E-OBS dataset and the data providers in the ECA&D project (<https://www.ecad.eu>). The global temperature is NOAAGlobalTemp 6.1.
