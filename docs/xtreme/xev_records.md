---
title: "9.3 · Records: how often should one fall?"
subtitle: "Extremes and events · attribution and records"
short_title: "9.3 Records"
description: "A heat record makes the news as if it proved something. But records fall in any climate, and it's known exactly how often: in year k with a chance of 1/k. Seville's hottest day of the year has set 4 records in 75 years, when 4.9 were due, so by that count nothing happened. Then we ask each date of the calendar, and get 71 hot records and 13 cold ones in five years, with 25 of each due. We'll see why the one is nearly blind and the other isn't, and what a drift does to the rule."
label: "xev-records"
date: "2026-12-30"
keywords: ["extreme values", "records", "record statistics", "record-breaking", "exchangeability", "Rényi", "climate change", "hot and cold records", "Gumbel", "softmax", "drift", "statistical power", "Seville", "Iberia", "NOAA", "GHCN-Daily", "E-OBS"]
abbreviations:
  GEV: generalised extreme-value distribution
  GMST: global mean surface temperature
  NOAA: National Oceanic and Atmospheric Administration
  E-OBS: daily maps of Europe, made from the readings of weather stations
---

+++ {"part": "abstract"}

In [9.1](#xev-probability-ratio) and [9.2](#xev-intensity) we needed a law, a fit and two climates. Here we only count. In a climate that stands still, year $k$ of a record beats all before it with a chance of exactly $1/k$, whatever the law is. So we know how many records are due, and any surplus is news. We count Seville's: 4 in 75 years of yearly maxima, where 4.9 are due. The climate warmed, and the count doesn't see it. We work out why (it would catch a warming like Seville's in only 9 of 100 cases), and then find a count that does see it, by asking all 365 dates and comparing hot with cold. At the end we give the climate a drift and get a formula for how often records will fall in it. It's a softmax.

+++

(xev-records-problem)=
## The problem

"Hottest day ever measured!" It sounds like proof of something. But think of the first year of any weather station. Its hottest day is a record. The second year breaks it half of the time. **Records fall in any climate.** They only get rarer with time.

So the question isn't "did a record fall?" It's: **do more of them fall than should?** And for that we have to know how many should.

### Running example: Seville

We take the highest temperature of every day at Seville's airport, from NOAA's archive [@menne2012], for the whole years from 1951 to 2025. It's the station of [1.1](#xev-hottest-day), three years longer.

::::{figure}
:label: fig-xev-records-years

:::{anywidget} figures/records.mjs
:css: figures/start.css

{
  "figure": "years",
  "alt": "Every daily maximum in Seville from 1951 to 2025 in grey, with the hottest day of each year in black. Four of them are orange, because they were records: 43.2 degrees in 1951, 44.3 in 1958, 45.2 in 1965 and 46.6 in 1995. An orange staircase shows the line to beat, and nothing has crossed it since 1995"
}
:::

The hottest day of each year, and the four times that it was a record. Point at a year.
::::

The records fell in 1951, 1958, 1965 and 1995. Then 30 years of nothing. Does that mean that Seville isn't warming? We know from [8.1](#xev-linear-trend) that it is.

(xev-records-idea)=
## The idea

**ELI5: the tallest in the queue.** People come into a room one after another, in no particular order. What's the chance that number 10 is the tallest so far? One of the ten is the tallest, and it's as likely to be the last one as any other. So it's 1 in 10. You don't have to know how tall people are, or how much they differ. You only need to know that the order says nothing.

A climate that stands still is such a queue of years. And if the taller people tend to come later, because the children were sent in first, then records fall too often. That's our test.

:::{prf:algorithm} Counting records
:label: xev-records-alg

**Input:** a value for each year, in order.

1. Mark each year that beats all before it.
2. Add up how many are due, $1/k$ for year $k$ ([Step 1](#xev-records-step-1)).
3. Ask how far from that luck alone would take you ([Step 2](#xev-records-step-2)).
4. If one series can't tell, count many ([Step 3](#xev-records-step-3)).

**Output:** how many times as many records fell as were due.
:::

(xev-records-model)=
## From a queue to a count

(xev-records-step-1)=
### Step 1: One in $k$

:::{prf:assumption} The order says nothing
:label: xev-records-a1
:enumerator: A1

The values of the years come from one law, and no year knows of the others. (It's enough if every order of the years is as likely as any other. Then they're called *exchangeable*.)
:::

:::{prf:assumption} No ties
:label: xev-records-a2
:enumerator: A2

Two years never have exactly the same value.
:::

Then the largest of the first $k$ years is in any of the $k$ places with the same chance:

$$
\Pr(\text{year } k \text{ is a record}) = \frac{1}{k}
$$ (xev-records-eq-one)

No location, no scale, no shape. It holds for heat, for rain, for stock prices, for the loss of a random search over hyperparameters. The number of records $N$ in $n$ years is then on average

$$
\mathbb{E}[N] = \sum_{k=1}^{n} \frac{1}{k} \approx \ln n + 0.58
$$ (xev-records-eq-mean)

That grows very slowly. In 75 years **4.9** are due, in 1,000 years 7.5.

::::{dropdown} Who found this, and why the records don't know of each other

This is an old result of Rényi's, and there's a whole book on it [@arnold1998]. It has a second half that's less obvious: whether year $k$ is a record says nothing about whether year $k + 1$ is one. Why? That number 10 is the tallest so far tells you something about its height, but nothing about how the first nine were ordered among themselves. So the records behave like independent coins with the chances $1, \frac{1}{2}, \frac{1}{3}, \dots$, and

$$
\mathrm{Var}[N] = \sum_{k=1}^{n} \frac{1}{k} \left( 1 - \frac{1}{k} \right)
$$

For 75 years the standard deviation is 1.8. The whole law of $N$ comes from adding the coins one by one, a few lines of code below.
::::

(xev-records-step-2)=
### Step 2: Four, where 4.9 are due

::::{figure}
:label: fig-xev-records-counting

:::{anywidget} figures/records.mjs
:css: figures/start.css

{
  "figure": "counting",
  "alt": "Two sets of bars for the number of records in 75 years. For a climate that stands still they peak at 4 and 5, with 21 percent each. For one that warms like Seville's they peak at 5 and 6 with 20 percent each, and overlap with the first ones nearly everywhere. A dashed line marks Seville, with 4"
}
:::

How many records you get in 75 years, by luck.
::::

A climate that stands still brings four or fewer records in 44 % of the cases. So Seville's count is completely normal. Even a bit low.

Now look at the orange bars. For them we drew 20,000 records of 75 years from the law of [9.1](#xev-probability-ratio-step-1), with Seville's own warming in it, 1.6 °C for each degree of the globe (0.7 to 2.5). They bring 5.8 records on average. **One more than without any warming.** You'd have to see nine to be suspicious (a climate that stands still gets there in 3 % of the cases), and that happens in 9 % of them. Fit a straight line to the same maxima, with a test that's just as strict, and it finds the warming in 83 %.

Why is the count so blind? It throws nearly everything away. Of 75 values it only keeps who beat whom, and in fact only the few that mattered at the front. After the first decades the line to beat is so high that a year needs a lot of luck, and a warming of 0.025 °C each year hardly helps it.

:::{important} Results · one series of maxima
"No record for 30 years" isn't a sign of a climate that stands still, and one new record isn't a sign of a warming one. For a single series, [fit a trend](#xev-linear-trend) and don't count.
:::

:::{dropdown} Code: how many are due, and how many came

```python
import numpy as np

# the hottest day of each year in Seville from 1951 to 2025, °C (NOAA GHCN-Daily, SPE00120512)
y = np.array([float(v) for v in """
43.2 41.7 40.7 42.3 41.3 40.5 42.6 44.3 43.1 40.8 40.8 43.2 40.5 41.2 45.2 41.0 44.6 43.0 39.8 42.4
40.0 38.8 41.6 42.2 44.0 42.6 38.4 44.0 42.6 41.8 43.0 43.4 40.4 42.4 42.6 40.8 40.4 42.6 44.8 42.0
44.4 43.2 42.4 43.9 46.6 42.2 39.7 41.2 41.2 41.8 40.5 40.3 45.2 44.3 42.6 43.6 42.9 41.2 42.0 42.5
42.0 45.9 42.8 40.6 42.9 44.8 43.6 44.5 40.8 43.2 44.9 44.8 43.7 42.2 44.9
""".split()])


def fell(y):
    """Whether each year beats all before it. The first one does."""
    best = np.maximum.accumulate(y)
    return np.r_[True, y[1:] > best[:-1]]


def many_records(chances):
    """The law of the number of records: add the coins one by one."""
    law = np.ones(1)
    for p in chances:
        law = np.convolve(law, [1 - p, p])
    return law


n = len(y)
due = 1 / np.arange(1, n + 1)
law = many_records(due)
print("records in", (1951 + np.flatnonzero(fell(y))).tolist())
print(f"{fell(y).sum()} came, {due.sum():.1f} are due, give or take {np.sqrt((due * (1 - due)).sum()):.1f}")
print(f"so few or fewer: {100 * law[: fell(y).sum() + 1].sum():.0f} %")

# what if the climate warms? A Gumbel, with and without Seville's drift of 0.016 scales a year
rng = np.random.default_rng(0)
for drift in (0.0, 0.016):
    made = rng.gumbel(size=(20000, n)) + drift * np.arange(n)
    count = np.array([fell(m).sum() for m in made])
    # the formula of Step 4: a softmax of the locations
    weight = np.exp(drift * np.arange(n))
    print(f"drift {drift}: {count.mean():.1f} records on average, the formula says {(weight / weight.cumsum()).sum():.1f}")
```

With the drift that's 5.5 records, and not the 5.8 of the text. The Gumbel is simpler than Seville's law, and [Step 4](#xev-records-step-4) says what the difference does.
:::

(xev-records-step-3)=
### Step 3: Ask every date

One series brings one count. But we have more than one series. The first of January has its own warmest afternoon, and so has the second. So keep a separate record for each of the 365 dates (without 29 February). In year $k$ then $365/k$ hot records are due, and just as many *cold* ones, the coolest afternoons of their date.

::::{figure}
:label: fig-xev-records-dates

:::{anywidget} figures/records.mjs
:css: figures/start.css

{
  "figure": "dates",
  "alt": "A field of dots with the year from 1951 to 2025 along the bottom and the date from January to December down the side. Each dot is a record of its date, orange for hot and blue for cold. On the left they are dense and mixed. To the right they thin out, the blue ones much faster than the orange ones, and in the last ten years five of six are orange"
}
:::

Every date's records in Seville. Orange is the warmest afternoon so far on this date, blue the coolest. (The first year isn't shown: there everything is a record.)
::::

You don't need a test to see it. On the left the colours are mixed. On the right there are few blue ones left.

| Years | Due | Hot records | Cold records | Hot for each cold one |
|---|--:|--:|--:|--:|
| 1961 to 1980 | 389 | 351 | 400 | 0.9 |
| 1981 to 2000 | 184 | 232 | 133 | 1.7 |
| 2001 to 2010 | 66 | 82 | 48 | 1.7 |
| 2011 to 2020 | 56 | 102 | 30 | 3.4 |
| **2021 to 2025** | **25** | **71** | **13** | **5.5** |

In 2025 there were 18 hot records and not a single cold one. The comparison of hot with cold is the best part. Both are due equally often, so you don't even need $1/k$. In the United States they found about two records of the warmest day for each one of the coldest night in the 2000s [@meehl2009].

#### But the dates aren't independent

It's tempting to say: 25 due, 71 came, and the standard deviation is about 5, so that's nine of them away. No! If the 14th is a record, the 15th of the same heatwave is probably one too. Neighbouring dates share their weather, and 365 dates are worth far fewer.

So let the data tell us. Put the 75 years in a random order, but keep each year whole, with all its heatwaves in it. The warming is gone then, and the weather is still there. Count again, and do it 2,000 times.

::::{figure}
:label: fig-xev-records-pieces

:::{anywidget} figures/records.mjs
:css: figures/start.css

{
  "figure": "pieces",
  "alt": "For five periods, how many times as many records fell as are due. Hot records rise from 0.9 in 1961 to 1980 to 2.8 in 2021 to 2025, and lie far above the grey band of years in a random order in the last two periods. Cold records fall from 1.0 to 0.5, and lie near or below the lower edge of their band from 1981 on"
}
:::

The records that came, for each one that's due. The grey bars hold 90 % of the random orders.
::::

For 2021 to 2025 the random orders give between 10 and 43 hot records. That's a wide range, much wider than the coins would say. And 71 is still far outside. The ratio of hot to cold lies between 0.3 and 2.8 for them, and we have 5.5.

There's a small trap in the ties as well. The thermometer reads tenths of a degree, and 112 times an afternoon was *exactly* as warm as the record of its date. We don't count those, so a few records less than $365/k$ are due (24.2 in place of 25.0 in the last five years). The random orders have the same ties in them, so they know.

(xev-records-step-4)=
### Step 4: Give it a drift

What happens to $1/k$ when the climate warms? For one law there's a beautiful answer. Take a [Gumbel](#xev-gumbel) whose location goes up by $\beta$ each year, with a fixed scale $\sigma$.

The maximum of many Gumbels with one scale is again a Gumbel, and each year adds to it with the weight $e^{\mu_s / \sigma}$. So the chance that the last one is the largest is its share of the weights:

$$
\begin{aligned}
\Pr(\text{year } t \text{ is a record}) &= \frac{e^{\mu_t / \sigma}}{\sum_{s \le t} e^{\mu_s / \sigma}} \\
&= \frac{1 - e^{-\beta / \sigma}}{1 - e^{-t \beta / \sigma}}
\end{aligned}
$$ (xev-records-eq-drift)

**That's a softmax**, with the locations as logits and the scale as the temperature. (It's the Gumbel trick that you may know from sampling a category in a neural network.) With $\beta = 0$ all weights are equal, and we're back at $1/t$. With any $\beta > 0$ something new happens: for large $t$ the denominator goes to 1, and the chance *stops falling*.

$$
\Pr(\text{record}) \to 1 - e^{-\beta / \sigma} \approx \frac{\beta}{\sigma}
$$ (xev-records-eq-limit)

::::{figure}
:label: fig-xev-records-drift

:::{anywidget} figures/records.mjs
:css: figures/start.css

{
  "figure": "drift",
  "alt": "The chance that a year is a record against the years since the record began, on a logarithmic axis. Without a drift it falls as one over t, to 1.3 percent in year 75. With the drift of Seville's hottest day it falls nearly as fast at first and then levels off, and is 2.3 percent in year 75. With the drift of the globe's mean it stays at 22 percent"
}
:::

The formula, for a Gumbel. Move the drift, or pick one of the two real ones.
::::

**In a warming climate records don't run out.** And what counts isn't the warming but the warming *for each unit of noise*. Two examples:

- **Seville's hottest day of the year** goes up by 0.016 of its scale each year. The formula gives a record in year 75 a chance of 2.3 % instead of 1.3 %. But Seville's law isn't a Gumbel, it has a [ceiling](#xev-weibull) (its shape is −0.20). There the years crowd together below the end, and a small shift counts for more: with the same drift it's 3.7 % in year 75, and in the long run a record every 29 years. Still rare. That's why we saw nothing.
- **The mean temperature of the globe** has gone up by 0.25 of its scale each year since 1975, because it has so little noise. Formula: 22 % a year, or 11 records in 51 years. Without a drift 0.3 were due in these years, since its record starts in 1850. It had **15** [@vose2021].

It's the usual story of signal and noise. It's also why you'd look at the mean sea level of the globe, and not at one tide gauge, if you wanted to see records fall.

(xev-records-test)=
## Does it hold?

### Said in 2000, for the 25 years after

It's the end of 2000. For each date we take its records until then, a line on the globe from the years until then (2.1 °C for each degree, on average over the dates), and the weather of the 31 days round it. Then we ask how often the old record falls in the later years, with the temperature that the globe really had.

| Records of the dates, 2001 to 2025 | Foreseen, no warming | Foreseen, with the warming | Came |
|---|--:|--:|--:|
| hot | 138 | 328 | **255** |
| cold | 151 | 84 | **91** |

It got the direction right, and the cold ones very well. But it overshot the hot ones by nearly a third. Most of that comes from the line: with all 75 years it's 1.7 °C for each degree, not 2.1, and with that line, which nobody had in 2000, the forecast would have been 277. Fifty years don't know a slope better than that. And we gave no range here, so take the 328 as a guess and not as a promise.

### The next one

When will the 46.6 °C of 1995 fall? "One in 76" is the answer for a record of any height. But we know how high this one is, so a law can do better:

| The chance of more than 46.6 °C | In 2026 | Within ten years |
|---|--:|--:|
| a law that stands still | 0.9 % (0.1 to 3.4) | 9 % (1 to 30) |
| a law that moves with the globe, in the climate of 2025 | **5 % (1 to 13)** | **41 % (13 to 74)** |

(Why is the moving one more than the 2.3 % of the formula? The ceiling makes it 3.7, as we saw. The rest is the globe, which warms faster now than on average since 1951.)

By October 2026 the hottest day of the year had 44.0 °C. No record.

(xev-records-map)=
## Everywhere in Iberia

Turn the question round. The hottest day since 1950, in which year did it come? If the climate stands still, each of the 76 years has the same chance, so the last five should hold 7 % of the cells.

::::{figure}
:label: fig-xev-records-map

:::{anywidget} figures/records.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia in cells of 0.25 degrees, coloured by the year of the hottest day since 1950. Most of the map is dark orange, 2021 or later. Paler patches with older records lie in the Pyrenees, around Seville and Portugal's south, and in parts of the centre and the southeast"
}
:::

The year of the hottest day since 1950, in the E-OBS maps [@cornes2018]. Tap a cell.
::::

They hold **60 %**. The last ten years hold 73 %, where 13 % are due. How much of that could be luck? A lot more than you'd think, because one heatwave breaks the records of half of the peninsula at once: the years 2021 and 2022 alone hold 44 % of the cells. With the years in a random order the last five hold up to 25 % of the cells in 95 of 100 cases. So 60 % is far out, but the 997 cells aren't 997 witnesses.

A cell has had 7.0 records on average, and 4.9 are due (3.4 to 6.4 with the years in a random order).

(xev-records-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-records-a1), one law | the climate warms | more hot records, fewer cold ones | that's the signal, {eq}`xev-records-eq-drift` |
| [A1](#xev-records-a1), one law | the *noise* grows | more hot **and** more cold ones | compare the two sides |
| [A1](#xev-records-a1), one law | the station moved, or has a new thermometer | a burst of records in one year | look at the neighbours |
| [A1](#xev-records-a1), years don't know of each other | slow cycles, as in the globe's mean with El Niño | records in clusters | shuffle blocks of years |
| [A2](#xev-records-a2), no ties | rounded values | too few records | shuffle: it has the same ties |
| the series counts as one | dates of one week, cells of one heatwave | ranges that are far too narrow | shuffle whole years |

And one that's not in the table: when a record starts matters. Begin in a cold decade, and you'll get many hot records. A station that opened in 1995, the year of the 46.6 °C, would still wait for its second one.

(xev-records-which)=
## Which one to use

| You want | Use |
|---|---|
| to know if one series has a trend | a [trend fit](#xev-linear-trend), not records |
| to see a change without any model | hot against cold records, over many dates or places |
| the chance of the next record | [a law that moves](#xev-moving-levels) |
| to know what the warming did to one event | [9.1](#xev-probability-ratio) and [9.2](#xev-intensity) |
| to explain climate change to your family | the picture with the orange and the blue dots |

How far does a record go beyond the old one? That's the next question. In Seville the hot records of 2021 to 2025 beat the old ones by 1.25 °C on average, and 0.92 (0.66 to 1.24) would be normal. That's a weak sign, just at the edge. For large heatwaves the margins depend on how *fast* it warms, not on how much it has warmed [@fischer2021].

If you remember one thing: **a record needs a "due". It's 1 in $k$, and a drift turns it into a softmax.**

(xev-records-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $k$, $t$, $s$ | number of a year, from the start of the record | $\mathbb{N}$ | year |
| $n$ | how many years there are | $\mathbb{N}$ | year |
| $N$ | number of records in $n$ years | $\{1, \dots, n\}$ | — |
| $\mu_t$, $\sigma$ | location in year $t$, and scale | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C |
| $\beta$ | drift of the location | $\mathbb{R}$ | °C / year |
| $\beta / \sigma$ | drift for each unit of noise | $\mathbb{R}$ | 1 / year |

:::

:::{dropdown} Words

- **Record**: a value that beats all before it. The first one always is.
- **Exchangeable**: every order of the values is as likely as any other.
- **Due**: how many records a climate that stands still brings on average.
- **Shuffling the years**: a random order of whole years. It takes out a trend and keeps the weather inside a year.

:::

The counts, the checks and the drawing code are in GeoBench, in [`reports/xev-two-climates/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-two-climates). The days of Seville are from NOAA's GHCN-Daily. We acknowledge the E-OBS dataset and the data providers in the ECA&D project (<https://www.ecad.eu>). The global temperature is NOAAGlobalTemp 6.1.
