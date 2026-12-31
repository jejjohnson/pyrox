---
title: "24.7 · Portugal's fire season"
subtitle: "Extremes and events · Capstones"
short_title: "24.7 A fire season"
description: "It's 1 June, and the fire season of Portugal begins. How many fires will it bring, where do ten teams go each morning, and how many hectares can burn? We put the rate, the size and the drifting level of chapters 21 and 22 together, forecast ten seasons from the years before them, and then look at 2017, which the record doesn't hold."
label: "xev-fire-season"
date: "2026-12-31"
keywords: ["wildfire", "fire season", "seasonal forecast", "Gaussian process", "space-time point process", "resource allocation", "burned area", "Portugal", "ERA5", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

[Chapter 21](#xev-ch21) and [chapter 22](#xev-ch22) built the parts: where fires start, on which days, and how large they get. Here somebody has to plan a season with them. On 1 June we say how many fires will come by the end of September, for ten seasons, each from the years before it. The calendar alone is off by a factor of 2, and a level that drifts from year to year brings that to 1.9, with a range you can use. If you knew the weather of the whole summer, it would be 1.6. Then ten teams go out each morning. **Send them out every day, and they stand where 27 % of the hectares burn. Save their days for the bad mornings, with up to 30 teams out at once, and it's 51 %, with two thirds of the team days.** The weather and the last days help you to pick the place. They help more if you may also pick the day, and send more teams on it. And in 2017 more than 200,000 ha burned in October, when the season was over.

+++

(xev-fire-season-problem)=
## The problem

It's 1 June, and you run the fire service of a country. You have to answer three questions, and each belongs to another person in the room.

- The one with the budget: **how many fires will this season bring?**
- The one with the trucks: **I have ten teams. Where do they stand tomorrow morning?**
- The minister: **can it get as bad as 2003, or worse?**

We have a good rate for each place and day, and a law for the size. But none of the pages of [chapter 22](#xev-ch22) answers these three. They scored fires one by one, and told us on the way that the rate expects far too many in some years. A season is a sum, and in a sum such errors don't cancel.

You know this from the ocean. A good model of the eddies tells you where the water is warm tomorrow. The mean temperature of the basin next year is another question, and a small bias that you never saw in the maps decides it.

This is the last page of the chapter, so its question comes back, too: what belongs in the data? Here it's hidden in a word that nobody questions, "season".

### Running example: fifteen seasons

These are the fires of a hectare or more from [22.1](#xev-space-time-rate), with the weather of ERA5 in 193 boxes. We take June to September, 2001 to 2015.

::::{figure}
:label: fig-xev-fire-season-seasons

:::{anywidget} figures/fire_season.mjs
:css: figures/start.css

{
  "figure": "seasons",
  "alt": "Fires from June to September in each year from 2001 to 2015. They fall from 5,615 in 2001 to 1,092 in 2008, rise to about 3,100 in 2009, 2010 and 2013, and 617 came in 2014. The number expected from the weather stays between 2,097 and 4,416, below the fires up to 2005 and above them afterwards. The calendar is flat at about 3,040"
}
:::

Compare the line with the bars, first on the left and then on the right. Here the rates are fitted to all fifteen years, so their total is right.
::::

The weather goes up and down with the fires in the last ten seasons. But it's too low in each of the first five, and too high in each one after. In 2001 there were 2.2 times as many fires as the weather says, and in 2014 only 0.3 times. That's the level that [22.1](#xev-space-time-rate) stumbled over. For a single day it's a nuisance. For a season it's the main thing.

(xev-fire-season-idea)=
## The idea

**ELI5: the ice cream van.** How many will you sell this summer? Last summer tells you a lot, since the town hasn't changed much. After June you know even more. The weather forecast tells you which days to have more ice on board. It says little about the whole summer. And where should the van stand? By the beach, as always. But if you may choose *when* to drive out, you stay at home when it rains, and when it's hot you borrow two more vans. You sell nearly twice as much, with less petrol.

:::{prf:algorithm} A season, from the first day to the last
:label: xev-fire-season-alg

**Input:** the rate for each place and day, the law of the size, and the counts of earlier seasons.

1. Expect a number for each month, from the calendar or from the weather ([Step 1](#xev-fire-season-step-1)).
2. Compare it with what came in earlier months. The log of that ratio is a Gaussian process ([Step 2](#xev-fire-season-step-2)).
3. Condition on what you've seen, and draw the months that are left ([Step 3](#xev-fire-season-step-3)).
4. For each box and morning, multiply the rate, what came lately, and the mean size. Send the teams where it's highest, or call them when it passes a line ([Step 4](#xev-fire-season-step-4)).

**Output:** a range for the season, and a place for each team.
:::

(xev-fire-season-steps)=
## Step by step

(xev-fire-season-step-1)=
### Step 1: What the rate expects

The rate is the one of [22.1](#xev-space-time-rate), an inhomogeneous point process in space and time with a map, a clock for each place, and the weather of the day. We add the six running means of rain and thirst that did as well as the water stores of [22.5](#xev-space-time-ode). For a month $k$ of the year $y$ add it up over all boxes $b$ and days $t$:

$$
E_{yk} = \sum_{b} \sum_{t \in k} \lambda_{bt}
$$

We make two of these. One has only the map and the clock: that's the calendar, and you know it on 1 June. The other one has the weather, which you *don't* know on 1 June. We keep it to see what a perfect weather forecast would be worth.

One rule for everything on this page: all numbers in the forecast of a season are learnt from the years before it. So 2006 learns from five years, and 2015 from fourteen. A few *choices* had seen more. The width of the map, the running mean of Step 4 and the kind of size law were picked in chapter 22 on 2001 to 2010, and the running means of the weather were compared with their rivals on 2011 to 2015. So our seasons know a little too much.

(xev-fire-season-step-2)=
### Step 2: A level that drifts

:::{prf:assumption} The level is a Gaussian process
:label: xev-fire-season-a1
:enumerator: A1

Let $n_{yk}$ be the fires that came in the month $k$ of the year $y$. Then

$$
z_{yk} = \log \frac{n_{yk} + \tfrac12}{E_{yk} + \tfrac12}
$$

is a Gaussian process with mean 0 and

$$
\begin{aligned}
\operatorname{cov}(z_{yk}, z_{y'k'}) ={}& \sigma_d^2\, e^{-|y - y'| / \ell} + \sigma_s^2\, \mathbb{1}[y = y'] \\
&+ \sigma_m^2\, \mathbb{1}[y = y', k = k'] .
\end{aligned}
$$
:::

Three parts: a slow drift with a memory of $\ell$ years, something that a season shares, and something that each month has for itself. It's the smallest cousin of the field in [22.6](#xev-space-time-gp), with the whole country as one point and the month as its step.

The four numbers come from the likelihood of the earlier months, with a weak prior. With 14 years to learn from, the drift has a size of 0.64 and remembers 4.8 years, a season adds 0.27, and a month 0.50. So one standard deviation of a season's level is a factor of 2, and a month has another 1.6 for itself. Don't read much into the 4.8 years. The prior was put round 5, and fifteen years say little about it.

(xev-fire-season-step-3)=
### Step 3: Forecast, and correct

A Gaussian process is easy to condition: given the months you've seen, those that are left are Gaussian again. Draw them, put them back on the rate, and draw the fires:

$$
n_{yk} \sim \operatorname{Poisson}\big(E_{yk}\, e^{z_{yk}}\big)
$$

On 1 July you do it again with June in the data.

::::{figure}
:label: fig-xev-fire-season-ahead

:::{anywidget} figures/fire_season.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Forecasts of the fires from the first of a month to the end of September for the seasons 2006 to 2015, with a dot for what came. On 1 June 2014 the range is 1,201 to 6,353 and 617 came. On 1 August 2014 it is 395 to 1,810 and 377 came"
}
:::

Look at 2014, and move from 1 June to 1 August.
::::

:::{dropdown} Code: the season of 2014, told on the first of each month

```python
import numpy as np

rng = np.random.default_rng(0)
# fires of a hectare or more in mainland Portugal, June to September, from 2001 on
came = np.array("""
729 812 1611 2463  602 1867 2427 635  714 881 1866 971  560 1672 529 801  756 1502 2315 772
333 556 1461 505  66 186 426 601  89 217 457 329  142 292 968 1760  126 869 1736 450
394 619 709 489  97 338 344 862  216 376 1501 1019  109 131 264 113  248 496 672 331
""".split(), float).reshape(15, 4)
years, names = np.arange(2001, 2016), ["June", "July", "August", "September"]
drift, memory, season, own = 0.55, 4.2, 0.2, 0.5  # of the log of came over expected

y = 2014
past = years < y
expected = came[past].mean(0)  # a small calendar: the mean of each month in earlier years
z = np.log(came / expected)
year, month = np.repeat(years, 4), np.tile(np.arange(4), 15)
same = year[:, None] == year
K = drift**2 * np.exp(-np.abs(year[:, None] - year) / memory)
K += season**2 * same + own**2 * np.eye(len(year))

for first in range(4):
    know = (year < y) | ((year == y) & (month < first))
    want = (year == y) & (month >= first)
    A = np.linalg.solve(K[np.ix_(know, know)], K[np.ix_(know, want)]).T
    mean = A @ z.ravel()[know]
    cov = K[np.ix_(want, want)] - A @ K[np.ix_(know, want)]
    level = np.exp(rng.multivariate_normal(mean, cov, 20_000))
    count = rng.poisson(expected[first:] * level).sum(1)
    low, middle, high = np.quantile(count, [0.05, 0.5, 0.95])
    print(f"1 {names[first]}: {middle:.0f} ({low:.0f} to {high:.0f}), came: {came[years == y][0, first:].sum():.0f}")
```

It prints about 2,760 (1,170 to 6,490) on 1 June, and about 820 (380 to 1,720) on 1 August, where 617 and 377 came. June and July had few fires, so the level goes down. The page's own run has a finer calendar and says 851 (395 to 1,810) on 1 August.
:::

(xev-fire-season-step-4)=
### Step 4: What a box is worth this morning

A team stands in one box for one day, and a box is some 20 by 28 km. Where should it stand? Where you expect the most hectares:

$$
v_{bt} = \lambda_{bt}\; r_{bt}\; \mathbb{E}[\,\text{size} \mid b, t\,]
$$ (xev-fire-season-eq-worth)

$\lambda$ is the rate with the weather of that day. The last factor is the mean of the size law of [22.2](#xev-space-time-marks), with the land and the weather in it. In between is what the last days say,

$$
r_{bt} = \frac{0.3 + \text{came}}{0.3 + \text{expected}} ,
$$

where both count the fires near by up to yesterday, with weights that fade over 20 km and 5 days. That's the running mean that tied with the field in [22.6](#xev-space-time-gp).

Look at what happened to Step 2. The level of the season multiplies all boxes by the same number, so it can't change which box is best this morning. **What matters most for the budget doesn't matter for where the trucks go.**

::::{figure}
:label: fig-xev-fire-season-morning

:::{anywidget} figures/fire_season.mjs
:css: figures/start.css

{
  "figure": "morning",
  "alt": "Two maps of Portugal for one morning in 2013. On the left ten boxes in the north-west that are the same every day. On the right the worth of each box on that morning and the ten best, with dots where more than 10 hectares burned. On 23 August the usual boxes hold 32 percent of the hectares of that day and those of the morning 62 percent"
}
:::

Move the morning. Where do the teams go in June, and where in late August?
::::

There are two ways to use ten teams. They can go out every morning to the ten best boxes. Or they stay at home and save their days, and when a box passes a line, somebody goes there. Then more than ten have to be out on a bad day, so you need crews that you can call: neighbours, the army, volunteers. We say how many can be out at once, and we try 20, 30 and 50.

The line comes from earlier seasons: it's where the same rule would have used up all team days. If more boxes pass it than you can send teams to, the best ones go first, and when a season has used its days, nobody goes out any more. With the first way you choose *where*. With the second one you choose *when*, too. The rule doesn't know the level of Step 2. It only notices a quiet season by its weather and its last days.

::::{figure}
:label: fig-xev-fire-season-calls

:::{anywidget} figures/fire_season.mjs
:css: figures/start.css

{
  "figure": "calls",
  "alt": "Teams that are out and hectares burned for each day of the season of 2013. When teams are called, none are out until late June, 30 are out on most days of early July and from early August to early September, and then the days are used up. They stand where 62 percent of the hectares burn. With ten teams every day it is 35 percent"
}
:::

Switch to ten every day, and look at the peaks.
::::

Half of the hectares of 2013 burned in fires that began on eight days out of 122. On the 21st of August 30 teams stand where 87 % of the day's hectares burn. But the rule isn't clever about the end of a season. The days are gone on 4 September, and on the 22nd another 4,600 ha burn with nobody there. And on 9 July, the worst day of all, nearly everything burned in one box. It was number 32 on that morning's list, so 30 teams just missed it.

(xev-fire-season-check)=
## Does it hold?

### How many?

Ten seasons, each told on the first of its four months. The middle is off by this factor on average, and so many of the ten lie in the 90 % range:

| told on | the calendar | + the level | + this season so far | + its weather, if you knew it |
|---|--:|--:|--:|--:|
| 1 June | 2.0 (0 of 10) | 1.9 (7) | 1.9 (7) | 1.6 (7) |
| 1 July | 2.0 (1) | 1.9 (8) | 1.6 (8) | 1.5 (6) |
| 1 August | 1.9 (0) | 1.8 (7) | 1.6 (8) | 1.4 (7) |
| 1 September | 2.1 (1) | 1.9 (8) | 1.9 (8) | 1.5 (8) |

The factor is the mean distance between the middle and what came, on a log axis: $\exp$ of the mean of $|\log(\text{middle} / \text{came})|$. The calendar with Poisson noise is the forecast to avoid. On 1 June it says between 3,100 and 4,900 fires, depending on the year, and each time give or take 120. And it's outside its own range in all ten seasons.

The level hardly makes the middle better. What it gives you is a range that means something. It's a long one, though: the upper end is five times the lower one. And seven or eight of ten isn't nine of ten. The first forecasts have only five or six years to learn from, and 2006 was the year in which the level fell. In five years at a high level nothing says how fast it can move. Our own ranges may also be a bit too short, because the level of the past years is measured with a calendar that was fitted to them.

What would the best weather forecast in the world add? On 1 June it brings the factor from 1.9 to 1.6, and the range from 5 times to 4 times. That's something, and it's less than I had thought. **Even with the weather of the whole summer, this model wouldn't know the season to better than a factor of 1.6.** Another one might. And ten seasons are few, so the gain itself is only roughly known. Without any weather, waiting for June to pass gives you as much for the months that are left. In September it gives you nothing any more. A season that begins with few fires goes on with few: the logs of came over calendar in June and July and in August and September go together with a correlation of 0.68, over 15 years. Part of that is the slow drift, and in the last ten years it's 0.58.

### Where?

Now the teams, over ten seasons. A hectare counts as seen if a team stood in the box and on the day where its fire began.

::::{figure}
:label: fig-xev-fire-season-held

:::{anywidget} figures/fire_season.mjs
:css: figures/start.css

{
  "figure": "held",
  "alt": "The share of the hectares that burned where a team was, against the number of teams that can be out on one day, for the team days of ten teams. With the worth of the morning and the last days it is 27 percent if ten go out every day, 40 percent with at most 20, 51 with 30, 55 with 50 and 52 without a limit. For the calendar it goes from 19 to 28 percent"
}
:::

Read the red line from left to right.
::::

| the days of ten teams | see of the hectares | days used |
|---|--:|--:|
| the same boxes every day | 19 % (13 to 23) | 100 % |
| every day where the weather says most fires | 21 % (15 to 25) | 100 % |
| … most hectares | 24 % (19 to 28) | 100 % |
| … and look at the last days, too | 27 % (20 to 31) | 100 % |
| called by the weather, up to 30 at once | 40 % (34 to 46) | 91 % |
| **called by the weather and the last days, up to 20** | **40 % (34 to 45)** | **75 %** |
| **… up to 30** | **51 % (39 to 59)** | **66 %** |
| … up to 50 | 55 % (41 to 62) | 57 % |
| ten that know in the morning where it will burn | 95 % (94 to 97) | 100 % |

**All that we learnt in two chapters takes ten daily teams from 19 % to 27 %.** That's a good step. But the same knowledge gives you 40 % if 20 can be out on a bad day, and 51 % with 30. With 50 it's 55 %, and with no limit at all 52 %. Ten seasons can't tell these three apart.

Now look at the last row. Ten teams would be nearly enough if you knew the boxes, since most of a day's hectares come from a few large fires. With our forecast they aren't. I think it's because the weather tells us which *days* are bad, and much less which *box* will have the large fire, as on 9 July 2013. Then you want many boxes covered on a bad day. But I haven't tested the two apart.

Is it fair to compare the rows? The days of ten teams are the same for all, but 30 crews on call cost something even when they sit at home. That's for the one with the budget. And the column on the right is a mean over ten seasons. With up to 30 out, all of the days are used in 2010 and 2013, and only 17 % in 2008 and 2014. The line was set in years with more fires, and in a quiet season it's rarely passed. That saves days, and it also misses fires: a line that knows this season's level is the first thing I'd try next.

Two things make these numbers look better than they'd be in life. We used the weather that was, and a morning has only the forecast of its day. And a team in a box of 20 by 28 km doesn't stop every fire in it.

### How many hectares?

For the minister we need the sum of the sizes. In [22.2](#xev-space-time-marks) a law for single fires, added up, gave a range that was too short in half of the years, since the fires of a summer are alike. So we take the season as a whole: the hectares are the fires times what a fire burns on average in that season. That mean was 8 ha in 2008 and 105 ha in 2003. Seasons with many fires also have larger ones (the logs have a correlation of 0.42), so we put a line through the earlier seasons and draw from it, with the doubt about the line.

On 1 June this gives 5,000 to 201,000 ha for 2015, and 48,000 burned. It holds 9 of 10 seasons, and it had better, since the upper end is on average some 57 times the lower one. The range is honest about one thing: on the first day of a season you know next to nothing about its hectares.

(xev-fire-season-window)=
## Could you have seen 2017?

Our record ends in 2015. What does it say about the next season? 2014 and 2015 were quiet, so the level is low, with some 2,000 fires in the middle of the range. Still, a June to September with more hectares than 2003, 464,000, has a chance of about 2 %. Leave the hectares of 2003 out, and it's about 1 %. Take both as rough, since they hang on the far end of a line through fifteen points. That's the question of [24.2](#xev-valencia-rain) again, whether the worst one belongs in the data. Here it does. Nobody chose the years 2001 to 2015 because of 2003.

Then came 2017. About 540,000 ha burned in that year, more than in any other [@ramos2023].

::::{figure}
:label: fig-xev-fire-season-window

:::{anywidget} figures/fire_season.mjs
:css: figures/start.css

{
  "figure": "whole",
  "alt": "Hectares burned in each year from 2001 to 2015, inside and outside June to September. 2003 has 464 thousand inside and 4 thousand outside. The largest amount outside is 34 thousand, in 2012. With 2017 added, about 540 thousand burned in the year and more than 200 thousand of them in October"
}
:::

Press 2017.
::::

More than 200,000 of these hectares burned in October. A hurricane passed off the coast, its strong southerly wind blew over a country in the middle of a long drought, and 50 people died [@ramos2023]. In our 15 years no October had more than 28,000 ha.

Our forecast can't have an opinion about this. We told it that the season ends on 30 September. It isn't wrong about October. It never looked. It's not only us. Officially the season was July to September, and both disasters of that year, in June and in October, fell outside it [@turco2019].

**So before you ask what the chance is, ask what the window is, and who drew it.** In [24.1](#xev-july-2022) the window was chosen after the event, and the best one made it look rarer than it was. Here it was a season, chosen by custom, and it hid the event altogether. The drought was in the weather all along, for a model that looks at October. [22.5](#xev-space-time-ode) keeps every month, and it's the ground that remembers, not the calendar.

(xev-fire-season-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-fire-season-a1), the level drifts | a new law, a new way to count, a sudden step | two seasons in a row outside, as in 2006 and 2007 | a longer record, or tell the model when the step was |
| earlier years look like the next ones | a warmer climate | the weather leaves the range that the rate has seen | trends, as in [24.3](#xev-marine-heatwaves) |
| the season is June to September | dry autumns, as in 2017 | nothing at all | use the whole year, and let the weather say when it's over |
| the weather of the day is known | it's a forecast | teams called too late, or for nothing | the forecast of the evening before, scored the same way |
| teams don't change the fires | they do, that's why you send them | fewer hectares where you stood | don't learn the size law from places that were guarded |

(xev-fire-season-which)=
## Which one to use

| You want | Use |
|---|---|
| a number for the budget, before the season | the calendar times last years' level, with its full range |
| the same on 1 July or 1 August | the level, corrected by the months so far |
| places for teams that go out every day | the map, and the worth of the morning if you have it |
| teams that can be called | the worth of the morning, a line from earlier seasons, and a number of crews that you can really have |
| the worst case | not a season of the calendar. Look at all months |

If you remember one thing: **the same model answers three people, and for each of them another part of it matters. For the budget it's the level, for the trucks it's the day, and for the minister it's what you left out.**

(xev-fire-season-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $b$, $t$ | box of 0.25°, day | — | — |
| $\lambda_{bt}$ | fires expected in a box on a day | $\mathbb{R}_{>0}$ | 1/day |
| $E_{yk}$, $n_{yk}$ | fires expected and fires that came, month $k$ of year $y$ | $\mathbb{R}_{>0}$, $\mathbb{N}$ | — |
| $z_{yk}$ | log of came over expected | $\mathbb{R}$ | — |
| $\sigma_d, \ell$ | size and memory of the drift | $\mathbb{R}_{>0}$ | $\ell$: years |
| $\sigma_s, \sigma_m$ | what a season shares, what a month has for itself | $\mathbb{R}_{>0}$ | — |
| $r_{bt}$ | came over expected near by and lately | $\mathbb{R}_{>0}$ | — |
| $v_{bt}$ | hectares expected in a box on a day | $\mathbb{R}_{>0}$ | ha/day |
:::

The fits and the drawing code are in GeoBench, in [`reports/xev-fires-by-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-fires-by-day). The fires are from the open record of Portugal's forest service, as in [21.1](#xev-randomness), and the weather is ERA5. All ranges are 90 % ranges. Those of the teams come from drawing the ten seasons again.
