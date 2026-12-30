---
title: "18.4 · Hits, misses and false alarms"
subtitle: "Extremes and events · is the model right?"
short_title: "18.4 Event-level skill"
description: "A warning is right or wrong. But is it still right if it comes a day late? We score warnings of wet days in Valencia in three ways. By one of them a forecaster who goes by yesterday's rain hits 94 % of the events, and by another one 5 %."
label: "xev-event-skill"
date: "2026-12-30"
keywords: ["contingency table", "event matching", "probability of detection", "success ratio", "false alarm", "critical success index", "cost-loss model", "forecast verification", "heavy rain", "Valencia", "diagnostix"]
---

+++ {"part": "abstract"}

At some point a rate has to become a warning: tomorrow yes, or tomorrow no. Then people count hits, misses and false alarms. That sounds simple, but you first have to say what counts as an event, and how far off a warning may be. We do it with 35 years of wet days in València and four forecasters. One of them knows the date and whether it rained in the last days. If a warning may be one day off, this forecaster hits 94 % of the wet spells, and every warning is right. If you ask whether the first day of a spell was warned, it hits 5 %, and that's worse than just knowing the season. **The forecasts are the same. Only the way of counting has changed.**

+++

(xev-event-skill-problem)=
## The problem

The other pages of this chapter check a rate. But nobody evacuates a campsite because of a rate. Someone sets a threshold, and above it there's a warning. And afterwards the newspaper asks one question: did you warn, or didn't you?

This is where the counting starts, and where it goes wrong. You know this from other fields. An eddy tracker finds an eddy 30 km away from the one in the ship data. Is that a hit? A plume detector flags a scene, and the leak started the day after. A marine heatwave is forecast for 3 to 20 July, and it comes from 10 July to 5 August. **Before you can count hits, you need a rule for what belongs together. And the rule can matter more than the forecast.**

### Running example: wet days in València

A wet day has at least 10 mm. From 1990 to 2024 there were 440 of them, on 12,478 days with a measurement. Days in a row make a *spell*, and there were 346 of those. Most last for one day only.

Our forecasters are the models of [16.4](#xev-drivers), fitted to the years 1950 to 1989. Each gives a chance for every day:

| Forecaster | Knows |
|---|---|
| season | the date |
| rain before | the date, and the wet days until yesterday |
| yesterday's low | the same, and where the lows were yesterday |
| today's low | the same, but with the lows of the day itself |

The last one cheats, since nobody knows today's lows the evening before. So it shows what this model could do with a perfect forecast of the lows.

Each of them may warn on 20 days a year. We choose the thresholds on the early years, so that everybody warns equally often there. This is one autumn:

::::{figure}
:label: fig-xev-event-skill-days

:::{anywidget} figures/event_skill.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "The rain of autumn 2018 in bars, with several days above the line of 10 mm. Below, the days with a warning: blue for a hit, orange for a false alarm, purple for a miss. With the rain of the days before, warnings come on the days after each wet day. Counted day by day many are false alarms, counted by spells with one day of tolerance nearly all are hits"
}
:::

Start with "Rain before", and then change only the way of counting.
::::

(xev-event-skill-idea)=
## The idea

**ELI5: the friend who always knows.** You have a friend who says "it's raining!" whenever it rains. They're nearly always right. But that isn't a forecast. If you only ask "was there rain around the time you said so?", you can't tell this friend from a good one. You have to ask: "did you say it *before* it started?"

:::{prf:algorithm} Score warnings
:label: xev-event-skill-alg

**Input:** a chance for each day, and the days on which it happened.

1. Choose a threshold on old data, and count day by day ([Step 1](#xev-event-skill-step-1)).
2. Say what an event is, and match warnings with events ([Step 2](#xev-event-skill-step-2)).
3. Ask what the user needs, and count only that ([Step 3](#xev-event-skill-step-3)).
4. Compare with warnings that have no skill ([Step 4](#xev-event-skill-step-4)).

**Output:** hits, misses and false alarms that mean something.
:::

(xev-event-skill-model)=
## The model

(xev-event-skill-step-1)=
### Step 1: Day by day

Each day falls into one of four boxes:

| | It rained | It didn't |
|---|---|---|
| **warned** | hit, $a$ | false alarm, $b$ |
| **not warned** | miss, $c$ | nothing, $d$ |

Two scores come from this table. How much of what came was warned, and how many warnings were right:

$$
\begin{aligned}
\text{hit rate} &= \frac{a}{a + c} \\
\text{success ratio} &= \frac{a}{a + b}
\end{aligned}
$$ (xev-event-skill-eq-scores)

You always need both. If you warn every day, the hit rate is perfect. If you warn once, when it's already pouring, the success ratio is. The *critical success index* puts them into one number, $a / (a + b + c)$.

| Forecaster | $a$ | $b$ | $c$ | Hit rate | Success | CSI |
|---|--:|--:|--:|--:|--:|--:|
| season | 40 | 638 | 400 | 9 % | 6 % | 0.04 |
| rain before | 112 | 579 | 328 | 25 % | 16 % | 0.11 |
| yesterday's low | 116 | 597 | 324 | 26 % | 16 % | 0.11 |
| today's low | 155 | 538 | 285 | 35 % | 22 % | 0.16 |

There's one score you should never use here, and it's the most popular one: the share of the days that are right. The four have 92 to 93 %. **Someone who never warns has 96 %.** With rare events "nothing happened, as I didn't say" is nearly all there is. It's an old story. In 1884 John Finley forecast tornadoes and was right in 97 % of the cases, until somebody noticed that "no tornado" would have been right in 98 % [@murphy1996].

(xev-event-skill-step-2)=
### Step 2: Match events

Counting days is hard on a forecaster. If it rains on the 3rd and you warned for the 4th, that's a miss *and* a false alarm. That's too strict, you may say, since the rain just came a bit early. So let's match events and not days. A warning is a run of warned days, and a spell is a run of wet days. They belong together if they overlap, or if they're at most $\delta$ days apart. Each may be used only once.

:::{prf:assumption} Near enough is good enough
:label: xev-event-skill-a1
:enumerator: A1

A warning that misses the event by up to $\delta$ days is as useful as one on the right day. And it doesn't matter to which side it's off.
:::

It sounds generous, and one day isn't much. Now look at what it does:

::::{figure}
:label: fig-xev-event-skill-rules

:::{anywidget} figures/event_skill.mjs
:css: figures/start.css

{
  "figure": "rules",
  "alt": "Hit rate against success ratio for the four forecasters. Day by day all four are in the lower left corner. With one day of tolerance the rain before jumps to the upper right corner, with 94 percent and 100 percent. For the first day of a spell it drops to 5 and 3 percent, below the season"
}
:::

Dashed lines have the same critical success index. Click through the rules.
::::

| Forecaster | Same day | One day off is fine | Warnings right, one day off |
|---|--:|--:|--:|
| season | 7 % | 7 % | 71 % |
| **rain before** | **24 %** | **94 %** | **100 %** |
| yesterday's low | 25 % | 94 % | 80 % |
| today's low | 35 % | 95 % | 72 % |

The rain before is now nearly perfect. What happened? This forecaster warns on the day after every wet day, and often on the one after that too. So each of its warnings starts one day after an event. **It says "rain!" when the rain has already been here, and the rule calls it a hit.** And more of its warnings are right than those of the one that knows today's low.

And look at the season: 71 % of its warnings are right. It only gives 35 of them in 35 years, and each lasts for weeks. If a warning is long enough, something will happen in it. To see how far this goes, I gave warnings without any skill, at fixed distances, and always on about 20 days a year. When each lasts for one day, 3 % are right. When each lasts for two months, it's 9 of 12. (Here I count the same day only.)

(xev-event-skill-step-3)=
### Step 3: Count what the user needs

Who uses the warning? Say it's a campsite in a dry river bed. What matters to them is the *first* day. Once it rains they know it by themselves. So:

- An event is the first day of a spell. It's a hit if there was a warning for exactly this day.
- A warned day outside of all spells is a false alarm.
- The other days of a spell don't count at all.

| Forecaster | First days hit | Warnings right |
|---|--:|--:|
| **season** | **10 %** | **5 %** |
| rain before | 5 % | 3 % |
| yesterday's low | 6 % | 3 % |
| today's low | 18 % | 10 % |

The rain before is now *worse* than the season. It spent its warnings on days when everybody knew already.

You could say that this isn't fair. It was tuned to warn on wet days, and nobody told it about first days. That's true. So let's tell everybody. A warning on the day after a wet day isn't possible any more, and each forecaster spends about 20 days a year on the others:

| Forecaster | First days hit | 90 % range | Warnings right |
|---|--:|--:|--:|
| season | 10 % | 8 to 13 | 5 % |
| rain before | 11 % | 9 to 14 | 6 % |
| yesterday's low | 15 % | 12 to 18 | 7 % |
| **today's low** | **28 %** | **24 to 31** | **14 %** |

This is the honest picture for the campsite. To know that it rained last week helps very little. Yesterday's lows help a bit: they hit 4 % more of the first days than the rain before, and it's 1 to 7 % when we draw the years again. **With a perfect forecast of the lows, the same model hits nearly twice as many as with yesterday's.** Counted day by day, the rain before and yesterday's low were equal. With this question you see that the low knows something about tomorrow.

:::{dropdown} Code: three ways to count

The data is made up here, with a forecaster that only repeats yesterday. The table and its scores come from [diagnostix](https://github.com/jejjohnson/diagnostix).

```python
import numpy as np
from diagnostix.skill import (
    contingency_table,
    critical_success_index,
    probability_of_detection,
    success_ratio,
)

# made-up rain: a wet day is followed by another one in a quarter of the cases
rng = np.random.default_rng(0)
wet = np.zeros(20_000, bool)
for d in range(1, len(wet)):
    wet[d] = rng.random() < (0.25 if wet[d - 1] else 0.03)
yesterday = np.concatenate([[False], wet[:-1]])


def spells(days):
    turn = np.diff(np.concatenate([[0], days.astype(int), [0]]))
    return np.flatnonzero(turn == 1), np.flatnonzero(turn == -1) - 1


def matched(warned, wet, late):
    """Hit rate and success ratio of warnings and spells, one to one, that are at most `late` days apart."""
    (begin, end), (first, last) = spells(warned), spells(wet)
    pairs = j = 0
    for a, b in zip(begin, end):
        while j < len(first) and last[j] < a - late:
            j += 1
        if j < len(first) and first[j] <= b + late:
            pairs, j = pairs + 1, j + 1
    return pairs / len(first), pairs / len(begin)


def show(name, table):
    hit, right = probability_of_detection(table), success_ratio(table)
    print(f"{name}: hit {hit:.0%}, right {right:.0%}, CSI {critical_success_index(table):.2f}")


show("day by day", contingency_table(yesterday, wet))
print("spells, same day: hit {:.0%}, right {:.0%}".format(*matched(yesterday, wet, 0)))
print("spells, one day off: hit {:.0%}, right {:.0%}".format(*matched(yesterday, wet, 1)))

first = wet & ~yesterday
show("the first day", contingency_table(yesterday, first, valid=~wet | first))
```
:::

(xev-event-skill-step-4)=
### Step 4: What would chance do?

A hit rate of 25 % is good or bad, depending on how easy it is. So take the same warnings and move them by a whole number of years. Now they come in the right season, for the right number of days, and know nothing about the weather. We do this 30 times.

With the same day, the moved warnings of the rain before hit 7 % of the spells, and the real ones 24 %. With one day of tolerance chance is at 13 %, and with three days at 20 %. **The more you allow, the more chance gets.** So whenever you see a tolerance in a paper, look for this number.

But it wouldn't have caught our friend. 94 % against 13 % looks great. **So also compare with somebody who only repeats yesterday.** If that one scores as well as you do, the rule is too kind.

(xev-event-skill-test)=
## Does it hold?

### Be the forecaster yourself

Three weeks of weather. Choose your warnings, and see what each way of counting says about them:

::::{figure}
:label: fig-xev-event-skill-play

:::{anywidget} figures/event_skill.mjs
:css: figures/start.css

{
  "figure": "play",
  "alt": "Two rows of 21 boxes, one for the rain and one for your warnings, and a table with hits and warnings that were right for the three rules. With a warning on the day after each wet day, three of six days are hit, three of three spells with one day of tolerance, and none of the three first days"
}
:::

Touch a box in the lower row to warn or not.
::::

Try to get 100 % of the spells without a single useful warning. The first button does it for you.

### Are the differences real?

35 years aren't many, so we draw whole years again, 2,000 times. Day by day, today's low has a CSI that's 0.05 better than the one of the rain before (0.03 to 0.07 in nine of ten draws). Yesterday's low is only 0.002 better, and that could be nothing (−0.006 to 0.010).

But there's a finer instrument. The log-probability of the wet days, as in [16.4](#xev-drivers), needs no threshold and no matching:

| Forecaster | Better than the season, nats |
|---|--:|
| rain before | 106 |
| yesterday's low | 126 |
| today's low | 211 |

That's the same order, but it also sees the difference between the second and the first. **When you compare models, use a score for chances. When you talk to users, count hits.** A threshold throws away most of what a forecast says: for today's low, 11 % and 69 % become the same warning.

### Change the event, and the score changes

Same warnings, but now we ask for heavier rain:

| Rain before | Days | Hit rate | Success | CSI |
|---|--:|--:|--:|--:|
| 10 mm or more | 440 | 25 % | 16 % | 0.11 |
| 20 mm | 202 | 28 % | 8 % | 0.07 |
| 30 mm | 99 | 32 % | 5 % | 0.04 |
| 50 mm | 43 | 42 % | 3 % | 0.03 |

The CSI falls to a quarter. Has the forecast become worse? No, it hits even more of the heavy days than of the light ones. But there are ten times fewer of them, and the false alarms stay. **So never compare the CSI of two regions, seasons or thresholds.** It measures how rare the event is as much as how good you are.

### What's it worth?

Say it costs $C$ to act on a warning, and you lose $L$ if it rains and you haven't acted. Then you should act whenever the chance is above $C / L$. A stall that takes in its tables has a low ratio, and a festival that sends 10,000 people home has a high one. How much do they save? A perfect forecast is 100 %. And 0 % is what you get without any forecast, by always acting or never, whichever is better [@richardson2000].

::::{figure}
:label: fig-xev-event-skill-worth

:::{anywidget} figures/event_skill.mjs
:css: figures/start.css

{
  "figure": "worth",
  "alt": "What each forecaster saves against the cost of acting. If each user has their own threshold, the curves peak where the cost is about 4 percent of the loss, at 16 percent for the season, 25 for the rain before, 32 for yesterday's low and 41 for today's, and stay near zero above 30 percent. If everybody gets the same 20 warned days, the curves fall far below zero for high costs and for very low ones"
}
:::

First everybody uses the chances with their own threshold. Then everybody gets the same warnings.
::::

With yesterday's low, the users with a ratio of about 4 % save a third of what's possible. If acting costs a third of the loss, nobody saves anything. The first three practically never give a chance that high. Today's low does on 72 days, but it rained on only 17 of them. So its highest chances are too high. **Now give everybody the same warnings on 20 days a year.** They're fine if acting costs about 3 to 15 % of the loss. For the festival they're worse than no forecast at all. And if acting is nearly free, they're worse too, since then you'd rather act every day.

So if you can, publish the chance and not the warning. Then everybody can choose their own threshold.

(xev-event-skill-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-event-skill-a1), near is good enough | the warning may come after the event | a hit rate that's too good | allow being early, but not late |
| the event is clear | a gap of one dry day splits a spell | many short events, or few long ones | say how you join them, as in [3.2](#xev-declustering), and try two ways |
| warnings are alike | some last for months | a high success ratio | count warned days too |
| the threshold is free | you've chosen it on the test years | a CSI that's too good | choose it on old years |
| no day is missing | the gauge was off | misses that nobody saw | leave these days out, as we do |

(xev-event-skill-which)=
## Which one to use

| You want | Use |
|---|---|
| to compare models | a score for the chance, without a threshold |
| to say how good the warnings are | hit rate and success ratio, both, for the event that the user cares about |
| to allow for errors in time | a matching rule where a late warning doesn't count, with chance and "the same as yesterday" next to it |
| to decide when to warn | the user's cost and loss |

If you remember one thing: **before you believe a hit rate, ask what counted as a hit.**

That's the end of the chapter. You can now check a rate on its own clock, turn it into a count and a wait, and count its hits. All four pages have the same lesson in them: a model isn't right or wrong in general. It passes the questions that you ask. In [the next part](#xev-ch19) the events get a size.

(xev-event-skill-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $a$, $b$, $c$, $d$ | hits, false alarms, misses, and days without anything | $\mathbb{N}_0$ | — |
| $\delta$ | how far a warning may be from an event | $\mathbb{N}_0$ | days |
| $C$, $L$ | what it costs to act, and what you lose if you don't | $\mathbb{R}_{>0}$ | euros |
| hit rate | also called probability of detection, or recall | $[0, 1]$ | — |
| success ratio | also called precision. One minus it is the *false alarm ratio* | $[0, 1]$ | — |
| CSI | critical success index, or threat score, or intersection over union | $[0, 1]$ | — |

The thresholds are chosen so that each forecaster warns on 800 days of the 40 years from 1950 to 1989. On the later years that gives 19 to 20 days a year. Days without a measurement aren't scored, and for the next day they count as dry. They end a spell, but not a warning. A warning that has only such days is left out.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-checked-events/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-checked-events). The rain is from NOAA's GHCN-Daily [@menne2012], and the lows are from tracks in ERA5 ([Zenodo](https://zenodo.org/records/24207510)). Everything about scores like these is in the book by Wilks [@wilks2019].
