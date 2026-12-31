---
title: "24.5 · An aftershock forecast with ETAS"
subtitle: "Extremes and events · Capstones"
short_title: "24.5 An aftershock forecast"
description: "It's ten hours after the quake of Amatrice. How many will come this week, and will one of them be strong? We tell the model that every family of quakes ends, count what the network missed, and borrow numbers from forty older Italian sequences. Then we check it on four shocks and on a hundred made sequences, and look at what it said on the night before Norcia."
label: "xev-aftershock-forecast"
date: "2026-12-31"
keywords: ["aftershock forecast", "ETAS", "Omori-Utsu", "Reasenberg-Jones", "Bayesian update", "informative prior", "catalogue incompleteness", "calibration", "Amatrice", "Norcia", "pyrox-xtreme"]
abbreviations:
  ETAS: epidemic-type aftershock sequence
---

+++ {"part": "abstract"}

In [22.3](#xev-etas) a forecast went badly wrong: ten hours after Amatrice a fit promised thousands of quakes, and 64 came. Here we repair it. Nobody had told the fit that a family of quakes must come to an end, and one hour after the shock that alone makes the difference between a forecast and an explosion. Then there are the quakes that the network missed: count them, and what came lies in the range in all 18 forecasts after three shocks, where it was 9 before. Numbers from forty older Italian sequences hardly matter on these three, and on a hundred made sequences, drawn from those same numbers, they help most. After a fourth shock all forecasts were far too low, since a larger one followed. **On the midnight before Norcia the chance of a magnitude 6 or more was half a percent. A forecast like this tells you how the odds have moved, and not what will happen.**

+++

(xev-aftershock-forecast-problem)=
## The problem

It's 24 August 2016, 11:37 UTC. Ten hours ago a magnitude 6.1 hit Amatrice. People sleep in cars, engineers want to go into the buildings, and the civil protection asks you three things. How many quakes will there be this week? Will one of them be strong? And can it be something larger than last night?

You have a list with 227 quakes of magnitude 2.5 or more. In [22.3](#xev-etas) we fitted ETAS to those of 3 or more, with their places, and it promised at least 780 for the week. **What can you honestly say after ten hours, when there's too little for a fit, and tomorrow is too late?**

You know this from remote sensing or from ocean models. A new sensor is in orbit for a day, and somebody wants a product. You don't calibrate it from scratch with one day of data. You start with the numbers of its older sisters, and let the new data correct them.

This is the chapter's question about the event that started it all, too. In [24.1](#xev-july-2022) and [24.2](#xev-valencia-rain) we asked whether it belongs in the data. Here it does: Amatrice is what everything else follows from, so we *condition* on it. But then the borrowed numbers must come from weeks like this one, too: weeks *after* a shock, and not from any week.

### Running example: four shocks

The catalogue is that of [16.1](#xev-hawkes) and [22.3](#xev-etas) [@tan2021], here from magnitude 2.5 on and without the map. After four shocks we make a forecast for the next seven days, at 1, 3, 10 and 24 hours, and after 3 and 7 days: Amatrice (6.1), Visso (5.7, on 26 October, and no forecast after 7 days, since Norcia came first), Norcia (30 October, which gets its 6.5 as in [22.3](#xev-etas-norcia)) and Montereale (18 January 2017).

::::{figure}
:label: fig-xev-aftershock-forecast-record

:::{anywidget} figures/aftershock_forecast.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Each quake after Amatrice against time on a logarithmic axis from one minute to ten days. In the first ten minutes no quake below magnitude 2.9 is listed, though larger ones are. After about an hour quakes of 2.5 are dense. A blue area covers the corner of small magnitudes and short times"
}
:::

Look at the lower left corner, and then at Norcia.
::::

See the empty corner? In the first ten minutes after Amatrice there's nothing below magnitude 2.9. It's not that nothing happened. The ground was still shaking from the large one, and nobody can pick a 2.6 out of that.

One caveat before we start. This catalogue was made years later by a computer that searched the records again. On the day itself the list was shorter and the magnitudes were rougher. So what you see here is the best case.

(xev-aftershock-forecast-idea)=
## The idea

**ELI5: a new neighbour gives a party.** At nine o'clock you want to know how loud it'll be at midnight. You've heard it for an hour, and it gets louder all the time. If you only draw that line further, the house explodes at eleven. But you've lived next to forty parties. They all get loud quickly, and then they fade. So you start with those, and use the hour to find out whether this is one of the loud ones.

And in the first ten minutes, with the music on full, you couldn't hear who was talking. That doesn't mean that nobody did.

:::{prf:algorithm} A forecast in the first hours
:label: xev-aftershock-forecast-alg

**Input:** the shock, the quakes since, and what is published about older sequences.

1. Take the published law as it is. That's your first forecast ([Step 1](#xev-aftershock-forecast-step-1)).
2. Say which quakes the network can't see ([Step 2](#xev-aftershock-forecast-step-2)).
3. Weigh the published numbers with the quakes that came ([Step 3](#xev-aftershock-forecast-step-3)).
4. The same with ETAS, which lets every quake have its own children, in families that end ([Step 4](#xev-aftershock-forecast-step-4)).
5. Draw the next seven days many times, and count.

**Output:** how many, with a range, and the chance of a strong one.
:::

(xev-aftershock-forecast-steps)=
## Step by step

(xev-aftershock-forecast-step-1)=
### Step 1: Borrow

:::{prf:assumption} One shock, one fading rate
:label: xev-aftershock-forecast-a1
:enumerator: A1

After a shock of magnitude $M$, quakes of magnitude $m$ or more come with the rate

$$
\lambda(t) = \frac{10^{\,a + b\,(M - m)}}{(t + c)^{p}}
$$

with $t$ in days.
:::

That's the law of Reasenberg and Jones [@reasenberg1989]. It's Omori's fading rate from [16.2](#xev-kernels) times the Gutenberg-Richter law from [19.1](#xev-ch19). Lolli and Gasperini fitted it to some forty Italian sequences between 1960 and 1996 [@lolli2003]. They give a mean and a spread for each number:

| | mean | spread | says |
|---|--:|--:|---|
| $a$ | −1.66 | 0.72 | how rich in aftershocks |
| $b$ | 0.96 | 0.18 | how rare large ones are |
| $\log_{10} c$ | −1.53 | 0.54 | when the fading starts, about 40 minutes |
| $p$ | 0.93 | 0.21 | how fast it fades |

A mean and a spread over many sequences: that's a prior, and somebody has already done the work. It's the hierarchical idea of [12.2](#xev-pooling), only that the forty sequences were fitted by others 13 years before Amatrice. So nothing here has seen the answer.

::::{figure}
:label: fig-xev-aftershock-forecast-borrow

:::{anywidget} figures/aftershock_forecast.mjs
:css: figures/start.css

{
  "figure": "borrow",
  "alt": "The chance of a quake of 5, 5.5, 6 and 6.5 or more in the next seven days against the time since a shock of 6.1. One day after the shock it is 48, 28, 14 and 6 percent. All four curves fall slowly in the first day and fast after a week"
}
:::

Move along the time. This needs no data at all, only the size of the shock.
::::

Without a single aftershock you can say something about the week that starts ten hours after Amatrice: 58 quakes of magnitude 3 or more in the week to come, and between 1 and 1,879. That's honest, and rather useless. A spread of 0.72 in $a$ alone is a factor of 5 up or down.

You can also ask what the law says for the whole time until Norcia. Averaged over all sequences, there's a chance of 16 % that a 6.5 or more follows a 6.1 between the first hour and the day of Norcia. For a sequence with the average numbers it's 6 %. The rest comes from the rich ones in the tail of $a$. And we draw $a$ and $b$ on their own, though the two go together [@gasperini2005], so take it as rough. But it tells you that Norcia wasn't unthinkable.

(xev-aftershock-forecast-step-2)=
### Step 2: What the network can't see

:::{prf:assumption} Small quakes drown in the first hours
:label: xev-aftershock-forecast-a2
:enumerator: A2

At time $t$ (in days) after a quake of magnitude $M \ge 4$, half of the quakes of magnitude

$$
m_{1/2}(t) = M - G - 0.75\,\log_{10} t
$$

are seen, and more of the larger ones. If several quakes hide others, the highest $m_{1/2}$ counts.
:::

The form and the 0.75 are from California, with 4.5 in the place of $G$ [@helmstetter2006]. We let the quakes find $G$ themselves, around that value. A quake of magnitude $x$ is seen with the chance $\Phi\big((x - m_{1/2})/0.2\big)$. Then the likelihood gets two small changes. The rate counts only as far as it can be seen, and each quake pays for the chance that it was:

$$
\begin{aligned}
\log L ={}& \sum_i \log \lambda(t_i) + \log f(x_i) + \log \Phi_i \\
&- \int_0^T \lambda(t)\, S(t)\, dt
\end{aligned}
$$ (xev-aftershock-forecast-eq-like)

Here $f$ is the law of the magnitudes and $S(t)$ the share of all quakes that's seen at $t$. It's the thinning of [20.1](#xev-detection), with a chance that changes by the minute.

::::{figure}
:label: fig-xev-aftershock-forecast-missed

:::{anywidget} figures/aftershock_forecast.mjs
:css: figures/start.css

{
  "figure": "missed",
  "alt": "Bars for six spans of time after Amatrice. In the first six minutes the model expects 15 quakes and 3 of them in the list, and the list has 4. From 6 to 15 minutes 16, 8 and 8. From 15 to 30 minutes 23, 17 and 14. After an hour nearly all are seen"
}
:::

Pale is what's missing from the list.
::::

In the first six minutes there were about 15 quakes of 2.5 or more, and 4 are in the list. In the first hour we expect 89 of them. The network should have seen 61, and 55 are in the list. After Amatrice $G$ comes out as 4.9 (4.7 to 5.1). The 4.5 from California is meant for the size at which nearly all are seen, and that's about 0.3 above our half. So the two agree. That's a bit too good, since this list was made years later, and the one on the day was worse.

Why does it matter, if only the first hour is wrong? Because it's the hour that tells you the shape. If you believe the list, the fading starts late, and small quakes look rarer than they are. For Amatrice, with everything else the same, the fading then starts after 96 minutes in place of 39, and the week looks busier: 80 quakes in place of 64.

(xev-aftershock-forecast-step-3)=
### Step 3: Let the quakes correct you

Now draw many sets of the four numbers from the table, and weigh each with how well it explains the quakes since the shock. That's Bayes' rule, and with four numbers you can do it without a sampler. This simple version leaves out the first hour and skips Step 2 that way:

:::{dropdown} Code: the forecast ten hours after Amatrice, in two seconds

```python
import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
source = "https://zenodo.org/api/records/4736089/files/Amatrice_CAT5.v20210504.csv/content"  # 106 MB
table = pd.read_csv(source)
table = table[(table.split == 0) & (table.mw >= 2.5)]
when = pd.to_datetime(table[["year", "month", "day", "hour", "minute"]])
when += pd.to_timedelta(table.second, unit="s")
t = (when - pd.Timestamp("2016-08-24 01:36:33.5")).dt.total_seconds().to_numpy() / 86400
m = table.mw.to_numpy()
shock, now, week = 6.1, 10 / 24, 7.0  # the forecast is made ten hours after Amatrice

# older sequences in Italy: a, b, log10 c and p, as mean and spread
says = [(-1.66, 0.72), (0.96, 0.18), (-1.53, 0.54), (0.93, 0.21)]
a, b, c, p = (rng.normal(mean, sd, 200_000) for mean, sd in says)
b, c = np.maximum(b, 0.4), 10**c


def expected(size, start, end):
    """Quakes of this size or more between two times after the shock, for each draw."""
    q = np.where(np.abs(1 - p) < 1e-6, 1e-6, 1 - p)
    return 10 ** (a + b * (shock - size)) * ((end + c) ** q - (start + c) ** q) / q


def forecast(weight):
    pick = rng.choice(len(a), 20_000, p=weight / weight.sum())
    count = rng.poisson(np.minimum(expected(3.0, now, now + week)[pick], 1e6))
    chance = [(-np.expm1(-expected(size, now, now + week)[pick])).mean() for size in (5.0, 6.0)]
    low, middle, high = np.quantile(count, [0.05, 0.5, 0.95])
    return f"{middle:.0f} ({low:.0f} to {high:.0f}) quakes, 5 or more: {chance[0]:.0%}, 6 or more: {chance[1]:.1%}"


print("borrowed:", forecast(np.ones(len(a))))

# the quakes so far, from the hour on after which few of 2.5 are missed
since = 1 / 24
seen = (t > since) & (t < now)
u, x = t[seen], m[seen] - 2.5
beta = b * np.log(10)
rate = np.log(expected(2.5, since, now))
shape = -p[:, None] * np.log(u + c[:, None])  # the law of the times, up to its integral
q = np.where(np.abs(1 - p) < 1e-6, 1e-6, 1 - p)
whole = np.log(((now + c) ** q - (since + c) ** q) / q)
log_like = len(u) * (rate - whole) + shape.sum(1) - np.exp(rate) + len(u) * np.log(beta) - beta * x.sum()
weight = np.exp(log_like - log_like.max())
print(f"with {len(u)} quakes: ", forecast(weight), f"({1 / ((weight / weight.sum()) ** 2).sum():.0f} draws count)")
print("came:", ((t >= now) & (t < now + week) & (m >= 3)).sum(), "quakes of 3 or more")
```

It prints 80 quakes (46 to 133) after the update. In the page's own run it's 75 (43 to 124), since it counts quakes within ten seconds of each other once. For the same reason 68 came here, and 64 in the text.
:::

From "1 to 1,879" to "43 to 124", with 171 quakes. 64 came. That's the whole trick, and it needs no ETAS.

(xev-aftershock-forecast-step-4)=
### Step 4: The same with ETAS

The simple law knows one shock. If a 5.3 comes on Friday, it has to be told. ETAS does this by itself, since every quake has children ([22.3](#xev-etas-step-1)). But its numbers mean something else. The published $a$ counts the *whole* family, children of children included. ETAS wants to know the *direct* children.

There's one thing that ETAS must be told first.

:::{prf:assumption} Every family ends
:label: xev-aftershock-forecast-a3
:enumerator: A3

The number of direct children, averaged over quakes of all sizes, is $n < 1$.
:::

With $n \ge 1$ the expected number of quakes grows without end ([16.3](#xev-branching)). No sequence on Earth has done that. But a fit to a few hours doesn't know it. It sees a burst, and nothing in the likelihood says that bursts stop. So we search for $\log\big(n / (1 - n)\big)$ instead of $n$, and every number that the search can find gives a family that ends.

Now we translate. Draw ETAS numbers from a wide prior. For each draw, work out how many quakes a magnitude 6 has in its whole family between 0.01, 0.1, 1, 10 and 100 days. Then weigh the draw: how likely are these families under the published law, over how likely the wide prior already made them. What's left is a prior for ETAS that was never published, made from one that was.

:::{prf:remark} The family of one shock
:label: xev-aftershock-forecast-family

With $K$ direct children of the shock, their delay law $H(t)$, and $n$ children of a quake averaged over all sizes, the family up to $t$ follows from

$$
N(t) = K\,H(t) + n \int_0^t H(t - s)\, dN(s) .
$$

On a grid of times that's a triangular system, solved in one go.
:::

It's not a perfect copy. After a magnitude 6 the published law says 93 quakes of 2.5 or more between 0.1 and 1 day (2 to 3,560), and the prior for ETAS says 71 (3 to 1,436). The far end is shorter, probably because these families have to stop.

Then the quakes correct it as before, with the likelihood of Step 2.

(xev-aftershock-forecast-check)=
## Does it hold?

### Told and came

::::{figure}
:label: fig-xev-aftershock-forecast-told

:::{anywidget} figures/aftershock_forecast.mjs
:css: figures/start.css

{
  "figure": "told",
  "alt": "Seven day forecasts at six times after a shock, for eight ways to make them, on a logarithmic axis, with a dot for what came. After Amatrice a fit to the list as it is runs away in the first hours. With families that end, missed quakes and borrowed numbers the range after ten hours is 36 to 212, and 64 came"
}
:::

Switch between the ways, and between the shocks.
::::

| ten hours after Amatrice | quakes of 3 or more | a 5 or more | a 6 or more |
|---|--:|--:|--:|
| fit the list as it is | 81 (20 to over 3,000) | 54 % | 14 % |
| … and every family ends | 66 (31 to 292) | 44 % | 7 % |
| … and count what's missed | 53 (13 to 156) | 31 % | 4 % |
| families end, borrow, trust the list | 80 (47 to 410) | 49 % | 9 % |
| **all three** | **64 (36 to 212)** | **37 %** | **5 %** |
| ETAS with borrowed numbers, not corrected | 34 (5 to 194) | 27 % | 4 % |
| the simple law, with the data | 75 (43 to 124) | 41 % | 5 % |
| the numbers of the whole year | 45 (31 to 69) | 11 % | 0.9 % |
| came | 64 | the strongest was a 4.7 | |

The one before the last is hindsight. Nobody had those numbers on that day. And that "all three" says exactly 64 is luck.

One hour after the shock the step from the first row to the second matters most. Of the futures of the plain fit 95 % run away: we stop counting at 3,000. Tell it that families end, and it's 93 quakes (29 to 985), and 114 came. **That's one sentence of knowledge.** At ten hours it mostly cuts the far end, from over 3,000 to 292. The middle isn't far off without it. In 22.3 it was 7,800, but that fit read 76 quakes in place of 227, had a map, and started from other priors. I haven't tested which of these did it.

Now all 18 forecasts after Amatrice, Norcia and Montereale. I leave out the five after Visso, and we'll come back to them. How often did what came lie in the 90 % range, by which factor was the middle off on average, and how long is the range, as its upper end over its lower one?

| | in the range | off by a factor of | the range |
|---|--:|--:|--:|
| fit the list as it is | 7 of 18 | 2.6 | 6 × |
| … and every family ends | 9 | 1.8 | 5 × |
| … and count what's missed | 18 | 1.4 | 4 × |
| families end, borrow, trust the list | 8 | 1.8 | 5 × |
| **all three** | **18** | **1.3** | **4 ×** |
| ETAS with borrowed numbers, not corrected | 18 | 1.7 | 36 × |
| the numbers of the whole year | 16 | 1.4 | 2 × |

**I had expected the older sequences to be the hero here, and on these shocks they aren't.** After Amatrice every way that knows that families end is off by a factor of 1.3 to 1.4, borrowed or not. The older sequences mostly make the range shorter there (from 8.4 × to 6.5 ×), and after Montereale they change nothing.

What matters after Norcia and Montereale is the missed quakes. Trust the list, and the range lies above what came in 9 of these 12 forecasts, and not only in the first hours: three days after Norcia such a forecast says 108, and 70 came. A few hours in which half of the small quakes are missing bend all the numbers. The fit finds a fading that starts after 70 minutes, where the one with all three says 9, and it gives an average quake 0.85 children in place of 0.73.

Don't read too much into "18 of 18". These are three shocks, and the six forecasts after each look at mostly the same quakes. Borrowed numbers have 18 of 18 as well, with a range nobody can use.

### Do you need ETAS at all?

The simple law from Step 3 can't forecast in the first hour, since it leaves that hour out. For the other 15 forecasts after the same three shocks its middle is off by a factor of 1.4, and that of ETAS by 1.3. That's nothing. But its range is too narrow: 12 of 15, where ETAS has 15. In the three that it missed, fewer quakes came than it said, after Norcia twice and after Montereale once. I can think of two reasons, and haven't tested them: after a 6.5 one hour isn't enough to leave out, and it puts all quakes on the one shock.

If you have an hour to write some code, take the simple law and give its range some air.

### A hundred made sequences

Three shocks are few. So we make a hundred sequences with ETAS: draw the numbers from the borrowed prior, start with a 6.1, delete what a network would miss, and forecast after ten hours. We keep only those with at least 20 listed quakes in these hours, and at most 1,500. If a forecast is honest, what came falls anywhere among its made futures with the same chance. All ten bars are then equally high.

::::{figure}
:label: fig-xev-aftershock-forecast-made

:::{anywidget} figures/aftershock_forecast.mjs
:css: figures/start.css

{
  "figure": "made",
  "alt": "A histogram of where what came fell among the made futures. For all three together the ten bars go from 9 on the left over 14 in the middle to 6 on the right. For a fit to the list as it is 73 of 100 sequences are in the first bar, with families that end 70, with the missed quakes counted 42, for the simple law 29"
}
:::

Flat is honest. A tall bar on the left means: promised too many.
::::

| | in the range | off by a factor of |
|---|--:|--:|
| fit the list as it is | 37 of 100 | 12 |
| … and every family ends | 43 | 7.7 |
| … and count what's missed | 70 | 3.4 |
| families end, borrow, trust the list | 88 | 1.7 |
| **all three** | **92** | **1.5** |
| the simple law, with the data | 69 | 1.7 |

Here the two ETAS fits that borrow hold what came 88 and 92 times, and no other way passes 70. But this test is a friendly one for them. The sequences are drawn from the very prior that they use, and the quakes are deleted by the very rule that the likelihood knows. It shows that the ranges are about right *if* Amatrice is a sequence like the forty others, though they're wide: 9 × from end to end. It can't show that it is.

Why did the older sequences matter so little after Amatrice, then? One reason is the size of the list. It had 227 quakes after ten hours, and half of the made sequences have fewer than 92. Take the 47 with 100 or more, and count the missed quakes: the fit without the older numbers holds 38 of them, and the one with them 44. The rest may be luck, or the friendly test. Four shocks can't tell me which.

(xev-aftershock-forecast-strong)=
## What would you have said before Norcia?

Now the question that matters most. Here's the chance of a strong quake within seven days, computed at each midnight.

::::{figure}
:label: fig-xev-aftershock-forecast-daily

:::{anywidget} figures/aftershock_forecast.mjs
:css: figures/start.css

{
  "figure": "daily",
  "alt": "Two curves on a logarithmic axis from 25 August to 12 November. The chance of a 5 or more starts at 30 percent, falls to about 1 percent in October, jumps at Visso on 26 October and again at Norcia on 30 October. The chance of a 6 or more is about ten times lower throughout"
}
:::

Go to 26 and 30 October.
::::

On the first minute of 26 October, 19 hours before Visso, it's 1 % for a 5 or more, and 0.1 % for a 6 or more. A day later it's 10 % and 0.7 %. On the midnight before Norcia it's 6 % and 0.5 %.

So the odds of a 6 or more were some five times those of the week before, and still 200 to 1 against it. Then it came. Was the forecast wrong? You can't tell from one event. To check a chance of 0.5 % you need thousands of weeks, and neighbouring nights don't count twice, since they share six of their seven days ([18.4](#xev-event-skill)).

And what about the count after Visso? All of its forecasts are far too low: 24 hours after it "all three" said 11 to 45 quakes, and 405 came. Most of them are Norcia's. But not all of the miss is. In less than four days from the first hour to Norcia more than 60 came, where the range for the whole week was 12 to 51. So Visso was richer than the model thought, too. With its five forecasts "all three" has 18 of 23 in the range, and is off by a factor of 2.3. A forecast of *how many* is a forecast for the weeks without another large one, plus a small chance of something else entirely. Say both parts.

This isn't a special weakness of our small model. The Italian operational system ran three models through the same months, two of them ETAS [@marzocchi2017]. A few days before Norcia it gave the chance of damaging shaking within 10 km of the town as about 5 % for the week. The missed quakes hurt it, too, but the other way round: its numbers were fixed beforehand, so parents that aren't in the list have no children, and the first forecasts were too low. They were corrected with factors from experience.

So what would you tell the civil protection ten hours after Amatrice? Something like this:

> This week we expect about 65 quakes of magnitude 3 or more, which people nearby can feel, and it's likely to be between 35 and 210. The chance of another one of magnitude 5 or more is about 4 in 10. The chance of one about as strong as last night is about 1 in 20. That's small, but it's far above that of a normal week. We'll tell you again tonight.

(xev-aftershock-forecast-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-aftershock-forecast-a1), one shock | a second strong one | the count is far too low, as after Visso | start again at the new shock, or ETAS |
| [A1](#xev-aftershock-forecast-a1), older sequences are like this one | a volcano, a swarm, another country | your data sit in the tail of the prior | numbers from that region |
| [A3](#xev-aftershock-forecast-a3), every family ends | hardly ever | — | keep it. If $n$ comes out close to 1, the far end of the range is loose, so say that |
| [A2](#xev-aftershock-forecast-a2), one rule for what's missed | stations are added, or a list from the day itself | $G$ drifts from shock to shock | read only quakes well above the edge |
| quakes that were missed have no children | always wrong a little | the forecast blames the others for them, and may promise a bit too much | draw the missing ones, too |
| magnitudes don't know the past | some say that small ones get rarer before a large one | — | nobody has shown that it helps in advance |

(xev-aftershock-forecast-which)=
## Which one to use

| It's … | Take |
|---|---|
| the first minutes | the published law, as it is, with its full range |
| the first day, one shock, no time | the published law, weighed with the quakes since the first hour, and a wider range |
| the first day, with ETAS | families that end, missed quakes counted, and borrowed numbers. They cost nothing, and they help most when the list is short |
| later | the same. The borrowed numbers matter less and less, the missed quakes don't |
| you need a map | [22.3](#xev-etas) for the *where* |
| somebody wants a yes or no | the chance, and what it is in a normal week. Never a yes or no |

If you remember one thing: **before you fit the first hours, write down what you know without them. Families end, the list has holes, and there were forty others before.**

(xev-aftershock-forecast-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $M$, $m$, $x$ | magnitude of the shock, of the smallest quake counted, of a quake | $\mathbb{R}$ | — |
| $a, b, c, p$ | the numbers of the published law | $\mathbb{R}$, $\mathbb{R}_{>0}$ | $c$: days |
| $\lambda(t)$ | quakes a day | $\mathbb{R}_{>0}$ | 1/day |
| $m_{1/2}(t)$, $G$ | magnitude at which half are seen, and how good the network is | $\mathbb{R}$ | — |
| $\Phi_i$, $S(t)$ | chance that quake $i$ is seen, and the share of all that are | $[0, 1]$ | — |
| $f(x)$ | law of the magnitudes, Gutenberg and Richter's | $\mathbb{R}_{>0}$ | — |
| $K$, $n$ | direct children of the shock, and of a quake averaged over all sizes | $\mathbb{R}_{>0}$, $(0, 1)$ | — |
| $H(t)$, $N(t)$ | share of the children that have come, and the whole family so far | $[0, 1]$, $\mathbb{R}_{>0}$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-seven-cases/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-seven-cases). The quakes are from Tan and others [@tan2021], [on Zenodo](https://doi.org/10.5281/zenodo.4736089), where Norcia has the magnitude of [@chiaraluce2017]. All ranges are 90 % ranges.
