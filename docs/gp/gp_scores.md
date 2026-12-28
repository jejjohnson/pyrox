---
title: "17.2 · Scores: CRPS, coverage, rank histograms"
subtitle: "Gaussian processes · check"
short_title: "17.2 Scores"
description: "A Gaussian process forecasts El Niño up to a year ahead, 552 times. Its 90 % range holds in 87 % of the cases and its rank histogram is flat, so all is fine? No: in November it holds in 72 %, and in April in 98 %. What the common scores see, what they miss, and what to look at instead."
label: "gp-scores"
date: "2026-12-28"
keywords: ["Gaussian processes", "CRPS", "coverage", "calibration", "sharpness", "rank histogram", "probability integral transform", "energy score", "El Niño", "Niño 3.4", "diagnostix"]
abbreviations:
  GP: Gaussian process
  CRPS: continuous ranked probability score
---

+++ {"part": "abstract"}

A GP gives you a mean and an error bar. Are they any good? In this tutorial we forecast El Niño one to twelve months ahead, from every month since 1980, and check the forecasts with the usual tools: the CRPS, the coverage of the 90 % range, and the rank histogram. One year ahead, two of them say that all is fine, but the error bars are far too small in November and too large in April. We find this by looking at each calendar month alone. A simple repair works for long forecasts, and creates a new problem for short ones. Then we see that a forecast can have perfect scores for each month and still be useless for the year as a whole.

+++

(gp-scores-problem)=
## The problem

In [17.1](#gp-evidence) we compared models with each other, on the data that we have. The winner can still be bad. So now we make forecasts, wait for the truth, and compare. For a mean this is easy, you take the error. But a GP also says how sure it is, and we want to check this too.

### Running example: The next El Niño

Every few years, the trade winds over the Pacific get weak and warm water comes over to the east. This is El Niño, and it changes the weather in many parts of the world. To follow it, people take the average sea surface temperature in a box at the equator (5° S to 5° N, 170° W to 120° W), subtract what is normal for the month, and call the result **Niño 3.4**. Above 0.5 °C for some months it's an El Niño, below −0.5 °C a La Niña.

NOAA has this number for each month since 1854 [@huang2017]. We fit a GP to the years 1900 to 1979, and don't touch its settings again. Then we stand in December 1979, look at the last ten years, and forecast the next twelve months. Then we stand in January 1980, and so on. This gives 552 forecasts that we can check.

**How warm will it be in six months, and can we trust the error bar?**

::::{figure}
:label: fig-gp-scores-fan

:::{anywidget} figures/scores.mjs
:css: figures/start.css

{
  "figure": "fan",
  "alt": "The Niño 3.4 index from June 1994 to June 1997, and a forecast for the next twelve months with its 90 percent range. The index climbs to 2.5 degrees in the big El Niño of 1997, a bit above the range, and is back inside of it in the spring"
}
:::

Move the slider through 47 years. At its right end nobody knows the answer yet: this forecast was made in November 2026, in the middle of a very strong El Niño.
::::

:::{dropdown} Code: the index

The file is from NOAA and grows by one line every month. No login is needed. The newest months may still be revised, so your last digits can differ.

```python
import urllib.request

import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np

jax.config.update("jax_enable_x64", True)
FILE = "https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.el_nino.dat"
rows = np.array([row.split() for row in urllib.request.urlopen(FILE).read().decode().splitlines()], float)
year, month, y = rows[:, 0].astype(int), rows[:, 1].astype(int) - 1, rows[:, 4]
print(f"{len(y)} months, December 2015: {y[(year == 2015) & (month == 11)][0]:.1f} °C")
```
:::

(gp-scores-idea)=
## The idea

**ELI5: the weather app.** Your app says "90 % chance that it stays dry" on a hundred days. If it rained on ten of them, the app is honest. We call this **calibrated**. But an app that says "it rains on 30 % of all days here" every single day is honest too, and you would delete it. A good forecast is honest *and* as sure as it can be. The second part is called **sharp** [@gneiting2007].

:::{prf:algorithm} Check a forecast
:label: gp-scores-alg

**Input:** a mean and a standard deviation for each forecast, and what happened.

1. Hold out data as you will miss them: here the future, never single months from the middle.
2. Give each forecast one number that sees the error and the error bar, and average it: the CRPS ([Step 1](#gp-scores-step-1)).
3. Compare it with the CRPS of something simple ([Step 2](#gp-scores-step-2)).
4. Ask if the error bars are honest: coverage, and the histogram of where the truth fell ([Step 3](#gp-scores-step-3)).
5. Ask it again for each group that matters: a season, a region, a depth ([Step 4](#gp-scores-step-4)).
6. If you use many outputs together, check them together ([Step 5](#gp-scores-step-5)).

**Output:** a number to compare forecasts, and a list of the places where the error bars are wrong.
:::

(gp-scores-model)=
## The model

:::{prf:assumption} A swing that forgets
:label: gp-scores-a1
:enumerator: A1

$$
k(\tau) = \sigma_1^2 \exp\left( -\frac{\lvert \tau \rvert}{\ell_1} \right) \cos\left( \frac{2 \pi \tau}{P} \right) + \sigma_2^2 \exp\left( -\frac{\lvert \tau \rvert}{\ell_2} \right)
$$ (gp-scores-eq-kernel)

El Niño comes back, but not on time. So we take a wave with the period $P$ and let it forget its phase after a time $\ell_1$. The second part is red noise for the rest. The index has an unknown mean (1 °C wide) and a little noise $\sigma$.
:::

:::{prf:assumption} Every month is the same
:label: gp-scores-a2
:enumerator: A2

The kernel only knows the time between two months, not which months they are. **Remember this one.**
:::

:::{prf:assumption} The past is like the future
:label: gp-scores-a3
:enumerator: A3

The settings of 1900 to 1979 still hold after 1980.
:::

The evidence likes a period of 3.2 years and a memory of 1.2 years, so the wave is hardly there for one turn. A forecast is the usual GP prediction. If you stand in month $n$, the index $h$ months later has the distribution

$$
y_{n+h} \mid y_1, \dots, y_n \sim \mathcal{N}(\mu, s^2)
$$ (gp-scores-eq-forecast)

Here $s$ includes the noise, since we compare with a reading and not with the hidden function. This is a classic mistake: with precise data nobody sees it, and with noisy data the error bars look much too small.

:::{dropdown} Code: 552 forecasts

```python
# fitted to the evidence of 1900 to 1979 (a minute): °C and years
SETTINGS = {
    "calm": dict(swing=0.804, memory=1.206, period=3.233, slow=0.268, slow_memory=1.44, noise=0.005),
    "season": dict(swing=0.816, memory=1.289, period=3.68, slow=0.163, slow_memory=50.0, noise=0.087),
}
train = (year >= 1900) & (year < 1980)
spread = np.array([y[train & (month == m)].std() for m in range(12)])
season = spread / spread.mean()
PAST, LEADS = 120, 12
starts = np.arange(np.flatnonzero(year == 1980)[0] - 1, np.flatnonzero((year == 2026) & (month == 10))[0] - LEADS + 1)
new = starts[:, None] + np.arange(1, LEADS + 1)
seen = y[new]


def covariance(kind, first_month):
    """Of 132 months in a row: the kernel, the unknown mean and the noise."""
    s, t = SETTINGS[kind], jnp.arange(PAST + LEADS)[:, None] / 12
    swing = kl.Matern(nu=0.5, lengthscale=s["memory"], variance=s["swing"] ** 2) * kl.Cosine(period=s["period"])
    K = (swing + kl.Matern(nu=0.5, lengthscale=s["slow_memory"], variance=s["slow"] ** 2))(t, t)
    c = season[(first_month + np.arange(len(t))) % 12] if kind == "season" else np.ones(len(t))
    return (c[:, None] * K * c + 1.0**2 + s["noise"] ** 2 * jnp.eye(len(t)))


def forecast(kind):
    """Mean (starts, 12) and covariance (starts, 12, 12) of the next twelve months."""
    mean, C = np.zeros((len(starts), LEADS)), np.zeros((len(starts), LEADS, LEADS))
    for m in range(12):  # the weights only depend on the calendar month
        same = np.flatnonzero(month[starts] == m)
        A = covariance(kind, (m + 1 - PAST) % 12)
        past = lx.MatrixLinearOperator(A[:PAST, :PAST], lx.positive_semidefinite_tag)
        W = np.asarray(gl.solve_columns(past, A[:PAST, PAST:]))
        mean[same] = y[starts[same][:, None] + np.arange(1 - PAST, 1)] @ W
        C[same] = A[PAST:, PAST:] - A[PAST:, :PAST] @ W
    return mean, C


made = {kind: forecast(kind) for kind in SETTINGS}
print(len(starts), "forecasts of 12 months each")
```
:::

(gp-scores-step-1)=
### Step 1: One number for the error and its bar

We draw the forecast as a curve $F(x)$, the probability that the index stays below $x$. The truth $y$ is a curve too: 0 below $y$ and 1 above it. The {term}`CRPS <CRPS>` is the area between the two, with the distance squared:

$$
\mathrm{CRPS}(F, y) = \int \left( F(x) - \mathbb{1}[x \geq y] \right)^2 \mathrm{d}x
$$ (gp-scores-eq-crps)

::::{figure}
:label: fig-gp-scores-crps

:::{anywidget} figures/scores.mjs
:css: figures/start.css

{
  "figure": "crps",
  "alt": "The probability curve of a forecast and the step at the truth, 1 degree. The area between them is shaded. It gets larger if the forecast is too far away, and also if it is too wide"
}
:::

Move the forecast away from the truth and find the best standard deviation for it. Then put it on the truth, and make it as narrow as you can.
::::

For a Gaussian there's a formula. With $z = (y - \mu) / s$, and the density $\varphi$ and the distribution function $\Phi$ of a standard Gaussian,

$$
\mathrm{CRPS} = s \left( z (2 \Phi(z) - 1) + 2 \varphi(z) - \frac{1}{\sqrt{\pi}} \right)
$$ (gp-scores-eq-gaussian)

Three things make it handy:

- **It's in °C.** You can explain it to somebody. For a forecast without error bars, it's just the absolute error.
- **You can't cheat it.** On average, you get the best score if you say what you believe. Scores with this property are called proper [@gneiting2007strictly]. The coverage alone isn't one of them.
- **It isn't dramatic.** The log score from [17.1](#gp-evidence) is proper too, but it punishes a surprise much more. Put the forecast at −1 °C with a standard deviation of 0.2 °C, and compare the two numbers below the figure. One broken sensor can ruin your mean log score.

(gp-scores-step-2)=
### Step 2: Better than what?

A CRPS of 0.44 °C, is this good? You only know if you have a rival. We take two that cost nothing:

- **a normal year**: the mean and the spread of the same calendar month over the last 30 years. (In the literature: climatology.)
- **it stays as it is**: the last value, with an error bar from how much the index changed over the same time before 1980. (Persistence.)

::::{figure}
:label: fig-gp-scores-leads

:::{anywidget} figures/scores.mjs
:css: figures/start.css

{
  "figure": "leads",
  "alt": "CRPS against the months ahead. A normal year is flat at 0.5 degrees. The value that stays starts at 0.15 and climbs to 0.73. Both GPs start at 0.14, stay below the others until eight months ahead, and end at 0.53, the same as a normal year"
}
:::

Average over 552 forecasts for each number of months. Switch to "How sure it is" for the error bars.
::::

One month ahead, "it stays as it is" is almost as good as the GP. After six months it's worse than a normal year, and the GP is better than both (0.44 against 0.50 °C). **From nine months on, we can't show that the GP beats a normal year.** This isn't a problem of this page alone, forecasts of El Niño through the spring are hard for everybody [@barnston2012].

"A normal year" is an honest forecast, and it's useless for planning. That's why you need the rival next to the calibration.

(gp-scores-step-3)=
### Step 3: Are the error bars honest?

Uses [A3](#gp-scores-a3).

**Coverage** is the simplest check: count how often the truth is in the 90 % range. For a more complete picture, ask where the truth fell in the forecast:

$$
u = F(y) = \Phi\left( \frac{y - \mu}{s} \right)
$$ (gp-scores-eq-pit)

0.5 means in the middle, 0.02 means far below. For an honest forecast, all values of $u$ are equally likely, so their histogram is flat. $u$ has the long name probability integral transform (PIT). If your forecast is an ensemble and not a Gaussian, you take the rank of the truth among the members, and get the {term}`rank histogram <Rank histogram>` [@hamill2001].

::::{figure}
:label: fig-gp-scores-histogram

:::{anywidget} figures/scores.mjs
:css: figures/start.css

{
  "figure": "histogram",
  "alt": "Histogram of where the truth fell, in ten bins. For six months ahead all bars are about 55 high. If the error bars are halved, the outer bars grow to more than 100 and the histogram looks like a U. If they are doubled, it becomes a hill"
}
:::

Stretch the error bars and learn the shapes: a U if they're too short, a hill if they're too long.
::::

| Months ahead | Typical error | What the GP said | In the 90 % range | Histogram |
|--:|--:|--:|--:|---|
| 1 | 0.24 °C | 0.32 °C | 98 % | a hill |
| 6 | 0.78 °C | 0.74 °C | 89 % | flat |
| 12 | 0.95 °C | 0.85 °C | 87 % | flat |

- **One month ahead, the error bars are too long.** We think that this is because of the data: the settings come from 1900 to 1979, when a few ships measured with buckets, and today's data are smoother from month to month. If you shrink the bars by a quarter, most of the hill is gone.
- **For six and twelve months it looks fine.**

And how flat is flat? The bars go up and down, and our forecasts overlap: the ones from May and June 1997 are wrong for the same reason. So we need to know what a *perfect* forecast gets. We draw 1,000 records from the GP and forecast them with the same GP. This is the grey band. For twelve months, 82 % of the perfect forecasts have a histogram that is less flat than ours. So there's nothing to complain about. Or is there?

(gp-scores-step-4)=
### Step 4: Flat on average, wrong by season

Uses [A2](#gp-scores-a2).

El Niño has its name from Christmas. Its peaks are nearly always between November and January, and in spring it falls apart. So the index varies a lot in winter (1.1 °C) and half as much in May (0.6 °C). But our GP thinks that all months are the same. So let's count for each calendar month alone:

::::{figure}
:label: fig-gp-scores-months

:::{anywidget} figures/scores.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "Share of truths in the 90 percent range for each calendar month, twelve months ahead. For the simple GP it is 98 percent in April and May and falls to 72 percent in November. For the GP that knows the seasons it is between 80 and 91 percent. Three months ahead it is the other way round: the second GP falls to 74 percent in June"
}
:::

Each point has 46 years behind it, so it can be off by 7 % just by luck (the grey band).
::::

**Twelve months ahead, the 90 % range holds in 98 % of the Aprils and in 72 % of the Novembers.** The two errors cancel, and the total looks fine. The histogram has the same problem: a U from the winter plus a hill from the spring gives something flat. Out of 1,000 perfect forecasts, only one had such large differences between the months.

And the winter is what people ask about! So "my 90 % range holds in 87 %" is a true sentence that doesn't help them.

The repair follows from what we saw. We multiply the kernel with a factor $c$ for the calendar month, the spread of this month before 1980:

$$
k_{\text{season}}(t, t') = c(t) k(t - t') c(t')
$$ (gp-scores-eq-season)

This is what kernellib calls `Modulated`. Now all months are between 80 % and 91 %, twelve months ahead, which is what a perfect forecast gets too. The evidence prefers this kernel too (by 3.4 nats, although we took the twelve factors from the same years, so this wasn't quite fair), and the CRPS for six months goes from 0.44 to 0.41 °C. 

**But switch the figure to three months ahead: there the repair made it worse!** The range now holds in 74 % of the Junes only. Before, the differences between the months were no larger than luck. We think this is because the spread of a month isn't the same as how hard it is to forecast. Mays are calm, so the new GP is very sure about them. But spring is just when an El Niño falls apart, and this is hard to see coming. One factor for each month can't say "calm, but hard to predict". The mean CRPS for three months got better all the same (0.28 against 0.30 °C), so without the figure we wouldn't know.

:::{dropdown} Code: the scores, for all months and for each one

This continues with the forecasts from above. All scores are from diagnostix.

```python
from diagnostix.skill import coverage_gaussian, crps_gaussian, pit_gaussian

h = 11  # twelve months ahead
for kind, (mean, C) in made.items():
    m, s, truth = mean[:, h], np.sqrt(C[:, h, h]), seen[:, h]
    print(f"{kind}: CRPS {crps_gaussian(m, s, truth).mean():.2f} °C, in the 90 % range {coverage_gaussian(m, s, truth, level=0.9):.0%}")
    print("  histogram", np.histogram(pit_gaussian(m, s, truth), 10, (0, 1))[0])
    by_month = [coverage_gaussian(m, s, truth, level=0.9, valid=month[new[:, h]] == k) for k in range(12)]
    print("  January to December, %:", *(f"{100 * float(c):.0f}" for c in by_month))
```
:::

(gp-scores-step-5)=
### Step 5: Twelve good months can make a bad year

Until now we looked at one month at a time. But a fishing company may ask for the average of the next year, or for its highest month. For this you need whole paths, and a GP can draw them, since it has the full covariance of the twelve months.

What if we only had the twelve error bars? We make this forecast too. We take 100 paths of the GP, and for each month we shuffle the 100 members. Every single month has exactly the same numbers as before, only the connection between the months is gone.

::::{figure}
:label: fig-gp-scores-paths

:::{anywidget} figures/scores.mjs
:css: figures/start.css

{
  "figure": "paths",
  "alt": "Twelve paths for the year after June 1997. They bend slowly, and some of them go up to 4 degrees like a real El Niño. After the shuffling they jump up and down by one or two degrees from month to month"
}
:::

Shuffle the months, and watch which numbers change.
::::

| | Paths of the GP | Shuffled |
|---|--:|--:|
| CRPS, month by month | 0.392 °C | 0.392 °C |
| in the 90 % range, month by month | 89 % | 89 % |
| **average of the year** in its 90 % range | 86 % | **44 %** |
| **highest month** in its 90 % range | 84 % | **52 %** |
| energy score | 1.59 °C | 1.67 °C |

**No score for single months can see this.** The shuffled forecast thinks that errors cancel over the year, and this isn't true: if April is too warm, then May is too. So its range for the average is almost three times too narrow. The same happens in space. If you want the heat content of a basin, then a map with a perfect error bar in each pixel isn't enough.

The {term}`energy score <Energy score>` is the CRPS for whole vectors, with distances instead of absolute values. It is proper, and it does prefer the real paths. But only by 5 %, while the average of the year is broken. So don't rely on it alone. **Compute the quantity that you need from each member, and check this one.**

:::{dropdown} Code: paths against shuffled paths

```python
from diagnostix.skill import coverage, crps, energy_score

rng = np.random.default_rng(0)
mean, C = made["season"]
noise = rng.standard_normal((100, *mean.shape))
paths = mean + np.einsum("shk,msk->msh", np.linalg.cholesky(C), noise)  # member, start, month
shuffled = rng.permuted(paths, axis=0)  # each month gets its own order of the members
for name, e in {"paths": paths, "shuffled": shuffled}.items():
    print(f"{name}: CRPS {crps(e, seen).mean():.2f}, energy score {energy_score(e, seen, axis=-1).mean():.2f},",
          f"yearly mean in its 90 % range {coverage(e.mean(-1), seen.mean(-1), level=0.9):.0%}")
```
:::

(gp-scores-test)=
## Does it hold?

**How many forecasts are 552?** Not 552. Neighbouring ones share most of their months. If we compare the two GPs for six months ahead, the differences are worth about 73 independent cases, and against a normal year it's 44. A test that knows this (Diebold–Mariano) says: the seasons help for six months (2.8 standard errors), maybe for three (1.7), and for twelve we can't tell (0.6). If you treat all 552 as independent, much more looks significant than there is.

**Hide the future, not a random month.** If we hide single months from the middle and fill them in, our GP is wrong by 0.13 °C. One month into the future, it's 0.24 °C, and six months are 0.78 °C. With random hold-outs you would publish the first number.

**Don't score the big ones alone.** It's tempting to say "I only care about strong El Niños, so I check the forecasts for those". We tried it with a forecast that adds 0.5 °C to everything:

| Mean CRPS | Honest GP | GP + 0.5 °C |
|---|--:|--:|
| all months | **0.39 °C** | 0.51 °C |
| only months that were above 1.5 °C | 0.95 °C | **0.63 °C** |
| weighted: only temperatures above 1.5 °C count, in all months | **0.025 °C** | 0.027 °C |

If you select the cases by what happened, then whoever cries wolf wins. This is called the forecaster's dilemma [@lerch2017]. The way out is in the last row: keep all cases, but only count the part of the CRPS above the threshold (`threshold_weighted_crps`). Selecting by something that you knew *before*, such as the month in Step 4, is fine.

(gp-scores-cost)=
## What it costs

For $M$ members and $N$ forecasts:

| What | Work | Here |
|---|---|--:|
| fit the settings of a GP to 960 months | $\mathcal{O}(N^3)$ for each step | 20 seconds |
| 552 forecasts of 12 months | 12 solves with 120 readings | under a second |
| CRPS, coverage, histogram of a Gaussian | $\mathcal{O}(N)$ | nothing |
| CRPS of an ensemble | $\mathcal{O}(N M \log M)$, with sorting | nothing |
| energy score | $\mathcal{O}(N M^2)$, all pairs of members | a second |
| 1,000 perfect forecasts for the grey band | 1,000 times all of the above | 10 seconds |

Checking is cheap. Everything on this page together took about a minute.

(gp-scores-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-scores-a1), a Gaussian | strong El Niños are stronger than strong La Niñas | the last bar of the histogram is the highest one, as in ours for twelve months | warp the index ([12.1](#gp-mean) has other ways), or use another likelihood |
| [A2](#gp-scores-a2), all months are the same | seasons, regions, depths | nothing, if you only look at the total | check each group alone |
| [A3](#gp-scores-a3), the past is like the future | better instruments, a warmer ocean | a hill, a U or a slope that grows with the years | fit to the recent past, and check again |
| the cases are independent | forecasts overlap, or pixels are neighbours | too much looks significant | count blocks, or simulate perfect forecasts |

A flat histogram is needed, but it isn't enough. In a classic example, three wrong forecasts together make a flat one [@hamill2001]. Ours needed only two seasons.

(gp-scores-which)=
## Which one to use

| Your question | Take |
|---|---|
| Which of two forecasts is better? | the mean CRPS, next to the one of a simple rival |
| Are the error bars too short or too long? | the histogram. Coverage if you only have space for one number |
| Can I trust it in my season, my region? | the coverage there, and only there |
| Can I trust a sum, a maximum, a duration? | compute it for each member, then take the same scores |
| Does it get the extremes? | the threshold-weighted CRPS, over all cases |
| Is the difference real? | a test that knows the overlap, or simulated perfect forecasts |

If you remember one thing: **a calibrated forecast is calibrated for the group that you checked, and for nothing else.** So check the group that you'll use.

(gp-scores-chapter)=
## Chapter 17 on one page

| | You ask … | Take | In our example |
|---|---|---|---|
| [17.1](#gp-evidence) | which model is a good story for all of the data? | the evidence, for several priors | probably no clock in the ice, but it depends on the prior |
| [17.1](#gp-evidence) | which model fills a gap? | leave out what will be missing | a lost piece of 1,000 years costs twice the error of a lost reading |
| 17.2 | is the forecast good? | CRPS, against a simple rival | better than a normal year for about seven months |
| 17.2 | are its error bars honest? | coverage and histogram, for each group | fine in total, 72 % in November (a year ahead) |
| 17.2 | can I add up its outputs? | the same scores for the sum | only with whole paths |

Now that we know how sure we can be, we can decide something. This is [chapter 18](#gp-ch18).

(gp-scores-words)=
## Words and symbols

:::{glossary}
CRPS
: Continuous ranked probability score. The squared distance between the forecast's distribution function and the step at the truth, added up. It has the unit of the data, and lower is better.

Rank histogram
: How often the truth is the smallest, the second smallest, …, the largest among the members of an ensemble. It is flat if the truth could be one of the members.

Energy score
: The CRPS for vectors: the mean distance of the members from the truth, minus half of the mean distance between two members.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_n$ | Niño 3.4 in month $n$ | $\mathbb{R}$ | °C |
| $h$ | months ahead | 1 to 12 | months |
| $k$, $\tau$ | kernel, time between two months | $\mathbb{R}$ | °C², years |
| $\sigma_1$, $\ell_1$, $P$ | size, memory and period of the swing | $\mathbb{R}_{>0}$ | °C, years, years |
| $\sigma_2$, $\ell_2$, $\sigma$ | size and memory of the rest, noise | $\mathbb{R}_{>0}$ | °C, years, °C |
| $\mu$, $s$ | mean and standard deviation of a forecast | $\mathbb{R}$ | °C |
| $F$ | distribution function of a forecast | $[0, 1]$ | — |
| $z$, $u$ | where the truth fell: in standard deviations, and as a probability | $\mathbb{R}$, $[0, 1]$ | — |
| $c(t)$ | factor of a calendar month | $\mathbb{R}_{>0}$ | — |
| $N$, $M$ | forecasts and members | 552, 100 | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/gp-el-nino/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-el-nino).
