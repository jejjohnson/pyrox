---
title: "5.2 · Picking the threshold: mean residual life"
subtitle: "Extremes and events · the limit laws"
short_title: "5.2 The threshold"
description: "Where do you draw the line? Too low and ordinary rain is in the fit, too high and there's nothing left to fit. The mean residual life plot should show it, and for València it bends at 30 mm. But 28 in 100 records without any bend look as bad. Seven rules on made-up climates whose storm of 100 years we know, and why it's better to let all lines vote than to pick one."
label: "xev-picking-threshold"
date: "2026-12-30"
keywords: ["extreme values", "threshold selection", "mean residual life", "mean excess", "parameter stability", "GPD", "peaks over threshold", "bias-variance trade", "cross-validation", "model averaging", "València", "rainfall", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GPD: generalised Pareto distribution
---

+++ {"part": "abstract"}

The generalised Pareto (GPD) of [5.1](#xev-gpd) holds above a line that's *high enough*. So how high is that? The classic answer is a plot: draw how much further a storm goes on average above every line, and take the place where the plot becomes straight. We make that plot for València. It bends near 30 mm, and the storm of 100 years drops from 323 mm to 231 mm if you move the line from 5 to 60 mm. Then we make the same plot for records that have no bend at all, and find that you can't tell them apart. So we test seven rules on made-up climates whose answer we know. No rule that picks one line wins everywhere. The one that never fails badly doesn't pick: it lets all lines vote, by how well they predict storms that they haven't seen.

+++

(xev-picking-threshold-problem)=
## The problem

In [5.1](#xev-gpd) we fitted a law to the 270 storms above 26.5 mm. Why 26.5? It's the 99th percentile of all days, a line that we took over from [3.1](#xev-thresholds). There's nothing special about it. And the answer depends on it:

| Line | Storms above it | Shape $\xi$ | Storm of 100 years |
|---|--:|--:|--:|
| 5 mm | 1,216 | 0.32 (0.25 to 0.39) | **323 mm** (256 to 422) |
| 10 mm | 801 | 0.31 (0.24 to 0.39) | 316 mm (244 to 432) |
| 20 mm | 396 | 0.29 (0.19 to 0.40) | 298 mm (226 to 424) |
| 26.5 mm | 270 | 0.27 (0.16 to 0.41) | 293 mm (221 to 431) |
| 40 mm | 138 | 0.14 (−0.01 to 0.31) | 247 mm (197 to 349) |
| 60 mm | 66 | 0.00 (−0.16 to 0.20) | **231 mm** (195 to 309) |

It's the same record in every row. With a low line the tail is heavy, with a high one it's an exponential. That's a difference of 90 mm for whoever builds the drains.

You're caught between two mistakes:

```text
  line too low  ◄──────────────────────────────►  line too high
  many storms                                        few storms
  a narrow range                                   a wide range
  around the wrong number              around the right number
        (bias)                                  (variance)
```

### Running example: València again

It's the record of [5.1](#xev-gpd), 88 years of daily rain, and a storm is over after two days below the line. For every line we decluster again. That matters: two storms above 40 mm can be one long storm above 5 mm.

(xev-picking-threshold-idea)=
## The idea

**ELI5: how much longer do I have to wait?** You stand at the bus stop. You've waited five minutes. How much longer will it be? If the buses are regular, less and less the longer you've stood there. If they come at random, always the same. And if there's a chance that the line has been cancelled, *more and more*: every minute without a bus makes it more likely that none is coming.

Rain is of the third kind. The question "it's already 40 mm above the line, how much further will it go?" has a name from life insurance, the mean residual life. **For a GPD the answer is a straight line.** So draw it, and look for the place where it becomes straight. From there on, the law holds.

:::{prf:algorithm} Where to draw the line
:label: xev-picking-threshold-alg

**Input:** a record, and a list of lines $u_1 < \dots < u_M$.

1. For each line, decluster, and take the mean excess ([Step 1](#xev-picking-threshold-step-1)).
2. Fit the GPD at each line, and see if its two numbers stay where they should ([Step 2](#xev-picking-threshold-step-2)).
3. Make the same plots for records from *one* exact law, so that you know what chance looks like ([Step 3](#xev-picking-threshold-step-3)).
4. Score each line's law on storms above the *highest* line that it hasn't seen, and let all lines vote with that weight ([Step 4](#xev-picking-threshold-step-4)).

**Output:** a level with a range that also covers what you don't know about the line.
:::

(xev-picking-threshold-steps)=
## The plots

(xev-picking-threshold-step-1)=
### Step 1: How much further does it go?

:::{prf:assumption} The excess over $u_0$ is a GPD
:label: xev-picking-threshold-a1
:enumerator: A1

There's a line $u_0$ above which the law is exact. Its scale is $\sigma_0$ and its shape is $\xi < 1$, so that it has a mean ([4.3](#xev-frechet)).
:::

The mean of a GPD is $\sigma / (1 - \xi)$. In [5.1](#xev-gpd-step-2) we saw what happens when you raise the line to $u$: the shape stays, and the scale becomes $\sigma_0 + \xi (u - u_0)$. Put the two together, and the mean excess is

$$
m(u) = \frac{\sigma_0 + \xi \, (u - u_0)}{1 - \xi}
$$ (xev-picking-threshold-eq-mean)

A straight line in $u$, with the slope $\xi / (1 - \xi)$. Going up means a heavy tail, flat is an exponential, and going down means that there's a ceiling. Without any fit, you read the shape from the slope.

From the record it's just a mean, and its error is the one of any mean:

$$
\hat m(u) = \frac{1}{K_u} \sum_{j=1}^{K_u} (y_j - u), \qquad \mathrm{se} = \frac{s_u}{\sqrt{K_u}}
$$ (xev-picking-threshold-eq-estimate)

Here $K_u$ is the number of storms above $u$, and $s_u$ the standard deviation of their excess.

::::{figure}
:label: fig-xev-picking-threshold-further

:::{anywidget} figures/picking_threshold.mjs
:css: figures/start.css

{
  "figure": "further",
  "alt": "The mean excess of the storms above a line, for lines from 5 to 100 millimetres, with its 90 per cent range. It climbs from 16 millimetres at a line of 5 to 29 at a line of 30, then more slowly to 43 at 81, and falls to 37 at the end while the range gets wide. A slider moves the line, and a button draws the straight line of the law fitted there"
}
:::

Move your line, and switch on the law that's fitted there. From 10 mm it ends above the storms, and from 60 mm it's flat.
::::

It's straight and steep up to about 28 mm. Then it bends, climbs less, and after 80 mm it falls. A textbook would say: there's your line, 30 mm.

Would you bet on it? On the right of the plot there are 25 storms, and each one is in every point to its left. So the points aren't independent, and a few large storms can bend the whole end.

(xev-picking-threshold-step-2)=
### Step 2: Do the two numbers stay?

The second classic plot fits the GPD at every line. If the law is exact from $u_0$ on, the shape doesn't move. The scale does, but we know how, so we take that out:

$$
\sigma^* = \sigma_u - \xi \, u
$$ (xev-picking-threshold-eq-scale)

That's the scale the law would have at a line of zero. Above $u_0$ it's a constant too.

::::{figure}
:label: fig-xev-picking-threshold-stable

:::{anywidget} figures/picking_threshold.mjs
:css: figures/start.css

{
  "figure": "stable",
  "alt": "The shape of the law fitted at each line from 5 to 100 millimetres, with its 90 per cent range. It stays near 0.3 up to 26 millimetres, falls to zero at 60, and stays there. A second button shows the scale brought back to zero, which stays near 10 millimetres and then climbs to 50"
}
:::

Pick a line. Its range is carried across, and you see which of the higher lines stay inside.
::::

The same story: quiet up to 26 mm, and then the shape slides from 0.3 to 0. It's *very* quiet before that, in fact. Between 5 and 20 mm it only moves from 0.32 to 0.29.

So now we have two flat parts, one below 26 mm and one above 55 mm. Which one is the tail? The theorem says the higher one. The range says that both could be: at 60 mm it goes from −0.16 to 0.20.

(xev-picking-threshold-step-3)=
### Step 3: What does chance look like?

Before you believe a bend, look at plots that have none. We take the law that was fitted at 5 mm and say that it's exact. Then we draw records from it, as long as ours, and make the same plot for each.

::::{figure}
:label: fig-xev-picking-threshold-lineup

:::{anywidget} figures/picking_threshold.mjs
:css: figures/start.css

{
  "figure": "lineup",
  "alt": "Six small plots of the mean excess against the line. One is València and five are made-up records from one exact law, and they all wander at the right end. A button shows which one is real, and another one shows the range of 2,000 made-up records, from 30 to 100 millimetres at the right end, with València near its lower edge"
}
:::

Six plots, and only one is real. Guess first. Then look at 2,000 made-up ones at once.
::::

Did you get it? Some of the made-up plots bend more than ours. València stays inside the 90 % band at every line, and it's at its lowest near the end, where 9 % of the made-up ones are lower. That sounds rare, but we've looked at 95 lines to find that place. **28 % of the made-up records get as low as that somewhere.**

It's like looking for a front in a noisy satellite image: search long enough and you'll find one. The mean residual life plot isn't wrong. But with 88 years it can't say if València's rain bends at 30 mm or not. And the two answers are 90 mm apart.

:::{aside}
Showing the real plot among made-up ones is called a line-up, like the one at the police station.
:::

(xev-picking-threshold-step-4)=
### Step 4: Let the lines vote

If the record can't pick a line, don't pick one. Give every line a weight by how well its law predicts, and mix the answers [@northrop2017]. It was made for wave heights in storms, where the same question comes up.

The trick is to compare all lines on the *same* storms. A law fitted at 5 mm sees 1,216 storms and one fitted at 60 mm sees 66, so their likelihoods have nothing to do with each other. But both say something about what happens above 60 mm. So that's where we score them:

:::{prf:assumption} The highest line is high enough
:label: xev-picking-threshold-a2
:enumerator: A2

Above the last line $u_M$ the GPD holds. And $u_M$ still has enough storms above it to score a law. Ours is 60 mm, with 66.
:::

For a line $u$, let $p_u$ be the share of days that start a storm above it. What does the law of line $u$ say about a day? Either there's no storm above $u_M$, or there's one with the peak $y$:

$$
\begin{aligned}
q_u(\text{no}) &= 1 - p_u \, S_u(u_M - u) \\
q_u(y) &= p_u \, g_u(y - u)
\end{aligned}
$$ (xev-picking-threshold-eq-day)

$S_u$ is the chance that a storm above $u$ also passes $u_M$, and $g_u$ is the density of the GPD. Each storm is scored *without* that storm, in the law and also in $p_u$. The sum of $\log q_u$ over all days is the score $\ell_u$, and the weight of the line is

$$
w_u = \frac{\mathrm{e}^{\ell_u}}{\sum_{v} \mathrm{e}^{\ell_v}}
$$ (xev-picking-threshold-eq-weight)

::::{figure}
:label: fig-xev-picking-threshold-levels

:::{anywidget} figures/picking_threshold.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "The storm of 100 years for twelve lines from 5 to 60 millimetres, each with its 90 per cent range: from 323 millimetres at the lowest line down to 231 at the highest. A green band from 199 to 386 around 258 is the mixture of all lines. Bars below show the weight of each line, from 5 per cent at the low ones to 15 per cent at 60"
}
:::

Point at a line. The bars are the votes, and the green band is what they say together.
::::

No line gets more than a sixth. The high ones have more to say, and the low ones aren't thrown out: from 5 to 26.5 mm they have 31 % together. The mixture says **258 mm, from 199 to 386**. It's wider than the range at 60 mm, and it should be: it also holds what we don't know about the line.

:::{dropdown} Code: every line, and the vote

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
from pyrox_xtreme.extraction import decluster_runs
from pyrox_xtreme.primitives import gpd_log_prob, gpd_log_survival, gpd_return_level

jax.config.update("jax_enable_x64", True)

# every day in València, from NOAA's GHCN-Daily
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(table.DATE))
rain = rain.reindex(pd.date_range("1938-01-01", "2025-12-31"))
rain = xr.DataArray(rain.to_numpy(), coords={"time": rain.index.to_numpy()}, dims="time")
days, years = rain.size, 88

lines = [5, 10, 20, 26.5, 40, 60]
peaks = {u: decluster_runs(rain.fillna(0.0), u, min_separation=2).dropna("time").values for u in lines}
top = peaks[60] - 60


def fit(excess):
    """The posterior on a grid: scale, shape and weight of every cell."""
    scale, shape = (a.ravel() for a in jnp.meshgrid(excess.mean() * jnp.linspace(0.35, 1.7, 41), jnp.linspace(-0.4, 0.7, 37)))
    prior = -0.5 * (scale / 50) ** 2 - 0.5 * (shape / 0.2) ** 2
    loglik = jax.vmap(lambda s, x: gpd_log_prob(excess, s, x).sum())(scale, shape)
    return scale, shape, jax.nn.softmax(prior + loglik)


def quantiles(values, weight, at=(0.5, 0.05, 0.95)):
    order = np.argsort(values)
    return np.interp(at, np.cumsum(weight[order]), values[order])


scores, answers = [], []
for u, y in peaks.items():
    excess = jnp.asarray(y - u)
    scale, shape, w = fit(excess)
    p = len(y) / days
    # each storm above 60 mm, by the posterior without it: 1 / E[1 / q]. The rate loses it too
    log_q = jnp.log((len(y) - 0.5) / days) + jax.vmap(lambda e: gpd_log_prob(e, scale, shape))(jnp.asarray(top + 60 - u))
    seen = -jax.nn.logsumexp(-log_q, axis=1, b=w).sum()
    quiet = w @ jnp.log1p(-p * jnp.exp(gpd_log_survival(60 - u, scale, shape)))
    scores.append(seen + (days - len(top)) * quiet)
    z = u + gpd_return_level(100 * len(y) / years, scale, shape)
    answers.append((np.asarray(z), np.asarray(w)))
    print(f"{u:>5} mm: {len(y):>4} storms, {excess.mean():.1f} mm further, 100-year storm {quantiles(*answers[-1]).round()}")

vote = np.asarray(jax.nn.softmax(jnp.asarray(scores)))
z = np.concatenate([z for z, _ in answers])
w = np.concatenate([v * w for v, (_, w) in zip(vote, answers)])
print("vote", vote.round(2), "together", quantiles(z, w).round())
```

It has six lines in place of twelve, and takes the number of storms a year as known. So the numbers are a little off from those above.
:::

(xev-picking-threshold-test)=
## Does it pay off?

For València we never learn the truth. So we make three climates where we know it, each with 1,216 storms above 5 mm in 88 years:

| Climate | Above 5 mm | Storm of 100 years |
|---|---|--:|
| **one law** | an exact GPD, with shape 0.32 | 318 mm |
| **a bend** | the same up to 30 mm, and an exponential above it | 179 mm |
| **never exact** | a stretched exponential, which only comes closer and closer to a GPD | 246 mm |

We draw 240 records from each and give them to seven rules. Three always take the same line. Three look at the data: the lowest line that passes a test of fit, as all above it do [@choulakian2001; @bader2018], the lowest line whose shape is inside the range of every higher one, and the line that's best on the hidden storms. The last one is the vote.

::::{figure}
:label: fig-xev-picking-threshold-rules

:::{anywidget} figures/picking_threshold.mjs
:css: figures/start.css

{
  "figure": "rules",
  "alt": "Seven rows of small strokes, one row for each rule and one stroke for the answer from each of 240 made-up records, with a black mark at the truth. For the climate with a bend, the rule that always takes 5 millimetres is far to the right of the truth and its range holds it in 1 per cent of the records, while the other rules are around the truth and hold it in 87 to 93 per cent"
}
:::

Each stroke is the answer from one record, and the number is how often the 90 % range holds the truth. Point at a rule.
::::

A 90 % range should hold the truth in 90 of 100 records. With 240 records, 2 or 3 points up or down are chance.

| Rule | One law | A bend | Never exact |
|---|--:|--:|--:|
| always 5 mm | 84 % | **1 %** | **0 %** |
| always 26.5 mm | 85 % | 90 % | 90 % |
| always 60 mm | 78 % | 92 % | 92 % |
| the lowest that fits | 80 % | 88 % | **78 %** |
| the shape is calm | 82 % | 87 % | 85 % |
| best on hidden storms | 76 % | 89 % | 83 % |
| **all lines, by vote** | **90 %** | **93 %** | **90 %** |

*How often the 90 % range holds the storm of 100 years.*

- **Too low is the expensive mistake.** If the law bends, a line at 5 mm is wrong in 99 records of 100, and it's sure of itself. Too high only costs you some width.
- **Clever rules don't beat a plain one.** The three that look at the data hold the truth no more often than "always 26.5 mm". They use the same storms twice, once to pick the line and once to fit the law, and the range knows nothing of the first time.
- **Passing a test means little.** "The lowest that fits" picks 5 to 15 mm in nearly half of the records that are never exact. The test doesn't see what's wrong. The storm of 100 years does.
- **The vote is the only one that's near 90 % three times.** You pay for it: 185 mm wide in the last climate, against 150 for the line at 26.5 mm.

And in the first climate nearly everyone is too low. That's our prior: it expects a shape near zero, and the truth is 0.32. The fewer storms you have, the more it pulls.

(xev-picking-threshold-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-picking-threshold-a1), a line where it's exact | always, a little | a shape that keeps on moving | take the line as part of what you don't know, and vote |
| $\xi < 1$ | losses, some floods | a mean excess that jumps with every new record | plot the median excess |
| [A2](#xev-picking-threshold-a2), the highest line | the law still changes above 60 mm | nothing, no line can tell you | a reason from the physics |
| storms are alike | two kinds of storm, say convective and frontal | a bend at the size where one takes over | split them first |

The last one is worth a thought here. València's largest rains are cold drops of the autumn, and its ordinary rain isn't. A bend at 30 mm would make sense. The plot can't prove it, but you know more than the plot.

(xev-picking-threshold-which)=
## Which one to use

| You want | Use |
|---|---|
| a level with an honest range | all lines, by vote |
| one line, for a simple report | a fixed high percentile that you chose *before* you looked, and its neighbours in a table |
| to see that a line is too low | the two plots, with a band from made-up records |
| lines for a thousand stations | the same percentile everywhere, or the vote. Nobody looks at a thousand plots |

If you remember one thing: **when two lines give two answers, that difference is part of the uncertainty.** Put it in the range, and don't choose it away.

In this chapter we stay with 26.5 mm, so that you can compare the pages. Next we take a rate and a tail, and look at [where a return level comes from](#xev-rate-and-tail).

(xev-picking-threshold-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $u$, $u_0$, $u_M$ | a line, the one above which the law is exact, and the highest one we try | $\mathbb{R}_{\ge 0}$ | mm |
| $y_j$ | peak of storm $j$ | $\mathbb{R}$ | mm |
| $K_u$ | how many storms are above $u$ | $\mathbb{N}$ | — |
| $m(u)$, $\hat m(u)$ | mean excess over $u$, in the law and in the record | $\mathbb{R}_{>0}$ | mm |
| $s_u$ | standard deviation of the excess over $u$ | $\mathbb{R}_{>0}$ | mm |
| $\sigma_u$, $\xi$ | scale and shape of the GPD at the line $u$ | $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, — |
| $\sigma^*$ | the scale brought back to a line of zero | $\mathbb{R}$ | mm |
| $p_u$ | share of days that start a storm above $u$ | $[0, 1]$ | — |
| $q_u$ | what the law of line $u$ says about a day | $\mathbb{R}_{\ge 0}$ | —, or mm⁻¹ |
| $\ell_u$, $w_u$ | score of a line, and its weight in the vote | $\mathbb{R}$, $[0, 1]$ | nats, — |

:::

:::{dropdown} Words

- **Threshold**: the line. Everything above it is an exceedance.
- **Mean residual life**, or mean excess: how much further it goes on average, given that it passed the line.
- **Parameter stability**: fit at many lines, and see if the numbers stay.
- **Bias–variance trade**: a low line gives a narrow range around the wrong number, a high line a wide one around the right number.
- **Line-up**: the real plot hidden among made-up ones.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-peaks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-peaks). Source of the days: NOAA [@menne2012].
