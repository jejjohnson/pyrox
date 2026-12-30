---
title: "16.3 · A Bayesian Hawkes and its branching ratio"
subtitle: "Extremes and events · self-exciting events"
short_title: "16.3 A Bayesian Hawkes"
description: "How many quakes does a quake set off, and how sure are we? We put a prior on the branching ratio of a Hawkes process, watch it move day after day through the 2016 sequence in Central Italy, and see what it depends on: the prior, the kernel, and the smallest quake that counts."
label: "xev-branching"
date: "2026-12-30"
keywords: ["Hawkes process", "branching ratio", "Bayesian inference", "prior", "NUTS", "NumPyro", "stability", "criticality", "aftershocks", "Central Italy", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

The **branching ratio** is the number of quakes that a quake sets off, on average. Below 1 every sequence dies out. Above 1 it can go on for ever. So you want to know how sure you are. Three days after the shock of Amatrice, with 113 quakes, all we can say is 0.80 to 0.99. That's a family of 5 quakes, or of 131. After a year the range is 0.71 to 0.80, and the prior doesn't matter any more. But another kernel gives 0.86 to 0.92. **The range only knows the noise. It doesn't know that your model is wrong.** What does help is to fit again each morning: then the 90 % range of the power law has the right number of quakes on 90 % of the days.

+++

(xev-branching-problem)=
## The problem

It's 27 August 2016. Three days ago a large quake hit Amatrice, and since then more than a hundred have followed. You have one question: **will it stop?**

A Hawkes process has a number for that, the branching ratio $n^\star$ of [16.1](#xev-hawkes). If a quake sets off less than one other quake on average, the sequence dies out. If it's more than one, each generation is larger than the last. The whole answer depends on which side of 1 you are.

The most likely value on that day is 0.96. Fine. But is it 0.96, give or take 0.01? Or are 0.8 and 1.1 just as possible? For this we need a posterior, and that needs a prior.

### Running example: day by day

We stay with the quakes of [16.1](#xev-hawkes), of magnitude 3 and more. But now we don't wait until the year is over. We look at three moments: after 12 days (113 quakes), after two months (202) and after the year (1,038).

(xev-branching-idea)=
## The idea

**ELI5: how many people catch your cold?** In an epidemic everyone talks about $R$, the number of people that a sick person infects. Below 1 the epidemic fades. Above 1 it grows. In the first week, with ten sick people, nobody knows $R$ well. After a thousand cases they do. The branching ratio is the $R$ of the quakes.

And there's a second lesson from epidemics. $R$ depends on whom you test. If you only count the people in hospital, you miss the infections in between, and $R$ looks different. We'll see the same with small quakes.

:::{prf:algorithm} How sure are we?
:label: xev-branching-alg

**Input:** the times of the events until today.

1. Choose a prior for the branching ratio itself, and look at what it says about families ([Step 1](#xev-branching-step-1)).
2. Draw from the posterior ([Step 2](#xev-branching-step-2)).
3. Turn each draw into what you want to know: is it below 1, and how large is a family? ([Step 3](#xev-branching-step-3))
4. Tomorrow, do it again ([Step 4](#xev-branching-step-4)).

**Output:** a range for the branching ratio, and for the number of events next week.
:::

(xev-branching-model)=
## The model

(xev-branching-step-1)=
### Step 1: A prior you can read

The rate is the one of [16.1](#xev-hawkes), with a background $\mu_b$, the children $n^\star$ and their mean delay $w$:

$$
\lambda(t \mid \mathcal{H}_t) = \mu_b + \sum_{t_k < t} \frac{n^\star}{w}\, e^{-(t - t_k)/w}
$$ (xev-branching-eq-rate)

`pyrox-xtreme` writes the same with a jump $\alpha = n^\star/w$ and a decay $\beta = 1/w$. Don't put your priors on those two. The branching ratio is then $\alpha/\beta$, and if both have the same prior, half of it is above 1. You'd say something strong about the only number that matters, and you wouldn't notice. So we put the prior on $n^\star$ and $w$:

$$
\begin{aligned}
n^\star &\sim \text{Uniform}(0, 1) \\
\log \mu_b &\sim \mathcal{N}(\log 0.5,\ 1.5^2) \\
\log w &\sim \mathcal{N}(\log 0.1,\ 1.5^2)
\end{aligned}
$$ (xev-branching-eq-prior)

$\mu_b$ is in quakes a day and $w$ in days. A width of 1.5 on the log scale is wide: a factor of 12 up or down is still inside 90 %.

:::{prf:assumption} The sequence ends
:label: xev-branching-a1
:enumerator: A1

$n^\star < 1$. We build it into the prior.
:::

Is a flat prior innocent? Look at the families. With $n^\star$ children a family has $S = 1/(1 - n^\star)$ quakes on average, and if $n^\star$ is flat, then

$$
p(S > s) = \frac{1}{s}
$$ (xev-branching-eq-tail)

Half of the prior says fewer than 2 quakes, and 1 % says more than 100. That's a power law, with a mean that is infinite. It's what "I have no idea" means here.

To see how much the prior matters we try two others. One belongs to somebody who doesn't believe in triggering, $\text{Beta}(2, 6)$, with a mean of 0.25. The other one drops [A1](#xev-branching-a1) and allows more than 1:

::::{figure}
:label: fig-xev-branching-prior

:::{anywidget} figures/branching.mjs
:css: figures/start.css

{
  "figure": "prior",
  "alt": "The prior as a line and the posterior as bars, against the number of children of a quake. After 12 days the bars pile up against 1 with a flat prior, sit around 0.8 with the prior for few children, and go past 1 with the open one. After the year all three have the same narrow peak at 0.75"
}
:::

Choose a prior, then a record. Watch how the bars forget the line.
::::

| Children $n^\star$ | 12 days | Two months | The year |
|---|--:|--:|--:|
| flat | 0.92 | 0.75 | 0.75 |
| | 0.80 to 0.99 | 0.64 to 0.86 | 0.71 to 0.80 |
| few children | 0.79 | 0.68 | 0.74 |
| | 0.69 to 0.88 | 0.60 to 0.78 | 0.70 to 0.79 |
| above 1 too | 0.96 | 0.74 | 0.75 |
| | 0.82 to 1.11 | 0.64 to 0.85 | 0.71 to 0.80 |

These are medians and 90 % ranges, with the exponential kernel. **With a hundred quakes your prior is a good part of the answer. With a thousand it's gone.** At least for this kernel: [further down](#xev-branching-kernel) the power law isn't done with it.

(xev-branching-step-2)=
### Step 2: Draw from the posterior

There are three numbers and a likelihood that is fast, so NUTS does it in some seconds. The likelihood is the function `exp_hawkes_log_prob`, and it goes into the model with `numpyro.factor`:

:::{dropdown} Code: the posterior with NumPyro

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.primitives import exp_hawkes_log_prob

jax.config.update("jax_enable_x64", True)

# the catalogue of Tan and others (2021), 106 MB
source = "https://zenodo.org/api/records/4736089/files/Amatrice_CAT5.v20210504.csv/content"
table = pd.read_csv(source)
table = table[(table.split == 0) & (table.mw >= 3)]
when = pd.to_datetime(table[["year", "month", "day", "hour", "minute"]])
days = (when - pd.Timestamp("2016-08-15")).dt.total_seconds() / 86400 + table.second / 86400

# of two quakes within 10 seconds, keep the first
times = []
for day in np.sort(days):
    if not times or day - times[-1] > 10 / 86400:
        times.append(day)
times = np.array(times)


def model(seen, until):
    background = numpyro.sample("background", dist.LogNormal(np.log(0.5), 1.5))
    children = numpyro.sample("children", dist.Uniform(0, 1))
    delay = numpyro.sample("delay", dist.LogNormal(np.log(0.1), 1.5))
    numpyro.deterministic("family", 1 / (1 - children))
    # the package's alpha is the height of the jump, and beta is one over the mean delay
    every = jnp.ones(len(seen), bool)
    log_prob = exp_hawkes_log_prob(seen, every, until, background, children / delay, 1 / delay)
    numpyro.factor("quakes", log_prob)


for until in (12.0, 62.0):
    seen = jnp.array(times[times < until])
    chain = MCMC(NUTS(model), num_warmup=500, num_samples=2000, progress_bar=False)
    chain.run(jax.random.key(0), seen, until)
    draws = chain.get_samples()
    print(f"after {until:.0f} days, {len(seen)} quakes")
    for name in ("children", "family"):
        print(name, np.quantile(draws[name], [0.5, 0.05, 0.95]).round(2))
```
:::

For this page we need 700 posteriors and not one. So there we use a quicker way: draws around the peak, with weights. For the record of two months both ways give the same ranges, to within 0.01 for $n^\star$.

(xev-branching-step-3)=
### Step 3: From children to families

A draw of $n^\star$ is also a draw of the family size. Just compute $1/(1 - n^\star)$ for each one:

::::{figure}
:label: fig-xev-branching-family

:::{anywidget} figures/branching.mjs
:css: figures/start.css

{
  "figure": "family",
  "alt": "The mean size of a family against the number of children, on a log scale. The curve is flat on the left and shoots up near 1. After 12 days the range of the children, 0.80 to 0.99, becomes 5 to 131 quakes. After the year it's 3 to 5"
}
:::

The same range on both axes. Near 1 the curve is steep.
::::

| After | Children | Quakes in a family |
|---|--:|--:|
| 12 days | 0.80 to 0.99 | 5 to 131 |
| two months | 0.64 to 0.86 | 3 to 7 |
| the year | 0.71 to 0.80 | 3 to 5 |

0.80 or 0.99 looks like a detail. **But it's the difference between "it's nearly over" and "it has just started".** So don't report the most likely $n^\star$ with an error bar. Report what you do with it.

And will it stop? With the open prior you can ask. After 12 days the chance that $n^\star$ is above 1 is 34 %. After two months it's practically zero. That's still for the exponential kernel, and we'll come back to it.

(xev-branching-step-4)=
### Step 4: Do it again tomorrow

There's no reason to wait two months. Each morning there are new quakes, and we fit again with all of them:

::::{figure}
:label: fig-xev-branching-growing

:::{anywidget} figures/branching.mjs
:css: figures/start.css

{
  "figure": "growing",
  "alt": "The branching ratio with its 90 percent range from the end of August to August. Both kernels start near 0.95. The exponential falls to 0.74 in October, jumps to 0.87 after the shocks at the end of the month, and settles at 0.75. The power law stays above it, from 0.88 to 0.96, and ends at 0.90. In the end the two ranges don't touch"
}
:::

What we knew on each day, with a flat prior. Touch the plot to read one.
::::

The range gets narrow, as it should. But look at the end of October. In a week the exponential goes from 0.75 to 0.87, to the edge of what it thought possible, and in the winter it comes all the way back. The power law moves too, but half as much. It's a hint that the number isn't constant, or that the kernel is wrong.

Now the forecast. For each draw of the numbers we make one continuation of the next seven days, so the range has both parts in it: the luck of the quakes, and what we don't know about the numbers.

$$
p(m \mid \mathcal{H}_t) = \int p(m \mid \theta, \mathcal{H}_t)\, p(\theta \mid \mathcal{H}_t)\, \mathrm{d}\theta
$$ (xev-branching-eq-forecast)

$m$ is the number of quakes, and $\theta$ has all the numbers of the model.

::::{figure}
:label: fig-xev-branching-week

:::{anywidget} figures/branching.mjs
:css: figures/start.css

{
  "figure": "week",
  "alt": "The number of quakes in the next seven days: dots for what came, and the range that was forecast on that morning. The power law follows the dots down after each shock, and its range holds 90 percent of them. The exponential stays near 20 or 30 all year, and most of the dots of the quiet months lie below its range"
}
:::

Each day has its own fit. Switch between the models, and between all the draws and only the peak.
::::

[16.2](#xev-kernels) made the same forecasts, but it fitted once, after two months, and never again. On the same 298 days:

| | Exponential | Power law |
|---|--:|--:|
| **fitted once:** off by a factor of | 4.1 | 3.5 |
| the count is in the 90 % range | 53 % | 68 % |
| **fitted each morning:** off by a factor of | 5.3 | **2.8** |
| the count is in the 90 % range | 40 % | **88 %** |

**The power law learns, and its range becomes honest.** With the 52 days before, it's right on 90 % of the days. The exponential gets worse. It learns too, but it can only move three numbers, and none of them is a long memory. The days when both are wrong are the ones just before a large shock.

(xev-branching-test)=
## Does it hold?

### Do we need all the draws?

You could also take the peak of the posterior, and forget how unsure it is. For the first 52 days, with the exponential:

| | All the draws | Only the peak |
|---|--:|--:|
| in the 90 % range | 85 % | 73 % |
| on 27 August, up to | 229 quakes | 130 quakes |

At the start it matters: the draws near $n^\star = 1$ are the ones with the bad weeks. Later it doesn't, 40 % against 38 %. With 500 quakes the numbers are known, and the rest is luck, or a wrong kernel. **The posterior protects you from a short record. It doesn't protect you from a wrong model.**

### Is the range right, if the model is?

We make 200 records with a known $n^\star$, and look how often the 90 % range has it. The rival is the usual one: the most likely value, plus and minus 1.64 standard errors.

| True $n^\star$, events | Posterior | Rival | Rival goes above 1 |
|---|--:|--:|--:|
| 0.75, 50 | 92 % | 88 % | 25 % |
| 0.75, 200 | 90 % | 90 % | 0 % |
| 0.75, 1,000 | 91 % | 92 % | 0 % |
| 0.95, 200 | 82 % | 87 % | 78 % |

With enough events both are fine. The last line is the hard one. Near 1 a few families hold most of the events, so 200 quakes are really just a few. The posterior is too low then, since the flat prior has a lot of room below 0.95 and little above. The rival is right more often, but in 78 % of the records it can't tell you if the sequence ends.

(xev-branching-kernel)=
### Which kernel?

Here's the whole year again, with all we've changed:

| Children within a year | Flat prior | Above 1 too |
|---|--:|--:|
| exponential | 0.71 to 0.80 | 0.71 to 0.80 |
| power law | 0.86 to 0.92 | 0.93 to 1.04 |

**The ranges don't touch.** Each one is honest about the noise, given its kernel. But the kernel was our choice, and it moves the answer by more than any of the ranges is wide.

And the power law wants more than 1. If you let it, the number of children for all times is 1.07 to 1.32. If you don't, it leans against the wall, at 0.96 to 1.00. When a posterior piles up at the edge of its prior, then it's the prior that decides. In [16.2](#xev-kernels) we saw why: most of these children would come after the end of the record. So ask for the children within a year, and say so.

### Which quakes count?

We took magnitude 3 and above. Nobody told the Earth about it.

::::{figure}
:label: fig-xev-branching-smallest

:::{anywidget} figures/branching.mjs
:css: figures/start.css

{
  "figure": "smallest",
  "alt": "The branching ratio for four thresholds. With the exponential it falls from 0.84 for magnitude 2.5 to 0.75 for 3 and 0.67 for 3.5, and it's 0.73 with a wide range for 4. With the power law it falls from 0.93 to 0.90, 0.85 and 0.81"
}
:::

The same year with another smallest quake. The bars are 90 % ranges, with a flat prior.
::::

With small quakes in the record a quake has more children. If you leave them out, then a quake whose parent was small looks like it came by itself. It's like $R$ from the hospital: the chain is broken where you didn't look. **So a branching ratio belongs to a catalogue, not to a fault.** Don't compare two of them that have another smallest magnitude.

(xev-branching-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-branching-a1), below 1 | the sequence grows, or the kernel has a long tail | draws that pile up at 1 | an open prior, and children within a time you name |
| the kernel is right | the memory is longer | the ratio jumps to the edge of its range as the record grows | [other kernels](#xev-kernels) |
| all events are alike | large ones bring more | the number depends on whether a large shock is in the record | [ETAS](#xev-ch22) |
| a constant background | there's a season or a driver | too many children | [a background that moves](#xev-drivers) |

(xev-branching-which)=
## Which one to use

| You have | Use |
|---|---|
| fewer than 200 events | a posterior, and show it with two priors |
| more than 500 | the most likely value and its error are fine. Spend your time on the kernel |
| a value that is near 1 | an open prior, and the chance that it's above 1 |
| a sequence that is still going on | a fit each morning, and a forecast from all the draws |
| two regions to compare | the same smallest magnitude, the same kernel, the same length |

If you remember one thing: **a range for the branching ratio is only as good as the kernel behind it. Try two kernels before you believe the second digit.**

In [the last tutorial of the chapter](#xev-drivers) we let the background move, and ask if the events really set off each other, or if it was just the weather.

(xev-branching-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_1, \ldots, t_K$ | the times of the quakes | $\mathbb{R}^K$ | days |
| $\mathcal{H}_t$ | the history: every event before $t$ | a set | — |
| $\lambda(t \mid \mathcal{H}_t)$ | the rate, given the history | $\mathbb{R}_{>0}$ | 1/day |
| $\mu_b$ | the background | $\mathbb{R}_{>0}$ | 1/day |
| $n^\star$ | the branching ratio, children of an event on average | $\mathbb{R}_{\ge 0}$ | — |
| $w$ | mean delay of a child | $\mathbb{R}_{>0}$ | days |
| $\alpha, \beta$ | the same in `pyrox-xtreme`: $n^\star / w$ and $1 / w$ | $\mathbb{R}_{>0}$ | 1/day |
| $S$ | mean size of a family, $1/(1 - n^\star)$ | $\mathbb{R}_{\ge 1}$ | — |
| $\theta$ | all the numbers of the model | $\mathbb{R}^3$ or $\mathbb{R}^4$ | — |
| $m$ | quakes in the next seven days | $\mathbb{N}$ | — |

The power law has the kernel of [16.2](#xev-kernels). Its priors are as wide: $\log c \sim \mathcal{N}(\log 0.01, 1.5^2)$ in days, and $\log(p - 1) \sim \mathcal{N}(\log 0.2, 1)$. A **90 % range** goes from the 5 % to the 95 % quantile. **Off by a factor of** is the typical ratio between the middle of the forecast and the count, with one added to both.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-central-italy/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-central-italy).
