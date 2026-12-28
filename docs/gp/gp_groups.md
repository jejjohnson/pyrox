---
title: "13.5 · Groups that share what they learn"
subtitle: "Gaussian processes · the hyperparameters"
short_title: "13.5 Groups"
description: "A new buoy measures the waves for one week. Eleven others nearby have done so for longer. Can the new one learn its settings from them? We fit it alone, with one setting for all buoys, and as a member of a group, whose centre and spread are learnt too. Every buoy plays the new one in ten weeks of a winter, and the next two days are the judge. At the end, the whole chapter on one page."
label: "gp-groups"
date: "2026-12-28"
keywords: ["Gaussian processes", "hyperparameters", "hierarchical model", "partial pooling", "shrinkage", "empirical Bayes", "NUTS", "transfer", "wave height", "buoys", "NDBC", "Nantucket Sound", "pyrox"]
abbreviations:
  GP: Gaussian process
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

One short record can't pin down the settings of a Gaussian process. This was the lesson of this chapter. But often there are other records of the same kind: other buoys, other years, other lakes. There are two easy ways to use them, and both are wrong at the edges. To ignore them wastes what they know. To give all the same settings pretends that they are all the same. The way between is a group: every buoy has its own settings, and all settings come from one distribution that we learn too. We test this with the wave heights of twelve buoys off the northeast of the United States. A new buoy with one day of data and the group forecasts nearly as well as one with two weeks alone. One setting for all forecasts just as well, but its 90 % ranges for the size hold the truth in only 64 % of the cases, and those of the group in 90 %.

+++

(gp-groups-problem)=
## The problem

In [13.3](#gp-ridge) one pass of a satellite couldn't tell the size of the eddies from their width. The best forecast came from the settings of *other* passes. There we knew that the sea was the same. Usually the others are not the same, only similar. **How do we learn from others that are like us, but not equal to us?**

### Running example: A new buoy

A new buoy lies in Nantucket Sound (44020), and it has measured the height of the waves for one week. Eleven other buoys between Virginia and Maine have measured for two weeks. We want to forecast the waves at the new buoy for the next two days. A GP needs three settings for this: how much the waves vary, how long they remember, and the noise.

::::{figure}
:label: fig-gp-groups-data

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the coast from Virginia to Maine with eleven blue buoys and an orange one close to the land, south of Cape Cod. On the right the wave heights of sixteen days in December 2021. The blue lines rise to five metres in a storm on day four and fall again together. The orange dots of the new buoy stay below one metre"
}
:::

The real data, one mean for every three hours. The waves of the new buoy are lower, because land is all around it.
::::

We work with the logarithm of the height. Then "twice as high" is the same step for a small and for a large wave, and a forecast is never negative.

:::{dropdown} Code: sixteen days of twelve buoys

No login is needed. These are 12 files with one or two megabytes each. To keep the code fast we take one mean every six hours here.

```python
import re
import urllib.request

import netCDF4
import numpy as np

STORE = "https://www.ncei.noaa.gov/data/oceans/ndbc/cmanwx/2021/12/"
BUOYS = "44020 44005 44008 44009 44011 44013 44014 44017 44025 44027 44065 44066".split()  # the new one first
listing = urllib.request.urlopen(STORE).read().decode()
start = np.datetime64("2021-12-08").astype("datetime64[s]").astype(int)
steps = start + 6 * 3600 * np.arange(65)  # 16 days, every six hours


def everything(node):
    yield from node.variables.items()
    for child in node.groups.values():
        yield from everything(child)


height = []
for buoy in BUOYS:
    name = re.findall(rf"NDBC_{buoy}_202112_D\d+_v\d+\.nc", listing)[-1]
    with netCDF4.Dataset("day", memory=urllib.request.urlopen(STORE + name).read()) as day:
        waves = next(v for k, v in everything(day) if k == "significant_wave_height")
        value, time = np.ma.filled(waves[:].astype(float), np.nan), np.ma.filled(day[waves.dimensions[0]][:].astype(float), np.nan)
    good = np.isfinite(value) & np.isfinite(time)
    total, count = np.histogram(time[good], steps, weights=value[good])[0], np.histogram(time[good], steps)[0]
    seen = count > 0  # one hole in all, filled with a straight line
    height.append(np.interp(steps[:-1], steps[:-1][seen], total[seen] / count[seen]))
z = np.log(np.array(height))  # (12 buoys, 64), log m
```
:::

(gp-groups-idea)=
## The idea

**ELI5: the new pupil.** A new child comes to a school class. How tall is it? You haven't seen it, but you know the class, so you say: 1.40 m, and hardly more than 10 cm off. Now you see it from far away, and it looks like 1.60 m. You don't trust your eyes completely, and you say 1.52 m. When it stands next to you with a tape measure, you forget the class.

The class doesn't tell you *the* height. It tells you which heights are normal, and how much they differ. If all children in the class were equally tall, you would trust the class more. If they were between 1 m and 2 m, you would trust it less. **This spread is what we have to learn, and it decides how much one borrows.**

:::{prf:algorithm} Settings from a group
:label: gp-groups-alg

**Input:** records $\vect{y}_1, \dots, \vect{y}_J$ of similar things, one kernel for all.

1. Give every record its own settings, and draw them all from one distribution ([Step 1](#gp-groups-step-1)).
2. Learn the centre and the spread of this distribution from all records ([Step 2](#gp-groups-step-2)).
3. Use it as the prior of the new record ([Step 3](#gp-groups-step-3)).

**Output:** settings for each record, that lie between its own and those of the group.
:::

(gp-groups-model)=
## The model

:::{prf:assumption} Waves of one buoy
:label: gp-groups-a1
:enumerator: A1

The logarithm of the wave height at buoy $j$ is a mean plus a GP over time with a Matérn-3/2 kernel, plus noise:

$$
y_{jn} = m_j + f_j(t_n) + \varepsilon_{jn}, \qquad f_j \sim \mathcal{GP}(0, k_{\gvect{\theta}_j}), \qquad \gvect{\theta}_j = (\log \sigma_j, \, \log \ell_j, \, \log \sigma_{\varepsilon, j})
$$ (gp-groups-eq-one)

with a size $\sigma_j$, a memory $\ell_j$ in hours, and a noise $\sigma_{\varepsilon, j}$. The mean has the prior $\mathcal{N}(\log 1.4, 0.7^2)$.
:::

:::{aside}
**A1 breaks** in a storm: the waves rise fast and fall slowly, and a GP looks the same in both directions of time.
:::

:::{prf:assumption} A group
:label: gp-groups-a2
:enumerator: A2

$$
\gvect{\theta}_j \sim \mathcal{N}(\gvect{\mu}, \, \operatorname{diag}(\gvect{\tau}^2)) \quad \text{for } j = 1, \dots, J
$$ (gp-groups-eq-group)

with a centre $\gvect{\mu} \in \mathbb{R}^3$ and a spread $\gvect{\tau} \in \mathbb{R}^3_{>0}$ that we don't know.
:::

:::{aside}
**A2 breaks** if there are two kinds of buoys, say in the open sea and behind an island. Then the class has children and teachers, and the mean of the two is nobody.
:::

:::{prf:assumption} Each record speaks for itself
:label: gp-groups-a3
:enumerator: A3

Given the settings, the records $\vect{y}_1, \dots, \vect{y}_J$ are independent.
:::

:::{aside}
**A3 breaks** here, and we know it: a storm passes all buoys. We come back to this [below](#gp-groups-solved).
:::

(gp-groups-step-1)=
### Step 1: Between two easy answers

Uses [A2](#gp-groups-a2).

Look at the spread $\tau$ in [Eq. %s](#gp-groups-eq-group):

- **$\tau \to \infty$**: the group says nothing. Every buoy is alone.
- **$\tau \to 0$**: every buoy has the settings $\gvect{\mu}$. One setting for all.
- **In between**: both the own data and the group count.

For one setting, if the own data alone say $\hat{\theta}_j$ with an error $s_j$, the answer is a weighted mean:

$$
\theta_j \mid \vect{y} \approx \frac{\hat{\theta}_j / s_j^2 + \mu / \tau^2}{1 / s_j^2 + 1 / \tau^2}
$$ (gp-groups-eq-shrink)

This should look familiar. It is the update of a Kalman filter: the group is the forecast, the own data are the observation, and $\tau^2 / (\tau^2 + s_j^2)$ is the gain. A long record has a small $s_j$ and stays where it is. A short one is pulled to the centre.

(gp-groups-step-2)=
### Step 2: Learn the group

Uses [A1](#gp-groups-a1), [A2](#gp-groups-a2) and [A3](#gp-groups-a3).

With NUTS there is nothing new to do: $\gvect{\mu}$ and $\gvect{\tau}$ are two more lines in the model, and the settings of the buoys are drawn inside of a `plate`. Twelve buoys with four numbers each, and six for the group, are 54 unknowns.

But there is a cheaper way, and it shows what happens. For each buoy we have the evidence on a grid of $34 \times 40 \times 24$ settings, as in [13.3](#gp-ridge). The buoys are independent given the group, so

$$
p(\vect{y}_1, \dots, \vect{y}_J \mid \gvect{\mu}, \gvect{\tau}) = \prod_{j=1}^{J} \sum_{\gvect{\theta}} p(\vect{y}_j \mid \gvect{\theta}) \, p(\gvect{\theta} \mid \gvect{\mu}, \gvect{\tau})
$$ (gp-groups-eq-marginal)

The GPs are solved only once for each point of the grid. After this, every guess of the group costs a sum. We find the best $\gvect{\mu}$ and $\gvect{\tau}$ by going to and fro: with a group, compute the mean and the variance of each buoy's settings, then make a new group from these, and again. This is the EM algorithm, and it takes less than a second.

The group of the eleven buoys has its centre at a size of 0.44, a memory of 12.7 hours and a noise of 0.025. The spreads are 19, 17 and 25 %. So the buoys *are* similar, but not the same.

:::{prf:remark} The spread is the hard part
:label: gp-groups-remark

A spread is learnt from the number of *members*, not from the number of readings. With three buoys you know nearly nothing about $\tau$, even if each has measured for ten years. The best $\tau$ can then fall to zero, and the group becomes one setting for all, without a warning. We stop this with a push: two imaginary members with a spread of 30 %. NUTS gets the prior $\log \tau \sim \mathcal{N}(\log 0.2, 0.5^2)$ instead, which also stays away from zero and so from the funnel of [13.1](#gp-three-ways). It averages over $\tau$, and the 90 % range of the first one goes from 12 to 32 %.
:::

:::{dropdown} Code: the whole group with NUTS

This takes two to three minutes, with one reading every six hours.

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pyrox_gp as px
from kernellib import Matern
from numpyro.infer import MCMC, NUTS

jax.config.update("jax_enable_x64", True)
hours = 6.0 * jnp.arange(64)
# the others have two weeks, the new buoy only the second one
new, others = jnp.asarray(z[0, 28:56]), jnp.asarray(z[1:, :56])
MIDDLE, SPREAD = jnp.log(jnp.array([0.5, 36.0, 0.05])), jnp.ones(3)


# today (pyrox-gp)
def sea(theta, t):
    kernel = Matern(variance=theta[0] ** 2, lengthscale=theta[1], nu=1.5)
    return px.GPPrior(kernel, t[:, None], mean_fn=lambda X: theta[3] * jnp.ones(len(X)))


# user
def model():
    centre = numpyro.sample("centre", dist.Normal(MIDDLE, SPREAD).to_event(1))
    spread = numpyro.sample("spread", dist.LogNormal(jnp.log(0.2), 0.5).expand([3]).to_event(1))
    with numpyro.plate("buoy", 12):
        own = numpyro.sample("own", dist.Normal(centre, spread).to_event(1))
        mean = numpyro.sample("mean", dist.Normal(jnp.log(1.4), 0.7))
    # (12, 4): size, memory, noise, mean
    theta = jnp.concatenate([jnp.exp(own), mean[:, None]], axis=1)
    fits = lambda q, t, y: sea(q, t).log_marginal(y, q[2] ** 2)
    numpyro.factor("new", fits(theta[0], hours[28:56], new))
    numpyro.factor("others", jax.vmap(fits, (0, None, 0))(theta[1:], hours[:56], others).sum())


mcmc = MCMC(NUTS(model), num_warmup=200, num_samples=200, num_chains=2, chain_method="vectorized", progress_bar=False)
mcmc.run(jr.key(0))
draws = mcmc.get_samples()
for name, s in dict(centre=draws["centre"], new=draws["own"][:, 0]).items():
    print(name, np.exp(np.quantile(s, (0.05, 0.5, 0.95), axis=0)).round(3).T.tolist())
print("spread", np.quantile(draws["spread"], (0.05, 0.5, 0.95), axis=0).round(2).T.tolist())
```

The new buoy has a size of 0.59 and a memory of 12 hours, and the group a size of 0.46 and a memory of 15 hours.
:::

(gp-groups-step-3)=
### Step 3: The group is the prior of the new one

Uses [Eq. %s](#gp-groups-eq-group).

In all pages before this one we *wrote* a prior. Now eleven other buoys write it for us:

::::{figure}
:label: fig-gp-groups-borrow

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "borrow",
  "alt": "Three curves over the memory from 3 to 600 hours. In grey the prior from the eleven others, narrow around 13 hours. In orange what the new buoy says alone after seven days, between 8 and 17 hours with a tail to the right. In blue both together, from 8 to 12 hours. A dashed line at 10 hours shows what a whole winter of the new buoy says"
}
:::

Computed. Move the slider from one day to two weeks: with one day the group does all the work, with two weeks the buoy hardly needs it.
::::

:::{dropdown} Code: the next two days

```python
# (4,) → (8,), (8,)
@jax.vmap
def ahead(own, mean):
    theta = jnp.append(jnp.exp(own), mean)
    m, v = sea(theta, hours[28:56]).condition(new, theta[2] ** 2).predict(hours[56:, None])
    return m, v + theta[2] ** 2


m, v = ahead(draws["own"][:, 0], draws["mean"][:, 0])
middle, sd = m.mean(0), jnp.sqrt(v.mean(0) + m.var(0))
print("after two days", np.exp([middle[-1] - 1.96 * sd[-1], middle[-1] + 1.96 * sd[-1]]).round(1), "m")
print((abs(z[0, 56:] - middle) < 1.96 * sd).sum(), "of 8 inside")
```

The band goes from 0.1 to 1.6 m after two days, and all 8 hidden readings are inside.
:::

(gp-groups-test)=
### Running example: The next two days

::::{figure}
:label: fig-gp-groups-next

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "next",
  "alt": "The wave heights of the new buoy in its first week, between 0.2 and 1 m, and the forecast for two days. Alone, the band opens to 2.5 m. With one setting for all or with the group it opens to about 1.6 m. The hidden readings rise to 1 m and are inside of all bands"
}
:::

Computed. Alone the buoy doesn't know its own size well, so it must allow waves that never come.
::::

One buoy in one week proves nothing. So each of the twelve buoys plays the new one, in ten weeks between December and February, with 1, 2, 4, 7 or 14 days of data. The other eleven always have two weeks. A whole winter of each buoy is the judge for its settings.

::::{figure}
:label: fig-gp-groups-days

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "Three lines over the days of data, from 1 to 14. The forecast alone goes from minus 0.86 to minus 0.61 nats. One setting for all and the group are nearly the same, from minus 0.65 to minus 0.58. For the ranges, alone and group stay near 90 percent and one setting for all near 60 percent"
}
:::

Computed, 119 cases for each point. Click on "Ranges that hold" for the second half of the story.
::::

| 119 cases, 7 days of data | Forecast, nats per reading | Error of the memory | 90 % ranges of the memory that hold | of the size | of the noise |
|:--|--:|--:|--:|--:|--:|
| Alone | −0.73 | 31 % | 86 % | 87 % | 90 % |
| One setting for all | **−0.62** | 16 % | 63 % | 64 % | 26 % |
| **Group** | −0.63 | **15 %** | 88 % | 90 % | 81 % |

Each forecast averages over the settings, and is scored as one normal distribution with the mean and the variance of this average.

- **To borrow is worth a lot.** With one day of its own data and the group, the forecast has −0.65 nats. Alone it needs between one and two weeks for this.
- **For the forecast, one setting for all is as good as the group.** These buoys are so similar that the difference doesn't matter. Say this before you build a big model.
- **For the settings, it isn't.** One setting for all is very sure and wrong: its 90 % ranges for the noise hold in 26 % of the cases. If somebody asks "how long do the waves remember *here*?", you need the group.
- **The odd one gains from the freedom.** For the buoy in Nantucket Sound, one setting for all is worse than being alone (−1.03 against −0.97 nats), and the group is better than both (−0.90).

(gp-groups-solved)=
### Running example: What did the others know?

::::{figure}
:label: fig-gp-groups-shrink

:::{anywidget} figures/groups.mjs
:css: figures/start.css

{
  "figure": "shrink",
  "alt": "For each of the twelve buoys two bars for the size, orange alone and blue in the group, and a black line for a whole winter. The blue bars are shorter and closer to the dashed centre at 0.44. For nearly all buoys the black line is on the right of both dots"
}
:::

Computed for two weeks in December. The dashed line is the centre of the group. Look at the size: the black lines are nearly all on the same side.
::::

The blue ranges are shorter, and they moved towards the dashed line, as [Eq. %s](#gp-groups-eq-shrink) says. The new buoy moves the most, because it has the least data.

But now look at the black lines. For the size, nearly all buoys are too small, alone and in the group. **They have all seen the same two weeks, and in these weeks the waves varied less than in the whole winter.** Here [A3](#gp-groups-a3) is broken: eleven buoys in one storm aren't eleven witnesses. The group makes the ranges shorter, but it can't repair an error that all members share. For this one needs other *weeks*, not other buoys. In our test over ten different weeks the ranges are honest again, because the errors have different signs.

(gp-groups-cost)=
## What it costs

$J$ records with $N$ readings each:

| Way | Work | Our 12 buoys |
|:--|:--|--:|
| Alone, on a grid | one eigendecomposition of $N \times N$ for each memory | less than 1 s |
| Group on this grid, best $\gvect{\mu}$ and $\gvect{\tau}$ | 60 sums over $J$ grids | less than 1 s |
| Group on this grid, NUTS for the six numbers | 7 gradients for each of 4,000 steps | 10 s |
| Everything with NUTS | $J$ Cholesky factorisations in each gradient, 54 unknowns | 2.5 min with half of the readings |

The whole test, 119 cases with five lengths and three ways, took 50 seconds. **The records only meet in the group.** So the expensive part can be done for each one alone, on different machines if you like, and a new record doesn't need the old data again. It only needs six numbers.

(gp-groups-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-groups-a1), one kernel for all | storms, tides at some buoys | the noise of one buoy is far from the others | a better kernel first, a group second |
| [A2](#gp-groups-a2), one group | open sea and sheltered water | a large $\tau$, two heaps of settings | a trend in the group: $\gvect{\mu}$ depends on the depth or the distance to land |
| [A3](#gp-groups-a3), independent records | the same weather for all | all errors on one side | records from other times, or [one GP for all functions](#gp-many) |
| enough members | fewer than about five | $\tau$ jumps to zero or follows its prior | write $\tau$ down yourself |

(gp-groups-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| one record, nothing similar | [a prior from knowledge, and the average](#gp-ridge) |
| similar records, you only want forecasts | one setting for all is hard to beat |
| similar records, and one has little data | the group |
| you report the settings of each record | the group |
| a new record every week | keep $\gvect{\mu}$ and $\gvect{\tau}$, and use them as the prior |
| the records see the same thing at the same time | model them [together](#gp-many), not only their settings |

(gp-groups-chapter)=
### Chapter 13 on one page

All five pages asked the same question: the settings of the kernel are unknown, so what now?

| | Question | Example | What came out |
|:--|:--|:--|:--|
| [13.1](#gp-three-ways) | How to write the model for a sampler? | ships and drifters in the Mediterranean | few or noisy readings: sample the whitened function. Many: the function itself. If the noise is Gaussian: sum it out, always |
| [13.2](#gp-fast-priors) | And in the fast forms? | how long the soil remembers rain | the same rules hold in the precision, spectral and Markov form. For a long series the filter wins |
| [13.3](#gp-ridge) | The best settings, or all? | one satellite pass over eddies | with little data the good settings are a ridge. A prior and an average give half a nat for each reading |
| [13.4](#gp-tops) | What if there are many best ones? | a bay that swings after a tsunami | start 10 to 50 times, and compare the heights and not the votes |
| 13.5 | Can others help? | a new buoy | yes. One day and a group are nearly as good as two weeks alone |

If you remember one thing: **ask what the settings are for.** For a map between many readings, take the best ones and go on. To forecast far from the data, average. To report a period, a width or a memory, show the range, and look for others who measured the same.

(gp-groups-words)=
## Words and symbols

New here are:

:::{glossary}
Partial pooling
: To fit several records with own settings that come from one distribution, which is learnt from all of them. It lies between fitting each one alone (no pooling) and one setting for all (complete pooling).

Shrinkage
: The pull of an estimate towards the centre of its group. It is strong for records with little data.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $J$, $N$ | records in the group, readings in each | 12, up to 112 | — |
| $y_{jn}$ | logarithm of the wave height | $\mathbb{R}$ | log m |
| $m_j$, $f_j$ | mean and GP of buoy $j$ | $\mathbb{R}$ | log m |
| $\sigma_j$, $\ell_j$, $\sigma_{\varepsilon, j}$ | size, memory, noise | $\mathbb{R}_{>0}$ | log m, h, log m |
| $\gvect{\theta}_j$ | logarithms of these three | $\mathbb{R}^3$ | — |
| $\gvect{\mu}$, $\gvect{\tau}$ | centre and spread of the group | $\mathbb{R}^3$, $\mathbb{R}^3_{>0}$ | — |
| $\hat{\theta}_j$, $s_j$ | one setting from the own data alone, and its error | $\mathbb{R}$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-new-buoy/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-new-buoy).
