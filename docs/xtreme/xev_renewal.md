---
title: "15.5 · Renewal: gaps that are not exponential"
subtitle: "Extremes and events · events in time"
short_title: "15.5 Renewal"
description: "Old Faithful needs time to refill, so its next eruption depends on the last one. A renewal process gives the gaps any law you like, and with it you can say how long you still have to wait. The record then shows a second memory that no renewal process has."
label: "xev-renewal"
date: "2026-12-30"
keywords: ["renewal process", "inter-event times", "hazard", "gamma distribution", "Weibull", "mixture", "memory", "Old Faithful", "geyser", "pyrox-xtreme"]
abbreviations:
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

A Poisson process doesn't remember. In [15.1](#xev-homogeneous-poisson) a quiet year said nothing about the next one. But many things have to load before they can go off again: a geyser, a fault, a glacier that surges. In this tutorial we look at 298 gaps between the eruptions of Old Faithful. A **renewal process** keeps the gaps independent, but lets them have any law. With two groups of gaps the 90 % range for the next eruption shrinks from 213 minutes to 42. And then we look at the gaps in pairs, and see that they aren't independent either. If you know whether the last eruption was short or long, the range is 22 minutes.

+++

(xev-renewal-problem)=
## The problem

You arrive at the geyser and the last eruption was 60 minutes ago. How long do you have to wait? With a Poisson process the answer is always the same, whether it was 60 minutes ago or one. That's what "no memory" means. Here it's plainly wrong. The water has to fill up and heat again, and **the longer it's been, the closer you are.**

You know this from the ocean and the climate too. Marine heatwaves need a stretch of calm and sun. A bloom needs its nutrients back. After an El Niño the warm water has to build up in the west before the next one. **How do we let the time since the last event matter?**

### Running example: Old Faithful

From 1 to 15 August 1985 people watched the geyser day and night and wrote down each eruption: how many minutes since the one before, and how long it lasted [@azzalini1990]. That's 299 eruptions, and 298 gaps after the first one. The mean gap is 72 minutes, the shortest 43 and the longest 108.

::::{figure}
:label: fig-xev-renewal-days

:::{anywidget} figures/renewal.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "Fifteen rows, one for each day, with a tick for each eruption. In the record the ticks are evenly spread, about 20 a day, never close together. The second button shows made events with the same mean gap and no memory: some ticks touch each other and there are holes of up to five and a half hours. The third draws gaps from two groups, and looks like the record"
}
:::

The record, and what a Poisson process with the same rate would look like.
::::

Press "No memory". The number of eruptions is the same, but some come minutes apart, and once there's nothing for five and a half hours. Count the eruptions in windows of six hours: for a Poisson process the variance equals the mean, and here it's a twentieth of the mean.

:::{aside}
**Some lengths are rough.** At night, some eruptions were only noted as short, medium or long. In the table they stand as 2, 3 and 4 minutes. That's fine for us, since we'll only ask if one was shorter than 3 minutes.
:::

(xev-renewal-idea)=
## The idea

**ELI5: light bulbs.** A bulb burns out and you put in a new one. How long it lasts has its own law, and a new bulb doesn't know how long the old one lasted. So the life of the lamp is a row of independent draws. Each time, the clock starts again at zero. That's why it's called renewal.

In a Poisson process the bulbs would be strange: an old one would be as good as a new one. Real bulbs wear out.

:::{prf:algorithm} Gaps with a law of their own
:label: xev-renewal-alg

**Input:** the times of the events.

1. Take the gaps between them, and choose a law for a gap ([Step 1](#xev-renewal-step-1)).
2. Fit it, with the open gap at the end of the record ([Step 2](#xev-renewal-step-2)).
3. From the law, read the wait that is left ([Step 3](#xev-renewal-step-3)).
4. Look at each gap against the next one. If they're linked, let the law depend on what came before ([Step 4](#xev-renewal-step-4)).

**Output:** the chance of the next event, given how long it's been quiet.
:::

(xev-renewal-model)=
## Giving the gaps a law

(xev-renewal-step-1)=
### Step 1: From bursts to a clock

Call the gaps $\Delta_1, \ldots, \Delta_K$. In a renewal process each one is drawn from the same law, with density $f$:

$$
\Delta_k \sim f, \qquad t_k = t_{k-1} + \Delta_k
$$ (xev-renewal-eq-model)

:::{prf:assumption} The clock starts again
:label: xev-renewal-a1
:enumerator: A1

The gaps are independent, and all have the same law. After an event everything before it is forgotten.
:::

If $f$ is exponential, it's the Poisson process. The simplest step away from it is a gamma law, which has one more number, the shape $\kappa$. To see what it does, look at the **hazard**. That's the rate of events now, given that nothing has happened for a time $u$:

$$
\begin{aligned}
h(u) &= \frac{f(u)}{S(u)} \\
S(u) &= p(\Delta > u)
\end{aligned}
$$ (xev-renewal-eq-hazard)

::::{figure}
:label: fig-xev-renewal-shape

:::{anywidget} figures/renewal.mjs
:css: figures/start.css

{
  "figure": "shape",
  "alt": "A row of events over 24 mean gaps, and below it the hazard against the time since the last event. At shape 1 the hazard is flat, the Poisson process. With a smaller shape the events come in bursts and the hazard falls. With a larger shape they are more and more even, and the hazard rises. At 32 they are nearly as regular as a clock"
}
:::

Move the shape. The mean gap is always the same.
::::

- **Below 1** the hazard falls. If nothing happened just after an event, it will probably stay quiet for a while. The events come in bursts.
- **At 1** it's flat, and time doesn't matter.
- **Above 1** it rises. Something fills up. At 32 it's nearly a clock.

(xev-renewal-step-2)=
### Step 2: Fit it, with the open gap

The likelihood has one factor for each gap. And there's one more thing: between the last event and the end of the record at $\tau$, nothing happened. That gap isn't over. We only know that it's longer than $\tau - t_K$:

$$
\begin{aligned}
\log p(t_1, \ldots, t_K) = {} & \sum_{k=1}^{K} \log f(\Delta_k) \\
& + \log S(\tau - t_K)
\end{aligned}
$$ (xev-renewal-eq-loglik)

It's a *censored* number, like a drought that hasn't ended yet. For Old Faithful the record stops with an eruption, so the last term is zero.

We try five laws. The first four have one hump at most. The fifth is a mixture of two log-normals, one for short gaps and one for long ones. To compare them, we leave out three days at a time, fit the other twelve, and ask how likely the hidden gaps were:

| Law of a gap | Numbers | Better than exponential | 90 % range | Hidden gaps inside |
|---|--:|--:|--:|--:|
| exponential | 1 | 0 | 213 min | 100 % |
| log-normal | 2 | 1.19 | 49 min | 91 % |
| gamma | 2 | 1.21 | 48 min | 91 % |
| Weibull | 2 | 1.25 | 45 min | 93 % |
| two groups | 5 | **1.40** | 42 min | 90 % |

The gain is in nats for each gap.

::::{figure}
:label: fig-xev-renewal-gaps

:::{anywidget} figures/renewal.mjs
:css: figures/start.css

{
  "figure": "gaps",
  "alt": "A histogram of the gaps with two humps, around 54 and around 80 minutes, and few gaps in between. The left hump is made of the gaps after a short eruption, the right one of those after a long eruption. The exponential law is highest at zero, where there are no gaps. The gamma, Weibull and log-normal laws have one hump, which can't follow both. Two groups follow both humps"
}
:::

The gaps, and six laws for them. The colours tell which eruption came before.
::::

**The big step is from one number to two.** Any law with a rising hazard is far better than none. But they all have one hump, and the histogram has two. The gamma and the log-normal even put their peak just below 70 minutes, near the dip. The humps are at 55 and at 81 minutes, and a third of the gaps are in the first.

Look at the exponential row too: all the hidden gaps are inside its range. **That's not a good sign.** A 90 % range should miss one in ten. This one is so wide that it says nothing.

:::{dropdown} Code: a gamma law and two groups, with NUTS

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes.operators import RenewalProcess

jax.config.update("jax_enable_x64", True)

# the eruptions of August 1985: the gap before each one, in minutes
source = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/MASS/geyser.csv"
gaps = jnp.asarray(pd.read_csv(source).waiting.to_numpy(float)[1:])
times = jnp.cumsum(gaps)
window = times[-1] + 1.0  # one minute after the last eruption


def one_group():
    mean = numpyro.sample("mean", dist.LogNormal(jnp.log(60.0), 0.5))
    shape = numpyro.sample("shape", dist.LogNormal(jnp.log(3.0), 1.5))
    return dist.Gamma(shape, shape / mean)


def two_groups():
    short = numpyro.sample("short", dist.LogNormal(jnp.log(50.0), 0.15))
    longer = numpyro.sample("longer", dist.LogNormal(jnp.log(80.0), 0.15))
    width = numpyro.sample("width", dist.HalfNormal(0.5).expand([2]).to_event(1))
    share = numpyro.sample("share", dist.Beta(2.0, 2.0))
    groups = dist.LogNormal(jnp.log(jnp.stack([short, longer])), width)
    return dist.MixtureSameFamily(dist.Categorical(probs=jnp.stack([share, 1 - share])), groups)


def model(law):
    process = RenewalProcess(law(), window)
    numpyro.factor("eruptions", process.log_prob(times, jnp.ones(times.shape, bool)))


for law in (one_group, two_groups):
    run = MCMC(NUTS(model), num_warmup=500, num_samples=500, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), law)
    print(law.__name__, {k: np.quantile(v, [0.5, 0.05, 0.95], axis=0).round(3).tolist() for k, v in run.get_samples().items()})
```
:::

:::{admonition} Always look at the divergences
:class: tip

A record often ends exactly at its last event. In older versions of pyrox-xtreme (0.0.6 and before), `log_prob` was right for such a window but its gradient could be `nan`, and NUTS didn't stop. With the gamma law a fifth of its steps diverged, and the mean gap was wrong by more than a minute. This is fixed now, so `window = times[-1]` works too. In an older version, end the window a little later, as above.
:::

(xev-renewal-step-3)=
### Step 3: How long do you still have to wait?

You arrive, and it's been quiet for $u$ minutes. The chance that you have to wait at least $v$ more is

$$
p(\Delta > u + v \mid \Delta > u) = \frac{S(u + v)}{S(u)}
$$ (xev-renewal-eq-wait)

::::{figure}
:label: fig-xev-renewal-wait

:::{anywidget} figures/renewal.mjs
:css: figures/start.css

{
  "figure": "wait",
  "alt": "The minutes still to wait against the minutes since the last eruption, with a 90 percent band. With two groups the wait falls from 76 minutes just after an eruption to 20 after an hour and 3 after an hour and a half. Without a memory it stays at 50 minutes, with a band from 4 to 217. After a short eruption it falls from 55, and after a long one from 81, both with a narrow band"
}
:::

Move the slider to the minutes since the last eruption.
::::

| Quiet for | No memory | Two groups |
|---|--:|--:|
| 0 minutes | 50 (4 to 217) | 76 (49 to 92) |
| 30 minutes | 50 (4 to 217) | 46 (19 to 62) |
| 60 minutes | 50 (4 to 218) | 20 (3 to 33) |
| 90 minutes | 50 (4 to 218) | 3 (0 to 11) |

These are the minutes that are left. Without a memory the answer never changes. And after 60 minutes there's an interesting case: either you just missed the end of the short group, and it comes any minute, or it's a long gap, and you have 20 minutes left. Can we find out which one it is?

(xev-renewal-step-4)=
### Step 4: Look at the gaps in pairs

So far we've believed [A1](#xev-renewal-a1). It's easy to check. Draw each gap against the next one:

::::{figure}
:label: fig-xev-renewal-pairs

:::{anywidget} figures/renewal.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "Each gap across, the next gap up. In the record there are no dots at the bottom left: a gap of less than an hour is always followed by a long one. After a long gap the next is either long or short, and which one depends on the length of the eruption between them. The correlation is minus 0.70. With independent gaps from the same law there are dots in all four corners, and a correlation near zero"
}
:::

If the gaps were independent, all four corners would have dots.
::::

The bottom left is empty. **After a short gap there was never another short one.** The correlation of a gap with the next one is −0.70. Independent gaps from the same law give something between −0.10 and 0.09.

The reason is in the other column of the table, the length of the eruptions:

| The last eruption | Gaps | Mean gap | Standard deviation |
|---|--:|--:|--:|
| shorter than 3 minutes | 104 | 56 min | 6 min |
| 3 minutes or longer | 194 | 81 min | 7 min |

A short eruption leaves water behind, so the next one comes soon. A long one empties the geyser. The two humps of the histogram were these two cases all along. So we let the law depend on it:

$$
\log \Delta_{k+1} \sim \mathcal{N}\big(\mu_{z_k}, \sigma_{z_k}^2\big)
$$ (xev-renewal-eq-last)

where $z_k$ says if eruption $k$ was short or long. It has 4 numbers, one less than the mixture. And on the hidden days it's better by a wide margin:

| Law | Better than exponential | 90 % range |
|---|--:|--:|
| two groups | 1.40 nats | 42 min |
| **depends on the last eruption** | **1.99 nats** | **22 min** |

And our case, 60 quiet minutes? After a short eruption you wait 3 more minutes (0 to 12). After a long one it's 21 (11 to 33). **It's worth asking somebody how long the last one was.** That's how the rangers predict it too.

(xev-renewal-test)=
## Does it hold?

### Is that the whole memory?

We make records of 298 gaps from each law, and compare them with the real one:

| | Correlation with the next gap | Variance over mean, 6 hours |
|---|--:|--:|
| Old Faithful | −0.70 | 0.05 |
| no memory | −0.01 (−0.10 to 0.09) | 0.99 (0.73 to 1.32) |
| two groups | 0.00 (−0.10 to 0.09) | 0.07 (0.05 to 0.10) |
| depends on the last eruption | −0.41 (−0.50 to −0.32) | 0.05 (0.03 to 0.07) |

The counts are right now. The correlation is better, but not there yet. So there's more in the record than short or long. Inside the long group, the minutes of the eruption probably matter as well. We stop here, but it's a good example of what a check is for: **the best law of the table is still not the truth.**

### How many events do you need?

Old Faithful goes off twenty times a day. For earthquakes or El Niños you may have ten events in all. So we draw records from a gamma law with a shape of 2, and fit the gamma law to each:

| Length of the record | 5 gaps | 20 gaps | 100 gaps |
|---|--:|--:|--:|
| error of the mean gap | 32 % | 15 % | 7 % |
| error of the shape | 45 % | 28 % | 13 % |
| clearly not a Poisson process | 10 % | 67 % | 100 % |

"Clearly" means that the 90 % range of the shape lies above 1. **With five gaps you can't tell** if a process has a memory, unless it's a very regular one. With twenty it's two times out of three.

What about the open gap at the end? If you drop it, the mean gap comes out 4 % too short with five gaps, because long gaps are the ones that get cut off. If you keep it, it's 3 % too long. The typical error is about the same. From twenty gaps on you hardly see a difference. So it's a small correction, except when the quiet at the end is the news. If a fault that breaks every 100 years has been quiet for 300, that open gap is the most important number you have.

(xev-renewal-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-renewal-a1), independent gaps | the size of an event matters for the next one | a pattern in the pairs | let the law depend on the last event, as in [Step 4](#xev-renewal-step-4) |
| [A1](#xev-renewal-a1), the same law | there's a season, or a trend | long gaps in some months only | [a rate that changes](#xev-seasonal-poisson) |
| one event at a time | an event sets off several others | bursts, with a shape below 1 | [self-exciting events](#xev-ch16). A shape below 1 describes bursts, but doesn't explain them |
| nothing was missed | the observer slept, or clouds | gaps that are twice as long | count only gaps that were watched all the way |

The last line hurts more here than for a Poisson process. There, a lost event only lowers the rate. Here it joins two gaps into a long one, and the law gets a hump that isn't real.

(xev-renewal-which)=
## Which one to use

| You have | Use |
|---|---|
| events that don't know of each other | [Poisson](#xev-homogeneous-poisson) |
| something that fills up, and 20 gaps or more | a gamma or a Weibull law for the gaps |
| two kinds of gaps | first look for what makes the difference. If you can't find it, a mixture |
| a size or a length for each event | let the next gap depend on it |
| fewer than ten gaps | Poisson, and say that you can't tell |

If you remember one thing: **ask if the time since the last event matters. If it does, model the gaps, and then look at them in pairs.**

That's the end of the chapter. In the next one, events do the opposite: [each one brings others](#xev-ch16).

(xev-renewal-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_1, \ldots, t_K$ | the times of the eruptions | $\mathbb{R}^K$ | minutes |
| $\Delta_k$ | the gap before eruption $k$ | $\mathbb{R}_{>0}$ | minutes |
| $\tau$ | end of the record | $\mathbb{R}_{>0}$ | minutes |
| $f$, $S$ | density of a gap, and the chance that it's longer | functions | 1/minute, — |
| $h(u)$ | the hazard after $u$ quiet minutes | $\mathbb{R}_{\ge 0}$ | 1/minute |
| $\kappa$ | shape of the gamma law | $\mathbb{R}_{>0}$ | — |
| $z_k$ | was eruption $k$ short or long | two values | — |
| $\mu_z$, $\sigma_z$ | centre and width of the log-gap after each kind | $\mathbb{R}$, $\mathbb{R}_{>0}$ | — |

A **nat** is the unit of a log-probability with the natural logarithm. The errors in the last test are typical errors of the logarithm, read as percent.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-old-faithful-gaps/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-old-faithful-gaps). Source: the data set `geyser` of the R package MASS.
