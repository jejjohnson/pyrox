---
title: "16.1 · Hawkes: events that trigger events"
subtitle: "Extremes and events · self-exciting events"
short_title: "16.1 Hawkes"
description: "In 2016 Central Italy shook for months. A Poisson process can't say why 280 quakes come on one day and none on another. In a Hawkes process each quake makes others more likely for a while. It says how many of them were set off, and what to expect in the next hour."
label: "xev-hawkes"
date: "2026-12-30"
keywords: ["Hawkes process", "self-exciting", "branching ratio", "aftershocks", "exponential kernel", "cluster", "Central Italy", "Amatrice", "Norcia", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

In [15.5](#xev-renewal) an event made the next one less likely for a while, because the geyser had to fill up again. Now we look at the opposite. A large earthquake is followed by smaller ones, each of them can set off its own, and for days the ground doesn't rest. A **Hawkes process** says this with one rule: every event lifts the rate, and then the lift fades. In this tutorial we fit it to a year of quakes in Central Italy. Each quake brings 0.75 others, so three out of four were set off by another one. On ten hidden months it's far better than a constant rate. When it says that a quake in the next hour is 91 % likely, one comes in 90 % of the cases. But it never sees the large one coming.

+++

(xev-hawkes-problem)=
## The problem

At 3:36 in the night of 24 August 2016 an earthquake destroyed Amatrice, a small town in the Apennines. Within a day there were 92 more of magnitude 3 and above. Then it got quieter. On 26 October two others came further north, and on 30 October the largest of all, near Norcia. In January four came within one day.

If you are there, you want to know what the next hours will bring. A constant rate can't tell you. It says 2.8 quakes a day, always. **How do we let one event change the odds of the next?**

You'll find the same pattern in other places. A thunderstorm sets off its neighbours with the cold air that flows out of it. An iceberg breaks off, and the front behind it loses its support. One fire throws sparks that start others.

### Running example: Central Italy, 2016

We use a public catalogue of the whole sequence, from 15 August 2016 to 15 August 2017 [@tan2021]. A neural network read the seismometers and found 900,000 quakes, most of them far too small to feel. We keep the ones of magnitude 3 and above. People can feel most of those, and there are 1,038.

::::{figure}
:label: fig-xev-hawkes-year

:::{anywidget} figures/hawkes.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "A staircase with one step for each of 1,038 quakes. The record is flat for long stretches and jumps in late August, by more than 400 at the end of October, and again in January. Events at a constant rate follow a straight line. Made events of a Hawkes process are in between: many small jumps, none as large as those of the record"
}
:::

The count of the quakes so far, and one tick for each below.
::::

There were 280 quakes on the busiest day and none on half of the days. For a Poisson process the variance of the daily count is equal to its mean. Here it's 94 times the mean.

:::{aside}
**Some quakes stand twice in the catalogue,** a few seconds apart and some 20 km from each other, with almost the same size. That's the program, not the Earth. So if two come within 10 seconds, we only count the first.
:::

Could it be a rate that changes in time, as in [15.2](#xev-seasonal-poisson)? You could draw one afterwards, with a peak on each bad day. But nobody could have drawn it before. The rate didn't follow the calendar. **It followed the quakes.**

(xev-hawkes-idea)=
## The idea

**ELI5: a joke in class.** The teacher is writing on the board and somebody laughs. That makes two others laugh, and one of those sets off somebody in the last row. After a while it dies down. If you only count laughs per minute, it looks like the class has loud minutes and quiet ones. But the loud minutes have a reason. A laugh brings more laughs.

So there are two kinds of events. Some come by themselves, at a steady rate. That's the **background**. The others are **children** of an earlier event, and they can have children too.

:::{prf:algorithm} Events that bring events
:label: xev-hawkes-alg

**Input:** the times of the events, and the end of the record.

1. Let each event lift the rate, and choose how the lift fades ([Step 1](#xev-hawkes-step-1)).
2. Find the background, the number of children and their mean delay ([Step 2](#xev-hawkes-step-2)).
3. For each event, read the chance that it came by itself ([Step 3](#xev-hawkes-step-3)).
4. For the next hour, add up what is left of every lift ([Step 4](#xev-hawkes-step-4)).

**Output:** the share of the events that were triggered, and the chance of another one soon.
:::

(xev-hawkes-model)=
## The model

(xev-hawkes-step-1)=
### Step 1: Every event lifts the rate

The rate at time $t$ depends on all the events before it. We write this history as $\mathcal{H}_t$ [@hawkes1971]:

$$
\lambda(t \mid \mathcal{H}_t) = \mu_b + \sum_{t_k < t} \phi(t - t_k)
$$ (xev-hawkes-eq-rate)

$\mu_b$ is the background. The **kernel** $\phi$ says how much of the lift is left after some time. The simplest one is an exponential:

$$
\phi(s) = \frac{n^\star}{w}\, e^{-s / w}
$$ (xev-hawkes-eq-kernel)

The two numbers are easy to read. $n^\star$ is the area under the kernel, so it's **the number of children** an event has on average. It's called the *branching ratio*. And $w$ is the mean time until a child comes.

::::{figure}
:label: fig-xev-hawkes-jumps

:::{anywidget} figures/hawkes.mjs
:css: figures/start.css

{
  "figure": "jumps",
  "alt": "The rate over ten days. It sits at a background of 0.5 a day, jumps at each quake and fades back. With more children the jumps are higher, with a longer delay they are lower and fade more slowly. Quakes that come close together pile up"
}
:::

Press on the plot to add a quake where you like.
::::

Put two quakes close together and the lifts add up. That's how a burst feeds itself.

:::{prf:assumption} All events are alike
:label: xev-hawkes-a1
:enumerator: A1

Every event brings the same number of children on average, with the same law for the delay. The background is constant.
:::

Now take one event of the background and its whole family. It has $n^\star$ children, they have $n^{\star 2}$ grandchildren, and so on:

$$
1 + n^\star + n^{\star 2} + \dots = \frac{1}{1 - n^\star}
$$ (xev-hawkes-eq-family)

With $n^\star = 0.75$ a family has 4 members on average. **At 1 it never ends.** So $n^\star$ has to stay below 1, or the events pile up without a limit.

(xev-hawkes-step-2)=
### Step 2: Fit it

The likelihood is the one of [15.2](#xev-seasonal-poisson): the log of the rate at each event, minus the number of events the rate expects.

$$
\begin{aligned}
\log p = {} & \sum_{k=1}^{K} \log \lambda(t_k) - \mu_b \tau \\
& - n^\star \sum_{k=1}^{K} \left(1 - e^{-(\tau - t_k)/w}\right)
\end{aligned}
$$ (xev-hawkes-eq-loglik)

The last sum has the children that came before the end of the record at $\tau$. A quake on the last evening hasn't had all of its children yet.

There's a double sum in the first term: for each event you need all the events before it. With a thousand events that's half a million pairs. But with an exponential you don't need them [@ozaki1979]. Let $R_k$ be the sum of $e^{-(t_k - t_j)/w}$ over all the events before event $k$. Then

$$
R_k = e^{-(t_k - t_{k-1})/w}\, (1 + R_{k-1})
$$ (xev-hawkes-eq-recursion)

Everything that happened before fades by the same factor, so one number is enough to remember it. It's like a tank with a leak: you only need the level, not the history of the rain. `pyrox-xtreme` does it this way.

We fit three models to the first two months, up to 16 October, with 202 quakes. Then we hide the rest and ask how likely the 836 quakes of the other ten months were. Each model sees the past up to each moment, but its numbers stay as they are:

| Rate | Numbers | Better than constant |
|---|--:|--:|
| constant | 1 | 0 |
| like the last 24 hours | 2 | 1.82 |
| **Hawkes, exponential** | 3 | **2.29** |

The gain is in nats for each quake. The second one is what you'd do without any theory: take the count of the last 24 hours, times a factor, plus a background. It's already good. The Hawkes process makes each quake 1.6 times more likely than that.

::::{figure}
:label: fig-xev-hawkes-rate

:::{anywidget} figures/hawkes.mjs
:css: figures/start.css

{
  "figure": "rate",
  "alt": "The rate of the Hawkes process through the year on a log scale. It rests at 0.7 a day and jumps to more than 100 a day in August, to almost 1,000 at the end of October and to more than 300 in January. The constant rate is a flat line at 2.8 a day"
}
:::

The rate, from all the quakes before each moment. Choose one of the bursts to see it closely.
::::

Here are the numbers:

| | First two months | Whole year |
|---|--:|--:|
| background $\mu_b$ | 0.84 a day | 0.70 a day |
| children $n^\star$ | 0.74 | 0.75 |
| mean delay $w$ | 2.2 hours | 1.5 hours |

**The number of children hardly changed,** although the largest shocks only came later.

:::{dropdown} Code: fit it with pyrox-xtreme

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.point_processes.operators import ExponentialHawkes
from scipy.optimize import minimize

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
times = jnp.array(times)
mask = jnp.ones(len(times), bool)


def process(q):
    background, children, delay = jnp.exp(q)
    # the package's alpha is the height of the jump, and beta is one over the mean delay
    return ExponentialHawkes(background, children / delay, 1 / delay, observation_window=366.0)


@jax.jit
@jax.value_and_grad
def loss(q):
    return -process(q).log_prob(times, mask)


start = np.log([1.0, 0.5, 0.1])
best = minimize(lambda q: [np.asarray(v) for v in loss(q)], start, jac=True)
print(len(times), "quakes: background, children, delay in days", np.exp(best.x).round(3))
```
:::

:::{admonition} Two ways to write the same kernel
:class: tip

In `pyrox-xtreme` the kernel is $\alpha e^{-\beta s}$. So $\beta = 1/w$, and the branching ratio is $\alpha / \beta$, not $\alpha$. In other texts it's $\alpha \beta e^{-\beta s}$, and there $\alpha$ is the branching ratio. Check which one you have before you compare numbers.
:::

:::{dropdown} Code: make your own events

[15.4](#xev-poisson-sampling) made events by thinning, and said that it also works if the rate depends on the past. Here's how. `thinning_sample` hands your function the time and an `EventHistory`: the times so far, and a mask that says which places in the list are real. The ceiling is a function of the history as well.

```python
import jax
import jax.numpy as jnp
from pyrox_xtreme.point_processes.operators import ExponentialHawkes
from pyrox_xtreme.point_processes.primitives import thinning_sample

jax.config.update("jax_enable_x64", True)
background, children, delay, days = 0.5, 0.75, 0.1, 100.0  # a day, each, days, days


def rate(t, history):
    """The background, plus a lift for every event so far. Write any other rule here."""
    ago = jnp.where(history.mask, t - history.times, 0.0)
    lifts = jnp.where(history.mask & (ago >= 0), jnp.exp(-ago / delay), 0.0)
    return background + children / delay * lifts.sum()


def ceiling(history):
    """At or above the rate until the next event. This rate only falls until then, so take it right after the last one."""
    return rate(history.last_time(), history)


def one(key):
    return thinning_sample(key, rate, ceiling, jnp.asarray(days), max_events=1200, max_candidates=5000)


times, mask, tried = jax.lax.map(one, jax.random.split(jax.random.key(0), 400), batch_size=100)
print(f"{mask.sum(1).mean():.0f} events a record, the formula says {background * days / (1 - children):.0f}")
print("largest count", int(mask.sum(1).max()), "of 1200, most darts", int(tried.max()), "of 5000")

# the same record goes straight into the likelihood: a pair of times and a mask of what's real
true = ExponentialHawkes(background, children / delay, 1 / delay, observation_window=days)
flat = ExponentialHawkes(mask.sum(1).mean() / days, 1e-9, 1 / delay, observation_window=days)
gain = jax.vmap(lambda t, m: true.log_prob(t, m) - flat.log_prob(t, m))(times, mask).sum() / mask.sum()
print(f"better than a constant rate by {gain:.2f} nats an event")
```

The formula is {eq}`xev-hawkes-eq-family` times the events of the background. It counts complete families, so it's a little high for a record that ends. For this kernel you'd simply call `ExponentialHawkes(...).sample`. But you can also change `rate`, for example to a lift that grows for an hour before it fades. Then change `ceiling` with it: it has to stay at or above the rate until the next event comes, and nobody tells you if it doesn't. And look at the last two counts of the print. If one of them reaches its limit, the record was cut.
:::

(xev-hawkes-step-3)=
### Step 3: Who set off whom?

At each event the rate is a sum: the background, and one part for each earlier event. So the chance that event $k$ came by itself is the share of the background:

$$
p(k \text{ by itself}) = \frac{\mu_b}{\lambda(t_k)}
$$ (xev-hawkes-eq-own)

And the chance that it's a child of event $j$ is $\phi(t_k - t_j) / \lambda(t_k)$. With these chances you can draw a whole family tree:

::::{figure}
:label: fig-xev-hawkes-family

:::{anywidget} figures/hawkes.mjs
:css: figures/start.css

{
  "figure": "family",
  "alt": "A family tree of the quakes of a few hours, in their order. A few at the top came by themselves, and lines go down from each quake to its children over several generations. Another guess gives another tree with the same look"
}
:::

One guess at the families. Ask for another one: the lines change, but not the picture.
::::

You never know who really was the parent. But the average over all the trees is sharp: **a quarter of the quakes came by themselves, and three quarters were set off.** That's $1 - n^\star$ and $n^\star$ again.

(xev-hawkes-step-4)=
### Step 4: The next hour

As long as nothing new happens, the lifts only fade. So we know the rate of the next hour exactly, and the chance of at least one quake is

$$
1 - \exp\left(-\int_t^{t+h} \lambda(s)\, \mathrm{d}s\right)
$$ (xev-hawkes-eq-next)

Let's ask this at every full hour of the ten hidden months. That's 7,296 hours, and in 390 of them there was a quake. We put the hours in groups that got about the same answer, and look how often a quake came:

::::{figure}
:label: fig-xev-hawkes-hours

:::{anywidget} figures/hawkes.mjs
:css: figures/start.css

{
  "figure": "hours",
  "alt": "What each model said across, how often a quake came up. The dots of the self-exciting model are close to the diagonal, from 4 percent to 91 percent. The one that repeats yesterday is a bit too sure at the top. The constant rate has a single dot at 13 percent, where 5 percent came"
}
:::

If a model knows its odds, its dots lie on the diagonal.
::::

| It said | Hours | A quake came in |
|---|--:|--:|
| 4 % | 5,747 | 3 % |
| 7 % | 570 | 6 % |
| 14 % | 482 | 9 % |
| 27 % | 350 | 22 % |
| 50 % | 97 | 41 % |
| 91 % | 50 | 90 % |

**It knows when it's dangerous.** It's a little too worried in the middle, because the first two months were more active than the rest of the year. The constant rate says 13 % at every hour, and there's nothing you can do with that.

(xev-hawkes-test)=
## Does it hold?

### Did it see the large ones coming?

No. This is what the process, fitted to the whole year, said just before four of them, for *any* quake in the next hour:

| | Chance | Quakes in the day after |
|---|--:|--:|
| 24 August, Amatrice | 3 % | 92 |
| 26 October, Visso | 3 % | 59 |
| 30 October, Norcia | 3 % | 300 |
| 18 January, Campotosto | 3 % | 77 |

3 % is just the background, or almost. **A Hawkes process forecasts the aftershocks, not the first shock.** Once the sequence is running, the next large one is one of the many it expects. But it doesn't know which one will be large.

### Could it have made this year?

We let the fitted process make 1,000 years:

| | Record | Constant rate | Hawkes |
|---|--:|--:|--:|
| quakes in the year | 1,038 | 985 to 1,089 | 820 to 1,240 |
| on the busiest day | 280 | 8 to 11 | 30 to 87 |
| days without any | 51 % | 4 to 8 % | 42 to 51 % |

These are 90 % ranges. The quiet days are about right. **The busiest day isn't close.** The reason is [A1](#xev-hawkes-a1): to this model the shock of Norcia is a quake like any other, with 0.75 children. In truth 300 quakes came in the day after it. [ETAS](#xev-etas) gives each quake children according to its size, and that's what seismologists use.

### How much does it matter?

Forget the quakes for a moment. Say something happens 1.75 times a week on average, and you have trouble when it happens 5 times in one week. With independent events that's 3.3 % of the weeks. If each event brings 0.6 others within a day or so, it's 11 %, with the same average. **Without the triggering, bad weeks look three times rarer than they are.**

### How many events do you need?

We make records with the numbers of our year, and fit each one:

| Events in the record | 50 | 200 | 1,000 |
|---|--:|--:|--:|
| children, true value 0.75 | 0.46 to 0.88 | 0.62 to 0.83 | 0.70 to 0.80 |
| error of the background | 35 % | 17 % | 8 % |
| error of the mean delay | 41 % | 14 % | 6 % |

With 50 events you know that there's triggering, but not much more. With 200 the number of children is good to 0.07. These records do come from the model, so it's the best case. [16.3](#xev-branching) puts a range on the branching ratio of the real one.

(xev-hawkes-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-hawkes-a1), all events are alike | large ones bring more | made records without the big bursts | children that depend on the size: [ETAS](#xev-etas) |
| [A1](#xev-hawkes-a1), an exponential delay | some children come after weeks | the model forgets too soon | [another kernel](#xev-kernels), the next tutorial |
| [A1](#xev-hawkes-a1), a constant background | there's a season, or a driver | too many children, since a good season looks like triggering | [a background that moves](#xev-drivers) |
| nothing was missed | small quakes drown in the noise of a large one | a gap just after each large shock | leave out the first minutes, or use a higher threshold |

The third line is the dangerous one. Events that come together don't have to know of each other. Ice creams are sold in bursts too, and no ice cream sets off another one. It's just warm that day.

(xev-hawkes-which)=
## Which one to use

| You have | Use |
|---|---|
| events that don't know of each other | [Poisson](#xev-homogeneous-poisson) |
| bursts that follow the calendar or an index | [a rate that changes](#xev-covariate-poisson) |
| events that need time to load | [renewal](#xev-renewal) |
| bursts that start with an event and fade | Hawkes |
| clusters that only disturb you, since you want the peaks | [declustering](#xev-declustering) |

If you remember one thing: **count the children. If each event brings $n^\star$ others, a share $n^\star$ of your events is triggered, and a family has $1/(1 - n^\star)$ members.**

We've used the exponential because it's easy. But it forgets a quake after a few hours, and the Earth doesn't. In [the next tutorial](#xev-kernels) we ask the quakes what their memory looks like.

(xev-hawkes-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_1, \ldots, t_K$ | the times of the quakes | $\mathbb{R}^K$ | days |
| $\tau$ | end of the record | $\mathbb{R}_{>0}$ | days |
| $\mathcal{H}_t$ | the history: every event before $t$ | a set | — |
| $\lambda(t \mid \mathcal{H}_t)$ | the rate, given the history | $\mathbb{R}_{>0}$ | 1/day |
| $\mu_b$ | the background | $\mathbb{R}_{>0}$ | 1/day |
| $\phi(s)$ | the kernel: the lift that is left after a time $s$ | $\mathbb{R}_{\ge 0}$ | 1/day |
| $n^\star$ | the branching ratio, children of an event on average | $\mathbb{R}_{\ge 0}$ | — |
| $w$ | mean delay of a child | $\mathbb{R}_{>0}$ | days |
| $R_k$ | what is left of all earlier lifts at event $k$ | $\mathbb{R}_{\ge 0}$ | — |
| $h$ | how far ahead we look | $\mathbb{R}_{>0}$ | days |

A **nat** is the unit of a log-probability with the natural logarithm. The magnitudes are moment magnitudes of the catalogue. For the largest shocks they are too small: Norcia has 6.1 there and 6.5 in other catalogues. We only use them to decide what counts as an event.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-central-italy/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-central-italy).
