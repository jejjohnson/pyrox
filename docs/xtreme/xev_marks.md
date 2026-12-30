---
title: "19.1 · Events with a size"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "19.1 Marks"
description: "An aircraft sees 3,067 methane plumes over the Permian Basin, and each has a time and a size. We fit both together, see why the likelihood falls into two halves, and find out that 16 % of the plumes carry half of the methane, and that flights differ much more than one law allows."
label: "xev-marks"
date: "2026-12-30"
keywords: ["marked point process", "marks", "methane", "super-emitters", "Permian Basin", "lognormal", "compound Poisson", "heavy tail", "NumPyro", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

In autumn 2019 two aircraft flew over the oil fields of the Permian Basin and saw 3,067 plumes of methane. Each plume has a time and a size. We put both into one model, a *marked* point process. Its likelihood falls into two halves, one for the times and one for the sizes, so you can fit them one after the other. The sizes follow a lognormal law, and a small part of the plumes carries much of the methane: **480 of the 3,067 make up half of it.** But one pace and one law of sizes aren't enough. Hide a flight, and its sum is inside the 90 % range only 13 times in 37. You have to let both the pace and the sizes differ between flights.

+++

(xev-marks-problem)=
## The problem

Until now an event was a dot on the time axis. A quake happened, a storm came. That's enough if you want to know how many there'll be.

But often you want a sum. How much rain, how much damage, how much methane? Then you need to know how large each event was. In the language of point processes the size is a **mark**: something that the event carries with it. It can be a number, two numbers, or a kind.

If you've worked with eddies you know the problem. Counting them is one thing. But the heat that they carry sits in a few large ones, and a census that misses these is wrong, however many small ones it counts.

### Running example: methane over the Permian Basin

The Permian Basin in Texas and New Mexico is the largest oil field of the United States. Wells, pipes and tanks leak methane there. In September to November 2019 two aircraft flew over it with imaging spectrometers [@cusworth2021]. Such an instrument measures sunlight that comes back from the ground, in hundreds of colours, and methane takes some of them away. So a leak shows up as a plume in the picture. From the methane in the plume and the wind you get a rate, in kilograms an hour.

We use the plumes of 43 flights, 150 hours in the air. (A flight is one aircraft on one day here.) Between flights nobody looks, so **our clock only runs while an aircraft flies.** Here's every plume on this clock:

::::{figure}
:label: fig-xev-marks-record

:::{anywidget} figures/marks.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots for 3,067 plumes over 150 hours in the air. The rate goes from about 15 to 17,000 kilograms an hour, on a scale that grows by factors of ten, and most plumes are between 100 and 1,000. The largest ones are marked. The largest 5 percent carry 27 percent of the sum"
}
:::

Move the slider: how many of the largest plumes do you need for half of the sum?
::::

Two warnings about this table. It has the second at which each flight strip began (a strip takes about a quarter of an hour), and not the one of the plume. So we spread the plumes of a strip over it at random. And a strip that saw nothing isn't in the table, so the true pace may be a bit lower than ours.

(xev-marks-idea)=
## The idea

**ELI5: fishing.** You sit at a lake for an afternoon. Two things describe your catch: how often a fish bites, and how large the fish are. You can learn them one by one. Count the bites for the first, weigh the fish for the second. The scale doesn't care when the fish came. But for the question "what do I bring home tonight?" you need both. And if there's one pike among all the roach, tonight depends on the pike.

:::{prf:algorithm} A marked process
:label: xev-marks-alg

**Input:** the times and sizes of the events, and how long you looked.

1. Fit how often events come ([Step 1](#xev-marks-step-1)).
2. Fit the law of the sizes ([Step 2](#xev-marks-step-2)).
3. Put them together for the sum ([Step 3](#xev-marks-step-3)).

**Output:** a pace, a law of sizes, and a law for the sum.
:::

(xev-marks-model)=
## The model

(xev-marks-step-1)=
### Step 1: The likelihood falls into two halves

The events come at times $t_1, \dots, t_N$ with sizes $m_1, \dots, m_N$. For a short moment and a small range of sizes, the chance of an event is

$$
\lambda(t)\, f(m \mid t)\; \mathrm{d}t\, \mathrm{d}m
$$ (xev-marks-eq-rate)

First something has to come, with rate $\lambda(t)$. Then it draws its size from the density $f$. Now put this into the likelihood of a Poisson process from [15.1](#xev-homogeneous-poisson). There's a sum over the events, and minus the number of events that you expect. That number is an integral over all times and all sizes. But a density over the sizes adds up to one, so $f$ drops out of it:

$$
\begin{aligned}
\log p = {}& \underbrace{\sum_n \log \lambda(t_n) - \int_0^T \lambda(t)\, \mathrm{d}t}_{\text{the times}} \\
&+ \underbrace{\sum_n \log f(m_n \mid t_n)}_{\text{the sizes}}
\end{aligned}
$$ (xev-marks-eq-split)

**That's the whole theory of marks: two halves, and you can add any law of sizes to any process you already have.** The rate can have a season ([15.2](#xev-seasonal-poisson)) or be a Hawkes process ([16.1](#xev-hawkes)). The second half doesn't notice.

:::{prf:assumption} Nothing in common
:label: xev-marks-a1
:enumerator: A1

The rate and the law of the sizes have no parameter in common. Then you can fit each half alone.
:::

:::{prf:assumption} Sizes don't know each other
:label: xev-marks-a2
:enumerator: A2

Given the time, a size is drawn anew for each event. It doesn't depend on the other events.
:::

Does it work? With one pace and a lognormal law, together and one by one:

| | Together | One by one |
|---|--:|--:|
| Plumes an hour | 20.5 (19.9 to 21.1) | 20.5 (19.9 to 21.1) |
| Mean of $\log m$ | 5.92 (5.89 to 5.95) | 5.92 (5.89 to 5.95) |
| Spread of $\log m$ | 0.92 (0.90 to 0.94) | 0.92 (0.90 to 0.94) |

The same. So why fit them together at all? Because of A1. As soon as something moves both halves, such as the wind that hides small plumes, they need each other. That's [19.2](#xev-moving-marks).

(xev-marks-step-2)=
### Step 2: A law for the sizes

A size is positive, and it spans three factors of ten here. We try four laws. The exponential has one parameter and is our simple rival. The gamma adds a shape. The Pareto is the law for what lies above a threshold from [5.1](#xev-gpd), here with the threshold at zero. And the lognormal is a normal law for the logarithm:

$$
\log m_n \sim \mathcal{N}(\mu, \sigma^2)
$$ (xev-marks-eq-lognormal)

::::{figure}
:label: fig-xev-marks-laws

:::{anywidget} figures/marks.mjs
:css: figures/start.css

{
  "figure": "laws",
  "alt": "How many plumes are larger than each rate, on two scales that grow by factors of ten, with the curve of one law on top. The lognormal follows the plumes up to about 2,000 kilograms an hour and falls below them after that. The exponential and the gamma law fall off far too early"
}
:::

Look at the right end. That's where the methane is.
::::

To compare them, hide one flight, fit the law to the others, and score the hidden plumes. The score is the gain in log-density over the exponential law, in nats a plume:

| Law | Gain on hidden flights | Expected above 5,000 kg/h | Above 10,000 |
|---|--:|--:|--:|
| Exponential | 0 | 0.7 | 0.0 |
| Gamma | 0.007 (−0.007 to 0.019) | 0.2 | 0.0 |
| Pareto | 0.023 (0.007 to 0.042) | 6.3 | 0.3 |
| **Lognormal** | **0.123 (0.098 to 0.147)** | 7.5 | 0.6 |
| *the plumes* | | *18* | *4* |

**The lognormal wins clearly, and it still misses the largest plumes.** It expects 7.5 above 5,000 kg/h and 18 came. The Pareto is no better there. It has a shape for the tail, but here it has to use it for the small plumes too. If the tail is your question, take a threshold and fit what's above it, as in [chapter 5](#xev-ch5).

(xev-marks-step-3)=
### Step 3: The sum

Now both halves. In $T$ hours you see $N$ plumes, with $N$ from a Poisson law with rate $\lambda$, and you add up their sizes $S = m_1 + \dots + m_N$. This is called a *compound Poisson* sum. Its mean and variance are

$$
\mathbb{E}[S] = \lambda T\, \mathbb{E}[m], \qquad \operatorname{Var}[S] = \lambda T\, \mathbb{E}[m^2]
$$ (xev-marks-eq-sum)

Look at the variance. There's the mean of the *squares* in it. A plume of 10,000 kg/h counts a hundred times as much as one of 1,000. So the sum is as uncertain as its largest events. For our plumes two thirds of the variance come from the sizes, and one third from their number.

The largest 1 % of the plumes carry 10 % of the sum, the largest 5 % carry 27 %, and the largest 10 % carry 40 %. That's why people speak of *super-emitters*. And it makes an average from a few plumes treacherous:

::::{figure}
:label: fig-xev-marks-few

:::{anywidget} figures/marks.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "Bars for the mean rate of a small sample of plumes, drawn 2,000 times. With 30 plumes nine in ten means are between about 400 and 870 kilograms an hour, and the mean of all plumes is 592. The bars lean to the left, so more than half of the means are too low"
}
:::

Move the slider. With few plumes the mean is usually too low, and now and then far too high.
::::

With ten plumes the mean is too low in 61 % of the cases, and nine in ten means are between 303 and 1,040 kg/h, for a true value of 592. The average of all these means is right. But you only have one of them. **Most small samples have no pike in them.** Even with 300 plumes it's 520 to 674.

:::{dropdown} Code: times and sizes in one model

The plumes here are made with rounded numbers, so you can run it without the data.

```python
import jax
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import constant_mark_distribution
from pyrox_xtreme.point_processes.distributions import MarkedTemporalPointProcess
from pyrox_xtreme.point_processes.operators import HomogeneousPoissonProcess

jax.config.update("jax_enable_x64", True)
hours = 20.0


def plumes(pace, mu, sd):
    """The law of a whole record: times and sizes."""
    return MarkedTemporalPointProcess(
        ground=HomogeneousPoissonProcess(pace, hours),
        mark_distribution_fn=constant_mark_distribution(dist.LogNormal(mu, sd)),
        history_at_each_event=False,  # the sizes don't look back, so save the memory
        max_events=600,
    )


# a made record: a pace of 20 an hour, and sizes round exp(5.9) = 365 kg/h
times, mask, sizes = plumes(20.0, 5.9, 0.9).sample(jax.random.key(0))
print(int(mask.sum()), "plumes, and for each hour", round(float(sizes[mask].sum()) / hours), "kg/h")


def model(record):
    pace = numpyro.sample("pace", dist.Gamma(1.0, 1 / 20))
    mu = numpyro.sample("mu", dist.Normal(6.0, 1.0))
    sd = numpyro.sample("sd", dist.HalfNormal(1.0))
    numpyro.sample("plumes", plumes(pace, mu, sd), obs=record)


chain = MCMC(NUTS(model), num_warmup=500, num_samples=1000, progress_bar=False)
chain.run(jax.random.key(1), (times, mask, sizes))
draws = chain.get_samples()
for name in ("pace", "mu", "sd"):
    low, mid, high = np.quantile(draws[name], [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.2f} ({low:.2f} to {high:.2f})")

# the sum of the next hour: how many, and then how large
rng = np.random.default_rng(0)
many = rng.poisson(np.asarray(draws["pace"]))
sums = [rng.lognormal(m, s, n).sum() for n, m, s in zip(many, draws["mu"], draws["sd"])]
print("the next hour, kg/h:", np.quantile(sums, [0.05, 0.5, 0.95]).round(-2))
```
:::

(xev-marks-test)=
## Does it hold?

So far everything looks fine: a pace with a range of 3 %, a law of sizes that wins. Now use it. Hide a flight. Fit everything to the others. Then say what the sum of the hidden flight will be, with a 90 % range. We ask this for the 37 flights with at least an hour in the air:

::::{figure}
:label: fig-xev-marks-sums

:::{anywidget} figures/marks.mjs
:css: figures/start.css

{
  "figure": "sums",
  "alt": "A dot for the sum of each of 37 flights, sorted, from 1,200 to 26,000 kilograms an hour for each hour in the air. Bars show the range that was forecast. With one pace and one law the bars are short and only 13 dots are inside. When the paces differ 31 are inside, and when the sizes differ too 36"
}
:::

Press the buttons from left to right.
::::

| What differs between flights | Flights inside their 90 % range |
|---|--:|
| nothing: one pace and one law | 13 of 37 |
| the pace | 31 of 37 |
| **the pace and the sizes** | **36 of 37** |

A right model has about 33 inside. **One pace and one law get 13. Their ranges are far too short.** The range of the fit doesn't warn you. It says 19.9 to 21.1 plumes an hour, and that's about the average. It isn't about any flight.

### The pace differs

Give each flight its own pace, and the half of the times gains 344 nats, for 42 more numbers. So the pace of a flight gets a law of its own, a gamma law. With the Poisson count this makes a negative binomial. Its shape is 4.1, so the spread of the paces is half of their mean.

### The sizes differ too

Do the sizes know which flight they're in? If not, you can shuffle them between flights and nothing changes:

::::{figure}
:label: fig-xev-marks-flights

:::{anywidget} figures/marks.mjs
:css: figures/start.css

{
  "figure": "flights",
  "alt": "A dot for the mean rate of each of the 43 flights, with a bar for nine in ten shuffled records. The bars are mostly between 450 and 800 kilograms an hour. The dots go from 130 to 3,900, and 25 of 43 are outside their bar"
}
:::

About four of 43 would be outside by chance.
::::

25 of the 43 are outside. The logarithms of the flights' means have a spread of 0.54, and in 2,000 shuffles it was 0.17 on average and never above 0.54. So [A2](#xev-marks-a2) is wrong. **If a plume is large, the next one is more likely to be large too** (the correlation of the logarithms is 0.33). A flight has a level of its own, and around it the plumes spread:

$$
\begin{aligned}
\log m_n &\sim \mathcal{N}(\mu_{j(n)}, \sigma^2) \\
\mu_j &\sim \mathcal{N}(\mu, \tau^2)
\end{aligned}
$$ (xev-marks-eq-level)

Here $j(n)$ is the flight of plume $n$. The fit gives $\sigma = 0.81$ and $\tau = 0.57$. So one flight's typical plume is easily twice as large as another's.

What makes a flight's plumes large? It could be the place, the aircraft (one of the two has smaller plumes in the table), or the weather. This table has the place and the aircraft but not the wind, so it can't separate them. In 2024 there's one that has it, and that's where the [next page](#xev-moving-marks) goes.

One thing isn't there: strips with many plumes don't have larger or smaller ones (rank correlation −0.05, and chance does that one time in five). So the split into two halves survives. It's the "drawn anew" that breaks.

### What it does to the total

Add up the rates of all plumes and divide by the hours flown. That's 12.1 t/h for each hour in the air. It's a yardstick to compare flights with, and not a flux. If you believe in independent plumes, the 90 % range is 11.5 to 12.7. If you draw whole flights again instead, it's 10.3 to 13.9. That's a range three times as wide. **The number of flights counts, and not the number of plumes.** You know this from tide gauges: ten years of hourly readings aren't 87,600 independent ones.

And it's a sum of what was *seen*. It isn't the emission of the basin, because nobody flew over all of it, some places were flown over many times, and small leaks don't show.

(xev-marks-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-marks-a1), nothing in common | small events aren't seen, and the wind decides how small | fewer events when they're larger | one model for both halves, [19.2](#xev-moving-marks) and [chapter 20](#xev-ch20) |
| [A2](#xev-marks-a2), drawn anew | flights, storms or sites have a level | groups differ more than shuffled ones | a level for each group, as above |
| | large events bring more events | bursts after the large ones | the size goes into the rate, a Hawkes process with marks, [chapter 22](#xev-ch22) |
| one law for all sizes | the tail is another process | too few large events in the fit | a threshold, [chapter 5](#xev-ch5) |

(xev-marks-which)=
## Which one to use

| You want | Use |
|---|---|
| only the number of events | no marks at all |
| the sum of many events, all alike | one law of sizes, fitted alone |
| the sum of the next flight, storm or season | a pace and a level that differ between groups |
| the largest one | a threshold and a tail |

If you remember one thing: **the times and the sizes are two separate fits, until something touches both. And the sum hangs on a few events, so ask how many independent groups you've really seen.**

(xev-marks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_n$ | when plume $n$ was seen, in hours in the air | $[0, T]$ | h |
| $m_n$ | its size, the mark | $\mathbb{R}_{>0}$ | kg/h |
| $N$ | how many plumes there are | $\mathbb{N}$ | — |
| $T$ | hours in the air | $\mathbb{R}_{>0}$ | h |
| $\lambda(t)$ | the rate of plumes, the *ground process* | $\mathbb{R}_{>0}$ | 1/h |
| $f(m \mid t)$ | the density of the sizes | $\mathbb{R}_{\geq 0}$ | h/kg |
| $\mu, \sigma$ | the mean and spread of $\log m$ | $\mathbb{R}, \mathbb{R}_{>0}$ | — |
| $j(n)$ | the flight of plume $n$ | $\{1, \dots, 43\}$ | — |
| $\mu_j, \tau$ | the level of flight $j$, and the spread of the levels | $\mathbb{R}, \mathbb{R}_{>0}$ | — |
| $S$ | the sum of the sizes; the figure shows $S / T$ | $\mathbb{R}_{\geq 0}$ | kg/h |

The priors: a gamma law with mean 20 and shape 1 for the pace, $\mathcal{N}(6, 1)$ for $\mu$, and a half-normal with width 1 for $\sigma$. The levels of the flights are fitted by maximum likelihood. The ranges of the gains come from drawing the 43 flights again.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-marks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-marks). The plumes are from Cusworth and others [@cusworth2021], [on Zenodo](https://doi.org/10.5281/zenodo.5610307) under CC BY 4.0. If you want to use them in research, the authors ask you to contact them first and to consider them as coauthors.
