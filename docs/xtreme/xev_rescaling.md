---
title: "18.1 · Time rescaling: is the rate right?"
subtitle: "Extremes and events · is the model right?"
short_title: "18.1 Time rescaling"
description: "Put the quakes of Central Italy on a clock that runs as fast as your model expects quakes. If the model is right, they come at random on it. We check four models in this way and find something wrong with all of them. The largest mistake of the best one isn't in the model but in the data."
label: "xev-rescaling"
date: "2026-12-30"
keywords: ["time rescaling", "compensator", "goodness of fit", "Kolmogorov-Smirnov test", "QQ plot", "residual analysis", "Hawkes process", "ETAS", "parametric bootstrap", "Central Italy", "pyrox-xtreme"]
abbreviations:
  KS: Kolmogorov-Smirnov
  QQ: quantile-quantile
  ETAS: epidemic-type aftershock sequence
---

+++ {"part": "abstract"}

You've fitted a rate to a list of events. Is it any good? You can't compare it with the true rate, because nobody ever sees that one. But there's a trick. Take a clock that runs fast when the model expects many events, and slowly when it expects few. If the model is right, the events come completely at random on this clock, whatever the model was. So one test does for all models. We try it on four models for the quakes of Central Italy, and none of them passes. The best one looks fine to the test that everybody uses. With an honest limit it fails, and the order of the quakes shows you where. **That plot points to a single quake, whose magnitude is too small in our catalogue. With the right one the model passes on the year that it was fitted to.**

+++

(xev-rescaling-problem)=
## The problem

For a regression you'd plot the residuals: the data minus the model. For events there's nothing to subtract. The model says "2.3 quakes a day at this moment", and the data says "a quake at 03:36". These two don't even have the same unit.

The last chapters compared models by their score on hidden days. That tells you which one is better, but not whether the best one is good. **And it doesn't tell you what's wrong with it.** For that you need to look at the events the way the model sees them.

### Running example: the quakes of Central Italy

The year from [chapter 16](#xev-hawkes): 1,038 quakes of magnitude 3 or more, from 15 August 2016 on. We bring four models, and all of them have seen the whole year:

| Model | The rate now | From |
|---|---|---|
| constant | always the same | [15.1](#xev-homogeneous-poisson) |
| exponential | each quake brings others, soon | [16.1](#xev-hawkes) |
| power law | and some of them much later | [16.2](#xev-kernels) |
| with sizes | and a large one brings more | [17.5](#xev-history) |

Here are the quakes on two clocks. On top is the one on your wall. At the bottom is the clock of the model:

::::{figure}
:label: fig-xev-rescaling-clocks

:::{anywidget} figures/rescaling.mjs
:css: figures/start.css

{
  "figure": "clocks",
  "alt": "Ticks for the quakes of two days on a line at the top, crowded after the shock of 24 August. Lines go down from each to its place on the clock of the model, where the ticks are spread much more evenly. With a constant rate the crowd stays a crowd"
}
:::

Choose the constant rate, and then one of the others.
::::

(xev-rescaling-idea)=
## The idea

**ELI5: the bus at rush hour.** Buses come every 5 minutes in the morning and once an hour at night. If you count in minutes, the gaps are all over the place. Now count in *buses that should have come by now*. Then the gap is about one, at 8 in the morning and at 3 at night. And if it isn't about one, the timetable is wrong.

It's the same as what you do with a sea surface temperature anomaly. You divide by the usual spread of that place and season, and then a value of 3 means the same in the Gulf Stream and in the tropics. Here we do it with time.

:::{prf:algorithm} Check a rate with its own clock
:label: xev-rescaling-alg

**Input:** the times of the events, and a fitted rate.

1. Add up the rate from the start to each event ([Step 1](#xev-rescaling-step-1)).
2. Compare the gaps on this clock with an exponential law ([Step 2](#xev-rescaling-step-2)).
3. Look at their order, at neighbours, and at everything else that shouldn't matter ([Step 3](#xev-rescaling-step-3)).
4. Make records from the model, fit each of them, and see how large these numbers usually are ([Step 4](#xev-rescaling-step-4)).

**Output:** a list of things that the model gets wrong.
:::

(xev-rescaling-model)=
## The model

(xev-rescaling-step-1)=
### Step 1: The clock

The clock shows how many events the rate $\lambda$ has expected so far. This is called the *compensator*:

$$
\Lambda(t) = \int_0^t \lambda(s)\, \mathrm{d}s
$$ (xev-rescaling-eq-clock)

For the Hawkes models each quake makes the clock run faster for a while. You just read it at each quake, and get new times $z_k = \Lambda(t_k)$. It has no unit. **If $\lambda$ is the true rate, the $z_k$ are a Poisson process with a rate of one** [@papangelou1972; @brown2002].

Why? In a short moment $\mathrm{d}t$ a quake comes with chance $\lambda\, \mathrm{d}t$. In the same moment the clock moves on by $\mathrm{d}z = \lambda\, \mathrm{d}t$. So the chance is $\mathrm{d}z$, always. The rate has cancelled out.

:::{prf:assumption} The rate knows its past
:label: xev-rescaling-a1
:enumerator: A1

$\lambda(t)$ may use everything that happened before $t$, but nothing that comes later.
:::

This is the only thing you need. A smoothed rate from [17.1](#xev-cox-process) doesn't qualify, because it has already seen the event that it should be surprised by.

(xev-rescaling-step-2)=
### Step 2: The gaps

On a clock like that the gaps $u_k = z_k - z_{k-1}$ are independent, and they follow the exponential law with mean 1. So sort them, and put them against the gaps that you'd expect. That's a QQ plot:

::::{figure}
:label: fig-xev-rescaling-sorted

:::{anywidget} figures/rescaling.mjs
:css: figures/start.css

{
  "figure": "sorted",
  "alt": "The sorted gaps on the clock against the gaps of an exponential law, with the diagonal and a band. The constant rate goes far off. The exponential kernel leaves the band at the largest gaps, up to 11. The power law and the one with sizes stay much closer to the diagonal"
}
:::

If the rate is right, about nine in ten dots stay in the band.
::::

Usually one number is made from this. It's the largest distance between the share of the gaps that are shorter than $u$ and the share that should be:

$$
D = \max_u \left| \hat{F}(u) - (1 - e^{-u}) \right|
$$ (xev-rescaling-eq-ks)

That's the KS statistic. A table in the back of a textbook tells you how large it may be. For 1,038 quakes 0.042 is the limit, if you accept a false alarm in 5 % of the cases:

| Model | $D$ | Chance by the textbook |
|---|--:|--:|
| constant | 0.503 | 0 |
| exponential | 0.056 | 0.3 % |
| power law | 0.051 | 0.9 % |
| **with sizes** | **0.034** | **18 %** |

So the first three are wrong and the last one is fine? Many papers would stop here. We don't.

(xev-rescaling-step-3)=
### Step 3: Everything else that shouldn't matter

$D$ only knows the gaps as a pile. If you shuffle them, it stays the same. But "completely at random" says much more. The gaps shouldn't depend on when they come, on the gap before them, or on anything else you know about the quakes. So we ask three more questions:

| Check | The number | It should be |
|---|---|---|
| gaps | $D$, the distance to the exponential law | small |
| order | the largest gap between count and clock, as a share of all quakes | small |
| neighbours | rank correlation of a gap with the next one | zero |
| sizes | rank correlation of a magnitude with the gap after it | zero |

The second one deserves a plot. Take the number of quakes so far, minus what the clock shows. That's the residual we were missing at the start, and it does have a unit: quakes.

::::{figure}
:label: fig-xev-rescaling-ahead

:::{anywidget} figures/rescaling.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Quakes that came minus the clock, through the year. The power law runs 134 quakes ahead of the clock on 30 October and comes back slowly until summer. The model with sizes is 52 ahead at one time and 89 behind at another. The band for a right model reaches 45 to each side"
}
:::

Above zero, more quakes came than the model expected. The last button is for [the end of the page](#xev-rescaling-norcia).
::::

The power law doesn't look at magnitudes, so the shock of Norcia on 30 October takes it by surprise. Just before, the count is 32 quakes ahead of the clock. Eight hours later it's 134 ahead, and it takes until summer until the two are nearly together again.

The model with sizes makes the opposite mistake first. After Amatrice, on 24 August, it expects too many: by the middle of September it's 72 quakes too high. Then in six hours on 30 October 209 quakes come, where it expected 120. **So for this model the first large shock brought too few quakes, and the second one too many.**

And the neighbours? Put the gaps in five groups, from the shortest to the longest, and count which kind follows which:

::::{figure}
:label: fig-xev-rescaling-neighbours

:::{anywidget} figures/rescaling.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "A table of five by five cells: the group of a gap against the group of the next one. With the power law short gaps follow short gaps more often than by chance. With sizes most cells are close to one. With a constant rate the diagonal is several times too large at both ends"
}
:::

1.0 is chance. If the model were right, all cells would be close to it.
::::

With the power law a very short gap is followed by another one 1.6 times as often as it should be. In other words, when it's busier than the model thinks, it stays busier for a while. Something is missing that lasts longer than one gap.

(xev-rescaling-step-4)=
### Step 4: How large is usual?

We've fitted the clock to the same quakes that we check with it. So it fits better than a right clock would, and the table in the textbook is too generous [@reynaud2014]. It was made for a clock that you knew before.

The way out takes a computer and no theory. Make a year of quakes from the fitted model. Fit the model again to this year. Do the four checks. Repeat it 200 times. **Now you know what the checks say when nothing is wrong:**

| | gaps | order | neighbours | sizes |
|---|--:|--:|--:|--:|
| *limit, power law* | *0.026* | *0.044* | *0.07* | *0.06* |
| power law | 0.051 | 0.129 | 0.22 | −0.16 |
| *limit, with sizes* | *0.030* | *0.037* | *0.06* | *0.06* |
| with sizes | 0.034 | 0.086 | 0.08 | 0.02 |

One made year in 20 is beyond the limit. The honest limit for $D$ is 0.03 and not 0.042. **So the model with sizes fails the gap test too, with a chance of 1.5 % instead of 18 %.** And in the order it's worse than all of the made years, and the neighbours are beyond their limit too. (With sizes, 7 of the 200 made years ran away with far too many quakes, so they don't count.)

:::{dropdown} Code: a clock and its checks

We make the quakes here, so that we know what's wrong: the true model has a long memory, and we fit one with a short memory.

```python
import jax
import jax.numpy as jnp
import numpy as np
from pyrox_xtreme.point_processes.operators import ExponentialHawkes
from scipy import stats
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
rng, days, places = np.random.default_rng(3), 300.0, 1024


def make(background, children, delay):
    """Made quakes, family by family. `delay(n)` draws n delays."""
    now, families = rng.uniform(0, days, rng.poisson(background * days)), []
    while len(now):
        families.append(now)
        now = np.repeat(now, rng.poisson(children, len(now)))
        now = now + delay(len(now))
        now = now[now < days]
    return np.sort(np.concatenate(families))


def process(q):
    background, children, delay = jnp.exp(q)
    return ExponentialHawkes(background, children / delay, 1 / delay, observation_window=days)


def padded(times):
    """All records get the same length, so that JAX compiles only once."""
    fill = np.full(places - len(times), days)
    return jnp.asarray(np.append(times, fill)), jnp.arange(places) < len(times)


loss = jax.jit(jax.value_and_grad(lambda q, t, mask: -process(q).log_prob(t, mask) + 0.05 * (q**2).sum()))
curve = jax.jit(lambda q, t, mask: process(q).compensator_curve(t, mask)[1])


def fit(times):
    data = padded(times)
    return minimize(lambda q: [np.asarray(v) for v in loss(q, *data)], np.log([1, 0.5, 0.1]), jac=True).x


def checks(q, times):
    clock = np.asarray(curve(q, *padded(times)))[: len(times)]
    gaps = np.diff(clock, prepend=0.0)
    return {
        "gaps": stats.kstest(gaps, "expon").statistic,
        "order": stats.kstest(clock / clock[-1], "uniform").statistic,
        "neighbours": abs(stats.spearmanr(gaps[1:], gaps[:-1]).statistic),
    }


quakes = make(0.5, 0.75, lambda n: 0.005 * (rng.random(n) ** (-1 / 0.3) - 1))
q = fit(quakes)
found = checks(q, quakes)

usual = []
for _ in range(200):
    background, children, delay = np.exp(q)
    again = make(background, children, lambda n: rng.exponential(delay, n))
    usual.append(checks(fit(again), again))

print(len(quakes), "quakes")
for name, value in found.items():
    limit = np.quantile([u[name] for u in usual], 0.95)
    print(f"{name}: {value:.3f}, and 95 % of the made records stay below {limit:.3f}")
print(f"the textbook would say {stats.kstwo.isf(0.05, len(quakes)):.3f} for the gaps")
```

For your own model, `process(q).goodness_of_fit(times, mask)` gives the gaps, $D$ and the two axes of the QQ plot in one call. In the bench we also draw the magnitudes, to check the sizes.
:::

(xev-rescaling-test)=
## Does it hold?

### Which check finds which mistake?

We make records with a known mistake, 500 for each case. For instance, the true rate has a season, and we fit a constant one. How often does each check notice? The limits are set so that each gives a false alarm in 5 % of the cases:

::::{figure}
:label: fig-xev-rescaling-study

:::{anywidget} figures/rescaling.mjs
:css: figures/start.css

{
  "figure": "study",
  "alt": "For five cases, how often each of four checks finds the mistake. With 300 events a missing season is found by the order always and by the gaps in a third. Missing triggering is found by the gaps always. A longer memory is found by the gaps in 82 percent. Missing sizes are found by the check on the sizes in 71 percent and hardly by the others"
}
:::

Choose how many events there are.
::::

| Left out, 300 events | gaps | order | neighbours | sizes |
|---|--:|--:|--:|--:|
| nothing | 5 % | 8 % | 5 % | 4 % |
| a season | 34 % | **100 %** | 27 % | 8 % |
| triggering | **100 %** | 37 % | 54 % | 6 % |
| a longer memory | **82 %** | 35 % | 9 % | 5 % |
| children by size | 10 % | 7 % | 8 % | **71 %** |

**There's no best check. Each one finds what it looks at.** The gaps are great at triggering and poor at a season. A slow change hardly alters the pile of gaps: some are a bit longer, some a bit shorter, and it's their order that gives it away. And if large quakes have more children and your model doesn't know, a check that uses the magnitudes is by far the best way to find out.

So "the model passed the KS test" means very little by itself. It could be missing the whole season.

### And the limit from the textbook?

In all these cases the textbook limit for $D$ gives an alarm in 1 % of the right models or less. That sounds good, but it's a test that sleeps. With 300 events it finds the missing season in 12 % of the records, where the honest limit finds 34 %. With 1,000 it's 42 % against 77 %.

### On days that the model hasn't seen

You can also do it the hard way. Fit the models to the first 62 days, and let the clocks run through the other ten months, with 836 quakes. Now nothing has been fitted to the quakes we check with:

| | Expected | Gaps, $D$ | Score |
|---|--:|--:|--:|
| constant | 990 | 0.506 | 0 |
| exponential | 876 | 0.098 | 2.29 |
| power law | 939 | 0.048 | 2.48 |
| **with sizes** | **626** | **0.177** | **2.54** |

The score is the one of [17.5](#xev-history), in nats a quake over the constant rate. **The model with the best score has much worse gaps and a much worse total than the power law.** At least it does until we find out why, [below](#xev-rescaling-norcia). It expects 626 quakes, and 836 come. How can that be? The score mostly asks: did you give a high rate to the moments when quakes came? It does, because it reacts strongly to large quakes. The clock asks: do your numbers add up? They don't yet. The score counts the total too, but here a total that's a quarter too low costs only 0.04 nats a quake.

Both are true, and you want both. If you warn people when the rate is high, the score matters more. If you say how many quakes to expect this month, look at the clock.

(xev-rescaling-norcia)=
### So what's wrong with the last one?

The plot of the count told us where to look. The model with sizes expects too much from Amatrice and too little from Norcia. In our catalogue both shocks have a magnitude of 6.1. So the model has to give them the same number of children, and it settles in between. But the seismologists who worked on this sequence give Norcia a 6.5 [@chiaraluce2017]. With the slope that we've fitted, 0.44 more in the magnitude (the catalogue has 6.06) means 2.6 times as many children.

So we change this one number, fit again, and make 200 new years for the limits:

| With sizes | Norcia 6.1 | Norcia 6.5 | Limit |
|---|--:|--:|--:|
| gaps | 0.034 | 0.030 | 0.030 |
| order | 0.086 | 0.032 | 0.035 |
| neighbours | 0.08 | 0.05 | 0.06 |
| sizes | 0.02 | 0.01 | 0.06 |
| most quakes off the clock | 89 | 33 | 37 |

**Now it passes, though the gaps are just at the limit, with a chance of 5 %.** The likelihood of the year gets 45 nats better, and no number was added to the model. On the hidden months it gets better, but it doesn't pass. It expects 797 quakes there instead of 626, and 836 came. Its score rises from 2.54 to 2.65, and $D$ falls from 0.177 to 0.073. But nothing was fitted to these months, so here the textbook is right, and its limit is 0.047. This model has learned from 202 quakes only. You can see it in the [plot of the count](#fig-xev-rescaling-ahead), under the last button.

In [16.1](#xev-hawkes) I had already noted that the largest shocks are too small in this catalogue, and then I didn't use it. The plot brought me back to it, so this isn't an independent test. But the 6.5 isn't mine, and it was measured from the waves and not from the aftershocks. That's what residuals are for. **We went looking for a mistake in the model, and found one in the data.** The gap test with the limit from the textbook would have said "18 %, all fine", and we'd have gone home.

(xev-rescaling-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-rescaling-a1), only the past | you use a smoothed rate | a clock that's too good | use the filtered rate, as in [17.2](#xev-markov-intensity) |
| nothing was fitted | always, nearly | too few alarms | made records with their own fit |
| times are exact | you only have the day | many gaps are exactly the same | spread the events at random over the day, or test the counts of days |
| the data is right | one large quake has the wrong size | a jump in the count at that moment | compare with another catalogue |
| no event is missing | small quakes are lost after a large one | the count stays behind the clock for some hours | leave out these hours, or use a higher smallest magnitude |
| enough events | you have thirty | nothing is found | say so. That's not the same as "the model is right" |

(xev-rescaling-which)=
## Which one to use

| You fear | Look at |
|---|---|
| events that bring events | the gaps, in a QQ plot |
| a season, a trend, a change of the instrument | the count minus the clock |
| something hidden that lasts for a while | the neighbours |
| that something you know should matter | the gaps against that thing |
| that you've fitted too much | the clock on hidden events |

If you do only one, plot the count minus the clock. You see at once when it went wrong, and by how many events.

If you remember one thing: **on its own clock, a right model leaves nothing to see. So look at everything, and not only at the gaps.**

(xev-rescaling-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_k$ | the time of quake $k$ | $\mathbb{R}_{\geq 0}$ | days |
| $\lambda(t)$ | the rate, given all quakes before $t$ | $\mathbb{R}_{>0}$ | 1/day |
| $\Lambda(t)$ | the clock, or compensator: quakes expected until $t$ | $\mathbb{R}_{\geq 0}$ | — |
| $z_k$ | what the clock shows at quake $k$ | $\mathbb{R}_{\geq 0}$ | — |
| $u_k$ | the gap on the clock before quake $k$ | $\mathbb{R}_{\geq 0}$ | — |
| $\hat{F}(u)$ | the share of the gaps that are shorter than $u$ | $[0, 1]$ | — |
| $D$ | the KS statistic, the largest distance to the exponential law | $[0, 1]$ | — |

The made records of the study have about 100, 300 or 1,000 events. The season swings by half of the mean rate, once in the record. The triggering has 0.3 children for each event. The longer memory is a power law with 0.8 children, and we fit an exponential to it. The children by size are those of [17.5](#xev-history).
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-checked-events/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-checked-events). The data is the catalogue of Tan and others ([Zenodo](https://zenodo.org/records/4736089), CC BY 4.0). For earthquakes this kind of check goes back to [@ogata1988].
