---
title: "19.2 · When the sizes move"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "19.2 Moving marks"
description: "In spring 2024 the typical methane plume over the Permian Basin was four times as large on one flight as on another, five days before. The wind has a lot to do with it: small plumes disappear when it blows, though that doesn't seem to be all. We let the law of the sizes move, count what's missing, and see how a trend can look far too sure."
label: "xev-moving-marks"
date: "2026-12-30"
keywords: ["marked point process", "time-varying marks", "covariates", "methane", "wind", "detection limit", "selection", "hierarchical model", "spurious trend", "Permian Basin", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

On 1 May 2024 the typical methane plume over the Permian Basin had 124 kg/h. On 6 May it had 506. Did the leaks get worse? We let the law of the sizes move, first with the date and then with the wind. **With twice the wind, plumes are 1.6 times as large, and the date adds nothing.** Then we look closer: in strong wind small plumes come nine times less often, so they're hidden. But that's probably not all of it, since then the sum should fall too, and we see no such fall. And in autumn 2019 the sizes seem to fall by 43 % a month. With two aircraft and only 43 flights in mind, it's anything from 2 to 50.

+++

(xev-moving-marks-problem)=
## The problem

In [19.1](#xev-marks) each plume had a size, and all sizes came from one law. That failed: the plumes of one flight are alike. So the law moves. But with what?

In spring 2024 one of the two aircraft was back over the Permian Basin [@cusworth2026]. This time the table has the wind too, for each plume. After the authors' own checks 1,378 plumes on 13 flights are left, from 30 April to 17 May. 1,222 of them have a rate, and we use these. (In strong wind 13 % have none, in calm air 7 %. That makes our counts on windy days a little low. Strips that saw nothing aren't in the table, and that makes them a little high.) Here's the median rate of each flight:

::::{figure}
:label: fig-xev-moving-marks-wind

:::{anywidget} figures/moving_marks.mjs
:css: figures/start.css

{
  "figure": "wind",
  "alt": "A dot for the median rate of each of 13 flights. By date they jump up from 124 kilograms an hour on 1 May to 506 on 6 May and come back down. By wind they lie close to a rising line, from 124 at 1.7 metres a second to 506 at 7.4"
}
:::

Press *By wind* and see the zigzag turn into a line.
::::

By date it's a zigzag. By wind it's a line. The same plumes, only sorted another way.

(xev-moving-marks-idea)=
## The idea

**ELI5: shells on the beach.** You go to the beach every day and note how large the shells are. On calm days you find many small ones and a few large ones. After a storm you find only large ones. Did the shellfish grow overnight? No. The waves took the small ones away before you came.

So there are two very different reasons why sizes move:

- **The things themselves change.** The leaks get larger.
- **What you see changes.** The leaks stay as they are, and the small ones drop out.

In the first case all sizes shift. In the second the large ones stay, and there are *fewer events*. **You can't tell the two apart from the sizes alone. You also have to count.** That's why you want the times and the sizes in one model.

:::{prf:algorithm} Sizes that move
:label: xev-moving-marks-alg

**Input:** times, sizes, and what might move them.

1. Let the law of the sizes depend on it ([Step 1](#xev-moving-marks-step-1)).
2. Score it on whole hidden groups, against rivals such as the date ([Step 2](#xev-moving-marks-step-2)).
3. Count how often each size comes, to see whether the sizes shift or the small ones are missing ([Step 3](#xev-moving-marks-step-3)).

**Output:** a law of the sizes for each moment, and a check whether missing small ones can explain its move.
:::

(xev-moving-marks-model)=
## The model

(xev-moving-marks-step-1)=
### Step 1: A law that depends on something

The likelihood of [19.1](#xev-marks-model) had $f(m \mid t)$ in it all along. We only never used the $t$. Now the middle of the law moves with the wind $u_n$ of the plume, and each flight $j$ still has a level $\delta_j$ of its own:

$$
\begin{aligned}
\log m_n &= \alpha + \beta \log u_n + \delta_{j(n)} + \varepsilon_n \\
\delta_j &\sim \mathcal{N}(0, \tau^2), \quad \varepsilon_n \sim \mathcal{N}(0, \sigma^2)
\end{aligned}
$$ (xev-moving-marks-eq-line)

The logarithm on both sides makes $\beta$ easy to read: with twice the wind, sizes grow by the factor $2^\beta$. With $\beta = 0$ the wind doesn't matter, and with $\beta = 1$ sizes grow in step with it.

:::{prf:assumption} The wind is the only thing that moves
:label: xev-moving-marks-a1
:enumerator: A1

What else changes from flight to flight is random, and goes into $\delta_j$.
:::

| | Slope | Spread between flights $\tau$ |
|---|--:|--:|
| nothing | — | 0.36 (0.25 to 0.53) |
| weeks | −0.06 a week (−0.29 to 0.17) | 0.37 (0.26 to 0.56) |
| **log wind** | **0.66 (0.56 to 0.76)** | **0.13 (0.08 to 0.22)** |

$2^{0.66}$ is 1.6. **The wind takes most of what made the flights differ.** Before, $\tau$ was 0.36, and with the wind 0.13 is left. The date takes nothing.

:::{dropdown} Code: sizes that move with the wind

Made plumes again, so it runs without the data. The leaks here never change. Only the small ones aren't seen when it's windy. (The flights differ in nothing but the wind, so there's no level $\delta_j$ in the model.)

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import constant_mark_distribution, time_varying_marks
from pyrox_xtreme.point_processes.distributions import MarkedTemporalPointProcess
from pyrox_xtreme.point_processes.operators import HomogeneousPoissonProcess

jax.config.update("jax_enable_x64", True)
rng = np.random.default_rng(0)

# ten flights of four hours, each with its wind in m/s
wind = jnp.array([3.0, 1.8, 6.0, 3.3, 7.0, 5.4, 2.8, 3.6, 2.0, 2.4])
hours = 40.0


def log_wind(t):
    return jnp.log(wind)[jnp.clip((t // 4).astype(int), 0, 9)]


# 100 leaks an hour, always from the same law. The line that hides them goes up with the wind
N = rng.poisson(100 * hours)
t = np.sort(rng.uniform(0, hours, N))
leaks = rng.lognormal(4.6, 1.0, N)
line = np.exp(4.2 + np.asarray(log_wind(jnp.asarray(t))) + 0.4 * rng.normal(size=N))
seen = leaks > line
times, sizes = jnp.asarray(t[seen]), jnp.asarray(leaks[seen])
mask = jnp.ones(len(times), bool)
print(len(times), "of", N, "leaks are seen")


def model(moves):
    pace = numpyro.sample("pace", dist.Gamma(1.0, 1 / 20))
    level = numpyro.sample("level", dist.Normal(5.0, 2.0))
    sd = numpyro.sample("sd", dist.HalfNormal(1.0))
    if moves:
        slope = numpyro.sample("slope", dist.Normal(0.0, 1.0))
        law = time_varying_marks(lambda t: dist.LogNormal(level + slope * log_wind(t), sd))
    else:
        law = constant_mark_distribution(dist.LogNormal(level, sd))
    process = MarkedTemporalPointProcess(
        ground=HomogeneousPoissonProcess(pace, hours),
        mark_distribution_fn=law,
        history_at_each_event=False,
        max_events=len(times),
    )
    numpyro.sample("plumes", process, obs=(times, mask, sizes))


chain = MCMC(NUTS(model), num_warmup=500, num_samples=1000, progress_bar=False)
chain.run(jax.random.key(0), True)
low, mid, high = np.quantile(chain.get_samples()["slope"], [0.05, 0.5, 0.95])
print(f"slope {mid:.2f} ({low:.2f} to {high:.2f}), and no leak has changed")

# so count: how many small and how many large ones come in an hour?
calm = np.asarray(log_wind(times)) < np.log(3)
for name, a, b in (("up to 300 kg/h", 0, 300), ("above 600", 600, 1e9)):
    of = np.asarray((sizes > a) & (sizes <= b))
    print(f"{name}: {(of & calm).sum() / 16:.1f} an hour below 3 m/s, {(of & ~calm).sum() / 24:.1f} above")
```
:::

(xev-moving-marks-step-2)=
### Step 2: Does it help on a hidden flight?

The slope could still be a lucky accident, as we've only 13 flights. So hide one, fit to the other twelve, and score its plumes. The rival is one law for all flights:

| What moves the sizes | Gain on hidden flights, nats a plume |
|---|--:|
| weeks | −0.012 (−0.023 to −0.002) |
| **log wind** | **0.069 (0.026 to 0.131)** |
| both | 0.065 (0.023 to 0.128) |

**A line through the dates makes it worse, and the wind helps.** The gain isn't huge. But it comes from one single number, and from flights that the fit has never seen.

(xev-moving-marks-step-3)=
### Step 3: Do the leaks grow, or do the small ones hide?

Why should a leak care about the wind? A valve that's stuck doesn't. There are two honest candidates.

**The rate is made from the wind.** The aircraft can't see a rate. It sees how much methane hangs in the air and how long the plume is. The rate is this amount per metre, times the wind:

$$
m = 3600\, u\, \frac{M}{L}
$$ (xev-moving-marks-eq-rate)

Here $M$ is the methane in kg, $L$ the length in metres, and 3,600 makes hours out of seconds. (The authors average the ratio along the plume.) So if the wind of a flight is 30 % too high, all of its rates are too.

**Small plumes vanish.** Wind spreads the methane. With twice the wind the same leak leaves half the methane over each metre, and at some point the instrument can't see it. So the smallest rate that you can see grows in step with the wind.

If only the small ones vanish, those far above the line must come as often as before. So count:

::::{figure}
:label: fig-xev-moving-marks-paces

:::{anywidget} figures/moving_marks.mjs
:css: figures/start.css

{
  "figure": "paces",
  "alt": "Plumes in an hour for each flight, against its wind. Those up to 150 kilograms an hour come 16 to 19 times an hour below 2.5 metres a second and one to three times above 5. Those above 500 vary from 0.3 to 9 an hour, with no clear trend"
}
:::

Small, middle and large plumes, by the wind of the flight.
::::

| Plumes | Below 2.5 m/s | Above 5 m/s |
|---|--:|--:|
| up to 150 kg/h | 17.0 an hour | 1.9 an hour |
| above 500 kg/h | 4.5 an hour | 5.3 an hour |

**The small plumes fall to a ninth.** So the shells are real: the wind hides the small ones. For the large ones we see no fall. But that's four calm flights against four windy ones. Their pace goes with the wind to the power 0.39 (−0.47 to 0.87), so with twice the wind there could be a quarter fewer or 80 % more.

The first candidate isn't out either. If each flight's wind had an error of 30 %, this alone would give a slope of 0.35, half of what we see. Can hiding do it alone? For that we need a model.

### One law of leaks, seen through the wind

Now write it down. All leaks have one lognormal law, on every day. The chance to see a leak of rate $m$ in a wind $u$ is

$$
p(m, u) = \Phi\left(\frac{\log m - \log(h\, u)}{b}\right)
$$ (xev-moving-marks-eq-seen)

$\Phi$ goes from 0 to 1, $h\,u$ is the rate that you see half of the time, and $b$ says how soft this line is. What we see is then the law of the leaks times $p$, made to add up to one again:

$$
f(m \mid u) = \frac{f(m)\, p(m, u)}{\int f(m')\, p(m', u)\, \mathrm{d}m'}
$$ (xev-moving-marks-eq-law)

And the integral at the bottom is the share of the leaks that you see. So it multiplies the pace too. **Here the two halves of the likelihood share their parameters, and you must fit them together.** It's the first time that [A1 of 19.1](#xev-marks-a1) breaks.

::::{figure}
:label: fig-xev-moving-marks-through

:::{anywidget} figures/moving_marks.mjs
:css: figures/start.css

{
  "figure": "through",
  "alt": "Bars for the sizes of the plumes seen in nearly the same wind, with the curve of the model and the chance to see a leak. At 2 metres a second the bars have their middle near 150 kilograms an hour, at 7 near 350. The curve follows them, though the law of the leaks behind it is the same"
}
:::

Move the wind. The law of the leaks behind it never moves.
::::

At 2 m/s the model expects a median of 158 kg/h, at 4 m/s 240, and at 8 m/s 372. On hidden flights it gains 0.075 nats a plume (0.034 to 0.135). That's as good as the line of Step 1, or a touch better (0.007, with −0.001 to 0.013). And it doesn't fit a slope. The slope follows from a line that we assume to go up in step with the wind.

:::{prf:assumption} The leaks don't know the wind
:label: xev-moving-marks-a2
:enumerator: A2

The law and the number of the leaks are the same on every day. Only the chance to see them changes.
:::

(xev-moving-marks-test)=
## Does it hold?

### Is hiding the whole story?

The model fits the sizes. But it also says how many plumes there should be, and what they add up to. So compare with the record:

| | Hidden small ones alone | Record |
|---|--:|--:|
| how the sum of an hour goes with the wind | −0.62 (−0.80 to −0.47) | −0.01 (−0.44 to 0.31) |
| fewer plumes at 8 m/s than at 2 | 5.1 times (3.9 to 6.8) | 2.0 times (1.3 to 3.3) |

(The first row is a power: at −0.62, four times the wind leaves less than half of the sum.) **If the wind hid plumes the way our model says, the sum would have to fall. In the record we see no fall.** The middle plumes hold up better than they should, and perhaps the large ones too.

So either something else makes the rates larger when it blows, or our hidden line goes up too fast with the wind. My first suspect is the wind itself: the rate is made from it, so its errors go straight in. But leaks that really grow would look the same, and this record can't tell these apart. What we know is that the small ones go missing, and that our simple model of it isn't enough. What the rest is, 13 flights don't say.

### How many are missed? Don't ask

The model has an answer for how many leaks there are in all. In a wind of 2 m/s you see 18 % of them, it says. But look at the range: 8 to 33 %. At 8 m/s it's 1 to 8 %. The sizes that you never see are pure guesswork: it's the left half of a lognormal curve of which we only know the right half. **So I'd not use this number.** And it's even less sure than that, since the sizes have no level for each flight in this model. To learn what's missed you need looks at places that you know, with and without a plume. This record has them, and [chapter 20](#xev-ch20) uses them.

### A trend that isn't sure

Back to autumn 2019, with its 43 flights. Put a line through the dates:

::::{figure}
:label: fig-xev-moving-marks-season

:::{anywidget} figures/moving_marks.mjs
:css: figures/start.css

{
  "figure": "season",
  "alt": "A dot for the usual rate of each flight from the end of September to the start of November 2019, with a line that falls by 43 percent a month. With a line for each of the two aircraft it falls by 30 percent a month, and one aircraft, which flew mostly later, lies below the other"
}
:::

One line, or one for each aircraft.
::::

The sizes fall by 43 % a month. If you count every plume as independent, you're very sure of it: 38 to 47 %. Would you write a paper? Look at two things first.

**Two aircraft flew.** One of them came in later and has smaller plumes in the table. With a level for each aircraft it's 30 % a month. So a part of the trend goes with the aircraft. That may be the instrument, or the places that it flew over. If you've ever joined two satellites into one record, you know this feeling.

**The plumes of one flight are alike.** So you don't have 3,067 witnesses, you have 43. Draw whole flights again, and the 43 % gets a range of 24 to 58. And the 30 %, with a level for each aircraft, gets 2 to 50. There may be a fall, but we know little about its size.

How bad is it to count plumes one by one? I made 2,000 campaigns without any trend, with the same flights and with levels that differ as they did in [19.1](#xev-marks-test). With 90 % ranges you'd expect a false trend in 10 % of them. **You find one in 77 %.** And if the plumes of a flight weren't alike, it would be 9 %.

### Reading the flight as you go

The levels aren't only a nuisance. After the first strip of a flight you know a bit about its level, and you can use this for the next one. Here the law of the sizes depends on the *history*, which pyrox-xtreme hands to your function as its second argument. On the flights of 2019 we forecast each strip from the earlier ones of its flight. From the second strip on this gains 0.093 nats a plume over one law for all (0.054 to 0.138), without knowing what makes the flights differ. **So if you don't have the wind, the flight itself tells you something.**

(xev-moving-marks-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-moving-marks-a1), only the wind moves | something else goes along with it, such as the place or the time of day | a slope that changes when you add it | put both in, and hide whole flights |
| | the size is worked out from the wind | a slope even without any effect | the errors of the wind in the model |
| [A2](#xev-moving-marks-a2), the leaks don't know the wind | wind makes a leak larger, such as a flare that it blows out | more large ones on windy days (errors of the wind look the same) | the law of the leaks may move too |
| a flight has one level | it changes on the way | neighbours are more alike than ends | the history, or a [state-space model](#xev-ch10) |

(xev-moving-marks-which)=
## Which one to use

| You see | Use |
|---|---|
| groups that differ, and you know why | a line on what moves them, plus a level for each group |
| groups that differ, and you don't | a level for each group, or the history |
| larger sizes *and* fewer events | a chance to be seen, with both halves fitted together |
| a trend in the sizes | first the instruments, then whole groups drawn again |

If you remember one thing: **when sizes grow, count. If the small ones are gone, the typical size goes up even when nothing has grown. So look at the large ones and at the sum before you say that it has.**

(xev-moving-marks-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $m_n$ | the rate of plume $n$, its mark | $\mathbb{R}_{>0}$ | kg/h |
| $u_n$ | the wind at plume $n$ | $\mathbb{R}_{>0}$ | m/s |
| $\alpha, \beta$ | the level, and the slope with the wind | $\mathbb{R}$ | — |
| $\delta_j, \tau$ | the level of flight $j$, and the spread of these | $\mathbb{R}, \mathbb{R}_{>0}$ | — |
| $\varepsilon_n, \sigma$ | what's left for each plume, and its spread | $\mathbb{R}, \mathbb{R}_{>0}$ | — |
| $p(m, u)$ | the chance to see a leak | $[0, 1]$ | — |
| $M, L$ | the methane in a plume, and its length | $\mathbb{R}_{>0}$ | kg, m |
| $\Phi$ | the cumulative law of a standard normal | $[0, 1]$ | — |
| $h$ | the rate you see half of the time, for each m/s of wind | $\mathbb{R}_{>0}$ | kg/h per m/s |
| $b$ | how soft this line is | $\mathbb{R}_{>0}$ | — |
| $f(m)$ | the law of all leaks, seen or not: $\log m \sim \mathcal{N}(\mu_f, \sigma_f^2)$ | $\mathbb{R}_{\geq 0}$ | h/kg |

In the fit the wind and the weeks are measured from their mean. The number of plumes of a flight has a negative binomial law round the pace of the leaks times the share that's seen, since flights differ in more than the wind. With this law the share has a closed form, $\Phi\big((\mu_f - \log(h u)) / \sqrt{\sigma_f^2 + b^2}\big)$. The models of 2024 are fitted with NUTS. The trend of 2019 is least squares, and the levels are maximum likelihood. The scores on hidden flights use the best fit of each line, without the levels.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-marks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-marks). The plumes of 2024 are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0. Those of 2019 are the ones of [19.1](#xev-marks), and their authors ask you to contact them before you use them in research.
