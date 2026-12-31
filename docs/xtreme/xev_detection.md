---
title: "20.1 · Small leaks go unseen"
subtitle: "Extremes and events · marks, thinning and persistence"
short_title: "20.1 Detection as thinning"
description: "An aircraft doesn't see every methane leak that it flies over. Which ones does it miss? The sizes of the plumes can't tell. Two looks at the same leak minutes apart can. They give a line that rises with the wind, and it clears up most of a puzzle that the last chapter left open."
label: "xev-detection"
date: "2026-12-30"
keywords: ["thinning", "probability of detection", "detection limit", "marked point process", "double observer", "capture-recapture", "methane", "wind", "Permian Basin", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

An aircraft sees only a part of the methane leaks below it. To say how many there are, we need the chance that a leak is seen. The sizes of the plumes don't tell us that. But over the Permian Basin the aircraft often came back within minutes, so one look can check the other. **When one look saw a plume, the other one saw it too in 76 % of the cases.** From these pairs we get the chance to see a leak of any size in any wind. In a wind of 3 m/s the chance gets to half of its best value at about 50 kg/h, where the sizes alone had said 190. And with the new line we can go back to the puzzle of [19.2](#xev-moving-marks): hiding explains why fewer plumes come in strong wind, but not all of why they're larger.

+++

(xev-detection-problem)=
## The problem

In [19.2](#xev-moving-marks) we found that plumes over the Permian Basin are 1.6 times as large in twice the wind. A part of it was clear: the wind hides the small ones. So we wrote down a chance to see a leak and fitted it to the sizes of the plumes. It didn't go well. The fit said that in a wind of 2 m/s you see somewhere between 8 and 33 % of the leaks. And it said that the sum of the plumes should fall by more than half from 2 to 8 m/s, which it doesn't.

The trouble is that we only had plumes that were *seen*. If small plumes are rare, are small leaks rare, or are they hard to see? The sizes can't answer that.

This time we use the looks that saw nothing. In spring 2024 the aircraft flew over 497 sources that it saw at least once, and it looked at them 3,048 times [@cusworth2026]. Only 1,298 of these looks saw a plume. And its flight strips overlap, so the same place often comes into view twice, some nine minutes apart.

(xev-detection-idea)=
## The idea

**ELI5: two people counting whales.** Two people stand on a ship and count whales, each on their own. One of them sees ten. The other one saw eight of these ten. So the second one sees about eight whales out of ten, and you know this without knowing how many whales there are. If they compare small whales and large ones, or calm days and rough ones, they learn how the chance to see one depends on it.

Ecologists call this a double-observer survey. Our two observers are the same aircraft, nine minutes apart. A leak rarely stops in nine minutes. (We come back to that.) So if one look saw a plume and the other didn't, the other one missed it.

Once you know the chance to be seen, everything else follows from one idea:

> What you see is the process of all leaks, with some of its events thrown away at random. The smaller the leak, the likelier it goes.

That's called **thinning**. In [15.4](#xev-poisson-sampling-step-2) we did it on purpose, to draw events. Here the instrument does it to us.

:::{prf:algorithm} Leaks from plumes
:label: xev-detection-alg

**Input:** plumes with a size, and pairs of looks at the same source a few minutes apart.

1. Write what you see as a thinned process ([Step 1](#xev-detection-step-1)).
2. Get the chance to be seen from the pairs ([Step 2](#xev-detection-step-2)).
3. Put it into the likelihood, and get the sizes and the pace of *all* leaks ([Step 3](#xev-detection-step-3)).

**Output:** how many leaks there are and how large, and what part of them you see.
:::

(xev-detection-model)=
## The model

(xev-detection-step-1)=
### Step 1: Keep each event with a chance

All leaks come with a pace $\lambda(t)$ and a law of sizes $f(m)$, as in [19.1](#xev-marks-model). An event of size $m$ in the wind $u$ is seen with the chance $p(m, u)$, on its own and without a look at the others. Then the seen events are again a point process, and its rate is a product:

$$
\lambda_\text{seen}(t, m) = p(m, u_t)\, \lambda(t)\, f(m)
$$ (xev-detection-eq-thin)

The log-likelihood of the plumes $(t_n, m_n)$ follows the usual recipe, a sum over what came minus what you'd expect:

$$
\begin{aligned}
\ell &= \sum_n \log \lambda(t_n) + \log f(m_n) \\
&+ \sum_n \log p(m_n, u_n) \\
&- \int \lambda(t)\, \bar p(u_t)\, \mathrm{d}t \\
\bar p(u) &= \int p(m, u)\, f(m)\, \mathrm{d}m
\end{aligned}
$$ (xev-detection-eq-loglik)

Here $\bar p(u)$ is the share of all leaks that you see in this wind. **It sits in the second part, and that's where all the correction happens.** Leave it out, and you fit the plumes and not the leaks.

Try it. Here's an hour of leaks from the model we end up with:

::::{figure}
:label: fig-xev-detection-thinned

:::{anywidget} figures/detection.mjs
:css: figures/start.css

{
  "figure": "thinned",
  "alt": "Leaks of one hour of flight as dots, by their time and their size. The ones that are seen are filled, the others are hollow. At 2 metres a second most are filled. At 8 most of those below 200 kilograms an hour are hollow"
}
:::

Turn the wind up. The leaks stay the same, and the small ones go hollow.
::::

At 2 m/s most of them are seen. At 8 m/s only a good third, and the middle one of those looks much larger, though no leak has changed.

:::{prf:assumption} Seen or not is a coin for each leak
:label: xev-detection-a1
:enumerator: A1

The chance depends on the size and the wind only. Whether one leak is seen says nothing about the next one.
:::

(xev-detection-step-2)=
### Step 2: Let one look check the other

Take all pairs of looks at one source that are at most 36 minutes apart. There are 753 of them, with 9 minutes between the looks in the middle. In 227 both saw a plume, in 145 only one did, and in 381 neither. The last ones don't help: we can't tell whether there was a leak. The other 372 do.

::::{figure}
:label: fig-xev-detection-pairs

:::{anywidget} figures/detection.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "Bars for how often the other look saw the plume too. By size: 73 percent up to 100 kilograms an hour, 75 from 100 to 200, 79 from 200 to 500 and 87 above. By wind there's hardly a pattern: 80, 80, 75 and 80 percent"
}
:::

Take every plume in a pair whose rate was measured. How often did the other look see it too?
::::

A plume with less than 100 kg/h is seen again in 73 % of the cases, and one above 500 in 87 %. Small ones are missed more often, as we thought. But look how high the bars for the small ones are, and even the largest aren't always seen.

By wind there's hardly a pattern. That's a trap: a plume that was seen in strong wind is a large one already. So size and wind have to go into one model. For the chance we take a soft line that rises with the wind, below a ceiling $c$:

$$
\begin{aligned}
p(m, u) &= c\, \Phi(z) \\
z &= \frac{\log(m / h) - \gamma \log(u / u_0)}{b}
\end{aligned}
$$ (xev-detection-eq-line)

$h$ is the rate at which the chance is half of the ceiling, in a wind of $u_0 = 3$ m/s. With $\gamma = 1$ the line goes up in step with the wind, as we simply assumed in 19.2. Now it's fitted.

The sizes of the two looks are never quite the same, so they get a normal law of $\log m$ with a correlation $\rho$. And a pair is only in the data because at least one of the looks saw something. So its likelihood is divided by the chance of that:

$$
\frac{p(\text{what the two looks gave})}{1 - \Pr(\text{both miss it})}
$$ (xev-detection-eq-pair)

| | From the pairs | In 19.2, from the sizes |
|---|--:|--:|
| half of the best chance at, in 3 m/s ($h$) | **49 kg/h** (31 to 66) | 193 kg/h |
| the line goes with the wind to the power $\gamma$ | 1.4 (1.0 to 2.0) | 1, assumed |
| the largest leaks are seen in ($c$) | 87 % (81 to 94) | 100 %, assumed |

**The line was far too high, by a factor of three to four.** That's how far off you can be when you ask the sizes alone. The aircraft's own tests with gas released on purpose give 10 to 45 kg/h for the rate that's seen in 90 % of the cases [@cusworth2026; @ayasse2023]. The field is harder than a test, and the same authors reckon with 70 to 150 there.

::::{figure}
:label: fig-xev-detection-line-of-sight

:::{anywidget} figures/detection.mjs
:css: figures/start.css

{
  "figure": "line_of_sight",
  "alt": "The chance to see a leak against its rate. At 3 metres a second the curve from the pairs passes 50 percent near 55 kilograms an hour and levels off at 87 percent. The dashed curve of tutorial 19.2 passes 50 percent at 193"
}
:::

The chance to see a leak, in the wind that you choose.
::::

The pairs tell us one more thing for free. If you know one reading of a leak, you know the next one, minutes later, only to a factor of 2.3 (2.1 to 2.4). So a single rate of a single plume is a rough number.

:::{prf:assumption} The leak is still there nine minutes later
:label: xev-detection-a2
:enumerator: A2

If one look saw a plume, the source is on during the other look too, at a rate like the first one.
:::

(xev-detection-step-3)=
### Step 3: Fit the leaks behind the plumes

Now the line is known, with its uncertainty. The 1,222 plumes of 19.2 then give the law of all leaks. We never let the plumes change the line, since that's how 19.2 went wrong. And we only fit the sizes here, given that each plume was seen. The pace follows afterwards: divide the plumes by the share that's seen. The leaks have a median of 154 kg/h (133 to 175), and the aircraft sees this part of them:

| Wind | Share of the leaks seen | Share of their methane |
|---|--:|--:|
| 2 m/s | 78 % (73 to 82) | 85 % (80 to 89) |
| 4 m/s | 62 % (54 to 68) | 78 % (75 to 82) |
| 8 m/s | 36 % (26 to 49) | 61 % (51 to 71) |

In 19.2 the first row said 18 %, with a range from 8 to 33. The missed leaks are the small ones, so the methane suffers less than the count.

:::{dropdown} Code: a thinned process in pyrox-xtreme

Made leaks with rounded numbers, so it runs without the data. The line that hides them is known here, as if the pairs had already told us.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from jax.scipy.special import ndtr
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import constant_mark_distribution
from pyrox_xtreme.point_processes.distributions import ThinningProcess
from pyrox_xtreme.point_processes.operators import (
    HomogeneousPoissonProcess,
    MarkedTemporalPointProcess,
)

jax.config.update("jax_enable_x64", True)
hours, half, blur, ceiling = 20.0, jnp.log(140.0), 0.9, 0.9  # a line that we know


def chance(t, history, size=None):
    """How likely a leak of this size is seen."""
    return ceiling * ndtr((jnp.log(size) - half) / blur)


def record(pace, mu, sd):
    """Leaks with a pace and a lognormal law, of which only some are seen."""
    leaks = MarkedTemporalPointProcess(
        ground=HomogeneousPoissonProcess(pace, hours),
        mark_distribution_fn=constant_mark_distribution(dist.LogNormal(mu, sd)),
        history_at_each_event=False,
    )
    share = ceiling * ndtr((mu - half) / jnp.hypot(sd, blur))
    return ThinningProcess(
        leaks, chance, max_events=1200, mean_retention_fn=lambda t, history: share
    )


# 40 leaks an hour, round exp(5.05) = 156 kg/h, and we see about half of them
times, mask, sizes = record(40.0, 5.05, 1.0).sample(jax.random.key(0))
print(f"seen: {int(mask.sum()) / hours:.1f} an hour, the middle one {np.median(sizes[mask]):.0f} kg/h")


def model(data):
    pace = numpyro.sample("pace", dist.Gamma(1.0, 1 / 30))
    mu = numpyro.sample("mu", dist.Normal(5.0, 2.0))
    sd = numpyro.sample("sd", dist.LogNormal(0.0, 0.5))
    numpyro.sample("plumes", record(pace, mu, sd), obs=data)


chain = MCMC(NUTS(model), num_warmup=500, num_samples=1000, progress_bar=False)
chain.run(jax.random.key(1), (times, mask, sizes))
draws = chain.get_samples() | {"middle": jnp.exp(chain.get_samples()["mu"])}
for name in ("pace", "middle", "sd"):
    low, mid, high = np.quantile(draws[name], [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.1f} ({low:.1f} to {high:.1f})")
```
:::

`ThinningProcess` takes any point process and a function that says how likely an event is kept. With `mean_retention_fn` you hand it $\bar p$ in closed form. If you leave that out, it can't know how the chance averages over the sizes, so for a chance that depends on the size, always pass it. In the example you see about 18 plumes an hour with 271 kg/h in the middle, and the fit gets back to 37 leaks an hour (33 to 42) round 166 kg/h (142 to 190). The truth is 40 and 156.

Two more things about that function:

- **It also gets the time.** An instrument that warms up, or one that ages, is a chance like $0.9\,(1 - \mathrm{e}^{-t/w})$, and you can give $w$ a prior and learn it with the rest. That works because the *form* of the change is known. If the leaks change with time in the same way, the record can't tell the two apart.
- **It assumes that hidden events have no children.** If the leaks came from a [Hawkes process](#xev-hawkes), an event that you didn't see could still have set off one that you did. `sample` does that right. But `log_prob` only knows the events that were seen as parents, so there it's an approximation. For a Poisson process it's exact.

(xev-detection-test)=
## Does it hold?

### Would we notice if the line were wrong?

I made 100 records with a line that I know, with as many pairs in the same winds, and fitted each one. The middle of the fits is right for all seven numbers, and the 90 % ranges hold the truth in 83 to 93 % of the records. The power $\gamma$ does worst. So its range is a little too narrow.

### Back to the puzzle

In 19.2 three things didn't fit together. Let's see what hiding says about them now, if the leaks themselves never change:

::::{figure}
:label: fig-xev-detection-puzzle

:::{anywidget} figures/detection.mjs
:css: figures/start.css

{
  "figure": "puzzle",
  "alt": "Three comparisons of 8 metres a second with 2. The number of plumes falls to 0.51 in the record and to 0.46 by hiding. The middle size grows by 2.5 in the record and by 1.75 by hiding. The sum stays the same in the record, with a wide range, and falls to 0.72 by hiding"
}
:::

From 2 to 8 m/s: what the record says, and what hiding alone would give.
::::

| From 2 to 8 m/s | Record | Hiding, new line | Hiding, line of 19.2 |
|---|--:|--:|--:|
| fewer plumes, by a factor of | 2.0 (1.3 to 3.3) | **2.2** (1.6 to 3.0) | 5.1 (3.9 to 6.8) |
| the sum goes with the wind to the power | −0.01 (−0.44 to 0.31) | **−0.24** (−0.37 to −0.13) | −0.62 (−0.80 to −0.47) |
| the middle size goes with the power | 0.66 (0.56 to 0.76) | **0.40** (0.23 to 0.58) | 0.66, fitted |

**The number of plumes fits now, and the sum no longer contradicts it.** Most of the puzzle came from a line that was far too high. But the last row doesn't fit well. Hiding explains some 60 % of why plumes are larger in the wind, and the rest stays.

So let the sizes of the leaks go with the wind as well. The fit then gains 24 nats for one more number, and their middle goes with the wind to the power 0.44 (0.28 to 0.59). I don't think that leaks get larger when it blows. The rate is worked out from the wind, so each error in the wind is also in the rate, and 19.2 reckoned that errors of 30 % would give a power of 0.35. That's about what's left. It's still a guess: these data can't separate a wrong wind from a leak that really grows.

### What the pairs can't see

- **Leaks that no look ever sees.** A leak with 10 kg/h leaves no pair behind. The curve goes on below 30 kg/h because we gave it a shape, not because we have data there.
- **Leaks that stop within minutes.** They count as missed here. In [20.4](#xev-panel-filter) we find sources that are on for only a few hours at a time. Of spells that last 3 hours, 5 % end within 9 minutes, so the ceiling of 87 % is a bit too low because of it.
- **The edge of a picture.** A source at the edge of a strip may be only half in view. That's in the ceiling too.

(xev-detection-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-detection-a1), a coin for each leak | something else hides many at once, such as haze or a bright field | misses that come in groups | a level for each flight in the line |
| [A2](#xev-detection-a2), still there after minutes | the source switches fast | the other look misses more, the longer the gap | a source that switches, in [20.2](#xev-on-off) |
| the line has this shape | the instrument has a hard limit | plumes that end sharply at one size | another curve, or a test with gas released on purpose |

(xev-detection-which)=
## Which one to use

| You have | Use |
|---|---|
| only the events that were seen | nothing. Say what you can't know |
| two looks at the same thing | pairs, as here |
| a test with known sizes | the curve from the test, and check it on pairs from the field |
| a chance to be seen that you trust | `ThinningProcess` with $\bar p$ in closed form |

If you remember one thing: **the events that you saw can't tell you what you missed. A second look can.** It's the same with your satellite altimeter, your fire detections or your whales.

(xev-detection-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $m_n, t_n$ | the rate and the time of plume $n$ | $\mathbb{R}_{>0}$ | kg/h, h |
| $u, u_0$ | the wind, and 3 m/s | $\mathbb{R}_{>0}$ | m/s |
| $\lambda(t)$ | the pace of all leaks | $\mathbb{R}_{>0}$ | 1/h |
| $f(m)$ | the law of their sizes, a lognormal one | $\mathbb{R}_{\geq 0}$ | h/kg |
| $p(m, u)$ | the chance that a leak is seen | $[0, 1]$ | — |
| $\bar p(u)$ | the share of all leaks that's seen | $[0, 1]$ | — |
| $h, b, \gamma, c$ | where the chance is half of the ceiling, how soft the line is, how it goes with the wind, and its ceiling | $\mathbb{R}_{>0}$ | kg/h, —, —, — |
| $\rho$ | how alike two readings of one leak are, 0.65 (0.57 to 0.71) | $(-1, 1)$ | — |
| $\Phi$ | the cumulative law of a standard normal | $[0, 1]$ | — |

A look is a scene of the aircraft that covers the source, and its rate is the sum of the source's plumes in it. In 38 of the 372 pairs no plume has a rate, and there the size is summed over. The draws come from importance sampling round the best fit (they're worth 3,400 independent ones), with weak normal priors. The law of the leaks is fitted for each draw of the line.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-permian-looks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-permian-looks). The plumes and the looks are from Cusworth and others [@cusworth2026], [on Zenodo](https://doi.org/10.5281/zenodo.17862304) under CC BY 4.0.
