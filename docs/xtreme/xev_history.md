---
title: "17.5 · An intensity read from the history"
subtitle: "Extremes and events · latent intensities"
short_title: "17.5 Read from the history"
description: "Can a neural network learn how earthquakes bring earthquakes, only from the list of times and magnitudes? We let one read the quakes of Central Italy, and put it next to a power law with five numbers. Then we find out how many quakes a network needs, and what to do when you don't have them."
label: "xev-history"
date: "2026-12-30"
keywords: ["neural point process", "recurrent neural network", "GRU", "conditional intensity", "history", "Hawkes process", "ETAS", "aftershocks", "simulation-based training", "Central Italy", "pyrox-xtreme"]
abbreviations:
  GRU: gated recurrent unit
  ETAS: epidemic-type aftershock sequence
---

+++ {"part": "abstract"}

On the other pages of this chapter the rate lives on its own, and the events only show it to us. Here the events *make* the rate, as in [chapter 16](#xev-hawkes). But now we don't write down how. A recurrent network reads the list of quakes, one after the other, and says what the rate is. That's a *neural point process*. On ten hidden months of quakes in Central Italy it loses badly against a power law with five numbers: two months with 202 quakes are far too few to learn from. On made quakes we see that it needs more than a thousand to get where the power law starts. But there's a way out. **Let it read made quakes first, as many as you like. Then it does nearly as well as the power law on the real ones.**

+++

(xev-history-problem)=
## The problem

A Hawkes process says: each event lifts the rate, the lifts add up, and all of them fade in the same way. For earthquakes that's a good story, and people have worked on it for a century. But what about bursts of ocean eddies, landslides, or fires? Maybe two events together do more than the sum. Maybe a large one uses up what was there, and it gets quiet afterwards. Then the formula is wrong, and you don't know the right one.

Machine learning has an answer to "I don't know the formula". You take a network that can become nearly any function, and let the data decide. For sequences that's a recurrent network. It keeps a list of numbers as its memory, and at each event it updates them. **But how many events does it take until the network knows what a seismologist knows?**

### Running example: the quakes of Central Italy

The same year as in [chapter 16](#xev-hawkes): 1,038 quakes of magnitude 3 or more, from 15 August 2016 on. The first 62 days, with 202 quakes and the shock of Amatrice, are there to learn from. The other 304 days are hidden, with the large shocks of 26 and 30 October. Now we also use the magnitudes. Here's what comes out for those days:

::::{figure}
:label: fig-xev-history-days

:::{anywidget} figures/history.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "Quakes from 24 October to 5 November on top, with bursts after 26 and 30 October. Below, on a log scale, the rate from the power law jumps to more than a hundred a day at both and falls slowly. The network that read 202 quakes jumps too, but less, and after 1 November it's typically about seventeen times below the power law. The network that was taught on made quakes mostly stays within a factor of two of the power law"
}
:::

Shocks that none of them has seen. For Italy you see the middle one of five networks, and for the made quakes the first of three. Choose the network that was taught on made quakes, and see how the picture changes.
::::

(xev-history-idea)=
## The idea

**ELI5: a new nurse.** An old nurse on the ward has a rule: "after a bad hour there's another one, and then it slowly gets quiet". A new one doesn't know the rule. They only have the log book. They read it line by line, keep some notes in their head, and after each line they guess when the next alarm comes. With a few pages they'll learn strange things, like "it's always bad on Tuesdays". With a shelf full of books they'll find the rule by themselves, and maybe something that the old nurse has missed.

The notes are the state of the network. The log book is the catalogue. And there's a shortcut: the old nurse can invent log books that follow the rule, and the new one can read these first.

:::{prf:algorithm} A rate that a network reads
:label: xev-history-alg

**Input:** the times and the magnitudes of the quakes.

1. At each quake, update the state ([Step 1](#xev-history-step-1)).
2. Between two quakes, turn the state and the time since the last one into a rate ([Step 1](#xev-history-step-1)).
3. Integrate the rate over each gap, and add up the likelihood ([Step 2](#xev-history-step-2)).
4. Follow the gradient through all of it ([Step 3](#xev-history-step-3)).

**Output:** a rate for any time, given what came before.
:::

(xev-history-model)=
## The model

(xev-history-step-1)=
### Step 1: Read, and say a rate

The state after quake $i$ is $\mathbf{h}_i$, 16 numbers. A GRU cell makes it from the state before, the gap to the last quake and the magnitude. Then a small network says the rate, $\tau$ days after the quake:

$$
\begin{aligned}
\mathbf{h}_i &= \mathrm{GRU}(\mathbf{h}_{i-1}, \ell(\Delta_i), m_i - 3) \\
\lambda(t_i + \tau) &= \frac{\exp f(\mathbf{h}_i, \ell(\tau))}{\tau + 0.01}
\end{aligned}
$$ (xev-history-eq-net)

$\ell$ puts times on a log scale, from seconds to months, so that the network sees numbers of order one. And we divide by $\tau$. We know that rates after a quake fall about like one over the time, so the network only has to learn what's different from that. **This isn't pure "let the data decide" any more. A bit of physics in the right place saves a lot of data.**

:::{prf:assumption} The state knows enough
:label: xev-history-a1
:enumerator: A1

All that matters from the past fits into 16 numbers, and they can be updated quake by quake.
:::

Now look at the power law of [16.2](#xev-kernels) in the same way. As [16.2](#xev-kernels) said, you can get close to it with a sum of exponentials. We take 66. Each of them only needs one number, which fades in between and jumps up at a quake:

$$
\begin{aligned}
s_{ik} &= e^{-r_k \Delta_i} s_{i-1,k} + e^{\alpha (m_i - 3)} \\
\lambda(t_i + \tau) &= \mu + n \sum_k w_k \, e^{-r_k \tau} s_{ik}
\end{aligned}
$$ (xev-history-eq-power)

That's also a state that reads the history. It's a recurrent network with 66 numbers of memory and only five to learn: $\mu$, $n$, two for the weights $w_k$, and $\alpha$, which says how many more children a large quake has. With the magnitudes in, seismologists call this model ETAS. **So we don't compare a model with a network. We compare two readers, and one of them has been to school.**

And you can have both. Take the power law and multiply it with the network, as $\lambda_\text{power} \cdot \exp f$. At the start of the training $f$ is zero.

(xev-history-step-2)=
### Step 2: The likelihood

It's the one of [16.1](#xev-hawkes). Each quake counts with the logarithm of its rate, and then you pay for the whole rate:

$$
\begin{aligned}
\log p &= \sum_i \log \lambda(t_i) \\
&\quad - \sum_i \int_0^{\Delta_{i+1}} \lambda(t_i + \tau)\, d\tau
\end{aligned}
$$ (xev-history-eq-loglik)

A network has no closed integral. So each gap gets 16 points. But where? The rate falls within minutes, and some gaps last for days. Points that are even in time would all miss the start. **We place them on a log scale, in $\ell(\tau)$.** This is easy to get wrong, and you won't see an error message. The network finds out that nobody looks at the first minutes, puts a spike there, and gets a wonderful likelihood that isn't true.

:::{dropdown} Code: a network that reads quakes

`history_intensity_log_prob` from pyrox-xtreme needs three things: a first state, how to update it at an event, and the rate for a state. The integral over a gap is yours if you want it. Here the network learns from a made catalogue, where we know the truth.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from pyrox_xtreme.point_processes.operators import HistoryIntensityProcess

jax.config.update("jax_enable_x64", True)


def catalogue(rng, days):
    """Made quakes: 0.5 a day by themselves, and each brings others, with a power law for the delay."""
    born = rng.uniform(0, days, rng.poisson(0.5 * days))
    now, families = (born, rng.exponential(0.434, len(born))), []
    while len(now[0]):
        families.append(now)
        many = rng.poisson(0.45 * np.exp(now[1]))  # the magnitude above 3
        delay = 0.005 * (rng.random(many.sum()) ** (-1 / 0.3) - 1)
        born = np.repeat(now[0], many) + delay
        born = born[born < days]
        now = born, rng.exponential(0.434, len(born))
    times, sizes = (np.concatenate(v) for v in zip(*families))
    order = np.argsort(times)
    return jnp.array(times[order]), jnp.array(sizes[order])


short = 1e-4  # days: from here on, times are read on a log scale
scale = lambda gap: jnp.log(gap / short + 1) / 7 - 1
x, w = np.polynomial.legendre.leggauss(16)


def reader(net, days):
    """The network as a point process."""
    cell, out = net

    def rate(h, since):
        said = jax.vmap(lambda u: out(jnp.append(h, u))[0])(scale(since))
        return jnp.exp(said) / (since + 0.01)

    def integral(h, since):  # 16 points for each gap, on a log scale of the time
        end = jnp.log1p(since / short)[:, None]
        u = 0.5 * end * (x + 1)
        values = rate(h, (short * jnp.expm1(u)).ravel()).reshape(u.shape)
        return (0.5 * end * w * values * short * jnp.exp(u)).sum(1)

    return HistoryIntensityProcess(
        init_state=jnp.zeros(16),
        update=lambda h, gap, size: cell(jnp.array([scale(gap), size]), h),
        state_intensity=rate,
        observation_window=days,
        state_integral=integral,
    )


rng, days = np.random.default_rng(0), 1500.0
(times, sizes), (new_times, new_sizes) = catalogue(rng, days), catalogue(rng, days)
seen, new = jnp.ones(len(times), bool), jnp.ones(len(new_times), bool)
a, b = jax.random.split(jax.random.key(0))
net = eqx.nn.GRUCell(2, 16, key=a), eqx.nn.MLP(17, 1, 16, 1, jnp.tanh, key=b)
params, still = eqx.partition(net, eqx.is_inexact_array)
adam = optax.chain(optax.clip_by_global_norm(100.0), optax.adam(optax.cosine_decay_schedule(0.01, 400)))


def loss(params):
    size = sum((v**2).sum() for v in jax.tree.leaves(params))
    return size / 2 - reader(eqx.combine(params, still), days).log_prob(times, seen, sizes)


def update(state, _):
    change, memory = adam.update(jax.grad(loss)(state[0]), state[1])
    return (optax.apply_updates(state[0], change), memory), None


fit = jax.jit(lambda p: jax.lax.scan(update, (p, adam.init(p)), None, 400)[0][0])
process = reader(eqx.combine(fit(params), still), days)

flat = len(times) / days
gain = process.log_prob(new_times, new, new_sizes) - (len(new_times) * np.log(flat) - flat * days)
print(f"read {len(times)} quakes; on {len(new_times)} new ones {gain / len(new_times):.2f} nats a quake over a constant rate")
one = jnp.array([3.0]), jnp.ones(1, bool)  # a single quake, after three quiet days
for size in (3, 5):
    rate = process.intensity(3 + jnp.array([0.01, 0.1, 1.0]), *one, jnp.array([size - 3.0]))
    print(f"quakes a day 14 minutes, 2.4 hours and a day after a magnitude {size}:", np.round(rate, 1))
```
:::

(xev-history-step-3)=
### Step 3: Train it

Adam goes through the whole catalogue 800 times. The weights have a standard normal prior. There's nothing special about it, except one thing: you have only one catalogue, so there's no batch of independent examples. The 202 quakes are one long sentence.

We also try *early stopping*. Fit the first 50 days, look at how well each update does on the next 12, and keep the best one. That isn't much to look at: these 12 days have only 13 quakes.

(xev-history-test)=
## Does it hold?

### On the hidden ten months

All readers learn from the first 62 days and are scored on the 836 quakes of the hidden ones. In nats a quake over a constant rate:

| Reader | Gain, runs in order |
|---|---|
| power law, before any fit | 2.47 |
| power law | 2.48 |
| **power law, magnitudes** | **2.54** |
| network, before any fit | 1.37, 1.49, 1.63 |
| network | 0.23, 0.67, 0.80, 0.84, 0.85 |
| network, magnitudes | −7.18, −3.90, −0.33, −0.14, 0.38 |
| the same, stopped early | −1.83, −1.30, 0.82, 1.17, 1.30 |
| power law times network | −2.89, 1.21, 1.34, 1.53, 1.62 |
| the same, stopped early | 1.87, 2.06, 2.10, 2.22, 2.26 |

**The network is far behind, and it depends on luck.** The runs only differ in the weights they start from. Some of them are worse than a constant rate. The magnitudes help the power law a little, and they hurt the network, since that's one more thing to misunderstand.

Look at the two rows *before any fit*. A network with random weights already gains about 1.5, and that comes from the one thing we built in: the rate falls like one over the time. **Then it reads 202 quakes, and gets worse.** The power law with typical numbers gains 2.47, and our 202 quakes add only a little to that. To be fair, I chose these numbers after chapter 16, so I had seen these quakes. Still, most of what these two know, they knew before the training.

Even the power law gets worse when you multiply it with a network. It was nearly right at the start of the training, and then it learned the accidents of 202 quakes on top.

You could say that we didn't try hard enough, and you'd be right to some degree. A smaller network, stronger priors, or more physics would close part of the gap. But with 836 hidden quakes I can't try a hundred settings and pick the best without fooling myself.

### How many quakes does it need?

Let's go where we know the truth. We make catalogues with the power law, with magnitudes, and let each reader learn from one of them. Then we score them on another made catalogue with 1,644 quakes. What do they lose against the numbers that made it? All networks are stopped early here, with the last fifth of the days, and we train three for each size.

::::{figure}
:label: fig-xev-history-learn

:::{anywidget} figures/history.mjs
:css: figures/start.css

{
  "figure": "learn",
  "alt": "Loss against the truth, in nats a quake, for readers that have read 205, 972, 5,360 and 19,199 made quakes, on log scales. The power law starts at 0.05 and falls below 0.001. The network starts at 0.18 and falls slowly to 0.02. The power law times a network starts at 0.07 and falls below 0.001 too"
}
:::

Both axes are logarithmic. Small points are single networks, and the lines go through the middle ones. Touch a size.
::::

| Quakes read | Power law | Times network | Network |
|--:|--:|--:|--:|
| none | 0.056 | 0.056 | 0.86 |
| 205 | 0.049 | 0.072 | 0.18 |
| 972 | 0.003 | 0.022 | 0.075 |
| 5,360 | 0.000 | 0.001 | 0.029 |
| 19,199 | 0.000 | 0.000 | 0.017 |

For scale, a constant rate loses 1.01 here. **The network needs somewhere between 1,000 and 5,000 quakes to get where the power law is before it has read any.** And it never quite catches up. From 5,000 to 19,000 quakes its loss falls by less than half. The power law times a network has no such problem: it's a bit worse than the power law alone when there are few quakes, and with 5,000 it doesn't matter any more.

That's unfair, of course. The catalogues were made with a power law, so that one knows the form already and only has to find five numbers. But it's also the point: knowing the form is worth thousands of quakes.

Why were 202 quakes so bad in Italy, when 205 are not that bad here? I think it's because the made quakes to come look like the ones before. In Italy they don't: after two months that end quietly, large shocks arrive. But that's not all of it. [Below](#xev-history-taught), networks that read the 205 made quakes gain 1.5 to 1.9 on the same months of Italy. So the first two months of Italy also seem to be a poor school, and only 13 of their quakes are left for the early stopping. I haven't tested which one matters most.

### What does it learn?

A network is a black box, but you can ask it questions. Here's one: a single quake, after three quiet days. What's the rate afterwards?

::::{figure}
:label: fig-xev-history-after

:::{anywidget} figures/history.mjs
:css: figures/start.css

{
  "figure": "after",
  "alt": "Quakes a day against the time after one quake of magnitude 3, 4, 5 or 6, on log scales. The dashed true rates are flat for some minutes and then fall, for a small quake to the background within a day and for a large one within weeks. The network that read 205 quakes says nearly the same after all magnitudes at first. The one that read 19,199 starts too low, falls more slowly than the truth, and is about three times too high after a day"
}
:::

Dashed: the truth. Solid: the first of the three networks. Choose how many quakes the network has read.
::::

After 205 quakes the network has learned that a quake brings others. It hardly knows that size matters: one minute after a magnitude 6 it says 50 quakes a day, and about 460 would be right. After 19,199 it knows. The rates start in the right order, but they fall too slowly. In the first minutes they're too low, and one day after the quake they're about three times too high.

For large quakes that's a hard question, since they rarely come after quiet days, and a network is good where it has seen data. But small quakes after quiet days are common, and there it's off too. **So a network can forecast well on average, and still be wrong about something simple.**

(xev-history-taught)=
### Learn from made quakes, then read real ones

Now the shortcut. The power law is a machine that makes catalogues. We know its form, and rough numbers for it: how often quakes come, that each magnitude is ten times rarer, that a quake has somewhat less than one child. To be honest, I chose these numbers after [chapter 16](#xev-hawkes), so I knew what quakes in Italy look like. But nothing was fitted to them here. A network that has learned from them goes to the hidden ten months:

| Reader, taught on made quakes | Gain on Italy |
|---|---|
| network, 205 made quakes | 1.47, 1.81, 1.87 |
| network, 972 | 2.00, 2.16, 2.25 |
| network, 5,360 | 2.30, 2.34, 2.35 |
| **network, 19,199** | **2.28, 2.32, 2.37** |
| and then on the 202 real ones | 1.92, 2.24, 2.38 |
| power law, 19,199 | 2.54 |

**The best network that learned from Italy alone gained 1.3. Now all three get 2.3, and they agree.** People in remote sensing do this all the time: you train a retrieval on spectra from a radiative transfer model, and then you use it on the satellite.

Two more things in this table. When these networks then go through the 202 real quakes too, slowly and 200 times, one gets a little better, one a little worse and one a lot worse. So a few real quakes on top aren't a sure win. And the last row says that the made numbers are already as good for Italy as the ones fitted to it. The network has learned everything from the power law, so don't expect it to beat the power law here. For that it would need real catalogues, and many of them. Work on neural forecasts of quakes does use catalogues that are much larger than ours [@dascher2023].

(xev-history-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-history-a1), a small state | hundreds of quakes in a day all matter | the rate forgets a large shock after a burst of small ones | a sum over the past as in ETAS, or attention |
| the future is like the past | the next shock is larger than all before | rates that were never trained | a formula, or made catalogues with large quakes |
| the catalogue is complete | small quakes are lost after a large one | the network learns that large quakes are quiet at first | a higher smallest magnitude, for some hours |
| the points of the integral are fine enough | the rate has a spike | a likelihood that's too good | more points, and compare |

(xev-history-which)=
## Which one to use

| You have | Use |
|---|---|
| a formula that people trust | the formula |
| a formula, doubts, and some thousand events | the formula times a network, and look at what the network changes |
| a formula, and few events | the formula. Or teach a network with made events, if you need it for something else |
| no formula, and thousands of events | a network |
| no formula, and few events | the kernel without a formula of [16.2](#xev-kernels) |

If you remember one thing: **a network can learn what a formula knows, but it pays in data. If you have the formula, make the data yourself.**

That's the end of the chapter. We hid the rate behind a curve, a filter, a switch and an equation, and at last we let a network read it from the events. The hidden curve and the switch did about equally well on the rain of Valencia, the equation found nothing there, and on the quakes the network lost to five numbers. The model that fits the question is worth more than the one with the most freedom.

(xev-history-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_i$, $m_i$ | the time and the magnitude of quake $i$ | $\mathbb{R}$ | days, — |
| $\Delta_i$ | the gap before quake $i$ | $\mathbb{R}_{\geq 0}$ | days |
| $\tau$ | the time since the last quake | $\mathbb{R}_{\geq 0}$ | days |
| $\mathbf{h}_i$ | the state of the network after quake $i$ | $\mathbb{R}^{16}$ | — |
| $\ell(\tau)$ | $\log(\tau / c + 1) / 7 - 1$, with $c$ = 9 seconds | $\mathbb{R}$ | — |
| $f$ | the network that says the rate, one layer of 16 | $\mathbb{R}^{17} \to \mathbb{R}$ | — |
| $\lambda(t)$ | the rate, given all quakes before $t$ | $\mathbb{R}_{>0}$ | 1/day |
| $s_{ik}$, $r_k$, $w_k$ | the sums of the power law, their rates and weights | $\mathbb{R}^{66}$ | —, 1/day, 1/day |
| $\mu$ | the background | $\mathbb{R}_{>0}$ | 1/day |
| $n$, $\alpha$ | children of a quake of magnitude 3, and how that grows with the magnitude | $\mathbb{R}_{>0}$, $\mathbb{R}$ | — |

The numbers of the power law have wide normal priors, on their logarithms, and for $\alpha$ on the number itself. The made catalogues have 0.5 quakes a day in the background, and 0.45 children for a quake of magnitude 3 with $\alpha = 1$. A quake that's one magnitude larger is ten times rarer. That gives 0.8 children for a quake on average. The network and the catalogues know nothing about where a quake was.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-central-italy-history/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-central-italy-history). The data is the catalogue of Tan and others ([Zenodo](https://zenodo.org/records/4736089), CC BY 4.0). Networks like this one started with [@du2016], and [@dascher2023] train them on much larger catalogues of quakes.
