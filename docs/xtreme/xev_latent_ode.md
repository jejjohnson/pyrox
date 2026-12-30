---
title: "17.4 · A latent ODE intensity"
subtitle: "Extremes and events · latent intensities"
short_title: "17.4 A latent ODE intensity"
description: "What if a whole year is decided at its start, and the rest follows an equation that we don't know? We learn that equation from the events of many years. When there is one, the events so far tell you something about the rest of the year. On the wet days of Valencia we find no sign of one."
label: "xev-latent-ode"
date: "2026-12-30"
keywords: ["latent ODE", "neural ODE", "point process", "intensity", "encoder", "variational autoencoder", "numerical integration", "onset", "Valencia", "wet days"]
abbreviations:
  ODE: ordinary differential equation
  ELBO: evidence lower bound
---

+++ {"part": "abstract"}

In [17.1](#xev-cox-process), [17.2](#xev-markov-intensity) and [17.3](#xev-regimes) the hidden rate got new surprises all the time. Now we try the opposite. **All the luck is in the start of the year, and after that the rate follows an equation.** We don't know the equation, so a small network learns it from the events of many years. That's a *latent ODE*. On made years with an early or a late wet season it works well. With 50 events a year it finds 94 % of what there is to find beyond a season, and one number for each year finds 21 %. On the wet days of Valencia it finds nothing that a season doesn't, and that's an answer too.

+++

(xev-latent-ode-problem)=
## The problem

Think of a spring bloom in the ocean. The light comes back, the water gets its layers, and the algae grow. In some years this happens in March, and in others in May. But once it has started, you know more or less how it goes on. Or think of a monsoon, or of the melt on a glacier. **The years differ in when and how strongly it goes. They don't differ in how it works.**

Now you only see events: a day with a bloom in the satellite picture, a storm, a flood. A season with waves can't do the job, since it says the same for each year. A Gaussian process has the wrong kind of memory. It knows that tomorrow looks like today, but a late onset in June tells it nothing about October.

What we want is a model with one equation for all years, and a start for each of them.

### Running example: the wet days of Valencia, and made years

We take the 947 *wet days* of Valencia with 10 mm or more, from 1950 to 2024, as in 17.1 and 17.3. And since I don't expect much of them (rain in October doesn't care about a dry May, at least not a lot), we also make years where we know the truth: 40 to learn from and 35 to test on. Their wet season is around 17 October. It comes early or late by 25 days, and it's stronger or weaker by a factor of 1.5. These are one standard deviation.

Here's what we'll get at the end, for a made year that the model has never seen:

::::{figure}
:label: fig-xev-latent-ode-read

:::{anywidget} figures/latent_ode.mjs
:css: figures/start.css

{
  "figure": "read",
  "alt": "Events a day over a year. Grey bars are the events of each week. The orange curve with its band is what the model expects after reading the year up to a dashed line. In spring the band is wide around October. As the line moves into autumn the band narrows and moves towards the dashed true curve. In the third year it ends too high"
}
:::

Move the line to the right and watch the wet season find its place.
::::

(xev-latent-ode-idea)=
## The idea

**ELI5: the marble run.** All marbles roll down the same track. The only thing you choose is where you let one go. After that nobody touches it. If you've seen many marbles, you know the track, and you only need to see the first turns of a new one to say where it ends up.

The track is the equation. The place where you let it go is the start of the year. We never see the marble, we only hear it click now and then. The clicks are the events.

:::{prf:algorithm} Events from an equation with a hidden start
:label: xev-latent-ode-alg

**Input:** the events of many years.

1. Give each year a start, and let a network push it through the year ([Step 1](#xev-latent-ode-step-1)).
2. Add up all starts that could have made the events of a year ([Step 2](#xev-latent-ode-step-2)).
3. Fit the network to all years at once ([Step 3](#xev-latent-ode-step-3)).
4. For a new year, read the events so far, and let the starts that fit run to the end ([Step 4](#xev-latent-ode-step-4)).

**Output:** the equation, a start for each year, and forecasts of the rest of a year.
:::

(xev-latent-ode-model)=
## The model

(xev-latent-ode-step-1)=
### Step 1: A start and an equation

The state $\mathbf{z}$ has two numbers. Year $k$ starts somewhere, and then a network $f$ says how the state moves:

$$
\begin{aligned}
\mathbf{z}_k(0) &\sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \\
\frac{d\mathbf{z}_k}{dt} &= f(\mathbf{z}_k, t) \\
\log \lambda_k(t) &= \mu + \mathbf{x}(t)^\top \boldsymbol{\beta} + \mathbf{w}^\top \mathbf{z}_k(t)
\end{aligned}
$$ (xev-latent-ode-eq-model)

The first two terms of the rate are the season, three waves as always. The last one is what makes a year special. $f$ knows the time of the year, so it can do something in autumn that it doesn't do in spring. Try some starts, with the equation that we'll learn from the made years:

::::{figure}
:label: fig-xev-latent-ode-start

:::{anywidget} figures/latent_ode.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "Events a day over a year, for 81 starts of the same equation in thin green lines and one start in a thick orange one. Most curves are low until summer and have one peak between the middle of August and the start of December, and a few also rise early in the year. The start moves the peak and makes it higher or lower"
}
:::

Two numbers, and the whole year follows. Nobody told the network that one season can be early.
::::

Move the first slider to the right end and the second one to the left, and you get a burst in January. No made year has that. Only few of the 40 years start in a corner, so the network doesn't know what to do there.

:::{prf:assumption} Nothing new comes in
:label: xev-latent-ode-a1
:enumerator: A1

After its start, a year gets no more surprises. The events are a Poisson process with the rate that follows.
:::

This is a strong assumption, and it's the opposite of the one in 17.1. There, each day pushes the rate a bit, and what you learn is forgotten after some days. Here, what you learn in January is worth something in December.

(xev-latent-ode-step-2)=
### Step 2: Add up the starts

If you know the start, the events of a year have the usual probability of a Poisson process. But you don't, so all starts have to be added up:

$$
\begin{aligned}
p(\mathcal{D}_k) &= \int p(\mathcal{D}_k \mid \mathbf{z})\, \mathcal{N}(\mathbf{z}; \mathbf{0}, \mathbf{I})\, d\mathbf{z} \\
&\approx \sum_{j} \omega_j \, p(\mathcal{D}_k \mid \mathbf{z}_j)
\end{aligned}
$$ (xev-latent-ode-eq-sum)

Our start has only two numbers. So we can put an even grid of points on the plane, give each one the weight that the normal law gives it, and solve the equation from there. The nice part: **the starts are the same for all years, so they are solved once, and not 40 times.**

:::{aside}
The grid has to be fine enough. Many events make the law of a start narrow, and then it falls between the points. We fit with $21 \times 21$ points up to 3 standard deviations, and score with $81 \times 81$ up to 4.
:::

(xev-latent-ode-step-3)=
### Step 3: Fit it

What's left is to choose the weights of the network, with an ODE solver in between. Diffrax does the solving and gives us the gradients, and Adam does the rest. The weights have a standard normal prior, and we take the most likely ones. We start from several random networks and keep the one that says most about the years it was fitted to.

:::{dropdown} Code: learn an equation from the times of events

If you have exact times, `ipp_log_prob` is the likelihood. It takes any log-rate that you can call, and its integral. We make 60 years of storms whose season is early or late, hide the last 20, and learn the equation from the others. To keep it short, a second network takes the place of the season and $\mathbf{w}$, and we only train once.

```python
import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import optax
from pyrox_xtreme.point_processes.primitives import ipp_log_prob, ipp_sample_thinning

jax.config.update("jax_enable_x64", True)
YEARS, SEEN, GRID = 60, 40, jnp.linspace(0, 1, 65)

# made years: a storm season that is early or late, about 50 storms a year
late = 0.6 + 0.08 * jax.random.normal(jax.random.key(0), (YEARS,))
true = lambda t, at: jnp.log(5.0 + 190 * jnp.exp(-0.5 * ((t - at) / 0.1) ** 2))
sample = lambda key, at: ipp_sample_thinning(key, lambda t: true(t, at), 1.0, 200.0, 300)
times, mask, _ = jax.vmap(sample)(jax.random.split(jax.random.key(1), YEARS), late)

# the starts: an even grid on the plane, with the weights of a normal law
x = jnp.linspace(-3, 3, 13)
starts = jnp.stack(jnp.meshgrid(x, x), -1).reshape(-1, 2)
log_w = jax.nn.log_softmax(-0.5 * (starts**2).sum(1))


class Year(eqx.Module):
    field: eqx.nn.MLP  # dz/dt
    out: eqx.nn.MLP  # the time of the year and z to the log-rate

    def __init__(self, key):
        a, b = jax.random.split(key)
        self.field = eqx.nn.MLP(4, 2, 16, 2, jnp.tanh, key=a)
        self.out = eqx.nn.MLP(4, 1, 16, 1, jnp.tanh, key=b)

    def log_rate(self, start):
        clock = lambda t: jnp.array([jnp.cos(2 * jnp.pi * t), jnp.sin(2 * jnp.pi * t)])
        slope = lambda t, z, _: self.field(jnp.r_[z, clock(t)])
        z = diffrax.diffeqsolve(
            diffrax.ODETerm(slope), diffrax.Tsit5(), 0.0, 1.0, 1 / 24, start,
            saveat=diffrax.SaveAt(ts=GRID),
        ).ys
        return 4.0 + jax.vmap(lambda t, z: self.out(jnp.r_[z, clock(t)])[0])(GRID, z)


def log_years(year, times, mask):
    """The log-probability of each year: all starts, added up."""

    def given(curve):
        log_rate = lambda t: jnp.interp(t, GRID, curve)
        total = jnp.trapezoid(jnp.exp(curve), GRID)
        return ipp_log_prob(times, mask, log_rate, total)

    each = jax.vmap(given)(jax.vmap(year.log_rate)(starts))
    return jax.nn.logsumexp(each + log_w[:, None], 0)


params, still = eqx.partition(Year(jax.random.key(2)), eqx.is_inexact_array)
adam = optax.adam(optax.cosine_decay_schedule(0.01, 600))


def loss(params):
    size = sum((v**2).sum() for v in jax.tree.leaves(params))
    return size / 2 - log_years(eqx.combine(params, still), times[:SEEN], mask[:SEEN]).sum()


def update(state, _):
    slope = jax.grad(loss)(state[0])
    change, memory = adam.update(slope, state[1])
    return (optax.apply_updates(state[0], change), memory), None


fit = jax.jit(lambda p: jax.lax.scan(update, (p, adam.init(p)), None, 600)[0][0])
year = eqx.combine(fit(params), still)

# the hidden years, against one curve for all of them and against the truth
hidden = times[SEEN:], mask[SEEN:]
mean_curve = jnp.log(jnp.exp(jax.vmap(lambda at: true(GRID, at))(late[:SEEN])).mean(0))
one = ipp_log_prob(*hidden, lambda t: jnp.interp(t, GRID, mean_curve), jnp.trapezoid(jnp.exp(mean_curve), GRID))
best = [ipp_log_prob(t, m, lambda t: true(t, at), jnp.trapezoid(jnp.exp(true(GRID, at)), GRID)) for t, m, at in zip(*hidden, late[SEEN:])]
print(f"gain a year over one curve: latent ODE {(log_years(year, *hidden) - one).mean():.1f}, truth {(jnp.array(best) - one).mean():.1f}")
```
:::

(xev-latent-ode-step-4)=
### Step 4: Read a year

A new year comes, and we want its start. With the grid that's one line. Each start gets a weight, for how well it explains the events so far:

$$
q_j \propto \omega_j \, p(\mathcal{D}_{\leq t} \mid \mathbf{z}_j)
$$ (xev-latent-ode-eq-read)

Then all curves run to the end of the year, with these weights. That's the [first figure](#fig-xev-latent-ode-read). In spring there are few events, so the band stays wide. In September the model hears many clicks, or it hears that they don't come. **No events is news too.**

(xev-latent-ode-reader)=
### When a grid isn't possible

With two numbers a grid works. With ten it doesn't, and most latent ODEs that you find have more than two. The usual way out is a second network, the *encoder* [@rubanova2019]. It reads the events and says where the start was, as a Gaussian. Reading is a problem of its own, since the events come at odd times. One nice way: don't give it the events, give it their count so far. $N(t)$ is a curve that you can ask at any time, and so the encoder can be an ODE as well, which reads that curve on its way. That's in the spirit of [@kidger2020]:

$$
\begin{aligned}
\frac{d\mathbf{h}}{dt} &= g(\mathbf{h}, N(t), t) \\
(\mathbf{m}, \log \mathbf{s}) &= \text{a linear map of } \mathbf{h}(T)
\end{aligned}
$$ (xev-latent-ode-eq-encoder)

Usually both networks are trained together, on a lower bound of the likelihood (the ELBO). That's a variational autoencoder.

What does a Gaussian from an encoder cost? Here we can check, since we have the grid. We do it a bit differently: we keep our equation as it is, let it make years, and teach the encoder to find their starts. Then we compare the bound that it gives with the sum over all starts, on the hidden years:

| A Gaussian for the start | Mean loss | Median | Worst year |
|---|--:|--:|--:|
| with the grid's mean and spread | 0.6 | 0.1 | 10 |
| from the encoder | 2.5 | 0.8 | 42 |

These are nats a year. **In most years both are close to the grid, and in a few they aren't.** There, a Gaussian with one spread for each number misses starts that fit the events. And the encoder may not have practised enough on such years, but I haven't tested that.

:::{warning}
Two things go wrong often when you train both at once. The encoder can give up early and always answer "a normal start". Then the equation learns one curve for all years. People raise the weight of the prior term slowly to avoid it. And a loss that goes down doesn't tell you how large the gap is.
:::

(xev-latent-ode-test)=
## Does it hold?

### On made years

We compare three rates on the 35 hidden made years, with 12, 25 or 50 events in a usual year. The first is a season that's the same each year. The second gives each year one more number, how wet it is. The third is the latent ODE. Then come two limits. *How the years are made* is somebody who knows the true recipe, but has to find out how late and how wet each year is, from its events. On average over many years, no model can do better. *The truth* also knows how late and how wet each year is. In nats over a constant rate:

| Rate | 12 events | 25 events | 50 events |
|---|--:|--:|--:|
| season | 179 | 423 | 872 |
| season, and one number a year | 193 | 470 | 960 |
| **latent ODE** | **239** | **604** | **1,271** |
| how the years are made | 254 | 648 | 1,297 |
| the truth | 313 | 723 | 1,393 |
| found of what can be found | 79 % | 80 % | 94 % |

The last row is for the latent ODE: its lead over the season, over the lead of the one who knows the recipe. For one number a year that's 18, 21 and 21 %.

**The equation finds most of the plan, without being told that a season can be late.** One number for the whole year is of little help, since a late season isn't a wet one. And look at the two limits. With 12 events the one who knows the recipe misses 44 % of the truth's lead over the season, and with 50 only 18 %. With few events you can't hear well when the season starts, even if you know the recipe.

(xev-latent-ode-valencia)=
### On Valencia

Now the real ones. We fit 1950 to 1989 and score 1990 to 2024:

| Rate | Gain, nats |
|---|--:|
| season | 42.2 |
| season, and one number a year | 38.8 |
| **latent ODE** | **40.2** |
| hidden curve, [17.1](#xev-cox-process) | 151 |

**It doesn't help.** All three networks that we tried gave 40.2. And the hidden curve of 17.1, which forgets within days, is far ahead. So the wet days of Valencia cluster within a week, and not within a year. Is there really no plan, or can't we see it? The made years with 12 events had just as few, and there the equation found its plan. But their season is much sharper than the one of Valencia, and in a broad season a shift of 25 days is hard to see. So a plan as strong as the made one, with the shift and the factor of 1.5, is unlikely here. **A weaker one could still hide, and so could a shift alone.**

I like this result. A latent ODE is a flexible thing, and it still didn't invent a pattern that wasn't there. It gives you a clean question, "is this year decided early?", and for this rain I see no sign of it.

(xev-latent-ode-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-latent-ode-a1), nothing new comes in | weather pushes the rate all the time | no gain over a season | a curve with new surprises, [17.1](#xev-cox-process), or an SDE |
| the years share an equation | the climate changes | later years fit worse than early ones | the year as an input of $f$ |
| the seen years cover the starts | there are few years | curves that no year has, like the burst in January. And the forecast before the first event is off: our model expects 67 events in a year, and 54 would be right. The 40 seen years had 60, so part of that is their luck | more years, or a simpler $f$ |
| two numbers are enough | years differ in more ways | the fits of different runs disagree | more numbers, and an encoder |
| events don't push others | one event brings the next | bursts that no curve follows | [Hawkes](#xev-hawkes), or [17.5](#xev-history) |

One more warning. A network will always give you an equation. If you want to know what the hidden state *is*, it won't tell you. Turn $\mathbf{z}$ around, and turn $f$ and $\mathbf{w}$ with it, and you get the same rates.

(xev-latent-ode-which)=
## Which one to use

| You have | Use |
|---|---|
| many years (or sites, or storms) that work the same way, with many events each | a latent ODE |
| one long record | [17.1](#xev-cox-process) or [17.2](#xev-markov-intensity) |
| years that differ only in how much | one number for each year |
| an equation that you know | put it in place of $f$, and learn only its numbers |
| a state with two or three numbers | the grid |
| a state with more | an encoder, and check its gap |

If you remember one thing: **a latent ODE is for many short stories with the same plot. If yours is one long story, or each one goes its own way, use something else.**

All pages of this chapter so far had a rate that lives on its own, and the events only show it to us. For earthquakes that's wrong, since a quake makes the next ones. Could a network learn that directly from the list of events? That's [17.5](#xev-history).

(xev-latent-ode-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{z}_k(t)$ | the hidden state of year $k$ | $\mathbb{R}^2$ | — |
| $f$ | the network that moves it | $\mathbb{R}^2 \times [0, 1] \to \mathbb{R}^2$ | 1/year |
| $\lambda_k(t)$ | the rate of the events | $\mathbb{R}_{>0}$ | 1/day |
| $\mu$ | the log-rate of a usual day | $\mathbb{R}$ | — |
| $\mathbf{x}(t)$, $\boldsymbol{\beta}$ | the waves of the season and their coefficients | $\mathbb{R}^6$ | — |
| $\mathbf{w}$ | what the state does to the log-rate | $\mathbb{R}^2$ | — |
| $\mathcal{D}_k$, $\mathcal{D}_{\leq t}$ | the events of a year, and those until $t$ | — | — |
| $\mathbf{z}_j$, $\omega_j$ | the points of the grid and their weights | $\mathbb{R}^2$, $\mathbb{R}_{>0}$ | — |
| $q_j$ | the weight of start $j$ after reading | $[0, 1]$ | — |
| $N(t)$ | the count of events so far, over that of a usual year | $\mathbb{R}_{\geq 0}$ | — |
| $g$, $\mathbf{h}(t)$ | the encoder and its state | $\mathbb{R}^{12}$ | — |
| $\mathbf{m}$, $\mathbf{s}$ | the Gaussian for the start: mean and standard deviations | $\mathbb{R}^2$ | — |

$f$ has two layers of 16 numbers with a tanh, and it gets the time as a cosine and a sine of the year. The solver is Tsit5 with 24 steps a year. The rate of a day is the one at noon. For Valencia we only know wet or dry, so a wet day has the probability $1 - e^{-\lambda}$, as in [17.1](#xev-cox-process). We leave out 29 February.
:::

The fits and the drawing code are in GeoBench, in [`reports/xev-valencia-hidden-rate/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-hidden-rate). An older notebook builds the encoder step by step, on made sequences: [a latent ODE intensity](notebooks/latent_ode_ipp.ipynb).
