---
title: "11.1 · A trend from a neural ODE"
subtitle: "Extremes and events · ODE-driven extremes"
short_title: "11.1 A neural ODE"
description: "We don't draw the curve of the location, we learn how fast it moves: a small network gives the slope, and an ODE solver follows it through the hottest days of Madrid. The network finds something very close to a line. We look at what it may look at, why one that only sees its own state can never turn round, and what happens if you train it without a prior: it calls years impossible that then came."
label: "xev-neural-ode"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "neural ODE", "ordinary differential equation", "trend", "vector field", "phase portrait", "diffrax", "adjoint", "Adam", "overfitting", "prior on functions", "NumPyro", "NUTS", "Madrid", "E-OBS", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  ODE: ordinary differential equation
  GP: Gaussian process
  NUTS: no-U-turn sampler
  E-OBS: daily maps of Europe, made from the readings of weather stations
---

+++ {"part": "abstract"}

In chapter 8 we drew curves through the hottest days of the year. Here we don't draw the curve. We say how fast it moves, with a small neural network, and an ODE solver does the rest. For Madrid the network finds something very close to a line: 0.53 °C (0.42 to 0.64) in ten years, and no clear sign that the warming got faster. That's good news and a warning. The network has 34 numbers for 76 years, so what keeps it calm is the prior, not the data. Trained without one, as one usually trains a network, it fits the years until 2000 better and then calls years impossible that came. We also see why a network that only looks at its own state can never turn round, and when all of this is worth the trouble.

+++

(xev-neural-ode-problem)=
## The problem

In [chapter 8](#xev-linear-trend) the location of the GEV was a function of the year: a line, a curve of bumps, a GP. In [10.1](#xev-random-walk) it walked at random. None of them says *why* it moves.

An ocean model works the other way round. Nobody writes down the temperature of 2025. You write down the tendency, so what warms the water and what cools it *now*, and you step forward. The curve is what comes out.

Often you know a part of the tendency and not the rest. Then you can put a small network where your knowledge ends, and learn it from data, like a learned parameterisation in a climate model. That's a **neural ODE** [@chen2018neural].

**What if the whole tendency is a network, and all it gets to see is one maximum per year?**

### Running example: The hottest day of the year in Madrid

The same 76 maxima as in [7.1](#xev-warming) and [8.4](#xev-all-moving): the cell of Madrid in the E-OBS maps, from 1950 to 2025 [@cornes2018].

::::{figure}
:label: fig-xev-neural-ode-record

:::{anywidget} figures/neural_ode.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "The highest temperature of every day in Madrid from 1950 to 2025 in grey, with the hottest day of each year in black. A band runs through the black dots and rises steadily from 36.3 degrees in 1950 to 40.2 in 2025"
}
:::

Every day, the hottest day of each year, and the location that this page is about.
::::

(xev-neural-ode-idea)=
## The idea

**ELI5: a cork in a river.** You drop a cork into a river. You don't know its path, but at every place the water moves in some direction, and the cork goes along. If you know the direction of the water everywhere, you know the path of every cork, wherever you drop it. Now turn it round. You've seen one cork go by, and you ask how the water moves. Where the cork has been, you know quite well. Everywhere else, you guess.

The cork is the *location*, the water is the *network*.

:::{prf:algorithm} A GEV whose location follows a neural ODE
:label: xev-neural-ode-alg

**Input:** yearly maxima.

1. Let a small network say how fast the location moves ([Step 1](#xev-neural-ode-step-1)).
2. Decide what the network may look at ([Step 2](#xev-neural-ode-step-2)).
3. Put a prior on its weights ([Step 3](#xev-neural-ode-step-3)).
4. Solve the ODE, compare with the maxima, and learn everything together ([Step 4](#xev-neural-ode-step-4)).

**Output:** a location for each year with a range, and a slope at every place.
:::

(xev-neural-ode-model)=
## The model, piece by piece

(xev-neural-ode-step-1)=
### Step 1: A network for the slope

:::{prf:assumption} The location solves an ODE
:label: xev-neural-ode-a1
:enumerator: A1

$$
\begin{aligned}
\frac{\mathrm{d} z}{\mathrm{d} u} &= f_{\theta}(z, u) \\
\mu(t) &= 37.5\ °\text{C} + 2\ °\text{C} \cdot z(u_t)
\end{aligned}
$$

$z$ is the location in handy units, and $u$ the time, from −1 in 1950 to 1 in 2025.
:::

The network has one hidden layer of 8 units:

$$
f_{\theta}(z, u) = \mathbf{a}^{\top} \tanh\!\left(\mathbf{W} \begin{bmatrix} z \\ u \end{bmatrix} + \mathbf{b}\right) + c
$$ (xev-neural-ode-eq-net)

That's 16 numbers in $\mathbf{W}$, 8 in $\mathbf{b}$, 8 in $\mathbf{a}$, and $c$. With the start $z_0$ it's 34. The rest is as before:

:::{prf:assumption} Only the location moves
:label: xev-neural-ode-a2
:enumerator: A2

$$
y_t \sim \text{GEV}(\mu(t), \sigma, \xi)
$$

Given the location, the years are independent. The scale and the shape stay the same.
:::

What has been learned is not a curve. It's an arrow at every place:

::::{figure}
:label: fig-xev-neural-ode-field

:::{anywidget} figures/neural_ode.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "A plane of years against location, full of small arrows. In most networks they point gently upwards where the data are. From a start that you choose, a curve follows the arrows until 2025"
}
:::

Click anywhere to start there. Each network is one draw from the posterior.
::::

Go through a few networks. Near the dots they all agree, and point gently up. Far from the dots, say at 42 °C in 1960, one says "cool down" and the next one "warm up". No year has ever been there, so nothing speaks against either.

(xev-neural-ode-step-2)=
### Step 2: What may the network look at?

Uses [Step 1](#xev-neural-ode-step-1).

The slope can depend on the location, on the year, or on both. It's not a detail:

::::{figure}
:label: fig-xev-neural-ode-kinds

:::{anywidget} figures/neural_ode.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "Eight curves from random networks. If the slope may depend on the year, some of the curves rise and then fall. If it only depends on the location, each curve goes in one direction and flattens out or keeps going"
}
:::

Eight networks from the prior. None has seen data.
::::

Choose "Only the location" and draw as often as you like. No curve ever turns round.

:::{prf:proposition} One state alone can't turn round
:label: xev-neural-ode-monotone

If $\frac{\mathrm{d} z}{\mathrm{d} u} = f(z)$ with a smooth $f$ and a single number $z$, the solution rises all the time, or falls all the time, or stands still.
:::

To turn round, it has to pass a place with slope zero. But at that place $f(z) = 0$, so a solution that is there stays there for ever, and through each place goes only one solution. The curve can get close, but it never arrives. It's a river with one dimension: the water can't flow both ways past the same tree.

So with one number and no clock you can describe a climate that warms, or one that settles at a new level, but not an oscillation like the AMO. You need the year as a second input, or a second hidden number, like position *and* speed of a swing. For Madrid it doesn't matter, since the maxima go one way:

| The slope depends on | Slope 1950 to 2025, °C in ten years | Evidence, nats |
|---|--:|--:|
| location and year | 0.53 (0.42 to 0.64) | −130.6 |
| year | 0.53 (0.43 to 0.64) | −130.4 |
| location | 0.53 (0.43 to 0.63) | −130.5 |

The *evidence* is the log of the chance that the model, before seeing any data, gives to this record. Differences below 1 mean nothing. I'll stay with the first one.

(xev-neural-ode-step-3)=
### Step 3: A prior on the weights is a prior on the slope

Uses [Step 1](#xev-neural-ode-step-1).

You'll read that a neural ODE is "smooth for free". The curve has no corners, that's true. But it can bend as hard as the weights are large, so it's the prior that keeps it calm.

:::{prf:assumption} Small weights
:label: xev-neural-ode-a3
:enumerator: A3

All weights are standard normal, and $\mathbf{a}$ is divided by $\sqrt{8}$. The start has a standard deviation of 4 °C, the scale $\sigma \sim \mathcal{N}^{+}(0, 5^2)$, and the shape $\xi \sim \mathcal{N}(0, 0.2^2)$.
:::

Is that a sensible belief? You can't see it in the weights, so look at the curves. In the figure above the typical slope is 0.7 °C in ten years, up or down. The line of [8.1](#xev-linear-trend) had 0.5. So it's the same belief, with bends.

The factor $1 / \sqrt{8}$ keeps the slope of the same size if you change the number of units. Then the size of the network hardly matters, and the size of the slopes does:

| Units | Push | Evidence, nats | Location in 2075 |
|--:|--:|--:|--:|
| 8 | 1 | −130.6 | 43.3 (40.9 to 46.1) °C |
| 2 | 1 | −130.5 | 43.1 (41.0 to 45.6) °C |
| 32 | 1 | −130.7 | 43.3 (40.8 to 45.7) °C |
| 8 | 0.3 | −132.5 | 42.3 (40.9 to 43.6) °C |
| 8 | 3 | −132.0 | 43.6 (40.4 to 50.8) °C |

*Push* multiplies $\mathbf{a}$ and $c$. It's the same story as the number of bumps in [8.2](#xev-splines): 9 numbers or 129, it doesn't matter, as long as the prior on the curve is the same.

:::{aside}
**A bridge to 8.3.** A network with random weights and very many units is a GP [@neal1996bayesian]. If its only input is the year, the location is the integral of that GP. So a neural ODE with a clock is a cousin of [8.3](#xev-gp-trend), with a prior on the slope and not on the curve.
:::

(xev-neural-ode-step-4)=
### Step 4: Learn it through the solver

Uses [Step 1](#xev-neural-ode-step-1), [Step 2](#xev-neural-ode-step-2) and [Step 3](#xev-neural-ode-step-3).

The solver goes from 1950 to 2075 in steps of one year. Each step is made of sums, products and $\tanh$, so JAX can differentiate through all of it: how does the location of 2003 change if I touch this weight?

:::{dropdown} Code: a neural ODE in the location, with diffrax, NumPyro and pyrox-xtreme

```python
import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution

jax.config.update("jax_enable_x64", True)

# the hottest day of each year in the cell of Madrid, 1950 to 2025, °C. Source: E-OBS 34.0e
y = jnp.array([
    37.72, 39.04, 36.62, 35.14, 36.32, 34.56, 35.72, 38.30, 38.36, 38.48, 36.65, 35.91, 37.09, 35.44, 36.12, 38.80,
    39.71, 38.65, 37.71, 37.28, 36.78, 36.87, 35.85, 37.57, 38.48, 38.46, 38.77, 35.05, 39.32, 37.67, 37.83, 39.05,
    38.92, 36.64, 38.57, 38.37, 38.18, 39.98, 38.95, 39.01, 38.68, 39.90, 38.50, 40.63, 39.29, 41.24, 38.07, 37.92,
    38.37, 38.64, 38.13, 38.18, 37.81, 40.24, 39.39, 39.82, 39.28, 38.85, 38.69, 38.55, 37.77, 39.24, 40.93, 38.16,
    38.20, 40.62, 39.79, 40.83, 41.03, 41.07, 40.34, 42.23, 41.95, 40.50, 40.76, 40.99,
])  # fmt: skip
years = np.arange(1950, 2076)  # the record, and 50 years after it
u = jnp.asarray((years - 1987.5) / 37.5)  # −1 in 1950, 1 in 2025
N, H = len(years), 8


def slope(u, z, net):
    """dz/du: what the network says."""
    W, b, a, c = net
    return a @ jnp.tanh(W @ jnp.stack([z, u]) + b) + c


def solve(net, z0):
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(slope),
        diffrax.Heun(),
        t0=u[0], t1=u[-1], dt0=u[1] - u[0],  # one step a year
        y0=z0, args=net,
        saveat=diffrax.SaveAt(ts=u),
        max_steps=N,
        adjoint=diffrax.RecursiveCheckpointAdjoint(checkpoints=N),  # keep every step, it's a short run
    )
    return solution.ys


def model(y):
    W = numpyro.sample("W", dist.Normal(0, 1).expand([H, 2]))
    b = numpyro.sample("b", dist.Normal(0, 1).expand([H]))
    a = numpyro.sample("a", dist.Normal(0, 1).expand([H])) / jnp.sqrt(H)
    c = numpyro.sample("c", dist.Normal(0, 1))
    z0 = numpyro.sample("z0", dist.Normal(0, 2))
    location = numpyro.deterministic("location", 37.5 + 2 * solve((W, b, a, c), z0))
    scale = numpyro.sample("scale", dist.HalfNormal(5))
    shape = numpyro.sample("shape", dist.Normal(0, 0.2))
    law = GeneralizedExtremeValueDistribution(location[: len(y)], scale, shape)
    numpyro.sample("y", law, obs=y)


zero = dict(W=jnp.zeros((H, 2)), b=jnp.zeros(H), a=jnp.zeros(H), c=jnp.array(0.0), z0=jnp.array(0.0))
start = init_to_value(values=dict(zero, scale=y.std(), shape=jnp.array(0.01)))  # the law that stands still
run = MCMC(NUTS(model, init_strategy=start, target_accept_prob=0.95), num_warmup=300, num_samples=700, progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
s = run.get_samples()
for year in (1950, 2025, 2075):
    low, middle, high = np.quantile(s["location"][:, years == year], [0.05, 0.5, 0.95])
    print(f"{year}: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

It takes a few minutes. The weights themselves are a mess: swap two units and you have the same network with other numbers, so don't look at them. Look at the location. It's well behaved.

For this page I needed thousands of fits, so I took a shortcut. A curve in time has few directions that matter. So I drew a million networks from the prior once, solved each ODE, and gave each curve a weight: how well does it explain the record? For Madrid some 1,600 of them carry the weight, and one fit takes less than a second. The location agrees with NUTS to 0.1 °C until 2025 and to 0.2 °C in 2075.

:::{dropdown} Which gradient?

There are two ways to get a gradient out of an ODE solver, and diffrax has both.

- **Solve, then differentiate.** Keep the steps, go back through them. It's the exact gradient of what the solver did. That's `RecursiveCheckpointAdjoint`. If memory is short it keeps only some steps and computes the others again.
- **Differentiate, then solve.** Write down the adjoint equation and solve it backwards in time, as in 4DVar with a continuous adjoint. That's `BacksolveAdjoint`, and it's what the first paper did [@chen2018neural]. It needs hardly any memory, but the gradient is only as good as the backward run.

With 125 steps and one number as the state, memory is no question. Take the first one, and keep every step: with the default setting the same gradient took about five times as long.
:::

What does the record say? The location rises from 36.3 (35.6 to 36.8) °C in 1950 to 40.2 (39.6 to 40.8) in 2025. Between 1950 and 1985 it climbs by 0.46 (0.28 to 0.67) °C in ten years, and between 1990 and 2025 by 0.2. The second slope is the steeper one with a chance of 73 %, so there's a hint of a bend and no more. The 100-year level of 2025 is 43.3 (42.6 to 44.5) °C.

The line of [8.1](#xev-linear-trend) gives 43.2 (42.5 to 44.3) °C, and its evidence is −130.1 nats, against −130.6 for the network. **We gave the network all freedom, and it learned a line.** (A law that stands still is at −153.9. *That* one is out.)

(xev-neural-ode-test)=
## Does it hold?

### What if you leave out the prior?

The usual way to fit a network is to forget about priors, and to let Adam climb the likelihood for some thousands of steps. So I did that, on the years until 2000, from four random starts:

::::{figure}
:label: fig-xev-neural-ode-trained

:::{anywidget} figures/neural_ode.mjs
:css: figures/start.css

{
  "figure": "trained",
  "alt": "Four networks trained on the years until 2000. After 100 steps they are nearly straight. After thousands of steps they bend through the last years before 2000 and then shoot down, some to below 30 degrees in 2025. With the prior, one band goes through the later years"
}
:::

The years after 2000 are hidden from the fit. Train longer and look at them.
::::

| Steps | Fit until 2000, nats | Location in 2025, °C | Calls a later year impossible |
|--:|--:|--:|--:|
| 100 | −84.7 to −81.7 | 39.1 to 40.8 | 1 of 4 |
| 300 | −81.6 to −80.9 | 38.7 to 40.9 | 1 of 4 |
| 1,000 | −81.1 to −79.7 | 32.3 to 38.9 | 3 of 4 |
| 3,000 | −79.5 to −78.4 | 28.8 to 34.0 | 4 of 4 |
| 10,000 | −79.0 to −74.8 | 26.6 to 37.8 | 4 of 4 |
| *with the prior* | −82.6 | 39.9 (38.3 to 41.7) | no |

The fit gets better and better, and the forecast falls apart. A few cool summers before 2000 are enough: the network learns "it goes down now", and nothing tells it to stop. A GEV with a negative shape has a ceiling, and years above it have a chance of zero. It's the worst thing that a law can say about a day that then comes.

You can stop the training early, and many do. But then the number of steps is your prior, and nobody can tell you what it means in degrees.

### On years that nobody had seen

With the prior the network behaves. I fitted all laws until 1980, 1990 and 2000, and asked each time about the 25 years after:

| Law | 1981 to 2005 | 1991 to 2015 | 2001 to 2025 |
|---|--:|--:|--:|
| line | −43.4 | −39.4 | −38.2 |
| neural ODE | −43.7 | −40.2 | −39.2 |
| GP round a line | −44.7 | −40.2 | −39.8 |
| stands still | −53.5 | −52.5 | −60.8 |

That's the log-score in nats, and higher is better. The line wins each time, by a little. The two curves pay for a freedom that Madrid doesn't need. All of them are far ahead of the law that stands still.

### On records whose truth I know

So when *does* the freedom pay? I made 100 records of 76 years for each of four truths, and asked for the 100-year level of the last year, and of 25 years later:

| The truth | Level of | Stands still | Line | Neural ODE |
|---|---|--:|--:|--:|
| nothing moves | last year | 0.3 °C, 87 % | 0.4 °C, 90 % | 0.4 °C, 90 % |
|  | 25 years later | 0.3 °C, 87 % | 0.4 °C, 91 % | 0.5 °C, 96 % |
| climbs by 0.5 °C in ten years | last year | 0.7 °C, 81 % | 0.3 °C, 90 % | 0.4 °C, 95 % |
|  | 25 years later | 2.0 °C, 22 % | 0.4 °C, 89 % | 0.5 °C, 99 % |
| flat for 35 years, then climbs by 0.94 | last year | 1.0 °C, 85 % | 0.5 °C, 80 % | 0.4 °C, 95 % |
|  | 25 years later | 3.3 °C, 10 % | 1.6 °C, 36 % | 0.6 °C, 98 % |
| climbs by 0.25, and swings by ±1.5 °C in 50 years | last year | 0.5 °C, 73 % | 1.0 °C, 27 % | 1.6 °C, 1 % |
|  | 25 years later | 0.4 °C, 97 % | 1.0 °C, 47 % | 2.7 °C, 1 % |

The first number is the typical error, the second one says how often the 90 % range held the truth. (For the wave, "25 years later" means that it goes on swinging.)

If the climate stands still or follows a line, the network loses little against the simpler law, and its ranges are wide enough. If the warming begins half-way, it wins clearly, above all for the years to come. So as an insurance against a bend it's cheap.

The wave is the surprise. In the last ten years of those records the location falls, and the network doesn't see it. It takes the last upswing for the trend, goes on climbing, and is wrong by 1.6 °C with a range that holds the truth once in 100 records. It's not my shortcut: on one such record NUTS says the same. And a network with three times the push fails in the same way. **A network can draw any curve, but with this prior and one state it finds slow ones long before fast ones.** If you expect a swing, put a swing in: a second state, or a covariate that swings ([7.3](#xev-far-drivers)).

(xev-neural-ode-future)=
### After the last year

::::{figure}
:label: fig-xev-neural-ode-future

:::{anywidget} figures/neural_ode.mjs
:css: figures/start.css

{
  "figure": "future",
  "alt": "The location and the 100-year level from 1950 to 2075, with 90 percent bands. All moving laws agree until 2025. After it the band of the line stays narrow, while those of the neural ODE and of the Gaussian process open widely"
}
:::

Four priors, the same record.
::::

In 2075 the network says 43.3 (40.9 to 46.1) °C for the location, and the line 42.7 (41.8 to 43.6). The network is less sure, and I think that's the honest answer. But don't take its middle for physics. After 2025 the arrows come from the prior and from how the last years looked. **It's an ODE, but it doesn't know any physics.** It can't know that a volcano cools, or that the warming stops when we stop adding CO₂.

(xev-neural-ode-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-neural-ode-a1), one state, one curve | the climate jumps, or a station moves | the curve bends hard around one year | two locations with a known date ([10.1](#xev-random-walk)) |
| [A1](#xev-neural-ode-a1), no noise in the ODE | every year brings its own push | the residuals lean to one side for years | a walk ([10.1](#xev-random-walk)) |
| [A2](#xev-neural-ode-a2), the scale stands still | the summers get more variable | too many years outside on one end | more states, one for the scale ([8.4](#xev-all-moving)) |
| [A3](#xev-neural-ode-a3), small weights | another variable, another unit | slopes at the edge of the prior | set the units of $z$ and $u$ again, then look at prior curves |

(xev-neural-ode-which)=
## Which one to use

| You have | Take |
|---|---|
| one record of maxima | a line ([8.1](#xev-linear-trend)), and a GP ([8.3](#xev-gp-trend)) to see if it bends |
| an idea what pushes the climate, and data of the push | an ODE with physics in it ([11.2](#xev-energy-balance)) |
| many stations with the same hidden curve | one ODE for all of them ([11.3](#xev-shared-ode)) |
| physics with a hole in it, and lots of data | your equations, plus a network for the hole |

For one record the neural ODE is the long way to a line. I wrote it down because the parts come back: a state, a slope, a solver that you can differentiate, and a prior that you check by looking at curves.

If you remember one thing: **a neural ODE learns how fast, not where. With one maximum per year, the data can check the curve, and the prior decides everything around it.**

Next we throw out the network and write the tendency by hand: sunlight in, heat out, and an ocean that takes its time. That's [11.2](#xev-energy-balance).

(xev-neural-ode-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest day of year $t$ | $\mathbb{R}$ | °C |
| $\mu(t)$ | location of the GEV | $\mathbb{R}$ | °C |
| $\sigma$, $\xi$ | scale and shape, the same in all years | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $z$ | the state: the location, counted from 37.5 °C in steps of 2 °C | $\mathbb{R}$ | — |
| $u$ | the time, −1 in 1950 and 1 in 2025 | $\mathbb{R}$ | 37.5 years |
| $f_{\theta}$ | the network: the slope $\mathrm{d}z/\mathrm{d}u$ | $\mathbb{R}^2 \to \mathbb{R}$ | — |
| $\mathbf{W}$, $\mathbf{b}$ | weights and offsets of the hidden layer | $\mathbb{R}^{8 \times 2}$, $\mathbb{R}^{8}$ | — |
| $\mathbf{a}$, $c$ | weights and offset of the output | $\mathbb{R}^{8}$, $\mathbb{R}$ | — |
| $\theta$ | all of them | $\mathbb{R}^{33}$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-forced-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-forced-heat).

We acknowledge the E-OBS dataset from the EU-FP6 project UERRA (<https://uerra.eu>) and the Copernicus Climate Change Service, and the data providers in the ECA&D project (<https://www.ecad.eu>) [@cornes2018]. It's free for research and education that isn't commercial.
