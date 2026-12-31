---
title: "10.1 · A random walk in the GEV location"
subtitle: "Extremes and events · state-space extremes"
short_title: "10.1 A random walk"
description: "Next year's climate is this year's plus a small step. That's all the model knows about the location of Seville's hottest days, and it's enough: a walk costs almost nothing when the climate stands still, and follows it when it moves. We look at what a step size claims, what 72 summers say about it, and why a walk stays where it is after the last year."
label: "xev-random-walk"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "random walk", "state-space model", "local level model", "RW1", "step size", "penalised-complexity prior", "non-centred", "persistence", "NumPyro", "NUTS", "Seville", "temperature", "pyrox-lgm", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  NUTS: no-U-turn sampler
---

+++ {"part": "abstract"}

A line in time says where the climate goes. A random walk only says how it gets from one year to the next: this year's location, plus a small step that nobody can predict. It has one number, the size of the step, and here it moves the location of a GEV for the hottest day of the year in Seville. The record says that the step is below 0.24 °C a year, and it can't tell a small step from none. After the last year a walk neither climbs on nor goes back to an old mean. It stays, and gets less sure with every year. On made-up records it's the safe choice: if nothing moves you lose almost nothing, and if the location walks with steps of 0.25 °C, the typical error of the 100-year level is 0.7 °C in place of 1.05 °C with a law that stands still.

+++

(xev-random-walk-problem)=
## The problem

In [chapter 8](#xev-linear-trend) we drew a line through the hottest days of Seville, then a curve of bumps, then a GP. All three look at the whole record from above, and say what shape the trend has.

But the climate doesn't know its shape. It only knows where it is now. If you've ever had to correct the drift of a salinity sensor on a mooring, you've seen the same thing. You don't believe that the drift is a line. You believe that today's offset is yesterday's offset, plus a bit.

**What do we get if we say only that about the location of the extremes?**

### Running example: The hottest day of the year in Seville

The same record as in [8.1](#xev-linear-trend): 72 yearly maxima at the airport, from 1951 to 2022.

(xev-random-walk-idea)=
## The idea

**ELI5: a boat at night.** A boat drifts on a dark sea and you can't see it. Once a year somebody on board throws a stone, and you see the splash. The stone can fall far from the boat, so one splash tells you little. But the boat is slow. It can't be far from where it was last year. So you put all the splashes together, the near years more than the far ones, and you know quite well where the boat was in each year. How much more the near ones count depends on one thing: how fast can the boat drift?

The boat is the *location*, a splash is the hottest day of a year, and the speed of the boat is the *step size*.

:::{prf:algorithm} A GEV whose location walks
:label: xev-random-walk-alg

**Input:** yearly maxima.

1. Say how the location moves from one year to the next ([Step 1](#xev-random-walk-step-1)).
2. Put a prior on the step size that likes small steps ([Step 2](#xev-random-walk-step-2)).
3. Draw the walk, the step size, the scale and the shape together ([Step 3](#xev-random-walk-step-3)).
4. For later years, go on walking ([Step 4](#xev-random-walk-step-4)).

**Output:** a location for each year with a range, before and after the end of the record.
:::

(xev-random-walk-model)=
## The model, piece by piece

(xev-random-walk-step-1)=
### Step 1: This year's location, plus a step

:::{prf:assumption} The location walks
:label: xev-random-walk-a1
:enumerator: A1

$$
\begin{aligned}
\eta_t &= \eta_{t-1} + \epsilon_t \\
\epsilon_t &\sim \mathcal{N}(0, s^2)
\end{aligned}
$$

The steps are independent, and they have the same size $s$ in all years.
:::

:::{prf:assumption} A year sees only its own location
:label: xev-random-walk-a2
:enumerator: A2

$$
y_t \sim \text{GEV}(\eta_t, \sigma, \xi)
$$

Given the location, the years are independent. The scale $\sigma$ and the shape $\xi$ stay the same.
:::

These two lines are a **state-space model**. The first one moves a hidden state, the second one says what we see of it. It's the pair that you know from data assimilation: a model for the ocean, and an operator for the satellite. The model here is the simplest one there is, persistence plus noise.

$\eta_t$ is what we called $\mu_t$ in chapter 8. It gets another letter because nobody computes it from a formula any more. And $s$ is in °C, for a step of one year; I'll say "0.1 °C a year" for short. (Many books write $q = s^2$. I prefer a number that you can compare with a thermometer.)

What does a step size claim? The steps add up like the errors of a dead reckoning, with the square root of time. After $h$ years a walk is typically $s\sqrt{h}$ away:

::::{figure}
:label: fig-xev-random-walk-walks

:::{anywidget} figures/random_walk.mjs
:css: figures/start.css

{
  "figure": "walks",
  "alt": "Five random walks from 1951 to 2022, for a step size between 0.05 and 0.8 degrees a year, over a band that opens like a parabola on its side. With 0.05 all walks stay within a degree. With 0.2 they end up to two degrees away. With 0.8 two of the five leave the picture"
}
:::

Five walks before any data. Change the step size.
::::

With 0.1 °C a year, the climate of Seville is typically 0.8 °C away after 71 years, and 1.4 °C is still inside the band. With 0.8 it could be the climate of Bilbao or of the Sahara.

(xev-random-walk-step-2)=
### Step 2: How large may a step be?

Uses [Step 1](#xev-random-walk-step-1).

::::{figure}
:label: fig-xev-random-walk-steps

:::{anywidget} figures/random_walk.mjs
:css: figures/start.css

{
  "figure": "steps",
  "alt": "The location of Seville's yearly maxima with a 90 percent band, for one step size at a time. With 0.05 degrees a year the curve is nearly flat with a slight rise. With 0.2 it has slow waves. With 0.8 it follows groups of a few hot or cold years, and the band is three times as wide"
}
:::

The same data with five step sizes.
::::

The step size decides how many years the model averages over. There's a rule of thumb: a neighbour counts for a third after about $r / s$ years, where $r$ is the scatter of a single year, here 1.7 °C. So with $s = 0.1$ it's 17 years, and with 0.4 only 4. It's a low-pass filter, and $s$ sets the cut-off.

With 0.8 the curve chases the weather of single summers. Is that wrong? The model says "the climate itself jumped". I don't believe that for a place on land, so I say it in the prior:

:::{prf:assumption} Small steps, unless the data insist
:label: xev-random-walk-a3
:enumerator: A3

$s$ has an exponential prior, and $\Pr(s > 0.5\ °\text{C}) = 0.01$.
:::

It's called a *penalised-complexity prior* [@simpson2017penalising]. Its highest point is at $s = 0$, where the walk stands still and we're back at the [GEV of 1.1](#xev-hottest-day). Every bit of movement has to be paid for. The other priors are the ones of chapter 8: $\eta_1 \sim \mathcal{N}(40, 5^2)$ and $\sigma \sim \mathcal{N}^{+}(0, 5^2)$ in °C, and $\xi \sim \mathcal{N}(0, 0.2^2)$.

What does the record say to that?

::::{figure}
:label: fig-xev-random-walk-known

:::{anywidget} figures/random_walk.mjs
:css: figures/start.css

{
  "figure": "known",
  "alt": "Pairs of bars for fifteen step sizes from zero to 1.2 degrees a year: how much belief each had before the data and has after them. Hardly any step loses some, those from 0.05 to 0.17 win, and those above 0.35 are gone"
}
:::

What we believed before the data, and after them.
::::

It rules out the large ones. Before the data the step was below 0.33 °C a year with a chance of 95 %, and now it's below 0.24. The middle is 0.09. But a step of nearly nothing is still possible, with 17 % of the belief. **So the record can't say that the climate moved. It can say that it didn't move fast.**

(xev-random-walk-step-3)=
### Step 3: Fit it

Uses [Step 1](#xev-random-walk-step-1) and [Step 2](#xev-random-walk-step-2).

There are two ways to write a walk in code: through its places, or through its steps. pyrox-lgm has the first one ready, `RW1`, and `walk.sample()` puts it into a NumPyro model. Here I use the second one:

:::{dropdown} Code: a walk in the location, with NumPyro and pyrox-xtreme

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_lgm import PCPrecision, RW1
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution

jax.config.update("jax_enable_x64", True)

# the hottest day of each year at Seville airport, 1951 to 2022, °C. Source: AEMET, and NOAA for June 1965
y = jnp.array([
    43.2, 41.7, 40.7, 42.3, 41.3, 40.5, 42.6, 44.3, 43.1, 40.8, 40.8, 43.2, 40.5, 41.2, 45.2, 41.0, 44.6, 43.0,
    39.8, 42.4, 40.0, 38.8, 41.6, 42.2, 44.0, 42.6, 38.4, 44.0, 42.6, 41.8, 43.0, 43.4, 40.4, 42.4, 42.6, 40.8,
    40.4, 42.6, 44.8, 42.0, 44.4, 43.2, 42.4, 43.9, 46.6, 42.2, 39.7, 41.2, 41.2, 41.8, 40.5, 40.3, 45.2, 44.3,
    42.6, 43.6, 42.9, 41.2, 42.0, 42.5, 42.0, 45.9, 42.8, 40.6, 42.9, 44.8, 43.6, 44.5, 40.8, 43.2, 44.9, 44.8,
])  # fmt: skip
years = np.arange(1951, 2073)  # the record, and 50 years after it
N = len(years)
large, chance = 0.5, 0.01  # °C a year: a step size above this has a chance of 1 %


def by_its_steps():
    """The walk through its steps, each one a standard normal number."""
    first = numpyro.sample("first", dist.Normal(40.0, 5.0))
    size = numpyro.sample("size", dist.Exponential(-jnp.log(chance) / large))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([N - 1]))
    return first + size * jnp.append(0.0, jnp.cumsum(z))


walk = RW1(N, name="walk", tau_prior=PCPrecision(large, chance), scale_model=False)


def by_its_places():
    """The walk through its places, as pyrox-lgm writes it, moved so that it begins at `first`: 1/τ is the square of the step size."""
    first = numpyro.sample("first", dist.Normal(40.0, 5.0))
    places = walk.sample()  # they add up to zero
    return first + places - places[0]


def model(y, path=by_its_steps):
    location = numpyro.deterministic("location", path())
    scale = numpyro.sample("scale", dist.HalfNormal(5.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    seen = location[: len(y)]  # the later years are in the walk, but no data speak about them
    numpyro.sample("y", GeneralizedExtremeValueDistribution(seen, scale, shape), obs=y)


zeros = jnp.zeros(N - 1)
start = init_to_value(values={"first": y.mean(), "size": jnp.array(0.1), "z": zeros, "scale": y.std(), "shape": jnp.array(0.01)})
nuts = NUTS(model, init_strategy=start, target_accept_prob=0.95)
run = MCMC(nuts, num_warmup=500, num_samples=2000, progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
s = run.get_samples()
print("step size:", np.quantile(s["size"], [0.5, 0.05, 0.95]).round(2))
for year in (1951, 2022, 2072):
    low, middle, high = np.quantile(s["location"][:, years == year], [0.05, 0.5, 0.95])
    print(f"{year}: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```
:::

Why? With the places, the prior is a rule for neighbours: "stay within $s$ of each other". When $s$ gets close to zero, all 122 places have to move together, and the sampler gets stuck in a narrow funnel. With the steps, each number is a standard normal, whatever $s$ is. In 2,000 draws the places gave me about 6 independent values of $s$, and the steps 640. It's the same model, and the curves agree as well as so few values let them. If your data are strong, with a clear walk and little noise, it's the other way round. Then use `by_its_places`.

For the figures I didn't sample at all. The state is one number per year, so its whole distribution fits on a grid, and that is what [10.3](#xev-filtering) is about. In the four years that I compared, from 1951 to 2032, the middles of the location agree to 0.02 °C.

(xev-random-walk-step-4)=
### Step 4: After the last year, a walk stays

Uses [Step 3](#xev-random-walk-step-3).

::::{figure}
:label: fig-xev-random-walk-future

:::{anywidget} figures/random_walk.mjs
:css: figures/start.css

{
  "figure": "future",
  "alt": "The location from 1951 to 2072 with a 90 percent band. The walk rises to 42.1 degrees in 2022 and stays there, while its band opens from 41.5 to 43.2 in 2022 to 40.9 to 44.0 in 2072. A line goes on to 43.5, and a Gaussian process with a flat mean sinks to 41.9"
}
:::

Four opinions about the same 72 years.
::::

Four models, four ideas of the future:

| The location | In 2022 | In 2072 | What it believes |
|---|--:|--:|---|
| walk | 42.1 °C (41.5 to 43.2) | 42.0 °C (40.9 to 44.0) | it stays where it is |
| GP with a flat mean ([8.3](#xev-gp-trend)) | 42.2 °C (41.6 to 43.2) | 41.9 °C (40.6 to 43.7) | it goes back to its average |
| line ([8.1](#xev-linear-trend)) | 42.5 °C (41.8 to 43.2) | 43.5 °C (42.1 to 44.9) | it goes on |
| walk around a line | 42.6 °C (41.8 to 43.4) | 43.6 °C (41.5 to 45.5) | it goes on, but not straight |

A walk has no mean to go home to. That's the difference to the GP. Its best guess for any later year is the last location, and the band opens with the square root of time. In weather forecasting that's the *persistence* forecast, the one that every model has to beat.

Do you believe that Seville stops warming in 2022? I don't. If you know that something pushes the location, say so: the last row has a slope of 0.20 °C in ten years (−0.05 to 0.42), and the walk takes what's left. (There's also a second-order walk, where the *slope* walks. [8.2](#xev-splines) shows how that one ends: from 40.5 to 49.2 °C in 2072.)

:::{dropdown} Code: a walk in the slope

The same idea works in continuous time, as a state with two numbers, the level and its slope. The slope takes the random steps, and the level adds the slope up. Books call it a *local linear trend*. Over a gap of $\Delta$ years the state moves as

$$
\begin{aligned}
\mathbf{x}_{t+\Delta} &= \mathbf{A} \mathbf{x}_t + \boldsymbol{\epsilon}, \quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{Q}) \\
\mathbf{A} &= \begin{bmatrix} 1 & \Delta \\ 0 & 1 \end{bmatrix} \\
\mathbf{Q} &= q^2 \begin{bmatrix} \Delta^3 / 3 & \Delta^2 / 2 \\ \Delta^2 / 2 & \Delta \end{bmatrix}
\end{aligned}
$$

$q$ says how much the slope moves in a year. It goes on from the block in [Step 3](#xev-random-walk-step-3), with the same `model`:

```python
from pyrox_ssm import IntegratedWienerSDE


def slope_that_walks(gap, q):
    """A and Q from one state (level, slope) to the next one, `gap` years later."""
    return IntegratedWienerSDE(q**2, order=1).discretise(gap)


# two steps of a year are one step of two years, so gaps in the record don't matter
A, Q = slope_that_walks(1.0, 0.02)
A2, Q2 = slope_that_walks(2.0, 0.02)
print("same after two years:", bool(jnp.allclose(A @ A, A2) and jnp.allclose(A @ Q @ A.T + Q, Q2)))


def by_its_slope():
    first = numpyro.sample("first", dist.Normal(40.0, 5.0))
    slope = numpyro.sample("slope", dist.Normal(0.0, 0.05))  # °C a year, in 1951
    q = numpyro.sample("q", dist.Exponential(-jnp.log(0.01) / 0.02))  # how much the slope moves in a year
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand([N - 1, 2]))
    A, Q = slope_that_walks(1.0, 1.0)
    push = q * z @ jnp.linalg.cholesky(Q).T

    def step(state, push):
        state = A @ state + push
        return state, state[0]

    _, rest = jax.lax.scan(step, jnp.stack([first, slope]), push)
    return jnp.append(first, rest)


start = init_to_value(values={"first": 41.0, "slope": 0.01, "q": 0.005, "scale": 1.6, "shape": -0.2, "z": jnp.zeros((N - 1, 2))})
run = MCMC(NUTS(model, target_accept_prob=0.95, init_strategy=start), num_warmup=1000, num_samples=1000, num_chains=2, progress_bar=False)
run.run(jax.random.PRNGKey(0), y, by_its_slope)
s = run.get_samples()
for year in (1951, 2022, 2072):
    low, middle, high = np.quantile(s["location"][:, years == year], [0.05, 0.5, 0.95])
    print(f"{year}: {middle:.1f} °C ({low:.1f} to {high:.1f})")
```

It gives 42.6 °C for 2022, close to the 42.5 of the line. For 2072 it says 43.8 °C, and the range goes from 41.5 to 47.1. That's nearly twice as wide as for the walk in the level. That's the price of a slope that goes on and may still turn. (Don't expect the number of 8.2: the priors here aren't the same.)
:::

(xev-random-walk-test)=
## Does it hold?

### What if the climate doesn't walk?

Nobody believes that nature draws a normal number every New Year. So I made records of 72 years whose truth I know, 200 of each kind, and asked for the 100-year level of the last year:

| The truth | Stands still | Line | Walk |
|---|--:|--:|--:|
| nothing moves | 0.48 °C, 86 % | 0.54 °C, 87 % | 0.49 °C, 90 % |
| walks, 0.1 °C a year | 0.58 °C, 76 % | 0.58 °C, 88 % | 0.53 °C, 90 % |
| walks, 0.25 °C a year | 1.05 °C, 51 % | 0.77 °C, 70 % | 0.70 °C, 85 % |
| climbs, 0.2 °C in ten years | 0.61 °C, 92 % | 0.54 °C, 88 % | 0.53 °C, 94 % |
| jumps by 1.5 °C, half-way | 0.56 °C, 94 % | 0.76 °C, 69 % | 0.59 °C, 93 % |

The first number is the typical error, the second one says how often the 90 % range held the truth.

Read it row by row. If nothing moves, the walk is as good as the law that stands still, so it's nearly free. If the location walks fast, the still law is off by more than a degree in half of the records, and its 90 % range holds the truth in half of them. The walk has no kind of record where it falls apart. The other two do.

It doesn't win everywhere, though. When the truth is a line, a line is just as good, and it can tell you more about 2072. And after a jump the law that stands still does no worse: it's between the two halves, and 1.5 °C isn't much against the scatter.

### A station that was moved

Look at the last kind. Somebody moves the thermometer from the garden to the runway, and from one year to the next it reads 1.5 °C more. Here's one of these records:

::::{figure}
:label: fig-xev-random-walk-jump

:::{anywidget} figures/random_walk.mjs
:css: figures/start.css

{
  "figure": "jump",
  "alt": "A made-up record whose true location jumps by 1.5 degrees in the middle. The walk rises slowly in the fifteen years after the jump. The line climbs through the whole record and is too high at the end"
}
:::

The jump comes in year 37.
::::

The walk notices, but it takes its time. In the middle of 100 such records it's 0.6 °C too high just before the jump and 0.8 °C too low right after it, and 10 years later it's still 0.4 °C too low. It has to: with steps of 0.1 or 0.2 °C a year, a jump of 1.5 °C in one night is next to impossible, so it spreads the jump over years. If you know the date of the move, don't make the model guess. Give the record two locations.

### On the next year

For each year from 1981 to 2026 I let the models see only the years before it, and scored what they said. More is better, and the law that stands still is the zero:

| Law | Ahead of the law that stands still, nats |
|---|--:|
| line | +1.9 ± 1.6 |
| walk | +1.3 ± 0.9 |
| GP, flat mean | +1.2 ± 1.0 |

All of them lead a bit, and none leads clearly. It's the same as in chapter 8: one station isn't enough to pick between them.

(xev-random-walk-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-random-walk-a1), steps without a direction | something pushes the climate | the steps lean to one side, and the forecast stays behind | a line or a covariate under the walk ([7.1](#xev-warming)) |
| [A1](#xev-random-walk-a1), the same size | the station moved, a sensor was replaced | one large step, smeared over many years | give the record a second location at that date |
| [A2](#xev-random-walk-a2), one splash per year | you use months, and a hot June comes before a hot July | short waves that the walk takes for climate | a second, faster state ([10.2](#xev-markov-gp)) |
| [A3](#xev-random-walk-a3), small steps | another variable, or another unit | $s$ sits far out in its prior | set the 0.5 °C again, for your own data |

(xev-random-walk-which)=
## Which one to use

| You have | Take |
|---|---|
| no idea what shape the trend has | a walk |
| a question about this year or next year | a walk |
| a question about 2072 | something with a reason to move: a line, or better a covariate ([7.1](#xev-warming)) |
| a belief about how long the climate remembers | a GP ([8.3](#xev-gp-trend)) |
| new data every year, or every hour | a walk or another state-space model, since you can update it ([10.3](#xev-filtering)) |

If you remember one thing: **a random walk doesn't say where the climate goes, only how fast it can go. That's little, so it's hard to be wrong with it.**

Next we swap the walk for a state with a memory, and use every month in place of every year: [10.2](#xev-markov-gp).

(xev-random-walk-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | hottest day of year $t$ | $\mathbb{R}$ | °C |
| $\eta_t$ | location of the GEV in year $t$, the hidden state | $\mathbb{R}$ | °C |
| $\epsilon_t$ | the step into year $t$ | $\mathbb{R}$ | °C |
| $s$ | step size, the standard deviation of a step of one year; $s^2$ is the innovation variance $q$ | $\mathbb{R}_{\geq 0}$ | °C |
| $h$ | number of years ahead | $\mathbb{N}$ | years |
| $r$ | standard deviation of a year around its mean | $\mathbb{R}_{>0}$ | °C |
| $\sigma$, $\xi$ | scale and shape, the same in all years | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-drifting-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-drifting-heat). Source of the days: NOAA [@menne2012].
