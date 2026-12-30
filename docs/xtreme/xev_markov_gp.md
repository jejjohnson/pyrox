---
title: "10.2 · A Markov GP with a GEV likelihood"
subtitle: "Extremes and events · state-space extremes"
short_title: "10.2 A Markov GP"
description: "One value a year throws eleven months away. Here every month of Seville's record speaks about the climate: a season, a slow state over decades, and a fast one for the weather that lasts from one month into the next. Both are GPs that run through a Kalman filter, and each month's GEV is replaced by a Gaussian. We look at which replacement works, and at how much twelve values know that one doesn't."
label: "xev-markov-gp"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "Markov GP", "state-space model", "Matérn", "Ornstein-Uhlenbeck", "Kalman filter", "expectation propagation", "Laplace approximation", "monthly maxima", "Seville", "temperature", "pyrox-ssm", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  EP: expectation propagation
---

+++ {"part": "abstract"}

A yearly maximum is one number out of twelve monthly ones. If we want to know how the climate of the extremes moves, the other eleven have something to say too. But they come with two problems: the season, and the weather, since a hot June is often followed by a hot July. So the location of the GEV gets three parts, a season, a slow state and a fast state. The two states are GPs written as state-space models, so 864 months go through a Kalman filter, one after the other. The filter wants Gaussians and a month is a GEV, so expectation propagation puts a Gaussian in the place of each month. For Seville the result agrees with an exact calculation to a few hundredths of a nat. Two simpler replacements fail on the same record, because a GEV for heat has a wall. Over the record, the range of the location is a third narrower than with one value a year, and the range of the 100-year level less than half as wide.

+++

(xev-markov-gp-problem)=
## The problem

In [10.1](#xev-random-walk) the location of the hottest day of the year was a random walk. It worked, but it had little to work with: 72 numbers for 72 years.

But a year has more to say. If May, September and October were all hot for their season, then maybe the climate moved, and the summer was only unlucky. It's the same as in ocean colour: with one cloud-free scene a year you can hardly see a trend in chlorophyll, and with one a month you can, if you know the season.

**How do we let every month speak about the climate, without taking a hot spell for a trend?**

### Running example: The hottest day of every month in Seville

It's the same thermometer as in 10.1, at the airport, from 1951 to 2022. Now we keep the hottest day of each month: 864 values.

::::{figure}
:label: fig-xev-markov-gp-months

:::{anywidget} figures/markov_gp.mjs
:css: figures/start.css

{
  "figure": "months",
  "alt": "The hottest day of each month in Seville from 1951 to 2022, as a cloud of dots for each month of the calendar, from 20 degrees in January to 41 in July. A line joins the usual value of each month, and a second one the twelve months of the year that is picked"
}
:::

Each dot is one month. Pick a year.
::::

(xev-markov-gp-idea)=
## The idea

**ELI5: the tide gauge.** Imagine a gauge in a harbour. The water goes up and down with the tides, and you know the tide tables. What's left has two parts. Storms push the water up for a day or two, and then it's gone. And the sea level rises, so slowly that no single day shows it. You never see the two parts, only their sum, and the gauge is a bit noisy. Still you can tell them apart, because they have a different *memory*. If the water is high today and normal next week, it was a storm. If it's a bit high for ten years, it wasn't.

Here the tide tables are the *season*, the storms are the *fast state*, and the sea level is the *slow state*.

:::{prf:algorithm} Every month, with a slow state and a fast one
:label: xev-markov-gp-alg

**Input:** the hottest day of each month.

1. Give each month of the calendar its own location and scale ([Step 1](#xev-markov-gp-step-1)).
2. Add two hidden states, one that remembers for decades and one for weeks ([Step 2](#xev-markov-gp-step-2)).
3. Replace each month's GEV by a Gaussian, so that a Kalman filter can read it ([Step 3](#xev-markov-gp-step-3)).
4. Turn the settings until the filter explains the record best ([Step 4](#xev-markov-gp-step-4)).
5. Read the slow state as the climate, and both together as next month ([Step 5](#xev-markov-gp-step-5)).

**Output:** the climate of each year with a range, and a law for the next month.
:::

(xev-markov-gp-model)=
## The model, piece by piece

(xev-markov-gp-step-1)=
### Step 1: The season

:::{prf:assumption} Each month has a GEV
:label: xev-markov-gp-a1
:enumerator: A1

$$
y_t \sim \text{GEV}(a_t + \eta_t, \sigma_t, \xi)
$$

$a_t$ and $\log \sigma_t$ are waves of the calendar, the same in every year. The shape $\xi$ is the same in all months.
:::

This is [7.4](#xev-harmonics): three waves for the location and two for the scale. April has a scale of 2.5 °C and January 1.2 °C, so a warm April says much less about the climate than a warm January. The model knows that, and we don't have to throw anything away.

$\eta_t$ is what is left, in °C. It's the state, and now it has two parts.

(xev-markov-gp-step-2)=
### Step 2: Two states with two memories

Uses [Step 1](#xev-markov-gp-step-1).

:::{prf:assumption} A slow state and a fast one
:label: xev-markov-gp-a2
:enumerator: A2

$$
\begin{aligned}
\eta_t &= u_t + w_t \\
u &\sim \mathcal{GP}(0, k_{3/2}) \\
w &\sim \mathcal{GP}(0, k_{1/2})
\end{aligned}
$$

$u$ has the size $s_u$ and remembers for $\ell_u$, which is decades. $w$ has the size $s_w$ and remembers for $\ell_w$, which is weeks or months. Both move all months of the calendar by the same amount.
:::

Two GPs, then. $k_{3/2}$ and $k_{1/2}$ are Matérn kernels, and the second one is a plain exponential, $s_w^2 \exp(-\Delta / \ell_w)$. That's red noise, the thing that everybody in climate fits first.

::::{figure}
:label: fig-xev-markov-gp-memory

:::{anywidget} figures/markov_gp.mjs
:css: figures/start.css

{
  "figure": "memory",
  "alt": "The covariance of two months against the time between them. In the first two years the fast state falls from 1.3 to nothing within half a year, over a slow one that stays at 0.4. Over fifty years the slow one falls to a sixth"
}
:::

What two months share, by the time between them. Point at it.
::::

One month apart, the two states together have a correlation of 0.55, and more than half of it comes from the weather. After half a year only the climate is left.

Now, why not just use the GP of [8.3](#xev-gp-trend)? Because it needs a matrix with a row for each month, and its cost grows with the cube of their number. A Matérn GP in time has a second form. You can write it as a state that moves one step at a time, as the random walk did:

$$
w_t = \rho\, w_{t-1} + \epsilon_t, \qquad \rho = e^{-\Delta / \ell_w}
$$

For the slow state it's the same, but it carries two numbers, the value and how fast it changes. So the whole past of Seville fits into three numbers, and each month costs the same as the one before. Our [page on state-space GPs](#gp-state-space) has the details. **It's the same GP with the same answer, only the bookkeeping is different.**

You see what happened to 10.1, by the way. If $\ell_w$ goes to infinity and the size goes with it, $\rho$ becomes 1, and the state is a random walk. A walk is a GP that never forgets.

(xev-markov-gp-step-3)=
### Step 3: A Gaussian in place of each month

Uses [Step 1](#xev-markov-gp-step-1) and [Step 2](#xev-markov-gp-step-2).

A Kalman filter adds up information, and it can only do so with Gaussians. If a month said "the state is 1.2 °C, give or take 1.5", we'd be done. But a month says something else. It says how likely its hottest day is for each value of the state, and that curve isn't a Gaussian:

::::{figure}
:label: fig-xev-markov-gp-swap

:::{anywidget} figures/markov_gp.mjs
:css: figures/start.css

{
  "figure": "swap",
  "alt": "The likelihood of one month as a function of the state, and the Gaussian that stands in for it. For September 2016, the hottest month for its season, all states below 0.6 degrees are ruled out, the likelihood peaks near 7, and the Gaussian sits at 4.2 with an error of 1.0"
}
:::

What a month says about the state, and what the filter gets to read.
::::

Look at September 2016, with 44.8 °C. A GEV for heat has $\xi < 0$, so there's a highest possible temperature, and it moves with the state. If the state were below 0.6 °C, that September couldn't have happened. There's a **wall**.

And the Gaussian isn't on top of the curve. That's on purpose. A state of 7 °C would explain that month best, but no other month allows such a state. So the Gaussian has to be right where the state can really be, between 1 and 4 °C, and there it is.

That is *expectation propagation* [@minka2001]. For each month it takes what the *other* months say about the state, multiplies it with the true curve of this month, and picks the Gaussian that gives the same mean and the same variance. Then the next month, and around again until nothing changes. Here it took 22 rounds.

You can think of the result as made-up measurements. September 2016 becomes a reading of 4.2 ± 1.0 °C, and a usual March one with an error of about 2.2 °C. A satellite retrieval with its error bar isn't much different.

::::{prf:observation} The wall breaks the simpler ways
:label: xev-markov-gp-wall
:enumerator: P1

pyrox-ssm has other ways to get those Gaussians. The Laplace approximation climbs to the best state and takes the curvature there. Posterior linearisation averages the log-likelihood over the current belief. With the settings of Seville, both return an evidence of $-\infty$. Laplace starts its climb at a state of zero, where September 2016 is impossible. An impossible month has no slope to follow. Its neighbours pull the state up to 0.5 °C, just short of the wall, and there it stops. (And it reports `converged=True`, so look at the evidence too.) The average of a logarithm is $-\infty$ on paper as soon as the belief has any mass behind the wall, and a Gaussian always has some. In the code the average is a sum over 20 points that skips the impossible ones, so the iteration never settles, and it ends on a path that rules out four months. EP averages the likelihood itself, where a part that's impossible counts as zero, and zero does no harm.
::::

So for a GEV, use EP, and ask for EP's own evidence (`evidence="ep"`).

(xev-markov-gp-step-4)=
### Step 4: Fit it

Uses [Step 2](#xev-markov-gp-step-2) and [Step 3](#xev-markov-gp-step-3).

There are 17 numbers left: 12 for the season, the shape, and a size and a memory for each state. The filter gives us the evidence for any choice of them, which is the probability of the record with the states averaged out, and JAX gives its slope. So we climb.

:::{prf:assumption} Sizes and memories
:label: xev-markov-gp-a3
:enumerator: A3

$s_u, s_w \sim \mathcal{N}^{+}(0, 1^2)$ in °C. $\ell_u$ is around 25 years and $\ell_w$ around 2 months, each within a factor of 2 to 3 (the logarithm has a standard deviation of 0.7 and 1). $\xi \sim \mathcal{N}(0, 0.2^2)$, as in all of Part III.
:::

:::{dropdown} Code: 864 months, two states and a GEV, with pyrox-ssm

```python
import jax
import jax.numpy as jnp
import numpy as np
import pyrox_ssm as pss
from pyrox.likelihoods import DistLikelihood
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

# the hottest day of each month at Seville airport, °C: a line for each year from 1951 to 2022 (NOAA)
table = """
20.5 20.5 27.4 26.6 28.7 41.2 43.2 38.2 39.4 29.8 22.4 19.2
16.7 22.5 27.7 30.2 30.7 36.7 41.7 40.3 36.6 33.8 24.5 21.4
20.8 22.3 27.3 28.3 38.5 36.3 40.2 40.7 40.5 30.4 26.2 24.5
18 23 24.8 27.2 36.2 38.7 42.3 40.5 38.8 34.5 27.5 22.3
20.3 22.8 30.8 29.8 34.8 40 40.5 41.3 37.4 36 23.2 20.3
20.6 19 25.3 24.4 33.6 37.5 39.8 40.5 37 32.6 24 18.4
19 25.2 28.5 28.2 32.2 39.6 40.7 42.6 39.2 28 24.2 18.5
22.5 25.2 27.3 31.8 37.2 35.4 44.3 41.2 35.7 34.4 27.7 19.5
24.2 21 23.4 26.3 32.5 38.2 43.1 42.2 36.2 33.2 25 20.3
20.3 28 27.2 27.9 37.4 40.8 40.5 39.6 38.3 25.4 21.7 18
18.6 25.4 30.5 28.8 36.3 38.4 39.6 40.8 37.2 32.1 25.2 20.7
20.5 21.4 20.4 27.4 33.8 37.8 41.6 43.2 40.5 34.4 22.5 20.5
17.8 18 23.4 29.4 32.8 37.6 38.6 40.5 36.6 34.2 23.2 22.2
19.4 21.2 26.5 33.4 37.5 40 40.7 41.2 41 33.6 26 20
21.6 21.8 29 30.6 38 45.2 39.2 42.8 36.6 28.6 24.6 20
20.2 21 25.4 28.6 33 40 40 41 40.2 29.6 20.2 20
20.7 23.6 26.8 29.2 36.8 39.5 44.6 40.8 34.5 33.6 23 19.6
23 24 26.8 28 35.4 43 41.4 41.2 39.8 33.4 26.2 20.6
20.8 19 22.2 29.4 32.6 37 39.4 39.8 31.6 31.2 25.6 18
18.8 22.8 26 31.6 37.6 36.4 40.8 38.8 42.4 35.4 28.6 18.8
18.8 24 25 28 29.4 37.8 40 36.6 38 33.2 26.2 20.6
17.2 19.2 23.8 28.6 36.6 36.8 38.8 37.2 32.4 27 23 18.6
18 23.4 23.8 29.8 33.6 35.4 41.6 40 36.2 29.6 24.2 19.4
22.2 20.6 25 26.2 37.2 37.4 42.2 41 33.6 30.8 25.4 22.6
20.4 22 23.6 30 28.4 36.6 44 42.2 35.8 34.6 29.4 19.8
20.4 23 26.6 25.4 33 36.6 39.4 42.6 33.4 33.6 22.4 21.8
18 22.2 26 32.2 34.2 38.4 36.4 36.6 37.8 33.2 25.6 22
18.6 24.4 27 29.6 30.8 33.4 44 41.2 40.2 32.2 25 21.4
20.6 18.6 24.6 27.6 36.2 37.4 42.6 39.6 37.8 30 25.6 22.8
21.2 21 29.4 31.4 31 38 40.6 41.8 38 34.6 23.6 21
22.6 23.6 29.6 24.6 32 43 41 38.4 37.6 33.4 30 22
20 23 28 28 35 39.8 41 43.4 36.6 31.2 26.4 19
22.6 22 27 30.8 30.6 40.4 37 37 39.4 34.6 25.4 22.2
17.8 22.6 23 30 25.4 35.8 42.4 38.6 35.6 31.4 23.6 21
20.2 22 23.8 31 30 35.8 41.6 42.6 41.2 34 27.4 23
18 20.6 25 28.8 35.6 37.6 40.6 40.8 36.6 30.4 24.6 20.6
20.4 26.4 27.6 33.2 34.6 39.6 39 40.4 39.6 30.6 25.6 21.4
18.2 21.6 29 30.6 32 36.6 42.6 41.6 42.6 33.2 25.2 19.6
19.4 23.6 29.2 27 36 39.2 44 44.8 36.4 35.6 27.2 20.4
17.6 26.6 30.4 27.2 36 38.2 42 41.8 37.6 31.4 25.6 21.6
19.4 21.4 27.4 30.5 34.6 40.6 44.2 44.4 40.6 31.8 24.6 20.2
18.2 23 30.1 32.8 36.2 34.3 41.7 43.2 41.8 32.9 26 20.2
20.6 22.5 27.2 29.4 30.6 38.2 42 42.4 37.2 27.6 22.8 21
23 23.2 29.8 32.8 34.6 40.2 43.9 42.2 37.7 30.6 24.6 24.2
19.6 23.8 29.8 33 37.2 37.7 46.6 41.6 37.5 32.4 28.5 20.3
20.2 20 29 31.2 37.5 38.9 42.2 37.8 35.3 31 27.4 21
20.6 27.6 29.5 35.4 32.7 34.8 39 39.7 37.5 32.7 24 23.2
19.6 22.6 28.8 31.6 31.5 39 41.2 41.2 37.4 31.7 26 24.5
21 24.6 27 32.2 39.1 40.8 41.2 40 36.2 30.7 25.2 22
19.4 25.2 29 26 36.8 38.4 40.6 41.8 39.6 33.5 24.4 20.5
18.8 24 28.6 30.6 37 39.6 39.5 40.5 36 32 28 21
21.2 23.4 30.5 33.8 35 38.2 40.3 38.7 34 31.5 27 21.2
21.2 20.5 29.5 28 36 40 44.1 45.2 37.5 29.5 24.4 20.3
21 23.6 27.6 30.5 34.1 42.1 44.3 41.9 38.6 36.6 24.8 20.2
21.8 23 30.5 32.4 35 40.3 41.6 42.6 38 33.7 24.3 20
18.3 21.9 27 31 38.5 40.1 43.6 41.8 41.6 32 27 19.8
22.2 24.8 25 29.3 35.5 38 42.9 41.2 37.5 31.8 27.5 20.3
22 23.9 28.3 31.7 32 41.2 40 40 35.4 29.8 22.5 20.8
19.6 21.9 28.2 31.2 35.8 40.5 42 41.5 38 34 31.2 20.5
19.4 24.5 27.4 33.6 37.6 39.5 41.1 42.5 38.8 31 26.3 23.2
18.9 25 28.8 32.6 34.5 40.5 39.9 42 39 35.9 28.3 22.2
22.4 23 28.4 28 38.4 41.2 40.6 45.9 38 34.2 24.4 19.4
21.8 21.5 21.9 32.3 32.1 37.5 41.1 42.8 37.1 31.5 26.8 21.1
20.1 20.6 27.3 32.6 36.3 40.5 40.6 40.6 38.8 32 26.2 19
20.5 21.6 32.9 32.1 40.8 42.9 42.9 40.7 34.7 32.1 27.1 23.2
21.9 22.8 25 27.7 32.3 38.5 42.3 40.4 44.8 33.6 26.9 21.6
19.3 21.9 28.4 32.7 35.9 43.3 43.6 43.4 38.6 35.7 27.3 21
19.8 22.4 26.5 28.4 30.2 39.3 39.1 44.5 39 34.5 23.1 23.4
21.2 24.6 28.1 30.8 36.5 37.6 40.8 40.2 37.6 35.5 27.9 21.9
18.9 25.5 31 25.9 37.5 39.8 43.2 42.6 38 34 29.2 21.6
22.6 24.1 30.2 27.2 35.1 38.7 42.1 44.9 38.5 32.3 24.6 22
21.8 25.4 22 30.1 41 42.6 44.8 40.3 37.9 33.1 26 21.5
"""
y = jnp.array(table.split(), float)
month = jnp.arange(len(y))
times = month / 12  # years since the beginning of 1951
turn = 2 * jnp.pi * month / 12
X = jnp.stack([jnp.ones(len(y))] + [f(k * turn) for k in (1, 2, 3) for f in (jnp.cos, jnp.sin)], axis=1)


def unpack(v):
    names = ("slow", "length", "fast", "memory")
    return dict(place=v[:7], spread=v[7:12], shape=v[12]) | dict(zip(names, jnp.exp(v[13:])))


def gev(state, theta, data):
    return GeneralizedExtremeValueDistribution(data["place"] + state, data["scale"], theta["shape"])


def smoothed(v):
    """The two states given all months, for one choice of the settings."""
    s = unpack(v)
    climate = pss.MaternSDE(s["slow"] ** 2, s["length"], order=1)  # Matérn 3/2
    weather = pss.MaternSDE(s["fast"] ** 2, s["memory"], order=0)  # Matérn 1/2
    prior = pss.MarkovGPPrior(pss.SumSDE((climate, weather)), times)
    law = dict(place=X @ s["place"], scale=jnp.exp(X[:, :5] @ s["spread"]))
    swap = pss.ExpectationPropagationMarkov(evidence="ep", max_iter=80)
    return swap.fit(prior, DistLikelihood(gev, theta=dict(shape=s["shape"])), y, data=law)


def log_prior(v):
    s = unpack(v)
    normal = lambda x, middle, sd: -0.5 * jnp.sum(((x - middle) / sd) ** 2)
    season = normal(s["place"][0], 30, 10) + normal(s["place"][1:], 0, 10)
    season += normal(s["spread"][0], 0.7, 1) + normal(s["spread"][1:], 0, 0.5)
    sizes = sum(normal(s[k], 0, 1) + jnp.log(s[k]) for k in ("slow", "fast"))  # half-normal, in the logarithm
    spans = normal(jnp.log(s["length"] / 25), 0, 0.7) + normal(jnp.log(s["memory"] * 12 / 2), 0, 1)
    return season + normal(s["shape"], 0, 0.2) + sizes + spans


@jax.jit
@jax.value_and_grad
def loss(v):
    return -smoothed(v).log_marginal_approx - log_prior(v)


season = jnp.linalg.lstsq(X, y)[0]
start = jnp.concatenate([season, jnp.array([1.0, 0, 0, 0, 0, 0]), jnp.log(jnp.array([0.4, 25, 0.8, 2 / 12]))])
steps = np.array([0.3] * 7 + [0.1] * 5 + [0.05, 0.5, 0.5, 0.3, 0.5])  # how far each number may go at first


def scaled(z):
    value, slope = loss(start + steps * z)
    fine = np.isfinite(value) and np.isfinite(slope).all()
    return (float(value), steps * slope) if fine else (1e6, 0 * z)  # a month above the limit of its law


best = start + steps * minimize(scaled, np.zeros(17), jac=True, method="L-BFGS-B").x
s, fit = unpack(best), smoothed(best)
print(f"shape {s['shape']:.2f}, evidence {fit.log_marginal_approx:.1f}")
print(f"slow state {s['slow']:.2f} °C over {s['length']:.0f} years")
print(f"fast state {s['fast']:.2f} °C over {12 * s['memory']:.1f} months")

# the slow state alone: the months are now readings with a Gaussian error, so this is an ordinary GP
reading, error = fit.site_nat1 / fit.site_nat2, fit.site_nat2**-0.5
gap = jnp.abs(times[:, None] - times)
a = jnp.sqrt(3) * gap / s["length"]
slow = s["slow"] ** 2 * (1 + a) * jnp.exp(-a)
total = slow + s["fast"] ** 2 * jnp.exp(-gap / s["memory"]) + jnp.diag(error**2)
climate = slow @ jnp.linalg.solve(total, reading)
print("the slow state in June 1951, 1974 and 2022:", climate[jnp.array([5, 281, 857])].round(1))
```
:::

It takes about a minute. The best settings are one point, though, and the record leaves room around it. So I also drew 300 settings from their posterior:

| Setting | Best | Range, 90 % |
|---|--:|--:|
| shape $\xi$ | −0.25 | −0.37 to −0.18 |
| size of the slow state $s_u$ | 0.6 °C | 0.4 to 1.9 °C |
| memory of the slow state $\ell_u$ | 27 years | 13 to 84 years |
| size of the fast state $s_w$ | 1.1 °C | 1.1 to 1.7 °C |
| memory of the fast state $\ell_w$ | 1.1 months | 0.4 to 1.3 months |

The memory of the climate is hardly known, as in [8.3](#xev-gp-trend). 72 years are only two or three times 27 years, so there isn't much to learn it from. And the best point sits at the edge of the ranges for the fast state. A stronger weather with a shorter memory explains the record nearly as well, and there are many more ways to be there. So the ranges in this table and in the comparison with 10.1 come from the 300 settings. The figures of the two states and of July use the best one.

Do we need both states? The evidence says yes:

| States | Evidence, nats | Against none |
|---|--:|--:|
| none, only the season | −1878.7 | |
| fast | −1859.6 | +19.1 |
| slow | −1857.4 | +21.4 |
| both | −1848.7 | +30.1 |

(xev-markov-gp-step-5)=
### Step 5: Read the climate, and the next month

Uses [Step 4](#xev-markov-gp-step-4).

::::{figure}
:label: fig-xev-markov-gp-parts

:::{anywidget} figures/markov_gp.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "The slow state from 1951 to 2022 falls from minus 0.4 to minus 0.8 degrees in the early seventies and rises to plus 0.6 in 2022, inside a narrow band. The fast state jumps between minus 2 and plus 2 around zero. Behind them are the readings of the single months, scattered over ten degrees"
}
:::

The two states, and the readings that they come from.
::::

The slow state goes down until the early seventies, and from there it rises, by about 1.4 °C until 2022. Look at the dots behind it. Each reading is wrong by 1 or 2 °C or more, and still the band of the slow state is only ± 0.3 or 0.4 °C wide. That's what 864 readings do, once the season and the settings are fixed. If they aren't, the state can go up a bit and the mean of the season down, and nobody notices. Their sum is what we know, and that's the climate.

**The climate.** If the slow state moves all months, it also moves the hottest day of the year. With the season and the weather we can compute the law of the yearly maximum for any value of the slow state, and compare it with 10.1:

::::{figure}
:label: fig-xev-markov-gp-sharper

:::{anywidget} figures/markov_gp.mjs
:css: figures/start.css

{
  "figure": "sharper",
  "alt": "The location of the hottest day of the year from 1951 to 2072 with a 90 percent band, from all months or from the yearly maxima alone. With all months the band over the record is a third narrower, the curve dips in the seventies and ends at 42.7 degrees in 2022. After 2022 it opens and sinks slowly"
}
:::

The same quantity from twelve values a year, and from one.
::::

| | From every month | From one value a year ([10.1](#xev-random-walk)) |
|---|--:|--:|
| location in 1974 | 41.3 °C (40.9 to 41.7) | 41.5 °C (40.9 to 42.0) |
| location in 2022 | 42.7 °C (42.2 to 43.2) | 42.1 °C (41.5 to 43.2) |
| 100-year level in 2022 | 47.2 °C (46.6 to 47.8) | 47.0 °C (46.0 to 48.8) |
| width of the range, mean of 1951 to 2022: location | 0.8 °C | 1.2 °C |
| the same for the 100-year level | 1.1 °C | 2.5 °C |

The level gains more than the location. With 864 maxima in place of 72, the shape is better known, and the shape is what makes a 100-year level uncertain ([6.2](#xev-shape-prior)). That gain leans on [A1](#xev-markov-gp-a1), one shape for all months.

After 2022 the gain is gone: by 2072 the range is even wider than the walk's. The slow state goes back to its mean, slowly, over its 27 years or so. It's a GP with a flat mean, and I don't believe that part. If you want a forecast for 2072, put a line or a covariate under it, as in [10.1](#xev-random-walk-step-4).

**The next month.** For this one we need the fast state too. A hot June pushes it up, and by July about 40 % of the push is left. June 2022 had 42.6 °C. What if it had been different?

::::{figure}
:label: fig-xev-markov-gp-july

:::{anywidget} figures/markov_gp.mjs
:css: figures/start.css

{
  "figure": "july",
  "alt": "The range of the hottest day of July 2022 against the hottest day of June. The middle rises from 41.4 degrees after a June of 33 to 42.9 after one of 44, inside a band about six degrees wide"
}
:::

Turn the June of 2022, and see what the model expects of July.
::::

After a June of 33 °C, July passes 44 °C with a chance of 9 %, and after one of 43 °C with 27 %. That's a factor of three from one number. But the band is 6 °C wide in both cases. The July that came had 44.8 °C.

(xev-markov-gp-test)=
## Does it hold?

### Is the Gaussian good enough?

We replaced 864 curves by Gaussians, so let's check the sum. I drew 20,000 paths of the states from the approximation, and weighted each one by the true GEVs. That gives the exact evidence, with a small error of the sampling:

| Settings | Exact, by sampling | EP | Filter, one pass |
|---|--:|--:|--:|
| the best ones | −1848.66 ± 0.01 | −1848.66 | −1848.67 |
| a bit off | −1851.49 ± 0.01 | −1851.48 | −1851.49 |
| further off | −1873.30 ± 0.01 | −1873.30 | −1873.30 |

They agree to 0.02 nats, and differences between settings are worth ten times that and more. The last column is a surprise: it goes through the months *once*, matches a mean and a variance at each step, and never looks back. It's as good. We'll use that in [10.3](#xev-filtering).

### On the next month

I fitted the settings on the 30 years up to 1980, and then went month by month from January 1981 to October 2026. Before each month the model says what it expects, then it sees the month. That's 550 forecasts. More is better, and the season alone is the zero:

| States | Ahead of the season alone, nats |
|---|--:|
| fast | +28.6 ± 4.1 |
| slow | +59.6 ± 9.2 |
| both | +62.0 ± 9.0 |

(The errors come from whole years, since the months of a year aren't independent.) The slow state does most of the work here. The fast one adds 2.4 ± 2.4 nats to it, and that's little for 550 months. The weather's memory is real, the evidence is clear about it, but one month later there isn't much left to use.

And one thing doesn't fit. The months were hotter than the model's middle 58 % of the time, where 50 % would be right, and only 5 % of them were in its coldest tenth. The model runs behind the warming. Its season and its settings come from the years before 1981, and nothing in it says that the climate goes on rising. The season alone is much worse, with 71 %.

(xev-markov-gp-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-markov-gp-a1), one shape for all months | spring heat has another tail than summer heat | the 100-year level leans on months that never make the maximum | a shape with its own wave, or only the warm months |
| [A2](#xev-markov-gp-a2), all months move together | summers warm faster than winters | the range is narrow, and it's narrow around the wrong thing | a slow state for each season, or fit June to September alone |
| [A2](#xev-markov-gp-a2), no direction | something pushes the climate | the forecasts stay behind, as above | a covariate under the states ([7.1](#xev-warming)) |
| the Gaussians of step 3 | a likelihood with two tops, or a wall right where the state is | `fit.converged` is false, or the evidence is far from a sampled one | more damping, or draw the states with NUTS |

The second row is the price of this page. **The other months only help if they move as the summer does.** In this record the trends of the single months lie between 0.1 and 0.4 °C in ten years, and with their errors they fit one common value of 0.23. But the errors are about 0.1 °C each, so real differences of 0.1 or 0.2 could hide in there. I'd check that first in any other place.

(xev-markov-gp-which)=
## Which one to use

| You have | Take |
|---|---|
| one value a year, and a short record | a walk ([10.1](#xev-random-walk)), it has less to set |
| monthly or seasonal maxima | this page |
| the question "how hot will next month be?" | this page, with the fast state |
| thousands of steps, or steps of unequal length | a Markov GP: the cost grows with the number of steps, and gaps are only longer steps |
| counts in place of maxima | the same filter with a Poisson in place of the GEV |

If you remember one thing: **two states that you never see can be told apart if they forget at different speeds, and a GEV can go through a Kalman filter if you replace it where the state can be, not where the curve is highest.**

So far we looked back, from the end of the record. Next we stand in each year and look at what we knew then: [10.3](#xev-filtering).

(xev-markov-gp-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | hottest day of month $t$ | $\mathbb{R}$ | °C |
| $a_t$, $\sigma_t$ | location without the states, and scale, of the month in the calendar | $\mathbb{R}$, $\mathbb{R}_{>0}$ | °C |
| $\xi$ | shape, the same in all months | $\mathbb{R}$ | — |
| $\eta_t$ | the state, the sum of the two parts | $\mathbb{R}$ | °C |
| $u_t$, $w_t$ | the slow part and the fast part | $\mathbb{R}$ | °C |
| $s_u$, $s_w$ | their sizes, as standard deviations | $\mathbb{R}_{>0}$ | °C |
| $\ell_u$, $\ell_w$ | their memories, the lengthscales of the kernels | $\mathbb{R}_{>0}$ | years, months |
| $\Delta$ | time between two values | $\mathbb{R}_{>0}$ | months |
| $\rho$ | what is left of the fast state after one step | $(0, 1)$ | — |
| $\epsilon_t$ | the new weather of month $t$ | $\mathbb{R}$ | °C |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-drifting-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-drifting-heat). Source of the days: NOAA [@menne2012].
