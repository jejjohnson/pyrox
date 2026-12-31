---
title: "22.6 · A field that remembers"
subtitle: "Extremes and events · space-time events"
short_title: "22.6 A space-time GP intensity"
description: "In the summer of 2014 the fires stayed away for weeks, and our weather doesn't explain it. We put a smooth field over space and time on the log rate and let it learn from each day's misses, like the update in ocean forecasting. One day ahead it gains 0.39 nats a fire on five hidden years, and 94 percent of the days fall inside a 90 percent range. A running mean by hand does as well, but its ranges are too narrow."
label: "xev-space-time-gp"
date: "2026-12-31"
keywords: ["space-time Cox process", "Gaussian process", "Kalman filter", "variational inference", "Matérn", "data assimilation", "wildfire", "Portugal", "pyrox-ssm", "ERA5"]
---

+++ {"part": "abstract"}

The best rate so far knows the place, the season, the weather and the water in the ground, and it still expects 61 % too many fires in the hidden years. Here a Gaussian process in space and time learns from the misses, day by day. **On 10 July 2014 the rate says 28 fires, the field says 7, and 9 came.** One day ahead it adds 0.39 nats a fire over five hidden years, and after a month 0.08 is left (0.00 to 0.18). You get the same gain if you multiply the rate by what came over what was expected, near by and in the last few days. What only the field has is an honest range: 94 % of the days are inside its 90 % range, against 84 % for the running mean and 58 % for the rate alone.

+++

(xev-space-time-gp-problem)=
## The problem

It's the evening of 9 July 2014, and you have to say how many fires will start tomorrow. The rate of [22.5](#xev-space-time-ode) knows the place, the season, the weather and the water in the ground. It says 28. But in June it expected 271 fires, and 109 came. In the first nine days of July it expected 86, and 24 came. Do you still say 28?

You don't know *why* there are so few. Nothing in your data tells you. But you know *that* there are few, and that they've been few for weeks. **A miss that lasts is information, even if nobody can explain it.** On 10 July 2014, 9 fires started.

You've seen this in ocean forecasting. The model has the Gulf Stream too far north, and that lasts for weeks. Nobody waits until the physics is fixed. You compare the forecast with the altimeter every day, and carry the difference into the next one. **That's what we do here, with fires in the place of the altimeter.** The difference is a field: smooth in space, and it fades with time.

### Running example: the fires that the weather can't explain

It's the record of [22.1](#xev-space-time-rate): 193 boxes of 0.25° and 5,478 days. The rate to start from is that of [22.5](#xev-space-time-ode), with the map, the clocks, the weather of the day and the two stores of water. Is there anything left? Take the fires that came, minus the ones expected, and see if two boxes are off together. (The rate is 61 % too high over the hidden years. So for this one figure we tell it their sum, or every box would be off together for that reason alone.)

::::{figure}
:label: fig-xev-space-time-gp-left

:::{anywidget} figures/space_time_gp.mjs
:css: figures/start.css

{
  "figure": "left",
  "alt": "What two boxes share beyond the rate against their distance, one day apart. Without the field it falls from 1.11 in the same box to 0.68 next door, 0.37 at 80 to 160 kilometres and zero beyond 300. With the field it is 0.21 in the same box and near zero for all others"
}
:::

Switch to a week later.
::::

Look at the blue line first. If a box had more fires than expected yesterday, it has more today as well, and so do the boxes around it, up to 160 km away. (Zero would mean that yesterday's miss says nothing.) Beyond 300 km there's nothing. A week later more than half of it is still there. So something is missing from the rate that is as large as a region and lasts longer than a week. The orange line is what's left once the field has done its work: nothing between boxes, and some of it inside the same box.

(xev-space-time-gp-idea)=
## The idea

**ELI5: a friend who's always late.** The timetable says 6 o'clock. Your friend came 20 minutes late on Monday, and 25 on Tuesday. For Wednesday you don't throw the timetable away. You add 20 minutes to it. And if they were punctual for a month, you go back to the timetable. How fast you change your mind is the memory. If their sister is late too, you learn from her as well: that's the reach.

:::{prf:algorithm} A field in space and time on top of a rate
:label: xev-space-time-gp-alg

**Input:** a rate for each box and day, and the events so far.

1. Add a smooth field to the log rate, with a reach in space and a memory in time ([Step 1](#xev-space-time-gp-step-1)).
2. Hold it at a few places, so that a day needs small matrices ([Step 2](#xev-space-time-gp-step-2)).
3. Go through the days: guess today's field from yesterday's, then correct it with today's events ([Step 3](#xev-space-time-gp-step-3)).
4. Choose reach, memory and strength by how well each day was guessed from the days before ([Step 4](#xev-space-time-gp-step-4)).

**Output:** a forecast for the next days that knows the misses of the last ones, with a range.
:::

(xev-space-time-gp-model)=
## The model

(xev-space-time-gp-step-1)=
### Step 1: A field on the log rate

$$
\log \lambda(\mathbf{s}, t) = \log \lambda_0(\mathbf{s}, t) + c + f(\mathbf{s}, t)
$$ (xev-space-time-gp-eq-field)

$\lambda_0$ is the rate of 22.5 and $f$ is a Gaussian process with mean zero. The shift $c = -\tfrac{1}{2} \sum \sigma^2$ is there so that $e^{c + f}$ is 1 on average. In [21.3](#xev-lgcp) it lived on a map. Now it also lives in time, and its covariance is a product:

$$
\begin{aligned}
&\operatorname{Cov}\big(f(\mathbf{s}, t), f(\mathbf{s}', t')\big) \\
&\quad = \sigma^2\, m\!\left(\frac{\lVert \mathbf{s} - \mathbf{s}' \rVert}{\ell}\right) e^{-|t - t'| / \tau}
\end{aligned}
$$ (xev-space-time-gp-eq-cov)

$m$ is the Matérn-3/2 correlation, $\ell$ the reach, $\tau$ the memory, and $\sigma$ the strength.

::::{figure}
:label: fig-xev-space-time-gp-made

:::{anywidget} figures/space_time_gp.mjs
:css: figures/start.css

{
  "figure": "made",
  "alt": "A made field on the map of Portugal, drawn from its covariance, with sliders for the reach, the memory and the day"
}
:::

Give it a long reach and a short memory, and then the other way round.
::::

One pair of reach and memory isn't enough for fires. What lasts a few days, a season or many years has its own. So $f$ is a sum of three such parts. We start them at 4, 40 and 700 days, and the fit moves them.

:::{prf:assumption} The field forgets at the same pace everywhere
:label: xev-space-time-gp-a1
:enumerator: A1

Reach and memory are the same in the north and in the south, in January and in August.
:::

(xev-space-time-gp-step-2)=
### Step 2: Hold it at a few places

A GP over 193 boxes and 5,478 days is a covariance with a million rows. Two things make it small.

**Time.** The covariance $e^{-|t-t'|/\tau}$ is the one of a process that only needs its last value. So we go from day to day, as in [10.2](#xev-markov-gp), and never look further back.

**Space.** We hold each part at 22 spots, 80 km apart, and read it in the boxes between them:

$$
\begin{aligned}
f(\mathbf{s}, d) &\approx \boldsymbol{\phi}(\mathbf{s})^\top \mathbf{z}_d \\
\mathbf{z}_{d+1} &= e^{-1/\tau}\, \mathbf{z}_d + \sqrt{1 - e^{-2/\tau}}\; \boldsymbol{\varepsilon}_d
\end{aligned}
$$ (xev-space-time-gp-eq-state)

$\mathbf{z}_d$ has 22 numbers a part, so 66 in all, and $\boldsymbol{\varepsilon}_d$ are normal. The weights $\boldsymbol{\phi}(\mathbf{s})$ come from the covariance (`PlaceFeatures` in `pyrox_ssm`). Between the spots the field loses a bit of its variance, so the mean of $e^{c + f}$ is 0.92 over the boxes and not 1. And a field that reaches less far than the spots are apart would be lost between them, so look at $\ell$ after the fit.

(xev-space-time-gp-step-3)=
### Step 3: Guess, then correct

It's the loop of a Kalman filter. Overnight the field fades a bit and gets less sure. In the evening the fires of the day pull it towards what they say. Counts aren't normal, so there's no closed form. We look for the normal law $q = \mathcal{N}(\mathbf{m}, \mathbf{S})$ that is closest to the exact answer, with a few steps of Newton's method each day:

$$
\begin{aligned}
\max_{\mathbf{m}, \mathbf{S}}\;\; &\mathbb{E}_q\big[\log p(\mathbf{y}_d \mid \mathbf{z})\big] \\
&- \mathrm{KL}\big(q \,\|\, \mathcal{N}(\mathbf{m}_d, \mathbf{P}_d)\big)
\end{aligned}
$$ (xev-space-time-gp-eq-newton)

$\mathbf{y}_d$ are the counts of the day in the 193 boxes, and $\mathbf{m}_d$, $\mathbf{P}_d$ are the guess from the day before.

There's a trap here, and we fell into it. The simpler way is Laplace's: take the best field, and put it into the rate. But the mean of $e^f$ isn't $e^{\mathbb{E}[f]}$. It's $e^{\mathbb{E}[f] + \operatorname{var}(f)/2}$, and where the fires say little, the variance is large. Our first filter ignored that. It made up for it with a level that was far too low, and forecasts for the next month lost a third of the fires. The variational step has the variance in it.
 Each box also gets a push of its own on each day, a gamma factor with mean 1. It has no neighbours and no memory, and without it one village with ten small fires would pull the whole field.

:::{dropdown} Code: a filter for a field of counts

A made country with 64 boxes and 200 days. You can run it without the data.

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from gaussx_linalg import cholesky, solve_matrix
from pyrox_ssm import PlaceFeatures

jax.config.update("jax_enable_x64", True)

reach = kl.Matern(nu=1.5, lengthscale=40.0)  # how alike two places are, 40 km
grid = lambda n: jnp.stack(jnp.meshgrid(*2 * [(jnp.arange(n) + 0.5) * 100 / n]), -1).reshape(-1, 2)
boxes, spots = grid(8), grid(4)  # 64 boxes in a country of 100 km, 16 spots that hold the field
size, memory, rate = 1.0, 5.0, 0.3  # of the field in the log, in days, and fires in a box and day
phi = size * PlaceFeatures(reach, spots)(boxes)  # [box spot]
keep = jnp.exp(-1 / memory)
one = jnp.eye(len(spots))

# a made record: the field walks, and each box draws its fires
rng = np.random.default_rng(0)
state, days = rng.standard_normal(16), 200
counts = []
for _ in range(days):
    state = keep * state + jnp.sqrt(1 - keep**2) * rng.standard_normal(16)
    counts.append(rng.poisson(rate * np.exp(phi @ state)))
counts = jnp.asarray(np.array(counts))


def day(yesterday, y):
    """Guess today's field from yesterday's, note the forecast, then learn from today's fires."""
    m, P = yesterday
    m, P = keep * m, keep**2 * P + (1 - keep**2) * one
    forecast = rate * jnp.exp(phi @ m + 0.5 * jnp.sum((phi @ P) * phi, 1))
    root = cholesky(lx.MatrixLinearOperator(P, lx.positive_semidefinite_tag)).as_matrix()
    z, S = m, P
    for _ in range(6):  # the normal law that is closest to what the guess and the fires say
        mean = rate * jnp.exp(phi @ z + 0.5 * jnp.sum((phi @ S) * phi, 1))
        curve = (phi.T * mean) @ phi
        told = lx.MatrixLinearOperator(one + root.T @ curve @ root, lx.positive_semidefinite_tag)
        S = root @ solve_matrix(told, root.T)  # the inverse of (P⁻¹ + curve), without inverting P
        z = m + S @ (phi.T @ (y - mean) + curve @ (z - m))
    return (z, S), forecast


_, forecast = jax.lax.scan(day, (jnp.zeros(16), one), counts)

# nats a fire over a rate that never changes
level = counts.mean()
score = lambda r: (counts * jnp.log(r) - r).sum() / counts.sum()
print(f"{int(counts.sum())} fires in {days} days")
print(f"the field gains {score(forecast) - score(jnp.full(counts.shape, level)):.2f} nats a fire, one day ahead")
busy = forecast > jnp.quantile(forecast, 0.9)
print(f"the tenth with the highest forecast has {counts[busy].sum() / counts.sum():.0%} of the fires")
```
:::

(xev-space-time-gp-step-4)=
### Step 4: Reach and memory from the fires

Each day the filter says how likely the fires were before it saw them. The product over the days of 2001 to 2010 is the evidence, and we take the numbers with the highest one, with wide priors on their logarithms. (It's an approximation. Each day adds a lower bound, given the guess from the day before.)

| Part | Strength $\sigma$ | Reach $\ell$ | Memory $\tau$ |
|---|--:|--:|--:|
| days | 0.43 | 178 km | 3 days |
| weeks | 0.96 | 75 km | 60 days |
| years | 2.48 | 648 km | 1,576 days |

The first two make sense. The third is odd: a strength of 2.48 in the logarithm is a factor of 12. Don't read it like that. Its memory is 4.3 years, and ten years hold only about two of those. From day to day it's mostly the step that counts, $\sigma \sqrt{2 / \tau} = 0.09$. **A strength of 3.5 with a memory of 8.6 years has the same step, and its evidence is even 4 nats higher.** The evidence is nearly flat in this direction, and the search stopped somewhere on it. You can't learn a memory from two of its lengths.

The reach of 75 km is shorter than the 80 km between the spots, so finer spots might find a shorter one. We saw that in [21.3](#xev-lgcp), where the reach changed with the mesh.

::::{figure}
:label: fig-xev-space-time-gp-parts

:::{anywidget} figures/space_time_gp.mjs
:css: figures/start.css

{
  "figure": "parts",
  "alt": "The middle value of each part over the country in the hidden years. The part of days stays near 1 with short jumps, the part of weeks swings between a half and two, and the part of years is near 1 in March 2012, below a half for most of the later years, and lowest in the winters of 2013 and 2014"
}
:::

The three parts have the same axis.
::::

The slowest part doesn't sit still over a year. It stands near × 0.16 in winter and near × 0.37 in summer. In winter few fires come, so it's less sure of itself then. And it stays below 1 nearly all the time, because the rate expects too many.

(xev-space-time-gp-test)=
## Does it hold?

### Tomorrow

Everything is fitted on 2001 to 2010. Then the filter goes on through the hidden years. For each day it knows the fires up to the evening before, and the weather of the day itself.

::::{figure}
:label: fig-xev-space-time-gp-field

:::{anywidget} figures/space_time_gp.mjs
:css: figures/start.css

{
  "figure": "field",
  "alt": "Two maps for 10 July 2014. The field is far below 1 nearly everywhere, most of all in the north-west, and the forecast on the right is pale. 9 fires came, the rate alone expected 28, and with the field it is 7"
}
:::

The left map is what the misses of the last weeks say.
::::

::::{figure}
:label: fig-xev-space-time-gp-tomorrow

:::{anywidget} figures/space_time_gp.mjs
:css: figures/start.css

{
  "figure": "tomorrow",
  "alt": "Fires a day in a hidden year as dots, with the rate without the field and with it, and its 90 percent range. In the summer of 2012 the rate without the field is far above the dots, and the one with the field goes through them"
}
:::

Look at the summer of 2012, and then at 2014.
::::

| Year | Came | Without the field | With it, one day ahead |
|---|--:|--:|--:|
| 2011 | 4,945 | 6,014 | 4,830 |
| 2012 | 4,373 | 6,569 | 4,514 |
| 2013 | 3,812 | 6,101 | 3,658 |
| 2014 | 1,065 | 3,669 | 1,108 |
| 2015 | 3,300 | 5,842 | 3,301 |

That's no miracle: the field sees each day's fires in the evening, so it can't be wrong for long. The harder test is the range of each single day. **94 % of the 1,826 days are inside the 90 % range of the field. For the rate without it, taken as a Poisson law, it's 58 %.** So the field is a bit too careful, and the rate far too sure.

### And next month?

::::{figure}
:label: fig-xev-space-time-gp-ladder

:::{anywidget} figures/space_time_gp.mjs
:css: figures/start.css

{
  "figure": "ladder",
  "alt": "The gain over the rate of 22.5, for forecasts 1, 3, 7 and 30 days ahead. The field gains 0.39, 0.32, 0.27 and 0.08 nats a fire, and a running mean by hand 0.38, 0.32, 0.27 and 0.08"
}
:::

Go from tomorrow to a month ahead.
::::

The misses of today help for weeks, but less and less. (The weather is taken as known, so that's not a real forecast for a month.)

The rival in green is as simple as it gets. Take what came over what was expected, near by (20 km) and lately (5 days), and multiply. Its three numbers are chosen on the known years. **It's a tie at every lead.** For tomorrow the field is 0.006 nats ahead (−0.004 to 0.017): it's a bit better at *when*, and the running mean at *where*.

So why a GP? Because of the range. Put a Poisson law on the running mean, and its 90 % range holds 84 % of the days. The field's holds 94 %, since it knows how unsure it is. And it tells you *what* is off: something that lasts days or months, a valley or half the country.

And do you need three parts?

| Parts | Tomorrow | In 30 days |
|---|--:|--:|
| one (44 days, 132 km) | 0.38 (0.30 to 0.49) | 0.12 (0.06 to 0.19) |
| two | 0.39 (0.30 to 0.49) | 0.15 (0.08 to 0.24) |
| three | 0.39 (0.30 to 0.50) | 0.08 (0.00 to 0.18) |

The evidence of the known years likes three parts best, by 45 nats over two. On the hidden years the third one brings nothing for tomorrow, and a month ahead it seems to hurt. That's the part whose numbers we couldn't learn. **For fires, one part does nearly all the work.**

### What's still left

In the same box, a day later, the misses still go together (0.21, and it was 1.11). That's smaller than the spots can see. It can be a village that burns its scrub for a few days, or a fire that starts the next one. A field can't tell these apart, as we saw in [21.3](#xev-lgcp). For that you need a model where events make events, like [22.3](#xev-etas).

(xev-space-time-gp-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-space-time-gp-a1), the same pace everywhere | misses last longer in winter than in summer | ranges that are right over the year and wrong in one season | a field for each season |
| the spots are close enough | the reach comes out shorter than their distance | misses left inside a box | more spots, or a [mesh](#xev-lgcp) |
| you know yesterday's fires | the reports come in a week later | the gain of 7 days and not of 1 | score the lead that you really have |
| the record holds many memories | $\tau$ is as long as the record | an odd strength, and evidence that likes it | a random walk with one number, or fix $\tau$ |
| the field is a cause | you change something and want to know what it does | nothing | the field says *that*, not *why* |

(xev-space-time-gp-which)=
## Which one to use

| You want | Use |
|---|---|
| a number for tomorrow | the rate, times a running mean of came over expected |
| a range for tomorrow | the field |
| to see where and for how long a model is off | the field, and look at its map |
| next year | [22.5](#xev-space-time-ode), and don't trust the level |
| fires that start fires | [22.3](#xev-etas) |

If you remember one thing: **when a model is wrong in the same direction for weeks, put that into tomorrow's forecast. Start with a running mean, and take the field when you need to know how sure you are.**

(xev-space-time-gp-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $f(\mathbf{s}, t)$ | the field on the log rate | $\mathbb{R}$ | — |
| $\sigma$, $\ell$, $\tau$ | strength, reach and memory of a part | $\mathbb{R}_{>0}$ | —, km, days |
| $c$ | the shift that keeps the mean rate | $\mathbb{R}$ | — |
| $\mathbf{z}_d$ | the field at the spots on day $d$ | $\mathbb{R}^{66}$ | — |
| $\boldsymbol{\phi}(\mathbf{s})$ | the weights from the spots to a place | $\mathbb{R}^{66}$ | — |
| $\mathbf{m}_d$, $\mathbf{P}_d$ | the guess for day $d$ | $\mathbb{R}^{66}$, $\mathbb{R}^{66 \times 66}$ | — |
| $\mathbf{y}_d$ | the fires of day $d$ in each box | $\mathbb{N}^{193}$ | — |

The gamma push of a box and day has the shape 4.9, so its variance is 0.21. The priors on the logarithms of $\sigma$, $\ell$, $\tau$ and of the shape have a spread of 1, round the numbers where the search starts. A process like this one, a Poisson process whose log rate is a Gaussian process, is called a log-Gaussian Cox process. The range of a day comes from 1,000 draws of the field, the pushes and the counts.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-fires-by-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-fires-by-day). The fires are ICNF's record, from [Central de Dados](https://github.com/centraldedados/incendios) (public domain). The weather is ERA5 [@hersbach2020], from the open copy of Open-Meteo.
