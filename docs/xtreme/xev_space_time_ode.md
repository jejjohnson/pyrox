---
title: "22.5 · What the ground remembers"
subtitle: "Extremes and events · space-time events"
short_title: "22.5 A latent ODE in space and time"
description: "In February 2012 Portugal burned after a dry winter, and a rate that knows only today's weather expected half of the fires. We give each place two stores of water that rain fills and dry air empties, written as an ODE that nobody can see. It's fitted from the fires alone. It gains 0.14 nats a fire on hidden years. Six running means do as well and a small neural ODE a little better, so the reason to write a law isn't the score."
label: "xev-space-time-ode"
date: "2026-12-31"
keywords: ["latent ODE", "neural ODE", "space-time point process", "water balance", "wildfire", "fuel moisture", "vapour pressure deficit", "ERA5", "Portugal", "diffrax", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

In [22.1](#xev-space-time-rate) the rate looked at the weather of the day, and in the dry February of 2012 it was far too low. Here each place gets a store of water: rain fills it, thirsty air empties it. That's an ODE, and nobody measures its state, so we fit it through the fires. **In February and March 2012, 2,369 fires came. The weather of the day expects 1,177, and with two stores it's 2,082.** The model never saw that year. Over all hidden years the stores add 0.14 nats a fire. Six running means, made by hand, add just as much. A neural ODE adds a little more, 0.05, with 227 numbers where the law has 51. What the law gives you is something to ask questions of.

+++

(xev-space-time-ode-problem)=
## The problem

It's 25 February 2012 again, the Saturday of [22.1](#xev-space-time-rate-problem). 83 fires started, and the rate with the weather of the day expected 27. The air was dry for February, and that's why the rate rose from the usual 9 to 27. But the winter before was special too: north of 41° N, December to February brought 89 mm of rain, and a middling winter 279 mm. **The ground knew that, and our rate didn't.**

So we need a memory. One way is to add the rain of the last three days, of the last ten and of the last thirty, and see what helps. But dry air empties the ground faster than damp air, so in August three days are a long time, and in January they're nothing. No fixed window can say that. A law can.

The mixed layer of the ocean has the same problem. Its temperature today isn't in the heat flux of today. You add up the fluxes, and what is lost depends on what is there.

### Running example: a store of water under each box

We use the fires and the weather of [22.1](#xev-space-time-rate): 193 boxes of 0.25°, 5,478 days, and 68,922 fires.

::::{figure}
:label: fig-xev-space-time-ode-store

:::{anywidget} figures/space_time_ode.mjs
:css: figures/start.css

{
  "figure": "store",
  "alt": "Three charts over the year 2005 for one place: the rain of each day, the thirst of the air, and the water in a store that the rain fills and the air empties. With a high loss the store is empty a few days after each rain. With a low loss it fills over the winter and lasts into the summer"
}
:::

Lose 90 % on a dry day, and then only 5 %.
::::

A store with a fast loss is like the grass: wet after a shower, and dry two days later. One with a slow loss is like the soil and the thick wood.

(xev-space-time-ode-idea)=
## The idea

**ELI5: a sponge in the sun.** Rain fills it. The sun and the wind empty it, and a full sponge loses more than a nearly dry one. If you want to know if it burns, don't ask about today's weather. Ask how wet the sponge is. You can't see the sponge, but you know the rain and the sun of every day, so you can work it out.

:::{prf:algorithm} A rate that listens to a hidden state
:label: xev-space-time-ode-alg

**Input:** the events, and the weather of each place and day.

1. Write a law for the state: what fills it, and what empties it ([Step 1](#xev-space-time-ode-step-1)).
2. Solve it for each place, day by day ([Step 2](#xev-space-time-ode-step-2)).
3. Let the rate depend on the state ([Step 3](#xev-space-time-ode-step-3)).
4. Fit the numbers of the law and of the rate together, from the events alone ([Step 4](#xev-space-time-ode-step-4)).

**Output:** the rate, and a state for each place and day that nobody measured.
:::

(xev-space-time-ode-model)=
## The model

(xev-space-time-ode-step-1)=
### Step 1: The law of the store

$W$ is the water in the store at one place, in mm. Rain $r$ fills it. The thirst of the air $v$ (the vapour pressure deficit, in hPa) empties it, and in proportion to what is left:

$$
\frac{\mathrm{d}W(\mathbf{s}, t)}{\mathrm{d}t} = r(\mathbf{s}, t) - \kappa\, v(\mathbf{s}, t)\, W(\mathbf{s}, t)
$$ (xev-space-time-ode-eq-ode)

$\kappa$ is the only number of the law: the part that a day and a hPa take. At 25 hPa and $\kappa = 0.02$ half of the water is gone after 1.4 days, and at 3 hPa after 12. **The memory gets its length from the weather.**

Each place has its own store, and all have the same law. Water doesn't run from box to box. Space comes in through the weather alone.

:::{prf:assumption} One law for all places
:label: xev-space-time-ode-a1
:enumerator: A1

$\kappa$ is the same in Minho and in the Alentejo, for pine and for grass.
:::

(xev-space-time-ode-step-2)=
### Step 2: Solve it, a day at a time

Our weather is one number for each day. If rain and thirst are even over the day, then the law has an exact step from midnight to midnight:

$$
\begin{aligned}
W_{d+1} &= W_d\, e^{-k_d} + r_d\, \frac{1 - e^{-k_d}}{k_d} \\
k_d &= \kappa\, v_d
\end{aligned}
$$ (xev-space-time-ode-eq-step)

So you need no solver at all, only a loop over the days (`jax.lax.scan`). We checked it against diffrax over 200 days: the two differ by less than 0.002 mm. For a law without an exact step you'd use diffrax, as in [17.4](#xev-latent-ode).

(xev-space-time-ode-step-3)=
### Step 3: What the water does to the rate

$$
\begin{aligned}
\log \lambda(\mathbf{s}, t) &= \log \lambda_0(\mathbf{s}, t) \\
&\quad - \sum_{j} a_j \log\!\Big(1 + \frac{W_j(\mathbf{s}, t)}{W_{0j}}\Big)
\end{aligned}
$$ (xev-space-time-ode-eq-rate)

$\lambda_0$ has all the terms of [22.1](#xev-space-time-rate): the map, the clock for each place, and the thirst, the wind and the rain of the day. $W_0$ is the water that starts to matter, and $a$ is how strongly it pulls the rate down. We take two stores, a quick one and a slow one, and that's six new numbers.

::::{figure}
:label: fig-xev-space-time-ode-two

:::{anywidget} figures/space_time_ode.mjs
:css: figures/start.css

{
  "figure": "two",
  "alt": "The water in the two stores over 2005 on a log axis, and below it the factor that they put on the rate. In summer both stores are almost empty and the factor is near 1. After each rain it drops, and it comes back within days in summer and within weeks in winter"
}
:::

Look at the summer, and at the first rain of the autumn.
::::

:::{dropdown} Code: find the store from the fires

A made country with two sides, and storms that hit one or the other. Nobody sees the water. You can run it without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.distributions import InhomogeneousSpatioTemporalPP

jax.config.update("jax_enable_x64", True)
box, half = RectangularDomain.from_size([100.0, 100.0]), 50.0  # km
days, year = 200, TemporalDomain(0.0, 200.0)

# made weather: storms that hit the west or the east, and air that gets thirstier
rng = np.random.default_rng(0)
rain = jnp.asarray(rng.exponential(12.0, (days, 2)) * (rng.random((days, 2)) < 0.15))  # mm a day
thirst = jnp.linspace(5.0, 25.0, days)  # hPa


def water(loss):
    """dW/dt = rain - loss * thirst * W, solved exactly from midnight to midnight   [day side]."""

    def one_day(w, weather):
        rain, out = weather[0], loss * weather[1]
        w = w * jnp.exp(-out) - rain * jnp.expm1(-out) / out
        return w, w

    return jax.lax.scan(one_day, jnp.zeros(2), (rain, thirst))[1]


def fires(level, pull, loss, most):
    dry = -pull * jnp.log1p(water(loss) / most)

    def log_rate(s, t):
        return level + dry[jnp.clip(jnp.int32(t), 0, days - 1), jnp.int32(s[..., 0] > half)]

    return InhomogeneousSpatioTemporalPP(
        log_rate, box, year, lambda_max=jnp.exp(level), n_integration_points=8192, max_candidates=9000
    )


seen = fires(-6.0, 1.5, 0.02, 2.0).sample(jax.random.key(1))
kept = np.asarray(seen[2])
places, times, mask = seen[0][kept], seen[1][kept], seen[2][kept]
print(kept.sum(), "fires")


def model(places, times, mask):
    level = numpyro.sample("level", dist.Normal(-6.0, 3.0))
    pull = numpyro.sample("pull", dist.HalfNormal(2.0))
    loss = numpyro.sample("loss", dist.LogNormal(jnp.log(0.03), 1.0))
    most = numpyro.sample("most", dist.LogNormal(jnp.log(3.0), 1.0))
    numpyro.factor("fires", fires(level, pull, loss, most).log_prob((places, times, mask)))


chain = MCMC(NUTS(model), num_warmup=200, num_samples=200, progress_bar=False)
chain.run(jax.random.key(2), places, times, mask)
for name, truth in (("pull", 1.5), ("loss", 0.02), ("most", 2.0)):
    low, mid, high = np.quantile(chain.get_samples()[name], [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.3f} ({low:.3f} to {high:.3f}), and {truth} made the record")
```

`n_integration_points` matters here. The rate jumps from day to day, so the integral needs many points over the 200 days.
:::

(xev-space-time-ode-step-4)=
### Step 4: Fit it from the fires

The likelihood is the one of [22.1](#xev-space-time-rate-step-4), and nothing in it knows the water. JAX takes the gradient through the 5,478 daily steps, and a quasi-Newton search (L-BFGS) finds all numbers together.

| | Quick store | Slow store |
|---|--:|--:|
| loss $\kappa$, for each day and hPa | 0.125 | 0.017 |
| half of the water gone, in a middling January (4.5 hPa) | 1.2 days | 9 days |
| the same in a middling August (24 hPa) | 6 hours | 1.8 days |
| water that starts to matter, $W_0$ | 0.8 mm | 1.2 mm |
| pull on the rate, $a$ | 1.72 | 0.43 |

Don't take these for measured soil. If we fit on 2001 to 2005 alone the losses are 0.161 and 0.020, and on 2006 to 2010 they're 0.086 and 0.009. **So a quick and a slow one come out both times, and the losses are good to about a factor of two.** The water that starts to matter isn't pinned down: for the slow store it's 2.5 mm in one half and 0.25 mm in the other.

::::{figure}
:label: fig-xev-space-time-ode-back

:::{anywidget} figures/space_time_ode.mjs
:css: figures/start.css

{
  "figure": "back",
  "alt": "The factor on the rate in the days after 10 millimetres of rain, for three levels of thirst. At 25 hectopascal half of the rate is back after 2 days, at 10 after 5 days, and at 3 after 17 days"
}
:::

Compare dry air with damp air.
::::

After 10 mm of rain, half of the rate is back in 2 days at 25 hPa, in 5 days at 10 hPa and in 17 days at 3 hPa. A middling August day has 24 hPa, and a January day 4.5. **So the same shower protects the ground for two days in August and for more than a week in January.** That's what a fixed window can't do.

(xev-space-time-ode-test)=
## Does it hold?

### On hidden years

As before, we fit on 2001 to 2010 and score on the 17,495 fires of 2011 to 2015. The stores never see a fire of these years, only the rain and the thirst.

::::{figure}
:label: fig-xev-space-time-ode-springs

:::{anywidget} figures/space_time_ode.mjs
:css: figures/start.css

{
  "figure": "springs",
  "alt": "Fires in February and March of five hidden years. In 2012 came 2,369, the weather of the day expects 1,177 and the two stores 2,082. In 2013 came 47 against 266 and 107, in 2014 came 160 against 528 and 355"
}
:::

The dry one is 2012, the wet ones are 2013 and 2014.
::::

In early 2012 the stores expect 12 % fewer fires than came, and the weather of the day alone 50 % fewer. After the wet winters of 2013 and 2014 it goes down, and that's right too, though not far enough. In 2015 the stores do worse. On 25 February 2012 alone, 83 fires came. The weather of the day expects 27, and with the stores it's 56.

One caution: we thought of the stores *because* of early 2012. So that spring isn't a clean test. The gain over all five years, further down, is the fairer one.

Now sort all hidden boxes and days by what the stores say, from wet to dry, and count:

::::{figure}
:label: fig-xev-space-time-ode-sorted

:::{anywidget} figures/space_time_ode.mjs
:css: figures/start.css

{
  "figure": "sorted",
  "alt": "Expected fires over the ones that came, in ten groups from the wettest ground to the driest. The weather of the day expects 3 to 4 times as many as came in the two wettest groups. With the stores all but the wettest group lie between 0.8 and 1.1"
}
:::

The blue line should be at × 1, too.
::::

In the wettest tenth the weather of the day expects 3.4 times as many fires as came, once both have the right total. It can't know that it rained the day before. The stores get nine of the ten groups about right. In the wettest one they overdo it: 31 expected, and 56 came.

### Do you need the law?

A law is only one way to remember. So we give the same weather to two rivals:

- **Six memories by hand.** Running means of rain and of thirst, that forget over 3, 10 and 30 days. They go into the rate as six more slopes, and the two stores have six numbers as well.
- **A neural ODE.** Two stores again, but a small network decides what goes in and out, from the store and the weather of the day. It has 227 numbers in all, and the law has 51. We train it five times and take the mean rate. How many steps it takes, 138 out of 200, is chosen on 2009 and 2010, and then it's trained again on all ten years.

::::{figure}
:label: fig-xev-space-time-ode-ladder

:::{anywidget} figures/space_time_ode.mjs
:css: figures/start.css

{
  "figure": "ladder",
  "alt": "Scores against the two stores in nats a fire. The weather of the day is 0.14 behind and one store 0.02. Six memories are 0.01 ahead, and the range holds zero. The neural ODEs are 0.05 ahead, and theirs doesn't"
}
:::

Look at when, and then at where.
::::

| Model | Nats a fire over the weather of the day | Against two stores |
|---|--:|--:|
| one store | 0.12 (0.07 to 0.17) | −0.02 (−0.04 to −0.01) |
| **two stores** | **0.14 (0.09 to 0.21)** | |
| six memories by hand | 0.15 (0.09 to 0.22) | +0.01 (−0.03 to 0.04) |
| five neural ODEs | 0.20 | +0.05 (0.02 to 0.09) |

**The past matters, and most of it is in one store with three numbers.** But the law isn't better than six running means: that's a tie, and for *where* the means are even a little ahead (0.015, 0.009 to 0.022). And the networks beat the law, by about a third of what the stores gained. They see the heat and the wind too when they fill and empty, and our law only sees rain and thirst.

Why have a law, then? It isn't the score. It's that you can ask it things: how long does a shower protect, how dry is it now against a usual February, what if the summer were 5 hPa thirstier? The numbers have names. For a forecast and nothing else, start with the running means: they're a line of code and need no search. If the last 0.05 is worth it to you, train the networks.

The networks weren't told that rain fills and dry air empties. The five runs differ only in their random start, and each one alone is ahead of the two stores, by 0.03 to 0.08. But it took us three tries. With smaller steps the training wasn't done after 200 of them, and the network lost clearly. Then we forgot to give it 2009 and 2010 back after the choice, and it was a tie. **If a neural ODE loses to your law, look at its training before you believe it.**

### What's left

The level is still off, as in [22.1](#xev-space-time-rate-test): with the stores the model expects 28,195 fires in the hidden years, and 17,495 came. Dry ground doesn't explain why there are fewer fires now. And the gain is almost all in *when* (0.139 of the 0.144). *Where* the fires are, given the day, is hardly any clearer. Something moves over the map that isn't in the weather, and in [22.6](#xev-space-time-gp) we let the fires themselves say what it is.

(xev-space-time-ode-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-space-time-ode-a1), one law for all places | sand and clay, pine and grass | misses in one region, always on the same side | $\kappa$ or $W_0$ that depend on the land |
| the weather is even over the day | thunderstorms in the evening | days with rain and fire at once | hourly weather, and a solver |
| water stays in its box | rivers, snow | a store that's empty while the ground is wet | a store for snow, water that runs |
| the store is empty at the start | you begin in winter | the first weeks are wrong, and ours are too: we start on 1 January 2001, with the fires | start months before the first event |
| the state is water | people burn after a dry spell because it's allowed again | the pull is strongest in the season of burning | don't read $W$ as soil moisture, compare it with a measured one |

The last row matters. We call it water because we wrote the law that way. The fires only say that something which behaves like this goes with their rate.

(xev-space-time-ode-which)=
## Which one to use

| You want | Use |
|---|---|
| a good score, quickly | running means of several lengths |
| the best score | several neural ODEs, trained with care |
| a number you can explain, or a *what if* | the law, with an exact step |
| a law where you don't know the terms | a neural ODE, but with a simple law beside it |
| a state that events themselves change | [22.3](#xev-etas) |
| something hidden that you can't drive with data | a field, [22.6](#xev-space-time-gp) |

If you remember one thing: **when the past matters, first write down what fills the memory and what empties it. Then check it against a running mean.**

(xev-space-time-ode-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $W_j(\mathbf{s}, t)$ | the water in store $j$ | $\mathbb{R}_{\ge 0}$ | mm |
| $r(\mathbf{s}, t)$ | rain | $\mathbb{R}_{\ge 0}$ | mm/day |
| $v(\mathbf{s}, t)$ | the thirst of the air, at its driest hour | $\mathbb{R}_{\ge 0}$ | hPa |
| $\kappa_j$ | the loss | $\mathbb{R}_{>0}$ | 1/(day hPa) |
| $W_{0j}$, $a_j$ | the water that starts to matter, and the pull on the log rate | $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, — |
| $\lambda(\mathbf{s}, t)$, $\lambda_0$ | the rate, and the one without the stores | $\mathbb{R}_{>0}$ | 1/(km² day) |

The logarithms of $\kappa$ and $W_0$ have wide normal priors (a spread of 2) round 0.05 and 0.01, and round 3 and 30 mm. The pulls have the prior of the slopes in 22.1. The stores start empty on 1 January 2001. A state that nobody sees, with a network for its law, is what people call a latent ODE [@rubanova2019]; here the law is written by hand.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-fires-by-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-fires-by-day). The fires are ICNF's record, from [Central de Dados](https://github.com/centraldedados/incendios) (public domain). The weather is ERA5 [@hersbach2020], from the open copy of Open-Meteo.
