---
title: "11.3 · One latent ODE shared by many stations"
subtitle: "Extremes and events · ODE-driven extremes"
short_title: "11.3 One ODE, many stations"
description: "41 Spanish weather stations follow one hidden curve, each with its own loading. We draw the curve with the energy balance of 11.2, with networks, and with a line. The trap: a hot year is hot everywhere, so 41 stations are far from 41 votes. Forget that, and the model is far too sure of the delay of the box: on made-up stations the 90 % range held the truth in 7 of 20 sets."
label: "xev-shared-ode"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "latent ODE", "energy balance", "loadings", "factor model", "hierarchical model", "partial pooling", "common shock", "spatial dependence", "neural ODE", "NumPyro", "NUTS", "AEMET", "Iberia", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  ODE: ordinary differential equation
  NUTS: no-U-turn sampler
  AEMET: the Spanish weather service
---

+++ {"part": "abstract"}

One record of maxima knows how much a place warmed, but not how late it answers to the forcing. So we ask 41 stations at once. They share one hidden curve, the box of 11.2, and each station has its own level and its own loading. At first sight it works: the delay, "2 to 89 years" for a typical station alone, becomes 29 years or more. But the model has a hole. A hot summer is hot in most of Spain, so the 41 stations tell the same story again and again. Put that into the model, as a push that hits all of them, and the delay is 9 years or more: it leans to long ones, but short ones are back in play. On made-up stations the first model holds the true delay in 7 of 20 sets, and the second one in 20. What the stations do for each other is modest: they pull in the ones with a strange record.

+++

(xev-shared-ode-problem)=
## The problem

In [11.2](#xev-energy-balance) one box of water, heated by the measured forcing, moved the location of the hottest day in Zaragoza. The record could say how large the answer is, and hardly anything about its delay. And the delay decides how much warming is still to come.

But the ocean doesn't care which city we look at. There's one planet, one forcing and one delay. If each station knows a little about it, 41 stations should know a lot, shouldn't they?

**Can many stations together learn what one can't?**

### Running example: 41 stations of AEMET

The hottest day of each year from 1950 to 2025 at the 41 stations of [9.2](#xev-intensity) that have at least 65 whole years. That's 2994 maxima, from the airport of Santander, 3 m above the sea, to a mountain pass at 1892 m.

::::{figure}
:label: fig-xev-shared-ode-gauges

:::{anywidget} figures/shared_ode.mjs
:css: figures/start.css

{
  "figure": "gauges",
  "alt": "A map of Spain with 41 dots, coloured by how much the location of the hottest day rose since 1950, between 1.5 and 5 degrees. Below, the yearly maxima of the chosen station, with the hidden curve running through them, flat until about 1980 and then rising"
}
:::

Tap a station. Then add the push of each year, which we'll meet in Step 2.
::::

(xev-shared-ode-idea)=
## The idea

**ELI5: tide gauges in one bay.** There are 41 tide gauges in a bay. The tide is the same for all of them, but in a narrow inlet it's twice as high as on the open beach. If you know the 41 factors, all gauges together tell you the tide very well. Now a ship goes by, and all 41 needles jump at the same moment. Did you see 41 waves? No, you saw one ship. If you count it 41 times, you'll be very sure of something wrong.

The tide is the *hidden curve*, the factor is the *loading* of a station, and the ship is a *hot summer*.

:::{prf:algorithm} One ODE for many stations
:label: xev-shared-ode-alg

**Input:** yearly maxima of many stations, gaps allowed, and the forcing.

1. Give each station a level and a loading on one hidden curve ([Step 1](#xev-shared-ode-step-1)).
2. Let a hot year push all stations at once ([Step 2](#xev-shared-ode-step-2)).
3. Choose what draws the curve: the box, a network, a line ([Step 3](#xev-shared-ode-step-3)).
4. Learn all of it together ([Step 4](#xev-shared-ode-step-4)).

**Output:** the curve, the delay, and a location for each station and year.
:::

(xev-shared-ode-model)=
## The model, piece by piece

(xev-shared-ode-step-1)=
### Step 1: One curve, 41 loadings

:::{prf:assumption} One hidden curve
:label: xev-shared-ode-a1
:enumerator: A1

$$
\mu_{s,t} = m_s + b_s\, z_t
$$

$z_t$ is the hidden curve in °C, zero on average, the same for all stations. $m_s$ is the level of station $s$, and $b_s$ its loading.
:::

In [10.4](#xev-region) the shared climate was a random walk, free to go anywhere, and each station drifted on its own next to it. Here the shared curve has to obey an ODE, and the stations may only differ in how strongly they follow it.

In oceanography you'd call $z$ the time series and $b$ the pattern of an EOF. The difference: here $z$ has to solve an ODE, and the noise is that of maxima.

There's a trap that all models of this kind have. Double $z$, halve all $b_s$, and nothing changes. So somebody has to fix the size:

:::{prf:assumption} The stations are alike
:label: xev-shared-ode-a2
:enumerator: A2

$$
b_s \sim \mathcal{N}(1, \omega^2), \qquad \omega \sim \mathcal{N}^{+}(0, 0.5^2)
$$

The typical station has a loading of one, and $\omega$ says how different they are.
:::

Now $z_t$ is "how much a typical station moved", and that's a number in °C that one can talk about. The $\omega$ does the second job: it's learned, and it pulls stations with a strange record towards the others. (That's called partial pooling, and chapter 12 is about it.)

(xev-shared-ode-step-2)=
### Step 2: A hot year is hot everywhere

Uses [Step 1](#xev-shared-ode-step-1).

The easy way is to say: given the curve, all numbers are independent. Then the log-likelihood is a sum over 2994 maxima. Let's check that. Take what the fitted law leaves unexplained, and compare each two stations:

::::{figure}
:label: fig-xev-shared-ode-left

:::{anywidget} figures/shared_ode.mjs
:css: figures/start.css

{
  "figure": "left",
  "alt": "820 grey dots, one for each two stations: the correlation of what is left against the distance. Without the push the mean is near 0.6 for close stations and stays above zero up to 900 km. With the push it is much closer to zero, still positive for close stations and slightly negative far away"
}
:::

If the stations were independent, the dots would lie around zero.
::::

They aren't independent at all. Without a push, two stations that are closer than 200 km have a correlation of 0.58. The heat of August 2003 or 2021 sat over the whole country. So I add a number per year:

:::{prf:assumption} A push for all
:label: xev-shared-ode-a3
:enumerator: A3

$$
\begin{aligned}
\mu_{s,t} &= m_s + b_s\, z_t + e_t \\
e_t &\sim \mathcal{N}(0, \kappa^2) \\
y_{s,t} &\sim \text{GEV}(\mu_{s,t}, \sigma_s, \xi)
\end{aligned}
$$

$e_t$ is the weather of the year $t$, the same for all stations (the shared weather of [10.4](#xev-region)). Given curve and push, the stations are independent. Each has its own scale, and all share one shape.
:::

::::{figure}
:label: fig-xev-shared-ode-push

:::{anywidget} figures/shared_ode.mjs
:css: figures/start.css

{
  "figure": "push",
  "alt": "A bar for each year from 1950 to 2025: how much the hottest day of all stations was above or below the curve. Most bars are between minus 2 and plus 2 degrees, with no trend"
}
:::

What is left for the weather of each year. The thin line is the 90 % range.
::::

The size of a push is $\kappa =$ 0.96 (0.84 to 1.11) °C. Look what that means for the curve. The mean of 41 *independent* stations would wobble by a few tenths of a degree from year to year. With the push it wobbles by $\kappa$, however many stations you add. **For the question "what does the whole country do?", 41 stations are about one good station.**

It's better now, but not perfect: close stations still have a correlation of 0.20, since a heatwave can sit over Andalusia and leave Galicia alone. More on that below.

(xev-shared-ode-step-3)=
### Step 3: What draws the curve?

Uses [Step 1](#xev-shared-ode-step-1).

- **The box** of [11.2](#xev-energy-balance). Two numbers for all stations: the rise since 1950, and the delay $\tau$.
- **A network**, as in [11.1](#xev-neural-ode). It learns the curve and knows no physics.
- **A line.** One number.

For the network I don't sample the 33 weights. I tried, and with 41 stations the chains got stuck: the data pin down the curve so well that the weights have to move along a thin, bent path. But I don't need the weights. I drew 20,000 networks from the prior of 11.1, solved the ODE of each, and looked at which shapes the curves are made of. **Two shapes hold 99.9 % of all the variance**, roughly a slope and a bend. So I sample the heights of these two shapes, with the same mean and spread as the networks have.

That also explains something from 11.1. There the network couldn't see a swing of 50 years. Now we know why: with that prior it's little more than a slope and a bend.

::::{figure}
:label: fig-xev-shared-ode-curve

:::{anywidget} figures/shared_ode.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The hidden curve from 1950 to 2025. The box is flat until about 1980 and then climbs. The network bends a little, the line does not. All rise by nearly 3 degrees, and with the push the 90 percent band is up to a degree wide"
}
:::

The curve that a typical station follows. Compare the box with and without the push.
::::

| Curve | Push | Rise 1950 to 2025, °C | Delay, years |
|---|---|--:|--:|
| box | yes | 2.9 (2.2 to 3.6) | 9 years or more |
| box | no | 3.0 (2.8 to 3.3) | 29 years or more |
| network | yes | 2.7 (2.0 to 3.4) | — |
| line | yes | 2.6 (1.9 to 3.3) | — |

(xev-shared-ode-step-4)=
### Step 4: Learn everything together

Uses [Step 1](#xev-shared-ode-step-1), [Step 2](#xev-shared-ode-step-2) and [Step 3](#xev-shared-ode-step-3).

The rest of the priors: levels $\mathcal{N}(37.5, 5^2)$, log-scales round a common middle that is learned too, one shape $\mathcal{N}(0, 0.2^2)$, pushes with $\kappa \sim \mathcal{N}^{+}(0, 2^2)$. The rise and the delay have the priors of 11.2.

There are 41 levels, 41 loadings, 41 scales, 76 pushes and a handful of numbers on top. NUTS does it in about a minute. In pyrox-xtreme the table of all locations is one call: `assemble_nonstationary_gev_fields` takes the levels, the loadings and the curve, and gives back year by station.

:::{dropdown} Code: 41 stations on one box, with and without the push

To keep it short, the log-scales have a fixed prior here. The stations are made up, so you know the truth: a delay of 12 years, a rise of 3 °C and pushes of 1 °C.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import assemble_nonstationary_gev_fields, gev_log_prob
from scipy.stats import genextreme

jax.config.update("jax_enable_x64", True)

# the forcing from 1750 to 2025, W/m². Source: Indicators of Global Climate Change 2025, CC BY 4.0
URL = "https://raw.githubusercontent.com/ClimateIndicator/data/0f2765d/data/base/effective_radiative_forcing/ERF_best_aggregates.csv"
F = jnp.asarray(pd.read_csv(URL, index_col=0)["total"].to_numpy())
YEARS, STATIONS = 76, 41


def box(F, tau):
    """R of τ dR/dt = F − R, as in 11.2."""
    k = jnp.exp(-1 / tau)

    def step(r, pair):
        now, then = pair
        r = r * k + now * (1 - k) + (then - now) * (1 - tau * (1 - k))
        return r, r

    return jnp.append(0.0, jax.lax.scan(step, 0.0, (F[:-1], F[1:]))[1])


def hidden(rise, tau):
    """The curve that all stations share, °C: zero on average."""
    r = box(F, tau)[-YEARS:]
    return rise * (r - r.mean()) / (r[-1] - r[0])


# made-up stations: a delay of 12 years, a rise of 3 °C, and pushes of 1 °C that hit all of them
rng = np.random.default_rng(2)
level, loading = rng.normal(38, 3, STATIONS), rng.normal(1, 0.3, STATIONS)
push = rng.normal(0, 1, YEARS)
truth = level + loading * np.asarray(hidden(3.0, 12.0))[:, None] + push[:, None]
y = genextreme.rvs(0.2, loc=truth, scale=1.3, random_state=rng)  # scipy's shape has the other sign


def model(y, together):
    rise = numpyro.sample("rise", dist.Normal(0, 3.75))
    log_tau = numpyro.sample("log_tau", dist.Uniform(0.0, jnp.log(100.0)))
    apart = numpyro.sample("apart", dist.HalfNormal(0.5))  # how different the stations are
    with numpyro.plate("station", STATIONS):
        level = numpyro.sample("level", dist.Normal(37.5, 5))
        loading = numpyro.sample("loading", dist.Normal(1, apart))
        log_scale = numpyro.sample("log_scale", dist.Normal(0.4, 0.5))
    shape = numpyro.sample("shape", dist.Normal(0, 0.2))
    # (year, station): one column per station, each with its own loading on the same curve
    loc, scale, shape = assemble_nonstationary_gev_fields(
        level, loading, log_scale, shape, hidden(rise, jnp.exp(log_tau))
    )
    if together:  # a hot year is hot everywhere
        size = numpyro.sample("size", dist.HalfNormal(2))
        with numpyro.plate("year", YEARS):
            push = numpyro.sample("push", dist.Normal(0, size))
        loc = loc + push[:, None]
    numpyro.factor("y", gev_log_prob(y, loc, scale, shape).sum())


one = jnp.array(1.0)
start = dict(rise=one, log_tau=2 * one, apart=0.3 * one, shape=-0.05 * one, size=0.5 * one)
start |= dict(level=y.mean(0), loading=jnp.ones(STATIONS), log_scale=jnp.log(y.std(0)), push=jnp.full(YEARS, 1e-3))
for together in (False, True):
    nuts = NUTS(model, init_strategy=init_to_value(values=start), target_accept_prob=0.85)
    run = MCMC(nuts, num_warmup=400, num_samples=600, progress_bar=False)
    run.run(jax.random.PRNGKey(0), y, together)
    s = run.get_samples()
    print("with the push" if together else "without the push")
    for name, v in (("  rise, °C", s["rise"]), ("  delay, years", jnp.exp(s["log_tau"]))):
        low, high = np.quantile(v, [0.05, 0.95])
        print(f"{name}: {low:.1f} to {high:.1f}")
```

It prints a delay of 2.2 to 3.7 years without the push and 3.1 to 36.1 with it, and a rise of 2.6 to 3.1 °C and 2.3 to 3.6 °C. The truth is 12 years and 3 °C, so the first model misses the delay and is very sure about it. That's one made-up set. Change the seed and the ranges move a lot: with seed 0 even the second model misses the 12 years. So don't judge from one, there are 20 sets [below](#xev-shared-ode-test).
:::

A station with a gap is no problem: a year without a number adds nothing to the sum.

(xev-shared-ode-results)=
## What the stations say together

### About the delay

::::{figure}
:label: fig-xev-shared-ode-delay

:::{anywidget} figures/shared_ode.mjs
:css: figures/start.css

{
  "figure": "delay",
  "alt": "Bars over the delay from 1 to 100 years on a log axis. Without the push all chance lies beyond about 25 years. With the push a low row of bars starts near 2 years, and most of the chance is beyond 50"
}
:::

First without the push, then with it.
::::

Without the push you'd write a nice sentence: "the maxima of 41 stations show that the climate answers with a delay of 29 years or more". With the push it's 9 years or more. It leans to the long side, 75 % of the chance lies beyond 50 years, but a short delay isn't out any more. And the upper end is again only where my prior stops.

What it means for the future: if the forcing stays where it is, a typical station still gets 3.3 (0.7 to 4.3) °C until 2075. The model without the push says 3.2 (2.3 to 3.9), and it's too sure.

### About each station

::::{figure}
:label: fig-xev-shared-ode-moved

:::{anywidget} figures/shared_ode.mjs
:css: figures/start.css

{
  "figure": "moved",
  "alt": "41 rows, one for each station, sorted by how much the location rose since 1950. Orange: each station on its own, spread from about 1 to 5 degrees. Blue: all together, pulled towards the mean of nearly 3 degrees, between 1.5 and 5"
}
:::

How much the location rose. Tap a row for its name.
::::

Alone, the middle values of the stations go from 0.7 to 5.0 °C, together from 1.5 to 4.8. The odd ones are pulled in, since the model thinks that a part of the spread is just luck of a record. Don't expect more than that. The range of a typical station is 2.1 °C wide alone and 2.0 together, because nearly all of what's unsure now sits in the curve they share.

Do high stations warm more than the low ones, near the coast and in the plains? I'd have thought so. The 26 stations above 100 m rose by 0.06 (−0.23 to 0.36) °C more than those below. So the maxima don't show it.

(xev-shared-ode-test)=
## Does it hold?

### On stations whose truth I know

I made 20 sets of 41 stations with the gaps of the real ones, a delay of 12 years, a rise of 3 °C and pushes of 1 °C. Then I fitted both models to each:

| Model | Delay: middle, and typical 90 % range | Holds 12 years | Rise: typical 90 % range, °C | Holds 3 °C |
|---|--:|--:|--:|--:|
| with the push | 16, 6 to 49 years | 20 of 20 | 2.3 to 3.5 | 17 of 20 |
| without | 9, 6 to 13 years | 7 of 20 | 2.6 to 3.2 | 10 of 20 |

A 90 % range should hold the truth in about 18 of 20 sets. The model without the push fails, and it fails *quietly*. The curve goes nicely through the data, the 41 real stations give an R-hat of 1.00, and the range is wrong. (NUTS does hint at trouble: 16 of the 20 made-up fits had a few divergent steps, and none with the push.) With the push the range is wide, and it holds the truth at least as often as it should. But that's the best case. These stations were made with exactly the push that the model knows, and the real weather also has heatwaves of one region.

### On years that nobody had seen

I fitted all laws until 2000 and asked about 2001 to 2025. There are two ways to ask. "What will this station see?" is one number at a time. "What will the *whole country* see?" is all stations of a year at once:

| Curve | Push | One station at a time, nats per number | All stations at once, nats |
|---|---|--:|--:|
| box | yes | −1.99 | −1773 |
| box | no | −1.98 | −1899 |
| network | yes | −2.27 | −1757 |
| line | yes | −1.98 | −1738 |
| each alone | no | −2.04 | — |

(Higher is better. "Each alone" is the box of 11.2, fitted to each station separately.)

For one station at a time the box and the line are equal, and the push doesn't help. Sharing gains a little over each station alone. The network is worse there, though it does well on all stations at once. For all at once the push is worth 126 nats. If you insure all of Spain, or run its power grid, that's the column you want, because the bad year comes for all stations together.

And among the curves with a push, the line is ahead of the box, by 35 nats. And the box had help: it was told the measured forcing of 2001 to 2025, which nobody knew in 2000. So on this record the physics doesn't buy a better forecast. What the physics buys is the "what if" of [11.2](#xev-energy-balance-step-4).

(xev-shared-ode-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-shared-ode-a1), one curve | the coast follows the sea and the interior the dry soil | leftovers of one region that drift | two curves, or a local departure for each station ([10.4](#xev-region)) |
| [A2](#xev-shared-ode-a2), loadings round one | a few stations behave in a very different way | $\omega$ grows until nothing is shared | a law with long tails for $b_s$, or groups |
| [A3](#xev-shared-ode-a3), one push for all | a heatwave covers a region only | close stations stay correlated, as they do here | a push that is a map, with a length ([chapter 13](#xev-ch13)) |
| [A3](#xev-shared-ode-a3), the same shape | coast and mountains have different tails | too many years above the 100-year level at some stations | a shape for each station, pulled together ([chapter 12](#xev-ch12)) |

The third one is real, as we saw. Five stations are less than 30 km from another one with a longer record, three of them around Madrid, and they share more than the push of the country. So I left those five out and fitted again: a delay of 6 years or more and a rise of 2.8 (2.1 to 3.5) °C, against 9 years or more and 2.9 (2.2 to 3.6) with all 41. So one number per year is a rough picture of the weather, but it's enough to get rid of most of the false certainty.

(xev-shared-ode-which)=
## Which one to use

| You want | Take |
|---|---|
| how much each station warmed | the shared curve with loadings, if you want odd records pulled in. It isn't much sharper |
| the chance of a bad year for all of them | the push, always |
| the delay of the climate | not maxima, not even of 41 stations. The globe since 1850 rules out the short delays and little more, so the heat in the sea too ([11.2](#xev-energy-balance-step-3)) |
| a map between the stations | [chapter 13](#xev-ch13) |

If you remember one thing: **for what they share, 41 stations are nearly one station, and a model that doesn't know that will be very sure and wrong.**

That's the end of this chapter. We've let the location follow an ODE that was learned, one that was written down, and one that was shared. The data were always the same kind, one number a year, and they could check the size of the answer but not how it works inside.

(xev-shared-ode-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_{s,t}$ | the hottest day of year $t$ at station $s$ | $\mathbb{R}^{76 \times 41}$, with gaps | °C |
| $\mu_{s,t}$ | location of the GEV | $\mathbb{R}^{76 \times 41}$ | °C |
| $\sigma_s$, $\xi$ | scale of a station, and the shape of all | $\mathbb{R}_{>0}^{41}$, $\mathbb{R}$ | °C, — |
| $z_t$ | hidden curve, zero on average | $\mathbb{R}^{76}$ | °C |
| $m_s$ | level of a station | $\mathbb{R}^{41}$ | °C |
| $b_s$ | loading of a station | $\mathbb{R}^{41}$ | — |
| $\omega$ | how different the loadings are | $\mathbb{R}_{>0}$ | — |
| $e_t$ | push of a year on all stations | $\mathbb{R}^{76}$ | °C |
| $\kappa$ | size of the pushes | $\mathbb{R}_{>0}$ | °C |
| $\tau$ | delay of the box | $\mathbb{R}_{>0}$ | years |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-forced-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-forced-heat). The stations are from AEMET, and the forcing is from the Indicators of Global Climate Change 2025 (CC BY 4.0) [@igcc2025data].
