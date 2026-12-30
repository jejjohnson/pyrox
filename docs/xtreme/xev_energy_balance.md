---
title: "11.2 · An energy-balance ODE drives the location"
subtitle: "Extremes and events · ODE-driven extremes"
short_title: "11.2 An energy balance"
description: "One box of water on a stove: the measured forcing since 1750 heats it, and it takes its time. The hottest days of Zaragoza follow the box. We look at what the maxima can say about the box and what they can't, why the globe has to help, and what a delay that nobody knows does to three futures. The test: in all of Iberia, against a plain line, on hidden years, and on made-up records with a known delay."
label: "xev-energy-balance"
date: "2026-12-30"
keywords: ["extreme values", "non-stationary GEV", "energy balance", "radiative forcing", "climate feedback", "heat capacity", "response time", "ordinary differential equation", "identifiability", "volcanoes", "committed warming", "scenarios", "NumPyro", "NUTS", "Zaragoza", "Iberia", "E-OBS", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  ODE: ordinary differential equation
  NUTS: no-U-turn sampler
  E-OBS: daily maps of Europe, made from the readings of weather stations
---

+++ {"part": "abstract"}

In 11.1 a network learned how fast the hottest days move, and it knew no physics. Now we write the physics down: one box of water, heated by the measured forcing, that loses more heat the warmer it gets. Its answer comes with a delay, and the location of the GEV follows the box. For Zaragoza this explains the record about as well as a line, or a little better: −152.3 nats against −153.4. The maxima say how large the answer is, but hardly anything about the delay: 4 years or more. The temperature of the globe since 1850 knows more. And the delay is what counts for the future. If the forcing stopped growing today, the location would still rise by 0.2 °C until 2075 if the delay is 3 years, and by 4.2 °C if it's 60. The past looks nearly the same for both.

+++

(xev-energy-balance-problem)=
## The problem

In [11.1](#xev-neural-ode) we learned the tendency of the location with a network. It worked, but it had no idea *why* the summers get hotter. So it can't answer the questions that people ask: what if the CO₂ stops growing? What did the volcanoes do?

In [7.1](#xev-warming) we let the location follow the measured temperature of the globe. That's physics, but borrowed: for the future you need somebody to tell you the temperature of the globe.

Here we go one step back, to what *drives* the temperature. It's the **radiative forcing**: how many watts more go into each square metre than come out, before the planet has warmed up. It's known since 1750, year by year [@igcc2025data].

**Can we go from the forcing to the hottest day of the year with one equation?**

### Running example: The hottest day of the year in Zaragoza

The cell of Zaragoza in the E-OBS maps, 1950 to 2025 [@cornes2018]. I took it and not Madrid because the choice between a box and a line is more interesting here. For Madrid a line is enough, as we saw in 11.1. To be fair, there is a map of all 997 cells [further down](#xev-energy-balance-map).

::::{figure}
:label: fig-xev-energy-balance-record

:::{anywidget} figures/energy_balance.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "The highest temperature of every day in Zaragoza from 1950 to 2025 in grey, with the hottest day of each year in black. With the box, a band runs flat until about 1980 and then climbs. With the line it climbs all the time"
}
:::

Every day, the hottest day of each year, and three laws for the location.
::::

Compare the box with the line. The box stands still until about 1980 and then climbs. That's not something I put in by hand. It's in the forcing.

(xev-energy-balance-idea)=
## The idea

**ELI5: a pot on the stove.** You turn the stove up. The water doesn't jump to a new temperature, it creeps there, and a big pot creeps longer than a small one. At the same time the pot loses heat to the kitchen, more and more the hotter it gets, so at some point it stops. If you know how you turned the knob, and how big the pot is, you know the temperature of the water at any time. And if you leave the knob where it is, the water *still* gets warmer for a while.

The knob is the *forcing*, the pot is the *ocean*, and the kitchen is *space*.

:::{prf:algorithm} A GEV that follows an energy balance
:label: xev-energy-balance-alg

**Input:** yearly maxima, and the forcing of each year.

1. Solve the box for a delay ([Step 1](#xev-energy-balance-step-1)).
2. Let the location follow it ([Step 2](#xev-energy-balance-step-2)).
3. Put a prior on the delay, better one from the globe ([Step 3](#xev-energy-balance-step-3)).
4. Write down a future of the forcing, and solve on ([Step 4](#xev-energy-balance-step-4)).

**Output:** a location for each year, past and future, and what is known about the delay.
:::

(xev-energy-balance-model)=
## The model, piece by piece

(xev-energy-balance-step-1)=
### Step 1: One box

:::{prf:assumption} One box of heat
:label: xev-energy-balance-a1
:enumerator: A1

$$
C \frac{\mathrm{d} T}{\mathrm{d} t} = F(t) - \lambda T
$$

$T$ is the warming of the globe since 1750 in °C, $F$ the forcing in W/m², $C$ the heat capacity of the box, and $\lambda$ says how much more heat goes back to space for each degree.
:::

On the left is what the box stores. On the right is what comes in minus what goes out. If you've written a heat budget of the mixed layer, you know this equation: it's the same one, for the whole planet.

Divide by $\lambda$ and it gets simpler. With the delay $\tau = C / \lambda$ and $R = \lambda T$:

$$
\tau \frac{\mathrm{d} R}{\mathrm{d} t} = F(t) - R
$$ (xev-energy-balance-eq-delay)

**Units check.** $C$ is in W yr/(m² °C) and $\lambda$ in W/(m² °C), so $\tau$ is in years ✓. $R$ is in W/m², like $F$: it's the part of the forcing that the box has already answered.

$R$ runs after $F$, and $\tau$ says how far behind. For $\tau \to 0$ it's the forcing itself.

This ODE needs no solver. Between two years I take the forcing as a straight line, and then the step is exact:

$$
\begin{aligned}
k &= e^{-1 / \tau} \\
R_{t+1} &= k\, R_t + (1 - k)\, F_t \\
&\quad + \big(1 - \tau (1 - k)\big)\,(F_{t+1} - F_t)
\end{aligned}
$$ (xev-energy-balance-eq-step)

::::{figure}
:label: fig-xev-energy-balance-stove

:::{anywidget} figures/energy_balance.mjs
:css: figures/start.css

{
  "figure": "stove",
  "alt": "Above, the forcing since 1750: small until 1900, with deep short dips after volcanoes, then a steep climb to 3.3 watts per square metre. The answer of the box is a smooth curve that lags behind it. Below, the temperature of the globe as dots since 1850, and the box on top"
}
:::

Above the forcing and the box, below the globe. Move the delay.
::::

Two things to try:

- **A delay of 1 year.** The box jumps with each volcano. The globe didn't cool that much after Krakatoa (1883) or Pinatubo (1991).
- **A delay of 100 years.** The volcanoes are gone, and the box has only felt a part of today's forcing. All the rest is still to come.

(xev-energy-balance-step-2)=
### Step 2: The location follows the box

Uses [Step 1](#xev-energy-balance-step-1).

:::{prf:assumption} The hottest days follow the globe
:label: xev-energy-balance-a2
:enumerator: A2

$$
\begin{aligned}
\mu_t &= \mu_0 + \beta\, T_t \\
y_t &\sim \text{GEV}(\mu_t, \sigma, \xi)
\end{aligned}
$$

A degree more on the globe moves the location of Zaragoza by $\beta$ degrees. The years are independent once $\mu_t$ is known.
:::

How many of these numbers can the maxima tell us? Put $T = R / \lambda$ in:

$$
\mu_t = \mu_0 + \frac{\beta}{\lambda}\, R_t(\tau)
$$ (xev-energy-balance-eq-known)

:::{prf:observation} Three numbers, not four
:label: xev-energy-balance-known

$\beta$, $\lambda$ and $C$ only show up as $\beta / \lambda$ and $\tau = C / \lambda$. Double $\beta$, $\lambda$ and $C$ and no maximum changes. So the record can teach us $\mu_0$, $\beta / \lambda$ and $\tau$, and never the feedback of the planet.
:::

If you give each of them its own prior and look at the posterior, you'll get a nice number for $\lambda$. It's your prior.

Numbers like $\beta / \lambda$ are hard to have an opinion on, and they change with $\tau$. So I use the same trick as before and ask for something in degrees: $a$, how much the location rose from 1950 to 2025. With $r_t$ the box, shifted and scaled so that it's zero on average and rises by one over the record:

$$
\begin{aligned}
\mu_t &= m + a\, r_t(\tau) \\
m &\sim \mathcal{N}(37.5, 4^2) \\
a &\sim \mathcal{N}(0, 3.75^2)
\end{aligned}
$$ (xev-energy-balance-eq-prior)

That's the same belief as for the line of [8.1](#xev-linear-trend): 0.5 °C in ten years, up or down. So the box and the line can be compared fairly. For $\tau$ I say nothing, each delay from 1 to 100 years is as likely as the others (on a log axis).

(xev-energy-balance-step-3)=
### Step 3: What do we know about the delay?

Uses [Step 1](#xev-energy-balance-step-1) and [Step 2](#xev-energy-balance-step-2).

::::{figure}
:label: fig-xev-energy-balance-delay

:::{anywidget} figures/energy_balance.mjs
:css: figures/start.css

{
  "figure": "delay",
  "alt": "Bars over the delay from 1 to 100 years on a log axis. After Zaragoza alone the bars are low at 1 year and rise slowly towards 100. After the globe they are zero below 4 years, with one hump near 10 years and another one beyond 60"
}
:::

The chance of each delay, before and after the data.
::::

From Zaragoza alone: 4 years or more, and the upper end is only where my prior stops. The record says "not 1 or 2 years" and not much more.

Look at one delay at a time and you see why:

::::{figure}
:label: fig-xev-energy-balance-alone

:::{anywidget} figures/energy_balance.mjs
:css: figures/start.css

{
  "figure": "alone",
  "alt": "Eleven curves for the location, one for each delay from 1 to 100 years. From 1950 to 2025 they nearly lie on top of each other. After 2025 they fan out: with a short delay the location stops at once if the forcing stays, with a long delay it climbs on"
}
:::

For each delay the best level and size. Then change what the forcing does after 2025.
::::

Until 2025 all curves go through the dots in nearly the same way. In these 75 years the forcing mostly went up, and a late answer to something that goes up looks like a smaller, prompt answer. A larger $\beta / \lambda$ makes up for a longer $\tau$. **You can only see a delay when the knob turns quickly.** The volcanoes do turn it quickly. But unless the box is very quick, they move the hottest day by half a degree or less, and it scatters by more than one.

So ask somebody who knows more. The globe has 176 years, and its temperature jumps by 0.1 °C from one year to the next and not by 2. I fitted the same box to the yearly temperature of the globe since 1850 [@vose2021], with noise that remembers the year before, and no opinion on $1/\lambda$. It says 5 to 82 years, so it cuts off the short delays.

Put both together and there are two humps: one near 10 years, and one beyond 60 that ends only where my prior ends. A quick box that answers weakly and a slow box that answers strongly both fit. One number can't describe that, so I won't quote a middle. How high the second hump is depends on my prior for $1/\lambda$, too. That both are there doesn't.

:::{dropdown} How deep is that box?

The globe also gives us $1/\lambda$, so $C = \tau \lambda$ is a real amount of water. One metre of sea stores 0.13 W yr/(m² °C), and the sea covers 71 % of the globe.

| Delay | $1/\lambda$, °C per W/m² | $C$, W yr/(m² °C) | Metres of sea |
|--:|--:|--:|--:|
| 4 | 0.44 | 9 | 100 |
| 12 | 0.54 | 22 | 240 |
| 30 | 0.68 | 44 | 480 |
| 100 | 1.32 | 76 | 820 |

The mixed layer is some 50 to 100 metres deep. So the box is the mixed layer *plus* a part of what is below. That's a hint that one box is a compromise: the real ocean has a fast answer of a few years on top, and a slow one of centuries below [@geoffroy2013transient].
:::

:::{dropdown} Code: a box, a GEV, and `assemble_nonstationary_gev_fields`

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import assemble_nonstationary_gev_fields

jax.config.update("jax_enable_x64", True)

# the hottest day of each year in the cell of Zaragoza, 1950 to 2025, °C. Source: E-OBS 34.0e
y = jnp.array([
    38.96, 39.60, 38.63, 36.62, 37.18, 36.43, 37.47, 39.10, 38.54, 37.54, 35.64, 38.71, 37.14, 37.26, 38.25, 40.23,
    38.63, 39.75, 39.22, 38.34, 36.59, 37.50, 33.70, 37.72, 38.18, 38.18, 37.61, 34.72, 42.09, 38.23, 37.32, 38.95,
    41.40, 40.69, 38.37, 38.27, 37.98, 41.06, 38.05, 38.83, 38.82, 39.03, 37.88, 39.17, 41.84, 40.27, 38.86, 36.30,
    39.03, 38.71, 37.84, 40.06, 37.99, 39.31, 39.57, 41.54, 39.30, 38.40, 37.62, 41.68, 42.30, 40.49, 41.38, 37.39,
    38.16, 43.14, 40.76, 39.72, 39.02, 42.83, 40.50, 42.73, 42.39, 42.77, 41.22, 42.42,
])  # fmt: skip
# the forcing from 1750 to 2025, W/m². Source: Indicators of Global Climate Change 2025, CC BY 4.0
URL = "https://raw.githubusercontent.com/ClimateIndicator/data/0f2765d/data/base/effective_radiative_forcing/ERF_best_aggregates.csv"
F = jnp.asarray(pd.read_csv(URL, index_col=0)["total"].to_numpy())


def box(F, tau):
    """R of τ dR/dt = F − R, exact for a forcing that is straight between two years."""
    k = jnp.exp(-1 / tau)

    def step(r, pair):
        now, then = pair
        r = r * k + now * (1 - k) + (then - now) * (1 - tau * (1 - k))
        return r, r

    return jnp.append(0.0, jax.lax.scan(step, 0.0, (F[:-1], F[1:]))[1])


def model(y):
    log_tau = numpyro.sample("log_tau", dist.Uniform(0.0, jnp.log(100.0)))
    r = box(F, jnp.exp(log_tau))[-len(y) :]
    r = (r - r.mean()) / (r[-1] - r[0])  # zero on average, and one more at the end than at the start
    m = numpyro.sample("m", dist.Normal(37.5, 4))
    a = numpyro.sample("a", dist.Normal(0, 3.75))
    scale = numpyro.sample("scale", dist.HalfNormal(5))
    shape = numpyro.sample("shape", dist.Normal(0, 0.2))
    # one station: (year, station) with one column
    fields = assemble_nonstationary_gev_fields(m[None], a[None], jnp.log(scale)[None], shape, r)
    law = GeneralizedExtremeValueDistribution(*(v[:, 0] for v in fields))
    numpyro.sample("y", law, obs=y)


# start from the law that stands still: a random start can put a maximum above the ceiling
start = init_to_value(values=dict(log_tau=jnp.array(2.0), m=y.mean(), a=jnp.array(0.0), scale=y.std(), shape=jnp.array(0.01)))
run = MCMC(NUTS(model, init_strategy=start), num_warmup=1000, num_samples=4000, progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
s = run.get_samples()
for name, v in (("delay, years", np.exp(s["log_tau"])), ("rise since 1950, °C", s["a"])):
    low, middle, high = np.quantile(v, [0.05, 0.5, 0.95])
    print(f"{name}: {middle:.1f} ({low:.1f} to {high:.1f})")
```

It runs in under a minute and prints a delay of 30.3 years (3.9 to 89.7) and a rise of 3.7 °C (2.5 to 4.8).
:::

(xev-energy-balance-step-4)=
### Step 4: Three futures

Uses [Step 1](#xev-energy-balance-step-1), [Step 2](#xev-energy-balance-step-2) and [Step 3](#xev-energy-balance-step-3).

Now the box pays off. Write down what the forcing by people does until 2075, and solve on:

- **It goes on**, as fast as in the last ten years, to 6.7 W/m².
- **It stays** where it is, at 3.2.
- **It halves**, along a straight line, to 1.7.

These are made up, so that you see what the box does with them. They're no forecasts and none of the scenarios of the IPCC. The sun and the volcanoes stay at their mean of the last ten years.

::::{figure}
:label: fig-xev-energy-balance-futures

:::{anywidget} figures/energy_balance.mjs
:css: figures/start.css

{
  "figure": "futures",
  "alt": "The location and the 100-year level of Zaragoza from 1950 to 2075, with 90 percent bands. If the forcing goes on they climb steeply. If it stays they climb slowly. If it halves they turn round. The bands open widely after 2025"
}
:::

With what Zaragoza and the globe say together.
::::

| The forcing | Location in 2075, °C | 100-year level in 2075, °C | Still to come after 2025, °C |
|---|--:|--:|--:|
| goes on | 46.8 (44.1 to 50.6) | 51.1 (48.4 to 55.1) | 5.7 (3.9 to 9.2) |
| stays | 42.2 (40.9 to 46.4) | 46.6 (45.1 to 50.7) | 1.1 (0.5 to 5.0) |
| halves | 40.1 (39.3 to 44.5) | 44.5 (43.4 to 48.7) | −0.9 (−1.5 to 3.1) |

And here is the delay again. What's still to come until 2075, if I knew the delay:

| The forcing | 3 years | 12 years | 60 years |
|---|--:|--:|--:|
| goes on | 4.2 (3.0 to 5.5) | 5.7 (4.1 to 7.4) | 8.3 (6.0 to 10.6) |
| stays | 0.2 (0.2 to 0.3) | 1.2 (0.9 to 1.6) | 4.2 (3.0 to 5.4) |
| halves | −1.6 (−2.1 to −1.1) | −0.8 (−1.1 to −0.6) | 2.4 (1.7 to 3.0) |

Look at the middle row. The forcing doesn't change any more, and with a short delay nothing happens. With 60 years Zaragoza gets another 4.2 °C until 2075, and more after it, because the box is far behind. The 76 maxima fit all three nearly as well. (The globe does speak against 3 years. It's here to show what a quick answer looks like.) **The number that the record knows least is the one that the future hangs on.**

A warning about "it stays". It means that the *concentrations* stay. For that we wouldn't have to stop emitting CO₂, only to emit no more than the land and the sea take up. If all emissions went to zero, the CO₂ would slowly fall. But the cooling aerosols would be gone within weeks, so the forcing could even go up at first. None of the three futures is that.

(xev-energy-balance-test)=
## Does it hold?

### Against a line, on years that nobody had seen

I fitted the laws until 1980, 1990 and 2000, and asked about the 25 years after. The forcing of those years is given, as it would be for a scenario:

| Law | Evidence | 1981 to 2005 | 1991 to 2015 | 2001 to 2025 |
|---|--:|--:|--:|--:|
| box, delay from the globe | −152.3 | −52.2 | −49.1 | −50.2 |
| box, any delay | −152.3 | −52.9 | −49.2 | −50.4 |
| line | −153.4 | −54.1 | −48.7 | −53.1 |
| stands still | −165.1 | −51.2 | −54.6 | −67.9 |

All in nats, higher is better. In 1980 nobody could see a warming in Zaragoza, and the law that stands still was the best forecast. From 1990 on it's out. The box is ahead of the line by 1.1 nats of evidence, and by 2.8 on the years after 2000. That's a hint, no proof. And there is a catch: the box with the globe's delay was allowed to see the globe until 2025, so its forecasts know a bit too much.

(xev-energy-balance-map)=
### In all of Iberia

One city proves nothing, and I picked it. So here are all 997 cells:

::::{figure}
:label: fig-xev-energy-balance-map

:::{anywidget} figures/energy_balance.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "A map of Iberia. Orange cells, where the box explains the record better than a line, cover about two thirds of it. Blue cells, where the line is better, are around Madrid and in the south"
}
:::

Tap a cell. The evidence of the box, with the delay from the globe, minus that of the line.
::::

The box wins in 64 % of the cells, and in the middle one by 0.8 nats. On the years after 2000 it wins in 43 % only, and in the middle one it is 0.7 nats behind. So as a forecaster it is no better than a line. Neighbouring cells share their summers, so these aren't 997 votes, more like a handful.

So is the box better than a line? As a *curve*: a bit, on average. But that's not why you'd take it. You take it because it can answer "what if".

### On made-up records with a known delay

I made 100 records for each of three delays, with a rise of 3.75 °C, and asked for the delay:

| Years of data | True delay | Middle found | Typical 90 % range | Holds the truth |
|--:|--:|--:|--:|--:|
| 76 | 2 | 4 | 1 to 47 | 91 % |
| 76 | 8 | 12 | 2 to 75 | 100 % |
| 76 | 30 | 20 | 2 to 81 | 100 % |
| 176 | 2 | 2 | 1 to 6 | 93 % |
| 176 | 8 | 7 | 3 to 20 | 91 % |
| 176 | 30 | 43 | 14 to 86 | 93 % |

With 76 years the range goes over most of what I allowed, whatever the truth is. It's honest, it nearly always holds the truth, but it says very little. With a record from 1850 it would be a different story, since then the forcing was flat first and climbed later, and that bend is where the delay shows. Nobody has such a record of hottest days for Zaragoza. **What you can do instead is to let many stations share one delay.** That's [11.3](#xev-ch11).

(xev-energy-balance-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-energy-balance-a1), one box | the deep sea takes up heat for centuries | a fit to long runs that is too fast at first and too slow later | two boxes, one on top of the other [@geoffroy2013transient] |
| [A1](#xev-energy-balance-a1), $\lambda$ is a constant | clouds and ice answer differently in a warmer world | the old fit is too cold later | let $\lambda$ depend on $T$ |
| [A1](#xev-energy-balance-a1), the forcing is known | that of the aerosols is not, by about half | nothing in this record | draw the forcing too, from its published range |
| [A2](#xev-energy-balance-a2), the city follows the globe | cleaner air over Europe, dry soil, a city that grows | the residuals drift: too cold in the 1970s, too hot since | a second driver ([7.2](#xev-nao-rain)), or a drift ([10.1](#xev-random-walk)) |
| [A2](#xev-energy-balance-a2), $\sigma$ and $\xi$ stand still | the hot tail stretches | too many years above the 100-year level | let them move ([8.4](#xev-all-moving)) |

The fourth one is not just theory. Europe had thick smog until the 1980s and has cleaner air since, and that alone bends a curve upwards around 1980, as the forcing does. The box can't tell the two apart.

(xev-energy-balance-which)=
## Which one to use

| You want | Take |
|---|---|
| the level of today | a line ([8.1](#xev-linear-trend)) or the globe ([7.1](#xev-warming)), it hardly matters |
| the next 50 years for a given forcing | the box, with a delay from the globe |
| a delay, or the feedback $\lambda$ | not maxima. The temperature of the globe, and the heat in the sea |
| a tendency that you don't know | a network ([11.1](#xev-neural-ode)) |

If you remember one thing: **the maxima tell you how strongly a place answers to the forcing, but not how late. And the lateness decides how much is still to come.**

Next we let 41 stations share the same box: [11.3](#xev-ch11).

(xev-energy-balance-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_t$ | the hottest day of year $t$ | $\mathbb{R}$ | °C |
| $\mu_t$ | location of the GEV | $\mathbb{R}$ | °C |
| $\sigma$, $\xi$ | scale and shape, the same in all years | $\mathbb{R}_{>0}$, $\mathbb{R}$ | °C, — |
| $F$ | radiative forcing | $\mathbb{R}^{276}$ | W/m² |
| $T$ | warming of the globe since 1750 | $\mathbb{R}^{276}$ | °C |
| $C$ | heat capacity of the box | $\mathbb{R}_{>0}$ | W yr/(m² °C) |
| $\lambda$ | feedback: more heat to space per degree | $\mathbb{R}_{>0}$ | W/(m² °C) |
| $\tau$ | delay, $C / \lambda$ | $\mathbb{R}_{>0}$ | years |
| $R$ | the part of the forcing that is answered, $\lambda T$ | $\mathbb{R}^{276}$ | W/m² |
| $\beta$ | how much the location moves per degree of the globe | $\mathbb{R}$ | — |
| $m$, $a$ | level of the location, and its rise from 1950 to 2025 | $\mathbb{R}$ | °C |
| $r_t$ | $R$, zero on average and with a rise of one | $\mathbb{R}$ | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-forced-heat/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-forced-heat). The forcing is from the Indicators of Global Climate Change 2025 (CC BY 4.0) [@igcc2025data; @forster2025indicators], and the globe is NOAAGlobalTemp [@vose2021].

We acknowledge the E-OBS dataset from the EU-FP6 project UERRA (<https://uerra.eu>) and the Copernicus Climate Change Service, and the data providers in the ECA&D project (<https://www.ecad.eu>) [@cornes2018]. It's free for research and education that isn't commercial.
