---
title: "4.3 · Fréchet: heavy tails, missing moments"
subtitle: "Extremes and events · the limit laws"
short_title: "4.3 Fréchet: heavy tails"
description: "The rain of València has a tail that falls like a power. When a record falls there, it can fall by a lot. Averages of the damage are made by storms that nobody has seen, and some averages don't exist at all. We look at what that means, try Hill's estimator and see why it goes wrong for rain, and ask how much it helps to know what 15,137 other stations do."
label: "xev-frechet"
date: "2026-12-30"
keywords: ["extreme values", "Fréchet", "heavy tail", "power law", "tail index", "Hill estimator", "infinite variance", "moments", "prior", "València", "rain", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
---

+++ {"part": "abstract"}

In [4.1](#xev-three-types) a positive shape $\xi$ bent the curve of return levels up, and in [1.2](#xev-normal-tail) we found such a shape in the rain of València, 0.18. This page is about living with it. When the record of 1956 falls, the new one could be 20 mm higher or 300. If the damage of a storm grows like the cube of its rain, 39 % of the average damage comes from storms rarer than the whole record. And for $\xi$ above 1/3 that average is infinite, which the data don't rule out. Then we look for the shape in another way, with Hill's estimator, and learn why it's twice too large for rain. What helps is the rain of the rest of the world.

+++

(xev-frechet-problem)=
## The problem

You're used to averages that settle down. Average the sea level over a month and the tide is gone, average more snapshots of the turbulence and the flux converges. The error falls like $1/\sqrt{n}$, because the variance is finite. With heavy tails that breaks. **One storm can outweigh all the others together, and the longer you wait, the bigger the largest one gets.**

So which of the usual numbers can you still trust, and what do you use in place of the others?

### Running example: The wettest day in València

The wettest day of each year from 1938 to 2025, 88 years, as in [1.2](#xev-normal-tail). Most are between 40 and 110 mm. The largest is 262.6 mm, on 17 November 1956. The [GEV](#xev-three-types) has $\mu = 55$ mm, $\sigma = 29$ mm and $\xi = 0.18$ (0.03 to 0.34), and a 100-year level of 261 mm (203 to 376).

(xev-frechet-idea)=
## The idea

**ELI5: heights and money.** Put a hundred people in a room and take the average height. Now the tallest person in the world walks in. The average moves by a centimetre. Do it again with money, and let the richest person walk in. Now the average means nothing: everybody in the room is a billionaire "on average". Heights are like the heat of Seville, and money is like rain. With money, you can't learn the average from a hundred people, because it depends on who isn't there.

:::{prf:algorithm} Live with a heavy tail
:label: xev-frechet-alg

**Input:** yearly maxima that may have $\xi > 0$.

1. Read the tail as a power, $1/\xi$ ([Step 1](#xev-frechet-step-1)).
2. Expect new records to land far above old ones ([Step 2](#xev-frechet-step-2)).
3. Before you average something, check that its average exists ([Step 3](#xev-frechet-step-3)).
4. Don't take $\xi$ from Hill's estimator alone ([Step 4](#xev-frechet-step-4)).
5. Tell the model what other stations know ([Step 5](#xev-frechet-step-5)).

**Output:** levels with honest ranges, and no averages that don't exist.
:::

(xev-frechet-model)=
## The heavy tail, piece by piece

(xev-frechet-step-1)=
### Step 1: A floor and a power

:::{prf:assumption} The curve bends up
:label: xev-frechet-a1
:enumerator: A1

The yearly maxima follow a GEV with $\xi > 0$.
:::

Then there's a smallest possible value, the floor $b = \mu - \sigma / \xi$. Measured from there the law gets very simple. With $s = \sigma / \xi$ and $\alpha = 1 / \xi$,

$$
F(y) = \exp\left\{ -\left( \frac{y - b}{s} \right)^{-\alpha} \right\}
$$ (xev-frechet-eq-law)

This is how Fréchet wrote it. Far out, the chance to pass $y$ is just the inner part, a power:

$$
\Pr(y_n > y) \approx \left( \frac{y - b}{s} \right)^{-\alpha}
$$ (xev-frechet-eq-tail)

$\alpha$ is called the **tail index**. For València it's $1 / 0.18 \approx 5.5$. In log–log axes the tail is a straight line with slope $-5.5$, like the spectrum of a turbulent flow in its inertial range, and for the same reason: a power has no scale of its own.

The floor is at −104 mm here. That's no physical floor, since rain stops at zero. It's only where the formula ends, and the law gives a yearly maximum below zero a chance of about one in 40,000. You can ignore it. **For a Fréchet the interesting end is the one that isn't there.**

(xev-frechet-step-2)=
### Step 2: When a record falls, by how much?

Uses [Step 1](#xev-frechet-step-1).

Sooner or later a year will pass 262.6 mm. By how much? Take the law, keep only the part above the old record, and look at where it lies:

::::{figure}
:label: fig-xev-frechet-broken

:::{anywidget} figures/frechet.mjs
:css: figures/start.css

{
  "figure": "broken",
  "alt": "How far above an old record the new one lands, against the old record from 100 to 400 millimetres. For the Gumbel the median stays at 22 millimetres and the band at up to 95, whatever the record is. For the GEV both grow in a straight line, at 263 millimetres to a median of 49 and a band up to about 260"
}
:::

By how much a year passes an old record, given that it does. Point at an old record.
::::

For the Gumbel the answer is always the same. A record of 100 mm and a record of 400 mm are both beaten by 22 mm or so. For the GEV the margin **grows with the record**. The more extreme it already was, the further the next one jumps.

With all the uncertainty in the parameters inside, the new record of València would be

| | Half of the time below | 95 % of the time below |
|---|--:|--:|
| Gumbel | 286 mm | 363 mm |
| GEV | 320 mm | 628 mm |

So "the worst we've ever had, plus a bit" is a fine rule for Seville's heat and a bad one here. Turís, 24 km from this gauge, had 710.8 mm on 29 October 2024. We don't have a long record there, so it's no test. But it's what a new record with a heavy tail looks like.

:::{dropdown} Code: the fit, and the next record

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import FrechetType2GEVD
from pyrox_xtreme.primitives import gev_icdf, gev_survival

jax.config.update("jax_enable_x64", True)

# the wettest day of each year in València, 1938 to 2025, mm. Source: AEMET
y = jnp.array([
    169.0, 27.0, 57.0, 96.9, 35.4, 36.1, 70.8, 25.6, 80.4, 53.5, 102.1, 47.8, 152.3, 77.6, 57.5,
    43.7, 39.0, 51.6, 262.6, 125.1, 123.0, 40.2, 36.9, 65.8, 92.7, 111.1, 44.5, 147.5, 148.4, 30.2,
    59.0, 108.2, 40.5, 140.3, 57.4, 101.4, 70.5, 81.0, 36.8, 71.7, 32.7, 49.0, 101.5, 51.2, 105.6,
    76.7, 62.8, 34.0, 98.1, 51.8, 56.5, 134.4, 38.5, 78.2, 65.8, 59.5, 55.5, 32.7, 41.7, 19.1,
    61.6, 24.6, 165.0, 127.4, 128.7, 52.2, 93.5, 37.9, 66.4, 178.2, 112.8, 119.4, 50.8, 47.4, 49.6,
    72.2, 43.4, 47.6, 130.0, 76.6, 136.0, 33.8, 92.8, 47.9, 172.4, 73.5, 23.0, 96.8,
])  # fmt: skip


def model(y):
    location = numpyro.sample("location", dist.Normal(60.0, 40.0))
    scale = numpyro.sample("scale", dist.HalfNormal(50.0))
    shape = numpyro.sample("shape", dist.HalfNormal(0.2))
    law = FrechetType2GEVD(location, scale, shape)
    numpyro.deterministic("level", law.return_level(100.0))
    numpyro.sample("y", law, obs=y)


start = init_to_value(values={"location": 55.0, "scale": 30.0, "shape": 0.1})
run = MCMC(NUTS(model, target_accept_prob=0.95, init_strategy=start), num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), y)
post = run.get_samples()
law = [post[k] for k in ("location", "scale", "shape")]
print("ξ", np.quantile(post["shape"], [0.5, 0.05, 0.95]).round(2), "100 years", np.quantile(post["level"], [0.5, 0.05, 0.95]).round(0))

# the chance that a year passes v, over the draws, once it has passed the old record
v = np.linspace(262.6, 1500.0, 600)
left = np.array([gev_survival(u, *law).mean() for u in v])
left = left / left[0]
print("half of the new records are below", round(np.interp(-0.5, -left, v)), "mm, and 95 % below", round(np.interp(-0.05, -left, v)))
```

It uses `FrechetType2GEVD`, which only knows shapes above zero. [Step 5](#xev-frechet-step-5) shows that this changes little here.
:::

(xev-frechet-step-3)=
### Step 3: Averages that don't exist

Uses [Step 1](#xev-frechet-step-1).

The average of the $k$-th power of the distance to the floor is

$$
\mathbb{E}\left[ (y - b)^k \right] = s^k \, \Gamma(1 - k \xi)
$$ (xev-frechet-eq-moment)

and that's only finite for $k \xi < 1$. So each shape has a last average:

| Shape | The tail index | What still exists |
|---|--:|---|
| below 1/4 | above 4 | mean, variance, skewness, kurtosis |
| 1/4 to 1/3 | 3 to 4 | mean, variance, skewness |
| 1/3 to 1/2 | 2 to 3 | mean, variance |
| 1/2 to 1 | 1 to 2 | the mean only |
| 1 and more | below 1 | not even the mean |

What does "doesn't exist" look like in data? You can always compute a standard deviation. The computer won't complain. But it never settles:

::::{figure}
:label: fig-xev-frechet-running

:::{anywidget} figures/frechet.mjs
:css: figures/start.css

{
  "figure": "running",
  "alt": "The standard deviation of four made-up records as they grow from 5 to 100,000 years. For a shape of 0.18 the four lines meet at the true value after some thousand years. For 0.7 they jump up with each new giant, up to 130, and never agree"
}
:::

The mean and the standard deviation of four made-up records, while they grow. Look at $\xi = 0.7$, then at 0.4.
::::

With $\xi = 0.18$ the four records agree in the end. But look at the first hundred years: the numbers go from 1.6 to 2.0, and that's the good case. With $\xi = 0.7$ every line falls slowly and then jumps, when a new giant arrives. After 100,000 years they are between 23 and 41, and they go on like this. **It isn't a bad estimate of the standard deviation. There's nothing to estimate.**

Rain isn't that wild. For València the variance is safe. But already the skewness isn't: the posterior gives $\xi > 1/3$ a chance of 6 %, and $\xi > 1/4$, where the kurtosis is gone, a chance of 22 %.

#### Why you should care: damage

"I never compute a kurtosis." Maybe not. But the damage of a flood doesn't grow like the rain, it grows faster, perhaps like its square or its cube. Then the average damage per year, the number an insurer needs, is a higher moment. Which storms does it come from?

::::{figure}
:label: fig-xev-frechet-share

:::{anywidget} figures/frechet.mjs
:css: figures/start.css

{
  "figure": "share",
  "alt": "The share of each return period in the average damage. For damage like the rain itself nearly all comes from storms up to 88 years. For the cube 39 percent comes from rarer ones, for the fourth power 71 percent, and the curve reaches to storms of ten million years"
}
:::

Where the average damage comes from, with València's law. Orange is what 88 years can't show you. Move the slider.
::::

| Damage grows like | From storms rarer than 88 years | Rarer than 1,000 years |
|---|--:|--:|
| the rain | 5 % | 1 % |
| its square | 16 % | 4 % |
| its cube | 39 % | 17 % |
| its fourth power | 71 % | 47 % |

If damage goes with the cube, more than a third of the true average is made by storms that 88 years of insurance claims will probably not hold. **The more a damage cares about the big ones, the less a past average tells you.** What to do? Take a quantile, like a return level, which always exists. Or say up to where you add, because in the real world the damage stops growing when everything is under water.

(xev-frechet-step-4)=
### Step 4: Hill's estimator, and why not to trust it here

Uses [Step 1](#xev-frechet-step-1).

If the tail is a power, you can get its slope without any maxima. Take the $k$ largest of *all* days, $x_{(1)} \ge x_{(2)} \ge \dots$, and average their logarithms [@hill1975]:

$$
\hat\xi_k = \frac{1}{k} \sum_{i=1}^{k} \log \frac{x_{(i)}}{x_{(k+1)}}
$$ (xev-frechet-eq-hill)

It's one line of code, and it uses hundreds of days, not 88. The usual advice: plot it against $k$, and look for a part where it's flat.

::::{figure}
:label: fig-xev-frechet-hill

:::{anywidget} figures/frechet.mjs
:css: figures/start.css

{
  "figure": "hill",
  "alt": "Hill's estimate against the number of largest days, from 10 to 1000. For a pure power it stays near the true 0.18. For a power that starts at zero, with the same true shape, it begins above 0.3 and climbs to 0.6. For València it climbs from 0.2 to 0.7 without a flat part"
}
:::

Hill's estimate for three records with 3,889 wet days each. Try them in order.
::::

| Largest days used | Pure power, truth 0.18 | Power that starts at 0, truth 0.18 | València |
|--:|--:|--:|--:|
| 10 | 0.23 | 0.32 | 0.20 |
| 35 | 0.22 | 0.34 | 0.37 |
| 122 | 0.18 | 0.34 | 0.46 |
| 424 | 0.19 | 0.45 | 0.54 |

For a pure power it's excellent. For València it climbs and climbs, and there's no flat part to read. If you took the 100 largest days you'd get 0.44, an infinite skewness and nearly an infinite variance.

The middle column shows what's wrong. That record has a tail with exactly $\xi = 0.18$, but it starts at zero, as rain does, and not at the point where the power would like it to start. Hill's formula takes *ratios*, so it matters from where you measure. The true tail is a power of $y - b$, and Hill sees a power of $y$. **So it reads the offset as a heavier tail, and here it says twice the truth.** It does converge, for much larger records than you'll ever have.

The [GPD](#xev-ch5) fixes this. It's a power tail with a scale of its own, and it's the subject of the next chapter.

:::{dropdown} Code: averages that jump, and Hill twice

```python
rng = np.random.default_rng(0)
for shape in (0.18, 0.4, 0.7):
    made = np.asarray(gev_icdf(jnp.asarray(rng.uniform(size=(4, 100_000))), 0.0, 1.0, shape))
    print(f"ξ = {shape}: standard deviation after 100 years {made[:, :100].std(1).round(1)}, after 100,000 {made.std(1).round(1)}")


def hill(x, k):
    top = np.log(np.sort(x)[::-1])
    return top[:k].mean() - top[k]


u = rng.uniform(size=3889)
power = u**-0.18
from_zero = (power - 1) / 0.18
for k in (35, 122, 424):
    print(f"{k} largest: pure power {hill(power, k):.2f}, from zero {hill(from_zero, k):.2f}")
```
:::

(xev-frechet-step-5)=
### Step 5: Three opinions about the shape

Uses [Step 2](#xev-frechet-step-2) and [Step 3](#xev-frechet-step-3).

The shape matters this much, and 88 years leave it anywhere from 0.03 to 0.34. Can we bring in something else that we know? There are three levels of opinion:

- **Any shape.** The prior of [1.2](#xev-normal-tail-a4), $\xi \sim \mathcal{N}(0, 0.2^2)$.
- **Fréchet only.** Rain has no ceiling that we could name, so cut off everything below zero.
- **The world's stations.** Papalexiou and Koutsoyiannis fitted the yearly maxima of daily rain at 15,137 stations. After correcting for the length of the records they found shapes around 0.114, with a standard deviation of 0.045 [@papalexiou2013]. That's a prior: $\xi \sim \mathcal{N}(0.114, 0.045^2)$.

::::{figure}
:label: fig-xev-frechet-opinions

:::{anywidget} figures/frechet.mjs
:css: figures/start.css

{
  "figure": "opinions",
  "alt": "Three posteriors of the shape for València. With any shape allowed and with the Fréchet only they are almost the same, wide around 0.18. With the world's stations as a prior it is less than half as wide, around 0.13"
}
:::

The posterior of València's shape under three opinions.
::::

| Opinion | Shape | Once in 100 years |
|---|--:|--:|
| any shape | 0.18 (0.03 to 0.34) | 261 mm (203 to 376) |
| Fréchet only | 0.18 (0.05 to 0.34) | 262 mm (206 to 377) |
| the world's stations | 0.13 (0.06 to 0.20) | 240 mm (205 to 288) |

Cutting at zero does nothing, because the data had done it already. The world's stations do a lot: the range is half as wide. It's the same trick as borrowing the covariance of a whole ocean basin for a place with three floats.

Is it *right*, though? The coast of València gets its big storms from a warm sea and cold air above, and that isn't the average station. A strong prior is an assumption like any other.

:::{warning} The Fréchet can't tell you that it's wrong
Force a Fréchet on Seville's heat and it obeys. The shape goes to 0.02, as close to zero as it can, and the 100-year level is 49.6 °C (48.2 to 51.7) instead of 46.6 °C. No error, no warning. So fit the general law first, and take the Fréchet only when the posterior is on that side anyway.
:::

:::{dropdown} Code: the shape of a year isn't the shape of the storms

A year is a short block. Say that 9 of 10 rainy days are harmless and only 1 in 10 is a storm with a heavy tail. In most years the wettest day is then not from far out in that tail. What does the GEV make of it? No record is needed for this, since we know the law of the maximum exactly:

```python
import numpy as np
from scipy import stats
from scipy.optimize import minimize

# a rainy day: 1 in 10 is a storm with a power tail (ξ = 1/3), the others are exponential with 5 mm on average
z = np.geomspace(1e-3, 1e7, 200_001)  # mm
pass_z = 0.1 * (1 + z / 10) ** -3 + 0.9 * np.exp(-z / 5)
chance = (np.arange(20_000) + 0.5) / 20_000

for years in (1, 100, 100_000):
    law = 50 * years * np.log1p(-pass_z)  # the log of the chance that 50 rainy days a year all stay below z
    maxima = np.interp(np.log(chance), law, z)
    unit = maxima.mean()
    loss = lambda v: -stats.genextreme.logpdf(maxima / unit, -v[2], v[0], np.exp(v[1])).mean()
    mu, log_scale, shape = minimize(loss, [0.8, -1.0, 0.2], method="Nelder-Mead", options={"maxiter": 2000}).x
    level = unit * stats.genextreme.ppf(0.99, -shape, mu, np.exp(log_scale))
    print(f"blocks of {years} years: shape {shape:.2f}, one block in 100 passes {level:.0f} mm, truth {np.interp(np.log(0.99), law, z):.0f} mm")
```

| Blocks of | Shape of the closest GEV | 1-in-100 level | Truth |
|---|--:|--:|--:|
| 1 year | 0.18 | 60 mm | 69 mm |
| 100 years | 0.40 | 391 mm | 358 mm |
| 100,000 years | 0.33 | 3670 mm | 3668 mm |

The tail of the storms is 1/3, and yearly maxima say 0.18. Nothing is wrong with the fit: it describes the *years* as well as a GEV can. But it's 13 % too low at 100 years. And the shape doesn't come closer step by step, it overshoots first. So if you know that two kinds of rain are mixed, don't wait for longer blocks. Take the storms by themselves ([5.1](#xev-gpd)), or give each kind its own law.
:::

(xev-frechet-test)=
## Does it hold?

### What is an opinion worth?

We make 300 records of rain with known levels, twice. In the first set each record has a shape drawn from the world's, so the world prior is right on average. In the second all have 0.18, as in València, so it's too low. The error is in per cent of the true 100-year level.

| Truth | Years | Gumbel | Any shape | Fréchet only | World's stations |
|---|--:|--:|--:|--:|--:|
| world | 20 | 19 % | 23 % | 23 % | **19 %** |
| | 40 | 17 % | 19 % | 17 % | **14 %** |
| | 88 | 16 % | 14 % | 13 % | **11 %** |
| 0.18 | 20 | 24 % | 25 % | 21 % | **18 %** |
| | 40 | 24 % | 22 % | 19 % | **15 %** |
| | 88 | 23 % | 16 % | 14 % | **12 %** |

The world's stations win everywhere, even in the second half, where the prior is off by one and a half of its own standard deviations. A bit of bias costs less than the scatter it removes. We saw the same with [the Gumbel](#xev-gumbel-test), but there the opinion was "exactly zero", and for rain that's wrong.

There's a price. How often is the truth inside the 90 % range? With 88 years at a shape of 0.18:

| Gumbel | Any shape | Fréchet only | World's stations |
|--:|--:|--:|--:|
| 7 % | 89 % | 92 % | 83 % |

**The world prior is closer, and a bit too sure of itself** when your place isn't an average one. And the Gumbel, still in many design rules for rain [@koutsoyiannis2004], is 22 % too low on average, with a range that holds the truth one time in fourteen.

(xev-frechet-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-frechet-a1), a power without end | the air can't hold more water, the basin is full | nothing, the data don't reach there | don't go far beyond the record, and don't add up to infinity |
| [A1](#xev-frechet-a1), one tail | ordinary rain and rare stationary storms in one record | the largest few lie on another line than the rest | a law for each kind of storm |
| $\xi > 0$ | short records, or variables with a ceiling | a Fréchet fit with $\xi$ close to zero | the general GEV |
| the world's prior fits here | your place has storms that most don't | the likelihood and the prior are far apart | a wider prior, or stations from your region ([chapter 12](#xev-ch12)) |

(xev-frechet-which)=
## Which one to use

| You want | Take |
|---|---|
| a level for daily rain | the general GEV, with a prior centred near 0.1 if you believe that your place is ordinary |
| a prior for rain without a paper | $\mathcal{N}(0.1, 0.1^2)$ is a middle way |
| a summary of a heavy tail | a median and quantiles, not mean and standard deviation |
| an average damage | say where you stop adding, or check $k \xi < 1$ first |
| the tail from all days | the GPD ([chapter 5](#xev-ch5)), and Hill only as a curiosity |

If you remember one thing: **with a heavy tail, the biggest one you've seen isn't a limit, and the average you've computed isn't the average.**

Next, the other side: [a tail that ends](#xev-weibull).

(xev-frechet-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y$, $y_n$ | wettest day of a year, of year $n$ | $\mathbb{R}$ | mm |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$ | mm, mm, — |
| $b$ | floor, $\mu - \sigma/\xi$ | $\mathbb{R}$ | mm |
| $s$ | $\sigma / \xi$ | $\mathbb{R}_{>0}$ | mm |
| $\alpha$ | tail index, $1 / \xi$ | $\mathbb{R}_{>0}$ | — |
| $\Gamma$ | the gamma function | | — |
| $k$ | order of a moment, or number of largest days | $\mathbb{N}$ | — |
| $x_{(i)}$ | $i$-th largest day | $\mathbb{R}$ | mm |
| $\hat\xi_k$ | Hill's estimate from the $k$ largest days | $\mathbb{R}_{>0}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-three-tails/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-three-tails). Source of the rain: AEMET, and NOAA for the days [@menne2012].
