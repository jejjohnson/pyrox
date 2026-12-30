---
title: "1.2 · Why the mean and the normal fail in the tail"
subtitle: "Extremes and events · the whole path"
short_title: "1.2 The mean, the normal and the tail"
description: "On 17 November 1956 it rained 262.6 mm in València in one day. A normal law fitted to the wettest day of each year calls that a day of 54,000 years, and a GEV one of a hundred. Both fit the same 88 numbers. This page shows where they part, why, and when the normal law does no harm."
label: "xev-normal-tail"
date: "2026-12-29"
keywords: ["extreme values", "normal distribution", "GEV", "heavy tails", "extrapolation", "return level", "rainfall", "València", "Bayesian inference", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: No-U-Turn Sampler
  AEMET: Agencia Estatal de Meteorología, Spain's weather service
---

+++ {"part": "abstract"}

In [1.1](#xev-hottest-day) we fitted a special law to the hottest day of each year. Was that necessary? A mean and a standard deviation are much simpler, and everybody knows the normal distribution. So here we try it, on the wettest day of each year in València. For the rain that comes once in ten years, the normal law and the GEV say the same: 135 mm. For the storm of 1956 one says "once in 54,000 years" and the other "once in 103". They saw the same 88 numbers. We look at where the two part, why it happens, what each of them would have said the year before the storm, and at a case where the normal law does no harm.

+++

(xev-normal-tail-problem)=
## The problem

You have a record and you need a number for a rare event. The first thing that comes to mind is the mean, the standard deviation $\sigma$, and "three sigma" for something exceptional. It works for the error of an altimeter or the noise of a radiometer. **Does it work for the one day that floods a city?**

### Running example: The wettest day in València

It rains little in València, and sometimes everything comes at once. In autumn, with a warm sea and cold air above it, one day can bring what usually takes months. On average, the wettest day of a year brings 17 % of the year's rain. We use the 88 full years from 1938 to 2025.

::::{figure}
:label: fig-xev-normal-tail-record

:::{anywidget} figures/normal_tail.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1938 to 2025. Most days with rain are below 30 millimetres. The wettest day of each year is a dark dot, mostly between 30 and 150 millimetres. One dot is far above all others: 262.6 millimetres in 1956"
}
:::

Every day with rain in grey, and the wettest day of each year on top. Point at a year to read it.
::::

The highest dot is 17 November 1956, with 262.6 mm. The second highest is 178.2 mm, in 2007. **How rare is a day like the one in 1956?**

:::{aside}
**Where the data is from.** AEMET gives the most rain in a day for each month, with its day. One of the 1,056 months is empty, January 2006, and we filled it from the daily record of the same station at NOAA [@menne2012]. In the 1,055 months that both have, they are equal. The grey dots are the days of NOAA. It leaves out 330 of the 32,142 days, but its days add up to AEMET's monthly totals to within 1.9 mm, so no storm is lost.
:::

:::{aside}
**And October 2024?** This gauge didn't see it. On 29 October 2024 it had 1.3 mm. Turís, 24 km away, had 710.8 mm in AEMET's table. One gauge tells you about one place. The flood gets [its own notebook](#xev-ch24).
:::

(xev-normal-tail-idea)=
## The idea

**ELI5: height and money.** Ask a hundred people how tall they are. You can now guess quite well how tall the tallest person in the city is, since nobody is three times as tall as you. Now ask them how much money they have. The richest person in the city can have more than all hundred together, and nothing in your list warned you. Height behaves like a normal distribution. Money doesn't. **Rain is like money.**

The mean and the standard deviation describe the crowd. The tail is about the one who isn't in the crowd.

:::{prf:algorithm} Put two laws to the same tail
:label: xev-normal-tail-alg

**Input:** the largest value of each year, and a rare event to judge.

1. Look at what a mean and a standard deviation can say ([Step 1](#xev-normal-tail-step-1)).
2. Fit a normal law to the maxima ([Step 2](#xev-normal-tail-step-2)).
3. Fit a GEV to the same maxima ([Step 3](#xev-normal-tail-step-3)).
4. Compare the chances that they give to the rare event, on a logarithmic axis ([Step 4](#xev-normal-tail-step-4)).
5. Check both against the record, and against records where you know the truth.

**Output:** a level with its range from each law, and the place where they part.
:::

(xev-normal-tail-model)=
## The model

(xev-normal-tail-step-1)=
### Step 1: What the mean sees

Let's do the simplest thing first and take all 31,812 days. Their mean is 1.25 mm and their standard deviation 6.6 mm. Would the mean have told us about 1956? Leave the storm out, and the mean changes from 1.255 to 1.247 mm. **The most important day of the record is invisible in the mean.**

What about the spread? We ask how many standard deviations the storm is above the mean, and what a normal law with this mean and spread says about it:

| We take | How many | Mean | Standard deviation | The storm of 1956 is |
|---|--:|--:|--:|--:|
| every day | 31,812 | 1.25 mm | 6.6 mm | 40 standard deviations away |
| wet days, 1 mm or more | 3,889 | 10.1 mm | 16.3 mm | 16 standard deviations away |
| the wettest day of each year | 88 | 77.6 mm | 44.7 mm | 4.1 standard deviations away |

For a normal law, 40 standard deviations is a chance of about $10^{-345}$. That's no longer rare, that's a wrong law.

::::{figure}
:label: fig-xev-normal-tail-days

:::{anywidget} figures/normal_tail.mjs
:css: figures/start.css

{
  "figure": "days",
  "alt": "Histogram of daily rain on a logarithmic axis, with a normal curve of the same mean and spread. The curve falls below one day at about 30 millimetres, and the bars go on to 180 and then 262.6. Two buttons show the same for wet days and for the wettest day of each year"
}
:::

The number of days (or years) with so much rain, and what a normal law with the same mean and spread expects. Try the three buttons.
::::

The normal law fails on both sides. It ends far too early on the right, and on the left it has 42 % of the days with *less than zero* rain. The wettest day of each year looks much better. So the block maxima of [1.1](#xev-hottest-day-step-1) already help a lot, whatever law comes next. The rest of this page is about these 88 numbers $y_1, \dots, y_N$.

(xev-normal-tail-step-2)=
### Step 2: A normal law for the maxima

:::{prf:assumption} The years are alike
:label: xev-normal-tail-a1
:enumerator: A1

All $y_n$ are independent and have the same law. A year in the forties is like a year today.
:::

:::{prf:assumption} The maxima are normal
:label: xev-normal-tail-a2
:enumerator: A2

$$
y_n \sim \mathcal{N}(m, s^2)
$$ (xev-normal-tail-eq-normal)

The mean $m$ and the standard deviation $s$ are all there is to know.
:::

In Seville [the first one](#xev-hottest-day-a2) was the weak point. Here it holds up: the wettest days show no trend in 88 years (Kendall's $\tau = 0.02$, $p = 0.79$).

And why would anyone believe [A2](#xev-normal-tail-a2)? Because of the central limit theorem: a **sum** of many values is nearly normal. But a maximum isn't a sum. The theorem says nothing about it, and even for sums it only speaks about the middle, not the far tail.

The level that a year passes with probability $1/T$ is then

$$
z_T = m + s \, \Phi^{-1}\left( 1 - \frac{1}{T} \right)
$$ (xev-normal-tail-eq-normal-level)

where $\Phi$ is the distribution function of the standard normal. For $T = 100$ that's 2.33 standard deviations above the mean. Always, for heat, rain and waves.

(xev-normal-tail-step-3)=
### Step 3: The GEV for the same maxima

:::{prf:assumption} The maxima follow the limit law
:label: xev-normal-tail-a3
:enumerator: A3

The $y_n$ have a [GEV](#xev-hottest-day-eq-gev) with location $\mu$, scale $\sigma$ and shape $\xi$.
:::

This one has a theorem behind it, and it's about maxima [@fisher1928; @gnedenko1943]. It has one more number than the normal law, the shape $\xi$, and that's the number that says what the tail does.

To be fair to both, they get the same priors and the same sampler:

:::{prf:assumption} Priors
:label: xev-normal-tail-a4
:enumerator: A4

$$
m, \mu \sim \mathcal{N}(60, 40^2), \qquad s, \sigma \sim \mathcal{N}^{+}(0, 50^2), \qquad \xi \sim \mathcal{N}(0, 0.2^2)
$$ (xev-normal-tail-eq-prior)

in mm, except for $\xi$, and $\mathcal{N}^{+}$ is a normal cut off at zero.
:::

| Law | Parameter | Median | 90 % of the draws |
|---|---|--:|--:|
| normal | mean $m$ | 77.3 mm | 69.6 to 85.2 mm |
| | standard deviation $s$ | 44.9 mm | 39.8 to 51.2 mm |
| GEV | location $\mu$ | 55.4 mm | 49.8 to 61.5 mm |
| | scale $\sigma$ | 28.9 mm | 24.3 to 34.2 mm |
| | shape $\xi$ | 0.18 | 0.03 to 0.34 |

The shape is positive. So there's **no ceiling**, unlike for the heat of Seville, where it was −0.22. The range is wide, though: with 88 years we know that the tail is heavy, and not how heavy.

:::{dropdown} Code: both fits

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_icdf, gev_return_level, gev_survival
from scipy.stats import norm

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


def wettest_day(y, law):
    location = numpyro.sample("location", dist.Normal(60.0, 40.0))
    scale = numpyro.sample("scale", dist.HalfNormal(50.0))
    if law == "normal":
        numpyro.sample("y", dist.Normal(location, scale), obs=y)
    else:
        shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
        numpyro.sample("y", GeneralizedExtremeValueDistribution(location, scale, shape), obs=y)


def draw(y, law):
    start = {"location": y.mean(), "scale": y.std()} | ({} if law == "normal" else {"shape": 0.0})
    kernel = NUTS(wettest_day, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
    run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), y, law)
    run.print_summary(prob=0.9)
    return run.get_samples()


normal, gev = draw(y, "normal"), draw(y, "gev")
```

The page's numbers come from longer chains, so yours can differ by a few mm in the last rows. The chains start at the data. [1.1](#xev-hottest-day-step-4) shows what happens if they don't.
:::

:::{aside}
**What the prior does.** It pulls the shape towards zero. Without it, maximum likelihood gives $\xi = 0.24$ and a 100-year level of 284 mm. So our GEV is the careful version, and the gap to the normal law would be larger without the prior.
:::

(xev-normal-tail-step-4)=
### Step 4: Look at the tail, not at the middle

Uses [Step 2](#xev-normal-tail-step-2) and [Step 3](#xev-normal-tail-step-3).

::::{figure}
:label: fig-xev-normal-tail-laws

:::{anywidget} figures/normal_tail.mjs
:css: figures/start.css

{
  "figure": "laws",
  "alt": "Two views of the same laws. In the middle, two curves over a histogram, both with their mass between 0 and 200 millimetres. In the tail, the chance that a year passes an amount, on a logarithmic axis: the normal curve bends down and drops below one in a million at 290 millimetres, and the GEV goes on almost straight to about one in 600 at 400"
}
:::

Both laws at their median parameters. Start with "The middle", then press "The tail". Point at an amount of rain to read both chances.
::::

In the middle you'd say that the GEV fits a bit better, and that both end somewhere around 200 mm. **On this axis you can't see the difference that matters.** The tail view asks for the probability to pass an amount, on a logarithmic axis, and there the two curves have nothing to do with each other.

The reason is in the formulas. Far out, the chance that a year passes $y$ is

:::{important} Two ways to become rare
$$
\begin{aligned}
& \text{normal, with } z = (y - m) / s\text{:} \\
& \quad \Pr(y_n > y) \approx \frac{e^{-z^2/2}}{z\sqrt{2\pi}} \\[0.8em]
& \text{GEV, with } \xi > 0\text{:} \\
& \quad \Pr(y_n > y) \approx \left[ 1 + \xi \, \frac{y - \mu}{\sigma} \right]^{-1/\xi}
\end{aligned}
$$ (xev-normal-tail-eq-tails)
:::

The normal has the *square* of the distance in an exponential. So each further step costs more than the one before. The GEV has a power, here about $-5.5$, so each further step costs less and less:

| From … to … | The normal law makes it rarer by a factor of | The GEV by a factor of |
|---|--:|--:|
| 100 to 200 mm | 99 | 8.1 |
| 200 to 300 mm | 9,200 | 4.7 |
| 300 to 400 mm | 1.1 million | 3.4 |

**The data never told the normal law to fall like this.** There's one year above 200 mm. The speed of the fall was decided when we wrote down [A2](#xev-normal-tail-a2).

:::{dropdown} Code: both tails

```python
storm = 262.6
m, s = (float(jnp.median(normal[k])) for k in ("location", "scale"))
mu, sigma, xi = (float(jnp.median(gev[k])) for k in ("location", "scale", "shape"))
print(f"like 1956: once in {1 / norm.sf(storm, m, s):,.0f} years (normal), once in {1 / gev_survival(storm, mu, sigma, xi):,.0f} (GEV)")
for a, b in ((100.0, 200.0), (200.0, 300.0), (300.0, 400.0)):
    by_normal = norm.sf(a, m, s) / norm.sf(b, m, s)
    by_gev = gev_survival(a, mu, sigma, xi) / gev_survival(b, mu, sigma, xi)
    print(f"{a:.0f} to {b:.0f} mm: {by_normal:,.0f} times rarer (normal), {by_gev:.1f} times (GEV)")
```

These are the chances at the median parameters, as in the figure. The return periods in [Step 5](#xev-normal-tail-step-5) are medians over all the draws, so they differ a little.
:::

(xev-normal-tail-step-5)=
### Step 5: Read off the levels

Uses [Step 4](#xev-normal-tail-step-4).

::::{figure}
:label: fig-xev-normal-tail-levels

:::{anywidget} figures/normal_tail.mjs
:css: figures/start.css

{
  "figure": "levels",
  "alt": "Rain against return period on a logarithmic axis. Up to ten years the two curves lie on each other and on the data. Then the GEV bends upwards, to 261 millimetres at a hundred years, with a band that opens widely. The normal law flattens at 182, with a narrow band. The storm of 1956 is on the curve of the GEV"
}
:::

The return levels of both laws, with the range of 90 % of the draws. The shaded part is beyond the record.
::::

| Once in | Normal law | GEV |
|---|--:|--:|
| 10 years | 135 mm (125 to 146) | 135 mm (119 to 158) |
| 50 years | 169 mm (157 to 185) | 218 mm (178 to 292) |
| **100 years** | **182 mm** (168 to 198) | **261 mm** (203 to 376) |
| 500 years | 206 mm (190 to 226) | 383 mm (262 to 668) |
| **a day like 1956 comes once in** | **54,000 years** (6,100 to 720,000) | **103 years** (37 to 506) |

At ten years there's no difference at all. That's the trap: where you can check the normal law, it's fine. And look at the ranges. The normal law is wrong by 80 mm if the GEV is right, and gives an error bar of ±15 mm. **Its range tells you how well we know $m$ and $s$. It doesn't tell you that the law itself is wrong.**

:::{dropdown} Code: the levels

```python
for T in (10.0, 50.0, 100.0, 500.0):
    z_normal = normal["location"] + normal["scale"] * norm.isf(1 / T)
    z_gev = gev_return_level(T, gev["location"], gev["scale"], gev["shape"])
    for name, z in (("normal", z_normal), ("GEV", z_gev)):
        low, middle, high = np.quantile(z, [0.05, 0.5, 0.95])
        print(f"once in {T:.0f} years, {name}: {middle:.0f} mm ({low:.0f} to {high:.0f})")
```
:::

(xev-normal-tail-test)=
## Does it hold?

### Does each law fit the record?

As in [1.1](#xev-hottest-day-test), we sort the 88 maxima and ask each law what it expects at each rank:

::::{figure}
:label: fig-xev-normal-tail-check

:::{anywidget} figures/normal_tail.mjs
:css: figures/start.css

{
  "figure": "check",
  "alt": "The 88 maxima against the values that a law expects at their rank. For the normal law the points form a curve that leaves the band at the bottom, in the middle and at the top, and the lowest expected values are negative. For the GEV all points are inside the band"
}
:::

The band is where 90 % of made-up records of 88 years have this rank. Open dots are outside. Switch between the two laws.
::::

With the normal law, 36 of 88 years are outside. The points don't scatter around the line, they bend: too high at both ends and too low in between. **That's the sign to look for**: a record with a longer tail to the right than the law allows. With the GEV, all 88 are inside.

:::{dropdown} Code: the check

```python
rank = (np.arange(1, len(y) + 1) - 0.5) / len(y)
uniform = np.random.default_rng(0).uniform(size=(1000, len(y)))
laws = {"normal": lambda p: norm.ppf(p, m, s), "GEV": lambda p: np.asarray(gev_icdf(p, mu, sigma, xi))}
seen = np.sort(y)
for name, law in laws.items():
    low, high = np.quantile(np.sort(law(uniform), axis=1), [0.05, 0.95], axis=0)
    print(f"{name}: {((seen < low) | (seen > high)).sum()} of {len(y)} outside; at the top it expects {law(rank)[-1]:.0f} mm, and {seen[-1]} came")
```
:::

### Is it all because of 1956?

A fair question. The GEV has one more parameter, and maybe it only uses it to please one dot. So we fit both laws again without that year:

| Fitted without 1956 | Normal law | GEV |
|---|--:|--:|
| 100-year level | 169 mm (157 to 184) | 236 mm (185 to 336) |
| a day like 1956 comes once in | 530,000 years | 163 years |

The GEV without the storm still says that such a day belongs to the climate of València. The other 87 years are enough to see that the tail isn't normal.

We can also leave each year out once, fit the other 87, and ask how probable the missing one was. In total the GEV predicts the 88 years better by 16.0 nats, with a standard error of 6.5. The storm gives 5.2 of them, and the ordinary years the rest.

### What would you have said in 1955?

Stand at the end of a year, and use only what was known then:

::::{figure}
:label: fig-xev-normal-tail-growing

:::{anywidget} figures/normal_tail.mjs
:css: figures/start.css

{
  "figure": "growing",
  "alt": "The 100-year level of both laws at the end of each year from 1955. In 1955 the normal law says 164 millimetres and the GEV 215. The storm of 1956 is above both. Afterwards the normal level jumps to 215 and falls back to 182, and the GEV jumps to 284 and falls to 260"
}
:::

Both 100-year levels, as you'd have computed them at the end of any year from 1955 on.
::::

At the end of 1955 you had 18 years, and the wettest day was 169 mm. With everything we don't know averaged over, the chance of a day like the storm in the next year was **1 in 12,000** for the normal law and **1 in 130** for the GEV. One year later it came.

The storm was above both 100-year levels, 164 and 215 mm. But the range of the GEV went up to 392 mm, and the one of the normal law to 202 mm. So only one of the two had it inside its range.

Now watch the normal law after 1956. Its level jumps by 51 mm because of one day, and then drifts back down over the next 70 years. It has no way to say "this can happen, and it's rare". It can only make everything wider, and the ordinary years talk it out of it again.

:::{aside}
**Averaged over** means that we take the chance from each draw and then the mean of the chances. In [Step 5](#xev-normal-tail-step-5) the return period is the median over the draws instead. The mean is larger, since a few draws have a much heavier tail. For 2025 it's one in 23,000 and one in 88.
:::

### Which range holds the truth?

With València we don't know the truth. So we make records where we do: 400 from the fitted GEV, and 400 from the fitted normal law. Both laws are fitted to each of them.

| The truth is | Years | Fitted law | True level inside the 90 % range | Typical error of the level | Width of the range |
|---|--:|---|--:|--:|--:|
| a GEV, 262 mm | 40 | normal | 14 % | −28 % | 48 mm |
| | | GEV | 92 % | −6 % | 197 mm |
| | 88 | normal | **4 %** | −28 % | 32 mm |
| | | GEV | 91 % | −6 % | 142 mm |
| a normal law, 182 mm | 40 | normal | 89 % | −1 % | 46 mm |
| | | GEV | 90 % | +4 % | 92 mm |
| | 88 | normal | 90 % | 0 % | 30 mm |
| | | GEV | 86 % | +1 % | 45 mm |

Two things to read here:

- **More data doesn't save the wrong law.** From 40 to 88 years the normal law gets narrower and stays 28 % too low. So it's more certain, and more often wrong.
- **The two mistakes don't cost the same.** If you take the GEV and the truth is normal, you pay with a range that's 1.5 to 2 times as wide. If you take the normal law and the truth has a heavy tail, you're too low, and you don't know it.

### When does the normal law do no harm?

Let's go back to Seville, and fit the normal law to the hottest days of [1.1](#xev-hottest-day):

::::{figure}
:label: fig-xev-normal-tail-cities

:::{anywidget} figures/normal_tail.mjs
:css: figures/start.css

{
  "figure": "cities",
  "alt": "Two panels of return levels. In Seville, the normal law and the GEV lie on each other up to a thousand years, and only the band of the GEV is wider. In València, they part after ten years"
}
:::

Left the heat of Seville, right the rain of València, both with the normal law and the GEV.
::::

In Seville the normal law says 46.4 °C for a hundred years, and the GEV 46.6 °C. No difference that matters! The tail of the heat is short ($\xi = -0.22$), and the normal law falls about as fast in this range. So the normal law isn't always wrong. **But you only know that because you fitted the GEV as well.**

Which one do you have in front of you? As a first guess:

- temperature and air pressure often have a short or light tail;
- rain, river flow, wind gusts and methane plumes can have a heavy one.

(xev-normal-tail-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-normal-tail-a1), the years are alike | the climate changes | two halves with different levels | a trend or a covariate ([chapter 7](#xev-ch7), [chapter 8](#xev-ch8)) |
| [A2](#xev-normal-tail-a2), normal maxima | the tail is heavy, or the values can't be negative | the points of the check bend | a GEV |
| [A3](#xev-normal-tail-a3), the limit law | too few storms in a year, or two kinds of storm in one record | the points leave the band at the top | all values over a threshold ([chapter 5](#xev-ch5)) |
| [A4](#xev-normal-tail-a4), the prior on $\xi$ | the record is short | the answer changes with the prior | say so, and try two ([6.2](#xev-shape-prior)) |

(xev-normal-tail-which)=
## Which one to use

| You want | Take |
|---|---|
| a typical year, or a level inside the record | the mean, the median, a normal law: all fine |
| a level beyond the record | the GEV, with its range |
| a quick test of someone's "three sigma" | the check of the ranks: do the points bend? |
| a comparison of two laws | the tail on a logarithmic axis, never the histogram |

If you remember one thing: **beyond the record, the law is the answer. So choose it for its tail, and not for how well it fits the middle.**

That's the end of the whole path. From here on the series takes the pieces apart, and starts with [how to get the maxima out of a record](#xev-ch2). The heavy tail of the rain comes back in [chapter 4](#xev-ch4) and [chapter 5](#xev-ch5).

(xev-normal-tail-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $y_n$ | wettest day of year $n$ | $\mathbb{R}_{\ge 0}$ | mm |
| $N$ | number of years | 88 | — |
| $m$, $s$ | mean and standard deviation of the normal law | $\mathbb{R}$, $\mathbb{R}_{>0}$ | mm |
| $\mu$, $\sigma$ | location and scale of the GEV | $\mathbb{R}$, $\mathbb{R}_{>0}$ | mm |
| $\xi$ | shape of the GEV | $\mathbb{R}$ | — |
| $\Phi$ | distribution function of the standard normal | $[0, 1]$ | — |
| $z$ | distance from the mean, in standard deviations | $\mathbb{R}$ | — |
| $T$ | return period | $\mathbb{R}_{>1}$ | years |
| $z_T$ | $T$-year return level | $\mathbb{R}$ | mm |

One mm of rain is one litre on each square metre. A **nat** is the unit of a difference in log-probability: one nat better means $e \approx 2.7$ times as probable.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-wettest-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-wettest-day). Source of the monthly record: AEMET.
