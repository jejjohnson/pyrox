---
title: "5.1 · The GPD on peaks over a threshold"
subtitle: "Extremes and events · the limit laws"
short_title: "5.1 The GPD"
description: "270 storms in València passed 26.5 mm. By how much? The excess of a storm follows one law with two numbers, the generalised Pareto distribution, whatever the rain itself does. Why there's only one such law, how it moves when you raise the line, why its shape is the shape of the GEV, and what it says that an exponential misses: 1.3 storms like that of 1956 in 88 years, and not 0.03."
label: "xev-gpd"
date: "2026-12-30"
keywords: ["extreme values", "GPD", "generalised Pareto distribution", "peaks over threshold", "excess", "threshold stability", "Pickands", "exponential", "heavy tail", "València", "rainfall", "NumPyro", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GPD: generalised Pareto distribution
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

In [chapter 3](#xev-ch3) we drew a line over the rain of València and kept the storms above it. Now we ask by *how much* a storm passes the line. There's one law for that, the generalised Pareto distribution (GPD), and it needs two numbers: a scale and a shape. We'll see where it comes from: it's the only law that keeps its form when you raise the line. Then we fit it to 270 storms, and check it on storms that it hasn't seen. The shape is 0.27, so the tail is heavy. A storm that's already far above the line can be expected to go even further. If you take an exponential instead, the storm of 1956 should come once in 2,600 years. With the GPD it's about once in 70.

+++

(xev-gpd-problem)=
## The problem

In [3.2](#xev-declustering) we turned 88 years of daily rain into storms: 270 of them went above 26.5 mm. For most of them it was a close call. Half of the storms pass the line by less than 15 mm. But the storm of November 1956 passed it by 236 mm.

What do you do with 270 numbers like that? If you only count them, you can say how often it rains more than 26.5 mm, and nothing about 200 mm. **We need a law for the excess, and it has to hold where we have almost no storms.** We used one in [3.1](#xev-thresholds-step-4) already and didn't say where it comes from. Now we do.

### Running example: 270 storms in València

It's the record of [3.2](#xev-declustering) again: the rain of every day from 1938 to 2025, a line at the 99th percentile, and a storm that's over after two days below the line. Of each storm we keep the wettest day.

::::{figure}
:label: fig-xev-gpd-record

:::{anywidget} figures/gpd.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Dots from 1938 to 2025: every day of rain in grey, and the peaks of 270 storms in blue above an orange line at 26.5 millimetres. A second button drops the line to zero and shows only the excess. Bars at the side show that most excesses are small and one, of November 1956, is 236 millimetres"
}
:::

Every storm above the line. Switch to the excess, and point at a storm. The bars at the side count them.
::::

Look at the bars at the side. Many small ones, fewer and fewer large ones, and one that's alone. That's the shape we want to describe.

(xev-gpd-idea)=
## The idea

**ELI5: the high jump.** A hundred children jump over a bar, and you write down by how much each one clears it. Most clear it by a little, a few by a lot. Now you raise the bar and start again with those who are left. You measure from the *new* bar. And your list looks the same as before: most by a little, a few by a lot. Maybe all numbers got a bit larger, maybe a bit smaller, but it's the same kind of list.

That's the whole reason why there's one law. We raise the line as high as we can, so the law of the excess has to be one that *survives* being cut and measured again. **Only one family does, and it's the generalised Pareto.** It's the same trick as for the GEV in [4.1](#xev-three-types), where taking the maximum of maxima had to give back the same law.

:::{prf:algorithm} A law for the excess
:label: xev-gpd-alg

**Input:** a record, a line $u$, and a rule for what's one storm.

1. Keep the peak $y_j$ of each storm, and take away the line: $e_j = y_j - u$.
2. Give the scale $\sigma$ and the shape $\xi$ a prior.
3. Fit the generalised Pareto to the $e_j$ ([Step 3](#xev-gpd-step-3)).
4. Raise the line and see if the *same* law still describes what's left ([Step 2](#xev-gpd-step-2)).
5. Check it on storms that it hasn't seen.

**Output:** the chance that a storm which passes $u$ also passes anything higher.
:::

(xev-gpd-model)=
## The law of the excess

Let $e > 0$ be the excess of a storm. The generalised Pareto says that it goes beyond $e$ with the chance

$$
S(e) = \left[ 1 + \xi \, \frac{e}{\sigma} \right]^{-1/\xi}
$$ (xev-gpd-eq-survival)

The scale $\sigma$ is in mm, and says how large a normal excess is. The shape $\xi$ has no unit, and says what kind of tail it is:

| Shape | Tail | Where you find it |
|---|---|---|
| $\xi < 0$ | ends at $u - \sigma/\xi$ | temperature ([4.4](#xev-weibull)) |
| $\xi = 0$ | exponential, $S(e) = \mathrm{e}^{-e/\sigma}$ | the border between the two |
| $\xi > 0$ | a power, without an end | rain ([4.3](#xev-frechet)) |

It's the same table as for the GEV, and that's no accident ([Step 4](#xev-gpd-step-4)).

(xev-gpd-step-1)=
### Step 1: A law that forgets

Start with the simplest one, the exponential. Say a storm has passed the line, and it's already 50 mm above it. How much further does it go? With an exponential,

$$
\begin{aligned}
\Pr(E > 50 + e \mid E > 50) &= \frac{\mathrm{e}^{-(50+e)/\sigma}}{\mathrm{e}^{-50/\sigma}} \\
&= \mathrm{e}^{-e/\sigma}
\end{aligned}
$$ (xev-gpd-eq-memory)

The 50 mm are gone from the answer. A storm that's 50 mm above the line can be expected to go exactly as much further as one that has just crossed it. The exponential has no memory. It's the law of the waiting times in [15.1](#xev-homogeneous-poisson), for the same reason.

Is rain like that? Here are the storms above higher and higher lines:

| Line | Storms | They go further by, on average |
|---|--:|--:|
| 26.5 mm | 270 | 26 mm |
| 40 mm | 138 | 32 mm |
| 60 mm | 66 | 39 mm |
| 80 mm | 37 | 42 mm |

No. **A storm that's already large goes further than one that isn't.** Think of a buoy that has just seen a wave of 10 m. You'd be more careful with it than with one that has seen 4 m. So we need a law that's allowed to remember, but still keeps its form.

(xev-gpd-step-2)=
### Step 2: Raise the line

Now do the same with {eq}`xev-gpd-eq-survival`. Raise the line from $u$ to $v$, and look at the storms that are left:

$$
\begin{aligned}
\frac{S(v - u + e)}{S(v - u)}
&= \left[ \frac{\sigma + \xi (v - u) + \xi e}{\sigma + \xi (v - u)} \right]^{-1/\xi} \\
&= \left[ 1 + \xi \, \frac{e}{\sigma_v} \right]^{-1/\xi}
\end{aligned}
$$ (xev-gpd-eq-stable)

It's a generalised Pareto again, with the **same shape** and a new scale:

$$
\sigma_v = \sigma + \xi \, (v - u)
$$ (xev-gpd-eq-scale)

With $\xi > 0$ the scale grows as the line goes up, and that's what the table above shows. With $\xi < 0$ it shrinks, until it's zero at the ceiling. This is called threshold stability, and you can use it as a test: fit once, at the first line, and then raise the line without fitting again.

::::{figure}
:label: fig-xev-gpd-raise

:::{anywidget} figures/gpd.mjs
:css: figures/start.css

{
  "figure": "raise",
  "alt": "The share of storms above a higher line that go further than a given amount, on an axis in steps of ten. Blue dots are the storms, a violet curve with a band is the law that was fitted at 26.5 millimetres and moved up, and a green dashed line is an exponential. At 50 millimetres 95 storms are left, and most dots lie in the band, far above the exponential"
}
:::

The law was fitted at 26.5 mm. Raise the line: the law moves by {eq}`xev-gpd-eq-scale` and nobody fits again. In units of the scale, the violet curve doesn't move at all.
::::

At 50 mm the law says that 94 storms are left, and there are 95. They should go 36 mm further (29 to 46), and they go 35. The exponential is far below.

Now go on to 100 mm. There the law says 54 mm (39 to 81), and the 25 storms above it only go 37 mm further. They're at the lower end of the band. Is that chance, or is our line too low? Hold that thought: it's the question of [5.2](#xev-picking-threshold).

(xev-gpd-step-3)=
### Step 3: Fit it

:::{prf:assumption} The excesses are alike
:label: xev-gpd-a1
:enumerator: A1

The excess of every storm follows one generalised Pareto law with the same $\sigma$ and $\xi$, in 1938 and in 2025, in March and in October.
:::

:::{prf:assumption} The storms are independent
:label: xev-gpd-a2
:enumerator: A2

One storm says nothing about the next one. That's why we [declustered](#xev-declustering).
:::

:::{prf:assumption} The line is high enough
:label: xev-gpd-a3
:enumerator: A3

Above $u$, the law of the excess *is* a generalised Pareto, and not only close to one.
:::

The derivative of $-S$ is the density, and its logarithm summed over the $K$ storms is the log-likelihood:

$$
\begin{aligned}
\ell(\sigma, \xi) = & -K \log \sigma \\
& - \left( 1 + \tfrac{1}{\xi} \right) \sum_{j=1}^{K} \log \left( 1 + \xi \, \tfrac{e_j}{\sigma} \right)
\end{aligned}
$$ (xev-gpd-eq-likelihood)

Try it by hand first.

::::{figure}
:label: fig-xev-gpd-hand

:::{anywidget} figures/gpd.mjs
:css: figures/start.css

{
  "figure": "hand",
  "alt": "Bars for how common each excess is among 270 storms, falling from the left, and a violet curve that two sliders move, one for the scale and one for the shape. The exponential, with shape 0, is 9.9 nats behind the best law, which has a scale of 18.3 millimetres and a shape of 0.32"
}
:::

Two sliders, two numbers. Start from the exponential and try to get to zero nats behind. Then make the shape negative and see what happens.
::::

The best exponential is 9.9 nats behind the best GPD. A nat is a unit of log-likelihood, and ten of them mean that the storms are 20,000 times more likely under the second law. In the figure you hardly see it! It's the far end that counts, and there the bars are only one storm high.

You'll also notice that the sliders pull on each other: a smaller scale with a larger shape gives nearly the same curve. In the posterior their correlation is −0.65.

With the priors that we've used since [1.2](#xev-normal-tail), $\sigma \sim \mathrm{HalfNormal}(50)$ in mm and $\xi \sim \mathcal{N}(0, 0.2^2)$:

| | Median | 90 % range |
|---|--:|--:|
| scale $\sigma$ | 19.2 mm | 16.2 to 22.7 mm |
| shape $\xi$ | **0.27** | 0.16 to 0.41 |

All of the posterior but one part in 100,000 is above zero. València's rain has a heavy tail.

:::{dropdown} Code: the storms, and the fit

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
import xarray as xr
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedParetoDistribution
from pyrox_xtreme.extraction import decluster_runs, quantile_threshold
from pyrox_xtreme.primitives import gpd_survival

jax.config.update("jax_enable_x64", True)

# every day in València, from NOAA's GHCN-Daily
table = pd.read_csv("https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/SP000008416.csv", dtype=str)
table = table[(table.ELEMENT == "PRCP") & table.Q_FLAG.isna()]
rain = pd.Series(table.DATA_VALUE.to_numpy(float) / 10, pd.to_datetime(table.DATE))
rain = rain.reindex(pd.date_range("1938-01-01", "2025-12-31"))
rain = xr.DataArray(rain.to_numpy(), coords={"time": rain.index.to_numpy()}, dims="time")

u = quantile_threshold(rain, 0.99)
# a missing day counts as a dry one
storms = decluster_runs(rain.fillna(0.0), u, min_separation=2).dropna("time")
excess = jnp.asarray(storms.values - u)
print(f"{excess.size} storms above {u:.1f} mm, on average by {excess.mean():.1f} mm")


def heights(excess):
    scale = numpyro.sample("scale", dist.HalfNormal(50.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    numpyro.sample("excess", GeneralizedParetoDistribution(scale, shape), obs=excess)


start = {"scale": excess.mean(), "shape": 0.1}  # start where every storm is possible
kernel = NUTS(heights, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), excess)
post = run.get_samples()
for name in ("scale", "shape"):
    low, middle, high = np.quantile(post[name], [0.05, 0.5, 0.95])
    print(f"{name}: {middle:.2f} ({low:.2f} to {high:.2f})")

# raise the line to 50 mm without another fit
left = excess[excess > 50 - u] - (50 - u)
scale_50 = post["scale"] + post["shape"] * (50 - u)
print(f"above 50 mm: {left.size} storms, {left.mean():.0f} mm further, and the law says {np.median(scale_50 / (1 - post['shape'])):.0f} mm")
```

`GeneralizedParetoDistribution` takes the *excess*. If you forget to take the line away, it runs without an error and gives you a wrong shape.
:::

:::{dropdown} The mean, the spread, and the mean of the bad ones

Three numbers follow from the two of the law. The mean and the variance of the excess are

$$
\begin{aligned}
\mathbb{E}[E] &= \frac{\sigma}{1 - \xi} \\
\operatorname{Var}[E] &= \frac{\sigma^2}{(1 - \xi)^2 (1 - 2 \xi)}
\end{aligned}
$$

The mean only exists for $\xi < 1$, and the variance for $\xi < 1/2$. ([4.3](#xev-frechet-step-3) shows what happens to an average that doesn't exist.)

The third one answers "if it gets bad, how bad on average?" Raise the line to a level $z$ with {eq}`xev-gpd-eq-scale` and take the mean again:

$$
\mathbb{E}[\, y \mid y > z\,] = z + \frac{\sigma + \xi (z - u)}{1 - \xi}
$$

In finance it's called the **expected shortfall**, and it's a better number for a planner than the level itself. The level says where the bad storms begin. This one says what they bring.

```python
from pyrox_xtreme.distributions import GeneralizedParetoDistribution

u, law = 26.5, GeneralizedParetoDistribution(19.2, 0.27)
print(f"a storm passes the line by {law.mean:.0f} mm on average, with a spread of {law.variance**0.5:.0f} mm")
for level in (100.0, 200.0):
    further = law.conditional_excess_mean(level - u)
    print(f"storms above {level:.0f} mm reach {level + further:.0f} mm on average")
```

With the medians of València, a storm above 100 mm brings 153 mm on average, and one above 200 mm brings 290.
:::

(xev-gpd-step-4)=
### Step 4: Why the shape is that of the GEV

In [chapter 4](#xev-ch4) the largest storm of a year had a GEV with location $\mu$, scale $\sigma_\mathrm{y}$ and shape $\xi$. Write $\Lambda(z)$ for the number of storms a year that pass $z$. If storms come independently, a year stays below $z$ with the chance $\mathrm{e}^{-\Lambda(z)}$, and that has to be the GEV. So

$$
\Lambda(z) = \left[ 1 + \xi \, \frac{z - \mu}{\sigma_\mathrm{y}} \right]^{-1/\xi}
$$ (xev-gpd-eq-rate)

And the chance that a storm above $u$ also passes $u + e$ is the ratio of two such numbers. The same algebra as in {eq}`xev-gpd-eq-stable` gives

$$
\begin{aligned}
\frac{\Lambda(u + e)}{\Lambda(u)} &= \left[ 1 + \xi \, \frac{e}{\sigma} \right]^{-1/\xi}, \\
\sigma &= \sigma_\mathrm{y} + \xi (u - \mu)
\end{aligned}
$$ (xev-gpd-eq-gev)

:::{important} The largest of each year and the excess of each storm share one shape
If the yearly maxima follow a GEV with shape $\xi$, the excesses over a high line follow a GPD with the same $\xi$ [@pickands1975; @coles2001].
:::

For València the 88 yearly maxima gave 0.18, with a range from 0.03 to 0.34 ([4.3](#xev-frechet)). The 270 storms give 0.27, from 0.16 to 0.41. The two ranges share most of their length, and the second is a bit narrower. In [5.4](#xev-poisson-gev) we fit both at once.

(xev-gpd-step-5)=
### Step 5: What if the rain isn't Pareto?

It isn't, of course. Nobody says that daily rain follows a GPD. The claim is smaller, and it's the theorem of Pickands, Balkema and de Haan [@balkema1974; @pickands1975]: take (nearly) any law, cut it at a high line, and the excess comes *closer and closer* to a GPD as the line goes up. How fast is another matter.

::::{figure}
:label: fig-xev-gpd-parents

:::{anywidget} figures/gpd.mjs
:css: figures/start.css

{
  "figure": "parents",
  "alt": "Five laws, uniform, normal, exponential, log-normal and Student t, cut at a line that between 20 per cent and 1 in 10,000 of their values pass. The black curve is the law above the line and the wide violet one the closest generalised Pareto, which covers it nearly everywhere"
}
:::

Pick a law, and move the line up. The violet curve is the closest GPD.
::::

| Law | 10 % above the line | 1 % | 1 in 10,000 | A line that goes up for ever |
|---|--:|--:|--:|--:|
| uniform | −1 | −1 | −1 | −1 |
| exponential | 0 | 0 | 0 | 0 |
| normal | −0.14 | −0.09 | −0.05 | 0 |
| log-normal | **0.26** | 0.22 | 0.18 | **0** |
| Student $t$, 4 degrees | 0.16 | 0.23 | 0.25 | 0.25 |

*The shape of the closest GPD.*

Two things here:

- **The fit is good long before the shape is right.** At 10 % the violet curve already covers the black one. That's why the GPD works so well.
- **But the shape you get belongs to your line.** A log-normal has a limit of 0, and with one value in 10,000 above the line you'd still say 0.18. No record is long enough to see the limit. So don't read $\xi = 0.27$ as a constant of nature. It describes the rain between 26 mm and a few hundred, and beyond that you trust the theorem.

(xev-gpd-test)=
## Does it hold?

### Every storm where the law puts it

Sort the storms and ask what each one should be. The largest of 270 should go as far as one storm in some hundreds does, and so on down. The band says what 270 made-up storms from the same law do.

::::{figure}
:label: fig-xev-gpd-straight

:::{anywidget} figures/gpd.mjs
:css: figures/start.css

{
  "figure": "straight",
  "alt": "The 270 excesses in order, against how rare each one should be, on an axis in steps of ten. With the generalised Pareto the dots stay in the band, close to its middle up to one in thirty and below it after that. With the exponential the dots leave the band at one in ten and stay above it"
}
:::

Each storm at the place that its rank gives it. Switch between the two laws, and point at a storm.
::::

With the GPD, 14 of the 270 storms are outside the band, fewer than the 27 you'd expect. With the exponential it's 195. The largest one should have an excess of 165 mm there, and it had 236.

Look at the ten largest again, though. Under the GPD nearly all are below the middle of the band. The law would like the top storms to be a bit larger than they were. We've seen that in [Step 2](#xev-gpd-step-2).

### On storms it hasn't seen

Is there a better law? We hide eleven years, fit five laws to the storms of the other 77, and score them on the hidden ones. Then the next eleven years, and so on.

| Law | Nats ahead of the GPD, on hidden storms | Storms above 100 mm | Above 150 mm | Above 262 mm |
|---|--:|--:|--:|--:|
| **GPD** | 0 | 20 | 7.5 | 1.7 |
| exponential | −9.4 ± 4.2 | 16 | 2.4 | **0.03** |
| gamma | +2.9 ± 3.8 | 21 | 5.0 | 0.2 |
| Weibull | +3.8 ± 3.1 | 22 | 6.2 | 0.5 |
| log-normal | −23.8 ± 5.5 | 33 | 19 | 8.2 |
| *seen in 88 years* | | *25* | *6* | *1* |

The exponential and the log-normal lose. But look at the gamma and the Weibull! They're as good as the GPD, even a little ahead, though not by more than chance. And for the storm of 1956 the five laws differ by a factor of 250.

**So the storms don't choose the GPD. The theorem does.** 270 storms can tell you which laws fit up to 150 mm. They can't tell you what happens after the largest one, and there you need a reason to go on. The gamma and the Weibull only describe these storms, and nothing says that they also hold for a higher line. The GPD is the one that has to.

:::{aside}
This Weibull is a law for all sizes of excess, the one that engineers use for wind. It isn't the bounded GEV of [4.4](#xev-weibull).
:::

### Days or storms?

If you skip the declustering and take all 319 days, you get a shape of 0.25 (0.14 to 0.37) in place of 0.27 (0.16 to 0.41). For rain that forgets this fast it hardly matters. For heat it would ([3.2](#xev-declustering-test)).

(xev-gpd-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| you gave it the excess | the line is still in the numbers | a shape far below zero | take $u$ away |
| [A1](#xev-gpd-a1), alike | the storms of autumn are larger | one season above the band | a scale for each season ([7.4](#xev-harmonics)) |
| [A2](#xev-gpd-a2), independent | days of one storm count twice | a range that's too narrow | [decluster](#xev-declustering) |
| [A3](#xev-gpd-a3), high enough | ordinary rain is in the list | the shape changes as the line goes up | [5.2](#xev-picking-threshold) |

(xev-gpd-which)=
## Which one to use

| You have | Use |
|---|---|
| every day, or every storm | the GPD on the excess |
| only the largest of each year | the GEV ([4.1](#xev-three-types)) |
| a reason why the tail must be light | the exponential, and check it as above |
| an interest in *all* rain, also the light one | a gamma for the bulk, and the GPD only above the line |

If you remember one thing: **the GPD is what's left of any law when you cut it high enough and measure from the cut.** That's why you may use it where you have no storms.

Next is [how high is high enough](#xev-picking-threshold).

(xev-gpd-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $u$, $v$ | the line, and a higher one | $\mathbb{R}_{\ge 0}$ | mm |
| $y_j$ | peak of storm $j$ | $\mathbb{R}$ | mm |
| $e_j$, $e$ | excess of storm $j$, $y_j - u$, and any excess | $\mathbb{R}_{>0}$ | mm |
| $K$ | how many storms are above $u$ | $\mathbb{N}$ | — |
| $S$ | chance that an excess goes beyond a value | $[0, 1]$ | — |
| $\sigma$, $\sigma_v$ | scale of the GPD at the line $u$, and at $v$ | $\mathbb{R}_{>0}$ | mm |
| $\xi$ | shape of the GPD and of the GEV | $\mathbb{R}$ | — |
| $\mu$, $\sigma_\mathrm{y}$ | location and scale of the GEV of a year | $\mathbb{R}$, $\mathbb{R}_{>0}$ | mm |
| $\Lambda(z)$ | storms a year that pass $z$ | $\mathbb{R}_{\ge 0}$ | 1/year |
| $\ell$ | log-likelihood | $\mathbb{R}$ | nats |

The contents page writes $\tilde{\sigma}$ for the scale of the GPD. Here it's $\sigma$, since the GEV comes in only once.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-valencia-peaks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-valencia-peaks). Source of the days: NOAA [@menne2012].
