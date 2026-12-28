---
title: "14.4 · Gaps and limits: missing, censored, missing for a reason"
subtitle: "Gaussian processes · the data"
short_title: "14.4 Gaps and limits"
description: "Mercury freezes at −38.8 °C, and a winter in Yakutsk is often colder. We hide these days from 45 real winters. If we leave them out, half of the warming of the winters disappears. One line in the likelihood brings it back. We also look at what a gap does to each of the four forms of a Gaussian process. At the end, chapter 14 and Part III on one page."
label: "gp-gaps"
date: "2026-12-28"
keywords: ["Gaussian processes", "missing data", "censored data", "detection limit", "missing not at random", "Kalman filter", "Yakutsk", "climate trend", "pyrox"]
abbreviations:
  GP: Gaussian process
  FFT: fast Fourier transform
  EP: expectation propagation
---

+++ {"part": "abstract"}

Every long record has gaps, and most of the time we just skip them. Sometimes this is exactly right, and sometimes it is the largest mistake of the whole analysis. The difference is *why* the reading is missing. We take 45 winters from Yakutsk in Siberia and read them with a mercury thermometer, which freezes at −38.8 °C. So the coldest days have no number. If we leave them out, then the winters warm by 0.5 °C in ten years, and in truth it is 1.1 °C. If we tell the model "it was colder than this", we get 1.0 °C, from the same readings. Even if the journal gives no reason for its gaps, the model finds it for 94 % of them. Before that we look at the harmless gaps, and at what they do to each of the four forms of a GP. This page also closes the chapter and Part III.

+++

(gp-gaps-problem)=
## The problem

There are three kinds of missing readings, and they need three answers:

- **Missing for no reason.** The battery was flat. The gap says nothing about the value.
- **Beyond a limit.** The instrument says "less than 0.05", or "more than 10 km". There is no number, but we know a side. Such a reading is *censored*.
- **Missing because of the value, and nobody says so.** The line in the journal is empty. Maybe the observer was ill. Maybe the storm took the gauge.

In oceanography and remote sensing you meet all of them: nutrients below the detection limit, a Secchi disk that still can be seen at the bottom, clouds over warm water, a buoy that breaks in the highest waves.

### Running example: Winters without their coldest days

Mercury freezes at −38.83 °C. How people found this out, with thermometers in very cold places, is a nice story [@blagden1783]. In Yakutsk (62° N) this is a normal temperature for January. **How cold were the winters, if all that we have is a mercury thermometer? And do they get warmer?**

::::{figure}
:label: fig-gp-gaps-data

:::{anywidget} figures/gaps.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "The daily temperatures of the winter 1982/83, from November to March. Between the end of November and the middle of February most of the days lie below the dotted line at minus 38.8 degrees and are drawn as open orange circles. In March the temperature rises to minus 10. Grey marks at the top show the forgotten days"
}
:::

The temperatures are real, daily means from NOAA [@gsod]. The thermometer is ours: we hide the orange days, and also a tenth of all days for no reason.
::::

We made the gaps ourselves, so we know the truth and can judge. In 45 winters, one quarter of all days are too cold for mercury. In the first ten winters it was 52 days in a winter, in the last ten only 24.

:::{dropdown} Code: one winter

```python
import csv
import datetime as dt
import io
import urllib.request

import numpy as np

LIMIT, START = -38.83, dt.date(1982, 11, 1)  # °C, where mercury freezes
celsius = np.full(150, np.nan)
for year in (1982, 1983):
    url = f"https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{year}/24959099999.csv"  # Yakutsk
    for r in csv.DictReader(io.StringIO(urllib.request.urlopen(url, timeout=120).read().decode())):
        day = (dt.date.fromisoformat(r["DATE"]) - START).days
        if 0 <= day < 150 and int(r["TEMP_ATTRIBUTES"]) >= 4:
            celsius[day] = (float(r["TEMP"]) - 32) / 1.8

cold = celsius < LIMIT
forgotten = np.random.default_rng(0).random(150) < 0.1
print(f"{cold.sum()} frozen days, {(forgotten & ~cold).sum()} other days forgotten")
```
:::

(gp-gaps-idea)=
## The idea

**ELI5: a friend who doesn't answer.** You ask some friends how the exam was. Two don't answer. If one of them lost their phone, this tells you nothing, so you forget about it. But if you know that people keep quiet when it went badly, then the silence is an answer. It isn't as good as a number, but it would be silly to throw it away, and very silly to say "everybody who answered passed, so all is fine".

:::{prf:algorithm} What to do with a gap
:label: gp-gaps-alg

**Input:** readings, gaps, and what you know about their reason.

1. Ask if the chance of a gap depends on the value that you would have seen.
2. No: drop the reading. It costs you data, but the answer stays right ([Step 1](#gp-gaps-step-1)). Look at what it does to your solver ([Step 2](#gp-gaps-step-2)).
3. Yes, and the journal says so: use the probability of being beyond the limit ([Step 3](#gp-gaps-step-3)).
4. Yes, but it doesn't say so: use the probability of a gap, with both reasons in it ([Step 4](#gp-gaps-step-4)).
5. The likelihood isn't Gaussian any more, so take one of the methods of chapter 11.

**Output:** the function, and a distribution for each hidden reading.
:::

(gp-gaps-model)=
## The model

:::{prf:assumption} A winter
:label: gp-gaps-a1
:enumerator: A1

$$
f(t) \sim \mathcal{GP}(m(t), \; \sigma_w^2 + k(t, t'))
$$ (gp-gaps-eq-prior)

$m(t)$ is a parabola over the 150 days. Each winter as a whole can be colder or warmer by $\sigma_w$, and $k$ is a Matérn-3/2 kernel for the weather, with a size and a length of some days.
:::

:::{prf:assumption} The thermometer
:label: gp-gaps-a2
:enumerator: A2

$$
y_n = f(t_n) + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma^2)
$$ (gp-gaps-eq-noise)

It shows a number if $y_n > c$, with $c = -38.83$ °C. We know $c$.
:::

:::{prf:assumption} The observer
:label: gp-gaps-a3
:enumerator: A3

$$
p(r_n = 0 \mid y_n) = \begin{cases} 1 & y_n \le c \\ \pi & y_n > c \end{cases}
$$ (gp-gaps-eq-gap)

where $r_n = 1$ means that there is a number in the journal. On warm days the observer forgets it with the chance $\pi$.
:::

:::{aside}
**A3 breaks** if the observer is also more likely to stay at home when it is cold. Then the chance rises slowly and not in one step, as for the [floats under the ice](#gp-unknowns-step-11).
:::

(gp-gaps-step-1)=
### Step 1: When you can forget the gap

Uses [A1](#gp-gaps-a1) and [A2](#gp-gaps-a2).

What we have is the readings *and* the pattern of the gaps $\vect{r}$. So in principle the likelihood is

$$
p(\vect{y}_\text{obs}, \vect{r} \mid f) = \int p(\vect{y} \mid f) \, p(\vect{r} \mid \vect{y}) \, \mathrm{d} \vect{y}_\text{mis}
$$ (gp-gaps-eq-full)

with $\vect{y}_\text{obs}$ the readings that we have and $\vect{y}_\text{mis}$ the ones that we don't. If the chance of a gap doesn't depend on $\vect{y}_\text{mis}$, then $p(\vect{r} \mid \vect{y})$ goes in front of the integral, and it doesn't contain $f$. What is left is

$$
p(\vect{y}_\text{obs}, \vect{r} \mid f) \propto p(\vect{y}_\text{obs} \mid f)
$$ (gp-gaps-eq-ignorable)

So you drop the readings and go on. This is {term}`ignorable <Ignorable gap>` [@rubin1976], and it is *exact*. You don't have to fill in the gaps first. In fact you shouldn't: a filled value looks like a reading, and the error bars get too small.

Note that a gap may depend on readings that you *have*. If the gauge is switched off after each day with a storm, then the next day is missing for a reason, but the reason is in the data. This is harmless too.

(gp-gaps-step-2)=
### Step 2: What a gap does to each form

Uses [Eq. %s](#gp-gaps-eq-ignorable).

Dropping a reading is easy to say. But some fast solvers live from the fact that *nothing* is missing. Press the buttons.

::::{figure}
:label: fig-gp-gaps-forms

:::{anywidget} figures/gaps.mjs
:css: figures/start.css

{
  "figure": "forms",
  "alt": "Four panels for 16 days. The covariance loses a row and a column with each gap. The precision keeps its three diagonals, and only one number on the diagonal gets smaller. The matrix between the waves is diagonal without a gap, and full with one. In the chain of states one arrow from a reading is gone"
}
:::

Computed live. The three matrices are the ones that you have to solve with.
::::

| Form | What a gap does | What you lose |
|:--|:--|:--|
| Moment, $\mat{K}_{oo} + \sigma^2 \mat{I}$ | drops a row and a column | nothing. But a product of two matrices ([Kronecker](#gp-grid)) is no product any more |
| Precision, $\mat{Q} + \mat{W}$ | adds 0 instead of $1/\sigma^2$ on the diagonal | nothing |
| Spectral, $\gmat{\Lambda} + \sigma^2 \mat{I}$ | couples all waves | the solve with one FFT |
| State space | skips the update of this day | nothing |

$\mat{K}_{oo}$ is the covariance between the readings that we have, $\mat{Q}$ the precision of the states, $\mat{W}$ the diagonal matrix of what the readings add, and $\gmat{\Lambda}$ the power of each wave.

The two forms that lose something lose it for the same reason. Their trick needs the *whole* grid. The repair is also the same: keep the full grid in the prior and look at it through a mask. Then the product with the matrix is still fast, and conjugate gradients need nothing else ([8.4](#gp-holes)). We tried this on 4,096 days with 10 % of them missing:

| Form | Without gaps | With gaps |
|:--|:--|:--|
| Moment | one Cholesky factor of size 4,096 | one of size 3,672, 28 % less work |
| Precision | a band of width 3 | the same band |
| Spectral | one FFT solve, 0.1 ms | 72 steps of conjugate gradients, 9 ms |
| State space | 4,096 steps, all with an update | 4,096 steps, 3,672 with an update |

The means of the four are the same up to $3 \times 10^{-7}$ °C, away from the ends of the record.

:::{dropdown} Code: a gap in the filter and in the covariance, with `MaskedLGSSM`

```python
import gaussx_infer as gi
import jax
import jax.numpy as jnp
import lineax as lx
import pyrox_ssm as ps
from kernellib.functional import matern_kernel
from pyrox_gauss import MaskedLGSSM

jax.config.update("jax_enable_x64", True)
size, length, noise = 6.3, 2.1, 1.0  # °C, days, °C: learned with the limit in the model
day = jnp.arange(150.0)
curve = lambda t: -39.2 + 23.6 * ((t - 74.5) / 74.5) ** 2  # the mean of a winter
seen = jnp.asarray(~forgotten)
y = jnp.asarray(celsius) - curve(day)  # here the forgotten days are the only gaps

# the filter skips a day without a reading ...
weather = ps.MarkovGPPrior(ps.MaternSDE(size**2, length, order=1), day)
steps = weather.as_lgssm(jnp.array(noise**2))
start = weather.initial_covariance()
chain = MaskedLGSSM(steps.transition[1], steps.obs_model, steps.process_noise[1], noise**2 * jnp.eye(1), jnp.zeros(2), start, n_steps=150, obs_mask=seen[:, None])
one = chain.log_prob(jnp.where(seen, y, jnp.nan)[:, None])

# ... and the moment form drops its row and its column
x = day[seen][:, None]
K = matern_kernel(x, x, size**2, length, 1.5) + noise**2 * jnp.eye(len(x))
two = gi.gaussian_log_prob(jnp.zeros(len(x)), lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag), y[seen])
print(f"evidence with {int((~seen).sum())} gaps: filter {one:.6f}, moment {two:.6f}")
```

The evidence is −375.350373 in both. The masked values can be `nan`, they are never read.
:::

(gp-gaps-step-3)=
### Step 3: Colder than the limit

Uses [Eq. %s](#gp-gaps-eq-noise).

Now to the frozen days. The journal says "frozen", so we know $y_n \le c$. The probability of this is

$$
p(y_n \le c \mid f_n) = \Phi\left( \frac{c - f_n}{\sigma} \right)
$$ (gp-gaps-eq-censored)

with $\Phi$ the cumulative distribution of a standard normal. This is the integral of [Eq. %s](#gp-gaps-eq-full) for one day. Readings with a number keep their normal likelihood. That's all: **one factor for each day, and only its shape changes.** In statistics this is called a Tobit model [@tobin1958].

What do people do instead? There are two popular repairs, and both are wrong in the same direction:

- **Leave the frozen days out.** Then nobody tells the model that it was cold.
- **Write down the limit,** −38.83 °C, or half of the detection limit for a nutrient. Then the model believes that it was never colder. And since many days in a row have the *same* number, it is also very sure.

The factor isn't Gaussian, so the posterior isn't either. We replace it by a [Gaussian site](#gp-sites), whose moments are known for $\Phi$. In our fits we use [expectation propagation](#gp-ep), and learn the settings with its evidence.

(gp-gaps-step-4)=
### Step 4: Nobody says why

Uses [A3](#gp-gaps-a3).

Now the line in the journal is just empty. It was either frozen or forgotten. With [Eq. %s](#gp-gaps-eq-gap) the chance of an empty line is

$$
p(r_n = 0 \mid f_n) = \pi + (1 - \pi) \, \Phi\left( \frac{c - f_n}{\sigma} \right)
$$ (gp-gaps-eq-unsaid)

and a day with a number gets the extra factor $1 - \pi$. Look at the ends. For $\pi = 0$ this is the censored day of [Step 3](#gp-gaps-step-3). If the forgotten days are very common, the curve gets flat, and the gap says nothing, as in [Step 1](#gp-gaps-step-1). So this one formula has all three kinds of gaps in it, and $\pi$ is learned with the other settings.

::::{figure}
:label: fig-gp-gaps-day

:::{anywidget} figures/gaps.mjs
:css: figures/start.css

{
  "figure": "day",
  "alt": "A dashed bell around minus 38 degrees is what the neighbours expect. The orange chance of a gap is one below minus 38.8 degrees and zero above. The blue result is the left part of the bell only. If the journal says nothing, a small part on the warm side stays"
}
:::

Computed live, for one hidden day. Move the expectation of the neighbours to −30 °C and to −45 °C.
::::

The neighbours do most of the work here. If they say −45 °C, then an empty line is surely a frozen day. If they say −28 °C, the observer forgot. And close to the limit it stays open, as it should.

:::{dropdown} Code: both likelihoods, with `DistLikelihood`

```python
import numpyro.distributions as dist
from jax.scipy.stats import norm
from pyrox.likelihoods import DistLikelihood


class Mercury(dist.Distribution):
    """A reading of 𝒩(f, σ²). The value `LIMIT` stands for "no number": frozen, or forgotten with the chance `lost`."""

    support = dist.constraints.real

    def __init__(self, f, lost):
        self.f, self.lost = f, lost
        super().__init__(jnp.shape(f))

    def log_prob(self, y):
        frozen = norm.logcdf((LIMIT - self.f) / noise)
        gap = jnp.logaddexp(jnp.log(self.lost), jnp.log1p(-self.lost) + frozen)
        return jnp.where(y <= LIMIT, gap, jnp.log1p(-self.lost) + norm.logpdf(y, self.f, noise))


winter = ps.MarkovGPPrior(ps.SumSDE((ps.ConstantSDE(jnp.array(1.5**2)), ps.MaternSDE(size**2, length, order=1))), day, mean_fn=curve)
sites = ps.PosteriorLinearizationMarkov(max_iter=200)
hidden = cold & ~forgotten


def read(journal, use, lost):
    likelihood = DistLikelihood(lambda f, theta, d: Mercury(f, theta["lost"]), theta={"lost": jnp.array(lost)})
    fit = winter.condition_nongauss(likelihood, jnp.asarray(journal), strategy=sites, mask=jnp.asarray(use))
    return np.asarray(fit.q_mean)


number = np.where(cold | forgotten, LIMIT, celsius)
filled = {
    "leave them out": read(number, ~cold & ~forgotten, 1e-9),
    "colder than the limit": read(number, ~forgotten, 1e-9),
    "no reason given": read(number, np.ones(150, bool), 0.1),
}
for way, f in filled.items():
    print(f"{way}: frozen days {f[hidden].mean():.1f} °C, typical error {np.sqrt(np.mean((f - celsius)[hidden] ** 2)):.1f} °C")
print(f"in truth: {celsius[hidden].mean():.1f} °C")
```

`DistLikelihood` takes any NumPyro distribution, so we write one for the thermometer. The three ways give −36.4, −45.9 and −45.1 °C for the frozen days of this winter, and in truth it was −43.6 °C. We take `PosteriorLinearizationMarkov` here. The second likelihood has two bumps, and the parallel EP in pyrox-ssm didn't converge with it. In GeoBench we use our own EP, which lets a site have a negative precision: an empty line on a warm day makes the model *less* sure than before.
:::

(gp-gaps-test)=
## Does it hold?

We learn the settings from every fourth winter, and judge on the 33 others. Every way learns its own settings, from what it can see. Here is what each one makes of a winter:

::::{figure}
:label: fig-gp-gaps-ways

:::{anywidget} figures/gaps.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "The black line is the true temperature of the winter 1982/83. If the frozen days are left out, the filled values lie at minus 35 and up to 20 degrees too warm. With the limit in the model they lie at minus 45, below the dotted line, and their ranges contain the black line"
}
:::

Computed. The model never sees a hidden temperature, only that there is a gap.
::::

| What we do with the frozen days | Typical error on them | Mean error | 90 % ranges that hold |
|:--|--:|--:|--:|
| Leave them out | 8.8 °C | +7.8 °C | 55 % |
| Write down the limit | 5.5 °C | +4.4 °C | 33 % |
| Colder than the limit, [Eq. %s](#gp-gaps-eq-censored) | **2.9 °C** | −1.0 °C | 92 % |
| No reason given, [Eq. %s](#gp-gaps-eq-unsaid) | 3.0 °C | **−0.6 °C** | 95 % |

- **The limit repairs most of the error,** from 8.8 to 2.9 °C, without one more reading.
- **It isn't perfect.** The frozen days come out 1 °C too cold. We only see the warm side of the cold days, and how far it goes down on the other side is a guess from the Gaussian. The real cold side is shorter.
- **The reason can be found.** We never tell the last way which gap is which. For 94 % of them it says correctly if the day was frozen or forgotten, and it learns $\pi = 11$ %. We used 10 %.
- **The limit also spoils the good days.** Look at the *forgotten* days, which are harmless. Their typical error is 2.9 °C with the limit in the model, and 4.9 °C if the frozen days are left out, because the settings and the neighbours are wrong.

And now the question from the beginning. Do the winters get warmer?

::::{figure}
:label: fig-gp-gaps-trend

:::{anywidget} figures/gaps.mjs
:css: figures/start.css

{
  "figure": "trend",
  "alt": "Means of 45 winters with straight lines. In truth they rise from minus 34 to minus 29 degrees. If the frozen days are left out the line starts at minus 31 and rises only half as fast. With the limit in the model the line lies on the dashed one of the truth"
}
:::

Computed, for all 45 winters. A gap counts with its filled value.
::::

| | Warming in ten years |
|:--|--:|
| Mean of all numbers in the journal, no model | 0.18 °C |
| Leave the frozen days out | 0.51 °C |
| Write down the limit | 0.72 °C |
| Colder than the limit | 1.03 °C |
| No reason given | 1.00 °C |
| **The truth** | **1.07 °C** |

**The gaps don't only make the winters too warm, they also hide the trend.** The old winters lose 52 days and the new ones 24, so the old ones look much warmer than they were. If you average what is in the journal, more than 80 % of the warming is gone. A bias that stays the same is easy to live with. This one changes with the climate, and it is the same with clouds, ice and detection limits.

(gp-gaps-cost)=
## What it costs

| Way | One step of the fit | Learning from 12 winters |
|:--|:--|--:|
| Gaps left out | $\mathcal{O}(N^3)$ for each winter | 4 s |
| Limit or unknown reason | the same, once for each of 40 rounds of EP | about 1 min |

A non-Gaussian likelihood costs you the rounds, nothing else. With a [filter](#gp-fast-sites) for each round it is $\mathcal{O}(N)$, and this is what the code above does.

(gp-gaps-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-gaps-a1), Gaussian weather | the hidden side has another shape than the side that you see | hidden values that are too far out, as the 1 °C here | knowledge of the hidden side: a floor, or a few readings from a better instrument |
| [A2](#gp-gaps-a2), a known limit | it changes with the instrument or the laboratory | a pile of readings close to one value | a limit for each period |
| [A3](#gp-gaps-a3), one reason and a sharp step | there are more reasons, or a soft step | gaps where the model expects none | a sigmoid with its own settings ([Part III, step 11](#gp-unknowns-step-11)) |
| the gap depends on something that we know nothing about | always possible | **nothing** | say it, and try how much the answer changes with another $\pi$ |

The last line is the important one. From the readings alone you can't prove that a gap is harmless. You need to know something about the instrument.

(gp-gaps-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| the gap has nothing to do with the value | drop it. In a series use the filter, on a grid a mask |
| the instrument says "below" or "above" | [Eq. %s](#gp-gaps-eq-censored) |
| the instrument is silent, and you know when it fails | [Eq. %s](#gp-gaps-eq-unsaid) |
| only a few percent are beyond the limit, and you need the mean of the rest | drop them, and say so |
| you need a trend, an extreme or a budget | never drop them |
| the value can't be below a limit at all (rain, concentrations) | this is no gap, but another likelihood ([11.1](#gp-zoo)) |

If you remember one thing: **ask why the reading is missing, before you ask how to fill it.**

(gp-gaps-chapter)=
### Chapter 14 on one page

All four pages took one line of the textbook, "the inputs are known, the noise is the same everywhere, and all readings are there", and crossed out a part of it.

| | What isn't true | Example | What came out |
|:--|:--|:--|:--|
| [14.1](#gp-raft) | the input is known | a lost raft in the Kuroshio | average the prediction over the place. With an RBF kernel this is a formula |
| [14.2](#gp-lvm) | there *is* an input | temperature profiles south of Australia | one hidden number on a curve is as good as six of PCA, if it keeps its error bar |
| [14.3](#gp-uneven) | the noise is the same everywhere | a year on Svalbard | a second GP for the noise. A range that is right on average can be wrong in every month |
| 14.4 | all readings are there | winters in Yakutsk | the reason of a gap is a reading too. Without it, most of a trend can disappear |

(gp-gaps-part)=
### Part III on one page

Part III was about everything that isn't $f$.

| Chapter | What is unknown | In one sentence |
|:--|:--|:--|
| 12: [mean](#gp-mean) and [kernel](#gp-deep-kernel) | the shape of the prior | put in what you know as physics, and be careful with networks when readings are few |
| 13: [three ways](#gp-three-ways), [priors](#gp-fast-priors), [the ridge](#gp-ridge), [many tops](#gp-tops), [groups](#gp-groups) | the settings | for a map take the best ones, for a forecast far from the data average over them |
| 14: [inputs](#gp-raft), [hidden inputs](#gp-lvm), [noise](#gp-uneven), gaps | the data themselves | write down how the data came to you, and make it a part of the likelihood |

In all of them the same thing happened. What you leave out of the model doesn't go away. It ends up in the error bars, and there you don't see it until you test on data that the model doesn't know. [Part IV](#gp-part-4) goes on with many functions at once.

(gp-gaps-words)=
## Words and symbols

{term}`Ignorable gap` is explained in [Part III](#gp-unknowns-glossary), {term}`Censored reading` in [11.1](#gp-zoo).

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{y}$, $\vect{y}_\text{obs}$, $\vect{y}_\text{mis}$ | all temperatures, those with a number, those without | $\mathbb{R}^{150}$ and parts of it | °C |
| $\vect{r}$, $r_n$ | 1 for a number in the journal, 0 for a gap | $\{0, 1\}^{150}$ | — |
| $t_n$ | day of the winter | $\mathbb{R}$ | days |
| $f$, $m$ | the temperature without the noise, and its mean curve | $\mathbb{R}$ | °C |
| $\sigma_w$ | spread of whole winters | 1.5 | °C |
| $\sigma$ | noise | 1.0 | °C |
| $c$ | the limit | −38.83 | °C |
| $\pi$ | share of forgotten days | 0.11 | — |
| $\Phi$ | cumulative distribution of a standard normal | $[0, 1]$ | — |
| $\mat{K}_{oo}$, $\mat{Q}$, $\mat{W}$, $\gmat{\Lambda}$ | what each form solves with, [Step 2](#gp-gaps-step-2) | square | °C², °C⁻², °C⁻², °C² |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-frozen-mercury/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-frozen-mercury).
