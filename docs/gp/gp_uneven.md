---
title: "14.3 · Uneven noise: a heteroscedastic GP"
subtitle: "Gaussian processes · the data"
short_title: "14.3 Uneven noise"
description: "On Svalbard a day in January is easily 8 °C away from its mean, and a day in July only 2 °C. A Gaussian process with one noise is too sure in winter and too careful in summer. We give the noise a Gaussian process of its own, and see when it can tell noise from signal, and when it can't."
label: "gp-uneven"
date: "2026-12-28"
keywords: ["Gaussian processes", "heteroscedastic noise", "variational inference", "input-dependent noise", "temperature", "Svalbard", "anomalies", "calibration", "pyrox"]
abbreviations:
  GP: Gaussian process
  RBF: radial basis function
  KL: Kullback-Leibler
---

+++ {"part": "abstract"}

So far every reading had the same noise. In nature this is rare. We take daily temperatures from Longyearbyen on Svalbard, where winter days scatter four times as much as summer days, and ask how unusual two days were that both were 11 °C too warm. With one noise they look the same. With a second Gaussian process for the noise, the day in July is 5.9 standard deviations from its mean and the day in January 1.3. The second GP is cheap, it only needs one extra number for each reading. But it can confuse noise with signal, and we will see when: if we give it *every* day of a year, the forecast gets worse than with one day in eight.

+++

(gp-uneven-problem)=
## The problem

In $y = f(x) + \varepsilon$ the noise is everything that we don't explain with $f$. In a normal GP regression it has one variance $\sigma^2$ for all readings. Two things go wrong if this is not true:

- **The ranges are wrong.** They are too narrow where the noise is large, and too wide where it is small. On average they can still look perfect.
- **The mean is not as good as it could be.** All readings count the same, so the bad ones pull too much, and the good ones too little.

### Running example: Which day was strange?

On 28 July 2020 the daily mean at Longyearbyen (Svalbard, 78° N) was 17.9 °C. On 7 January 2013 it was −1.8 °C. Both days were 11 °C warmer than normal for their time of the year. **Which of the two was unusual?**

::::{figure}
:label: fig-gp-uneven-data

:::{anywidget} figures/uneven.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Grey dots of 25 years over the day of the year. In winter they fill everything from minus 35 to plus 3 degrees, in July a narrow band from 3 to 12 degrees. The orange day in July lies far above the band, the orange day in January lies inside of the cloud"
}
:::

The real data: daily mean temperatures from NOAA's Global Surface Summary of the Day [@gsod].
::::

You can see the answer. The day in January lies within the cloud, and the day in July is far outside. In winter it depends on the wind if the air comes from the warm Atlantic or from the ice, and this makes 20 °C of difference. In July there is melting snow and ice water all around, and it keeps every day close to 6 °C.

But we see this only because we have 25 years. **Can we also learn it from three years, with one day in eight?** These are the 137 blue dots. We have the other years to judge.

:::{dropdown} Code: 25 years of daily temperatures

```python
import csv
import datetime as dt
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def temperatures(year):
    """Day of the year and daily mean in °C at Longyearbyen airport (NOAA, Global Surface Summary of the Day)."""
    url = f"https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{year}/01008099999.csv"
    rows = csv.DictReader(io.StringIO(urllib.request.urlopen(url, timeout=120).read().decode()))
    good = [r for r in rows if float(r["TEMP"]) < 900 and int(r["TEMP_ATTRIBUTES"]) >= 4]
    day = [dt.date.fromisoformat(r["DATE"]).timetuple().tm_yday for r in good]
    return np.array(day, float), np.array([(float(r["TEMP"]) - 32) / 1.8 for r in good])


with ThreadPoolExecutor(8) as pool:
    years = dict(zip(range(1981, 2006), pool.map(temperatures, range(1981, 2006))))
learn = [years.pop(year) for year in (1985, 1990, 1995)]
x, y = (np.concatenate([a[i][::8] for a in learn]) for i in (0, 1))  # one day in eight
x_test, y_test = (np.concatenate([a[i] for a in years.values()]) for i in (0, 1))
print(f"{len(x)} days to learn from, {len(x_test)} for the test")
```
:::

(gp-uneven-idea)=
## The idea

**ELI5: two colleagues.** You ask two colleagues each day how warm it will be tomorrow. The first one gives you a number. The second one never gives a number for the temperature. This colleague only says "today you can trust the number to two degrees" or "today it may be wrong by ten". To learn this, you only need the old errors of the first one, and to know that the trust doesn't jump from one day to the next.

The first colleague is $f$, the second one is $g$. Both are smooth, so both are GPs.

:::{prf:algorithm} A GP with uneven noise
:label: gp-uneven-alg

**Input:** $N$ readings, a kernel for $f$ and one for $g$.

1. Guess the noise of each reading ([Step 1](#gp-uneven-step-1)).
2. With this noise, $f$ is an ordinary GP: solve it exactly ([Step 2](#gp-uneven-step-2)).
3. Improve the guess and all settings together, with one score ([Step 3](#gp-uneven-step-3)).
4. For a new day, predict $f$ and $g$, and put the uncertainty of both into the range ([Step 4](#gp-uneven-step-4)).

**Output:** a mean and a spread for each day.
:::

(gp-uneven-model)=
## The model

:::{prf:assumption} A smooth season
:label: gp-uneven-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(m, k_f)
$$ (gp-uneven-eq-f)

$f$ is the mean temperature of a day of the year. Its kernel is periodic, so that 31 December and 1 January are neighbours. Its length $\ell_f$ is given in days.
:::

:::{prf:assumption} A smooth noise
:label: gp-uneven-a2
:enumerator: A2

$$
\begin{aligned}
y_n &= f(x_n) + e^{g(x_n)/2} \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, 1) \\
g &\sim \mathcal{GP}(\mu_g, k_g)
\end{aligned}
$$ (gp-uneven-eq-model)

$g$ is the logarithm of the noise *variance*, so the variance $e^{g}$ is always positive. Its kernel is periodic too, with its own size and length.
:::

:::{aside}
**A2 breaks** in winter, a bit. The cold side of the cloud is longer than the warm side, and a Gaussian has two equal sides.
:::

:::{prf:assumption} Independent readings
:label: gp-uneven-a3
:enumerator: A3

If you know $f$ and $g$, then the noise of one reading says nothing about the next one.
:::

:::{aside}
**A3 breaks** for days in a row. A warm week is a warm week. [Step 5](#gp-uneven-step-5) shows what happens then.
:::

You have seen such a noise in [Part III, step 10](#gp-unknowns-step-10), where a sampler found it. There $g$ was the logarithm of the standard deviation, so it was half as large. Here we do it without a sampler, in a few seconds.

(gp-uneven-step-1)=
### Step 1: One reading can't know its noise

Uses [A2](#gp-uneven-a2).

If we give each reading its own free variance, then this is hopeless: with one number you can't estimate a spread. How many do you need? Try it.

::::{figure}
:label: fig-gp-uneven-few

:::{anywidget} figures/uneven.mjs
:css: figures/start.css

{
  "figure": "few",
  "alt": "A slider for the number of readings, and a blue bump over the size of the noise. With 5 readings the bump goes from 0.7 to 2.1 times the scatter that was seen, with 100 it is a narrow peak at 1"
}
:::

Computed live, for a known mean and a flat prior on the logarithm of the noise.
::::

With 5 readings the noise is known to a factor of three, and even with 50 only to about 10 % (one standard deviation). This is much worse than for a mean. As a rule, the relative error is $1/\sqrt{2n}$ with $n$ readings.

So a reading has to borrow from its neighbours. A **window** does this with a hard edge: take all readings within 15 days, and compute their variance. With three years and one day in eight there are about 11 of them, so we expect errors of 20 %. The GP does the same with a soft edge, and it chooses the width by itself.

(gp-uneven-step-2)=
### Step 2: If you know the noise, it is easy

Uses [A1](#gp-uneven-a1) and [Eq. %s](#gp-uneven-eq-model).

For a fixed $g$ this is a normal GP regression, only that the diagonal is not constant:

$$
\vect{y} \sim \mathcal{N}(m \vect{1}, \; \mat{K}_f + \mat{R}), \qquad \mat{R} = \mathrm{diag}(R_1, \dots, R_N)
$$ (gp-uneven-eq-known)

with $\mat{K}_f \in \mathbb{R}^{N \times N}$. Nothing else changes in the formulas for the mean and the variance. A reading in July has a small $R_n$ and pulls the curve strongly, a reading in February has a large one and pulls it weakly.

This costs you some of the fast solvers. With one noise the eigenvectors of $\mat{K}_f + \sigma^2 \mat{I}$ are those of $\mat{K}_f$, and the [FFT](#gp-fft) and [Kronecker](#gp-grid) forms live from this. With an uneven $\mat{R}$ they don't work any more, and you need [conjugate gradients](#gp-cg) or a [filter](#gp-chain), which doesn't care.

(gp-uneven-step-3)=
### Step 3: Guess the noise, with a score

Uses [A3](#gp-uneven-a3) and [Eq. %s](#gp-uneven-eq-known).

We don't know $g$, and $\log p(\vect{y})$ has no formula. So we take a guess $q(\vect{g}) = \mathcal{N}(\vect{m}, \mat{S})$ for its values at the readings, and look for the best one. The nice part is that $f$ needs no guess: for each $q(\vect{g})$ the best answer for $f$ is a normal GP, with the noises [@lazaro2011]

$$
R_n = e^{m_n - S_{nn}/2}
$$ (gp-uneven-eq-r)

This looks strange. The average of $e^{g}$ is $e^{m + S/2}$, with a plus. But a likelihood is weighted by the *precision* $e^{-g}$, and its average is $e^{-m + S/2}$. So if the noise is uncertain, then a reading counts a bit *more*.

The score is a lower bound on the evidence:

$$
\log p(\vect{y}) \ge \log \mathcal{N}(\vect{y} \mid m \vect{1}, \mat{K}_f + \mat{R}) - \frac{1}{4} \mathrm{tr}(\mat{S}) - \mathrm{KL}(q(\vect{g}) \, \Vert \, p(\vect{g}))
$$ (gp-uneven-eq-bound)

- The first term is the evidence of a normal GP. It wants a good fit of the mean *and* of the noise.
- The second is the price for not knowing the noise.
- The third keeps $g$ smooth. Without it the noise would go to zero at each reading that the curve hits by luck.

And $q(\vect{g})$ doesn't need $N^2$ numbers. At the best point it has the form

$$
\vect{m} = \mu_g \vect{1} + \mat{K}_g (\gvect{\lambda} - \tfrac{1}{2} \vect{1}), \qquad \mat{S} = (\mat{K}_g^{-1} + \mathrm{diag}(\gvect{\lambda}))^{-1}
$$ (gp-uneven-eq-q)

with one $\lambda_n > 0$ for each reading. These are [Gaussian sites](#gp-sites) again. You can read $\lambda_n$: if the residual is as large as expected then $\lambda_n = \frac{1}{2}$, and nothing happens. If it is larger, $\lambda_n$ grows and pulls $g$ up around this day.

::::{figure}
:label: fig-gp-uneven-ways

:::{anywidget} figures/uneven.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "On the left the readings with a mean curve and a band. On the right the standard deviation of a day against the dashed line of all 25 years, which is 8 degrees in winter and 2 in July. One noise is a flat line at 5.7 degrees. The window follows the dashed line with many jumps. Two GPs follow it with a smooth curve from 8.9 to 1.7 degrees"
}
:::

Computed, from 1985, 1990 and 1995. The band on the right is the 90 % range of the noise.
::::

Press the three buttons. One noise takes 5.7 °C for the whole year, which is right for two short moments, in April and in November. The window finds the shape, but it jumps whenever a cold day enters or leaves. The two GPs find 8.9 °C at the end of January and 1.7 °C in the middle of July. All 25 years say 8.3 and 2.2 °C. The lengths are 92 days for the mean and 73 days for the noise.

:::{dropdown} Code: the bound and its fit

```python
import gaussx_infer as gi
import gaussx_linalg as gl
import jax
import jax.numpy as jnp
import lineax as lx
from jax.flatten_util import ravel_pytree
from kernellib.functional import periodic_kernel
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
YEAR, N, middle = 365.25, len(x), y.mean()
X, Y = jnp.asarray(x)[:, None], jnp.asarray(y - middle)
psd = lambda A: lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)
eye = jnp.eye(N)


def k(a, b, size, days):
    """The periodic kernel. For days close to each other it is an RBF of this length."""
    return periodic_kernel(a, b, size**2, 2 * jnp.pi * days / YEAR, YEAR)


def noise_guess(p):
    """Mean m and covariance S of g at the readings, from one number λ > 0 for each reading, and KL(q(g) ‖ p(g))."""
    K = k(X, X, jnp.exp(p["size_g"]), jnp.exp(p["days_g"])) + 1e-6 * eye
    lam, a = jnp.exp(p["lam"]), jnp.exp(p["lam"]) - 0.5
    root = jnp.sqrt(lam)
    B = psd(eye + root[:, None] * K * root)
    S = K - K @ (root[:, None] * gl.solve_columns(B, root[:, None] * K))
    distance = 0.5 * (gl.logdet(B) + jnp.trace(gl.solve_columns(B, eye)) - N + a @ K @ a)
    return p["mean_g"] + K @ a, S, distance


def bound(p):
    """log p(y) is at least this. Given q(g), f is an ordinary GP with the noises R."""
    m, S, distance = noise_guess(p)
    v = jnp.diag(S)
    R = jnp.exp(m - v / 2)
    C = k(X, X, jnp.exp(p["size_f"]), jnp.exp(p["days_f"])) + 100.0 + jnp.diag(R)  # 10 °C for the yearly mean
    return gi.gaussian_log_prob(jnp.zeros(N), psd(C), Y) - v.sum() / 4 - distance


start = dict(size_f=jnp.log(8.0), days_f=jnp.log(50.0), size_g=0.0, days_g=jnp.log(40.0), mean_g=jnp.log(20.0), lam=jnp.full(N, jnp.log(0.5)))
flat, back = ravel_pytree(start)
slope = jax.jit(jax.value_and_grad(lambda z: -bound(back(z))))
best = minimize(lambda z: [np.asarray(a) for a in slope(z)], flat, jac=True, method="L-BFGS-B", options=dict(maxiter=300))
p = back(jnp.asarray(best.x))
print(f"bound {-best.fun:.1f}, length of f {jnp.exp(p['days_f']):.0f} days, of g {jnp.exp(p['days_g']):.0f} days")
```

This takes other days of the same three years, and finds 91 days for the mean and 53 days for the noise.
:::

(gp-uneven-step-4)=
### Step 4: A new day

Uses [Eq. %s](#gp-uneven-eq-model).

For a new day both GPs give a mean and a variance, $\mathcal{N}(\bar{f}_*, v_f)$ and $\mathcal{N}(\bar{g}_*, v_g)$. The spread of a new reading has two parts:

$$
\mathrm{Var}[y_*] = \underbrace{v_f}_{\text{mean not known}} + \underbrace{e^{\bar{g}_* + v_g/2}}_{\text{the noise}}
$$ (gp-uneven-eq-new)

Here the plus is back, because now we average the variance itself. Now we can answer the question from the beginning.

::::{figure}
:label: fig-gp-uneven-strange

:::{anywidget} figures/uneven.mjs
:css: figures/start.css

{
  "figure": "strange",
  "alt": "Two panels with a bell of the expected temperature and a black line at what was measured. With one noise both bells are equally wide and both lines cut their right tail. With two GPs the bell of July is narrow and the line is far away from it, and the bell of January is wide and the line is still inside"
}
:::

Computed. The two days are not in the readings that we learned from.
::::

| | 28 July 2020, 17.9 °C | 7 January 2013, −1.8 °C |
|:--|--:|--:|
| Warmer than normal by | 11.1 °C | 11.0 °C |
| One noise | 1.9 standard deviations | 1.7 standard deviations |
| Window | 5.1 | 1.1 |
| Two GPs | **5.9** | **1.3** |
| Days of 1981 to 2005 near this date that were as warm | 0 of 525 | 40 of 502 |

One noise says that a day like the one in July comes once in about 40 days. In 25 years it never came. For January the two GPs say 10 % and the record says 8 %. So **28 July 2020 was extraordinary, and 7 January 2013 was a normal mild day in the Arctic winter.** If you make anomaly maps in °C then you have this problem everywhere: divide by a spread, and by one that belongs to the place and the season.

:::{dropdown} Code: new days, with `HeteroscedasticGaussianLikelihood`

```python
from pyrox_gp import HeteroscedasticGaussianLikelihood


def predict(day):
    """Mean and variance of f and of g on new days."""
    X_new = jnp.atleast_1d(jnp.asarray(day, float))[:, None]
    m, S, _ = noise_guess(p)
    R = jnp.exp(m - jnp.diag(S) / 2)
    size, days = jnp.exp(p["size_f"]), jnp.exp(p["days_f"])
    C, C_new = psd(k(X, X, size, days) + 100.0 + jnp.diag(R)), k(X_new, X, size, days) + 100.0
    f, vf = middle + C_new @ gl.solve(C, Y), size**2 + 100.0 - (C_new * gl.solve_columns(C, C_new.T).T).sum(1)
    size, days, lam = jnp.exp(p["size_g"]), jnp.exp(p["days_g"]), jnp.exp(p["lam"])
    G_new, G = k(X_new, X, size, days), psd(k(X, X, size, days) + 1e-6 * eye + jnp.diag(1 / lam))
    return f, vf, p["mean_g"] + G_new @ (lam - 0.5), size**2 - (G_new * gl.solve_columns(G, G_new.T).T).sum(1)


f, vf, g, vg = predict(x_test)
spread = jnp.sqrt(vf + jnp.exp(g + vg / 2))
print(f"90 % ranges that hold: {jnp.mean(abs(y_test - f) < 1.645 * spread):.0%}")

# nats of a new reading, averaged over f and g. pyrox's second latent is log σ, which is g / 2
rng = np.random.default_rng(0)
draws = jnp.stack([f + jnp.sqrt(vf) * rng.standard_normal((100, len(f))), (g + jnp.sqrt(vg) * rng.standard_normal((100, len(f)))) / 2], -1)
one = jax.vmap(jax.vmap(lambda f, y: HeteroscedasticGaussianLikelihood().log_prob(f[None], y[None])), (0, None))
print(f"{jnp.mean(jax.scipy.special.logsumexp(one(draws, jnp.asarray(y_test)), 0) - jnp.log(100)):.2f} nats a reading")

for name, day, celsius in (("28 July 2020", 210, 17.9), ("7 January 2013", 7, -1.8)):
    f, vf, g, vg = (float(a[0]) for a in predict(day))
    print(f"{name}: {(celsius - f) / np.sqrt(vf + np.exp(g + vg / 2)):.1f} standard deviations above its mean")
```

`HeteroscedasticGaussianLikelihood` in pyrox takes two hidden functions, the mean and the logarithm of the noise *standard deviation*, so $g/2$. On these days the ranges hold in 85 % of the readings of the 22 other years, and the two strange days are 7.8 and 1.5 standard deviations from their mean. The value for July is not the 5.9 from above, since the noise in July hangs on some 30 readings. Don't take the number too exactly, only that it is far more than 3.
:::

(gp-uneven-step-5)=
### Step 5: Is it signal or noise?

Uses [A3](#gp-uneven-a3).

A bump in the readings can be explained in two ways. Either $f$ goes up there, or the noise is large. The model decides with the lengths: what stays for longer than $\ell_f$ is signal, the rest is noise. So what does it do with a warm *week*?

::::{figure}
:label: fig-gp-uneven-alone

:::{anywidget} figures/uneven.mjs
:css: figures/start.css

{
  "figure": "alone",
  "alt": "With every day of 1992 the blue curve jumps up and down by 20 degrees within weeks in winter, with a narrow band, far from the dashed mean of 25 years. With one day in eight it is a smooth wave with a wide band in winter that contains nearly all the dots"
}
:::

Computed, for the single year 1992.
::::

With every day of 1992 the curve gets a length of 4 days. It follows the weather, and it does it well. But we wanted the normal temperature of a day, for *any* year, and for this the curve is useless. With only one day in eight the neighbours don't know of each other any more, and the same model finds a season and its noise.

| One year, two GPs | Readings | Nats a reading, on other years | 90 % ranges that hold | Fits with a length below 20 days |
|:--|--:|--:|--:|--:|
| Every day | 366 | −3.97 | 67 % | 7 of 12 |
| One day in 3 | 122 | **−3.07** | 82 % | 0 of 12 |
| One day in 8 | 46 | **−3.07** | 87 % | 0 of 12 |
| One day in 16 | 23 | −3.83 | 83 % | 1 of 12 |

**Eight times fewer readings give the better answer.** The model isn't stupid here. We told it with [A3](#gp-uneven-a3) that the noise has no memory, so everything with a memory must be signal. Throwing days away is the cheap repair. The honest one is a third part: a GP for the weather with a length of some days, and one block of it for each year ([3.4](#gp-sums)).

At the other end, with 23 readings, there is not enough to learn a noise from (see [Step 1](#gp-uneven-step-1)).

(gp-uneven-test)=
## Does it hold?

We draw 1, 3 or 5 years at random, take one day in eight, and judge on all days of 20 other years. We do this 12 times.

::::{figure}
:label: fig-gp-uneven-score

:::{anywidget} figures/uneven.mjs
:css: figures/start.css

{
  "figure": "score",
  "alt": "Three lines over the months. One noise holds in 67 to 73 percent of the days from January to March and in 100 percent from May to September. The window and the two GPs stay between 82 and 95 percent"
}
:::

Computed. A good model stays on the dashed line in *every* month.
::::

| | Nats a reading, 1 year | 3 years | 5 years | Ranges that hold, 3 years | The spread is wrong by a factor of |
|:--|--:|--:|--:|--:|--:|
| One noise | −3.32 | −3.22 | −3.18 | 87 % | 1.84 |
| Window of 31 days | −3.95 | −3.01 | −2.97 | 90 % | 1.25 |
| Two GPs | **−3.07** | **−2.96** | **−2.93** | 89 % | **1.17** |

- **An average can hide everything.** One noise holds in 87 % of the days, which looks almost right for a 90 % range. It is 67 % in February and 100 % in July. Always look at such a number in groups, here by month.
- **The second GP pays off most when there are few readings.** With one year, a window has 4 readings, and gives the worst forecast of all. With five years it is nearly as good as the GP, and you can explain it in one sentence.
- **The mean gets better too, but not by much:** with one year its error falls from 2.7 to 2.4 °C, with five years from 1.17 to 1.11 °C.
- **The mean is still too sure of itself.** Its own 90 % range holds on only 66 % of the days (three years). A winter that is warm as a whole moves all its readings together, and [A3](#gp-uneven-a3) doesn't know this.

(gp-uneven-cost)=
## What it costs

| Way | One step of the fit | Numbers to learn |
|:--|:--|--:|
| One noise | $\mathcal{O}(N^3)$ | 3 |
| Window | $\mathcal{O}(N)$ for each new day, no fit | 0 |
| Two GPs | $\mathcal{O}(N^3)$, three times | $5 + N$ |

With 137 readings one fit takes a few seconds, and all 144 fits and windows of this page took less than four minutes on four cores. From a few thousand readings on, summarise both functions at [inducing places](#gp-svgp). Then the likelihood only needs averages over $f$ and $g$, and you can take mini-batches. For this, use `HeteroscedasticGaussianLikelihood` with an SVGP.

(gp-uneven-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-uneven-a1), the season stays the same | the climate gets warmer | new years above the mean, all year long | add a trend ([3.4](#gp-sums)) |
| [A2](#gp-uneven-a2), a smooth noise | it jumps, at a front or with a new sensor | a noise that is too large on one side of the jump | a noise for each group |
| [A2](#gp-uneven-a2), Gaussian | long tails, or tails on one side | too many days beyond 3 standard deviations, even with the right spread | another likelihood ([11.1](#gp-zoo)) |
| [A3](#gp-uneven-a3), no memory | readings follow each other closely | a short $\ell_f$, and ranges that fail on new years | fewer readings, or a GP for the memory |

(gp-uneven-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| you know the noise of each reading (a sensor gives it) | put it on the diagonal, [Eq. %s](#gp-uneven-eq-known), and you are done |
| you have several readings at each place | their variance, and then the same |
| many readings, one input | a window |
| few readings, or several inputs | two GPs |
| you only need the mean | one noise is often enough |

If you remember one thing: **ask for the spread in each season, not only on average.** A range that is right on average can be wrong on every single day.

(gp-uneven-words)=
## Words and symbols

{term}`Heteroscedastic noise` is explained in [Part III](#gp-unknowns-glossary).

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{y}$, $y_n$ | daily mean temperatures | $\mathbb{R}^N$ | °C |
| $x_n$ | day of the year | $\mathbb{R}$ | days |
| $N$ | readings | 137 | — |
| $f$, $m$ | mean temperature of a day, and its yearly mean | $\mathbb{R}$ | °C |
| $g$, $\mu_g$ | logarithm of the noise variance, and its mean | $\mathbb{R}$ | log °C² |
| $\ell_f$, $\ell_g$ | lengths of $f$ and $g$ | $\mathbb{R}_{>0}$ | days |
| $\mat{K}_f$, $\mat{K}_g$ | covariances of $f$ and $g$ at the readings | $\mathbb{R}^{N \times N}$ | °C², — |
| $\mat{R}$, $R_n$ | noises that $f$ sees | $\mathbb{R}^{N \times N}$, diagonal | °C² |
| $\vect{m}$, $\mat{S}$ | mean and covariance of $q(\vect{g})$ | $\mathbb{R}^N$, $\mathbb{R}^{N \times N}$ | — |
| $\gvect{\lambda}$ | one number for each reading, that says how much it knows of $g$ | $\mathbb{R}^N_{>0}$ | — |
| $v_f$, $v_g$ | variances of $f$ and $g$ on a new day | $\mathbb{R}_{>0}$ | °C², — |
:::

The first GP with a second one for its noise is from [@goldberg1997], with a sampler. The bound of this page is from [@lazaro2011].

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-arctic-year/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-arctic-year).
