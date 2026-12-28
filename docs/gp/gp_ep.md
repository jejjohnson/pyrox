---
title: "11.4 · Expectation propagation"
subtitle: "Gaussian processes · the likelihood isn't Gaussian"
short_title: "11.4 Expectation propagation"
description: "In June 2023 the smoke of the fires in Québec lay over New York. Most airports only report 10 miles or more. We map how far one could see, with sites that have the right mean and the right width. We take one report out, ask the others, and put it back. We look at rounds that never settle, at the evidence, at precisions below zero, and at Laplace, which can be off by a factor of five."
label: "gp-ep"
date: "2026-12-26"
keywords: ["Gaussian processes", "expectation propagation", "moment matching", "cavity", "censored data", "probit", "damping", "marginal likelihood", "visibility", "wildfire smoke", "pyrox"]
abbreviations:
  EP: expectation propagation
  METAR: the routine weather report of an airport
  ISD: Integrated Surface Database
---

+++ {"part": "abstract"}

In [11.3](#gp-laplace) we looked once at the top of the hill and put a Gaussian there. On this page we do it in another way. We take one reading out, and ask the others what they expect at this place. Then we put the reading back, and write down the Gaussian with the right mean and the right width. We do this for every reading until nothing changes any more. This is expectation propagation (EP). Our readings are airport reports from the days when the smoke of Canadian fires lay over New York, and most of them only say "10 miles or more". The question is where one could not see 3 miles.

+++

(gp-ep-problem)=
## The problem

All methods of this chapter do the same thing. They replace the likelihood of each reading by a {term}`site <Site>`, which is a made-up plain reading $\tilde{y}_n$ with a precision $\lambda_n$, and then the map is a regression ([11.2](#gp-sites)). They only differ in how they choose the sites. Laplace takes the slope and the bend of the likelihood at one point, the summit.

But what is the slope of "10 miles or more"? If the map says 30 miles at this place, then the report is certainly right. Its likelihood is 1, and it is still 1 at 25 and at 40 miles. There is no slope and no bend, so at this point the report says nothing. A bit to the left, at 9 miles, it says a lot. So a reading like this can't be described at one point. **How do we choose a site if the likelihood is a step? And how far is the simple answer from the truth?**

### Running example: The smoke over New York

At the beginning of June 2023, more than a hundred fires burned in Québec, and a northerly wind carried their smoke to the east coast of the USA. On 7 June the sky over New York was orange.

Airports report the **visibility** at least once per hour. It is the distance at which one can still see a dark object, in miles (one mile is 1.6 km). An aeroplane that flies by sight usually needs 3 miles. The reports of all stations are in a public archive, the ISD [@smith2011]. We take 352 airports, from Chesapeake Bay in the south to Québec in the north and to Lake Erie in the west, from 5 to 9 June.

::::{figure}
:label: fig-gp-ep-data

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the north-east of the USA and the south of Canada with about 350 airports. The darker orange the dot, the less one can see. On 7 June at 2 pm the dark dots are around New York, in Pennsylvania and in the state of New York. On the right a histogram: 142 stations report 10 miles or more, and 57 report less than 3. A slider goes through the five days"
}
:::

The real reports. Go through the days and watch the smoke come and go. Then look at the last bar on the right.
::::

The sensor stops counting at 10 miles. (In Canada an automatic station stops at 9, and an observer at 15.) So a report is one of two things: a number that was rounded, or an open end.

| 7 June 2023, 2 pm in New York | Value |
|:--|--:|
| Stations | 348 |
| Reports with an open end, such as "10 miles or more" | 146 |
| Reports of less than 3 miles | 57 |
| Lowest report | 0.5 miles |

:::{dropdown} Code: download the reports

Five days of reports from 352 stations, without a login. It takes about half a minute. We read the visibility from the text of the report, because the decoded column of the archive is 0 for some values, for example for 3½ miles.

```python
import csv
import io
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

NCEI = "https://www.ncei.noaa.gov"
REPORTS = (
    f"{NCEI}/access/services/data/v1?dataset=global-hourly&dataTypes=VIS,REM&format=csv"
    "&startDate=2023-06-05T00:00:00&endDate=2023-06-09T23:59:00&stations="
)
METAR = re.compile(r"(?:METAR|SPECI) (?:COR )?(\w{4}) (\d\d)(\d\d)(\d\d)Z (.*)", re.S)
SEEN = re.compile(r" (M)?(?:(\d+) )?(\d+)(?:/(\d+))? ?SM\b")  # M is "less than"
# the numbers that a report can hold, in miles
SCALE = np.array(
    [0, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 3 / 4, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 5, 6, 7]
    + [8, 9, 10, 15, 20, 25, 30, 40, 50, 80]
)
HOUR = 66  # since 5 June 0 UTC, so 7 June 18 UTC


def read(url):
    text = urllib.request.urlopen(url, timeout=600).read().decode("latin1")
    return csv.DictReader(io.StringIO(text))


def flat(lat, lon):
    """Km east and km north of 42° N, 75° W."""
    east = (np.asarray(lon) + 75) * 111.2 * np.cos(np.radians(42))
    return np.stack([east, (np.asarray(lat) - 42) * 111.2], -1)


stations = {
    r["USAF"] + r["WBAN"]: flat(float(r["LAT"]), float(r["LON"]))
    for r in read(f"{NCEI}/pub/data/noaa/isd-history.csv")
    if r["LAT"] and r["LON"] and r["ICAO"] and r["END"] >= "20230610"
    if 36.5 < float(r["LAT"]) < 48.5 and -84 < float(r["LON"]) < -65
}
ids = list(stations)
urls = [REPORTS + ",".join(ids[k : k + 15]) for k in range(0, len(ids), 15)]
said = {}
with ThreadPoolExecutor(4) as pool:
    for r in (r for table in pool.map(read, urls) for r in table):
        found = METAR.search(r["REM"])
        if r["REPORT_TYPE"][:5] not in ("FM-15", "FM-16") or not found:
            continue
        name, day, hour, minute, text = found.groups()
        text = " " + text.split("RMK")[0]
        if seen := SEEN.search(text):
            less, whole, top, under = seen.groups()
            miles = int(whole or 0) + int(top) / int(under or 1)
            at = (int(day) - 5) * 24 + int(hour) + int(minute) / 60
            said.setdefault((name, r["STATION"]), {})[at] = miles, less, " AUTO " in text

where, miles, low, high = [], [], [], []
for (name, station), mine in sorted(said.items()):
    now = [at for at in mine if HOUR - 1 < at <= HOUR]
    if not now or name == "KMWN":  # Mount Washington stands in the clouds
        continue
    m, less, auto = mine[max(now)]
    numbers = {v[0] for v in mine.values()}
    american = name[0] == "K"
    # many American sensors know no 6, 8 and 9
    coarse = american and not numbers & {6, 8, 9}
    scale = SCALE[~np.isin(SCALE, (6, 8, 9))] if coarse else SCALE
    # where the sensor stops
    end = 10 if american and max(numbers) <= 10 else 9 if auto else 15
    k = abs(scale - m).argmin()
    below, above = scale[max(k - 1, 0)], scale[min(k + 1, len(scale) - 1)]
    where.append(stations[station])
    miles.append(m)
    low.append(0 if less or k == 0 else (below + scale[k]) / 2)
    high.append(m if less else np.inf if m == end else (scale[k] + above) / 2)
where, miles = np.array(where), np.array(miles)
low = np.log(np.maximum(low, np.exp(-50)))
high = np.minimum(np.log(high), 50)
```
:::

(gp-ep-idea)=
## The idea

**ELI5: a stick in the snow.** You and your friends stand on a wide field and want to know how deep the snow is. Everybody has a stick of one metre. Some sticks touch the ground, and then you can read off a number. But your stick goes in completely. So all you can say is "one metre or more".

Which number do you write on the map? This depends on the others! If your neighbours have measured 80 cm, then you say "well, then it is probably a bit more than one metre here". If your neighbours expect 3 metres, then your short stick told you nothing new. So you can't translate "one metre or more" into a number once and for all.

So you do this. **Forget your own stick for a moment, and ask the others what they expect at your place. Then remember your stick, and see how it changes your mind. Now write down the plain number and the error bar that would have changed your mind in the same way.** Everybody does this. But then your friends' numbers have changed, and they had asked you too. So you all do it again, until nobody changes his number any more.

::::{figure}
:label: fig-gp-ep-one

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "one",
  "alt": "Five curves over how far one can see. The others expect about 6 miles with a wide bell curve. The report 10 miles or more is a step that rises near 10 miles. Their product is a hump with a longer tail to the right, with its middle at 14 miles. The Gaussian with the same mean and width sits in the middle of it, and Laplace's Gaussian sits on its highest point, at 12 miles, and is narrower"
}
:::

Computed in your browser. Move what the others expect from 2 to 30 miles, and look at how the site gets emptier.
::::

:::{prf:algorithm} Expectation propagation
:label: gp-ep-alg

**Input:** prior mean $\gvect{\mu}$ and covariance $\mat{K}$, readings $\vect{y}$, a likelihood.

1. Start with empty sites, $\lambda_n = 0$. The regression gives the prior.
2. For each reading, take its site out of the Gaussian. This is the cavity ([Step 1](#gp-ep-step-1)).
3. Multiply the cavity with the true likelihood, and compute the mean and the variance of the product ([Step 2](#gp-ep-step-2)).
4. The new site is the one that gives the cavity this mean and this variance.
5. Do the regression with the new sites, or with a part of the change ([Step 3](#gp-ep-step-3)).
6. Go back to 2 until nothing changes.

**Output:** the Gaussian of the last regression, and the evidence ([Step 4](#gp-ep-step-4)).
:::

(gp-ep-model)=
## The model

:::{prf:assumption} A smooth field
:label: gp-ep-a1
:enumerator: A1

$f$ is the natural logarithm of the visibility in miles. It is a Gaussian process with a constant mean of 2.25 (9.5 miles) and a Matérn-3/2 kernel, with a size of 0.90 and a reach of 187 km.
:::

:::{aside}
**A1 breaks** at the edge of a fog bank, and on mountains. We left out Mount Washington, which stood in a cloud, 1,900 m above its neighbours.
:::

:::{prf:assumption} A report is an interval
:label: gp-ep-a2
:enumerator: A2

The sensor sees $f_n$ plus Gaussian noise with $\sigma = 0.38$, and the report only says between which limits $l_n$ and $u_n$ this was:

$$
p(y_n \mid f_n) = \Phi\left( \frac{u_n - f_n}{\sigma} \right) - \Phi\left( \frac{l_n - f_n}{\sigma} \right)
$$ (gp-ep-eq-report)

$\Phi$ is the cumulative distribution of the standard normal.
:::

:::{aside}
**A2 breaks** if a sensor is broken or stands in a local cloud. Then its report is far away from the field, and this likelihood insists on it.
:::

:::{prf:assumption} One hump
:label: gp-ep-a3
:enumerator: A3

What the others expect, times one report, is a single hump that a Gaussian describes well enough.
:::

:::{aside}
**A3 breaks** for a report that allows two answers, as the wind of [11.2](#gp-sites) that has only a speed.
:::

[Eq. %s](#gp-ep-eq-report) is one formula for all our reports. "4 miles" means that the truth was rounded, so its limits are 3.5 and 4.5. "10 miles or more" is {term}`censored <Censored reading>`, with $l = \log 9.5$ and $u = \infty$. And if a station only tells us whether one can see 3 miles, then $l = \log 3$ and $u = \infty$ for a yes. This is the [probit likelihood](#gp-zoo-eq-threshold). So yes or no is only another choice of the limits, and we will use it as a second, harder example.

The settings in A1 and A2 are those with the highest evidence of EP.

(gp-ep-step-1)=
### Step 1: Take one reading out

Uses [A1](#gp-ep-a1).

Say we have some sites already. The regression gives us a Gaussian, and at the station $n$ it has the mean $m_n$ and the variance $s_n^2$. These two numbers know about all reports, also about the one from this station. We want to know what the *others* say. For Gaussians this is easy. Precisions add up when we multiply, so they subtract when we divide:

$$
\frac{1}{v_n^c} = \frac{1}{s_n^2} - \lambda_n, \qquad \frac{m_n^c}{v_n^c} = \frac{m_n}{s_n^2} - \lambda_n \tilde{y}_n
$$ (gp-ep-eq-cavity)

This is the {term}`cavity <Cavity>` $\mathcal{N}(m_n^c, v_n^c)$. We use the products $\lambda_n \tilde{y}_n$, called the information of the site, because they stay finite for an empty site.

**Why do we need this at all?** Because otherwise we would use the report twice. If we looked at the true report through $m_n$ and $s_n^2$, the report would be compared with a map that it has made itself.

The cavity is also the best thing for a check. It is a forecast of the station by all others, and we get it for free. If a station is far outside of its cavity, then it is worth a look. Mount Washington, in [A1](#gp-ep-a1), is such a station.

(gp-ep-step-2)=
### Step 2: Put it back, and match two moments

Uses [A2](#gp-ep-a2) and [Eq. %s](#gp-ep-eq-cavity).

Now we multiply the cavity with the true likelihood. The product is called the {term}`tilted distribution <Tilted distribution>`:

$$
\hat{p}_n(f) = \frac{1}{\hat{Z}_n} \, \mathcal{N}(f; m_n^c, v_n^c) \, p(y_n \mid f), \qquad \hat{Z}_n = \int \mathcal{N}(f; m_n^c, v_n^c) \, p(y_n \mid f) \, df
$$ (gp-ep-eq-tilted)

It isn't a Gaussian, but it depends on one number only. And $\hat{Z}_n$ has a meaning: it is the chance that the others gave to this report. Its logarithm is all that we need. With the slope $g$ and the second derivative $h$ of $\log \hat{Z}_n$ in $m_n^c$, the mean and the variance of the tilted distribution are

$$
\hat{m}_n = m_n^c + v_n^c \, g, \qquad \hat{v}_n = v_n^c + (v_n^c)^2 \, h
$$ (gp-ep-eq-moments)

This is true for every likelihood. (Take the derivative of the integral in [Eq. %s](#gp-ep-eq-tilted), and $f - m_n^c$ comes down from the exponent.) For our reports the integral is known. A Gaussian cloud behind a noisy limit is the same as a noisier limit, so we only replace $\sigma$ by $t = \sqrt{v_n^c + \sigma^2}$:

$$
\hat{Z}_n = \Phi(b) - \Phi(a), \qquad g = \frac{\varphi(a) - \varphi(b)}{t \, \hat{Z}_n}, \qquad h = \frac{a \varphi(a) - b \varphi(b)}{t^2 \, \hat{Z}_n} - g^2
$$ (gp-ep-eq-closed)

with $a = (l_n - m_n^c) / t$ and $b = (u_n - m_n^c) / t$, and $\varphi$ is the bell curve. An open end just drops out.

The new site has to give the cavity this mean and this variance. We put them into [Eq. %s](#gp-ep-eq-cavity), solve for the site, and most of it cancels:

$$
\lambda_n = \frac{1}{\hat{v}_n} - \frac{1}{v_n^c} = \frac{-h}{1 + v_n^c h}, \qquad \lambda_n \tilde{y}_n = \frac{g - h \, m_n^c}{1 + v_n^c h}
$$ (gp-ep-eq-site)

**Numbers check.** The others expect 6 miles, $m^c = 1.79$, with $v^c = 0.8^2$. The report says 10 miles or more, so $l = \log 9.5 = 2.25$. Then $t = \sqrt{0.783} = 0.885$ and $a = 0.519$, and there is no $b$. So $\hat{Z} = \Phi(-0.519) = 0.302$: the others gave this report a chance of 30 %. The slope is $g = 0.349 / (0.885 \cdot 0.302) = 1.31$, so $\hat{m} = 1.79 + 0.64 \cdot 1.31 = 2.63$, or 13.8 miles. The site is a plain reading of 24 miles with a precision of 2.3, which is an error bar of a factor of 1.9 ✓. If you look only at the report, 24 miles is a strange number. But together with "about 6 miles" it gives the right 13.8.

**Laplace is the special case of a cloud without a width.** If $v_n^c \to 0$, then $\hat{Z}_n$ is the likelihood itself, $g$ and $h$ are its slope and its bend, and [Eq. %s](#gp-ep-eq-site) becomes the [site of Newton](#gp-laplace-eq-site). So EP does the same thing as Laplace, only it looks at the likelihood through a cloud that is as wide as what we don't know. The step gets blurred, and then it has a slope everywhere.

:::{dropdown} Code: one report

```python
import jax
import jax.numpy as jnp
import gaussx_infer as gi
import numpyro.distributions as dist
import pyrox_gp as pg
from jax.scipy.special import log_ndtr
from jax.scipy.stats import norm

jax.config.update("jax_enable_x64", True)
MEAN, SIZE, REACH, SIGMA = 2.247, 0.8985, 187.14, 0.3783


def report(low, high, m, v):
    """log Ẑ of a report seen through the cloud N(m, v), and its two derivatives in m."""
    t = jnp.sqrt(v + SIGMA**2)
    a, b = (low - m) / t, (high - m) / t
    # Φ(b) − Φ(a), taken in the tail where both are small
    turn = a + b > 0
    small, large = log_ndtr(jnp.where(turn, -b, a)), log_ndtr(jnp.where(turn, -a, b))
    log_z = large + jnp.log1p(-jnp.exp(small - large))
    at_a, at_b = (jnp.exp(norm.logpdf(x) - log_z) for x in (a, b))
    g = (at_a - at_b) / t
    return log_z, g, (a * at_a - b * at_b) / t**2 - g**2


def site(g, h, m, v):
    """The information and the precision of the site that does the same as the report."""
    return (g - h * m) / (1 + v * h), -h / (1 + v * h)


# "10 miles or more", and the others expect 6 miles, give or take a factor of 2.2
m, v = jnp.log(6.0), 0.8**2
log_z, g, h = report(jnp.log(9.5), 50.0, m, v)
mean, width = jnp.exp(m + v * g), jnp.sqrt(v + v**2 * h)  # 13.6 miles, 0.51
information, precision = site(g, h, m, v)
# the same with a rule: 20 Gauss-Hermite nodes on the cavity
alone = lambda f: report(jnp.log(9.5), 50.0, f, 0.0)[0]
by_rule = gi.ep_tilted_moments(alone, m, v, order=20)
assert abs(by_rule[0] - (m + v * g)) < 0.01 and abs(by_rule[1] - width**2) < 0.01
```
:::

(gp-ep-step-3)=
### Step 3: Everybody again, but how?

Uses [Eq. %s](#gp-ep-eq-site).

A new site changes the map, and so the cavities of all others. There are two ways to go on.

**One after the other.** We take station 1, make its new site, and update the whole Gaussian. Then station 2, and so on. One site changes the Gaussian by a matrix of rank one, so an update costs $N^2$, and a round over all stations costs $N^3$. This is how EP was invented [@minka2001].

**All together.** We compute all cavities from the same map, make all new sites, and do one regression. This costs $N^3$ per round too, but it is one factorisation instead of $N$ small updates, so it is much faster on a computer. But now the stations don't know of each other. If ten neighbours all say "10 miles or more", then each one of them pulls the map up, as if it were alone. Together they pull too far. In the next round all of them see this, and all of them let go. So the map can jump up and down. The usual repair is {term}`damping <Damping>`, which means that we only take a part $\rho$ of the step, in $\lambda_n$ and in $\lambda_n \tilde{y}_n$.

::::{figure}
:label: fig-gp-ep-settle

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "settle",
  "alt": "The largest distance from the final map after each round, on a logarithmic scale, for five rules. For the full reports all lines go down: one after the other is there after 7 rounds, together with full steps after 16, with a step of 0.7 after 20, 0.5 after 31, and 0.2 is not there after 60. With only yes or no, the line for full steps jumps between 0.2 and 1.2 forever, and the others arrive"
}
:::

Computed for the 348 stations of 7 June. Now change to "only yes or no", and look at the full steps.
::::

How often does this happen? We did the same for 40 moments, every three hours from 5 to 9 June. For 25 of them there were at least 10 stations with less than 3 miles, and there we also did yes or no.

| Rule | Full reports: never settles, of 40 | Rounds, median | Yes or no: never settles, of 25 | Rounds, median |
|:--|--:|--:|--:|--:|
| one after the other | 0 | 8 | 0 | 10 |
| all together, full steps | 0 | 16 | **3** | 47, at most 248 |
| all together, 0.7 | 0 | 21 | 0 | 24 |
| all together, 0.5 | 0 | 32 | 0 | 35 |
| all together, 0.2 | 0 | 86 | 0 | 91 |

With yes or no the field is large and the reports are weak, so many stations share one job, and this is where full steps swing. A step between 0.5 and 0.7 was always fine here. The end is the same for all rules, up to rounding.

**How do you see that it doesn't settle?** EP has no hill to climb. In [11.3](#gp-laplace-step-2) we could look at the height after each step, and here we can't. So look at two things: how far the sites move in a round, which must go down to almost zero, and if any cavity has a negative variance. The second one means that a site knows more than the whole map, and then the next moments are nonsense. If one of the two happens, make $\rho$ smaller, or go one after the other.

There is no proof that EP settles in general. If the likelihood is log-concave, as all our reports are, then all $\lambda_n$ are positive, and in practice it works. [Step 6](#gp-ep-step-6) has an example that isn't.

:::{dropdown} Code: all together, and one after the other

The regression goes through $\mat{B} = \mat{I} + \mat{L}^\top \gmat{\Lambda} \mat{L}$ with $\mat{K} = \mat{L} \mat{L}^\top$. It needs no square root of $\lambda_n$, and we will be happy about this in [Step 6](#gp-ep-step-6).

```python
kernel = pg.Matern(init_variance=SIZE**2, init_lengthscale=REACH, nu=1.5)
level = lambda x: MEAN * jnp.ones(len(x))
prior = pg.GPPrior(kernel, jnp.asarray(where), mean_fn=level, jitter=1e-4)
N, flat_map = len(miles), level(where)
K = prior.kernel(prior.X, prior.X) + 1e-4 * jnp.eye(N)
L = jnp.linalg.cholesky(K)


def regress(L, prior_mean, nat, lam):
    """The Gaussian of the prior and the sites, and log ∫. λ may be negative."""
    B = jnp.eye(len(lam)) + L.T @ (lam[:, None] * L)
    root = jnp.linalg.cholesky(B)
    half = jax.scipy.linalg.solve_triangular(root, L.T, lower=True)
    S = half.T @ half
    r = nat - lam * prior_mean
    integral = 0.5 * r @ S @ r - jnp.log(jnp.diag(root)).sum()
    integral += (nat * prior_mean - 0.5 * lam * prior_mean**2).sum()
    return prior_mean + S @ r, S, integral


def cavity(m, s2, nat, lam):
    """Take the site out again."""
    v = 1 / (1 / s2 - lam)
    return v * (m / s2 - nat), v


@jax.jit
def one_round(nat, lam, low, high, rate):
    """All sites at once, with a part of each step."""
    m, S, _ = regress(L, flat_map, nat, lam)
    mc, vc = cavity(m, jnp.diag(S), nat, lam)
    _, g, h = report(low, high, mc, vc)
    new_nat, new_lam = site(g, h, mc, vc)
    return nat + rate * (new_nat - nat), lam + rate * (new_lam - lam)


def propagate(low, high, rate, most=500):
    sites = jnp.zeros(N), jnp.zeros(N)
    for k in range(most):
        new = one_round(*sites, low, high, rate)
        moved = max(abs(a - b).max() for a, b in zip(new, sites, strict=True))
        sites = new
        if moved < 1e-8:
            break
    return *sites, k + 1


nat, lam, rounds = propagate(low, high, 0.5)
m, S, integral = regress(L, flat_map, nat, lam)
```

It takes 45 rounds. And the other way:

```python
@jax.jit
def sweep(m, S, nat, lam, low, high):
    """One round, one site after the other. Each one updates the whole Gaussian."""

    def visit(state, n):
        m, S, nat, lam = state
        mc, vc = cavity(m[n], S[n, n], nat[n], lam[n])
        _, g, h = report(low[n], high[n], mc, vc)
        a, b = site(g, h, mc, vc)
        up, more, column = a - nat[n], b - lam[n], S[n]
        gain = column / (1 + more * S[n, n])
        m = m + gain * (up - more * m[n])
        S = S - more * jnp.outer(gain, column)
        return (m, S, nat.at[n].set(a), lam.at[n].set(b)), None

    return jax.lax.scan(visit, (m, S, nat, lam), jnp.arange(N))[0]


state = flat_map, K, jnp.zeros(N), jnp.zeros(N)
for _ in range(10):
    state = sweep(*state, low, high)
assert abs(state[0] - m).max() < 1e-6

# only yes or no: can one see 3 miles?
LINE = np.log(3)
clear = miles >= 3
yes_low, yes_high = np.where(clear, LINE, -50.0), np.where(clear, 50.0, LINE)
```
:::

(gp-ep-step-4)=
### Step 4: The evidence

Uses [Eq. %s](#gp-ep-eq-tilted) and [Eq. %s](#gp-ep-eq-site).

To find the settings in A1 and A2 we need $\log p(\vect{y})$. A site is $t_n(f) = \exp(\lambda_n \tilde{y}_n f - \frac{1}{2} \lambda_n f^2)$ times a factor that we never needed until now. Now we do. We choose it such that the site gives the same chance as the true report, seen from its cavity. So each site has to be multiplied by $\hat{Z}_n$, and divided by what $t_n$ alone gives there:

$$
\log p(\vect{y}) \approx \log \int p(\vect{f}) \prod_n t_n(f_n) \, d\vect{f} + \sum_{n=1}^{N} \left[ \log \hat{Z}_n - \log \int \mathcal{N}(f; m_n^c, v_n^c) \, t_n(f) \, df \right]
$$ (gp-ep-eq-evidence)

All integrals except for $\hat{Z}_n$ are Gaussian, so they are known. For one reading alone the first and the last part cancel, and $\log \hat{Z}_1$ is exact ✓. If all likelihoods are Gaussian, then it is the evidence of a normal GP ✓.

**The slope is simpler than for Laplace.** At the end of the rounds, [Eq. %s](#gp-ep-eq-evidence) doesn't change if the sites move a little. So for its derivative in the settings we can hold all sites still, and there is no extra part as [in 11.3](#gp-laplace-eq-slope). We checked this against differences, and it agrees to five digits.

::::{figure}
:label: fig-gp-ep-settings

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "The evidence over the size of the field, for yes or no. Black dots are exact, with the highest one near 3. EP is a bit below them, by up to 1.4 nats. Laplace is above them, by about the same. Laplace's formula at the mean of EP is far too low, by up to eight nats, and has its top further left. For the full reports all curves are close, and EP goes through the dots"
}
:::

Computed, with one setting changed and the others fixed. The dots are the exact evidence.
::::

| $\log p(\vect{y})$ at the best settings | Full reports | Only yes or no |
|:--|--:|--:|
| Exact | −538.23 ± 0.01 | −66.04 ± 0.02 |
| EP | −538.36 | −66.82 |
| Laplace | −538.94 | −65.19 |
| Laplace's formula at the mean of EP | −538.95 | −69.93 |

For the full reports EP is 0.1 nats too low. For yes or no it is 0.8 too low and Laplace is 0.9 too high. So EP isn't exact, and with a few hundred weak reports one can see it.

Look at the last row, because pyrox reports this one by default. It puts the mean and the sites of EP into the formula of Laplace. But this formula is made for the summit, and the mean of EP is not the summit. The number is still useful to compare two fits with the same likelihood, but for settings it is the worst of the three. Since this page there is `ExpectationPropagation(evidence="ep")`, which gives [Eq. %s](#gp-ep-eq-evidence).

**The bad surprise.** In a line plot Laplace looks fine. But if we let it choose all settings by itself, it sometimes runs away. In 3 of the 40 moments it chose $\sigma = 0.02$, the smallest value that we allowed, and claimed that they are 83 to 95 nats better than the settings of EP. But EP says that they are 54 to 70 nats *worse*. With yes or no, Laplace ran away in 10 of the 25 moments, to a reach of 5 to 12 km, for a cloud of smoke that is several hundred km long.

What happens there? One of these moments has a mean of $f = 7$, a size of 16 and a reach of 11 km. So each station is almost alone. At the summit, a station that says "3 miles or more" sits at the mean, far above the limit. There the chance of its report is 1, with no slope and no bend. So Laplace believes that all of the prior agrees with the report, and that it costs nothing. But a field of this size is below 3 miles in 36 % of all places, and there the report is wrong. EP looks through the whole cloud, so it finds a chance of 0.64 and not of 1. This is 0.45 nats per station, and for 300 stations it is more than 100. **So don't choose settings with Laplace if the likelihood has flat parts,** such as a limit, a yes or no, or a narrow interval.

EP has also been used for the chance that a Gaussian lies in a box [@cunningham2011], and this is what our evidence is for a small $\sigma$. And the comparison isn't new. For yes or no with a few hundred readings, others have also found that EP is close to the exact evidence and that Laplace is not [@kuss2005; @nickisch2008].

:::{dropdown} Code: the evidence, by hand and with pyrox

```python
def alone(m, v, nat, lam):
    """log ∫ N(f; m, v) exp(nat f − ½ lam f²) df, for one site."""
    r = nat - lam * m
    return (
        0.5 * v * r**2 / (1 + v * lam)
        - 0.5 * jnp.log1p(v * lam)
        + nat * m
        - 0.5 * lam * m**2
    )


mc, vc = cavity(m, jnp.diag(S), nat, lam)
log_z = report(low, high, mc, vc)[0]
evidence = integral + (log_z - alone(mc, vc, nat, lam)).sum()  # −538.36

# today (pyrox-gp): a report is a row with its two limits
NO = jnp.array(False)


def between(f, s, _):
    return dist.IntervalCensoredDistribution(dist.Normal(-f, s["sigma"]), NO, NO)


reports = pg.DistLikelihood(between, {"sigma": SIGMA})
rows = jnp.stack([-high, -low], 1)
rule = pg.ExpectationPropagation(max_iter=200, evidence="ep")
fitted = prior.condition_nongauss(reports, rows, strategy=rule)
assert fitted.converged and abs(fitted.q_mean - m).max() < 0.01
```

`ExpectationPropagation` works for every likelihood, because it computes the moments with a rule and not with [Eq. %s](#gp-ep-eq-closed). It does all sites together with `damping=0.5`. Its default of `max_iter=40` is not enough here, so we give it 200. And look at `converged`.
:::

(gp-ep-step-5)=
### Step 5: Moments without a formula

Uses [Eq. %s](#gp-ep-eq-tilted).

For most likelihoods $\hat{Z}_n$ has no closed form. But it is an integral over one number, so a [Gauss-Hermite rule](#gp-sites-step-3) does it. We put $Q$ nodes $f_i$ on the cavity, weigh each one with the likelihood there, and take the mean and the variance. This is what pyrox does, with 20 nodes.

| Likelihood | Moments |
|:--|:--|
| Gaussian | exact, and one round is enough |
| probit, limit, interval, category with an order | exact, [Eq. %s](#gp-ep-eq-closed) |
| logit, counts, Student-t | a rule in one dimension |
| anything with a jump | exact in pieces, because a rule needs a smooth function |

**When is a rule not good enough?** In [11.3](#gp-laplace) EP was one row in a table, and in 7 of the 268 seabird surveys it gave no number at all. We thought that negative precisions were the reason. They aren't. All 7 surveys have at least one transect with 100 to 751 birds.

::::{figure}
:label: fig-gp-ep-nodes

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "nodes",
  "alt": "A narrow hump near 480 birds per square kilometre, for a count of about 600 birds. The nearest two of 40 nodes stand left and right of it, far outside. One of them gets 99.98 percent of the weight. For a small count the hump is wide and many nodes lie on it"
}
:::

Computed in your browser, for 1.25 km² and 40 nodes. Start with 1 bird and go up, and watch the nodes.
::::

The nodes stand on the cavity, which is wide, because the neighbours didn't expect 600 gulls. But a count of 600 is a very precise reading, so the tilted distribution is a needle, and it fits between two nodes. Then one node gets all the weight. The rule says "the variance is almost zero", the site gets a precision that is a million times too high, and one round later a cavity has a negative variance.

So the check is simple: **if one node has almost all of the weight, the rule is too coarse.** More nodes help only slowly, because their distance falls with $1 / \sqrt{Q}$. It is better to put them on the tilted distribution and not on the cavity. We used a fine grid, and then all 7 surveys settle in 36 to 39 rounds. Their worst transect is 0.05 to 0.13 away from the exact mean, and with Laplace it is 0.27 to 0.42. pyrox does this too: it looks for the peak of each tilted distribution and puts a second set of nodes there. In `gaussx_infer.ep_tilted_moments` this is `adaptive=True`.

:::{dropdown} Code: a needle between two nodes

```python
# 650 gulls on 1.25 km², and the others say N(−0.43, 1.63²) for the logarithm per km²
flock = lambda f: 650 * f - 1.25 * jnp.exp(f)
rough = gi.ep_tilted_moments(flock, jnp.array(-0.43), jnp.array(1.63**2), order=40)
f = jnp.linspace(-12, 12, 48001)
share = jax.nn.softmax(flock(f) - 0.5 * ((f + 0.43) / 1.63) ** 2)
width = jnp.sqrt((share * (f - share @ f) ** 2).sum())
```

The rule says $2 \cdot 10^{-8}$ for the width, and the truth is 0.039. With `adaptive=True` it says 0.039 as well.
:::

(gp-ep-step-6)=
### Step 6: A precision below zero

Uses [Eq. %s](#gp-ep-eq-site).

Can $\lambda_n$ be negative? [Eq. %s](#gp-ep-eq-site) says yes, if $h > 0$, so if the tilted distribution is *wider* than the cavity. The reading was a surprise, and now we know less than before. For our reports this can't happen, but for readings that can be wrong it does. So we go back to the 372 ships of [11.3](#gp-laplace-step-4), which measured the sea temperature with Student-t noise. Some of them are far away from the map, one by 68 °C.

Many programs don't allow this. They keep $\lambda_n$ above a tiny positive floor, because they take its square root. The information $\lambda_n \tilde{y}_n$ stays as it is. pyrox did this too when we wrote this page. It sounds harmless, because $\lambda_n$ was almost zero anyway. Is it?

::::{figure}
:label: fig-gp-ep-signed

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "signed",
  "alt": "On the left the precision of 372 sites against the reading minus the map. It is highest at zero. When cut off at zero, all ships that are more than about 4 degrees away have a precision of zero. When negative precisions are allowed, they lie a bit below zero. On the right how far the map is from the exact one at each ship: up to 1.2 degrees too cold when cut off, and almost nothing with negative precisions"
}
:::

Computed, against exact draws. Change to "negative precisions allowed" and look at the right side.
::::

| 372 ships with Student-t noise | Sites at the floor, or negative | Map off by | At worst | Error bar, exact is 1 | Evidence |
|:--|--:|--:|--:|:--|--:|
| EP with a floor, the information stays | 36 | 0.24 °C | 1.24 °C | 0.93 to 1.05 | −869.2 |
| EP, a ship at the floor loses its reading | 37 | 0.36 °C | 1.86 °C | 0.92 to 1.08 | −870.8 |
| Laplace, true curvature | 37 | 0.025 °C | 0.11 °C | 0.95 to 1.03 | −868.2 |
| EP with a floor, the information is matched again, as in pyrox | 33 | 0.007 °C | 0.02 °C | 0.94 to 1.02 | −867.7 |
| **EP, negative allowed** | 33 | **0.006 °C** | **0.02 °C** | 0.98 to 1.02 | **−867.7** |

**With negative precisions EP is almost exact, and with a floor that leaves the information as it is, it is much worse than Laplace.** And the floor doesn't tell you: it settles nicely, after the same number of rounds.

Look at the right side of the figure again. With the floor the map is too *cold*, almost everywhere. Why? At the place $f$, a site pulls with $\lambda_n \tilde{y}_n - \lambda_n f$. If we change $\lambda_n$ by $\delta$ and leave the information as it is, then the pull changes by $-\delta f$. So the error is proportional to $f$ itself, which is about 7 °C here. But 7 °C is only a number on a scale. **In kelvin, the same ships with the same model give a map that is 84 °C off,** and `converged` is false. If we subtract the mean first, the error is 0.24 °C at most. So if your program has such a floor, subtract the mean of the prior from your readings.

To drop the reading instead is no solution. The error is then largest around the ships that are 4 to 8 °C off, because these are not so wrong that one can ignore them. Student-t noise says "I half believe you", and an empty site can't say this.

A better repair is to calculate the information *after* the cut. The site has two numbers, and the floor takes one of them away. With the other one we can still match the mean $\hat{m}_n$ of the tilted distribution:

$$
\lambda_n \tilde{y}_n = \hat{m}_n \left( \lambda_n + \frac{1}{v_n^c} \right) - \frac{m_n^c}{v_n^c}
$$ (gp-ep-eq-floor)

Now a shift of the scale shifts the map by the same amount, so °C and kelvin give the same answer. Only the width of such a ship is wrong, and that matters little: the map is 0.02 °C off at worst. pyrox does it like this today.

To get the widths right too, we need two changes. The regression may not take a root of $\gmat{\Lambda}$. With $\mat{B} = \mat{I} + \mat{L}^\top \gmat{\Lambda} \mat{L}$ from the code of Step 3 it is

$$
\mat{S} = \mat{L} \mat{B}^{-1} \mat{L}^\top, \qquad \vect{m} = \gvect{\mu} + \mat{S} \left( \gmat{\Lambda} \tilde{\vect{y}} - \gmat{\Lambda} \gvect{\mu} \right)
$$ (gp-ep-eq-signed)

and $\mat{B}$ is positive exactly if the whole Gaussian is a proper one, whatever the sign of single $\lambda_n$. And a step can now go too far. So we check after each round that $\mat{B}$ has a Cholesky factor and that all cavities are positive, and halve the step if not. For the ships this was never needed. With outliers that agree with each other it can be, and then EP may not settle at all [@jylanki2011].

The option to switch the floor off in pyrox is [an issue](https://github.com/jejjohnson/pyrox/issues/736). Until then the code below does it.

:::{dropdown} Code: EP with negative precisions

The sea temperatures are the ones from [11.3](#gp-laplace-problem) (18 MB, needs `netCDF4`).

```python
import netCDF4

WATER = (
    f"{NCEI}/data/international-comprehensive-ocean-atmosphere/v3/archive/netcdf/1980/"
    "ICOADS_R3.0.0_1984-01.nc"
)
raw = urllib.request.urlopen(WATER, timeout=600).read()
with netCDF4.Dataset("memory", memory=raw) as nc:
    lat, lon, hours, sst, kind = (
        np.ma.filled(nc[k][:].astype(float), np.nan)
        for k in ("lat", "lon", "HR", "SST", "PT")
    )
    lon = np.where(lon > 180, lon - 360, lon)
    keep = (lat > 39.5) & (lat < 44.6) & (lon > -73) & (lon < -65.5)
    keep &= np.isfinite(sst) & (kind == 5)  # 5 is a ship
    date = [int(b"".join(d)[-2:]) for d in np.ma.filled(nc["date"][keep])]
lat, lon, sst = lat[keep].round(2), lon[keep].round(2), sst[keep].round(2)
when = (np.array(date) + np.nan_to_num(hours[keep]) / 24).round(3) - 1
_, one = np.unique(np.column_stack([lat, lon, when]), axis=0, return_index=True)
one = np.sort(one)  # one report for each place and hour
east = (lon + 69) * 111.2 * np.cos(np.radians(42))
sailed = np.column_stack([east, (lat - 42) * 111.2, when])[one]
sst = jnp.asarray(sst[one])
```

```python
LEVEL, NU, SCALE_T = 7.332, 4.0, 1.555
warm = pg.Matern(init_variance=2.027**2, init_lengthscale=1.0, nu=1.5)
scaled = jnp.asarray(sailed / np.array([151.0, 151.0, 50.0]))
K_sea = warm(scaled, scaled) + 1e-4 * jnp.eye(len(sst))
L_sea, sea = jnp.linalg.cholesky(K_sea), LEVEL * jnp.ones(len(sst))
GRID = jnp.linspace(-12, 12, 3001)


def ship(m, v):
    """The mean and the variance of a cavity times Student-t noise, on a grid."""
    f = m[:, None] + jnp.sqrt(v)[:, None] * GRID
    log_t = -(NU + 1) / 2 * jnp.log1p((sst[:, None] - f) ** 2 / NU / SCALE_T**2)
    share = jax.nn.softmax(log_t - 0.5 * GRID**2, 1)
    mean = (share * f).sum(1)
    return mean, (share * (f - mean[:, None]) ** 2).sum(1)


@jax.jit
def signed_round(nat, lam, least, rate=0.5):
    m, S, _ = regress(L_sea, sea, nat, lam)
    mc, vc = cavity(m, jnp.diag(S), nat, lam)
    mean, var = ship(mc, vc)
    new_lam, new_nat = 1 / var - 1 / vc, mean / var - mc / vc
    new_lam = jnp.maximum(new_lam, least)
    return nat + rate * (new_nat - nat), lam + rate * (new_lam - lam)


maps = {}
for least in (1e-6, -jnp.inf):
    sites = jnp.zeros(len(sst)), jnp.zeros(len(sst))
    for _ in range(60):
        sites = signed_round(*sites, least)
    maps[least] = regress(L_sea, sea, *sites)[0]
negative = (sites[1] < 0).sum()  # 33
between_them = abs(maps[1e-6] - maps[-jnp.inf]).max()  # 1.2 °C

# today (pyrox-gp): a floor, and the information is matched again
rule = pg.ExpectationPropagation(max_iter=200)
ships = pg.StudentTLikelihood(df=NU, scale=SCALE_T)
for zero in (0.0, 273.15):  # °C and kelvin
    warm_prior = pg.GPPrior(
        warm, scaled, mean_fn=lambda x, z=zero: (LEVEL + z) * jnp.ones(len(x)), jitter=1e-4
    )
    q = warm_prior.condition_nongauss(ships, sst + zero, strategy=rule)
    off = abs(q.q_mean - zero - maps[-jnp.inf]).max()  # 0.01 °C, both times
```
:::

(gp-ep-step-7)=
### Step 7: Only a part of a reading

EP takes out a whole site and puts back a whole reading. We can also take out only a part $\alpha$ of the site, put back $p(y_n \mid f)^\alpha$, match the moments, and scale the change by $1 / \alpha$. This is **power EP** [@bui2017]. For $\alpha = 1$ it is EP. For $\alpha \to 0$ the cavity becomes the whole posterior, and we get the sites of variational inference, which is [11.5](#gp-vi-step-4). So $\alpha$ is a dial between the two. We have seen the same dial in [10.1](#gp-fitc-vfe-step-7), where it goes from FITC to the variational bound for inducing points. There the "reading" was Gaussian and the lost variance was the problem, but it is the same calculation. A small $\alpha$ also makes the steps calmer, because less is taken out of the map at once. `gaussx_infer.ep_tilted_moments` has it as `power`.

(gp-ep-solved)=
### Running example: Where could one not see 3 miles?

First we look at how far the two Gaussians are from the truth. The exact answer comes from 16,000 draws with {term}`elliptical slice sampling <Elliptical slice sampling>` [@murray2010elliptical], for the same settings. (Four chains, and they agree.)

::::{figure}
:label: fig-gp-ep-gap

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "On the left, how far the middle of the Gaussian is off at each station, against the exact visibility. With Laplace, stations with an open report are up to 0.3 too low, and the further one can see, the more. With only yes or no they are up to 1.6 too low, and stations with less than 3 miles are up to 0.7 too high. On the right the chance of less than 3 miles, exact and with the method. With EP the dots lie on the lines"
}
:::

Each dot is one station. Go through all four combinations.
::::

| 348 stations | $f$ off by | At worst | Error bar, exact is 1 | Chance of less than 3 miles, off by | At worst |
|:--|--:|--:|--:|--:|--:|
| Full reports, Laplace | 0.086 | 0.30 | 0.99 | 0.001 | 0.013 |
| Full reports, **EP** | 0.002 | 0.014 | 0.99 | 0.000 | 0.009 |
| Yes or no, Laplace | 0.99 | 1.64 | 1.07 | 0.050 | 0.109 |
| Yes or no, **EP** | 0.13 | 0.27 | 0.93 | 0.003 | 0.018 |

**Where a report has two limits, Laplace is right. Where it has an open end, Laplace is too low.** The reason is the one from the beginning. Behind the limit the likelihood is flat, so the hill has a long ridge on this side, and the summit is at its steep end. With full reports the neighbours that have a number help, and the error is at most 0.3, a factor of 1.35. With only yes or no all reports have an open end, and Laplace is off by up to 1.64. This is a factor of five.

EP isn't exact there either. It is 0.13 off, and its error bars are 7 % too small. This is the price of A3. But for the question "can one see 3 miles?" this is 0.003 on average.

Over the 40 moments this was no exception. The median of the worst station is 0.25 with Laplace and 0.03 with EP for the full reports, and 0.45 and 0.04 for yes or no. The worst of all was 1.67 with Laplace and 0.28 with EP. (0.03 is also about the noise of our draws.)

Now the question. We put cells of 0.2° on the land within 100 km of a station. This is an area of 1.2 million km², a bit more than twice that of France.

::::{figure}
:label: fig-gp-ep-map

:::{anywidget} figures/ep.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "On the left a map of the chance of less than 3 miles. It is near 100 percent over the state of New York, eastern Pennsylvania and New Jersey, and near zero in New England and around the Great Lakes. On the right the probability of the area where one can't see 3 miles. For full reports the three curves are the same, near 158 thousand square kilometres. With only yes or no, Laplace has a long tail to 400 thousand"
}
:::

Computed at the settings from above. Change to "only yes or no" and then to Laplace, and look at the pale colour far away from the smoke.
::::

| Area with less than 3 miles, in km² | Full reports | Only yes or no |
|:--|:--|:--|
| Exact | **158,000** (137,000 to 184,000) | **147,000** (130,000 to 166,000) |
| EP | 158,000 (136,000 to 185,000) | 148,000 (129,000 to 184,000) |
| Laplace | 158,000 (136,000 to 185,000) | 191,000 (135,000 to 386,000) |

**On the afternoon of 7 June one could not see 3 miles on about 158,000 km², from Lake Ontario to New Jersey, and around Chesapeake Bay.** Two things to learn from this:

- **With full reports Laplace gives the same answer.** It is wrong where one can see far, and there nobody asks for 3 miles.
- **With yes or no it doesn't.** Laplace puts the map too close to the limit everywhere. Then each cell in Maine or Ohio gets a small chance of smoke, and many small chances make a large area. Its answer is 30 % too high, and the upper end is more than twice as high.

(gp-ep-test)=
### Running example: Hide some squares

So far we asked how close we are to the exact posterior of our model. But is the model any good? We cut the map into squares of 150 km, hide a fifth of them with all their stations, fit the settings again without them, and predict the hidden reports. We do this for five folds at 20 moments, which gives 6,770 hidden reports. The score is the logarithm of the chance that a method gave to the report that came, so higher is better. The {term}`Brier score <Brier score>` is for "less than 3 miles", and here lower is better.

| Method | Nats per report | Against EP | Brier score |
|:--|--:|--:|--:|
| **EP** | **−1.37** | 0 | 0.044 |
| Laplace | −1.39 | −0.01 ± 0.01 | 0.044 |
| "10 miles or more" is 10 miles, Gaussian noise | −1.68 | −0.31 ± 0.05 | 0.044 |
| Only the reports with two limits | −1.97 | −0.60 ± 0.06 | 0.067 |
| The shares of all other stations, no map | −2.20 | −0.82 ± 0.04 | 0.062 |
| The ten nearest stations, no GP | −2.27 | −0.90 ± 0.04 | 0.044 |

- **Don't throw away the open reports, and don't take them for a number.** Among the GPs this is the largest effect. Without them, only stations in bad air are left, and then the whole map looks bad. If we take them for 10 miles, then the map gets a hard ceiling that isn't there.
- **EP and Laplace are the same here.** What we don't know about a hidden square is much larger than the error of Laplace. This was the same for the birds in [11.3](#gp-laplace-test).
- **For the simple question the ten nearest stations are as good as the GP.** The smoke has large and smooth edges, and there are many airports. So if you only want to know "less than 3 miles?" at a new place, take the share of the neighbours. The GP is better if you want the number, or the area with its error bar.

**And with only yes or no?** We hide the same squares in the 12 moments that have at least ten stations with less than 3 miles:

| Method | Brier score |
|:--|--:|
| **EP on yes or no** | **0.059** |
| EP on the full reports | 0.064 |
| The ten nearest stations | 0.064 |
| The share of all other stations | 0.095 |
| Laplace on yes or no | 0.113 |

Here the choice matters. Laplace is twice as bad as EP, and even worse than having no map at all. Its Gaussian isn't the reason. It is the [evidence that runs away](#gp-ep-step-4): in about half of these fits Laplace chooses a reach of 5 to 11 km, so it knows nothing about a hidden square. We also see that yes or no is enough to forecast yes or no. The full reports are not better for it.

**What if the sensor had stopped earlier?** The last test is only possible because we have more than we need. We pretend that all sensors stop at 5 miles, so 5,778 reports become "5 miles or more". Then we ask for the chance of the number that the station really sent. EP gives −1.14 nats, and Laplace −1.10, with a difference of 0.04 ± 0.03. So both are the same. If we knew nothing but the true shares of these numbers at this moment, which nobody would, we would get −1.73. **So the map knows something about what the sensor can't see**, because a station deep inside of the clear air is likely to see further than one next to the smoke.

One caveat. The chances are a bit too high. Where EP says 48 % for less than 3 miles, it happens in 37 % of the cases, and where it says 17 %, in 12 %.

(gp-ep-cost)=
## What it costs

| Step | Work | 500 stations | 2,000 stations |
|:--|:--|--:|--:|
| One regression on sites, with all variances | $N^3$ | 0.02 s | 0.4 s |
| EP, all together, $\rho = 0.5$ | 34 to 36 rounds | 1.5 s | 32 s |
| EP, all together, full steps, if they settle | 17 to 20 rounds | 0.8 s | 19 s |
| EP, one after the other | 9 rounds | 1.9 s | 120 s |
| Laplace | 7 to 8 steps | 0.13 s | 2.6 s |

On four cores. **EP costs about ten times as much as Laplace.** It needs more rounds, and each round needs all variances $s_n^2$, and not only the mean. (Our code also checks each step for negative cavities, which doubles the work.) The moments themselves cost nothing. One after the other needs the fewest rounds, but its small updates are slow for a large table, because each one has to touch all of the memory.

The search for the settings repeats the fit, but each one can start at the sites of the last one. For our 348 stations it takes about eight seconds. 16,000 exact draws take half a minute, but only because EP's Gaussian is such a good start for them, and they don't give the evidence. For more than a few thousand readings, take the inducing points of [chapter 10](#gp-ch10), or [11.5](#gp-vi-cost).

(gp-ep-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-ep-a1), a smooth field | a mountain in the clouds, a fog bank | a station far outside of its cavity | take it out, or a second field with a short reach |
| [A2](#gp-ep-a2), an honest report | a broken sensor | the same, and an evidence that wants a larger $\sigma$ | Student-t noise, with [negative precisions](#gp-ep-step-6) |
| [A3](#gp-ep-a3), one hump | outliers that agree with each other, a report with two answers | it doesn't settle, or another start gives another map | start from Laplace, smaller steps, or draw |
| [A3](#gp-ep-a3), a round hump | many weak reports that all say the same | error bars some percent too small, an evidence some tenths too low | importance weights on EP's Gaussian |
| the rounds settle | full steps, a large field | sites that jump, a negative cavity | [$\rho$ of 0.5, or one after the other](#gp-ep-step-3) |
| the rule sees the hump | a very precise reading that nobody expected | one node has all of the weight, `nan` | [a finer rule](#gp-ep-step-5) |

(gp-ep-which)=
## Which one to use

| Your problem | Take | In pyrox |
|:--|:--|:--|
| limits, intervals, yes or no, up to some thousand | **EP** | `ExpectationPropagation(max_iter=200, evidence="ep")` |
| the same, and you need the settings | EP's evidence, [not that of Laplace](#gp-ep-step-4) | `log_marginal_approx` of this fit |
| counts, and you need a total or a map | [Laplace](#gp-laplace-which) is enough | `LaplaceInference(damping=0.5, max_iter=100)` |
| outliers, Student-t | EP, or Laplace ([Step 6](#gp-ep-step-6)) | `ExpectationPropagation(max_iter=200)`, or `LaplaceInference` |
| many thousand readings | [variational inference in 11.5](#gp-vi), in mini-batches | `ConjugateVI` |

If you don't know, fit both. They cost seconds. If they agree, then use either, and if they don't, then EP is most likely the better one, and the difference shows you which readings have a long flat side.

(gp-ep-chapter)=
## The rest of the chapter

| Page | Where it looks at the likelihood |
|:--|:--|
| [11.1](#gp-zoo) | nowhere yet, it chooses the likelihood |
| [11.2](#gp-sites) | a straight line on average, for one round |
| [11.3](#gp-laplace) | slope and bend at the summit, or their mean over the cavity |
| **11.4, this page** | the mean and the variance of the cavity times the likelihood |
| [11.5](#gp-vi) | the mean slope and bend over the posterior itself, so that a bound is as high as possible |
| [11.6](#gp-fast-sites) | any of these, with a fast regression |

An [older page](#gp-moment-sites) has the same sites for the rain gauges of the moment form. There $\tilde{y}_n$ is called $\tilde{\mu}_n$. The old notebook on [expectation propagation](../notebooks/advanced_gp_ep.ipynb) shows the strategy alone, with yes or no on a small made-up example.

(gp-ep-reference)=
## Words and symbols

{term}`Site <Site>`, {term}`cavity <Cavity>`, {term}`censored reading <Censored reading>` and {term}`damping <Damping>` have their entries on other pages. New here are:

:::{glossary}
Tilted distribution
: What the other readings say about one point, times the true likelihood of the reading there. Expectation propagation matches its mean and its variance.

Expectation propagation
: Sites that give each cavity the mean and the variance of its tilted distribution, repeated until nothing changes.

Power EP
: Expectation propagation with only a part of each reading at a time. It connects expectation propagation with variational inference.

Visibility
: The distance at which one can still see a dark object by day. Sensors at airports stop at about 10 miles.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | readings, here stations | — | — |
| $y_n$, $\vect{y}$ | report $n$, all of them | — | miles |
| $l_n$, $u_n$ | lower and upper limit of a report, or $\mp\infty$ | $\mathbb{R}$ | log miles |
| $f_n$, $\vect{f}$ | logarithm of the visibility at station $n$, at all stations | $\mathbb{R}$, $\mathbb{R}^{N}$ | log miles |
| $\gvect{\mu}$, $\mat{K}$ | mean and covariance of the prior at the stations | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | that of $f$ |
| $\sigma$ | noise of the sensor, how fuzzy a limit is | $\mathbb{R}$ | log miles |
| $\tilde{y}_n$, $\lambda_n$, $\gmat{\Lambda}$ | made-up reading and precision of a site, all precisions | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{N \times N}$ | as $f$, $1/f^2$ |
| $t_n(f)$ | the site without its factor | $\mathbb{R} \to \mathbb{R}$ | — |
| $m_n$, $s_n^2$, $\vect{m}$, $\mat{S}$ | mean and variance of the posterior, at one station and at all | $\mathbb{R}$, $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | as $f$, $f^2$ |
| $m_n^c$, $v_n^c$ | mean and variance of the cavity | $\mathbb{R}$ | as $f$, $f^2$ |
| $\hat{p}_n$, $\hat{m}_n$, $\hat{v}_n$ | the tilted distribution, its mean and variance | — | as $f$, $f^2$ |
| $\hat{Z}_n$ | the chance that the others give to report $n$ | $\mathbb{R}$ | — |
| $g$, $h$ | first and second derivative of $\log \hat{Z}_n$ in $m_n^c$ | $\mathbb{R}$ | 1/unit of $f$, its square |
| $\Phi$, $\varphi$, $a$, $b$, $t$ | normal distribution and its density, scaled limits, their scale | $\mathbb{R}$ | — |
| $\rho$ | length of a step, 1 is a full one | $\mathbb{R}$ | — |
| $\mat{L}$, $\mat{B}$ | a root of $\mat{K}$, and $\mat{I} + \mat{L}^\top \gmat{\Lambda} \mat{L}$ | $\mathbb{R}^{N \times N}$ | — |
| $\alpha$ | the part of a reading in power EP | $\mathbb{R}$ | — |
:::

The fits, the exact sampler, the checks and the drawing code are in GeoBench, in [`reports/gp-smoke-day/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-smoke-day).
