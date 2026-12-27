---
title: "11.6 · Sites in the fast forms: INLA and Markov GPs"
subtitle: "Gaussian processes · the likelihood isn't Gaussian"
short_title: "11.6 Sites in the fast forms"
description: "On how many days does lightning come to the launch pads of Cape Canaveral, and where around would it be quieter? We have 39 years of yes or no in one place, and maps of single months. We put the Gaussian sites of this chapter into a Kalman smoother and into a sparse precision, where one round costs almost nothing. Then we look at steps that swing, at a grid over the settings, at skewed error bars, and at days that the archive has lost."
label: "gp-fast-sites"
date: "2026-12-27"
keywords: ["Gaussian processes", "INLA", "integrated nested Laplace approximation", "Markov GP", "Kalman smoother", "expectation propagation", "sparse precision", "simplified Laplace", "lightning", "NLDN", "Cape Canaveral", "pyrox"]
abbreviations:
  INLA: Integrated nested Laplace approximation
  EP: expectation propagation
  VI: variational inference
  NLDN: National Lightning Detection Network
  SPDE: stochastic partial differential equation
---

+++ {"part": "abstract"}

In this chapter we have replaced each awkward reading by a made-up plain one, a site, and then the map was a regression. We have chosen the sites in [three](#gp-laplace) [different](#gp-ep) [ways](#gp-vi), but the regression was always the same: a dense matrix, and $N^3$ of work. On this page we keep the sites and change the regression. For a long record we take a Kalman smoother, and for a map a sparse precision. Our readings are the days with lightning at the launch pads of Cape Canaveral from 1987 to 2025, and maps of single months. The question is on how many days it comes, and where around it would be quieter.

+++

(gp-fast-sites-problem)=
## The problem

A {term}`site <Site>` is a made-up reading $\tilde{y}_n$ with a precision $\lambda_n$ ([11.2](#gp-sites)). All methods of this chapter do the same two things in turns. They choose new sites from the Gaussian that they have, and then they do a regression on these sites. The first part looks at one reading after the other, so it is cheap. The second part is the expensive one. With a dense matrix, 4,000 readings take two seconds for a single round, and we need ten to forty rounds for one setting, and a hundred settings until we have the best one.

But we already know two forms of the Gaussian process (GP) in which a regression is cheap. Along a line there is a chain of states, with a walk forward and a walk back ([the state-space form](#gp-state-space)). On a map there is a precision matrix that is almost empty ([9.2](#gp-spde)). **Can we just put the sites in there? And if a round is nearly free, what can we do with all the time that we save?**

### Running example: Lightning at the launch pads

You can't start a rocket when there is lightning. Cape Canaveral has the most famous launch pads of the world, and it sits in the corner of the United States with the most thunderstorms. In summer the sea breezes from both sides of Florida meet, and almost every second afternoon there is a storm.

A network of antennas, the National Lightning Detection Network (NLDN), listens to all strikes in the country [@cummins1998]. NOAA gives away its daily summaries: for each tile of 0.1° the number of strikes on this day. We only ask "was there any?", in cells of 0.3° (about 30 km). This gives us a cube of yes and no, and we cut it in two directions.

::::{figure}
:label: fig-gp-fast-sites-data

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of Florida with the number of days with lightning in one month. In August 2021 it is 15 of 31 at the launch pads, more than 20 in the middle of the peninsula, and few over the open Atlantic. On the right 39 years of days at the pads, one row for each year, with most lightning from June to September, and black gaps in 2011, 2020 and 2025"
}
:::

The real data. Go through the months on the left. On the right, look for the black days.
::::

| | A long column | A wide slice |
|:--|--:|--:|
| Place | the cell of the pads | 1,080 cells around it |
| Time | 14,245 days, 1987 to 2025 | one month |
| One reading | lightning on this day, yes or no | days with lightning out of 31 |
| Known readings | 14,001 | 1,080 |
| Yes | 2,985 | 15 of 31 at the pads in August 2021, 0 of 29 in January |

**The black days are holes.** On 244 days there isn't a single strike in the file for the whole United States. In 2020 this happens on 58 days, and in 2025 all of September is gone. This is not a quiet country, the day is just missing. If you don't check this, you count 58 calm days that nobody has seen. (We also looked for tiles and days that are in the archive twice, and there are none.) We have a judge for the holes: beside the pads there is an airfield, and its hourly reports say if somebody heard thunder. On days that we know from both, they agree 94 times out of 100.

:::{dropdown} Code: the cube of yes and no

No login is needed. It reads 370 MB and takes about three minutes.

```python
import gzip
import urllib.request
from datetime import date

import numpy as np

TILES = "https://www.ncei.noaa.gov/pub/data/swdi/database-csv/v2/nldn-tiles-{}.csv.gz"
START, ROWS, COLUMNS = date(1987, 1, 1), 30, 36  # cells of 0.3 degrees
number = lambda *day: (date(*day) - START).days

days = number(2026, 1, 1)
seen, struck = np.zeros(days, bool), np.zeros((days, ROWS, COLUMNS), bool)
for year in range(1987, 2026):
    raw = urllib.request.urlopen(TILES.format(year), timeout=900).read()
    for row in gzip.decompress(raw).decode().splitlines():
        if row[0] != "#":  # day, longitude, latitude, number of strikes
            when, lon, lat, _ = row.split(",")
            t = number(int(when[:4]), int(when[4:6]), int(when[6:]))
            seen[t] = True
            i, j = round((float(lat) - 24) * 10) // 3, round((float(lon) + 85.8) * 10) // 3
            if 0 <= i < ROWS and 0 <= j < COLUMNS:
                struck[t, i, j] = True
y = struck[:, 15, 17].astype(float)  # the cell of the launch pads


def month(year, m):
    """Days with lightning in each cell, and the days with a file."""
    t = slice(number(year, m, 1), number(year + m // 12, m % 12 + 1, 1))
    return struck[t][seen[t]].sum(0).ravel().astype(float), float(seen[t].sum())
```
:::

(gp-fast-sites-idea)=
## The idea

**ELI5: the same letter, another postman.** You translate an odd report into a plain one. That's the letter, and we know from this chapter how to write it. Then somebody has to carry all letters and compare each one with every other one. This is the dense matrix: with 14,000 letters there are 200 million pairs. But if the days stand in a row, then today only has to talk to yesterday. One postman walks the street once from left to right, and once back. And on a map each place only has to talk to the places next door.

The postman doesn't care who wrote the letter, and if it is a real reading or a made-up one. **So everything that we have learned about sites stays exactly as it is.**

::::{figure}
:label: fig-gp-fast-sites-chain

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "chain",
  "alt": "Forty made-up days with lightning or none, and the chance of lightning as a curve with a band. In two groups of missing days the curve goes slowly back to the average and the band opens. With half steps it settles. With full steps and a large size of the weather it never settles"
}
:::

Made-up days, computed in your browser. Click on a day to change it: lightning, a hole, none. Then make the weather larger and take full steps.
::::

**A hole is a site with precision zero.** It says nothing, so the postman walks past it. This is all that we need for the missing days.

:::{prf:algorithm} Sites with a fast regression
:label: gp-fast-sites-alg

**Input:** readings, a likelihood, a prior in a cheap form, a list of settings $\gvect{\theta}_k$, a step size $\rho$.

1. For each setting $\gvect{\theta}_k$:
   1. Start with the Gaussian of the prior.
   2. Choose new sites from it, by [Laplace](#gp-laplace-eq-site), [EP](#gp-ep-eq-site) or [VI](#gp-vi-eq-site). A hole gets $\lambda_n = 0$.
   3. Move a part $\rho$ of the way to them.
   4. Do the regression: walk the chain forward and back ([Step 2](#gp-fast-sites-step-2)), or solve with the sparse precision ([Step 3](#gp-fast-sites-step-3)).
   5. Go back to 2 until nothing moves. Keep the evidence $\log Z_k$.
2. Take the best setting, or weigh all of them with their evidence ([Step 6](#gp-fast-sites-step-6)).

**Output:** the Gaussian at each reading and hole, or a weighted mix of them.
:::

(gp-fast-sites-model)=
## The model

:::{prf:assumption} The season, and weather with a short memory
:label: gp-fast-sites-a1
:enumerator: A1

In the long column the hidden value of day $t$ is

$$
f(t) = \beta_0 + \sum_{k=1}^{2} \left( a_k \cos(k \omega t) + b_k \sin(k \omega t) \right) + w(t)
$$ (gp-fast-sites-eq-parts)

with $\omega = 2 \pi$ per year. The weather $w$ is a GP with a Matérn-3/2 kernel, with a size and a memory.
:::

:::{aside}
**A1 breaks** if the season itself changes from year to year, or if the network hears more strikes after an upgrade.
:::

:::{prf:assumption} A smooth map
:label: gp-fast-sites-a2
:enumerator: A2

In the wide slice the hidden value of a cell is $f(\vect{x}) = \mu + c(\vect{x})$. The map $c$ is a Matérn field in two dimensions, written with a sparse precision on a grid of nodes.
:::

:::{aside}
**A2 breaks** at a coast, where the chance jumps from one cell to the next.
:::

:::{prf:assumption} Coins
:label: gp-fast-sites-a3
:enumerator: A3

Given $f$, each day is a coin with the [logit](#gp-zoo-step-1):

$$
P(\text{lightning}) = \sigma(f) = \frac{1}{1 + e^{-f}}
$$ (gp-fast-sites-eq-logit)

The coins are independent. So $k$ days out of $n$ in one cell are binomial.
:::

:::{aside}
**A3 breaks** on the map, because one storm crosses many cells on the same day. We come back to this [at the end](#gp-fast-sites-breaks), and it matters.
:::

(gp-fast-sites-step-1)=
### Step 1: Only the regression changes

Uses nothing but [the site](#gp-sites-eq-site).

After we have chosen the sites, the posterior is

$$
q(\vect{f}) \propto \mathcal{N}(\vect{f}; \gvect{\mu}, \mat{K}) \prod_{n=1}^{N} \exp\left( \lambda_n \tilde{y}_n f_n - \tfrac{1}{2} \lambda_n f_n^2 \right)
$$ (gp-fast-sites-eq-posterior)

and the rule for the next site only wants two numbers per reading from it, the mean $m_n$ and the variance $s_n^2$. It doesn't ask how we got them. So there are three ways to compute the same thing:

| Form | We solve with | Work for one round | Where it works |
|:--|:--|:--|:--|
| Covariance | $\mat{K} + \gmat{\Lambda}^{-1}$, full | $N^3$ | everywhere |
| Sparse precision | $\mat{Q} + \mat{A}^\top \gmat{\Lambda} \mat{A}$, almost empty | about $J^{1.5}$ on a map | maps, networks, chains |
| Chain of states | a filter and a smoother | $N D^3$ | one dimension, mostly time |

Here $\mat{Q}$ is the prior precision of $J$ nodes, $\mat{A}$ reads the nodes at the places of the readings, and $D$ is the number of states of the chain. Look at how nice the sites fit into the second row: $\gmat{\Lambda}$ is diagonal, so it only adds to entries that $\mat{Q}$ has already. We derived both forms before, with sites in them, in [the precision form](#gp-precision-step-9) and [the state-space form](#gp-state-space-step-12). So we don't do it again here.

**Numbers check.** We take two years of our record, 717 days and 13 holes, the same settings, and Laplace's sites. Then we solve in all three forms:

| Against the dense matrix | Middle, off by at most | Variance, off by at most | $\log Z$ |
|:--|--:|--:|--:|
| Dense | | | −247.90955 |
| Sparse precision | $7 \times 10^{-12}$ | $3 \times 10^{-10}$ | −247.90955 |
| Chain | $3 \times 10^{-14}$ | $2 \times 10^{-14}$ | −247.90955 |

✓. **There is no approximation in the fast forms.** What is approximate is the site, and this error is the same in all three.

:::{dropdown} Code: three forms, one answer

This is a rough season with only one wave, so its numbers are a bit different from the table.

```python
import jax
import jax.numpy as jnp
import gaussx_infer as gi
import lineax as lx
import pyrox_lgm as lgm
import pyrox_ssm as ps
from argminax.solve import laplace_mode
from kernellib.functional import matern_kernel

jax.config.update("jax_enable_x64", True)
size, memory = 4.15, 1.12  # the settings of Step 5
t, ok = jnp.arange(730.0), seen[:730]
yes = jnp.asarray(y[:730])
mean = -4.0 - 3.0 * jnp.cos(2 * jnp.pi * (t - 20) / 365.25)  # a rough season

# the chain: Newton with a filter and a smoother as the regression
chain = ps.MarkovGPPrior(
    ps.MaternSDE(size**2, memory, order=1),
    t,
    mean_fn=lambda t: -4.0 - 3.0 * jnp.cos(2 * jnp.pi * (t - 20) / 365.25),
)
newton = ps.LaplaceMarkovInference(tol=1e-10)
fit = chain.condition_nongauss(lgm.Bernoulli(), yes, strategy=newton, mask=jnp.asarray(ok))

# the same sites, with a dense matrix
K = matern_kernel(t[ok][:, None], t[ok][:, None], size**2, memory, 1.5)
K = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
dense = gi.site_posterior(mean[ok], K, fit.site_nat1[ok], fit.site_nat2[ok])

# the same model, with a sparse precision
field = lgm.MarkovGP(ps.MaternSDE(1.0, 1.0, order=1), t, name="weather")
prior = lgm.LGMPrior((field,))
table = {"y": yes[ok], "weather": np.flatnonzero(ok), "offset": mean[ok]}
latent = prior.latent_prior({"weather.range_sigma": jnp.array([2 * memory, size])})
A, likelihood = prior.projector(table), lgm.Bernoulli().build(table["y"], {}, table)
modes = {
    step: laplace_mode(latent, likelihood, projector=A, offset=mean[ok], damping=step, max_iter=200)
    for step in (1.0, 0.5)
}
sparse = A.mv(modes[0.5].mode) + mean[ok]
gaps = abs(fit.q_mean[ok] - dense.mean).max(), abs(sparse - dense.mean).max()
```

`gaps` is $4 \times 10^{-15}$ for the chain and $6 \times 10^{-8}$ for the sparse form, which stopped a little earlier. The evidence is −249.84 in both. And look at `modes[1.0].converged`: it is `False`. This is [Step 4](#gp-fast-sites-step-4).
:::

(gp-fast-sites-step-2)=
### Step 2: The long column, a chain of states

Uses [A1](#gp-fast-sites-a1).

A Matérn-3/2 kernel in time is a chain with two numbers per day, the value and its slope ([the state-space form](#gp-state-space)). The season fits in as well. A wave with a fixed frequency is two states that turn around each other, and the average is one state that never moves. So we have $D = 7$ states, two for the weather and five for the season, and the season isn't fitted before. The smoother finds it together with the weather, and its uncertainty is in the error bars.

This looks a bit wasteful, since the season has just five numbers and we carry them through 14,245 days. But it costs almost nothing. One round over 39 years takes 0.03 s for the weather alone. EP needs 25 rounds, and with the seven states and all its integrals this takes about two seconds.

**And the holes?** We give each of them a site with $\lambda_n = 0$. In the filter the update is skipped, and the prediction goes on to the next day. In `pyrox-ssm` this is the `mask`. After the smoother each hole has a mean and a variance like any other day, from both sides.

:::{dropdown} Code: 39 years at once

```python
YEAR = 2 * np.pi / 365.25
times, record, known = jnp.arange(float(days)), jnp.asarray(y), jnp.asarray(seen)


def whole_record(theta):
    """Season and weather as states. theta holds the logarithms of the size and the memory."""
    waves = (ps.CosineSDE(jnp.array(100.0), jnp.array(YEAR * k)) for k in (1, 2))
    weather = ps.MaternSDE(jnp.exp(2 * theta[0]), jnp.exp(theta[1]), order=1)
    return ps.MarkovGPPrior(ps.SumSDE((ps.ConstantSDE(jnp.array(100.0)), *waves, weather)), times)


ep = ps.ExpectationPropagationMarkov(damping=0.5, max_iter=300, evidence="ep")


@jax.jit
def smooth(theta):
    return whole_record(theta).condition_nongauss(
        lgm.Bernoulli(), record, strategy=ep, mask=known
    )


r = smooth(jnp.log(jnp.array([size, memory])))
nodes, weights = np.polynomial.hermite_e.hermegauss(40)
average = lambda m, v: jax.nn.sigmoid(m[..., None] + jnp.sqrt(v)[..., None] * nodes) @ (
    weights / weights.sum()
)
chance = average(r.q_mean, r.q_var)
year = slice(number(2020, 1, 1), number(2021, 1, 1))
lost = float(chance[year][~seen[year]].sum())
```

It settles after 25 rounds. `lost` is 16.7, the lightning days that we expect in the [58 holes of 2020](#gp-fast-sites-solved).
:::

(gp-fast-sites-step-3)=
### Step 3: The wide slice, a sparse precision

Uses [A2](#gp-fast-sites-a2) and [A3](#gp-fast-sites-a3).

For the map we take a grid of $46 \times 44$ nodes, 30 km apart, which goes 150 km over the edge ([why](#gp-spde-step-5)). The Matérn field on it has a precision with 13 entries in a row at most. The count of a cell reads the four nodes around it. With the binomial, Laplace's site has a simple form:

$$
\lambda_n = n_n \, p_n (1 - p_n), \qquad \lambda_n \tilde{y}_n = k_n - n_n \, p_n + \lambda_n f_n, \qquad p_n = \sigma(f_n)
$$ (gp-fast-sites-eq-binomial)

**This is worth to remember: 31 coins are one site.** The likelihood has only one $f_n$ in it, so there is one precision, and a month of August with $p = 0.5$ gives $\lambda = 31 \times 0.25 = 7.8$. In January with $p = 0.01$ it is only $29 \times 0.0099 = 0.3$. We watched for a whole month, and we learned almost nothing about $f$. "Never" says that $f$ is small, but not how small.

(gp-fast-sites-step-4)=
### Step 4: Carry the step size over

Uses [Step 1](#gp-fast-sites-step-1).

We have seen full steps swing [with Newton](#gp-laplace-step-2), [with EP](#gp-ep-step-3) and [with VI](#gp-vi-step-3). The fast forms compute the same steps, so they swing too. And here it is easy to miss, because the programs do the loop for you.

::::{figure}
:label: fig-gp-fast-sites-swing

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "swing",
  "alt": "The value of f on one day over the rounds of Newton's method. With full steps it jumps between plus 8 and minus 34 forever. With half steps it is calm after ten rounds, at minus 2.4"
}
:::

Computed, for two years of days at the pads and the sparse form. This is one day out of 717.
::::

With full steps this day jumps between +8 and −34, and it never stops. A yes or no is almost flat far away from zero. So the bend there is close to zero, the site has almost no precision, and the next step is huge. Steps of 0.7 and 0.5 arrive at the same summit.

Now the whole record with EP, where all 14,001 sites move at once:

| EP, rounds until it settles | Size 4.1, memory 1.1 days | Size 1.5, memory 2.3 days |
|:--|--:|--:|
| Step 0.1 | 113 | 126 |
| Step 0.3 | 40 | 47 |
| **Step 0.5** | 25 | 32 |
| Step 0.7 | 19 | **never** |
| Step 0.9 | 16 | **never** |
| Step 1 | **never** | **never** |

Why is the second column so much worse, although its field is smaller? All 14,001 sites look at the same five numbers of the season. If each of them says "a bit more summer", and nobody knows that the others say it too, then the season gets it 14,001 times. The longer the memory, the more the sites share. **So start with 0.5, and never read a number before you have looked at `converged`.** In the loops of a search this is a single line, and without it a swing gives you an evidence that is wrong by any amount.

What do the programs do? In pyrox-ssm EP has 0.5 by default, and Laplace stops each step at one prior standard deviation, which is enough here (8 to 9 rounds). In pyrox-lgm, `inla` takes full Newton steps. For our real months this works. But when we draw the days of January again, as we do [below](#gp-fast-sites-breaks), it doesn't settle in 91 of 400 months. Half steps with `laplace_mode(..., damping=0.5)` always do.

(gp-fast-sites-step-5)=
### Step 5: Which evidence for the settings?

Uses [Step 2](#gp-fast-sites-step-2).

A round is cheap now, so we can search for the settings with all 14,001 days. But with which score? In [11.4](#gp-ep-step-4) Laplace's evidence ran away for yes or no. Does it get better with more data? You could think so. But each day still brings its own coin and almost its own weather, so the error of each site adds up.

With a chain we can check this against the truth. A {term}`particle filter <Particle filter>` [@gordon1993] sends 20,000 random stories of the weather through all days, and throws away those that don't fit. It gives $\log p(\vect{y})$ without a Gaussian, and only with a bit of noise. (It wants the season as known numbers. So we take the season of EP's fit for each size, and give it to all three.)

::::{figure}
:label: fig-gp-fast-sites-evidence

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "evidence",
  "alt": "The evidence over the size of the weather. The exact dots rise until a size of 3.5 and are flat after that. Expectation propagation follows them about 10 nats below. Laplace is 20 to 30 nats too low for small sizes, crosses the dots near 3 and then rises without an end"
}
:::

Computed from 14,001 days. The dots are exact up to half a nat.
::::

| Size of the weather | Exact | EP, minus the exact one | Laplace, minus the exact one |
|--:|--:|--:|--:|
| 1.5 | −5590.6 ± 0.3 | −4.6 | −18.9 |
| 2.75 | −5545.7 ± 0.6 | −10.4 | −22.2 |
| **3.5** | **−5544.4 ± 0.3** | −10.8 | +14.2 |
| 5 | −5545.6 ± 0.5 | −10.8 | +101.3 |
| 6 | −5547.0 ± 0.2 | −10.8 | +144.8 |

**EP is off by the same 11 nats everywhere where it matters, and this doesn't change which size wins.** Laplace's error goes from −29 to +145. If the season is known, it wants an ever larger weather. If the season is fitted along, as we do it in the end, then the error goes the other way: it takes a size of 1.5 and a memory of 2.3 days, and there EP is more than 40 nats below its best. Both are wrong, and only by chance the second one looks reasonable.

So we take EP's settings: **a size of 4.1 and a memory of 1.1 days.** The evidence is flat between 3 and 5.5. This size sounds large, but for a single yes or no it means that some days are nearly sure and others nearly impossible, and the smoother doesn't know which until it sees them. A memory of 1.1 days is short. After three days the weather has forgotten the storm.

:::{dropdown} Code: settings with the highest evidence of EP

```python
import scipy.optimize as so


def minus(q):
    r = smooth(jnp.asarray(q))
    return -float(r.log_marginal_approx) if r.converged else 1e6


found = so.minimize(
    minus, [1.0, 0.3], method="Nelder-Mead", options={"xatol": 0.02, "fatol": 0.02}
)
```

It finds 4.19 and 1.12 days, with a log evidence of −5578.66, after 29 fits of the whole record. This takes about a minute. If you leave out `evidence="ep"`, then you get a Laplace-type number at EP's sites.
:::

(gp-fast-sites-step-6)=
### Step 6: A grid over the settings

Uses [Step 3](#gp-fast-sites-step-3).

Until now we took the best setting, and acted as if it was the true one. The second idea of INLA [@rue2009] is not to choose. We put a small grid around the best setting $\gvect{\theta}$, do a fit at each point, and mix the results. The weight of a point is its evidence times its prior:

$$
p(f_n \mid \vect{y}) \approx \sum_{k} w_k \, q_k(f_n), \qquad w_k \propto Z_k \, p(\gvect{\theta}_k)
$$ (gp-fast-sites-eq-mix)

The integral over thousands of numbers $\vect{f}$ is done by Laplace, and the one over two settings by a sum. This is the "nested" in the name: integrated nested Laplace approximation. `inla` in pyrox-lgm chooses the points [along the axes of the hill](#gp-precision-step-7), about 40 for two settings.

::::{figure}
:label: fig-gp-fast-sites-grid

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "grid",
  "alt": "Points of the grid over the range and the size of the map for January 2021. With 144 cells they spread from 60 to more than 1,000 km, on top of a cloud of exact draws. With all 1,080 cells they are close together around 460 km"
}
:::

Computed. The small part has exact draws under it. Then look at the whole map.
::::

**When does the grid matter?** We did January 2021 twice, once with all 1,080 cells, and once with only the 144 cells around the pads, where 110 have no lightning at all.

| January 2021 | Range of the map | Size |
|:--|--:|--:|
| 1,080 cells | 491 ± 122 km | 1.18 ± 0.22 |
| 144 cells | 241 ± 132 km | 1.08 ± 0.45 |
| 144 cells, exact | median 225 km | median 1.03 |

In the small part we hardly know the range. And still, the error bar of a cell only grows from 93 % to 96 % of the exact one when we take the grid. With all cells the grid does nothing that you could see. The same in the long column: 12 settings, sizes from 3 to 6, and no chance on any day moves by more than 1.3 points.

**So the grid is an insurance.** It costs forty fits, and here a fit is a tenth of a second. If you have few readings, it can save you from a setting that was only a bit luckier than the others. If you have many, the best setting is enough. But in one case you always need it: when you want to say something about the settings *themselves*, for example "the range is between 280 and 700 km".

(gp-fast-sites-step-7)=
### Step 7: Error bars that aren't round

Uses [Eq. %s](#gp-fast-sites-eq-binomial).

Look at the pads in January: 0 of 29 days. How rare can lightning be there? The data say "at most a few percent". But they can't exclude that it is one day in a thousand. So the true posterior of $f$ has a long tail to the left. A Gaussian has no such tail. And Laplace puts it on the summit, which is too far to the right.

INLA has two corrections for this. They don't change the fit, only the middle and the shape of each marginal afterwards:

- **Move the middle** (`strategy="vb"`, the default). We ask for the shift of the mean with the [highest bound](#gp-vi-eq-bound), but only in a few directions, so it is cheap.
- **Move and skew it** (`strategy="sla"`, simplified Laplace). The third derivative of the log likelihood says to which side the hill is heavier. This gives a shift and a skewness for each number ([the formula](#gp-precision-step-10)).

::::{figure}
:label: fig-gp-fast-sites-marginals

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "marginals",
  "alt": "For 144 cells in January, how far the lower limit, the middle and the upper limit of f are from the exact ones. With the best settings and a Gaussian the lower limits are up to 0.9 too high. With the grid and the skewed marginals all three lie close to the zero line"
}
:::

Computed, against 16,000 exact draws of the map and its settings. Go from the left button to the right one.
::::

| January, 144 cells, average error in $f$ | Lower limit | Middle | Upper limit | Chance on one day, relative |
|:--|--:|--:|--:|--:|
| Best settings, Gaussian | +0.39 | +0.13 | +0.17 | +12 % |
| Grid, Gaussian | +0.29 | +0.15 | +0.19 | +15 % |
| Grid, moved middle | +0.15 | +0.05 | +0.10 | +5 % |
| **Grid, moved and skewed** | +0.07 | 0.00 | +0.04 | 0 % |

**The skewness helps more than the grid.** With both, INLA is almost exact, and it takes a few seconds instead of a minute of sampling. The grid alone even makes the chance a bit worse, because it adds settings with a large size, where the Gaussian is a bad one.

In August you don't need any of this. With 31 coins around one half, all four are within 0.01 of the exact answer. So look at the smallest count: if many cells are at zero or at the top, take `"sla"`.

And for the long column? There each reading is a single coin, so Laplace has the same problem in a stronger form. On the year 2010 its $f$ is off by 1.1 on average, and the chance on one day by up to 11 points. With EP it is 0.06 and 1.6 points. The cavity does here what the correction does for INLA. pyrox-lgm has no EP, but with counts you rarely miss it.

:::{dropdown} Code: INLA for January 2021

```python
east, north = np.meshgrid(np.arange(COLUMNS) * 29.32, np.arange(ROWS) * 33.36)
where = np.column_stack([east.ravel(), north.ravel()]) + 150  # km, with a margin
grid = lgm.SPDE(
    grid=(46, 44), spacing=30.0, name="field", prior=lgm.PCMatern(50.0, 0.05, 3.0, 0.05, d=2)
)
model = lgm.LGM(components=(grid,), likelihood=lgm.Binomial())


def monthly_map(k, n, **how):
    share = k.sum() / n / len(k)
    data = {
        "y": k,
        "n_trials": np.full(len(k), n),
        "field": where,
        "offset": np.full(len(k), np.log(share / (1 - share))),
    }
    return lgm.inla(model, data, theta_init=np.log([300.0, 1.0]), theta_tol=1e-4, **how)


pads = 15 * COLUMNS + 17
k, n = month(2021, 1)
january = {s: monthly_map(k, n, strategy=s) for s in ("gaussian", "vb", "sla")}
f = january["sla"].linear_predictor
limits = [float(jax.nn.sigmoid(v[pads])) for v in (f.q025, f.q975)]
best = january["sla"]
one_day = float(best.theta_weights @ average(best.predictor_means, best.predictor_variances)[:, pads])
```

At the pads the middle of $f$ is −4.70, −4.72 and −4.77 for the three ways. `limits` is 0.4 % to 1.8 %, and `one_day` is 0.9 %.
:::

(gp-fast-sites-solved)=
### Running example: How often, and where is it quieter?

First the long column. Each day with a file is known, so the chain has nothing to add there. It is the holes that we want.

::::{figure}
:label: fig-gp-fast-sites-year

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "year",
  "alt": "Summer 2020 at the pads. Dots at the top are days with lightning, at the bottom without. Grey stripes are days without a file. The curve goes up between stormy days and down between quiet ones, and in most stripes it is on the side where the airfield's thunder report is"
}
:::

Computed. The open circles are the thunder reports of the airfield, which the model has never seen.
::::

::::{figure}
:label: fig-gp-fast-sites-bars

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "bars",
  "alt": "Days with lightning at the pads for each year from 1987 to 2025, between 54 and 102. For 2020, 2024 and 2025 the chain adds 17, 5 and 12 days, with an interval on top"
}
:::

Computed. Without the holes, 2020 looks like a quiet year.
::::

**Lightning comes to the pads on 78 days a year.** 2020 has 61 in the archive. For its 58 holes the chain says $17 \pm 3$, so it was a normal year with 78. The airfield sent reports on 56 of these 58 days, and it heard thunder on 20 of them ✓.

There are 114 holes in all that the airfield can judge. It heard thunder on 34. The chain expects 28, and the season alone, without the neighbouring days, only 19. In nats per hole the chain has −0.42 and the season −0.61. So for a hole of one day it helps a lot to know yesterday and tomorrow. In September 2025 the whole month is gone, and there the chain falls back to the season. Its $12 \pm 4$ days for this year are mostly climate.

Now the map, for two months.

::::{figure}
:label: fig-gp-fast-sites-map

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "The chance of lightning on one day in August and in January 2021. In August it is above 70 percent in the south of the peninsula, 51 percent at the pads, and below 20 percent far out over the Atlantic. In January it is below 2 percent around the pads and up to 16 percent at the edges of the map"
}
:::

Computed with INLA. Compare "Only counting" with the first map.
::::

**The pads are at the edge of the storms.** In August 2021 the chance on one day was 51 %. If you go 60 to 120 km inland, it is 68 to 69 %. If you go 120 km out to the sea, it is 41 %, and at the edge of our map 14 %. So the coast is a good place, and every kilometre towards the sea helps a bit.

In January it is 0.9 %, between 0.4 and 1.8 %. We never saw any lightning there in this month, and "0 of 29" alone would only tell us "below 10 %". The neighbours do the rest. But don't take this number as the chance for *any* January. In the long column 4 % of all January days have lightning. One month tells you about this month.

(gp-fast-sites-test)=
### Running example: Hidden days and hidden squares

First the days. We hide blocks of ten days, one fifth of the record at a time, and fit the settings again without them. The rivals are simple: a logistic regression on the season, the share of days with lightning within a week of this date in the other years, and a logistic regression on the season plus the last seen day before the block and the first one after it.

| 14,001 hidden days | Nats per day | {term}`Brier score <Brier score>` | One day into the block |
|:--|--:|--:|--:|
| **Chain with EP** | −0.4214 | 0.1353 | −0.407 |
| Chain with Laplace | −0.4261 | 0.1361 | −0.412 |
| Season alone | −0.4245 | 0.1366 | −0.419 |
| Same week, other years | −0.4251 | 0.1366 | −0.420 |
| Season and the nearest seen days | −0.4215 | 0.1353 | −0.407 |

- **EP is 43 ± 12 nats ahead of the season** over the whole record, and all of it comes from the first two days of a block. After three days nobody knows more than the calendar.
- **The simple regression on the nearest days is just as good** (1 ± 7 nats). It is ten small regressions, one for each place in a block. If all your gaps look the same, take it. The chain does this for gaps of any shape with two settings, and it also gives you the sum over a year with an error bar.
- **Laplace is worse than the season alone**, by 22 nats. Its chances are pulled to the middle. Where it says 7 %, it was 4 %.

Then the map. We hide squares of $6 \times 6$ cells (180 by 200 km), again one fifth at a time, in all twelve months of 2021. The score is for the count of each cell.

| 12 months, 1,080 cells each | Nats per cell | Typical error, days | Months in which INLA is better |
|:--|--:|--:|--:|
| **INLA, grid** | −1.794 | 1.53 | |
| INLA, best settings | −1.794 | 1.53 | |
| Average of the five nearest cells | −1.821 | 1.68 | 9 of 12 |
| Same month in 15 other years, in this cell | −2.145 | 2.31 | 12 of 12 |
| One share for the whole map | −2.263 | 2.83 | 12 of 12 |

INLA is ahead of the five nearest cells by 0.027 ± 0.015 nats, which is not much, and in March, April and November it loses. The grid over the settings does nothing here. And a map of the same month is far better than 15 years of history: this month's storms are about *this* month.

(gp-fast-sites-cost)=
## What it costs

::::{figure}
:label: fig-gp-fast-sites-cost

:::{anywidget} figures/fast_sites.mjs
:css: figures/start.css

{
  "figure": "cost",
  "alt": "Seconds for one round over the number of readings on logarithmic axes. The dense matrix rises steeply to 1.8 seconds at 4,000 readings. The sparse map needs 0.04 seconds there, and both chains 0.01 seconds. At 14,245 days the chains need 0.03 to 0.04 seconds"
}
:::

Measured on one core, after compiling. The dashed lines are not measured, they only go on with the same slope.
::::

| One round, with all error bars | 1,000 readings | 4,000 | 14,245 |
|:--|--:|--:|--:|
| Dense matrix | 0.05 s | 1.8 s | about 80 s, and 1.6 GB for one matrix |
| Sparse precision, a map | 0.004 s | 0.04 s | |
| Sparse precision, a chain | 0.003 s | 0.01 s | 0.04 s |
| Kalman smoother | 0.002 s | 0.009 s | 0.03 s |

For a chain it doesn't matter which of the two you take. Both do the same walk, one with the precision and one with the covariance. For a few hundred readings all of them are fine, so take the one that is easiest to write.

INLA on the 1,080 cells, with 33 settings and all error bars, takes 5 s, and 10 s with `"sla"`. The first run compiles for some more seconds.

(gp-fast-sites-breaks)=
## When the assumptions break

**The largest mistake on this page isn't in the sites.** [A3](#gp-fast-sites-a3) says that all cells throw their own coins. But a storm front crosses half of Florida on the same day. On the wildest day of August there was lightning in 779 of 1,080 cells. So the neighbours of the pads didn't watch 31 *other* days, they watched the same 31 days.

How bad is it? We draw the 31 days again, with replacement, and always take the whole map of a day. Then we fit the map again, 400 times, and look at how much it moves. In August the true error bar is **two times** as wide as INLA says, and in January 2.7 times (the middle one of all cells). So at the pads it isn't 45 to 57 % but more like 37 to 64 %. INLA is almost exact, but it is the exact answer to a wrong question. This is the same trap as [the cloud over twenty places](#gp-vi-model), and the cure is the same: a map that stays plus weather for each day. The price is one more field for each day, and this is where a sparse form in space and a chain in time come together ([4.3](#gp-spacetime)).

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-fast-sites-a1), a fixed season | a wet decade, a better network | years that are off in the same direction | a slow third piece in the chain |
| [A2](#gp-fast-sites-a2), a smooth map | a coast, a mountain | the nearest cells win at the edge | an [edge in the mesh](#gp-spde-step-6), or the coast as an input |
| [A3](#gp-fast-sites-a3), independent coins | one storm over many cells | error bars that are 2 to 3 times too narrow | weather for each day, or draw the days again |
| a hole says nothing | the network fails *because* of storms | more thunder in the holes than you expect | model the hole too ([part III](#gp-part-3)) |
| the loop has settled | large size, long memory, full steps | `converged` is false, an absurd evidence | half steps |
| Laplace's evidence is fine | single yes or no | a size that runs away, or that is too small | EP's evidence, or counts of many days |

About the fourth row: we expected 28 thunder days in the holes and the airfield heard 34. With an uncertainty of about 4, this could be chance, but it goes in the direction that you would fear.

(gp-fast-sites-which)=
## Which one to use

| Your readings | Take | In pyrox |
|:--|:--|:--|
| a long record in time, yes or no | a chain with EP sites | `MarkovGPPrior(...).condition_nongauss(..., strategy=ExpectationPropagationMarkov(evidence="ep"))` |
| a long record of counts | a chain with Laplace sites, it is faster | the same with `LaplaceMarkovInference()` |
| a map with counts, or a network | INLA | `lgm.inla(model, data)` |
| many zeros, and you need the limits | INLA with skewed marginals | `lgm.inla(..., strategy="sla")` |
| a map with one yes or no per place | INLA, but check the settings with a few exact draws | [sampling it all at once](#gp-precision-step-13) |
| less than about 2,000, in any dimension | the dense form | `pyrox_gp` with any strategy of this chapter |
| inputs with more than two or three dimensions | [inducing points](#gp-ch10), with [VI](#gp-vi-which) | `ConjugateVI` |

(gp-fast-sites-chapter)=
## The whole chapter in one table

Six pages, and it was always the same two moves. Choose sites, do a regression. So if you have a new problem, ask these questions in this order:

| Question | Page | Our answer in one line |
|:--|:--|:--|
| 1. What does one reading say about $f$? | [11.1](#gp-zoo) | Write down the likelihood, and check it with the [breaks](#gp-fast-sites-breaks) first. A wrong one costs more than a wrong site |
| 2. How do I average something over a Gaussian? | [11.2](#gp-sites) | A Gauss-Hermite rule for one number, sigma points for a few |
| 3. Is the hill round, with counts that aren't tiny? | [11.3](#gp-laplace) | Laplace, the cheapest one. Don't use its evidence for yes or no |
| 4. Single yes or no, limits, intervals? | [11.4](#gp-ep) | EP. The best error bars and a good evidence, but watch if it settles |
| 5. Nobody can watch each fit, or there are too many readings for one pass? | [11.5](#gp-vi) | VI. Its score can't run away, and it takes mini-batches |
| 6. Is it a chain or a map? | **this page** | Keep the sites, and change the regression |

If you don't want to think about it: take EP for yes or no and Laplace for counts, half steps, the form that fits your inputs, and compare with a few exact draws on a small part. **Then hide whole pieces and see if you beat something simple.** On six pages a simple rival came close every time, and once in a while it won.

The older notebooks go further in some directions. [MCMC with INLA](../notebooks/lgm_mcmc_inla.ipynb) shows what to do if a parameter is outside of the Gaussian part. [Non-Gaussian inference in a Markov GP](../notebooks/ssm/markov_gp_nongauss.ipynb) has four ways to choose the sites next to each other for three likelihoods. And [wet and dry days](../notebooks/ssm/ssm_nongauss.ipynb) samples the settings with NUTS around the smoother.

(gp-fast-sites-reference)=
## Words and symbols

{term}`Site <Site>`, {term}`cavity <Cavity>`, {term}`projector <Projector>` and {term}`Kalman filter <Kalman filter>` have their entries on other pages. New here are:

:::{glossary}
Integrated nested Laplace approximation
: Laplace's method for the many hidden numbers, inside of a weighted sum over a few settings, with a prior that has a sparse precision.

Simplified Laplace
: A shift and a skewness for each marginal, from the third derivative of the log likelihood, after the Gaussian fit is done.

Particle filter
: Many random stories that walk through a record together. At each reading, those that fit badly are replaced by copies of those that fit well. It gives the evidence without a Gaussian.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | readings: days, or cells | — | — |
| $y_n$, $k_n$, $n_n$ | yes (1) or no (0), days with lightning, days watched | — | —, days, days |
| $f(t)$, $f(\vect{x})$, $f_n$ | the hidden value of a day, of a cell, of reading $n$ | $\mathbb{R}$ | — |
| $\sigma(f)$, $p_n$ | the logistic function, the chance at reading $n$ | $[0, 1]$ | — |
| $\beta_0$, $a_k$, $b_k$, $\omega$ | level and waves of the season, one turn a year | $\mathbb{R}$ | —, 1/day |
| $w$, $c$, $\mu$ | weather in the column, the map, its mean | functions, $\mathbb{R}$ | — |
| $\gvect{\mu}$, $\mat{K}$ | mean and covariance of the prior at the readings | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | — |
| $J$, $\mat{Q}$ | nodes of the grid, their prior precision | $\mathbb{R}^{J \times J}$, sparse | — |
| $\mat{A}$ | reads the nodes at the readings | $\mathbb{R}^{N \times J}$, sparse | — |
| $D$ | states of the chain | 7 | — |
| $\tilde{y}_n$, $\lambda_n$, $\gmat{\Lambda}$ | made-up reading and precision of a site, all precisions | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{N \times N}$ | — |
| $q$, $m_n$, $s_n^2$ | our Gaussian, its mean and variance at reading $n$ | — | — |
| $\rho$ | length of a step, 1 is a full one | $\mathbb{R}$ | — |
| $\gvect{\theta}$, $\gvect{\theta}_k$ | the settings (size and memory, or range and size), a point of the grid | $\mathbb{R}^{2}$ | days or km |
| $Z_k$, $w_k$ | evidence and weight of a point | $\mathbb{R}$ | — |
:::

The fits, the exact samplers, the checks and the drawing code are in GeoBench, in [`reports/gp-lightning-days/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-lightning-days).
