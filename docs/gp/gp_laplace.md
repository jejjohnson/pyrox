---
title: "11.3 · From Newton to Laplace, and its relatives"
subtitle: "Gaussian processes · the likelihood isn't Gaussian"
short_title: "11.3 Newton and Laplace"
description: "How many seabirds were on the shelf off New England in January 1984? We put a Gaussian on the highest point of the posterior. Newton's method climbs there, and each of its steps is a regression on sites. We look at why full steps run away, at the evidence that comes for free, at curvatures that turn negative, and at what the highest point misses."
label: "gp-laplace"
date: "2026-12-26"
keywords: ["Gaussian processes", "Laplace approximation", "Newton's method", "Gauss-Newton", "Fisher information", "L-BFGS", "posterior linearisation", "seabirds", "negative binomial", "pyrox"]
abbreviations:
  CSAP: Cetacean and Seabird Assessment Program
  ICOADS: International Comprehensive Ocean-Atmosphere Data Set
---

+++ {"part": "abstract"}

If the readings are counts, then the posterior of a GP is not a Gaussian any more. Laplace's method takes its highest point, looks at how the hill bends there, and puts a Gaussian on top. We need two things for this: a way to climb, and the curvature. Newton's method gives us both, and each of its steps is a plain regression on made-up readings, the sites of [11.2](#gp-sites). On this page we climb with counts of seabirds, and we see that the usual full steps run away. Then we compare the Gaussian on the summit with the exact answer, to see what it misses. The question is how many fulmars were on the shelf off New England in January 1984.

+++

(gp-laplace-problem)=
## The problem

In [11.1](#gp-zoo) we have chosen a likelihood, and in [11.2](#gp-sites) we have seen that a site can stand in for it. A site is a made-up plain reading $\tilde{y}_n$ with its own precision $\lambda_n$. (A tilde means "of a site" here.) If somebody gives us the sites, then the map is a regression. But nobody gives them to us. So how do we choose them?

The oldest answer is: at the highest point of the posterior. Let $\vect{f}$ be the field at all $N$ readings, with the prior $\mathcal{N}(\gvect{\mu}, \mat{K})$. The logarithm of the posterior is a hill in $N$ dimensions:

$$
\Psi(\vect{f}) = \sum_{n=1}^{N} \log p(y_n \mid f_n) - \tfrac{1}{2} (\vect{f} - \gvect{\mu})^\top \mat{K}^{-1} (\vect{f} - \gvect{\mu})
$$ (gp-laplace-eq-hill)

Its highest point is the **mode** $\hat{\vect{f}}$. If the hill were a parabola, then the posterior would be a Gaussian, and the mode would be its mean. So Laplace's method takes the parabola that fits best at the summit. This gives two questions. **How do we get to the summit? And what does the shape of the hill at its summit not tell us?**

### Running example: Fulmars in January

The northern fulmar is a grey seabird of the open ocean, about as large as a gull. In the 1980s, observers went along on research ships off New England, and wrote down every bird that they saw in a strip of 300 m next to the ship. They did this for 15 minutes, which is one **transect**, and then they started again. The counts of this program (CSAP) are in a public archive [@seabirds2013].

We take one cruise, from 10 to 26 January 1984. It has 358 transects between Long Island and Nova Scotia, and on 173 of them somebody saw a fulmar. **How many fulmars were there around the track of this ship, also where nobody looked?**

::::{figure}
:label: fig-gp-laplace-data

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the sea off New England with 358 dots along the track of a ship, from Long Island around Georges Bank into the Gulf of Maine. The more fulmars, the darker the dot. Most dots in the south are empty. On the right a histogram: 185 transects have no fulmar, and the numbers fall slowly up to 22. A slider shows single days"
}
:::

The real counts. Go through the days, and look how full and empty transects are next to each other.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Transects | $N$ | 358 | — |
| Without a fulmar |  | 185 | — |
| Fulmars seen, highest count |  | 845, 22 | birds |
| Sea watched per transect | $A_n$ | 0.7 to 1.7 | km² |
| Fulmars per km² watched |  | 1.88 | 1/km² |

Two things about these data. We left out nine transects where the ship lay still, because then nobody knows how much sea was watched. And the archive has one row for each sighting, so a transect without *any* bird of any kind is not in it. Of the 380 numbers of this cruise 13 are missing, and some of them could be empty transects. We come back to them [later](#gp-laplace-solved).

:::{dropdown} Code: download the counts, and the ships' thermometers

This reads 91 MB and 18 MB, without a login. It needs the package `netCDF4`. The second file is for [Step 4](#gp-laplace-step-4).

```python
import csv
import io
import urllib.request

import netCDF4
import numpy as np

NCEI = "https://www.ncei.noaa.gov/data"
BIRDS = (
    f"{NCEI}/oceans/archive/arc0070/0115356/1.1/data/0-data/"
    "seabird_data_archive_NODC_30Dec2013.csv"
)
WATER = (
    f"{NCEI}/international-comprehensive-ocean-atmosphere/v3/archive/netcdf/1980/"
    "ICOADS_R3.0.0_1984-01.nc"
)


def read(url):
    return urllib.request.urlopen(url, timeout=600).read()


def flat(lat, lon):
    """Km east and km north of 42° N, 69° W."""
    east = (np.asarray(lon) + 69) * 111.2 * np.cos(np.radians(42))
    return np.stack([east, (np.asarray(lat) - 42) * 111.2], -1)


# one row per sighting. 15 minutes at sea are one transect
transects = {}
for r in csv.DictReader(io.StringIO(read(BIRDS).decode("latin1"))):
    if r["transect"].startswith("CSAP-8401-") and float(r["transect_distance"] or 0):
        transects.setdefault(int(r["transect"].split("-")[2]), []).append(r)
seen, place, day, area = [], [], [], []
for number in sorted(transects):
    rows = transects[number]
    first = rows[0]
    fulmars = (r for r in rows if r["common_nm"] == "Northern Fulmar")
    seen.append(sum(int(r["observation_count"]) for r in fulmars))
    place.append([float(first[f"observation_{k}"]) for k in ("latitude", "longitude")])
    day.append(int(first["transect_start_date"][-2:]) - 10)
    # nautical miles, and a strip of 300 m
    area.append(float(first["transect_distance"]) * 1.852 * 0.3)
y, area = np.array(seen, float), np.array(area)
where = np.column_stack([flat(*np.array(place).T), day])

# the ships' thermometers of the same waters, January 1984
with netCDF4.Dataset("memory", memory=read(WATER)) as nc:
    names = "lat", "lon", "HR", "SST", "PT"
    lat, lon, hour, sst, kind = (
        np.ma.filled(nc[n][:].astype(float), np.nan) for n in names
    )
    lon = np.where(lon > 180, lon - 360, lon)
    keep = (lat > 39.5) & (lat < 44.6) & (lon > -73) & (lon < -65.5)
    keep &= np.isfinite(sst) & (kind == 5)  # 5 is a ship
    date = [int(b"".join(d)[-2:]) for d in np.ma.filled(nc["date"][keep])]
lat, lon, sst = lat[keep].round(2), lon[keep].round(2), sst[keep]
when = (np.array(date) + np.nan_to_num(hour[keep]) / 24).round(3) - 1
_, one = np.unique(np.column_stack([lat, lon, when]), axis=0, return_index=True)
one = np.sort(one)  # one report for each place and hour
sailed = np.column_stack([flat(lat, lon), when])[one]
sst = sst[one].round(2)
```
:::

(gp-laplace-idea)=
## The idea

**ELI5: up a hill in the fog.** You stand on the side of a hill and want to get to the top. But there is fog, and you can only feel the ground under your feet: how steep it is, and how much it bends. So you say "if this hill were a smooth round dome, then its top would be 80 metres that way", and you walk there. Now you feel the ground again and make a new guess. When you are close to the top, the hill really looks like a dome, and one or two guesses are enough.

But what if you start on a long straight slope? It is steep and it doesn't bend. So you guess that the top must be very, very far away, and you walk past it, down on the other side and into the next valley. The rule is simple. **After each walk, check that you are higher than before. If not, go back and walk only half as far.**

And when you are at the top, you look at the ground once more. If it bends strongly, then the hill is narrow and you know the answer well. If it is flat, then you don't. This is Laplace's error bar. But you only felt the ground at the top. If one side of the hill is steep and the other one is a long gentle ridge, then you have missed the ridge.

::::{figure}
:label: fig-gp-laplace-hill

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "hill",
  "alt": "A hill over the number of fulmars per square kilometre, for one transect. A dashed parabola touches it at an orange point, and an arrow shows the next step to the top of the parabola. With 12 fulmars and full steps the first step jumps from 0.2 to about 350 fulmars per square kilometre, far past the summit, and the next ones jump further and further. With steps that are halved when needed the point arrives after a few steps"
}
:::

Computed in your browser, for one transect of 1.25 km². Take the steps one by one, and then change the rule.
::::

:::{prf:algorithm} Laplace's method with halved steps
:label: gp-laplace-alg

**Input:** prior mean $\gvect{\mu}$ and covariance $\mat{K}$, readings $\vect{y}$, a likelihood.

1. The field is $\vect{f} = \gvect{\mu} + \mat{K} \vect{a}$. Start with the weights $\vect{a} = \vect{0}$.
2. For each reading take the slope $g_n$ and the precision $\lambda_n$ at $f_n$. This is its site ([Step 1](#gp-laplace-step-1)).
3. Do the regression on these sites. It gives new weights $\vect{a}^\text{new}$.
4. Go to $\vect{a} + \rho \, (\vect{a}^\text{new} - \vect{a})$ with $\rho = 1$. If $\Psi$ is lower there, halve $\rho$ and try again ([Step 2](#gp-laplace-step-2)).
5. Go back to 2 until $\vect{f}$ stands still.

**Output:** the mode $\hat{\vect{f}}$, the Gaussian of the last regression, and the evidence ([Step 3](#gp-laplace-step-3)).
:::

(gp-laplace-model)=
## The model

:::{prf:assumption} A smooth field of birds
:label: gp-laplace-a1
:enumerator: A1

$f$ is the logarithm of the number of fulmars per km². It is a Gaussian process with a constant mean of −1.48 and a Matérn-3/2 kernel in space and time, with a size of 2.48, a reach of 89 km and 9.1 days.
:::

:::{aside}
**A1 breaks** behind a trawler. Fulmars follow fishing ships by the hundreds, and no smooth field knows about that.
:::

:::{prf:assumption} Counts with patches
:label: gp-laplace-a2
:enumerator: A2

On average a transect sees $\mu_n = A_n e^{f_n}$ fulmars, where $A_n$ is the sea that it watched. The count scatters like a [negative binomial](#gp-zoo-eq-negbin):

$$
\log p(y_n \mid f_n) = y_n \log \mu_n - (y_n + \alpha) \log(\alpha + \mu_n) + \text{const}, \qquad \alpha = 2.66
$$ (gp-laplace-eq-counts)
:::

:::{aside}
**A2 breaks** if the observer counts one bird twice, or in fog, when nobody sees all of the strip.
:::

:::{prf:assumption} One summit, and round
:label: gp-laplace-a3
:enumerator: A3

The posterior has one highest point, and within some error bars around it $\Psi$ is close to a parabola.
:::

:::{aside}
**A3 breaks** where a reading only says "less than". Then one side of the hill is steep and the other one isn't.
:::

The settings in A1 and A2 are those with the highest Laplace evidence. [Step 3](#gp-laplace-step-3) shows how we got them.

(gp-laplace-step-1)=
### Step 1: One step of Newton is one regression

Uses [A1](#gp-laplace-a1) and [Eq. %s](#gp-laplace-eq-hill).

We stand at some $\vect{f}$. Let $g_n$ and $h_n$ be the first and the second derivative of $\log p(y_n \mid f_n)$. Newton's method replaces the hill by the parabola with the same slope and the same bend, and jumps to its top:

$$
\vect{f}^\text{new} = \vect{f} + \left( \mat{K}^{-1} + \gmat{\Lambda} \right)^{-1} \left( \vect{g} - \mat{K}^{-1} (\vect{f} - \gvect{\mu}) \right), \qquad \gmat{\Lambda} = \mathrm{diag}(-h_1, \ldots, -h_N)
$$ (gp-laplace-eq-newton)

The slope of the hill has two parts. The readings pull with $\vect{g}$, and the prior pulls back. The bend also has two parts, $\mat{K}^{-1}$ from the prior and $\gmat{\Lambda}$ from the readings.

Now we sort this in another way. The factor $p(y_n \mid f_n)$ only depends on one number, so its parabola is one in $f_n$ alone. And a parabola in the logarithm is a Gaussian. So each reading gets a site:

$$
\lambda_n = -h_n, \qquad \tilde{y}_n = f_n + \frac{g_n}{\lambda_n}
$$ (gp-laplace-eq-site)

If we put this into [the regression of 11.2](#gp-sites-eq-mean), we get exactly [Eq. %s](#gp-laplace-eq-newton). **So Newton's method is nothing else than regression, again and again, with new made-up readings each time.** This isn't only nice to know. It means that every fast form of a GP can do Laplace, because it only has to do its regression some more times.

For our counts, the two derivatives are

$$
g_n = \frac{\alpha \, (y_n - \mu_n)}{\alpha + \mu_n}, \qquad \lambda_n = \frac{(y_n + \alpha) \, \alpha \, \mu_n}{(\alpha + \mu_n)^2}
$$ (gp-laplace-eq-derivatives)

**Numbers check.** Take a transect with $A_n = 1.25$ km² and 12 fulmars, and start at the prior mean, $f = -1.48$. Then $\mu = 0.285$ birds, $g = 2.66 \cdot 11.7 / 2.95 = 10.6$ and $\lambda = 14.66 \cdot 2.66 \cdot 0.285 / 2.95^2 = 1.28$. The made-up reading is $-1.48 + 10.6 / 1.28 = 6.8$, which is 900 fulmars per km². But 12 birds on 1.25 km² are 9.6 per km² ✗. So the first site is off by a factor of about 90. Is this a mistake? No, it is what a parabola makes of a slope that is still very straight, and the next step has to look at this.

**Without the inverse of $\mat{K}$.** We never compute $\mat{K}^{-1}$. The regression gives us weights $\vect{a}$ with $\vect{f} = \gvect{\mu} + \mat{K} \vect{a}$, and so the second part of the hill is just $-\frac{1}{2} \vect{a}^\top (\vect{f} - \gvect{\mu})$. At the mode the slope is zero, so there $\vect{a} = \vect{g}$. The weight of a transect is its pull.

:::{dropdown} Code: the model, and one step

`DistLikelihood` gives each reading its own inputs, so we put the watched km² into a fourth column, and `ActiveDims` hides it from the kernel.

```python
import jax
import jax.numpy as jnp
import gaussx_infer as gi
import kernellib
import lineax as lx
import numpyro.distributions as dist
import pyrox_gp as pg

jax.config.update("jax_enable_x64", True)
MEAN, SIZE, REACH, ALPHA = -1.4777, 2.4753, np.array([88.78, 88.78, 9.094]), 2.6614


def counts(f, s, site):
    """`f` is the logarithm of the birds per km², and the last input is the km²."""
    return dist.NegativeBinomial2(site["X"][..., 3] * jnp.exp(f), s["alpha"])


def prior_at(where, mean, size, reach):
    """The prior at places (N, 3) with their km² (N,), if they have any."""
    kernel = pg.Matern(init_variance=size**2, init_lengthscale=1.0, nu=1.5)
    scaled = jnp.asarray(where) / jnp.append(reach, jnp.ones(where.shape[1] - 3))
    level = lambda x: mean * jnp.ones(len(x))
    kernel = kernellib.ActiveDims(kernel, (0, 1, 2))
    return pg.GPPrior(kernel, scaled, mean_fn=level, jitter=1e-4)


prior = prior_at(np.column_stack([where, area]), MEAN, SIZE, REACH)
birds = pg.DistLikelihood(counts, {"alpha": ALPHA})
y = jnp.asarray(y)
```

```python
N, level = len(y), MEAN * jnp.ones(len(y))
K = prior.kernel(prior.X, prior.X) + 1e-4 * jnp.eye(N)


def bird_slopes(f):
    """The slope g and the precision λ of each reading at f."""
    mu = jnp.asarray(area) * jnp.exp(f)
    share = ALPHA / (ALPHA + mu)
    return share * (y - mu), (y + ALPHA) * share * mu / (ALPHA + mu)


def regress(level, K, f, g, lam):
    """The regression on the sites that belong to f."""
    # today (gaussx): the information λ ỹ = g + λ f and the precision λ of each site
    information, precision = gi.newton_update(f, g, -lam)
    table = lx.MatrixLinearOperator(K, lx.positive_semidefinite_tag)
    return gi.site_posterior(level, table, information, precision)


first = regress(level, K, level, *bird_slopes(level))
# the same step by hand: (K⁻¹ + Λ)⁻¹ times the slope of the hill
g, lam = bird_slopes(level)
by_hand = level + jnp.linalg.solve(jnp.linalg.inv(K) + jnp.diag(lam), g)
assert abs(first.mean - by_hand).max() < 1e-6
```
:::

(gp-laplace-step-2)=
### Step 2: How long is a step?

Uses [A2](#gp-laplace-a2) and [Eq. %s](#gp-laplace-eq-newton).

What happens if we just repeat this? With all 358 transects, the largest move of the first step is 10. This is a factor of $e^{10} = 22{,}000$ in the number of birds. The next one is 84, then 1,080, and then the numbers overflow.

::::{figure}
:label: fig-gp-laplace-climb

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "climb",
  "alt": "On the left how far below the summit the climb is after each step, on a logarithmic scale. Full steps go up steeply out of the chart and end after three steps. Steps that are halved when needed arrive after eleven steps, half steps after 25, full steps with the mean curvature after 37 and a fifth of a step after 67. On the right the field at the 358 transects after a chosen number of steps, against the mode"
}
:::

Computed for all 358 transects. Take full steps, and go through the first three.
::::

**Why does this happen?** Textbooks say that Newton's method is safe if the likelihood is log-concave, which means that the hill has no dents. Ours is: $\lambda_n$ in [Eq. %s](#gp-laplace-eq-derivatives) is never negative. But this only says that there is *one* summit. It doesn't say that we get there. Look at a transect with $y = 0$ that landed at a much too high $f$. There $\mu$ is huge, and

$$
g \to -\alpha, \qquad \lambda \to \frac{\alpha^2}{\mu} \to 0, \qquad \frac{g}{\lambda} \to -\frac{\mu}{\alpha}
$$ (gp-laplace-eq-runaway)

The slope is still there, but the bend is gone. So the parabola has its top at a distance that grows with $\mu$, and $\mu$ is an exponential of where we are. Only the prior can stop such a step, and with a size of 2.48 it is weak. For yes or no the same happens, because the logit also becomes a straight line. For Poisson it doesn't on this side, because there the bend grows with $\mu$, so a step down from above has a length of about one.

There are three repairs:

1. **A fixed shorter step**, $\vect{f} + \rho \, (\vect{f}^\text{new} - \vect{f})$ with $\rho = 0.5$ or $0.2$. This is called damping. Close to the summit it is slow, because each step only removes a part of the distance. With $\rho = 0.5$ we need 25 steps and with $0.2$ we need 67. But which $\rho$ is small enough? We only know after we have tried.
2. **Halve it only when needed.** We compute $\Psi$ after the step, and as long as it isn't higher than before, we take half of the step. Newton's direction always goes uphill if all $\lambda_n$ are positive, so some length must work. Close to the summit full steps are fine again, and we need **11 steps** together. A trial is almost free. We know $\mat{K} \vect{a}$ and $\mat{K} \vect{a}^\text{new}$ already, and what is between them is a weighted mean, so a trial is one sum over $N$ readings and no new matrix.
3. **Another curvature.** If we average $\lambda_n$ over all counts that this $f$ could give, we get the [Fisher information](#gp-zoo-eq-information) $\alpha \mu / (\alpha + \mu)$. This one doesn't vanish for a high $f$. For this cruise full steps arrive with it, but they need 37 of them, because it is not the curvature of our hill.

**Is this a rare accident?** To find out we took all surveys of this program with at least 100 transects and birds on at least 40 of them. A survey is one kind of bird on one cruise. This gives 268 surveys from 92 cruises, with eight kinds of birds.

::::{figure}
:label: fig-gp-laplace-often

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "often",
  "alt": "Each dot is one of 268 surveys, with the size of its field to the right and alpha upwards. Blue dots are surveys where full steps never arrive. They are most of the surveys with a large field on the right, and nearly all with a very large alpha at the top. Buttons show other rules, and with halved steps no dot is blue"
}
:::

Computed at the best settings of each survey. Point at a dot to see its bird and its steps.
::::

| Rule | Never arrives, of 268 | Steps if it arrives, median |
|:--|--:|--:|
| full steps | 55 | 6 |
| half steps | 21 | 24 |
| a fifth of a step | 8 | 65 |
| full steps, mean curvature | 36 | 28 |
| **halved when needed** | **0** | **6**, at most 13 |

"Never" means not after 200 steps. Full steps fail in every fifth survey. This happens where the field is large, so where a bird is common in one place and absent in another, and this is exactly where one wants a map. It also happens in 19 of the 22 surveys with $\alpha > 50$, where the counts are nearly Poisson. There a high count at a low $f$ makes the first step jump so far up that $\mu$ is much larger than $\alpha$, and up there the bend is gone again.

We expected that some small fixed step would be safe. **No fixed step is safe, not even a fifth.** And the ones that are nearly safe are ten times slower. To look at the height costs almost nothing and always works.

:::{dropdown} Code: climb with halved steps, and the same with pyrox

```python
def climb(slopes, log_lik, level, K, halve=True, most=100):
    """The mode, its weights, and the steps it took."""
    height = lambda a, f: log_lik(f) - 0.5 * a @ (f - level)
    a, f = jnp.zeros(len(level)), level
    for k in range(most):
        # f = μ + K a, so a step in a is a step in f, and no K⁻¹ is needed
        step = regress(level, K, f, *slopes(f)).weights - a
        move, size = K @ step, 1.0
        if abs(move).max() < 1e-6:
            return a, f, k + 1
        # half the step until it climbs. A trial costs one sum over the readings
        while halve and not height(a + size * step, f + size * move) > height(a, f):
            size = size / 2
            if size < 1e-8:
                return a, f, k + 1
        a, f = a + size * step, f + size * move
    return a, f, most


def bird_log(f):
    return birds.log_prob(f, y, prior.X)


a, mode, steps = climb(bird_slopes, bird_log, level, K)
_, lost, _ = climb(bird_slopes, bird_log, level, K, halve=False)

# today (pyrox-gp): the same, with a fixed length of the steps
wild = prior.condition_nongauss(birds, y, strategy=pg.LaplaceInference())
rule = pg.LaplaceInference(damping=0.5, max_iter=100)
calm = prior.condition_nongauss(birds, y, strategy=rule)
assert not wild.converged and calm.converged
assert abs(calm.q_mean - mode).max() < 1e-4
```

`LaplaceInference()` takes full steps, at most 20 of them. For these counts it returns `nan`, and `converged` is false. With `damping=0.5` it finds our mode. So set the damping for counts with patches and for yes or no, and always look at `converged`. Halved steps are not in pyrox yet, but there is [an issue for them](https://github.com/jejjohnson/pyrox/issues/731). Until then, the function `climb` from above is short.
:::

(gp-laplace-step-3)=
### Step 3: The evidence, for free

Uses [A3](#gp-laplace-a3) and [Eq. %s](#gp-laplace-eq-newton).

At the summit the parabola has the height $\Psi(\hat{\vect{f}})$ and the bend $\mat{K}^{-1} + \gmat{\Lambda}$. So the approximate posterior is

$$
q(\vect{f}) = \mathcal{N}(\hat{\vect{f}}, \mat{S}), \qquad \mat{S} = \left( \mat{K}^{-1} + \gmat{\Lambda} \right)^{-1}
$$ (gp-laplace-eq-gaussian)

and this is the Gaussian of the last regression, we already have it. The evidence $p(\vect{y})$ is the volume under $e^{\Psi}$, and the volume under a Gaussian hill is known. If we put in everything, three parts are left:

$$
\log p(\vect{y}) \approx \underbrace{\sum_n \log p(y_n \mid \hat{f}_n)}_{\text{fit of the counts}} \; \underbrace{- \, \tfrac{1}{2} \, \hat{\vect{a}}^\top (\hat{\vect{f}} - \gvect{\mu})}_{\text{price of leaving the mean}} \; \underbrace{- \, \tfrac{1}{2} \log \lvert \mat{I} + \mat{K} \gmat{\Lambda} \rvert}_{\text{width of the hill}}
$$ (gp-laplace-eq-evidence)

The third part compares the width of the hill with the width of the prior. If the readings say nothing, then $\gmat{\Lambda} = \mat{0}$ and it is zero.

::::{figure}
:label: fig-gp-laplace-settings

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "Four curves over the size of the field, all measured from the best setting. The fit of the counts rises with the size, the width of the hill falls, and their sum, the evidence, has a flat top near 2.5. Black dots are the exact evidence and lie almost on the sum, a bit above it for large fields. Buttons show the same for the reach and for the patchiness"
}
:::

Computed, with one setting changed and the others fixed. The dots are the exact evidence.
::::

A larger field fits the counts better, but the volume of the hill gets small compared with the prior. The sum has its top in between. **How good is it?** We computed the exact evidence with draws at seven sizes. Laplace is 0.1 nats too low for a size of 1, 0.4 at the best size and 1.3 for a size of 5.6. (The draws are good to 0.06.) So it is a bit unfair to large fields, but its top is at almost the same place, and one nat is small compared with the 20 nats that a wrong size costs.

**The slope of the evidence.** To search five settings we want the derivative of [Eq. %s](#gp-laplace-eq-evidence). Here one has to be careful, because $\hat{\vect{f}}$ moves if a setting $\theta$ changes:

$$
\frac{d}{d\theta} \log p(\vect{y}) = \frac{\partial}{\partial \theta} \Big|_{\hat{\vect{f}} \text{ fixed}} + \sum_n \frac{\partial \log p(\vect{y})}{\partial \hat{f}_n} \, \frac{d \hat{f}_n}{d\theta}
$$ (gp-laplace-eq-slope)

The first two parts of the evidence together are $\Psi(\hat{\vect{f}})$, and at the summit the slope of $\Psi$ is zero. So these two don't notice a small move. But the third part does, because $\lambda_n$ depends on $\hat{f}_n$. With Gaussian noise it doesn't, and this is why one easily forgets it. We tried this at settings a bit away from the best ones. For the logarithm of the size the slope is −1.6 nats, and without this part it would be −5.5. For the reach it is −2.5, and it would be −0.4. A search with such a wrong slope stops at the wrong settings.

We don't have to differentiate the whole climb for this. At the summit, one more step of Newton doesn't move the point. So we can stop the derivative at $\hat{\vect{f}}$, take one last step with the settings $\theta$, and the derivative of this one step is $d\hat{\vect{f}} / d\theta$.

:::{dropdown} Code: the evidence and its slope

pyrox does this last step for us, so we can put the fit into a function and call `jax.grad`.

```python
at = np.column_stack([where, area])


@jax.jit
def evidence(p):
    """Laplace's log p(y). p: mean, and the logarithms of size, km, days and α."""
    s, km, days, alpha = jnp.exp(p[1:])
    here = prior_at(at, p[0], s, jnp.array([km, km, days]))
    seen = pg.DistLikelihood(counts, {"alpha": alpha})
    rule = pg.LaplaceInference(damping=0.5, max_iter=100)
    return here.condition_nongauss(seen, y, strategy=rule).log_marginal_approx


p = jnp.array([MEAN, *np.log([SIZE, REACH[0], REACH[2], ALPHA])])
shorter = p.at[2].add(jnp.log(0.5))
slope = jax.jit(jax.grad(evidence))(shorter)
```

The slopes are 0.3, −14.7, 16.7, −0.6 and 4.4 nats per unit. With half of the reach, the evidence wants a longer one again.
:::

(gp-laplace-step-4)=
### Step 4: When the curvature is negative

Uses [Eq. %s](#gp-laplace-eq-site).

For counts, $\lambda_n$ is never negative. For which readings is it? For those that can be *wrong*. We don't have such readings in our counts, so we take a second record from the same waters and the same month: 372 sea temperatures that ships reported by radio (ICOADS) [@freeman2017]. The sea had about 4 to 8 °C, and there are reports of 77.8 °C and of −7.7 °C. These are typing errors or bad thermometers. The [Student-t likelihood](#gp-zoo-step-6) can ignore them. With $r_n = y_n - f_n$, $\nu = 4$ and a scale of $\sigma = 1.56$ °C we get

$$
g_n = \frac{(\nu + 1) \, r_n}{\nu \sigma^2 + r_n^2}, \qquad \lambda_n = \frac{(\nu + 1)(\nu \sigma^2 - r_n^2)}{(\nu \sigma^2 + r_n^2)^2}
$$ (gp-laplace-eq-student)

This is negative as soon as $\lvert r_n \rvert > \sqrt{\nu} \, \sigma = 3.1$ °C. The far side of the bell curve bends upwards, so a parabola there has a lowest point and no highest one. This happens for 37 of the 372 ships.

::::{figure}
:label: fig-gp-laplace-curve

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "curve",
  "alt": "The precision of a site against the reading minus the map, for Student-t noise. The true curvature is highest at zero, crosses zero at 3.1 degrees and stays a bit below it. Gauss-Newton has the same shape but is always positive, and Fisher is a flat line. Small marks at the bottom are the 372 ships, and most of them are within three degrees"
}
:::

Computed in your browser. Move the ship away from the map, and look at where its site goes.
::::

What do we do with a negative $\lambda_n$? There are three choices, and they only change the *way*, not the summit. The slope $g_n$ stays the same in all of them, and the summit is where the slope is zero.

- **Cut it off** at a tiny positive number. `LaplaceInference` does this. Then the reading pulls, but nothing holds it back.
- **Fisher**: the mean of $\lambda_n$ over all readings that this $f$ could give, here $\frac{\nu + 1}{(\nu + 3) \sigma^2}$, the same for all ships.
- **Gauss-Newton**: Student-t noise is a function of a square, $\log p = -\frac{\nu + 1}{2} \log(1 + r_n^2 / \nu \sigma^2)$. We keep the bend of the square and forget the bend of the logarithm around it. This gives

$$
\lambda_n = \frac{\nu + 1}{\nu \sigma^2 + r_n^2}, \qquad \tilde{y}_n = f_n + \frac{g_n}{\lambda_n} = y_n
$$ (gp-laplace-eq-gauss-newton)

Look at the made-up reading. It is the reading itself! Only its error bar grows with its distance from the map. So a step of Gauss-Newton is a normal regression in which each ship has a weight, and a ship that is far off gets a small one. In statistics this is called iteratively reweighted least squares.

| Curvature | Full steps | Half steps | Halved when needed |
|:--|--:|--:|--:|
| true, cut off at zero | never arrives | 26 | **11** |
| Gauss-Newton | 22 | 48 | 25 |
| Fisher | 24 | 48 | 27 |

Steps to the summit. With the true curvature and full steps the map still moves by up to 130 °C after 300 steps. Gauss-Newton and Fisher never needed a shorter step. (The last column is a bit stricter about when it has arrived, so it takes some more steps there.)

**At the summit the choice does matter**, because there the curvature becomes the error bar. We have drawn from the exact posterior for these settings:

| Curvature at the summit | Error bar, exact is 1 | Smallest and largest | Evidence |
|:--|--:|:--|--:|
| true, also if negative | **0.99** | 0.95 to 1.03 | −868.2 |
| true, cut off at zero | 0.98 | 0.93 to 1.01 | −868.7 |
| Gauss-Newton | 0.90 | 0.76 to 0.97 | −874.6 |
| Fisher | 1.00 | 0.71 to 1.16 | −867.8 |

**So climb with Gauss-Newton, and then take the true curvature.** With Gauss-Newton the outliers look as if they would tell us something. Fisher is only right on average. A negative precision is no problem for [Eq. %s](#gp-laplace-eq-gaussian), as long as $\mat{K}^{-1} + \gmat{\Lambda}$ as a whole is positive, and at a summit it is. Only the trick with the root of $\lambda_n$, which most programs use, doesn't work any more.

One more warning. A Student-t posterior *can* have several summits [@jylanki2011]. Here we started from 60 random maps and always arrived at the same one. If you have few readings that contradict each other, try this too.

**Was it worth it?** The fit has not seen the 168 temperatures that were measured with better instruments from research ships, and the four moored buoys. With Student-t noise the map is 1.39 °C off from the casts, and 1.90 °C with Gaussian noise. At the buoys these are 1.13 and 1.90 °C, on the mean of the month. The Gaussian needs a field with a size of 5.1 °C and a reach of 14 km to follow the 77.8 °C.

:::{dropdown} Code: Gauss-Newton for the ships

```python
sea = prior_at(sailed, 7.332, 2.027, np.array([151.0, 151.0, 50.0]))
sst, NU, SIGMA = jnp.asarray(sst), 4.0, 1.555
water = pg.StudentTLikelihood(df=NU, scale=SIGMA)


def true_slopes(f):
    r = sst - f
    under = NU * SIGMA**2 + r**2
    lam = (NU + 1) * (NU * SIGMA**2 - r**2) / under**2
    return (NU + 1) * r / under, lam


def gauss_slopes(f):
    r = sst - f
    under = NU * SIGMA**2 + r**2
    return (NU + 1) * r / under, (NU + 1) / under


K_sea = sea.kernel(sea.X, sea.X) + 1e-4 * jnp.eye(len(sst))
flat_sea = 7.332 * jnp.ones(len(sst))
water_log = lambda f: water.log_prob(f, sst, sea.X)
_, top, steps_gauss = climb(gauss_slopes, water_log, flat_sea, K_sea, halve=False)
_, other, steps_true = climb(true_slopes, water_log, flat_sea, K_sea)
assert abs(top - other).max() < 1e-4
negative = (true_slopes(top)[1] < 0).sum()  # 37

# today (pyrox-gp): the true curvature, cut off at zero, with half steps
rule = pg.LaplaceInference(damping=0.5, max_iter=100)
laplace = sea.condition_nongauss(water, sst, strategy=rule)
```

In pyrox, `GaussNewtonInference` still takes the true curvature today, only cut off at a higher value, so it is not the method of this step. For these ships it also needs `damping=0.5`.
:::

(gp-laplace-step-5)=
### Step 5: When one table per step is too much

Each step of Newton factorises a new $N \times N$ matrix, because $\gmat{\Lambda}$ has changed. Can we climb without it? We only need the slope of the hill to go up. L-BFGS is such a method. It looks at how the slope changed in its last ten or so steps, and makes a rough guess of the curvature from this. It never sees $\gmat{\Lambda}$.

But the hill is very long and narrow. The prior allows a change of the whole map by several units, and a jump between two transects next to each other by almost nothing. So we first make the prior round. With $\mat{K} = \mat{L} \mat{L}^\top$ we write

$$
\vect{f} = \gvect{\mu} + \mat{L} \vect{v}, \qquad \Psi = \sum_n \log p(y_n \mid f_n) - \tfrac{1}{2} \vect{v}^\top \vect{v}
$$ (gp-laplace-eq-white)

This is the same [whitening](#gp-whitened) as in chapter 10. We need one factorisation in the beginning, and then two products with $\mat{L}$ per step.

How do they compare? We added more cruises to get up to 4,000 transects:

| Transects | Newton, halved steps | L-BFGS, round coordinates | L-BFGS on $\vect{f}$ directly |
|:--|--:|--:|--:|
| 250 | 12 steps, 0.01 s | 80 slopes, 0.005 s | 1,657 slopes |
| 1,000 | 12 steps, 0.12 s | 90 slopes, 0.09 s | not after 3,000 |
| 4,000 | 11 steps, 3.5 s | 92 slopes, 0.7 s | — |

Work until no transect is further than 0.001 from the mode for L-BFGS, on four cores. The number of steps hardly grows with $N$, for both of them. L-BFGS needs eight times as many steps, but a step is a product and not a factorisation. So it is five times faster for 4,000 transects, and for a few hundred it makes no difference. **Without the round coordinates it is useless.**

L-BFGS knows the summit, but not its width. So at the end we still need the regression of one Newton step for $\mat{S}$ and for the evidence.

:::{dropdown} Code: L-BFGS

```python
quick = pg.QuasiNewtonInference(max_iter=2000)
quasi = prior.condition_nongauss(birds, y, strategy=quick)
assert quasi.converged and abs(quasi.q_mean - mode).max() < 1e-4
```

It takes 125 steps. After the default of `max_iter=50` it is 0.0004 away from the mode here, but it says that it has not converged.
:::

:::{dropdown} More than some ten thousand readings: neighbours

With the sparse precision of [Vecchia's neighbours](#gp-vecchia) the matrix of a Newton step is sparse too. We compared it on simulated maps with 20,000 readings, where some blocks were hidden, with [SVGP](#gp-svgp) and with the variational neighbours of @wu2022. The score is the average log density of the hidden readings, on two maps, so higher is better:

| Readings, reach of the field | Laplace on neighbours | SVGP | Variational neighbours |
|:--|--:|--:|--:|
| counts, short | −1.397, −1.488 | −1.456, −1.523 | −1.704, −1.828 |
| yes or no, short | −0.541, −0.549 | −0.561, −0.563 | −0.625, −0.626 |

For a long reach the first two are equal. The variational neighbours found a reach that was 4 to 20 times too short. So part of this may be a search that didn't end, but they were also poor with the true settings. The 90 % bars for the average of a block hold 82 to 95 % for Laplace, and 67 to 92 % for SVGP.

pyrox doesn't have this combination yet: `condition_nongauss` needs a dense prior.
:::

(gp-laplace-step-6)=
### Step 6: Average the curvature instead of taking it at the top

Uses [A3](#gp-laplace-a3).

Laplace knows the hill at one point only. Take a transect without a fulmar. More than ten per km² is very unlikely, so this side is steep. But 0.1, 0.01 or 0.001 per km² are all the same to it, they all say "you will see nothing". So the other side is a long gentle ridge. The summit is at the steep end, but a lot of the volume is under the ridge.

::::{figure}
:label: fig-gp-laplace-one

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "one",
  "alt": "The exact posterior of one transect without a fulmar is a hump with a long tail to the left. Laplace's Gaussian sits on its highest point, too far to the right. The Gaussian of posterior linearisation has its middle close to the mean of the exact one, but it is too narrow. For a transect with several fulmars all three curves are nearly the same"
}
:::

Computed in your browser. Raise the count from 0 to 5, or make the prior narrower, and look at when Laplace becomes good.
::::

The repair is to ask the likelihood not at one point, but everywhere where $f_n$ could be, and to take the mean:

$$
\lambda_n = -\mathbb{E}[h_n(f_n)], \qquad \tilde{y}_n = m_n^c + \frac{\mathbb{E}[g_n(f_n)]}{\lambda_n}, \qquad f_n \sim \mathcal{N}(m_n^c, v_n^c)
$$ (gp-laplace-eq-average)

The Gaussian in here is what all *other* readings say about $f_n$. It is called the {term}`cavity <Cavity>`, and we get it by taking the old site out again: $1 / v_n^c = 1 / S_{nn} - \lambda_n$. This is **posterior linearisation** [@garciafernandez2015]. The idea is that of [11.2](#gp-sites-step-5). There we averaged the instrument, and here we average the slope and the bend of the likelihood itself, as pyrox does. The averages are [Gauss-Hermite sums](#gp-sites-step-3) in one dimension, so they cost nothing.

Compare it with [Eq. %s](#gp-laplace-eq-site). It is the same formula, and only the point $f_n$ became a cloud. If the cloud is narrow, then we are back at Laplace. This is also the general picture. **All relatives do the same regression on sites, and they differ in where they look at the slope and the bend** [@wilkinson2023].

**The price.** There is no hill any more that we climb. So we can't check whether a step was good, and one takes half steps and hopes. For our cruise it settles after 41 rounds, and it is much closer to the truth than Laplace, as we will see below.

But with the other surveys we had a bad surprise. In 44 of the 268 it was more than 3 away from the exact mean at some transect, which is a factor of 20, or it gave no number at all. For example, 86 gulls on one transect gave a density of 24,000 gulls per km². Laplace says 66. Here the cavity was so wide that most of it lies where the likelihood is a straight line. Then the mean bend is almost zero, the mean slope isn't, and $\tilde{y}_n$ is far away. Smaller steps don't help, they end in the same place, and `converged` is true. (There is [an issue](https://github.com/jejjohnson/pyrox/issues/732) for it.) **So always fit Laplace too, and compare.** If the two maps differ by more than about one error bar somewhere, look at this place.

:::{dropdown} Code: posterior linearisation

```python
rule = pg.PosteriorLinearization(max_iter=200)
averaged = prior.condition_nongauss(birds, y, strategy=rule)
shift = (mode - averaged.q_mean).mean()  # 0.17, Laplace is too high
```
:::

(gp-laplace-solved)=
### Running example: How many fulmars?

Now we look at how far these Gaussians are from the truth. The exact answer comes from 16,000 draws with {term}`elliptical slice sampling <Elliptical slice sampling>` [@murray2010elliptical], for the same settings. (Four chains, and they agree.) This is possible because 358 transects are few.

::::{figure}
:label: fig-gp-laplace-gap

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "On the left, how much too high Laplace is at each transect, against the density of fulmars. Where there are many, it is right. For transects without a fulmar it is up to 0.7 too high. On the right the chance of seeing no fulmar, exact and by Laplace. The dots lie close to the diagonal, a bit below it where the chance is high. With posterior linearisation all dots lie on the lines"
}
:::

Each dot is one transect. Change the method, and look at the scale on the left.
::::

| | $f$ too high, no fulmar | with fulmars | worst | Error bar, exact is 1 | Chance of no fulmar, off by | worst |
|:--|--:|--:|--:|--:|--:|--:|
| Laplace | 0.31 | 0.01 | 0.65 | 0.98 | 0.015 | 0.046 |
| Posterior linearisation | −0.005 | 0.002 | 0.04 | 0.97 | 0.001 | 0.006 |
| Expectation propagation, [11.4](#gp-ep) | −0.002 | 0.001 | 0.02 | 0.98 | 0.001 | 0.004 |

**What Laplace misses is a shift, not a width.** Its error bars are fine. But at transects without a fulmar the summit is too high by 0.31 on average, which is 36 % more birds. In [11.1](#gp-zoo-test) we have seen that Laplace can be off for single chances, and this is why. Where fulmars were seen it is right, because there the likelihood is round.

Now the question. We put cells of 10 × 10 km on all water within 15 km of the track, and add up the fulmars of 18 January, the middle of the cruise. These are 564 cells, or 56,500 km².

::::{figure}
:label: fig-gp-laplace-map

:::{anywidget} figures/laplace.mjs
:css: figures/start.css

{
  "figure": "map",
  "alt": "On the left a map of fulmars per square kilometre in patches around the track. There are few near the coast and Long Island, and up to nine per square kilometre on the northern edge of Georges Bank and in the Gulf of Maine. On the right the probability of the total number, exact, with Laplace and with posterior linearisation. The three curves are nearly the same"
}
:::

Computed at the settings from above.
::::

| | Fulmars within 15 km of the track | 95 % |
|:--|--:|:--|
| Exact | **149,000** | 67,000 to 510,000 |
| Laplace | 152,000 | 69,000 to 520,000 |
| Posterior linearisation | 147,000 | 67,000 to 500,000 |
| Only the mode, without an error bar | 84,000 | — |
| Laplace, missing transects are empty | 148,000 | 67,000 to 477,000 |

**About 150,000 fulmars, and it could be half as many or three times as many.** Three things to learn from this:

- **The shift of Laplace doesn't matter here.** It is large only where there are almost no birds, and 36 % more of almost nothing is still almost nothing. If your question is a total, take Laplace. If it is "will I see one at this empty place?", then take a better one.
- **Never put the mode itself into a formula.** The number of birds is $e^f$, and the mean of $e^f$ is higher than $e$ to the mean. If we only use the summit of the map, we get 84,000 birds instead of 150,000.
- **The missing transects are no problem.** We put the 13 missing numbers back in as transects without a fulmar and fitted again, and the total stays the same.

One caveat: this is the number that the observers *would have counted*. Birds that sat on the water far from the ship, or that came because of the ship, are not in this model.

(gp-laplace-test)=
### Running example: Hide whole days

So far we asked how close we are to the exact posterior of our model. But is the model any good? We hide whole days, a fifth of each cruise at a time, fit the settings again, and predict the counts of the hidden days. We do this for all 268 surveys, which gives 43,928 hidden transects. The score is the logarithm of the chance that a method gave to the count that came, so higher is better. The {term}`Brier score <Brier score>` is for "at least one bird", and here lower is better.

| Method | Nats per transect | Against Laplace | Brier score, any bird |
|:--|--:|--:|--:|
| **Laplace** | **−1.88** | 0 | **0.220** |
| Posterior linearisation, in 251 surveys | −1.87 | −0.006 ± 0.003 | 0.221 |
| the same, in the other 17 | fails | — | — |
| Only the mode, without an error bar | −4.96 | −3.1 ± 0.7 | 0.228 |
| One density for the whole cruise, no map | −2.04 | −0.16 ± 0.02 | 0.233 |
| The ten nearest transects, no GP | −2.12 | −0.25 ± 0.03 | 0.246 |

- **Laplace and posterior linearisation are the same here.** The repair of [Step 6](#gp-laplace-step-6) is real, but it is much smaller than what we don't know about a day that nobody has seen. In 9 surveys posterior linearisation gave no number at all, and in 8 it was worse by more than one nat per transect.
- **The error bar matters a lot.** The mode has almost the same Brier score, but its counts are far too sure.
- **The gain of the map is small.** A ship moves on every day, so a hidden day is mostly a place far away from all others. There the map falls back to the mean, and one density for all isn't much worse. The ten nearest transects are even worse than that, because they are from another place and another day.

(gp-laplace-cost)=
## What it costs

| Step | Work | 500 transects | 4,000 transects |
|:--|:--|--:|--:|
| The table $\mat{K}$ | $N^2$, once per setting | 9 ms | 0.5 s |
| One step of Newton | $N^3 / 3$ | 3 ms | 0.3 s |
| One trial of a shorter step | $N$ | 0.05 ms | 0.07 ms |
| The whole climb | 11 steps | 34 ms | 3.5 s |

So Laplace costs about ten times a normal GP regression, and posterior linearisation with its 41 rounds four times as much again. The search for the settings repeats the climb for every try. The exact draws took 336,000 steps, but each one is only a product, $N^2$. For more readings, any fast form from [11.2](#gp-sites-step-2) can do the regression, or one uses the summaries of [chapter 10](#gp-ch10).

(gp-laplace-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-laplace-a1), a smooth field | flocks behind a ship | single transects with ten times as many birds as their neighbours | a smaller $\alpha$ takes care of a few of them |
| [A2](#gp-laplace-a2), the exposure is known | fog, or empty transects that are missing | too many birds on average | ask for the visibility, put the missing ones back in |
| [A3](#gp-laplace-a3), a round summit | zeros, limits, few readings and a wide prior | a mode that is above the mean | [posterior linearisation](#gp-laplace-step-6), or [11.4](#gp-ep) |
| [A3](#gp-laplace-a3), one summit | outliers that agree with each other | another start gives another map | several starts, and take the highest evidence |
| steps go uphill | a large field, counts or yes and no | `nan`, or `converged` is false | [halve the steps](#gp-laplace-step-2) |
| the bend at the top says how wide the hill is | the settings are uncertain too | error bars that are too small | [average over the settings](#gp-unknowns) |

(gp-laplace-which)=
## Which one to use

| Your problem | Take | In pyrox |
|:--|:--|:--|
| counts or yes and no, up to some thousand | [Newton with halved steps](#gp-laplace-step-2) | the code above, or `LaplaceInference(damping=0.5, max_iter=100)` |
| the same, but it still gives `nan` | shorter steps | `LaplaceInference(damping=0.2, max_iter=300)` |
| outliers | [Gauss-Newton to climb, the true curvature at the top](#gp-laplace-step-4) | the code above, or `LaplaceInference(damping=0.5, max_iter=100)` |
| only the mode, for many readings | [L-BFGS](#gp-laplace-step-5) | `QuasiNewtonInference(max_iter=2000)` |
| many zeros, and you need single places | [posterior linearisation](#gp-laplace-step-6), and compare it with Laplace | `PosteriorLinearization(max_iter=200)` |
| the settings | [Laplace's evidence and its slope](#gp-laplace-step-3) | `jax.grad` through the fit |

Start with Laplace. It is the only one here that has a hill, so it is the only one where you *know* that you have arrived.

(gp-laplace-chapter)=
## The rest of the chapter

| Page | Where it looks at the likelihood |
|:--|:--|
| [11.1](#gp-zoo) | nowhere yet, it chooses the likelihood |
| [11.2](#gp-sites) | a straight line on average, for one round |
| **11.3, this page** | slope and bend at the summit, or their mean over the cavity |
| [11.4](#gp-ep) | the mean and the variance of the cavity times the likelihood |
| [11.5](#gp-vi) | the mean slope and bend over the posterior itself, so that a bound is as high as possible |
| [11.6](#gp-fast-sites) | any of these, with a fast regression |

The strategies can be swapped for one another: each has the same `fit(prior, likelihood, y)`, so you can try the next one without changing your model.

(gp-laplace-reference)=
## Words and symbols

{term}`Site <Site>`, {term}`cavity <Cavity>`, {term}`negative binomial <Negative binomial>`, {term}`exposure <Exposure>` and {term}`Student-t noise <Student-t noise>` have their entries on other pages. New here are:

:::{glossary}
Mode
: The highest point of a distribution. For a Gaussian it is also the mean. For a hill with a long tail on one side it isn't.

Laplace's method
: Replace a distribution by the Gaussian that has its highest point and its curvature there. It also gives the evidence.

Damping
: Take only a part of each step. The place where the steps end stays the same, only the way changes.

Gauss-Newton
: Newton's method with a curvature that leaves out the part that can become negative. Each step is a weighted least squares problem.

Posterior linearisation
: Sites from the mean slope and the mean bend of the likelihood, taken over what the other readings say, and repeated until nothing changes.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | readings | — | — |
| $y_n$, $\vect{y}$ | count or temperature $n$, all of them | $\mathbb{R}$, $\mathbb{R}^{N}$ | birds, °C |
| $f_n$, $\vect{f}$ | the field at reading $n$: logarithm of birds per km², or °C | $\mathbb{R}$, $\mathbb{R}^{N}$ | —, °C |
| $\gvect{\mu}$, $\mat{K}$ | mean and covariance of the prior at the readings | $\mathbb{R}^{N}$, $\mathbb{R}^{N \times N}$ | that of $f$ |
| $A_n$, $\mu_n$ | sea watched, expected count $A_n e^{f_n}$ | $\mathbb{R}$ | km², birds |
| $\alpha$ | how even the counts are, small means patchy | $\mathbb{R}$ | — |
| $\nu$, $\sigma$, $r_n$ | tail and scale of the Student-t noise, reading minus map | $\mathbb{R}$ | —, °C, °C |
| $\Psi$ | the hill, logarithm of likelihood times prior | $\mathbb{R}^{N} \to \mathbb{R}$ | nats |
| $g_n$, $h_n$ | first and second derivative of $\log p(y_n \mid f_n)$ | $\mathbb{R}$ | 1/unit of $f$, its square |
| $\tilde{y}_n$, $\lambda_n$, $\gmat{\Lambda}$ | made-up reading and precision of a site, all precisions | $\mathbb{R}$, $\mathbb{R}$, $\mathbb{R}^{N \times N}$ | as $f$, $1/f^2$ |
| $\vect{a}$ | weights, $\vect{f} = \gvect{\mu} + \mat{K} \vect{a}$ | $\mathbb{R}^{N}$ | — |
| $\hat{\vect{f}}$, $\hat{\vect{a}}$ | the mode and its weights | $\mathbb{R}^{N}$ | as $f$ |
| $\rho$ | length of a step, 1 is a full one | $\mathbb{R}$ | — |
| $q(\vect{f})$, $\mat{S}$ | the Gaussian posterior and its covariance | —, $\mathbb{R}^{N \times N}$ | — |
| $m_n^c$, $v_n^c$ | mean and variance of the cavity | $\mathbb{R}$ | as $f$, $f^2$ |
| $\mat{L}$, $\vect{v}$ | a root of $\mat{K}$, and the field in round coordinates | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | — |
| $\theta$ | any of the settings | $\mathbb{R}$ | — |
:::

The fits, the exact sampler, the checks and the drawing code are in GeoBench, in [`reports/gp-winter-birds/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-winter-birds).
