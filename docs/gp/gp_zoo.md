---
title: "11.1 · The zoo: classes, counts, limits, monotone, positive"
subtitle: "Gaussian processes · the likelihood isn't Gaussian"
short_title: "11.1 The zoo of likelihoods"
description: "781 water bottles from a red tide off Florida. The same bottle can be a count of cells, a value with a limit, one of five categories, or a yes or no. We write down the likelihood for each of them, and for bad readings, events, and functions that must not be negative or must not fall, and ask how much of the beach was in danger."
label: "gp-zoo"
date: "2026-12-26"
keywords: ["Gaussian processes", "likelihood", "classification", "counts", "censored data", "Student-t", "monotone functions", "red tide", "Karenia brevis", "pyrox"]
abbreviations:
  WOD: World Ocean Database
  CTD: conductivity, temperature, depth
---

+++ {"part": "abstract"}

Until now every reading was the field plus Gaussian noise. But many readings aren't like this. An alga is there or not. A lab counts cells. An instrument has a limit, and below it we only know "less than". A sensor is broken for a day. An oxygen value can't be negative. In all these cases the Gaussian process stays as it is, and we only replace one line, the likelihood of a single reading. On this page we collect these lines, one for each kind of reading, and we say where each of them comes from. The example is the red tide that killed fish along the coast of Florida in August 2018, with 781 water bottles that we can read in all of these ways.

+++

(gp-zoo-problem)=
## The problem

A GP regression has two parts: a prior for the field $f$, and a likelihood that says how a reading $y_n$ comes from the field at its place, $p(y_n \mid f_n)$. With Gaussian noise the two fit together so well that everything has a closed form. This is convenient, and so it is tempting to call every reading Gaussian. Then a map of a chance goes below zero, a count of zero cells becomes a precise value, and one broken sensor bends the whole map.

So this chapter keeps the prior and changes the likelihood. The price is that the posterior is no longer Gaussian, and the other pages of the chapter are about how to deal with that. **This page only asks the first question: which likelihood belongs to which kind of reading?**

### Running example: A red tide

*Karenia brevis* is an alga of the Gulf of Mexico with a poison that kills fish, and people on the beach start to cough. In 2018 it bloomed along the west coast of Florida for more than a year, and on 13 August the governor declared a state of emergency. From about 100,000 cells per litre, fish probably die.

Boats and volunteers take water bottles. In the lab, somebody puts 3 mL under a microscope and counts. NOAA collects these counts since 1953 in the Harmful Algal BloomS Observing System [@habsos]. We take all bottles from the upper metre of the sea in August 2018. Our question is: **on 13 August, how many km of the beach had at least 100,000 cells per litre?**

::::{figure}
:label: fig-gp-zoo-data

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the west coast of Florida with 781 water bottles. The dark orange ones with more than a million cells per litre are close to the beach between Naples and Tampa Bay, and empty bottles are north of it and in the bays. On the right the cells per litre of each bottle along the coast, from none to one hundred million on a logarithmic scale. At every place the bottles are spread over several powers of ten"
}
:::

The real bottles. On the right you see the difficulty: bottles from the same piece of coast are spread over many powers of ten, and a third of all bottles is empty.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Water bottles, 1 to 31 August 2018 | $N$ | 781 | — |
| without a single cell |  | 259 | — |
| with at least 100,000 cells per litre |  | 327 | — |
| Highest value |  | 90 million | cells/L |
| Water under the microscope | $V$ | 0.003 | L |
| One cell under the microscope is | $1 / V$ | 333 | cells/L |
| Bottles with a salinity |  | 348 | — |

:::{dropdown} Code: download the bottles

One file with 30 MB, without a login. Some bottles are in it twice, once with the salinity and once without.

```python
import csv
import io
import urllib.request

import numpy as np

URL = (
    "https://www.ncei.noaa.gov/data/oceans/archive/arc0069/0120767/8.8"
    "/data/0-data/habsos_20240430.csv"
)
text = urllib.request.urlopen(URL, timeout=600).read().decode()
bottles = {}
for r in csv.DictReader(io.StringIO(text)):
    if r["STATE_ID"] != "FL" or r["SAMPLE_DATE"][:7] != "2018/08":
        continue
    lat, lon = float(r["LATITUDE"]), float(r["LONGITUDE"])
    shallow = float(r["SAMPLE_DEPTH"] or 0.5) <= 1
    if 25 <= lat <= 28.9 and -84.5 <= lon <= -81 and shallow:
        when = r["SAMPLE_DATE"], r["SAMPLE_TIME"]
        name = lat, lon, *when, int(r["CELLCOUNT"])
        bottles[name] = r["SALINITY"] or bottles.get(name) or "nan"
lat, lon, date, _, cells = zip(*bottles)
day = np.array([int(d[-2:]) for d in date])
# (N,), cells per litre
cells = np.array(cells, float)
salinity = np.array(list(bottles.values()), float)
# (N,), cells in the 3 mL under the microscope: if there are any, at least one
VOLUME = 0.003
count = np.maximum(np.round(cells * VOLUME), cells > 0)
```
:::

(gp-zoo-idea)=
## The idea

**ELI5: the weather report by phone.** You want to know how warm it is in another town, so you call some people there. The first one has a thermometer and says 23.4 degrees. The second one says "warm". The third one only knows that the ice in his bucket has melted, so it is above zero. The fourth one has a thermometer too, but it lies in the sun. And the fifth one tells you how many people are at the lake.

All five talk about **the same temperature**. You wouldn't write down "warm" as 25.0 degrees, and you wouldn't throw it away either. For each caller you ask: if it really had 20 degrees, how likely is it that this person says this? And if it had 30? The answer to this question is the likelihood. It is a function of the temperature, and each caller has their own.

So we don't change the temperature to fit the callers. We write down how each caller talks. And here is one bottle, with four callers:

::::{figure}
:label: fig-gp-zoo-bottle

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "bottle",
  "alt": "Four curves over the cells per litre at a place, for a bottle with 100 cells under the microscope. The count without patches is a needle at 33,000. The count with patches is a wide hill from about 4,000 to 30 million. The category is an even wider hill, and the yes or no is a slope that falls above 100,000. A slider changes the number of cells"
}
:::

Computed in your browser. One bottle, and what it says about the cells per litre at its place, for four likelihoods. Take zero cells and look what is left.
::::

:::{prf:algorithm} From a reading to its likelihood
:label: gp-zoo-alg

**Input:** readings $\vect{y}$, and somebody who knows how they were made.

1. Ask how one reading is made if the field at its place is known. Write this as a story, with every step that adds chance.
2. Choose what $f$ is, so that it can be any real number. For something positive this is mostly the logarithm.
3. Write $p(y_n \mid f_n)$ from the story: [yes or no](#gp-zoo-step-1), [a count](#gp-zoo-step-2), [events](#gp-zoo-step-3), [a limit or a category](#gp-zoo-step-4), [classes](#gp-zoo-step-5), [bad readings](#gp-zoo-step-6), [a sign](#gp-zoo-step-7).
4. Ask for the scatter that the story forgot. Compare two readings from the same place.
5. Compute the posterior with one call, and bring the answer back to the scale of the reading.
6. Hide whole pieces, and compare the forecasts with what came ([below](#gp-zoo-test)).

**Output:** a map of $f$, and the chance of every possible reading at a new place.
:::

(gp-zoo-model)=
## The model

Bottle $n$ was taken at $\vect{x}_n$: km along the coast, km away from it, and the day in August.

:::{prf:assumption} The field
:label: gp-zoo-a1
:enumerator: A1

There is a smooth field $f \sim \mathcal{GP}(\mu, k)$ with a constant mean and a Matérn-3/2 kernel,

$$
k(\vect{x}, \vect{x}') = \sigma_f^2 \left( 1 + \sqrt{3} \, r \right) \exp \! \left( -\sqrt{3} \, r \right)
$$

$$
r^2 = \frac{\Delta_{\text{along}}^2}{\ell_1^2} + \frac{\Delta_{\text{away}}^2}{\ell_2^2} + \frac{\Delta_{\text{days}}^2}{\ell_3^2}
$$ (gp-zoo-eq-kernel)

For most likelihoods here, $f$ is the natural logarithm of the cells per litre.
:::

:::{aside}
**A1 breaks** where the water moves. A current carries the bloom along the coast within days, and this kernel doesn't know the current.
:::

:::{prf:assumption} One number per reading
:label: gp-zoo-a2
:enumerator: A2

A reading only depends on the field at its own place, and on nothing else:

$$
p(\vect{y} \mid f) = \prod_{n=1}^{N} p(y_n \mid f_n), \qquad f_n = f(\vect{x}_n)
$$ (gp-zoo-eq-likelihood)
:::

:::{aside}
**A2 breaks** if readings share something: one volunteer who always takes the bottle from the foam, or one lab that counts differently.
:::

:::{prf:assumption} We go to the place whatever we expect to find
:label: gp-zoo-a3
:enumerator: A3

The places and days say nothing about $f$.
:::

:::{aside}
**A3 breaks** here for sure. More bottles are taken where people see dead fish. So the share of full bottles is not the share of full sea.
:::

**The posterior, in one paragraph.** The prior is Gaussian and the product in [Eq. %s](#gp-zoo-eq-likelihood) is not, so $p(\vect{f} \mid \vect{y})$ has no closed form. On this page we use Laplace's approximation for everything: find the $\vect{f}$ with the highest posterior and put a Gaussian there with the right curvature. For this one only needs $\log p(y_n \mid f_n)$ and its two derivatives, so **a new likelihood is one function**. How this works, when it fails and what the alternatives are, is the subject of the pages [11.2 to 11.6](#gp-ch11). [Below](#gp-zoo-solved) we compare it with an exact sampler, and here it is good enough.

:::{dropdown} Code: the field, and one call for the posterior

The settings of each likelihood are the ones with the highest evidence, and we write them in as numbers.

```python
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pyrox_gp as pg
from jax.scipy.special import log_ndtr

jax.config.update("jax_enable_x64", True)


def flat(lat, lon):
    """Km along the coast and km away from it, around 27° N, 82.5° W."""
    a = np.radians(28)
    east = (np.asarray(lon) + 82.5) * 111.2 * np.cos(np.radians(27))
    north = (np.asarray(lat) - 27) * 111.2
    along = north * np.cos(a) - east * np.sin(a)
    return np.stack([along, east * np.cos(a) + north * np.sin(a)], 1)


# (N, 3): km, km, day of August
where = np.column_stack([flat(lat, lon), day])


def fit(likelihood, y, where, mean, size, reach):
    """The posterior of f. `reach`: km along, km away, days."""
    kernel = pg.Matern(init_variance=size**2, init_lengthscale=1.0, nu=1.5)
    prior = pg.GPPrior(
        kernel,
        jnp.asarray(where / np.array(reach)),
        mean_fn=lambda x: mean * jnp.ones(len(x)),
        jitter=1e-6 * size**2,
    )
    # today (pyrox-gp): Laplace, with a careful search for the mode
    rule = pg.QuasiNewtonInference(max_iter=2000)
    return prior.condition_nongauss(likelihood, jnp.asarray(y), strategy=rule)
```

`LaplaceInference()` finds the same mode with plain Newton steps. For the likelihoods with a long slope, its full steps can jump too far and end in `nan`. Here `LaplaceInference(damping=0.2, max_iter=300)` works for all of them. Always look at `.converged`.
:::

(gp-zoo-step-1)=
### Step 1: Yes or no

Uses [A2](#gp-zoo-a2).

Let $y_n = 1$ if bottle $n$ has at least 100,000 cells per litre, and 0 if not. The field can be any number, and a chance is between 0 and 1. So we need a function that squeezes the line into this interval. It is called the {term}`link <Link function>`. The two common ones look almost the same:

$$
p(y_n = 1 \mid f_n) = \frac{1}{1 + e^{-f_n}} \quad \text{(logit)}
$$ (gp-zoo-eq-link)

$$
p(y_n = 1 \mid f_n) = \Phi(f_n) \quad \text{(probit)}
$$

where $\Phi$ is the cumulative distribution of the standard normal.

**Where does this come from?** Not from nowhere. Let $c_n$ be the logarithm of the cells per litre in the bottle. It scatters around the field $g$ at its place, $c_n = g_n + \sigma \varepsilon_n$ with $\varepsilon_n \sim \mathcal{N}(0, 1)$, and $y_n = 1$ if $c_n$ is above a threshold $b$, here the logarithm of 100,000. Then

$$
p(y_n = 1 \mid g_n) = p\left( \varepsilon_n > \frac{b - g_n}{\sigma} \right) = \Phi \! \left( \frac{g_n - b}{\sigma} \right)
$$ (gp-zoo-eq-threshold)

So the probit is Gaussian noise plus a threshold, and the logit is the same with noise that has slightly longer tails.

Now look at the right side. The readings only know the combination $f = (g - b) / \sigma$. We can multiply the field, the threshold and the noise by ten, and no bottle will notice. **A yes or no has no unit.** It tells us how the chance changes from place to place, but we can't get back to cells per litre, and we can't ask the same map for 10,000 instead of 100,000.

:::{dropdown} Code: a map of a chance

```python
yes = cells >= 1e5
fish = fit(pg.BernoulliLikelihood(), yes, where, -8.33, 6.29, (52.1, 23.8, 47.6))
```
:::

(gp-zoo-step-2)=
### Step 2: Counts, and the scatter that the count doesn't know

Uses [A1](#gp-zoo-a1) and [A2](#gp-zoo-a2).

Now we take the number itself. If there are $e^{f}$ cells per litre and they swim independently of each other, then the count in the volume $V$ is a Poisson variable:

$$
p(y_n \mid f_n) = \frac{\mu_n^{y_n} e^{-\mu_n}}{y_n!}, \qquad \mu_n = V e^{f_n}
$$ (gp-zoo-eq-poisson)

The volume belongs in there. It is called the {term}`exposure <Exposure>`, and because of it $f$ has the unit that we want, whatever volume the lab takes. The case $y_n = 0$ is no problem at all: its chance is $e^{-\mu_n}$, high for an empty sea and low for a full one.

The Poisson variable has no setting for its noise. The variance is $\mu_n$, the same as the mean. **Numbers check.** 100 cells are $100 \pm 10$, so the count is good to 10 %. For 10,000 cells it is 1 % ✓.

**And this is wrong**, as the data show. There are 66 pairs of bottles with cells from the same day and less than 1 km apart. One of the two has typically 2.7 times as many as the other. This is a lot more than 10 %. The alga swims up to the light, and wind and waves collect it in patches and streaks. The count is precise, but it is a precise count of one patch.

What does the GP do if we tell it that the scatter is 1 %? It believes it, and so the field itself has to jump from bottle to bottle:

::::{figure}
:label: fig-gp-zoo-coast

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "coast",
  "alt": "The cells per litre along 215 kilometres of beach on 13 August. With the Poisson likelihood the curve jumps from bottle to bottle, and its error bars cover the entire chart, from one cell to more than one hundred million. With the negative binomial and with the censored likelihood the error bars are narrow, the curve stays near one million from Naples to Sarasota and falls to a few cells at the end past Clearwater, and the bottles scatter around it"
}
:::

Computed with the best settings of each likelihood. A slider moves through August.
::::

The Poisson likelihood doesn't allow bottles to scatter, so the field has to jump from one to the next. The evidence chooses a reach of 2 km along the coast, 3 km away from it and 3 days, and a few kilometres from a bottle this map knows nothing. We can repair it with one more line in the story. Let every bottle have its own patch, so its rate is $\mu_n \, u_n$, where $u_n$ is a random factor with the mean 1. For a gamma distribution with the variance $1 / \alpha$ we can do the integral over $u_n$, and the result is the {term}`negative binomial <Negative binomial>`:

$$
p(y_n \mid f_n) = \int p(y_n \mid \mu_n u) \, p(u) \, du = \frac{\Gamma(y_n + \alpha)}{\Gamma(\alpha) \, y_n!} \left( \frac{\alpha}{\alpha + \mu_n} \right)^{\alpha} \left( \frac{\mu_n}{\alpha + \mu_n} \right)^{y_n}
$$ (gp-zoo-eq-negbin)

$$
\mathbb{E}[y_n] = \mu_n, \qquad \mathrm{var}[y_n] = \mu_n + \frac{\mu_n^2}{\alpha}
$$ (gp-zoo-eq-scatter)

The first part of the variance is counting, the second part is patches. For large counts the second part wins, and the scatter is $1 / \sqrt{\alpha}$ times the mean, however long we count. Here the evidence finds $\alpha = 0.34$, so this is 170 % of the mean and not 1 %. The evidence is 7,552 nats higher than for Poisson, and the field reaches 50 km again.

:::{dropdown} Code: Poisson, and patches

`PoissonLikelihood()` has a volume of one. For our own volume we write the distribution ourselves. `DistLikelihood` takes any NumPyro distribution as a function of $f$ and its settings.

```python
def poisson(f, s, _):
    return dist.Poisson(s["volume"] * jnp.exp(f))


def negative_binomial(f, s, _):
    return dist.NegativeBinomial2(s["volume"] * jnp.exp(f), s["alpha"])


patchy = pg.DistLikelihood(negative_binomial, {"volume": VOLUME, "alpha": 0.342})
reach = (50.2, 19.5, 29.3)
counts = fit(patchy, count, where, 1.385, 7.36, reach)
counts.converged, counts.log_marginal_approx
```

The evidence is −4,769.1 nats. And the chance of a new bottle at Siesta Key on 13 August, on the scale of the reading:

```python
place = np.column_stack([flat([27.25], [-82.55]), [13.0]]) / np.array(reach)
m, v = counts.predict(jnp.asarray(place))
f = m + jnp.sqrt(v) * jax.random.normal(jax.random.key(0), (20_000, 1))
new = negative_binomial(f, patchy.theta, None).sample(jax.random.key(1))
chance = (new >= 1e5 * VOLUME).mean()
```
:::

(gp-zoo-step-3)=
### Step 3: Events on a line or a map

Uses [Eq. %s](#gp-zoo-eq-poisson).

Sometimes the reading is not a count but a list of events: the days on which storms were born, the places where a whale was seen, lightning, earthquakes. Then we don't want a map of the events but of their **rate**, for example storms per day. This model is called a {term}`log-Gaussian Cox process <Log-Gaussian Cox process>` [@diggle2013]. And we already have everything for it. Cut the line or the map into bins, and count the events in each. If the rate $e^{f}$ hardly changes inside of a bin, then the count is Poisson with

$$
\mu_n = e^{f_n} \, \lvert \text{bin}_n \rvert
$$ (gp-zoo-eq-bin)

where $\lvert \text{bin}_n \rvert$ is the length, area or watched time of bin $n$. So the exposure is back, as the size of the bin. Without it, $f$ is "storms per bin", and changes when we choose other bins. **Empty bins count too.** We looked there and nothing came, and this is why one can't do this with the events alone.

We take the 725 tropical storms of the Atlantic from 1971 to 2025 [@knapp2010], each with the first day on which it had winds of 34 knots. We put all years on top of each other:

::::{figure}
:label: fig-gp-zoo-storms

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "storms",
  "alt": "The number of storms that form per day of the year in a century, with bars for the bins and a smooth curve with a band. The curve is close to zero until May, rises to about 16 in early September and falls until December. With bins of a day the bars are ragged, with bins of a month there are twelve steps, and the curve is nearly the same for all four widths"
}
:::

Computed for bins of one day, five days, half a month and one month. The rate should not depend on our choice of the bins.
::::

The peak is on 7 September with 15.9 storms per day in a century (14.0 to 18.0). It is almost the same for bins of one day, of five days and of half a month (15.7). Only the bins of a month are too wide, because the rate changes inside of them, and the peak falls to 14.7. So take bins that are clearly shorter than the reach of the kernel. Smaller ones are not wrong. They only cost more.

One warning. The error bar believes that storms come independently, and they don't. Some years are active as a whole. The number per year has a mean of 13.2 and a variance of 25.9, and for Poisson the two would be the same. We are back at [Step 2](#gp-zoo-step-2), and an honest error bar of the peak would be about 1.4 times as wide.

:::{dropdown} Code: a rate from twelve numbers

```python
storms = jnp.array([4, 0, 0, 3, 17, 50, 68, 182, 238, 115, 41, 7])
middle = (jnp.arange(12) + 0.5)[:, None] * 365 / 12
# days in a bin, times 0.55 centuries
watched = 365 / 12 * 0.55
season = pg.Periodic(
    init_variance=2.206**2, init_lengthscale=1.147, init_period=365.0
)
prior = pg.GPPrior(season, middle, mean_fn=lambda x: 0.0 * x[:, 0] - 0.038)
rate = pg.DistLikelihood(poisson, {"volume": watched})
births = prior.condition_nongauss(rate, storms, strategy=pg.LaplaceInference())
m, v = births.predict(jnp.arange(365.0)[:, None])
# storms per day in a century
peak = jnp.exp(m).max()
```
:::

(gp-zoo-step-4)=
### Step 4: Limits and categories

Uses [Eq. %s](#gp-zoo-eq-threshold).

Often we don't get the count. We get a concentration, and for an empty bottle the table says "not detected" or "< 333". What shall we do with it? Leave it out, and all the empty places are gone from the map. Write a zero, and the logarithm explodes. Write a small number, and we invent a precise reading.

But we know how to write "less than" as a likelihood. The logarithm of the bottle scatters around the field with $\sigma$, and all we know is that it is below the limit $b$:

$$
p(y_n \mid f_n) = \begin{cases} \mathcal{N}(y_n \mid f_n, \sigma^2) & \text{if we have a value} \\[4pt] \Phi \! \left( \dfrac{b - f_n}{\sigma} \right) & \text{if we only know } y_n < b \end{cases}
$$ (gp-zoo-eq-censored)

This is called a {term}`censored <Censored reading>` reading. The second line is the probit of [Step 1](#gp-zoo-step-1) again, but **now with a unit**, because the readings with a value fix $\sigma$. It says little if the field is far below the limit, and pushes hard if the field is above it.

The same idea works for a category. The archive has five of them, with the edges at one cell in 3 mL, and at 10,000, 100,000 and a million cells per litre. A bottle in category $k$ is somewhere between two edges:

$$
p(y_n = k \mid f_n) = \Phi \! \left( \frac{b_{k+1} - f_n}{\sigma} \right) - \Phi \! \left( \frac{b_k - f_n}{\sigma} \right)
$$ (gp-zoo-eq-ordered)

with $b_0 = -\infty$ and $b_5 = \infty$. This is an {term}`ordered likelihood <Ordered likelihood>` [@chu2005]. If the edges are not known, for example for "good", "fair" and "poor", then they are settings too, and the unit is lost again.

**How much do we lose with a category?** We can compute this. The Fisher information says how sharply a reading can tell two values of $f$ apart. For the value itself it is $1 / \sigma^2$. For a reading that only has a few outcomes with the chances $P_k(f)$ it is

$$
I(f) = \sum_k \frac{P_k'(f)^2}{P_k(f)}
$$ (gp-zoo-eq-information)

Take a single threshold that is exactly at the field. Then both chances are $\frac{1}{2}$ and both slopes are $\pm 1 / (\sigma \sqrt{2 \pi})$, so $I = 4 / (2 \pi \sigma^2)$. **At its best, a yes or no keeps $2 / \pi = 64$ % of the information.** And the category?

::::{figure}
:label: fig-gp-zoo-keep

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "keep",
  "alt": "The share of the information that is left, against the cells per litre. The five categories keep about 90 percent between 1,000 and 300,000 cells per litre if bottles scatter by a factor of 14, and the yes or no has a peak of 64 percent at 100,000. If bottles scatter by a factor of 1.5, both curves have a narrow peak at each edge and nearly nothing between them"
}
:::

Computed in your browser. Make the scatter of a bottle smaller and see what happens to the category.
::::

For our bottles the evidence finds a scatter of $\sigma = 2.6$, a factor of 14. This is larger than the 2.7 from above, because it also has everything that changes within some km and that the smooth field doesn't follow. The categories are only a factor of 10 wide, so in the middle they keep 91 % of the information. **Because the bottles are so patchy, nobody needs to count to three digits.** With a better reading, the same categories would be a waste. If every bottle were good to a factor of 1.5, the category would say almost nothing except near an edge.

**The usual trick** is to write $\log(c + 1)$ and call it Gaussian. It is not as bad as we thought. In the [test below](#gp-zoo-test) it makes forecasts as good as the others. But it claims that an empty bottle is a reading of 1 cell per litre, although it only means "less than 333". And with another constant instead of 1, the empty bottles move and all settings change. The censored likelihood needs no constant.

:::{dropdown} Code: a limit, and a category

NumPyro has distributions for censored readings, but we want to mix values and limits. So we change one function of the normal distribution.

```python
LIMIT = float(np.log(1 / VOLUME))


class Limited(dist.Normal):
    """A normal reading. Everything below LIMIT only means "below it"."""

    def log_prob(self, value):
        below = log_ndtr((LIMIT - self.loc) / self.scale)
        return jnp.where(value < LIMIT, below, super().log_prob(value))


# the logarithm of the cells per litre, and any value below LIMIT for an empty bottle
seen = np.where(count > 0, np.log(np.maximum(cells, 1 / VOLUME)), 0.0)
limited = pg.DistLikelihood(lambda f, s, _: Limited(f, s["sigma"]), {"sigma": 2.637})
values = fit(limited, seen, where, -1.141, 8.03, (46.8, 21.5, 43.6))
```

A category is a row with a lower and an upper edge. We use ±50 for the open ends, because the second derivative of NumPyro's version is not finite for an infinite one, and we give it $-f$, because a cumulative distribution is most precise in its lower tail.

```python
edges = np.array([-50, LIMIT, *np.log([1e4, 1e5, 1e6]), 50])
kind = np.where(count > 0, 1 + np.searchsorted([1e4, 1e5, 1e6], cells, "right"), 0)
rows = np.stack([-edges[kind + 1], -edges[kind]], 1)
NO = jnp.array(False)


def between(f, s, _):
    return dist.IntervalCensoredDistribution(dist.Normal(-f, s["sigma"]), NO, NO)


ordered = pg.DistLikelihood(between, {"sigma": 3.151})
kinds = fit(ordered, rows, where, -2.404, 9.745, (45.1, 22.0, 49.0))
```
:::

(gp-zoo-step-5)=
### Step 5: Classes without an order

Changes the number of fields in [A2](#gp-zoo-a2).

Land cover, cloud types, species: here "class 3" is not more than "class 2". One field can't describe this, so each of the $C$ classes gets its own field $f_n^c$, and the class with the highest field is the most likely one. The {term}`softmax <Softmax>` makes chances out of them:

$$
p(y_n = c \mid \vect{f}_n) = \frac{\exp(f_n^c)}{\sum_{j=1}^{C} \exp(f_n^j)}
$$ (gp-zoo-eq-softmax)

If we add the same number to all $C$ fields, nothing changes. So again there is no unit, and for two classes only the difference $f^1 - f^2$ counts, which is the logit of [Step 1](#gp-zoo-step-1).

What happens if we use it for our five categories, which **do** have an order? It works. But it has to learn from the bottles that "high" is next to "medium" and far from "none". It needs 3,905 numbers instead of 781 and its evidence is 46 nats lower than the one of the ordered likelihood, on exactly the same readings. So use the softmax if there is no order, and only then.

The strategies in pyrox that find a posterior with one field per reading don't take a likelihood with several, so here we write the search for the mode ourselves:

:::{dropdown} Code: five fields, and their mode

```python
import optimistix as optx

reach_soft = np.array([46.5, 19.0, 44.3])
kernel = pg.Matern(init_variance=2.881**2, init_lengthscale=1.0, nu=1.5)
X = jnp.asarray(where / reach_soft)
# plus a constant for each class with a variance of 9
table = kernel(X, X) + 9.0 + 1e-5 * jnp.eye(len(X))
L = jnp.linalg.cholesky(table)
classes = pg.SoftmaxLikelihood(num_classes=5)


def loss(w, _):
    """Minus the log posterior of the whitened fields, f = L w, (N, 5)."""
    return 0.5 * (w**2).sum() - classes.log_prob(L @ w, jnp.asarray(kind))


rule = optx.LBFGS(rtol=1e-6, atol=1e-6)
mode = optx.minimise(loss, rule, jnp.zeros((len(X), 5)), max_steps=2000)
# the chance of each category at the bottles, (N, 5)
shares = jax.nn.softmax(L @ mode.value, 1)
```
:::

There is also a way around the search. @milios2018 replace each class by one Gaussian reading per field, with a known noise that is large where the class was **not** seen. With $\alpha_{nc} = \alpha_0 + 1$ for the class that was seen, and $\alpha_{nc} = \alpha_0$ for the others, field $c$ gets

$$
\sigma_{nc}^2 = \log\left(1 + \frac{1}{\alpha_{nc}}\right), \qquad
\tilde{y}_{nc} = \log \alpha_{nc} - \tfrac{1}{2} \sigma_{nc}^2
$$ (gp-zoo-eq-dirichlet)

Then all that we know about regression works for classes too: a grid, a chain in time, neighbours, a solver. Take it for such a prior, not for speed or for a better score:

:::{dropdown} Code: classes as readings, and what they cost

```python
import jax.random as jr

seen = jax.nn.one_hot(jnp.asarray(kind), 5)
# a class that was seen counts α₀ + 1, the others α₀
counts = 0.1 + seen
noise = jnp.log1p(1 / counts)
readings = jnp.log(counts) - noise / 2
offset = readings.mean(0)


def field(reading, noise_var):
    """The mean and the variance of one field at the bottles."""
    prior = pg.GPPrior(kernel, X, jitter=1e-5)
    return prior.condition(reading, noise_var).predict(X)


mean, var = jax.vmap(field, 1, 1)(readings - offset, noise)
draws = jr.normal(jr.key(0), (1000, *mean.shape))
# the chance of each category, averaged over the fields, (N, 5)
by_regression = jax.nn.softmax(offset + mean + jnp.sqrt(var) * draws, -1).mean(0)
```

We compared it on simulated maps, with whole blocks hidden. The score is the log of the chance given to the right class, averaged over the hidden pixels, so higher is better:

| Pixels, classes | Regression, $\alpha_0 = 0.1$ | SVGP, 200 points | Laplace |
|:--|--:|--:|--:|
| 2,000, two (5 maps) | −0.553, 4 s | −0.561, 9 s | −0.551, 13 s |
| 20,000, two (2 maps) | −0.539, 34 s | −0.536, 13 s | — |
| 2,000, three | −0.787 | −0.834 | — |

The small number $\alpha_0$ matters. It was best at 0.1 every time. With 0.01, 0.001 or 0.0001 the score falls to between −0.66 and −0.69, because the readings of a class that was not seen are pushed too far down.
:::

(gp-zoo-step-6)=
### Step 6: Bad readings

Changes the noise, not the field.

Some bottles also have a salinity. On 28 August, the bottle from a marina in Sarasota has a salinity of 8.0. This is brackish water. One week before, the same place had 31.2, and in all of August the sea around it has about 30. Its temperature that day, 38.2 °C, is marked as suspicious in the archive, but the salinity is marked as good. We think that something went wrong. But we can't check it.

With Gaussian noise the GP has to take it seriously. Let $r_n = y_n - f_n$ be the residual. What counts is the slope of the log likelihood, which is the force with which a reading pulls at the map:

$$
\frac{\partial}{\partial f_n} \log \mathcal{N}(y_n \mid f_n, \sigma^2) = \frac{r_n}{\sigma^2}
$$ (gp-zoo-eq-pull)

The further away it is, the more it pulls, without an end. The {term}`Student-t <Student-t noise>` distribution with $\nu$ degrees of freedom and the scale $\sigma$ has longer tails [@jylanki2011]. Up to a constant, its log density is

$$
\log p(y_n \mid f_n) = -\frac{\nu + 1}{2} \log \! \left( 1 + \frac{r_n^2}{\nu \sigma^2} \right)
$$

and so its slope is

$$
\frac{\partial}{\partial f_n} \log p(y_n \mid f_n) = \frac{(\nu + 1) \, r_n}{\nu \sigma^2 + r_n^2}
$$ (gp-zoo-eq-student)

For small $r_n$ this is nearly the Gaussian. But it has a peak at $r_n = \sqrt{\nu} \, \sigma$, and after this it **falls**, like $1 / r_n$. Such a reading is ignored more and more, the crazier it gets.

**Numbers check.** With the fitted $\sigma = 1.54$ and $\nu = 4$, the peak is at 3.1. For the bottle with 8.0 and a map at 29.8, $r = -21.8$ and the pull is $5 \times 21.8 / (9.5 + 475) = 0.22$. The Gaussian with its own $\sigma = 2.86$ pulls with $21.8 / 8.2 = 2.7$, twelve times as hard ✓.

::::{figure}
:label: fig-gp-zoo-pull

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "pull",
  "alt": "The salinity along 100 kilometres of coast around Sarasota with two maps and their bands. The odd reading of 8 pulls the map with Gaussian noise down to about 24 at its place, and the map with Student-t noise stays near 31. When the slider brings the odd reading back to 30, both maps are the same"
}
:::

Computed in your browser, only from the bottles near Sarasota at the end of August. Move the odd reading. The Student-t map follows it for a while and then lets go.
::::

In the fit with all 348 salinities, the map at the marina is 19.7 ± 1.8 with Gaussian noise and 29.8 ± 1.6 with Student-t noise. Without this bottle and a second odd one from the same day, they say 29.6 and 30.8. The evidence is 68 nats higher with Student-t. For hidden pieces of coast it is $0.30 \pm 0.13$ nats per bottle better. But its map is **not** closer to the hidden readings (4.6 for both). Student-t makes a better error bar here, and a better map only where a bad reading is near.

And it has a dark side. On 23 August, a bottle from the mouth of a river near Naples has a salinity of 0.31. This is not an error, it is a river. Student-t throws it away just the same. **It can't tell a bad reading from a surprising one.** So print the readings that it ignored, and look at them.

:::{dropdown} Code: a noise with long tails

```python
have = np.isfinite(salinity)
salt, places = salinity[have], where[have]
odd = (places[:, 2] == 28) & (salt == 8.0)

robust = pg.StudentTLikelihood(df=4.0, scale=1.545)
student = fit(robust, salt, places, 29.38, 8.348, (16.9, 14.6, 403.4))
gauss = pg.GaussianLikelihood(2.858**2)
usual = fit(gauss, salt, places, 28.90, 9.392, (16.05, 9.2, 403.4))

at = places[odd]
print(student.predict(jnp.asarray(at / np.array([16.9, 14.6, 403.4]))))
print(usual.predict(jnp.asarray(at / np.array([16.05, 9.2, 403.4]))))
```

The log posterior with Student-t noise can have several peaks, one for each decision which readings to ignore. If the answer matters, start from different places. For the settings the same is true: the evidence has several peaks too, and we took the best of three searches.
:::

(gp-zoo-step-7)=
### Step 7: A field that must not be negative, or must not fall

Changes how the reading sees the field.

Now the noise is Gaussian, but we know something about the field itself. Oxygen in the sea can't be negative. And the density of the water can't fall with depth, at least not for long, because light water would rise.

As data we take 69 stations of a cruise through the tropical and South Pacific in 2008, from the World Ocean Database [@boyer2018]. The {abbr}`CTD (conductivity, temperature, depth)` probe has a reading every metre or two. We show the GP only 11 depths, like an old cast with 11 bottles, and test it on the others.

**Positive.** There are two ways, and they have different noise. If the noise **multiplies**, for example "good to 10 %", then take logarithms, $\log y_n = f_n + \varepsilon_n$, and you are back at a normal GP. But the error of an oxygen sensor doesn't become smaller at low oxygen. If the noise **adds**, then only the field goes through a function that is never negative:

$$
y_n = G(f_n) + \varepsilon_n, \qquad G(f) = c \log \! \left( 1 + e^{f / c} \right)
$$ (gp-zoo-eq-warp)

This $G$ is called softplus. Far above zero it does nothing, $G(f) \approx f$, and it only bends near zero, over a width of $c$. We take $c = 20$ µmol/kg. A reading can still be slightly negative because of its noise, and this is fine. Only the field can't.

**It must not fall.** A line of a GP and its slope are Gaussian together, because a derivative is linear ([3.2](#gp-linear)). So we put additional rows into the table, for the slope $f'$ at $J = 40$ depths, and give each of them a likelihood that says "this is positive" [@riihimaki2010]:

$$
p(\text{rises at } z_j \mid f'_j) = \Phi \! \left( \frac{f'(z_j)}{\nu_s} \right)
$$ (gp-zoo-eq-rising)

This is the probit of [Step 1](#gp-zoo-step-1), used as a sign. The small number $\nu_s$ says how strict we are. Nobody measured these 40 "readings". They are what we know about the ocean, written as data.

::::{figure}
:label: fig-gp-zoo-cast

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "cast",
  "alt": "Profiles from the surface to 1,000 metres, on the left from a plain GP and on the right with the sign built in. For oxygen, the plain GP goes below zero under the oxycline near 200 metres, and with the softplus it bends and stays positive. For density, the plain GP overshoots below the thermocline and falls again, and with a rising slope it follows the real profile"
}
:::

Computed for 12 stations of each kind. The figure opens at the station where the plain GP is the most wrong about the sign. The GP sees the black dots and we test it on the dashed line.
::::

| Only 11 of 200 depths are seen | Plain GP | With the sign |
|:--|--:|--:|
| Oxygen, 24 stations with very low values: error | 8.9 | **8.2** µmol/kg |
| stations where the 95 % band goes below zero | 20 | **0** |
| stations that are closer with the sign |  | 21 |
| Density, 69 stations: error | 0.053 | **0.046** kg/m³ |
| stations where the best guess falls with depth | 31 | **0** |
| stations that are closer with the sign |  | 49 |

So the errors become only a bit smaller, 8 % for the oxygen and 12 % for the density. Between two readings the sign is weak knowledge. But **no profile is impossible any more**, and this is what you need if a model takes the profile and stops at negative oxygen or starts to mix at an unstable density.

:::{dropdown} Code: a warp for the oxygen

One station near 11° S, 11 depths, written in as numbers.

```python
from flowjax.bijections import Chain, Scale, SoftPlus

depth = np.array([5, 50, 100, 150, 200, 300, 400, 500, 600, 800, 1000.0])
oxygen = np.array(
    [219.9, 228.6, 211.5, 148.5, 8.1, 22.2, 14.0, 15.5, 17.8, 43.5, 69.3]
)
# the thermocline is thin and near the surface, so depth goes in as a logarithm
squeeze = lambda z: jnp.log(jnp.asarray(z) + 50.0)[:, None]
everywhere = squeeze(np.arange(5.0, 1001.0, 5.0))

# G(f) = 20 log(1 + exp(f / 20))
softplus = Chain([Scale(1 / 20.0), SoftPlus(), Scale(20.0)])
positive = pg.WarpedGaussianLikelihood(softplus, noise_var=jnp.array(1.0))
kernel = pg.Matern(init_variance=88.5**2, init_lengthscale=0.4595, nu=2.5)
prior = pg.GPPrior(
    kernel, squeeze(depth), mean_fn=lambda x: 0.0 * x[:, 0] + 108.1, jitter=1e-4
)
cast = prior.condition_nongauss(
    positive, jnp.asarray(oxygen), strategy=pg.QuasiNewtonInference(max_iter=5000)
)
m, v = cast.predict(everywhere)
# the mean of G(f), which is not G of the mean
guess, _ = pg.warped_predictive_moments(positive, m, v)
```

The best guess is never below 3.7 µmol/kg. With the plain GP it goes down to −12.
:::

:::{dropdown} Code: a density that rises

`DerivativeIndexed` is the kernel of a field and its slopes. The last column of a row says which: −1 is the value, 0 is the slope in the first input.

```python
density = jnp.array(
    [23.836, 24.054, 26.171, 26.317, 26.377, 26.499]
    + [26.755, 26.976, 27.121, 27.295, 27.4]
)
J = 40
signs = jnp.linspace(everywhere[0], everywhere[-1], J)
rows = jnp.concatenate(
    [
        jnp.hstack([squeeze(depth), -jnp.ones((11, 1))]),
        jnp.hstack([signs, jnp.zeros((J, 1))]),
    ]
)


class ValueOrSign(dist.Normal):
    """A normal reading, or only "f is positive"."""

    def __init__(self, f, noise, is_slope):
        self.is_slope = is_slope
        super().__init__(f, noise)

    def log_prob(self, value):
        sign = log_ndtr(self.loc / 0.01)
        return jnp.where(self.is_slope, sign, super().log_prob(value))


rising = pg.DistLikelihood(
    lambda f, s, data: ValueOrSign(f, s["noise"], data["X"][..., -1] == 0),
    {"noise": 0.005},
)
inner = pg.Matern(init_variance=1.193**2, init_lengthscale=0.9955, nu=2.5)
prior = pg.GPPrior(
    pg.DerivativeIndexed(inner),
    rows,
    # the mean belongs to the value, a slope has the mean zero
    mean_fn=lambda x: jnp.where(x[:, -1] < 0, 25.83, 0.0),
    jitter=1e-7,
)
# the second part of y is never used
y = jnp.concatenate([density, jnp.ones(J)])
stable = prior.condition_nongauss(
    rising, y, strategy=pg.LaplaceInference(damping=0.3, max_iter=500)
)
ask = jnp.hstack([everywhere, -jnp.ones((len(everywhere), 1))])
profile, _ = stable.predict(ask)
```
:::

(gp-zoo-solved)=
### Running example: How much of the beach?

Now we can answer the question from the beginning. We put a place on the beach every 5 km, from Naples to a bit north of Clearwater, together 220 km. For each place we ask if a bottle has an even chance of at least 100,000 cells per litre. This is a question about the whole beach and not about one place, so we need draws from the posterior and not only error bars. For each draw we count the km.

::::{figure}
:label: fig-gp-zoo-maps

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Two maps of the chance that a bottle has at least 100,000 cells per litre, with a slider for the day. The left one from the counts has a dark orange band along the coast from Naples to Tampa Bay. The right one from the categories has the same band. From the yes or no it is similar, any cell at all reaches much further, and Poisson has only small orange spots around some of the bottles"
}
:::

The chance for one bottle, on every third day. "Any cell at all" is another question, so it is another map.
::::

| What we read from a bottle | Km of beach, sampled exactly | Laplace |
|:--|--:|--:|
| the count, negative binomial | **125** (105 to 135) | 120 |
| the value with a limit, censored | 110 (90 to 130) | 110 |
| the category, ordered | 115 (90 to 130) | 110 |
| only yes or no | 120 (100 to 135) | 120 |

**About half of the beach**, from Naples to the mouth of Tampa Bay, and the four likelihoods agree. Even the yes or no gives the same answer, as long as we ask it the question that it was made for.

The first column is our judge. It takes the same settings and draws from the true posterior with {term}`elliptical slice sampling <Elliptical slice sampling>` [@murray2010elliptical], started at Laplace's Gaussian. Laplace is never more than 5 km off. For single places the chances differ by 0.005 to 0.02 on average, and by 0.14 in the worst case, for the negative binomial. [11.3](#gp-laplace-solved) shows why.

(gp-zoo-test)=
### Running example: Hide pieces of the coast

All fits above have seen all bottles. So now we cut the coast into pieces of 40 km and one week, which makes 48, hide a tenth of them at a time, fit the settings again, and predict the hidden bottles. All methods have to answer the same question: how likely is each of the five categories? The score is the logarithm of the chance that they gave to the category that came. The {term}`Brier score <Brier score>` is the mean squared error of the chance of 100,000 cells per litre, so smaller is better.

::::{figure}
:label: fig-gp-zoo-hidden

:::{anywidget} figures/zoo.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "On the left the score of nine methods on hidden pieces. The ordered category, the negative binomial, the logarithm of the count plus one, the censored likelihood and the softmax are close together near minus 1.2. The ten nearest bottles follow, then the nearest bottle and the base rate, and Poisson is far outside of the chart. On the right the chance that a method said against how often it came. Where Poisson says one hundred percent, it comes true less than half of the time"
}
:::

On the right, a good forecast lies on the dashed line. The lines on the left are one standard error of the difference to the censored likelihood.
::::

| Method | Nats per bottle | Brier score, 100,000 | Brier score, any cell |
|:--|--:|--:|--:|
| Ordered category | **−1.16** | **0.140** | 0.100 |
| Negative binomial | −1.18 | 0.148 | 0.107 |
| Gaussian on $\log(c + 1)$ | −1.18 | 0.150 | 0.103 |
| Censored | −1.19 | 0.143 | 0.103 |
| Softmax | −1.19 | 0.140 | 0.106 |
| Only yes or no | — | 0.140 | **0.099** |
| The ten nearest bottles, no GP | −1.26 | 0.156 | 0.119 |
| Always the same chances | −1.55 | 0.247 | 0.224 |
| Poisson | −6.87 | 0.310 | 0.243 |

We expected that the full count would win, because it knows the most. It doesn't. The first five are the same within their errors, and even the plain yes or no is as good at its own question. The bottles are so patchy that the digits of the count don't help. **The one thing that matters is to allow for this scatter.** Poisson doesn't, and it is worse than a forecast that always says the same. When it says 80 % or more (99 % on average), it comes true 47 % of the time.

The GP is better than the mean of the ten nearest bottles, but not by a lot. Hidden pieces are 40 km wide and the reach is about 50 km, so in the middle of a piece nobody knows much.

If all of them forecast equally well, why choose with care? Because of the questions that come later. From the count, the censored value and the ordered category you can ask for any threshold and for cells per litre. From the yes or no and the softmax you can't.

(gp-zoo-cost)=
## What it costs

| Likelihood | Fields | Rows in the table | One step to the mode |
|:--|--:|--:|:--|
| One field per reading | 1 | $N$ | $N^3$ |
| Softmax with $C$ classes | $C$ | $N$ for each class | $C N^3$ |
| Events in $B$ bins | 1 | $B$, however many events | $B^3$ |
| A sign on the slope at $J$ places | 1 | $N + J$ | $(N + J)^3$ |

The likelihood itself costs nothing, it is $N$ small functions. What costs is the table, and that we need it several times: 10 to 100 steps to the mode where Gaussian noise needs one. For 781 bottles one fit takes about a second on four cores, plus some seconds to compile. The search for the settings needs a fit for every try, and took one to three minutes for each likelihood. For more than some thousand readings, use the summaries of [chapter 10](#gp-ch10). They work with every likelihood on this page.

(gp-zoo-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-zoo-a1), a smooth field | a current moves the bloom | hidden weeks are worse than hidden places | a kernel that moves with the water |
| [A2](#gp-zoo-a2), the likelihood forgets a scatter | two readings from one place differ by more than the noise | the reach of the field shrinks to almost nothing, chances of 100 % that don't come true | negative binomial, or an own error for every reading |
| [A2](#gp-zoo-a2), independent readings | the bottles of one boat share an error | error bars of totals that are too small | an offset for each boat or lab |
| [A3](#gp-zoo-a3), places without a reason | people sample where fish die | a base rate that is too high | don't read the share of full bottles as a share of the sea. A model for where people go is outside of this page |
| a limit that is the same for all | the lab changes its volume | a step in the map on that day | one limit or exposure per reading |
| Student-t noise | many bad readings in the same place | the map follows them, or ignores all the good ones | look at them. No likelihood repairs this |
| a sign of the slope | the ocean really mixes | the readings and the sign fight, and the noise goes up | a larger $\nu_s$, or no sign there |

(gp-zoo-which)=
## Which one to use

| Your reading | Likelihood | In pyrox |
|:--|:--|:--|
| yes or no | [Step 1](#gp-zoo-step-1), logit | `BernoulliLikelihood()` |
| a count, and two from one place agree | [Step 2](#gp-zoo-step-2), Poisson | `PoissonLikelihood()`, or `DistLikelihood` with the exposure |
| a count, and they don't agree | [Step 2](#gp-zoo-step-2), negative binomial | `DistLikelihood` with `NegativeBinomial2` |
| a list of events | [Step 3](#gp-zoo-step-3), counts in small bins | the same, with the size of the bin |
| "less than", "at least" | [Step 4](#gp-zoo-step-4), censored | `DistLikelihood` with the cumulative distribution |
| categories with an order | [Step 4](#gp-zoo-step-4), ordered | `DistLikelihood` with `IntervalCensoredDistribution`, or `OrderedLogistic` if you don't know the edges |
| classes without an order | [Step 5](#gp-zoo-step-5), softmax | `SoftmaxLikelihood(num_classes)` |
| values, and some are nonsense | [Step 6](#gp-zoo-step-6), Student-t | `StudentTLikelihood(df, scale)` |
| a positive value, good to some percent | logarithm, and a normal GP | `GPPrior.condition` |
| a positive value, good to some units | [Step 7](#gp-zoo-step-7), a warp | `WarpedGaussianLikelihood(warp, noise_var)` |
| something that only rises | [Step 7](#gp-zoo-step-7), signs on the slope | `DerivativeIndexed` and `DistLikelihood` |
| a noise that changes from place to place | two fields, one for the noise | `HeteroscedasticGaussianLikelihood()` |

If you hesitate between two of them, simulate. Draw a field, draw readings from the likelihood, and plot them next to the real ones. A Poisson map with 100 cells per bottle never looks like the first figure on this page.

(gp-zoo-chapter)=
## The rest of the chapter

All the other pages take a likelihood from this one and ask how to get the posterior:

| Page | What it does |
|:--|:--|
| **11.1, this page** | which likelihood belongs to which reading |
| [11.2](#gp-sites) | replaces each reading by a Gaussian one, a site, so that we can do regression again |
| [11.3](#gp-laplace) | chooses the sites at the highest point of the posterior: Newton, Laplace and relatives |
| [11.4](#gp-ep) | chooses them so that the mean and the variance of each reading are right: expectation propagation |
| [11.5](#gp-vi) | chooses them so that a bound is as high as possible: variational inference |
| [11.6](#gp-fast-sites) | puts the sites into the fast forms, a sparse precision or a Kalman smoother |

Three ways to write such a model in pyrox are in [13.1](#gp-three-ways).

(gp-zoo-reference)=
## Words and symbols

:::{glossary}
Link function
: The function that takes the field, which can be any number, to the scale of the reading, for example to a chance between 0 and 1.

Exposure
: How much we looked at: the volume of a sample, the area of a cell, the length of a bin. An expected count is the rate times the exposure.

Negative binomial
: The distribution of a count whose rate changes at random from sample to sample. Its variance is larger than its mean.

Log-Gaussian Cox process
: Random events in time or space whose rate is the exponential of a Gaussian process.

Censored reading
: A reading of which we only know that it is below or above a limit, or between two of them.

Ordered likelihood
: A likelihood for categories that follow each other. Each one is an interval of the same hidden value.

Softmax
: The function that turns one number per class into chances that add up to one.

Student-t noise
: Noise with longer tails than a Gaussian, so that a few very wrong readings are not a surprise.

Brier score
: The mean squared difference between the chance that was said and what came, 1 or 0. Zero is perfect.

Elliptical slice sampling
: A sampler for a Gaussian prior with any likelihood. It has no settings and no approximation, only the error of a finite number of draws.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $C$, $B$, $J$ | readings, classes, bins, places with a sign | — | — |
| $y_n$, $\vect{y}$ | reading $n$, all readings | $\mathbb{R}$, $\mathbb{R}^{N}$ | — |
| $\vect{x}_n$ | place and time of a reading | $\mathbb{R}^{3}$ | km, km, days |
| $f_n$, $\vect{f}$ | the field at reading $n$, at all readings | $\mathbb{R}$, $\mathbb{R}^{N}$ | log cells/L, or none |
| $f_n^c$, $\vect{f}_n$ | the field of class $c$, of all classes | $\mathbb{R}$, $\mathbb{R}^{C}$ | — |
| $f'(z_j)$, $\nu_s$ | the slope at depth $z_j$, and how strict its sign is | $\mathbb{R}$ | kg/m³ per unit of log depth |
| $\Phi$ | cumulative distribution of the standard normal | — | — |
| $V$, $\lvert \text{bin}_n \rvert$ | the exposure: a volume, the size of a bin | $\mathbb{R}$ | L; days × centuries |
| $\mu_n$ | expected count | $\mathbb{R}$ | cells, storms |
| $u_n$, $\alpha$ | the patch of a bottle, and one over its variance | $\mathbb{R}$ | — |
| $c_n$, $g_n$, $c$ | log cells per litre of a bottle, its field, and the cells per litre | $\mathbb{R}$ | log cells/L; cells/L |
| $b$, $b_k$ | a limit, the edges of the categories | $\mathbb{R}$ | log cells/L |
| $\sigma$, $\nu$ | scale of the noise, degrees of freedom of Student-t | $\mathbb{R}$ | that of $y$; — |
| $r_n$ | residual $y_n - f_n$ | $\mathbb{R}$ | that of $y$ |
| $I(f)$, $P_k$ | Fisher information, chance of outcome $k$ | $\mathbb{R}$ | one over that of $f$, squared; — |
| $G$, $c$ in [Eq. %s](#gp-zoo-eq-warp) | the warp, and the width of its bend | — | µmol/kg |
| $\sigma_f$, $\ell_1$, $\ell_2$, $\ell_3$ | size and reaches of the field | $\mathbb{R}$ | that of $f$; km, km, days |
:::

The fits, the exact sampler, the hidden pieces and the drawing code are in GeoBench, in [`reports/gp-red-tide/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-red-tide).
