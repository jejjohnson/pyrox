---
title: "13.1 · Three ways to write one model"
subtitle: "Gaussian processes · the hyperparameters"
short_title: "13.1 Three ways to write it"
description: "How much does the Mediterranean cool down when the wind blows, and how fast? Ships and drifting buoys measured the same water in the summer of 2012, one with a noise of 1.6 °C and one with a noise of 0.1 °C. We put priors on the settings of a Gaussian process and sample them with NUTS. The function can be integrated out, sampled as it is, or made from white noise. The answer is always the same, but the price is not: which way is cheap depends on the thermometer."
label: "gp-three-ways"
date: "2026-12-27"
keywords: ["Gaussian processes", "hyperparameters", "priors", "prior predictive", "centred", "non-centred", "marginal likelihood", "funnel", "NUTS", "NumPyro", "ICOADS", "drifters", "sea surface temperature", "Mediterranean", "pyrox"]
abbreviations:
  GP: Gaussian process
  NUTS: No-U-Turn sampler
  ICOADS: International Comprehensive Ocean-Atmosphere Data Set
---

+++ {"part": "abstract"}

A Gaussian process has a few settings: how much the sea changes, how fast, and how noisy the thermometer is. Until now we mostly took the best value of each and went on as if we knew them. In this chapter they are unknown. We give them priors and let a sampler find all the values that fit. This page is about how to write that down, because there are three ways: integrate the function out, sample it together with the settings, or make it from white noise. We try all three on the same water in the Mediterranean, once measured by ships and once by drifting buoys. All of them find the same settings. But for the buoys the third way is 140 times more expensive than the first one, and for the ships it is the second one that struggles.

+++

(gp-three-ways-problem)=
## The problem

A Gaussian process (GP) needs three numbers before it can do anything: the size of the changes, their width in time or space, and the noise of the readings. We call them the settings, $\gvect{\theta}$. The usual recipe takes the values with the highest [evidence](#gp-unknowns-eq-score) and forgets that they were estimated. With thousands of readings this is fine. With forty it isn't: a sea that changes by 1.2 °C may fit nearly as well as one that changes by 3 °C.

The cure is simple to say. Put a prior on $\gvect{\theta}$, draw many settings that fit the readings, make a map with each, and [average the maps](#gp-unknowns-step-7). To draw them we use NUTS, a sampler that walks through the space of all unknowns and follows the slope of their probability [@hoffman2014]. But what are "all unknowns"? Only the three settings? Or also the temperature on each day? **Both are the same model. Why should it matter how we write it?**

### Running example: The same water, two thermometers

In summer the sea between Barcelona and Corsica is warm and calm, with 25 to 27 °C at the surface. Then a cold wind comes down the Rhône valley, the Mistral, it stirs the water, and in a few days the surface is some degrees colder. How much, and how fast? This matters for the weather, since the heat of this water feeds the heavy rains of autumn.

ICOADS collects what ships and buoys report [@freeman2017]. In August and the first half of September 2012 we find both of them in the same box.

::::{figure}
:label: fig-gp-three-ways-data

:::{anywidget} figures/three_ways.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the sea between Barcelona, Marseille, Corsica and Menorca, with a box and the places of the reports. On the right the temperature from 1 August to 15 September 2012. The daily means of the drifters go smoothly from 25 up to 27.6 and down to 21 degrees. One ship a day gives values that jump by up to 6 degrees from one day to the next"
}
:::

The real data. Switch between the two thermometers.
::::

| | Ships | Drifters |
|:--|--:|--:|
| Reports in the box | 512 | 2,524 |
| We use | the one closest to noon | the mean of the day |
| Readings $N$ | 44 | 46 |
| Change from one reading to the next (the middle one) | 1.8 °C | 0.2 °C |

A ship reads the water that cools its engine, some metres deep and in a warm machine room. It may also be 200 km from the ship of yesterday. A drifter has its thermometer just under the surface and does nothing else. **So we have the same sea and nearly the same number of readings, but one record is bad and the other one is good.** This is all we need for this page.

:::{dropdown} Code: the two records

No login is needed. It reads two files of about 70 MB. The archive has some reports twice, and we keep each one once.

```python
import tempfile
import urllib.request

import netCDF4
import numpy as np

ICOADS = "https://www.ncei.noaa.gov/data/international-comprehensive-ocean-atmosphere/v3/archive/netcdf/2010/ICOADS_R3.0.0_2012-{:02d}.nc"
SHIP, DRIFTER = 5, 7  # platform types


def month(number, first):
    """Day (1.5 is noon of 1 August), °C and platform type between 40 and 42° N, 3 and 6° E."""
    with tempfile.NamedTemporaryFile(suffix=".nc") as file:
        file.write(urllib.request.urlopen(ICOADS.format(number), timeout=900).read())
        file.flush()
        with netCDF4.Dataset(file.name) as nc:
            get = lambda name: np.ma.filled(nc[name][:].astype(float), np.nan)
            lat, lon, hour, water, kind = map(get, ("lat", "lon", "HR", "SST", "PT"))
            keep = (lat >= 40) & (lat < 42) & (lon >= 3) & (lon < 6) & np.isfinite(water + hour)
            date = np.ma.filled(nc["date"][keep])
    day = np.array([int(b"".join(d).decode()[-2:]) for d in date]) + first + hour[keep] / 24
    rows = np.column_stack([day, lat[keep], lon[keep], water[keep], kind[keep]])
    return np.unique(rows.round(3), axis=0)[:, [0, 3, 4]]  # each report once


day, water, kind = np.concatenate([month(8, 0), month(9, 31)]).T
drifters, ships = [], []
for d in range(1, 47):
    today = np.floor(day) == d
    drifters.append((d + 0.5, water[today & (kind == DRIFTER)].mean()))
    here = np.flatnonzero(today & (kind == SHIP))
    if len(here):  # the ship closest to noon
        one = here[np.argmin(abs(day[here] - d - 0.5))]
        ships.append((day[one], water[one]))
drifters, ships = np.array(drifters), np.array(ships)
```
:::

(gp-three-ways-idea)=
## The idea

**ELI5: the volume knob and the song.** You hear a song through a wall, and you want to know how loud it was played. You can think about the song and the volume at the same time. But if you guess "very quiet", then every note has to be quiet too, and you can't change your mind about the volume without changing all notes. So write the notes on paper *without* the volume, and keep the knob apart. Now you can turn it freely, as long as you don't hear well. If you hear every note clearly, it turns around: you know how loud each note was, and when you turn the knob, you have to rewrite the whole paper so that the sound stays the same.

And if you only want the volume? Then don't write down any notes. Average over all songs.

**The model never changes. We only choose what the sampler holds in its hands**, and it should be something that can move without dragging everything else along.

:::{prf:algorithm} Sample the settings of a GP
:label: gp-three-ways-alg

**Input:** readings $\vect{y}$, a kernel, a noise model.

1. Write a prior for each setting, in its own unit. Draw some functions from it and look at them ([Step 1](#gp-three-ways-step-1)).
2. Is the noise Gaussian? Integrate $\vect{f}$ out and give the sampler only $\gvect{\theta}$ ([Step 2](#gp-three-ways-step-2)).
3. If not, sample $\vect{f}$ too:
   - with weak readings, make it from white noise, $\vect{f} = \vect{m} + \mat{L}_{\gvect{\theta}} \vect{u}$ ([Step 4](#gp-three-ways-step-4));
   - with strong readings, sample $\vect{f}$ itself ([Step 3](#gp-three-ways-step-3)).
4. Run NUTS, at least four chains. Look at $\hat{R}$, the independent draws and the divergences ([Step 5](#gp-three-ways-step-5)).
5. Make one map per draw and average them.

**Output:** draws of the settings, and a map that knows that they are uncertain.
:::

(gp-three-ways-model)=
## The model

:::{prf:assumption} Weather around a mean
:label: gp-three-ways-a1
:enumerator: A1

The temperature of the water at time $t$ is

$$
f(t) \sim \mathcal{GP}\left(m, \sigma^2 \, c_{\ell}(t, t')\right)
$$ (gp-three-ways-eq-model)

with a mean $m$, a size $\sigma$ in °C and a Matérn-3/2 correlation $c_\ell$ with a width $\ell$ in days.
:::

:::{aside}
**A1 breaks** in autumn, when the whole sea gets colder and there is no fixed mean any more.
:::

:::{prf:assumption} One noise for all readings
:label: gp-three-ways-a2
:enumerator: A2

$$
y_n = f(t_n) + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-three-ways-eq-noise)

independent from one reading to the next.
:::

:::{aside}
**A2 breaks** when the same ship reports on several days with the same bad thermometer. Then the errors are alike.
:::

:::{prf:assumption} Priors that you can say aloud
:label: gp-three-ways-a3
:enumerator: A3

$$
m \sim \mathcal{N}(24, 3^2), \qquad
\log \sigma \sim \mathcal{N}(\log 1.5, 0.7^2)
$$

$$
\log \ell \sim \mathcal{N}(\log 5, 0.7^2), \qquad
\log \sigma_\varepsilon \sim \mathcal{N}(\log 0.5, 1)
$$ (gp-three-ways-eq-priors)

in °C and days, all independent.
:::

:::{aside}
**A3 breaks** if you have looked at the readings to choose the priors. Then you use them twice.
:::

In words: the summer has around 24 °C, the weather moves it by 0.4 to 6 °C, a change lasts between one and 20 days, and a thermometer is good to between 0.07 and 3.6 °C. The last range is wide on purpose, because we want one prior for both instruments.

(gp-three-ways-step-1)=
### Step 1: Draw summers before you look at the data

Uses [A1](#gp-three-ways-a1) and [A3](#gp-three-ways-a3).

A prior on $\ell$ is hard to judge. A prior on *summers* is easy, you only have to look. So we draw settings from the prior, then a function for each setting, and ask if we have ever seen such a sea. This is called a {term}`prior predictive check <Prior predictive check>`.

::::{figure}
:label: fig-gp-three-ways-prior

:::{anywidget} figures/three_ways.mjs
:css: figures/start.css

{
  "figure": "prior",
  "alt": "Twelve summers drawn from the prior. With our prior nearly all of them stay between 12 and 31 degrees and change by some degrees. If one says that one knows nothing, some of them jump between ice and boiling water from one day to the next, and others are perfectly flat"
}
:::

Computed in your browser. Click on "Know nothing" and count the summers that you would believe.
::::

With our prior the middle summer swings by 4.5 °C between its coldest and its warmest day (5 to 95 %: 1.2 to 16 °C). 16 % of them leave the range from 12 to 31 °C, which this sea hardly ever does. That's a bit generous, but none of it is crazy.

**"I know nothing" isn't a modest prior.** If each setting may be off by a factor of 400, then you say that seas which jump from 0 to 45 °C in a day are fine. With thousands of readings nobody will notice. With 44, the prior is a part of the answer, and so you should be able to defend it.

:::{dropdown} Code: the priors, and 2,000 summers

```python
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import pyrox_gp as px
from kernellib import Matern
from numpyro.infer import MCMC, NUTS, Predictive

numpyro.set_host_device_count(4)
jax.config.update("jax_enable_x64", True)


def settings():
    """The priors, in °C and days."""
    return {
        "mean": numpyro.sample("mean", dist.Normal(24.0, 3.0)),
        "size": numpyro.sample("size", dist.LogNormal(np.log(1.5), 0.7)),
        "width": numpyro.sample("width", dist.LogNormal(np.log(5.0), 0.7)),
        "noise": numpyro.sample("noise", dist.LogNormal(np.log(0.5), 1.0)),
    }


def sea(theta, days):
    kernel = Matern(variance=theta["size"] ** 2, lengthscale=theta["width"], nu=1.5)
    return px.GPPrior(kernel, days[:, None], mean_fn=lambda X: theta["mean"] * jnp.ones(len(X)))


def summer(days):
    px.gp_sample("f", sea(settings(), days))


f = Predictive(summer, num_samples=2000)(jr.key(0), jnp.arange(1.0, 48.0))["f"]
swing = np.quantile(f.max(1) - f.min(1), [0.05, 0.5, 0.95])
odd = float(((f.min(1) < 12) | (f.max(1) > 31)).mean())
```

`swing` is 1.2, 4.5 and 16.0 °C, and `odd` is 0.16.
:::

(gp-three-ways-step-2)=
### Step 2: The first way, integrate $\vect{f}$ out

Uses [A2](#gp-three-ways-a2).

The unknowns are the settings $\gvect{\theta} = (m, \sigma, \ell, \sigma_\varepsilon)$ and the $N$ values $\vect{f}$ at the days of the readings. The posterior of all of them is

$$
p(\vect{f}, \gvect{\theta} \mid \vect{y}) \propto p(\vect{y} \mid \vect{f}, \gvect{\theta}) \, p(\vect{f} \mid \gvect{\theta}) \, p(\gvect{\theta})
$$ (gp-three-ways-eq-joint)

With Gaussian noise the first two factors are both Gaussian in $\vect{f}$, so we can integrate it by hand. What is left is the evidence:

$$
p(\gvect{\theta} \mid \vect{y}) \propto \mathcal{N}\left(\vect{y}; m \vect{1}, \mat{K}_{\gvect{\theta}} + \sigma_\varepsilon^2 \mat{I}\right) p(\gvect{\theta})
$$ (gp-three-ways-eq-marginal)

This is the {term}`marginal <Marginal form>` way. The sampler has four numbers in its hands, no matter how many readings there are. Each gradient needs one Cholesky factor. Afterwards you get $\vect{f}$ back for free, because for each draw of $\gvect{\theta}$ it is a plain regression.

In NumPyro this isn't a normal `sample` statement. We have a number, the log evidence, and we add it to the log probability of the model. This is a *factor*, and `gp_factor` does it.

(gp-three-ways-step-3)=
### Step 3: The second way, $\vect{f}$ as a parameter

Uses [Eq. %s](#gp-three-ways-eq-joint).

What if the noise isn't Gaussian, like for the counts and the yes-or-no of [chapter 11](#gp-ch11)? Then nobody can do the integral. We have to keep $\vect{f}$, and the most direct way is to write down exactly what the model says:

$$
\vect{f} \mid \gvect{\theta} \sim \mathcal{N}(m \vect{1}, \mat{K}_{\gvect{\theta}}), \qquad \vect{y} \mid \vect{f} \sim \mathcal{N}(\vect{f}, \sigma_\varepsilon^2 \mat{I})
$$ (gp-three-ways-eq-centred)

This is the {term}`centred <Centred form>` way. Now the sampler walks through $4 + 44 = 48$ dimensions. That alone isn't bad, NUTS can do thousands. The trouble is the shape. Take only one day and one reading:

::::{figure}
:label: fig-gp-three-ways-funnel

:::{anywidget} figures/three_ways.mjs
:css: figures/start.css

{
  "figure": "funnel",
  "alt": "Two pictures of the same posterior for one value f and its size. With a noisy reading the picture with f is a funnel, very narrow for small sizes and wide for large ones, and the picture with white noise u is a round hill. With an exact reading the picture with f is a straight line, and the one with u is a thin bent curve"
}
:::

Computed in your browser: one value $f$, one reading of 1.2 °C, and an unknown size. Dark is likely. Move the noise.
::::

With a ship's thermometer this is a {term}`funnel <Funnel>` [@neal2003]. If the size is 0.05 °C, then $f$ must be within 0.05 °C of the mean. If it is 5 °C, then $f$ can be anywhere. NUTS chooses one length for its steps. A step that is good for the wide part jumps out of the neck, and one that is good for the neck takes forever in the wide part.

(gp-three-ways-step-4)=
### Step 4: The third way, $\vect{f}$ from white noise

Uses [Eq. %s](#gp-three-ways-eq-centred).

We can write the same $\vect{f}$ differently. Draw $N$ independent standard normal numbers $\vect{u}$, and color them with the Cholesky factor of the kernel matrix:

$$
\vect{u} \sim \mathcal{N}(\vect{0}, \mat{I}), \qquad \vect{f} = m \vect{1} + \mat{L}_{\gvect{\theta}} \vect{u}, \qquad \mat{L}_{\gvect{\theta}} \mat{L}_{\gvect{\theta}}^\top = \mat{K}_{\gvect{\theta}}
$$ (gp-three-ways-eq-noncentred)

This is the {term}`non-centred <Non-centred form>` way, also called whitening [@papaspiliopoulos2007; @murray2010]. The covariance of $\vect{f}$ is $\mat{L} \, \mathbb{E}[\vect{u} \vect{u}^\top] \, \mat{L}^\top = \mat{K}$ ✓, so the model is the same one. But in the prior, $\vect{u}$ doesn't know anything about the size any more. In the figure the funnel is now a round hill.

Then click on "Like the drifters". A good reading fixes $f$, and therefore it fixes the *product* of $\sigma$ and $u$. If the sampler wants a size that is twice as large, it has to make $u$ half as large, at the same time. The round hill became a thin curve, and the funnel has turned into a simple line. **What helps with bad readings hurts with good ones** [@betancourt2015].

With a GP this happens in every direction at once. Here are the real draws:

::::{figure}
:label: fig-gp-three-ways-pairs

:::{anywidget} figures/three_ways.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "Draws of the sampler. For the ships, the change of f from one reading to the next against the steepness of the sea is a funnel, and the picture for white noise is a loose cloud. For the drifters, f is a small round spot, and the size times u of the first day lies on a thin line against the mean"
}
:::

Computed: 800 draws from each fit. Compare both records.
::::

For a GP the funnel isn't in $f$ and $\sigma$, because the readings together know the size quite well. It is in the *difference* of two neighbours, against the steepness $\sigma / \ell$. If the sea is smooth, then today must be almost exactly like yesterday. And for the drifters look at the other picture. The first day is known to 0.1 °C, so the mean plus $\sigma u_1$ has to be 25.3 °C. The sampler has to walk along this line in tiny steps, and there are 46 of them.

(gp-three-ways-step-5)=
### Step 5: The same answer, but not the same price

Uses all three ways.

First the good news. We run all three on both records, with four chains of 800 steps, of which we throw away the first half.

::::{figure}
:label: fig-gp-three-ways-settings

:::{anywidget} figures/three_ways.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "The posterior of the size, the width and the noise from the three ways. The three curves lie on top of each other. For the ships the noise is around 1.6 degrees, for the drifters around 0.09 degrees. The size and the width are about the same for both"
}
:::

Computed. The grey hill is the prior.
::::

**The three curves are the same posterior.** Where they differ a bit, it is only because there are so few draws. We also computed it without any sampler, on a grid of 288,000 settings. For the ships it gives a median size of 1.89 °C, and the three ways say 1.87, 1.91 and 1.86 °C ✓.

Now the price. A leapfrog step is one gradient, and a gradient is one Cholesky factor in all three ways. And since the draws of a chain resemble each other, we don't count draws but independent ones ({term}`effective sample size <Effective sample size>`), for the setting that is the worst:

| | Steps per draw | Worst independent draws, of 1,600 | Worst $\hat{R}$ | Divergences | Seconds |
|:--|--:|--:|--:|--:|--:|
| **Ships**, marginal | 6 | 836 | 1.00 | 0 | 6 |
| Ships, centred | 105 | **65** | 1.07 | 17 | 40 |
| Ships, non-centred | 30 | 558 | 1.00 | 3 | 16 |
| **Drifters**, marginal | 11 | 600 | 1.00 | 0 | 7 |
| Drifters, centred | 17 | 71 | 1.08 | 0 | 9 |
| Drifters, non-centred | **345** | 136 | 1.01 | 89 | 102 |

A {term}`divergence <Divergence>` is a step that went wrong because the ground was too steep. It is a warning that there is a corner which the sampler can't enter. And $\hat{R}$ compares the four chains: above 1.01 they haven't agreed on one answer yet. So of the six fits, only the two marginal ones are really clean, and the non-centred ships come close.

**For the drifters, the marginal way gives 140 times more independent draws for the same work than the non-centred one.** For the ships it is 220 times better than the centred one. If you can integrate, integrate.

:::{dropdown} Code: three ways in one function

```python
def model(way, days, y):
    theta = settings()
    prior = sea(theta, days)
    if way == "marginal":  # f is integrated out
        px.gp_factor("y", prior, y, theta["noise"] ** 2)
    else:  # f is a parameter, or it is made from white noise
        f = px.gp_sample("f", prior, whitened=way == "noncentred")
        numpyro.sample("y", dist.Normal(f, theta["noise"]), obs=y)


def sample(way, readings):
    days, y = jnp.asarray(readings.T)
    mcmc = MCMC(NUTS(model), num_warmup=400, num_samples=400, num_chains=4, progress_bar=False)
    mcmc.run(jr.key(1), way, days, y, extra_fields=("num_steps", "diverging"))
    return mcmc


runs = {way: sample(way, ships) for way in ("marginal", "centred", "noncentred")}
steps = {way: float(run.get_extra_fields()["num_steps"].mean()) for way, run in runs.items()}
```

`steps` is 6, 105 and 30. In pyrox the three ways differ in one line: `gp_factor`, `gp_sample`, and `gp_sample` with `whitened=True`.
:::

(gp-three-ways-step-6)=
### Step 6: Where do the two change places?

Uses [Step 5](#gp-three-ways-step-5).

If you can't integrate, you must choose between centred and non-centred. How good is "good"? We take the drifters' record and make it worse, with more and more noise, and fit all three each time.

::::{figure}
:label: fig-gp-three-ways-sweep

:::{anywidget} figures/three_ways.mjs
:css: figures/start.css

{
  "figure": "sweep",
  "alt": "Independent draws for 1,000 gradients over the noise of the readings, on logarithmic axes. The centred way starts at 2.7 and falls to 0.1. The non-centred way starts at 0.25 and rises to 10. They cross at a noise of about 0.6 degrees. The marginal way is above both at every noise, between 15 and 71"
}
:::

Computed, with 1,200 draws for each point (1,600 for the first). That is short: most of these runs have an $\hat{R}$ a bit above 1.01, so the numbers jump from run to run, and the empty points are only rough guesses. But the gap at both ends is a factor of ten and more.
::::

They cross at a noise of about 0.6 °C, and the size of the weather is 1.7 °C. So it isn't enough that the noise is smaller than the signal. In a rough rule: **if one reading alone tells you $f$ to better than a third of its size, sample $\vect{f}$. Otherwise use white noise.** For this record of 46 days, that is. More readings per width help each other, and then the crossing moves to a larger noise.

In practice most problems without a Gaussian noise have weak readings. A yes or no, a count of three birds, a cloud mask: each of them says little. So `whitened=True` is a good first choice there. Keep the centred way for a few strong readings, and for the case when each $f_n$ gets many of them.

(gp-three-ways-solved)=
### Running example: How much, and how fast?

Both thermometers give the same sea:

| 90 % of the draws | Ships | Drifters | Prior |
|:--|--:|--:|--:|
| Size $\sigma$ | 1.2 to 3.2 °C | 1.2 to 2.7 °C | 0.5 to 4.7 °C |
| Width $\ell$ | 2.5 to 9.6 days | 3.7 to 7.8 days | 1.6 to 15.8 days |
| Noise $\sigma_\varepsilon$ | 1.3 to 2.0 °C | 0.03 to 0.17 °C | 0.1 to 2.6 °C |

**The surface here changes by 1 to 3 °C, and it takes about five days.** That fits to a Mistral of a few days. Note how little the good thermometer helps with the size: 46 days hold only a handful of such changes, and no thermometer can give you more summers. For the noise it is different, there every reading counts.

(gp-three-ways-test)=
### Running example: Ships against drifters

The ships' fit has never seen the drifters. So they can judge the map that we make from ships only.

::::{figure}
:label: fig-gp-three-ways-sea

:::{anywidget} figures/three_ways.mjs
:css: figures/start.css

{
  "figure": "sea",
  "alt": "The temperature of the sea from one ship a day, as a curve with a band, and the drifters as black dots. The curve finds the warm end of August. At the beginning of September it falls to 21 degrees, while the drifters only go to 23. In the last three days the drifters fall to 21 and the ships don't see it"
}
:::

Computed from the 44 orange dots alone.
::::

| Against 46 days of drifters | Typical error | Mean error bar (one sd) | Inside two sd | Nats per day |
|:--|--:|--:|--:|--:|
| One ship, as it is | 2.00 °C | | | |
| Best settings | 1.20 °C | 0.75 °C | 37 of 46 | −1.87 |
| **Average over the settings** | 1.17 °C | 0.81 °C | 39 of 46 | −1.66 |
| Average, heavy tails | 1.17 °C | 0.75 °C | 36 of 46 | −1.78 |

- **The average is a bit better than the best setting**, 0.2 nats a day, mostly because its error bar is wider. This isn't much. With 44 readings the settings aren't the largest unknown.
- **The error bars are still too narrow.** 39 of 46 is 85 %, and it should be 95 %. In the first days of September, several ships in a row are too cold. And the last three days are something that no average of ships could know: half of the drifters' reports came from cold water in the north-eastern corner of the box, and our ships were in the south-west.
- **Heavy tails don't help.** We expected them to. Ships make gross errors, and so we gave them a Student-t noise with four degrees of freedom. With this noise the marginal way is gone, which is why we want to have the other two (30 steps per draw from white noise, 85 with $\vect{f}$ itself). But the errors of the ships here aren't single wild values. They are alike: the errors of two readings in a row have a correlation of 0.3, against [A2](#gp-three-ways-a2). A heavy tail can't repair this.

:::{dropdown} Code: the average over the settings, and the judge

```python
draws = runs["marginal"].get_samples()
some = {name: draws[name][::10] for name in ("mean", "size", "width", "noise")}
new = jnp.asarray(drifters[:, :1])  # noon of each day


@jax.vmap
def curve(theta):
    days, y = jnp.asarray(ships.T)
    return sea(theta, days).condition(y, theta["noise"] ** 2).predict(new)


m, v = curve(some)  # → (S, 46), (S, 46)
middle, variance = m.mean(0), v.mean(0) + m.var(0)
off = middle - drifters[:, 1]  # the drifters are the judge
inside = int((abs(off) < 2 * jnp.sqrt(variance)).sum())
```

`inside` is 39, and the typical error is 1.17 °C.
:::

(gp-three-ways-cost)=
## What it costs

| Way | The sampler holds | One gradient | Works with |
|:--|:--|:--|:--|
| Marginal | the settings | one Cholesky, $N^3/3$ | Gaussian noise |
| Centred | settings and $\vect{f}$ | one Cholesky, $N^3/3$ | everything |
| Non-centred | settings and $\vect{u}$ | one Cholesky, $N^3/3$ | everything |

So for a dense GP all gradients cost the same, and only their number is different. For our 46 readings one run takes 6 to 100 seconds on four cores. All fits of this page together took nine minutes. At 1,000 readings, one gradient costs about 10,000 times more arithmetic. Then even the marginal way takes hours, and you need a [cheaper form](#gp-ch2) (this is [13.2](#gp-fast-priors)), or [one Gaussian for the settings](#gp-moment-gaussian), or simply the best value ([13.3](#gp-ridge)).

(gp-three-ways-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-three-ways-a1), a fixed mean | a season, a trend | a width as long as the record | a [trend in the mean](#gp-mean) |
| [A2](#gp-three-ways-a2), independent errors | one ship for a week, a bias per ship | several days wrong in the same direction, 85 % instead of 95 % | one offset per ship, or a second GP for the errors |
| [A3](#gp-three-ways-a3), priors from knowledge | copied from another problem | the posterior sits at the edge of the prior | Step 1 again, in units |
| the chains agree | funnel, thin curve | $\hat{R}$ above 1.01, divergences | the other way of writing it |

About the last row: when there are divergences, people often make the steps smaller (`target_accept_prob=0.95`). This helps if there are a few. If there are many, then the shape is wrong, and no step size repairs this.

(gp-three-ways-which)=
## Which one to use

| Your readings | Take | In pyrox |
|:--|:--|:--|
| Gaussian noise | marginal, always | `gp_factor(name, prior, y, noise_var)` |
| counts, yes or no, limits, heavy tails | non-centred | `gp_sample(name, prior, whitened=True)` |
| not Gaussian, but each one is precise | centred | `gp_sample(name, prior)` |
| not Gaussian, and more than some hundred | integrate approximately, and sample only $\gvect{\theta}$ | `gp_laplace_factor` ([how](#gp-moment-step-17)) |
| thousands | not NUTS | [inducing points](#gp-ch10), or the best value |

If you aren't sure between the two in the middle, run both with 200 draws and count the steps. This takes a minute, and it is more reliable than any rule.

The older notebooks look at the same choice from the side of the library: [plain functions](../notebooks/regression_masterclass_treeat.ipynb), [modules that sample their own settings](../notebooks/regression_masterclass_pyrox_sample.ipynb), and [parameters with priors attached](../notebooks/regression_masterclass_parameterized.ipynb).

(gp-three-ways-reference)=
## Words and symbols

{term}`Funnel <Funnel>`, {term}`whitening <Whitening>`, {term}`leapfrog <Leapfrog>` and {term}`marginal likelihood <Marginal likelihood>` have their entries on other pages. New here are:

:::{glossary}
Marginal form
: The model with the function integrated out. The sampler only sees the settings, and the evidence is a factor.

Centred form
: The model with the values of the function as parameters, whose prior depends on the settings.

Non-centred form
: The model with white noise as parameters. The function is computed from the noise and the settings.

Prior predictive check
: Draw settings from the prior, then data from the settings, and look if such data could exist.

Effective sample size
: How many independent draws would be worth as much as the draws of a chain, which resemble each other.

Divergence
: A step of the sampler where the energy runs away, because the posterior bends more than the step can follow.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | readings | 44 or 46 | — |
| $t_n$, $y_n$ | day and temperature of a reading | $\mathbb{R}$ | days, °C |
| $f(t)$, $\vect{f}$ | the sea, and its values at the readings | $\mathbb{R}^{N}$ | °C |
| $m$ | the mean | $\mathbb{R}$ | °C |
| $\sigma$, $\ell$ | size and width of the changes | $\mathbb{R}_{>0}$ | °C, days |
| $\sigma_\varepsilon$ | noise of a reading | $\mathbb{R}_{>0}$ | °C |
| $\gvect{\theta}$ | all settings, $(m, \sigma, \ell, \sigma_\varepsilon)$ | $\mathbb{R}^{4}$ | — |
| $\mat{K}_{\gvect{\theta}}$, $\mat{L}_{\gvect{\theta}}$ | covariance of $\vect{f}$, its Cholesky factor | $\mathbb{R}^{N \times N}$ | °C², °C |
| $\vect{u}$ | white noise | $\mathbb{R}^{N}$ | — |
| $\hat{R}$ | spread between the chains against the spread inside of them, 1 is perfect | $\mathbb{R}$ | — |
:::

The fits, the grid that checks them and the drawing code are in GeoBench, in [`reports/gp-ships-and-drifters/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-ships-and-drifters).
