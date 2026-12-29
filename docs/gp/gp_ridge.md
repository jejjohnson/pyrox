---
title: "13.3 · The best settings, or all of them"
subtitle: "Gaussian processes · the hyperparameters"
short_title: "13.3 Best value or average"
description: "A satellite crosses the Mozambique Channel and sees 400 km of sea level. How tall are the eddies, and how wide? One pass can't tell: eddies of 20 cm and 130 km fit nearly as well as eddies of 2.9 m and 1,070 km. We look at this ridge, take the best point with and without a prior, average over all of it with NUTS, and let 65 visits of the same satellite judge the forecasts."
label: "gp-ridge"
date: "2026-12-27"
keywords: ["Gaussian processes", "hyperparameters", "MAP", "maximum likelihood", "NUTS", "identifiability", "ridge", "microergodic", "priors", "altimetry", "Sentinel-6", "sea level", "Mozambique Channel", "eddies", "pyrox"]
abbreviations:
  GP: Gaussian process
  MAP: maximum a posteriori
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

There are two things that one can do with the settings of a Gaussian process: take the best ones, or average over all that fit. The first is quick, the second is honest. How much do we lose with the first? We ask a satellite. One pass over the Mozambique Channel gives 67 readings of sea level, and from these alone the size and the width of the eddies can't be told apart. The good settings lie on a long ridge. The highest point of this ridge jumps from visit to visit, between 5 and 49 cm and between 55 and 409 km, though the sea stays the same. In 65 visits the best settings promise 95 % and deliver 78 %. A prior and an average repair a part of this, but not all: 83 %. And without any prior, the average doesn't even exist.

+++

(gp-ridge-problem)=
## The problem

On the last two pages we sampled the settings of a Gaussian process (GP), once [with the covariance matrix](#gp-three-ways) and once [in the fast forms](#gp-fast-priors). Most people don't do this. They look for the settings $\gvect{\theta}$ with the highest evidence, plug them in and go on. We did the same in the first two parts of this series. It takes a second, and with a lot of data nobody sees a difference.

With little data there are two questions, and they are not the same one. **Can the data tell the settings apart? And if they can't, does it matter for the map?**

### Running example: One pass, and how tall are the eddies?

Large rings of warm water drift south through the Mozambique Channel, between Africa and Madagascar. They are some 200 km across, and their centres stand a few decimetres higher than the sea around them. Sentinel-6 flies over the channel and measures the sea level every 6 km [@taburet2019]. It sees one line, and it does so in a minute.

We take the 400 km between 24 and 20.5° S on 8 September 2023. From these 67 readings we want two numbers: the size of the ups and downs, and how wide they are. The next 290 km to the north are hidden, because they will be the test.

::::{figure}
:label: fig-gp-ridge-data

:::{anywidget} figures/ridge.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the Mozambique Channel with a short straight track in its western half, the southern part orange and the northern part black. On the right the sea level along the track. On 8 September 2023 it falls from 41 cm to minus 15 in 100 km, stays flat, goes down to minus 30, and rises again to 35 cm in the hidden part. In grey the other 64 visits, all between minus 40 and 60 cm"
}
:::

The real data. The satellite returns to the same track every ten days. Move the slider to see another visit.
::::

And here is the nice thing about a satellite: it comes back. In 2022 and 2023 there are 65 good visits to the same line. **One visit is our problem, and the other 64 are the judge.** All visits together say that the size is 23 cm, the width is 156 km and the noise is 2 cm.

:::{dropdown} Code: one pass over the channel

No login is needed. It is one file of 0.5 MB.

```python
import urllib.request

import netCDF4
import numpy as np

STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07/native/SEALEVEL_GLO_PHY_L3_MY_008_062/"
FILE = "cmems_obs-sl_glo_phy-ssh_my_s6a-lr-l3-duacs_PT1S_202411/2023/09/dt_global_s6a_lr_phy_l3_1hz_20230908_20240205.nc"
with urllib.request.urlopen(STORE + FILE) as page:
    day = netCDF4.Dataset("day", memory=page.read())
lat, lon, height, track = (np.ma.filled(day[k][:].astype(float), np.nan) for k in ("latitude", "longitude", "sla_unfiltered", "track"))

# track 81 between 24 and 18.3 °S, from south to north
k = np.flatnonzero((track == 81) & (lat > -24) & (lat < -18.3) & (lon > 34) & (lon < 48) & np.isfinite(height))
k = k[np.argsort(lat[k])]
north, east = np.radians(lat[k]), np.radians(lon[k])
steps = 6371 * np.hypot(np.diff(north), np.diff(east) * np.cos(north[1:]))
km, y = np.concatenate([[0], np.cumsum(steps)]), 100 * height[k]  # (N,) km, cm
fit = lat[k] < -20.5  # the rest is hidden
```
:::

(gp-ridge-idea)=
## The idea

**ELI5: one photo of a wave.** Somebody shows you a photo of a piece of water. It goes up from left to right, and nothing else is on the picture. Is it a small wave, cut out closely? Or a part of a huge one? The slope is clear, everybody sees it. But the height and the length you can't tell, only how one goes with the other. If you must name one number, then you will name something, and next to it you should say how sure you are. The photo won't do this for you.

The best value is the name of one wave. The average keeps all waves that would give this photo.

:::{prf:algorithm} From the evidence to a forecast
:label: gp-ridge-alg

**Input:** readings $\vect{y}$, a kernel, and what you know about the settings before you look.

1. Compute the evidence on a coarse grid of two settings and *look* at it ([Step 1](#gp-ridge-step-1)). A round hill: take the best value and go home. A ridge: go on.
2. Write a prior in the units of the problem ([Step 2](#gp-ridge-step-2)).
3. Quick way: the best point of evidence times prior, in the logarithms of the settings ([Step 3](#gp-ridge-step-3)).
4. Honest way: draw settings with NUTS, one forecast for each, and average ([Step 4](#gp-ridge-step-4)).

**Output:** a forecast, whose error bar knows (4) or doesn't know (3) that the settings are a guess.
:::

(gp-ridge-model)=
## The model

:::{prf:assumption} Eddies on a line
:label: gp-ridge-a1
:enumerator: A1

The sea level along the track, with $x$ in km, is

$$
f(x) \sim \mathcal{GP}(m, k), \qquad k(d) = \sigma^2 \left(1 + \frac{\sqrt{3} \, d}{\ell}\right) \exp\left(-\frac{\sqrt{3} \, d}{\ell}\right)
$$ (gp-ridge-eq-model)

with the size $\sigma$ in cm, the width $\ell$ in km, and a mean $m \sim \mathcal{N}(0, 20^2)$.
:::

:::{aside}
**A1 breaks** at the edge of the channel, where a current runs along the coast and the eddies are gone.
:::

:::{prf:assumption} Independent noise
:label: gp-ridge-a2
:enumerator: A2

$$
y_n = f(x_n) + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$ (gp-ridge-eq-noise)

for the 1-second readings of the altimeter.
:::

:::{aside}
**A2 breaks** in a storm. High waves make the radar noisier, so $\sigma_\varepsilon$ isn't the same on every visit.
:::

(gp-ridge-step-1)=
### Step 1: Look at the ridge

Uses [A1](#gp-ridge-a1) and [A2](#gp-ridge-a2).

For each pair of size and width we compute $p(\vect{y} \mid \sigma, \ell)$, with $m$ integrated out. With 67 readings this is cheap: 138,000 settings take less than a second, because one eigendecomposition per width is enough for all sizes and noises.

::::{figure}
:label: fig-gp-ridge-ridge

:::{anywidget} figures/ridge.mjs
:css: figures/start.css

{
  "figure": "ridge",
  "alt": "The evidence over the width and the size on logarithmic axes: a long narrow ridge that runs from 130 km and 20 cm up to the edge at 1,000 km and 150 cm. The highest point is at 288 km and 49 cm, the best with a prior at 186 km and 29 cm, and all visits together at 156 km and 23 cm. The highest points of the other 64 visits are spread along the same direction"
}
:::

Computed. Move through the visits and watch the purple dot.
::::

**The good settings form a ridge, not a hill.** Within two nats of the highest point, the width goes from 131 to 1,071 km, and the size from 21 cm to 2.9 m. Eddies of 2.9 m don't exist, but this pass doesn't know that.

Why this direction? Look at the difference of two neighbours, a distance $d$ apart, and expand the kernel for small $d$:

$$
\frac{1}{2} \mathbb{V}[f(x) - f(x + d)] = \sigma^2 - k(d) = \underbrace{\frac{3 \sigma^2}{2 \ell^2} \, d^2}_{\text{a slope}} - \underbrace{\frac{\sqrt{3} \, \sigma^2}{\ell^3} \, d^3}_{\text{the roughness}} + \dots
$$ (gp-ridge-eq-expand)

The first term is what a straight line with a random slope does too. In one pass we see a single slope, and one number tells you little about its spread. The second term is the first one that no smooth curve can copy. Every pair of neighbours tells us about it, and there are 66 of them. So the data pin down

$$
\frac{\sigma^2}{\ell^3} \qquad \text{and for a Matérn kernel in general} \qquad \frac{\sigma^2}{\ell^{2 \nu}}
$$ (gp-ridge-eq-micro)

If you make the eddies four times wider and eight times taller, this ratio stays the same, and so do the small scales. It is called {term}`microergodic <Microergodic parameter>`, and Zhang showed something hard about it: for a region of fixed size, *no amount of readings* inside of it will ever tell you $\sigma$ and $\ell$ on their own [@zhang2004]. Reading the sea every 6 m instead of every 6 km doesn't help. You need a longer pass, or more of them.

On logarithmic axes a constant $\sigma^2 / \ell^3$ is a line of slope 1.5. The ridge of our pass has a slope of 1.24, somewhere between this and the slope of 1 that belongs to the first term. The $\sigma / \ell$ of [the first look at the ridge](#gp-unknowns-eq-ridge) was this first term.

(gp-ridge-step-2)=
### Step 2: No prior is not an option

Uses [Eq. %s](#gp-ridge-eq-micro).

What if we have no opinion and average over the ridge as it is? We say "every kilometre is equally likely", also for the size and the noise, multiply with the evidence, and look at the width.

::::{figure}
:label: fig-gp-ridge-priors

:::{anywidget} figures/ridge.mjs
:css: figures/start.css

{
  "figure": "priors",
  "alt": "The posterior of the width with three priors. With ours it is a hill between 117 and 310 km. With a wide one it has a tail up to 800 km. With a flat one the curve rises all the way to 100,000 km"
}
:::

Computed. Click on "No prior".
::::

The curve never comes down. If we stop at 1,000 km, the middle of the posterior is at 597 km. If we stop at 10,000 km it is 3,401, and at 100,000 km, which is more than twice around the Earth, it is 27,857. **The answer is only where we stopped.** The evidence falls so slowly along the ridge that its integral is infinite, and there is no posterior to draw from. Berger and others found this in 2001 for kernels in general [@berger2001]. NUTS doesn't warn you. It would walk up the ridge for as long as you let it.

So we have to say something. We know that this is an ocean:

:::{prf:assumption} Eddies as they are
:label: gp-ridge-a3
:enumerator: A3

$$
\log \sigma \sim \mathcal{N}(\log 15, 0.7^2), \qquad
\log \ell \sim \mathcal{N}(\log 100, 0.7^2), \qquad
\log \sigma_\varepsilon \sim \mathcal{N}(\log 2, 0.5^2)
$$ (gp-ridge-eq-priors)

in cm, km and cm.
:::

:::{aside}
**A3 breaks** in a quiet sea with 2 cm of variability, or in the Gulf Stream with 50.
:::

In words: ups and downs of 4 to 60 cm, widths of 25 to 400 km, and a radar that is good to between 0.7 and 5 cm. This is what anyone who has seen a map of sea level would sign. If you'd rather build such a prior from two questions (how small can the width be, and how large the size?), use the one of Fuglstad and others, which was made for this ridge [@fuglstad2019]. The wide prior in the figure has spreads of 3 instead of 0.7, so a factor of 400 in each direction. It gives a real posterior, but it still allows 782 km, and it will come back in the test.

(gp-ridge-step-3)=
### Step 3: The best point, and the units it depends on

Uses [Eq. %s](#gp-ridge-eq-priors).

The quick way is to climb to the highest point of evidence times prior. This is the {term}`MAP <MAP estimate>`. It takes an optimiser a second.

But the highest point of what? A density is probability *per something*. Per kilometre, or per doubling of the width? The posterior is the same, and the highest point isn't:

::::{figure}
:label: fig-gp-ridge-modes

:::{anywidget} figures/ridge.mjs
:css: figures/start.css

{
  "figure": "modes",
  "alt": "The posterior of the width, once over kilometres and once over the logarithm. Over kilometres it leans to the left and is highest at 169 km. Over the logarithm it is symmetric and highest at 183 km. Half of the area is below 187 km in both"
}
:::

Computed, for the width alone.
::::

If we change the units of a setting, $\phi = \log \ell$, the density gets a factor:

$$
p(\ell \mid \vect{y}) = \frac{1}{\ell} \, p(\phi \mid \vect{y})
$$ (gp-ridge-eq-jacobian)

and $1 / \ell$ pulls the top to smaller widths. For all three settings together the shift is larger: the best point is 29 cm and 186 km if we count in logarithms, and 25 cm and 156 km if we count in cm and km. The middle and the ranges don't have this problem. **"The most likely value" depends on your ruler. Averages don't.** If you take the best point anyway, take it in the logarithms. It is closer to the middle, and the test below will agree.

:::{dropdown} Code: the best point, without and with the prior

```python
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pyrox_gp as px
import scipy.optimize as so
from kernellib import Matern

jax.config.update("jax_enable_x64", True)
x_fit, y_fit = jnp.asarray(km[fit]), jnp.asarray(y[fit])


# today (pyrox-gp)
def sea(mean, size, width, x):
    kernel = Matern(variance=size**2, lengthscale=width, nu=1.5)
    return px.GPPrior(kernel, x[:, None], mean_fn=lambda X: mean * jnp.ones(len(X)))


# user
# log p(y | θ) + ½ or 0 · log p(log θ), up to a constant
def score(q, use_prior):
    mean, size, width, noise = q[0], *jnp.exp(q[1:])
    fits = sea(mean, size, width, x_fit).log_marginal(y_fit, noise**2)
    middle, spread = jnp.log(jnp.array([15.0, 100.0, 2.0])), jnp.array([0.7, 0.7, 0.5])
    return fits - 0.5 * (mean / 20) ** 2 - 0.5 * use_prior * (((q[1:] - middle) / spread) ** 2).sum()


for use_prior in (0.0, 1.0):
    downhill = jax.jit(jax.value_and_grad(lambda q: -score(q, use_prior)))
    best = so.minimize(downhill, [0.0, *np.log([15.0, 100.0, 2.0])], jac=True, method="L-BFGS-B")
    print(use_prior, best.x[0], np.exp(best.x[1:]))  # cm, and (cm, km, cm)
```

It gives 41 cm and 255 km without the prior, and 26 cm and 174 km with it. This is a bit lower on the ridge than in the text, because here the mean is a best value too, and in the text it is integrated out.
:::

(gp-ridge-step-4)=
### Step 4: Average over the ridge

Uses [A3](#gp-ridge-a3).

The honest way is NUTS on $m$, $\sigma$, $\ell$ and $\sigma_\varepsilon$, with $\vect{f}$ integrated out ([13.1](#gp-three-ways-step-2)). Each draw of the settings makes a forecast with a mean $\mu^{(s)}$ and a variance $v^{(s)}$, and we average:

$$
\mu = \frac{1}{S} \sum_{s} \mu^{(s)}, \qquad
v = \frac{1}{S} \sum_{s} v^{(s)} + \frac{1}{S} \sum_{s} \left(\mu^{(s)} - \mu\right)^2
$$ (gp-ridge-eq-average)

A ridge sounds difficult for a sampler, but with a prior this one is harmless: 10 steps per draw, no divergences, and more than 1,800 independent draws out of 4,000. With the wide prior it takes 18 steps. We can check the draws, since three settings still fit on a grid:

| Our prior | 5 % | Middle | 95 % |
|:--|--:|--:|--:|
| Size, NUTS | 18 cm | 29 cm | 53 cm |
| Size, grid | 18 cm | 29 cm | 52 cm |
| Width, NUTS | 118 km | 188 km | 313 km |
| Width, grid | 117 km | 187 km | 310 km |

The two are the same up to 1 % ✓.

:::{warning}
NUTS only draws settings that have a prior. A kernel setting without one stays at its start value, and nothing tells you: `px.Matern()` with no priors keeps a width of 1. `pyrox.inference.unsampled_params(model, x, y)` lists those settings; it should be empty.
:::

:::{dropdown} Code: NUTS, and the average forecast

```python
import jax.random as jr
from numpyro.infer import MCMC, NUTS


def model(x, y):
    mean = numpyro.sample("mean", dist.Normal(0, 20))
    size = numpyro.sample("size", dist.LogNormal(jnp.log(15), 0.7))
    width = numpyro.sample("width", dist.LogNormal(jnp.log(100), 0.7))
    noise = numpyro.sample("noise", dist.LogNormal(jnp.log(2), 0.5))
    # today (pyrox-gp)
    px.gp_factor("y", sea(mean, size, width, x), y, noise**2)


mcmc = MCMC(NUTS(model), num_warmup=500, num_samples=1000, num_chains=2, progress_bar=False)
mcmc.run(jr.key(0), x_fit, y_fit)
draws = mcmc.get_samples()
print({k: np.quantile(v, (0.05, 0.5, 0.95)).round(1) for k, v in draws.items()})

x_new, y_new = jnp.asarray(km[~fit]), y[~fit]


# (4,) → (N*,), (N*,)
@jax.vmap
def ahead(theta):
    prior = sea(theta["mean"], theta["size"], theta["width"], x_fit)
    m, v = prior.condition(y_fit, theta["noise"] ** 2).predict(x_new[:, None])
    return m, v + theta["noise"] ** 2


m, v = ahead({k: s[::10] for k, s in draws.items()})
middle, spread = m.mean(0), jnp.sqrt(v.mean(0) + m.var(0))
print((abs(y_new - middle) < 1.96 * spread).sum(), "of", len(y_new), "inside; last error bar", spread[-1])
```

The middle of the size is 29 cm and of the width 187 km. All 42 hidden readings are inside.
:::

(gp-ridge-test)=
### Running example: 65 visits as the judge

One visit proves nothing. So we do all 65, each one alone. Every time we fit the southern 400 km, forecast the 290 km north of it, and compare with what the satellite saw there.

::::{figure}
:label: fig-gp-ridge-next

:::{anywidget} figures/ridge.mjs
:css: figures/start.css

{
  "figure": "next",
  "alt": "Sea level along the track, with the forecast of the hidden part and its band. On 8 September 2023 the hidden readings rise by 65 cm and stay inside of the band. On other visits they leave it"
}
:::

Computed. Go through the visits, and compare the highest evidence with the average.
::::

| 2,666 hidden readings | Typical error | Mean error bar (one sd) | Inside, should be 95 % | Nats per reading | Worst visit |
|:--|--:|--:|--:|--:|--:|
| Highest evidence | 24.5 cm | 17.9 cm | 78 % | −5.09 | −18.0 |
| Best with prior, in cm and km | 22.3 cm | 14.5 cm | 77 % | −5.11 | −18.0 |
| Best with prior, in logarithms | 22.6 cm | 16.1 cm | 79 % | −4.85 | −13.5 |
| **Average, our prior** | 22.5 cm | 18.1 cm | 83 % | **−4.63** | −11.4 |
| Average, wide prior | 24.7 cm | 23.0 cm | **86 %** | −4.66 | −10.9 |
| *Best settings of the 64 other visits* | *21.6 cm* | *18.3 cm* | *91 %* | *−4.31* | *−7.9* |

- **The ridge does matter for a forecast.** Inside of the data it hardly does, because between two readings only the small scales count, and those are known (this is the good half of what Zhang showed [@zhang2004]). But 240 km away the forecast *is* the size and the width.
- **The prior does half of the work, the average the other half.** From the highest evidence to the best with a prior we gain 0.24 nats per reading, and 0.22 more with the average.
- **The average isn't a cure.** 83 % isn't 95 %. A part is the sea: even with the settings of all visits we get 91 %, so the eddies aren't quite a GP with one kernel. The rest is that one pass is too little, and no method can average its way out of this.
- **The last row is the real lesson.** Knowing the settings from other visits is worth more (0.32 nats) than everything clever that we did with one visit. [13.5](#gp-groups) is about how to borrow them.

(gp-ridge-solved)=
### Running example: How tall are the eddies?

And the two numbers that we wanted? Here is what each visit would have told us:

::::{figure}
:label: fig-gp-ridge-ranges

:::{anywidget} figures/ridge.mjs
:css: figures/start.css

{
  "figure": "ranges",
  "alt": "For each of the 65 visits a bar with the range of the width, and a dot for the highest evidence. The dots go from 55 to 409 km, and most bars, about a factor of three long, cross the line at 156 km of all visits together. For the noise, many bars miss the line"
}
:::

Computed. A darker bar misses the line.
::::

If 65 people each had one visit and reported the best settings, they would publish sizes between 5 and 49 cm and widths between 55 and 409 km, all for the same water. The 90 % ranges are long, about a factor of three, but they are honest: 61 of 65 hold the size, and 62 the width.

The noise is different. Its ranges are short, and only 36 of 65 hold the common value. This isn't a fault of the method. The noise really changes from visit to visit, between 1 and 3 cm, with the height of the waves ([A2](#gp-ridge-a2)). The common value is what's wrong here.

(gp-ridge-cost)=
## What it costs

| Way | Work | Our 67 readings |
|:--|:--|--:|
| Best point | 20 to 50 gradients, $N^3/3$ each | 1 s |
| Grid of three settings | one eigendecomposition for each width, then $N$ for each setting | 0.5 s |
| NUTS | steps × draws, about 50,000 gradients | 23 s |
| Average forecast | one regression for each draw, 100 are enough | 1 s |

All 65 visits on the grid took nine seconds, and the two runs of NUTS less than a minute. **With two or three settings, a grid is a serious method.** It is exact, it shows you the ridge, and it can't get lost. From four settings on it is over, and you need NUTS.

(gp-ridge-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-ridge-a1), one kernel | a coast, a front | 91 % instead of 95 % with the best possible settings | [local GPs](#gp-local), [a network for the inputs](#gp-deep-kernel) |
| [A2](#gp-ridge-a2), one noise | storms | noise ranges that exclude each other | a noise for each visit |
| [A3](#gp-ridge-a3), a prior from knowledge | another ocean | the posterior sits at the edge of the prior | write the prior again, in units |
| the posterior exists | flat priors | a width that grows with the length of the run | any proper prior |

(gp-ridge-which)=
## Which one to use

| Your situation | Take |
|:--|:--|
| thousands of readings, many widths long | the best point, with a prior against accidents |
| you fill small gaps between readings | the best point, the ridge doesn't matter there |
| you extrapolate, or you report the settings themselves | the average, and the range, never the best point alone |
| two or three settings | a grid |
| four to some dozens | NUTS |
| the evidence has several separate tops | many starts ([13.4](#gp-tops)) |
| many similar records | fit them together ([13.5](#gp-groups)) |

A quick test tells you where you are. Compute the evidence for the best settings, and then for a width that is twice as large, with the best size for it. If the difference is less than two nats, you are on a ridge.

(gp-ridge-reference)=
## Words and symbols

{term}`Marginal likelihood <Marginal likelihood>` (the evidence) and {term}`effective sample size <Effective sample size>` have their entries on other pages. New here are:

:::{glossary}
Microergodic parameter
: The combination of settings that ever denser readings in a fixed region can pin down. For a Matérn kernel on a line it is $\sigma^2 / \ell^{2 \nu}$.

MAP estimate
: The highest point of the posterior density (maximum a posteriori). It depends on the units in which the settings are written.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$ | readings that we fit | 67 | — |
| $x$, $d$ | place along the track, distance | $\mathbb{R}$ | km |
| $f(x)$, $y_n$ | sea level anomaly, a reading of it | $\mathbb{R}$ | cm |
| $m$, $\sigma$ | mean and size | $\mathbb{R}$ | cm |
| $\ell$, $\phi$ | width, and its logarithm | $\mathbb{R}$ | km, — |
| $\sigma_\varepsilon$ | noise | $\mathbb{R}_{>0}$ | cm |
| $\nu$ | smoothness of the Matérn kernel, here 3/2 | $\mathbb{R}_{>0}$ | — |
| $\gvect{\theta}$ | all settings, $(m, \sigma, \ell, \sigma_\varepsilon)$ | $\mathbb{R}^4$ | — |
| $\mu^{(s)}$, $v^{(s)}$ | forecast of one draw of the settings, and its variance | $\mathbb{R}$ | cm, cm² |
| $S$ | draws in the average | 200 | — |
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/gp-one-pass/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-one-pass).
