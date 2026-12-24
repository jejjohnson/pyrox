---
title: "1 · Start here: one sea level, four forms"
subtitle: "Gaussian processes · one process, four forms"
short_title: "Start here"
description: "The introduction to Gaussian processes in pyrox: ten days of satellite sea level around the Southern Ocean, what a Gaussian process does with them, and the four forms in which the same process can be computed."
label: "gp-start"
date: "2026-12-24"
keywords: ["Gaussian processes", "sea level", "satellite altimetry", "pyrox"]
abbreviations:
  FFT: Fast Fourier transform
---

+++ {"part": "abstract"}

Two satellites measure the height of the sea at 508 places around Antarctica, and we want the height everywhere in between, with an honest error bar. A Gaussian process gives us both. It can also be written in four ways that look like four unrelated methods, and all four return the same map and the same score.
[Part 1](#gp-start) has the data and the idea, [Part 2](#gp-start-forms) computes the answer four ways, [Part 3](#gp-start-cheap) shows what each way makes cheap and what breaks it, and [the reference](#gp-start-reference) has the words, symbols and checks. Every snippet was run on these data.

+++

(gp-start-problem)=
## The problem

A radar altimeter measures the height of the sea straight below the satellite, and nowhere else. So after ten days of flying we have thin lines of readings with wide gaps between them, and most uses of sea level (currents, eddies, heat content) need the height in the gaps too. We could join the readings with straight lines, but a straight line does not know how far to trust a reading, or how unsure to be halfway between two of them.

### Running example: A ring of ocean around Antarctica

At 57.5° south there is no land. You can sail around the planet on that latitude and never meet a coast, and the water does exactly that: this is where the Antarctic Circumpolar Current flows. So one line of latitude gives us a closed ring of open ocean, 21,522 km long.

Two satellites cross this ring all the time. Jason-3 and Sentinel-6 fly the same kind of orbit, one shifted against the other so that their tracks interleave, and both repeat it every 9.9 days. In that time each of them crosses the ring at 254 places. Press play to watch them do it.

::::{figure}
:label: fig-gp-start-ring

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "ring",
  "alt": "The Southern Ocean seen from above the South Pole, with 508 satellite readings of sea level arriving over ten days along the ring at 57.5 degrees south"
}
:::

The Southern Ocean from above the pole. Each dot is one crossing of the ring, and its distance from the ring is the height of the sea there, compared with its mean over many years: outside is higher, inside is lower. Notice that neighbouring dots tend to agree, and that the sea is much rougher in some parts than in others.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Readings, half from each satellite | $N$ | 508 | — |
| Length of the ring | $L$ | 21,522 | km |
| Distance between two neighbouring readings | $\Delta$ | 42.4 | km |
| Largest distance of a reading from an even grid |  | 0.47 | km |
| Time covered, from 5 February 2024 |  | 9.9 | days |
| Typical time between two neighbouring readings (median) |  | 2.7 | days |
| Mean of the readings, which we subtract |  | 9.2 | cm |
| Standard deviation of the readings |  | 9.5 | cm |
| Lowest and highest reading, before we subtract the mean |  | −27.0, 43.8 | cm |

What we call height here is the {term}`sea level anomaly <Sea level anomaly>`. The readings are the unfiltered along-track heights of the Copernicus Marine Service [@cmems_l3_sla], which anyone can download without an account.

We picked this latitude with some care. The tracks that go north and the tracks that go south cross at 57.477° exactly halfway between each other, so the 508 places are evenly spaced, and the ring closes on itself with no gap. That is the one setting where all four forms work exactly. Real data are rarely this kind to us, and [Part 3](#gp-start-cheap) is about what happens when they are not.

:::{dropdown} Code: download the two satellites and find where they cross the ring

```python
import re
import urllib.request
from pathlib import Path

import netCDF4
import numpy as np

STORE = "https://s3.waw3-1.cloudferro.com/mdl-native-07"
PRODUCT = "native/SEALEVEL_GLO_PHY_L3_MY_008_062/cmems_obs-sl_glo_phy-ssh_my_{}-l3-duacs_PT1S_202411/2024/02/"
LATITUDE = -57.477
START, DAYS = np.datetime64("2024-02-05"), 9.9156  # one repeat cycle


# user
# one satellite's crossings of the ring: longitude (°), height (cm)
# str → (crossing, 2)
def crossings(satellite: str, folder: Path = Path("altimetry")) -> np.ndarray:
    folder.mkdir(exist_ok=True)
    listing = f"{STORE}?list-type=2&prefix={PRODUCT.format(satellite)}"
    keys = re.findall(
        r"<Key>(.*?)</Key>", urllib.request.urlopen(listing).read().decode()
    )
    rows = []
    for key in sorted(keys)[3:15]:  # 4 to 15 February
        file = folder / Path(key).name
        if not file.exists():
            urllib.request.urlretrieve(f"{STORE}/{key}", file)
        with netCDF4.Dataset(file) as day:
            names = ("time", "latitude", "longitude", "sla_unfiltered")
            rows.append(
                np.stack([np.ma.filled(day[n][:].astype(float), np.nan) for n in names])
            )
    time, lat, lon, height = np.concatenate(rows, axis=1)
    # two readings one second apart, on either side of the ring
    k = np.flatnonzero(
        (np.diff(np.sign(lat - LATITUDE)) != 0) & (np.diff(time) * 86400 < 3)
    )
    w = (LATITUDE - lat[k]) / (lat[k + 1] - lat[k])
    since = time[k] - (START - np.datetime64("1950-01-01")).astype(float)
    turn = (lon[k + 1] - lon[k] + 180) % 360 - 180
    there = np.stack(
        [
            (lon[k] + w * turn) % 360,
            100 * (height[k] + w * (height[k + 1] - height[k])),
        ],
        axis=1,
    )
    return there[(since >= 0) & (since < DAYS) & np.isfinite(there[:, 1])]
```

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

RING = 2 * np.pi * 6371.0 * np.cos(np.radians(LATITUDE))  # km, once round
N_obs = 508

pair = np.concatenate([crossings("j3n"), crossings("s6a-lr")])
# where the even grid starts, in degrees east
offset = (
    np.degrees(np.angle(np.exp(1j * np.radians(pair[:, 0] * N_obs)).mean())) / N_obs
)
cell = np.round((pair[:, 0] - offset) * N_obs / 360).astype(int) % N_obs
height = np.full(N_obs, np.nan)
height[cell] = pair[:, 1]
mean_height = height.mean()

# x_n = n Δ, Δ = 42.4 km
# (N_obs, 1)
place = jnp.arange(N_obs)[:, None] * RING / N_obs
# y, the heights minus their mean
# (N_obs,)
y = jnp.asarray(height - mean_height)
```
:::

(gp-start-idea)=
## The idea

**ELI5: how can we know the height of the sea where nobody measured it?** Imagine that a tide gauge tells you the water is 14 cm **higher than usual**. You would bet that the water one street away is high too, and you would not bet anything on a harbour on the other side of the ocean. A Gaussian process is that bet with numbers. It says how strongly two places move **together**, depending on how far apart they are, and everything else follows from it: the best guess, the error bar, and even a grade for the bet itself.

Let's try it with only two places on the ring, A and B. Before anyone measures, both heights are unknown, and we only know that they vary by about 9 cm and that they are related. Then a satellite reads A.

::::{figure}
:label: fig-gp-start-pair

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "pair",
  "alt": "Left: the plausible pairs of heights at two places, an ellipse that is cut where place A was read. Right: what we believe about place B before and after the reading"
}
:::

Move A and B apart, and change the reading. On the left, the ellipse holds the pairs of heights that the model finds plausible, and the reading cuts it at one height for A. The cut is what we then believe about B, on the right. When the two places are close, the ellipse is thin and the reading tells us a lot. When they are 300 km apart it is round, and we learn almost nothing.
::::

That cut is all there is to it. A {term}`Gaussian process <Gaussian process>` does the same with every place on the ring at once, so each reading pulls the map towards itself and narrows the band around it. Add some readings and watch.

::::{figure}
:label: fig-gp-start-taps

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "taps",
  "alt": "A 1,000 km stretch of the ring where readings are added one at a time, with the best guess, its band of two standard deviations and a few curves drawn from the model"
}
:::

A stretch of the ring with 24 of our readings. Tap a circle at the bottom to add that reading. The thin curves are drawn from the model, and each one is a sea that agrees with the readings so far. The best guess is their average, and the band holds about 95 % of them.
::::

### One idea, four inventions

Now imagine that four colleagues each get the 508 readings, and each makes the map in their own way.

- The first writes down, for **every pair** of places, how strongly they move together. This gives a table of 508 × 508 numbers, and then one large system of equations to solve.
- The second only asks how each place depends on **its neighbours**, and writes down almost nothing but zeros.
- The third splits the sea level into **waves**, long ones and short ones, and treats every wave on its own.
- The fourth **walks** along the ring, keeps a short note of the height and the slope under their feet, and corrects the note at every reading.

They look like four different methods, and historically they are. Mining engineers and oceanographers found the first one, and called it kriging [@matheron1963] and {term}`optimal interpolation <Optimal interpolation>` [@bretherton1976]. In fact, the daily sea level maps that most of us download are made that way [@taburet2019]. The second comes from spatial statistics [@lindgren2011spde], the third from the study of random fields [@whittle1954], and the fourth from tracking and control, where it is the Kalman filter [@kalman1960]. However, all of them compute with the same Gaussian. On our ring the four colleagues return the same map to within a hundred-millionth of a centimetre, and the same score to 13 digits, which we show in [Part 2](#gp-start-solved).

So what is the point of having four? The time they need, and the kind of data they can take. We need four assumptions to get there: 1) the sea level is one Gaussian process with a kernel that only looks at distance, 2) the errors of the readings are independent and Gaussian, 3) the ocean stands still for ten days, and 4) the readings are evenly spaced all the way round. All four forms share the first three. What sets them apart is which part of the first and the last one they make use of, and that is also where their speed comes from.

:::{prf:algorithm} From readings to a map, in any form
:label: gp-start-alg-method

**Input:** places $\vect{x}$ and readings $\vect{y}$ with their mean subtracted, a kernel, and a guess of its settings $\gvect{\theta}$.

1. Say how heights vary together before any reading: the prior ([Step 1](#gp-start-step-1)).
2. Say how a reading scatters around the height ([Step 2](#gp-start-step-2)).
3. Score the settings on the readings, and change them until the score is best ([Step 3](#gp-start-step-3)).
4. Condition on the readings in the form that makes it cheap: moment ([Step 4](#gp-start-step-4)), precision ([Step 6](#gp-start-step-6)), spectral ([Step 7](#gp-start-step-7)) or state space ([Step 8](#gp-start-step-8)).

**Output:** a best guess and a standard deviation at every place, and the score.
:::

(gp-start-model)=
## The model

The model has two sentences: one about the ocean, and one about the instrument. After that we only apply the rules of probability.

:::{prf:assumption} One smooth, stationary sea
:label: gp-start-a1
:enumerator: A1

Let's assume the height $f$ along the ring is a {term}`Gaussian process <Gaussian process>` with mean zero, and that two heights are related only through the distance $d$ between them. We use the Matérn-3/2 {term}`kernel <Kernel>`, whose curves have a slope everywhere but bend freely. That is about right for sea level at these scales, since a slope of the sea surface is a current, and a current does not jump.

$$
f \sim \mathcal{GP}(0, k_\theta)
$$

$$
k_\theta(d) = \sigma^2 \left( 1 + \frac{\sqrt{3} d}{\ell} \right) \exp\left( -\frac{\sqrt{3} d}{\ell} \right)
$$ (gp-start-eq-kernel)
:::

:::{aside}
**A1 breaks** where the sea is much rougher in one region than in another, as it is here just west of the Drake Passage. Then let the settings change from place to place.
:::

:::{prf:assumption} Independent Gaussian noise
:label: gp-start-a2
:enumerator: A2

Let's also assume that each reading is the height at its place plus an error, and that the errors are Gaussian, equally large, and do not know about each other.

$$
y_n = f(x_n) + \varepsilon_n
$$

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2)
$$
:::

:::{aside}
**A2 breaks** when errors come in groups, for example an orbit error that lifts a whole pass, or when a few readings are plainly wrong. Then give the pass its own offset, or use a likelihood with heavier tails ([moment form, Part 3](#gp-moment-sites)).
:::

:::{prf:assumption} The ocean stands still for ten days
:label: gp-start-a3
:enumerator: A3

Furthermore, we treat all readings as if they were taken on the same day, although two neighbours can be days apart. Eddies in this ocean live for weeks, so the picture changes over ten days, but not beyond recognition.

$$
f(x, t) = f(x)
$$
:::

:::{aside}
**A3 breaks** first of the four, and we can measure it: [Step 11](#gp-start-step-11) checks the map against five other satellites. The remedy is a kernel in space and time.
:::

:::{prf:assumption} Evenly spaced readings, all the way round
:label: gp-start-a4
:enumerator: A4

Lastly, the places divide the ring into $N$ equal steps, with no reading missing.

$$
x_n = n \Delta
$$

$$
\Delta = \frac{L}{N}
$$
:::

:::{aside}
**A4 breaks** with one missing reading or one more satellite. Then only the spectral form is lost; the other three go on ([Step 11](#gp-start-step-11)).
:::

(gp-start-step-1)=
### Step 1: The kernel says how heights vary together

Uses [A1](#gp-start-a1).

A Gaussian process sounds like a large object, but we only ever meet it at a finite number of places. There it is an ordinary Gaussian, and the kernel fills in its covariance matrix, one pair of places at a time, so we will have:

$$
\vect{f} \sim \mathcal{N}(\vect{0}, \mat{K})
$$ (gp-start-eq-prior)

$$
K_{ij} = \sum_{r = -1}^{1} k_\theta(\vert x_i - x_j + r L \vert)
$$

where $\vect{f} \in \mathbb{R}^{N}$ holds the heights at the $N$ places and $\mat{K} \in \mathbb{R}^{N \times N}$ is the table of the first colleague. The sum is there because we are on a ring: two places are neighbours the short way round or the long way round, so we add the copies of the kernel from one turn before and one turn after. (The true sum never ends, but the next copy is smaller than $e^{-700}$, so three are plenty.)

The kernel has two {term}`hyperparameters <Hyperparameters>`. $\sigma$ is how large the bumps are, and the {term}`lengthscale <Lengthscale>` $\ell$ is how wide they are. With $\sigma = 9.2$ cm and $\ell = 75.5$ km, two neighbouring places (42.4 km apart) have a correlation of 0.75, and at 300 km there is less than 0.01 left.

:::{dropdown} Code: the kernel on a ring, and the prior

```python
import kernellib as kl
import pyrox_gp as px


# user
# k(d) = Σ_j k_line(d + jL), j = −1, 0, 1: the line, wrapped round the ring
class RingKernel(kl.AbstractKernel):
    line: kl.AbstractKernel
    length: float

    def __call__(self, X1, X2):
        return sum(self.line(X1 + turn * self.length, X2) for turn in (-1, 0, 1))


variance, lengthscale, noise_var = 9.2**2, 75.5, 2.16**2  # cm², km, cm²
# today (kernellib)
# k_line(d) = σ² (1 + √3 d/ℓ) exp(−√3 d/ℓ)
matern = kl.Matern(nu=1.5, variance=variance, lengthscale=lengthscale)
# today (pyrox-gp)
# f ~ 𝒩(0, K), K_ij = k(x_i − x_j)
sea = px.GPPrior(RingKernel(matern, RING), place, jitter=0.0)
```
:::

(gp-start-step-2)=
### Step 2: The reading adds noise

Uses [A2](#gp-start-a2) and [A3](#gp-start-a3).

Heights and errors are both Gaussian and independent of each other, so their variances add up:

$$
\vect{y} \sim \mathcal{N}(\vect{0}, \mat{K} + \sigma_\varepsilon^2 \mat{I})
$$ (gp-start-eq-evidence)

The noise $\sigma_\varepsilon$ is 2.2 cm here. It holds the error of the instrument, but also anything else that the model cannot explain, such as bumps much smaller than our 42 km steps and whatever moved during the ten days ([A3](#gp-start-a3)).

(gp-start-step-3)=
### Step 3: Condition, and score the settings

Now we want two things. The first is the {term}`posterior <Posterior>`, which is the best guess and the error bar at any place $x_*$ given all of the readings. This is the cut through the ellipse from [the figure above](#fig-gp-start-pair), but in 509 dimensions, and the rule for cutting a Gaussian gives:

$$
\mu_* = \vect{k}_*^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}
$$ (gp-start-eq-mean)

$$
v_* = \sigma^2 - \vect{k}_*^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{k}_*
$$ (gp-start-eq-var)

where $\vect{k}_* \in \mathbb{R}^{N}$ is the covariance between the height at $x_*$ and the heights at the $N$ places. So the best guess is a weighted sum of the readings, and the variance is what we had at first minus what the readings told us. Notice that $\vect{y}$ is not in the second equation: how sure we are depends on where we measured, and not on what we found there.

We can check it by hand with one reading. Say we read 14 cm at A, and B is one step away. Then $\mu_* = 0.746 \times 84.6 / (84.6 + 4.7) \times 14 = 9.9$ cm, and $v_* = 84.6 - 63.1^2 / 89.3 = 40$ cm², so B is 9.9 cm, give or take 6.3 cm. This is what the figure shows when it opens.

The second thing is a grade for the settings, because so far we only guessed $\gvect{\theta} = (\sigma, \ell, \sigma_\varepsilon)$. The {term}`marginal likelihood <Marginal likelihood>` is how probable the model found our readings before it saw them, and it is the density of the Gaussian in [Step 2](#gp-start-step-2):

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \vect{y}^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y} - \frac{1}{2} \log \vert \mat{K} + \sigma_\varepsilon^2 \mat{I} \vert - \frac{N}{2} \log 2\pi
$$ (gp-start-eq-score)

The first term is the misfit, which is large when the readings surprise the model. The second one charges for flexibility: a model that can draw any curve is not surprised by anything, but it has to spread its bets, so it pays here. The last term is a constant (−467 for us). A good model fits the readings without being able to fit everything. Try to find it yourself.

::::{figure}
:label: fig-gp-start-dials

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "dials",
  "alt": "Three sliders for the settings of the model, the curve that they give along a stretch of the ring, and two bars for the misfit and the flexibility that make up the score"
}
:::

Move the three settings and try to beat the best score. A short lengthscale fits every wiggle, and a long one with a lot of noise ignores them. The bars are the first two terms of [the score](#gp-start-eq-score), and shorter bars are better. The plot shows a stretch of the ring, but the score uses all 508 readings.
::::

The best settings are 9.2 cm, 75.5 km and 2.16 cm, with a score of −1674.98. Choosing them this way is called {term}`ML-II <ML-II>`. It is the simplest choice, and it pretends that we know the settings exactly, which the four [walkthroughs](#gp-start-walkthroughs) do not.

As seen above, both the map and the score need the same two things: a solve with $\mat{K} + \sigma_\varepsilon^2 \mat{I}$, and its log-determinant. **Every form in this tutorial is a different way to get those two.**

(gp-start-map)=
## The four forms on one map

| Form | What it writes down | Numbers stored for our ring | How it solves | Derived in |
|:--|:--|--:|:--|:--|
| Moment | the covariance of every pair, $\mat{K}$ | 258,064 | a dense Cholesky factor | [Step 4](#gp-start-step-4) |
| Precision | how each place depends on its neighbours, $\gmat{\Lambda}$ | 3,556 | a sparse Cholesky factor | [Steps 5 and 6](#gp-start-step-5) |
| Spectral | the variance of each wave, $\gvect{\gamma}$ | 508 | an FFT and a division | [Step 7](#gp-start-step-7) |
| State space | how the height and the slope move in one step, $\mat{A}$ and $\mat{Q}$ | 8 | a walk around the ring and back | [Steps 5](#gp-start-step-5) and [8](#gp-start-step-8) |

The eight numbers of the state-space form are the same at every step because the readings are evenly spaced. If they are not, there are eight per step.

(gp-start-which)=
## Which one to use

| Your data | Use | Why |
|:--|:--|:--|
| Up to a few thousand readings, anywhere, with any kernel | Moment | nothing to set up, and nothing to break |
| A map with a lot of places, and a rough (Matérn) field | Precision | only neighbours are stored, also in two dimensions |
| A complete, even grid on a ring, or a very smooth field | Spectral | every wave is solved on its own |
| A long series in time or along a line, with a Matérn kernel | State space | one short note instead of the whole record |

[Part 3](#gp-start-cheap) has the measured times behind this table, and [a figure](#fig-gp-start-choose) where you can describe your own data.

(gp-start-walkthroughs)=
## Where each form goes next

This tutorial fixes the settings and keeps the noise Gaussian, so that nothing distracts from the four forms. Each form also has a walkthrough that drops both simplifications, with another real problem:

- **[Moment](#gp-moment)**: temperature at 149 weather stations in Spain, which lie wherever people built them
- **[Precision](#gp-precision)**: a satellite map of sea surface temperature with clouds in it
- **[Spectral](#gp-spectral)**: sea level in the tropical Pacific, where the field is smooth
- **[State space](#gp-state-space)**: forty years of the Florida Current, one number per day
