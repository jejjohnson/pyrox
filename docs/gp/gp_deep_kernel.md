---
title: "12.2 · Kernel: let a network find the inputs"
subtitle: "Gaussian processes · the prior: m and k"
short_title: "12.2 Kernel: learned inputs"
description: "How warm is the sea 400 m below the surface, where the warm Brazil Current meets the cold water from Antarctica? A Gaussian process needs to know which places are alike, and a small neural network can learn this. The evidence loves the network, and hidden floats show that it has only learned the readings by heart. Why this happens, what helps, and why seven inputs with one length each are so hard to beat."
label: "gp-deep-kernel"
date: "2026-12-27"
keywords: ["Gaussian processes", "deep kernel learning", "neural networks", "marginal likelihood", "overfitting", "spectral normalisation", "SNGP", "bi-Lipschitz", "last layer", "Argo", "sea level", "Brazil Current", "pyrox"]
abbreviations:
  GP: Gaussian process
  SNGP: spectral-normalised neural Gaussian process
---

+++ {"part": "abstract"}

A kernel says which places are alike. Until now we have chosen the inputs that it looks at ourselves: longitude, latitude, time. On this page a neural network chooses them. Our readings are temperatures at 400 m depth from Argo floats off Argentina, where warm and cold water meet, and the inputs are the place, the day, the depth of the sea floor and the sea level that satellites measure. The evidence says that the network is wonderful. Eighty floats that nobody has shown to it say that it isn't. We find out why the evidence is fooled, and we look at what helps. In the end seven lengths, without any network, are nearly as good as the best networks that we could make.

+++

(gp-deep-kernel-problem)=
## The problem

A Gaussian process (GP) guesses a value from readings that are alike. What "alike" means is the job of the kernel, and most kernels do it in the same way: they look at the distance between two inputs. Close means alike. So everything depends on the inputs. Two places that are 50 km apart can have very different water, if there is a front between them. And two eddies that are 500 km apart can be nearly the same.

There are two ways out:

- **You pick the inputs.** You know the physics, so you give the kernel a number that tells the two kinds of water apart.
- **A network finds them.** You give everything you have to a neural network, it makes two new numbers out of it, and the kernel measures distances between those. This is called a {term}`deep kernel <Deep kernel>` [@snoek2015; @wilson2016].

The second one asks nothing from you. And we even have a way to train it: the evidence, which on [all pages before](#gp-mean-step-3) has chosen our settings without a validation set. **Does it still protect us if there are 4,802 settings and not five?**

### Running example: Warm or cold, 400 m down?

Off Argentina two currents run into each other. The Brazil Current comes from the north and is warm. The Malvinas Current comes from Antarctica and is cold. Where they meet, near 38° S, is one of the sharpest fronts of the ocean [@gordon1989], and it throws off warm and cold eddies in all directions. At 400 m the water has 4 °C on one side and 12 to 16 °C on the other.

A satellite can't see the water at 400 m. But it can see the sea level. Warm water takes more space than cold water, so the sea is higher where it is warm, by more than a metre here. The floats of the Argo program measure the temperature itself, but there are only a few of them at a time. **So: how warm is it 400 m down, at a place without a float?**

::::{figure}
:label: fig-gp-deep-kernel-data

:::{anywidget} figures/deep_kernel.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "On the left a map of the sea off Uruguay and Argentina with 1,500 profiles. North of about 38 degrees south they are mostly warm, 10 to 16 degrees at 400 metres, and south of it mostly around 4 degrees, with warm ones in between. On the right the temperature against the sea level: about 4 degrees below 0.2 metres, then it rises to 16 degrees at 1 metre"
}
:::

The real data. Go through the inputs: only one of them nearly tells the answer on its own.
::::

| Our readings | |
|:--|:--|
| Profiles | 7,403 from 319 floats, 2010 to 2024 |
| $y$ | temperature at 400 dbar (about 400 m), °C |
| $\vect{x}$ | seven raw inputs: longitude, latitude, sea level, depth of the sea floor, the season (as cosine and sine) and the year |
| **Hidden** | 80 whole floats with 1,687 profiles. No fit sees them |
| For choices | 40 more floats with 1,069 profiles, when we have to choose something |
| What a fit can have | up to 4,647 profiles of the other 199 floats |

**Hide whole floats, not single profiles.** A float comes up every ten days, and it drifts with its eddy. So the profile before and the one after nearly tell you the hidden one, and any model would look good.

**The sea level isn't completely independent.** The satellites only measure how the sea level changes. The average, which is added to it, was made with drifting buoys and with Argo floats too. So a small part of the answer has already been in the input. This helps all models on this page in the same way.

:::{dropdown} Code: the floats, and the sea level above them

Two public stores without a login. It downloads about 330 files of floats and the sea level of the box, in one and a half minutes. To keep it short, this version has only four inputs: longitude, latitude, sea level and the day. It also keeps a few more profiles (7,642), because the fits of this page are stricter with the flags.

```python
import gzip
import io
import json
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import netCDF4
import numcodecs
import numpy as np
import pandas as pd

ARGO = "https://argo-gdac-sandbox.s3.eu-west-3.amazonaws.com/pub"
SEA = (
    "https://s3.waw3-1.cloudferro.com/mdl-arco-geo-045/arco/SEALEVEL_GLO_PHY_L4_MY_008_047/"
    "cmems_obs-sl_glo_phy-ssh_my_allsat-l4-duacs-0.125deg_P1D_202411/geoChunked.zarr/adt/"
)
WEST, EAST, SOUTH, NORTH = -60, -46, -45, -33
since_1950 = lambda day: (np.datetime64(day) - np.datetime64("1950-01-01")).astype(int)
FIRST, LAST = since_1950("2010-01-01"), since_1950("2025-01-01")
read = lambda url: urllib.request.urlopen(url, timeout=120).read()


# one float: its number, and place, day and temperature at 400 dbar of each profile
def profiles(folder):
    number, rows = folder.split("/")[1], []
    with netCDF4.Dataset("m", memory=read(f"{ARGO}/dac/{folder}/{number}_prof.nc")) as f:
        get = lambda name: np.ma.filled(f[name][:].astype(float), np.nan)
        flag = lambda name: np.ma.filled(f[name][:], b"9").astype(str)
        plain, best = (
            (get(p), get(t), flag(p + "_QC"), flag(t + "_QC"))
            for p, t in (("PRES", "TEMP"), ("PRES_ADJUSTED", "TEMP_ADJUSTED"))
        )
        checked, cycle, up = flag("DATA_MODE") != "R", get("CYCLE_NUMBER"), flag("DIRECTION") == "A"
        where = np.stack([get("LONGITUDE"), get("LATITUDE"), get("JULD")], axis=1)
        fine = np.isin(flag("POSITION_QC"), ["1", "2"]) & up
        for i in np.flatnonzero(np.diff(cycle, prepend=-9) != 0):  # one profile a cycle
            p, t, p_flag, t_flag = (v[i] for v in (best if checked[i] else plain))
            ok = np.isin(p_flag, ["1", "2"]) & np.isin(t_flag, ["1", "2"])
            p, t = np.sort(p[ok]), t[ok][np.argsort(p[ok])]
            j = np.searchsorted(p, 400)
            if fine[i] and 0 < j < len(p) and p[j - 1] > 340 and p[j] < 460:
                rows.append((int(number), *where[i], np.interp(400, p, t)))
    return rows


names = ["file", "date", "latitude", "longitude"]
index = io.BytesIO(gzip.decompress(read(f"{ARGO}/idx/ar_index_global_prof.txt.gz")))
index = pd.read_csv(index, comment="#", usecols=names).dropna()
inside = index["date"].between(2010e10, 2025e10) & index["latitude"].between(SOUTH, NORTH)
inside &= index["longitude"].between(WEST, EAST)
folders = sorted({f.split("/profiles/")[0] for f in index["file"][inside]})
with ProcessPoolExecutor(8) as pool:
    table = pd.DataFrame(sum(pool.map(profiles, folders), []))
table.columns = ["float", "lon", "lat", "day", "celsius"]
box = table["lon"].between(WEST, EAST) & table["lat"].between(SOUTH, NORTH)
table = table[box & table["day"].between(FIRST, LAST)].reset_index(drop=True)

# the sea level at the nearest cell and the same day, from blocks of 2,264 days × 16 × 8 cells
about, size = json.loads(read(SEA + ".zarray")), np.array([2264, 16, 8])
cell = np.stack(
    [
        table["day"] - since_1950("1993-01-01"),
        (table["lat"] + 90) * 8,
        (table["lon"] + 180) * 8,
    ],
    axis=1,
).astype(int)


def block(key):
    try:
        raw = read(SEA + ".".join(map(str, key)))
    except urllib.error.HTTPError:  # only land
        return np.full(size, np.nan)
    values = np.frombuffer(numcodecs.get_codec(about["compressor"]).decode(raw), "<i4")
    return np.where(values == about["fill_value"], np.nan, values * 1e-4).reshape(size)


keys, which = np.unique(cell // size, axis=0, return_inverse=True)
with ThreadPoolExecutor(12) as pool:
    blocks = list(pool.map(block, keys))
table["level"] = [blocks[k][tuple(c)] for k, c in zip(which, cell % size)]
table = table.dropna()
```
:::

(gp-deep-kernel-idea)=
## The idea

**ELI5: the friend who sorts the photos.** You have 200 photos of mushrooms, and on the back of each somebody wrote if it is poisonous. You ask a friend to put them on a table, alike next to alike, so that you can look up a new mushroom later. If the friend sorts by colour and shape, then this works. But your friend is smart and wants to please you. So he first sorts by looks, and then he turns the photos around, reads the back, and moves each one that doesn't fit to where it should be. The table looks perfect. Then you bring a new photo, with nothing on the back. He puts it where it belongs by its looks, and tells you that he is absolutely sure.

The network is this friend. The evidence asks "are the neighbours on the table alike?", and the answer is yes. **It doesn't ask how the friend knew.** With five settings he can't cheat, because five numbers are not enough to remember 200 photos. With 4,802 they are.

:::{prf:algorithm} A deep kernel that you can trust
:label: gp-deep-kernel-alg

**Input:** readings $\vect{y}$, raw inputs $\mat{X}$, a kernel $k$, a network $g_{\gvect{\theta}}$, and whole groups of readings to hide.

1. Fit the plain model first: one length for each raw input ([Step 1](#gp-deep-kernel-step-1)). Score it on the hidden groups. This is the number to beat.
2. Put the network after these lengths, so that it starts as the plain model, and limit how much it may change a distance ([Step 6](#gp-deep-kernel-step-6)).
3. Climb the evidence. If there are many readings, write the kernel as a regression on $M$ waves ([Step 5](#gp-deep-kernel-step-5)).
4. **Choose the limit, and when to stop, with hidden groups and not with the evidence** ([Step 2](#gp-deep-kernel-step-2) says why).
5. Do it again with other first weights. If the maps differ, then the network doesn't know.

**Output:** a kernel on learned inputs, or the plain model, if it is still the better one.
:::

(gp-deep-kernel-model)=
## The model

:::{prf:assumption} The kernel only sees $\vect{z}$
:label: gp-deep-kernel-a1
:enumerator: A1

$$
y = m + f(\vect{z}) + \varepsilon, \qquad \vect{z} = g_{\gvect{\theta}}(\vect{x}), \qquad f \sim \mathcal{GP}(0, v k), \qquad \varepsilon \sim \mathcal{N}(0, v r)
$$ (gp-deep-kernel-eq-model)

$k$ is a Matérn-5/2 with size one and reach one, $v$ is the size (a variance) and $r$ says how large the noise is compared to it. So two profiles are alike if, and only if, $g_{\gvect{\theta}}$ puts them next to each other.
:::

:::{aside}
**A1 breaks** if $g$ puts things together that are different, for example water it has never seen and water that it knows.
:::

:::{prf:assumption} Floats are independent
:label: gp-deep-kernel-a2
:enumerator: A2

Given $f$, the errors $\varepsilon$ of two profiles have nothing to do with each other, also if they come from the same float.
:::

:::{aside}
**A2 breaks** a bit: the same eddy is there again after ten days. The fits don't know this, the hidden floats do.
:::

:::{prf:assumption} The evidence can choose the settings
:label: gp-deep-kernel-a3
:enumerator: A3

The settings $\gvect{\theta}$ with the highest evidence are also good for readings that we haven't seen.
:::

:::{aside}
**A3 breaks** if there are many settings. This is what the page is about.
:::

**About the symbols.** On the [page before](#gp-mean) $\mat{A}$ was the covariance of the readings next to a trend. Here the trend is only one number $m$, and we split $\mat{A} = v \mat{C}$ with $\mat{C}$ for $\mat{K}_{ZZ} + r \mat{I}$, because then the size $v$ can be found without a search. $\mat{Z}$ has the learned inputs of all readings in its rows.

(gp-deep-kernel-step-1)=
### Step 1: The inputs are part of the kernel

Uses [A1](#gp-deep-kernel-a1).

For any function $g$ and any kernel $k$

$$
k_{\gvect{\theta}}(\vect{x}, \vect{x}') = k \left( g_{\gvect{\theta}}(\vect{x}), \, g_{\gvect{\theta}}(\vect{x}') \right)
$$ (gp-deep-kernel-eq-kernel)

is a kernel again. Why? A kernel is valid if all its matrices are valid covariances, and the matrix here is just the matrix of $k$ at the points $\vect{z}$. So $g$ can be anything, also a network with kinks and jumps. The kernel tutorials have [five such maps](https://jejjohnson.github.io/kernellib/kern-input/) that you write down by hand.

The simplest one stretches each input by its own number, $z_d = x_d / \ell_d$. You know this as "one length for each input" (in the books it is called automatic relevance determination). A long $\ell_d$ says "this input doesn't matter". We compare three choices of $g$, and one that comes in [Step 6](#gp-deep-kernel-step-6):

| Name | $g$ | Settings in $g$ |
|:--|:--|--:|
| **Plain** | a length for each of the seven inputs | 7 |
| **Picked** | a length for sea level, longitude and latitude, the rest is thrown away | 3 |
| **Free** | a network from 7 numbers to 64, to 64, to 2 | 4,802 |
| **Held** | the plain lengths, then a network that may only change distances by a little | 1,447 |

"Picked" is what an oceanographer would do. With 200 profiles, in the middle of ten draws, this is what they give:

| 200 profiles | Evidence, nats per reading | Hidden floats, nats per reading | Typical error |
|:--|--:|--:|--:|
| **Plain** | −1.62 | **−1.64** | **1.23 °C** |
| **Picked** | −1.63 | −1.65 | 1.25 °C |
| **Held**, $c = 0.1$ | −1.58 | −1.73 | 1.27 °C |
| **Free** | **1.97** | −3,683 | 1.62 °C |

(We always write the evidence per reading, so that it can stand next to a score.) And which inputs matter? With 2,000 profiles the lengths of the plain model are 0.4 to 0.7 m for the sea level, 12 to 18° of longitude, 14 to 20° of latitude, 3 to 5 km for the sea floor, and about a century for the year. In units of how much each input varies, sea level has by far the shortest one. The GP has found the answer of the oceanographer by itself, with seven settings.

:::{dropdown} Code: the plain model and the free network

`kernellib.Warped` is [Eq. %s](#gp-deep-kernel-eq-kernel): a kernel and a function in front of it.

```python
import equinox as eqx
import jax
import jax.numpy as jnp
import kernellib as kl
import optax
import pyrox_gp as gp

jax.config.update("jax_enable_x64", True)

# whole floats are hidden, and everything has mean zero and variance one
rng = np.random.default_rng(0)
floats = rng.permutation(table["float"].unique())
hidden = table["float"].isin(floats[: len(floats) // 4]).to_numpy()
X = table[["lon", "lat", "level", "day"]].to_numpy()
X = (X - X[~hidden].mean(0)) / X[~hidden].std(0)
centre, spread = table["celsius"][~hidden].mean(), table["celsius"][~hidden].std()
y = (table["celsius"].to_numpy() - centre) / spread
seen = rng.permutation(np.flatnonzero(~hidden))[:200]


# the plain way in: one stretch for each input
class Stretch(eqx.Module):
    log_scale: jax.Array

    def __call__(self, x):
        return x * jnp.exp(self.log_scale)


# user
# k(x, x') = v k₀(g(x), g(x')) with a Matérn-5/2 of reach one, and the noise σ²
class Model(eqx.Module):
    g: eqx.Module
    log_size: float
    log_noise: float

    def prior(self, X):
        base = kl.Matern(variance=jnp.exp(2 * self.log_size), lengthscale=1.0, nu=2.5)
        return gp.GPPrior(kl.Warped(base, self.g), X)

    def noise(self):
        return jnp.exp(2 * self.log_noise) + 1e-4


def evidence(model, X, y):
    return model.prior(X).log_marginal(y, model.noise()) / len(y)


# climb the evidence with Adam, and keep the model of every 10th round
@eqx.filter_jit
def climb(model, X, y, rounds=1000, rate=3e-3):
    flex, rest = eqx.partition(model, eqx.is_inexact_array)
    steps = optax.adam(rate)
    loss = lambda flex: -evidence(eqx.combine(flex, rest), X, y)

    def one(state, _):
        flex, memory = state
        change, memory = steps.update(jax.grad(loss)(flex), memory)
        return (optax.apply_updates(flex, change), memory), None

    def ten(state, _):
        state, _ = jax.lax.scan(one, state, length=10)
        return state, state[0]

    state, path = jax.lax.scan(ten, (flex, steps.init(flex)), length=rounds // 10)
    return eqx.combine(state[0], rest), path, rest


# the hidden floats: nats per reading and the typical error, both for °C
def test(model, at):
    posterior = model.prior(X[seen]).condition(y[seen], model.noise())
    mean, var = posterior.predict(X[at])
    e, v = y[at] - mean, var + model.noise()
    nats = -0.5 * (e**2 / v + jnp.log(2 * jnp.pi * v)).mean() - np.log(spread)
    return float(nats), float(spread * jnp.sqrt((e**2).mean()))


size, noise = jnp.array(0.0), jnp.log(jnp.array(0.4))
start = Model(Stretch(jnp.full(4, -1.0)), size, noise)
plain, *_ = climb(start, X[seen], y[seen], rate=0.03)

network = eqx.nn.MLP(4, 2, 64, 2, key=jax.random.key(0))
deep, path, rest = climb(Model(network, size, noise), X[seen], y[seen])
for model in (plain, deep):
    print(float(evidence(model, X[seen], y[seen])) - np.log(spread), test(model, hidden))
```

The plain model gets −1.59 nats per reading, and on the hidden floats also −1.59, with an error of 1.18 °C. The network gets about +1.1, and on the hidden floats about −110, with an error of 1.7 °C. (Another run gives slightly other numbers. In 1,000 rounds even a rounding error grows.)
:::

(gp-deep-kernel-step-2)=
### Step 2: Why the evidence can't see it

Uses [A3](#gp-deep-kernel-a3).

First with one input, so that we can see everything. We only use the sea level $s$ of 40 profiles, and we build the bad friend by hand. The line through the readings, from dot to dot, is a function of $s$, let's call it $\tilde{y}(s)$. We mix it into the input:

$$
g_w(s) = (1 - w) \, s + w \, \tilde{y}(s)
$$ (gp-deep-kernel-eq-cheat)

(both in units of their standard deviation). At $w = 0$ the input is the sea level. At $w = 1$ the input is the answer.

::::{figure}
:label: fig-gp-deep-kernel-warp

:::{anywidget} figures/deep_kernel.mjs
:css: figures/start.css

{
  "figure": "warp",
  "alt": "On the left temperature against sea level with 40 readings, 200 hidden ones and the fit. At first it is a smooth curve with a wide band. If the readings are mixed into the input, the curve goes through every reading and the band becomes thin. On the right the evidence goes up from minus 1.8 to plus 1.8, and the score of the hidden readings falls out of the picture"
}
:::

Computed in your browser: for each mix, the reach and the noise with the highest evidence out of 224. Move the slider to the right.
::::

The honest input gives −1.82 nats per reading, and −2.02 on the hidden ones. With 40 % of the readings in the input the evidence has gone up to −1.31, the hidden score has fallen to −3.3, and the noise from 1.2 to 0.7 °C. At 100 % the evidence is 1.75, the noise is 0.02 °C, and the hidden score is −3,129. **The evidence goes up all the way, and it never warns us.**

Why? We can see it in the formula. The size $v$ has a best value in closed form, $\hat{v} = \frac{1}{N} (\vect{y} - m)^\top \mat{C}^{-1} (\vect{y} - m)$. If we put it back, then

$$
\log p(\vect{y} \mid \gvect{\theta}) = \underbrace{-\frac{N}{2}}_{\text{the fit}} \; \underbrace{- \, \frac{1}{2} \log \det \left( \hat{v} \mat{C} \right) - \frac{N}{2} \log 2 \pi}_{\text{the volume}}
$$ (gp-deep-kernel-eq-volume)

**The fit is always $-N/2$, for every kernel** [@ober2021]. People like to say that the evidence is a balance between a good fit and a simple model. But here there is no balance: a better fit gives nothing at all. The only way to go up is to make the determinant small. And what is this determinant? Take the readings one after the other. Then

$$
\frac{1}{2} \log \det (\hat{v} \mat{C}) = \sum_{n=1}^{N} \log s_n
$$ (gp-deep-kernel-eq-chain)

where $s_n$ is the error bar for reading $n$ if you know the $n - 1$ readings before it. So the evidence asks: can each reading be guessed from the others? It's nearly a test on hidden data. **But it's only a test if $g$ doesn't know the readings.** A network that has seen all of them can put equal temperatures next to each other. Then each reading has a neighbour that tells its value, and all the $s_n$ are tiny.

(gp-deep-kernel-step-3)=
### Step 3: Let the network do it

Uses [Eq. %s](#gp-deep-kernel-eq-kernel) and [Step 2](#gp-deep-kernel-step-2).

Now the real network, with 200 profiles and all seven inputs. We climb the evidence with 1,000 rounds of Adam. The picture shows the two numbers that come out of it for each profile.

::::{figure}
:label: fig-gp-deep-kernel-learned

:::{anywidget} figures/deep_kernel.mjs
:css: figures/start.css

{
  "figure": "learned",
  "alt": "Two clouds of dots in the plane of the two learned numbers, coloured by temperature. At the start warm and cold dots are mixed in both. After 10 rounds both are roughly sorted. After 1,000 rounds the 200 profiles on the left are sorted perfectly, and in the hidden ones on the right there are still wrong dots in between"
}
:::

Computed. Move the slider slowly at the beginning. Both sides get sorted at first. After that only the left one gets better.
::::

In the first 10 rounds the friend does honest work. Before, the nearest dot had a temperature that was more than 2 °C different, on both sides. Now it is 0.5 °C on the left and 0.7 °C on the right, so the network has found something that is true, also for floats that it doesn't know. The hidden score is −1.82, not far from the plain model with −1.64.

Then the cheating begins. The right side stays where it is, between 0.7 and 0.8 °C, but the left one goes on: 0.22 °C after 50 rounds, 0.10 °C after 1,000. The noise follows it, from 0.95 °C to 0.19 °C and to 0.012 °C. And the hidden score goes from −1.8 to −21 and to −1,883. Only 6 % of the hidden profiles are then inside of their 95 % band.

Look at the typical error too: 1.85 °C at the end, against 1.23 °C for the plain model. This is worse, but no disaster. **The forecasts are a bit wrong, and the error bars are wrong by a factor of 100.** If you only look at the error, then you miss most of it.

(gp-deep-kernel-step-4)=
### Step 4: More readings?

Uses [Step 3](#gp-deep-kernel-step-3).

A network needs a lot of data, everybody says this. So maybe 200 profiles are just too few. We go from 50 to 2,000, and for each number we draw the profiles and the first weights of the network again, ten times (five times for 1,000 and three times for 2,000).

::::{figure}
:label: fig-gp-deep-kernel-grow

:::{anywidget} figures/deep_kernel.mjs
:css: figures/start.css

{
  "figure": "grow",
  "alt": "Two plots against the number of profiles from 50 to 2,000. On the left the evidence per reading: the free network is far above all others and comes down slowly, the other three are together near minus 1.6. On the right the score on hidden floats, on a logarithmic axis: the free network is far below all others, the other three are together near minus 1.6"
}
:::

Computed. Left and right have the opposite order. That's the whole problem in one picture.
::::

| Hidden floats, nats per reading | 50 | 200 | 500 | 1,000 | 2,000 |
|:--|--:|--:|--:|--:|--:|
| Plain | −1.86 | **−1.64** | **−1.58** | **−1.56** | **−1.55** |
| Picked | **−1.77** | −1.65 | −1.61 | −1.60 | −1.59 |
| Held, $c = 0.1$ | −2.11 | −1.73 | −1.59 | −1.57 | −1.55 |
| Free | −1,044 | −3,683 | −1,291 | −285 | −43 |
| *Free, its evidence* | *2.06* | *1.97* | *1.47* | *0.89* | *0.05* |

- **More readings help the free network, but not enough.** The evidence comes down, since 2,000 readings are harder to remember. But also with 2,000 it finds a noise of 0.17 °C, and it isn't better than the plain model in a single one of our fits.
- **With 50 profiles the inputs of the oceanographer win**, in 9 of 10 draws. Three lengths are easier to find than seven. With 200 it is a draw, and from 500 on the plain model wins every time.
- For the plain model the evidence and the hidden score say nearly the same, −1.62 and −1.64. With few settings it is a judge that you can trust.

(gp-deep-kernel-step-5)=
### Step 5: A Gaussian process on the last layer

Uses [Eq. %s](#gp-deep-kernel-eq-kernel).

With all 4,647 profiles the exact way needs a matrix of 4,647 × 4,647 in each round. This is where the *last layer* comes in. We have seen that a kernel is close to a [regression on random waves](#gp-features-step-2). So we send $\vect{z}$ through $M$ waves $\gvect{\phi}$, and

$$
y_n = m + \gvect{\phi}(\vect{z}_n)^\top \vect{w} + \varepsilon_n, \qquad \vect{w} \sim \mathcal{N}(\vect{0}, v \mat{I})
$$ (gp-deep-kernel-eq-last)

Look at it from the other side: this is a neural network. $g$ are its hidden layers, the waves are one more layer whose weights are never trained, and $\vect{w}$ is the last layer. The only difference to a normal network is that $\vect{w}$ has a prior and we do not pick one value for it. We integrate it out, with a matrix of $M \times M$. **So a deep kernel is a network that is Bayesian in its last layer, and only there.** All other weights are picked, and this is where it overfits. With $M = 300$ one round takes 0.11 s for all profiles. The exact way already needs 0.7 s for 2,000, and it grows with $N^3$.

This makes all 4,647 profiles possible, and it's the best case for the network that we have. After 1,000 rounds the evidence is −0.72 and the hidden score −5.9, with a typical error of 1.69 °C. The plain model has −1.53 and 1.12 °C. (It loses nothing by the waves: −1.533 with them and −1.534 without.) So the network is much less wrong than with 200 profiles, but it's still far behind.

**What if I already have a trained network?** Then people take the last hidden layer and put a Gaussian process with a linear kernel on it, that is, a Bayesian linear regression. We did this too: first the network alone with squared errors, then the regression on its 64 numbers. With 200 profiles the evidence is 1.78 and the hidden score −18,483. With all of them it is −1.31 and −1.82. It's the same trap, because the last layer is fitted on readings that the layers before have already seen. The error bar only knows the last layer.

:::{dropdown} Code: the last layer

```python
import gaussx_linalg as gl

base = kl.Matern(variance=1.0, lengthscale=1.0, nu=2.5)
waves = kl.RandomFourierFeatures(150, jax.random.key(1)).fit(base, jnp.zeros((1, 2)))


# user
# φ(x): 150 random waves of the two learned numbers, as cosines and sines
# (N, 4) → (N, 300)
def last_layer(model, X):
    return jnp.exp(model.log_size) * waves(jax.vmap(model.g)(X))


# log p(y) with A = Φ Φᵀ + σ² I: one 300 × 300 matrix, and never an N × N one
def evidence_of_waves(model, X, y):
    noise = jnp.full(len(X), model.noise())
    A = gl.low_rank_plus_diag(noise, last_layer(model, X), psd=True)
    fits = y @ gl.solve(A, y)
    return -0.5 * (fits + gl.logdet(A) + len(y) * jnp.log(2 * jnp.pi)) / len(y)


both = [float(f(deep, X[seen], y[seen])) for f in (evidence, evidence_of_waves)]

# all profiles that aren't hidden: half a second for a round
everything = np.flatnonzero(~hidden)
slope = eqx.filter_jit(eqx.filter_value_and_grad(evidence_of_waves))
value, _ = slope(deep, X[everything], y[everything])
```

For the 200 profiles the exact evidence and the one with 150 waves are less than 0.02 nats per reading apart. And if we ask the same network about all 6,037 profiles that aren't hidden, it is about −100. So the evidence notices the cheat at once, if it gets readings that the network hasn't seen.
:::

(gp-deep-kernel-step-6)=
### Step 6: Limits on how far distances may change

Uses [A1](#gp-deep-kernel-a1).

What do we want from $g$? Not too much freedom, but more than the plain model. Here is an idea with a clear meaning: **the network may change distances, but only by a bounded factor.** Two profiles that are far apart must stay apart, so different water can't fall on one point. And two that are close must stay close.

We build $g$ from the plain lengths and three small steps, each of them "what it was, plus something":

$$
\vect{z} \leftarrow \vect{z} + h(\vect{z}), \qquad h(\vect{z}) = \mat{V} \, \mathrm{relu}(\mat{W} \vect{z} + \vect{b})
$$ (gp-deep-kernel-eq-step)

How much can $h$ change a distance? A matrix stretches a vector at most by its {term}`spectral norm <Spectral norm>`, its largest singular value, and relu never stretches. So if we shrink $\mat{W}$ to a norm of at most 1 and $\mat{V}$ to at most $c$, then $h$ moves two points against each other by at most a share $c$ of their distance. After three steps, for all pairs of points,

$$
(1 - c)^3 \, \Vert \vect{z}_0 - \vect{z}_0' \Vert \; \le \; \Vert g(\vect{x}) - g(\vect{x}') \Vert \; \le \; (1 + c)^3 \, \Vert \vect{z}_0 - \vect{z}_0' \Vert
$$ (gp-deep-kernel-eq-bounds)

where $\vect{z}_0$ are the inputs with their plain lengths. A function with such a limit on both sides is called {term}`bi-Lipschitz <Bi-Lipschitz>`. The triangle inequality is all you need to prove it. For $c = 0.1$ the factors are 0.73 and 1.33. This recipe, with the waves of [Step 5](#gp-deep-kernel-step-5) as the last layer, is known as SNGP [@liu2020], and with inducing places as DUE [@vanamersfoort2021].

::::{figure}
:label: fig-gp-deep-kernel-pairs

:::{anywidget} figures/deep_kernel.mjs
:css: figures/start.css

{
  "figure": "pairs",
  "alt": "500 pairs of hidden profiles, their distance before the network against the distance after it. With the held network and c of 0.1 all dots lie close to the diagonal, inside of the band that is allowed. With c of 0.5 all distances have become smaller. With the free network the dots are a wide cloud"
}
:::

Computed, 200 profiles. With $c = 0.1$ near stays near. The free network has mixed up the order: pairs with the same distance before can be next to each other or far apart after it.
::::

And now $c$ is a dial, from the plain model to an almost free network:

::::{figure}
:label: fig-gp-deep-kernel-dial

:::{anywidget} figures/deep_kernel.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "The evidence and the score on hidden floats against the allowed change of a distance in each step, from 0 to 100 percent, for 200 and 1,000 profiles. The evidence goes up all the way. The score is flat until 10 or 20 percent and then falls"
}
:::

Computed. Zero is the plain model. The evidence wants all the freedom it can get.
::::

| Limit for a step | 0 | 5 % | 10 % | 20 % | 30 % | 50 % | 100 % |
|:--|--:|--:|--:|--:|--:|--:|--:|
| 200 profiles: evidence | −1.62 | −1.60 | −1.58 | −1.23 | −0.64 | 0.33 | 1.35 |
| 200 profiles: hidden | **−1.64** | −1.65 | −1.73 | −3.4 | −12.9 | −89 | −594 |
| 1,000 profiles: evidence | −1.60 | −1.59 | −1.58 | −1.53 | −1.12 | −0.86 | −0.57 |
| 1,000 profiles: hidden | **−1.56** | −1.56 | −1.57 | −1.60 | −4.0 | −7.0 | −13.5 |

**Here the limit makes the network harmless, but not useful.** With a small limit, 5 % with 200 profiles and 10 % with 1,000, it is as good as the plain model, and never better in a way that you would notice. Above 20 % it falls down the same cliff as the free one. The evidence would choose 100 %, so choose $c$ with hidden floats.

At 30 % a distance can only change by a factor between 0.34 and 2.2, so no two profiles can really fall on one point. But there are seven dimensions and 1,447 weights, and it's enough to push equal temperatures a bit together and different ones a bit apart, everywhere. **A limit on distances is not a limit on what can be remembered.**

**Is there a sea where it helps?** Yes, if we make one. We keep the places and the sea levels, but we make up the temperature: 4 °C on one side of a sharp, crooked front, 12 °C on the other, and 0.5 °C of noise. One length for each input is wrong now, because nothing changes for a long way and then everything. With 200 profiles the plain model still wins (−1.32, and −1.82 with $c = 0.3$). With 500 it's a draw. With 2,000 the held network is ahead in both draws, −0.83 against −0.88, with an error of 0.56 °C against 0.59 °C. The free one has −31. So even here it needs thousands of readings to win a little.

:::{dropdown} Code: the held network

geonnax has `SpectralNormalization` for this, with a quick estimate of the norm. Our matrices are small, so we take the exact one, and the limit is really a limit.

```python
# the longest multiple of W (at most W itself) that stretches no vector by more than c
def at_most(W, c):
    return W * jnp.minimum(1.0, c / jnp.maximum(jnp.linalg.norm(W, ord=2), 1e-12))


# user
# z ← z + V relu(W z + b), three times, after the stretch of the plain model
class Held(eqx.Module):
    stretch: Stretch
    steps: list
    c: float = eqx.field(static=True)

    def __call__(self, x):
        z = self.stretch(x)
        for W, b, V in self.steps:
            z = z + at_most(V, self.c) @ jax.nn.relu(at_most(W, 1.0) @ z + b)
        return z


def held(c, inside=32):
    keys = jax.random.split(jax.random.key(0), 3)
    first = lambda key: (jax.random.normal(key, (inside, 4)) / 2, jnp.zeros(inside))
    steps = [(*first(key), jnp.zeros((4, inside))) for key in keys]  # V = 0: we start at the plain model
    return Model(Held(plain.g, steps, c), plain.log_size, plain.log_noise)


for c in (0.1, 0.5):
    model, *_ = climb(held(c), X[seen], y[seen])
    print(c, float(evidence(model, X[seen], y[seen])) - np.log(spread), test(model, hidden))
    before, after = (jax.vmap(g)(X[hidden][:500]) for g in (model.g.stretch, model.g))
    far = lambda z: jnp.linalg.norm(z[1:] - z[:-1], axis=1)
    ratio = far(after) / far(before)
    print("   distances change by", float(ratio.min()), "to", float(ratio.max()))
```

With $c = 0.1$ the evidence is −1.57 and the hidden floats −1.59, the same as the plain model, and distances change by factors between 0.77 and 1.28. With $c = 0.5$ we got −0.53 and −30 in one run, and −0.30 and −49 in another.
:::

(gp-deep-kernel-step-7)=
### Step 7: What else helps

Uses [Step 3](#gp-deep-kernel-step-3).

People have more recipes against overfitting. We try them with 200 profiles, and with all of them.

| Hidden floats, nats per reading | 200 profiles | 200, ten networks together | All 4,647 | All, ten together |
|:--|--:|--:|--:|--:|
| Free, 1,000 rounds | −3,979 to −5,089 | −184 to −373 | −5.89 | −1.66 |
| ... with the noise fixed at 1.1 °C | −2.6 to −3.0 | −1.92 to −1.95 | −2.03 | −1.55 |
| ... stopped by the 40 floats for choices | −1.82 to −2.01 | −1.62 to −1.65 | −1.56 | **−1.51** |
| ... both | −1.78 to −1.97 | −1.64 | −1.57 | **−1.51** |
| Held, $c = 0.1$ | | | −1.54 | |
| Plain | −1.64 to −1.85 | | −1.53 | |

(For 200 profiles we did it for three draws, so there is a smallest and a largest number.)

- **Stopping early is the best single recipe.** The floats that choose say "stop" after 10 rounds with 200 profiles, and after 30 to 60 with all of them. Out of 1,000! After that the network only learns by heart.
- **If you know the noise, say so.** Then the volume in [Eq. %s](#gp-deep-kernel-eq-volume) can't fall so deep, and most of the disaster is gone. But the typical error doesn't get better by this, the free network is still wrong by 1.6 °C with all profiles.
- **Ten networks are better than one.** Each one has learned other nonsense, and where they disagree, the band gets wider.
- **Both together are the only thing that comes out ahead of the plain model, and only just.** With all profiles it is −1.51 against −1.53. But this comes from a few floats: the ten networks are better for only 35 of the 80, and if we draw the 80 floats again, the 95 % interval of the difference is −0.002 to 0.047. With 200 profiles the ten are ahead in all three draws too, but in two of them only by 0.01 or 0.02 nats, and with a typical error that is 0.1 °C larger. So what gets better is the error bar and not the forecast. The price is ten networks, and 40 floats that you can't use for the fit.

(gp-deep-kernel-solved)=
### Running example: How warm is it 400 m down?

Take a place in the middle, 52° W and 38° S, on 15 May 2019. The satellite says that the sea level is 0.57 m, right between cold and warm. With the same 200 profiles:

| | Temperature at 400 m, and 95 % |
|:--|--:|
| **Plain** | **9.9 ± 2.2 °C** |
| Held, $c = 0.1$ | 10.0 ± 1.6 °C |
| Free, first start | 13.4 ± 0.1 °C |
| Free, second start | 11.7 ± 0.05 °C |

Two networks, the same readings, and only the random numbers at the start are different. Both are sure to a tenth of a degree, and they are 1.7 °C apart. **So the answer is 10 °C, give or take 2, and you get it from seven lengths.**

::::{figure}
:label: fig-gp-deep-kernel-maps

:::{anywidget} figures/deep_kernel.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Maps of the temperature at 400 metres and of its error bar on two days. The plain model shows warm water in the north, cold water in the south and warm eddies in between, with an error bar of about 1 degree everywhere. The free networks show similar maps, but with an error bar of a few hundredths of a degree"
}
:::

Computed, 200 profiles. Compare the error bars, and then the two free networks, which have seen the same readings. Grey is land, and water that is less than 400 m deep.
::::

If you only look at the temperature, all four maps are fine. In a typical cell the free map is 0.6 °C away from the plain one, and this is well inside of the plain error bar. But look at the error bar. It is about 1.1 °C for the plain model, and 0.02 to 0.03 °C for the free one. And between the two starts, the maps differ by more than two of their own error bars in 84 % of the cells.

(gp-deep-kernel-test)=
### Running example: Hidden floats, and water that nobody has shown

The hidden floats have been our judge on the whole page. With everything we have:

| All 4,647 profiles | Hidden floats, nats per reading | Typical error | Inside of 95 % |
|:--|--:|--:|--:|
| Picked | −1.59 | 1.19 °C | 93 % |
| **Plain** | −1.53 | **1.12 °C** | 93 % |
| Held, $c = 0.1$ | −1.54 | 1.13 °C | 93 % |
| Free, 1,000 rounds | −5.89 | 1.69 °C | 66 % |
| Free, stopped early | −1.56 | 1.16 °C | 93 % |
| **Free, stopped early, ten together** | **−1.51** | **1.12 °C** | 95 % |

But they swim in the same water as the others. So now something harder. We take 500 profiles, but only where the sea level is below 0.6 m, which is the cold side. Then we ask about the warm side, which no fit has ever seen, ten times:

| 500 profiles from the cold side | Cold side: nats, error | Warm side: nats, error | Inside of 95 % |
|:--|--:|--:|--:|
| **Plain** | **−1.54**, 1.12 °C | **−1.94**, 1.57 °C | 93 % |
| Picked | −1.55, 1.14 °C | −2.03, 1.69 °C | 93 % |
| Held, $c = 0.1$ | −1.64, 1.18 °C | −2.29, 2.15 °C | 90 % |
| Held, $c = 0.5$ | −29.6, 1.68 °C | −11.1, 5.92 °C | 35 % |
| Free | −1,286, 1.59 °C | −1,314, 3.24 °C | 13 % |
| Free, noise fixed at 1.1 °C | −2.22, 1.76 °C | −3.49, 2.93 °C | 72 % |

("Inside" is for the warm side.) The plain model gets worse, and it knows it: its error bar grows from 1.06 to 1.44 °C, and 93 % of the readings are inside. With the free network the error doubles, and the error bar is 0.2 °C.

It's often said that a limit on distances keeps the error bar honest far away. With $c = 0.1$ this is about right. With $c = 0.5$ it isn't: distances may shrink to an eighth, so the warm water is still "near".

- **On this problem the plain model wins nearly everywhere.** The sea level alone explains 89 % of the variance, and what is left is mostly not in the seven inputs. So there is little that a network could find.
- **We didn't try everything.** Other networks, dropout or a prior on the weights could do better.

(gp-deep-kernel-cost)=
## What it costs

| One round, one core, compiled | 200 profiles | 1,000 | 2,000 | 4,647 |
|:--|--:|--:|--:|--:|
| Exact, free network | 2.1 ms | 115 ms | 702 ms | |
| 300 waves, free network | 9 ms | 24 ms | 49 ms | 109 ms |

The network itself costs nearly nothing: the plain model needs about the same. With the waves it's $N M^2$ for a round and not $N^3$, and this is worth it from about 500 profiles on. What makes a deep kernel expensive is something else: the plain model needs 300 rounds from one start, the network 1,000 rounds, from ten starts, for each limit or stopping time that you want to compare.

(gp-deep-kernel-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-deep-kernel-a1), alike in $\vect{z}$ is alike in the sea | the network puts new water on top of known water | a small error bar where there are no readings | limit the change of distances, [Step 6](#gp-deep-kernel-step-6) |
| [A2](#gp-deep-kernel-a2), profiles are independent | the same float after ten days | a score that is too good if you hide single profiles | hide whole floats |
| [A3](#gp-deep-kernel-a3), the evidence can choose | many settings, few readings | a noise that is much too small, and the evidence far above the score | hidden groups choose |
| the first weights don't matter | always, with a free network | another map after each start | several starts, and look at how much they differ |
| the raw inputs hold the answer | what you need isn't in the list | no model gets below 1.1 °C | a better input beats a better network |

**The quickest check needs no hidden data.** Look at the noise that the model finds. For 200 profiles the plain model says 1.06 °C, and the free network 0.012 °C. That is not possible for this problem: two profiles with the same sea level differ by more than a degree, since the sea level is one number and the water below it has many layers. If the noise of a deep kernel falls far below the noise of the plain model, then it has learned the readings by heart.

(gp-deep-kernel-which)=
## Which one to use

| You have | Take | Watch out for |
|:--|:--|:--|
| a few hundred readings, inputs with a meaning | the plain model, one length each | the lengths, they tell you what matters |
| very few readings (here 50), and you know the physics | the inputs that you would pick | what you throw away is lost when more readings come |
| thousands, and a front that is sharp and crooked | a held network that starts at the plain model | choose $c$ with hidden groups |
| thousands, and time for many fits | ten free networks together, each stopped early | the groups that say "stop" are lost for the fit |
| images or long profiles as an input | a network, there is no plain model | don't trust the evidence, use many starts |
| a network that you already have | a GP or a linear regression on its last layer, with readings that the network has *not* seen | the error bar if you use the same ones again |

In kernellib a deep kernel is `Warped(kernel, network)`, and all that takes a kernel takes this too. geonnax has the parts of SNGP, and pyrox-nn puts priors on them.

Three short questions for your own problem:

1. **What does the plain model say?** Fit it first. If the network isn't better on hidden groups, then you are done.
2. **How large is the noise?** You often know it, from two readings that are close to each other. A model that finds much less is cheating.
3. **What does the kernel need to know, that isn't in the inputs?** Here one good input, the sea level, was worth more than 4,802 weights.

(gp-deep-kernel-chapter)=
### Chapter 12 on one page

Both pages of this chapter put knowledge into the prior, and both had the same problem: two parts of a model can explain the same readings, and the evidence can't tell which one is right.

| | [12.1 The mean](#gp-mean) | 12.2 The kernel |
|:--|:--|:--|
| What you put in | a trend, or physics with an unknown number | inputs that tell what is alike, by hand or from a network |
| Use it when | you need the answer outside of the readings, or you want the number itself | you need a map between the readings, and distance in km is not what counts |
| What competes | the physics and its misfit | the network and the readings that it has seen |
| What goes wrong | a narrow interval around a wrong number | a narrow error bar around a wrong map |
| What you see without a judge | slow and fast changes disagree | the noise is too small, and each start gives another map |
| What helps | a second kind of data, a prior on the misfit | hidden groups, a limit on distances, fewer settings |
| What it costs | a few more columns | a thousand rounds, times the starts |

If you know a formula, put it into the mean. If you only know what matters, put it into the inputs of the kernel. A network comes last, and it has to beat both.

The next step is to stop picking the settings at all, and to average over them, which is [chapter 13](#gp-ch13). With 4,802 weights this is hard. With seven lengths it isn't. And if one layer of a GP feeds the next one, then this is [chapter 16](#gp-layers).

(gp-deep-kernel-reference)=
## Words and symbols

:::{glossary}
Deep kernel
: A kernel that compares the outputs of a neural network instead of the inputs themselves. The network is trained together with the settings of the kernel.

Spectral norm
: The largest singular value of a matrix. It says how much the matrix can stretch a vector at most.

Bi-Lipschitz
: A function that changes every distance only by a factor between two fixed numbers, one above zero. So it can't put different points on the same spot, and it can't tear neighbours apart.

SNGP
: Spectral-normalised neural Gaussian process: a network whose layers have a limited spectral norm, with a Gaussian process, written with random waves, as its last layer.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $M$ | profiles of a fit, waves of the last layer | 50 to 4,647, 300 | — |
| $\vect{y}$, $y_n$ | temperature at 400 m | $\mathbb{R}^{N}$ | °C |
| $\vect{x}$, $\mat{X}$ | raw inputs of one profile, of all | $\mathbb{R}^{7}$, $\mathbb{R}^{N \times 7}$ | mixed |
| $g_{\gvect{\theta}}$, $\vect{z}$, $\mat{Z}$ | the function before the kernel, the learned inputs of one profile, of all | $\mathbb{R}^{2}$ or $\mathbb{R}^{7}$ | reaches |
| $\vect{z}_0$ | raw inputs, each divided by its length | $\mathbb{R}^{7}$ | reaches |
| $\gvect{\theta}$, $\ell_d$ | all settings, the length of input $d$ | — | as the input |
| $k$, $k_{\gvect{\theta}}$ | Matérn-5/2 with size and reach one, the deep kernel | $\mathbb{R}$ | — |
| $m$, $f$, $\varepsilon$ | mean, Gaussian process, noise | $\mathbb{R}$ | °C |
| $v$, $\hat{v}$, $r$ | size (a variance), its best value, noise as a share of it | $\mathbb{R}$ | °C², °C², — |
| $\mat{C}$, $\mat{A}$ | $\mat{K}_{ZZ} + r \mat{I}$, and $v \mat{C}$, the covariance of the readings | $\mathbb{R}^{N \times N}$ | —, °C² |
| $s_n$ | error bar of reading $n$, from the ones before it | $\mathbb{R}$ | °C |
| $s$, $\tilde{y}(s)$, $w$, $g_w$ | sea level, the line from reading to reading, its share, the mixed input | $\mathbb{R}$ | m, °C, —, — |
| $\gvect{\phi}$, $\vect{w}$ | waves of the last layer, its weights | $\mathbb{R}^{M}$ | —, °C |
| $h$, $\mat{W}$, $\mat{V}$, $\vect{b}$ | one step of the held network, its weights | $\mathbb{R}^{32 \times 7}$, $\mathbb{R}^{7 \times 32}$, $\mathbb{R}^{32}$ | — |
| $c$ | the share of a distance that one step may change | $\mathbb{R}$ | — |
:::

The fits, the checks against dense algebra and the drawing code are in GeoBench, in [`reports/gp-two-currents/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-two-currents). The profiles were collected and made freely available by the international Argo program [@argo; @wong2020], and the sea level comes from the Copernicus Marine Service.
