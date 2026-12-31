---
title: "12.1 · One station at a time, and the noise"
subtitle: "Extremes and events · many stations"
short_title: "12.1 One at a time"
description: "110 rain gauges in Spain, and a GEV for each one by itself. It gives four pretty maps, and one of them is almost only luck. We find out which one: by splitting every record in two, by asking the neighbours, and by making up networks in which nothing differs."
label: "xev-one-by-one"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "many stations", "no pooling", "independent fits", "shape parameter", "sampling noise", "split-half reliability", "return level", "extreme rainfall", "Spain", "Iberia", "AEMET", "NumPyro", "plate", "NUTS", "divergences", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: no-U-turn sampler
  AEMET: the Spanish weather service
---

+++ {"part": "abstract"}

The easy way to map extremes is to fit one GEV at each station and colour the dots. We do it for the wettest day of the year at 110 stations in Spain. The maps look equally convincing, but they aren't. If you split each record in two and make every map twice, the two maps of the location agree with a correlation of 0.94, and the two maps of the shape with 0.13. What you see on the shape map is mostly the luck of a few dozen years. And it doesn't stay there: it goes into the 100-year rain. Burgos and Valladolid have the same ordinary years, but one gets 56 mm and the other 92. If somebody told us the shape, the range of a typical 100-year level would be about half as wide.

+++

(xev-one-by-one-problem)=
## The problem

So far we've looked at one place at a time, and at [València](#xev-gpd) and [Seville](#xev-hottest-day) we had to live with wide error bars. But nobody builds only one bridge. A water authority wants the 100-year rain *everywhere*, and what it has is a list of rain gauges.

The obvious thing to do is a loop: take each station, fit a GEV, write three numbers next to its name, and colour a map. You've probably done this with something else. Fit a trend at each tide gauge, or a decorrelation scale in each box of an altimeter map, and then stare at the picture and explain the patterns.

**Which of the patterns on such a map are weather, and which are luck?**

### Running example: The wettest day of the year at 110 stations

We take the stations of AEMET in mainland Spain and the Balearic Islands that have at least 20 years between 1950 and 2025 with all twelve months. Of two stations that are closer than 12 km we keep the longer record. That leaves 110 stations and 5,470 years: 76 years at some of them, and 20 at others.

::::{figure}
:label: fig-xev-one-by-one-record

:::{anywidget} figures/one_by_one.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "A map of 110 stations in Spain, larger dots for longer records, and below it the record of Valencia: the wettest day of each month as small grey dots near the bottom, and the wettest day of each year as black dots between 19 and 263 millimetres"
}
:::

Pick a station on the map. The grey dots are the wettest days of all months, and the black ones are the wettest days of the years, which is all that a fit sees.
::::

Why rain, and not heat as in the last chapters? Because rain is where one station fails most. The tail of rain is heavy, so a lot depends on the shape, and the wettest day hardly has a trend: over all stations it changes by −0.2 % in ten years on average. So we can use one law for all years.

(xev-one-by-one-idea)=
## The idea

**ELI5: 110 children with a die.** Give a die to each of 110 children, let each one roll it ten times, and let them write down how many sixes they got. Then draw a map of the school and colour each child by the number. You'll see lucky corners and unlucky corners, and somebody will find a reason: "the ones at the window are better at this!" But all dice are the same. How would you find out? Let everybody roll ten more times and make the map again. If the lucky corner stays, there's something about the window. If it moves, it was luck.

That's the whole trick of this page. We can't get 50 more years of rain, but we can split the ones that we have.

:::{prf:algorithm} Is it a map, or is it noise?
:label: xev-one-by-one-alg

**Input:** yearly maxima at many stations, with gaps.

1. Fit a GEV at each station by itself ([Step 1](#xev-one-by-one-step-1)).
2. Compare how much the stations differ with how unsure each one is ([Step 2](#xev-one-by-one-step-2)).
3. Split each record in two, make the map twice, and compare ([Step 3](#xev-one-by-one-step-3)).
4. Follow the noise into the return level ([Step 4](#xev-one-by-one-step-4)).

**Output:** for each map, the share of it that you'd see again.
:::

(xev-one-by-one-model)=
## The fit, piece by piece

(xev-one-by-one-step-1)=
### Step 1: A GEV at each station

:::{prf:assumption} Every station by itself
:label: xev-one-by-one-a1
:enumerator: A1

The wettest day of year $n$ at station $j$ follows a GEV with its own three numbers, and no station knows about another:

$$
y_{jn} \sim \text{GEV}(\mu_j,\ \sigma_j,\ \xi_j)
$$

:::

Before we fit, one small change of units. At a wet place all years are wet *and* the good and bad years are further apart, so $\mu_j$ and $\sigma_j$ grow together. It's cleaner to count the scale in units of the location. We call $\sigma_j / \mu_j$ the **relative spread**. It says by how many percent the wettest day jumps from year to year, and Galicia and Aragón can be compared.

:::{prf:assumption} Vague priors, the same for all
:label: xev-one-by-one-a2
:enumerator: A2

$$
\begin{aligned}
\log \mu_j &\sim \mathcal{N}(3.8, 1^2) \\
\log (\sigma_j / \mu_j) &\sim \mathcal{N}(-1, 0.5^2) \\
\xi_j &\sim \mathcal{N}(0, 0.2^2)
\end{aligned}
$$

In words: a location of 45 mm, give or take a factor of 3, a relative spread of 37 %, give or take a factor of 1.6, and the mild prior of [6.2](#xev-shape-prior) on the shape.

:::

In NumPyro it's one `plate` for the stations, and the years that are missing count for nothing:

:::{dropdown} Code: 12 of the 110 stations, each one by itself

```python
import re

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution
from pyrox_xtreme.primitives import gev_return_level

jax.config.update("jax_enable_x64", True)

# the wettest day of each whole year from 1950 to 2025 at 12 of the 110 stations, mm. Source: AEMET
RECORDS = """
Palencia: 38 22 36 12 35 34 35 32 19 23 22 38 18 14 30 26 25 25 18 22 18 17 26 46 15 26 19 26 21 Valladolid: 84 91 43 32
45 32 21 24 40 38 35 52 26 59 22 38 57 28 17 31 29 51 80 57 34 23 38 26 22 45 54 35 18 50 31 40 38 23 20 24 26 32 32 33
49 35 28 22 34 17 27 18 24 39 60 46 22 25 29 45 26 24 38 31 24 37 36 30 32 24 49 27 45 Gijón: 37 33 66 47 45 48 45 33 24
57 61 53 38 38 48 44 45 46 59 65 65 44 59 46 75 52 Bilbao: 62 83 61 173 64 51 48 50 53 137 87 48 59 144 77 66 67 68 59
46 64 62 37 56 59 46 51 100 62 62 43 53 56 253 67 49 54 52 49 92 41 84 85 67 56 54 62 68 66 32 63 41 43 53 85 44 92 90
108 81 48 58 64 82 80 66 45 53 36 50 60 95 48 60 Burgos: 41 48 30 28 28 36 35 18 34 33 44 34 45 23 26 41 42 32 26 28 41
32 44 45 32 36 32 52 28 41 49 20 41 47 28 30 44 26 30 33 22 37 36 31 23 51 31 52 42 32 25 30 42 27 38 35 33 44 24 34 32
48 19 40 30 28 35 32 28 46 34 25 24 33 41 24 Barcelona: 56 92 71 86 31 33 66 66 60 72 51 62 76 34 50 48 67 196 54 47 51
60 72 81 64 85 30 72 65 96 54 39 56 144 59 39 44 93 68 90 115 74 73 61 88 75 36 61 120 47 31 69 95 74 56 73 57 82 66 40
100 47 66 115 97 101 76 32 43 34 60 49 Valencia: 152 78 58 44 39 52 263 125 123 40 37 66 93 111 44 148 148 30 59 108 40
140 57 101 70 81 37 72 33 49 102 51 106 77 63 34 98 52 56 134 38 78 66 60 56 33 42 19 62 25 165 127 129 52 94 38 178 113
119 51 47 50 72 43 48 130 77 136 34 93 48 172 74 23 97 Alicante: 23 58 83 63 40 36 50 54 46 68 35 31 106 41 32 41 88 71
52 82 59 91 45 46 42 27 44 35 71 68 137 45 220 53 24 75 68 68 46 120 25 33 40 40 23 15 42 270 59 34 55 36 29 23 35 24 31
90 24 131 39 47 36 28 21 44 32 112 62 87 31 54 28 37 Seville: 59 40 72 21 62 28 32 63 45 68 101 82 64 46 64 58 58 83 57
66 58 47 38 25 38 75 82 41 65 42 27 74 89 55 44 42 48 52 69 50 47 33 34 35 80 54 109 35 38 33 48 70 61 42 42 67 106 41
47 36 43 63 34 63 38 72 35 30 53 24 48 28 Madrid: 49 40 33 33 28 28 64 49 52 62 33 29 38 48 22 48 42 22 25 67 28 29 51
29 26 36 28 33 38 44 24 35 35 22 22 21 24 35 29 34 30 26 22 45 17 79 28 48 28 28 23 29 22 42 27 28 31 43 33 27 36 25 51
20 41 18 28 36 41 46 28 45 26 91 27 30 Vigo: 84 114 79 67 59 79 101 101 103 74 87 137 63 67 54 88 96 98 107 73 65 106 84
122 103 79 97 175 75 98 79 76 75 83 102 71 107 70 63 79 59 94 78 69 80 94 100 54 93 73 172 71 95 62 68 75 48 55 76 118
82 81 74 64 136 94 51 109 88 73 118 113 99 76 Palma: 48 28 37 34 59 33 43 44 56 34 38 43 52 60 30 42 67 68 45 38 53 53
24 31 39 56 44 35 46 56 39 25 34 29 44 56 47 36 38 35 88 50 69 39 107 34 56 37 44 86 103 51 48 53 71 40 52 52 80 44
"""
found = re.findall(r"([^\W\d]+(?: [^\W\d]+)*): ([^:]+?)(?=\s[^\W\d]+(?: [^\W\d]+)*:|\s*$)", RECORDS)
names, rows = [n for n, _ in found], [[float(v) for v in r.split()] for _, r in found]
longest = max(map(len, rows))
seen = np.array([[i < len(r) for i in range(longest)] for r in rows])
y = np.array([r + [np.mean(r)] * (longest - len(r)) for r in rows])  # (station, year), with fillers that don't count


def law(v):
    """Location, scale and shape from log μ, log(σ/μ) and ξ."""
    return jnp.exp(v[..., 0]), jnp.exp(v[..., 0] + v[..., 1]), v[..., 2]


def alone(y, seen):
    with numpyro.plate("stations", len(y)):
        v = numpyro.sample("v", dist.Normal(jnp.array([3.8, -1.0, 0.0]), jnp.array([1.0, 0.5, 0.2])).to_event(1))
    each = GeneralizedExtremeValueDistribution(*law(v[:, None])).log_prob(y)
    numpyro.factor("y", jnp.where(seen, each, 0.0).sum())


start = np.stack([np.log(0.85 * y.mean(1)), np.full(len(y), -1.0), np.full(len(y), 0.05)], 1)
kernel = NUTS(alone, target_accept_prob=0.9, init_strategy=init_to_value(values={"v": jnp.asarray(start)}))
run = MCMC(kernel, num_warmup=500, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), y, seen)
v = run.get_samples()["v"]
shape, level = v[..., 2], gev_return_level(100.0, *law(v))
for i, name in enumerate(names):
    low, middle, high = np.quantile(shape[:, i], [0.05, 0.5, 0.95])
    a, b, c = np.quantile(level[:, i], [0.05, 0.5, 0.95])
    print(f"{name}, {seen[i].sum()} years: shape {middle:.2f} ({low:.2f} to {high:.2f}), 100-year level {b:.0f} mm ({a:.0f} to {c:.0f})")
```

With only 12 stations, the maps of this page are still far away. But you can already see that the ranges of the shapes are wide, and that most of them overlap.
:::

There's a catch when you put many stations into one NUTS run. The chain moves all stations at once, and if the step is bad for *one* of them, the whole step is marked as divergent. So what's rare at one station is common in a network. If you write the model the usual way, in mm with a half-normal prior on $\sigma_j$, 4.4 % of the steps diverge. With the logarithms of A2 it's 2.7 %, and that's still not nothing.

You can also keep a station from running away. Write the shape as $\xi_j = \tfrac{1}{2} \tanh(z_j)$ with a free $z_j$. Then it can never leave the range from −½ to ½, where the likelihood behaves and the mean and the variance of the law exist. It's a prior too, so only do it if you'd never believe a shape outside of it.

Since no station knows about another, there's no need for a common chain. You can also fit each one by itself. That's what we did for the numbers on this page: 6,000 weighted draws per station and no chain at all. The shapes of the two ways differ by 0.015 at most.

(xev-one-by-one-step-2)=
### Step 2: The four maps

Uses [Step 1](#xev-one-by-one-step-1).

Here they are. The fourth one is the 100-year level, the number that people ask for.

::::{figure}
:label: fig-xev-one-by-one-maps

:::{anywidget} figures/one_by_one.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A map of one of the four numbers at 110 stations, and below it all stations in order with their 90 percent ranges. For the shape, the middles run from minus 0.16 to 0.37 and nearly every range contains 0.1. For the location, they run from 22 to 115 millimetres and the ranges are short"
}
:::

Go through the four maps, and look at the ranges below each time. Tap a station to see how many of the others it can't be told apart from.
::::

Look at the location first. It runs from 22 mm to 115 mm, the wet corners are Galicia, the Basque coast and the mountains, and the ranges are short. The relative spread has a pattern too: it's large along the Mediterranean, where a normal year brings a storm of 50 mm and a bad one brings 200.

Now the shape. It has orange corners and blue corners like the others. But look at the ranges below: of the 110 of them, 100 contain 0.1. You could draw one horizontal line through nearly all of them.

Put the two things next to each other, how much the stations differ and how unsure a single one is:

| Map | The stations differ by | One station is unsure by |
|---|--:|--:|
| location $\mu$ | 33 % | 6 % |
| relative spread $\sigma/\mu$ | 22 % | 12 % |
| shape $\xi$ | 0.10 | 0.10 |
| 100-year level | 37 % | 17 % |

Both columns are standard deviations (of the logarithm, but for the shape). For the shape they're the same. **The whole map of the shape is as large as the error of one dot on it.** That's what you'd expect to see if there was nothing there.

(xev-one-by-one-step-3)=
### Step 3: Make every map twice

Uses [Step 2](#xev-one-by-one-step-2).

This is the experiment with the dice. Take every second year of a station into one pile, and the others into a second one. The two piles have the same climate, the same gauge and the same mountain behind it. Only the luck is different. Now fit both.

::::{figure}
:label: fig-xev-one-by-one-halves

:::{anywidget} figures/one_by_one.mjs
:css: figures/start.css

{
  "figure": "halves",
  "alt": "Each station twice: its number from one half of the years against the same number from the other half. For the shape the dots are a round cloud with a correlation of 0.09. For the location they lie along the diagonal with 0.94"
}
:::

Each dot is a station. If a map is real, the dots follow the dashed line.
::::

One split could be luck too, so we did it 20 times with random halves:

| Map | Correlation of the two halves | In 20 splits | Comes back with all years |
|---|--:|--:|--:|
| location $\mu$ | 0.94 | 0.93 to 0.96 | 97 % |
| relative spread $\sigma/\mu$ | 0.55 | 0.42 to 0.63 | 71 % |
| shape $\xi$ | 0.13 | −0.02 to 0.28 | 23 % |
| 100-year level | 0.76 | 0.71 to 0.81 | 87 % |

The last column needs one more line. Half a record is noisier than a whole one, so the correlation $r$ of two halves is too pessimistic about the map that you'd make from all years. If you had a second record as long as the first, the two maps would agree with

$$
r_{\text{all}} = \frac{2r}{1 + r}
$$ (xev-one-by-one-eq-all)

which is a hundred years old and comes from psychologists who split exams in two [@spearman1910; @brown1910]. You can read $r_{\text{all}}$ as the share of the differences on the map that's really there. **For the shape, about three quarters of what you see is luck.**

The neighbours say the same. Rain doesn't know where the next gauge is, but climate is similar over 30 km. So if a map is real, close stations should look alike. The nearest other station is 32 km away in the middle, and its location agrees with a correlation of 0.65, its relative spread with 0.75, and its shape with 0.03.

(xev-one-by-one-step-4)=
### Step 4: Where the noise ends up

Uses [Step 2](#xev-one-by-one-step-2).

So the shape map is bad. Who cares about $\xi$? The trouble is that the 100-year level does:

$$
z_{100} = \mu + \frac{\sigma}{\xi} \Big[ \big({-\log(1 - \tfrac{1}{100})}\big)^{-\xi} - 1 \Big]
$$ (xev-one-by-one-eq-level)

At a typical station, the upper end of its 90 % range is 1.75 times the lower one. Now pretend that an angel tells us one of the three numbers exactly:

| We know | Upper over lower end of the 100-year level |
|---|--:|
| nothing | 1.75 |
| the location | 1.69 |
| the relative spread | 1.68 |
| the shape | **1.33** |

The number that a station knows least is also the one that matters most. Here's what that does on a map:

::::{figure}
:label: fig-xev-one-by-one-pair

:::{anywidget} figures/one_by_one.mjs
:css: figures/start.css

{
  "figure": "pair",
  "alt": "Return levels of Burgos and Valladolid. Both start at about 33 millimetres at two years. At 100 years Burgos has 56 millimetres, 51 to 67, and Valladolid 92, 75 to 126"
}
:::

Burgos and Valladolid, two towns on the same high plain. Tap other stations to compare them.
::::

An ordinary wettest day, the one with a return period of two years, has 34 mm in Burgos and 32 mm in Valladolid. Both records have more than 70 years. But Burgos never had a large storm in them, so its shape comes out at −0.16 and its 100-year rain at 56 mm. Valladolid had a few, so it gets 0.16 and 92 mm. The two ranges don't even overlap. If you design a drain with this map, the one in Valladolid has to be 1.6 times as large.

Is that climate? Maybe a part of it. But with 110 stations somebody always has the calmest record and somebody the wildest, and this is what they look like next to each other.

Some places really are different, though. Segovia has 56 mm and Navacerrada, 19 km away, 145 mm. But Navacerrada is a mountain pass at 1,892 m, and there the *location* differs, which is the number that we can trust.

(xev-one-by-one-test)=
## Does it hold?

### A country where the shape is the same everywhere

Here's the hardest test I can think of for a map: could it have come from a world in which there's nothing to see? We make 400 networks with the same stations, the same gaps, and each station's own location and spread. But the shape is 0.1 *everywhere*. Then we fit them like the real one.

::::{figure}
:label: fig-xev-one-by-one-which

:::{anywidget} figures/one_by_one.mjs
:css: figures/start.css

{
  "figure": "which",
  "alt": "Four small maps of the shape at 110 stations. All four have orange and blue dots mixed all over Spain, and by eye there is no way to tell which one is real"
}
:::

One of these maps is Spain. The other three come from a country where the shape is 0.1 at every station.
::::

| | Spain | The same shape everywhere |
|---|--:|--:|
| how much the shapes differ | 0.102 | 0.091 (0.081 to 0.102) |
| shapes above 0.25 | 3 stations | 1.6 stations |
| correlation with the nearest neighbour | 0.02 | −0.03 (−0.22 to 0.17) |

(Here we take the top of each posterior and not its middle, because it's faster for 400 networks. That's why the last row says 0.02 and Step 3 says 0.03.)

The real shapes differ a bit more than they would by luck alone. Only 4 % of the made-up networks differ as much. So there may be something there, and [12.2](#xev-pooling) puts a number on it. But if you had a theory about the orange dots, it should also explain the orange dots of the made-up maps.

This isn't a special weakness of Spain. A study of 15,137 rain records from all over the world found that the shapes of single stations scatter widely, that short records scatter more, and that most of it is the length of the record. Behind the noise, the shapes are around 0.114, give or take 0.045 [@papalexiou2013].

(xev-one-by-one-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-one-by-one-a1), nobody knows about the others | always, in a network | neighbours that contradict each other | [pool them](#xev-pooling) |
| one law for all years | heat, or a gauge that moved | the halves by *date* differ, the random ones don't | a law that moves ([chapter 8](#xev-ch8)) |
| [A2](#xev-one-by-one-a2), vague priors | short records | the prior on the shape already hides a part of the noise | look at [6.2](#xev-shape-prior), or pool |
| the two halves only share the climate | a mistake in the gauge that never went away | a map that comes back perfectly and is still wrong | compare with a satellite, a radar or the next gauge |

The last row is important. Splitting tells you whether a map is *repeatable*, and not whether it's *right*. It's the same with two altimeters that share one bad tide model.

(xev-one-by-one-which)=
## Which one to use

| You want | Do |
|---|---|
| a map of the ordinary wettest day | fit each station alone, that's good enough |
| a map of the shape | don't, or show it next to a made-up one |
| a 100-year level at a station with 75 years | alone is a start, but [pooling](#xev-pooling) can still move it: Burgos has 76 years and goes from 56 to 71 mm |
| the same with 20 to 40 years | [pool the stations](#xev-pooling) |
| to know whether your own map is real | split the data in two and make it twice |

If you remember one thing: **before you explain a pattern on a map, make the map twice.** It takes one loop, and it works for trends, for decorrelation scales and for the weights of a neural network just as well.

But we had 5,470 years of rain here, and we used them as 110 small piles. If the shapes really are nearly the same, then all of these years know something about the shape at Burgos. [That's next](#xev-pooling).

(xev-one-by-one-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $j$, $n$ | station and year | | |
| $y_{jn}$ | wettest day of year $n$ at station $j$ | $\mathbb{R}_{>0}$ | mm |
| $\mu_j$, $\sigma_j$, $\xi_j$ | location, scale and shape of the GEV of station $j$ | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $\sigma_j / \mu_j$ | the relative spread | $\mathbb{R}_{>0}$ | — |
| $z_{100}$ | the 100-year level: a year passes it with a chance of 1 % | $\mathbb{R}_{>0}$ | mm |
| $r$ | correlation of two maps from two halves of the years | $\mathbb{R}$ | — |
| $r_{\text{all}}$ | the same for two maps from whole records | $\mathbb{R}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-stations/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-stations). Source of the records: AEMET, the monthly extremes of its stations.
