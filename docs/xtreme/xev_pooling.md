---
title: "12.2 · Pooling: a hierarchical GEV"
subtitle: "Extremes and events · many stations"
short_title: "12.2 Pooling"
description: "110 rain gauges learn from each other. Each station keeps its own GEV, but all of them come from one group, and the data say how alike its members are. The shapes turn out to be nearly the same, the 100-year rain gets a shorter range, and hidden years agree. Then we see where one group is too few: on the Mediterranean coast."
label: "xev-pooling"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "hierarchical model", "partial pooling", "shrinkage", "borrowing strength", "shared shape", "regional frequency analysis", "index flood", "Laplace approximation", "non-centred parameterisation", "funnel", "return level", "extreme rainfall", "Spain", "AEMET", "NumPyro", "NUTS", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  NUTS: no-U-turn sampler
  AEMET: the Spanish weather service
---

+++ {"part": "abstract"}

One station hardly knows the shape of its own tail, but 110 stations together do. In a hierarchical GEV each station keeps its own location, scale and shape, and all of them are drawn from one group whose centre and spread we learn too. For the wettest day of the year in Spain, the group says that locations differ a lot, by 33 %, and shapes hardly: they're 0.11, give or take 0.06. So the model leaves the locations alone and pulls the shapes together. The range of a typical 100-year level shrinks from a factor of 1.75 to 1.45, and on hidden years the group beats the lonely stations when they have 10 to 30 years each. But a group is a claim. Near the Mediterranean the bad years are worse than elsewhere, one group for all of Spain pulls them down, and 14 % of the hidden years pass a height that 10 % should. With two groups it's 11 %.

+++

(xev-pooling-problem)=
## The problem

In [12.1](#xev-one-by-one) we fitted a GEV to the wettest day of the year at each of 110 stations, one by one, and the map of the shape was mostly luck. Burgos and Valladolid have the same ordinary years, but one got a 100-year rain of 56 mm and the other 92, because one had a few large storms and the other had none.

There are two easy ways out, and both are wrong:

- **Leave each station alone.** Then the map is noise, as we've seen.
- **Throw all stations into one pot** and fit a single GEV. Then the dry plain of Zaragoza and the wet coast of Vigo get the same 100-year rain.

You know this problem from error covariances. If you estimate the variance of each grid cell from ten ensemble members, it's noisy. If you take one number for the whole ocean, you lose the Gulf Stream. What you want is something in between, and you don't want to choose by hand how far in between.

**How much should a station listen to the others, and can the data decide that?**

### Running example: The wettest day of the year at 110 stations

The same stations as in 12.1: 110 rain gauges of AEMET in mainland Spain and the Balearic Islands, with 20 to 76 whole years each, 5,470 years in all.

(xev-pooling-idea)=
## The idea

**ELI5: the new restaurant.** A new restaurant has two reviews, and both give it five stars. Next to it is one with 400 reviews and 4.6 stars. Where do you go? Most people don't believe the five stars. They know what restaurants are like: most have around 4, and hardly any has 5. So in your head you pull the new one towards 4, a lot, because two reviews are little. The old one you hardly pull at all. And how hard you pull also depends on the town. If all restaurants there are about the same, two reviews change nothing. If some are great and some are awful, you listen to them more.

A station with 20 years is the new restaurant. The other 109 tell us what stations are like. This is called **partial pooling**, and it's one of the surprises of statistics that it's better *on average* even if the restaurants have nothing to do with each other [@efron1977].

:::{prf:algorithm} A hierarchical GEV
:label: xev-pooling-alg

**Input:** yearly maxima at many stations, with gaps.

1. Say what each station has for itself, and which law these numbers come from ([Step 1](#xev-pooling-step-1)).
2. Let the data choose how wide that law is ([Step 2](#xev-pooling-step-2)).
3. Draw the group and the stations together ([Step 3](#xev-pooling-step-3)).
4. See who moved, and by how much ([Step 4](#xev-pooling-step-4)).

**Output:** a GEV and a return level for each station, and the group for places that have no station.
:::

(xev-pooling-model)=
## The model, piece by piece

(xev-pooling-step-1)=
### Step 1: Stations are members of a group

The model has three floors. The rain is on the ground floor, the stations are above it, and the group is at the top:

```{code-block} text
group      centre and spread of
             μ      σ/μ      ξ
             │       │       │
             ▼       ▼       ▼
110         μ_j   σ_j/μ_j   ξ_j
stations     └───────┼───────┘
                     ▼
20 to 76           y_jn
years each
```

:::{prf:assumption} A GEV for each station
:label: xev-pooling-a1
:enumerator: A1

$$
y_{jn} \sim \text{GEV}(\mu_j,\ \sigma_j,\ \xi_j)
$$

One law for all years of a station.
:::

:::{prf:assumption} One group
:label: xev-pooling-a2
:enumerator: A2

$$
\begin{aligned}
\log \mu_j &\sim \mathcal{N}(\log \bar\mu,\ \tau_\mu^2) \\
\log (\sigma_j / \mu_j) &\sim \mathcal{N}(\log \bar\rho,\ \tau_\rho^2) \\
\xi_j &\sim \mathcal{N}(\bar\xi,\ \tau_\xi^2)
\end{aligned}
$$

Before we look at its record, no station is special.
:::

:::{prf:assumption} Vague priors for the group
:label: xev-pooling-a3
:enumerator: A3

The centres have the priors that each station had for itself in [12.1](#xev-one-by-one-a2). The spreads are half-normal with sizes 1 for $\tau_\mu$, 0.5 for $\tau_\rho$ and 0.2 for $\tau_\xi$.
:::

As in 12.1, we count the scale in units of the location. In the group this pays off twice, since now the three numbers of a station have little to do with each other. After the fit, the largest correlation between two of them is 0.2.

Look at what the spreads $\tau$ do. If $\tau_\xi$ is huge, A2 says nothing, and each station is alone again. If $\tau_\xi = 0$, all stations have the same shape. The two easy ways out are the two ends of one dial.

(xev-pooling-step-2)=
### Step 2: Let the data turn the dial

Uses [Step 1](#xev-pooling-step-1).

Turn it by hand first:

::::{figure}
:label: fig-xev-pooling-dial

:::{anywidget} figures/pooling.mjs
:css: figures/start.css

{
  "figure": "dial",
  "alt": "Two rows of 110 dots joined by lines: the shape of each station alone, from minus 0.16 to 0.37, and in the group, where the best spread brings them between 0 and 0.2. Below, a curve of how well each spread explains all records. For the shape it is highest near 0.06 and falls slowly towards zero and fast above 0.1"
}
:::

The upper dots are the stations alone, the lower ones are in the group. Turn the spread, and watch the curve below. Then do the same for the location.
::::

The curve below answers the question of the page. For each spread it says how likely all 5,470 years are together, with the numbers of the stations averaged out:

$$
\mathcal{L}(\tau) = \prod_{j=1}^{110} \int p(\mathbf{y}_j \mid \mathbf{v}_j)\ p(\mathbf{v}_j \mid \tau)\ d\mathbf{v}_j
$$ (xev-pooling-eq-evidence)

Here $\mathbf{v}_j$ are the three numbers of station $j$. A spread that's too small can't explain why the stations differ. One that's too large wastes its bets on stations that don't exist. It's the same balance that chooses the lengthscale of a Gaussian process.

And the answer is different for each number:

| | Centre | Spread of the group | What happens to a station |
|---|--:|--:|---|
| location $\mu$ | 42 mm | 33 % (29 to 37) | hardly moves |
| relative spread $\sigma/\mu$ | 0.32 | 20 % (17 to 23) | moves a bit |
| shape $\xi$ | 0.11 (0.09 to 0.13) | 0.06 (0.02 to 0.09) | goes most of the way to 0.11 |

**Pool what's hard to learn, and leave alone what's easy.** Nobody told the model to do that. It follows from the lengths of the records and from how much the stations differ.

I like the number 0.11. A study of 15,137 rain gauges from the whole world corrected for the lengths of the records and found shapes around 0.114, give or take 0.045 [@papalexiou2013]. We asked 110 gauges in one country and got 0.11, give or take 0.06.

(xev-pooling-step-3)=
### Step 3: Draw the group and the stations together

Uses [Step 1](#xev-pooling-step-1) and [Step 2](#xev-pooling-step-2).

In NumPyro, the group is a few lines above the plate of 12.1. One of them needs care. If you write A2 as it stands, the shapes $\xi_j$ have to squeeze together whenever $\tau_\xi$ gets small, and the sampler can get stuck in that funnel. So for the relative spread and the shape we draw where a station stands *within* the group, and compute the rest:

$$
\xi_j = \bar\xi + \tau_\xi\, z_j, \qquad z_j \sim \mathcal{N}(0, 1)
$$ (xev-pooling-eq-place)

The location stays as it is. The records know it well, and then the plain way is the better one [@papaspiliopoulos2007].

:::{dropdown} Code: 12 stations in a group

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


def group(y, seen):
    centre = numpyro.sample("centre", dist.Normal(jnp.array([3.8, -1.0, 0.0]), jnp.array([1.0, 0.5, 0.2])).to_event(1))
    spread = numpyro.sample("spread", dist.HalfNormal(jnp.array([1.0, 0.5, 0.2])).to_event(1))
    with numpyro.plate("stations", len(y)):
        log_location = numpyro.sample("log_location", dist.Normal(centre[0], spread[0]))
        z = numpyro.sample("z", dist.Normal(0, 1).expand([2]).to_event(1))  # where a station stands in the group
    v = jnp.concatenate([log_location[:, None], centre[1:] + spread[1:] * z], 1)
    numpyro.deterministic("v", v)
    each = GeneralizedExtremeValueDistribution(*law(v[:, None])).log_prob(y)
    numpyro.factor("y", jnp.where(seen, each, 0.0).sum())


start = {"centre": jnp.array([3.8, -1.0, 0.1]), "spread": jnp.array([0.3, 0.2, 0.05])}
start |= {"log_location": jnp.log(0.85 * y.mean(1)), "z": jnp.zeros((len(y), 2))}
kernel = NUTS(group, target_accept_prob=0.95, init_strategy=init_to_value(values=start))
run = MCMC(kernel, num_warmup=1000, num_samples=1000, num_chains=4, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(0), y, seen)
draws = run.get_samples()

for i, what in enumerate(["log location", "log relative spread", "shape"]):
    print(f"{what}: centre {draws['centre'][:, i].mean():.2f}, spread {np.median(draws['spread'][:, i]):.2f}")
level = gev_return_level(100.0, *law(draws["v"]))
for i, name in enumerate(names):
    low, middle, high = np.quantile(level[:, i], [0.05, 0.5, 0.95])
    print(f"{name}, {seen[i].sum()} years: shape {np.median(draws['v'][:, i, 2]):.2f}, 100-year level {middle:.0f} mm ({low:.0f} to {high:.0f})")
```

With 12 stations the group knows less about its spread than with 110, so the shapes are pulled less far. The table at the end is the point: the stations with the wildest records move the most.
:::

With all 110 stations, four chains need 45 seconds and none of their 2,000 steps diverge.

**Can't I just climb to the top?** For one station, the top of the posterior and the curvature there (Laplace's method) are a good and fast answer. So why not climb to the top of everything, group and stations at once? Because the top is in a silly place:

::::{figure}
:label: fig-xev-pooling-spike

:::{anywidget} figures/pooling.mjs
:css: figures/start.css

{
  "figure": "spike",
  "alt": "Two curves against the spread of the shapes. The density at the top of everything grows without end as the spread goes to zero, by several hundred nats. The curve with the stations averaged out has a flat hill near 0.06"
}
:::

The same model, asked in two ways. Orange: put every number at its best place. Blue: average the stations out, as in the dial.
::::

If all shapes are exactly equal and the spread is zero, the density of the 110 shapes is infinite. It's an infinitely thin and infinitely high needle, and there's hardly any probability in it. For the shapes, an optimiser runs right into it and tells you that all of them are the same, whatever the data say. (For the location there's a hill on the way where it can stop, but the needle is still there.) It's the reason why "MAP" and "hierarchical" don't go together.

The way out is to use Laplace on the ground floor only. For a fixed group, each station has three numbers and a nice round hill, so we do the integral in {eq}`xev-pooling-eq-evidence` with a Gaussian at its top. That leaves six numbers for the group, and they're drawn directly. It's the same [Laplace trick](#gp-laplace) as for a Gaussian process, and it's how INLA works, too. Here is what the two say about the spread of the shapes:

| | Spread $\tau_\xi$ | 90 % range | Time |
|---|--:|--:|--:|
| NUTS | 0.056 | 0.017 to 0.086 | 45 s |
| Laplace per station | 0.063 | 0.030 to 0.095 | 19 s |

The middles are close. The lower end is nearly twice as high as with NUTS, and we haven't pinned down why. So for the question "could the shapes all be equal?" I'd trust NUTS. In a model this small it isn't worth the work, NUTS is fine. It gets interesting when the group is a map with thousands of cells.

(xev-pooling-step-4)=
### Step 4: Who moved?

Uses [Step 3](#xev-pooling-step-3).

::::{figure}
:label: fig-xev-pooling-moved

:::{anywidget} figures/pooling.mjs
:css: figures/start.css

{
  "figure": "moved",
  "alt": "A map of how much the group changes the 100-year level of each station, from minus 28 to plus 35 percent, and below it the return levels of Gijón: alone 83 millimetres with a curve that bends down, and in the group 111 with a curve that bends up"
}
:::

Orange stations get a higher 100-year level from the group, blue ones a lower one. Tap one to see why.
::::

| Station | Years | Alone | In the group |
|---|--:|--:|--:|
| Gijón | 26 | 83 mm (72 to 109) | 111 mm (91 to 141) |
| Burgos | 76 | 56 mm (51 to 67) | 71 mm (61 to 84) |
| Valladolid | 73 | 92 mm (75 to 126) | 89 mm (76 to 107) |
| Molina de Segura | 20 | 161 mm (104 to 295) | 115 mm (91 to 156) |
| Alicante | 74 | 206 mm (157 to 302) | 160 mm (135 to 200) |

Gijón had 26 calm years, and alone it believes in a ceiling. So do 21 others, but the group says that this is mostly luck, and that 111 mm is more like it. The two nearest stations have more than 50 years each, and on their own they say 103 mm (Oviedo) and 141 mm (the airport of Asturias). Burgos and Valladolid now have 71 and 89 mm. They still differ, but it's no longer a factor of 1.6. And at a typical station the upper end of the range is 1.45 times the lower one, where it was 1.75 before.

The last row should make you nervous. Alicante has 74 years, it had two storms above 200 mm, and the group tells it to calm down. Is that wise? We'll come back to it.

(xev-pooling-test)=
## Does it hold?

### Years that nobody saw

Pretend that the whole network is young. We put the years from 1950 to 2025 in a random order, the same for all stations. Each station keeps the first 10, 15, 20 or 30 that it has, and we hide the rest. (The same order for all keeps most storms from leaking in through a neighbour. It isn't perfect: stations have gaps, so with 15 years each, about one hidden year in eight is still shown by a station within 60 km.) Then we ask each model how likely the hidden years are. We do this with three random picks, and we compare five models:

- **alone**: each station by itself, as in 12.1
- **only μ differs**: one relative spread and one shape for all. That's the "index flood" of the hydrologists [@dalrymple1960; @hosking1997]
- **one shape**: location and relative spread from a group, and one shape for all
- **one group**: the model of this page
- **two groups**: the same, but for the stations near the Mediterranean and the others apart. "Near" is within 60 km of one of 16 places along its coast, which gives 29 stations

::::{figure}
:label: fig-xev-pooling-hidden

:::{anywidget} figures/pooling.mjs
:css: figures/start.css

{
  "figure": "hidden",
  "alt": "How far each model is ahead of the stations alone, in nats per 100 hidden years, for records of 10 to 30 years. One group and one shape lead at all lengths, most with 10 years, and two groups lead most. The model in which only the location differs falls behind near the Mediterranean"
}
:::

Higher is better. Zero is a station alone. The green line of one shape lies under the blue one of one group. Look at the coast and at the rest.
::::

With 10 years at each station, one group is ahead by 2.6 nats in 100 hidden years, so it makes an average hidden year 3 % more likely. With 30 years it's still 1.2. The less you have yourself, the more the others help. And two groups lead one group at every length: 3.7 and 1.6.

One shape for all does as well as shapes from a group. That fits with the curve of the dial, which falls only slowly towards zero. But don't share the relative spread as well. The index flood does that, and with all of Spain as one region it's worse than no pooling near the Mediterranean, and from 20 years on in the whole country. That's why hydrologists first cut the map into regions that are alike.

### Made-up networks

Hidden years can't tell us whether a 100-year level is right, because nobody has 1,000 years. So we make up 8 networks with levels that we know, and fit all of them. The stations of a made-up network are members of the group that we found, and each one has its own storms:

| | 15 years at each station | | the real lengths | |
|---|--:|--:|--:|--:|
| | **typical error** | **90 % range holds the truth** | **typical error** | **90 % range holds the truth** |
| alone | 26 % | 95 % | 18 % | 93 % |
| only μ differs | 19 % | 63 % | 17 % | 45 % |
| one shape | 17 % | 86 % | 13 % | 77 % |
| one group | 17 % | 94 % | 12 % | 90 % |

The group makes the typical error of the 100-year level about a third smaller, and its 90 % ranges hold the truth in about 90 % of the cases. The stations alone are honest too, they just know less.

Look at the row with one shape. Its error is as small, but its ranges are too short: with the real lengths they hold the truth in only 77 % of the cases. It's sure that all shapes are equal, and they aren't quite. On the hidden years we couldn't see that. **So one shape for all is fine for a best guess, but take the group if you need the range.**

This test is kind to the group, since the made-up stations really are members of one, and since they don't share their storms. Spain isn't that kind.

(xev-pooling-coast)=
### Where one group is too few

Back to Alicante. Each fit gives every hidden year a height that it should pass with a chance of 1 in 10. If the model is right, 10 % of the hidden years do. Here with 15 years of record for each station:

::::{figure}
:label: fig-xev-pooling-passed

:::{anywidget} figures/pooling.mjs
:css: figures/start.css

{
  "figure": "passed",
  "alt": "Share of the hidden years that pass the height that 10 percent should pass, for five models, near the Mediterranean and elsewhere. Near the Mediterranean one group has 14 percent and two groups have 11 percent. Elsewhere they have 9 and 11"
}
:::

How many hidden years were wetter than the model's height. The dashed line is right. With 1 in 100, two groups are still the closest near the sea, but one group is no worse than the stations alone (1.4 % each). That's only a few dozen years, so don't trust the last digit.
::::

Elsewhere one group is a bit too careful, with 9 %. Near the Mediterranean 14 % of the hidden years pass their height. That's more than for the stations alone (12 %), so here the group makes the heights worse. The index flood is worst (16 %). With two groups it's 11 % near the sea and 11 % elsewhere. In nats you see it too: near the sea one group is ahead of the lonely stations by 0.9 in 100 hidden years, and two groups by 2.7.

**The scores of the whole country looked fine, and they hid this.** One group was better than no group on average, but near the coast its heights are too low, and that's where the floods are. A2 says that no station is special before we see its record. That's false, since I know where the Mediterranean is. In autumn it's still warm, and the air above it brings rain that a station in Burgos never sees.

With two groups the model finds out by itself what's different:

| Group | Location | Relative spread | Shape |
|---|--:|--:|--:|
| near the Mediterranean, 29 stations | 46 mm | 0.42 | 0.14 |
| elsewhere, 81 stations | 40 mm | 0.30 | 0.10 |

It's mostly the relative spread, the number whose map was real in [12.1](#xev-one-by-one-step-3). The shape may be a bit heavier near the sea too, but the ranges of the two groups overlap. That's why one group went wrong there: it pulled in a number that has a map.

Alicante itself is another story. What pulls it down is mostly its shape, and with two groups it only goes from 160 to 171 mm. It had two very wet years in 74, and no model can tell you for sure whether that was the place or the luck.

### They share their storms

There's one more thing that A1 and A2 don't say: that one storm hits many stations at once. The model counts 110 stations as 110 independent witnesses. Are they? For stations closer than 30 km, good and bad years agree with a rank correlation of 0.44. Beyond 250 km it's 0.03.

So we drew whole years again, the same ones for all stations, and compared with drawing each station's years by itself. The mean of the shapes scatters by 0.011 with whole years, and by 0.008 if we pretend that the stations are independent. For the location it's twice as much. **The group is a bit less sure than it says.** For the level of one station that hardly matters. For a question about all stations at once it does, and then you need [chapter 14](#xev-ch14).

(xev-pooling-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-pooling-a1), one law for all years | heat, which has a trend | the last years are all above the middle | a shared trend ([10.4](#xev-region)) |
| [A2](#xev-pooling-a2), nobody is special | a coast, a mountain, another climate | right on average, wrong in a corner of the map | two groups, a covariate, or a map ([chapter 13](#xev-ch13)) |
| a group is normal | one station from another world | it's pulled in although it has a long record | a Student t in A2 |
| stations are independent | storms larger than their distance | a centre that's too sure | draw whole years again |
| [A3](#xev-pooling-a3), vague priors | a group of 3 to 5 stations | the prior of the spread decides [@gelman2006] | say so, or take more stations |

(xev-pooling-which)=
## Which one to use

| You have | Take |
|---|---|
| one station with 75 years and no neighbours | [a prior on the shape](#xev-shape-prior) |
| 20 stations or more with 10 to 40 years each | a group |
| the same, and you want it simple | one shape for all, and own locations and spreads. Its ranges are too short |
| two climates in one map | two groups |
| places without a gauge between them | [a map](#xev-ch13): the group only gives them the average |
| a level that goes into a building code | the group, and a check of each region by itself |

If you remember one thing: **pool the shape, let the data say how much, and then check the corners of your map, not only the mean.**

What's still wrong with our groups is that they don't know what's near. Two stations 20 km apart are as strange to each other as Vigo and Alicante, and a line at 60 km from the coast is an ugly thing to draw. The neighbour should count more than the stranger. That's a Gaussian process, and [chapter 13](#xev-ch13) puts one on the map.

(xev-pooling-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $j$, $n$ | station and year | | |
| $y_{jn}$, $\mathbf{y}_j$ | wettest day of year $n$ at station $j$, and all its years | $\mathbb{R}_{>0}$, $\mathbb{R}^{N_j}$ | mm |
| $\mu_j$, $\sigma_j$, $\xi_j$ | location, scale and shape of station $j$ | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $\mathbf{v}_j$ | the three numbers of a station, $(\log \mu_j, \log(\sigma_j/\mu_j), \xi_j)$ | $\mathbb{R}^3$ | — |
| $\bar\mu$, $\bar\rho$, $\bar\xi$ | centre of the group for the location, the relative spread and the shape | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, —, — |
| $\tau_\mu$, $\tau_\rho$, $\tau_\xi$ | spread of the group around these centres | $\mathbb{R}_{>0}$ | — |
| $z_j$ | where a station stands within the group | $\mathbb{R}$ | — |
| $\mathcal{L}(\tau)$ | how likely all records are for a spread | $\mathbb{R}_{\geq 0}$ | |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-stations/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-stations). Source of the records: AEMET, the monthly extremes of its stations.
