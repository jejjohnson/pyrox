---
title: "13.2 · GPs on location, scale and shape"
subtitle: "Extremes and events · Spatial GPs on the parameters"
short_title: "13.2 Three fields"
description: "A GEV has three numbers. Which of them can have a map of its own? We put a Gaussian process under each and ask 110 rain gauges to pay for it. The relative spread earns its map: it finds the Mediterranean coast by itself. The shape hardly does, and we see what it would take: many more stations, or many more years."
label: "xev-three-fields"
date: "2026-12-30"
keywords: ["extreme values", "GEV", "Gaussian process", "latent field", "spatial extremes", "scale field", "shape field", "identifiability", "model evidence", "borrowing strength", "extreme rainfall", "Spain", "Mediterranean", "NumPyro", "NUTS", "whitened", "pyrox-gp", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  GP: Gaussian process
  NUTS: no-U-turn sampler
  AEMET: the Spanish weather service
---

+++ {"part": "abstract"}

In [13.1](#xev-gp-location) only the location of the GEV had a map, and the relative spread and the shape were one number each for all of Iberia. Here each of the three gets a Gaussian process, and the data decide which ones they can pay for. A map of the relative spread is worth 136 nats of evidence more than one number for all. Without being told where the sea is, it rises from 0.24 in Galicia to 0.5 on the south-east coast, and at unseen gauges near the Mediterranean the years that pass their 1-in-10 height fall from 18 % to 13 %. A map of the shape on top is worth 3 nats and changes nothing at the unseen gauges. Its map isn't wrong, it's mostly unknown. And the three numbers need different things: for a better map of the location you need more stations, and for the shape more years help as well.

+++

(xev-three-fields-problem)=
## The problem

The map of [13.1](#xev-gp-location) had two weak spots. One was mountains, and that's for [13.3](#xev-space-covariates). The other one was the assumption that the relative spread $\sigma/\mu$ and the shape $\xi$ are the same everywhere. Gauges with a station closer than 15 km did better by simply copying the station, partly because the station knows its own spread. And in [12.2](#xev-pooling-coast) the stations near the Mediterranean had a relative spread of 0.42 against 0.30 elsewhere.

So why not give each number its own field? Because each field has to be paid for with data. You know the ladder from altimetry. A few years of data give you a good map of the mean sea level. For the variance (the eddy energy) you'd like ten. For the skewness you'd like more than you have. Location, scale and shape are the same ladder, and the shape stands on the top step.

**Which of the three numbers can have a map, and what would it take for the others?**

### Running example: The wettest day of the year, again

The same 110 stations of AEMET teach, and the same 596 gauges that no fit has seen give the exam, as in [13.1](#xev-gp-location-problem).

(xev-three-fields-idea)=
## The idea

**ELI5: three rumours in a village.** You ask everybody in a village three things about the new neighbour: is the person tall, is the person friendly, and does the person snore. For the first, one look is enough, and everybody says the same. For the second you need to have talked a few times. For the third, nearly nobody has been there at night, and most will tell you what they've heard. If you now draw a map of "who says what", the first map is about the neighbour, and the third one is about the gossip.

The location is the height, and the shape is the snoring. A record of 50 years saw maybe one real night.

:::{prf:algorithm} A field for each number
:label: xev-three-fields-alg

**Input:** yearly maxima at many stations, and where the stations are.

1. Give each of the three numbers its own Gaussian process ([Step 1](#xev-three-fields-step-1)).
2. Add them one by one, and ask the evidence if they pay ([Step 2](#xev-three-fields-step-2)).
3. For any station, compare what its record says with what the others say ([Step 3](#xev-three-fields-step-3)).
4. See what would make each map better ([Step 4](#xev-three-fields-step-4)).

**Output:** three maps with ranges, and a reason to believe or not believe each.
:::

(xev-three-fields-model)=
## The model, piece by piece

(xev-three-fields-step-1)=
### Step 1: Three fields

:::{prf:assumption} Three fields that don't know each other
:label: xev-three-fields-a1
:enumerator: A1

Write $v_1 = \log \mu$, $v_2 = \log (\sigma/\mu)$ and $v_3 = \xi$. Each has a mean, a smooth field and an own part, as the location had in 13.1:

$$
v_i(s) = m_i + f_i(s) + e_i(s)
$$

$$
f_i \sim \mathcal{GP}(0,\ k_i), \quad e_i(s) \sim \mathcal{N}(0, \tau_i^2)
$$

:::

:::{prf:assumption} A GEV on top
:label: xev-three-fields-a2
:enumerator: A2

$$
y_{jn} \sim \text{GEV}\!\left(\mu(s_j),\ \sigma(s_j),\ \xi(s_j)\right)
$$

One law for all years, and the stations are independent given the fields.
:::

:::{prf:assumption} Smaller fields for harder numbers
:label: xev-three-fields-a3
:enumerator: A3

The sizes $a_i$ are half-normal with sizes 1, 0.5 and 0.2, and the own parts half of that. All three lengthscales have the same prior as in [13.1](#xev-gp-location-a3), 40 to 550 km.
:::

A1 only makes sense because of the units. If you put a field on $\sigma$ in mm, it's nearly a copy of the field of $\mu$: Galicia has wet days and also large jumps between them. Independent fields would then waste the most useful thing they know. In units of the location that's gone. In chapter 12 the largest correlation between two of the three numbers was 0.2.

That's 12 dials: a mean, a size, a lengthscale and an own part for each number. And 330 hidden numbers at the stations. In code it's a loop (the listing leaves out the own parts, so it has 9 dials):

:::{dropdown} Code: three fields in a made-up country, with a known truth

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_gp import GPPrior, gp_sample
from pyrox_xtreme.distributions import GeneralizedExtremeValueDistribution

jax.config.update("jax_enable_x64", True)

# a made-up country of 1,000 km by 1,000 km with 40 stations, and a true map for each number
STATIONS, YEARS = 40, 50
rng = np.random.default_rng(1)
X = jnp.asarray(rng.uniform(0, 1000, (STATIONS, 2)))  # km
TRUTH = {"location": (3.8, 0.32, 200.0), "relative": (-1.1, 0.27, 500.0), "shape": (0.11, 0.06, 300.0)}  # mean, size, length


def matern(size, length):
    return kl.Matern(nu=1.5, lengthscale=length, variance=size**2)


def law(v):
    """Location, scale and shape from log μ, log(σ/μ) and ξ."""
    return jnp.exp(v["location"]), jnp.exp(v["location"] + v["relative"]), v["shape"]


true = {}
for name, (mean, size, length) in TRUTH.items():
    K = np.asarray(matern(size, length)(X, X)) + 1e-9 * np.eye(STATIONS)
    true[name] = jnp.asarray(mean + np.linalg.cholesky(K) @ rng.standard_normal(STATIONS))
y = GeneralizedExtremeValueDistribution(*law(true)).sample(jax.random.PRNGKey(0), (YEARS,))  # (year, station)

PRIOR = {"location": (3.8, 1.0, 1.0), "relative": (-1.0, 0.5, 0.5), "shape": (0.0, 0.2, 0.2)}  # mean, its spread, size


def three_fields(X, y):
    v = {}
    for name, (centre, wide, most) in PRIOR.items():
        mean = numpyro.sample(f"{name}_mean", dist.Normal(centre, wide))
        size = numpyro.sample(f"{name}_size", dist.HalfNormal(most))
        length = numpyro.sample(f"{name}_length", dist.LogNormal(5.0, 0.8))  # km
        if name == "shape":
            # the records hardly know it: NUTS moves standard normal numbers, and the root of the kernel makes a field of them
            field = gp_sample("z", GPPrior(matern(size, length), X), whitened=True)
            v[name] = numpyro.deterministic(name, mean + field)
        else:
            v[name] = gp_sample(name, GPPrior(matern(size, length), X, mean_fn=lambda X: jnp.full(len(X), mean)))
    numpyro.sample("y", GeneralizedExtremeValueDistribution(*law(v)), obs=y)


start = {"location": jnp.log(0.85 * y.mean(0)), "relative": jnp.full(STATIONS, -1.0), "shape_mean": jnp.array(0.1)}
start |= {f"{name}_{k}": jnp.array(v) for name in PRIOR for k, v in (("size", 0.2), ("length", 200.0))}
kernel = NUTS(three_fields, init_strategy=init_to_value(values=start))
run = MCMC(kernel, num_warmup=300, num_samples=300, num_chains=2, chain_method="vectorized", progress_bar=False)
run.run(jax.random.PRNGKey(1), X, y)
draws = run.get_samples()
for name, (mean, size, length) in TRUTH.items():
    low, middle, high = np.quantile(draws[f"{name}_size"], [0.05, 0.5, 0.95])
    guess = draws[name].mean(0)
    print(f"{name}: size {middle:.2f} ({low:.2f} to {high:.2f}), truth {size}. "
          f"Correlation of the map with the true one: {np.corrcoef(guess, true[name])[0, 1]:.2f}")
```

A made-up country is a good place to start, because you can look up the truth. With 50 years at each of 40 stations, the first two maps come out nearly perfect. The map of the shape is roughly right, but its size could be anything from nearly zero to nearly twice the true one.

Note the `whitened=True` for the shape. If the records say little about a number, the sampler gets stuck when its size goes to zero, as in the funnel of [12.2](#xev-pooling-step-3). If they say a lot, it's the other way round. So the first two fields are sampled as they are.
:::

(xev-three-fields-step-2)=
### Step 2: Does it pay?

Uses [Step 1](#xev-three-fields-step-1).

We start with a field for the location, and add the others. The evidence says how likely all 5,470 years are with the maps and the dials averaged out, so a model with more freedom has to earn it:

| | Evidence, nats | Step |
|---|--:|--:|
| a map of $\mu$ | 0 | |
| maps of $\mu$ and $\sigma/\mu$ | +135.7 | +135.7 |
| all three maps | +138.7 | +3.0 |

The relative spread pays, and there's nothing to discuss. (Part of the 136 is only that stations may differ at all. A group in which all three numbers differ from station to station, without any map, is 55 nats ahead of the first row. But the spread really is a map: its field has a size of 0.27, and its own part only 0.03.) The shape pays 3 nats. That's odds of 20 to 1 in its favour, which sounds like a lot, but it's a small number next to what we don't model (mountains, shared storms). Here are the maps:

::::{figure}
:label: fig-xev-three-fields-maps

:::{anywidget} figures/three_fields.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "Three maps of Iberia. The location is 27 to 67 millimetres, highest in Galicia. The relative spread rises smoothly from 0.24 in the north-west to 0.5 on the south-east coast. The shape is between 0.04 in the north and 0.2 in the south-east, with ranges that are 0.10 to 0.19 wide. With another button, each station by itself: a clear pattern for the first two and a speckle for the shape"
}
:::

Pick a number, and compare the stations alone with the field. Then look at how unsure it is. (The ranges are those of the smooth field. For one spot you'd add its own part.)
::::

| | Size of the field | Lengthscale | Own part |
|---|--:|--:|--:|
| $\log \mu$ | 0.32 (0.22 to 0.55) | 206 km (120 to 399) | 0.18 (0.15 to 0.22) |
| $\log (\sigma/\mu)$ | 0.27 (0.17 to 0.52) | 543 km (276 to 1074) | 0.03 (0.00 to 0.07) |
| $\xi$ | 0.06 (0.03 to 0.11) | 200 km (80 to 506) | 0.03 (0.00 to 0.07) |

Look at the second map first. It's the most beautiful of the three, and the model drew it without knowing where the sea is: a long ramp from the Atlantic, where all wettest days of the year are about equally wet, to the Mediterranean, where most years are harmless and a few are terrible. It has hardly an own part. The next valley may be wetter, but it's *as moody* as this one. That makes sense, since the mood comes from the weather systems and not from the hill.

Compare it with 12.2, where we had to draw a line 60 km from the coast by hand. The two groups had 0.42 and 0.30. The mean of the map over the same two regions is 0.40 and 0.31. The line isn't needed any more, and there's no jump.

Now the shape. Alone, the stations are a speckle. The field makes a calm map of it, a bit heavier in the south-east (0.2) and lighter in the north (0.04). Is that real? The mean over the Mediterranean strip is 0.14 (0.11 to 0.17) and over the rest 0.11 (0.09 to 0.13). The ranges overlap. And look at the lengthscale: its range is about what we put in as a prior. **The data didn't choose it.** So I'd say: a hint, and don't write a paper about it.

(xev-three-fields-step-3)=
### Step 3: Two opinions

Uses [Step 2](#xev-three-fields-step-2).

What does the field do to one station? For each one we can ask twice: what does its own record say, and what do the *other* stations say about this place? Each oval holds the true pair with a chance of 90 %:

::::{figure}
:label: fig-xev-three-fields-opinions

:::{anywidget} figures/three_fields.mjs
:css: figures/start.css

{
  "figure": "opinions",
  "alt": "Above, the stations on a map. Below, three ovals for the picked station with the relative spread to the right and the shape up. For Gijón its own record gives a large, slightly tilted oval around a shape of minus 0.15, the other stations a small one around 0.11, and both together one around 0.07"
}
:::

Tap a station. Try Gijón, then Valencia, then one with a blue dot in the middle of orange ones.
::::

Two things are in this picture.

First, **the oval of a record leans a little to the left**. A few very wet years can be explained by a wide law or by a heavy tail, and the record isn't sure which. So the two numbers trade against each other. Here the lean is small (a correlation of −0.14 at a typical station), so knowing the spread helps the shape only a bit. Most of the help comes from the neighbours' shapes.

Second, **the others know more about the shape than the station itself**. At a typical station its own record knows the shape to within 0.10, and the other 109 stations, which never saw a drop of its rain, to within 0.06. Both together get 0.05. Gijón has 26 calm years and says −0.15: a law with a ceiling. The others say 0.11, and it settles for 0.07.

For the location it's the other way round. There the record says "5 %" and the map "20 %", so the station hardly listens.

(xev-three-fields-step-4)=
### Step 4: More years or stations?

Uses [Step 3](#xev-three-fields-step-3).

Say you have money for the network. Do you keep the old gauges running, or do you build new ones? With a Gaussian model we can answer without waiting. The range of a map depends on where the stations are and how long they measure, but not on what they measure. So here is how much of each map's ups and downs the stations pin down, at a typical place:

::::{figure}
:label: fig-xev-three-fields-pins

:::{anywidget} figures/three_fields.mjs
:css: figures/start.css

{
  "figure": "pins",
  "alt": "Lines against the years at each station, from 10 to 1000. With 110 stations the location stays at 86 to 88 percent, the relative spread rises from 93 to 99, and the shape from 32 to 85. With 706 stations the location is at 96 for any length, and the shape goes from 67 to 95"
}
:::

Move along the years. The dashed lines are for a network with all 706 places that have a gauge.
::::

- **The location wants stations.** With 110 of them you know 86 % of its map after 10 years, and 88 % after 1,000. The rest is between the gauges.
- **The relative spread wants nothing.** It's so smooth that 110 stations see all of it.
- **The shape takes either.** 50 years at 110 stations pin down 60 %. 50 years at 706 stations pin down 85 %, and that's what 110 stations reach after 1,000 years. More stations are the quicker way, by a lot.

So the short gauges that everybody throws away, because "you can't fit a GEV to 10 years", are worth a lot to a map. You can't fit one alone. Together they know the shape as well as 110 stations with a century each (67 % and 70 %).

This picture takes the dials and the means as known, so it's the best case. And for the shape the dials aren't known.

(xev-three-fields-test)=
## Does it hold?

### Gauges that nobody has seen

The exam of 13.1: 7,081 years at 596 gauges, 144 of them near the Mediterranean. (The one group here has an own part for all three numbers, and that of 13.1 only for the location.)

::::{figure}
:label: fig-xev-three-fields-exam

:::{anywidget} figures/three_fields.mjs
:css: figures/start.css

{
  "figure": "exam",
  "alt": "Share of the years at unseen gauges that pass the height that 10 percent should pass, near the Mediterranean and elsewhere. One group 18.3 and 7.8, two groups 10.2 and 10.3, a map of the location 18.1 and 11.2, maps of location and spread 13.3 and 12.1, all three maps 12.7 and 12.1"
}
:::

The dashed line is right. Look at orange, the coast.
::::

The map of the location alone fails at the coast like the single group did: 18 % of the years pass a height that 10 % should. With a map of the relative spread it's 13 %. The shape adds a tiny bit more.

But the best calibrated of all are the two groups, without any map. How can that be? They're also the ones with wide ranges, since they know nothing about the place. A forecast that says "10 to 90 mm" is rarely wrong. So look at the score as well, which rewards being right *and* sharp:

| | Score, nats in 100 years | near the Mediterranean | within 15 km of a station |
|---|--:|--:|--:|
| one group | 0 | 0 | 0 |
| two groups | +2.0 | +4.9 | +2.5 |
| a map of $\mu$ | +12.6 | +7.9 | +21.6 |
| maps of $\mu$ and $\sigma/\mu$ | +13.3 | +11.0 | +23.0 |
| all three maps | +13.4 | +11.3 | +23.0 |

The map of the spread is worth 3 nats at the coast and nothing elsewhere, although the map isn't flat there. And within 15 km the nearest station, with 25.8, still wins against all maps. The map of the shape is worth 0.1. **It doesn't help, and it doesn't hurt.** That's worth knowing too. If you're careful with the prior, a field that the data can't fill just stays near its mean.

Away from the coast 12 % of the years pass, a bit more than the 11 % without the map of the spread, and the shape doesn't change it. In 13.1 the worst part was above 900 m, so the mountains are the first suspect.

### The slow way

The fits above use the shortcut of 13.1, in which each record is a bell curve. For a location that's safe. For a shape I wasn't sure, so here is NUTS on the exact model with all three fields:

| | Bell curves | NUTS |
|:--|--:|--:|
| relative spread: size | 0.27 (0.17 to 0.52) | 0.28 (0.17 to 0.56) |
| relative spread: lengthscale, km | 543 (276 to 1,074) | 509 (269 to 1,014) |
| shape: size | 0.06 (0.03 to 0.11) | 0.06 (0.02 to 0.11) |
| shape: lengthscale, km | 200 (80 to 506) | 206 (77 to 630) |
| shape: own part of a place | 0.03 (0.00 to 0.07) | 0.03 (0.00 to 0.06) |

The same answer, and the location agrees as well. NUTS took more than eight minutes for it, with 6 divergent steps out of 1,600. So for the dials of this network, with 20 to 76 years at each station, the bell curves are good enough.

(xev-three-fields-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-three-fields-a1), independent fields | you use $\sigma$ in mm | two maps that look the same | count the scale in units of the location, or use [fields that share a kernel](#gp-many) |
| [A1](#xev-three-fields-a1), smooth fields | mountains | too many high years above 900 m | [13.3](#xev-space-covariates) |
| [A2](#xev-three-fields-a2), one law for all years | heat | a trend that ends up in the scale and the shape | [13.5](#xev-space-time) |
| [A3](#xev-three-fields-a3), prior of a lengthscale | a number that the records hardly know | its range is the prior's | fix it, and say so |

(xev-three-fields-which)=
## Which one to use

| You have | Take |
|---|---|
| 20 stations | a map of $\mu$ at most, and one $\sigma/\mu$ and one $\xi$ |
| 100 stations with 50 years | maps of $\mu$ and $\sigma/\mu$, and one $\xi$ |
| the same, and you want honest ranges | all three. It costs time, and a wide $\xi$ is the honest one |
| 1,000 stations | all three, and [13.6](#xev-many-places) to make it fast |

If you remember one thing: **a map that you can draw isn't a map that you know.** Look at its range, at its lengthscale, and at what it changes at places it hasn't seen.

Next, the mountains. We've seen three times now that something goes wrong up there, and no field can fix it.

(xev-three-fields-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $s_j$ | place of station $j$ | $\mathbb{R}^3$ | km |
| $y_{jn}$ | wettest day of year $n$ at station $j$ | $\mathbb{R}_{>0}$ | mm |
| $\mu$, $\sigma$, $\xi$ | location, scale and shape of the GEV at a place | $\mathbb{R}_{>0}$, $\mathbb{R}_{>0}$, $\mathbb{R}$ | mm, mm, — |
| $v_i(s)$ | the three numbers $\log \mu$, $\log(\sigma/\mu)$, $\xi$ | $\mathbb{R}$ | — |
| $m_i$ | mean of a number over the map | $\mathbb{R}$ | — |
| $f_i(s)$, $e_i(s)$ | smooth field and own part | $\mathbb{R}$ | — |
| $k_i$, $a_i$ | kernel of a field, and its size | $\mathbb{R}_{>0}$ | — |
| $\tau_i$ | size of the own part | $\mathbb{R}_{>0}$ | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/xev-spatial-fields/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-spatial-fields). Source of the records: AEMET, the monthly extremes of its stations.
