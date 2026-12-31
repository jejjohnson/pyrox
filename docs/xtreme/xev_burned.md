---
title: "21.4 · Many fires, or big ones?"
subtitle: "Extremes and events · point patterns"
short_title: "21.4 Burned area"
description: "Every fire in Portugal has a place and a size. We give the size a law that depends on the place, and find that people work both ways: more people, more fires, but smaller ones. The tenth of the country with half of the fires has a sixth of the burned area. The features tell you a little about which fires grow, and one bad summer changes everything."
label: "xev-burned"
date: "2026-12-30"
keywords: ["marked point process", "burned area", "heavy tail", "lognormal", "generalised Pareto", "tapered Pareto", "wildfire", "Portugal", "NumPyro", "pyrox-xtreme"]
---

+++ {"part": "abstract"}

So far a fire was a dot. Now it gets a size. Half of the 45,382 fires in our record burned 2 hectares or less, and 269 of them burned as much as all the others together. We ask where fires grow. In the tenth of fires with the fewest people around, 30 % pass 10 hectares, and in the tenth with the most, 8 %. **So the places with the most fires burn more than their share of the land, but far less than their share of the fires.** Knowing the place helps very little to say how large the next one gets. And if you add up a whole summer, a model with one law for all sizes gets 6 of 15 summers right. Most of the others burned less than it allows, and in 2003 the fires that got away were far larger than usual.

+++

(xev-burned-problem)=
## The problem

You run the fire service, and you have ten teams. Do you put them where fires *start*, or where land *burns*? If all fires were alike, that would be one question. They aren't.

It's the same with ocean eddies. You can count them, or you can ask who carries the heat. There are many small ones near the coast, and a few large ones offshore carry most of it.

### Running example: hectares

Each of our 45,382 fires has a burned area. A hectare is 100 by 100 metres, a bit more than a football pitch.

::::{figure}
:label: fig-xev-burned-record

:::{anywidget} figures/burned.mjs
:css: figures/start.css

{
  "figure": "record",
  "alt": "Map of Portugal with the 269 largest fires as circles as large as what they burned, and the other fires above 10 hectares as dots. The largest are inland in the centre and in the far south, and the dots crowd in the north"
}
:::

Move the slider. How many fires do you need to have half of the burned area?
::::

| Fires | Number | Share of the burned area |
|---|--:|--:|
| all | 45,382 | 100 % |
| the largest 10 % | 4,538 | 91 % |
| the largest 1 % | 454 | 59 % |
| the largest 0.1 % | 45 | 23 % |

The largest one burned 24,843 ha. The record is rough at the small end: one fire in four has exactly 1.0 ha.

(xev-burned-idea)=
## The idea

**ELI5: rain on two islands.** On one island it rains nearly every day, a few drops. On the other it rains twice a year, and each time the streets are flooded. If you only count rainy days, the first island is the wet one. If you hold out a bucket, it's the second. You need two numbers for each island: how often, and how much each time.

:::{prf:algorithm} A pattern of events with sizes
:label: xev-burned-alg

**Input:** the places and the sizes of the events, and maps of some features.

1. Fit the rate as if there were no sizes ([Step 1](#xev-burned-step-1)).
2. Give the size a law with a heavy tail ([Step 2](#xev-burned-step-2)).
3. Let that law change with the place ([Step 3](#xev-burned-step-3)).
4. Multiply: rate times mean size ([Step 4](#xev-burned-step-4)).

**Output:** a map of how many, and a map of how much.
:::

(xev-burned-model)=
## The model

(xev-burned-step-1)=
### Step 1: Where, and then how large

A fire is a place $\mathbf{s}$ with a size $m$, its **mark**. We met marks in time in [19.1](#xev-marks). On a map the rate splits in the same way:

$$
\lambda(\mathbf{s}, m) = \lambda_g(\mathbf{s})\; f(m \mid \mathbf{s})
$$ (xev-burned-eq-split)

$\lambda_g$ is the rate of fires of any size. That's the fit of [21.2](#xev-covariates), and we keep it as it is. $f$ is the law of the size, *given* a fire at $\mathbf{s}$. The log-likelihood splits too:

$$
\begin{aligned}
\log p &= \sum_i \log \lambda_g(\mathbf{s}_i) - \int_W \lambda_g(\mathbf{s})\, \mathrm{d}\mathbf{s} \\
&\quad + \sum_i \log f(m_i \mid \mathbf{s}_i)
\end{aligned}
$$ (xev-burned-eq-lik)

The first line knows nothing about sizes, and the second nothing about empty places. You can fit them one at a time.

:::{prf:assumption} Sizes on their own
:label: xev-burned-a1
:enumerator: A1

Given its place, the size of a fire doesn't depend on the other fires.
:::

(xev-burned-step-2)=
### Step 2: A law for the size

With so many fires at exactly 1.0 ha, no smooth law fits the small end. So we do it in two parts, as with peaks over a threshold in [chapter 5](#xev-ch5). Does the fire pass 10 ha? 17 % do (7,647 fires). And if it does, how large does it get?

For the second part we try four laws on the ten summers from 2001 to 2010, and score them on the 1,857 large fires of 2011 to 2015.

::::{figure}
:label: fig-xev-burned-laws

:::{anywidget} figures/burned.mjs
:css: figures/start.css

{
  "figure": "laws",
  "alt": "How many fires are larger than a size, on two log axes, for all 15 summers, with one of four laws fitted to the first ten. The exponential law falls far too early. The lognormal and the Pareto follow the fires up to some thousand hectares and part after that"
}
:::
::::

| Law | Gain over the exponential, nats a fire | Fires over 1,000 ha expected | over 10,000 ha |
|---|--:|--:|--:|
| exponential | 0 | 19 | 0.0 |
| lognormal | 0.80 | 63 | 4.1 |
| Pareto (GPD) | 0.80 | 68 | 10.2 |
| Pareto with a cut | 0.79 | 94 | 0.9 |
| *what came* | | *53* | *2* |

**Three of them tie on the score, and they don't agree at all about the largest fires.** The Pareto has a shape of 1.2. Above 1, its mean is infinite: the more summers you add, the larger the average fire gets, without end. Portugal isn't infinite, so that can't be right. The counts of large fires lean towards the lognormal, but 2 fires above 10,000 ha don't settle anything. We go on with the lognormal. It's also the one that comes out best if you choose inside the first ten summers, and it has a mean.

(xev-burned-step-3)=
### Step 3: Let it depend on the place

Both parts get a line in the five features of 21.2, people, trees, rough ground, height and crops:

$$
\begin{aligned}
\operatorname{logit} P(m > 10 \mid \mathbf{s}) &= a_0 + \mathbf{a}^\top \mathbf{x}(\mathbf{s}) \\
\mu(\mathbf{s}) &= b_0 + \mathbf{b}^\top \mathbf{x}(\mathbf{s})
\end{aligned}
$$ (xev-burned-eq-lines)

$\mu(\mathbf{s})$ is the level of the lognormal above 10 ha, and its spread $\sigma$ is the same everywhere.

:::{dropdown} Code: a pattern with sizes that depend on the place

A made country, 100 km wide, with more people in the west. You can run it without the data.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS
from pyrox_xtreme.point_processes import RectangularDomain, operators
from pyrox_xtreme.point_processes.distributions import MarkedSpatialPP

jax.config.update("jax_enable_x64", True)
box = RectangularDomain.from_size([100.0, 100.0])  # km


def people(s):
    """From 1 in the west to -1 in the east."""
    return 1.0 - s[..., 0] / 50.0


def fires(rate, more, size, larger, spread):
    """More people: more fires (`more`), and smaller ones (`larger` below 0)."""
    where = operators.InhomogeneousSpatialPP(
        lambda s: rate + more * people(s), box, lambda_max=jnp.exp(rate + jnp.abs(more))
    )
    return MarkedSpatialPP(
        where, lambda s: dist.LogNormal(size + larger * people(s), spread), max_events=3000
    )


truth = fires(-3.0, 1.0, 1.0, -0.8, 1.5)
places, mask, areas = truth.sample(jax.random.key(0))[:3]
print(int(mask.sum()), "fires")


def model(places, mask, areas):
    rate = numpyro.sample("rate", dist.Normal(-3.0, 3.0))
    more = numpyro.sample("more", dist.Normal(0.0, 1.0))
    size = numpyro.sample("size", dist.Normal(0.0, 3.0))
    larger = numpyro.sample("larger", dist.Normal(0.0, 1.0))
    spread = numpyro.sample("spread", dist.HalfNormal(3.0))
    law = fires(rate, more, size, larger, spread)
    numpyro.factor("fires", law.log_prob((places, mask, areas)))


chain = MCMC(NUTS(model), num_warmup=300, num_samples=300, progress_bar=False)
chain.run(jax.random.key(1), places, mask, areas)
for name in ("more", "larger"):
    low, mid, high = np.quantile(chain.get_samples()[name], [0.05, 0.5, 0.95])
    print(f"{name}: {mid:.2f} ({low:.2f} to {high:.2f})")

west = np.asarray(places[:, 0] < 50) & np.asarray(mask)
east = np.asarray(places[:, 0] >= 50) & np.asarray(mask)
print("fires:", west.sum(), "in the west,", east.sum(), "in the east")
print("area: ", round(float(areas[west].sum())), "and", round(float(areas[east].sum())))
```
:::

::::{figure}
:label: fig-xev-burned-ways

:::{anywidget} figures/burned.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "The share of fires that pass 10 hectares in ten groups of fires, sorted by a feature, with the fit as a line. It falls from 30 percent with the fewest people to 8 percent with the most. For trees it stays near 16 percent and rises to 21 in the most wooded places"
}
:::

Compare people with trees.
::::

**People work in two directions.** In 21.2 they had the largest slope of all, upwards. Here it's the largest too, downwards: from 30 % of the fires that pass 10 ha to 8 %. Above 10 ha, the size falls as well. Rough ground pulls the same way, but only with the other features held fixed: in its own bars you see nothing. The record can't say why. A fire near a village may be seen sooner and reached faster, or there may be less land without a road in between. It may also be that a small fire far from everyone never got into the record.

For the ranges we drew whole summers again, and 50 km squares as in 21.2, and took the longer of the two. The slopes of people, crops and rough ground are below zero in both parts, and that of height only for passing 10 ha. Trees have no clear effect: a small slope upwards for passing 10 ha, and none above it.

(xev-burned-step-4)=
### Step 4: How many, and how much

The rate of burned area is the rate of fires times the mean size there:

$$
h(\mathbf{s}) = \lambda_g(\mathbf{s})\; \mathbb{E}[m \mid \mathbf{s}]
$$ (xev-burned-eq-area)

::::{figure}
:label: fig-xev-burned-two

:::{anywidget} figures/burned.mjs
:css: figures/start.css

{
  "figure": "two",
  "alt": "Two maps of Portugal by the fit, one of fires and one of burned hectares. The fires crowd along the north-western coast. The hectares are spread over the whole north and centre, with the most in the hills inland"
}
:::

Tap the same place on each map.
::::

We can check that against the record without any model. Cut the country into 275 squares of 20 km, and take the tenth with the most fires. They have 49 % of all the fires and 18 % of the burned area. That's more than a tenth, and far less than half. Now take the 27 squares with the most burned area for their size. Only 4 of them are also among the 27 with the most fires.

(xev-burned-test)=
## Does it hold?

### Does the place tell you the size?

A little, and less than you'd think from the figure above. On the hidden summers, the features gain 0.010 nats a fire (0.005 to 0.019) on whether it passes 10 ha. For the size above 10 ha they gain 0.005 (−0.014 to 0.021), and that may be nothing. For *where* a fire starts, it was 0.59.

A difference between groups can be large and still say little about one fire. The sizes run over four powers of ten, and the features move the middle a bit. The weather of the day and how long it took someone to arrive aren't on our maps, and we'd look there first. [22.2](#xev-space-time-marks) takes the weather, and it says a lot about the largest fires.

### Where would you put the teams?

Take a tenth of the land to watch. Choose it with the ten summers up to 2010, and count what you catch in the five after.

::::{figure}
:label: fig-xev-burned-watch

:::{anywidget} figures/burned.mjs
:css: figures/start.css

{
  "figure": "watch",
  "alt": "Bars for six ways to choose a tenth of the land. By past fires you catch 52 percent of the fires and 24 percent of the area. By the hectares of the model 21 and 24 percent. By past burned area 16 and 20 percent"
}
:::
::::

| Choose the land by | Fires caught | Burned area caught |
|---|--:|--:|
| past fires | **52 %** | 24 % |
| fires, by the model | 41 % | 26 % |
| past fires × size, by the model | 27 % | 26 % |
| hectares, by the model | 21 % | 24 % |
| past burned area | 16 % | 20 % |
| past burned area, with wider bumps | 12 % | 12 % |

This surprised us. If you want hectares, a map of hectares should win. It doesn't. **The maps of past burned area are the worst of all, and the other four catch between 24 and 26 %.** Half of the area in those summers is from 76 fires. Where 76 fires were says little about where the next 76 will be. For counts, the map of past fires is the clear winner, and for hectares it's no worse than the others, as far as five summers can tell. So we'd use it for both.

### Is one summer like another?

Now add up a whole summer. We leave each one out, fit the sizes on the other fourteen, and draw as many fires as it had. (We keep the lognormal, which was chosen on the first ten summers.)

::::{figure}
:label: fig-xev-burned-sums

:::{anywidget} figures/burned.mjs
:css: figures/start.css

{
  "figure": "sums",
  "alt": "The burned area of 15 summers with the 90 percent ranges of a model. 2003 burned 464 thousand hectares and its range ends at 226 thousand. 2008 burned 9 thousand and its range starts at 26 thousand. With a law of its own for each summer the ranges are wide and hold 13 of the 15"
}
:::

Switch to "Law by summer".
::::

| Sizes | Summers inside their 90 % range |
|---|--:|
| one law | 6 of 15 |
| a law by place | 4 of 15 |
| a law by summer | 13 of 15 |

In 2003, 4,432 fires burned 464,193 ha. The share that passed 10 ha was as usual, 16 %. But those that did were far larger, 651 ha on average. In 2002 there were more fires, 5,531, and they burned 123,478 ha. One law with independent sizes doesn't give you both: for 2003 its range ends at 226,000 ha. But most misses go the other way. Of the 9 summers outside, 7 had *less* burned area than the range allows. **Sizes hang together within a summer, and the place doesn't tell you that.** With a law for each summer the ranges fit, but they're very wide, because you don't know in advance what kind of summer it'll be. For 2003 it goes from 35,000 to 340,000 ha, and that's still too low.

You can also see it between neighbours:

::::{figure}
:label: fig-xev-burned-alike

:::{anywidget} figures/burned.mjs
:css: figures/start.css

{
  "figure": "alike",
  "alt": "The correlation of the log sizes of two fires against their distance. Within two days it falls from 0.18 below 2 kilometres to 0.04 at 20 to 50 kilometres. Later in the same summer it falls from 0.07 to 0.02"
}
:::
::::

Take two fires within 2 km and two days of each other. The correlation of their log sizes is 0.18, and by chance it would be within 0.02 of zero. Later in the same summer it's 0.07. That smaller part may be the place, which the two share. The rest needs the two fires to be close in time as well. So A1 doesn't hold. Hot, dry, windy days are the first suspect. [22.2](#xev-space-time-marks) tests them: they explain why fires far apart are alike, and not why neighbours are.

(xev-burned-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-burned-a1), sizes on their own | many fires share the weather | sums far outside their range | a law that changes by summer or by day, [19.2](#xev-moving-marks) |
| the size doesn't change the rate | large fires throw sparks | more fires after large ones | fires that start fires, [chapter 22](#xev-ch22) |
| the law of the tail | a few fires carry the sum | laws that tie disagree on the largest | say so, and show more than one |
| small fires are all written down | nobody was there to see them | few small fires where few people live | start the record at a larger size |

(xev-burned-which)=
## Which one to use

| You want | Use |
|---|---|
| where fires start | the rate alone, from past fires or from features |
| whether people, trees or slopes go with larger fires | a mark law with features |
| the total of a season | a mark law that changes by season |
| the largest fire of the next 50 years | several laws for the tail, and a wide answer |

If you remember one thing: **count and size are two questions. The place tells you a lot about the first, and little about the second.**

(xev-burned-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mathbf{s}$, $\mathbf{s}_i$ | a place, and the place of fire $i$ | $\mathbb{R}^2$ | km |
| $m$, $m_i$ | the burned area of a fire | $\mathbb{R}_{>0}$ | ha |
| $W$ | the land | $\subset \mathbb{R}^2$ | — |
| $\lambda_g(\mathbf{s})$ | the rate of fires of any size | $\mathbb{R}_{>0}$ | 1/km² in a summer |
| $f(m \mid \mathbf{s})$ | the law of the size at $\mathbf{s}$ | $\mathbb{R}_{\geq 0}$ | 1/ha |
| $\mathbf{x}(\mathbf{s})$ | the five features, with mean 0 and spread 1 | $\mathbb{R}^5$ | — |
| $a_0$, $\mathbf{a}$ | level and slopes for passing 10 ha | $\mathbb{R}$, $\mathbb{R}^5$ | — |
| $b_0$, $\mathbf{b}$ | level and slopes of the size above 10 ha | $\mathbb{R}$, $\mathbb{R}^5$ | — |
| $\mu(\mathbf{s})$, $\sigma$ | mean and spread of the log of the size, before the cut at 10 ha | $\mathbb{R}$, $\mathbb{R}_{>0}$ | — |
| $h(\mathbf{s})$ | the rate of burned area | $\mathbb{R}_{\geq 0}$ | ha/km² in a summer |

The law $f$ has two parts here: the chance to pass 10 ha with a density above it, and below 10 ha only the mean size. In [the code](#xev-burned-step-3) the size has one lognormal law from zero up, without the cut at 10 ha. The mean size on the map is the mean for a small fire times its chance, plus the mean of the law above 10 ha times its chance.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-portugal-fires/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-portugal-fires). The fires are the record of the Portuguese forest service (ICNF), from the public-domain copy of [Central de Dados](https://github.com/centraldedados/incendios).
