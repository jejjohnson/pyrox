---
title: "One model, every unknown: words, symbols, checks and costs"
subtitle: "Gaussian processes · what else don't you know?"
short_title: "Reference"
description: "The reference page of the tutorial on a Gaussian process with every unknown open: glossary, symbols, when each assumption breaks, unit and number checks, the budget, the contract, and every piece with the step that uses it."
label: "gp-unknowns-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "uncertain inputs", "glossary", "pyrox"]
abbreviations:
  NUTS: No-U-Turn sampler
---

+++ {"part": "abstract"}

Everything the four parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-unknowns-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there. The basic words (kernel, posterior, lengthscale) are in the glossaries of [the introduction](#gp-start-glossary) and of the [moment form](#gp-moment-glossary).

:::{glossary}
Integrated out
: Averaged over everything an unknown could be, instead of choosing one value for it. Also called marginalised.

Universal kriging
: A Gaussian process next to a trend whose coefficients are unknown and integrated out, with a flat prior on them.

Confounding
: Two parts of a model can explain the same data, so the data cannot say which of them did.

Uncertain input
: A place, or any other input of a function, that is known only as a distribution.

Heteroscedastic noise
: Noise whose size depends on the input. The opposite, one size for all, is homoscedastic.

Ignorable gap
: A missing value whose absence does not depend on what it would have been. You can leave it out and lose nothing but data.
:::

(gp-unknowns-symbols)=
## Symbols

$n = 1, \dots, N$ index the profiles, $d$ the two directions (east and north), and $s = 1, \dots, S$ the draws. Temperatures are in °C, distances in km and times in days, and nothing is standardised. Distances north ($h$) are in units of 100 km.

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{y}$, $\bar{y}$ | readings at 300 m, and their mean | $\mathbb{R}^{N}$, $\mathbb{R}$ | °C |
| $\mat{X}$, $\vect{x}_n$ | places of the profiles | $\mathbb{R}^{N \times 2}$, $\mathbb{R}^{2}$ | km |
| $f$, $\mu$ | the temperature of the sea, and its mean | $\mathbb{R}$ | °C |
| $h$, $\vect{h}$ | distance north of 64° S, and that of all profiles | $\mathbb{R}$, $\mathbb{R}^{N}$ | 100 km |
| $\beta_0$, $\beta_1$ | level and slope of the trend | $\mathbb{R}$ | °C, °C per 100 km |
| $b$, $s$ | prior standard deviations of the two | $\mathbb{R}_{>0}$ | °C, °C per 100 km |
| $\sigma$, $\ell$, $\sigma_\varepsilon$ | size of the patches, their width, noise; together $\gvect{\theta}$ | $\mathbb{R}_{>0}$ | °C, km, °C |
| $\mat{A}$ | covariance of the readings: trend, sea and noise | $\mathbb{R}^{N \times N}$ | °C² |
| $\mu_*$, $v_*$ | best guess and variance at a place of the map | $\mathbb{R}$ | °C, °C² |
| $k_x$ | kernel of a track | function of two days | km² |
| $c$, $w$, $r$, $\tau$ | start, drift, wander and memory of a track | $\mathbb{R}_{>0}$ | km, km per day, km, days |
| $\mat{M}$, $\mat{L}_x$ | mean path, and the Cholesky factor of its covariance | $\mathbb{R}^{N \times 2}$, $\mathbb{R}^{N \times N}$ | km |
| $\mat{Z}$, $\vect{u}$ | white noise of the places, and of all unknowns together | $\mathbb{R}^{N \times 2}$, $\mathbb{R}^{555}$ | — |
| $\vect{v}$, $\varphi$, $a$ | fresh draw, angle and level of the sampler | $\mathbb{R}^{555}$, $\mathbb{R}$, $(0, 1)$ | — |
| $g$, $k_g$ | log of the noise as a function of $h$, and its kernel | $\mathbb{R}$ | — |
| $T_n$, $r_n$ | temperature at 10 m, and whether it was read | $\mathbb{R}$, $\{0, 1\}$ | °C, — |
| $\pi_0$, $T_\text{lim}$, $w_\text{lim}$ | share of cold readings that go missing, and where and how sharply it starts | $\mathbb{R}$ | —, °C, °C |

(gp-unknowns-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| A1 one stationary sea that stands still | the sea has fronts, or changes while we measure. It has fronts: see [Step 12](#gp-unknowns-step-12) | a kernel whose width depends on the place, or time as an input |
| A2 the same noise everywhere | eddies are stronger in one region | A6 |
| A3 a straight trend | the change is a step, as at a front | a covariate that knows the front, or a physical model |
| A4 the priors of the settings | they are much tighter than what you know | wider ones, and draws from them |
| A5 steady drift and a wander | the current is fast or follows the sea floor. North of 60° S some floats were 300 to 700 km off | a kernel that depends on the region, or the depth where a float touched the ground |
| A6 noise that depends on latitude | the noise follows a front | a noise process in two dimensions |
| A7 a gap because of the value | a gap has another cause as well | a second share, for the gaps at any temperature |

(gp-unknowns-check)=
## Check

### Units: every term of a score is a pure number

- Misfit, $\vect{y}^\top \mat{A}^{-1} \vect{y}$: °C × °C⁻² × °C = 1 ✓
- Trend in the kernel, $s^2 h h'$: (°C per 100 km)² × (100 km)² = °C² ✓
- Slope, $s^2 \vect{h}^\top \mat{A}^{-1} \vect{y}$: (°C per 100 km)² × 100 km × °C⁻² × °C = °C per 100 km ✓
- Drift in a track, $w^2 t t'$: (km per day)² × days² = km² ✓
- The limit, $(T_\text{lim} - T_n) / w_\text{lim}$: °C / °C = 1 ✓

### Numbers: the forty days

- The score of the usual model, from pyrox and from a separate NumPy program: 174.8 nats in both, with the rounded settings ✓
- The two slopes from pyrox and from NumPy: 0.033 ± 0.008 and 0.110 ± 0.031 °C per 100 km in both ✓
- The settings from two samplers, NUTS in pyrox and slice sampling in NumPy: a width of 178 to 256 km and 178 to 255 km ✓
- The approximation behind [the ridge](#gp-unknowns-eq-ridge), $\sqrt{3} \sigma d / \ell$, for $d = 20$ km: 0.122 °C. The kernel itself gives $\sqrt{2 (\sigma^2 - k(d))} = 0.116$ °C ✓
- The hidden stretches: 73 to 81 % of the errors are inside one claimed error bar and 89 to 95 % inside two, where a Gaussian has 68 and 95 % ✓
- A mean at 10 m from its parts: 137 readings with a mean of −1.541 °C, and 136 filled gaps with a mean of −1.806 °C, together −1.673 °C ✓
- The sampler from two far-away starting points: after 200 sweeps, both chains move around widths between about 390 and 700 km ✓

### Limits

Lastly, each of the unknowns has a way back to [the usual map](#gp-unknowns-step-1):

- Let $s \to 0$: no slope, and only the level is left ([A3](#gp-unknowns-a3)).
- Make the priors of the settings infinitely narrow: every draw is the same, and the second part of [the average](#gp-unknowns-eq-average) is zero.
- Set the wander and the error of a fix to zero: $\mat{L}_x = \mat{0}$, and each float is on its mean path.
- Set $g = 0$: the same noise everywhere.
- Let a gap be as likely at any temperature: [the product](#gp-unknowns-eq-missing) is what the neighbours say, and the gap can be ignored.

(gp-unknowns-budget)=
## The budget

The unit of work is **one evaluation of the score**, which is one Cholesky factor of an $N \times N$ matrix.

| What | Evaluations | Time | Work grows like |
|:--|--:|--:|:--|
| The usual map | 1 | 5 ms | $N^3$ |
| The mean open | 1 | the same | $N^3$ |
| The settings open, NUTS | about 8,000 | 30 s | $N^3$ per evaluation |
| The places or the noise open, one sweep of the sampler | about 200 | 0.4 s | $N^3$ × number of lost floats |
| The maps of these pages, 1,200 sweeps for each combination with open places or noise |  | 20 min for all of them | |

**The ceiling.** The cost of a sweep grows like $N^3$ times the number of lost floats. With 1,000 profiles and 200 lost floats it would be about 180 times what we paid: for 1,200 sweeps that is a day and not minutes. Then combine this with [the approximations of the second tutorial](#gp-approx).

**The floor.** If the positions are good to a small fraction of $\ell$, there is nothing to open. A satellite fix is.

(gp-unknowns-contract)=
## The contract

Whatever is unknown, the job is the same function.

- **Takes**: readings in °C, what we believe about each unknown, and which of them to open
- **Gives**: a map in °C with an error bar, and draws of every unknown
- **Needs**: a Gaussian prior on each unknown, or one that can be written as a function of white noise
- **Promises**: the usual map when nothing is open
- **Does not promise**: that the error bar grows when you open more, or that it is right when another assumption is wrong ([Step 12](#gp-unknowns-step-12))
- **Costs**: see [the budget](#gp-unknowns-budget)

:::{dropdown} Code: the contract

```python
from collections.abc import Callable

from jaxtyping import Array, Float

# Shapes: U white numbers, S draws, N_new places of the map

# Types
# u ~ 𝒩(0, I), every unknown before we look at the data
White = Float[Array, " unknown"]
# log p(y ∣ u), in nats
Score = Float[Array, ""]
# x_*, in km
Places = Float[Array, "place 2"]
# μ_* and √v_*, in °C
Map = tuple[Float[Array, " place"], Float[Array, " place"]]

# Functions
# u ↦ log p(y ∣ u), with everything Gaussian integrated out
LogLikelihood = Callable[[White], Score]
# (u⁽¹⁾, …, u⁽ˢ⁾, x_*) ↦ the average map
AverageMap = Callable[[Float[Array, "draw unknown"], Places], Map]
```
:::

(gp-unknowns-pieces)=
## The pieces

The method in one sentence: we condition a Gaussian process on the readings, and we keep every other factor of the model as a distribution instead of a number.

### The nouns

**The readings**, **the kernel** and **the trend**. **The tracks**, which say where the floats can have been. **The gaps**.

### The verbs

**Integrate out** what is Gaussian. **Sample** what is not. **Average** the maps.

### The adverbs

*Jointly*, because the unknowns explain the same readings. *Block by block*, for the sampler.

### The noun phrases

**A white vector**, which holds every unknown before we look. **A posterior over all of them**, which is what we keep.

(gp-unknowns-every-piece)=
## Every piece in one table

:::{dropdown} Table: 13 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `Matern`, `Linear`, `Sum`, `ActiveDims` | ⓪ structure | classes (kernellib) | [Step 1](#gp-unknowns-step-1) | floor |
| `GPPrior.log_marginal`, `GPPrior.condition` | ① primitive | methods (pyrox_gp) | [Step 1](#gp-unknowns-step-1) | opens |
| `open_kernel` | ⓪ structure | function you write | [Step 3](#gp-unknowns-step-3) | floor |
| `slope_of` | ① primitive | function you write | [Step 4](#gp-unknowns-step-4) | opens |
| `gp_factor` | ① primitive | function (pyrox_gp) | [Step 7](#gp-unknowns-step-7) | floor |
| `NUTS`, `MCMC` | ② strategy | classes (NumPyro) | [Step 7](#gp-unknowns-step-7) | opens |
| `map_of` | ① primitive | function you write | [Step 7](#gp-unknowns-step-7) | floor |
| `where_was_it` | ④ algorithm | function you write | [Step 8](#gp-unknowns-step-8) | opens |
| `unpack` | ⓪ structure | function you write | [Step 9](#gp-unknowns-step-9) | floor |
| `log_likelihood` | ① primitive | function you write | [Step 9](#gp-unknowns-step-9) | opens |
| `slice_step`, `sweep` | ④ algorithm | functions you write | [Step 9](#gp-unknowns-step-9) | opens |
| the noise at 12 nodes | ③ model | part of `unpack` | [Step 10](#gp-unknowns-step-10) | opens |
| `goes_missing` | ③ model | expression you write | [Step 11](#gp-unknowns-step-11) | opens |
:::

## How it was run

Every snippet was run in the order of the pages, against pyrox `main` (e979446), kernellib 0.0.24 and gaussx 0.10.0, in float64, on a 4-core machine. The maps in the figures come from a separate NumPy program, which changes one float at a time without a new factor of the whole matrix. The map of a tapped pair of settings and the curves of the gap are computed in your browser. The profiles were downloaded from the public store of the Argo data centres in December 2026, and the depth of the sea floor comes from Terrain Tiles on AWS. The data, the fits, the checks with hidden and left-out floats and the figures are kept with DVC in [geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-every-unknown).
