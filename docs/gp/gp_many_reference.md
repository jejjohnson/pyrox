---
title: "Many functions, one covariance: words, symbols, checks and costs"
subtitle: "Gaussian processes · what if there is more than one function?"
short_title: "Reference"
description: "The reference page of the tutorial on several functions in one Gaussian process: glossary, symbols, when each assumption breaks, unit and number checks, the budget, the contract, and every piece with the step that uses it."
label: "gp-many-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "multi-output", "geostrophy", "glossary", "pyrox"]
---

+++ {"part": "abstract"}

Everything the four parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-many-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there. The basic words (kernel, posterior, lengthscale) are in the glossaries of [the introduction](#gp-start-glossary) and of the [moment form](#gp-moment-glossary).

:::{glossary}
Drogue
: A sock of fabric that hangs at 15 m below a drifting buoy, so that it follows the water and not the wind.

Cokriging
: Predicting one quantity from readings of several, with their joint covariance. The name for a multi-output Gaussian process in geostatistics.

Linear model of coregionalisation
: Several functions as mixtures of a few hidden, independent Gaussian processes. If the hidden ones share a kernel, it is the intrinsic coregionalisation model.

Geostrophic current
: The current that is in balance with the slope of the sea and the rotation of the Earth. It runs along the slope, with the high side on the right in the northern hemisphere.

Deep Gaussian process
: A Gaussian process whose input is the output of another one. It is not Gaussian any more.

Sigma points
: A few chosen values with weights that have the mean and the variance of a Gaussian, to send through a function in place of random draws.
:::

(gp-many-symbols)=
## Symbols

$n = 1, \dots, N$ index the heights, $m = 1, \dots, M$ the days of the buoys, $p = 1, \dots, P$ the quantities, $q = 1, \dots, Q$ the hidden maps and $j = 1, \dots, 7$ the sigma points. Heights are in cm, distances in km and times in days, and nothing is standardised.

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\eta$, $\bar{\eta}$ | height of the sea above the geoid, and its mean | $\mathbb{R}$ | cm |
| $u$, $v$ | current to the east and to the north | $\mathbb{R}$ | m/s |
| $T$, $\bar{T}$ | temperature, and its mean over the buoys | $\mathbb{R}$ | °C |
| $\vect{s}$, $t$, $d$, $\Delta t$ | place, day, and the distance and time between two readings | $\mathbb{R}^{2}$, $\mathbb{R}$ | km, days |
| $\vect{y}$, $\vect{y}_T$ | all readings, and only the temperatures | $\mathbb{R}^{N + 3M}$, $\mathbb{R}^{M}$ | mixed, °C |
| $\mat{A}$ | covariance of all readings, with their noise | $\mathbb{R}^{(N + 3M) \times (N + 3M)}$ | mixed |
| $k_\eta$, $\sigma$, $\ell$, $\tau$ | kernel of the height: size, width and memory | $\mathbb{R}_{>0}$ | cm², cm, km, days |
| $a$ | temperature for each cm of height | $\mathbb{R}$ | °C per cm |
| $g_T$, $k_T$, $g_u$, $g_v$ | the map that a quantity does not share, and the kernel of the first | $\mathbb{R}$ | °C, °C², m/s |
| $\vect{f}$, $\vect{g}$, $\mat{H}$, $\mat{B}$ | quantities, hidden maps, weights, and $\mat{H} \mat{H}^\top$ | $\mathbb{R}^{P}$, $\mathbb{R}^{Q}$, $\mathbb{R}^{P \times Q}$, $\mathbb{R}^{P \times P}$ | — |
| $c_\text{geo}$, $g$, $f_\text{c}$ | $g / f_\text{c}$, gravity, Coriolis parameter | $\mathbb{R}$ | m/s per cm/km, m/s², 1/s |
| $\Omega_\text{E}$, $\varphi$ | rotation of the Earth, latitude | $\mathbb{R}$ | rad/s, ° |
| $f_2$, $k_2$, $\sigma_2$, $\ell_2$ | curve from height to temperature, its kernel, size and width | $\mathbb{R}$ | °C, °C², °C, cm |
| $\gvect{\eta}$, $m$, $v$ in [Step 12](#gp-many-step-12) | heights of the first layer, best guess, variance of a difference | $\mathbb{R}^{M + 1}$, $\mathbb{R}$, $\mathbb{R}$ | cm, cm, cm² |
| $\xi_j$, $w_j$, $\bar{k}_2$ | sigma points, their weights, and the averaged kernel | $\mathbb{R}$ | —, —, °C² |

The settings with the highest score: $\sigma = 30.4$ cm, $\ell = 117$ km, $\tau = 4.6$ days and a noise of 2.06 cm for the height. For $g_u$ and $g_v$ 0.12 m/s, 69 km and 4.4 days, with a noise of 0.04 m/s. For the curve $\sigma_2 = 3.2$ °C and $\ell_2 = 37$ cm, next to a map $g_T$ of 0.8 °C and 141 km. Everything that involves the buoys has a weak prior on its settings, since 116 days are not many.

(gp-many-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| A1 one stationary height | the jet is rougher than the quiet south, as it is here | a kernel whose width depends on the place, or shorter windows |
| A2 independent noise | the error of an orbit is shared along a pass | one offset per pass, as one more hidden map |
| A3 temperature is a multiple of the height | the relation bends, or differs between regions | A5, or a ratio for each region |
| A4 geostrophic balance | close to the equator, in strong wind, in tight bends, below 10 km | larger $g_u$ and $g_v$, a wind term, or the gradient-wind balance |
| A5 temperature is a curve of the height | two waters have the same height and not the same temperature | a curve of height **and** latitude, or readings of the salinity |

(gp-many-check)=
## Check

### Units: every block has the units of its two quantities

- Height and current, $c_\text{geo} \partial k_\eta / \partial s$: (m/s per cm/km) × cm² / km = cm × m/s ✓
- Current and current, $c_\text{geo}^2 \partial^2 k_\eta / \partial s \partial s'$: (m/s)² per (cm/km)² × cm² / km² = (m/s)² ✓
- Height and temperature, $a k_\eta$: °C per cm × cm² = cm × °C ✓
- The curve, $(\eta - \eta') / \ell_2$: cm / cm = 1 ✓

### Numbers: ten days in February

- $c_\text{geo}$ at 36° N: 9.81 / (2 × 7.292 × 10⁻⁵ × 0.588) = 1.14 × 10⁵ m/s for a slope of 1, and a slope of 1 cm per km is 10⁻⁵, so 1.14 m/s ✓
- The current that the height implies: $1.14 \times \sqrt{5/3} \times 30.4 / 117 = 0.38$ m/s. The buoys have 0.38 m/s (rms) ✓
- The score of the temperature on its own from pyrox and from a separate NumPy program: −39.5 nats in both. Mixed: −34.7 and −34.8 ✓
- The error against NOAA's map from both programs: 4.7, 3.2 and 2.2 °C ✓
- A buoy on a slope: the high side is on the right of the arrow in [the figure](#fig-gp-many-push), as it should be in the northern hemisphere ✓
- The gain of each tie, in nats: physics 66, the mixture 5, both together 73 ✓

### Limits

Lastly, each tie has a way back to [separate maps](#gp-many-step-1):

- Set $a = 0$: the temperature is only $g_T$, and the block between $\eta$ and $T$ is empty.
- Set $c_\text{geo} = 0$: the current is only $g_u$ and $g_v$.
- Let $\ell_2 \to \infty$ while $\sigma_2 / \ell_2$ stays fixed: the curve becomes a straight line, and we are back at [A3](#gp-many-a3) with a Gaussian prior on $a$.
- Let the error of the height go to zero: the sigma points fall on top of each other, and [the average](#gp-many-eq-sigma) is the plain kernel.

(gp-many-budget)=
## The budget

The unit of work is **one Cholesky factor**. A joint model of everything has 2,378 + 3 × 116 = 2,726 readings.

| What | Size of the matrix | Time | Work grows like |
|:--|--:|--:|:--|
| Condition on the heights, once | 2,378 | 6 s | $N^3$ |
| One score of any model of the buoys, after that | up to 348 | a few ms | $(3M)^3$ |
| Fit one choice of ties | up to 348 | about 1 s | $(3M)^3$ per score |
| Second layer, sigma points | 116 | one solve | $M^3$ |
| Second layer, 200 draws | 116 | 200 solves | $M^3$ × draws |
| All fits of these pages, with every group hidden for every choice of ties | | 3 min | |

The trick is in the first row. The settings of the height come from the heights alone, and so we need the large matrix once. This is not the same as fitting everything together, since the buoys then have no say in the width of the height. We think it is the better choice here: 2,378 readings know the width well, and the hidden buoys cannot leak into it.

**The ceiling.** Four quantities at the same $N$ places have a matrix of $4N$, so 64 times the work of one. Beyond a few thousand readings you need the structure (a Kronecker product, if all are read at the same places) or [the approximations of the second tutorial](#gp-approx).

**The floor.** If every quantity is measured well everywhere you need it, then fit them one by one.

(gp-many-contract)=
## The contract

Whatever the tie is, the job is the same function.

- **Takes**: readings of several quantities, each with its place, its day and its kind, and the ties to use
- **Gives**: a map with an error bar for each quantity
- **Needs**: a kernel that can be differentiated twice for the physics, and readings at both ends of the curve for the stack
- **Promises**: separate maps when no tie is on
- **Does not promise**: that an error bar which got smaller is still right ([Step 13](#gp-many-step-13))
- **Costs**: see [the budget](#gp-many-budget)

:::{dropdown} Code: the contract

```python
from collections.abc import Callable

from jaxtyping import Array, Float

# Shapes: N readings of any kind, N_new rows of the map, 8 columns of a row

# Types
# place, day, which slope, how much of it, and three maps that are not shared
Rows = Float[Array, "row 8"]
# y, each in its own unit
Readings = Float[Array, " row"]
# μ_* and √v_*
Map = tuple[Float[Array, " new"], Float[Array, " new"]]

# Functions
# (p, s, t), (q, s′, t′) ↦ Cov[f_p, f_q]: the ties are in here
JointKernel = Callable[[Rows, Float[Array, "new 8"]], Float[Array, "row new"]]
# condition one Gaussian, whatever is in the rows
JointMap = Callable[[JointKernel, Rows, Readings, Float[Array, "new 8"]], Map]
```
:::

(gp-many-pieces)=
## The pieces

The method in one sentence: we put several functions in one Gaussian process, and we fill the covariance between them with what we know about how they go together.

### The nouns

**The readings**, of three instruments. **The height**, which the others are tied to. **The maps of their own**, for what a tie leaves out.

### The verbs

**Mix**, **differentiate** and **stack** make the covariance. **Condition** makes the maps.

### The adverbs

*Jointly*, because a covariance has no direction. *Group by group*, for the test.

### The noun phrases

**A longer input**, which says which function we mean. **A joint covariance**, which holds the ties.

(gp-many-every-piece)=
## Every piece in one table

:::{dropdown} Table: 10 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `Matern`, `RBF`, `Linear`, `Sum`, `Product`, `ActiveDims` | ⓪ structure | classes (kernellib) | [Step 2](#gp-many-step-2) | floor |
| `rows` | ⓪ structure | function you write | [Step 2](#gp-many-step-2) | opens |
| `joint` | ③ model | function you write | [Step 2](#gp-many-step-2) | opens |
| `after_heights` | ① primitive | function you write | [Step 2](#gp-many-step-2) | floor |
| `share` | ③ model | function you write | [Step 3](#gp-many-step-3) | opens |
| `LMCKernel`, `ICMKernel`, `OILMMKernel` | ⓪ structure | classes (pyrox_gp) | [Step 4](#gp-many-step-4) | opens |
| `DerivativeIndexed` | ⓪ structure | class (kernellib) | [Step 7](#gp-many-step-7) | opens |
| `hide` | ④ algorithm | function you write | [Step 8](#gp-many-step-8) | floor |
| `curve` | ① primitive | function you write | [Step 12](#gp-many-step-12) | opens |
| `DeepVSSGP` | ③ model | class (pyrox_nn) | [Step 13](#gp-many-step-13) | opens |
:::

## How it was run

Every snippet was run in the order of the pages, against pyrox `main` (eeb87fa), kernellib 0.0.24 and gaussx 0.10.0, in float64, on a 4-core machine. The maps in the figures and the numbers in the tables come from a separate NumPy program. The covariance blocks, the push of a single buoy and the points on the curve are computed in your browser. The heights are the unfiltered along-track sea level of Copernicus Marine (SEALEVEL_GLO_PHY_L3_MY_008_062), with the mean dynamic topography from the same files, and each is the average of five readings. That mean surface was itself made with drifting buoys of earlier years, so the two instruments are not complete strangers. The buoys are daily means of the 6-hourly drifter archive (December 2024). All data were downloaded in December 2026. The data, the fits, the tests with hidden buoys and the figures are kept with DVC in [geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-many-functions).
