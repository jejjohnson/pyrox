---
title: "One posterior, three approximations: words, symbols, checks and costs"
subtitle: "Gaussian processes · when no form is cheap"
short_title: "Reference"
description: "The reference page of the tutorial on approximate Gaussian processes: glossary, symbols, when each assumption breaks, unit and number checks, the budget, the contract, and every piece with the step that uses it."
label: "gp-approx-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "approximation", "glossary", "pyrox"]
abbreviations:
  FITC: Fully independent training conditional
  KL: Kullback–Leibler
  VFE: Variational free energy
---

+++ {"part": "abstract"}

Everything the four parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-approx-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there. The basic words (kernel, posterior, lengthscale) are in the glossaries of [the introduction](#gp-start-glossary) and of the [moment form](#gp-moment-glossary).

:::{glossary}
Conjugate gradients
: A way to solve $\mat{A} \vect{v} = \vect{y}$ with products only. Each step reduces the error as much as the products so far allow.

Residual
: What a guess does not explain yet, $\vect{y} - \mat{A} \vect{v}_j$. It is zero when the system is solved.

Condition number
: The largest eigenvalue of a matrix over its smallest. The larger it is, the more steps an iterative solver needs.

Preconditioner
: A cheap stand-in for a matrix, solved exactly at every step, so that the iterative solver only has to fix the difference.

Random probes
: Random vectors whose products with a matrix average to its trace. They give a log-determinant without a factor, and some noise with it.

Vecchia approximation
: A Gaussian in which each value depends only on a few of the values before it. Also called a nearest-neighbour Gaussian process.

Kullback–Leibler divergence
: How many nats one distribution loses on average when it stands in for another. It is zero only when both are the same.

Nyström approximation
: The covariance that is left when all places talk to each other only through a few chosen ones, $\mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX}$.

Evidence lower bound
: A number that is never above the score, and that is closer to it when the approximate posterior is better. Also called the ELBO, or the (negative) variational free energy.
:::

(gp-approx-symbols)=
## Symbols

$n, i = 1, \dots, N$ index the readings and $j$ the steps of the solver. Heights are in cm, distances in km and times in days. Nothing is standardised; we only subtract the mean of the readings.

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\mat{X}$, $\vect{x}_n$ | places and days of the readings | $\mathbb{R}^{N \times 3}$, $\mathbb{R}^{3}$ | km, km, days |
| $\vect{y}$ | readings minus their mean | $\mathbb{R}^{N}$ | cm |
| $f$ | the height of the sea | $\mathbb{R}$ | cm |
| $\sigma$, $\ell$, $\tau$, $\sigma_\varepsilon$ | size of the bumps, lengthscale, memory, noise; together $\gvect{\theta}$ | $\mathbb{R}_{>0}$ | cm, km, days, cm |
| $\mat{K}$, $\mat{A}$ | covariance of the heights, and of the readings | $\mathbb{R}^{N \times N}$ | cm² |
| $\vect{k}_*$ | covariance between a new place and the readings | $\mathbb{R}^{N}$ | cm² |
| $\mu_*$, $v_*$ | best guess and variance at a new place | $\mathbb{R}$ | cm, cm² |
| $\vect{v}$, $\vect{v}_j$ | weights $\mat{A}^{-1} \vect{y}$, and the guess after $j$ steps | $\mathbb{R}^{N}$ | cm⁻¹ |
| $\vect{r}_j$, $\vect{p}_j$, $a_j$ | residual, direction and length of a (plain) step | $\mathbb{R}^{N}$, $\mathbb{R}^{N}$, $\mathbb{R}$ | cm, cm, cm⁻² |
| $\mat{P}$, $\mat{L}_R$ | preconditioner, and its $R$ columns | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N \times R}$ | cm², cm |
| $\kappa$ | condition number | $\mathbb{R}_{\ge 1}$ | — |
| $c(i)$, $m$ | the neighbours of reading $i$, and how many | — | — |
| $\mu_i$, $s_i$ | best guess of reading $i$ from its neighbours, and its variance | $\mathbb{R}$ | cm, cm² |
| $\mat{B}$, $\mat{D}$ | weights of the neighbours, and the variances $s_i$ | $\mathbb{R}^{N \times N}$ | —, cm² |
| $\mat{Z}$, $\vect{u}$, $M$ | inducing points, the heights there, and how many | $\mathbb{R}^{M \times 3}$, $\mathbb{R}^{M}$ | km, km, days; cm |
| $\mat{Q}$ | what the inducing points can see of $\mat{K}$ | $\mathbb{R}^{N \times N}$ | cm² |
| $\vect{m}$, $\mat{S}$ | mean and covariance of $q(\vect{u})$ | $\mathbb{R}^{M}$, $\mathbb{R}^{M \times M}$ | cm, cm² |
| $\mathcal{F}$ | lower bound on the score | $\mathbb{R}$ | nats |

(gp-approx-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| A1 one stationary sea | the box has rough and quiet corners, and eddies drift. A smoother memory (Matérn-3/2 in time) already scores 40 nats better on these readings, −10,957. We keep the exponential as the simplest memory, and none of the three methods depends on that choice | a richer kernel; nothing else on these pages changes |
| A2 independent Gaussian noise | a pass is shifted, or a report is not a number | an offset per pass, or [a likelihood with sites](#gp-moment-sites) |
| A3 close enough is good enough | the noise is tiny, so $\kappa$ is huge | a better preconditioner, more steps |
| A4 a few neighbours say it all | the field is smooth and the noise is large | more neighbours, or inducing points first |
| A5 a few buoys sum it up | the field is rough: here 1,600 buoys still lose 3 % of the variance | more buoys, or neighbours |

(gp-approx-check)=
## Check

### Units: every term of a score is a pure number

- Misfit, $\vect{y}^\top \vect{v}$: cm × cm⁻¹ = 1 ✓
- Step of the plain solver, $a_j \vect{p}_j$: cm⁻² × cm = cm⁻¹, the unit of $\vect{v}$ ✓
- Neighbours, $(y_i - \mu_i)^2 / s_i$: cm² / cm² = 1 ✓
- The fine in the bound, $(\sigma^2 - Q_{nn}) / \sigma_\varepsilon^2$: cm² / cm² = 1 ✓
- Best summary, $\mat{K}_{ZZ} \mat{C}^{-1} \mat{K}_{ZX} \vect{y} / \sigma_\varepsilon^2$: cm² × cm⁻² × cm² × cm × cm⁻² = cm ✓

### Numbers: the box, 3,990 readings

- The exact score, from pyrox and from a separate NumPy program: −10,997.77 in both ✓
- Its three terms: −1,995.5 (misfit), −5,335.7 (flexibility), −3,666.6 (constant), together −10,997.8 ✓
- The misfit is close to $-N/2 = -1{,}995$, as it has to be at the best settings ✓
- Steps promised by [the convergence rate](#gp-approx-eq-rate) for a factor of 10⁻⁴: 197 plain ($\kappa = 1{,}579$) and 31 prepared ($\kappa = 40$). Steps that we needed: 140 and 28 ✓
- The bound is below the exact score for every number of buoys, and goes up with each of them ✓
- With $M$ buoys the fine alone is $N \times 14.9 / (2 \times 4.97) = 5{,}970$ nats at $M = 400$, which is most of the gap of 8,245 ✓
- A map that knows less should say so. The error of a map and the exact error bar should add up in squares to the error bar that it reports: $\sqrt{1.8^2 + 2.7^2} = 3.2$ cm for 5 neighbours, which reports 3.2 cm; $\sqrt{0.8^2 + 2.7^2} = 2.8$ cm for 1,600 buoys, which reports 2.9 cm ✓

Lastly, the limits. With enough steps, with $m = N - 1$ neighbours or with a buoy at every reading, all three families give back the exact answer. At the other end, zero steps, zero neighbours or zero buoys leave us with the prior: a flat map with an error bar of 8.9 cm.

(gp-approx-budget)=
## The budget

The unit of work is **one answer**: a score, or for the solver the weights $\vect{v}$.

| Way | 998 readings | 1,995 | 3,990 | 7,980 | Work grows like | Memory |
|:--|--:|--:|--:|--:|:--|:--|
| Exact | 30 ms | 92 ms | 0.35 s | 1.6 s | $N^3$ | $N^2$ |
| Solver, $R = 400$, 28 steps | 0.30 s | 0.81 s | 2.6 s | 9.6 s | $N^2$ | $N R$ |
| Neighbours, $m = 12$ | 0.15 s | 0.61 s | 3.0 s | 12 s | $N^2$ to find them, then $N m^3$ | $N m$ |
| Buoys, $M = 400$ | 23 ms | 26 ms | 57 ms | 0.11 s | $N M^2$ | $N M$ |

**The ceiling.** The exact answer stops at about 45,000 readings on a machine with 16 GB. For a million, the solver would need about 40 hours on our 4 cores, so it wants a GPU. The neighbours need a spatial index before they get there.

**The floor.** Below 10,000 readings, give up nothing.

(gp-approx-contract)=
## The contract

Whatever is approximated, the job is the same function.

- **Takes**: places in km and days, readings in cm with their mean subtracted, the kernel, and one number to turn (steps, neighbours or buoys)
- **Gives**: a map in cm, and a number that the method calls its score
- **Needs**: fixed settings and Gaussian noise ([Step 14](#gp-approx-step-14) drops the second)
- **Promises**: the exact answer when its number goes up to $N$
- **Does not promise**: that two of these scores can be compared with each other. One is noisy, one belongs to another model, and one is a bound
- **Costs**: see [the budget](#gp-approx-budget)

:::{dropdown} Code: the contract, and three ways to keep it

```python
from collections.abc import Callable

from jaxtyping import Array, Float

# Shapes: N readings, N_new places of the map

# Types
# x_* ∈ ℝ^(N_new × 3), in km, km and days
Places = Float[Array, "place 3"]
# μ_* at every place, in cm
Map = Float[Array, " place"]
# log p(y ∣ θ), a bound on it, or the score of another model, in nats
Score = Float[Array, ""]

# Function
# (x_*, knob) ↦ (score, μ_*), with knob = steps, neighbours or buoys
Approximation = Callable[[Places, int], tuple[Score, Map]]


# user
def by_steps(there: Places, steps: int) -> tuple[Score, Map]:
    # the score comes from the library, with random probes
    return score_solver, kernel(there, where) @ conjugate_gradients(y, steps, ready)[0]


# user
def by_neighbours(there: Places, m: int) -> tuple[Score, Map]:
    score = score_by_neighbours(where[order], y[order], m)
    return score, map_by_neighbours(there, where, y, m)[0]


# user
def by_buoys(there: Places, count: int) -> tuple[Score, Map]:
    bound, posterior = fit_buoys(buoys[:count])
    return bound, posterior.predict(there)[0]


# Use
ways: dict[str, tuple[Approximation, int]] = {
    "solver": (by_steps, 28),
    "model": (by_neighbours, 12),
    "posterior": (by_buoys, 400),
}
for name, (approximate, knob) in ways.items():
    score, mean = approximate(grid, knob)
    print(f"{name:10s} {score:10.1f} nats, {off(mean):.3f} cm off")
```
:::

(gp-approx-pieces)=
## The pieces

The method in one sentence: we condition a Gaussian process on the readings, and when that is too expensive we shorten the solve, the model or the answer, and check what it cost us.

### The nouns

**The readings** and **the kernel** are the same as before. **The neighbours** and **the buoys** are the few readings or places that stand in for all.

### The verbs

**Solve** step by step. **Listen** to the closest few. **Summarise** at the buoys. **Compare** with the exact answer on a piece.

### The adverbs

*Iteratively*, for the solver. It changes how the answer is computed, and not what it is.

### The noun phrases

**A simpler prior**, for the model. **An approximate posterior**, for the answer: `FullRankGuide` holds it, and `ConditionedSparseGP` turns it into a map.

(gp-approx-every-piece)=
## Every piece in one table

:::{dropdown} Table: 16 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `Matern`, `ActiveDims`, `Product` | ⓪ structure | classes (kernellib) | [Step 1](#gp-approx-step-1) | floor |
| `GPPrior.log_marginal`, `GPPrior.condition` | ① primitive | methods (pyrox_gp) | [Step 2](#gp-approx-step-2) | opens |
| `PartialCholeskyPreconditioner` | ② strategy | class (gaussx_linalg) | [Step 5](#gp-approx-step-5) | opens |
| `conjugate_gradients` | ④ algorithm | function you write | [Step 4](#gp-approx-step-4) | opens |
| `matfree_solver` | ② strategy | function (pyrox_gp) | [Step 6](#gp-approx-step-6) | opens |
| `listen` | ① primitive | function you write | [Step 7](#gp-approx-step-7) | floor |
| `map_by_neighbours` | ④ algorithm | function you write | [Step 7](#gp-approx-step-7) | opens |
| `score_by_neighbours` | ④ algorithm | function you write | [Step 8](#gp-approx-step-8) | opens |
| `init_inducing` | ⓪ structure | function (pyrox_gp) | [Step 10](#gp-approx-step-10) | opens |
| `SparseGPPrior` | ③ model | class (pyrox_gp) | [Step 11](#gp-approx-step-11) | opens |
| `collapsed_elbo` | ① primitive | function (gaussx_infer) | [Step 11](#gp-approx-step-11) | floor |
| `FullRankGuide` | ③ model | class (pyrox_gp) | [Step 11](#gp-approx-step-11) | opens |
| `low_rank_plus_diag`, `log_marginal_likelihood` | ① primitive | functions (gaussx_linalg, gaussx_infer) | [Step 12](#gp-approx-step-12) | floor |
| `DistLikelihood` | ⓪ structure | class (pyrox_gp) | [Step 14](#gp-approx-step-14) | floor |
| `LaplaceInference`, `ExpectationPropagation` | ② strategy | classes (pyrox_gp) | [Step 14](#gp-approx-step-14) | opens |
| `ConjugateVI`, `NaturalGuide` | ④ algorithm, ③ model | classes (pyrox_gp) | [Step 14](#gp-approx-step-14) | opens |
:::

## How it was run

Every snippet was run in the order of the pages, against pyrox `main` (e6e2e27), kernellib 0.0.24 and gaussx 0.10.0, in float64. The settings were fitted by maximising the exact score, and then rounded. The times are the best of three runs after compiling, on a 4-core 2.1 GHz machine, and the longer ones in the figure are extrapolated. The maps in the figures come from a separate NumPy program that agrees with the snippets to all digits shown here, except for the plain solver steps, where rounding changes the error of the map by up to 0.3 cm from one run to the next. The neighbours of a tapped place, the pass of CryoSat-2 and the flag are computed in your browser. The data, the fits and the figures are kept with DVC in [geobench](https://github.com/jejjohnson/geobench/tree/main/reports/gp-three-approximations).
