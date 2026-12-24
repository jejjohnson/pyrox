---
title: "One sea level, four forms: words, symbols, checks and costs"
subtitle: "Gaussian processes · one process, four forms"
short_title: "Reference"
description: "The reference page of the introduction to Gaussian processes: glossary, symbols, when each assumption breaks, unit and number checks, the time budget, the contract, and every piece with the step that uses it."
label: "gp-start-reference"
date: "2026-12-24"
keywords: ["Gaussian processes", "glossary", "pyrox"]
abbreviations:
  FFT: Fast Fourier transform
---

+++ {"part": "abstract"}

Everything the three parts lean on, in one place: look things up here, there is no need to read it through.

+++

(gp-start-glossary)=
## Words

Point at any of these words where they first appear on a page to read its meaning there. The walkthroughs define the rest: [moment](#gp-moment-glossary), [precision](#gp-precision-glossary), [spectral](#gp-spectral-glossary) and [state space](#gp-state-space-glossary).

:::{glossary}
Gaussian process
: A probability distribution over whole curves or maps. At any finite list of places, the values follow an ordinary Gaussian, and a kernel gives its covariances.

Kernel
: The function that says how strongly the values at two places vary together, $k(d)$. At distance zero it is the variance.

Posterior
: What we believe about the curve after the readings: a best guess and a standard deviation at every place.

Sea level anomaly
: The height of the sea minus its mean over many years at the same place. It shows eddies, meanders and seasons, and not the permanent slope of the ocean.

Optimal interpolation
: The oceanographer's name for the posterior mean of a Gaussian process with a fixed kernel. Geostatistics calls it kriging.

Circulant matrix
: A matrix in which each row is the row above it, shifted by one, with the last entry coming back in at the front. The discrete Fourier transform makes any of them diagonal.
:::

(gp-start-symbols)=
## Symbols

$n = 1, \dots, N$ indexes the readings, $k$ the steps along the ring and $j$ the waves. Heights are in cm and distances in km. Nothing is standardised; we only subtract the mean of the readings.

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $x_n$, $\vect{y}$ | places along the ring, readings minus their mean | $\mathbb{R}$, $\mathbb{R}^{N}$ | km, cm |
| $f$, $\vect{f}$ | the height of the sea, and its values at the places | $\mathbb{R}$, $\mathbb{R}^{N}$ | cm |
| $L$, $\Delta$ | length of the ring, distance between two readings | $\mathbb{R}_{>0}$ | km |
| $\sigma$, $\ell$, $\sigma_\varepsilon$ | size of the bumps, lengthscale, noise; together $\gvect{\theta}$ | $\mathbb{R}_{>0}$ | cm, km, cm |
| $\mat{K}$ | covariance of the heights | $\mathbb{R}^{N \times N}$ | cm² |
| $\vect{k}_*$ | covariance between a new place and the $N$ places | $\mathbb{R}^{N}$ | cm² |
| $\mu_*$, $v_*$ | best guess and variance at a new place | $\mathbb{R}$ | cm, cm² |
| $\mat{L}$, $\gvect{\alpha}$ | Cholesky factor of $\mat{K} + \sigma_\varepsilon^2 \mat{I}$, weights of the readings | $\mathbb{R}^{N \times N}$, $\mathbb{R}^{N}$ | cm, cm⁻¹ |
| $\vect{s}_k$ | the state: height and slope at place $k$ | $\mathbb{R}^{2}$ | cm, cm km⁻¹ |
| $\lambda$ | rate of forgetting, $\sqrt{3} / \ell$ | $\mathbb{R}_{>0}$ | km⁻¹ |
| $\mat{A}_k$, $\mat{Q}_k$ | what one step keeps, and the covariance of what is new | $\mathbb{R}^{2 \times 2}$ | mixed |
| $\mat{P}_\infty$ | covariance of the state before any reading | $\mathbb{R}^{2 \times 2}$ | mixed |
| $\gmat{\Lambda}$, $\gmat{\Lambda}_\text{post}$ | precision of all states, before and after the readings | $\mathbb{R}^{2N \times 2N}$ | mixed |
| $\mat{H}$, $\mat{H}_1$ | picks the heights out of all states, or out of one | $\mathbb{R}^{N \times 2N}$, $\mathbb{R}^{1 \times 2}$ | — |
| $\mat{F}$ | discrete Fourier transform | $\mathbb{C}^{N \times N}$ | — |
| $\gvect{\gamma}$ | variance of each wave | $\mathbb{R}^{N}$ | cm² |
| $v_k$, $S_k$ | innovation at reading $k$, and its variance | $\mathbb{R}$, $\mathbb{R}_{>0}$ | cm, cm² |

(gp-start-assumptions)=
## When the assumptions break

| Assumption | Fails when | Then use |
|:--|:--|:--|
| A1 one stationary sea | the readings vary by 3.5 cm between 0° and 30° E, and by 15 cm between 270° and 300° E, so one $\sigma$ is a compromise | settings that change along the ring |
| A2 independent Gaussian noise | a whole pass is shifted, or single readings are plainly wrong | an offset per pass, or [a likelihood with heavier tails](#gp-moment-sites) |
| A3 the ocean stands still | readings are days apart: the map promises 3.1 cm and misses by 4.3 cm | a kernel in space and time |
| A4 an even, complete ring | one reading is missing, or another satellite is added | any form but the spectral one |

(gp-start-check)=
## Check

### Units: every term of the score is a pure number

- Misfit, $\vect{y}^\top (\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}$: cm × cm⁻² × cm = 1 ✓
- Best guess, $\vect{k}_*^\top \gvect{\alpha}$: cm² × cm⁻¹ = cm ✓
- One step, top row of $\mat{A}$ times the state: 0.746 × cm + 16.0 km × cm km⁻¹ = cm ✓
- Filter, $v_k^2 / S_k$: cm² / cm² = 1 ✓
- The log-determinant has a unit inside its logarithm, and so does the density. So the score changes by a constant if you switch from cm to m, and only differences between scores of the same readings mean something.

### Numbers: the ring, 508 readings

- The score of the four forms: −1674.98074061 in all of them ✓
- Its three terms: −253.75 (misfit), −954.41 (flexibility), −466.82 (constant), together −1674.98 ✓
- The misfit is close to $-N/2 = -254$, as it has to be at the best settings: each reading then surprises the model by one standard deviation on average ✓
- Covariance of the heights from the inverse of $\gmat{\Lambda}$ against the kernel: at most 6 × 10⁻¹⁰ cm² apart ✓
- $\gvect{\gamma}$ against the {term}`spectral density <Spectral density>` summed over all waves that look alike on the grid: equal to 9 digits ✓
- Correlation at one step, from the kernel and from the first entry of $\mat{A}$: 0.746 and 0.746 ✓

Lastly, two limits. With no noise ($\sigma_\varepsilon \to 0$) the map goes through every reading, and the band closes there. With no memory ($\ell \to 0$) the readings say nothing about the gaps, so the map between them falls back to the mean, with a band of $2 \sigma$.

(gp-start-budget)=
## The budget

The unit of work is **one score**. Every search for good settings is a number of scores.

| Form | 508 readings | 2,032 | 8,128 | 32,512 |
|:--|--:|--:|--:|--:|
| Moment | 5.0 ms | 224 ms | — | — |
| Precision | 2.7 ms | 6.3 ms | 25 ms | — |
| Spectral | 0.10 ms | 0.15 ms | 0.42 ms | 2.4 ms |
| State space | 3.2 ms | 9.3 ms | 37 ms | 158 ms |

A dash means that we did not run it. The moment form took 0.52 s at 4,064 readings.

**The ceiling.** The moment form stops at a matrix that fits in memory, and 8,128 readings already need 0.5 GB for one copy. The other three stop much later, but each of them needs its structure.

**The floor.** Below about a thousand readings, all four are fast, so use the moment form and think about something else.

(gp-start-contract)=
## The contract

Whatever the form, the job is the same function.

- **Takes**: places in km, readings in cm with their mean subtracted, and for the forms on a finer grid, which of the places were read
- **Gives**: the score in nats, and a mean and a variance of the height at each place
- **Needs**: fixed settings, Gaussian noise, and the structure of the form ([Part 3](#gp-start-cheap))
- **Promises**: the exact answer, so any two forms that both apply can check each other
- **Does not promise**: that the model is right, or that the settings are known
- **Costs**: see [the budget](#gp-start-budget)

:::{dropdown} Code: the contract, and two forms that keep it

```python
from collections.abc import Callable

from jaxtyping import Array, Float

# Shapes: N places, of which N_obs were read

# Types
# x ∈ ℝ^N, in km along the ring
Places = Float[Array, " place"]
# y ∈ ℝ^N, in cm, 0 where nothing was read
Readings = Float[Array, " place"]
# 1 where a satellite read the height, 0 elsewhere
WasRead = Float[Array, " place"]
# log p(y ∣ θ), in nats
Score = Float[Array, ""]
# μ and v at every place, in cm and cm²
Map = Float[Array, " place"]

# Function
# (x, y, read) ↦ (log p(y ∣ θ), μ, v)
Form = Callable[[Places, Readings, WasRead], tuple[Score, Map, Map]]

# Use
forms: dict[str, Form] = {"precision": by_precision, "state space": by_walking}
for name, form in forms.items():
    score, mean, variance = form(place[:, 0], y, jnp.ones(N_obs))
    print(
        f"{name:12s} {score:.6f} nats, first place {mean[0]:.2f} ± {variance[0] ** 0.5:.2f} cm"
    )
```
:::

(gp-start-pieces)=
## The pieces

The method in one sentence: we put a Gaussian process on the height of the sea, condition it on the readings in whichever form makes that cheap, and score the settings with the same numbers.

### The nouns

**The readings** are the places and the heights. **The kernel** says how heights vary together. **The structure** is what the kernel and the places allow: a full table, a sparse matrix, a set of waves or a chain of steps.

### The verbs

**Condition** on the readings to get the map. **Score** the settings. **Draw** curves from the model.

### The adverbs

The four forms: *by pairs*, *by neighbours*, *by waves* and *step by step*. Swapping one for another changes the cost and not the answer.

### The noun phrases

**`GPPrior`** holds a kernel and places, and **`ConditionedGP`** is what you get back once it has seen the readings.

(gp-start-every-piece)=
## Every piece in one table

:::{dropdown} Table: 14 rows: each piece, its role, and the step that uses it

| Piece | Rung | Kind | Used in | Open it? |
|:--|:--|:--|:--|:--|
| `Matern` | ⓪ structure | class (kernellib) | [Step 1](#gp-start-step-1) | floor |
| `RingKernel` | ⓪ structure | class you write | [Step 1](#gp-start-step-1) | floor |
| `MaternSDE` | ⓪ structure | class (gaussx_infer) | [Step 5](#gp-start-step-5) | opens |
| `SparseOperator` | ⓪ structure | class (gaussx_linalg) | [Step 6](#gp-start-step-6) | floor |
| `circulant_from_symbol` | ⓪ structure | function (gaussx_linalg) | [Step 7](#gp-start-step-7) | floor |
| `GPPrior.log_marginal`, `GPPrior.condition` | ① primitive | methods (pyrox_gp) | [Step 4](#gp-start-step-4) | opens |
| `ring_precision` | ① primitive | function you write | [Step 6](#gp-start-step-6) | floor |
| `sparse_cholesky` | ① primitive | function (gaussx_linalg) | [Step 6](#gp-start-step-6) | opens |
| `log_marginal_likelihood`, `solve` | ① primitive | functions (gaussx_infer, gaussx_linalg) | [Step 7](#gp-start-step-7) | floor |
| `kalman_filter`, `rts_smoother` | ① primitive | functions (gaussx_infer) | [Step 8](#gp-start-step-8) | opens |
| `close_ring` | ① primitive | function you write | [Step 8](#gp-start-step-8) | floor |
| `GPPrior`, `ConditionedGP` | ③ model | classes (pyrox_gp) | [Step 1](#gp-start-step-1), [4](#gp-start-step-4) | opens |
| `by_precision` | ④ algorithm | function you write | [Step 6](#gp-start-step-6) | opens |
| `by_walking` | ④ algorithm | function you write | [Step 8](#gp-start-step-8) | opens |
:::

## How it was run

Every snippet was run in the order of the pages, against pyrox `main` (1a23eb6), kernellib 0.0.24 and gaussx 0.10.0, in float64. The settings were fitted by maximising the score with the same code, and then rounded. The times are the best of three runs after compiling, on a 4-core 2.1 GHz machine. The figures compute in your browser: the small matrices, the two places, the curves and the dials are the same equations written once more in JavaScript, and the map, the times and the readings come from the runs. The coastlines in the ring figure are from Natural Earth.
