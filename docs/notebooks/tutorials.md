---
title: Gaussian process tutorials
subtitle: "The contents: 70 notebooks in five parts"
short_title: Tutorials
description: "The contents of the pyrox Gaussian-process tutorials: 70 notebooks in 21 chapters and five parts, with what each chapter is, its essence, its objectives, its key equations, and what exists today."
---

+++ {"part": "abstract"}

A Gaussian process is a distribution over functions, $f \sim \mathcal{GP}(\mu, k)$, fixed by a mean function $\mu$ and a kernel $k$.
These tutorials teach it in five parts, each answering one question: which form of the Gaussian is cheap, what to give up when none is, what else is unknown, what changes with more than one function, and whether the result can be trusted and used.
This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the key equations and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea.
Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.
Parts are read in order; inside Part I, [chapters 1 and 2](#gp-ch1) come first and chapters 3 to 6 can then be read in any order.
Each step is checked against an exact answer where one exists: a closed form, a dense solve or a reference implementation.

Three marks say where a notebook stands:
- **exists**: an executed notebook in these docs covers it today (in chapters 1 and 10, sometimes a page whose code was run), and its link is in the row; **port**: one exists in a sister library's docs or the research notebook; **draft** or **new**: it is still to be finished or written;
- **★** marks material that no earlier version of this curriculum had;
- **⚒** marks a notebook that needs something built in one of the libraries first, often for only part of it; the pieces are listed [at the end](#gp-build-list).

The *IDs* column points to the sections of the Gaussian-process master list, the older list of topics this page was cut from.
A dash means that list has no entry for it.
Building a kernel, and every use of one that needs no probability, is taught in kernellib's [kernel tutorials](https://jejjohnson.github.io/kernellib/tutorials/); the links below say "kernel series" when they go there.
The notation is that of the [equation bank](../equations.md), and $\mat{A} = \mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$ stands for the covariance of the noisy data throughout.

(gp-walkthroughs)=
## Start here, then start to finish

**New to Gaussian processes, or to pyrox?** Begin with [one sea level, four forms](#gp-start): ten days of satellite readings around Antarctica, mapped in four ways that give the same answer.
It is [chapter 1](#gp-ch1) of this list, on three short pages.
Its sequel, [one posterior, three approximations](#gp-approx), opens [Part II](#gp-part-2): a patch of the same ocean where none of the four forms is cheap, solved exactly and then approximated in three ways.
The third one, [one model, every unknown](#gp-unknowns), opens [Part III](#gp-part-3): floats that are lost under the winter ice of the Weddell Sea, and a model that admits what it doesn't know about them.
The fourth one, [many functions, one covariance](#gp-many), opens [Part IV](#gp-part-4): sea level, current and temperature in the Kuroshio, from seven satellites and thirteen drifting buoys that help each other.

The notebooks below each open one idea.
If you would rather see one whole problem solved, each form also has a walkthrough on real data: the model, every way of doing the inference in pyrox, the solved example, and what it costs.
All four keep the uncertainty of the hyperparameters, and each is four or five short pages.

| Walkthrough | Real data | Choose this form when | Notebooks |
| --- | --- | --- | --- |
| [Moment](#gp-moment) | 149 weather stations in Spain | there are up to a few thousand points, anywhere | [chapter 3](#gp-ch3) |
| [Precision](#gp-precision) | satellite sea-surface temperature | the field is a map and most of the prior's links are local | [chapter 4](#gp-ch4) |
| [Spectral](#gp-spectral) | sea level in the tropical Pacific | the field is smooth, so a few hundred waves are enough | [chapter 5](#gp-ch5) |
| [State space](#gp-state-space) | the Florida Current, measured by a cable | the data are a long time series | [chapter 6](#gp-ch6) |

(gp-levels-roles)=
## Levels and roles

The whole series is one sentence: **put a prior on a function, condition it on data in whichever form makes that cheap, keep the posterior, then check it and use it.**
Every chapter opens one word of that sentence, and every notebook opens one word of its chapter.
So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.**
Level 1 runs all of it on one problem, which is what chapter 1 and the capstones do.
Level 2 opens one piece, and level 3 opens one piece of that.
We stop there: what a level 3 notebook takes as given, such as one Cholesky factor or one kernel evaluation, is taught in gaussx and kernellib.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).
It is relative, so the same subject can be a noun in one chapter and an adverb in another.

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#gp-ch2), [9](#gp-ch9), [12](#gp-ch12) to [16](#gp-ch16) | a kernel, a likelihood, a grid with holes |
| adjective | what is it like, and what does that allow? | [3.3](#gp-ch3), [14.3](#gp-uneven), [15.3](#gp-winds) | separable, uneven noise, divergence-free |
| verb | what is done? | [17](#gp-ch17), [18](#gp-ch18), and the first notebook of each form | condition, sample, predict, score |
| adverb | how, and what could you swap? | [3](#gp-ch3) to [6](#gp-ch6), [8](#gp-ch8) | as a spectrum, by conjugate gradients |
| noun phrase | what holds the answer? | [10](#gp-ch10), [11](#gp-ch11) | an approximate posterior and its inducing points |
| sentence | what does the whole thing do? | [1](#gp-ch1), [19](#gp-ch19) to [21](#gp-ch21) | a sea-surface-height map from satellite tracks |

An adjective is a property of a noun: an assumption that makes a method cheap or valid.
The covariance of sea-surface height on a full grid is the noun, and "separable in space and time" is the adjective that lets [3.3](#gp-ch3) solve it with two small eigendecompositions.
We use it only where the property is what the notebook teaches.

The roles also say what an approximation costs you.
In Part II, approximating the solver changes an adverb, approximating the model changes a noun, and approximating the posterior changes the noun phrase.
Swapping one of the four forms for another is exact, whereas the solvers of chapter 8 and the inference schemes of chapter 11 aim at the same answer and trade accuracy for time.
MAP in [13.3](#gp-ridge) is the exception: it keeps one value of the hyperparameters, so it drops the average over them.

Three entries are marked **mixed**, because one role would hide what they teach.
[Chapter 7](#gp-ch7) collects what the forms share, [9.6](#gp-local) combines many small posteriors that come from no single prior, and [10.1](#gp-fitc-vfe) compares a changed noun (FITC) with a changed noun phrase (VFE).

**What you call is the main object you import, and its rung on the same ladder.**
The two can differ because a role looks up at the chapter above it, whereas a rung stays with the object wherever it is used.
[8.1](#gp-ch8) is a verb (solve and score), but what you import is `PreconditionedCGSolver`, a strategy.

| Rung | What it is | Same word as |
| --- | --- | --- |
| structure | what the calls act on, such as a kernel or a Kronecker product | noun |
| primitive | one call on it | verb |
| strategy | settings that say how to compute | adverb |
| model | an object that holds meaning and state | noun phrase |
| algorithm | a method over models, as one function | sentence |
| step | one transformation with its settings, ready to chain | sentence with its settings |
| recipe | steps chained into one job | paragraph |
| setup | builds a structure or a model's state once, beside the ladder | none |

An adjective has no rung, because you import the object that has the property, not the property itself.
No notebook is a recipe yet, because each one calls the pieces directly; the capstones are where we expect the first ones.
"Recipe" here is the ladder's word, not gaussx's name for its top layer, most of which the ladder calls algorithms.
A dash means that the notebook is still to be written and its row names no code yet, or that its source is not in these libraries.

(gp-contents-tree)=
## The contents

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook covers it today, ◐ part of it exists here or in a sister library, ○ it is still to be written.

```text
L1    sentence                Gaussian processes (70)
                              ├── I · One Gaussian, four forms (19): which form is cheap?
                              │   ├── START HERE
L1    sentence                │   │   ├── 1  One process, four forms
L2  ✓ verb         model      │   │   │   ├── 1.1  One Matérn process, written four ways
L2  ✓ adverb                  │   │   │   └── 1.2  What each form makes cheap
L2    noun                    │   │   └── 2  From a kernel to a prior  (building kernels: the kernellib series)
L3  ✓ noun         model      │   │       └── 2.1  Draws, hyperparameters as random variables, and checking the prior
                              │   ├── THE FOUR FORMS, EXACTLY
L2    adverb                  │   │   ├── 3  Moment
L3  ✓ verb         model      │   │   │   ├── 3.1  The dense solve: posterior and evidence
L3  ✓ noun         model      │   │   │   ├── 3.2  Linear observations: derivatives, boundaries, footprints
L3  ✓ adjective    structure  │   │   │   ├── 3.3  Composed: Kronecker on a full grid
L3  ✓ noun         structure  │   │   │   └── 3.4  Composed: sums, trend + season + space
L2    adverb                  │   │   ├── 4  Precision
L3  ✓ verb         model      │   │   │   ├── 4.1  Conditioning by adding: a Markov chain
L3  ✓ noun         structure  │   │   │   ├── 4.2  Areal GMRFs: CAR, ICAR, BYM2
L3  ✓ noun         structure  │   │   │   └── 4.3  Composed: space ⊗ time, stacked fields  ★
L2    adverb                  │   │   ├── 5  Spectral
L3  ✓ verb         setup      │   │   │   ├── 5.1  The periodic grid: solve by FFT
L3  ✓ noun         structure  │   │   │   ├── 5.2  Spectral mixtures, fitted to data
L3  ✓ noun         setup      │   │   │   └── 5.3  Composed: 2-D grids, products, sums  ★
L2    adverb                  │   │   └── 6  State space
L3  ✓ verb         model      │   │       ├── 6.1  Matérn as an SDE: Kalman filter and streaming
L3  ✓ verb         model      │   │       ├── 6.2  Training through the filter
L3  ✓ noun         model      │   │       ├── 6.3  Composed: space–time, changepoints  ⚒
L3  ✓ noun         model      │   │       └── 6.4  Composed: many sites, shared and local
                              │   └── ACROSS THE FORMS
L2    mixed                   │       └── 7  What the forms share
L3  ✓ noun         structure  │           ├── 7.1  One graph, two ways: sparse precision and eigenvectors
L3  ✓ verb         algorithm  │           └── 7.2  Matheron's rule: condition a sample, not a covariance
                              ├── II · One posterior, three approximations (26): what do you give up when no form is cheap?
                              │   ├── APPROXIMATE THE SOLVER
L2    adverb                  │   │   └── 8  Products instead of factors
L3  ✓ verb         strategy   │   │       ├── 8.1  Preconditioned CG: mean and evidence
L3  ✓ verb         model      │   │       ├── 8.2  Pathwise samples: one solve per draw
L3  ✓ verb         setup      │   │       ├── 8.3  Predicting: caches and stochastic variances
L3  ✓ noun         model      │   │       ├── 8.4  A grid with holes: latent Kronecker  ★
L3  ✓ adverb       strategy   │   │       ├── 8.5  Beyond CG: stochastic dual descent  ★
L3  ✓ adverb       setup      │   │       └── 8.6  Stopping early: the solver's error as uncertainty  ★
                              │   ├── APPROXIMATE THE MODEL
L2    noun                    │   │   └── 9  A simpler prior
L3  ✓ noun         setup      │   │       ├── 9.1  Moment: low rank, from Woodbury to KISS-GP
L3  ✓ noun         structure  │   │       ├── 9.2  Precision: SPDE on a mesh
L3  ✓ noun         model      │   │       ├── 9.3  Precision: Vecchia, few neighbours  ★
L3  ✓ noun         structure  │   │       ├── 9.4  Spectral: random features, Hilbert space
L3  ✓ noun         structure  │   │       ├── 9.5  State space: truncated harmonics, RBF  ★
L3  ✓ mixed        setup      │   │       ├── 9.6  Any form: local GPs, neighbourhoods and experts  ★
L3  ✓ noun         model      │   │       └── 9.7  Two at once: low rank plus neighbours  ★
                              │   └── APPROXIMATE THE POSTERIOR
L2    noun phrase             │       ├── 10 Because there is too much data
L3  ✓ mixed                   │       │   ├── 10.1 Same inducing points, two meanings: FITC and VFE
L3  ✓ verb         model      │       │   ├── 10.2 SVGP and mini-batches
L3  ✓ noun phrase  model      │       │   ├── 10.3 Guide families and inter-domain features
L3  ✓ verb         algorithm  │       │   ├── 10.4 SVGP as linear algebra
L3  ✓ noun         structure  │       │   ├── 10.5 Variational Fourier and spherical harmonics
L3  ✓ noun phrase  model      │       │   ├── 10.6 Sparse Markov GPs
L3  ✓ verb         model      │       │   └── 10.7 Decoupled samples: Matheron with inducing points
L2    noun phrase             │       └── 11 Because the likelihood isn't Gaussian
L3  ✓ noun         structure  │           ├── 11.1 The zoo: classes, counts, limits, monotone, positive
L3  ✓ noun phrase  model      │           ├── 11.2 Gaussian sites, and expectations under a Gaussian
L3  ✓ adverb       strategy   │           ├── 11.3 From Newton to Laplace, and its relatives
L3  ✓ adverb       strategy   │           ├── 11.4 Expectation propagation
L3  ✓ adverb       algorithm  │           ├── 11.5 Variational inference
L3  ✓ adverb       algorithm  │           └── 11.6 Sites in the fast forms: INLA and Markov GPs
                              ├── III · One model, every unknown (11): what else don't you know?
L2    noun                    │   ├── 12 The prior: m and k
L3  ✓ noun                    │   │   ├── 12.1 Mean: trends, and physics plus a GP  ★ ⚒
L3  ✓ noun                    │   │   └── 12.2 Kernel: let a network find the inputs
L2    noun                    │   ├── 13 The hyperparameters: θ
L3  ✓ adverb       model      │   │   ├── 13.1 Moment form: marginal, centred, non-centred
L3  ✓ adverb       model      │   │   ├── 13.2 Priors in the other three forms
L3  ✓ adverb                  │   │   ├── 13.3 MAP and NUTS, and what the data can't identify
L3  ✓ adverb       algorithm  │   │   ├── 13.4 Ensembles of fits
L3  ✓ noun                    │   │   └── 13.5 Groups: hierarchical GPs
L2    noun                    │   └── 14 The data: x and y
L3  ✓ verb         algorithm  │       ├── 14.1 Predicting at uncertain inputs
L3  ✓ noun         algorithm  │       ├── 14.2 GP-LVM: when no input is known
L3  ✓ adjective    structure  │       ├── 14.3 Uneven noise: a heteroscedastic GP
L3  ✓ noun         model      │       └── 14.4 Gaps and limits: missing, censored, missing for a reason  ★
                              ├── IV · Many functions, one covariance (5): what if there is more than one function?
L2    noun                    │   ├── 15 Vectors of GPs
L3  ✓ adverb                  │   │   ├── 15.1 Side by side: many GPs at once
L3  ✓ noun         structure  │   │   ├── 15.2 Mixed: ICM, LMC, coarse and fine simulators
L3  ✓ adjective    structure  │   │   └── 15.3 Tied by physics: curl-free, divergence-free  ★
L2    noun                    │   └── 16 Stacked
L3  ✓ noun         model      │       ├── 16.1 The layers: inducing points or random features  ★
L3  ✓ verb                    │       └── 16.2 Between layers: random samples or sigma points  ★
                              └── V · Put it to work (9): can you trust it, and what will you do with it?
L2    verb                        ├── 17 Check
L3  ✓ verb         primitive      │   ├── 17.1 Evidence, leave-one-out, and why they disagree
L3  ✓ verb                        │   └── 17.2 Scores: CRPS, coverage, rank histograms
L2    verb                        ├── 18 Decide
L3  ✓ verb                        │   ├── 18.1 Bayesian optimisation and emulators
L3  ✓ verb                        │   └── 18.2 Sensor placement: where to measure next
                                  └── CAPSTONES: the same four decisions, different answers
L1  ○ sentence     structure          ├── 19 Ocean:    19.1 A sea-surface-height map from satellite tracks  ★
L1  ○ sentence                        ├── 20 Extremes: 20.1 Return levels in space and time  (pyrox-xtreme)  ★
L1    sentence                        └── 21 Methane: one chain, three questions  (plumax)
L1  ○ sentence                            ├── 21.1 Retrieval: how much gas is in each pixel?  ★
L1  ○ sentence                            ├── 21.2 Emission: how fast is the source leaking?  ★
L1  ○ sentence     model                  └── 21.3 Persistency: is it on, and when will it be on again?  ★ ⚒
```

(gp-course)=
## The series

**What it is.**
Every Gaussian-process method is a way to evaluate, condition or approximate one multivariate Gaussian.
The methods are usually met one at a time, as a kernel, a Kalman filter, a mesh or a set of inducing points, and they look like different subjects.
This series puts them in one order.
It starts with the one Gaussian and its four equivalent forms, and uses whichever form the problem makes cheap.
When none is cheap, it says exactly what gets approximated.
Only then does it open up the rest of the model: the mean, the kernel, the hyperparameters, the inputs and the gaps in the data.

**The essence.** A Gaussian process is one Gaussian; choose the form that makes it cheap, know what you approximated when none is, and put a distribution on whatever else you don't know.

**Objectives.** By the end of the series you can:
- pick the form of a Gaussian that a problem's geometry makes cheap, and say what breaks it;
- name what an approximation changes (the solver, the model or the posterior) and how its error shows;
- put priors on a mean, a kernel, hyperparameters and inputs, and infer them together;
- model several functions as one Gaussian, and know when a stack of them stops being Gaussian;
- check a fitted model against held-out data and use it to make a decision.

**The running example** of Part I is a sea-surface-height field with a Matérn covariance in space, a Matérn covariance in time and a few cosines for the season.
Chapter 1 opens with the simplest version of it, on real readings: one ring of ocean, in space only.
The field lives on an evenly spaced periodic grid, so it can be written exactly in all four forms and every notebook can be checked against the others.
Two choices make that true: the spatial Matérn is the one defined on the grid itself, whose precision is sparse with nothing dropped, and the filter in time also carries its first state, which closes the periodic loop.
In time, the sparse precision is the one over the state, the function together with its derivatives; the precision of the function values alone is dense.

(gp-part-1)=
## Part I · One Gaussian, four forms

*Which form is cheap?*

**What it is.**
The moment, precision, spectral and state-space forms are not four models but four coordinate systems for one Gaussian measure.
Changing form never changes the distribution; it changes which operations are cheap and which cost $O(N^3)$.

**The essence.** There is one Gaussian and there are four ways to write it, and choosing the one that fits the problem is most of the work.

**Objectives.** By the end of the part you can:
- write one process in all four forms and check that they agree;
- turn a kernel and what you know about its hyperparameters into a prior, and check it before using data;
- condition exactly in each form, on one piece and on pieces multiplied or added together;
- say which feature of a problem (a gap, a trend, an irregular grid) breaks which form.

| Form | Core object | Cheap | Painful | Typical cost | Approximated by |
| --- | --- | --- | --- | --- | --- |
| Moment | $\gvect{\mu}$, $\gmat{\Sigma}$ with $\Sigma_{ij} = k(\vect{x}_i, \vect{x}_j)$ | marginalising (slice $\gmat{\Sigma}$) | conditioning, inverting | $O(N^3)$ dense | its rank |
| Precision | $\gvect{\eta} = \gmat{\Lambda} \gvect{\mu}$, $\gmat{\Lambda} = \gmat{\Sigma}^{-1}$ | conditioning, fusing (add $\gmat{\Lambda}$) | marginalising (needs $\mathrm{diag}(\gmat{\Lambda}^{-1})$) | $O(N^{3/2})$ sparse in 2-D | its neighbours |
| Spectral | $S(\omega)$, or eigenpairs | inverting, differentiating | irregular grids, local features | $O(N \log N)$ by FFT | its number of modes |
| State space | $\mat{F}, \mat{L}, \mat{H}$ (or $\mat{A}_k, \mat{Q}_k, \mat{H}$ in steps) | filtering and smoothing in time | more than one dimension | $O(N d^3)$ in 1-D | its state |

**The bridges.**
Inverting $\gmat{\Sigma}$ gives $\gmat{\Lambda}$: slicing $\gmat{\Sigma}$ marginalises, slicing $\gmat{\Lambda}$ conditions, and adding precisions fuses independent evidence.
Bochner's theorem and the FFT turn a stationary kernel into its spectral density.
A rational spectral density factorises as $S(\omega) = {\vert G(i\omega) \vert}^2$, which is a linear SDE.
Unrolling that SDE over time gives a block-tridiagonal joint precision, so a Kalman filter and its smoother are a banded Cholesky factorisation and its back-substitution.

**The sweet spot and where it breaks.**
All four forms are exact translates of one another for a 1-D stationary Matérn process with half-integer smoothness $\nu = p + \frac{1}{2}$.
Leaving rational spectra (the RBF kernel) breaks exact state space and local precision.
Leaving stationarity or regular grids breaks exact spectral diagonalisation.
Leaving one dimension breaks the causal ordering behind linear-time state space, which is why space–time models are state space in time and something else in space.

**Three cautions.**
The Fourier basis diagonalises $\gmat{\Sigma}$ exactly only on a periodic grid; on a finite non-periodic one the covariance is Toeplitz, and circulant embedding gives exact samples and products but not an exact inverse.
Low rank is a compressed moment form, not a fifth form.
The four forms describe the prior and a Gaussian posterior; likelihoods and hyperparameters are separate questions, so they wait for Parts II and III.

**The rule for "exactly".**
Nothing in chapters 3 to 6 has an approximation error.
Each form starts with one piece, then composes pieces by multiplying them (space × time) and by adding them (trend + season).

| Form | One piece | Multiply | Add |
| --- | --- | --- | --- |
| Moment | dense $\gmat{\Sigma}$ | $\gmat{\Sigma}_t \otimes \gmat{\Sigma}_s$ | $\gmat{\Sigma}_1 + \gmat{\Sigma}_2$ |
| Precision | sparse $\gmat{\Lambda}$ | $\gmat{\Lambda}_t \otimes \gmat{\Lambda}_s$ | stack the fields (precisions do not add) |
| Spectral | $S(\omega)$ on a grid | $S_s(\omega_s) S_t(\omega_t)$ | $S_1 + S_2$ |
| State space | a short state | one state per place | stack the states |

(gp-ch1)=
### 1 · One process, four forms

**Level 1 · sentence.** The whole method on one small problem, before any piece of it is opened.

**ELI5.**
You want a map of sea level, and four colleagues each have their own way to make it.
One writes down how every pair of places moves together, and one only asks each place about its neighbours.
One splits the sea into patterns of different sizes, and one walks through the days in order, correcting as it goes.
They look like four unrelated methods, yet on the same data they draw the same map, because they describe the same thing.
What differs is how long each one takes, and that depends on the shape of your data.

**What it is.**
One Matérn-3/2 process on one periodic grid, a ring of ocean with 508 satellite readings of sea level, is written as a covariance matrix, a sparse precision, a spectrum and a Kalman filter.
The sparse precision is over the function and its slope at every point, because the function values alone have a dense one.
The four log-likelihoods of the same data are then computed and compared.
The second part times the same jobs (score, map with error bars, draw) in each form, the score also as the grid grows, and then breaks the setup on purpose.

**The essence.** Four programs with nothing in common return the same number, because they evaluate the same Gaussian.

**Objectives.** By the end of the chapter you can:
- convert a Matérn process between its covariance, precision, spectrum and SDE;
- predict which operation is cheap in which form before timing it;
- say which form survives a change of kernel, of grid or of dimension.

**Key equations**
- Moment form: $\vect{f} \sim \mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$ with $\Sigma_{ij} = k(\vect{x}_i, \vect{x}_j)$
- Precision form: $\log p(\vect{f}) = -\frac{1}{2} \vect{f}^\top \gmat{\Lambda} \vect{f} + \gvect{\eta}^\top \vect{f} + c$ with $\gmat{\Lambda} = \gmat{\Sigma}^{-1}$ and $\gvect{\eta} = \gmat{\Lambda} \gvect{\mu}$; for this process it is sparse once $\vect{f}$ is replaced by the state $\vect{s} = (f, f')$ at every point
- Spectral form: $S(\omega) = \int k(\tau) e^{-i \omega \tau} \mathrm{d}\tau$, and on a periodic grid $\gmat{\Sigma} = \mathcal{F}^{-1} \mathrm{diag}(\vect{s}) \mathcal{F}$
- State-space form: $\mathrm{d}\vect{s}(t) = \mat{F} \vect{s}(t) \mathrm{d}t + \mat{L} \mathrm{d}\vect{w}(t)$ and $f(t) = \mat{H} \vect{s}(t)$
- The Matérn sweet spot in 1-D: $S(\omega) \propto (\kappa^2 + \omega^2)^{-(p + 1)}$ for $\nu = p + \frac{1}{2}$, and $(\kappa^2 - \Delta)^{\alpha/2} f = \mathcal{W}$ with $\alpha = \nu + \frac{1}{2}$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 | One Matérn process, written four ways | verb | `GPPrior` (model) | one log-likelihood computed four ways, agreement to round-off, a precision that is sparse over values and slopes but dense over values alone, the bridges as code | — | exists: [the data and the idea](#gp-start), then [the same answer, four times](#gp-start-forms) |
| 1.2 | What each form makes cheap | adverb | — | one score timed against $N$, the map and a draw at one size, then an irregular grid, a non-rational kernel and a second dimension | — | exists: [what each form makes cheap](#gp-start-cheap) |

(gp-ch2)=
### 2 · From a kernel to a prior

**Level 2 · noun.** The prior, which is what every later chapter conditions.

**ELI5.**
A satellite measures the height of the sea along thin lines, and you want a map of everything in between.
Before you look at a single measurement, ask your model to draw twenty maps it would believe.
If they show waves as tall as a house, or a sea as flat as a table, the model is already wrong and the data will have to fight it.
You don't know the right height exactly, but you do know it is tens of centimetres and not tens of metres, and that patches are tens to hundreds of kilometres wide.
So you tell the model that range instead of one number, draw twenty maps again, and go on when they look like a sea.

**What it is.**
A kernel becomes a prior when it is used as the covariance of a Gaussian, and draws from that Gaussian show what the kernel believes.
Its hyperparameters are seldom known, so they get distributions of their own, and the prior over functions becomes a mixture of Gaussians.
The chapter chooses those distributions from statements a scientist can make, such as "the length is almost certainly between 50 and 500 km", and then compares draws with what is already known.
How to build the kernel itself is the subject of the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/), and the table below says where.

**The essence.** A kernel and a distribution over its hyperparameters is a claim about functions, so draw some and look before you fit anything.

**Objectives.** By the end of the chapter you can:
- draw functions from a kernel and read amplitude, length and smoothness from them;
- turn a statement about heights and distances into a distribution over hyperparameters;
- say why the prior stops being Gaussian once the hyperparameters are random;
- compare a summary of the draws with what is known, and change the prior when they disagree.

**Key equations**
- A draw, with the hyperparameters fixed: $\vect{f} = \vect{m} + \mat{L}_{\gvect{\theta}} \vect{z}$ with $\mat{K}_{\gvect{\theta}} = \mat{L}_{\gvect{\theta}} \mat{L}_{\gvect{\theta}}^\top$ and $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})$
- With random hyperparameters: $p(\vect{f}) = \int \mathcal{N}(\vect{f} \mid \vect{m}, \mat{K}_{\gvect{\theta}}) p(\gvect{\theta}) \mathrm{d}\gvect{\theta}$, which is no longer Gaussian; a random amplitude gives it heavier tails
- A prior from a range: choose $p(\ell)$ so that $P(\ell < \ell_{\mathrm{low}}) = P(\ell > \ell_{\mathrm{high}}) = 0.01$
- A check for the length, for a smooth stationary kernel with mean zero: $f$ crosses zero $\frac{1}{\pi} \sqrt{-k''(0) / k(0)}$ times per unit of distance on average, which is $\frac{1}{\pi \ell}$ for the RBF
- What the model expects to measure: $\tilde{\vect{y}} = \vect{f} + \gvect{\varepsilon}$ with $\vect{f}$ and the noise drawn from the prior

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 | Draws, hyperparameters as random variables, and checking the prior | noun | `GPPrior` (model) | kernels as NumPyro models, a range turned into a prior, a mixture with heavy tails, crossings and heights as checks, a prior that fails and its repair | — | exists, [draws, random hyperparameters and a checked prior](02_priors/00_kernel_to_prior.ipynb) |

**Where each kernel is taught.**
The kernel series teaches the parts, and each one comes back in this series where a Gaussian makes use of it.

| You want | Kernel series | It comes back here in |
| --- | --- | --- |
| base kernels; add, multiply, scale | [2.1, 2.2](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch2) | [3.4](#gp-ch3), [5.3](#gp-ch5) |
| a length per column, a tilt, a warp | [2.3](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch2) | [12.2](#gp-deep-kernel) |
| a kernel from any basis | [2.4](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch2) | [9.4](#gp-ch9) |
| a kernel from its spectrum | [2.5](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch2) | [5.2](#gp-ch5) |
| one kernel for many outputs | [2.6](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch2) | [15.2](#gp-mixed) |
| a check that a kernel is valid | [3.1](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch3) | every notebook |
| a length that changes, moving fields | [12.2, 12.3](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch12) | [5.3](#gp-ch5) |
| spheres | [chapter 13](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch13) | [10.5](#gp-harmonic-features) |
| graphs, meshes, rivers | [chapter 14](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch14) | [7.1](#gp-ch7), [9.2](#gp-ch9) |
| currents and winds | [chapter 15](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch15) | [15.3](#gp-winds) |
| values and slopes together | [11.1](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch11) | [3.2](#gp-ch3) |

**What a choice of kernel does to the four forms.**
A tilt that mixes space and time keeps a kernel stationary but generally loses the Kronecker structure.
A nonlinear warp generally loses stationarity, though an increasing stretch of time keeps a state-space form exact.
A stable linear SDE started in its stationary state gives exactly one kernel, but going back there are many SDEs to choose from, and a finite state needs a rational spectrum: the half-integer Matérns have one and the RBF does not.
These are the bridges of [chapter 1](#gp-ch1) read in both directions, and the SDE side returns in [6.1](#gp-ch6).

(gp-ch3)=
### 3 · Moment

**Level 2 · adverb.** How the Gaussian is stored: as a covariance.

**ELI5.**
A few dozen buoys each report the height of the sea, and you want the height at a spot between them.
You could take the average, but two buoys side by side mostly tell you the same thing and shouldn't count twice, and a distant one should count for less.
This chapter works out the right share for every buoy in one go, and how sure to be of the result.
The reports don't have to be heights at a point: a slope, or an average over a wide patch, goes into the same calculation.
And when the measurements fill a complete, regular grid, one big calculation splits into two small ones.

**What it is.**
The moment form works with the covariance matrix itself.
Conditioning is one dense solve, and that solve gives the posterior mean, the posterior variance and the evidence.
Any linear function of the field (a derivative, an average over a satellite footprint, a value held at a boundary) is jointly Gaussian with it, so it can be observed or predicted the same way.
On a full grid the covariance is a Kronecker product, and the solve stays exact at sizes a dense one cannot reach.

**The essence.** Conditioning a Gaussian is one linear solve, and everything else in the moment form is a way to make that solve smaller.

**Objectives.** By the end of the chapter you can:
- compute a posterior and its evidence from one Cholesky factor, and say what the jitter is for;
- condition on derivatives, boundary values and area averages;
- solve a space × time problem by the eigendecompositions of its two small factors;
- split a posterior into the parts of an additive model.

**Key equations**
- Posterior: $m_*(\vect{x}_*) = \vect{k}_*^\top \mat{A}^{-1} \vect{y}$ and $v_*(\vect{x}_*) = k(\vect{x}_*, \vect{x}_*) - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*$
- Evidence: $\log p(\vect{y}) = -\frac{1}{2} \vect{y}^\top \mat{A}^{-1} \vect{y} - \frac{1}{2} \log |\mat{A}| - \frac{N}{2} \log 2\pi$
- Linear observations: $\mathrm{cov}(\mathcal{L}f(\vect{x}), f(\vect{x}')) = \mathcal{L}_{\vect{x}} k(\vect{x}, \vect{x}')$ and $\mathrm{cov}(\mathcal{L}f(\vect{x}), \mathcal{L}f(\vect{x}')) = \mathcal{L}_{\vect{x}} \mathcal{L}_{\vect{x}'} k(\vect{x}, \vect{x}')$
- Full grid: $\mat{K} = \mat{K}_t \otimes \mat{K}_s$ and $(\mat{K} + \sigma_\varepsilon^2 \mat{I})^{-1} = (\mat{Q}_t \otimes \mat{Q}_s) (\gmat{\Lambda}_t \otimes \gmat{\Lambda}_s + \sigma_\varepsilon^2 \mat{I})^{-1} (\mat{Q}_t \otimes \mat{Q}_s)^\top$
- Parts of a sum: $f = \sum_i f_i$ and $\mathbb{E}[\vect{f}_i \mid \vect{y}] = \mat{K}_i (\sum_j \mat{K}_j + \sigma_\varepsilon^2 \mat{I})^{-1} \vect{y}$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 | The dense solve: posterior and evidence | verb | `GPPrior` (model) | conditioning by a Schur complement, data fit against complexity, known noise that differs per point; *numerics:* jitter and float32 | 3.2, 3.3, 3.9 | exists, [exact regression](exact_gp_regression.ipynb) |
| 3.2 | Linear observations: derivatives, boundaries, footprints | noun | `GPPrior` (model) | any linear operator, for observing and for predicting; blurred satellite pixels; sensitivities with error bars | 3.16, 3.17 | exists, [linear observations](#gp-linear) and [predicting and observing gradients](gp_derivatives.ipynb) |
| 3.3 | Composed: Kronecker on a full grid | adjective | `Kronecker` (structure) | Roth's lemma, two small eigendecompositions, the evidence; what one missing reading breaks, and how to patch it | 4.1, 4.5 | exists, [one big solve becomes two small ones](#gp-grid) |
| 3.4 | Composed: sums, trend + season + space | noun | `SumOfKroneckers` (structure) | additive models, reading one component, a sum of two Kronecker products | 4.3, 4.4 | exists, [trend + season + space](#gp-sums) |

(gp-ch4)=
### 4 · Precision

**Level 2 · adverb.** How the Gaussian is stored: as an inverse covariance.

**ELI5.**
To guess the height of the sea at one spot, do you need to know the whole ocean?
Not if you already know the heights right around it: in this chapter's models, the far side of the ocean then has nothing to add.
So each spot keeps a short list of neighbours, and nobody has to write down how every pair of places is related.
New measurements are easy too, because a second satellite simply adds its evidence to the first.
The harder question is the opposite one: how sure you are about a single spot when its neighbours are unknown as well.

**What it is.**
The precision form works with the inverse covariance, whose zeros say which points do not depend on each other once the rest are known.
Local dependence gives a sparse matrix, and evidence enters by adding to it.
The chapter starts with a Markov chain in time, where the sparsity is a band, then takes regions on a map that depend only on their neighbours.
It ends by multiplying a spatial and a temporal precision, and by stacking two fields that are observed only through their sum.

**The essence.** A zero in the precision is a conditional independence, and seeing data is an addition.

**Objectives.** By the end of the chapter you can:
- condition by adding a sparse term, and fuse two instruments by adding two;
- read a conditional distribution from a slice of the precision;
- fit a disease-mapping or small-area model, and say why an intrinsic prior needs a constraint;
- compose precisions over space and time, and explain why adding two fields does not add their precisions.

**Key equations**
- Conditioning by addition: $\gmat{\Lambda}_{\mathrm{post}} = \gmat{\Lambda} + \mat{H}^\top \mat{R}^{-1} \mat{H}$ and $\gvect{\eta}_{\mathrm{post}} = \gvect{\eta} + \mat{H}^\top \mat{R}^{-1} \vect{y}$
- Conditional of a subset: $\vect{f}_A \mid \vect{f}_B$ has precision $\gmat{\Lambda}_{AA}$ and mean $\gvect{\mu}_A - \gmat{\Lambda}_{AA}^{-1} \gmat{\Lambda}_{AB} (\vect{f}_B - \gvect{\mu}_B)$
- Proper CAR: $\gmat{\Lambda} = \tau (\mat{D} - \rho \mat{W})$ with $\rho \in [0, 1)$, and ICAR at $\rho = 1$
- BYM2: $\vect{f} = \sigma (\sqrt{1 - \phi} \vect{v} + \sqrt{\phi} \vect{u})$ with $\vect{v}$ independent noise and $\vect{u}$ a scaled ICAR field
- Multiply: $(\gmat{\Sigma}_t \otimes \gmat{\Sigma}_s)^{-1} = \gmat{\Lambda}_t \otimes \gmat{\Lambda}_s$
- Stack: for $\vect{y} = \mat{H}_1 \vect{f}_1 + \mat{H}_2 \vect{f}_2 + \gvect{\varepsilon}$ the joint precision is $\mathrm{blkdiag}(\gmat{\Lambda}_1, \gmat{\Lambda}_2) + [\mat{H}_1, \mat{H}_2]^\top \mat{R}^{-1} [\mat{H}_1, \mat{H}_2]$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 | Conditioning by adding: a Markov chain | verb | `MultivariateNormalPrecision` (model) | a tridiagonal $\gmat{\Lambda}$, fusing by addition, slicing $\gmat{\Lambda}$ to condition, marginal variances by selected inversion | — | exists, [a Markov chain](#gp-chain) |
| 4.2 | Areal GMRFs: CAR, ICAR, BYM2 | noun | `CAR` (structure) | neighbourhood precisions, smoothing between regions, intrinsic fields and their constraints | — | exists, [areas](#gp-areas) |
| 4.3 ★ | Composed: space $\otimes$ time, stacked fields | noun | `pyrox_lgm.Kronecker` (structure) | a Kronecker product of sparse precisions, two fields observed as a sum, fill-in | — | exists, [space × time](#gp-spacetime) |

(gp-ch5)=
### 5 · Spectral

**Level 2 · adverb.** How the Gaussian is stored: as a spectrum.

**ELI5.**
The surface of the sea is many patterns added together, some as broad as an ocean and some only a few kilometres across.
Pull them apart, the way an equaliser splits a song into bass and treble, and each one can be handled on its own.
Where a pattern is mostly signal you keep it, where it is mostly noise you turn it down, and then you add them all back together.
That is far quicker than handling every place at once.
The catch is that it only works exactly on an even grid with no gaps, whose edges join up.

**What it is.**
The spectral form works with the variance of each frequency.
On an evenly spaced periodic grid the Fourier basis diagonalises every stationary covariance, so a solve is an FFT, a division and an inverse FFT.
A spectrum can also be fitted directly, which finds periods nobody wrote into the kernel.
In two dimensions, and for products and sums of kernels, the spectra multiply and add in the same way.

**The essence.** On a periodic grid every frequency is its own one-dimensional problem.

**Objectives.** By the end of the chapter you can:
- compute a posterior and its evidence by FFT, and say exactly when that is exact;
- read the posterior mean as a filter that keeps the frequencies where signal beats noise;
- fit a spectral mixture and extrapolate with it;
- tell a product over different axes, which multiplies spectra, from a product on one axis, which convolves them.

**Key equations**
- Bochner: $k(\tau) = \frac{1}{2\pi} \int S(\omega) e^{i \omega \tau} \mathrm{d}\omega$ with $S \ge 0$
- Periodic grid: $\gmat{\Sigma}^{-1} = \mathcal{F}^{-1} \mathrm{diag}(1/\vect{s}) \mathcal{F}$ and $\log |\gmat{\Sigma}| = \sum_j \log s_j$
- The posterior mean as a filter: $\hat{m}_j = \frac{s_j}{s_j + \sigma_\varepsilon^2} \hat{y}_j$
- Spectral mixture in 1-D: $k(\tau) = \sum_q w_q \exp(-\frac{1}{2} v_q \tau^2) \cos(\mu_q \tau)$
- Separable on two axes: $S(\omega_s, \omega_t) = S_s(\omega_s) S_t(\omega_t)$, and $S = S_1 + S_2$ for a sum of fields

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 | The periodic grid: solve by FFT | verb | `circulant_from_symbol` (setup) | circulant covariance, solve and log-determinant by FFT, the posterior as a filter, the error on a non-periodic grid | 4.7 | exists, [solve by FFT](#gp-fft) |
| 5.2 | Spectral mixtures, fitted to data | noun | `RBFFourierFeatures` (structure) | a spectrum as a sum of Gaussians, initialising from a periodogram, extrapolation | 7.5, 7.6 | exists, [spectral kernels](spectral_kernel_models.ipynb) |
| 5.3 ★ | Composed: 2-D grids, products, sums | noun | `circulant_from_symbol` (setup) | the 2-D FFT, separable and non-separable spectra, signal plus red noise | — | exists, [2-D grids, products, sums](#gp-spectral-grids) |

(gp-ch6)=
### 6 · State space

**Level 2 · adverb.** How the Gaussian is stored: as a short state that moves through time.

**ELI5.**
A tide gauge reports a new height every few minutes, and it has done so for years.
You don't want to reread the whole record each time a number arrives.
So you keep a short note instead: how high the water is now, and how fast it is changing.
Each new reading corrects the note, and then the reading can be forgotten.
If you also want the best estimate for the past, you walk back through the notes once, because what happened later says something about what came before.

**What it is.**
The state-space form carries the process through time as a short vector, the function and a few of its derivatives.
A Matérn process is then the output of a linear SDE, and a Kalman filter gives its exact likelihood in one pass over the data.
A second pass backwards gives the posterior, and stopping after the first gives a method for data that keep arriving.
Space is added by keeping one state per place, and several sites share information through a common regional state.

**The essence.** If the future depends on the past only through a short state, exact inference is one pass forward and one pass back.

**Objectives.** By the end of the chapter you can:
- write Matérn kernels, cosines, and their sums and products as linear SDEs (a periodic kernel needs infinitely many cosines, so it waits for [9.5](#gp-harmonics));
- filter, smooth and forecast irregularly timed data in linear time;
- train hyperparameters by differentiating the filter;
- extend a temporal model to several places, and to a record whose behaviour changes at an unknown time.

**Key equations**
- Discretisation: $\mat{A}_k = \exp(\mat{F} \Delta t_k)$ and $\mat{Q}_k = \mat{P}_\infty - \mat{A}_k \mat{P}_\infty \mat{A}_k^\top$
- Kalman update: $\mat{S}_k = \mat{H}\bar{\mat{P}}_k\mat{H}^\top + \mat{R}$, $\mat{G}_k = \bar{\mat{P}}_k \mat{H}^\top \mat{S}_k^{-1}$ and $\vect{s}_k = \bar{\vect{s}}_k + \mat{G}_k(\vect{y}_k - \mat{H}\bar{\vect{s}}_k)$
- Evidence from the filter: $\log p(\vect{y}) = \sum_k \log \mathcal{N}(\vect{y}_k; \mat{H}\bar{\vect{s}}_k, \mat{S}_k)$
- Add: $f = f_1 + f_2$ stacks the states, $\mat{F} = \mathrm{blkdiag}(\mat{F}_1, \mat{F}_2)$ and $\mat{H} = [\mat{H}_1, \mat{H}_2]$
- Space × time: one state per place, $\mat{F} = \mat{I} \otimes \mat{F}_t$ and $\mat{P}_\infty = \mat{K}_s \otimes \mat{P}_{\infty, t}$
- Changepoint at $c$: $k(t, t') = (1 - a(t)) k_1(t, t') (1 - a(t')) + a(t) k_2(t, t') a(t')$ with $a$ a step or a sigmoid at $c$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 | Matérn as an SDE: Kalman filter and streaming | verb | `MarkovGPPrior` (model) | companion-form SDEs, the filter and the smoother, irregular times, filter-only updates as data arrive | 8.6, 8.7, 8.9, 8.33 | exists, [Kalman, streaming](#gp-stream), [SDE kernels](ssm/markov_gp_sde_kernels.ipynb), [Kalman and RTS smoothing](ssm/markov_gp_kalman.ipynb), [daily means and composites](ssm/markov_gp_window_averages.ipynb) |
| 6.2 | Training through the filter | verb | `MarkovGPPrior` (model) | gradients of the evidence, one compiled pass; *numerics:* gradients through a long scan | 8.10 | exists, [training](ssm/markov_gp_training.ipynb) |
| 6.3 ⚒ | Composed: space–time, changepoints | noun | `LinearGaussianSSMPrior` (model) | one state per place, a field that travels, seas stacked in one state, the day of a jump from one walk back | 8.28, 8.31, 8.34 | exists, [space and time](#gp-coast) |
| 6.4 | Composed: many sites, shared and local | noun | `MarkovGPSitesPrior` (model) | a regional state plus one per site, what sharing buys a short record | 8.32 | exists, [many sites](ssm/ssm_hierarchical_sites.ipynb), [regional plus local](ssm/ssm_shared_plus_site.ipynb), [a spatial field and facilities](ssm/ssm_spatial_hierarchical.ipynb) |

(gp-ch7)=
### 7 · What the forms share

**Level 2 · mixed.** One noun and one verb that belong to no single form.

**ELI5.**
Someone planning for floods doesn't want your one best map; they want twenty maps that could all be true.
To make one, invent a sea that looks realistic but ignores the measurements.
See how far it misses each real measurement, then bend it just enough to fit them.
Do the same with another invented sea, and you have the next map.
The chapter's other idea is a shortcut for networks, such as a river and its branches: describe them by who connects to whom, or by the patterns that fit on them, whichever is quicker.

**What it is.**
Two ideas belong to no single form.
The first is that one object can serve two forms: the Laplacian of a graph gives a sparse precision when it is kept as a matrix and a spectral form when it is replaced by its eigenvectors.
The second is Matheron's rule, which conditions a sample instead of a covariance.
It draws a function from the prior, sees how far it misses the data, and corrects it, and it works in any form that can draw and solve.

**The essence.** A posterior sample is a prior sample plus a correction, whichever form makes the two steps cheap.

**Objectives.** By the end of the chapter you can:
- build one graph prior two ways and choose between them by the size and sparsity of the graph;
- draw joint posterior samples without forming a posterior covariance;
- draw in one form and correct in another.

**Key equations**
- Graph Matérn field: $\vect{f} \sim \mathcal{N}(\vect{0}, (\kappa^2 \mat{I} + \mat{L})^{-\alpha})$ with $\mat{L} = \mat{D} - \mat{W}$, sparse in precision form for a small integer $\alpha$
- The same field by eigenvectors: $\gmat{\Sigma} = \sum_j (\kappa^2 + \lambda_j)^{-\alpha} \vect{u}_j \vect{u}_j^\top$ with $\mat{L}\vect{u}_j = \lambda_j \vect{u}_j$
- Matheron's rule: $f \mid \vect{y} \stackrel{d}{=} f_0 + k(\cdot, \mat{X}) \mat{A}^{-1} (\vect{y} - f_0(\mat{X}) - \gvect{\varepsilon})$ with $f_0$ a prior draw and $\gvect{\varepsilon}$ a noise draw

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 | One graph, two ways: sparse precision and eigenvectors | noun | `GraphMatern` (structure) | the graph Laplacian as a sparse precision and as an eigenbasis, cost against graph size, truncating the basis | 2.16, 7.16 | exists, [one graph, two ways](#gp-graph) |
| 7.2 | Matheron's rule: condition a sample, not a covariance | verb | `matheron_update` (algorithm) | a prior draw plus an update, joint conditional samples, checks against the dense posterior | 9.4, 9.5 | exists, [Matheron's rule](#gp-matheron) |

(gp-part-2)=
## Part II · One posterior, three approximations

*What do you give up when no form is cheap?*

**Start here.** [One posterior, three approximations](#gp-approx) runs all three families on one real problem, 3,990 satellite readings of sea level, and compares each map with the exact one.
It is four short pages, and the chapters below then open one idea each.

**What it is.**
Real problems break the forms: a grid has holes, a track is irregular, a likelihood counts events.
Something then has to be approximated, and there are only three things it can be.
You can keep the model and the posterior and compute them with an iterative solver.
You can replace the prior by a simpler one and stay exact.
Or you can keep the model and look for a simpler distribution close to its posterior.

**The essence.** Approximate the solver, the model or the posterior, and know which one you chose, because the error shows up in a different place each time.

**Objectives.** By the end of the part you can:
- place any scalable GP method in one of the three families, and in one of the four forms;
- say what a residual, a comparison with the true kernel and a variational gap each tell you;
- combine the families on purpose, for example a simpler prior solved iteratively.

| Approximate the… | You change | You keep | How the error shows |
| --- | --- | --- | --- |
| Solver | how it is computed | the model and the posterior | a residual, down to a tolerance |
| Model | the prior, $k \to \tilde{k}$ | exact inference | only by comparing with the true $k$ |
| Posterior | the answer, $p \to q$ | the model | a gap, and a bound if it is variational |

The three families cross with the four forms, and most scalable GP methods sit in one of these cells.

| | Solver | Model | Posterior |
| --- | --- | --- | --- |
| Moment | CG on $\gmat{\Sigma}$ | Nyström, FITC, KISS-GP | VFE, SVGP |
| Precision | CG on a sparse $\gmat{\Lambda}$ | SPDE on a mesh, Vecchia | INLA |
| Spectral | CG with FFT products | random Fourier, Hilbert space | variational Fourier |
| State space | a steady-state gain | truncated harmonics | sparse Markov GPs |

FITC and SVGP use the same inducing points and sit in different columns: FITC changes the model and solves it exactly, SVGP keeps the model and approximates its posterior.
The families also combine, for example an SPDE prior (model) with INLA (posterior) on a mesh large enough to need CG (solver).

(gp-ch8)=
### 8 · Products instead of factors

**Level 2 · adverb.** How the solve is done once a factor costs too much.

**Approximate the solver**

**ELI5.**
The sea-level map worked, so now you want a whole ocean for a whole year, with a million measurements.
The exact method starts by writing down how every measurement relates to every other one, and that table alone would take about 8 terabytes.
But you never needed the table itself, only the answer it leads to.
So you make a guess, check how far off it is, correct it, and repeat until it is close enough.
Each check works out the relations it needs on the spot and then forgets them.

**What it is.**
A form that breaks usually still multiplies quickly.
A grid with holes has no Kronecker inverse but has a Kronecker product; a non-periodic grid has no FFT solve but has an FFT product; a three-dimensional mesh fills in when it is factorised and is still sparse when it is multiplied.
Conjugate gradients and its relatives need only such products, so they recover the exact posterior to a tolerance that you set.
The chapter covers the mean, the evidence, samples and variances in that order, and ends by treating the tolerance itself as a source of uncertainty.

**The essence.** Every form still gives a cheap product when its factorisation is gone, and a product is all an iterative solver needs.

**Objectives.** By the end of the chapter you can:
- solve for the posterior mean with preconditioned CG, and pick a preconditioner from the problem;
- estimate the evidence and its gradient with random probes;
- draw posterior samples at one solve each, and predict variances from a cache;
- stop a solver early and report a variance that includes the work not done.

**Key equations**
- CG convergence: ${\Vert \vect{v}_j - \vect{v} \Vert}_{\mat{A}} \le 2 (\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1})^j {\Vert \vect{v}_0 - \vect{v} \Vert}_{\mat{A}}$ with $\kappa$ the condition number of the (preconditioned) matrix
- Evidence gradient by probes: $\mathrm{tr}(\mat{A}^{-1} \partial_\theta \mat{A}) \approx \frac{1}{P} \sum_{p=1}^P \vect{z}_p^\top \mat{A}^{-1} (\partial_\theta \mat{A}) \vect{z}_p$
- Cached mean and LOVE: $\gvect{\alpha} = \mat{A}^{-1} \vect{y}$ once, and $\mat{A}^{-1} \approx \mat{Q} \mat{T}^{-1} \mat{Q}^\top$ from a few Lanczos steps
- Latent Kronecker: $\mat{K}_{XX} = \mat{H} (\mat{K}_t \otimes \mat{K}_s) \mat{H}^\top$ with $\mat{H}$ selecting the observed cells
- The dual problem: $\gvect{\alpha} = \arg\min_{\vect{a}} \frac{1}{2} \vect{a}^\top \mat{A} \vect{a} - \vect{a}^\top \vect{y}$, descended on random rows
- Computation-aware variance: $v_j(\vect{x}_*) = k(\vect{x}_*, \vect{x}_*) - \vect{k}_*^\top \mat{C}_j \vect{k}_*$ with $\mat{C}_j = \mat{S}_j (\mat{S}_j^\top \mat{A} \mat{S}_j)^{-1} \mat{S}_j^\top$ after $j$ solver steps

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 | Preconditioned CG: mean and evidence | verb | `PreconditionedCGSolver` (strategy) | one case per form, preconditioners, stochastic log-determinants; *numerics:* differentiating an iterative solve | 5.15, 3.11 | exists, [twenty years of CO₂ from ships](#gp-cg), [choosing the solver](gp_solver_choices.ipynb) |
| 8.2 | Pathwise samples: one solve per draw | verb | `PathwiseSampler` (model) | Matheron's rule at scale, a random-feature prior draw, a function you can evaluate anywhere | 9.1, 9.2 | exists, [a lost buoy](#gp-pathwise), [optima and inducing points](gp_pathwise.ipynb) |
| 8.3 | Predicting: caches and stochastic variances | verb | `build_prediction_cache` (setup) | solve once and reuse it, LOVE and its error bound, variances by probes | 3.4 | exists, [prediction caches](#gp-caches) |
| 8.4 ★ | A grid with holes: latent Kronecker | noun | `KroneckerGPPrior` (model) | a full grid in the prior and gaps in the data, products through the mask, the gap fraction where it stops paying | — | exists, [a grid with holes](#gp-holes) |
| 8.5 ★ | Beyond CG: stochastic dual descent | adverb | `StochasticDualDescentSolver` (strategy) | random rows, a step length from a few batches, momentum and averaging, a good mean long before convergence | 5.16 | exists, [stochastic dual descent](#gp-sdd) |
| 8.6 ★ | Stopping early: the solver's error as uncertainty | adverb | `partial_inverse` (setup) | a variance that counts the solver's error, choosing a budget, and why fewer readings can beat an early stop | — | exists, [stopping early](#gp-stopping) |

**Reading.** 8.4 follows [latent Kronecker Gaussian processes](https://arxiv.org/abs/2506.06895).
8.5 follows [stochastic dual descent](https://arxiv.org/abs/2310.20581) and the [SGD posterior sampling](https://arxiv.org/abs/2306.11589) before it, and mentions [ADASAP](https://arxiv.org/abs/2505.13723); these give the mean and samples, not the evidence directly.
8.6 follows [computation-aware Gaussian processes](https://arxiv.org/abs/2205.15449).

(gp-ch9)=
### 9 · A simpler prior

**Level 2 · noun.** A simpler prior in place of the one you wanted, conditioned exactly.

**Approximate the model**

**ELI5.**
The whole ocean is still too big, so this time you simplify the rules before you start.
Perhaps each spot may only listen to its ten nearest neighbours, or you describe the broad patterns and drop the small ripples.
With simpler rules the map is quick to make, and nothing else has to be cut.
But it is the right answer to a slightly different question, and nothing on the finished map will tell you so.
That is why you first try the simple rules on a small patch, next to the real ones.

**What it is.**
The second family replaces the kernel by one whose form is cheap, and then does exact inference with it.
Each form has its own way to be simpler: lower rank for the covariance, fewer neighbours for the precision, fewer modes for the spectrum, a shorter state for the SDE.
The result is a proper Gaussian process, just not the one you wrote down, so nothing in the fit warns you how far off it is.

**The essence.** Change the prior a little so that exact inference becomes cheap, then check the change against the kernel you meant.

**Objectives.** By the end of the chapter you can:
- simplify a prior in each of the four forms, and name the number that controls the error (rank, neighbours, modes, state);
- predict which one suits a smooth large-scale field and which a rough local one;
- compare an approximate kernel with the true one before trusting a fit;
- say what local methods lose at their seams.

**Key equations**
- Low rank by Woodbury: $(\mat{U}\mat{U}^\top + \mat{D})^{-1} = \mat{D}^{-1} - \mat{D}^{-1} \mat{U} (\mat{I} + \mat{U}^\top \mat{D}^{-1} \mat{U})^{-1} \mat{U}^\top \mat{D}^{-1}$
- Nyström: $\mat{Q}_{XX} = \mat{K}_{XZ} \mat{K}_{ZZ}^{-1} \mat{K}_{ZX}$, and KISS-GP: $\mat{K}_{XX} \approx \mat{W} \mat{K}_{ZZ} \mat{W}^\top$ with $\mat{Z}$ a grid and $\mat{W}$ sparse interpolation weights
- SPDE on a mesh: $(\kappa^2 - \Delta)^{\alpha/2} f = \mathcal{W}$ gives $\gmat{\Lambda} \propto \kappa^4 \mat{C} + 2\kappa^2 \mat{G} + \mat{G}\mat{C}^{-1}\mat{G}$ for $\alpha = 2$
- Vecchia: $p(\vect{f}) \approx \prod_i p(f_i \mid \vect{f}_{c(i)})$, so $\tilde{\gmat{\Lambda}} = (\mat{I} - \mat{B})^\top \mat{D}^{-1} (\mat{I} - \mat{B})$ with at most $|c(i)|$ entries per row of $\mat{B}$
- Random Fourier features: $\phi(\vect{x}) = \sigma \sqrt{2/F} \cos(\mat{W}\vect{x} + \vect{b})$ with the rows of $\mat{W}$ drawn from the normalised $S$
- Hilbert-space GP: $k(\vect{x}, \vect{x}') \approx \sum_{j=1}^J S(\sqrt{\lambda_j}) \phi_j(\vect{x}) \phi_j(\vect{x}')$ with Laplacian eigenpairs on a box, the basis of the kernel series' [2.4](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch2) cut short
- Truncated harmonics: $k(\tau) \approx \sum_{j=0}^J q_j^2 \cos(j \omega_0 \tau)$, with a two-dimensional rotation per harmonic as its state
- Low rank plus neighbours: $\gmat{\Sigma} \approx \mat{Q}_{XX} + \mathrm{Vecchia}(\gmat{\Sigma} - \mat{Q}_{XX})$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 | Moment: low rank, from Woodbury to KISS-GP | noun | `low_rank_plus_diag` (setup) | kernels that are exactly low rank, Nyström, interpolation onto a grid | 4.2, 4.6, 7.9 | exists, [the ozone hole](#gp-lowrank), [averaging kernel vs KISS-GP](../explainers/averaging_kernel_kiss_gp.md) |
| 9.2 | Precision: SPDE on a mesh | noun | `SPDE` (structure) | from Matérn parameters to $(\kappa, \tau, \alpha)$, finite elements, mesh size and boundary effects | 4.8 | exists, [the salt of the Baltic Sea](#gp-spde), [MCMC with INLA](lgm_mcmc_inla.ipynb) |
| 9.3 ★ | Precision: Vecchia, few neighbours | noun | `VecchiaGPPrior` (model) | ordering, conditioning sets, irregular points without a mesh | — | exists, [the water without oxygen](#gp-vecchia); first look: [neighbours](#gp-approx-simpler) |
| 9.4 | Spectral: random features, Hilbert space | noun | `HSGPFeatures` (structure) | random against fixed waves, how many are enough, the boundary factor, pairs against random phases | 7.7–7.9, 7.12, 7.14 | exists, [a prior made of waves](#gp-features), [random Fourier features](random_fourier_features.ipynb) |
| 9.5 ★ | State space: truncated harmonics, RBF | noun | `RBFSDE` (structure) | a periodic kernel as a few oscillators, an RBF spectrum made rational, how many nats a cut costs, what a stationary kernel can't know | 8.7 | exists, [only the Sun of today](#gp-harmonics), [SDE kernels](ssm/markov_gp_sde_kernels.ipynb) |
| 9.6 ★ | Any form: local GPs, neighbourhoods and experts | mixed | `LocalGP` (setup) | one GP per window, combining experts, seams, own settings per window, why there is no single consistent process | — | exists, [how high the Arctic sea ice stands](#gp-local) |
| 9.7 ★ | Two at once: low rank plus neighbours | noun | `VIFGPPrior` (model) | inducing points for the large scale, Vecchia for what is left, hidden strips where the score sees nothing | — | exists, [a gap in the dust](#gp-fullscale) |

**Reading.** 9.3 follows the [general framework for Vecchia approximations](https://doi.org/10.1214/19-STS755) (Katzfuss and Guinness).
9.7 follows [Vecchia-inducing-points full-scale approximations](https://www.jmlr.org/papers/v27/25-1549.html) (Gyger, Furrer and Sigrist).

(gp-ch10)=
### 10 · Because there is too much data

**Level 2 · noun phrase.** The approximate posterior, held by a few inducing points or states.

**Approximate the posterior**

**ELI5.**
Now you keep the rules exactly as they were and shorten the answer instead.
You have millions of measurements, but the sea between them is smooth, so a few hundred imaginary buoys in good places could sum up nearly everything they say.
You adjust the buoys until the map they imply agrees with the measurements as well as it can.
You can do that with a handful of measurements at a time, without ever loading them all.
A running score goes up as the summary gets better, so you can see whether more buoys would help.

**What it is.**
The third family keeps the model and looks for the best member of a simpler set of distributions.
With many observations, the simpler set is the one described by a few values of the function, the inducing variables.
The chapter starts by putting FITC and VFE side by side, since they share their algebra and mean different things.
It then makes the bound work on mini-batches, changes what the inducing variables are, and ends with the same ideas in time and for samples.

**The essence.** Summarise the posterior by a few values of the function, and let a bound on the evidence say how good the summary is.

**Objectives.** By the end of the chapter you can:
- explain why FITC's evidence belongs to another model and VFE's is a lower bound on the true one;
- train on mini-batches and say what that costs in variance;
- choose a guide and an inducing feature from the problem;
- draw samples from a sparse posterior.

**Key equations**
- FITC: $\tilde{\mat{K}} = \mat{Q}_{XX} + \mathrm{diag}(\mat{K}_{XX} - \mat{Q}_{XX})$
- VFE (collapsed): $\mathcal{F} = \log \mathcal{N}(\vect{y}; \vect{0}, \mat{Q}_{XX} + \sigma_\varepsilon^2 \mat{I}) - \frac{1}{2\sigma_\varepsilon^2} \mathrm{tr}(\mat{K}_{XX} - \mat{Q}_{XX}) \le \log p(\vect{y})$
- SVGP on a batch of size $B$: $\hat{\mathcal{F}} = \frac{N}{B} \sum_{i \in \mathcal{B}} \mathbb{E}_{q(f_i)}[\log p(y_i \mid f_i)] - \mathrm{KL}(q(\vect{u}) \Vert p(\vect{u}))$
- Whitening: $\vect{u} = \mat{L}_{ZZ} \vect{w}$ with $\vect{w} \sim \mathcal{N}(\vect{0}, \mat{I})$ a priori
- Harmonic features: $u_j = {\langle f, \phi_j \rangle}_{\mathcal{H}}$ gives $\mathrm{cov}(u_j, f(\vect{x})) = \phi_j(\vect{x})$ and $\mathrm{cov}(u_i, u_j) = {\langle \phi_i, \phi_j \rangle}_{\mathcal{H}}$, diagonal for spherical harmonics
- Decoupled samples: $f \mid \vect{u} \stackrel{d}{=} f_0 + k(\cdot, \mat{Z}) \mat{K}_{ZZ}^{-1} (\vect{u} - f_0(\mat{Z}))$ with $\vect{u} \sim q$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 | Same inducing points, two meanings: FITC and VFE | mixed | — | a changed model against a bound, what each does to the noise as inducing points are added | 5.4, 5.8 | exists, [the Amazon plume](#gp-fitc-vfe) and, shorter, [the same buoys](#gp-approx-step-12) |
| 10.2 | SVGP and mini-batches | verb | `SparseGPPrior` (model) | an uncollapsed bound, $N/B$ scaling, collapsed against uncollapsed | 5.5, 5.9, 5.19 | exists: [the wake of a hurricane](#gp-svgp) |
| 10.3 | Guide families and inter-domain features | noun phrase | `SparseGPPrior` (model) | full-rank, mean-field, whitened, natural and decoupled guides; inducing variables as projections | 5.10, 5.14, 6.14 | exists, [a river in the sky](#gp-guides) |
| 10.4 | SVGP as linear algebra | verb | `whitened_svgp_predict` (algorithm) | whitening, the link to Bayesian linear regression, the bound as a few structured solves | 5.6, 5.7 | exists, [the speed of a glacier](#gp-whitened) |
| 10.5 | Variational Fourier and spherical harmonics | noun | `SphericalHarmonicInducingFeatures` (structure) | features that need no inducing locations, a nearly diagonal $\mat{K}_{ZZ}$, room at the ends of an interval, the same waves as a prior or as a summary, regional bases on the sphere | 7.15, 7.18, 7.19 | exists, [the day the polar vortex broke](#gp-harmonic-features) |
| 10.6 | Sparse Markov GPs | noun phrase | `InducingStatesPrior` (model) | inducing states in time and inducing values, the spacing that a long record needs, when the plain filter is better | 8.12 | exists, [the silent buoy](#gp-inducing-states) |
| 10.7 | Decoupled samples: Matheron with inducing points | verb | `DecoupledPathwiseSampler` (model) | a prior draw by features and an update from the inducing points, where pure random features starve | 9.3 | exists, [the warm layer under the Arctic ice](#gp-decoupled) |

(gp-ch11)=
### 11 · Because the likelihood isn't Gaussian

**Level 2 · noun phrase.** The approximate posterior again, needed here because of the likelihood.

**Approximate the posterior**

**ELI5.**
Not every measurement is a number with a bit of error.
A ship's log may only say "rough" or "calm", an observer counts whales, and a gauge stuck at its maximum only says "at least this high".
The map-making so far only understands plain readings with an error bar.
So you translate: for each odd report, you make up the plain reading and error bar that would have told you about the same thing.
Then you draw the map, check the translations against it, and adjust them until they settle.

**What it is.**
A class label, a count or a value below a detection limit gives a likelihood that is not Gaussian, and the posterior then has no closed form.
Every method in this chapter handles that the same way.
It replaces each awkward likelihood term by a Gaussian one, called a site, that acts like a made-up observation with its own noise.
The posterior is then a regression, so any of the four forms can solve it, and the methods differ only in how they choose the sites.

**The essence.** Replace each likelihood term by a pseudo-observation, and the problem is regression again; Laplace, EP and variational inference are three ways to choose the pseudo-observations.

**Objectives.** By the end of the chapter you can:
- choose a likelihood for classes, counts, limits, positive values and monotone functions;
- compute expectations of a function under a Gaussian, and say when the rule is exact;
- derive Laplace, EP and variational updates as updates of the same sites;
- put the sites into a Kalman filter or a sparse precision, for long records and large maps.

**Key equations**
- A site: $p(y_n \mid f_n) \approx c_n \mathcal{N}(f_n; \tilde{y}_n, \tilde{v}_n)$, so the posterior is regression on $\tilde{\vect{y}}$ with noise $\mathrm{diag}(\tilde{\vect{v}})$
- Expectations: $\mathbb{E}_{\mathcal{N}(m, v)}[g(f)] \approx \sum_i w_i g(m + \sqrt{2v} \xi_i)$ by Gauss–Hermite
- Laplace sites at the mode: $\tilde{v}_n^{-1} = -\partial_f^2 \log p(y_n \mid \hat{f}_n)$ and $\tilde{y}_n = \hat{f}_n + \tilde{v}_n \partial_f \log p(y_n \mid \hat{f}_n)$
- EP: the cavity $q_{-n}(f_n) \propto q(f_n) / t_n(f_n)$, then match the moments of $q_{-n}(f_n) p(y_n \mid f_n)$
- Variational sites: $\tilde{\gvect{\lambda}}_n \leftarrow (1 - \rho) \tilde{\gvect{\lambda}}_n + \rho \nabla_{\gvect{\mu}_n} \mathbb{E}_{q}[\log p(y_n \mid f_n)]$, a natural-gradient step in the mean parameters $\gvect{\mu}_n$
- INLA: $\tilde{p}(\gvect{\theta} \mid \vect{y}) \propto p(\vect{y} \mid \hat{\vect{f}}, \gvect{\theta}) p(\hat{\vect{f}} \mid \gvect{\theta}) p(\gvect{\theta}) / q(\hat{\vect{f}} \mid \vect{y}, \gvect{\theta})$ with $q$ the Laplace approximation at its mode

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 | The zoo: classes, counts, limits, monotone, positive | noun | `DistLikelihood` (structure) | Bernoulli, softmax, Poisson and Student-t; censored limits; events as counts on a grid; sign constraints on $f$ and its slope | 6.1, 6.6, 3.14 | exists, [a red tide](#gp-zoo), [latent classification](latent_gp_classification.ipynb) |
| 11.2 | Gaussian sites, and expectations under a Gaussian | noun phrase | `GaussianSites` (model) | pseudo-observations, Gauss–Hermite, sigma points and cubature, linearising by matching moments | 6.2–6.5, 10.1, 10.2 | exists, [a wind that has only a speed](#gp-sites) |
| 11.3 | From Newton to Laplace, and its relatives | adverb | `LaplaceInference` (strategy) | the mode by damped Newton, then Gauss–Newton, quasi-Newton and posterior linearisation as cheaper curvatures | 6.7–6.11 | exists, [fulmars in January](#gp-laplace), and the older [Laplace](advanced_gp_laplace.ipynb), [Gauss–Newton](advanced_gp_gauss_newton.ipynb), [quasi-Newton](advanced_gp_qn.ipynb), [posterior linearisation](advanced_gp_pl.ipynb) |
| 11.4 | Expectation propagation | adverb | `ExpectationPropagation` (strategy) | cavity, tilted distribution, moment matching, damping and when it fails to settle | 6.17, 6.18 | exists, [the smoke over New York](#gp-ep), and the older [expectation propagation](advanced_gp_ep.ipynb) |
| 11.5 | Variational inference | adverb | `cvi_update_sites` (algorithm) | the bound, natural gradients, conjugate-computation sites, what is underestimated | 6.15, 6.16, 6.23 | exists, [will there be a cloud](#gp-vi), and the older `natural_gradient_vi` in gaussx |
| 11.6 | Sites in the fast forms: INLA and Markov GPs | adverb | `inla` (algorithm) | sites with a sparse precision and a grid over $\gvect{\theta}$, sites inside a Kalman smoother | 6.22, 8.11, 8.29, 8.30 | exists, [lightning at the launch pads](#gp-fast-sites), and the older [MCMC with INLA](lgm_mcmc_inla.ipynb), [non-Gaussian inference](ssm/markov_gp_nongauss.ipynb), [wet and dry days](ssm/ssm_nongauss.ipynb) |

(gp-part-3)=
## Part III · One model, every unknown

*What else don't you know?*

**What it is.**
Parts I and II conditioned one function on data and took everything else as given: the mean, the kernel, its settings, where each measurement was made and that it was made at all.
None of that is known in practice.
This part writes the whole model as one joint distribution and puts a distribution on each remaining factor.
The chapters follow the equation from the prior, to the hyperparameters, to the data.

**The essence.** $p(\vect{y}, f, \gvect{\theta}, \mat{X}) = p(\vect{y} \mid f) p(f \mid \mat{X}, \gvect{\theta}) p(\gvect{\theta}) p(\mat{X})$, and every factor you were treating as known is a modelling choice.

**Objectives.** By the end of the part you can:
- give a model a mean that means something, and say when the GP will explain it away;
- sample hyperparameters in any of the four forms, and diagnose the ones the data cannot pin down;
- carry uncertainty in the inputs through to the prediction;
- treat gaps in the data as ignorable or not, on purpose.

**Start here.** [One model, every unknown](#gp-unknowns) opens all of these factors on one real problem, 270 temperature profiles of which 205 have no position, and shows what each one does to the map.
It is four short pages, and the chapters below then open one idea each.

(gp-ch12)=
### 12 · The prior: m and k

**Level 2 · noun.** The mean and the kernel, now unknown.

**ELI5.**
You want a map of air temperature from a few weather stations.
You already know that it usually gets colder as you go uphill, so you put that in first and let the map explain only what is left.
The trouble starts when two explanations fit the same data: if all your high stations are also in the north, is it the height or the latitude?
You can also let a computer learn which places behave alike, such as two valleys far apart.
With only a few stations, it will happily learn likenesses that aren't there.

**What it is.**
The mean and the kernel are where knowledge enters.
A mean can be a trend with unknown coefficients, which the Gaussian integrates out, or a physical model whose misfit the GP describes.
A kernel can be given inputs that a neural network has learned.
Both make the model more expressive, and both can go wrong in the same way, because two parts of the model are then able to explain the same data.

**The essence.** Put what you know in the mean, what you don't in the kernel, and check that the two are not competing.

**Objectives.** By the end of the chapter you can:
- fit a trend and a GP together, with the uncertainty of the trend included;
- describe a simulator's error with a GP, and recognise when a parameter and the error are confounded;
- train a deep kernel and detect when its evidence no longer protects it from overfitting.

**Key equations**
- Trend with unknown coefficients: $\vect{y} = \mat{B} \gvect{\beta} + \vect{f} + \gvect{\varepsilon}$ and $\hat{\gvect{\beta}} = (\mat{B}^\top \mat{A}^{-1} \mat{B})^{-1} \mat{B}^\top \mat{A}^{-1} \vect{y}$
- Physics plus a GP: $y = \mathcal{M}(\vect{x}; \gvect{\phi}) + \delta(\vect{x}) + \varepsilon$ with $\delta \sim \mathcal{GP}(0, k)$
- Deep kernel: $k_{\gvect{\theta}}(\vect{x}, \vect{x}') = k(g_{\gvect{\theta}}(\vect{x}), g_{\gvect{\theta}}(\vect{x}'))$ with $g_{\gvect{\theta}}$ a network

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ ⚒ | Mean: trends, and physics plus a GP | noun | — | constant and linear trends, universal kriging, model error as a GP, confounding | 3.8 | exists, [the layer that the sun warms](#gp-mean), and the first look, [a trend next to a GP](#gp-unknowns-prior) |
| 12.2 | Kernel: let a network find the inputs | noun | — | learned features, a GP on the last layer, overfitting the evidence, limits on how far distances may be distorted | 2.6 | exists, [warm or cold, 400 m down?](#gp-deep-kernel) |

(gp-ch13)=
### 13 · The hyperparameters: θ

**Level 2 · noun.** The hyperparameters, now unknown.

**ELI5.**
Your temperature map has a few settings: how far apart two stations can be and still agree, how much the temperature varies, and how noisy the thermometers are.
The quick way is to find the best value for each and carry on as if it were certain.
But with a handful of stations, quite different settings fit almost equally well, and a map made from only one of them looks surer than it should.
It is safer to draw the map for many plausible settings and combine them.
And if you map several regions, one with few stations can borrow its settings from the others.

**What it is.**
The kernel's lengthscale and variance, and the noise, are unknowns like any other.
A single best value gives predictions that are too sure of themselves when the data are few, and the cure is to sample.
Sampling well depends on how the model is written: with the function integrated out, with it as a parameter, or with it rebuilt from white noise.
The chapter writes each form of Part I as a probabilistic program, compares a point estimate with full sampling, and then lets groups share their settings.

**The essence.** The same model can be written so a sampler flies through it or so it gets stuck, and the data decide which.

**Objectives.** By the end of the chapter you can:
- write a GP as a NumPyro model with the function marginalised, centred or non-centred, and choose by how informative the data are;
- write priors in the precision, spectral and state-space forms without building a covariance;
- compare a point estimate, NUTS and an ensemble, and recognise a ridge between variance and lengthscale;
- share hyperparameters between groups, with each group pulled towards the rest by as much as its data allow.

**Key equations**
- Posterior: $p(\gvect{\theta} \mid \vect{y}) \propto p(\vect{y} \mid \gvect{\theta}) p(\gvect{\theta})$
- Marginal: $\vect{y} \mid \gvect{\theta} \sim \mathcal{N}(\vect{0}, \mat{K}_{\gvect{\theta}} + \sigma_\varepsilon^2 \mat{I})$; centred: $\vect{f} \mid \gvect{\theta} \sim \mathcal{N}(\vect{0}, \mat{K}_{\gvect{\theta}})$; non-centred: $\vect{f} = \mat{L}_{\gvect{\theta}} \vect{z}$ with $\vect{z} \sim \mathcal{N}(\vect{0}, \mat{I})$
- Precision: $\vect{f} \mid \gvect{\theta} \sim \mathcal{N}(\vect{0}, \gmat{\Lambda}_{\gvect{\theta}}^{-1})$ from a sparse factor of $\gmat{\Lambda}_{\gvect{\theta}}$
- Spectral: $\vect{f} = \mathcal{F}^{-1} (\sqrt{\vect{s}_{\gvect{\theta}}} \odot \mathcal{F} \vect{z})$, non-centred by construction
- State space: $\log p(\vect{y} \mid \gvect{\theta})$ from one filter pass, as a factor
- What a Matérn can identify on a fixed domain in up to three dimensions: $\sigma^2 / \ell^{2\nu}$, not $\sigma^2$ and $\ell$ separately
- Groups: $\gvect{\theta}_g \sim p(\gvect{\theta}_g \mid \gvect{\theta}_0)$ and $\vect{y}_g \sim p(\vect{y}_g \mid \gvect{\theta}_g)$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 | Moment form: marginal, centred, non-centred | adverb | `GPPrior` (model) | sample sites, prior predictive draws, the evidence as a factor, funnels | 11.1, 11.3 | exists, [the same water, two thermometers](#gp-three-ways), and the regression masterclass ([1](regression_masterclass_treeat.ipynb), [2](regression_masterclass_pyrox_sample.ipynb), [3](regression_masterclass_parameterized.ipynb)) |
| 13.2 | Priors in the other three forms | adverb | `GMRFDistribution` (model) | a sparse precision as a sample site, a field from white noise by FFT, the filter's likelihood as a factor | — | exists, [how long the soil remembers the rain](#gp-fast-priors) |
| 13.3 | MAP and NUTS, and what the data can't identify | adverb | — | one posterior from several forms and two engines, the ridge between $\sigma^2$ and $\ell$, priors that tame it | 3.9, 11.5 | exists, [one pass over the Mozambique Channel](#gp-ridge), and a first look at [the ridge](#gp-unknowns-settings) |
| 13.4 | Ensembles of fits | adverb | `ensemble_map` (algorithm) | many starts at once, modes against spread, an ensemble as a mixture | 12.1, 12.2 | exists, [the swings of Monterey Bay](#gp-tops), [ensemble primitives](ensemble_primitives_tutorial.ipynb), [EnsembleMAP and EnsembleVI](ensemble_runner_tutorial.ipynb) |
| 13.5 | Groups: hierarchical GPs | noun | — | shared and local hyperparameters, partial pooling, a new group with little data | 11.4 | exists, [a new wave buoy](#gp-groups) |

**Note on 13.1.** The masterclass compares pyrox's three ways of writing a model, which is about the library rather than Gaussian processes.
That comparison belongs in pyrox's getting-started pages, and this notebook keeps the statistical question.

(gp-ch14)=
### 14 · The data: x and y

**Level 2 · noun.** The inputs and the observations, now uncertain or missing.

**ELI5.**
Real weather records are messier than the textbook.
An old station's position was only noted roughly, a thermometer on a busy street is noisier than one in a field, and some gauges fail in exactly the worst storms.
If you pretend none of this happened, the map will be wrong and sure of itself.
So you write each problem into the model instead.
A gap left by a flat battery can safely be ignored; a gap left by the storm cannot.

**What it is.**
A regression assumes that each input is known exactly, that the noise is the same everywhere and that the missing values are missing by accident.
This chapter drops those assumptions one at a time.
An input can have an error bar, or be entirely unknown, in which case the model becomes a way to find low-dimensional structure.
The noise can be a second function.
A gap can be harmless, or it can carry information, as when a cloud or a detection limit hides exactly the values of interest.

**The essence.** Uncertain inputs, uneven noise and missing values are parts of the model, and leaving one out is an assumption that it does not matter.

**Objectives.** By the end of the chapter you can:
- predict at an input known only as a distribution, and separate the two sources of variance;
- fit a GP-LVM and read its latent space with care;
- model noise that varies with the input;
- say what a gap does to each of the four forms, and when the gaps themselves need a model.

**Key equations**
- Uncertain input: $\mathbb{E}[f_*] = \mathbb{E}_{\vect{x}_*}[m_*(\vect{x}_*)]$ and $\mathrm{Var}[f_*] = \mathbb{E}_{\vect{x}_*}[v_*(\vect{x}_*)] + \mathrm{Var}_{\vect{x}_*}[m_*(\vect{x}_*)]$
- Bayesian GP-LVM: $\log p(\mat{Y}) \ge \mathbb{E}_{q(\mat{X})}[\log p(\mat{Y} \mid \mat{X})] - \mathrm{KL}(q(\mat{X}) \Vert p(\mat{X}))$, itself bounded with inducing points
- Uneven noise: $y = f(\vect{x}) + e^{g(\vect{x})/2} \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, 1)$ and $g \sim \mathcal{GP}(\mu_g, k_g)$
- Gaps that can be ignored: $p(\vect{y}_{\mathrm{obs}} \mid f)$ alone; gaps that cannot: $p(\vect{y}_{\mathrm{obs}}, \vect{r} \mid f)$ with $r_n \in \{0, 1\}$ saying whether $y_n$ was seen
- Below a limit $c$: $p(y_n < c \mid f_n) = \Phi((c - f_n)/\sigma_\varepsilon)$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 | Predicting at uncertain inputs | verb | `uncertain_gp_predict` (algorithm) | moment matching, sigma points and Monte Carlo, dense and sparse, errors growing over several steps ahead | 10.3–10.7 | exists, [a lost raft](#gp-raft); on `uncertain_gp_predict`, `uncertain_svgp_predict`; first look at uncertain **training** inputs: [lost floats](#gp-unknowns-step-8) |
| 14.2 | GP-LVM: when no input is known | noun | `uncertain_bgplvm_predict` (algorithm) | latent coordinates, point estimates against distributions, switching off spare dimensions | 10.9, 10.12 | exists, [one number for a profile](#gp-lvm); on `uncertain_bgplvm_predict` |
| 14.3 | Uneven noise: a heteroscedastic GP | adjective | `HeteroscedasticGaussianLikelihood` (structure) | a second GP for the log-variance, telling signal from noise | 3.6 | exists, [a year in the Arctic](#gp-uneven); on `HeteroscedasticGaussianLikelihood`; first look: [noise that varies](#gp-unknowns-step-10) |
| 14.4 ★ | Gaps and limits: missing, censored, missing for a reason | noun | `MaskedLGSSM` (model) | what a gap does in each form, detection limits, gaps that depend on the value | 14.15 | exists, [colder than mercury](#gp-gaps); on `MaskedLGSSM`, `DistLikelihood`; first look: [a gap with a reason](#gp-unknowns-step-11) |

**Note on 14.4.** A missing value costs each form something different: the moment form drops a row and loses its Kronecker structure, the precision form adds nothing, the spectral form loses its FFT solve, and the filter skips an update.

(gp-part-4)=
## Part IV · Many functions, one covariance

*What if there is more than one function?*

**What it is.**
Sea level and temperature, the two components of a current, or a coarse and a fine simulation are several functions that know about each other.
A vector of GPs needs no new theory: it is one GP with the output's index as an extra input, so everything in Parts I to III applies to its larger covariance.
What is new is how the functions are tied.
Stacking them is the exception, because a function of a function is no longer Gaussian, and it needs the uncertain inputs of Part III.

**The essence.** Several functions are one Gaussian on a longer input, until one becomes the input of another.

**Objectives.** By the end of the part you can:
- write the joint covariance of several outputs, and use its structure to solve it;
- choose between independent, mixed and physically tied outputs;
- say what a deep GP adds, what it costs, and which of its approximations is in use.

| How they are tied | Model | Still Gaussian? |
| --- | --- | --- |
| Not at all | independent $f_p$ | yes |
| Mixed | $\vect{f} = \mat{H} \vect{g}$ | yes |
| By physics | $\vect{u} = \mathcal{L} \psi$ | yes |
| Stacked | $f_2(f_1(\vect{x}))$ | no |

**Start here.** [Many functions, one covariance](#gp-many) goes through all four rows on one real problem, the Kuroshio seen by seven satellites and thirteen drifting buoys, and shows what each tie does to the maps.

(gp-ch15)=
### 15 · Vectors of GPs

**Level 2 · noun.** Several functions under one covariance.

**ELI5.**
You have one excellent weather station and fifty cheap ones around it.
If you treat each on its own, the good one helps nobody.
But they all feel the same weather, so once you work out what they share, a gap in one can be filled from the rest.
The same trick lets a quick, rough simulation help a slow, accurate one.
Sometimes physics says what is shared: in a map of steady currents, the water flowing into a spot has to flow out again.

**What it is.**
The chapter goes through three ways to tie functions together while staying Gaussian.
Independent functions are solved in one batch.
Mixed functions are combinations of a few shared ones, so a well-observed output helps a sparse one; a cheap simulation helping an expensive one is a case of this.
Functions tied by physics come from one potential, so a velocity field can be divergence-free by construction rather than by penalty.

**The essence.** Choose what the functions share, and the covariance between them follows.

**Objectives.** By the end of the chapter you can:
- fit hundreds of independent GPs in one compiled call;
- build ICM, LMC and orthogonal mixing models, and say how many latent functions the data support;
- fuse a coarse and a fine simulator, and predict the fine one where only the coarse one ran;
- model a current with a divergence-free kernel, and observe it through sea-surface height.

**Key equations**
- One GP on a longer input: $\mathrm{cov}(f_p(\vect{x}), f_q(\vect{x}')) = k((p, \vect{x}), (q, \vect{x}'))$
- ICM: $\mat{K} = \mat{B} \otimes \mat{K}_{XX}$, and LMC: $\mat{K} = \sum_q \mat{B}_q \otimes \mat{K}_{XX}^{(q)}$
- Orthogonal mixing: $\vect{f} = \mat{H} \vect{g}$ with $\mat{H} = \mat{U} \mat{S}^{1/2}$ and orthonormal $\mat{U}$, which decouples the latent GPs
- Coarse to fine: $f_{\mathrm{fine}}(\vect{x}) = \rho f_{\mathrm{coarse}}(\vect{x}) + \delta(\vect{x})$
- Divergence-free in 2-D: $\vect{u} = (-\partial_y \psi, \partial_x \psi)$ with $\psi \sim \mathcal{GP}(0, k)$, and curl-free: $\vect{u} = \nabla \chi$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 | Side by side: many GPs at once | adverb | — | batches with `vmap`, shared against separate hyperparameters | 3.10 | exists, [green circles in Kansas](#gp-batch); first look: [each on its own](#gp-many-step-1) |
| 15.2 | Mixed: ICM, LMC, coarse and fine simulators | noun | `LMCKernel` (structure) | shared latent functions, orthogonal projections, autoregressive fidelity | 2.8, 2.9, 14.16 | exists, [a hurricane in two simulators](#gp-mixed) and [the API](multioutput_gp.ipynb); first look: [a shared map](#gp-many-mixed) |
| 15.3 ★ | Tied by physics: curl-free, divergence-free | adjective | `CurlFree` (structure) | potentials and streamfunctions, splitting a current into two parts, joint inference with height | 2.15 | exists, [the wind between weather balloons](#gp-winds); first look: [the slope drives the current](#gp-many-physics) |

(gp-ch16)=
### 16 · Stacked

**Level 2 · noun.** A function of a function, which is no longer Gaussian.

**ELI5.**
For most of the month a rain gauge reports very little, and then a storm arrives and everything changes within the hour.
One smooth rule can't describe both.
So you stack two: the first stretches time, spreading out the storm and squeezing the quiet days, and the second draws a smooth curve on the stretched time.
The stretch is itself a guess, and every guess gives a different curve, so you have to choose which guesses to carry through.
All of that costs more, so you also check that it beats a single layer.

**What it is.**
A deep GP feeds one random function into the next, which lets a model change its own lengthscale and make sudden jumps.
The price is that the composition is no longer Gaussian, so two approximations are needed.
One decides how each layer is represented, with inducing points or with random features.
The other decides how uncertainty passes between layers, with random samples or with sigma points.
The two notebooks take one decision each.

**The essence.** A deep GP is two choices, how to write a layer and how to pass uncertainty to the next one, and the published methods are combinations of them.

**Objectives.** By the end of the chapter you can:
- draw from a deep GP prior and say what a second layer adds that a warped input does not;
- place a published method in the grid below;
- say why passing sigma points gives a different model rather than a better approximation;
- check whether the extra layer earned its cost against a single non-stationary GP.

**Key equations**
- The stack: $f(\vect{x}) = f_L(f_{L-1}(\ldots f_1(\vect{x})))$ with $f_l \sim \mathcal{GP}(\mu_l, k_l)$
- Random samples between layers: $\mathcal{L} = \sum_n \mathbb{E}_{q(f_n^{L})}[\log p(y_n \mid f_n^{L})] - \sum_l \mathrm{KL}(q(\vect{u}_l) \Vert p(\vect{u}_l))$, with $f_n^{L}$ sampled through the layers
- Sigma points between layers: $p(y \mid \vect{x}) = \sum_s w_s \mathcal{N}(y; \mu(\gvect{\xi}_s), \sigma^2(\gvect{\xi}_s) + \sigma_\varepsilon^2)$ with $\gvect{\xi}_s$ the quadrature points of the layer below
- A layer by random features: $f_l(\vect{h}) = \mat{W}_l \phi_l(\vect{h})$ with Gaussian weights $\mat{W}_l$

| | Random samples | Sigma points |
| --- | --- | --- |
| Inducing points | [doubly stochastic deep GP](https://arxiv.org/abs/1705.08933) | [deep sigma point process](https://arxiv.org/abs/2002.09112) |
| Random features | [random feature expansions](https://arxiv.org/abs/1610.04386) | no published method known to us |

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 ★ | The layers: inducing points or random features | noun | `DeepGP` (model) | one layer written two ways, linear means that keep a deep prior from collapsing, weights as a Bayesian network | 5.21 | exists, [the edge of the sea ice](#gp-layers), and [deep random features](deep_random_fourier_features.ipynb) with `DeepVSSGP` |
| 16.2 ★ | Between layers: random samples or sigma points | verb | `deep_sigma_point_objective` (primitive) | a sampled bound against a finite mixture trained by maximum likelihood, calibration of the two | — | exists, [the next hour of sunshine](#gp-between); first look: [a curve of the height](#gp-many-step-12) |

**Note on 16.2.** The deep sigma point process is its own parametric model, trained by maximum likelihood, so a better score does not mean it approximates a deep GP better.

(gp-part-5)=
## Part V · Put it to work

*Can you trust it, and what will you do with it?*

**What it is.**
A fitted model is a claim about data it has not seen.
This part first tests that claim, then uses the model to decide something: where to evaluate, where to measure, what to report.
It ends with capstones that go through the whole series once each, on small synthetic data so that the truth is known.

**The essence.** Check the predictive distribution and not only its mean, then spend its uncertainty on a decision.

**Objectives.** By the end of the part you can:
- score a predictive distribution, and tell sharp from calibrated;
- choose between models when two criteria disagree;
- turn a posterior into the next measurement;
- start from a problem and make the four decisions of this series in order.

(gp-ch17)=
### 17 · Check

**Level 2 · verb.** Check the predictions against data the model has not seen.

**ELI5.**
A forecaster says "about twenty degrees, I'm certain" every day, and on average that is right.
It is still a bad forecast if the real temperature is often five degrees off.
So you hide some of the data, predict it, and check two things: how close you were, and whether the doubt you stated matches how often you missed.
Hide whole weeks or whole regions rather than single readings, because one reading is easy to guess from those on either side of it.

**What it is.**
The evidence asks how well the prior predicted the data, and leave-one-out asks how well the posterior predicts a point it has not seen.
They agree when the model is right, and their disagreement says something when it is not.
The second notebook scores predictions on held-out data, where a good mean with a wrong spread is caught.

**The essence.** A model that is wrong in an interesting way fails one check and passes another.

**Objectives.** By the end of the chapter you can:
- compute leave-one-out predictions from the factor you already have;
- explain a case where the evidence and leave-one-out prefer different models;
- report CRPS, coverage and a rank histogram, and say what each one misses;
- hold out blocks rather than points when the data are correlated.

**Key equations**
- Leave-one-out: $\mu_{-i} = y_i - [\mat{A}^{-1} \vect{y}]_i / [\mat{A}^{-1}]_{ii}$ and $\sigma_{-i}^2 = 1 / [\mat{A}^{-1}]_{ii}$, for $y_i$ given the rest
- CRPS: $\int (F(z) - \mathbf{1}\{y \le z\})^2 \mathrm{d}z$, and for a Gaussian $\sigma [z (2\Phi(z) - 1) + 2\varphi(z) - \pi^{-1/2}]$ with $z = (y - \mu)/\sigma$
- Coverage at level $1 - a$: $\frac{1}{M} \sum_m \mathbf{1}\{y_m \in [\mu_m \pm z_{1 - a/2} \sigma_m]\}$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 | Evidence, leave-one-out, and why they disagree | verb | `solve` (primitive) | prior against posterior prediction, comparing kernels, misspecified models | 3.4, 3.5, 3.12, 3.13 | exists, [a clock in the Greenland ice](#gp-evidence), on `leave_one_out_cv` |
| 17.2 | Scores: CRPS, coverage, rank histograms | verb | — | calibration and sharpness, blocked hold-outs, the integral transform | 15.1–15.4 | exists, [forecasts of El Niño](#gp-scores), on diagnostix |

(gp-ch18)=
### 18 · Decide

**Level 2 · verb.** Decide where to look next.

**ELI5.**
You can afford three more weather stations, so where should they go?
Where the map is least sure, but not all three in the same empty corner, because the first would already tell you most of what the others could.
You can even plan this before measuring anything: once the settings are fixed, how sure the map becomes depends on where you measure, not on what the readings say.
The same thinking picks the next experiment when each one takes a day to run.

**What it is.**
A posterior's variance says what is worth finding out next.
Bayesian optimisation uses it to choose the next run of an expensive simulator, and the model it builds along the way is an emulator.
Sensor placement uses it to choose a set of places to measure, before any of them has been measured, because, with the hyperparameters fixed, a Gaussian's posterior variance does not depend on the values observed.

**The essence.** Uncertainty is a budget, and a decision rule says where to spend it.

**Objectives.** By the end of the chapter you can:
- run a Bayesian optimisation loop with expected improvement, an upper confidence bound and Thompson samples;
- build an emulator and test it where it will be used;
- place sensors greedily by mutual information, and say how far from the best set that can be.

**Key equations**
- Expected improvement when minimising: $\mathrm{EI}(\vect{x}) = (f^\star - m_*) \Phi(z) + \sqrt{v_*} \varphi(z)$ with $z = (f^\star - m_*)/\sqrt{v_*}$ and $f^\star$ the best value so far
- Information in a set of sensors $S$: $I(f; \vect{y}_S) = \frac{1}{2} \log |\mat{I} + \sigma_\varepsilon^{-2} \mat{K}_{SS}|$
- Greedy placement: $s_{j+1} = \arg\max_s v_*(s \mid S_j)$ for equal noise, and $I(f; \vect{y}_{S_J}) \ge (1 - 1/e) \max_{|S| = J} I(f; \vect{y}_S)$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 | Bayesian optimisation and emulators | verb | — | acquisition functions, Thompson samples from pathwise draws, a simulator's surrogate | 14.9, 14.12, 14.18–14.20 | exists, [the source of a tsunami](#gp-bayes-opt) |
| 18.2 | Sensor placement: where to measure next | verb | — | mutual information, greedy design and its guarantee, design for the quantity you care about | 14.23 | exists, [thermometers on a reef](#gp-sensors) |

(gp-capstones)=
### Capstones

*Which choices fit your problem?*

Every capstone answers the same four questions, which are Parts I to IV: which form, what to approximate, what else is unknown, and how many functions.
Reading across the table shows how different problems lead to different answers.

| Capstone | Form | Approximate | Unknown | Many functions |
| --- | --- | --- | --- | --- |
| 19 Sea-surface height | precision, on a mesh | the model | the mean surface | currents, by physics |
| 20 Extremes | moment, few stations | the posterior (GEV) | the trend, station groups | location, scale, shape |
| 21.1 Methane retrieval | spectral, on the image | the solver | background and noise | gas and surface together |
| 21.2 Methane emission | state space, in time | the posterior (rate > 0) | the wind, an uncertain input | several sources |
| 21.3 Methane persistency | state space, in time | the posterior (events) | overpasses missing for a reason | sites that share a pattern |

(gp-ch19)=
### 19 · Ocean

**Level 1 · sentence.** The whole method, on sea-surface height.

**ELI5.**
Satellites measure the height of the sea along thin lines, and come back to the same place only days later.
People want the whole surface, because its slopes show where the currents run.
Everything between the lines is an informed guess.
This capstone draws the map, turns it into currents, and shows which parts were measured and which were guessed.
To test it, you hide one satellite track and try to predict it.

**What it is.**
An altimeter measures sea-surface height along thin tracks, days apart, and the map between them has to be inferred.
The capstone builds that map on a mesh with a Matérn prior, estimates the mean surface with it, and derives currents with an uncertainty.

**The essence.** The gaps between tracks are filled by the prior, so the prior deserves as much care as the data.

**Objectives.** By the end of the chapter you can:
- map a field from irregular tracks and separate it from a mean surface;
- turn a height posterior into a current posterior;
- say at which scales the map is data and at which it is prior.

**Key equations**
- Along-track data: $\vect{y} = \mat{H}(\gvect{\eta} + \gvect{\mu}_{\mathrm{MSS}}) + \gvect{\varepsilon}$ with $\mat{H}$ interpolating from the mesh to the track
- Geostrophic current: $u = -\frac{g}{f_0} \partial_y \eta$ and $v = \frac{g}{f_0} \partial_x \eta$, a linear observation as in [3.2](#gp-ch3)

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 19.1 ★ | A sea-surface-height map from satellite tracks | sentence | `SPDE` (structure) | mesh prior, mean surface, currents with uncertainty, blocked validation on a withheld track | 14.8 | new, on `SPDE` |

(gp-ch20)=
### 20 · Extremes

**Level 1 · sentence.** The whole method, on extremes.

**ELI5.**
A town wants a flood wall for the kind of rain that comes once in a hundred years on average, but its rain gauge has only run for forty.
Forty yearly records say very little about a storm that rare.
The towns around it have records too, and their storms behave much the same.
So each town borrows from the others, more from the near ones than the far ones, and even a place with no gauge gets an estimate.
If heavy rain is getting heavier, the estimate has to change with the years as well.

**What it is.**
A station's yearly maxima follow a generalised extreme-value distribution, and nearby stations have similar ones.
The capstone gives the distribution's parameters GP priors in space and a trend in time, and reads off return levels where there is no station.
[pyrox-xtreme's spatial extremes series](../xtreme/tutorials/spatial_extremes.md) does this on real stations, one step at a time; this notebook is the one-sitting version.

**The essence.** One station has too few extremes to learn from, so let the stations share.

**Objectives.** By the end of the chapter you can:
- put GPs on the parameters of a non-Gaussian distribution;
- map a 100-year return level with its uncertainty, including a trend;
- say why the map gives levels at each place and not the chance that several places are hit together.

**Key equations**
- Likelihood: $y_{s,t} \sim \mathrm{GEV}(\mu_s + \beta_s t, \sigma_s, \xi_s)$ with $\mu_s$, $\log \sigma_s$ and $\xi_s$ from GPs in space
- Return level: $z_T = \mu + \frac{\sigma}{\xi} [(-\log(1 - \frac{1}{T}))^{-\xi} - 1]$ for $\xi \ne 0$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 20.1 ★ | Return levels in space and time | sentence | — | a spatial GEV, station groups, a trend, marginal return levels | 14.1, 14.3, 14.5, 14.6 | new, in pyrox-xtreme |

(gp-ch21)=
### 21 · Methane: one chain, three questions

**Level 1 · sentence.** The whole method three times, each answer feeding the next.

**ELI5.**
A satellite passes over a gas field, and its picture shows a faint smudge that might be a methane leak.
First, how much of the smudge is gas, and how much is the ground looking odd?
Then, given the wind, how fast must the gas be leaking to make a smudge that size?
Last, does it leak all the time, or only on the day the satellite looked?
Each answer feeds the next, so any doubt at the start has to be carried through to the end.

**What it is.**
A satellite image of methane raises three questions in a row: how much gas is in each pixel, how fast the source is leaking, and how often it leaks.
Each is a Gaussian-process model, and each takes the previous one's posterior as its data, uncertainty included.
The three notebooks live in plumax, which owns the physics, so that pyrox does not depend on it.

**The essence.** Pass a distribution from one step to the next, not a number, and the last answer is honest about the first measurement.

**Objectives.** By the end of the chapter you can:
- retrieve a gas map with a spatial prior on the background, and report its uncertainty;
- estimate an emission rate that stays positive, with an uncertain wind;
- estimate how often a source is on from overpasses that cannot always see it.

**Key equations**
- Retrieval: $\vect{y} = \vect{b} + \mat{J} \vect{x} + \gvect{\varepsilon}$, with a GP prior on the enhancement $\vect{x}$ and another on the background $\vect{b}$
- Emission: $q(t) = e^{f(t)}$ with $f$ a Markov GP, and $\vect{x}_k \approx q(t_k) \vect{h}(\vect{w}_k) + \gvect{\varepsilon}_k$ with $\vect{h}$ the plume of a unit source in wind $\vect{w}_k$
- Persistency: events at rate $\lambda(t) = e^{g(t)}$, and $P(\text{seen at } t_k) = P(\text{on at } t_k) P(\text{detected} \mid q(t_k))$
- The next one: $P(\text{an event in } [t, t + h]) = 1 - \mathbb{E}[\exp(-\int_t^{t+h} \lambda(s) \mathrm{d}s)]$

| # | Tutorial | Role | You call | Key concepts | IDs | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 21.1 ★ | Retrieval: how much gas is in each pixel? | sentence | — | a linear retrieval with spatial priors, a spectral solve over the image, gas against surface | — | new, in plumax |
| 21.2 ★ | Emission: how fast is the source leaking? | sentence | — | a positive rate in time, wind as an uncertain input, several sources | — | new, in plumax |
| 21.3 ★ ⚒ | Persistency: is it on, and when will it be on again? | sentence | `OnOffRateSource` (model) | on–off behaviour, a Cox process, overpasses that could not have seen it | 14.14 | new, in plumax, on `OnOffRateSource` |

(gp-left-out)=
## What this page leaves out

These subjects touch Gaussian processes and are taught elsewhere, or not at all, on purpose.

- **Taught in the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/) (kernellib):** building kernels, checking that they are valid, kernels for spheres, graphs, meshes and flows, kernel ridge and the other models without a probability, and infinitely wide networks with their tangent kernel ([9.4](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch9)).
- **Taught with another subject:** GPs as learned dynamics (filtering), Bayesian quadrature (integration), and joint spatial extremes ([pyrox-xtreme](../xtreme/extremes.md)).
- **Taught where the linear algebra lives:** the numerics of Cholesky factors, jitter and mixed precision, and the operators behind each form (gaussx). Here they appear only as short callouts where they bite.
- **Not planned:** neural processes and foundation models, which learn a predictor from many data sets and do not condition a prior; Student-t processes; convolutional GPs; bandits; and causal GPs.

(gp-build-list)=
## What has to be built first

Three notebooks carry a ⚒ because part of them needs code that no library of ours has yet.
Each piece belongs to the library that owns its subject, and a row without an issue has none filed.

| For | What is missing | Where | Issue |
| --- | --- | --- | --- |
| 6.3 | a space × time state-space model | gaussx-infer | — |
| 12.1 | universal kriging | kernellib | [kernellib#288](https://github.com/jejjohnson/kernellib/issues/288) |
| 21.3 | a log-Gaussian Cox rate | plumax | [plumax#115](https://github.com/jejjohnson/plumax/issues/115) |

(sec-gp-examples)=
## Examples

The sidebar follows these contents: every page sits under the part and chapter it covers, with the number of its row, and a chapter without a page yet is only listed here.
Many of the notebooks predate the contents, so one can cover a row only in part, and two can share a number.
A notebook that covers several rows is in the sidebar once, and the rows marked **exists** link to it from each.
Three state-space examples belong to no row and are under "More examples" in chapter 6, and the notebooks of 13.1 and 13.4 are under "Writing models", because the neural-network series uses them too.
