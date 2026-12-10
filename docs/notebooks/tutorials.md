---
title: Gaussian process tutorials
short_title: Tutorials
---

A Gaussian process is a distribution over functions, $f \sim \mathcal{GP}(m, k)$, fixed by a mean function $m$ and a kernel $k$. These tutorials build Gaussian-process modelling from the kernel up to state-space models, uncertainty propagation and applications, one part at a time, and check each step against an exact answer: a closed form, a dense solve or a reference implementation.

The curriculum is organised along three axes:

1. **What the prior says:** kernels, their spectra, multi-output and structured kernels, and state-space forms.
2. **How we infer:** exact conditioning, sparse and spectral approximations, Laplace, expectation propagation and variational inference, Kalman filtering and sampling.
3. **What we do with it:** prediction with uncertainty, pathwise samples, propagation through uncertain inputs, and probabilistic programs in NumPyro.

Each part lives in the library that owns its subject. The Gaussian algebra and the structured linear operators that every GP calls are gaussx's, so their parts belong to gaussx's tutorials; kernel functions are kernellib's, and pyrox adds the priors on their hyperparameters. Every display equation is written once and collected in the [equation bank](../equations.md), with the notation used throughout.

## Curriculum at a glance

No part is written yet; each will be linked here as it lands, and the [examples](#sec-gp-examples) below cover some of the ground in the meantime.

- **Part 0 · Gaussian foundations** (gaussx): the multivariate Gaussian, its parameterisations, Bayesian updates and conditioning, and the numerics of Cholesky factors, log-determinants and solves.
- **Part 1 · Structured linear operators** (gaussx): the operator zoo, matrix identities, matrix-free operators, solvers, and traces, log-determinants and roots.
- **Part 2 · Kernels** (pyrox-gp, on kernellib): standard kernels with priors, spectral and deep kernels, multi-output kernels, spherical and non-Euclidean kernels.
- **Part 3 · Exact GP regression** (pyrox-gp): the posterior and the marginal likelihood, diagnostics, heteroscedastic noise, the high-level API, and constrained and physics-informed GPs.
- **Part 4 · Structured GPs** (pyrox-gp, pyrox-lgm): Kronecker and grid (Toeplitz) GPs, and sparse precisions on meshes.
- **Part 5 · Approximations and scalability** (pyrox-gp): random features, inducing points, inter-domain features, iterative solvers and deep GPs.
- **Part 6 · Non-conjugate likelihoods** (pyrox-gp): likelihoods and integrators, classification, Newton and Gauss–Newton, variational inference and expectation propagation.
- **Part 7 · Spectral GPs** (pyrox-gp): spectral densities, spectral kernel models, random Fourier features, Hilbert-space methods and variational spectral methods.
- **Part 8 · Markov and state-space GPs** (pyrox-ssm): SDE kernels, Kalman filtering and smoothing, parallel and nonlinear filters, ensembles and non-conjugate temporal models.
- **Part 9 · Sampling and conditioning** (pyrox-gp): pathwise sampling and Matheron's rule.
- **Part 10 · Uncertainty propagation** (pyrox-gp): uncertain inputs, analytic moments and the Bayesian GP-LVM.
- **Part 11 · Probabilistic programming** (pyrox): GPs as NumPyro models, pyrox's three modelling patterns, hierarchical models and sampling.
- **Part 12 · Ensembles** (pyrox): ensemble MAP and ensemble VI.
- **Part 13 · Data pipelines** (pyrox-nn): spatiotemporal preprocessing.
- **Part 14 · Applied case studies**: spatial extremes, sparse GPs on climate data, emulation and decision problems.
- **Part 15 · Metrics and calibration**: scoring rules and calibration of predictive distributions.

(sec-gp-examples)=
## Examples

The example notebooks under Gaussian processes, Core and State-space models in the sidebar predate this curriculum. Each moves into the part that covers it when that part is written.
