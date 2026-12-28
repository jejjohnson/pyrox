---
title: "2 · From a kernel to a prior"
short_title: "2 · Priors"
description: Choose a Gaussian-process prior from statements about sizes and distances, and check it by drawing from it.
---

A kernel becomes a prior when it is the covariance of a Gaussian, and draws from that Gaussian show what the kernel believes. This chapter chooses the distributions of the hyperparameters from statements you can defend, such as "the features are 50 to 500 km long", and compares draws with what is already known before any data are used. It is chapter 2 of the [Gaussian-process contents](../tutorials.md#gp-ch2). How to build the kernel itself is the subject of the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/).

| # | Notebook | What you take away |
| --- | --- | --- |
| 00 | [Draws, hyperparameters as random variables, and checking the prior](00_kernel_to_prior.ipynb) | A kernellib kernel with sampled hyperparameters and a pyrox kernel with attached priors give the same log-density. A range sets a lognormal prior ([](#eq-prior-range)), and a random amplitude gives the prior heavy tails, with a kurtosis of 8 instead of 3 ([](#eq-prior-kurtosis)). Zero crossings check the lengthscale ([](#eq-prior-crossings)): the default prior passes the check in 0 % of its draws and the one from ranges in 92 %. On twelve measurements the error falls from 9.3 to 4.3 cm. |

## Which smoothness for which variable

The lengthscale says how far a feature reaches, and the kernel's family says how rough the field is on the way. These are rules of thumb to start from, not measurements: draw from the prior and compare it with a map of your variable, as in the notebook above.

| What you map | Start with | Why |
| --- | --- | --- |
| Sea level, mesoscale eddies; soil moisture; salinity | `Matern(nu=1.5)` | one derivative: smooth eddies with sharp edges |
| Air temperature and pressure at synoptic scales; large-scale SST | `Matern(nu=2.5)` | balanced flow is smooth, but not infinitely smooth |
| Chlorophyll, rainfall, plumes of trace gases | `Matern(nu=0.5)` on the logarithm | patchy and intermittent, with values above zero |
| Wind and currents | a Matérn kernel per potential, through a derivative | the components are tied by physics, see [15.3](#gp-many-physics) |
| The output of a smooth simulator | `RBF` | the only case where infinitely many derivatives are plausible |

Rough or smooth, one lengthscale rarely fits all of an ocean basin or a mountain range; [sums and products](#gp-sums) and [deep kernels](#gp-deep-kernel) are the ways out.

Next: condition the prior on data, in [3.1 · The dense solve](../03_moment/00_dense_solve.ipynb).
