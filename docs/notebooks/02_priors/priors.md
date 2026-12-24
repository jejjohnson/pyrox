---
title: "Part 2 · From a kernel to a prior"
short_title: Part 2 · Priors
description: Choose a Gaussian-process prior from statements about sizes and distances, and check it by drawing from it.
---

A kernel becomes a prior when it is the covariance of a Gaussian, and draws from that Gaussian show what the kernel believes. This part chooses the distributions of the hyperparameters from statements you can defend, such as "the features are 50 to 500 km long", and compares draws with what is already known before any data are used. It is chapter 2 of the [Gaussian-process contents](../tutorials.md#gp-ch2). How to build the kernel itself is the subject of the [kernel series](https://jejjohnson.github.io/kernellib/tutorials/).

| # | Notebook | What you take away |
| --- | --- | --- |
| 00 | [Draws, hyperparameters as random variables, and checking the prior](00_kernel_to_prior.ipynb) | A kernellib kernel with sampled hyperparameters and a pyrox kernel with attached priors give the same log-density. A range sets a lognormal prior ([](#eq-prior-range)), and a random amplitude gives the prior heavy tails, with a kurtosis of 8 instead of 3 ([](#eq-prior-kurtosis)). Zero crossings check the lengthscale ([](#eq-prior-crossings)): the default prior passes the check in 0 % of its draws and the one from ranges in 92 %. On twelve measurements the error falls from 9.3 to 4.3 cm. |

Next: condition the prior on data, in [exact GP regression](../exact_gp_regression.ipynb).
