# Changelog

## [0.4.0](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.3.3...pyrox-nn-v0.4.0) (2026-12-31)


### ⚠ BREAKING CHANGES

* **nn:** `DenseFlipout` has no `weight` sample site any more. It holds `weight_loc`, `weight_scale` and `bias` as param sites and adds its KL as a factor. Use `DenseReparameterization` with NUTS or an autoguide.

### Features

* build four pieces of pyrox on the version that already exists ([#907](https://github.com/jejjohnson/pyrox/issues/907)) ([b4187fd](https://github.com/jejjohnson/pyrox/commit/b4187fd90a5b58ee6fbda35595ceef41b86231f8))
* factors take any prior, random features take any spectrum ([#913](https://github.com/jejjohnson/pyrox/issues/913)) ([819333e](https://github.com/jejjohnson/pyrox/commit/819333e3a01df8d5d59dfb818e05729d06bba2dc))
* **gp:** add a gp prior in which each reading has a few neighbours ([#706](https://github.com/jejjohnson/pyrox/issues/706)) ([5965b65](https://github.com/jejjohnson/pyrox/commit/5965b65199df37f1124b9978d3a1592897cb5318))
* **gp:** add a gp prior with inducing points and neighbours, and tutorial 9.7 ([#713](https://github.com/jejjohnson/pyrox/issues/713)) ([684f50f](https://github.com/jejjohnson/pyrox/commit/684f50fe81776adf90b477efd0168db4b5290cac))
* **gp:** let a stochastic solver read rows of a kernel operator ([#695](https://github.com/jejjohnson/pyrox/issues/695)) ([e446e9f](https://github.com/jejjohnson/pyrox/commit/e446e9f6ce8d75cddf92a74b761ee7ef879d8910))
* **gp:** predict jointly, with missing, new and held-out readings ([#826](https://github.com/jejjohnson/pyrox/issues/826)) ([45f131a](https://github.com/jejjohnson/pyrox/commit/45f131a5230ad20f3b9564eb467d9128e9220831))
* **gp:** several outputs in batches, a score of predictions, priors, features and spectral mixtures ([#835](https://github.com/jejjohnson/pyrox/issues/835)) ([95755dc](https://github.com/jejjohnson/pyrox/commit/95755dcddcd8aceacab95bbc198dd3fca41f661f))
* one base for the point processes, and a prior on the weights of any network ([#919](https://github.com/jejjohnson/pyrox/issues/919)) ([9f293c6](https://github.com/jejjohnson/pyrox/commit/9f293c62f00052a97bde3a45ba03f66cbe4e61c2))
* **ssm:** known mixes, changing noise and space-time maps ([#831](https://github.com/jejjohnson/pyrox/issues/831)) ([b35b7da](https://github.com/jejjohnson/pyrox/commit/b35b7da15dba636ebbf0b24ce80510a9c611189c))


### Bug Fixes

* **deps:** move to gauss-flows-maps 0.3.2 and gauss-flows-models 0.3.3 ([#866](https://github.com/jejjohnson/pyrox/issues/866)) ([9a295ad](https://github.com/jejjohnson/pyrox/commit/9a295adc9b0ac7f1bb63bfe8af596d96e051bcc2))
* **gp,ssm:** find precise readings in expectation propagation ([#758](https://github.com/jejjohnson/pyrox/issues/758)) ([696e1a9](https://github.com/jejjohnson/pyrox/commit/696e1a98e2b4821c1bd4889857b59c657560e139))
* **nn:** give DenseFlipout its sign flips and Matérn features isotropic frequencies ([#881](https://github.com/jejjohnson/pyrox/issues/881)) ([0be9b49](https://github.com/jejjohnson/pyrox/commit/0be9b49789103028121bb404c04255ee3cf87d95))

## [0.3.3](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.3.2...pyrox-nn-v0.3.3) (2026-12-25)


### Features

* **ssm:** a temporal gp observed through time averages ([#686](https://github.com/jejjohnson/pyrox/issues/686)) ([fb76729](https://github.com/jejjohnson/pyrox/commit/fb76729728b266d40b3bc0b5fc31c0e155ec372c)), refs [#653](https://github.com/jejjohnson/pyrox/issues/653) [#654](https://github.com/jejjohnson/pyrox/issues/654)

## [0.3.2](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.3.1...pyrox-nn-v0.3.2) (2026-12-05)


### Features

* **gp:** surrogate_fit, a GP surrogate for argminax's bayesian optimisation ([#622](https://github.com/jejjohnson/pyrox/issues/622)) ([116f8cf](https://github.com/jejjohnson/pyrox/commit/116f8cf05b2d78922148892ccfcff346e2eb5056)), closes [#606](https://github.com/jejjohnson/pyrox/issues/606)

## [0.3.1](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.3.0...pyrox-nn-v0.3.1) (2026-12-05)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#619](https://github.com/jejjohnson/pyrox/issues/619)) ([86fde20](https://github.com/jejjohnson/pyrox/commit/86fde201877a8046d1633641fca31b9ce30e8d65)), closes [#608](https://github.com/jejjohnson/pyrox/issues/608) [#609](https://github.com/jejjohnson/pyrox/issues/609) [#610](https://github.com/jejjohnson/pyrox/issues/610)

## [0.3.0](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.2.2...pyrox-nn-v0.3.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* **pyrox-nn:** the Bayesian conditioners take the condition as c in place of z, and take gamma_activation as a gauss_flows_maps.reparam map or a shorthand string. pyrox_nn.FiLM and pyrox_nn.deg2rad are removed, because geonnax removed them. pyrox-nn now needs geonnax v0.2.0, gauss-flows-maps v0.3.0 and kernellib v0.0.23.

### Code Refactoring

* **pyrox-nn:** move onto geonnax 0.2 and wrap gauss-flows-maps's conditioners ([#603](https://github.com/jejjohnson/pyrox/issues/603)) ([59d036b](https://github.com/jejjohnson/pyrox/commit/59d036bda952e0dcfb29834e92ef29798102a628)), closes [#602](https://github.com/jejjohnson/pyrox/issues/602) [#594](https://github.com/jejjohnson/pyrox/issues/594)

## [0.2.2](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.2.1...pyrox-nn-v0.2.2) (2026-12-01)


### Features

* **gp:** laplace and gauss-newton fits take a solver choice and run on a matrix-free prior ([#583](https://github.com/jejjohnson/pyrox/issues/583)) ([d75552a](https://github.com/jejjohnson/pyrox/commit/d75552a515e10985e0e7327382d0b72fab09bd51)), closes [#551](https://github.com/jejjohnson/pyrox/issues/551)
* **gp:** stochastic site variances from gaussx 0.8.4 for posterior linearisation, EP and Laplace ([#584](https://github.com/jejjohnson/pyrox/issues/584)) ([5c51534](https://github.com/jejjohnson/pyrox/commit/5c51534bb5979d6e4fe329c5587f8369818673e0))
* **nn:** last_layer_laplace takes a solver for the posterior precision ([#575](https://github.com/jejjohnson/pyrox/issues/575)) ([ac9e9e5](https://github.com/jejjohnson/pyrox/commit/ac9e9e517a362710cd9f39862885f1661bf998b6)), closes [#561](https://github.com/jejjohnson/pyrox/issues/561)


### Bug Fixes

* **gp:** preconditioned_cg_solver takes a diagonal that varies by point ([#578](https://github.com/jejjohnson/pyrox/issues/578)) ([5de2f03](https://github.com/jejjohnson/pyrox/commit/5de2f037f3669148ed3c67b52731f24030917c26)), closes [#555](https://github.com/jejjohnson/pyrox/issues/555)

## [0.2.1](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.2.0...pyrox-nn-v0.2.1) (2026-11-19)


### Features

* **lgm:** let SPDE.project_points take a grid with a one-node axis ([#441](https://github.com/jejjohnson/pyrox/issues/441)) ([f4e14db](https://github.com/jejjohnson/pyrox/commit/f4e14dbf32ca2b3650ef37d930e5c6733df9c46f)), closes [#397](https://github.com/jejjohnson/pyrox/issues/397)

## [0.2.0](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.1.1...pyrox-nn-v0.2.0) (2026-11-10)


### ⚠ BREAKING CHANGES

* **nn:** pyrox.inference.last_layer_laplace and LastLayerLaplace, released in pyrox-v0.1.2, are now pyrox_nn.last_layer_laplace and pyrox_nn.LastLayerLaplace, and the pyrox[laplace] extra is gone.

### Code Refactoring

* **nn:** move last_layer_laplace from the pyrox core to pyrox-nn ([#338](https://github.com/jejjohnson/pyrox/issues/338)) ([eb160ad](https://github.com/jejjohnson/pyrox/commit/eb160addfad27177ce45409ead31fbbc7a373a4e))

## [0.1.1](https://github.com/jejjohnson/pyrox/compare/pyrox-nn-v0.1.0...pyrox-nn-v0.1.1) (2026-10-23)


### Features

* **nn:** re-export GeoFNO, LearnedDeformation, ManifoldNO and BasisTransform from geonnax ([#303](https://github.com/jejjohnson/pyrox/issues/303)) ([0bff178](https://github.com/jejjohnson/pyrox/commit/0bff17865652a7cd0980672aac937c68697849a0))
* **pyrox-nn:** add GaussianRegressionHead, a Bayesian heteroscedastic regression head ([#325](https://github.com/jejjohnson/pyrox/issues/325)) ([c3c1827](https://github.com/jejjohnson/pyrox/commit/c3c18273b0fe3140c420057146bf56b6e3120195))
* **pyrox-nn:** add NeuralFieldEstimator for any Bayesian neural field ([#329](https://github.com/jejjohnson/pyrox/issues/329)) ([2ac68a5](https://github.com/jejjohnson/pyrox/commit/2ac68a57bbefcb765c733eee5c26ad11405980d3))
* **pyrox-nn:** add SphericalHarmonicFeatures, a weight-space GP on S² ([#326](https://github.com/jejjohnson/pyrox/issues/326)) ([ca81fee](https://github.com/jejjohnson/pyrox/commit/ca81feeae4d38a6b570d3ef82709acea9b4cd0e8))
* **pyrox-nn:** learned and per-observation noise in the BNF likelihood ([#328](https://github.com/jejjohnson/pyrox/issues/328)) ([fd2b394](https://github.com/jejjohnson/pyrox/commit/fd2b394a02e27412b441ba683b33d99f1b6cd55e))


### Bug Fixes

* **build:** ship a license file inside each package ([#300](https://github.com/jejjohnson/pyrox/issues/300)) ([a5c0501](https://github.com/jejjohnson/pyrox/commit/a5c05015573ab80122da11c86d9b574d5176ec4e))

## 0.1.0 (2026-07-25)


### ⚠ BREAKING CHANGES

* **core:** modules without pyrox_name now register sites under their class name instead of a per-instance id-derived scope; unnamed same-class siblings in one trace collide loudly.
* pyrox.gp, pyrox.nn, pyrox._basis, pyrox.api, and pyrox.preprocessing moved to the new pyrox-gp and pyrox-nn packages.

### Bug Fixes

* **core:** deterministic site-name scoping — class-name fallback replaces id-based names ([#187](https://github.com/jejjohnson/pyrox/issues/187)) ([1602310](https://github.com/jejjohnson/pyrox/commit/1602310e1674174c574094db464236e770d1c6a3))


### Code Refactoring

* split pyrox into a three-package uv workspace (pyrox, pyrox-gp, pyrox-nn) ([#177](https://github.com/jejjohnson/pyrox/issues/177)) ([bd7a99d](https://github.com/jejjohnson/pyrox/commit/bd7a99dd4aae36509ba7cf6ef6360a3668349660))

## Changelog
