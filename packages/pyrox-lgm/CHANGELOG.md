# Changelog

## [0.2.4](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.2.3...pyrox-lgm-v0.2.4) (2026-12-31)


### Features

* factors take any prior, random features take any spectrum ([#913](https://github.com/jejjohnson/pyrox/issues/913)) ([819333e](https://github.com/jejjohnson/pyrox/commit/819333e3a01df8d5d59dfb818e05729d06bba2dc))
* **gp:** add a gp prior in which each reading has a few neighbours ([#706](https://github.com/jejjohnson/pyrox/issues/706)) ([5965b65](https://github.com/jejjohnson/pyrox/commit/5965b65199df37f1124b9978d3a1592897cb5318))
* **gp:** add a gp prior with inducing points and neighbours, and tutorial 9.7 ([#713](https://github.com/jejjohnson/pyrox/issues/713)) ([684f50f](https://github.com/jejjohnson/pyrox/commit/684f50fe81776adf90b477efd0168db4b5290cac))
* **gp:** add binomial and negative binomial likelihoods, on numbers shared with pyrox-lgm ([#883](https://github.com/jejjohnson/pyrox/issues/883)) ([fa0c8a8](https://github.com/jejjohnson/pyrox/commit/fa0c8a850aa17052cc4a5d90f9d2eabcc914924d))
* **gp:** let a stochastic solver read rows of a kernel operator ([#695](https://github.com/jejjohnson/pyrox/issues/695)) ([e446e9f](https://github.com/jejjohnson/pyrox/commit/e446e9f6ce8d75cddf92a74b761ee7ef879d8910))
* **gp:** predict jointly, with missing, new and held-out readings ([#826](https://github.com/jejjohnson/pyrox/issues/826)) ([45f131a](https://github.com/jejjohnson/pyrox/commit/45f131a5230ad20f3b9564eb467d9128e9220831))
* **gp:** several outputs in batches, a score of predictions, priors, features and spectral mixtures ([#835](https://github.com/jejjohnson/pyrox/issues/835)) ([95755dc](https://github.com/jejjohnson/pyrox/commit/95755dcddcd8aceacab95bbc198dd3fca41f661f))
* one base for the point processes, and a prior on the weights of any network ([#919](https://github.com/jejjohnson/pyrox/issues/919)) ([9f293c6](https://github.com/jejjohnson/pyrox/commit/9f293c62f00052a97bde3a45ba03f66cbe4e61c2))
* **ssm:** known mixes, changing noise and space-time maps ([#831](https://github.com/jejjohnson/pyrox/issues/831)) ([b35b7da](https://github.com/jejjohnson/pyrox/commit/b35b7da15dba636ebbf0b24ce80510a9c611189c))


### Bug Fixes

* **deps:** move to gauss-flows-maps 0.3.2 and gauss-flows-models 0.3.3 ([#866](https://github.com/jejjohnson/pyrox/issues/866)) ([9a295ad](https://github.com/jejjohnson/pyrox/commit/9a295adc9b0ac7f1bb63bfe8af596d96e051bcc2))
* **gp,ssm:** find precise readings in expectation propagation ([#758](https://github.com/jejjohnson/pyrox/issues/758)) ([696e1a9](https://github.com/jejjohnson/pyrox/commit/696e1a98e2b4821c1bd4889857b59c657560e139))

## [0.2.3](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.2.2...pyrox-lgm-v0.2.3) (2026-12-25)


### Features

* **ssm:** a temporal gp observed through time averages ([#686](https://github.com/jejjohnson/pyrox/issues/686)) ([fb76729](https://github.com/jejjohnson/pyrox/commit/fb76729728b266d40b3bc0b5fc31c0e155ec372c)), refs [#653](https://github.com/jejjohnson/pyrox/issues/653) [#654](https://github.com/jejjohnson/pyrox/issues/654)


### Bug Fixes

* **lgm:** keep a grid SPDE sparse inside Kronecker and Replicate ([#681](https://github.com/jejjohnson/pyrox/issues/681)) ([06a5969](https://github.com/jejjohnson/pyrox/commit/06a596967a1cc86dee195bfdb258ba35d46e8cd3))

## [0.2.2](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.2.1...pyrox-lgm-v0.2.2) (2026-12-05)


### Features

* **gp:** surrogate_fit, a GP surrogate for argminax's bayesian optimisation ([#622](https://github.com/jejjohnson/pyrox/issues/622)) ([116f8cf](https://github.com/jejjohnson/pyrox/commit/116f8cf05b2d78922148892ccfcff346e2eb5056)), closes [#606](https://github.com/jejjohnson/pyrox/issues/606)

## [0.2.1](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.2.0...pyrox-lgm-v0.2.1) (2026-12-05)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#619](https://github.com/jejjohnson/pyrox/issues/619)) ([86fde20](https://github.com/jejjohnson/pyrox/commit/86fde201877a8046d1633641fca31b9ce30e8d65)), closes [#608](https://github.com/jejjohnson/pyrox/issues/608) [#609](https://github.com/jejjohnson/pyrox/issues/609) [#610](https://github.com/jejjohnson/pyrox/issues/610)

## [0.2.0](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.1.6...pyrox-lgm-v0.2.0) (2026-12-05)


### ⚠ BREAKING CHANGES

* **pyrox-nn:** the Bayesian conditioners take the condition as c in place of z, and take gamma_activation as a gauss_flows_maps.reparam map or a shorthand string. pyrox_nn.FiLM and pyrox_nn.deg2rad are removed, because geonnax removed them. pyrox-nn now needs geonnax v0.2.0, gauss-flows-maps v0.3.0 and kernellib v0.0.23.

### Code Refactoring

* **pyrox-nn:** move onto geonnax 0.2 and wrap gauss-flows-maps's conditioners ([#603](https://github.com/jejjohnson/pyrox/issues/603)) ([59d036b](https://github.com/jejjohnson/pyrox/commit/59d036bda952e0dcfb29834e92ef29798102a628)), closes [#602](https://github.com/jejjohnson/pyrox/issues/602) [#594](https://github.com/jejjohnson/pyrox/issues/594)

## [0.1.6](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.1.5...pyrox-lgm-v0.1.6) (2026-12-01)


### Features

* **gp:** laplace and gauss-newton fits take a solver choice and run on a matrix-free prior ([#583](https://github.com/jejjohnson/pyrox/issues/583)) ([d75552a](https://github.com/jejjohnson/pyrox/commit/d75552a515e10985e0e7327382d0b72fab09bd51)), closes [#551](https://github.com/jejjohnson/pyrox/issues/551)
* **gp:** stochastic site variances from gaussx 0.8.4 for posterior linearisation, EP and Laplace ([#584](https://github.com/jejjohnson/pyrox/issues/584)) ([5c51534](https://github.com/jejjohnson/pyrox/commit/5c51534bb5979d6e4fe329c5587f8369818673e0))

## [0.1.5](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.1.4...pyrox-lgm-v0.1.5) (2026-11-26)


### Features

* **lgm:** add INLAResult.predict_moments, the exact mixture mean and variance of the predictor ([#546](https://github.com/jejjohnson/pyrox/issues/546)) ([ccb8c1f](https://github.com/jejjohnson/pyrox/commit/ccb8c1fe1e15b4ad57a41a87d6b1aa80fdf597a6)), closes [#540](https://github.com/jejjohnson/pyrox/issues/540)
* **lgm:** add lgm_factor and lgm_laplace_factor, the collapsed factors of an LGMPrior ([#544](https://github.com/jejjohnson/pyrox/issues/544)) ([b50feb3](https://github.com/jejjohnson/pyrox/commit/b50feb3773d7998fb18bbd69107ee0efd45c671d)), closes [#538](https://github.com/jejjohnson/pyrox/issues/538)
* **lgm:** add LGMPrior, the latent field of an LGM without its likelihood ([#542](https://github.com/jejjohnson/pyrox/issues/542)) ([303501e](https://github.com/jejjohnson/pyrox/commit/303501e6451f5c11be567205aa0954ac5b1a22cf)), closes [#536](https://github.com/jejjohnson/pyrox/issues/536)
* **lgm:** add LGMPrior.condition and condition_nongauss, returning the conditioned LGM ([#545](https://github.com/jejjohnson/pyrox/issues/545)) ([d0b6088](https://github.com/jejjohnson/pyrox/commit/d0b6088ed6f5f48f94e048007950096b4233d2f3)), closes [#539](https://github.com/jejjohnson/pyrox/issues/539)
* **lgm:** add log_marginal on LGMPrior and LGM, with log_posterior_theta built on it ([#543](https://github.com/jejjohnson/pyrox/issues/543)) ([ecdc805](https://github.com/jejjohnson/pyrox/commit/ecdc8054ea36681f3a324aafce0110a782b38fbd)), closes [#537](https://github.com/jejjohnson/pyrox/issues/537)


### Bug Fixes

* **lgm:** a model with several intrinsic components has an exact posterior ([#564](https://github.com/jejjohnson/pyrox/issues/564)) ([53ddda3](https://github.com/jejjohnson/pyrox/commit/53ddda39cd46f0bb871e7a30af9d19f83ecce59b))
* **lgm:** inla() and LGM.laplace reject an improper posterior ([#569](https://github.com/jejjohnson/pyrox/issues/569)) ([a37bf49](https://github.com/jejjohnson/pyrox/commit/a37bf49528515a8fc33421f1f88b91760e393590))

## [0.1.4](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.1.3...pyrox-lgm-v0.1.4) (2026-11-19)


### Features

* **lgm:** add MarkovGP, a gaussx SDE kernel on sorted times as a GMRF component ([#448](https://github.com/jejjohnson/pyrox/issues/448)) ([38feb4b](https://github.com/jejjohnson/pyrox/commit/38feb4b68153da8e11b0baf66479a1ba5a29ae87))
* **lgm:** let SPDE.project_points take a grid with a one-node axis ([#441](https://github.com/jejjohnson/pyrox/issues/441)) ([f4e14db](https://github.com/jejjohnson/pyrox/commit/f4e14dbf32ca2b3650ef37d930e5c6733df9c46f)), closes [#397](https://github.com/jejjohnson/pyrox/issues/397)

## [0.1.3](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.1.2...pyrox-lgm-v0.1.3) (2026-10-23)


### Features

* **pyrox-nn:** add NeuralFieldEstimator for any Bayesian neural field ([#329](https://github.com/jejjohnson/pyrox/issues/329)) ([2ac68a5](https://github.com/jejjohnson/pyrox/commit/2ac68a57bbefcb765c733eee5c26ad11405980d3))


### Bug Fixes

* **build:** ship a license file inside each package ([#300](https://github.com/jejjohnson/pyrox/issues/300)) ([a5c0501](https://github.com/jejjohnson/pyrox/commit/a5c05015573ab80122da11c86d9b574d5176ec4e))

## [0.1.2](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.1.1...pyrox-lgm-v0.1.2) (2026-10-09)


### Bug Fixes

* **lgm:** reproduce r-inla's integration over theta in inla() ([#287](https://github.com/jejjohnson/pyrox/issues/287)) ([391087e](https://github.com/jejjohnson/pyrox/commit/391087e8e3a5ea91cd83441695238b0d8d299456))

## [0.1.1](https://github.com/jejjohnson/pyrox/compare/pyrox-lgm-v0.1.0...pyrox-lgm-v0.1.1) (2026-10-05)


### Features

* **lgm:** simplified Laplace strategy (strategy="sla") ([#269](https://github.com/jejjohnson/pyrox/issues/269)) ([eec12af](https://github.com/jejjohnson/pyrox/commit/eec12af7909938f63fdeee116ce4ba7a8a18c869))

## 0.1.0 (2026-10-04)


### Features

* **lgm:** add LGM, inla() and INLAResult (P8) ([#266](https://github.com/jejjohnson/pyrox/issues/266)) ([d0210c9](https://github.com/jejjohnson/pyrox/commit/d0210c9d24ea248848c8be217081ce0ac9ee341e))
* **lgm:** areal components Besag, BYM2, CAR and Leroux (P7, part 3) ([#263](https://github.com/jejjohnson/pyrox/issues/263)) ([4a25634](https://github.com/jejjohnson/pyrox/commit/4a256342c08a1d5ba4553ea94ab2cef35242d38a))
* **lgm:** component base, NumPyro face, temporal and generic components (P7, part 2) ([#262](https://github.com/jejjohnson/pyrox/issues/262)) ([d7a5a70](https://github.com/jejjohnson/pyrox/commit/d7a5a70cd0f6281ba683f157cf8e19c85d116e9d))
* **lgm:** diagnostics, predictor marginals and f(...) formula sugar (P9, part 1) ([#267](https://github.com/jejjohnson/pyrox/issues/267)) ([d12a4cd](https://github.com/jejjohnson/pyrox/commit/d12a4cde79572f357cc489fb6654241734747173))
* **lgm:** penalised-complexity priors (P7, part 1) ([#261](https://github.com/jejjohnson/pyrox/issues/261)) ([053aa51](https://github.com/jejjohnson/pyrox/commit/053aa51b81f4877b2c823345e270eae907930f00))
* **lgm:** scaffold the pyrox-lgm package (P6) ([#260](https://github.com/jejjohnson/pyrox/issues/260)) ([974f564](https://github.com/jejjohnson/pyrox/commit/974f56415f35563832b0b444272e472e1c6b5a81)), closes [#252](https://github.com/jejjohnson/pyrox/issues/252)
* **lgm:** SPDE component, Kronecker and Replicate combinators (P7, part 4) ([#264](https://github.com/jejjohnson/pyrox/issues/264)) ([ae810d1](https://github.com/jejjohnson/pyrox/commit/ae810d115acf46206354779549312432a49cbd4b)), closes [#253](https://github.com/jejjohnson/pyrox/issues/253)
