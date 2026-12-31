# Changelog

## [0.2.7](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.2.6...pyrox-ssm-v0.2.7) (2026-12-31)


### Features

* build four pieces of pyrox on the version that already exists ([#907](https://github.com/jejjohnson/pyrox/issues/907)) ([b4187fd](https://github.com/jejjohnson/pyrox/commit/b4187fd90a5b58ee6fbda35595ceef41b86231f8))
* every sparse bound takes the same mask, batch size, kl weight and data ([#910](https://github.com/jejjohnson/pyrox/issues/910)) ([8b77f16](https://github.com/jejjohnson/pyrox/commit/8b77f16cf4e57437c5f3ab9f8262ef4f51c6486e))
* factors take any prior, random features take any spectrum ([#913](https://github.com/jejjohnson/pyrox/issues/913)) ([819333e](https://github.com/jejjohnson/pyrox/commit/819333e3a01df8d5d59dfb818e05729d06bba2dc))
* **gp:** a warp in front of any conjugate GP prior ([#837](https://github.com/jejjohnson/pyrox/issues/837)) ([820ca7d](https://github.com/jejjohnson/pyrox/commit/820ca7d752875bd477d8e8dbd1393cc60ddeb4e5))
* **gp:** add a gp prior in which each reading has a few neighbours ([#706](https://github.com/jejjohnson/pyrox/issues/706)) ([5965b65](https://github.com/jejjohnson/pyrox/commit/5965b65199df37f1124b9978d3a1592897cb5318))
* **gp:** add a gp prior with inducing points and neighbours, and tutorial 9.7 ([#713](https://github.com/jejjohnson/pyrox/issues/713)) ([684f50f](https://github.com/jejjohnson/pyrox/commit/684f50fe81776adf90b477efd0168db4b5290cac))
* **gp:** fit non-Gaussian readings over any prior, with one shared loop ([#894](https://github.com/jejjohnson/pyrox/issues/894)) ([483de05](https://github.com/jejjohnson/pyrox/commit/483de0592d33e48c4ce0fd2c31e1aae6d2c0f887))
* **gp:** let a stochastic solver read rows of a kernel operator ([#695](https://github.com/jejjohnson/pyrox/issues/695)) ([e446e9f](https://github.com/jejjohnson/pyrox/commit/e446e9f6ce8d75cddf92a74b761ee7ef879d8910))
* **gp:** mix any latent priors with OrthogonalMixingGPPrior ([#869](https://github.com/jejjohnson/pyrox/issues/869)) ([e612140](https://github.com/jejjohnson/pyrox/commit/e6121409c7439d78f7edf6c09f2f7c21304ee0bd))
* **gp:** predict jointly, with missing, new and held-out readings ([#826](https://github.com/jejjohnson/pyrox/issues/826)) ([45f131a](https://github.com/jejjohnson/pyrox/commit/45f131a5230ad20f3b9564eb467d9128e9220831))
* **gp:** several outputs in batches, a score of predictions, priors, features and spectral mixtures ([#835](https://github.com/jejjohnson/pyrox/issues/835)) ([95755dc](https://github.com/jejjohnson/pyrox/commit/95755dcddcd8aceacab95bbc198dd3fca41f661f))
* **pyrox-ssm:** report the evidence of expectation propagation itself ([#739](https://github.com/jejjohnson/pyrox/issues/739)) ([8e8c7ce](https://github.com/jejjohnson/pyrox/commit/8e8c7ce108ab32bed5155c680e72178cfc49bfdd))
* **ssm:** add a markov gp with inducing states, linear in the record and in the states ([#720](https://github.com/jejjohnson/pyrox/issues/720)) ([1ac654b](https://github.com/jejjohnson/pyrox/commit/1ac654bc29cde23fd02695888f0170ca3b4a1d3c))
* **ssm:** export the rational rbf, and add tutorial 9.5 ([#709](https://github.com/jejjohnson/pyrox/issues/709)) ([ca88a83](https://github.com/jejjohnson/pyrox/commit/ca88a83bd8cf4dcba9f9aa1da99019df3f86895a))
* **ssm:** forced means and settings that switch on a date ([#836](https://github.com/jejjohnson/pyrox/issues/836)) ([2283f56](https://github.com/jejjohnson/pyrox/commit/2283f56038f3e36fb90b9f1e2972597314cad32c))
* **ssm:** joint draws on every fitted time model ([#829](https://github.com/jejjohnson/pyrox/issues/829)) ([c15b1c5](https://github.com/jejjohnson/pyrox/commit/c15b1c59526e65789595b651ab14711b6b75bf17))
* **ssm:** known mixes, changing noise and space-time maps ([#831](https://github.com/jejjohnson/pyrox/issues/831)) ([b35b7da](https://github.com/jejjohnson/pyrox/commit/b35b7da15dba636ebbf0b24ce80510a9c611189c))


### Bug Fixes

* **deps:** move to gauss-flows-maps 0.3.2 and gauss-flows-models 0.3.3 ([#866](https://github.com/jejjohnson/pyrox/issues/866)) ([9a295ad](https://github.com/jejjohnson/pyrox/commit/9a295adc9b0ac7f1bb63bfe8af596d96e051bcc2))
* **gp,ssm:** find precise readings in expectation propagation ([#758](https://github.com/jejjohnson/pyrox/issues/758)) ([696e1a9](https://github.com/jejjohnson/pyrox/commit/696e1a98e2b4821c1bd4889857b59c657560e139))
* **gp,ssm:** keep floored ep sites centred on the tilted mean ([#755](https://github.com/jejjohnson/pyrox/issues/755)) ([9b18fb2](https://github.com/jejjohnson/pyrox/commit/9b18fb2afb324f9d011cf9443413674548bc8257))
* **gp:** score each reading with its own noise value ([#828](https://github.com/jejjohnson/pyrox/issues/828)) ([b897fe6](https://github.com/jejjohnson/pyrox/commit/b897fe66ef25a53883f3faea6951c5fe5429d892))
* **gp:** stop four silent failures of the gp models ([#790](https://github.com/jejjohnson/pyrox/issues/790)) ([ab84439](https://github.com/jejjohnson/pyrox/commit/ab84439c36b2728c578734815416514b856d85c6))

## [0.2.6](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.2.5...pyrox-ssm-v0.2.6) (2026-12-25)


### Features

* **ssm:** a temporal gp observed through time averages ([#686](https://github.com/jejjohnson/pyrox/issues/686)) ([fb76729](https://github.com/jejjohnson/pyrox/commit/fb76729728b266d40b3bc0b5fc31c0e155ec372c)), refs [#653](https://github.com/jejjohnson/pyrox/issues/653) [#654](https://github.com/jejjohnson/pyrox/issues/654)

## [0.2.5](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.2.4...pyrox-ssm-v0.2.5) (2026-12-05)


### Features

* **gp:** surrogate_fit, a GP surrogate for argminax's bayesian optimisation ([#622](https://github.com/jejjohnson/pyrox/issues/622)) ([116f8cf](https://github.com/jejjohnson/pyrox/commit/116f8cf05b2d78922148892ccfcff346e2eb5056)), closes [#606](https://github.com/jejjohnson/pyrox/issues/606)
* **ssm:** particle_factor adds a filterax particle filter's log-evidence to a NumPyro model ([#618](https://github.com/jejjohnson/pyrox/issues/618)) ([7e58ff4](https://github.com/jejjohnson/pyrox/commit/7e58ff4dee917780cf522cd44b2ae6ae4888f9c6)), closes [#611](https://github.com/jejjohnson/pyrox/issues/611)

## [0.2.4](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.2.3...pyrox-ssm-v0.2.4) (2026-12-05)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#619](https://github.com/jejjohnson/pyrox/issues/619)) ([86fde20](https://github.com/jejjohnson/pyrox/commit/86fde201877a8046d1633641fca31b9ce30e8d65)), closes [#608](https://github.com/jejjohnson/pyrox/issues/608) [#609](https://github.com/jejjohnson/pyrox/issues/609) [#610](https://github.com/jejjohnson/pyrox/issues/610)

## [0.2.3](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.2.2...pyrox-ssm-v0.2.3) (2026-12-01)


### Features

* **gp:** laplace and gauss-newton fits take a solver choice and run on a matrix-free prior ([#583](https://github.com/jejjohnson/pyrox/issues/583)) ([d75552a](https://github.com/jejjohnson/pyrox/commit/d75552a515e10985e0e7327382d0b72fab09bd51)), closes [#551](https://github.com/jejjohnson/pyrox/issues/551)
* **gp:** stochastic site variances from gaussx 0.8.4 for posterior linearisation, EP and Laplace ([#584](https://github.com/jejjohnson/pyrox/issues/584)) ([5c51534](https://github.com/jejjohnson/pyrox/commit/5c51534bb5979d6e4fe329c5587f8369818673e0))
* **pyrox-flows:** add the NumPyro bridges for gauss_flows flows ([#595](https://github.com/jejjohnson/pyrox/issues/595)) ([3e7f34f](https://github.com/jejjohnson/pyrox/commit/3e7f34f08011dd8e73a734e18f134e0639b6f1e3))

## [0.2.2](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.2.1...pyrox-ssm-v0.2.2) (2026-11-26)


### Features

* **ssm:** add ConditionedLinearGaussianSSM.predict, each channel's marginal mean and variance at every step ([#506](https://github.com/jejjohnson/pyrox/issues/506)) ([fa51cb0](https://github.com/jejjohnson/pyrox/commit/fa51cb05587a472061c2b580982436a33a8bc478))
* **ssm:** add joint posterior paths on the conditioned results, and prior simulation for LinearGaussianSSMPrior ([#515](https://github.com/jejjohnson/pyrox/issues/515)) ([ebf8b10](https://github.com/jejjohnson/pyrox/commit/ebf8b1078ce195072e17256c4c9064318314af4b))
* **ssm:** add MarkovGPSitesPrior over padded sites, with condition and predict ([#511](https://github.com/jejjohnson/pyrox/issues/511)) ([4534c56](https://github.com/jejjohnson/pyrox/commit/4534c56e7d8c198881cd12d3150833ed337271cd))
* **ssm:** add NonlinearGaussianSSMPrior and its conditioned form, on gaussx's nonlinear filter and smoother ([#512](https://github.com/jejjohnson/pyrox/issues/512)) ([824b9fb](https://github.com/jejjohnson/pyrox/commit/824b9fb39f1e54054dd7fe813f3fabcf0fdc9752))
* **ssm:** add NormalizingKalmanPrior.condition, so prediction lives on a conditioned result ([#510](https://github.com/jejjohnson/pyrox/issues/510)) ([1091f49](https://github.com/jejjohnson/pyrox/commit/1091f49db7df9909d4c0c8ff439ed68f29fc4c93))
* **ssm:** add SparseMarkovGPPrior.condition(guide), returning the conditioned sparse Markov GP ([#508](https://github.com/jejjohnson/pyrox/issues/508)) ([45ca979](https://github.com/jejjohnson/pyrox/commit/45ca9790432f367d32673d50b16edccf6344eec5))
* **ssm:** shared_plus_site_factor, the NumPyro factor of the shared-plus-site prior ([#507](https://github.com/jejjohnson/pyrox/issues/507)) ([d209e5d](https://github.com/jejjohnson/pyrox/commit/d209e5d1ca2ec839da16c82a0b2c42289fdbd3bb))

## [0.2.1](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.2.0...pyrox-ssm-v0.2.1) (2026-11-19)


### Features

* **ssm:** add include_noise to ConditionedMarkovGP.predict for the band of a new observation ([#431](https://github.com/jejjohnson/pyrox/issues/431)) ([e7e460b](https://github.com/jejjohnson/pyrox/commit/e7e460b344b2258f7a5c6c719f29aae7b8cf3856)), closes [#413](https://github.com/jejjohnson/pyrox/issues/413)
* **ssm:** add markov_gp_sites_factor, one factor over the padded sites from pad_sites ([#433](https://github.com/jejjohnson/pyrox/issues/433)) ([e1a8b29](https://github.com/jejjohnson/pyrox/commit/e1a8b29dafa8a00ecdaf1db79afa8307c0a9b667)), closes [#415](https://github.com/jejjohnson/pyrox/issues/415)
* **ssm:** add noncentred_log_normal for per-site hierarchical scales ([#439](https://github.com/jejjohnson/pyrox/issues/439)) ([a2e8277](https://github.com/jejjohnson/pyrox/commit/a2e82777e70134b8ed4cb69d6f0bdfdf5156e0e6)), closes [#414](https://github.com/jejjohnson/pyrox/issues/414)
* **ssm:** condition SharedPlusSiteMarkovGP and predict its shared and site signals at any times ([#435](https://github.com/jejjohnson/pyrox/issues/435)) ([ad2f1d3](https://github.com/jejjohnson/pyrox/commit/ad2f1d3b83141f83ff227f1faee82580ba2e3d00))
* **ssm:** give SharedPlusSiteMarkovGP component variances from decompose and a per-site mean ([#434](https://github.com/jejjohnson/pyrox/issues/434)) ([c2625a7](https://github.com/jejjohnson/pyrox/commit/c2625a75bd8ac47677639fe5efb18d3ec31a1feb))
* **ssm:** let pad_sites take per-site masks, so records with NaN gaps pad as they are ([#432](https://github.com/jejjohnson/pyrox/issues/432)) ([e96899a](https://github.com/jejjohnson/pyrox/commit/e96899a6934b5e9c2db90895b867fbd9d9db3279)), closes [#416](https://github.com/jejjohnson/pyrox/issues/416)


### Bug Fixes

* **ssm:** cap LaplaceMarkovInference's Newton step so Bernoulli fits converge at large prior variance ([#438](https://github.com/jejjohnson/pyrox/issues/438)) ([7ab450e](https://github.com/jejjohnson/pyrox/commit/7ab450ebf4fb625a6ff36caf3acf008665db03c9))
* **ssm:** let markov_gp_from_innovations run under parallel NUTS chains with the Cholesky root ([#437](https://github.com/jejjohnson/pyrox/issues/437)) ([341aad0](https://github.com/jejjohnson/pyrox/commit/341aad02531e8c4f15252dae0d6532d9229958bd))


### Performance Improvements

* **ssm:** add a parallel flag that filters Markov GPs with gaussx.parallel_kalman_filter ([#443](https://github.com/jejjohnson/pyrox/issues/443)) ([bd2415a](https://github.com/jejjohnson/pyrox/commit/bd2415a82eb4a96777b664de5ae229575a8463b5)), closes [#412](https://github.com/jejjohnson/pyrox/issues/412)
* **ssm:** differentiate LaplaceMarkovInference through its iterations by default ([#442](https://github.com/jejjohnson/pyrox/issues/442)) ([dc475b1](https://github.com/jejjohnson/pyrox/commit/dc475b161ba502fc398e686c0bb57e8eafa23c58)), closes [#422](https://github.com/jejjohnson/pyrox/issues/422)

## [0.2.0](https://github.com/jejjohnson/pyrox/compare/pyrox-ssm-v0.1.0...pyrox-ssm-v0.2.0) (2026-11-12)


### ⚠ BREAKING CHANGES

* these names are removed from pyrox_gp and importing them raises ImportError; import them from pyrox_ssm instead (`from pyrox_ssm import MarkovGPPrior`): MarkovGPPrior, ConditionedMarkovGP, markov_gp_factor, markov_gp_sample, SparseMarkovGPPrior, SparseConditionedMarkovGP, sparse_markov_elbo, sparse_markov_factor, LaplaceMarkovInference, GaussNewtonMarkovInference, PosteriorLinearizationMarkov, ExpectationPropagationMarkov, NonGaussConditionedMarkovGP, SDEKernel, SDEParams, MaternSDE, ConstantSDE, CosineSDE, PeriodicSDE, ProductSDE, QuasiPeriodicSDE, SumSDE, IntegratedWienerSDE. NormalizingKalmanPrior and normalizing_kalman_factor move to pyrox_ssm.flows (`from pyrox_ssm.flows import NormalizingKalmanPrior`, with the pyrox-ssm[flows] extra).

### Features

* **ssm:** add ensemble_factor over filterax.differentiable_assimilate, behind [ensemble] ([#407](https://github.com/jejjohnson/pyrox/issues/407)) ([06f64d3](https://github.com/jejjohnson/pyrox/commit/06f64d3871270718684601a969537721984ffed7))
* **ssm:** add LinearGaussianSSMPrior and route MarkovGPPrior's Kalman filtering through it ([#398](https://github.com/jejjohnson/pyrox/issues/398)) ([3fbdb1b](https://github.com/jejjohnson/pyrox/commit/3fbdb1b5d6f6b754fca35ba97373656ae2a047f9)), closes [#365](https://github.com/jejjohnson/pyrox/issues/365)
* **ssm:** add markov_gp_from_innovations, a whitened linear-time latent path for NUTS and SVI ([#404](https://github.com/jejjohnson/pyrox/issues/404)) ([9a4fc25](https://github.com/jejjohnson/pyrox/commit/9a4fc250af31e82690bfbbcf136a61cc8800a4a6))
* **ssm:** add nonlinear_ssm_factor over gaussx's moment-matched nonlinear Kalman filter ([#405](https://github.com/jejjohnson/pyrox/issues/405)) ([2875e04](https://github.com/jejjohnson/pyrox/commit/2875e04af65303f48924e2b2925594516fd98382)), closes [#368](https://github.com/jejjohnson/pyrox/issues/368)
* **ssm:** add SharedPlusSiteMarkovGP, a shared GP plus one GP per site on a merged time grid ([#403](https://github.com/jejjohnson/pyrox/issues/403)) ([8fb9c6b](https://github.com/jejjohnson/pyrox/commit/8fb9c6b57cf2f87c9808ba8d419229c2a8daf7d1)), closes [#370](https://github.com/jejjohnson/pyrox/issues/370)
* **ssm:** first-class observation masks on the Markov GP, and pad_sites for ragged sites ([#385](https://github.com/jejjohnson/pyrox/issues/385)) ([34fc398](https://github.com/jejjohnson/pyrox/commit/34fc398d5dcf0d1d2e19a57a12e7d18f886f4bb3))
* **ssm:** run the non-Gaussian Markov strategies on optimistix fixed points so they jit and differentiate ([#400](https://github.com/jejjohnson/pyrox/issues/400)) ([017f0e3](https://github.com/jejjohnson/pyrox/commit/017f0e3f85e0e50feb799687634abb28aacb2317)), closes [#367](https://github.com/jejjohnson/pyrox/issues/367)


### Bug Fixes

* **ssm:** report the corrected evidence from PosteriorLinearizationMarkov and ExpectationPropagationMarkov ([#401](https://github.com/jejjohnson/pyrox/issues/401)) ([fa8de57](https://github.com/jejjohnson/pyrox/commit/fa8de573c426fa989b63c8e3e7cad9de4f00bb54)), closes [#392](https://github.com/jejjohnson/pyrox/issues/392)


### Code Refactoring

* move the Markov-GP track from pyrox-gp to pyrox-ssm ([#383](https://github.com/jejjohnson/pyrox/issues/383)) ([4b57f2f](https://github.com/jejjohnson/pyrox/commit/4b57f2f512c5bb70d7320d27db242a63b9c7d043))

## 0.1.0 (2026-11-10)


### Features

* **ssm:** add the packages/pyrox-ssm package scaffold ([#378](https://github.com/jejjohnson/pyrox/issues/378)) ([ad0e87c](https://github.com/jejjohnson/pyrox/commit/ad0e87cb83721f117afd7db17110c340bf08859b))

## Changelog
