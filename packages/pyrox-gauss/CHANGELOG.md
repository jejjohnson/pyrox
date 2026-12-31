# Changelog

## [0.1.4](https://github.com/jejjohnson/pyrox/compare/pyrox-gauss-v0.1.3...pyrox-gauss-v0.1.4) (2026-12-31)


### Features

* every sparse bound takes the same mask, batch size, kl weight and data ([#910](https://github.com/jejjohnson/pyrox/issues/910)) ([8b77f16](https://github.com/jejjohnson/pyrox/commit/8b77f16cf4e57437c5f3ab9f8262ef4f51c6486e))
* factors take any prior, random features take any spectrum ([#913](https://github.com/jejjohnson/pyrox/issues/913)) ([819333e](https://github.com/jejjohnson/pyrox/commit/819333e3a01df8d5d59dfb818e05729d06bba2dc))
* **gp:** a warp in front of any conjugate GP prior ([#837](https://github.com/jejjohnson/pyrox/issues/837)) ([820ca7d](https://github.com/jejjohnson/pyrox/commit/820ca7d752875bd477d8e8dbd1393cc60ddeb4e5))
* **gp:** add a gp prior in which each reading has a few neighbours ([#706](https://github.com/jejjohnson/pyrox/issues/706)) ([5965b65](https://github.com/jejjohnson/pyrox/commit/5965b65199df37f1124b9978d3a1592897cb5318))
* **gp:** add a gp prior with inducing points and neighbours, and tutorial 9.7 ([#713](https://github.com/jejjohnson/pyrox/issues/713)) ([684f50f](https://github.com/jejjohnson/pyrox/commit/684f50fe81776adf90b477efd0168db4b5290cac))
* **gp:** add binomial and negative binomial likelihoods, on numbers shared with pyrox-lgm ([#883](https://github.com/jejjohnson/pyrox/issues/883)) ([fa0c8a8](https://github.com/jejjohnson/pyrox/commit/fa0c8a850aa17052cc4a5d90f9d2eabcc914924d))
* **gp:** fit non-Gaussian readings over any prior, with one shared loop ([#894](https://github.com/jejjohnson/pyrox/issues/894)) ([483de05](https://github.com/jejjohnson/pyrox/commit/483de0592d33e48c4ce0fd2c31e1aae6d2c0f887))
* **gp:** let a stochastic solver read rows of a kernel operator ([#695](https://github.com/jejjohnson/pyrox/issues/695)) ([e446e9f](https://github.com/jejjohnson/pyrox/commit/e446e9f6ce8d75cddf92a74b761ee7ef879d8910))
* **gp:** predict jointly, with missing, new and held-out readings ([#826](https://github.com/jejjohnson/pyrox/issues/826)) ([45f131a](https://github.com/jejjohnson/pyrox/commit/45f131a5230ad20f3b9564eb467d9128e9220831))
* **ssm:** known mixes, changing noise and space-time maps ([#831](https://github.com/jejjohnson/pyrox/issues/831)) ([b35b7da](https://github.com/jejjohnson/pyrox/commit/b35b7da15dba636ebbf0b24ce80510a9c611189c))


### Bug Fixes

* **gauss:** keep the digits of an ep site under a narrow cavity ([#957](https://github.com/jejjohnson/pyrox/issues/957)) ([032caaa](https://github.com/jejjohnson/pyrox/commit/032caaa139ea30b48a5becb92e9a55b98316f2a3)), refs [#929](https://github.com/jejjohnson/pyrox/issues/929)
* **gp,ssm:** find precise readings in expectation propagation ([#758](https://github.com/jejjohnson/pyrox/issues/758)) ([696e1a9](https://github.com/jejjohnson/pyrox/commit/696e1a98e2b4821c1bd4889857b59c657560e139))

## [0.1.3](https://github.com/jejjohnson/pyrox/compare/pyrox-gauss-v0.1.2...pyrox-gauss-v0.1.3) (2026-12-25)


### Features

* **ssm:** a temporal gp observed through time averages ([#686](https://github.com/jejjohnson/pyrox/issues/686)) ([fb76729](https://github.com/jejjohnson/pyrox/commit/fb76729728b266d40b3bc0b5fc31c0e155ec372c)), refs [#653](https://github.com/jejjohnson/pyrox/issues/653) [#654](https://github.com/jejjohnson/pyrox/issues/654)

## [0.1.2](https://github.com/jejjohnson/pyrox/compare/pyrox-gauss-v0.1.1...pyrox-gauss-v0.1.2) (2026-12-05)


### Bug Fixes

* **deps:** declare gaussx-linalg and gaussx-infer in place of gaussx ([#619](https://github.com/jejjohnson/pyrox/issues/619)) ([86fde20](https://github.com/jejjohnson/pyrox/commit/86fde201877a8046d1633641fca31b9ce30e8d65)), closes [#608](https://github.com/jejjohnson/pyrox/issues/608) [#609](https://github.com/jejjohnson/pyrox/issues/609) [#610](https://github.com/jejjohnson/pyrox/issues/610)

## [0.1.1](https://github.com/jejjohnson/pyrox/compare/pyrox-gauss-v0.1.0...pyrox-gauss-v0.1.1) (2026-12-01)


### Features

* **gp:** stochastic site variances from gaussx 0.8.4 for posterior linearisation, EP and Laplace ([#584](https://github.com/jejjohnson/pyrox/issues/584)) ([5c51534](https://github.com/jejjohnson/pyrox/commit/5c51534bb5979d6e4fe329c5587f8369818673e0))
* **pyrox-flows:** add the NumPyro bridges for gauss_flows flows ([#595](https://github.com/jejjohnson/pyrox/issues/595)) ([3e7f34f](https://github.com/jejjohnson/pyrox/commit/3e7f34f08011dd8e73a734e18f134e0639b6f1e3))

## 0.1.0 (2026-11-19)


### Features

* **gauss:** add pyrox-gauss, the Gaussian NumPyro distributions that leave gaussx ([#458](https://github.com/jejjohnson/pyrox/issues/458)) ([d0bda61](https://github.com/jejjohnson/pyrox/commit/d0bda615c5424433aa499fe1574579e3da3241a5))

## Changelog
