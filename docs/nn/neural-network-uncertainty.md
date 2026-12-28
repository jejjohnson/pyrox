---
title: Know when you're guessing
subtitle: "Uncertainty for neural networks, with pyrox-nn: 46 notebooks in ten parts"
short_title: Know when you're guessing
description: "The contents of the pyrox-nn tutorial series on Bayesian neural networks: 46 notebooks in 11 chapters and ten parts, from a network that is sure and wrong to error bars on a map of ocean CO₂, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

A network trained on clear open-ocean water will still give you a chlorophyll value for a green coastal bay, and it will give it with the same confidence. A network has two reasons to be unsure: the data are noisy, and the weights were fitted to a finite sample and could have come out differently. This series is about telling the two apart, putting a number on each, and using them: to widen an interval, to raise an alarm far from the data, to choose where to measure next, or to call the expensive model instead of its emulator. It goes through the ways people do this in practice (priors on weights, heads that predict their own noise, Laplace, variational inference, sampling, ensembles and distance-aware heads), each with its cost and the way it fails, and ends with neural fields and three larger problems. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 20 notebooks with a ★ are the core path, which goes from a network that is sure and wrong to a neural field with error bars, and can be read alone and in order. If you already train networks and want error bars this week, read [Part I](#bnn-part-1), then [Part III](#bnn-part-3) (Laplace after training) and [Part VI](#bnn-part-6) (ensembles), then [Part VIII](#bnn-part-8) to check them.

**Where this series starts.** It assumes you can train a network in JAX and Equinox. Bayesian linear regression and the link between networks and kernels are in the [kernel tutorials](https://jejjohnson.github.io/kernellib/tutorials/) ([chapter 5](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch5) and [chapter 9](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch9)). The mechanics of the Laplace approximation and the Bayesian learning rule are in the optimisation series [The bottom of the valley](https://jejjohnson.github.io/argminax/tutorials/) ([chapter 7](https://jejjohnson.github.io/argminax/tutorials/#opt-ch7) and [chapter 14](https://jejjohnson.github.io/argminax/tutorials/#opt-ch14)). This series uses both on networks and does not derive them again.

**Who does what.** pyrox-nn holds the Bayesian layers, the heads, last-layer Laplace, the SNGP head, the rank-1 ensemble layers and the Bayesian neural field; each wraps a deterministic core from [geonnax](https://jejjohnson.github.io/geonnax/) and swaps its weights for NumPyro sites. pyrox runs ensembles of MAP or VI fits, pyrox-gp gives a GP head, [argminax](https://jejjohnson.github.io/argminax/) computes the curvature of a fitted network and trains with IVON, NumPyro samples, and [diagnostix](https://jejjohnson.github.io/diagnostix/) scores the result. Each chapter has an *Under the hood* paragraph that names what it uses.

**What the letters mean.** [One table](#bnn-symbols) holds the symbols that every chapter shares, with their shapes, and each chapter adds its own before its equations.

**Status.** *New* means the notebook has not been written. *Rework* means that a notebook in these docs already does part of it, and moves into the series. A ⚒ marks a notebook that needs code we don't have yet, and [the list at the end](#bnn-build-list) says what is missing. Every number under *Where it breaks* was measured, on a small made-up version of the system it names.

(bnn-levels-roles)=
## Levels and roles

The whole series is one sentence: **put a prior on the weights of a network, condition it on data as well as you can afford, keep the spread, then check it and use it.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what chapter 1 and the capstones do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [2](#bnn-ch2), [3](#bnn-ch3), [10](#bnn-ch10) | a prior on weights, a noise head, a field of sea surface temperature |
| adjective | what is it like, and what does that allow? | [8](#bnn-ch8) | distance-aware |
| verb | what is done? | [9](#bnn-ch9) | score, calibrate, choose where to measure |
| adverb | how, and what could you swap? | [6](#bnn-ch6) | by sampling, with a quieter gradient |
| noun phrase | what holds the answer? | [4](#bnn-ch4), [5](#bnn-ch5), [7](#bnn-ch7) | a Gaussian at the minimum, five trained networks |
| sentence | what does the whole thing do? | [1](#bnn-ch1), [11](#bnn-ch11) | a map of ocean CO₂ uptake with error bars |

The roles also say what you can compare. Chapters 4 to 7 all answer the same question, what holds the posterior or how you reach it, so [7.4](#bnn-ch7) can put them side by side on one problem. It is marked **mixed** because it holds several roles at once.

**What you call is the main object you import, and its rung on the same ladder.** The rungs are explained [in the Gaussian-process contents](#gp-levels-roles). In short, a structure is a noun, a primitive a verb, a strategy an adverb, a model a noun phrase and an algorithm a sentence, whereas setup builds a structure or a model's state once. A Bayesian layer is a model here, because it holds its weights and their prior. The role and the rung can differ: [5.2](#bnn-ch5) is an adverb (a quieter gradient), but what you import is `DenseFlipout`, a layer. A dash means that the notebook needs code we don't have yet, that its main tool belongs to NumPyro or Equinox, or that its code is not chosen yet.

(bnn-contents)=
## Contents

The name in brackets is the [system](#bnn-systems) the notebook runs on.

The columns on the left are the level, the status, the role and the rung of what you call: ◐ a notebook in these docs already does part of it, ○ it is still to be written.

```text
L1    sentence                Know when you're guessing (46)        ★ = core path, ⚒ = needs new code
                              ├── I · One network, many answers (7): what doesn't a network know?
L1    sentence                │   ├── 1  Two kinds of doubt
L2  ○ verb                    │   │   ├── ★ 1.1  Sure and wrong: a chlorophyll network inside and outside the waters it was trained on  [ocean colour]
L2  ○ noun         algorithm  │   │   ├── ★ 1.2  Noise in the data, doubt in the weights: two spreads from one picture  [ocean colour]
L2  ○ verb         primitive  │   │   └──   1.3  How to score a guess with a spread: likelihood, CRPS, coverage, reliability  [ocean colour]
L2    noun                    │   └── 2  From a fit to a belief
L3  ◐ noun                    │       ├── ★ 2.1  Weight decay is a prior: MAP, and what L2 and L1 believe  [river flow]
L3  ○ verb         model      │       ├── ★ 2.2  Before any data: draw networks from the prior and look at them  [river flow]
L3  ○ noun         model      │       ├──   2.3  Priors that switch weights off: the horseshoe  [river flow]
L3  ○ noun         model      │       └──   2.4  A prior on the function, not the weights: noise-contrastive priors  [river flow]
                              ├── II · Noise you can't remove (4): what if the data themselves are noisy?
L2    noun                    │   └── 3  Heads that predict their own spread
L3  ○ noun         model      │       ├── ★ 3.1  A network that predicts its noise, and how it cheats  [wave height]
L3  ○ noun                    │       ├──   3.2  Heavy tails and quantiles: Student-t and pinball heads  [wave height]
L3  ○ noun         model      │       ├──   3.3  More than one answer: mixture-density heads  [wave height in crossing seas]
L3  ○ noun         model      │       └── ★ 3.4  Labels you can't trust: the heteroscedastic softmax  [cloud mask over snow]
                              ├── III · A Gaussian at the bottom (5): how sharp is the minimum?
L2    noun phrase             │   └── 4  Laplace for a network
L3  ○ noun         setup      │       ├── ★ 4.1  Gauss–Newton, not the Hessian: the curvature of a network  [river flow]
L3  ○ noun phrase  algorithm  │       ├── ★ 4.2  Only the last layer: last-layer Laplace, its prior chosen by the evidence  [river flow]
L3  ○ verb         model      │       ├── ★ 4.3  Predict by linearising: the linearised Laplace predictive  [river flow]
L3  ○ noun                    │       ├──   4.4  The whole network, cheaply: diagonal and Kronecker-factored curvature  ⚒  [ocean colour]
L3  ○ noun phrase             │       └──   4.5  When the minimum isn't a bowl: what Laplace misses  [river flow]
                              ├── IV · Fit a distribution (6): what if you train the uncertainty too?
L2    noun phrase             │   └── 5  Variational networks
L3  ○ noun phrase  model      │       ├── ★ 5.1  Bayes by backprop: mean-field weights and the ELBO  [river flow]
L3  ○ adverb       model      │       ├──   5.2  Quieter gradients: Flipout and the local reparameterisation  [river flow]
L3  ○ adverb       model      │       ├──   5.3  No sampling at all: deterministic VI that carries moments  [river flow]
L3  ○ noun phrase  model      │       ├──   5.4  Weights that learn to drop out: variational dropout  [ocean colour]
L3  ○ adverb       strategy   │       ├── ★ 5.5  Train once, get a posterior: IVON on a network  [river flow]
L3  ○ noun phrase             │       └──   5.6  Cold posteriors and tempered ELBOs: is the prior wrong?  [river flow]
                              ├── V · Draw samples (4): what does the exact answer look like?
L2    adverb                  │   └── 6  Sampling the weights
L3  ○ adverb                  │       ├── ★ 6.1  The gold standard on a small network: NUTS, and what it costs  [river flow]
L3  ○ adverb                  │       ├──   6.2  Langevin with minibatches: SGLD and SG-HMC  ⚒  [river flow]
L3  ○ noun phrase             │       ├──   6.3  A Gaussian from the training path: SWAG  ⚒  [ocean colour]
L3  ○ adverb                  │       └──   6.4  Dropout left on: MC dropout, and what it isn't  [cloud mask over snow]
                              ├── VI · Many networks (4): what if you train several?
L2    noun phrase             │   └── 7  Ensembles
L3  ◐ noun phrase  algorithm  │       ├── ★ 7.1  Five seeds, one spread: deep ensembles  [ocean colour]
L3  ◐ noun phrase  algorithm  │       ├──   7.2  Ensembles of posteriors: a VI fit per member  [river flow]
L3  ○ noun phrase  model      │       ├──   7.3  Cheap members: BatchEnsemble with rank-1 weights  [cloud mask over snow]
L3  ○ mixed                   │       └── ★ 7.4  One problem, five methods: Laplace, VI, samples, dropout and ensembles  [ocean colour]
                              ├── VII · Far from the data (4): does the network know it has never been here?
L2    adjective               │   └── 8  Distance-aware networks
L3  ○ adjective    structure  │       ├── ★ 8.1  Why a network forgets distance, and how spectral normalisation keeps it  [cloud mask over snow]
L3  ○ noun         model      │       ├── ★ 8.2  SNGP: a random-feature GP on top  [cloud mask over snow]
L3  ○ noun         model      │       ├──   8.3  An inducing-point GP on top: DUE  [cloud mask over snow]
L3  ◐ noun         structure  │       └──   8.4  A network that is a GP: random features, deep random features, infinite width  [river flow]
                              ├── VIII · Use the doubt (5): what will you do with it?
L2    verb                    │   └── 9  Calibrate, alarm, ask
L3  ○ verb         primitive  │       ├── ★ 9.1  Does 90% mean 90%? Reliability and coverage  [cloud mask over snow]
L3  ○ verb                    │       ├──   9.2  Fix it afterwards: temperature scaling and conformal intervals  ⚒  [wave height]
L3  ○ verb                    │       ├── ★ 9.3  A new region: entropy, mutual information and distance as alarms  [cloud mask, a new mountain range]
L3  ○ verb                    │       ├──   9.4  Where to measure next: active learning with BALD  [river gauges]
L3  ○ verb                    │       └──   9.5  Say "I don't know": selective prediction  [cloud mask over snow]
                              ├── IX · Fields (4): what if the output is a map?
L2    noun                    │   └── 10 Bayesian neural fields
L3  ◐ noun         model      │       ├── ★ 10.1 A field you can call, with error bars: a Bayesian SIREN  [sea surface temperature]
L3  ◐ noun         model      │       ├── ★ 10.2 Features, seasons, and an ensemble of fits: the Bayesian neural field  [air quality stations]
L3  ◐ noun         model      │       ├──   10.3 One network, many days: Bayesian conditioners and hypernetworks  [sea surface temperature]
L3  ○ noun                    │       └──   10.4 Seen through an instrument: a field fitted to footprints  ⚒  [satellite columns]
                              └── X · Put it to work (3): does it hold up on a real problem?
L1    sentence                    └── 11 Capstones
L1  ○ sentence     algorithm          ├──   11.1 A closure that knows when it's guessing: a learned eddy closure in a QG ocean  [QG]
L1  ○ sentence     model              ├──   11.2 The ocean's CO₂ uptake from ship tracks, with honest error bars  [surface-ocean CO₂]
L1  ○ sentence     algorithm          └──   11.3 An emulator of radiative transfer, and when to call the real model  [radiative transfer]
```

(bnn-systems)=
## The systems

Every example is something people really do predict with a network. Each one is small enough to run in a notebook, on a toy version or a subsample.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Ocean colour | chlorophyll from the colour of the sea, from clear open ocean to green coastal water | noise that changes with the water, and water the network never saw |
| River flow | a river's daily flow from the rain upstream | a small regression on which exact answers are affordable |
| Wave height | significant wave height from the wind | noise that grows with the wind, heavy tails, and crossing seas |
| Cloud mask over snow | pixels of clear ground, cloud and snow that look alike | labels that disagree, and a mountain range the classifier never saw |
| River gauges | where to put the next gauge | choosing a measurement by how much it would teach |
| Sea surface temperature | a satellite map with gaps from clouds | a field you can call anywhere, with error bars between the samples |
| Air quality stations | daily particulate matter at scattered stations | seasons, trends and space in one network |
| Satellite columns | a gas column seen through a footprint | a field observed through an instrument |
| QG ocean | eddies in a two-layer ocean | a learned closure inside a running model |
| Surface-ocean CO₂ | the partial pressure of CO₂ measured along ship tracks | sparse samples, a global map, and a flux with error bars |
| Radiative transfer | the transmittance of a gas column | an emulator that has to say when to call the real model |

(bnn-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector and a bold capital is a matrix; $P$ counts the weights of a network and $N$ the data.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $\vect{x}$, $y$ | $(D_x,)$, a number | an input and its target |
| $\mathcal{D}$, $N$ | a set, a number | the training data $\{(\vect{x}_n, y_n)\}$ and how many pairs it holds |
| $\gvect{\theta}$, $P$ | $(P,)$, a number | all the weights and biases of a network, flattened, and how many there are |
| $f_{\gvect{\theta}}(\vect{x})$ | a number, or $(K,)$ | the network's output: a mean, or $K$ logits |
| $\sigma^2(\vect{x})$ | a number | the noise variance a head predicts: doubt in the data |
| $p(\gvect{\theta})$, $p(\gvect{\theta} \mid \mathcal{D})$ | densities | the prior over the weights, and the posterior after the data |
| $q(\gvect{\theta})$ | a density | an approximation to the posterior |
| $\hat{\gvect{\theta}}$ | $(P,)$ | the MAP weights: the minimum of the training loss with the prior |
| $M$, $\gvect{\theta}_m$ | a number, $(P,)$ | how many ensemble members or samples, and member $m$ |
| $\gvect{\phi}(\vect{x})$ | $(D_\phi,)$ | the features the last layer reads |
| $\mat{J}$ | $(N, P)$ | the Jacobian of the outputs with respect to the weights, at $\hat{\gvect{\theta}}$ |
| $\gmat{\Lambda}$, $\gmat{\Sigma}$ | $(P, P)$ | a precision over the weights and its inverse, a covariance |
| $\vect{p}$ | $(K,)$ | class probabilities |
| $\alpha$ | a number | the share of points an interval is allowed to miss, such as 0.1 for 90% |

$\mathbb{E}$ and $\mathrm{Var}$ are the mean and variance, $\mathcal{N}(\gvect{\mu}, \gmat{\Sigma})$ is a Gaussian, $\odot$ multiplies entry by entry, and $\otimes$ is the Kronecker product.

(bnn-course)=
## The series

**What it is.** Part I separates the two kinds of doubt and turns weight decay into a prior. Part II handles the doubt in the data, with heads that predict their own spread. Parts III to VI handle the doubt in the weights four ways: a Gaussian at the minimum, a fitted distribution, samples, and many networks. Part VII asks whether the network knows it is far from anything it has seen, Part VIII uses the doubt to calibrate, raise alarms and choose what to measure, Part IX puts it on fields, and Part X on three larger problems.

**The essence.** A trained network is one answer out of many that fit the data; uncertainty is how much those answers disagree, plus how noisy the data are, and every method here is a cheaper way to see that disagreement.

**Objectives.** By the end of the series you can:

- tell noise in the data from doubt in the weights, and score a prediction that comes with a spread;
- put a prior on a network's weights and say what it believes about the function;
- add error bars to a network you already trained, with Laplace or an ensemble;
- train a network whose uncertainty is part of the fit, with VI, IVON or sampling;
- detect inputs far from the training data, and check that 90% means 90%;
- use the uncertainty to decide: where to measure, when to abstain, when to call the real model.

(bnn-part-1)=
## Part I · One network, many answers

*What doesn't a network know?*

**What it is.** The first chapter trains a network that predicts chlorophyll from the colour of the sea, shows it confident and wrong in water it never saw, and splits its doubt into two kinds: noise in the data and doubt in the weights. It also fixes how a prediction with a spread is scored. The second chapter turns the regulariser you already use into a prior, looks at the functions that prior believes in before any data, and tries priors that switch weights off or speak about the function instead.

**The essence.** A trained network is one draw from many that fit equally well, and its prior decides which ones those are.

**Objectives.** By the end of the part you can:

- write the predictive distribution of a network and split its variance in two;
- score a prediction with a spread by its likelihood, its CRPS and its coverage;
- read weight decay as a prior, and pick a prior scale that survives a wider network.

(bnn-ch1)=
### 1 · Two kinds of doubt

**Level 1 · sentence.** The whole method on one small problem: fit, predict with a spread, and score it.

**ELI5.** A doctor guessing your age from a photo can be unsure for two reasons. The photo may be blurry, and no amount of training fixes that. Or you may look like nobody the doctor has met before, and more experience would help. A network has the same two reasons, and it is worth knowing which one you are facing.

**What it is.** The first notebook fits a small network to chlorophyll against a band ratio over open-ocean water, then asks it about coastal water it never saw. The second fits the same problem with a head that predicts its own noise and with several networks at once, and splits the predictive variance into the noise the head predicts and the disagreement between networks. The third scores all of them with the log likelihood, the CRPS, the coverage of an interval and a reliability curve.

**The essence.** The spread of a prediction is the noise you expect plus the disagreement between networks that fit equally well; only the second one shrinks with more data.

**Objectives.** By the end of the chapter you can:

- write the predictive distribution as an average over weights;
- split the predictive variance into aleatoric and epistemic parts;
- score a probabilistic prediction with a proper score and with coverage.

**Symbols.** $\mu(\vect{x})$ is the predicted mean. $F$ is a predictive distribution function and $Y, Y'$ are two independent draws from it.

**Key equations**

- The predictive: $p(y \mid \vect{x}, \mathcal{D}) = \int p(y \mid \vect{x}, \gvect{\theta}) p(\gvect{\theta} \mid \mathcal{D}) \mathrm{d}\gvect{\theta}$
- Two kinds of doubt: $\mathrm{Var}[y \mid \vect{x}] = \mathbb{E}_{\gvect{\theta}}[\sigma^2_{\gvect{\theta}}(\vect{x})] + \mathrm{Var}_{\gvect{\theta}}[f_{\gvect{\theta}}(\vect{x})]$
- The CRPS: $\mathrm{CRPS}(F, y) = \mathbb{E}|Y - y| - \frac{1}{2} \mathbb{E}|Y - Y'|$, lower is better
- Coverage: the share of test points with $y$ inside the interval, which should be $1 - \alpha$

**Under the hood.** [`GaussianRegressionHead`](xref:api#pyrox_nn.GaussianRegressionHead) predicts a mean and a log-scale, `pyrox.inference.ensemble_map` trains several networks at once, and diagnostix scores them with `crps_gaussian`, `crps`, `coverage` and `reliability` (`diagnostix.skill`).

**Read more.** pyrox: [ensemble primitives](../notebooks/ensemble_primitives_tutorial.ipynb). diagnostix: the [skill scores](https://jejjohnson.github.io/diagnostix/).

**Where it breaks.** Train a chlorophyll network with a noise head on band ratios from one range of waters, then ask it about more turbid water. Its 90% intervals cover 89% of the truth inside the training range, but 7% in the turbid water, where its mean is off by 0.73 in $\log_{10}$ (more than a factor of five) while it reports a spread of 0.11. A noise head learns how noisy the data were, not how far you are from them.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | Sure and wrong: a chlorophyll network inside and outside its training waters | verb | — | ocean colour | the predictive distribution, extrapolation | new |
| 1.2 ★ | Noise in the data, doubt in the weights | noun | `ensemble_map` (algorithm) | ocean colour | aleatoric and epistemic variance, the law of total variance | new |
| 1.3 | How to score a guess with a spread | verb | `crps_gaussian` (primitive) | ocean colour | log likelihood, CRPS, coverage, reliability | new |

(bnn-ch2)=
### 2 · From a fit to a belief

**Level 2 · noun.** The prior on the weights, which is what every later chapter conditions.

**ELI5.** When you train a network you usually add a small penalty that keeps the weights small. That penalty is a belief: before seeing any river, you believed small weights were more likely. Once you see it that way you can ask what the belief means, by drawing networks from it and looking at the curves they make. Some beliefs make wild curves and some make flat ones, and the width of the network changes which.

**What it is.** The first notebook shows that weight decay is a Gaussian prior and L1 a Laplace prior, and that the MAP fit is the trained network. The second draws networks from the prior and plots the river flows they predict before any data, at several widths. The third uses a horseshoe prior that switches off inputs that don't matter. The fourth puts the prior on the function instead, by asking for high uncertainty on inputs made by perturbing the data.

**The essence.** A prior on weights is a prior on functions, and you only know which one by drawing from it.

**Objectives.** By the end of the chapter you can:

- write a regulariser as a prior, and back;
- draw from a network's prior and choose a scale that doesn't grow with width;
- use a shrinkage prior to find the inputs that matter;
- say what a noise-contrastive prior adds.

**Symbols.** $s^2$ is the prior variance of a weight, $\lambda$ the weight-decay strength, $H$ the width of a hidden layer, and $\tau$, $\lambda_j$ the global and local scales of a horseshoe.

**Key equations**

- MAP: $\hat{\gvect{\theta}} = \arg\max_{\gvect{\theta}} \log p(\mathcal{D} \mid \gvect{\theta}) + \log p(\gvect{\theta})$
- Weight decay is a Gaussian prior: $\lambda \Vert \gvect{\theta} \Vert^2 = -\log \mathcal{N}(\gvect{\theta}; \vect{0}, s^2 \mat{I}) + c$ with $s^2 = 1 / (2 \lambda)$
- A scale that survives width: $s^2 = 1 / H$ for the weights that read a layer of $H$ units
- The horseshoe: $\theta_j \sim \mathcal{N}(0, \tau^2 \lambda_j^2)$ with $\lambda_j \sim \mathrm{C}^+(0, 1)$

**Under the hood.** [`DenseReparameterization`](xref:api#pyrox_nn.DenseReparameterization) puts a Gaussian prior on a dense layer, [`DenseVariational`](xref:api#pyrox_nn.DenseVariational) takes any prior you build, [`DenseHierarchical`](xref:api#pyrox_nn.DenseHierarchical) is the horseshoe, and [`DenseNCP`](xref:api#pyrox_nn.DenseNCP) with [`NCPNormalOutput`](xref:api#pyrox_nn.NCPNormalOutput) is the noise-contrastive prior. NumPyro's `Predictive` draws from the prior.

**Read more.** pyrox: [three ways to write a model](../notebooks/regression_masterclass_treeat.ipynb).

**Where it breaks.** Put a standard normal prior on every weight of a one-layer network and draw 2,000 networks. The spread of the predicted flow at one value of rain is 2.5 at width 10, 7.1 at width 100 and 22 at width 1,000, growing like the square root of the width; scaling each weight's variance by one over its fan-in keeps it at 1.2 at every width. The same harmless-looking prior says something different at every size of network.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Weight decay is a prior | noun | — | river flow | MAP, L2 and Gaussian, L1 and Laplace | rework, [three ways to write a model](../notebooks/regression_masterclass_treeat.ipynb) |
| 2.2 ★ | Before any data: draw networks from the prior | verb | `DenseReparameterization` (model) | river flow | prior predictive, the scale $1/H$ | new |
| 2.3 | Priors that switch weights off | noun | `DenseHierarchical` (model) | river flow | the horseshoe, shrinkage, relevant inputs | new |
| 2.4 | A prior on the function, not the weights | noun | `DenseNCP` (model) | river flow | noise-contrastive priors | new |

(bnn-part-2)=
## Part II · Noise you can't remove

*What if the data themselves are noisy?*

**What it is.** One chapter on heads: the last layer of a network made to predict a whole distribution rather than a number. It starts with a Gaussian whose variance changes with the input, moves to heavy tails and quantiles, then to several answers at once, and ends with class labels that annotators disagree on.

**The essence.** The noise belongs in the likelihood, so give the network a likelihood it can shape.

**Objectives.** By the end of the part you can:

- train a head that predicts its own noise, and stop it from cheating;
- choose between a Gaussian, a Student-t, a quantile and a mixture head;
- give a classifier a noise model for labels it can't trust.

(bnn-ch3)=
### 3 · Heads that predict their own spread

**Level 2 · noun.** The likelihood, which is where the noise in the data belongs.

**ELI5.** On a calm day a buoy's wave height is easy to guess from the wind; in a storm the same wind can bring very different seas. A network that gives one number for both is wrong in two ways: it is too sure in the storm and not sure enough in the calm. Let it say how spread out its guess is, and it can be right about both. But it can also learn to say "very spread" wherever it hasn't learned the answer yet, which is a way of giving up.

**What it is.** The first notebook trains a mean and a log-scale for wave height from wind speed by the Gaussian negative log likelihood, shows how the variance can swallow the error the mean hasn't fixed, and fixes it with β-NLL. The second swaps in a Student-t for the rare huge waves and a pinball loss for quantiles. The third fits a mixture-density head where wind sea and swell cross. The fourth gives a cloud classifier a noise model on its logits, for pixels where cloud and snow can't be told apart.

**The essence.** A head shapes the likelihood, and whatever it can explain as noise it will stop trying to fit.

**Objectives.** By the end of the chapter you can:

- train a heteroscedastic Gaussian head and diagnose a variance that hides a bad mean;
- fit heavy-tailed, quantile and mixture heads;
- model label noise in a classifier with noisy logits.

**Symbols.** $\mu(\vect{x})$ and $\sigma(\vect{x})$ are the head's mean and scale, $\beta \in [0, 1]$ the weight of the variance in β-NLL, $\nu$ the degrees of freedom of a Student-t, $\tau$ a quantile level, $\pi_k$, $\mu_k$, $\sigma_k$ the weights, means and scales of $C$ mixture components, $\vect{u}(\vect{x})$ the $K$ logits, and $\gmat{\Sigma}(\vect{x}) = \mat{V}\mat{V}^\top + \mathrm{diag}(\vect{d})$ their noise covariance with a low-rank factor $\mat{V}$.

**Key equations**

- The heteroscedastic loss: $\ell = \frac{(y - \mu(\vect{x}))^2}{2 \sigma^2(\vect{x})} + \log \sigma(\vect{x})$
- β-NLL: multiply each term by $\mathrm{sg}[\sigma^{2 \beta}(\vect{x})]$, where $\mathrm{sg}$ stops the gradient, so a large variance can't silence the mean
- The pinball loss: $\rho_\tau(r) = r (\tau - \mathbf{1}[r < 0])$ for the residual $r = y - \mu_\tau(\vect{x})$
- A mixture head: $p(y \mid \vect{x}) = \sum_{k=1}^{C} \pi_k(\vect{x}) \mathcal{N}(y; \mu_k(\vect{x}), \sigma_k^2(\vect{x}))$
- Noisy logits: $\vect{p} = \mathbb{E}_{\gvect{\epsilon}}[\mathrm{softmax}(\vect{u}(\vect{x}) + \gvect{\epsilon})]$ with $\gvect{\epsilon} \sim \mathcal{N}(\vect{0}, \gmat{\Sigma}(\vect{x}))$

**Under the hood.** [`GaussianRegressionHead`](xref:api#pyrox_nn.GaussianRegressionHead) is the Bayesian mean-and-scale head, [`MCSoftmaxDenseFA`](xref:api#pyrox_nn.MCSoftmaxDenseFA) and [`MCSigmoidDenseFA`](xref:api#pyrox_nn.MCSigmoidDenseFA) are the noisy-logit classifiers, and geonnax gives the deterministic cores, among them `HeteroscedasticHead` and `MixtureOfGaussiansDenseHead` (`geonnax.uncertainty`). The Student-t is NumPyro's.

**Read more.** geonnax: the [uncertainty cores](https://jejjohnson.github.io/geonnax/).

**Where it breaks.** Give wave height a ripple above 12 m/s that the network hasn't learned yet, with a true noise of 0.05 m. After 3,000 steps the Gaussian-likelihood head reports a noise of 0.34 m there, seven times too much, because it explains the ripple it missed as noise; after 15,000 steps it still reports twice the true noise, and its mean is worse than plain least squares (an error of 0.031 m against 0.018 m). Weighting each term by the predicted variance (β-NLL with $\beta = 0.5$) fixes both: 0.048 m of noise and 0.019 m of error.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | A network that predicts its noise, and how it cheats | noun | `GaussianRegressionHead` (model) | wave height | heteroscedastic Gaussian, the variance that hides a bad mean | new |
| 3.2 | Heavy tails and quantiles | noun | — | wave height | Student-t, pinball loss, quantile crossing | new |
| 3.3 | More than one answer: mixture-density heads | noun | `MixtureOfGaussiansDenseHead` (model) | wave height in crossing seas | mixtures, multimodal predictions | new |
| 3.4 ★ | Labels you can't trust: the heteroscedastic softmax | noun | `MCSoftmaxDenseFA` (model) | cloud mask over snow | noisy logits, a low-rank noise covariance | new |

(bnn-part-3)=
## Part III · A Gaussian at the bottom

*How sharp is the minimum?*

**What it is.** One chapter that adds error bars to a network after it is trained. A sharp minimum means the data pinned the weights down, a flat one means they didn't, and the curvature at the minimum says which. It uses Gauss–Newton curvature, starts with the last layer alone, predicts through a linearised network, scales to the whole network, and ends where the Gaussian is the wrong shape.

**The essence.** Curvature at the minimum is certainty, and you can measure it after training without changing how you trained.

**Objectives.** By the end of the part you can:

- add a Laplace posterior to a trained network;
- choose its prior precision from the evidence;
- predict with the linearised network, and say when the Gaussian is wrong.

(bnn-ch4)=
### 4 · Laplace for a network

**Level 2 · noun phrase.** An approximate posterior: a Gaussian placed at the minimum after training.

**ELI5.** You've found the lowest point of a valley. If the valley is a narrow gorge, you know exactly where the bottom is; if it's a wide meadow, the bottom could be anywhere nearby. Measuring how steep the sides are tells you which, and you can do it after you've arrived. For a network the valley has millions of directions, so the trick is to measure it cheaply.

**What it is.** The first notebook computes the Gauss–Newton curvature of a small river-flow network and compares it with the Hessian. The second keeps the trained network and puts a Gaussian on its last layer only, with the prior precision chosen by the evidence. The third predicts by linearising the network around its trained weights, and compares that with pushing weight samples through the network. The fourth approximates the curvature of the whole network by its diagonal and by Kronecker factors, layer by layer. The fifth finds a minimum that is not a bowl and shows what the Gaussian misses.

**The essence.** Fit as usual, then read the curvature at the minimum as a precision, and predict with the network you linearised to get it.

**Objectives.** By the end of the chapter you can:

- compute a Gauss–Newton precision and why it beats the Hessian;
- fit last-layer Laplace and tune its prior by the evidence;
- predict with the linearised network;
- say when diagonal or Kronecker curvature is good enough.

**Symbols.** $\mat{R}$ is the noise covariance of the data, $\gmat{\Lambda}_0$ the prior precision, $\vect{j}(\vect{x})$ the Jacobian of the output at $\vect{x}$ with respect to the weights, and $\mat{A}_\ell$, $\mat{G}_\ell$ the input and output-gradient factors of layer $\ell$.

**Key equations**

- Laplace: $q(\gvect{\theta}) = \mathcal{N}(\hat{\gvect{\theta}}, \gmat{\Lambda}^{-1})$ with the Gauss–Newton precision $\gmat{\Lambda} = \mat{J}^\top \mat{R}^{-1} \mat{J} + \gmat{\Lambda}_0$
- The linearised predictive: $f(\vect{x}) \sim \mathcal{N}(f_{\hat{\gvect{\theta}}}(\vect{x}), \vect{j}(\vect{x})^\top \gmat{\Lambda}^{-1} \vect{j}(\vect{x}))$
- The evidence: $\log p(\mathcal{D}) \approx \log p(\mathcal{D} \mid \hat{\gvect{\theta}}) + \log p(\hat{\gvect{\theta}}) - \frac{1}{2} \log \det (\gmat{\Lambda} / 2 \pi)$
- Kronecker factors: $\gmat{\Lambda}_\ell \approx \mat{A}_\ell \otimes \mat{G}_\ell$ for the weights of layer $\ell$

**Under the hood.** [`last_layer_laplace`](xref:api#pyrox_nn.last_layer_laplace) fits a [`LastLayerLaplace`](xref:api#pyrox_nn.LastLayerLaplace) posterior over the parameter group a filter selects (the last layer, or every weight), and its `predict` is the linearised predictive. It builds on argminax, which holds the Gaussian at a minimum (`Laplace`, `gauss_newton` and `marginal_variance` in `argminax.curvature`) and the evidence search over the prior precision (`argminax.diagnose`). Drawing whole networks from the posterior, for the comparison in 4.3, needs a public sampler ([pyrox#649](https://github.com/jejjohnson/pyrox/issues/649)), and the Kronecker factors are not in the stack yet.

**Read more.** argminax: [the Laplace approximation](https://jejjohnson.github.io/argminax/tutorials/#opt-ch7), on a methane column. pyrox: [Laplace for a GP](#gp-laplace), on counts of seabirds.

**Where it breaks.** Fit a 97-weight network to 40 days of rain and flow, put a Laplace Gaussian on every weight, and predict two ways. Pushing weight samples through the network gives 90% intervals 7.9 wide around a mean that is off by 1.1, because the average of the sampled networks no longer fits the data. Linearising the network around its fit gives intervals 0.53 wide that cover 89%, with a test NLL of −0.41 against 1.90: the Gaussian is fine, and reading it through the nonlinear network is what breaks.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | Gauss–Newton, not the Hessian | noun | `gauss_newton` (setup) | river flow | the curvature of a network, $\mat{J}^\top \mat{R}^{-1} \mat{J}$ | new |
| 4.2 ★ | Only the last layer | noun phrase | `last_layer_laplace` (algorithm) | river flow | last-layer Laplace, the evidence, the prior precision | new |
| 4.3 ★ | Predict by linearising | verb | `LastLayerLaplace` (model) | river flow | the linearised predictive, samples pushed through the network | new |
| 4.4 | The whole network, cheaply ⚒ | noun | — | ocean colour | diagonal and Kronecker-factored curvature | new ⚒ |
| 4.5 | When the minimum isn't a bowl | noun phrase | — | river flow | skewed posteriors, what a Gaussian misses | new |

(bnn-part-4)=
## Part IV · Fit a distribution

*What if you train the uncertainty too?*

**What it is.** One chapter on variational inference for networks: instead of one weight per connection, train a mean and a spread, and reward the network for fitting the data while staying close to the prior. It starts with mean-field Gaussians, makes the gradients quieter, removes the sampling, lets the network learn which weights to drop, trains the posterior with an optimiser, and asks why people temper the result.

**The essence.** Train a distribution over weights instead of one weight, and pay for its width with a KL term.

**Objectives.** By the end of the part you can:

- train a mean-field Bayesian network with the ELBO;
- choose between reparameterisation, Flipout and deterministic moments;
- train with IVON and read its posterior;
- say what a cold posterior means and when to use one.

(bnn-ch5)=
### 5 · Variational networks

**Level 2 · noun phrase.** An approximate posterior: a distribution over weights that is trained.

**ELI5.** Instead of one setting for each knob, give each knob a favourite setting and a wobble. Train both: the favourite setting so that the predictions fit, the wobble so that it stays as large as the data allow. When you predict, wobble every knob and see how much the answer moves. The catch is that a wobble for each knob, on its own, misses how the knobs depend on each other.

**What it is.** The first notebook trains a mean-field Gaussian over the weights of a river-flow network by Bayes by backprop. The second lowers the variance of the gradient with Flipout and the local reparameterisation. The third propagates means and variances through the layers so that nothing is sampled. The fourth lets each weight learn its own dropout rate, and prunes the network on ocean colour. The fifth trains with IVON, an optimiser that returns a Gaussian posterior for about the cost of Adam. The sixth tempers the posterior and asks whether the prior was the problem.

**The essence.** The ELBO trades fit against distance from the prior, and the family you pick decides what the posterior can't express.

**Objectives.** By the end of the chapter you can:

- write and optimise the ELBO for a network;
- lower the variance of its gradient, or remove the sampling;
- train with IVON and draw from its posterior;
- temper a posterior and explain the cold-posterior effect.

**Symbols.** $\gvect{\mu}$ and $\vect{s}$ are the means and standard deviations of a mean-field $q$, $\gvect{\epsilon} \sim \mathcal{N}(\vect{0}, \mat{I})$ a standard draw, $\beta$ the weight of the KL term, and $T$ a temperature.

**Key equations**

- The ELBO: $\mathcal{L}(q) = \mathbb{E}_{q}[\log p(\mathcal{D} \mid \gvect{\theta})] - \beta \mathrm{KL}(q(\gvect{\theta}) \Vert p(\gvect{\theta}))$, with $\beta = 1$ for the true posterior
- Mean field: $q(\gvect{\theta}) = \mathcal{N}(\gvect{\mu}, \mathrm{diag}(\vect{s}^2))$, drawn as $\gvect{\theta} = \gvect{\mu} + \vect{s} \odot \gvect{\epsilon}$
- The local reparameterisation: draw the pre-activation $\vect{a} = \mat{W}^\top \vect{h}$ directly, $a_j \sim \mathcal{N}(\sum_i \mu_{ij} h_i, \sum_i s_{ij}^2 h_i^2)$
- A tempered posterior: $p_T(\gvect{\theta} \mid \mathcal{D}) \propto (p(\mathcal{D} \mid \gvect{\theta}) p(\gvect{\theta}))^{1/T}$, cold for $T < 1$

**Under the hood.** [`DenseReparameterization`](xref:api#pyrox_nn.DenseReparameterization), [`DenseFlipout`](xref:api#pyrox_nn.DenseFlipout), [`DenseDVI`](xref:api#pyrox_nn.DenseDVI) and [`DenseVariationalDropout`](xref:api#pyrox_nn.DenseVariationalDropout) are the layers, in two patterns. `DenseReparameterization` and `DenseFlipout` register prior sites only, so a NumPyro autoguide (`AutoNormal` for mean field) holds the posterior and SVI optimises the ELBO. `DenseDVI` and `DenseVariationalDropout` hold their posterior parameters themselves (`pyrox_param` sites) and add their own KL term as a factor, so SVI optimises them directly, with an empty guide when nothing else is latent. IVON is `argminax.blr.ivon`, an optax transformation; its error bars depend on the batch size until [argminax#133](https://github.com/jejjohnson/argminax/issues/133) is fixed.

**Read more.** argminax: [the Bayesian learning rule](https://jejjohnson.github.io/argminax/tutorials/#opt-ch14).

**Where it breaks.** Fit a 1→20→1 network to river flows from two seasons with a gap between them, by mean-field VI and by NUTS. NUTS gives a spread 4.3 times larger in the gap than at the data; mean-field VI gives 1.3 times, because it is 3.5 times too wide where the data are (0.125 against 0.036). Its spread in the gap is about right, but it hardly says where the data were.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | Bayes by backprop | noun phrase | `DenseReparameterization` (model) | river flow | the ELBO, mean field, reparameterisation | new |
| 5.2 | Quieter gradients | adverb | `DenseFlipout` (model) | river flow | Flipout, the local reparameterisation | new |
| 5.3 | No sampling at all | adverb | `DenseDVI` (model) | river flow | deterministic VI, moment propagation | new |
| 5.4 | Weights that learn to drop out | noun phrase | `DenseVariationalDropout` (model) | ocean colour | variational dropout, pruning | new |
| 5.5 ★ | Train once, get a posterior: IVON on a network | adverb | `ivon` (strategy) | river flow | the Bayesian learning rule, IVON | new |
| 5.6 | Cold posteriors and tempered ELBOs | noun phrase | — | river flow | temperature, $\beta$, misspecified priors | new |

(bnn-part-5)=
## Part V · Draw samples

*What does the exact answer look like?*

**What it is.** One chapter on sampling the weights. On a network small enough, NUTS gives the reference every other method in the series is compared with. Then come the ways to sample with minibatches, a Gaussian read off the path of training, and dropout left on at test time, each cheaper and each further from the reference.

**The essence.** Sampling is the exact answer in the limit, and the question is how far from the limit you can afford to stop.

**Objectives.** By the end of the part you can:

- run NUTS on a small network and check that it mixed;
- sample with minibatches by Langevin dynamics;
- read SWAG and MC dropout as cheap approximations, and say what they leave out.

(bnn-ch6)=
### 6 · Sampling the weights

**Level 2 · adverb.** How the posterior is reached: by drawing samples from it.

**ELI5.** Instead of describing the valley with a formula, send a walker who wanders around it, spending more time in the low places. After a long walk, where the walker went is the answer. The walk is slow for a big network, so people use walkers who take shortcuts, or who just remember where training went.

**What it is.** The first notebook samples a small river-flow network with NUTS, measures the cost, and checks the chains in weight space and in function space. The second uses stochastic-gradient Langevin and Hamiltonian dynamics, which take minibatches. The third fits SWAG, a Gaussian from the weights visited late in training. The fourth leaves dropout on at test time on the cloud classifier, and compares it with the others.

**The essence.** The posterior over weights has many equivalent modes, so judge a sampler by the functions it produces, not by the weights.

**Objectives.** By the end of the chapter you can:

- run and diagnose NUTS on a network;
- sample with minibatches;
- build SWAG and MC-dropout predictions, and say how they differ from a posterior.

**Symbols.** $\eta_t$ is a step size, $\gvect{\xi}_t \sim \mathcal{N}(\vect{0}, \mat{I})$ injected noise, $\tilde{\nabla}$ a minibatch gradient, $\bar{\gvect{\theta}}$ and $\vect{s}^2$ the mean and variance of the last $L$ training iterates, $\mat{D}$ (shape $(P, L)$) their deviations from the mean, $\vect{z}$ a dropout mask kept with probability $1 - r$, and $\hat{R}$ the split R-hat.

**Key equations**

- SGLD: $\gvect{\theta}_{t+1} = \gvect{\theta}_t + \frac{\eta_t}{2} \tilde{\nabla} \log p(\gvect{\theta}_t \mid \mathcal{D}) + \sqrt{\eta_t} \gvect{\xi}_t$
- SWAG: $q(\gvect{\theta}) = \mathcal{N}(\bar{\gvect{\theta}}, \frac{1}{2} \mathrm{diag}(\vect{s}^2) + \frac{1}{2 (L - 1)} \mat{D} \mat{D}^\top)$ from the last $L$ iterates
- MC dropout: $\vect{h} = \vect{z} \odot \vect{a}$ with $z_i \sim \mathrm{Bernoulli}(1 - r)$, kept on at test time
- Mixing: $\hat{R} \to 1$ when the chains agree, checked on $f_{\gvect{\theta}}(\vect{x})$ as well as on $\gvect{\theta}$

**Under the hood.** NumPyro's NUTS samples a model built from pyrox-nn layers, and its diagnostics give the split R-hat. Dropout is `equinox.nn.Dropout` with `inference=False`. Stochastic-gradient samplers and SWAG are not in the stack yet.

**Read more.** pyrox: [three ways to write a model](../notebooks/regression_masterclass_pyrox_sample.ipynb), which fit by NUTS.

**Where it breaks.** Run four chains of NUTS on a 31-weight network for a river's flow (300 warm-up and 300 samples each, no divergences). The worst weight has a split R-hat of 1.27, far above the usual 1.01, while the function on a grid has 1.003. Hidden units can be swapped and their signs flipped without changing the network, so judge convergence on predictions, not on weights.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | The gold standard on a small network | adverb | — | river flow | NUTS, R-hat in weights and functions, cost | new |
| 6.2 | Langevin with minibatches ⚒ | adverb | — | river flow | SGLD, SG-HMC, step-size schedules | new ⚒ |
| 6.3 | A Gaussian from the training path ⚒ | noun phrase | — | ocean colour | SWAG, low rank plus diagonal | new ⚒ |
| 6.4 | Dropout left on | adverb | — | cloud mask over snow | MC dropout, what it approximates | new |

(bnn-part-6)=
## Part VI · Many networks

*What if you train several?*

**What it is.** One chapter on ensembles: train the same network several times from different starts and read their disagreement. It covers plain deep ensembles, ensembles whose members are themselves posteriors, members that share most of their weights, and a comparison of every method in the series on one problem.

**The essence.** Different starts land in different minima, and the spread between minima is the doubt that one minimum can't show.

**Objectives.** By the end of the part you can:

- train a deep ensemble and read its mean and spread;
- combine ensembles with VI, and make members cheap with rank-1 weights;
- compare Laplace, VI, sampling, dropout and ensembles on one problem by the same scores.

(bnn-ch7)=
### 7 · Ensembles

**Level 2 · noun phrase.** A stand-in for the posterior: several networks, and the spread between them.

**ELI5.** Ask five people who learned the same subject from the same book, but in a different order, to answer a hard question. Where they agree you can trust them; where they disagree, nobody really knows. Training five networks from five starting points does the same thing, and it is one of the most reliable tricks there is.

**What it is.** The first notebook trains five chlorophyll networks from different initial weights and compares the spread of the ensemble with the error. The second makes each member a variational posterior, so the ensemble covers several modes and the width of each. The third shares one weight matrix between members and gives each a rank-1 scaling, so an ensemble costs little more than one network. The fourth runs Laplace, VI, NUTS where it fits, MC dropout and a deep ensemble on the same ocean-colour problem and scores them all.

**The essence.** Members must disagree for the right reasons, so they need different starts, not just different noise.

**Objectives.** By the end of the chapter you can:

- train an ensemble of MAP or VI fits in one call;
- build a rank-1 ensemble and say what it gives up;
- run a fair comparison of uncertainty methods.

**Symbols.** $\mat{W}$ is a shared weight matrix, and $\vect{r}_m$, $\vect{t}_m$ the rank-1 factors of member $m$.

**Key equations**

- The ensemble predictive: $p(y \mid \vect{x}) = \frac{1}{M} \sum_{m=1}^{M} p(y \mid \vect{x}, \gvect{\theta}_m)$
- Its variance: $\frac{1}{M} \sum_m \sigma_m^2(\vect{x}) + \frac{1}{M} \sum_m (\mu_m(\vect{x}) - \bar{\mu}(\vect{x}))^2$
- A rank-1 member: $\mat{W}_m = \mat{W} \odot \vect{r}_m \vect{t}_m^\top$

**Under the hood.** `pyrox.inference` trains ensembles of MAP fits (`ensemble_map`, `EnsembleMAP`) and of VI fits (`ensemble_vi`, `EnsembleVI`) with `vmap` over the members. [`DenseRank1`](xref:api#pyrox_nn.DenseRank1), [`LayerNormEnsemble`](xref:api#pyrox_nn.LayerNormEnsemble) and [`MultiHeadAttentionBE`](xref:api#pyrox_nn.MultiHeadAttentionBE) are the rank-1 layers. diagnostix scores the comparison.

**Read more.** pyrox: [ensemble primitives](../notebooks/ensemble_primitives_tutorial.ipynb) and [EnsembleMAP and EnsembleVI](../notebooks/ensemble_runner_tutorial.ipynb); for GP fits, [ensembles of fits](#gp-ch13).

**Where it breaks.** Train five chlorophyll networks and ask them about waters greener than any in training. Started from five random points, the members spread by 0.058 and the 90% interval covers 82%; started from one fit and nudged, they spread by 0.002, thirty times less, and the interval covers 66%. Members only disagree if they start apart.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Five seeds, one spread: deep ensembles | noun phrase | `ensemble_map` (algorithm) | ocean colour | deep ensembles, spread against error | rework, [ensemble primitives](../notebooks/ensemble_primitives_tutorial.ipynb) |
| 7.2 | Ensembles of posteriors | noun phrase | `ensemble_vi` (algorithm) | river flow | a VI fit per member, several modes | rework, [EnsembleMAP and EnsembleVI](../notebooks/ensemble_runner_tutorial.ipynb) |
| 7.3 | Cheap members: BatchEnsemble with rank-1 weights | noun phrase | `DenseRank1` (model) | cloud mask over snow | rank-1 factors, shared weights | new |
| 7.4 ★ | One problem, five methods | mixed | — | ocean colour | a fair comparison, CRPS, coverage, cost | new |

(bnn-part-7)=
## Part VII · Far from the data

*Does the network know it has never been here?*

**What it is.** One chapter on a failure the earlier parts don't fix: a network maps a strange input to a familiar place in its features, and then every method that reads those features is confident. It shows why, keeps distances with spectral normalisation, puts a Gaussian process on top, and ends with networks that are Gaussian processes.

**The essence.** Uncertainty far from the data needs features that keep distances, and a head that grows unsure with distance.

**Objectives.** By the end of the part you can:

- show feature collapse, and prevent it with spectral normalisation;
- add an SNGP or an inducing-point GP head to a network;
- relate a network with random features, or infinitely wide, to a GP.

(bnn-ch8)=
### 8 · Distance-aware networks

**Level 2 · adjective.** A property of the network: its features keep the distances between inputs.

**ELI5.** A cloud detector trained over farmland is shown its first glacier. Inside the network, the glacier may land right next to "cloud", because nothing stopped the network from squashing very different pictures together. Then it says "cloud, 99%". Make the network keep far-apart things far apart, and put on top a layer that gets unsure when something lands far from everything it has seen.

**What it is.** The first notebook trains a cloud-versus-snow classifier and watches its confidence far from the training pixels, then adds spectral normalisation to its residual layers. The second replaces the last layer with a random-feature Gaussian process (SNGP) and its Laplace covariance. The third uses an inducing-point GP head instead (DUE). The fourth goes the other way: a network made of random features is a GP, a deep stack of them is a deep GP, and an infinitely wide network is a GP too.

**The essence.** Keep distances in the features, then let a GP turn distance into doubt.

**Objectives.** By the end of the chapter you can:

- measure a classifier's confidence away from the data;
- bound a layer's Lipschitz constant with spectral normalisation;
- train an SNGP or a DUE head and read its variance;
- write a random-feature network as a GP.

**Symbols.** $\vect{h}(\vect{x})$ is the hidden representation, $L_1$, $L_2$ the bounds of a bi-Lipschitz map, $c$ the spectral-norm bound, $\gmat{\Omega}$, $\vect{b}$ random frequencies and phases, $D$ the number of random features, $\gvect{\beta}$ the output weights, and $v(\vect{x})$ the variance of a logit.

**Key equations**

- Distances kept: $L_1 \Vert \vect{x} - \vect{x}' \Vert \le \Vert \vect{h}(\vect{x}) - \vect{h}(\vect{x}') \Vert \le L_2 \Vert \vect{x} - \vect{x}' \Vert$
- Spectral normalisation: $\mat{W} \leftarrow \mat{W} / \max(1, \Vert \mat{W} \Vert_2 / c)$
- The SNGP head: $\gvect{\phi}(\vect{x}) = \sqrt{2 / D} \cos(\gmat{\Omega} \vect{h}(\vect{x}) + \vect{b})$, logits $\gvect{\phi}(\vect{x})^\top \gvect{\beta}$, precision $\gmat{\Lambda} = \mat{I} + \sum_n \gvect{\phi}(\vect{x}_n) \gvect{\phi}(\vect{x}_n)^\top$
- Its probability: $p \approx \mathrm{sigmoid}(\mu(\vect{x}) / \sqrt{1 + \pi v(\vect{x}) / 8})$, the mean-field approximation

**Under the hood.** `geonnax.layers.SpectralNormalization` wraps a layer, [`RandomFeatureGaussianProcess`](xref:api#pyrox_nn.RandomFeatureGaussianProcess) and [`LaplaceRandomFeatureCovariance`](xref:api#pyrox_nn.LaplaceRandomFeatureCovariance) are the SNGP head, and pyrox-gp's sparse GPs with inducing features give the DUE head. [`RBFFourierFeatures`](xref:api#pyrox_nn.RBFFourierFeatures), [`ArcCosineFourierFeatures`](xref:api#pyrox_nn.ArcCosineFourierFeatures) and [`DeepVSSGP`](xref:api#pyrox_nn.DeepVSSGP) are the random-feature networks.

**Read more.** pyrox: [random features as networks](../notebooks/rff_as_neural_networks.ipynb), [fixed and learned random features](../notebooks/random_fourier_features.ipynb), [deep random features](../notebooks/deep_random_fourier_features.ipynb) and, for GPs, [the layers of a deep GP](#gp-layers). kernellib: [is a network already a kernel?](https://jejjohnson.github.io/kernellib/tutorials/#kern-ch9).

**Where it breaks.** Train a ReLU network to tell cloud from snow on two features, then ask it about pixels ten times farther out than any it saw. Its confidence rises with distance, from 0.961 at the edge of the data to 0.993. With spectral normalisation and an SNGP head the same pixels get 0.66, but almost all of that drop comes from the random-feature mean; the Laplace variance moves it by less than 0.01, so check which part of the head is doing the work.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | Why a network forgets distance | adjective | `SpectralNormalization` (structure) | cloud mask over snow | feature collapse, spectral normalisation | new |
| 8.2 ★ | SNGP: a random-feature GP on top | noun | `RandomFeatureGaussianProcess` (model) | cloud mask over snow | random features, a Laplace covariance, mean-field logits | new |
| 8.3 | An inducing-point GP on top: DUE | noun | `SparseGPPrior` (model) | cloud mask over snow | inducing points, a sparse GP head | new |
| 8.4 | A network that is a GP | noun | `RBFFourierFeatures` (structure) | river flow | random features, deep random features, infinite width | rework, [random features as networks](../notebooks/rff_as_neural_networks.ipynb), [fixed and learned random features](../notebooks/random_fourier_features.ipynb), [deep random features](../notebooks/deep_random_fourier_features.ipynb) |

(bnn-part-8)=
## Part VIII · Use the doubt

*What will you do with it?*

**What it is.** One chapter on what the uncertainty is for. It checks that the stated probabilities are honest and fixes them when they are not, raises an alarm when an input is new, chooses where to measure next, and lets a model refuse to answer.

**The essence.** Uncertainty is only worth computing if a decision changes with it, and only trustworthy if it is checked on data the model didn't see.

**Objectives.** By the end of the part you can:

- check calibration with reliability curves and coverage, and fix it after training;
- tell a new input from a hard one;
- pick the next measurement by expected information;
- trade coverage for accuracy by abstaining.

(bnn-ch9)=
### 9 · Calibrate, alarm, ask

**Level 2 · verb.** What you do with the spread: check it, raise an alarm, choose.

**ELI5.** A weather app that says "70% chance of rain" should be right about seven times out of ten when it says that. If it isn't, you can fix it after the fact, like a scale that reads two kilos heavy. Once you trust the numbers you can use them: warn when the app is facing weather it has never seen, send the next weather balloon where it is least sure, and let it say "I don't know" rather than guess.

**What it is.** The first notebook draws reliability curves and computes coverage for the cloud classifier and for a regression. The second fixes them after training, with a temperature for classes and conformal intervals for regression, and shows what each guarantees. The third moves the cloud classifier to a new mountain range and compares entropy, mutual information and feature distance as alarms. The fourth chooses where to put the next river gauge by BALD. The fifth lets the classifier abstain on its least certain pixels and plots accuracy against coverage.

**The essence.** Calibrate on held-out data, then let the uncertainty choose: where to look, when to warn, when to stay silent.

**Objectives.** By the end of the chapter you can:

- compute reliability, coverage and the expected calibration error;
- calibrate after training with a temperature or conformal intervals;
- separate aleatoric from epistemic uncertainty with mutual information;
- choose a measurement by BALD, and abstain by a threshold.

**Symbols.** $B$ bins of confidence hold $n_b$ points each, with accuracy $\mathrm{acc}_b$ and mean confidence $\mathrm{conf}_b$. $T$ is a temperature, $\hat{\mu}$ a fitted mean, $\hat{q}$ a conformal quantile from $n$ calibration points, $H$ the entropy, $\bar{\vect{p}}$ the mean of $M$ predictions $\vect{p}_m$, and $\mathbb{I}$ their mutual information with the weights.

**Key equations**

- The expected calibration error: $\mathrm{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} |\mathrm{acc}_b - \mathrm{conf}_b|$
- Temperature scaling: $\vect{p} = \mathrm{softmax}(\vect{u}(\vect{x}) / T)$, with $T$ fitted on held-out data
- Split conformal: $\hat{\mu}(\vect{x}) \pm \hat{q}$, where $\hat{q}$ is the $\lceil (n + 1)(1 - \alpha) \rceil / n$ quantile of $|y_i - \hat{\mu}(\vect{x}_i)|$ on the calibration points
- BALD: $\mathbb{I}(y; \gvect{\theta} \mid \vect{x}) = H[\bar{\vect{p}}] - \frac{1}{M} \sum_{m} H[\vect{p}_m]$

**Under the hood.** diagnostix gives `reliability`, `coverage`, `brier_score` and `rank_histogram` (`diagnostix.skill`). The entropies and BALD are a few lines on the ensemble or posterior samples of earlier chapters. Conformal intervals are not in the stack yet.

**Read more.** diagnostix: the [skill scores](https://jejjohnson.github.io/diagnostix/).

**Where it breaks.** Calibrate a 90% conformal interval around a network that predicts wave height from wind, on 1,000 held-out points, where the noise grows with the wind. On 20,000 new points it covers 89%, as promised, but 98% in calm seas, 80% in stormy seas and 72% above 20 m/s. Conformal intervals guarantee the average, not the cases you care about, so one width everywhere is too wide in the calm and too narrow in a storm.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | Does 90% mean 90%? | verb | `reliability` (primitive) | cloud mask over snow | reliability curves, ECE, coverage | new |
| 9.2 | Fix it afterwards ⚒ | verb | — | wave height | temperature scaling, split conformal, marginal against conditional coverage | new ⚒ |
| 9.3 ★ | A new region | verb | — | cloud mask over a new mountain range | entropy, mutual information, feature distance | new |
| 9.4 | Where to measure next | verb | — | river gauges | BALD, active learning | new |
| 9.5 | Say "I don't know" | verb | — | cloud mask over snow | selective prediction, accuracy against coverage | new |

(bnn-part-9)=
## Part IX · Fields

*What if the output is a map?*

**What it is.** One chapter on neural fields with uncertainty: a network of space and time that you can call anywhere, with error bars between the samples. It starts with a Bayesian SIREN, moves to the Bayesian neural field with its features and seasons, conditions one network on many days, and ends with a field seen through an instrument.

**The essence.** A neural field is a network of coordinates, so everything earlier in the series gives it error bars, and distance from the samples is what they should follow.

**Objectives.** By the end of the part you can:

- fit a Bayesian SIREN and map its spread;
- fit a Bayesian neural field to station data with an ensemble of MAP or VI fits;
- condition a field on a context with Bayesian conditioners.

(bnn-ch10)=
### 10 · Bayesian neural fields

**Level 2 · noun.** The network, when it is a function of space and time.

**ELI5.** A satellite map of the sea's temperature has holes where clouds were. A neural field is a network you ask "how warm at this place and this time?", so it fills the holes by itself. Make it Bayesian and it also says how sure it is, which should be very sure next to a measurement and less sure in the middle of a big hole.

**What it is.** The first notebook fits a Bayesian SIREN to a sea-surface-temperature map with cloud gaps. The second fits the Bayesian neural field (Fourier features, seasonal features and interactions feeding a network with priors) to air-quality stations, with an ensemble of MAP fits and of VI fits. The third conditions one network on the day, through Bayesian FiLM layers and hypernetworks. The fourth fits a field to satellite columns, each of which averages the field over a footprint.

**The essence.** Features decide what a field can represent, the prior decides how it fills gaps, and the ensemble shows where the gaps are.

**Objectives.** By the end of the chapter you can:

- fit a Bayesian SIREN and a Bayesian neural field;
- choose its features: Fourier, seasonal, interactions;
- condition a field on a context;
- say what a footprint changes in the likelihood.

**Symbols.** $\vect{s}$ is a position in space and time, $\omega_0$ the frequency of a SIREN, $\gvect{\gamma}(\vect{s})$ the features of a Bayesian neural field, $\vect{c}$ a context, and $a_i(\vect{s})$ the footprint of observation $i$.

**Key equations**

- A SIREN layer: $\vect{h}' = \sin(\omega_0 (\mat{W} \vect{h} + \vect{b}))$
- A Bayesian neural field: $y(\vect{s}) \sim p(y \mid f_{\gvect{\theta}}(\gvect{\gamma}(\vect{s})))$, with priors on $\gvect{\theta}$ and the scales of $\gvect{\gamma}$
- FiLM conditioning: $\vect{h}' = \gvect{\gamma}(\vect{c}) \odot \vect{h} + \gvect{\beta}(\vect{c})$
- A footprint: $y_i = \int a_i(\vect{s}) f(\vect{s}) \mathrm{d}\vect{s} + \epsilon_i$

**Under the hood.** [`BayesianSIREN`](xref:api#pyrox_nn.BayesianSIREN) is the Bayesian SIREN, and [`BayesianNeuralField`](xref:api#pyrox_nn.BayesianNeuralField) with [`FourierFeatures`](xref:api#pyrox_nn.FourierFeatures), [`SeasonalFeatures`](xref:api#pyrox_nn.SeasonalFeatures) and [`InteractionFeatures`](xref:api#pyrox_nn.InteractionFeatures) is the neural field. `pyrox_nn.api` fits them: `NeuralFieldEstimator` for any field and `BNFEstimator` for tables, with ensembles of MAP or VI fits. `BayesianAffineModulation`, `BayesianConcatConditioner` and `BayesianHyperLinear` condition a field. The footprint in the likelihood is not in the stack yet.

**Read more.** pyrox: [SIREN](../notebooks/siren_inr.ipynb), [conditional neural fields](../notebooks/conditioning.ipynb) and [spatiotemporal preprocessing](../notebooks/spatiotemporal_preprocessing.ipynb).

**Where it breaks.** Fit an ensemble of five MAP neural fields (Bayesian SIRENs through `NeuralFieldEstimator`) to 50 stations that all sit in the western 60% of a region. Within one station spacing, the 90% interval covers 84% of the truth; more than two spacings away it covers 43%. There the error is five times larger than near the stations but the spread between members only three times larger, a third of the error: the ensemble knows it is farther from the data, but not by enough.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | A field you can call, with error bars: a Bayesian SIREN | noun | `BayesianSIREN` (model) | sea surface temperature | SIREN, $\omega_0$, spread between samples | rework, [SIREN](../notebooks/siren_inr.ipynb) |
| 10.2 ★ | Features, seasons, and an ensemble of fits | noun | `BayesianNeuralField` (model) | air quality stations | Fourier and seasonal features, ensemble MAP and VI | rework, [spatiotemporal preprocessing](../notebooks/spatiotemporal_preprocessing.ipynb) |
| 10.3 | One network, many days | noun | `BayesianAffineModulation` (model) | sea surface temperature | Bayesian FiLM, hypernetworks | rework, [conditional neural fields](../notebooks/conditioning.ipynb) |
| 10.4 | Seen through an instrument ⚒ | noun | — | satellite columns | footprints, averaging kernels in the likelihood | new ⚒ |

(bnn-part-10)=
## Part X · Put it to work

*Does it hold up on a real problem?*

**What it is.** Three capstones, each a problem where the uncertainty of a network changes a decision. A learned closure in an ocean model should say when it is outside what it learned. A map of the ocean's CO₂ uptake from ship tracks needs error bars to be useful at all. An emulator of radiative transfer should know when to hand back to the real model.

**The essence.** Each capstone asks the uncertainty to do a job, and checks whether it does it.

**Objectives.** By the end of the part you can:

- put an uncertain network inside a running model;
- map a sparse ocean measurement with honest error bars;
- decide when an emulator's own uncertainty is enough to trust it.

(bnn-ch11)=
### 11 · Capstones

**Level 1 · sentence.** The whole method on three real problems.

**ELI5.** The first capstone puts a network inside an ocean model to stand in for the eddies too small to see; when the ocean drifts somewhere new, the network should say so. The second makes a map of how much CO₂ the ocean takes up from the scattered tracks of research ships; without error bars, nobody can tell a real change from a gap in the tracks. The third trains a fast copy of a slow physics model, and asks the copy to say when it can't be trusted.

**What it is.** The first notebook trains an ensemble of eddy closures on a two-layer QG ocean, runs it inside the model, and tracks the ensemble spread as the flow leaves the training regime. The second maps the partial pressure of CO₂ in surface water from a subsample of ship tracks with a Bayesian neural field, and carries the uncertainty into the air-sea flux. The third trains an ensemble emulator of a gas column's transmittance, and calls the real model wherever the spread is above a threshold.

**The essence.** Uncertainty is useful when it is checked on the job it is given.

**Objectives.** By the end of the chapter you can:

- run an ensemble closure inside a model and read its spread;
- carry the uncertainty of a map into a derived quantity;
- set a threshold on an emulator's spread and measure what it costs and saves.

**Symbols.** $q$ is potential vorticity, $\Pi_{\gvect{\theta}}$ a learned closure, $F$ the air-sea CO₂ flux, $T$ the transmittance of a gas column, $k$ its absorption coefficient, $c$ the column amount, $\ell$ the path length, $\sigma(\vect{x})$ the spread of the emulator, and $\tau$ a threshold on it.

**Key equations**

- A learned closure: $\partial_t q = \mathcal{R}(q) + \Pi_{\gvect{\theta}}(q)$, with $\mathcal{R}$ the resolved dynamics
- The flux: $F = k_w K_0 (p_{\mathrm{sea}} - p_{\mathrm{air}})$, with the gas-transfer velocity $k_w$, the solubility $K_0$, and the partial pressures of CO₂ in the water and the air
- The emulated transmittance: $T = \exp(-k c \ell)$
- The decision: call the real model wherever $\sigma(\vect{x}) > \tau$

**Under the hood.** sesmax runs the QG ocean, `pyrox.inference.ensemble_map` trains the closures and the emulators, `pyrox_nn.api` fits the CO₂ field, radtrax computes the transmittance, and diagnostix scores the results.

**Read more.** sesmax: the [simulation tutorials](https://jejjohnson.github.io/sesmax/tutorials/).

**Where it breaks.** Train five emulators of a gas column's transmittance on column amounts up to 2 and ask them about 2 to 4. Their spread follows the error closely there (a correlation of 0.86, and the same size, about 0.014 in transmittance), but the true transmittance is close to zero, so the median error relative to it is 300%. Inside the training range the spread doesn't rank the errors at all (a correlation of −0.06). Put the threshold on a spread in the units the retrieval uses, here optical depth, not on one that saturates.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 | A closure that knows when it's guessing | sentence | `ensemble_map` (algorithm) | QG | ensemble closures, spread in a running model | new |
| 11.2 | The ocean's CO₂ uptake from ship tracks | sentence | `BayesianNeuralField` (model) | surface-ocean CO₂ | a Bayesian neural field, uncertainty in a derived flux | new |
| 11.3 | An emulator of radiative transfer, and when to call the real model | sentence | `ensemble_map` (algorithm) | radiative transfer | spread against error, a threshold, cost saved | new |

(bnn-leaves-out)=
## What this page leaves out

Some subjects are close to this one and are taught elsewhere, or not yet.

- Bayesian linear regression, kernel ridge regression and the neural tangent kernel are in the [kernel tutorials](https://jejjohnson.github.io/kernellib/tutorials/).
- The Laplace approximation in general, the Bayesian learning rule and Bayesian optimisation are in [The bottom of the valley](https://jejjohnson.github.io/argminax/tutorials/).
- Gaussian processes, with deep kernels and ensembles of GP fits, are in the [Gaussian process tutorials](../notebooks/tutorials.md).
- Bayesian logistic regression on fixed features, Pólya–Gamma augmentation, physics-informed networks and NeRF are not in this series.
- Bayesian convolutional and recurrent layers wait for [pyrox#52](https://github.com/jejjohnson/pyrox/issues/52).

(bnn-build-list)=
## What has to be built first

Five notebooks carry a ⚒, and none of them is on the core path.

| For | What is missing | Issue |
| --- | --- | --- |
| 4.4 | Kronecker-factored and diagonal Gauss–Newton curvature of a network | [argminax#134](https://github.com/jejjohnson/argminax/issues/134) |
| 6.2 | stochastic-gradient Langevin and Hamiltonian samplers | [argminax#135](https://github.com/jejjohnson/argminax/issues/135) |
| 6.3 | SWAG, a Gaussian over the late iterates of training | [argminax#136](https://github.com/jejjohnson/argminax/issues/136) |
| 9.2 | split conformal intervals, and the coverage of an interval by group | [diagnostix#122](https://github.com/jejjohnson/diagnostix/issues/122) |
| 10.4 | a footprint or averaging kernel inside the neural-field likelihood | [pyrox#318](https://github.com/jejjohnson/pyrox/issues/318) |

Two smaller gaps don't stop a notebook. Drawing whole networks from a `LastLayerLaplace` posterior, for 4.3, needs a private helper today ([pyrox#649](https://github.com/jejjohnson/pyrox/issues/649)), and IVON's error bars in 5.5 depend on the batch size ([argminax#133](https://github.com/jejjohnson/argminax/issues/133)).

(bnn-written)=
## Where the written pages go

The series takes over the notebooks below.

| Written page | Goes into |
| --- | --- |
| [Three ways to write a model](../notebooks/regression_masterclass_treeat.ipynb) | 2.1, 6.1 |
| [Ensemble primitives](../notebooks/ensemble_primitives_tutorial.ipynb) | 1.1, 7.1 |
| [EnsembleMAP and EnsembleVI](../notebooks/ensemble_runner_tutorial.ipynb) | 7.1, 7.2 |
| [Random features as networks](../notebooks/rff_as_neural_networks.ipynb) | 8.4 |
| [Fixed and learned random features](../notebooks/random_fourier_features.ipynb) | 8.4 |
| [Deep random features](../notebooks/deep_random_fourier_features.ipynb) | 8.4 |
| [SIREN](../notebooks/siren_inr.ipynb) | 10.1 |
| [Conditional neural fields](../notebooks/conditioning.ipynb) | 10.3 |
| [Spatiotemporal preprocessing](../notebooks/spatiotemporal_preprocessing.ipynb) | 10.2 |
