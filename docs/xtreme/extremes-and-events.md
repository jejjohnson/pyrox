---
title: Extremes and events
subtitle: "How rare, how often, and how it changes, with pyrox-xtreme: 105 notebooks in eleven parts"
short_title: Extremes and events
description: "The contents of the pyrox-xtreme tutorial series: 105 notebooks in 24 chapters and eleven parts, from one station's hottest day to space-time point processes, with what each chapter is, its essence, its objectives, its symbols and key equations, what runs under the hood, one way it breaks, and what has been written."
---

+++ {"part": "abstract"}

People ask two kinds of question about rare things. How big can it get: how hot can Seville be, how much rain can fall on Valencia in a day, and how much more likely is that now than fifty years ago? And how often does it happen: how many storms in a winter, how many aftershocks after a large earthquake, how often a methane source is on, and how many of its plumes a satellite will see? The first question is answered with the limit laws of extreme values, the second with point processes, and both get better when the parameters move with covariates, follow a state that evolves in time, or vary smoothly in space. This series teaches both, with [pyrox-xtreme](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-xtreme) for the distributions and processes, and the rest of pyrox for Gaussian processes, state-space models, latent Gaussian models and flows. This page says, for each part and each chapter, what it is, its essence and what you can do by the end of it, then gives the symbols, the key equations, what runs under the hood, one way it breaks and one row per notebook.

+++

## Reading this page

A chapter is one subject and a notebook is one sitting with one idea. Each chapter opens with an ELI5 (explain it like I'm five): the problem it solves, in everyday words and without symbols.

**Two ways through.** The 32 notebooks with a ★ are the core path, which goes from one station's maxima to events in space and time, and can be read alone and in order. If you care about how big, read [Part I](#xev-part-1) to [Part VI](#xev-part-6); if you care about how often, read [Part I](#xev-part-1), then [Part VII](#xev-part-7) to [Part IX](#xev-part-9).

**Where this series starts.** The geotoolz series [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer) finds heatwaves and heavy-rain days in gridded fields with thresholds and spells. This series asks the next questions: how rare those events are, how their odds change with the climate, and how events in time and space depend on each other.

**Who does what.** pyrox-xtreme holds the extreme-value distributions (`pyrox_xtreme.distributions`), the extraction of maxima and exceedances from xarray (`pyrox_xtreme.extraction`), pure-JAX densities and return levels (`pyrox_xtreme.primitives`), and temporal, spatial and space-time point processes (`pyrox_xtreme.point_processes`). pyrox-gp puts Gaussian processes on parameters and intensities, pyrox-ssm writes them as state-space models, pyrox-lgm fits latent Gaussian models with INLA, pyrox-nn gives features, and pyrox-flows turns normalising flows into NumPyro distributions. Each chapter has an *Under the hood* paragraph that names what it uses.

**What the letters mean.** [One table](#xev-symbols) holds the symbols that every chapter shares, and each chapter adds its own before its equations.

**Status.** *Exists* means that the notebook is written, and links to it. *New* means that it has not been written. *Rework* means that a notebook in these docs already does part of it, and moves into the series. If a notebook needs code we don't have yet, [the list at the end](#xev-build-list) says what is missing. Every number under *Where it breaks* was measured, on a small made-up version of the problem it names.

(xev-levels-roles)=
## Levels and roles

The whole series is one sentence: **take the extremes out of a record, give them the law they must follow, let its parameters or its rate move in time and space, then check the fit and say how rare an event is.** Every chapter opens one word of that sentence, and every notebook opens one word of its chapter. So each entry in the contents carries a level and a role, and a notebook also says what you call in it.

**The level is how deep you have opened the method.** Level 1 runs all of it on one problem, which is what [1.1](#xev-ch1) and the capstones do. Level 2 opens one piece, and level 3 opens one piece of that.

**The role is the job a piece does for the entry above it**, named as a part of speech after GeoStack's [role ladder](https://github.com/jejjohnson/geostack/blob/main/plugins/geostack/skills/role-ladder/SKILL.md).

| Role | It answers | Chapters | Example |
| --- | --- | --- | --- |
| noun | what is it about? | [4](#xev-ch4), [5](#xev-ch5), [7](#xev-ch7), [8](#xev-ch8), [10](#xev-ch10) to [17](#xev-ch17), [19](#xev-ch19) to [22](#xev-ch22) | the GEV, a trend, the rate of storms |
| verb | what is done? | [2](#xev-ch2), [3](#xev-ch3), [6](#xev-ch6), [9](#xev-ch9), [18](#xev-ch18) | take the yearly maximum, fit, check |
| adverb | how, and what could you swap? | [23](#xev-ch23) | cell by cell, by maximum likelihood |
| sentence | what does the whole thing do? | [1](#xev-ch1), [24](#xev-ch24) | the return level of the rain in Valencia |

Most chapters are nouns, because most of the modelling here is a choice of what the extremes or the events are like: which law, which trend, which rate. The verbs stay the same from one noun to the next, so the return level of [4.5](#xev-ch4) comes back for a moving climate in [8.5](#xev-ch8) and as a map in [13.4](#xev-ch13).

**What you call is the main object you import, and its rung on the same ladder.** The rungs are explained [in the Gaussian-process contents](#gp-levels-roles). In short, a structure is a noun, a primitive a verb, a strategy an adverb, a model a noun phrase and an algorithm a sentence, whereas setup builds a structure or a model's state once. A distribution or a point process is a model here, because it holds its parameters. The role and the rung can differ: [6.2](#xev-ch6) is an adverb (the Bayesian way to fit), but what you import is the GEV. A dash means that the notebook needs code we don't have yet, that its main tool belongs to another library, or that its code is not chosen yet.

(xev-contents)=
## Contents

The name in brackets is the [system](#xev-systems) the notebook runs on.

The columns on the left are the level, the status, the role and the rung of what you call: ✓ a notebook of the series that is written, ◐ a notebook in these docs already does part of it, ○ it is still to be written.

```text
L1    sentence                Extremes and events (105)   ★ core path (32)

                              I · The whole path (2)
L1    sentence                └── 1 One extreme, start to finish
L1  ✓ sentence     model          ├── ★ 1.1 Seville's hottest day: maxima, GEV, return level  [Seville]
L2  ✓ noun                        └── ★ 1.2 Why the mean and the normal fail in the tail  [Valencia]

                              II · Getting the extremes out (7)
L2    verb                    ├── 2 Block maxima
L3  ✓ verb         primitive  │   ├── ★ 2.1 Annual, seasonal and r-largest maxima  [Seville]
L3  ✓ verb         primitive  │   ├──   2.2 Maxima in space: spatial and sliding blocks  [Iberia]
L3  ✓ verb         primitive  │   └──   2.3 Minima: cold nights and low river flows  [Ebro]
L2    verb                    └── 3 Thresholds and clusters
L3  ✓ verb         primitive      ├── ★ 3.1 Thresholds: constant, quantile, seasonal, rolling  [Valencia]
L3  ✓ verb         primitive      ├── ★ 3.2 Declustering by runs and by separation  [Valencia]
L3  ✓ verb         primitive      ├──   3.3 The extremal index: how much extremes clump  [Valencia]
L3  ✓ adverb       primitive      └──   3.4 Quantile-regression thresholds  [Iberia]

                              III · The limit laws (13)
L2    noun                    ├── 4 Maxima and the GEV
L3  ✓ noun         model      │   ├── ★ 4.1 The GEV: location, scale, shape, three types  [Seville]
L3  ✓ noun         model      │   ├──   4.2 Gumbel: the light tail (ξ = 0)  [Seville]
L3  ✓ noun         model      │   ├──   4.3 Fréchet: heavy tails, missing moments (ξ > 0)  [Valencia]
L3  ✓ noun         model      │   ├──   4.4 Weibull: a tail with an end point (ξ < 0)  [Seville]
L3  ✓ verb         primitive  │   └── ★ 4.5 Return levels and periods, with error bars  [Seville]
L2    noun                    ├── 5 Exceedances and the GPD
L3  ✓ noun         model      │   ├── ★ 5.1 The GPD on peaks over a threshold  [Valencia]
L3  ✓ verb         model      │   ├── ★ 5.2 Picking the threshold: mean residual life  [Valencia]
L3  ✓ verb         primitive  │   ├──   5.3 Return levels from a rate and a tail  [Valencia]
L3  ✓ noun         primitive  │   └──   5.4 One model for both: the Poisson–GEV  [Valencia]
L2    verb                    └── 6 Fitting and checking
L3  ✓ adverb       primitive      ├── ★ 6.1 Maximum likelihood with JAX  [Seville]
L3  ✓ adverb       model          ├── ★ 6.2 A Bayesian GEV in NumPyro: priors on ξ  [Seville]
L3  ✓ verb         primitive      ├──   6.3 QQ, PP and return-level plots  [Seville]
L3  ✓ adverb       primitive      └──   6.4 L-moments for short records  [Seville]

                              IV · Covariates and trends (14)
L2    noun                    ├── 7 Covariates
L3  ✓ noun         model      │   ├── ★ 7.1 Global warming (GMST) as a covariate  [Iberia]
L3  ✓ noun         setup      │   ├── ★ 7.2 Circulation: the NAO and winter rain  [Iberia]
L3  ✓ noun         setup      │   ├──   7.3 ENSO and the AMO: far-away drivers  [Iberia]
L3  ✓ noun         setup      │   ├──   7.4 Seasons as harmonics in the parameters  [Valencia]
L3  ✓ verb                    │   ├──   7.5 Which covariates? LOO, WAIC and leakage  [Iberia]
L3  ✓ noun         primitive  │   └──   7.6 The sea next door: a local driver  [Valencia]
L2    noun                    ├── 8 Priors on the trend
L3  ✓ noun         model      │   ├── ★ 8.1 A linear trend in the location  [Seville]
L3  ✓ noun         model      │   ├──   8.2 P-splines  [Seville]
L3  ✓ noun         model      │   ├── ★ 8.3 A GP in time on the location  [Seville]
L3  ✓ noun         setup      │   ├──   8.4 Location, scale and shape all moving  [Iberia]
L3  ✓ verb         primitive  │   └──   8.5 Return levels that change year by year  [Iberia]
L2    verb                    └── 9 Attribution and records
L3  ✓ verb         primitive      ├── ★ 9.1 How much more likely? The probability ratio  [Iberia]
L3  ✓ verb         primitive      ├──   9.2 How much more intense? Return-level change  [Iberia]
L3  ✓ verb                        └──   9.3 Records: how often a record should fall  [Seville]

                              V · Dynamical extremes (7)
L2    noun                    ├── 10 State-space extremes
L3  ✓ noun         structure  │   ├── ★ 10.1 A random walk in the GEV location  [Seville]
L3  ✓ noun         model      │   ├──   10.2 A Markov GP with a GEV likelihood  [Seville]
L3  ✓ verb                    │   ├──   10.3 Filtering return levels as years arrive  [Seville]
L3  ✓ noun         model      │   └──   10.4 A regional signal plus local departures  [Iberia]
L2    noun                    └── 11 ODE-driven extremes
L3  ✓ noun         model          ├──   11.1 A trend from a neural ODE  [Iberia]
L3  ✓ noun         setup          ├──   11.2 An energy-balance ODE drives the location  [Iberia]
L3  ✓ noun         setup          └──   11.3 One latent ODE shared by many stations  [Iberia]

                              VI · Extremes in space (15)
L2    noun                    ├── 12 Many stations
L3  ✓ noun         model      │   ├── ★ 12.1 One station at a time, and the noise  [Iberia]
L3  ✓ noun         model      │   └── ★ 12.2 Pooling: a hierarchical GEV  [Iberia]
L2    noun                    ├── 13 Spatial GPs on the parameters
L3  ✓ noun         model      │   ├── ★ 13.1 A GP on the location  [Iberia]
L3  ✓ noun         model      │   ├──   13.2 GPs on location, scale and shape  [Iberia]
L3  ✓ noun                    │   ├──   13.3 Covariates in space: height, coast, land  [Alps]
L3  ✓ verb         primitive  │   ├──   13.4 Return-level maps with uncertainty  [Iberia]
L3  ✓ noun         model      │   ├──   13.5 Space and time: a spatial GP with a trend  [Iberia]
L3  ✓ noun         structure  │   ├──   13.6 Many stations: random features, sparse GPs  [Iberia]
L3  ✓ noun                    │   └──   13.7 Slope and facing: which side gets the rain  [Iberia]
L2    noun                    └── 14 Extremes that happen together
L3  ✓ noun                        ├──   14.1 Tail dependence: χ and χ̄  [Iberia]
L3  ✓ noun         primitive      ├──   14.2 A Gaussian copula, and where it fails  [Iberia]
L3  ✓ noun                        ├──   14.3 Max-stable processes  [Iberia]
L3  ✓ noun                        ├──   14.4 Compound events: hot and dry at once  [Iberia]
L3  ✓ noun         setup          ├──   14.5 A normalising flow for joint maxima  [Iberia]
L3  ✓ noun         structure      └──   14.6 Flows with heavy-tailed bases  [Valencia]

                              VII · Events in time (18)
L2    noun                    ├── 15 Poisson processes
L3  ✓ noun         model      │   ├── ★ 15.1 Homogeneous Poisson: counts and gaps  [Atlantic hurricanes]
L3  ✓ noun         model      │   ├── ★ 15.2 Inhomogeneous Poisson: a seasonal rate  [Valencia]
L3  ✓ noun         model      │   ├──   15.3 A rate with covariates: NAO and storms  [North Atlantic storms]
L3  ✓ verb         primitive  │   ├──   15.4 Sampling by inversion and by thinning  [Valencia]
L3  ✓ noun         model      │   └──   15.5 Renewal: gaps that are not exponential  [Old Faithful]
L2    noun                    ├── 16 Self-exciting events (Hawkes)
L3  ✓ noun         model      │   ├── ★ 16.1 Hawkes: events that trigger events  [Central Italy 2016]
L3  ✓ noun         model      │   ├──   16.2 Kernels: exponential, power law, general  [Central Italy 2016]
L3  ✓ adverb       primitive  │   ├──   16.3 A Bayesian Hawkes and its branching ratio  [Central Italy 2016]
L3  ✓ noun                    │   └──   16.4 A background that moves with covariates  [Valencia]
L2    noun                    ├── 17 Latent intensities
L3  ✓ noun         structure  │   ├── ★ 17.1 A GP intensity in time (a Cox process)  [Valencia]
L3  ✓ adverb       model      │   ├──   17.2 A Markov GP intensity: Kalman for counts  [Valencia]
L3  ✓ noun         model      │   ├──   17.3 Regimes: a Markov-modulated Poisson  [Valencia]
L3  ✓ noun         primitive  │   ├──   17.4 A latent ODE intensity  [Valencia]
L3  ✓ noun                    │   └──   17.5 An intensity read from the history  [Central Italy 2016]
L2    verb                    └── 18 Is the model right?
L3  ✓ verb         primitive      ├── ★ 18.1 Time rescaling: compensators, KS, QQ  [Central Italy 2016]
L3  ✓ verb         primitive      ├──   18.2 The next event and the count to come  [Atlantic hurricanes]
L3  ✓ verb                        ├──   18.3 Mean residual life of a varying rate  [Valencia]
L3  ✓ verb                        └──   18.4 Event-level skill: hits, misses, false alarms  [Valencia]

                              VIII · Marks, thinning and persistence (8)
L2    noun                    ├── 19 Marks
L3  ✓ noun         model      │   ├── ★ 19.1 Marked events: sizes that come with times  [Permian basin]
L3  ✓ noun         setup      │   ├──   19.2 Marks that change with time  [Permian basin]
L3  ✓ noun         setup      │   └──   19.3 A normalising flow for the marks  [Permian basin]
L2    noun                    └── 20 Seen and unseen: thinned sources
L3  ✓ noun         model          ├── ★ 20.1 Detection as thinning: small events vanish  [Permian basin]
L3  ✓ noun         model          ├── ★ 20.2 An on–off source: persistence as a CT-HMM  [Permian basin]
L3  ✓ noun         structure      ├──   20.3 Revisits: overpass schedules as retention  [Permian basin]
L3  ✓ verb         algorithm      ├──   20.4 Many sources: a panel filter  [Permian basin]
L3  ✓ verb                        └──   20.5 Persistence from the history of detections  [Permian basin]

                              IX · Events in space and space-time (10)
L2    noun                    ├── 21 Point patterns
L3  ✓ verb         primitive  │   ├── ★ 21.1 Randomness: Ripley's K, L and g  [Portugal fires]
L3  ✓ noun         model      │   ├──   21.2 An intensity driven by covariates  [Portugal fires]
L3  ✓ noun         algorithm  │   ├──   21.3 A spatial GP intensity (LGCP, pyrox-lgm)  [Portugal fires]
L3  ✓ noun         model      │   └──   21.4 Marked patterns: burned area  [Portugal fires]
L2    noun                    └── 22 Space-time events
L3  ✓ noun         model          ├── ★ 22.1 A rate that moves in space and time  [Portugal fires]
L3  ✓ noun         model          ├──   22.2 Marked space-time events  [Portugal fires]
L3  ✓ noun         model          ├── ★ 22.3 ETAS: space-time Hawkes for aftershocks  [Central Italy 2016]
L3  ✓ verb         primitive      ├──   22.4 Residuals in space and time  [Central Italy 2016]
L3  ✓ noun                        ├──   22.5 A latent ODE intensity in space and time  [Portugal fires]
L3  ✓ noun                        └──   22.6 A space-time GP intensity  [Portugal fires]

                              X · At scale (4)
L2    adverb                  └── 23 Extremes on cubes
L3  ✓ verb         primitive      ├── ★ 23.1 Maxima and thresholds on an ERA5 cube  [Iberia]
L3  ✓ adverb       primitive      ├──   23.2 A GEV at every cell with vmap  [Iberia]
L3  ✓ verb         primitive      ├──   23.3 Return-level maps from a reanalysis  [Iberia]
L3  ✓ noun                        └──   23.4 Station or cell? Representativeness  [Valencia]

                              XI · Put it to work (7)
L1    sentence                └── 24 Capstones
L1  ✓ sentence     primitive      ├──   24.1 Iberia, July 2022: how rare, how much likelier  [Iberia]
L1  ✓ sentence     model          ├──   24.2 Valencia, October 2024: the rain's return level  [Valencia]
L1  ✓ sentence                    ├──   24.3 Mediterranean marine heatwaves under warming  [Mediterranean]
L1  ✓ sentence     model          ├──   24.4 Winter storms and the NAO  [North Atlantic storms]
L1  ✓ sentence     model          ├──   24.5 An aftershock forecast with ETAS  [Central Italy 2016]
L1  ✓ sentence     model          ├──   24.6 A methane source: on, off, and seen or not  [Permian basin]
L1  ✓ sentence     model          └──   24.7 Portugal's fire season: ignitions in space  [Portugal fires]
```

(xev-systems)=
## The systems

Every example is a place or a record you could look up. Each one is small enough to run in a notebook, on a few stations, a few decades or a subsample.

| System | What you would see | Why it is here |
| --- | --- | --- |
| Seville | one of the hottest stations in Europe, with a long daily record | the running example for maxima |
| Valencia | autumn rain that can bring a year's total in a day, as in October 2024 | heavy tails, thresholds and seasonal rates |
| Iberia | about a hundred land stations across Spain | many stations, covariates and spatial fields |
| Alps | stations in steep valleys | covariates in space, such as height |
| Ebro | Spain's largest river, with low summer flows | minima |
| Mediterranean | a warming sea with marine heatwaves | events under a trend |
| Atlantic hurricanes | a century of landfalls | counts and gaps |
| North Atlantic storms | winter storms that follow the NAO | a rate with covariates |
| Old Faithful | a geyser whose eruptions are not memoryless | renewal processes |
| Central Italy 2016 | a sequence of large earthquakes and their aftershocks | self-exciting events |
| Permian basin | oil and gas sites whose methane plumes come and go | marks, thinning and persistence |
| Portugal fires | thousands of ignitions a year, seen from space | point patterns in space and time |

(xev-symbols)=
## The symbols

These keep one meaning through the whole series. A bold small letter is a vector, and a field over stations or cells is written with the index of the station.

| Symbol | Shape | What it is |
| --- | --- | --- |
| $y_n$ | a number | the maximum of block $n$, often a year |
| $N$ | an integer | the number of blocks or years |
| $\mu$, $\sigma$, $\xi$ | numbers | the location, scale and shape of a GEV |
| $F$ | a function | a distribution function |
| $T$ | a number | a return period, in blocks |
| $z_T$ | a number | the $T$-block return level, exceeded once in $T$ blocks on average |
| $u$ | a number | a threshold |
| $x_t$ | a vector | covariates at time $t$, such as GMST or the NAO |
| $t_1, \ldots, t_K$ | numbers | event times in a window $[0, \tau]$ |
| $\lambda(t)$ | a function | the intensity of a point process, events per unit time |
| $\mathcal{H}_t$ | a set | the history: every event before $t$ |
| $\Lambda(t)$ | a function | the compensator, $\int_0^t \lambda(s) \mathrm{d}s$ |
| $m_k$ | a number | the mark of event $k$, such as its size |
| $s$ | a vector | a position in space |

(xev-part-1)=
## Part I · The whole path

*How rare is the hottest day, and how do you know?*

**What it is.** One notebook goes all the way once: take a century of daily temperatures in Seville, keep each year's hottest day, fit a generalised extreme-value distribution, and read off the temperature that comes back once in a hundred years, with its uncertainty. The other shows why the usual tools, the mean and the normal distribution, fail exactly where the question lives.

**The essence.** The tail has its own laws, and they are not the laws of the bulk.

**Objectives.** By the end of the part you can:

- go from a daily series to a return level with an error bar;
- say why a normal fit underestimates rare events.

(xev-ch1)=
### 1 · One extreme, start to finish

**Level 1 · sentence.** The whole method on one station: the maxima, the fit and the return level.

**ELI5.** You want to know how hot the hottest day in a hundred years will be, but you only have fifty years of records. Most days tell you nothing about that, so you keep only the hottest day of each year. Those yearly winners follow a special pattern, and once you know the pattern you can guess the winner of a hundred years.

**What it is.** The first notebook takes daily maximum temperature in Seville, extracts annual maxima, fits a generalised extreme-value (GEV) distribution, and computes the 100-year return level with a credible interval. The second fits a normal distribution to the same maxima and to rain maxima in Valencia, and compares the two in the tail.

**The essence.** Maxima of many values follow a GEV, whatever the values were, so fit the maxima, not the days.

**Objectives.** By the end of the chapter you can:

- extract annual maxima from a daily series;
- fit a GEV and compute a return level;
- explain why the normal distribution fails in the tail.

**Symbols.** $y_p = -\log(1 - p)$ for a probability $p$.

**Key equations**

- GEV: $F(y) = \exp\left\{ -\left[ 1 + \xi \frac{y - \mu}{\sigma} \right]^{-1/\xi} \right\}$, where $1 + \xi (y - \mu) / \sigma > 0$
- Return level: $z_T = \mu + \frac{\sigma}{\xi} \left( y_{1/T}^{-\xi} - 1 \right)$, the value with $F(z_T) = 1 - 1/T$

**Under the hood.** `pyrox_xtreme.extraction.temporal_block_maxima` keeps the maxima, `pyrox_xtreme.distributions.GeneralizedExtremeValueDistribution` is the NumPyro likelihood, and `pyrox_xtreme.primitives.gev_return_level` computes $z_T$.

**Read more.** [GEV on block maxima](notebooks/evt_gevd_block_maxima.ipynb), [a GEV at one station](tutorials/spatial_extremes/01_evt_foundations/02_gev_one_station.ipynb) and [return levels](tutorials/spatial_extremes/01_evt_foundations/03_return_levels.ipynb).

**Where it breaks.** Draw 40 years of maxima from a GEV with a heavy tail ($\xi = 0.15$, like daily rain) and estimate the 100-year level. A normal fit to the maxima comes out 23% low on a typical draw, and a GEV fit 1% low. The normal distribution's tail falls too fast, and it does so exactly where the question is.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 1.1 ★ | Seville's hottest day: maxima, GEV, return level | sentence | `GeneralizedExtremeValueDistribution` (model) | Seville | annual maxima, a GEV fit, a 100-year return level | exists, [Seville's hottest day](#xev-hottest-day) |
| 1.2 ★ | Why the mean and the normal fail in the tail | noun | — | Valencia | tails, the normal distribution, extrapolation | exists, [the mean, the normal and the tail](#xev-normal-tail) |

(xev-part-2)=
## Part II · Getting the extremes out

*Which values count as extreme?*

**What it is.** Before fitting anything, you choose what an extreme is: the largest value in each block, or every value above a threshold. This part does both, on stations and on grids, and deals with the two things that spoil them: missing data and clusters.

**The essence.** The limit laws hold for independent extremes, so make the extremes independent before you fit.

**Objectives.** By the end of the part you can:

- extract block maxima, minima and r-largest values;
- set thresholds that move with the season or with covariates;
- decluster exceedances and estimate the extremal index.

(xev-ch2)=
### 2 · Block maxima

**Level 2 · verb.** Take the extremes out of a record, one per block.

**ELI5.** To find the hottest days, you split the calendar into years and keep the hottest day of each. But if your thermometer was broken for half of one summer, that year's winner may not be the real one. And a year can have two great heatwaves, so keeping a few top days per year can teach you more.

**What it is.** The first notebook extracts annual, seasonal and r-largest maxima, and handles years with missing days. The second takes maxima over blocks of space and over sliding windows, and says what it does to the dependence between them. The third takes minima as maxima of the negative, for cold nights and low river flows on the Ebro.

**The essence.** A block maximum is only a maximum if the block was observed.

**Objectives.** By the end of the chapter you can:

- extract annual, seasonal and r-largest maxima;
- decide what to do with incomplete blocks;
- turn a minima problem into a maxima problem.

**Symbols.** $B_n$ is the set of days in block $n$.

**Key equations**

- Block maximum: $y_n = \max_{t \in B_n} X_t$
- Minima as maxima: $\min_{t \in B_n} X_t = -\max_{t \in B_n} (-X_t)$

**Under the hood.** `pyrox_xtreme.extraction` holds `temporal_block_maxima`, `temporal_block_minima`, `r_largest_block_maxima`, `spatial_block_maxima`, `sliding_block_maxima` and `declustered_block_maxima`.

**Read more.** [Block maxima](tutorials/spatial_extremes/01_evt_foundations/01_block_maxima.ipynb).

**Where it breaks.** Take a year of 365 independent days and keep its maximum. If 40% of the days are missing, the maximum comes out 0.44 standard deviations of the maxima lower on average. A few such years in a record pull the fitted location down, so return levels come out too low and a given level looks rarer than it is.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 2.1 ★ | Annual, seasonal and r-largest maxima | verb | `temporal_block_maxima` (primitive) | Seville | blocks, seasons, r-largest, missing days | exists, [annual, seasonal and r-largest maxima](#xev-block-maxima) |
| 2.2 | Maxima in space: spatial and sliding blocks | verb | `spatial_block_maxima` (primitive) | Iberia | spatial blocks, sliding windows, dependence | exists, [maxima in space](#xev-space-maxima) |
| 2.3 | Minima: cold nights and low river flows | verb | `temporal_block_minima` (primitive) | Ebro | minima as maxima of the negative, low flows | exists, [minima](#xev-minima) |

(xev-ch3)=
### 3 · Thresholds and clusters

**Level 2 · verb.** Take the extremes out of a record, everything above a threshold.

**ELI5.** Instead of one winner per year, you can keep every day above a line, which gives you more extreme days to learn from. But hot days come in heatwaves, and a heatwave of ten days is one event, not ten. If you count it ten times, you will think you know much more than you do.

**What it is.** The first notebook sets thresholds: constant, a quantile, one per season, and a rolling one. The second declusters exceedances into independent peaks by runs and by a minimum separation. The third estimates the extremal index, the reciprocal of the mean cluster size. The fourth lets the threshold move with covariates through quantile regression.

**The essence.** Exceedances come in clusters, and the clusters, not the days, are the independent events.

**Objectives.** By the end of the chapter you can:

- choose a threshold and say what it changes;
- decluster exceedances and keep the cluster peaks;
- estimate how much extremes clump.

**Symbols.** $\theta$ is the extremal index, between 0 and 1, and $r$ the run length that ends a cluster.

**Key equations**

- Extremal index: $\theta \approx \frac{\text{number of clusters}}{\text{number of exceedances}}$
- With clustering, $P(\max_{t \leq n} X_t \leq u) \approx F(u)^{n \theta}$

**Under the hood.** `pyrox_xtreme.extraction` holds `constant_threshold`, `quantile_threshold`, `seasonal_threshold`, `rolling_threshold`, `temporal_threshold`, `decluster_runs`, `decluster_separation`, `estimate_extremal_index`, `exceedance_counts`, `quantile_regression_threshold` and `XarrayQuantileRegressor`.

**Read more.** [Quantile-regression thresholds](notebooks/evt_quantile_regression_gpd.ipynb).

**Where it breaks.** Take 50 years of daily anomalies with a day-to-day correlation of 0.8 and a threshold at the 98th percentile. The 365 days above it fall in 203 clusters, so the extremal index is about 0.56. Treat every exceedance as independent, and you use almost twice as many events as you have.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 3.1 ★ | Thresholds: constant, quantile, seasonal, rolling | verb | `quantile_threshold` (primitive) | Valencia | thresholds, quantiles, seasonal and rolling windows | exists, [thresholds](#xev-thresholds) |
| 3.2 ★ | Declustering by runs and by separation | verb | `decluster_runs` (primitive) | Valencia | clusters, runs, separation, independent peaks | exists, [declustering](#xev-declustering) |
| 3.3 | The extremal index: how much extremes clump | verb | `estimate_extremal_index` (primitive) | Valencia | the extremal index, cluster sizes | exists, [the extremal index](#xev-extremal-index) |
| 3.4 | Quantile-regression thresholds | adverb | `quantile_regression_threshold` (primitive) | Iberia | quantile regression, covariate-dependent thresholds | exists, [quantile-regression thresholds](#xev-quantile-regression) |

(xev-part-3)=
## Part III · The limit laws

*What shape does the tail have?*

**What it is.** Two theorems carry the whole field: maxima of blocks tend to a generalised extreme-value distribution, and exceedances over a high threshold tend to a generalised Pareto distribution. This part meets both, the three types of tail they allow, and how to fit and check them.

**The essence.** One shape parameter decides whether the tail is bounded, light or heavy.

**Objectives.** By the end of the part you can:

- fit a GEV to maxima and a GPD to exceedances;
- choose a threshold;
- fit by maximum likelihood and by Bayes, and check the fit.

(xev-ch4)=
### 4 · Maxima and the GEV

**Level 2 · noun.** The law that maxima follow.

**ELI5.** Yearly winners can behave in three ways. Some have a ceiling they never pass, like the hottest a place can get. Some get rarer and rarer at a steady rate, and some have a long tail where a monster can always turn up, like a storm with twice the rain of any before. One number tells you which.

**What it is.** The first notebook meets the GEV with its location, scale and shape, and the three types it contains. The next three look at each type: Gumbel with $\xi = 0$, Fréchet with heavy tails and $\xi > 0$, and Weibull with an upper end point and $\xi < 0$. The fifth computes return levels and return periods with their uncertainty, by the delta method and from a posterior.

**The essence.** The sign of $\xi$ decides whether there is a ceiling, and the ceiling is where most extrapolation goes wrong.

**Objectives.** By the end of the chapter you can:

- read the three types from the shape parameter;
- say which moments exist for a heavy tail;
- compute a return level with an error bar.

**Symbols.** $z_+$ is the upper end point of a Weibull-type GEV.

**Key equations**

- Upper end point when $\xi < 0$: $z_+ = \mu - \sigma / \xi$
- A heavy tail has finite moments only of order less than $1 / \xi$
- Gumbel return level: $z_T = \mu - \sigma \log y_{1/T}$

**Under the hood.** `pyrox_xtreme.distributions` holds `GeneralizedExtremeValueDistribution`, `GumbelType1GEVD`, `FrechetType2GEVD` and `WeibullType3GEVD`, and `pyrox_xtreme.primitives` holds `gev_cdf`, `gev_icdf`, `gev_return_level`, `gumbel_return_level`, `frechet_return_level` and `weibull_return_level`.

**Read more.** [A tour of the five](notebooks/evt_distributions_overview.ipynb), [Fréchet](notebooks/evt_frechet_heavy_tails.ipynb), [Weibull](notebooks/evt_weibull_bounded.ipynb) and [return levels](tutorials/spatial_extremes/01_evt_foundations/03_return_levels.ipynb).

**Where it breaks.** Fit a Gumbel to 50 years of maxima that really have a heavy tail ($\xi = 0.2$). The 100-year level comes out 22% low on a typical draw, because the Gumbel fixes the tail that the data could have revealed.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 4.1 ★ | The GEV: location, scale, shape, three types | noun | `GeneralizedExtremeValueDistribution` (model) | Seville | the GEV, location, scale, shape, the three types | exists, [three types](#xev-three-types) |
| 4.2 | Gumbel: the light tail (ξ = 0) | noun | `GumbelType1GEVD` (model) | Seville | the Gumbel distribution, exponential tails | exists, [Gumbel](#xev-gumbel) |
| 4.3 | Fréchet: heavy tails, missing moments (ξ > 0) | noun | `FrechetType2GEVD` (model) | Valencia | heavy tails, infinite moments, rain | exists, [Fréchet](#xev-frechet) |
| 4.4 | Weibull: a tail with an end point (ξ < 0) | noun | `WeibullType3GEVD` (model) | Seville | bounded tails, the upper end point | exists, [Weibull](#xev-weibull) |
| 4.5 ★ | Return levels and periods, with error bars | verb | `gev_return_level` (primitive) | Seville | return levels, return periods, the delta method, posteriors | exists, [return levels](#xev-return-levels) |

(xev-ch5)=
### 5 · Exceedances and the GPD

**Level 2 · noun.** The law that exceedances follow.

**ELI5.** Keeping only one winner per year throws away other big days. If you keep every value above a high line, the amount by which each one passes the line follows its own simple pattern. The hard part is choosing the line: too low and you mix in ordinary days, too high and you have almost nothing left.

**What it is.** The first notebook fits a generalised Pareto distribution (GPD) to exceedances of daily rain in Valencia. The second chooses the threshold with the mean residual life plot and the stability of the fitted parameters. The third turns the rate of exceedances and the GPD into return levels. The fourth writes maxima and exceedances as one point process with one likelihood.

**The essence.** Above a high enough threshold, the excess is a GPD with the same shape as the GEV.

**Objectives.** By the end of the chapter you can:

- fit a GPD to exceedances;
- choose a threshold with diagnostic plots;
- compute return levels from a rate and a tail.

**Symbols.** $\tilde{\sigma}$ is the GPD scale, $\zeta_u$ the probability of exceeding $u$, and $n_y$ the number of observations per year.

**Key equations**

- GPD: $P(X - u > x \mid X > u) = \left( 1 + \xi \frac{x}{\tilde{\sigma}} \right)^{-1/\xi}$
- Mean residual life: $E[X - u \mid X > u] = \frac{\tilde{\sigma}_u}{1 - \xi}$, linear in $u$ where the GPD holds
- $T$-year level: $z_T = u + \frac{\tilde{\sigma}}{\xi} \left[ (T n_y \zeta_u)^{\xi} - 1 \right]$

**Under the hood.** `pyrox_xtreme.distributions.GeneralizedParetoDistribution` is the likelihood, with `conditional_excess_mean`, `threshold_stability_plot_data` and `hill_plot_data`, and `pyrox_xtreme.primitives` holds `gpd_log_prob`, `gpd_return_level` and `expected_exceedances`. `gev_point_process_log_prob` is the likelihood of the fourth, for storms and quiet days together.

**Read more.** [The GPD](notebooks/evt_gpd_pot.ipynb).

**Where it breaks.** Make a tail with $\xi = 0.1$ above the 95th percentile and an ordinary bulk below it, and fit a GPD at three thresholds. At the 80th percentile the fit says $\xi = 0.13 \pm 0.02$, precise and wrong; at the 95th, $0.10 \pm 0.04$; at the 99th, $0.08 \pm 0.08$, right on average but four times as uncertain.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 ★ | The GPD on peaks over a threshold | noun | `GeneralizedParetoDistribution` (model) | Valencia | exceedances, the GPD, its shape and scale | exists, [the GPD](#xev-gpd) |
| 5.2 ★ | Picking the threshold: mean residual life | verb | `GeneralizedParetoDistribution` (model) | Valencia | mean residual life, parameter stability, the bias–variance trade | exists, [picking the threshold](#xev-picking-threshold) |
| 5.3 | Return levels from a rate and a tail | verb | `gpd_return_level` (primitive) | Valencia | exceedance rates, tails, N-year levels | exists, [a rate and a tail](#xev-rate-and-tail) |
| 5.4 | One model for both: the Poisson–GEV | noun | `gev_point_process_log_prob` (primitive) | Valencia | the point-process view of extremes, one likelihood | exists, [the Poisson–GEV](#xev-poisson-gev) |

(xev-ch6)=
### 6 · Fitting and checking

**Level 2 · verb.** Fit the law to a record, and check the fit.

**ELI5.** With only thirty yearly winners, the shape of the tail is hard to pin down, and a computer will sometimes give you a wild answer that fits those thirty points well and predicts nonsense. You can steady it by saying what shapes are believable before you look, and you should always draw pictures to see whether the fit agrees with the data.

**What it is.** The first notebook fits by maximum likelihood with JAX: gradients, the Hessian and standard errors. The second fits a Bayesian GEV in NumPyro, with a prior on the shape that rules out absurd tails. The third draws QQ, PP and return-level plots, and shows what a bad fit looks like. The fourth fits by L-moments, which behave better on short records.

**The essence.** With a few decades of data the shape is barely identified, so a prior on $\xi$ is information, not decoration.

**Objectives.** By the end of the chapter you can:

- fit a GEV by maximum likelihood and get standard errors from the Hessian;
- fit a Bayesian GEV with a sensible prior on $\xi$;
- read diagnostic plots.

**Symbols.** $\ell(\boldsymbol{\theta})$ is the log-likelihood of the parameters $\boldsymbol{\theta} = (\mu, \sigma, \xi)$.

**Key equations**

- Standard errors: $\mathrm{Cov}(\hat{\boldsymbol{\theta}}) \approx \left[ -\nabla^2 \ell(\hat{\boldsymbol{\theta}}) \right]^{-1}$
- A common prior keeps the shape in a plausible range, for example $\xi \sim \mathcal{N}(0, 0.2^2)$

**Under the hood.** `pyrox_xtreme.primitives.gev_log_prob` is differentiated with `jax.grad` and `jax.hessian`, NumPyro's NUTS samples the Bayesian fit, and `pyrox_xtreme.primitives.gev_icdf` gives the quantiles for the plots. `pyrox_xtreme.primitives.gev_fit_l_moments` fits by L-moments.

**Read more.** [Maximum likelihood](#xev-likelihood), [priors on the shape](#xev-shape-prior), [diagnostic plots](#xev-diagnostic-plots), [L-moments](#xev-l-moments), [GEV on block maxima](notebooks/evt_gevd_block_maxima.ipynb) and [a GEV at one station](tutorials/spatial_extremes/01_evt_foundations/02_gev_one_station.ipynb).

**Where it breaks.** Fit a GEV by maximum likelihood to records with a true shape of 0.1. With 20 years the fitted shape has a standard deviation of 0.24, and 19% of fits give a shape above 0.4 or below −0.2; with 30 years, 0.18 and 9%; with 50 years, 0.13 and 2%.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 6.1 ★ | Maximum likelihood with JAX | adverb | `gev_log_prob` (primitive) | Seville | likelihoods, gradients, the Hessian, standard errors | exists, [maximum likelihood](#xev-likelihood) |
| 6.2 ★ | A Bayesian GEV in NumPyro: priors on ξ | adverb | `GeneralizedExtremeValueDistribution` (model) | Seville | priors on the shape, MCMC, posterior return levels | exists, [priors on the shape](#xev-shape-prior) |
| 6.3 | QQ, PP and return-level plots | verb | `gev_icdf` (primitive) | Seville | diagnostic plots, what a bad fit looks like | exists, [diagnostic plots](#xev-diagnostic-plots) |
| 6.4 | L-moments for short records | adverb | `gev_fit_l_moments` (primitive) | Seville | L-moments, probability-weighted moments, short records | exists, [L-moments](#xev-l-moments) |

(xev-part-4)=
## Part IV · Covariates and trends

*How do the odds change with the climate?*

**What it is.** A return level computed from the last century assumes the climate stood still, and it didn't. This part lets the GEV parameters move with covariates (global warming, the North Atlantic Oscillation, El Niño, the season), puts priors on the shape of the change, and turns a changing distribution into statements about attribution and records.

**The essence.** A non-stationary GEV is a regression in which the response is a distribution.

**Objectives.** By the end of the part you can:

- put covariates in the GEV parameters and choose among them honestly;
- put linear, spline and Gaussian-process priors on a trend;
- compute probability ratios, changes in intensity and expected records.

(xev-ch7)=
### 7 · Covariates

**Level 2 · noun.** The covariates that move the parameters.

**ELI5.** Hot summers are more likely in a warmer world, and wet winters in Spain are more likely when the winds over the Atlantic blow a certain way. If you know those drivers, you can say how likely a record is this year rather than in an average year. But if you try enough drivers, one will look important by pure luck.

**What it is.** The first notebook uses the global mean surface temperature (GMST) as a covariate in the GEV location of Iberian stations. The second uses the North Atlantic Oscillation (NAO) for winter rain. The third tries far-away drivers, El Niño–Southern Oscillation (ENSO) and the Atlantic Multidecadal Oscillation (AMO), with lags. The fourth puts seasonal harmonics in the parameters of monthly maxima. The fifth compares models with LOO and WAIC, and shows how fishing for covariates fools them. The sixth takes a driver from next door, the sea off València, asks how much one gauge could ever say about it, and then asks the whole coast.

**The essence.** A covariate earns its place out of sample, not in the fit.

**Objectives.** By the end of the chapter you can:

- link GEV parameters to covariates;
- add seasonal harmonics;
- compare models without leaking the test data into the choice;
- tell "no effect" from "a record too short to see it", and borrow the answer from the neighbours.

**Symbols.** $\beta$ are regression coefficients and $x_t$ the covariates in year $t$.

**Key equations**

- Location with a covariate: $\mu_t = \beta_0 + \beta_1 \mathrm{GMST}_t$
- Scale through a log link: $\log \sigma_t = \gamma_0 + \gamma_1 x_t$
- One factor on location and scale: $(\mu_t, \sigma_t) = (\mu, \sigma)\, e^{\beta x_t}$
- Seasonal harmonics: $\mu_m = \beta_0 + \sum_{k} \left[ a_k \cos \frac{2 \pi k m}{12} + b_k \sin \frac{2 \pi k m}{12} \right]$

**Under the hood.** `pyrox_xtreme.primitives.design_matrix` builds the covariate design and `assemble_nonstationary_gev_fields` turns it into parameters, `pyrox_xtreme.simulations.generate_gmst_trajectory` makes a synthetic GMST to test on, and NumPyro's model comparison tools give LOO and WAIC.

**Read more.** [A parametric trend](notebooks/evt_nonstat_parametric.ipynb) and [non-stationary stations](tutorials/spatial_extremes/04_nonstationary/10_nonstationary_parametric.ipynb).

**Where it breaks.** Give 60 years of maxima with no link to anything 20 random indices to choose from, and test each with a likelihood-ratio test at the 5% level. In 62% of trials at least one index looks significant, which is what twenty tries at 5% give.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 7.1 ★ | Global warming (GMST) as a covariate | noun | `GeneralizedExtremeValueDistribution` (model) | Iberia | GMST, a linear link, scaling with warming | exists, [the globe in the location of a GEV](#xev-warming) |
| 7.2 ★ | Circulation: the NAO and winter rain | noun | `design_matrix` (setup) | Iberia | the NAO, winter rain, a covariate in the location | exists, [a design matrix, and any winter against a known one](#xev-nao-rain) |
| 7.3 | ENSO and the AMO: far-away drivers | noun | `design_matrix` (setup) | Iberia | teleconnections, lags, ENSO, the AMO | exists, [far-away drivers, and what a search costs](#xev-far-drivers) |
| 7.4 | Seasons as harmonics in the parameters | noun | `design_matrix` (setup) | Valencia | harmonics, seasonal parameters, monthly maxima | exists, [seasons as waves in the parameters](#xev-harmonics) |
| 7.5 | Which covariates? LOO, WAIC and leakage | verb | — | Iberia | model comparison, LOO, WAIC, fishing for covariates | exists, [LOO and WAIC, and two ways to leak](#xev-which-covariates) |
| 7.6 | The sea next door: a local driver | noun | `gev_log_prob` (primitive) | Valencia | sea surface temperature, what one gauge can see, borrowing an effect, one storm counted twice | exists, [a warm sea off València and its heaviest rain](#xev-local-sea) |

(xev-ch8)=
### 8 · Priors on the trend

**Level 2 · noun.** The trend in the parameters, and the prior you put on it.

**ELI5.** You know the extremes are changing, but not how: in a straight line, smoothly up and down, or in jumps. Each way of drawing the change is a guess about its shape, and the guesses agree where you have data and disagree a lot about the future.

**What it is.** The first notebook puts a linear trend in the location. The second uses P-splines, smooth curves with a penalty on roughness. The third puts a Gaussian process in time on the location. The fourth lets location, scale and shape all move, with link functions that keep them valid. The fifth computes return levels that change year by year, and the design life level for a structure built today.

**The essence.** The prior on the trend decides the extrapolation, and the data say almost nothing about it.

**Objectives.** By the end of the chapter you can:

- fit linear, spline and GP trends in a GEV;
- let several parameters move at once;
- compute year-by-year return levels.

**Symbols.** $f(t)$ is the trend, $k(t, t')$ a kernel and $\ell$ its lengthscale.

**Key equations**

- Trend in the location: $\mu_t = \mu_0 + f(t)$, with $f \sim \mathcal{GP}(0, k)$
- Effective return level: $z_T(t)$ solves $F_t(z_T(t)) = 1 - 1/T$ with the parameters of year $t$

**Under the hood.** `pyrox_xtreme.primitives.assemble_nonstationary_gev_fields` and `nonstationary_return_level` handle the moving parameters, and `pyrox_gp.GPPrior` with `pyrox_gp.Matern` puts the GP on the trend.

**Read more.** [One trend in the extremes, four priors](../four_priors.md), [P-splines](notebooks/evt_nonstat_splines.ipynb) and [a GP trend at many stations](tutorials/spatial_extremes/04_nonstationary/12_nonstationary_gp.ipynb).

**Where it breaks.** Fit a Gaussian process with a 20-year lengthscale to 75 years of a trend that rises 0.02 per year. In the last year of data it gives +0.69 against the true +0.74. Ten years later it says +0.47 against +0.94, twenty years later +0.10 against +1.14: beyond the data, a stationary GP falls back to its mean.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 8.1 ★ | A linear trend in the location | noun | `GeneralizedExtremeValueDistribution` (model) | Seville | a linear trend, its prior, its posterior | exists, [a linear trend](#xev-linear-trend) |
| 8.2 | P-splines | noun | `GeneralizedExtremeValueDistribution` (model) | Seville | B-splines, difference penalties, smooth trends | exists, [P-splines](#xev-splines) |
| 8.3 ★ | A GP in time on the location | noun | `GPPrior` (model) | Seville | a GP prior on the trend, lengthscales, extrapolation | exists, [a GP trend](#xev-gp-trend) |
| 8.4 | Location, scale and shape all moving | noun | `assemble_nonstationary_gev_fields` (setup) | Iberia | non-stationary parameters, link functions | exists, [all three moving](#xev-all-moving) |
| 8.5 | Return levels that change year by year | verb | `nonstationary_return_level` (primitive) | Iberia | effective return levels, design life levels | exists, [moving return levels](#xev-moving-levels) |

(xev-ch9)=
### 9 · Attribution and records

**Level 2 · verb.** Compare two climates, and count records.

**ELI5.** After a record heatwave, people ask whether climate change made it more likely, and by how much. You can answer by comparing the odds of that heat in today's climate and in a climate without the warming. And records themselves tell a story: without any change, they get rarer every year, so too many of them is a sign of change.

**What it is.** The first notebook computes the probability ratio and the fraction of attributable risk of an event from a GEV that moves with GMST. The second computes how much more intense the event of a given return period has become. The third counts records, and compares the count with what an unchanging climate would give.

**The essence.** Attribution compares two climates in one fitted model, so its error bars come from that model.

**Objectives.** By the end of the chapter you can:

- compute a probability ratio and its uncertainty;
- compute the change in a return level;
- test a series for too many records.

**Symbols.** $p_1$ and $p_0$ are the probabilities of exceeding the event in the factual and counterfactual climates.

**Key equations**

- Probability ratio: $\mathrm{PR} = p_1 / p_0$, and fraction of attributable risk $\mathrm{FAR} = 1 - 1/\mathrm{PR}$
- Expected records in $n$ independent years with no change: $\sum_{k = 1}^{n} 1/k$

**Under the hood.** `pyrox_xtreme.primitives.nonstationary_return_period` gives the return period in each climate, and `nonstationary_return_level` the change in intensity.

**Read more.** [A parametric trend](notebooks/evt_nonstat_parametric.ipynb).

**Where it breaks.** Count records in 40 years. With no change, the average is 4.26, as theory says (4.28); with a warming of 0.03 standard deviations per year, it is 5.46. One extra record in 40 years is the whole signal, so a single series cannot tell the two apart, and attribution needs a model, not a count.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 9.1 ★ | How much more likely? The probability ratio | verb | `nonstationary_return_period` (primitive) | Iberia | probability ratio, the fraction of attributable risk, counterfactual climates | exists, [the probability ratio](#xev-probability-ratio) |
| 9.2 | How much more intense? Return-level change | verb | `nonstationary_return_level` (primitive) | Iberia | changes in return levels, intensity | exists, [the change in intensity](#xev-intensity) |
| 9.3 | Records: how often a record should fall | verb | — | Seville | record counts, records under a trend | exists, [records](#xev-records) |

(xev-part-5)=
## Part V · Dynamical extremes

*What if the extremes follow a state that evolves?*

**What it is.** A trend is a curve chosen once; a dynamical model is a state that evolves from year to year and is learned as the data arrive. This part writes the GEV parameters as state-space models and as solutions of differential equations.

**The essence.** A state-space model turns a trend into something you can filter and forecast.

**Objectives.** By the end of the part you can:

- put a random walk or a Markov GP in the GEV location;
- filter return levels as new years arrive;
- drive the location with an ODE, learned or physical.

(xev-ch10)=
### 10 · State-space extremes

**Level 2 · noun.** The trend as a hidden state that moves in time.

**ELI5.** Think of the usual hottest day as a boat drifting slowly on the sea. Each year you see one splash near the boat, the year's hottest day, and from the splashes you work out where the boat is and where it is heading. A new splash moves your guess a little; it doesn't start you over.

**What it is.** The first notebook puts a random walk in the GEV location. The second puts a Matérn Markov GP in the location and smooths it with a Kalman-style method. The third filters the return level forward, so each new year updates it. The fourth splits the location of many stations into a regional signal and local departures.

**The essence.** A random walk lets the location go anywhere slowly, and the innovation variance says how slowly.

**Objectives.** By the end of the chapter you can:

- fit a GEV with a random-walk or Markov GP location;
- filter and forecast return levels;
- separate a regional signal from local departures.

**Symbols.** $\eta_t$ is the latent location, $q$ the innovation variance, and $\mathbf{A}$ and $\mathbf{Q}$ the transition and noise of a Markov GP.

**Key equations**

- Random walk: $\eta_t = \eta_{t-1} + \epsilon_t$, with $\epsilon_t \sim \mathcal{N}(0, q)$, and $y_t \sim \mathrm{GEV}(\eta_t, \sigma, \xi)$
- Markov GP: $\mathbf{s}_t = \mathbf{A} \mathbf{s}_{t-1} + \boldsymbol{\epsilon}_t$, with $\boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{Q})$ and $\eta_t = \mathbf{h}^\top \mathbf{s}_t$

**Under the hood.** `pyrox_lgm.RW1` and `pyrox_lgm.lgm_factor` give the random-walk prior inside a NumPyro model, and `pyrox_ssm.MarkovGPPrior`, `MaternSDE`, `markov_gp_factor`, `LaplaceMarkovInference` and `SharedPlusSiteMarkovGPPrior` give the Markov GP. `pyrox.likelihoods.DistLikelihood` wraps the GEV of `pyrox_xtreme.distributions` as the observation model, so the Markov GP is fitted by Laplace, posterior linearisation or expectation propagation, and the same model can also be sampled with NumPyro.

**Read more.** [Markov GPs with non-Gaussian likelihoods](#gp-state-space-sites), [a shared signal plus sites](../notebooks/06_state_space/04_ssm_shared_plus_site.ipynb) and [MCMC with INLA](../notebooks/11_sites/00_lgm_mcmc_inla.ipynb).

**Where it breaks.** Let the location of 60 years of maxima drift as a random walk with steps of 0.15 scale units, and fit a stationary GEV. Its 100-year level for the last year is off by a median of 0.60 scale units, and by 1.69 in one record of ten.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 10.1 ★ | A random walk in the GEV location | noun | `RW1` (structure) | Seville | random walks, state-space priors, smoothing | exists, [a walk](#xev-random-walk) |
| 10.2 | A Markov GP with a GEV likelihood | noun | `MarkovGPPrior` (model) | Seville | SDE kernels, Kalman smoothing, non-Gaussian sites | exists, [every month](#xev-markov-gp) |
| 10.3 | Filtering return levels as years arrive | verb | — | Seville | filtering, forecasts, updating return levels | exists, [a bank of filters](#xev-filtering) |
| 10.4 | A regional signal plus local departures | noun | `SharedPlusSiteMarkovGPPrior` (model) | Iberia | a shared process, site departures | exists, [36 stations with one climate](#xev-region) |

(xev-ch11)=
### 11 · ODE-driven extremes

**Level 2 · noun.** The trend as the solution of an equation.

**ELI5.** The climate warms because of what we add to the air, and it warms with a delay, like a pot on a stove. If you write down that delay as an equation, the hottest days follow the equation instead of a curve you drew by hand. But a few decades of yearly winners are not enough to tell how long the delay is.

**What it is.** The first notebook learns a smooth trend with a neural ODE. The second drives the location with a one-box energy-balance model forced by the radiative forcing. The third shares one latent ODE among many stations, each with its own loading.

**The essence.** An ODE gives the trend a mechanism, and the mechanism needs data on its own time scale.

**Objectives.** By the end of the chapter you can:

- put a neural ODE trend in a GEV;
- drive a GEV with an energy-balance model;
- share a latent ODE across stations.

**Symbols.** $T(t)$ is the temperature response, $F(t)$ the forcing, $C$ the heat capacity, $\lambda_f$ the feedback parameter, and $\tau_r = C / \lambda_f$ the response time.

**Key equations**

- Energy balance: $C \frac{\mathrm{d}T}{\mathrm{d}t} = F(t) - \lambda_f T$
- Location: $\mu_t = \mu_0 + \beta T(t)$

**Under the hood.** `pyrox_xtreme.primitives.assemble_nonstationary_gev_fields` takes the trend, and the ODEs are solved with diffrax.

**Read more.** [A neural ODE trend](notebooks/evt_nonstat_neural_ode.ipynb) and [ODE trends at many stations](tutorials/spatial_extremes/04_nonstationary/11_nonstationary_ode.ipynb).

**Where it breaks.** Drive 70 annual maxima with an energy-balance response whose true response time is 8 years, under a ramping forcing. The 95% profile interval of the response time covers every value we tried, from 1 to 60 years: the maxima fix the size of the response but not its delay.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 11.1 | A trend from a neural ODE | noun | `GeneralizedExtremeValueDistribution` (model) | Iberia | neural ODEs, smooth trends | exists, [a neural ODE](#xev-neural-ode) |
| 11.2 | An energy-balance ODE drives the location | noun | `assemble_nonstationary_gev_fields` (setup) | Iberia | energy balance, forcing, response time | exists, [an energy balance](#xev-energy-balance) |
| 11.3 | One latent ODE shared by many stations | noun | `assemble_nonstationary_gev_fields` (setup) | Iberia | a shared latent ODE, station loadings | exists, [one ODE for many stations](#xev-shared-ode) |

(xev-part-6)=
## Part VI · Extremes in space

*How do extremes vary from place to place, and do they happen together?*

**What it is.** One station has too few extremes to learn a tail, but its neighbours have similar ones. This part pools stations, puts Gaussian processes on the GEV parameters across space, and then asks a different question: whether extremes at two places happen at the same time.

**The essence.** Share strength across space for the margins, and model the dependence separately.

**Objectives.** By the end of the part you can:

- pool stations with a hierarchical GEV;
- map GEV parameters and return levels with spatial GPs;
- measure and model joint extremes.

(xev-ch12)=
### 12 · Many stations

**Level 2 · noun.** The parameters of many stations, and what they share.

**ELI5.** Each town has only a few decades of records, so each town's guess about its own tail is shaky. But nearby towns have similar weather, so if they share what they learn, each guess gets much better.

**What it is.** The first tutorial fits the wettest day of the year at 110 Iberian stations, each on its own, and shows how much of the map of the shape is luck. The second draws the location, the relative spread and the shape of all stations from one group, and lets the data say how alike they are.

**The essence.** Pool the parameter that is hardest to learn, usually the shape.

**Objectives.** By the end of the chapter you can:

- fit many stations independently, and say which of their maps would come back;
- fit a hierarchical GEV and read its shrinkage;
- find the places where one group is too few.

**Symbols.** $j$ indexes stations, and $\bar{\mu}$ and $\tau_\mu$ are the centre and spread of the station locations in the group ($\bar{\xi}$ and $\tau_\xi$ for the shapes).

**Key equations**

- Hierarchy: $\log \mu_j \sim \mathcal{N}(\log \bar{\mu}, \tau_\mu^2)$, $\xi_j \sim \mathcal{N}(\bar{\xi}, \tau_\xi^2)$, and $y_{jn} \sim \mathrm{GEV}(\mu_j, \sigma_j, \xi_j)$

**Under the hood.** NumPyro plates hold the stations, and `pyrox_xtreme.distributions.GeneralizedExtremeValueDistribution` is the likelihood.

**Read more.** [Independent stations](tutorials/spatial_extremes/02_pooling/04_many_stations_independent.ipynb), [Laplace at many stations](tutorials/spatial_extremes/02_pooling/04_many_stations_laplace.ipynb) and [hierarchical pooling](tutorials/spatial_extremes/02_pooling/05_hierarchical_pooling.ipynb).

**Where it breaks.** Fit the shape from one station with 30 years, and its standard deviation is 0.18. Pool 20 stations that share the shape, and it is 0.03. On its own, one station cannot tell a light tail from a heavy one.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 12.1 ★ | One station at a time, and the noise | noun | `GeneralizedExtremeValueDistribution` (model) | Iberia | independent fits, noisy shapes | exists, [110 stations, one by one](#xev-one-by-one) |
| 12.2 ★ | Pooling: a hierarchical GEV | noun | `GeneralizedExtremeValueDistribution` (model) | Iberia | partial pooling, shared shape, Laplace | exists, [110 stations in a group](#xev-pooling) |

(xev-ch13)=
### 13 · Spatial GPs on the parameters

**Level 2 · noun.** The parameters as fields in space.

**ELI5.** Between weather stations there are places with no records at all, and you still want to know their risk. A smooth map that bends to pass near each station lets you guess in between, and says how sure it is. But mountains change the weather fast, so the map has to know about height too.

**What it is.** The first notebook puts a Gaussian process over space on the GEV location. The second puts GPs on location, scale and shape, and asks which of them the data can identify. The third adds covariates in space: height, distance to the coast and land cover, in the Alps. The fourth maps return levels with their uncertainty. The fifth adds a trend at every place, so the field changes in space and time. The sixth scales to many stations with random features and sparse GPs. The seventh asks which way each hillside faces, and lets every region have its own rainy wind.

**The essence.** A spatial GP interpolates what covariates leave unexplained, so give it the covariates first.

**Objectives.** By the end of the chapter you can:

- put a GP on one or more GEV parameters;
- add spatial covariates to the mean;
- map return levels and scale to many stations;
- tell a feature that does nothing from one whose effect changes sign from place to place.

**Symbols.** $s_j$ is the position of station $j$, and $h(s)$ its height.

**Key equations**

- Location field: $\mu(s) = \beta_0 + \beta_1 h(s) + g(s)$, with $g \sim \mathcal{GP}(0, k)$
- An effect that is a field: $\mu(s) = m(s) + \mathbf{w}(s) \cdot \nabla h(s)$, with $w_x, w_y \sim \mathcal{GP}(0, k_w)$
- Random features: $g(s) \approx \boldsymbol{\phi}(s)^\top \mathbf{w}$, with $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$

**Under the hood.** `pyrox_gp.GPPrior`, `pyrox_gp.Matern` and `pyrox_gp.gp_factor` hold the field, `pyrox_xtreme.primitives.pairwise_distances` builds distances, `pyrox_nn.RBFFourierFeatures` and `pyrox_nn.HSGPFeatures` give random and Hilbert-space features, and `pyrox_gp.SparseGPPrior` with `pyrox_gp.svgp_factor` gives the sparse GP.

**Read more.** [A GP primer](tutorials/spatial_extremes/02_pooling/06_gp_primer.ipynb), [a GP on the location](tutorials/spatial_extremes/03_spatial_gev/07_spatial_gp_mu.ipynb), [GPs on all three](tutorials/spatial_extremes/03_spatial_gev/09_spatial_gp_mu_sigma_xi.ipynb) and [the Gaussian-process series](../notebooks/tutorials.md).

**Where it breaks.** Let the location fall 6.5 °C per km of height over rough terrain, give 60 stations, and predict at 240 other places. A spatial GP without height has an error of 5.2 °C; the same GP with height in the mean has 0.23 °C. No lengthscale can follow terrain that changes faster than the stations are spaced.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 13.1 ★ | A GP on the location | noun | `GPPrior` (model) | Iberia | a GP over stations, kriging, lengthscales | exists, [110 stations and a map between them](#xev-gp-location) |
| 13.2 | GPs on location, scale and shape | noun | `GPPrior` (model) | Iberia | three latent fields, identifiability | exists, [which numbers earn a map](#xev-three-fields) |
| 13.3 | Covariates in space: height, coast, land | noun | — | Alps | elevation, distance to coast, a mean function | exists, [the Alps, with their height](#xev-space-covariates) |
| 13.4 | Return-level maps with uncertainty | verb | `gev_return_level` (primitive) | Iberia | return-level maps, posterior bands | exists, [return-level maps with their ranges, from draws of whole maps](#xev-level-maps) |
| 13.5 | Space and time: a spatial GP with a trend | noun | `GPPrior` (model) | Iberia | space-time fields, a trend in each place | exists, [each station with its own trend, and all of them on one map](#xev-space-time) |
| 13.6 | Many stations: random features, sparse GPs | noun | `RBFFourierFeatures` (structure) | Iberia | random Fourier features, inducing points | exists, [706 gauges, short records too](#xev-many-places) |
| 13.7 | Slope and facing: which side gets the rain | noun | — | Iberia | slope and aspect, a coefficient that is a field, the lift of the wind | exists, [the wet side and the dry side of a mountain](#xev-hillsides) |

(xev-ch14)=
### 14 · Extremes that happen together

**Level 2 · noun.** The dependence between extremes, apart from each one's own law.

**ELI5.** If a flood hits two towns on the same day, insurance pays twice at once, so you need to know whether extremes come together. Some ways of linking two places say that the very biggest events are almost never shared, even when ordinary days are. That is fine for some weather and badly wrong for other weather.

**What it is.** The first notebook measures tail dependence between two stations with $\chi$ and $\bar{\chi}$. The second links stations with a Gaussian copula, and shows where it fails. The third models extremes that happen together with max-stable processes. The fourth looks at compound events, hot and dry at once, and their joint return periods. The fifth learns the joint distribution of two stations' maxima with a normalising flow. The sixth puts a heavy-tailed base under a flow, so that its tail is not light by construction.

**The essence.** A Gaussian link makes the largest extremes independent, whatever its correlation.

**Objectives.** By the end of the chapter you can:

- estimate $\chi$ and $\bar{\chi}$;
- say when a Gaussian copula is enough;
- fit a flow to joint maxima with a tail that can be heavy.

**Symbols.** $U$ and $V$ are the values of two stations on the uniform scale, and $q$ a probability level.

**Key equations**

- Tail dependence: $\chi = \lim_{q \to 1} P(V > q \mid U > q)$
- For a Gaussian copula with correlation $\rho < 1$, $\chi = 0$, while $\bar{\chi} = \rho$
- A flow: $\mathbf{y} = g_{\boldsymbol{\theta}}(\mathbf{z})$, with density $p(\mathbf{y}) = p_z(g^{-1}(\mathbf{y})) \left| \det \frac{\partial g^{-1}}{\partial \mathbf{y}} \right|$

**Under the hood.** `pyrox_xtreme.primitives.two_range_correlation` gives the Gaussian-copula correlation across sites, and `pyrox_flows.flow_to_numpyro` and `pyrox_flows.NumpyroBase` turn a flow with any NumPyro base, a generalised Pareto one included, into a NumPyro distribution. `tail_dependence` estimates $\chi$ and $\bar{\chi}$ of all pairs of stations, and `max_stable_pairwise_log_prob` is the likelihood of the Schlather and Brown–Resnick processes. Making up networks from a max-stable process is not in the library yet; the page of 14.3 has it in its code.

**Read more.** [The pyrox-xtreme overview](extremes.md) and [interop with NumPyro](interop.md).

**Where it breaks.** Link two stations with a Gaussian copula of correlation 0.7. The chance that one exceeds its level given that the other does is 0.47 at the 90th percentile, 0.27 at the 99th, and 0.16 at the 99.9th, falling towards zero. A Gumbel copula with the same rank correlation keeps it at 0.58 at every level, so the choice of link decides whether the 1000-year floods come together. And neither has to be right: the wet autumn days of Spain let go of each other faster than the Gaussian link that fits their 1-in-10 days.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 14.1 | Tail dependence: χ and χ̄ | noun | `tail_dependence` (primitive) | Iberia | joint exceedances, asymptotic dependence | exists, [hot days and wet days](#xev-tail-dependence) |
| 14.2 | A Gaussian copula, and where it fails | noun | `two_range_correlation` (primitive) | Iberia | Gaussian copulas, asymptotic independence | exists, [67 stations at once](#xev-gaussian-copula) |
| 14.3 | Max-stable processes | noun | `max_stable_pairwise_log_prob` (primitive) | Iberia | max-stable processes, spatial extremes together | exists, [the highest storm wins](#xev-max-stable) |
| 14.4 | Compound events: hot and dry at once | noun | — | Iberia | bivariate extremes, joint return periods | exists, [Madrid, 2022](#xev-hot-and-dry) |
| 14.5 | A normalising flow for joint maxima | noun | `flow_to_numpyro` (setup) | Iberia | normalising flows, joint distributions of maxima | exists, [a flow against a formula](#xev-joint-flow) |
| 14.6 | Flows with heavy-tailed bases | noun | `NumpyroBase` (structure) | Valencia | heavy-tailed bases, tail behaviour of flows | exists, [four bases, one record](#xev-heavy-base) |

(xev-part-7)=
## Part VII · Events in time

*How often does it happen, and does one event make the next more likely?*

**What it is.** Some questions are about counts and timing, not sizes: how many storms in a winter, how long until the next eruption, how many aftershocks this week. This part models event times as point processes, from the memoryless Poisson process to rates that follow the season, covariates, hidden states and the history of events itself.

**The essence.** Everything about a point process follows from its intensity given the past.

**Objectives.** By the end of the part you can:

- fit homogeneous, inhomogeneous, renewal and Hawkes processes;
- put Gaussian processes, hidden regimes and ODEs in the intensity;
- check a fitted process with time rescaling.

(xev-ch15)=
### 15 · Poisson processes

**Level 2 · noun.** The rate of events that don't remember.

**ELI5.** Some events happen at random, like raindrops starting to fall on a roof: knowing when the last one fell tells you nothing about the next. If they come more often in some seasons, the rain just falls harder then. Other events have a rhythm, like a geyser that needs time to refill before it can erupt again.

**What it is.** The first notebook counts Atlantic hurricane landfalls with a homogeneous Poisson process: counts, gaps and return periods. The second lets the rate of heavy-rain days in Valencia follow the season. The third makes the rate of North Atlantic winter storms depend on the NAO. The fourth simulates by inversion and by thinning. The fifth fits a renewal process to Old Faithful's eruptions, whose gaps are not exponential.

**The essence.** A Poisson process has no memory, so all its structure must be in the rate.

**Objectives.** By the end of the chapter you can:

- fit homogeneous and inhomogeneous Poisson processes;
- put covariates in a rate;
- simulate a process, and fit a renewal process.

**Symbols.** $K$ is the number of events in $[0, \tau]$.

**Key equations**

- Log-likelihood: $\log p(t_1, \ldots, t_K) = \sum_{k = 1}^{K} \log \lambda(t_k) - \int_0^\tau \lambda(t) \mathrm{d}t$
- Counts: $N(a, b) \sim \mathrm{Poisson}\left( \int_a^b \lambda(t) \mathrm{d}t \right)$
- Covariates: $\log \lambda(t) = \beta_0 + \boldsymbol{\beta}^\top x_t$

**Under the hood.** `pyrox_xtreme.point_processes.operators` holds `HomogeneousPoissonProcess`, `InhomogeneousPoissonProcess` and `RenewalProcess`, and `pyrox_xtreme.point_processes.primitives` holds `hpp_return_period`, `ipp_log_prob`, `ipp_sample_inversion`, `ipp_sample_thinning` and `renewal_log_prob`.

**Read more.** [Poisson](notebooks/hpp_from_scratch_and_numpyro.ipynb), [inhomogeneous Poisson](notebooks/ipp_from_scratch_and_numpyro.ipynb), [renewal](notebooks/renewal_from_scratch_and_numpyro.ipynb) and [thinning](notebooks/thinning_from_scratch_and_numpyro.ipynb).

**Where it breaks.** Valencia has 2.6 storms of 30 mm or more a year, and their rate peaks in early October. The seasonal model gives a 41% chance of at least one in October and 5% in July. A constant rate gives 20% for both, so it is wrong in both directions.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 15.1 ★ | Homogeneous Poisson: counts and gaps | noun | `HomogeneousPoissonProcess` (model) | Atlantic hurricanes | counts, gaps, the exponential, return periods | exists, [counts and gaps](#xev-homogeneous-poisson) |
| 15.2 ★ | Inhomogeneous Poisson: a seasonal rate | noun | `InhomogeneousPoissonProcess` (model) | Valencia | a seasonal rate, the cumulative intensity | exists, [a seasonal rate](#xev-seasonal-poisson) |
| 15.3 | A rate with covariates: NAO and storms | noun | `InhomogeneousPoissonProcess` (model) | North Atlantic storms | a log-linear rate, the NAO | exists, [a rate with covariates](#xev-covariate-poisson) |
| 15.4 | Sampling by inversion and by thinning | verb | `ipp_sample_thinning` (primitive) | Valencia | inversion, thinning, simulation | exists, [inversion and thinning](#xev-poisson-sampling) |
| 15.5 | Renewal: gaps that are not exponential | noun | `RenewalProcess` (model) | Old Faithful | renewal processes, gamma and Weibull gaps | exists, [gaps with their own law](#xev-renewal) |

(xev-ch16)=
### 16 · Self-exciting events (Hawkes)

**Level 2 · noun.** The rate of events that trigger more events.

**ELI5.** A big earthquake shakes the ground, and for days afterwards smaller ones follow, each able to start its own little family. Events like these are not random: one makes the next more likely for a while. If you treat them as random, you will be surprised by bursts that were bound to happen.

**What it is.** The first notebook fits a Hawkes process with an exponential kernel to the 2016 Central Italy sequence. The second compares kernels: exponential, power law (Omori's law) and general. The third fits a Bayesian Hawkes and reads its branching ratio, the mean number of events each event triggers. The fourth lets the background rate move with covariates, so triggering and drivers are told apart.

**The essence.** The branching ratio says how much of the activity is triggered, and it must stay below one.

**Objectives.** By the end of the chapter you can:

- fit a Hawkes process with several kernels;
- estimate the branching ratio and its uncertainty;
- separate a moving background from triggering.

**Symbols.** $\mu_b$ is the background rate, $\phi$ the triggering kernel, and $n^\star = \int_0^\infty \phi(s) \mathrm{d}s$ the branching ratio.

**Key equations**

- Hawkes intensity: $\lambda(t \mid \mathcal{H}_t) = \mu_b + \sum_{t_k < t} \phi(t - t_k)$
- Exponential kernel: $\phi(s) = \alpha \beta e^{-\beta s}$, so $n^\star = \alpha$
- Omori–Utsu kernel: $\phi(s) = \frac{K}{(c + s)^p}$

**Under the hood.** `pyrox_xtreme.point_processes.operators` holds `ExponentialHawkes`, `ExponentialKernel` and `GeneralHawkesProcess`, and the primitives `exp_hawkes_log_prob`, `general_hawkes_log_prob` and `exp_hawkes_sample` compute and simulate them.

**Read more.** [Hawkes](notebooks/hawkes_from_scratch_and_numpyro.ipynb).

**Where it breaks.** Simulate a Hawkes process with a branching ratio of 0.6 and 1.75 events a week on average. It has at least five events in 11% of weeks; a Poisson process with the same mean has them in 3.3%. Ignore the triggering, and bursts look three times rarer than they are.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 16.1 ★ | Hawkes: events that trigger events | noun | `ExponentialHawkes` (model) | Central Italy 2016 | self-excitation, the exponential kernel, clusters | exists, [Hawkes](#xev-hawkes) |
| 16.2 | Kernels: exponential, power law, general | noun | `GeneralHawkesProcess` (model) | Central Italy 2016 | kernels, Omori's law, general Hawkes | exists, [kernels](#xev-kernels) |
| 16.3 | A Bayesian Hawkes and its branching ratio | adverb | `exp_hawkes_log_prob` (primitive) | Central Italy 2016 | priors, the branching ratio, stability | exists, [branching ratio](#xev-branching) |
| 16.4 | A background that moves with covariates | noun | — | Valencia | a covariate-driven background, triggering | exists, [moving background](#xev-drivers) |

(xev-ch17)=
### 17 · Latent intensities

**Level 2 · noun.** A rate that is itself random.

**ELI5.** Sometimes the rate of events goes up and down for reasons you can't see, like stormy and calm spells in the weather. You can't measure the hidden rate directly, but the events give it away: many of them mean the rate was high. A model with a hidden rate expects more surprises than a model with a fixed one.

**What it is.** The first notebook puts a Gaussian process on the log-intensity in time, a log-Gaussian Cox process. The second writes that GP as a Markov GP and smooths the counts with a Kalman-style method. The third switches between hidden regimes with a Markov-modulated Poisson process and its forward filter. The fourth lets a latent ODE drive the intensity. The fifth reads the intensity from the history of events with a learned encoder, a neural cousin of the Hawkes process.

**The essence.** A hidden rate makes counts overdispersed, and a Poisson model with the same mean is overconfident.

**Objectives.** By the end of the chapter you can:

- fit a Cox process with a GP or a Markov GP log-intensity;
- filter hidden regimes;
- put a latent ODE or a learned history encoder in the intensity.

**Symbols.** $g(t)$ is the latent log-intensity, $c_t$ the hidden regime, and $\mathbf{h}_t$ a summary of the history.

**Key equations**

- Cox process: $\lambda(t) = \exp(\beta_0 + g(t))$, with $g \sim \mathcal{GP}(0, k)$
- Markov-modulated: $\lambda(t) = \lambda_{c_t}$, where $c_t$ is a continuous-time Markov chain
- History encoder: $\lambda(t \mid \mathcal{H}_t) = \mathrm{softplus}(\mathbf{w}^\top \mathbf{h}_t)$, with $\mathbf{h}_t$ computed from the past events

**Under the hood.** `pyrox_gp.PoissonLikelihood` and `pyrox_gp.gp_factor` give the GP Cox process, `pyrox_ssm.ConditionedNonGaussMarkovGP` its Markov form, `pyrox_xtreme.point_processes.operators.MarkovModulatedPoisson` and `pyrox_xtreme.point_processes.primitives.mmpp_forward_filter` the regimes. `pyrox_xtreme.point_processes.operators.HistoryIntensityProcess` and `history_intensity_log_prob` score an intensity that is computed from the whole history, by a network or by anything else.

**Read more.** [A latent ODE intensity](notebooks/latent_ode_ipp.ipynb) and [Markov GPs with non-Gaussian likelihoods](#gp-state-space-sites).

**Where it breaks.** Let the log-rate of yearly counts follow a slow random process, with about 10 events a year. The variance of the counts is 3.8 times their mean, and 20 or more events happen in 7.5% of years. A Poisson model with the same mean gives that 0.28% of the time, 27 times too rarely.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 17.1 ★ | A GP intensity in time (a Cox process) | noun | `markov_gp_innovations_sample` (structure) | Valencia | log-Gaussian Cox processes, overdispersion | exists, [a Cox process](#xev-cox-process) |
| 17.2 | A Markov GP intensity: Kalman for counts | adverb | `ConditionedNonGaussMarkovGP` (model) | Valencia | a Markov GP log-rate, non-Gaussian smoothing | exists, [Kalman for counts](#xev-markov-intensity) |
| 17.3 | Regimes: a Markov-modulated Poisson | noun | `MarkovModulatedPoisson` (model) | Valencia | hidden regimes, the forward filter | exists, [a switch behind the rain](#xev-regimes) |
| 17.4 | A latent ODE intensity | noun | `ipp_log_prob` (primitive) | Valencia | latent ODEs, intensities | exists, [a latent ODE intensity](#xev-latent-ode) |
| 17.5 | An intensity read from the history | noun | `HistoryIntensityProcess` | Central Italy 2016 | history encoders, neural intensities | exists, [an intensity read from the history](#xev-history) |

(xev-ch18)=
### 18 · Is the model right?

**Level 2 · verb.** Check a fitted rate, and predict with it.

**ELI5.** If your model of when events happen is right, you can stretch and squeeze time until the events look perfectly random. If they still don't look random after that, the model missed something. But some tests look at the wrong thing and say "fine" when the model is wrong.

**What it is.** The first notebook checks a fitted process by time rescaling: the compensator, a KS test and a QQ plot of the rescaled gaps. The second predicts the next event and the count in the next window. The third computes the mean residual life of a varying rate: how long until the next event, from now. The fourth scores events against observed ones, with hits, misses and false alarms.

**The essence.** If the model is right, the compensator turns event times into a unit-rate Poisson process.

**Objectives.** By the end of the chapter you can:

- rescale time with the compensator and test the result;
- predict counts and the next event;
- score predicted events.

**Symbols.** $\Lambda(t_k)$ are the rescaled times.

**Key equations**

- Time rescaling: if the model is right, $\Lambda(t_k) - \Lambda(t_{k-1})$ are independent with an exponential distribution of mean 1
- Mean residual life: $m(t) = \int_t^\infty \exp\left( -\int_t^s \lambda(r) \mathrm{d}r \right) \mathrm{d}s$

**Under the hood.** `pyrox_xtreme.point_processes.primitives` holds `compensator_curve`, `ks_statistic_exp1`, `qq_exp1_quantiles`, `hpp_predict_count` and `ipp_predict_count`, and `pyrox_xtreme.point_processes.GoodnessOfFit` runs the checks. `ipp_mean_residual_life` gives the mean wait for a rate that changes.

**Read more.** [Hawkes](notebooks/hawkes_from_scratch_and_numpyro.ipynb) and [inhomogeneous Poisson](notebooks/ipp_from_scratch_and_numpyro.ipynb).

**Where it breaks.** Let the true rate swing by half its mean over the year, fit a constant rate, and test the rescaled gaps with KS. With 30 events the test rejects the wrong model in 2% of trials, with 100 in 3%, and with 300 in 8%. The gaps look exponential either way; it is their order in the year that gives the model away, so plot the compensator against time.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 18.1 ★ | Time rescaling: compensators, KS, QQ | verb | `ks_statistic_exp1` (primitive) | Central Italy 2016 | the compensator, time rescaling, KS and QQ plots | exists, [a clock for a rate](#xev-rescaling) |
| 18.2 | The next event and the count to come | verb | `hpp_predict_count` (primitive) | Atlantic hurricanes | predictive counts, the next event | exists, [the hurricanes still to come](#xev-next-event) |
| 18.3 | Mean residual life of a varying rate | verb | `ipp_mean_residual_life` (primitive) | Valencia | waiting time to the next event under a varying rate | exists, [how long until the next storm](#xev-waiting) |
| 18.4 | Event-level skill: hits, misses, false alarms | verb | `contingency_table` (diagnostix) | Valencia | contingency tables, event matching | exists, [hits, misses and false alarms](#xev-event-skill) |

(xev-part-8)=
## Part VIII · Marks, thinning and persistence

*How big was each event, and which ones did we see?*

**What it is.** Events carry sizes, such as an earthquake's magnitude or a methane plume's emission rate, and the sensors that record them miss some. This part models the sizes with the times, models detection as thinning, and follows a source that switches on and off between the revisits of a satellite.

**The essence.** What you detect is the process times the chance of seeing it, so model both or neither.

**Objectives.** By the end of the part you can:

- fit marked point processes and heavy-tailed marks;
- model detection that depends on the size of the event;
- estimate how often a source is on from irregular, cloudy revisits.

(xev-ch19)=
### 19 · Marks

**Level 2 · noun.** The sizes that come with the events.

**ELI5.** Some events come with a size: a plume of methane has a rate, a fire has an area. Often a few huge ones carry most of the total, like a handful of leaky sites emitting more than all the others together. Then the average size tells you little, and the biggest events matter most.

**What it is.** The first notebook fits a marked process to methane plumes over the Permian basin: when they happen and how large they are. The second lets the mark distribution change with time and with the wind, which hides the small plumes. The third learns the mark distribution with a normalising flow, and compares it with a mixture of normals.

**The essence.** With heavy-tailed marks, the total is decided by a few events.

**Objectives.** By the end of the chapter you can:

- fit times and marks together;
- let the marks change with time;
- fit a flow as a mark distribution.

**Symbols.** $f(m \mid t)$ is the mark density at time $t$.

**Key equations**

- Marked log-likelihood: $\sum_k \log \lambda(t_k) + \sum_k \log f(m_k \mid t_k) - \int_0^\tau \lambda(t) \mathrm{d}t$

**Under the hood.** `pyrox_xtreme.point_processes.operators.MarkedTemporalPointProcess` and the primitive `marks_log_prob` fit the marks, `pyrox_xtreme.point_processes.time_varying_marks` lets them move, and `pyrox_flows.flow_to_numpyro` makes a flow a mark distribution.

**Read more.** [Marked](notebooks/marked_from_scratch_and_numpyro.ipynb) and [interop with NumPyro](interop.md).

**Where it breaks.** Draw 200 emission rates from a generalised Pareto distribution. With $\xi = 0.3$ the largest 10 carry 29% of the total; with $\xi = 0.6$ they carry 42%. An estimate of the total from a sample that missed a few of the largest is far too low.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 19.1 ★ | Marked events: sizes that come with times | noun | `MarkedTemporalPointProcess` (model) | Permian basin | marks, emission rates, the joint likelihood | exists, [events with a size](#xev-marks) |
| 19.2 | Marks that change with time | noun | `time_varying_marks` (setup) | Permian basin | time-varying mark distributions, sizes that hide | exists, [when the sizes move](#xev-moving-marks) |
| 19.3 | A normalising flow for the marks | noun | `flow_to_numpyro` (setup) | Permian basin | flows as mark distributions | exists, [a flow for the sizes](#xev-flow-marks) |

(xev-ch20)=
### 20 · Seen and unseen: thinned sources

**Level 2 · noun.** The events you see, as part of the ones that happened.

**ELI5.** A satellite flies over an oil field once a day, but clouds hide it half the time, and small leaks are too faint to see. A leak can also stop and start again. If you count only what you saw, you'll think the field leaks less often and more strongly than it really does.

**What it is.** The first tutorial treats detection as thinning: each event is kept with a probability that depends on its size. The second models a source that switches on and off as a continuous-time hidden Markov chain, with held emission rates. The third turns overpass schedules and clouds into a retention function. The fourth filters many sources at once with a panel filter. The fifth estimates a source's state now from the history of its detections and non-detections.

**The essence.** A non-detection is data: it says the source was off, hidden, or too small.

**Objectives.** By the end of the chapter you can:

- fit a process with size-dependent detection;
- estimate how often a source is on, and for how long;
- filter many sources from irregular revisits.

**Symbols.** $\pi(m, t)$ is the chance of detecting an event of size $m$ at time $t$, $a$ and $b$ the rates of switching on and off, and $c_t$ the on–off state.

**Key equations**

- Thinned intensity: $\lambda_\text{obs}(t, m) = \pi(m, t) \lambda(t) f(m \mid t)$
- On share of an on–off source: $\frac{a}{a + b}$, with mean on spell $1/b$ and mean off spell $1/a$

**Under the hood.** `pyrox_xtreme.point_processes.operators` holds `ThinningProcess`, `AbstractRetention`, `ScheduleRetention`, `ProductRetention` and `OnOffRateSource`, and `pyrox_xtreme.point_processes` holds `time_varying_retention`; the primitives `thinning_retention_log_prob`, `retention_compensator` and `panel_forward_filter` fit and filter them.

**Read more.** [Thinning](notebooks/thinning_from_scratch_and_numpyro.ipynb) and [map methane from one overpass](../methane_overpass.md).

**Where it breaks.** Detect plumes with a chance of 50% at 500 kg h⁻¹ that rises with the rate. A third of the plumes are seen, and their mean rate is twice the true mean. For a source that is on 57% of the days, under daily overpasses with half of them cloudy and a 70% detection chance, detections per overpass say 18%, per clear overpass 37%, and only correcting for both gives 52%.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 20.1 ★ | Detection as thinning: small events vanish | noun | `ThinningProcess` (model) | Permian basin | detection probability, mark-dependent thinning | exists, [small leaks go unseen](#xev-detection); the older [thinning](notebooks/thinning_from_scratch_and_numpyro.ipynb) notebook has the general case |
| 20.2 ★ | An on–off source: persistence as a CT-HMM | noun | `OnOffRateSource` (model) | Permian basin | on–off sources, held rates, switching rates | exists, [a source that switches on and off](#xev-on-off) |
| 20.3 | Revisits: overpass schedules as retention | noun | `ScheduleRetention` (structure) | Permian basin | overpass schedules, clouds, retention | exists, [what the overpasses let through](#xev-overpasses) |
| 20.4 | Many sources: a panel filter | verb | `panel_forward_filter` (algorithm) | Permian basin | many sources, the panel forward filter | exists, [many sources at once](#xev-panel-filter) |
| 20.5 | Persistence from the history of detections | verb | — | Permian basin | filtering a source's state from its detections | exists, [is it on now?](#xev-is-it-on) |

(xev-part-9)=
## Part IX · Events in space and space-time

*Where do events happen, and do they spread?*

**What it is.** Fires, lightning and earthquakes happen at places as well as times. This part tests whether a pattern of points is random, explains it with covariates and latent fields, and moves to processes in space and time, up to the ETAS model of aftershocks.

**The essence.** Clustering and a varying intensity look the same to a summary statistic, so model the intensity before you call a pattern clustered.

**Objectives.** By the end of the part you can:

- test a pattern for complete spatial randomness;
- fit spatial intensities with covariates and latent GPs;
- fit space-time processes and ETAS, and check them.

(xev-ch21)=
### 21 · Point patterns

**Level 2 · noun.** The rate of events over a map.

**ELI5.** Look at a map of where fires started last summer. Are they bunched together because one fire starts others, or only because there are more forests, roads and people in some places? A pattern can look bunched for either reason, and you have to tell which.

**What it is.** The first notebook tests ignitions in Portugal for complete spatial randomness with Ripley's $K$, the $L$ function and the pair correlation $g$. The second explains the intensity with covariates: people, trees, terrain and crops. The third puts a spatial GP on the log-intensity, a log-Gaussian Cox process, fitted with INLA. The fourth adds marks: the area each fire burned.

**The essence.** $K$ compares a pattern with a constant intensity, so a varying intensity alone makes it look clustered.

**Objectives.** By the end of the chapter you can:

- compute $K$, $L$ and $g$ with envelopes;
- fit a covariate-driven spatial intensity;
- fit a log-Gaussian Cox process with INLA.

**Symbols.** $\bar{\lambda}$ is the mean intensity and $|W|$ the area of the window.

**Key equations**

- Ripley's $K$: $\bar{\lambda} K(r)$ is the expected number of other points within $r$ of a typical point, and $K(r) = \pi r^2$ for complete randomness
- $L(r) = \sqrt{K(r) / \pi}$, so $L(r) - r = 0$ for complete randomness
- Spatial log-likelihood: $\sum_k \log \lambda(s_k) - \int_W \lambda(s) \mathrm{d}s$

**Under the hood.** `pyrox_xtreme.point_processes.primitives` holds `ripleys_k` and `pair_correlation` for a pattern in a rectangle or in any outline drawn in cells, and `csr_ripleys_k`, `csr_l_function` and `csr_pair_correlation` for complete randomness. `pyrox_xtreme.point_processes.operators` holds `HomogeneousSpatialPP`, `InhomogeneousSpatialPP` and `MarkedSpatialPP`, and `pyrox_lgm.Poisson`, `pyrox_lgm.SPDE` and `pyrox_lgm.inla` fit the Cox process.

**Read more.** [Spatial Poisson](notebooks/hpp_spatial_from_scratch_and_numpyro.ipynb), [inhomogeneous spatial](notebooks/ipp_spatial_from_scratch_and_numpyro.ipynb), [marked spatial](notebooks/marked_spatial_from_scratch_and_numpyro.ipynb) and [MCMC with INLA](../notebooks/11_sites/00_lgm_mcmc_inla.ipynb).

**Where it breaks.** Scatter 200 ignitions independently with an intensity that falls by a factor of 20 across the region, so there is no clustering at all. $L(r) - r$ lies above the 95% envelope of complete randomness in every one of 100 trials. The test is right that the pattern is not random, and wrong if you read that as fires starting fires.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 21.1 ★ | Randomness: Ripley's K, L and g | verb | `ripleys_k` (primitive) | Portugal fires | complete spatial randomness, K, L, pair correlation | exists, [neighbours in the summer of 2015](#xev-randomness) |
| 21.2 | An intensity driven by covariates | noun | `InhomogeneousSpatialPP` (model) | Portugal fires | log-linear spatial intensity, covariates | exists, [people, trees, terrain and crops](#xev-covariates) |
| 21.3 | A spatial GP intensity (LGCP, pyrox-lgm) | noun | `inla` (algorithm) | Portugal fires | log-Gaussian Cox processes, INLA | exists, [what the land leaves out](#xev-lgcp) |
| 21.4 | Marked patterns: burned area | noun | `MarkedSpatialPP` (model) | Portugal fires | marked spatial patterns, burned area | exists, [count and size are two questions](#xev-burned) |

(xev-ch22)=
### 22 · Space-time events

**Level 2 · noun.** The rate of events over a map and in time.

**ELI5.** Fires spread from one valley to the next as summer goes on, and aftershocks crowd around a big earthquake for days. To forecast them you need a rate that changes both over the map and over time, and for earthquakes, a rate that each new shock pushes up nearby.

**What it is.** The first notebook fits a space-time Poisson intensity to fire ignitions, separable and not. The second adds marks in space and time. The third fits [ETAS](#xev-etas), a space-time Hawkes process with Omori–Utsu decay in time, spatial spreading and Gutenberg–Richter magnitudes, to the Central Italy sequence. The fourth [checks that fit](#xev-space-residuals) with Pearson residuals and a $\chi^2$ whose limits come from made years. The fifth drives a space-time intensity with a latent ODE. The sixth puts a space-time GP on the log-intensity.

**The essence.** After a large event, the triggered rate dwarfs the background for days.

**Objectives.** By the end of the chapter you can:

- fit space-time Poisson and marked processes;
- fit ETAS and forecast aftershocks;
- check a space-time fit with residuals.

**Symbols.** $M_k$ is the magnitude of event $k$, $M_c$ the magnitude of completeness, $b$ the Gutenberg–Richter slope, and $\kappa$ the productivity.

**Key equations**

- ETAS: $\lambda(t, s \mid \mathcal{H}_t) = \mu_b(s) + \sum_{t_k < t} \kappa e^{\alpha (M_k - M_c)} \frac{1}{(c + t - t_k)^p} h(s - s_k)$
- Gutenberg–Richter: $P(M \geq m) = 10^{-b (m - M_c)}$

**Under the hood.** `pyrox_xtreme.point_processes.operators` holds `HomogeneousSpatioTemporalPP`, `InhomogeneousSpatioTemporalPP`, `MarkedSpatioTemporalPP` and `SpatioTemporalHawkes`, and the primitives `stpp_hawkes_log_prob`, `ipp_spatiotemporal_pearson_residuals` and `ipp_spatiotemporal_chi_square_gof` fit and check them.

**Read more.** [Space-time Poisson](notebooks/hpp_spatiotemporal_from_scratch_and_numpyro.ipynb), [inhomogeneous space-time](notebooks/ipp_spatiotemporal_from_scratch_and_numpyro.ipynb), [marked space-time](notebooks/marked_spatiotemporal_from_scratch_and_numpyro.ipynb) and [space-time Hawkes](notebooks/hawkes_spatiotemporal_from_scratch_and_numpyro.ipynb).

**Where it breaks.** After a magnitude 6 earthquake, with a background of one M3 event every 50 days and a productivity of about 63 M3 aftershocks, ask for the chance of an M5 or larger in the next week. The background alone gives 0.1%; the aftershocks of the M6 alone give 26%. A forecast that leaves out triggering is wrong by a factor of 190 exactly when people need it.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 22.1 ★ | A rate that moves in space and time | noun | `InhomogeneousSpatioTemporalPP` (model) | Portugal fires | space-time intensity, separable and not | exists, [a rate that moves in space and time](#xev-space-time-rate); the older [space-time Poisson](notebooks/hpp_spatiotemporal_from_scratch_and_numpyro.ipynb) and [inhomogeneous space-time](notebooks/ipp_spatiotemporal_from_scratch_and_numpyro.ipynb) notebooks have the general case |
| 22.2 | Marked space-time events | noun | `MarkedSpatioTemporalPP` (model) | Portugal fires | marks in space and time | exists, [where, when, and how large](#xev-space-time-marks); the older [marked space-time](notebooks/marked_spatiotemporal_from_scratch_and_numpyro.ipynb) notebook has the general case |
| 22.3 ★ | ETAS: space-time Hawkes for aftershocks | noun | `SpatioTemporalHawkes` (model) | Central Italy 2016 | ETAS, Omori–Utsu, Gutenberg–Richter, productivity | exists, [when and where the next quakes come](#xev-etas); the older [space-time Hawkes](notebooks/hawkes_spatiotemporal_from_scratch_and_numpyro.ipynb) notebook has the general case |
| 22.4 | Residuals in space and time | verb | `ipp_spatiotemporal_pearson_residuals` (primitive) | Central Italy 2016 | Pearson residuals, χ² goodness of fit | exists, [residuals in space and time](#xev-space-residuals) |
| 22.5 | A latent ODE intensity in space and time | noun | — | Portugal fires | latent ODEs in space and time | exists, [what the ground remembers](#xev-space-time-ode); the older [latent ODE intensity](notebooks/latent_ode_ipp.ipynb) notebook has the general case |
| 22.6 | A space-time GP intensity | noun | — | Portugal fires | space-time Cox processes | exists, [a field that remembers](#xev-space-time-gp) |

(xev-part-10)=
## Part X · At scale

*What changes on a reanalysis grid?*

**What it is.** Gridded fields give extremes everywhere at once, with millions of cells and decades of days. This part extracts maxima and thresholds on xarray cubes, fits a GEV at every cell, maps return levels, and asks whether a cell's extremes are a station's.

**The essence.** A grid cell is an area average, and averages have lighter extremes than points.

**Objectives.** By the end of the part you can:

- extract extremes from an ERA5 cube;
- fit a GEV at every cell with `jax.vmap`;
- compare points with cells.

(xev-ch23)=
### 23 · Extremes on cubes

**Level 2 · adverb.** How the same steps are run on every cell of a cube.

**ELI5.** A weather map is made of squares, and each square holds the average over a big area. A thunderstorm can drown one street and leave the next dry, but the square only sees the average. So the wettest day in a square is much less wet than the wettest day in any one garden inside it.

**What it is.** The first notebook extracts block maxima and thresholds from an ERA5 cube over Iberia. The second fits a GEV at every cell with `jax.vmap`, with a shared shape. The third maps return levels from the reanalysis, with their uncertainty. The fourth compares stations with cells and computes areal reduction factors.

**The essence.** Compare return levels of points and cells only through an areal reduction factor.

**Objectives.** By the end of the chapter you can:

- run extraction on an xarray cube;
- fit thousands of cells at once;
- convert between point and areal extremes.

**Symbols.** $\mathrm{ARF}$ is the areal reduction factor.

**Key equations**

- Areal reduction factor: $\mathrm{ARF} = \frac{z_T^\text{area}}{z_T^\text{point}}$

**Under the hood.** `pyrox_xtreme.extraction` works on xarray `DataArray`s, and `pyrox_xtreme.primitives.gev_log_prob` is mapped over cells with `jax.vmap`. The areal reduction factor comes from pairs of gauges, on the page of 23.4.

**Read more.** [The pyrox-xtreme overview](extremes.md).

**Where it breaks.** Make a convective rain field with a correlation length of about 3 km and average it over a 28 km cell. The 99th percentile of the cell is 0.37 times that of a point at its centre, so a reanalysis's 100-year rain is not a gauge's 100-year rain. In the real ERA5 it's milder and still too much: at 706 gauges in Iberia, 12.9% of the years pass the 1-in-100 height of their cell.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 23.1 ★ | Maxima and thresholds on an ERA5 cube | verb | `temporal_block_maxima` (primitive) | Iberia | block maxima and thresholds on xarray | exists, [four choices on a cube](#xev-cube-maxima) |
| 23.2 | A GEV at every cell with vmap | adverb | `gev_log_prob` (primitive) | Iberia | vmap, per-cell fits, shared shape | exists, [995 cells at once](#xev-every-cell) |
| 23.3 | Return-level maps from a reanalysis | verb | `gev_return_level` (primitive) | Iberia | reanalysis maps, uncertainty | exists, [a map that is too sure](#xev-reanalysis-maps) |
| 23.4 | Station or cell? Representativeness | noun | — | Valencia | areal reduction, points against cells | exists, [València and its cell](#xev-station-or-cell) |

(xev-part-11)=
## Part XI · Put it to work

*Can you answer a real question from start to finish?*

**What it is.** Each capstone answers one question with the whole series. None of them adds a new method; they show which ones a real question needs and which choices change the answer.

**The essence.** The event that made you ask the question is evidence, and how you use it changes the answer.

**Objectives.** By the end of the part you can:

- build an analysis from a question to an answer with an error bar;
- say which choices the answer depends on.

(xev-ch24)=
### 24 · Capstones

**Level 1 · sentence.** The whole method on seven real events.

**ELI5.** You have learned to find extremes, fit their laws, let them change, map them, and count events in time and space. Now you use it to answer questions people really ask after a disaster: how rare was it, how much did warming change the odds, what comes next, and how much did we miss?

**What it is.** The first capstone asks how rare the Iberian heat of July 2022 was, and how much more likely warming made it. The second computes the return level of the Valencia rain of October 2024. The third follows marine heatwaves in the Mediterranean under warming. The fourth links winter storms to the NAO. The fifth forecasts aftershocks with ETAS. The sixth follows a methane source that switches on and off, seen by an aircraft on a few flights. The seventh maps Portugal's fire season in space and time.

**The essence.** Decide before fitting whether the triggering event belongs in the data.

**Objectives.** By the end of the chapter you can:

- put a dozen methods together for one question;
- say how the choice of data changes the answer.

**Symbols.** None beyond the earlier chapters.

**Key equations**

- Probability ratio of the event: $\mathrm{PR} = p_1 / p_0$, as in chapter 9

**Under the hood.** Each capstone uses the operators and primitives of the earlier chapters.

**Read more.** [The spatial extremes tutorial](tutorials/spatial_extremes.md).

**Where it breaks.** Draw 69 ordinary years, then a true 1-in-500-year event in year 70, and estimate its return period. With the event in the fit, the median estimate is 380 years; without it, 537 years. Including the event that prompted the study makes it look commoner, and leaving it out discards real information, so say which you did. In real life it's worse: at Turís near València, fifteen reasonable fits put the rain of October 2024 between once in 19,000 and once in 8 million years. What they agree on is the 100-year level.

| # | Tutorial | Role | You call | Runs on | Key concepts | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 24.1 | Iberia, July 2022: how rare, how much likelier | sentence | `nonstationary_return_period` (primitive) | Iberia | a non-stationary GEV, the probability ratio, the choice of the event | exists, [fifty ways to define it](#xev-july-2022) |
| 24.2 | Valencia, October 2024: the rain's return level | sentence | `gpd_log_prob` (primitive) | Valencia | GPD, seasonal thresholds, selection bias | exists, [the storm in or out](#xev-valencia-rain) |
| 24.3 | Mediterranean marine heatwaves under warming | sentence | — | Mediterranean | thresholds, spells, a baseline that stays | exists, [heatwaves that grow together](#xev-marine-heatwaves) |
| 24.4 | Winter storms and the NAO | sentence | `GeneralizedParetoDistribution` (model) | North Atlantic storms | a covariate-driven Poisson rate, marks, a forecast's worth | exists, [more gales, not more lows](#xev-winter-storms) |
| 24.5 | An aftershock forecast with ETAS | sentence | `SpatioTemporalHawkes` (model) | Central Italy 2016 | ETAS, families that end, quakes that are missed, borrowed numbers | exists, [the first hours after a shock](#xev-aftershock-forecast) |
| 24.6 | A methane source: on, off, and seen or not | sentence | `OnOffRateSource` (model) | Permian basin | on–off sources, histories, revisits | exists, [ten looks at one source](#xev-methane-source) |
| 24.7 | Portugal's fire season: ignitions in space | sentence | `InhomogeneousSpatioTemporalPP` (model) | Portugal fires | space-time intensity, covariates, a level that drifts, where to send teams | exists, [a season forecast, and teams that are called](#xev-fire-season) |

(xev-left-out)=
## What this page leaves out

These subjects touch extremes and are taught elsewhere, on purpose.

- **Taught in the geotoolz series [From the map to the answer](https://jejjohnson.github.io/geotoolz/map-to-answer):** finding heatwaves and heavy-rain days in gridded fields with thresholds and spells, and storing the cubes.
- **Taught in the [Gaussian-process series](../notebooks/tutorials.md):** Gaussian processes themselves, their kernels and their inference.
- **Taught in the [data assimilation series](https://jejjohnson.github.io/vardax/notebooks/tutorials/):** combining observations with a model of the dynamics.
- **Taught in the [methane series](https://jejjohnson.github.io/plumax/tutorials/):** detecting plumes and estimating their emission rates, which give the marks of Part VIII.
- **Not planned:** extremes of financial and insurance losses, and engineering reliability beyond design life levels.

(xev-build-list)=
## What has to be built first

Nothing any more: every notebook of the list can be written with the code that we have.

(xev-written)=
## Where the written pages go

The series takes over the notebooks below, and links the pages of other series from the notebooks that use them.

| Written page | Goes into |
| --- | --- |
| [A tour of the five](notebooks/evt_distributions_overview.ipynb) | 4.1, 4.2 |
| [GEV on block maxima](notebooks/evt_gevd_block_maxima.ipynb) | 4.1, 6.1 |
| [Fréchet: heavy tails](notebooks/evt_frechet_heavy_tails.ipynb) | 4.3 |
| [Weibull: bounded tails](notebooks/evt_weibull_bounded.ipynb) | 4.4 |
| [The GPD](notebooks/evt_gpd_pot.ipynb) | 5.1, 5.2 |
| [Quantile-regression thresholds](notebooks/evt_quantile_regression_gpd.ipynb) | 3.4 |
| [A parametric trend](notebooks/evt_nonstat_parametric.ipynb) | 7.1, 8.1 |
| [P-splines](notebooks/evt_nonstat_splines.ipynb) | 8.2 |
| [A neural ODE trend](notebooks/evt_nonstat_neural_ode.ipynb) | 11.1 |
| [Poisson](notebooks/hpp_from_scratch_and_numpyro.ipynb) | 15.1, 18.2 |
| [Inhomogeneous Poisson](notebooks/ipp_from_scratch_and_numpyro.ipynb) | 15.2, 18.1 |
| [Renewal](notebooks/renewal_from_scratch_and_numpyro.ipynb) | 15.5 |
| [Hawkes](notebooks/hawkes_from_scratch_and_numpyro.ipynb) | 16.1, 16.2, 18.1 |
| [Marked](notebooks/marked_from_scratch_and_numpyro.ipynb) | 19.1 |
| [Thinning](notebooks/thinning_from_scratch_and_numpyro.ipynb) | 15.4, 20.1 |
| [Spatial Poisson](notebooks/hpp_spatial_from_scratch_and_numpyro.ipynb) | 21.1 |
| [Inhomogeneous spatial Poisson](notebooks/ipp_spatial_from_scratch_and_numpyro.ipynb) | 21.2 |
| [Marked spatial](notebooks/marked_spatial_from_scratch_and_numpyro.ipynb) | 21.4 |
| [Space-time Poisson](notebooks/hpp_spatiotemporal_from_scratch_and_numpyro.ipynb) | 22.1 |
| [Inhomogeneous space-time Poisson](notebooks/ipp_spatiotemporal_from_scratch_and_numpyro.ipynb) | 22.1, 22.4 |
| [Marked space-time](notebooks/marked_spatiotemporal_from_scratch_and_numpyro.ipynb) | 22.2 |
| [Space-time Hawkes (ETAS)](notebooks/hawkes_spatiotemporal_from_scratch_and_numpyro.ipynb) | 22.3 |
| [A latent ODE intensity](notebooks/latent_ode_ipp.ipynb) | 17.4, 22.5 |
| [Spatial extremes 01: block maxima](tutorials/spatial_extremes/01_evt_foundations/01_block_maxima.ipynb) | 2.1 |
| [Spatial extremes 02: a GEV at one station](tutorials/spatial_extremes/01_evt_foundations/02_gev_one_station.ipynb) | 1.1, 6.2 |
| [Spatial extremes 03: extremal types](tutorials/spatial_extremes/01_evt_foundations/03_extremal_types.ipynb) | 4.1 |
| [Spatial extremes 03: return levels](tutorials/spatial_extremes/01_evt_foundations/03_return_levels.ipynb) | 1.1, 4.5 |
| [Spatial extremes 04: independent stations](tutorials/spatial_extremes/02_pooling/04_many_stations_independent.ipynb) | 12.1 |
| [Spatial extremes 04: Laplace at many stations](tutorials/spatial_extremes/02_pooling/04_many_stations_laplace.ipynb) | 12.2 |
| [Spatial extremes 05: hierarchical pooling](tutorials/spatial_extremes/02_pooling/05_hierarchical_pooling.ipynb) | 12.2 |
| [Spatial extremes 06: a GP primer](tutorials/spatial_extremes/02_pooling/06_gp_primer.ipynb) | 13.1 |
| [Spatial extremes 07: a GP on the location](tutorials/spatial_extremes/03_spatial_gev/07_spatial_gp_mu.ipynb) | 13.1 |
| [Spatial extremes 08: GPs on location and scale](tutorials/spatial_extremes/03_spatial_gev/08_spatial_gp_mu_sigma.ipynb) | 13.2 |
| [Spatial extremes 09: GPs on all three](tutorials/spatial_extremes/03_spatial_gev/09_spatial_gp_mu_sigma_xi.ipynb) | 13.2, 13.4 |
| [Spatial extremes 10: a parametric trend](tutorials/spatial_extremes/04_nonstationary/10_nonstationary_parametric.ipynb) | 7.1, 8.4, 8.5 |
| [Spatial extremes 11: ODE trends](tutorials/spatial_extremes/04_nonstationary/11_nonstationary_ode.ipynb) | 11.2 |
| [Spatial extremes 12: a GP trend](tutorials/spatial_extremes/04_nonstationary/12_nonstationary_gp.ipynb) | 8.3, 13.5 |
