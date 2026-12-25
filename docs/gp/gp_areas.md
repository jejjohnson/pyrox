---
title: "4.2 · Areas"
subtitle: "Gaussian processes · what if your map has regions and not points?"
short_title: "4.2 Areas"
description: "Counts of hot days in 98 named seas, half of them without a single buoy: how a list of neighbours becomes a sparse precision, from CAR to BYM2."
label: "gp-areas"
date: "2026-12-25"
keywords: ["Gaussian processes", "GMRF", "areal data", "CAR", "ICAR", "BYM2", "small-area estimation", "marine heatwaves", "pyrox"]
abbreviations:
  CAR: Conditional autoregression
  ICAR: Intrinsic conditional autoregression
  BYM2: Besag, York and Mollié, in the version of Riebler et al.
  GMRF: Gaussian Markov random field
  INLA: Integrated nested Laplace approximation
  SPDE: Stochastic partial differential equation
---

+++ {"part": "abstract"}

Sometimes a number belongs to a whole region: a sea, a county, a fishing zone. Then there is no distance to put into a kernel, but there is something simpler, which is the list of regions that touch. We turn this list into a sparse precision, find out what goes wrong if we do it carelessly, and end with BYM2, a prior with two settings that you can explain to anybody. Then we check it against a satellite, and find that the prior was not our largest problem.

+++

(gp-areas-problem)=
## The problem

On [the precision page](#gp-precision) the sea was a field: every pixel had a place, and we could put a lattice under it. Many data are not like this. You get one number for each region, and what happened inside of it is gone.

### Running example: How often was the sea too warm in 2016?

2016 came right after a strong El Niño, and many seas were unusually warm. A marine heatwave is a stretch of at least five days that are warmer than 90 % of the days at that place and time of the year [@hobday2016]. We ask a slightly simpler question: on which share of the days of 2016 was each sea that warm? We call these the **hot days**. By definition, a normal year has 10 % of them.

We count them with drifting buoys, which measure the temperature of the water that they float in [@elipot2022]. A buoy goes where the currents take it, and this is the problem. There was a buoy in the South China Sea on every single day of 2016. In the Irish Sea there was one on 15 days. In the Adriatic there was none all year.

::::{figure}
:label: fig-gp-areas-start

:::{anywidget} figures/areas.mjs
:css: figures/start.css

{
  "figure": "start",
  "alt": "A world map of 98 named seas, shaded by the number of days in 2016 with a drifting buoy. Many seas in Indonesia, the Baltic and the Mediterranean are grey because no buoy was there"
}
:::

The number of days in 2016 with at least one buoy. Tap a sea to see its neighbours, or switch on all of the links.
::::

| Quantity | Symbol | Value | Unit |
|:--|:--|--:|:--|
| Named seas that touch at least one other | $N$ | 98 | — |
| Pairs of seas that touch | | 112 | — |
| Separate parts of the map | $C$ | 10 | — |
| Days with a buoy, all seas together | $\sum_i n_i$ | 7,712 | days |
| Seas without any buoy | | 47 | — |
| Seas with a buoy on 1 to 30 days | | 16 | — |
| Seas with a buoy on more than 200 days | | 18 | — |

:::{admonition} Where the data come from
:class: dropdown

The buoys are from the hourly data set of NOAA's Global Drifter Program, of which we take the reading at noon UTC. If a sea has several buoys on a day, we draw one of them at random. The day is hot if this buoy is above the 90 % threshold for its place and date, without the part of its temperature that comes from the sun of that same day. The threshold comes from the years 1991 to 2020 of NOAA's daily satellite map, OISST [@huang2021], with a window of 11 days around each date. The outlines of the seas are from Natural Earth. We left out the open oceans, seas below about one square degree, and most of those with a long ice season. Everything is public and needs no account.

**How we will check the answer.** The satellite saw every sea on every day, so it knows the share of hot days that we try to guess: the average over the whole sea and the whole year. We keep it hidden from the models. It is not perfectly independent, because OISST uses drifting buoys to correct the satellite.
:::

The simple answer is to divide: hot days over days with a buoy. For the South China Sea this is fine. For the Irish Sea it is mostly luck, and for the Adriatic it is zero over zero. But we do know something about the Adriatic. It touches the Ionian Sea, which touches the rest of the Mediterranean, and there we had a buoy on all 366 days.

(gp-areas-idea)=
## The idea

**ELI5: the price of a flat.** You want to know what a flat costs in some neighbourhood, but only two were sold there this year. So you look at the neighbourhoods next to it. If you had two hundred sales you wouldn't bother, because your own numbers would be good enough. Nobody has to tell you when to look next door. The fewer sales you have, the more the neighbours count.

That is all this page does. What a "neighbour" is we write down as a list, and how much they count is a setting that the data decide.

:::{prf:algorithm} How to map a count per region
:label: gp-areas-alg

**Input:** a count for each region, out of how many, and the list of regions that touch.

1. Write how the count depends on a hidden value of the region ([Step 1](#gp-areas-step-1)).
2. Turn the list of neighbours into a sparse precision ([Step 2](#gp-areas-step-2)).
3. Give each separate part of the map its own level ([Step 3](#gp-areas-step-3)).
4. Rescale the map, and mix it with a value that belongs to each region alone ([Step 4](#gp-areas-step-4)).
5. Solve, and average over the settings ([Step 5](#gp-areas-step-5)).

**Output:** the hidden value of every region with an error bar, also where nothing was counted.
:::

(gp-areas-model)=
## The model

(gp-areas-step-1)=
### Step 1: From counts to a hidden value

:::{prf:assumption} Each day is a coin flip
:label: gp-areas-a1
:enumerator: A1

In sea $i$ we had a buoy on $n_i$ days, and $y_i$ of them were hot. Let's assume that

$$
y_i \sim \mathrm{Binomial}(n_i, p_i)
$$

$$
p_i = \frac{1}{1 + e^{-\eta_i}}
$$ (gp-areas-eq-binomial)

where $p_i$ is the share of hot days that we want, and $\eta_i \in \mathbb{R}$ is the same thing on a scale without limits, in logits.
:::

:::{aside}
**A1 breaks** because hot days come in a row. If yesterday was hot then so is today, most likely, so 30 days in a row say much less than 30 separate days. This turns out to be [the largest problem on this page](#gp-areas-rows).
:::

A share of 10 % is $\eta = -2.2$. One logit up from there is 23 %, and one down is 4 %.

This tells us how much luck there is in a count. If the true share is 30 %, then 12 days give you a share that is off by 13 points, typically, and 366 days one that is off by 2.4. So the model knows by itself whom to trust, and we never have to throw away a sea because it has "too few" days. A sea with $n_i = 0$ is allowed too. It just says nothing.

Counts are not Gaussian, but only this step knows it. Everything that follows is about the prior of $\gvect{\eta} \in \mathbb{R}^{N}$, and that one **is** Gaussian. We split it into three pieces:

$$
\eta_i = \beta + \alpha_{c(i)} + b_i
$$ (gp-areas-eq-eta)

where $\beta$ is one level for the whole world, $\alpha_{c(i)}$ is the level of the part of the map that sea $i$ belongs to ([Step 3](#gp-areas-step-3) says why we need it), and $b_i$ is what is special about this sea. The rest of the page is about $\vect{b}$.

:::{admonition} If you count events and not days
:class: tip dropdown

Suppose you count storms, oil spills or strandings. Then there is no $n_i$ to divide by, and the usual choice is $y_i \sim \mathrm{Poisson}(E_i e^{\eta_i})$, where $E_i$ is the number that you would expect, for example from the size of the sea. This is the standard model for mapping diseases. In pyrox-lgm you swap `Binomial` for `Poisson` and pass $\log E_i$ as the offset. The prior stays the same.
:::

(gp-areas-step-2)=
### Step 2: A list of neighbours is a precision

:::{prf:assumption} A sea only needs to know the seas that it touches
:label: gp-areas-a2
:enumerator: A2

Let $W_{ij} = 1$ if the seas $i$ and $j$ touch, and 0 otherwise, and let $d_i = \sum_j W_{ij}$ be the number of neighbours. Given all the others, a sea is close to the average of its neighbours:

$$
b_i \mid \vect{b}_{-i} \sim \mathcal{N}\left( \frac{\rho}{d_i} \sum_{j \sim i} b_j, \frac{1}{\tau d_i} \right)
$$ (gp-areas-eq-conditional)

where $j \sim i$ runs over the neighbours of $i$, $\rho \in [0, 1)$ says how much we listen to them, and $\tau$ how closely we follow.
:::

:::{aside}
**A2 breaks** where two seas touch but the water doesn't mix, for example at a strait with a sill, or where a current connects two seas that don't touch.
:::

This is called a conditional autoregression, or CAR [@besag1974]. Look at the variance: a sea with eight neighbours is pinned down better than a sea with one, which makes sense.

Now we use [what we know about precisions](#gp-precision-step-1): the off-diagonal entries tell you the conditional mean, and the diagonal is one over the conditional variance. So we can read the whole matrix off [Eq. %s](#gp-areas-eq-conditional). The diagonal has to be $\tau d_i$, and then $-Q_{ij} / Q_{ii}$ is $\rho / d_i$ only if $Q_{ij} = -\tau \rho$. All together:

$$
\mat{Q} = \tau (\mat{D} - \rho \mat{W})
$$ (gp-areas-eq-car)

$$
\mat{D} = \mathrm{diag}(d_1, \dots, d_N)
$$

where $\mat{Q}, \mat{W}, \mat{D} \in \mathbb{R}^{N \times N}$. There is one number for each sea and one for each side of a link. For our map this is $98 + 2 \times 112 = 322$ numbers out of 9,604.

We never wrote down a covariance. But of course there is one, $\mat{Q}^{-1}$, and it is full: any two seas in the same part of the map are correlated, because one of them talks to its neighbour, which talks to the next one.

::::{figure}
:label: fig-gp-areas-matrix

:::{anywidget} figures/areas.mjs
:css: figures/start.css

{
  "figure": "matrix",
  "alt": "The precision of the 98 seas: a diagonal and a few scattered entries"
}
:::

The same Gaussian twice, for $\rho = 0.99$. The seas are sorted by the part of the map that they belong to, and in each part from west to east. **Left:** 322 numbers. **Right:** 3,416 numbers, one full block for each of the ten parts.
::::

There is a trap in $\rho$. It looks like a correlation, and people read it as one, but it is not:

| $\rho$ | 0 | 0.5 | 0.9 | 0.95 | 0.99 | 0.999 |
|:--|--:|--:|--:|--:|--:|--:|
| Correlation of two seas that touch, average over the map | 0 | 0.23 | 0.56 | 0.67 | 0.85 | 0.97 |

So a map with "$\rho = 0.9$" is not a map where neighbours are 90 % alike. To get that you need more than 0.99, so all the interesting values are squeezed into the last corner. This makes $\rho$ hard to give a prior to, and hard to explain.

::::{figure}
:label: fig-gp-areas-car

:::{anywidget} figures/areas.mjs
:css: figures/start.css

{
  "figure": "car",
  "alt": "A map of the seas coloured by their correlation with the South China Sea, under a slider for rho. The colour stays close to the outlined sea until rho is almost one"
}
:::

How much each sea has in common with the outlined one. Drag $\rho$, and tap another sea.
::::

:::{dropdown} Code: from the list of links to a precision

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import pyrox_lgm as lgm

jax.config.update("jax_enable_x64", True)
N_SEAS = 98

# links: (112, 2), the numbers of the two seas that touch
# today (kernellib)
# W, one entry for each link and side
seas = kl.graph_from_edges(links[:, 0], links[:, 1], N_SEAS)
# today (pyrox-lgm)
# Q = τ (D − ρ W)
car = lgm.CAR(seas).prior({"tau": jnp.asarray(1.0), "rho": jnp.asarray(0.9)})
```
:::

(gp-areas-step-3)=
### Step 3: Only the differences count

If the interesting part is so close to $\rho = 1$, why not take $\rho = 1$ and be done with it? Then the precision is $\tau \mat{R}$ with $\mat{R} = \mat{D} - \mat{W}$, which is the {term}`graph Laplacian <Graph Laplacian>` of the map, and something nice happens:

$$
\vect{b}^\top \mat{R} \vect{b} = \sum_{i \sim j} (b_i - b_j)^2
$$ (gp-areas-eq-differences)

where the sum runs over the 112 links. So the prior is just a penalty on the difference across each link. This is the intrinsic CAR, or ICAR. It is the map version of a random walk in time, where every day has two neighbours, the one before and the one after. (The trend on [the precision page](#gp-precision-step-2) is its smoother cousin.)

But there is a price. Add 5 to every sea, and no difference changes. The prior can't tell the two maps apart, so it has no opinion about the level. In terms of the matrix, $\mat{R} \vect{1} = \vect{0}$, so it has no inverse and there is no covariance. We call such a prior {term}`intrinsic <Intrinsic>`.

The repair is to take the level out of $\vect{b}$ and to give it to somebody else. We demand that $\vect{b}$ sums to zero, and let $\beta$ carry the level.

**Now look at the map again.** The Black Sea and the Sea of Azov touch each other and nothing else. You can add 5 to these two alone, and still no difference changes. Our map falls into $C = 10$ such parts, so there are ten free levels and not one, and we need ten constraints:

$$
\sum_{i : c(i) = c} b_i = 0
$$ (gp-areas-eq-constraint)

for each part $c = 1, \dots, C$.

And now comes the part that is easy to miss. Take the Black Sea and the Sea of Azov, and demand that they sum to zero. Then one is always the opposite of the other: if the Black Sea is $+0.5$, then the Sea of Azov is $-0.5$. We wanted neighbours to be alike, and we have made them opposites!

Nothing is wrong with the constraint. What is missing is the level that we took out, since every part needs its own [@freni2018]. This is what $\alpha_c$ does in [Eq. %s](#gp-areas-eq-eta):

:::{prf:assumption} The parts of the map are related, but not neighbours
:label: gp-areas-a3
:enumerator: A3

$$
\alpha_c \sim \mathcal{N}(0, \sigma_\alpha^2)
$$ (gp-areas-eq-parts)

independently for each part $c$.
:::

:::{aside}
**A3 breaks** if a part is alone for a reason that matters, such as a sea that is nearly closed and warms faster than the others.
:::

With it, a warm Black Sea can lift both: $\alpha_c$ goes up, and $b$ only has to explain the difference between the two. And for a part that saw no buoy at all, like the Baltic with its gulfs, the answer is the level of the world with a wide error bar, which is honest.

What about a sea with no neighbours? The Labrador Sea only touches the open ocean. With 20 others, it has no neighbour on our list. For them $b_i$ would have to be zero, all by itself. There is nobody to borrow from, so we leave them out.

(gp-areas-step-4)=
### Step 4: Two numbers that you can explain

There are two more things that bother us about the ICAR.

**The size depends on the map.** With the same $\tau$, how large is $b_i$ typically? For the ICAR this depends on how the seas are connected. For $\tau = 1$, the typical variance is 1.70 in the part from the Red Sea to the Tasman Sea, which has 56 seas in long chains, and 0.25 in a part with only two. So "$\tau = 1$" means something else on every map, and a prior on it can't be reused. The repair is to divide by this number: we rescale $\mat{R}$ in each part so that the typical variance is one (the geometric mean over the seas), and call the result $\mat{R}_*$.

**Not everything is shared.** A sea may be hot because of its own shallow water, and not because its neighbours are. The ICAR has no place for this, so it smooths it away.

:::{prf:assumption} A shared piece and a piece of its own
:label: gp-areas-a4
:enumerator: A4

$$
\vect{b} = \sigma \left( \sqrt{1 - \phi} \vect{v} + \sqrt{\phi} \vect{u}_* \right)
$$ (gp-areas-eq-bym2)

$$
\vect{v} \sim \mathcal{N}(\vect{0}, \mat{I})
$$

$$
p(\vect{u}_*) \propto \exp\left( -\frac{1}{2} \vect{u}_*^\top \mat{R}_* \vect{u}_* \right)
$$

where $\vect{v} \in \mathbb{R}^{N}$ belongs to each sea alone, and $\vect{u}_* \in \mathbb{R}^{N}$ is the rescaled ICAR, with its constraints.
:::

:::{aside}
**A4 breaks** if the borders are sharp: a warm sea next to a cold one makes a smooth map wrong on both sides.
:::

This is BYM2 [@riebler2016], a new version of a classic from 1991 [@besag1991]. Since both pieces have a typical variance of one, we can finally say what the settings mean:

| Setting | What it says | Example |
|:--|:--|:--|
| $\sigma$ | how different the seas are, in logits | with $\sigma = 0.5$, two seas out of three are between 6 % and 15 % when the level is 10 % |
| $\phi$ | which share of this the neighbours have in common | $\phi = 0$ is no map at all, and $\phi = 1$ is the ICAR |

::::{figure}
:label: fig-gp-areas-mix

:::{anywidget} figures/areas.mjs
:css: figures/start.css

{
  "figure": "mix",
  "alt": "A map of one draw from the BYM2 prior under a slider for phi. At zero the colours of neighbours have nothing in common, and at one they change slowly from sea to sea"
}
:::

Draws from the prior, before we have looked at any hot day. Drag $\phi$ from "each sea for itself" to "only the neighbours".
::::

These two numbers are also easy to give a prior to. We use {term}`PC priors <Penalised-complexity prior>`, which start from the simplest map (all seas the same) and ask for evidence to leave it: $P(\sigma > 1) = 0.01$, and $P(\phi < 0.5) = 2/3$. The second one says that we want to be convinced before we believe in the map.

:::{important} The whole model
$$
\eta_i = \beta + \alpha_{c(i)} + \sigma \left( \sqrt{1 - \phi} v_i + \sqrt{\phi} u_{*i} \right)
$$ (gp-areas-eq-all)

A level for the world, one for each part of the map, and for each sea a piece of its own and a piece that it shares with its neighbours.
:::

:::{dropdown} Code: the model

```python
# part: (98,), which of the ten parts of the map a sea belongs to
# today (pyrox-lgm)
# η_i = β + α_c(i) + b_i,  b = σ (√(1−φ) v + √φ u_*)
hot_model = lgm.LGM(
    components=(lgm.IID(10, name="part"), lgm.BYM2(seas, name="sea")),
    fixed=lgm.FixedEffects(("intercept",)),
    likelihood=lgm.Binomial(),
)
# buoy_days, hot_days: (98,), the counts n and y
seen = buoy_days > 0
hot_data = {
    "y": hot_days[seen],
    "n_trials": buoy_days[seen],
    "part": part[seen],
    "sea": np.arange(N_SEAS)[seen],
}
```

`BYM2` finds the parts, rescales each of them and adds the constraints. It does **not** add the level $\alpha_c$. That is up to you.
:::

(gp-areas-step-5)=
### Step 5: Solve it

We stack everything that is hidden in one vector $\vect{x} = (\gvect{\alpha}, \vect{b}, \vect{u}_*, \beta)$, which is what [the precision page](#gp-precision-step-3) did too. BYM2 keeps the pair $(\vect{b}, \vect{u}_*)$ and not only $\vect{b}$, because the precision of the pair is sparse and that of $\vect{b}$ alone is not. So there are $10 + 98 + 98 + 1 = 207$ unknowns.

If the counts were Gaussian, seeing them would only [add to the precision](#gp-precision-step-4). They are not, so we do what the precision page does for yes-or-no data: find the most likely $\vect{x}$, and put a Gaussian there. It is [Newton on a sparse precision](#gp-precision-step-9), and the matrix at the end looks as before:

$$
\mat{Q}_{x \mid y} = \mat{Q}_\theta + \mat{A}^\top \mathrm{diag}(n_i p_i (1 - p_i)) \mat{A}
$$ (gp-areas-eq-posterior)

where $\mat{A}$ picks the entries of $\vect{x}$ that add up to $\eta_i$, for each sea with a buoy. The constraints of [Step 3](#gp-areas-step-3) are put in after the solve. This is where the neighbours come in: a sea with many days gets a large entry on the diagonal and holds its ground. A sea with none gets a zero, and its value comes from the prior, so from the seas around it.

This leaves the three settings $\sigma_\alpha$, $\sigma$ and $\phi$. INLA averages over them, as in [Step 11 of the precision page](#gp-precision-step-11). (The numbers and figures below come from a fine grid over the three settings with full matrices, which is quick for 98 seas. The code here gives the same shares, within 2.3 points.)

:::{dropdown} Code: the fit

```python
# today (pyrox-lgm)
# {(θ_k, w_k)} from a small design over θ = (τ_part, τ, φ), and x ∣ y, θ_k at each point
hot_fit = lgm.inla(hot_model, hot_data)
# today (pyrox-lgm)
# η_i for every sea, also for the 47 without a buoy
# → (98,), (98,)
eta_mean, eta_var = hot_fit.predict_moments({"part": part, "sea": np.arange(N_SEAS)})
```
:::

(gp-areas-result)=
## What we get

We compare four ways to guess the share of hot days, and score them against the satellite:

1. **Divide.** Hot days over days with a buoy, each sea for itself.
2. **No map.** The model with $\phi = 0$: seas with few days move towards the level of their part, but it doesn't matter who their neighbours are.
3. **Only the map.** The model with $\phi = 1$, the ICAR.
4. **BYM2.** The data choose $\phi$.

The second one is there to keep us honest. If it is as good as the fourth, then the map was not worth the trouble.

(gp-areas-rows)=
### First: hot days come in a row

We first gave the model every day, as [A1](#gp-areas-a1) says, and this went wrong. The satellite was inside the 95 % range of BYM2 in only 19 of the 51 seas with a buoy. To see why, look at the Golfe du Lion, the corner of the Mediterranean south of Marseille:

::::{figure}
:label: fig-gp-areas-rows

:::{anywidget} figures/areas.mjs
:css: figures/start.css

{
  "figure": "rows",
  "alt": "The share of the Golfe du Lion that was hot on each day of 2016. It is high in January, February and late August, and zero for most of the spring and autumn. The 42 days with a buoy are all in January and February"
}
:::

One sea through 2016. The bars below are the days on which we had a buoy.
::::

We had a buoy there on 42 days, and 33 of them were hot. For 42 coin flips this is a clear answer: 79 %, give or take 6. But the 42 days are one visit, in a warm January and February. The satellite saw the whole year, and it says 17 %.

So 42 days in a row are not 42 coin flips, but closer to a handful. The repair that needs no new model is to **keep only every tenth day**. Then we have 784 readings and not 7,712, and what is left is closer to being independent. (Not quite: two days that are ten days apart still have a correlation of 0.4.)

::::{figure}
:label: fig-gp-areas-shrink

:::{anywidget} figures/areas.mjs
:css: figures/start.css

{
  "figure": "shrink",
  "alt": "The share of hot days of 51 seas against their number of buoy days: counted, from the model with its range, and from the satellite. With every day, the ranges are narrow and most miss the satellite. With every tenth day they are wide and most contain it"
}
:::

Each column is a sea. With every day, the model believes the counts and the ranges miss the satellite. Switch to every tenth day: the ranges grow, and the seas with few days move away from their lucky or unlucky counts.
::::

We can start with the first day of the year, or the second, and so on, which gives us ten records. Here is the average over the ten:

| Error of the share, in points | No buoy (47 seas) | 1 to 30 days (16) | More than 30 days (35) | Inside the 95 % range, seas with a buoy |
|:--|--:|--:|--:|--:|
| **Every day** | | | | |
| 1. Divide | no answer | 45 | 20 | 25 % |
| 4. BYM2 | 22 | 30 | 19 | 37 % |
| **Every tenth day** | | | | |
| 1. Divide | no answer | 48 (11 seas) | 22 | 56 % |
| 2. No map, $\phi = 0$ | 20 | 17 | 15 | 75 % |
| 3. Only the map, $\phi = 1$ | 20 | 19 | 14 | 64 % |
| 4. BYM2, $\phi$ = 0.29 | 20 | 18 | 15 | 73 % |

(With every tenth day, dividing still has an answer for only 11 of the 16 seas in the second column, on average.)

Look at the seas with 1 to 30 days. Dividing is off by 45 points, and BYM2 with every day by 30. With a tenth of the data it is off by 18! We threw away nine readings out of ten, and the map got better, because the model now knows how little it knows.

73 % is still not 95 %, so the error bars are too narrow even now. There are three reasons why a count and the satellite can disagree, and we can measure them one by one. For the seas with more than 30 days, with every day:

| Where the error comes from | Typical size, in points | On average |
|:--|--:|--:|
| The thermometer: the buoy and the satellite disagree at the same place | 8 | +4 |
| The place: the buoy is not the whole sea | 8 | +2 |
| The days: the days with a buoy are not the whole year | 15 | +4 |
| All together | 20 | +11 |

The days are the largest, but notice the last column. All three push in the same direction, so our counts are too warm by 11 points. No prior can repair this, because the model never hears about it. It also reaches the seas without a buoy: we expect as many hot days there as in our counts, and there were fewer.

### Second: did the map help?

Hardly. The three models are within two points of each other, and BYM2 puts $\phi$ at 0.29, so it isn't convinced either. This is surprising, because the seas that touch **are** alike. The satellite says so: the Timor Sea had 54 % hot days, and its neighbours the Savu Sea 56 % and the Arafura Sea 43 %.

So is it the model, or our data? We can find out with a world in which A1 is true. We take the satellite's shares as the truth and flip coins, for as many days as every tenth day leaves us. We do this 40 times:

| Error where there is no buoy, in points | No map | Only the map | BYM2 |
|:--|--:|--:|--:|
| Buoys where they were | 15.4 | 15.5 | 15.5 |
| The same days, dealt to the seas at random | 13.7 | 13.3 | 13.4 |
| At random, and 37 days for each sea that has any | 13.3 | 12.2 | 12.7 |

So it is our data. The buoys were in the large open seas, and the empty ones are close to other empty ones, such as the seas of Indonesia. With every tenth day, 51 seas have no reading. For 22 of them, nobody next door has one either, and then there is nothing to borrow. The map starts to pay when the counted seas are spread over the map and have enough days, and then it lowers the error by one point out of 13 (the ICAR) or by half a point (BYM2, which has to find $\phi$ first). That is a modest gain. But the error bars of BYM2 are nearly honest there: 93 % of the empty seas are inside.

Remember that model 2 isn't completely blind, since it still knows the level of each part of the map. It only ignores who touches whom.

::::{figure}
:label: fig-gp-areas-maps

:::{anywidget} figures/areas.mjs
:css: figures/start.css

{
  "figure": "maps",
  "alt": "A map of the seas with buttons for the counted share of hot days, the share from BYM2, the width of its range and the share from the satellite. The counts leave half of the seas grey. BYM2 fills them with shares close to 30 or 40 percent and wide ranges"
}
:::

The map before and after, the width of its 95 % range, and the answer, for the first of the ten records.
::::

(gp-areas-cost)=
## What it costs, and when it breaks

For 98 seas everything is quick, also with full matrices. The sparse precision matters when the regions become many. Its Cholesky factor picks up some extra entries ({term}`fill-in <Fill-in>`), but on a map there are few of them. For our CAR precision, in a good order:

| | Numbers | Share of a full triangle |
|:--|--:|--:|
| Lower half of $\mat{Q}$ | 210 | 4 % |
| Its Cholesky factor | 223 | 5 % |
| The factor of a full covariance | 4,851 | 100 % |

There are several priors for areas. They all come from the same list of links:

| Prior | Precision of $\vect{b}$ | Use it when | In pyrox-lgm |
|:--|:--|:--|:--|
| No map | $\tau \mat{I}$ | the regions have nothing to do with their neighbours; the one to beat | `IID` |
| CAR | $\tau (\mat{D} - \rho \mat{W})$ | you need a proper prior, for example to draw from it | `CAR` |
| ICAR | $\tau \mat{R}$ | the map is smooth and you only care about differences | `Besag` |
| Leroux | $\tau (\rho \mat{R} + (1 - \rho) \mat{I})$ | you want a mix with one sparse matrix, and don't need to explain $\rho$ | `Leroux` |
| BYM2 | sparse for the pair $(\vect{b}, \vect{u}_*)$ | you want to say how much is shared; a good default | `BYM2` |

And there are things that none of them can do:

| Problem | What to do |
|:--|:--|
| You know where each reading was taken | Don't add them up. Use a field on a lattice or a mesh, as on [the precision page](#gp-precision-step-2). Areas are for data that come as areas. |
| The regions have very different sizes | A link says nothing about distance: the Philippine Sea and the Bali Sea count the same. Give the links weights, or use a field. |
| The buoys were all in one corner of the sea | The count is about this corner. The piece $\vect{v}$ takes up some of it, but it can't tell it from a sea that is really different. |
| You would draw the borders in another way | Then you get another map. Try it with other borders before you believe the first one. |
| The same regions every month | This is a product of a map and a time series, and the subject of 4.3 in [chapter 4](#gp-ch4). |

(gp-areas-end)=
## What to take away

You don't need a distance to have a Gaussian process. A list of who touches whom is enough, and it gives you the precision directly, with one number for each link. The covariance is there too, but you never have to look at it.

There are three things to remember about the matrix. The $\rho$ of a CAR is not a correlation. If only differences count, every separate part of the map needs a level of its own. And rescale the map before you put a prior on its size. BYM2 does the last one for you, and it replaces $\rho$ by a share that you can explain.

And two about the data. Check whether your counts are really coin flips, because this mattered far more here than the choice of the prior. And always fit the model without the map too, since it tells you what your neighbours were worth.

::::{dropdown} Words and symbols on this page

:::{glossary}
Areal data
: Data with one number for each region, such as a count or an average, where the places inside the region are not known.

Graph Laplacian
: The matrix $\mat{R} = \mat{D} - \mat{W}$ of a list of links: the number of neighbours on the diagonal, and −1 for each link.
:::

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $C$ | number of seas, and of separate parts of the map | 98, 10 | — |
| $n_i$, $y_i$ | days with a buoy, and how many of them were hot | $\mathbb{N}$ | days |
| $p_i$, $\eta_i$ | share of hot days, and the same in logits | $[0, 1]$, $\mathbb{R}$ | — |
| $\beta$, $\alpha_c$, $\sigma_\alpha$ | level of the world, level of part $c$, and how different the parts are | $\mathbb{R}$ | logits |
| $\vect{b}$ | what is special about each sea | $\mathbb{R}^{N}$ | logits |
| $\mat{W}$, $\mat{D}$, $d_i$ | who touches whom, and the number of neighbours | $\mathbb{R}^{N \times N}$, $\mathbb{N}$ | — |
| $\mat{Q}$, $\tau$, $\rho$ | precision of $\vect{b}$ in the CAR, its size, and how much a sea listens | $\mathbb{R}^{N \times N}$, $\mathbb{R}$ | 1/logits², — |
| $\mat{R}$, $\mat{R}_*$ | graph Laplacian, and the same rescaled | $\mathbb{R}^{N \times N}$ | — |
| $\vect{v}$, $\vect{u}_*$ | the piece of each sea alone, and the piece shared with the neighbours | $\mathbb{R}^{N}$ | — |
| $\sigma$, $\phi$ | how different the seas are, and which share of it is common to neighbours | $\mathbb{R}$, $[0, 1]$ | logits, — |
| $\vect{x}$, $\mat{A}$ | everything hidden in one vector, and what adds up to $\eta_i$ | $\mathbb{R}^{207}$, $\mathbb{R}^{51 \times 207}$ | logits, — |
::::
