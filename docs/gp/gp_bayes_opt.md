---
title: "18.1 · Bayesian optimisation and emulators: where did the sea floor jump?"
subtitle: "Gaussian processes · decide"
short_title: "18.1 Bayesian optimisation"
description: "An earthquake off Kamchatka made a tsunami, and eight recorders in the deep ocean saw it pass. Which piece of the sea floor went up? We can try any piece in a simulator, but each try costs a run. A GP looks at the runs so far and says which one to do next. It finds the best piece after about 24 runs, where a spread of 48 runs doesn't get close."
label: "gp-bayes-opt"
date: "2026-12-28"
keywords: ["Gaussian processes", "Bayesian optimisation", "expected improvement", "confidence bound", "Thompson sampling", "emulator", "surrogate", "tsunami", "inverse problem", "pyrox"]
abbreviations:
  GP: Gaussian process
  EI: expected improvement
  RMS: root mean square
---

+++ {"part": "abstract"}

Until now somebody else chose the readings, and we made the best of them. In this chapter the GP chooses. Here it chooses the runs of a simulator. We look for the piece of the sea floor that went up in the Kamchatka earthquake of July 2025, by comparing simulated tsunamis with eight recorders in the ocean. A GP learns from each run how well its neighbours would do, and a simple rule turns this into the next run. This finds the best piece in about 24 runs. A spread of 48 runs, or a rule that only goes where the GP is unsure, never finds it. The GP that is left over at the end is a copy of the simulator that costs nothing, but only where the search has been.

+++

(gp-bayes-opt-problem)=
## The problem

You have a function that you can only evaluate, one input at a time, and every evaluation costs you something: an hour on a cluster, a day in the lab, a week at sea. You don't want to know the function everywhere. You want its lowest point.

### Running example: Which piece of the sea floor went up?

On 29 July 2025, 23:24:52 UTC, one of the largest earthquakes ever recorded (magnitude 8.8) broke the fault under the sea off Kamchatka. The sea floor jumped, the water above it jumped too, and a tsunami went over the whole Pacific. In the open ocean it was only some centimetres high and hundreds of kilometres long. You wouldn't notice it on a ship. But there are pressure sensors on the sea floor, made for exactly this, and they saw it go by.

The seismometers say where the earthquake *began*, to a few kilometres. This is not what makes the tsunami. For this you need to know **which piece of the fault slipped**, and this can go on for hundreds of kilometres from there. We describe it with four numbers: how far its middle is along the trench and across it, its length and its width.

::::{figure}
:label: fig-gp-bayes-opt-film

:::{anywidget} figures/bayes_opt.mjs
:css: figures/start.css

{
  "figure": "film",
  "alt": "A map of the North Pacific with a ring of high water that runs from Kamchatka to the southeast. A black rectangle beside the coast marks the fault, and a cross at its northeastern end is where the earthquake began. Eight recorders lie on the way, from close to the fault to south of the Aleutian Islands"
}
:::

Our simulator, with the best piece that we found. Move the time.
::::

The simulator is a small one of our own. It takes the four numbers, computes how the sea floor bends [@okada1985], and lets the waves run over the real depths of the ocean. A run takes 0.28 s. That's cheap, and it has to be, since we want to repeat every search twelve times. **But we count runs and not seconds**, as if each took an hour. For the models that people use to decide about evacuations, or for a climate model, this isn't far off.

:::{aside}
**What it leaves out.** The same slip on the whole rectangle, cells of 0.2°, no friction, no dispersion. It's a toy for this method, and not a study of this earthquake.
:::

A run gives eight wave forms, and we want one number for how good it is:

$$
y = \frac{\text{RMS of (measured} - \text{simulated)}}{\text{RMS of measured}}
$$ (gp-bayes-opt-eq-score)

So 100 % means that you could have said "no wave". The amount of slip isn't one of the four numbers. Twice the slip makes twice the wave, so for each run we get the best slip by least squares, for free. **Always look for such unknowns first. Each one that you can solve for is one less to search.**

::::{figure}
:label: fig-gp-bayes-opt-waves

:::{anywidget} figures/bayes_opt.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "Eight small plots of the water level against time, measured and simulated. With the best source the simulated waves follow the measured ones, with the right time and nearly the right height. With the first guess they are almost flat"
}
:::

The first wave at the eight recorders. The first guess has the middle of the piece where the earthquake began, and it's as good as nothing.
::::

:::{dropdown} Code: a tsunami in a flat ocean

A smaller version of the same problem that you can run anywhere. The ocean is 5 km deep everywhere, the sea floor jumps along a line, and four recorders listen. We make the measured waves ourselves, so we know what the search should find.

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from jax.scipy.stats import norm
from pyrox_gp import GPPrior, PathwiseSampler
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
CELL, DEPTH, G = 20e3, 5000.0, 9.81  # m, m, m/s²
STEP = 0.5 * CELL / np.sqrt(G * DEPTH)  # s: half a cell for the fastest wave
east, north = np.meshgrid(np.arange(120) * 20.0, np.arange(100) * 20.0)  # km
RECORDERS = np.array([[70, 20], [62, 75], [95, 60], [30, 80]])  # columns and rows


@jax.jit
def simulate(source):
    """The level at the recorders at each step, for a sea floor that jumps by 1 m along a line."""
    x, y, length, width = source  # km: the middle, and the size
    along, across = north - y, east - x
    level = jax.nn.sigmoid((length / 2 - abs(along)) / 15) * jnp.exp(-0.5 * (across / (width / 2)) ** 2)

    def step(now, _):
        level, u, v = now
        u = u.at[:, 1:].add(-STEP * G * jnp.diff(level, axis=1) / CELL)
        v = v.at[1:].add(-STEP * G * jnp.diff(level, axis=0) / CELL)
        out = jnp.pad(u, ((0, 0), (0, 1)))[:, 1:] - u + jnp.pad(v, ((0, 1), (0, 0)))[1:] - v
        level = level - STEP * DEPTH * out / CELL
        return (level, u, v), level[RECORDERS[:, 1], RECORDERS[:, 0]]

    return jax.lax.scan(step, (level, 0 * level, 0 * level), length=150)[1]


truth, slip = [620.0, 900.0, 420.0, 110.0], 2.0
least, most = np.array([300.0, 500.0, 50.0, 40.0]), np.array([900.0, 1400.0, 700.0, 300.0])
measured = slip * np.asarray(simulate(truth)) + 0.02 * np.random.default_rng(0).normal(size=(150, 4))


def missed(u):
    """The share of the wave that a run misses, for a source in the unit box. The slip is free of charge."""
    wave = np.asarray(simulate(least + (most - least) * u))
    slip = max((wave * measured).sum() / (wave**2).sum(), 0)
    return np.sqrt(((measured - slip * wave) ** 2).sum() / (measured**2).sum())


print(f"the true source misses {missed((truth - least) / (most - least)):.1%}")
```
:::

(gp-bayes-opt-idea)=
## The idea

**ELI5: looking for the deepest point of a lake, from a boat, with a rope.** Each time you let the rope down, you know the depth at one place. Where do you go next? You could cross the lake in a regular pattern, but then you spend most of your time in the shallow parts. You could always stay next to the deepest place so far, but then you never find the hole on the other side. So you do what everybody does: you think about where it *could* be deeper, and go there. A GP writes down this "could".

:::{prf:algorithm} Bayesian optimisation
:label: gp-bayes-opt-alg

**Input:** an expensive function, a box of inputs, a number of runs.

1. Do a few runs, spread over the box.
2. Fit a GP to all runs so far, with its settings. This is the **emulator** ([Step 1](#gp-bayes-opt-step-1)).
3. Compute what a run is worth, at a few thousand places. This is cheap, since it asks the GP and not the function ([Step 2](#gp-bayes-opt-step-2)).
4. Do the run that is worth the most, and go back to 2.

**Output:** the best run, and an emulator.
:::

(gp-bayes-opt-model)=
## The model

:::{prf:assumption} A smooth score
:label: gp-bayes-opt-a1
:enumerator: A1

$$
f \sim \mathcal{GP}\left( \mu, k \right), \qquad k(\vect{x}, \vect{x}') = \sigma_f^2 \, \kappa\left( \sqrt{ \sum_{d=1}^{4} \frac{(x_d - x_d')^2}{\ell_d^2} } \right)
$$ (gp-bayes-opt-eq-prior)

$f(\vect{x})$ is the score of the source $\vect{x}$, and $\kappa$ is the Matérn-5/2 kernel. Each of the four numbers has its own length $\ell_d$, since 50 km across the trench change more than 50 km along it.
:::

:::{prf:assumption} The same answer every time
:label: gp-bayes-opt-a2
:enumerator: A2

$$
y_n = f(\vect{x}_n) + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2), \qquad \sigma_\varepsilon \ll \sigma_f
$$ (gp-bayes-opt-eq-noise)

A simulator has no noise. We still keep a very small one. It holds the ripples that come from the cells of the grid, and it keeps the matrix healthy when two runs are close together.
:::

:::{prf:assumption} Settings from very few runs
:label: gp-bayes-opt-a3
:enumerator: A3

The seven settings ($\mu$, $\sigma_f$, $\sigma_\varepsilon$ and four lengths) have priors, and after each run we take their most likely values.
:::

The last one is not a detail. After eight runs you have eight numbers for seven settings. Without a prior on the lengths, the fit may say that everything is flat, and the search stops where it is. We've seen in [13.3](#gp-ridge) how weak such data are.

(gp-bayes-opt-step-1)=
### Step 1: An emulator

Uses [A1](#gp-bayes-opt-a1) to [A3](#gp-bayes-opt-a3).

There's nothing new here. After $N$ runs, the GP gives a mean $m_*$ and a variance $v_*$ at any source that we haven't tried:

$$
f(\vect{x}_*) \mid \vect{y} \sim \mathcal{N}(m_*, v_*)
$$ (gp-bayes-opt-eq-posterior)

People who work with simulators call this an emulator, or a surrogate [@sacks1989]. It answers in microseconds what the simulator would say, and how far off this may be.

(gp-bayes-opt-step-2)=
### Step 2: What is a run worth?

Uses [Step 1](#gp-bayes-opt-step-1).

Let $f^\star$ be the lowest score so far. If the new run gives $f$, then we have won $f^\star - f$, or nothing if it's worse. We don't know $f$ yet, but we have its distribution, so we take the average:

$$
\mathrm{EI}(\vect{x}_*) = \mathbb{E}\left[ \max(f^\star - f(\vect{x}_*), 0) \right]
$$ (gp-bayes-opt-eq-win)

This is the **expected improvement** [@jones1998]. With $f = m_* + \sqrt{v_*} \, \epsilon$ and $\epsilon$ standard normal, we only win if $\epsilon < z$:

$$
\mathrm{EI}(\vect{x}_*) = \int_{-\infty}^{z} \left( f^\star - m_* - \sqrt{v_*} \, \epsilon \right) \varphi(\epsilon) \, \mathrm{d}\epsilon, \qquad z = \frac{f^\star - m_*}{\sqrt{v_*}}
$$ (gp-bayes-opt-eq-integral)

The first two terms give the cumulative distribution $\Phi(z)$. For the third one we need $\int_{-\infty}^z \epsilon \, \varphi(\epsilon) \, \mathrm{d}\epsilon = -\varphi(z)$. Together:

:::{important} Expected improvement
$$
\mathrm{EI}(\vect{x}_*) = \underbrace{(f^\star - m_*) \, \Phi(z)}_{\text{it looks good there}} + \underbrace{\sqrt{v_*} \, \varphi(z)}_{\text{we don't know}}
$$ (gp-bayes-opt-eq-ei)
:::

The two terms are the two things that you want from the next run. Go where the emulator says that it's good, and go where it isn't sure. Nobody had to say how much of each.

**A quick check.** At a place where we already have a run, $v_* = 0$ and $m_* \ge f^\star$, so $z \to -\infty$ and the EI is zero. We never do the same run twice ✓

There are two other rules that you'll meet everywhere:

- **The lower bound**, $m_* - \beta \sqrt{v_*}$. Go where the score could be lowest, if you're optimistic by $\beta$ standard deviations. (For a maximum it's the upper bound, hence its usual name UCB.) There are proofs of how fast this finds the optimum if $\beta$ grows slowly [@srinivas2012]. We take $\beta = 2$.
- **The largest doubt**, $v_*$ alone. This is the right rule if you want to know the function everywhere. We take it as a warning.

::::{figure}
:label: fig-gp-bayes-opt-line

:::{anywidget} figures/bayes_opt.mjs
:css: figures/start.css

{
  "figure": "trench",
  "alt": "The share of the wave that is missed against the place of the fault along the trench. A blue band goes through three runs and is wide between them. A dashed curve, the truth, has its lowest point at 240 kilometres. Below, a green curve shows what a run is worth, with two hills on both sides of the best run"
}
:::

One unknown: we move the piece along the trench and keep its other three numbers. Press "Next run" a few times, with each rule.
::::

(gp-bayes-opt-step-3)=
### Step 3: Two unknowns, then four

Uses [Step 2](#gp-bayes-opt-step-2).

With one unknown you could simply do 20 runs and look at them. With two, a grid of 20 by 20 is already 400. With four it's 160,000. A GP doesn't need a grid.

::::{figure}
:label: fig-gp-bayes-opt-plane

:::{anywidget} figures/bayes_opt.mjs
:css: figures/start.css

{
  "figure": "plane",
  "alt": "Three maps with the place along the trench and across it. The emulator's guess after five runs has a low spot near the middle, what a run is worth has its peak beside the best run, and the truth has a narrow low spot at about 240 kilometres"
}
:::

Two unknowns. Compare the first and the last map after ten runs. The emulator is right around the low spot, and it has no idea about the corners. It doesn't need one.
::::

How do we find the largest EI in four dimensions? It has many small hills, and between them it's flat. So we don't climb. We throw 2,000 random points into the box and 1,000 around the best run so far, and take the best one. The emulator gives all of them in a few milliseconds.

:::{dropdown} Code: the emulator, the rule and the loop

pyrox has the GP. The rule is two lines. There is one trick: all 40 runs have a place in the arrays from the start, and a mask says which ones we have done (`mask=`, `True` for a run that exists). Then all arrays keep their size, and JAX compiles only once.

```python
def gp(s, X):
    """The emulator: a Matérn GP with a length for each input."""
    return GPPrior(kl.Matern(nu=2.5, lengthscale=jnp.exp(s[:4]), variance=jnp.exp(2 * s[4])), X, jitter=1e-6), jnp.exp(2 * s[5])


@jax.jit
@jax.value_and_grad
def loss(s, X, y, done):
    prior, noise = gp(s, X)
    doubt = jnp.r_[(s[:4] + 0.7) / 0.7, s[4], s[5] + 5]  # priors of the settings, in units of their spread
    return 0.5 * doubt @ doubt - prior.log_marginal(y, noise, mask=done)


def emulator(X, y, done=None):
    done = np.ones(len(y), bool) if done is None else done
    s = minimize(loss, [-0.7] * 4 + [0, -5], args=(X, y, done), jac=True, method="L-BFGS-B").x
    prior, noise = gp(jnp.asarray(s), jnp.asarray(X))
    return prior.condition(jnp.asarray(y), noise, mask=jnp.asarray(done))


@jax.jit
def predict(model, at):
    return model.predict_mean(at), jnp.sqrt(jnp.maximum(model.predict_var(at), 1e-12))


def improvement(model, at, best, key):
    mean, sd = predict(model, at)
    z = (best - mean) / sd
    return (best - mean) * norm.cdf(z) + sd * norm.pdf(z)


def search(worth, runs=40, first=8, seed=0):
    rng = np.random.default_rng(seed)
    X, y = rng.random((runs, 4)), np.zeros(runs)
    y[:first] = [missed(u) for u in X[:first]]
    for n in range(first, runs):
        shift, scale, best = y[:n].mean(), y[:n].std(), y[:n].min()
        # the runs that aren't there yet are masked: so all arrays keep their size, and JAX compiles once
        model = emulator(X, (y - shift) / scale, np.arange(runs) < n)
        near = [X[y[:n].argmin()] + w * rng.normal(size=(300, 4)) for w in (0.03, 0.1)]
        at = np.concatenate([rng.random((1000, 4)), *near]).clip(0, 1)
        X[n] = at[int(jnp.argmax(worth(model, at, (best - shift) / scale, jax.random.key(n))))]
        y[n] = missed(X[n])
    return X, y


X, y = search(improvement)
print(f"after 8 runs {y[:8].min():.1%}, after 40 {y.min():.1%}: {np.round(least + (most - least) * X[y.argmin()])}")
```

The true source misses 18.8 %, since we have added noise to the recorders.
:::

(gp-bayes-opt-step-4)=
### Step 4: Several runs at the same time

Uses [Step 1](#gp-bayes-opt-step-1), and the draws of [8.2](#gp-pathwise).

EI and the bound give you **one** next run. If your cluster has place for four, what are the other three? The second-best place is usually right next to the best one.

Here is a nice way out. Draw a whole function from the GP, and go to *its* lowest point:

$$
f^{(s)} \sim p(f \mid \vect{y}), \qquad \vect{x}_{N+s} = \arg\min_{\vect{x}} f^{(s)}(\vect{x}), \qquad s = 1, \dots, 4
$$ (gp-bayes-opt-eq-thompson)

This is **Thompson sampling** [@thompson1933]. Each draw is a possible truth, so a place gets a run as often as it is the lowest point of a possible truth. Four draws give four different places, without another rule to spread them. And we know from [7.2](#gp-matheron) how to get a draw that is a function: random waves plus a correction at the runs.

:::{dropdown} Code: the other two rules

```python
def bound(model, at, best, key):
    mean, sd = predict(model, at)
    return 2 * sd - mean


@jax.jit
def thompson(model, at, best, key):
    return -PathwiseSampler(model, n_features=1024).sample_paths(key, n_paths=1)(at)[0]


for rule in (bound, thompson):
    print(f"{rule.__name__}: {search(rule)[1].min():.1%}")
```

The draw did worse here than the other two. It's one search from one start, so don't make a rule out of it. That's what the next section is for.
:::

(gp-bayes-opt-test)=
## Does it hold?

### Which rule?

Twelve searches for each rule. All rules get the same eight first runs, and those are different in each search.

::::{figure}
:label: fig-gp-bayes-opt-race

:::{anywidget} figures/bayes_opt.mjs
:css: figures/start.css

{
  "figure": "race",
  "alt": "The best score so far against the number of runs. Expected improvement falls from 57 to 38 percent in 24 runs. Nelder-Mead needs 48 runs for the same. An even spread stays above 50 percent, and the rule of the largest doubt hardly moves"
}
:::

The median of twelve searches. With two rules in the plot, the band has the middle ten of them.
::::

| Best score after | 16 runs | 24 runs | 48 runs | 48 runs, the worst search |
|---|--:|--:|--:|--:|
| An even spread | 53.4 % | 51.6 % | 50.8 % | 58.9 % |
| The largest doubt | 56.7 % | 56.7 % | 55.6 % | 65.6 % |
| Downhill, without a GP (Nelder–Mead) | 44.7 % | 42.7 % | 37.8 % | 44.2 % |
| **Expected improvement** | 43.6 % | **38.1 %** | 37.4 % | 44.0 % |
| The lower bound | 42.6 % | 38.1 % | 37.4 % | 44.0 % |
| Thompson, one by one | 45.8 % | 41.8 % | 37.4 % | 44.0 % |
| Thompson, four at a time | 46.8 % | 42.0 % | 37.5 % | 44.0 % |

- **The best that anyone found is 37.4 %.** Expected improvement gets there in half the runs of a good downhill method.
- **The largest doubt is the worst of all**, even worse than a plain spread. The doubt is always largest at the edges of the box, and in four dimensions there are a lot of edges. A typical run of this rule has two of its four numbers at the end of their range. The tsunami didn't come from there.
- **EI and the bound are equally good.** Don't spend your time on choosing between them.
- **Four Thompson runs side by side cost almost nothing.** After 48 runs they are as good as one by one, and you've waited for 10 rounds and not for 40.
- **It can fail.** One search in twelve ended in a second valley, with a piece that is nearly twice as wide and closer to the trench, at 44 %. The only way to notice is to start again from other first runs.

### Is the emulator any good?

After the search you have a GP with 48 runs. People like to use it as a copy of the simulator, so let's test it, with new runs that no search has seen.

| Emulator from the runs of | Error in the whole box | 90 % ranges hold | Error around the best source | 90 % ranges hold |
|---|--:|--:|--:|--:|
| an even spread | **0.044** | 90 % | 0.087 | 44 % |
| the largest doubt | 0.057 | 83 % | 0.162 | 14 % |
| expected improvement | 0.058 | 95 % | **0.042** | 85 % |
| the lower bound | 0.071 | 96 % | 0.043 | 88 % |

(The unit is the score, so 0.04 are four points of misfit.)

**An emulator is good where its runs are.** The one from the spread looks fine on average, and it has a perfect 90 % in the whole box. But the box is mostly flat, and around the best source, which is the only place where you'd use it, it's twice as wrong as it says or worse. **So test an emulator where you will use it.** An average over the box hides this.

:::{dropdown} Code: the same test in the flat ocean

```python
rng = np.random.default_rng(1)
spread = rng.random((40, 4))
ends = {"spread runs": (spread, np.array([missed(u) for u in spread])), "the search's runs": (X, y)}
top = (np.array(truth) - least) / (most - least)
exams = {"everywhere": rng.random((100, 4)), "around the best": (top + 0.1 * rng.uniform(-1, 1, (100, 4))).clip(0, 1)}
for name, (runs, values) in ends.items():
    model = emulator(runs, (values - values.mean()) / values.std())
    for where, at in exams.items():
        off = values.mean() + values.std() * np.asarray(predict(model, at)[0]) - [missed(u) for u in at]
        print(f"{name}, {where}: wrong by {np.sqrt((off**2).mean()):.3f}")
```
:::

### And the earthquake?

::::{figure}
:label: fig-gp-bayes-opt-answer

:::{anywidget} figures/bayes_opt.mjs
:css: figures/start.css

{
  "figure": "answer",
  "alt": "A map of the sea off southern Kamchatka. The best rectangle starts at the cross where the earthquake began and goes 400 kilometres to the southwest along the coast. Its seaward side went up by up to two metres, and the side of the coast went down"
}
:::

The best piece: 396 km long and 106 km wide, with a slip of 4.2 m. The cross is where the earthquake began.
::::

The earthquake began at one end and ran to the southwest for about 400 km. Published studies, with much better models and many more data, have the same direction and 400 to 500 km [@ruizangulo2025; @liu2026]. We found it with eight pressure sensors, a page of code and 24 runs.

Now a harder question. The tsunami took more hours to cross the ocean. What does the best run say about recorders that it was never compared with?

::::{figure}
:label: fig-gp-bayes-opt-ahead

:::{anywidget} figures/bayes_opt.mjs
:css: figures/start.css

{
  "figure": "ahead",
  "alt": "Nine small plots of the first wave at recorders from south of Japan to California and Samoa, four to nine hours after the earthquake. The forecasts arrive on time, and their peaks are lower than the measured ones"
}
:::

Nine recorders on the other side of the ocean.
::::

**The wave comes on time, to 4 minutes after up to 9 hours. And it's about 30 % too low.** At San Francisco you'd know when, but you'd be too relaxed about how much.

Our magnitude is also too low: 8.5, where the seismometers say 8.8. So our slip times area is almost three times too small. Two things point in this direction, though we haven't separated them. A rectangle with the same slip everywhere can't have the strong patch that the published models have. And a least-squares fit makes a wave smaller whenever its shape is not quite right.

:::{admonition} The error bars that we don't have
:class: warning

We did the fit again without each of the recorders. The middle of the piece moves by at most 6 km, the length by 9 km, the magnitude by 0.01. It's tempting to write this down as the uncertainty. But the magnitude is wrong by 0.3! All these runs have the same simplified fault and the same ocean, so they are all wrong together. **A search finds the best input of your simulator. It says nothing about the simulator.** For this you need a term for the model's own error, as in [12.1](#gp-mean-step-6).
:::

(gp-bayes-opt-cost)=
## What it costs

| What | Work | Here |
|---|---|--:|
| one run | whatever it is | 0.28 s |
| fit the emulator, for each step of the optimiser | $\mathcal{O}(N^3)$ | $N \le 48$, nothing |
| ask it at $M$ candidates | $\mathcal{O}(M N^2)$ | 3,000 candidates, some ms |
| one search | 48 runs | 14 s for the runs, about 7 s to think |

So the thinking costs 0.15 s per run. If your function takes a millisecond, don't do this, and use a normal optimiser with many starts. If it takes a minute or more, the thinking is free.

:::{admonition} Look inside the simulator first
:class: tip dropdown

We've treated the simulator as a black box, because this page is about that case. This one isn't black. The waves are *linear* in how much the sea floor goes up. So the tsunami warning centres compute the waves of many small pieces once, long before any earthquake. Then they only have to find the right sum of them, which is a linear regression with no runs at all.

And if you have the gradient of your simulator, you get five numbers here and not one, for the price of a few runs. Use it.
:::

(gp-bayes-opt-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-bayes-opt-a1), smooth | the score jumps, or there's a sharp valley in a flat plain | the runs circle around one place, and the score doesn't get better | search the logarithm of the score, or emulate the output and not the score |
| [A1](#gp-bayes-opt-a1), one length everywhere | far away nothing changes, and near the best everything does | too sure near the best | a smaller box in a second round |
| [A2](#gp-bayes-opt-a2), no noise | the function is an experiment or a random simulation | it chases one lucky value | a real noise, and $f^\star$ from the GP's mean and not from the readings |
| [A3](#gp-bayes-opt-a3), settings from few runs | the first runs are all on the plateau | the lengths are huge, the doubt is tiny, and it stops | more first runs, stronger priors |
| four unknowns | there are 20 or more | the doubt is large everywhere, and EI goes to the edges | find out which ones count, or use gradients |

About the "emulate the output" in the first row: the score is a crumpled version of eight wave forms, and the wave forms themselves are easier to learn [@astudillo2019]. We tried it, with one GP for each of the first seven principal components of the waves. (It's the last button in [the race](#fig-gp-bayes-opt-race).) After 16 runs it's ahead (41.5 % against 43.6 %). At the end it isn't (37.7 % against 37.4 %), maybe because the components are learned from the same few runs. We'd take it if we had only 15.

(gp-bayes-opt-which)=
## Which one to use

| You want | Take |
|---|---|
| the lowest point, one run at a time | expected improvement |
| the same, and many runs can go side by side | Thompson sampling |
| the lowest point of a cheap function | a normal optimiser, many starts |
| an emulator for the whole box | an even spread |
| an emulator near the best inputs | expected improvement, then test it there |
| to know a *field* with few sensors | [18.2](#gp-sensors) |

If you remember one thing: **a GP's doubt isn't a goal.** Alone it sends you to the edges. It gets useful when you say what you want, and then the doubt tells you where you could still get it.

(gp-bayes-opt-chapter)=
## What comes next

Here the reading that came back changed what we did next. In [18.2](#gp-sensors) we have to say where *all* sensors go before the first one has measured anything. With a GP this is possible, because its variance doesn't depend on the readings.

(gp-bayes-opt-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$ | a source: its middle along and across the trench, its length, its width | $\mathbb{R}^{4}$ | km |
| $f(\vect{x})$ | the score: the share of the wave that is missed | $\mathbb{R}$ | — |
| $y_n$, $\varepsilon_n$ | the score of run $n$, and its small noise | $\mathbb{R}$ | — |
| $m_*$, $v_*$ | mean and variance of the emulator at a new source | $\mathbb{R}$ | — |
| $f^\star$ | the lowest score so far | $\mathbb{R}$ | — |
| $z$ | how far $f^\star$ is above the mean, in standard deviations | $\mathbb{R}$ | — |
| $\Phi$, $\varphi$ | cumulative distribution and density of the standard normal | $\mathbb{R}$ | — |
| $\beta$ | how optimistic the bound is | 2 | — |
| $f^{(s)}$ | a draw of the whole function | $\mathbb{R}^4 \to \mathbb{R}$ | — |
| $\mu$, $\sigma_f$, $\sigma_\varepsilon$, $\ell_d$ | settings: mean, size, noise, lengths | $\mathbb{R}$ | —, and km for $\ell_d$ |
| $N$, $M$ | runs, candidates | 48, 3,000 | — |
:::

The data, the simulator, the runs and the drawing code are in GeoBench, in [`reports/gp-sea-floor/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-sea-floor).
