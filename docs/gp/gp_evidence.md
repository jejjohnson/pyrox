---
title: "17.1 · Evidence, leave-one-out, and why they disagree"
subtitle: "Gaussian processes · check"
short_title: "17.1 Evidence and leave-one-out"
description: "Some people see a clock in the Greenland ice: every 1,470 years it got warm. We ask a Gaussian process twice. The evidence says no, and how loudly depends on a prior that nobody thinks about. Leave-one-out says that it doesn't matter. Both are right, because they answer different questions."
label: "gp-evidence"
date: "2026-12-28"
keywords: ["Gaussian processes", "model comparison", "marginal likelihood", "evidence", "leave-one-out", "cross-validation", "Bayes factor", "Dansgaard-Oeschger", "ice core", "NGRIP", "gaussx"]
abbreviations:
  GP: Gaussian process
  RBF: radial basis function
---

+++ {"part": "abstract"}

We have two models for the same data. Which one is better? There are two popular scores for this, and both come from the same Cholesky factor. The evidence asks how well a model predicted **all** readings, starting from nothing. Leave-one-out asks how well it predicts **one** reading if it has all the others. We use both on an ice core from Greenland and ask if there is a clock in it. One says no, the other one shrugs. Then we put a clock into made-up cores and see that leave-one-out hardly rewards it there either. At the end, we hide pieces of the core and see which score chooses the better settings.

+++

(gp-evidence-problem)=
## The problem

So far we took a kernel, found its settings with the evidence, and trusted the result. In [Part III](#gp-unknowns) we also asked what the evidence prefers. In this last part we use our models for something, so we should first check if they're any good. This page compares models with each other. The [next one](#gp-scores) checks one model against new data.

### Running example: A clock in the ice?

During the last ice age, Greenland got warm more than twenty times. Each time, the temperature rose by some 10 °C within a few decades, and then it took centuries to get cold again. These are the Dansgaard–Oeschger events. They're probably related to the overturning of the Atlantic, which may switch between a strong and a weak state. You see them in the ice core NGRIP, in the share of heavy oxygen in the ice ($\delta^{18}\mathrm{O}$): the warmer the air, the more of it [@ngrip2004].

Around the year 2000, people noticed that the time between two events is often about 1,470 years, or a multiple of it [@schulz2002]. That would be a clock! And a clock needs somebody who winds it up, for example the sun. Others answered that random events do this too, if you look at them for long enough [@ditlevsen2007].

**So is there a clock with a period of 1,470 years in the ice?**

::::{figure}
:label: fig-gp-evidence-core

:::{anywidget} figures/evidence.mjs
:css: figures/start.css

{
  "figure": "core",
  "alt": "A line of the oxygen isotopes from 50 to 30 thousand years ago. It jumps up ten times and falls back slowly each time. A flat wave with a period of 1,470 years goes through it. Some of its tops meet a warm event, and others don't"
}
:::

20,000 years of the core, and the most likely wave for each period. Try to find a good clock with your eyes first.
::::

We take the readings from 50 to 30 thousand years ago. Each is an average over 20 years, so there are 1,000 of them. The ages come from counting the layers of the winters one by one [@svensson2008].

:::{dropdown} Code: the ice core

The file is from NOAA's archive for paleoclimate. No login is needed.

```python
import urllib.request

import gaussx_infer as gi
import jax
import jax.numpy as jnp
import kernellib as kl
import lineax as lx
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)
FILE = "https://www.ncei.noaa.gov/pub/data/paleo/icecore/greenland/summit/ngrip/gicc05-60ka-20yr.txt"
text = urllib.request.urlopen(FILE).read().decode("latin-1")
rows = [row.split() for row in text.split("Column 4")[1].splitlines()[1:] if row.strip()]
age, _, isotopes, _ = np.array(rows, float).T
span = (age > 30_000) & (age <= 50_000)
t, y = age[span] / 1000, isotopes[span] - isotopes[span].mean()  # thousand years ago, per mille
print(f"{len(t)} readings, they vary by {y.std():.1f} per mille")
```
:::

(gp-evidence-idea)=
## The idea

**ELI5: two exams.** You want to know which of two students understands the tides. In the first exam, they predict the water level on day 1, then you show them day 1 and they predict day 2, and so on for a year. All points count, also the ones from the first days when they knew nothing. This is the evidence. In the second exam, they get the whole year with one day blacked out, and they fill it in. You do this for every day. This is leave-one-out. A student who has no idea of the moon but can draw a line between yesterday and tomorrow is great in the second exam.

:::{prf:algorithm} Compare two models with both scores
:label: gp-evidence-alg

**Input:** readings $\vect{y}$, and a covariance matrix $\mat{A}$ (kernel plus noise) for each model.

1. Factorise $\mat{A}$ and compute the log evidence ([Step 1](#gp-evidence-step-1)).
2. From the same factor, take $\mat{A}^{-1} \vect{y}$ and the diagonal of $\mat{A}^{-1}$, and get all leave-one-out predictions at once ([Step 2](#gp-evidence-step-2)).
3. Compare the *differences* between the models. If they agree, you're done.
4. If they don't, look for the reason: a prior that is too wide ([Step 3](#gp-evidence-step-3)), or neighbours that already know the answer ([Step 4](#gp-evidence-step-4)).
5. Leave out what will be missing when you use the model: a reading, a day, a pass ([Step 5](#gp-evidence-step-5)).

**Output:** a choice, and what it is good for.
:::

(gp-evidence-model)=
## The model

:::{prf:assumption} Red noise
:label: gp-evidence-a1
:enumerator: A1

$$
f \sim \mathcal{GP}(0, k), \qquad k(t, t') = \sigma_f^2 \exp\left( -\frac{\lvert t - t' \rvert}{\ell} \right)
$$ (gp-evidence-eq-red)

This is the Matérn-1/2 kernel. The climate wanders around, and forgets where it was after a time $\ell$. For climate records this is the usual model for "nothing special happens here".
:::

:::{prf:assumption} Noise
:label: gp-evidence-a2
:enumerator: A2

$$
y_n = f(t_n) + \varepsilon_n, \qquad \varepsilon_n \sim \mathcal{N}(0, \sigma^2)
$$ (gp-evidence-eq-noise)

Snow is blown around by the wind, so a core is never the climate alone. The readings have an unknown mean with a wide prior (5 ‰). Together this gives the covariance matrix $\mat{A}$ of the readings.
:::

:::{prf:assumption} A clock
:label: gp-evidence-a3
:enumerator: A3

$$
c(t) = a \cos\left( \frac{2 \pi t}{P} \right) + b \sin\left( \frac{2 \pi t}{P} \right), \qquad a, b \sim \mathcal{N}(0, w^2)
$$ (gp-evidence-eq-clock)

The second model has all of the above, plus a wave with the period $P$. We don't know its height and its phase, so its two weights get a prior with the spread $w$. **Remember this $w$.**
:::

The best settings for the red noise are $\sigma_f = 1.8$ ‰, $\ell = 560$ years and $\sigma = 0.67$ ‰. We keep them for the model with the clock. (If we fit them again together with the clock, the evidence changes by less than 0.1 nats.)

(gp-evidence-step-1)=
### Step 1: The evidence is a chain of predictions

Uses [A1](#gp-evidence-a1) and [A2](#gp-evidence-a2).

You know the evidence as one big Gaussian:

$$
\log p(\vect{y}) = -\frac{1}{2} \vect{y}^\top \mat{A}^{-1} \vect{y} - \frac{1}{2} \log \lvert \mat{A} \rvert - \frac{N}{2} \log 2 \pi
$$ (gp-evidence-eq-evidence)

But we can also take it apart, one reading after the other:

$$
\log p(\vect{y}) = \sum_{n=1}^{N} \log p(y_n \mid y_1, \dots, y_{n-1})
$$ (gp-evidence-eq-chain)

This isn't an approximation. **The evidence is the sum of $N$ forecasts, and the first one is made from the prior alone.** The Cholesky factor does this for you: row $n$ of $\mat{L}$ has the standard deviation of forecast $n$ on its diagonal.

The sum is the same for any order of the readings. So let's take random orders, and look at how much better a model is than red noise after $n$ readings:

::::{figure}
:label: fig-gp-evidence-chain

:::{anywidget} figures/evidence.mjs
:css: figures/start.css

{
  "figure": "chain",
  "alt": "The gain over red noise against the number of readings. For a clock with a wide prior it falls to minus 5 nats within the first hundred readings, and then it stays flat until all 1,000 are seen. For a smooth kernel it keeps falling, to minus 32"
}
:::

Average over 200 random orders. The height at the end is the evidence.
::::

- **The clock loses everything at the beginning.** It has said that a wave of 10 ‰ is possible, and this is a bad forecast for the first few readings. After about a hundred readings it has learned that the wave is small. From then on it predicts as well as red noise, but it never gets its points back.
- **The smooth kernel (RBF) loses points all the time.** The climate jumps, this kernel can't, and more readings don't help.

So a model can be bad at the beginning, or bad at the end. The evidence adds up both.

(gp-evidence-step-2)=
### Step 2: Leave-one-out is the end of the chain

What if you only care about the end? You have your readings, you won't start from nothing again, and you want to know how well the next one is predicted. Then we hide each reading once and predict it from the others ({term}`leave-one-out <Leave-one-out>`). This sounds like $N$ fits, but we get all of them from the inverse that we have already [@rasmussen2006]:

$$
\mu_{-n} = y_n - \frac{[\mat{A}^{-1} \vect{y}]_n}{[\mat{A}^{-1}]_{nn}}, \qquad \sigma_{-n}^2 = \frac{1}{[\mat{A}^{-1}]_{nn}}
$$ (gp-evidence-eq-loo)

$$
\mathrm{LOO} = \sum_{n=1}^{N} \log \mathcal{N}(y_n \mid \mu_{-n}, \sigma_{-n}^2)
$$ (gp-evidence-eq-score)

$\mu_{-n}$ and $\sigma_{-n}^2$ are the prediction for reading $n$ from all others, with the noise included. In gaussx this is `leave_one_out_cv`.

Compare this with the chain. The last step of the chain predicts one reading from the other $N - 1$. Averaged over all orders, this *is* leave-one-out, divided by $N$. So in the figure above,

- the **height** at the end is the difference in evidence, and
- the **slope** at the end is the difference in leave-one-out, per reading.

:::{admonition} Leave out one, two, three, …
:class: note dropdown

If you leave out two readings at a time, and three, and so on up to all of them, and average all of these scores in the right way, you get the evidence back [@fong2020]. So the evidence is a kind of cross-validation too. It just includes the cases with almost no training data. If these cases aren't interesting for you, there's a middle way: skip the first part of the chain and add up the rest, which is called the conditional evidence [@lotfi2022].
:::

Now we have both scores for our two first models:

| | Evidence | Leave-one-out | Error of a hidden reading |
|---|--:|--:|--:|
| red noise | −1,351.4 | −1,221.2 | 0.82 ‰ |
| a smooth kernel | −1,383.1 | −1,244.4 | 0.84 ‰ |
| **difference** | **−31.7** | **−23.2** | |

Both say the same: take the red noise. This is what you should expect if a model is bad from the first to the last reading. Look at the errors too: they're nearly the same! The two scores see the difference mostly in the error bars.

:::{dropdown} Code: two kernels, two scores

```python
def kernel(kind, size, reach):
    return kl.Matern(nu=0.5, lengthscale=reach, variance=size**2) if kind == "red noise" else kl.RBF(lengthscale=reach, variance=size**2)


def covariance(kind, s):
    size, reach, noise = jnp.exp(s)
    return kernel(kind, size, reach)(t[:, None], t[:, None]) + 5.0**2 + noise**2 * jnp.eye(len(t))


def evidence(A):
    return gi.gaussian_log_prob(jnp.zeros(len(t)), lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag), y)


def left_out(A):
    return gi.leave_one_out_cv(lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag), y, diag_inv_method="cholesky")


fitted = {}
for kind in ("red noise", "smooth"):
    slope = jax.jit(jax.value_and_grad(lambda s, kind=kind: -evidence(covariance(kind, s))))
    best = minimize(slope, np.log([2.0, 0.3, 0.6]), jac=True, method="L-BFGS-B").x
    A = fitted[kind] = covariance(kind, best)
    one = left_out(A)
    print(f"{kind}: evidence {evidence(A):.1f}, leave-one-out {one.loo_log_likelihood:.1f}, a reading is wrong by {jnp.sqrt(jnp.mean((one.loo_means - y) ** 2)):.2f} per mille")
```
:::

(gp-evidence-step-3)=
### Step 3: The clock, asked twice

Uses [A3](#gp-evidence-a3).

Now we add a clock, for all periods from 500 to 6,000 years. A clock only adds two columns $\mat{H}$ (the cosine and the sine) to the covariance, $\mat{A} + w^2 \mat{H} \mat{H}^\top$, so we don't need a new factor for each period.

::::{figure}
:label: fig-gp-evidence-scan

:::{anywidget} figures/evidence.mjs
:css: figures/start.css

{
  "figure": "scan",
  "alt": "The gain from a clock against its period. The evidence goes up and down between minus 5 and plus 1.3 nats, with its highest point at 1,520 years. Leave-one-out is a flat line at zero. If the prior of the weights gets wider, the evidence falls as a whole and leave-one-out stays"
}
:::

Move the slider, and look at which line moves.
::::

**There is a peak close to the claimed period!** The best clock has 1,520 years. But it gains only 1.3 nats, and we had to try 300 periods to find it. If we don't know the period before (all are equally likely, on a logarithmic axis), the gain is the average of $\exp(\text{gain})$ over all periods, and this is −1.1 nats. So the evidence is slightly against a clock, about 3 to 1. For exactly 1,470 years it is −0.7, or 2 to 1.

Now the prior. How large is $w$? We took 1 ‰, since the events are a few ‰ high. Someone else may say "I don't know, so I take 100 ‰ to be safe":

| Prior spread $w$ | Evidence, for 1,470 years | Leave-one-out |
|--:|--:|--:|
| 0.1 ‰ | +0.2 | +0.01 |
| 0.2 ‰ | +0.5 | +0.02 |
| 1 ‰ | −0.7 | +0.01 |
| 10 ‰ | −5.1 | +0.01 |
| 100 ‰ | −9.7 | +0.01 |

**The same data and the same wave, and the evidence goes from "maybe" to 17,000 to 1 against it.** Even the sign depends on $w$! For wide priors, each factor of 10 in $w$ costs $\log 10 = 2.3$ nats for each of the two weights, and the data have nothing to say about this. You have promised that the wave can be huge, and you pay for this promise.

For *predictions* a wide prior is harmless, since 1,000 readings overrule it. That's why we're so used to it. For *comparing models with the evidence* it isn't. If you can't defend your $w$, then don't report the evidence as one number, but as a row for several $w$.

:::{admonition} This has a name
:class: tip dropdown

Statisticians know this as Lindley's or Bartlett's paradox. In a GP it's easy to run into it, since many things have a wide prior "to be safe": the mean, a trend, the weights of known patterns such as tides. As long as both models have the same wide prior, its price cancels. In our example, all models have the same wide prior on the mean. Trouble starts if only one of them has it.
:::

:::{dropdown} Code: a clock with four priors

```python
A = fitted["red noise"]
angle = 2 * np.pi * t / 1.47
H = jnp.stack([jnp.cos(angle), jnp.sin(angle)], 1)
for width in (0.1, 1.0, 10.0, 100.0):
    B = A + width**2 * H @ H.T
    print(f"width {width:5.1f}: evidence {evidence(B) - evidence(A):+.2f}, leave-one-out {left_out(B).loo_log_likelihood - left_out(A).loo_log_likelihood:+.2f}")
```
:::

(gp-evidence-step-4)=
### Step 4: Would leave-one-out see a clock?

Leave-one-out said +0.01. Is this a "no"? To find out, we make cores where we know the answer. We draw red noise with the settings from above, add a clock of 1,470 years with a known height and a random phase, and ask again. 500 cores for each height.

::::{figure}
:label: fig-gp-evidence-planted

:::{anywidget} figures/evidence.mjs
:css: figures/start.css

{
  "figure": "planted",
  "alt": "How often each score says that there is a clock, against its true height. Without a clock, the evidence says yes in 4 percent of the cores, and leave-one-out in 18. At 1 per mille it is 98 and 90 percent. The typical gain at 1 per mille is 6 nats for the evidence and 0.2 for leave-one-out"
}
:::

Made-up cores with a real clock. Switch to "How sure it is".
::::

"Yes" means a gain above zero:

| A clock of … | Evidence says yes | typical gain | Leave-one-out says yes | typical gain |
|---|--:|--:|--:|--:|
| 0 ‰, no clock | 4 % | −2.3 | **18 %** | −0.03 |
| 0.5 ‰ | 42 % | −0.4 | 58 % | +0.02 |
| 1 ‰ | 98 % | +6.1 | 90 % | **+0.20** |
| 2 ‰ | 100 % | +32 | 100 % | +0.96 |

A clock of 2 ‰ is as high as the standard deviation of the whole record. The evidence is absolutely sure ($e^{32}$ to 1), and leave-one-out gains one nat **in total, from 1,000 readings**. Why?

Because the neighbours know it already. If the clock makes the year 38,000 warm, then it makes the readings 20 years before and after warm too. To fill in a single reading, you just look next to it, and it doesn't matter *why* it's warm there. The clock really doesn't help for this job, and leave-one-out says so correctly. It's just not what we wanted to know.

So leave-one-out does react to a clock, but it barely rewards one, and noise can turn such small gains around. In 18 % of the cores without a clock, it prefers one. (Keep this in mind if you compare the two "yes" columns: leave-one-out says yes more easily, with a clock and without one.) More readings wouldn't repair this: leave-one-out isn't made for finding the true model.

So for our real core:

- **The evidence says: probably no clock**, and with $w = 1$ ‰ it would have seen one of 1 ‰ in 98 % of the cases (if we know the period; 79 % if not, where we tried every third period). A small one of 0.5 ‰ could hide in there.
- **Leave-one-out says next to nothing about it.**

(gp-evidence-step-5)=
### Step 5: Leave out what will be missing

Uses [A1](#gp-evidence-a1) and [A2](#gp-evidence-a2).

If you want to predict, then test what you will do. Cores break. Below some hundred metres the ice is brittle, and when it comes up, sometimes a whole piece is lost. So don't leave out a reading, leave out a piece $S$. The formula from Step 2 works for this too, with a small block instead of a number:

$$
\vect{y}_S - \gvect{\mu}_{-S} = \left( [\mat{A}^{-1}]_{SS} \right)^{-1} [\mat{A}^{-1} \vect{y}]_S, \qquad \gmat{\Sigma}_{-S} = \left( [\mat{A}^{-1}]_{SS} \right)^{-1}
$$ (gp-evidence-eq-piece)

In [8.3](#gp-caches) we have used this to leave out a whole Argo float. In pyrox it's one line, `posterior.loo(blocks)` ([`ConditionedGP.loo`](xref:api#pyrox_gp.ConditionedGP.loo)), where `blocks` holds the number of the piece for each reading: a satellite pass, a float, a week. Which one? **Leave out what will be missing when you use the map.** Pixels of one pass are a few kilometres apart and give each other away. So if the map has to fill the space between the passes, leave out whole passes. And you can climb this score like the evidence, with [`gp_loo_factor`](xref:api#pyrox_gp.gp_loo_factor).

::::{figure}
:label: fig-gp-evidence-piece

:::{anywidget} figures/evidence.mjs
:css: figures/start.css

{
  "figure": "piece",
  "alt": "4,000 years of the core with a warm event in the middle. One reading is missing, and the prediction goes through the readings next to it with a narrow band. If a longer piece is missing, the band gets wider in it, and the prediction goes back to the mean"
}
:::

Computed in your browser. Take away 1,000 years around the jump, 38.2 thousand years ago.
::::

::::{figure}
:label: fig-gp-evidence-gap

:::{anywidget} figures/evidence.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "The typical error against the length of the missing piece. It grows from 0.82 per mille for 20 years to 0.98 for 200 and 1.74 for 2,000. The dashed line, what the model expected, is close to it everywhere"
}
:::

Every piece of the 20,000 years was left out once.
::::

A missing reading is wrong by 0.82 ‰, and this is mostly noise. A piece of 1,000 years is wrong by 1.49 ‰. **If you lose pieces and report leave-one-out, you promise an error that is about half of the real one.** But the red noise model itself is honest here: it expects 1.51 ‰. So the kernel is fine, only the test was too easy.

:::{dropdown} Code: leave out a piece

This continues with the red noise from above.

```python
import gaussx_linalg as gl


def spd(A):
    return lx.MatrixLinearOperator(A, lx.positive_semidefinite_tag)


P = gl.solve_columns(spd(A), jnp.eye(len(y)))  # A⁻¹


def piece(i):
    """Error and variance of the readings i from all others."""
    block = spd(P[i][:, i])
    return gl.solve(block, (P @ y)[i]), gl.diag_inv(block, method="cholesky")


for length in (1, 10, 50):
    off, var = jax.vmap(piece)(jnp.arange(len(y)).reshape(-1, length))  # all pieces at once
    print(f"{20 * length:4d} years missing: wrong by {jnp.sqrt(jnp.mean(off**2)):.2f} per mille, expected {jnp.sqrt(jnp.mean(var)):.2f}")
```
:::

(gp-evidence-test)=
## Does it hold?

All of this was about comparing models. We also use these scores to *choose the settings*. Which one should we climb? We cut the core from 60 to 10 thousand years ago into ten windows of 5,000 years. In each we hide a fifth of the readings, find the settings from the rest with three different scores, and predict what we have hidden. We do this five times, so that every piece is hidden once.

| Settings from … | 20 years hidden | 200 years hidden | 1,000 years hidden |
|---|--:|--:|--:|
| the evidence | −1.287 | −1.518 | **−1.830** |
| leave-one-out | −1.289 | −1.525 | −1.852 |
| leaving out pieces of 200 years | −1.322 | −1.517 | −1.901 |

The numbers are the log score per hidden reading for the red noise (higher is better).

- **It makes little difference.** With red noise, the evidence is better than leave-one-out by 0.006 ± 0.006 nats for 200 years and by 0.02 ± 0.02 for 1,000 years. This can be luck. With smoother kernels, which don't fit the jumps, the evidence is a bit safer: 0.04 ± 0.02 for the RBF at both lengths.
- **Asking the right question didn't pay off for the settings.** This surprised us. Leaving out pieces of 200 years is as good as the evidence for pieces of 200 years, and worse for everything else. A window has 200 readings, but only 20 pieces of 200 years, and most of them are quiet, so this score is noisy. Use it to *judge*, and be careful when you fit with it.
- **Choosing the kernel didn't help either.** We let each score choose from red noise, Matérn-3/2, RBF and a sum of a slow and a fast kernel. Compared to "always red noise", the choice of the evidence was never better (−1.293, −1.523 and −1.890), and the choice of leave-one-out wasn't either (−1.293, −1.558 and −1.922). In windows of 200 readings, a difference of one or two nats is just noise.

(gp-evidence-cost)=
## What it costs

| What | Work | Here, 1,000 readings |
|---|---|--:|
| the evidence | $\mathcal{O}(N^3)$, one factor | 1 factor |
| leave-one-out | the same factor, and the diagonal of the inverse, $\mathcal{O}(N^3)$ | no further fit |
| leave out pieces | the same inverse, and a small solve for each piece | no further fit |
| a clock for 300 periods and 10 priors | a 2 × 2 matrix each | seconds |
| all fits of this page | — | five minutes |

Leaving out never needs a second fit, as long as the noise is Gaussian and the settings stay the same. For a large $N$ you don't have the inverse, and then its diagonal is the hard part. [8.3](#gp-caches) says what to do. If the settings are fitted, then the hidden readings have helped to choose them. With three settings and 1,000 readings this doesn't matter, but with a [deep kernel](#gp-deep-kernel) it does. Then you have to refit.

(gp-evidence-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-evidence-a1), red noise | the record jumps up and falls slowly, as here | the errors have a tail on one side | both scores still rank your models, but all of them are wrong. Test on hidden pieces |
| [A2](#gp-evidence-a2), independent noise | neighbours share an error (a satellite pass, a drifting sensor) | leave-one-out looks great | leave out the whole pass or sensor |
| [A3](#gp-evidence-a3), a perfect clock | the ages are wrong. In the worst case, the count is off by 1,000 years at the young end and by 2,000 at the old one | a real clock gets blurred, and the evidence misses it | let the clock drift: a wave times a slow kernel |
| the prior is what you believe | $w$ was chosen "to be safe" | the evidence depends on $w$ | show it for several $w$ |

(gp-evidence-which)=
## Which one to use

| Your question | Take |
|---|---|
| Is there a clock, a trend, a second process? | the evidence, with a prior that you can defend, and test it on made-up data |
| Which model fills small gaps better? | leave-one-out |
| Which model fills a lost week, or predicts a new region? | leave out weeks or regions |
| Which settings? | the evidence. It's cheap, and it was as good as anything else here |
| Are my error bars right? | none of these alone, see [17.2](#gp-scores) |

And if the two scores disagree? Then you've learned something. **If only the evidence is against a model, look at its priors and at how it starts. If only leave-one-out is happy with a model, ask if the neighbours did the work.**

If you remember one thing: **the evidence asks if a model is a good story for all of the data. Leave-one-out asks if it's a good way to fill a small hole.** There's no reason why these should have the same answer.

(gp-evidence-words)=
## Words and symbols

:::{glossary}
Red noise
: Noise that remembers its last value and slowly forgets it, so that slow changes are larger than fast ones. In discrete time it's an autoregressive process of order one.

Dansgaard–Oeschger event
: A fast warming over Greenland during the last ice age, followed by a slow cooling over centuries.

Lindley's paradox
: The evidence of a model falls without a limit if the prior of one of its weights gets wider, even if the predictions don't change any more.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_n$ | age of a reading | $\mathbb{R}$ | 1000 years |
| $\vect{y}$ | readings of $\delta^{18}\mathrm{O}$ | $\mathbb{R}^{N}$ | ‰ |
| $f$, $k$ | the climate signal and its kernel | $\mathbb{R}$ | ‰, ‰² |
| $\sigma_f$, $\ell$, $\sigma$ | size, memory and noise | $\mathbb{R}_{>0}$ | ‰, 1000 years, ‰ |
| $\mat{A}$, $\mat{L}$ | covariance of the readings, its Cholesky factor | $\mathbb{R}^{N \times N}$ | ‰², ‰ |
| $\mu_{-n}$, $\sigma_{-n}^2$ | prediction of reading $n$ from all others | $\mathbb{R}$ | ‰, ‰² |
| $S$ | the readings of a missing piece | — | — |
| $c$, $P$ | the clock and its period | $\mathbb{R}$ | ‰, 1000 years |
| $a$, $b$, $w$ | weights of the clock, and their prior spread | $\mathbb{R}$ | ‰ |
| $\mat{H}$ | cosine and sine at all ages | $\mathbb{R}^{N \times 2}$ | — |
| $N$ | readings | 1,000 | — |

A nat is the unit of a log score with the natural logarithm. A difference of 1 nat is a factor of 2.7, and 5 nats are a factor of 150.
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/gp-ice-clock/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-ice-clock).
