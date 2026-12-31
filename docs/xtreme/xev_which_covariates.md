---
title: "7.5 · Which covariates? LOO, WAIC and leakage"
subtitle: "Extremes and events · covariates and trends"
short_title: "7.5 Which covariates?"
description: "Twenty indices of the wind and the ocean could go into the law of Seville's winter rain. WAIC and LOO tell you from a single fit what a column is worth on winters that the fit hasn't seen, and we check them against winters that we really leave out. Then we break them in two ways that you'll meet in practice: by picking the columns before scoring them, and by hiding single values of a map whose neighbours stay in sight."
label: "xev-which-covariates"
date: "2026-12-30"
keywords: ["extreme values", "model comparison", "LOO", "WAIC", "PSIS", "cross-validation", "data leakage", "feature selection", "covariates", "NAO", "winter rain", "Seville", "Iberia", "pyrox-xtreme"]
abbreviations:
  GEV: generalised extreme-value distribution
  LOO: leave-one-out cross-validation
  WAIC: widely applicable information criterion
  PSIS: Pareto-smoothed importance sampling
  NAO: North Atlantic Oscillation
  AO: Arctic Oscillation
  QBO: quasi-biennial oscillation, the winds high above the equator
  E-OBS: daily maps of Europe, made from the readings of weather stations
  NUTS: No-U-Turn Sampler
---

+++ {"part": "abstract"}

In this chapter we put the globe, the NAO, the Pacific and the season into a GEV, one at a time, because we had a reason for each. Now somebody hands you a table with twenty indices and no reasons. Which ones go in? More columns nearly always fit better, so the fit can't tell you. Two scores can, WAIC and LOO, and they need only the one fit that you have anyway. For one winter index they agree with the hard way, leaving each winter out for real, to 0.2 nats. The NAO gains 12.6 nats, and all twenty together only 5.6. But both scores can be fooled, and it's always the same story: something of the hidden winter got into the fit. Pick your columns first and score them later, and pure noise looks like a driver in 9 of 10 tries. Hide single values of a map, and ten columns of random numbers "explain" the rain of Iberia.

+++

(xev-which-covariates-problem)=
## The problem

You have the wettest five days of 76 winters in Seville, and a colleague sends you a table. The NAO, the Arctic, five versions of El Niño, two patterns over the Pacific, the winds high above the equator, the water off Africa. Twenty columns. "Just put them all in and see what sticks."

With twenty columns for 76 winters, something will stick. It has to. In [7.3](#xev-far-drivers) we saw how a search over lags finds things that aren't there, and we paid the price by shuffling the years. That works, but it only says "this isn't luck". It doesn't say how many columns to take, or if the second one still helps when the first one is in.

What we really want to know is simple: **does this column help with a winter that the model hasn't seen?**

### Running example: twenty indices and one place

- **Rain.** The wettest five days in a row of each winter, December to February, 1951 to 2026, in the cell of Seville. It's E-OBS [@cornes2018], as in [7.2](#xev-nao-rain).
- **Twenty indices** from NOAA, as a mean over the same three months. Each is measured in its own spread, so that a step of 1 means the same for all.

We left the temperature of the Atlantic out, since 7.3 showed that it's the globe in disguise. All scores are in nats: a gain of 2.3 means that the winters are ten times as likely under the law with the column.

::::{figure}
:label: fig-xev-which-candidates

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "candidates",
  "alt": "Above, dots for the wettest five days of each winter in Seville from 1951 to 2026. Below, twenty strips, one for each index, blue for low and orange for high. The strip of the NAO is on top. In 2010 it is deep blue and the dot is at 148 millimetres"
}
:::

Point at a winter and at a strip. In 2010 the NAO was very low and Seville very wet.
::::

(xev-which-covariates-idea)=
## The idea

**ELI5: the exam with the answers on the back.** If you want to know if a student understood something, you don't ask the questions that they practised with. You ask new ones. The fit is the practice, and the hidden winters are the exam.

Now the two ways to cheat. In the first one, the student hasn't seen the answers, but *you* have, and you chose which chapters they study. In the second, the exam has a question that's nearly the same as one from practice, only with other numbers. In both cases the mark is great and tells you nothing.

In machine learning this is called **leakage**. With extremes it's worse than usual, because a record has 76 numbers and not a million.

:::{prf:algorithm} Choosing columns without fooling yourself
:label: xev-which-covariates-alg

**Input:** maxima, and a table of candidates.

1. Fit once, and get WAIC and LOO from the draws ([Step 1](#xev-which-covariates-step-1)).
2. Check the warnings. If they're bad, leave the winters out for real ([Step 2](#xev-which-covariates-step-2)).
3. Compare winter by winter, with an error bar ([Step 3](#xev-which-covariates-step-3)).
4. If you picked the columns with the data, hide the winters from the picking too ([Step 4](#xev-which-covariates-step-4)).
5. If the data have neighbours, hide them together ([Step 5](#xev-which-covariates-step-5)).

**Output:** the columns that earn their place.
:::

(xev-which-covariates-scores)=
## Two scores from one fit

(xev-which-covariates-step-1)=
### Step 1: Leave a winter out without leaving it out

The score that we want is the chance of each winter, given all the others:

$$
\begin{aligned}
\text{score} &= \sum_{t=1}^{n} \log p(y_t \mid \mathbf{y}_{-t})
\end{aligned}
$$ (xev-which-covariates-eq-score)

Here $\mathbf{y}_{-t}$ is the record without winter $t$. The hard way is 76 fits. In 7.1 to 7.4 we took a short cut and hid every eighth year at once, so eight fits were enough. But there's a trick that needs only one.

You have draws $\boldsymbol{\theta}_s$ from the fit of all winters. If winter $t$ hadn't been there, the draws that like it would've been fewer. By how much? By exactly the factor that winter $t$ put in, $p(y_t \mid \boldsymbol{\theta}_s)$. So you divide by it, and what's left is a mean:

$$
\begin{aligned}
p(y_t \mid \mathbf{y}_{-t}) &\approx \left( \frac{1}{S} \sum_{s=1}^{S} \frac{1}{p(y_t \mid \boldsymbol{\theta}_s)} \right)^{-1}
\end{aligned}
$$ (xev-which-covariates-eq-loo)

That's **LOO**. There's a catch: if one draw thinks that winter $t$ is nearly impossible, its $1 / p$ is huge and it decides the whole sum. So the largest weights are smoothed by fitting a tail to them, a generalised Pareto [@vehtari2017]. Yes, the same law as in [5.1](#xev-gpd)! It's an extreme value problem inside a model comparison.

:::{prf:assumption} The winters are independent, given the columns
:label: xev-which-covariates-a1
:enumerator: A1

The likelihood is a product over the winters, so you can take one factor out. If the neighbour of a hidden winter knows something about it, the score is too good.
:::

**WAIC** gets to the same place on another road. It takes the fit on the winters that it has seen, and subtracts a fine [@watanabe2010]:

$$
\begin{aligned}
\text{WAIC} &= \sum_{t} \big( \log \bar{p}_t - \operatorname{Var}_s \log p(y_t \mid \boldsymbol{\theta}_s) \big)
\end{aligned}
$$ (xev-which-covariates-eq-waic)

$\bar{p}_t$ is the mean of $p(y_t \mid \boldsymbol{\theta}_s)$ over the draws. The fine is large if the draws don't agree about a winter, and they don't if the winter had to pull the fit towards itself. (You'll often see WAIC multiplied by −2. We don't, so higher is better for both.)

(xev-which-covariates-step-2)=
### Step 2: Do they tell the truth?

We can check, because 76 fits is something that we can afford. We put the indices in, the strongest first, and ask all four:

::::{figure}
:label: fig-xev-which-ladder

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "ladder",
  "alt": "Four curves against the number of indices, from 0 to 20. The fit on its own winters climbs from 13 nats with one index to about 19 with twelve. WAIC, LOO and the winters really left out lie on each other: 12.6 with one index, about 11 with five to twelve, and then 7, 6 and 5 with twenty"
}
:::

Point at a number of indices. Only the blue curve goes on climbing after the first index.
::::

| Indices | Fitted winters | WAIC | LOO | Really left out | Winters with a warning |
|--:|--:|--:|--:|--:|--:|
| 1 | +13.3 | +12.6 | +12.6 | **+12.7** | 0 |
| 3 | +14.7 | +12.7 | +12.8 | **+12.8** | 0 |
| 8 | +17.3 | +11.6 | +11.3 | **+11.2** | 1 |
| 20 | +18.4 | +6.9 | +5.6 | **+5.3** | 7 |

The blue curve is what you'd look at if you didn't know better. It says "take twelve". All the others say: one index, and after that nothing gets better.

For few columns WAIC and LOO are as good as the real thing, and they took a single fit. With twenty columns WAIC is 1.6 nats too kind and LOO 0.4. And LOO *tells* you that it's struggling. The tail that it fits to the weights has a shape $k$, and above 0.7 the mean can't be trusted. That's the last column of the table. **If you see warnings, leave those winters out for real.** This is why we'd take LOO over WAIC.

One honest word about this table. We sorted the indices by how well they go with the rain, and we used all 76 winters for that. So the lines between none and twenty have seen the exam. That's exactly the leak of [Step 4](#xev-which-covariates-step-4). For the comparison of the four scores it doesn't matter, but don't take the 12.7 home before you've read on.

(xev-which-covariates-step-3)=
### Step 3: Winter by winter

A score is a sum over winters, so you can look inside:

::::{figure}
:label: fig-xev-which-winters

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "winters",
  "alt": "Bars for the winters from 1951 to 2026 with the gain of the NAO on each winter when it is left out. Most are between minus 0.5 and plus 0.8. The largest gains are 1.4 in 2010 and about 1.3 in 1963 and 2012, the largest loss is minus 1.4 in 1958"
}
:::

Switch the index. For the NAO the wins are spread over the whole record.
::::

This picture is worth more than the total. Is the gain spread out, or does one winter do it all? It also gives you an error bar for free. If $d_t$ is the difference between two laws on winter $t$, the standard error of the sum is

$$
\begin{aligned}
\text{se} &= \sqrt{n} \; \operatorname{sd}(d_1, \ldots, d_n)
\end{aligned}
$$ (xev-which-covariates-eq-error)

Now all twenty, one at a time:

::::{figure}
:label: fig-xev-which-each-one

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "each_one",
  "alt": "The gain of each index by LOO with one standard error. Alone, the NAO has 12.6 give or take 4.3 and the AO 9.3 give or take 3.6. All others are between minus 1.2 and plus 1.2. Next to the NAO the best is the tropical South Atlantic with 3.0 give or take 2.6, and the AO has minus 0.2"
}
:::

Switch to "Next to the NAO" and look for the Arctic Oscillation.
::::

Three things to take from this:

- **Two indices stand out, and they're the same thing.** The AO is the NAO's big brother, the same swing of the air pressure around the whole Arctic. Their correlation is 0.77. Next to the NAO, the AO is worth −0.2 nats. It has nothing left to say.
- **Which of the two is better? We can't tell.** The NAO is ahead by 3.3 nats, give or take 2.8. If you have a reason for one of them, take that one.
- **The best of the rest isn't a discovery.** The tropical South Atlantic adds 3.0 ± 2.6 nats next to the NAO. That's the best of 19 tries, and you know from 7.3 what that's worth.

A useless column costs about 1 nat. That sounds cheap, but nineteen of them cost 7.

(xev-which-covariates-leaks)=
## Two ways to leak

(xev-which-covariates-step-4)=
### Step 4: Pick first, score later

This is the most common one, and it feels so innocent. You have a big table, so first you look for the columns that go with the rain. You keep the best five. Then you do everything right: cross-validation, hidden winters, LOO.

Too late. The hidden winters helped to pick the columns.

To see how bad it is we need a table with nothing in it. We take each index at 12 lags, which gives 240 columns for 75 winters (the lags cost us the first one), and **put the winters in random order**. Every link to the rain is gone. Then we pick the strongest columns and score them on hidden winters, in two ways:

::::{figure}
:label: fig-xev-which-fishing

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "fishing",
  "alt": "Gains against the number of columns picked, from 1 to 5, for winters in random order. The fit on its own winters rises from 3 to 6 nats. Hidden winters, with columns picked with all winters, stay at about 2 above zero. Hidden winters, with columns picked without them, fall from minus 3 to minus 7. For the real winters all three are above 10"
}
:::

Switch to the real winters. There the honest score holds.
::::

| Picked out of 240 columns of nothing | Picked with all winters | Picked without the hidden ones |
|---|--:|--:|
| 1 column | +2.1 nats | **−3.0** nats |
| 3 columns | +2.3 | **−4.8** |
| 5 columns | +1.6 | **−6.6** |
| one column "helps" | in 93 % of the records | in 20 % |

Same winters, same law, same folds. The only difference is *when* you looked. In 93 % of the records that mean nothing, a proper cross-validation says that your column is good.

The cure is a rule: **everything that touches the maxima belongs inside the loop.** Picking columns, picking the lag, picking the season, choosing the threshold. For each fold, do it again without the hidden winters. It's an old lesson from genetics, where people picked genes first and then reported classifiers without errors [@ambroise2002].

And the real winters? They pass. Picked honestly, one column gains 14.0 nats, and the five best are the NAO and the AO at lags of 0 to 2 months. The honest way doesn't kill a real driver. It only kills the others.

(xev-which-covariates-step-5)=
### Step 5: Neighbours in space

The second leak needs a map. Say you want one law for many cells, so you put 50 cells and 76 winters into one table, 3,800 numbers. Lots of data at last! You hide every eighth number at random and fit the rest. That's what `train_test_split` does.

But rain comes in big systems. Two cells next to each other have a correlation of 0.96, and even among our 50 cells, which are spread over all of Iberia, the mean is 0.39. If you hide Seville in the winter of 2010, then other cells of Andalusia in the winter of 2010 are still in the fit, and they know.

So we make up columns with one random number for each winter, and score them:

::::{figure}
:label: fig-xev-which-neighbours

:::{anywidget} figures/which.mjs
:css: figures/start.css

{
  "figure": "neighbours",
  "alt": "Above, a small table of cells and winters with the hidden values in black. Below, a dot for each of 20 made-up sets of 1, 3 or 10 columns. If single values are hidden, nearly all dots are above zero, and with 10 columns the middle one gains 82 nats. If whole winters are hidden most are below zero, and with 10 columns the middle one loses 183"
}
:::

Switch what is hidden. The columns are the same random numbers both times.
::::

| Columns of random numbers | Single values hidden | Whole winters hidden |
|---|--:|--:|
| 1 | +5 nats (−2 to 35) | −13 (−31 to 23) |
| 3 | +22 (5 to 88) | −44 (−92 to −10) |
| 10 | **+82** (38 to 212) | **−183** (−323 to −53) |

With single values hidden, all 20 sets of ten random columns look good. A random number that's the same for all cells of one winter is a name tag. The model learns "in the winter with this tag it was wet" from the neighbours, and passes the exam.

If you've trained a network on satellite tiles you've met this one. Random pixels of the same scene in the training and the test set give beautiful scores, and then the next scene comes. The cure is the same: **hide whole blocks, and make them as big as what the values share** [@roberts2017]. Here that's a winter.

A real driver doesn't care. The NAO gains 285 nats with single values hidden and 282 with whole winters. If the two scores agree, you're fine. If they don't, believe the second one.

(xev-which-covariates-shrink)=
### Do you have to choose at all?

There's a third option: keep all twenty and tell the prior that most effects are small. We had a spread of 0.3 for the effects, in units of the mean rain. Make it narrower:

| Prior spread of the effects, all 20 in | Really left out |
|---|--:|
| 0.3 | +5.3 nats |
| 0.1 | +9.8 |
| 0.05 | +9.9 |
| 0.03 | +6.9 |
| only the NAO, 0.3 | **+12.7** |

We had the NAO from 7.2, for a reason, so its 12.7 is a fair number here.

A tight prior gets most of the loss back, and you never had to pick. But it can't tell the NAO from the rest, so it shrinks that one too. Knowing which column you want is worth 3 nats more. And careful: if you choose the 0.05 because it has the best score, then you've picked again.

:::{dropdown} Code: LOO and WAIC from one fit, and the first leak

LOO comes from ArviZ, which isn't installed with pyrox: `pip install arviz-stats`.

```python
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from arviz_stats.base import array_stats
from numpyro.infer import MCMC, NUTS, init_to_value
from pyrox_xtreme.primitives import design_matrix, gev_log_prob

jax.config.update("jax_enable_x64", True)
read = lambda s: jnp.array([float(v) for v in s.split()])

# the wettest five days of each winter from 1951 to 2026 in the cell of Seville, mm (E-OBS 34.0e)
rain = read("""
73.1 42.5 51.4 95.0 88.8 43.2 35.2 36.0 121.8 91.4 21.2 122.0 178.7 94.1 65.3 49.6 50.3 62.4 102.2
121.1 46.1 96.1 50.2 81.2 65.9 62.2 96.2 108.0 84.5 39.4 11.6 86.6 18.1 69.3 114.0 74.6 73.2 109.0
35.9 90.7 53.5 42.7 20.9 41.1 39.1 113.4 125.0 113.1 30.6 15.6 95.9 46.0 36.0 101.1 42.8 70.4 30.6
35.7 96.8 147.9 99.4 14.0 44.8 46.9 47.9 27.7 35.1 58.8 26.0 75.7 67.7 109.4 69.2 90.8 75.5 84.9
""")
# the NAO and the AO, December to February, in units of their spread (NOAA)
nao = read("""
-0.23 0.36 -0.44 0.14 -1.34 -0.76 0.39 -0.91 -0.57 -1.54 0.23 -0.22 -2.17 -2.06 -1.04 -1.16 -0.27
-0.92 -1.86 -0.73 -1.09 0.31 0.29 0.50 0.36 0.11 -1.54 -1.30 -1.77 -0.16 0.70 -0.10 0.99 1.04 -1.20
-0.06 -0.72 0.77 1.52 0.52 0.78 0.41 0.98 1.11 1.54 -0.93 -0.19 -0.43 0.64 1.49 -0.09 0.20 -0.19
-0.16 0.96 -0.00 0.19 0.70 -0.29 -2.40 -1.00 1.52 -0.19 0.92 1.98 1.45 0.67 1.56 0.45 1.48 -0.79
1.21 0.77 1.14 0.75 -0.30
""")
ao = read("""
-0.48 0.46 -0.70 0.35 -0.40 -0.87 0.44 -0.61 -0.09 -1.21 -0.11 0.15 -1.52 -0.16 -0.78 -1.13 0.02
-0.64 -1.87 -1.47 -0.19 0.52 1.29 0.13 1.00 1.20 -2.18 -0.85 -0.95 -0.26 0.11 -0.08 0.43 0.52 -0.91
-1.42 -0.53 -0.14 2.78 1.44 0.62 1.30 1.93 -0.12 0.95 -0.72 0.18 -0.46 0.88 1.33 -0.96 0.70 -0.33
-0.65 0.37 -0.49 1.21 1.07 0.51 -2.93 -0.58 0.88 -0.78 0.44 1.07 0.26 1.23 0.20 0.44 2.22 -1.42 1.08
-0.29 0.33 -0.12 -0.68
""")
y = rain / rain.mean()


def model(X, y):
    columns = X.shape[1]
    middle, wide = jnp.zeros(columns).at[0].set(1.0), jnp.full(columns, 0.3).at[0].set(1.0)
    beta = numpyro.sample("beta", dist.Normal(middle, wide).to_event(1))
    scale = numpyro.sample("scale", dist.HalfNormal(1.0))
    shape = numpyro.sample("shape", dist.Normal(0.0, 0.2))
    each = numpyro.deterministic("each", gev_log_prob(y, X @ beta, scale, shape))
    numpyro.factor("rain", each.sum())


def scores(*drivers):
    X = jnp.ones((len(y), 1)) if not drivers else design_matrix(jnp.stack(drivers, axis=1))
    start = {"beta": jnp.zeros(X.shape[1]).at[0].set(0.8), "scale": 0.4, "shape": 0.05}
    run = MCMC(NUTS(model, init_strategy=init_to_value(values=start)), num_warmup=1000,
               num_samples=2000, num_chains=4, chain_method="vectorized", progress_bar=False)
    run.run(jax.random.PRNGKey(0), X, y)
    each = np.asarray(run.get_samples()["each"])            # (draw, winter)
    fitted = np.log(np.exp(each).mean(0))                   # (winter,)
    waic = fitted - each.var(0)
    loo, k, _ = array_stats.loo(each.T, chain_axis=None)    # smoothed, with its warnings
    return fitted, waic, loo, k


none = scores()
for name, drivers in {"NAO": (nao,), "AO": (ao,), "both": (nao, ao)}.items():
    fitted, waic, loo, k = scores(*drivers)
    d = loo - none[2]
    print(f"{name}: fitted {(fitted - none[0]).sum():+.1f}, WAIC {(waic - none[1]).sum():+.1f}, "
          f"LOO {d.sum():+.1f} ± {np.sqrt(len(d)) * d.std(ddof=1):.1f} nats, "
          f"{(k > 0.7).sum()} warnings")

# the first leak, with a straight line in place of the GEV: 240 columns of noise, take the best one
rng = np.random.default_rng(0)
fold = np.arange(76) % 8


def gain(target, table, inside):
    """Hidden squared error of the best column against the mean alone, as a share."""
    follows = lambda s: np.argmax(np.abs((table[s] - table[s].mean(0)).T @ (target[s] - target[s].mean())))
    known, left, base = follows(fold >= 0), 0.0, 0.0
    for f in range(8):
        s = fold != f
        x = table[:, follows(s) if inside else known]
        slope, level = np.polyfit(x[s], target[s], 1)
        left += ((target[~s] - level - slope * x[~s]) ** 2).sum()
        base += ((target[~s] - target[s].mean()) ** 2).sum()
    return 1 - left / base


tables = [(rng.standard_normal(76), rng.standard_normal((76, 240))) for _ in range(300)]
for inside in (False, True):
    g = np.array([gain(*t, inside) for t in tables])
    print(f"picked {'inside' if inside else 'before'} the loop: {100 * np.median(g):+.0f} % of the error gone, "
          f"looks good in {100 * (g > 0).mean():.0f} %")
```
:::

(xev-which-covariates-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-which-covariates-a1), independent winters | the maxima and the driver both drift | made-up slow series gain, as in [7.3](#xev-far-drivers-wiggles) | hide long blocks, or put the globe in |
| one winter doesn't decide the fit | many columns, or one monstrous storm | $k$ above 0.7 | leave that winter out for real |
| the columns were fixed before | you looked at the maxima first | a good score that dies next year | pick inside the loop |
| rows don't share anything | maps, tiles, stations of one storm | random hiding is much better than block hiding | hide the blocks |
| the future is like the record | a link that comes and goes | the halves disagree | fit the past, score what came later |

No score can see the last one. LOO asks about another winter *of the same 76 years*. If you need the winters to come, hide the end of the record.

(xev-which-covariates-which)=
## Which one to use

| You want | Use |
|---|---|
| a quick look at a few laws | LOO, from the fit that you have |
| the same, and LOO warns | leave those winters out for real, or 8 folds |
| WAIC | only if somebody asks for it. LOO is as cheap and it warns you |
| to pick from a long list | folds, with the picking inside |
| one law for a map | folds that hide whole winters |
| many columns, and no wish to choose | all of them, with a tight prior |

If you remember one thing: **a column earns its place on winters that neither the fit nor you have seen.**

Next, in [7.6](#xev-local-sea), we stop searching. There's a driver right next door with a good reason behind it, the sea off València, and the question is whether one gauge can see it at all.

(xev-which-covariates-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t$, $n$ | a winter, and how many there are (76) | $\mathbb{N}$ | — |
| $y_t$ | the wettest five days of winter $t$, over their mean | $\mathbb{R}_{>0}$ | — |
| $\mathbf{y}_{-t}$ | the record without winter $t$ | $\mathbb{R}^{n-1}$ | — |
| $\boldsymbol{\theta}_s$, $S$ | one draw of all unknowns, and how many draws | $\mathbb{R}^{d}$ | — |
| $\bar{p}_t$ | the mean of $p(y_t \mid \boldsymbol{\theta}_s)$ over the draws | $\mathbb{R}_{>0}$ | — |
| $d_t$ | the difference of two laws on winter $t$ | $\mathbb{R}$ | nat |
| $k$ | the shape of the tail of the weights in LOO | $\mathbb{R}$ | — |

:::

:::{dropdown} Words

- **LOO**: the score of each winter from a fit that hasn't seen it, usually worked out from the one fit of all winters.
- **PSIS**: the smoothing of the largest weights that makes LOO stable.
- **WAIC**: the fit minus a fine for how much the draws disagree.
- **Fold**: a part of the record that is hidden at the same time.
- **Leakage**: something of the hidden part got into the fit, or into the choices before it.
- **Nat**: the unit of a log-probability with the natural logarithm. A difference of 2.3 nats is a factor of ten.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-iberia-drivers/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-iberia-drivers). We acknowledge the E-OBS dataset and the data providers in the ECA&D project. The indices are those of NOAA's Physical Sciences Laboratory and Climate Prediction Center.
