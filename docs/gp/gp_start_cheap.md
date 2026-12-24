---
title: "3 · What each form makes cheap, and what breaks it"
subtitle: "Gaussian processes · one process, four forms"
short_title: "Cheap and broken"
description: "The four forms of a Gaussian process timed on the same jobs, then the setup broken on purpose: 1,228 more readings from five satellites, a perfectly smooth kernel, and a second dimension."
label: "gp-start-cheap"
date: "2026-12-24"
keywords: ["Gaussian processes", "computational cost", "satellite altimetry", "pyrox"]
abbreviations:
  FFT: Fast Fourier transform
  SPDE: Stochastic partial differential equation
---

+++ {"part": "abstract"}

The four forms give the same answer, so we choose between them by what they cost and by what they can take. We time them on the same jobs, and then break the friendly setup in three ways: more satellites that cross anywhere, a smoother kernel, and a map instead of a line.

+++

In [Part 2](#gp-start-forms) we computed the map and the score of 508 readings four times and got the same numbers. All four took a few milliseconds, so on this ring you can use whichever you like. That changes with a longer record, and with real data.

(gp-start-step-10)=
### Step 10: The same jobs, timed

We make the ring longer and keep the distance between the readings, so there are more and more places to deal with, and we time one score in each form. This is the job that matters the most, since finding good settings takes tens to thousands of scores.

::::{figure}
:label: fig-gp-start-clock

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "clock",
  "alt": "The time for one score against the number of readings, on logarithmic axes, for the four forms. The moment form climbs steeply and the other three grow in proportion to the number of readings"
}
:::

The time for one score, measured on a 4-core machine. Both axes are logarithmic. With 2,032 readings the moment form needs 0.22 seconds and the spectral form 0.15 milliseconds, which is about 1,500 times less.
::::

A score is only one of the jobs, though. We usually want the map with its error bars too, and sometimes a few random curves from the model (a draw) to push through some other calculation. Here are all three for a ring of 2,032 readings:

| Form | One score | The map and its error bars | One draw from the prior | The work grows like |
|:--|--:|--:|--:|:--|
| Moment | 224 ms | 615 ms | 913 ms | $N^3$, and $N^2$ numbers to store |
| Precision | 6.3 ms | 6.1 ms | 4.1 ms | $N$ on a line or a ring, more on a map |
| Spectral | 0.15 ms | 0.26 ms | 0.28 ms | $N \log N$ |
| State space | 9.3 ms | 19 ms | 2.0 ms | $N$ |

The times include building the matrix or the steps from the kernel. The draw of the state-space form is along a line whose ends are not joined, since that is what walking gives you for free. So the exponents are the message here and not the milliseconds, which depend on the machine and on how the code was written. When the ring gets ten times longer, the last three forms need about ten times longer, and the moment form about a thousand times.

:::{dropdown} Code: one draw in each form

```python
import jax.random as jr

z = jr.normal(jr.key(0), (N_obs, 2))

# today (pyrox-gp)
# f = L z, K = L Lᵀ
draw_moment = sea.sample(jr.key(0))
# today (gaussx)
# s = L⁻ᵀ z, Λ = L Lᵀ, and f is every second entry of s
prior_factor = gl.sparse_cholesky(ring_precision(*steps_round(place[:, 0])))
draw_precision = prior_factor.solve_lower_transpose(z.ravel())[::2]
# f = F⁻¹ (√γ ⊙ F z)
draw_spectral = jnp.fft.ifft(jnp.sqrt(gamma) * jnp.fft.fft(z[:, 0])).real


# user
# s_{k+1} = A_k s_k + chol(Q_k) z_k: along a line, the two ends are not joined
# (N, 2) → (N,)
def draw_by_walking(x, z):
    A, Q = steps_round(x)
    kicks = jnp.einsum("nij,nj->ni", jnp.linalg.cholesky(Q), z)
    start = jnp.linalg.cholesky(sde.sde_params().P_inf) @ z[0]

    def step(state, now):
        A_k, kick = now
        return A_k @ state + kick, state[0]

    return jax.lax.scan(step, start, (A, kicks))[1]


draw_state = draw_by_walking(place[:, 0], z)
```
:::

(gp-start-step-11)=
### Step 11: Break the grid, with five more satellites

Breaks [A4](#gp-start-a4), and tests [A3](#gp-start-a3).

Jason-3 and Sentinel-6 were not alone up there. In the same ten days, Sentinel-3A, Sentinel-3B, CryoSat-2, Haiyang-2B and the nadir altimeter of SWOT crossed our ring another 1,228 times. None of them follows our even grid: their crossings land anywhere, sometimes 25 metres from another reading.

Before we use these readings, we can do something better with them. The map from the first two satellites has already said what the height should be at each of these places, and how sure it is. So we have an honest exam.

::::{figure}
:label: fig-gp-start-five

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "others",
  "alt": "The map of a 2,000 km stretch with its band of two standard deviations and the readings of five other satellites, first as a test of the map and then as part of it"
}
:::

A stretch of the ring. The open circles are readings from the five other satellites that the map has not seen. Tap "Map from all seven" to use them too.
::::

The map does reasonably well, but it is too sure of itself. It misses these readings by 4.3 cm on average (root mean square), whereas it promised 3.1 cm, and 89 % of them fall inside two standard deviations instead of 95 %. (With no map at all, the miss would be 9.8 cm.) We think the reason is mostly [assumption A3](#gp-start-a3). Two readings at the same place can be up to ten days apart, and an eddy moves in that time. No form can repair that, because it is the **model** that is wrong and not the computation. The remedy is to give the kernel a time axis.

Now let's use all seven satellites, which gives 1,736 readings at uneven distances:

| Form | Score of the 1,736 readings, in nats | What had to change |
|:--|--:|:--|
| Moment | −5309.137566 | nothing |
| Precision | −5309.137565 | each step has its own length |
| State space | −5309.137566 | each step has its own length |
| Spectral | — | shifting the ring no longer gives the same ring, so waves mix |

The three that can do it agree again, although a few digits get lost to readings that are only metres apart. The error bar of the map falls from 2.2 to 1.5 cm on average. The spectral form is out as an exact method. However, it is not lost completely: we can keep a few hundred waves and fit their amplitudes to readings anywhere, which is an approximation that works very well for smooth fields. This is what the [spectral walkthrough](#gp-spectral) does.

:::{dropdown} Code: the exam, and the map from all seven

```python
others = np.concatenate(
    [crossings(name) for name in ("s3a", "s3b", "c2n", "h2b", "swon")]
)
x_others = jnp.asarray((others[:, 0] - offset) % 360 * RING / 360)
y_others = jnp.asarray(others[:, 1] - mean_height)

# were the band and the mean right where nobody had looked yet?
guess, spread = posterior.predict(x_others[:, None])
miss = y_others - guess
print(f"{len(miss)} readings, typical miss {jnp.sqrt((miss**2).mean()):.1f} cm")
print(f"the band promised {jnp.sqrt((spread + noise_var).mean()):.1f} cm")
print(
    f"inside two standard deviations: {(miss**2 < 4 * (spread + noise_var)).mean():.0%}"
)

# all seven satellites, sorted round the ring, no longer evenly spaced
x_all = jnp.r_[place[:, 0], x_others]
order = jnp.argsort(x_all)
x_all, y_all = x_all[order], jnp.r_[y, y_others][order]
everyone = jnp.ones(len(x_all))
# today (pyrox-gp)
print(
    px.GPPrior(RingKernel(matern, RING), x_all[:, None], jitter=0.0).log_marginal(
        y_all, jnp.asarray(noise_var)
    )
)
print(by_precision(x_all, y_all, everyone)[0])
print(by_walking(x_all, y_all, everyone)[0])
```
:::

(gp-start-step-12)=
### Step 12: Break the kernel, with a perfectly smooth sea

Changes the kernel in [A1](#gp-start-a1).

The most popular kernel of all is not a Matérn but the RBF (also called squared exponential), $k(d) = \sigma^2 \exp(-d^2 / 2\ell^2)$. Its curves are infinitely smooth. Everything in the moment form works as before, and in the spectral form too, since both only ever ask the kernel for numbers. With its own best settings (8.7 cm, 59.5 km and a noise of 3.3 cm), both give a score of −1677.89, which is 3 nats worse than our Matérn.

The other two forms have a problem. In [Step 5](#gp-start-step-5), the height and the slope were enough to forget the past. For the RBF kernel you would also need the curvature, and the change of the curvature, and so on without end. So there is no finite {term}`state <State>`, and without it no sparse precision matrix. In the language of [Step 7](#gp-start-step-7), the spectrum of a Matérn kernel is one over a polynomial (a {term}`rational spectrum <Rational spectrum>`), and the RBF spectrum is not. You can get close with a larger state, but for sea level we would rather take the Matérn, because the readings prefer it anyway.

(gp-start-step-13)=
### Step 13: Break the line, with a map

Changes the ring in [A1](#gp-start-a1) into a surface.

Usually we want a map and not a line. We did not run this one here, because the walkthroughs do it on real data, but we can already say what happens to each form:

- **Moment**: nothing changes, since a distance is a distance. It only gets expensive sooner, because maps have more places.
- **Precision**: this is where it shines. A place on a map has neighbours on all sides, and a Matérn field on a mesh still has a sparse precision matrix [@lindgren2011spde]. The Cholesky factor fills in more than on a line, so the work grows like $N^{3/2}$.
- **Spectral**: on a complete, even grid that wraps around, a two-dimensional FFT does the same job. One cloud or one island breaks it.
- **State space**: a map has no first and next place, so there is nothing to walk along. But if the map changes in time, we can walk through time, with a whole map as the state. That is data assimilation.

::::{figure}
:label: fig-gp-start-choose

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "choose",
  "alt": "Three questions and a slider that describe a data set, and for each of the four forms whether it is exact there and about how long one score takes"
}
:::

Describe your data, and see which forms are left. The times are for one score, and they follow the measurements in [the plot above](#fig-gp-start-clock).
::::

## What to take from this

We started with one bet: places close to each other have similar heights. That bet is a Gaussian, and a Gaussian can be written with pairs, with neighbours, with waves or with steps. The answer does not depend on which one we pick, so we can pick the one that fits the data:

| If this is what you have | then this is cheap | because |
|:--|:--|:--|
| Nothing special | moment | it asks for nothing |
| Neighbours that hide the rest | precision | most of the matrix is zero |
| The same structure everywhere, and nothing missing | spectral | waves do not mix |
| An order | state space | the past fits in a short note |

And when none of them fits, we have to give something up, which is where approximations start.

From here, the [walkthroughs](#gp-start-walkthroughs) take one form each through a complete real problem, with the settings uncertain and the noise not always Gaussian. If you would rather go one idea at a time, [the list of tutorials](#gp-contents-tree) continues with what a kernel says before it sees any data.
