---
title: "12.1 · Mean: trends, and physics plus a GP"
subtitle: "Gaussian processes · the prior: m and k"
short_title: "12.1 Mean: trends and physics"
description: "How deep is the layer that the summer sun warms at Ocean Station Papa? First we put a straight line next to a Gaussian process, and see what it does to error bars, to settings and to a forecast. Then the line becomes physics: heat divided by depth. The fit looks perfect, and the depth is wrong in all eleven summers. Thermometers on the wire below the buoy show it. We look at what helps, and what doesn't."
label: "gp-mean"
date: "2026-12-27"
keywords: ["Gaussian processes", "mean function", "universal kriging", "generalised least squares", "restricted likelihood", "model discrepancy", "calibration", "confounding", "mixed layer", "heat budget", "Ocean Station Papa", "pyrox"]
abbreviations:
  GP: Gaussian process
  GLS: generalised least squares
  COARE: Coupled Ocean-Atmosphere Response Experiment
---

+++ {"part": "abstract"}

Until now the mean of our Gaussian processes was mostly zero, or something that we took away before. On this page we give it work. We start with a straight line whose slope we don't know. Then we replace the line by a small piece of physics, and let the Gaussian process describe what the physics gets wrong. Our readings come from a buoy at Ocean Station Papa in the North Pacific, which has watched the summer sun warm the sea since 2007. The question is how deep the warm layer is. The buoy has thermometers on a wire, so we can check the answer, and this is where it gets interesting.

+++

(gp-mean-problem)=
## The problem

A Gaussian process (GP) has two parts, a mean $m$ and a kernel $k$. In most tutorials the mean is zero and the kernel does everything. This works well between the readings. But you often know something about the big picture. It gets colder when you go up a mountain, the tide follows the moon, and the sea warms when the sun shines on it. If you know this, then you should say it, and the place to say it is the mean.

There are two versions of this problem:

- **A trend.** You know the shape, for example a straight line, but not its numbers. How do we fit the line and the GP together, and how sure can we be about the slope?
- **Physics.** You have a model with a parameter that means something. It is not perfect, so the GP should take what is left. **Can we still trust the parameter?**

### Running example: The layer that the sun warms

Ocean Station Papa is at 50° N, 145° W, far away from any coast. Weather ships were there from 1949 to 1981, and since 2007 there is a buoy. In summer about 130 W/m² go into the sea there, day after day. The wind stirs the upper water, so this heat is spread over a layer. Below the layer it is cold and dark.

How much does the water warm? This is just a division. If the heat $H$ (we count it in K m, so 1 K m warms one metre of water by 1 °C) is mixed into a layer of depth $h$, then the temperature goes up by $H / h$. A thin layer warms a lot, a thick one only a little. So if we know the heat, and we measure the temperature at the surface, **the slope tells us how deep the layer is.** We don't have to put anything into the water. A satellite sees the surface temperature, so this would work from space.

::::{figure}
:label: fig-gp-mean-data

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "data",
  "alt": "Summer 2016 at Ocean Station Papa. On the left the water from 1 to 81 metres, cold and blue in June, with a warm layer that grows on top, and a black line for the end of the layer that jumps between 4 and 32 metres. On the right the temperature at 1 metre, which rises from 8.6 to 15.7 degrees until the end of August, the heat that goes into the sea and the wind"
}
:::

The real data, one value a day. Go through the summers and look at the black line: it is never at rest.
::::

| Our readings | |
|:--|:--|
| Summers | 11: 2010 to 2019, and 2021 (the others have long holes) |
| Days | 1 June to 31 August, 92 in each summer |
| $y$ | temperature of the water at 1 m, °C |
| $H$ | heat that went in since 1 June, from sunlight, clouds, wind and humidity at the buoy |
| Our summer | 2016: from 8.6 to 15.7 °C, with 272 K m of heat |
| **The judge** | about 16 more thermometers below, down to 300 m. The layer ends where it is 0.2 °C colder than on top |

The model never sees the judge. It only gets the surface. On a typical day (the middle one of all days) the layer ends at 14 to 22 m, depending on the summer. In 2016 it is 20 m.

**The heat isn't measured directly.** Sunlight and the infrared light of the clouds are. But the sea also loses heat, because it evaporates and because the air is colder. For this we need formulas with the wind and the humidity [@fairall2003]. And in fog the humidity sensor sends nothing, on 13 % of the summer days. So a hole here means "wet", and we fill it with 97 %. The holes are not random, they are weather. So don't fill them with the average.

:::{dropdown} Code: heat and temperature for one summer

One file of 3.6 MB, no login. The formula for the lost heat has one constant here (1.35 × 10⁻³). The fits of this page use the full COARE formulas, and in 2016 both give the same heat to the nearest K m.

```python
import urllib.request

import netCDF4
import numpy as np

FILE = "OS_PAPA_200706_M_TSVM_50N145W_dy.nc"
PAPA = "https://www.ncei.noaa.gov/data/oceans/ndbc/oceansites/DATA_GRIDDED/PAPA/"
urllib.request.urlretrieve(PAPA + FILE, FILE)
buoy = netCDF4.Dataset(FILE)
read = lambda name: np.ma.filled(buoy[name][:].astype(float), np.nan).reshape(len(buoy["TIME"]), -1)
depth, water = np.asarray(buoy["DEPTH"][:], float), read("TEMP")
top, air, humidity, sunlight, longwave = (
    read(name)[:, 0] for name in ("TEMP", "AIRT", "RELH", "SW", "LW")
)
speed = np.hypot(read("UWND")[:, 0], read("VWND")[:, 0])
humidity = np.where(np.isfinite(humidity), humidity, 97.0)  # it fails in fog

# the heat that goes into the sea, W/m²
vapour = lambda celsius: 6.112 * np.exp(17.67 * celsius / (celsius + 243.5))
drying = 0.622 / 1013 * (0.98 * vapour(top) - humidity / 100 * vapour(air))
sun = 0.945 * sunlight  # the rest is reflected
glow = 0.97 * (longwave - 5.67e-8 * (top + 273.15) ** 4)
carried = 1.23 * 1.35e-3 * speed * (1005 * (top - air) + 2.47e6 * drying)
net = sun + glow - carried


def summer(year, days=92):
    """The days from 1 June: temperature at 1 m, heat, sunlight (K m) and the wind's work."""
    first = int((np.datetime64(f"{year}-06-01") - np.datetime64("1950-01-01")).astype(int))
    rows = slice(i := first - int(buoy["TIME"][0]), i + days)

    def since(v):  # the integral from 1 June, with short holes filled by a line
        ok = np.isfinite(v[rows])
        v = np.interp(np.arange(days), np.flatnonzero(ok), v[rows][ok])
        return np.concatenate([[0.0], np.cumsum((v[1:] + v[:-1]) / 2)])

    metres = 86400 / (1025 * 3990)  # from W/m² for a day to K m
    return top[rows], metres * since(net), metres * since(sun), since((speed / 10) ** 3)


t = np.arange(92.0)
y, heat, light, wind = summer(2016)
```

`heat[-1]` is 272.3 K m.
:::

(gp-mean-idea)=
## The idea

**ELI5: the bill and the tip.** You paid 58 euros in a restaurant and want to know what a pizza costs. You remember five pizzas, and "some tip". If you are sure that there was no tip, then a pizza is 11.60. If you say "the tip was maybe one euro or two", you get about 11.30, and you know that you are not sure. But if you say "I have no idea about the tip", then a pizza can cost anything. The bill has only one number on it. It fits every price.

The physics is the pizza, and the Gaussian process is the tip. A flexible GP can pay for anything that the physics doesn't. **So the total always fits, and the total doesn't tell you if the price is right.** You need to say something about the tip, or see the menu.

For the trend there is a nicer picture. A GP without a mean goes back to zero when the readings end. With a line as the mean it goes back to the line. So the trend does little where you have readings, and everything where you have none.

:::{prf:algorithm} A mean with unknown numbers next to a GP
:label: gp-mean-alg

**Input:** readings $\vect{y}$, columns $\mat{B}$ with linear unknowns, maybe a model $\mathcal{M}(\vect{x}; \phi)$ with an unknown $\phi$, a kernel for the misfit.

1. Give the linear unknowns a wide normal prior, and add them to the kernel ([Step 2](#gp-mean-step-2)).
2. Put a grid over $\phi$. For each value take the physics away from the readings, and compute the evidence ([Step 5](#gp-mean-step-5)).
3. Find the settings of the kernel with the highest evidence, averaged over the grid ([Step 3](#gp-mean-step-3)).
4. The evidence on the grid is the posterior of $\phi$.
5. **Check it:** estimate $\phi$ from slow changes only and from fast changes only ([Step 6](#gp-mean-step-6)). If they disagree, then something is missing in the mean. Go back to 1 and add it.

**Output:** the trend, $\phi$ with an error bar, and a GP for what is left.
:::

(gp-mean-model)=
## The model

:::{prf:assumption} The readings are a mean, a smooth misfit and noise
:label: gp-mean-a1
:enumerator: A1

$$
\vect{y} = \mat{B} \gvect{\beta} + \vect{f} + \gvect{\varepsilon}, \qquad \vect{f} \sim \mathcal{N}(\vect{0}, \mat{K}_{XX}), \qquad \gvect{\varepsilon} \sim \mathcal{N}(\vect{0}, \sigma_\varepsilon^2 \mat{I})
$$ (gp-mean-eq-model)

$\mat{B}$ has one row for each day and one column for each piece of the trend, and $\gvect{\beta}$ are its unknown numbers. The kernel is a Matérn-3/2 in time, with a size and a reach. All summers share these settings.
:::

:::{aside}
**A1 breaks** if the misfit isn't something that goes up and down around zero, but grows all summer.
:::

:::{prf:assumption} One layer with one depth
:label: gp-mean-a2
:enumerator: A2

From June to August all the heat is mixed into a layer with the same depth $h$, and nothing else warms or cools this layer:

$$
\mathcal{M}(t; h) = \frac{H_h(t)}{h}, \qquad H_h(t) = H(t) - 0.23 \, e^{-h / 14 \, \mathrm{m}} S(t)
$$ (gp-mean-eq-physics)

$S$ is the sunlight in the same unit as $H$. The second term is the blue light that shines through the layer and warms the water below [@paulson1977].
:::

:::{aside}
**A2 breaks** every day. You have seen the black line. The question is if this matters for the average.
:::

:::{prf:assumption} We can say how wrong the physics is
:label: gp-mean-a3
:enumerator: A3

What the physics misses is a GP $\delta$ that doesn't depend on $h$, and its settings can be learned from the same readings.
:::

:::{aside}
**A3 breaks** almost always. It sounds harmless, and it is the reason why this page is long.
:::

**About the symbols.** In chapters 9 and 10 $\mat{B}$ was a small precision matrix. Here it is the table of trend columns, as in most books. And $\mat{A}$, which is $\mat{K}_{XX}$ plus $\sigma_\varepsilon^2 \mat{I}$, is the covariance of the readings *next to* the trend. In the [first look at trends](#gp-unknowns-prior) the trend was inside of $\mat{A}$.

(gp-mean-step-1)=
### Step 1: A line next to a Gaussian process

Uses [A1](#gp-mean-a1).

We begin with the simplest mean: two columns, a one and the heat. So the slope $\beta_1$ is one over a depth. If we know $\mat{A}$, then the best line is

$$
\hat{\gvect{\beta}} = \left( \mat{B}^\top \mat{A}^{-1} \mat{B} \right)^{-1} \mat{B}^\top \mat{A}^{-1} \vect{y}, \qquad \mathbb{V}[\hat{\gvect{\beta}}] = \left( \mat{B}^\top \mat{A}^{-1} \mat{B} \right)^{-1}
$$ (gp-mean-eq-gls)

which is called {term}`generalised least squares <Generalised least squares>`. It is the usual formula for a line, but with $\mat{A}^{-1}$ in the middle. Why? A plain line believes that each day brings new information. But if today is a bit too warm for the line, tomorrow will be too. $\mat{A}^{-1}$ knows which days say the same thing, and it counts them only once.

::::{figure}
:label: fig-gp-mean-trend

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "trend",
  "alt": "Temperature at 1 metre against the heat that went in, for 2016. The days follow a straight line from 8.3 to 15.8 degrees, with slow waves around it. The plain line has a very thin band. The line next to a Gaussian process has almost the same slope and a band four times as wide"
}
:::

Computed. The two lines are nearly the same. Look at the bands.
::::

| Summer 2016 | Slope as a depth | Two standard errors |
|:--|--:|--:|
| Plain line | 35.5 m | 34.6 to 36.5 m |
| Line next to a GP | 36.0 m | 32.4 to 40.5 m |

**The line hardly moves, but its error bar is four times as wide.** We have seen this [with the floats](#gp-unknowns-step-4). It is the same reason: 92 days in a row are not 92 readings.

And now compare with the judge. The layer was 20 m deep on a typical day, and only on one day in ten it was deeper than 30 m. Both lines say 36 m. **Even the wide error bar is far away.** Keep this in mind, we need a few more steps to understand it.

(gp-mean-step-2)=
### Step 2: The trend is a kernel, and a flat prior is its limit

Uses [Eq. %s](#gp-mean-eq-gls).

There is a second way to get the line, without a new formula. Give $\gvect{\beta}$ a normal prior with covariance $\mat{V}$. Then $\mat{B} \gvect{\beta}$ is a Gaussian vector like all others, and we add it to the kernel:

$$
\vect{y} \sim \mathcal{N}\left( \vect{0}, \; \mat{A} + \mat{B} \mat{V} \mat{B}^\top \right)
$$ (gp-mean-eq-kernel)

So the trend is {term}`integrated out <Integrated out>`, and everything that we know about GPs works as before. If the prior is so wide that it doesn't say anything, we get back [Eq. %s](#gp-mean-eq-gls). For a new place with trend columns $\vect{b}_*$ and covariances $\vect{k}_*$ the map becomes

$$
\mu_* = \vect{b}_*^\top \hat{\gvect{\beta}} + \vect{k}_*^\top \mat{A}^{-1} (\vect{y} - \mat{B} \hat{\gvect{\beta}})
$$

$$
v_* = \underbrace{k_{**} - \vect{k}_*^\top \mat{A}^{-1} \vect{k}_*}_{\text{as if we knew the trend}} + \underbrace{\vect{r}_*^\top \left( \mat{B}^\top \mat{A}^{-1} \mat{B} \right)^{-1} \vect{r}_*}_{\text{we don't}}, \qquad \vect{r}_* = \vect{b}_* - \mat{B}^\top \mat{A}^{-1} \vect{k}_*
$$ (gp-mean-eq-kriging)

This is {term}`universal kriging <Universal kriging>`, and it is much older than the name Gaussian process [@matheron1963]. Look at $\vect{r}_*$: it is the part of the trend at the new place that the readings around it can't already tell. Between readings it is almost zero. Far away it is all of $\vect{b}_*$.

How wide is "wide"? We try it, with the slope of 2016. Its true size is about 0.03.

| Prior of the slope, standard deviation | Slope, double precision | Slope, single precision |
|--:|--:|--:|
| 0.01 | 0.02713 | 0.0271 |
| 0.1 | 0.02776 | 0.0278 |
| **1** | 0.02776 | 0.0278 |
| 100 | 0.02776 | **−0.074** |
| 10,000 | 0.02796 | nonsense |
| 1,000,000 | **−0.129** | nonsense |
| Flat, by [Eq. %s](#gp-mean-eq-gls) | 0.02776 | |

**Ten times the size that you expect is already flat.** A prior that is a million times too wide isn't more honest. It only fills the matrix with huge numbers, and the readings get lost in the rounding. This is a real trap, because JAX uses single precision if you don't ask for more.

:::{dropdown} Code: the line in three ways

```python
import jax
import jax.numpy as jnp
import kernellib as kl

jax.config.update("jax_enable_x64", True)


# user
# A = K_XX + σ_ε² I, the covariance of the readings next to the trend
# (N,) → (N, N)
def beside(t, size, reach, noise):
    K = kl.Matern(variance=size**2, lengthscale=reach, nu=1.5)(t[:, None], t[:, None])
    return K + noise**2 * jnp.eye(len(t))


# β̂ = (Bᵀ A⁻¹ B)⁻¹ Bᵀ A⁻¹ y, and its covariance (Bᵀ A⁻¹ B)⁻¹
# (N,), (N, P), (N, N) → (P,), (P, P)
def trend_of(y, B, A):
    AB = jnp.linalg.solve(A, B)
    cov = jnp.linalg.inv(B.T @ AB)
    return cov @ (AB.T @ y), cov


B = jnp.stack([jnp.ones(92), heat], axis=1)
A = beside(t, 0.44, 3.9, 0.071)
beta, cov = trend_of(y, B, A)
line, left, _, _ = jnp.linalg.lstsq(B, y)
line_cov = left[0] / (92 - 2) * jnp.linalg.inv(B.T @ B)

# today (kernellib): the same trend as a kernel, with the priors 𝒩(0, 100²) and 𝒩(0, 1²)
wide = kl.Linear(variance=1.0, bias=100.0**2)
C = A + wide(B[:, 1:], B[:, 1:])
slope = B[:, 1] @ jnp.linalg.solve(C, y)  # Cov(β₁, y) C⁻¹ y
```

`1 / beta[1]` is 36.0 m and `1 / line[1]` is 35.5 m. `slope` is 0.02777, the same as `beta[1]` in all digits that matter.
:::

(gp-mean-step-3)=
### Step 3: Settings, when there is also a trend

Uses [Step 1](#gp-mean-step-1).

We acted as if we knew $\mat{A}$. But the size, the reach and the noise have to come from the same readings, and here is a small trap. The easy way is: for each setting, take the best line, and see how likely the readings are. This is the *profile* likelihood. The other way is to average over all lines, which is the evidence:

$$
\log \int p(\vect{y} \mid \gvect{\beta}, \gvect{\theta}) \, \mathrm{d}\gvect{\beta} = \log p(\vect{y} \mid \hat{\gvect{\beta}}, \gvect{\theta}) - \tfrac{1}{2} \log \det \left( \mat{B}^\top \mat{A}^{-1} \mat{B} \right) + \tfrac{P}{2} \log 2 \pi
$$ (gp-mean-eq-restricted)

With a flat prior it has its own name, the {term}`restricted likelihood <Restricted likelihood>` [@patterson1971]. $P$ is the number of columns. What does the extra term do? The best line always takes a bit too much from the readings. So what is left for the GP is too small, the profile likelihood believes in a small misfit, and then the error bar of the line is too narrow. The extra term pays this back. It is the same idea as dividing by $N - 1$ and not by $N$ in a variance.

Does it matter? We make up 2,000 summers with a known slope and our settings, fit each of them both ways, and count how often the 95 % interval holds the truth.

::::{figure}
:label: fig-gp-mean-settings

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "settings",
  "alt": "The share of 95 percent intervals that hold the true slope, against the number of days in the record from 20 to 92. With the true settings it is 95 percent. With the restricted likelihood it goes from 86 to 93, with the profile likelihood from 69 to 89, and with a plain line it stays between 42 and 47 percent"
}
:::

Computed, 2,000 made-up summers for each length. The top line knows the settings, the others don't.
::::

**With 20 days the profile likelihood gives you 69 % where it promises 95 %, and the evidence 86 %.** With 92 days it is 89 and 92 %. So it matters if you have few readings, or a long reach, or many columns. Neither is perfect, because both take one best setting. To [average over the settings](#gp-part-3) is the next step, and chapter 13 does it.

**One warning about the flat prior.** You can't use the restricted likelihood to choose between two trends. We gave the heat once in K m and once in K cm. This changes nothing about the model, but its value moves by $\ln 100 = 4.6$ nats. So for the choice of a mean we always take real, wide priors. On this page these are $\mathcal{N}(10, 10^2)$ °C for the level and for the later pieces what I write next to them.

:::{dropdown} Code: both likelihoods

```python
# user
# twice the difference is ln det(Bᵀ A⁻¹ B): the price of the trend
# → log p(y ∣ β̂, θ), log ∫ p(y ∣ β, θ) dβ
def two_likelihoods(theta, y, B, t):
    size, reach, noise = jnp.exp(theta)
    A = beside(t, size, reach, noise)
    beta, cov = trend_of(y, B, A)
    r = y - B @ beta
    N, P = B.shape
    profile = -0.5 * (
        r @ jnp.linalg.solve(A, r) + jnp.linalg.slogdet(A)[1] + N * jnp.log(2 * jnp.pi)
    )
    volume = 0.5 * jnp.linalg.slogdet(cov)[1] + 0.5 * P * jnp.log(2 * jnp.pi)
    return profile, profile + volume


settings = jnp.log(jnp.array([0.44, 3.9, 0.071]))
metres = two_likelihoods(settings, y, B, t)
centimetres = two_likelihoods(settings, y, B * jnp.array([1.0, 100.0]), t)
```

`metres` is (43.64, 36.97) and `centimetres` is (43.64, 32.37).
:::

(gp-mean-step-4)=
### Step 4: Outside of the data the mean is all there is

Uses [Eq. %s](#gp-mean-eq-kriging).

Now we end the readings on 31 August, and ask for the first three weeks of September. The reach of our GP is four days. So after ten days it has forgotten the last reading, and only the mean is left. We try five of them. Two we know already: a line in time, and a line on the heat. The others come [later](#gp-mean-step-7).

::::{figure}
:label: fig-gp-mean-outside

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "outside",
  "alt": "The temperature of summer 2016 with a forecast for 1 to 21 September. With a line in time the forecast goes on rising to 17.8 degrees with a narrow band, while the measured temperature stays near 16 and then falls to 15.4. With a level it falls back towards 13 with a very wide band"
}
:::

Computed. The open circles are hidden. Go through the buttons, and then through the summers.
::::

In 2016 the forecasts for 21 September are:

| Mean | Forecast, °C | Standard deviation |
|:--|--:|--:|
| A level | 13.0 | 2.1 |
| A line in time | 17.8 | 0.7 |
| A line on the heat | 16.5 | 0.5 |
| **Measured** | **15.4** | |

**The line in time is the most dangerous one.** It fits the summer much better than a level. Its evidence is 77 nats higher for all summers together. But autumn begins, and the line doesn't know. It goes on, with a narrow band, and in 11 summers only 42 % of the days are inside of the 95 % band. The level is a bad guess, but it knows it.

So here is the rule: **the evidence tells you which mean is good where you have readings.** It never tells you if the mean is still true outside of them. That has to come from you. This is why physics is so attractive as a mean: it knows that less heat in September means less warming.

(gp-mean-step-5)=
### Step 5: Physics as the mean

Uses [A2](#gp-mean-a2) and [A3](#gp-mean-a3).

Now we do it properly. The mean is [Eq. %s](#gp-mean-eq-physics), with an unknown level $T_0$, and a GP $\delta$ for the misfit:

$$
y(t) = T_0 + \mathcal{M}(t; h) + \delta(t) + \varepsilon, \qquad \delta \sim \mathcal{GP}(0, k)
$$ (gp-mean-eq-kennedy)

This is the famous model of Kennedy and O'Hagan for a computer model that is not perfect [@kennedy2001]. The depth $h$ isn't linear, because it is also in the part of the light that shines through. But it is only one number, so we take a grid of 160 depths between 4 and 120 m, and compute the evidence for each. All of them use the same $\mat{A}$. So we need one Cholesky factor and 160 right-hand sides, and it is almost free. The size and the reach are fitted to all 11 summers together: 0.44 °C, 3.9 days, and 0.07 °C of noise.

::::{figure}
:label: fig-gp-mean-misfit

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "misfit",
  "alt": "On the left how likely each depth is for summer 2016. With no extra drift there is a sharp peak at 35 metres, outside of the green range of the thermometers with a typical day at 20 metres. With a larger drift the peak becomes wide and moves left. On the right the warming of a 17 metre layer without a misfit, which reaches 23 degrees while the measured temperature is 16"
}
:::

Computed in your browser, with one Cholesky factor for each change. First leave the middle slider at zero.
::::

For 2016 the model says **35.4 m, between 31.6 and 40.0 m.** The curve goes through all days, the misfit is small and looks like weather, and the evidence is 52 nats better than for the line in time. If you had no thermometers on the wire, you would write this number into a paper.

And it is wrong. Not only in 2016:

::::{figure}
:label: fig-gp-mean-judge

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "judge",
  "alt": "Eleven summers, one row each. The green bars show the depth of the layer from the thermometers, with a typical day between 14 and 22 metres. The blue intervals of the model with heat only lie between 25 and 60 metres, right of all typical days. With heat and wind they lie between 11 and 28 metres, and nine of eleven hold the typical day"
}
:::

Computed, and measured on the wire. Start with "Heat".
::::

**In 0 of 11 summers the typical depth is inside of the interval.** The model says 28 to 50 m, and the wire says 14 to 22 m. More data doesn't help. It would only make the interval narrower, around the wrong depth.

:::{dropdown} Code: the depth on a grid, for all summers

`windy` adds one more column, which we need in [Step 7](#gp-mean-step-7).

```python
import scipy.optimize as so

h = jnp.exp(jnp.linspace(jnp.log(4.0), jnp.log(120.0), 160))  # the depths, m
YEARS = (*range(2010, 2020), 2021)
season = [np.stack(v) for v in zip(*map(summer, YEARS))]


# M(t; h) = H_h(t) / h, with the sunlight that shines through taken away
# (N,), (N,) → (N, 160)
def physics(heat, light):
    return (heat[:, None] - 0.23 * jnp.exp(-h / 14) * light[:, None]) / h


# user
# log p(y ∣ h) for every depth: one factor of the days, 160 right-hand sides
def score(theta, y, heat, light, wind, windy):
    seen = jnp.isfinite(y)
    A = beside(t, *jnp.exp(theta)) + 10.0**2 + windy * jnp.outer(wind, wind)
    A = jnp.where(jnp.outer(seen, seen), A, jnp.eye(len(t)))  # a hole says nothing
    r = jnp.where(seen, y - 10.0, 0.0)[:, None] - seen[:, None] * physics(heat, light)
    L = jnp.linalg.cholesky(A)
    w = jax.scipy.linalg.solve_triangular(L, r, lower=True)
    return (
        -0.5 * (w**2).sum(0)
        - jnp.log(jnp.diag(L)).sum()
        - 0.5 * seen.sum() * jnp.log(2 * jnp.pi)
    )


@jax.jit
@jax.value_and_grad
def loss(theta, windy):
    q = jax.vmap(score, (None, 0, 0, 0, 0, None))(theta, *season, windy)
    return -(jax.nn.logsumexp(q, axis=1) - jnp.log(len(h))).sum()


found, depths = {}, {}
for windy in (0.0, 1.0):
    fit = so.minimize(loss, jnp.log(jnp.array([0.4, 4.0, 0.07])), (windy,), jac=True)
    p = jax.vmap(lambda *s: jax.nn.softmax(score(jnp.array(fit.x), *s, windy)))(*season)
    middle = [np.interp((0.025, 0.5, 0.975), np.cumsum(q) - q / 2, h) for q in p]
    found[windy], depths[windy] = fit, np.array(middle)
```

Both fits take 15 seconds together. With the simple formula for the heat, `depths[0.0][6]` is 31.6, 35.4 and 40.0 m for 2016, and `depths[1.0][6]` is 12.5, 16.4 and 23.4 m. The evidence is 197.9 and 306.3. (The report has 203.3 and 310.2. It has the full formulas, and takes the thermometer at 5 m on ten days when the upper one was off.)
:::

(gp-mean-step-6)=
### Step 6: Find the mistake without a judge

Uses [Step 5](#gp-mean-step-5).

How could we have seen this without the wire? There is a check that needs nothing new. If the layer really had one depth, then the slope of temperature on heat would be the same everywhere. So it must be the same for *fast* changes, from today to tomorrow, and for *slow* ones, over the whole summer.

::::{figure}
:label: fig-gp-mean-changes

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "changes",
  "alt": "The depth from changes over 1 to 8 days, and over the whole summer. Changes over one day say 11.7 metres, over three days 13.6, over eight days 16.8. The whole summer says between 29 and 49 metres. The thermometers on the wire say 13 to 18 metres"
}
:::

Computed, without any GP: take differences between days, and draw a line through them.
::::

| Changes over | Depth, m |
|:--|--:|
| 1 day | 11.7 |
| 3 days | 13.6 |
| 8 days | 16.8 |
| the whole summer | 29 to 49, the middle one 37 |

**Fast changes say 12 m and slow ones 37 m.** The same model, the same readings, three times as much. So this isn't noise, something is missing. A sunny day warms a shallow layer, quickly. But over weeks some of this heat goes deeper, and the surface doesn't warm as much as it "should".

And which one did our GP choose? It has a reach of 4 days. So it can explain all fast changes as misfit, and for it they carry almost no information about $h$. A slow change that goes on for three months is something that it can't do. Therefore the slow slope wins. You see how sneaky this is: **the GP was put there to take care of the misfit, and by its reach it decided which part of the data to believe.** Here it believed the wrong one.

This is {term}`confounding <Confounding>`. In numbers: the data only see the sum $\mathcal{M}(t; h) + \delta(t)$. If we change $h$ from 35 to 17 m and at the same time let $\delta$ fall by 7.6 °C until the end of August, then the sum stays the same. Go back to [the figure above](#fig-gp-mean-misfit) and move the last slider to see it. Only the prior of $\delta$ says that one is more likely than the other. And our prior says: a misfit of 7.6 °C is impossible, since the size is 0.44 °C. But this size was learned from the fast wiggles.

(gp-mean-step-7)=
### Step 7: What helps, and what doesn't

Uses [Step 6](#gp-mean-step-6) and [A3](#gp-mean-a3).

There are four things that people do. We try all of them.

**1. Be honest about how wrong the physics can be.** We add a slow drift $b \, t$ to the misfit, with a prior on its size at the end of August. If we say that the physics may be off by up to 10 °C, the depth of 2016 becomes 25 m, and it can be anywhere between 10 and 103 m. In 11 of 11 summers the typical depth is inside. That's honest, but in the middle summer the interval is 45 m wide, so we have learned little. This is the general lesson of @brynjarsdottir2014: a better prior on the misfit is worth more than more data, and a vague one gives you a vague answer.

Can the data tell us the size of the drift? A little. The evidence goes from 203.3 without a drift to 214.0 with 10 °C, and falls again after that. So the readings did ask for help. If you had only looked at the fit, you would not have noticed.

**2. Forbid the misfit to look like the physics.** Then nobody can compete [@plumlee2017]. With the columns $\mat{B}$ from Step 1 the new covariance is

$$
\mat{K}^{\perp} = \mat{K} - \mat{K} \mat{B} \left( \mat{B}^\top \mat{K} \mat{B} \right)^{-1} \mat{B}^\top \mat{K}
$$ (gp-mean-eq-orthogonal)

which is a GP where the best line through the misfit is always zero. The interval for 2016 is now 35.3 to 35.8 m. **Half a metre, and in 0 of 11 summers it holds the typical depth.** So is the method bad? No, it answers another question. The parameter is now *defined* as the one of the best line, so it must be the number of the plain line, 35.5 m. It has a meaning, too: this is how deep the heat of the summer had spread until the end of August. We can check it on the wire, where the warming goes down to 35.3 m. In the other summers it is off by up to 18 m, so even this is only a rough number, and the half metre is a promise that nobody should make.

**3. Get a second kind of data.** If the surface doesn't warm enough, then the heat is either gone (carried away by currents, or our formulas are wrong), or it is below. The surface can't tell. The wire can: down to 120 m we find 94 % of the heat of an average summer (between 55 % in 2017 and 136 % in 2019). **So most of the heat didn't leave. It went down.** A few readings of another kind have cleared up what 1,012 readings of the first kind couldn't.

**4. Put the missing thing into the mean.** Now we know what it is. The wind stirs the water, and it lifts cold water from below into the layer. The work that the wind does grows with the third power of its speed $U$ [@kraus1967]. So we add one more column:

$$
\mathcal{M}(t; h, c) = \frac{H_h(t)}{h} - c \, W(t), \qquad W(t) = \int_0^t \left( \frac{U(s)}{10 \, \mathrm{m/s}} \right)^3 \mathrm{d}s
$$ (gp-mean-eq-wind)

with $c \sim \mathcal{N}(0, 1^2)$, in °C for one day with 10 m/s. It is linear, so [Step 2](#gp-mean-step-2) takes care of it, and the code gets one more term.

**The evidence jumps from 203 to 310 nats.** For 2016 the depth is now **16.4 m, between 12.5 and 23.4 m**, and on the wire it is 20.2 ✓. In 9 of 11 summers the typical depth is inside, and the interval is 7 m wide and not 45.

::::{figure}
:label: fig-gp-mean-pieces

:::{anywidget} figures/mean.mjs
:css: figures/start.css

{
  "figure": "pieces",
  "alt": "The summer of 2016 in three pieces. The heat alone would warm a layer of 16 metres by 15.3 degrees until the end of August. The wind takes away 7.9 degrees. What the Gaussian process adds stays within half a degree of zero. The sum follows the measured warming of 7.6 degrees"
}
:::

Computed. The green line is what is left for the GP.
::::

**Units check.** Is this amount of stirring possible, or did we just give the model one more knob? In 2016 $c$ is 0.25 °C a day at 10 m/s. To pull water up that is colder, and so heavier, you need energy: $\tfrac{1}{2} \rho g \alpha h^2 c$, where $\rho = 1025$ kg/m³, $g$ is gravity and $\alpha = 1.5 \times 10^{-4}$ /K says how much water grows when it warms. With $h = 16.4$ m this is $5.8 \times 10^{-4}$ W/m². A wind of 10 m/s gives $2.0 \times 10^{-3}$ W/m² to the turbulence in the water. So we need 30 % of it, and in the other summers 25 to 46 %. It is less than one, so it's possible ✓.

**Is it really the wind of these days?** The column $W$ goes up all summer, and maybe any column that goes up would help. So we give each summer the wind of another summer, in all ten ways. The evidence is then 184 to 197 nats, worse than without any wind. With the average wind for all summers it is 220. With the true one it is 310 ✓.

(gp-mean-solved)=
### Running example: How deep is the layer?

| | Evidence, 11 summers | Depth, m (from summer to summer) | Width of the interval | A typical day is inside |
|:--|--:|--:|--:|--:|
| Heat | 203.3 | 28 to 50 | 9 m | 0 of 11 |
| Heat, misfit orthogonal | | 29 to 49 | 0.5 m | 0 of 11 |
| Heat and a drift | 214.0 | 12 to 35 | 45 m | 11 of 11 |
| **Heat and wind** | **310.2** | **13 to 23** | **7 m** | **9 of 11** |
| The wire, a typical day | | 14 to 22 | | |

**So the answer is: about 16 m, from the surface alone, and the wire says 18 m.** The error is 3 m from summer to summer, and on average we are 1.2 m too shallow. The two summers outside are 2014, where the wire says 21.6 m and the model at most 18.3 m, and 2013, where it is just at the edge.

To be fair, what is "the" depth of a layer that jumps from 5 to 30 m within a few days? The heat is divided by $h$, so the days with a thin layer count more. If we average $1/h$ and turn it around, the wire says 9 to 15 m, and only 4 of 11 intervals hold this number. So our 16 m is somewhere between the two. **The model has one depth, the sea has not, and no error bar tells you which average you got.**

(gp-mean-test)=
### Running example: Hidden weeks, and September

We hide three weeks in the middle of each summer, at three different places, and fit the settings again without them. Heat and wind are known on the hidden days, since the question is about the water. The rivals have no model: a line between the last day before and the first day after, and the same line plus the average of the other ten summers.

| Hidden three weeks, 11 summers | Typical error, °C | Inside of 95 % | Nats per day |
|:--|--:|--:|--:|
| A level | 0.53 | 97 % | −0.84 |
| A line in time | 0.49 | 94 % | −0.68 |
| Heat | 0.44 | 92 % | −0.57 |
| Heat and a drift | 0.42 | 93 % | −0.51 |
| **Heat and wind** | **0.29** | 95 % | **−0.16** |
| Line between the nearest days | 0.37 | | |
| The other summers | 0.36 | | |

- **Only the mean with the wind beats the simple line**, in 9 of 11 summers. It is ahead of the heat alone in all of them.
- The physics without the wind loses against a ruler. A GP with half of the physics is worse than no model at all here.
- The order of the scores is the order of the evidence.

Then September, three weeks after the last reading:

| 1 to 21 September, 11 summers | Typical error, °C | Inside of 95 % | Nats per day |
|:--|--:|--:|--:|
| A level | 1.25 | 100 % | −1.43 |
| A line in time | 1.68 | 42 % | −3.77 |
| Heat | 1.01 | 62 % | −2.12 |
| **Heat and a drift** | 0.57 | 97 % | **−0.72** |
| Heat and wind | 0.83 | 77 % | −1.26 |
| The same as on 31 August | 0.41 | | |
| **The other summers** | **0.40** | | |

**Here the best model loses, against "the same as yesterday".** It is 0.6 °C too cold. Why? In September the first storms come, and on a typical day the layer goes from 18 m in August down to 26 m (on the wire). So $h$ and $c$ from the summer aren't true any more. And the mean with the vague drift, which knew the least about the depth, is the best of the five. In evidence it was 96 nats behind.

So the evidence and the hidden weeks agree with each other, and September disagrees with both. **That's not a contradiction.** Evidence and hidden weeks both ask "is this a good summer model?". September asks if it holds in the next season, and none of our readings knew that.

(gp-mean-cost)=
## What it costs

A trend costs nothing. With $\mat{A} = \mat{L} \mat{L}^\top$ we solve for $P$ more columns, and a grid over a parameter of the physics is $G$ more columns.

| One core, compiled | 92 readings | 1,000 | 4,000 |
|:--|--:|--:|--:|
| The Cholesky factor, $N^3 / 3$ | 0.08 ms | 15 ms | 720 ms |
| The readings | 0.02 ms | 1.5 ms | 100 ms |
| The readings and 3 trend columns | 0.02 ms | 1.6 ms | 100 ms |
| A grid of 160 depths | 0.15 ms | 6 ms | 150 ms |

This is only so cheap because the misfit doesn't depend on the physical parameter. If your physics is slow, then each point of the grid is a run of the simulator, and this is the real price. With more than three parameters you can't use a grid. Then you sample them, with [NUTS](#gp-unknowns-step-7) for example, and the GP part stays the same.

The trend also works in all fast forms of the GP. In [state space](#gp-state-space) a level is a state that never moves, and in the [precision form](#gp-precision) it is one more node.

(gp-mean-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|:--|:--|:--|:--|
| [A1](#gp-mean-a1), the misfit goes up and down around zero | it grows all summer | fast and slow changes give different slopes | [Step 6](#gp-mean-step-6), and find what is missing |
| [A2](#gp-mean-a2), one depth | storms, and September | a forecast that is too cold in all 11 summers | make $h$ a function of time too, but then it can also explain everything |
| [A3](#gp-mean-a3), the size of the misfit is in the readings | always, a bit | narrow error bars around a wrong number | say how wrong the physics can be, with a prior in °C |
| the trend goes on | outside of the data | the line in time in September | a mean that knows why, or a wide prior |
| the prior is wide, but not too wide | single precision | a slope with the wrong sign | ten times the size you expect |
| the wind only stirs | wind also cools, and brings clouds | the same column stands for two things | here the heat has its own column, so only the stirring is left |

**And our own success story?** We chose the wind because we had seen the wire. If you try enough columns, then some column will improve the evidence, for example anything that grows from June to August. We had four reasons to believe in this one: the wire found the heat below, the energy is enough, the winds of other summers don't work, and the depth fits a judge that the model had not seen. The evidence alone would not be a reason.

(gp-mean-which)=
## Which one to use

| You want | Take | Watch out for |
|:--|:--|:--|
| a map between readings | any mean, a level is enough | a trend adds little here |
| a map outside of the readings | a mean that you believe *there*, with a wide prior | a line in time |
| the slope of a trend | the line next to a GP, evidence for the settings | a plain line is too sure, by 4 times here |
| to compare two trends | the evidence with real priors | flat priors, they depend on the unit |
| a forecast from an imperfect model | physics plus a GP, with a drift | test it in the next season |
| **a physical parameter** | physics plus a GP, *and* a second kind of data | an interval that is narrow and wrong |
| a parameter that only has to be reproducible | the orthogonal misfit | say what it means, it isn't the physical one |

In pyrox-gp a trend with a wide prior is a `Linear` kernel on the trend columns, and physics is the `mean_fn` of the prior.

:::{dropdown} Code: the final model in pyrox, with a forecast

```python
import pyrox_gp as gp

size, reach, noise = np.exp(found[1.0].x)
y, heat, light, wind = summer(2016, 113)
X = jnp.stack([jnp.arange(113.0), heat, light, wind], axis=1)

# today (kernellib): the misfit in time, a free level, and the wind's work with 𝒩(0, 1²)
kernel = kl.Sum(
    kl.ActiveDims(kl.Matern(variance=size**2, lengthscale=reach, nu=1.5), dims=(0,)),
    kl.ActiveDims(kl.Linear(variance=1.0, bias=10.0**2), dims=(3,)),
)


# today (pyrox-gp): the physics is the mean function
def with_depth(d):
    warmed = lambda X: 10.0 + (X[:, 1] - 0.23 * jnp.exp(-d / 14) * X[:, 2]) / d
    return gp.GPPrior(kernel, X[:92], mean_fn=warmed)


june_to_august = jnp.asarray(y[:92])
weights = jax.nn.softmax(
    jnp.array([with_depth(d).log_marginal(june_to_august, noise**2) for d in h])
)
best = float(h[jnp.argmax(weights)])
september = with_depth(best).condition(june_to_august, noise**2).predict_mean(X[92:])
off = y[92:] - september
```

`best` is 16.1 m. The forecast for September 2016 is 0.4 °C off in a typical day, and 0.3 °C too cold on average.
:::

Three short questions for your own problem:

1. **What can my GP explain that the mean should explain?** Look at the reach. All that is slower goes into the parameter.
2. **Do slow and fast changes agree?** Or north and south, or day and night. A true parameter is the same everywhere.
3. **Which other instrument sees the parameter?** One day with it can be worth more than ten summers without.

The next page asks the same about the kernel. If a network is allowed to find the inputs, then even more parts can explain the same data ([12.2](#gp-deep-kernel)). And how to average over the settings and not only take the best is [chapter 13](#gp-ch13).

(gp-mean-reference)=
## Words and symbols

{term}`Integrated out <Integrated out>`, {term}`universal kriging <Universal kriging>` and {term}`confounding <Confounding>` have their entries on [another page](#gp-unknowns-glossary). New here are:

:::{glossary}
Generalised least squares
: The best line when the errors of the readings are not independent. Readings that say the same thing are counted once.

Restricted likelihood
: The probability of the readings for given settings, averaged over all trends with a flat prior. Also called REML. It doesn't take the trend for free, but its value depends on the units of the trend.

Model discrepancy
: The difference between a physical model with its best parameters and the real world. Here it is a Gaussian process, and we call it the misfit.
:::

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $N$, $P$, $G$ | days, columns of the trend, depths on the grid | 92, 2 or 3, 160 | — |
| $\vect{y}$, $y(t)$ | temperature at 1 m | $\mathbb{R}^{N}$ | °C |
| $\mat{B}$, $\vect{b}_*$ | columns of the trend at the readings, at a new day | $\mathbb{R}^{N \times P}$, $\mathbb{R}^{P}$ | — |
| $\gvect{\beta}$, $\hat{\gvect{\beta}}$, $\beta_1$ | numbers of the trend, their best values, the slope | $\mathbb{R}^{P}$ | °C, 1/m |
| $\mat{V}$ | prior covariance of $\gvect{\beta}$ | $\mathbb{R}^{P \times P}$ | — |
| $\vect{f}$, $\delta(t)$ | the Gaussian process, the misfit | $\mathbb{R}^{N}$ | °C |
| $\mat{K}_{XX}$, $\mat{K}$, $\mat{K}^{\perp}$ | covariance of the misfit, the one that can't look like the trend | $\mathbb{R}^{N \times N}$ | °C² |
| $\gvect{\varepsilon}$, $\sigma_\varepsilon$ | noise, its size | $\mathbb{R}^{N}$ | °C |
| $\mat{A}$, $\mat{L}$ | $\mat{K}_{XX} + \sigma_\varepsilon^2 \mat{I}$, its Cholesky factor | $\mathbb{R}^{N \times N}$ | °C² |
| $\vect{k}_*$, $k_{**}$, $\vect{r}_*$ | covariances of a new day, its variance, the part of the trend that the readings around it don't tell | $\mathbb{R}^{N}$, $\mathbb{R}$, $\mathbb{R}^{P}$ | °C² |
| $\mu_*$, $v_*$ | mean and variance at a new day | $\mathbb{R}$ | °C, °C² |
| $\mathcal{M}$, $\phi$ | the physical model, its parameters (here $h$) | — | °C |
| $T_0$, $h$ | temperature on 1 June, depth of the layer | $\mathbb{R}$ | °C, m |
| $H$, $H_h$, $S$ | heat since 1 June, the part that stays in the layer, sunlight | $\mathbb{R}$ | K m |
| $b$ | drift of the misfit | $\mathbb{R}$ | °C/day |
| $U$, $W$, $c$ | wind speed, its work since 1 June, its effect | $\mathbb{R}$ | m/s, days, °C/day |
| $\gvect{\theta}$ | settings: size, reach, noise | $\mathbb{R}^{3}$ | °C, days, °C |
:::

The fits, the checks against dense algebra, the made-up summers and the drawing code are in GeoBench, in [`reports/gp-ocean-warming/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-ocean-warming). The buoy belongs to the Ocean Climate Stations group of NOAA's Pacific Marine Environmental Laboratory, and its heat budget has been closed much more carefully than here [@cronin2015].
