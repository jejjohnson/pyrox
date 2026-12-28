---
title: "16.2 · Between the layers: will the sun be out in an hour?"
subtitle: "Gaussian processes · stacked"
short_title: "16.2 Between the layers"
description: "In an hour a cloud is in front of the sun or it isn't. A forecast should have two peaks, and a stack of two Gaussian processes can make them. But if you train it the usual way, it doesn't. We look at what goes from one layer to the next, as random draws or as a few fixed points, and find that this choice matters little. What matters is whether you average the logs or take the log of the average."
label: "gp-between"
date: "2026-12-28"
keywords: ["Gaussian processes", "deep Gaussian processes", "deep sigma point processes", "sigma points", "variational inference", "probabilistic forecast", "sunshine", "solar power", "clouds", "pyrox"]
abbreviations:
  GP: Gaussian process
  KL: Kullback–Leibler divergence
  CRPS: continuous ranked probability score
---

+++ {"part": "abstract"}

The first layer of a deep GP gives a number with an error bar, and the second layer wants a number. So we send several numbers, each on its own way through the stack. They can be random draws or a few points that the model learns. We forecast the sunshine at four American weather stations one hour ahead. Random or fixed: nearly the same. With the usual training objective both are exactly as good as one single layer, and we show why: every way has to explain every reading, so the ways all end up in the same place. If we average the densities first and take the logarithm later, the forecast gets its two peaks, and the log score goes from 0.07 to 0.44. But then it's another model, and its error bars mean something else. And looking up the 100 most similar hours is nearly as good (0.42).

+++

(gp-between-problem)=
## The problem

In [16.1](#gp-layers) we stacked two layers and drew one random number between them. It worked, and we didn't ask any questions. Now we do. What should go from one layer to the next?

### Running example: The next hour of sunshine

A solar plant wants to know how much sun it gets in an hour. On a clear or on a grey day that's easy. On a day with broken clouds it isn't, and it's not a matter of a larger error bar. The sun is either out or behind a cloud. "Half of the sun, plus or minus a half" is the one thing that rarely happens.

NOAA's Climate Reference Network measures sunshine every five minutes [@diamond2013]. We take the year 2024 at four stations: Boulder in Colorado at the foot of the Rocky Mountains, Hilo on the rainy side of Hawaii, Titusville in Florida near Cape Canaveral, and Santa Barbara in California. We divide each reading by what a clear sky would give at this height of the sun [@haurwitz1945], and call it the **clearness**. 0 is dark, 1 is a clear sky. A bit more than 1 is possible, when bright clouds beside the sun send extra light.

From the last hour we take three numbers: the clearness now, its mean, and how much it went up and down. **What is the clearness one hour later?**

::::{figure}
:label: fig-gp-between-day

:::{anywidget} figures/between.mjs
:css: figures/start.css

{
  "figure": "day",
  "alt": "Left, the clearness in Boulder on 14 July 2024. It is low at sunrise, jumps between 0.4 and 1.2 in the morning, is near one around noon and low again in the afternoon. Right, the forecast for one hour after 10:53. With the usual bound it is one wide bell around 0.75. The other models have a sharp peak near one and a wide foot below"
}
:::

Three days in Boulder. Move the time, and choose a model. All forecasts are for hours that the models haven't seen.
::::

Start with the usual bound. It has one bell, always about equally wide. Around noon on a sunny day it still thinks that a clearness of 1.4 is possible. Then choose one of the others.

:::{dropdown} Code: 600 hours in Boulder

To keep it small we only use two of the three numbers here: the mean of the last hour and its spread. From NOAA's U.S. Climate Reference Network, station Boulder 14 W, 2024.

```python
import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
import optax
import pyrox_gp as px
from scipy.special import logsumexp

jax.config.update("jax_enable_x64", True)
# mean clearness of the last hour, its spread, and the clearness one hour later, all in percent; Boulder, Colorado, 2024
HOURS = """
113 2 122; 94 2 98; 1 1 2; 106 4 59; 108 2 97; 78 13 72; 104 9 78; 24 8 82; 29 8 22; 81 25 19; 47 40 18; 100 1 102; 39 11 78; 97 1 99; 15 21 116; 26
10 13; 37 3 31; 43 9 63; 102 7 14; 50 37 26; 99 18 68; 102 1 104; 86 27 3; 99 6 64; 103 0 103; 103 0 110; 47 26 116; 86 23 1; 102 1 102; 3 1 5; 98 6
100; 29 38 106; 104 0 103; 111 4 95; 45 18 88; 40 24 5; 78 21 40; 107 10 106; 100 4 105; 102 13 95; 97 0 98; 46 18 18; 99 0 99; 21 11 40; 98 10 97; 94
14 23; 62 16 70; 92 7 108; 36 3 42; 100 1 104; 103 26 16; 103 1 104; 17 13 17; 99 1 102; 33 12 100; 65 31 29; 8 1 107; 37 39 28; 87 21 21; 11 6 51; 91
11 6; 105 0 104; 66 16 79; 94 8 46; 12 3 19; 101 1 103; 96 21 106; 98 29 118; 81 43 35; 99 7 37; 111 6 106; 98 0 99; 97 1 95; 97 0 98; 108 0 105; 54
15 46; 101 2 102; 81 26 14; 54 12 64; 68 38 18; 75 42 31; 105 4 60; 61 28 18; 51 27 78; 59 10 72; 76 21 120; 51 33 49; 111 0 112; 96 5 107; 97 23 42;
102 1 101; 83 17 108; 103 6 107; 108 0 108; 62 17 103; 74 34 122; 101 0 99; 107 1 109; 13 8 28; 110 0 111; 102 0 102; 106 0 106; 7 0 40; 106 0 123; 58
10 82; 93 8 48; 65 34 116; 111 10 13; 103 0 103; 75 26 120; 107 6 27; 83 3 90; 99 0 100; 98 20 106; 35 9 31; 76 35 78; 18 16 16; 93 2 57; 103 4 92; 88
9 96; 105 2 44; 100 0 101; 83 13 93; 104 1 96; 58 11 133; 121 18 56; 95 0 96; 70 20 82; 109 1 108; 43 4 23; 107 9 54; 101 0 102; 65 16 19; 30 18 118;
26 7 17; 109 1 108; 110 2 88; 99 2 95; 96 1 103; 43 14 17; 82 18 91; 101 15 106; 80 18 93; 99 17 117; 82 23 58; 110 0 110; 124 9 98; 129 4 38; 104 0
104; 2 1 4; 10 8 92; 99 5 87; 109 0 56; 45 29 20; 44 15 29; 106 0 106; 24 1 143; 104 0 104; 98 8 104; 51 25 92; 111 4 32; 109 0 110; 89 10 111; 109 0
110; 93 11 95; 92 10 105; 21 8 22; 102 0 103; 97 12 109; 103 0 80; 45 5 12; 22 3 5; 31 4 84; 38 9 32; 46 28 104; 95 13 7; 82 30 45; 42 8 26; 105 6 46;
101 32 36; 35 6 30; 54 17 107; 80 23 23; 81 22 108; 58 49 19; 94 15 34; 92 13 85; 14 8 5; 101 0 58; 27 20 6; 100 0 100; 80 18 91; 117 1 10; 106 0 107;
61 26 28; 91 24 57; 103 1 90; 103 1 100; 56 41 46; 100 13 108; 51 8 38; 39 7 14; 7 4 40; 101 12 106; 27 5 58; 99 14 103; 102 1 100; 101 0 101; 91 25
106; 43 21 8; 89 7 95; 24 5 19; 96 2 102; 56 18 34; 71 30 13; 109 0 108; 101 0 102; 107 0 105; 65 23 100; 104 0 98; 104 1 95; 28 13 34; 115 13 35; 104
5 101; 1 1 1; 13 2 24; 51 30 46; 53 36 138; 95 1 89; 34 7 29; 97 1 99; 47 35 3; 98 0 100; 108 0 95; 62 12 106; 75 22 86; 100 0 100; 18 2 33; 98 0 99;
109 0 109; 104 1 105; 98 6 107; 23 28 98; 104 6 110; 105 1 80; 81 24 34; 112 2 107; 16 10 20; 104 3 104; 42 13 101; 46 4 99; 16 6 3; 97 16 108; 83 4
58; 64 28 46; 20 11 48; 105 1 106; 96 1 44; 104 1 61; 103 1 10; 109 8 117; 97 12 95; 74 29 41; 102 0 101; 100 0 100; 11 5 20; 71 37 29; 28 29 7; 89 18
71; 101 1 98; 11 1 9; 100 0 68; 24 11 17; 114 2 108; 39 32 128; 100 20 114; 53 16 82; 102 3 107; 91 11 72; 107 4 89; 2 1 0; 157 3 115; 106 1 41; 98 1
102; 31 26 39; 85 8 56; 111 3 105; 78 25 12; 108 1 109; 102 0 102; 21 14 2; 53 18 52; 106 1 108; 114 8 124; 59 3 41; 87 22 20; 91 30 83; 72 27 34; 107
1 66; 68 28 18; 75 22 58; 35 37 0; 68 25 59; 99 1 101; 45 26 19; 49 12 39; 43 35 108; 109 0 108; 108 1 103; 61 16 105; 101 0 100; 98 1 100; 97 23 98;
107 0 105; 20 11 8; 28 5 46; 63 13 35; 95 5 99; 102 0 101; 47 14 123; 97 21 11; 123 12 118; 117 17 8; 100 6 88; 108 5 25; 14 1 16; 99 0 100; 84 20
120; 99 0 100; 81 16 26; 60 22 106; 102 1 100; 97 4 103; 86 23 82; 41 5 67; 114 4 116; 108 2 108; 28 4 50; 66 6 93; 39 11 73; 5 2 131; 85 5 89; 11 3
14; 80 32 12; 11 4 24; 20 6 18; 102 1 103; 52 27 15; 15 14 95; 16 1 18; 56 14 94; 34 22 25; 14 1 10; 22 16 58; 36 15 24; 95 5 97; 53 31 19; 103 1 98;
64 39 7; 52 21 101; 38 7 31; 106 0 104; 78 32 116; 94 1 83; 87 27 88; 100 0 100; 93 14 26; 99 0 100; 88 19 4; 87 21 65; 81 12 29; 46 36 30; 99 1 95;
98 0 100; 90 16 57; 1 1 0; 95 8 99; 108 0 107; 98 0 99; 109 0 110; 67 14 26; 56 40 106; 33 10 51; 6 2 11; 32 10 21; 90 11 98; 54 40 46; 44 27 119; 104
1 105; 31 7 26; 98 8 109; 102 3 104; 57 34 127; 47 14 24; 110 21 15; 97 17 10; 98 0 99; 101 0 100; 102 15 117; 76 10 38; 103 1 102; 108 1 106; 104 2
16; 27 10 12; 40 6 11; 96 21 98; 44 20 18; 46 2 51; 25 24 97; 28 6 43; 65 32 67; 35 21 103; 108 0 107; 97 1 103; 19 19 4; 78 30 16; 103 1 109; 95 6
98; 107 9 75; 116 10 95; 63 26 104; 86 19 75; 101 0 101; 86 15 125; 107 0 106; 93 2 99; 85 26 105; 31 26 83; 53 2 21; 106 11 28; 90 18 97; 12 5 7; 32
25 70; 73 22 74; 105 0 104; 102 4 44; 57 31 13; 101 1 84; 109 0 112; 102 3 98; 18 7 27; 99 12 32; 106 24 114; 97 8 109; 39 23 19; 78 23 49; 68 41 24;
104 3 103; 109 0 109; 95 1 101; 46 8 32; 108 0 104; 70 30 77; 87 21 21; 108 0 108; 82 14 104; 110 0 69; 44 6 26; 99 0 99; 96 20 106; 21 7 10; 73 29
52; 96 23 34; 81 29 121; 105 24 91; 108 0 107; 80 14 110; 108 3 107; 28 8 28; 29 16 112; 105 1 108; 106 1 100; 100 1 102; 73 30 61; 67 20 64; 5 5 24;
108 1 106; 103 3 109; 110 2 113; 23 4 4; 36 16 6; 108 1 109; 105 17 128; 103 1 103; 66 26 27; 37 29 14; 108 12 65; 44 31 50; 82 20 107; 105 4 92; 55
31 133; 96 1 97; 100 1 102; 94 3 100; 106 1 107; 112 2 54; 72 30 29; 111 1 111; 105 2 103; 74 9 66; 103 1 107; 110 2 94; 28 14 2; 39 3 28; 94 17 101;
54 35 107; 8 2 0; 103 6 87; 82 31 44; 103 2 98; 55 20 47; 31 7 93; 97 4 109; 106 22 37; 66 34 37; 79 13 62; 24 2 30; 101 1 109; 100 2 106; 62 13 102;
107 18 91; 100 0 101; 83 21 106; 99 21 115; 77 27 28; 100 0 101; 54 26 112; 102 0 103; 40 31 98; 32 13 41; 42 19 9; 16 4 126; 42 11 38; 100 1 101; 109
0 107; 101 9 113; 57 4 92; 110 0 102; 69 26 83; 43 8 30; 49 4 146; 101 0 101; 97 2 103; 100 3 100; 8 3 3; 23 12 27; 41 12 54; 96 23 117; 107 1 108; 75
28 34; 23 9 26; 58 14 104; 30 8 16; 99 7 105; 17 9 9; 98 10 92; 91 17 76; 101 22 89; 36 24 38; 86 20 103; 96 29 39; 120 20 16; 56 19 48; 107 0 108;
100 3 103; 40 10 84; 44 12 76; 71 47 15; 91 1 95; 95 1 101; 69 28 103; 82 31 74; 102 9 107; 112 5 121; 48 19 83; 47 8 74; 17 9 31; 101 4 39; 122 9
109; 12 6 4; 48 9 40; 63 37 33; 84 23 30; 18 21 50; 48 35 31; 67 38 95; 85 16 66; 47 25 34; 53 36 23; 107 0 108; 44 29 12; 53 34 90; 65 31 7; 68 28
17; 110 0 110; 104 2 103; 103 0 104; 113 4 24; 92 8 105; 104 0 79
"""
rows = np.array([row.split() for row in HOURS.split(";")], float) / 100
N = 400  # the first 400 are from even weeks, to learn from; the other 200 are from odd weeks, to judge
x = np.c_[rows[:, 0], np.log(rows[:, 1] + 0.02)]
x = jnp.asarray((x - x[:N].mean(0)) / x[:N].std(0))
later = rows[:, 2]
mean, spread = later[:N].mean(), later[:N].std()
y = jnp.asarray((later - mean) / spread)
print(f"cloud in one hour (below 0.5): {(later < 0.5).mean():.0%}, sun (above 0.9): {(later > 0.9).mean():.0%}")
```
:::

(gp-between-idea)=
## The idea

**ELI5: asking eight friends.** You ask eight friends whether you need an umbrella. In the first game each friend loses points whenever they are wrong. After a while all of them say "maybe a little rain", every day, since this is never very wrong. In the second game the group only loses points if *nobody* saw it coming. Now some of them say sun and some of them say rain, and together they are a good forecast.

The friends are the ways through the stack. The first game is the usual bound, the second one is the log of the average.

:::{prf:algorithm} One step of training, with something between the layers
:label: gp-between-alg

**Input:** a batch of inputs and readings, two layers, a number of ways $S$.

1. Send each input through the first layer. You get a mean $\mu_1$ and a variance $v_1$.
2. Make $S$ hidden numbers $h_s = \mu_1 + \sqrt{v_1} \, \epsilon_s$. The $\epsilon_s$ are random, or the same few points for all inputs ([Step 1](#gp-between-step-1)).
3. Send each of them through the second layer, and compare with the reading.
4. Average the logs of the $S$ densities ([Step 2](#gp-between-step-2)), or take the log of their average ([Step 3](#gp-between-step-3)).
5. Subtract the KL divergences of the layers and take a step uphill.

**Output:** a forecast with $S$ bells.
:::

(gp-between-model)=
## The model

The stack is the one from [16.1](#gp-layers-model), with a linear part and a bent part in the first layer:

:::{prf:assumption} Two layers
:label: gp-between-a1
:enumerator: A1

$$
h = f_1(\vect{x}) = \vect{a}^\top \vect{x} + g(\vect{x}), \quad y = f_2(h) + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, \sigma^2)
$$ (gp-between-eq-stack)

$g$ and $f_2$ are GPs with inducing points, and $\vect{x}$ are the three numbers of the last hour.
:::

:::{prf:assumption} Each layer has its own posterior
:label: gp-between-a2
:enumerator: A2

$$
q(f_1, f_2) = q(f_1) \, q(f_2)
$$ (gp-between-eq-guide)

Both are Gaussian. For one input, the first layer gives $h \sim \mathcal{N}(\mu_1, v_1)$, and for one $h$ the second gives $f \sim \mathcal{N}(\mu_2(h), v_2(h))$. Where $\mu$ and $v$ come from is [Step 1 of 16.1](#gp-layers-step-1).
:::

:::{prf:assumption} The hours don't know each other
:label: gp-between-a3
:enumerator: A3

$$
p(\vect{y} \mid f_1, f_2) = \prod_{n=1}^{N} \mathcal{N}\big( y_n \mid f_2(f_1(\vect{x}_n)), \sigma^2 \big)
$$ (gp-between-eq-likelihood)

This isn't quite true, since two cases of the same day have the same weather. That's why we learn from the even weeks of the year and judge on the odd ones. The weeks change at night.
:::

(gp-between-step-1)=
### Step 1: A handful of ways

Uses [A1](#gp-between-a1) and [A2](#gp-between-a2).

What comes out of the stack for one input is an average over the hidden number:

$$
q(y) = \int \mathcal{N}\big( y \mid \mu_2(h), \, v_2(h) + \sigma^2 \big) \, \mathcal{N}(h \mid \mu_1, v_1) \, \mathrm{d}h
$$ (gp-between-eq-integral)

This has no formula, because $\mu_2$ is a curve. So we take $S$ values of $h$ and add up the bells:

$$
q(y) \approx \sum_{s=1}^{S} w_s \, \mathcal{N}\big( y \mid \mu_{s}, \, v_{s} + \sigma^2 \big), \qquad h_s = \mu_1 + \sqrt{v_1} \, \epsilon_s
$$ (gp-between-eq-ways)

where $\mu_s$ and $v_s$ are the mean and the variance of the second layer at $h_s$. We have three choices for $\epsilon_s$ and $w_s$:

- **Random draws.** $\epsilon_s \sim \mathcal{N}(0, 1)$ and $w_s = 1 / S$, new ones for each input and each step [@salimbeni2017].
- **Quadrature.** The points and weights of Gauss–Hermite. For a single hidden number, eight of them are nearly exact. For $W$ hidden numbers you need $8^W$.
- **Learned sigma points.** $S$ points and weights that belong to the model, are the same for all inputs, and are learned together with everything else [@jankowiak2020]. Their number doesn't have to grow with $W$.

::::{figure}
:label: fig-gp-between-through

:::{anywidget} figures/between.mjs
:css: figures/start.css

{
  "figure": "through",
  "alt": "Left, the second layer of a stack for Boulder: the clearness against the hidden number. It rises from zero at minus two to one at one, with a band that is wide in the middle and narrow at both ends. A bell at the bottom shows the hidden number with its error bar, and eight green lines go from it up to the curve and to the right. Right, the sum of eight bells, with a sharp peak near one and a low hump near 0.2"
}
:::

One forecast in Boulder, at 10:53 on 14 July. Go from the random draws to the sigma points, and move the hidden number. The second layer is the one that was learned with sigma points.
::::

Look at the ends of the second layer. At $h = 1$ the band is very narrow: a clear sky that stays clear. In the middle it's wide: broken clouds, everything can happen. So the stack can say "either this or that" with different error bars for both. One layer can't.

(gp-between-step-2)=
### Step 2: The average of the logs

Uses [A2](#gp-between-a2) and [A3](#gp-between-a3).

The usual bound of the evidence averages the **logarithm** of the density of a reading, over everything that we don't know:

$$
\mathcal{L}_{\text{logs}} = \sum_{n=1}^{N} \sum_{s=1}^{S} w_s \, \mathbb{E}_{f \mid h_{ns}} \big[ \log \mathcal{N}(y_n \mid f, \sigma^2) \big] - \mathrm{KL}_1 - \mathrm{KL}_2
$$ (gp-between-eq-logs)

$\mathrm{KL}_l$ is the KL divergence between the posterior and the prior of layer $l$. What does the first part want? The logarithm of a Gaussian is a square, and an average of squares splits up. Let $\bar{\mu}_n = \sum_s w_s \mu_{ns}$ be the average of all ways. Then **exactly**

$$
\sum_{s} w_s \, \mathbb{E} \big[ \log \mathcal{N}(y_n \mid f, \sigma^2) \big] = \log \mathcal{N}(y_n \mid \bar{\mu}_n, \sigma^2) - \frac{1}{2 \sigma^2} \Big[ \underbrace{\sum_s w_s (\mu_{ns} - \bar{\mu}_n)^2}_{\text{how much the ways differ}} + \underbrace{\sum_s w_s v_{ns}}_{\text{their error bars}} \Big]
$$ (gp-between-eq-split)

:::{prf:proof}
$\mathbb{E}[(y - f)^2]$ is the square of the average miss plus the variance of $f$, and the variance of $f$ over all ways is the variance of the means plus the mean of the variances. Put this into $-\tfrac{1}{2 \sigma^2} \mathbb{E}[(y - f)^2] - \tfrac{1}{2} \log 2 \pi \sigma^2$.
:::

Read it slowly, because everything on this page follows from it. **There is one bell, at the average of all ways, with the noise $\sigma$ as its width. Everything that makes the ways different is a penalty, and it never earns anything.** The only force that keeps the ways apart is the KL divergence. With 2,700 readings, it's weak.

You can try this with the 200 hours that were most like the one above. An hour with broken clouds, and then?

::::{figure}
:label: fig-gp-between-logs

:::{anywidget} figures/between.mjs
:css: figures/start.css

{
  "figure": "logs",
  "alt": "A histogram of the clearness after 200 similar hours, with a high peak near one and a low flat part between 0 and 0.8. Two bells are drawn over it, one for each way. The best setting for the average of the logs has a distance of zero, so one wide bell. The best setting for the log of the average has two bells, 0.68 apart"
}
:::

Two ways through the stack. Try to find the best setting for each of the two numbers by hand, then press the buttons.
::::

The average of the logs is highest when the distance is **zero**. That's no accident of these data. Equation {eq}`gp-between-eq-split` says that it must be so, for any data. The bell is where the readings are on average, at a clearness of 0.75, which is not a clearness that you often see.

:::{dropdown} Code: a stack, and three ways to train it

The first two objectives use eight random draws, the third one eight learned points. Takes about a minute.

```python
def layer(p):
    prior = px.SparseGPPrior(kl.Matern(jnp.exp(p["length"]), jnp.exp(p["size"]), nu=2.5), Z=p["points"], jitter=1e-5)
    return px.InducingLayer(prior, px.WhitenedGuide(p["mean"], p["scale"]), p.get("linear"))


def build(p):
    deep = px.DeepGP([layer(p["first"]), layer(p["second"])])
    return deep, px.GaussianLikelihood(jnp.exp(p["noise"]) + (0.03 / spread) ** 2), px.SigmaPoints(p["sigma"], p["logits"])


start = dict(
    first=dict(points=x[:30], length=jnp.zeros(2), size=jnp.array(-2.3), mean=jnp.zeros((1, 30)), scale=0.01 * jnp.eye(30)[None], linear=jnp.array([[0.7], [-0.7]])),
    second=dict(points=jnp.linspace(-2.5, 2.5, 20)[:, None], length=jnp.zeros(1), size=jnp.array(0.0), mean=jnp.zeros((1, 20)), scale=jnp.eye(20)[None]),
    noise=jnp.array(-1.6),
    sigma=px.SigmaPoints.init(jax.random.key(1), 8, 1).points,
    logits=jnp.zeros(8),
)


def average_of_logs(p, key):
    deep, noise, _ = build(p)
    return px.deep_gp_elbo(deep, noise, x[:N], y[:N], key, num_samples=8)


def log_of_average(p, key):
    deep, noise, _ = build(p)
    return deep.log_predictive(x[:N], y[:N], jax.random.normal(key, (8, N, 1)), noise).sum() - deep.kl_divergence()


def sigma_points(p, key):
    deep, noise, sigma = build(p)
    return px.deep_sigma_point_objective(deep, sigma, noise, x[:N], y[:N])


adam = optax.adam(optax.cosine_decay_schedule(0.02, 1000, 0.05))


def learn(objective):
    @jax.jit
    def run(p, keys):
        def step(carry, key):
            slope = jax.grad(lambda p: -objective(p, key) / N)(carry[0])
            change, state = adam.update(slope, carry[1])
            return (optax.apply_updates(carry[0], change), state), None

        return jax.lax.scan(step, (p, adam.init(p)), keys)[0][0]

    return run(start, jax.random.split(jax.random.key(0), 1000))


learned = {f.__name__: learn(f) for f in (average_of_logs, log_of_average, sigma_points)}
```
:::

(gp-between-step-3)=
### Step 3: The log of the average

Uses [A3](#gp-between-a3).

Now we do it the other way around. First the average, then the logarithm:

$$
\mathcal{L}_{\text{average}} = \sum_{n=1}^{N} \log \sum_{s=1}^{S} w_s \, \mathcal{N}\big( y_n \mid \mu_{ns}, \, v_{ns} + \sigma^2 \big) - \mathrm{KL}_1 - \mathrm{KL}_2
$$ (gp-between-eq-average)

This is the log score of the forecast itself, the same number with which we judge it later. A logarithm of an average is never below the average of the logarithms, so $\mathcal{L}_{\text{average}} \geq \mathcal{L}_{\text{logs}}$. More important is what happens to the slopes:

$$
\nabla \log \sum_s w_s \, p_{ns} = \sum_s r_{ns} \nabla \log p_{ns}, \qquad r_{ns} = \frac{w_s \, p_{ns}}{\sum_{t} w_{t} \, p_{nt}}
$$ (gp-between-eq-share)

$p_{ns}$ is the density of reading $n$ on way $s$ (here for fixed weights $w_s$). With the average of the logs, each reading pulls at each way with the same strength $w_s$. Now it pulls with the share $r_{ns}$, and that's large only for a way that was already close. A sunny reading doesn't bother the cloudy ways any more. If you know mixtures of Gaussians, these are the same responsibilities.

:::{dropdown} Code: what the ways do in the three cases

```python
def forecast(name):
    """Means, variances and shares of the ways through the stack, for the 200 hours to judge."""
    deep, noise, sigma = build(learned[name])
    if name == "sigma_points":
        ways, share = sigma.points[:, None], np.asarray(sigma.log_weights)
    else:
        ways, share = jax.random.normal(jax.random.key(2), (32, 200, 1)), np.full(32, -np.log(32))
    m, v = deep.propagate(x[N:], ways)
    return mean + spread * np.asarray(m[..., 0]), spread**2 * np.asarray(v[..., 0] + noise.noise_var), share


for name in learned:
    m, v, share = forecast(name)
    score = logsumexp(share[:, None] - 0.5 * ((later[N:] - m) ** 2 / v + np.log(2 * np.pi * v)), 0).mean()
    print(f"{name}: log score {score:.2f}, spread between the ways {np.sqrt(np.exp(share) @ (m - np.exp(share) @ m) ** 2).mean():.2f}, spread of one way {np.sqrt(v).mean():.2f}")
```

The first stack has all eight ways at nearly the same place, and one wide bell for each. The other two have narrower bells that are far apart. On these 200 hours the draws are clearly better than the sigma points: with only 400 hours to learn from, the points fit too closely.
:::

So why doesn't everybody do this? Because we've paid with something. The usual bound is a bound of the evidence, and what comes out of it is an approximate posterior: it says what we don't know about $f$. The new objective is *not* a bound of the evidence of this model. $v_1$ and $v_2$ go into the forecast of each single reading, and so the training uses them as **noise**. The error bar of the hidden number for our hour is 0.04 after the usual training and 0.86 with the log of the average. It didn't become less certain about the function. It has learned to throw a die for each hour. With ten years of data this error bar would still be there, while the other one would shrink.

@jankowiak2020 say this openly, and call the sigma point version a parametric model that is trained by maximum likelihood, with the KL divergence as a regulariser. It's a good way to see it: **not a better approximation of a deep GP, but another model.** Don't use its error bars to decide where to measure next.

(gp-between-step-4)=
### Step 4: Draws or sigma points?

Uses [A2](#gp-between-a2).

With the average of the logs, there is nothing to choose. The integral is an average of a smooth curve, and random draws are right on average for any $S$. Eight fixed points of Gauss–Hermite give the same scores as eight draws, up to 0.001.

With the log of the average there are two differences:

- **Draws are a bit too low.** For $S$ random draws the log of their average is on average below the log of the true average, and the gap closes as $S$ grows. So you train on a number that depends on $S$. In a forecast you can still take as many draws as you like. We take 32.
- **Sigma points can't miss.** Nothing is random, and the model that you train is the one that you use, with $S$ bells and no others. It's easier to train and the forecast is cheaper. But a fixed set of points is easier to fit to the training data than new random draws at each step.

::::{figure}
:label: fig-gp-between-ways

:::{anywidget} figures/between.mjs
:css: figures/start.css

{
  "figure": "ways",
  "alt": "Log score against 2, 4, 8 and 16 ways. With random draws it goes from 0.25 with two ways to 0.37, 0.44 and 0.46. With sigma points it is between 0.38 and 0.45 for all four numbers. The usual bound is at 0.07"
}
:::

The average of four stations against the number of ways in training. The dashed line is the usual bound.
::::

Here the learned points show what they can do. **Two sigma points (0.40) are as good as eight (0.39), and two random draws are not (0.25).** Two draws are often on the same side, so in training the stack can't count on having one way for the sun and one for the clouds. From eight ways on the draws have caught up. If the hidden numbers are many or the second layer is expensive, this matters. Here it doesn't.

You can also give the KL divergence less weight, as @jankowiak2020 do. With 0.1 or 0.3 instead of 1 the scores are nearly the same, 0.40 and 0.41.

:::{dropdown} Code: where did the points go?

```python
sigma = build(learned["sigma_points"])[2]
order = np.argsort(np.asarray(sigma.points[:, 0]))
at, share = np.asarray(sigma.points[order, 0]), np.exp(np.asarray(sigma.log_weights)[order])
print("points: ", " ".join(f"{a:5.2f}" for a in at))
print("weights:", " ".join(f"{s:5.2f}" for s in share))
print(f"mean {share @ at:.2f} and variance {share @ at**2 - (share @ at) ** 2:.2f}; those of a standard normal are 0 and 1")
```

They started as eight points with mean 0 and variance 1. Two layers need far fewer: five of the eight have moved on top of others, and what's left are three places. For @jankowiak2020 this isn't a problem, since nothing says that the points have to be a good quadrature of a normal distribution.
:::

(gp-between-test)=
## Does it hold?

Four stations, about 2,700 cases each for training and as many for the scores, two random starts. We also need a simple rival. A forecaster without a computer would say: when did we last have an hour like this, and what came next? So we take the **100 most similar hours** of the training weeks, and put a narrow bell on what happened after each.

::::{figure}
:label: fig-gp-between-kinds

:::{anywidget} figures/between.mjs
:css: figures/start.css

{
  "figure": "kinds",
  "alt": "Log scores of eight models at four stations. The averages are 0.07 for one layer and for two layers with the usual bound, 0.15 for one layer with the densities, 0.44 for two layers with samples and densities, 0.39 with sigma points, 0.46 with sigma points and random waves, and 0.42 for the 100 most similar hours"
}
:::

Every dot is a station, every bar the average. All numbers come from the report.
::::

| | Averages | Log score | CRPS | 90 % ranges that hold |
|---|---|--:|--:|--:|
| one layer | logs | 0.07 | 0.128 | 89 % |
| two layers, 8 fixed points | logs | 0.07 | 0.128 | 89 % |
| two layers, 8 draws | logs | 0.07 | 0.128 | 89 % |
| one layer | densities | 0.15 | 0.122 | 91 % |
| **two layers, 8 draws** | densities | **0.44** | 0.120 | 91 % |
| **two layers, 8 sigma points** | densities | **0.39** | 0.119 | 89 % |
| the same with random waves | densities | 0.46 | 0.119 | 90 % |
| the 100 most similar hours | | 0.42 | 0.118 | 92 % |

The CRPS is a distance between the whole forecast and what happened, in units of the clearness ([17.2](#gp-scores)) [@gneiting2007strictly]. Less is better.

- **With the usual bound, the second layer does nothing.** 0.07 with it and 0.07 without it. In [16.1](#gp-layers-test) the same bound gave two layers a large advantage. The difference is what is hard about the data. There it was the *mean*, a step at a known place, and the ways could all agree on it. Here the mean is simple, and the spread is hard.
- **The log of the average is worth 0.37 nats an hour.** This holds at all four stations, from 0.15 in Hilo to 0.51 in Santa Barbara, where most of the year is clear and a sharp peak pays off.
- **Draws or points: it depends on the station more than on the method.** At three stations they are within 0.08 of each other. In Titusville the sigma points get 0.06 and the draws 0.31. They fit the training weeks better there and the others worse.
- **The best guess doesn't get better.** The mean of every model is wrong by 0.17 on average, and the CRPS falls by 7 % only. You gain a better idea of the risk, not a better number.
- **The 100 most similar hours are hard to beat.** They have the best CRPS, and their log score is 0.02 below that of the draws. With three inputs and 2,700 cases there's always a similar hour. This won't last with ten inputs, but start here.

### Look at the ranks, not at the ranges

The 90 % ranges hold in 89 % of the cases for the usual bound. Sounds perfect, but the forecast is clearly wrong. Here is a better check. For each reading, take the share of the forecast that lies below it. If the forecasts are right, these numbers are spread evenly between 0 and 1.

::::{figure}
:label: fig-gp-between-ranks

:::{anywidget} figures/between.mjs
:css: figures/start.css

{
  "figure": "ranks",
  "alt": "A histogram of the share of the forecast below the reading. For the usual bound it is not flat: a hump between 0.45 and 0.7 of up to 1.9, and about 0.8 on both sides. For the log of the average and for the similar hours it is much closer to one everywhere"
}
:::

All four stations. The dashed line is what a perfect forecast would give.
::::

The hump of the usual bound is the clear sky. On a sunny day the reading is nearly always close to the middle of a bell that is much too wide. On other days the bell is too narrow, and in the 90 % both mistakes cancel.

(gp-between-cost)=
## What it costs

For $N$ readings in a batch, $M$ inducing points in a layer and $S$ ways:

| What | Work | Here |
|---|---|--:|
| first layer | $\mathcal{O}(N M^2 + M^3)$, once for all ways | |
| second layer | $\mathcal{O}(S N M^2 + M^3)$ | |
| training, 1,500 steps of 400 cases | the sum of both | 20 to 45 s on one core |
| a forecast with draws | 32 ways | |
| a forecast with sigma points | 8 ways | a quarter of it |
| the similar hours | sort the cases once | nothing |

(gp-between-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#gp-between-a1), a normal noise | two things can happen | one wide bell, a hump in the ranks | the log of the average, [Step 3](#gp-between-step-3) |
| [A2](#gp-between-a2) as a posterior | you train with the log of the average | error bars that don't shrink with more data | read them as noise, or go back to the usual bound |
| [A3](#gp-between-a3) | cases of the same day in both halves | scores that are too good to be true | cut the year in weeks |
| enough data for free points | few readings and learned sigma points | the training objective goes up, the score of new hours goes down | random draws, or a least value for the noise |

About the last one: in a first try, without a least noise of 0.03, a few bells became extremely narrow. A sharp bell on the clear hours earns a lot in the training weeks and loses more in the others.

(gp-between-which)=
## Which one to use

| Your problem | Take |
|---|---|
| you want to know the function, or where to measure next | the usual bound, `deep_gp_elbo` |
| you want a good forecast of single readings, and they have two peaks or changing noise | the log of the average, `DeepGP.log_predictive` with draws |
| the same, and forecasts have to be fast | sigma points, `deep_sigma_point_objective`, and check them on data that you left out |
| a handful of inputs and thousands of cases | the most similar cases first |

If you remember one thing: **the usual bound can't learn a forecast with two peaks from Gaussian noise, no matter how many layers you stack.** What you average decides more than how.

(gp-between-chapter)=
## The chapter on one page

| | [16.1 The layers](#gp-layers) | 16.2 Between the layers |
|---|---|---|
| Question | what is a layer made of? | what goes from one to the next? |
| Example | the edge of the sea ice | sunshine in an hour |
| What is hard about it | the mean has a step | the noise has two peaks |
| Choices | inducing points or random waves | draws or fixed points, logs or densities |
| Two layers against one | 1.23 against 0.86 nats | 0.07 against 0.07, and 0.44 with the densities |
| The simple rival | one layer in an S-curve, 1.44 | the 100 most similar hours, 0.42 |
| What to remember | a layer has to tell the next one what it doesn't know | the usual bound wants all ways to agree |

Both times a simple rival was better or very close. A deep GP is for when you can't write that rival down. How to find out whether a model is good enough, with one layer or two, is the topic of [chapter 17](#gp-ch17).

(gp-between-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $\vect{x}$ | the last hour: clearness now, its mean, the log of its spread (all scaled) | $\mathbb{R}^{3}$ | — |
| $y$, $\varepsilon$ | clearness one hour later (scaled), and its noise | $\mathbb{R}$ | — |
| $h$, $h_s$ | hidden number, and its value on way $s$ | $\mathbb{R}$ | — |
| $f_1$, $f_2$ | the two layers | $\mathbb{R}$ | — |
| $\vect{a}$, $g$ | the linear part and the bent part of $f_1$ | $\mathbb{R}^{3}$, $\mathbb{R}$ | — |
| $\mu_1$, $v_1$ | mean and variance of the hidden number | $\mathbb{R}$ | — |
| $\mu_s$, $v_s$ | mean and variance of the second layer on way $s$ | $\mathbb{R}$ | — |
| $\bar{\mu}$ | average of all ways | $\mathbb{R}$ | — |
| $\epsilon_s$, $w_s$ | point and weight of way $s$ | $\mathbb{R}$, $[0, 1]$ | — |
| $p_{ns}$, $r_{ns}$ | density of reading $n$ on way $s$, and the share of this way | $\mathbb{R}_{>0}$, $[0, 1]$ | — |
| $\mathrm{KL}_l$ | KL divergence of layer $l$ from its prior | $\mathbb{R}_{\geq 0}$ | nats |
| $\sigma$ | noise of a reading | $\mathbb{R}_{>0}$ | — |
| $N$, $M$, $S$, $W$ | readings, inducing points, ways, hidden numbers | 2,700, 40 and 20, 8, 1 | — |
:::

The data, the fits, the checks and the drawing code are in GeoBench, in [`reports/gp-next-hour/`](https://github.com/jejjohnson/geobench/tree/main/reports/gp-next-hour).
