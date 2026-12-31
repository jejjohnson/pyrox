---
title: "22.3 · ETAS: when and where the next quakes come"
subtitle: "Extremes and events · space-time events"
short_title: "22.3 ETAS"
description: "Every quake sets off others, a large one more of them and further away. That's ETAS, the model behind many aftershock forecasts. We build it in five steps for the quakes of Central Italy, see what each step is worth on ten hidden months, and forecast the next seven days on a map."
label: "xev-etas"
date: "2026-12-31"
keywords: ["ETAS", "space-time Hawkes process", "aftershocks", "Omori-Utsu", "Gutenberg-Richter", "productivity", "earthquake forecasting", "Central Italy", "Norcia", "pyrox-xtreme"]
abbreviations:
  ETAS: epidemic-type aftershock sequence
---

+++ {"part": "abstract"}

[Chapter 16](#xev-ch16) said when the next quake comes. If you live there, you also want to know where. **ETAS** gives every quake a number of children that depends on its magnitude, a law for when they come, and a cloud for where. On ten hidden months of Central Italy it gains a factor of about 160 in likelihood for each quake, over a rate that's the same everywhere and always. Half of that gain is the *where*. But it needs the updates: each new quake moves the forecast. **If you have to say on Monday what the whole week brings, you know much less, and the strong quakes still come without a warning.**

+++

(xev-etas-problem)=
## The problem

It's 30 October 2016, noon, in the mountains of Central Italy. This morning at 7:40 a quake of magnitude 6.5 destroyed the basilica of Norcia. The mayor of Visso, 15 km to the north, calls you. How many quakes are still to come this week? Will one of them be strong? And is it better to sleep in Camerino?

The Hawkes process of [16.1](#xev-hawkes) can answer the first question. It has no map, so it can't answer the third. It also thinks that all quakes are alike, and then a 6.5 brings as many others as a 3.0. **We need a rate that knows the place, the time and the size of every quake so far.**

It's a problem like the spreading of an oil slick or a plume. You know the sources, their strength and when they started. You want the concentration at each place and time. Only that here every new drop is a source too.

### Running example: a year in Central Italy

It's the catalogue of [chapter 16](#xev-hawkes), now with places: the quakes of magnitude 3 or more from 15 August 2016 to 15 August 2017, in a window of 75 by 110 km. That's 1,019 of the 1,038 quakes. The other 19 lie outside.

::::{figure}
:label: fig-xev-etas-quakes

:::{anywidget} figures/etas.mjs
:css: figures/start.css

{
  "figure": "quakes",
  "alt": "A map of the window with the towns of Camerino, Visso, Norcia and Amatrice from north to south. At the end of August a band of quakes runs from Amatrice to the northwest. At the end of October a new band starts at Visso and grows south past Norcia. In January many quakes come southeast of Amatrice"
}
:::

Move the slider through the year. Large dots are large quakes.
::::

You see three things. The quakes come in bursts. They stay close to one another. And they lie on a long band from northwest to southeast, which is where the Apennines are being pulled apart.

One number in the catalogue I change, as in [18.1](#xev-rescaling): Norcia gets the magnitude 6.5 of [@chiaraluce2017] instead of 6.1. [Below](#xev-etas-norcia) you see what that does.

(xev-etas-idea)=
## The idea

**ELI5: rumours.** Somebody tells a story, and a few friends tell it on. Most of them do it the same evening, some a week later. Most of them live around the corner, one lives in the next town. And if a famous person tells it, a lot more people repeat it, further away. You never know who starts a rumour. But once you've heard it in three houses of the same street, you know where you'll hear it next.

ETAS is the Hawkes process with these three things added. Its name says it: *epidemic-type aftershock sequence* [@ogata1998].

:::{prf:algorithm} From a list of quakes to a map of the next days
:label: xev-etas-alg

**Input:** the time, the place and the magnitude of each quake.

1. Give each quake a number of children by its magnitude ([Step 1](#xev-etas-step-1)).
2. Choose when they come ([Step 2](#xev-etas-step-2)), and where ([Step 3](#xev-etas-step-3)).
3. Add up all quakes so far, and find the numbers that make the record most likely ([Step 4](#xev-etas-step-4)).
4. Draw the future many times, with magnitudes, and count ([Step 5](#xev-etas-step-5)).

**Output:** a rate for each place and moment, and the chance of a strong quake near you.
:::

(xev-etas-model)=
## The model

(xev-etas-step-1)=
### Step 1: How many children?

A quake of magnitude $M$ gets this many children on average, if you wait forever:

$$
n(M) = n_3\, e^{\alpha (M - 3)}
$$ (xev-etas-eq-children)

The 3 is our smallest magnitude, $M_c$. Smaller ones aren't in the record. Our fit says $n_3 = 0.39$ and $\alpha = 1.8$, so each magnitude more has six times as many children. Within a year:

| Magnitude | Children |
|---|--:|
| 3 | 0.3 (0.3 to 0.3) |
| 4 | 1.8 (1.7 to 1.9) |
| 5 | 11 (10 to 11) |
| 6 | 63 (54 to 72) |
| 6.5 | 155 (127 to 182) |

The ranges are 90 %. They only cover aftershocks of magnitude 3 or more. A quake of magnitude 3 mostly has none, and that's why it looks as if nothing happened after it.

(xev-etas-step-2)=
### Step 2: When do they come?

This is Omori's law with the exponent of Utsu, from [16.2](#xev-kernels). The delay $u$ of a child has the density

$$
g(u) = \frac{\theta}{c} \left(1 + \frac{u}{c}\right)^{-1-\theta}
$$ (xev-etas-eq-when)

with $c$ = 11 minutes and $\theta = 0.14$. That's a very long memory. In the first day half of all the children come that a quake will ever have in the model, and after a year still a quarter is missing.

(xev-etas-step-3)=
### Step 3: Where do they come?

They come in a cloud around their parent. The simplest cloud is a normal law, and that's what `SpatioTemporalHawkes` in `pyrox-xtreme` uses. But the crust doesn't forget a distance that fast. So we take a power law in space too:

$$
\begin{aligned}
h(\mathbf{r} \mid M) &= \frac{\rho}{\pi D^2} \left(1 + \frac{|\mathbf{r}|^2}{D^2}\right)^{-1-\rho} \\
D(M) &= d\, e^{\gamma (M - 3) / 2}
\end{aligned}
$$ (xev-etas-eq-where)

$D$ is the size of the cloud. A large quake breaks a larger piece of the fault, so its children start further apart. Our fit gives $d$ = 430 m, $\rho = 0.63$ and $\gamma = 1.6$. So $D$ is 2 km at magnitude 5, and 7 km at 6.5. Half of the children of a 6.5 are then within 10 km, so the cloud is about 20 km wide. The rupture of such a quake is some 20 to 30 km long, so that fits.

::::{figure}
:label: fig-xev-etas-children

:::{anywidget} figures/etas.mjs
:css: figures/start.css

{
  "figure": "children",
  "alt": "A quake at the centre and its children as dots. For magnitude 5.5 there are about sixteen after a day, half of them within 4.5 km and a few much further away. For magnitude 3 there's mostly none, for 6.5 there are about a hundred over a wide area"
}
:::

One draw of the children of a quake. Try 3, 5 and 6.5, and let time pass.
::::

Press the button a few times at magnitude 5.5. Most of the time there's a child that's more than 20 km away. The normal law says that this never happens, and then it has to make the cloud wide for everybody.

(xev-etas-step-4)=
### Step 4: Add them up and fit

Now the rate at place $\mathbf{x}$ and time $t$ is a background plus the lifts of all quakes so far:

$$
\begin{aligned}
\lambda(t, \mathbf{x}) = {} & \mu + \sum_{t_k < t} n(M_k) \\
& \times g(t - t_k)\, h(\mathbf{x} - \mathbf{x}_k \mid M_k)
\end{aligned}
$$ (xev-etas-eq-rate)

Its unit is quakes per day and km². The log-likelihood is the one you know: the log of the rate at each quake, minus the quakes that the rate expects in the whole window $W$ and all the days.

$$
\log p = \sum_k \log \lambda(t_k, \mathbf{x}_k) - \int_0^\tau \!\! \int_W \lambda\, \mathrm{d}\mathbf{x}\, \mathrm{d}t
$$ (xev-etas-eq-loglik)

The integral looks bad but isn't. The time part of each child has a formula. So does the part of the cloud within a distance $r$. The window isn't a circle, so look from the quake in 180 directions, take the distance to the edge in each of them, and average. If you skip this and say that the whole cloud lies in the window, the model thinks that it has children that nobody could see. (For the normal cloud no directions are needed. In a rectangle its share is a product of two differences of error functions, one for each side, and `SpatioTemporalHawkes` does that for you.)

:::{prf:assumption} Every quake is a parent of the same kind
:label: xev-etas-a1
:enumerator: A1

Its magnitude and its place are all that matters. The cloud is round, and the laws are the same on every fault and at every depth.
:::

:::{prf:assumption} Nothing is missing
:label: xev-etas-a2
:enumerator: A2

All quakes of magnitude 3 or more are in the list, and all their parents too.
:::

Neither is true. The first quake of the record has no parent, since the list starts nine days before it. And [22.4](#xev-space-residuals) will show that round is wrong.

Here's what each step is worth. We fit five models to the first 62 days, with 201 quakes, and ask how likely the 818 quakes of the ten hidden months were. The numbers stay fixed, but the rate is updated after every quake:

::::{figure}
:label: fig-xev-etas-ladder

:::{anywidget} figures/etas.mjs
:css: figures/start.css

{
  "figure": "ladder",
  "alt": "Stacked bars of the gain in nats a quake. An exponential with a normal cloud gains 3.95, Omori's law 4.63, a cloud with a long tail 4.93, children by size 4.99 and a cloud that grows with the size 5.08. A bit more than half comes from when, the rest from where"
}
:::

Gains over a rate that's the same everywhere and always. They split into two parts: when, and where given when.
::::

| Model | When | Where | Behind the last one |
|---|--:|--:|--:|
| exponential, normal cloud | 2.05 | 1.90 | 1.0 to 1.6 |
| + Omori's law | 2.47 | 2.16 | 0.4 to 0.8 |
| + long tail in space | 2.46 | 2.46 | 0.13 to 0.24 |
| + children by size | 2.59 | 2.40 | 0.07 to 0.15 |
| **+ cloud by size = ETAS** | **2.65** | **2.43** | |

The numbers are nats a quake. The last column is a 90 % range that we get by drawing the weeks again. **The long tails are the big steps, in time and in space.** The magnitudes add less: 0.15 nats a quake for the two steps together (0.13 to 0.24). On the whole year, where Norcia is in the fit, they gain 160 nats.

A gain of 5.08 nats a quake is a factor of $e^{5.08} \approx 160$ in the likelihood, for each quake. Most of it is the rate at the quakes, which is about 130 times that of the flat map. The rest is the total: the flat map takes its rate from the first 62 days and expects 986 quakes in the hidden months, ETAS expects 794, and 818 came.

Is that a lot? A fair rival for the *where* is a map of all quakes so far, each with a cloud that never fades. It gets 1.81, and ETAS 2.43. **So the past map knows most of the places. ETAS knows which part of it is awake.**

:::{dropdown} Code: the simple one with pyrox-xtreme, on the whole year

```python
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain
from pyrox_xtreme.point_processes.operators import SpatioTemporalHawkes
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

# the catalogue of Tan and others (2021), 106 MB
source = "https://zenodo.org/api/records/4736089/files/Amatrice_CAT5.v20210504.csv/content"
table = pd.read_csv(source)
table = table[(table.split == 0) & (table.mw >= 3)]
when = pd.to_datetime(table[["year", "month", "day", "hour", "minute"]])
table["t"] = (when - pd.Timestamp("2016-08-15")).dt.total_seconds() / 86400 + table.second / 86400
table["x"] = (table.lon - 13.2) * 111.2 * np.cos(np.radians(42.75))  # km
table["y"] = (table.lat - 42.75) * 111.2
table = table.sort_values("t")

# of two quakes within 10 seconds, keep the first, with the larger magnitude
kept = []
for t, x, y, m in table[["t", "x", "y", "mw"]].to_numpy():
    if kept and t - kept[-1][0] <= 10 / 86400:
        kept[-1][3] = max(m, kept[-1][3])
    if not kept or t - kept[-1][0] > 10 / 86400:
        kept.append([t, x, y, m])
low, high = np.array([-40.0, -50.0]), np.array([35.0, 60.0])  # the window, 75 by 110 km
data = np.array([q for q in kept if (low <= q[1:3]).all() and (q[1:3] < high).all()])
t, s, m = data[:, 0], data[:, 1:3], data[:, 3] - 3
m[np.abs(t - 76.278).argmin()] = 3.5  # Norcia is a 6.5
box, days, real = RectangularDomain(jnp.array(low), jnp.array(high)), 366.0, jnp.ones(len(t), bool)


def process(q):
    background, children, delay, sigma = jnp.exp(q)
    per_km2 = background / box.volume()
    return SpatioTemporalHawkes(per_km2, children, 1 / delay, sigma, box, TemporalDomain(0.0, days))


def search(loss, start):
    f = jax.jit(jax.value_and_grad(loss))
    found = minimize(lambda q: [np.asarray(v) for v in f(q)], np.asarray(start), jac=True)
    return found.x, found.fun


q, loss = search(lambda q: -process(q).log_prob(s, t, real), np.log([1.0, 0.5, 0.1, 2.0]))
print(len(t), "quakes: background, children, delay [days], sigma [km]", np.exp(q).round(2), "loss", round(loss))
```
:::

:::{dropdown} Code: ETAS in one function

This goes on from the block above.

```python
gap = t[:, None] - t[None]  # rows: the quakes, columns: their possible parents
past = jnp.array(gap > 0)
gap = jnp.where(past, gap, 1.0)
apart = ((s[:, None] - s[None]) ** 2).sum(-1)

# the way to the edge of the window in 180 directions, for the part of a cloud that's inside
turn = np.arange(180) * 2 * np.pi / 180
ray = np.stack([np.cos(turn), np.sin(turn)], -1) + 1e-12
edge = np.maximum((low - s[:, None]) / ray, (high - s[:, None]) / ray).min(-1)


def etas(q):
    """The rate at each quake [1/day/km²], one column for each parent, and the quakes expected."""
    mu, n3, c, theta, d, rho = jnp.exp(q[:6])
    alpha, gamma = q[6:]
    children = n3 * jnp.exp(alpha * m)
    wide = d**2 * jnp.exp(gamma * m)
    omori = theta / c * (1 + gap / c) ** (-1 - theta)
    cloud = rho / (jnp.pi * wide) * (1 + apart / wide) ** (-1 - rho)
    inside = 1 - ((1 + edge**2 / wide[:, None]) ** -rho).mean(1)
    come = 1 - (1 + (days - t) / c) ** -theta
    background = mu / box.volume()
    return background, jnp.where(past, children * omori * cloud, 0), mu * days + (children * inside * come).sum()


def loss(q):
    background, parts, expected = etas(q)
    # the priors of the page: only the background and gamma need one
    prior = 0.5 * ((q[0] + 1.2) / 2) ** 2 + 0.5 * ((q[7] - 0.5) / 0.7) ** 2
    return prior + expected - jnp.log(background + parts.sum(1)).sum()


q, value = search(loss, [-1.2, -0.7, -4.6, -1.6, 0.7, 0.0, 1.0, 0.5])
names = ["background a day", "children of a 3", "c [days]", "theta", "d [km]", "rho", "alpha", "gamma"]
print({k: round(float(v), 4) for k, v in zip(names, [*np.exp(q[:6]), *q[6:]])}, "loss", round(value))

background, parts, _ = etas(q)
rate = background + parts.sum(1)
large = m.argmax()
print("children of the largest quake in this year:", round(float((parts[:, large] / rate).sum())))
print("quakes that came by themselves:", round(float((background / rate).sum()), 1))
```

`pyrox-xtreme` has no power laws for its space-time Hawkes process yet, so we write the rate by hand. With 1,019 quakes it's a table of a million pairs, and that's fine. For 100,000 quakes you'd have to leave out far and old pairs.
:::

(xev-etas-step-5)=
### Step 5: Draw the future

For the days ahead you need the magnitudes of the quakes that haven't come yet. They follow the law of Gutenberg and Richter [@gutenberg1944]: one magnitude more is about ten times rarer.

$$
P(M \geq m) = 10^{-b (m - M_c)}
$$ (xev-etas-eq-sizes)

We find $b = 1.19$, so here it's 15 times rarer. That's the steepness of the small ones. It would give four quakes of magnitude 5 or more in this year, and there were nine.

Then it goes family by family: draw the children that the quakes so far still have to come, then the children of those, and so on. Do that 2,000 times. Count.

::::{figure}
:label: fig-xev-etas-week

:::{anywidget} figures/etas.mjs
:css: figures/start.css

{
  "figure": "week",
  "alt": "Maps of the quakes expected in cells of 5 by 5 km, for seven moments of the year. On 29 October the cells from Visso to Norcia are dark, and it fades towards Amatrice. The quakes that came lie on it, but there are many more of them than expected"
}
:::

Forecasts for seven days, each from a fit to the quakes before that hour. Look at the forecast first, then at what came.
::::

The mayor's answer, on 30 October at noon: 348 to 1,404 quakes, and a chance of 93 % that one of them has magnitude 5 or more. Within 10 km of Visso a magnitude 4 is nearly sure, and in Camerino the chance is 45 %. Then 189 came, none of them as strong as 5. So the forecast was far too high.

(xev-etas-test)=
## Does it hold?

### Who is whose child?

At each quake the rate is a sum, and the share of each part is the chance that this one is the parent, as in [16.1](#xev-hawkes) [@zhuang2002]. So you can draw the family of each strong quake:

::::{figure}
:label: fig-xev-etas-family

:::{anywidget} figures/etas.mjs
:css: figures/start.css

{
  "figure": "family",
  "alt": "For each of nine strong quakes a map with its likely children and parents. Norcia has 167 children in a wide cloud, many on the band from Visso to south of Norcia. Its likeliest parents are small quakes of the days before, close to it"
}
:::

The nine quakes of magnitude 5 or more. Dark blue dots are almost surely its children.
::::

**Only about 4 of the 1,019 quakes came by themselves.** The background is 1 to 12 quakes a year. For the rest there was something before, nearby. That sounds too good, and it partly is: with a memory this long, the background has nothing left to do.

Look at the parents of Norcia. The likeliest one is a quake of magnitude 4.1 from the afternoon before, with a chance of 31 %. The shock of 5.7 near Visso, four days earlier, isn't among the first three. A seismologist might say that Visso loaded the fault of Norcia. ETAS doesn't know about stress. It only knows near and recent.

How many children does an average quake have? Within a year it's 0.84 (0.79 to 0.90), if you average over the magnitudes of the law above. The power law of 16.3 had 0.86 to 0.92 without places. ETAS makes it a bit lower, and the range is twice as wide. The two overlap.

### Every week of the ten months

Now an honest forecast, without updates. Every seven days we fit again to all quakes so far, and forecast the count and the map of the next seven days:

::::{figure}
:label: fig-xev-etas-weeks

:::{anywidget} figures/etas.mjs
:css: figures/start.css

{
  "figure": "weeks",
  "alt": "The forecast range of the count of each week as a bar, and the count as a dot, on a log scale. The three weeks with new strong shocks lie far above their bars. The weeks after Norcia lie below theirs. In spring and summer all dots are inside"
}
:::

Touch a week.
::::

The 90 % range has the count in 35 of 43 weeks, so 81 %. That flatters it a bit: in half of the weeks the range starts at 0, so there it can only miss on one side. The misses tell you more than the number. Three weeks have far too many quakes: those of 23 October, 30 October and 15 January, when a new strong shock came. And after Norcia the forecasts are too high for several weeks. **A forecast can't know the shock that will start a new burst. And after it, it expects too much of a good thing.**

And the map? We take the ten cells, of 330, where the forecast expects the most. They catch 25 % of the quakes of the week. A map of all quakes so far catches 20 % with its ten best cells, and the map of the last week alone 24 %. **So for a week ahead, "where it shook last week" is nearly as good as ETAS.** The large gains above come from the updates. Half of the hidden quakes have a parent that's less than six hours old. For three in four the parent came after the week began, and on Monday nobody had seen that one.

### The chance of a strong one

This is the question that people ask. These are the forecasts at four moments, for the next seven days:

| Asked on | Magnitude 5 or more | What came |
|---|--:|---|
| 26 October, noon | 3 % | 5.2, 5.7, and 6.5 |
| 29 October, noon | 22 % | 6.5 |
| 30 October, noon | 93 % | none |
| 18 January, 0:00 | 3 % | four, from 5.1 to 5.3 |

Before Visso and before Campotosto the chance was 3 %. In a quiet week of June it's 2 %. So nobody could have warned with this. On 29 October it was 22 %, and that's a real warning: ten times the usual chance. Over all 43 weeks the forecasts expected 2.4 weeks with a magnitude 5, and there were 3. For magnitude 4 they expected 16 weeks, and only 9 came. So that chance is too high.

During the sequence, seismologists in Italy made forecasts of this kind every week, from three models together, two of them of the ETAS kind. The places and the total count held up. One week was far too low: the one in which Norcia came [@marzocchi2017].

### Too early to fit

One forecast I have to show you is the one of 24 August at noon, ten hours after Amatrice. We fit the model to the 76 quakes since then. It says: at least 780 quakes in the next seven days, with a middle of 7,800. One draw in six passes 20,000, and there we stop counting. 64 came.

What went wrong? In ten hours you've seen the burst, but not its end. The best fit gives a quake of magnitude 3 0.7 children, and the whole year says 0.4. With so many the future explodes. With the numbers of the whole year the forecast for the same hour is 63 to 714, and 64 is at its lower end. Those numbers weren't known then, but numbers from other sequences would have been. **In the first hours, don't fit. Borrow.** It's the same lesson as with the priors in [16.3](#xev-branching).

(xev-etas-norcia)=
### And Norcia's magnitude?

With 6.1 from the catalogue instead of 6.5, the year is 27 nats less likely, and the hidden months lose 0.05 nats a quake. The model then expects 729 quakes in them, with 6.5 it's 794, and 818 came. That's the same direction as in [18.1](#xev-rescaling), with a smaller gain. ETAS multiplies by six for each magnitude, so an error of 0.4 in one number doubles the children of the largest quake. **The magnitudes of the largest shocks are the most important numbers in your table. Check them by hand.**

(xev-etas-breaks)=
## When the assumptions break

| Assumption | Fails when | What you see | Then |
|---|---|---|---|
| [A1](#xev-etas-a1), round clouds | the fault is long | too many children along it | a long cloud, in [22.4](#xev-space-residuals) |
| [A1](#xev-etas-a1), one law for all | faults differ | one sequence too high, one too low | numbers for each sequence that share a prior |
| [A2](#xev-etas-a2), nothing missing | the hours after a large quake, when small ones drown in its waves | children that seem to come later than they do | leave out these hours, or a higher $M_c$ |
| [A2](#xev-etas-a2), all parents known | the record starts in the middle, or the window is small | orphans, and a background that's too high | read some months before you score |
| the magnitudes are right | the largest ones, often | see above | another catalogue |
| $\alpha < \beta$ | large quakes have so many children that the average has no limit | made years that run away | cut the law of the magnitudes at the top. Here $\alpha = 1.8$ and $\beta = b \ln 10 = 2.7$ |

(xev-etas-which)=
## Which one to use

| You have | Use |
|---|---|
| times only | a Hawkes process, [16.1](#xev-hawkes) and [16.2](#xev-kernels) |
| places, but no sizes: burglaries, cases of an infection | `SpatioTemporalHawkes`, and try a long tail |
| quakes with magnitudes | ETAS |
| the first hours of a sequence | ETAS with numbers from other sequences |
| one map for the coming week | ETAS, and compare it with last week's map |
| a map of the hazard for 50 years | not this. The faults and the old quakes matter there, not the last month |

If you remember one thing: **ETAS is a very good memory. It knows where it's shaking and how that fades. It doesn't know what comes next that is new.**

(xev-etas-words)=
## Words and symbols

:::{dropdown} Symbols

| Symbol | Meaning | Shape | Unit |
|:--|:--|:--|:--|
| $t_k$, $\mathbf{x}_k$, $M_k$ | the time, place and magnitude of quake $k$ | $\mathbb{R}$, $\mathbb{R}^2$, $\mathbb{R}$ | days, km, — |
| $\lambda(t, \mathbf{x})$ | the rate, given all quakes before $t$ | $\mathbb{R}_{>0}$ | 1/(day km²) |
| $\mu$ | the background | $\mathbb{R}_{>0}$ | 1/(day km²) |
| $n(M)$, $n_3$, $\alpha$ | children of a quake, of one with magnitude 3, and how that grows | $\mathbb{R}_{>0}$ | — |
| $g(u)$, $c$, $\theta$ | the density of the delay $u$ of a child, and its two numbers | $\mathbb{R}_{>0}$ | 1/day, days, — |
| $h(\mathbf{r} \mid M)$ | the density of the way $\mathbf{r}$ from the parent to the child | $\mathbb{R}_{>0}$ | 1/km² |
| $D(M)$, $d$, $\gamma$ | the size of the cloud, the one for magnitude 3, and how it grows | $\mathbb{R}_{>0}$ | km, km, — |
| $\rho$ | how fast the cloud thins out | $\mathbb{R}_{>0}$ | — |
| $M_c$, $b$, $\beta$ | the smallest magnitude, the slope of Gutenberg and Richter, and $b \ln 10$ | $\mathbb{R}$ | — |
| $W$, $\tau$ | the window and the length of the record | 75 × 110 km | km², 366 days |

The usual form of Omori's law is $K (c + u)^{-p}$, and there $p = 1 + \theta$. All numbers have wide normal priors, on their logarithms, and for $\alpha$ and $\gamma$ on the numbers themselves. Made magnitudes end at 7. The times in the figures and tables are UTC, one hour behind the clocks in Norcia on 30 October. A made child outside the window is lost, and so are its children, because the rate doesn't know about them either.
:::

The fits, the checks and the drawing code are in GeoBench, in [`reports/xev-italy-aftershocks/`](https://github.com/jejjohnson/geobench/tree/main/reports/xev-italy-aftershocks). The data is the catalogue of Tan and others ([Zenodo](https://zenodo.org/records/4736089), CC BY 4.0). ETAS with places is from [@ogata1998].
