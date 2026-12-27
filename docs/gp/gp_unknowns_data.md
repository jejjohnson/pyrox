---
title: "4 · The data: lost floats, uneven noise and gaps"
subtitle: "Gaussian processes · what else don't you know?"
short_title: "The data"
description: "Three things that a data file does not tell you: where a float really was, how noisy each reading is, and why some readings are missing. Then all the unknowns together, and what each one does to the map."
label: "gp-unknowns-data"
date: "2026-12-24"
keywords: ["Gaussian processes", "uncertain inputs", "heteroscedastic noise", "missing data", "elliptical slice sampling", "Argo", "pyrox"]
abbreviations:
  GPS: Global Positioning System
---

+++ {"part": "abstract"}

We open the last two columns of the file. A float under the ice has no position, so we give it a distribution of paths. The noise becomes a function of latitude. The readings that are missing near the surface are missing because the water was cold, and we use that. At the end we open everything at once and see which of the unknowns changed the map.

+++

So far the mean and the settings were unknown, and we took the data at face value. But three quarters of our profiles have a position that somebody filled in afterwards. In most cases it lies on a straight line between the last fix before the ice and the first one after it.

(gp-unknowns-step-8)=
### Step 8: Where could the float have been?

Replaces the places in the file.

Half of these profiles lie between two fixes that are more than 225 days apart. A float drifts a few kilometres per day here, so it had plenty of time to leave the straight line and come back. So the place is an {term}`uncertain input <Uncertain input>`, and we need a distribution over paths which goes through the known fixes and gets wider between them. We already have a tool for that: **the track of a float is a Gaussian process as well**, with time as its input.

:::{prf:assumption} A float drifts steadily and wanders around that
:label: gp-unknowns-a5
:enumerator: A5

Let's assume that the position of a float, east and north separately, is a steady drift plus a wander around it:

$$
k_x(t, t') = c^2 + w^2 t t' + r^2 \left( 1 + \frac{\sqrt{3} \vert t - t' \vert}{\tau} \right) \exp\left( -\frac{\sqrt{3} \vert t - t' \vert}{\tau} \right)
$$ (gp-unknowns-eq-track)

with $c = 1{,}000$ km for the unknown start, $w = 1.5$ km per day for the drift, a wander of $r = 47$ km that is remembered for $\tau = 41$ days, and fixes that are good to 2 km.
:::

:::{aside}
**A5 breaks** in a fast current. North of 60° S we find floats that went several hundred kilometres off the line. Under the ice the water is slower.
:::

The wander and its memory are not guesses. We took floats from all years while they were at the surface, hid a stretch of their fixes, and chose the $r$ and $\tau$ that predict the hidden ones best. The same test tells us if we can trust the error bars:

| Days without a fix | Stretches | Distance (median) | Error | Error bar | Inside one, two |
|--:|--:|--:|--:|--:|--:|
| 80 | 229 | 23 km | 34 km | 36 km | 81, 93 % |
| 160 | 66 | 39 km | 58 km | 50 km | 73, 89 % |
| 240 | 21 | 44 km | 51 km | 55 km | 79, 95 % |

The error and the error bar are for one direction, east or north. For a Gaussian we would expect 68 % inside one error bar and 95 % inside two. So most floats stay closer to the line than we claim and a few go much further, but the size of the error bar is about right. An earlier study of the same gyre did this experiment for straight lines, and found distances of up to 116 ± 148 km after eight months [@chamberlain2018]. So if anything, we are too optimistic. (Some floats here also listen to sound sources on moorings, which locates them under the ice [@klatt2007]. We do not use that.)

With the fixes $\vect{s}$ of one float, conditioning gives a mean path and a covariance for the days of its profiles. We write a possible set of places as

$$
\mat{X} = \mat{M} + \mat{L}_x \mat{Z}
$$

$$
Z_{nd} \sim \mathcal{N}(0, 1)
$$ (gp-unknowns-eq-places)

where $\mat{M} \in \mathbb{R}^{N \times 2}$ is the mean path, $\mat{L}_x \in \mathbb{R}^{N \times N}$ is the Cholesky factor of the covariance over the days (one block per float, and zeros for a profile with a fix), and $\mat{Z} \in \mathbb{R}^{N \times 2}$ is white noise. This is the same trick as {term}`whitening <Whitening>`: all we have to infer now are independent standard normals.

:::{dropdown} Code: the path of a lost float

```python
# today (kernellib)
# 1000² + 1.5² t t′ + 47² (1 + √3 τ/41) exp(−√3 τ/41): a steady drift and a wander
drift = kl.Sum(
    kl.Linear(variance=1.5**2, bias=1000.0**2),
    kl.Matern(nu=1.5, variance=47.0**2, lengthscale=41.0),
)


# user
# where a float was on some days, from its fixes: mean and Cholesky factor
# (T,), (F,), (F, 2) → (T, 2), (T, T)
def where_was_it(days, fix_days, fixes):
    t = (days - days.mean())[:, None]
    s = (fix_days - days.mean())[:, None]
    # C_ss + 2² I, a fix is good to 2 km
    known = drift(s, s) + 2.0**2 * jnp.eye(len(s))
    weights = jnp.linalg.solve(known, drift(s, t)).T
    mean = fixes.mean(0) + weights @ (fixes - fixes.mean(0))
    left = drift(t, t) - weights @ drift(s, t) + 2.0**2 * jnp.eye(len(t))
    return mean, jnp.linalg.cholesky(left)


# x = m + L z, z ~ 𝒩(0, I)
# (N, 2), (N, N)
track_mean, track_factor = np.array(file_places), np.zeros((len(y), len(y)))
for name, rows in now[~now["fix"]].groupby("float"):
    i, days = rows.index.to_numpy(), rows["day"].to_numpy()
    fixes = floats[(floats["float"] == name) & floats["fix"]]
    near = pd.concat(
        [
            fixes[fixes["day"] < days[0]].tail(4),
            fixes[fixes["day"].between(days[0], days[-1])],
            fixes[fixes["day"] > days[-1]].head(4),
        ]
    )
    track_mean[i], track_factor[np.ix_(i, i)] = where_was_it(
        jnp.asarray(days),
        jnp.asarray(near["day"].to_numpy()),
        jnp.asarray(near[["east", "north"]].to_numpy()),
    )
```
:::

(gp-unknowns-step-9)=
### Step 9: Let the sea and the floats talk to each other

Uses [A1](#gp-unknowns-a1) and [A5](#gp-unknowns-a5).

Now the places are random, and the readings depend on them through the kernel. If we know $\mat{X}$, everything is Gaussian and we integrate out the sea and the trend as before. $\mat{X}$ itself sits inside the kernel, so there is no closed form for it:

$$
p(\mat{Z}, \gvect{\theta} \mid \vect{y}) \propto \mathcal{N}(\vect{y}; \vect{0}, \mat{A}(\mat{M} + \mat{L}_x \mat{Z}, \gvect{\theta})) p(\mat{Z}) p(\gvect{\theta})
$$ (gp-unknowns-eq-lost)

That is a distribution over 540 coordinates and 3 settings, with narrow curved valleys: two neighbouring profiles that disagree have to move apart together. NUTS, which was fine for three numbers, got stuck here when we tried it. What we use instead is **elliptical slice sampling** [@murray2010elliptical], which was made for unknowns with a Gaussian prior:

:::{prf:algorithm} One step of elliptical slice sampling
:label: gp-unknowns-alg-slice

**Input:** the current white vector $\vect{u}$, and the log-likelihood $\log p(\vect{y} \mid \vect{u})$.

1. Draw another vector $\vect{v} \sim \mathcal{N}(\vect{0}, \mat{I})$ from the prior.
2. Draw a level just below the current log-likelihood: $\log p(\vect{y} \mid \vect{u}) + \log a$, where $a$ is uniform between 0 and 1.
3. Draw an angle $\varphi$ between 0 and $2\pi$, and propose $\vect{u} \cos \varphi + \vect{v} \sin \varphi$. This is again a draw from the prior.
4. If its log-likelihood is above the level, take it. If not, shrink the range of angles towards 0 (where we started) and go back to 3.

**Output:** a new vector, which has always moved. There is no step size to tune.
:::

We do this for one block at a time: the settings, and then the places of one float after the other, since a float can move without waiting for the others.

::::{figure}
:label: fig-gp-unknowns-lost

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "lost",
  "alt": "Sixty possible paths of one float under the ice as thin lines, over the map of temperature. With a button the paths are redrawn after the thermometer of the float was taken into account"
}
:::

Every thin line is a path that one float may have taken in the forty days, and the green circles are the places in the file. Switch to "And its thermometer" to also use the temperatures that it measured. Then look at another float.
::::

**Does the thermometer find the float?** Hardly. We took 19 floats that do have fixes, hid 240 days of them, and guessed where the floats had been. For the eight south of 60° S, the error was 102 km from the fixes alone and 101 km with the temperature. There are two reasons for this. A temperature is one number and a place has two, so a whole line of places on the map fits it equally well. And the map around a lost float was mostly drawn by other lost floats. A quantity that we already have a good map of does more, such as the depth of the sea floor for floats that rest on it [@wallace2020].

The other direction is the one that matters. Once the places may move, the sea does not have to explain every small disagreement between two neighbours. With the places from the file and the settings open, the patches are about 230 km wide. With unknown places, they are about 460 km wide, which is twice as much. In the eyes of this model, a part of what looked like a rough sea is a smooth sea with the profiles in the wrong places. And since a wide patch can be filled in from farther away, the average error bar of the map goes **down**, from 0.42 to 0.32 °C, although we admitted to know less. We come back to whether we should believe that in [Step 12](#gp-unknowns-step-12).

:::{admonition} Averaging the kernel is not the same
:class: tip dropdown

It is tempting to skip the sampling and use the **expected** kernel, $\mathbb{E}[k(\vect{x}, \vect{x}')]$, averaged over the possible places of both floats. It is cheap, but it scores 40 nats worse on our readings than the places in the file. The reason is that the readings of one float share their error: if the first profile is 50 km too far east, so is the next one. Averaging pair by pair forgets this.
:::

(gp-unknowns-step-10)=
### Step 10: Let the noise vary

Replaces [A2](#gp-unknowns-a2).

Our kernel describes patches of a few hundred kilometres. Everything smaller ends up in the noise, and most of that is eddies. There are many more of them in the north, close to the Antarctic Circumpolar Current, than in the quiet south. So the noise should be {term}`heteroscedastic <Heteroscedastic noise>`, a function of the place, and we put a second Gaussian process on its logarithm.

:::{prf:assumption} The noise changes slowly from south to north
:label: gp-unknowns-a6
:enumerator: A6

$$
\varepsilon_n \sim \mathcal{N}(0, \sigma_\varepsilon^2 \exp(2 g(h_n)))
$$

$$
g \sim \mathcal{GP}(0, k_g)
$$ (gp-unknowns-eq-noise)

Let's assume that $g$ only depends on the distance north $h$, with a Matérn-3/2 kernel of size 1 and a width of 400 km.
:::

:::{aside}
**A6 breaks** when the noise follows a front and not a latitude. Then make $g$ a function of both coordinates.
:::

The 2 is there because $g$ describes the standard deviation, so $g = 1$ makes a reading $e \approx 2.7$ times noisier. We describe $g$ by its values at 12 latitudes and draw lines between them, which adds only 12 numbers to our white vector. They get their own block in the sampler.

::::{figure}
:label: fig-gp-unknowns-noise

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "noise",
  "alt": "The noise of a reading against the distance north on a log scale: about 0.01 degrees in the south and rising to about a tenth of a degree in the north, with a band, and a dashed line at 0.03 for one noise everywhere"
}
:::

The noise of a single reading from south to north. The dashed line is what we get if it has to be the same everywhere. Switch between places from the file and unknown places.
::::

With the places from the file, the noise of one reading is about 0.009 °C 600 km south of the middle and 0.07 °C 600 km north of it. So a single value of 0.032 °C was too large for the south and too small for the north. If we open the places as well, the noise in the middle of the map drops from 0.030 to 0.012 °C, because now a wrong place can explain what the noise had to explain before. This is the same competition as in [Step 4](#gp-unknowns-step-4), between two other parts of the model. For the map itself the noise matters little here, since it is small next to the 0.8 °C of the patches.

(gp-unknowns-step-11)=
### Step 11: A gap with a reason

Drops "a gap means nothing".

So far we only looked at 300 m. Now let's go to the surface, where the same ice causes another problem. Many floats have no reading at 10 m, because they turned around before they got there. They do that when the water above them is close to freezing [@klatt2007], since this means ice. So **the coldest readings are the ones that are missing**.

We are lucky, since we can check this. In winter the upper 20 m are mixed, and where both depths were measured they agree to within 0.05 °C. So we use the reading at 20 m as the truth, and hide it from the model. Of 273 profiles, 136 have none at 10 m. In case you suspect that some floats are just programmed to stop at 20 m: for the 66 floats that visited both kinds of water, the reading is missing in 4 % of the profiles in warm water, and in 57 % in cold water.

:::{prf:assumption} A reading goes missing because of its value
:label: gp-unknowns-a7
:enumerator: A7

Let $r_n = 1$ if the reading $T_n$ was made and $r_n = 0$ if not. Let's assume that

$$
p(r_n = 0 \mid T_n) = \pi_0 \mathrm{sigmoid}\left( \frac{T_\text{lim} - T_n}{w_\text{lim}} \right)
$$ (gp-unknowns-eq-gap)

where $\pi_0$ is the share of cold readings that go missing, $T_\text{lim}$ is the temperature where it starts, and $w_\text{lim}$ says how sharp this limit is.
:::

:::{aside}
**A7 breaks** when something else also causes gaps, such as a broken sensor. That kind can be ignored, and it only lowers what a gap can tell us.
:::

If the probability of a gap did not depend on $T_n$, we could simply leave the row out: the gap would be {term}`ignorable <Ignorable gap>` [@rubin1976]. Here it does depend on it, and so a gap is a measurement. It says "it was probably cold". With Bayes' rule, we multiply what the neighbours say by the probability of the gap:

$$
p(T_n \mid \vect{y}_\text{obs}, r_n = 0) \propto p(T_n \mid \vect{y}_\text{obs}) p(r_n = 0 \mid T_n)
$$ (gp-unknowns-eq-missing)

where $\vect{y}_\text{obs}$ are the readings that we have.

::::{figure}
:label: fig-gp-unknowns-gap

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "gap",
  "alt": "Three curves over temperature at 10 metres: what the neighbours believe, the chance that a reading goes missing, which is high below minus 1.6 degrees, and the two combined, which is narrower and colder"
}
:::

One missing reading. The dashed curve is what the neighbours say, the orange one is the chance of a gap, and the blue one is both together. Make the two shares equal, and the gap says nothing.
::::

There is one more thing that we know. Sea water cannot be much colder than its freezing point, so we put the Gaussian process on $\log(T + 1.93)$ and not on $T$. Then no draw is below −1.93 °C. (We first tried it without this floor. The model then found a second explanation, in which all missing readings are absurdly cold.) The three numbers of the limit are unknown too, and we sample them together with the missing temperatures: 58 % of the cold readings go missing (between 53 and 64), below −1.53 °C.

| Mean at 10 m over all 273 profiles | °C |
|:--|--:|
| Only the profiles with a reading | −1.541 |
| Filled in from the neighbours, the reason ignored | −1.665 ± 0.008 |
| Filled in, with the reason | −1.673 ± 0.004 |
| The truth, read at 20 m | −1.687 |

Leaving out the gaps makes the winter surface 0.15 °C too warm, and most of this is already repaired by the neighbours. The reason does the rest of what can be done: the typical error of a filled gap goes from 0.082 to 0.052 °C. But the mean is still too warm by three of its own error bars, so our model of the gap is not the whole story either.

:::{dropdown} Code: one gap, with and without its reason

```python
# what the neighbours believe about one missing reading: log(T + 1.93) ~ 𝒩(m, s²)
belief_mean, belief_sd = -0.648, 0.272
# T, °C
# (4000,)
temps = jnp.linspace(-1.929, -0.5, 4000)
# p(T ∣ y_obs), up to a constant
belief = dist.LogNormal(belief_mean, belief_sd).log_prob(temps + 1.93)
# p(r = 0 ∣ T): the share of the cold readings that go missing
goes_missing = 0.58 * jax.nn.sigmoid((-1.53 - temps) / 0.04)
# p(T ∣ y_obs, r = 0) ∝ p(T ∣ y_obs) p(r = 0 ∣ T)
both = jax.nn.softmax(belief + jnp.log(goes_missing))
ignored = jax.nn.softmax(belief)
print(f"neighbours {ignored @ temps:.2f} °C, with the reason {both @ temps:.2f} °C")
```
:::

(gp-unknowns-step-12)=
### Step 12: Everything at once

Uses [A1](#gp-unknowns-a1) and [A3](#gp-unknowns-a3) to [A6](#gp-unknowns-a6).

Now we put it all back together for the map at 300 m. The trend and the sea are integrated out by hand, and everything else is one long white vector $\vect{u} \in \mathbb{R}^{555}$: 3 numbers for the settings, 12 for the noise, and 540 for the places. (The gaps are a problem of the surface, so they are not in here.)

::::{figure}
:label: fig-gp-unknowns-switches

:::{anywidget} figures/unknowns.mjs
:css: figures/start.css

{
  "figure": "switches",
  "alt": "Four switches for the mean, the settings, the places and the noise. The map and its error bar change with them, and two bars compare the average error bar with that of the usual map"
}
:::

Switch the unknowns on one at a time. All 16 combinations were fitted.
::::

Three things stand out:

1. **The mean and the settings change little.** They move the average error bar by about 0.01 °C. The trend shows in the corners.
2. **The places change everything.** As soon as they are open together with the settings, the patches get about twice as wide and the error bar drops from 0.41 to 0.28 °C.
3. **The unknowns talk to each other.** The places alone, with the usual settings, make the error bar a little larger (0.43 °C), as you would expect. The drop only comes when the settings may react. If you opened one unknown at a time and put it back before you opened the next one, you would never see it.

#### Is the smaller error bar a better one?

We have one honest way to find out. For the floats with a fix we know the place, so we left out half of these floats altogether, predicted their 65 profiles from the other floats, and then did the same with the other half:

| Open (all in °C) | Typical miss | Error (rms) | Error bar | Inside two |
|:--|--:|--:|--:|--:|
| Nothing | 0.19 | 0.55 | 0.48 | 97 % |
| Mean and settings | 0.16 | 0.40 | 0.48 | 97 % |
| Mean, settings and places | 0.16 | 0.48 | 0.41 | 83 % |
| Everything | 0.17 | 0.45 | 0.40 | 83 % |

The typical miss is the median, the error is the root mean square, and the last column counts the profiles that are inside two error bars.

So no. Opening the mean and the settings helped, but opening the places as well did not. It made the error larger again, and the error bar is now too small: only 83 % of the profiles are inside two of them, and it should be 95 %. About half of the squared error of the full model comes from two floats out of 21. One of them sits north of the tip of the Peninsula, right where the cold water of the shelf ends and the warm water begins. The full model puts it on the warm side, 1.9 °C too warm and 4 of its own error bars off.

This is a **front**, and [A1](#gp-unknowns-a1) says that there are none: it wants the same patches everywhere. As long as the places were fixed, the model needed narrow patches to follow the front. When we allowed the floats to move, it could make the whole sea smooth instead, and move the profiles that did not fit. In other words, opening one unknown put all the weight on the assumption that we did not open. The next step for this sea would be a kernel whose width changes from place to place ([tutorial 12.2](#gp-deep-kernel)).

:::{dropdown} Code: one white vector for all unknowns

```python
N = len(y)
# where the noise is described, 100 km north of 64° S
nodes = jnp.linspace(-9.0, 8.0, 12)
# today (kernellib)
# g ~ 𝒢𝒫(0, k), with a width of 400 km
rough = kl.Matern(nu=1.5, variance=1.0, lengthscale=4.0)(nodes[:, None], nodes[:, None])
rough_factor = jnp.linalg.cholesky(rough + 1e-8 * jnp.eye(12))
centre = jnp.log(jnp.array([0.7, 200.0, 0.05]))
scale = jnp.array([0.5, 0.7, 1.0])


# user
# u ~ 𝒩(0, I) → every unknown: θ = (σ, ℓ, σ_ε), the places, log-noise at the nodes
# (3 + 12 + 2N,) → (3,), (N, 2), (12,)
def unpack(u):
    theta = jnp.exp(centre + scale * u[:3])
    places = track_mean + track_factor @ u[15:].reshape(2, N).T
    return theta, places, rough_factor @ u[3:15]


# user
# log p(y ∣ θ, X, g), with the sea and the trend integrated out
# (3 + 12 + 2N,) → ()
def log_likelihood(u):
    (size, width, noise), places, g = unpack(u)
    x = inputs(places)
    noise_var = noise**2 * jnp.exp(2 * jnp.interp(x[:, 2], nodes, g))
    L = jnp.linalg.cholesky(open_kernel(size, width)(x, x) + jnp.diag(noise_var))
    z = jax.scipy.linalg.solve_triangular(L, y, lower=True)
    return -0.5 * z @ z - jnp.log(jnp.diag(L)).sum() - 0.5 * N * jnp.log(2 * jnp.pi)
```

```python
# the blocks: settings, noise, and the places of each float without a fix
blocks = [np.arange(3), np.arange(3, 15)]
for _, rows in now[~now["fix"]].groupby("float"):
    i = rows.index.to_numpy()
    blocks.append(np.r_[15 + i, 15 + N + i])
# (block, 3 + 12 + 2N) of 0 and 1
masks = jnp.asarray(np.stack([np.isin(np.arange(15 + 2 * N), b) for b in blocks]))


# user
# one elliptical slice step for the entries where mask is 1
def slice_step(state, inputs_):
    u, now_at = state
    key, mask = inputs_
    k1, k2, k3, k4 = jr.split(key, 4)
    fresh = jnp.where(mask, jr.normal(k1, u.shape), 0.0)
    level = now_at + jnp.log(jr.uniform(k2))
    angle = jr.uniform(k3, maxval=2 * jnp.pi)

    # u(φ) = u cos φ + ν sin φ on the block, u elsewhere
    def turn(angle):
        return jnp.where(mask, u * jnp.cos(angle) + fresh * jnp.sin(angle), u)

    def refused(s):
        return s[3] <= level

    # shrink the bracket towards φ = 0, which is always accepted
    def shrink(s):
        key, (low, high), angle, _ = s
        key, sub = jr.split(key)
        low, high = jnp.where(angle < 0, angle, low), jnp.where(angle < 0, high, angle)
        angle = jr.uniform(sub, minval=low, maxval=high)
        return key, (low, high), angle, log_likelihood(turn(angle))

    start = (k4, (angle - 2 * jnp.pi, angle), angle, log_likelihood(turn(angle)))
    _, _, angle, value = jax.lax.while_loop(refused, shrink, start)
    return (turn(angle), value), None


# one sweep: every block once
@jax.jit
def sweep(state, key):
    keys = jr.split(key, len(masks))
    state, _ = jax.lax.scan(slice_step, state, (keys, masks))
    return state


sweeps = 400
u = jnp.zeros(15 + 2 * N)
state, draws = (u, log_likelihood(u)), []
for i, key in enumerate(jr.split(jr.key(0), sweeps)):
    state = sweep(state, key)
    if i >= sweeps // 4:
        draws.append(state[0])
# → (S, 3), (S, N, 2), (S, 12)
theta_draws, place_draws, rough_draws = jax.vmap(unpack)(jnp.stack(draws))
```
:::

(gp-unknowns-practice)=
## Which one, then?

For these floats, we would hand over the map with the **mean and the settings** open. It has the smallest error on the floats that we left out, its error bars are about right, and it takes less than a minute. We would not trust the smaller error bars of the full model until its kernel knows about the front.

This does not mean that opening the places was for nothing. It told us that the width of 225 km depends on places that nobody measured, and that the front is the part of the model to work on next. In general:

1. Open what is cheap (the mean, then the settings), always.
2. Open the places, the noise or the gaps when you know from the instrument that there is a problem.
3. If an error bar gets **smaller** when you admit to know less, then be suspicious, and leave some data out to check it.

We hope that this makes you a bit suspicious of the columns in your own files. [The reference](#gp-unknowns-reference) has the checks, the costs and every piece, and [Part III of the contents](#gp-part-3) lists the notebooks that will open each of these unknowns further.
