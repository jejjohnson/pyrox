---
title: "2 · The same answer, four times"
subtitle: "Gaussian processes · one process, four forms"
short_title: "Four forms"
description: "The map and the score of 508 sea level readings, computed with a covariance matrix, a sparse precision matrix, a Fourier transform and a Kalman filter, and compared digit by digit."
label: "gp-start-forms"
date: "2026-12-24"
keywords: ["Gaussian processes", "precision matrix", "Kalman filter", "pyrox"]
abbreviations:
  FFT: Fast Fourier transform
  SDE: Stochastic differential equation
---

+++ {"part": "abstract"}

We compute the same map and the same score of the 508 readings in four ways: with every pair of places, with neighbours only, with waves, and by walking around the ring. At the end we put the four answers next to each other.

+++

In [Part 1](#gp-start) we found that everything we want from a {term}`Gaussian process <Gaussian process>` needs a solve and a log-determinant with one matrix, $\mat{K} + \sigma_\varepsilon^2 \mat{I}$. Here is the score again, since all four forms have to reproduce it:

:::{embed} #gp-start-eq-score
:::

The settings stay fixed from here on: bumps of $\sigma = 9.2$ cm, a {term}`lengthscale <Lengthscale>` of $\ell = 75.5$ km and a noise of $\sigma_\varepsilon = 2.16$ cm.

## Moment: every pair of places

(gp-start-step-4)=
### Step 4: Factor the whole table once

Uses [A1](#gp-start-a1) and [A2](#gp-start-a2).

The moment form takes the equations as they are. We never invert the matrix. Instead, we split it into a triangular matrix times its own transpose (its Cholesky factor), because a triangular system can be solved line by line, and the determinant is then the product of the diagonal:

$$
\mat{K} + \sigma_\varepsilon^2 \mat{I} = \mat{L} \mat{L}^\top
$$

$$
\gvect{\alpha} = \mat{L}^{-\top} \mat{L}^{-1} \vect{y}
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \vect{y}^\top \gvect{\alpha} - \sum_{n=1}^{N} \log L_{nn} - \frac{N}{2} \log 2\pi
$$ (gp-start-eq-moment)

where $\mat{L} \in \mathbb{R}^{N \times N}$ is lower triangular and $\gvect{\alpha} \in \mathbb{R}^{N}$ holds the weights of the readings, so the map at any place is $\mu_* = \vect{k}_*^\top \gvect{\alpha}$. Nothing here asks what the kernel looks like or where the places are, which is the strength of this form. The price is that the factor takes about $N^3 / 3$ operations and the table $N^2$ numbers. For 508 readings this is nothing (5 milliseconds), but it grows quickly.

:::{dropdown} Code: the moment form

```python
# today (pyrox-gp)
# log 𝒩(y ∣ 0, K + σ_ε² I)
# (N_obs,) → ()
score_moment = sea.log_marginal(y, jnp.asarray(noise_var))
# today (pyrox-gp)
# f ∣ y
posterior = sea.condition(y, jnp.asarray(noise_var))
fine = jnp.arange(4 * N_obs)[:, None] * RING / (4 * N_obs)
# today (pyrox-gp)
# μ_* = K_*x α,  v_* = k(0) − diag(K_*x (K + σ_ε² I)⁻¹ K_x*)
# (N_new, 1) → (N_new,), (N_new,)
map_moment, var_moment = posterior.predict(fine)
```
:::

Here is the map that it gives, on the whole ring.

::::{figure}
:label: fig-gp-start-solved

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "ring",
  "solved": true,
  "alt": "The Southern Ocean from above the South Pole with the 508 readings and the map of sea level through them along the ring"
}
:::

The same view as [in Part 1](#fig-gp-start-ring), now with the map drawn through the readings. The heights run from −35 cm (at 230.5° E, in the South Pacific) to +35 cm (at 296.9° E, in the Drake Passage) around the mean.
::::

## Precision: the neighbours

The next two forms, precision and state space, start from the same observation, so we make it first.

(gp-start-step-5)=
### Step 5: A Matérn curve is a walk with random kicks

Uses [A1](#gp-start-a1).

Say you stand at one place on the ring and you know the height there, and also the **slope**. What else would help you to guess the height one step ahead? For a Matérn-3/2 process the answer is nothing at all: everything behind you is already summed up in those two numbers. So we carry them along as a {term}`state <State>`, and one step ahead is a fixed matrix times the state, plus a random kick:

$$
\vect{s}_k = [f(x_k); f'(x_k)]
$$

$$
\vect{s}_{k+1} = \mat{A}_k \vect{s}_k + \vect{q}_k
$$ (gp-start-eq-step)

$$
\vect{q}_k \sim \mathcal{N}(\vect{0}, \mat{Q}_k)
$$

where $\mat{A}_k \in \mathbb{R}^{2 \times 2}$ says what one step keeps, and $\mat{Q}_k \in \mathbb{R}^{2 \times 2}$ how much is new. Both follow from the kernel. The process solves a linear {term}`SDE <Linear SDE>`, and going a distance $\Delta_k$ along it gives, with $\lambda = \sqrt{3} / \ell$:

$$
\mat{A}_k = e^{-\lambda \Delta_k} \begin{bmatrix} 1 + \lambda \Delta_k & \Delta_k \\ -\lambda^2 \Delta_k & 1 - \lambda \Delta_k \end{bmatrix}
$$

$$
\mat{Q}_k = \mat{P}_\infty - \mat{A}_k \mat{P}_\infty \mat{A}_k^\top
$$

$$
\mat{P}_\infty = \begin{bmatrix} \sigma^2 & 0 \\ 0 & \lambda^2 \sigma^2 \end{bmatrix}
$$

Here $\mat{P}_\infty$ is the covariance of the state when we know nothing. For an oceanographer the state is a very familiar pair, because the slope of the sea surface along a line of latitude is the geostrophic current across it. Its typical size here is $\lambda \sigma = 0.21$ cm per km, which at 57.5° south is a current of 17 cm/s to the north or to the south. So our walker keeps a note of the **height and the current**.

With $\Delta = 42.4$ km, the top row of $\mat{A}$ is 0.746 and 16.0 km. The first number is the correlation of two neighbours that we met in [Step 1](#gp-start-step-1), and the second one says how many kilometres of the present slope are still worth following.

:::{dropdown} Code: from the kernel to the steps

```python
import gaussx_infer as gi

# today (gaussx)
# s = (f, f′),  ds = F s dx + L dw
sde = gi.MaternSDE(
    variance=jnp.asarray(variance), lengthscale=jnp.asarray(lengthscale), order=1
)


# user
# s_{k+1} = A_k s_k + q_k, q_k ~ 𝒩(0, Q_k), with the last step closing the ring
# (N,) → (N, 2, 2), (N, 2, 2)
def steps_round(x):
    gaps = jnp.diff(x, append=x[0] + RING)
    # today (gaussx)
    # A = exp(FΔ),  Q = P − A P Aᵀ
    return jax.vmap(sde.discretise)(gaps)
```
:::

(gp-start-step-6)=
### Step 6: Multiply the steps, and most of the table is zero

Uses [A1](#gp-start-a1) and [A2](#gp-start-a2).

Each step is a small Gaussian, so the density of the whole ring is their product, and in the logarithm that is a sum over neighbours. We collect the terms, so we will have:

$$
\log p(\vect{s}) = -\frac{1}{2} \sum_{k=1}^{N} (\vect{s}_{k+1} - \mat{A}_k \vect{s}_k)^\top \mat{Q}_k^{-1} (\vect{s}_{k+1} - \mat{A}_k \vect{s}_k) + \mathrm{const}
$$

$$
\log p(\vect{s}) = -\frac{1}{2} \vect{s}^\top \gmat{\Lambda} \vect{s} + \mathrm{const}
$$

$$
\gmat{\Lambda}_{kk} = \mat{Q}_{k-1}^{-1} + \mat{A}_k^\top \mat{Q}_k^{-1} \mat{A}_k
$$

$$
\gmat{\Lambda}_{k+1, k} = -\mat{Q}_k^{-1} \mat{A}_k
$$ (gp-start-eq-precision)

where $\vect{s} \in \mathbb{R}^{2N}$ stacks the states, and step $N + 1$ is step 1 again. $\gmat{\Lambda} \in \mathbb{R}^{2N \times 2N}$ is the {term}`precision matrix <Precision matrix>`, the inverse of the covariance of all the states, and we wrote it down without inverting anything large. Two states that are not neighbours never share a term, so their entry is exactly zero. This is the special thing about a precision matrix: a zero does not say that two places are unrelated, it says that they have nothing more to tell each other once you know what lies between them.

::::{figure}
:label: fig-gp-start-matrices

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "matrices",
  "alt": "Four matrices of the same process on a small ring of 24 places: the full covariance, its inverse for the heights only, the sparse precision of heights and slopes, and the diagonal matrix of the waves"
}
:::

The same process on a small ring of 24 places, written four times. Point at a cell to read it. The covariance is full, since every pair is a little related. Its inverse over the heights alone is small far from the diagonal but not zero, and only once we add the slopes do the zeros become exact. The last one is where we go next, in [Step 7](#gp-start-step-7).
::::

That second panel is easy to get wrong. If we leave the slopes out, a place cannot tell its neighbour which way the sea is tilting, so the information has to come from further away and every entry fills in.

Now a reading is very simple to add. It only says something about one height, so it adds one number to the diagonal:

$$
\gmat{\Lambda}_\text{post} = \gmat{\Lambda} + \frac{1}{\sigma_\varepsilon^2} \mat{H}^\top \mat{H}
$$

$$
\gvect{\mu}_s = \gmat{\Lambda}_\text{post}^{-1} \frac{1}{\sigma_\varepsilon^2} \mat{H}^\top \vect{y}
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) = \frac{1}{2} \left( \log \vert \gmat{\Lambda} \vert - \log \vert \gmat{\Lambda}_\text{post} \vert + \frac{1}{\sigma_\varepsilon^2} \vect{y}^\top \mat{H} \gvect{\mu}_s - \frac{1}{\sigma_\varepsilon^2} \vect{y}^\top \vect{y} - N \log 2\pi\sigma_\varepsilon^2 \right)
$$ (gp-start-eq-precision-score)

where $\mat{H} \in \mathbb{R}^{N \times 2N}$ picks the heights out of the states and $\gvect{\mu}_s \in \mathbb{R}^{2N}$ is the best guess of every height and slope. So in this form, learning is **addition**. The Cholesky factor of a sparse matrix with this pattern stays sparse too, so the solve, the two determinants and even the error bars (the diagonal of the inverse, see {term}`selected inverse <Selected inverse>`) cost about the same per place, no matter how long the ring is.

:::{dropdown} Code: the precision form

```python
import gaussx_linalg as gl
import lineax as lx


# user
# Λ_kk = Q_{k−1}⁻¹ + A_kᵀ Q_k⁻¹ A_k,  Λ_{k+1,k} = −Q_k⁻¹ A_k
# (N, 2, 2), (N, 2, 2) → (2N, 2N), sparse
def ring_precision(A, Q):
    N = len(A)
    Q_inv = jnp.linalg.inv(Q)
    here = jnp.roll(Q_inv, 1, axis=0) + jnp.einsum("nji,njk,nkl->nil", A, Q_inv, A)
    ahead = -Q_inv @ A
    k, i, j = np.meshgrid(np.arange(N), [0, 1], [0, 1], indexing="ij")
    rows = np.r_[(2 * k + i).ravel(), (2 * ((k + 1) % N) + i).ravel()]
    cols = np.r_[(2 * k + j).ravel(), (2 * k + j).ravel()]
    values = jnp.r_[here.ravel(), ahead.ravel()]
    keep = np.r_[(i >= j).ravel(), np.ones(4 * N, bool)]  # one triangle is enough
    rows, cols = np.maximum(rows, cols)[keep], np.minimum(rows, cols)[keep]
    # today (gaussx)
    return gl.SparseOperator.from_coo(
        rows,
        cols,
        values[keep],
        (2 * N, 2 * N),
        symmetric=True,
        tags=lx.positive_semidefinite_tag,
    )


# user
# log p(y), and the mean and variance of f at every x, read or not
# (N,), (N,), (N,) → (), (N,), (N,)
def by_precision(x, y, read):
    prior = ring_precision(*steps_round(x))
    # Λ_post = Λ + Hᵀ H / σ_ε²: a reading adds one number to the diagonal
    after = prior.add_diagonal(jnp.zeros(2 * len(x)).at[::2].set(read / noise_var))
    # today (gaussx)
    # Λ = L Lᵀ, with L sparse too
    chol_prior, chol_after = gl.sparse_cholesky(prior), gl.sparse_cholesky(after)
    b = jnp.zeros(2 * len(x)).at[::2].set(read * y / noise_var)
    # today (gaussx)
    # μ = Λ_post⁻¹ b
    mean = chol_after.solve(b)
    # ½ [log|Λ| − log|Λ_post| + bᵀμ − yᵀy/σ_ε² − N log 2πσ_ε²]
    score = 0.5 * (
        chol_prior.logdet()
        - chol_after.logdet()
        + b @ mean
        - (read * y**2).sum() / noise_var
        - read.sum() * jnp.log(2 * jnp.pi * noise_var)
    )
    # today (gaussx)
    # diag(Λ_post⁻¹), without forming the inverse
    return score, mean[::2], chol_after.diag_inv()[::2]


score_precision, _, _ = by_precision(place[:, 0], y, jnp.ones(N_obs))
```
:::

## Spectral: one wave at a time

(gp-start-step-7)=
### Step 7: On an even ring, waves do not mix

Uses [A1](#gp-start-a1), [A2](#gp-start-a2) and [A4](#gp-start-a4).

On our ring every place looks the same as any other: turn the ring by one step and the covariance does not change. So each row of $\mat{K}$ is the row above it, shifted by one. Such a matrix is called {term}`circulant <Circulant matrix>`, and the Fourier transform makes it diagonal, whatever the kernel is. Practically speaking, this means that waves are independent of each other, and all we need to know about each wave is its variance:

$$
\mat{K} = \mat{F}^{-1} \op{diag}(\gvect{\gamma}) \mat{F}
$$

$$
\gvect{\gamma} = \mat{F} \mat{K}_{:, 1}
$$ (gp-start-eq-symbol)

where $\mat{F} \in \mathbb{C}^{N \times N}$ is the discrete Fourier transform, $\mat{K}_{:, 1}$ is the first column of $\mat{K}$, and $\gvect{\gamma} \in \mathbb{R}^{N}$ has one variance per wave. Adding noise adds $\sigma_\varepsilon^2$ to each of them. So the large system of equations falls apart into 508 divisions, and with $\hat{\vect{y}} = \mat{F} \vect{y}$ we get:

$$
\hat{\mu}_j = \frac{\gamma_j}{\gamma_j + \sigma_\varepsilon^2} \hat{y}_j
$$ (gp-start-eq-shrink)

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \sum_{j=1}^{N} \left( \frac{{\vert \hat{y}_j \vert}^2}{N (\gamma_j + \sigma_\varepsilon^2)} + \log (\gamma_j + \sigma_\varepsilon^2) + \log 2\pi \right)
$$ (gp-start-eq-spectral)

If you have ever smoothed a series in Fourier space, then the first equation is an old friend. It is a low-pass filter, and the GP has chosen its shape for us. A wave that is much larger than the noise is kept, and a wave that is drowned in it is reduced.

::::{figure}
:label: fig-gp-start-waves

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "waves",
  "alt": "Top: the map of a stretch of the ring built from its longest waves only. Bottom: the variance of each wave in the readings and in the model, with the noise level"
}
:::

Top: the map built from its longest waves, and you choose how many. With 20 waves we see only the broad shape, and with all 254 pairs we get the map. Bottom: how strong each wave is in the readings (dots) and in the model (line). The waves around the whole ring are kept almost entirely (99 %), and the shortest one we can see, 85 km long, only by 54 %.
::::

The values $\gvect{\gamma}$ are close relatives of the {term}`spectral density <Spectral density>` $S(\omega)$ of the kernel, the curve that you would find in a textbook. They are not the same, because readings 42.4 km apart cannot tell a 30 km wave from a longer one. Each $\gamma_j$ is the sum of $S$ over all the waves that look alike on our grid, divided by $\Delta$ (this is aliasing). For the shortest wave, half of $\gamma_j$ is borrowed from waves that we cannot see at all.

:::{dropdown} Code: the spectral form

```python
# today (kernellib)
# c_n = k(x_n − x_0), the first column of K
# (N_obs, 1) → (N_obs,)
column = RingKernel(matern, RING)(place, place[:1])[:, 0]
# γ = DFT(c), the variance of each wave
gamma = jnp.fft.fft(column).real
# today (gaussx)
# K + σ_ε² I = F⁻¹ diag(γ + σ_ε²) F
noisy = gl.circulant_from_symbol(gamma + noise_var, tags=lx.positive_semidefinite_tag)
# today (gaussx)
# −½ Σ_j [ |ŷ_j|² / (N (γ_j + σ_ε²)) + log(γ_j + σ_ε²) + log 2π ]
score_spectral = gi.log_marginal_likelihood(jnp.zeros(N_obs), noisy, y)
# today (gaussx)
# μ = K (K + σ_ε² I)⁻¹ y: each wave shrunk by γ_j / (γ_j + σ_ε²)
# (N_obs,) → (N_obs,)
map_spectral = gl.circulant_from_symbol(gamma).mv(gl.solve(noisy, y))
```
:::

## State space: a walk around the ring

(gp-start-step-8)=
### Step 8: Predict, compare, correct, and walk back

Uses [A1](#gp-start-a1) and [A2](#gp-start-a2).

The last form uses the steps of [Step 5](#gp-start-step-5) as they are and never builds a large matrix. We walk along the ring with a best guess $\vect{m}$ of the state and its covariance $\mat{P}$. At each place we first predict the next reading, then look at it, and then correct ourselves in proportion to how surprised we should be. This is the {term}`Kalman filter <Kalman filter>`:

$$
v_k = y_k - \mat{H}_1 \vect{m}_k^-
$$

$$
S_k = \mat{H}_1 \mat{P}_k^- \mat{H}_1^\top + \sigma_\varepsilon^2
$$

$$
\log p(\vect{y} \mid \gvect{\theta}) = -\frac{1}{2} \sum_{k=1}^{N} \left( \frac{v_k^2}{S_k} + \log S_k + \log 2\pi \right)
$$ (gp-start-eq-walk)

where $\mat{H}_1 = [1, 0]$ picks the height out of the state, the superscript minus means "before we look at reading $k$", $v_k$ is the {term}`innovation <Innovation>` (the surprise) and $S_k$ its variance. The score is only the rule that a joint probability is a product of conditional ones: how likely was the first reading, how likely was the second one given the first, and so on.

:::{prf:algorithm} The walk out and the walk back
:label: gp-start-alg-walk

**Input:** the steps $\mat{A}_k$ and $\mat{Q}_k$, the readings $\vect{y}$, the noise $\sigma_\varepsilon^2$.

1. Start with $\vect{m} = \vect{0}$ and $\mat{P} = \mat{P}_\infty$, and a score of zero.
2. For $k = 1, \dots, N$:
   1. Predict: $\vect{m} \leftarrow \mat{A}_k \vect{m}$ and $\mat{P} \leftarrow \mat{A}_k \mat{P} \mat{A}_k^\top + \mat{Q}_k$.
   2. Compare: $v = y_k - \mat{H}_1 \vect{m}$ and $S = \mat{H}_1 \mat{P} \mat{H}_1^\top + \sigma_\varepsilon^2$. Add $-\frac{1}{2} (v^2 / S + \log S + \log 2\pi)$ to the score.
   3. Correct: with the gain $\vect{g} = \mat{P} \mat{H}_1^\top / S$, set $\vect{m} \leftarrow \vect{m} + \vect{g} v$ and $\mat{P} \leftarrow \mat{P} - S \vect{g} \vect{g}^\top$.
3. Walk back from the last place to the first, and correct each guess with what was found further ahead (the smoother).
4. On a ring, require that the walk ends where it began.

**Output:** the score, and a best guess and a variance at every place.
:::

On the way out, the walker only knows what lies behind, so the error bar is wider than it should be. That is why we need the {term}`smoother <Smoother>` on the way back.

::::{figure}
:label: fig-gp-start-walk

:::{anywidget} figures/start.mjs
:css: figures/start.css

{
  "figure": "walk",
  "alt": "A walker goes along a stretch of the ring, with a wide band on the way out where only earlier readings count, and a narrower band on the way back"
}
:::

Press Walk, or drag the slider. On the way out, the grey band is what we know from the readings behind the walker. On the way back, the green band has heard from both sides, and it is the same band as in the moment form.
::::

A ring makes the walk slightly more awkward than a time series, because it has no beginning. Our walker starts with a guess, and 21,522 km later arrives at the same place. So we let the walker carry the starting state along as two extra numbers, ask at the end that both agree, and then take back the guess that we started with. This is a few lines of algebra in the code below, and it is exact. For a time series you do not need any of it.

:::{dropdown} Code: the state-space form

```python
# user
# log p(y), and the mean and variance of f at every x, read or not
# (N,), (N,), (N,) → (), (N,), (N,)
def by_walking(x, y, read):
    N, eye, none = len(x), jnp.eye(2), jnp.zeros((2, 2))
    A, Q = steps_round(x)
    # the walker carries (s_k, s_0): where it is, and where it started
    # (N, 4, 4), (N, 4, 4)
    A_pair = jax.vmap(lambda a: jnp.block([[a, none], [none, eye]]))(A)
    Q_pair = jax.vmap(lambda q: jnp.block([[q, none], [none, none]]))(Q)
    P = sde.sde_params().P_inf
    # three things to see at a step: the reading, and at the end s_N − s_0 = 0
    H = jnp.vstack([jnp.array([[1.0, 0, 0, 0]]), jnp.hstack([eye, -eye])])
    R = jnp.diag(jnp.array([noise_var, 0.0, 0.0]))
    last = jnp.arange(N) == N - 1
    seen = jnp.stack([jnp.roll(read, -1) > 0, last, last], axis=1)
    values = jnp.stack([jnp.roll(y, -1), 0 * y, 0 * y], axis=1)
    # today (gaussx)
    # predict, then update, once per step
    walk = gi.kalman_filter(
        A_pair, H, Q_pair, R, values, jnp.zeros(4), jnp.tile(P, (2, 2)), mask=seen
    )
    # today (gaussx)
    # and back again, so that every place hears from both sides
    mean, cov = gi.rts_smoother(walk, A_pair)
    return close_ring(walk, mean, cov, P)


# user
# the walk began with a guess, s_0 ~ 𝒩(0, P), that a ring does not have: hand it back
def close_ring(walk, mean, cov, P):
    m, V = walk.filtered_means[-1][2:], walk.filtered_covs[-1][2:, 2:]
    logdet = lambda M: jnp.linalg.slogdet(M)[1]
    score = walk.log_likelihood + jnp.log(2 * jnp.pi) + logdet(P)
    score += 0.5 * (m @ jnp.linalg.solve(P - V, m) - logdet(P - V))
    gain = jnp.linalg.solve(P - V, jnp.swapaxes(cov[:, :1, 2:], 1, 2))[..., 0]
    f = mean[:, 0] + gain @ m
    var = cov[:, 0, 0] + jnp.einsum("ni,ni->n", gain, cov[:, 0, 2:])
    return score, jnp.roll(f, 1), jnp.roll(var, 1)


score_state, _, _ = by_walking(place[:, 0], y, jnp.ones(N_obs))
```
:::

(gp-start-step-9)=
## Step 9: Four answers, side by side

We have the four scores now, and also the four maps on a grid with four times as many places as readings (for the spectral form, at the 508 readings).

(gp-start-solved)=
### Running example: One number, four times

| Form | Score, in nats | Largest difference from the moment map |
|:--|--:|--:|
| Moment | −1674.980740615 | — |
| Precision | −1674.980740615 | 0.000000002 cm |
| Spectral | −1674.980740615 | 0.0000000001 cm |
| State space | −1674.980740615 | 0.000000002 cm |

What is left of a difference is the rounding of the computer. Four programs that share almost no code, and one of them never even sees two readings at the same time, agree to 13 digits, because there was only ever **one Gaussian**.

:::{dropdown} Code: the comparison

```python
# the same map, on a grid four times finer, with a reading at every fourth place
read = jnp.zeros(4 * N_obs).at[::4].set(1.0)
y_fine = jnp.zeros(4 * N_obs).at[::4].set(y)
_, map_precision, var_precision = by_precision(fine[:, 0], y_fine, read)
_, map_state, var_state = by_walking(fine[:, 0], y_fine, read)

for name, score in {
    "moment": score_moment,
    "precision": score_precision,
    "spectral": score_spectral,
    "state space": score_state,
}.items():
    print(f"{name:12s} {score:.9f}")
print(
    f"maps differ by at most {jnp.abs(map_precision - map_moment).max():.0e} cm (precision)"
)
print(
    f"                       {jnp.abs(map_state - map_moment).max():.0e} cm (state space)"
)
print(
    f"                       {jnp.abs(map_spectral - map_moment[::4]).max():.0e} cm (spectral)"
)
```
:::

### What these numbers say about the ring

- **Bump size: 9.2 cm.** This is the typical height of an eddy or a meander on this ring. It is an average between quiet parts (3.5 cm south of Africa) and the sea just west of the Drake Passage (15 cm).
- **Lengthscale: 75.5 km.** The correlation falls to one half at about 73 km. So most of what the satellites see at this latitude is eddies of this size, and a gap of 42 km between readings is only just small enough to catch them.
- **Noise: 2.16 cm.** This is the part of a reading that its neighbours do not support.
- **Error bar of the map: 1.9 cm at a reading, 2.5 cm halfway between two.** At a reading, the map is a little better than the instrument alone (2.16 cm), since the neighbours help.
- **Score: −1675.** On its own this number means nothing. It is for comparing models on the same readings: the rougher Matérn-1/2 gets −1682.4 at its own best settings, Matérn-5/2 gets −1675.5, and the perfectly smooth RBF kernel −1677.9. So the data like a sea with a slope, and they do not really care whether it is Matérn-3/2 or 5/2.
