---
title: "2 · Approximate the solver"
subtitle: "Gaussian processes · when no form is cheap"
short_title: "The solver"
description: "Conjugate gradients on 3,990 sea level readings: the model stays as it is, the system of equations is solved step by step, and a residual says how much is left."
label: "gp-approx-solver"
date: "2026-12-24"
keywords: ["Gaussian processes", "conjugate gradients", "preconditioner", "pyrox"]
abbreviations:
  CG: Conjugate gradients
---

+++ {"part": "abstract"}

We keep the model and the posterior, and we only stop computing before we are completely done. The method tells us at every step how much is left, and with some preparation 20 steps are enough to get the exact map to a fraction of a millimetre.

+++

In [Part 1](#gp-approx) we found that the map and the score need a solve with $\mat{A} = \mat{K} + \sigma_\varepsilon^2 \mat{I}$, and that factoring this table is too expensive when there are a lot of readings. Here is the map again:

:::{embed} #gp-approx-eq-mean
:::

So we need the weights $\vect{v} = \mat{A}^{-1} \vect{y}$. This page gets them without a factor.

:::{prf:assumption} Close enough is good enough
:label: gp-approx-a3
:enumerator: A3

We accept weights $\vect{v}_j$ that solve the equations up to a tolerance $\delta$ that we choose:

$$
\frac{\Vert \vect{y} - \mat{A} \vect{v}_j \Vert}{\Vert \vect{y} \Vert} \le \delta
$$ (gp-approx-eq-residual)
:::

:::{aside}
**A3 breaks** when the noise is very small compared with the signal. The equations are then nearly singular, the steps pile up, and a small residual can hide a large error. Prepare better ([Step 5](#gp-approx-step-5)), or add steps.
:::

(gp-approx-step-4)=
### Step 4: Guess, check, correct

Uses [A3](#gp-approx-a3).

Multiplying with $\mat{A}$ is much easier than inverting it. It takes $N^2$ operations instead of $N^3 / 3$, and we never have to store the table, because each entry can be computed when it is needed and then thrown away. {term}`Conjugate gradients <Conjugate gradients>` [@hestenes1952] only uses such products. We start with the guess $\vect{v}_0 = \vect{0}$, look at what the guess does not explain (the {term}`residual <Residual>`), and take a step in a direction that does not undo any of the earlier steps:

$$
\vect{r}_j = \vect{y} - \mat{A} \vect{v}_j
$$

$$
\vect{v}_{j+1} = \vect{v}_j + a_j \vect{p}_j
$$ (gp-approx-eq-cg)

where $\vect{p}_j \in \mathbb{R}^{N}$ is the direction and $a_j$ the length of the step. How many steps do we need? That depends on the {term}`condition number <Condition number>` $\kappa$ of $\mat{A}$, its largest eigenvalue over its smallest:

$$
{\Vert \vect{v}_j - \vect{v} \Vert}_{\mat{A}} \le 2 \left( \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \right)^j {\Vert \vect{v}_0 - \vect{v} \Vert}_{\mat{A}}
$$ (gp-approx-eq-rate)

Intuitively, the large eigenvalues are the broad patterns of the sea that a lot of readings agree on, and the small ones are the differences between readings that are almost on top of each other. If these two have very different sizes, then one step length cannot suit both. In our box $\kappa$ is about 1,600, so the equation only promises 5 % less error per step. This is slow.

(gp-approx-step-5)=
### Step 5: Prepare, and the steps get much better

Uses [A3](#gp-approx-a3).

Instead, we can first solve a cheap version of the problem and let conjugate gradients fix the rest. For the cheap version we choose the $R$ readings that say the most about the others, and describe the broad patterns with those alone:

$$
\mat{P} = \mat{L}_R \mat{L}_R^\top + \sigma_\varepsilon^2 \mat{I} \approx \mat{A}
$$ (gp-approx-eq-ready)

where $\mat{L}_R \in \mathbb{R}^{N \times R}$ has the first $R$ columns of a Cholesky factor (with the readings in order of how much news they bring). This is a {term}`preconditioner <Preconditioner>`. Solving with $\mat{P}$ is cheap because of the {term}`Woodbury identity <Woodbury identity>`, and what matters for the number of steps is now the condition number of $\mat{P}^{-1} \mat{A}$. With $R = 400$ that is 40 instead of 1,600, and each step promises 27 % less error.

:::{prf:algorithm} Conjugate gradients with preparation
:label: gp-approx-alg-cg

**Input:** products with $\mat{A}$, the readings $\vect{y}$, a preconditioner $\mat{P}$ and a tolerance $\delta$.

1. Start with $\vect{v} = \vect{0}$, $\vect{r} = \vect{y}$, and $\vect{p} = \vect{z} = \mat{P}^{-1} \vect{r}$.
2. While $\Vert \vect{r} \Vert > \delta \Vert \vect{y} \Vert$:
   1. Step: $a = \vect{r}^\top \vect{z} / \vect{p}^\top \mat{A} \vect{p}$ and $\vect{v} \leftarrow \vect{v} + a \vect{p}$.
   2. Check: $\vect{r}' = \vect{r} - a \mat{A} \vect{p}$ and $\vect{z}' = \mat{P}^{-1} \vect{r}'$.
   3. Turn: $\vect{p} \leftarrow \vect{z}' + (\vect{r}'^\top \vect{z}' / \vect{r}^\top \vect{z}) \vect{p}$, then $\vect{r} \leftarrow \vect{r}'$ and $\vect{z} \leftarrow \vect{z}'$.

**Output:** the weights $\vect{v}$, and the residual that is left. The map is $\mu_* = \vect{k}_*^\top \vect{v}$.
:::

::::{figure}
:label: fig-gp-approx-solver

:::{anywidget} figures/approx.mjs
:css: figures/start.css

{
  "figure": "ways",
  "way": "solver",
  "alt": "The map after a chosen number of solver steps, the same map minus the exact one, the residual against the number of steps, and the error of the map against the number of steps"
}
:::

Drag the steps from left to right. The eddies appear first and get their full height later. Bottom left is the residual, which the solver knows while it runs. Bottom right is the real error, which it does not know. Then compare "Plain steps" with "Prepared first".
::::

| Steps, prepared | Residual | Error of the map |
|--:|--:|--:|
| 5 | 0.3 | 3.3 cm |
| 12 | 0.03 | 0.35 cm |
| 20 | 0.002 | 0.02 cm |
| 30 | 0.00004 | below 0.001 cm |

To get the residual below 0.0001 we need 28 prepared steps or about 140 plain ones. So **the two plots at the bottom go down together**, and this is the special thing about this family. The residual is not the error of the map, but it follows it closely enough that you can stop with a good conscience. For sea level, 12 steps already give a map that is off by an eighth of its error bar.

:::{dropdown} Code: conjugate gradients, written out

```python
import equinox as eqx
import gaussx_linalg as gl
import jax.random as jr
import lineax as lx

# A = K + σ_ε² I, as a table of 3,990 × 3,990
K = lx.MatrixLinearOperator(kernel(where, where), lx.positive_semidefinite_tag)
A = lx.MatrixLinearOperator(
    K.matrix + noise_var * jnp.eye(len(y)), lx.positive_semidefinite_tag
)
# today (gaussx)
# P = L_R L_Rᵀ + σ_ε² I ≈ A, from the R = 400 most telling readings
ready = gl.PartialCholeskyPreconditioner.from_operator(K, rank=400, shift=noise_var)


# user
# v_j → A⁻¹ y, and ‖y − A v_j‖ / ‖y‖ after each step
# (N,) → (N,), (steps,)
@eqx.filter_jit
def conjugate_gradients(y, steps, precondition=lambda r: r):
    def step(state, _):
        v, r, p, rz = state
        Ap = A.mv(p)
        a = rz / (p @ Ap)
        v, r = v + a * p, r - a * Ap
        z = precondition(r)
        return (v, r, z + (r @ z) / rz * p, r @ z), jnp.linalg.norm(r)

    z = precondition(y)
    start = (jnp.zeros_like(y), y, z, y @ z)
    (v, *_), left = jax.lax.scan(step, start, length=steps)
    return v, left / jnp.linalg.norm(y)


_, left_plain = conjugate_gradients(y, 150)
_, left_ready = conjugate_gradients(y, 150, ready)
for tolerance in (1e-2, 1e-4):
    print(
        f"{tolerance:.0e}: {int(jnp.argmax(left_plain < tolerance)) + 1} steps, "
        f"{int(jnp.argmax(left_ready < tolerance)) + 1} when prepared"
    )

cross = kernel(grid, where)
for steps in (5, 12, 20, 30):
    v, left = conjugate_gradients(y, steps, ready)
    print(f"{steps:3d} steps: {left[-1]:.0e} left, {off(cross @ v):.3f} cm off")
```
:::

(gp-approx-step-6)=
### Step 6: The score, from random probes

Uses [A3](#gp-approx-a3).

The map is done, but the score also needs $\log \vert \mat{A} \vert$, and without a factor there is no diagonal to read it from. However, the log-determinant is a trace, and a trace can be estimated with a few random vectors:

$$
\log \vert \mat{A} \vert = \mathrm{tr}(\log \mat{A})
$$

$$
\mathrm{tr}(\log \mat{A}) \approx \frac{1}{P} \sum_{p=1}^{P} \vect{z}_p^\top (\log \mat{A}) \vect{z}_p
$$ (gp-approx-eq-probes)

where the entries of each {term}`probe <Random probes>` $\vect{z}_p \in \mathbb{R}^{N}$ are independent with mean 0 and variance 1. The product with $\log \mat{A}$ comes from the same kind of steps as before [@gardner2018]. This is how exact GPs were scaled to more than a million points, with a few GPUs [@wang2019].

pyrox does all of this for us, when we give it a solver:

:::{dropdown} Code: the same with pyrox, and no table in memory

```python
# today (pyrox-gp)
# the same solve without ever storing A, and log|A| from random probes
solver = px.matfree_solver(
    rank=400, preconditioner="rpcholesky", rtol=1e-4, atol=0.0, key=jr.key(0)
)
sea_solver = px.GPPrior(kernel, where, solver=solver, matrix_free=True, jitter=0.0)
# today (pyrox-gp)
score_solver = sea_solver.log_marginal(y, jnp.asarray(noise_var))
map_solver = sea_solver.condition(y, jnp.asarray(noise_var)).predict_mean(grid)
print(f"score {score_solver:.2f}, {off(map_solver):.4f} cm off")
```
:::

It returns a map that is equal to the exact one to four decimals, and a score of −11,004.9 instead of −10,997.8. So the solve is exact for all practical purposes, and the score is off by 7 nats because of the random probes. That is 0.06 % of the score. But to choose between two kernels we look at the **difference** of their scores, and 7 nats is enough to change our mind. Use the same probes for both (the same key), or more of them.

## What we gave up, and what we know about it

- **What stays:** the model, the posterior and the error bars that belong to them. More steps always bring us back to the exact answer.
- **What we gave up:** some digits, and a score without randomness.
- **Who tells us:** the residual, at every step and for free.
- **What it costs:** each step still looks at all pairs, so the time grows like $N^2$, although the memory only grows like $N$. Every error bar needs a solve of its own. In our box this is slower than the exact factor (2.6 seconds against 0.35), and it only starts to pay when the table no longer fits.

If $N^2$ is still too much, we have to stop looking at all pairs. This changes the model, and it is the subject of [the next part](#gp-approx-simpler).
