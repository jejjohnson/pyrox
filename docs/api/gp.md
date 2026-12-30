# GP API

The full GP stack: kernel *math functions*, concrete `Parameterized`
kernel classes, model-facing entry points (`GPPrior`, `ConditionedGP`,
`gp_factor`, `gp_sample`), sparse variational GPs with inter-domain
inducing features, variational guides and likelihoods, non-Gaussian
inference strategies (Laplace, Gauss-Newton, EP, posterior
linearization, quasi-Newton), pathwise (Matheron)
posterior samplers, and multi-output kernels.
Scalable matrix construction and solver strategies (numerically stable
assembly, implicit operators, batched matvec,
Cholesky / CG / BBMM / LSMR / SLQ) live in
[`gaussx`](https://github.com/jejjohnson/gaussx).

Temporal GPs on a 1-D time grid (the SDE kernels, `MarkovGPPrior`, the
Kalman-based non-Gaussian and sparse Markov strategies, the normalizing
Kalman filter) live in pyrox-ssm: see the [SSM API](ssm.md).

!!! note "Split with gaussx"
    pyrox owns the kernel *function* side — closed-form math primitives
    readable in a dozen lines — plus the NumPyro-aware model shell
    (`GPPrior`, `gp_factor`, `gp_sample`). `gaussx` owns every piece of
    linear algebra: stable matrix construction, solver strategies, and
    the underlying `MultivariateNormal` distribution. The model entry
    points accept any `gaussx_linalg.AbstractSolverStrategy` (default
    `gaussx_linalg.DenseSolver()`).

## Model entry points

```python
import jax.numpy as jnp
import numpyro
from pyrox_gp import GPPrior, RBF, gp_factor, gp_sample

def regression_model(X, y):
    """Collapsed Gaussian-likelihood GP regression."""
    kernel = RBF()
    prior = GPPrior(kernel=kernel, X=X)
    gp_factor("obs", prior, y, noise_var=jnp.array(0.05))


def latent_model(X):
    """Latent-function GP for non-conjugate likelihoods."""
    kernel = RBF()
    prior = GPPrior(kernel=kernel, X=X)
    f = gp_sample("f", prior)
    # ... attach any likelihood to f here, e.g. Bernoulli or Poisson.
```

`prior.log_marginal(y, noise_var)` returns the collapsed log marginal likelihood that `gp_factor` registers, for use outside a NumPyro model (an optimiser's loss, a model comparison). `gp_factor` takes any prior that has it, with the prior's own arguments: `MultiOutputGPPrior.log_marginal(Y, noise_var)` is Kronecker-exact where the Gram allows, and `OILMMGPPrior.log_marginal(Y, noise_var)` is exact at the projected cost under isotropic noise. The earlier names `mo_gp_factor` and `oilmm_factor` still work, with a `DeprecationWarning`.

For a non-Gaussian likelihood, `gp_laplace_factor(name, prior, likelihood, y)` registers the Laplace approximate evidence instead, the `log_marginal_approx` of a `LaplaceInference` (or `GaussNewtonInference`) fit. The mode is implicitly differentiable, so NUTS or SVI can run over the kernel hyperparameters with the latent function marginalised, as `pyrox_ssm.markov_laplace_factor` does on a Markov prior.

The conditioned results (`ConditionedGP`, `ConditionedMultiOutputGP`, `ConditionedOILMMGP`) predict the latent function by default; `predict(X_star, include_noise=True)` adds the noise variance they were conditioned on, for a band on a new observation.

### Averages, draws and parts

The error of an average depends on how the errors at the test points move together, so it can't be computed from the variance at each point. Which method gives it depends on the question and on the number of test points $T$:

| You want | Use | It holds |
| --- | --- | --- |
| the mean over a basin, or another sum, with its error | `posterior.predict_linear(X_star, weights)`, one row of weights per sum | $J (N + T)$ numbers for $J$ sums |
| joint draws, or the whole covariance | `posterior.sample(key, X_star, n, joint=True)`, `posterior.predict_joint(X_star)` | $T^2$ numbers, 800 MB for 10,000 points in float64 |
| joint draws over a large map | `PathwiseSampler(posterior)`, whose prior part is approximate | one number per point and draw |

`sample` without `joint=` still draws every point on its own, with a `DeprecationWarning`: the next minor release draws jointly. `ConditionedSparseGP`, `ConditionedMultiOutputGP` and, for `sample`, `ConditionedOILMMGP` have the same methods.

For a kernel that is a sum, `posterior.predict_component(X_star, 0)` gives the mean and variance of its first term (the trend in `trend + season`), and `posterior.predict_components(X_star, cov=True)` gives every term with the covariances between them. Two terms with similar length scales can't be told apart: each then has a large variance, and their sum a small one.

### Missing, new and held-out readings

- **Missing.** `mask=` on `condition`, `log_marginal`, `gp_factor` and their multi-output versions is `True` where a reading exists. The result is that of the observed readings alone, and the arrays keep their shape for `jit` and `vmap`. The missing values may be NaN. If shapes don't matter, drop the rows instead, which is faster.
- **New.** `posterior.condition_on(X_new, y_new, noise_new)` adds readings to the Cholesky factor in $O(N^2 J)$. With `prior.condition(y, noise, capacity=n_max)` the arrays have their final size from the start, so it works inside `jit` and `lax.scan`. The hyperparameters stay as they were.
- **Held out.** `posterior.loo(blocks)` predicts every block of readings, such as one satellite pass, from the other blocks, without fitting again. `gp_loo_factor` registers the score as an objective. Leave out what will be missing in use.
- **Unequal.** `noise_var` can hold one variance per reading, also with `matrix_free=True`.

### Other exact and nearly exact priors

For readings on a grid with holes (satellite images under clouds, sensors that fail now and then), `KroneckerGPPrior(kernels, axes, mask, solver=...)` takes one kernel per axis and a mask. An iterative solver then multiplies with the small matrix of each axis and never writes out the covariance of the readings, and `condition(y, noise_var)` gives the exact posterior in every cell: `mean_on_grid()` and `sample_on_grid(key, n_samples)`.

For many scattered readings in two or three dimensions, `VecchiaGPPrior(kernel, X, neighbors)` lets each reading depend on a few earlier ones only. It is a simpler model than `GPPrior`, whose score is a sum of small solves with no iterative solver. Order the readings with `gaussx_linalg.maximin_ordering` and find the neighbours with `gaussx_linalg.vecchia_neighbors` first; `condition(y, noise_var)` then gives `predict(X_star)` place by place and joint draws with `sample(key, X_star, n_samples)`.

For many scattered readings, `VIFGPPrior(kernel, X, Z, neighbors)` uses inducing points `Z` for the large scale and a few neighbours of each reading for what they miss, noise included. No neighbours gives FITC, no inducing points gives the Vecchia approximation. `log_marginal`, `condition` and `gp_factor` work as for `GPPrior`. The neighbours stay fixed while you fit; `refresh_neighbors(prior, noise_var=...)` chooses them again at the current settings.

For more readings than one exact GP can take, or a field whose character changes over the map, `Windows.tile(places, width, margin=..., key=...)` cuts the map into squares and `LocalGP(kernel, X, windows, noise_var)` solves one small GP in each. The margin says how far a window borrows readings from its neighbours. `fit(y)` gives each window its own settings, `smooth_settings(reach)` averages them over the map, and `predict(y, X_star)` puts the windows together, faded at the borders or cut there (`fade=0`). The result is a mean and a variance at each place. The windows share no joint distribution, so `sample` raises. Tutorial [9.6](../gp-local/) explains the choices.

Swap the solver strategy at construction time:

```python
from gaussx_linalg import CGSolver, ComposedSolver, DenseLogdet, DenseSolver
prior = GPPrior(kernel=RBF(), X=X, solver=CGSolver())
# Or compose — CG for solve, dense Cholesky for logdet:
prior = GPPrior(
    kernel=RBF(), X=X,
    solver=ComposedSolver(solve_strategy=CGSolver(), logdet_strategy=DenseLogdet()),
)
```

The solver, the preconditioner and the log-determinant are three separate fields of `GPPrior` (and of `SparseGPPrior`, `MultiOutputGPPrior` and `OILMMGPPrior`), so each can be changed on its own. `GPPrior.solver_strategy()` composes them with gaussx's `compose_solver`, and every quantity of the prior uses the result:

| Quantity | Solve | Log-determinant |
| --- | --- | --- |
| `log_marginal`, `gp_factor`, `log_prob` | yes | yes |
| `condition`, `predict` | yes | no |
| pathwise sampling | yes | no |

```python
import gaussx_infer
import gaussx_linalg

preconditioner = gaussx_linalg.NystromPreconditioner.lazy(rank=300, key=key)
# BBMM with a preconditioner, which its shared pass also uses for the log-determinant
prior = GPPrior(kernel, X, solver=gaussx_linalg.BBMMSolver(num_probes=50), preconditioner=preconditioner, matrix_free=True)
# CG with the preconditioner, plus a separate stochastic log-determinant
prior = GPPrior(kernel, X, solver=gaussx_linalg.CGSolver(rtol=1e-4), preconditioner=preconditioner, logdet=gaussx_linalg.SLQLogdet(num_probes=50), matrix_free=True)
```

`preconditioner` and `logdet` are keyword-only. A combination that cannot work, such as a preconditioner with the default `DenseSolver`, raises `ValueError` at construction, naming the three fields. A stochastic log-determinant without a key reuses its probes at every call, so NUTS then targets a fixed approximation of the posterior; `gaussx_linalg.KeyedSolver` binds a key per step.

For a large exact GP there are two presets, each one call that returns an ordinary gaussx strategy. `matfree_solver` is lineax conjugate gradients preconditioned by a low-rank approximation of $K$ plus a log-determinant through matfree: `logdet="nystrom"` (the default) is gaussx's `NystromLogdet`, the exact log-determinant of a Nyström preconditioner plus stochastic Lanczos quadrature on the preconditioned remainder, and `logdet="slq"` is stochastic Lanczos quadrature on the system itself. The library matfree has no conjugate gradients of its own, so "matfree" means lineax CG plus the matfree-backed log-determinant. `bbmm_solver` is gaussx's `BBMMSolver` with the same preconditioner, whose one batched pass gives both the solve and the log-determinant from probes drawn from the preconditioner. Both read the diagonal from the system with gaussx's `split_diagonal`: the scalar noise of a `matrix_free=True` system, or a diagonal that varies by point, such as site variances or heteroscedastic noise, for which the preconditioner is built by gaussx's per-point shift. `preconditioner="fitc"` is gaussx's `FITCPreconditioner`, the Nyström approximation at `rank` training inputs drawn by the `key` plus the prior variance it misses on the diagonal, so that $P$ matches $A$ there; it reads the kernel part and the diagonal from the system, evaluating only the inducing blocks and the diagonal of a `matrix_free=True` prior. To choose the inducing inputs yourself, pass `gaussx_linalg.FITCPreconditioner.from_kernel(...)` as the prior's `preconditioner`. From gaussx v0.8.4 the gradient of BBMM's log-determinant, and of a `gaussx_linalg.SLQLogdet` given a preconditioner, carries $P$ as a control variate ([gaussx#826](https://github.com/jejjohnson/gaussx/issues/826)). `preconditioned_cg_solver` is a deprecated alias of `matfree_solver` with its old defaults, kept for one release; its `shift=` is used only for a system that is one dense matrix.

Which of these to pick for a given size and kernel, with the errors and times measured on both likelihoods, is the guide [choosing the solver, preconditioner and log-determinant](../gp-solver-choices/).

::: pyrox_gp.GPPrior
::: pyrox_gp.ConditionedGP
::: pyrox_gp.KroneckerGPPrior
::: pyrox_gp.ConditionedKroneckerGP
::: pyrox_gp.VecchiaGPPrior
::: pyrox_gp.ConditionedVecchiaGP
::: pyrox_gp.VIFGPPrior
::: pyrox_gp.ConditionedVIFGP
::: pyrox_gp.refresh_neighbors
::: pyrox_gp.Windows
::: pyrox_gp.LocalGP
::: pyrox_gp.gp_factor
::: pyrox_gp.gp_loo_factor
::: pyrox_gp.gp_laplace_factor
::: pyrox_gp.gp_sample
::: pyrox_gp.matfree_solver
::: pyrox_gp.bbmm_solver
::: pyrox_gp.preconditioned_cg_solver

## Derivatives

The gradient of a GP is a GP, so a `ConditionedGP` also gives the exact
Gaussian posterior over $\nabla f(x_*)$, reusing the cached training solve
(no re-solve). With $\hat K = K(X, X) + (\text{jitter} + \sigma^2) I$,
$\alpha = \hat K^{-1}(y - m(X))$ and
$G(x_*) = \partial_1 K(x_*, X) \in \mathbb{R}^{D \times N}$:

$$
\mathbb{E}[\nabla f(x_*) \mid y] = \nabla m(x_*) + G(x_*)\,\alpha ,
\qquad
\operatorname{Cov}[\nabla f \mid y]
= \nabla_x \nabla_{x'}^\top k(X_*, X_*) - G\,\hat K^{-1} G^\top .
$$

The mean is the derivative of the predictive mean used for sensitivity maps
by Johnson et al. (2020, §3); the covariance follows from the joint Gaussian
of values and derivatives (Solak et al. 2003; Rasmussen & Williams 2006,
§9.4). The derivative cross-covariances are kernellib's `Derivative` /
`DerivativeIndexed` kernels; the solves go through gaussx (triangular solves
with the cached Cholesky factor, or the prior's `solver` on the matrix-free
operator).

```text
k    = freeze(kernel)                          # one draw per call
G    = [Derivative(k, dx=d)(X*, X) for d]      # (D*M, N), kind-major rows
mean = (G @ alpha) as (M, D) + grad m(X*)
G K^-1 G^T = P^T Q                             # P = Q = L^-1 G^T with a factor
cov  = H - P^T Q                               # marginal: (M, D, D) blocks only
```

- `predict_gradient(X_star, cov=...)` returns a `GradientPosterior`
  (`mean`, `cov`); `cov="marginal"` (default) gives the per-point
  `(M, D, D)` blocks, `"full"` the joint `(M, D, M, D)`, `"none"` skips the
  covariance.
- `predict_var_gradient(X_star)` gives $\nabla_x \sigma^2_*(x)$, the
  acquisition gradient for uncertainty sampling.
- `predict_mean_hessian(X_star)` gives $\nabla \nabla^\top \mu_*(x)$,
  `(M, D, D)`.

**Layout.** Internally the derivative rows are *kind-major*, as
`kernellib.derivative_inputs(X_star, values=False)` builds them: row
`d * M + m` is $\partial_d f(x_{*,m})$. The outputs are *point-major*:
`mean[m, d]`, `cov[m, i, j]` (marginal) and `cov[a, i, b, j]` (full).
Flatten the joint with `einx.id("a i b j -> (a i) (b j)", cov)`.

```python
import jax.numpy as jnp
import pyrox_gp as px

cond = px.GPPrior(px.RBF(init_lengthscale=0.5), X).condition(y, jnp.array(0.01))
post = cond.predict_gradient(X_star)            # X_star: (M, D)
sensitivity = jnp.sqrt(jnp.sum(post.mean**2, axis=-1))       # (M,) |E grad f|
std = jnp.sqrt(jnp.diagonal(post.cov, axis1=-2, axis2=-1))   # (M, D)
step = cond.predict_var_gradient(X_star)        # (M, D) uncertainty ascent
```

The kernel must be mean-square differentiable (`RBF`, `RationalQuadratic`,
`Matern(nu >= 1.5)`, `Periodic`); `Matern(nu=0.5)` raises kernellib's
`ValueError`. `predict_mean_hessian` with `Matern(nu=1.5)` is defined only
away from the training inputs.

References: Johnson, Laparra, Pérez-Suay, Mahecha & Camps-Valls (2020),
*Kernel methods and their derivatives: Concept and perspectives for the
earth system sciences*, PLOS ONE 15(10): e0235885,
[doi:10.1371/journal.pone.0235885](https://doi.org/10.1371/journal.pone.0235885);
Solak, Murray-Smith, Leithead, Leith & Rasmussen (2003), *Derivative
observations in Gaussian process models of dynamic systems*, NeurIPS 15;
Rasmussen & Williams (2006), *Gaussian Processes for Machine Learning*, §9.4.

::: pyrox_gp.GradientPosterior

### Observing derivatives

Slopes can also be data: adjoint gradients of a simulator, or geostrophic
velocities, which are the gradient of sea-surface height up to a rotation and a
factor. Each observation is a row `[x, i]` of `kernellib.derivative_inputs`,
with `i = -1` for a value and `i = d` for $\partial_d f$, and the joint
covariance of the rows is
$\operatorname{cov}(\partial_i f(x), \partial_j f(x'))
= \partial^{(1)}_i \partial^{(2)}_j k(x, x')$. `DerivativeIndexed` wraps a kernel
with priors, `derivative_noise` gives each kind of row its own noise variance,
and `derivative_mean` lifts the prior mean, so `GPPrior`, `gp_factor` and
`ConditionedGP` work unchanged.

```python
import kernellib as kl

rows = kl.derivative_inputs(X)                      # X: (N, D) -> (N (D + 1), D + 1)
y = jnp.concatenate([f, df_dx1, df_dx2])            # same order: kind by kind
kernel = px.DerivativeIndexed(px.RBF(init_lengthscale=0.5))
noise_var = px.derivative_noise(rows, 1e-4, 1e-2)   # values, slopes
cond = px.GPPrior(kernel, rows).condition(y, noise_var)
mean, var = cond.predict(kl.derivative_inputs(X_star))   # values, then slopes
grad = cond.predict_gradient(X_star)                # (M, D) and (M, D, D)
```

The dense solve costs $O(N^3 (D + 1)^3)$, so keep $N (D + 1)$ below about 2000.
A noise variance per row needs a dense prior: `matrix_free=True` takes a scalar.
The prior's `jitter` is added to every row, so keep it well below the smaller of
the value variance $\sigma^2$ and the slope variance (for an RBF
$\sigma^2 / \ell^2$).

::: pyrox_gp.DerivativeIndexed
::: pyrox_gp.derivative_noise
::: pyrox_gp.derivative_mean

## Surrogates for Bayesian optimisation

`surrogate_fit(kernel)` returns the `fit(X, y)` that `argminax.bayesopt.BayesOpt` takes. Each call scales the runs to the unit box, standardises the costs, fits the kernel's hyperparameters and the noise by maximising the log marginal likelihood, plus the log density of the priors that the kernel has (BFGS from several lengthscales), and conditions on the kernel frozen at the fit. The `SurrogateGP` it returns has the `predict(X) → (mean, variance)` that argminax's `Surrogate` protocol asks for, in the original units.

```python
import pyrox_gp as px
from argminax.bayesopt import BayesOpt, expected_improvement

loop = BayesOpt(
    fit=px.surrogate_fit(px.Matern(nu=2.5)),
    acquisition=expected_improvement,
    bounds=(lower, upper),
)
result = loop.run(cost, 20, key=key)
```

With few runs and many inputs, give the lengthscales a prior: `dimension_scaled_lengthscale_prior(D)` for the parameters of a simulator, and one in your own units for space and time.

::: pyrox_gp.surrogate_fit
::: pyrox_gp.dimension_scaled_lengthscale_prior
::: pyrox_gp.SurrogateGP

## Concrete kernels

Each `Parameterized` kernel registers its hyperparameters with positivity
constraints where appropriate. Attach priors with `set_prior`, autoguides
with `autoguide`, and flip `set_mode("model" | "guide")`.

`pyrox_gp.Kernel` is `kernellib.AbstractKernel`, so every kernellib kernel, sum,
product and transform also goes straight into the priors on this page.
`frozen()` turns one of the kernels below into the plain kernellib kernel at its
current hyperparameters. [From a kernel to a prior](../kernel-to-prior/)
shows when to use which, and how to choose and check the priors.

::: pyrox_gp.RBF
::: pyrox_gp.Matern
::: pyrox_gp.Periodic
::: pyrox_gp.Periodised
::: pyrox_gp.Linear
::: pyrox_gp.RationalQuadratic
::: pyrox_gp.Polynomial
::: pyrox_gp.Cosine
::: pyrox_gp.ChangePoints
::: pyrox_gp.White
::: pyrox_gp.Constant
::: pyrox_gp.Index
::: pyrox_gp.SpectralMixture

## Inducing-point initialisation

Pick `Z` as a subset of the training inputs. `"rpcholesky"` (the default)
targets the trace error that bounds the SVGP ELBO gap (Burt et al. 2020),
so clusters of rare points still get inducing points.

```python
from pyrox_gp import RBF, SparseGPPrior, init_inducing

kernel = RBF(init_lengthscale=0.3)
Z      = init_inducing(X, 64, kernel=kernel, key=jax.random.key(0))
prior  = SparseGPPrior(kernel=kernel, Z=Z)
```

::: pyrox_gp.init_inducing

## Sparse-GP inducing features (#49)

Inter-domain inducing-feature families used to build scalable sparse GPs
where the inducing-prior covariance ``K_uu`` becomes diagonal. Pass any
of these to `SparseGPPrior` via the ``inducing=`` keyword in
place of a raw point matrix ``Z``. `ProjectedInducingFeatures` is the
exception: weighted sums of the function (a box average, a difference) for
any kernel, with a dense ``K_uu``.

```python
from pyrox_gp import RBF, FourierInducingFeatures, SparseGPPrior

kernel   = RBF(init_lengthscale=0.3, init_variance=1.0)
features = FourierInducingFeatures.init(in_features=1, num_basis_per_dim=64, L=5.0)
prior    = SparseGPPrior(kernel=kernel, inducing=features)   # K_uu is diagonal!
```

::: pyrox_gp.InducingFeatures
::: pyrox_gp.FourierInducingFeatures
::: pyrox_gp.MaternFourierInducingFeatures
::: pyrox_gp.SphericalHarmonicInducingFeatures
::: pyrox_gp.SlepianInducingFeatures
::: pyrox_gp.LaplacianInducingFeatures
::: pyrox_gp.ProjectedInducingFeatures
::: pyrox_gp.KroneckerInducingFeatures
::: pyrox_gp.DecoupledInducingFeatures
::: pyrox_gp.funk_hecke_coefficients

## Sparse GP prior

After fitting a guide over the inducing values (`svgp_factor`, `svgp_elbo` or `ConjugateVI`), `prior.condition(guide)` returns the `ConditionedSparseGP`, whose `predict(X_star)` gives the SVGP predictive mean and variance, mean function included. `MultiOutputSparseGPPrior.condition(guide)` does the same for the multi-output prior, in the `(M, P)` layout, and replaces its deprecated `predict(guide, X_star)`.

With Gaussian noise there is no guide to train: `prior.log_marginal_bound(X, y, noise_var)` is the collapsed bound of Titsias (2009), to maximise over the kernel, the noise and `Z`; `prior.condition_exact(X, y, noise_var)` is the best sparse posterior in closed form; and `prior.inducing_report(X, y, noise_var)` says whether there are enough inducing points.

```python
prior = SparseGPPrior(kernel=kernel, Z=init_inducing(X, 300, kernel=kernel, key=key))
bound = prior.log_marginal_bound(X, y, noise_var)   # train the kernel on this
fitted = prior.condition_exact(X, y, noise_var)     # and predict
report = prior.inducing_report(X, y, noise_var)     # read report.trace_gap first
```

::: pyrox_gp.SparseGPPrior
::: pyrox_gp.InducingReport

::: pyrox_gp.ConditionedSparseGP

## Known features

When the kernel is a sum over known functions (tides, spherical harmonics, random Fourier features, the sines of a Hilbert-space basis), the posterior lives in the space of their weights. `FeatureGPPrior` adds up what it needs to know about the readings file by file, in linear time, and then solves one system of the size of the features.

::: pyrox_gp.FeatureGPPrior
::: pyrox_gp.FeatureStatistics
::: pyrox_gp.ConditionedFeatureGP

## Deep GPs

A `DeepGP` is a stack of layers, each a vector of GPs that share a kernel. A layer is written with inducing inputs (`InducingLayer`) or with random Fourier features (`RandomFeatureLayer`), and the two can be mixed. `ParallelLayer` puts layers side by side, for a kernel per output, and `FunctionLayer` holds a map without error bars, such as a change of coordinates or a network. Any module with the members of `DeepLayer` will do. `DeepGP.propagate` sends points through the inner layers on given standard normal numbers. With fresh numbers for each point these are samples, and `deep_gp_elbo` is a random, unbiased estimate of the bound of [Salimbeni & Deisenroth (2017)](https://arxiv.org/abs/1705.08933). With a few `SigmaPoints` shared by all points the prediction is a finite mixture, and `deep_sigma_point_objective` fits it by maximum likelihood as in [Jankowiak et al. (2020)](https://arxiv.org/abs/2002.09112). This is a model of its own and not a better approximation of the deep GP. `deep_gp_predictive_objective` puts the logarithm outside of the average over random samples instead, which lets the ways through the stack disagree, as they must on either side of a front. `pyrox_nn.DeepVSSGP` is the version of the random-feature stack whose weights and frequencies are NumPyro sample sites.

To fit a stack as one pytree, give it kernels from kernellib: a `Parameterized` kernel such as `pyrox_gp.RBF` loses its registry when `jax.grad` rebuilds it. Positive settings (lengths, variances) need a transform of your own, for example a function that builds the stack from logarithms.

```python
prior = SparseGPPrior(kernellib.RBF(lengthscale=0.5), Z=Z)
inner = InducingLayer.init(prior, out_features=2, linear=jnp.eye(2), scale=1e-2)
deep  = DeepGP([inner, InducingLayer.init(prior, out_features=1)])

loss = lambda deep, key: -deep_gp_elbo(deep, GaussianLikelihood(0.01), X, y, key)
```

`DeepGP.from_data(X, kernels, hidden=[2], num_inducing=100, key=key)` builds such a stack with start values that keep the input. The last layer can have several outputs, with readings of shape `(N, P)`: the outputs share the hidden layers and the noise level.

The random numbers of `propagate` belong to points, so its samples can't be averaged over a map. `DeepPathwiseSampler` draws one function per layer and composes them, by the decoupled rule of [Wilson et al. (2020)](https://arxiv.org/abs/2002.09309). Each draw is a map, and the spread of a sum over it is the error bar of that sum.

```python
maps = DeepPathwiseSampler(deep).sample_paths(key, n_paths=100)
ice  = maps(cells)[..., 0]                       # (100, N_cells)
area = einx.dot("s n, n -> s", ice, cell_area)   # one total per draw
```

::: pyrox_gp.DeepGP
::: pyrox_gp.InducingLayer
::: pyrox_gp.RandomFeatureLayer
::: pyrox_gp.ParallelLayer
::: pyrox_gp.FunctionLayer
::: pyrox_gp.DeepLayer
::: pyrox_gp.SigmaPoints
::: pyrox_gp.DeepPathwiseSampler
::: pyrox_gp.DeepPathwiseFunction
::: pyrox_gp.deep_gp_elbo
::: pyrox_gp.deep_gp_predictive_objective
::: pyrox_gp.deep_sigma_point_objective

## Variational guides

Variational families `q(u)` over the inducing values of a
`SparseGPPrior`. All six expose the same building-block interface —
`sample(key)`, `log_prob(u)`, `kl_divergence(prior_cov)`, and
`predict(K_xz, K_zz_op, K_xx_diag)` — so they swap freely inside the
SVGP ELBO. `WhitenedGuide` parameterizes in whitened coordinates
`u = L_zz v` (the standard choice for stable optimization);
`NaturalGuide` parameterizes in natural form for natural-gradient / CVI
workflows; `DeltaGuide` is a point mass for MAP-style training.
`DecoupledGuide` puts any of them on the first few inducing values and
lets the others move the mean only.

A guide's `solver` is the solver of every solve against $K_{ZZ}$ in `predict` and `kl_divergence` for `FullRankGuide`, `MeanFieldGuide` and `DeltaGuide` ([#560](https://github.com/jejjohnson/pyrox/issues/560)): `predict` forms $B = K_{ZZ}^{-1} K_{ZX}$ from one matrix right-hand side and needs no root, and the KL of the first two is `gaussx_infer.gaussian_kl(..., solver=)` (`DeltaGuide`'s $-\log p(\mathrm{loc})$ already went through `gaussx_infer.gaussian_log_prob` with it). With `solver=None` both keep the Cholesky route, and a diagonal $K_{ZZ}$ of inter-domain features stays $O(M)$; an explicit solver overrides that structure. An iterative solver's tolerance enters the ELBO, since a relative error $\delta$ in $B$ moves each predictive variance by about $\delta k_{nn}$, and its own log-determinant (stochastic Lanczos for CG and BBMM) moves the KL by half its error, so pass `logdet=gaussx_linalg.DenseLogdet()` through `gaussx_linalg.compose_solver` for an exact KL at moderate $M$. `WhitenedGuide` has nothing to choose there: $u = L_{ZZ} v$ needs the Cholesky factor, and its KL is against $\mathcal{N}(0, I)$. `ConjugateVI.step` solves against $K_{ZZ}$ with the prior's `solver` when it sets one.

::: pyrox_gp.FullRankGuide
::: pyrox_gp.MeanFieldGuide
::: pyrox_gp.WhitenedGuide
::: pyrox_gp.NaturalGuide
::: pyrox_gp.DeltaGuide
::: pyrox_gp.DecoupledGuide

## Likelihoods

Observation models for latent-GP workflows. Each maps latent function
values to a summed log-density `log_prob(f, y)`; `DistLikelihood` wraps
any `numpyro.distributions.Distribution` factory for one-off models.

::: pyrox_gp.GaussianLikelihood
::: pyrox_gp.HeteroscedasticGaussianLikelihood
::: pyrox_gp.BernoulliLikelihood
::: pyrox_gp.BinomialLikelihood
::: pyrox_gp.PoissonLikelihood
::: pyrox_gp.NegativeBinomialLikelihood
::: pyrox_gp.SoftmaxLikelihood
::: pyrox_gp.StudentTLikelihood
::: pyrox_gp.DistLikelihood

### Warped readings

`WarpedGPPrior` puts an output flow in front of any prior with a closed-form
marginal likelihood: $y = G(f + \varepsilon)$, so
$\log p(y) = \log p_z(G^{-1}(y)) + \log |\det \partial G^{-1} / \partial y|$.
The noise is inside the warp, and nothing is approximated in the fit. For an
OILMM, `mixing_from_rotation` takes the mixing matrix from a flow's rotation,
which keeps its columns orthonormal while they are fitted. For a bound instead
of an evidence, such as `svgp_elbo`, take the readings and the log-determinant
from `warp_to_base` and add the second to the bound.

::: pyrox_gp.WarpedGPPrior
::: pyrox_gp.ConditionedWarpedGP
::: pyrox_gp.mixing_from_rotation

### A warp in every place

When the inputs are known, each part of a GP can have its own warp:

$$
\mathbf{y}_n = G(\mathbf{W} \mathbf{g}(\mathbf{x}_n) + \boldsymbol{\varepsilon}_n), \qquad
g_q \sim \mathcal{GP}\bigl(0,\; a(\mathbf{x})\, k_q(\phi(\mathbf{x}), \phi(\mathbf{x}'))\, a(\mathbf{x}')\bigr), \qquad
\mathbf{W}^\top \mathbf{W} = \mathbf{I}
$$

| Part | Class | Example at sea |
|---|---|---|
| input warp $\phi$ | `kernellib.Warped`; with a network it is a deep kernel | short scales across a front |
| amplitude $a$ | `kernellib.Modulated` | more variance in the Gulf Stream |
| mixing $\mathbf{W}$ | `OrthogonalMixingGPPrior` | a few EOFs behind many depths |
| output warp $G$ | `WarpedGPPrior` | chlorophyll, which is skewed |

There is no class for all of them, because they nest. The likelihood stays in
closed form, since the noise comes before $G$:

```python
import kernellib as kl
from flowjax.bijections import Exp
from pyrox_gp import GPPrior, OrthogonalMixingGPPrior, WarpedGPPrior


def prior(p):  # p: the parameters that you train
    phi = lambda x: x + p["height"] * jnp.tanh(p["steepness"] * (x - p["front"]))
    amplitude = lambda x: jnp.exp(p["growth"] * x[0])
    kernels = [kl.Modulated(kl.Warped(kl.Matern(ell, 1.0), phi), amplitude) for ell in p["ell"]]
    latents = tuple(GPPrior(k, X) for k in kernels)
    return WarpedGPPrior(OrthogonalMixingGPPrior(latents, W), Exp())


loss = lambda p: -prior(p).log_marginal(Y, p["noise_var"])
```

Leave out what the data can't show. An input warp and an amplitude need several
visits to the same place, or a shape with few parameters. If the inputs are
hidden, use neither: see [hidden inputs](#hidden-inputs-the-bayesian-gp-lvm).

### Warped (transformed-GP) likelihood

Here the noise comes after the warp, $y = G(f) + \varepsilon$, and the fit
needs an ELBO and an integrator.

A transformed Gaussian process (Maronas et al., AISTATS 2021) is an SVGP
whose likelihood composes an elementwise monotone warp `G`; the warp
never appears in the KL term, so every existing inference path composes
with it unchanged. Needs an integrator (Gauss-Hermite recommended) and,
for the smooth recommended warp `MixtureGaussianCDF`, the
`pyrox-gp[flows]` extra.

The warp may also be **input-dependent** (`G_{phi(x)}`) — a
non-stationary process from a stationary kernel. Pass a conditional
bijection (e.g. `gauss_flows_maps.conditioning.Conditioner` wrapping an unconditional
warp); `svgp_elbo` threads the inputs through
`Likelihood.log_prob(f, y, X)` automatically. Cost note: the expected
log-likelihood evaluates the warp at every quadrature node, so a
conditional warp pays `order` conditioner forward passes per point.

Only `svgp_elbo` threads the inputs through. The CVI / natural-gradient
strategies, `pyrox_ssm.sparse_markov_elbo` and the multi-output ELBO do not,
so a conditional warp raises there rather than silently dropping the
condition — use an unconditional warp on those paths.

::: pyrox_gp.WarpedGaussianLikelihood
::: pyrox_gp.warped_predictive_moments

## SVGP inference

The structured SVGP ELBO as a differentiable scalar (`svgp_elbo`), its
NumPyro registration (`svgp_factor`), and the natural-gradient / CVI
update loop (`ConjugateVI`) that exploits the `NaturalGuide`
parameterization for conjugate-style coordinate ascent.

Counts per litre filtered, or retrievals from two instruments, need more than `y` for each reading. Pass such arrays as `data=`, one row per reading, to any of these, to `GPPrior.condition_nongauss` and to `gp_laplace_factor`. An observation model reads them by name:

```python
# y_n | f_n ~ Poisson(a_n exp(f_n)), a_n the area that was swept
likelihood = DistLikelihood(lambda f, theta, d: dist.Poisson(d["area"] * jnp.exp(f)))
elbo = svgp_elbo(prior, guide, likelihood, X, y, data={"area": area}, integrator=rule)
```

With two instruments, one that measures and one that only says yes or no, pick the density per reading. Feed the branch that is not used a harmless value, or its NaN gradient spoils the fit (here `y` is 0 or 1 in one branch and any number in the other, so nothing needs guarding):

```python
class TwoInstruments(dist.Distribution):
    support = dist.constraints.real

    def __init__(self, f, yes_no):
        self.f, self.yes_no = f, yes_no
        super().__init__(jnp.broadcast_shapes(jnp.shape(f), jnp.shape(yes_no)))

    def log_prob(self, y):
        measured = dist.Normal(self.f, 0.1).log_prob(y)
        seen = log_ndtr((2 * y - 1) * self.f)
        return jnp.where(self.yes_no, seen, measured)


likelihood = DistLikelihood(lambda f, theta, d: TwoInstruments(f, d["yes_no"]))
```

`svgp_predictive_objective` takes the same arguments except `mask=` and fits the density of the predictions. Which one? Use `svgp_elbo` for the best mean, to compare kernels, and if the noise has to be that of the instrument. Try the predictive objective when there are too few inducing points for the field and the error bars are part of your product, e.g. wide at a front and narrow in calm water. Then compare the held-out log score of both.

Every bound, `svgp_elbo`, `mo_svgp_elbo`, `deep_gp_elbo` and `pyrox_ssm.sparse_markov_elbo`, takes the same four options, each under one name. `mask=` is `True` where a reading exists, so a satellite track with gaps over land can keep its `NaN` values. `num_data=` is the number of rows of the whole record when `X`, `y` are a random batch of it; rows count whether they were observed or not, so the average over random batches is the full bound. `beta=` weighs the KL term, and `data=` holds the extra arrays per reading. The Cox bound (`cox_elbo`) takes `beta=` and a `mask=` over the events, which marks padding.

For several fields, `mo_svgp_elbo` also takes readings that are of one field each (`output=`), random batches (`num_data=`), and a tuple with one guide per latent function.

::: pyrox_gp.svgp_elbo
::: pyrox_gp.svgp_expected_log_likelihood
::: pyrox_gp.svgp_predictive_objective
::: pyrox_gp.svgp_factor
::: pyrox_gp.ConjugateVI

Which guide `ConjugateVI` should step depends on the kernel. With fixed settings a `NaturalGuide` and a `WhitenedGuide` give the same posterior. If the settings are trained between the steps, with Adam say, use the `WhitenedGuide`: its posterior is over $v = L^{-1} u$, so it follows the prior when the length scale moves, and that of a `NaturalGuide` stays behind.

## Rates of events

Lightning strikes and plume detections are places, not values. `cox_elbo` fits the rate $\lambda(x) = c(x) \, e^{f(x)}$ to the places themselves, without counting them in boxes first. The region comes as cells with weights, area times the share that was watched, so a cell that no satellite saw has weight 0 and says nothing.

```python
# strikes: (N, 2) places, centres: (J, 2) cells of a grid, seen: (J,) share watched
elbo = cox_elbo(prior, guide, strikes, centres, cell_area * seen)  # maximise this

# the map: expected strikes per unit of area, had we watched all the time
mean_f, var_f = prior.condition(guide).predict(centres)
rate, _ = predict_readings(PoissonLikelihood(), mean_f, var_f)
```

The cells must be smaller than the length scale. They only carry the integral, so they can be much coarser than the distance between two strikes.

::: pyrox_gp.cox_elbo
::: pyrox_gp.cox_factor

## Predicting readings

`predict` gives the mean and variance of the field $f$. With a Gaussian likelihood that is nearly the answer. With rain, chlorophyll or counts it isn't: the mean count is not `exp` of the mean of $f$. `predict_readings` averages over $f$, and `predictive_log_density` scores readings that were left out. Both take the two marginals of $f$, so they work with every conditioned GP.

::: pyrox_gp.predict_readings
::: pyrox_gp.predictive_log_density

## Non-Gaussian inference strategies

Site-based Gaussian approximations `q(f) = N(m, V)` of the posterior
under a non-conjugate likelihood. All five strategies share the same
diagonal-site view and differ only in where the per-site curvature
comes from: exact Hessian at the mode (Laplace), PSD-projected
Gauss-Newton curvature, statistical linearization under the cavity
(posterior linearization / CVI), moment matching against the tilted
distribution (EP), or L-BFGS to the MAP with a Laplace covariance at
convergence (quasi-Newton). Each `fit(prior, likelihood, y)` returns a
`ConditionedNonGaussGP` that quacks like `ConditionedGP`.

The Laplace and Gauss-Newton loops run on `argminax.solve.laplace_mode_covariance`, the quasi-Newton one on `optimistix.LBFGS`, and the posterior-linearisation and EP loops, and Newton with `max_step`, on `argminax.solve.site_fixed_point`, so all five fits run under `jax.jit` and `jax.vmap` (over datasets, say) and their `n_iter` and `converged` are arrays. Close over the prior rather than passing it through the transform, since its kernel's priors live in a registry that a rebuilt module loses.

`PosteriorLinearization` and `ExpectationPropagation` build the posterior of their sites with `gaussx_infer.site_posterior` and report `gaussx_infer.site_log_evidence`, the Laplace-type evidence at the posterior mean; `ExpectationPropagation(evidence="ep")` reports EP's own evidence, from the cavity normalisers, instead. They take `solver`, `preconditioner` and `logdet`, and each one left `None` comes from the prior, so they work on a `matrix_free=True` prior with an iterative solver. Unlike Laplace, they need the posterior marginal variances at every iteration, because each cavity removes its site from its marginal: with a dense solver that is one Cholesky of $K + \mathrm{diag}(1 / \Lambda)$ per iteration, and with an iterative one it is $N$ solves per iteration, `batch_size` at a time, so the exact route suits a moderate $N$. For a large $N$ they take the stochastic variances of gaussx's `SitePosterior.variance_and_error` ([gaussx#827](https://github.com/jejjohnson/gaussx/issues/827)), `num_probes` solves per iteration whatever $N$: `variance="stochastic"`, or `variance="auto"` with an iterative solver above $N = 2048$. The `key` of `fit` is then required, and one key serves every iteration, so the update is a fixed function of the sites and `converged` refers to that surrogate. Each estimate is clamped for its cavity to at most $(1 - 10^{-3}) / \lambda_n$, so that every cavity precision stays positive, and to at least $10^{-6} K_{nn}$. The `estimator` defaults to SBPV, which draws from the prior and the sites, on a dense prior, and to SPV, which needs only products with $K$, on a matrix-free one, since SBPV would densify the prior for its draws. SPV is much the noisier: on a 200-point Bernoulli problem with 200 probes its standard error was about 4.7 times the variance it estimates, against 0.67 for SBPV, so it needs many more probes. CG's own log-determinant is stochastic Lanczos, so pass `logdet=gaussx_linalg.DenseLogdet()` beside it for an exact evidence at moderate $N$.

`LaplaceInference` and `GaussNewtonInference` take the same `solver`, `preconditioner` and `logdet`, each falling back to the prior's ([#551](https://github.com/jejjohnson/pyrox/issues/551)). Every Newton step solves against $A = K + \mathrm{diag}(1 / \Lambda)$ through that solver on the prior's own operator, so a `matrix_free=True` prior with CG or BBMM never forms the $N \times N$ kernel matrix, and unlike the cavity loops they need no marginal variances until `q_var` is read. Their `variance`, `estimator`, `num_probes` and `batch_size` mean what they mean for the cavity loops, and only `q_var` uses them: a stochastic `q_var` of a fit given no `key` raises. Give the solver a tolerance at least ten times tighter than the strategy's `tol`; an inner solve that misses its tolerance makes `converged` false, and inside a sampler the solver should be built with `throw=False`. With a stochastic log-determinant the evidence is an estimate whose probes come from the `key` of `fit`, `condition_nongauss` or `gp_laplace_factor`. `QuasiNewtonInference` still raises a `ValueError` on a matrix-free prior, since it whitens its search with a Cholesky root of the kernel matrix.

Every fit keeps its posterior as a `gaussx_infer.SitePosterior` (`site_posterior`), with `q_mean`, `site_nat1` and `site_nat2` read from it, and predicts from its weights with the hyperparameters the fit used: a kernel with priors is drawn once per fit, and `predict` registers no new site (before #551 it drew again). Refit to resample.

### Any other prior, and missing readings

Every strategy but `QuasiNewtonInference` also fits a prior that is not a `GPPrior`. The sites stand in for the readings, with targets $\tilde y_n = \lambda^{(1)}_n / \Lambda_n$ and noise variances $1 / \Lambda_n$, and the prior's own `condition` and `log_marginal` do the rest:

```text
 likelihood ──► sites (λ⁽¹⁾, Λ) ──► prior.condition(ỹ, σ̃²) ──► mean, variance
     ▲                                                            │
     └────────────────────── until they settle ◄──────────────────┘
```

So counts on a map of 10,000 places can use neighbours, and counts on a grid its Kronecker structure:

```python
fit = LaplaceInference().fit(vecchia_prior, PoissonLikelihood(), counts)
mean, var = fit.predict(new_places)
```

| Prior | Laplace, Gauss-Newton | Posterior linearisation, EP |
| --- | --- | --- |
| `VecchiaGPPrior`, `VIFGPPrior` | yes | yes |
| `pyrox_ssm.MarkovGPPrior` | yes | yes |
| `KroneckerGPPrior` | yes | no: they need a variance per reading at every iteration |
| `GPPrior` with `mask=` | yes | yes |

Counts say little each, so they need more neighbours than precise readings do. On 60 counts along a line, the largest gap to the dense fit was about 1 posterior standard deviation with 3 neighbours, 0.5 with 5 and 0.2 with 10.

The result is a `ConditionedSitesGP`, which predicts as the prior's own posterior does. A strategy's `solver`, `preconditioner` and `logdet` replace the prior's where it has them. `max_step` keeps a Newton step from overshooting: no latent value moves more than that many prior standard deviations in one iteration.

::: pyrox_gp.ConditionedSitesGP

::: pyrox_gp.LaplaceInference
::: pyrox_gp.GaussNewtonInference
::: pyrox_gp.PosteriorLinearization
::: pyrox_gp.ExpectationPropagation
::: pyrox_gp.QuasiNewtonInference
::: pyrox_gp.ConditionedNonGaussGP

## Multi-output GPs

Vector-valued GPs via coregionalization: the linear model of
coregionalization (LMC) mixes `Q` independent latent processes through
a learned matrix, the intrinsic coregionalization model (ICM) shares
one latent kernel, and the orthogonal instantaneous linear mixing model
(OILMM) constrains the mixing to be orthogonal so inference decouples
per latent process (the projections delegate to `gaussx_infer.oilmm_project`
/ `gaussx_infer.oilmm_back_project`).

`OILMMGPPrior` takes kernels and builds dense latent GPs. `OrthogonalMixingGPPrior`
takes the latent priors themselves, of any kind and also mixed, so the same
rotation runs on a grid (`KroneckerGPPrior`), with a few neighbours
(`VecchiaGPPrior`) or along time (`pyrox_ssm.MarkovGPPrior`):

```python
from pyrox_gp import OrthogonalMixingGPPrior
from pyrox_ssm import MarkovGPPrior, MaternSDE

# W: (P, Q) with orthonormal columns, such as the leading EOFs of P tide gauges
latents = tuple(MarkovGPPrior(MaternSDE(1.0, ell, order=1), times) for ell in (3.0, 30.0))
prior = OrthogonalMixingGPPrior(latents, W)
prior.log_marginal(Y, noise_var)                      # one Kalman filter per column of W
prior.condition(Y, noise_var).predict(times_star)     # means and variances, (M, P)
```

The rotation needs whole rows. When single outputs are missing at some inputs,
use `MultiOutputGPPrior` or `pyrox_ssm.WeightedMarkovGPPrior`.

::: pyrox_gp.LMCKernel
::: pyrox_gp.ICMKernel
::: pyrox_gp.OILMMKernel
::: pyrox_gp.OrthogonalMixingGPPrior
::: pyrox_gp.ConditionedOrthogonalMixingGP
::: pyrox_gp.MultiOutputInducingVariables
::: pyrox_gp.SharedInducingPoints

## Latent factor

Collapsed latent-factor regression: the linear decoder (mixing matrix)
carries a fixed unit-normal prior and is marginalized analytically, so
the likelihood factorizes only a `Q x Q` capacitance matrix and costs
`O(NQP)` in the output dimension. Contrast the coregionalization
kernels above, which hold the mixing matrix as a concrete array.

::: pyrox_gp.LatentFactorGPPrior
::: pyrox_gp.ConditionedLatentFactorGP
::: pyrox_gp.lfr_model
::: pyrox_gp.lfr_factor
::: pyrox_gp.latent_total_correlation
::: pyrox_gp.latent_init
::: pyrox_gp.collapsed_lfr_log_prob
::: pyrox_gp.decoder_posterior
::: pyrox_gp.lfr_predictive_moments
::: pyrox_gp.warp_to_base
::: pyrox_gp.warped_lfr_log_prob
::: pyrox_gp.warped_decoder_posterior

## Pathwise posterior samplers (#39)

Callable posterior function draws via Matheron's rule. Each sampled
path is a `PathwiseFunction` that evaluates in
``O(N_* · F · D + N_* · N_corr)`` per path — ``N_* · F · D`` for the
RFF prior draw and ``N_* · N_corr`` for the kernel correction against
the ``N_corr`` training (exact) or inducing (decoupled) points — so the
same draw can be reused at arbitrary test sets without rebuilding a
test-set covariance. Standard enabler for Thompson sampling, Bayesian
optimization, and posterior visualization.

```python
from pyrox_gp import (
    RBF,
    GPPrior,
    PathwiseSampler,
    DecoupledPathwiseSampler,
    FullRankGuide,
    SparseGPPrior,
)
import jax
import jax.numpy as jnp

# Exact GP:
posterior = GPPrior(kernel=RBF(), X=X).condition(y, jnp.array(0.05))
paths = PathwiseSampler(posterior, n_features=512).sample_paths(
    jax.random.PRNGKey(0), n_paths=32
)
draws = paths(X_star)            # (32, N_star)

# Sparse / decoupled:
sparse  = SparseGPPrior(kernel=RBF(), Z=Z)
guide   = FullRankGuide.init(Z.shape[0])
paths   = DecoupledPathwiseSampler(sparse, guide).sample_paths(key, n_paths=16)
samples = paths(X_star)
```

Supports every kernel with a spectral sampler in kernellib: ``RBF``, ``Matern``
and ``RationalQuadratic``, with one lengthscale or one per input dimension, from
pyrox or kernellib, and scaled kernels and sums of them. Any other kernel takes
``features=``, a kernellib feature map that suits it, and raises
``NotImplementedError`` without one:

```python
season = PathwiseSampler(posterior, features=kernellib.PeriodicFeatures(12))
```

The sampler fits the map to the model's kernel. ``KroneckerFeatures`` covers
products, ``SphericalHarmonicFeatures`` the globe. Point-inducing ``SparseGPPrior``
only — inducing-feature priors raise at construction.

::: pyrox_gp.PathwiseSampler
::: pyrox_gp.DecoupledPathwiseSampler
::: pyrox_gp.PathwiseFunction

## Predictions at uncertain inputs

A GP's predictive moments at an uncertain input $x \sim \mathcal{N}(\mu_x, \Sigma_x)$ are linear in the kernel expectations $\Psi_0 = \mathbb{E}[k(x, x)]$, $\Psi_1 = \mathbb{E}[k(x, X)]$ and $\Psi_2 = \mathbb{E}[k(X, x) k(x, X)]$; for an exact GP with weights $\alpha = K^{-1} y$ the mean is $\Psi_1^\top \alpha$. These functions take the $\Psi$ statistics from `integrix.expect.kernel_expectations` with any gaussx integration rule (unscented, Gauss–Hermite, cubature, Taylor or Monte Carlo) and cover exact, sparse, dense variational and Bayesian GP-LVM models; `uncertain_gp_predict_mc` samples the input instead and combines the moments by the law of total variance. They moved here from gaussx (gaussx keeps the Gaussian and the rules).

::: pyrox_gp.uncertain_gp_predict
::: pyrox_gp.uncertain_svgp_predict
::: pyrox_gp.uncertain_vgp_predict
::: pyrox_gp.bgplvm_elbo
::: pyrox_gp.uncertain_bgplvm_predict
::: pyrox_gp.uncertain_gp_predict_mc

## Hidden inputs: the Bayesian GP-LVM

`BayesianGPLVM` finds a few numbers $\mathbf{x}_n$ per row that explain all its
outputs, with an error bar for each. For Argo profiles it is the place across the
Antarctic Circumpolar Current.

```python
latents = LatentGuide.init(profiles, 5)                 # more than you expect
model = BayesianGPLVM(kl.RBF(lengthscales, 1.0), latents.mean[:25])
loss = -model.log_marginal(profiles, latents, noise_var)  # train all five

fit = model.condition(profiles, latents, noise_var)
place = fit.infer(new_profiles, mask=top_300_m)         # from the top alone
mean, var = fit.predict(place)                          # all depths
```

What you know about the inputs decides what to do with them:

| The input is | Give it as | Warp it? |
|---|---|---|
| known, such as the time | ``known=`` | yes, `kernellib.Warped` |
| known with an error, a float at 45° S ± 0.3° | `GaussianLatentPrior(reading, 0.3**2)` | yes |
| hidden, but smooth in time | `GPLatentPrior(kernels, times)`; its ``at`` forecasts | no |
| hidden | the default, $\mathcal{N}(\mathbf{0}, \mathbf{I})$ | no: it stretches itself |

The outputs can still be warped (`WarpedGPPrior` around the model) and reduced to
a few patterns (``mixing=``).

Two traps. The bound has several optima, so fit from a few keys of
`LatentGuide.init` and keep the highest bound. And
`RBF`, `Linear` and `Constant` have exact averages for any number of hidden
coordinates, other kernels need an ``integrator=`` above three. The unscented rule
is cheap for many of them, but where the variances are wide its value can lie above
the evidence: fit with it, don't compare models with it.

For batches, readings that are not Gaussian, or an encoder that places new rows
without a search, use `gplvm_elbo`.

::: pyrox_gp.BayesianGPLVM
::: pyrox_gp.ConditionedBayesianGPLVM
::: pyrox_gp.LatentGuide
::: pyrox_gp.LatentPrior
::: pyrox_gp.GaussianLatentPrior
::: pyrox_gp.GPLatentPrior
::: pyrox_gp.gplvm_elbo

## Component protocols

Abstract pyrox-local bases for the orthogonal component stack — the
contracts that the concrete kernels, guides, and likelihoods above
implement. Cubature integrators (Gauss-Hermite,
Monte Carlo) come from `gaussx_infer.AbstractIntegrator` and its concrete
subclasses; solver strategies live in
[`gaussx`](https://github.com/jejjohnson/gaussx).

::: pyrox_gp.Kernel
::: pyrox_gp.Guide
::: pyrox_gp.Likelihood

## Math primitives

The pure JAX kernel functions (`rbf_kernel`, `matern_kernel`, ...) live in
kernellib's functional API: `from kernellib.functional import rbf_kernel`.
Stateless, differentiable, composable — `(Array, ..., hyperparams) -> Gram`.
See the [kernellib documentation](https://github.com/jejjohnson/kernellib)
for the reference.
