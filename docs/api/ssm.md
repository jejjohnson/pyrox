# SSM API

`pyrox-ssm` is the package whose inference recurses in time: [pyrox-gp](gp.md) solves over all N points at once, [pyrox-lgm](lgm.md) solves one sparse precision, and `pyrox_ssm` runs a filter and smoother over the time axis. It holds the Markov-GP track (moved from pyrox-gp; the old `pyrox_gp` names raise an `ImportError` naming their new home) and re-exports gaussx's SDE kernels. Its likelihoods are any `pyrox.likelihoods.Likelihood` (the pyrox-gp ones work unchanged) and its sparse guides any `pyrox.likelihoods.Guide` with `predict` and `kl_divergence`.

## State-space (SDE) kernels

Stationary 1-D kernels expressed as linear time-invariant SDEs. Once in
state-space form, GP inference on a 1-D grid reduces to Kalman filtering
in ``O(N d^3)`` instead of ``O(N^3)`` Cholesky. The protocol exposes
``sde_params() -> (F, L, H, Q_c, P_inf)`` and ``discretise(dt) -> (A_k, Q_k)``
for downstream Kalman / RTS use.

```python
import jax.numpy as jnp
from pyrox_ssm import (
    ConstantSDE, CosineSDE, MaternSDE, PeriodicSDE,
    ProductSDE, QuasiPeriodicSDE, RBFSDE, SumSDE,
)

# Primitive kernels
matern = MaternSDE(variance=1.0, lengthscale=0.5, order=1)  # nu = 3/2
cos    = CosineSDE(variance=1.0, frequency=2.0)
const  = ConstantSDE(variance=0.3)
per    = PeriodicSDE(variance=1.0, lengthscale=1.0, period=2.0, n_harmonics=7)
rbf    = RBFSDE(variance=1.0, lengthscale=0.5, order=4)     # variance 1.7 % too large

# Composition: trend + offset
trend = SumSDE((matern, const))                   # state dim = 2 + 1 = 3

# Composition: damped oscillation (Matern x Cosine)
damped = ProductSDE(matern, cos)                  # state dim = 2 * 2 = 4

# Quasi-periodic (Matern x Periodic) — convenience wrapper around ProductSDE
qp = QuasiPeriodicSDE(matern, per)                # state dim = 2 * 15 = 30
```

### Non-stationary priors

Every kernel above is stationary: the process is started in its
stationary distribution, so the filter seeds from `P_inf` and
`sde_autocovariance` reports `K(tau)`.

[`IntegratedWienerSDE`][pyrox_ssm.IntegratedWienerSDE] is not. At
`order=1` it is the *local linear trend* — smooth, and linear unless the
data push back, with no lengthscale to choose — and its marginal
variance grows without bound, so there is no `P_inf` at all. It reports
`stationary = False` and `sde_params().P_inf = None`, and the filter
starts from an explicit initial covariance instead:

```python
import jax.numpy as jnp
from pyrox_ssm import IntegratedWienerSDE, MarkovGPPrior

trend = IntegratedWienerSDE(diffusion=1e-4)       # state = [level, slope]
prior = MarkovGPPrior(trend, times)               # diffuse default P_0
# ... or state what is known before the first observation:
prior = MarkovGPPrior(trend, times, init_cov=jnp.diag(jnp.array([1e2, 1.0])))
```

Filtering, smoothing, prediction and the site-based non-Gaussian
strategies all work; the *dense* paths ([`log_prob`][pyrox_ssm.MarkovGPPrior.log_prob]
and [`markov_gp_sample`][pyrox_ssm.markov_gp_sample]) raise, because
`K_ij = H exp(F |t_i - t_j|) P_inf H^T` is a function of the lag alone,
while a non-stationary covariance depends on both times.

A `SumSDE` may mix the two — a trend plus a stationary seasonal — and
starts from the block-diagonal of its components' initial covariances.

### Settings that switch on a date

[`ChangePointSDE`][pyrox_ssm.ChangePointSDE] uses one kernel before a date and another after it: a sensor is replaced, or the storm season begins. The state runs through the date without a jump, so the path stays continuous, and the date is an ordinary parameter. Its log marginal has a kink where the date passes a reading, so start the fit from a few dates.

```python
import jax.numpy as jnp
from pyrox_ssm import ChangePointSDE, MarkovGPPrior, MaternSDE

calm = MaternSDE(variance=0.2, lengthscale=10.0, order=1)
stormy = MaternSDE(variance=2.0, lengthscale=1.5, order=1)
kernel = ChangePointSDE((calm, stormy), change_points=jnp.array([100.0]))
prior = MarkovGPPrior(kernel, times)
```

The regimes need states of one meaning, such as Matérn kernels of one `order`. `MarkovGPPrior` with any likelihood, `NoisyMarkovGPPrior`, `WeightedMarkovGPPrior` and the shared part of `SharedPlusSiteMarkovGPPrior` take it. The paths that need a covariance of the lag alone raise: the dense ones, `WindowedMarkovGPPrior`, `SpaceTimeMarkovGPPrior`, `InducingStatesPrior` and `SparseMarkovGPPrior`.

### A mean driven by a measured input

[`ForcedMean`][pyrox_ssm.ForcedMean] sends a known input, such as the wind, through the drift of the kernel itself, so that the mean remembers the input for as long as the residuals remember themselves. The only new parameter is the gain:

```python
kernel = MaternSDE(variance, memory, order=0)
mean = pss.ForcedMean(kernel, wind_times, gain * wind)
pss.markov_gp_factor("y", pss.MarkovGPPrior(kernel, times, mean_fn=mean), y, noise_var)
```

It is the `mean_fn` of a prior over one record; its docstring shows the wrapper for several outputs or sites.

::: pyrox_ssm.SDEKernel
::: pyrox_ssm.SDEParams
::: pyrox_ssm.MaternSDE
::: pyrox_ssm.ConstantSDE
::: pyrox_ssm.CosineSDE
::: pyrox_ssm.PeriodicSDE
::: pyrox_ssm.IntegratedWienerSDE
::: pyrox_ssm.ChangePointSDE
::: pyrox_ssm.ForcedMean
::: pyrox_ssm.SumSDE
::: pyrox_ssm.ProductSDE
::: pyrox_ssm.QuasiPeriodicSDE
::: pyrox_ssm.RBFSDE

## Linear-Gaussian state-space models

`LinearGaussianSSMPrior` is the general Gaussian state-space model, given directly by its transitions `A_k`, observation matrices `H_k`, process and observation noise covariances `Q_k` and `R_k`, an initial state `N(m_0, P_0)` and an optional known observation offset `b_k`, so that `x_k = A_k x_{k-1} + eta_k` and `y_k = H_k x_k + b_k + eps_k` for `k = 1, …, T`. Use it when the dynamics are known as matrices rather than as a GP kernel: a local-level model, a multi-output state, a discretised physical model whose matrices carry priors. It follows the `gaussx_infer.kalman_filter` convention of predicting before every update, so `y[0]` is scored against `A_1 x_0`; set `transition[0] = I` and `process_noise[0] = 0` to observe the initial state itself.

Observations are `(T, M)` (a flat `(T,)` series is accepted when `M = 1`), and every method takes a `mask=` either per step, `(T,)`, or per entry, `(T, M)`; a masked entry is marginalised out exactly and may hold `NaN`. `log_marginal`, `smooth` and `condition` give the prediction-error log marginal and the RTS-smoothed state moments, and `lgssm_factor` adds the log marginal to a NumPyro model:

```python
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss

def local_level(y, mask):
    T = y.shape[0]
    q = numpyro.sample("q", dist.LogNormal(-2.0, 1.0))
    r = numpyro.sample("r", dist.LogNormal(-1.0, 1.0))
    prior = pss.LinearGaussianSSMPrior(
        transition=jnp.ones((T, 1, 1)), obs_model=jnp.eye(1),
        process_noise=q * jnp.ones((T, 1, 1)), obs_noise=r * jnp.eye(1),
        init_mean=jnp.zeros(1), init_cov=10.0 * jnp.eye(1),
    )
    pss.lgssm_factor("y", prior, y, mask=mask)
```

`MarkovGPPrior` is its kernel-built special case: [`as_lgssm(noise_var)`][pyrox_ssm.MarkovGPPrior.as_lgssm] returns the kernel's discretised transitions over the time grid (with a leading zero step, so `A_1 = I` and `Q_1 = 0`), `H`, `R_k = noise_var + obs_noise_floor`, `m_0 = 0`, `P_0 = initial_covariance()` and the offset `b_k = mean_fn(t_k)`. `MarkovGPPrior`'s filtering and smoothing run through this model, so the two agree bit for bit.

After `condition(y, mask=mask)`, [`predict()`][pyrox_ssm.ConditionedLinearGaussianSSM.predict] returns each channel's posterior mean `H_k m_{k|T} + b_k` and variance `diag(H_k P_{k|T} H_kᵀ)` at every step, `(T, M)` each, and `include_noise=True` adds `diag(R_k)` for the band a new observation should fall in. The model is indexed by step, so to forecast or fill a gap, extend the matrices over the extra steps and mask them.

`cond.sample(key, n_paths)` draws whole state paths $x_{1:T}$ from the posterior by backward sampling (`gaussx_infer.rts_sample`), shaped `(S, T, D)`, for any quantity of several steps that the marginals cannot give (a maximum, a run length, a sum); `prior.sample(key, n)` simulates `(x, y)` from the model itself.

::: pyrox_ssm.LinearGaussianSSMPrior
::: pyrox_ssm.ConditionedLinearGaussianSSM
::: pyrox_ssm.lgssm_factor

## Nonlinear state-space models

`nonlinear_ssm_factor` scores a series under nonlinear dynamics `x_k = f(x_{k-1}) + eta_k` and observations `y_k = h(x_k) + eps_k` with `gaussx_infer.nonlinear_kalman_filter`, adds its log likelihood to the NumPyro model and returns the `gaussx_infer.FilterState`; the gaussx integrator picks the filter (`TaylorIntegrator` for the EKF, `UnscentedIntegrator` for the UKF and the default, `CubatureIntegrator` for the CKF, `GaussHermiteIntegrator`, `MonteCarloIntegrator`). The log likelihood is gaussx's moment-matched surrogate, exact only when `f` and `h` are affine, and the time convention and the `mask=` are those of `LinearGaussianSSMPrior`:

```python
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss

def log_emission(y):  # x_k = a x_{k-1} + eta_k,  y_k = exp(x_k) + eps_k
    a = numpyro.sample("a", dist.Uniform(-1.0, 1.0))
    pss.nonlinear_ssm_factor(
        "y", lambda x: a * x, jnp.exp, 0.1 * jnp.eye(1), 0.05 * jnp.eye(1),
        y, jnp.zeros(1), jnp.eye(1),
    )
```

`NonlinearGaussianSSMPrior` holds the same model, `(f, h, Q, R, m_0, P_0)` and the integrator, as a prior, as `LinearGaussianSSMPrior` does for the linear case: `filter`, `log_marginal` (the value the factor registers), `smooth`, which runs `gaussx_infer.nonlinear_rts_smoother` with the same integrator, and `condition`. The `ConditionedNonlinearGaussianSSM` it returns holds the smoothed states and gives `predict()`, each channel's mean and variance at every step, pushed through `h` by the integrator (`include_noise=True` adds `diag(R_k)`). The factor builds this prior, so the two cannot drift apart. With affine `f` and `h` every deterministic integrator reproduces `LinearGaussianSSMPrior`.

```python
prior = pss.NonlinearGaussianSSMPrior(
    lambda x: 0.8 * x, jnp.exp, 0.1 * jnp.eye(1), 0.05 * jnp.eye(1), jnp.zeros(1), jnp.eye(1)
)
posterior = prior.condition(y, mask=mask)
states, state_covs = posterior.smoothed_means, posterior.smoothed_covs   # (T, D), (T, D, D)
mean, var = posterior.predict(include_noise=True)                         # (T, M) each
```

::: pyrox_ssm.NonlinearGaussianSSMPrior
::: pyrox_ssm.ConditionedNonlinearGaussianSSM
::: pyrox_ssm.nonlinear_ssm_factor

## Markov GP — Kalman / RTS workflow

`MarkovGPPrior` consumes any [`SDEKernel`][pyrox_ssm.SDEKernel] over a sorted
1-D grid and gives `O(N d^3)` marginal likelihood (forward Kalman filter)
and posterior smoothing (backward RTS), where `d` is the SDE state
dimension. Use it for temporal GP regression / forecasting when the
training grid lives on a single time axis. Predictions at arbitrary
test times — including forecasting, backcasting, and within-window
interpolation — re-run the filter+smoother over the merged grid with the
test points masked out of the update step.

```python
import jax.numpy as jnp
from pyrox_ssm import MaternSDE, MarkovGPPrior, markov_gp_factor

times = jnp.linspace(0.0, 5.0, 200)
y     = jnp.sin(times) + 0.05 * jnp.cos(7.0 * times)

prior = MarkovGPPrior(
    MaternSDE(variance=1.0, lengthscale=0.5, order=1),  # Matern-3/2
    times,
)
log_marg = prior.log_marginal(y, jnp.asarray(0.01))     # Kalman forward
cond     = prior.condition(y, jnp.asarray(0.01))        # filter + RTS smoother
mean, var = cond.predict(jnp.linspace(-0.5, 6.0, 50))   # arbitrary test times
```

Inside a NumPyro model, swap `gp_factor` for `markov_gp_factor`:

```python
import jax.numpy as jnp
import numpyro
from numpyro import distributions as dist
from pyrox_ssm import MarkovGPPrior, MaternSDE, markov_gp_factor

def temporal_model(times, y):
    sigma2 = numpyro.sample("variance",  dist.LogNormal(0.0, 1.0))
    ell    = numpyro.sample("lengthscale", dist.LogNormal(0.0, 1.0))
    sde    = MaternSDE(variance=sigma2, lengthscale=ell, order=1)
    prior  = MarkovGPPrior(sde, times)
    markov_gp_factor("obs", prior, y, jnp.array(0.01))
```

For non-Gaussian likelihoods on the Markov path, see the
[Markov non-Gaussian strategies](#non-gaussian-inference-markov) below;
for inducing-grid scalability, the [sparse Markov GP](#sparse-markov-gp).

::: pyrox_ssm.MarkovGPPrior
::: pyrox_ssm.ConditionedMarkovGP
::: pyrox_ssm.markov_gp_factor
::: pyrox_ssm.markov_gp_sample

### Joint draws from any fitted model

Every `Conditioned…` result has `sample`, which draws whole paths. A season's total, the longest dry spell and the date of a maximum depend on how the errors at different times move together, and the variances of `predict` don't hold that. Models that hold a time grid take `sample(key, n_paths, t_star)` and draw on their grid without `t_star`. The sparse, inducing-state and windowed models take the times first, `sample(key, t_star, n_paths)`.

| Result | What `sample` returns |
| --- | --- |
| `ConditionedMarkovGP`, `ConditionedNonGaussMarkovGP`, `ConditionedSparseMarkovGP`, `ConditionedInducingStates`, `ConditionedWindowedMarkovGP` | paths of $f$, `(n_paths, M)` |
| `ConditionedMarkovGPSites` | paths of every site, `(n_paths, S, M)` |
| `ConditionedSharedPlusSiteMarkovGP` | the shared signal `(n_paths, M)` and the sites' own `(n_paths, M, S)`, drawn together |
| `ConditionedWeightedMarkovGP` | paths of every mixed GP, `(n_paths, M, J)` |
| `ConditionedNoisyMarkovGP` | the signal and the log noise variance, `(n_paths, M)` each |
| `ConditionedSpaceTimeMarkovGP` | maps of the part that the features hold, `(n_paths, M, L)` |
| `ConditionedLinearGaussianSSM`, `ConditionedNonlinearGaussianSSM` | paths of the state, `(n_paths, T, D)` |

### Averages over time windows

Many records are averages: a daily-mean mooring temperature, an 8-day chlorophyll composite. Putting an average at the middle of its window, as `MarkovGPPrior` has to, biases the lengthscale and the noise upwards once the window is not short against the lengthscale. `WindowedMarkovGPPrior` uses each average as what it is,

$$
y_n = \frac{1}{b_n - a_n} \int_{a_n}^{b_n} \big( \mu(t) + f(t) \big)\, \mathrm{d}t + \varepsilon_n,
$$

exactly and in time linear in the number of windows. The state carries one running integral per sensor. It is reset where a window opens and observed where it closes:

```
time        t1      t2      t3      t4      t5
sensor 1    |--y1---|--y2---|--y3---|--y4---|      daily means
sensor 2    |-------------y5----------------|      composite
z1          reset   y,reset y,reset y,reset y
z2          reset     .       .       .     y
```

```python
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss

days = jnp.arange(16.0)
weeks = jnp.array([0.0, 8.0])
starts = jnp.concatenate([days, weeks])                # daily means, then
ends = jnp.concatenate([days + 1, weeks + 8])          # 8-day composites
sensor = jnp.array([0] * 16 + [1] * 2)

def model(y):
    ell = numpyro.sample("lengthscale", dist.LogNormal(1.5, 0.5))
    noise = numpyro.sample("noise", dist.HalfNormal(0.1).expand([2]))
    sde = pss.MaternSDE(variance=1.0, lengthscale=ell, order=1)
    prior = pss.WindowedMarkovGPPrior(sde, starts, ends, sensor)
    pss.windowed_markov_gp_factor("y", prior, y, noise)

prior = pss.WindowedMarkovGPPrior(pss.MaternSDE(1.0, 4.0, order=1), starts, ends, sensor)
cond = prior.condition(y, jnp.array([0.05, 0.01]))
mean, var = cond.predict(jnp.linspace(0.0, 16.0, 100))          # the process itself
mean, var = cond.predict_windows(days[:-4], days[:-4] + 5)      # its 5-day averages
```

The windows of one sensor may touch but not overlap; give overlapping windows of one instrument two sensor indices. The state grows by one per sensor and the cost with its cube, so this is not for more than about ten sensors. The window edges must be concrete arrays, so close over them in a jitted function. The notebook [Daily means and 8-day composites](../markov-gp-window-averages/) shows what goes wrong when averages are treated as points, and how long a window can be before it matters.

::: pyrox_ssm.WindowedMarkovGPPrior
::: pyrox_ssm.ConditionedWindowedMarkovGP
::: pyrox_ssm.windowed_markov_gp_factor

### Latent paths from whitened innovations

When the latent path has to be sampled, as under a Bernoulli or Poisson likelihood with NUTS or SVI, `markov_gp_sample` builds the dense `N × N` Gram and pays an `O(N^3)` Cholesky per evaluation. `markov_gp_innovations_sample` samples standard normal innovations `eps` of shape `(N, d)` as the one site `f"{name}_eps"` instead and records the path `f`, built by `markov_gp_from_innovations` with a scan over the kernel's discretisation, as the deterministic site `name`. That costs `O(N d^3)`, works for non-stationary kernels such as `IntegratedWienerSDE`, and is the whitened, non-centred parameterisation NUTS prefers. Keep `markov_gp_sample` for short series of a stationary kernel. The `sqrt=` option chooses the square roots of the process noise: `"cholesky"` (the default, with a small jitter) or `"eigh"`, which also handles a process noise that is only positive semi-definite, as at closely spaced times.

```python
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss

def bernoulli_model(times, y):
    ell = numpyro.sample("lengthscale", dist.LogNormal(0.0, 1.0))
    prior = pss.MarkovGPPrior(pss.MaternSDE(1.0, ell, order=1), times)
    f = pss.markov_gp_innovations_sample("f", prior)               # (N,)
    numpyro.sample("y", dist.Bernoulli(logits=f), obs=y)
```

::: pyrox_ssm.markov_gp_from_innovations
::: pyrox_ssm.markov_gp_innovations_sample

### Ragged sites

Every method that reads observations (`filter`, `smooth`, `log_marginal`, `condition`, `condition_nongauss`, `markov_gp_factor`, each non-Gaussian strategy's `fit`, `sparse_markov_elbo` and `sparse_markov_factor`) takes an optional boolean `mask=` of the observations' shape. A masked step runs the Kalman predict only, so it adds nothing to the log marginal, and its observation is replaced before any arithmetic, so a `NaN` placeholder there reaches neither the value nor the gradient. `mask=None` is the unmasked result, bit for bit.

Sites observed on different days become one vmapped factor with `pad_sites`, which pads each series after its last observation (at its median spacing, so the padded times stay strictly increasing) and returns the mask. Padding after the last observation adds predict-only steps, so each site's log marginal is unchanged:

```python
import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss

t, y, mask = pss.pad_sites(times_per_site, y_per_site)           # (S, N) each

def site_log_marginal(ell_s, t_s, y_s, m_s):
    sde = pss.MaternSDE(variance=1.0, lengthscale=ell_s, order=1)
    return pss.MarkovGPPrior(sde, t_s).log_marginal(y_s, jnp.asarray(0.01), mask=m_s)

def pooled_model(t, y, mask):
    mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
    with numpyro.plate("site", t.shape[0]):
        ell = numpyro.sample("lengthscale", dist.LogNormal(mu, 0.5))  # (S,)
    numpyro.factor("y", jax.vmap(site_log_marginal)(ell, t, y, mask).sum())
```

`markov_gp_sites_factor` writes that factor in one call. It takes one kernel whose array leaves carry the leading site axis (a scalar leaf is shared by every site), the `(S, N)` arrays from `pad_sites`, and a shared or per-site noise variance:

```python
def pooled_model(t, y, mask):
    mu = numpyro.sample("mu", dist.Normal(0.0, 1.0))
    with numpyro.plate("site", t.shape[0]):
        ell = numpyro.sample("lengthscale", dist.LogNormal(mu, 0.5))  # (S,)
    kernel = pss.MaternSDE(variance=1.0, lengthscale=ell, order=1)
    pss.markov_gp_sites_factor("y", kernel, t, y, jnp.asarray(0.01), mask=mask)
```

The factor registers `MarkovGPSitesPrior(kernel, t, mask=mask).log_marginal(y, noise_var)`. After a fit, build that prior with the fitted kernel to predict every site at once: `condition(y, noise_var)` runs each site's filter and smoother, and the `ConditionedMarkovGPSites` it returns gives `predict(t_star)`, each site's mean and variance shaped `(S, M)`, at the same `(M,)` times for every site or at an `(S, M)` row per site. A mean function follows the kernel's rule: a plain function is shared, and an `eqx.Module` mean whose array leaves carry the leading `(S,)` axis gives each site its own mean:

```python
prior = pss.MarkovGPSitesPrior(kernel, t, mask=mask)
mean, var = prior.condition(y, jnp.asarray(0.01)).predict(t_star)   # (S, M) each
```

Per-site hyperparameters drawn around a population value with an unknown spread give NUTS a funnel when the spread is small. `noncentred_log_normal` samples a standard normal `f"{name}_z"` per site under the plate and records `exp(loc + scale * z)` as the deterministic site `name`:

```python
with numpyro.plate("site", t.shape[0]):
    ell = pss.noncentred_log_normal("lengthscale", ell_loc, ell_scale)  # (S,)
```

::: pyrox_ssm.pad_sites
::: pyrox_ssm.MarkovGPSitesPrior
::: pyrox_ssm.ConditionedMarkovGPSites
::: pyrox_ssm.markov_gp_sites_factor
::: pyrox_ssm.noncentred_log_normal

### A shared GP plus one GP per site

When the sites share a regional signal, `y_s(t) = g(t) + h_s(t) + eps_s(t)` with one shared GP `g` and an independent GP `h_s` per site is one linear-Gaussian SSM on the merged grid of all site times: `SharedPlusSiteMarkovGPPrior.from_sites` merges the ragged series (`NaN` and a `(T, S)` mask where a site was not observed), `as_lgssm` builds the block-diagonal transitions and the observation rows `H[s] = (H_g, 0, …, H_h at block s, …, 0)`, `log_marginal` is the exact log marginal of the observed pairs, which `shared_plus_site_factor` adds to a NumPyro model, and `decompose` splits the smoothed means into `E[g | y]` and `E[h_s | y]`. The site kernel's hyperparameters are pooled (scalar leaves) or per site (leaves with a leading axis of length `S`), and each pass costs `O(T D^3)` with `D = d_g + S d_h`, so it suits a few dozen sites:

```python
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss

shared = pss.MaternSDE(variance=1.0, lengthscale=30.0, order=1)
site = pss.MaternSDE(variance=jnp.full(S, 0.3), lengthscale=5.0, order=1)  # per-site variance
model, y_grid = pss.SharedPlusSiteMarkovGPPrior.from_sites(shared, site, times_per_site, y_per_site)

def regional_model(y_grid):
    noise_var = numpyro.sample("noise_var", dist.LogNormal(-3.0, 1.0))
    pss.shared_plus_site_factor("y", model, y_grid, noise_var)

g_mean, h_mean = model.decompose(y_grid, jnp.asarray(0.05))         # (T,), (T, S)
```

`decompose(..., return_var=True)` also returns the marginal variances `V[g | y]` and `V[h_s | y]` from the same smoother pass. The two parts are correlated a posteriori, so their variances do not add to that of `g + h_s`. A known per-site mean, such as a station climatology, goes in as `mean_fn`, a callable from the `(T,)` grid to `(T, S)` means. It is the observation offset of `as_lgssm`, so the model fits raw readings and its log marginal equals that of the anomalies `y - mean`. A `ConstantSDE` term in the site kernel instead integrates an unknown level out.

To predict at times no site observed, such as a gap or a forecast, condition once and call `predict`, which adds the test times to the grid as unobserved rows:

```python
cond = model.condition(y_grid, jnp.asarray(0.05))
g_mean, h_mean, g_var, h_var = cond.predict(t_star)                   # (M,), (M, S), (M,), (M, S)
```

`from_sites` takes the union of the site times with `jnp.unique`, so it needs concrete times. Inside `jax.jit` or a NumPyro model under NUTS, build the grid and mask once outside and construct the model with `SharedPlusSiteMarkovGPPrior(shared, site, times, mask)` from the sampled kernels.

::: pyrox_ssm.SharedPlusSiteMarkovGPPrior
::: pyrox_ssm.ConditionedSharedPlusSiteMarkovGP
::: pyrox_ssm.shared_plus_site_factor

### Known mixes of independent GPs

`WeightedMarkovGPPrior` covers the general case: each output is a known mix of independent Markov GPs, `y_i(t) = sum_j C(t)[i, j] g_j(t) + eps_i(t)`, and the weights may change with time. The weights hold what is known, and the GPs what drifts. In a tide gauge record the weights are the cosine and sine of the tidal phase, and the two GPs are the slow amplitudes of the tide, which change with the stratification:

```python
phase = omega * times
weights = jnp.stack([jnp.cos(phase), jnp.sin(phase)], axis=-1)[:, None]   # (T, 1, 2)
slow = pss.MaternSDE(variance=1.0, lengthscale=30.0, order=1)             # 30 days

prior = pss.WeightedMarkovGPPrior((slow, slow), times, weights)
cond = prior.condition(y[:, None], noise_var, mask=~jnp.isnan(y))
amplitude, _ = cond.predict_latents(t_star)                               # (S, 2)
```

`predict(t_star, weights)` maps the GPs through any weights, so with weights that are functions of space it predicts at new places. Each pass costs `O(T (D^3 + M^3))`, with `D` the sum of the state sizes and `M` the number of outputs.

::: pyrox_ssm.WeightedMarkovGPPrior
::: pyrox_ssm.ConditionedWeightedMarkovGP
::: pyrox_ssm.weighted_markov_gp_factor

### Noise that changes with time

The scatter of a record often changes: rough seas, a dirty sensor, fewer looks per cell. `NoisyMarkovGPPrior` gives the log of the noise variance its own Markov GP, `y_k = f(t_k) + eps_k` with `eps_k ~ N(0, exp(g(t_k)))`. `condition` alternates two Kalman smoothers, one for the signal and one for the log noise, until they settle, and returns a bound on the evidence to fit the hyperparameters with:

```python
signal = pss.MarkovGPPrior(pss.MaternSDE(1.0, 2.0, order=1), times)
log_noise = pss.MarkovGPPrior(                        # typical noise variance e^-2
    pss.MaternSDE(1.0, 10.0, order=1), times, mean_fn=lambda t: jnp.full_like(t, -2.0)
)
cond = pss.NoisyMarkovGPPrior(signal, log_noise).condition(y, mask=~jnp.isnan(y))
mean, var = cond.predict(t_star, include_noise=True)  # narrow when calm, wide when rough
log_var, _ = cond.predict_noise(t_star)
```

The fit treats the signal and the noise as independent given the readings, so both are a little too certain.

::: pyrox_ssm.NoisyMarkovGPPrior
::: pyrox_ssm.ConditionedNoisyMarkovGP
::: pyrox_ssm.noisy_markov_gp_factor

### Maps over space and time

A year of satellite tracks has too many readings for an exact GP. `SpaceTimeMarkovGPPrior` takes a product kernel, `k_s(s, s') k_t(t, t')`, holds the field at each time by a few features of space, and carries their amplitudes from pass to pass with a Kalman filter:

```
pass 1        pass 2        pass 3            readings along each track
  |             |             |
 w(t1) ------> w(t2) ------> w(t3)            Q amplitudes, moved by k_t
  |             |             |
 map(t1)       map(t2)       map(t3)          phi(s)' w(t), at any place s
```

`PlaceFeatures(space_kernel, places)` holds the field by its values at chosen places, and `space_kernel(A, B)` is any function that returns a Gram matrix, so a pyrox-gp kernel fits. Sines on a box, or any other features, go through the same class:

```python
prior = pss.SpaceTimeMarkovGPPrior(
    pss.MaternSDE(1.0, 10.0, order=1),        # memory of 10 days
    days, tracks,                             # (T,), (T, P, 2), padded with a mask
    pss.PlaceFeatures(space_kernel, places),  # (Q, 2)
    space_variance, mask=mask,
)
bound = prior.log_marginal_bound(y, noise_var)               # to fit with
mean, var = prior.condition(y, noise_var).predict(t_star, grid)   # (M, L) maps
```

The features leave out part of the variance between the places. `predict` adds it back and the bound pays for it, so the bound says when there are enough places; about half a lengthscale between them holds a smooth field. One pass costs `O(T ((Q d)^3 + P Q^2))`. The bound stores no covariances, while predictions hold `T (Q d)^2` numbers at a time.

::: pyrox_ssm.SpaceTimeMarkovGPPrior
::: pyrox_ssm.ConditionedSpaceTimeMarkovGP
::: pyrox_ssm.PlaceFeatures
::: pyrox_ssm.space_time_markov_gp_factor

## Normalizing Kalman Filter

`NormalizingKalmanPrior` wraps a `pyrox_gauss.LGSSM` (or `pyrox_gauss.MaskedLGSSM`)
base and an optional per-timestep observation warp into the same
model surface: exact collapsed marginal via `log_marginal`, NumPyro
registration via `normalizing_kalman_factor`, and observation-space
predictive moments via `predict` (RTS smoothing followed by a
Gauss-Hermite pushforward through the warp — the mean is `E[G(z)]`,
not `G(E[z])`).

`pyrox_ssm.flows` needs the `flows` extra (`pip install 'pyrox-ssm[flows]'`),
which brings `flowjax` and, for a non-`None` `warp`, `gauss_flows`; the
unwarped model (`warp=None`) needs no `gauss_flows` at runtime. Because the warp acts on observations,
the log-det term is independent of the latent state, the Kalman
recursion stays exact, and none of the non-Gaussian Markov strategies
below are involved.

```python
import jax.numpy as jnp
import numpyro
from numpyro import distributions as dist
from pyrox_gauss import LGSSM
from pyrox_ssm.flows import NormalizingKalmanPrior, normalizing_kalman_factor

def nkf_model(y, warp=None, mask=None):
    T, M = y.shape
    log_q = numpyro.sample("log_q", dist.Normal(0.0, 1.0).expand([M]).to_event(1))
    log_r = numpyro.sample("log_r", dist.Normal(0.0, 1.0).expand([M]).to_event(1))
    base = LGSSM(0.9 * jnp.eye(M), jnp.eye(M),
                 jnp.diag(jnp.exp(jnp.asarray(log_q))),
                 jnp.diag(jnp.exp(jnp.asarray(log_r))),
                 jnp.zeros(M), jnp.eye(M), n_steps=T)
    prior = NormalizingKalmanPrior(base, warp=warp)
    normalizing_kalman_factor("nkf", prior, y, mask)
```

After fitting, `prior.condition(y, mask)` filters once and returns the `ConditionedNormalizingKalman`, whose `predict(n_ahead=..., order=...)` gives the observation-space mean and variance on the training grid and `n_ahead` steps beyond it, pushed through the warp by Gauss-Hermite quadrature. Calling `predict` again, for a forecast after an in-sample fit, runs no second filter. `NormalizingKalmanPrior.predict(y, mask, ...)` is deprecated and returns the same numbers with a `DeprecationWarning`.

::: pyrox_ssm.flows.NormalizingKalmanPrior
::: pyrox_ssm.flows.ConditionedNormalizingKalman
::: pyrox_ssm.flows.normalizing_kalman_factor

## Ensemble Kalman log likelihood

`ensemble_factor` adds the ensemble Kalman log likelihood of a filterax assimilation run (`filterax.differentiable_assimilate`) to a NumPyro model, for models whose state is too large for a moment filter. The initial ensemble is data, drawn once outside the model, and only deterministic square-root filters are accepted, so the log density is deterministic and smooth in the parameters. It is biased, the bias shrinking as the ensemble grows, so report the ensemble size with any result. Fit it with SVI or MAP by default, with NUTS for a small set of parameters, and with filterax's ensemble Kalman inversion when the model cannot be differentiated.

`pyrox_ssm.ensemble` needs the `ensemble` extra (`pip install 'pyrox-ssm[ensemble]'`), which installs filterax.

::: pyrox_ssm.ensemble.ensemble_factor

`particle_factor` adds the log-evidence of a filterax particle filter (`filterax.smc.particle_filter`) to a NumPyro model, for state-space models whose likelihood is non-Gaussian or whose posterior is multimodal. The filter's random numbers are fixed by a key, so the factor is a deterministic function of the parameters that SVI, an optimiser or NUTS can use; it is one realisation of a noisy estimate, so the posterior is not exact for a finite number of particles. For exact posterior samples use `filterax.smc.pmmh`. It lives in `pyrox_ssm.particle`, behind the same `ensemble` extra.

::: pyrox_ssm.particle.particle_factor

## Non-Gaussian inference (Markov)

The Markov-aware counterparts of pyrox-gp's site-based strategies
([GP API](gp.md#non-gaussian-inference-strategies)): same
diagonal-site math, but the global posterior recomputation runs through
the Kalman filter / RTS smoother in `O(N d^3)` instead of a dense
`O(N^3)` solve. Each `fit(prior, likelihood, y)` returns a
`ConditionedNonGaussMarkovGP` with the same `predict` API as the
Gaussian-likelihood `ConditionedMarkovGP`. `PosteriorLinearizationMarkov` and
`ExpectationPropagationMarkov` take the same `integrator` as their dense twins;
expectation propagation accepts only a `gaussx_infer.GaussHermiteIntegrator`.

Each strategy runs its site updates on `argminax.solve.site_fixed_point`, the site loop pyrox-gp's posterior linearisation and EP share, and reports the evidence as the Kalman marginal of its sites plus `gaussx_infer.site_evidence_correction`, a Laplace-type number at the posterior mean (`ExpectationPropagationMarkov(evidence="ep")` reports EP's own evidence, from the cavity normalisers, instead), so a fit and its `log_marginal_approx` trace under `jax.jit` and differentiate with respect to the kernel hyperparameters (the `adjoint` field). `LaplaceMarkovInference` differentiates through the iterations that ran by default, and the other strategies use the implicit function theorem at the fixed point, `markov_implicit_adjoint`; the `adjoint` attribute of `LaplaceMarkovInference` sets out the trade-off. `converged` and `n_iter` are arrays, traced under `jit`; the gradient is that of a fixed point only when `converged` is true. `markov_laplace_factor` adds the approximate evidence to a NumPyro model, so NUTS or SVI can run over the hyperparameters with the latent path marginalised out; `reject_unconverged=True` makes the factor `-inf` where the fit did not converge.

```python
import numpyro
import numpyro.distributions as dist
import pyrox_ssm as pss

def model(times, y, likelihood):
    variance = numpyro.sample("variance", dist.LogNormal(0.0, 1.0))
    lengthscale = numpyro.sample("lengthscale", dist.LogNormal(0.0, 1.0))
    prior = pss.MarkovGPPrior(pss.MaternSDE(variance, lengthscale, order=1), times)
    pss.markov_laplace_factor(
        "y", prior, likelihood, y,
        strategy=pss.LaplaceMarkovInference(), reject_unconverged=True,
    )
```

::: pyrox_ssm.LaplaceMarkovInference
::: pyrox_ssm.GaussNewtonMarkovInference
::: pyrox_ssm.PosteriorLinearizationMarkov
::: pyrox_ssm.ExpectationPropagationMarkov
::: pyrox_ssm.ConditionedNonGaussMarkovGP
::: pyrox_ssm.markov_laplace_factor
::: pyrox_ssm.markov_implicit_adjoint

## Sparse Markov GP

Sparse variational GP over an SDE kernel and an inducing *time* grid:
the variational family lives on the inducing times while predictions
exploit the Markov structure between them.

Fit a guide over the inducing values with `sparse_markov_factor` or `sparse_markov_elbo`, then [`prior.condition(guide)`][pyrox_ssm.SparseMarkovGPPrior.condition] returns the `ConditionedSparseMarkovGP`, whose `predict(t_star)` gives the SVGP predictive mean and variance at any times. The observations are already summarised in the guide, so `condition` takes the guide rather than `y`.

::: pyrox_ssm.SparseMarkovGPPrior
::: pyrox_ssm.ConditionedSparseMarkovGP
::: pyrox_ssm.sparse_markov_elbo
::: pyrox_ssm.sparse_markov_factor

### Inducing states

`SparseMarkovGPPrior` keeps the *values* at the inducing times, so its cost grows like the cube of their number. `InducingStatesPrior` keeps the whole state there. A reading then depends only on the two states around it, and the cost is linear in the readings and in the states. It needs no guide: [`prior.condition(likelihood, times, y)`][pyrox_ssm.InducingStatesPrior.condition] finds the best Gaussian over the states, in one pass for Gaussian noise and by natural-gradient steps for any other likelihood. [Tutorial 10.6](https://jejjohnson.github.io/pyrox/gp-inducing-states/) builds it step by step and says when the plain filter is better.

With an inducing time at every reading, nothing is lost to the states, and the bound is that of the full variational Gaussian posterior of the Markov GP. So plain variational inference for a non-Gaussian record needs no class of its own: pass `Z = times`. It costs $O(N d^3)$ per step, like the filter.

::: pyrox_ssm.InducingStatesPrior
::: pyrox_ssm.ConditionedInducingStates
::: pyrox_ssm.inducing_states_factor
