# Save a fit, check it, and use two instruments

Three questions come up in almost every project with a Gaussian process (GP), and the tutorials only touch on them. How do I know that the fit is done? How do I keep it for tomorrow? And how do I put two instruments in one fit?

We use one example for all three. A thermometer on a mooring measured the water temperature 600 times in 90 days, and its random error is 0.1 °C. We made the data ourselves, so we know the right answer: a slow wave and a faster, weaker one.

```python
import pickle

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro.distributions as dist
import optax
import pyrox_gp as px

jax.config.update("jax_enable_x64", True)


def truth(day):
    # temperature minus its average, in °C
    return jnp.sin(day / 4.0) + 0.4 * jnp.sin(day / 1.3)


days = jnp.sort(jr.uniform(jr.key(0), (600,), maxval=90.0))
X = days[:, None]
y = truth(days) + 0.1 * jr.normal(jr.key(1), (600,))
```

(howto-done)=
## Is my fit done?

A sparse GP describes the 600 readings through a few inducing points, here moments spread over the 90 days. We train it on its score, a lower bound on the log evidence $\log p(\mathbf{y})$. Two different things can be unfinished: the training itself, and the number of inducing points.

So we keep the score and the settings at every step, and at the end we ask for a report.

```python
def prior_at(settings, Z):
    kernel = px.Matern(
        nu=2.5,
        init_lengthscale=jnp.exp(settings["lengthscale"]),
        init_variance=jnp.exp(settings["variance"]),
    )
    return px.SparseGPPrior(kernel, Z=Z)


def fit(Z, steps=200):
    optimiser = optax.adam(0.05)

    def loss(settings):
        noise_var = jnp.exp(settings["noise_var"])
        return -prior_at(settings, Z).log_marginal_bound(X, y, noise_var)

    def step(carry, _):
        settings, state = carry
        value, slope = jax.value_and_grad(loss)(settings)
        change, state = optimiser.update(slope, state)
        record = {"score": -value, **jax.tree.map(jnp.exp, settings)}
        return (optax.apply_updates(settings, change), state), record

    # 3 days, 1 °C², 0.1 °C²
    start = {
        "lengthscale": jnp.log(3.0),
        "variance": jnp.log(1.0),
        "noise_var": jnp.log(0.1),
    }
    carry = (start, optimiser.init(start))
    (settings, _), history = jax.lax.scan(step, carry, None, steps)
    return settings, history


rows = {}
for num_inducing in (20, 40, 80, 160):
    Z = jnp.linspace(0.0, 90.0, num_inducing)[:, None]
    settings, history = fit(Z)
    noise_var = jnp.exp(settings["noise_var"])
    report = prior_at(settings, Z).inducing_report(X, y, noise_var)
    rows[num_inducing] = {
        "last 20 steps": float(history["score"][-1] - history["score"][-20]),
        "lengthscale": float(history["lengthscale"][-1]),
        "noise": float(jnp.sqrt(noise_var)),
        "lower": float(report.lower),
        "upper": float(report.upper),
        "trace gap": float(report.trace_gap),
    }
```

| Inducing points | Gain in the last 20 steps | Lengthscale (days) | Noise (°C) | Lower bound | Upper bound | Trace gap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0.012 | 7.8 | 0.28 | -135.4 | 149.4 | 10.4 |
| 40 | 0.007 | 6.8 | 0.11 | 375.7 | 665.8 | 19.7 |
| 80 | 0.000 | 5.2 | 0.10 | 395.7 | 603.7 | 1.5 |
| 160 | 0.000 | 4.9 | 0.10 | 397.4 | 433.6 | 0.1 |

Read the table in this order.

1. **Has the training stopped?** In every row, the last 20 steps gained less than 0.02 in the score. If yours still climbs, or if a setting still drifts in `history`, train for longer first.
2. **Are there enough inducing points?** Look at the trace gap. It is the part of the prior that the inducing points can't see, counted in units of the noise. Below about 1, more points change little. Here 20 and 40 points are too few, 80 are nearly enough, and 160 are enough.
3. **Is the noise believable?** With 20 points the model says that the thermometer errs by 0.28 °C. The true error is 0.1 °C. The fast wave didn't fit between the points, so the model called it noise.

The first row is the dangerous one: its training has stopped, its settings are steady, and it is wrong. Only the report shows it. The upper bound is looser than the lower one, so use it as a warning and not as an estimate.

(howto-save)=
## How do I keep it for tomorrow?

A fitted GP holds only arrays and plain settings, so Python's `pickle` can write it. It doesn't need the model or the readings to predict again.

```python
fitted = prior_at(settings, Z).condition_exact(X, y, noise_var)
places = jnp.array([[10.0], [45.5]])
mean, variance = fitted.predict(places)

stored = pickle.dumps(fitted)
again = pickle.loads(stored)
assert jnp.allclose(again.predict(places)[0], mean, atol=1e-12)
```

Only open a pickle that you trust, because it can run code. It also needs about the same versions of the libraries. For a file that holds nothing but numbers, use `eqx.tree_serialise_leaves("map.eqx", fitted)`, and read it into a GP of the same shape with `eqx.tree_deserialise_leaves("map.eqx", like)`.

To serve a map on a GPU, fit in float64 and predict in float32. The factors are already computed, so little is lost: here the two agree to better than 0.0001 °C.

```python
def to_float32(leaf):
    return leaf.astype(jnp.float32) if eqx.is_inexact_array(leaf) else leaf


light = jax.tree.map(to_float32, fitted)
light_mean, _ = light.predict(places.astype(jnp.float32))
assert jnp.allclose(light_mean, mean, atol=1e-4)
```

If you sample the settings with NUTS instead, check first that all of them have a prior. NUTS leaves the others at their start value and doesn't say so. `pyrox.inference.unsampled_params(model, x, y)` lists them.

(howto-instruments)=
## How do I put two instruments in one fit?

Now the battery of the mooring fails on day 45. A ship keeps coming by and lowers a bucket, 80 times in the 90 days. The bucket is worse: its error is about 0.3 °C, and now and then it is far off, because it stood in the sun.

Both see the same water, so there is one GP. Only the noise differs. The argument `data=` carries one row per reading to the likelihood, and here it says which instrument made it. The bucket gets a Student-t distribution, which forgives a reading that is far off.

```python
bucket_days = jnp.sort(jr.uniform(jr.key(2), (80,), maxval=90.0))
bucket_y = truth(bucket_days) + 0.3 * jr.t(jr.key(3), 3.0, (80,))
alive = days < 45.0

all_X = jnp.concatenate([days[alive], bucket_days])[:, None]
all_y = jnp.concatenate([y[alive], bucket_y])
is_bucket = jnp.arange(len(all_y)) >= alive.sum()


def reading(temperature, theta, data):
    # a Student-t with a million degrees of freedom is a normal
    freedom = jnp.where(data["is_bucket"], 3.0, 1e6)
    error = jnp.where(data["is_bucket"], 0.3, 0.1)
    return dist.StudentT(freedom, temperature, error)


likelihood = px.DistLikelihood(reading)
kernel = px.Matern(
    nu=2.5,
    init_lengthscale=jnp.exp(settings["lengthscale"]),
    init_variance=jnp.exp(settings["variance"]),
)
```

Does the bucket help? We hide every fifth bucket reading and compare three fits: the mooring alone, both instruments, and both with every reading treated as if it came from the mooring. The score is the log density of the hidden readings, and higher is better. `predictive_log_density` computes it with the same likelihood.

```python
hidden = is_bucket & (jnp.arange(len(all_y)) % 5 == 0)
fits = {
    "mooring only": (~is_bucket, is_bucket),
    "both": (~hidden, is_bucket),
    "both, one kind of error": (~hidden, jnp.zeros_like(is_bucket)),
}
late = jnp.linspace(50.0, 90.0, 200)[:, None]

scores = {}
for name, (used, label) in fits.items():
    posterior = px.GPPrior(kernel, all_X[used]).condition_nongauss(
        likelihood,
        all_y[used],
        strategy=px.LaplaceInference(damping=0.3, max_iter=200),
        data={"is_bucket": label[used]},
    )
    assert posterior.converged
    f_mean, f_var = posterior.predict(all_X[hidden])
    density = px.predictive_log_density(
        likelihood,
        all_y[hidden],
        f_mean,
        f_var,
        data={"is_bucket": is_bucket[hidden]},
    )
    error = posterior.predict(late)[0] - truth(late[:, 0])
    scores[name] = {
        "density": float(density.mean()),
        "error": float(jnp.sqrt(jnp.mean(error**2))),
    }
```

| Fit | Score on hidden readings | Error after day 50 (°C) |
| --- | ---: | ---: |
| mooring only | -0.67 | 0.82 |
| both | -0.41 | 0.30 |
| both, one kind of error | -0.47 | 0.37 |

The bucket is a poor instrument, and yet after day 50 it brings the error of the map from 0.82 °C down to 0.30 °C. It helps a little less when the model trusts it like the mooring, because the few bad readings then bend the curve.

:::{note}
A Student-t distribution makes the fit harder. The default steps of `LaplaceInference` overshoot here and end with an error of 3 °C, and `posterior.converged` is then `False`. So we take smaller steps (`damping=0.3`), and the code stops if a fit has not converged. Check it in your own fits too.
:::

For two instruments with normal errors you need none of this: give `GPPrior.condition` one noise variance per reading, and the answer is exact.

