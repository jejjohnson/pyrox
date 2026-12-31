# pyrox-xtreme

> Extreme value theory for JAX — NumPyro-native EVT distributions, temporal / spatial / spatiotemporal point processes, and xarray-native extremes extraction.

Built on [JAX](https://github.com/jax-ml/jax), [NumPyro](https://github.com/pyro-ppl/numpyro), [equinox](https://github.com/patrick-kidger/equinox), and [xarray](https://github.com/pydata/xarray).

**New here?** Start with the [Vision](https://github.com/jejjohnson/pyrox/blob/main/design_docs/pyrox-xtreme/vision.md) to understand why pyrox-xtreme exists. The [Architecture](https://github.com/jejjohnson/pyrox/blob/main/design_docs/pyrox-xtreme/architecture.md) design doc is a draft roadmap — it sketches where the library is headed, not the current module layout; the [API reference](https://jejjohnson.github.io/pyrox/reference/xtreme/) reflects what ships today.

## Installation

pyrox-xtreme is not on PyPI yet. Install it from its subdirectory of the pyrox repository with [uv](https://docs.astral.sh/uv/); it does not pull in `pyrox`:

```bash
uv add "pyrox-xtreme @ git+https://github.com/jejjohnson/pyrox.git#subdirectory=packages/pyrox-xtreme"
```

The `[threshold]` extra adds scikit-learn for the quantile-regression thresholds.

## Quickstart

```python
import jax.random as jr
import numpyro
import numpyro.distributions as dist
from numpyro.infer import MCMC, NUTS

import pyrox_xtreme

# NumPyro-native EVT distributions
gev = pyrox_xtreme.GeneralizedExtremeValueDistribution(
    loc=30.0, scale=2.0, concentration=0.1
)
maxima = gev.sample(jr.key(0), (100,))
z100 = gev.return_level(100)  # 100-year return level

# Bayesian inference with NUTS
def model(y):
    loc = numpyro.sample("loc", dist.Normal(30.0, 10.0))
    scale = numpyro.sample("scale", dist.LogNormal(0.0, 1.0))
    conc = numpyro.sample("concentration", dist.Normal(0.0, 0.3))
    numpyro.sample(
        "obs",
        pyrox_xtreme.GeneralizedExtremeValueDistribution(loc, scale, conc),
        obs=y,
    )

mcmc = MCMC(NUTS(model), num_warmup=1000, num_samples=1000)
mcmc.run(jr.key(1), maxima)
```

Extraction utilities stay in xarray — coordinates and metadata are preserved:

```python
import pyrox_xtreme.extraction as xtx

# da: any xr.DataArray with a "time" dimension, e.g. daily station temperatures
annual_max = xtx.temporal_block_maxima(da, freq="YE")
threshold = xtx.quantile_threshold(da, quantile=0.95)
peaks = xtx.decluster_runs(da, threshold=threshold)
```

## Tutorials

[Extremes and events](extremes-and-events.md) is the contents page of the series, from one station's hottest day to fires in space and time, on real records. Some good places to start:

- **The whole path once**: [Seville's hottest day](#xev-hottest-day).
- **The largest of each year**: [the three types](#xev-three-types), [maximum likelihood](#xev-likelihood) and [priors on the shape](#xev-shape-prior).
- **Everything above a line**: [the GPD](#xev-gpd), [picking the threshold](#xev-picking-threshold) and [a threshold that moves](#xev-quantile-regression).
- **A climate that changes**: [a linear trend](#xev-linear-trend), [P-splines](#xev-splines), [the warming of the globe](#xev-warming) and [a neural ODE](#xev-neural-ode).
- **Many stations**: [a hierarchical GEV](#xev-pooling), [a GP on the location](#xev-gp-location) and [return-level maps](#xev-level-maps).
- **Events in time**: [Poisson](#xev-homogeneous-poisson), [with a season](#xev-seasonal-poisson), [renewal](#xev-renewal), [Hawkes](#xev-hawkes), [with sizes](#xev-marks) and [with events that you miss](#xev-detection).
- **Events in space**: [are they random?](#xev-randomness), [covariates](#xev-covariates), [space and time](#xev-space-time-rate) and [aftershocks](#xev-etas).

Two notebooks outside the series: [a latent ODE for irregular Poisson processes](notebooks/latent_ode_ipp.ipynb), with its encoder built step by step, and [station data from Copernicus](tutorials/spatial_extremes/00_data/00_cds_insitu_iberia.ipynb).

## Links

- [API reference](https://jejjohnson.github.io/pyrox/reference/xtreme/)
- [Design docs](https://github.com/jejjohnson/pyrox/blob/main/design_docs/pyrox-xtreme/design_overview.md)
- [Interop](interop.md)
- [Changelog](https://github.com/jejjohnson/pyrox/blob/main/packages/pyrox-xtreme/CHANGELOG.md)
- [Source](https://github.com/jejjohnson/pyrox/tree/main/packages/pyrox-xtreme)
