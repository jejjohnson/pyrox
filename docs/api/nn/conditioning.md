# Conditioning

A *conditioner* is a layer `(h, c) → y` that transforms an inner activation `h` based on a context vector `c`. The three concrete conditioners (`ConcatConditioner`, `AffineModulation`, `HyperLinear`) live in `gauss_flows_maps.conditioning` and are re-exported here; `pyrox_nn` adds their Bayesian variants, which wrap those cores, and the `ConditionedINR` composite of geonnax wraps any inner network with per-layer conditioning.

## Decision rubric

| Pattern | Use when | Cost | Where it shows up |
|---|---|---|---|
| `ConcatConditioner` | You want a cheap baseline; `cond_dim` is small. | `(C + K) · C + C` per layer | DiffeqMLP-style CNF vector fields |
| `AffineModulation` (`FiLM`) | Feature-wise modulation is enough; you want low generator cost regardless of `cond_dim`. | `2C · K + 2C` per layer | π-GAN, Modulated SIREN, conditional INRs |
| `HyperLinear` | You need the full target weight matrix to depend on `z`; want NIF/MetaSDF. | `K · (C·C_in + C)` per layer | NIF (Pan et al. 2023), MetaSDF, Ha et al. hypernets |

The Bayesian variants put `Normal(0, prior_std)` priors on the **readout** weights only: the generator of `AffineModulation` and `HyperLinear`, the projection of `ConcatConditioner`. An `AffineModulation` core with an MLP trunk keeps the trunk deterministic, and its `gen_W` takes the trunk's width as input size. Posterior cost scales with the *readout* size, not the target network — that's the whole point of Bayesian amortised inference.

## End-to-end use

```python
import jax.random as jr
import jax.numpy as jnp
from pyrox_nn import SIREN, AffineModulation, ConditionedINR, HyperSIREN

key = jr.key(0)

# 1) FiLM-modulate every hidden layer of a SIREN
inner = SIREN.init(2, 32, 1, depth=4, key=key)
wrapped = ConditionedINR.init(
    inner, conditioner_cls=AffineModulation, cond_dim=4, key=key
)
y = wrapped(jnp.ones((10, 2)), jnp.ones((10, 4)))   # (10, 1)

# 2) Full NIF stack — ParameterNet → per-layer HyperLinear → ShapeNet (SIREN)
import equinox as eqx
class IdentityNet(eqx.Module):
    def __call__(self, mu): return mu

nif = HyperSIREN(
    in_features=2, hidden_features=32, out_features=1,
    depth=5, cond_dim=3, parameter_net=IdentityNet(), key=key,
)
y = nif(jnp.ones((10, 2)), jnp.ones((3,)))           # (10, 1)
```

For a hands-on walkthrough see the [Conditional Neural Fields notebook](../../conditioning/).

## Protocol

::: pyrox_nn.AbstractConditioner

## Concrete conditioners

::: pyrox_nn.ConcatConditioner

::: pyrox_nn.AffineModulation

::: pyrox_nn.HyperLinear

## Bayesian variants

::: pyrox_nn.BayesianConcatConditioner

::: pyrox_nn.BayesianAffineModulation

::: pyrox_nn.BayesianHyperLinear

## Spectral hyper-conditioning

`HyperFourierFeatures` is the conditional analogue of `RBFFourierFeatures`: instead of sampling the random Fourier features' `(W, b, lengthscale)` from a fixed prior, a user-supplied parameter network produces them from the context vector. `ConditionedRFFNet` adds a learnable linear readout — the conditional analogue of `RandomKitchenSinks`.

::: pyrox_nn.HyperFourierFeatures

::: pyrox_nn.ConditionedRFFNet

## Composites

::: pyrox_nn.ConditionedINR

::: pyrox_nn.HyperSIREN
