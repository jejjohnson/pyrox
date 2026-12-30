<div align="center">

<img alt="pyrox" src="../../docs/assets/icon.svg" width="120">

# pyrox-flows

**NumPyro bridges for gauss_flows' normalizing flows: a NumPyro distribution as a flowjax base, a flow as a NumPyro distribution, and a flow as a variational guide.**

[![Tests](https://github.com/jejjohnson/pyrox/actions/workflows/ci.yml/badge.svg)](https://github.com/jejjohnson/pyrox/actions/workflows/ci.yml)
[![Lint](https://github.com/jejjohnson/pyrox/actions/workflows/lint.yml/badge.svg)](https://github.com/jejjohnson/pyrox/actions/workflows/lint.yml)
[![Type Check](https://github.com/jejjohnson/pyrox/actions/workflows/typecheck.yml/badge.svg)](https://github.com/jejjohnson/pyrox/actions/workflows/typecheck.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

📖 [Documentation](https://jejjohnson.github.io/pyrox/) ·
📚 [Flows API](https://jejjohnson.github.io/pyrox/reference/flows/)

</div>

---

A normalizing flow is a density $`p_\mathbf{x}(\mathbf{x}) = p_\mathbf{z}(f^{-1}(\mathbf{x})) \, |\det J_{f^{-1}}(\mathbf{x})|`$ with a base density $`p_\mathbf{z}`$ and an invertible map $`f`$. [gauss_flows](https://github.com/jejjohnson/gauss_flows) builds them on [flowjax](https://github.com/danielward27/flowjax), and the stack keeps probabilistic programming in pyrox, so the three places a flow meets NumPyro live here: a NumPyro distribution as the flow's base, the flow as a NumPyro distribution (a prior, a likelihood or a guide), and a NumPyro guide whose posterior is a flow.

```python
# Shapes: D = 2 event dims

import gauss_flows_models as gfm
import numpyro
import numpyro.distributions as dist
import pyrox_flows as pf

# today (pyrox-flows)
# a Gaussianization flow, as in gauss_flows
flow = gfm.flows.gaussianization_flow(key, n_dims=2)

# today (pyrox-flows)
# the flow as a NumPyro likelihood inside a model
def model(y):
    numpyro.sample("y", pf.flow_to_numpyro(flow), obs=y)

# today (pyrox-flows)
# a flow over a NumPyro base distribution
base = pf.NumpyroBase(dist=dist.Normal(0.0, 1.0).expand([2]).to_event(1))
```

None of it is new machinery. `NumpyroBase` and `FlowGuide` moved here from gauss_flows with their signatures and behaviour unchanged, and `flow_to_numpyro` is flowjax's `distribution_to_numpyro` with one addition: NumPyro's handlers pass legacy `uint32[2]` keys and flowjax requires typed ones, so the wrapper converts the key and the site draws under `Predictive`, `seed` and `MCMC`. It replaces gauss_flows' `FlowDist`.

## 📥 Install

We have not put pyrox-flows on PyPI, so install it from GitHub with [uv](https://docs.astral.sh/uv/). It brings in NumPyro, flowjax, Equinox, JAX and gauss-flows-models with gauss-flows-maps (pinned by a release tag), and needs Python 3.12 or newer.

```bash
uv add "pyrox-flows @ git+https://github.com/jejjohnson/pyrox.git#subdirectory=packages/pyrox-flows"
```

## 🔬 What is in the box

| Name | Direction | Reach for it when |
|---|---|---|
| `flow_to_numpyro` | a flowjax flow as a NumPyro distribution | a flow is a prior, a likelihood with `obs=`, or a guide |
| `NumpyroBase` | a NumPyro distribution as a flowjax base | the flow's base is a NumPyro distribution, fixed or conditional on a context |
| `FlowGuide` | a NumPyro `AutoContinuous` guide built on a flow | SVI needs a joint posterior over all latent sites that captures their correlations |

## 🧩 Ecosystem

pyrox-flows is a package of the pyrox [uv workspace](https://docs.astral.sh/uv/concepts/projects/workspaces/). It imports gauss_flows, flowjax and NumPyro and never the pyrox core or a sibling ([`test_flows_import_guard.py`](tests/test_flows_import_guard.py) checks it). It stays at pyrox's own tier in the [GeoStack](https://github.com/jejjohnson/geostack)'s dependency graph, because gauss_flows sits above the floor.

## ⚙️ Development

```bash
git clone https://github.com/jejjohnson/pyrox.git
cd pyrox
uv run poe install                                                     # uv sync --all-groups + pre-commit hooks
uv run pytest --no-cov packages/pyrox-flows/tests                # this package's tests
```

The root [`AGENTS.md`](../../AGENTS.md) holds the rules for the whole workspace, and this package's [`AGENTS.md`](AGENTS.md) adds the contracts of the bridges.

## 📄 License

MIT. See [LICENSE](LICENSE).
