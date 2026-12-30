# pyrox-flows (`pyrox_flows`) — agent rules

The NumPyro bridges for gauss_flows' normalizing flows. The root [`AGENTS.md`](../../AGENTS.md) applies too.

## Public layout

One facade, `pyrox_flows` (`__init__.py` re-exports; implementation in private `_*.py` modules). `NumpyroBase` and `FlowGuide` moved from gauss_flows (jejjohnson/pyrox#591) with their names, signatures and behaviour unchanged.

| Concept | Module | Names |
|---|---|---|
| A NumPyro distribution as a flowjax base | `_numpyro_base.py` | `NumpyroBase` |
| A flowjax flow as a NumPyro distribution | `_flow_to_numpyro.py` | `flow_to_numpyro` |
| A NumPyro `AutoContinuous` guide built on a flow | `_guide.py` | `FlowGuide` |

## Contracts

- **Never import `pyrox` or a sibling package** (`tests/test_flows_import_guard.py`: an AST scan plus a subprocess import check). pyrox-flows stays at pyrox's own tier in geostack's dependency graph, because it imports gauss_flows.
- **`flow_to_numpyro` is flowjax's `distribution_to_numpyro`** with one addition: `sample` turns the legacy `uint32[2]` key that NumPyro's handlers pass into the typed key flowjax requires. It replaces gauss_flows' `FlowDist`; do not rebuild `FlowDist`.
- **gauss-flows-models is pinned by a release tag** in `pyproject.toml`, the tag that pyrox-gp, pyrox-ssm, pyrox-nn and the root override use for either gauss-flows package, so the workspace resolves one source. Move them together.

## Docs and tests

- Every public name gets a `::: pyrox_flows.Name` entry in `docs/api/flows.md`.
- `uv run pytest --no-cov packages/pyrox-flows/tests`.
- The tests are gauss_flows's, moved with the code, plus the `flow_to_numpyro` tests. Test file basenames start with `test_flows_` (they must be unique across the workspace).
