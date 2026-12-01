# Flows API

`pyrox_flows` holds the NumPyro bridges for [gauss_flows](https://github.com/jejjohnson/gauss_flows)' normalizing flows. They moved here from gauss_flows ([#591](https://github.com/jejjohnson/pyrox/issues/591)), which no longer depends on NumPyro. `pyrox_flows` imports gauss_flows, flowjax and NumPyro and never imports `pyrox`.

## A flow as a NumPyro distribution

`flow_to_numpyro` replaces gauss_flows' `FlowDist`. It wraps flowjax's own bridge so that the site also draws under NumPyro's handlers.

::: pyrox_flows.flow_to_numpyro

## A NumPyro distribution as a flow base

::: pyrox_flows.NumpyroBase

## A flow as an SVI guide

::: pyrox_flows.FlowGuide
