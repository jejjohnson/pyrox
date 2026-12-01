"""NumPyro bridges for gauss_flows' normalizing flows.

A NumPyro distribution as a flowjax base (``NumpyroBase``), a flowjax flow as a
NumPyro distribution (``flow_to_numpyro``) and a NumPyro ``AutoContinuous``
guide built on a flow (``FlowGuide``). They moved here from gauss_flows
(jejjohnson/pyrox#591), which no longer depends on NumPyro.
``pyrox_flows`` imports gauss_flows, flowjax and NumPyro and never imports
``pyrox``.
"""

from pyrox_flows._flow_to_numpyro import flow_to_numpyro
from pyrox_flows._guide import FlowGuide
from pyrox_flows._numpyro_base import NumpyroBase


__version__ = "0.0.1"  # x-release-please-version

__all__ = ["FlowGuide", "NumpyroBase", "flow_to_numpyro"]
