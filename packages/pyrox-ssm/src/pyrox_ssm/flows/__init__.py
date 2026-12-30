"""Normalizing-flow observation warps over a Gaussian state-space base.

Needs the ``flows`` extra (``pip install 'pyrox-ssm[flows]'``): importing this
module needs ``flowjax``. ``gauss_flows`` supplies warps and is never imported.
"""

import warnings


try:
    import flowjax  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "pyrox_ssm.flows requires the flows extra: pip install 'pyrox-ssm[flows]'"
    ) from exc

from pyrox_ssm._markov import markov_gp_factor
from pyrox_ssm.flows._markov_flow import (
    ConditionedNormalizingKalman,
    NormalizingKalmanPrior,
)


__all__ = [
    "ConditionedNormalizingKalman",
    "NormalizingKalmanPrior",
]


def __getattr__(name: str):
    """Serve the old factor function, with a `DeprecationWarning`."""
    if name == "normalizing_kalman_factor":
        warnings.warn(
            f"pyrox_ssm.flows.{name} is deprecated; use pyrox_ssm.markov_gp_factor.",
            DeprecationWarning,
            stacklevel=2,
        )
        return markov_gp_factor
    raise AttributeError(f"module 'pyrox_ssm.flows' has no attribute {name!r}")
