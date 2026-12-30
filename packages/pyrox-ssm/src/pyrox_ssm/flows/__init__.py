"""Normalizing-flow observation warps over a Gaussian state-space base.

Needs the ``flows`` extra (``pip install 'pyrox-ssm[flows]'``): importing this
module needs ``flowjax``. ``gauss_flows`` supplies warps and is never imported.
"""

try:
    import flowjax  # noqa: F401
except ImportError as exc:
    raise ImportError(
        "pyrox_ssm.flows requires the flows extra: pip install 'pyrox-ssm[flows]'"
    ) from exc

from pyrox_ssm.flows._markov_flow import (
    ConditionedNormalizingKalman,
    NormalizingKalmanPrior,
    normalizing_kalman_factor,
)


__all__ = [
    "ConditionedNormalizingKalman",
    "NormalizingKalmanPrior",
    "normalizing_kalman_factor",
]
