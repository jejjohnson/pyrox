"""State-space models as NumPyro models.

Temporal GPs and Gaussian state-space models on top of pyrox and gaussx, in
the package whose inference recurses in time. ``pyrox_ssm`` never imports
``pyrox_gp``, ``pyrox_lgm`` or ``pyrox_nn``.

* Linear-Gaussian state-space models: `LinearGaussianSSMPrior`,
  `ConditionedLinearGaussianSSM`, `lgssm_factor`; the general model given
  by its transition, observation and noise matrices.
* Markov GPs: `MarkovGPPrior`, `ConditionedMarkovGP`, `markov_gp_factor`,
  `markov_gp_sample`; the Kalman filter and RTS smoother over an SDE kernel.
  `markov_gp_from_innovations` and `markov_gp_innovations_sample` build the
  latent path from whitened innovations in linear time.
* Averages over time windows: `WindowedMarkovGPPrior`,
  `ConditionedWindowedMarkovGP`, `windowed_markov_gp_factor`; a Markov GP
  observed through daily means, composites and other window averages.
* Sparse Markov GPs: `SparseMarkovGPPrior`, `ConditionedSparseMarkovGP`,
  `sparse_markov_elbo`, `sparse_markov_factor`, on the values at a few times;
  `InducingStatesPrior`, `ConditionedInducingStates`, `inducing_states_factor`,
  on the whole states there, at a cost linear in the record and in the states.
* Non-Gaussian likelihoods on a Markov GP: `LaplaceMarkovInference`,
  `GaussNewtonMarkovInference`, `PosteriorLinearizationMarkov`,
  `ExpectationPropagationMarkov`, all returning `ConditionedNonGaussMarkovGP`,
  and `markov_laplace_factor`, the approximate evidence as a NumPyro factor.
* Nonlinear state-space models: `NonlinearGaussianSSMPrior`,
  `ConditionedNonlinearGaussianSSM`, `nonlinear_ssm_factor`; the
  moment-matched filter and smoother of gaussx (EKF, UKF, CKF, Gauss-Hermite
  or Monte Carlo) and its log likelihood as a NumPyro factor.
* Ragged sites: `pad_sites` pads per-site series to one shape and returns
  the observation mask every Markov entry point takes;
  `MarkovGPSitesPrior` holds the padded sites as one prior, with `condition`
  returning `ConditionedMarkovGPSites`, whose `predict` gives every site at
  any times; `markov_gp_sites_factor` scores the padded sites as one factor,
  and `noncentred_log_normal` draws per-site hyperparameters non-centred.
* Shared plus per-site GPs: `SharedPlusSiteMarkovGPPrior` builds a shared
  GP and one GP per site as one linear-Gaussian SSM on the merged time grid.
  `ConditionedSharedPlusSiteMarkovGP` is its conditioned form and
  `shared_plus_site_factor` its NumPyro factor.
* Known mixtures: `WeightedMarkovGPPrior` reads each output as a known,
  possibly time-varying, mix of independent Markov GPs (a tide whose strength
  drifts, several sensors of one signal). `ConditionedWeightedMarkovGP` is its
  conditioned form and `weighted_markov_gp_factor` its NumPyro factor.
* Noise that changes: `NoisyMarkovGPPrior` gives the log noise variance its own
  Markov GP. `ConditionedNoisyMarkovGP` is the fitted pair and
  `noisy_markov_gp_factor` adds the bound to a NumPyro model.
* Maps over space and time: `SpaceTimeMarkovGPPrior` filters scattered readings
  pass by pass on a few features of space, such as the values at some places
  (`PlaceFeatures`). `ConditionedSpaceTimeMarkovGP` predicts maps at any time and
  `space_time_markov_gp_factor` adds the bound to a NumPyro model.
* A known input: `ForcedMean` is the mean that a measured forcing drives through
  the kernel's own drift, passed as the ``mean_fn`` of a Markov prior.
* The gaussx SDE kernels (`MaternSDE`, `SumSDE`, …) and the `SDEKernel`
  protocol, re-exported for convenience.

The normalizing Kalman filter lives in `pyrox_ssm.flows`, behind the
``flows`` extra, and the ensemble Kalman log likelihood of a filterax run,
`ensemble_factor`, in `pyrox_ssm.ensemble`, behind the ``ensemble`` extra.

Three names changed to one order, ``Conditioned<Model>`` for conditioned
results and ``<Model>Prior`` for priors: ``SparseConditionedMarkovGP`` is now
`ConditionedSparseMarkovGP`, ``NonGaussConditionedMarkovGP`` is
`ConditionedNonGaussMarkovGP` and ``SharedPlusSiteMarkovGP`` is
`SharedPlusSiteMarkovGPPrior`. The old names still import, with a
`DeprecationWarning`, and are the same class objects.
"""

import warnings

# State-space (SDE) kernels live in gaussx; re-export them so a Markov GP
# needs one import.
from gaussx_infer import (
    RBFSDE,
    ChangePointSDE,
    ConstantSDE,
    CosineSDE,
    IntegratedWienerSDE,
    MaternSDE,
    PeriodicSDE,
    ProductSDE,
    QuasiPeriodicSDE,
    SDEKernel,
    SDEParams,
    SumSDE,
)

from pyrox_ssm._forcing import ForcedMean
from pyrox_ssm._hierarchical import (
    ConditionedSharedPlusSiteMarkovGP,
    SharedPlusSiteMarkovGPPrior,
    shared_plus_site_factor,
)
from pyrox_ssm._inducing_states import (
    ConditionedInducingStates,
    InducingStatesPrior,
    inducing_states_factor,
)
from pyrox_ssm._inference_nongauss_markov import (
    ConditionedNonGaussMarkovGP,
    ExpectationPropagationMarkov,
    GaussNewtonMarkovInference,
    LaplaceMarkovInference,
    PosteriorLinearizationMarkov,
    markov_implicit_adjoint,
    markov_laplace_factor,
)
from pyrox_ssm._lgssm import (
    ConditionedLinearGaussianSSM,
    LinearGaussianSSMPrior,
    lgssm_factor,
)
from pyrox_ssm._markov import (
    ConditionedMarkovGP,
    MarkovGPPrior,
    markov_gp_factor,
    markov_gp_from_innovations,
    markov_gp_innovations_sample,
    markov_gp_sample,
)
from pyrox_ssm._noisy import (
    ConditionedNoisyMarkovGP,
    NoisyMarkovGPPrior,
    noisy_markov_gp_factor,
)
from pyrox_ssm._nonlinear import (
    ConditionedNonlinearGaussianSSM,
    NonlinearGaussianSSMPrior,
    nonlinear_ssm_factor,
)
from pyrox_ssm._sites import (
    ConditionedMarkovGPSites,
    MarkovGPSitesPrior,
    markov_gp_sites_factor,
    noncentred_log_normal,
    pad_sites,
)
from pyrox_ssm._space_time import (
    ConditionedSpaceTimeMarkovGP,
    PlaceFeatures,
    SpaceTimeMarkovGPPrior,
    space_time_markov_gp_factor,
)
from pyrox_ssm._sparse_markov import (
    ConditionedSparseMarkovGP,
    SparseMarkovGPPrior,
    sparse_markov_elbo,
    sparse_markov_factor,
)
from pyrox_ssm._weighted import (
    ConditionedWeightedMarkovGP,
    WeightedMarkovGPPrior,
    weighted_markov_gp_factor,
)
from pyrox_ssm._windows import (
    ConditionedWindowedMarkovGP,
    WindowedMarkovGPPrior,
    windowed_markov_gp_factor,
)


__version__ = "0.2.6"  # x-release-please-version

# Old names, kept as deprecated aliases of the same class objects.
_RENAMED = {
    "SparseConditionedMarkovGP": "ConditionedSparseMarkovGP",
    "NonGaussConditionedMarkovGP": "ConditionedNonGaussMarkovGP",
    "SharedPlusSiteMarkovGP": "SharedPlusSiteMarkovGPPrior",
}


def __getattr__(name: str):
    """Serve a renamed class under its old name, with a `DeprecationWarning`."""
    if name in _RENAMED:
        new = _RENAMED[name]
        warnings.warn(
            f"pyrox_ssm.{name} is deprecated; use pyrox_ssm.{new}.",
            DeprecationWarning,
            stacklevel=2,
        )
        return globals()[new]
    raise AttributeError(f"module 'pyrox_ssm' has no attribute {name!r}")


__all__ = [
    "RBFSDE",
    "ChangePointSDE",
    "ConditionedInducingStates",
    "ConditionedLinearGaussianSSM",
    "ConditionedMarkovGP",
    "ConditionedMarkovGPSites",
    "ConditionedNoisyMarkovGP",
    "ConditionedNonGaussMarkovGP",
    "ConditionedNonlinearGaussianSSM",
    "ConditionedSharedPlusSiteMarkovGP",
    "ConditionedSpaceTimeMarkovGP",
    "ConditionedSparseMarkovGP",
    "ConditionedWeightedMarkovGP",
    "ConditionedWindowedMarkovGP",
    "ConstantSDE",
    "CosineSDE",
    "ExpectationPropagationMarkov",
    "ForcedMean",
    "GaussNewtonMarkovInference",
    "InducingStatesPrior",
    "IntegratedWienerSDE",
    "LaplaceMarkovInference",
    "LinearGaussianSSMPrior",
    "MarkovGPPrior",
    "MarkovGPSitesPrior",
    "MaternSDE",
    "NoisyMarkovGPPrior",
    "NonlinearGaussianSSMPrior",
    "PeriodicSDE",
    "PlaceFeatures",
    "PosteriorLinearizationMarkov",
    "ProductSDE",
    "QuasiPeriodicSDE",
    "SDEKernel",
    "SDEParams",
    "SharedPlusSiteMarkovGPPrior",
    "SpaceTimeMarkovGPPrior",
    "SparseMarkovGPPrior",
    "SumSDE",
    "WeightedMarkovGPPrior",
    "WindowedMarkovGPPrior",
    "__version__",
    "inducing_states_factor",
    "lgssm_factor",
    "markov_gp_factor",
    "markov_gp_from_innovations",
    "markov_gp_innovations_sample",
    "markov_gp_sample",
    "markov_gp_sites_factor",
    "markov_implicit_adjoint",
    "markov_laplace_factor",
    "noisy_markov_gp_factor",
    "noncentred_log_normal",
    "nonlinear_ssm_factor",
    "pad_sites",
    "shared_plus_site_factor",
    "space_time_markov_gp_factor",
    "sparse_markov_elbo",
    "sparse_markov_factor",
    "weighted_markov_gp_factor",
    "windowed_markov_gp_factor",
]
"""pyrox_ssm recurses in time and must not depend on its sibling packages."""
