"""Gaussian process building blocks.

* Pure kernel *functions* live in `kernellib.functional` — closed-form
  math primitives (RBF, Matern, Periodic, Linear, RationalQuadratic,
  Polynomial, Cosine, White, Constant, Index, SpectralMixture).
* `Parameterized` kernel classes that wrap those functions with
  constraints, priors, and guide metadata — re-exported from this
  module.
* Multi-output GP structures — `LMCKernel`, `ICMKernel`,
  `OILMMKernel`, and shared inducing-point helpers for explicit
  cross-output structure without monolithic model classes — plus the
  model layer on top: `MultiOutputGPPrior` /
  `ConditionedMultiOutputGP` / `gp_factor` for exact
  inference, `MultiOutputSparseGPPrior` /
  `mo_svgp_elbo` / `mo_svgp_factor` for the inducing-input
  variational path (reusing the single-output guides), and
  `OILMMGPPrior` / `ConditionedOILMMGP` / `gp_factor` for the
  orthogonal-projection exact workflow.
* Collapsed latent-factor regression — `collapsed_lfr_log_prob` /
  `decoder_posterior` / `lfr_predictive_moments`: the linear decoder
  carries a fixed unit-normal prior and is marginalized analytically,
  so the likelihood costs `O(NQP)` in the output dimension instead of
  the dense vec-GP `O(P^3 N^3)`.
* Abstract protocols (`Kernel`, `Guide`,
  `Likelihood`) plus six concrete sparse
  variational guides — `FullRankGuide`, `MeanFieldGuide`,
  `WhitenedGuide`, `NaturalGuide`, `DeltaGuide`,
  `DecoupledGuide`.
  Natural-parameter conversion and damped-update primitives live in
  ``gaussx`` (`gaussx_infer.mean_cov_to_natural`,
  `gaussx_infer.natural_to_mean_cov`,
  `gaussx_infer.damped_natural_update`) — `NaturalGuide`
  delegates its math there, and so will the future natural-gradient /
  CVI inference paths.
* Model-facing entry points — `GPPrior`, `ConditionedGP`,
  `SparseGPPrior`, `PathwiseSampler`,
  `DecoupledPathwiseSampler`, `gp_factor`,
  `gp_sample` — the NumPyro-aware shell on top of gaussx linear
  algebra.
* Deep GPs — `DeepGP` over `InducingLayer` and `RandomFeatureLayer`, fitted
  with samples between the layers (`deep_gp_elbo`) or with `SigmaPoints`
  (`deep_sigma_point_objective`).
* One small GP per window of a map — `Windows`, `LocalGP` — with settings
  of its own in each window, for more readings than one exact GP can take.

*Scalable matrix construction* and *solver strategies* — numerically
stable matrix assembly, implicit operators, batched matvec, Cholesky /
CG / BBMM / LSMR, etc. — live in ``gaussx``. pyrox model entry points
accept any ``gaussx_linalg.AbstractSolverStrategy``; the default is
``gaussx_linalg.DenseSolver()``. The priors take a ``preconditioner`` and a
``logdet`` as separate fields too, composed with the ``solver`` by
``gaussx_linalg.compose_solver`` (``GPPrior.solver_strategy``).

`NonGaussConditionedGP` is now `ConditionedNonGaussGP` and
`MultiOutputConditionedGP` is `ConditionedMultiOutputGP`, the
``Conditioned<Model>`` order of the other results; the old names still import,
with a `DeprecationWarning`, and are the same objects.
"""

import warnings
from typing import Any

from pyrox_gp._cox import cox_elbo, cox_factor
from pyrox_gp._deep import (
    DeepGP,
    DeepLayer,
    DeepPathwiseFunction,
    DeepPathwiseSampler,
    FunctionLayer,
    InducingLayer,
    ParallelLayer,
    RandomFeatureLayer,
    SigmaPoints,
    deep_gp_elbo,
    deep_gp_predictive_objective,
    deep_sigma_point_objective,
)
from pyrox_gp._derivative import (
    DerivativeIndexed,
    derivative_mean,
    derivative_noise,
)
from pyrox_gp._features import ConditionedFeatureGP, FeatureGPPrior, FeatureStatistics
from pyrox_gp._grid import ConditionedKroneckerGP, KroneckerGPPrior
from pyrox_gp._guides import (
    DecoupledGuide,
    DeltaGuide,
    FullRankGuide,
    MeanFieldGuide,
    NaturalGuide,
    WhitenedGuide,
)
from pyrox_gp._inducing import (
    DecoupledInducingFeatures,
    FourierInducingFeatures,
    InducingFeatures,
    LaplacianInducingFeatures,
    ProjectedInducingFeatures,
    SlepianInducingFeatures,
    SphericalHarmonicInducingFeatures,
    funk_hecke_coefficients,
)
from pyrox_gp._inducing_init import init_inducing
from pyrox_gp._inducing_waves import (
    KroneckerInducingFeatures,
    MaternFourierInducingFeatures,
)
from pyrox_gp._inference import (
    ConjugateVI,
    svgp_elbo,
    svgp_expected_log_likelihood,
    svgp_factor,
    svgp_predictive_objective,
)
from pyrox_gp._inference_nongauss import (
    ConditionedNonGaussGP,
    ConditionedSitesGP,
    ExpectationPropagation,
    GaussNewtonInference,
    LaplaceInference,
    PosteriorLinearization,
    QuasiNewtonInference,
    gp_laplace_factor,
)
from pyrox_gp._kernels import (
    RBF,
    ChangePoints,
    Constant,
    Cosine,
    Index,
    Linear,
    Matern,
    Periodic,
    Periodised,
    Polynomial,
    RationalQuadratic,
    SpectralMixture,
    White,
)
from pyrox_gp._latent_factor import (
    collapsed_lfr_log_prob,
    decoder_posterior,
    lfr_predictive_moments,
    warp_to_base,
    warped_decoder_posterior,
    warped_lfr_log_prob,
)
from pyrox_gp._latent_factor_models import (
    ConditionedLatentFactorGP,
    LatentFactorGPPrior,
    latent_total_correlation,
    lfr_factor,
    lfr_model,
)
from pyrox_gp._latent_init import latent_init
from pyrox_gp._latent_inputs import (
    BayesianGPLVM,
    ConditionedBayesianGPLVM,
    GaussianLatentPrior,
    GPLatentPrior,
    LatentGuide,
    LatentPrior,
    gplvm_elbo,
)
from pyrox_gp._likelihoods import (
    BernoulliLikelihood,
    BinomialLikelihood,
    DistLikelihood,
    GaussianLikelihood,
    HeteroscedasticGaussianLikelihood,
    NegativeBinomialLikelihood,
    PoissonLikelihood,
    SoftmaxLikelihood,
    StudentTLikelihood,
)
from pyrox_gp._local import LocalGP, Windows
from pyrox_gp._models import (
    ConditionedGP,
    GPPrior,
    GradientPosterior,
    gp_factor,
    gp_loo_factor,
    gp_sample,
)
from pyrox_gp._multi_output import (
    ICMKernel,
    LMCKernel,
    MultiOutputInducingVariables,
    OILMMKernel,
    SharedInducingPoints,
)
from pyrox_gp._multi_output_models import (
    ConditionedMultiOutputGP,
    ConditionedMultiOutputSparseGP,
    ConditionedOILMMGP,
    MultiOutputGPPrior,
    MultiOutputSparseGPPrior,
    OILMMGPPrior,
    mo_svgp_elbo,
    mo_svgp_factor,
)
from pyrox_gp._orthogonal_mixing import (
    ConditionedOrthogonalMixingGP,
    OrthogonalMixingGPPrior,
)
from pyrox_gp._pathwise import (
    DecoupledPathwiseSampler,
    PathwiseFunction,
    PathwiseSampler,
)
from pyrox_gp._predictive import predict_readings, predictive_log_density
from pyrox_gp._protocols import (
    Guide,
    Kernel,
    Likelihood,
)
from pyrox_gp._solvers import (
    bbmm_solver,
    matfree_solver,
    preconditioned_cg_solver,
)
from pyrox_gp._sparse import ConditionedSparseGP, InducingReport, SparseGPPrior
from pyrox_gp._surrogate import (
    SurrogateGP,
    dimension_scaled_lengthscale_prior,
    surrogate_fit,
)
from pyrox_gp._uncertain import (
    bgplvm_elbo,
    uncertain_bgplvm_predict,
    uncertain_gp_predict,
    uncertain_gp_predict_mc,
    uncertain_svgp_predict,
    uncertain_vgp_predict,
)
from pyrox_gp._vecchia import ConditionedVecchiaGP, VecchiaGPPrior
from pyrox_gp._vif import ConditionedVIFGP, VIFGPPrior, refresh_neighbors
from pyrox_gp._warped import (
    WarpedGaussianLikelihood,
    warped_predictive_moments,
)
from pyrox_gp._warped_gp import (
    ConditionedWarpedGP,
    WarpedGPPrior,
    mixing_from_rotation,
)


__version__ = "0.4.5"  # x-release-please-version

# The Markov-GP track and the SDE kernels moved to pyrox-ssm with no
# deprecation window: pyrox-gp cannot re-export from a sibling package.
_MOVED_TO_SSM = frozenset(
    {
        "ConditionedMarkovGP",
        "ConstantSDE",
        "CosineSDE",
        "ExpectationPropagationMarkov",
        "GaussNewtonMarkovInference",
        "IntegratedWienerSDE",
        "LaplaceMarkovInference",
        "MarkovGPPrior",
        "MaternSDE",
        "NonGaussConditionedMarkovGP",
        "NormalizingKalmanPrior",
        "PeriodicSDE",
        "PosteriorLinearizationMarkov",
        "ProductSDE",
        "QuasiPeriodicSDE",
        "SDEKernel",
        "SDEParams",
        "SparseConditionedMarkovGP",
        "SparseMarkovGPPrior",
        "SumSDE",
        "markov_gp_factor",
        "markov_gp_sample",
        "normalizing_kalman_factor",
        "sparse_markov_elbo",
        "sparse_markov_factor",
    }
)
_SSM_FLOWS = frozenset({"NormalizingKalmanPrior"})
# Moved names that pyrox-ssm has since renamed or merged (pyrox#481, pyrox#856).
_SSM_RENAMED = {
    "NonGaussConditionedMarkovGP": "ConditionedNonGaussMarkovGP",
    "SparseConditionedMarkovGP": "ConditionedSparseMarkovGP",
    "normalizing_kalman_factor": "markov_gp_factor",
}


# Old names, kept as deprecated aliases of the same objects (pyrox#516, pyrox#856).
_RENAMED = {
    "mo_gp_factor": "gp_factor",
    "oilmm_factor": "gp_factor",
    "NonGaussConditionedGP": "ConditionedNonGaussGP",
    "MultiOutputConditionedGP": "ConditionedMultiOutputGP",
}


def _outputs_factor(name: str, prior: Any, Y: Any, *args: Any, **kwargs: Any) -> None:
    """`gp_factor` under the argument names of the old multi-output factors."""
    gp_factor(name, prior, Y, *args, **kwargs)


def __getattr__(name: str):
    """Serve a renamed class with a warning; name the pyrox-ssm home of a moved one."""
    if name in _RENAMED:
        new = _RENAMED[name]
        warnings.warn(
            f"pyrox_gp.{name} is deprecated; use pyrox_gp.{new}.",
            DeprecationWarning,
            stacklevel=2,
        )
        # these two called their readings `Y`
        return _outputs_factor if new == "gp_factor" else globals()[new]
    if name in _MOVED_TO_SSM:
        module = "pyrox_ssm.flows" if name in _SSM_FLOWS else "pyrox_ssm"
        new = _SSM_RENAMED.get(name, name)
        raise ImportError(
            f"pyrox_gp.{name} moved to pyrox-ssm; install pyrox-ssm and use "
            f"`from {module} import {new}`."
        )
    raise AttributeError(f"module 'pyrox_gp' has no attribute {name!r}")


__all__ = [
    "RBF",
    "BayesianGPLVM",
    "BernoulliLikelihood",
    "BinomialLikelihood",
    "ChangePoints",
    "ConditionedBayesianGPLVM",
    "ConditionedFeatureGP",
    "ConditionedGP",
    "ConditionedKroneckerGP",
    "ConditionedLatentFactorGP",
    "ConditionedMultiOutputGP",
    "ConditionedMultiOutputSparseGP",
    "ConditionedNonGaussGP",
    "ConditionedOILMMGP",
    "ConditionedOrthogonalMixingGP",
    "ConditionedSitesGP",
    "ConditionedSparseGP",
    "ConditionedVIFGP",
    "ConditionedVecchiaGP",
    "ConditionedWarpedGP",
    "ConjugateVI",
    "Constant",
    "Cosine",
    "DecoupledGuide",
    "DecoupledInducingFeatures",
    "DecoupledPathwiseSampler",
    "DeepGP",
    "DeepLayer",
    "DeepPathwiseFunction",
    "DeepPathwiseSampler",
    "DeltaGuide",
    "DerivativeIndexed",
    "DistLikelihood",
    "ExpectationPropagation",
    "FeatureGPPrior",
    "FeatureStatistics",
    "FourierInducingFeatures",
    "FullRankGuide",
    "FunctionLayer",
    "GPLatentPrior",
    "GPPrior",
    "GaussNewtonInference",
    "GaussianLatentPrior",
    "GaussianLikelihood",
    "GradientPosterior",
    "Guide",
    "HeteroscedasticGaussianLikelihood",
    "ICMKernel",
    "Index",
    "InducingFeatures",
    "InducingLayer",
    "InducingReport",
    "Kernel",
    "KroneckerGPPrior",
    "KroneckerInducingFeatures",
    "LMCKernel",
    "LaplaceInference",
    "LaplacianInducingFeatures",
    "LatentFactorGPPrior",
    "LatentGuide",
    "LatentPrior",
    "Likelihood",
    "Linear",
    "LocalGP",
    "Matern",
    "MaternFourierInducingFeatures",
    "MeanFieldGuide",
    "MultiOutputGPPrior",
    "MultiOutputInducingVariables",
    "MultiOutputSparseGPPrior",
    "NaturalGuide",
    "NegativeBinomialLikelihood",
    "OILMMGPPrior",
    "OILMMKernel",
    "OrthogonalMixingGPPrior",
    "ParallelLayer",
    "PathwiseFunction",
    "PathwiseSampler",
    "Periodic",
    "Periodised",
    "PoissonLikelihood",
    "Polynomial",
    "PosteriorLinearization",
    "ProjectedInducingFeatures",
    "QuasiNewtonInference",
    "RandomFeatureLayer",
    "RationalQuadratic",
    "SharedInducingPoints",
    "SigmaPoints",
    "SlepianInducingFeatures",
    "SoftmaxLikelihood",
    "SparseGPPrior",
    "SpectralMixture",
    "SphericalHarmonicInducingFeatures",
    "StudentTLikelihood",
    "SurrogateGP",
    "VIFGPPrior",
    "VecchiaGPPrior",
    "WarpedGPPrior",
    "WarpedGaussianLikelihood",
    "White",
    "WhitenedGuide",
    "Windows",
    "__version__",
    "bbmm_solver",
    "bgplvm_elbo",
    "collapsed_lfr_log_prob",
    "cox_elbo",
    "cox_factor",
    "decoder_posterior",
    "deep_gp_elbo",
    "deep_gp_predictive_objective",
    "deep_sigma_point_objective",
    "derivative_mean",
    "derivative_noise",
    "dimension_scaled_lengthscale_prior",
    "funk_hecke_coefficients",
    "gp_factor",
    "gp_laplace_factor",
    "gp_loo_factor",
    "gp_sample",
    "gplvm_elbo",
    "init_inducing",
    "latent_init",
    "latent_total_correlation",
    "lfr_factor",
    "lfr_model",
    "lfr_predictive_moments",
    "matfree_solver",
    "mixing_from_rotation",
    "mo_svgp_elbo",
    "mo_svgp_factor",
    "preconditioned_cg_solver",
    "predict_readings",
    "predictive_log_density",
    "refresh_neighbors",
    "surrogate_fit",
    "svgp_elbo",
    "svgp_expected_log_likelihood",
    "svgp_factor",
    "svgp_predictive_objective",
    "uncertain_bgplvm_predict",
    "uncertain_gp_predict",
    "uncertain_gp_predict_mc",
    "uncertain_svgp_predict",
    "uncertain_vgp_predict",
    "warp_to_base",
    "warped_decoder_posterior",
    "warped_lfr_log_prob",
    "warped_predictive_moments",
]
