"""Bayesian, spectral, and coordinate-encoding neural network layers.

After the ``geonnax`` split, ``pyrox_nn`` consists of:

* **Deterministic primitives** (re-exported from ``geonnax`` via
  `pyrox_nn._geonnax`): SIREN, MFN, conditioning bases, encoders,
  Slepian, orthogonal RFF, SNGP covariance container, etc.
* **Bayesian wrappers** (per-family modules): ``_dense``, ``_features``,
  ``_siren``, ``_mfn``, ``_vssgp``, ``_heteroscedastic``, ``_ensemble``,
  ``_sngp``, ``_conditioning``, ``_bnf``, ``_slepian``. Each holds a
  ``geonnax`` core and registers NumPyro sample / param sites.
* **Any other network** (`pyrox_nn.Bayesian`): a prior on each of its weights.
* **Post-hoc posteriors** (`pyrox_nn._laplace`): the last-layer GGN Laplace
  posterior of a fitted network, which registers no sites.
* **BNF + pandas-free helpers** (`pyrox_nn._bnf`,
  `pyrox_nn._features`).

``MCDropout`` and ``LinearCore`` were dropped — use
``equinox.nn.Dropout(p=rate, inference=False)`` and
``equinox.nn.Linear`` directly.
"""

from geonnax.encoders import (
    cyclic_encode,
    lonlat_scale,
    spherical_harmonic_encode,
)

from pyrox_nn._bayesian import Bayesian
from pyrox_nn._bnf import (
    BayesianNeuralField,
    FourierFeatures,
    InteractionFeatures,
    SeasonalFeatures,
    Standardization,
)
from pyrox_nn._conditioning import (
    BayesianAffineModulation,
    BayesianConcatConditioner,
    BayesianHyperLinear,
    ConditionedRFFNet,
    HyperFourierFeatures,
)
from pyrox_nn._dense import (
    DenseDVI,
    DenseFlipout,
    DenseHierarchical,
    DenseNCP,
    DenseReparameterization,
    DenseVariational,
    DenseVariationalDropout,
    NCPNormalOutput,
)
from pyrox_nn._ensemble import DenseRank1, LayerNormEnsemble, MultiHeadAttentionBE
from pyrox_nn._features import (
    ArcCosineFourierFeatures,
    HSGPFeatures,
    LaplaceCosineFeatures,
    LaplaceFourierFeatures,
    MaternCosineFeatures,
    MaternFourierFeatures,
    RandomKitchenSinks,
    RBFCosineFeatures,
    RBFFourierFeatures,
    SpectralFourierFeatures,
    SphericalHarmonicFeatures,
    VariationalFourierFeatures,
    fourier_features,
    interaction_features,
    seasonal_features,
    seasonal_frequencies,
    standardize,
    unstandardize,
)
from pyrox_nn._geonnax import (
    SIREN,
    AbstractConditioner,
    AffineModulation,
    BasisTransform,
    Cartesian3DEncoder,
    ConcatConditioner,
    ConditionedINR,
    CyclicEncoder,
    Deg2Rad,
    FourierFilter,
    FourierNet,
    GaborFilter,
    GaborNet,
    GeoFNO,
    HybridSphericalSlepianEncoder,
    HyperLinear,
    HyperSIREN,
    LaplaceRandomFeatureCovariance,
    LearnedDeformation,
    LonLatScale,
    ManifoldNO,
    NCPContinuousPerturb,
    OrthogonalRandomFeatures,
    SirenDense,
    SlepianEncoder,
    SphericalHarmonicEncoder,
    lonlat_to_cartesian3d,
    mfn_forward,
)
from pyrox_nn._heteroscedastic import (
    GaussianRegressionHead,
    MCSigmoidDenseFA,
    MCSoftmaxDenseFA,
)
from pyrox_nn._laplace import LastLayerLaplace, last_layer_laplace
from pyrox_nn._mfn import BayesianFourierNet, BayesianGaborNet
from pyrox_nn._siren import BayesianSIREN
from pyrox_nn._slepian import BayesianSlepianEncoder
from pyrox_nn._sngp import RandomFeatureGaussianProcess
from pyrox_nn._vssgp import DeepVSSGP


__version__ = "0.4.0"  # x-release-please-version

__all__ = [
    "SIREN",
    "AbstractConditioner",
    "AffineModulation",
    "ArcCosineFourierFeatures",
    "BasisTransform",
    "Bayesian",
    "BayesianAffineModulation",
    "BayesianConcatConditioner",
    "BayesianFourierNet",
    "BayesianGaborNet",
    "BayesianHyperLinear",
    "BayesianNeuralField",
    "BayesianSIREN",
    "BayesianSlepianEncoder",
    "Cartesian3DEncoder",
    "ConcatConditioner",
    "ConditionedINR",
    "ConditionedRFFNet",
    "CyclicEncoder",
    "DeepVSSGP",
    "Deg2Rad",
    "DenseDVI",
    "DenseFlipout",
    "DenseHierarchical",
    "DenseNCP",
    "DenseRank1",
    "DenseReparameterization",
    "DenseVariational",
    "DenseVariationalDropout",
    "FourierFeatures",
    "FourierFilter",
    "FourierNet",
    "GaborFilter",
    "GaborNet",
    "GaussianRegressionHead",
    "GeoFNO",
    "HSGPFeatures",
    "HybridSphericalSlepianEncoder",
    "HyperFourierFeatures",
    "HyperLinear",
    "HyperSIREN",
    "InteractionFeatures",
    "LaplaceCosineFeatures",
    "LaplaceFourierFeatures",
    "LaplaceRandomFeatureCovariance",
    "LastLayerLaplace",
    "LayerNormEnsemble",
    "LearnedDeformation",
    "LonLatScale",
    "MCSigmoidDenseFA",
    "MCSoftmaxDenseFA",
    "ManifoldNO",
    "MaternCosineFeatures",
    "MaternFourierFeatures",
    "MultiHeadAttentionBE",
    "NCPContinuousPerturb",
    "NCPNormalOutput",
    "OrthogonalRandomFeatures",
    "RBFCosineFeatures",
    "RBFFourierFeatures",
    "RandomFeatureGaussianProcess",
    "RandomKitchenSinks",
    "SeasonalFeatures",
    "SirenDense",
    "SlepianEncoder",
    "SpectralFourierFeatures",
    "SphericalHarmonicEncoder",
    "SphericalHarmonicFeatures",
    "Standardization",
    "VariationalFourierFeatures",
    "__version__",
    "cyclic_encode",
    "fourier_features",
    "interaction_features",
    "last_layer_laplace",
    "lonlat_scale",
    "lonlat_to_cartesian3d",
    "mfn_forward",
    "seasonal_features",
    "seasonal_frequencies",
    "spherical_harmonic_encode",
    "standardize",
    "unstandardize",
]
