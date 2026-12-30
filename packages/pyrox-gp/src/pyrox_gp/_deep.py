r"""Deep Gaussian processes: a function of a function.

A deep GP is a composition $f(x) = f_L(\ldots f_1(x))$ whose layers are vectors
of independent GPs. It takes two decisions, and this module keeps them apart:

* **How a layer is written.** Both layers are Bayesian linear regressions on
  whitened weights $w \sim \mathcal{N}(0, I)$ with
  $q(w) = \mathcal{N}(m, L L^\top)$ (a `WhitenedGuide`):
  `InducingLayer` uses the columns $K_{HZ} L_{ZZ}^{-\top}$ of a
  `SparseGPPrior` and keeps the variance that the inducing inputs miss;
  `RandomFeatureLayer` uses cosines and sines at random frequencies.
* **What passes between layers.** `DeepGP.propagate` takes the standard normal
  numbers that move each point inside its error bar. Fresh numbers per point
  give the random samples of `deep_gp_elbo`; a few fixed rows, shared by all
  points, are the `SigmaPoints` of `deep_sigma_point_objective`.

Either way the numbers belong to points. `DeepPathwiseSampler` draws the layers'
functions instead, and composes them into one function that can be evaluated
anywhere: use it for a map, or for a sum over one.

`deep_sigma_point_objective` is the maximum-likelihood fit of a finite mixture,
a parametric model of its own and not a tighter bound for the deep GP.
`deep_gp_predictive_objective` puts the logarithm outside of the average in the
same way, over random samples.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from functax.basis.features import rff_forward
from gaussx_infer import AbstractIntegrator as GaussxIntegrator
from jax.scipy.special import logsumexp
from jax.typing import DTypeLike
from jaxtyping import Array, Bool, Float
from kernellib import AbstractFeatureMap
from pyrox.likelihoods import GaussianLikelihood, _check_scalar_latent
from pyrox_gauss._expected_log_density import _batch_scale

from pyrox_gp._basis import draw_rff_cosine_basis
from pyrox_gp._guides import WhitenedGuide
from pyrox_gp._inducing_init import init_inducing
from pyrox_gp._inference import _expected_log_likelihood
from pyrox_gp._kernel_operator import composite_call_context
from pyrox_gp._masks import check_mask
from pyrox_gp._pathwise import (
    PathwiseFunction,
    _decoupled_paths,
    _require_inducing_points,
)
from pyrox_gp._protocols import Kernel, Likelihood
from pyrox_gp._sparse import SparseGPPrior


class DeepLayer(Protocol):
    """What `DeepGP` asks of a layer; any module with these members will do.

    `InducingLayer`, `RandomFeatureLayer`, `ParallelLayer` and `FunctionLayer`
    are such layers. ``sample_paths`` is only needed by `DeepPathwiseSampler`.
    """

    @property
    def out_features(self) -> int:
        """Number of outputs ``P``."""
        ...

    def __call__(
        self, h: Float[Array, "N D"]
    ) -> tuple[Float[Array, "N P"], Float[Array, "N P"]]:
        """Mean and variance of each output at each input."""
        ...

    def kl_divergence(self) -> Float[Array, ""]:
        """The layer's penalty in the objectives."""
        ...

    def sample_paths(
        self, key: Array, n_paths: int = 1, *, n_features: int = 512, features: Any
    ) -> Callable[[Float[Array, "S N D"]], Float[Array, "S N P"]]:
        """Draw the layer's functions, path ``s`` at its own inputs."""
        ...


def _whitened_guides(
    num_outputs: int, num_weights: int, scale: float, dtype: DTypeLike
) -> WhitenedGuide:
    """One `WhitenedGuide` per output, stacked on a leading axis."""
    return WhitenedGuide(
        mean=jnp.zeros((num_outputs, num_weights), dtype),
        scale_tril=jnp.broadcast_to(
            scale * jnp.eye(num_weights, dtype=dtype),
            (num_outputs, num_weights, num_weights),
        ),
    )


def _lower(guide: WhitenedGuide) -> WhitenedGuide:
    """The guide without what an optimiser left above the diagonal."""
    return WhitenedGuide(guide.mean, jnp.tril(guide.scale_tril))


def _add_linear(
    mean: Float[Array, "N P"],
    h: Float[Array, "N D"],
    linear: Float[Array, "D P"] | None,
) -> Float[Array, "N P"]:
    return mean if linear is None else mean + h @ linear


def _kl_divergence(guide: WhitenedGuide) -> Float[Array, ""]:
    r"""$\sum_p \mathrm{KL}[q(w_p) \Vert \mathcal{N}(0, I)]$ over the outputs."""
    # the prior of whitened weights is N(0, I), so the guide ignores its argument
    return jax.vmap(lambda one: one.kl_divergence(None))(_lower(guide)).sum()


def _weight_draws(
    guide: WhitenedGuide, key: Array, n_paths: int
) -> Float[Array, "S P M"]:
    """Independent draws of the weights, for each path and output."""
    outputs, num_weights = guide.mean.shape
    eps = jax.random.normal(key, (n_paths, outputs, num_weights), guide.mean.dtype)
    root = jnp.tril(guide.scale_tril)
    return guide.mean + einx.dot("p m k, s p k -> s p m", root, eps)


class _InducingPaths(eqx.Module):
    """Drawn functions of an `InducingLayer`, one for each path and output."""

    function: PathwiseFunction
    linear: Float[Array, "D P"] | None
    n_paths: int = eqx.field(static=True)

    def __call__(self, h: Float[Array, "S N D"]) -> Float[Array, "S N P"]:
        own = {
            name: getattr(self.function, name)
            for name in ("correction_weights", "omega", "phase", "feature_weights")
        }
        # each path has its own inputs, and its outputs share them
        own = jax.tree.map(
            lambda leaf: einx.id("(s p) ... -> s p ...", leaf, s=self.n_paths),
            own,
        )

        def one(args: tuple[dict, Float[Array, "N D"]]) -> Float[Array, "N P"]:
            draws, h_s = args
            values = dataclasses.replace(self.function, **draws)(h_s)
            return _add_linear(einx.id("p n -> n p", values), h_s, self.linear)

        # one path at a time: together they need S · P · N · F numbers
        return jax.lax.map(jax.checkpoint(one), (own, h))


class _FeaturePaths(eqx.Module):
    """Drawn functions of a `RandomFeatureLayer`, one for each path and output."""

    layer: RandomFeatureLayer
    weights: Float[Array, "S P M"]

    def __call__(self, h: Float[Array, "S N D"]) -> Float[Array, "S N P"]:
        def one(
            args: tuple[Float[Array, "P M"], Float[Array, "N D"]],
        ) -> Float[Array, "N P"]:
            weights, h_s = args
            values = einx.dot("n m, p m -> n p", self.layer.features(h_s), weights)
            return _add_linear(values, h_s, self.layer.linear)

        return jax.lax.map(jax.checkpoint(one), (self.weights, h))


class InducingLayer(eqx.Module):
    r"""A layer of a `DeepGP` written with inducing inputs.

    With $U = K_{HZ} L_{ZZ}^{-\top}$ and $q(w_p) = \mathcal{N}(m_p, S_p)$, the
    output $p$ at an input $h$ is Gaussian with

    $$
    \mu_p = U m_p + h^\top a_p, \qquad
    \sigma_p^2 = k(h, h) - U U^\top + U S_p U^\top.
    $$

    Attributes:
        prior: Kernel and inducing inputs, shared by the outputs.
        guide: A `WhitenedGuide` whose fields have a leading axis of length ``P``.
        linear: The mean $h^\top A$, shape ``(D, P)``, or ``None`` for zero. An
            inner layer needs one: a stack of zero-mean layers forgets its input
            as it gets deeper (Duvenaud et al., 2014).

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, InducingLayer, SparseGPPrior
        >>> prior = SparseGPPrior(RBF(), Z=jnp.linspace(-1.0, 1.0, 5)[:, None])
        >>> layer = InducingLayer.init(prior, out_features=2, linear=jnp.ones((1, 2)))
        >>> mean, var = layer(jnp.zeros((4, 1)))
        >>> mean.shape, var.shape
        ((4, 2), (4, 2))
    """

    prior: SparseGPPrior
    guide: WhitenedGuide
    linear: Float[Array, "D P"] | None = None

    @classmethod
    def init(
        cls,
        prior: SparseGPPrior,
        out_features: int,
        *,
        linear: Float[Array, "D P"] | None = None,
        scale: float = 1.0,
    ) -> InducingLayer:
        """A layer with $q(w) = N(0, scale² I)$; ``scale=1`` is the prior.

        Args:
            prior: Kernel and inducing inputs. Its ``mean_fn`` is not used.
            out_features: Number of outputs ``P``.
            linear: The linear mean, shape ``(D, P)``.
            scale: Standard deviation of the weights. Inner layers usually start
                small (1e-3 to 0.1), so that training begins with a fixed warp.
        """
        dtype = jnp.result_type(float) if prior.Z is None else prior.Z.dtype
        return cls(
            prior=prior,
            guide=_whitened_guides(out_features, prior.num_inducing, scale, dtype),
            linear=linear,
        )

    @property
    def out_features(self) -> int:
        """Number of outputs ``P``, independent GPs that share one kernel."""
        return self.guide.mean.shape[0]

    def kl_divergence(self) -> Float[Array, ""]:
        """KL divergence of the weights to their prior, summed over the outputs."""
        return _kl_divergence(self.guide)

    def __call__(
        self, h: Float[Array, "N D"]
    ) -> tuple[Float[Array, "N P"], Float[Array, "N P"]]:
        """Mean and variance of each output at each input."""
        K_zz_op, K_xz, K_xx_diag = self.prior.predictive_blocks(h)
        # only the guides are batched, so K_ZZ is factorised once
        mean, var = jax.vmap(
            lambda guide: guide.predict(K_xz, K_zz_op, K_xx_diag), out_axes=-1
        )(_lower(self.guide))
        return _add_linear(mean, h, self.linear), var

    def sample_paths(
        self,
        key: Array,
        n_paths: int = 1,
        *,
        n_features: int = 512,
        features: AbstractFeatureMap | None = None,
    ) -> Callable[[Float[Array, "S N D"]], Float[Array, "S N P"]]:
        """Draw the layer's functions, as `DecoupledPathwiseSampler` does.

        Args:
            key: PRNG key.
            n_paths: Number of draws ``S``. The outputs are independent.
            n_features: Random cosines of the prior path.
            features: A kernellib feature map for the prior path instead.

        Returns:
            A function of ``(S, N, D)`` inputs, path ``s`` at its own inputs.

        Raises:
            NotImplementedError: Without ``features``, for a kernel that has no
                spectral sampler.
        """
        _require_inducing_points(self.prior, "InducingLayer.sample_paths")
        prior_key, weight_key, jitter_key = jax.random.split(key, 3)
        draws = _weight_draws(self.guide, weight_key, n_paths)
        function = _decoupled_paths(
            self.prior,
            einx.id("s p m -> (s p) m", draws),
            whitened=True,
            prior_key=prior_key,
            jitter_key=jitter_key,
            n_features=n_features,
            features=features,
        )
        return _InducingPaths(
            # the layer has its own linear mean
            function=dataclasses.replace(function, mean_fn=None),
            linear=self.linear,
            n_paths=n_paths,
        )


class RandomFeatureLayer(eqx.Module):
    r"""A layer of a `DeepGP` written with random Fourier features.

    With $\phi(h) = \sigma_f F^{-1/2} [\cos(\Omega^\top h / \ell),
    \sin(\Omega^\top h / \ell)]$ and $q(w_p) = \mathcal{N}(m_p, S_p)$ over $2F$
    weights,

    $$
    \mu_p = \phi(h)^\top m_p + h^\top a_p, \qquad
    \sigma_p^2 = \phi(h)^\top S_p \phi(h).
    $$

    The frequencies are drawn once at unit lengthscale and stay fixed, so the
    lengthscale and the variance can be learned (the ``prior-fixed`` scheme of
    Cutajar et al., 2017). The full covariance $S_p$ is richer than their
    diagonal one. For a layer whose frequencies are sample sites, see
    ``pyrox_nn.DeepVSSGP``.

    Attributes:
        frequencies: $\Omega$, shape ``(D, F)``, at unit lengthscale. No gradient
            reaches them; leave them out of a weight decay.
        lengthscale: $\ell$, a scalar or one per input.
        variance: $\sigma_f^2$.
        guide: A `WhitenedGuide` whose fields have a leading axis of length ``P``.
        linear: The mean $h^\top A$, shape ``(D, P)``, or ``None``.
    """

    frequencies: Float[Array, "D F"]
    lengthscale: Float[Array, ""] | Float[Array, " D"]
    variance: Float[Array, ""]
    guide: WhitenedGuide
    linear: Float[Array, "D P"] | None = None

    @classmethod
    def init(
        cls,
        key: Array,
        kernel: Kernel,
        in_features: int,
        out_features: int,
        *,
        num_features: int = 64,
        linear: Float[Array, "D P"] | None = None,
        scale: float = 1.0,
        dtype: DTypeLike | None = None,
    ) -> RandomFeatureLayer:
        """Draw the frequencies from the spectral density of ``kernel``.

        Args:
            key: PRNG key of the frequencies.
            kernel: A stationary kernel with a spectral sampler (`RBF`,
                `Matern`, `RationalQuadratic`, or their kernellib counterparts).
            in_features: Number of inputs ``D``.
            out_features: Number of outputs ``P``.
            num_features: Number of frequencies ``F``, for ``2F`` weights.
            linear: The linear mean, shape ``(D, P)``.
            scale: Standard deviation of the weights; 1 is the prior.
            dtype: Of the frequencies and weights; JAX's default float if ``None``.

        Raises:
            NotImplementedError: For a kernel without a spectral sampler.
        """
        dtype = jnp.result_type(float if dtype is None else dtype)
        variance, lengthscale, omega, _, _ = draw_rff_cosine_basis(
            kernel,
            key,
            n_paths=1,
            n_features=num_features,
            in_features=in_features,
            dtype=dtype,
        )
        return cls(
            frequencies=omega[0],
            lengthscale=lengthscale,
            variance=variance,
            guide=_whitened_guides(out_features, 2 * num_features, scale, dtype),
            linear=linear,
        )

    def features(self, h: Float[Array, "N D"]) -> Float[Array, "N 2*F"]:
        r"""The columns $\phi(h)$, whose products approximate the kernel."""
        num_features = self.frequencies.shape[1]
        # a draw, not a parameter: trained, the waves would leave the kernel
        omega = jax.lax.stop_gradient(self.frequencies)
        unit = jax.vmap(lambda x: rff_forward(omega, 1.0, num_features, x))(
            h / self.lengthscale
        )
        return jnp.sqrt(self.variance) * unit

    @property
    def out_features(self) -> int:
        """Number of outputs ``P``, independent GPs that share one kernel."""
        return self.guide.mean.shape[0]

    def kl_divergence(self) -> Float[Array, ""]:
        """KL divergence of the weights to their prior, summed over the outputs."""
        return _kl_divergence(self.guide)

    def __call__(
        self, h: Float[Array, "N D"]
    ) -> tuple[Float[Array, "N P"], Float[Array, "N P"]]:
        """Mean and variance of each output at each input."""
        phi = self.features(h)
        guide = _lower(self.guide)
        # μ = φ m
        mean = phi @ guide.mean.T
        # σ² = ‖Lᵀ φ‖²
        var = jnp.sum((phi @ guide.scale_tril) ** 2, axis=-1).T
        return _add_linear(mean, h, self.linear), var

    def sample_paths(
        self,
        key: Array,
        n_paths: int = 1,
        *,
        n_features: int = 512,
        features: AbstractFeatureMap | None = None,
    ) -> Callable[[Float[Array, "S N D"]], Float[Array, "S N P"]]:
        """Draw the layer's functions, by drawing its weights.

        Args:
            key: PRNG key.
            n_paths: Number of draws ``S``. The outputs are independent.
            n_features: Not used; the layer has its own features.
            features: Must be ``None``, for the same reason.

        Returns:
            A function of ``(S, N, D)`` inputs, path ``s`` at its own inputs.
        """
        if features is not None:
            raise ValueError("A RandomFeatureLayer draws from its own features.")
        return _FeaturePaths(self, _weight_draws(self.guide, key, n_paths))


class _ParallelPaths(eqx.Module):
    paths: tuple[Callable[[Float[Array, "S N D"]], Float[Array, "S N _"]], ...]

    def __call__(self, h: Float[Array, "S N D"]) -> Float[Array, "S N P"]:
        return jnp.concatenate([path(h) for path in self.paths], axis=-1)


class ParallelLayer(eqx.Module):
    r"""Several layers on the same input, their outputs side by side.

    With one `InducingLayer` per output, each output has its own kernel and its
    own inducing inputs: a warp of longitude over hundreds of kilometres next to
    a warp of depth over tens of metres. The layers can be of different kinds.

    Attributes:
        layers: The layers, in the order of their outputs.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, InducingLayer, ParallelLayer, SparseGPPrior
        >>> Z = jnp.linspace(-1.0, 1.0, 5)[:, None]
        >>> slow = InducingLayer.init(SparseGPPrior(RBF(init_lengthscale=2.0), Z=Z), 1)
        >>> fast = InducingLayer.init(SparseGPPrior(RBF(init_lengthscale=0.1), Z=Z), 1)
        >>> mean, var = ParallelLayer([slow, fast])(jnp.zeros((4, 1)))
        >>> mean.shape
        (4, 2)
    """

    layers: tuple[DeepLayer, ...]

    def __init__(self, layers: Sequence[DeepLayer]):
        if not layers:
            raise ValueError("ParallelLayer needs at least one layer.")
        self.layers = tuple(layers)

    @property
    def out_features(self) -> int:
        """Number of outputs ``P`` of all layers together."""
        return sum(layer.out_features for layer in self.layers)

    def kl_divergence(self) -> Float[Array, ""]:
        """The sum of the layers' penalties."""
        return jnp.sum(jnp.stack([layer.kl_divergence() for layer in self.layers]))

    def __call__(
        self, h: Float[Array, "N D"]
    ) -> tuple[Float[Array, "N P"], Float[Array, "N P"]]:
        """Mean and variance of each output at each input."""
        # sublayers that share a kernel share one draw of its settings
        with composite_call_context(_layer_kernels(self.layers)):
            moments = [layer(h) for layer in self.layers]
        mean = jnp.concatenate([mean for mean, _ in moments], axis=-1)
        var = jnp.concatenate([var for _, var in moments], axis=-1)
        return mean, var

    def sample_paths(
        self,
        key: Array,
        n_paths: int = 1,
        *,
        n_features: int = 512,
        features: Sequence[Any] | None = None,
    ) -> Callable[[Float[Array, "S N D"]], Float[Array, "S N P"]]:
        """Draw the functions of every layer.

        Args:
            key: PRNG key.
            n_paths: Number of draws ``S``.
            n_features: Passed on to the layers.
            features: One entry per layer, or ``None``.

        Returns:
            A function of ``(S, N, D)`` inputs, path ``s`` at its own inputs.
        """
        with composite_call_context(_layer_kernels(self.layers)):
            paths = _draw_layers(
                self.layers, key, n_paths, n_features=n_features, features=features
            )
        return _ParallelPaths(paths)


class _FunctionPaths(eqx.Module):
    function: Callable[[Float[Array, "N D"]], Float[Array, "N P"]]

    def __call__(self, h: Float[Array, "S N D"]) -> Float[Array, "S N P"]:
        values = self.function(einx.id("s n d -> (s n) d", h))
        return einx.id("(s n) p -> s n p", values, s=h.shape[0])


class FunctionLayer(eqx.Module):
    """A known or learned map without error bars, as a layer of a `DeepGP`.

    For a change of coordinates, such as longitude and latitude to a point on the
    sphere, or for a network. The arrays in ``function`` are trained with the rest
    of the stack. Batch a network with ``equinox.filter_vmap(network)``:
    ``jax.vmap(network)`` hides its arrays, and they would silently stay as they
    are. They have no penalty, so a prior on them is yours to add to the
    objective. Behind the first layer, `DeepGP.propagate` still moves the outputs
    by its least standard deviation, 1e-6.

    Attributes:
        function: Takes ``(N, D)`` inputs to ``(N, P)`` outputs.
        out_features: Number of outputs ``P``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import FunctionLayer
        >>> def circle(day):
        ...     angle = 2 * jnp.pi * day / 365.25
        ...     return jnp.concatenate([jnp.cos(angle), jnp.sin(angle)], axis=-1)
        >>> mean, var = FunctionLayer(circle, out_features=2)(jnp.zeros((4, 1)))
        >>> mean.shape, float(var.max())
        ((4, 2), 0.0)
    """

    function: Callable[[Float[Array, "N D"]], Float[Array, "N P"]]
    out_features: int = eqx.field(static=True)

    def kl_divergence(self) -> Float[Array, ""]:
        """Zero: the map has no weights with a prior."""
        return jnp.asarray(0.0)  # weakly typed, so float32 stays float32

    def __call__(
        self, h: Float[Array, "N D"]
    ) -> tuple[Float[Array, "N P"], Float[Array, "N P"]]:
        """The map's values, with variance zero."""
        mean = self.function(h)
        if mean.shape != (h.shape[0], self.out_features):
            raise ValueError(
                f"function returned shape {mean.shape}, expected "
                f"{(h.shape[0], self.out_features)}."
            )
        return mean, jnp.zeros_like(mean)

    def sample_paths(
        self,
        key: Array,
        n_paths: int = 1,
        *,
        n_features: int = 512,
        features: AbstractFeatureMap | None = None,
    ) -> Callable[[Float[Array, "S N D"]], Float[Array, "S N P"]]:
        """The map itself, the same for every path. No argument has an effect."""
        return _FunctionPaths(self.function)


def _draw_layers(
    layers: tuple[DeepLayer, ...],
    key: Array,
    n_paths: int,
    *,
    n_features: int,
    features: Sequence[Any] | None,
) -> tuple[Callable[[Float[Array, "S N D"]], Float[Array, "S N P"]], ...]:
    """The drawn functions of each layer, with an entry of ``features`` for each."""
    maps = (None,) * len(layers) if features is None else tuple(features)
    if len(maps) != len(layers):
        raise ValueError(
            f"features needs one entry per layer ({len(layers)}), got {len(maps)}."
        )
    return tuple(
        layer.sample_paths(layer_key, n_paths, n_features=n_features, features=fmap)
        for layer, fmap, layer_key in zip(
            layers, maps, jax.random.split(key, len(layers)), strict=True
        )
    )


def _layer_kernels(layers: Sequence[DeepLayer]) -> tuple[Kernel, ...]:
    """The kernels of the inducing layers, inside of `ParallelLayer` too."""
    kernels: list[Kernel] = []
    for layer in layers:
        if isinstance(layer, InducingLayer):
            kernels.append(layer.prior.kernel)
        elif isinstance(layer, ParallelLayer):
            kernels.extend(_layer_kernels(layer.layers))
    return tuple(kernels)


def _pass_on(h: Float[Array, "N D"], width: int) -> Float[Array, "D W"]:
    """A linear map that keeps as much of ``h`` as ``width`` columns can hold."""
    depth = h.shape[1]
    if width >= depth:
        return jnp.eye(depth, width, dtype=h.dtype)
    # fewer columns: the directions in which the data vary most, a (D, D) problem
    centred = h - h.mean(0)
    _, directions = jnp.linalg.eigh(einx.dot("n i, n j -> i j", centred, centred))
    return directions[:, ::-1][:, :width]


class SigmaPoints(eqx.Module):
    r"""Points and weights that stand for a standard normal between layers.

    Attributes:
        points: $\xi_s$, shape ``(S, W)``, with ``W`` the number of hidden
            outputs of all inner layers together.
        logits: Unnormalised log-weights, shape ``(S,)``.

    Examples:
        >>> import jax.random as jr
        >>> from pyrox_gp import SigmaPoints
        >>> sigma = SigmaPoints.init(jr.key(0), num_points=8, width=2)
        >>> sigma.points.shape
        (8, 2)
    """

    points: Float[Array, "S W"]
    logits: Float[Array, " S"]

    @classmethod
    def init(
        cls,
        key: Array,
        num_points: int,
        width: int,
        *,
        dtype: DTypeLike | None = None,
    ) -> SigmaPoints:
        """Random points with mean 0 and variance 1 in each column, equal weights.

        They are where learning starts: Jankowiak et al. (2020) learn the points
        and the weights together with the layers.
        """
        if num_points < 2:
            raise ValueError(f"num_points must be >= 2, got {num_points}.")
        dtype = jnp.result_type(float if dtype is None else dtype)
        points = jax.random.normal(key, (num_points, width), dtype)
        points = (points - points.mean(0)) / points.std(0)
        return cls(points=points, logits=jnp.zeros(num_points, dtype))

    @property
    def log_weights(self) -> Float[Array, " S"]:
        """The logarithms of the weights, which sum to one."""
        return jax.nn.log_softmax(self.logits)


class DeepGP(eqx.Module):
    r"""A stack of GP layers, $f(x) = f_L(\ldots f_1(x))$.

    Attributes:
        layers: `InducingLayer`, `RandomFeatureLayer`, `ParallelLayer`,
            `FunctionLayer` or any other `DeepLayer`, in any order.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from pyrox_gp import RBF, DeepGP, InducingLayer, SparseGPPrior
        >>> prior = SparseGPPrior(RBF(), Z=jnp.linspace(-1.0, 1.0, 5)[:, None])
        >>> inner = InducingLayer.init(prior, 1, linear=jnp.eye(1), scale=0.1)
        >>> deep = DeepGP([inner, InducingLayer.init(prior, 1)])
        >>> mean, var = deep.propagate(
        ...     jnp.zeros((4, 1)), jr.normal(jr.key(0), (10, 4, 1))
        ... )
        >>> mean.shape
        (10, 4, 1)
    """

    layers: tuple[DeepLayer, ...]

    def __init__(self, layers: Sequence[DeepLayer]):
        if not layers:
            raise ValueError("DeepGP needs at least one layer.")
        self.layers = tuple(layers)

    @classmethod
    def from_data(
        cls,
        X: Float[Array, "N D"],
        kernels: Sequence[Kernel],
        *,
        hidden: Sequence[int],
        num_inducing: int,
        key: Array,
        out_features: int = 1,
        inner_scale: float = 1e-2,
    ) -> DeepGP:
        r"""A stack of `InducingLayer` with start values that training can use.

        The inner layers start as linear maps $h^\top A_l$ that keep the input,
        with a small error bar (Salimbeni & Deisenroth, 2017): $A_l = I$ for as
        many outputs as inputs, the leading principal directions for fewer, and
        $[I, 0]$ for more. The inducing inputs of a layer are rows of the data,
        sent through the linear maps before it and picked by `init_inducing`.
        The last layer starts at its prior.

        Standardise the columns of ``X`` first: the principal directions depend
        on the units, and the linear maps have no offset. Picking costs
        $O(N M^2)$ per layer, so pass a subset of a large data set. A kernel with
        priors on its settings draws them for the picking: build the stack once,
        outside of the model and under a ``numpyro.handlers.seed``.

        Args:
            X: Inputs, or a representative subset of them.
            kernels: One kernel per layer, ``len(hidden) + 1`` of them. Kernel
                ``l`` reads the outputs of layer ``l - 1``.
            hidden: Number of outputs of each inner layer; empty for one layer.
            num_inducing: Inducing inputs ``M`` of each layer.
            key: PRNG key of the inducing inputs.
            out_features: Number of outputs of the last layer.
            inner_scale: Standard deviation of the inner layers' weights.

        Raises:
            ValueError: If the number of kernels does not fit ``hidden``.

        Examples:
            >>> import jax.random as jr
            >>> from pyrox_gp import RBF, DeepGP
            >>> X = jr.normal(jr.key(0), (200, 3))
            >>> deep = DeepGP.from_data(
            ...     X, [RBF(), RBF()], hidden=[2], num_inducing=20, key=jr.key(1)
            ... )
            >>> [layer.out_features for layer in deep.layers]
            [2, 1]
        """
        if len(kernels) != len(hidden) + 1:
            raise ValueError(
                f"{len(hidden)} hidden layers need {len(hidden) + 1} kernels, "
                f"got {len(kernels)}."
            )
        keys = jax.random.split(key, len(kernels))
        layers = []
        h = X
        with composite_call_context(tuple(kernels)):
            for kernel, width, layer_key in zip(
                kernels, (*hidden, None), keys, strict=True
            ):
                Z = init_inducing(h, num_inducing, kernel=kernel, key=layer_key)
                prior = SparseGPPrior(kernel, Z=Z)
                if width is None:
                    layers.append(InducingLayer.init(prior, out_features))
                else:
                    linear = _pass_on(h, width)
                    layers.append(
                        InducingLayer.init(
                            prior, width, linear=linear, scale=inner_scale
                        )
                    )
                    h = h @ linear
        return cls(layers)

    @property
    def hidden_width(self) -> int:
        """Number ``W`` of hidden outputs, over all layers but the last."""
        return sum(layer.out_features for layer in self.layers[:-1])

    def propagate(
        self,
        x: Float[Array, "N D"],
        noise: Float[Array, "S _ W"],
    ) -> tuple[Float[Array, "S N P"], Float[Array, "S N P"]]:
        r"""Send points through the inner layers, and return the last one's moments.

        An inner layer turns its mean and variance into the next input
        $h = \mu + \sigma \odot \epsilon$, with $\epsilon$ from ``noise``.

        The moments are right for each point on its own. They do not say how the
        errors of two points go together, so don't average over points with them:
        `DeepPathwiseSampler` draws whole functions for that.

        Args:
            x: Inputs, shape ``(N, D)``.
            noise: Standard normal numbers, ``S`` ways through the stack:
                ``(S, N, W)`` with own numbers for each input (samples), or
                ``(S, 1, W)`` with the same for all of them (sigma points). ``W``
                is `hidden_width`.

        Returns:
            Mean and variance of the last layer for each way and input.
        """
        if noise.shape[-1] != self.hidden_width:
            raise ValueError(
                f"noise needs {self.hidden_width} numbers for each point, one per "
                f"hidden output, got {noise.shape[-1]}."
            )
        ways, num = noise.shape[0], x.shape[0]
        h = jnp.broadcast_to(x, (ways, *x.shape))
        start = 0
        # layers that share a kernel share one draw of its settings
        with composite_call_context(_layer_kernels(self.layers)):
            for layer in self.layers[:-1]:
                stop = start + layer.out_features
                mean, var = self._layer(layer, h, ways, num)
                # σ = √v, with a finite slope where v = 0
                std = jnp.sqrt(jnp.maximum(var, 1e-12))
                h = mean + std * noise[..., start:stop]
                start = stop
            return self._layer(self.layers[-1], h, ways, num)

    @staticmethod
    def _layer(
        layer: DeepLayer, h: Float[Array, "S N D"], ways: int, num: int
    ) -> tuple[Float[Array, "S N P"], Float[Array, "S N P"]]:
        """One layer on all ways at once, so that its matrices are built once."""
        mean, var = layer(h.reshape(ways * num, -1))
        return mean.reshape(ways, num, -1), var.reshape(ways, num, -1)

    def kl_divergence(self) -> Float[Array, ""]:
        """The sum of the layers' KL divergences to their priors."""
        return jnp.sum(jnp.stack([layer.kl_divergence() for layer in self.layers]))

    def log_predictive(
        self,
        x: Float[Array, "N D"],
        y: Float[Array, " N"] | Float[Array, "N P"],
        noise: Float[Array, "S _ W"],
        likelihood: GaussianLikelihood,
        *,
        log_weights: Float[Array, " S"] | None = None,
    ) -> Float[Array, " N"]:
        r"""Log-density of each reading under the mixture over the ways through.

        $$
        \log \sum_s w_s \prod_p \mathcal{N}(y_{np}; \mu_{sp}(x_n),
          \sigma_{sp}^2(x_n) + \sigma_\varepsilon^2)
        $$

        Several outputs are independent for one way through, and depend on each
        other in the mixture, because they share the hidden layers.

        Args:
            x: Inputs.
            y: One reading per input, or one per input and output.
            noise: As in `propagate`.
            likelihood: The noise of a reading.
            log_weights: Log-weights of the ways; equal ones when ``None``.
        """
        mean, var = self.propagate(x, noise)
        y = _readings(y, mean)
        total = var + _noise_columns(likelihood)
        each = -0.5 * (jnp.log(2 * jnp.pi * total) + (y - mean) ** 2 / total)
        each = einx.sum("s n [p]", each)
        if log_weights is None:
            log_weights = jnp.full(each.shape[0], -jnp.log(each.shape[0]))
        return logsumexp(each + log_weights[:, None], axis=0)


class DeepPathwiseFunction(eqx.Module):
    """Functions drawn from a `DeepGP` by `DeepPathwiseSampler`.

    Attributes:
        layers: The drawn functions of each layer.
        n_paths: Number of draws ``S``.
    """

    layers: tuple[Callable[[Float[Array, "S N D"]], Float[Array, "S N P"]], ...]
    n_paths: int = eqx.field(static=True)

    def __call__(self, X_star: Float[Array, "N D"]) -> Float[Array, "S N P"]:
        """The draws at ``X_star``, the same functions at every call."""
        h = einx.id("n d -> s n d", X_star, s=self.n_paths)
        for layer in self.layers:
            h = layer(h)
        return h


class DeepPathwiseSampler(eqx.Module):
    r"""Draws whole functions from a `DeepGP`.

    A draw of $f = f_L \circ \cdots \circ f_1$ is one function per layer,
    composed. For output $p$ of an `InducingLayer`, with $\tilde f_p$ a prior path
    and $u_p$ a draw of the inducing values (Wilson et al., 2020),

    $$
    f_p(h) = \tilde f_p(h) + k(h, Z) K_{ZZ}^{-1} (u_p - \tilde f_p(Z)) + h^\top a_p,
    $$

    and for a `RandomFeatureLayer` it is $\phi(h)^\top w_p + h^\top a_p$.

    Every draw is a map, so the spread of an average over the map is its error
    bar. `DeepGP.propagate` can't give that: its random numbers belong to points.
    A call costs $O(S P N (F + M))$ for each layer and never forms a covariance
    of the test points; one path at a time is in memory.

    Attributes:
        deep: The stack.
        n_features: Random cosines of the prior paths of the inducing layers.
        features: For each layer a kernellib feature map to use instead, or
            ``None``; for a `ParallelLayer` again one entry per layer. Needed
            where the kernel has no spectral sampler, such as a season or a
            kernel on the sphere; see `PathwiseSampler`.

    Examples:
        >>> import jax.numpy as jnp, jax.random as jr
        >>> from pyrox_gp import (
        ...     RBF, DeepGP, DeepPathwiseSampler, InducingLayer, SparseGPPrior
        ... )
        >>> prior = SparseGPPrior(RBF(), Z=jnp.linspace(-1.0, 1.0, 5)[:, None])
        >>> inner = InducingLayer.init(prior, 1, linear=jnp.eye(1), scale=0.1)
        >>> deep = DeepGP([inner, InducingLayer.init(prior, 1)])
        >>> maps = DeepPathwiseSampler(deep).sample_paths(jr.key(0), n_paths=8)
        >>> cells = jnp.linspace(-1.0, 1.0, 100)[:, None]
        >>> maps(cells).shape
        (8, 100, 1)
        >>> error_bar = maps(cells).mean(axis=1).std(axis=0)  # of the mean
    """

    deep: DeepGP
    n_features: int = eqx.field(static=True, default=512)
    features: tuple[Any, ...] | None = None

    def sample_paths(self, key: Array, n_paths: int = 1) -> DeepPathwiseFunction:
        """Draw ``n_paths`` functions, which take ``(N, D)`` inputs.

        A kernel with priors on its settings draws them once for all paths.
        """
        layers = self.deep.layers
        with composite_call_context(_layer_kernels(layers)):
            drawn = _draw_layers(
                layers,
                key,
                n_paths,
                n_features=self.n_features,
                features=self.features,
            )
        return DeepPathwiseFunction(layers=drawn, n_paths=n_paths)

    def __call__(
        self, key: Array, X_star: Float[Array, "N D"], n_paths: int = 1
    ) -> Float[Array, "S N P"]:
        """Convenience wrapper for ``sample_paths(key, n_paths)(X_star)``."""
        return self.sample_paths(key, n_paths)(X_star)


def _noise_columns(
    likelihood: GaussianLikelihood,
) -> Float[Array, ""] | Float[Array, "N 1"]:
    """The noise variance, one or one per input, against ``(S, N, P)`` moments."""
    noise_var = jnp.asarray(likelihood.noise_var)
    return einx.id("n -> n 1", noise_var) if noise_var.ndim == 1 else noise_var


def _readings(
    y: Float[Array, " N"] | Float[Array, "N P"], mean: Float[Array, "S N P"]
) -> Float[Array, "N P"]:
    """``y`` with an axis for the outputs, checked against the last layer."""
    outputs = mean.shape[1:]
    columns = einx.id("n -> n 1", y) if y.ndim == 1 else y
    if columns.shape != outputs:
        raise ValueError(
            f"The last layer gives {outputs[1]} outputs for {outputs[0]} inputs, so "
            f"y needs shape {outputs}"
            + (", or (N,) for one output" if y.ndim == 1 else "")
            + f"; got {y.shape}."
        )
    return columns


def deep_gp_elbo(
    deep: DeepGP,
    likelihood: Likelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"] | Float[Array, "N P"],
    key: Array,
    *,
    num_samples: int = 1,
    num_data: int | None = None,
    integrator: GaussxIntegrator | None = None,
    beta: float = 1.0,
    data: Mapping[str, Array] | None = None,
    mask: Bool[Array, " N"] | Bool[Array, "N P"] | None = None,
) -> Float[Array, ""]:
    r"""The doubly stochastic bound of a deep GP (Salimbeni & Deisenroth, 2017).

    $$
    \mathcal{L} = \frac{N}{B} \sum_{n} \mathbb{E}\!\left[
      \mathbb{E}_{q(f_n \mid h_n)} \log p(y_n \mid f_n) \right]
      - \beta \sum_l \mathrm{KL}[q(w_l) \Vert p(w_l)],
    $$

    with the outer average over samples $h_n$ of the last layer's input. It is
    random, and unbiased for the bound and its gradient.

    Args:
        deep: The stack.
        likelihood: Observation model.
        X: Inputs, all of them or a random batch.
        y: One reading per input, or ``(N, P)`` for a last layer with ``P``
            outputs, which share the likelihood: scale them alike.
        key: PRNG key of the samples between the layers.
        num_samples: Samples per input.
        num_data: Size $N$ of the whole data set when ``X``, ``y`` are a batch.
        integrator: gaussx integrator of the last expectation; required for a
            likelihood that is not a `GaussianLikelihood`.
        beta: Weight of the KL terms, as in `pyrox_gp.svgp_elbo`.
        data: Extra arrays with one row per input, as in `pyrox_gp.svgp_elbo`; the
            outputs share them.
        mask: ``True`` where a reading exists, in the shape of ``y``. The others
            don't count and may be NaN.

    Returns:
        A scalar (higher is better).

    Raises:
        ValueError: If a non-conjugate likelihood comes without an integrator, or
            the likelihood reads several latent functions.
    """
    _check_scalar_latent(likelihood)
    noise = jax.random.normal(
        key, (num_samples, X.shape[0], deep.hidden_width), dtype=X.dtype
    )
    mean, var = deep.propagate(X, noise)
    mask = check_mask(mask, y.shape)
    if mask is not None:
        mask = _readings(mask, mean)
    y = _readings(y, mean)

    # one noise variance, or one per output or reading
    noise_var = None
    if isinstance(likelihood, GaussianLikelihood):
        noise_var = jnp.broadcast_to(_noise_columns(likelihood), y.shape)

    def one_output(
        y_p: Array, mask_p: Array | None, noise_p: Array | None, mean_p, var_p
    ) -> Float[Array, ""]:
        model = likelihood if noise_p is None else GaussianLikelihood(noise_p)
        return _expected_log_likelihood(
            model, y_p, mean_p, var_p, integrator, X, data, mask_p
        )

    per_output = jax.vmap(one_output, in_axes=-1)
    ells = jax.vmap(lambda m, v: per_output(y, mask, noise_var, m, v).sum())(mean, var)
    kl = beta * deep.kl_divergence()
    return _batch_scale(num_data, y.shape[0]) * ells.mean() - kl


def deep_gp_predictive_objective(
    deep: DeepGP,
    likelihood: GaussianLikelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"] | Float[Array, "N P"],
    key: Array,
    *,
    num_samples: int = 8,
    beta: float = 1.0,
    num_data: int | None = None,
) -> Float[Array, ""]:
    r"""Fits a deep GP for its predictions: the logarithm of the average.

    $$
    \frac{N}{B} \sum_n \log \frac{1}{S} \sum_s \mathcal{N}\!\left(y_n;
      \mu_s(x_n), \sigma_s^2(x_n) + \sigma_\varepsilon^2 \right)
      - \beta \sum_l \mathrm{KL}[q(w_l) \Vert p(w_l)]
    $$

    `deep_gp_elbo` averages the logarithms over the samples $s$ between the
    layers, and so punishes every difference between them. Here two samples may
    disagree, on either side of a front for example, as long as one explains the
    reading. The hidden layers then learn an uncertainty that `deep_gp_elbo`
    trains away.

    Three things to know:

    * It is not a bound on the evidence. Don't choose kernels by it.
    * Give the noise a least value or a prior. Without one the fit can shrink it
      to nothing and is then too sure of itself.
    * The logarithm of a sample average is biased low, by $O(1/S)$, so
      ``num_samples`` is part of the objective. From 4 to 8 on it hardly matters.

    `deep_sigma_point_objective` does the same with a few learned points in place
    of random samples.

    Args:
        deep: The stack.
        likelihood: Gaussian noise; the average has no closed form otherwise.
        X: Inputs, all of them or a random batch.
        y: One reading per input, or ``(N, P)`` for a last layer with ``P``
            outputs, which share the likelihood: scale them alike.
        key: PRNG key of the samples between the layers.
        num_samples: Samples $S$ per input.
        beta: Weight of the penalty.
        num_data: Size $N$ of the whole data set when ``X``, ``y`` are a batch.

    Returns:
        A scalar (higher is better).
    """
    noise = jax.random.normal(
        key, (num_samples, X.shape[0], deep.hidden_width), dtype=X.dtype
    )
    fit = deep.log_predictive(X, y, noise, likelihood).sum()
    return _batch_scale(num_data, y.shape[0]) * fit - beta * deep.kl_divergence()


def deep_sigma_point_objective(
    deep: DeepGP,
    sigma: SigmaPoints,
    likelihood: GaussianLikelihood,
    X: Float[Array, "N D"],
    y: Float[Array, " N"] | Float[Array, "N P"],
    *,
    beta: float = 1.0,
    num_data: int | None = None,
) -> Float[Array, ""]:
    r"""The objective of a deep sigma point process (Jankowiak et al., 2020).

    $$
    \frac{N}{B} \sum_n \log \sum_s w_s \, \mathcal{N}\!\left(y_n;
      \mu_s(x_n), \sigma_s^2(x_n) + \sigma_\varepsilon^2 \right)
      - \beta \sum_l \mathrm{KL}[q(w_l) \Vert p(w_l)].
    $$

    The logarithm is outside of the average, so this is the penalised
    log-likelihood of a finite mixture, without random numbers. It is not a
    bound on the evidence of a deep GP. With one layer there is nothing to pass
    on, and it is the parametric GP regression of Jankowiak et al. (2020b).

    Args:
        deep: The stack.
        sigma: Points and weights, with ``width=deep.hidden_width``.
        likelihood: Gaussian noise; the mixture has no closed form otherwise.
        X: Inputs, all of them or a random batch.
        y: One reading per input, or ``(N, P)`` for a last layer with ``P``
            outputs, which share the likelihood: scale them alike.
        beta: Weight of the penalty.
        num_data: Size $N$ of the whole data set when ``X``, ``y`` are a batch.

    Returns:
        A scalar (higher is better).
    """
    fit = deep.log_predictive(
        X, y, sigma.points[:, None], likelihood, log_weights=sigma.log_weights
    ).sum()
    return _batch_scale(num_data, y.shape[0]) * fit - beta * deep.kl_divergence()


__all__ = [
    "DeepGP",
    "DeepLayer",
    "DeepPathwiseFunction",
    "DeepPathwiseSampler",
    "FunctionLayer",
    "InducingLayer",
    "ParallelLayer",
    "RandomFeatureLayer",
    "SigmaPoints",
    "deep_gp_elbo",
    "deep_gp_predictive_objective",
    "deep_sigma_point_objective",
]
