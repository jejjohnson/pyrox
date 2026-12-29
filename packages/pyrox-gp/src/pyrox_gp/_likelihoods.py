"""Observation models for GP inference.

Three kinds of likelihood ship in this module:

* **Observation models over gaussx** — `GaussianLikelihood`,
  `BernoulliLikelihood`, `PoissonLikelihood`, `StudentTLikelihood`,
  `SoftmaxLikelihood` and `HeteroscedasticGaussianLikelihood` are
  `pyrox.likelihoods.AbstractObservation` subclasses: ``build(y, theta,
  data)`` returns the gaussx likelihood of the same name holding ``y``, and
  the inference strategies take their log densities, derivatives and
  expectations from it. Inputs pass through ``data`` (``{"X": X}``). Their
  hyperparameters (``noise_var``, ``df``, ``scale``) are fields, so they
  declare no `theta_spec` and `build` ignores ``theta``.
  `GaussianLikelihood` subclasses `pyrox.likelihoods.GaussianLikelihood`, so
  the closed-form ELBO paths that dispatch on the core class keep it.
* **Generic wrapper** — `DistLikelihood` is `pyrox.likelihoods.DistLikelihood`,
  the core observation model over any ``numpyro.distributions.Distribution``
  (``make_dist(eta_i, theta, data_i)``, or the old one-argument ``f -> dist``).
  Its `build` returns the arguments of `gaussx_infer.CallableLikelihood`, since the
  core imports no gaussx; `_gaussx_likelihood` wraps them, so the inference
  strategies take its derivatives and expectations from gaussx too.
* `SoftmaxLikelihood` and `HeteroscedasticGaussianLikelihood` are
  multi-latent (``latent_dim > 1``); their ``log_prob`` works, but every
  inference routine is over one latent function and rejects them (pyrox#48).

All of them satisfy the `pyrox_gp.Likelihood` protocol,
``log_prob(f, y, X=None) -> scalar``, summed over points; for the
observation models over gaussx it is ``build(y, {}, {"X": X}).log_prob(f)``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Literal

import equinox as eqx
import gaussx_infer
import jax.numpy as jnp
import jax.scipy as jsp
import numpyro.distributions as nd
from jaxtyping import Array, ArrayLike, Float, Int, PyTree
from numpyro.distributions.transforms import SoftplusTransform
from pyrox.likelihoods import (
    AbstractObservation,
    DistLikelihood,
    GaussianLikelihood as _CoreGaussianLikelihood,
    _at_site,
    _observation_site_log_prob,
    _site_parameters,
)

from pyrox_gp._protocols import Likelihood


class _GPObservation(AbstractObservation, Likelihood):
    r"""Base of pyrox-gp's observation models: `build` and the summed ``log_prob``.

    A subclass defines `build` (and, if it has more than one latent per site,
    `_gaussx_latents`); ``log_prob(f, y, X)`` then evaluates the gaussx
    likelihood that `build` returns, with ``X`` in ``data["X"]``. The latents
    ``f`` and the observations ``y`` broadcast against each other over the
    sites (``f`` carries a trailing ``latent_dim`` axis when it is above 1),
    and the result is summed over every broadcast site, as numpyro's
    ``log_prob(...).sum()`` was. ``X`` is passed as given.
    """

    def _gaussx_latents(
        self, f: Float[Array, " N"] | Float[Array, "N L"]
    ) -> Float[Array, " NL"]:
        """Site latents ``(N,)`` or ``(N, latent_dim)`` in `build`'s layout."""
        return f

    def log_prob(
        self,
        f: Float[Array, " ..."],
        y: Float[Array, " ..."],
        X: Float[Array, " ..."] | None = None,
    ) -> Float[Array, ""]:
        r"""$\log p(y \mid f) = \sum_i \log p(y_i \mid f_i)$, through `build`."""
        latent_dim = self.latent_dim
        f = jnp.asarray(f)
        site_shape = f.shape if latent_dim == 1 else f.shape[:-1]
        shape = jnp.broadcast_shapes(site_shape, jnp.shape(y))
        y_sites = jnp.reshape(jnp.broadcast_to(y, shape), (-1,))
        if latent_dim == 1:
            f_sites = jnp.reshape(jnp.broadcast_to(f, shape), (-1,))
        else:
            f_sites = jnp.reshape(
                jnp.broadcast_to(f, (*shape, latent_dim)), (-1, latent_dim)
            )
        data = {} if X is None else {"X": X}
        return self.build(y_sites, {}, data).log_prob(self._gaussx_latents(f_sites))


def _gaussx_likelihood(
    observation: AbstractObservation,
    y: Array,
    theta: dict[str, Array],
    data: Mapping[str, ArrayLike],
) -> gaussx_infer.AbstractLikelihood:
    """The gaussx likelihood of ``observation`` holding ``y``.

    `build` returns it, except for the core `DistLikelihood`, whose `build`
    returns the ``(log_density, data)`` pair of `gaussx_infer.CallableLikelihood`
    (the core imports no gaussx), wrapped here.
    """
    built = observation.build(y, theta, data)
    if isinstance(observation, DistLikelihood):
        return gaussx_infer.CallableLikelihood(*built)
    return built


def _observation_sites(
    observation: AbstractObservation, y: Float[Array, " N"], data: Mapping[str, Array]
) -> PyTree:
    """The per-site data `_site_log_prob` reads, a leading site axis on every leaf.

    ``(parameters, y, data)``, where ``parameters`` holds the observation model's
    parameters that have one value per reading (`_site_parameters`).
    """
    return _site_parameters(observation, y), y, data


def _site_log_prob(
    observation: AbstractObservation, f_i: Float[Array, ""], site: PyTree
) -> Float[Array, ""]:
    r"""$\log p(y_i \mid f_i)$ at one site, from the gaussx likelihood `build` gives.

    `pyrox.likelihoods._observation_site_log_prob`, the adapter pyrox-ssm
    shares, with `_gaussx_likelihood` as its ``build`` so a `DistLikelihood`
    is wrapped into `gaussx_infer.CallableLikelihood`. ``site`` is one site's slice
    of `_observation_sites`.
    """
    parameters, y_i, data_i = site
    observation = _at_site(observation, parameters)
    return _observation_site_log_prob(
        observation,
        f_i,
        y_i,
        data_i,
        build=lambda y, theta, data: _gaussx_likelihood(observation, y, theta, data),
    )


def _gaussian_site_log_density(
    f_i: Float[Array, ""], site: Mapping[str, Float[Array, ""]]
) -> Float[Array, ""]:
    r"""$\log N(y_i; f_i, \sigma_i^2)$ at one site."""
    scale = jnp.sqrt(site["noise_var"])
    return jnp.asarray(nd.Normal(f_i, scale).log_prob(site["y"]))


class GaussianLikelihood(_GPObservation, _CoreGaussianLikelihood):
    r"""Gaussian observation model $p(y \mid f) = N(y \mid f, \sigma^2)$, over
    `gaussx_infer.GaussianLikelihood`.

    The only likelihood with a closed-form expected log-likelihood, so
    `svgp_elbo` and `ConjugateVI` take the analytical Titsias path for it. It
    subclasses `pyrox.likelihoods.GaussianLikelihood`, so every closed-form
    path that dispatches on the core class takes it too.

    Attributes:
        noise_var: Observation noise variance $\sigma^2$: a scalar, or one value
            per reading.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import GaussianLikelihood
        >>> lik = GaussianLikelihood(noise_var=1.0)
        >>> type(lik.build(jnp.zeros(2), {}, {})).__name__
        'GaussianLikelihood'
        >>> float(lik.log_prob(jnp.zeros(1), jnp.zeros(1)))
        -0.918...
    """

    name: str = eqx.field(static=True, default="gaussian", repr=False, kw_only=True)

    def build(
        self, y: Array, theta: dict[str, Array], data: Mapping[str, ArrayLike]
    ) -> gaussx_infer.GaussianLikelihood | gaussx_infer.CallableLikelihood:
        """`gaussx_infer.GaussianLikelihood` holding ``y`` at ``noise_var``.

        That class takes one noise value, so with one per reading it is a
        `gaussx_infer.CallableLikelihood` over the same density.
        """
        parameters = _site_parameters(self, y)
        if parameters:
            return gaussx_infer.CallableLikelihood(
                _gaussian_site_log_density, {"y": y, **parameters}
            )
        return gaussx_infer.GaussianLikelihood(y, self.noise_var)  # ty: ignore[invalid-argument-type]


def _probit_site_log_density(
    f_i: Float[Array, ""], site: Mapping[str, Float[Array, ""]]
) -> Float[Array, ""]:
    r"""$\log \Phi(s_i f_i)$ with $s_i = 2 y_i - 1$ at one site."""
    return jsp.special.log_ndtr((2.0 * site["y"] - 1.0) * f_i)


class BernoulliLikelihood(_GPObservation):
    r"""Binary classification likelihood with a logit or a probit link.

    $p(y \mid f) = \mathrm{Bernoulli}(\sigma(f))$ where $\sigma$ is the
    logistic function (over `gaussx_infer.BernoulliLikelihood`), or the standard
    normal distribution function $\Phi$ for ``link="probit"``. Targets ``y`` are
    ``{0, 1}`` valued. Scalar latent (``latent_dim = 1``).

    The probit is computed as $\log \Phi(s f)$ with $s = 2y - 1$, whose value stays
    right far in the tails. ``Bernoulli(probs=cdf(f))`` does not: NumPyro clips the
    probability, so at $f = 40$ with $y = 0$ it gives $-36$ instead of $-804.6$.

    Attributes:
        link: ``"logit"`` (the default) or ``"probit"``.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import BernoulliLikelihood
        >>> lik = BernoulliLikelihood()
        >>> site = lik.build(jnp.array([1.0, 0.0]), {}, {})
        >>> bool(jnp.allclose(site.log_prob(jnp.zeros(2)), 2.0 * jnp.log(0.5)))
        True
        >>> probit = BernoulliLikelihood(link="probit")
        >>> float(probit.log_prob(jnp.array([40.0]), jnp.array([0.0])))
        -804.6...
    """

    link: Literal["logit", "probit"] = eqx.field(static=True, default="logit")
    name: str = eqx.field(static=True, default="bernoulli", repr=False, kw_only=True)

    def __check_init__(self) -> None:
        if self.link not in ("logit", "probit"):
            raise ValueError(f"link must be 'logit' or 'probit', got {self.link!r}.")

    def build(
        self, y: Array, theta: dict[str, Array], data: Mapping[str, ArrayLike]
    ) -> gaussx_infer.BernoulliLikelihood | gaussx_infer.CallableLikelihood:
        """The gaussx likelihood holding ``y``.

        `gaussx_infer.BernoulliLikelihood` for the logit, and a
        `gaussx_infer.CallableLikelihood` for the probit, which gaussx has no
        class for.
        """
        if self.link == "probit":
            return gaussx_infer.CallableLikelihood(_probit_site_log_density, {"y": y})
        return gaussx_infer.BernoulliLikelihood(y)

    def site_distribution(
        self,
        eta: Float[Array, " N"],
        theta: dict[str, Array],
        data: Mapping[str, ArrayLike],
    ) -> nd.Distribution:
        """`numpyro.distributions.Bernoulli` at the link of ``eta``."""
        if self.link == "probit":
            # logit Φ(f) = log Φ(f) − log Φ(−f), right in both tails
            eta = jsp.special.log_ndtr(eta) - jsp.special.log_ndtr(-eta)
        return nd.Bernoulli(logits=eta)


class PoissonLikelihood(_GPObservation):
    r"""Count likelihood with log link, over `gaussx_infer.PoissonLikelihood`.

    $p(y \mid f) = \mathrm{Poisson}(\exp(f))$. Targets ``y`` are non-negative
    integers. Scalar latent (``latent_dim = 1``).

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import PoissonLikelihood
        >>> float(PoissonLikelihood().log_prob(jnp.zeros(3), jnp.zeros(3)))
        -3.0
    """

    name: str = eqx.field(static=True, default="poisson", repr=False, kw_only=True)

    def build(
        self, y: Array, theta: dict[str, Array], data: Mapping[str, ArrayLike]
    ) -> gaussx_infer.PoissonLikelihood:
        """`gaussx_infer.PoissonLikelihood` holding ``y``."""
        return gaussx_infer.PoissonLikelihood(y)

    def site_distribution(
        self,
        eta: Float[Array, " N"],
        theta: dict[str, Array],
        data: Mapping[str, ArrayLike],
    ) -> nd.Distribution:
        """`numpyro.distributions.Poisson` with rate ``exp(eta)``."""
        return nd.Poisson(jnp.exp(eta))


class StudentTLikelihood(_GPObservation):
    r"""Heavy-tailed regression $p(y \mid f) = \mathrm{StudentT}(\nu, f, \sigma)$, over
    `gaussx_infer.StudentTLikelihood`.

    Robust to outliers — the heavier-than-Gaussian tails downweight
    observations that are far from the latent. Scalar latent
    (``latent_dim = 1``). Both ``df`` and ``scale`` are positive.

    Attributes:
        df: Degrees of freedom $\nu > 0$, a scalar or one value per reading.
            Smaller values give heavier tails. ``df -> infinity`` recovers the
            Gaussian.
        scale: Scale parameter $\sigma > 0$: a scalar, or one value per reading.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import StudentTLikelihood
        >>> lik = StudentTLikelihood(df=1.0, scale=1.0)
        >>> lp = lik.log_prob(jnp.zeros(1), jnp.zeros(1))
        >>> bool(jnp.allclose(lp, -jnp.log(jnp.pi)))
        True
    """

    _site_fields: ClassVar[tuple[str, ...]] = ("df", "scale")

    df: float | Float[Array, ""] | Float[Array, " N"]
    scale: float | Float[Array, ""] | Float[Array, " N"]
    name: str = eqx.field(static=True, default="student_t", repr=False, kw_only=True)

    def build(
        self, y: Array, theta: dict[str, Array], data: Mapping[str, ArrayLike]
    ) -> gaussx_infer.StudentTLikelihood:
        """`gaussx_infer.StudentTLikelihood` holding ``y`` at ``df`` and ``scale``."""
        return gaussx_infer.StudentTLikelihood(y, self.df, self.scale)  # ty: ignore[invalid-argument-type]

    def site_distribution(
        self,
        eta: Float[Array, " N"],
        theta: dict[str, Array],
        data: Mapping[str, ArrayLike],
    ) -> nd.Distribution:
        """`numpyro.distributions.StudentT` centred at ``eta``."""
        return nd.StudentT(self.df, eta, self.scale)


class SoftmaxLikelihood(_GPObservation):
    r"""Multi-class classification likelihood with softmax link, over
    `gaussx_infer.SoftmaxLikelihood`.

    Each observation has one latent function value per class:
    ``f`` has shape ``(N, num_classes)`` and
    $p(y_n \mid f_n) = \mathrm{Categorical}(\mathrm{softmax}(f_n))$.
    Targets ``y`` are integer class indices in ``[0, num_classes)``. The
    gaussx likelihood takes the latents flattened site by site
    (``f.reshape(-1)``).

    Multi-latent (``latent_dim = num_classes``). Every inference routine of
    the package is over one latent function and rejects it (pyrox#48); use
    ``log_prob`` in a NumPyro model with one `gp_sample` site per class.

    Attributes:
        num_classes: Number of output classes $C \geq 2$.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import SoftmaxLikelihood
        >>> lik = SoftmaxLikelihood(num_classes=3)
        >>> lik.latent_dim
        3
        >>> lp = lik.log_prob(jnp.zeros((2, 3)), jnp.array([0, 2]))
        >>> bool(jnp.allclose(lp, 2.0 * jnp.log(1.0 / 3.0)))
        True
    """

    num_classes: int = eqx.field(static=True)
    name: str = eqx.field(static=True, default="softmax", repr=False, kw_only=True)

    def __init__(self, num_classes: int) -> None:
        if num_classes < 2:
            msg = f"num_classes must be >= 2, got {num_classes}"
            raise ValueError(msg)
        self.num_classes = num_classes

    @property
    def latent_dim(self) -> int:
        """Latents per site, ``num_classes``."""
        return self.num_classes

    def _gaussx_latents(self, f: Float[Array, "N C"]) -> Float[Array, " NC"]:
        # (N, C) → (N C), site by site
        return jnp.reshape(f, (-1,))

    def build(
        self,
        y: Int[Array, " N"],
        theta: dict[str, Array],
        data: Mapping[str, ArrayLike],
    ) -> gaussx_infer.SoftmaxLikelihood:
        """`gaussx_infer.SoftmaxLikelihood` holding ``y`` over ``num_classes``
        classes."""
        return gaussx_infer.SoftmaxLikelihood(y, self.num_classes)


class HeteroscedasticGaussianLikelihood(_GPObservation):
    r"""Gaussian regression with input-dependent noise, over
    `gaussx_infer.HeteroscedasticGaussianLikelihood`.

    Each observation consumes two latents — the mean and the
    log-noise-standard-deviation:
    $p(y_n | f_n^{(0)}, f_n^{(1)}) = N(y_n | f_n^{(0)}, e^{2 f_n^{(1)}})$.

    gaussx's likelihood takes the noise standard deviation as
    $\mathrm{softplus}(g_n)$ and the two latent columns concatenated, so the
    second column enters it as $g_n = \mathrm{softplus}^{-1}(e^{f_n^{(1)}})$:
    the same density, with gaussx's numerics.

    Multi-latent (``latent_dim = 2``). Every inference routine of the package
    is over one latent function and rejects it (pyrox#48); use ``log_prob`` in
    a NumPyro model with two `gp_sample` sites.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import HeteroscedasticGaussianLikelihood
        >>> lik = HeteroscedasticGaussianLikelihood()
        >>> lp = lik.log_prob(jnp.zeros((1, 2)), jnp.zeros(1))
        >>> bool(jnp.allclose(lp, -0.5 * jnp.log(2.0 * jnp.pi)))
        True
    """

    latent_dim: int = eqx.field(static=True, default=2)
    name: str = eqx.field(
        static=True, default="heteroscedastic_gaussian", repr=False, kw_only=True
    )

    def _gaussx_latents(self, f: Float[Array, "N 2"]) -> Float[Array, " 2N"]:
        # σₙ = exp(fₙ⁽¹⁾) = softplus(gₙ), so gₙ = softplus⁻¹(exp(fₙ⁽¹⁾))
        noise_latent = SoftplusTransform().inv(jnp.exp(f[:, 1]))
        # (f⁽⁰⁾, g), the two columns concatenated
        return jnp.concatenate([f[:, 0], noise_latent])

    def build(
        self, y: Array, theta: dict[str, Array], data: Mapping[str, ArrayLike]
    ) -> gaussx_infer.HeteroscedasticGaussianLikelihood:
        """`gaussx_infer.HeteroscedasticGaussianLikelihood` holding ``y``."""
        return gaussx_infer.HeteroscedasticGaussianLikelihood(y)
