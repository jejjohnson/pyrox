"""Bayesian Multiplicative Filter Networks.

The deterministic ``FourierNet`` / ``GaborNet`` / ``mfn_forward``
primitives live in `geonnax`; this module hosts the pyrox-specific
Bayesian wrappers ``BayesianFourierNet`` / ``BayesianGaborNet`` that
sample each filter and readout linear from a NumPyro prior.

Composition is used over inheritance: the geonnax cores are plain
``eqx.Module`` subclasses, while the pyrox variants need the
``PyroxModule`` sample-site machinery, and mixing the two via MRO is
brittle. Instead each wrapper holds the deterministic core as a field
and draws its weights (`pyrox_nn._bayesian`) before running the
single-example forward under `jax.vmap`.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from geonnax.fields import FourierFilter, FourierNet, GaborFilter, GaborNet
from jaxtyping import Array, Float, PRNGKeyArray
from pyrox._core.pyrox_module import PyroxModule, pyrox_method

from pyrox_nn._bayesian import _draw_weights
from pyrox_nn._checks import _require_positive


def _site(name: str) -> str:
    """``filters.0.phi`` as ``filter_0.phi``, ``linears.0.weight`` as ``linear_0.W``."""
    group, index, weight = name.split(".")
    weight = {"weight": "W", "bias": "b"}.get(weight, weight)
    return f"{group.removesuffix('s')}_{index}.{weight}"


class BayesianFourierNet(PyroxModule):
    r"""FourierNet with Bayesian priors on all filter and linear weights.

    A thin subclass of `FourierNet` that overrides ``__call__`` to
    register NumPyro sample sites for every parameter:

    - Per filter *i*: ``filter_{i}.Omega`` and ``filter_{i}.phi``.
    - Per linear *i*: ``linear_{i}.W`` and ``linear_{i}.b``.

    Total number of sites: $4L$ where $L$ is ``depth``.

    Priors:

    - $\Omega_i \sim \mathcal{N}(0, \sigma^2)$ (matrix).
    - $\varphi_i \sim \mathrm{Uniform}(-\pi, \pi)$.
    - $W_i \sim \mathcal{N}(0, \sigma^2)$ (matrix).
    - $b_i \sim \mathcal{N}(0, \sigma^2)$ (vector).

    Attributes:
        prior_std: Prior standard deviation $\\sigma$ for Gaussian
            sites (default 1.0).  Phase sites always use
            $\mathrm{Uniform}(-\pi, \pi)$.
    """

    core: FourierNet
    prior_std: float = eqx.field(static=True, default=1.0)
    pyrox_name: str | None = eqx.field(static=True, default=None)

    @classmethod
    def init(
        cls,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        depth: int,
        key: PRNGKeyArray,
        freq_scale: float = 256.0,
        prior_std: float = 1.0,
        pyrox_name: str | None = None,
    ) -> BayesianFourierNet:
        """Construct a `BayesianFourierNet`.

        Args mirror `FourierNet.init`, plus:

        Args:
            prior_std: Prior standard deviation for Gaussian sites
                (default 1.0).

        Raises:
            ValueError: If ``prior_std`` is non-positive or any
                `FourierNet.init` validation fails.
        """
        _require_positive(prior_std=prior_std)
        core = FourierNet.init(
            in_features,
            hidden_features,
            out_features,
            depth=depth,
            key=key,
            freq_scale=freq_scale,
        )
        return cls(core=core, prior_std=prior_std, pyrox_name=pyrox_name)

    # Convenience accessors so downstream code that reads structural fields
    # off the wrapper (in_features/depth/etc.) keeps working transparently.
    @property
    def filters(self) -> list[FourierFilter]:
        return self.core.filters

    @property
    def linears(self) -> list[eqx.nn.Linear]:
        return self.core.linears

    @property
    def in_features(self) -> int:
        return self.core.in_features

    @property
    def hidden_features(self) -> int:
        return self.core.hidden_features

    @property
    def out_features(self) -> int:
        return self.core.out_features

    @property
    def depth(self) -> int:
        return self.core.depth

    @pyrox_method
    def __call__(self, x: Float[Array, "N D"]) -> Float[Array, "N O"]:
        """Forward pass with sampled parameters.

        Args:
            x: Input of shape ``(N, D)`` or ``(D,)`` (single point).

        Returns:
            Output of shape ``(N, O)`` or ``(O,)`` if input was 1-D.
        """
        squeeze = x.ndim == 1
        x2d = jnp.atleast_2d(x)

        def prior(name: str, weight: Array) -> dist.Distribution:
            if name.endswith(".phi"):
                return dist.Uniform(-jnp.pi, jnp.pi)
            return dist.Normal(0.0, self.prior_std)

        out = jax.vmap(_draw_weights(self, self.core, prior, site=_site))(x2d)
        return out[0] if squeeze else out


class BayesianGaborNet(PyroxModule):
    r"""GaborNet with Bayesian priors on all filter and linear weights.

    A thin subclass of `GaborNet` that overrides ``__call__`` to
    register NumPyro sample sites for every parameter:

    - Per filter *i*: ``filter_{i}.Omega``, ``filter_{i}.phi``,
      ``filter_{i}.mu``, and ``filter_{i}.log_gamma``.
    - Per linear *i*: ``linear_{i}.W`` and ``linear_{i}.b``.

    Total number of sites: $6L$ where $L$ is ``depth``.

    Priors:

    - $\Omega_i \sim \mathcal{N}(0, \sigma^2)$ (matrix).
    - $\varphi_i \sim \mathrm{Uniform}(-\pi, \pi)$.
    - $\mu_i \sim \mathrm{Uniform}(\texttt{domain\_low},\texttt{domain\_high})$.
    - $\log\gamma_i \sim \mathcal{N}(0, \sigma^2)$ (log-space).
    - $W_i \sim \mathcal{N}(0, \sigma^2)$ (matrix).
    - $b_i \sim \mathcal{N}(0, \sigma^2)$ (vector).

    Attributes:
        prior_std: Prior standard deviation $\\sigma$ for Gaussian
            and log-gamma sites (default 1.0).
    """

    core: GaborNet
    prior_std: float = eqx.field(static=True, default=1.0)
    pyrox_name: str | None = eqx.field(static=True, default=None)

    @classmethod
    def init(
        cls,
        in_features: int,
        hidden_features: int,
        out_features: int,
        *,
        depth: int,
        key: PRNGKeyArray,
        domain: tuple[float, float] = (-1.0, 1.0),
        gamma_alpha: float = 6.0,
        gamma_beta: float = 1.0,
        prior_std: float = 1.0,
        pyrox_name: str | None = None,
    ) -> BayesianGaborNet:
        """Construct a `BayesianGaborNet`.

        Args mirror `GaborNet.init`, plus:

        Args:
            prior_std: Prior standard deviation for Gaussian and
                log-gamma sites (default 1.0).

        Raises:
            ValueError: If ``prior_std`` is non-positive or any
                `GaborNet.init` validation fails.
        """
        _require_positive(prior_std=prior_std)
        core = GaborNet.init(
            in_features,
            hidden_features,
            out_features,
            depth=depth,
            key=key,
            domain=domain,
            gamma_alpha=gamma_alpha,
            gamma_beta=gamma_beta,
        )
        return cls(core=core, prior_std=prior_std, pyrox_name=pyrox_name)

    # Structural accessors mirror the previous direct-inheritance API.
    @property
    def filters(self) -> list[GaborFilter]:
        return self.core.filters

    @property
    def linears(self) -> list[eqx.nn.Linear]:
        return self.core.linears

    @property
    def in_features(self) -> int:
        return self.core.in_features

    @property
    def hidden_features(self) -> int:
        return self.core.hidden_features

    @property
    def out_features(self) -> int:
        return self.core.out_features

    @property
    def depth(self) -> int:
        return self.core.depth

    @property
    def domain(self) -> tuple[float, float]:
        return self.core.domain

    @property
    def gamma_alpha(self) -> float:
        return self.core.gamma_alpha

    @property
    def gamma_beta(self) -> float:
        return self.core.gamma_beta

    @pyrox_method
    def __call__(self, x: Float[Array, "N D"]) -> Float[Array, "N O"]:
        """Forward pass with sampled parameters.

        Args:
            x: Input of shape ``(N, D)`` or ``(D,)`` (single point).

        Returns:
            Output of shape ``(N, O)`` or ``(O,)`` if input was 1-D.
        """
        squeeze = x.ndim == 1
        x2d = jnp.atleast_2d(x)
        low, high = self.core.domain

        def prior(name: str, weight: Array) -> dist.Distribution:
            if name.endswith(".phi"):
                return dist.Uniform(-jnp.pi, jnp.pi)
            if name.endswith(".mu"):
                return dist.Uniform(low, high)
            return dist.Normal(0.0, self.prior_std)

        out = jax.vmap(_draw_weights(self, self.core, prior, site=_site))(x2d)
        return out[0] if squeeze else out


__all__ = ["BayesianFourierNet", "BayesianGaborNet"]
