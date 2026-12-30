"""Concrete kernel classes — ``Parameterized`` wrappers over the math primitives.

Each class registers its hyperparameters with constraints through
`pyrox._core.Parameterized`, so users can attach priors and
autoguides via `set_prior` / `autoguide` and flip between
prior/guide modes with `set_mode`. The numerical body delegates to
the pure closed-form functions in `kernellib.functional`.

Kernels with a static structural parameter (``Matern.nu``,
``Polynomial.degree``) take that parameter as a class field rather than
a registered JAX param — those numbers choose code paths, not
optimization targets.

Scalable matrix construction (mixed-precision accumulation, implicit
operators, batched matvec) lives in `kernellib`; these wrappers own
the NumPyro-aware surface only.
``frozen()`` resolves the hyperparameters once and returns the plain
kernellib kernel of the same family, which is what kernellib's spectral
methods, feature maps and operators take.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack
from typing import Any, ClassVar

import jax.numpy as jnp
import jax.random as jr
import kernellib as kl
import numpyro.distributions as dist
from jaxtyping import Array, Float
from kernellib import functional as _k
from pyrox._core import Parameterized, pyrox_method
from pyrox._core.parameterized import Mode

from pyrox_gp._kernel_operator import (
    composite_call_context,
    freeze_kernel,
    pyrox_kernels,
)
from pyrox_gp._protocols import Kernel


class _ParameterizedKernel(Parameterized, Kernel):
    """Shared base — mixes `Parameterized` state with the `Kernel`.

    Subclasses only need to implement `setup` (register params +
    priors) and `__call__` (evaluate the math primitive). Setting
    ``_frozen_cls`` / ``_frozen_params`` / ``_frozen_static`` enables
    `frozen`.
    """

    # The kernellib class (or a function that builds the kernel) for `frozen`,
    # the registered params it reads, and the static fields it copies. Names
    # match kernellib's.
    _frozen_cls: ClassVar[Callable[..., kl.AbstractKernel] | None] = None
    _frozen_params: ClassVar[tuple[str, ...]] = ()
    _frozen_static: ClassVar[tuple[str, ...]] = ()

    @pyrox_method
    def frozen(self, **resolved: Any) -> kl.AbstractKernel:
        """The plain kernellib kernel at the current hyperparameter values.

        Each registered parameter is resolved once, inside this kernel's
        per-call context, so a prior contributes one sample site (under
        ``numpyro.handlers.trace``) and one draw (under ``seed``); call it
        inside an enclosing `call_context` to share that draw with other
        evaluations. The result has no priors and no NumPyro state: it is the
        object kernellib's spectral methods, feature maps and operators take.

        Args:
            **resolved: Values to use instead of resolving a parameter, e.g.
                the ``variance`` / ``lengthscale`` a conditioned GP cached.
                Parameters given here are not read, so no site is registered
                for them.

        Returns:
            The kernellib kernel of the same family.

        Raises:
            NotImplementedError: If the class has no kernellib counterpart.
            ValueError: For a name in ``resolved`` the kernel does not have.
        """
        if self._frozen_cls is None:
            raise NotImplementedError(
                f"{type(self).__name__} has no kernellib counterpart to freeze to."
            )
        unknown = set(resolved) - set(self._frozen_params)
        if unknown:
            raise ValueError(
                f"{type(self).__name__} has no parameters {sorted(unknown)}; "
                f"expected a subset of {self._frozen_params}."
            )
        params = {
            name: resolved[name] if name in resolved else self.get_param(name)
            for name in self._frozen_params
        }
        static = {name: getattr(self, name) for name in self._frozen_static}
        return self._frozen_cls(**params, **static)

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        """Stationary-kernel fast diagonal: constant variance on every point.

        Subclasses that are not strictly stationary (``Linear``,
        ``Polynomial``) override with a point-wise computation.
        """
        n = X.shape[0]
        return self.get_param("variance") * jnp.ones(n, dtype=X.dtype)


def _require_one_column(name: str, *inputs: Float[Array, "*N D"]) -> None:
    """Refuse inputs on which a wave of the distance is not a covariance."""
    for X in inputs:
        if X.shape[-1] != 1:
            raise ValueError(
                f"{name} is a covariance for one input column only: a wave of the "
                f"distance between points in {X.shape[-1]} dimensions has negative "
                "eigenvalues. Pick the column with "
                f"kernellib.ActiveDims(kernellib.{name}(...), (0,)), or use "
                "pyrox_gp.Periodised, which has a period per column."
            )


# What `Periodic` and `Cosine` freeze to: kernellib leaves the check of the input
# dimension to its caller, and the matrix-free, Vecchia, VIF and local models see
# only the frozen kernel.
class _OneColumnPeriodic(kl.Periodic):
    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        _require_one_column("Periodic", x, y)
        return super().pairwise(x, y)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        _require_one_column("Periodic", X1, X2)
        return super().__call__(X1, X2)


class _OneColumnCosine(kl.Cosine):
    def pairwise(
        self, x: Float[Array, " D"], y: Float[Array, " D"]
    ) -> Float[Array, ""]:
        _require_one_column("Cosine", x, y)
        return super().pairwise(x, y)

    def __call__(
        self, X1: Float[Array, "N1 D"], X2: Float[Array, "N2 D"]
    ) -> Float[Array, "N1 N2"]:
        _require_one_column("Cosine", X1, X2)
        return super().__call__(X1, X2)


class RBF(_ParameterizedKernel):
    """Radial basis function (squared exponential) kernel.

    ``input_dim``: set to the input dimension ``D`` to fit a separate
    lengthscale per input dimension (ARD). Leave as ``None`` for a single
    isotropic lengthscale.
    """

    _frozen_cls = kl.RBF
    _frozen_params = ("variance", "lengthscale")

    pyrox_name: str = "RBF"
    init_variance: float = 1.0
    init_lengthscale: float = 1.0
    input_dim: int | None = None

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        lengthscale = (
            jnp.asarray(self.init_lengthscale)
            if self.input_dim is None
            else jnp.full((self.input_dim,), self.init_lengthscale)
        )
        self.register_param(
            "lengthscale",
            lengthscale,
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _k.rbf_kernel(
            X1, X2, self.get_param("variance"), self.get_param("lengthscale")
        )


class Matern(_ParameterizedKernel):
    """Matern kernel with ``nu in {0.5, 1.5, 2.5}``.

    ``nu`` is a static class attribute — it selects a code path in the
    underlying math primitive and is not a trainable parameter.

    ``input_dim``: set to the input dimension ``D`` to fit a separate
    lengthscale per input dimension (ARD). Leave as ``None`` for a single
    isotropic lengthscale.
    """

    _frozen_cls = kl.Matern
    _frozen_params = ("variance", "lengthscale")
    _frozen_static = ("nu",)

    pyrox_name: str = "Matern"
    init_variance: float = 1.0
    init_lengthscale: float = 1.0
    nu: float = 2.5
    input_dim: int | None = None

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        lengthscale = (
            jnp.asarray(self.init_lengthscale)
            if self.input_dim is None
            else jnp.full((self.input_dim,), self.init_lengthscale)
        )
        self.register_param(
            "lengthscale",
            lengthscale,
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _k.matern_kernel(
            X1,
            X2,
            self.get_param("variance"),
            self.get_param("lengthscale"),
            self.nu,
        )


class Periodic(_ParameterizedKernel):
    """Periodic (MacKay) kernel, for one input dimension only.

    More than one column raises a ``ValueError``, because the kernel matrix
    would not be positive semidefinite; use `Periodised` there.
    """

    _frozen_cls = _OneColumnPeriodic
    _frozen_params = ("variance", "lengthscale", "period")

    pyrox_name: str = "Periodic"
    init_variance: float = 1.0
    init_lengthscale: float = 1.0
    init_period: float = 1.0

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        self.register_param(
            "lengthscale",
            jnp.asarray(self.init_lengthscale),
            constraint=dist.constraints.positive,
        )
        self.register_param(
            "period",
            jnp.asarray(self.init_period),
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        _require_one_column("Periodic", X1, X2)
        return _k.periodic_kernel(
            X1,
            X2,
            self.get_param("variance"),
            self.get_param("lengthscale"),
            self.get_param("period"),
        )


def _periodised_rbf(
    variance: Float[Array, ""],
    lengthscale: Float[Array, ""] | Float[Array, " D"],
    period: Float[Array, ""] | Float[Array, " D"],
) -> kl.Periodised:
    # the sine and the cosine of a column share its length scale
    if jnp.ndim(lengthscale) == 1:
        lengthscale = jnp.concatenate([lengthscale, lengthscale])
    return kl.Periodised(kl.RBF(variance=variance, lengthscale=lengthscale), period)


class Periodised(_ParameterizedKernel):
    r"""Periodic kernel for any number of input columns.

    $$
    k(x, x') = \sigma^2 \exp\left(-2 \sum_{d=1}^{D}
        \frac{\sin^2(\pi (x_d - x'_d) / p_d)}{\ell_d^2}\right)
    $$

    Each column is wrapped onto its own circle, so the kernel is positive
    semidefinite in every dimension. It is the product over the columns of
    `Periodic` kernels, and equals `Periodic` for one column. An example is the
    hour of the day and the day of the year, with periods 24 and 365.25.

    ``variance``, ``lengthscale`` and ``period`` are registered as positive
    parameters, so each accepts a prior.

    Attributes:
        pyrox_name: Scope of the parameter names.
        init_variance: Initial variance $\sigma^2$.
        init_lengthscale: Initial length scale(s) $\ell_d$, relative to the
            circle and without a unit.
        init_period: Initial period(s) $p_d$, in the units of the columns.
        input_dim: The number of columns $D$, for one period and one length
            scale per column. With ``None`` each is shared by the columns,
            unless its initial value is a tuple.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import Periodised
        >>> kernel = Periodised(init_period=(24.0, 365.25), input_dim=2)
        >>> x = jnp.array([[6.0, 100.0]])
        >>> next_day = x + jnp.array([[24.0, 0.0]])
        >>> bool(jnp.allclose(kernel(x, next_day), 1.0))
        True
    """

    _frozen_cls = staticmethod(_periodised_rbf)
    _frozen_params = ("variance", "lengthscale", "period")

    pyrox_name: str = "Periodised"
    init_variance: float = 1.0
    init_lengthscale: float | tuple[float, ...] = 1.0
    init_period: float | tuple[float, ...] = 1.0
    input_dim: int | None = None

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        for name in ("lengthscale", "period"):
            init = jnp.asarray(getattr(self, f"init_{name}"))
            if self.input_dim is not None:
                init = jnp.broadcast_to(init, (self.input_dim,))
            self.register_param(name, init, constraint=dist.constraints.positive)

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return self.frozen()(X1, X2)


class Linear(_ParameterizedKernel):
    """Linear kernel ``sigma^2 x^T x' + bias``.

    ``bias`` is constrained nonnegative because ``k = sigma^2 X X^T + b 1 1^T``
    is only PSD for ``b >= 0`` (e.g. ``X = 0`` gives eigenvalue ``N*b``).
    """

    _frozen_cls = kl.Linear
    _frozen_params = ("variance", "bias")

    pyrox_name: str = "Linear"
    init_variance: float = 1.0
    init_bias: float = 0.0

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        self.register_param(
            "bias",
            jnp.asarray(self.init_bias),
            constraint=dist.constraints.nonnegative,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _k.linear_kernel(
            X1, X2, self.get_param("variance"), self.get_param("bias")
        )

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        # Non-stationary: diagonal depends on |X[i]|^2.
        v = self.get_param("variance")
        b = self.get_param("bias")
        return v * jnp.sum(X * X, axis=-1) + b


class RationalQuadratic(_ParameterizedKernel):
    """Rational quadratic kernel.

    ``input_dim``: set to the input dimension ``D`` to fit a separate
    lengthscale per input dimension (ARD). Leave as ``None`` for a single
    isotropic lengthscale.
    """

    _frozen_cls = kl.RationalQuadratic
    _frozen_params = ("variance", "lengthscale", "alpha")

    pyrox_name: str = "RationalQuadratic"
    init_variance: float = 1.0
    init_lengthscale: float = 1.0
    init_alpha: float = 1.0
    input_dim: int | None = None

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        lengthscale = (
            jnp.asarray(self.init_lengthscale)
            if self.input_dim is None
            else jnp.full((self.input_dim,), self.init_lengthscale)
        )
        self.register_param(
            "lengthscale",
            lengthscale,
            constraint=dist.constraints.positive,
        )
        self.register_param(
            "alpha",
            jnp.asarray(self.init_alpha),
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _k.rational_quadratic_kernel(
            X1,
            X2,
            self.get_param("variance"),
            self.get_param("lengthscale"),
            self.get_param("alpha"),
        )


class Polynomial(_ParameterizedKernel):
    """Polynomial kernel ``sigma^2 (x^T x' + bias)^degree``.

    ``degree`` is a static class field (it selects an integer power, not
    an optimization target). ``bias`` is constrained nonnegative — the
    ``degree=1`` case reduces to `Linear` and has the same
    PSD-requires-``b>=0`` failure mode.
    """

    _frozen_cls = kl.Polynomial
    _frozen_params = ("variance", "bias")
    _frozen_static = ("degree",)

    pyrox_name: str = "Polynomial"
    init_variance: float = 1.0
    init_bias: float = 0.0
    degree: int = 2

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        self.register_param(
            "bias",
            jnp.asarray(self.init_bias),
            constraint=dist.constraints.nonnegative,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _k.polynomial_kernel(
            X1,
            X2,
            self.get_param("variance"),
            self.get_param("bias"),
            self.degree,
        )

    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        v = self.get_param("variance")
        b = self.get_param("bias")
        return v * (jnp.sum(X * X, axis=-1) + b) ** self.degree


class Cosine(_ParameterizedKernel):
    """Cosine kernel ``sigma^2 cos(2 pi |x - x'| / period)``, in one dimension.

    More than one column raises a ``ValueError``, because the kernel matrix
    would not be positive semidefinite.
    """

    _frozen_cls = _OneColumnCosine
    _frozen_params = ("variance", "period")

    pyrox_name: str = "Cosine"
    init_variance: float = 1.0
    init_period: float = 1.0

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )
        self.register_param(
            "period",
            jnp.asarray(self.init_period),
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        _require_one_column("Cosine", X1, X2)
        return _k.cosine_kernel(
            X1, X2, self.get_param("variance"), self.get_param("period")
        )


class White(_ParameterizedKernel):
    """White-noise kernel ``sigma^2 delta(x, x')``."""

    _frozen_cls = kl.White
    _frozen_params = ("variance",)

    pyrox_name: str = "White"
    init_variance: float = 1.0

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _k.white_kernel(X1, X2, self.get_param("variance"))


class Constant(_ParameterizedKernel):
    """Constant kernel ``k(x, x') = sigma^2``."""

    _frozen_cls = kl.Constant
    _frozen_params = ("variance",)

    pyrox_name: str = "Constant"
    init_variance: float = 1.0

    def setup(self) -> None:
        self.register_param(
            "variance",
            jnp.asarray(self.init_variance),
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _k.constant_kernel(X1, X2, self.get_param("variance"))


def _as_inputs(values: Array, X: Array) -> Array:
    """``values`` in the dtype of the inputs, like the other kernels."""
    return values.astype(jnp.result_type(X, jnp.float32))


class Index(_ParameterizedKernel):
    r"""Covariance between the fields that readings belong to, by a label column.

    $$
    k(i, j) = B_{ij}, \qquad B = W W^\top + \operatorname{diag}(\kappa)
    $$

    Times a kernel on the other columns, it makes `GPPrior` a model of ``P``
    fields in which every row is one reading of one field at its own place: sea
    level along an altimeter track, velocity where the drifters are. For fields
    that are all read at the same places, `MultiOutputGPPrior` with `ICMKernel`
    holds the same matrix and is faster. For many readings, see `mo_svgp_elbo`
    with ``output=``.

    The labels are whole numbers from ``0`` to ``num_outputs - 1``, in a column of
    their own; anything else raises.

    **What the data can't tell.** The scale of $W$ and the variance of the other
    kernel multiply each other, so fix that variance, as the example does. The
    columns of $W$ can be rotated and change sign without any change of $B$, so
    judge a sampler by `covariance` and not by the weights.

    The sites are ``Index.weights`` ($W$, shape ``(P, R)``, any real number) and
    ``Index.diagonal`` ($\kappa$, shape ``(P,)``, positive). The weights start at
    one plus small fixed noise, so that no gradient is zero.

    Attributes:
        num_outputs: Number of fields ``P``.
        rank: Number of patterns ``R`` that the fields share.
        init_diagonal: Start of every entry of $\kappa$.

    Examples:
        >>> import jax.numpy as jnp
        >>> import kernellib as kl
        >>> import pyrox_gp as pg
        >>> instrument = pg.Index(num_outputs=2)
        >>> place = kl.RBF(lengthscale=100.0)  # variance 1
        >>> kernel = kl.ActiveDims(instrument, (0,)) * kl.ActiveDims(place, (1,))
        >>> rows = jnp.array([[0.0, 10.0], [1.0, 35.0], [1.0, 90.0]])
        >>> kernel(rows, rows).shape
        (3, 3)
    """

    _frozen_cls = kl.Index
    _frozen_params = ("weights", "diagonal")

    num_outputs: int
    rank: int = 1
    pyrox_name: str = "Index"
    init_diagonal: float = 0.1

    def setup(self) -> None:
        if self.num_outputs < 1 or self.rank < 1:
            raise ValueError(
                "Index needs num_outputs >= 1 and rank >= 1; got "
                f"{self.num_outputs} and {self.rank}."
            )
        noise = jr.normal(jr.key(0), (self.num_outputs, self.rank))
        self.register_param("weights", 1.0 + 0.1 * noise)
        self.register_param(
            "diagonal",
            jnp.full((self.num_outputs,), self.init_diagonal),
            constraint=dist.constraints.positive,
        )

    @pyrox_method
    def covariance(self) -> Float[Array, "P P"]:
        """The matrix ``B`` between the fields."""
        return self.frozen().covariance()

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 1"],
        X2: Float[Array, "N2 1"],
    ) -> Float[Array, "N1 N2"]:
        return _as_inputs(self.frozen()(X1, X2), X1)

    @pyrox_method
    def diag(self, X: Float[Array, "N 1"]) -> Float[Array, " N"]:
        return _as_inputs(self.frozen().diag(X), X)


class SpectralMixture(_ParameterizedKernel):
    r"""Spectral mixture kernel: waves that forget, one per bump of the spectrum.

    $$
    k(\tau) = \sum_{q=1}^{Q} \sigma_q^2
        \exp\Bigl(-2 \pi^2 \sum_{d=1}^{D} b_{q,d}^2 \tau_d^2\Bigr)
        \cos(2 \pi \kappa_q^\top \tau), \qquad \tau = x - x'
    $$

    (Wilson & Adams, 2013). A tide of 12.42 hours is a bump at the frequency
    1 / 12.42 per hour; in two or more dimensions $\kappa_q$ is a wavenumber
    vector, with a direction.

    **Start from the data.** The likelihood has many maxima, one near every wave
    that fits a little. `from_data` starts at the highest peaks of the data. Fit
    from there, with priors that carry what you know: a tidal frequency is known to
    many digits, a third bump is not. NUTS doesn't move between the maxima, so use
    it only with narrow priors on the frequencies.

    **What the data can't tell.** The order of the bumps, and the sign of
    $\kappa_q$. In one dimension the frequencies are positive. In more they are
    real, so keep them in one half space with the prior, or judge a sampler by the
    kernel and not by its parameters.

    The sites are ``SpectralMixture.variances`` ($\sigma_q^2$, shape ``(Q,)``),
    ``SpectralMixture.frequencies`` ($\kappa_q$, shape ``(Q, D)``, in cycles per
    unit of ``x``) and ``SpectralMixture.bandwidths`` ($b_q$, shape ``(Q, D)``).

    Attributes:
        num_components: Number of bumps ``Q``.
        input_dim: Number of input columns ``D``.
        init_variances: Start of the variances; by default ``1 / Q`` each.
        init_frequencies: Start of the frequencies; by default 1, 2, …, ``Q`` cycles
            per unit, which is seldom good.
        init_bandwidths: Start of the widths; by default 0.1.

    Examples:
        >>> import jax.numpy as jnp
        >>> import pyrox_gp as pg
        >>> hours = jnp.arange(0.0, 720.0, 2.0)[:, None]
        >>> current = jnp.sin(2 * jnp.pi * hours[:, 0] / 12.42)
        >>> kernel = pg.SpectralMixture.from_data(hours, current, num_components=1)
        >>> round(float(1 / kernel.get_param("frequencies")[0, 0]), 1)
        12.4
    """

    _frozen_cls = kl.SpectralMixture
    _frozen_params = ("variances", "frequencies", "bandwidths")

    num_components: int
    input_dim: int = 1
    pyrox_name: str = "SpectralMixture"
    init_variances: Float[Array, " Q"] | None = None
    init_frequencies: Float[Array, "Q D"] | None = None
    init_bandwidths: Float[Array, "Q D"] | None = None

    @classmethod
    def from_data(
        cls,
        X: Float[Array, "N D"],
        y: Float[Array, " N"],
        num_components: int,
        *,
        max_frequency: float | Float[Array, " D"] | None = None,
        pyrox_name: str = "SpectralMixture",
    ) -> SpectralMixture:
        """A kernel that starts at the highest peaks of the data's spectrum.

        `kernellib.spectral_mixture_start` finds them, also with gaps and uneven
        sampling. Runs outside ``jit``.

        Args:
            X: Inputs, shape ``(N, D)``.
            y: Readings, shape ``(N,)``.
            num_components: Number of bumps ``Q``.
            max_frequency: Highest frequency tried per input, in cycles per unit of
                ``X``. Set it if you know the shortest wave you look for.
            pyrox_name: Prefix of the parameter sites.
        """
        start = kl.spectral_mixture_start(
            X, y, num_components, max_frequency=max_frequency
        )
        return cls(
            num_components=num_components,
            input_dim=X.shape[1],
            pyrox_name=pyrox_name,
            init_variances=start.variances,
            init_frequencies=start.frequencies,
            init_bandwidths=start.bandwidths,
        )

    def setup(self) -> None:
        shape = (self.num_components, self.input_dim)
        count = jnp.arange(1.0, self.num_components + 1.0)
        starts = {
            "variances": (self.init_variances, jnp.ones(shape[0]) / shape[0]),
            "frequencies": (
                self.init_frequencies,
                jnp.broadcast_to(count[:, None], shape),
            ),
            "bandwidths": (self.init_bandwidths, jnp.full(shape, 0.1)),
        }
        for name, (given, default) in starts.items():
            start = default if given is None else jnp.asarray(given)
            if start.shape != default.shape:
                raise ValueError(
                    f"SpectralMixture needs init_{name} of shape {default.shape}, "
                    f"got {start.shape}."
                )
            free = name == "frequencies" and self.input_dim > 1
            self.register_param(
                name,
                start,
                constraint=None if free else dist.constraints.positive,
            )

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return _as_inputs(self.frozen()(X1, X2), X1)

    @pyrox_method
    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return _as_inputs(self.frozen().diag(X), X)


class _SharedContext:
    """The per-call cache of a kernel, held open together with its children's."""

    def __init__(self, own: Any, children: AbstractContextManager[None]) -> None:
        self._own = own
        self._children = children
        self._stack = ExitStack()

    def __enter__(self) -> _SharedContext:
        with ExitStack() as stack:
            stack.enter_context(self._own)
            stack.enter_context(self._children)
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stack.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._own, name)


class ChangePoints(_ParameterizedKernel):
    r"""Change from one kernel to the next at places that can have priors.

    With $s_j(x) = \mathrm{sigmoid}((x_d - \tau_j) / w)$, $s_0 = 1$ and
    $s_{J+1} = 0$, for the places $\tau_1 < \dots < \tau_J$ along one column,

    $$
    k(x, x') = \sum_{j=0}^{J} g_j(x)\, k_j(x, x')\, g_j(x'), \qquad
    g_j(x) = s_j(x) (1 - s_{j+1}(x)) .
    $$

    The place is often the result, such as the base of the mixed layer in a
    temperature profile or the day on which an instrument was replaced. A prior
    gives it an error bar.

    Each kernel in ``kernels`` keeps its own parameters and priors, so two of the
    same class need different names. The sites of this one are
    ``ChangePoints.locations``, shape ``(J,)``, and the positive
    ``ChangePoints.width``.

    The two sides share nothing: the values are almost independent across a place.
    A jump in the mean needs a `Constant` kernel on one side. The evidence has
    several peaks in $\tau$, so start from a few places and keep the best fit.

    Attributes:
        kernels: The kernels of the $J + 1$ regimes, from low to high values.
        init_locations: Initial places $\tau$, in units of the column.
        init_width: Initial width $w$ of the change, in units of the column. The
            change is seen over about $4 w$ on either side.
        dim: The input column that switches.
        pyrox_name: Scope of the parameter names.

    Examples:
        Temperature against (depth, day), another kernel below about 60 m:

        >>> import jax.numpy as jnp
        >>> import numpyro.distributions as dist
        >>> from pyrox_gp import ChangePoints, Matern
        >>> layers = (
        ...     Matern(pyrox_name="mixed"),
        ...     Matern(pyrox_name="deep", init_lengthscale=80.0),
        ... )
        >>> kernel = ChangePoints(layers, init_locations=(60.0,), init_width=5.0)
        >>> depth = dist.Uniform(10.0, 200.0).expand([1]).to_event(1)
        >>> kernel.set_prior("locations", depth)
        >>> X = jnp.array([[10.0, 0.0], [150.0, 0.0]])
        >>> ChangePoints(layers, init_locations=(60.0,))(X, X).shape
        (2, 2)
    """

    kernels: tuple[Kernel, ...] = ()
    init_locations: tuple[float, ...] = ()
    init_width: float = 1.0
    dim: int = 0
    pyrox_name: str = "ChangePoints"

    @property
    def child_kernels(self) -> tuple[Kernel, ...]:
        """The kernels whose priors belong to a draw of this one."""
        return tuple(self.kernels)

    def _get_context(self) -> Any:
        # `diag` after a call in one `call_context` needs the children's draws too
        return _SharedContext(
            super()._get_context(), composite_call_context(self.kernels)
        )

    def set_mode(self, mode: Mode) -> None:
        """Switch between model and guide, for the kernels it holds as well."""
        super().set_mode(mode)
        for kernel in pyrox_kernels(self.kernels, "set_mode"):
            kernel.set_mode(mode)

    @pyrox_method
    def load_pyro_samples(self) -> None:
        """Register every site, those of the kernels it holds as well."""
        super().load_pyro_samples()
        for kernel in pyrox_kernels(self.kernels, "load_pyro_samples"):
            kernel.load_pyro_samples()

    def setup(self) -> None:
        # kernellib checks that there is one place between every two kernels
        # weakly typed, so that float32 inputs keep float32
        locations = jnp.asarray(0.0)[None][:0]
        if self.init_locations:
            locations = jnp.stack([jnp.asarray(float(v)) for v in self.init_locations])
        kl.ChangePoints(self.kernels, locations, self.init_width, self.dim)
        self.register_param("locations", locations)
        self.register_param(
            "width",
            jnp.asarray(self.init_width),
            constraint=dist.constraints.positive,
        )

    def _with(self, kernels: Sequence[kl.AbstractKernel]) -> kl.ChangePoints:
        return kl.ChangePoints(
            tuple(kernels),
            self.get_param("locations"),
            self.get_param("width"),
            self.dim,
        )

    @pyrox_method
    def frozen(self, **resolved: Any) -> kl.AbstractKernel:
        """The `kernellib.ChangePoints` at the current values, children included."""
        if resolved:
            raise ValueError("ChangePoints.frozen takes no values; freeze the parts.")
        return self._with([freeze_kernel(kernel) for kernel in self.kernels])

    @pyrox_method
    def __call__(
        self,
        X1: Float[Array, "N1 D"],
        X2: Float[Array, "N2 D"],
    ) -> Float[Array, "N1 N2"]:
        return self._with(self.kernels)(X1, X2)

    @pyrox_method
    def diag(self, X: Float[Array, "N D"]) -> Float[Array, " N"]:
        return self._with(self.kernels).diag(X)
