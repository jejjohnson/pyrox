r"""GPs whose inputs are hidden, or known with an error: the Bayesian GP-LVM.

$$
\mathbf{y}_n = \mathbf{W} \mathbf{g}(\mathbf{x}_n) + \boldsymbol{\varepsilon}_n,
\qquad g_r \sim \mathcal{GP}(0, k), \qquad
q(\mathbf{x}_n) = \mathcal{N}(\mathbf{m}_n, \mathrm{diag}(\mathbf{s}_n^2))
$$

`BayesianGPLVM` integrates the inducing values out (Titsias & Lawrence, 2010) and
reads all rows at once. `gplvm_elbo` keeps them, so it runs on batches and with any
likelihood (Lalchand et al., 2022). What is known about $\mathbf{x}_n$ is a prior:
nothing (`None`), a reading with an error (`GaussianLatentPrior`) or smoothness in
time (`GPLatentPrior`).
"""

from __future__ import annotations

import dataclasses
from typing import Any, NamedTuple, Protocol

import einx
import equinox as eqx
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import optimistix as optx
from flowjax.bijections import AbstractBijection
from gaussx_infer import (
    AbstractIntegrator,
    GaussHermiteIntegrator,
    GaussianState,
    collapsed_elbo_from_statistics,
    gaussian_kl,
    kl_standard_normal,
    sparse_conditional,
)
from integrix.expect import (
    AnalyticalPsiStatistics,
    compute_psi_statistics,
    kernel_expectations,
)
from jaxtyping import Array, Bool, Float
from pyrox_gauss._warp import _masked_warp_to_base

from pyrox_gp._inference import _batch_scale, _ell_gaussian
from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._latent_factor import warp_to_base
from pyrox_gp._latent_init import latent_init
from pyrox_gp._likelihoods import GaussianLikelihood
from pyrox_gp._masks import HALF_LOG_2PI, check_mask
from pyrox_gp._multi_output_models import (
    MultiOutputSparseGPPrior,
    _psd_operator,
    mo_svgp_elbo,
)
from pyrox_gp._orthogonal_mixing import _complement_log_prob
from pyrox_gp._protocols import Guide, Kernel, Likelihood


def _jittered(gram: Float[Array, "N N"], jitter: float | None) -> Float[Array, "N N"]:
    """``K + jitter I``."""
    shift = resolve_jitter(jitter, jnp.diagonal(gram))
    return gram.at[jnp.diag_indices_from(gram)].add(shift)


def _solve_lower(
    factor: Float[Array, "M M"], columns: Float[Array, "M K"]
) -> Float[Array, "M K"]:
    """``L⁻¹ A`` through gaussx."""
    return gaussx_linalg.solve_columns(
        lx.MatrixLinearOperator(factor, lx.lower_triangular_tag), columns
    )


class LatentGuide(eqx.Module):
    r"""The law of hidden inputs, $q(x_{nq}) = \mathcal{N}(m_{nq}, s_{nq}^2)$.

    Both fields can be trained without a constraint: only ``scale ** 2`` is used, so
    the sign of ``scale`` does not matter. An encoder is a function that returns the
    two arrays: ``LatentGuide(*encoder(Y))``.

    Attributes:
        mean: The means, shape ``(N, Q)``.
        scale: The standard deviations up to their sign, shape ``(N, Q)``.
    """

    mean: Float[Array, "N Q"]
    scale: Float[Array, "N Q"]

    def __check_init__(self) -> None:
        if jnp.ndim(self.mean) != 2 or jnp.shape(self.mean) != jnp.shape(self.scale):
            raise ValueError(
                "mean and scale must both have the shape (N, Q); got "
                f"{jnp.shape(self.mean)} and {jnp.shape(self.scale)}."
            )

    @property
    def var(self) -> Float[Array, "N Q"]:
        """The variances $s_{nq}^2$."""
        return jnp.square(self.scale)

    @classmethod
    def init(
        cls,
        Y: Float[Array, "N P"],
        num_latents: int,
        *,
        scale: float = 0.3,
        mask: Bool[Array, "N P"] | None = None,
        key: Array | None = None,
    ) -> LatentGuide:
        """Start at the principal components of the readings (`latent_init`).

        Take more hidden coordinates than you expect, with a lengthscale each. The
        fit switches off those it doesn't need, and a single coordinate gets stuck
        in a wrong order more easily.

        Args:
            Y: The readings, shape ``(N, P)``.
            num_latents: The number of hidden coordinates ``Q``.
            scale: The standard deviation to start with.
            mask: ``True`` where a reading exists. Gaps get the mean of their output.
            key: Shifts the start at random. Fit from a few keys, and keep the fit
                with the highest bound.
        """
        Y = jnp.asarray(Y)
        if not 1 <= num_latents <= min(Y.shape):
            raise ValueError(
                f"num_latents must be between 1 and {min(Y.shape)}, the smaller side "
                f"of Y; got {num_latents}."
            )
        mask = check_mask(mask, Y.shape)
        if mask is not None:
            count = jnp.maximum(jnp.sum(mask, axis=0), 1)
            centre = jnp.sum(jnp.where(mask, Y, 0.0), axis=0) / count
            Y = jnp.where(mask, Y, centre)
        mean = latent_init(Y, num_latents, standardize=True)
        if key is not None:
            mean = mean + 0.5 * jr.normal(key, mean.shape, mean.dtype)
        return cls(mean, jnp.full_like(mean, scale))


class LatentPrior(Protocol):
    """What a GP-LVM asks of a prior on its hidden inputs."""

    def divergence(self, latents: LatentGuide) -> Float[Array, ""]:
        r"""$\mathrm{KL}[q(X) \| p(X)]$, over all rows of ``latents``."""
        ...


class GaussianLatentPrior(eqx.Module):
    r"""Hidden inputs with a reading each, $p(x_{nq}) = \mathcal{N}(a_{nq}, b_{nq})$.

    This is GP regression with noisy training inputs: a float that reported 45° S
    ± 0.3° has ``mean = -45`` and ``var = 0.09``. A coordinate without a reading keeps
    ``mean = 0`` and ``var = 1``.

    Attributes:
        mean: The means, broadcast to ``(N, Q)``.
        var: The variances, positive, broadcast to ``(N, Q)``.
    """

    mean: Float[Array, ...]
    var: Float[Array, ...]

    def divergence(self, latents: LatentGuide) -> Float[Array, ""]:
        r"""$\mathrm{KL}[q(X) \| p(X)]$: `kl_standard_normal` in units of the prior."""
        # a prior of shape (N,) must not pair every row with every other one
        shape = latents.mean.shape
        prior_mean = jnp.broadcast_to(self.mean, shape)
        prior_var = jnp.broadcast_to(self.var, shape)
        mean = (latents.mean - prior_mean) / jnp.sqrt(prior_var)
        var = latents.var / prior_var
        return kl_standard_normal(mean.ravel(), lx.DiagonalLinearOperator(var.ravel()))


class GPLatentPrior(eqx.Module):
    r"""Hidden inputs that are smooth in time, $x_q(t) \sim \mathcal{GP}(0, k_q)$.

    The dynamical GP-LVM of Damianou et al. (2011). The coordinates are independent.
    It costs $O(Q N^3)$ for ``N`` rows, and needs all of them, so no batches.

    Attributes:
        kernels: One kernel per hidden coordinate.
        times: The time of each row, shape ``(N, D_t)``.
        jitter: Added to the diagonals; the default as in `pyrox_gp.GPPrior`.
    """

    kernels: tuple[Kernel, ...]
    times: Float[Array, "N Dt"]
    jitter: float | None = None

    def _gram(self, kernel: Kernel) -> Float[Array, "N N"]:
        return _jittered(kernel(self.times, self.times), self.jitter)

    def _check(self, latents: LatentGuide) -> None:
        want = (self.times.shape[0], len(self.kernels))
        if latents.mean.shape != want:
            raise ValueError(
                f"This GPLatentPrior is for hidden inputs of shape {want}, its times "
                f"and kernels; got {latents.mean.shape}."
            )

    def divergence(self, latents: LatentGuide) -> Float[Array, ""]:
        r"""$\sum_q \mathrm{KL}[\mathcal{N}(m_q, S_q) \| \mathcal{N}(0, K_q)]$."""
        self._check(latents)
        total = jnp.zeros((), latents.mean.dtype)
        with composite_call_context(self.kernels):
            for q, kernel in enumerate(self.kernels):
                total = total + gaussian_kl(
                    latents.mean[:, q],
                    lx.DiagonalLinearOperator(latents.var[:, q]),
                    jnp.zeros_like(latents.mean[:, q]),
                    _psd_operator(self._gram(kernel)),
                )
        return total

    def at(self, latents: LatentGuide, times: Float[Array, "S Dt"]) -> LatentGuide:
        """The hidden inputs at other times, given those of the fit: a forecast.

        `ConditionedBayesianGPLVM.predict` takes the result, and
        ``GaussianLatentPrior(ahead.mean, ahead.var)`` is the prior of new rows for
        `ConditionedBayesianGPLVM.infer`.
        """
        self._check(latents)
        means, variances = [], []
        with composite_call_context(self.kernels):
            for q, kernel in enumerate(self.kernels):
                # q(x_q) over the times of the fit plays the inducing values
                mean, var = sparse_conditional(
                    _psd_operator(self._gram(kernel)),
                    kernel(times, self.times),
                    kernel.diag(times),
                    latents.mean[:, q],
                    q_sqrt=latents.scale[:, q],
                )
                means.append(mean)
                variances.append(var)
        return LatentGuide(jnp.stack(means, -1), jnp.sqrt(jnp.stack(variances, -1)))


def _divergence(prior: LatentPrior | None, latents: LatentGuide) -> Float[Array, ""]:
    if prior is not None:
        return prior.divergence(latents)
    return kl_standard_normal(
        latents.mean.ravel(), lx.DiagonalLinearOperator(latents.var.ravel())
    )


def _known_columns(
    known: Float[Array, "N D"] | Float[Array, " N"] | None,
    rows: int,
    dtype: jnp.dtype,
) -> Float[Array, "N D"]:
    if known is None:
        return jnp.zeros((rows, 0), dtype)
    known = jnp.asarray(known, dtype)
    if known.ndim == 1:
        known = known[:, None]
    if known.ndim != 2 or known.shape[0] != rows:
        raise ValueError(f"known must have {rows} rows; got shape {known.shape}.")
    return known


class _Moments(NamedTuple):
    """The kernel averaged over the input of one row."""

    psi0: Float[Array, ""]
    psi1: Float[Array, " M"]
    psi2: Float[Array, "M M"]


def _rule(
    integrator: AbstractIntegrator | None, kernel: Kernel, num_latents: int
) -> AbstractIntegrator | None:
    """The rule for the averages, ``None`` for a kernel that has them in closed form."""
    if integrator is not None:
        return integrator
    if isinstance(kernel, AnalyticalPsiStatistics):
        return None
    if num_latents > 3:
        raise ValueError(
            f"A model with {num_latents} hidden coordinates needs an "
            "integrator=..., such as gaussx_infer.UnscentedIntegrator(alpha=1.0): "
            "the default grid of nodes is for 3 at most."
        )
    return GaussHermiteIntegrator(order={1: 20, 2: 10}.get(num_latents, 6))


def _moments(
    integrator: AbstractIntegrator | None,
    kernel: Kernel,
    Z: Float[Array, "M DQ"],
    mean: Float[Array, " Q"],
    var: Float[Array, " Q"],
    known: Float[Array, " D"],
) -> _Moments:
    """The averages of the kernel over the hidden part of one input."""
    rule = _rule(integrator, kernel, mean.shape[0])
    if rule is None:
        place = jnp.concatenate([known, mean])
        spread = jnp.concatenate([jnp.zeros_like(known), var])
        state = GaussianState(place, lx.DiagonalLinearOperator(spread))
        return _Moments(*compute_psi_statistics(kernel, state, Z))

    def full(point: Array) -> Array:
        # a node has the hidden coordinates only, an inducing input has all
        if point.shape[0] == Z.shape[1]:
            return point
        return jnp.concatenate([known, point])

    return _Moments(
        *kernel_expectations(
            lambda a, b: kernel(full(a)[None], full(b)[None])[0, 0],
            GaussianState(mean, lx.DiagonalLinearOperator(var)),
            Z,
            rule,
        )
    )


@eqx.filter_jit
def _sum_moments(
    integrator: AbstractIntegrator | None,
    kernel: Kernel,
    Z: Float[Array, "M DQ"],
    mean: Float[Array, "N Q"],
    var: Float[Array, "N Q"],
    known: Float[Array, "N D"],
    weights: Bool[Array, "N S"],
) -> tuple[Float[Array, " S"], Float[Array, "N M"], Float[Array, "S M M"]]:
    """Ψ₀ and Ψ₂ summed over the rows of each group ``S``, and Ψ₁."""

    def add(total: tuple[Array, Array], row: tuple[Array, ...]):
        # summed row by row: all the Ψ₂ at once are N M² numbers
        *place, seen = row
        moments = jax.checkpoint(lambda *p: _moments(integrator, kernel, Z, *p))(*place)
        seen = seen.astype(Z.dtype)
        psi0 = total[0] + seen * moments.psi0
        psi2 = total[1] + einx.multiply("s, a b -> s a b", seen, moments.psi2)
        return (psi0, psi2), moments.psi1

    groups, size = weights.shape[1], Z.shape[0]
    start = jnp.zeros((groups,), Z.dtype), jnp.zeros((groups, size, size), Z.dtype)
    (psi0, psi2), psi1 = jax.lax.scan(add, start, (mean, var, known, weights))
    return psi0, psi1, psi2


class BayesianGPLVM(eqx.Module):
    r"""GPs on hidden inputs: a few numbers per row that explain all its outputs.

    An Argo profile has hundreds of depths, but it is one water column on a curve
    between the subtropics and the ice. This model finds the place $x_n$ of each
    profile on that curve, with an error bar, and one GP per output over the places.

    The inducing values are integrated out, so what is trained is the kernel, ``Z``,
    the noise and the `LatentGuide`. Nothing else is needed for predictions.

    - **Known inputs.** Some inputs may be known, such as the time. Pass them as
      ``known``. The kernel and ``Z`` then take ``D + Q`` columns, the known ones
      first. A warp of known inputs is a `kernellib.Warped` kernel. Don't warp the
      hidden ones: they stretch themselves.
    - **Gaps.** ``mask`` says which readings exist. The others may be NaN.
    - **Reduced order.** With ``mixing`` the outputs are orthonormal mixes of ``R``
      GPs, such as EOFs. Then a row must be there as a whole or not at all.
    - **Skewed readings.** Put `WarpedGPPrior` around this model.
    - **Batches, other likelihoods:** `gplvm_elbo`.

    This class registers no NumPyro sites; those of the kernel keep their names.

    Attributes:
        kernel: Any kernel with a kernellib counterpart.
        Z: Inducing inputs, shape ``(M, D + Q)``.
        mixing: $W$ with orthonormal columns, shape ``(P, R)``, or ``None``. As in
            `OrthogonalMixingGPPrior`, this is assumed and not checked.
        latent_prior: `GaussianLatentPrior`, `GPLatentPrior`, or ``None`` for
            $\mathcal{N}(0, I)$.
        integrator: The rule for the averages of the kernel. By default they are in
            closed form if the kernel has one (RBF, linear, constant; the protocol is
            `integrix.expect.AnalyticalPsiStatistics`), and else on a
            `gaussx_infer.GaussHermiteIntegrator` of order 20, 10 and 6 for one, two
            and three hidden coordinates. For more, take
            ``gaussx_infer.UnscentedIntegrator(alpha=1.0)``. Its value can lie above
            the evidence where the variances are wide, so don't compare models with
            it.
        jitter: Added to the diagonal of $K_{ZZ}$; the default as in
            `pyrox_gp.SparseGPPrior`. Use float64: float32 needs about $10^{-3}$.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, BayesianGPLVM, LatentGuide
        >>> place = jnp.linspace(-1.5, 1.5, 12)[:, None]
        >>> profiles = jnp.concatenate([jnp.sin(place), jnp.cos(place)], axis=1)
        >>> latents = LatentGuide.init(profiles, 1)
        >>> model = BayesianGPLVM(RBF(), latents.mean[::2])
        >>> loss = -model.log_marginal(profiles, latents, jnp.asarray(0.05))
        >>> fit = model.condition(profiles, latents, jnp.asarray(0.05))
        >>> mean, var = fit.predict(fit.infer(profiles[:3]))
        >>> mean.shape
        (3, 2)
    """

    kernel: Kernel
    Z: Float[Array, "M DQ"]
    mixing: Float[Array, "P R"] | None = None
    latent_prior: LatentPrior | None = None
    integrator: AbstractIntegrator | None = None
    jitter: float | None = None

    def _prepare(
        self,
        Y: Array,
        latents: LatentGuide,
        noise_var: Array | float,
        mask: Array | None,
        known: Array | None,
    ) -> _Problem:
        """Check the arguments and sum the averages over the rows."""
        dtype = jnp.result_type(self.Z, latents.mean, latents.scale)
        Y, noise = jnp.asarray(Y), jnp.asarray(noise_var)
        rows, outputs = latents.mean.shape[0], Y.shape[-1]
        if Y.ndim != 2 or Y.shape[0] != rows:
            raise ValueError(f"Y must have shape ({rows}, P); got {Y.shape}.")
        if noise.shape not in ((), (outputs,)):
            raise ValueError(
                f"noise_var must be a scalar or have shape ({outputs},); got "
                f"{noise.shape}."
            )
        known = _known_columns(known, rows, dtype)
        width = known.shape[1] + latents.mean.shape[1]
        if self.Z.ndim != 2 or self.Z.shape[1] != width:
            raise ValueError(
                f"Z must have shape (M, {width}), the known columns and then the "
                f"hidden ones; got {self.Z.shape}."
            )
        weights = jnp.ones((rows, 1), bool)
        if mask is not None:
            shape = (rows,) if jnp.ndim(mask) == 1 else (rows, outputs)
            mask = jnp.asarray(check_mask(mask, shape))
            weights = mask[:, None] if mask.ndim == 1 else mask
        if self.mixing is not None:
            if self.mixing.ndim != 2 or not (
                self.mixing.shape[1] <= self.mixing.shape[0] == outputs
            ):
                raise ValueError(
                    f"mixing must have shape ({outputs}, R) with R <= {outputs}; got "
                    f"{self.mixing.shape}."
                )
            if noise.ndim != 0 or (mask is not None and mask.ndim == 2):
                raise ValueError(
                    "With a mixing, noise_var must be a scalar and mask must have "
                    f"shape ({rows},), one flag per row: only then does the rotation "
                    "separate the patterns. gplvm_elbo takes gaps with any mixing."
                )
        # a gap may hold NaN
        Y = jnp.where(weights, Y, 0.0)

        with composite_call_context(self.kernel):
            # the averages run under vmap, where no site can be registered
            kernel = freeze_kernel(self.kernel)
        Z = jnp.asarray(self.Z, dtype)
        gram = _jittered(kernel(Z, Z), self.jitter)
        # the parameters of the kernel may have a higher precision than the inputs
        dtype = gram.dtype
        Z, known = Z.astype(dtype), known.astype(dtype)
        latent_mean = jnp.asarray(latents.mean, dtype)
        latent_var = jnp.asarray(latents.var, dtype)
        psi0, psi1, psi2 = _sum_moments(
            self.integrator, kernel, Z, latent_mean, latent_var, known, weights
        )
        return _Problem(Y, noise, mask, weights, kernel, Z, gram, psi0, psi1, psi2)

    def log_marginal(
        self,
        Y: Float[Array, "N P"],
        latents: LatentGuide,
        noise_var: Float[Array, ""] | Float[Array, " P"],
        *,
        mask: Bool[Array, "N P"] | Bool[Array, " N"] | None = None,
        known: Float[Array, "N D"] | Float[Array, " N"] | None = None,
    ) -> Float[Array, ""]:
        r"""The training bound, a lower bound of the log marginal likelihood.

        $$
        \log p(Y) \ge \mathbb{E}_{q(X)}[\log p(Y \mid X)]
            - \mathrm{KL}[q(X) \| p(X)]
        $$

        with the first term bounded by the inducing inputs. Maximise it over the
        kernel, ``Z``, ``noise_var`` and ``latents``.

        Args:
            Y: The readings, centred, shape ``(N, P)``.
            latents: The law of the hidden inputs.
            noise_var: Noise variance, a scalar or one per output.
            mask: ``True`` where a reading exists, shape ``(N, P)``, or ``(N,)`` for
                whole rows. Gaps of single readings cost $P$ matrices of size
                ``(M, M)``.
            known: Inputs that are known, shape ``(N, D)`` or ``(N,)``.

        Returns:
            The scalar bound.

        Raises:
            ValueError: If a shape does not fit, for single gaps or a noise per
                output together with a ``mixing``, and for more than 3 hidden
                coordinates without a closed form or an ``integrator``.
        """
        problem = self._prepare(Y, latents, noise_var, mask, known)
        Y, noise = problem.Y, problem.noise
        targets = Y
        if self.mixing is not None:
            targets = einx.dot("n p, p r -> n r", Y, self.mixing)

        def evidence(
            columns: Float[Array, "N L"], noise: Array, psi0: Array, psi2: Array
        ) -> Float[Array, ""]:
            return collapsed_elbo_from_statistics(
                columns, psi0, problem.psi1, psi2, problem.gram, noise, jitter=0.0
            )

        groups = problem.psi0.shape[0]
        if noise.ndim == 0 and groups == 1:
            bound = evidence(targets, noise, problem.psi0[0], problem.psi2[0])
        else:
            # one bound per output, each with its own noise and its own rows
            outputs = targets.shape[1]
            index = jnp.zeros(outputs, int) if groups == 1 else jnp.arange(outputs)
            bound = jax.vmap(
                lambda y, s, g: evidence(
                    y[:, None], s, problem.psi0[g], problem.psi2[g]
                )
            )(targets.T, jnp.broadcast_to(noise, (outputs,)), index).sum()
        if problem.mask is not None:
            # the evidence counted a noise term for every reading, also for the gaps
            missing = jnp.broadcast_to(~problem.weights, targets.shape).sum(axis=0)
            bound = bound + jnp.sum(missing * (HALF_LOG_2PI + 0.5 * jnp.log(noise)))
        if self.mixing is not None:
            count = jnp.sum(problem.weights)
            bound = bound + _complement_log_prob(Y, targets, self.mixing, noise, count)
        return bound - _divergence(self.latent_prior, latents)

    def condition(
        self,
        Y: Float[Array, "N P"],
        latents: LatentGuide,
        noise_var: Float[Array, ""] | Float[Array, " P"],
        *,
        mask: Bool[Array, "N P"] | Bool[Array, " N"] | None = None,
        known: Float[Array, "N D"] | Float[Array, " N"] | None = None,
    ) -> ConditionedBayesianGPLVM:
        r"""The best law of the inducing values, in closed form.

        With $K_{ZZ} = L L^\top$, $B = I + L^{-1} \Psi_2 L^{-\top} / \sigma^2$ and
        $u = L v$: $q(v_p) = \mathcal{N}(c_p, B^{-1})$,
        $c_p = B^{-1} L^{-1} \Psi_1^\top y_p / \sigma^2$.

        The arguments are those of `log_marginal`.
        """
        problem = self._prepare(Y, latents, noise_var, mask, known)
        targets = problem.Y
        if self.mixing is not None:
            targets = einx.dot("n p, p r -> n r", targets, self.mixing)
        root = gaussx_linalg.safe_cholesky(_psd_operator(problem.gram))
        eye = jnp.eye(root.shape[0], dtype=root.dtype)
        # L⁻¹ Ψ₁ᵀ Y
        projected = _solve_lower(root, problem.psi1.T @ targets)
        outputs = targets.shape[1]

        def law(psi2: Array, noise: Array, columns: Array) -> tuple[Array, Array]:
            half = _solve_lower(root, psi2)
            scaled = _solve_lower(root, half.T) / noise
            capacitance = _psd_operator(eye + 0.5 * (scaled + scaled.T))
            solved = gaussx_linalg.solve_columns(
                capacitance, jnp.concatenate([eye, columns / noise], axis=1)
            )
            size = root.shape[0]
            return solved[:, :size], solved[:, size:]

        if problem.noise.ndim == 0 and problem.psi2.shape[0] == 1:
            cov, coefficients = law(problem.psi2[0], problem.noise, projected)
            covs = cov[None]
        else:
            psi2 = jnp.broadcast_to(problem.psi2, (outputs, *root.shape))
            noises = jnp.broadcast_to(problem.noise, (outputs,))
            covs, columns = jax.vmap(law)(psi2, noises, projected.T[:, :, None])
            coefficients = columns[:, :, 0].T
        # the kernel of the fit: a prior on its parameters is not drawn again
        frozen = dataclasses.replace(self, kernel=problem.kernel, Z=problem.Z)
        return ConditionedBayesianGPLVM(
            model=frozen,
            # one dtype, as the searches of infer start from these places
            latents=jax.tree.map(lambda a: jnp.asarray(a, root.dtype), latents),
            noise_var=problem.noise,
            root=root,
            coefficients=coefficients,
            covariances=covs,
        )


class _Problem(NamedTuple):
    """Checked arguments, and the averages over the rows; ``S`` is 1 or ``P``."""

    Y: Float[Array, "N P"]
    noise: Array
    mask: Array | None
    weights: Bool[Array, "N S"]
    kernel: Kernel
    Z: Float[Array, "M DQ"]
    gram: Float[Array, "M M"]
    psi0: Float[Array, " S"]
    psi1: Float[Array, "N M"]
    psi2: Float[Array, "S M M"]


class ConditionedBayesianGPLVM(eqx.Module):
    """A fitted `BayesianGPLVM`: predicts at uncertain inputs and places new rows.

    Attributes:
        model: The model, with the kernel of the fit.
        latents: The law of the training inputs.
        noise_var: The noise variance, a scalar or one per output.
        root: The Cholesky factor $L$ of $K_{ZZ}$.
        coefficients: The means $c$ of the whitened inducing values, ``(M, R)``.
        covariances: Their covariances, one for all GPs or one each.
    """

    model: BayesianGPLVM
    latents: LatentGuide
    noise_var: Array
    root: Float[Array, "M M"]
    coefficients: Float[Array, "M R"]
    covariances: Float[Array, "S M M"]

    def _place(self, mean: Array, var: Array, known: Array) -> tuple[Array, Array]:
        """Mean and variance of every output, without noise, at one uncertain input."""
        model = self.model
        psi0, psi1, psi2 = _moments(
            model.integrator, model.kernel, model.Z, mean, var, known
        )
        psi1 = _solve_lower(self.root, psi1[:, None])[:, 0]
        psi2 = _solve_lower(self.root, _solve_lower(self.root, psi2).T)
        centre = psi1 @ self.coefficients
        # ψ₀ − tr[(I − B⁻¹) Ψ₂], what the inducing values leave open
        rest = psi0 - jnp.trace(psi2) + jnp.sum(self.covariances * psi2, axis=(1, 2))
        # the GPs move together with the input: Cov[g] = Cᵀ Ψ₂ C − E[g] E[g]ᵀ
        moved = psi2 @ self.coefficients
        mixing = model.mixing
        if mixing is None:
            spread = jnp.sum(self.coefficients * moved, axis=0) - centre**2
            return centre, jnp.clip(rest + spread, min=0.0)
        joint = self.coefficients.T @ moved - jnp.outer(centre, centre)
        spread = jnp.sum((mixing @ joint) * mixing, axis=1)
        rest = jnp.sum(mixing**2, axis=1) * rest
        return mixing @ centre, jnp.clip(rest + spread, min=0.0)

    def predict(
        self,
        latents: LatentGuide,
        *,
        known: Float[Array, "S D"] | Float[Array, " S"] | None = None,
        include_noise: bool = False,
    ) -> tuple[Float[Array, "S P"], Float[Array, "S P"]]:
        """Mean and variance of the outputs at uncertain inputs.

        They are exact moments. The law itself is not Gaussian where the outputs
        bend over the width of the input.

        Args:
            latents: The inputs: from `infer`, `GPLatentPrior.at`, or
                ``LatentGuide(places, jnp.zeros_like(places))`` for certain ones.
            known: The known inputs of these rows.
            include_noise: Add the noise variance, for a new reading.
        """
        rows = latents.mean.shape[0]
        known = _known_columns(known, rows, self.model.Z.dtype)
        mean, var = _predict_rows(self, latents.mean, latents.var, known)
        return mean, var + self.noise_var if include_noise else var

    def infer(
        self,
        Y: Float[Array, "S P"],
        *,
        mask: Bool[Array, "S P"] | None = None,
        known: Float[Array, "S D"] | Float[Array, " S"] | None = None,
        latent_prior: GaussianLatentPrior | None = None,
        num_starts: int = 4,
        max_steps: int = 200,
    ) -> LatentGuide:
        r"""Place new rows: the law of their hidden inputs, with the fit held fixed.

        $$
        \max_{m_*, s_*} \; \sum_{p \text{ seen}}
            \mathbb{E}_{q(x_*)}[\log p(y_{*p} \mid x_*)]
            - \mathrm{KL}[q(x_*) \| p(x_*)]
        $$

        Rows can be incomplete, also with a ``mixing``: give the top 300 m of a
        profile, then `predict` the rest at the result. Under a `WarpedGPPrior` this
        method is on ``posterior.base``, and takes the readings in the space of the
        warp, ``jax.vmap(warp.inverse)(Y)``.

        Args:
            Y: The new readings, shape ``(S, P)``.
            mask: ``True`` where a reading exists.
            known: The known inputs of these rows.
            latent_prior: The prior of the new hidden inputs. The default is that
                of the model if it is the same for all rows.
            num_starts: Searches per row: one from the best training row, the others
                from the best inducing inputs.
            max_steps: Steps of each search.

        Raises:
            ValueError: If a shape does not fit, or the prior of the model belongs to
                its own rows, so that new ones need a ``latent_prior``.
        """
        model, Y = self.model, jnp.asarray(Y)
        dtype = model.Z.dtype
        rows, latent_dim = Y.shape[0], self.latents.mean.shape[1]
        outputs = (
            self.coefficients.shape[1] if model.mixing is None else len(model.mixing)
        )
        if Y.ndim != 2 or Y.shape[1] != outputs:
            raise ValueError(f"Y must have shape (S, {outputs}); got {Y.shape}.")
        if num_starts < 1:
            raise ValueError(f"num_starts must be at least 1; got {num_starts}.")
        prior = model.latent_prior if latent_prior is None else latent_prior
        if prior is None:
            prior = GaussianLatentPrior(jnp.zeros(()), jnp.ones(()))
        per_row = not isinstance(prior, GaussianLatentPrior) or (
            latent_prior is None and max(jnp.ndim(prior.mean), jnp.ndim(prior.var)) > 1
        )
        if per_row:
            raise ValueError(
                "The latent_prior of the model belongs to its training rows. Pass the "
                "prior of the new ones as latent_prior=GaussianLatentPrior(mean, var); "
                "GPLatentPrior.at gives both numbers for new times."
            )
        shape = (rows, latent_dim)
        prior_mean = jnp.broadcast_to(jnp.asarray(prior.mean, dtype), shape)
        prior_var = jnp.broadcast_to(jnp.asarray(prior.var, dtype), shape)
        seen = check_mask(mask, Y.shape)
        seen = jnp.ones(Y.shape, bool) if seen is None else seen
        Y = jnp.where(seen, Y, 0.0)
        known = _known_columns(known, rows, dtype)
        mean, scale = _infer_rows(
            self, (Y, seen, known, prior_mean, prior_var), num_starts, max_steps
        )
        return LatentGuide(mean, scale)


@eqx.filter_jit
def _predict_rows(
    fit: ConditionedBayesianGPLVM, mean: Array, var: Array, known: Array
) -> tuple[Float[Array, "S P"], Float[Array, "S P"]]:
    return jax.lax.map(lambda row: fit._place(*row), (mean, var, known), batch_size=128)


@eqx.filter_jit
def _infer_rows(
    fit: ConditionedBayesianGPLVM,
    rows: tuple[Array, ...],
    num_starts: int,
    max_steps: int,
) -> tuple[Float[Array, "S Q"], Float[Array, "S Q"]]:
    """The searches of `ConditionedBayesianGPLVM.infer`: means and scales."""
    likelihood = GaussianLikelihood(fit.noise_var)
    typical = jnp.sqrt(jnp.mean(fit.latents.var, axis=0) + 1e-12)
    inducing = fit.model.Z[:, -fit.latents.mean.shape[1] :]
    # enough training rows to start near the right one
    trained = fit.latents.mean[:: max(1, fit.latents.mean.shape[0] // 128)]

    def one_row(row: tuple[Array, ...]) -> tuple[Array, Array]:
        y, there, known_n, a, b = row

        def loss(params: tuple[Array, Array], args: Any = None) -> Array:
            del args
            mean, log_scale = params
            var = jnp.exp(2.0 * log_scale)
            centre, spread = fit._place(mean, var, known_n)
            belief = LatentGuide(mean[None], jnp.exp(log_scale)[None])
            kl = GaussianLatentPrior(a, b).divergence(belief)
            return kl - _ell_gaussian(likelihood, y, centre, spread, there)

        width = jnp.log(typical)
        score = jax.vmap(lambda place: loss((place, width)))
        best = trained[jnp.argmin(score(trained))][None]
        others = min(num_starts - 1, inducing.shape[0])
        _, order = jax.lax.top_k(-score(inducing), others)
        starts = jnp.concatenate([best, inducing[order]])

        def search(start: Array) -> tuple[Array, tuple[Array, Array]]:
            found = optx.minimise(
                loss,
                optx.BFGS(rtol=1e-6, atol=1e-6),
                (start, width),
                max_steps=max_steps,
                throw=False,
            ).value
            return loss(found), found

        losses, found = jax.vmap(search)(starts)
        # a search that broke down must not win
        winner = jnp.argmin(jnp.where(jnp.isfinite(losses), losses, jnp.inf))
        return found[0][winner], jnp.exp(found[1][winner])

    return jax.lax.map(one_row, rows, batch_size=32)


def gplvm_elbo(
    prior: MultiOutputSparseGPPrior,
    guide: Guide | tuple[Guide, ...],
    likelihood: Likelihood,
    latents: LatentGuide,
    Y: Float[Array, "N P"],
    *,
    key: Array,
    num_samples: int = 1,
    mask: Bool[Array, "N P"] | None = None,
    known: Float[Array, "N D"] | Float[Array, " N"] | None = None,
    latent_prior: LatentPrior | None = None,
    warp: AbstractBijection | None = None,
    num_data: int | None = None,
    integrator: AbstractIntegrator | None = None,
) -> Float[Array, ""]:
    r"""The bound of a GP-LVM on a batch, with gaps and any likelihood.

    $$
    \frac{N}{B} \sum_{n \in \mathcal{B}} \Bigl[ \sum_{p \text{ seen}}
        \mathbb{E}_{q(f_p(\hat x_n))}[\log p(y_{np} \mid f_p)]
        - \mathrm{KL}[q(x_n) \| p(x_n)] \Bigr] - \mathrm{KL}[q(u) \| p(u)],
        \qquad \hat x_n = m_n + s_n \epsilon
    $$

    The inputs are drawn (Lalchand, Ravuri & Lawrence, 2022) and the rest is
    `mo_svgp_elbo`, so the value is an unbiased estimate of the bound. It has noise,
    also in its gradient: use Adam and not L-BFGS. When all rows fit in memory and
    the noise is Gaussian, `BayesianGPLVM` is exact and needs fewer steps.

    **An encoder** replaces a mean and a scale per row by a function of the
    readings, so that new rows need no search:

    ```python
    latents = LatentGuide(*encoder(Y[batch]))  # any function, such as a network
    loss = -gplvm_elbo(
        prior, guides, StudentTLikelihood(4.0, 0.1), latents, Y[batch],
        key=key, mask=seen[batch], num_data=len(Y), integrator=rule,
    )
    ```

    Without one, index the rows of two trained arrays:
    ``LatentGuide(mean[batch], scale[batch])``.

    Args:
        prior: The sparse prior on the outputs. Its `LMCKernel` holds the mixing, which
            may be any matrix, and its inducing inputs have ``D + Q`` columns, the
            known ones first.
        guide: As in `mo_svgp_elbo`.
        likelihood: The observation model of one reading, of $f$ or, with a ``warp``,
            of the warped reading.
        latents: The law of the hidden inputs of this batch.
        Y: The readings of the batch, shape ``(B, P)``.
        key: PRNG key of the draws; a new one for each step.
        num_samples: Draws per row. More than one needs a likelihood without
            parameters per reading.
        mask: ``True`` where a reading exists. The others may be NaN.
        known: The known inputs of the batch.
        latent_prior: The prior of the hidden inputs of this batch, or ``None`` for
            $\mathcal{N}(0, I)$. A `GPLatentPrior` ties all rows together, so it
            can't be used with ``num_data``.
        warp: A map $G$ from the Gaussian space to the readings, as in
            `WarpedGPPrior`.
        num_data: Rows of the whole data set. ``None`` when ``Y`` is all of it.
        integrator: As in `mo_svgp_elbo`.

    Returns:
        The estimate, a scalar.

    Raises:
        ValueError: If a shape does not fit, or for a `GPLatentPrior` on a batch.
    """
    Y = jnp.asarray(Y)
    rows = latents.mean.shape[0]
    if Y.ndim != 2 or Y.shape[0] != rows:
        raise ValueError(f"Y must have shape ({rows}, P); got {Y.shape}.")
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1; got {num_samples}.")
    if num_data is not None and isinstance(latent_prior, GPLatentPrior):
        raise ValueError(
            "A GPLatentPrior ties all rows together, so it does not split into "
            "batches. Pass all rows and leave num_data out."
        )
    mask = check_mask(mask, Y.shape)
    log_det = jnp.zeros((), Y.dtype)
    if warp is not None:
        if warp.cond_shape is not None:
            raise ValueError("gplvm_elbo does not take a conditional warp.")
        if mask is None:
            Y, log_det = warp_to_base(warp, Y)
        else:
            Y, log_det = _masked_warp_to_base(warp, Y, mask)
    known = _known_columns(known, rows, latents.mean.dtype)
    noise = jr.normal(key, (num_samples, *latents.mean.shape), latents.mean.dtype)
    # x̂ = m + s ε
    draws = latents.mean + latents.scale * noise
    fixed = jnp.broadcast_to(known, (num_samples, *known.shape))
    X = jnp.concatenate([fixed, draws], axis=-1).reshape(num_samples * rows, -1)

    def repeat(values: Array) -> Array:
        return jnp.tile(values, (num_samples, 1))

    total = rows if num_data is None else num_data
    bound = mo_svgp_elbo(
        prior,
        guide,
        likelihood,
        X,
        repeat(Y),
        mask=None if mask is None else repeat(mask),
        # every draw stands for 1 / num_samples of its row
        num_data=total,
        integrator=integrator,
    )
    per_row = log_det - _divergence(latent_prior, latents)
    return bound + _batch_scale(num_data, rows) * per_row
