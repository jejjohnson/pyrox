"""GP predictions at uncertain inputs, from the kernel expectations Ψ₀, Ψ₁ and Ψ₂.

These moved here from gaussx (pyrox#605): they are GP models, and gaussx is
the Gaussian-algebra layer below. The Ψ statistics come from
`integrix.expect.kernel_expectations`; the Gaussian input
(`gaussx_infer.GaussianState`), the integration rules
(`gaussx_infer.AbstractIntegrator`)
and the linear algebra stay gaussx's.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
from gaussx_infer import (
    AbstractIntegrator,
    GaussHermiteIntegrator,
    GaussianState,
    collapsed_elbo_from_statistics,
    kl_standard_normal,
)
from gaussx_linalg import cholesky, trace_product
from integrix.expect import kernel_expectations
from jaxtyping import Array, Float

from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._protocols import Kernel


__all__ = [
    "bgplvm_elbo",
    "uncertain_bgplvm_predict",
    "uncertain_gp_predict",
    "uncertain_gp_predict_mc",
    "uncertain_svgp_predict",
    "uncertain_vgp_predict",
]


def uncertain_gp_predict(
    kernel_fn: Callable,
    X_train: Float[Array, "N_train D"],
    alpha: Float[Array, " N_train"],
    K_inv: lx.AbstractLinearOperator,
    state: GaussianState,
    integrator: AbstractIntegrator,
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Predictive mean and variance of a GP at an uncertain input.

        μ_* = Ψ₁ᵀ α
        σ²_* = Ψ₀ − tr(K_XX⁻¹ Ψ₂) + αᵀ Ψ₂ α − μ_*²

    Algorithm:
        1. Take the kernel expectations Ψ₀, Ψ₁ and Ψ₂ under the input.
        2. Contract Ψ₁ with α for the mean.
        3. Assemble the variance and clip it at zero.

    Args:
        kernel_fn: Kernel k(x, x′), scalar-valued.
        X_train: Training inputs X.
        alpha: Precomputed weights α = K_XX⁻¹ y.
        K_inv: Inverse K_XX⁻¹ of the training kernel matrix, as an operator.
        state: Uncertain test input 𝒩(μ_x, Σ_x).
        integrator: Integration method.

    Returns:
        Tuple ``(mean, variance)`` holding the scalar moments μ_* and σ²_*.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> def kernel_fn(x, x_prime):
        ...     return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2))
        >>> covariance = lx.DiagonalLinearOperator(0.1 * jnp.ones(2))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
        >>> X_train = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        >>> K_inv = lx.MatrixLinearOperator(jnp.eye(2))
        >>> mean, variance = uncertain_gp_predict(
        ...     kernel_fn,
        ...     X_train,
        ...     jnp.ones(2),
        ...     K_inv,
        ...     state,
        ...     gaussx_infer.CubatureIntegrator(),
        ... )
        >>> mean.shape, bool(variance >= 0.0)
        ((), True)
    """
    self_kernel_mean, cross_kernel_mean, kernel_outer_mean = kernel_expectations(
        kernel_fn, state, X_train, integrator
    )

    # μ_* = Ψ₁ᵀ α
    predictive_mean = jnp.dot(cross_kernel_mean, alpha)

    kernel_outer_op = lx.MatrixLinearOperator(kernel_outer_mean)
    # tr(K_XX⁻¹ Ψ₂)
    trace_term = trace_product(K_inv, kernel_outer_op)
    # αᵀ Ψ₂
    weights_outer = alpha @ kernel_outer_mean
    # αᵀ Ψ₂ α
    quadratic_term = weights_outer @ alpha

    # σ²_* = Ψ₀ − tr(K_XX⁻¹ Ψ₂) + αᵀ Ψ₂ α − μ_*²
    predictive_variance = (
        self_kernel_mean - trace_term + quadratic_term - predictive_mean**2
    )
    predictive_variance = jnp.clip(predictive_variance, 0.0)

    return predictive_mean, predictive_variance


def uncertain_svgp_predict(
    kernel_fn: Callable,
    Z: Float[Array, "M D"],
    alpha: Float[Array, " M"],
    Q: lx.AbstractLinearOperator,
    state: GaussianState,
    integrator: AbstractIntegrator,
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Predictive mean and variance of an SVGP at an uncertain input.

        μ_* = Ψ₁ᵀ α
        σ²_* = Ψ₀ + tr(Q Ψ₂) + αᵀ Ψ₂ α − μ_*²

    with Ψ taken over the inducing inputs X_ℐ, and
    Q = K_ℐℐ⁻¹ Σ_ℐ K_ℐℐ⁻¹ − K_ℐℐ⁻¹ the variance adjustment operator (see
    `gaussx_infer.svgp_variance_adjustment`). The exact uncertain GP trace correction
    is recovered by setting Q = −K_ℐℐ⁻¹; if X_ℐ equals the training inputs, this
    matches `uncertain_gp_predict`.

    Algorithm:
        1. Take the kernel expectations Ψ₀, Ψ₁ and Ψ₂ over X_ℐ.
        2. Contract Ψ₁ with α for the mean.
        3. Assemble the variance and clip it at zero.

    Args:
        kernel_fn: Kernel k(x, x′), scalar-valued.
        Z: Inducing inputs X_ℐ.
        alpha: Effective weights α.
        Q: Variance adjustment operator Q = K_ℐℐ⁻¹ Σ_ℐ K_ℐℐ⁻¹ − K_ℐℐ⁻¹.
        state: Uncertain test input 𝒩(μ_x, Σ_x).
        integrator: Integration method.

    Returns:
        Tuple ``(mean, variance)`` holding the scalar moments μ_* and σ²_*.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> def kernel_fn(x, x_prime):
        ...     return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2))
        >>> covariance = lx.DiagonalLinearOperator(0.1 * jnp.ones(2))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
        >>> inducing = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        >>> Q = lx.MatrixLinearOperator(-jnp.eye(2))
        >>> mean, variance = uncertain_svgp_predict(
        ...     kernel_fn, inducing, jnp.ones(2), Q, state,
        gaussx_infer.CubatureIntegrator()
        ... )
        >>> mean.shape, bool(variance >= 0.0)
        ((), True)
    """
    self_kernel_mean, cross_kernel_mean, kernel_outer_mean = kernel_expectations(
        kernel_fn, state, Z, integrator
    )

    # μ_* = Ψ₁ᵀ α
    predictive_mean = jnp.dot(cross_kernel_mean, alpha)

    kernel_outer_op = lx.MatrixLinearOperator(kernel_outer_mean)
    # tr(Q Ψ₂)
    trace_term = trace_product(Q, kernel_outer_op)
    # αᵀ Ψ₂
    weights_outer = alpha @ kernel_outer_mean
    # αᵀ Ψ₂ α
    quadratic_term = weights_outer @ alpha

    # σ²_* = Ψ₀ + tr(Q Ψ₂) + αᵀ Ψ₂ α − μ_*²
    predictive_variance = (
        self_kernel_mean + trace_term + quadratic_term - predictive_mean**2
    )
    predictive_variance = jnp.clip(predictive_variance, 0.0)

    return predictive_mean, predictive_variance


def uncertain_vgp_predict(
    kernel_fn: Callable,
    X_train: Float[Array, "N_train D"],
    alpha: Float[Array, " N_train"],
    Q: lx.AbstractLinearOperator,
    state: GaussianState,
    integrator: AbstractIntegrator,
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Predictive mean and variance of a dense VGP at an uncertain input.

        μ_* = Ψ₁ᵀ α
        σ²_* = Ψ₀ + tr(Q Ψ₂) + αᵀ Ψ₂ α − μ_*²

    with Q = K_XX⁻¹ Σ_f K_XX⁻¹ − K_XX⁻¹ and α = K_XX⁻¹ μ_f for the variational
    q(f) = 𝒩(μ_f, Σ_f). The exact uncertain GP is the special case Q = −K_XX⁻¹.
    By contrast, Q = 0 corresponds to Σ_f = K_XX and removes only the trace
    correction.

    Algorithm:
        1. Take the kernel expectations Ψ₀, Ψ₁ and Ψ₂ over X.
        2. Contract Ψ₁ with α for the mean.
        3. Assemble the variance and clip it at zero.

    Args:
        kernel_fn: Kernel k(x, x′), scalar-valued.
        X_train: Training inputs X.
        alpha: Precomputed weights α = K_XX⁻¹ μ_f.
        Q: Variance adjustment operator Q = K_XX⁻¹ Σ_f K_XX⁻¹ − K_XX⁻¹.
        state: Uncertain test input 𝒩(μ_x, Σ_x).
        integrator: Integration method.

    Returns:
        Tuple ``(mean, variance)`` holding the scalar moments μ_* and σ²_*.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> def kernel_fn(x, x_prime):
        ...     return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2))
        >>> covariance = lx.DiagonalLinearOperator(0.1 * jnp.ones(2))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
        >>> X_train = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        >>> Q = lx.MatrixLinearOperator(-jnp.eye(2))
        >>> mean, variance = uncertain_vgp_predict(
        ...     kernel_fn, X_train, jnp.ones(2), Q, state,
        gaussx_infer.CubatureIntegrator()
        ... )
        >>> mean.shape, bool(variance >= 0.0)
        ((), True)
    """
    self_kernel_mean, cross_kernel_mean, kernel_outer_mean = kernel_expectations(
        kernel_fn, state, X_train, integrator
    )

    # μ_* = Ψ₁ᵀ α
    predictive_mean = jnp.dot(cross_kernel_mean, alpha)

    kernel_outer_op = lx.MatrixLinearOperator(kernel_outer_mean)
    # tr(Q Ψ₂)
    trace_term = trace_product(Q, kernel_outer_op)
    # αᵀ Ψ₂
    weights_outer = alpha @ kernel_outer_mean
    # αᵀ Ψ₂ α
    quadratic_term = weights_outer @ alpha

    # σ²_* = Ψ₀ + tr(Q Ψ₂) + αᵀ Ψ₂ α − μ_*²
    predictive_variance = (
        self_kernel_mean + trace_term + quadratic_term - predictive_mean**2
    )
    predictive_variance = jnp.clip(predictive_variance, 0.0)

    return predictive_mean, predictive_variance


def uncertain_bgplvm_predict(
    kernel_fn: Callable,
    X_train: Float[Array, "N_train D"],
    alpha: Float[Array, "N_train D_out"],
    K_inv: lx.AbstractLinearOperator,
    state: GaussianState,
    integrator: AbstractIntegrator,
) -> tuple[Float[Array, " D_out"], Float[Array, " D_out"]]:
    """Multi-output uncertain GP prediction for a Bayesian GP-LVM.

        μ_*,d = Ψ₁ᵀ α_d
        σ²_*,d = Ψ₀ − tr(K_XX⁻¹ Ψ₂) + α_dᵀ Ψ₂ α_d − μ_*,d²

    Maps a latent variable z ~ 𝒩(μ_z, Σ_z) to a high-dimensional reconstruction
    y using per-output GP weights α_d.

    This intentionally uses the exact GP trace term for every output dimension.
    Unlike `uncertain_vgp_predict` and `uncertain_svgp_predict`,
    there is no separate variational covariance correction operator.

    Algorithm:
        1. Take the kernel expectations Ψ₀, Ψ₁ and Ψ₂ under the latent.
        2. Contract Ψ₁ with each α_d for the means.
        3. Assemble the variances and clip them at zero.

    Args:
        kernel_fn: Kernel k(x, x′), scalar-valued.
        X_train: Training inputs X.
        alpha: Multi-output weights K_XX⁻¹ Y, one column α_d per output.
        K_inv: Inverse K_XX⁻¹ of the training kernel matrix, as an operator.
        state: Uncertain latent input 𝒩(μ_z, Σ_z).
        integrator: Integration method.

    Returns:
        Tuple ``(mean, variance)`` holding μ_*,d and σ²_*,d for each output d.

    Examples:
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> def kernel_fn(x, x_prime):
        ...     return jnp.exp(-0.5 * jnp.sum((x - x_prime) ** 2))
        >>> covariance = lx.DiagonalLinearOperator(0.1 * jnp.ones(2))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
        >>> X_train = jnp.array([[0.0, 0.0], [1.0, 1.0]])
        >>> K_inv = lx.MatrixLinearOperator(jnp.eye(2))
        >>> mean, variance = uncertain_bgplvm_predict(
        ...     kernel_fn, X_train, jnp.ones((2, 3)), K_inv, state,
        ...     gaussx_infer.CubatureIntegrator(),
        ... )
        >>> mean.shape, variance.shape
        ((3,), (3,))
    """
    self_kernel_mean, cross_kernel_mean, kernel_outer_mean = kernel_expectations(
        kernel_fn, state, X_train, integrator
    )

    # μ_*,d = Ψ₁ᵀ α_d
    predictive_mean = cross_kernel_mean @ alpha

    kernel_outer_op = lx.MatrixLinearOperator(kernel_outer_mean)
    # tr(K_XX⁻¹ Ψ₂)
    trace_term = trace_product(K_inv, kernel_outer_op)

    # Ψ₂ α_d
    outer_weights = kernel_outer_mean @ alpha
    # α_d ⊙ Ψ₂ α_d
    weighted_outer_weights = alpha * outer_weights
    # α_dᵀ Ψ₂ α_d
    # jnp, not einx: einx cannot resolve zero outputs (D_y = 0), which return
    # empty moments here today.
    quadratic_term = jnp.sum(weighted_outer_weights, axis=0)

    # σ²_*,d = Ψ₀ − tr(K_XX⁻¹ Ψ₂) + α_dᵀ Ψ₂ α_d − μ_*,d²
    predictive_variance = (
        self_kernel_mean - trace_term + quadratic_term - predictive_mean**2
    )
    predictive_variance = jnp.clip(predictive_variance, 0.0)

    return predictive_mean, predictive_variance


def uncertain_gp_predict_mc(
    predict_fn: Callable[
        [Float[Array, " D"]], tuple[Float[Array, ""], Float[Array, ""]]
    ],
    state: GaussianState,
    n_particles: int = 100,
    key: jax.Array | None = None,
) -> tuple[Float[Array, ""], Float[Array, ""]]:
    """Monte Carlo GP prediction at an uncertain input, by total variance.

        μ_* = (1 / |ℰ|) ∑ₑ μ_*⁽ᵉ⁾
        σ²_* = 𝕍[μ_*⁽ᵉ⁾] + (1 / |ℰ|) ∑ₑ σ²_*⁽ᵉ⁾

    with (μ_*⁽ᵉ⁾, σ²_*⁽ᵉ⁾) the GP's moments at the draw x⁽ᵉ⁾ ~ 𝒩(μ_x, Σ_x). An
    alternative to analytic kernel expectations when the Ψ integrals are
    intractable.

    Algorithm:
        1. Draw inputs x⁽ᵉ⁾ = μ_x + L z⁽ᵉ⁾ with L Lᵀ = Σ_x.
        2. Evaluate the GP's moments at each draw.
        3. Combine them with the law of total variance.

    Args:
        predict_fn: GP predictor mapping an input to its scalar mean and variance.
        state: Uncertain test input 𝒩(μ_x, Σ_x).
        n_particles: Number of Monte Carlo particles |ℰ|. Default ``100``.
        key: PRNG key. If ``None``, uses ``jax.random.key(0)``.

    Returns:
        Tuple ``(mean, variance)`` holding the scalar moments μ_* and σ²_*.

    Raises:
        ValueError: If ``n_particles`` is less than 1; zero particles would
            give NaN moments.

    Examples:
        A constant predictor has no spread between the particles:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import lineax as lx
        >>> import gaussx_infer
        >>> covariance = lx.DiagonalLinearOperator(jnp.ones(2))
        >>> state = gaussx_infer.GaussianState(jnp.zeros(2), covariance)
        >>> mean, variance = uncertain_gp_predict_mc(
        ...     lambda x: (jnp.ones(()), 0.5 * jnp.ones(())),
        ...     state,
        ...     n_particles=8,
        ...     key=jr.key(0),
        ... )
        >>> bool(jnp.allclose(mean, 1.0)), bool(jnp.allclose(variance, 0.5))
        (True, True)
    """
    if n_particles < 1:
        raise ValueError(f"n_particles must be at least 1; got {n_particles}.")
    input_mean = state.mean
    input_size = input_mean.shape[0]

    if key is None:
        key = jr.key(0)

    # --- sample inputs ---
    # L Lᵀ = Σ_x
    cholesky_op = cholesky(state.cov)
    cholesky_factor = cholesky_op.as_matrix()
    # z⁽ᵉ⁾ ~ 𝒩(0, I)
    standard_draws = jr.normal(
        key,
        (n_particles, input_size),
        dtype=jnp.result_type(input_mean, cholesky_factor),
    )
    # jnp, not einx: einx cannot resolve no particles (|ℰ| = 0) or an empty state
    # (D_x = 0), which both return here today.
    input_mean_row = input_mean[None, :]
    cholesky_factor_transpose = cholesky_factor.T
    # L z⁽ᵉ⁾
    shifts = standard_draws @ cholesky_factor_transpose
    # x⁽ᵉ⁾ = μ_x + L z⁽ᵉ⁾
    input_samples = input_mean_row + shifts

    # --- predict at each sample ---
    particle_means, particle_variances = jax.vmap(predict_fn)(input_samples)

    # --- law of total variance ---
    # μ_* = (1 / |ℰ|) ∑ₑ μ_*⁽ᵉ⁾
    predictive_mean = jnp.mean(particle_means)
    # σ²_* = 𝕍[μ_*⁽ᵉ⁾] + (1 / |ℰ|) ∑ₑ σ²_*⁽ᵉ⁾
    predictive_variance = jnp.var(particle_means) + jnp.mean(particle_variances)

    return predictive_mean, predictive_variance


def bgplvm_elbo(
    kernel: Kernel,
    Z: Float[Array, "M Q"],
    x_mean: Float[Array, "N Q"],
    x_var: Float[Array, "N Q"],
    Y: Float[Array, "N P"],
    noise_var: Float[Array, ""] | Float[Array, " P"],
    *,
    integrator: AbstractIntegrator | None = None,
    jitter: float | None = None,
) -> Float[Array, ""]:
    r"""The bound that trains a Bayesian GP latent-variable model.

    The model finds a few hidden coordinates $x_n \in \mathbb{R}^Q$ behind the $P$
    values in each row of ``Y``, for example the shapes of temperature profiles, some
    of which stop early. Each output is $y_{np} = f_p(x_n) + \varepsilon_{np}$ with
    its own GP $f_p$ of the same kernel, $x_n \sim \mathcal{N}(0, I)$, and
    $q(x_n) = \mathcal{N}(m_n, \mathrm{diag}(s_n))$. With the averages of the kernel

    $$
    \Psi_0 = \sum_n \mathbb{E}[k(x_n, x_n)], \quad
    \Psi_1 = \mathbb{E}[K_{XZ}], \quad
    \Psi_2 = \sum_n \mathbb{E}[k(Z, x_n)\, k(x_n, Z)],
    $$

    it is the collapsed bound of sparse regression on them
    (`gaussx_infer.collapsed_elbo_from_statistics`), minus
    $\mathrm{KL}[q(X) \| p(X)]$ (Titsias and Lawrence, 2010).

    Maximise it over everything but ``Y``. Start ``x_mean`` from the principal
    components of ``Y`` (`pyrox_gp.latent_init`), and give the model more hidden
    coordinates than you expect, with a lengthscale each: the lengthscales of the
    useless ones grow. `uncertain_bgplvm_predict` predicts from a fit.

    Args:
        kernel: Any `pyrox_gp.Kernel` over the hidden coordinates.
        Z: Inducing inputs in the hidden space, shape ``(M, Q)``.
        x_mean: The means $m_n$, shape ``(N, Q)``.
        x_var: The variances $s_n > 0$, shape ``(N, Q)``.
        Y: The readings, centred, shape ``(N, P)``.
        noise_var: Noise variance, one scalar or one per output.
        integrator: The rule for the averages. The default is a
            `gaussx_infer.GaussHermiteIntegrator` of order 20, 10 and 6 for
            $Q = 1, 2, 3$. A grid of nodes is too large for more. The value is a
            bound only while the rule resolves the kernel: raise the order when
            the variances $s_n$ pass the squared lengthscales.
        jitter: Added to the diagonal of $K_{ZZ}$; the default as in
            `pyrox_gp.SparseGPPrior`. Use float64: float32 needs about $10^{-3}$.

    Returns:
        The scalar bound.

    Raises:
        ValueError: For $Q > 3$ without an ``integrator``.
        NotImplementedError: For a kernel without a kernellib counterpart.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, bgplvm_elbo
        >>> hidden = jnp.linspace(-1.5, 1.5, 12)[:, None]
        >>> profiles = jnp.concatenate([jnp.sin(hidden), jnp.cos(hidden)], axis=1)
        >>> Z = jnp.linspace(-2.0, 2.0, 5)[:, None]
        >>> loss = -bgplvm_elbo(
        ...     RBF(), Z, hidden, jnp.full((12, 1), 0.1), profiles, jnp.asarray(0.05)
        ... )
    """
    dtype = jnp.result_type(Z, x_mean, x_var)
    Z, x_mean, x_var = (jnp.asarray(a, dtype) for a in (Z, x_mean, x_var))
    num_latents = x_mean.shape[1]
    if integrator is None:
        if num_latents > 3:
            raise ValueError(
                f"bgplvm_elbo with {num_latents} hidden coordinates needs an "
                "integrator=...: the default grid of nodes is for 3 at most."
            )
        integrator = GaussHermiteIntegrator(order={1: 20, 2: 10}.get(num_latents, 6))

    with composite_call_context(kernel):
        # the averages run under vmap, where no site can be registered
        plain = freeze_kernel(kernel)
    rule = integrator

    def statistics(
        mean: Float[Array, " Q"], var: Float[Array, " Q"]
    ) -> tuple[Float[Array, ""], Float[Array, " M"], Float[Array, "M M"]]:
        state = GaussianState(mean, lx.DiagonalLinearOperator(var))
        return kernel_expectations(
            lambda a, b: plain(a[None], b[None])[0, 0], state, Z, rule
        )

    def add(
        total: tuple[Float[Array, ""], Float[Array, "M M"]],
        moments: tuple[Float[Array, " Q"], Float[Array, " Q"]],
    ) -> tuple[tuple[Float[Array, ""], Float[Array, "M M"]], Float[Array, " M"]]:
        # summed row by row: all the Ψ₂ at once are N M² numbers
        psi0, psi1, psi2 = jax.checkpoint(statistics)(*moments)
        return (total[0] + psi0, total[1] + psi2), psi1

    K_zz = plain(Z, Z)
    shift = resolve_jitter(jitter, jnp.diagonal(K_zz))
    K_zz = K_zz + shift * jnp.eye(K_zz.shape[0], dtype=K_zz.dtype)
    start = (jnp.zeros((), K_zz.dtype), jnp.zeros_like(K_zz))
    (psi0, psi2), psi1 = jax.lax.scan(add, start, (x_mean, x_var))

    def likelihood(
        columns: Float[Array, "N L"], noise: Float[Array, ""]
    ) -> Float[Array, ""]:
        return collapsed_elbo_from_statistics(
            columns, psi0, psi1, psi2, K_zz, noise, jitter=0.0
        )

    noise_var = jnp.asarray(noise_var)
    if noise_var.ndim == 0:
        bound = likelihood(Y, noise_var)
    else:
        # one bound per output, each with its own noise
        bound = jax.vmap(likelihood)(Y.T[:, :, None], noise_var).sum()
    # KL[q(X) ‖ p(X)], every entry of X on its own
    divergence = kl_standard_normal(
        x_mean.ravel(), lx.DiagonalLinearOperator(x_var.ravel())
    )
    return bound - divergence
