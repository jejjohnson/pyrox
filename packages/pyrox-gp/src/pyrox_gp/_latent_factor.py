"""Collapsed latent-factor regression — the decoder is marginalized, not fixed.

Unlike `pyrox_gp.LMCKernel` / `pyrox_gp.ICMKernel` /
`pyrox_gp.OILMMKernel`, which hold the mixing matrix as a concrete
array, this module treats it as a random variable with a fixed
$\\mathcal{N}(0, 1)$ prior and integrates it out analytically. The
resulting likelihood factorizes only a $Q \\times Q$ matrix and costs
$O(NQP)$ in the output dimension, so $P$ in the tens of thousands is
routine.

Adapted from the GPLFR reference implementation (Stevenson et al., 2026,
arXiv:2606.06576), MIT licensed.
"""

from __future__ import annotations

import einx
import jax
import jax.numpy as jnp
import lineax as lx
from flowjax.bijections import AbstractBijection
from gaussx_linalg import cholesky_logdet, solve_columns
from jaxtyping import Array, Float

from pyrox_gp._features import FeatureGPPrior, FeatureStatistics


def _check_rows_match(Y: Float[Array, "N P"], Z: Float[Array, "N Q"]) -> None:
    """Raise if ``Y`` and ``Z`` disagree on the number of training points."""
    if Y.ndim != 2 or Z.ndim != 2:
        raise ValueError(
            f"Y and Z must be 2-D arrays of shapes (N, P) and (N, Q); "
            f"got shapes {jnp.shape(Y)} and {jnp.shape(Z)}."
        )
    if Y.shape[0] != Z.shape[0]:
        raise ValueError(
            f"Y and Z must share the leading (training-point) axis N; "
            f"got Y with {Y.shape[0]} rows and Z with {Z.shape[0]} rows."
        )


def _check_scalar_noise(noise_var: Float[Array, ""]) -> None:
    """Reject non-scalar noise variances.

    Per-output noise is not supported -- it breaks the shared-covariance
    identity the collapse rests on. A vector would otherwise broadcast
    silently against the ``(Q, Q)`` Gram, producing a nonsymmetric matrix
    that Cholesky reads as valid and a plausible but wrong result.
    """
    if jnp.ndim(noise_var) != 0:
        raise ValueError(
            "noise_var must be a scalar: the collapsed likelihood assumes "
            "isotropic noise shared across all P output channels. Got shape "
            f"{jnp.shape(noise_var)}."
        )


def _decoder(
    Y: Float[Array, "N P"], Z: Float[Array, "N Q"], noise_var: Float[Array, ""]
) -> tuple[Float[Array, "Q P"], Float[Array, "Q Q"]]:
    r"""The posterior of the decoder: linear regression of ``Y`` on ``Z``.

    One `pyrox_gp.FeatureGPPrior` per output, with ``Z`` as its features. The
    outputs share $\Psi = I_Q + \sigma^{-2} Z^\top Z$, which does not depend on the
    readings, so `jax.vmap` over the outputs factorises it once.

    Returns:
        The means of the weights, and the lower Cholesky factor of $\Psi$.
    """
    dtype = jnp.result_type(Y, Z, noise_var)
    prior = FeatureGPPrior(
        features=lambda z: z,
        weight_cov=lx.DiagonalLinearOperator(jnp.ones(Z.shape[1], dtype)),
    )

    precision = (einx.dot("n q, n r -> q r", Z, Z) / noise_var).astype(dtype)
    projections = (einx.dot("n q, n p -> q p", Z, Y) / noise_var).astype(dtype)

    def condition(projection: Float[Array, " Q"]) -> tuple[Array, Array]:
        # the energy and the noise enter the evidence only, and
        # `collapsed_lfr_log_prob` has a form of it that keeps its digits in float32
        unused = jnp.zeros((), dtype)
        posterior = prior.condition(
            FeatureStatistics(
                precision=precision,
                projection=projection,
                energy=unused,
                log_noise=unused,
                count=unused,
            )
        )
        return posterior.weight_mean, posterior.inner_root.as_matrix()

    # out_axes=None: one factor for all the outputs
    return jax.vmap(condition, in_axes=1, out_axes=(1, None))(projections)


def collapsed_lfr_log_prob(
    Y: Float[Array, "N P"],
    Z: Float[Array, "N Q"],
    noise_var: Float[Array, ""],
    *,
    jitter: float = 1e-12,
) -> Float[Array, ""]:
    """Log-likelihood with the linear decoder marginalized analytically.

    Evaluates

    $$
    p(Y \\mid Z, \\sigma^2) = \\prod_{j=1}^{P}
        \\mathcal{N}(y_j \\mid 0,\\; ZZ^\\top + \\sigma^2 I_N)
    $$

    via the Woodbury identity in the $Q \\times Q$ capacitance matrix
    $\\Psi = I_Q + \\sigma^{-2} Z^\\top Z$, so no $(N, N)$ matrix is ever
    formed. Cost is $O(NQ^2 + NQP + Q^3)$; the output dimension $P$ enters
    only through $\\lVert Y \\rVert_F^2$ and $Z^\\top Y$.

    Args:
        Y: Observations of shape ``(N, P)``. Assumed centered.
        Z: Latent factor values at the training inputs, shape ``(N, Q)``.
        noise_var: Scalar isotropic observation noise variance. Per-output
            noise is not supported — it breaks the shared-covariance identity
            the derivation rests on.
        jitter: Added to ``noise_var`` before inversion.

    Returns:
        Scalar log-likelihood.

    Examples:
        >>> import jax.numpy as jnp
        >>> Y = jnp.zeros((5, 100))
        >>> Z = jnp.ones((5, 2))
        >>> float(collapsed_lfr_log_prob(Y, Z, 0.1)) < 0.0
        True
    """
    _check_rows_match(Y, Z)
    _check_scalar_noise(noise_var)
    N, P = Y.shape
    s2 = noise_var + jitter
    W_map, root = _decoder(Y, Z, s2)
    # Cancellation-free quadratic. The direct Woodbury form
    # ``||Y||^2 / s2 - ||Z^T Y||^2_{Psi^-1} / s2^2`` differences two terms of
    # order ``1 / s2`` whose true difference is order one whenever Y lies
    # close to the span of Z, losing most significant digits (and possibly
    # going negative) at small noise in float32. The equivalent penalized
    # residual form is a sum of non-negative terms:
    #   y^T C^-1 y = ||Y - Z W_map||_F^2 / s2 + ||W_map||_F^2,
    # with W_map the decoder posterior mean. Same O(NQP) cost.
    resid = Y - einx.dot("n q, q p -> n p", Z, W_map)
    quad = jnp.sum(resid * resid) / s2 + jnp.sum(W_map * W_map)
    log_prob = -0.5 * (
        N * P * jnp.log(2.0 * jnp.pi)
        + N * P * jnp.log(s2)
        + P * cholesky_logdet(root)
        + quad
    )
    return log_prob


def decoder_posterior(
    Y: Float[Array, "N P"],
    Z: Float[Array, "N Q"],
    noise_var: Float[Array, ""],
    *,
    jitter: float = 1e-12,
) -> tuple[Float[Array, "Q P"], Float[Array, "Q Q"]]:
    """Closed-form matrix-normal posterior over the decoder.

    $$
    p(W \\mid Z, Y, \\sigma) = \\mathcal{MN}_{Q \\times P}
        \\big(\\sigma^{-2}\\Psi^{-1}Z^\\top Y,\\; \\Psi^{-1},\\; I_P\\big)
    $$

    The row covariance is shared across all $P$ columns and the column
    covariance is the identity, so the full $QP \\times QP$ posterior
    covariance is exactly $\\Psi^{-1} \\otimes I_P$ and is never built.

    Args:
        Y: Observations of shape ``(N, P)``.
        Z: Latent factor values, shape ``(N, Q)``.
        noise_var: Scalar isotropic observation noise variance.
        jitter: Added to ``noise_var`` before inversion.

    Returns:
        Tuple of ``(mean, row_cov)`` with shapes ``(Q, P)`` and ``(Q, Q)``.
    """
    _check_rows_match(Y, Z)
    _check_scalar_noise(noise_var)
    s2 = noise_var + jitter
    mean, root = _decoder(Y, Z, s2)
    # Ψ⁻¹ = L⁻ᵀ L⁻¹
    inverse = solve_columns(
        lx.MatrixLinearOperator(root, lx.lower_triangular_tag),
        jnp.eye(Z.shape[1], dtype=root.dtype),
    )
    return mean, einx.dot("k q, k r -> q r", inverse, inverse)


def lfr_predictive_moments(
    z_mean: Float[Array, "T Q"],
    z_var: Float[Array, "T Q"],
    mu_W: Float[Array, "Q P"],
    Sigma_W: Float[Array, "Q Q"],
    noise_var: Float[Array, ""] | None = None,
) -> tuple[Float[Array, "T P"], Float[Array, "T P"]]:
    """Exact moments of the product of two independent Gaussians.

    For $z \\sim \\mathcal{N}(m, \\mathrm{diag}(v))$ independent of
    $W \\sim \\mathcal{MN}(\\mu_W, \\Sigma_W, I_P)$, the predictive
    $f = z^\\top W$ has

    $$
    \\mathrm{Var}[f_j] = m^\\top \\Sigma_W m
        + \\sum_q v_q \\mu_{W,qj}^2
        + \\sum_q v_q \\Sigma_{W,qq}
    $$

    The first and third terms do not depend on the output index, so they are
    computed once as ``(T, 1)`` columns and broadcast over ``P``. Predictive
    variance for very wide outputs therefore costs barely more than the mean.

    Args:
        z_mean: Latent predictive means, shape ``(T, Q)``.
        z_var: Latent predictive marginal variances, shape ``(T, Q)``.
        mu_W: Decoder posterior mean, shape ``(Q, P)``.
        Sigma_W: Decoder posterior row covariance, shape ``(Q, Q)``.
        noise_var: If given, added to the variance for the observation-noise
            predictive rather than the signal predictive.

    Returns:
        Tuple of ``(mean, variance)``, both shape ``(T, P)``.
    """
    mean = einx.dot("t q, q p -> t p", z_mean, mu_W)
    decoder = jnp.sum((z_mean @ Sigma_W) * z_mean, axis=-1, keepdims=True)
    latent = einx.dot("t q, q p -> t p", z_var, mu_W**2)
    cross = z_var @ jnp.diagonal(Sigma_W)[:, None]
    var = decoder + latent + cross
    return mean, var if noise_var is None else var + noise_var


def warp_to_base(
    warp: AbstractBijection,
    Y: Float[Array, "N P"] | Float[Array, " N"],
) -> tuple[Float[Array, "N P"] | Float[Array, " N"], Float[Array, ""]]:
    """Map observations into the space where the model is Gaussian.

    A warp with event shape ``(P,)`` -- one marginal transform per output
    channel -- is applied independently to each of the ``N`` rows, and one with
    event shape ``()`` to every reading.

    !!! warning "The warp must be elementwise"
        The event shape check below cannot tell a per-channel bijection
        from a *coupled* one (a triangular affine transform has the same
        ``(P,)`` event shape and passes). A coupled warp trains and
        conditions without complaint, but prediction keeps only per-channel
        marginal moments and evaluates every channel at the same scalar
        quadrature node, which silently imposes perfect standardized
        correlation. Pass a genuinely marginal transform such as
        ``gauss_flows_maps.bijections.RQSplineMarginal``; a coupled one
        would need the full joint covariance and multidimensional integration.

    Args:
        warp: Elementwise bijection with event shape ``(P,)`` — one marginal
            transform per output channel — or ``()``. flowjax convention:
            ``transform`` maps base to data, ``inverse`` maps data to base,
            so this uses ``inverse``.
        Y: Observations of shape ``(N, P)``, or any shape for a ``()`` warp.

    Returns:
        Tuple of ``(Y_tilde, total_log_det)``.
    """
    if warp.cond_shape is not None:
        raise ValueError(
            "Conditional warps are not supported here: the log-det Jacobian "
            "would depend on the inputs, and the per-channel marginal "
            "interpretation no longer holds."
        )
    if warp.shape == ():
        z, log_det = jax.vmap(warp.inverse_and_log_det)(Y.reshape(-1))
        return z.reshape(Y.shape), jnp.sum(log_det)
    if Y.ndim != 2 or warp.shape != (Y.shape[1],):
        raise ValueError(
            f"Warp event shape must be () or (P,) = {Y.shape[1:]} -- one marginal "
            f"transform per output channel; got {warp.shape}."
        )
    Ytil, log_det = jax.vmap(warp.inverse_and_log_det)(Y)
    return Ytil, jnp.sum(log_det)


def warped_lfr_log_prob(
    Y: Float[Array, "N P"],
    Z: Float[Array, "N Q"],
    noise_var: Float[Array, ""],
    warp: AbstractBijection,
    *,
    jitter: float = 1e-12,
) -> Float[Array, ""]:
    r"""Collapsed latent-factor log-likelihood on warped observations.

    Models $G^{-1}(y_j) = Z w_j + \epsilon$, so

    $$
    \log p(Y) = \log p_{\mathrm{collapsed}}(G^{-1}(Y), Z, \sigma^2)
              + \sum_{n,j} \log \left| \partial G^{-1} / \partial y \right|
    $$

    The Jacobian term is free of $Z$, $W$ and $\sigma$, so the analytic
    decoder marginalization of
    [`collapsed_lfr_log_prob`][pyrox_gp.collapsed_lfr_log_prob] is
    unchanged and the cost stays linear in $P$.

    !!! warning "Warp direction is a performance cliff"
        This evaluates ``G^{-1}`` (``inverse``) on every step, so a warp
        that is cheap forward and expensive backward costs dearly:
        ``MixtureGaussianCDF.inverse`` runs a bisection solver and is ~40x
        its own forward cost, ~459x slower end-to-end than the
        alternative. Prefer ``gauss_flows_maps.bijections.RQSplineMarginal``
        — closed-form in both directions and the exact identity at initialization.

        Wrapping a mixture-CDF warp in ``flowjax.bijections.Invert`` is
        cheap, but it is **a different model, not a faster route to the
        same one**: this function applies ``warp.inverse``, which is
        ``M.inverse`` for ``M`` and ``M.transform`` for ``Invert(M)``, so
        the two map ``Y`` to different base values and define different
        likelihoods. Choose it because the flipped map is the warp you
        want, never as a drop-in speedup.

    Args:
        Y: Observations of shape ``(N, P)``. Must lie inside the warp's
            support.
        Z: Latent factor values at the training inputs, shape ``(N, Q)``.
        noise_var: Scalar isotropic observation noise variance, in the
            warped space.
        warp: Bijection with event shape ``(P,)``.
        jitter: Added to ``noise_var`` before inversion.

    Returns:
        Scalar log-likelihood.
    """
    Ytil, log_det = warp_to_base(warp, Y)
    return collapsed_lfr_log_prob(Ytil, Z, noise_var, jitter=jitter) + log_det


def warped_decoder_posterior(
    Y: Float[Array, "N P"],
    Z: Float[Array, "N Q"],
    noise_var: Float[Array, ""],
    warp: AbstractBijection,
    *,
    jitter: float = 1e-12,
) -> tuple[Float[Array, "Q P"], Float[Array, "Q Q"]]:
    """Matrix-normal decoder posterior, read in the warped space.

    Identical to [`decoder_posterior`][pyrox_gp.decoder_posterior] applied
    to ``G^{-1}(Y)`` -- the warp does not change the conjugacy.

    Args:
        Y: Observations of shape ``(N, P)``.
        Z: Latent factor values, shape ``(N, Q)``.
        noise_var: Scalar isotropic observation noise variance, in the
            warped space.
        warp: Bijection with event shape ``(P,)``.
        jitter: Added to ``noise_var`` before inversion.

    Returns:
        Tuple of ``(mean, row_cov)`` with shapes ``(Q, P)`` and ``(Q, Q)``.
    """
    Ytil, _ = warp_to_base(warp, Y)
    return decoder_posterior(Ytil, Z, noise_var, jitter=jitter)
