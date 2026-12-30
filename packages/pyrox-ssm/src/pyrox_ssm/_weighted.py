"""Known mixtures of independent Markov GPs, as one linear-Gaussian SSM."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import einx
import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import numpyro
from gaussx_infer import SDEKernel
from jax.scipy.linalg import block_diag
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_ssm._lgssm import LinearGaussianSSMPrior
from pyrox_ssm._markov import (
    _increasing_times,
    _kernel_initial_covariance,
    _merge_rows,
    _merge_times,
    _reaches_back,
)


def _alike(kernels: tuple[SDEKernel, ...]) -> list[tuple[SDEKernel, ...]]:
    """Runs of neighbouring kernels that differ only in their numbers."""

    def layout(kernel: SDEKernel) -> object:
        leaves, structure = jax.tree.flatten(kernel)
        if not all(eqx.is_array_like(leaf) for leaf in leaves):
            return object()  # like no other: a function can't be stacked
        return structure, [(jnp.shape(x), jnp.result_type(x)) for x in leaves]

    runs: list[tuple[SDEKernel, ...]] = []
    for kernel in kernels:
        if runs and layout(runs[-1][0]) == layout(kernel):
            runs[-1] = (*runs[-1], kernel)
        else:
            runs.append((kernel,))
    return runs


def _over_run(fn: Callable[[SDEKernel], Any], run: tuple[SDEKernel, ...]) -> Any:
    """``fn`` of every kernel of a run, stacked on a new leading axis.

    One `jax.vmap` for the whole run, so fifty stations compile as fast as one; a
    kernel is evaluated once if the whole run has the very same parameters.
    """
    first, count = jax.tree.leaves(run[0]), len(run)
    # the same arrays, not equal ones, which can't be told under jax.jit
    if all(
        a is b
        for kernel in run
        for a, b in zip(jax.tree.leaves(kernel), first, strict=True)
    ):
        return jax.tree.map(
            lambda x: jnp.broadcast_to(x, (count, *jnp.shape(x))), fn(run[0])
        )

    def stack(*leaves: Any) -> Array:
        return jnp.stack([jnp.asarray(leaf) for leaf in leaves])

    return jax.vmap(fn)(jax.tree.map(stack, *run))


def _on_diagonal(blocks: Float[Array, "J *T d e"]) -> Float[Array, "*T Jd Je"]:
    """One matrix per time, with the $J$ blocks on its diagonal."""
    count, *batch, rows, columns = blocks.shape
    eye = jnp.eye(count, dtype=blocks.dtype)
    # Σ_j e_j e_jᵀ ⊗ B_j
    out = einx.multiply("j ... d e, j r -> ... j d r e", blocks, eye)
    return out.reshape(*batch, count * rows, count * columns)


def _block_diag(runs: list[Array]) -> Array:
    """The runs of blocks, ``(J, d, e)`` or ``(J, T, d, e)``, on one diagonal."""
    matrices = [_on_diagonal(blocks) for blocks in runs]
    if runs[0].ndim == 3:
        return block_diag(*matrices)
    return jax.vmap(block_diag)(*matrices)


class WeightedMarkovGPPrior(eqx.Module):
    r"""Outputs that are known mixes of independent Markov GPs.

    With $J$ independent GPs $g_j \sim \mathcal{GP}(0, k_j)$ and known weights
    $C_k \in \mathbb{R}^{M \times J}$ at time $t_k$, output $i$ reads

    $$
    y_{k,i} = \mu_i(t_k) + \sum_{j=1}^{J} [C_k]_{ij}\, g_j(t_k)
      + \varepsilon_{k,i}, \qquad
    \varepsilon_{k,i} \sim \mathcal{N}(0, \sigma_i^2).
    $$

    The weights hold what is known and the GPs what drifts:

    - *A tide whose strength changes.* The weights are
      $\cos \omega t_k$ and $\sin \omega t_k$, and the two GPs are the slow
      amplitudes.
    - *Several sensors of one signal.* One GP is shared, with each sensor's
      gain as its weight, and one GP per sensor is its own drift.
    - *A map.* The weights are functions of space at the $M$ places, and the
      GPs are their amplitudes in time.

    The state stacks the states of the GPs, so the filter costs
    $O(T (D^3 + M^3))$ with $D = \sum_j d_j$.

    Attributes:
        sde_kernels: The $J$ kernels, one per GP; their state sizes may differ.
        times: Strictly increasing times, ``(T,)``.
        weights: Known weights, ``(T, M, J)``, or one ``(M, J)`` matrix for
            every time.
        mean_fn: Optional mean function ``times -> (T, M)``; zero by default.

    Raises:
        ValueError: If there is no kernel, ``times`` is not 1-D and strictly
            increasing (concrete values only), or ``weights`` has another
            shape.

    Examples:
        A tide of period 0.5 days whose strength drifts over weeks:

        >>> import jax.numpy as jnp
        >>> import pyrox_ssm as pss
        >>> times = jnp.linspace(0.0, 10.0, 81)
        >>> phase = 2 * jnp.pi * times / 0.5
        >>> weights = jnp.stack([jnp.cos(phase), jnp.sin(phase)], axis=-1)[:, None]
        >>> slow = pss.MaternSDE(variance=1.0, lengthscale=14.0, order=1)
        >>> prior = pss.WeightedMarkovGPPrior((slow, slow), times, weights)
        >>> cond = prior.condition(jnp.cos(phase)[:, None], 0.01)
        >>> amplitudes, _ = cond.predict_latents(jnp.array([5.0]))
        >>> amplitudes.round(1).tolist()
        [[1.0, 0.0]]
    """

    sde_kernels: tuple[SDEKernel, ...]
    times: Float[Array, " T"]
    weights: Float[Array, "T M J"] | Float[Array, "M J"]
    mean_fn: Callable[[Float[Array, " T"]], Float[Array, "T M"]] | None = None

    def __init__(
        self,
        sde_kernels: tuple[SDEKernel, ...],
        times: Float[Array, " T"],
        weights: Float[Array, "T M J"] | Float[Array, "M J"],
        mean_fn: Callable[[Float[Array, " T"]], Float[Array, "T M"]] | None = None,
    ) -> None:
        sde_kernels = tuple(sde_kernels)
        if not sde_kernels:
            raise ValueError("sde_kernels must hold at least one kernel")
        times = _increasing_times(times)
        weights = jnp.asarray(weights, dtype=jnp.result_type(weights, 0.0))
        n_steps, n_latents = times.shape[0], len(sde_kernels)
        if (
            weights.ndim not in (2, 3)
            or weights.shape[-1] != n_latents
            or (weights.ndim == 3 and weights.shape[0] != n_steps)
        ):
            raise ValueError(
                f"weights must have shape (T, M, J) or (M, J) with T = {n_steps} "
                f"times and J = {n_latents} kernels, got {tuple(weights.shape)!r}"
            )
        self.sde_kernels = sde_kernels
        self.times = times
        self.weights = weights
        self.mean_fn = mean_fn

    @property
    def n_outputs(self) -> int:
        """Number of outputs $M$."""
        return self.weights.shape[-2]

    @property
    def state_dim(self) -> int:
        r"""Joint state dimension $D = \sum_j d_j$."""
        return sum(kernel.state_dim for kernel in self.sde_kernels)

    def _rows(self) -> Float[Array, "J D"]:
        """The matrix that reads every GP off the joint state, $g = G x$."""
        return _block_diag(
            [
                _over_run(lambda k: k.measurement_row(), run)
                for run in _alike(self.sde_kernels)
            ]
        )

    def as_lgssm(
        self, noise_var: Float[Array, ""] | Float[Array, " M"]
    ) -> LinearGaussianSSMPrior:
        r"""This model as a `pyrox_ssm.LinearGaussianSSMPrior` over $D$ states.

        $A_k$, $Q_k$ and $P_0$ are block-diagonal, one block per GP, and the
        observation matrix is $H_k = C_k G$ with
        $G = \mathrm{blockdiag}(H^{(1)}, \dots, H^{(J)})$. As in
        `pyrox_ssm.MarkovGPPrior.as_lgssm`, the first step has length zero.

        Args:
            noise_var: Observation noise variance, a scalar or one per
                output, ``(M,)``.

        Returns:
            The `pyrox_ssm.LinearGaussianSSMPrior` with $T$ steps, state
            dimension $D$ and $M$ outputs.

        Raises:
            ValueError: If ``noise_var`` is neither a scalar nor ``(M,)``, or
                if ``mean_fn`` does not return ``(T, M)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernels = tuple(pss.MaternSDE(1.0, 2.0, order=p) for p in (0, 1))
            >>> prior = pss.WeightedMarkovGPPrior(
            ...     kernels, jnp.arange(5.0), jnp.ones((3, 2))
            ... )
            >>> lgssm = prior.as_lgssm(0.1)
            >>> lgssm.transition.shape, lgssm.obs_model.shape
            ((5, 3, 3), (3, 3))
        """
        noise_var = jnp.asarray(noise_var)
        if noise_var.shape not in ((), (self.n_outputs,)):
            raise ValueError(
                f"noise_var must be a scalar or have shape ({self.n_outputs},), "
                f"one variance per output, got {tuple(noise_var.shape)!r}"
            )

        def model(kernel: SDEKernel) -> tuple[Array, Array, Array]:
            A, Q = kernel.discretise_times(self.times)
            return A, Q, _kernel_initial_covariance(kernel, self.times[0])

        runs = [_over_run(model, run) for run in _alike(self.sde_kernels)]
        transition, process_noise, init_cov = (
            _block_diag(list(part)) for part in zip(*runs, strict=True)
        )
        # H_k = C_k G
        obs_model = einx.dot("... m j, j d -> ... m d", self.weights, self._rows())
        obs_noise = jnp.diag(jnp.broadcast_to(noise_var, (self.n_outputs,)))
        # the filter scans over the steps, so its matrices need one dtype
        dtype = transition.dtype
        return LinearGaussianSSMPrior(
            transition=transition,
            obs_model=obs_model.astype(dtype),
            process_noise=process_noise.astype(dtype),
            obs_noise=obs_noise.astype(dtype),
            init_mean=jnp.zeros(init_cov.shape[0], dtype=dtype),
            init_cov=init_cov.astype(dtype),
            obs_offset=None if self.mean_fn is None else self.mean_fn(self.times),
        )

    def log_marginal(
        self,
        y: Float[Array, "T M"],
        noise_var: Float[Array, ""] | Float[Array, " M"],
        *,
        mask: Bool[Array, " T"] | Bool[Array, "T M"] | None = None,
    ) -> Float[Array, ""]:
        r"""Marginal log-likelihood of the observed entries.

        It equals that of the dense Gaussian whose covariance between output
        $i$ at $t$ and output $i'$ at $t'$ is
        $\sum_j [C(t)]_{ij} [C(t')]_{i'j}\, k_j(t, t')$ plus the noise.

        Args:
            y: Observations, ``(T, M)``. Masked entries may be ``NaN``.
            noise_var: Observation noise variance, scalar or ``(M,)``.
            mask: ``True`` where observed, per time ``(T,)`` or per entry
                ``(T, M)``; ``None`` for all.

        Returns:
            The scalar log marginal.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=0)
            >>> prior = pss.WeightedMarkovGPPrior(
            ...     (kernel,), jnp.arange(3.0), jnp.array([[1.0], [0.5]])
            ... )
            >>> prior.log_marginal(jnp.zeros((3, 2)), 0.1).shape
            ()
        """
        return self.as_lgssm(noise_var).log_marginal(y, mask=mask)

    def condition(
        self,
        y: Float[Array, "T M"],
        noise_var: Float[Array, ""] | Float[Array, " M"],
        *,
        mask: Bool[Array, " T"] | Bool[Array, "T M"] | None = None,
    ) -> ConditionedWeightedMarkovGP:
        r"""Condition on the observations.

        Args:
            y: Observations, ``(T, M)``. Masked entries may be ``NaN``.
            noise_var: Observation noise variance, scalar or ``(M,)``.
            mask: ``True`` where observed, per time ``(T,)`` or per entry
                ``(T, M)``; ``None`` for all.

        Returns:
            A `ConditionedWeightedMarkovGP`, which predicts the outputs and
            the GPs behind them, and draws from them.

        Raises:
            ValueError: If ``y`` or ``mask`` has the wrong shape.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=0)
            >>> prior = pss.WeightedMarkovGPPrior(
            ...     (kernel,), jnp.arange(3.0), jnp.array([[1.0], [0.5]])
            ... )
            >>> y = jnp.array([[0.2, 0.1], [0.4, jnp.nan], [0.3, 0.2]])
            >>> cond = prior.condition(y, 0.1, mask=~jnp.isnan(y))
            >>> mean, var = cond.predict(jnp.array([0.5, 4.0]))
            >>> mean.shape
            (2, 2)
        """
        shape = (self.times.shape[0], self.n_outputs)
        y = jnp.asarray(y)
        if y.shape != shape:
            raise ValueError(f"y must have shape {shape}, got {tuple(y.shape)!r}")
        mask = jnp.ones(shape, dtype=bool) if mask is None else jnp.asarray(mask)
        if mask.shape == shape[:1]:
            mask = jnp.broadcast_to(mask[:, None], shape)
        if mask.shape != shape:
            raise ValueError(
                f"mask must have shape {shape[:1]} or {shape}, got "
                f"{tuple(mask.shape)!r}"
            )
        return ConditionedWeightedMarkovGP(
            self, y, jnp.asarray(noise_var), mask.astype(bool)
        )


class ConditionedWeightedMarkovGP(eqx.Module):
    r"""A `WeightedMarkovGPPrior` conditioned on its observations.

    Attributes:
        prior: The conditioned prior.
        y: Observations, ``(T, M)``; unobserved entries may be ``NaN``.
        noise_var: Observation noise variance, scalar or ``(M,)``.
        mask: The ``(T, M)`` observation mask.
    """

    prior: WeightedMarkovGPPrior
    y: Float[Array, "T M"]
    noise_var: Float[Array, ""] | Float[Array, " M"]
    mask: Bool[Array, "T M"]

    def predict(
        self,
        t_star: Float[Array, " S"],
        weights: Float[Array, "S N J"] | Float[Array, "N J"] | None = None,
        *,
        include_noise: bool = False,
    ) -> tuple[Float[Array, "S N"], Float[Array, "S N"]]:
        r"""Mean and variance of the outputs at the test times.

        Args:
            t_star: Test times, ``(S,)``, in any order.
            weights: Weights at the test times, ``(S, N, J)`` or one ``(N, J)``
                matrix. They may read other outputs than the trained ones,
                such as other places of a map; the mean function is then left
                out. ``None`` uses the prior's weights, which needs them to be
                constant in time.
            include_noise: Add the noise variance, for the band a new
                observation should fall in. Only with ``weights=None`` or one
                shared noise variance.

        Returns:
            ``(mean, var)``, each ``(S, N)``, with $N = M$ by default.

        Raises:
            ValueError: If the weights are needed and missing, or have the
                wrong shape.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=0)
            >>> prior = pss.WeightedMarkovGPPrior(
            ...     (kernel,), jnp.arange(3.0), jnp.array([[1.0], [0.5]])
            ... )
            >>> cond = prior.condition(jnp.zeros((3, 2)), 0.1)
            >>> mean, var = cond.predict(jnp.array([0.5, 4.0]))
            >>> mean.shape, var.shape
            ((2, 2), (2, 2))
        """
        t_star = jnp.asarray(t_star)
        own = weights is None
        C = self._test_weights(t_star, weights)
        mean, cov = self._latent_moments(t_star)
        # C g and diag(C Cov[g] Cᵀ)
        out = einx.dot("s n j, s j -> s n", C, mean)
        var = einx.dot("s n i, s i j, s n j -> s n", C, cov, C)
        if own and self.prior.mean_fn is not None:
            out = out + self.prior.mean_fn(t_star)
        if include_noise:
            if not own and self.noise_var.ndim:
                raise ValueError(
                    "include_noise with other weights needs one shared noise "
                    "variance: the trained outputs' variances don't apply to them."
                )
            var = var + self.noise_var
        return out, var

    def predict_latents(
        self, t_star: Float[Array, " S"]
    ) -> tuple[Float[Array, "S J"], Float[Array, "S J"]]:
        r"""Mean and variance of every GP $g_j$ at the test times.

        Args:
            t_star: Test times, ``(S,)``, in any order.

        Returns:
            ``(mean, var)``, each ``(S, J)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernels = tuple(pss.MaternSDE(1.0, 2.0, order=p) for p in (0, 1))
            >>> prior = pss.WeightedMarkovGPPrior(
            ...     kernels, jnp.arange(3.0), jnp.ones((1, 2))
            ... )
            >>> mean, var = prior.condition(jnp.zeros((3, 1)), 0.1).predict_latents(
            ...     jnp.array([0.5])
            ... )
            >>> mean.shape
            (1, 2)
        """
        mean, cov = self._latent_moments(t_star)
        return mean, jnp.diagonal(cov, axis1=-2, axis2=-1)

    def sample(
        self,
        key: PRNGKeyArray,
        n_paths: int = 1,
        t_star: Float[Array, " S"] | None = None,
    ) -> Float[Array, "P S J"]:
        r"""Joint draws of the GPs $g_j$ over the test times.

        Multiply them by the weights for paths of the outputs. The GPs of one
        draw belong together: an output fixes a mix of them better than any
        one alone.

        Args:
            key: PRNG key.
            n_paths: Number of joint draws $P$.
            t_star: Optional test times, ``(S,)``, in any order; ``None``
                draws at the prior's times.

        Returns:
            The paths, ``(P, S, J)``, without the mean function.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=0)
            >>> prior = pss.WeightedMarkovGPPrior(
            ...     (kernel,), jnp.arange(3.0), jnp.array([[1.0], [0.5]])
            ... )
            >>> cond = prior.condition(jnp.zeros((3, 2)), 0.1)
            >>> cond.sample(jr.key(0), 8, jnp.array([0.5, 4.0])).shape
            (8, 2, 1)
        """
        lgssm, y, mask, rows = self._merged(t_star)
        state = lgssm.filter(y, mask=mask)
        states = gaussx_infer.rts_sample(state, lgssm.transition, key, n_paths)
        return einx.dot("p s d, j d -> p s j", states[:, rows], self.prior._rows())

    def _test_weights(
        self,
        t_star: Float[Array, " S"],
        weights: Float[Array, "S N J"] | Float[Array, "N J"] | None,
    ) -> Float[Array, "S N J"]:
        """The weights at the test times, one matrix per time."""
        if weights is None:
            weights = self.prior.weights
            if weights.ndim == 3:
                raise ValueError(
                    "The prior's weights change with time, so predict needs "
                    "weights= at the test times, shaped (S, M, J)."
                )
        weights = jnp.asarray(weights)
        n_latents = len(self.prior.sde_kernels)
        if weights.ndim == 2:
            weights = jnp.broadcast_to(weights, (t_star.shape[0], *weights.shape))
        if weights.ndim != 3 or weights.shape[::2] != (t_star.shape[0], n_latents):
            raise ValueError(
                f"weights must have shape (S, N, J) or (N, J) with "
                f"S = {t_star.shape[0]} test times and J = {n_latents} kernels, "
                f"got {tuple(weights.shape)!r}"
            )
        return weights

    def _latent_moments(
        self, t_star: Float[Array, " S"] | None
    ) -> tuple[Float[Array, "S J"], Float[Array, "S J J"]]:
        """Posterior mean and covariance of the GPs at each test time.

        ``None`` is the prior's own times, without a second row for each.
        """
        lgssm, y, mask, rows = self._merged(t_star)
        means, covs, _ = lgssm.smooth(y, mask=mask)
        G = self.prior._rows()
        mean = einx.dot("s d, j d -> s j", means[rows], G)
        return mean, einx.dot("i d, s d e, j e -> s i j", G, covs[rows], G)

    def _merged(
        self, t_star: Float[Array, " S"] | None
    ) -> tuple[
        LinearGaussianSSMPrior,
        Float[Array, "TS M"],
        Bool[Array, "TS M"],
        Int[Array, " S"] | slice,
    ]:
        """The model and the data with the test times as unobserved rows."""
        prior = self.prior
        if t_star is None:
            return prior.as_lgssm(self.noise_var), self.y, self.mask, slice(None)
        merged_times, order, rows = _merge_times(
            prior.times,
            t_star,
            stationary=all(map(_reaches_back, prior.sde_kernels)),
        )

        # The mean goes off the data here, since mean_fn may only know the
        # model's own times; the weights of an unobserved row are never read.
        y = self.y if prior.mean_fn is None else self.y - prior.mean_fn(prior.times)
        weights = (
            prior.weights
            if prior.weights.ndim == 2
            else _merge_rows(prior.weights, order)
        )
        # tree_at skips __init__, whose strictly-increasing check a test time
        # equal to a grid time would fail; a zero step is A = I, Q = 0.
        merged = eqx.tree_at(
            lambda p: (p.times, p.weights, p.mean_fn),
            prior,
            (merged_times, weights, None),
            is_leaf=lambda x: x is None,
        )
        return (
            merged.as_lgssm(self.noise_var),
            _merge_rows(y, order),
            _merge_rows(self.mask, order),
            rows,
        )


def weighted_markov_gp_factor(
    name: str,
    prior: WeightedMarkovGPPrior,
    y: Float[Array, "T M"],
    noise_var: Float[Array, ""] | Float[Array, " M"],
    *,
    mask: Bool[Array, " T"] | Bool[Array, "T M"] | None = None,
) -> None:
    r"""Add the log marginal of a `WeightedMarkovGPPrior` to a NumPyro model.

    Args:
        name: The factor site name.
        prior: The prior, built from the sampled hyperparameters.
        y: Observations, ``(T, M)``. Masked entries may be ``NaN``.
        noise_var: Observation noise variance, scalar or ``(M,)``.
        mask: ``True`` where observed, ``(T,)`` or ``(T, M)``; ``None`` for all.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> import pyrox_ssm as pss
        >>> times, gains = jnp.arange(3.0), jnp.array([[1.0], [0.5]])
        >>> def model(y):
        ...     ell = numpyro.sample("lengthscale", dist.LogNormal(0.0, 1.0))
        ...     kernel = pss.MaternSDE(variance=1.0, lengthscale=ell, order=1)
        ...     prior = pss.WeightedMarkovGPPrior((kernel,), times, gains)
        ...     pss.weighted_markov_gp_factor("y", prior, y, 0.1)
        >>> seeded = numpyro.handlers.seed(model, 0)
        >>> trace = numpyro.handlers.trace(seeded).get_trace(jnp.zeros((3, 2)))
        >>> sorted(trace)
        ['lengthscale', 'y']
    """
    numpyro.factor(name, prior.log_marginal(y, noise_var, mask=mask))
