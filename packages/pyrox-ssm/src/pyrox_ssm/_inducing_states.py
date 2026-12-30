r"""Sparse Markov GP on inducing *states*, linear in readings and in states.

`pyrox_ssm.SparseMarkovGPPrior` summarises a record by the values $f(Z)$ at
``M`` inducing times. A value does not separate the past of a Markov GP from its
future (its state does), so every reading depends on every value and the cost is
$O(M^3 + N M)$. Here the inducing variables are the whole states
$\mathbf{u}_m = \mathbf{z}(\tau_m) \in \mathbb{R}^d$ of the SDE kernel at the
inducing times $\tau_1 < \dots < \tau_M$. Given the two states around it, a
reading is independent of all others,

$$
f(t_n) \mid \mathbf{u} \sim \mathcal{N}(\mathbf{w}_n^\top
\mathbf{u}_{[m, m+1]},\; v_n^\perp), \qquad \tau_m \le t_n < \tau_{m+1},
$$

so the best Gaussian $q(\mathbf{u})$ has the block-tridiagonal precision of the
prior plus one $2d \times 2d$ block per pair of neighbouring states, the sum of
its readings' sites. One pass costs $O(N d^2 + M d^3)$, and what is kept
does not grow with ``N`` (Adam et al., 2020; Wilkinson, Solin & Adam, 2021).

The sites come from conjugate-computation variational inference (Khan & Lin,
2017): with $\bar g_n = \partial_{\mu_n} \mathbb{E}_q[\log p(y_n \mid f_n)]$ and
$\bar h_n = \partial^2_{\mu_n} \mathbb{E}_q[\log p(y_n \mid f_n)]$, reading ``n``
adds the precision $-\bar h_n \mathbf{w}_n \mathbf{w}_n^\top$. For Gaussian
noise one update is exact and the bound is Titsias's (2009) collapsed one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import argminax.solve
import einx
import equinox as eqx
import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpyro
from gaussx_infer import AbstractIntegrator, GaussHermiteIntegrator, SDEKernel
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray
from pyrox.likelihoods import GaussianLikelihood, Likelihood
from pyrox_gauss._site_loop import _cavity_site_derivatives

from pyrox_ssm._lgssm import _psd_root
from pyrox_ssm._markov import (
    MarkovGPPrior,
    _observation_mask,
    _require_stationary,
)
from pyrox_ssm._markov_sites import as_gaussx_likelihood
from pyrox_ssm._sparse_markov import _psd_operator


class _PairSites(NamedTuple):
    """Summed sites of the readings between two neighbouring inducing states."""

    shift: Float[Array, "Mm1 P"]
    precision: Float[Array, "Mm1 P P"]


class _Projection(NamedTuple):
    r"""How each time sees the inducing states around it.

    Attributes:
        index: The pair $m(n)$, the states $m$ and $m + 1$.
        weights: $\mathbf{w}_n$ on the two stacked states, ``P = 2 d``.
        lost: $v_n^\perp$, the variance of $f(t_n)$ the two states leave open.
    """

    index: Int[Array, " N"]
    weights: Float[Array, "N P"]
    lost: Float[Array, " N"]


class _StateMarginals(NamedTuple):
    r"""Marginals of $q(\mathbf{u})$: means, covariances and lag-one covariances."""

    means: Float[Array, "M d"]
    covs: Float[Array, "M d d"]
    cross_covs: Float[Array, "Mm1 d d"]
    log_det_precision: Float[Array, ""]


class InducingStatesPrior(eqx.Module):
    r"""Markov GP prior with its whole state induced at ``M`` times.

    $$
    \mathbf{u}_m = \mathbf{z}(\tau_m), \qquad
    \mathbf{u}_{m+1} \mid \mathbf{u}_m \sim \mathcal{N}(A_m \mathbf{u}_m, Q_m),
    \qquad f(t) = \mu(t) + H \mathbf{z}(t).
    $$

    `condition` finds the Gaussian $q(\mathbf{u})$ that maximises the bound on
    the log evidence, for any scalar-latent likelihood, and returns a
    `ConditionedInducingStates`. An inducing time at every reading gives the
    exact Markov GP for Gaussian noise and, for any other likelihood, the full
    variational fit $q(\mathbf{f}) \approx p(\mathbf{f} \mid \mathbf{y})$ with
    nothing lost to the inducing states. As a rule of thumb, start with a spacing
    of a quarter of the lengthscale and add states until the bound stops rising.
    States very close to each other lose digits, since $Q_m$ shrinks like
    $\Delta^{2d-1}$ and the precision holds its inverse: in float64 keep at least
    about 1/50 of a lengthscale for $d \ge 3$, and in float32 a quarter.

    Attributes:
        sde_kernel: A stationary `SDEKernel` whose steps all carry noise: the
            Matérn kernels, `RBFSDE`, and their sums and products. A kernel with
            a deterministic part (`CosineSDE`, `PeriodicSDE`, `ConstantSDE`) has
            singular $Q_m$ and no precision, unless a product makes it noisy.
        Z: Strictly increasing inducing times $\tau$, at least two.
        mean_fn: Optional mean function ``times -> (N,)``; zero by default.
    """

    sde_kernel: SDEKernel
    Z: Float[Array, " M"]
    mean_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None

    def __init__(
        self,
        sde_kernel: SDEKernel,
        Z: Float[Array, " M"],
        mean_fn: Callable[[Float[Array, " N"]], Float[Array, " N"]] | None = None,
    ) -> None:
        # one dtype for the times and the kernel, the wider of the two
        dtype = jnp.result_type(Z, sde_kernel.sde_params().H)
        Z = jnp.asarray(Z, dtype=dtype)
        if Z.ndim != 1 or Z.shape[0] < 2:
            raise ValueError(
                f"Z must be 1-D with at least two inducing times, got shape "
                f"{tuple(Z.shape)!r}"
            )
        try:
            if not bool(jnp.all(jnp.diff(Z) > 0)):
                raise ValueError("Z must be strictly increasing")
            _, Q = sde_kernel.discretise(Z[1] - Z[0])
            if not bool(gaussx_linalg.logdet(_psd_operator(Q)) > -jnp.inf):
                raise ValueError(
                    f"{type(sde_kernel).__name__} has a part that moves with no noise "
                    "(as CosineSDE, PeriodicSDE and ConstantSDE do), so its inducing "
                    "states have no precision; multiply that part by a Matérn "
                    "kernel. A noisy kernel lands here when the inducing times are "
                    "too close together for the dtype"
                )
        except jax.errors.TracerBoolConversionError:
            pass
        self.sde_kernel = sde_kernel
        self.Z = Z
        self.mean_fn = mean_fn

    @property
    def num_inducing(self) -> int:
        """Number of inducing states $M$."""
        return self.Z.shape[0]

    def mean(self, times: Float[Array, " N"]) -> Float[Array, " N"]:
        """Evaluate the mean function at ``times``; zero by default."""
        return jnp.zeros_like(times) if self.mean_fn is None else self.mean_fn(times)

    def _stationary_covariance(self) -> Float[Array, "d d"]:
        return _require_stationary(self.sde_kernel, self.sde_kernel.sde_params().P_inf)

    def project(self, times: Float[Array, " N"]) -> _Projection:
        r"""Weights of the two neighbouring states on $f(t_n)$, and what they miss.

        Between two inducing times, with $A_1, Q_1$ the step from $\tau_m$ to
        $t_n$ and $A_2, Q_2$ the step from $t_n$ to $\tau_{m+1}$,

        $$
        G = Q_1 A_2^\top (A_2 Q_1 A_2^\top + Q_2)^{-1}, \qquad
        \mathbf{w}_n^\top = H [A_1 - G A_2 A_1,\; G], \qquad
        v_n^\perp = H (Q_1 - G A_2 Q_1) H^\top.
        $$

        Outside $[\tau_1, \tau_M]$ only the nearest state carries weight.

        Args:
            times: Times of shape ``(N,)``, in any order.

        Returns:
            The pair index, weights and lost variance of each time.
        """
        times = jnp.asarray(times, dtype=self.Z.dtype)
        H = self.sde_kernel.sde_params().H[0]
        P_inf = self._stationary_covariance()
        state_dim = P_inf.shape[0]
        first, last = self.Z[0], self.Z[-1]
        index = jnp.clip(
            jnp.searchsorted(self.Z, times, side="right") - 1, 0, self.num_inducing - 2
        )

        def one(t: Float[Array, ""], m: Int[Array, ""]):
            # where, not clip: at a tie with an end, clip halves the gradient
            early, late = t < first, t > last
            inside = jnp.where(early, first, jnp.where(late, last, t))
            A_1, Q_1 = self.sde_kernel.discretise(inside - self.Z[m])
            A_2, Q_2 = self.sde_kernel.discretise(self.Z[m + 1] - inside)
            # h = Q₁ Hᵀ, A₂ h: the cross-covariance of zₘ₊₁ with f(t) given zₘ
            h = Q_1 @ H
            ahead = A_2 @ h
            # Hᵀ-row of the gain, (A₂ Q₁ A₂ᵀ + Q₂)⁻¹ A₂ Q₁ Hᵀ
            gain = gaussx_linalg.solve(_psd_operator(A_2 @ Q_1 @ A_2.T + Q_2), ahead)
            left = A_1.T @ H - A_1.T @ (A_2.T @ gain)
            between = jnp.concatenate([left, gain]), H @ h - gain @ ahead

            # Past the last state: f(t) = H A z_M + noise
            A_after, Q_after = self.sde_kernel.discretise(
                jnp.where(late, t - last, 0.0)
            )
            none = jnp.zeros(state_dim, dtype=H.dtype)
            after = jnp.concatenate([none, A_after.T @ H]), H @ Q_after @ H
            # Before the first: the stationary chain run backwards,
            # E[z(t) | z₁] = P∞ Aᵀ P∞⁻¹ z₁
            A_before, _ = self.sde_kernel.discretise(jnp.where(early, first - t, 0.0))
            cross = A_before @ (P_inf @ H)
            back = gaussx_linalg.solve(_psd_operator(P_inf), cross)
            before = jnp.concatenate([back, none]), H @ P_inf @ H - cross @ back

            w, lost = (
                jnp.where(late, a, jnp.where(early, b, c))
                for a, b, c in zip(after, before, between, strict=True)
            )
            return w, jnp.where(lost < 0.0, 0.0, lost)

        weights, lost = jax.vmap(one)(times, index)
        return _Projection(index, weights, lost)

    def _pair_sites(
        self,
        projection: _Projection,
        shift: Float[Array, " N"],
        precision: Float[Array, " N"],
    ) -> _PairSites:
        r"""Sum the readings' sites over each pair of states.

        $\sum_n \lambda_n \mathbf{w}_n$ and $\sum_n \Lambda_n \mathbf{w}_n
        \mathbf{w}_n^\top$ over the readings with $m(n) = m$.
        """
        w, num_pairs = projection.weights, self.num_inducing - 1
        first = einx.multiply("n, n i -> n i", shift, w)
        second = einx.multiply("n i, n j -> n i j", w, w * precision[:, None])
        return _PairSites(
            jax.ops.segment_sum(first, projection.index, num_pairs),
            jax.ops.segment_sum(second, projection.index, num_pairs),
        )

    def _natural_step(
        self,
        projection: _Projection,
        mean: Float[Array, " N"],
        g: Float[Array, " N"],
        h: Float[Array, " N"],
    ) -> _PairSites:
        r"""The sites that a full natural-gradient step gives.

        A likelihood that is not log-concave (a heavy tail, a mixture) has
        readings with $\bar h_n > 0$. The others in the pair normally outweigh
        them; where they don't, the pair's precision is not positive and
        $q$ might not exist, so that pair counts such readings as flat.
        """
        exact = self._pair_sites(projection, g - h * mean, -h)
        h = jnp.minimum(h, 0.0)
        safe = self._pair_sites(projection, g - h * mean, -h)
        lowest = jax.vmap(
            lambda block: jnp.min(
                gaussx_linalg.eigvals(lx.MatrixLinearOperator(block, lx.symmetric_tag))
            )
        )(exact.precision)
        scale = jnp.trace(safe.precision, axis1=-2, axis2=-1)
        # a pair with fewer readings than numbers is singular: allow rounding
        keep = lowest >= -jnp.sqrt(jnp.finfo(scale.dtype).eps) * scale
        return _PairSites(
            jnp.where(keep[:, None], exact.shift, safe.shift),
            jnp.where(keep[:, None, None], exact.precision, safe.precision),
        )

    def _precision(self) -> tuple[gaussx_linalg.BlockTriDiag, Float[Array, ""]]:
        r"""The prior precision of $\mathbf{u}$ and its log-determinant."""
        P_inf = self._stationary_covariance()
        A, Q = self.sde_kernel.discretise_sequence(jnp.diff(self.Z))
        _, natural = gaussx_infer.ssm_to_naturals(
            A, Q, jnp.zeros(P_inf.shape[0], dtype=Q.dtype), P_inf
        )
        # The chain's own factors: no determinant of the assembled precision,
        # which loses digits when the inducing times are close together.
        log_det = -gaussx_linalg.logdet(_psd_operator(P_inf)) - jnp.sum(
            jax.vmap(lambda block: gaussx_linalg.logdet(_psd_operator(block)))(Q)
        )
        precision = gaussx_linalg.BlockTriDiag(
            -2.0 * natural.diagonal, -2.0 * natural.sub_diagonal
        )
        return precision, log_det

    def _marginals(
        self, precision: gaussx_linalg.BlockTriDiag, sites: _PairSites
    ) -> _StateMarginals:
        r"""Marginals of $q(\mathbf{u}) \propto p(\mathbf{u}) \prod_m$ sites."""
        d = precision.diagonal.shape[-1]
        shift = jnp.zeros((self.num_inducing, d), dtype=self.Z.dtype)
        shift = shift.at[:-1].add(sites.shift[:, :d]).at[1:].add(sites.shift[:, d:])
        diagonal = precision.diagonal.at[:-1].add(sites.precision[:, :d, :d])
        diagonal = diagonal.at[1:].add(sites.precision[:, d:, d:])
        joint = gaussx_linalg.BlockTriDiag(
            diagonal, precision.sub_diagonal + sites.precision[:, d:, :d]
        )
        factor = gaussx_linalg.cholesky(joint)
        band = gaussx_linalg.selected_inverse(joint)
        means = gaussx_linalg.solve(
            factor.T, gaussx_linalg.solve(factor, shift.ravel())
        )
        return _StateMarginals(
            means.reshape(shift.shape),
            band.diagonal,
            band.sub_diagonal,
            2.0 * gaussx_linalg.logdet(factor),
        )

    def condition(
        self,
        likelihood: Likelihood,
        times: Float[Array, " N"],
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        integrator: AbstractIntegrator | None = None,
        max_iter: int = 50,
        tol: float = 1e-6,
        damping: float = 1.0,
        max_step: float | None = 1.0,
    ) -> ConditionedInducingStates:
        r"""Summarise the readings in the inducing states.

        Gaussian noise needs one pass and is exact. Any other likelihood runs
        natural-gradient steps on the summed sites until they settle; the step
        is a pure map, so the call traces under `jax.jit`. The gradient of
        ``bound`` with respect to the kernel, the inducing times and the
        likelihood treats the fitted sites as constants, which is the full
        gradient at a converged fit, because the bound is stationary in them.
        It is approximate where outliers outweigh the other readings of a pair
        of states, whose sites are then kept positive. Check ``converged``.

        Args:
            likelihood: A `pyrox.likelihoods.GaussianLikelihood` or any other
                scalar-latent `pyrox.likelihoods.Likelihood`.
            times: Times of the readings, in any order.
            y: The readings; masked entries may be ``NaN``.
            mask: Optional boolean mask, ``True`` where a reading exists.
            integrator: Rule for the one-dimensional expectations. Defaults to
                20-point Gauss-Hermite; unused for Gaussian noise.
            max_iter: Largest number of natural-gradient steps.
            tol: Tolerance on the summed sites, as in
                `argminax.solve.site_fixed_point`.
            damping: Step size in (0, 1].
            max_step: Shortens a step whose full length would move the mean of
                some $f(t_n)$ by more than this many prior standard deviations,
                in proportion. It tames the first steps and is no strict limit;
                ``None`` takes full steps.

        Returns:
            The `ConditionedInducingStates`.

        Raises:
            ValueError: If ``times`` and ``y`` differ in shape, or ``damping``
                is outside (0, 1].

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox.likelihoods import GaussianLikelihood
            >>> from pyrox_ssm import InducingStatesPrior, MaternSDE
            >>> times = jnp.linspace(0.0, 10.0, 500)
            >>> prior = InducingStatesPrior(
            ...     MaternSDE(1.0, 2.0, order=1), jnp.linspace(0.0, 10.0, 21)
            ... )
            >>> cond = prior.condition(GaussianLikelihood(0.1), times, jnp.sin(times))
            >>> mean, var = cond.predict(jnp.array([3.3, 11.0]))
        """
        times = jnp.asarray(times, dtype=self.Z.dtype)
        y = jnp.asarray(y)
        if times.ndim != 1 or times.shape != y.shape:
            raise ValueError(
                f"times and y must be 1-D and match, got {tuple(times.shape)!r} "
                f"and {tuple(y.shape)!r}"
            )
        if not 0.0 < damping <= 1.0:
            raise ValueError(f"damping must be in (0, 1], got {damping!r}")
        observed = _observation_mask(mask, times)
        rule = GaussHermiteIntegrator(order=20) if integrator is None else integrator

        # with no reading at all, the filler of masked entries must be finite too
        y = jnp.where(jnp.any(observed), y, 1.0)
        if isinstance(likelihood, GaussianLikelihood):
            # exact for the quadratic log density of Gaussian noise
            rule = GaussHermiteIntegrator(order=3)
            target = jnp.where(observed, y, 0.0) - self.mean(times)
            noise_var = jnp.where(observed, likelihood.noise_var, 1.0)
            site_precision = observed / noise_var
            sites = self._pair_sites(
                self.project(times), site_precision * target, site_precision
            )
            iterations, converged = jnp.asarray(1), jnp.asarray(True)
        else:

            def step(sites, args):
                prior, lik, times, y, observed, projection, precision, prior_sd = args
                q = prior._marginals(precision, sites)
                offset = prior.mean(times)
                mean, var = _latent_marginals(projection, q)
                site_lik = as_gaussx_likelihood(lik, y, mask=observed)
                g, h = _cavity_site_derivatives(site_lik, mean + offset, var, rule)
                new = prior._natural_step(projection, mean, g, h)
                rate = damping
                if max_step is not None:
                    # shorten a step that moves any f(t) by more than max_step σ
                    ahead, _ = _latent_marginals(
                        projection, prior._marginals(precision, new)
                    )
                    jump = jnp.max(jnp.abs(ahead - mean)) / prior_sd
                    tiny = jnp.finfo(jump.dtype).tiny
                    rate = rate * jnp.minimum(1.0, max_step / jnp.maximum(jump, tiny))
                shift, site_precision = gaussx_infer.damped_natural_update(
                    *sites, *new, lr=rate
                )
                assert isinstance(site_precision, jax.Array)  # arrays in, arrays out
                return _PairSites(shift, site_precision)

            H = self.sde_kernel.sde_params().H[0]
            args = (
                self,
                likelihood,
                times,
                y,
                observed,
                self.project(times),
                self._precision()[0],
                jnp.sqrt(H @ self._stationary_covariance() @ H),
            )
            # the bound is stationary in the sites, so no gradient passes them
            dynamic, static = eqx.partition(args, eqx.is_array)
            args = eqx.combine(jax.lax.stop_gradient(dynamic), static)
            pair_dim = 2 * self._stationary_covariance().shape[0]
            zeros = _PairSites(
                jnp.zeros((self.num_inducing - 1, pair_dim), dtype=self.Z.dtype),
                jnp.zeros(
                    (self.num_inducing - 1, pair_dim, pair_dim), dtype=self.Z.dtype
                ),
            )
            fit = argminax.solve.site_fixed_point(
                step, zeros, args, max_iter=max_iter, tol=tol
            )
            sites = jax.lax.stop_gradient(fit.sites)
            iterations, converged = fit.n_iter, fit.converged

        return self._conditioned(
            sites, likelihood, times, y, observed, rule, iterations, converged
        )

    def _conditioned(
        self, sites, likelihood, times, y, observed, rule, iterations, converged
    ) -> ConditionedInducingStates:
        """Marginals and bound at fixed sites, differentiable in everything else."""
        precision, prior_log_det = self._precision()
        q = self._marginals(precision, sites)
        projection = self.project(times)
        mean, var = _latent_marginals(projection, q)
        mean = mean + self.mean(times)
        state = gaussx_infer.GaussianState(mean, lx.DiagonalLinearOperator(var))
        fit = gaussx_infer.expected_log_likelihood(
            as_gaussx_likelihood(likelihood, y, mask=observed), state, rule
        )
        pair_mean, pair_cov = gaussx_infer.pairwise_marginals(
            q.means, q.covs, q.cross_covs
        )
        # KL(q ‖ p) = ½ ηᵀm − ½ tr Λ_site (S + m mᵀ) + ½ (log|Λ_q| − log|Λ_p|)
        second = pair_cov + einx.multiply("m i, m j -> m i j", pair_mean, pair_mean)
        kl = 0.5 * (
            jnp.sum(sites.shift * pair_mean)
            - jnp.sum(sites.precision * second)
            + q.log_det_precision
            - prior_log_det
        )
        return ConditionedInducingStates(
            prior=self,
            state_means=q.means,
            state_covs=q.covs,
            state_cross_covs=q.cross_covs,
            bound=fit - kl,
            kl=kl,
            n_iter=iterations,
            converged=converged,
        )


def _latent_marginals(
    projection: _Projection, q: _StateMarginals
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    r"""Mean and variance of $f(t_n) - \mu(t_n)$ under $q$."""
    pair_mean, pair_cov = gaussx_infer.pairwise_marginals(q.means, q.covs, q.cross_covs)
    w, index = projection.weights, projection.index
    # wₙᵀ m
    mean = einx.dot("n i, n i -> n", w, pair_mean[index])
    # vₙ^⊥ + wₙᵀ S wₙ
    spread = einx.dot("n i, n i j -> n j", w, pair_cov[index])
    return mean, projection.lost + einx.dot("n j, n j -> n", spread, w)


class ConditionedInducingStates(eqx.Module):
    r"""The record, summarised in ``M`` states: $q(\mathbf{u})$ and its bound.

    Attributes:
        prior: The `InducingStatesPrior`.
        state_means: Mean of each inducing state.
        state_covs: Covariance of each inducing state.
        state_cross_covs: $\mathrm{Cov}(\mathbf{u}_{m+1}, \mathbf{u}_m)$.
        bound: The evidence lower bound $\mathbb{E}_q[\log p(\mathbf{y} \mid
            f)] - \mathrm{KL}(q \Vert p)$.
        kl: $\mathrm{KL}(q(\mathbf{u}) \Vert p(\mathbf{u}))$.
        n_iter: Natural-gradient steps taken; one for Gaussian noise.
        converged: Whether the sites settled within ``max_iter``.
    """

    prior: InducingStatesPrior
    state_means: Float[Array, "M d"]
    state_covs: Float[Array, "M d d"]
    state_cross_covs: Float[Array, "Mm1 d d"]
    bound: Float[Array, ""]
    kl: Float[Array, ""]
    n_iter: Int[Array, ""]
    converged: Bool[Array, ""]

    def predict(
        self, t_star: Float[Array, " N_star"]
    ) -> tuple[Float[Array, " N_star"], Float[Array, " N_star"]]:
        """Mean and variance of ``f`` at any times, without the readings.

        Args:
            t_star: Times of shape ``(N_star,)``, in any order.

        Returns:
            Tuple ``(mean, var)`` of the latent function.
        """
        t_star = jnp.asarray(t_star, dtype=self.prior.Z.dtype)
        q = _StateMarginals(
            self.state_means,
            self.state_covs,
            self.state_cross_covs,
            jnp.zeros((), dtype=self.state_means.dtype),
        )
        mean, var = _latent_marginals(self.prior.project(t_star), q)
        return mean + self.prior.mean(t_star), var

    def sample(
        self, key: PRNGKeyArray, t_star: Float[Array, " N_star"], n_paths: int = 1
    ) -> Float[Array, "S N_star"]:
        r"""Joint draws of the latent path $f(t_*)$, without the readings.

        A draw of the inducing states $\mathbf{u}$ comes from the Markov chain
        $q(\mathbf{u})$, and the path between them from the prior by
        Matheron's rule,

        $$
        f(t_*) = \tilde f(t_*) + \mathbf{W}_* (\mathbf{u} - \tilde{\mathbf{u}}),
        $$

        with $(\tilde f, \tilde{\mathbf{u}})$ a joint draw of the prior and
        $\mathbf{W}_*$ the weights of `InducingStatesPrior.project`. Test
        times between the same two states therefore vary together as they
        should, and the per-time moments converge to `predict`'s. Cost is
        $O((M + N_*) d^3)$, then $O((M + N_*) d^2)$ per draw.

        Args:
            key: PRNG key.
            t_star: Test times of shape ``(N_star,)``, in any order.
            n_paths: Number of joint draws $S$.

        Returns:
            The paths, shaped ``(S, N_star)``, mean function included.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> from pyrox.likelihoods import GaussianLikelihood
            >>> from pyrox_ssm import InducingStatesPrior, MaternSDE
            >>> times = jnp.linspace(0.0, 10.0, 100)
            >>> prior = InducingStatesPrior(
            ...     MaternSDE(1.0, 2.0, order=1), jnp.linspace(0.0, 10.0, 21)
            ... )
            >>> cond = prior.condition(GaussianLikelihood(0.1), times, jnp.sin(times))
            >>> cond.sample(jr.key(0), jnp.array([3.3, 3.4, 11.0]), n_paths=8).shape
            (8, 3)
        """
        prior = self.prior
        t_star = jnp.asarray(t_star, dtype=prior.Z.dtype)
        chain_key, prior_key = jr.split(key)
        u = self._sample_states(chain_key, n_paths)

        # A joint draw of the prior's states at Z and at the test times
        merged = jnp.concatenate([prior.Z, t_star])
        order = jnp.argsort(merged, stable=True)
        rows = jnp.argsort(order, stable=True)
        projection = prior.project(t_star)
        chain = eqx.tree_at(
            lambda p: p.times, MarkovGPPrior(prior.sde_kernel, prior.Z), merged[order]
        ).as_lgssm(jnp.ones((), dtype=prior.Z.dtype))
        states, _ = chain.sample(prior_key, n_paths)
        states = states[:, rows]
        u_prior, z_prior = (
            states[:, : prior.num_inducing],
            states[:, prior.num_inducing :],
        )

        # f̃ + wₙᵀ (u − ũ) on the two neighbouring states
        gap = u - u_prior
        pairs = jnp.concatenate([gap[:, :-1], gap[:, 1:]], axis=-1)
        moved = einx.dot(
            "n i, s n i -> s n", projection.weights, pairs[:, projection.index]
        )
        H = prior.sde_kernel.sde_params().H[0]
        f = einx.dot("s n d, d -> s n", z_prior, H)
        return f + moved + prior.mean(t_star)

    def _sample_states(self, key: PRNGKeyArray, n_paths: int) -> Float[Array, "S M d"]:
        r"""Draws of the inducing states from the Markov chain $q(\mathbf{u})$.

        `pyrox_gauss.MarkovGaussian` is the same chain, but its Cholesky factors
        fail where round-off leaves a conditional covariance singular, as between
        close inducing times; the clipped symmetric root does not.
        """
        before, after = self.state_covs[:-1], self.state_covs[1:]
        # Gₘ = Cov(uₘ₊₁, uₘ) Sₘ⁻¹
        gain = jax.vmap(
            lambda S, C: gaussx_linalg.solve_columns(_psd_operator(S), C.T).T
        )(before, self.state_cross_covs)
        # Sₘ₊₁ − Gₘ Cov(uₘ, uₘ₊₁)
        spread = after - einx.dot("m i k, m j k -> m i j", gain, self.state_cross_covs)
        roots = jax.vmap(_psd_root)(
            jnp.concatenate(
                [self.state_covs[:1], jax.vmap(gaussx_linalg.symmetrize)(spread)]
            )
        )
        shape = (n_paths, *self.state_means.shape)
        noise = einx.dot(
            "m i j, s m j -> s m i",
            roots,
            jr.normal(key, shape, dtype=self.state_means.dtype),
        )
        # uₘ₊₁ − mₘ₊₁ = Gₘ (uₘ − mₘ) + εₘ₊₁, from u₁ − m₁ = ε₁
        gain = jnp.concatenate([jnp.zeros_like(self.state_covs[:1]), gain])
        start = jnp.zeros_like(self.state_means[0])
        centred = jax.vmap(lambda eps: gaussx_infer.affine_recursion(gain, eps, start))(
            noise
        )
        return self.state_means + centred


def inducing_states_factor(
    name: str,
    prior: InducingStatesPrior,
    likelihood: Likelihood,
    times: Float[Array, " N"],
    y: Float[Array, " N"],
    *,
    mask: Bool[Array, " N"] | None = None,
    integrator: AbstractIntegrator | None = None,
    max_iter: int = 50,
    tol: float = 1e-6,
    damping: float = 1.0,
    max_step: float | None = 1.0,
) -> None:
    r"""Register the bound of `InducingStatesPrior.condition` as a NumPyro factor.

    The factor is a lower bound on $\log p(\mathbf{y} \mid \theta)$, not the
    evidence, so use it with SVI or a point estimate. MCMC over $\theta$ with it
    samples another posterior, which is close to the right one only where the
    bound is tight for every $\theta$ the chain visits.

    Args:
        name: The factor site name.
        prior: The `InducingStatesPrior`.
        likelihood: The observation model.
        times: Times of the readings, in any order.
        y: The readings; masked entries may be ``NaN``.
        mask: Optional boolean mask, ``True`` where a reading exists.
        integrator: Rule for the one-dimensional expectations.
        max_iter: Largest number of natural-gradient steps.
        tol: Tolerance on the summed sites.
        damping: Step size in (0, 1].
        max_step: Shortens the first steps, as in `InducingStatesPrior.condition`.

    Examples:
        >>> import jax.numpy as jnp
        >>> from numpyro import handlers
        >>> from pyrox.likelihoods import GaussianLikelihood
        >>> from pyrox_ssm import InducingStatesPrior, MaternSDE, inducing_states_factor
        >>> prior = InducingStatesPrior(MaternSDE(1.0, 0.5, order=1), jnp.arange(3.0))
        >>> times, y = jnp.linspace(0.0, 2.0, 6), jnp.ones(6)
        >>> with handlers.trace() as tr:
        ...     inducing_states_factor("y", prior, GaussianLikelihood(0.1), times, y)
    """
    cond = prior.condition(
        likelihood,
        times,
        y,
        mask=mask,
        integrator=integrator,
        max_iter=max_iter,
        tol=tol,
        damping=damping,
        max_step=max_step,
    )
    numpyro.factor(name, cond.bound)
