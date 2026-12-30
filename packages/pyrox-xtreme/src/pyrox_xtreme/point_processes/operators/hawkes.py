"""Equinox operators for self-exciting (Hawkes) temporal point processes.

Two concrete operators:

* :class:`ExponentialHawkes` — closed-form kernel
  :math:`\\phi(\\tau) = \\alpha e^{-\\beta \\tau}`, intensity and exact
  compensator on integrix's ``VolterraOperator`` (Ozaki's 1979 recursion
  as a one-state scan), adaptive thinning
  sampler with envelope :math:`\\mu + \\alpha N(t)`.
* :class:`GeneralHawkesProcess` — kernel supplied as an
  ``eqx.Module`` exposing ``.kernel(dt)`` and ``.kernel_integral(a, b)``
  (both optional — if ``kernel_integral`` is missing the operator
  falls back to trapezoid quadrature over the compensator).

Both follow the same "closed form when available, quadrature
otherwise" pattern used by :class:`InhomogeneousPoissonProcess` in
:mod:`~pyrox_xtreme.point_processes.operators.temporal`. Parameters live as
PyTree leaves, not static fields, so gradients flow through
``eqx.filter_grad`` and NumPyro NUTS alike.

In both the background is a constant rate, or an
:class:`InhomogeneousPoissonProcess` for one that follows a season or a
covariate, λ*(t) = μ(t) + ∑_{tᵢ < t} φ(t − tᵢ).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax.numpy as jnp
from jax.typing import ArrayLike
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_xtreme.point_processes._history import EventHistory
from pyrox_xtreme.point_processes._integration import integrate_log_intensity
from pyrox_xtreme.point_processes.operators._base import GoodnessOfFitMixin
from pyrox_xtreme.point_processes.operators.temporal import (
    InhomogeneousPoissonProcess,
    PiecewiseConstantLogIntensity,
)
from pyrox_xtreme.point_processes.primitives.hawkes import (
    exp_hawkes_cumulative_intensity,
    exp_hawkes_intensity,
    exp_hawkes_log_prob,
    exp_hawkes_sample,
    general_hawkes_cumulative_intensity,
    general_hawkes_intensity,
    general_hawkes_log_prob,
    general_hawkes_sample,
)


class _BackgroundMixin:
    """The background ``mu`` of a Hawkes operator, constant or moving.

    A moving one is an `InhomogeneousPoissonProcess`: its log-intensity, its
    quadrature nodes and its ``lambda_max`` are used. Its own window and an
    ``integrated_intensity`` pinned for that window are not.
    """

    mu: Any
    observation_window: Any

    def _mu_at(self, t: Float[Array, ...]) -> Float[Array, ...]:
        """μ(t); the constant itself, not broadcast, for a constant one."""
        if isinstance(self.mu, InhomogeneousPoissonProcess):
            return self.mu.intensity(jnp.asarray(t))
        return self.mu

    def _mu_at_events(
        self, event_times: Float[Array, ...], mask: Bool[Array, ...]
    ) -> Float[Array, ...]:
        """μ at the events. A padded slot may hold any time, and μ is not read there."""
        if isinstance(self.mu, InhomogeneousPoissonProcess):
            inside = 0.5 * self.observation_window[..., None]
            return self._mu_at(jnp.where(mask, event_times, inside))
        return self.mu

    def _mu_integral(self, t: Float[Array, ...]) -> Float[Array, ...]:
        """∫₀ᵗ μ(s) ds."""
        t = jnp.asarray(t)
        if not isinstance(self.mu, InhomogeneousPoissonProcess):
            return self.mu * t
        background, rate = self.mu, self.mu.log_intensity_fn
        if isinstance(rate, PiecewiseConstantLogIntensity):
            # Its value goes on past the outer edges, but its integral stops there
            edges = rate.bin_edges.astype(rate.log_rates.dtype)
            edges = edges.at[0].set(-jnp.inf).at[-1].set(jnp.inf)
            background = InhomogeneousPoissonProcess(
                PiecewiseConstantLogIntensity(edges, log_rates=rate.log_rates), t
            )
        return background.cumulative_intensity(t)

    def _moving_integral(self) -> Float[Array, ...] | None:
        """∫₀ᵀ μ(s) ds of a moving background, `None` for a constant one."""
        if isinstance(self.mu, InhomogeneousPoissonProcess):
            return self._mu_integral(self.observation_window)
        return None

    def _mu_for_sampler(self) -> Float[Array, ...] | Callable[[Array], Array]:
        if isinstance(self.mu, InhomogeneousPoissonProcess):
            return self.mu.intensity
        return self.mu

    def _mu_max(self) -> Float[Array, ...]:
        """A bound of μ over the window, for the sampler."""
        if isinstance(self.mu, InhomogeneousPoissonProcess):
            return self.mu.effective_lambda_max()
        return self.mu


def _as_background(
    mu: ArrayLike | InhomogeneousPoissonProcess,
) -> Float[Array, ...] | InhomogeneousPoissonProcess:
    return mu if isinstance(mu, InhomogeneousPoissonProcess) else jnp.asarray(mu)


class ExponentialKernel(eqx.Module):
    r"""Exponential excitation kernel :math:`\phi(\tau) = \alpha e^{-\beta \tau}`.

    Useful as a ``GeneralHawkesProcess`` kernel when you want to share
    the general-kernel plumbing (e.g. with a learnable multi-peak
    super-kernel made by summing modules) but still get the exact
    integral for the exponential component.
    """

    alpha: Float[Array, ...]
    beta: Float[Array, ...]

    def kernel(self, dt: Array) -> Array:
        return self.alpha * jnp.exp(-self.beta * jnp.clip(dt, 0.0, jnp.inf))

    def kernel_integral(self, a: Array, b: Array) -> Array:
        a_c = jnp.clip(a, 0.0, jnp.inf)
        b_c = jnp.clip(b, 0.0, jnp.inf)
        return (self.alpha / self.beta) * (
            jnp.exp(-self.beta * a_c) - jnp.exp(-self.beta * b_c)
        )

    def max_kernel(self) -> Array:
        return jnp.asarray(self.alpha)


class ExponentialHawkes(_BackgroundMixin, GoodnessOfFitMixin, eqx.Module):
    r"""Hawkes process with exponential excitation on ``[0, T]``.

    Args:
        mu: Baseline rate ``μ > 0``, or an `InhomogeneousPoissonProcess` whose
            intensity is a background μ(t) that moves. Its own observation window
            and a pinned ``integrated_intensity`` are not used, and only
            :meth:`sample` needs its ``lambda_max``. The outer bins of a
            piecewise-constant one go on to the ends of ``[0, T]``.
        alpha: Excitation amplitude ``α >= 0``.
        beta: Excitation decay ``β > 0``.
        observation_window: Window length ``T > 0``.

    Notes:
        The process is **sub-critical** (stationary) iff
        :math:`\alpha / \beta < 1`; the sampler and log-likelihood are
        well-defined regardless, but super-critical branching ratios
        make the adaptive thinning envelope blow up and the sampler
        will often truncate at ``max_events``.

    Examples:
        A background that follows a daily covariate, a rate for each day:

        >>> import jax.numpy as jnp
        >>> from pyrox_xtreme.point_processes.operators import (
        ...     ExponentialHawkes,
        ...     InhomogeneousPoissonProcess,
        ... )
        >>> covariate = jnp.array([0.0, 1.0, 0.0, 2.0])
        >>> background = InhomogeneousPoissonProcess.from_piecewise_constant(
        ...     jnp.arange(5.0), jnp.exp(-1.0 + 0.5 * covariate)
        ... )
        >>> process = ExponentialHawkes(background, 0.4, 1.0, 4.0)
        >>> times, mask = jnp.array([1.2, 1.9, 3.5]), jnp.ones(3, bool)
        >>> process.log_prob(times, mask).shape
        ()
    """

    mu: Float[Array, ...] | InhomogeneousPoissonProcess
    alpha: Float[Array, ...]
    beta: Float[Array, ...]
    observation_window: Float[Array, ...]

    def __init__(
        self,
        mu: ArrayLike | InhomogeneousPoissonProcess,
        alpha: ArrayLike,
        beta: ArrayLike,
        observation_window: ArrayLike,
    ) -> None:
        self.mu = _as_background(mu)
        self.alpha = jnp.asarray(alpha)
        self.beta = jnp.asarray(beta)
        self.observation_window = jnp.asarray(observation_window)

    # ------------------------------------------------------------
    # Core distribution API
    # ------------------------------------------------------------

    def log_prob(
        self,
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        """Log-likelihood by one `VolterraOperator` scan (Ozaki's O(n) recursion)."""
        return exp_hawkes_log_prob(
            event_times,
            mask,
            self.observation_window,
            self._mu_at_events(event_times, mask),
            self.alpha,
            self.beta,
            mu_integral=self._moving_integral(),
        )

    def sample(
        self,
        key: PRNGKeyArray,
        max_events: int,
        max_candidates: int | None = None,
    ) -> tuple[Float[Array, ...], Bool[Array, ...], Int[Array, ...]]:
        """Adaptive thinning sample; envelope ``μ + α N(t)``.

        For a background that moves, μ is its bound over the whole window, so one
        with a high, short peak has many proposals refused. ``max_candidates``
        (``4 * max_events`` by default) has to be well above that bound times
        ``T``, or the draw stops before ``T``.
        """
        return exp_hawkes_sample(
            key,
            self.observation_window,
            self._mu_for_sampler(),
            self.alpha,
            self.beta,
            max_events,
            max_candidates=max_candidates,
            mu_max=self._mu_max(),
        )

    # ------------------------------------------------------------
    # Intensity, hazard, survival
    # ------------------------------------------------------------

    def intensity(
        self,
        t: Float[Array, ...],
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        """Conditional intensity ``λ*(t | H)``."""
        return exp_hawkes_intensity(
            t, event_times, mask, self._mu_at(t), self.alpha, self.beta
        )

    def cumulative_intensity(
        self,
        t: Float[Array, ...],
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        """Compensator ``Λ(t | H)``."""
        return self._mu_integral(t) + exp_hawkes_cumulative_intensity(
            t, event_times, mask, jnp.zeros(()), self.alpha, self.beta
        )

    def hazard(
        self,
        t: Float[Array, ...],
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        """Hazard equals intensity for a simple point process."""
        return self.intensity(t, event_times, mask)

    # ------------------------------------------------------------
    # Live-value accessors (parallels IPP pattern)
    # ------------------------------------------------------------

    def effective_lambda_max(self, history: EventHistory) -> Float[Array, ...]:
        """Thinning envelope ``μ + α N(t)`` read from live parameters."""
        bound = self._mu_max()
        n = jnp.sum(history.mask).astype(bound.dtype)
        return bound + self.alpha * n

    def effective_integrated_intensity(
        self,
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        """Compensator ``Λ(T | H)`` evaluated at the window edge."""
        return self.cumulative_intensity(self.observation_window, event_times, mask)

    # ------------------------------------------------------------
    # Diagnostics — residuals/goodness_of_fit/compensator_curve come
    # from GoodnessOfFitMixin via this hook.
    # ------------------------------------------------------------

    def _compensator_fn(
        self,
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Callable[[Array], Array]:
        def cum_fn(ts: Array) -> Array:
            return self.cumulative_intensity(ts, event_times, mask)

        return cum_fn


class GeneralHawkesProcess(_BackgroundMixin, GoodnessOfFitMixin, eqx.Module):
    r"""Hawkes process with a user-supplied kernel module.

    Args:
        mu: Baseline rate ``μ > 0``, or an `InhomogeneousPoissonProcess` whose
            intensity is a background μ(t) that moves. Its own observation window
            and a pinned ``integrated_intensity`` are not used, and only
            :meth:`sample` needs its ``lambda_max``. The outer bins of a
            piecewise-constant one go on to the ends of ``[0, T]``.
        kernel: ``eqx.Module`` exposing ``.kernel(dt) -> Array``. When
            it also exposes ``.kernel_integral(a, b) -> Array`` the
            compensator uses the closed form (exact, differentiable);
            otherwise the operator falls back to trapezoid quadrature
            with ``n_integration_points`` nodes.
        observation_window: Window length.
        n_integration_points: Quadrature grid size for the fallback
            compensator and for diagnostics.
        max_kernel_value: Optional static upper bound on
            :math:`\phi(\tau)` over ``τ >= 0``. When ``None`` the
            operator tries ``kernel.max_kernel()`` and raises if
            absent. Used only by :meth:`sample` to build the thinning
            envelope ``μ + kernel_max · N(t)``.
    """

    mu: Float[Array, ...] | InhomogeneousPoissonProcess
    kernel: eqx.Module
    observation_window: Float[Array, ...]
    n_integration_points: int = eqx.field(static=True, default=100)
    max_kernel_value: Float[Array, ...] | None = None

    def __init__(
        self,
        mu: ArrayLike | InhomogeneousPoissonProcess,
        kernel: eqx.Module,
        observation_window: ArrayLike,
        n_integration_points: int = 100,
        max_kernel_value: ArrayLike | None = None,
    ) -> None:
        self.mu = _as_background(mu)
        self.kernel = kernel
        self.observation_window = jnp.asarray(observation_window)
        self.n_integration_points = n_integration_points
        self.max_kernel_value = (
            None if max_kernel_value is None else jnp.asarray(max_kernel_value)
        )

    # ------------------------------------------------------------
    # Live accessors
    # ------------------------------------------------------------

    def _kernel_integral_fn(self) -> Callable[[Array, Array], Array]:
        integral = getattr(self.kernel, "kernel_integral", None)
        if integral is not None:
            return integral

        def _quadrature_integral(a: Array, b: Array) -> Array:
            # Build an ``integrate_log_intensity``-compatible log-kernel.
            def log_kernel(tau: Array) -> Array:
                return jnp.log(jnp.clip(self.kernel.kernel(tau), 1e-30, jnp.inf))

            return integrate_log_intensity(
                log_kernel, a, b, n_points=self.n_integration_points
            )

        return _quadrature_integral

    def effective_lambda_max(self, history: EventHistory) -> Float[Array, ...]:
        if self.max_kernel_value is not None:
            max_kernel = self.max_kernel_value
        else:
            fn = getattr(self.kernel, "max_kernel", None)
            if fn is None:
                raise ValueError(
                    "GeneralHawkesProcess.sample requires either "
                    "max_kernel_value on the operator or a "
                    "`.max_kernel()` method on the kernel module."
                )
            max_kernel = fn()
        bound = self._mu_max()
        n = jnp.sum(history.mask).astype(bound.dtype)
        return bound + max_kernel * n

    # ------------------------------------------------------------
    # Core distribution API
    # ------------------------------------------------------------

    def log_prob(
        self,
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        return general_hawkes_log_prob(
            event_times,
            mask,
            self.observation_window,
            self._mu_at_events(event_times, mask),
            self.kernel.kernel,
            self._kernel_integral_fn(),
            mu_integral=self._moving_integral(),
        )

    def sample(
        self,
        key: PRNGKeyArray,
        max_events: int,
        max_candidates: int | None = None,
    ) -> tuple[Float[Array, ...], Bool[Array, ...], Int[Array, ...]]:
        # Capture the live bound to keep the sampler safe after updates.
        def lambda_max_fn(history: EventHistory) -> Array:
            return self.effective_lambda_max(history)

        return general_hawkes_sample(
            key=key,
            T=self.observation_window,
            mu=self._mu_for_sampler(),
            kernel_fn=self.kernel.kernel,
            kernel_max_fn=lambda_max_fn,
            max_events=max_events,
            max_candidates=max_candidates,
        )

    # ------------------------------------------------------------
    # Intensity, hazard, survival
    # ------------------------------------------------------------

    def intensity(
        self,
        t: Float[Array, ...],
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        return general_hawkes_intensity(
            t, event_times, mask, self._mu_at(t), self.kernel.kernel
        )

    def cumulative_intensity(
        self,
        t: Float[Array, ...],
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        return self._mu_integral(t) + general_hawkes_cumulative_intensity(
            t, event_times, mask, jnp.zeros(()), self._kernel_integral_fn()
        )

    def effective_integrated_intensity(
        self,
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Float[Array, ...]:
        return self.cumulative_intensity(self.observation_window, event_times, mask)

    # ------------------------------------------------------------
    # Diagnostics — residuals/goodness_of_fit/compensator_curve come
    # from GoodnessOfFitMixin via this hook.
    # ------------------------------------------------------------

    def _compensator_fn(
        self,
        event_times: Float[Array, ...],
        mask: Bool[Array, ...],
    ) -> Callable[[Array], Array]:
        def cum_fn(ts: Array) -> Array:
            return self.cumulative_intensity(ts, event_times, mask)

        return cum_fn
