"""A GP surrogate fitted to the runs so far, for Bayesian optimisation.

`surrogate_fit` turns a kernel into the ``fit(X, y)`` that
``argminax.bayesopt.BayesOpt`` takes: it learns the kernel's hyperparameters
and the noise by maximising the log marginal likelihood, then conditions. The
result's ``predict(X) → (mean, variance)`` satisfies argminax's ``Surrogate``
protocol, which argminax states without importing pyrox.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpyro
import optimistix as optx
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float
from numpyro.distributions.transforms import biject_to
from pyrox._core import freeze

from pyrox_gp._models import ConditionedGP, GPPrior
from pyrox_gp._protocols import Kernel


__all__ = ["SurrogateGP", "surrogate_fit"]

# Starting noise variance for the standardised costs when it is learned.
_INIT_NOISE_VAR = 1e-2


class SurrogateGP(eqx.Module):
    """A conditioned GP on scaled inputs and standardised costs.

    The fit scales each input to the unit box of the runs, z = (x − x_lo) / Δx,
    and standardises the costs, ỹ = (y − ȳ) / s_y; `predict` undoes both. The
    conditioned GP holds the kernel frozen at the fitted hyperparameters (a
    plain kernellib kernel, no NumPyro sites), so the surrogate passes
    through ``jit`` and optimistix like any pytree.

    Attributes:
        gp: The `ConditionedGP` in the scaled coordinates.
        params: The fitted hyperparameters by NumPyro site name, in the scaled
            coordinates (a lengthscale is in units of Δx, a variance in s_y²).
        x_offset: x_lo, the lower corner of the runs, shape (D,).
        x_scale: Δx, the runs' range per input, shape (D,).
        y_offset: ȳ, the mean cost.
        y_scale: s_y, the costs' standard deviation.
    """

    gp: ConditionedGP
    params: dict[str, Array]
    x_offset: Float[Array, " D"]
    x_scale: Float[Array, " D"]
    y_offset: Float[Array, ""]
    y_scale: Float[Array, ""]

    @property
    def noise_var(self) -> Float[Array, ""]:
        """The fitted noise variance σ², in the costs' units."""
        return self.gp.noise_var * self.y_scale**2

    def predict(
        self, X: Float[Array, "M D"], *, include_noise: bool = False
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        """Return the predictive mean and variance of the cost at ``X``.

            μ(x) = ȳ + s_y μ̃(z),  σ²(x) = s_y² σ̃²(z),  z = (x − x_lo) / Δx

        Args:
            X: Inputs in the original units, shape (M, D).
            include_noise: Add the noise variance, for a new run's cost
                rather than the latent cost.

        Returns:
            The mean and variance, each of shape (M,).
        """
        Z = (X - self.x_offset) / self.x_scale
        mean, variance = self.gp.predict(Z, include_noise=include_noise)
        return self.y_offset + self.y_scale * mean, self.y_scale**2 * variance


def _param_sites(kernel: Kernel, Z: Array, y: Array) -> dict[str, Any]:
    """Return the kernel's NumPyro param sites, traced once on the data."""

    def log_marginal() -> Array:
        return GPPrior(kernel, Z).log_marginal(y, jnp.asarray(1.0, y.dtype))

    trace = numpyro.handlers.trace(numpyro.handlers.seed(log_marginal, 0)).get_trace()
    sampled = [name for name, site in trace.items() if site["type"] == "sample"]
    if sampled:
        msg = (
            "surrogate_fit fits point hyperparameters, so the kernel must have "
            f"no priors; it samples {sampled}"
        )
        raise ValueError(msg)
    return {name: site for name, site in trace.items() if site["type"] == "param"}


def _unconstrained_start(transform: Any, value: Any, dtype: Any) -> Array:
    """Return T⁻¹(value), or the origin where the value is on the boundary.

    A start on the support's boundary (a bias of 0 under ``nonnegative``) maps
    to ±∞, which BFGS cannot leave; the unconstrained origin maps inside every
    support.
    """
    u = transform.inv(jnp.asarray(value, dtype))
    return jnp.where(jnp.isfinite(u), u, jnp.zeros_like(u))


def surrogate_fit(
    kernel: Kernel,
    *,
    noise_var: float | None = None,
    num_restarts: int = 4,
    max_steps: int = 200,
) -> Callable[[Float[Array, "n D"], Float[Array, " n"]], SurrogateGP]:
    """Return ``fit(X, y)``, which learns a GP on the runs so far and conditions.

        ψ̂ = argmax_ψ log p(ỹ ∣ Z, ψ),  log p(ỹ ∣ Z, ψ) = log 𝒩(ỹ ∣ 0, K_ψ + σ² I)

    ψ is every hyperparameter the kernel registers (a variance, the
    lengthscales) and σ² unless it is given. The inputs are scaled to the unit
    box of the runs and the costs standardised before the fit, so the
    starting values make sense for any units; `SurrogateGP.predict` undoes
    both. With few runs the likelihood is multimodal, so the fit restarts
    from ``num_restarts`` lengthscales spread geometrically over [0.1, 1] of
    the box and keeps the best.

    Algorithm:
        1. Scale X to the unit box and standardise y.
        2. Trace the kernel once for its parameter sites and constraints.
        3. From each start, minimise −log p(ỹ ∣ Z, ψ) / n over the
           unconstrained ψ with optimistix's BFGS.
        4. Keep the best finite end and condition on it.

    Args:
        kernel: A pyrox-gp kernel with no priors and a kernellib counterpart,
            such as ``RBF()`` or ``Matern(nu=2.5, input_dim=D)`` for one
            lengthscale per input.
        noise_var: σ² for the standardised costs, or ``None`` to learn it.
        num_restarts: Starts of the fit.
        max_steps: BFGS steps per start.

    Returns:
        ``fit(X, y)``, which takes X of shape (n, D) and y of shape (n,) and
        returns a `SurrogateGP`.

    Raises:
        ValueError: If ``num_restarts`` or ``max_steps`` is below 1, or the
            kernel has no kernellib counterpart; ``fit`` raises if the kernel
            has priors.

    Examples:
        >>> import jax.numpy as jnp
        >>> import pyrox_gp as px
        >>> fit = px.surrogate_fit(px.RBF())
        >>> X = jnp.linspace(0.0, 2.0, 12)[:, None]
        >>> surrogate = fit(X, jnp.sin(3.0 * X[:, 0]))
        >>> mean, variance = surrogate.predict(jnp.array([[0.5], [1.5]]))
        >>> mean.shape, variance.shape
        ((2,), (2,))
        >>> bool(jnp.allclose(mean, jnp.sin(3.0 * jnp.array([0.5, 1.5])), atol=0.05))
        True
    """
    if num_restarts < 1:
        msg = f"'num_restarts' must be a positive integer, got {num_restarts}"
        raise ValueError(msg)
    if max_steps < 1:
        msg = f"'max_steps' must be a positive integer, got {max_steps}"
        raise ValueError(msg)
    if not callable(getattr(kernel, "frozen", None)):
        msg = (
            f"surrogate_fit needs a kernel with a kernellib counterpart "
            f"(frozen()); {type(kernel).__name__} has none"
        )
        raise ValueError(msg)

    def fit(X: Float[Array, "n D"], y: Float[Array, " n"]) -> SurrogateGP:
        X = jnp.asarray(X)
        y = jnp.asarray(y)
        dtype = jnp.result_type(X, y, jnp.float32)

        # The costs are standardised, so a fixed number has a meaning. The default
        # grows with the fitted variance and blurs a flat minimum; float32 needs it.
        jitter = 1e-6 if jnp.finfo(dtype).bits >= 64 else None

        # --- scale X to the unit box, standardise y ---
        x_offset = einx.min("[n] d", X)
        x_range = einx.max("[n] d", X) - x_offset
        x_scale = jnp.where(x_range > 0, x_range, 1.0)
        Z = (X - x_offset) / x_scale
        y_offset = jnp.mean(y)
        y_std = jnp.std(y)
        y_scale = jnp.where(y_std > 0, y_std, 1.0)
        y_tilde = (y - y_offset) / y_scale
        n_runs = y.shape[0]

        # --- the free parameters, unconstrained ---
        sites = _param_sites(kernel, Z, y_tilde)
        transforms = {
            name: biject_to(site["kwargs"]["constraint"])
            for name, site in sites.items()
        }
        free = {
            name: _unconstrained_start(transforms[name], site["value"], dtype)
            for name, site in sites.items()
        }
        if noise_var is None:
            free["__noise_var"] = jnp.log(jnp.asarray(_INIT_NOISE_VAR, dtype))
        _, unravel = ravel_pytree(free)

        def constrained(u: Array) -> tuple[dict[str, Array], Array]:
            values = unravel(u)
            params = {name: transforms[name](values[name]) for name in transforms}
            if noise_var is None:
                return params, jnp.exp(values["__noise_var"])
            return params, jnp.asarray(noise_var, dtype)

        def negative_log_marginal(u: Array, args: None) -> Array:
            del args
            params, noise = constrained(u)
            with numpyro.handlers.substitute(data=params):
                log_marginal = GPPrior(kernel, Z, jitter=jitter).log_marginal(
                    y_tilde, noise
                )
            return -log_marginal / n_runs

        # --- restart from lengthscales spread over the box ---
        lengthscales = jnp.geomspace(0.1, 1.0, num_restarts, dtype=dtype)

        def start(lengthscale: Array) -> Array:
            values = dict(free)
            for name in transforms:
                if name.endswith("lengthscale"):
                    shape = jnp.shape(values[name])
                    values[name] = transforms[name].inv(jnp.full(shape, lengthscale))
            return ravel_pytree(values)[0]

        starts = jax.vmap(start)(lengthscales)
        solver = optx.BFGS(rtol=1e-6, atol=1e-6)

        def minimise(u0: Array) -> Array:
            solution = optx.minimise(
                negative_log_marginal, solver, u0, max_steps=max_steps, throw=False
            )
            return solution.value

        ends = jax.vmap(minimise)(starts)
        losses = jax.vmap(negative_log_marginal, in_axes=(0, None))(ends, None)
        losses = jnp.where(jnp.isfinite(losses), losses, jnp.inf)
        best = ends[jnp.argmin(losses)]

        # --- condition at the best hyperparameters ---
        params, noise = constrained(best)
        with numpyro.handlers.substitute(data=params):
            fitted_kernel = freeze(kernel)
        gp = GPPrior(fitted_kernel, Z, jitter=jitter).condition(y_tilde, noise)
        return SurrogateGP(
            gp=gp,
            params=params,
            x_offset=x_offset,
            x_scale=x_scale,
            y_offset=y_offset,
            y_scale=y_scale,
        )

    return fit
