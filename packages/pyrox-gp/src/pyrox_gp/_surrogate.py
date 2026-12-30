"""A GP surrogate fitted to the runs so far, for Bayesian optimisation.

`surrogate_fit` turns a kernel into the ``fit(X, y)`` that
``argminax.bayesopt.BayesOpt`` takes: it learns the kernel's hyperparameters
and the noise by maximising the log marginal likelihood, then conditions. The
result's ``predict(X) → (mean, variance)`` satisfies argminax's ``Surrogate``
protocol, which argminax states without importing pyrox.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpyro
import numpyro.distributions as dist
import optimistix as optx
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Float
from numpyro import handlers
from numpyro.distributions.transforms import biject_to
from pyrox._core import Parameterized, freeze

from pyrox_gp._models import ConditionedGP, GPPrior
from pyrox_gp._protocols import Kernel


__all__ = ["SurrogateGP", "dimension_scaled_lengthscale_prior", "surrogate_fit"]

# Up to here the starts of the lengthscales don't grow with the number of inputs.
_FEW_INPUTS = 3
# The site of the noise variance, next to those of the kernel.
_NOISE_SITE = "__noise_var"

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


def dimension_scaled_lengthscale_prior(num_dims: int) -> dist.Distribution:
    r"""A prior on the lengthscales of a kernel with many inputs.

    $$
    \ell_d \sim \mathrm{LogNormal}(\sqrt{2} + \tfrac{1}{2} \log D, \sqrt{3}),
      \qquad d = 1, \dots, D
    $$

    in units of the box of the inputs (Hvarfner, Hellsten & Nardi, 2024). The
    distance between two points in a box grows like $\sqrt{D}$, and so does this
    prior: its mode is 0.20 for one input, 0.50 for 6 and 2.05 for 100.

    It is meant for the parameters of a simulator, from about 5 on. For a map in
    space and time it says little, as its median for $D = 3$ is 7 boxes wide. There
    you know more: put a prior in kilometres and days instead.

    Much of its gain in the paper comes from longer starting lengthscales
    (Papenmeier, Poloczek & Nardi, 2025), which `surrogate_fit` has without a
    prior too. In a test of ours, with 3 active inputs out of 20 and 60 runs, the
    held-out error was 0.17 with this prior and 0.15 without, so compare both.

    Args:
        num_dims: The number of inputs $D$.

    Returns:
        A distribution over ``(D,)`` lengthscales, for a kernel with
        ``input_dim=D``.

    Examples:
        >>> import pyrox_gp as px
        >>> kernel = px.Matern(nu=2.5, input_dim=20)
        >>> kernel.set_prior("lengthscale", px.dimension_scaled_lengthscale_prior(20))
        >>> fit = px.surrogate_fit(kernel)
    """
    if num_dims < 1:
        raise ValueError(f"'num_dims' must be a positive integer, got {num_dims}")
    location = math.sqrt(2.0) + 0.5 * math.log(num_dims)
    return dist.LogNormal(location, math.sqrt(3.0)).expand([num_dims]).to_event(1)


def _mode(prior: dist.Distribution, transform: Any, dtype: Any) -> Array:
    """The mode of a prior, or a typical value where it lies on the boundary."""
    draws = jnp.asarray(prior.sample(jr.key(0), (101,)), dtype)
    middle = transform.inv(jnp.median(draws, axis=0))
    solution = optx.minimise(
        lambda u, _: -jnp.sum(prior.log_prob(transform(u))),
        optx.BFGS(rtol=1e-4, atol=1e-4),
        middle,
        max_steps=64,
        throw=False,
    )
    # e.g. a half-normal, whose mode of zero is at minus infinity here
    inside = jnp.isfinite(solution.value) & (jnp.abs(solution.value - middle) < 8.0)
    return transform(jnp.where(inside, solution.value, middle))


def _unconstrained_start(transform: Any, value: Any, dtype: Any) -> Array:
    """Return T⁻¹(value), or the origin where the value is on the boundary.

    A start on the support's boundary (a bias of 0 under ``nonnegative``) maps
    to ±∞, which BFGS cannot leave; the unconstrained origin maps inside every
    support.
    """
    u = transform.inv(jnp.asarray(value, dtype))
    return jnp.where(jnp.isfinite(u), u, jnp.zeros_like(u))


def _registered_starts(kernel: Kernel) -> dict[str, Any]:
    """The start each parameter was registered with, also where a prior hides it."""
    modules = jax.tree.leaves(kernel, is_leaf=lambda m: isinstance(m, Parameterized))
    return {
        module._pyrox_fullname(name): entry.init_value
        for module in modules
        if isinstance(module, Parameterized)
        for name, entry in module._state().params.items()
    }


def surrogate_fit(
    kernel: Kernel,
    *,
    noise_var: float | dist.Distribution | None = None,
    num_restarts: int = 4,
    max_steps: int = 200,
) -> Callable[[Float[Array, "n D"], Float[Array, " n"]], SurrogateGP]:
    """Return ``fit(X, y)``, which learns a GP on the runs so far and conditions.

        ψ̂ = argmax_ψ log p(ỹ ∣ Z, ψ) + log p(ψ)
        log p(ỹ ∣ Z, ψ) = log 𝒩(ỹ ∣ 0, K_ψ + σ² I)

    ψ is every hyperparameter the kernel registers (a variance, the
    lengthscales) and σ² unless it is given. The inputs are scaled to the unit
    box of the runs and the costs standardised before the fit, so the
    starting values make sense for any units; `SurrogateGP.predict` undoes
    both. With few runs the likelihood is multimodal, so the fit restarts
    from ``num_restarts`` lengthscales and keeps the best. They are spread
    geometrically over [0.1, 1] of the box, over [0.1, 1] √D for D > 3 inputs,
    and over a factor of 10 around its mode for a lengthscale with a prior. Any
    other parameter with a prior starts in turn from the kernel's own start and
    from the mode of the prior.

    Starts that come from the data, such as `SpectralMixture.from_data`, must be in
    the scaled coordinates too: make them from inputs scaled to the unit box.

    With 10 runs and 6 lengthscales, maximum likelihood often picks an extreme.
    Then give the kernel priors, with `set_prior`: p(ψ) is their density, in the
    scaled coordinates (a lengthscale in boxes, a variance in s_y²), and those
    without a prior are fitted freely. The density is that of ψ itself and not of
    its unconstrained transform, so the result doesn't depend on the transform.
    ``numpyro``'s ``AutoDelta`` takes the same maximum; one in unconstrained
    space, such as that of a Laplace approximation, is another point.

    A simulator sometimes crashes. A run whose cost is NaN or infinite is left out
    of the fit, so the surrogate is the one without that run. It also learns
    nothing about why the run failed, so a search may propose the same place
    again. If a whole region fails, give the search a constraint, or put a large
    finite cost there.

    Algorithm:
        1. Scale X to the unit box and standardise y, over the runs with a cost.
        2. Trace the kernel once for its sites and constraints.
        3. From each start, minimise −(log p(ỹ ∣ Z, ψ) + log p(ψ)) / n over
           the unconstrained ψ with optimistix's BFGS.
        4. Keep the best finite end and condition on it.

    Args:
        kernel: A pyrox-gp kernel with a kernellib counterpart, with or without
            priors, such as ``RBF()`` or ``Matern(nu=2.5, input_dim=D)`` for one
            lengthscale per input.
        noise_var: σ² for the standardised costs, a prior on it, or ``None`` to
            learn it freely.
        num_restarts: Starts of the fit.
        max_steps: BFGS steps per start.

    Returns:
        ``fit(X, y)``, which takes X of shape (n, D) and y of shape (n,) and
        returns a `SurrogateGP`.

    Raises:
        ValueError: If ``num_restarts`` or ``max_steps`` is below 1, or the
            kernel has no kernellib counterpart. In ``fit``, if a parameter is a
            ``Delta``: a value that is known needs no prior.
        RuntimeError: In ``fit``, if no cost is finite; also under ``jit``.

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
        # a run without a finite cost counts for nothing, and keeps its row
        ran = jnp.isfinite(y)
        y = eqx.error_if(
            y, ~jnp.any(ran), "surrogate_fit needs at least one run with a finite cost"
        )
        weights = ran.astype(dtype)
        n_runs = jnp.maximum(jnp.sum(weights), 1.0)
        x_offset = einx.min("[n] d", jnp.where(ran[:, None], X, jnp.inf))
        x_range = einx.max("[n] d", jnp.where(ran[:, None], X, -jnp.inf)) - x_offset
        x_scale = jnp.where(x_range > 0, x_range, 1.0)
        Z = (X - x_offset) / x_scale
        y = jnp.where(ran, y, 0.0)
        y_offset = jnp.sum(y) / n_runs
        y_std = jnp.sqrt(jnp.sum(weights * (y - y_offset) ** 2) / n_runs)
        y_scale = jnp.where(y_std > 0, y_std, 1.0)
        y_tilde = (y - y_offset) / y_scale

        def log_marginal() -> Array:
            if noise_var is None:
                noise = numpyro.param(
                    _NOISE_SITE,
                    jnp.asarray(_INIT_NOISE_VAR, dtype),
                    constraint=dist.constraints.positive,
                )
            elif isinstance(noise_var, dist.Distribution):
                noise = numpyro.sample(_NOISE_SITE, noise_var)
            else:
                noise = jnp.asarray(noise_var, dtype)
            prior = GPPrior(kernel, Z, jitter=jitter)
            return prior.log_marginal(y_tilde, jnp.asarray(noise), mask=ran)

        # --- the free parameters, unconstrained ---
        trace = handlers.trace(handlers.seed(log_marginal, 0)).get_trace()
        sites = {k: v for k, v in trace.items() if v["type"] in ("param", "sample")}
        priors = {k: v["fn"] for k, v in sites.items() if v["type"] == "sample"}
        fixed = [k for k, prior in priors.items() if isinstance(prior, dist.Delta)]
        if fixed:
            msg = (
                f"surrogate_fit can't search a Delta: {fixed}. Fix the value in a "
                "kernellib kernel, or give the parameter a narrow prior; a kernel "
                "in guide mode needs set_mode('model')"
            )
            raise ValueError(msg)
        transforms = {
            name: biject_to(
                priors[name].support
                if name in priors
                else site["kwargs"].get("constraint", dist.constraints.real)
            )
            for name, site in sites.items()
        }
        # known before any data: under `jit` XLA would fold it, which takes minutes
        with jax.ensure_compile_time_eval():
            modes = {
                k: _mode(prior, transforms[k], dtype) for k, prior in priors.items()
            }
        initial = {name: modes.get(name, site["value"]) for name, site in sites.items()}
        free = {
            name: _unconstrained_start(transforms[name], value, dtype)
            for name, value in initial.items()
        }
        _, unravel = ravel_pytree(free)

        def constrained(u: Array) -> dict[str, Array]:
            return {name: transforms[name](v) for name, v in unravel(u).items()}

        def objective(u: Array, args: None) -> Array:
            del args
            bound = handlers.substitute(log_marginal, data=constrained(u))
            with handlers.trace() as seen:
                value = bound()
            for name in priors:
                value += jnp.sum(seen[name]["fn"].log_prob(seen[name]["value"]))
            return -value / n_runs

        # --- restart from lengthscales spread over the box ---
        num_dims = X.shape[1]
        width = math.sqrt(num_dims) if num_dims > _FEW_INPUTS else 1.0
        fractions = jnp.geomspace(0.1, 1.0, num_restarts, dtype=dtype)

        # the mode alone can be a saddle, such as weights of zero
        registered = {
            name: _unconstrained_start(transforms[name], value, dtype)
            for name, value in _registered_starts(kernel).items()
            if name in priors
        }

        def start(fraction: Array, from_kernel: Array) -> Array:
            values = dict(free)
            for name, value in registered.items():
                values[name] = jnp.where(from_kernel, value, free[name])
            for name in transforms:
                if name.endswith("lengthscale"):
                    around = initial[name] * math.sqrt(10) if name in priors else width
                    lengthscale = jnp.broadcast_to(
                        around * fraction, jnp.shape(initial[name])
                    )
                    values[name] = _unconstrained_start(
                        transforms[name], lengthscale, dtype
                    )
            return ravel_pytree(values)[0]

        starts = jax.vmap(start)(fractions, jnp.arange(num_restarts) % 2 == 0)
        solver = optx.BFGS(rtol=1e-6, atol=1e-6)

        def minimise(u0: Array) -> Array:
            solution = optx.minimise(
                objective, solver, u0, max_steps=max_steps, throw=False
            )
            return solution.value

        ends = jax.vmap(minimise)(starts)
        losses = jax.vmap(objective, in_axes=(0, None))(ends, None)
        losses = jnp.where(jnp.isfinite(losses), losses, jnp.inf)
        best = ends[jnp.argmin(losses)]

        # --- condition at the best hyperparameters ---
        params = constrained(best)
        noise = jnp.asarray(params.pop(_NOISE_SITE, noise_var), dtype)
        with handlers.substitute(data=params):
            fitted_kernel = freeze(kernel)
        gp = GPPrior(fitted_kernel, Z, jitter=jitter).condition(
            y_tilde, noise, mask=ran
        )
        return SurrogateGP(
            gp=gp,
            params=params,
            x_offset=x_offset,
            x_scale=x_scale,
            y_offset=y_offset,
            y_scale=y_scale,
        )

    return fit
