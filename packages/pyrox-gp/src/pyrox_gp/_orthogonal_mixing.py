r"""Many outputs from a few latent GPs, whatever kind of GP prior they are.

$$
Y = G W^\top + E, \qquad W^\top W = I, \qquad E_{np} \sim \mathcal{N}(0, \sigma^2)
$$

The rotation $T = Y W$ splits the outputs into one series per latent process,
and nothing else touches the priors. So they can be dense, on a grid, Vecchia or
Markov: `pyrox_gp.OILMMGPPrior` is the case of dense ones built from kernels.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
from gaussx_infer import oilmm_back_project, oilmm_project
from jaxtyping import Array, Bool, Float

from pyrox_gp._kernel_operator import composite_call_context


class _ConjugatePrior(Protocol):
    """A prior with a closed-form marginal likelihood under Gaussian noise."""

    def log_marginal(self, y: Any, *args: Any, **kwargs: Any) -> Array: ...

    def condition(self, y: Any, *args: Any, **kwargs: Any) -> Any: ...


def _complement_log_prob(
    residual: Float[Array, "N P"],
    projected: Float[Array, "N Q"],
    mixing: Float[Array, "P Q"],
    variance: Float[Array, ""],
    count: int | Float[Array, ""],
) -> Float[Array, ""]:
    r"""Log density of the part of the readings that no latent process explains.

    $-\tfrac{1}{2} N (P - Q) \log 2 \pi \sigma^2
    - \tfrac{1}{2 \sigma^2} \lVert R - T W^\top \rVert_F^2$, with ``count`` = $N$.
    A square $W$ explains everything, so nothing is left and the noise may be zero.
    """
    num_outputs, num_latents = mixing.shape
    if num_outputs == num_latents:
        return jnp.zeros((), dtype=residual.dtype)
    # R − T Wᵀ
    rest = residual - einx.dot("n q, p q -> n p", projected, mixing)
    return (
        -0.5 * count * (num_outputs - num_latents) * jnp.log(2.0 * jnp.pi * variance)
        - 0.5 * jnp.sum(jnp.square(rest)) / variance
    )


def _check_mixing(priors: Sequence[Any], mixing: Float[Array, "P Q"]) -> None:
    if mixing.ndim != 2 or mixing.shape[1] > mixing.shape[0]:
        raise ValueError(
            f"mixing must have shape (P, Q) with Q <= P; got {mixing.shape}."
        )
    if len(priors) != mixing.shape[1]:
        raise ValueError(
            f"mixing has {mixing.shape[1]} columns, so it needs as many priors; "
            f"got {len(priors)}."
        )


class OrthogonalMixingGPPrior(eqx.Module):
    r"""Outputs that are orthonormal mixes of independent GPs of any kind.

    $$
    \log p(Y) = \sum_{q=1}^{Q} \log p_q(t_q)
      - \frac{N (P - Q)}{2} \log 2 \pi \sigma^2
      - \frac{1}{2 \sigma^2} \lVert Y - T W^\top \rVert_F^2, \qquad T = Y W
    $$

    Only $\log p_q$ depends on the prior, and it is that prior's own
    ``log_marginal``. A `GPPrior`, a `KroneckerGPPrior`, a `VecchiaGPPrior`, a
    `VIFGPPrior` or a ``pyrox_ssm.MarkovGPPrior`` all work, also side by side.
    With Markov latents the cost is linear in the number of times: 100 tide
    gauges that share 5 patterns need 5 Kalman filters over one series each, and
    not one filter over the joint state.

    A mean function or a jitter belongs to the latent priors, so both are mixed
    by $W$. This class registers no NumPyro sites; those of the priors' kernels keep
    their names.

    Attributes:
        priors: One prior per latent process, all over the same $N$ inputs.
        mixing: $W$, shape ``(P, Q)``, with orthonormal columns. This is assumed
            and not checked. Take it from EOFs, ``jnp.linalg.qr(W)[0]`` or
            `mixing_from_rotation`.

    Examples:
        >>> import jax.numpy as jnp
        >>> from pyrox_gp import RBF, GPPrior, OrthogonalMixingGPPrior
        >>> X = jnp.linspace(0.0, 1.0, 6)[:, None]
        >>> W = jnp.array([[0.6], [0.8]])  # P = 2 outputs, Q = 1 pattern
        >>> prior = OrthogonalMixingGPPrior((GPPrior(RBF(), X),), W)
        >>> Y = jnp.stack([jnp.sin(4 * X[:, 0]), jnp.cos(4 * X[:, 0])], -1)
        >>> log_marg = prior.log_marginal(Y, jnp.asarray(0.05))
        >>> mean, var = prior.condition(Y, jnp.asarray(0.05)).predict(X)
        >>> mean.shape
        (6, 2)
    """

    priors: tuple[_ConjugatePrior, ...]
    mixing: Float[Array, "P Q"]

    def __check_init__(self) -> None:
        _check_mixing(self.priors, self.mixing)

    def _readings(
        self, Y: Float[Array, "N P"], mask: Bool[Array, " N"] | None
    ) -> Float[Array, "N P"]:
        num_outputs = self.mixing.shape[0]
        if Y.ndim != 2 or Y.shape[1] != num_outputs:
            raise ValueError(f"Y must have shape (N, {num_outputs}); got {Y.shape}.")
        if mask is None:
            return Y
        if jnp.shape(mask) != Y.shape[:1]:
            raise ValueError(
                f"mask must have shape {Y.shape[:1]}, one flag per row, got "
                f"{jnp.shape(mask)}. With some outputs of a row missing, the "
                "rotation no longer separates the latent processes: use "
                "pyrox_gp.MultiOutputGPPrior or pyrox_ssm.WeightedMarkovGPPrior."
            )
        # a missing row may hold NaN
        return jnp.where(mask[:, None], Y, 0.0)

    def log_marginal(
        self,
        Y: Float[Array, "N P"],
        noise_var: Float[Array, ""],
        *,
        mask: Bool[Array, " N"] | None = None,
    ) -> Float[Array, ""]:
        r"""Exact log marginal likelihood of the readings, one latent at a time.

        Args:
            Y: Readings, shape ``(N, P)``.
            noise_var: The noise variance $\sigma^2$, a scalar.
            mask: ``True`` for the rows that were observed, for latent priors
                that take a mask. A row is observed whole or not at all.

        Returns:
            The scalar log marginal likelihood.

        Raises:
            ValueError: If a shape does not fit. A noise variance per output
                breaks the factorisation, so it is refused too.
        """
        Y = self._readings(Y, mask)
        noise = jnp.asarray(noise_var)
        if noise.ndim != 0:
            raise ValueError(
                "log_marginal takes a scalar noise_var: per-output noise breaks "
                f"the orthogonal factorisation; got shape {noise.shape}."
            )
        # T = Y W
        projected = einx.dot("n p, p q -> n q", Y, self.mixing)
        observed = {} if mask is None else {"mask": mask}
        with composite_call_context(self.priors):  # ty: ignore[invalid-argument-type]
            latent = sum(
                prior.log_marginal(projected[:, q], noise, **observed)
                for q, prior in enumerate(self.priors)
            )
        count = Y.shape[0] if mask is None else jnp.sum(mask)
        return latent + _complement_log_prob(Y, projected, self.mixing, noise, count)

    def condition(
        self,
        Y: Float[Array, "N P"],
        noise_var: Float[Array, ""] | Float[Array, " P"],
        *,
        mask: Bool[Array, " N"] | None = None,
    ) -> ConditionedOrthogonalMixingGP:
        r"""Condition every latent prior on its own column of $T = Y W$.

        Args:
            Y: Readings, shape ``(N, P)``.
            noise_var: The noise variance. A scalar is exact. One per output is
                projected, $(W \circ W)^\top \sigma^2$, which is an approximation.
            mask: As for `log_marginal`.

        Returns:
            The `ConditionedOrthogonalMixingGP`.
        """
        Y = self._readings(Y, mask)
        noise = jnp.broadcast_to(jnp.asarray(noise_var), self.mixing.shape[:1])
        projected, latent_noise = oilmm_project(Y, self.mixing, noise)
        observed = {} if mask is None else {"mask": mask}
        with composite_call_context(self.priors):  # ty: ignore[invalid-argument-type]
            latents = tuple(
                prior.condition(projected[:, q], latent_noise[q], **observed)
                for q, prior in enumerate(self.priors)
            )
        return ConditionedOrthogonalMixingGP(latents, self.mixing, noise)


class ConditionedOrthogonalMixingGP(eqx.Module):
    """The posterior of an `OrthogonalMixingGPPrior`.

    Attributes:
        latents: The conditioned prior of every latent process.
        mixing: The mixing matrix, shape ``(P, Q)``.
        noise_var: The noise variance per output, shape ``(P,)``.
    """

    latents: tuple[Any, ...]
    mixing: Float[Array, "P Q"]
    noise_var: Float[Array, " P"]

    def predict(
        self, X_star: Array, *, include_noise: bool = False
    ) -> tuple[Float[Array, "M P"], Float[Array, "M P"]]:
        """Mean and variance of every output at the test inputs.

        A `KroneckerGPPrior` predicts on its grid only: use ``latents`` there.

        Args:
            X_star: Test inputs, as the latent priors take them.
            include_noise: Add the noise variance, for a new reading.
        """
        with composite_call_context(self.latents):
            moments = [latent.predict(X_star) for latent in self.latents]
        means, variances = (
            jnp.stack(part, axis=-1) for part in zip(*moments, strict=True)
        )
        mean, variance = oilmm_back_project(means, variances, self.mixing)
        return mean, variance + self.noise_var if include_noise else variance

    def sample(self, key: Array, *args: Any, **kwargs: Any) -> Float[Array, "S M P"]:
        """Posterior draws of the outputs: a draw per latent process, mixed.

        The arguments after ``key`` go to every latent posterior's ``sample`` as they
        are, so all of them must take the same ones: `ConditionedGP` takes
        ``(X_star, n_samples)`` and a Markov GP ``(n_paths, t_star)``. With latents of
        both kinds, sample each of ``latents`` and mix the draws with ``mixing``.

        Raises:
            TypeError: If a latent posterior has no ``sample``, as for a
                `VIFGPPrior` or a `KroneckerGPPrior`.
        """
        for latent in self.latents:
            if not hasattr(latent, "sample"):
                raise TypeError(
                    f"{type(latent).__name__} has no sample method, so joint draws of "
                    "the outputs are not available; predict gives their moments."
                )
        keys = jax.random.split(key, len(self.latents))
        with composite_call_context(self.latents):
            draws = [
                latent.sample(k, *args, **kwargs)
                for latent, k in zip(self.latents, keys, strict=True)
            ]
        # f = g Wᵀ
        return einx.dot("q s m, p q -> s m p", jnp.stack(draws), self.mixing)
