r"""GP regression on values and partial derivatives together (pyrox#306).

A GP and its partial derivatives are jointly Gaussian, so a value
$y = f(x) + \varepsilon$ and a slope $y = \partial_d f(x) + \varepsilon$ can
condition one GP. Each observation is a row ``[x, i]`` of
`kernellib.derivative_inputs`: a location, and what is observed there
(``i = -1`` for the value, ``i = d`` for $\partial_d f$). On those rows

- `DerivativeIndexed` is the kernel, with the priors of the kernel of $f$;
- `derivative_noise` is the noise, one variance per kind of observation;
- `derivative_mean` is the mean, $m$ on value rows and $\partial_d m$ on
  derivative rows.

`pyrox_gp.GPPrior`, `pyrox_gp.gp_factor` and `pyrox_gp.ConditionedGP` then work
unchanged.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any, cast

import einx
import jax
import jax.numpy as jnp
import kernellib as kl
from jaxtyping import Array, Float, Int

from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._protocols import Kernel


# A fitted GP keeps the frozen kernel, so the check of the rows lives in it.
class _FrozenDerivativeIndexed(kl.DerivativeIndexed):
    def __call__(
        self, X1: Float[Array, "N1 D1"], X2: Float[Array, "N2 D1"]
    ) -> Float[Array, "N1 N2"]:
        if X1.shape[-1] != X2.shape[-1]:
            raise ValueError(
                f"DerivativeIndexed got rows with {X1.shape[-1]} and {X2.shape[-1]} "
                "columns. Every input is a row [x, i]; build test rows with "
                "kernellib.derivative_inputs(X_star, dims=()) for values."
            )
        return super().__call__(X1, X2)


class DerivativeIndexed(Kernel):
    r"""Joint covariance of $f$ and its partials, for a kernel with priors.

    The pyrox counterpart of `kernellib.DerivativeIndexed`. For rows
    ``[x, i]`` and ``[x', j]``,

    $$
    k_\partial([x, i], [x', j])
      = \operatorname{cov}(\partial_i f(x), \partial_j f(x'))
      = \partial^{(1)}_i \partial^{(2)}_j k(x, x'),
    $$

    with $\partial_{-1}$ the identity. The inner kernel is frozen to its
    kernellib counterpart at every call, inside one kernel context, so its
    hyperparameters are drawn once and gradients flow through them. The
    wrapper registers no sites of its own: the sites are those of ``kernel``
    (``RBF.variance`` and ``RBF.lengthscale`` for `pyrox_gp.RBF`).

    Each entry evaluates the $(D + 1) \times (D + 1)$ block of value, gradient
    and cross-Hessian and keeps one element, and $N$ points with all their
    partials give $N (D + 1)$ rows, so the dense solve costs
    $O(N^3 (D + 1)^3)$. Keep $N (D + 1)$ below about 2000.

    Value and derivative rows have different scales ($\sigma^2$ against
    $\sigma^2 / \ell^2$ for an RBF), and the prior's ``jitter`` is added to
    both, so keep it well below the smaller one.

    Attributes:
        kernel: The kernel of $f$: any pyrox or kernellib kernel, or a sum or
            product of them, whose GP is mean-square differentiable.

    Raises:
        ValueError: If ``kernel`` contains a kernel whose sample paths have no
            derivative (``Matern(nu=0.5)``, ``White``).

    Examples:
        ```python
        import jax.numpy as jnp
        import kernellib as kl
        import numpyro
        import numpyro.distributions as dist
        import pyrox_gp as px

        X = jnp.linspace(0.0, 1.0, 8)[:, None]  # (8, 1)
        rows = kl.derivative_inputs(X)  # (16, 2): 8 values, then 8 slopes
        y = jnp.concatenate([jnp.sin(6 * X[:, 0]), 6 * jnp.cos(6 * X[:, 0])])


        def model(rows, y):
            base = px.RBF()
            base.set_prior("lengthscale", dist.LogNormal(-1.0, 0.5))
            noise = numpyro.sample("noise", dist.HalfNormal(0.1).expand([2]))
            prior = px.GPPrior(px.DerivativeIndexed(base), rows)
            px.gp_factor(
                "y", prior, y, px.derivative_noise(rows, noise[0], noise[1])
            )
        ```
    """

    kernel: Kernel

    def __check_init__(self) -> None:
        _check_differentiable(self.kernel)

    def __call__(
        self,
        X1: Float[Array, "N1 D1"],
        X2: Float[Array, "N2 D1"],
    ) -> Float[Array, "N1 N2"]:
        return self.frozen()(X1, X2)

    def diag(self, X: Float[Array, "N D1"]) -> Float[Array, " N"]:
        r"""Prior variance of each row: $\operatorname{var} \partial_i f(x)$."""
        return self.frozen().diag(X)

    def frozen(self) -> kl.DerivativeIndexed:
        """The plain kernellib kernel at the current hyperparameter values."""
        with self._get_context():
            return _FrozenDerivativeIndexed(freeze_kernel(self.kernel))

    def _get_context(self) -> AbstractContextManager[None]:
        # What `pyrox._core.call_context` and `freeze_kernel` look for.
        return composite_call_context(self.kernel)


def _check_differentiable(kernel: Kernel) -> None:
    """Run kernellib's differentiability check without reading a parameter.

    Freezing the kernel here would sample its priors outside the model, so each
    pyrox kernel is replaced by its kernellib class with the same static fields
    and unit hyperparameters, which the check does not look at. A kernel
    class without a declared counterpart is checked when it is first called.
    """

    def is_pyrox_kernel(node: object) -> bool:
        return hasattr(node, "_get_context")

    def default(node: object) -> object:
        if not is_pyrox_kernel(node):
            return node
        leaf = cast(Any, node)
        return leaf.frozen(**dict.fromkeys(leaf._frozen_params, 1.0))

    leaves = jax.tree.leaves(kernel, is_leaf=is_pyrox_kernel)
    if any(
        is_pyrox_kernel(leaf) and getattr(leaf, "_frozen_cls", None) is None
        for leaf in leaves
    ):
        return
    kl.DerivativeIndexed(jax.tree.map(default, kernel, is_leaf=is_pyrox_kernel))


def _kinds(X_aug: Float[Array, "M D1"]) -> Int[Array, " M"]:
    """The index column: ``-1`` for a value row, ``d`` for a partial."""
    return jnp.round(X_aug[:, -1]).astype(jnp.int32)


def derivative_noise(
    X_aug: Float[Array, "M D1"],
    value_noise: Float[Array, ""],
    grad_noise: Float[Array, ""] | Float[Array, " D"],
) -> Float[Array, " M"]:
    r"""Noise variance of each row of `kernellib.derivative_inputs`.

    Args:
        X_aug: Rows ``[x, i]``, shape ``(M, D + 1)``.
        value_noise: Noise variance $\sigma^2$ of the value rows (``i = -1``).
        grad_noise: Noise variance of the partials: one scalar, or one per
            input dimension.

    Returns:
        The variances, shape ``(M,)``: the ``noise_var`` of
        `pyrox_gp.GPPrior.condition` and `pyrox_gp.gp_factor`.

    Examples:
        ```python
        # velocities of a 2-D potential, noisier along the second axis
        rows = kl.derivative_inputs(X, values=False)  # X: (N, 2)
        noise_var = derivative_noise(rows, 0.0, jnp.array([1e-3, 4e-3]))
        ```
    """
    dtype = X_aug.dtype
    kinds = _kinds(X_aug)
    per_dim = jnp.broadcast_to(
        jnp.asarray(grad_noise, dtype=dtype), (X_aug.shape[1] - 1,)
    )
    return jnp.where(
        kinds < 0,
        jnp.asarray(value_noise, dtype=dtype),
        per_dim[jnp.maximum(kinds, 0)],
    )


def derivative_mean(
    mean_fn: Callable[[Float[Array, "N D"]], Float[Array, " N"]],
) -> Callable[[Float[Array, "M D1"]], Float[Array, " M"]]:
    r"""Lift a mean $m(x)$ to rows ``[x, i]``.

    $\mathbb{E}[\partial_i f(x)] = \partial_i m(x)$, so the lifted mean is
    $m(x)$ on value rows and $\partial_d m(x)$ on derivative rows. A plain
    ``mean_fn`` on a `DerivativeIndexed` prior is wrong: a constant mean of 15
    would be added to the slopes too, where its derivative is 0.

    Args:
        mean_fn: The mean of $f$, ``(N, D) -> (N,)``, differentiable.

    Returns:
        The ``mean_fn`` of a `pyrox_gp.GPPrior` on augmented rows.

    Examples:
        ```python
        mean_fn = derivative_mean(lambda X: 15.0 + 0.3 * X[:, 0])
        prior = GPPrior(DerivativeIndexed(RBF()), rows, mean_fn=mean_fn)
        ```
    """

    def value_and_gradient(x: Float[Array, " D"]) -> Float[Array, " D1"]:
        value, gradient = jax.value_and_grad(lambda x: mean_fn(x[None])[0])(x)
        return jnp.concatenate([einx.id(" -> 1", value), gradient])

    def lifted(X_aug: Float[Array, "M D1"]) -> Float[Array, " M"]:
        table = jax.vmap(value_and_gradient)(X_aug[:, :-1])
        return jnp.take_along_axis(table, _kinds(X_aug)[:, None] + 1, axis=1)[:, 0]

    return lifted
