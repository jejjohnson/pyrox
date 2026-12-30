r"""A Bayesian version of any network: each weight drawn from a prior.

$$
w_\ell \sim p_\ell(w), \qquad \ell \in \text{weights of the network}, \qquad
y = f(x; w).
$$

`Bayesian` does it for one Equinox network. The named layers (`pyrox_nn.BayesianSIREN`,
`pyrox_nn.BayesianFourierNet`, the conditioners) use the same `_draw_weights`, with
their own priors and site names.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpyro.distributions as dist
from jaxtyping import Array
from pyrox._core.pyrox_module import PyroxModule, pyrox_method


_Prior = Callable[[str, Array], dist.Distribution | None]


def _is_weight(leaf: Any) -> bool:
    """Whether a leaf is an array of floats, or the shape and dtype of one."""
    is_array = eqx.is_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct)
    return is_array and jnp.issubdtype(leaf.dtype, jnp.inexact)


def _draw_weights[Net](
    module: PyroxModule,
    net: Net,
    prior: _Prior,
    *,
    site: Callable[[str], str] = lambda name: name,
) -> Net:
    """``net`` with its weights replaced by draws, one site per weight.

    Args:
        module: The module that owns the sites.
        net: Any pytree. Its weights give the shapes only, so they may be
            `jax.ShapeDtypeStruct`, as from `equinox.filter_eval_shape`.
        prior: From the path of a weight, such as ``"layers.0.weight"``, and the
            weight to its law: over one number, for independent entries, or over
            the whole weight. ``None`` keeps the weight as it is.
        site: From the path of a weight to the name of its site.

    Returns:
        The network, ready to call.
    """

    def draw(path: tuple[Any, ...], leaf: Any) -> Any:
        if not _is_weight(leaf):
            return leaf
        name = jax.tree_util.keystr(path, simple=True, separator=".")
        law = prior(name, leaf)
        if law is None:
            return leaf
        if jnp.issubdtype(leaf.dtype, jnp.complexfloating):
            raise ValueError(
                f"{name!r} is complex, and NumPyro's laws are over real numbers: "
                "store its real and imaginary parts as two weights."
            )
        shape = law.batch_shape + law.event_shape
        if shape == ():
            law = law.expand(leaf.shape)
        elif shape != leaf.shape:
            raise ValueError(
                f"the prior of {name!r} has shape {shape}, but the weight has "
                f"shape {leaf.shape}."
            )
        return module.pyrox_sample(site(name), law.to_event(len(law.batch_shape)))

    return jax.tree_util.tree_map_with_path(draw, net)


class Bayesian(PyroxModule):
    r"""Any Equinox network, with a prior on its weights.

    Each weight, an array of floats in ``net``, is one NumPyro sample site, named by
    its path: ``"{scope}.layers.0.weight"``. For a network that fills the gaps of a sea
    level map, the posterior over the weights then gives a spread at each pixel.

    Attributes:
        net: The network, from geonnax, `equinox.nn` or your own. Its weights give the
            shapes; one without a prior keeps its value.
        prior: A law over one number, which every entry of every weight then follows on
            its own, or a function from the path of a weight and the weight to its
            law. The law is over one number or over the whole weight; ``None`` leaves
            the weight out.
        pyrox_name: Scope of the sites; the class name when ``None``.

    Raises:
        ValueError: At the call, if a law has neither the shape of its weight nor
            that of one number, or if a weight with a law is complex.

    Examples:
        >>> import equinox as eqx, jax.numpy as jnp, jax.random as jr
        >>> import numpyro.distributions as dist
        >>> from numpyro import handlers
        >>> from pyrox_nn import Bayesian
        >>> mlp = eqx.nn.MLP(2, 1, width_size=8, depth=1, key=jr.key(0))
        >>> def prior(name, weight):
        ...     if name.endswith("bias"):
        ...         return dist.Normal(0.0, 1.0)
        ...     return dist.Normal(0.0, weight.shape[-1] ** -0.5)
        >>> net = Bayesian(mlp, prior, pyrox_name="net")
        >>> with handlers.trace() as sites, handlers.seed(rng_seed=0):
        ...     y = net(jnp.zeros((5, 2)))
        >>> y.shape
        (5, 1)
        >>> list(sites)[0], len(sites)
        ('net.layers.0.weight', 4)
    """

    net: eqx.Module
    prior: dist.Distribution | _Prior
    pyrox_name: str | None = eqx.field(static=True, default=None)

    @pyrox_method
    def sampled(self) -> Any:
        """The network with its weights drawn, to call or `jax.vmap` as you like."""
        law = self.prior
        if isinstance(law, dist.Distribution):
            return _draw_weights(self, self.net, lambda name, weight: law)
        return _draw_weights(self, self.net, law)

    @pyrox_method
    def __call__(self, *inputs: Array) -> Any:
        """Draw the weights once and run the network over a batch.

        Args:
            *inputs: The network's inputs, each with the batch on its first axis. For
                another layout, call what `sampled` returns.

        Returns:
            The network's output for each member of the batch.
        """
        return jax.vmap(self.sampled())(*inputs)


__all__ = ["Bayesian"]
