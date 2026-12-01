"""A flowjax flow as a NumPyro distribution."""

from __future__ import annotations

from typing import ClassVar

import jax
import jax.random as jr
import numpyro.distributions as ndist
from flowjax.distributions import AbstractDistribution
from flowjax.experimental.numpyro import distribution_to_numpyro
from jax import Array
from jaxtyping import ArrayLike, PRNGKeyArray


def _typed_key(key: PRNGKeyArray) -> PRNGKeyArray:
    """A new-style typed key, which flowjax requires, from either kind of key.

    NumPyro's handlers (``seed``, ``Predictive``, ``MCMC``) hand a site the legacy
    ``uint32[2]`` form, which flowjax rejects.
    """
    if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
        return key
    return jr.wrap_key_data(key)


class _FlowNumpyro(ndist.Distribution):
    """flowjax's NumPyro distribution for a flow, sampled with a typed key.

    Everything but ``sample`` is the wrapped distribution's: the batch shape (the
    condition's leading dims, empty without one), the event shape (``flow.shape``),
    the real-valued support and ``log_prob``, which flowjax computes in one pass
    over the flow's inverse and log-determinant.
    """

    arg_constraints: ClassVar[dict] = {}

    def __init__(self, inner: ndist.Distribution):
        self.inner = inner
        super().__init__(inner.batch_shape, inner.event_shape)

    @property
    def support(self):  # type: ignore[override]
        return self.inner.support

    @property
    def has_rsample(self) -> bool:
        return self.inner.has_rsample

    def sample(self, key: PRNGKeyArray, sample_shape: tuple[int, ...] = ()) -> Array:
        """Draw ``sample_shape + batch_shape + event_shape`` points from the flow."""
        return self.inner.sample(_typed_key(key), sample_shape)

    def log_prob(self, value: Array) -> Array:
        """The flow's log density at ``value``, one per leading sample dim."""
        return self.inner.log_prob(value)


def flow_to_numpyro(
    flow: AbstractDistribution, condition: ArrayLike | None = None
) -> ndist.Distribution:
    """Wrap a flowjax distribution (a gauss_flows flow is one) as a NumPyro one.

    It is a prior, a likelihood with ``obs=`` or a guide under ``numpyro.sample``.
    The numerics are flowjax's ``distribution_to_numpyro``; the wrapper adds one
    thing, that ``sample`` accepts the legacy ``uint32`` keys NumPyro's handlers
    pass, so the site draws under ``Predictive``, ``seed`` and ``MCMC``. It
    replaces gauss_flows' ``FlowDist``, whose batch shape (empty), event shape
    (``flow.shape``) and real-valued support it keeps.

    Args:
        flow: A flowjax distribution.
        condition: The conditioning variable of a conditional flow. Its leading
            dims become the batch shape. Defaults to ``None``.

    Returns:
        A NumPyro distribution with ``event_shape == flow.shape``.

    Examples:
        >>> import jax.random as jr
        >>> from gauss_flows import gaussianization_flow
        >>> from pyrox_flows import flow_to_numpyro
        >>> flow = gaussianization_flow(jr.key(0), n_dims=2)
        >>> flow_dist = flow_to_numpyro(flow)
        >>> flow_dist.event_shape
        (2,)
        >>> x = flow_dist.sample(jr.key(1), (5,))
        >>> x.shape
        (5, 2)
        >>> flow_dist.log_prob(x).shape
        (5,)
    """
    return _FlowNumpyro(distribution_to_numpyro(flow, condition))


__all__ = ["flow_to_numpyro"]
