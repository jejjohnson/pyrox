"""Checks on a NumPyro model before it is fitted."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpyro


def unsampled_params(
    model: Callable[..., Any], *args: Any, **kwargs: Any
) -> tuple[str, ...]:
    """Names of a model's param sites, which MCMC keeps at their start value.

    A learnable parameter without a prior, such as the lengthscale of
    ``pyrox_gp.RBF()``, is a ``numpyro.param`` site. SVI trains it. NUTS and the
    other MCMC kernels sample only the ``numpyro.sample`` sites: they hold it at
    its start value and don't say so. Call this before running MCMC; an empty
    result means that every NumPyro parameter has a prior. It can't see a plain
    array that never becomes a site, such as ``StudentTLikelihood.scale``, and it
    lists the ``name$params`` site of `numpyro.contrib.module.random_eqx_module`
    although the priors replace it.

    The model is traced once with a fixed seed, which costs one evaluation.

    Args:
        model: The NumPyro model.
        *args: Positional arguments of the model.
        **kwargs: Keyword arguments of the model.

    Returns:
        The names of the param sites, in the order in which the model visits them.

    Examples:
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> from pyrox.inference import unsampled_params
        >>> def model():
        ...     slope = numpyro.sample("slope", dist.Normal(0.0, 1.0))
        ...     offset = numpyro.param("offset", 0.0)
        ...     return slope + offset
        >>> unsampled_params(model)
        ('offset',)
    """
    seeded = numpyro.handlers.seed(model, rng_seed=0)
    trace = numpyro.handlers.trace(seeded).get_trace(*args, **kwargs)
    return tuple(name for name, site in trace.items() if site["type"] == "param")
