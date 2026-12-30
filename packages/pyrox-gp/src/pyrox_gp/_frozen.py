"""Kernels read inside loops: plain copies, and one kernel context for a composite.

A matrix-free product evaluates the kernel inside ``jax.lax.map``, where a NumPyro site
must not be registered, so the hyperparameters are read once, before the loop.
"""

from __future__ import annotations

import dataclasses
from contextlib import AbstractContextManager
from typing import Any, cast

import einx
import equinox as eqx
import jax
import kernellib as kl
from jaxtyping import Array, Float
from pyrox._core import call_contexts

from pyrox_gp._protocols import Kernel


def freeze_kernel(kernel: Kernel) -> Kernel:
    """Replace every NumPyro-aware sub-kernel by its plain kernellib kernel.

    A matrix-free matvec evaluates the kernel inside ``jax.lax.map``, where a
    NumPyro site must not be registered. Each `pyrox_gp` kernel with a
    ``frozen()`` method (``RBF``, ``Matern``, ...) is resolved once, here, in
    the caller's kernel context; composite kernels (``k1 + k2``) are frozen
    leaf by leaf. Plain kernellib kernels pass through unchanged.
    """

    def is_pyrox_kernel(node: object) -> bool:
        return hasattr(node, "_get_context") and hasattr(node, "frozen")

    def freeze(node: object) -> object:
        return cast(Any, node).frozen() if is_pyrox_kernel(node) else node

    return jax.tree.map(freeze, kernel, is_leaf=is_pyrox_kernel)


def pyrox_kernels(kernel: object, method: str = "_get_context") -> list[Any]:
    """Every part of ``kernel`` with that method, also those a part holds itself.

    A part such as `ChangePoints` lists the kernels it holds as ``child_kernels``.
    """

    def is_part(node: object) -> bool:
        return hasattr(node, method)

    found = []
    for leaf in jax.tree.leaves(kernel, is_leaf=is_part):
        if is_part(leaf):
            found.append(leaf)
            for child in getattr(leaf, "child_kernels", ()):
                found.extend(pyrox_kernels(child, method))
    return found


def _has_frozen_twin(node: object) -> bool:
    """Whether ``frozen()`` gives the kernel that ``__call__`` and ``diag`` evaluate.

    Not for a class without ``_frozen_cls``, nor for a subclass that changes the
    kernel and inherits the ``_frozen_cls`` of its parent.
    """
    order = type(node).__mro__

    def owner(*names: str) -> int:
        found = (
            i for i, cls in enumerate(order) for name in names if name in vars(cls)
        )
        return next(found, len(order))

    return owner("_frozen_cls", "frozen") <= owner("__call__", "diag")


def try_freeze_kernel(kernel: Kernel) -> Kernel | None:
    """`freeze_kernel`, or ``None`` for a kernel without a kernellib counterpart.

    ``None`` comes before any parameter is read, so no prior is drawn for it.
    """
    if not all(_has_frozen_twin(node) for node in pyrox_kernels(kernel)):
        return None
    try:
        return freeze_kernel(kernel)
    except NotImplementedError:
        return None


def with_fitted_kernel[PriorT: eqx.Module](
    prior: PriorT, frozen: Kernel | None
) -> PriorT:
    """``prior`` with ``frozen``, its kernel from `try_freeze_kernel`, if any.

    A fitted model holds this copy. The parameters of a `pyrox_gp` kernel belong to
    one Python object, so a copy of it, out of a file or out of ``jit``, has none; a
    plain kernel is only its arrays. Freeze inside the fit's
    `composite_call_context`, so that a prior on a hyperparameter gives the draw of
    the fit.
    """
    if frozen is None:
        return prior
    return dataclasses.replace(cast(Any, prior), kernel=frozen)


def composite_call_context(
    kernel: Kernel | tuple[Kernel, ...],
) -> AbstractContextManager[None]:
    """`pyrox._core.call_context` for a composite kernel, or for several kernels.

    ``k1 + k2`` is a kernellib kernel with no per-call cache of its own, so
    `call_context` is a no-op on it and each evaluation would draw the priors
    of ``k1`` and ``k2`` again. This holds one context open for every `pyrox_gp`
    kernel inside.
    """
    return call_contexts(pyrox_kernels(kernel))


def weighted_cross(
    kernel: Kernel,
    weights: Float[Array, "J T"],
    X_star: Float[Array, "T D"],
    X: Float[Array, "N D"],
    *,
    block_size: int = 256,
) -> Float[Array, "J N"]:
    r"""$A\,K(X_*, X)$ by `kernellib.weighted_cross`, for a kernel with priors too.

    A kernel without a plain counterpart (see `freeze_kernel`) can't be read inside
    the loop and is evaluated whole.
    """
    frozen = try_freeze_kernel(kernel)
    if frozen is None:
        return einx.dot("j t, t n -> j n", weights, kernel(X_star, X))
    return kl.weighted_cross(frozen, weights, X_star, X, block_size=block_size)
