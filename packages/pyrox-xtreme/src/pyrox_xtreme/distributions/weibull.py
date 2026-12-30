"""The reversed Weibull (Type III) extreme value distribution for NumPyro.

The generalized extreme value distribution with ξ < 0, for maxima with an upper
limit: the strength of a material, waves in shallow water.
"""

from __future__ import annotations

import jax.numpy as jnp
from numpyro.distributions import constraints

from pyrox_xtreme.distributions.gevd import GeneralizedExtremeValueDistribution


class WeibullType3GEVD(GeneralizedExtremeValueDistribution):
    """
    Weibull Type III Generalized Extreme Value Distribution for NumPyro.

    The Weibull Type III (reversed Weibull) is the GEVD with shape parameter ξ < 0,
    characterized by a bounded upper tail. This distribution is fundamental in extreme
    value theory for modeling bounded maxima and reliability applications with upper
    failure limits.

    **Key Characteristics:**
    - Bounded upper tail: x ≤ μ - σ/ξ (since ξ < 0)
    - Light tail behavior with exponential decay
    - Often used for modeling material strength limits, maximum system capacity
    - Opposite tail behavior to Fréchet (Type II)

    **Probability Density Function:**

    f(x) = (1/σ) * t(x)^(-(1/ξ + 1)) * exp(-t(x)^(-1/ξ))
    where t(x) = 1 + ξ(x - μ)/σ and ξ < 0

    **Cumulative Distribution Function:**

    F(x) = exp(-t(x)^(-1/ξ)) for t(x) > 0
    F(x) = 1 for t(x) ≤ 0 (above upper bound)
    where t(x) = 1 + ξ(x - μ)/σ

    **Support:**

    x ∈ (-∞, μ - σ/ξ] where μ - σ/ξ is the upper bound

    **Parameters:**

    - loc (μ): Location parameter ∈ ℝ
    - scale (σ): Scale parameter > 0
    - shape (ξ): Shape parameter < 0 (enforced for Type III)

    **Statistical Properties:**

    - All moments exist: E[X] = μ + (σ/ξ)(Γ(1-ξ) - 1),
      Var[X] = (σ²/ξ²)(Γ(1-2ξ) - Γ²(1-ξ))
    - Upper bounded support makes it suitable for reliability analysis

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>>
        >>> # Create Weibull Type III GEVD
        >>> weibull_gevd = WeibullType3GEVD(loc=10.0, scale=2.0, shape=-0.3)
        >>>
        >>> # Key properties
        >>> print(f"Upper bound: {weibull_gevd.upper_bound()}")
        >>> print(f"Mean: {weibull_gevd.mean}")
        >>> print(f"Mode: {weibull_gevd.mode}")
        >>>
        >>> # Sample and evaluate
        >>> key = jax.random.PRNGKey(42)
        >>> samples = weibull_gevd.sample(key, sample_shape=(1000,))
        >>> log_probs = weibull_gevd.log_prob(samples)
    """

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "concentration": constraints.less_than(0.0),  # Enforce ξ < 0 for Type III
    }
    _default_concentration = -0.1

    @property
    def support(self) -> constraints.Constraint:
        """``less_than_eq(μ - σ/ξ)``, also when ξ is traced.

        Closed at the endpoint, where the density is finite at ξ = -1 and diverges
        for ξ < -1. The general class has to know the sign of ξ. Here it is known,
        so the bound holds inside `jax.jit`. As a latent site under NUTS it needs
        fixed parameters: NumPyro keeps an upper bound at its first value.
        """
        return constraints.less_than_eq(self.loc - self.scale / self.concentration)

    def tail_index(self) -> jnp.ndarray:
        """
        Compute the tail index for Weibull Type III GEVD.

        For Weibull Type III (ξ < 0), there is no power law tail behavior.
        Instead, the tail is exponentially bounded. The concept of tail
        index (1/ξ) is not meaningful for bounded distributions.

        Returns:
            NaN (tail index not defined for bounded distributions)
        """
        return jnp.full_like(self.concentration, jnp.nan)


# Convenient aliases
WeibullGEVD = WeibullType3GEVD
BoundedGEVD = WeibullType3GEVD
