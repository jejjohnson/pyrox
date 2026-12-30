"""The Fréchet (Type II) extreme value distribution for NumPyro.

The generalized extreme value distribution with ξ > 0, for heavy tails: financial
losses, flood peaks, the largest methane leaks of a survey.
"""

from __future__ import annotations

import jax.numpy as jnp
from numpyro.distributions import constraints

from pyrox_xtreme.distributions.gevd import GeneralizedExtremeValueDistribution


class FrechetType2GEVD(GeneralizedExtremeValueDistribution):
    """
    Fréchet Type II Generalized Extreme Value Distribution for NumPyro.

    The Fréchet Type II is the GEVD with shape parameter ξ > 0, characterized by
    heavy polynomial tails and lower-bounded support. This distribution is
    fundamental in extreme value theory for modeling phenomena with power-law
    tail behavior, such as financial extreme losses, natural disaster magnitudes,
    and network traffic bursts.

    **Key Characteristics:**
    - Lower bounded support: x ≥ μ - σ/ξ (since ξ > 0)
    - Heavy polynomial tails: P(X > x) ~ x^(-1/ξ) as x → ∞
    - Power-law tail index α = 1/ξ
    - Infinite moments when ξ ≥ 1/k for k-th moment
    - Models phenomena with "fat tails" and extreme outliers

    **Probability Density Function:**

    f(x) = (1/σ) * t(x)^(-(1/ξ + 1)) * exp(-t(x)^(-1/ξ))
    where t(x) = 1 + ξ(x - μ)/σ and ξ > 0

    **Cumulative Distribution Function:**

    F(x) = exp(-t(x)^(-1/ξ)) for t(x) > 0
    F(x) = 0 for t(x) ≤ 0 (below lower bound)
    where t(x) = 1 + ξ(x - μ)/σ

    **Support:**

    x ∈ [μ - σ/ξ, +∞) where μ - σ/ξ is the lower bound

    **Tail Behavior:**

    P(X > x) ~ C * x^(-1/ξ) as x → ∞, where C is a constant
    This gives tail index α = 1/ξ, with smaller ξ meaning heavier tails

    **Parameters:**

    - loc (μ): Location parameter ∈ ℝ
    - scale (σ): Scale parameter > 0
    - shape (ξ): Shape parameter > 0 (enforced for Type II)

    **Statistical Properties:**

    - Mean exists for ξ < 1: E[X] = μ + (σ/ξ)(Γ(1-ξ) - 1)
    - Variance exists for ξ < 1/2: Var[X] = (σ²/ξ²)(Γ(1-2ξ) - Γ²(1-ξ))
    - k-th moment exists for ξ < 1/k
    - Heavy right tail makes it suitable for extreme event modeling

    Examples:
        >>> import jax
        >>> import jax.numpy as jnp
        >>>
        >>> # Create Fréchet Type II GEVD with different tail heaviness
        >>> light_tail = FrechetType2GEVD(loc=0.0, scale=1.0, shape=0.1)  # α = 10
        >>> heavy_tail = FrechetType2GEVD(loc=0.0, scale=1.0, shape=0.8)  # α = 1.25
        >>>
        >>> # Key properties
        >>> print(f"Lower bound: {heavy_tail.lower_bound()}")
        >>> print(f"Tail index: {heavy_tail.tail_index()}")
        >>> print(f"Mean exists: {heavy_tail.concentration < 1}")
        >>>
        >>> # Sample and evaluate
        >>> key = jax.random.PRNGKey(42)
        >>> samples = heavy_tail.sample(key, sample_shape=(1000,))
        >>> log_probs = heavy_tail.log_prob(samples)
    """

    arg_constraints = {
        "loc": constraints.real,
        "scale": constraints.positive,
        "concentration": constraints.positive,  # Enforce ξ > 0 for Type II
    }
    _default_concentration = 0.1

    @property
    def support(self) -> constraints.Constraint:
        """``greater_than_eq(μ - σ/ξ)``, also when ξ is traced.

        The general class has to know the sign of ξ. Here it is known, so a latent
        site keeps its bound inside `jax.jit` and NUTS.
        """
        return constraints.greater_than_eq(self.loc - self.scale / self.concentration)

    def hill_estimator_threshold(self, quantile: float = 0.95) -> jnp.ndarray:
        """
        Suggest threshold for Hill tail index estimation.

        For Fréchet distributions, the threshold should be high enough
        to be in the tail region but low enough to have sufficient data.

        Args:
            quantile: Quantile level for threshold selection

        Returns:
            Suggested threshold for tail analysis
        """
        return self.icdf(quantile)

    def pareto_tail_approx(
        self, threshold: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        """
        Generalized Pareto approximation for excesses over threshold.

        For Fréchet GEVD, excesses over high thresholds approximately
        follow GPD(σ*, ξ) where:
        σ* = σ + ξ(u - μ) (modified scale)
        ξ remains the same (shape parameter)

        Args:
            threshold: Threshold value for POT modeling

        Returns:
            Tuple of (GPD scale parameter, GPD shape parameter)
        """
        loc, scale, shape = self.loc, self.scale, self.concentration

        # GPD parameters for excesses over threshold
        gpd_scale = scale + shape * (threshold - loc)
        gpd_shape = shape

        return gpd_scale, gpd_shape

    def value_at_risk(self, alpha: float) -> jnp.ndarray:
        """
        Compute Value-at-Risk (VaR) at confidence level α.

        VaR_α = Q(α) where Q is the quantile function.
        For heavy-tailed distributions, VaR can be very large.

        Args:
            alpha: Confidence level (e.g., 0.95, 0.99, 0.999)

        Returns:
            Value-at-Risk at confidence level α
        """
        return self.icdf(alpha)

    def expected_shortfall(self, alpha: float) -> jnp.ndarray:
        """
        Compute Expected Shortfall (Conditional VaR) at confidence level α.

        ES_α = E[X | X > VaR_α] for Fréchet distributions.
        This captures the expected loss beyond the VaR threshold.

        Args:
            alpha: Confidence level (e.g., 0.95, 0.99, 0.999)

        Returns:
            Expected Shortfall at confidence level α
        """
        var_alpha = self.value_at_risk(alpha)
        excess_mean = self.conditional_excess_mean(var_alpha)

        return var_alpha + excess_mean

    def power_law_scaling(self, scale_factor: float) -> jnp.ndarray:
        """
        Compute scaling relationship for power-law tails.

        For Fréchet distributions: if X ~ Fréchet(μ,σ,ξ),
        then aX has tail behavior ~ (ax)^(-1/ξ) = a^(-1/ξ) * x^(-1/ξ)

        Args:
            scale_factor: Scaling factor a > 0

        Returns:
            Relative change in tail probabilities under scaling
        """
        return jnp.power(scale_factor, -1.0 / self.concentration)


# Convenient aliases
FrechetGEVD = FrechetType2GEVD
HeavyTailGEVD = FrechetType2GEVD
PowerLawGEVD = FrechetType2GEVD
