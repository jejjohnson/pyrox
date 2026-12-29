"""A Markov GP whose noise level is a second Markov GP."""

from __future__ import annotations

import argminax.solve
import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import numpyro
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from pyrox_ssm._inference_nongauss_markov import (
    ConditionedNonGaussMarkovGP,
    _markov_smoothed_posterior,
)
from pyrox_ssm._markov import MarkovGPPrior, _observation_mask


class NoisyMarkovGPPrior(eqx.Module):
    r"""A signal and the log of its noise variance, both Markov GPs.

    $$
    y_k = f(t_k) + \varepsilon_k, \qquad
    \varepsilon_k \sim \mathcal{N}(0, e^{g(t_k)}), \qquad
    f \sim \mathcal{GP}(\mu_f, k_f), \quad g \sim \mathcal{GP}(\mu_g, k_g)
    $$

    One noise level gives bars that are too wide on calm days and too narrow in
    rough seas. Here the level is learned from the scatter of the readings
    around the signal, and it varies as smoothly as $k_g$ says.

    `condition` finds the best product $q(f)\, q(g)$ of two Gaussians, each a
    Markov GP with one Gaussian site per reading, so a round costs two Kalman
    smoothers. The product leaves out the correlation between $f$ and $g$,
    which makes both a little too certain.

    Give ``log_noise`` a mean function, the typical log noise variance: a GP
    with mean zero says that the noise variance is around one.

    Attributes:
        signal: The prior of $f$, with its times.
        log_noise: The prior of $g$, on the same times.

    Raises:
        ValueError: If the two priors are not on the same times (concrete
            values only).

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import pyrox_ssm as pss
        >>> times = jnp.linspace(0.0, 20.0, 100)
        >>> rough = times > 10.0
        >>> y = jnp.sin(times) + jnp.where(rough, 1.0, 0.1) * jr.normal(
        ...     jr.key(0), (100,)
        ... )
        >>> prior = pss.NoisyMarkovGPPrior(
        ...     pss.MarkovGPPrior(pss.MaternSDE(1.0, 2.0, order=1), times),
        ...     pss.MarkovGPPrior(
        ...         pss.MaternSDE(4.0, 5.0, order=1), times,
        ...         mean_fn=lambda t: jnp.full_like(t, -2.0),
        ...     ),
        ... )
        >>> cond = prior.condition(y)
        >>> log_var, _ = cond.predict_noise(jnp.array([5.0, 15.0]))
        >>> bool(log_var[0] < -3.0), bool(log_var[1] > -1.0)
        (True, True)
    """

    signal: MarkovGPPrior
    log_noise: MarkovGPPrior

    def __check_init__(self) -> None:
        """Check that both priors live on the same times."""
        a, b = self.signal.times, self.log_noise.times
        if a.shape != b.shape:
            raise ValueError(
                "signal and log_noise must be on the same times, got shapes "
                f"{tuple(a.shape)!r} and {tuple(b.shape)!r}"
            )
        # Concrete times only; a tracer cannot be checked and is trusted.
        try:
            if not bool(jnp.all(a == b)):
                raise ValueError("signal and log_noise must be on the same times")
        except jax.errors.TracerBoolConversionError:
            pass

    def condition(
        self,
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        max_iter: int = 100,
        tol: float = 1e-6,
        damping: float = 0.5,
    ) -> ConditionedNoisyMarkovGP:
        r"""Fit $q(f)\, q(g)$ to the readings.

        With $m, v$ the marginal means and variances, each round sets

        $$
        \tilde\sigma_k^2 = e^{m_{g,k} - v_{g,k} / 2}, \qquad
        r_k = (y_k - m_{f,k})^2 + v_{f,k}, \qquad
        h_k = \tfrac12 r_k / \tilde\sigma_k^2.
        $$

        $q(f)$ is the Kalman posterior under the noise $\tilde\sigma_k^2$, and
        $q(g)$ gets Gaussian sites with precision $h_k$ and precision times
        mean $h_k m_{g,k} + h_k - \tfrac12$, mixed with the old ones by
        ``damping``. The rounds stop when the sites settle.

        The gradient of the bound treats the fitted sites as constants. That
        is the full gradient at a converged fit, because the bound is
        stationary in them. Check ``converged``.

        Args:
            y: Readings, ``(N,)``; masked entries may be ``NaN``.
            mask: Optional boolean mask, ``True`` where a reading exists.
            max_iter: Largest number of rounds.
            tol: Tolerance on the sites, as in
                `argminax.solve.site_fixed_point`.
            damping: Step size in (0, 1].

        Returns:
            The `ConditionedNoisyMarkovGP`.

        Raises:
            ValueError: If ``y`` or ``mask`` does not match the times, or
                ``damping`` is outside (0, 1].

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=1)
            >>> gp = pss.MarkovGPPrior(kernel, jnp.arange(4.0))
            >>> y = jnp.array([0.1, jnp.nan, 0.3, 0.2])
            >>> cond = pss.NoisyMarkovGPPrior(gp, gp).condition(y, mask=~jnp.isnan(y))
            >>> bool(cond.converged)
            True
        """
        times = self.signal.times
        y = jnp.asarray(y)
        if y.shape != times.shape:
            raise ValueError(
                f"y must have the times' shape {tuple(times.shape)!r}, got "
                f"{tuple(y.shape)!r}"
            )
        if not 0.0 < damping <= 1.0:
            raise ValueError(f"damping must be in (0, 1], got {damping!r}")
        observed = _observation_mask(mask, times)
        y = jnp.where(observed, y, 0.0)

        def step(sites, args):
            prior, y, observed = args
            signal, noise = prior._marginals(sites, y, observed)
            # r = E[(y − f)²],  h = ½ r E[e⁻ᵍ]
            residual = (y - signal.q_mean) ** 2 + signal.q_var
            h = 0.5 * residual * signal.site_nat2
            shift = h * noise.q_mean + h - 0.5
            old_shift, old_h = sites
            new_shift, new_h = gaussx_infer.damped_natural_update(
                old_shift, old_h, *_where(observed, (shift, h)), lr=damping
            )
            assert isinstance(new_h, jax.Array)  # arrays in, arrays out
            return new_shift, new_h

        # The start: a log variance read from one reading has precision ½
        half = jnp.full(times.shape, 0.5, dtype=jnp.result_type(y, times))
        start = _where(observed, (half * self.log_noise.mean(times), half))
        # The bound is stationary in the sites, so no gradient passes them
        dynamic, static = eqx.partition((self, y, observed), eqx.is_array)
        args = eqx.combine(jax.lax.stop_gradient(dynamic), static)
        fit = argminax.solve.site_fixed_point(
            step, start, args, max_iter=max_iter, tol=tol
        )
        signal, noise = self._marginals(jax.lax.stop_gradient(fit.sites), y, observed)
        # E[log p(y | f, g)] at the signal's own sites leaves −¼ v_g, and the
        # correction takes E[log N(g_site; g, 1/h)] off the noise GP's evidence.
        spread = jnp.where(observed, (0.5 * noise.site_nat2 - 0.25) * noise.q_var, 0.0)
        elbo = (
            signal.log_marginal_approx
            + noise.log_marginal_approx
            + gaussx_infer.site_evidence_correction(
                jnp.sum(spread),
                noise.q_mean,
                noise.site_nat1,
                noise.site_nat2,
                mask=observed,
            )
        )
        done = {"n_iter": fit.n_iter, "converged": fit.converged}
        where = lambda c: (c.n_iter, c.converged)
        signal, noise = (
            eqx.tree_at(where, part, tuple(done.values())) for part in (signal, noise)
        )
        return ConditionedNoisyMarkovGP(signal, noise, elbo, **done)

    def _marginals(
        self,
        sites: tuple[Float[Array, " N"], Float[Array, " N"]],
        y: Float[Array, " N"],
        observed: Bool[Array, " N"],
    ) -> tuple[ConditionedNonGaussMarkovGP, ConditionedNonGaussMarkovGP]:
        """$q(f)$ and $q(g)$ from the sites of $g$."""

        def fitted(prior, nat1, nat2):
            mean, var, evidence = _markov_smoothed_posterior(
                prior, nat1, nat2, observed
            )
            return ConditionedNonGaussMarkovGP(
                prior=prior,
                y=y,
                site_nat1=nat1,
                site_nat2=nat2,
                q_mean=mean,
                q_var=var,
                log_marginal_approx=evidence,
                n_iter=jnp.asarray(1),
                converged=jnp.asarray(True),
                mask=observed,
            )

        noise = fitted(self.log_noise, *sites)
        # E[e⁻ᵍ] = exp(−m_g + ½ v_g), the precision that q(f) sees
        precision = jnp.exp(-noise.q_mean + 0.5 * noise.q_var)
        return fitted(self.signal, *_where(observed, (precision * y, precision))), noise

    def elbo(
        self,
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        max_iter: int = 100,
        tol: float = 1e-6,
        damping: float = 0.5,
    ) -> Float[Array, ""]:
        r"""The bound on $\log p(y)$ after fitting, to choose hyperparameters.

        Args:
            y: Readings, ``(N,)``; masked entries may be ``NaN``.
            mask: Optional boolean mask, ``True`` where a reading exists.
            max_iter: Largest number of rounds.
            tol: Tolerance on the sites.
            damping: Step size in (0, 1].

        Returns:
            The scalar bound.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=1)
            >>> gp = pss.MarkovGPPrior(kernel, jnp.arange(4.0))
            >>> pss.NoisyMarkovGPPrior(gp, gp).elbo(jnp.zeros(4)).shape
            ()
        """
        return self.condition(
            y, mask=mask, max_iter=max_iter, tol=tol, damping=damping
        ).elbo


class ConditionedNoisyMarkovGP(eqx.Module):
    r"""The fitted $q(f)\, q(g)$ of a `NoisyMarkovGPPrior`.

    Attributes:
        signal: $q(f)$, a Markov GP with one Gaussian site per reading.
        log_noise: $q(g)$, of the log noise variance, in the same form.
        elbo: The bound on $\log p(y)$.
        n_iter: Rounds that ran.
        converged: Whether the sites settled within ``max_iter``.
    """

    signal: ConditionedNonGaussMarkovGP
    log_noise: ConditionedNonGaussMarkovGP
    elbo: Float[Array, ""]
    n_iter: Array
    converged: Bool[Array, ""]

    def predict(
        self, t_star: Float[Array, " M"], *, include_noise: bool = False
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        r"""Mean and variance of the signal at the test times.

        Args:
            t_star: Test times, ``(M,)``, in any order.
            include_noise: Add the expected noise variance
                $\mathbb{E}[e^{g}] = e^{m_g + v_g / 2}$ at each time, for the
                variance of a new reading. Its distribution has heavier tails
                than a Gaussian.

        Returns:
            ``(mean, var)``, each ``(M,)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=1)
            >>> gp = pss.MarkovGPPrior(kernel, jnp.arange(4.0))
            >>> cond = pss.NoisyMarkovGPPrior(gp, gp).condition(jnp.zeros(4))
            >>> mean, var = cond.predict(jnp.array([1.5]), include_noise=True)
            >>> mean.shape
            (1,)
        """
        mean, var = self.signal.predict(t_star)
        if include_noise:
            log_mean, log_var = self.log_noise.predict(t_star)
            var = var + jnp.exp(log_mean + 0.5 * log_var)
        return mean, var

    def predict_noise(
        self, t_star: Float[Array, " M"]
    ) -> tuple[Float[Array, " M"], Float[Array, " M"]]:
        r"""Mean and variance of $g$, the log of the noise variance.

        The noise standard deviation has median $e^{m_g / 2}$.

        Args:
            t_star: Test times, ``(M,)``, in any order.

        Returns:
            ``(mean, var)`` of $g$, each ``(M,)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=1)
            >>> gp = pss.MarkovGPPrior(kernel, jnp.arange(4.0))
            >>> cond = pss.NoisyMarkovGPPrior(gp, gp).condition(jnp.zeros(4))
            >>> log_var, _ = cond.predict_noise(jnp.array([1.5]))
            >>> log_var.shape
            (1,)
        """
        return self.log_noise.predict(t_star)

    def sample(
        self,
        key: PRNGKeyArray,
        n_paths: int = 1,
        t_star: Float[Array, " M"] | None = None,
    ) -> tuple[Float[Array, "P M"], Float[Array, "P M"]]:
        r"""Paths of the signal and of the log noise variance.

        Args:
            key: PRNG key.
            n_paths: Number of joint draws $P$.
            t_star: Optional test times, ``(M,)``, in any order; ``None``
                draws at the prior's times.

        Returns:
            ``(f, g)``, each ``(P, M)``. Each path is a joint draw over time;
            $f$ and $g$ are independent of each other, as in the fit.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> import pyrox_ssm as pss
            >>> kernel = pss.MaternSDE(1.0, 2.0, order=1)
            >>> gp = pss.MarkovGPPrior(kernel, jnp.arange(4.0))
            >>> cond = pss.NoisyMarkovGPPrior(gp, gp).condition(jnp.zeros(4))
            >>> f, g = cond.sample(jr.key(0), 8, jnp.array([1.5, 5.0]))
            >>> f.shape, g.shape
            ((8, 2), (8, 2))
        """
        signal_key, noise_key = jax.random.split(key)
        return (
            self.signal.sample(signal_key, n_paths, t_star),
            self.log_noise.sample(noise_key, n_paths, t_star),
        )


def noisy_markov_gp_factor(
    name: str,
    prior: NoisyMarkovGPPrior,
    y: Float[Array, " N"],
    *,
    mask: Bool[Array, " N"] | None = None,
    max_iter: int = 100,
    tol: float = 1e-6,
    damping: float = 0.5,
) -> None:
    r"""Add the bound of a `NoisyMarkovGPPrior` to a NumPyro model.

    The bound stands in for $\log p(y)$, so this suits MAP and variational
    fits of the hyperparameters. The latent paths register no site.

    Args:
        name: The factor site name.
        prior: The prior, built from the sampled hyperparameters.
        y: Readings, ``(N,)``; masked entries may be ``NaN``.
        mask: Optional boolean mask, ``True`` where a reading exists.
        max_iter: Largest number of rounds.
        tol: Tolerance on the sites.
        damping: Step size in (0, 1].

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> import pyrox_ssm as pss
        >>> def model(y):
        ...     ell = numpyro.sample("lengthscale", dist.LogNormal(0.0, 1.0))
        ...     signal, noise = (
        ...         pss.MarkovGPPrior(pss.MaternSDE(1.0, s, order=1), jnp.arange(4.0))
        ...         for s in (ell, 3.0)
        ...     )
        ...     prior = pss.NoisyMarkovGPPrior(signal, noise)
        ...     pss.noisy_markov_gp_factor("y", prior, y)
        >>> seeded = numpyro.handlers.seed(model, 0)
        >>> trace = numpyro.handlers.trace(seeded).get_trace(jnp.zeros(4))
        >>> sorted(trace)
        ['lengthscale', 'y']
    """
    numpyro.factor(
        name, prior.elbo(y, mask=mask, max_iter=max_iter, tol=tol, damping=damping)
    )


def _where(
    observed: Bool[Array, " N"],
    sites: tuple[Float[Array, " N"], Float[Array, " N"]],
) -> tuple[Float[Array, " N"], Float[Array, " N"]]:
    """The sites, with zeros at the masked readings."""
    shift, precision = (jnp.where(observed, x, 0.0) for x in sites)
    return shift, precision
