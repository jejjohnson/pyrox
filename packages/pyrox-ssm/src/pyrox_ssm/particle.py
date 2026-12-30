r"""The particle filter's log-evidence of a filterax state-space model.

`particle_factor` adds the log-evidence of `filterax.smc.particle_filter` to a
NumPyro model, for state-space models whose likelihood is non-Gaussian or
whose posterior is multimodal, where a Kalman likelihood does not apply. The
filter's random numbers are fixed by a key, so the factor is a deterministic
function of the parameters that SVI, an optimiser or NUTS can use.

Needs the ``ensemble`` extra (``pip install 'pyrox-ssm[ensemble]'``), which
installs filterax. ``pyrox_ssm`` itself never imports this module.
"""

from __future__ import annotations


try:
    import filterax.smc as smc
except ImportError as exc:
    raise ImportError(
        "pyrox_ssm.particle requires the ensemble extra: "
        "pip install 'pyrox-ssm[ensemble]'"
    ) from exc

import numpyro
from jaxtyping import Array, Bool, Float, PRNGKeyArray


def particle_factor(
    name: str,
    ssm: smc.AbstractStateSpaceModel,
    observations: Float[Array, "T N_y"],
    *,
    num_particles: int,
    key: PRNGKeyArray,
    proposal: smc.AbstractProposal | None = None,
    mask: Bool[Array, "T N_y"] | None = None,
) -> smc.ParticleFilterResult:
    r"""Register a particle filter's log-evidence as a NumPyro factor.

    With a state-space model $p_\theta(x_0)$, $p_\theta(x_t \mid x_{t-1})$,
    $p_\theta(y_t \mid x_t)$ and observations $y_{1:T}$, the factor is

    $$
    \log \hat{L}_T(\theta; \xi), \qquad
    \mathbb{E}_\xi\big[\hat{L}_T(\theta; \xi)\big] = p_\theta(y_{1:T}),
    $$

    the log-evidence of a particle filter with $N$ particles whose random
    numbers $\xi$ are fixed by ``key``. Row $t - 1$ of ``observations`` is
    assimilated at step $t$, after the transition from $x_{t-1}$.

    The key is an argument, not a NumPyro ``rng_key``, so every evaluation
    sees the same random numbers (common random numbers) and the factor is a
    deterministic function of $\theta$. It is smooth between resampling
    events, where it jumps, and its gradient uses filterax's stop-gradient
    estimator through resampling. The price is exactness: the factor is one
    realisation of a noisy estimate, and the posterior of a model that uses
    it is not exactly $p(\theta \mid y_{1:T})$ for a finite $N$. Report $N$
    and the key with any result, and check the fit at a second key. For
    exact posterior samples, use ``filterax.smc.pmmh``, which stores the
    estimate of its current state as particle MCMC requires.

    Fitting: SVI or MAP is the default. NUTS works on the fixed-key density
    for a few parameters, but its step size must stay small near resampling
    jumps. For a linear-Gaussian model, use the exact `pyrox_ssm.markov_gp_factor`
    instead.

    Registers the one NumPyro site ``name``, a factor. Library code adds no
    `jax.jit`; jit the model or the loss at the top.

    Args:
        name: The factor site name.
        ssm: The state-space model at the current parameters, e.g. a
            ``filterax.smc.StateSpaceModel`` built from sampled sites.
        observations: $y_{1:T}$, shaped ``(T, N_y)``.
        num_particles: The number $N$ of particles (a static int).
        key: The JAX PRNG key that fixes the filter's random numbers; pass
            the same key at every evaluation.
        proposal: ``None`` for the bootstrap filter, or a
            ``filterax.smc.AbstractProposal`` (``KalmanProposal``,
            ``EnKFProposal``) for a guided filter, whose estimate has a
            lower variance.
        mask: True where an entry of ``observations`` was observed; ``None``
            observes everything.

    Returns:
        The ``filterax.smc.ParticleFilterResult``, whose ``log_evidence`` is
        the factor.

    Examples:
        An AR(1) state observed with noise, with a prior on its coefficient:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import lineax as lx
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> import filterax as flx
        >>> import filterax.smc as smc
        >>> from pyrox_ssm.particle import particle_factor
        >>> class Scale(flx.AbstractDynamics):
        ...     rho: jax.Array
        ...     def __call__(self, state, t0, t1):
        ...         return self.rho * state
        >>> class UnitNoise(flx.AbstractNoise):
        ...     def covariance(self):
        ...         return lx.DiagonalLinearOperator(jnp.ones(1))
        ...     def sample(self, key, shape):
        ...         return jax.random.normal(key, (*shape, 1))
        >>> unit = lx.DiagonalLinearOperator(jnp.ones(1))
        >>> def model(y):
        ...     rho = numpyro.sample("rho", dist.Uniform(-1.0, 1.0))
        ...     ssm = smc.StateSpaceModel(
        ...         init=smc.GaussianInit(jnp.zeros(1), unit),
        ...         transition=smc.AdditiveNoiseTransition(Scale(rho), UnitNoise()),
        ...         obs=smc.GaussianObs(lambda x: x, unit),
        ...     )
        ...     particle_factor(
        ...         "y", ssm, y, num_particles=64, key=jax.random.key(0)
        ...     )
        >>> y = jnp.array([[0.5], [0.2], [-0.1]])
        >>> trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace(
        ...     y
        ... )
        >>> sorted(trace)
        ['rho', 'y']
    """
    model = smc.bootstrap(ssm) if proposal is None else smc.guided(ssm, proposal)
    result = smc.particle_filter(key, model, observations, num_particles, mask=mask)
    numpyro.factor(name, result.log_evidence)
    return result


__all__ = ["particle_factor"]
