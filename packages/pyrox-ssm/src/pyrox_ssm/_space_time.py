"""A map over space and time, filtered pass by pass on a few spatial features."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import einx
import equinox as eqx
import gaussx_infer
import gaussx_linalg
import jax
import jax.numpy as jnp
import lineax as lx
import numpyro
from gaussx_infer import SDEKernel
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_ssm._lgssm import LinearGaussianSSMPrior
from pyrox_ssm._markov import (
    _build_dt_full,
    _increasing_times,
    _is_stationary,
    _merge_rows,
    _merge_times,
    _require_stationary,
)


class PlaceFeatures(eqx.Module):
    r"""Features that hold a field by its values at a few places.

    With places $Z = (z_1, \dots, z_Q)$ and $K_{ZZ} = L L^\top$,

    $$
    \boldsymbol\phi(s) = L^{-1} k_s(Z, s), \qquad
    \boldsymbol\phi(s)^\top \boldsymbol\phi(s')
      = k_s(s, Z)\, K_{ZZ}^{-1}\, k_s(Z, s').
    $$

    The product equals $k_s(s, s')$ at the places and falls short of it
    between them. Places about half a lengthscale apart hold a smooth field;
    a rough one needs more.

    `kernellib.NystromFeatures` holds the same features for kernellib's own
    kernels; this copy keeps pyrox-ssm free of kernellib and takes any function.

    Attributes:
        space_kernel: ``space_kernel(A, B)`` returns the Gram matrix of the
            locations ``(N, S)`` and ``(M, S)``, shaped ``(N, M)``. Any
            function or module; pyrox-gp's kernels fit.
        places: The places $Z$, ``(Q, S)``.
        jitter: Added to the diagonal of $K_{ZZ}$, as a fraction of its mean.

    Raises:
        ValueError: If ``places`` is not 2-D.

    Examples:
        >>> import jax.numpy as jnp
        >>> import pyrox_ssm as pss
        >>> def rbf(a, b):
        ...     return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1))
        >>> features = pss.PlaceFeatures(rbf, jnp.array([[0.0], [0.5], [1.0]]))
        >>> phi = features(jnp.array([[0.0], [0.25]]))
        >>> phi.shape, jnp.sum(phi**2, axis=-1).round(3).tolist()
        ((2, 3), [1.0, 1.0])
    """

    space_kernel: Callable[[Float[Array, "N S"], Float[Array, "M S"]], Array]
    places: Float[Array, "Q S"]
    jitter: float = eqx.field(static=True, default=1e-6)

    def __check_init__(self) -> None:
        """Check the shape of the places."""
        if jnp.ndim(self.places) != 2:
            raise ValueError(
                f"places must have shape (Q, S), got {jnp.shape(self.places)!r}"
            )

    def __call__(self, locations: Float[Array, "*N S"]) -> Float[Array, "*N Q"]:
        """The features at the locations.

        Args:
            locations: Locations, ``(*N, S)``.

        Returns:
            The features, ``(*N, Q)``.
        """
        flat = locations.reshape(-1, locations.shape[-1])
        gram = self.space_kernel(self.places, self.places)
        scale = self.jitter * jnp.mean(jnp.diagonal(gram))
        operator = lx.MatrixLinearOperator(
            gram + scale * jnp.eye(gram.shape[0], dtype=gram.dtype),
            lx.positive_semidefinite_tag,
        )
        root = gaussx_linalg.cholesky(operator).as_matrix()
        # φ(s) = L⁻¹ k(Z, s)
        phi = solve_triangular(root, self.space_kernel(self.places, flat), lower=True)
        return phi.T.reshape(*locations.shape[:-1], gram.shape[0])


class _Rows(NamedTuple):
    """The readings of each time, as rows of the filter."""

    y: Float[Array, "T R"]
    features: Float[Array, "T R Q"]
    observed: Bool[Array, "T R"]
    # What log N(y) holds beyond log N(rows)
    log_rest: Float[Array, ""]


class SpaceTimeMarkovGPPrior(eqx.Module):
    r"""A field over space and time, carried through time by a Kalman filter.

    The kernel is a product, $k_s(s, s')\, k_t(t, t')$, with $k_t$ an SDE
    kernel. With $Q$ features $\boldsymbol\phi(s)$ whose product approximates
    $k_s$ (`PlaceFeatures`, or sines on a box),

    $$
    f(s, t) = \boldsymbol\phi(s)^\top \mathbf w(t) + r(s, t), \qquad
    w_j \sim \mathcal{GP}(0, k_t).
    $$

    The filter carries the $Q$ amplitudes $w_j$ from pass to pass, so the cost
    grows with the length of the record and not with the cube of its readings.
    The rest $r$ has variance
    $\ell(s) = (k_s(s, s) - \lVert \boldsymbol\phi(s) \rVert^2)\, k_t(0)$.
    `predict` adds it back, and it lowers the bound that fits the
    hyperparameters,

    $$
    \mathcal{L} = \log \mathcal{N}(\mathbf y;\, 0,\, \mathbf{Q} + \sigma^2 I)
      - \frac{1}{2 \sigma^2} \sum_n \ell(s_n) \;\le\; \log p(\mathbf y).
    $$

    With `PlaceFeatures` this is the variational bound of a sparse GP with
    inducing values at every place and every time.

    With $d$ the state size of $k_t$ and $P$ readings per time, one pass costs
    $O(T ((Q d)^3 + P Q^2))$. `log_marginal_bound` stores no covariance;
    `condition` and its methods hold a few sets of them, $T (Q d)^2$ numbers
    each: 200 places, a Matérn-3/2 kernel and 365 days take 0.5 GB per set in
    float64.

    The field has mean zero, so take a mean off the readings first.

    Attributes:
        sde_kernel: The kernel in time $k_t$, stationary.
        times: Strictly increasing times, ``(T,)``.
        locations: Locations of the readings, ``(T, P, S)``, padded to the
            largest count of readings at one time.
        features: ``features(locations)`` maps ``(*N, S)`` to ``(*N, Q)``.
        space_variance: The variance in space $k_s(s, s)$, a scalar.
        mask: ``(T, P)``, ``True`` where a reading exists.

    Raises:
        ValueError: If the kernel is not stationary, ``times`` is not 1-D and
            strictly increasing (concrete values only), or ``locations`` or
            ``mask`` has the wrong shape.

    Examples:
        Six satellite passes of ten readings, mapped on a 3 × 3 set of places:

        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import pyrox_ssm as pss
        >>> def rbf(a, b):
        ...     return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1))
        >>> side = jnp.linspace(0.0, 1.0, 3)
        >>> places = jnp.stack(jnp.meshgrid(side, side), axis=-1).reshape(-1, 2)
        >>> tracks = jr.uniform(jr.key(0), (6, 10, 2))
        >>> prior = pss.SpaceTimeMarkovGPPrior(
        ...     pss.MaternSDE(1.0, 5.0, order=1), jnp.arange(6.0), tracks,
        ...     pss.PlaceFeatures(rbf, places), 1.0,
        ... )
        >>> cond = prior.condition(jnp.sin(tracks.sum(axis=-1)), 0.01)
        >>> mean, var = cond.predict(jnp.array([2.5, 7.0]), places)
        >>> mean.shape
        (2, 9)
    """

    sde_kernel: SDEKernel
    times: Float[Array, " T"]
    locations: Float[Array, "T P S"]
    features: Callable[[Float[Array, "*N S"]], Float[Array, "*N Q"]]
    space_variance: Float[Array, ""]
    mask: Bool[Array, "T P"]

    def __init__(
        self,
        sde_kernel: SDEKernel,
        times: Float[Array, " T"],
        locations: Float[Array, "T P S"],
        features: Callable[[Float[Array, "*N S"]], Float[Array, "*N Q"]],
        space_variance: Float[Array, ""] | float,
        *,
        mask: Bool[Array, "T P"] | None = None,
    ) -> None:
        if not _is_stationary(sde_kernel):
            raise ValueError(
                f"{type(sde_kernel).__name__} is not stationary, and the variance "
                "that the features lose is known only for a stationary kernel."
            )
        times = _increasing_times(times)
        locations = jnp.asarray(locations, dtype=jnp.result_type(locations, 0.0))
        if locations.ndim != 3 or locations.shape[0] != times.shape[0]:
            raise ValueError(
                f"locations must have shape (T, P, S) with T = {times.shape[0]} "
                f"times, got {tuple(locations.shape)!r}"
            )
        shape = locations.shape[:2]
        mask = jnp.ones(shape, dtype=bool) if mask is None else jnp.asarray(mask)
        if mask.shape != shape:
            raise ValueError(f"mask must have shape {shape}, got {tuple(mask.shape)!r}")
        self.sde_kernel = sde_kernel
        self.times = times
        self.locations = locations
        self.features = features
        self.space_variance = jnp.asarray(space_variance)
        self.mask = mask.astype(bool)

    def log_marginal_bound(
        self, y: Float[Array, "T P"], noise_var: Float[Array, ""]
    ) -> Float[Array, ""]:
        r"""The bound $\mathcal{L}$ on $\log p(\mathbf y)$.

        Maximise it over the hyperparameters. More features raise it, so it
        also says when there are enough.

        Args:
            y: Readings, ``(T, P)``; masked entries may be ``NaN``.
            noise_var: Noise variance $\sigma^2$, a scalar.

        Returns:
            The scalar bound.

        Raises:
            ValueError: If ``y`` or ``noise_var`` has the wrong shape.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> def rbf(a, b):
            ...     return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1))
            >>> x = jnp.array([[0.0], [1.0]])
            >>> prior = pss.SpaceTimeMarkovGPPrior(
            ...     pss.MaternSDE(1.0, 5.0, order=1), jnp.arange(3.0),
            ...     jnp.stack([x, x, x]), pss.PlaceFeatures(rbf, x), 1.0,
            ... )
            >>> prior.log_marginal_bound(jnp.zeros((3, 2)), jnp.asarray(0.1)).shape
            ()
        """
        y, noise_var = self._checked(y, noise_var)
        phi = self._phi()
        rows = _rows(y, phi, self.mask, noise_var)
        lgssm = self._lgssm(self.times, rows.features, noise_var)
        lost = jnp.where(self.mask, self._lost(phi), 0.0)
        return (
            lgssm.log_marginal(rows.y, mask=rows.observed)
            + rows.log_rest
            - 0.5 * jnp.sum(lost) / noise_var
        )

    def condition(
        self, y: Float[Array, "T P"], noise_var: Float[Array, ""]
    ) -> ConditionedSpaceTimeMarkovGP:
        r"""Condition on the readings, to map the field at any time and place.

        Args:
            y: Readings, ``(T, P)``; masked entries may be ``NaN``.
            noise_var: Noise variance $\sigma^2$, a scalar.

        Returns:
            The `ConditionedSpaceTimeMarkovGP`.

        Raises:
            ValueError: If ``y`` or ``noise_var`` has the wrong shape.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> def rbf(a, b):
            ...     return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1))
            >>> x = jnp.array([[0.0], [1.0]])
            >>> prior = pss.SpaceTimeMarkovGPPrior(
            ...     pss.MaternSDE(1.0, 5.0, order=1), jnp.arange(3.0),
            ...     jnp.stack([x, x, x]), pss.PlaceFeatures(rbf, x), 1.0,
            ... )
            >>> cond = prior.condition(jnp.zeros((3, 2)), 0.1)
            >>> mean, var = cond.predict(jnp.array([1.5]), jnp.array([[0.5]]))
            >>> mean.shape
            (1, 1)
        """
        y, noise_var = self._checked(y, noise_var)
        return ConditionedSpaceTimeMarkovGP(self, y, noise_var)

    def _checked(
        self, y: Float[Array, "T P"], noise_var: Float[Array, ""]
    ) -> tuple[Float[Array, "T P"], Float[Array, ""]]:
        """``y`` without its masked entries, and the noise, with checked shapes."""
        y, noise_var = jnp.asarray(y), jnp.asarray(noise_var)
        if y.shape != self.mask.shape:
            raise ValueError(
                f"y must have shape {tuple(self.mask.shape)!r}, got {tuple(y.shape)!r}"
            )
        if noise_var.ndim:
            raise ValueError(
                f"noise_var must be a scalar, got shape {tuple(noise_var.shape)!r}"
            )
        return jnp.where(self.mask, y, 0.0), noise_var

    def _phi(self) -> Float[Array, "T P Q"]:
        """The features at the readings, zero where masked."""
        # A masked location may be NaN: give it a finite stand-in
        locations = jnp.where(self.mask[..., None], self.locations, 0.0)
        return jnp.where(self.mask[..., None], self.features(locations), 0.0)

    def _time_variance(self) -> Float[Array, ""]:
        """$k_t(0) = H P_\\infty H^\\top$."""
        params = self.sde_kernel.sde_params()
        P_inf = _require_stationary(self.sde_kernel, params.P_inf)
        return (params.H @ P_inf @ params.H.T)[0, 0]

    def _lost(self, phi: Float[Array, "*N Q"]) -> Float[Array, "*N"]:
        r"""The variance $\ell(s)$ that the features leave out."""
        short = self.space_variance - jnp.sum(phi**2, axis=-1)
        # Round-off, or sines near the edge of their box, can overshoot
        return jnp.maximum(short, 0.0) * self._time_variance()

    def _lgssm(
        self,
        times: Float[Array, " T"],
        phi: Float[Array, "T R Q"],
        noise_var: Float[Array, ""],
    ) -> LinearGaussianSSMPrior:
        r"""The amplitudes as a state-space model, with $H_k = \Phi_k \otimes H$."""
        n_rows, n_features = phi.shape[1:]
        eye = jnp.eye(n_features, dtype=phi.dtype)
        A, noise = self.sde_kernel.discretise_sequence(_build_dt_full(times))
        H = self.sde_kernel.sde_params().H
        init_cov = jnp.kron(eye, self.sde_kernel.initial_covariance())
        stack = jax.vmap(lambda block: jnp.kron(eye, block))
        return LinearGaussianSSMPrior(
            transition=stack(A),
            obs_model=jax.vmap(lambda C: jnp.kron(C, H))(phi),
            process_noise=stack(noise),
            obs_noise=noise_var * jnp.eye(n_rows, dtype=phi.dtype),
            init_mean=jnp.zeros(init_cov.shape[0], dtype=init_cov.dtype),
            init_cov=init_cov,
        )


class ConditionedSpaceTimeMarkovGP(eqx.Module):
    r"""A `SpaceTimeMarkovGPPrior` conditioned on its readings.

    Attributes:
        prior: The conditioned prior.
        y: Readings, ``(T, P)``, zero where masked.
        noise_var: Noise variance $\sigma^2$.
    """

    prior: SpaceTimeMarkovGPPrior
    y: Float[Array, "T P"]
    noise_var: Float[Array, ""]

    def predict(
        self,
        t_star: Float[Array, " M"],
        locations: Float[Array, "L S"] | Float[Array, "M L S"],
        *,
        include_noise: bool = False,
    ) -> tuple[Float[Array, "M L"], Float[Array, "M L"]]:
        r"""Mean and variance of the field at $L$ locations per test time.

        Args:
            t_star: Test times, ``(M,)``, in any order.
            locations: Locations, ``(L, S)`` for the same ones at every time
                (a sequence of maps), or ``(M, L, S)``.
            include_noise: Add the noise variance, for the band a new reading
                should fall in.

        Returns:
            ``(mean, var)``, each ``(M, L)``. The variance holds $\ell(s)$, so
            far from every place it is the prior variance.

        Raises:
            ValueError: If ``t_star`` or ``locations`` has the wrong shape.

        Examples:
            >>> import jax.numpy as jnp
            >>> import pyrox_ssm as pss
            >>> def rbf(a, b):
            ...     return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1))
            >>> x = jnp.array([[0.0], [1.0]])
            >>> prior = pss.SpaceTimeMarkovGPPrior(
            ...     pss.MaternSDE(1.0, 5.0, order=1), jnp.arange(3.0),
            ...     jnp.stack([x, x, x]), pss.PlaceFeatures(rbf, x), 1.0,
            ... )
            >>> cond = prior.condition(jnp.zeros((3, 2)), 0.1)
            >>> mean, var = cond.predict(jnp.array([1.5, 4.0]), jnp.zeros((5, 1)))
            >>> mean.shape
            (2, 5)
        """
        t_star = jnp.asarray(t_star)
        phi = self._test_features(t_star, locations)
        lgssm, rows, test = self._merged(t_star)
        means, covs, _ = lgssm.smooth(rows.y, mask=rows.observed)
        # E[w_j] and Cov[w_i, w_j]: H reads the value in each block of the state
        n_features = phi.shape[-1]
        H = self.prior.sde_kernel.sde_params().H[0]
        blocks = means[test].reshape(-1, n_features, H.shape[0])
        w_mean = einx.dot("m q i, i -> m q", blocks, H)
        shape = (-1, n_features, H.shape[0], n_features, H.shape[0])
        w_cov = einx.dot("m p i q j, i, j -> m p q", covs[test].reshape(shape), H, H)
        mean = einx.dot("m l q, m q -> m l", phi, w_mean)
        var = einx.dot("m l p, m p q, m l q -> m l", phi, w_cov, phi)
        var = var + self.prior._lost(phi)
        return mean, var + self.noise_var if include_noise else var

    def sample(
        self,
        key: PRNGKeyArray,
        n_paths: int,
        t_star: Float[Array, " M"],
        locations: Float[Array, "L S"] | Float[Array, "M L S"],
    ) -> Float[Array, "P M L"]:
        r"""Joint draws of the part of the field that the features hold.

        Each draw is $\boldsymbol\phi(s)^\top \mathbf w(t)$ with one path of
        the amplitudes, so it is coherent over the whole map and all the
        times: use it for an average over a box, a front's position or a
        transport. It leaves out the rest $r$, so at one point the draws vary
        by $\ell(s)$ less than `predict` says. That is nothing at the places,
        and little between them when there are enough.

        Args:
            key: PRNG key.
            n_paths: Number of joint draws $P$.
            t_star: Test times, ``(M,)``, in any order.
            locations: Locations, ``(L, S)`` or ``(M, L, S)``, as in `predict`.

        Returns:
            The draws, ``(P, M, L)``.

        Examples:
            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> import pyrox_ssm as pss
            >>> def rbf(a, b):
            ...     return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1))
            >>> x = jnp.array([[0.0], [1.0]])
            >>> prior = pss.SpaceTimeMarkovGPPrior(
            ...     pss.MaternSDE(1.0, 5.0, order=1), jnp.arange(3.0),
            ...     jnp.stack([x, x, x]), pss.PlaceFeatures(rbf, x), 1.0,
            ... )
            >>> cond = prior.condition(jnp.zeros((3, 2)), 0.1)
            >>> cond.sample(jr.key(0), 8, jnp.array([1.5]), jnp.zeros((5, 1))).shape
            (8, 1, 5)
        """
        t_star = jnp.asarray(t_star)
        phi = self._test_features(t_star, locations)
        lgssm, rows, test = self._merged(t_star)
        state = lgssm.filter(rows.y, mask=rows.observed)
        states = gaussx_infer.rts_sample(state, lgssm.transition, key, n_paths)
        H = self.prior.sde_kernel.sde_params().H[0]
        blocks = states[:, test].reshape(n_paths, -1, phi.shape[-1], H.shape[0])
        return einx.dot("m l q, p m q i, i -> p m l", phi, blocks, H)

    def _test_features(
        self,
        t_star: Float[Array, " M"],
        locations: Float[Array, "L S"] | Float[Array, "M L S"],
    ) -> Float[Array, "M L Q"]:
        """The features at the test locations of every test time."""
        locations = jnp.asarray(locations, dtype=self.prior.locations.dtype)
        dims, n_test = self.prior.locations.shape[-1], t_star.shape[0]
        if locations.ndim not in (2, 3) or locations.shape[-1] != dims:
            raise ValueError(
                f"locations must have shape (L, {dims}) or (M, L, {dims}), got "
                f"{tuple(locations.shape)!r}"
            )
        if locations.ndim == 3 and locations.shape[0] != n_test:
            raise ValueError(
                f"locations of shape {tuple(locations.shape)!r} don't match the "
                f"{n_test} test times"
            )
        phi = self.prior.features(locations)
        return phi if phi.ndim == 3 else jnp.broadcast_to(phi, (n_test, *phi.shape))

    def _merged(
        self, t_star: Float[Array, " M"]
    ) -> tuple[LinearGaussianSSMPrior, _Rows, Int[Array, " M"]]:
        """The model and its rows with the test times unobserved."""
        prior = self.prior
        rows = _rows(self.y, prior._phi(), prior.mask, self.noise_var)
        times, order, test = _merge_times(prior.times, t_star, stationary=True)

        rows = _Rows(
            _merge_rows(rows.y, order),
            _merge_rows(rows.features, order),
            _merge_rows(rows.observed, order),
            rows.log_rest,
        )
        return prior._lgssm(times, rows.features, self.noise_var), rows, test


def _rows(
    y: Float[Array, "T P"],
    phi: Float[Array, "T P Q"],
    mask: Bool[Array, "T P"],
    noise_var: Float[Array, ""],
) -> _Rows:
    r"""The readings of each time, squeezed to $Q$ rows when there are more.

    A pass of $P > Q$ readings with one noise level says of the amplitudes
    only what the thin factorisation $\Phi = U R$ holds: the rows
    $U^\top y$ observe $R w$ with the same noise, and $P - Q$ directions of
    pure noise are left, whose density is ``log_rest``. The filter then solves
    $Q \times Q$ systems and not $P \times P$. Factoring $\Phi$ and not
    $\Phi^\top \Phi$ keeps the digits that float32 needs.

    $Q$ rows of round-off size below $\Phi$ keep the factor of full rank where
    a pass has few readings or none, so its gradient exists.
    """
    n_features = phi.shape[-1]
    if phi.shape[1] <= n_features:
        return _Rows(y, phi, mask, jnp.zeros((), dtype=phi.dtype))
    eps = jnp.finfo(phi.dtype).eps

    def squeeze(phi_t, y_t):
        size = jax.lax.stop_gradient(jnp.sqrt(jnp.max(jnp.sum(phi_t**2, axis=0))))
        size = jnp.where(size > 0, size, 1.0)
        floor = eps * size * jnp.eye(n_features, dtype=phi_t.dtype)
        U, R = jnp.linalg.qr(jnp.concatenate([phi_t, floor]))
        padded = jnp.concatenate([y_t, jnp.zeros(n_features, dtype=y_t.dtype)])
        y_rows = U.T @ padded
        return y_rows, R, jnp.sum((padded - U @ y_rows) ** 2)

    y_rows, phi_rows, rest = jax.vmap(squeeze)(phi, y)
    n_rest = jnp.sum(mask) - y_rows.size
    log_rest = -0.5 * (
        n_rest * jnp.log(2 * jnp.pi * noise_var) + jnp.sum(rest) / noise_var
    )
    return _Rows(y_rows, phi_rows, jnp.ones(y_rows.shape, dtype=bool), log_rest)


def space_time_markov_gp_factor(
    name: str,
    prior: SpaceTimeMarkovGPPrior,
    y: Float[Array, "T P"],
    noise_var: Float[Array, ""],
) -> None:
    r"""Add the bound of a `SpaceTimeMarkovGPPrior` to a NumPyro model.

    Args:
        name: The factor site name.
        prior: The prior, built from the sampled hyperparameters.
        y: Readings, ``(T, P)``; masked entries may be ``NaN``.
        noise_var: Noise variance, a scalar.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> import pyrox_ssm as pss
        >>> def rbf(a, b):
        ...     return jnp.exp(-0.5 * jnp.sum((a[:, None] - b[None]) ** 2, axis=-1))
        >>> x = jnp.array([[0.0], [1.0]])
        >>> def model(y):
        ...     memory = numpyro.sample("memory", dist.LogNormal(1.0, 1.0))
        ...     prior = pss.SpaceTimeMarkovGPPrior(
        ...         pss.MaternSDE(1.0, memory, order=1), jnp.arange(3.0),
        ...         jnp.stack([x, x, x]), pss.PlaceFeatures(rbf, x), 1.0,
        ...     )
        ...     pss.space_time_markov_gp_factor("y", prior, y, jnp.asarray(0.1))
        >>> seeded = numpyro.handlers.seed(model, 0)
        >>> trace = numpyro.handlers.trace(seeded).get_trace(jnp.zeros((3, 2)))
        >>> sorted(trace)
        ['memory', 'y']
    """
    numpyro.factor(name, prior.log_marginal_bound(y, noise_var))
