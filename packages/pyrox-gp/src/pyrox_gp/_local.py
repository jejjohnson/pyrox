r"""Local GPs: one small GP per window of a map, put together place by place.

Window $j$ reads the $N_j$ readings in its square and up to a margin around
it, and answers with the exact posterior given these,

$$
\mu_j(x) = m_j + k_{*j}^\top A_{jj}^{-1} (y_j - m_j), \qquad
v_j(x) = k_j(x, x) - k_{*j}^\top A_{jj}^{-1} k_{*j}, \qquad
A_{jj} = K_{jj} + \sigma_j^2 I .
$$

The windows are independent, so $J$ windows cost $\sum_j O(N_j^3)$ and
$O(N_j^2)$ memory for one at a time, and each can have its own kernel
settings. The map is then a mixture of the windows' answers at each place. No
joint Gaussian stands behind it, so it has no covariance between places, no
samples and no log-density.

References:
    Haas, T. C. (1990). *Lognormal and moving window methods of estimating
    acid deposition*. JASA 85.

    Gregory, W. et al. (2024). *Scalable interpolation of satellite altimetry
    data with probabilistic machine learning*. Nature Communications 15.
"""

from __future__ import annotations

from typing import Any, Never

import einx
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import lineax as lx
import numpy as np
import optimistix as optx
from gaussx_infer import (
    build_prediction_cache,
    log_marginal_likelihood,
    predict_mean,
    predict_variance,
)
from gaussx_linalg import AbstractSolverStrategy, masked_obs_covariance
from jax.flatten_util import ravel_pytree
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_gp._guides import _resolve_solver
from pyrox_gp._jitter import resolve_jitter
from pyrox_gp._kernel_operator import composite_call_context, freeze_kernel
from pyrox_gp._protocols import Kernel


class Windows(eqx.Module):
    """Squares that tile a map, and the readings that each one reads.

    Windows hold different numbers of readings, so each gets the same number
    of seats and ``known`` says which are taken. The readings of a window are
    in random order, so its first seats are a random part of them.

    Attributes:
        centres: Centres of the squares, shape ``(J, S)``.
        index: Row of the reading in each seat, shape ``(J, n)``; 0 in an
            empty seat.
        known: ``True`` in the seats that are taken, shape ``(J, n)``.
        width: Side of a square.
        margin: How far a window reads outside its square.
    """

    centres: Float[Array, "J S"]
    index: Int[Array, "J n"]
    known: Bool[Array, "J n"]
    width: float = eqx.field(static=True)
    margin: float = eqx.field(static=True)

    @classmethod
    def tile(
        cls,
        places: Float[Array, "N S"],
        width: float,
        *,
        margin: float,
        key: PRNGKeyArray,
        origin: Float[Array, " S"] | None = None,
        min_count: int = 1,
        max_count: int | None = None,
    ) -> Windows:
        """Cut the map into squares and give each one its readings.

        Runs on the host, so ``places`` must be a concrete array.

        Args:
            places: Places of the readings, shape ``(N, S)``. Leave out the
                time: a window holds all days.
            width: Side of a square, in the units of ``places``.
            margin: How far a window reads outside its square. A quarter to a
                half of the kernel's lengthscale is a good start.
            key: PRNG key for the order of the readings.
            origin: A corner of one of the squares. Defaults to the lowest
                coordinates.
            min_count: Leave out windows with fewer readings than this, the
                margin included.
            max_count: Keep at most this many readings in a window, chosen at
                random. ``None`` keeps all.

        Returns:
            The windows that have enough readings.

        Raises:
            ValueError: If ``width`` is not positive, ``margin`` is negative,
                ``min_count`` or ``max_count`` is below 1, or no window has
                enough readings.
        """
        if not width > 0:
            raise ValueError(f"'width' must be positive, got {width}")
        if not margin >= 0:
            raise ValueError(f"'margin' must not be negative, got {margin}")
        if min_count < 1 or (max_count is not None and max_count < 1):
            raise ValueError(
                "'min_count' and 'max_count' must be at least 1, got "
                f"{min_count} and {max_count}"
            )
        dtype = jnp.result_type(places, jnp.float32)
        places_ = np.asarray(places, dtype=float)
        corner = places_.min(axis=0) if origin is None else np.asarray(origin, float)
        # squares whose margin can hold a reading, one more on every side
        extra = int(np.ceil(margin / width))
        first = np.floor((places_.min(axis=0) - corner) / width).astype(int) - extra
        last = np.floor((places_.max(axis=0) - corner) / width).astype(int) + extra
        axes = [np.arange(a, b + 1) for a, b in zip(first, last, strict=True)]
        cells = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        centres = corner + (cells.reshape(-1, corner.size) + 0.5) * width

        order = np.asarray(jr.permutation(key, places_.shape[0]))
        shuffled = places_[order]
        # the own square by its number, so that a reading on a border has one
        home = np.floor((shuffled - corner) / width).astype(int)
        kept, members = [], []
        for cell, centre in zip(cells.reshape(-1, corner.size), centres, strict=True):
            inside = (home == cell).all(axis=1)
            if margin > 0:
                away = np.abs(shuffled - centre).max(axis=1)
                inside |= away <= width / 2 + margin
            rows = order[inside]
            if rows.size >= min_count:
                kept.append(centre)
                members.append(rows[:max_count])
        if not kept:
            raise ValueError(f"no window has {min_count} readings")
        seats = max(rows.size for rows in members)
        index = np.stack([np.pad(rows, (0, seats - rows.size)) for rows in members])
        known = np.stack([np.arange(seats) < rows.size for rows in members])
        return cls(
            centres=jnp.asarray(np.stack(kept), dtype=dtype),
            index=jnp.asarray(index),
            known=jnp.asarray(known),
            width=float(width),
            margin=float(margin),
        )

    def mean(self, y: Float[Array, " N"]) -> Float[Array, " J"]:
        """Mean of the readings of each window, for `LocalGP`'s ``loc``."""
        y = jnp.asarray(y)
        taken = self.known.astype(y.dtype)
        return einx.sum("j [n]", y[self.index] * taken) / einx.sum("j [n]", taken)

    def weights(
        self, places: Float[Array, "Nt S"], *, fade: float | None = None
    ) -> Float[np.ndarray, "J Nt"]:
        r"""Weight of each window at each place, adding up to 1.

        Further than ``fade`` inside its square a window has weight 1. From
        there it falls smoothly to 0 at ``fade`` behind the border,

        $$
        w_j(x) \propto \prod_s \left( 1 - 3 u_s^2 + 2 u_s^3 \right), \qquad
        u_s = \operatorname{clip}\left( \frac{|x_s - c_{j,s}| - b / 2}{2 a}
        + \frac{1}{2}, 0, 1 \right),
        $$

        with $b$ the width of the square and $a$ = ``fade``.

        Args:
            places: Places on the map, a concrete array.
            fade: How far the weight reaches on each side of a border, at
                most half a width. ``None`` uses the margin, and 0 cuts: the
                window whose square holds the place has all the weight.

        Returns:
            The weights, a NumPy array. A place that no window reaches has
            only zeros.

        Raises:
            ValueError: If ``fade`` is negative or above half a width.
        """
        if fade is None:
            fade = min(self.margin, self.width / 2)
        if not 0 <= fade <= self.width / 2:
            raise ValueError(
                f"'fade' must be between 0 and half a width ({self.width / 2}), "
                f"got {fade}"
            )
        away = np.abs(np.asarray(places)[None] - np.asarray(self.centres)[:, None])
        if fade == 0:
            distance = away.max(axis=-1)
            home = distance.argmin(axis=0)
            # a place on the last border of the map still has a window
            inside = distance.min(axis=0) <= self.width / 2 * (1 + 1e-6)
            return (np.arange(len(away))[:, None] == home) * inside.astype(away.dtype)
        u = np.clip((away - self.width / 2) / (2 * fade) + 0.5, 0, 1)
        weights = (1 - u**2 * (3 - 2 * u)).prod(axis=-1)
        total = weights.sum(axis=0)
        return weights / np.where(total > 0, total, 1)


class LocalGP(eqx.Module):
    r"""One GP per window, for a map that is too large or too varied for one GP.

    Each window solves the exact GP on its own readings. With the same
    settings everywhere this approximates the GP on all readings, and the
    margin of the windows controls the error. With settings of its own per
    window (`fit`) it is a non-stationary model that no single stationary
    kernel can express.

    $$
    \tilde\mu(x) = \sum_j w_j(x) \mu_j(x), \qquad
    \tilde v(x) = \sum_j w_j(x) \left( v_j(x) + (\mu_j(x) - \tilde\mu(x))^2
    \right)
    $$

    is the map, with the weights of `Windows.weights`. It is a mean and a
    variance **per place**. The windows do not agree on one joint
    distribution, so `sample` raises, and a sum over the map has no variance.

    Attributes:
        kernel: A `pyrox_gp.Kernel` over the columns of ``X``. After `fit`,
            its parameters have a leading axis with one entry per window
            (``stacked=True``).
        X: Readings' inputs, shape ``(N, D)``. The first ``S`` columns are the
            place, as given to `Windows.tile`; the others are, say, the time.
            In float32, count them from the middle of the map: distances
            between large coordinates lose their digits.
        windows: The `Windows`, with concrete arrays: `predict` works out on
            the host which window answers where, so close over the `LocalGP`
            under ``jit`` instead of passing it as an argument.
        noise_var: Noise variance of a reading, one for all or one per window.
        loc: Prior mean, one for all or one per window (`Windows.mean`).
        solver: Any ``gaussx_linalg.AbstractSolverStrategy`` for the windows'
            systems. ``None`` is `gaussx_linalg.DenseSolver`.
        stacked: Whether ``kernel`` holds one set of parameters per window.
        jitter: Diagonal regularisation, added to the noise. ``None``,
            the default, is $10^{-6}$ in float64 and $10^{-4}$ in float32, times the
            mean diagonal of the kernel matrix.

    Examples:
        >>> import jax.numpy as jnp
        >>> import jax.random as jr
        >>> import kernellib as kl
        >>> import pyrox_gp as px
        >>> X = jr.uniform(jr.key(0), (300, 2), maxval=10.0)
        >>> y = jnp.sin(X[:, 0]) + 0.1 * jr.normal(jr.key(1), (300,))
        >>> windows = px.Windows.tile(X, 5.0, margin=1.0, key=jr.key(2))
        >>> local = px.LocalGP(kl.Matern(nu=1.5), X, windows, noise_var=0.01)
        >>> mean, variance = local.predict(y, jnp.array([[5.0, 5.0], [2.0, 8.0]]))
        >>> mean.shape
        (2,)

        Settings of its own for each window, then smoothed over the map:

        ```python
        local = local.fit(y).smooth_settings(reach=5.0)
        mean, variance = local.predict(y, X_star)
        ```
    """

    kernel: Kernel
    X: Float[Array, "N D"] = eqx.field(converter=jnp.asarray)
    windows: Windows
    noise_var: Float[Array, " J"] | Float[Array, ""] | float
    loc: Float[Array, " J"] | Float[Array, ""] | float = 0.0
    solver: AbstractSolverStrategy | None = None
    stacked: bool = eqx.field(static=True, default=False)
    jitter: float | None = None

    def _settings(self) -> tuple[Any, Any, Float[Array, " J"], Float[Array, " J"]]:
        """The kernel's arrays per window, its static part, the noise and mean."""
        count = self.windows.centres.shape[0]
        with composite_call_context(self.kernel):
            kernel = freeze_kernel(self.kernel)
        arrays, static = eqx.partition(kernel, eqx.is_inexact_array)
        dtype = self.X.dtype
        arrays = jax.tree.map(lambda leaf: leaf.astype(dtype), arrays)
        if not self.stacked:
            arrays = jax.tree.map(
                lambda leaf: jnp.broadcast_to(leaf, (count, *leaf.shape)), arrays
            )
        noise = jnp.broadcast_to(jnp.asarray(self.noise_var, dtype), (count,))
        loc = jnp.broadcast_to(jnp.asarray(self.loc, dtype), (count,))
        return arrays, static, noise, loc

    def _system(
        self,
        kernel: Kernel,
        noise: Float[Array, ""],
        rows: Int[Array, " n"],
        known: Bool[Array, " n"],
    ) -> lx.AbstractLinearOperator:
        """A_jj, where an empty seat is a row of the identity."""
        X = self.X[rows]
        identity = jnp.eye(X.shape[0], dtype=X.dtype)
        gram = kernel(X, X)
        # an empty seat holds row 0 of X, which may be far from this window
        diagonal = jnp.diagonal(gram)
        seated = jnp.sum(jnp.where(known, diagonal, 0.0))
        scale = seated / jnp.maximum(jnp.sum(known), 1)
        jitter = resolve_jitter(self.jitter, jnp.where(known, diagonal, scale))
        covariance = gram + (noise + jitter) * identity
        return masked_obs_covariance(
            lx.MatrixLinearOperator(covariance, lx.positive_semidefinite_tag), known
        )

    def _log_marginal(
        self,
        kernel: Kernel,
        noise: Float[Array, ""],
        loc: Float[Array, ""],
        y: Float[Array, " N"],
        rows: Int[Array, " n"],
        known: Bool[Array, " n"],
    ) -> Float[Array, ""]:
        """log N(y_j; m_j, A_jj), without the empty seats."""
        residual = jnp.where(known, y[rows] - loc, 0.0)
        value = log_marginal_likelihood(
            jnp.zeros_like(residual),
            self._system(kernel, noise, rows, known),
            residual,
            solver=_resolve_solver(self.solver),
        )
        # an empty seat is a standard normal at 0
        empty = jnp.sum(~known).astype(residual.dtype)
        return value + 0.5 * empty * jnp.log(2 * jnp.pi)

    def log_marginals(self, y: Float[Array, " N"]) -> Float[Array, " J"]:
        r"""Log marginal likelihood of each window's readings, $\log p(y_j)$.

        With a margin a reading counts in more than one window, so their sum
        is a composite likelihood, good for a fit and not for comparing two
        models.
        """
        y = jnp.asarray(y)
        arrays, static, noise, loc = self._settings()

        def one(job: Any) -> Float[Array, ""]:
            arrays_j, noise_j, loc_j, rows, known = job
            kernel = eqx.combine(arrays_j, static)
            return self._log_marginal(kernel, noise_j, loc_j, y, rows, known)

        return jax.lax.map(
            one, (arrays, noise, loc, self.windows.index, self.windows.known)
        )

    def fit(
        self,
        y: Float[Array, " N"],
        *,
        spread: float = 1.0,
        max_readings: int | None = 500,
        max_steps: int = 100,
        batch_size: int | None = None,
    ) -> LocalGP:
        r"""Give each window its own settings.

        $$
        \hat\theta_j = \arg\max_{\theta_j} \; \log \mathcal{N}(y_j; m_j,
        A_{jj}(\theta_j)) - \frac{\| \log \theta_j - \log \theta_0 \|^2}
        {2 s^2}
        $$

        $\theta_j$ holds every parameter array of the kernel and the noise
        variance, all positive, $\theta_0$ is their current value, and $s$ is
        ``spread``. The means ``loc`` stay as they are.

        Algorithm:
            1. Take the first ``max_readings`` seats of each window, a random
               part of its readings.
            2. Minimise from $\log \theta_0$ with optimistix's BFGS, all
               windows independently.

        Call it outside ``jit``: it checks the settings on the host and
        compiles the rest itself.

        Args:
            y: Readings, shape ``(N,)``.
            spread: Standard deviation $s$ of the prior on each logarithm. At
                1, a factor of 2.7 costs half a nat.
            max_readings: Readings per window that the fit looks at. A solve
                costs their number cubed, at every step.
            max_steps: BFGS steps. A window that has not converged by then
                keeps its last value.
            batch_size: Windows to fit at the same time, for a GPU or many
                cores. ``None`` takes one after the other.

        Returns:
            A `LocalGP` with one set of settings per window.

        Raises:
            ValueError: If ``spread`` is not positive, or a parameter of the
                kernel or the noise is not above 0.
        """
        if not spread > 0:
            raise ValueError(f"'spread' must be positive, got {spread}")
        y = jnp.asarray(y)
        arrays, static, noise, loc = self._settings()
        start = jax.tree.map(jnp.asarray, (arrays, noise))
        if any(np.any(np.asarray(leaf) <= 0) for leaf in jax.tree.leaves(start)):
            raise ValueError(
                "fit works on logarithms, so every parameter of the kernel and "
                "the noise variance must be above 0"
            )
        start = jax.tree.map(jnp.log, start)
        index = self.windows.index[:, :max_readings]
        known = self.windows.known[:, :max_readings]
        epsilon = float(jnp.finfo(self.X.dtype).eps) ** 0.5
        optimiser = optx.BFGS(rtol=epsilon, atol=epsilon)

        def one(job: Any) -> Any:
            start_j, loc_j, rows, taken = job
            origin, unravel = ravel_pytree(start_j)
            count = jnp.maximum(jnp.sum(taken), 1).astype(origin.dtype)

            def loss(u: Array, args: None) -> Array:
                del args
                arrays_j, noise_j = jax.tree.map(jnp.exp, unravel(u))
                score = self._log_marginal(
                    eqx.combine(arrays_j, static), noise_j, loc_j, y, rows, taken
                )
                prior = -0.5 * jnp.sum(((u - origin) / spread) ** 2)
                return -(score + prior) / count

            end = optx.minimise(
                loss, optimiser, origin, max_steps=max_steps, throw=False
            ).value
            end = jnp.where(jnp.all(jnp.isfinite(end)), end, origin)
            return jax.tree.map(jnp.exp, unravel(end))

        arrays, noise = jax.lax.map(
            one, (start, loc, index, known), batch_size=batch_size
        )
        return self._with_settings(arrays, static, noise, loc)

    def smooth_settings(self, reach: float) -> LocalGP:
        r"""Average the settings with those of the windows around.

        $$
        \log \theta_j \leftarrow \sum_k r_{jk} \log \theta_k, \qquad
        r_{jk} \propto \sqrt{N_k} \, \exp\left( -\frac{\| c_j - c_k \|^2}
        {2 \rho^2} \right)
        $$

        with $\rho$ = ``reach``. A window's own fit is noisy, and two
        neighbours with different settings disagree at their border even when
        they read the same readings.

        Args:
            reach: Width $\rho$ of the average, in the units of the places.
                About one window is a good start.

        Returns:
            A `LocalGP` with smooth settings. The means ``loc`` stay.

        Raises:
            ValueError: If ``reach`` is not positive.
        """
        if not reach > 0:
            raise ValueError(f"'reach' must be positive, got {reach}")
        arrays, static, noise, loc = self._settings()
        centres = self.windows.centres
        apart = einx.subtract("j s, k s -> j k s", centres, centres)
        counts = einx.sum("k [n]", self.windows.known.astype(centres.dtype))
        logits = -0.5 * einx.sum("j k [s]", (apart / reach) ** 2) + jnp.log(counts) / 2
        share = jax.nn.softmax(logits, axis=1)

        def average(leaf: Array) -> Array:
            smooth = einx.dot("j k, k ... -> j ...", share, jnp.log(leaf))
            return jnp.exp(smooth).astype(leaf.dtype)

        arrays, noise = jax.tree.map(average, (arrays, noise))
        return self._with_settings(arrays, static, noise, loc)

    def _with_settings(
        self,
        arrays: Any,
        static: Any,
        noise: Float[Array, " J"],
        loc: Float[Array, " J"],
    ) -> LocalGP:
        return LocalGP(
            kernel=eqx.combine(arrays, static),
            X=self.X,
            windows=self.windows,
            noise_var=noise,
            loc=loc,
            solver=self.solver,
            stacked=True,
            jitter=self.jitter,
        )

    def _predict_jobs(
        self,
        y: Float[Array, " N"],
        X_star: Float[Array, "Nt D"],
        places: Int[np.ndarray, "J g"],
        *,
        include_noise: bool = False,
    ) -> tuple[Float[Array, "J g"], Float[Array, "J g"]]:
        """Each window's mean and variance at its own rows of ``X_star``."""
        y, X_star = jnp.asarray(y), jnp.asarray(X_star)
        arrays, static, noise, loc = self._settings()
        solver = _resolve_solver(self.solver)

        def one(job: Any) -> tuple[Float[Array, " g"], Float[Array, " g"]]:
            arrays_j, noise_j, loc_j, rows, known, here = job
            kernel = eqx.combine(arrays_j, static)
            residual = jnp.where(known, y[rows] - loc_j, 0.0)
            system = self._system(kernel, noise_j, rows, known)
            cache = build_prediction_cache(system, residual, solver=solver)
            taken = known.astype(residual.dtype)
            cross = einx.multiply(
                "g n, n -> g n", kernel(X_star[here], self.X[rows]), taken
            )
            prior = kernel.diag(X_star[here])
            mean = loc_j + predict_mean(cache, cross)
            variance = predict_variance(cache, cross, prior, solver=solver)
            return mean, variance + noise_j if include_noise else variance

        windows = self.windows
        return jax.lax.map(
            one,
            (arrays, noise, loc, windows.index, windows.known, jnp.asarray(places)),
        )

    def predict_windows(
        self, y: Float[Array, " N"], X_star: Float[Array, "Nt D"]
    ) -> tuple[Float[Array, "J Nt"], Float[Array, "J Nt"]]:
        """Return what every window says about every place, near or far.

        These are the experts of ``gaussx.combine_experts``: tile without a
        margin, so that no reading counts twice, use one ``loc`` and one set
        of settings, and take ``loc`` off the means first.

        Args:
            y: Readings, shape ``(N,)``.
            X_star: Inputs on the map, shape ``(Nt, D)``.

        Returns:
            The mean and the variance (without the noise) of each window.
        """
        count = self.windows.centres.shape[0]
        everywhere = np.broadcast_to(
            np.arange(X_star.shape[0]), (count, X_star.shape[0])
        )
        return self._predict_jobs(y, X_star, everywhere)

    def predict(
        self,
        y: Float[Array, " N"],
        X_star: Float[Array, "Nt D"],
        *,
        fade: float | None = None,
        include_noise: bool = False,
    ) -> tuple[Float[Array, " Nt"], Float[Array, " Nt"]]:
        """Return the mean and the variance of the map, one place at a time.

        Each window only predicts the places where it has a weight.

        Args:
            y: Readings, shape ``(N,)``.
            X_star: Inputs on the map, shape ``(Nt, D)``, a concrete array.
            fade: Passed to `Windows.weights`: ``None`` fades over the margin
                and 0 cuts at the borders.
            include_noise: Add the noise variance, for a new reading rather
                than the latent function.

        Returns:
            The mean and variance, each of shape ``(Nt,)``. Both are NaN at a
            place that no window reaches.
        """
        size = self.windows.centres.shape[1]
        weights = self.windows.weights(X_star[:, :size], fade=fade)
        jobs = [np.flatnonzero(row) for row in weights]
        seats = max(1, *(job.size for job in jobs))
        here = np.stack([np.pad(job, (0, seats - job.size)) for job in jobs])
        taken = np.stack([np.arange(seats) < job.size for job in jobs])
        means, variances = self._predict_jobs(
            y, X_star, here, include_noise=include_noise
        )
        shares = jnp.asarray(
            np.take_along_axis(weights, here, axis=1) * taken, dtype=means.dtype
        )

        def gather(values: Float[Array, "J g"]) -> Float[Array, " Nt"]:
            return jnp.zeros(X_star.shape[0], means.dtype).at[here].add(values)

        mean = gather(shares * means)
        # the spread of the windows around the map, without a difference of squares
        spread = (means - mean[here]) ** 2
        variance = gather(shares * (variances + spread))
        reached = jnp.asarray(weights.sum(axis=0) > 0)
        return (
            jnp.where(reached, mean, jnp.nan),
            jnp.where(reached, variance, jnp.nan),
        )

    def sample(self, *args: Any, **kwargs: Any) -> Never:
        """Raise: the windows share no joint distribution to draw from.

        Raises:
            NotImplementedError: Always.
        """
        del args, kwargs
        raise NotImplementedError(
            "a LocalGP has a mean and a variance at each place, but no covariance "
            "between places: its windows give the same readings different "
            "distributions. For samples or totals use one GP on all readings "
            "(GPPrior), or a sparse one (SparseGPPrior)."
        )
