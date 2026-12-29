r"""Temporal GP observed through averages over time windows.

Many geophysical records are averages: a daily-mean mooring temperature, an
8-day chlorophyll composite. `WindowedMarkovGPPrior` conditions a Markov GP
on such averages exactly. The state of the SDE kernel is extended with one
running integral per sensor (`gaussx_infer.augment_with_integrals`), so an
average is a linear observation of the state at the end of its window, and
the whole model is a `pyrox_ssm.LinearGaussianSSMPrior`.

The method is that of Rubenzahl, Hattori, Särkkä et al., arXiv 2601.02527.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import equinox as eqx
import gaussx_infer
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
from gaussx_infer import SDEKernel
from jaxtyping import Array, Bool, Float, Int, PRNGKeyArray

from pyrox_ssm._lgssm import LinearGaussianSSMPrior
from pyrox_ssm._markov import (
    _build_dt_full,
    _is_stationary,
    _observation_mask,
    _sanitise,
)


# Gauss-Legendre rule on [-1, 1] for the average of the mean function. With 16
# nodes it is exact for polynomials up to degree 31.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


class _Chain(NamedTuple):
    """The steps of the state-space model and where each window sits on them.

    Attributes:
        times: Time of each step, ``(T,)``, sorted; steps may tie.
        start: Step at which each window opens, ``(N,)``.
        end: Step at which each window closes, ``(N,)``.
        extra: Step of each extra time, ``(E,)``.
    """

    times: Float[Array, " T"]
    start: Int[Array, " N"]
    end: Int[Array, " N"]
    extra: Int[Array, " E"]


def _concrete(name: str, x: Array) -> np.ndarray:
    """``x`` as a NumPy vector, or a `ValueError` if it is traced or not 1-D."""
    try:
        out = np.asarray(x)
    except jax.errors.TracerArrayConversionError as err:
        raise ValueError(
            f"{name} must be a concrete array: the order of the windows sets "
            "the structure of the model. Close over it instead of passing it "
            "through jit, vmap or grad."
        ) from err
    if out.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {out.shape!r}")
    return out


def _windows(
    starts: Array, ends: Array, dtype: np.dtype | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """The window edges as float vectors, checked to be finite and ordered.

    They are rounded to the dtype JAX will hold them in before the check, so
    with x64 off a window too narrow for float32 raises here.
    """
    a, b = _concrete("starts", starts), _concrete("ends", ends)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(
            "starts and ends must have the same non-zero length, got shapes "
            f"{a.shape!r} and {b.shape!r}"
        )
    if dtype is None:
        dtype = np.result_type(a, b)
        if not np.issubdtype(dtype, np.floating):
            dtype = np.dtype(float)
        dtype = jax.dtypes.canonicalize_dtype(dtype)
    a, b = a.astype(dtype), b.astype(dtype)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("starts and ends must be finite")
    if not (b > a).all():
        n = int(np.argmin(b > a))
        raise ValueError(
            f"every window must end after it starts; window {n} is "
            f"[{a[n]}, {b[n]}] in {a.dtype}. Measure time from a nearer origin "
            "if that is too coarse for the windows."
        )
    return a, b


def _unique_times(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sorted unique times and the index of each input among them.

    A time within two floating-point spacings of the first one of a group,
    such as 0.1 + 0.2 after 0.3, joins that group.
    """
    unique, index = np.unique(times, return_inverse=True)
    tolerance = 2 * np.spacing(np.abs(times).max())
    is_new = np.ones(unique.shape, dtype=bool)
    first = unique[0]
    for n in range(1, unique.size):
        is_new[n] = unique[n] - first > tolerance
        if is_new[n]:
            first = unique[n]
    return unique[is_new], (np.cumsum(is_new) - 1)[index]


def _disjoint_groups(starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Split windows into the fewest groups without an overlap inside a group.

    Taking the windows by start time, each goes to the first group whose last
    window has closed.
    """
    group = np.zeros(starts.shape, dtype=int)
    closes: list[float] = []
    for n in np.argsort(starts, kind="stable"):
        free = [g for g, close in enumerate(closes) if close <= starts[n]]
        if free:
            group[n] = free[0]
            closes[free[0]] = ends[n]
        else:
            group[n] = len(closes)
            closes.append(ends[n])
    return group


class WindowedMarkovGPPrior(eqx.Module):
    r"""Temporal GP prior observed through averages over time windows.

    Window $n$ belongs to sensor $s_n$ and covers $[a_n, b_n]$. With $f$ the
    zero-mean GP of ``sde_kernel`` and $\mu$ the mean function,

    $$
    y_n = \frac{1}{b_n - a_n} \int_{a_n}^{b_n} \big( \mu(t) + f(t) \big)\,
      \mathrm{d}t + \varepsilon_n, \qquad
    \varepsilon_n \sim \mathcal{N}(0, \sigma_{\varepsilon,n}^2).
    $$

    The state holds the $D_x$ numbers of the SDE and one running integral
    $z_s$ per sensor. The steps are the sorted unique window edges. A window
    that closes at a step is observed there as $z_{s_n} / (b_n - a_n)$, and
    then every window that opens there resets its $z_{s_n}$ to zero:

    ```
    time        t1      t2      t3      t4      t5
    sensor 1    |--y1---|--y2---|--y3---|--y4---|      daily means
    sensor 2    |-------------y5----------------|      composite
    z1          reset   y,reset y,reset y,reset y
    z2          reset     .       .       .     y
    ```

    The log marginal is exact, at $O(T (D_x + N_s)^3)$ cost for $T \le 2N$
    steps and $N_s$ sensors. With more than about ten sensors this is the
    wrong tool.

    The windows of one sensor may touch but not overlap, because each sensor
    has one integral. Give overlapping windows of one instrument two sensor
    indices.

    ``starts``, ``ends`` and ``sensor`` must be concrete when the prior is
    built, since their order sets the structure of the model; build a new
    prior to change them. The kernel, the noise and the observations may be
    traced, and a built prior can pass through ``jit``.

    Attributes:
        sde_kernel: Any `pyrox_ssm.SDEKernel`. Give a non-stationary one an
            initial covariance on the scale of the data: the smoother behind
            `condition` loses accuracy in the first steps after a diffuse
            one (see `gaussx_infer.bryson_frazier_smoother`). Gaps of any length
            work for a Matérn kernel and for sums of them; other kernels
            raise when a gap is thousands of their time scales long.
        starts: Window starts $a_n$, ``(N,)``, in any order.
        ends: Window ends $b_n$, ``(N,)``.
        sensor: Sensor index $s_n$ of each window, ``(N,)`` integers from
            zero. ``None`` puts all windows on one sensor.
        mean_fn: Optional mean function, mapping ``(M,)`` times to ``(M,)``
            values. Its average over a window uses a 16-point Gauss-Legendre
            rule, so it should be smooth within a window. Zero by default.
        parallel: Run the filter and the smoother as associative scans; see
            `pyrox_ssm.LinearGaussianSSMPrior`. Default ``False``.
        n_sensors: Number of sensors $N_s$, the largest index plus one.

    Examples:
        Four daily means and one 4-day composite of the same record:

        >>> import jax.numpy as jnp
        >>> from pyrox_ssm import MaternSDE, WindowedMarkovGPPrior
        >>> starts = jnp.array([0.0, 1.0, 2.0, 3.0, 0.0])
        >>> ends = jnp.array([1.0, 2.0, 3.0, 4.0, 4.0])
        >>> sensor = jnp.array([0, 0, 0, 0, 1])
        >>> sde = MaternSDE(variance=1.0, lengthscale=2.0, order=1)
        >>> prior = WindowedMarkovGPPrior(sde, starts, ends, sensor)
        >>> y = jnp.array([0.3, 0.5, 0.2, -0.1, 0.2])
        >>> noise = jnp.array([0.1, 0.01])  # one variance per sensor
        >>> prior.log_marginal(y, noise).shape
        ()
        >>> mean, var = prior.condition(y, noise).predict(jnp.linspace(0.0, 5.0, 11))
        >>> mean.shape, var.shape
        ((11,), (11,))
    """

    sde_kernel: SDEKernel
    starts: Float[Array, " N"]
    ends: Float[Array, " N"]
    sensor: Int[Array, " N"]
    mean_fn: Callable[[Float[Array, " M"]], Float[Array, " M"]] | None
    parallel: bool = eqx.field(static=True)
    n_sensors: int = eqx.field(static=True)
    _steps: _Chain

    def __init__(
        self,
        sde_kernel: SDEKernel,
        starts: Float[Array, " N"],
        ends: Float[Array, " N"],
        sensor: Int[Array, " N"] | None = None,
        mean_fn: Callable[[Float[Array, " M"]], Float[Array, " M"]] | None = None,
        parallel: bool = False,
    ) -> None:
        a, b = _windows(starts, ends)
        s = (
            np.zeros(a.shape, dtype=int)
            if sensor is None
            else _concrete("sensor", sensor)
        )
        if s.shape != a.shape or not np.issubdtype(s.dtype, np.integer) or s.min() < 0:
            raise ValueError(
                f"sensor must hold one non-negative integer per window, shape "
                f"{a.shape!r}, got shape {s.shape!r} and dtype {s.dtype}"
            )
        times, index = _unique_times(np.concatenate([a, b]))
        start, end = np.split(index, 2)
        if (start == end).any():
            raise ValueError("a window is too short to resolve at this precision")
        by_sensor = np.lexsort((start, s))
        overlaps = (np.diff(s[by_sensor]) == 0) & (
            end[by_sensor][:-1] > start[by_sensor][1:]
        )
        if overlaps.any():
            first = int(np.argmax(overlaps))
            n, m = by_sensor[first], by_sensor[first + 1]
            raise ValueError(
                f"windows {n} and {m} of sensor {s[n]} overlap; put them on "
                "two sensor indices"
            )
        self.sde_kernel = sde_kernel
        self.starts = jnp.asarray(a)
        self.ends = jnp.asarray(b)
        self.sensor = jnp.asarray(s)
        self.mean_fn = mean_fn
        self.parallel = parallel
        self.n_sensors = int(s.max()) + 1
        self._steps = _Chain(
            times=jnp.asarray(times),
            start=jnp.asarray(start),
            end=jnp.asarray(end),
            extra=jnp.zeros((0,), dtype=int),
        )

    def mean(self, times: Float[Array, " M"]) -> Float[Array, " M"]:
        """Evaluate the mean function at ``times``; zero by default."""
        if self.mean_fn is None:
            return jnp.zeros_like(times)
        return self.mean_fn(times)

    def window_mean(
        self, starts: Float[Array, " M"], ends: Float[Array, " M"]
    ) -> Float[Array, " M"]:
        r"""Average of the mean function over each window $[a, b]$."""
        if self.mean_fn is None:
            return jnp.zeros_like(starts)
        nodes = jnp.asarray(_NODES, dtype=starts.dtype)
        weights = jnp.asarray(_WEIGHTS, dtype=starts.dtype)
        # t = (a + b)/2 + u (b − a)/2 for the nodes u in [−1, 1]
        middle, half = 0.5 * (starts + ends), 0.5 * (ends - starts)
        times = middle[:, None] + half[:, None] * nodes
        values = self.mean_fn(times.reshape(-1)).reshape(times.shape)
        # (1 / (b − a)) ∫ μ(t) dt ≈ ½ ∑ w μ(t)
        return 0.5 * values @ weights

    def as_lgssm(
        self,
        noise_var: Float[Array, ...] | float,
        times: Float[Array, " S"] | None = None,
    ) -> LinearGaussianSSMPrior:
        r"""This prior as a `pyrox_ssm.LinearGaussianSSMPrior`.

        One step per unique window edge and one output per sensor. Output $s$
        of a step is the window of sensor $s$ that closes there; most entries
        have none, so filter it with the grid and mask of
        `observations_on_steps`. The reset of a window that opens at step
        $k - 1$ is folded into the next transition, $A_k D_{k-1}$, with
        $D_{k-1}$ a diagonal of ones and zeros.

        Args:
            noise_var: Noise variance: a scalar, one per sensor ``(N_s,)`` or
                one per window ``(N,)``. When $N_s = N$ it is read per sensor.
            times: Optional extra times ``(S,)``, each added as a step
                without observations.

        Returns:
            The `pyrox_ssm.LinearGaussianSSMPrior` with state dimension
            $D_x + N_s$, the integrals last.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_ssm import MaternSDE, WindowedMarkovGPPrior
            >>> prior = WindowedMarkovGPPrior(
            ...     MaternSDE(1.0, 2.0, order=1), jnp.arange(3.0), jnp.arange(3.0) + 1
            ... )
            >>> lgssm = prior.as_lgssm(0.1)
            >>> y, mask = prior.observations_on_steps(jnp.array([0.1, 0.4, 0.3]))
            >>> log_marg = lgssm.log_marginal(y, mask=mask)
        """
        return self._lgssm(noise_var, self._chain(times))

    def observations_on_steps(
        self,
        y: Float[Array, " N"],
        *,
        mask: Bool[Array, " N"] | None = None,
        times: Float[Array, " S"] | None = None,
    ) -> tuple[Float[Array, "T N_s"], Bool[Array, "T N_s"]]:
        """Lay one value per window out over the steps of `as_lgssm`.

        Args:
            y: Observations ``(N,)``; masked entries may be ``NaN``.
            mask: Optional ``(N,)`` mask, ``True`` where observed.
            times: The extra times given to `as_lgssm`, if any.

        Returns:
            The ``(T, N_s)`` observations, zero where there is none, and the
            ``(T, N_s)`` mask of the entries that are observed.
        """
        return self._on_steps(y, mask, self._chain(times))

    def log_marginal(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ...] | float,
        *,
        mask: Bool[Array, " N"] | None = None,
    ) -> Float[Array, ""]:
        r"""Marginal log-likelihood $\log p(y \mid \theta)$ of the averages.

        Args:
            y: Observations ``(N,)``, in the order of ``starts``; masked
                entries may be ``NaN``.
            noise_var: Noise variance: a scalar, one per sensor or one per
                window.
            mask: Optional ``(N,)`` mask, ``True`` where observed. Masking a
                window equals leaving it out.

        Returns:
            The scalar log marginal of the observed windows.
        """
        grid, observed = self._on_steps(y, mask, self._steps)
        return self._lgssm(noise_var, self._steps).log_marginal(grid, mask=observed)

    def condition(
        self,
        y: Float[Array, " N"],
        noise_var: Float[Array, ...] | float,
        *,
        mask: Bool[Array, " N"] | None = None,
    ) -> ConditionedWindowedMarkovGP:
        """Condition on the averages ``y``.

        Args:
            y: Observations ``(N,)``, in the order of ``starts``; masked
                entries may be ``NaN``.
            noise_var: Noise variance: a scalar, one per sensor or one per
                window.
            mask: Optional ``(N,)`` mask, ``True`` where observed.

        Returns:
            The `ConditionedWindowedMarkovGP`, holding ``y`` with its masked
            entries set to zero.
        """
        return ConditionedWindowedMarkovGP(
            prior=self,
            y=_sanitise(jnp.asarray(y), mask),
            noise_var=jnp.asarray(noise_var),
            log_marginal=self.log_marginal(y, noise_var, mask=mask),
            mask=None if mask is None else _observation_mask(mask, self.starts),
        )

    def _chain(self, extra: Float[Array, " E"] | None) -> _Chain:
        """The steps with ``extra`` times merged in, after any step they tie."""
        if extra is None:
            return self._steps
        times, start, end, _ = self._steps
        n_steps = times.shape[0]
        extra = jnp.asarray(extra, dtype=times.dtype)
        if not _is_stationary(self.sde_kernel):
            extra = eqx.error_if(
                extra,
                jnp.any(extra < times[0]),
                "a non-stationary kernel cannot go back before the first "
                "window: its initial covariance starts there.",
            )
        merged = jnp.concatenate([times, extra])
        order = jnp.argsort(merged, stable=True)
        position = jnp.argsort(order, stable=True)
        return _Chain(
            times=merged[order],
            start=position[start],
            end=position[end],
            extra=position[n_steps:],
        )

    def _on_steps(
        self,
        y: Float[Array, " N"],
        mask: Bool[Array, " N"] | None,
        chain: _Chain,
    ) -> tuple[Float[Array, "T N_s"], Bool[Array, "T N_s"]]:
        """Scatter ``y`` and ``mask`` to the step and sensor of each window."""
        y = jnp.asarray(y, dtype=jnp.result_type(y, 0.0))
        if y.shape != self.starts.shape:
            raise ValueError(
                f"y must have one value per window, shape {self.starts.shape!r}, "
                f"got {y.shape!r}"
            )
        observed = _observation_mask(mask, self.starts)
        shape = (chain.times.shape[0], self.n_sensors)
        at = (chain.end, self.sensor)
        return (
            jnp.zeros(shape, dtype=y.dtype).at[at].set(_sanitise(y, mask)),
            jnp.zeros(shape, dtype=bool).at[at].set(observed),
        )

    def _window_noise(self, noise_var: Float[Array, ...] | float) -> Float[Array, " N"]:
        """The noise variance of each window."""
        noise_var = jnp.asarray(noise_var)
        if noise_var.shape == (self.n_sensors,):
            return noise_var[self.sensor]
        if noise_var.shape in ((), self.starts.shape):
            return jnp.broadcast_to(noise_var, self.starts.shape)
        raise ValueError(
            f"noise_var must be a scalar, one value per sensor "
            f"({self.n_sensors},) or one per window {self.starts.shape!r}, "
            f"got shape {noise_var.shape!r}"
        )

    def _lgssm(
        self,
        noise_var: Float[Array, ...] | float,
        chain: _Chain,
        extra_reset: Bool[Array, " T"] | None = None,
    ) -> LinearGaussianSSMPrior:
        """The state-space model over ``chain``.

        ``extra_reset`` adds one more integral, last in the state, which is
        never observed and is reset after the steps it marks.
        """
        n_steps = chain.times.shape[0]
        reset = (
            jnp.zeros((n_steps, self.n_sensors), dtype=bool)
            .at[chain.start, self.sensor]
            .set(True)
        )
        if extra_reset is not None:
            reset = jnp.concatenate([reset, extra_reset[:, None]], axis=1)
        sde = gaussx_infer.augment_with_integrals(self.sde_kernel, reset.shape[1])
        transition, process_noise = sde.discretise_sequence(_build_dt_full(chain.times))
        size = self.sde_kernel.state_dim
        # D_k−1: one for the SDE state, zero for an integral reset at k − 1
        keep = jnp.pad(~reset[:-1], ((1, 0), (size, 0)), constant_values=True)
        # Ã_k = A_k D_k−1
        transition = transition * keep[:, None, :]

        width = self.ends - self.starts
        # y_n = z_s / (b − a) on output s
        obs_model = (
            jnp.zeros((n_steps, self.n_sensors, transition.shape[-1]), width.dtype)
            .at[chain.end, self.sensor, size + self.sensor]
            .set(1.0 / width)
        )
        noise = self._window_noise(noise_var)
        # Outputs without a window are masked; their unit variance is unused.
        obs_noise = (
            jnp.broadcast_to(
                jnp.eye(self.n_sensors, dtype=jnp.result_type(noise, width)),
                (n_steps, self.n_sensors, self.n_sensors),
            )
            .at[chain.end, self.sensor, self.sensor]
            .set(noise)
        )
        offset = (
            jnp.zeros((n_steps, self.n_sensors), dtype=width.dtype)
            .at[chain.end, self.sensor]
            .set(self.window_mean(self.starts, self.ends))
        )
        init_cov = sde.initial_covariance()
        return LinearGaussianSSMPrior(
            transition=transition,
            obs_model=obs_model,
            process_noise=process_noise,
            obs_noise=obs_noise,
            init_mean=jnp.zeros(init_cov.shape[0], dtype=init_cov.dtype),
            init_cov=init_cov,
            obs_offset=offset,
            parallel=self.parallel,
        )


class ConditionedWindowedMarkovGP(eqx.Module):
    r"""A `WindowedMarkovGPPrior` conditioned on averages.

    `predict` gives the process at any times and `predict_windows` its
    average over any windows. Both run the filter and
    `gaussx_infer.bryson_frazier_smoother` again with the test times merged
    into the steps. The usual RTS smoother fails here: sensors whose windows
    open together have equal integrals, which makes the predicted covariance
    singular.

    Attributes:
        prior: The originating `WindowedMarkovGPPrior`.
        y: Observations ``(N,)``, with masked entries set to zero.
        noise_var: Noise variance the posterior was conditioned on.
        log_marginal: Scalar $\log p(y \mid \theta)$.
        mask: The ``(N,)`` observation mask, or ``None``.
    """

    prior: WindowedMarkovGPPrior
    y: Float[Array, " N"]
    noise_var: Float[Array, ...]
    log_marginal: Float[Array, ""]
    mask: Bool[Array, " N"] | None = None

    def _smooth(
        self, chain: _Chain, extra_reset: Bool[Array, " T"] | None = None
    ) -> tuple[Float[Array, "T D"], Float[Array, "T D D"]]:
        """Smoothed moments of the state on every step of ``chain``."""
        lgssm = self.prior._lgssm(self.noise_var, chain, extra_reset)
        y, observed = self.prior._on_steps(self.y, self.mask, chain)
        return gaussx_infer.bryson_frazier_smoother(
            lgssm.filter(y, mask=observed),
            lgssm.transition,
            lgssm.obs_model,
            lgssm.obs_noise,
            lgssm._residual(y),
            mask=observed,
            parallel=lgssm.parallel,
        )

    def predict(
        self, times: Float[Array, " S"]
    ) -> tuple[Float[Array, " S"], Float[Array, " S"]]:
        r"""Mean and variance of $\mu(t) + f(t)$ given the averages.

        Args:
            times: Test times ``(S,)``, in any order, inside or outside the
                windows. With a non-stationary kernel, a time before the
                first window raises.

        Returns:
            ``(mean, var)``, each ``(S,)``, without observation noise.

        Examples:
            >>> import jax.numpy as jnp
            >>> from pyrox_ssm import MaternSDE, WindowedMarkovGPPrior
            >>> prior = WindowedMarkovGPPrior(
            ...     MaternSDE(1.0, 2.0, order=1), jnp.arange(3.0), jnp.arange(3.0) + 1
            ... )
            >>> cond = prior.condition(jnp.array([0.1, 0.4, 0.3]), 0.01)
            >>> mean, var = cond.predict(jnp.array([0.5, 4.0]))
        """
        times = jnp.asarray(times, dtype=jnp.result_type(times, 0.0))
        chain = self.prior._chain(times)
        means, covs = self._smooth(chain)
        size = self.prior.sde_kernel.state_dim
        h = self.prior.sde_kernel.sde_params().H[0]
        # E[f] = h m and Var[f] = h P hᵀ
        mean = means[chain.extra, :size] @ h
        var = covs[chain.extra, :size, :size] @ h @ h
        return mean + self.prior.mean(times), var

    def sample(
        self, key: PRNGKeyArray, times: Float[Array, " S"], n_paths: int = 1
    ) -> Float[Array, "P S"]:
        r"""Joint draws of $\mu(t) + f(t)$ given the averages.

        Matheron's rule: a path $\tilde f$ and its noisy averages
        $\tilde{\mathbf{y}}$ are drawn from the prior, and the smoother's mean
        for the difference of the averages corrects it,

        $$
        f(t) = \tilde f(t)
          + \mathbb{E}[f(t) \mid \mathbf{y} - \tilde{\mathbf{y}}].
        $$

        The rule needs no inverse of a predicted covariance, which backward
        sampling does and which is singular where two windows open together.
        Each draw is a whole path, so a maximum or a total over several times
        gets its joint uncertainty, and the per-time moments converge to
        `predict`'s.

        Args:
            key: PRNG key.
            times: Test times ``(S,)``, in any order, inside or outside the
                windows. With a non-stationary kernel, a time before the
                first window raises.
            n_paths: Number of joint draws $P$.

        Returns:
            The paths, shaped ``(P, S)``, without observation noise.

        Examples:
            The warmest moment of three days known by their means:

            >>> import jax.numpy as jnp
            >>> import jax.random as jr
            >>> from pyrox_ssm import MaternSDE, WindowedMarkovGPPrior
            >>> prior = WindowedMarkovGPPrior(
            ...     MaternSDE(1.0, 2.0, order=1), jnp.arange(3.0), jnp.arange(3.0) + 1
            ... )
            >>> cond = prior.condition(jnp.array([0.1, 0.4, 0.3]), 0.01)
            >>> paths = cond.sample(jr.key(0), jnp.linspace(0.0, 3.0, 13), n_paths=8)
            >>> paths.max(axis=1).shape
            (8,)
        """
        times = jnp.asarray(times, dtype=jnp.result_type(times, 0.0))
        chain = self.prior._chain(times)
        lgssm = self.prior._lgssm(self.noise_var, chain)
        y, observed = self.prior._on_steps(self.y, self.mask, chain)
        # (x̃, ỹ) from the prior; ỹ holds the offset, which the residual drops
        states, y_prior = lgssm.sample(key, n_paths)
        # The filter subtracts the model's offset, so a residual needs it back.
        offset = y - lgssm._residual(y)

        def correction(y_draw: Float[Array, "T N_s"]) -> Float[Array, "T D"]:
            gap = jnp.where(observed, y - y_draw, 0.0)
            means, _ = gaussx_infer.bryson_frazier_smoother(
                lgssm.filter(gap + offset, mask=observed),
                lgssm.transition,
                lgssm.obs_model,
                lgssm.obs_noise,
                gap,
                mask=observed,
                parallel=lgssm.parallel,
            )
            return means

        states = states + jax.vmap(correction)(y_prior)
        size = self.prior.sde_kernel.state_dim
        h = self.prior.sde_kernel.sde_params().H[0]
        return states[:, chain.extra, :size] @ h + self.prior.mean(times)

    def predict_windows(
        self, starts: Float[Array, " S"], ends: Float[Array, " S"]
    ) -> tuple[Float[Array, " S"], Float[Array, " S"]]:
        r"""Mean and variance of the average over each window $[a, b]$.

        The windows may overlap each other and the observed ones. They are
        split into groups without an overlap, and each group takes one pass
        of the filter and smoother with one more integral, so the cost grows
        with the largest number of test windows open at one time.

        Args:
            starts: Window starts ``(S,)``, concrete (not traced). With a
                non-stationary kernel, one before the first observed window
                raises.
            ends: Window ends ``(S,)``, concrete.

        Returns:
            ``(mean, var)``, each ``(S,)``, without observation noise.

        Examples:
            Weekly means, one starting every day, from daily ones:

            >>> import jax.numpy as jnp
            >>> from pyrox_ssm import MaternSDE, WindowedMarkovGPPrior
            >>> days = jnp.arange(30.0)
            >>> prior = WindowedMarkovGPPrior(
            ...     MaternSDE(1.0, 5.0, order=1), days, days + 1
            ... )
            >>> cond = prior.condition(jnp.sin(days / 5), 0.01)
            >>> mean, var = cond.predict_windows(days[:-6], days[:-6] + 7)
            >>> mean.shape
            (24,)
        """
        a, b = _windows(starts, ends, self.prior.starts.dtype)
        groups = _disjoint_groups(a, b)
        n_groups = int(groups.max()) + 1
        group = jnp.asarray(groups)
        a, b = jnp.asarray(a), jnp.asarray(b)
        # Ends first, so a window that closes where the next one of its group
        # opens is read before the reset.
        chain = self.prior._chain(jnp.concatenate([b, a]))
        close, open_ = jnp.split(chain.extra, 2)
        n_steps = chain.times.shape[0]

        def one_group(g: Int[Array, ""]) -> tuple[Array, Array]:
            reset = jnp.zeros((n_steps,), dtype=bool).at[open_].set(group == g)
            means, covs = self._smooth(chain, reset)
            return means[close, -1], covs[close, -1, -1]

        integral, variance = jax.lax.map(one_group, jnp.arange(n_groups))
        rows = jnp.arange(a.shape[0])
        width = b - a
        # z / (b − a), from the pass of the window's own group
        mean = integral[group, rows] / width
        var = variance[group, rows] / width**2
        return mean + self.prior.window_mean(a, b), var


def windowed_markov_gp_factor(
    name: str,
    prior: WindowedMarkovGPPrior,
    y: Float[Array, " N"],
    noise_var: Float[Array, ...] | float,
    *,
    mask: Bool[Array, " N"] | None = None,
) -> None:
    r"""Register the log marginal of averaged observations with NumPyro.

    Adds ``numpyro.factor(name, prior.log_marginal(y, noise_var, mask=mask))``,
    the exact $\log p(y \mid \theta)$ with the latent process integrated out.
    Registers the one site ``name``.

    Args:
        name: The factor site name.
        prior: The `WindowedMarkovGPPrior`.
        y: Observations ``(N,)``; masked entries may be ``NaN``.
        noise_var: Noise variance: a scalar, one per sensor or one per window.
        mask: Optional ``(N,)`` mask, ``True`` where observed.

    Examples:
        >>> import jax.numpy as jnp
        >>> import numpyro
        >>> import numpyro.distributions as dist
        >>> import pyrox_ssm as pss
        >>> starts = jnp.array([0.0, 1.0, 2.0, 0.0])
        >>> ends = jnp.array([1.0, 2.0, 3.0, 3.0])
        >>> sensor = jnp.array([0, 0, 0, 1])
        >>> def model(y):
        ...     ell = numpyro.sample("lengthscale", dist.LogNormal(1.5, 0.5))
        ...     var = numpyro.sample("variance", dist.HalfNormal(1.0))
        ...     noise = numpyro.sample("noise", dist.HalfNormal(0.1).expand([2]))
        ...     sde = pss.MaternSDE(var, ell, order=1)
        ...     prior = pss.WindowedMarkovGPPrior(sde, starts, ends, sensor)
        ...     pss.windowed_markov_gp_factor("y", prior, y, noise)
        >>> trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 0)).get_trace(
        ...     jnp.array([0.1, 0.4, 0.3, 0.2])
        ... )
        >>> sorted(trace)
        ['lengthscale', 'noise', 'variance', 'y']
    """
    numpyro.factor(name, prior.log_marginal(y, noise_var, mask=mask))
