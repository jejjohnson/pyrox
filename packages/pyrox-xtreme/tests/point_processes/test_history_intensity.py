"""Point processes whose intensity a state reads from the event history (pyrox#645)."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pyrox_xtreme.point_processes import constant_retention
from pyrox_xtreme.point_processes.operators import (
    ExponentialHawkes,
    HistoryIntensityProcess,
    ThinningProcess,
)
from pyrox_xtreme.point_processes.primitives import (
    exp_hawkes_cumulative_intensity,
    exp_hawkes_intensity,
    exp_hawkes_log_prob,
    history_intensity_log_prob,
)


TIMES = jnp.array([0.7, 1.1, 1.3, 4.0, 7.5, 7.6])
MASK = jnp.ones(6, bool)
T = 10.0
MU, ALPHA, BETA = 0.3, 0.8, 1.2
RTOL = 1e-8 if jnp.zeros(()).dtype == jnp.float64 else 2e-5


def hawkes(mu=MU, alpha=ALPHA, beta=BETA, **kwargs) -> HistoryIntensityProcess:
    """The exponential Hawkes process as a state of one number."""
    return HistoryIntensityProcess(
        init_state=0.0,
        update=lambda s, gap, mark: s * jnp.exp(-beta * gap) + alpha,
        state_intensity=lambda s, tau: mu + s * jnp.exp(-beta * tau),
        observation_window=T,
        lambda_max=lambda s: mu + s,
        **kwargs,
    )


class Reader(eqx.Module):
    """A recurrent cell that reads gaps and marks, and a rate that decays."""

    cell: eqx.nn.GRUCell
    out: eqx.nn.Linear

    def __init__(self, key):
        a, b = jax.random.split(key)
        self.cell = eqx.nn.GRUCell(2, 4, key=a)
        self.out = eqx.nn.Linear(4, 3, key=b)

    def update(self, state, gap, mark):
        mark = jnp.zeros(()) if mark is None else mark
        return self.cell(jnp.stack([jnp.log1p(gap), mark]), state)

    def rate(self, state, tau):
        ground, jump, decay = jnp.exp(self.out(state))
        return ground + jump * jnp.exp(-decay * tau)

    def log_prob(self, times, mask, marks=None):
        return history_intensity_log_prob(
            times, mask, T, jnp.zeros(4), self.update, self.rate, marks=marks
        )


def test_the_hawkes_state_gives_the_hawkes_process() -> None:
    process, args = hawkes(), (TIMES, MASK)
    want = exp_hawkes_log_prob(*args, T, MU, ALPHA, BETA)
    np.testing.assert_allclose(process.log_prob(*args), want, rtol=RTOL)
    t = jnp.array([0.0, 0.5, 0.7, 1.2, 4.0, 6.0, 10.0])
    np.testing.assert_allclose(
        process.intensity(t, *args),
        exp_hawkes_intensity(t, *args, MU, ALPHA, BETA),
        rtol=10 * RTOL,
    )
    np.testing.assert_allclose(
        process.cumulative_intensity(t, *args),
        exp_hawkes_cumulative_intensity(t, *args, MU, ALPHA, BETA),
        rtol=10 * RTOL,
    )
    ours = process.goodness_of_fit(*args)
    theirs = ExponentialHawkes(MU, ALPHA, BETA, T).goodness_of_fit(*args)
    np.testing.assert_allclose(ours.residuals, theirs.residuals, rtol=100 * RTOL)


@pytest.mark.parametrize("n", [0, 1, 6])
def test_a_constant_intensity_is_a_poisson_process(n: int) -> None:
    got = history_intensity_log_prob(
        TIMES[:n],
        MASK[:n],
        T,
        0.0,
        lambda s, gap, mark: s,
        lambda s, tau: jnp.full_like(tau, 0.4),
    )
    np.testing.assert_allclose(got, n * np.log(0.4) - 0.4 * T, rtol=RTOL)


def test_padded_slots_add_nothing_wherever_they_stand() -> None:
    reader = Reader(jax.random.key(0))
    marks = jnp.array([0.1, -0.4, 0.3, 1.0, 0.2, -1.0])
    value = eqx.filter_value_and_grad(lambda r, *a: r.log_prob(*a))
    want, want_grad = value(reader, TIMES, MASK, marks)
    at = jnp.array([0, 1, 3, 4, 5, 7])
    for filler in (0.0, T, 5.0):
        times = jnp.full(9, filler).at[at].set(TIMES)
        mask = jnp.zeros(9, bool).at[at].set(True)
        wide = jnp.full(9, 7.0).at[at].set(marks)
        got, got_grad = value(reader, times, mask, wide)
        np.testing.assert_allclose(got, want, rtol=1e-5)
        for a, b in zip(
            jax.tree.leaves(got_grad), jax.tree.leaves(want_grad), strict=True
        ):
            np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5)


def test_the_marks_reach_the_state() -> None:
    reader = Reader(jax.random.key(1))
    a = reader.log_prob(TIMES, MASK, jnp.zeros(6))
    np.testing.assert_allclose(a, reader.log_prob(TIMES, MASK), rtol=1e-6)
    assert abs(a - reader.log_prob(TIMES, MASK, jnp.ones(6))) > 1e-3


def test_the_gradient_matches_finite_differences() -> None:
    with jax.enable_x64(True):
        reader = Reader(jax.random.key(2))
        reader = jax.tree.map(lambda leaf: leaf.astype(jnp.float64), reader)
        flat, back = jax.flatten_util.ravel_pytree(reader)
        times = jnp.asarray(np.asarray(TIMES), jnp.float64)

        def f(q):
            return back(q).log_prob(times, MASK)

        way = jax.random.normal(jax.random.key(3), flat.shape, jnp.float64)
        step = 1e-5
        want = (f(flat + step * way) - f(flat - step * way)) / (2 * step)
        np.testing.assert_allclose(jax.grad(f)(flat) @ way, want, rtol=1e-6)


@pytest.mark.parametrize("n", [0, 2])
def test_padded_slots_cannot_make_a_gradient_nan(n: int) -> None:
    """`update` and `intensity` that are singular at a gap or a mark of zero."""
    mask = jnp.arange(4) < n
    times = jnp.where(mask, jnp.array([1.0, 2.5, 0.0, 0.0]), T)
    marks = jnp.where(mask, 2.0, 0.0)

    def f(w):
        return history_intensity_log_prob(
            times,
            mask,
            T,
            0.0,
            lambda s, gap, mark: jnp.tanh(w * jnp.log(gap) + s + w * jnp.log(mark)),
            lambda s, tau: jnp.exp(s) * w * tau ** (w - 1),
            marks=marks,
        )

    assert bool(jnp.isfinite(jax.grad(f)(0.7)))


def test_an_integer_start_does_not_truncate_the_state() -> None:
    process = eqx.tree_at(lambda p: p.init_state, hawkes(), jnp.array(0))
    np.testing.assert_allclose(
        process.log_prob(TIMES, MASK), hawkes().log_prob(TIMES, MASK), rtol=1e-6
    )


def test_a_closed_form_integral_is_exact_for_a_fast_decay() -> None:
    beta = 200.0
    process = hawkes(
        alpha=100.0,
        beta=beta,
        state_integral=lambda s, tau: MU * tau - s * jnp.expm1(-beta * tau) / beta,
    )
    want = exp_hawkes_log_prob(TIMES, MASK, T, MU, 100.0, beta)
    np.testing.assert_allclose(process.log_prob(TIMES, MASK), want, rtol=1e-4)


def test_jit_and_vmap_agree_with_a_loop() -> None:
    reader = Reader(jax.random.key(4))
    times = jnp.stack([TIMES, TIMES + 0.5, 0.9 * TIMES])
    mask = jnp.stack([MASK, MASK.at[-1].set(False), MASK])
    loop = jnp.stack([reader.log_prob(*a) for a in zip(times, mask, strict=True)])
    batch = jax.jit(jax.vmap(lambda t, m: reader.log_prob(t, m)))(times, mask)
    np.testing.assert_allclose(batch, loop, rtol=1e-5)


def test_a_thinning_process_takes_it_as_a_base() -> None:
    keep = constant_retention(0.6)
    ours = ThinningProcess(hawkes(), keep, T).log_prob(TIMES, MASK)
    base = ExponentialHawkes(MU, ALPHA, BETA, T)
    want = ThinningProcess(base, keep, T).log_prob(TIMES, MASK)
    np.testing.assert_allclose(ours, want, rtol=1e-4)


def test_a_thinning_process_passes_the_marks_on() -> None:
    """A retention p gives log p for each event and p of the compensator."""
    marks, keep = jnp.array([3.0, 2.0, 4.0, 1.0, 0.5, 2.0]), 0.6
    base = HistoryIntensityProcess(
        init_state=0.0,
        update=lambda s, gap, mark: s * jnp.exp(-BETA * gap) + mark,
        state_intensity=lambda s, tau: MU + s * jnp.exp(-BETA * tau),
        observation_window=T,
    )
    full = base.cumulative_intensity(T, TIMES, MASK, marks)
    want = base.log_prob(TIMES, MASK, marks) + 6 * np.log(keep) + (1 - keep) * full
    got = ThinningProcess(
        base, constant_retention(keep), T, n_integration_points=20_000
    ).log_prob(TIMES, MASK, marks)
    np.testing.assert_allclose(got, want, rtol=1e-3)


def test_a_sample_needs_a_bound() -> None:
    process = eqx.tree_at(
        lambda p: p.lambda_max, hawkes(), None, is_leaf=lambda x: x is None
    )
    with pytest.raises(ValueError, match="lambda_max"):
        process.sample(jax.random.key(0), 16)


@pytest.mark.slow
def test_a_sample_is_padded_with_the_window() -> None:
    times, mask, _ = hawkes().sample(jax.random.key(0), 64)
    n = int(mask.sum())
    assert 0 < n < 64
    assert bool(mask[:n].all())
    assert bool((jnp.diff(times[:n]) > 0).all())
    assert bool((times[n:] == T).all())


@pytest.mark.slow
def test_samples_pass_the_time_rescaling_test() -> None:
    """KS at the 5 % level: 10 of 200 should fail, with sd √(200·0.05·0.95) ≈ 3."""
    process = HistoryIntensityProcess(
        init_state=0.0,
        update=lambda s, gap, mark: s * jnp.exp(-BETA * gap) + ALPHA,
        state_intensity=lambda s, tau: MU + s * jnp.exp(-BETA * tau),
        observation_window=60.0,
        lambda_max=lambda s: MU + s,
    )
    size = 320  # a record has 53 events on average, and the longest of 200 about 180

    def one(key):
        times, mask, _ = process.sample(key, size, 4 * size)
        fit = process.goodness_of_fit(times, mask)
        return fit.ks_statistic, mask.sum()

    ks, n = jax.lax.map(one, jax.random.split(jax.random.key(0), 200), batch_size=50)
    assert int(n.max()) < size
    failed = int((ks * jnp.sqrt(n) > 1.358).sum())
    assert failed <= 20
