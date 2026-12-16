"""OnOffRateSource and panel_forward_filter: an on–off source seen at overpasses.

The oracles are the brute-force sum over every hidden path (in float64, in a
subprocess, so this session's x64 flag never changes), the long-gap limit where
overpasses become independent draws from π, the two-state chain of
:class:`MarkovModulatedPoisson`, and a NUTS recovery of the duty cycle from
simulated records (slow).
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from numpyro.infer import init_to_median
from numpyro.infer.hmc import hmc
from numpyro.infer.util import initialize_model
from pyrox_xtreme.point_processes import OnOffRateSource
from pyrox_xtreme.point_processes.operators import MarkovModulatedPoisson
from pyrox_xtreme.point_processes.primitives import panel_forward_filter


# The source of jejjohnson/pyrox#627: on 2 days in 20, three held levels.
A, B = 1 / 18, 1 / 2
LEVEL_PROBS = (0.5, 0.3, 0.2)
LEVELS_KG_H = (500.0, 1500.0, 4000.0)


def make_source(a=A, b=B, w=LEVEL_PROBS, q=LEVELS_KG_H) -> OnOffRateSource:
    return OnOffRateSource(a, b, jnp.asarray(w), jnp.asarray(q))


def numpy_generator(a, b, w) -> np.ndarray:
    """G in float64, built from the parameters (the test's oracle)."""
    w = np.asarray(w, dtype=np.float64)
    g = np.zeros((w.size + 1, w.size + 1))
    g[0, 1:] = a * w
    g[1:, 0] = b
    return g - np.diag(g.sum(axis=1))


def eps() -> float:
    """Machine epsilon of the session's default float (float32 in CI)."""
    return float(jnp.finfo(jnp.zeros(()).dtype).eps)


def random_record(key, n, n_states, revisit=2.5):
    """Overpass times with jittered gaps and positive observation vectors."""
    k_gap, k_obs = jr.split(key)
    gaps = revisit * jr.uniform(k_gap, (n,), minval=0.5, maxval=1.5)
    times = jnp.cumsum(gaps)
    obs = jr.uniform(k_obs, (n, n_states), minval=0.05, maxval=1.0)
    return times, obs


class TestStructure:
    def test_generator_rows(self):
        source = make_source()
        g = np.asarray(source.generator())
        a, w = A, np.asarray(LEVEL_PROBS)
        np.testing.assert_allclose(g[0, 1:], a * w, rtol=1e-6)
        np.testing.assert_allclose(g[1:, 0], B, rtol=1e-6)
        np.testing.assert_allclose(g[1:, 1:], -B * np.eye(3), atol=0.0)
        np.testing.assert_allclose(g.sum(axis=1), 0.0, atol=10 * eps())

    def test_stationary_distribution_is_left_null_vector(self):
        source = make_source()
        pi = source.stationary_state_probs()
        np.testing.assert_allclose(pi @ source.generator(), 0.0, atol=10 * eps())
        np.testing.assert_allclose(float(pi.sum()), 1.0, rtol=10 * eps())
        np.testing.assert_allclose(
            float(source.emitting_fraction()), A / (A + B), rtol=10 * eps()
        )

    def test_mean_rate_while_on(self):
        expected = float(np.dot(LEVEL_PROBS, LEVELS_KG_H))  # 1500 kg/h
        np.testing.assert_allclose(
            float(make_source().mean_rate_kg_h()), expected, rtol=10 * eps()
        )

    def test_single_level_matches_markov_modulated_poisson(self):
        source = make_source(w=(1.0,), q=(800.0,))
        mmpp = MarkovModulatedPoisson(A, B, 5.0, 365.0)
        tol = 10 * eps()
        np.testing.assert_allclose(source.generator(), mmpp.generator(), atol=tol)
        np.testing.assert_allclose(
            source.emitting_fraction(), mmpp.emitting_fraction(), rtol=tol
        )
        np.testing.assert_allclose(
            source.stationary_state_probs(), mmpp.stationary_state_probs(), rtol=tol
        )

    @pytest.mark.parametrize("lag", [0.0, 0.01, 2.5, 30.0, 2000.0])
    def test_transition_matrix_is_the_matrix_exponential(self, lag):
        from scipy.linalg import expm

        source = make_source()
        # The float64 generator from the parameters themselves: a float32 G
        # cast up has rows that miss zero by an ulp, which expm amplifies.
        ref = expm(numpy_generator(A, B, LEVEL_PROBS) * lag)
        got = np.asarray(source.transition_matrix(lag))
        np.testing.assert_allclose(got, ref, atol=10 * eps())
        np.testing.assert_allclose(got.sum(axis=1), 1.0, atol=10 * eps())

    def test_integer_parameters_work_in_floating_point(self):
        source = OnOffRateSource(1, 2, [1], [800])
        assert jnp.issubdtype(source.generator().dtype, jnp.floating)
        ref = make_source(1.0, 2.0, (1.0,), (800.0,))
        np.testing.assert_allclose(
            source.transition_matrix(0.5), ref.transition_matrix(0.5)
        )
        np.testing.assert_allclose(
            source.stationary_state_probs(), [2 / 3, 1 / 3], rtol=10 * eps()
        )

    def test_rejects_mismatched_levels(self):
        with pytest.raises(ValueError, match="one length S"):
            OnOffRateSource(A, B, jnp.array([0.5, 0.5]), jnp.array([1.0, 2.0, 3.0]))


def brute_force_log_prob(generator, initial, times, obs):
    """log Σ over every hidden path of φ₀[z₁] ∏ P(Δt)[z, z'] ∏ e_k[z_k], float64."""
    from itertools import product

    from scipy.linalg import expm

    generator = np.asarray(generator, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    n, m = obs.shape
    steps = [expm(generator * dt) for dt in np.diff(times)]
    total = 0.0
    for path in product(range(m), repeat=n):
        p = initial[path[0]] * obs[0, path[0]]
        for k in range(1, n):
            p *= steps[k - 1][path[k - 1], path[k]] * obs[k, path[k]]
        total += p
    return np.log(total)


class TestPanelForwardFilter:
    def test_general_chain_matches_brute_force(self):
        """The expm path, on a dense three-state chain with no structure."""
        generator = np.array([[-0.7, 0.4, 0.3], [0.2, -0.5, 0.3], [0.6, 0.1, -0.7]])
        initial = jnp.array([0.2, 0.5, 0.3])
        times, obs = random_record(jr.key(10), 4, 3, revisit=1.0)
        log_prob, states = panel_forward_filter(
            jnp.asarray(generator), initial, times, obs, jnp.ones(4, dtype=bool)
        )
        ref = brute_force_log_prob(
            generator, np.asarray(initial, dtype=np.float64), times, obs
        )
        np.testing.assert_allclose(float(log_prob), ref, rtol=100 * eps())
        assert states.shape == (4, 3)

    def test_closed_form_and_expm_paths_agree(self):
        source = make_source()
        times, obs = random_record(jr.key(11), 30, 4)
        mask = jnp.arange(30) < 25
        args = (source.generator(), source.stationary_state_probs(), times, obs, mask)
        lp_expm, st_expm = panel_forward_filter(*args)
        lp_closed, st_closed = panel_forward_filter(
            *args, transition_fn=source.transition_matrix
        )
        np.testing.assert_allclose(float(lp_closed), float(lp_expm), rtol=1e3 * eps())
        np.testing.assert_allclose(st_closed, st_expm, atol=1e3 * eps())


class TestExactness:
    def test_brute_force_in_session_dtype(self):
        source = make_source(w=(0.6, 0.4), q=(500.0, 2000.0))
        times, obs = random_record(jr.key(0), 4, 3)
        mask = jnp.ones(4, dtype=bool)
        got = float(source.log_prob(times, obs, mask))
        ref = brute_force_log_prob(
            numpy_generator(A, B, (0.6, 0.4)),
            np.asarray(source.stationary_state_probs(), dtype=np.float64),
            times,
            obs,
        )
        # float32: a few ulps per step of a four-step product.
        np.testing.assert_allclose(got, ref, rtol=100 * eps(), atol=100 * eps())

    @pytest.mark.integration
    def test_brute_force_float64_subprocess(self):
        """1e-10 relative over all 3⁴ paths, run with x64 in its own process."""
        script = textwrap.dedent(
            """
            import itertools
            import jax.numpy as jnp
            import jax.random as jr
            import numpy as np
            from scipy.linalg import expm
            from pyrox_xtreme.point_processes import OnOffRateSource

            source = OnOffRateSource(
                1 / 18, 1 / 2, jnp.array([0.6, 0.4]), jnp.array([500.0, 2000.0])
            )
            g = np.asarray(source.generator())
            assert g.dtype == np.float64
            for seed in range(5):
                k_gap, k_obs, k_init = jr.split(jr.key(seed), 3)
                gaps = 2.5 * jr.uniform(k_gap, (4,), minval=0.0, maxval=2.0)
                times = jnp.cumsum(gaps)
                obs = jr.uniform(k_obs, (4, 3), minval=0.05, maxval=1.0)
                initial = jr.dirichlet(k_init, jnp.ones(3))
                mask = jnp.ones(4, bool)
                got = float(source.log_prob(times, obs, mask, initial=initial))
                steps = [expm(g * dt) for dt in np.diff(np.asarray(times))]
                o, i0 = np.asarray(obs), np.asarray(initial)
                total = 0.0
                for path in itertools.product(range(3), repeat=4):
                    p = i0[path[0]] * o[0, path[0]]
                    for k in range(1, 4):
                        p *= steps[k - 1][path[k - 1], path[k]] * o[k, path[k]]
                    total += p
                ref = np.log(total)
                assert abs(got - ref) <= 1e-10 * abs(ref), (seed, got, ref)

            # Long gaps: independent draws from π, to 1e-6.
            pi = np.asarray(source.stationary_state_probs())
            times = jnp.arange(6) * 1000.0 / (1 / 2)
            obs = jr.uniform(jr.key(9), (6, 3), minval=0.05, maxval=1.0)
            got = float(source.log_prob(times, obs, jnp.ones(6, bool)))
            ref = float(np.sum(np.log(np.asarray(obs) @ pi)))
            assert abs(got - ref) <= 1e-6, (got, ref)
            print("OK")
            """
        )
        env = dict(os.environ, JAX_ENABLE_X64="1")
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            env=env,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
        assert "OK" in result.stdout

    def test_long_gaps_factorise_into_draws_from_pi(self):
        source = make_source()
        pi = np.asarray(source.stationary_state_probs(), dtype=np.float64)
        times = jnp.arange(6) * 1000.0 / B
        _, obs = random_record(jr.key(1), 6, 4)
        got = float(source.log_prob(times, obs, jnp.ones(6, dtype=bool)))
        ref = float(np.sum(np.log(np.asarray(obs, dtype=np.float64) @ pi)))
        # 1e-6 in float64 (the subprocess test); in float32 the six-term sum
        # carries a few ulps of its magnitude.
        np.testing.assert_allclose(got, ref, atol=max(1e-6, 100 * eps()))

    def test_all_invalid_record_has_zero_log_prob(self):
        source = make_source()
        times = jnp.arange(146) * 2.5
        obs = jnp.ones((146, 4))
        got = float(source.log_prob(times, obs, jnp.ones(146, dtype=bool)))
        # Unit row sums are restored after expm, so each step is 1 to an ulp.
        assert abs(got) <= 146 * eps()
        assert float(source.log_prob(times, obs, jnp.zeros(146, dtype=bool))) == 0.0

    def test_same_time_overpasses_multiply(self):
        """Δt = 0: two sensors on one day see the same state."""
        source = make_source()
        pi = source.stationary_state_probs()
        e1 = jnp.array([1.0, 0.2, 0.3, 0.4])
        e2 = jnp.array([0.5, 0.9, 0.8, 0.7])
        got = source.log_prob(
            jnp.array([3.0, 3.0]), jnp.stack([e1, e2]), jnp.ones(2, dtype=bool)
        )
        np.testing.assert_allclose(
            float(got), float(jnp.log(jnp.sum(pi * e1 * e2))), rtol=100 * eps()
        )

    def test_padding_is_inert(self):
        source = make_source()
        times, obs = random_record(jr.key(2), 8, 4)
        mask = jnp.ones(8, dtype=bool)
        full = source.log_prob(times, obs, mask)
        # Padding at the end, at the start and in between, with junk times.
        pad_times = jnp.concatenate(
            [
                jnp.array([-50.0]),
                times[:4],
                jnp.array([0.0]),
                times[4:],
                jnp.array([0.0, 7.0]),
            ]
        )
        pad_obs = jnp.concatenate(
            [
                jnp.full((1, 4), 3.0),
                obs[:4],
                jnp.full((1, 4), 3.0),
                obs[4:],
                jnp.full((2, 4), 3.0),
            ]
        )
        pad_mask = jnp.array(
            [False] + [True] * 4 + [False] + [True] * 4 + [False, False]
        )
        padded = source.log_prob(pad_times, pad_obs, pad_mask)
        np.testing.assert_allclose(float(padded), float(full), rtol=100 * eps())
        states = source.filter(pad_times, pad_obs, pad_mask)
        np.testing.assert_allclose(states[0], source.stationary_state_probs())
        np.testing.assert_allclose(
            states[-1], source.filter(times, obs, mask)[-1], rtol=100 * eps()
        )

    def test_impossible_record_is_minus_inf_and_state_stays_finite(self):
        source = make_source()
        obs = jnp.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
        times = jnp.array([0.0, 2.5])
        assert float(source.log_prob(times, obs, jnp.ones(2, dtype=bool))) == -np.inf
        assert bool(
            jnp.all(jnp.isfinite(source.filter(times, obs, jnp.ones(2, dtype=bool))))
        )


class TestFilterAndForecast:
    def test_filter_rows_are_distributions(self):
        source = make_source()
        times, obs = random_record(jr.key(3), 20, 4)
        states = source.filter(times, obs, jnp.ones(20, dtype=bool))
        assert states.shape == (20, 4)
        np.testing.assert_allclose(states.sum(axis=1), 1.0, rtol=100 * eps())
        assert bool(jnp.all(states >= 0))

    def test_detection_makes_the_source_on(self):
        source = make_source()
        hit = jnp.array([[0.0, 1.0, 1.0, 1.0]])  # no false positives
        state = source.filter(jnp.array([0.0]), hit, jnp.ones(1, dtype=bool))[-1]
        np.testing.assert_allclose(float(state[0]), 0.0, atol=0.0)

    def test_prob_on_after_limits(self):
        source = make_source()
        state = jnp.array([0.2, 0.5, 0.2, 0.1])
        lags = jnp.array([0.0, 1.0, 10.0, 200.0])
        p_on = source.prob_on_after(state, lags)
        np.testing.assert_allclose(float(p_on[0]), 1.0 - 0.2, rtol=100 * eps())
        np.testing.assert_allclose(
            float(p_on[-1]), float(source.emitting_fraction()), atol=100 * eps()
        )
        # Two-state decay: π_on + (P_on(0) − π_on) exp(−(a + b) τ).
        pi_on = A / (A + B)
        expected = pi_on + (0.8 - pi_on) * np.exp(-(A + B) * np.asarray(lags))
        np.testing.assert_allclose(p_on, expected, rtol=1e-4)


class TestTransforms:
    def test_jit_and_vmap_over_padded_records_match_a_loop(self):
        source = make_source()
        n_records, n_max = 5, 12
        keys = jr.split(jr.key(4), n_records)
        times, obs = jax.vmap(lambda k: random_record(k, n_max, 4))(keys)
        lengths = jnp.array([12, 9, 5, 1, 0])
        mask = jnp.arange(n_max)[None] < lengths[:, None]

        batched = jax.jit(jax.vmap(source.log_prob))(times, obs, mask)
        looped = [
            float(source.log_prob(times[i, :n], obs[i, :n], jnp.ones(n, dtype=bool)))
            for i, n in enumerate(np.asarray(lengths))
        ]
        np.testing.assert_allclose(batched, looped, rtol=100 * eps(), atol=100 * eps())

    def test_grad_matches_finite_differences(self):
        times, obs = random_record(jr.key(5), 10, 4)
        mask = jnp.ones(10, dtype=bool)

        def loglik(theta):
            a, b = jnp.exp(theta[0]), jnp.exp(theta[1])
            w = jax.nn.softmax(jnp.concatenate([theta[2:], jnp.zeros(1)]))
            return make_source(a, b, w).log_prob(times, obs, mask)

        loglik = jax.jit(loglik)
        theta = jnp.array([np.log(A), np.log(B), 0.3, -0.2])
        grad = np.asarray(jax.grad(loglik)(theta))
        # Central differences: step ~ eps^(1/3) balances truncation and rounding.
        h = eps() ** (1 / 3)
        fd = np.array(
            [
                (float(loglik(theta.at[i].add(h))) - float(loglik(theta.at[i].add(-h))))
                / (2 * h)
                for i in range(4)
            ]
        )
        np.testing.assert_allclose(grad, fd, rtol=10 * h**2 + 1e-6, atol=10 * h**2)


class TestSimulate:
    def test_shape_and_support(self):
        states = make_source().simulate(jr.key(6), jnp.arange(50) * 2.5)
        assert states.shape == (50,)
        assert bool(jnp.all((states >= 0) & (states <= 3)))

    @pytest.mark.slow
    def test_marginal_is_stationary(self):
        source = make_source()
        times = jnp.arange(40) * 2.5
        draws = jax.vmap(lambda k: source.simulate(k, times))(jr.split(jr.key(7), 4000))
        freq = np.array([(np.asarray(draws) == s).mean() for s in range(4)])
        pi = np.asarray(source.stationary_state_probs())
        # Correlated within a record, so bound by records: 4000 independent
        # rows, ≤ 40 correlated draws each; five binomial standard errors.
        se = np.sqrt(pi * (1 - pi) / 4000)
        assert np.all(np.abs(freq - pi) < 5 * se), (freq, pi)


# ------------------------------------------------------------------
# Recovery of the duty cycle by NUTS (jejjohnson/pyrox#627, decided 10 Dec 2026)
# ------------------------------------------------------------------

POD = 0.9  # probability of detecting the source while it is on
LOG_RATE_SD = 0.3  # retrieval error of log Q
N_RECORDS, N_WARMUP, N_SAMPLES = 60, 400, 400


def simulate_observations(key, source, times):
    """Observation vectors of one unselected record: 60 % valid overpasses.

    A valid overpass detects an on source with probability POD (no false
    positives) and then retrieves log Q_s with a Gaussian error; a cloudy one
    has e = 1.
    """
    k_state, k_valid, k_detect, k_rate = jr.split(key, 4)
    n, log_levels = times.shape[0], jnp.log(source.levels_kg_h)
    states = source.simulate(k_state, times)
    valid = jr.bernoulli(k_valid, 0.6, (n,))
    detected = valid & (states > 0) & jr.bernoulli(k_detect, POD, (n,))
    log_rate = log_levels[jnp.maximum(states - 1, 0)]
    log_rate = log_rate + LOG_RATE_SD * jr.normal(k_rate, (n,))
    z = (log_rate[:, None] - log_levels[None]) / LOG_RATE_SD
    density = jnp.exp(-0.5 * z**2) / (LOG_RATE_SD * jnp.sqrt(2 * jnp.pi))
    hit = jnp.concatenate([jnp.zeros((n, 1)), POD * density], axis=1)
    miss = jnp.concatenate(
        [jnp.ones((n, 1)), jnp.full((n, log_levels.shape[0]), 1 - POD)], axis=1
    )
    obs = jnp.where(detected[:, None], hit, miss)
    return jnp.where(valid[:, None], obs, 1.0)


def onoff_model(times, obs, mask):
    a = numpyro.sample("a", dist.LogNormal(jnp.log(A), 1.0))
    b = numpyro.sample("b", dist.LogNormal(jnp.log(B), 1.0))
    w = numpyro.sample("w", dist.Dirichlet(jnp.ones(len(LEVEL_PROBS))))
    source = OnOffRateSource(a, b, w, jnp.asarray(LEVELS_KG_H))
    numpyro.factor("log_lik", source.log_prob(times, obs, mask))


@pytest.mark.slow
def test_nuts_recovers_the_duty_cycle():
    """90 % intervals on π_on cover the truth in at least 50 of 60 records.

    Each record is a year of overpasses every 2.5 days, 60 % valid, simulated
    from the stationary chain (no selection). The 60 fits run as one batch:
    NumPyro's functional NUTS kernel, ``vmap``-ed over the records, each with
    its own step size and dense mass matrix. At nominal coverage the count is
    Binomial(60, 0.9), mean 54, sd 2.3, so 50 is about 1.7 sd below it.
    """
    truth = make_source()
    times = jnp.arange(146) * 2.5
    keys = jr.split(jr.key(2026), N_RECORDS)
    obs = jax.vmap(lambda k: simulate_observations(k, truth, times))(keys)
    mask = jnp.ones((N_RECORDS, times.shape[0]), dtype=bool)

    init, potential_gen, postprocess_gen, _ = initialize_model(
        jr.key(0),
        onoff_model,
        model_args=(times, obs[0], mask[0]),
        dynamic_args=True,
        init_strategy=init_to_median,
    )
    init_kernel, sample_kernel = hmc(potential_fn_gen=potential_gen, algo="NUTS")

    def fit(key, record_obs, record_mask):
        args = (times, record_obs, record_mask)
        state = init_kernel(
            init.z, N_WARMUP, dense_mass=True, model_args=args, rng_key=key
        )

        def step(state, _):
            state = sample_kernel(state, model_args=args)
            return state, state.z

        _, draws = jax.lax.scan(step, state, None, length=N_WARMUP + N_SAMPLES)
        draws = jax.tree.map(lambda x: x[N_WARMUP:], draws)
        values = jax.vmap(postprocess_gen(*args))(draws)
        return values["a"] / (values["a"] + values["b"])

    fit_keys = jr.split(jr.key(1), N_RECORDS)
    pi_on = jax.jit(jax.vmap(fit))(fit_keys, obs, mask)
    lo, hi = jnp.quantile(pi_on, jnp.array([0.05, 0.95]), axis=1)
    truth_on = A / (A + B)
    covered = int(jnp.sum((lo <= truth_on) & (hi >= truth_on)))
    print(f"90 % intervals on π_on cover the truth in {covered} of {N_RECORDS}")
    assert covered >= 50, f"90 % intervals covered π_on in {covered} of 60"
