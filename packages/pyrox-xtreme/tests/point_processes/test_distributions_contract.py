"""What every NumPyro point process does, run on each class.

The layout of a draw, that `log_prob` reads it and agrees with the operator, the
refusals under ``validate_args``, and ``jit``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpyro.distributions as dist
import pyrox_xtreme.point_processes.distributions as ppd
import pytest
from pyrox_xtreme.point_processes import RectangularDomain, TemporalDomain, operators


SLOTS = 24
SPACE = RectangularDomain(jnp.zeros(2), jnp.ones(2))
TIME = TemporalDomain(jnp.asarray(0.0), jnp.asarray(4.0))


def _flat(*coordinates):
    """log λ = 1 over times (..., n) or places (..., n, d)."""
    return jnp.ones(jnp.shape(coordinates[-1])[: None if len(coordinates) > 1 else -1])


def _marks(*_):
    return dist.Normal(0.0, 1.0)


def _half(t, history, proposed_mark=None):
    return jnp.asarray(0.5)


def _ground():
    return operators.HomogeneousPoissonProcess(1.5, 4.0)


# name: (build(**kwargs), shapes of a draw)
TIMES, PLACES, MARKS = (SLOTS,), (SLOTS, 2), (SLOTS,)
CASES = {
    "HomogeneousPoissonProcess": (
        lambda c, **k: c(1.5, 4.0, SLOTS, **k),
        (TIMES, TIMES),
    ),
    "InhomogeneousPoissonProcess": (
        lambda c, **k: c(jnp.ones_like, 4.0, None, 3.0, SLOTS, **k),
        (TIMES, TIMES),
    ),
    "ExponentialHawkes": (
        lambda c, **k: c(1.0, 0.3, 2.0, 4.0, SLOTS, **k),
        (TIMES, TIMES),
    ),
    "GeneralHawkesProcess": (
        lambda c, **k: c(
            1.0, operators.ExponentialKernel(0.3, 2.0), 4.0, SLOTS, 20, 0.6, **k
        ),
        (TIMES, TIMES),
    ),
    "RenewalProcess": (
        lambda c, **k: c(dist.Exponential(1.5), 4.0, SLOTS, **k),
        (TIMES, TIMES),
    ),
    "ThinningProcess": (
        lambda c, **k: c(_ground(), _half, None, SLOTS, 20, **k),
        (TIMES, TIMES),
    ),
    "MarkedTemporalPointProcess": (
        lambda c, **k: c(_ground(), _marks, max_events=SLOTS, **k),
        (TIMES, TIMES, MARKS),
    ),
    "HomogeneousSpatialPP": (
        lambda c, **k: c(5.0, SPACE, SLOTS, **k),
        (PLACES, TIMES),
    ),
    "InhomogeneousSpatialPP": (
        lambda c, **k: c(_flat, SPACE, None, 3.0, SLOTS, 64, **k),
        (PLACES, TIMES),
    ),
    "MarkedSpatialPP": (
        lambda c, **k: c(
            operators.HomogeneousSpatialPP(5.0, SPACE), _marks, SLOTS, **k
        ),
        (PLACES, TIMES, MARKS),
    ),
    "HomogeneousSpatioTemporalPP": (
        lambda c, **k: c(1.5, SPACE, TIME, SLOTS, **k),
        (PLACES, TIMES, TIMES),
    ),
    "InhomogeneousSpatioTemporalPP": (
        lambda c, **k: c(_flat, SPACE, TIME, None, 3.0, SLOTS, 64, **k),
        (PLACES, TIMES, TIMES),
    ),
    "SpatioTemporalHawkes": (
        lambda c, **k: c(1.0, 0.3, 2.0, 0.1, SPACE, TIME, SLOTS, **k),
        (PLACES, TIMES, TIMES),
    ),
    "MarkedSpatioTemporalPP": (
        lambda c, **k: c(
            operators.HomogeneousSpatioTemporalPP(1.5, SPACE, TIME), _marks, SLOTS, **k
        ),
        (PLACES, TIMES, TIMES, MARKS),
    ),
}


def _make(name, **kwargs):
    build, shapes = CASES[name]
    return build(getattr(ppd, name), **kwargs), shapes


def test_every_class_is_here():
    assert set(CASES) == set(ppd.__all__)


@pytest.mark.parametrize("name", CASES)
def test_a_draw_and_its_log_prob(name):
    d, shapes = _make(name, validate_args=True)
    key = jax.random.key(3)

    @jax.jit
    def draw_and_score(key):
        value = d.sample(key)
        return value, d.log_prob(value)

    value, log_prob = draw_and_score(key)

    assert tuple(x.shape for x in value) == shapes
    mask = value[len(d._event_axes)]
    assert mask.dtype == jnp.bool_
    # one contiguous run of events, then padding
    assert 0 < mask.sum() < SLOTS
    assert not jnp.any(mask[1:] & ~mask[:-1])
    assert log_prob.shape == d.batch_shape == ()
    assert jnp.isfinite(log_prob)
    assert d.max_events == SLOTS

    with pytest.raises((TypeError, ValueError)):
        d.sample(jnp.array([1.0, 2.0]))


@pytest.mark.parametrize("name", CASES)
def test_a_bad_value_is_refused(name):
    d, shapes = _make(name)
    good = [jnp.zeros(s, dtype=bool) for s in shapes]
    for bad in (good[:1], [*good, good[-1], good[-1]]):
        with pytest.raises(ValueError, match="takes a tuple of"):
            d.log_prob(tuple(bad))

    d, _ = _make(name, validate_args=True)
    d._check_slots(good)
    if d._counts:
        return  # the coordinates don't enter the likelihood
    for i in range(len(good)):
        short = [x[:-1] if j == i else x for j, x in enumerate(good)]
        with pytest.raises(ValueError, match="needs one"):
            d.log_prob(tuple(short))


def test_thinning_a_marked_process_draws_a_plain_tuple_with_marks():
    base = operators.MarkedTemporalPointProcess(_ground(), _marks)
    d = ppd.ThinningProcess(base, _half, None, SLOTS, 20, validate_args=True)
    value = d.sample(jax.random.key(0))
    assert type(value) is tuple
    assert tuple(x.shape for x in value) == (TIMES, TIMES, MARKS)
    assert jnp.isfinite(d.log_prob(value))


@pytest.mark.parametrize("name", ["HomogeneousPoissonProcess", "HomogeneousSpatialPP"])
def test_a_count_above_the_buffer_keeps_its_value(name):
    d, _ = _make(name, validate_args=True)
    counts = [d.log_prob((None, jnp.asarray(n))) for n in (0, SLOTS + 1)]
    # log p(n) - log p(0) = n log λ
    assert jnp.allclose(counts[1] - counts[0], (SLOTS + 1) * jnp.log(d.rate))


def test_spatial_classes_refuse_a_batched_parameter():
    with pytest.raises(ValueError, match="scalar `rate`"):
        ppd.HomogeneousSpatialPP(jnp.ones(2), SPACE)
    with pytest.raises(ValueError, match="scalar `sigma`"):
        ppd.SpatioTemporalHawkes(1.0, 0.3, 2.0, jnp.ones(2), SPACE, TIME)
