"""The site update of expectation propagation, on cavities of every width."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gaussx_infer import CallableLikelihood, GaussHermiteIntegrator
from pyrox_gauss._site_loop import _PropagationUpdate


def _logistic(f, sign):
    return jax.nn.log_sigmoid(sign * f)


def _student(f, y):
    # df = 4 and scale 0.1, without the constant
    return -2.5 * jnp.log1p((y - f) ** 2 / 0.04)


def _poisson(f, y):
    return y * f - jnp.exp(f)


@partial(jax.jit, static_argnames="log_density")
def _target(mean, variance, log_density=_logistic, y=1.0):
    update = _PropagationUpdate(
        GaussHermiteIntegrator(order=20), damping=0.5, precision_floor=1e-6
    )
    likelihood = CallableLikelihood(log_density, jnp.full_like(mean, y))
    return update.target(mean, variance, likelihood)


def test_a_narrow_cavity_keeps_its_site_in_float32() -> None:
    """float32 gives float64's sites from variance 1e-6 to 1e2 (pyrox#929).

    The largest error of the site from two float32 precisions was above 1 here. The
    form in use subtracts only where the likelihood narrows the cavity by eps^(1/4),
    2 percent, so a few eps^(3/4) = 6e-6 relative are left; 1e-4 covers the
    quadrature sums and the cavity mean of 1.3.
    """
    variance = jnp.logspace(-6.0, 2.0, 33)
    mean = jnp.full_like(variance, 1.3)
    want = _target(mean, variance)
    got = _target(mean.astype(jnp.float32), variance.astype(jnp.float32))
    for single, double in zip(got, want, strict=True):
        assert single.dtype == jnp.float32
        np.testing.assert_allclose(single, double, rtol=1e-4)
    # with no width left, the site is the Newton site: -d^2 log p / df^2 at the mean
    p = jax.nn.sigmoid(1.3)
    np.testing.assert_allclose(want[1][0], p * (1.0 - p), rtol=1e-5)


@pytest.mark.parametrize(
    ("log_density", "y", "mean", "variance"),
    [(_student, 4.5756, 0.0, 1.0), (_poisson, 30.0, -5.0, 0.1)],
)
def test_a_reading_that_moves_the_mean_but_not_the_width(
    log_density, y, mean, variance
) -> None:
    """Such a reading is not flat across its cavity, although the widths agree.

    A rule placed on the cavity alone misses its mass: it put the Student-t mean at
    -5.8 and not 4.1, and halved the precision of the count.
    """
    mean, variance = jnp.array([mean]), jnp.array([variance])
    want = _target(mean, variance, log_density, y)
    single = (mean.astype(jnp.float32), variance.astype(jnp.float32))
    got = _target(*single, log_density, y)
    # the widths agree to 2 percent, so 1 / 0.02 of the few 1e-6 of the sums is lost
    for value, reference in zip(got, want, strict=True):
        np.testing.assert_allclose(value, reference, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("offset", [0.0, 5e-4])
def test_a_kink_keeps_its_precision(offset) -> None:
    """Laplace noise at its cusp: the curvature sits in the kink, not at the nodes.

    With the cusp at the cavity mean, h -> -2 N(0; 0, v) = -0.8 / sqrt(v), near -800
    here. Second derivatives at the nodes are zero, and gave the floor of 1e-6.
    """
    mean, variance = jnp.array([1.3 + offset]), jnp.array([1e-6])
    single = (mean.astype(jnp.float32), variance.astype(jnp.float32))
    _, precision = _target(*single, lambda f, y: -jnp.abs(y - f), 1.3)
    # the density of the cavity at the cusp; a kink costs the 20-node rule 10 percent
    want = 2.0 * jnp.exp(-0.5 * offset**2 / 1e-6) / jnp.sqrt(2.0 * jnp.pi * 1e-6)
    np.testing.assert_allclose(precision, want, rtol=0.1)


def test_a_jump_keeps_its_site() -> None:
    """A step has no slope at any node; its site comes from the moments.

    Cavities whose step is far enough to narrow them by less than 2 percent, where
    the slopes alone gave the precision floor.
    """
    mean = jnp.array([3.2, 3.5, 3.8])
    variance = jnp.ones_like(mean)

    def step(f, y):
        return jnp.log(jnp.where(y * f > 0.0, 0.9, 0.1))

    want = _target(mean, variance, step)
    got = _target(mean.astype(jnp.float32), variance.astype(jnp.float32), step)
    # a few eps of the moments, over a narrowing of at least 1e-3
    for single, double in zip(got, want, strict=True):
        np.testing.assert_allclose(single, double, rtol=1e-3, atol=1e-5)
    assert float(jnp.min(jnp.abs(want[1]))) > 1e-4


def test_the_gradient_on_both_sides_of_the_switch() -> None:
    """Right for each form of the site, and finite where one of them is discarded."""
    variance = jnp.array([1e-6, 1e-4, 1.0, 50.0])
    mean = jnp.full_like(variance, 1.3)

    def total(shift):
        information, precision = _target(mean + shift, variance)
        return information + precision

    gradient = jax.jvp(total, (0.0,), (1.0,))[1]
    assert bool(jnp.all(jnp.isfinite(gradient)))
    # Central differences: an error of 1e-3 squared. Not at v = 50, where gaussx
    # holds the place of the second rule fixed and is 3 percent off.
    step = 1e-3
    want = (total(step) - total(-step)) / (2.0 * step)
    np.testing.assert_allclose(gradient[:3], want[:3], rtol=1e-4)
