"""Fixtures for the pyrox-flows tests, moved from gauss_flows with the code."""

from __future__ import annotations

import jax.random as jr
import pytest


@pytest.fixture
def key():
    return jr.key(42)


@pytest.fixture
def data_2d(key):
    """Small 2D Gaussian dataset for testing."""
    return jr.normal(key, (100, 2))


@pytest.fixture
def key2():
    return jr.key(123)
