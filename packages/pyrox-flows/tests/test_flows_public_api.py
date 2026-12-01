"""pyrox_flows's public surface: ``__all__`` is the contract."""

from __future__ import annotations

import pyrox_flows


def test_version():
    assert isinstance(pyrox_flows.__version__, str)
    assert pyrox_flows.__version__


def test_all_names_exist():
    for name in pyrox_flows.__all__:
        assert hasattr(pyrox_flows, name), name


def test_all_has_no_duplicates():
    assert len(pyrox_flows.__all__) == len(set(pyrox_flows.__all__))


def test_all_is_the_three_bridges():
    names = ["FlowGuide", "NumpyroBase", "flow_to_numpyro"]
    assert sorted(pyrox_flows.__all__) == names
