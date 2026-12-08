"""Shared helpers for the pyrox tutorials.

This package lives in the docs workspace (``docs/pyproject.toml``) and is never
published or imported by the pyrox packages. Every tutorial imports from it so
the figures look the same across the curriculum.
"""

from __future__ import annotations

from pyrox_docs import environment, plotting


__all__ = ["environment", "plotting"]
