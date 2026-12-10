"""Version readout printed at the top of every tutorial."""

from __future__ import annotations

import importlib.util


def watermark(*packages: str) -> None:
    """Print Python, machine and package versions with the watermark extension.

    Does nothing but say so outside IPython or without ``watermark``, so a plain
    ``python notebook.py`` smoke run still works.

    Args:
        *packages: Import names whose versions to print.
    """
    try:
        from IPython import get_ipython

        ipython = get_ipython()
    except ImportError:
        ipython = None
    if ipython is None or importlib.util.find_spec("watermark") is None:
        print("watermark is not available; skipping the version readout.")
        return
    ipython.run_line_magic("load_ext", "watermark")
    ipython.run_line_magic("watermark", f"-v -m -p {','.join(packages)}")
