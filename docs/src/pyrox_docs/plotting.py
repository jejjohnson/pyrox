"""One look for every tutorial figure.

Colours are matplotlib's default cycle, so a figure that uses none of these
helpers still matches: observations as black points, the posterior mean and its
band in ``C0``, posterior or prior draws in ``C1``, and the true function as a
black dashed line. ``use_compact_figures`` keeps the executed notebooks small by
storing each figure as a palette PNG.
"""

from __future__ import annotations

import io
from functools import partial
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image


#: colour of the posterior (or predictive) mean and its uncertainty band
MEAN_COLOR = "C0"
#: colour of function draws from a prior or a posterior
SAMPLE_COLOR = "C1"
#: transparency of an uncertainty band drawn with ``fill_between``
BAND_ALPHA = 0.2

#: keyword arguments for a scatter of observations
OBS_KW: dict[str, Any] = {"color": "k", "s": 12, "zorder": 3}
#: keyword arguments for the true function
TRUTH_KW: dict[str, Any] = {"color": "k", "lw": 1.5, "ls": "--"}


def style_ax(ax: Axes) -> None:
    """Give an axis a light major and minor grid.

    Args:
        ax: The axis to style, changed in place.
    """
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.1)
    ax.minorticks_on()


def compact_png(fig: Figure, *, colors: int = 256, dpi: int = 100) -> bytes:
    """Render a figure as a palette PNG, about a third of the size of matplotlib's.

    A plot uses few distinct colours, so mapping it onto an adaptive palette of
    ``colors`` entries (median cut, no dithering) keeps lines, text and colour
    maps visually unchanged while the stored image shrinks severalfold.

    Args:
        fig: The figure to render.
        colors: Palette size, at most 256.
        dpi: Resolution; at 100 a ``figsize=(12, 5)`` figure is 1200 pixels wide.

    Returns:
        The PNG file as bytes.
    """
    rendered = io.BytesIO()
    fig.savefig(rendered, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    rgb = Image.open(rendered).convert("RGB")
    palette = rgb.quantize(
        colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    compact = io.BytesIO()
    palette.save(compact, format="PNG", optimize=True)
    return compact.getvalue()


def use_compact_figures(*, colors: int = 256, dpi: int = 100) -> None:
    """Make IPython store every matplotlib figure as a ``compact_png``.

    Call once, in the notebook's setup cell; ``plt.show()`` then emits the
    palette PNG. Does nothing outside IPython.

    Args:
        colors: Palette size, at most 256.
        dpi: Resolution of the stored image.
    """
    try:
        from IPython import get_ipython
    except ImportError:
        return
    ipython = get_ipython()
    if ipython is None:
        return
    # The inline backend is activated lazily, at the first figure, and activating
    # it re-registers its own PNG formatter; activate it now so ours stays.
    ipython.run_line_magic("matplotlib", "inline")
    png_formatter = ipython.display_formatter.formatters["image/png"]
    png_formatter.for_type(Figure, partial(compact_png, colors=colors, dpi=dpi))
