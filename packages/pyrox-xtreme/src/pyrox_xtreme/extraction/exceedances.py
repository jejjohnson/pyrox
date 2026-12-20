"""Threshold exceedances per time block: their counts, rate and values.

The point-process view of peaks over threshold: instead of keeping the
exceedances, count how many fall in each block (a Poisson count when the
exceedances are independent), or summarise their values. The threshold comes
from :mod:`pyrox_xtreme.extraction.threshold`.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import xarray as xr

from pyrox_xtreme.extraction.block_maxima import _reduce_blocks, _unique_dim


def exceedance_counts(
    da: xr.DataArray,
    threshold: float | xr.DataArray,
    block: str | int,
    time_dim: str = "time",
) -> xr.DataArray:
    """
    Count the values above a threshold within each temporal block.

    Parameters
    ----------
    da : xr.DataArray
        Input data array. Missing values are not exceedances.
    threshold : float or xr.DataArray
        The threshold y_thr; an array over the dimensions other than
        ``time_dim`` (from `quantile_threshold`) gives each point its own.
    block : str or int
        A frequency string (e.g., 'YS', '7D'), or a number of time steps per
        block as in `temporal_block_maxima`.
    time_dim : str, default 'time'
        Name of the time dimension.

    Returns
    -------
    xr.DataArray
        The integer number of values ``> threshold`` in each block.

    Examples
    --------
    >>> # Exceedances of the 98th percentile in blocks of 5 steps
    >>> threshold = quantile_threshold(da, 0.98, dim='time')
    >>> counts = exceedance_counts(da, threshold, 5)
    """
    above = (da > threshold).astype(int)
    return _reduce_blocks(above, block, time_dim, "sum", keep_attrs=False)


def exceedance_rate(
    da: xr.DataArray,
    threshold: float | xr.DataArray,
    block: str | int,
    time_dim: str = "time",
) -> xr.DataArray:
    """
    The fraction of observed values above a threshold within each temporal block.

    The empirical exceedance probability ``count / n`` per block, where ``n``
    is the number of non-missing values, which is the rate of a point process
    per time step. Blocks without observations are NaN.

    Parameters
    ----------
    da : xr.DataArray
        Input data array.
    threshold : float or xr.DataArray
        The threshold, as in `exceedance_counts`.
    block : str or int
        A frequency string, or a number of time steps per block.
    time_dim : str, default 'time'
        Name of the time dimension.

    Returns
    -------
    xr.DataArray
        The rate, per time step, in each block.

    Examples
    --------
    >>> threshold = quantile_threshold(da, 0.98, dim='time')
    >>> rate = exceedance_rate(da, threshold, 'YS')  # about 0.02 per day
    """
    counts = exceedance_counts(da, threshold, block, time_dim)
    observed = _reduce_blocks(da.notnull().astype(int), block, time_dim, "sum", False)
    return (counts / observed.where(observed > 0)).astype(float)


def exceedance_statistic(
    da: xr.DataArray,
    threshold: float | xr.DataArray,
    block: str | int,
    statistic: Callable[[np.ndarray], float] = np.mean,
    time_dim: str = "time",
) -> xr.DataArray:
    """
    Summarise the values above a threshold within each temporal block.

    Parameters
    ----------
    da : xr.DataArray
        Input data array.
    threshold : float or xr.DataArray
        The threshold, as in `exceedance_counts`.
    block : str or int
        A frequency string, or a number of time steps per block.
    statistic : callable, default ``numpy.mean``
        Reduces a 1-D array of the exceedances of one block (the values, not
        the excesses over the threshold) to a float.
    time_dim : str, default 'time'
        Name of the time dimension.

    Returns
    -------
    xr.DataArray
        The statistic per block; NaN where a block has no exceedance.

    Examples
    --------
    >>> threshold = quantile_threshold(da, 0.98, dim='time')
    >>> mean_peak = exceedance_statistic(da, threshold, 5)
    >>> worst = exceedance_statistic(da, threshold, 'YS', statistic=np.max)
    """

    def reduce(values: np.ndarray, u: np.ndarray) -> np.ndarray:
        # one block per row of the leading axes; the block is the last axis
        flat = values.reshape(-1, values.shape[-1])
        cut = np.broadcast_to(u, values.shape[:-1]).reshape(-1)
        out = np.full(flat.shape[0], np.nan)
        for i, (row, level) in enumerate(zip(flat, cut, strict=True)):
            kept = row[row > level]
            if kept.size:
                out[i] = statistic(kept)
        return out.reshape(values.shape[:-1])

    def over(blocks: xr.DataArray, core: str) -> xr.DataArray:
        return xr.apply_ufunc(
            reduce,
            blocks,
            threshold,
            input_core_dims=[[core], []],
            dask="parallelized",
            output_dtypes=[float],
        )

    if isinstance(block, str):
        return da.resample({time_dim: block}).map(lambda piece: over(piece, time_dim))
    if block < 1:
        raise ValueError(f"a block of steps must be at least 1; got {block}")
    win = _unique_dim(f"_{time_dim}_win", set(da.dims) | set(da.coords))
    blocks = da.coarsen({time_dim: block}, boundary="trim").construct(
        {time_dim: (time_dim, win)}
    )
    out = over(blocks, win)
    # each block is labelled by its first time
    return out.assign_coords({time_dim: blocks[time_dim].isel({win: 0}, drop=True)})
