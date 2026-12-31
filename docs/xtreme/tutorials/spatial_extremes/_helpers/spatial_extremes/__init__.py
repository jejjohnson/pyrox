"""Daily station temperatures over Iberia from the Copernicus Climate Data Store.

The helpers of the station-data notebook. :mod:`spatial_extremes.data` serves
the real CDS archive when it is cached and a synthetic series with the same
schema otherwise.
"""

from spatial_extremes.data import (
    IBERIA_BBOX,
    fetch_cds_insitu,
    load_station_daily,
    synthetic_station_daily,
    to_station_time_dataarray,
)


__all__ = [
    "IBERIA_BBOX",
    "fetch_cds_insitu",
    "load_station_daily",
    "synthetic_station_daily",
    "to_station_time_dataarray",
]

__version__ = "0.1.0"
