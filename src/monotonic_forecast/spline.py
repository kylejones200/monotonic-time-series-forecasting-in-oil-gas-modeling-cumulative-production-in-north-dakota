"""Step 3: fit a monotonic (PCHIP) spline to one well and extend it forward."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from monotonic_forecast.config import CUMULATIVE_OIL, DATE, WELL_ID, ForecastConfig

# Common time axis for fit and forecast: nanoseconds since the epoch, the integers
# ``Series.astype(int)`` returned for datetimes when the article was written.
TIME_UNIT = "datetime64[ns]"


@dataclass(frozen=True)
class SplineForecast:
    """A single-well history and its spline forecast.

    Attributes:
        well_id: API number of the well.
        history: The well's rows (``Date``, ``Cumulative_Oil`` in bbl).
        future_dates: Month-end dates of the forecast.
        predicted: Forecast cumulative oil at ``future_dates``, bbl.
    """

    well_id: str
    history: pd.DataFrame
    future_dates: pd.DatetimeIndex
    predicted: np.ndarray


def select_well(df: pd.DataFrame, well_index: int) -> tuple[str, pd.DataFrame]:
    """Pick the well found at a row position and return its rows.

    Args:
        df: Table sorted by well and date.
        well_index: Row position whose ``Well_ID`` is selected.

    Returns:
        The well identifier and that well's rows.
    """
    well_id = df[WELL_ID].iloc[well_index]
    return well_id, df[df[WELL_ID] == well_id]


def convert_dates_to_numbers(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Express dates as int64 nanoseconds so fit and forecast share one axis.

    Args:
        dates: Datetimes at any resolution.

    Returns:
        Integer nanoseconds since 1970-01-01.
    """
    return np.asarray(dates, dtype=TIME_UNIT).astype(np.int64)


def fit_monotonic_spline(well_data: pd.DataFrame) -> PchipInterpolator:
    """Fit a piecewise cubic Hermite interpolant, which keeps monotone data monotone.

    Args:
        well_data: One well's rows with strictly increasing ``Date``.

    Returns:
        Interpolator of cumulative oil (bbl) against nanoseconds since the epoch.
    """
    return PchipInterpolator(
        convert_dates_to_numbers(well_data[DATE]), well_data[CUMULATIVE_OIL].to_numpy()
    )


def build_future_dates(last_date: pd.Timestamp, config: ForecastConfig) -> pd.DatetimeIndex:
    """Build the forecast dates, starting at the last observed date.

    Args:
        last_date: Most recent report date of the well.
        config: Horizon and frequency.

    Returns:
        ``config.horizon_months`` dates at ``config.frequency``.
    """
    return pd.date_range(start=last_date, periods=config.horizon_months, freq=config.frequency)


def forecast_well(df: pd.DataFrame, config: ForecastConfig) -> SplineForecast:
    """Fit the spline to the selected well and predict cumulative oil on future dates.

    Args:
        df: Table sorted by well and date, cumulative oil already non-decreasing.
        config: Well choice, horizon and frequency.

    Returns:
        History and forecast for the well.
    """
    well_id, well_data = select_well(df, config.well_index)
    interp = fit_monotonic_spline(well_data)
    future_dates = build_future_dates(well_data[DATE].max(), config)
    predicted = interp(convert_dates_to_numbers(future_dates))
    return SplineForecast(well_id, well_data, future_dates, predicted)


def is_non_decreasing(values: np.ndarray) -> bool:
    """Check that a sequence never goes down.

    Args:
        values: Numbers in time order.

    Returns:
        True when every step is zero or positive.
    """
    return bool(np.all(np.diff(values) >= 0))
