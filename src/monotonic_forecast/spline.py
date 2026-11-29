"""Step 3: fit a monotonic (PCHIP) spline to one well.

The default evaluates the spline only inside the observed date range, where PCHIP is
guaranteed to stay monotone. ``forecast_well`` keeps the article's original example,
which extrapolates past the last observation; that tail is the final cubic piece and is
not constrained to be monotone.
"""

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
    """A single-well history and the spline evaluated on a set of dates.

    Attributes:
        well_id: API number of the well.
        history: The well's rows (``Date``, ``Cumulative_Oil`` in bbl).
        dates: Month-end dates at which the spline is evaluated.
        predicted: Spline cumulative oil at ``dates``, bbl.
        extrapolated: True when ``dates`` run past the last observation.
    """

    well_id: str
    history: pd.DataFrame
    dates: pd.DatetimeIndex
    predicted: np.ndarray
    extrapolated: bool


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


def fit_monotonic_spline(well_data: pd.DataFrame, extrapolate: bool = False) -> PchipInterpolator:
    """Fit a piecewise cubic Hermite interpolant, which keeps monotone data monotone.

    Args:
        well_data: One well's rows with strictly increasing ``Date``.
        extrapolate: Evaluate past the observed dates with the end cubic pieces; when
            False, dates outside the observed range give NaN.

    Returns:
        Interpolator of cumulative oil (bbl) against nanoseconds since the epoch.
    """
    return PchipInterpolator(
        convert_dates_to_numbers(well_data[DATE]),
        well_data[CUMULATIVE_OIL].to_numpy(),
        extrapolate=extrapolate,
    )


def build_observed_dates(well_data: pd.DataFrame, config: ForecastConfig) -> pd.DatetimeIndex:
    """Build the month-end dates that lie inside the well's observed date range.

    Args:
        well_data: One well's rows.
        config: Date frequency.

    Returns:
        Dates from the first to the last observation at ``config.frequency``.
    """
    return pd.date_range(
        start=well_data[DATE].min(), end=well_data[DATE].max(), freq=config.frequency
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


def interpolate_well(df: pd.DataFrame, config: ForecastConfig) -> SplineForecast:
    """Fit the spline to the selected well and evaluate it within the observed range.

    Args:
        df: Table sorted by well and date, cumulative oil already non-decreasing.
        config: Well choice and frequency.

    Returns:
        History and interpolated cumulative oil for the well.
    """
    well_id, well_data = select_well(df, config.well_index)
    interp = fit_monotonic_spline(well_data, extrapolate=False)
    dates = build_observed_dates(well_data, config)
    predicted = interp(convert_dates_to_numbers(dates))
    return SplineForecast(well_id, well_data, dates, predicted, extrapolated=False)


def forecast_well(df: pd.DataFrame, config: ForecastConfig) -> SplineForecast:
    """Reproduce the article's example: extrapolate the spline past the last observation.

    Args:
        df: Table sorted by well and date, cumulative oil already non-decreasing.
        config: Well choice, horizon and frequency.

    Returns:
        History and extrapolated cumulative oil for the well.
    """
    well_id, well_data = select_well(df, config.well_index)
    interp = fit_monotonic_spline(well_data, extrapolate=True)
    future_dates = build_future_dates(well_data[DATE].max(), config)
    predicted = interp(convert_dates_to_numbers(future_dates))
    return SplineForecast(well_id, well_data, future_dates, predicted, extrapolated=True)


def is_within_observed_range(forecast: SplineForecast) -> bool:
    """Check that dates and values stay inside the well's observed history.

    Args:
        forecast: Spline evaluation for one well.

    Returns:
        True when every date and every value lies within the observed minimum and maximum.
    """
    history = forecast.history
    observed = history[CUMULATIVE_OIL]
    dates_inside = (forecast.dates >= history[DATE].min()) & (forecast.dates <= history[DATE].max())
    values = forecast.predicted
    values_inside = np.isfinite(values) & (values >= observed.min()) & (values <= observed.max())
    return bool(dates_inside.all() and values_inside.all())


def is_non_decreasing(values: np.ndarray) -> bool:
    """Check that a sequence never goes down.

    Args:
        values: Numbers in time order.

    Returns:
        True when every step is zero or positive.
    """
    return bool(np.all(np.diff(values) >= 0))


def find_peak_index(values: np.ndarray) -> int:
    """Locate the largest value, where an extrapolated tail turns down.

    Args:
        values: Numbers in time order.

    Returns:
        Position of the first maximum.
    """
    return int(np.argmax(values))
