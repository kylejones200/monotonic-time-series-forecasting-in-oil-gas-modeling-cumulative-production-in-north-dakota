"""Tests for the single-well PCHIP fit and forecast dates (Step 3)."""

import numpy as np
import pandas as pd

from monotonic_forecast.config import ForecastConfig
from monotonic_forecast.data import enforce_monotonic, prepare_wells
from monotonic_forecast.spline import (
    build_future_dates,
    convert_dates_to_numbers,
    fit_monotonic_spline,
    forecast_well,
    is_non_decreasing,
    select_well,
)


def test_select_well_takes_first_sorted_well(raw_wells) -> None:
    df = prepare_wells(raw_wells)
    well_id, rows = select_well(df, 0)
    assert well_id == "33000000000000"
    assert (rows["Well_ID"] == well_id).all()


def test_spline_is_monotone_between_observations(raw_wells) -> None:
    df = enforce_monotonic(prepare_wells(raw_wells))
    _, rows = select_well(df, 0)
    interp = fit_monotonic_spline(rows)
    x = convert_dates_to_numbers(rows["Date"])
    dense = np.linspace(x[0], x[-1], 2000)
    assert is_non_decreasing(interp(dense))
    np.testing.assert_allclose(interp(x), rows["Cumulative_Oil"].to_numpy())


def test_time_axis_ignores_datetime_resolution() -> None:
    dates = pd.Series(pd.to_datetime(["2020-01-01", "2020-02-01"]))
    micro = dates.astype("datetime64[us]")
    nano = dates.astype("datetime64[ns]")
    np.testing.assert_array_equal(convert_dates_to_numbers(micro), convert_dates_to_numbers(nano))


def test_future_dates_are_month_ends() -> None:
    dates = build_future_dates(pd.Timestamp("2026-09-01"), ForecastConfig())
    assert len(dates) == 60
    assert dates[0] == pd.Timestamp("2026-09-30")
    assert dates.is_month_end.all()


def test_forecast_well_shapes(raw_wells) -> None:
    df = enforce_monotonic(prepare_wells(raw_wells))
    config = ForecastConfig(horizon_months=12)
    forecast = forecast_well(df, config)
    assert forecast.predicted.shape == (12,)
    assert len(forecast.future_dates) == 12
    assert np.isfinite(forecast.predicted).all()


def test_is_non_decreasing() -> None:
    assert is_non_decreasing(np.array([1.0, 1.0, 2.0]))
    assert not is_non_decreasing(np.array([1.0, 0.5]))
