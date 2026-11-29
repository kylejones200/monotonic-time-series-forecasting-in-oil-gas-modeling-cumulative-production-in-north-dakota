"""Tests for the single-well PCHIP fit and forecast dates (Step 3)."""

import numpy as np
import pandas as pd

from monotonic_forecast.config import ForecastConfig
from monotonic_forecast.data import enforce_monotonic, prepare_wells
from monotonic_forecast.spline import (
    build_future_dates,
    build_observed_dates,
    convert_dates_to_numbers,
    find_peak_index,
    fit_monotonic_spline,
    forecast_well,
    interpolate_well,
    is_non_decreasing,
    is_within_observed_range,
    select_well,
)

# A flattening cumulative curve: PCHIP's end slope stays positive but the last cubic
# piece bends down, so extrapolating it far enough makes cumulative oil fall.
FLATTENING_BBL = [0.0, 4000.0, 7000.0, 9000.0, 10000.0, 10200.0]
FLATTENING_START = "2020-01-01"


def make_flattening_well() -> pd.DataFrame:
    """One well whose cumulative oil levels off over six months."""
    dates = pd.date_range(FLATTENING_START, periods=len(FLATTENING_BBL), freq="MS")
    return pd.DataFrame(
        {"Well_ID": "33000000000009", "Date": dates, "Cumulative_Oil": FLATTENING_BBL}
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
    assert len(forecast.dates) == 12
    assert forecast.extrapolated
    assert np.isfinite(forecast.predicted).all()


def test_spline_without_extrapolation_is_nan_outside_range(raw_wells) -> None:
    df = enforce_monotonic(prepare_wells(raw_wells))
    _, rows = select_well(df, 0)
    interp = fit_monotonic_spline(rows)
    after_last = convert_dates_to_numbers(
        pd.DatetimeIndex([rows["Date"].max() + pd.Timedelta(days=1)])
    )
    assert np.isnan(interp(after_last)).all()


def test_default_interpolation_stays_in_range_and_non_decreasing(raw_wells) -> None:
    df = enforce_monotonic(prepare_wells(raw_wells))
    for well_index in range(0, len(df), len(df) // 3):
        result = interpolate_well(df, ForecastConfig(well_index=well_index))
        assert not result.extrapolated
        assert is_within_observed_range(result)
        assert is_non_decreasing(result.predicted)
        assert result.dates.is_month_end.all()


def test_observed_dates_end_inside_history() -> None:
    well = make_flattening_well()
    dates = build_observed_dates(well, ForecastConfig())
    assert dates[0] >= well["Date"].min()
    assert dates[-1] <= well["Date"].max()


def test_article_extrapolation_decreases() -> None:
    well = make_flattening_well()
    extrapolation = forecast_well(well, ForecastConfig())
    values = extrapolation.predicted
    assert not is_non_decreasing(values)
    assert not is_within_observed_range(extrapolation)
    peak = find_peak_index(values)
    assert values[-1] < values[peak]
    interpolation = interpolate_well(well, ForecastConfig())
    assert is_non_decreasing(interpolation.predicted)
    assert is_within_observed_range(interpolation)


def test_is_non_decreasing() -> None:
    assert is_non_decreasing(np.array([1.0, 1.0, 2.0]))
    assert not is_non_decreasing(np.array([1.0, 0.5]))
