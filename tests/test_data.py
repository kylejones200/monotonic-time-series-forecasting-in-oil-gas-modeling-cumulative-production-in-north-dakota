"""Tests for loading, drop detection and the running-maximum fix (Steps 1 and 2)."""

import numpy as np

from monotonic_forecast.data import (
    enforce_monotonic,
    find_problematic_wells,
    flag_production_drops,
    load_well_sample,
    prepare_wells,
)

from .conftest import DROP_WELL, N_MONTHS, N_WELLS


def test_load_renames_and_sorts(wells_parquet) -> None:
    df = load_well_sample(str(wells_parquet))
    assert {"Well_ID", "Date", "Cumulative_Oil"} <= set(df.columns)
    assert len(df) == N_WELLS * N_MONTHS
    assert df[["Well_ID", "Date"]].equals(
        df[["Well_ID", "Date"]].sort_values(["Well_ID", "Date"]).reset_index(drop=True)
    )


def test_flag_finds_only_the_injected_drop(raw_wells) -> None:
    flagged = flag_production_drops(prepare_wells(raw_wells))
    assert flagged["Production_Drop"].sum() == 1
    assert find_problematic_wells(flagged) == [DROP_WELL]
    # The first month of each well has no previous value and is never a drop.
    assert flagged.groupby("Well_ID")["Prev_Production"].head(1).isna().all()


def test_enforce_monotonic_carries_last_good_total(raw_wells) -> None:
    df = prepare_wells(raw_wells)
    fixed = enforce_monotonic(df)
    assert not find_problematic_wells(flag_production_drops(fixed))
    for _, well in fixed.groupby("Well_ID"):
        assert np.all(np.diff(well["Cumulative_Oil"].to_numpy()) >= 0)
    # Wells without errors are unchanged.
    clean = df["Well_ID"] != DROP_WELL
    assert fixed.loc[clean, "Cumulative_Oil"].equals(df.loc[clean, "Cumulative_Oil"])
