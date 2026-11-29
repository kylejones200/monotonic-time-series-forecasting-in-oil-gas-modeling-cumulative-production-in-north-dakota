"""Steps 1 and 2: load the well-month table and enforce non-decreasing cumulative oil."""

import pandas as pd

from monotonic_forecast.config import (
    CUMULATIVE_OIL,
    DATE,
    PREV_PRODUCTION,
    PRODUCTION_DROP,
    SOURCE_DATE,
    SOURCE_WELL_ID,
    WELL_ID,
)


def load_well_sample(source: str) -> pd.DataFrame:
    """Read the NDIC well-month sample and give it the article's column names.

    Args:
        source: Parquet path or URL.

    Returns:
        Rows sorted by ``Well_ID`` then ``Date``.
    """
    df = pd.read_parquet(source)
    return prepare_wells(df)


def prepare_wells(df: pd.DataFrame) -> pd.DataFrame:
    """Rename source columns to the article's names and sort by well and date.

    Args:
        df: Raw table with ``API_WELLNO``, ``ReportDate`` and ``Cumulative_Oil``.

    Returns:
        Sorted copy with a fresh integer index.
    """
    renamed = df.rename(columns={SOURCE_WELL_ID: WELL_ID, SOURCE_DATE: DATE})
    return renamed.sort_values(by=[WELL_ID, DATE]).reset_index(drop=True)


def flag_production_drops(df: pd.DataFrame) -> pd.DataFrame:
    """Mark months where cumulative oil is lower than the previous month of the same well.

    Args:
        df: Table sorted by well and date.

    Returns:
        Copy with ``Prev_Production`` and ``Production_Drop`` columns.
    """
    flagged = df.copy()
    flagged[PREV_PRODUCTION] = flagged.groupby(WELL_ID)[CUMULATIVE_OIL].shift(1)
    flagged[PRODUCTION_DROP] = flagged[CUMULATIVE_OIL] < flagged[PREV_PRODUCTION]
    return flagged


def find_problematic_wells(flagged: pd.DataFrame) -> list[str]:
    """List the wells with at least one drop in cumulative oil.

    Args:
        flagged: Output of ``flag_production_drops``.

    Returns:
        Well identifiers in order of first appearance.
    """
    return list(flagged.loc[flagged[PRODUCTION_DROP], WELL_ID].unique())


def enforce_monotonic(df: pd.DataFrame) -> pd.DataFrame:
    """Replace each well's cumulative oil with its running maximum.

    A drop is treated as a reporting mistake, so the last good total carries forward.

    Args:
        df: Table sorted by well and date.

    Returns:
        Copy whose ``Cumulative_Oil`` never decreases within a well.
    """
    fixed = df.copy()
    fixed[CUMULATIVE_OIL] = fixed.groupby(WELL_ID)[CUMULATIVE_OIL].cummax()
    return fixed
