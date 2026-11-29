"""Shared fixtures: a seeded synthetic well-month table in the NDIC extract's layout.

The real sample is read from kylejones200/datasets by the CLI; tests stay offline.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SEED = 11
N_WELLS = 3
N_MONTHS = 36
START = "2016-01-01"
INITIAL_RATE_BBL = 9000.0  # first-month oil, bbl
DECLINE_PER_MONTH = 0.05  # exponential decline fraction
DROP_WELL = "33000000000002"  # this well gets one reporting error
DROP_MONTH = 10  # month position of the reporting error
DROP_BBL = 500.0  # size of the injected drop in cumulative oil


def make_well_months(seed: int = SEED) -> pd.DataFrame:
    """Build monthly exponential-decline wells with one injected cumulative drop."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=N_MONTHS, freq="MS")
    frames = []
    for k in range(N_WELLS):
        well = f"3300000000000{k}"
        oil = INITIAL_RATE_BBL * np.exp(-DECLINE_PER_MONTH * np.arange(N_MONTHS))
        oil *= rng.uniform(0.9, 1.1, N_MONTHS)
        cumulative = np.cumsum(oil)
        if well == DROP_WELL:
            cumulative[DROP_MONTH] = cumulative[DROP_MONTH - 1] - DROP_BBL
        frames.append(
            pd.DataFrame(
                {"ReportDate": dates, "API_WELLNO": well, "Oil": oil, "Cumulative_Oil": cumulative}
            )
        )
    # Shuffle rows so the loader's sort is exercised.
    return pd.concat(frames).sample(frac=1.0, random_state=seed).reset_index(drop=True)


@pytest.fixture(scope="session")
def raw_wells() -> pd.DataFrame:
    return make_well_months()


@pytest.fixture(scope="session")
def wells_parquet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("data") / "wells.parquet"
    make_well_months().to_parquet(path, index=False)
    return path
