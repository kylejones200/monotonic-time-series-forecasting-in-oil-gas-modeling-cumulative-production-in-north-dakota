"""Local CSV helpers with synthetic fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def read_csv(path: str | Path, **kwargs) -> pd.DataFrame:
    csv_path = Path(path)
    if csv_path.exists():
        return pd.read_csv(csv_path, **kwargs)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2010-01-01", periods=120, freq="ME")
    wells = [1, 2, 3]
    rows = []
    for well in wells:
        cum = 0.0
        for d in dates:
            cum += float(rng.uniform(500, 2000))
            rows.append({"Well_ID": well, "Date": d, "Cumulative_Oil": cum})
    return pd.DataFrame(rows)
