"""Run settings and fixed facts for the monotonic cumulative-production forecast.

Defaults are the values used in the article's code. The default run evaluates the spline
within the observed range; ``--reproduce-article-extrapolation`` adds the article's
extrapolating example. Units: oil in barrels (bbl), time in calendar months.
"""

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/monotonic_forecast/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
FIGURES_DIR = REPO_ROOT / "figures"  # figures written by the CLI

# North Dakota well-month sample in kylejones200/datasets (dataset README, "## Load").
DATA_URL = (
    "https://raw.githubusercontent.com/kylejones200/datasets/main/"
    "oil-gas/nd-production-well-sample/nd_well_sample.parquet"
)

# Source column names in the NDIC extract and the names the article uses for them.
SOURCE_WELL_ID = "API_WELLNO"  # 14-digit API number, string
SOURCE_DATE = "ReportDate"  # first day of the report month
WELL_ID = "Well_ID"
DATE = "Date"
CUMULATIVE_OIL = "Cumulative_Oil"  # running total of oil, bbl
PREV_PRODUCTION = "Prev_Production"  # previous month's cumulative oil, bbl
PRODUCTION_DROP = "Production_Drop"  # True where cumulative oil fell month over month

FIGURE_NAME = "monotonic_forecast_well.png"  # file name used in the article's savefig call
# Figure of the article's extrapolating example (only with --reproduce-article-extrapolation).
EXTRAPOLATION_FIGURE_NAME = "monotonic_forecast_well_article_extrapolation.png"


@dataclass(frozen=True)
class ForecastConfig:
    """Settings for the single-well monotonic spline (Step 3).

    Attributes:
        well_index: Row position (after sorting by well and date) whose well is used;
            the article uses the first row, ``df["Well_ID"].iloc[0]``.
        horizon_months: Number of future month-end dates in the article's extrapolating
            example (used only by the reproduction option).
        frequency: pandas offset alias for the future dates; ``"ME"`` is month end
            (the alias spelled ``"M"`` before pandas 2.2).
    """

    well_index: int = 0
    horizon_months: int = 60
    frequency: str = "ME"


@dataclass(frozen=True)
class LSTMConfig:
    """Shape of the monotonic LSTM sketched in Step 4 (PyTorch version of the Keras model).

    Attributes:
        n_features: Input features per time step (cumulative oil only).
        hidden_units: LSTM hidden state size.
        monotonic_units: Width of the non-negative-weight dense layer.
    """

    n_features: int = 1
    hidden_units: int = 64
    monotonic_units: int = 32


@dataclass(frozen=True)
class OutputConfig:
    """Where results go.

    Attributes:
        figures_dir: Directory for saved figures.
        show: Display figures after saving them.
        reproduce_article_extrapolation: Also run the article's example, which extrapolates
            the spline past the last observation.
    """

    figures_dir: Path = FIGURES_DIR
    show: bool = False
    reproduce_article_extrapolation: bool = False


@dataclass(frozen=True)
class RunConfig:
    """All settings for one end-to-end run.

    Attributes:
        data_source: Parquet path or URL of the well-month sample.
        forecast: Spline forecast settings.
        lstm: Monotonic LSTM shape.
        output: Output locations.
    """

    data_source: str = DATA_URL
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    lstm: LSTMConfig = field(default_factory=LSTMConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
