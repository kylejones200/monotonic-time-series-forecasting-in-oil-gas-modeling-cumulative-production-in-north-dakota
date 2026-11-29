"""Figure for Step 3: observed cumulative oil and the monotonic spline forecast."""

from pathlib import Path

import matplotlib.pyplot as plt

from monotonic_forecast.config import CUMULATIVE_OIL, DATE
from monotonic_forecast.spline import SplineForecast

STYLE_PATH = Path(__file__).with_name("article.mplstyle")  # shared Medium article style
FIGSIZE_IN = (8, 5)  # inches, as in the article's plt.figure call
DATA_COLOR = "black"  # both series black; marker and line style tell them apart


def plot_forecast(forecast: SplineForecast, path: Path, show: bool = False) -> Path:
    """Plot history and forecast, save the figure, then optionally show it.

    Args:
        forecast: Output of ``spline.forecast_well``.
        path: Output PNG path; parent directories are created.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    history = forecast.history
    ax.plot(history[DATE], history[CUMULATIVE_OIL], "o-", color=DATA_COLOR, label="Actual Data")
    ax.plot(
        forecast.future_dates,
        forecast.predicted,
        "--",
        color=DATA_COLOR,
        label="Forecasted (Monotonic)",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Oil (bbl)")
    ax.legend()
    ax.set_title(f"Monotonic Forecast for Well {forecast.well_id}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if show:
        plt.show()
    plt.close(fig)
    return path
