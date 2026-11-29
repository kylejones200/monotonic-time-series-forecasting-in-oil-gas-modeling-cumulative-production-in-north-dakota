"""Figures for Step 3: observed cumulative oil and the monotonic spline."""

from pathlib import Path

import matplotlib.pyplot as plt

from monotonic_forecast.config import CUMULATIVE_OIL, DATE
from monotonic_forecast.spline import SplineForecast

STYLE_PATH = Path(__file__).with_name("article.mplstyle")  # shared Medium article style
FIGSIZE_IN = (8, 5)  # inches, as in the article's plt.figure call
DATA_COLOR = "black"  # both series black; marker and line style tell them apart
MARKER_SIZE = 3  # points; small open markers so the spline line stays visible on top
INTERPOLATION_TITLE = "Monotonic interpolation within the observed range, well {well_id}"
INTERPOLATION_LABEL = "PCHIP interpolation (observed range)"
EXTRAPOLATION_TITLE = (
    "Article example: PCHIP extrapolated past the last observation, well {well_id}"
)
EXTRAPOLATION_LABEL = "PCHIP extrapolation (not monotonic)"


def plot_forecast(forecast: SplineForecast, path: Path, show: bool = False) -> Path:
    """Plot history and spline values, save the figure, then optionally show it.

    The title and legend say whether the spline was evaluated within the observed range
    or extrapolated past it.

    Args:
        forecast: Output of ``spline.interpolate_well`` or ``spline.forecast_well``.
        path: Output PNG path; parent directories are created.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    plt.style.use(STYLE_PATH)
    fig, ax = plt.subplots(figsize=FIGSIZE_IN)
    history = forecast.history
    ax.plot(
        history[DATE],
        history[CUMULATIVE_OIL],
        "o",
        color=DATA_COLOR,
        markersize=MARKER_SIZE,
        markerfacecolor="none",
        label="Actual Data",
    )
    title, label = (
        (EXTRAPOLATION_TITLE, EXTRAPOLATION_LABEL)
        if forecast.extrapolated
        else (INTERPOLATION_TITLE, INTERPOLATION_LABEL)
    )
    ax.plot(forecast.dates, forecast.predicted, "--", color=DATA_COLOR, label=label)
    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Oil (bbl)")
    ax.legend()
    ax.set_title(title.format(well_id=forecast.well_id))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if show:
        plt.show()
    plt.close(fig)
    return path
