"""Command line entry point: run Steps 1 to 4 of the article and log the results."""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from monotonic_forecast.config import (
    CUMULATIVE_OIL,
    DATE,
    FIGURE_NAME,
    OUTPUT_LOG,
    REPO_ROOT,
    WELL_ID,
    RunConfig,
)
from monotonic_forecast.data import (
    enforce_monotonic,
    find_problematic_wells,
    flag_production_drops,
    load_well_sample,
)
from monotonic_forecast.lstm import MonotonicLSTM, count_parameters
from monotonic_forecast.plotting import plot_forecast
from monotonic_forecast.spline import forecast_well, is_non_decreasing

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
DATE_FORMAT = "%Y-%m-%d"  # dates in the report
BBL_FORMAT = ",.0f"  # barrels rounded to whole numbers with thousands separators

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser; every default is the article's value.

    Returns:
        Parser for the CLI options.
    """
    defaults = RunConfig()
    parser = argparse.ArgumentParser(prog="monotonic-forecast", description=__doc__)
    parser.add_argument(
        "--data",
        default=defaults.data_source,
        help="Parquet path or URL of the well-month sample (default: kylejones200/datasets).",
    )
    parser.add_argument(
        "--well-index",
        type=int,
        default=defaults.forecast.well_index,
        help="Row position (after sorting) whose well is forecast.",
    )
    parser.add_argument(
        "--horizon-months",
        type=int,
        default=defaults.forecast.horizon_months,
        help="Number of future month-end dates to forecast.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=defaults.output.figures_dir,
        help="Directory for the forecast figure.",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure after saving.")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"File that receives a copy of every reported line (default: {OUTPUT_LOG.name}).",
    )
    return parser


def build_config(args: argparse.Namespace) -> RunConfig:
    """Turn parsed options into a ``RunConfig``.

    Args:
        args: Output of ``build_parser().parse_args``.

    Returns:
        Configuration with command line overrides applied.
    """
    defaults = RunConfig()
    return RunConfig(
        data_source=args.data,
        forecast=replace(
            defaults.forecast, well_index=args.well_index, horizon_months=args.horizon_months
        ),
        lstm=defaults.lstm,
        output=replace(defaults.output, figures_dir=args.figures_dir, show=args.show),
    )


def describe_path(path: Path) -> str:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Any path.

    Returns:
        Repo-relative path, or the path as given when it is outside the repository.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        return resolved.relative_to(REPO_ROOT).as_posix()
    return path.name


def run_analysis(config: RunConfig) -> dict[str, float | int | str | bool]:
    """Run the article's pipeline and log its results.

    Args:
        config: Data source, forecast, model and output settings.

    Returns:
        Key results by name.
    """
    df = load_well_sample(config.data_source)
    logger.info("Step 1: load the data")
    logger.info("  Rows: %d  Wells: %d", len(df), df[WELL_ID].nunique())

    flagged = flag_production_drops(df)
    problematic = find_problematic_wells(flagged)
    df = enforce_monotonic(df)
    logger.info("Step 2: identify and fix data anomalies")
    logger.info("  Wells with non-monotonic production: %d", len(problematic))

    forecast = forecast_well(df, config.forecast)
    history = forecast.history
    last_actual = float(history[CUMULATIVE_OIL].iloc[-1])
    monotone = is_non_decreasing(forecast.predicted)
    figure = plot_forecast(
        forecast, config.output.figures_dir / FIGURE_NAME, show=config.output.show
    )
    logger.info("Step 3: monotonic spline forecast")
    logger.info(
        "  Well %s: %d months, %s to %s",
        forecast.well_id,
        len(history),
        history[DATE].min().strftime(DATE_FORMAT),
        history[DATE].max().strftime(DATE_FORMAT),
    )
    logger.info("  Last cumulative oil: %s bbl", format(last_actual, BBL_FORMAT))
    logger.info(
        "  Forecast: %d dates, %s to %s",
        len(forecast.future_dates),
        forecast.future_dates[0].strftime(DATE_FORMAT),
        forecast.future_dates[-1].strftime(DATE_FORMAT),
    )
    logger.info(
        "  Forecast cumulative oil: %s bbl to %s bbl",
        format(forecast.predicted[0], BBL_FORMAT),
        format(forecast.predicted[-1], BBL_FORMAT),
    )
    logger.info("  Forecast non-decreasing: %s", monotone)
    logger.info("  Figure: %s", describe_path(figure))

    model = MonotonicLSTM(config.lstm)
    n_params = count_parameters(model)
    logger.info("Step 4: monotonic LSTM (PyTorch)")
    logger.info("  Trainable parameters: %d", n_params)

    return {
        "rows": len(df),
        "wells": int(df[WELL_ID].nunique()),
        "problematic_wells": len(problematic),
        "well_id": forecast.well_id,
        "last_cumulative_oil_bbl": last_actual,
        "forecast_first_bbl": float(forecast.predicted[0]),
        "forecast_last_bbl": float(forecast.predicted[-1]),
        "forecast_non_decreasing": monotone,
        "lstm_parameters": n_params,
    }


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def main(argv: Sequence[str] | None = None) -> None:
    """Run the article's pipeline from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    args = build_parser().parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_analysis(build_config(args))
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
