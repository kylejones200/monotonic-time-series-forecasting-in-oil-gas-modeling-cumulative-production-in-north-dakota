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
    EXTRAPOLATION_FIGURE_NAME,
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
from monotonic_forecast.spline import (
    SplineForecast,
    find_peak_index,
    forecast_well,
    interpolate_well,
    is_non_decreasing,
    is_within_observed_range,
)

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
        help="Future month-end dates in the article's extrapolating example.",
    )
    parser.add_argument(
        "--reproduce-article-extrapolation",
        action="store_true",
        help="Also run the article's example, which extrapolates the spline past the last "
        "observation (the extrapolated tail is not monotonic).",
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
        output=replace(
            defaults.output,
            figures_dir=args.figures_dir,
            show=args.show,
            reproduce_article_extrapolation=args.reproduce_article_extrapolation,
        ),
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

    spline = interpolate_well(df, config.forecast)
    history = spline.history
    last_actual = float(history[CUMULATIVE_OIL].iloc[-1])
    monotone = is_non_decreasing(spline.predicted)
    within_range = is_within_observed_range(spline)
    figure = plot_forecast(spline, config.output.figures_dir / FIGURE_NAME, show=config.output.show)
    logger.info("Step 3: monotonic spline, interpolation within the observed range")
    logger.info(
        "  Well %s: %d months, %s to %s",
        spline.well_id,
        len(history),
        history[DATE].min().strftime(DATE_FORMAT),
        history[DATE].max().strftime(DATE_FORMAT),
    )
    logger.info("  Last cumulative oil: %s bbl", format(last_actual, BBL_FORMAT))
    logger.info(
        "  Interpolation within the observed range: %d month-end dates, %s to %s",
        len(spline.dates),
        spline.dates[0].strftime(DATE_FORMAT),
        spline.dates[-1].strftime(DATE_FORMAT),
    )
    logger.info(
        "  Interpolated cumulative oil: %s bbl to %s bbl",
        format(spline.predicted[0], BBL_FORMAT),
        format(spline.predicted[-1], BBL_FORMAT),
    )
    logger.info("  Within observed range: %s  Non-decreasing: %s", within_range, monotone)
    logger.info("  Figure: %s", describe_path(figure))
    results: dict[str, float | int | str | bool] = {
        "rows": len(df),
        "wells": int(df[WELL_ID].nunique()),
        "problematic_wells": len(problematic),
        "well_id": spline.well_id,
        "last_cumulative_oil_bbl": last_actual,
        "interpolated_first_bbl": float(spline.predicted[0]),
        "interpolated_last_bbl": float(spline.predicted[-1]),
        "interpolation_within_range": within_range,
        "interpolation_non_decreasing": monotone,
    }

    if config.output.reproduce_article_extrapolation:
        extrapolation = forecast_well(df, config.forecast)
        figure = plot_forecast(
            extrapolation,
            config.output.figures_dir / EXTRAPOLATION_FIGURE_NAME,
            show=config.output.show,
        )
        results.update(report_extrapolation(extrapolation))
        logger.info("  Figure: %s", describe_path(figure))

    model = MonotonicLSTM(config.lstm)
    n_params = count_parameters(model)
    logger.info("Step 4: monotonic LSTM (PyTorch)")
    logger.info("  Trainable parameters: %d", n_params)

    results["lstm_parameters"] = n_params
    return results


def report_extrapolation(extrapolation: SplineForecast) -> dict[str, float | bool]:
    """Log the article's extrapolating example and how its tail departs from monotonic.

    Args:
        extrapolation: Output of ``spline.forecast_well``.

    Returns:
        Extrapolated first, peak and last values (bbl) and the monotonic check.
    """
    values = extrapolation.predicted
    dates = extrapolation.dates
    peak = find_peak_index(values)
    monotone = is_non_decreasing(values)
    logger.info("Step 3 (article reproduction): PCHIP extrapolated past the last observation")
    logger.info(
        "  Extrapolation: %d dates, %s to %s",
        len(dates),
        dates[0].strftime(DATE_FORMAT),
        dates[-1].strftime(DATE_FORMAT),
    )
    logger.info(
        "  Extrapolated cumulative oil: %s bbl to %s bbl",
        format(values[0], BBL_FORMAT),
        format(values[-1], BBL_FORMAT),
    )
    logger.info(
        "  Peak: %s bbl on %s, then falls %s bbl by %s",
        format(values[peak], BBL_FORMAT),
        dates[peak].strftime(DATE_FORMAT),
        format(values[peak] - values[-1], BBL_FORMAT),
        dates[-1].strftime(DATE_FORMAT),
    )
    logger.info("  Extrapolated tail non-decreasing: %s", monotone)
    if not monotone:
        logger.info("  The extrapolated tail is not monotonic: cumulative oil decreases.")
    return {
        "extrapolated_first_bbl": float(values[0]),
        "extrapolated_peak_bbl": float(values[peak]),
        "extrapolated_last_bbl": float(values[-1]),
        "extrapolation_non_decreasing": monotone,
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
