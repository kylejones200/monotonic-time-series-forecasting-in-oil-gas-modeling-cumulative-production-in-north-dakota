"""End-to-end CLI test on the synthetic parquet; writes only to tmp paths."""

import logging

from monotonic_forecast import cli
from monotonic_forecast.config import RunConfig


def test_defaults_are_article_values() -> None:
    config = cli.build_config(cli.build_parser().parse_args([]))
    assert config == RunConfig()
    assert config.forecast.horizon_months == 60
    assert config.forecast.frequency == "ME"
    assert not config.output.reproduce_article_extrapolation


def test_cli_runs_and_writes_log(caplog, tmp_path, wells_parquet) -> None:
    caplog.set_level(logging.INFO)
    output_log = tmp_path / "logs" / "output.log"
    figures = tmp_path / "figures"
    cli.main(
        [
            "--data",
            str(wells_parquet),
            "--figures-dir",
            str(figures),
            "--output-log",
            str(output_log),
        ]
    )
    text = output_log.read_text(encoding="utf-8")
    assert "Wells with non-monotonic production: 1" in text
    assert "Interpolation within the observed range: 35 month-end dates" in text
    assert "Within observed range: True  Non-decreasing: True" in text
    assert "extrapolat" not in text.lower()
    assert (figures / "monotonic_forecast_well.png").is_file()
    assert not (figures / "monotonic_forecast_well_article_extrapolation.png").exists()
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)


def test_cli_reproduction_option_reports_extrapolation(tmp_path, wells_parquet) -> None:
    output_log = tmp_path / "output.log"
    figures = tmp_path / "figures"
    results = cli.run_analysis(
        cli.build_config(
            cli.build_parser().parse_args(
                [
                    "--data",
                    str(wells_parquet),
                    "--figures-dir",
                    str(figures),
                    "--output-log",
                    str(output_log),
                    "--reproduce-article-extrapolation",
                ]
            )
        )
    )
    assert results["interpolation_non_decreasing"]
    assert "extrapolated_last_bbl" in results
    assert results["extrapolated_peak_bbl"] >= results["extrapolated_last_bbl"]
    assert (figures / "monotonic_forecast_well_article_extrapolation.png").is_file()
