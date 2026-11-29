"""End-to-end CLI test on the synthetic parquet; writes only to tmp paths."""

import logging

from monotonic_forecast import cli
from monotonic_forecast.config import RunConfig


def test_defaults_are_article_values() -> None:
    config = cli.build_config(cli.build_parser().parse_args([]))
    assert config == RunConfig()
    assert config.forecast.horizon_months == 60
    assert config.forecast.frequency == "ME"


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
    assert "Forecast: 60 dates" in text
    assert (figures / "monotonic_forecast_well.png").is_file()
    assert text == "".join(f"{record.getMessage()}\n" for record in caplog.records)
