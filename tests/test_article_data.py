"""Tests for the article data command (no network: the download is replaced by a fixture)."""

import hashlib
import io
import re
from pathlib import Path

import pandas as pd
import pytest

from monotonic_forecast import article_data
from tests.conftest import N_MONTHS, N_WELLS, make_well_months

REPO_ROOT = Path(__file__).resolve().parents[1]
FENCE_PATTERN = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def make_parquet_bytes() -> bytes:
    buffer = io.BytesIO()
    make_well_months().to_parquet(buffer, index=False)
    return buffer.getvalue()


def write_fixture(dest_dir: Path) -> Path:
    content = make_parquet_bytes()
    return article_data.write_article_data(
        dest_dir, sha256=hashlib.sha256(content).hexdigest(), fetch=lambda url: content
    )


def read_article_fences(*needles: str) -> list[str]:
    fences = FENCE_PATTERN.findall((REPO_ROOT / "article.md").read_text(encoding="utf-8"))
    return [next(fence for fence in fences if needle in fence) for needle in needles]


def test_written_csv_has_the_article_columns(tmp_path: Path) -> None:
    path = write_fixture(tmp_path)
    assert path == tmp_path / "north_dakota_wells.csv"
    frame = pd.read_csv(path, parse_dates=["Date"])
    assert list(frame.columns) == ["Well_ID", "Date", "Cumulative_Oil"]
    assert len(frame) == N_WELLS * N_MONTHS
    assert not frame.duplicated(["Well_ID", "Date"]).any()


def test_checksum_mismatch_writes_nothing(tmp_path: Path) -> None:
    with pytest.raises(article_data.ChecksumMismatchError):
        article_data.write_article_data(tmp_path, sha256="0" * 64, fetch=lambda url: b"x")
    assert not (tmp_path / "north_dakota_wells.csv").exists()


def test_article_steps_one_and_two_run_on_written_file(tmp_path: Path, monkeypatch) -> None:
    write_fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for fence in read_article_fences('pd.read_csv("north_dakota_wells.csv"', "Production_Drop"):
        exec(fence, namespace)
    frame = namespace["df"]
    # The fixture injects one cumulative drop; the post's cummax repair removes it.
    assert len(namespace["problematic_wells"]) == 1
    assert (frame.groupby("Well_ID")["Cumulative_Oil"].diff().dropna() >= 0).all()
