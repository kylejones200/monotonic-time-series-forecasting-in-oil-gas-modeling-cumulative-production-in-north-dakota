"""Write the data file the article's code reads: ``north_dakota_wells.csv``.

The post's Step 1 calls ``pd.read_csv("north_dakota_wells.csv", parse_dates=["Date"])``
from the working directory. Run this from the repo root to download the North Dakota
well-month sample from kylejones200/datasets, check its SHA-256, and write the columns the
post uses (``Well_ID``, ``Date``, ``Cumulative_Oil``; one row per well-month) there:

    uv run python -m monotonic_forecast.article_data
"""

import argparse
import hashlib
import io
import logging
import sys
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from monotonic_forecast.config import CUMULATIVE_OIL, DATA_URL, DATE, WELL_ID
from monotonic_forecast.data import prepare_wells

ARTICLE_FILE_NAME = "north_dakota_wells.csv"  # the name the post's read_csv call uses
ARTICLE_COLUMNS = (WELL_ID, DATE, CUMULATIVE_OIL)  # the columns the post's code reads
WELL_SAMPLE_SHA256 = "c5190aca6d09fa9b6a1c1410a9ad331d8c27e66c9afeaef8dace8018569dc70a"
DOWNLOAD_TIMEOUT_SECONDS = 60
DATE_FORMAT = "%Y-%m-%d"  # first day of the report month, parsed by parse_dates=["Date"]
LOG_FORMAT = "%(message)s"

logger = logging.getLogger(__name__)


class ChecksumMismatchError(ValueError):
    """Raised when downloaded bytes do not match the expected SHA-256."""


def download_bytes(url: str) -> bytes:
    """Download ``url`` and return the response body.

    Args:
        url: HTTPS URL of the file.

    Returns:
        Raw bytes of the response.
    """
    with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        return response.read()


def verify_sha256(content: bytes, expected: str) -> None:
    """Check that ``content`` hashes to ``expected``.

    Args:
        content: Bytes to check.
        expected: Lowercase hex SHA-256.

    Raises:
        ChecksumMismatchError: If the digest differs.
    """
    actual = hashlib.sha256(content).hexdigest()
    if actual != expected:
        raise ChecksumMismatchError(f"SHA-256 {actual} does not match expected {expected}")


def build_article_table(parquet_bytes: bytes) -> pd.DataFrame:
    """Turn the well-sample Parquet into the post's table.

    Args:
        parquet_bytes: Contents of ``nd_well_sample.parquet``.

    Returns:
        ``Well_ID``, ``Date``, ``Cumulative_Oil`` sorted by well and date.
    """
    wells = prepare_wells(pd.read_parquet(io.BytesIO(parquet_bytes)))
    return wells.loc[:, list(ARTICLE_COLUMNS)]


def write_article_data(
    dest_dir: Path,
    url: str = DATA_URL,
    sha256: str = WELL_SAMPLE_SHA256,
    fetch: Callable[[str], bytes] = download_bytes,
) -> Path:
    """Download the well sample, verify it, and write ``north_dakota_wells.csv``.

    The CSV is written to a temporary name and moved into place, so a failed run
    never leaves a partial file under the article's name.

    Args:
        dest_dir: Directory the article's code runs from (the repo root).
        url: Source URL of the Parquet file in kylejones200/datasets.
        sha256: Expected SHA-256 of the Parquet file.
        fetch: Function that returns the bytes at a URL (replaced in tests).

    Returns:
        Path of the written CSV.
    """
    content = fetch(url)
    verify_sha256(content, sha256)
    table = build_article_table(content)
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / ARTICLE_FILE_NAME
    partial = path.with_suffix(".csv.partial")
    table.to_csv(partial, index=False, date_format=DATE_FORMAT, lineterminator="\n")
    partial.replace(path)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Write ``north_dakota_wells.csv`` into ``--dest-dir`` (default: current directory).

    Args:
        argv: Command line arguments (defaults to ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(
        prog="python -m monotonic_forecast.article_data",
        description=f"Write {ARTICLE_FILE_NAME}, the file the article's code reads.",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=Path("."),
        help="directory to write into; run the article's code from here (default: .)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT, stream=sys.stdout)
    path = write_article_data(args.dest_dir)
    rows = sum(1 for _ in path.open(encoding="utf-8")) - 1
    logger.info("Wrote %s: %d well-months, columns %s", path, rows, ", ".join(ARTICLE_COLUMNS))
    logger.info("Source: %s (SHA-256 verified)", DATA_URL)


if __name__ == "__main__":
    main()
