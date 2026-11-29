# Monotonic Time Series Forecasting in Oil & Gas: Modeling Cumulative Production in North Dakota Wells

Companion code for the Medium post
[Monotonic Time Series Forecasting in Oil & Gas: Modeling Cumulative Production in North Dakota Wells](https://medium.com/@kyle-t-jones/monotonic-time-series-forecasting-in-oil-gas-modeling-cumulative-production-in-north-dakota-8f59007b2ea9)
(published 2026-05-21).

Cumulative production never decreases, so it is a monotonic time series. The post loads
North Dakota well-month production, flags wells whose cumulative oil drops (reporting
errors) and repairs them with a running maximum, fits a monotonic PCHIP spline to one well
and extends it 60 months, and sketches a monotonic LSTM for scaling to many wells.

By default the code evaluates the spline only within the observed range (interpolation),
where PCHIP is guaranteed to be non-decreasing. The article's 60-month extension is kept as
a documented reproduction behind `--reproduce-article-extrapolation`.

- `article.md` is the post as published, code blocks verbatim.
- `src/monotonic_forecast/` is the runnable implementation.

## Quick start

```bash
uv sync
uv run python -m monotonic_forecast
```

This downloads the well sample (0.9 MB), logs the results, writes them to
[`output.log`](output.log), and saves `figures/monotonic_forecast_well.png`.
`--data PATH` reads a local copy of the Parquet file; `--well-index`, `--horizon-months`,
`--figures-dir`, `--show` and `--output-log` override the defaults (`--help` lists them).

```bash
uv run python -m monotonic_forecast --reproduce-article-extrapolation
```

adds the article's extrapolating example: it logs the extrapolated values and writes
`figures/monotonic_forecast_well_article_extrapolation.png`.

### Run the article's code as published

The post's Step 1 reads `north_dakota_wells.csv` from the working directory. Write it at the
repo root from the same well sample (SHA-256 checked; columns `Well_ID`, `Date`,
`Cumulative_Oil`, one row per well-month; the file is git-ignored):

```bash
uv run python -m monotonic_forecast.article_data
```

Then paste the post's Step 1 and Step 2 blocks into `uv run python` from the repo root; the
line `df = pd.read_csv("north_dakota_wells.csv", parse_dates=["Date"])` reads that file.
Step 3's block passes `freq="M"` to `pd.date_range`; pandas 3 (the locked version) accepts
only `"ME"` for month end, which is what `spline.build_future_dates` uses.

Tests and lint (offline, synthetic wells):

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
```

## Article section to code

| Article section | Function |
|---|---|
| Step 1: Load and Prepare the Data | `data.load_well_sample`, `data.prepare_wells` |
| Step 2: Identify and Fix Data Anomalies | `data.flag_production_drops`, `data.find_problematic_wells`, `data.enforce_monotonic` |
| Step 3: Apply a Monotonic Smoothing Model | `spline.select_well`, `spline.fit_monotonic_spline`, `spline.build_observed_dates`, `spline.interpolate_well`, `plotting.plot_forecast`; the article's extrapolation: `spline.build_future_dates`, `spline.forecast_well` |
| Step 4: Hierarchical Time Series Model (Future Work) | `lstm.MonotonicDense`, `lstm.MonotonicLSTM`, `lstm.build_training_parts` |

Step 4 in the post is a Keras sketch with `tfa.layers.MonomialDense`; this repository
implements it in PyTorch, with a softplus parametrization keeping the middle layer's
weights positive. The post compiles the model without training it, and so does the CLI.

Settings live in `config.py` as frozen dataclasses whose defaults are the post's values
(60 month-end dates for the article's extrapolation, the first well after sorting, LSTM 64 hidden units and a
32-unit monotonic layer). Future dates use the pandas month-end alias `"ME"`.

## Data

[North Dakota well-month sample](https://github.com/kylejones200/datasets/tree/main/oil-gas/nd-production-well-sample)
in kylejones200/datasets: 500 Bakken wells, January 2016 to September 2026, 58,667
well-months, built from the NDIC monthly production reports (North Dakota Department of
Mineral Resources). `API_WELLNO` and `ReportDate` are renamed to the post's `Well_ID` and
`Date`. The file is loaded by URL and not stored here.

## Results

Output of `uv run python -m monotonic_forecast` (Python 3.12, lock in `uv.lock`); the full
log is in [`output.log`](output.log).

| Step | Result |
|---|---|
| Load | 58,667 rows, 500 wells |
| Non-monotonic wells | 0 (in this extract `Cumulative_Oil` is a running sum of monthly oil) |
| Spline well | 33007017040000, 129 months (2016-01-01 to 2026-09-01), last cumulative oil 24,266 bbl |
| Interpolation within the observed range | 128 month-end dates, 2016-01-31 to 2026-08-31; 697 bbl to 24,261 bbl; within the observed range and non-decreasing |
| Monotonic LSTM | 19,265 trainable parameters |

![Monotonic interpolation within the observed range for one well](figures/monotonic_forecast_well.png)

### Article reproduction: extrapolation past the last observation

`--reproduce-article-extrapolation` runs the article's example, which evaluates
`PchipInterpolator` on 60 month-end dates after the last observation. Past the last
observation the interpolator extends the final cubic piece, which is not constrained to be
monotonic. For the default well:

| Extrapolation | Value |
|---|---|
| Dates | 60 month-end dates, 2026-09-30 to 2031-08-31 |
| Cumulative oil | 24,419 bbl at the first date, -323,340 bbl at the last |
| Peak | 25,340 bbl on 2027-04-30, then a fall of 348,680 bbl by 2031-08-31 |
| Non-decreasing | False: the extrapolated tail is not monotonic |

A decline-curve tail for forecasting past the observed range (pydca) is planned.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own
risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).
