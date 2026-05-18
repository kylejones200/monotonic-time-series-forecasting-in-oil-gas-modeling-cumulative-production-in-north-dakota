# Monotonic Time Series Forecasting in Oil Gas Modeling Cumulative Production in North Dakota

Published: draft
Medium: [https://medium.com/@kyle-t-jones/monotonic-time-series-forecasting-in-oil-gas-modeling-cumulative-production-in-north-dakota-8f59007b2ea9](https://medium.com/@kyle-t-jones/monotonic-time-series-forecasting-in-oil-gas-modeling-cumulative-production-in-north-dakota-8f59007b2ea9)

## Business context

In oil and gas, well production data follows a fundamental rule: cumulative production never decreases. Once oil, gas, or water is produced, it is never un-produced. This makes cumulative production a monotonic time series, an ideal use case for constrained forecasting methods.

With a dataset containing about 45,000 unique wells from North Dakota, the challenge isn't just forecasting individual wells but building a scalable model that captures production behavior across thousands of wells. This article walks through the process, from understanding monotonic forecasting to implementing a model that respects production constraints.

Cumulative production curves are inherently non-decreasing. A well starts producing, ramps up, and then enters a decline phase. Production might slow, but cumulative output never drops unless there's a data reporting error.

## About

Place the code for this article in this repository.
The original article export is saved as `article.md`.

## Files

Add your `.ipynb`, `.py`, `.yaml`, `.js`, `.ts`, or other project files here.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).