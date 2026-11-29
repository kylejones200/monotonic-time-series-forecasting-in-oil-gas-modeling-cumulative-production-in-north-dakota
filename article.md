---
author: "Kyle Jones"
date_published: "May 21, 2026"
date_exported_from_medium: "November 28, 2026"
canonical_link: "https://medium.com/@kyle-t-jones/monotonic-time-series-forecasting-in-oil-gas-modeling-cumulative-production-in-north-dakota-8f59007b2ea9"
---

# Monotonic Time Series Forecasting in Oil & Gas: Modeling Cumulative Production in North Dakota Wells

In oil and gas, well production data follows a fundamental rule: cumulative production never decreases. Once oil, gas, or water is produced, it is never un-produced. This makes cumulative production a monotonic time series, an ideal use case for constrained forecasting methods.

I used a dataset containing about 45,000 unique wells from North Dakota. It is easy to model one well. My challenge was to build a scalable model that captures production behavior across thousands of wells. This article walks through the process, from understanding monotonic forecasting to implementing a model that respects production constraints.

![](https://cdn-images-1.medium.com/max/800/1*X4qHTwdzXLuED0RpOZHYGQ.png)

# Understanding Monotonic Forecasting in Oil & Gas

Cumulative production curves are inherently **non-decreasing**. A well starts producing, ramps up, and then enters a decline phase. Production might slow, but cumulative output never drops unless there’s a data reporting error.

Traditional forecasting models often fail to enforce monotonicity, leading to unrealistic negative corrections. This happens when models overfit to noise, or when simple polynomial regressions capture short-term fluctuations instead of long-term trends. By explicitly enforcing monotonicity, we build a more physically consistent model.

# Why Monotonicity Matters in Oil & Gas

1. Reserves Estimation — Predicting ultimate recovery (EUR) depends on cumulative trends.
2. Production Forecasting — Operators need realistic projections without artificial dips.
3. Data Integrity — Enforcing monotonicity helps identify data quality issues.

# The Hierarchical Nature of Well Production Data

North Dakota’s well data exists in a hierarchical structure:

- Field Level → Large regions of grouped wells.
- Operator Level → Different companies managing wells.
- Pad Level → Wells drilled in the same location.
- Well Level → The individual time series of production.

Each well follows a unique trajectory, but wells in the same field or operated by the same company often share trends. This hierarchy suggests that a global forecasting model should capture both:

- Macro-trends (field-wide or operator-wide patterns).
- Micro-trends (well-specific production characteristics).

To model this effectively, we use a hybrid approach that leverages both global trends and individual well histories.

# Building a Monotonic Forecasting Model

We’ll use **non-decreasing splines** and **constrained regression** to ensure forecasts respect monotonicity. The key steps:

1. Load the dataset — 45,000 wells, each with cumulative production over time.
2. Ensure data integrity — Remove wells with reporting errors.
3. Apply a smoothing function — Use a monotonic spline or constrained regression.
4. Train a scalable model — A hierarchical approach with a global backbone.

Let’s walk through the Python implementation.

# Step 1: Load and Prepare the Data

This project uses data from [North Dakota Department of Mineral Resources.](https://www.dmr.nd.gov/oilgas/stats/statisticsvw.asp) The dataset has:

- Well_ID: Unique identifier for each well.
- Date: The production date.
- Cumulative_Oil: Total oil produced (barrels).
- Cumulative_Gas: Total gas produced (MCF).
- Cumulative_Water: Total water produced (barrels).

## Load the dataset

```bash
import pandas as pd

# Load dataset (replace with actual file path)
df = pd.read_csv("north_dakota_wells.csv", parse_dates=["Date"])
# Ensure proper sorting
df = df.sort_values(by=["Well_ID", "Date"])

# Display first few rows
df.head()
```

# Step 2: Identify and Fix Data Anomalies

We check for **non-monotonic trends**, where cumulative production decreases (indicating data errors).

## Detect drops in cumulative production

```bash
df["Prev_Production"] = df.groupby("Well_ID")["Cumulative_Oil"].shift(1)
df["Production_Drop"] = df["Cumulative_Oil"] < df["Prev_Production"]

# Flag wells with data issues
problematic_wells = df[df["Production_Drop"]]["Well_ID"].unique()
print(f"Wells with non-monotonic production: {len(problematic_wells)}")

# Fix errors by forward-filling (assuming reporting mistakes)
df["Cumulative_Oil"] = df.groupby("Well_ID")["Cumulative_Oil"].cummax()
```

# Step 3: Apply a Monotonic Smoothing Model

A **monotonic spline** ensures that the forecast curve remains increasing while capturing production trends.

## Fit a Monotonic Spline

```python
import numpy as np
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt

# Select a single well for demonstration
well_id = df["Well_ID"].iloc[0]
well_data = df[df["Well_ID"] == well_id]

# Fit a piecewise monotonic spline
interp = PchipInterpolator(well_data["Date"].astype(int), well_data["Cumulative_Oil"])

# Generate future dates for prediction
future_dates = pd.date_range(start=well_data["Date"].max(), periods=60, freq="M")
future_x = future_dates.astype(int)

# Predict future cumulative production
predicted_production = interp(future_x)

# Plot results
plt.figure(figsize=(8, 5))
plt.plot(well_data["Date"], well_data["Cumulative_Oil"], "o-", label="Actual Data")
plt.plot(future_dates, predicted_production, "r--", label="Forecasted (Monotonic)")
plt.xlabel("Date")
plt.ylabel("Cumulative Oil (bbl)")
plt.legend()
plt.title(f"Monotonic Forecast for Well {well_id}")
plt.savefig("monotonic_forecast_well.png")
plt.show()
```

# Step 4: Scale Up to All Wells

A single well forecast is useful, but we need a scalable approach for 45,000 wells. We can use monotonic deep learning models like constrained LSTMs or Bayesian Hierarchical Models.

One approach:

- Train a deep learning model (e.g., LSTM) to capture field-wide trends.
- Apply monotonic constraints to ensure non-decreasing outputs.
- Fine-tune per well using transfer learning.

## Hierarchical Time Series Model (Future Work)

```python
# Use TensorFlow Addons for Monotonic LSTM layers (Example)
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential
import tensorflow_addons as tfa

model = Sequential([
    LSTM(64, input_shape=(None, 1), return_sequences=True),
    tfa.layers.MonomialDense(32, monotonicity="increasing"),  # Enforce monotonicity
    Dense(1)  # Output cumulative production
])

model.compile(optimizer="adam", loss="mse")
```

Note, in the github version I changed this from TF to Torch.

# Key Takeaways

1. Cumulative oil/gas production is an example of a monotonic time series.
2. Monotonic constraints improve forecast accuracy by preventing unrealistic dips.
3. Splines and constrained models provide interpretable, physics-informed forecasts.
4. Hierarchical modeling allows us to scale from individual wells to field-wide predictions.

With 45,000 wells, monotonic deep learning models combined with domain constraints offer a powerful way to model oil production.

[Full implementation in Github](https://github.com/kylejones200/monotonic-time-series-forecasting-in-oil-gas-modeling-cumulative-production-in-north-dakota)
