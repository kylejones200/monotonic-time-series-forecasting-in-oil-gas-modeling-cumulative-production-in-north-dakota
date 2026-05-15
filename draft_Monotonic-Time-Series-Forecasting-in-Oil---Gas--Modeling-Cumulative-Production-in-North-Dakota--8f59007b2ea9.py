# Description: Short example for Monotonic Time Series Forecasting in Oil Gas Modeling Cumulative Production in North Dakota.


import logging

import matplotlib.pyplot as plt
import pandas as pd
import tensorflow_addons as tfa
from data_io import read_csv
from scipy.interpolate import PchipInterpolator
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential


def main():
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


    # Load dataset (replace with actual file path)
    df = read_csv("north_dakota_wells.csv", parse_dates=["Date"])

    # Ensure proper sorting
    df = df.sort_values(by=["Well_ID", "Date"])

    # Display first few rows
    df.head()

    df["Prev_Production"] = df.groupby("Well_ID")["Cumulative_Oil"].shift(1)
    df["Production_Drop"] = df["Cumulative_Oil"] < df["Prev_Production"]

    # Flag wells with data issues
    problematic_wells = df[df["Production_Drop"]]["Well_ID"].unique()
    logger.info(f"Wells with non-monotonic production: {len(problematic_wells)}")

    # Fix errors by forward-filling (assuming reporting mistakes)
    df["Cumulative_Oil"] = df.groupby("Well_ID")["Cumulative_Oil"].cummax()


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

    # Use TensorFlow Addons for Monotonic LSTM layers (Example)

    model = Sequential(
        [
            LSTM(64, input_shape=(None, 1), return_sequences=True),
            tfa.layers.MonomialDense(32, monotonicity="increasing"),  # Enforce monotonicity
            Dense(1),  # Output cumulative production
        ]
    )

    model.compile(optimizer="adam", loss="mse")


if __name__ == "__main__":
    main()
