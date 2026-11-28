import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize
from scipy.interpolate import PchipInterpolator
from torch.utils.data import DataLoader, TensorDataset


class MonotonicDense(nn.Linear):
    """
    Dense layer with non-negative weight constraint → monotonically increasing output.
    Replaces tfa.layers.MonomialDense(units, monotonicity="increasing").
    Implemented via nn.utils.parametrize so the constraint is enforced
    during both forward and backward passes without any manual clamping.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__(in_features, out_features, bias)
        parametrize.register_parametrization(self, "weight", _NonNegative())


class MonotonicLSTM(nn.Module):
    def __init__(self, n_features: int = 1, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.monotonic = MonotonicDense(hidden, 32)
        self.fc = nn.Linear(32, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = torch.relu(self.monotonic(out[:, -1, :]))
        return self.fc(out)


class _LSTMForecaster(nn.Module):
    """LSTM forecaster (auto-generated PyTorch replacement for Keras Sequential)."""

    def __init__(
        self,
        n_features: int,
        hidden: int = 64,
        output_size: int = 1,
        n_layers: int = 2,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            n_features,
            hidden,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
        )
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(self.drop(out[:, -1, :]))


class _NonNegative(nn.Module):
    """Parametrization that keeps weights non-negative via softplus."""

    def forward(self, W: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.softplus(W)


def _predict_torch(model: nn.Module, X_test) -> "np.ndarray":
    """Replace model.predict()."""
    model.eval()
    with torch.no_grad():
        return model(torch.FloatTensor(X_test)).numpy()


def _train_torch(
    model: nn.Module,
    X_train,
    y_train,
    *,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 0.001,
    validation_split: float = 0.2,
    patience: int = 15,
) -> nn.Module:
    """Standard training loop replacing  + model.fit()."""
    X_t = torch.FloatTensor(X_train)
    y_t = torch.FloatTensor(y_train)
    if y_t.dim() == 1:
        y_t = y_t.unsqueeze(1)
    n_val = max(1, int(len(X_t) * validation_split))
    X_val, y_val = (X_t[-n_val:], y_t[-n_val:])
    X_tr, y_tr = (X_t[:-n_val], y_t[:-n_val])
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    best, wait = (float("inf"), 0)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()
        if val_loss < best:
            best, wait = (val_loss, 0)
        else:
            wait += 1
            if wait >= patience:
                break
    return model


def plot_results(future_dates, predicted_production, well_data, well_id) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(well_data["Date"], well_data["Cumulative_Oil"], "o-", label="Actual Data")
    plt.plot(future_dates, predicted_production, "r--", label="Forecasted (Monotonic)")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Oil (bbl)")
    plt.legend()
    plt.title(f"Monotonic Forecast for Well {well_id}")
    plt.savefig("monotonic_forecast_well.png")
    plt.close()


def main() -> None:
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    # North Dakota well-month sample (kylejones200/datasets, oil-gas/nd-production-well-sample)
    df = pd.read_parquet(
        "https://raw.githubusercontent.com/kylejones200/datasets/main/"
        "oil-gas/nd-production-well-sample/nd_well_sample.parquet"
    ).rename(columns={"API_WELLNO": "Well_ID", "ReportDate": "Date"})
    df = df.sort_values(by=["Well_ID", "Date"])
    df.head()
    df["Prev_Production"] = df.groupby("Well_ID")["Cumulative_Oil"].shift(1)
    df["Production_Drop"] = df["Cumulative_Oil"] < df["Prev_Production"]
    problematic_wells = df[df["Production_Drop"]]["Well_ID"].unique()
    logger.info(f"Wells with non-monotonic production: {len(problematic_wells)}")
    df["Cumulative_Oil"] = df.groupby("Well_ID")["Cumulative_Oil"].cummax()
    well_id = df["Well_ID"].iloc[0]
    well_data = df[df["Well_ID"] == well_id]
    interp = PchipInterpolator(well_data["Date"].astype(int), well_data["Cumulative_Oil"])
    future_dates = pd.date_range(start=well_data["Date"].max(), periods=60, freq="M")
    future_x = future_dates.astype(int)
    predicted_production = interp(future_x)
    plot_results(future_dates, predicted_production, well_data, well_id)


if __name__ == "__main__":
    main()
