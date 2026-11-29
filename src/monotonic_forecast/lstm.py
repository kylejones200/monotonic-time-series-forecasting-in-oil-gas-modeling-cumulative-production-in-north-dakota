"""Step 4: the monotonic LSTM sketch, written in PyTorch.

The article shows a Keras model (LSTM, then ``tfa.layers.MonomialDense`` with increasing
monotonicity, then a one-unit Dense layer) and notes that the GitHub version uses PyTorch.
Non-negative weights in the middle layer play the role of the monotonicity constraint.
"""

import torch
from torch import nn
from torch.nn.utils import parametrize

from monotonic_forecast.config import LSTMConfig

OUTPUT_UNITS = 1  # one value per sequence: cumulative production


class NonNegative(nn.Module):
    """Parametrization that maps raw weights through softplus, so they stay positive."""

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Return the constrained weight.

        Args:
            weight: Unconstrained parameter.

        Returns:
            ``softplus(weight)``, elementwise positive.
        """
        return nn.functional.softplus(weight)


class MonotonicDense(nn.Linear):
    """Linear layer whose weights are positive, so its output rises with every input."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        """Create the layer and register the non-negative parametrization.

        Args:
            in_features: Input width.
            out_features: Output width.
            bias: Add a learnable bias.
        """
        super().__init__(in_features, out_features, bias)
        parametrize.register_parametrization(self, "weight", NonNegative())


class MonotonicLSTM(nn.Module):
    """LSTM backbone, a monotonic dense layer, and a linear output head."""

    def __init__(self, config: LSTMConfig) -> None:
        """Build the layers.

        Args:
            config: Input width, hidden size and monotonic layer width.
        """
        super().__init__()
        self.lstm = nn.LSTM(config.n_features, config.hidden_units, batch_first=True)
        self.monotonic = MonotonicDense(config.hidden_units, config.monotonic_units)
        self.fc = nn.Linear(config.monotonic_units, OUTPUT_UNITS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map a batch of sequences to one value each.

        Args:
            x: Tensor of shape (batch, time, features).

        Returns:
            Tensor of shape (batch, 1) computed from the last time step.
        """
        out, _ = self.lstm(x)
        out = torch.relu(self.monotonic(out[:, -1, :]))
        return self.fc(out)


def build_training_parts(
    model: nn.Module,
) -> tuple[torch.optim.Optimizer, nn.Module]:
    """Return the optimizer and loss matching ``model.compile(optimizer="adam", loss="mse")``.

    Args:
        model: Network to optimize.

    Returns:
        Adam with default settings and mean squared error loss.
    """
    return torch.optim.Adam(model.parameters()), nn.MSELoss()


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters.

    Args:
        model: Any torch module.

    Returns:
        Number of scalar weights with ``requires_grad``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
