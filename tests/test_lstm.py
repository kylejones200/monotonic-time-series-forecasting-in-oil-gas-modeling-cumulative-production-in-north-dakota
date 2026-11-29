"""Tests for the PyTorch monotonic LSTM sketch (Step 4); no training, no downloads."""

import torch

from monotonic_forecast.config import LSTMConfig
from monotonic_forecast.lstm import (
    MonotonicDense,
    MonotonicLSTM,
    build_training_parts,
    count_parameters,
)


def test_monotonic_dense_weights_are_positive_and_output_rises() -> None:
    torch.manual_seed(0)
    layer = MonotonicDense(4, 3)
    assert (layer.weight > 0).all()
    x = torch.zeros(1, 4)
    assert (layer(x + 1.0) > layer(x)).all()


def test_lstm_output_shape_and_size() -> None:
    torch.manual_seed(0)
    model = MonotonicLSTM(LSTMConfig())
    out = model(torch.randn(5, 7, 1))
    assert out.shape == (5, 1)
    # LSTM 4*64*(1+64) + 2*4*64, dense 64*32 + 32, head 32 + 1.
    assert count_parameters(model) == 19265


def test_training_parts_take_one_step() -> None:
    torch.manual_seed(0)
    model = MonotonicLSTM(LSTMConfig(hidden_units=8, monotonic_units=4))
    optimizer, loss_fn = build_training_parts(model)
    x, y = torch.randn(4, 6, 1), torch.randn(4, 1)
    before = loss_fn(model(x), y).item()
    optimizer.zero_grad()
    loss_fn(model(x), y).backward()
    optimizer.step()
    assert (model.monotonic.weight > 0).all()
    assert loss_fn(model(x), y).item() != before
