import sys
from pathlib import Path

import torch

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from aerotwin.models.geometry_temperature_pinn import (
    GeometryTemperaturePINN,
)


def test_geometry_temperature_pinn_forward():
    model = GeometryTemperaturePINN()

    coordinates = torch.rand(100, 4)

    predictions = model(coordinates)

    assert predictions.shape == (100, 1)
    assert torch.isfinite(predictions).all()


def test_geometry_temperature_pinn_backward():
    model = GeometryTemperaturePINN()

    coordinates = torch.rand(50, 4)
    predictions = model(coordinates)

    loss = torch.mean(predictions**2)
    loss.backward()

    gradients_exist = any(
        parameter.grad is not None
        for parameter in model.parameters()
    )

    assert gradients_exist


def test_geometry_temperature_pinn_invalid_shape():
    model = GeometryTemperaturePINN()

    coordinates = torch.rand(10, 3)

    try:
        model(coordinates)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid input shape was not rejected.")
