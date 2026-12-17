
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from aerotwin.physics.heat_equation import heat_equation_residual


class AnalyticalTemperature(nn.Module):
    """Known temperature function for testing derivatives."""

    def forward(self, coordinates):
        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]
        t = coordinates[:, 3:4]

        return x**2 + y**2 + z**2 + t


def test_heat_equation_residual():
    model = AnalyticalTemperature()

    coordinates = torch.rand(100, 4, dtype=torch.float32)

    residual = heat_equation_residual(
        model=model,
        coordinates=coordinates,
        rho=2.0,
        cp=3.0,
        k=0.5,
        Q=1.0,
    )

    expected = torch.full_like(residual, 2.0)

    assert residual.shape == (100, 1)
    assert torch.isfinite(residual).all()
    assert torch.allclose(
        residual,
        expected,
        atol=1e-5,
    )


def test_invalid_coordinate_shape():
    model = AnalyticalTemperature()
    coordinates = torch.rand(100, 3)

    try:
        heat_equation_residual(
            model, coordinates,
            rho=2.0, cp=3.0, k=0.5
        )
    except ValueError:
        return

    raise AssertionError("Invalid coordinate shape was accepted.")
