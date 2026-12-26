import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from aerotwin.physics.geometry_heat_equation import (
    geometry_heat_equation_residual,
)


class AnalyticalTemperature(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, coordinates):
        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]
        t = coordinates[:, 3:4]

        return self.scale * (
            t + x**2 + 2.0 * y**2 + 3.0 * z**2
        )


def test_geometry_heat_equation_residual():
    model = AnalyticalTemperature()

    lengths = (0.065, 0.02485825252532959, 0.1325)

    coordinates = torch.rand(100, 4)

    rho = 2.0
    cp = 3.0
    k = 0.5
    Q = 1.0

    residual = geometry_heat_equation_residual(
        model=model,
        coordinates=coordinates,
        rho=rho,
        cp=cp,
        k=k,
        spatial_lengths=lengths,
        Q=Q,
    )

    expected = (
        rho * cp
        - k * (
            2.0 / lengths[0]**2
            + 4.0 / lengths[1]**2
            + 6.0 / lengths[2]**2
        )
        - Q
    )

    assert residual.shape == (100, 1)
    assert torch.isfinite(residual).all()

    assert torch.allclose(
        residual,
        torch.full_like(residual, expected),
        rtol=1e-4,
        atol=1e-3,
    )

    loss = torch.mean(residual**2)
    loss.backward()

    assert model.scale.grad is not None
    assert torch.isfinite(model.scale.grad)


def test_geometry_heat_equation_rejects_invalid_lengths():
    model = AnalyticalTemperature()
    coordinates = torch.rand(10, 4)

    try:
        geometry_heat_equation_residual(
            model=model,
            coordinates=coordinates,
            rho=2.0,
            cp=3.0,
            k=0.5,
            spatial_lengths=(0.065, 0.0, 0.1325),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid spatial lengths were not rejected.")
