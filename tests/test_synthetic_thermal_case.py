import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from aerotwin.physics.synthetic_thermal_case import (
    analytical_temperature,
    analytical_heat_source,
    SPATIAL_LENGTHS,
    RHO,
    CP,
    K,
)

from aerotwin.physics.geometry_heat_equation import (
    geometry_heat_equation_residual,
)


class ExactTemperatureModel(nn.Module):
    def forward(self, coordinates):
        return analytical_temperature(coordinates)


def test_analytical_solution_satisfies_heat_equation():
    model = ExactTemperatureModel()

    coordinates = torch.rand(100, 4, dtype=torch.float64)
    source = analytical_heat_source(coordinates)

    residual = geometry_heat_equation_residual(
        model=model,
        coordinates=coordinates,
        rho=RHO,
        cp=CP,
        k=K,
        spatial_lengths=SPATIAL_LENGTHS,
        Q=source,
    )

    assert residual.shape == (100, 1)
    assert torch.isfinite(residual).all()
    assert torch.max(torch.abs(residual)).item() < 1e-3


def test_analytical_temperature_initial_condition():
    coordinates = torch.rand(100, 4)
    coordinates[:, 3] = 0.0

    temperature = analytical_temperature(coordinates)

    assert temperature.shape == (100, 1)
    assert torch.isfinite(temperature).all()
    assert torch.all(temperature >= 300.0)
    assert torch.all(temperature <= 400.0)
