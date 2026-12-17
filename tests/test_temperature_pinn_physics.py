
import sys
from pathlib import Path

import torch

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from aerotwin.models.temperature_pinn import TemperaturePINN
from aerotwin.physics.heat_equation import heat_equation_residual


def test_temperature_pinn_physics_residual():
    model = TemperaturePINN()

    coordinates = torch.rand(100, 4)

    residual = heat_equation_residual(
        model=model,
        coordinates=coordinates,
        rho=2.0,
        cp=3.0,
        k=0.5,
        Q=1.0,
    )

    assert residual.shape == (100, 1)
    assert torch.isfinite(residual).all()

    physics_loss = torch.mean(residual**2)

    assert torch.isfinite(physics_loss)

    physics_loss.backward()

    gradients_exist = any(
        parameter.grad is not None
        for parameter in model.parameters()
    )

    assert gradients_exist
