
import sys
from pathlib import Path

import numpy as np
import torch

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.models.temperature_pinn import TemperaturePINN
from aerotwin.physics.heat_equation import heat_equation_residual


def main():
    # Load generated collocation dataset
    csv_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "thermal_collocation_points.csv"
    )

    points = np.loadtxt(
        csv_path,
        delimiter=",",
        skiprows=1,
    )

    print("Loaded NumPy dataset:", points.shape)

    # Convert NumPy coordinates into a PyTorch tensor.
    coordinates = torch.tensor(
        points,
        dtype=torch.float32,
        requires_grad=True,
    )

    print("PyTorch tensor shape:", coordinates.shape)

    # Initialize the temperature PINN.
    model = TemperaturePINN()

    # Demonstration values ONLY.
    # These are not actual turbine material properties.
    demo_rho = 2.0
    demo_cp = 3.0
    demo_k = 0.5
    demo_Q = 1.0

    # Calculate physics residual.
    residual = heat_equation_residual(
        model=model,
        coordinates=coordinates,
        rho=demo_rho,
        cp=demo_cp,
        k=demo_k,
        Q=demo_Q,
    )

    # Calculate mean squared physics loss.
    physics_loss = torch.mean(residual ** 2)

    print("Residual shape:", residual.shape)
    print("Physics loss:", physics_loss.item())
    print("Residual finite:", torch.isfinite(residual).all().item())

    # Verify that gradients propagate to model parameters.
    physics_loss.backward()

    gradients_available = any(
        parameter.grad is not None
        and torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
    )

    print("Model gradients available:", gradients_available)


if __name__ == "__main__":
    main()
