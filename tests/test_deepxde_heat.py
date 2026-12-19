
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from aerotwin.physics.deepxde_heat import heat_equation_pde


def test_deepxde_heat_equation_residual():

    # Analytical temperature: T = x² + y² + z² + t
    def analytical_temperature(coordinates):
        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]
        t = coordinates[:, 3:4]

        return x**2 + y**2 + z**2 + t

    # Demo parameters, not actual turbine material properties
    rho = 2.0
    cp = 3.0
    k = 0.5
    Q = 1.0

    pde = heat_equation_pde(rho, cp, k, Q)

    # Convert coordinates to PyTorch tensor
    coordinates = torch.tensor(
        np.random.default_rng(42).random((100, 4)),
        dtype=torch.float32,
        requires_grad=True,
    )

    temperature = analytical_temperature(coordinates)

    residual = pde(coordinates, temperature)

    residual_values = residual.detach().cpu().numpy()

    assert residual_values.shape == (100, 1)
    assert np.all(np.isfinite(residual_values))

    np.testing.assert_allclose(
        residual_values,
        2.0,
        rtol=1e-5,
        atol=1e-5,
    )
