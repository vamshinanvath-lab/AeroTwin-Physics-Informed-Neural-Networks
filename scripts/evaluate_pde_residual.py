
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.training.deepxde_training import (
    build_training_model,
    RHO,
    CP,
    K,
    Q,
)

CHECKPOINTS = {
    "original": PROJECT_ROOT / "results" / "deepxde_thermal_pinn-1000.pt",
    "weighted": PROJECT_ROOT / "results" / "deepxde_thermal_weighted-1000.pt",
    "balanced": PROJECT_ROOT / "results" / "deepxde_thermal_balanced-1000.pt",
}


def calculate_residual(model, points):
    coordinates = torch.tensor(
        points,
        dtype=torch.float32,
        requires_grad=True,
    )

    temperature = model.net(coordinates)

    first_derivatives = torch.autograd.grad(
        temperature,
        coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]

    dT_dt = first_derivatives[:, 3:4]

    second_derivatives = []

    for index in range(3):
        second_gradient = torch.autograd.grad(
            first_derivatives[:, index].sum(),
            coordinates,
            create_graph=True,
        )[0]

        second_derivatives.append(
            second_gradient[:, index:index + 1]
        )

    laplacian = sum(second_derivatives)

    residual = RHO * CP * dT_dt - K * laplacian - Q

    return residual.detach().cpu().numpy().flatten()


def main():
    rng = np.random.default_rng(123)

    # Identical unseen points for both models.
    points = rng.uniform(
        low=[0.0, 0.0, 0.0, 0.0],
        high=[1.0, 1.0, 1.0, 1.0],
        size=(2000, 4),
    )

    results = {"x": points[:, 0],
               "y": points[:, 1],
               "z": points[:, 2],
               "t": points[:, 3]}

    comparison = {}

    for name, checkpoint in CHECKPOINTS.items():
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        print(f"\nEvaluating {name} model...")

        model = build_training_model()
        model.restore(str(checkpoint))

        residual = calculate_residual(model, points)

        comparison[name] = {
            "Mean_absolute_residual": np.mean(np.abs(residual)),
            "RMSE_residual": np.sqrt(np.mean(residual ** 2)),
            "Maximum_absolute_residual": np.max(np.abs(residual)),
        }

        results[f"{name}_residual"] = residual

    print("\n===== PDE RESIDUAL COMPARISON =====")

    comparison_df = pd.DataFrame(comparison).T
    print(comparison_df.to_string())

    output_file = (
        PROJECT_ROOT / "results" / "pde_residual_comparison.csv"
    )

    pd.DataFrame(results).to_csv(output_file, index=False)

    print("\nResults saved to:", output_file)


if __name__ == "__main__":
    main()
