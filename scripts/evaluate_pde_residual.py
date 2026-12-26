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
    "experiment4": PROJECT_ROOT / "results" / "deepxde_thermal_experiment4-1000.pt",
    "experiment5": PROJECT_ROOT / "results" / "deepxde_thermal_experiment5-1000.pt",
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
    rng = np.random.default_rng(42)

    points = rng.uniform(
        low=[0.0, 0.0, 0.0, 0.0],
        high=[1.0, 1.0, 1.0, 1.0],
        size=(10000, 4),
    )

    pointwise_results = {
        "x": points[:, 0],
        "y": points[:, 1],
        "z": points[:, 2],
        "t": points[:, 3],
    }

    comparison = {}
    worst_points = []

    for name, checkpoint in CHECKPOINTS.items():
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)

        print(f"\nEvaluating {name} model...")

        model = build_training_model()
        model.restore(str(checkpoint))

        residual = calculate_residual(model, points)
        absolute_residual = np.abs(residual)

        if not np.all(np.isfinite(residual)):
            raise ValueError(
                f"Non-finite residual values found in {name} model."
            )

        max_index = int(np.argmax(absolute_residual))

        comparison[name] = {
            "Mean_absolute_residual": np.mean(absolute_residual),
            "Median_absolute_residual": np.median(absolute_residual),
            "RMSE_residual": np.sqrt(np.mean(residual ** 2)),
            "P95_absolute_residual": np.percentile(absolute_residual, 95),
            "P99_absolute_residual": np.percentile(absolute_residual, 99),
            "Maximum_absolute_residual": absolute_residual[max_index],
            "Max_residual_x": points[max_index, 0],
            "Max_residual_y": points[max_index, 1],
            "Max_residual_z": points[max_index, 2],
            "Max_residual_t": points[max_index, 3],
        }

        pointwise_results[f"{name}_residual"] = residual

        worst_indices = np.argsort(absolute_residual)[-10:][::-1]

        for rank, index in enumerate(worst_indices, start=1):
            worst_points.append({
                "model": name,
                "rank": rank,
                "x": points[index, 0],
                "y": points[index, 1],
                "z": points[index, 2],
                "t": points[index, 3],
                "residual": residual[index],
                "absolute_residual": absolute_residual[index],
            })

    print("\n===== DETAILED PDE RESIDUAL COMPARISON =====")

    comparison_df = pd.DataFrame(comparison).T
    print(comparison_df.to_string())

    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    comparison_file = results_dir / "pde_residual_comparison.csv"
    pointwise_file = results_dir / "pde_residual_pointwise.csv"
    worst_file = results_dir / "pde_worst_residual_points.csv"

    comparison_df.to_csv(comparison_file)
    pd.DataFrame(pointwise_results).to_csv(pointwise_file, index=False)
    pd.DataFrame(worst_points).to_csv(worst_file, index=False)

    print("\nAll residuals are finite.")
    print("Summary saved to:", comparison_file)
    print("Pointwise residuals saved to:", pointwise_file)
    print("Worst residual points saved to:", worst_file)


if __name__ == "__main__":
    main()


