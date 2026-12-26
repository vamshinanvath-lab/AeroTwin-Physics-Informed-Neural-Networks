from pathlib import Path

import pandas as pd
import torch

from aerotwin.models.geometry_temperature_pinn import GeometryTemperaturePINN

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


def evaluate():
    torch.manual_seed(2026)
    dtype = torch.float64

    checkpoint_path = Path(
        "results/geometry_normalized/"
        "geometry_temperature_pinn_normalized.pt"
    )

    data_path = Path(
        "data/processed/"
        "aerotwin_validation_interior_normalized.csv"
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    data = pd.read_csv(data_path)

    spatial = torch.tensor(
        data[["x_norm", "y_norm", "z_norm"]].to_numpy(),
        dtype=dtype,
    )

    times = torch.rand(len(spatial), 1, dtype=dtype)

    coordinates = torch.cat([spatial, times], dim=1)

    model = GeometryTemperaturePINN().to(dtype=dtype)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Temperature accuracy on unseen spatial locations.
    with torch.no_grad():
        predicted = model(coordinates)
        actual = analytical_temperature(coordinates)

        error = predicted - actual

        mae = torch.mean(torch.abs(error)).item()
        rmse = torch.sqrt(torch.mean(error ** 2)).item()
        max_error = torch.max(torch.abs(error)).item()

        relative_error = (
            torch.mean(
                torch.abs(error) /
                torch.clamp(torch.abs(actual), min=1.0)
            ) * 100
        ).item()

    print("\nINDEPENDENT SPATIAL VALIDATION")
    print("--------------------------------")
    print("Validation points:", len(spatial))
    print("Time range: 0 to 1 seconds")
    print(
        f"Actual temperature range: "
        f"{actual.min().item():.4f} to {actual.max().item():.4f} K"
    )
    print(
        f"Predicted temperature range: "
        f"{predicted.min().item():.4f} to {predicted.max().item():.4f} K"
    )
    print(f"MAE: {mae:.6f} K")
    print(f"RMSE: {rmse:.6f} K")
    print(f"Maximum absolute error: {max_error:.6f} K")
    print(f"Mean relative absolute error: {relative_error:.4f}%")

    # PDE residual at independent spatial locations.
    residual_values = []

    for start in range(0, len(coordinates), 128):
        batch = coordinates[start:start + 128].clone()
        batch.requires_grad_(True)

        source = analytical_heat_source(batch)

        residual = geometry_heat_equation_residual(
            model=model,
            coordinates=batch,
            rho=RHO,
            cp=CP,
            k=K,
            spatial_lengths=SPATIAL_LENGTHS,
            Q=source,
        )

        residual_values.append(residual.detach())

    residual_values = torch.cat(residual_values)

    raw_pde_rmse = torch.sqrt(
        torch.mean(residual_values ** 2)
    ).item()

    print("\nINDEPENDENT PHYSICS VALIDATION")
    print("--------------------------------")
    print(f"Raw PDE residual RMSE: {raw_pde_rmse:.6f} W/m^3")
    print(
        f"Normalized PDE residual RMSE: "
        f"{raw_pde_rmse / 1_000_000:.8f}"
    )


if __name__ == "__main__":
    evaluate()
