from pathlib import Path

import numpy as np
import pandas as pd
import torch

from aerotwin.models.geometry_temperature_pinn import GeometryTemperaturePINN

from aerotwin.physics.geometry_heat_equation import (
    geometry_heat_equation_residual,
)

from aerotwin.physics.synthetic_thermal_case import (
    analytical_temperature,
    analytical_heat_source,
    SPATIAL_LENGTHS,
    T_REFERENCE,
    TEMPERATURE_AMPLITUDE,
    RHO,
    CP,
    K,
)


def load_points(path):
    data = pd.read_csv(path)

    required = ["x_norm", "y_norm", "z_norm"]

    if not all(column in data.columns for column in required):
        raise ValueError(f"Missing required columns in {path}")

    points = data[required].to_numpy(dtype=np.float64)

    if len(points) == 0 or not np.isfinite(points).all():
        raise ValueError(f"Invalid or empty point dataset: {path}")

    if np.any(points < 0.0) or np.any(points > 1.0):
        raise ValueError(f"Normalized coordinates outside [0, 1]: {path}")

    return torch.tensor(points, dtype=torch.float64)


def train_geometry_pinn_normalized(
    iterations=1000,
    batch_size=128,
    learning_rate=0.001,
    seed=42,
):
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cpu")
    dtype = torch.float64

    interior_points = load_points(
        "data/processed/aerotwin_interior_normalized.csv"
    ).to(device)

    surface_points = load_points(
        "data/processed/aerotwin_surface_normalized.csv"
    ).to(device)

    model = GeometryTemperaturePINN().to(
        device=device,
        dtype=dtype,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    time_min = 0.0
    time_max = 1.0

    pde_scale = 1_000_000.0
    temperature_scale = TEMPERATURE_AMPLITUDE

    n_interior = len(interior_points)
    n_surface = len(surface_points)

    history = []

    print("AeroTwin-TB01 normalized-temperature PINN training")
    print("Device:", device)
    print("Precision:", dtype)
    print("Interior points:", n_interior)
    print("Surface points:", n_surface)
    print("Iterations:", iterations)
    print("Batch size:", batch_size)
    print("Learning rate:", learning_rate)

    for step in range(1, iterations + 1):

        model.train()
        optimizer.zero_grad()

        # Interior collocation points.
        interior_indices = torch.randint(
            0, n_interior, (batch_size,)
        )

        spatial_interior = interior_points[interior_indices]

        time_interior = torch.rand(
            batch_size, 1, dtype=dtype
        ) * (time_max - time_min) + time_min

        interior_coordinates = torch.cat(
            [spatial_interior, time_interior], dim=1
        ).requires_grad_(True)

        source = analytical_heat_source(interior_coordinates)

        residual = geometry_heat_equation_residual(
            model=model,
            coordinates=interior_coordinates,
            rho=RHO,
            cp=CP,
            k=K,
            spatial_lengths=SPATIAL_LENGTHS,
            Q=source,
        )

        pde_loss = torch.mean(
            (residual / pde_scale) ** 2
        )

        # Initial condition.
        initial_time = torch.zeros(
            batch_size, 1, dtype=dtype
        )

        initial_coordinates = torch.cat(
            [spatial_interior, initial_time], dim=1
        )

        initial_target = analytical_temperature(
            initial_coordinates
        )

        initial_prediction = model(initial_coordinates)

        initial_loss = torch.mean(
            (
                (initial_prediction - initial_target)
                / temperature_scale
            ) ** 2
        )

        # Boundary condition on CAD surface.
        surface_indices = torch.randint(
            0, n_surface, (batch_size,)
        )

        spatial_surface = surface_points[surface_indices]

        surface_time = torch.rand(
            batch_size, 1, dtype=dtype
        ) * (time_max - time_min) + time_min

        surface_coordinates = torch.cat(
            [spatial_surface, surface_time], dim=1
        )

        surface_target = analytical_temperature(
            surface_coordinates
        )

        surface_prediction = model(surface_coordinates)

        boundary_loss = torch.mean(
            (
                (surface_prediction - surface_target)
                / temperature_scale
            ) ** 2
        )

        total_loss = (
            pde_loss
            + initial_loss
            + boundary_loss
        )

        total_loss.backward()

        gradient_squared_sum = 0.0

        for parameter in model.parameters():
            if parameter.grad is not None:
                gradient_squared_sum += (
                    parameter.grad.detach().norm(2).item() ** 2
                )

        gradient_norm = gradient_squared_sum ** 0.5

        optimizer.step()

        history.append({
            "step": step,
            "total_loss": total_loss.item(),
            "pde_loss": pde_loss.item(),
            "initial_loss": initial_loss.item(),
            "boundary_loss": boundary_loss.item(),
            "gradient_norm": gradient_norm,
        })

        if step == 1 or step % 50 == 0:
            print(
                f"Step {step:4d}/{iterations} | "
                f"Total: {total_loss.item():.6e} | "
                f"PDE: {pde_loss.item():.6e} | "
                f"Initial: {initial_loss.item():.6e} | "
                f"Boundary: {boundary_loss.item():.6e} | "
                f"Grad: {gradient_norm:.6e}"
            )

    results_dir = Path("results/geometry_normalized")
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        results_dir / "geometry_temperature_pinn_normalized.pt"
    )

    history_path = results_dir / "training_history_normalized.csv"

    torch.save({
        "model_state_dict": model.state_dict(),
        "spatial_lengths": SPATIAL_LENGTHS,
        "time_bounds": (time_min, time_max),
        "temperature_reference": T_REFERENCE,
        "temperature_scale": temperature_scale,
        "synthetic_parameters": {
            "rho": RHO,
            "cp": CP,
            "k": K,
        },
        "iterations": iterations,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
    }, checkpoint_path)

    pd.DataFrame(history).to_csv(
        history_path,
        index=False,
    )

    print("\nTraining completed.")
    print("Checkpoint:", checkpoint_path)
    print("History:", history_path)
    print("Final total loss:", history[-1]["total_loss"])

    return model, history


if __name__ == "__main__":
    train_geometry_pinn_normalized()
