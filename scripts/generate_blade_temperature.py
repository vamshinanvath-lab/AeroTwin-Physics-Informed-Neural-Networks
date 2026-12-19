
import sys
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.training.deepxde_training import build_training_model

CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "deepxde_thermal_weighted-1000.pt"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "frontend"
    / "public"
    / "temperature_field.json"
)

SECTIONS = 36
POINTS_PER_SECTION = 48
SIMULATION_TIME = 0.1


def generate_blade_vertices():
    """Generate the same procedural blade vertices as App.jsx."""

    vertices = []

    for i in range(SECTIONS + 1):
        t = i / SECTIONS

        y = -2.2 + t * 4.4
        chord = 0.85 - t * 0.42
        thickness = 0.17 * (1 - t * 0.65)
        twist = t * 0.45

        for j in range(POINTS_PER_SECTION):
            angle = (j / POINTS_PER_SECTION) * np.pi * 2

            x = chord * np.cos(angle)
            z = thickness * np.sin(angle)

            rotated_x = (
                x * np.cos(twist) - z * np.sin(twist)
            )
            rotated_z = (
                x * np.sin(twist) + z * np.cos(twist)
            )

            vertices.append([rotated_x, y, rotated_z])

    return np.asarray(vertices, dtype=np.float32)


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            f"PINN checkpoint not found: {CHECKPOINT}"
        )

    print("Generating procedural blade vertices...")

    vertices = generate_blade_vertices()

    # Map blade coordinates into the PINN's normalized [0, 1] domain.
    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)

    normalized = (vertices - minimum) / (maximum - minimum)

    times = np.full(
        (len(vertices), 1),
        SIMULATION_TIME,
        dtype=np.float32,
    )

    coordinates = np.column_stack((normalized, times))

    print("Loading trained weighted PINN...")

    model = build_training_model(
        loss_weights=(1.0, 10.0, 10.0)
    )
    model.restore(str(CHECKPOINT))

    print("Predicting temperature at blade vertices...")

    predictions = model.predict(
        coordinates.astype(np.float32)
    ).flatten()

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "model": "weighted DeepXDE PINN",
        "simulation_time": SIMULATION_TIME,
        "vertex_count": int(len(vertices)),
        "temperature_min": float(predictions.min()),
        "temperature_max": float(predictions.max()),
        "temperatures": predictions.tolist(),
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=2)

    print("\n===== Blade Temperature Prediction =====")
    print("Vertices:", len(vertices))
    print("Simulation time:", SIMULATION_TIME)
    print(f"Minimum prediction: {predictions.min():.6f}")
    print(f"Maximum prediction: {predictions.max():.6f}")
    print("Output file:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
