import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.training.deepxde_training import (
    build_training_model,
    ALPHA,
)

CHECKPOINTS = {
    "original": PROJECT_ROOT / "results" / "deepxde_thermal_pinn-1000.pt",
    "weighted": PROJECT_ROOT / "results" / "deepxde_thermal_weighted-1000.pt",
    "balanced": PROJECT_ROOT / "results" / "deepxde_thermal_balanced-1000.pt",
    "experiment4": PROJECT_ROOT / "results" / "deepxde_thermal_experiment4-1000.pt",
    "experiment5": PROJECT_ROOT / "results" / "deepxde_thermal_experiment5-1000.pt",
}

OUTPUT_FILE = PROJECT_ROOT / "results" / "deepxde_model_comparison.csv"


def analytical_temperature(coordinates):
    x = coordinates[:, 0:1]
    y = coordinates[:, 1:2]
    z = coordinates[:, 2:3]
    t = coordinates[:, 3:4]

    return (
        np.exp(-3.0 * ALPHA * np.pi**2 * t)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
        * np.sin(np.pi * z)
    )


def calculate_metrics(exact, predicted):
    errors = predicted - exact

    return {
        "MAE": float(np.mean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.mean(errors**2))),
        "Relative_L2": float(
            np.linalg.norm(errors) / np.linalg.norm(exact)
        ),
        "Maximum_absolute_error": float(np.max(np.abs(errors))),
    }


def evaluate_model(name, checkpoint, coordinates, exact):
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"{name} checkpoint not found: {checkpoint}"
        )

    print(f"\nEvaluating {name} model...")

    model = build_training_model()
    model.restore(str(checkpoint))

    predicted = model.predict(coordinates)
    metrics = calculate_metrics(exact, predicted)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.8f}")

    return predicted, metrics


def main():
    rng = np.random.default_rng(42)

    coordinates = rng.uniform(
        low=[0.0, 0.0, 0.0, 0.0],
        high=[1.0, 1.0, 1.0, 1.0],
        size=(10000, 4),
    )

    exact = analytical_temperature(coordinates)

    predictions = {}
    metrics = {}

    for name, checkpoint in CHECKPOINTS.items():
        predictions[name], metrics[name] = evaluate_model(
            name, checkpoint, coordinates, exact
        )

    print("\n========== FIVE-MODEL COMPARISON ==========")

    comparison = pd.DataFrame(metrics).T
    print(comparison.to_string())

    results = pd.DataFrame({
        "x": coordinates[:, 0],
        "y": coordinates[:, 1],
        "z": coordinates[:, 2],
        "t": coordinates[:, 3],
        "exact_temperature": exact[:, 0],
    })

    for name, predicted in predictions.items():
        results[f"{name}_prediction"] = predicted[:, 0]
        results[f"{name}_absolute_error"] = np.abs(
            predicted[:, 0] - exact[:, 0]
        )

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nTest points:", len(coordinates))
    print("All five model predictions saved.")
    print("Comparison CSV saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
