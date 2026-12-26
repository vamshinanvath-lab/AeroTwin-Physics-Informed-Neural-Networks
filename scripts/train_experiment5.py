import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.training.deepxde_training import train_model


def generate_targeted_anchors(seed=2026):
    rng = np.random.default_rng(seed)

    # 1,000 points near spatial boundaries
    boundary_points = rng.uniform(0.0, 1.0, size=(1000, 4))

    axes = rng.integers(0, 3, size=1000)
    sides = rng.integers(0, 2, size=1000)

    for i in range(1000):
        if sides[i] == 0:
            boundary_points[i, axes[i]] = rng.uniform(0.0, 0.05)
        else:
            boundary_points[i, axes[i]] = rng.uniform(0.95, 1.0)

    # 1,000 points in early-time region
    early_time_points = rng.uniform(
        low=[0.0, 0.0, 0.0, 0.0],
        high=[1.0, 1.0, 1.0, 0.05],
        size=(1000, 4),
    )

    anchors = np.vstack([
        boundary_points,
        early_time_points,
    ]).astype(np.float32)

    return anchors


def main():
    anchors = generate_targeted_anchors()

    print("Targeted anchor shape:", anchors.shape)
    print("Boundary-adjacent anchors:", 1000)
    print("Early-time anchors:", 1000)
    print("Minimum coordinates:", anchors.min(axis=0))
    print("Maximum coordinates:", anchors.max(axis=0))

    anchor_file = (
        PROJECT_ROOT / "results" / "experiment5_anchor_points.csv"
    )
    np.savetxt(
        anchor_file,
        anchors,
        delimiter=",",
        header="x,y,z,t",
        comments="",
    )

    print("Anchor points saved:", anchor_file)

    train_model(
        iterations=1000,
        save_path=str(
            PROJECT_ROOT / "results" / "deepxde_thermal_experiment5"
        ),
        loss_weights=(1.0, 3.0, 3.0),
        anchors=anchors,
    )


if __name__ == "__main__":
    main()
