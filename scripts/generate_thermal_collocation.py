
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Add project src directory to Python import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.geometry.thermal_sampling import (
    sample_thermal_collocation_points,
)


def main():
    num_points = 10_000

    # Provisional normalized bounds for testing only.
    # Replace these when actual turbine geometry and time range
    # are confirmed.
    points = sample_thermal_collocation_points(
        num_points=num_points,
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 1.0),
        z_bounds=(0.0, 1.0),
        t_bounds=(0.0, 1.0),
        seed=42,
    )

    # Save generated coordinates as CSV.
    output_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "thermal_collocation_points.csv"

    np.savetxt(
        csv_path,
        points,
        delimiter=",",
        header="x,y,z,t",
        comments="",
    )

    # Create a 3D visualization.
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    scatter = ax.scatter(
        points[:, 0],
        points[:, 1],
        points[:, 2],
        c=points[:, 3],
        cmap="viridis",
        s=5,
        alpha=0.5,
    )

    ax.set_xlabel("X (normalized)")
    ax.set_ylabel("Y (normalized)")
    ax.set_zlabel("Z (normalized)")
    ax.set_title("10,000 Thermal Collocation Points")

    colorbar = fig.colorbar(scatter, ax=ax, shrink=0.65)
    colorbar.set_label("Time (normalized)")

    plt.tight_layout()

    plot_path = results_dir / "thermal_collocation_points.png"
    plt.savefig(plot_path, dpi=200)
    plt.close(fig)

    print(f"Generated points: {len(points)}")
    print(f"Array shape: {points.shape}")
    print(f"CSV saved: {csv_path}")
    print(f"3D plot saved: {plot_path}")
    print(f"All values finite: {np.isfinite(points).all()}")


if __name__ == "__main__":
    main()
