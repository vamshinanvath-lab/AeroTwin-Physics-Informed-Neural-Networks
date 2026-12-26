import trimesh
import numpy as np
import pandas as pd
from pathlib import Path

stl_path = Path("data/cad/AeroTwin_TB01.stl")
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

mesh = trimesh.load_mesh(stl_path, process=True)

if not mesh.is_watertight:
    raise RuntimeError("Mesh is not watertight.")

TARGET_POINTS = 10000
BATCH_SIZE = 500
SEED = 42
MAX_ITERATIONS = 10000

rng = np.random.default_rng(SEED)

minimum = mesh.bounds[0]
maximum = mesh.bounds[1]

accepted_points = []
accepted_count = 0
iteration = 0

print("Starting memory-efficient interior sampling...")
print("Target:", TARGET_POINTS)
print("Batch size:", BATCH_SIZE)

while accepted_count < TARGET_POINTS:

    iteration += 1

    if iteration > MAX_ITERATIONS:
        raise RuntimeError("Maximum sampling iterations exceeded.")

    candidates = rng.uniform(
        low=minimum,
        high=maximum,
        size=(BATCH_SIZE, 3)
    )

    inside = mesh.contains(candidates)
    valid_points = candidates[inside]

    remaining = TARGET_POINTS - accepted_count
    valid_points = valid_points[:remaining]

    if len(valid_points) > 0:
        accepted_points.append(valid_points)
        accepted_count += len(valid_points)

    if iteration % 10 == 0 or accepted_count >= TARGET_POINTS:
        print(
            f"Iteration {iteration}: "
            f"{accepted_count}/{TARGET_POINTS} accepted"
        )

points = np.vstack(accepted_points)

data = pd.DataFrame({
    "x_mm": points[:, 0],
    "y_mm": points[:, 1],
    "z_mm": points[:, 2]
})

output_path = output_dir / "aerotwin_interior_points.csv"
data.to_csv(output_path, index=False)

print("\n===== INTERIOR SAMPLING REPORT =====")
print("Interior points:", len(points))
print("Coordinate shape:", points.shape)
print("All finite:", np.isfinite(points).all())
print("Output:", output_path)
print("Minimum:", points.min(axis=0))
print("Maximum:", points.max(axis=0))
print("Iterations:", iteration)

print("\nAEROTWIN_INTERIOR_SAMPLING_SUCCESS")
