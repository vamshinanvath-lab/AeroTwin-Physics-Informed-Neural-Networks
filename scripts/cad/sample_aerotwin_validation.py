import numpy as np
import pandas as pd
import trimesh

from pathlib import Path

STL_PATH = Path("data/cad/AeroTwin_TB01.stl")
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_POINTS = 5000
BATCH_SIZE = 500
SEED = 2026
MAX_ITERATIONS = 10000

rng = np.random.default_rng(SEED)

print("Loading AeroTwin-TB01 CAD mesh...")

mesh = trimesh.load_mesh(STL_PATH, process=True)

if not mesh.is_watertight:
    raise RuntimeError("CAD mesh is not watertight.")

minimum = mesh.bounds[0]
maximum = mesh.bounds[1]
extent = maximum - minimum

if np.any(extent <= 0):
    raise RuntimeError("Invalid CAD bounding box.")

accepted_points = []
accepted_count = 0
iteration = 0

print("Generating independent validation points...")
print("Target:", TARGET_POINTS)
print("Random seed:", SEED)

while accepted_count < TARGET_POINTS:

    iteration += 1

    if iteration > MAX_ITERATIONS:
        raise RuntimeError("Maximum sampling iterations exceeded.")

    candidates = rng.uniform(
        low=minimum,
        high=maximum,
        size=(BATCH_SIZE, 3),
    )

    inside = mesh.contains(candidates)
    valid_points = candidates[inside]

    remaining = TARGET_POINTS - accepted_count
    valid_points = valid_points[:remaining]

    if len(valid_points):
        accepted_points.append(valid_points)
        accepted_count += len(valid_points)

    if iteration % 10 == 0 or accepted_count >= TARGET_POINTS:
        print(
            f"Iteration {iteration}: "
            f"{accepted_count}/{TARGET_POINTS}"
        )

points = np.vstack(accepted_points)

data = pd.DataFrame({
    "x_mm": points[:, 0],
    "y_mm": points[:, 1],
    "z_mm": points[:, 2],
})

# Normalize using exactly the same CAD bounding box.
for index, axis in enumerate(["x", "y", "z"]):
    data[f"{axis}_norm"] = (
        data[f"{axis}_mm"] - minimum[index]
    ) / extent[index]

data["point_type"] = "validation_interior"

output_path = (
    OUTPUT_DIR / "aerotwin_validation_interior_normalized.csv"
)

data.to_csv(output_path, index=False)

normalized = data[["x_norm", "y_norm", "z_norm"]].to_numpy()

if not np.isfinite(normalized).all():
    raise RuntimeError("Validation coordinates contain non-finite values.")

if np.any(normalized < 0) or np.any(normalized > 1):
    raise RuntimeError("Validation coordinates outside [0, 1].")

print("\n===== VALIDATION SAMPLING REPORT =====")
print("Validation points:", len(data))
print("Coordinate shape:", normalized.shape)
print("All finite:", np.isfinite(normalized).all())
print("Normalized minimum:", normalized.min(axis=0))
print("Normalized maximum:", normalized.max(axis=0))
print("CAD watertight:", mesh.is_watertight)
print("Output:", output_path)

print("\nAEROTWIN_VALIDATION_SAMPLING_SUCCESS")
