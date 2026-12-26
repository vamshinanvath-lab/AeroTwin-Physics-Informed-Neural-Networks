import numpy as np
import pandas as pd
import trimesh
from pathlib import Path

# Input files
surface_file = Path("data/processed/aerotwin_surface_points.csv")
interior_file = Path("data/processed/aerotwin_interior_points.csv")
stl_file = Path("data/cad/AeroTwin_TB01.stl")

# Output directory
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Load datasets
surface = pd.read_csv(surface_file)
interior = pd.read_csv(interior_file)

# Load actual CAD mesh bounds
mesh = trimesh.load_mesh(stl_file, process=True)

minimum = mesh.bounds[0]
maximum = mesh.bounds[1]
extent = maximum - minimum

if np.any(extent <= 0):
    raise ValueError("Invalid CAD bounding-box dimensions.")

# Normalize spatial coordinates
for dataset in (surface, interior):
    for i, axis in enumerate(["x", "y", "z"]):
        dataset[f"{axis}_norm"] = (
            dataset[f"{axis}_mm"] - minimum[i]
        ) / extent[i]

# Label point types
surface["point_type"] = "surface"
interior["point_type"] = "interior"

# Save separate normalized datasets
surface.to_csv(
    output_dir / "aerotwin_surface_normalized.csv",
    index=False
)

interior.to_csv(
    output_dir / "aerotwin_interior_normalized.csv",
    index=False
)

# Combine datasets
combined = pd.concat(
    [interior, surface],
    ignore_index=True
)

combined.to_csv(
    output_dir / "aerotwin_cad_coordinates.csv",
    index=False
)

print("\n===== CAD COORDINATE NORMALIZATION =====")
print("Surface points:", len(surface))
print("Interior points:", len(interior))
print("Combined points:", len(combined))

print("\nActual CAD bounds:")
print("Minimum:", minimum)
print("Maximum:", maximum)
print("Extent:", extent)

print("\nNormalized coordinate ranges:")
print(combined[["x_norm", "y_norm", "z_norm"]].agg(["min", "max"]))

print("\nAll normalized coordinates finite:",
      np.isfinite(combined[["x_norm", "y_norm", "z_norm"]].to_numpy()).all())

print("\nAEROTWIN_COORDINATE_NORMALIZATION_SUCCESS")
