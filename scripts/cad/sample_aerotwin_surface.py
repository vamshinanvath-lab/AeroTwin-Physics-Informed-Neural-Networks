import trimesh
import numpy as np
import pandas as pd
from pathlib import Path

# Paths
stl_path = Path("data/cad/AeroTwin_TB01.stl")
output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

# Load mesh
mesh = trimesh.load_mesh(stl_path, process=True)

# Configuration
SURFACE_POINT_COUNT = 10000
SEED = 42

# Sample points uniformly over the mesh surface area
points, face_indices = trimesh.sample.sample_surface(
    mesh,
    SURFACE_POINT_COUNT,
    seed=SEED
)

# Get the normal of the triangle containing each sampled point
normals = mesh.face_normals[face_indices]

# Store coordinates and normals
data = pd.DataFrame({
    "x_mm": points[:, 0],
    "y_mm": points[:, 1],
    "z_mm": points[:, 2],
    "normal_x": normals[:, 0],
    "normal_y": normals[:, 1],
    "normal_z": normals[:, 2],
    "face_index": face_indices
})

output_path = output_dir / "aerotwin_surface_points.csv"
data.to_csv(output_path, index=False)

print("===== AEROTWIN SURFACE SAMPLING =====")
print("Mesh vertices:", len(mesh.vertices))
print("Mesh faces:", len(mesh.faces))
print("Surface points generated:", len(points))
print("Coordinate shape:", points.shape)
print("Output:", output_path)
print("All coordinates finite:", np.isfinite(points).all())
print("All normals finite:", np.isfinite(normals).all())

print("\nCoordinate ranges:")
print(data[["x_mm", "y_mm", "z_mm"]].agg(["min", "max"]))

print("\nAEROTWIN_SURFACE_SAMPLING_SUCCESS")
