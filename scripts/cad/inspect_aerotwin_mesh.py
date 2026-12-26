import trimesh
from pathlib import Path

stl_path = Path("data/cad/AeroTwin_TB01.stl")

mesh = trimesh.load_mesh(stl_path, process=True)

print("\n===== AEROTWIN-TB01 MESH REPORT =====")
print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))
print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Mesh volume:", mesh.volume, "mm^3")
print("Bounding box (mm):")
print(mesh.bounds)
print("Dimensions (mm):", mesh.extents)
print("Mesh valid:", mesh.is_volume)

if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
    raise RuntimeError("STL mesh is empty.")

print("\nAEROTWIN_MESH_INSPECTION_COMPLETED")
