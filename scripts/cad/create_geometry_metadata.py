import json
import trimesh
from pathlib import Path

mesh = trimesh.load_mesh(
    "data/cad/AeroTwin_TB01.stl",
    process=True
)

minimum = mesh.bounds[0]
maximum = mesh.bounds[1]
extent = maximum - minimum

metadata = {
    "model_name": "AeroTwin-TB01",
    "geometry_type": "custom_parametric_gas_turbine_blade",
    "source_unit": "mm",
    "physical_unit": "m",
    "bounding_box": {
        "minimum_mm": minimum.tolist(),
        "maximum_mm": maximum.tolist(),
        "extent_mm": extent.tolist(),
        "extent_m": (extent / 1000.0).tolist()
    },
    "mesh": {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "volume_mm3": float(mesh.volume)
    },
    "normalization": {
        "method": "min_max",
        "range": [0.0, 1.0]
    }
}

output = Path("data/processed/aerotwin_geometry_metadata.json")
output.parent.mkdir(parents=True, exist_ok=True)

output.write_text(json.dumps(metadata, indent=4))

print("Geometry metadata saved:", output)
print("Physical dimensions (m):", metadata["bounding_box"]["extent_m"])
print("AEROTWIN_METADATA_SUCCESS")
