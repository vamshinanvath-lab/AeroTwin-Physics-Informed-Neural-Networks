import json
import sys
from pathlib import Path

import numpy as np
import torch
import trimesh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from aerotwin.models.geometry_temperature_pinn import GeometryTemperaturePINN

CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "geometry_normalized"
    / "geometry_temperature_pinn_normalized.pt"
)

STL_FILE = (
    PROJECT_ROOT
    / "data"
    / "cad"
    / "AeroTwin_TB01.stl"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "frontend"
    / "public"
    / "aerotwin_temperature_field.json"
)

SIMULATION_TIME = 0.5
BATCH_SIZE = 512


def main():
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    if not STL_FILE.exists():
        raise FileNotFoundError(f"CAD mesh not found: {STL_FILE}")

    print("Loading AeroTwin-TB01 STL mesh...")

    mesh = trimesh.load_mesh(STL_FILE, process=True)

    if not mesh.is_watertight:
        raise RuntimeError("CAD mesh is not watertight.")

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    extent = maximum - minimum

    if np.any(extent <= 0):
        raise RuntimeError("Invalid CAD bounding box.")

    normalized_vertices = (vertices - minimum) / extent

    print("Vertices:", len(vertices))
    print("Faces:", len(faces))
    print("Simulation time:", SIMULATION_TIME, "seconds")

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True,
    )

    dtype = torch.float64

    model = GeometryTemperaturePINN().to(dtype=dtype)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = []

    print("Predicting temperature at CAD mesh vertices...")

    with torch.no_grad():
        for start in range(0, len(vertices), BATCH_SIZE):

            end = min(start + BATCH_SIZE, len(vertices))

            spatial_batch = torch.tensor(
                normalized_vertices[start:end],
                dtype=dtype,
            )

            time_batch = torch.full(
                (len(spatial_batch), 1),
                SIMULATION_TIME,
                dtype=dtype,
            )

            coordinates = torch.cat(
                [spatial_batch, time_batch],
                dim=1,
            )

            temperature = model(coordinates)

            predictions.extend(
                temperature.flatten().cpu().numpy().tolist()
            )

    predictions = np.asarray(predictions, dtype=np.float64)

    if len(predictions) != len(vertices):
        raise RuntimeError("Temperature count does not match mesh vertices.")

    if not np.isfinite(predictions).all():
        raise RuntimeError("Non-finite temperature predictions detected.")

    output = {
        "model": "AeroTwin Geometry-Aware Normalized PyTorch PINN",
        "geometry": "AeroTwin-TB01",
        "simulation_type": "Synthetic manufactured heat-equation demonstration",
        "temperature_unit": "K",
        "geometry_unit": "mm",
        "simulation_time_seconds": SIMULATION_TIME,
        "vertex_count": int(len(vertices)),
        "face_count": int(len(faces)),
        "temperature_min": float(predictions.min()),
        "temperature_max": float(predictions.max()),
        "vertices": vertices.tolist(),
        "faces": faces.tolist(),
        "temperatures": predictions.tolist(),
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file)

    print("\n===== AEROTWIN PINN TEMPERATURE EXPORT =====")
    print("Geometry:", output["geometry"])
    print("Vertices:", len(vertices))
    print("Faces:", len(faces))
    print("Simulation time:", SIMULATION_TIME, "seconds")
    print(f"Minimum temperature: {predictions.min():.4f} K")
    print(f"Maximum temperature: {predictions.max():.4f} K")
    print("Output:", OUTPUT_FILE)
    print("\nAEROTWIN_PINN_TEMPERATURE_EXPORT_SUCCESS")


if __name__ == "__main__":
    main()
