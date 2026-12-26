import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def load_geometry_training_data(
    points_path,
    metadata_path,
    time_bounds,
    seed=42,
):
    """
    Load normalized AeroTwin-TB01 interior points and
    attach a reproducible physical time coordinate.

    Returns
    -------
    coordinates : torch.Tensor
        Shape (N, 4): x_norm, y_norm, z_norm, t.

    spatial_lengths : tuple
        Physical CAD dimensions (Lx, Ly, Lz), in metres.
    """

    points_path = Path(points_path)
    metadata_path = Path(metadata_path)

    if not points_path.exists():
        raise FileNotFoundError(points_path)

    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    if len(time_bounds) != 2:
        raise ValueError("time_bounds must contain two values.")

    t_min, t_max = time_bounds

    if not np.isfinite(t_min) or not np.isfinite(t_max):
        raise ValueError("Time bounds must be finite.")

    if t_min >= t_max:
        raise ValueError("Invalid time interval.")

    data = pd.read_csv(points_path)

    required_columns = [
        "x_norm",
        "y_norm",
        "z_norm",
        "point_type",
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing CSV columns: {missing}")

    if data.empty:
        raise ValueError("Interior point dataset is empty.")

    if not (data["point_type"] == "interior").all():
        raise ValueError("Dataset contains non-interior points.")

    spatial_points = data[
        ["x_norm", "y_norm", "z_norm"]
    ].to_numpy(dtype=np.float64)

    if not np.isfinite(spatial_points).all():
        raise ValueError("Spatial coordinates contain invalid values.")

    if np.any(spatial_points < 0.0) or np.any(spatial_points > 1.0):
        raise ValueError("Normalized coordinates must be in [0, 1].")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    try:
        spatial_lengths = tuple(
            float(value)
            for value in metadata["bounding_box"]["extent_m"]
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            "Geometry metadata does not contain valid extent_m values."
        ) from error

    if len(spatial_lengths) != 3 or not np.isfinite(spatial_lengths).all():
        raise ValueError("Invalid CAD spatial dimensions.")

    if any(length <= 0 for length in spatial_lengths):
        raise ValueError("CAD spatial dimensions must be positive.")

    rng = np.random.default_rng(seed)

    time_values = rng.uniform(
        t_min,
        t_max,
        size=(len(spatial_points), 1),
    )

    coordinates = np.column_stack(
        (spatial_points, time_values)
    )

    coordinates = torch.tensor(
        coordinates,
        dtype=torch.float32,
    )

    return coordinates, spatial_lengths
