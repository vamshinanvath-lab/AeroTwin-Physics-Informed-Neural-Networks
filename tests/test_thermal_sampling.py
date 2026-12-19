
import sys
from pathlib import Path

import numpy as np
import pytest

# Add the project src directory to Python's import path.
sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from aerotwin.geometry.thermal_sampling import (
    sample_thermal_collocation_points,
)


def test_thermal_collocation_point_shape():
    """Check that generated points have four columns: x, y, z, t."""

    points = sample_thermal_collocation_points(
        num_points=1000,
        x_bounds=(0.0, 1.0),
        y_bounds=(0.0, 2.0),
        z_bounds=(0.0, 3.0),
        t_bounds=(0.0, 10.0),
    )

    assert points.shape == (1000, 4)


def test_thermal_collocation_points_within_bounds():
    """Check that all generated points stay within specified bounds."""

    points = sample_thermal_collocation_points(
        num_points=1000,
        x_bounds=(0.0, 1.0),
        y_bounds=(-1.0, 1.0),
        z_bounds=(2.0, 5.0),
        t_bounds=(0.0, 10.0),
    )

    assert np.all((points[:, 0] >= 0.0) & (points[:, 0] <= 1.0))
    assert np.all((points[:, 1] >= -1.0) & (points[:, 1] <= 1.0))
    assert np.all((points[:, 2] >= 2.0) & (points[:, 2] <= 5.0))
    assert np.all((points[:, 3] >= 0.0) & (points[:, 3] <= 10.0))


def test_thermal_sampling_reproducibility():
    """Check that the same random seed produces identical points."""

    arguments = {
        "num_points": 100,
        "x_bounds": (0.0, 1.0),
        "y_bounds": (0.0, 1.0),
        "z_bounds": (0.0, 1.0),
        "t_bounds": (0.0, 5.0),
        "seed": 42,
    }

    points_a = sample_thermal_collocation_points(**arguments)
    points_b = sample_thermal_collocation_points(**arguments)

    assert np.array_equal(points_a, points_b)


def test_invalid_number_of_points():
    """Check that zero points raises a ValueError."""

    with pytest.raises(ValueError):
        sample_thermal_collocation_points(
            num_points=0,
            x_bounds=(0.0, 1.0),
            y_bounds=(0.0, 1.0),
            z_bounds=(0.0, 1.0),
            t_bounds=(0.0, 1.0),
        )


@pytest.mark.parametrize(
    "invalid_bounds",
    [
        (1.0, 0.0),
        (0.0, 0.0),
        (float("nan"), 1.0),
        (0.0, float("inf")),
    ],
)
def test_invalid_x_bounds(invalid_bounds):
    """Check that invalid x-coordinate bounds raise a ValueError."""

    with pytest.raises(ValueError):
        sample_thermal_collocation_points(
            num_points=100,
            x_bounds=invalid_bounds,
            y_bounds=(0.0, 1.0),
            z_bounds=(0.0, 1.0),
            t_bounds=(0.0, 1.0),
        )
