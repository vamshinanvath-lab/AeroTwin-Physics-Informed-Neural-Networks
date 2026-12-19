
import numpy as np


def sample_thermal_collocation_points(
    num_points: int,
    x_bounds: tuple[float, float],
    y_bounds: tuple[float, float],
    z_bounds: tuple[float, float],
    t_bounds: tuple[float, float],
    seed: int = 42,
) -> np.ndarray:
    """
    Generate random 3D thermal collocation points.

    Each point contains:
        x, y, z: Spatial coordinates
        t: Time

    The current implementation samples a rectangular spatial
    region and a specified time interval.

    This is a prototype sampler. Actual turbine blade geometry
    constraints will be added when CAD geometry is available.

    Returns
    -------
    numpy.ndarray
        Array of shape (num_points, 4).
    """

    if num_points <= 0:
        raise ValueError("num_points must be positive.")

    bounds = {
        "x": x_bounds,
        "y": y_bounds,
        "z": z_bounds,
        "t": t_bounds,
    }

    for name, limits in bounds.items():
        if len(limits) != 2:
            raise ValueError(f"{name}_bounds must contain two values.")

        lower, upper = limits

        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError(f"{name}_bounds must be finite.")

        if lower >= upper:
            raise ValueError(
                f"Lower {name} bound must be smaller than upper bound."
            )

    rng = np.random.default_rng(seed)

    x = rng.uniform(*x_bounds, size=num_points)
    y = rng.uniform(*y_bounds, size=num_points)
    z = rng.uniform(*z_bounds, size=num_points)
    t = rng.uniform(*t_bounds, size=num_points)

    points = np.column_stack((x, y, z, t))

    return points
