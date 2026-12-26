
import numpy as np

from aerotwin.geometry.domain import ComputationalDomain


def sample_collocation_points(
    num_points: int,
    domain: ComputationalDomain,
    x_airfoil: np.ndarray,
    y_upper: np.ndarray,
    y_lower: np.ndarray,
    seed: int = 42,
):
    """
    Generate random collocation points in the fluid domain.

    Points inside the solid airfoil are excluded.

    Returns
    -------
    numpy.ndarray
        Array of shape (num_points, 2), containing x and y.
    """

    if num_points <= 0:
        raise ValueError("num_points must be positive.")

    if not (
        len(x_airfoil) == len(y_upper) == len(y_lower)
        and len(x_airfoil) >= 2
    ):
        raise ValueError("Airfoil coordinate arrays must have equal lengths.")

    if not np.all(np.diff(x_airfoil) > 0):
        raise ValueError("Airfoil x coordinates must be increasing.")

    if x_airfoil[0] < domain.x_min or x_airfoil[-1] > domain.x_max:
        raise ValueError("Airfoil must lie inside the domain.")

    rng = np.random.default_rng(seed)
    accepted_points = []

    accepted_count = 0

    while accepted_count < num_points:

        remaining = num_points - accepted_count
        batch_size = max(2 * remaining, 1000)

        x_random = rng.uniform(
            domain.x_min, domain.x_max, batch_size
        )

        y_random = rng.uniform(
            domain.y_min, domain.y_max, batch_size
        )

        # Check whether points are inside the airfoil.
        inside_chord = (
            (x_random >= x_airfoil[0])
            & (x_random <= x_airfoil[-1])
        )

        upper_boundary = np.interp(
            x_random, x_airfoil, y_upper
        )

        lower_boundary = np.interp(
            x_random, x_airfoil, y_lower
        )

        inside_airfoil = (
            inside_chord
            & (y_random >= lower_boundary)
            & (y_random <= upper_boundary)
        )

        # Keep points outside the solid airfoil.
        valid = ~inside_airfoil

        new_points = np.column_stack(
            (x_random[valid], y_random[valid])
        )

        accepted_points.append(new_points)
        accepted_count += len(new_points)

    points = np.vstack(accepted_points)

    return points[:num_points]
