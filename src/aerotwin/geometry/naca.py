
import numpy as np


def generate_naca0012(
    chord: float = 1.0,
    num_points: int = 200,
    closed_trailing_edge: bool = True,
):
    """
    Generate NACA 0012 airfoil coordinates.

    Parameters
    ----------
    chord : float
        Airfoil chord length in metres.
    num_points : int
        Number of coordinate points per surface.
    closed_trailing_edge : bool
        Use a closed or finite-thickness trailing edge.

    Returns
    -------
    tuple
        x, y_upper, y_lower as NumPy arrays.
    """

    if chord <= 0:
        raise ValueError("Chord must be positive.")

    if num_points < 3:
        raise ValueError("At least 3 points are required.")

    # 1. Cosine spacing
    beta = np.linspace(0.0, np.pi, num_points)
    x_normalized = (1.0 - np.cos(beta)) / 2.0

    # 2. NACA 0012 thickness ratio
    thickness_ratio = 0.12

    # 3. Trailing-edge coefficient
    trailing_edge_coefficient = (
        -0.1036 if closed_trailing_edge else -0.1015
    )

    # 4. Calculate half-thickness distribution
    y_thickness = 5.0 * thickness_ratio * (
        0.2969 * np.sqrt(x_normalized)
        - 0.1260 * x_normalized
        - 0.3516 * x_normalized**2
        + 0.2843 * x_normalized**3
        + trailing_edge_coefficient * x_normalized**4
    )

    # 5. Convert normalized coordinates into physical dimensions
    x = chord * x_normalized
    y_upper = chord * y_thickness
    y_lower = -chord * y_thickness

    return x, y_upper, y_lower
