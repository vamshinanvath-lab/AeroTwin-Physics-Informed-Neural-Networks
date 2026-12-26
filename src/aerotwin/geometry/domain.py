
from dataclasses import dataclass


@dataclass
class ComputationalDomain:
    """
    Rectangular computational domain around an airfoil.

    All dimensions are expressed in the same length unit
    as the airfoil chord.
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self):
        if self.x_min >= self.x_max:
            raise ValueError("x_min must be smaller than x_max.")

        if self.y_min >= self.y_max:
            raise ValueError("y_min must be smaller than y_max.")

    @property
    def width(self):
        return self.x_max - self.x_min

    @property
    def height(self):
        return self.y_max - self.y_min


def create_domain(
    chord: float = 1.0,
    upstream: float = 5.0,
    downstream: float = 10.0,
    vertical: float = 5.0,
):
    """
    Create a rectangular domain around a NACA 0012 airfoil.

    Parameters
    ----------
    chord : float
        Airfoil chord length.
    upstream : float
        Distance before the leading edge in chord lengths.
    downstream : float
        Distance after the trailing edge in chord lengths.
    vertical : float
        Distance above and below the chord line in chord lengths.

    Returns
    -------
    ComputationalDomain
        Domain boundary coordinates.
    """

    if chord <= 0:
        raise ValueError("Chord must be positive.")

    if upstream <= 0 or downstream <= 0 or vertical <= 0:
        raise ValueError("Domain distances must be positive.")

    return ComputationalDomain(
        x_min=-upstream * chord,
        x_max=(1.0 + downstream) * chord,
        y_min=-vertical * chord,
        y_max=vertical * chord,
    )
