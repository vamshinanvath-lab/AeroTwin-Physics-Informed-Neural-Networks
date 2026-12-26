import math
import torch


# Synthetic demonstration parameters only.
T_REFERENCE = 300.0
TEMPERATURE_AMPLITUDE = 100.0
DECAY_RATE = 0.1

RHO = 2.0
CP = 3.0
K = 0.5

# Actual AeroTwin-TB01 CAD extents in metres.
SPATIAL_LENGTHS = (
    0.065,
    0.02485825252532959,
    0.1325,
)


def analytical_temperature(coordinates):
    """
    Exact synthetic temperature solution.

    Input: [x_norm, y_norm, z_norm, time_seconds]
    Output: temperature in kelvin.
    """

    x = coordinates[:, 0:1]
    y = coordinates[:, 1:2]
    z = coordinates[:, 2:3]
    t = coordinates[:, 3:4]

    spatial_shape = (
        torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )

    return (
        T_REFERENCE
        + TEMPERATURE_AMPLITUDE
        * torch.exp(-DECAY_RATE * t)
        * spatial_shape
    )


def analytical_heat_source(coordinates):
    """
    Manufactured volumetric heat source in W/m^3.

    Derived so analytical_temperature exactly satisfies
    the transient 3D heat equation.
    """

    x = coordinates[:, 0:1]
    y = coordinates[:, 1:2]
    z = coordinates[:, 2:3]
    t = coordinates[:, 3:4]

    lx, ly, lz = SPATIAL_LENGTHS

    spatial_shape = (
        torch.sin(math.pi * x)
        * torch.sin(math.pi * y)
        * torch.sin(math.pi * z)
    )

    inverse_length_sum = (
        1.0 / lx**2
        + 1.0 / ly**2
        + 1.0 / lz**2
    )

    coefficient = (
        K * math.pi**2 * inverse_length_sum
        - RHO * CP * DECAY_RATE
    )

    return (
        TEMPERATURE_AMPLITUDE
        * torch.exp(-DECAY_RATE * t)
        * spatial_shape
        * coefficient
    )
