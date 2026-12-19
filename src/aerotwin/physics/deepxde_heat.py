
import deepxde as dde


def heat_equation_pde(rho, cp, k, Q=0.0):
    """
    Define the 3D transient heat equation for a DeepXDE PINN.

    Inputs:
        x, y, z: Spatial coordinates
        t: Time
        T: Predicted temperature

    Governing equation:
        rho * cp * dT/dt = k * Laplacian(T) + Q

    Returns:
        PDE residual for DeepXDE.
    """

    if rho <= 0 or cp <= 0 or k <= 0:
        raise ValueError(
            "Density, specific heat, and conductivity must be positive."
        )

    def pde(coordinates, temperature):
        dT_dt = dde.grad.jacobian(
            temperature, coordinates, i=0, j=3
        )

        d2T_dx2 = dde.grad.hessian(
            temperature, coordinates, component=0, i=0, j=0
        )

        d2T_dy2 = dde.grad.hessian(
            temperature, coordinates, component=0, i=1, j=1
        )

        d2T_dz2 = dde.grad.hessian(
            temperature, coordinates, component=0, i=2, j=2
        )

        laplacian_T = d2T_dx2 + d2T_dy2 + d2T_dz2

        residual = rho * cp * dT_dt - k * laplacian_T - Q

        return residual

    return pde