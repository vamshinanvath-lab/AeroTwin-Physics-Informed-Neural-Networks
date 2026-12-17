
import torch


def heat_equation_residual(
    model,
    coordinates,
    rho,
    cp,
    k,
    Q=0.0,
):
    """
    Calculate the 3D transient heat-equation residual.

    Parameters
    ----------
    model : torch.nn.Module
        Temperature PINN predicting T from x, y, z, t.

    coordinates : torch.Tensor
        Tensor of shape (N, 4), containing x, y, z, t.

    rho : float
        Material density.

    cp : float
        Specific heat capacity.

    k : float
        Thermal conductivity.

    Q : float
        Volumetric heat source.

    Returns
    -------
    torch.Tensor
        Heat-equation residual with shape (N, 1).
    """

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError(
            "Coordinates must have shape (N, 4): x, y, z, t."
        )

    if rho <= 0 or cp <= 0 or k <= 0:
        raise ValueError(
            "Density, specific heat, and conductivity must be positive."
        )

    # Enable automatic differentiation with respect to coordinates.
    if not coordinates.requires_grad:
        coordinates = coordinates.clone().detach().requires_grad_(True)

    # Predict temperature.
    T = model(coordinates)

    # First derivatives: dT/dx, dT/dy, dT/dz, dT/dt.
    first_derivatives = torch.autograd.grad(
        outputs=T,
        inputs=coordinates,
        grad_outputs=torch.ones_like(T),
        create_graph=True,
    )[0]

    dT_dt = first_derivatives[:, 3:4]

    # Calculate second spatial derivatives.
    second_derivatives = []

    for coordinate_index in range(3):
        second_gradient = torch.autograd.grad(
            outputs=first_derivatives[:, coordinate_index].sum(),
            inputs=coordinates,
            create_graph=True,
        )[0]

        second_derivatives.append(
            second_gradient[:, coordinate_index:coordinate_index + 1]
        )

    d2T_dx2 = second_derivatives[0]
    d2T_dy2 = second_derivatives[1]
    d2T_dz2 = second_derivatives[2]

    # Laplacian of temperature.
    laplacian_T = d2T_dx2 + d2T_dy2 + d2T_dz2

    # Heat-equation residual.
    residual = rho * cp * dT_dt - k * laplacian_T - Q

    return residual
