import torch


def geometry_heat_equation_residual(
    model,
    coordinates,
    rho,
    cp,
    k,
    spatial_lengths,
    Q=0.0,
):
    """
    Calculate the 3D transient heat-equation residual
    using normalized CAD spatial coordinates.

    Parameters
    ----------
    model : torch.nn.Module
        Model predicting temperature from [x_norm, y_norm, z_norm, t].

    coordinates : torch.Tensor
        Shape (N, 4). Spatial coordinates are normalized to [0, 1].
        Time is in physical seconds and is not normalized.

    rho : float
        Material density in kg/m^3.

    cp : float
        Specific heat capacity in J/(kg K).

    k : float
        Thermal conductivity in W/(m K).

    spatial_lengths : tuple
        Physical CAD extents (Lx, Ly, Lz), in metres.

    Q : float
        Volumetric heat source in W/m^3.

    Returns
    -------
    torch.Tensor
        Heat-equation residual with shape (N, 1), in W/m^3.
    """

    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError(
            "Coordinates must have shape (N, 4): "
            "x_norm, y_norm, z_norm, t."
        )

    if coordinates.shape[0] == 0:
        raise ValueError("Coordinates must contain at least one point.")

    if not torch.isfinite(coordinates).all():
        raise ValueError("Coordinates must contain only finite values.")

    if rho <= 0 or cp <= 0 or k <= 0:
        raise ValueError(
            "Density, specific heat, and conductivity must be positive."
        )

    if len(spatial_lengths) != 3:
        raise ValueError(
            "spatial_lengths must contain (Lx, Ly, Lz)."
        )

    lengths = torch.as_tensor(
        spatial_lengths,
        dtype=coordinates.dtype,
        device=coordinates.device,
    )

    if not torch.isfinite(lengths).all() or torch.any(lengths <= 0):
        raise ValueError("All spatial lengths must be finite and positive.")

    heat_source = torch.as_tensor(
        Q,
        dtype=coordinates.dtype,
        device=coordinates.device,
    )

    if not torch.isfinite(heat_source).all():
        raise ValueError("Heat source Q must contain only finite values.")

    if heat_source.ndim > 2:
        raise ValueError(
            "Heat source Q must be a scalar or a tensor of shape (N, 1)."
        )

    if heat_source.ndim == 2 and heat_source.shape != (coordinates.shape[0], 1):
        raise ValueError("Heat source tensor must have shape (N, 1).")

    if heat_source.ndim == 1 and heat_source.shape[0] != coordinates.shape[0]:
        raise ValueError("Heat source vector must contain one value per point.")

    if heat_source.ndim == 1:
        heat_source = heat_source.unsqueeze(1)

    if not coordinates.requires_grad:
        coordinates = coordinates.clone().detach().requires_grad_(True)

    temperature = model(coordinates)

    if temperature.ndim != 2 or temperature.shape != (coordinates.shape[0], 1):
        raise ValueError("Model must return temperature with shape (N, 1).")

    first_derivatives = torch.autograd.grad(
        outputs=temperature,
        inputs=coordinates,
        grad_outputs=torch.ones_like(temperature),
        create_graph=True,
    )[0]

    dT_dt = first_derivatives[:, 3:4]

    second_derivatives = []

    for index in range(3):
        second_gradient = torch.autograd.grad(
            outputs=first_derivatives[:, index].sum(),
            inputs=coordinates,
            create_graph=True,
        )[0]

        second_derivatives.append(
            second_gradient[:, index:index + 1]
        )

    d2T_dx2 = second_derivatives[0] / lengths[0] ** 2
    d2T_dy2 = second_derivatives[1] / lengths[1] ** 2
    d2T_dz2 = second_derivatives[2] / lengths[2] ** 2

    laplacian_physical = d2T_dx2 + d2T_dy2 + d2T_dz2

    residual = rho * cp * dT_dt - k * laplacian_physical - heat_source

    return residual
