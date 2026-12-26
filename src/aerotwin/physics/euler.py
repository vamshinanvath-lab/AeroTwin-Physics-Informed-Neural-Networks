
import torch


def continuity_residual(model, coordinates):
    """
    Calculate the steady 2D mass conservation residual.

    Equation:
        d(rho*u)/dx + d(rho*v)/dy = 0

    Returns:
        Tensor of shape (N, 1).
    """

    coordinates = coordinates.detach().clone()
    coordinates.requires_grad_(True)

    predictions = model(coordinates)

    rho = predictions[:, 0:1]
    u = predictions[:, 1:2]
    v = predictions[:, 2:3]

    # Mass fluxes
    mass_flux_x = rho * u
    mass_flux_y = rho * v

    # Derivatives of mass fluxes
    grad_x = torch.autograd.grad(
        outputs=mass_flux_x,
        inputs=coordinates,
        grad_outputs=torch.ones_like(mass_flux_x),
        create_graph=True,
        retain_graph=True,
    )[0]

    grad_y = torch.autograd.grad(
        outputs=mass_flux_y,
        inputs=coordinates,
        grad_outputs=torch.ones_like(mass_flux_y),
        create_graph=True,
        retain_graph=True,
    )[0]

    # Extract spatial derivatives
    d_rhou_dx = grad_x[:, 0:1]
    d_rhov_dy = grad_y[:, 1:2]

    # Continuity residual
    residual = d_rhou_dx + d_rhov_dy

    return residual


def momentum_residuals(model, coordinates):
    """
    Calculate steady 2D Euler momentum residuals.

    X-momentum:
        d(rho*u^2 + p)/dx + d(rho*u*v)/dy = 0

    Y-momentum:
        d(rho*u*v)/dx + d(rho*v^2 + p)/dy = 0

    Returns:
        residual_x: Tensor of shape (N, 1).
        residual_y: Tensor of shape (N, 1).
    """

    coordinates = coordinates.detach().clone()
    coordinates.requires_grad_(True)

    predictions = model(coordinates)

    rho = predictions[:, 0:1]
    u = predictions[:, 1:2]
    v = predictions[:, 2:3]
    p = predictions[:, 3:4]

    # Conservative momentum fluxes
    flux_x_x = rho * u**2 + p
    flux_y_x = rho * u * v

    flux_x_y = rho * u * v
    flux_y_y = rho * v**2 + p

    # Calculate derivatives of the fluxes
    grad_flux_x_x = torch.autograd.grad(
        outputs=flux_x_x,
        inputs=coordinates,
        grad_outputs=torch.ones_like(flux_x_x),
        create_graph=True,
        retain_graph=True,
    )[0]

    grad_flux_y_x = torch.autograd.grad(
        outputs=flux_y_x,
        inputs=coordinates,
        grad_outputs=torch.ones_like(flux_y_x),
        create_graph=True,
        retain_graph=True,
    )[0]

    grad_flux_x_y = torch.autograd.grad(
        outputs=flux_x_y,
        inputs=coordinates,
        grad_outputs=torch.ones_like(flux_x_y),
        create_graph=True,
        retain_graph=True,
    )[0]

    grad_flux_y_y = torch.autograd.grad(
        outputs=flux_y_y,
        inputs=coordinates,
        grad_outputs=torch.ones_like(flux_y_y),
        create_graph=True,
        retain_graph=True,
    )[0]

    # X-momentum residual
    d_flux_x_dx = grad_flux_x_x[:, 0:1]
    d_flux_y_dy = grad_flux_y_x[:, 1:2]

    residual_x = d_flux_x_dx + d_flux_y_dy

    # Y-momentum residual
    d_flux_x_dx_y = grad_flux_x_y[:, 0:1]
    d_flux_y_dy_y = grad_flux_y_y[:, 1:2]

    residual_y = d_flux_x_dx_y + d_flux_y_dy_y

    return residual_x, residual_y

def energy_residual(model, coordinates, gamma=1.4):
    """
    Calculate the steady 2D Euler energy residual.

    Equation:
        d(u*(E+p))/dx + d(v*(E+p))/dy = 0

    E = p/(gamma-1) + 0.5*rho*(u^2+v^2)

    Returns:
        Tensor of shape (N, 1).
    """

    if gamma <= 1.0:
        raise ValueError("Gamma must be greater than 1.")

    coordinates = coordinates.detach().clone()
    coordinates.requires_grad_(True)

    predictions = model(coordinates)

    rho = predictions[:, 0:1]
    u = predictions[:, 1:2]
    v = predictions[:, 2:3]
    p = predictions[:, 3:4]

    # Total energy per unit volume
    total_energy = (
        p / (gamma - 1.0)
        + 0.5 * rho * (u**2 + v**2)
    )

    # Energy fluxes
    energy_flux_x = u * (total_energy + p)
    energy_flux_y = v * (total_energy + p)

    # Differentiate energy fluxes
    grad_x = torch.autograd.grad(
        outputs=energy_flux_x,
        inputs=coordinates,
        grad_outputs=torch.ones_like(energy_flux_x),
        create_graph=True,
        retain_graph=True,
    )[0]

    grad_y = torch.autograd.grad(
        outputs=energy_flux_y,
        inputs=coordinates,
        grad_outputs=torch.ones_like(energy_flux_y),
        create_graph=True,
    )[0]

    # Extract spatial derivatives
    d_energy_flux_x_dx = grad_x[:, 0:1]
    d_energy_flux_y_dy = grad_y[:, 1:2]

    # Energy conservation residual
    residual = (
        d_energy_flux_x_dx
        + d_energy_flux_y_dy
    )

    return residual
