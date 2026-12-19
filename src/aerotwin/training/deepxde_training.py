
import deepxde as dde
import numpy as np

from aerotwin.physics.deepxde_heat import heat_equation_pde


# Demonstration parameters (not actual turbine material properties)
RHO = 2.0
CP = 3.0
K = 0.5
Q = 0.0

ALPHA = K / (RHO * CP)


def build_training_model(loss_weights=(1.0, 3.0, 3.0)):
    """Create the DeepXDE heat-equation model without training."""

    # 3D spatial domain
    spatial_domain = dde.geometry.Cuboid(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
    )

    # Time domain
    time_domain = dde.geometry.TimeDomain(0.0, 1.0)

    geometry = dde.geometry.GeometryXTime(
        spatial_domain,
        time_domain,
    )

    # Initial temperature distribution
    def initial_temperature(coordinates):
        x = coordinates[:, 0:1]
        y = coordinates[:, 1:2]
        z = coordinates[:, 2:3]

        return (
            np.sin(np.pi * x)
            * np.sin(np.pi * y)
            * np.sin(np.pi * z)
        )

    initial_condition = dde.icbc.IC(
        geometry,
        initial_temperature,
        lambda _, on_initial: on_initial,
    )

    # Zero temperature on spatial boundaries
    def boundary_condition(coordinates, on_boundary):
        return on_boundary

    boundary_conditions = dde.icbc.DirichletBC(
        geometry,
        lambda coordinates: np.zeros((len(coordinates), 1)),
        boundary_condition,
    )

    # Heat-equation residual
    pde = heat_equation_pde(RHO, CP, K, Q)

    # Training dataset
    data = dde.data.TimePDE(
        geometry,
        pde,
        [initial_condition, boundary_conditions],
        num_domain=4000,
        num_boundary=1000,
        num_initial=1000,
        num_test=1000,
    )

    # Neural network
    net = dde.nn.FNN(
        [4, 64, 64, 64, 64, 64, 1],
        "tanh",
        "Glorot normal",
    )

    model = dde.Model(data, net)

    # Configurable loss weights:
    # PDE, initial condition, boundary condition
    model.compile(
        "adam",
        lr=0.001,
        loss_weights=list(loss_weights),
    )

    return model


def train_model(
    iterations=1000,
    save_path="results/deepxde_thermal_balanced",
    loss_weights=(1.0, 3.0, 3.0),
):
    """Train the PINN and save its checkpoint."""

    model = build_training_model(loss_weights=loss_weights)

    print("Starting DeepXDE PINN training...")
    print("Loss weights:", loss_weights)

    losshistory, train_state = model.train(
        iterations=iterations,
        display_every=100,
    )

    model.save(save_path)

    print("\nDeepXDE training completed.")
    print("Final training step:", train_state.step)
    print("Model saved:", save_path)

    return model, losshistory, train_state


if __name__ == "__main__":
    train_model()
