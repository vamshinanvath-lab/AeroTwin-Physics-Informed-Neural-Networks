import torch
import torch.nn as nn


class GeometryTemperaturePINN(nn.Module):
    """
    Geometry-aware temperature PINN.

    Inputs:
        x_norm, y_norm, z_norm: normalized spatial coordinates
        t: physical time in seconds

    Output:
        Physical temperature in Kelvin.

    Internally, the network learns normalized temperature:
        T = 300 + 100 * T_normalized
    """

    def __init__(
        self,
        input_dim=4,
        hidden_layers=5,
        neurons=64,
        output_dim=1,
        temperature_reference=300.0,
        temperature_scale=100.0,
    ):
        super().__init__()

        if input_dim != 4:
            raise ValueError("Input must contain x_norm, y_norm, z_norm and t.")

        if output_dim != 1:
            raise ValueError("Temperature model must have one output.")

        if hidden_layers < 1 or neurons < 1:
            raise ValueError("Network dimensions must be positive.")

        if temperature_scale <= 0:
            raise ValueError("Temperature scale must be positive.")

        self.temperature_reference = temperature_reference
        self.temperature_scale = temperature_scale

        layers = [
            nn.Linear(input_dim, neurons),
            nn.Tanh(),
        ]

        for _ in range(hidden_layers - 1):
            layers.extend([
                nn.Linear(neurons, neurons),
                nn.Tanh(),
            ])

        layers.append(nn.Linear(neurons, output_dim))

        self.network = nn.Sequential(*layers)

        linear_layers = [
            layer for layer in self.network
            if isinstance(layer, nn.Linear)
        ]

        for layer in linear_layers[:-1]:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)

        # Small final-layer initialization.
        nn.init.xavier_normal_(linear_layers[-1].weight, gain=0.01)
        nn.init.zeros_(linear_layers[-1].bias)

    def forward(self, coordinates):
        if coordinates.ndim != 2 or coordinates.shape[1] != 4:
            raise ValueError(
                "Input must have shape (N, 4): x_norm, y_norm, z_norm, t."
            )

        if not torch.isfinite(coordinates).all():
            raise ValueError("Input coordinates must be finite.")

        normalized_temperature = self.network(coordinates)

        return (
            self.temperature_reference
            + self.temperature_scale * normalized_temperature
        )
