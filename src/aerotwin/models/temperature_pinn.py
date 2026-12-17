
import torch
import torch.nn as nn


class TemperaturePINN(nn.Module):
    """
    Basic temperature prediction network for AeroTwin.

    Inputs:
        x, y, z: Spatial coordinates
        t: Time

    Output:
        T: Predicted temperature

    This is the baseline neural network.
    Physics-based losses will be added separately.
    """

    def __init__(
        self,
        input_dim=4,
        hidden_layers=5,
        neurons=64,
        output_dim=1,
    ):
        super().__init__()

        if input_dim != 4:
            raise ValueError("AeroTwin requires four inputs: x, y, z, t.")

        if output_dim != 1:
            raise ValueError("AeroTwin requires one output: temperature.")

        if hidden_layers < 1 or neurons < 1:
            raise ValueError("Network dimensions must be positive.")

        layers = []

        layers.append(nn.Linear(input_dim, neurons))
        layers.append(nn.Tanh())

        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(neurons, neurons))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(neurons, output_dim))

        self.network = nn.Sequential(*layers)

        # Xavier initialization
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, coordinates):
        """
        coordinates: Tensor of shape (N, 4)
        Returns: Tensor of shape (N, 1)
        """

        if coordinates.ndim != 2 or coordinates.shape[1] != 4:
            raise ValueError(
                "Input must have shape (N, 4): x, y, z, t."
            )

        temperature = self.network(coordinates)

        return temperature
