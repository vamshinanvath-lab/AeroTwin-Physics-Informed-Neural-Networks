
import torch
import torch.nn as nn
import torch.nn.functional as F


class AeroTwinPINN(nn.Module):
    """
    Baseline fully connected PINN for AeroTwin.

    Inputs:
        x, y

    Outputs:
        rho, u, v, p

    Density and pressure are constrained
    to remain positive using Softplus.
    """

    def __init__(
        self,
        x_min=-5.0,
        x_max=11.0,
        y_min=-5.0,
        y_max=5.0,
        hidden_layers=5,
        neurons=64,
        output_dim=4,
    ):
        super().__init__()

        if x_min >= x_max or y_min >= y_max:
            raise ValueError("Invalid coordinate bounds.")

        if hidden_layers < 1 or neurons < 1:
            raise ValueError("Network dimensions must be positive.")

        if output_dim != 4:
            raise ValueError("AeroTwin requires four outputs.")

        self.register_buffer(
            "lower_bound",
            torch.tensor([x_min, y_min], dtype=torch.float32)
        )

        self.register_buffer(
            "upper_bound",
            torch.tensor([x_max, y_max], dtype=torch.float32)
        )

        layers = [
            nn.Linear(2, neurons),
            nn.Tanh()
        ]

        for _ in range(hidden_layers - 1):
            layers.extend([
                nn.Linear(neurons, neurons),
                nn.Tanh()
            ])

        layers.append(nn.Linear(neurons, output_dim))

        self.network = nn.Sequential(*layers)

        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, coordinates):

        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise ValueError("Input must have shape (N, 2).")

        normalized = (
            2.0 * (coordinates - self.lower_bound)
            / (self.upper_bound - self.lower_bound)
            - 1.0
        )

        raw_predictions = self.network(normalized)

        rho_raw = raw_predictions[:, 0:1]
        u = raw_predictions[:, 1:2]
        v = raw_predictions[:, 2:3]
        p_raw = raw_predictions[:, 3:4]

        rho = F.softplus(rho_raw)
        p = F.softplus(p_raw)

        return torch.cat([rho, u, v, p], dim=1)
