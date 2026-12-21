import torch
import torch.nn as nn
import math
from typing import List


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std = math.sqrt(2/(fan_in+fan_out))
        weights = torch.randn(fan_out, fan_in) * std
        rows = weights.tolist()
        
        return [[round(value, 4) for value in row] for row in rows]

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std = math.sqrt(2/fan_in)
        weights = torch.randn(fan_out,fan_in)*std
        rows = weights.tolist()
        
        return[[round(value,4) for value in row] for row in rows]

    def check_activations(
    self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str
    ) -> List[float]:
        torch.manual_seed(0)

        layer_weights = []
        in_dim = input_dim
        out_dim = hidden_dim

        for _ in range(num_layers):
            if init_type == "xavier":
                std = math.sqrt(2 / (in_dim + out_dim))
            elif init_type == "kaiming":
                std = math.sqrt(2 / in_dim)
            elif init_type == "random":
                std = 1.0
            else:
                raise ValueError(f"Unknown initialization type: {init_type}")

            layer_weights.append(torch.randn(out_dim, in_dim) * std)
            in_dim = out_dim

        x = torch.randn(1, input_dim)
        activation_stds = []

        for weights in layer_weights:
            x = torch.relu(x @ weights.T)
            activation_stds.append(round(x.std().item(), 2))

        return activation_stds