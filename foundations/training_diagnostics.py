import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer

        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.
        h = x
        stats = []
        with torch.no_grad():
            for layer in model:
                #updating h by passing through the curr layer
                h = layer(h)
                if isinstance(layer, nn.Linear):
                    mean_val = round(h.mean().item(),4)
                    std_val = round(h.std().item(),4)

                    dead = (h <= 0).all(dim=0)
                    dead_frac = round(dead.float().mean().item(), 4)
                    stats.append({'mean': mean_val, 'std': std_val, 'dead_fraction': dead_frac})
        return stats    


    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        model.zero_grad()
        prediction = model(x)
        loss_fn = nn.MSELoss()
        # Call loss_fn with the predictions and targets, and save the loss.
        # Call backward() on that loss.
        loss = loss_fn(prediction,y)
        loss.backward()

        stats = []
        for layer in model:
            if isinstance(layer, nn.Linear):
                grad = layer.weight.grad
                mean_val = round(grad.mean().item(),4)
                std_val = round(grad.std().item(),4)
                norm_val = round(torch.norm(grad).item(),4)
                stats.append({"mean": mean_val, "std": std_val, "norm": norm_val})


        return stats

        

    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)
        if any(stats["dead_fraction"] > 0.5 for stats in activation_stats):
            return "dead_neurons"
        if any(stats["norm"] > 1000 for stats in gradient_stats):
            return "exploding_gradients"
        if gradient_stats[-1]["norm"] < 1e-5:
            return "vanishing_gradients"
        if any(stats["std"] < 0.1 for stats in activation_stats):
            return "vanishing_gradients"
        if any(stats["std"] > 10.0 for stats in activation_stats):
            return "exploding_gradients"
        return "healthy"