"""Reusable custom layers 
"""

import torch
import torch.nn as nn


class CustomDropout(nn.Module):
    """Custom Dropout layer implemented with inverted scaling.

    During training, each element is zeroed independently with probability p,
    and surviving elements are scaled by 1/(1-p) (inverted dropout).
    During evaluation (self.training = False), the input is returned unchanged.
    """

    def __init__(self, p: float = 0.5):
        """
        Initialize the CustomDropout layer.

        Args:
            p: Dropout probability. Must be in [0, 1).
        """
        super().__init__()
        if not (0.0 <= p < 1.0):
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the CustomDropout layer.

        Args:
            x: Input tensor of arbitrary shape.

        Returns:
            Output tensor with dropout applied (same shape as input).
        """
        if not self.training or self.p == 0.0:
            return x

        # Generate a binary mask: 1 with probability (1-p), 0 with probability p
        mask = (torch.rand_like(x) > self.p).float()

        # Inverted dropout scaling so expected value is preserved
        return x * mask / (1.0 - self.p)
