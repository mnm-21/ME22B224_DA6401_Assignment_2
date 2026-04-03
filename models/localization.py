"""Localization modules
"""

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


class VGG11Localizer(nn.Module):
    """VGG11-based localizer.

    The convolutional backbone (VGG11Encoder) acts as a feature extractor,
    and a lightweight regression head predicts bounding boxes.

    Encoder weights:  Fine-tuned during localization training.
    Justification: The Oxford-IIIT Pet dataset's bounding boxes depict head
    regions, which require domain-specific spatial features.  Fine-tuning
    the backbone (rather than freezing) allows the network to adapt
    low-level texture and edge detectors toward head-region localisation,
    leading to better IoU on this dataset.

    Regression head design:
      - AdaptiveAvgPool → flat vector (same as classifier)
      - Two hidden FC layers with BatchNorm1d + ReLU + CustomDropout for
        regularisation and stable gradients.
      - Final FC → 4 linear units:  [x_center, y_center, width, height].
      - ReLU on output ensures positivity of all coordinates; the raw magnitudes
        are in pixel space (not normalised).  Because VGG11 expects 224×224
        inputs, the network implicitly learns to predict coordinates in the
        range [0, 224].
    """

    def __init__(self, in_channels: int = 3, dropout_p: float = 0.5):
        """
        Initialize the VGG11Localizer model.

        Args:
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the localization head.
        """
        super().__init__()
        self.encoder = VGG11Encoder(in_channels=in_channels)

        self.regression_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(1024, 4),
            nn.ReLU(),   # keep outputs non-negative (pixel coordinates / sizes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for localization model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].

        Returns:
            Bounding box coordinates [B, 4] in (x_center, y_center, width, height)
            format in original image pixel space (not normalized values).
        """
        features = self.encoder(x, return_features=False)
        return self.regression_head(features)
