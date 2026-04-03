"""Localization modules
"""

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


class VGG11Localizer(nn.Module):
    """VGG11-based localizer.

    The convolutional backbone (VGG11Encoder) acts as a frozen feature extractor
    pre-trained on classification, and only the regression head is trained.

    Encoder weights:  FROZEN (freeze_encoder=True by default).
    Justification: The classifier backbone already learns rich low-level and
    mid-level feature representations that generalise well to localisation.
    Freezing it avoids catastrophic forgetting of the shared representation
    and means the same encoder weights can be re-used in the shared-backbone
    MultiTaskPerceptionModel without any mismatch between what the regression
    head was trained with and what it will be used with at inference time.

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

    def __init__(self, in_channels: int = 3, dropout_p: float = 0.5,
                 freeze_encoder: bool = True):
        """
        Initialize the VGG11Localizer model.

        Args:
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the localization head.
            freeze_encoder: If True (default), freeze backbone weights so only
                            the regression head is trained.  Set to False to
                            fine-tune the full network.
        """
        super().__init__()
        self.encoder = VGG11Encoder(in_channels=in_channels)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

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
