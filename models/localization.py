import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


class VGG11Localizer(nn.Module):

    def __init__(self, in_channels=3, dropout_p=0.5, freeze_encoder=True):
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
            nn.ReLU(),  # keep outputs non-negative (pixel coordinates / sizes)
        )

    def forward(self, x: torch.Tensor):
        """Runs the forward pass to get bounding boxes.
        Args:
            x: Input image batch [B, in_channels, H, W].

        Returns:
            Bounding box predictions [B, 4] formatted as
            (x_center, y_center, width, height) in pixels.
        """
        features = self.encoder(x, return_features=False)
        return self.regression_head(features)
