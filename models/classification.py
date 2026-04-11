import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


class VGG11Classifier(nn.Module):

    def __init__(self, num_classes=37, in_channels=3, dropout_p=0.5):
        super().__init__()
        self.encoder = VGG11Encoder(in_channels=in_channels)

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor):
        """Forward pass for the breed classification task.
        Args:
            x: Input images [B, in_channels, H, W].
        Returns:
            Raw class logits [B, num_classes].
        """
        features = self.encoder(x, return_features=False)
        return self.classifier(features)
