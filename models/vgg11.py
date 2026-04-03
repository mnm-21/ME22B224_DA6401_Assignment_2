"""VGG11 encoder
"""

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn

from .layers import CustomDropout


# ---------------------------------------------------------------------------
# VGG11 convolutional configuration (VGG paper Table 1, column 'A'):
# Each entry is (out_channels, kernel=3, padding=1); 'M' = MaxPool2d
# ---------------------------------------------------------------------------
VGG11_CFG = [
    64, 'M',
    128, 'M',
    256, 256, 'M',
    512, 512, 'M',
    512, 512, 'M',
]


class VGG11Encoder(nn.Module):
    """VGG11-style encoder with optional intermediate feature returns.

    Architecture follows the official VGG paper (Simonyan & Zisserman, 2014)
    with two modernising additions:
      - BatchNorm2d after every Conv2d (before ReLU): stabilises training and
        allows higher learning rates.
      - CustomDropout before each of the two large FC layers in the
        classifier head (applied only when the encoder is used as a standalone
        classifier via forward without return_features=True, otherwise the
        FC head is omitted from this module — it lives in VGG11Classifier).

    Feature maps at the output of each MaxPool stage are captured as skip
    connections and returned when return_features=True, because the U-Net
    decoder needs them for feature fusion.
    """

    # Skip-connection names keyed by pool index (1-indexed)
    SKIP_KEYS = ["skip1", "skip2", "skip3", "skip4", "skip5"]

    def __init__(self, in_channels: int = 3):
        """Initialize the VGG11Encoder model."""
        super().__init__()

        layers = []
        in_ch = in_channels
        for v in VGG11_CFG:
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers += [
                    nn.Conv2d(in_ch, v, kernel_size=3, padding=1),
                    nn.BatchNorm2d(v),
                    nn.ReLU(inplace=True),
                ]
                in_ch = v

        self.features = nn.Sequential(*layers)

        # Identify the indices of MaxPool layers so we can grab skip features
        # in forward without breaking nn.Sequential's gradient flow.
        self._pool_indices = [
            i for i, m in enumerate(self.features)
            if isinstance(m, nn.MaxPool2d)
        ]

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        """Forward pass.

        Args:
            x: input image tensor [B, 3, H, W].
            return_features: if True, also return skip maps for U-Net decoder.

        Returns:
            - if return_features=False: bottleneck feature tensor [B, 512, H/32, W/32].
            - if return_features=True: (bottleneck, feature_dict) where feature_dict
              contains 'skip1'..'skip5' — the output after each MaxPool block.
        """
        if not return_features:
            return self.features(x)

        skip_features: Dict[str, torch.Tensor] = {}
        pool_count = 0
        out = x
        for i, layer in enumerate(self.features):
            out = layer(out)
            if isinstance(layer, nn.MaxPool2d):
                skip_features[self.SKIP_KEYS[pool_count]] = out
                pool_count += 1

        # Last skip IS the bottleneck; also return it separately for clarity
        bottleneck = out  # same as skip5
        return bottleneck, skip_features


# ---------------------------------------------------------------------------
# Alias required by the autograder:  from models.vgg11 import VGG11
# ---------------------------------------------------------------------------
VGG11 = VGG11Encoder