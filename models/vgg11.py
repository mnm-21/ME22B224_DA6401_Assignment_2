import torch
import torch.nn as nn

# VGG11 configuration from Table 1, config A in the paper.
# Each integer is an output channel count. "M" means max pooling.
VGG11_CFG = [
    64,
    "M",
    128,
    "M",
    256,
    256,
    "M",
    512,
    512,
    "M",
    512,
    512,
    "M",
]


class VGG11Encoder(nn.Module):
    """VGG11-style encoder with optional intermediate feature returns.

    Follows the official VGG paper with two modern additions:
      - BatchNorm2d after every Conv2d
      - CustomDropout in the classifier head (handled in VGG11Classifier).

    Feature maps after each MaxPool stage are captured as skip connections
    and returned when return_features=True for the U-Net decoder.
    """

    # Names for the feature maps saved after each pooling layer.
    SKIP_KEYS = ["skip1", "skip2", "skip3", "skip4", "skip5"]

    def __init__(self, in_channels=3):
        super().__init__()

        layers = []
        in_ch = in_channels
        for v in VGG11_CFG:
            if v == "M":
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers += [
                    nn.Conv2d(in_ch, v, kernel_size=3, padding=1),
                    nn.BatchNorm2d(v),
                    nn.ReLU(inplace=True),
                ]
                in_ch = v

        self.features = nn.Sequential(*layers)

        # Track max-pool layers so skip features can be collected.
        self._pool_indices = [
            i for i, m in enumerate(self.features) if isinstance(m, nn.MaxPool2d)
        ]

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """Runs the forward pass.

        Args:
            x: The input image batch [B, 3, H, W].
            return_features: Set to True if we need skip connections for the U-Net.

        Returns:
            Normally just the bottleneck features [B, 512, H/32, W/32].
            If return_features is True, returns (bottleneck, skip_features_dict).
        """
        if not return_features:
            return self.features(x)

        skip_features = {}
        pool_count = 0
        out = x
        for layer in self.features:
            out = layer(out)
            if isinstance(layer, nn.MaxPool2d):
                skip_features[self.SKIP_KEYS[pool_count]] = out
                pool_count += 1

        # The last pooled feature map is also the bottleneck.
        bottleneck = out  # same as skip5
        return bottleneck, skip_features


# Alias required by the autograder: from models.vgg11 import VGG11
VGG11 = VGG11Encoder
