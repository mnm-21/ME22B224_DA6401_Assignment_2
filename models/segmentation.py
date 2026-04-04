"""Segmentation model."""

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


# Small helper used in each decoder stage.
def _double_conv(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class VGG11UNet(nn.Module):
    """U-Net style segmentation network.

    Encoder: VGG11Encoder initialized from classification weights by default.
    Decoder: Symmetric expansive path using ConvTranspose2d upsampling and encoder
             skip connections for fine spatial details.
    
    Loss: Designed to use CrossEntropyLoss + Dice loss.
    """

    def __init__(self, num_classes: int = 3, in_channels: int = 3,
                 dropout_p: float = 0.5, freeze_encoder: bool = True):
        """
        Initialize the VGG11UNet model.

        Args:
            num_classes: Number of output classes (3 for Oxford-IIIT Pet trimap).
            in_channels: Number of input channels.
            dropout_p: Dropout probability for the segmentation head.
            freeze_encoder: If True (default), freeze backbone weights so only
                            the decoder is trained.  Set to False to fine-tune
                            the full network end-to-end.
        """
        super().__init__()
        self.encoder = VGG11Encoder(in_channels=in_channels)

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

        # Regularize the bottleneck features.
        self.bottleneck_drop = CustomDropout(p=dropout_p)

        # Decoder blocks: upsample, concatenate the matching skip, then refine.

        # From bottleneck to the skip4 resolution.
        self.up5 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec5 = _double_conv(512 + 512, 512)

        # From skip4 resolution to skip3 resolution.
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = _double_conv(256 + 256, 256)

        # From skip3 resolution to skip2 resolution.
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = _double_conv(128 + 128, 128)

        # From skip2 resolution to skip1 resolution.
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = _double_conv(64 + 64, 64)

        # Final upsampling back to full resolution.
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = _double_conv(32, 32)

        # Final 1x1 conv for per-pixel logits.
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for segmentation model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].

        Returns:
            Segmentation logits [B, num_classes, H, W].
        """
        bottleneck, skips = self.encoder(x, return_features=True)
        # skip1..skip5 hold the pooled feature maps from each encoder stage.

        # Apply dropout at the bottleneck.
        d = self.bottleneck_drop(bottleneck)

        # Decoder path.
        d = self.up5(d)                                  # [B, 512, H/16, W/16]
        d = torch.cat([d, skips["skip4"]], dim=1)        # [B, 512+512, ...]
        d = self.dec5(d)                                 # [B, 512, H/16, W/16]

        d = self.up4(d)                                  # [B, 256, H/8, W/8]
        d = torch.cat([d, skips["skip3"]], dim=1)        # [B, 256+256, ...]
        d = self.dec4(d)                                 # [B, 256, H/8, W/8]

        d = self.up3(d)                                  # [B, 128, H/4, W/4]
        d = torch.cat([d, skips["skip2"]], dim=1)        # [B, 128+128, ...]
        d = self.dec3(d)                                 # [B, 128, H/4, W/4]

        d = self.up2(d)                                  # [B, 64, H/2, W/2]
        d = torch.cat([d, skips["skip1"]], dim=1)        # [B, 64+64, ...]
        d = self.dec2(d)                                 # [B, 64, H/2, W/2]

        d = self.up1(d)                                  # [B, 32, H, W]
        d = self.dec1(d)                                 # [B, 32, H, W]

        return self.head(d)                              # [B, num_classes, H, W]
