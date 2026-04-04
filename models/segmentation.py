"""Segmentation model
"""

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


# ---------------------------------------------------------------------------
# Helper: a double-conv block used throughout the decoder
# ---------------------------------------------------------------------------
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

    Encoder: VGG11Encoder pre-trained on classification (default freeze_encoder=True).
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

        # Bottleneck dropout (regularise the most compressed repr)
        self.bottleneck_drop = CustomDropout(p=dropout_p)

        # Decoder blocks (Upsample -> Concat -> DoubleConv)

        # Level 5 → 4  (bottleneck 512 up → concat skip4 512 → 512)
        self.up5 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec5 = _double_conv(512 + 512, 512)

        # Level 4 → 3  (512 up → concat skip3 256 → 256)
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = _double_conv(256 + 256, 256)

        # Level 3 → 2  (256 up → concat skip2 128 → 128)
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = _double_conv(128 + 128, 128)

        # Level 2 → 1  (128 up → concat skip1 64 → 64)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = _double_conv(64 + 64, 64)

        # Level 1 → full resolution  (64 up → no skip → 32)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = _double_conv(32, 32)

        # Final 1×1 conv to produce per-pixel class logits
        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for segmentation model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].

        Returns:
            Segmentation logits [B, num_classes, H, W].
        """
        bottleneck, skips = self.encoder(x, return_features=True)
        # skips: {skip1: [B,64,H/2,W/2], skip2: [B,128,H/4,W/4],
        #         skip3: [B,256,H/8,W/8], skip4: [B,512,H/16,W/16],
        #         skip5: [B,512,H/32,W/32]}

        # Apply dropout to bottleneck
        d = self.bottleneck_drop(bottleneck)

        # Decoder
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
