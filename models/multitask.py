"""Unified multi-task model
"""

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


class MultiTaskPerceptionModel(nn.Module):
    """Shared-backbone multi-task model.

    Architecture: ONE shared VGG11Encoder → THREE task heads in a single
    forward pass.

    Weight loading strategy:
    ─────────────────────────────────────────────────────────────────────────
    Because the localizer and segmenter both freeze their encoders during
    training (using the classifier's pre-trained backbone), ALL three
    checkpoints store the SAME encoder weights.

    We therefore load:
      • self.encoder   ← encoder weights from classifier.pth
      • self.cls_head  ← classifier head from classifier.pth
      • self.loc_head  ← regression_head from localizer.pth
      • seg decoder    ← decoder weights from unet.pth

    The encoder is genuinely shared: every head was trained against the exact
    same backbone, so there is NO mismatch at inference time.
    ─────────────────────────────────────────────────────────────────────────
    """

    def __init__(
        self,
        num_breeds: int = 37,
        seg_classes: int = 3,
        in_channels: int = 3,
        classifier_path: str = "checkpoints/classifier.pth",
        localizer_path: str = "checkpoints/localizer.pth",
        unet_path: str = "checkpoints/unet.pth",
    ):
        """
        Initialize the shared backbone/heads using these trained weights.
        Args:
            num_breeds: Number of output classes for classification head.
            seg_classes: Number of output classes for segmentation head.
            in_channels: Number of input channels.
            classifier_path: Path to trained classifier weights.
            localizer_path: Path to trained localizer weights.
            unet_path: Path to trained unet weights.
        """
        import gdown
        gdown.download(id="<classifier.pth drive id>", output=classifier_path, quiet=False)
        gdown.download(id="<localizer.pth drive id>", output=localizer_path, quiet=False)
        gdown.download(id="<unet.pth drive id>", output=unet_path, quiet=False)

        super().__init__()

        # ── Shared backbone ─────────────────────────────────────────────────
        # One encoder, shared by all three heads.
        # Encoder weights come from the classifier checkpoint (all tasks used
        # this same frozen backbone during their training).
        self.encoder = VGG11Encoder(in_channels=in_channels)

        # ── Classification head ──────────────────────────────────────────────
        self.cls_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(4096, num_breeds),
        )

        # ── Localization head ────────────────────────────────────────────────
        # Trained on top of the frozen classifier backbone.
        self.loc_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(4096, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            CustomDropout(p=0.5),
            nn.Linear(1024, 4),
            nn.ReLU(),
        )

        # ── Segmentation decoder ─────────────────────────────────────────────
        # Trained on top of the frozen classifier backbone.
        self.bottleneck_drop = CustomDropout(p=0.5)

        self.up5 = nn.ConvTranspose2d(512, 512, kernel_size=2, stride=2)
        self.dec5 = self._double_conv(512 + 512, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec4 = self._double_conv(256 + 256, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = self._double_conv(128 + 128, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self._double_conv(64 + 64, 64)

        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = self._double_conv(32, 32)

        self.seg_head = nn.Conv2d(32, seg_classes, kernel_size=1)

        # ── Load pre-trained weights ─────────────────────────────────────────
        self._load_weights(classifier_path, localizer_path, unet_path)

    @staticmethod
    def _double_conv(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def _load_weights(
        self,
        classifier_path: str,
        localizer_path: str,
        unet_path: str,
    ) -> None:
        """Load single-task checkpoints into the shared model.

        Loading strategy:
          - encoder       ← classifier.pth  (the shared frozen backbone)
          - cls_head      ← classifier.pth  (classification FC layers)
          - loc_head      ← localizer.pth   (only the regression_head keys)
          - seg decoder   ← unet.pth        (all decoder / seg_head keys)

        The localizer and unet encoders are also stored in their checkpoints
        (frozen, identical to classifier.pth), but we only need one copy.
        """
        map_loc = "cpu"

        # ── Classifier → encoder + cls_head ──────────────────────────────────
        cls_state = torch.load(classifier_path, map_location=map_loc)

        enc_state = {
            k[len("encoder."):]: v
            for k, v in cls_state.items()
            if k.startswith("encoder.")
        }
        self.encoder.load_state_dict(enc_state, strict=True)

        cls_head_state = {
            k[len("classifier."):]: v
            for k, v in cls_state.items()
            if k.startswith("classifier.")
        }
        self.cls_head.load_state_dict(cls_head_state, strict=True)

        # ── Localizer → loc_head only ─────────────────────────────────────────
        loc_state = torch.load(localizer_path, map_location=map_loc)
        loc_head_state = {
            k[len("regression_head."):]: v
            for k, v in loc_state.items()
            if k.startswith("regression_head.")
        }
        self.loc_head.load_state_dict(loc_head_state, strict=True)

        # ── UNet → seg decoder only ───────────────────────────────────────────
        unet_state = torch.load(unet_path, map_location=map_loc)
        # Decoder keys in unet.pth:
        #   bottleneck_drop.*, up5.*, dec5.*, up4.*, dec4.*,
        #   up3.*, dec3.*, up2.*, dec2.*, up1.*, dec1.*, head.*
        decoder_prefixes = {
            "bottleneck_drop", "up5", "dec5", "up4", "dec4",
            "up3", "dec3", "up2", "dec2", "up1", "dec1",
        }
        seg_state = {}
        for k, v in unet_state.items():
            if k.startswith("head."):
                # unet saves "head.*"; multitask calls it "seg_head.*"
                seg_state["seg_head." + k[len("head."):]] = v
            elif any(k.startswith(pfx + ".") for pfx in decoder_prefixes):
                seg_state[k] = v
        self.load_state_dict(seg_state, strict=False)

    def forward(self, x: torch.Tensor):
        """Forward pass for multi-task model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            A tuple containing:
            1. classification: [B, num_breeds] logits tensor.
            2. localization: [B, 4] bounding box tensor.
            3. segmentation: [B, seg_classes, H, W] segmentation logits tensor
        """
        # ONE encoder forward pass — features are shared across all heads
        bottleneck, skips = self.encoder(x, return_features=True)

        # ── Classification ───────────────────────────────────────────────────
        cls_out = self.cls_head(bottleneck)

        # ── Localization ─────────────────────────────────────────────────────
        loc_out = self.loc_head(bottleneck)

        # ── Segmentation decoder ─────────────────────────────────────────────
        d = self.bottleneck_drop(bottleneck)

        d = self.up5(d)
        d = torch.cat([d, skips["skip4"]], dim=1)
        d = self.dec5(d)

        d = self.up4(d)
        d = torch.cat([d, skips["skip3"]], dim=1)
        d = self.dec4(d)

        d = self.up3(d)
        d = torch.cat([d, skips["skip2"]], dim=1)
        d = self.dec3(d)

        d = self.up2(d)
        d = torch.cat([d, skips["skip1"]], dim=1)
        d = self.dec2(d)

        d = self.up1(d)
        d = self.dec1(d)
        seg_out = self.seg_head(d)

        return cls_out, loc_out, seg_out
