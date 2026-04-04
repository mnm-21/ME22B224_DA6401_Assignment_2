"""Unified multi-task model."""

import torch
import torch.nn as nn

from .vgg11 import VGG11Encoder
from .layers import CustomDropout


class MultiTaskPerceptionModel(nn.Module):
    """Shared-backbone multi-task model.

    One shared VGG11 encoder with three task heads.

    Loads pre-trained weights from the single-task models. The encoder weights are
    read from the classification checkpoint, as the localization and segmentation
    tasks used the same frozen backbone.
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

        gdown.download(
            id="1vjXAtbqoN9R0PbnqKYihmkSbxDU1d6I4", output=classifier_path, quiet=False
        )
        gdown.download(
            id="1fpRyynDuutYjMWtHiNK04j8VTfKyerO7", output=localizer_path, quiet=False
        )
        gdown.download(
            id="1La8cLwV7dYgQ8pbf0ucxESu4sNTugWzu", output=unet_path, quiet=False
        )

        super().__init__()

        # Shared backbone (from classification checkpoint)
        self.encoder = VGG11Encoder(in_channels=in_channels)

        # Classification head
        self.cls_head = self._make_classifier_head(num_breeds)

        # Localization head
        self.loc_head = self._make_localizer_head()

        # Segmentation decoder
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

        # Load pre-trained weights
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

    @staticmethod
    def _make_classifier_head(num_breeds: int, dropout_p: float = 0.5) -> nn.Sequential:
        hidden_dim = 4096
        return nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(hidden_dim, num_breeds),
        )

    @staticmethod
    def _make_localizer_head(dropout_p: float = 0.5) -> nn.Sequential:
        hidden_dim = 4096
        proj_dim = 1024
        return nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(hidden_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            CustomDropout(p=dropout_p),
            nn.Linear(proj_dim, 4),
            nn.ReLU(),
        )

    @staticmethod
    def _extract_prefixed_state(state_dict, prefix: str):
        trimmed = {}
        prefix_len = len(prefix)
        for key, value in state_dict.items():
            if key.startswith(prefix):
                trimmed[key[prefix_len:]] = value
        return trimmed

    def _load_weights(
        self,
        classifier_path: str,
        localizer_path: str,
        unet_path: str,
    ) -> None:
        """Load single-task checkpoints into the shared model."""
        map_loc = "cpu"

        # Load encoder and classification head from the classifier checkpoint.
        cls_state = torch.load(classifier_path, map_location=map_loc)

        enc_state = self._extract_prefixed_state(cls_state, "encoder.")
        self.encoder.load_state_dict(enc_state, strict=True)

        cls_head_state = self._extract_prefixed_state(cls_state, "classifier.")
        self.cls_head.load_state_dict(cls_head_state, strict=True)

        # Load the localization head.
        loc_state = torch.load(localizer_path, map_location=map_loc)
        loc_head_state = self._extract_prefixed_state(loc_state, "regression_head.")
        self.loc_head.load_state_dict(loc_head_state, strict=True)

        # Load the segmentation decoder and output layer.
        unet_state = torch.load(unet_path, map_location=map_loc)
        # Decoder keys in unet.pth:
        #   bottleneck_drop.*, up5.*, dec5.*, up4.*, dec4.*,
        #   up3.*, dec3.*, up2.*, dec2.*, up1.*, dec1.*, head.*
        decoder_prefixes = {
            "bottleneck_drop",
            "up5",
            "dec5",
            "up4",
            "dec4",
            "up3",
            "dec3",
            "up2",
            "dec2",
            "up1",
            "dec1",
        }
        seg_state = {}
        for k, v in unet_state.items():
            if k.startswith("head."):
                # unet saves "head.*"; multitask calls it "seg_head.*"
                seg_state["seg_head." + k[len("head.") :]] = v
            elif any(k.startswith(pfx + ".") for pfx in decoder_prefixes):
                seg_state[k] = v
        self.load_state_dict(seg_state, strict=False)

    def forward(self, x: torch.Tensor):
        """Forward pass for multi-task model.
        Args:
            x: Input tensor of shape [B, in_channels, H, W].
        Returns:
            A dictionary containing:
            - "classification": [B, num_breeds] logits tensor.
            - "localization": [B, 4] bounding box tensor.
            - "segmentation": [B, seg_classes, H, W] segmentation logits tensor.
        """
        # Shared encoder forward pass
        bottleneck, skips = self.encoder(x, return_features=True)

        # Classification
        cls_out = self.cls_head(bottleneck)

        # Localization
        loc_out = self.loc_head(bottleneck)

        # Segmentation decoder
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

        return {
            "classification": cls_out,
            "localization": loc_out,
            "segmentation": seg_out,
        }
