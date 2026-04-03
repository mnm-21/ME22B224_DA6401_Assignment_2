"""Inference and evaluation

Run multi-task inference on a single image or a folder.

Usage:
    python inference.py --image /path/to/img.jpg \
                        --classifier_path checkpoints/classifier.pth \
                        --localizer_path  checkpoints/localizer.pth \
                        --unet_path       checkpoints/unet.pth
"""

import argparse
import os

import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import albumentations as A
from albumentations.pytorch import ToTensorV2

from multitask import MultiTaskPerceptionModel


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)
IMAGE_SIZE    = 224

SEG_COLORS = np.array([
    [0,   0,   0],    # class 0: background (black)
    [255, 255, 255],  # class 1: pet foreground (white)
    [128, 128, 128],  # class 2: border (grey)
], dtype=np.uint8)


def preprocess(img_path: str) -> torch.Tensor:
    """Load and preprocess an image to a [1, 3, 224, 224] tensor."""
    image = np.array(Image.open(img_path).convert("RGB"))
    transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])
    tensor = transform(image=image)["image"]   # [3, H, W]
    return tensor.unsqueeze(0)                 # [1, 3, H, W]


@torch.no_grad()
def run_inference(model: MultiTaskPerceptionModel, img_tensor: torch.Tensor, device: torch.device):
    model.eval()
    img_tensor = img_tensor.to(device)
    outputs = model(img_tensor)

    cls_logits  = outputs["classification"]   # [1, 37]
    loc_pred    = outputs["localization"]     # [1, 4]
    seg_logits  = outputs["segmentation"]    # [1, 3, H, W]

    breed_idx   = cls_logits.argmax(dim=1).item()
    bbox        = loc_pred[0].cpu().numpy()           # [cx, cy, w, h]
    seg_mask    = seg_logits[0].argmax(dim=0).cpu().numpy()  # [H, W]

    return breed_idx, bbox, seg_mask


def visualise(img_path: str, breed_idx: int, bbox: np.ndarray,
              seg_mask: np.ndarray, out_path: str = "inference_result.png"):
    """Save a 3-panel visualisation of all predictions."""
    raw_img = np.array(Image.open(img_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)))
    cx, cy, bw, bh = bbox
    x1, y1 = cx - bw / 2, cy - bh / 2

    seg_rgb = SEG_COLORS[seg_mask]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle(f"Multi-Task Prediction", fontsize=14, fontweight="bold")

    axes[0].imshow(raw_img)
    axes[0].set_title(f"Classification\nBreed index: {breed_idx}")
    axes[0].axis("off")

    axes[1].imshow(raw_img)
    rect = patches.Rectangle((x1, y1), bw, bh,
                               linewidth=2, edgecolor="lime", facecolor="none")
    axes[1].add_patch(rect)
    axes[1].set_title(f"Localization\n[cx={cx:.1f}, cy={cy:.1f}, w={bw:.1f}, h={bh:.1f}]")
    axes[1].axis("off")

    axes[2].imshow(seg_rgb)
    axes[2].set_title("Segmentation\n(B=bg, W=pet, Grey=border)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved result to {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Multi-task inference on a single image.")
    p.add_argument("--image", type=str, required=True, help="Path to input image.")
    p.add_argument("--classifier_path", type=str, default="checkpoints/classifier.pth")
    p.add_argument("--localizer_path",  type=str, default="checkpoints/localizer.pth")
    p.add_argument("--unet_path",       type=str, default="checkpoints/unet.pth")
    p.add_argument("--output",          type=str, default="inference_result.png")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTaskPerceptionModel(
        classifier_path=args.classifier_path,
        localizer_path=args.localizer_path,
        unet_path=args.unet_path,
    ).to(device)

    img_tensor = preprocess(args.image)
    breed_idx, bbox, seg_mask = run_inference(model, img_tensor, device)

    print(f"Predicted breed index : {breed_idx}")
    print(f"Predicted bbox (cx,cy,w,h): {bbox}")
    visualise(args.image, breed_idx, bbox, seg_mask, out_path=args.output)