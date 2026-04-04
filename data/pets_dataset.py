"""Dataset skeleton for Oxford-IIIT Pet.
"""

import os
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ImageNet-style normalisation (standard for VGG11-input preprocessing)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# Fixed VGG11 input size (per paper)
IMAGE_SIZE = 224


def get_transforms(split: str = "train") -> A.Compose:
    """Return Albumentations transforms for train / val / test splits.

    Args:
        split: one of 'train', 'val', 'test'.

    Returns:
        An A.Compose pipeline that handles image, bounding box (in YOLO /
        albumentations format), and mask simultaneously.
    """
    if split == "train":
        transforms = A.Compose(
            [
                # Scale up slightly, then take a random 224x224 crop
                A.Resize(256, 256),
                A.RandomCrop(IMAGE_SIZE, IMAGE_SIZE),
                
                # Geometric morphs
                A.HorizontalFlip(p=0.5),
                A.Affine(translate_percent=0.05, scale=0.1, rotate=15, p=0.3),
                
                # Color/Lighting perturbations
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.4),
                
                # Cutout (Drops random black squares natively on the numpy array to prevent cheating on specific features)
                A.CoarseDropout(max_holes=8, max_height=32, max_width=32, fill_value=0, p=0.5),
                
                # Final normalization for VGG
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",   # [x1,y1,x2,y2]
                label_fields=["bbox_labels"],
                clip=True,
            ),
        )
    else:
        transforms = A.Compose(
            [
                A.Resize(IMAGE_SIZE, IMAGE_SIZE),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["bbox_labels"],
                clip=True,
            ),
        )
    return transforms


class OxfordIIITPetDataset(Dataset):
    """Oxford-IIIT Pet multi-task dataset loader.

    Supports all three tasks simultaneously:
      - Classification  : breed label (0–36)
      - Localization    : head bounding box in [x_center, y_center, w, h]
                          pixel-space coordinates (after resizing to IMAGE_SIZE)
      - Segmentation    : trimap mask (1=pet, 2=background, 3=border → 0/1/2)

    Directory layout expected (standard Oxford-IIIT Pet download):
        root/
          images/          *.jpg
          annotations/
            trimaps/       *.png   (trimap masks, values 1/2/3)
            xmls/          *.xml   (bounding box annotations)
            list.txt       (split info)
            trainval.txt   (train+val filenames)
            test.txt       (test filenames)

    Args:
        root:  Path to the dataset root directory.
        split: 'train', 'val', or 'test'.
        val_fraction: Fraction of trainval to use as validation.
        transform: Optional custom Albumentations transform pipeline.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        val_fraction: float = 0.1,
        transform=None,
    ):
        super().__init__()
        self.root = root
        self.split = split
        self.transform = transform or get_transforms(split)

        # Build class name → index mapping from list.txt
        list_txt = os.path.join(root, "annotations", "list.txt")
        self.class_to_idx = {}
        self.idx_to_class = {}
        self.samples = []  # list of (filename_stem, class_idx)

        with open(list_txt) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                parts = line.split()
                # Format: Image CLASS-ID SPECIES BREED-ID
                stem = parts[0]           # e.g. Abyssinian_1
                class_id = int(parts[1]) - 1  # 0-indexed
                breed = "_".join(stem.split("_")[:-1])
                if breed not in self.class_to_idx:
                    idx = len(self.class_to_idx)
                    self.class_to_idx[breed] = idx
                    self.idx_to_class[idx] = breed

        # Load split-specific filenames
        if split in ("train", "val"):
            split_file = os.path.join(root, "annotations", "trainval.txt")
        else:
            split_file = os.path.join(root, "annotations", "test.txt")

        all_stems = []
        with open(split_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("#") or not line:
                    continue
                parts = line.split()
                stem = parts[0]
                class_id = int(parts[1]) - 1
                all_stems.append((stem, class_id))

        if split in ("train", "val"):
            np.random.seed(42)
            indices = np.random.permutation(len(all_stems))
            n_val = int(len(all_stems) * val_fraction)
            if split == "val":
                all_stems = [all_stems[i] for i in indices[:n_val]]
            else:
                all_stems = [all_stems[i] for i in indices[n_val:]]

        self.samples = all_stems

    def __len__(self) -> int:
        return len(self.samples)

    def _load_bbox_xml(self, stem: str) -> list:
        """Parse Pascal VOC XML to get [xmin, ymin, xmax, ymax]."""
        import xml.etree.ElementTree as ET
        xml_path = os.path.join(self.root, "annotations", "xmls", stem + ".xml")
        if not os.path.exists(xml_path):
            return None
        tree = ET.parse(xml_path)
        root = tree.getroot()
        obj = root.find("object")
        bndbox = obj.find("bndbox")
        xmin = float(bndbox.find("xmin").text)
        ymin = float(bndbox.find("ymin").text)
        xmax = float(bndbox.find("xmax").text)
        ymax = float(bndbox.find("ymax").text)
        return [xmin, ymin, xmax, ymax]

    def __getitem__(self, idx: int):
        stem, class_id = self.samples[idx]

        # ── Image ───────────────────────────────────────────────────────────
        img_path = os.path.join(self.root, "images", stem + ".jpg")
        image = np.array(Image.open(img_path).convert("RGB"))
        orig_h, orig_w = image.shape[:2]

        # ── Bounding box ─────────────────────────────────────────────────────
        bbox_xyxy = self._load_bbox_xml(stem)
        has_bbox = bbox_xyxy is not None
        if not has_bbox:
            # Fallback: use full image
            bbox_xyxy = [0.0, 0.0, float(orig_w), float(orig_h)]

        # ── Mask ─────────────────────────────────────────────────────────────
        mask_path = os.path.join(self.root, "annotations", "trimaps", stem + ".png")
        if os.path.exists(mask_path):
            mask = np.array(Image.open(mask_path))
            mask = (mask - 1).astype(np.int64)  # 1/2/3 → 0/1/2
        else:
            mask = np.zeros((orig_h, orig_w), dtype=np.int64)

        # ── Albumentations transform ──────────────────────────────────────────
        transformed = self.transform(
            image=image,
            mask=mask.astype(np.uint8),
            bboxes=[bbox_xyxy],
            bbox_labels=[0],
        )
        image_t = transformed["image"]        # [3, H, W] float tensor
        # Use torch.as_tensor().detach().clone() to avoid UserWarning about copy constructing from a tensor
        mask_t  = torch.as_tensor(transformed["mask"], dtype=torch.long).clone().detach()

        # Convert bbox back to (cx, cy, w, h) in pixel space after resize
        if transformed["bboxes"]:
            x1, y1, x2, y2 = transformed["bboxes"][0]
        else:
            x1, y1, x2, y2 = 0.0, 0.0, IMAGE_SIZE, IMAGE_SIZE
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        bw = x2 - x1
        bh = y2 - y1
        bbox_t = torch.tensor([cx, cy, bw, bh], dtype=torch.float32)

        return {
            "image":    image_t,
            "label":    torch.tensor(class_id, dtype=torch.long),
            "bbox":     bbox_t,
            "mask":     mask_t,
        }