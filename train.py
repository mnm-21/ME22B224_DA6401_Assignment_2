"""Training entrypoint for all three tasks.

Usage examples:
    python train.py --task classification --data_root /path/to/oxford_pet --epochs 30
    python train.py --task localization  --data_root /path/to/oxford_pet --epochs 20
    python train.py --task segmentation  --data_root /path/to/oxford_pet --epochs 25
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.pets_dataset import OxfordIIITPetDataset
from models.classification import VGG11Classifier
from models.localization import VGG11Localizer
from models.segmentation import VGG11UNet
from losses.iou_loss import IoULoss


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss for multiclass segmentation.

    Args:
        pred:   [B, C, H, W] raw logits.
        target: [B, H, W] long class indices.
    """
    num_classes = pred.shape[1]
    probs = torch.softmax(pred, dim=1)                # [B, C, H, W]
    target_one_hot = torch.zeros_like(probs)
    target_one_hot.scatter_(1, target.unsqueeze(1), 1)  # [B, C, H, W]

    dims = (0, 2, 3)
    intersection = (probs * target_one_hot).sum(dim=dims)
    cardinality  = (probs + target_one_hot).sum(dim=dims)
    dice = (2.0 * intersection + eps) / (cardinality + eps)
    return 1.0 - dice.mean()


# ──────────────────────────────────────────────────────────────────────────────
#  Per-task training loops
# ──────────────────────────────────────────────────────────────────────────────

def train_classification(args):
    device = get_device()
    print(f"[Classification] Training on {device}")

    train_ds = OxfordIIITPetDataset(args.data_root, split="train")
    val_ds   = OxfordIIITPetDataset(args.data_root, split="val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    model = VGG11Classifier(num_classes=37, dropout_p=args.dropout_p).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for batch in train_loader:
            imgs   = batch["image"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            correct    += (logits.argmax(1) == labels).sum().item()
            total      += imgs.size(0)

        train_loss = total_loss / total
        train_acc  = correct / total

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                imgs   = batch["image"].to(device)
                labels = batch["label"].to(device)
                logits = model(imgs)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total   += imgs.size(0)
        val_acc = val_correct / val_total

        scheduler.step()

        print(f"[Cls] Epoch {epoch:3d}/{args.epochs} | "
              f"Loss {train_loss:.4f} | Train Acc {train_acc:.4f} | Val Acc {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "checkpoints/classifier.pth")
            print(f"  → Saved best model (val_acc={val_acc:.4f})")

    print(f"[Classification] Best val accuracy: {best_val_acc:.4f}")


def train_localization(args):
    device = get_device()
    print(f"[Localization] Training on {device}")

    train_ds = OxfordIIITPetDataset(args.data_root, split="train")
    val_ds   = OxfordIIITPetDataset(args.data_root, split="val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    model = VGG11Localizer(dropout_p=args.dropout_p).to(device)

    # Optionally initialise encoder from a pre-trained classifier checkpoint
    cls_ckpt = "checkpoints/classifier.pth"
    if os.path.exists(cls_ckpt):
        cls_state = torch.load(cls_ckpt, map_location="cpu")
        enc_state = {k.replace("encoder.", "", 1): v
                     for k, v in cls_state.items() if k.startswith("encoder.")}
        model.encoder.load_state_dict(enc_state, strict=True)
        print("  → Encoder initialised from classifier.pth")

    mse_loss = nn.MSELoss()
    iou_loss = IoULoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        total_loss, total = 0.0, 0
        for batch in train_loader:
            imgs  = batch["image"].to(device)
            bboxes = batch["bbox"].to(device)     # [B,4] pixel cxcywh

            optimizer.zero_grad()
            pred = model(imgs)
            loss = mse_loss(pred, bboxes) + iou_loss(pred, bboxes)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            total      += imgs.size(0)

        train_loss = total_loss / total

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                imgs   = batch["image"].to(device)
                bboxes = batch["bbox"].to(device)
                pred   = model(imgs)
                loss_v = mse_loss(pred, bboxes) + iou_loss(pred, bboxes)
                val_loss  += loss_v.item() * imgs.size(0)
                val_total += imgs.size(0)
        val_loss /= val_total

        scheduler.step()
        print(f"[Loc] Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "checkpoints/localizer.pth")
            print(f"  → Saved best model (val_loss={val_loss:.4f})")

    print(f"[Localization] Best val loss: {best_val_loss:.4f}")


def train_segmentation(args):
    device = get_device()
    print(f"[Segmentation] Training on {device}")

    train_ds = OxfordIIITPetDataset(args.data_root, split="train")
    val_ds   = OxfordIIITPetDataset(args.data_root, split="val")
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.workers, pin_memory=True)

    model = VGG11UNet(num_classes=3, dropout_p=args.dropout_p).to(device)

    # Optionally initialise encoder from a pre-trained classifier checkpoint
    cls_ckpt = "checkpoints/classifier.pth"
    if os.path.exists(cls_ckpt):
        cls_state = torch.load(cls_ckpt, map_location="cpu")
        enc_state = {k.replace("encoder.", "", 1): v
                     for k, v in cls_state.items() if k.startswith("encoder.")}
        model.encoder.load_state_dict(enc_state, strict=True)
        print("  → Encoder initialised from classifier.pth")

    ce_loss  = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_loss = float("inf")
    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        total_loss, total = 0.0, 0
        for batch in train_loader:
            imgs  = batch["image"].to(device)
            masks = batch["mask"].to(device)     # [B, H, W] long

            optimizer.zero_grad()
            pred = model(imgs)                   # [B, 3, H, W]
            loss = ce_loss(pred, masks) + dice_loss(pred, masks)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            total      += imgs.size(0)

        train_loss = total_loss / total

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        val_loss, val_total = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                imgs  = batch["image"].to(device)
                masks = batch["mask"].to(device)
                pred  = model(imgs)
                loss_v = ce_loss(pred, masks) + dice_loss(pred, masks)
                val_loss  += loss_v.item() * imgs.size(0)
                val_total += imgs.size(0)
        val_loss /= val_total

        scheduler.step()
        print(f"[Seg] Epoch {epoch:3d}/{args.epochs} | "
              f"Train Loss {train_loss:.4f} | Val Loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "checkpoints/unet.pth")
            print(f"  → Saved best model (val_loss={val_loss:.4f})")

    print(f"[Segmentation] Best val loss: {best_val_loss:.4f}")


# ──────────────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train one of the three tasks.")
    p.add_argument("--task", type=str, required=True,
                   choices=["classification", "localization", "segmentation"],
                   help="Which task to train.")
    p.add_argument("--data_root", type=str, required=True,
                   help="Path to the Oxford-IIIT Pet dataset root.")
    p.add_argument("--epochs",     type=int,   default=30)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--dropout_p",  type=float, default=0.5)
    p.add_argument("--workers",    type=int,   default=4)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.task == "classification":
        train_classification(args)
    elif args.task == "localization":
        train_localization(args)
    elif args.task == "segmentation":
        train_segmentation(args)