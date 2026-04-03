"""Custom IoU loss 
"""

import torch
import torch.nn as nn


class IoULoss(nn.Module):
    """IoU loss for bounding box regression.

    Computes 1 - IoU for predicted vs. target boxes in
    (x_center, y_center, width, height) pixel-space format.
    Loss is in range [0, 1].

    Design choice for reduction:
        - "mean" (default): average IoU loss over the batch — gives stable
          gradient signal regardless of batch size.
        - "sum": total IoU loss over the batch — can be useful when combining
          with other losses that are not reduced.
        - "none": returns per-sample IoU loss tensor — useful for debugging or
          custom weighting.
    """

    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        """
        Initialize the IoULoss module.
        Args:
            eps: Small value to avoid division by zero.
            reduction: Specifies the reduction to apply to the output:
                       'none' | 'mean' (default) | 'sum'.
        """
        super().__init__()
        if reduction not in {"none", "mean", "sum"}:
            raise ValueError(
                f"reduction must be one of 'none', 'mean', 'sum', got '{reduction}'"
            )
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        """Compute IoU loss between predicted and target bounding boxes.

        Args:
            pred_boxes:   [B, 4] predicted boxes in (x_center, y_center, w, h) pixel format.
            target_boxes: [B, 4] target   boxes in (x_center, y_center, w, h) pixel format.

        Returns:
            Scalar IoU loss (if reduction != 'none') or [B] per-sample loss.
        """
        # Convert (cx, cy, w, h) -> (x1, y1, x2, y2)
        pred_x1 = pred_boxes[:, 0] - pred_boxes[:, 2] / 2
        pred_y1 = pred_boxes[:, 1] - pred_boxes[:, 3] / 2
        pred_x2 = pred_boxes[:, 0] + pred_boxes[:, 2] / 2
        pred_y2 = pred_boxes[:, 1] + pred_boxes[:, 3] / 2

        tgt_x1 = target_boxes[:, 0] - target_boxes[:, 2] / 2
        tgt_y1 = target_boxes[:, 1] - target_boxes[:, 3] / 2
        tgt_x2 = target_boxes[:, 0] + target_boxes[:, 2] / 2
        tgt_y2 = target_boxes[:, 1] + target_boxes[:, 3] / 2

        # Intersection
        inter_x1 = torch.max(pred_x1, tgt_x1)
        inter_y1 = torch.max(pred_y1, tgt_y1)
        inter_x2 = torch.min(pred_x2, tgt_x2)
        inter_y2 = torch.min(pred_y2, tgt_y2)

        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        intersection = inter_w * inter_h

        # Areas
        pred_area = (pred_x2 - pred_x1).clamp(min=0) * (pred_y2 - pred_y1).clamp(min=0)
        tgt_area  = (tgt_x2  - tgt_x1 ).clamp(min=0) * (tgt_y2  - tgt_y1 ).clamp(min=0)

        union = pred_area + tgt_area - intersection + self.eps

        iou = intersection / union  # [B], in (0, 1]

        # IoU loss in [0, 1]
        loss = 1.0 - iou

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # "none"
            return loss