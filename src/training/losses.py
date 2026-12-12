"""Classification, masked segmentation, and multi-task loss functions."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss computed per sample on binary logits and masks."""

    def __init__(self, smooth: float = 1e-6) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = torch.sum(probs * targets, dim=dims)
        denom = torch.sum(probs, dim=dims) + torch.sum(targets, dim=dims)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class BinaryFocalLoss(nn.Module):
    """Binary focal loss on raw segmentation logits."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        focal_weight = alpha_t * ((1.0 - p_t) ** self.gamma)
        return (focal_weight * bce).mean()


class CombinedSegmentationLoss(nn.Module):
    """Unified segmentation loss supporting bce, dice, bce_dice, and focal_dice."""

    VALID_TYPES = ("bce", "dice", "bce_dice", "focal_dice")

    def __init__(self, loss_type: str = "bce_dice") -> None:
        super().__init__()
        key = loss_type.strip().lower()
        if key not in self.VALID_TYPES:
            raise ValueError(
                f"Unsupported segmentation loss {loss_type!r}. Valid: {self.VALID_TYPES}"
            )
        self.loss_type = key
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.focal = BinaryFocalLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "bce":
            return self.bce(logits, targets)
        if self.loss_type == "dice":
            return self.dice(logits, targets)
        if self.loss_type == "bce_dice":
            return 0.5 * self.bce(logits, targets) + 0.5 * self.dice(logits, targets)
        return 0.5 * self.focal(logits, targets) + 0.5 * self.dice(logits, targets)


class MultiTaskLoss(nn.Module):
    """Joint objective: Total = Weighted CE + lambda * Masked Segmentation Loss.

    Segmentation loss is computed ONLY for batch elements where `has_mask` is True.
    Samples without verified masks never contribute synthetic zero-mask loss.
    """

    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        seg_loss_type: str = "bce_dice",
        lambda_seg: float = 1.0,
    ) -> None:
        super().__init__()
        self.cls_loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        self.seg_loss_fn = CombinedSegmentationLoss(loss_type=seg_loss_type)
        self.lambda_seg = float(lambda_seg)

    def forward(
        self,
        cls_logits: torch.Tensor,
        labels: torch.Tensor,
        seg_logits: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        has_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        cls_loss = self.cls_loss_fn(cls_logits, labels)

        seg_sample_count = 0
        if (
            seg_logits is not None
            and masks is not None
            and has_mask is not None
            and bool(has_mask.any().item())
        ):
            valid_idx = has_mask.bool()
            seg_sample_count = int(valid_idx.sum().item())
            seg_loss = self.seg_loss_fn(seg_logits[valid_idx], masks[valid_idx])
        else:
            seg_loss = cls_logits.new_tensor(0.0)

        total_loss = cls_loss + self.lambda_seg * seg_loss
        return {
            "total_loss": total_loss,
            "cls_loss": cls_loss,
            "seg_loss": seg_loss,
            "seg_sample_count": seg_sample_count,
        }
