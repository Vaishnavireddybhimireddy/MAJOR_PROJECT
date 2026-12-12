"""Independent classification and segmentation evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import CLASS_DISPLAY_NAMES, CLASS_FOLDER_NAMES


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    class_names: tuple[str, ...] = CLASS_FOLDER_NAMES,
) -> dict[str, Any]:
    """Compute accuracy, macro/weighted P/R/F1, per-class metrics, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    label_ids = list(range(len(class_names)))

    acc = float(accuracy_score(y_t, y_p)) if y_t.size > 0 else 0.0
    m_p, m_r, m_f1, _ = precision_recall_fscore_support(
        y_t, y_p, labels=label_ids, average="macro", zero_division=0
    )
    w_p, w_r, w_f1, _ = precision_recall_fscore_support(
        y_t, y_p, labels=label_ids, average="weighted", zero_division=0
    )
    pc_p, pc_r, pc_f1, pc_sup = precision_recall_fscore_support(
        y_t, y_p, labels=label_ids, average=None, zero_division=0
    )
    cm = confusion_matrix(y_t, y_p, labels=label_ids).tolist()

    per_class: dict[str, dict[str, Any]] = {}
    for idx, cls_name in enumerate(class_names):
        per_class[cls_name] = {
            "display_name": CLASS_DISPLAY_NAMES.get(cls_name, cls_name),
            "precision": round(float(pc_p[idx]), 4),
            "recall": round(float(pc_r[idx]), 4),
            "f1": round(float(pc_f1[idx]), 4),
            "support": int(pc_sup[idx]),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(m_p), 4),
        "macro_recall": round(float(m_r), 4),
        "macro_f1": round(float(m_f1), 4),
        "weighted_f1": round(float(w_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


class SegmentationMetricAccumulator:
    """Accumulates pixel-level TP/FP/FN strictly over verified masks (has_mask=True)."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self.evaluated_masks = 0
        self.dice_scores: list[float] = []
        self.iou_scores: list[float] = []
        self.tp = 0
        self.fp = 0
        self.fn = 0

    def update(
        self,
        seg_logits: torch.Tensor | None,
        targets: torch.Tensor,
        has_mask: torch.Tensor,
    ) -> None:
        if seg_logits is None or not bool(has_mask.any().item()):
            return
        valid = has_mask.bool()
        preds = torch.sigmoid(seg_logits[valid]) >= self.threshold
        targs = targets[valid] >= 0.5

        for idx in range(preds.shape[0]):
            p = preds[idx]
            t = targs[idx]
            tp_i = int((p & t).sum().item())
            fp_i = int((p & (~t)).sum().item())
            fn_i = int(((~p) & t).sum().item())
            self.tp += tp_i
            self.fp += fp_i
            self.fn += fn_i
            self.evaluated_masks += 1
            denom_dice = 2 * tp_i + fp_i + fn_i
            denom_iou = tp_i + fp_i + fn_i
            self.dice_scores.append((2.0 * tp_i / denom_dice) if denom_dice > 0 else 1.0)
            self.iou_scores.append((tp_i / denom_iou) if denom_iou > 0 else 1.0)

    def compute(self) -> dict[str, Any]:
        if self.evaluated_masks == 0:
            return {
                "evaluated_masks": 0,
                "dice": None,
                "iou": None,
                "precision": None,
                "recall": None,
            }
        prec = self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 1.0
        rec = self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 1.0
        return {
            "evaluated_masks": self.evaluated_masks,
            "dice": round(float(sum(self.dice_scores) / len(self.dice_scores)), 4),
            "iou": round(float(sum(self.iou_scores) / len(self.iou_scores)), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
        }
