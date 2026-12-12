"""Matplotlib research plots for confusion matrix and per-class evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import CLASS_DISPLAY_NAMES, CLASS_FOLDER_NAMES  # noqa: E402


def save_confusion_matrix_plot(
    cm: list[list[int]], out_path: Path, title: str = "Confusion Matrix"
) -> Path:
    """Save normalized/count confusion matrix heatmap figure."""
    arr = np.asarray(cm, dtype=np.int64)
    labels = [CLASS_DISPLAY_NAMES[c] for c in CLASS_FOLDER_NAMES]

    fig, ax = plt.subplots(figsize=(9.5, 8))
    im = ax.imshow(arr, interpolation="nearest", cmap="Teal" if "Teal" in plt.colormaps() else "YlGnBu")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True Label",
        xlabel="Predicted Label",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=38, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)

    thresh = arr.max() / 2.0 if arr.size > 0 else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j,
                i,
                str(arr[i, j]),
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=8,
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_per_class_f1_plot(
    per_class: dict[str, dict[str, Any]],
    out_path: Path,
    title: str = "Per-Class Precision / Recall / F1",
) -> Path:
    """Save grouped bar chart of per-class precision, recall, and F1."""
    labels = [per_class[c]["display_name"] for c in CLASS_FOLDER_NAMES if c in per_class]
    prec = [per_class[c]["precision"] for c in CLASS_FOLDER_NAMES if c in per_class]
    rec = [per_class[c]["recall"] for c in CLASS_FOLDER_NAMES if c in per_class]
    f1 = [per_class[c]["f1"] for c in CLASS_FOLDER_NAMES if c in per_class]

    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - width, prec, width, label="Precision", color="#0284c7")
    ax.bar(x, rec, width, label="Recall", color="#d97706")
    ax.bar(x + width, f1, width, label="F1-Score", color="#0f766e")

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
