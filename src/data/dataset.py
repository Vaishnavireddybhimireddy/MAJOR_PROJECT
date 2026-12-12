"""Lazy PyTorch Dataset, DataLoader builder, and class-imbalance weight analysis."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_NAMES,
    CLASS_TO_IDX,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MANIFESTS_DIR,
    PAD_COLOR_RGB,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
)
from src.data.augmentation import apply_training_augmentation, build_train_augmentation
from src.data.preprocessing import (
    canvas_to_normalized_tensor,
    get_cached_canvas_path,
    preprocess_pil_to_canvas,
)


def compute_class_weights(
    manifest_df: pd.DataFrame,
    class_names: tuple[str, ...] = CLASS_FOLDER_NAMES,
) -> dict[str, Any]:
    """Compute inverse-frequency class weights for Weighted CrossEntropyLoss.

    Uses standard balanced inverse frequency:
        w_c = N / (K * n_c)
    where N is total training samples, K is number of classes, and n_c is class count.
    Weighted loss is used WITHOUT combining with WeightedRandomSampler to avoid
    over-compensating minority classes.
    """
    counts_series = manifest_df["class_folder"].value_counts()
    counts = {cls: int(counts_series.get(cls, 0)) for cls in class_names}
    total = sum(counts.values())
    k = len(class_names)

    raw_weights: dict[str, float] = {}
    for cls, cnt in counts.items():
        raw_weights[cls] = round(total / (k * cnt), 6) if cnt > 0 else 0.0

    weight_list = [raw_weights[cls] for cls in class_names]
    positive_counts = [c for c in counts.values() if c > 0]
    imbalance_ratio = (
        round(max(positive_counts) / min(positive_counts), 2)
        if positive_counts
        else 0.0
    )

    return {
        "strategy": "inverse_frequency_weighted_crossentropy",
        "combined_with_weighted_sampler": False,
        "rationale": (
            "Weighted CrossEntropyLoss alone compensates for class imbalance (~5x ratio) "
            "without duplicating minority samples via WeightedRandomSampler."
        ),
        "total_samples": total,
        "num_classes": k,
        "imbalance_ratio_max_min": imbalance_ratio,
        "class_counts": counts,
        "class_weights": raw_weights,
        "weight_tensor_values": weight_list,
    }


def generate_class_imbalance_report(
    train_manifest_path: Path = MANIFESTS_DIR / "train_manifest.csv",
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Analyze training split class counts and write imbalance report."""
    df = pd.read_csv(train_manifest_path)
    info = compute_class_weights(df)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "class_imbalance_report.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Class Imbalance & Loss Weighting Report (Train Split)",
        "",
        f"- **Strategy:** `{info['strategy']}`",
        f"- **Combined with WeightedRandomSampler:** `{info['combined_with_weighted_sampler']}`",
        f"- **Total Train Samples:** {info['total_samples']}",
        f"- **Max/Min Imbalance Ratio:** {info['imbalance_ratio_max_min']}x",
        "",
        "| Class Folder | Display Name | Train Count | Inverse-Freq Weight |",
        "| --- | --- | ---: | ---: |",
    ]
    for cls in CLASS_FOLDER_NAMES:
        lines.append(
            f"| `{cls}` | {CLASS_DISPLAY_NAMES[cls]} | {info['class_counts'][cls]} | {info['class_weights'][cls]:.4f} |"
        )
    lines.append("")
    (reports_dir / "class_imbalance_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return info


class WheatDiseaseDataset(Dataset):
    """Memory-efficient PyTorch Dataset for 9-class wheat classification & optional masks."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split: str,
        project_root: Path = PROJECT_ROOT,
        processed_dir: Path | None = PROCESSED_DATA_DIR,
        class_to_idx: dict[str, int] = CLASS_TO_IDX,
        image_size: int = IMAGE_SIZE,
        pad_color: tuple[int, int, int] = PAD_COLOR_RGB,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
        augment: bool | None = None,
        smoke_test_limit: int | None = None,
    ) -> None:
        df = manifest_df.copy()
        if "split" in df.columns:
            df = df[df["split"] == split].reset_index(drop=True)
        if smoke_test_limit is not None and smoke_test_limit > 0:
            # Sample round-robin across classes so smoke tests cover all classes.
            df = (
                df.assign(_cls_rank=df.groupby("class_folder", sort=True).cumcount())
                .sort_values(["_cls_rank", "class_folder", "image_id"])
                .drop(columns=["_cls_rank"])
                .head(smoke_test_limit)
                .reset_index(drop=True)
            )

        self.records = df.to_dict(orient="records")
        self.split = split
        self.project_root = Path(project_root)
        self.processed_dir = Path(processed_dir) if processed_dir is not None else None
        self.class_to_idx = class_to_idx
        self.image_size = image_size
        self.pad_color = pad_color
        self.mean = mean
        self.std = std

        # Strictly enforce: augmentations are ONLY applied to the training split.
        self.augment = (split == "train") if augment is None else (augment and split == "train")
        self.transform = (
            build_train_augmentation(image_size=image_size, pad_color=pad_color)
            if self.augment
            else None
        )

    def __len__(self) -> int:
        return len(self.records)

    def _load_canvas(self, rec: dict[str, Any]) -> Image.Image:
        if self.processed_dir is not None:
            cached_path = get_cached_canvas_path(
                str(rec["image_id"]), processed_dir=self.processed_dir
            )
            if cached_path.exists():
                with Image.open(cached_path) as cim:
                    return cim.convert("RGB")

        src_path = self.project_root / str(rec["rel_path"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(src_path) as img:
                return preprocess_pil_to_canvas(
                    img, target_size=self.image_size, pad_color=self.pad_color
                )

    def _load_verified_mask(self, rec: dict[str, Any]) -> tuple[np.ndarray | None, bool]:
        has_verified = bool(rec.get("mask_verified", False))
        mask_rel = rec.get("mask_path")
        if not has_verified or not isinstance(mask_rel, str) or not mask_rel:
            return None, False
        mask_path = self.project_root / mask_rel
        if not mask_path.exists():
            return None, False
        with Image.open(mask_path) as m_img:
            m_gray = m_img.convert("L")
            if m_gray.size != (self.image_size, self.image_size):
                m_gray = m_gray.resize(
                    (self.image_size, self.image_size), Image.Resampling.NEAREST
                )
            mask_arr = (np.asarray(m_gray, dtype=np.uint8) > 127).astype(np.uint8)
        return mask_arr, True

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        canvas = self._load_canvas(rec)
        mask_arr, has_mask = self._load_verified_mask(rec)

        if self.transform is not None:
            canvas_np = np.asarray(canvas, dtype=np.uint8)
            aug_img, aug_mask = apply_training_augmentation(
                canvas_np, self.transform, mask=mask_arr
            )
            canvas = Image.fromarray(aug_img, mode="RGB")
            mask_arr = aug_mask

        image_tensor = canvas_to_normalized_tensor(
            canvas, mean=self.mean, std=self.std
        )
        label = int(self.class_to_idx[str(rec["class_folder"])])

        if mask_arr is None:
            mask_tensor = torch.zeros(
                (1, self.image_size, self.image_size), dtype=torch.float32
            )
        else:
            mask_tensor = torch.from_numpy(mask_arr.astype(np.float32)).unsqueeze(0)

        return {
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "mask": mask_tensor,
            "has_mask": torch.tensor(has_mask, dtype=torch.bool),
            "image_id": str(rec["image_id"]),
        }


def create_dataloader(
    manifest_df: pd.DataFrame,
    split: str,
    batch_size: int = 8,
    num_workers: int = 2,
    pin_memory: bool = False,
    smoke_test_limit: int | None = None,
    augment: bool | None = None,
    project_root: Path = PROJECT_ROOT,
    processed_dir: Path | None = PROCESSED_DATA_DIR,
) -> DataLoader:
    """Create configured PyTorch DataLoader for train, val, or test split."""
    dataset = WheatDiseaseDataset(
        manifest_df=manifest_df,
        split=split,
        project_root=project_root,
        processed_dir=processed_dir,
        augment=augment,
        smoke_test_limit=smoke_test_limit,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
        drop_last=False,
    )
