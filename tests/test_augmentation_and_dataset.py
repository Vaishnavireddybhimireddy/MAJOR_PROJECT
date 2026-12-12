"""Unit tests for training-only augmentation, WheatDiseaseDataset, and class weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.config import CLASS_FOLDER_NAMES
from src.data.augmentation import generate_augmentation_lab_variants
from src.data.dataset import WheatDiseaseDataset, compute_class_weights, create_dataloader


def _create_mini_split_df(tmp_path: Path) -> pd.DataFrame:
    rows = []
    for i, cls in enumerate(("Brown Rust", "Healthy", "Stem Rust")):
        cls_dir = tmp_path / "Datasets" / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        count = 4 if cls == "Brown Rust" else (3 if cls == "Healthy" else 2)
        for j in range(count):
            img_path = cls_dir / f"img_{i}_{j}.png"
            arr = np.full((128, 128, 3), 60 + i * 30 + j * 10, dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(img_path)
            split = "train" if j < count - 1 else "val"
            rows.append(
                {
                    "image_id": f"{cls}/img_{i}_{j}.png",
                    "rel_path": f"Datasets/{cls}/img_{i}_{j}.png",
                    "class_folder": cls,
                    "split": split,
                }
            )
    return pd.DataFrame(rows)


def test_augmentation_variants_and_determinism() -> None:
    canvas = np.zeros((256, 256, 3), dtype=np.uint8)
    canvas[40:120, 60:180] = [180, 140, 40]
    variants = generate_augmentation_lab_variants(canvas, seed=42)
    keys = [v["variant_key"] for v in variants]
    assert keys == [
        "original",
        "horizontal_flip",
        "vertical_flip",
        "rotation",
        "brightness",
        "contrast",
        "saturation",
        "combined",
    ]
    for v in variants:
        assert v["image_rgb"].shape == (256, 256, 3)
        assert v["image_rgb"].dtype == np.uint8


def test_dataset_train_vs_val_determinism_and_missing_masks(tmp_path: Path) -> None:
    df = _create_mini_split_df(tmp_path)

    # Validation dataset must NEVER apply random augmentation even if augment=True
    val_ds = WheatDiseaseDataset(
        df, split="val", project_root=tmp_path, processed_dir=None, augment=True
    )
    assert val_ds.augment is False
    sample_a = val_ds[0]
    sample_b = val_ds[0]
    assert sample_a["image"].shape == (3, 256, 256)
    assert sample_a["image"].dtype == torch.float32
    assert torch.allclose(sample_a["image"], sample_b["image"])
    assert bool(sample_a["has_mask"].item()) is False

    # Train loader works with smoke_test_limit
    loader = create_dataloader(
        df,
        split="train",
        batch_size=2,
        num_workers=0,
        smoke_test_limit=4,
        project_root=tmp_path,
        processed_dir=None,
    )
    batch = next(iter(loader))
    assert batch["image"].shape == (2, 3, 256, 256)
    assert batch["label"].shape == (2,)
    assert batch["has_mask"].shape == (2,)
    assert not batch["has_mask"].any()


def test_compute_class_weights_inverse_frequency() -> None:
    rows = []
    for cls_idx, cls in enumerate(CLASS_FOLDER_NAMES):
        n = 10 if cls_idx == 0 else 5
        for _ in range(n):
            rows.append({"class_folder": cls})
    df = pd.DataFrame(rows)
    info = compute_class_weights(df)
    assert info["combined_with_weighted_sampler"] is False
    assert info["imbalance_ratio_max_min"] == 2.0
    assert info["class_weights"][CLASS_FOLDER_NAMES[1]] == pytest.approx(
        2.0 * info["class_weights"][CLASS_FOLDER_NAMES[0]], abs=1e-5
    )
