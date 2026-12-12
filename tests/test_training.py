"""Unit tests for masked multi-task losses, metrics, checkpoint resume, and smoke training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import CLASS_FOLDER_NAMES
from src.training.losses import MultiTaskLoss
from src.training.metrics import (
    SegmentationMetricAccumulator,
    compute_classification_metrics,
)
from src.training.train import TrainConfig, train_model


def test_multitask_loss_ignores_unverified_masks() -> None:
    criterion = MultiTaskLoss(seg_loss_type="bce_dice", lambda_seg=1.0)
    cls_logits = torch.randn(4, 9, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    seg_logits = torch.randn(4, 1, 32, 32, requires_grad=True)
    masks = torch.ones(4, 1, 32, 32)
    has_mask = torch.zeros(4, dtype=torch.bool)

    res_none = criterion(cls_logits, labels, seg_logits, masks, has_mask)
    assert res_none["seg_sample_count"] == 0
    assert float(res_none["seg_loss"].item()) == 0.0
    assert torch.allclose(res_none["total_loss"], res_none["cls_loss"])

    has_mask[1] = True
    res_one = criterion(cls_logits, labels, seg_logits, masks, has_mask)
    assert res_one["seg_sample_count"] == 1
    assert float(res_one["seg_loss"].item()) > 0.0


def test_classification_and_segmentation_metrics() -> None:
    cls_res = compute_classification_metrics([0, 1, 2], [0, 1, 1])
    assert cls_res["accuracy"] == 0.6667
    assert len(cls_res["confusion_matrix"]) == 9

    acc = SegmentationMetricAccumulator()
    acc.update(
        torch.full((2, 1, 8, 8), 5.0),
        torch.ones(2, 1, 8, 8),
        torch.tensor([False, False]),
    )
    assert acc.compute()["evaluated_masks"] == 0
    assert acc.compute()["dice"] is None

    acc.update(
        torch.full((2, 1, 8, 8), 5.0),
        torch.ones(2, 1, 8, 8),
        torch.tensor([True, False]),
    )
    m = acc.compute()
    assert m["evaluated_masks"] == 1
    assert m["dice"] == 1.0
    assert m["iou"] == 1.0


def test_smoke_training_and_checkpoint_resume(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "data" / "manifests"
    masks_dir = tmp_path / "data" / "segmentation_masks"
    checkpoints_dir = tmp_path / "checkpoints"
    experiments_dir = tmp_path / "experiments"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    train_rows = []
    val_rows = []
    for cls in CLASS_FOLDER_NAMES[:3]:
        cls_dir = dataset_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            p = cls_dir / f"img_{i}.png"
            Image.fromarray(np.full((64, 64, 3), 100 + i * 20, dtype=np.uint8)).save(p)
            row = {
                "image_id": f"{cls}/img_{i}.png",
                "rel_path": f"Datasets/{cls}/img_{i}.png",
                "class_folder": cls,
                "split": "train" if i < 3 else "val",
            }
            if i < 3:
                train_rows.append(row)
            else:
                val_rows.append(row)

    pd.DataFrame(train_rows).to_csv(manifests_dir / "train_manifest.csv", index=False)
    pd.DataFrame(val_rows).to_csv(manifests_dir / "val_manifest.csv", index=False)

    cfg = TrainConfig(
        arch_key="multitask_unet",
        epochs=1,
        batch_size=4,
        num_workers=0,
        freeze_encoder_epochs=1,
        pretrained=False,
        use_weighted_ce=False,
        use_amp=False,
        device_preference="cpu",
        smoke_test=True,
        smoke_train_limit=8,
        smoke_val_limit=3,
    )
    res1 = train_model(
        cfg,
        manifests_dir=manifests_dir,
        masks_dir=masks_dir,
        checkpoints_dir=checkpoints_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        processed_dir=None,
    )
    assert res1["epochs_completed"] == 1
    assert (tmp_path / res1["latest_checkpoint"]).exists()

    # Resume for epoch 2
    cfg2 = TrainConfig(
        arch_key="multitask_unet",
        epochs=2,
        batch_size=4,
        num_workers=0,
        freeze_encoder_epochs=1,
        pretrained=False,
        use_weighted_ce=False,
        use_amp=False,
        device_preference="cpu",
        smoke_test=True,
        smoke_train_limit=8,
        smoke_val_limit=3,
        resume_from=str(tmp_path / res1["latest_checkpoint"]),
    )
    res2 = train_model(
        cfg2,
        manifests_dir=manifests_dir,
        masks_dir=masks_dir,
        checkpoints_dir=checkpoints_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        processed_dir=None,
    )
    assert res2["epochs_completed"] == 2
    assert res2["history"][-1]["encoder_frozen"] is False
