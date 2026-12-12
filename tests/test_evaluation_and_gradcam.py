"""Unit tests for Grad-CAM explainability, plotting, and checkpoint evaluation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.config import CLASS_FOLDER_NAMES
from src.evaluation.evaluate import evaluate_checkpoint
from src.evaluation.gradcam import compute_gradcam, render_gradcam_visuals
from src.models.multitask_model import build_model
from src.training.train import TrainConfig, train_model


def test_gradcam_works_even_with_frozen_encoder() -> None:
    model = build_model("multitask_unet", pretrained=False)
    model.freeze_encoder()
    x = torch.randn(1, 3, 256, 256)
    res = compute_gradcam(model, x)
    assert res["heatmap"].shape == (256, 256)
    assert float(res["heatmap"].min()) >= 0.0
    assert float(res["heatmap"].max()) <= 1.0
    assert len(res["class_probabilities"]) == 9
    assert abs(sum(c["probability"] for c in res["class_probabilities"]) - 1.0) < 1e-4

    canvas = np.full((256, 256, 3), 120, dtype=np.uint8)
    hm_rgb, ov_rgb = render_gradcam_visuals(canvas, res["heatmap"])
    assert hm_rgb.shape == (256, 256, 3)
    assert ov_rgb.shape == (256, 256, 3)


def test_evaluate_checkpoint_generates_metrics_and_plots(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "data" / "manifests"
    masks_dir = tmp_path / "data" / "segmentation_masks"
    checkpoints_dir = tmp_path / "checkpoints"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows = [], []
    for cls in CLASS_FOLDER_NAMES[:3]:
        cls_dir = dataset_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            p = cls_dir / f"s_{i}.png"
            Image.fromarray(np.full((64, 64, 3), 90 + i * 25, dtype=np.uint8)).save(p)
            row = {
                "image_id": f"{cls}/s_{i}.png",
                "rel_path": f"Datasets/{cls}/s_{i}.png",
                "class_folder": cls,
                "split": "train" if i < 2 else "val",
            }
            (train_rows if i < 2 else val_rows).append(row)

    pd.DataFrame(train_rows).to_csv(manifests_dir / "train_manifest.csv", index=False)
    pd.DataFrame(val_rows).to_csv(manifests_dir / "val_manifest.csv", index=False)

    train_res = train_model(
        TrainConfig(
            arch_key="efficientnet_b0_cbam",
            epochs=1,
            batch_size=3,
            num_workers=0,
            pretrained=False,
            use_weighted_ce=False,
            use_amp=False,
            device_preference="cpu",
            smoke_test=True,
        ),
        manifests_dir=manifests_dir,
        masks_dir=masks_dir,
        checkpoints_dir=checkpoints_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        processed_dir=None,
    )

    eval_res = evaluate_checkpoint(
        checkpoint_path=tmp_path / train_res["best_checkpoint"],
        split="val",
        batch_size=3,
        num_workers=0,
        device_preference="cpu",
        manifests_dir=manifests_dir,
        masks_dir=masks_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        processed_dir=None,
    )
    assert eval_res["samples_evaluated"] == 3
    assert eval_res["segmentation_supervised"] is False
    eval_dir = reports_dir / "evaluations" / eval_res["eval_id"]
    assert (eval_dir / "confusion_matrix.png").exists()
    assert (eval_dir / "per_class_f1.png").exists()
    assert (eval_dir / "evaluation_report.json").exists()
