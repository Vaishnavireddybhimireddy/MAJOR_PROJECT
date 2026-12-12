"""Integration tests for Training, Evaluation, and Prediction Studio API endpoints."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from src.config import CLASS_FOLDER_NAMES


def test_training_evaluation_and_prediction_api(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "data" / "manifests"
    masks_dir = tmp_path / "data" / "segmentation_masks"
    checkpoints_dir = tmp_path / "checkpoints"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    train_rows, val_rows, test_rows = [], [], []
    for cls in CLASS_FOLDER_NAMES[:3]:
        cls_dir = dataset_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(4):
            p = cls_dir / f"w_{i}.png"
            Image.fromarray(np.full((64, 64, 3), 80 + i * 25, dtype=np.uint8)).save(p)
            split = "train" if i < 2 else ("val" if i == 2 else "test")
            row = {
                "image_id": f"{cls}/w_{i}.png",
                "rel_path": f"Datasets/{cls}/w_{i}.png",
                "class_folder": cls,
                "split": split,
            }
            if split == "train":
                train_rows.append(row)
            elif split == "val":
                val_rows.append(row)
            else:
                test_rows.append(row)

    pd.DataFrame(train_rows).to_csv(manifests_dir / "train_manifest.csv", index=False)
    pd.DataFrame(val_rows).to_csv(manifests_dir / "val_manifest.csv", index=False)
    pd.DataFrame(test_rows).to_csv(manifests_dir / "test_manifest.csv", index=False)

    app = create_app(
        project_root=tmp_path,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        masks_dir=masks_dir,
        checkpoints_dir=checkpoints_dir,
    )
    client = TestClient(app)

    # 1. Start smoke training task and poll to completion
    start_res = client.post(
        "/api/training/start",
        json={
            "arch_key": "multitask_unet",
            "epochs": 1,
            "batch_size": 3,
            "num_workers": 0,
            "pretrained": False,
            "use_weighted_ce": False,
            "use_amp": False,
            "device_preference": "cpu",
            "smoke_test": True,
        },
    )
    assert start_res.status_code == 200
    task_id = start_res.json()["task_id"]

    status = None
    for _ in range(120):
        poll = client.get(f"/api/training/tasks/{task_id}")
        assert poll.status_code == 200
        status = poll.json()
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.15)
    assert status is not None and status["status"] == "completed", status

    runs_res = client.get("/api/training/runs")
    assert runs_res.status_code == 200
    runs = runs_res.json()
    assert len(runs) == 1
    ckpt_path = runs[0]["best_checkpoint"]

    # 2. Test evaluation guard on holdout test split
    blocked_test = client.post(
        "/api/evaluation/run",
        json={"checkpoint_path": ckpt_path, "split": "test", "allow_test_eval": False},
    )
    assert blocked_test.status_code == 403

    eval_res = client.post(
        "/api/evaluation/run",
        json={
            "checkpoint_path": ckpt_path,
            "split": "val",
            "batch_size": 3,
            "device_preference": "cpu",
        },
    )
    assert eval_res.status_code == 200
    eval_data = eval_res.json()
    assert client.get(eval_data["plots"]["confusion_matrix"]).status_code == 200

    # 3. Prediction Studio upload (must withhold segmentation when not supervised)
    buf = io.BytesIO()
    Image.fromarray(np.full((128, 128, 3), 150, dtype=np.uint8), mode="RGB").save(
        buf, format="PNG"
    )
    buf.seek(0)
    pred_res = client.post(
        "/api/predict",
        files={"file": ("leaf.png", buf, "image/png")},
        data={"checkpoint_path": ckpt_path, "device_preference": "cpu"},
    )
    assert pred_res.status_code == 200
    pred_data = pred_res.json()
    assert len(pred_data["class_probabilities"]) == 9
    assert pred_data["segmentation_supervised"] is False
    assert pred_data["segmentation_mask_url"] is None
    assert pred_data["segmentation_notice"] is not None
    assert client.get(pred_data["artifacts"]["gradcam_overlay_url"]).status_code == 200

    # Invalid file upload rejected
    bad_res = client.post(
        "/api/predict",
        files={"file": ("bad.txt", io.BytesIO(b"not an image"), "text/plain")},
        data={"checkpoint_path": ckpt_path, "device_preference": "cpu"},
    )
    assert bad_res.status_code == 400
