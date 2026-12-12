"""Unit and API tests for segmentation mask research and strict verification flags."""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from src.data.segmentation_research import (
    compare_algorithms_on_image,
    run_segmentation_research,
)


def _create_synthetic_leaf_image(path: Path, diseased: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    # Green leaf region
    arr[:, :] = [45, 130, 50]
    if diseased:
        # Rust-colored lesion patch
        arr[80:160, 90:170] = [210, 120, 30]
    Image.fromarray(arr, mode="RGB").save(path)


def test_compare_algorithms_and_research_never_auto_verify(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "data" / "manifests"
    masks_dir = tmp_path / "data" / "segmentation_masks"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for cls, is_dis in (("Brown Rust", True), ("Healthy", False)):
        for i in range(4):
            img_path = dataset_dir / cls / f"leaf_{i}.png"
            _create_synthetic_leaf_image(img_path, diseased=is_dis)
            rows.append(
                {
                    "image_id": f"{cls}/leaf_{i}.png",
                    "rel_path": f"Datasets/{cls}/leaf_{i}.png",
                    "class_folder": cls,
                    "class_display": cls,
                    "split": "train",
                }
            )
    train_path = manifests_dir / "train_manifest.csv"
    pd.DataFrame(rows).to_csv(train_path, index=False)

    comp = compare_algorithms_on_image(
        dataset_dir / "Brown Rust" / "leaf_0.png",
        image_id="Brown Rust/leaf_0.png",
        processed_dir=tmp_path / "processed",
    )
    assert len(comp["algorithms"]) == 3
    hsv_fg = comp["algorithms"]["hsv_lab_color_texture"]["metrics"]["foreground_percentage"]
    assert 5.0 <= hsv_fg <= 40.0

    summary = run_segmentation_research(
        train_manifest_path=train_path,
        masks_dir=masks_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        processed_dir=tmp_path / "processed",
        samples_per_class=3,
        seed=42,
    )
    assert summary["total_sampled"] == 6
    assert summary["verified_count"] == 0
    assert summary["unverified_generated_count"] == 6
    mask_df = pd.read_csv(masks_dir / "mask_manifest.csv")
    assert not mask_df["mask_verified"].any()

    # Verify Segmentation Lab API endpoints
    app = create_app(
        project_root=tmp_path,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        masks_dir=masks_dir,
    )
    client = TestClient(app)

    sum_res = client.get("/api/segmentation/summary")
    assert sum_res.status_code == 200
    assert sum_res.json()["verified_count"] == 0

    comp_res = client.post(
        "/api/segmentation/compare",
        json={"image_id": "Brown Rust/leaf_0.png"},
    )
    assert comp_res.status_code == 200
    comp_data = comp_res.json()
    assert comp_data["mask_verified"] is False
    assert len(comp_data["algorithms"]) == 3
    assert client.get(comp_data["algorithms"][0]["overlay_url"]).status_code == 200

    # Save manually edited mask as verified ground truth
    manual_mask = np.zeros((256, 256), dtype=np.uint8)
    manual_mask[90:150, 95:165] = 255
    buf = io.BytesIO()
    Image.fromarray(manual_mask, mode="L").save(buf, format="PNG")
    data_url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    save_res = client.post(
        "/api/segmentation/save-mask",
        json={
            "image_id": "Brown Rust/leaf_0.png",
            "status": "verified",
            "mask_data_url": data_url,
            "notes": "manually verified lesion",
        },
    )
    assert save_res.status_code == 200
    assert save_res.json()["mask_verified"] is True

    # Explicitly verify empty Healthy mask
    healthy_res = client.post(
        "/api/segmentation/save-mask",
        json={
            "image_id": "Healthy/leaf_0.png",
            "status": "verified",
            "empty_healthy_mask": True,
            "notes": "explicitly verified healthy empty mask",
        },
    )
    assert healthy_res.status_code == 200
    assert healthy_res.json()["metrics"]["foreground_pixels"] == 0

    sum_after = client.get("/api/segmentation/summary").json()
    assert sum_after["verified_count"] == 2
