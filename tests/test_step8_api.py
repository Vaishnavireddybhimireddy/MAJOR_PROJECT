"""Integration tests for Duplicate Analysis, Splitting, and Augmentation endpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from src.data.duplicate_detection import run_duplicate_detection
from src.data.inspect import inspect_dataset
from src.data.split_dataset import split_dataset


def _setup_full_mini_pipeline(tmp_path: Path) -> TestClient:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "data" / "manifests"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"

    expected = ("Brown Rust", "Healthy")
    (dataset_dir / "Brown Rust").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "Healthy").mkdir(parents=True, exist_ok=True)

    for idx in range(10):
        rng = np.random.default_rng(100 + idx)
        arr = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(dataset_dir / "Brown Rust" / f"br_{idx}.png")
    for idx in range(10):
        rng = np.random.default_rng(200 + idx)
        arr = rng.integers(30, 220, size=(128, 128, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(dataset_dir / "Healthy" / f"he_{idx}.png")

    # Add 1 exact duplicate + 1 near-duplicate
    (dataset_dir / "Brown Rust" / "br_0_copy.png").write_bytes(
        (dataset_dir / "Brown Rust" / "br_0.png").read_bytes()
    )
    arr_near = np.array(Image.open(dataset_dir / "Healthy" / "he_0.png"), dtype=np.int16)
    Image.fromarray(np.clip(arr_near + 3, 0, 255).astype(np.uint8)).save(
        dataset_dir / "Healthy" / "he_0_near.png"
    )

    inspect_dataset(
        dataset_dir=dataset_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        expected_classes=expected,
        project_root=tmp_path,
    )
    run_duplicate_detection(
        original_manifest_path=manifests_dir / "original_image_manifest.csv",
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        phash_threshold=6,
        max_workers=1,
    )
    split_dataset(
        grouped_manifest_path=manifests_dir / "final_grouped_manifest.csv",
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        seed=42,
    )

    app = create_app(
        project_root=tmp_path,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
    )
    return TestClient(app)


def test_duplicate_splitting_and_augmentation_endpoints(tmp_path: Path) -> None:
    client = _setup_full_mini_pipeline(tmp_path)

    # 1. Duplicate analysis endpoints
    dup_sum = client.get("/api/duplicates/summary")
    assert dup_sum.status_code == 200
    assert dup_sum.json()["exact_duplicate_copies_removed"] == 1

    exact_res = client.get("/api/duplicates/exact?page=1&page_size=10")
    assert exact_res.status_code == 200
    assert exact_res.json()["total_groups"] == 1

    near_res = client.get("/api/duplicates/near?page=1&page_size=10")
    assert near_res.status_code == 200
    near_items = near_res.json()["items"]
    assert len(near_items) >= 1

    pair_id = near_items[0]["pair_id"]
    dec_res = client.post(
        "/api/duplicates/decision",
        json={"key": pair_id, "decision": "rejected", "notes": "test rejection"},
    )
    assert dec_res.status_code == 200
    assert dec_res.json()["updated_near_rows"] == 1

    # 2. Splitting summary + overwrite guard
    split_sum = client.get("/api/splitting/summary")
    assert split_sum.status_code == 200
    assert split_sum.json()["split"]["integrity"]["zero_overlaps"] is True
    assert split_sum.json()["class_imbalance"]["combined_with_weighted_sampler"] is False

    blocked_res = client.post(
        "/api/splitting/run", json={"seed": 42, "confirm_overwrite": False}
    )
    assert blocked_res.status_code == 409

    # 3. Augmentation preview + artifact serving
    aug_res = client.post(
        "/api/augmentation/preview",
        json={"image_id": "Brown Rust/br_0.png", "rotation_angle": 15.0, "seed": 42},
    )
    assert aug_res.status_code == 200
    aug_data = aug_res.json()
    assert len(aug_data["variants"]) == 8
    assert client.get(aug_data["variants"][0]["image_url"]).status_code == 200
    assert client.get(aug_data["variants"][-1]["image_url"]).status_code == 200
