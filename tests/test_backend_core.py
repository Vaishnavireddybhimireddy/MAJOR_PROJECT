"""Integration tests for FastAPI backend endpoints (Pipeline, Dataset, Preprocessing)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import create_app
from src.config import IMAGENET_MEAN, IMAGENET_STD, PAD_COLOR_RGB
from src.data.inspect import inspect_dataset


def _setup_mini_project(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "data" / "manifests"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"

    (dataset_dir / "Brown Rust").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "Healthy").mkdir(parents=True, exist_ok=True)

    arr1 = np.full((120, 240, 3), 200, dtype=np.uint8)
    Image.fromarray(arr1, mode="RGB").save(dataset_dir / "Brown Rust" / "rust_1.png")
    arr2 = np.full((256, 256, 3), 80, dtype=np.uint8)
    Image.fromarray(arr2, mode="RGB").save(dataset_dir / "Healthy" / "healthy_1.jpg")

    inspect_dataset(
        dataset_dir=dataset_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        expected_classes=("Brown Rust", "Healthy"),
        project_root=tmp_path,
    )
    return tmp_path, manifests_dir, reports_dir, experiments_dir


def test_backend_health_dataset_pipeline_and_preprocessing(tmp_path: Path) -> None:
    root, manifests_dir, reports_dir, experiments_dir = _setup_mini_project(tmp_path)
    app = create_app(
        project_root=root,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
    )
    client = TestClient(app)

    # 1. Health & Hardware
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    hw_res = client.get("/api/hardware")
    assert hw_res.status_code == 200
    assert "hardware" in hw_res.json()

    # 2. Pipeline Stages
    stages_res = client.get("/api/pipeline/stages")
    assert stages_res.status_code == 200
    stages = stages_res.json()
    assert len(stages) >= 4
    assert stages[0]["stage_key"] == "dataset_inspection"
    assert stages[0]["status"] == "completed"

    # Unknown stage returns 404
    assert client.post("/api/pipeline/run/nonexistent_stage").status_code == 404

    # 3. Dataset Summary, Pagination, Image Serving, and Traversal Guard
    summary_res = client.get("/api/dataset/summary")
    assert summary_res.status_code == 200
    assert summary_res.json()["valid_images_count"] == 2

    imgs_res = client.get("/api/dataset/images?page=1&page_size=1")
    assert imgs_res.status_code == 200
    imgs_payload = imgs_res.json()
    assert imgs_payload["total"] == 2
    assert imgs_payload["total_pages"] == 2
    assert len(imgs_payload["items"]) == 1

    # Traversal attempt rejected
    assert client.get("/api/dataset/image?image_id=../secret.txt").status_code == 400
    assert client.get("/api/dataset/image?image_id=Brown Rust/rust_1.png").status_code == 200

    # 4. 14-Stage Preprocessing Trace + Artifacts + Paginated Tensor Slice
    trace_res = client.post(
        "/api/preprocessing/trace",
        json={"image_id": "Brown Rust/rust_1.png", "target_size": 256},
    )
    assert trace_res.status_code == 200
    trace_data = trace_res.json()
    assert len(trace_data["stages"]) == 14
    assert len(trace_data["histogram_before_norm"]) == 24
    assert len(trace_data["histogram_after_norm"]) == 24

    stage9 = trace_data["stages"][8]
    assert stage9["padding_overlay_url"] is not None
    assert client.get(stage9["padding_overlay_url"]).status_code == 200

    stage14 = trace_data["stages"][13]
    assert stage14["stats"]["shape"] == [3, 256, 256]
    assert len(stage14["channel_urls"]) == 3
    assert client.get(stage14["channel_urls"][0]).status_code == 200

    slice_res = client.get(
        f"/api/preprocessing/tensor-slice?trace_id={trace_data['trace_id']}&stage_number=14&channel=0&row_start=0&row_count=8&col_start=0&col_count=8"
    )
    assert slice_res.status_code == 200
    slice_data = slice_res.json()
    assert slice_data["shape"] == [3, 256, 256]
    assert slice_data["row_count"] == 8
    assert slice_data["col_count"] == 8
    expected_pad_r = round((PAD_COLOR_RGB[0] / 255.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0], 6)
    assert abs(slice_data["values"][0][0] - expected_pad_r) < 1e-4

    # 5. Experiments listing
    exp_res = client.get("/api/experiments")
    assert exp_res.status_code == 200
    assert len(exp_res.json()) >= 1


def test_pipeline_background_task_execution(tmp_path: Path) -> None:
    root, manifests_dir, reports_dir, experiments_dir = _setup_mini_project(tmp_path)
    app = create_app(
        project_root=root,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
    )
    client = TestClient(app)

    run_res = client.post("/api/pipeline/run/duplicate_detection", json={"parameters": {"phash_threshold": 6, "max_workers": 1}})
    assert run_res.status_code == 200
    task_id = run_res.json()["task_id"]

    status = None
    for _ in range(40):
        poll = client.get(f"/api/pipeline/tasks/{task_id}")
        assert poll.status_code == 200
        status = poll.json()
        if status["status"] in {"completed", "failed"}:
            break
        time.sleep(0.1)

    assert status is not None
    assert status["status"] == "completed", status
    assert status["result"]["input_valid_images"] == 2
