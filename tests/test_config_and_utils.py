"""Unit tests for configuration, reproducibility, and experiment tracking."""

from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from src.config import (
    CLASS_DISPLAY_NAMES,
    CLASS_FOLDER_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_CLASSES,
    PAD_COLOR_RGB,
    RAW_DATASET_DIR,
    RuntimeConfig,
    SPLIT_RATIOS,
    resolve_device,
)
from src.utils.experiments import ExperimentTracker
from src.utils.reproducibility import (
    get_dependency_versions,
    get_hardware_info,
    set_seed,
)


def test_class_mappings_and_constants() -> None:
    assert NUM_CLASSES == 9
    assert len(CLASS_FOLDER_NAMES) == 9
    assert len(CLASS_TO_IDX) == 9
    assert len(IDX_TO_CLASS) == 9
    assert CLASS_DISPLAY_NAMES["Leaf Blight  Spot Blotch"] == "Leaf Blight Spot Blotch"
    for name, idx in CLASS_TO_IDX.items():
        assert IDX_TO_CLASS[idx] == name
    assert IMAGE_SIZE == 256
    assert PAD_COLOR_RGB == (124, 116, 104)
    assert len(IMAGENET_MEAN) == 3
    assert len(IMAGENET_STD) == 3
    assert pytest.approx(sum(SPLIT_RATIOS.values()), rel=1e-9) == 1.0


def test_raw_dataset_folders_match_config() -> None:
    assert RAW_DATASET_DIR.exists(), f"Missing dataset dir: {RAW_DATASET_DIR}"
    found = sorted(p.name for p in RAW_DATASET_DIR.iterdir() if p.is_dir())
    assert found == sorted(CLASS_FOLDER_NAMES)


def test_resolve_device_and_runtime_config() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert auto_dev.type == expected
    with pytest.raises(ValueError):
        resolve_device("tpu")

    cfg = RuntimeConfig()
    assert cfg.to_dict()["image_size"] == 256


def test_set_seed_reproducibility() -> None:
    set_seed(123)
    py_a = [random.random() for _ in range(3)]
    np_a = np.random.rand(3)
    torch_a = torch.rand(3)

    set_seed(123)
    py_b = [random.random() for _ in range(3)]
    np_b = np.random.rand(3)
    torch_b = torch.rand(3)

    assert py_a == py_b
    assert np.allclose(np_a, np_b)
    assert torch.allclose(torch_a, torch_b)


def test_hardware_and_dependency_metadata() -> None:
    hw = get_hardware_info()
    assert hw["python_version"]
    assert hw["torch_version"]
    assert isinstance(hw["cuda_available"], bool)
    assert hw["cpu_count_logical"] >= 1

    deps = get_dependency_versions()
    assert deps["torch"] != "not_installed"
    assert deps["fastapi"] != "not_installed"
    assert deps["cv2"] != "not_installed"


def test_experiment_tracker_lifecycle(tmp_path) -> None:
    tracker = ExperimentTracker(base_dir=tmp_path)
    created = tracker.create_experiment(
        stage="smoke_check",
        dataset_version="raw_v1",
        model_architecture="none",
        config={"seed": 42},
        hyperparameters={"batch_size": 8},
    )
    assert created.status == "running"

    completed = tracker.complete_experiment(
        created.experiment_id,
        results={"valid_images": 9690},
        checkpoint_refs=["ckpt/test.pt"],
    )
    assert completed.status == "completed"
    assert completed.results["valid_images"] == 9690
    assert completed.checkpoint_refs == ["ckpt/test.pt"]
    assert completed.duration_seconds is not None and completed.duration_seconds >= 0.0

    failed_rec = tracker.create_experiment(stage="failure_check")
    failed = tracker.fail_experiment(failed_rec.experiment_id, "simulated error")
    assert failed.status == "failed"
    assert failed.error == "simulated error"

    listed = tracker.list_experiments()
    assert len(listed) == 2
    assert {r.experiment_id for r in listed} == {
        created.experiment_id,
        failed_rec.experiment_id,
    }
