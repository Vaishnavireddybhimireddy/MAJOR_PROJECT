"""Unit tests for dataset inspection module."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image

from src.data.inspect import inspect_dataset


def _save_test_image(path: Path, size: tuple[int, int], mode: str = "RGB") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new(mode, size, color=128 if mode == "L" else (120, 80, 40))
    img.save(path)


def test_inspect_dataset_handles_valid_corrupted_and_folder_checks(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"

    expected = ("Brown Rust", "Healthy", "Stem Rust")

    _save_test_image(dataset_dir / "Brown Rust" / "img1.png", (100, 80), "RGB")
    _save_test_image(dataset_dir / "Brown Rust" / "img2.jpg", (200, 100), "RGB")
    _save_test_image(dataset_dir / "Healthy" / "img3.png", (64, 64), "RGBA")
    # Corrupted image file
    bad_file = dataset_dir / "Healthy" / "corrupt.jpg"
    bad_file.write_bytes(b"not-an-image")
    # Unsupported file
    txt_file = dataset_dir / "Healthy" / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    # Unexpected folder (and "Stem Rust" intentionally missing)
    _save_test_image(dataset_dir / "Wrong Folder" / "extra.png", (50, 50), "RGB")

    summary = inspect_dataset(
        dataset_dir=dataset_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        expected_classes=expected,
        project_root=tmp_path,
    )

    assert summary["valid_images_count"] == 4
    assert summary["corrupted_files_count"] == 2
    assert summary["missing_class_folders"] == ["Stem Rust"]
    assert summary["unexpected_class_folders"] == ["Wrong Folder"]
    assert summary["class_counts"]["Brown Rust"] == 2
    assert summary["class_counts"]["Healthy"] == 1
    assert summary["color_mode_counts"]["RGBA"] == 1
    assert summary["extension_counts"][".png"] == 3
    assert summary["extension_counts"][".jpg"] == 1

    manifest_df = pd.read_csv(manifests_dir / "original_image_manifest.csv")
    corrupted_df = pd.read_csv(reports_dir / "corrupted_images.csv")
    assert len(manifest_df) == 4
    assert len(corrupted_df) == 2
    assert (reports_dir / "dataset_inspection_summary.json").exists()
    assert (reports_dir / "dataset_inspection_report.md").exists()
