"""Unit tests for reproducible group-aware stratified dataset splitting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.split_dataset import split_dataset


def _make_grouped_manifest(path: Path) -> None:
    rows = []
    classes = ["Brown Rust", "Healthy", "Stem Rust"]
    counts = [40, 30, 20]
    img_counter = 0
    grp_counter = 0
    for cls, count in zip(classes, counts):
        i = 0
        while i < count:
            grp_counter += 1
            grp_size = 2 if i + 1 < count and grp_counter % 4 == 0 else 1
            for _ in range(grp_size):
                img_counter += 1
                rows.append(
                    {
                        "image_id": f"{cls}/img_{img_counter:04d}.png",
                        "rel_path": f"Datasets/{cls}/img_{img_counter:04d}.png",
                        "filename": f"img_{img_counter:04d}.png",
                        "class_folder": cls,
                        "class_display": cls,
                        "sha256": f"sha_{img_counter:04d}",
                        "group_id": f"grp_{grp_counter:04d}",
                        "group_size": grp_size,
                    }
                )
                i += 1
    pd.DataFrame(rows).to_csv(path, index=False)


def test_split_dataset_group_stratified_and_overwrite_guarded(tmp_path: Path) -> None:
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    grouped_path = manifests_dir / "final_grouped_manifest.csv"
    _make_grouped_manifest(grouped_path)

    summary = split_dataset(
        grouped_manifest_path=grouped_path,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        seed=42,
        force=False,
    )

    assert summary["total_images"] == 90
    assert summary["integrity"]["zero_overlaps"] is True
    assert sum(summary["split_counts"].values()) == 90
    for cls_stats in summary["class_split_distribution"].values():
        assert cls_stats["train"] > 0
        assert cls_stats["val"] > 0
        assert cls_stats["test"] > 0

    # Must refuse accidental overwrite unless force=True
    with pytest.raises(FileExistsError):
        split_dataset(
            grouped_manifest_path=grouped_path,
            manifests_dir=manifests_dir,
            reports_dir=reports_dir,
            experiments_dir=experiments_dir,
            project_root=tmp_path,
            seed=42,
            force=False,
        )

    # Explicit force=True with same seed reproduces identical assignments
    split_before = pd.read_csv(manifests_dir / "split_manifest.csv")
    split_dataset(
        grouped_manifest_path=grouped_path,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        seed=42,
        force=True,
    )
    split_after = pd.read_csv(manifests_dir / "split_manifest.csv")
    pd.testing.assert_frame_equal(split_before, split_after)
