"""Unit tests for SHA-256 and pHash duplicate detection and connected grouping."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.duplicate_detection import make_pair_id, run_duplicate_detection
from src.data.inspect import inspect_dataset


def _save_pattern_image(
    path: Path, seed: int, size: tuple[int, int] = (128, 128), brightness_delta: int = 0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = rng.integers(30, 220, size=(size[1], size[0], 3), dtype=np.int16)
    # Add deterministic coarse gradients so pHash distinguishes distinct patterns.
    yy, xx = np.meshgrid(
        np.linspace(0, 80, size[1], dtype=np.int16),
        np.linspace(0, 80, size[0], dtype=np.int16),
        indexing="ij",
    )
    if seed % 2 == 0:
        base[:, :, 0] += xx
        base[:, :, 1] += yy
    else:
        base[:, :, 2] += xx
    arr = np.clip(base + brightness_delta, 0, 255).astype(np.uint8)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_duplicate_detection_exact_cross_class_and_near_groups(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "Datasets"
    manifests_dir = tmp_path / "manifests"
    reports_dir = tmp_path / "reports"
    experiments_dir = tmp_path / "experiments"

    expected = ("Brown Rust", "Healthy")

    # 1. Same-class exact duplicate (identical bytes -> keep 1, exclude 1)
    _save_pattern_image(dataset_dir / "Brown Rust" / "orig.png", seed=10)
    (dataset_dir / "Brown Rust" / "orig_copy.png").write_bytes(
        (dataset_dir / "Brown Rust" / "orig.png").read_bytes()
    )

    # 2. Cross-class exact duplicate (must be held for review, never auto-retained)
    _save_pattern_image(dataset_dir / "Brown Rust" / "conflict.png", seed=21)
    (dataset_dir / "Healthy").mkdir(parents=True, exist_ok=True)
    (dataset_dir / "Healthy" / "conflict_other.png").write_bytes(
        (dataset_dir / "Brown Rust" / "conflict.png").read_bytes()
    )

    # 3. Same-class near-duplicate pair (tiny brightness shift -> same connected group)
    _save_pattern_image(dataset_dir / "Healthy" / "leaf_a.png", seed=42, brightness_delta=0)
    _save_pattern_image(dataset_dir / "Healthy" / "leaf_b.png", seed=42, brightness_delta=4)

    # 4. Distinct unrelated image
    _save_pattern_image(dataset_dir / "Healthy" / "unique.png", seed=99)

    inspect_dataset(
        dataset_dir=dataset_dir,
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        expected_classes=expected,
        project_root=tmp_path,
    )

    summary = run_duplicate_detection(
        original_manifest_path=manifests_dir / "original_image_manifest.csv",
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        phash_threshold=6,
        max_workers=1,
    )

    assert summary["input_valid_images"] == 7
    assert summary["exact_duplicate_copies_removed"] == 1
    assert summary["cross_class_exact_conflict_groups"] == 1
    assert summary["accounting_check_passed"] is True
    assert summary["final_grouped_images_count"] == 4

    grouped_df = pd.read_csv(manifests_dir / "final_grouped_manifest.csv")
    grp_a = grouped_df.loc[
        grouped_df["image_id"] == "Healthy/leaf_a.png", "group_id"
    ].iloc[0]
    grp_b = grouped_df.loc[
        grouped_df["image_id"] == "Healthy/leaf_b.png", "group_id"
    ].iloc[0]
    grp_u = grouped_df.loc[
        grouped_df["image_id"] == "Healthy/unique.png", "group_id"
    ].iloc[0]
    assert grp_a == grp_b
    assert grp_u != grp_a

    # Manual rejection should unlink the pair into distinct groups
    decisions_path = manifests_dir / "duplicate_review_decisions.csv"
    pair_id = make_pair_id("Healthy/leaf_a.png", "Healthy/leaf_b.png")
    pd.DataFrame(
        [{"key": pair_id, "decision": "rejected", "notes": "visually distinct"}]
    ).to_csv(decisions_path, index=False)

    summary_rejected = run_duplicate_detection(
        original_manifest_path=manifests_dir / "original_image_manifest.csv",
        manifests_dir=manifests_dir,
        reports_dir=reports_dir,
        experiments_dir=experiments_dir,
        project_root=tmp_path,
        phash_threshold=6,
        decisions_path=decisions_path,
        max_workers=1,
    )
    grouped_rej = pd.read_csv(manifests_dir / "final_grouped_manifest.csv")
    grp_a2 = grouped_rej.loc[
        grouped_rej["image_id"] == "Healthy/leaf_a.png", "group_id"
    ].iloc[0]
    grp_b2 = grouped_rej.loc[
        grouped_rej["image_id"] == "Healthy/leaf_b.png", "group_id"
    ].iloc[0]
    assert grp_a2 != grp_b2
    assert summary_rejected["near_duplicate_status_counts"].get("rejected", 0) >= 1
