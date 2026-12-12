"""Reproducible, group-aware, stratified 70/10/20 dataset splitting."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    DEFAULT_SEED,
    EXPERIMENTS_DIR,
    MANIFESTS_DIR,
    PROJECT_ROOT,
    REPORTS_DIR,
    SPLIT_RATIOS,
    ensure_output_dirs,
)
from src.utils.experiments import ExperimentTracker, write_json_atomic


def _select_best_fold_assignment(
    labels: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    target_ratios: dict[str, float],
) -> tuple[int, tuple[int, int]]:
    """Choose (val_fold, (test_fold_1, test_fold_2)) minimizing per-class & total deviation."""
    classes = np.unique(labels)
    total_per_class = {cls: int(np.sum(labels == cls)) for cls in classes}
    total_count = len(labels)

    fold_class_counts: dict[int, dict[Any, int]] = {}
    fold_totals: dict[int, int] = {}
    for f in range(n_folds):
        mask = fold_ids == f
        fold_totals[f] = int(np.sum(mask))
        fold_class_counts[f] = {
            cls: int(np.sum(labels[mask] == cls)) for cls in classes
        }

    best_score = float("inf")
    best_choice: tuple[int, tuple[int, int]] = (0, (1, 2))

    for val_fold in range(n_folds):
        remaining = [f for f in range(n_folds) if f != val_fold]
        for test_pair in itertools.combinations(remaining, 2):
            val_ratio_global = fold_totals[val_fold] / total_count
            test_total = fold_totals[test_pair[0]] + fold_totals[test_pair[1]]
            test_ratio_global = test_total / total_count

            score = (
                abs(val_ratio_global - target_ratios["val"]) * 2.0
                + abs(test_ratio_global - target_ratios["test"]) * 2.0
            )
            for cls in classes:
                cls_total = total_per_class[cls]
                if cls_total == 0:
                    continue
                cls_val = fold_class_counts[val_fold][cls] / cls_total
                cls_test = (
                    fold_class_counts[test_pair[0]][cls]
                    + fold_class_counts[test_pair[1]][cls]
                ) / cls_total
                score += abs(cls_val - target_ratios["val"])
                score += abs(cls_test - target_ratios["test"])

            if score < best_score:
                best_score = score
                best_choice = (val_fold, test_pair)

    return best_choice


def verify_split_integrity(
    df: pd.DataFrame, expected_total: int
) -> dict[str, Any]:
    """Verify no overlaps across splits on image_id, rel_path, sha256, or group_id."""
    splits = ("train", "val", "test")
    subsets = {s: df[df["split"] == s] for s in splits}

    total_rows = sum(len(subsets[s]) for s in splits)
    if total_rows != expected_total or total_rows != len(df):
        raise AssertionError(
            f"Split row count mismatch: split sum={total_rows}, expected={expected_total}"
        )

    overlaps: dict[str, int] = {}
    for col in ("image_id", "rel_path", "sha256", "group_id"):
        if col not in df.columns:
            continue
        sets = {s: set(subsets[s][col].astype(str)) for s in splits}
        pair_overlap = (
            len(sets["train"] & sets["val"])
            + len(sets["train"] & sets["test"])
            + len(sets["val"] & sets["test"])
        )
        overlaps[col] = pair_overlap
        if pair_overlap > 0:
            raise AssertionError(f"Detected {pair_overlap} overlapping {col} across splits!")

    return {
        "row_count_matches_input": True,
        "zero_overlaps": True,
        "overlap_counts": overlaps,
    }


def _build_split_markdown(summary: dict[str, Any]) -> str:
    """Render split distribution summary as Markdown."""
    lines = [
        "# Group-Aware Stratified Split Report",
        "",
        f"- **Seed:** {summary['seed']}",
        f"- **Total Images:** {summary['total_images']}",
        f"- **Total Groups:** {summary['total_groups']}",
        f"- **Zero Overlap Check:** {summary['integrity']['zero_overlaps']}",
        "",
        "## Split Totals",
        "",
        "| Split | Images | Percentage | Groups |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split_name in ("train", "val", "test"):
        cnt = summary["split_counts"][split_name]
        pct = summary["split_percentages"][split_name]
        grps = summary["split_group_counts"][split_name]
        lines.append(f"| `{split_name}` | {cnt} | {pct:.2f}% | {grps} |")

    lines.extend(
        [
            "",
            "## Per-Class Distribution Across Splits",
            "",
            "| Class Folder | Train | Val | Test | Total | Train% | Val% | Test% |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for cls_name, row in summary["class_split_distribution"].items():
        lines.append(
            f"| `{cls_name}` | {row['train']} | {row['val']} | {row['test']} | {row['total']} | "
            f"{row['train_pct']:.1f}% | {row['val_pct']:.1f}% | {row['test_pct']:.1f}% |"
        )
    lines.append("")
    return "\n".join(lines)


def split_dataset(
    grouped_manifest_path: Path = MANIFESTS_DIR / "final_grouped_manifest.csv",
    manifests_dir: Path = MANIFESTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    experiments_dir: Path = EXPERIMENTS_DIR,
    project_root: Path = PROJECT_ROOT,
    seed: int = DEFAULT_SEED,
    ratios: dict[str, float] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Create reproducible 70/10/20 group-aware stratified train/val/test manifests."""
    target_ratios = ratios or dict(SPLIT_RATIOS)
    if abs(sum(target_ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {target_ratios}")

    if not grouped_manifest_path.exists():
        raise FileNotFoundError(
            f"Grouped manifest not found at {grouped_manifest_path}. Run duplicate detection first."
        )

    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_path = manifests_dir / "train_manifest.csv"
    val_path = manifests_dir / "val_manifest.csv"
    test_path = manifests_dir / "test_manifest.csv"
    combined_path = manifests_dir / "split_manifest.csv"

    existing_files = [
        p for p in (train_path, val_path, test_path, combined_path) if p.exists()
    ]
    if existing_files and not force:
        raise FileExistsError(
            "Finalized split manifests already exist "
            f"({', '.join(p.name for p in existing_files)}). "
            "Pass force=True (--force) to explicitly overwrite an existing split."
        )

    tracker = ExperimentTracker(base_dir=experiments_dir)
    exp = tracker.create_experiment(
        stage="dataset_splitting",
        dataset_version="grouped_v1",
        config={
            "grouped_manifest_path": str(grouped_manifest_path),
            "seed": seed,
            "target_ratios": target_ratios,
            "force": force,
        },
    )

    try:
        df = pd.read_csv(grouped_manifest_path)
        if df.empty:
            raise ValueError("Grouped manifest is empty.")

        # Ensure deterministic input ordering before K-fold assignment.
        df = df.sort_values("image_id").reset_index(drop=True)
        labels = df["class_folder"].to_numpy()
        groups = df["group_id"].to_numpy()

        n_folds = 10
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        fold_ids = np.full(len(df), -1, dtype=np.int64)
        for fold_idx, (_, test_idx) in enumerate(sgkf.split(df, labels, groups)):
            fold_ids[test_idx] = fold_idx

        if np.any(fold_ids < 0):
            raise RuntimeError("Some samples were not assigned a fold.")

        val_fold, test_folds = _select_best_fold_assignment(
            labels=labels,
            fold_ids=fold_ids,
            n_folds=n_folds,
            target_ratios=target_ratios,
        )

        split_col = np.where(
            fold_ids == val_fold,
            "val",
            np.where(np.isin(fold_ids, test_folds), "test", "train"),
        )
        df["split"] = split_col

        integrity = verify_split_integrity(df, expected_total=len(df))

        train_df = df[df["split"] == "train"].reset_index(drop=True)
        val_df = df[df["split"] == "val"].reset_index(drop=True)
        test_df = df[df["split"] == "test"].reset_index(drop=True)

        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)
        test_df.to_csv(test_path, index=False)
        df.to_csv(combined_path, index=False)

        total = len(df)
        split_counts = {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        }
        split_percentages = {
            s: round((cnt / total) * 100.0, 2) for s, cnt in split_counts.items()
        }
        split_group_counts = {
            "train": int(train_df["group_id"].nunique()),
            "val": int(val_df["group_id"].nunique()),
            "test": int(test_df["group_id"].nunique()),
        }

        class_dist: dict[str, dict[str, Any]] = {}
        for cls_name in sorted(df["class_folder"].unique()):
            cls_sub = df[df["class_folder"] == cls_name]
            cls_total = len(cls_sub)
            tr = int((cls_sub["split"] == "train").sum())
            va = int((cls_sub["split"] == "val").sum())
            te = int((cls_sub["split"] == "test").sum())
            class_dist[str(cls_name)] = {
                "train": tr,
                "val": va,
                "test": te,
                "total": cls_total,
                "train_pct": round((tr / cls_total) * 100.0, 2),
                "val_pct": round((va / cls_total) * 100.0, 2),
                "test_pct": round((te / cls_total) * 100.0, 2),
            }

        summary_json_path = reports_dir / "split_summary.json"
        summary_md_path = reports_dir / "split_report.md"

        summary: dict[str, Any] = {
            "experiment_id": exp.experiment_id,
            "seed": seed,
            "target_ratios": target_ratios,
            "total_images": total,
            "total_groups": int(df["group_id"].nunique()),
            "split_counts": split_counts,
            "split_percentages": split_percentages,
            "split_group_counts": split_group_counts,
            "class_split_distribution": class_dist,
            "integrity": integrity,
            "artifacts": {
                "train_manifest": str(train_path.relative_to(project_root)),
                "val_manifest": str(val_path.relative_to(project_root)),
                "test_manifest": str(test_path.relative_to(project_root)),
                "split_manifest": str(combined_path.relative_to(project_root)),
            },
        }

        write_json_atomic(summary_json_path, summary)
        summary_md_path.write_text(_build_split_markdown(summary), encoding="utf-8")

        tracker.complete_experiment(
            exp.experiment_id,
            results={
                "total_images": total,
                "split_counts": split_counts,
                "split_percentages": split_percentages,
                "zero_overlaps": integrity["zero_overlaps"],
            },
        )
        return summary
    except Exception as exc:
        tracker.fail_experiment(exp.experiment_id, str(exc))
        raise


def main() -> None:
    """CLI entrypoint for reproducible dataset splitting."""
    parser = argparse.ArgumentParser(
        description="Run reproducible group-aware stratified dataset splitting."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Explicitly allow overwriting an already finalized split.",
    )
    args = parser.parse_args()
    ensure_output_dirs()
    summary = split_dataset(seed=args.seed, force=args.force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
